// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Comprehensive 100%-branch-coverage unit and GC pointer-relocation tests for LLVM `StackMap` v3
//! (`crates/olang-rt/src/frametable.rs`, `gc_minor.rs`, `gc_major.rs`, and `ffi/program_entry.rs`).

use std::collections::HashSet;

use olang_error::{OlangError, OlangResult};
use olang_rt::{
    domain::{AbiPtr64, CamlDomainState, DomainId},
    ffi::program_entry::{
        olang_rt_register_llvm_stackmap_range, olang_rt_register_llvm_stackmaps,
        olang_rt_try_region,
    },
    frametable::{
        CallSiteRecord, DerivedPointerFixup, DerivedSlotRelocation, FrameUnwindCursor,
        GcRelocationPair, LLVM_STACKMAP_VERSION_V3, ParsedStackMapSection,
        STATEPOINT_PATCHPOINT_ID, SavedCsrSlot, SimulatedUnwindCursor, StackMapArch,
        StackMapLocation, StackMapSectionParser, StackSlotBase, UnwoundFrame,
        apply_post_promotion_fixups, find_pe_stackmap_section, pe_mapped_size_of_image,
        resolve_frame_slot_ptr,
    },
    gc_major::MajorHeap,
    gc_minor::{
        FrametableRegistry, GlobalRootSet, MinorGcStats, MinorRootBundle, RememberedSet,
        StackMapSiteExtras, collect_minor_with_stackmaps, try_alloc_young,
    },
    ports::{OsMemoryPort, SimulatedMemoryPort},
    value::RuntimeValue,
};
use olang_types::ocaml_abi::{BlockTag, OcamlInt63, Wosize};

/// Non-panicking test expectation helper returning [`OlangError::RuntimeFault`] when `!cond`.
///
/// # Arguments
/// * `cond` - Boolean invariant expected to hold.
/// * `msg` - Failure diagnostic reason.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `!cond`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "stackmap-test",
            reason: msg.to_owned(),
        })
    }
}

/// Exercises generic `Clone` implementations without triggering `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Reference to clone.
///
/// # Returns
/// Cloned value.
fn clone_val<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Appends a little-endian `u16` to `out`.
///
/// # Arguments
/// * `out` - Byte buffer.
/// * `v` - `u16` value.
fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Appends a little-endian `u32` to `out`.
///
/// # Arguments
/// * `out` - Byte buffer.
/// * `v` - `u32` value.
fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Appends a little-endian `i32` to `out`.
///
/// # Arguments
/// * `out` - Byte buffer.
/// * `v` - `i32` value.
fn push_i32(out: &mut Vec<u8>, v: i32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Appends a little-endian `u64` to `out`.
///
/// # Arguments
/// * `out` - Byte buffer.
/// * `v` - `u64` value.
fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Appends a 12-byte raw `StackMap` v3 `Location` entry to `out`.
///
/// # Arguments
/// * `out` - Byte buffer.
/// * `kind` - Raw location tag (`1..=5`).
/// * `size` - Location byte size.
/// * `dwarf_reg` - DWARF register number.
/// * `ofs` - Signed offset or constant index.
fn push_loc(out: &mut Vec<u8>, kind: u8, size: u16, dwarf_reg: u16, ofs: i32) {
    out.push(kind);
    out.push(0);
    push_u16(out, size);
    push_u16(out, dwarf_reg);
    push_u16(out, 0);
    push_i32(out, ofs);
}

/// Pads `out` with zero bytes to an 8-byte boundary.
///
/// # Arguments
/// * `out` - Byte buffer.
fn pad8(out: &mut Vec<u8>) {
    while out.len().trailing_zeros() < 3 {
        out.push(0);
    }
}

/// Builds a rich valid LLVM `StackMap` v3 binary section exercising all 5 location kinds,
/// `SP` and `FP` indirect roots, derived pointer pairs (`derived != base`), odd-location padding,
/// and both CSR and non-CSR `LiveOut` entries.
///
/// # Arguments
/// * `arch` - Target [`StackMapArch`].
/// * `fn_addr` - Function base address.
/// * `inst_ofs` - Call-site instruction offset (`return_pc = fn_addr + inst_ofs`).
/// * `frame_size` - Function frame size in bytes.
///
/// # Returns
/// Serialized `StackMap` v3 byte vector.
fn build_valid_statepoint_section(
    arch: StackMapArch,
    fn_addr: u64,
    inst_ofs: u32,
    frame_size: u64,
) -> Vec<u8> {
    let sp_reg = arch.sp_dwarf_reg();
    let fp_reg = arch.fp_dwarf_reg();
    let csr_reg = match arch {
        StackMapArch::Aarch64 => 19_u16,
        StackMapArch::X86_64 | StackMapArch::Wasm32 | StackMapArch::Wasm64 => 12_u16,
        StackMapArch::X86_64Win64 => 4_u16,
        StackMapArch::Riscv64 => 18_u16,
        StackMapArch::S390x => 6_u16,
        StackMapArch::Ppc64le => 14_u16,
    };

    let mut out = Vec::new();
    // Header: v3, reserved=0, 1 fn, 1 const, 2 records
    out.push(LLVM_STACKMAP_VERSION_V3);
    out.push(0);
    push_u16(&mut out, 0);
    push_u32(&mut out, 1);
    push_u32(&mut out, 1);
    push_u32(&mut out, 2);

    // Function 0: 2 records
    push_u64(&mut out, fn_addr);
    push_u64(&mut out, frame_size);
    push_u64(&mut out, 2);

    // Constant 0: 1 (deopt count = 1)
    push_u64(&mut out, 1);

    // Record 0 (statepoint with 3 header consts + 1 deopt + 3 GC pairs = 10 locations; 2 live-outs)
    push_u64(&mut out, STATEPOINT_PATCHPOINT_ID);
    push_u32(&mut out, inst_ofs);
    push_u16(&mut out, 0);
    push_u16(&mut out, 10);
    push_loc(&mut out, 4, 8, 0, 0); // cc = 0
    push_loc(&mut out, 4, 8, 0, 0); // flags = 0
    push_loc(&mut out, 5, 8, 0, 0); // ConstIndex[0] -> num_deopt = 1
    push_loc(&mut out, 1, 8, csr_reg, 0); // deopt[0]: Register
    // Pair 0: SP indirect [sp + 8], duplicate in Pair 1 tests dedup + derived!
    push_loc(&mut out, 3, 8, sp_reg, 8);
    push_loc(&mut out, 3, 8, sp_reg, 8);
    // Pair 1: base=[sp + 8], derived=[sp + 16] (derived interior pointer!)
    push_loc(&mut out, 3, 8, sp_reg, 8);
    push_loc(&mut out, 3, 8, sp_reg, 16);
    // Pair 2: FP indirect [fp - 8], duplicate check + non-indirect derived
    push_loc(&mut out, 3, 8, fp_reg, -8);
    push_loc(&mut out, 3, 8, fp_reg, -8);
    pad8(&mut out);
    push_u16(&mut out, 0);
    push_u16(&mut out, 2); // 2 live-outs (one CSR, one non-CSR)
    push_u16(&mut out, csr_reg);
    out.extend_from_slice(&[0, 8]);
    push_u16(&mut out, 0);
    out.extend_from_slice(&[0, 8]);
    pad8(&mut out);

    // Record 1 (non-statepoint record exercising Direct SP/other, Indirect other, Register, odd count = 5)
    push_u64(&mut out, 99);
    push_u32(&mut out, inst_ofs.saturating_add(16));
    push_u16(&mut out, 0);
    push_u16(&mut out, 5);
    push_loc(&mut out, 1, 8, 1, 0); // Register
    push_loc(&mut out, 2, 8, sp_reg, 24); // Direct SP
    push_loc(&mut out, 2, 8, 2, 16); // Direct non-SP/FP -> OtherRegisterIndirect(size=0)
    push_loc(&mut out, 3, 8, 2, 32); // Indirect non-SP/FP -> OtherRegisterIndirect(size=8)
    push_loc(&mut out, 3, 8, fp_reg, -16); // Indirect FP
    pad8(&mut out);
    push_u16(&mut out, 0);
    push_u16(&mut out, 0);
    pad8(&mut out);

    out
}

/// Verifies domain types, derived traits (`Clone`, `Copy`, `Debug`, `Eq`, `Hash`, `Default`),
/// and multi-module `StackMapSectionParser` decoding across both `Aarch64` and `X86_64`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn stackmap_domain_types_and_valid_multi_arch_parsing() -> OlangResult<()> {
    let host_arch = StackMapArch::current_host();
    check(
        matches!(
            host_arch,
            StackMapArch::Aarch64 | StackMapArch::X86_64 | StackMapArch::X86_64Win64
        ),
        "host arch variant",
    )?;
    check(
        StackMapArch::Aarch64.sp_dwarf_reg() == 31
            && StackMapArch::Aarch64.fp_dwarf_reg() == 29
            && StackMapArch::Aarch64.is_callee_saved_reg(19)
            && StackMapArch::Aarch64.is_callee_saved_reg(29)
            && !StackMapArch::Aarch64.is_callee_saved_reg(0)
            && !StackMapArch::Aarch64.is_callee_saved_reg(30)
            && StackMapArch::X86_64.sp_dwarf_reg() == 7
            && StackMapArch::X86_64.fp_dwarf_reg() == 6
            && StackMapArch::X86_64.is_callee_saved_reg(3)
            && !StackMapArch::X86_64.is_callee_saved_reg(4)
            && !StackMapArch::X86_64.is_callee_saved_reg(5)
            && StackMapArch::X86_64.is_callee_saved_reg(15)
            && !StackMapArch::X86_64.is_callee_saved_reg(0)
            && StackMapArch::X86_64Win64.sp_dwarf_reg() == 7
            && StackMapArch::X86_64Win64.fp_dwarf_reg() == 6
            && StackMapArch::X86_64Win64.is_callee_saved_reg(4)
            && StackMapArch::X86_64Win64.is_callee_saved_reg(5)
            && !StackMapArch::X86_64Win64.is_callee_saved_reg(0),
        "StackMapArch DWARF register numbers and CSR predicates",
    )?;

    let mut arch_set = HashSet::new();
    for a in [
        clone_val(&StackMapArch::Aarch64),
        StackMapArch::X86_64,
        StackMapArch::X86_64Win64,
    ] {
        let _ = arch_set.insert(a);
    }
    let mut base_set = HashSet::new();
    let _ = base_set.insert(clone_val(&StackSlotBase::StackPointer));
    let _ = base_set.insert(StackSlotBase::FramePointer);
    let loc_sample = StackMapLocation::Constant(7);
    let pair_sample = GcRelocationPair {
        base: loc_sample,
        derived: clone_val(&loc_sample),
    };
    let rel_sample = DerivedSlotRelocation {
        base_reg: StackSlotBase::StackPointer,
        base_offset: 8,
        derived_reg: StackSlotBase::FramePointer,
        derived_offset: -8,
    };
    let mut loc_set = HashSet::new();
    let _ = loc_set.insert(pair_sample);
    let mut rel_set = HashSet::new();
    let _ = rel_set.insert(clone_val(&rel_sample));
    let parser = clone_val(&StackMapSectionParser);
    let extras_def = StackMapSiteExtras::default();
    check(
        arch_set.len() == 3
            && base_set.len() == 2
            && loc_set.len() == 1
            && rel_set.len() == 1
            && extras_def == clone_val(&extras_def)
            && !format!("{parser:?}{pair_sample:?}{rel_sample:?}{extras_def:?}").is_empty(),
        "derived Hash/Eq/Clone/Debug/Default",
    )?;

    let empty = StackMapSectionParser::parse_section_bytes(&[], StackMapArch::Aarch64)?;
    check(
        empty
            == clone_val(&ParsedStackMapSection {
                function_count: 0,
                call_sites: Vec::new(),
            })
            && !format!("{empty:?}").is_empty(),
        "empty section parses to 0 functions",
    )?;
    verify_multi_arch_concat_parsing()
}

/// Verifies multi-module concatenated `StackMap` v3 parsing and measurement across all [`StackMapArch`] variants.
///
/// # Errors
/// Returns [`OlangError`] if measurement or multi-module parsing fails.
fn verify_multi_arch_concat_parsing() -> OlangResult<()> {
    for arch in [
        StackMapArch::Aarch64,
        StackMapArch::X86_64,
        StackMapArch::X86_64Win64,
    ] {
        let sec1 = build_valid_statepoint_section(arch, 0x1000_0000, 0x24, 64);
        // SAFETY: `sec1` is a valid in-memory StackMap v3 buffer.
        let measured = unsafe { StackMapSectionParser::measure_section_byte_len(sec1.as_ptr())? };
        check(
            measured == sec1.len(),
            "measure_section_byte_len exact match",
        )?;

        let mut concat = sec1;
        concat.extend_from_slice(&build_valid_statepoint_section(arch, 0x2000_0000, 0x40, 48));
        let parsed = StackMapSectionParser::parse_section_bytes(&concat, arch)?;
        check(
            parsed.function_count == 2 && parsed.call_sites.len() == 4,
            "concatenated 2-module section parses 2 functions and 4 sites",
        )?;
        let first: &CallSiteRecord =
            parsed
                .call_sites
                .first()
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "test",
                    reason: String::from("missing call site 0"),
                })?;
        check(
            first == &clone_val(first)
                && first.return_pc == 0x1000_0024
                && first.relocations.len() == 3
                && first.callee_saved_live_outs.len() == 1
                && !format!("{first:?}").is_empty(),
            "CallSiteRecord fields, Eq, Clone, Debug",
        )?;
    }
    Ok(())
}

/// Exercises every corrupt header, truncated buffer, overflow, and malformed location error branch
/// in [`StackMapSectionParser`].
///
/// # Errors
/// Returns [`OlangError`] if any expected error fails to trigger.
#[test]
fn stackmap_parser_fault_injection_covers_all_error_branches() -> OlangResult<()> {
    // SAFETY: Passing null explicitly tests the defensive null guard.
    check(
        unsafe { StackMapSectionParser::measure_section_byte_len(core::ptr::null()) }.is_err(),
        "null section_ptr rejected",
    )?;

    let valid = build_valid_statepoint_section(StackMapArch::Aarch64, 0x4000, 8, 32);
    // Truncate at every byte boundary across `valid` to cover every `ByteCursor` + `align8` EOF branch!
    for cut in 1..valid.len() {
        let prefix = valid.get(..cut).unwrap_or(&[]);
        check(
            StackMapSectionParser::parse_section_bytes(prefix, StackMapArch::Aarch64).is_err(),
            "truncated prefix must error cleanly",
        )?;
    }

    // Wrong version byte (v2)
    let mut bad_ver = vec![2_u8, 0, 0, 0];
    bad_ver.resize(16, 0);
    check(
        StackMapSectionParser::parse_section_bytes(&bad_ver, StackMapArch::X86_64).is_err(),
        "wrong version rejected",
    )?;
    // SAFETY: `bad_ver` is 16 bytes long.
    check(
        unsafe { StackMapSectionParser::measure_section_byte_len(bad_ver.as_ptr()) }.is_err(),
        "measure rejects wrong version",
    )?;

    // Non-zero reserved0 & reserved1
    for mut bad_res in [
        vec![3_u8, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        vec![3_u8, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ] {
        bad_res.truncate(16);
        check(
            StackMapSectionParser::parse_section_bytes(&bad_res, StackMapArch::Aarch64).is_err(),
            "non-zero reserved header rejected",
        )?;
    }

    // Mismatched function record_count sum != header num_records
    let mut mismatch = Vec::new();
    mismatch.extend_from_slice(&[3, 0, 0, 0]);
    push_u32(&mut mismatch, 1);
    push_u32(&mut mismatch, 0);
    push_u32(&mut mismatch, 2); // header claims 2 records
    push_u64(&mut mismatch, 0x1000);
    push_u64(&mut mismatch, 32);
    push_u64(&mut mismatch, 1); // function claims 1 record
    check(
        StackMapSectionParser::parse_section_bytes(&mismatch, StackMapArch::Aarch64).is_err(),
        "record_count sum mismatch rejected",
    )?;

    // Overflow in sum_fn_records (`u64::MAX` + `1`)
    let mut rec_ovf = Vec::new();
    rec_ovf.extend_from_slice(&[3, 0, 0, 0]);
    push_u32(&mut rec_ovf, 2);
    push_u32(&mut rec_ovf, 0);
    push_u32(&mut rec_ovf, 0);
    push_u64(&mut rec_ovf, 0x1000);
    push_u64(&mut rec_ovf, 32);
    push_u64(&mut rec_ovf, u64::MAX);
    push_u64(&mut rec_ovf, 0x2000);
    push_u64(&mut rec_ovf, 32);
    push_u64(&mut rec_ovf, 1);
    check(
        StackMapSectionParser::parse_section_bytes(&rec_ovf, StackMapArch::Aarch64).is_err(),
        "record_count sum overflow rejected",
    )?;

    verify_corrupt_record_variants()
}

/// Verifies `return_pc` overflow, invalid `Location.kind`, negative/OOB `ConstIndex`, negative/OOB
/// `num_deopt`, and odd trailing GC relocation counts.
///
/// # Errors
/// Returns [`OlangError`] if any malformed record unexpectedly succeeds.
fn verify_corrupt_record_variants() -> OlangResult<()> {
    // 1. `return_pc` overflow (`u64::MAX + 4`)
    let mut pc_ovf = Vec::new();
    pc_ovf.extend_from_slice(&[3, 0, 0, 0]);
    push_u32(&mut pc_ovf, 1);
    push_u32(&mut pc_ovf, 0);
    push_u32(&mut pc_ovf, 1);
    push_u64(&mut pc_ovf, u64::MAX);
    push_u64(&mut pc_ovf, 32);
    push_u64(&mut pc_ovf, 1);
    push_u64(&mut pc_ovf, STATEPOINT_PATCHPOINT_ID);
    push_u32(&mut pc_ovf, 4);
    push_u16(&mut pc_ovf, 0);
    push_u16(&mut pc_ovf, 0);
    push_u32(&mut pc_ovf, 0);
    pad8(&mut pc_ovf);
    check(
        StackMapSectionParser::parse_section_bytes(&pc_ovf, StackMapArch::X86_64).is_err(),
        "return_pc overflow rejected",
    )?;

    // Helper building a 1-fn, 0-const, 1-record buffer with custom locations.
    let make_rec = |locs: &[(u8, i32)]| -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&[3, 0, 0, 0]);
        push_u32(&mut b, 1);
        push_u32(&mut b, 0);
        push_u32(&mut b, 1);
        push_u64(&mut b, 0x5000);
        push_u64(&mut b, 32);
        push_u64(&mut b, 1);
        push_u64(&mut b, STATEPOINT_PATCHPOINT_ID);
        push_u32(&mut b, 8);
        push_u16(&mut b, 0);
        push_u16(&mut b, u16::try_from(locs.len()).unwrap_or(0));
        for &(k, ofs) in locs {
            push_loc(&mut b, k, 8, 31, ofs);
        }
        pad8(&mut b);
        push_u32(&mut b, 0);
        pad8(&mut b);
        b
    };

    // Unknown location kind `0x09`
    check(
        StackMapSectionParser::parse_section_bytes(&make_rec(&[(9, 0)]), StackMapArch::Aarch64)
            .is_err(),
        "unknown location kind rejected",
    )?;
    // Negative ConstIndex (`-1`)
    check(
        StackMapSectionParser::parse_section_bytes(&make_rec(&[(5, -1)]), StackMapArch::Aarch64)
            .is_err(),
        "negative ConstIndex rejected",
    )?;
    // Out-of-bounds ConstIndex (`0` when `num_constants == 0`)
    check(
        StackMapSectionParser::parse_section_bytes(&make_rec(&[(5, 0)]), StackMapArch::Aarch64)
            .is_err(),
        "OOB ConstIndex rejected",
    )?;
    // Negative deopt count (`[Const(0), Const(0), Const(-1)]`)
    check(
        StackMapSectionParser::parse_section_bytes(
            &make_rec(&[(4, 0), (4, 0), (4, -1)]),
            StackMapArch::Aarch64,
        )
        .is_err(),
        "negative statepoint deopt count rejected",
    )?;
    // Excessive deopt count (`deopt = 5` with 0 remaining locations)
    check(
        StackMapSectionParser::parse_section_bytes(
            &make_rec(&[(4, 0), (4, 0), (4, 5)]),
            StackMapArch::Aarch64,
        )
        .is_err(),
        "OOB statepoint deopt count rejected",
    )?;
    // Odd trailing GC location count (`1` trailing location after 3 constants)
    check(
        StackMapSectionParser::parse_section_bytes(
            &make_rec(&[(4, 0), (4, 0), (4, 0), (3, 8)]),
            StackMapArch::Aarch64,
        )
        .is_err(),
        "odd statepoint GC location count rejected",
    )
}

/// Verifies multi-collection pointer relocation across both `Aarch64` and `X86_64` synthetic stack
/// frames (`SP` indirect, `FP` indirect, derived interior pointers, out-of-bounds/misaligned slot
/// rejection, `collect_minor_with_stackmaps`, and `MajorHeap::collect_full_major_with_stackmaps`).
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn relocating_stack_walker_promotes_and_sweeps_across_aarch64_and_x86_64() -> OlangResult<()> {
    for arch in [
        StackMapArch::Aarch64,
        StackMapArch::X86_64,
        StackMapArch::X86_64Win64,
    ] {
        verify_single_arch_stack_relocation(arch)?;
    }
    verify_ffi_stackmap_registration_and_try_region()
}

/// Registers an out-of-bounds/misaligned synthetic record on `reg` to cover defensive slot-filter branches.
///
/// # Arguments
/// * `reg` - Target [`FrametableRegistry`].
fn register_edge_case_record(reg: &mut FrametableRegistry) {
    reg.register_call_site_record(&CallSiteRecord {
        patchpoint_id: STATEPOINT_PATCHPOINT_ID,
        function_addr: 0xDEAD_0000,
        return_pc: 0xDEAD_0010,
        frame_size_bytes: 32,
        calling_conv: 0,
        flags: 0,
        relocations: vec![
            GcRelocationPair {
                base: StackMapLocation::Indirect {
                    base: StackSlotBase::StackPointer,
                    byte_offset: 3,
                    byte_size: 8,
                },
                derived: StackMapLocation::Indirect {
                    base: StackSlotBase::StackPointer,
                    byte_offset: 4096,
                    byte_size: 8,
                },
            },
            GcRelocationPair {
                base: StackMapLocation::Indirect {
                    base: StackSlotBase::FramePointer,
                    byte_offset: -4096,
                    byte_size: 8,
                },
                derived: StackMapLocation::Indirect {
                    base: StackSlotBase::StackPointer,
                    byte_offset: 8,
                    byte_size: 8,
                },
            },
            GcRelocationPair {
                base: StackMapLocation::Indirect {
                    base: StackSlotBase::FramePointer,
                    byte_offset: -4096,
                    byte_size: 8,
                },
                derived: StackMapLocation::Constant(0),
            },
            GcRelocationPair {
                base: StackMapLocation::Indirect {
                    base: StackSlotBase::StackPointer,
                    byte_offset: 32,
                    byte_size: 16,
                },
                derived: StackMapLocation::Indirect {
                    base: StackSlotBase::StackPointer,
                    byte_offset: 32,
                    byte_size: 16,
                },
            },
            GcRelocationPair {
                base: StackMapLocation::Constant(1),
                derived: StackMapLocation::Constant(1),
            },
        ],
        callee_saved_live_outs: Vec::new(),
    });
}

/// Builds and verifies a populated [`FrametableRegistry`] for `arch`.
///
/// # Arguments
/// * `arch` - Target [`StackMapArch`].
///
/// # Returns
/// Configured [`FrametableRegistry`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn setup_populated_registry(arch: StackMapArch) -> OlangResult<FrametableRegistry> {
    let mut reg = FrametableRegistry::new();
    check(!reg.has_llvm_stackmaps(), "initially no llvm stackmaps")?;
    let empty_v3 = 3_u128.to_le_bytes();
    check(
        reg.register_llvm_stackmap_bytes(99, &[99], arch).is_err()
            && reg.register_llvm_stackmap_bytes(0, &empty_v3, arch)? == 0
            && reg.register_llvm_stackmap_bytes(42, &empty_v3, arch)? == 0
            && !reg.has_llvm_stackmaps(),
        "corrupt and empty stackmap registration branches",
    )?;
    reg.register_descriptor(olang_rt::gc_minor::FrametableDescriptor {
        return_pc: 0xDEAD_BEE0,
        frame_size_bytes: 16,
        live_root_byte_offsets: Vec::new(),
    });
    let sec = build_valid_statepoint_section(arch, 0xABCD_0000, 0x20, 64);
    check(
        reg.register_llvm_stackmap_bytes(0x1111, &sec, arch)? == 2
            && reg.register_llvm_stackmap_bytes(0x1111, &sec, arch)? == 0
            && reg.register_llvm_stackmap_bytes(0, &sec, arch)? == 2
            && reg.has_llvm_stackmaps()
            && reg.lookup_extras(0xABCD_0020).is_some(),
        "section registration and idempotence",
    )?;
    register_edge_case_record(&mut reg);
    Ok(reg)
}

/// Exercises minor promotion, derived pointer relocation, and major sweep for one [`StackMapArch`].
///
/// # Arguments
/// * `arch` - Target [`StackMapArch`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_single_arch_stack_relocation(arch: StackMapArch) -> OlangResult<()> {
    let mem = SimulatedMemoryPort::new();
    let young_arena = mem.allocate_arena(4096, 16)?;
    let mut caml_ds = CamlDomainState::from_minor_arena(DomainId(0), young_arena);
    let mut major = MajorHeap::new(SimulatedMemoryPort::new());
    let mut stats = MinorGcStats::default();
    let mut remset = RememberedSet::new();
    let globals = GlobalRootSet::new();
    let two = Wosize::new(2)?;
    // SAFETY: Domain minor arena is exclusively owned in this test.
    let young_pair = unsafe {
        try_alloc_young(
            &mut caml_ds,
            two,
            BlockTag::Structured(0),
            RuntimeValue::from_int63(OcamlInt63::new(77)?).raw(),
            &mut stats,
        )?
    }
    .ok_or_else(|| OlangError::RuntimeFault {
        subsystem: "test",
        reason: String::from("expected young allocation"),
    })?;
    // SAFETY: Unreferenced young allocation exercising dead minor block reclamation.
    let _dead_young = unsafe {
        try_alloc_young(
            &mut caml_ds,
            two,
            BlockTag::Structured(0),
            RuntimeValue::UNIT.raw(),
            &mut stats,
        )?
    };
    let reg = setup_populated_registry(arch)?;

    let mut stack_words = Box::new([0_u64; 32]);
    let base_addr = stack_words.as_mut_ptr().expose_provenance();
    let high_addr = base_addr.saturating_add(256);
    let (fp_slot_idx, next_pc_idx): (usize, usize) = match arch {
        StackMapArch::Aarch64 | StackMapArch::Riscv64 => (10, 12),
        StackMapArch::X86_64
        | StackMapArch::X86_64Win64
        | StackMapArch::S390x
        | StackMapArch::Ppc64le
        | StackMapArch::Wasm32
        | StackMapArch::Wasm64 => (11, 13),
    };
    let yraw = young_pair.raw();
    for (idx, val) in [
        (2_usize, 0x1234_5678_u64),
        (4, 0xABCD_0020),
        (6, yraw),
        (7, yraw.wrapping_add(8)),
        (fp_slot_idx, yraw),
        (next_pc_idx, 0xDEAD_0010),
        (20, 0xDEAD_BEE0),
    ] {
        let _ = stack_words.get_mut(idx).map(|w| *w = val);
    }

    let ranges = [(base_addr, high_addr)];
    let extra_pair = [
        stack_words
            .get_mut(6)
            .map_or(core::ptr::null_mut(), core::ptr::from_mut),
        stack_words
            .get_mut(7)
            .map_or(core::ptr::null_mut(), core::ptr::from_mut),
    ];
    let mut bundle = MinorRootBundle {
        frametables: &reg,
        fiber_stacks: &[],
        globals: &globals,
        remembered_set: &mut remset,
        extra_root_slots: &extra_pair,
    };
    // SAFETY: `stack_words` is pinned on this stack frame and `young_pair` is a valid young block.
    unsafe {
        collect_minor_with_stackmaps(
            &mut caml_ds,
            &mut major,
            &mut bundle,
            &ranges,
            arch,
            &mut stats,
        )?;
        mem.release_arena(young_arena)?;
    }

    let promoted_base = stack_words.get(6).copied().unwrap_or(0);
    let relocated_derived = stack_words.get(7).copied().unwrap_or(0);
    let promoted_fp = stack_words.get(fp_slot_idx).copied().unwrap_or(0);
    check(
        promoted_base != young_pair.raw()
            && major.has_block_raw(promoted_base)
            && promoted_fp == promoted_base
            && relocated_derived == promoted_base.wrapping_add(8),
        "SP slot, FP slot, and derived interior pointer all relocated in place",
    )?;
    verify_noop_fixup_and_major_sweep(
        &reg,
        &mut major,
        &ranges,
        arch,
        promoted_base,
        relocated_derived,
    )
}

/// Exercises unchanged [`DerivedPointerFixup`] no-op handling and [`MajorHeap::collect_full_major_with_stackmaps`].
///
/// # Arguments
/// * `reg` - Populated [`FrametableRegistry`].
/// * `major` - Active [`MajorHeap`].
/// * `ranges` - Synthetic stack range slice.
/// * `arch` - Target [`StackMapArch`].
/// * `promoted_base` - Promoted base block address.
/// * `relocated_derived` - Relocated derived interior pointer address.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_noop_fixup_and_major_sweep(
    reg: &FrametableRegistry,
    major: &mut MajorHeap<SimulatedMemoryPort>,
    ranges: &[(usize, usize)],
    arch: StackMapArch,
    promoted_base: u64,
    relocated_derived: u64,
) -> OlangResult<()> {
    let mut unchanged_b = promoted_base;
    let mut unchanged_d = relocated_derived;
    let noop_fix = DerivedPointerFixup {
        base_slot: &raw mut unchanged_b,
        derived_slot: &raw mut unchanged_d,
        initial_base: promoted_base,
        initial_derived: relocated_derived,
    };
    check(!format!("{noop_fix:?}").is_empty(), "fixup debug")?;
    // SAFETY: `unchanged_b` and `unchanged_d` are valid stack `u64` locals.
    unsafe { apply_post_promotion_fixups(&[noop_fix]) };
    check(
        unchanged_d == relocated_derived
            && resolve_frame_slot_ptr(StackSlotBase::StackPointer, 0, usize::MAX, 0, (0, 64))
                .is_none()
            && resolve_frame_slot_ptr(StackSlotBase::StackPointer, -16, 8, 8, (0, 64)).is_none(),
        "unchanged fixup & underflow/overflow resolve guards",
    )?;

    let two = Wosize::new(2)?;
    let dead_major = major.alloc_shr(two, BlockTag::Structured(0), 1, None)?;
    // SAFETY: `ranges` is valid and `local_roots` is null.
    let maj_stats = unsafe {
        major.collect_full_major_with_stackmaps(reg, ranges, arch, core::ptr::null_mut(), &[])?
    };
    check(
        maj_stats.major_collections >= 1
            && major.has_block_raw(promoted_base)
            && !major.has_block_raw(dead_major.raw()),
        "major GC stackmap root walk retains live stackmap root and sweeps dead block",
    )
}

/// Helper identity handler closure invoked by `olang_rt_try_region` when `body` raises.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_exn` - Caught exception value.
///
/// # Returns
/// Tagged integer `42`.
const unsafe extern "C" fn handle_exn(_ds: *mut CamlDomainState, _exn: i64) -> i64 {
    RuntimeValue::from_i64_wrapping(42).raw().cast_signed()
}

/// Helper fiber body closure performing immediate effect `1` so the fiber suspends after starting.
///
/// # Arguments
/// * `ds` - Domain state pointer.
/// * `_arg` - Ignored unit argument.
///
/// # Returns
/// Resumed value if ever continued.
unsafe extern "C" fn yield_once_body(ds: *mut CamlDomainState, _arg: i64) -> i64 {
    let mut local_imm = 1_u64;
    // SAFETY: Installing a stack `CamlRootsBlock` on the child fiber exercises `saved_chains` GC scanning.
    unsafe {
        let active_ds = if ds.is_null() {
            olang_rt::ffi::caml_domain_state_ptr()
        } else {
            ds
        };
        let mut frame = olang_rt::domain::CamlRootsBlock {
            next: (*active_ds).local_roots,
            ntables: 1,
            nitems: 1,
            tables: [
                AbiPtr64::from_mut_ptr(&raw mut local_imm),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
            ],
        };
        (*active_ds).local_roots = AbiPtr64::from_mut_ptr(&raw mut frame);
        let res = olang_rt::ffi::runtime_ops::olang_rt_perform(active_ds.cast(), 1);
        (*active_ds).local_roots = frame.next;
        res
    }
}

/// Allocates a 2-word `Closure_tag` block (`[code_ptr, closinfo=3]`) via FFI for a 1-arg C entrypoint.
///
/// # Arguments
/// * `fn_ptr` - C entrypoint `unsafe extern "C" fn(*mut CamlDomainState, i64) -> i64`.
///
/// # Returns
/// Tagged/block `i64` closure value.
///
/// # Safety
/// Caller must run on an attached FFI thread domain.
unsafe fn alloc_one_arg_closure(
    fn_ptr: unsafe extern "C" fn(*mut CamlDomainState, i64) -> i64,
) -> i64 {
    let code_addr = core::ptr::from_ref(&fn_ptr).cast::<usize>();
    // SAFETY: Reading function pointer address from initialized local `fn_ptr` without `as` casts.
    let code_i64 = i64::try_from(unsafe { code_addr.read() }).unwrap_or(0);
    // SAFETY: Allocating a 2-word `Closure_tag` block (`[code_ptr, closinfo=(1<<1)|1=3]`) via FFI.
    unsafe {
        let cl = olang_rt::ffi::caml_alloc_small(2, u32::from(BlockTag::Closure.to_byte()));
        let p = core::ptr::with_exposed_provenance_mut::<i64>(usize::try_from(cl).unwrap_or(0));
        p.write(code_i64);
        p.add(1).write(3);
        cl
    }
}

/// Exercises C-ABI `olang_rt_register_llvm_stackmaps` (null, malformed, valid, idempotent) and
/// `olang_rt_try_region` handler rooting.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_ffi_stackmap_registration_and_try_region() -> OlangResult<()> {
    // Exercise a started suspended continuation + `Gc.full_major` first with a legacy frametable,
    // then with LLVM StackMap v3!
    let gc_name = std::ffi::CString::new("caml_gc_full_major").unwrap_or_default();
    // SAFETY: Starting a yielding continuation + triggering `caml_gc_full_major` across frametable states.
    unsafe {
        let _ = olang_rt::ffi::caml_domain_state_ptr();
        let yield_cl = alloc_one_arg_closure(yield_once_body);
        let gc_str_i64 = olang_rt::ffi::caml_copy_string(gc_name.as_ptr());
        let raw_ft: [i64; 4] = [1, 0xCAFE, 2, 0b11];
        olang_rt::ffi::program_entry::olang_rt_register_unit_frametable(77, raw_ft.as_ptr());
        let cont1 = olang_rt::ffi::runtime_ops::olang_rt_alloc_stack(1, 1, 1);
        let k_started = olang_rt::ffi::runtime_ops::olang_rt_runstack(cont1, yield_cl, 1);
        let mut gc_roots_arr = [k_started.cast_unsigned(), gc_str_i64.cast_unsigned()];
        let ds = olang_rt::ffi::caml_domain_state_ptr();
        let mut roots = olang_rt::domain::CamlRootsBlock {
            next: (*ds).local_roots,
            ntables: 1,
            nitems: 2,
            tables: [
                AbiPtr64::from_mut_ptr(gc_roots_arr.as_mut_ptr()),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
            ],
        };
        (*ds).local_roots = AbiPtr64::from_mut_ptr(&raw mut roots);
        let unit_arg = 1_i64;
        let _ =
            olang_rt::ffi::program_entry::olang_rt_stdlib_prim(gc_str_i64, 1, &raw const unit_arg);
        let valid_pre =
            build_valid_statepoint_section(StackMapArch::current_host(), 0x7777_0000, 0x10, 32);
        olang_rt_register_llvm_stackmaps(valid_pre.as_ptr());
        let [_, rooted_gc_str_u] = gc_roots_arr;
        let _ = olang_rt::ffi::program_entry::olang_rt_stdlib_prim(
            rooted_gc_str_u.cast_signed(),
            1,
            &raw const unit_arg,
        );
        (*ds).local_roots = roots.next;
    }

    let valid = build_valid_statepoint_section(StackMapArch::current_host(), 0x7778_0000, 0x10, 32);
    let bad = [0_u8; 16];
    // SAFETY: Testing null, malformed header (gracefully ignored), valid section, range registration, and duplicate registration.
    unsafe {
        olang_rt_register_llvm_stackmaps(core::ptr::null());
        olang_rt_register_llvm_stackmaps(bad.as_ptr());
        olang_rt_register_llvm_stackmaps(valid.as_ptr());
        olang_rt_register_llvm_stackmaps(valid.as_ptr());
        olang_rt_register_llvm_stackmap_range(core::ptr::null(), valid.as_ptr());
        olang_rt_register_llvm_stackmap_range(valid.as_ptr(), core::ptr::null());
        olang_rt_register_llvm_stackmap_range(valid.as_ptr(), valid.as_ptr());
        olang_rt_register_llvm_stackmap_range(valid.as_ptr(), valid.as_ptr().add(valid.len()));
    }
    exercise_stackmap_fast_minor_and_auto_major();
    // SAFETY: Allocating `handle_exn` closure and testing `olang_rt_try_region` recovery path.
    let handler_val = unsafe { alloc_one_arg_closure(handle_exn) };
    let caught_res = unsafe { olang_rt_try_region(1, handler_val) };
    check(
        caught_res == RuntimeValue::from_i64_wrapping(42).raw().cast_signed(),
        "olang_rt_try_region catches exception and invokes rooted handler",
    )
}

/// Exercises the `.llvm_stackmaps` lock-free `DomainMajorSlabCache` minor-promotion fast path
/// (including `dirty_direct_shr_blocks`, `Marking`/`Sweeping` shading, and `olang_rt_call_gc` auto-major).
fn exercise_stackmap_fast_minor_and_auto_major() {
    static STACKMAP_IC_SLOT: [core::sync::atomic::AtomicU64; 2] = [
        core::sync::atomic::AtomicU64::new(0),
        core::sync::atomic::AtomicU64::new(0),
    ];
    let minor_c = std::ffi::CString::new("caml_gc_minor").unwrap_or_default();
    let slice_c = std::ffi::CString::new("caml_gc_major_slice").unwrap_or_default();
    // SAFETY: Exercising stackmap-enabled `promote_domain_minor_auto` and `olang_rt_call_gc` with rooted locals.
    unsafe {
        let ds = olang_rt::ffi::caml_domain_state_ptr();
        let minor_s = olang_rt::ffi::caml_copy_string(minor_c.as_ptr());
        let slice_s = olang_rt::ffi::caml_copy_string(slice_c.as_ptr());

        // 1. Direct `caml_alloc_shr` `Closure` + `Structured` holding a young block (`dirty_direct_shr_blocks`),
        // plus two young blocks of the same size class (`claim` miss then `try_alloc_local_fast` hit!):
        let y_child = olang_rt::ffi::caml_alloc_small(2, 0);
        let y_peer = olang_rt::ffi::caml_alloc_small(2, 0);
        let p_child =
            core::ptr::with_exposed_provenance_mut::<i64>(usize::try_from(y_child).unwrap_or(0));
        p_child.write(1);
        p_child.add(1).write(1);
        let p_peer =
            core::ptr::with_exposed_provenance_mut::<i64>(usize::try_from(y_peer).unwrap_or(0));
        p_peer.write(y_child);
        p_peer.add(1).write(1);

        let dirty_cl = olang_rt::ffi::caml_alloc_shr(2, u32::from(BlockTag::Closure.to_byte()));
        let p_dcl =
            core::ptr::with_exposed_provenance_mut::<i64>(usize::try_from(dirty_cl).unwrap_or(0));
        p_dcl.write(0x1000);
        p_dcl.add(1).write(1);

        let dirty_tup = olang_rt::ffi::caml_alloc_shr(2, 0);
        let p_dtup =
            core::ptr::with_exposed_provenance_mut::<i64>(usize::try_from(dirty_tup).unwrap_or(0));
        p_dtup.write(y_child);
        p_dtup.add(1).write(1);

        // Start a suspended continuation so `saved_chains` is non-empty during `has_stackmaps == true` minor GC!
        let yield_cl = alloc_one_arg_closure(yield_once_body);
        let cont = olang_rt::ffi::runtime_ops::olang_rt_alloc_stack(1, 1, 1);
        let k_susp = olang_rt::ffi::runtime_ops::olang_rt_runstack(cont, yield_cl, 1);

        let mut roots_arr = [
            minor_s.cast_unsigned(),
            slice_s.cast_unsigned(),
            y_peer.cast_unsigned(),
            dirty_tup.cast_unsigned(),
            k_susp.cast_unsigned(),
        ];
        let mut frame = olang_rt::domain::CamlRootsBlock {
            next: (*ds).local_roots,
            ntables: 1,
            nitems: 5,
            tables: [
                AbiPtr64::from_mut_ptr(roots_arr.as_mut_ptr()),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
            ],
        };
        (*ds).local_roots = AbiPtr64::from_mut_ptr(&raw mut frame);

        let unit_arg = 1_i64;
        let [minor_u, ..] = roots_arr;
        let _ = olang_rt::ffi::program_entry::olang_rt_stdlib_prim(
            minor_u.cast_signed(),
            1,
            &raw const unit_arg,
        );

        // 2. Call `olang_rt_call_gc` below auto-major threshold (`should_run == false`), then above (`should_run == true`):
        let _ = olang_rt::ffi::caml_alloc_small(1, 0);
        let _ = olang_rt::ffi::caml_alloc_small(2, 0);
        let _ = olang_rt::ffi::caml_alloc_small(3, 0);
        let _ = olang_rt::ffi::caml_alloc_small(4, 0);
        olang_rt::ffi::runtime_ops::olang_rt_call_gc(ds, 16);
        let _huge_unrooted =
            olang_rt::ffi::caml_alloc_shr(600_000, u32::from(BlockTag::String.to_byte()));
        let _ = olang_rt::ffi::caml_alloc_small(2, 0);
        olang_rt::ffi::runtime_ops::olang_rt_call_gc(ds, 16);

        // 3. Exercise `(need_dirty == false, need_icache == true)` and `(need_dirty == true, need_icache == true)`:
        let ic_ptr = STACKMAP_IC_SLOT.as_ptr().cast_mut().cast::<u64>();
        olang_rt::ffi::runtime_ops::olang_rt_note_inline_method_cache(ic_ptr);
        let _ = olang_rt::ffi::has_inline_method_caches_flag();
        let _ = olang_rt::ffi::has_dirty_direct_shr_flag();
        let y1 = olang_rt::ffi::caml_alloc_small(1, 0);
        let y3 = olang_rt::ffi::caml_alloc_small(3, 0);
        let y4 = olang_rt::ffi::caml_alloc_small(4, 0);
        core::ptr::with_exposed_provenance_mut::<i64>(usize::try_from(y1).unwrap_or(0)).write(1);
        let p3 = core::ptr::with_exposed_provenance_mut::<i64>(usize::try_from(y3).unwrap_or(0));
        p3.write(y1);
        p3.add(1).write(1);
        p3.add(2).write(1);
        let p4 = core::ptr::with_exposed_provenance_mut::<i64>(usize::try_from(y4).unwrap_or(0));
        p4.write(y3);
        p4.add(1).write(1);
        p4.add(2).write(1);
        p4.add(3).write(1);
        roots_arr.as_mut_ptr().add(2).write(y4.cast_unsigned());
        olang_rt::ffi::runtime_ops::olang_rt_call_gc(ds, 16);

        let _dirty_again = olang_rt::ffi::caml_alloc_shr(1, 0);
        let _ = olang_rt::ffi::has_dirty_direct_shr_flag();
        let _ = olang_rt::ffi::caml_alloc_small(2, 0);
        olang_rt::ffi::runtime_ops::olang_rt_call_gc(ds, 16);

        (*ds).local_roots = frame.next;
    }
}

/// Covers every branch of [`FrametableRegistry::bridge_foreign_fp_chain`],
/// [`FrametableRegistry::narrow_active_range_via_fp`], and `Aarch64` foreign-frame bridging inside
/// [`FrametableRegistry::walk_native_stack_ranges`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn stackmap_foreign_fp_bridge_and_narrowing_cover_all_branches() -> OlangResult<()> {
    let mut reg = FrametableRegistry::new();
    let sec = build_valid_statepoint_section(StackMapArch::Aarch64, 0x7000_0000, 0x24, 32);
    let added = reg.register_llvm_stackmap_bytes(0x7000_0000, &sec, StackMapArch::Aarch64)?;
    check(added == 2, "registered 2 Aarch64 call sites")?;

    // Layout a synthetic 16-word stack `[w0 .. w15]` on the heap (disjoint from the live OS stack):
    let mut stack = Box::new([0_u64; 16]);
    let base = stack.as_ptr().addr();
    let top = base.saturating_add(size_of_val(&*stack));
    let word_addr = |idx: usize| base.saturating_add(idx.saturating_mul(8));
    let set_word = |buf: &mut [u64; 16], idx: usize, val: u64| {
        if let Some(slot) = buf.get_mut(idx) {
            *slot = val;
        }
    };

    let fp1 = word_addr(6);
    let fp2 = word_addr(10);
    set_word(&mut stack, 0, 0x7000_0024);
    set_word(&mut stack, 3, u64::try_from(fp1).unwrap_or(0));
    set_word(&mut stack, 4, 0xBEEF_0001);
    set_word(&mut stack, 6, u64::try_from(fp2).unwrap_or(0));
    set_word(&mut stack, 7, 0xBEEF_0002);
    set_word(&mut stack, 10, 0);
    set_word(&mut stack, 11, 0x7000_0034);
    set_word(&mut stack, 14, u64::try_from(word_addr(14)).unwrap_or(0));
    set_word(&mut stack, 15, 0xBEEF_0003);

    // SAFETY: All `stack` indices lie inside `[base .. top)`.
    unsafe {
        // 1. Misaligned `initial_fp`, `initial_fp <= min_addr`, and `initial_fp + 16 > top`:
        check(
            reg.bridge_foreign_fp_chain(fp1.saturating_add(1), base, top)
                .is_none()
                && reg.bridge_foreign_fp_chain(base, base, top).is_none()
                && reg
                    .bridge_foreign_fp_chain(top.saturating_sub(8), base, top)
                    .is_none(),
            "bridge_foreign_fp_chain rejects misaligned, <= min_addr, and overflow fp",
        )?;

        // 2. Non-monotonic `next_fp <= fp` terminates cleanly returning `None`:
        check(
            reg.bridge_foreign_fp_chain(word_addr(14), base, top)
                .is_none(),
            "bridge_foreign_fp_chain breaks on non-monotonic next_fp",
        )?;

        // 3. 2-hop foreign chain resolves `word_addr(11)` (`fp2 + 8`):
        check(
            reg.bridge_foreign_fp_chain(fp1, base, top) == Some(word_addr(11)),
            "bridge_foreign_fp_chain resolves 2-hop foreign fp chain",
        )?;

        // 4. `narrow_active_range_via_fp`: empty slice, non-matching fp, and matching fp:
        let empty: &mut [(usize, usize)] = &mut [];
        reg.narrow_active_range_via_fp(fp1, empty);
        let mut ranges = [(base, top)];
        reg.narrow_active_range_via_fp(word_addr(14), &mut ranges);
        let [first_r] = ranges;
        check(first_r.0 == base, "unmatched fp leaves low_sp unchanged")?;
        reg.narrow_active_range_via_fp(fp1, &mut ranges);
        let [narrowed_r] = ranges;
        check(
            narrowed_r.0 == word_addr(11),
            "matched fp narrows low_sp to first OCaml lr slot",
        )?;

        // 5. `walk_native_stack_ranges` bridges from frame 1 (`word_addr(0)`) over `[5..10]` to `word_addr(11)`:
        set_word(&mut stack, 8, 0x7000_0024);
        let mut slots = Vec::new();
        let mut derived = Vec::new();
        reg.walk_native_stack_ranges(
            &[(base, top)],
            StackMapArch::Aarch64,
            &mut slots,
            &mut derived,
        );

        // 6. Cover `self.by_pc.contains_key(&next_pc) == true` AND `stepped + 8 > stack_top` AND non-bridging foreign PC:
        set_word(&mut stack, 4, 0x7000_0034);
        reg.walk_native_stack_ranges(
            &[(base, word_addr(5)), (base, word_addr(4))],
            StackMapArch::Aarch64,
            &mut slots,
            &mut derived,
        );
        set_word(&mut stack, 3, 0);
        set_word(&mut stack, 4, 0xBEEF_9999);
        reg.walk_native_stack_ranges(
            &[(base, word_addr(5))],
            StackMapArch::Aarch64,
            &mut slots,
            &mut derived,
        );
    }
    Ok(())
}

/// Verifies `8`-byte [`olang_rt::frametable::CompactStackMapLoc`], `24`-byte
/// [`olang_rt::frametable::CompactCallSiteEntry`], [`olang_rt::frametable::IndexSortState`]
/// lazy sorting, duplicate `return_pc` deduplication, and `Aarch64`/`X86_64` CSR masks.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn compact_flat_frametable_lazy_sort_and_dedup() -> OlangResult<()> {
    use olang_rt::frametable::{
        CompactCallSiteEntry, CompactLocKind, CompactStackMapLoc, IndexSortState, StackSlotBase,
    };
    use olang_rt::gc_minor::FrametableDescriptor;
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let kind_stack = CompactLocKind::from_base(StackSlotBase::StackPointer);
    let kind_frame = CompactLocKind::from_base(StackSlotBase::FramePointer);
    let loc_sample = CompactStackMapLoc {
        kind: kind_stack,
        base: StackSlotBase::StackPointer,
        dwarf_reg: StackSlotBase::StackPointer.dwarf_reg_on(StackMapArch::Aarch64),
        byte_offset: 16,
    };
    let site_sample = CompactCallSiteEntry {
        return_pc: 0x4000,
        frame_size_bytes: 32,
        loc_start: 0,
        loc_count: 1,
        csr_mask: 0,
        derived_pairs_start: 0,
        derived_pairs_count: 0,
    };
    let copy_pair = |(l, s): (CompactStackMapLoc, CompactCallSiteEntry)| (l, s);
    let mut h = DefaultHasher::new();
    (kind_stack, kind_frame, loc_sample, site_sample).hash(&mut h);
    (IndexSortState::Sorted, IndexSortState::Unsorted).hash(&mut h);
    check(
        size_of::<CompactStackMapLoc>() == 8
            && size_of::<CompactCallSiteEntry>() == 24
            && kind_stack == CompactLocKind::SpIndirect
            && kind_frame == CompactLocKind::FpIndirect
            && copy_pair((loc_sample, site_sample)) == (loc_sample, site_sample)
            && h.finish() != 0
            && !format!("{loc_sample:?}{site_sample:?}").is_empty(),
        "compact descriptor sizes and derived traits",
    )?;

    let aa_mask = StackMapArch::Aarch64.encode_csr_mask(&[0, 19, 24, 29, 31]);
    let x86_mask = StackMapArch::X86_64.encode_csr_mask(&[0, 3, 6, 12, 15, 16]);
    check(
        StackMapArch::Aarch64.decode_csr_mask(aa_mask) == vec![19, 24, 29]
            && StackMapArch::X86_64.decode_csr_mask(x86_mask) == vec![3, 6, 12, 15],
        "Aarch64 and X86_64 16-bit CSR mask round-trip",
    )?;

    let mut reg = FrametableRegistry::new();
    check(
        reg.sort_state() == IndexSortState::Sorted
            && reg.is_empty()
            && !format!("{reg:?}").is_empty(),
        "starts Sorted",
    )?;
    for (pc, sz, roots) in [
        (0x9000, 32, vec![8]),
        (0x5000, 16, vec![0]),
        (0x9000, 64, vec![16, 24]),
    ] {
        reg.register_descriptor(FrametableDescriptor {
            return_pc: pc,
            frame_size_bytes: sz,
            live_root_byte_offsets: roots,
        });
    }
    check(
        reg.sort_state() == IndexSortState::Unsorted && !format!("{reg:?}").is_empty(),
        "transitions to Unsorted",
    )?;

    let hit_9000 = reg
        .lookup_entry(0x9000)
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "stackmap-test",
            reason: String::from("missing 0x9000 entry"),
        })?;
    let desc_9000 = reg.lookup(0x9000).ok_or_else(|| OlangError::RuntimeFault {
        subsystem: "stackmap-test",
        reason: String::from("missing lookup(0x9000)"),
    })?;
    check(
        reg.sort_state() == IndexSortState::Sorted
            && reg.len() == 2
            && !reg.is_empty()
            && hit_9000.frame_size_bytes == 64
            && desc_9000.live_root_byte_offsets == vec![16, 24]
            && reg.lookup(0xDEAD).is_none()
            && reg.lookup_extras(0xDEAD).is_none()
            && reg.lookup_extras(0x5000).is_some(),
        "lazy sort deduplication + already-sorted fast lookup",
    )?;

    let mut concat_bad = build_valid_statepoint_section(StackMapArch::X86_64, 0xA000, 0x10, 24);
    concat_bad.extend_from_slice(&[3, 0, 0, 0]);
    check(
        reg.register_llvm_stackmap_bytes(0xBEEF, &concat_bad, StackMapArch::X86_64)
            .is_err()
            && reg.len() == 2
            && reg.sort_state() == IndexSortState::Sorted,
        "failed concatenated StackMap section rolls back partial entries",
    )
}

/// Constructs a synthetic `PE32+` image with configurable sections and optional `COFF` string table.
///
/// # Arguments
/// * `sections` - Slice of `(name_8bytes, virtual_addr, virtual_size)` section header entries.
/// * `symtab` - Optional `(symtab_offset, num_symbols, string_table_payload)` tuple.
/// * `image_len` - Total byte size of the synthetic image buffer (`>= 512`).
///
/// # Returns
/// Synthetic `PE32+` byte vector.
fn build_synthetic_pe32_plus_image(
    sections: &[([u8; 8], u32, u32)],
    symtab: Option<(u32, u32, &[u8])>,
    image_len: usize,
) -> Vec<u8> {
    let mut img = vec![0_u8; image_len];
    let pe_off: usize = 0x80;
    let opt_size: u16 = 112;
    let (sym_off, num_syms, strtab_bytes) = symtab.unwrap_or((0, 0, &[]));
    if let Some(dos_magic) = img.get_mut(0..2) {
        dos_magic.copy_from_slice(&0x5A4D_u16.to_le_bytes());
    }
    if let Some(lfanew) = img.get_mut(0x3C..0x40) {
        lfanew.copy_from_slice(&0x80_u32.to_le_bytes());
    }
    if let Some(pe_sig) = img.get_mut(pe_off..pe_off.saturating_add(4)) {
        pe_sig.copy_from_slice(b"PE\0\0");
    }
    let coff = pe_off.saturating_add(4);
    let nsec = u16::try_from(sections.len()).unwrap_or(0);
    if let Some(ns) = img.get_mut(coff.saturating_add(2)..coff.saturating_add(4)) {
        ns.copy_from_slice(&nsec.to_le_bytes());
    }
    if let Some(st) = img.get_mut(coff.saturating_add(8)..coff.saturating_add(12)) {
        st.copy_from_slice(&sym_off.to_le_bytes());
    }
    if let Some(nc) = img.get_mut(coff.saturating_add(12)..coff.saturating_add(16)) {
        nc.copy_from_slice(&num_syms.to_le_bytes());
    }
    if let Some(oh) = img.get_mut(coff.saturating_add(16)..coff.saturating_add(18)) {
        oh.copy_from_slice(&opt_size.to_le_bytes());
    }
    let opt_off = coff.saturating_add(20);
    if let Some(om) = img.get_mut(opt_off..opt_off.saturating_add(2)) {
        om.copy_from_slice(&0x020B_u16.to_le_bytes());
    }
    let img_sz_u32 = u32::try_from(image_len).unwrap_or(0);
    if let Some(sz_slot) = img.get_mut(opt_off.saturating_add(56)..opt_off.saturating_add(60)) {
        sz_slot.copy_from_slice(&img_sz_u32.to_le_bytes());
    }
    let sec_base = opt_off.saturating_add(usize::from(opt_size));
    for (idx, &(name, va, vs)) in sections.iter().enumerate() {
        let off = sec_base.saturating_add(idx.saturating_mul(40));
        if let Some(n_dst) = img.get_mut(off..off.saturating_add(8)) {
            n_dst.copy_from_slice(&name);
        }
        if let Some(vs_dst) = img.get_mut(off.saturating_add(8)..off.saturating_add(12)) {
            vs_dst.copy_from_slice(&vs.to_le_bytes());
        }
        if let Some(va_dst) = img.get_mut(off.saturating_add(12)..off.saturating_add(16)) {
            va_dst.copy_from_slice(&va.to_le_bytes());
        }
    }
    if sym_off != 0 {
        let str_base = usize::try_from(sym_off)
            .unwrap_or(0)
            .saturating_add(usize::try_from(num_syms).unwrap_or(0).saturating_mul(18));
        if let Some(dst) = img.get_mut(str_base..str_base.saturating_add(strtab_bytes.len())) {
            dst.copy_from_slice(strtab_bytes);
        }
    }
    img
}

/// Verifies `PE32+` header validation, truncated `.llvm_st` and `COFF` string-table `/<offset>`
/// `.llvm_stackmaps` discovery, and trailing zero-padding termination in `StackMapSectionParser`.
///
/// # Errors
/// Returns [`OlangError`] if any valid or malformed `PE32+` or zero-pad assertion fails.
#[test]
fn pe32_plus_stackmap_locator_and_trailing_zero_padding_all_branches() -> OlangResult<()> {
    // Trailing zero-padding succeeds; `0` version followed by non-zero byte fails!
    let mut padded = build_valid_statepoint_section(StackMapArch::X86_64Win64, 0x1000, 0x20, 48);
    padded.extend_from_slice(&[0_u8; 24]);
    let parsed_pad =
        StackMapSectionParser::parse_section_bytes(&padded, StackMapArch::X86_64Win64)?;
    let mut corrupted_pad =
        build_valid_statepoint_section(StackMapArch::X86_64Win64, 0x1000, 0x20, 48);
    corrupted_pad.extend_from_slice(&[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    check(
        parsed_pad.function_count == 1
            && StackMapSectionParser::parse_section_bytes(
                &corrupted_pad,
                StackMapArch::X86_64Win64,
            )
            .is_err(),
        "PE trailing zero-padding stops cleanly while non-zero garbage after version=0 errors",
    )?;

    // Valid PE32+ images: None, truncated `.llvm_st`, and COFF string-table `/4` -> `.llvm_stackmaps` + `/20` -> `.llvm_st`!
    let none_img = build_synthetic_pe32_plus_image(
        &[
            (*b".text\0\0\0", 0x200, 0x40),
            (*b"/4\0\0\0\0\0\0", 0x240, 0x20),
        ],
        None,
        1024,
    );
    let trunc_img = build_synthetic_pe32_plus_image(&[(*b".llvm_st", 0x200, 0x80)], None, 1024);
    let mut strtab = Vec::new();
    let payload = b".llvm_stackmaps\0.llvm_st\0.rdata\0";
    let total_strtab = u32::try_from(4_usize.saturating_add(payload.len())).unwrap_or(0);
    strtab.extend_from_slice(&total_strtab.to_le_bytes());
    strtab.extend_from_slice(payload);
    let coff_long_img = build_synthetic_pe32_plus_image(
        &[
            (*b".text\0\0\0", 0x1E0, 0x10),
            (*b"/29\0\0\0\0\0", 0x200, 0x10),
            (*b"/4\0\0\0\0\0\0", 0x240, 0x60),
        ],
        Some((0x300, 1, &strtab)),
        1024,
    );
    let coff_short_img = build_synthetic_pe32_plus_image(
        &[(*b"/20\0\0\0\0\0", 0x260, 0x40)],
        Some((0x300, 0, &strtab)),
        1024,
    );
    check(
        pe_mapped_size_of_image(&trunc_img)? == 1024
            && find_pe_stackmap_section(&none_img)?.is_none()
            && find_pe_stackmap_section(&trunc_img)? == Some((0x200, 0x80))
            && find_pe_stackmap_section(&coff_long_img)? == Some((0x240, 0x60))
            && find_pe_stackmap_section(&coff_short_img)? == Some((0x260, 0x40)),
        "find_pe_stackmap_section & pe_mapped_size_of_image valid modes",
    )?;

    verify_malformed_pe32_plus_rejection_matrix(&trunc_img, &strtab)
}

/// Exercises every malformed `DOS`, `NT`, `OptionalHeader`, `SectionTable`, and `COFF` string-table
/// error branch in [`find_pe_stackmap_section`] and [`pe_mapped_size_of_image`].
///
/// # Arguments
/// * `base_img` - Baseline valid `1024`-byte `PE32+` image mutated per negative test case.
/// * `valid_strtab` - Valid `COFF` string-table payload used to test string-offset failures.
///
/// # Errors
/// Returns [`OlangError`] if any malformed `PE32+` input fails to return `Err(OlangError::PeImageParse)`.
fn verify_malformed_pe32_plus_rejection_matrix(
    base_img: &[u8],
    valid_strtab: &[u8],
) -> OlangResult<()> {
    check(find_pe_stackmap_section(&[0_u8; 32]).is_err(), "short DOS")?;
    let mut bad_mz = base_img.to_vec();
    if let Some(s) = bad_mz.get_mut(0..2) {
        s.copy_from_slice(b"NO");
    }
    let mut neg_lfanew = base_img.to_vec();
    if let Some(s) = neg_lfanew.get_mut(0x3C..0x40) {
        s.copy_from_slice(&(-4_i32).to_le_bytes());
    }
    let mut oob_lfanew = base_img.to_vec();
    if let Some(s) = oob_lfanew.get_mut(0x3C..0x40) {
        s.copy_from_slice(&2000_u32.to_le_bytes());
    }
    let mut bad_pe = base_img.to_vec();
    if let Some(s) = bad_pe.get_mut(0x80..0x84) {
        s.copy_from_slice(b"ELF\0");
    }
    let mut opt_oob = base_img.to_vec();
    if let Some(s) = opt_oob.get_mut(0x94..0x96) {
        s.copy_from_slice(&2000_u16.to_le_bytes());
    }
    let mut opt_zero = base_img.to_vec();
    if let Some(s) = opt_zero.get_mut(0x94..0x96) {
        s.copy_from_slice(&1_u16.to_le_bytes());
    }
    let mut opt_pe32 = base_img.to_vec();
    if let Some(s) = opt_pe32.get_mut(0x98..0x9A) {
        s.copy_from_slice(&0x010B_u16.to_le_bytes());
    }
    let mut opt_short56 = base_img.to_vec();
    if let Some(s) = opt_short56.get_mut(0x94..0x96) {
        s.copy_from_slice(&32_u16.to_le_bytes());
    }
    let mut sec_trunc = base_img.to_vec();
    if let Some(s) = sec_trunc.get_mut(0x86..0x88) {
        s.copy_from_slice(&99_u16.to_le_bytes());
    }
    let oob_va = build_synthetic_pe32_plus_image(&[(*b".llvm_st", 0x380, 0x200)], None, 1024);
    check(
        pe_mapped_size_of_image(&bad_mz).is_err()
            && pe_mapped_size_of_image(&opt_short56).is_err()
            && [
                &bad_mz,
                &neg_lfanew,
                &oob_lfanew,
                &bad_pe,
                &opt_oob,
                &opt_zero,
                &opt_pe32,
                &sec_trunc,
                &oob_va,
            ]
            .into_iter()
            .all(|bad| find_pe_stackmap_section(bad).is_err()),
        "malformed PE32+ DOS/NT/section headers rejected",
    )?;
    verify_malformed_coff_strtab_names(valid_strtab)
}

/// Verifies malformed `COFF` `/<decimal_offset>` section names and truncated string tables return `Err`.
///
/// # Arguments
/// * `valid_strtab` - Valid `COFF` string-table payload used to test string-offset bounds.
///
/// # Errors
/// Returns [`OlangError`] if any malformed `COFF` string-table case fails to error.
fn verify_malformed_coff_strtab_names(valid_strtab: &[u8]) -> OlangResult<()> {
    let empty_slash = build_synthetic_pe32_plus_image(
        &[(*b"/\0\0\0\0\0\0\0", 0x200, 0x10)],
        Some((0x300, 0, valid_strtab)),
        1024,
    );
    let non_digit_slash = build_synthetic_pe32_plus_image(
        &[(*b"/4x\0\0\0\0\0", 0x200, 0x10)],
        Some((0x300, 0, valid_strtab)),
        1024,
    );
    let trunc_strtab_hdr = build_synthetic_pe32_plus_image(
        &[(*b"/4\0\0\0\0\0\0", 0x200, 0x10)],
        Some((1022, 0, &[])),
        1024,
    );
    let oob_strtab_len = build_synthetic_pe32_plus_image(
        &[(*b"/4\0\0\0\0\0\0", 0x200, 0x10)],
        Some((0x380, 0, &500_u32.to_le_bytes())),
        1024,
    );
    let small_ofs = build_synthetic_pe32_plus_image(
        &[(*b"/2\0\0\0\0\0\0", 0x200, 0x10)],
        Some((0x300, 0, valid_strtab)),
        1024,
    );
    let large_ofs = build_synthetic_pe32_plus_image(
        &[(*b"/999\0\0\0\0", 0x200, 0x10)],
        Some((0x300, 0, valid_strtab)),
        1024,
    );
    let unterm_strtab = [8_u32.to_le_bytes().as_slice(), b"abcd"].concat();
    let unterm_img = build_synthetic_pe32_plus_image(
        &[(*b"/4\0\0\0\0\0\0", 0x200, 0x10)],
        Some((0x300, 0, &unterm_strtab)),
        1024,
    );
    check(
        [
            &empty_slash,
            &non_digit_slash,
            &trunc_strtab_hdr,
            &oob_strtab_len,
            &small_ofs,
            &large_ofs,
            &unterm_img,
        ]
        .into_iter()
        .all(|bad| find_pe_stackmap_section(bad).is_err()),
        "malformed COFF string-table section names rejected",
    )
}

/// Builds a [`SimulatedUnwindCursor`] chain exercising foreign-frame bridging, `%rsi` CSR matching,
/// and misaligned/out-of-bounds CSR slot filtering.
///
/// # Arguments
/// * `low` - Low stack buffer address.
/// * `high` - High stack buffer address.
///
/// # Returns
/// Configured [`SimulatedUnwindCursor`].
///
/// # Errors
/// Returns [`OlangError`] if trait assertions on [`SimulatedUnwindCursor`] fail.
fn build_mock_win64_unwind_cursor(low: usize, high: usize) -> OlangResult<SimulatedUnwindCursor> {
    let call_sp = low.saturating_add(16);
    let frame_fp = low.saturating_add(80);
    let csr_ok = SavedCsrSlot {
        dwarf_reg: 4,
        slot_addr: low.saturating_add(8),
    };
    let f_foreign = UnwoundFrame {
        return_pc: 0xDEAD_BEEF,
        call_sp: low,
        frame_fp,
        stack_bounds: (low, high),
        saved_csr_slots: vec![clone_val(&csr_ok)],
    };
    let f_ocaml = UnwoundFrame {
        return_pc: 0x8800_0020,
        call_sp,
        frame_fp,
        stack_bounds: (low, high),
        saved_csr_slots: vec![
            csr_ok,
            SavedCsrSlot {
                dwarf_reg: 5,
                slot_addr: low.saturating_add(16),
            },
            SavedCsrSlot {
                dwarf_reg: 4,
                slot_addr: low.saturating_add(3),
            },
            SavedCsrSlot {
                dwarf_reg: 4,
                slot_addr: low.saturating_sub(8),
            },
            SavedCsrSlot {
                dwarf_reg: 4,
                slot_addr: high,
            },
        ],
    };
    let empty_cur = SimulatedUnwindCursor::default();
    let cur = clone_val(&SimulatedUnwindCursor::new(vec![
        clone_val(&f_foreign),
        f_ocaml,
    ]));
    check(
        empty_cur.remaining() == 0
            && cur.remaining() == 2
            && f_foreign == clone_val(&f_foreign)
            && csr_ok == clone_val(&csr_ok)
            && !format!("{empty_cur:?}{f_foreign:?}{csr_ok:?}").is_empty(),
        "SimulatedUnwindCursor, UnwoundFrame, and SavedCsrSlot traits",
    )?;
    Ok(cur)
}

/// Verifies [`SimulatedUnwindCursor`], [`FrametableRegistry::walk_frames_with_cursor`], and
/// `Win64` `%rsi`/`%rdi` spilled CSR root relocation across Cheney minor GC promotion.
///
/// # Errors
/// Returns [`OlangError`] if cursor unwinding or CSR/derived root relocation fails.
#[test]
fn simulated_unwind_cursor_relocates_win64_rsi_rdi_csr_and_derived_roots() -> OlangResult<()> {
    let mem = SimulatedMemoryPort::new();
    let arena = mem.allocate_arena(16_384, 4096)?;
    let mut caml_ds = CamlDomainState::from_minor_arena(DomainId(0), arena);
    let mut stats = MinorGcStats::default();
    let two = Wosize::new(2)?;
    // SAFETY: Allocating two distinct young blocks in `caml_ds`'s minor arena.
    let (young_sp, young_rsi) = unsafe {
        let a = try_alloc_young(
            &mut caml_ds,
            two,
            BlockTag::Structured(0),
            RuntimeValue::from_i64_wrapping(11).raw(),
            &mut stats,
        )?
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "stackmap-test",
            reason: String::from("young_sp alloc"),
        })?;
        let b = try_alloc_young(
            &mut caml_ds,
            two,
            BlockTag::Structured(0),
            RuntimeValue::from_i64_wrapping(22).raw(),
            &mut stats,
        )?
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "stackmap-test",
            reason: String::from("young_rsi alloc"),
        })?;
        (a, b)
    };

    let mut reg = FrametableRegistry::new();
    let sec = build_valid_statepoint_section(StackMapArch::X86_64Win64, 0x8800_0000, 0x20, 64);
    let _ = reg.register_llvm_stackmap_bytes(0, &sec, StackMapArch::X86_64Win64)?;

    let mut stack_buf = [0_u64; 16];
    let low = stack_buf.as_mut_ptr().expose_provenance();
    let high = low.saturating_add(128);
    for (i, v) in [
        (1_usize, young_rsi.raw()),
        (3, young_sp.raw()),
        (4, young_sp.raw().wrapping_add(8)),
        (9, young_sp.raw()),
    ] {
        if let Some(slot) = stack_buf.get_mut(i) {
            *slot = v;
        }
    }

    let mut cur = build_mock_win64_unwind_cursor(low, high)?;
    let mut slots = Vec::new();
    let mut derived = Vec::new();
    // SAFETY: `stack_buf` is stack-pinned across cursor walking and minor GC promotion.
    unsafe {
        reg.walk_frames_with_cursor(
            &mut cur,
            StackMapArch::X86_64Win64,
            &mut slots,
            &mut derived,
        );
    }
    check(
        cur.remaining() == 0
            && slots.len() == 3
            && derived.len() == 1
            && cur.next_frame().is_none(),
        "walk_frames_with_cursor bridged foreign frame and collected SP, FP, derived, and %rsi CSR slots",
    )?;

    let mut major = MajorHeap::new(SimulatedMemoryPort::new());
    let globals = GlobalRootSet::new();
    let mut remset = RememberedSet::new();
    let mut bundle = MinorRootBundle {
        frametables: &reg,
        fiber_stacks: &[],
        globals: &globals,
        remembered_set: &mut remset,
        extra_root_slots: &slots,
    };
    // SAFETY: Promoting `young_sp` and `young_rsi` and applying derived pointer fixups.
    unsafe {
        olang_rt::gc_minor::collect_minor(&mut caml_ds, &mut major, &mut bundle, &mut stats)?;
        apply_post_promotion_fixups(&derived);
        mem.release_arena(arena)?;
    }
    let promoted_rsi = stack_buf.get(1).copied().unwrap_or(0);
    let promoted_sp = stack_buf.get(3).copied().unwrap_or(0);
    let promoted_derived = stack_buf.get(4).copied().unwrap_or(0);
    check(
        promoted_rsi != young_rsi.raw()
            && promoted_sp != young_sp.raw()
            && promoted_derived == promoted_sp.wrapping_add(8),
        "Cheney minor GC relocated %rsi CSR slot, SP/FP slots, and derived interior pointer",
    )
}
