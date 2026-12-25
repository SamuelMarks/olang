// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! LLVM `StackMap` v3 parser, fault-injection matrix, and multi-arch Cheney pointer relocation.

use olang_error::{OlangError, OlangResult};
use olang_rt::ports::OsMemoryPort;
use olang_rt::{
    domain::{AbiPtr64, CamlDomainState, DomainId},
    frametable::{
        CallSiteRecord, DerivedPointerFixup, DerivedSlotRelocation, GcRelocationPair,
        LLVM_STACKMAP_VERSION_V3, ParsedStackMapSection, STATEPOINT_PATCHPOINT_ID, StackMapArch,
        StackMapLocation, StackMapSectionParser, StackSlotBase, apply_post_promotion_fixups,
        resolve_frame_slot_ptr,
    },
    gc_major::MajorHeap,
    gc_minor::{
        FrametableRegistry, GlobalRootSet, MinorGcStats, MinorRootBundle, RememberedSet,
        StackMapSiteExtras, collect_minor_with_stackmaps, try_alloc_young,
    },
    ports::SimulatedMemoryPort,
    value::RuntimeValue,
};
use olang_types::ocaml_abi::{BlockTag, OcamlInt63, Wosize};
use std::collections::HashSet;

///
/// # Arguments
/// * `cond` - Boolean invariant expected to hold.
/// * `msg` - Failure diagnostic reason.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `!cond`.
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
pub(super) fn clone_val<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Appends a little-endian `u16` to `out`.
///
/// # Arguments
/// * `out` - Byte buffer.
/// * `v` - `u16` value.
pub(super) fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Appends a little-endian `u32` to `out`.
///
/// # Arguments
/// * `out` - Byte buffer.
/// * `v` - `u32` value.
pub(super) fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Appends a little-endian `i32` to `out`.
///
/// # Arguments
/// * `out` - Byte buffer.
/// * `v` - `i32` value.
pub(super) fn push_i32(out: &mut Vec<u8>, v: i32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Appends a little-endian `u64` to `out`.
///
/// # Arguments
/// * `out` - Byte buffer.
/// * `v` - `u64` value.
pub(super) fn push_u64(out: &mut Vec<u8>, v: u64) {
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
pub(super) fn push_loc(out: &mut Vec<u8>, kind: u8, size: u16, dwarf_reg: u16, ofs: i32) {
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
pub(super) fn pad8(out: &mut Vec<u8>) {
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
pub(super) fn build_valid_statepoint_section(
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
pub(super) fn verify_multi_arch_concat_parsing() -> OlangResult<()> {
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
pub(super) fn verify_corrupt_record_variants() -> OlangResult<()> {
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
pub(super) fn relocating_stack_walker_promotes_and_sweeps_across_aarch64_and_x86_64()
-> OlangResult<()> {
    for arch in [
        StackMapArch::Aarch64,
        StackMapArch::X86_64,
        StackMapArch::X86_64Win64,
    ] {
        verify_single_arch_stack_relocation(arch)?;
    }
    super::stackmap_v3_ffi_and_pe_win64::verify_ffi_stackmap_registration_and_try_region()
}

/// Registers an out-of-bounds/misaligned synthetic record on `reg` to cover defensive slot-filter branches.
///
/// # Arguments
/// * `reg` - Target [`FrametableRegistry`].
pub(super) fn register_edge_case_record(reg: &mut FrametableRegistry) {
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
pub(super) fn setup_populated_registry(arch: StackMapArch) -> OlangResult<FrametableRegistry> {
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
pub(super) fn verify_single_arch_stack_relocation(arch: StackMapArch) -> OlangResult<()> {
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
pub(super) fn verify_noop_fixup_and_major_sweep(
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
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
pub(super) const unsafe extern "C" fn handle_exn(_ds: *mut CamlDomainState, _exn: i64) -> i64 {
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
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
pub(super) unsafe extern "C" fn yield_once_body(ds: *mut CamlDomainState, _arg: i64) -> i64 {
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
pub(super) unsafe fn alloc_one_arg_closure(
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
