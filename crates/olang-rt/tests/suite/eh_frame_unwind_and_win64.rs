// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Malformed FDE/CIE guards, AAPCS64 3-frame Cheney GC root relocation, and Win64 virtual unwind cursor.

use super::eh_frame_cie_fde_and_opcodes::{
    build_eh_frame_hdr, check, push_cie_record, push_fde_record,
};
use olang_error::{OlangError, OlangResult};
use olang_rt::ports::OsMemoryPort;
use olang_rt::{
    domain::{CamlDomainState, DomainId},
    eh_frame::{
        DwarfUnwindRegs, EhFrameModule, EhFrameUnwindCursor, EhModuleSegment, PcLookupMode,
        unwind_one_eh_frame,
    },
    frametable::{
        CallSiteRecord, FrameUnwindCursor, GcRelocationPair, STATEPOINT_PATCHPOINT_ID,
        StackMapArch, StackMapLocation, StackSlotBase, apply_post_promotion_fixups,
    },
    gc_major::MajorHeap,
    gc_minor::{
        FrametableRegistry, GlobalRootSet, MinorGcStats, MinorRootBundle, RememberedSet,
        collect_minor, try_alloc_young,
    },
    ports::SimulatedMemoryPort,
    value::RuntimeValue,
};
use olang_types::ocaml_abi::{BlockTag, Wosize};

/// Exercises remaining negative guards in [`unwind_one_eh_frame`] and `materialize_caller_frame`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn verify_malformed_fde_cie_and_row_guards() -> OlangResult<()> {
    let base = 0x40_0000_usize;
    let mut r_zero = DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, 0, 0x1000, 0, 0);
    check(
        unwind_one_eh_frame(
            &[],
            &mut r_zero,
            &mut [None; 32],
            PcLookupMode::ExactExecutingPc,
            (0, 0x2000),
            &|_| None,
        )
        .is_none(),
        "pc == 0 returns None",
    )?;

    // Build table of malformed CIE/FDE pairs at distinct PCs `0x40_1000 + i * 0x100`:
    let mut buf = Vec::new();
    let mut pairs = Vec::new();

    // Case 0: CIE with `cie_id != 0`
    let bad_cie_id = push_cie_record(&mut buf, base, 9, &[1, 0, 1, 0x78, 30]);
    // Case 1: CIE with `version == 2`
    let bad_cie_ver = push_cie_record(&mut buf, base, 0, &[2, 0, 1, 0x78, 30]);
    // Case 2: CIE missing NUL in augmentation string
    let bad_cie_nul = push_cie_record(&mut buf, base, 0, &[1, b'z', b'R']);
    // Case 3: CIE `"zL\0"` with `aug_len = 0` (truncated `'L'` inside `aug_slice`)
    let bad_cie_l = push_cie_record(&mut buf, base, 0, &[1, b'z', b'L', 0, 1, 0x78, 30, 0]);
    // Case 4: CIE `"zP\0"` with `aug_len = 0` and `aug_len = 1` (`p_enc = 0x03` truncated)
    let bad_cie_pers_empty =
        push_cie_record(&mut buf, base, 0, &[1, b'z', b'P', 0, 1, 0x78, 30, 0]);
    let bad_cie_pers_trunc =
        push_cie_record(&mut buf, base, 0, &[1, b'z', b'P', 0, 1, 0x78, 30, 1, 0x03]);
    // Case 5: CIE `"zR\0"` with `aug_len = 0` and `aug_len = 99` (`aug_end > body.len()`)
    let bad_cie_renc_empty =
        push_cie_record(&mut buf, base, 0, &[1, b'z', b'R', 0, 1, 0x78, 30, 0]);
    let bad_cie_renc_oob =
        push_cie_record(&mut buf, base, 0, &[1, b'z', b'R', 0, 1, 0x78, 30, 99, 0]);
    // Case 6: CIE with invalid initial instruction `0x3f`
    let bad_cie_op = push_cie_record(&mut buf, base, 0, &[1, 0, 1, 0x78, 30, 0x3f]);
    // Valid baseline CIE (`absptr`, `code_align = 1`, `data_align = -8`, `ra_reg = 30`):
    let ok_cie = push_cie_record(&mut buf, base, 0, &[1, b'z', b'R', 0, 1, 0x78, 30, 1, 0x00]);

    let mut next_pc = 0x40_1000_u64;
    for bad_cie in [
        bad_cie_id,
        bad_cie_ver,
        bad_cie_nul,
        bad_cie_l,
        bad_cie_pers_empty,
        bad_cie_pers_trunc,
        bad_cie_renc_empty,
        bad_cie_renc_oob,
        bad_cie_op,
    ] {
        let mut p = Vec::new();
        p.extend_from_slice(&next_pc.to_le_bytes());
        p.extend_from_slice(&32_u64.to_le_bytes());
        p.push(0);
        let fva = push_fde_record(&mut buf, base, bad_cie, &p);
        pairs.push((next_pc, fva));
        next_pc = next_pc.saturating_add(0x100);
    }

    append_malformed_fde_and_row_cases(&mut buf, base, ok_cie, &mut pairs, &mut next_pc);
    buf.resize(0x4000, 0);

    // Module A (unmapped) + Module B (mapped code, empty hdr) + Module C (mapped + full hdr):
    let empty_hdr = build_eh_frame_hdr(0x41_0000, &[]);
    let full_hdr = build_eh_frame_hdr(0x42_0000, &pairs);
    let mod_unmapped = EhFrameModule {
        hdr_base_addr: 0x90_0000,
        hdr_bytes: &empty_hdr,
        load_segments: vec![EhModuleSegment {
            base_addr: 0x90_0000,
            bytes: &[1, 2],
        }],
    };
    let mod_empty_hdr = EhFrameModule {
        hdr_base_addr: 0x41_0000,
        hdr_bytes: &empty_hdr,
        load_segments: vec![EhModuleSegment {
            base_addr: base,
            bytes: &buf,
        }],
    };
    let mod_full = EhFrameModule {
        hdr_base_addr: 0x42_0000,
        hdr_bytes: &full_hdr,
        load_segments: vec![EhModuleSegment {
            base_addr: base,
            bytes: &buf,
        }],
    };
    let mods = [mod_unmapped, mod_empty_hdr, mod_full];

    for &(pc, _) in &pairs {
        let mut regs =
            DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, pc.saturating_add(4), 16, 0, 0);
        check(
            unwind_one_eh_frame(
                &mods,
                &mut regs,
                &mut [None; 32],
                PcLookupMode::ExactExecutingPc,
                (0, 4096),
                &|_| None,
            )
            .is_none(),
            "every malformed CIE/FDE/row guard case must return None",
        )?;
    }
    Ok(())
}

/// Appends malformed FDE and `materialize_caller_frame` edge-case records to `buf` and `pairs`.
///
/// # Arguments
/// * `buf` - `.eh_frame` buffer.
/// * `base` - Segment base virtual address.
/// * `ok_cie` - Valid parent CIE virtual address.
/// * `pairs` - `(pc, fde_vaddr)` table accumulator.
/// * `next_pc` - Monotonic test PC generator.
fn append_malformed_fde_and_row_cases(
    buf: &mut Vec<u8>,
    base: usize,
    ok_cie: usize,
    pairs: &mut Vec<(u64, usize)>,
    next_pc: &mut u64,
) {
    // 1. Unmapped `fde_vaddr` (`0x99_0000`)
    pairs.push((*next_pc, 0x99_0000));
    *next_pc = next_pc.saturating_add(0x100);

    // 2. FDE `body_len < 8` (`body_len = 4`)
    let fva_short = base.saturating_add(buf.len());
    buf.extend_from_slice(&4_u32.to_le_bytes());
    buf.extend_from_slice(&4_u32.to_le_bytes());
    pairs.push((*next_pc, fva_short));
    *next_pc = next_pc.saturating_add(0x100);

    // 3. FDE `cie_delta == 0`
    let fva_zero_delta = base.saturating_add(buf.len());
    buf.extend_from_slice(&12_u32.to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf.extend_from_slice(&[0; 8]);
    pairs.push((*next_pc, fva_zero_delta));
    *next_pc = next_pc.saturating_add(0x100);

    // 4. FDE `cie_delta` underflowing `usize` (`u32::MAX`) and unmapped `cie_vaddr` (`0x10_0000` < `base`)
    for bad_delta in [u32::MAX, 0x35_0000_u32] {
        let fva = base.saturating_add(buf.len());
        buf.extend_from_slice(&20_u32.to_le_bytes());
        buf.extend_from_slice(&bad_delta.to_le_bytes());
        buf.extend_from_slice(&[0; 16]);
        pairs.push((*next_pc, fva));
        *next_pc = next_pc.saturating_add(0x100);
    }

    // 5. FDE where `lookup_pc < init_loc` (hdr maps `*next_pc`, FDE `init_loc = *next_pc + 16`)
    // and where `lookup_pc >= init_loc + addr_range` (`addr_range = 2`, lookup at `+4`):
    for (loc_add, range) in [(16_u64, 32_u64), (0, 2)] {
        let mut p = Vec::new();
        p.extend_from_slice(&(next_pc.saturating_add(loc_add)).to_le_bytes());
        p.extend_from_slice(&range.to_le_bytes());
        p.push(0);
        let fva = push_fde_record(buf, base, ok_cie, &p);
        pairs.push((*next_pc, fva));
        *next_pc = next_pc.saturating_add(0x100);
    }

    // 6. FDE with `aug_len = 99` (`fde_bytes.get(cur..)` -> `None`)
    {
        let mut p = Vec::new();
        p.extend_from_slice(&next_pc.to_le_bytes());
        p.extend_from_slice(&32_u64.to_le_bytes());
        p.push(99);
        let fva = push_fde_record(buf, base, ok_cie, &p);
        pairs.push((*next_pc, fva));
        *next_pc = next_pc.saturating_add(0x100);
    }

    // 7. Row / bytecode failures (`sp = 16`, `read_stack_u64` always `None`):
    // - empty `DW_CFA_restore_state` (`0x0b`)
    // - `cfa_reg >= 32` (`[0x0d, 40]`)
    // - `cfa_offset` underflow (`[0x13, 8]` -> `8 * -8 = -64` + `16` underflows)
    // - `cfa == 0` (`[0x13, 2]` -> `2 * -8 = -16` + `16 = 0`)
    // - `Offset` underflow (`[0x0e, 0, 0x80 | 19, 8]` -> `cfa = 16, off = -64`)
    // - `Offset` stack read failure (`[0x0e, 16, 0x80 | 19, 1]`)
    // - `ValOffset` underflow (`[0x0e, 0, 0x14, 19, 8]` -> `cfa = 16, off = -64`)
    // - `next_pc == 0` (`[0x0e, 16, 0x07, 30]` -> `x30` `Undefined` -> `0`)
    let insn_cases: &[&[u8]] = &[
        &[0x0b],
        &[0x0d, 40],
        &[0x13, 8],
        &[0x13, 2],
        &[0x0e, 0, 0x80 | 0x13, 8],
        &[0x0e, 16, 0x80 | 0x13, 1],
        &[0x0e, 0, 0x14, 19, 8],
        &[0x0e, 16, 0x07, 30],
    ];
    for ins in insn_cases {
        let mut p = Vec::new();
        p.extend_from_slice(&next_pc.to_le_bytes());
        p.extend_from_slice(&32_u64.to_le_bytes());
        p.push(0);
        p.extend_from_slice(ins);
        let fva = push_fde_record(buf, base, ok_cie, &p);
        pairs.push((*next_pc, fva));
        *next_pc = next_pc.saturating_add(0x100);
    }
}

/// Verifies [`EhFrameUnwindCursor`] termination invariants and end-to-end AAPCS64 Linux ELF
/// multi-frame stackmap root relocation (where `x19`/`x20` sit at `[CFA - 16, CFA - 8]` and
/// `[x29, x30]` sit below them at `[CFA - 48, CFA - 40]`, reproducing `Unix__init`'s minor GC!).
///
/// # Errors
/// Returns [`OlangError`] if cursor termination or Cheney minor GC promotion fails.
#[test]
fn eh_frame_unwind_cursor_relocates_aapcs64_elf_non_top_lr_and_csr_roots() -> OlangResult<()> {
    // 1. Termination guards: `prev_sp >= stack_top` on both `Aarch64` and `X86_64` + latched `self.finished`:
    let mut cur_oob_aa = EhFrameUnwindCursor::new(
        &[],
        DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, 0x1000, 0x2000, 0, 0),
        (0x1000, 0x2000),
        &|_| None,
    );
    let mut cur_oob_x64 = EhFrameUnwindCursor::new(
        &[],
        DwarfUnwindRegs::from_live_seed(StackMapArch::X86_64, 0x1000, 0x2000, 0, 0),
        (0x1000, 0x2000),
        &|_| None,
    );
    let mut cur_unmapped = EhFrameUnwindCursor::new(
        &[],
        DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, 0x1000, 0x1000, 0, 0),
        (0x1000, 0x2000),
        &|_| None,
    );
    check(
        cur_oob_aa.next_frame().is_none()
            && cur_oob_aa.next_frame().is_none()
            && cur_oob_x64.next_frame().is_none()
            && cur_unmapped.next_frame().is_none(),
        "EhFrameUnwindCursor OOB prev_sp, unmapped PC, and latched finished guards",
    )?;

    // 2. `call_sp <= prev_sp` (`cfa_offset == 0`) and `call_sp > stack_top` (`cfa_offset == 512`):
    let base = 0x50_0000_usize;
    let mut buf = Vec::new();
    let cie = push_cie_record(&mut buf, base, 0, &[1, 0, 4, 0x78, 30, 0x0c, 31, 0]);
    let mut p_zero_cfa = Vec::new();
    p_zero_cfa.extend_from_slice(&0x50_0400_u64.to_le_bytes());
    p_zero_cfa.extend_from_slice(&64_u64.to_le_bytes());
    let fde_zero = push_fde_record(&mut buf, base, cie, &p_zero_cfa);

    let mut p_huge_cfa = Vec::new();
    p_huge_cfa.extend_from_slice(&0x50_0500_u64.to_le_bytes());
    p_huge_cfa.extend_from_slice(&64_u64.to_le_bytes());
    p_huge_cfa.extend_from_slice(&[0x0e, 0x80, 0x04]); // CFA = sp + 512 (> stack_top)
    let fde_huge = push_fde_record(&mut buf, base, cie, &p_huge_cfa);
    buf.resize(0x800, 0);
    let hdr = build_eh_frame_hdr(0x51_0000, &[(0x50_0400, fde_zero), (0x50_0500, fde_huge)]);
    let m = [EhFrameModule {
        hdr_base_addr: 0x51_0000,
        hdr_bytes: &hdr,
        load_segments: vec![EhModuleSegment {
            base_addr: base,
            bytes: &buf,
        }],
    }];
    let mut c_eq = EhFrameUnwindCursor::new(
        &m,
        DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, 0x50_0404, 0x1000, 0, 0x50_0410),
        (0x1000, 0x1080),
        &|_| Some(0x50_0410),
    );
    let mut c_gt = EhFrameUnwindCursor::new(
        &m,
        DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, 0x50_0504, 0x1000, 0, 0x50_0410),
        (0x1000, 0x1080),
        &|_| Some(0x50_0410),
    );
    check(
        c_eq.next_frame().is_none() && c_gt.next_frame().is_none(),
        "EhFrameUnwindCursor rejects call_sp <= prev_sp and call_sp > stack_top",
    )?;

    verify_aapcs64_three_frame_gc_relocation()
}

/// Builds the 3-frame AAPCS64 ELF `(eh_buf, hdr_bytes, FrametableRegistry)` fixture where
/// `Unix__entry` (`0x60_0500`) saves `x30` below `x19..x22` at `[CFA - 40]`.
///
/// # Returns
/// Tuple `(eh_buf, hdr_bytes, FrametableRegistry)`.
fn build_aapcs64_three_frame_fixture() -> (Vec<u8>, Vec<u8>, FrametableRegistry) {
    let base = 0x60_0000_usize;
    let mut buf = Vec::new();
    let cie = push_cie_record(&mut buf, base, 0, &[1, 0, 4, 0x78, 30, 0x0c, 31, 0]);

    let mut f0 = Vec::new();
    f0.extend_from_slice(&0x60_0400_u64.to_le_bytes());
    f0.extend_from_slice(&64_u64.to_le_bytes());
    f0.extend_from_slice(&[0x0e, 32, 0x80 | 0x13, 1, 0x80 | 0x1d, 4, 0x80 | 0x1e, 3]);
    let fde0 = push_fde_record(&mut buf, base, cie, &f0);

    let mut f1 = Vec::new();
    f1.extend_from_slice(&0x60_0500_u64.to_le_bytes());
    f1.extend_from_slice(&128_u64.to_le_bytes());
    f1.extend_from_slice(&[0x0e, 128, 0x80 | 0x1d, 6, 0x80 | 0x1e, 5]);
    let fde1 = push_fde_record(&mut buf, base, cie, &f1);

    let mut f2 = Vec::new();
    f2.extend_from_slice(&0x60_0600_u64.to_le_bytes());
    f2.extend_from_slice(&64_u64.to_le_bytes());
    f2.extend_from_slice(&[0x0e, 32, 0x07, 30]);
    let fde2 = push_fde_record(&mut buf, base, cie, &f2);
    buf.resize(0x1000, 0);

    let hdr = build_eh_frame_hdr(
        0x61_0000,
        &[(0x60_0400, fde0), (0x60_0500, fde1), (0x60_0600, fde2)],
    );
    let mut reg = FrametableRegistry::with_arch(StackMapArch::Aarch64);
    reg.register_call_site_record(&CallSiteRecord {
        patchpoint_id: STATEPOINT_PATCHPOINT_ID,
        function_addr: 0x60_0500,
        return_pc: 0x60_0540,
        frame_size_bytes: 128,
        calling_conv: 0,
        flags: 0,
        relocations: vec![
            GcRelocationPair {
                base: StackMapLocation::Indirect {
                    base: StackSlotBase::StackPointer,
                    byte_offset: 16,
                    byte_size: 8,
                },
                derived: StackMapLocation::Indirect {
                    base: StackSlotBase::StackPointer,
                    byte_offset: 16,
                    byte_size: 8,
                },
            },
            GcRelocationPair {
                base: StackMapLocation::Indirect {
                    base: StackSlotBase::StackPointer,
                    byte_offset: 16,
                    byte_size: 8,
                },
                derived: StackMapLocation::Indirect {
                    base: StackSlotBase::StackPointer,
                    byte_offset: 24,
                    byte_size: 8,
                },
            },
        ],
        callee_saved_live_outs: vec![19],
    });
    (buf, hdr, reg)
}

/// Builds a 3-frame AAPCS64 ELF stack (`gc_helper` -> `Callback__register_exception` -> `Unix__entry`)
/// where `x30` is saved below `x19..x22` (`CFA - 40`) and verifies Cheney minor GC promotion.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_aapcs64_three_frame_gc_relocation() -> OlangResult<()> {
    let mem = SimulatedMemoryPort::new();
    let arena = mem.allocate_arena(16_384, 4096)?;
    let mut caml_ds = CamlDomainState::from_minor_arena(DomainId(0), arena);
    let mut stats = MinorGcStats::default();
    let two = Wosize::new(2)?;
    // SAFETY: Allocating two distinct young nursery blocks on `caml_ds`.
    let (young_exn, young_x19) = unsafe {
        let a = try_alloc_young(
            &mut caml_ds,
            two,
            BlockTag::Structured(0),
            RuntimeValue::from_i64_wrapping(101).raw(),
            &mut stats,
        )?
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "eh-frame-test",
            reason: String::from("young_exn"),
        })?;
        let b = try_alloc_young(
            &mut caml_ds,
            two,
            BlockTag::Structured(0),
            RuntimeValue::from_i64_wrapping(202).raw(),
            &mut stats,
        )?
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "eh-frame-test",
            reason: String::from("young_x19"),
        })?;
        (a, b)
    };

    let (buf, hdr, reg) = build_aapcs64_three_frame_fixture();
    let modules = [EhFrameModule {
        hdr_base_addr: 0x61_0000,
        hdr_bytes: &hdr,
        load_segments: vec![EhModuleSegment {
            base_addr: 0x60_0000,
            bytes: &buf,
        }],
    }];
    let mut stack = [0_u64; 28];
    let low = stack.as_mut_ptr().expose_provenance();
    let high = low.saturating_add(size_of_val(&stack));
    for (idx, val) in [
        (0_usize, u64::try_from(low.saturating_add(112)).unwrap_or(0)),
        (1, 0x60_0540),
        (3, young_x19.raw()),
        (6, young_exn.raw()),
        (7, young_exn.raw().wrapping_add(8)),
        (14, u64::try_from(low.saturating_add(192)).unwrap_or(0)),
        (15, 0x60_0610),
    ] {
        if let Some(slot) = stack.get_mut(idx) {
            *slot = val;
        }
    }

    let seed = DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, 0x60_0410, low, low, 0);
    let read_stk = |addr: usize| -> Option<u64> {
        (addr.trailing_zeros() >= 3 && addr >= low && addr.saturating_add(8) <= high)
            // SAFETY: `addr` is 8-byte aligned within `stack` (`[low .. high)`).
            .then(|| unsafe { core::ptr::with_exposed_provenance::<u64>(addr).read() })
    };
    let mut cursor = EhFrameUnwindCursor::new(&modules, seed, (low, high), &read_stk);
    let mut slots = Vec::new();
    let mut derived = Vec::new();
    // SAFETY: `stack` is pinned across cursor walking and Cheney minor GC promotion.
    unsafe {
        reg.walk_frames_with_cursor(&mut cursor, StackMapArch::Aarch64, &mut slots, &mut derived);
    }
    check(
        slots.len() == 2 && derived.len() == 1 && cursor.next_frame().is_none(),
        "AAPCS64 .eh_frame cursor resolved non-top-LR frame [sp + 16], derived [sp + 24], and spilled x19",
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
    // SAFETY: Promoting `young_exn` and `young_x19` and fixing up derived pointer `[sp + 24]`.
    unsafe {
        collect_minor(&mut caml_ds, &mut major, &mut bundle, &mut stats)?;
        apply_post_promotion_fixups(&derived);
        mem.release_arena(arena)?;
    }
    let promoted_x19 = stack.get(3).copied().unwrap_or(0);
    let promoted_exn = stack.get(6).copied().unwrap_or(0);
    let promoted_der = stack.get(7).copied().unwrap_or(0);
    check(
        promoted_x19 != young_x19.raw()
            && promoted_exn != young_exn.raw()
            && major.has_block_raw(promoted_x19)
            && major.has_block_raw(promoted_exn)
            && promoted_der == promoted_exn.wrapping_add(8),
        "Cheney minor GC promoted AAPCS64 ELF non-top-LR stack roots and spilled x19 CSR slot",
    )
}

/// Static `.pdata` fixture entry returned by [`fake_win64_lookup`] for registered test PCs.
static FAKE_WIN64_PDATA_ENTRY: olang_rt::gc_minor::PeRuntimeFunctionX64 =
    olang_rt::gc_minor::PeRuntimeFunctionX64 {
        begin_address: 0x1000,
        end_address: 0x1100,
        unwind_data: 0x2000,
    };

/// Deterministic `.pdata` lookup double resolving PCs in `0x50_1000 ..= 0x50_1004`.
///
/// # Arguments
/// * `control_pc` - Candidate return PC.
/// * `image_base` - Output image base pointer.
///
/// # Returns
/// Pointer to [`FAKE_WIN64_PDATA_ENTRY`] for `0x50_1000 ..= 0x50_1004`, else `NULL`.
///
/// # Safety
/// `image_base` must point to a valid writable `u64` slot whenever `control_pc` is in range.
unsafe fn fake_win64_lookup(
    control_pc: u64,
    image_base: *mut u64,
) -> *const olang_rt::gc_minor::PeRuntimeFunctionX64 {
    if (0x50_1000..=0x50_1004).contains(&control_pc) {
        // SAFETY: Caller passes a valid `image_base` output slot.
        unsafe {
            *image_base = 0x50_0000;
        }
        &raw const FAKE_WIN64_PDATA_ENTRY
    } else {
        core::ptr::null()
    }
}

/// Deterministic `RtlVirtualUnwind` double exercising every `Win64VirtualUnwindCursor` step and guard branch.
///
/// # Arguments
/// * `_image_base` - Simulated module image base.
/// * `control_pc` - Current frame `Rip`.
/// * `_fn_entry` - Simulated `.pdata` entry.
/// * `ctx` - Mutable [`olang_rt::gc_minor::Win64UnwindContext`] updated to the simulated caller frame.
/// * `nv_ptrs` - Mutable [`olang_rt::gc_minor::Win64NonvolatileContextPointers`] receiving CSR spill addresses.
///
/// # Safety
/// `ctx` and `nv_ptrs` must be non-null, properly aligned, and uniquely borrowed for the call duration.
unsafe fn fake_win64_unwind(
    _image_base: u64,
    control_pc: u64,
    _fn_entry: *const olang_rt::gc_minor::PeRuntimeFunctionX64,
    ctx: *mut olang_rt::gc_minor::Win64UnwindContext,
    nv_ptrs: *mut olang_rt::gc_minor::Win64NonvolatileContextPointers,
) {
    // SAFETY: Caller supplies valid `ctx` and `nv_ptrs` pointers.
    let (ctx_ref, nv_ref) = unsafe { (&mut *ctx, &mut *nv_ptrs) };
    let [_, _, _, _, stack_slot, frame_slot, ..] = &mut ctx_ref.gpr;
    let cur_sp = *stack_slot;
    match control_pc {
        0x50_1000 => {
            *stack_slot = cur_sp.saturating_add(16);
            *frame_slot = cur_sp.saturating_add(24);
            ctx_ref.rip = 0x50_1001;
            let spill_ptr =
                core::ptr::without_provenance_mut::<u64>(usize::try_from(cur_sp).unwrap_or(0));
            let [_, _, _, slot_bx, ..] = &mut nv_ref.integer_context;
            *slot_bx = spill_ptr;
        }
        0x50_1001 => {
            *stack_slot = cur_sp.saturating_add(16);
            ctx_ref.rip = 0x50_9999;
        }
        0x50_1002 => {
            ctx_ref.rip = 0;
        }
        0x50_1003 => {
            *stack_slot = cur_sp.saturating_sub(64);
            ctx_ref.rip = 0x50_1001;
        }
        _ => {
            *stack_slot = cur_sp.saturating_add(4096);
            ctx_ref.rip = 0x50_1001;
        }
    }
}

/// Simulated `Rsp` returned by [`fake_win64_capture`].
static FAKE_WIN64_CAPTURE_SP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Simulated `Rip` returned by [`fake_win64_capture`].
static FAKE_WIN64_CAPTURE_PC: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Deterministic `RtlCaptureContext` double populating `Rsp` and `Rip` from atomic test slots.
///
/// # Arguments
/// * `ctx` - Mutable [`olang_rt::gc_minor::Win64UnwindContext`] receiving simulated live registers.
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
unsafe extern "system" fn fake_win64_capture(ctx: *mut olang_rt::gc_minor::Win64UnwindContext) {
    // SAFETY: Caller supplies a valid writable `Win64UnwindContext`.
    let ctx_ref = unsafe { &mut *ctx };
    let [_, _, _, _, stack_slot, ..] = &mut ctx_ref.gpr;
    *stack_slot = FAKE_WIN64_CAPTURE_SP.load(std::sync::atomic::Ordering::Relaxed);
    ctx_ref.rip = FAKE_WIN64_CAPTURE_PC.load(std::sync::atomic::Ordering::Relaxed);
}

/// Constructs a fresh [`olang_rt::gc_minor::Win64UnwindBackend`] wired to [`fake_win64_capture`],
/// [`fake_win64_lookup`], and [`fake_win64_unwind`].
///
/// # Returns
/// Simulated [`olang_rt::gc_minor::Win64UnwindBackend`].
const fn make_fake_win64_backend() -> olang_rt::gc_minor::Win64UnwindBackend {
    olang_rt::gc_minor::Win64UnwindBackend {
        capture_fn: fake_win64_capture,
        lookup_fn: fake_win64_lookup,
        virtual_unwind_fn: fake_win64_unwind,
    }
}

/// Exercises paused Win64 Frame-0 leaf (`raw_switch_stacks` without `.pdata`) `[RSP]` return-address unwinding.
///
/// # Errors
/// Returns [`OlangError`] if Frame-0 leaf `[RSP]` unwinding fails to recover the caller frame.
fn verify_win64_leaf_frame0_unwind() -> OlangResult<()> {
    use olang_rt::arch::{
        MachineContext, record_paused_context_for_sp, remove_paused_context_for_sp,
    };
    use olang_rt::gc_minor::Win64VirtualUnwindCursor;

    let mut leaf_stk = [0_u64; 8];
    if let Some(s0) = leaf_stk.first_mut() {
        *s0 = 0x50_1001;
    }
    let leaf_low = leaf_stk.as_ptr().expose_provenance();
    let leaf_high = leaf_low.saturating_add(size_of_val(&leaf_stk));
    let leaf_mc = MachineContext::from_pc_sp_fp_lr_for_arch(
        StackMapArch::X86_64Win64,
        0x1234,
        leaf_low,
        0,
        0,
    );
    record_paused_context_for_sp(leaf_low, leaf_mc);
    // SAFETY: `[leaf_low .. leaf_high)` lies inside `leaf_stk`.
    let leaf_cur_opt = unsafe {
        Win64VirtualUnwindCursor::try_from_range_with_backend(
            leaf_low,
            leaf_high,
            make_fake_win64_backend(),
        )
    };
    remove_paused_context_for_sp(leaf_low);
    check(
        leaf_cur_opt.is_some_and(|mut lc| {
            lc.next_frame().is_some_and(|f| {
                f.return_pc == 0x50_1001 && f.call_sp == leaf_low.saturating_add(8)
            })
        }),
        "Win64VirtualUnwindCursor unwinds Frame-0 leaf [RSP] return address when .pdata is absent",
    )
}

/// Exercises paused-fiber [`MachineContext`](olang_rt::arch::MachineContext) seeding and
/// [`Win64VirtualUnwindCursor::seeded_with_backend`](olang_rt::gc_minor::Win64VirtualUnwindCursor::seeded_with_backend)
/// termination branches.
///
/// # Arguments
/// * `low` - Lower stack bound inside `live_stk`.
/// * `high` - Upper stack bound inside `live_stk`.
///
/// # Errors
/// Returns [`OlangError`] if any paused-fiber or seeded guard branch deviates.
fn verify_win64_paused_and_seeded_guards(low: usize, high: usize) -> OlangResult<()> {
    use olang_rt::arch::{
        MachineContext, record_paused_context_for_sp, remove_paused_context_for_sp,
    };
    use olang_rt::gc_minor::Win64VirtualUnwindCursor;

    let mut mc = MachineContext::zeroed();
    let [_, frame_slot, _, _, _, _, _, _, stack_slot, pc_slot, ..] = &mut mc.words;
    *frame_slot = u64::try_from(low.saturating_add(24)).unwrap_or(0);
    *stack_slot = u64::try_from(low).unwrap_or(0);
    *pc_slot = 0x50_1000;
    let mut bad_low_mc = mc;
    let [_, _, _, _, _, _, _, _, bad_sp_slot, ..] = &mut bad_low_mc.words;
    *bad_sp_slot = u64::try_from(low.saturating_sub(8)).unwrap_or(0);
    record_paused_context_for_sp(low, bad_low_mc);
    // SAFETY: `bad_low_mc` has `rsp < low`, which is rejected before any stack dereference.
    let bad_underflow = unsafe {
        Win64VirtualUnwindCursor::try_from_range_with_backend(low, high, make_fake_win64_backend())
    };
    record_paused_context_for_sp(low, mc);
    // SAFETY: `[low .. high)` lies inside `live_stk`.
    let paused_res = unsafe {
        let bad_top = Win64VirtualUnwindCursor::try_from_range_with_backend(
            low,
            low.saturating_add(4),
            make_fake_win64_backend(),
        );
        let good = Win64VirtualUnwindCursor::try_from_range_with_backend(
            low,
            high,
            make_fake_win64_backend(),
        );
        (bad_top, good)
    };
    remove_paused_context_for_sp(low);
    let (bad_paused, Some(mut cur)) = paused_res else {
        return check(false, "expected paused-fiber Win64VirtualUnwindCursor");
    };
    let f0 = cur.next_frame();
    let f1 = cur.next_frame();
    let f2 = cur.next_frame();
    let f3 = cur.next_frame();
    check(
        bad_underflow.is_none()
            && bad_paused.is_none()
            && f0
                .as_ref()
                .is_some_and(|f| f.return_pc == 0x50_1001 && f.saved_csr_slots.len() == 1)
            && f1.as_ref().is_some_and(|f| f.return_pc == 0x50_9999)
            && f2.is_none()
            && f3.is_none(),
        "paused-fiber Win64VirtualUnwindCursor walks caller frames, unregistered stop, and idempotent finish",
    )?;
    verify_win64_leaf_frame0_unwind()?;

    let sp_below = u64::try_from(low.saturating_sub(8)).unwrap_or(0);
    let sp_mid = u64::try_from(low.saturating_add(16)).unwrap_or(0);
    let sp_end = u64::try_from(high).unwrap_or(0);
    for mut edge_cur in [
        Win64VirtualUnwindCursor::seeded_with_backend(
            0,
            sp_mid,
            (low, high),
            make_fake_win64_backend(),
        ),
        Win64VirtualUnwindCursor::seeded_with_backend(
            0x50_1000,
            sp_below,
            (low, high),
            make_fake_win64_backend(),
        ),
        Win64VirtualUnwindCursor::seeded_with_backend(
            0x50_1000,
            sp_end,
            (low, high),
            make_fake_win64_backend(),
        ),
        Win64VirtualUnwindCursor::seeded_with_backend(
            0x50_1002,
            sp_mid,
            (low, high),
            make_fake_win64_backend(),
        ),
        Win64VirtualUnwindCursor::seeded_with_backend(
            0x50_1003,
            sp_mid,
            (low, high),
            make_fake_win64_backend(),
        ),
        Win64VirtualUnwindCursor::seeded_with_backend(
            0x50_1004,
            sp_mid,
            (low, high),
            make_fake_win64_backend(),
        ),
    ] {
        check(
            edge_cur.next_frame().is_some()
                && edge_cur.next_frame().is_none()
                && edge_cur.next_frame().is_none(),
            "Win64VirtualUnwindCursor guard termination branch",
        )?;
    }
    Ok(())
}

/// Exercises every branch of [`olang_rt::gc_minor::Win64VirtualUnwindCursor`] across all hosts.
///
/// # Errors
/// Returns [`OlangError`] if any cursor step or termination branch deviates.
#[test]
fn win64_virtual_unwind_cursor_covers_all_branches() -> OlangResult<()> {
    use olang_rt::gc_minor::Win64VirtualUnwindCursor;
    use std::sync::atomic::Ordering;

    let live_stk = [0_u64; 10];
    let base = live_stk.as_ptr().expose_provenance();
    let low = base.saturating_add(16);
    let high = base.saturating_add(size_of_val(&live_stk));
    let cap_sp = u64::try_from(base).unwrap_or(0);
    FAKE_WIN64_CAPTURE_SP.store(cap_sp, Ordering::Relaxed);
    FAKE_WIN64_CAPTURE_PC.store(0x50_1000, Ordering::Relaxed);
    // SAFETY: `live_stk` bounds and synthetic rejection bounds are validated before any stack dereference.
    unsafe {
        check(
            Win64VirtualUnwindCursor::try_from_range_with_backend(
                base.saturating_sub(16),
                high,
                make_fake_win64_backend(),
            )
            .is_none()
                && Win64VirtualUnwindCursor::try_from_range_with_backend(
                    low,
                    low,
                    make_fake_win64_backend(),
                )
                .is_none()
                && Win64VirtualUnwindCursor::try_from_range_with_backend(
                    low,
                    base.saturating_add(200 * 1024 * 1024),
                    make_fake_win64_backend(),
                )
                .is_none()
                && Win64VirtualUnwindCursor::try_from_range_with_backend(
                    base.saturating_add(128 * 1024),
                    base.saturating_add(192 * 1024),
                    make_fake_win64_backend(),
                )
                .is_none(),
            "capture range guards reject out-of-bounds spans",
        )?;

        for bad_pc in [0_u64, 0x1234, 0x50_1002, 0x50_1003, 0x50_1004] {
            FAKE_WIN64_CAPTURE_PC.store(bad_pc, Ordering::Relaxed);
            check(
                Win64VirtualUnwindCursor::try_from_range_with_backend(
                    low,
                    high,
                    make_fake_win64_backend(),
                )
                .is_none(),
                "capture unwind loop rejects zero/unregistered/non-monotonic/out-of-top frames",
            )?;
        }

        FAKE_WIN64_CAPTURE_PC.store(0x50_1000, Ordering::Relaxed);
        let Some(mut cap_cur) = Win64VirtualUnwindCursor::try_from_range_with_backend(
            low,
            high,
            make_fake_win64_backend(),
        ) else {
            return check(
                false,
                "expected multi-step captured Win64VirtualUnwindCursor",
            );
        };
        check(
            cap_cur
                .next_frame()
                .is_some_and(|f| f.return_pc == 0x50_9999 && f.saved_csr_slots.len() == 1)
                && cap_cur.next_frame().is_none()
                && cap_cur.next_frame().is_none(),
            "multi-step captured Win64VirtualUnwindCursor anchored and terminated",
        )?;
    }

    verify_win32_teb_gating_and_blocking_caller_unwind(base, low, high)?;
    verify_win64_paused_and_seeded_guards(low, high)?;
    verify_win_arm64_virtual_unwind_cursor_all_branches()
}

/// Exercises [`olang_rt::gc_minor::win32_range_allows_host_unwind`], TEB-gated
/// [`olang_rt::gc_minor::Win64VirtualUnwindCursor::try_from_range_with_teb_and_backend`], and
/// [`olang_rt::gc_minor::unwind_win64_blocking_caller_with_backend`].
///
/// # Arguments
/// * `base` - Base address of `live_stk`.
/// * `low` - Lower stack bound inside `live_stk`.
/// * `high` - Upper stack bound inside `live_stk`.
///
/// # Errors
/// Returns [`OlangError`] if any TEB range guard or `.pdata` blocking-caller unwind branch deviates.
fn verify_win32_teb_gating_and_blocking_caller_unwind(
    base: usize,
    low: usize,
    high: usize,
) -> OlangResult<()> {
    use olang_rt::gc_minor::{Win32UnwindSeedKind, Win64VirtualUnwindCursor};

    /// Exercises derived [`Clone`] on [`Copy`] domain enums without triggering `clippy::clone_on_copy`.
    ///
    /// # Arguments
    /// * `val` - Reference to a `Clone` value.
    ///
    /// # Returns
    /// Cloned value via `<T as Clone>::clone`.
    fn clone_bound<T: Clone>(val: &T) -> T {
        val.clone()
    }

    let paused_kind = clone_bound(&Win32UnwindSeedKind::PausedMachineContext);
    let live_kind = clone_bound(&Win32UnwindSeedKind::LiveCaptureContext);
    // SAFETY: `live_stk` bounds `[base .. high)` remain pinned on the caller stack.
    unsafe {
        check(
            !olang_rt::gc_minor::win32_range_allows_host_unwind(paused_kind, (high, low), None)
                && olang_rt::gc_minor::win32_range_allows_host_unwind(
                    paused_kind,
                    (low, high),
                    Some((0x2000, 0x1000)),
                )
                && !olang_rt::gc_minor::win32_range_allows_host_unwind(
                    live_kind,
                    (low, high),
                    Some((high, low.saturating_add(8))),
                )
                && !olang_rt::gc_minor::win32_range_allows_host_unwind(
                    live_kind,
                    (low, high),
                    Some((high.saturating_sub(8), low)),
                )
                && olang_rt::gc_minor::win32_range_allows_host_unwind(
                    live_kind,
                    (low, high),
                    Some((high, base)),
                )
                && Win64VirtualUnwindCursor::try_from_range_with_teb_and_backend(
                    low,
                    high,
                    Some((high.saturating_sub(8), low)),
                    make_fake_win64_backend(),
                )
                .is_none(),
            "win32_range_allows_host_unwind and TEB-gated Win64VirtualUnwindCursor reject cross-stack ranges",
        )?;
        let (empty_sp, empty_mc) = olang_rt::gc_minor::unwind_win64_blocking_caller_with_backend(
            low,
            (high, low),
            None,
            make_fake_win64_backend(),
        );
        let (fail_sp, fail_mc) = olang_rt::gc_minor::unwind_win64_blocking_caller_with_backend(
            low,
            (base, high),
            Some((high.saturating_sub(8), low)),
            make_fake_win64_backend(),
        );
        let (ok_sp, ok_mc) = olang_rt::gc_minor::unwind_win64_blocking_caller_with_backend(
            low,
            (base, high),
            Some((high, base)),
            make_fake_win64_backend(),
        );
        check(
            empty_sp == low
                && empty_mc.is_none()
                && fail_sp == low
                && fail_mc.is_none()
                && ok_sp > low
                && ok_mc.is_some_and(|m| {
                    let [_, _, _, _, _, _, _, _, _, rip_w, ..] = m.words;
                    rip_w == 0x50_9998
                }),
            "unwind_win64_blocking_caller_with_backend covers empty, rejected, and 2-frame unwound caller",
        )
    }
}

/// Static `.pdata` fixture entry returned by [`fake_win_arm64_lookup`] for registered test PCs.
static FAKE_WIN_ARM64_PDATA_ENTRY: olang_rt::gc_minor::PeRuntimeFunctionArm64 =
    olang_rt::gc_minor::PeRuntimeFunctionArm64 {
        begin_address: 0x1000,
        unwind_data: 0x2000,
    };

/// Deterministic Windows `ARM64` `.pdata` lookup double resolving PCs in `0x70_1000 ..= 0x70_1060`.
///
/// # Arguments
/// * `control_pc` - Candidate lookup PC.
/// * `image_base` - Output image base pointer.
///
/// # Returns
/// Pointer to [`FAKE_WIN_ARM64_PDATA_ENTRY`] for `0x70_1000 ..= 0x70_1060`, else `NULL`.
///
/// # Safety
/// `image_base` must point to a valid writable `u64` slot whenever `control_pc` is in range.
unsafe fn fake_win_arm64_lookup(
    control_pc: u64,
    image_base: *mut u64,
) -> *const olang_rt::gc_minor::PeRuntimeFunctionArm64 {
    if (0x70_1000..=0x70_1060).contains(&control_pc) {
        // SAFETY: Caller passes a valid `image_base` output slot.
        unsafe {
            *image_base = 0x70_0000;
        }
        &raw const FAKE_WIN_ARM64_PDATA_ENTRY
    } else {
        core::ptr::null()
    }
}

/// Deterministic Windows `ARM64` `RtlVirtualUnwind` double exercising every step and guard branch.
///
/// # Arguments
/// * `_image_base` - Simulated module image base.
/// * `control_pc` - Current lookup PC (`cur_pc` on Frame 0, `return_pc - 4` on caller frames).
/// * `_fn_entry` - Simulated `.pdata` entry.
/// * `ctx` - Mutable [`olang_rt::gc_minor::WinArm64UnwindContext`] updated to the simulated caller frame.
/// * `nv_ptrs` - Mutable [`olang_rt::gc_minor::WinArm64NonvolatileContextPointers`] receiving CSR spill addresses.
///
/// # Safety
/// `ctx` and `nv_ptrs` must be non-null, properly aligned, and uniquely borrowed for the call duration.
unsafe fn fake_win_arm64_unwind(
    _image_base: u64,
    control_pc: u64,
    _fn_entry: *const olang_rt::gc_minor::PeRuntimeFunctionArm64,
    ctx: *mut olang_rt::gc_minor::WinArm64UnwindContext,
    nv_ptrs: *mut olang_rt::gc_minor::WinArm64NonvolatileContextPointers,
) {
    // SAFETY: Caller supplies valid `ctx` and `nv_ptrs` pointers.
    let (ctx_ref, nv_ref) = unsafe { (&mut *ctx, &mut *nv_ptrs) };
    let cur_sp = ctx_ref.sp;
    match control_pc {
        0x70_1000 => {
            // 0-byte `.pdata` frame advancing `pc` while keeping `sp == cur_sp` (exercises `next_sp == cur_sp && pc != cur_pc`):
            ctx_ref.pc = 0x70_1014;
        }
        0x70_1010 => {
            ctx_ref.sp = cur_sp.saturating_add(16);
            ctx_ref.fp = cur_sp.saturating_add(24);
            ctx_ref.pc = 0x70_1024;
            let spill_ptr =
                core::ptr::without_provenance_mut::<u64>(usize::try_from(cur_sp).unwrap_or(0));
            let [slot_x19, ..] = &mut nv_ref.integer_context;
            *slot_x19 = spill_ptr;
        }
        0x70_1020 => {
            ctx_ref.sp = cur_sp.saturating_add(16);
            ctx_ref.pc = 0x70_9999;
        }
        0x70_1030 => {
            ctx_ref.pc = 0;
        }
        0x70_1040 => {
            ctx_ref.sp = cur_sp.saturating_sub(64);
            ctx_ref.pc = 0x70_1024;
        }
        0x70_1050 | 0x70_1054 => {
            // Stalled `next_sp == cur_sp && next_pc == cur_pc`:
            ctx_ref.pc = 0x70_1054;
        }
        _ => {
            ctx_ref.sp = cur_sp.saturating_add(4096);
            ctx_ref.pc = 0x70_1024;
        }
    }
}

/// Simulated `Sp` returned by [`fake_win_arm64_capture`].
static FAKE_WIN_ARM64_CAPTURE_SP: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Simulated `Pc` returned by [`fake_win_arm64_capture`].
static FAKE_WIN_ARM64_CAPTURE_PC: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Simulated `Lr` returned by [`fake_win_arm64_capture`].
static FAKE_WIN_ARM64_CAPTURE_LR: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Deterministic Windows `ARM64` `RtlCaptureContext` double populating `Sp`, `Pc`, and `Lr`.
///
/// # Arguments
/// * `ctx` - Mutable [`olang_rt::gc_minor::WinArm64UnwindContext`] receiving simulated live registers.
///
/// # Safety
/// `ctx` must be a valid non-null writable pointer.
unsafe extern "system" fn fake_win_arm64_capture(
    ctx: *mut olang_rt::gc_minor::WinArm64UnwindContext,
) {
    // SAFETY: Caller supplies a valid writable `WinArm64UnwindContext`.
    let ctx_ref = unsafe { &mut *ctx };
    ctx_ref.sp = FAKE_WIN_ARM64_CAPTURE_SP.load(std::sync::atomic::Ordering::Relaxed);
    ctx_ref.pc = FAKE_WIN_ARM64_CAPTURE_PC.load(std::sync::atomic::Ordering::Relaxed);
    ctx_ref.lr = FAKE_WIN_ARM64_CAPTURE_LR.load(std::sync::atomic::Ordering::Relaxed);
}

/// Constructs a simulated [`olang_rt::gc_minor::WinArm64UnwindBackend`].
///
/// # Returns
/// Simulated [`olang_rt::gc_minor::WinArm64UnwindBackend`].
const fn make_fake_win_arm64_backend() -> olang_rt::gc_minor::WinArm64UnwindBackend {
    olang_rt::gc_minor::WinArm64UnwindBackend {
        capture_fn: fake_win_arm64_capture,
        lookup_fn: fake_win_arm64_lookup,
        virtual_unwind_fn: fake_win_arm64_unwind,
    }
}

/// Exercises live-capture range guards and multi-step `.pdata` anchoring in
/// [`olang_rt::gc_minor::WinArm64VirtualUnwindCursor`].
///
/// # Arguments
/// * `base` - Base stack pointer simulated by [`fake_win_arm64_capture`].
/// * `low` - Lower requested stack bound inside `live_stk`.
/// * `high` - Upper requested stack bound inside `live_stk`.
///
/// # Errors
/// Returns [`OlangError`] if any Windows `ARM64` capture range or step guard deviates.
fn verify_win_arm64_capture_and_range_guards(
    base: usize,
    low: usize,
    high: usize,
) -> OlangResult<()> {
    use olang_rt::gc_minor::WinArm64VirtualUnwindCursor;
    use std::sync::atomic::Ordering;

    FAKE_WIN_ARM64_CAPTURE_SP.store(u64::try_from(base).unwrap_or(0), Ordering::Relaxed);
    FAKE_WIN_ARM64_CAPTURE_PC.store(0x70_1000, Ordering::Relaxed);
    FAKE_WIN_ARM64_CAPTURE_LR.store(0, Ordering::Relaxed);
    // SAFETY: `live_stk` bounds and synthetic rejection bounds are validated before any dereference.
    unsafe {
        check(
            WinArm64VirtualUnwindCursor::try_from_range_with_backend(
                base.saturating_sub(16),
                high,
                make_fake_win_arm64_backend(),
            )
            .is_none()
                && WinArm64VirtualUnwindCursor::try_from_range_with_backend(
                    low,
                    low,
                    make_fake_win_arm64_backend(),
                )
                .is_none()
                && WinArm64VirtualUnwindCursor::try_from_range_with_backend(
                    low,
                    base.saturating_add(200 * 1024 * 1024),
                    make_fake_win_arm64_backend(),
                )
                .is_none()
                && WinArm64VirtualUnwindCursor::try_from_range_with_backend(
                    base.saturating_add(128 * 1024),
                    base.saturating_add(192 * 1024),
                    make_fake_win_arm64_backend(),
                )
                .is_none(),
            "WinArm64 capture range guards reject out-of-bounds and >64KiB spans",
        )?;

        for (bad_pc, bad_lr) in [
            (0_u64, 0_u64),
            (0x1234, 0),
            (0x1234, 0x1234),
            (0x1234, 0x5678),
            (0x70_1030, 0),
            (0x70_1040, 0),
            (0x70_1054, 0),
            (0x70_1060, 0),
        ] {
            FAKE_WIN_ARM64_CAPTURE_PC.store(bad_pc, Ordering::Relaxed);
            FAKE_WIN_ARM64_CAPTURE_LR.store(bad_lr, Ordering::Relaxed);
            check(
                WinArm64VirtualUnwindCursor::try_from_range_with_backend(
                    low,
                    high,
                    make_fake_win_arm64_backend(),
                )
                .is_none(),
                "WinArm64 capture loop rejects zero/leaf-bad-lr/unregistered-frame1/non-monotonic/OOB frames",
            )?;
        }

        FAKE_WIN_ARM64_CAPTURE_PC.store(0x70_1000, Ordering::Relaxed);
        let Some(mut cap_cur) = WinArm64VirtualUnwindCursor::try_from_range_with_backend(
            low,
            high,
            make_fake_win_arm64_backend(),
        ) else {
            return check(
                false,
                "expected multi-step captured WinArm64VirtualUnwindCursor",
            );
        };
        check(
            cap_cur
                .next_frame()
                .is_some_and(|f| f.return_pc == 0x70_9999 && f.saved_csr_slots.len() == 1)
                && cap_cur.next_frame().is_none()
                && cap_cur.next_frame().is_none(),
            "multi-step captured WinArm64VirtualUnwindCursor anchored and terminated",
        )
    }
}

/// Exercises paused-fiber Frame-0 leaf `LR` unwinding and seeded termination guards in
/// [`olang_rt::gc_minor::WinArm64VirtualUnwindCursor`].
///
/// # Arguments
/// * `low` - Lower requested stack bound inside `live_stk`.
/// * `high` - Upper requested stack bound inside `live_stk`.
///
/// # Errors
/// Returns [`OlangError`] if any paused-fiber leaf or seeded termination guard deviates.
fn verify_win_arm64_paused_leaf_and_seeded_guards(low: usize, high: usize) -> OlangResult<()> {
    use olang_rt::arch::{
        MachineContext, record_paused_context_with_ptr_for_sp, remove_paused_context_for_sp,
    };
    use olang_rt::gc_minor::WinArm64VirtualUnwindCursor;

    let mut bad_arm_low = MachineContext::from_pc_sp_fp_lr_for_arch(
        StackMapArch::Aarch64,
        0x1234,
        low.saturating_sub(16),
        low.saturating_add(24),
        0x70_1014,
    );
    record_paused_context_with_ptr_for_sp(low, bad_arm_low, &raw mut bad_arm_low);
    // SAFETY: `bad_arm_low` has `sp < low`, rejected before any stack dereference.
    let bad_arm_underflow = unsafe {
        WinArm64VirtualUnwindCursor::try_from_range_with_teb_and_backend(
            low,
            high,
            Some((high, low)),
            make_fake_win_arm64_backend(),
        )
    };
    let mut bad_arm_top_mc = MachineContext::from_pc_sp_fp_lr_for_arch(
        StackMapArch::Aarch64,
        0x1234,
        low.saturating_add(8),
        low.saturating_add(24),
        0x70_1014,
    );
    record_paused_context_with_ptr_for_sp(low, bad_arm_top_mc, &raw mut bad_arm_top_mc);
    // SAFETY: `bad_arm_top_mc` has `sp == stack_top`, rejected by `cur_sp >= stack_top` before dereferencing.
    let bad_arm_at_top = unsafe {
        WinArm64VirtualUnwindCursor::try_from_range_with_backend(
            low,
            low.saturating_add(8),
            make_fake_win_arm64_backend(),
        )
    };
    let mut mc = MachineContext::from_pc_sp_fp_lr_for_arch(
        StackMapArch::Aarch64,
        0x1234,
        low,
        low.saturating_add(24),
        0x70_1014,
    );
    record_paused_context_with_ptr_for_sp(low, mc, &raw mut mc);
    // SAFETY: `[low .. high)` lies inside `live_stk` and `mc` remains pinned across unwinding.
    let paused_arm_res = unsafe {
        let bad_teb = WinArm64VirtualUnwindCursor::try_from_range_with_teb_and_backend(
            low.saturating_add(8),
            high,
            Some((high.saturating_sub(8), low)),
            make_fake_win_arm64_backend(),
        );
        let bad_top = WinArm64VirtualUnwindCursor::try_from_range_with_backend(
            low,
            low,
            make_fake_win_arm64_backend(),
        );
        let good = WinArm64VirtualUnwindCursor::try_from_range_with_backend(
            low,
            high,
            make_fake_win_arm64_backend(),
        );
        (bad_teb, bad_top, good)
    };
    remove_paused_context_for_sp(low);
    let (bad_arm_teb, bad_arm, Some(mut arm_cur)) = paused_arm_res else {
        return check(
            false,
            "expected paused-fiber leaf WinArm64VirtualUnwindCursor",
        );
    };
    let af0 = arm_cur.next_frame();
    let af1 = arm_cur.next_frame();
    let af2 = arm_cur.next_frame();
    check(
        bad_arm_underflow.is_none()
            && bad_arm_at_top.is_none()
            && bad_arm_teb.is_none()
            && bad_arm.is_none()
            && af0
                .as_ref()
                .is_some_and(|f| f.return_pc == 0x70_1024 && f.saved_csr_slots.len() == 11)
            && af1.as_ref().is_some_and(|f| f.return_pc == 0x70_9999)
            && af2.is_none(),
        "paused-fiber leaf WinArm64VirtualUnwindCursor unwinds raw_switch_stacks LR into caller frames with 11 CSRs",
    )?;
    verify_win_arm64_seeded_guards(low, high)
}

/// Exercises all seeded termination branches on [`olang_rt::gc_minor::WinArm64VirtualUnwindCursor`].
///
/// # Arguments
/// * `low` - Lower requested stack bound inside `live_stk`.
/// * `high` - Upper requested stack bound inside `live_stk`.
///
/// # Errors
/// Returns [`OlangError`] if any seeded termination guard deviates.
fn verify_win_arm64_seeded_guards(low: usize, high: usize) -> OlangResult<()> {
    use olang_rt::gc_minor::WinArm64VirtualUnwindCursor;

    let sp_below = u64::try_from(low.saturating_sub(16)).unwrap_or(0);
    let sp_mid = u64::try_from(low.saturating_add(16)).unwrap_or(0);
    let sp_end = u64::try_from(high).unwrap_or(0);
    for mut edge_cur in [
        WinArm64VirtualUnwindCursor::seeded_with_backend(
            0,
            sp_mid,
            (low, high),
            make_fake_win_arm64_backend(),
        ),
        WinArm64VirtualUnwindCursor::seeded_with_backend(
            0x70_1014,
            sp_below,
            (low, high),
            make_fake_win_arm64_backend(),
        ),
        WinArm64VirtualUnwindCursor::seeded_with_backend(
            0x70_1014,
            sp_end,
            (low, high),
            make_fake_win_arm64_backend(),
        ),
        WinArm64VirtualUnwindCursor::seeded_with_backend(
            0x70_1034,
            sp_mid,
            (low, high),
            make_fake_win_arm64_backend(),
        ),
        WinArm64VirtualUnwindCursor::seeded_with_backend(
            0x70_1044,
            sp_mid,
            (low, high),
            make_fake_win_arm64_backend(),
        ),
        WinArm64VirtualUnwindCursor::seeded_with_backend(
            0x70_1054,
            sp_mid,
            (low, high),
            make_fake_win_arm64_backend(),
        ),
        WinArm64VirtualUnwindCursor::seeded_with_backend(
            0x70_1064,
            sp_mid,
            (low, high),
            make_fake_win_arm64_backend(),
        ),
    ] {
        check(
            edge_cur.next_frame().is_some()
                && edge_cur.next_frame().is_none()
                && edge_cur.next_frame().is_none(),
            "WinArm64VirtualUnwindCursor seeded guard termination branch",
        )?;
    }
    Ok(())
}

/// Exercises every branch of [`olang_rt::gc_minor::WinArm64VirtualUnwindCursor`], including
/// paused-fiber Frame-0 leaf (`raw_switch_stacks` without `.pdata`) `LR` unwinding across all hosts.
///
/// # Errors
/// Returns [`OlangError`] if any Windows `ARM64` cursor step or termination branch deviates.
fn verify_win_arm64_virtual_unwind_cursor_all_branches() -> OlangResult<()> {
    use olang_rt::gc_minor::{WinArm64NonvolatileContextPointers, WinArm64VirtualUnwindCursor};

    check(
        WinArm64NonvolatileContextPointers::seed_from_paused_arm64_mc_addr(Some(0))
            .integer_context
            .iter()
            .all(|p| p.is_null()),
        "seed_from_paused_arm64_mc_addr(Some(0)) leaves pointers null",
    )?;

    let live_stk = [0_u64; 12];
    let base = live_stk.as_ptr().expose_provenance();
    let low = base.saturating_add(16);
    let high = base.saturating_add(size_of_val(&live_stk));
    verify_win_arm64_capture_and_range_guards(base, low, high)?;
    verify_win_arm64_paused_leaf_and_seeded_guards(low, high)?;

    // 0-byte `.pdata` step inside `next_frame` (`next_sp == prev_sp && next_pc != control_pc`):
    let sp_mid = u64::try_from(low.saturating_add(16)).unwrap_or(0);
    let mut zero_frame_cur = WinArm64VirtualUnwindCursor::seeded_with_backend(
        0x70_1004,
        sp_mid,
        (low, high),
        make_fake_win_arm64_backend(),
    );
    check(
        zero_frame_cur
            .next_frame()
            .is_some_and(|f| f.return_pc == 0x70_1004)
            && zero_frame_cur
                .next_frame()
                .is_some_and(|f| f.return_pc == 0x70_1014),
        "WinArm64VirtualUnwindCursor::next_frame advances 0-byte .pdata frame when PC changes",
    )
}
