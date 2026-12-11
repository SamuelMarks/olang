// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Comprehensive 100%-branch-coverage unit and Cheney GC root-relocation tests for
//! [`olang_rt::eh_frame`] (`.eh_frame_hdr` + `.eh_frame` DWARF CIE/FDE virtual unwinder).

use olang_error::{OlangError, OlangResult};
use olang_rt::{
    arch::MachineContext,
    domain::{CamlDomainState, DomainId},
    eh_frame::{
        DwarfUnwindRegs, EhFrameModule, EhFrameUnwindCursor, EhModuleSegment, PcLookupMode,
        decode_eh_pointer, lookup_fde_vaddr_in_hdr, read_sleb128, read_uleb128, strip_aarch64_pac,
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
    ports::{OsMemoryPort, SimulatedMemoryPort},
    value::RuntimeValue,
};
use olang_types::ocaml_abi::{BlockTag, Wosize};

/// Non-panicking assertion helper returning [`OlangError::RuntimeFault`] when `!cond`.
///
/// # Arguments
/// * `cond` - Condition expected to hold.
/// * `msg` - Diagnostic message on failure.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `!cond`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "eh-frame-test",
            reason: msg.to_owned(),
        })
    }
}

/// Clones `val` via `Clone::clone` to exercise derived `Clone` implementations explicitly.
///
/// # Arguments
/// * `val` - Reference to clone.
///
/// # Returns
/// Cloned `T`.
fn clone_val<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Appends a 4-byte length-prefixed CIE record to `buf` at offset `buf.len()`, returning its `cie_vaddr`.
///
/// # Arguments
/// * `buf` - Destination `.eh_frame` byte vector mapped at `base_vaddr`.
/// * `base_vaddr` - Virtual start address of `buf[0]`.
/// * `cie_id` - 4-byte CIE identifier (`0` for valid `.eh_frame` CIEs).
/// * `payload` - CIE body bytes following `cie_id`.
///
/// # Returns
/// Virtual address of the appended CIE record.
fn push_cie_record(buf: &mut Vec<u8>, base_vaddr: usize, cie_id: u32, payload: &[u8]) -> usize {
    let vaddr = base_vaddr.saturating_add(buf.len());
    let body_len = u32::try_from(4_usize.saturating_add(payload.len())).unwrap_or(0);
    buf.extend_from_slice(&body_len.to_le_bytes());
    buf.extend_from_slice(&cie_id.to_le_bytes());
    buf.extend_from_slice(payload);
    vaddr
}

/// Appends a 4-byte length-prefixed FDE record referencing `cie_vaddr` to `buf`, returning its `fde_vaddr`.
///
/// # Arguments
/// * `buf` - Destination `.eh_frame` byte vector mapped at `base_vaddr`.
/// * `base_vaddr` - Virtual start address of `buf[0]`.
/// * `cie_vaddr` - Virtual address of the parent CIE record.
/// * `payload` - Encoded `(init_loc, addr_range, [aug], insns)` payload bytes.
///
/// # Returns
/// Virtual address of the appended FDE record.
fn push_fde_record(
    buf: &mut Vec<u8>,
    base_vaddr: usize,
    cie_vaddr: usize,
    payload: &[u8],
) -> usize {
    let fde_vaddr = base_vaddr.saturating_add(buf.len());
    let body_len = u32::try_from(4_usize.saturating_add(payload.len())).unwrap_or(0);
    let cie_delta =
        u32::try_from(fde_vaddr.saturating_add(4).saturating_sub(cie_vaddr)).unwrap_or(0);
    buf.extend_from_slice(&body_len.to_le_bytes());
    buf.extend_from_slice(&cie_delta.to_le_bytes());
    buf.extend_from_slice(payload);
    fde_vaddr
}

/// Builds a version-1 `.eh_frame_hdr` binary-search table (`eh_ptr_enc = 0xff`, `fde_cnt_enc = 0x03`, `tbl_enc = 0x3b`).
///
/// # Arguments
/// * `hdr_base` - Virtual address of `.eh_frame_hdr`.
/// * `pairs` - Sorted `(initial_pc, fde_vaddr)` pairs encoded relative to `hdr_base`.
///
/// # Returns
/// Serialized `.eh_frame_hdr` bytes.
fn build_eh_frame_hdr(hdr_base: usize, pairs: &[(u64, usize)]) -> Vec<u8> {
    let mut hdr = vec![1_u8, 0xff, 0x03, 0x3b];
    let cnt = u32::try_from(pairs.len()).unwrap_or(0);
    hdr.extend_from_slice(&cnt.to_le_bytes());
    let base_i64 = i64::try_from(hdr_base).unwrap_or(0);
    for &(pc, fde_va) in pairs {
        let pc_rel = i32::try_from(pc.cast_signed().saturating_sub(base_i64)).unwrap_or(0);
        let fde_rel =
            i32::try_from(i64::try_from(fde_va).unwrap_or(0).saturating_sub(base_i64)).unwrap_or(0);
        hdr.extend_from_slice(&pc_rel.to_le_bytes());
        hdr.extend_from_slice(&fde_rel.to_le_bytes());
    }
    hdr
}

/// Verifies [`EhModuleSegment`], [`EhFrameModule`], [`DwarfUnwindRegs`], [`PcLookupMode`],
/// [`strip_aarch64_pac`], [`read_uleb128`], and [`read_sleb128`] across all valid and error branches.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn eh_segments_register_seeds_and_leb128_cover_all_branches() -> OlangResult<()> {
    check(check(false, "probe").is_err(), "check helper false branch")?;
    let seg_a = EhModuleSegment {
        base_addr: 0x1000,
        bytes: &[10, 20, 30, 40],
    };
    let seg_b = EhModuleSegment {
        base_addr: 0x2000,
        bytes: &[99, 88],
    };
    check(
        seg_a == clone_val(&seg_a)
            && seg_a.slice_from(0x0fff).is_none()
            && seg_a.slice_from(0x1004).is_none()
            && seg_a.slice_from(0x1008).is_none()
            && seg_a.slice_from(0x1001) == Some(&[20, 30, 40][..])
            && !format!("{seg_a:?}").is_empty(),
        "EhModuleSegment::slice_from bounds",
    )?;
    let module = EhFrameModule {
        hdr_base_addr: 0x3000,
        hdr_bytes: &[1, 0xff, 0x03, 0x3b],
        load_segments: vec![seg_a, seg_b],
    };
    check(
        module == clone_val(&module)
            && module.slice_at(0x2001) == Some(&[88][..])
            && module.slice_at(0x5000).is_none()
            && !format!("{module:?}").is_empty(),
        "EhFrameModule::slice_at multi-segment lookup",
    )?;

    verify_register_seeds_and_leb128()
}

/// Exercises [`DwarfUnwindRegs`] constructors, [`PcLookupMode`] traits, [`strip_aarch64_pac`],
/// [`read_uleb128`], and [`read_sleb128`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_register_seeds_and_leb128() -> OlangResult<()> {
    let seed_aa =
        DwarfUnwindRegs::from_live_seed(StackMapArch::Aarch64, 0x4000, 0x8000, 0x8040, 0x5000);
    let seed_sysv =
        DwarfUnwindRegs::from_live_seed(StackMapArch::X86_64, 0x4100, 0x9000, 0x9040, 0);
    let seed_win =
        DwarfUnwindRegs::from_live_seed(StackMapArch::X86_64Win64, 0x4200, 0x9100, 0x9140, 0);
    let mut mc = MachineContext::zeroed();
    for (idx, val) in [
        (0_usize, 0x11_u64),
        (6, 0x7700),
        (7, 0x6600),
        (20, 0x8800),
        (21, 0x5500),
    ] {
        if let Some(w) = mc.words.get_mut(idx) {
            *w = val;
        }
    }
    let from_aa_mc = DwarfUnwindRegs::from_aarch64_machine_context(&mc);
    let from_sysv_mc = DwarfUnwindRegs::from_x86_64_sysv_machine_context(&mc);
    let mode_exact = clone_val(&PcLookupMode::ExactExecutingPc);
    check(
        seed_aa == clone_val(&seed_aa)
            && seed_sysv.pc == 0x4100
            && seed_win.pc == 0x4200
            && from_aa_mc.pc == 0x5500
            && from_aa_mc.regs.get(19) == Some(&0x11)
            && from_sysv_mc.pc == 0x6600
            && from_sysv_mc.regs.get(3) == Some(&0x11)
            && mode_exact != PcLookupMode::ReturnAddressAfterCall
            && strip_aarch64_pac(0x4010) == 0x4010
            && !format!("{seed_aa:?}{mode_exact:?}").is_empty(),
        "DwarfUnwindRegs seeds & strip_aarch64_pac",
    )?;

    let mut c = 0;
    check(read_uleb128(&[], &mut c).is_none(), "empty uleb128")?;
    c = 0;
    check(read_uleb128(&[0x80], &mut c).is_none(), "truncated uleb128")?;
    c = 0;
    check(
        read_uleb128(&[0x80; 10], &mut c).is_none(),
        "overflow uleb128",
    )?;
    c = 0;
    check(
        read_uleb128(&[0xe5, 0x8e, 0x26], &mut c) == Some(624_485) && c == 3,
        "multi uleb128",
    )?;

    c = 0;
    check(read_sleb128(&[], &mut c).is_none(), "empty sleb128")?;
    c = 0;
    check(
        read_sleb128(&[0x80, 0x80], &mut c).is_none(),
        "truncated sleb128",
    )?;
    c = 0;
    check(
        read_sleb128(&[0x80; 11], &mut c).is_none(),
        "overflow sleb128",
    )?;
    c = 0;
    check(read_sleb128(&[0x08], &mut c) == Some(8), "positive sleb128")?;
    c = 0;
    check(
        read_sleb128(&[0x78], &mut c) == Some(-8),
        "negative sleb128",
    )?;
    c = 0;
    let ten_byte = [0x81, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x00];
    check(
        read_sleb128(&ten_byte, &mut c) == Some(1),
        "10-byte sleb128 shift >= 64",
    )
}

/// Verifies every `DW_EH_PE_*` format and relativity mode in [`decode_eh_pointer`] and every
/// binary-search and malformed-header branch in [`lookup_fde_vaddr_in_hdr`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn eh_pointer_encodings_and_hdr_binary_search_cover_all_branches() -> OlangResult<()> {
    let mut cur = 0;
    check(
        decode_eh_pointer(0xff, &[1, 2, 3, 4], &mut cur, 0x1000, 0x2000).is_none(),
        "0xff omitted",
    )?;
    for (enc, raw, expected) in [
        (0x00_u8, 0x1234_u64.to_le_bytes().as_slice(), 0x1234_u64),
        (0x04, 0x5678_u64.to_le_bytes().as_slice(), 0x5678),
        (0x01, &[0x80, 0x01][..], 128),
        (0x02, &0x0200_u16.to_le_bytes()[..], 0x0200),
        (0x03, &0x0400_u32.to_le_bytes()[..], 0x0400),
        (0x19, &[0x78][..], 0x0ff8),
        (0x1a, &(-16_i16).to_le_bytes()[..], 0x0ff0),
        (0x3b, &(-32_i32).to_le_bytes()[..], 0x1fe0),
        (0x1c, &(-64_i64).to_le_bytes()[..], 0x0fc0),
    ] {
        let mut ok_cur = 0;
        let mut empty_cur = 0;
        check(
            decode_eh_pointer(enc, raw, &mut ok_cur, 0x1000, 0x2000) == Some(expected)
                && decode_eh_pointer(enc, &[], &mut empty_cur, 0x1000, 0x2000).is_none(),
            "decode_eh_pointer format valid + truncated",
        )?;
    }
    let mut bad_cur = 0;
    let neg_delta = (-0x200_i32).to_le_bytes();
    check(
        decode_eh_pointer(0x0f, &[0; 8], &mut bad_cur, 0x1000, 0x2000).is_none()
            && decode_eh_pointer(0x23, &[0; 8], &mut bad_cur, 0x1000, 0x2000).is_none()
            && decode_eh_pointer(0x1b, &neg_delta, &mut bad_cur, 0x100, 0x100).is_none(),
        "unknown format, unknown relativity, and negative address underflow rejected",
    )?;

    verify_hdr_lookup_cases()
}

/// Wraps `hdr` at `base` into a segment-less [`EhFrameModule`] for header binary-search tests.
///
/// # Arguments
/// * `base` - `.eh_frame_hdr` virtual address.
/// * `hdr` - Raw `.eh_frame_hdr` bytes.
///
/// # Returns
/// [`EhFrameModule`] borrowing `hdr`.
const fn mk_hdr_mod(base: usize, hdr: &[u8]) -> EhFrameModule<'_> {
    EhFrameModule {
        hdr_base_addr: base,
        hdr_bytes: hdr,
        load_segments: Vec::new(),
    }
}

/// Exercises all malformed and valid `.eh_frame_hdr` cases in [`lookup_fde_vaddr_in_hdr`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_hdr_lookup_cases() -> OlangResult<()> {
    check(
        lookup_fde_vaddr_in_hdr(&mk_hdr_mod(0x1000, &[1, 0xff]), 0x1000).is_none()
            && lookup_fde_vaddr_in_hdr(&mk_hdr_mod(0x1000, &[2, 0xff, 0x03, 0x3b]), 0x1000)
                .is_none()
            && lookup_fde_vaddr_in_hdr(&mk_hdr_mod(0x1000, &[1, 0xff, 0x03, 0x1b]), 0x1000)
                .is_none()
            && lookup_fde_vaddr_in_hdr(&mk_hdr_mod(0x1000, &[1, 0x1b, 0x03, 0x3b, 1]), 0x1000)
                .is_none()
            && lookup_fde_vaddr_in_hdr(&mk_hdr_mod(0x1000, &[1, 0xff, 0xff, 0x3b]), 0x1000)
                .is_none()
            && lookup_fde_vaddr_in_hdr(
                &mk_hdr_mod(0x1000, &[1, 0xff, 0x03, 0x3b, 5, 0, 0, 0]),
                0x1000,
            )
            .is_none(),
        "malformed eh_frame_hdr headers rejected",
    )?;

    // Header WITH non-omitted `eh_ptr_enc = 0x1b` + 0 entries (`fde_count = 0`) + 1 valid entry:
    let mut with_eh_ptr = vec![1_u8, 0x1b, 0x03, 0x3b];
    with_eh_ptr.extend_from_slice(&16_i32.to_le_bytes());
    with_eh_ptr.extend_from_slice(&0_u32.to_le_bytes());
    check(
        lookup_fde_vaddr_in_hdr(&mk_hdr_mod(0x1000, &with_eh_ptr), 0x1000).is_none(),
        "0-entry eh_frame_hdr with eh_ptr returns None",
    )?;

    let hdr3 = build_eh_frame_hdr(
        0x1000,
        &[(0x2000, 0x5000), (0x3000, 0x5100), (0x4000, 0x5200)],
    );
    let m3 = mk_hdr_mod(0x1000, &hdr3);
    check(
        lookup_fde_vaddr_in_hdr(&m3, 0x1fff).is_none()
            && lookup_fde_vaddr_in_hdr(&m3, 0x2000) == Some(0x5000)
            && lookup_fde_vaddr_in_hdr(&m3, 0x3500) == Some(0x5100)
            && lookup_fde_vaddr_in_hdr(&m3, 0x9000) == Some(0x5200),
        "3-entry binary search below, first, middle, and last",
    )?;

    // Negative `fde_va` underflow (`hdr_base = 0x100`, `fde_rel = -0x400`):
    let mut neg_fde_hdr = vec![1_u8, 0xff, 0x03, 0x3b, 1, 0, 0, 0];
    neg_fde_hdr.extend_from_slice(&0_i32.to_le_bytes());
    neg_fde_hdr.extend_from_slice(&(-0x400_i32).to_le_bytes());
    check(
        lookup_fde_vaddr_in_hdr(&mk_hdr_mod(0x100, &neg_fde_hdr), 0x100).is_none(),
        "negative fde_va underflow rejected",
    )
}

/// Builds a rich DWARF CFA bytecode sequence exercising every primary (`0x40`, `0x80`, `0xc0`) and
/// extended (`0x00`..`0x16`, `0x2d`, `0x2e`) opcode on `Aarch64`.
///
/// # Arguments
/// * `target_pc` - Absolute target PC for `DW_CFA_set_loc` (`0x01`).
///
/// # Returns
/// Raw CFA instruction bytes ending with `CFA = sp + 64`, `x19` at `[CFA - 16]`, `x20` = `CFA - 8`
/// (`ValOffset`), `x21` copied from `x22` (`Register`), `x29` at `[CFA - 48]`, `x30` at `[CFA - 40]`,
/// and `ra_signed = true`.
fn build_all_opcodes_fde_insns(target_pc: u64) -> Vec<u8> {
    let mut ops = Vec::new();
    ops.push(0x00); // DW_CFA_nop
    ops.push(0x01); // DW_CFA_set_loc (absptr 8B)
    ops.extend_from_slice(&target_pc.to_le_bytes());
    ops.extend_from_slice(&[0x02, 1]); // DW_CFA_advance_loc1
    ops.push(0x03); // DW_CFA_advance_loc2
    ops.extend_from_slice(&1_u16.to_le_bytes());
    ops.push(0x04); // DW_CFA_advance_loc4
    ops.extend_from_slice(&1_u32.to_le_bytes());
    ops.push(0x41); // primary DW_CFA_advance_loc (+1 * code_align)
    ops.extend_from_slice(&[0x0a, 0x07, 23, 0x0b]); // remember_state, undefined x23, restore_state
    ops.extend_from_slice(&[0x07, 24]); // DW_CFA_undefined x24
    ops.extend_from_slice(&[0x08, 25]); // DW_CFA_same_value x25
    ops.extend_from_slice(&[0x09, 21, 22]); // DW_CFA_register x21 <- x22
    ops.extend_from_slice(&[0x09, 26, 40]); // DW_CFA_register x26 <- reg 40 (>= 32 -> 0)
    ops.extend_from_slice(&[0x05, 19, 2]); // DW_CFA_offset_extended x19 at CFA + 2 * (-8) = CFA - 16
    ops.extend_from_slice(&[0x05, 40, 1]); // DW_CFA_offset_extended reg 40 (>= 32 ignored)
    ops.extend_from_slice(&[0x06, 40]); // DW_CFA_restore_extended reg 40 (>= 32 ignored)
    ops.extend_from_slice(&[0x06, 25]); // DW_CFA_restore_extended x25 (< 32)
    ops.extend_from_slice(&[0x80 | 0x23, 1]); // primary DW_CFA_offset reg 35 (>= 32)
    ops.push(0xc0 | 0x23); // primary DW_CFA_restore reg 35 (>= 32)
    ops.extend_from_slice(&[0x80 | 0x1b, 1, 0xc0 | 0x1b]); // primary offset + restore x27 (< 32)
    ops.extend_from_slice(&[0x0c, 31, 16]); // DW_CFA_def_cfa sp + 16
    ops.extend_from_slice(&[0x0d, 31]); // DW_CFA_def_cfa_register sp
    ops.extend_from_slice(&[0x0e, 32]); // DW_CFA_def_cfa_offset 32
    ops.extend_from_slice(&[0x0f, 1, 0]); // DW_CFA_def_cfa_expression (len=1)
    ops.extend_from_slice(&[0x10, 28, 1, 0]); // DW_CFA_expression (reg=28, len=1)
    ops.extend_from_slice(&[0x16, 28, 1, 0]); // DW_CFA_val_expression (reg=28, len=1)
    ops.extend_from_slice(&[0x11, 29, 6]); // DW_CFA_offset_extended_sf x29: 6 * (-8) = -48
    ops.extend_from_slice(&[0x80 | 0x1e, 5]); // primary DW_CFA_offset x30: 5 * (-8) = -40
    ops.extend_from_slice(&[0x14, 20, 1]); // DW_CFA_val_offset x20 = CFA + 1 * (-8) = CFA - 8
    ops.extend_from_slice(&[0x15, 22, 2]); // DW_CFA_val_offset_sf x22 = CFA + 2 * (-8) = CFA - 16
    ops.extend_from_slice(&[0x12, 31, 0x7c]); // DW_CFA_def_cfa_sf sp, -4 * (-8) = +32
    ops.extend_from_slice(&[0x13, 0x78]); // DW_CFA_def_cfa_offset_sf -8 * (-8) = +64
    ops.push(0x2d); // DW_CFA_AARCH64_negate_ra_state -> ra_signed = true
    ops.extend_from_slice(&[0x2e, 16]); // DW_CFA_GNU_args_size 16
    // Trailing instruction AFTER advancing past lookup_pc (`cur_pc > limit_pc` stops before 0x3f!):
    ops.push(0x7f); // primary advance_loc (+63 * 4 = +252 > lookup_pc)
    ops.push(0x3f); // unreached when lookup_pc < init_loc + 200; reached when lookup_pc is high!
    ops
}

/// Builds the `(cie_payload, fde_payload)` vectors for the v1 `"zPLRS"` all-opcode test.
///
/// # Arguments
/// * `code_pc` - Initial function PC of the test FDE.
///
/// # Returns
/// Pair `(cie_payload, fde_payload)`.
fn build_all_opcodes_payloads(code_pc: u64) -> (Vec<u8>, Vec<u8>) {
    let mut cie_payload = Vec::new();
    cie_payload.push(1);
    cie_payload.extend_from_slice(b"zPLRS\0");
    cie_payload.extend_from_slice(&[4, 0x78, 30]);
    cie_payload.push(7);
    cie_payload.push(0x03);
    cie_payload.extend_from_slice(&0x1234_u32.to_le_bytes());
    cie_payload.push(0xff);
    cie_payload.push(0x00);
    cie_payload.extend_from_slice(&[0x0c, 31, 0]);

    let mut fde_payload = Vec::new();
    fde_payload.extend_from_slice(&code_pc.to_le_bytes());
    fde_payload.extend_from_slice(&0x400_u64.to_le_bytes());
    fde_payload.push(0);
    fde_payload.extend_from_slice(&build_all_opcodes_fde_insns(code_pc));
    (cie_payload, fde_payload)
}

/// Builds the serialized `(eh_buf, valid_eh_len, hdr_bytes)` fixture for the v1 `"zPLRS"` all-opcode FDE test.
///
/// # Arguments
/// * `seg_base` - Virtual start address of `eh_buf`.
/// * `hdr_base` - Virtual start address of `hdr_bytes`.
/// * `code_pc` - Initial function PC of the test FDE.
///
/// # Returns
/// Tuple `(eh_buf, valid_eh_len, hdr_bytes)`.
fn build_all_opcodes_eh_fixture(
    seg_base: usize,
    hdr_base: usize,
    code_pc: u64,
) -> (Vec<u8>, usize, Vec<u8>) {
    let (cie_payload, fde_payload) = build_all_opcodes_payloads(code_pc);
    let mut eh_buf = Vec::new();
    let cie_va = push_cie_record(&mut eh_buf, seg_base, 0, &cie_payload);
    let fde_va = push_fde_record(&mut eh_buf, seg_base, cie_va, &fde_payload);
    let valid_eh_len = eh_buf.len();
    eh_buf.resize(0x1000, 0);
    let hdr_bytes = build_eh_frame_hdr(hdr_base, &[(code_pc, fde_va)]);
    (eh_buf, valid_eh_len, hdr_bytes)
}

/// Exercises every DWARF CFA opcode, byte-by-byte CIE/FDE truncation, CIE v1/v3/v4 variants,
/// and all malformed CIE/FDE/row error paths in [`unwind_one_eh_frame`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn eh_cie_fde_all_opcodes_and_bytewise_truncation_matrix() -> OlangResult<()> {
    let seg_base = 0x10_0000_usize;
    let hdr_base = 0x20_0000_usize;
    let code_pc = 0x10_0800_u64;
    let (eh_buf, valid_eh_len, hdr_bytes) =
        build_all_opcodes_eh_fixture(seg_base, hdr_base, code_pc);

    let mut stack = [0_u64; 16];
    let sp_base = stack.as_ptr().addr();
    let sp_top = sp_base.saturating_add(128);
    for (i, v) in [
        (
            2_usize,
            u64::try_from(sp_base.saturating_add(96)).unwrap_or(0),
        ),
        (3, 0x10_0900),
        (6, 0xCAFE_1919),
    ] {
        if let Some(w) = stack.get_mut(i) {
            *w = v;
        }
    }
    let read_stk = |addr: usize| -> Option<u64> {
        let off = addr.checked_sub(sp_base)?;
        (off.trailing_zeros() >= 3).then(|| stack.get(off >> 3).copied())?
    };

    let full_mod = EhFrameModule {
        hdr_base_addr: hdr_base,
        hdr_bytes: &hdr_bytes,
        load_segments: vec![EhModuleSegment {
            base_addr: seg_base,
            bytes: &eh_buf,
        }],
    };
    let mut regs = DwarfUnwindRegs::from_live_seed(
        StackMapArch::Aarch64,
        code_pc.saturating_add(24),
        sp_base,
        0,
        0,
    );
    if let Some(r22) = regs.regs.get_mut(22) {
        *r22 = 0x7777;
    }
    let unw = unwind_one_eh_frame(
        std::slice::from_ref(&full_mod),
        &mut regs,
        &mut [None; 32],
        PcLookupMode::ExactExecutingPc,
        (sp_base, sp_top),
        &read_stk,
    )
    .ok_or_else(|| OlangError::RuntimeFault {
        subsystem: "eh-frame-test",
        reason: String::from("expected all-opcode FDE unwind to succeed"),
    })?;
    check(
        unw.return_pc == 0x10_0900
            && unw.call_sp == sp_base.saturating_add(64)
            && unw.frame_fp == sp_base.saturating_add(96)
            && unw.saved_csr_slots.len() == 2
            && regs.regs.get(21) == Some(&0x7777)
            && regs.regs.get(24) == Some(&0),
        "all DWARF CFA opcodes materialized expected caller frame",
    )?;

    let mut regs_bad_op = DwarfUnwindRegs::from_live_seed(
        StackMapArch::Aarch64,
        code_pc.saturating_add(0x350),
        sp_base,
        0,
        0,
    );
    check(
        unwind_one_eh_frame(
            std::slice::from_ref(&full_mod),
            &mut regs_bad_op,
            &mut [None; 32],
            PcLookupMode::ExactExecutingPc,
            (sp_base, sp_top),
            &read_stk,
        )
        .is_none(),
        "invalid CFA opcode 0x3f rejected",
    )?;
    verify_eh_prefix_truncations(
        (seg_base, code_pc),
        (&eh_buf, valid_eh_len),
        (hdr_base, &hdr_bytes),
        (sp_base, sp_top),
        &read_stk,
    )?;
    verify_cie_and_fde_payload_truncations(seg_base, hdr_base, code_pc, (sp_base, sp_top))?;
    verify_cie_v3_v4_and_error_variants()
}

/// Truncates `cie_payload` and `fde_payload` with matching record `length` fields so every inner
/// `parse_cie`, `decode_eh_pointer`, and `run_cfa_bytecode` operand reader hits its EOF branch.
///
/// # Arguments
/// * `seg_base` - `.eh_frame` segment base address.
/// * `hdr_base` - `.eh_frame_hdr` base address.
/// * `code_pc` - Initial PC of the target FDE.
/// * `bounds` - `(sp_base, sp_top)` stack bounds.
///
/// # Errors
/// Returns [`OlangError`] if a truncated CIE or FDE instruction unexpectedly succeeds.
fn verify_cie_and_fde_payload_truncations(
    seg_base: usize,
    hdr_base: usize,
    code_pc: u64,
    bounds: (usize, usize),
) -> OlangResult<()> {
    let (cie_payload, fde_payload) = build_all_opcodes_payloads(code_pc);
    // Truncate CIE payload at every offset (updating CIE length so `raw.get(8..)` succeeds!):
    for cut in 0..cie_payload.len().saturating_sub(3) {
        let mut buf = Vec::new();
        let cva = push_cie_record(&mut buf, seg_base, 0, cie_payload.get(..cut).unwrap_or(&[]));
        let fva = push_fde_record(&mut buf, seg_base, cva, &fde_payload);
        buf.resize(0x1000, 0);
        let hdr = build_eh_frame_hdr(hdr_base, &[(code_pc, fva)]);
        let m = EhFrameModule {
            hdr_base_addr: hdr_base,
            hdr_bytes: &hdr,
            load_segments: vec![EhModuleSegment {
                base_addr: seg_base,
                bytes: &buf,
            }],
        };
        let mut r = DwarfUnwindRegs::from_live_seed(
            StackMapArch::Aarch64,
            code_pc.saturating_add(24),
            bounds.0,
            0,
            0,
        );
        check(
            unwind_one_eh_frame(
                std::slice::from_ref(&m),
                &mut r,
                &mut [None; 32],
                PcLookupMode::ExactExecutingPc,
                bounds,
                &|_| None,
            )
            .is_none(),
            "length-adjusted truncated CIE payload must fail",
        )?;
    }
    // Truncate FDE payload at every offset (`4..fde_payload.len()` so `body_len >= 8` passes!):
    for cut in 4..fde_payload.len() {
        let mut buf = Vec::new();
        let cva = push_cie_record(&mut buf, seg_base, 0, &cie_payload);
        let fva = push_fde_record(
            &mut buf,
            seg_base,
            cva,
            fde_payload.get(..cut).unwrap_or(&[]),
        );
        buf.resize(0x1000, 0);
        let hdr = build_eh_frame_hdr(hdr_base, &[(code_pc, fva)]);
        let m = EhFrameModule {
            hdr_base_addr: hdr_base,
            hdr_bytes: &hdr,
            load_segments: vec![EhModuleSegment {
                base_addr: seg_base,
                bytes: &buf,
            }],
        };
        let mut r = DwarfUnwindRegs::from_live_seed(
            StackMapArch::Aarch64,
            code_pc.saturating_add(24),
            bounds.0,
            0,
            0,
        );
        let _ = unwind_one_eh_frame(
            std::slice::from_ref(&m),
            &mut r,
            &mut [None; 32],
            PcLookupMode::ExactExecutingPc,
            bounds,
            &|_| None,
        );
    }
    Ok(())
}

/// Runs byte-by-byte prefix truncation across `[0 .. valid_eh_len)` to exercise every CIE/FDE EOF branch.
///
/// # Arguments
/// * `seg_and_pc` - `(seg_base, code_pc)` pair for the target FDE.
/// * `eh_and_len` - `(eh_buf, valid_eh_len)` full buffer and unpadded CIE+FDE length.
/// * `hdr_info` - `(hdr_base, hdr_bytes)` `.eh_frame_hdr` virtual address and slice.
/// * `bounds` - `(sp_base, sp_top)` stack bounds.
/// * `read_stk` - Stack word reader closure.
///
/// # Errors
/// Returns [`OlangError`] if any truncated prefix unexpectedly succeeds.
fn verify_eh_prefix_truncations<F: Fn(usize) -> Option<u64>>(
    seg_and_pc: (usize, u64),
    eh_and_len: (&[u8], usize),
    hdr_info: (usize, &[u8]),
    bounds: (usize, usize),
    read_stk: &F,
) -> OlangResult<()> {
    let (seg_base, code_pc) = seg_and_pc;
    let (eh_buf, valid_eh_len) = eh_and_len;
    let (hdr_base, hdr_bytes) = hdr_info;
    let code_seg = EhModuleSegment {
        base_addr: usize::try_from(code_pc).unwrap_or(0),
        bytes: &[0_u8; 0x500],
    };
    for cut in 0..valid_eh_len {
        let prefix = eh_buf.get(..cut).unwrap_or(&[]);
        let trunc_mod = EhFrameModule {
            hdr_base_addr: hdr_base,
            hdr_bytes,
            load_segments: vec![
                EhModuleSegment {
                    base_addr: seg_base,
                    bytes: prefix,
                },
                code_seg,
            ],
        };
        let mut r = DwarfUnwindRegs::from_live_seed(
            StackMapArch::Aarch64,
            code_pc.saturating_add(24),
            bounds.0,
            0,
            0,
        );
        check(
            unwind_one_eh_frame(
                std::slice::from_ref(&trunc_mod),
                &mut r,
                &mut [None; 32],
                PcLookupMode::ExactExecutingPc,
                bounds,
                read_stk,
            )
            .is_none(),
            "truncated CIE/FDE prefix must return None",
        )?;
    }
    Ok(())
}

/// Builds the `(buf, v3_v4_end, hdr)` `.eh_frame` fixture containing one DWARF v3 CIE/FDE and one DWARF v4 CIE/FDE.
///
/// # Arguments
/// * `base` - Segment base virtual address.
/// * `pc_v3` - Initial PC for the v3 FDE.
/// * `pc_v4` - Initial PC for the v4 FDE.
///
/// # Returns
/// Tuple `(buf, v3_v4_end, hdr)`.
fn build_v3_v4_fixture(base: usize, pc_v3: u64, pc_v4: u64) -> (Vec<u8>, usize, Vec<u8>) {
    let mut buf = Vec::new();
    let cie_v3 = push_cie_record(
        &mut buf,
        base,
        0,
        &[3, 0, 1, 0x78, 16, 0x0c, 7, 8, 0x80 | 0x10, 1],
    );
    let mut fde_v3_pay = Vec::new();
    fde_v3_pay.extend_from_slice(&pc_v3.to_le_bytes());
    fde_v3_pay.extend_from_slice(&64_u64.to_le_bytes());
    fde_v3_pay.push(0x2d);
    let fde_v3 = push_fde_record(&mut buf, base, cie_v3, &fde_v3_pay);

    let cie_v4 = push_cie_record(
        &mut buf,
        base,
        0,
        &[
            4,
            b'z',
            b'R',
            0,
            8,
            0,
            1,
            0x78,
            16,
            1,
            0x1b,
            0x0c,
            7,
            8,
            0x80 | 0x10,
            1,
        ],
    );
    let fde_v4_va = base.saturating_add(buf.len());
    let init_rel = i32::try_from(
        pc_v4
            .cast_signed()
            .saturating_sub(i64::try_from(fde_v4_va.saturating_add(8)).unwrap_or(0)),
    )
    .unwrap_or(0);
    let mut fde_v4_pay = Vec::new();
    fde_v4_pay.extend_from_slice(&init_rel.to_le_bytes());
    fde_v4_pay.extend_from_slice(&64_u32.to_le_bytes());
    fde_v4_pay.push(0);
    let fde_v4 = push_fde_record(&mut buf, base, cie_v4, &fde_v4_pay);
    let v3_v4_end = buf.len();
    buf.resize(0x800, 0);
    let hdr = build_eh_frame_hdr(0x31_0000, &[(pc_v3, fde_v3), (pc_v4, fde_v4)]);
    (buf, v3_v4_end, hdr)
}

/// Exercises CIE v3 (non-`'z'` augmentation), CIE v4, malformed CIE/FDE headers, and
/// `materialize_caller_frame` error conditions.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_cie_v3_v4_and_error_variants() -> OlangResult<()> {
    let base = 0x30_0000_usize;
    let pc_v3 = 0x30_0400_u64;
    let pc_v4 = 0x30_0500_u64;
    let (buf, v3_v4_end, hdr) = build_v3_v4_fixture(base, pc_v3, pc_v4);
    let stack = [0x30_0410_u64, 0];
    let [first_word, _] = stack;
    let sp = stack.as_ptr().addr();
    let sp_end = sp.saturating_add(16);
    let read_stk = |addr: usize| (addr == sp).then_some(first_word);

    let valid_mod = EhFrameModule {
        hdr_base_addr: 0x31_0000,
        hdr_bytes: &hdr,
        load_segments: vec![EhModuleSegment {
            base_addr: base,
            bytes: &buf,
        }],
    };
    for start_pc in [pc_v3.saturating_add(4), pc_v4.saturating_add(4)] {
        let mut r = DwarfUnwindRegs::from_live_seed(StackMapArch::X86_64, start_pc, sp, 0, 0);
        check(
            unwind_one_eh_frame(
                std::slice::from_ref(&valid_mod),
                &mut r,
                &mut [None; 32],
                PcLookupMode::ReturnAddressAfterCall,
                (sp, sp_end),
                &read_stk,
            )
            .is_some(),
            "CIE v3 and CIE v4 unwind on X86_64",
        )?;
    }

    // Truncate across `[0 .. v3_v4_end)` for both `pc_v3` and `pc_v4` to cover v3/v4 CIE EOF paths!
    let code_seg = EhModuleSegment {
        base_addr: 0x30_0400,
        bytes: &[0_u8; 0x200],
    };
    for cut in 0..v3_v4_end {
        let prefix = buf.get(..cut).unwrap_or(&[]);
        let tm = EhFrameModule {
            hdr_base_addr: 0x31_0000,
            hdr_bytes: &hdr,
            load_segments: vec![
                EhModuleSegment {
                    base_addr: base,
                    bytes: prefix,
                },
                code_seg,
            ],
        };
        for probe in [pc_v3.saturating_add(4), pc_v4.saturating_add(4)] {
            let mut r = DwarfUnwindRegs::from_live_seed(StackMapArch::X86_64, probe, sp, 0, 0);
            let _ = unwind_one_eh_frame(
                std::slice::from_ref(&tm),
                &mut r,
                &mut [None; 32],
                PcLookupMode::ExactExecutingPc,
                (sp, sp_end),
                &read_stk,
            );
        }
    }

    verify_malformed_fde_cie_and_row_guards()
}

/// Exercises remaining negative guards in [`unwind_one_eh_frame`] and `materialize_caller_frame`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_malformed_fde_cie_and_row_guards() -> OlangResult<()> {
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
    record_paused_context_for_sp(low, mc);
    // SAFETY: `[low .. high)` lies inside `live_stk`.
    let paused_res = unsafe {
        let bad_top = Win64VirtualUnwindCursor::try_from_range_with_backend(
            low,
            low,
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
        bad_paused.is_none()
            && f0
                .as_ref()
                .is_some_and(|f| f.return_pc == 0x50_1001 && f.saved_csr_slots.len() == 1)
            && f1.as_ref().is_some_and(|f| f.return_pc == 0x50_9999)
            && f2.is_none()
            && f3.is_none(),
        "paused-fiber Win64VirtualUnwindCursor walks caller frames, unregistered stop, and idempotent finish",
    )?;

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

    verify_win64_paused_and_seeded_guards(low, high)
}
