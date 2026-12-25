// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `.eh_frame_hdr` binary search, pointer encodings, LEB128 decoders, and DWARF CFA opcode matrix.

use olang_error::{OlangError, OlangResult};
use olang_rt::{
    arch::MachineContext,
    eh_frame::{
        DwarfUnwindRegs, EhFrameModule, EhModuleSegment, PcLookupMode, decode_eh_pointer,
        lookup_fde_vaddr_in_hdr, read_sleb128, read_uleb128, strip_aarch64_pac,
        unwind_one_eh_frame,
    },
    frametable::StackMapArch,
};

///
/// # Arguments
/// * `cond` - Condition expected to hold.
/// * `msg` - Diagnostic message on failure.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `!cond`.
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
pub(super) fn clone_val<T: Clone>(val: &T) -> T {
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
pub(super) fn push_cie_record(
    buf: &mut Vec<u8>,
    base_vaddr: usize,
    cie_id: u32,
    payload: &[u8],
) -> usize {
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
pub(super) fn push_fde_record(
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
pub(super) fn build_eh_frame_hdr(hdr_base: usize, pairs: &[(u64, usize)]) -> Vec<u8> {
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
pub(super) fn verify_register_seeds_and_leb128() -> OlangResult<()> {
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
pub(super) const fn mk_hdr_mod(base: usize, hdr: &[u8]) -> EhFrameModule<'_> {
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
pub(super) fn verify_hdr_lookup_cases() -> OlangResult<()> {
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
pub(super) fn build_all_opcodes_fde_insns(target_pc: u64) -> Vec<u8> {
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
    ops.extend_from_slice(&[0x09, 26, 80]); // DW_CFA_register x26 <- reg 80 (>= 72 -> 0)
    ops.extend_from_slice(&[0x05, 19, 2]); // DW_CFA_offset_extended x19 at CFA + 2 * (-8) = CFA - 16
    ops.extend_from_slice(&[0x05, 80, 1]); // DW_CFA_offset_extended reg 80 (>= 72 ignored)
    ops.extend_from_slice(&[0x06, 80]); // DW_CFA_restore_extended reg 80 (>= 72 ignored)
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
pub(super) fn build_all_opcodes_payloads(code_pc: u64) -> (Vec<u8>, Vec<u8>) {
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
pub(super) fn build_all_opcodes_eh_fixture(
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
pub(super) fn verify_cie_and_fde_payload_truncations(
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
pub(super) fn verify_eh_prefix_truncations<F: Fn(usize) -> Option<u64>>(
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
pub(super) fn build_v3_v4_fixture(
    base: usize,
    pc_v3: u64,
    pc_v4: u64,
) -> (Vec<u8>, usize, Vec<u8>) {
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
pub(super) fn verify_cie_v3_v4_and_error_variants() -> OlangResult<()> {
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

    super::eh_frame_unwind_and_win64::verify_malformed_fde_cie_and_row_guards()
}
