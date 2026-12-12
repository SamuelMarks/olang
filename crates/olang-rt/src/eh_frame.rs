// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room DWARF `.eh_frame_hdr` and `.eh_frame` virtual stack unwinder for ELF targets.
//!
//! Decodes `PT_GNU_EH_FRAME` binary-search headers, Common Information Entries (`CIE`), and
//! Frame Description Entries (`FDE`) over slice-bounded memory segments, virtually unwinding
//! both active thread stacks and suspended continuation [`MachineContext`](crate::arch::MachineContext)
//! frames on `aarch64` (`AAPCS64` ELF) and `x86_64` (`SysV` ELF) without `libunwind` FFI dependencies.

use crate::arch::MachineContext;
use crate::frametable::{FrameUnwindCursor, SavedCsrSlot, StackMapArch, UnwoundFrame};

/// Converts a `u32` value into `usize` infallibly on 32/64-bit targets without `?` branching.
///
/// # Arguments
/// * `val` - Unsigned 32-bit integer.
///
/// # Returns
/// Widened `usize`.
#[inline]
fn u32_to_usize(val: u32) -> usize {
    usize::try_from(val).unwrap_or(usize::MAX)
}

/// Converts a `u64` value into `usize` on 64-bit targets without `?` branching.
///
/// # Arguments
/// * `val` - Unsigned 64-bit integer.
///
/// # Returns
/// `usize` value.
#[inline]
fn u64_to_usize(val: u64) -> usize {
    usize::try_from(val).unwrap_or(usize::MAX)
}

/// Converts a `usize` address into `i128` without `?` branching.
///
/// # Arguments
/// * `val` - Virtual address as `usize`.
///
/// # Returns
/// Non-negative `i128`.
#[inline]
fn usize_to_i128(val: usize) -> i128 {
    i128::from(u64::try_from(val).unwrap_or(u64::MAX))
}

/// Mapped read-only virtual memory segment belonging to an ELF module (`PT_LOAD`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EhModuleSegment<'a> {
    /// Virtual start address of `bytes` in process memory.
    pub base_addr: usize,
    /// Borrowed segment byte slice `[base_addr .. base_addr + bytes.len())`.
    pub bytes: &'a [u8],
}

impl<'a> EhModuleSegment<'a> {
    /// Returns the suffix subslice starting at `vaddr` if `vaddr` lies within this segment.
    ///
    /// # Arguments
    /// * `vaddr` - Target virtual address.
    ///
    /// # Returns
    /// `Some(&bytes[vaddr - base_addr ..])` when `vaddr` is inside `[base_addr .. base_addr + bytes.len())`.
    #[must_use]
    pub fn slice_from(self, vaddr: usize) -> Option<&'a [u8]> {
        let offset = vaddr.checked_sub(self.base_addr)?;
        let tail = self.bytes.get(offset..)?;
        (!tail.is_empty()).then_some(tail)
    }
}

/// `.eh_frame_hdr` table and enclosing `PT_LOAD` segments for a single loaded ELF image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EhFrameModule<'a> {
    /// Virtual start address of `.eh_frame_hdr` (`PT_GNU_EH_FRAME`).
    pub hdr_base_addr: usize,
    /// Raw `.eh_frame_hdr` bytes.
    pub hdr_bytes: &'a [u8],
    /// Readable `PT_LOAD` segments containing `.eh_frame` CIE and FDE records.
    pub load_segments: Vec<EhModuleSegment<'a>>,
}

impl<'a> EhFrameModule<'a> {
    /// Resolves `vaddr` against `self.load_segments`, returning the remaining bytes from `vaddr`.
    ///
    /// # Arguments
    /// * `vaddr` - Virtual address of a CIE or FDE record.
    ///
    /// # Returns
    /// `Some(&[u8])` starting at `vaddr`, or `None` if unmapped in `self.load_segments`.
    #[must_use]
    pub fn slice_at(&self, vaddr: usize) -> Option<&'a [u8]> {
        self.load_segments
            .iter()
            .find_map(|seg| seg.slice_from(vaddr))
    }
}

/// Controls whether an unwind lookup targets an exact executing PC or the return address after a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PcLookupMode {
    /// Frame 0 snapshot captured at an executing instruction (`lookup_pc = pc`).
    ExactExecutingPc,
    /// Caller frame return address immediately following a `bl` / `call` (`lookup_pc = pc - 1`).
    ReturnAddressAfterCall,
}

/// DWARF hardware register snapshot (`0..32`) stepped across `.eh_frame` activations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DwarfUnwindRegs {
    /// Target architecture (`Aarch64` or `X86_64`).
    pub arch: StackMapArch,
    /// Current instruction pointer (`PC` / `RIP`).
    pub pc: u64,
    /// DWARF general-purpose register file (`0..32`).
    pub regs: [u64; 32],
}

impl DwarfUnwindRegs {
    /// Constructs a live initial seed for `arch` from `(pc, sp, fp, lr)`.
    ///
    /// # Arguments
    /// * `arch` - [`StackMapArch`] (`Aarch64` or `X86_64`).
    /// * `pc` - Executing instruction pointer of Frame 0.
    /// * `sp` - Executing stack pointer of Frame 0.
    /// * `fp` - Executing frame pointer (`x29` / `%rbp`) of Frame 0.
    /// * `lr` - Executing link register (`x30` on `Aarch64`; unused on `X86_64`).
    ///
    /// # Returns
    /// Initialized [`DwarfUnwindRegs`].
    #[must_use]
    pub fn from_live_seed(arch: StackMapArch, pc: u64, sp: usize, fp: usize, lr: u64) -> Self {
        let mut regs = [0_u64; 32];
        let sp_u64 = u64::try_from(sp).unwrap_or(0);
        let fp_u64 = u64::try_from(fp).unwrap_or(0);
        match arch {
            StackMapArch::Aarch64 => {
                let [.., r29, r30, r31] = &mut regs;
                *r29 = fp_u64;
                *r30 = lr;
                *r31 = sp_u64;
            }
            StackMapArch::X86_64
            | StackMapArch::X86_64Win64
            | StackMapArch::Wasm32
            | StackMapArch::Wasm64 => {
                let [_, _, _, _, _, _, r6, r7, _, _, _, _, _, _, _, _, r16, ..] = &mut regs;
                *r6 = fp_u64;
                *r7 = sp_u64;
                *r16 = pc;
            }
        }
        Self { arch, pc, regs }
    }

    /// Reconstructs [`DwarfUnwindRegs`] from a paused `aarch64` POSIX [`MachineContext`].
    ///
    /// # Arguments
    /// * `mc` - Paused fiber [`MachineContext`] saved by `raw_switch_stacks`.
    ///
    /// # Returns
    /// [`DwarfUnwindRegs`] positioned at `raw_switch_stacks`'s resumption label.
    #[must_use]
    pub const fn from_aarch64_machine_context(mc: &MachineContext) -> Self {
        let [
            w0,
            w1,
            w2,
            w3,
            w4,
            w5,
            w6,
            w7,
            w8,
            w9,
            w10,
            w11,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            w20,
            w21,
            ..,
        ] = mc.words;
        let mut regs = [0_u64; 32];
        let [
            ..,
            r19,
            r20,
            r21,
            r22,
            r23,
            r24,
            r25,
            r26,
            r27,
            r28,
            r29,
            r30,
            r31,
        ] = &mut regs;
        *r19 = w0;
        *r20 = w1;
        *r21 = w2;
        *r22 = w3;
        *r23 = w4;
        *r24 = w5;
        *r25 = w6;
        *r26 = w7;
        *r27 = w8;
        *r28 = w9;
        *r29 = w10;
        *r30 = w11;
        *r31 = w20;
        Self {
            arch: StackMapArch::Aarch64,
            pc: w21,
            regs,
        }
    }

    /// Reconstructs [`DwarfUnwindRegs`] from a paused `x86_64` `SysV` [`MachineContext`].
    ///
    /// # Arguments
    /// * `mc` - Paused fiber [`MachineContext`] saved by `raw_switch_stacks`.
    ///
    /// # Returns
    /// [`DwarfUnwindRegs`] positioned at `raw_switch_stacks`'s resumption label.
    #[must_use]
    pub const fn from_x86_64_sysv_machine_context(mc: &MachineContext) -> Self {
        let [w0, w1, w2, w3, w4, w5, w6, w7, ..] = mc.words;
        let mut regs = [0_u64; 32];
        let [
            _,
            _,
            _,
            r3,
            _,
            _,
            r6,
            r7,
            _,
            _,
            _,
            _,
            r12,
            r13,
            r14,
            r15,
            r16,
            ..,
        ] = &mut regs;
        *r3 = w0;
        *r6 = w1;
        *r12 = w2;
        *r13 = w3;
        *r14 = w4;
        *r15 = w5;
        *r7 = w6;
        *r16 = w7;
        Self {
            arch: StackMapArch::X86_64,
            pc: w7,
            regs,
        }
    }
}

/// Decodes an unsigned LEB128 integer from `bytes` starting at `*cursor`.
///
/// # Arguments
/// * `bytes` - Input byte slice.
/// * `cursor` - Mutable byte index advanced past the decoded ULEB128 value.
///
/// # Returns
/// `Some(u64)` on valid ULEB128 encoding, or `None` on truncation/overflow.
#[must_use]
pub fn read_uleb128(bytes: &[u8], cursor: &mut usize) -> Option<u64> {
    let mut acc = 0_u64;
    let mut shift = 0_u32;
    loop {
        let &byte = bytes.get(*cursor)?;
        *cursor = cursor.saturating_add(1);
        acc |= u64::from(byte & 0x7f).checked_shl(shift)?;
        if (byte & 0x80) == 0 {
            return Some(acc);
        }
        shift = shift.saturating_add(7);
    }
}

/// Decodes a signed LEB128 integer from `bytes` starting at `*cursor`.
///
/// # Arguments
/// * `bytes` - Input byte slice.
/// * `cursor` - Mutable byte index advanced past the decoded SLEB128 value.
///
/// # Returns
/// `Some(i64)` on valid SLEB128 encoding, or `None` on truncation/overflow.
#[must_use]
pub fn read_sleb128(bytes: &[u8], cursor: &mut usize) -> Option<i64> {
    let mut acc = 0_u64;
    let mut shift = 0_u32;
    loop {
        let &byte = bytes.get(*cursor)?;
        *cursor = cursor.saturating_add(1);
        acc |= u64::from(byte & 0x7f).checked_shl(shift)?;
        shift = shift.saturating_add(7);
        if (byte & 0x80) == 0 {
            if shift < 64 && (byte & 0x40) != 0 {
                acc |= (!0_u64).wrapping_shl(shift);
            }
            return Some(acc.cast_signed());
        }
    }
}

/// Reads `N` fixed bytes from `bytes` starting at `*cursor`, advancing `*cursor` by `N`.
///
/// # Arguments
/// * `bytes` - Source byte slice.
/// * `cursor` - Mutable byte offset advanced by `N` on success.
///
/// # Returns
/// `Some([u8; N])` when `N` bytes remain at `*cursor`, or `None` on truncation.
fn read_fixed_bytes<const N: usize>(bytes: &[u8], cursor: &mut usize) -> Option<[u8; N]> {
    let end = cursor.saturating_add(N);
    let mut out = [0_u8; N];
    out.copy_from_slice(bytes.get(*cursor..end)?);
    *cursor = end;
    Some(out)
}

/// Reads a `DW_EH_PE_*`-encoded raw signed/unsigned delta from `bytes[*cursor..]`.
///
/// # Arguments
/// * `fmt` - Low nibble `enc & 0x0f` format code.
/// * `bytes` - Source byte slice.
/// * `cursor` - Mutable byte offset.
///
/// # Returns
/// `Some(i128)` decoded value delta, or `None` on unsupported format or truncated input.
fn decode_eh_raw_value(fmt: u8, bytes: &[u8], cursor: &mut usize) -> Option<i128> {
    match fmt {
        0x00 | 0x04 => {
            read_fixed_bytes::<8>(bytes, cursor).map(|b| i128::from(u64::from_le_bytes(b)))
        }
        0x01 => read_uleb128(bytes, cursor).map(i128::from),
        0x02 => read_fixed_bytes::<2>(bytes, cursor).map(|b| i128::from(u16::from_le_bytes(b))),
        0x03 => read_fixed_bytes::<4>(bytes, cursor).map(|b| i128::from(u32::from_le_bytes(b))),
        0x09 => read_sleb128(bytes, cursor).map(i128::from),
        0x0a => read_fixed_bytes::<2>(bytes, cursor).map(|b| i128::from(i16::from_le_bytes(b))),
        0x0b => read_fixed_bytes::<4>(bytes, cursor).map(|b| i128::from(i32::from_le_bytes(b))),
        0x0c => read_fixed_bytes::<8>(bytes, cursor).map(|b| i128::from(i64::from_le_bytes(b))),
        _ => None,
    }
}

/// Decodes a `DW_EH_PE_*` pointer or address-range value from `bytes[*cursor..]`.
///
/// # Arguments
/// * `enc` - `DW_EH_PE_*` encoding byte (`0xff` = omitted).
/// * `bytes` - Slice containing the encoded value.
/// * `cursor` - Mutable byte offset inside `bytes`.
/// * `slice_base_vaddr` - Virtual address of `bytes[0]` (used for `DW_EH_PE_pcrel`).
/// * `datarel_base` - Base virtual address for `DW_EH_PE_datarel` (`.eh_frame_hdr` start).
///
/// # Returns
/// `Some(u64)` resolved virtual address (or size delta when `rel_mode == 0`), else `None`.
#[must_use]
pub fn decode_eh_pointer(
    enc: u8,
    bytes: &[u8],
    cursor: &mut usize,
    slice_base_vaddr: usize,
    datarel_base: usize,
) -> Option<u64> {
    if enc == 0xff {
        return None;
    }
    let field_vaddr = slice_base_vaddr.saturating_add(*cursor);
    let delta = decode_eh_raw_value(enc & 0x0f, bytes, cursor)?;
    let base: i128 = match enc & 0x70 {
        0x00 => 0,
        0x10 => usize_to_i128(field_vaddr),
        0x30 => usize_to_i128(datarel_base),
        _ => return None,
    };
    u64::try_from(base.saturating_add(delta)).ok()
}

/// Binary-searches a module's `.eh_frame_hdr` (`version = 1`) for the FDE covering `lookup_pc`.
///
/// # Arguments
/// * `module` - [`EhFrameModule`] with `PT_GNU_EH_FRAME` bytes.
/// * `lookup_pc` - Instruction virtual address to locate.
///
/// # Returns
/// `Some(fde_vaddr)` of the candidate FDE with greatest `initial_pc <= lookup_pc`, or `None`.
#[must_use]
pub fn lookup_fde_vaddr_in_hdr(module: &EhFrameModule<'_>, lookup_pc: u64) -> Option<usize> {
    let &[ver, eh_ptr_enc, fde_cnt_enc, tbl_enc] = module.hdr_bytes.first_chunk::<4>()?;
    if ver != 1 || tbl_enc != 0x3b {
        return None;
    }
    let mut cur = 4_usize;
    if eh_ptr_enc != 0xff {
        let _ = decode_eh_pointer(
            eh_ptr_enc,
            module.hdr_bytes,
            &mut cur,
            module.hdr_base_addr,
            module.hdr_base_addr,
        )?;
    }
    let fde_count = u64_to_usize(decode_eh_pointer(
        fde_cnt_enc,
        module.hdr_bytes,
        &mut cur,
        module.hdr_base_addr,
        module.hdr_base_addr,
    )?);
    let table_end = cur.saturating_add(fde_count.saturating_mul(8));
    let table_slice = module.hdr_bytes.get(cur..table_end)?;
    let entries = table_slice.as_chunks::<8>().0;
    let hdr_base_i128 = usize_to_i128(module.hdr_base_addr);
    let lookup_i128 = i128::from(lookup_pc);
    let split_idx = entries.partition_point(|pair| {
        let &[p0, p1, p2, p3, ..] = pair;
        let pc_rel = i128::from(i32::from_le_bytes([p0, p1, p2, p3]));
        hdr_base_i128.saturating_add(pc_rel) <= lookup_i128
    });
    let &[.., f0, f1, f2, f3] = entries.iter().take(split_idx).next_back()?;
    let fde_rel = i128::from(i32::from_le_bytes([f0, f1, f2, f3]));
    usize::try_from(hdr_base_i128.saturating_add(fde_rel)).ok()
}

/// Parsed Common Information Entry (`CIE`) parameters governing its referencing FDEs.
#[derive(Clone, Copy, Debug)]
struct ParsedCie<'a> {
    /// Code alignment factor multiplied onto `DW_CFA_advance_loc*` operands.
    code_align: u64,
    /// Signed data alignment factor multiplied onto `DW_CFA_offset*` operands.
    data_align: i64,
    /// DWARF register column holding the return address (`30` on `Aarch64`, `16` on `X86_64`).
    ra_reg: usize,
    /// `DW_EH_PE_*` pointer encoding for FDE `initial_location` / `address_range`.
    fde_ptr_enc: u8,
    /// Whether the CIE augmentation begins with `'z'` (FDE carries ULEB128 augmentation length).
    has_z_augmentation: bool,
    /// Virtual address of `initial_insns[0]`.
    initial_insns_vaddr: usize,
    /// Initial CFA bytecode executed prior to FDE instructions.
    initial_insns: &'a [u8],
}

/// Parses a `.eh_frame` `CIE` starting at `cie_vaddr` inside `module`.
///
/// # Arguments
/// * `module` - Enclosing [`EhFrameModule`].
/// * `cie_vaddr` - Virtual address of the CIE's 4-byte `length` field.
///
/// # Returns
/// `Some(ParsedCie)` when valid, or `None` on malformed/unsupported CIE layout.
fn parse_cie<'a>(module: &EhFrameModule<'a>, cie_vaddr: usize) -> Option<ParsedCie<'a>> {
    let raw = module.slice_at(cie_vaddr)?;
    let &[l0, l1, l2, l3, i0, i1, i2, i3] = raw.first_chunk::<8>()?;
    let body_len = u32_to_usize(u32::from_le_bytes([l0, l1, l2, l3]));
    let cie_id = u32::from_le_bytes([i0, i1, i2, i3]);
    if cie_id != 0 {
        return None;
    }
    let body = raw.get(8..4_usize.saturating_add(body_len))?;
    let body_base_vaddr = cie_vaddr.saturating_add(8);
    let (&version, after_ver) = body.split_first()?;
    if version != 1 && version != 3 && version != 4 {
        return None;
    }
    let nul_rel = after_ver.iter().position(|&b| b == 0)?;
    let (aug_bytes, _) = after_ver.split_at(nul_rel);
    let mut cur = 1_usize.saturating_add(nul_rel).saturating_add(1);
    if version == 4 {
        let _ = read_fixed_bytes::<2>(body, &mut cur)?;
    }
    let code_align = read_uleb128(body, &mut cur)?;
    let data_align = read_sleb128(body, &mut cur)?;
    let ra_reg = if version == 1 {
        let [r] = read_fixed_bytes::<1>(body, &mut cur)?;
        usize::from(r)
    } else {
        u64_to_usize(read_uleb128(body, &mut cur)?)
    };
    let mut fde_ptr_enc = 0x00_u8;
    let has_z = if let Some((&b'z', tail)) = aug_bytes.split_first() {
        let aug_len = u64_to_usize(read_uleb128(body, &mut cur)?);
        let aug_end = cur.saturating_add(aug_len);
        let aug_slice = body.get(cur..aug_end)?;
        let aug_base_vaddr = body_base_vaddr.saturating_add(cur);
        let mut acur = 0_usize;
        for &ch in tail {
            match ch {
                b'L' => {
                    let _ = read_fixed_bytes::<1>(aug_slice, &mut acur)?;
                }
                b'P' => {
                    let [p_enc] = read_fixed_bytes::<1>(aug_slice, &mut acur)?;
                    let _ = decode_eh_pointer(
                        p_enc,
                        aug_slice,
                        &mut acur,
                        aug_base_vaddr,
                        module.hdr_base_addr,
                    )?;
                }
                b'R' => {
                    let [r_enc] = read_fixed_bytes::<1>(aug_slice, &mut acur)?;
                    fde_ptr_enc = r_enc;
                }
                _ => {}
            }
        }
        cur = aug_end;
        true
    } else {
        false
    };
    let (_, initial_insns) = body.split_at(cur);
    Some(ParsedCie {
        code_align,
        data_align,
        ra_reg,
        fde_ptr_enc,
        has_z_augmentation: has_z,
        initial_insns_vaddr: body_base_vaddr.saturating_add(cur),
        initial_insns,
    })
}

/// DWARF CFA recovery rule for a single architectural register column (`0..32`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum CfaRegRule {
    /// Register retains its callee value (`DW_CFA_same_value` / unmodified CSR).
    #[default]
    SameValue,
    /// Register value is explicitly undefined (`DW_CFA_undefined`, e.g. root `_start` `RA`).
    Undefined,
    /// Register was spilled at `*(CFA + signed_byte_offset)`.
    Offset(i64),
    /// Register equals `CFA + signed_byte_offset` (`DW_CFA_val_offset`).
    ValOffset(i64),
    /// Register was copied into `other_dwarf_reg` (`DW_CFA_register`).
    Register(usize),
}

/// Single row of the DWARF Call Frame Information abstract table.
#[derive(Clone, Copy, Debug)]
struct CfaRow {
    /// Base DWARF register used to compute `CFA`.
    cfa_reg: usize,
    /// Signed byte offset added to `regs[cfa_reg]` to form `CFA`.
    cfa_offset: i64,
    /// Per-register recovery rules (`0..32`).
    rules: [CfaRegRule; 32],
    /// Whether `DW_CFA_AARCH64_negate_ra_state` signed `x30` with `PAC-RET`.
    ra_signed: bool,
}

impl Default for CfaRow {
    fn default() -> Self {
        Self {
            cfa_reg: 0,
            cfa_offset: 0,
            rules: [CfaRegRule::SameValue; 32],
            ra_signed: false,
        }
    }
}

/// Context passed into [`run_cfa_bytecode`] while interpreting CIE/FDE instructions.
struct CfaExecEnv<'a> {
    /// Parent [`ParsedCie`] alignment factors and pointer encoding.
    cie: &'a ParsedCie<'a>,
    /// Virtual address of `insns[0]` for `DW_CFA_set_loc` `pcrel` resolution.
    insns_vaddr: usize,
    /// `.eh_frame_hdr` base address for `datarel` resolution.
    datarel_base: usize,
    /// Initial CIE row used by `DW_CFA_restore` / `DW_CFA_restore_extended`.
    initial_row: &'a CfaRow,
}

/// Assigns `rule` to `row.rules[reg]` when `reg < 32` (ignoring SIMD/vector columns `>= 32`).
///
/// # Arguments
/// * `row` - Active [`CfaRow`].
/// * `reg` - DWARF register index.
/// * `rule` - Replacement [`CfaRegRule`].
fn set_reg_rule(row: &mut CfaRow, reg: u64, rule: CfaRegRule) {
    if let Some(slot) = row.rules.get_mut(u64_to_usize(reg)) {
        *slot = rule;
    }
}

/// Restores `row.rules[reg]` from `initial_row.rules[reg]` when `reg < 32`.
///
/// # Arguments
/// * `row` - Active [`CfaRow`].
/// * `initial_row` - Baseline CIE [`CfaRow`].
/// * `reg` - DWARF register index.
fn restore_reg_rule(row: &mut CfaRow, initial_row: &CfaRow, reg: u64) {
    if let Some((dst, &init_rule)) = row
        .rules
        .iter_mut()
        .zip(initial_row.rules.iter())
        .nth(u64_to_usize(reg))
    {
        *dst = init_rule;
    }
}

/// Executes `DW_CFA` location-advance and state-stack opcodes (`0x00..=0x04`, `0x0a..=0x0b`).
///
/// # Arguments
/// * `op` - Extended CFA opcode byte.
/// * `insns` - CFA instruction byte slice.
/// * `cur` - Mutable instruction cursor.
/// * `cur_pc` - Mutable abstract location counter.
/// * `row` - Mutable active [`CfaRow`].
/// * `stack` - `DW_CFA_remember_state` stack.
/// * `env` - [`CfaExecEnv`] parameters.
///
/// # Returns
/// `Some(true)` if `op` was handled, `Some(false)` to delegate to register/CFA opcodes, or `None` on error.
fn step_cfa_loc_or_state_op(
    op: u8,
    insns: &[u8],
    cur: &mut usize,
    cur_pc: &mut u64,
    row: &mut CfaRow,
    stack: &mut Vec<CfaRow>,
    env: &CfaExecEnv<'_>,
) -> Option<bool> {
    match op {
        0x00 => {}
        0x01 => {
            *cur_pc = decode_eh_pointer(
                env.cie.fde_ptr_enc,
                insns,
                cur,
                env.insns_vaddr,
                env.datarel_base,
            )?;
        }
        0x02 => {
            let [d] = read_fixed_bytes::<1>(insns, cur)?;
            *cur_pc = cur_pc.saturating_add(u64::from(d).saturating_mul(env.cie.code_align));
        }
        0x03 => {
            let b = read_fixed_bytes::<2>(insns, cur)?;
            let d = u64::from(u16::from_le_bytes(b));
            *cur_pc = cur_pc.saturating_add(d.saturating_mul(env.cie.code_align));
        }
        0x04 => {
            let b = read_fixed_bytes::<4>(insns, cur)?;
            let d = u64::from(u32::from_le_bytes(b));
            *cur_pc = cur_pc.saturating_add(d.saturating_mul(env.cie.code_align));
        }
        0x0a => stack.push(*row),
        0x0b => *row = stack.pop()?,
        _ => return Some(false),
    }
    Some(true)
}

/// Executes extended DWARF CFA opcodes `0x00..=0x2e` inside [`run_cfa_bytecode`].
///
/// # Arguments
/// * `op` - Extended CFA opcode byte (`op & 0xc0 == 0`).
/// * `insns` - CFA instruction byte slice.
/// * `cur` - Mutable instruction cursor.
/// * `cur_pc` - Mutable abstract location counter.
/// * `row` - Mutable active [`CfaRow`].
/// * `stack` - `DW_CFA_remember_state` stack.
/// * `env` - [`CfaExecEnv`] parameters.
///
/// # Returns
/// `Some(())` on valid instruction execution, or `None` on malformed/unknown bytecode.
fn step_extended_cfa_op(
    op: u8,
    insns: &[u8],
    cur: &mut usize,
    cur_pc: &mut u64,
    row: &mut CfaRow,
    stack: &mut Vec<CfaRow>,
    env: &CfaExecEnv<'_>,
) -> Option<()> {
    if step_cfa_loc_or_state_op(op, insns, cur, cur_pc, row, stack, env)? {
        return Some(());
    }
    match op {
        0x05 => {
            let reg = read_uleb128(insns, cur)?;
            let fact = read_uleb128(insns, cur)?.cast_signed();
            set_reg_rule(
                row,
                reg,
                CfaRegRule::Offset(fact.saturating_mul(env.cie.data_align)),
            );
        }
        0x06 => {
            let reg = read_uleb128(insns, cur)?;
            restore_reg_rule(row, env.initial_row, reg);
        }
        0x07 => {
            let reg = read_uleb128(insns, cur)?;
            set_reg_rule(row, reg, CfaRegRule::Undefined);
        }
        0x08 => {
            let reg = read_uleb128(insns, cur)?;
            set_reg_rule(row, reg, CfaRegRule::SameValue);
        }
        0x09 => {
            let reg = read_uleb128(insns, cur)?;
            let src = u64_to_usize(read_uleb128(insns, cur)?);
            set_reg_rule(row, reg, CfaRegRule::Register(src));
        }
        0x0c => {
            row.cfa_reg = u64_to_usize(read_uleb128(insns, cur)?);
            row.cfa_offset = read_uleb128(insns, cur)?.cast_signed();
        }
        0x0d => {
            row.cfa_reg = u64_to_usize(read_uleb128(insns, cur)?);
        }
        0x0e => {
            row.cfa_offset = read_uleb128(insns, cur)?.cast_signed();
        }
        0x0f => {
            let len = u64_to_usize(read_uleb128(insns, cur)?);
            *cur = cur.saturating_add(len);
            let _ = insns.get(..*cur)?;
        }
        0x10 | 0x16 => {
            let _reg = read_uleb128(insns, cur)?;
            let len = u64_to_usize(read_uleb128(insns, cur)?);
            *cur = cur.saturating_add(len);
            let _ = insns.get(..*cur)?;
        }
        0x11 => {
            let reg = read_uleb128(insns, cur)?;
            let sfact = read_sleb128(insns, cur)?;
            set_reg_rule(
                row,
                reg,
                CfaRegRule::Offset(sfact.saturating_mul(env.cie.data_align)),
            );
        }
        0x12 => {
            row.cfa_reg = u64_to_usize(read_uleb128(insns, cur)?);
            let soff = read_sleb128(insns, cur)?;
            row.cfa_offset = soff.saturating_mul(env.cie.data_align);
        }
        0x13 => {
            let soff = read_sleb128(insns, cur)?;
            row.cfa_offset = soff.saturating_mul(env.cie.data_align);
        }
        0x14 => {
            let reg = read_uleb128(insns, cur)?;
            let fact = read_uleb128(insns, cur)?.cast_signed();
            set_reg_rule(
                row,
                reg,
                CfaRegRule::ValOffset(fact.saturating_mul(env.cie.data_align)),
            );
        }
        0x15 => {
            let reg = read_uleb128(insns, cur)?;
            let sfact = read_sleb128(insns, cur)?;
            set_reg_rule(
                row,
                reg,
                CfaRegRule::ValOffset(sfact.saturating_mul(env.cie.data_align)),
            );
        }
        0x2d => {
            row.ra_signed = !row.ra_signed;
        }
        0x2e => {
            let _ = read_uleb128(insns, cur)?;
        }
        _ => return None,
    }
    Some(())
}

/// Runs DWARF CFA bytecode `insns` while `cur_pc <= limit_pc`, mutating `row`.
///
/// # Arguments
/// * `insns` - Raw CFA instruction stream.
/// * `start_pc` - Initial location counter (`0` for CIE, `initial_location` for FDE).
/// * `limit_pc` - Inclusive upper PC bound (`u64::MAX` for CIE, `lookup_pc` for FDE).
/// * `row` - Mutable [`CfaRow`] updated in place.
/// * `env` - [`CfaExecEnv`] parameters.
///
/// # Returns
/// `Some(())` when execution reaches `insns.len()` or `cur_pc > limit_pc`, else `None`.
fn run_cfa_bytecode(
    insns: &[u8],
    start_pc: u64,
    limit_pc: u64,
    row: &mut CfaRow,
    env: &CfaExecEnv<'_>,
) -> Option<()> {
    let mut cur = 0_usize;
    let mut cur_pc = start_pc;
    let mut stack = Vec::new();
    while cur_pc <= limit_pc {
        let Some(&op) = insns.get(cur) else {
            break;
        };
        cur = cur.saturating_add(1);
        match op & 0xc0 {
            0x40 => {
                let delta = u64::from(op & 0x3f).saturating_mul(env.cie.code_align);
                cur_pc = cur_pc.saturating_add(delta);
            }
            0x80 => {
                let reg = u64::from(op & 0x3f);
                let fact = read_uleb128(insns, &mut cur)?.cast_signed();
                set_reg_rule(
                    row,
                    reg,
                    CfaRegRule::Offset(fact.saturating_mul(env.cie.data_align)),
                );
            }
            0xc0 => {
                restore_reg_rule(row, env.initial_row, u64::from(op & 0x3f));
            }
            _ => {
                step_extended_cfa_op(op, insns, &mut cur, &mut cur_pc, row, &mut stack, env)?;
            }
        }
    }
    Some(())
}

/// Strips `AArch64` `PAC-RET` pointer-authentication bits from `raw_ra` using hardware `XPACLRI` (`HINT #7`).
///
/// # Arguments
/// * `raw_ra` - Potentially `PAC`-signed link-register return address.
///
/// # Returns
/// Canonical virtual return address with any `PAC` signature bits cleared.
#[cfg(target_arch = "aarch64")]
#[must_use]
pub fn strip_aarch64_pac(raw_ra: u64) -> u64 {
    let stripped: u64;
    // SAFETY: `HINT #7` (`XPACLRI`) strips `PAC` signature bits in `x30` on ARMv8.3+ and executes
    // as an architectural `NOP` on ARMv8.0..8.2; `x30` is declared clobbered via `out("x30") _`.
    unsafe {
        core::arch::asm!(
            "mov x30, {inp}",
            "hint #7",
            "mov {out}, x30",
            inp = in(reg) raw_ra,
            out = lateout(reg) stripped,
            out("x30") _,
            options(nomem, nostack, preserves_flags),
        );
    }
    stripped
}

/// Strips `AArch64` `PAC-RET` upper signature bits from `raw_ra` on non-`aarch64` host test builds.
///
/// # Arguments
/// * `raw_ra` - Potentially `PAC`-signed 64-bit link-register address.
///
/// # Returns
/// Canonical 48-bit virtual return address.
#[cfg(not(target_arch = "aarch64"))]
#[must_use]
pub const fn strip_aarch64_pac(raw_ra: u64) -> u64 {
    raw_ra & 0x0000_ffff_ffff_ffff
}

/// Evaluates `row` against `state` and `read_stack_u64`, updating `state` and `saved_csrs` to the caller frame.
///
/// # Arguments
/// * `row` - Resolved [`CfaRow`] at `lookup_pc`.
/// * `ra_reg` - DWARF return-address column from [`ParsedCie`].
/// * `state` - Mutable [`DwarfUnwindRegs`] advanced to the caller activation.
/// * `saved_csrs` - Cumulative stack spill addresses of callee-saved DWARF registers `0..32`.
/// * `stack_bounds` - Enclosing `(low_sp, stack_top)` bounds stamped onto the returned [`UnwoundFrame`].
/// * `read_stack_u64` - Safe stack memory reader returning `Some(u64)` for valid 8-byte stack addresses.
///
/// # Returns
/// `Some(UnwoundFrame)` for the caller activation, or `None` when unwinding reaches a terminal frame.
fn materialize_caller_frame(
    row: &CfaRow,
    ra_reg: usize,
    state: &mut DwarfUnwindRegs,
    saved_csrs: &mut [Option<usize>; 32],
    stack_bounds: (usize, usize),
    read_stack_u64: &dyn Fn(usize) -> Option<u64>,
) -> Option<UnwoundFrame> {
    let &cfa_base = state.regs.get(row.cfa_reg)?;
    let cfa_u64 = cfa_base.checked_add_signed(row.cfa_offset)?;
    let cfa_usize = u64_to_usize(cfa_u64);
    if cfa_usize == 0 {
        return None;
    }

    let mut next_regs = state.regs;
    for ((idx, (dst, &rule)), csr_slot) in next_regs
        .iter_mut()
        .zip(row.rules.iter())
        .enumerate()
        .zip(saved_csrs.iter_mut())
    {
        *dst = match rule {
            CfaRegRule::SameValue => *dst,
            CfaRegRule::Undefined => 0,
            CfaRegRule::Offset(off) => {
                let off_isize = isize::try_from(off).unwrap_or(0);
                let slot_addr = cfa_usize.checked_add_signed(off_isize)?;
                let word = read_stack_u64(slot_addr)?;
                let reg_u16 = u16::try_from(idx).unwrap_or(u16::MAX);
                if state.arch.is_callee_saved_reg(reg_u16) {
                    *csr_slot = Some(slot_addr);
                }
                word
            }
            CfaRegRule::ValOffset(off) => cfa_u64.checked_add_signed(off)?,
            CfaRegRule::Register(src) => state.regs.get(src).copied().unwrap_or(0),
        };
    }

    match state.arch {
        StackMapArch::Aarch64 => {
            let [.., r31] = &mut next_regs;
            *r31 = cfa_u64;
        }
        StackMapArch::X86_64
        | StackMapArch::X86_64Win64
        | StackMapArch::Wasm32
        | StackMapArch::Wasm64 => {
            let [_, _, _, _, _, _, _, r7, ..] = &mut next_regs;
            *r7 = cfa_u64;
        }
    }
    let raw_ra = next_regs.get(ra_reg).copied().unwrap_or(0);
    let next_pc = if row.ra_signed && state.arch == StackMapArch::Aarch64 {
        strip_aarch64_pac(raw_ra)
    } else {
        raw_ra
    };
    if next_pc == 0 {
        return None;
    }

    let frame_fp = match state.arch {
        StackMapArch::Aarch64 => {
            let [.., r29, _, _] = next_regs;
            u64_to_usize(r29)
        }
        StackMapArch::X86_64
        | StackMapArch::X86_64Win64
        | StackMapArch::Wasm32
        | StackMapArch::Wasm64 => {
            let [_, _, _, _, _, _, r6, ..] = next_regs;
            u64_to_usize(r6)
        }
    };
    let mut csr_vec = Vec::new();
    for (idx, slot_opt) in saved_csrs.iter().enumerate() {
        if let Some(slot_addr) = *slot_opt {
            csr_vec.push(SavedCsrSlot {
                dwarf_reg: u16::try_from(idx).unwrap_or(0),
                slot_addr,
            });
        }
    }

    state.regs = next_regs;
    state.pc = next_pc;
    Some(UnwoundFrame {
        return_pc: next_pc,
        call_sp: cfa_usize,
        frame_fp,
        stack_bounds,
        saved_csr_slots: csr_vec,
    })
}

/// Virtually unwinds one activation frame across `modules` using `.eh_frame_hdr` + `.eh_frame`.
///
/// # Arguments
/// * `modules` - Loaded ELF modules exposing `.eh_frame_hdr` and `PT_LOAD` slices.
/// * `state` - Mutable [`DwarfUnwindRegs`] stepped from callee to caller.
/// * `saved_csrs` - Cumulative CSR stack-slot tracker (`0..32`).
/// * `mode` - [`PcLookupMode`] (`ExactExecutingPc` on Frame 0, `ReturnAddressAfterCall` thereafter).
/// * `stack_bounds` - Enclosing `(low_sp, stack_top)` stack interval.
/// * `read_stack_u64` - Stack memory reader callback.
///
/// # Returns
/// `Some(UnwoundFrame)` of the caller activation, or `None` if `state.pc` has no FDE or hits root.
pub fn unwind_one_eh_frame(
    modules: &[EhFrameModule<'_>],
    state: &mut DwarfUnwindRegs,
    saved_csrs: &mut [Option<usize>; 32],
    mode: PcLookupMode,
    stack_bounds: (usize, usize),
    read_stack_u64: &dyn Fn(usize) -> Option<u64>,
) -> Option<UnwoundFrame> {
    if state.pc == 0 {
        return None;
    }
    let lookup_pc = match mode {
        PcLookupMode::ExactExecutingPc => state.pc,
        PcLookupMode::ReturnAddressAfterCall => state.pc.saturating_sub(1),
    };
    let lookup_pc_usize = u64_to_usize(lookup_pc);
    let (module, fde_vaddr) = modules.iter().find_map(|m| {
        m.slice_at(lookup_pc_usize)?;
        lookup_fde_vaddr_in_hdr(m, lookup_pc).map(|va| (m, va))
    })?;
    let fde_raw = module.slice_at(fde_vaddr)?;
    let &[l0, l1, l2, l3, c0, c1, c2, c3] = fde_raw.first_chunk::<8>()?;
    let body_len = u32_to_usize(u32::from_le_bytes([l0, l1, l2, l3]));
    let cie_delta = u32_to_usize(u32::from_le_bytes([c0, c1, c2, c3]));
    if body_len < 8 || cie_delta == 0 {
        return None;
    }
    let fde_bytes = fde_raw.get(..4_usize.saturating_add(body_len))?;
    let cie_vaddr = fde_vaddr.saturating_add(4).checked_sub(cie_delta)?;
    let cie = parse_cie(module, cie_vaddr)?;

    let mut cur = 8_usize;
    let init_loc = decode_eh_pointer(
        cie.fde_ptr_enc,
        fde_bytes,
        &mut cur,
        fde_vaddr,
        module.hdr_base_addr,
    )?;
    let range_enc = cie.fde_ptr_enc & 0x0f;
    let addr_range = decode_eh_pointer(range_enc, fde_bytes, &mut cur, 0, 0)?;
    if lookup_pc < init_loc || lookup_pc >= init_loc.saturating_add(addr_range) {
        return None;
    }
    if cie.has_z_augmentation {
        let aug_len = u64_to_usize(read_uleb128(fde_bytes, &mut cur)?);
        cur = cur.saturating_add(aug_len);
    }
    let fde_insns = fde_bytes.get(cur..)?;
    let fde_insns_vaddr = fde_vaddr.saturating_add(cur);

    let dummy_init = CfaRow::default();
    let mut init_row = CfaRow::default();
    run_cfa_bytecode(
        cie.initial_insns,
        0,
        u64::MAX,
        &mut init_row,
        &CfaExecEnv {
            cie: &cie,
            insns_vaddr: cie.initial_insns_vaddr,
            datarel_base: module.hdr_base_addr,
            initial_row: &dummy_init,
        },
    )?;

    let mut active_row = init_row;
    run_cfa_bytecode(
        fde_insns,
        init_loc,
        lookup_pc,
        &mut active_row,
        &CfaExecEnv {
            cie: &cie,
            insns_vaddr: fde_insns_vaddr,
            datarel_base: module.hdr_base_addr,
            initial_row: &init_row,
        },
    )?;

    materialize_caller_frame(
        &active_row,
        cie.ra_reg,
        state,
        saved_csrs,
        stack_bounds,
        read_stack_u64,
    )
}

/// Stateful [`FrameUnwindCursor`] stepping outward across ELF `.eh_frame` activations.
pub struct EhFrameUnwindCursor<'a> {
    /// Loaded ELF `.eh_frame_hdr` + `PT_LOAD` modules.
    modules: &'a [EhFrameModule<'a>],
    /// Current register snapshot.
    state: DwarfUnwindRegs,
    /// Cumulative CSR spill slot addresses from inner frames.
    saved_csrs: [Option<usize>; 32],
    /// Next lookup mode (`ExactExecutingPc` on first step, `ReturnAddressAfterCall` thereafter).
    mode: PcLookupMode,
    /// Enclosing `(low_sp, stack_top)` stack segment bounds.
    stack_bounds: (usize, usize),
    /// Safe stack-word reader callback.
    read_stack_u64: &'a dyn Fn(usize) -> Option<u64>,
    /// Terminal flag latched once unwinding exits `stack_bounds` or hits `RA == 0`.
    finished: bool,
}

impl<'a> EhFrameUnwindCursor<'a> {
    /// Creates a new [`EhFrameUnwindCursor`] starting from `seed` inside `stack_bounds`.
    ///
    /// # Arguments
    /// * `modules` - Loaded [`EhFrameModule`] slice.
    /// * `seed` - Frame 0 [`DwarfUnwindRegs`] snapshot.
    /// * `stack_bounds` - Enclosing `(low_sp, stack_top)` stack bounds.
    /// * `read_stack_u64` - Callback reading an 8-byte `u64` at a stack virtual address.
    ///
    /// # Returns
    /// Initialized [`EhFrameUnwindCursor`].
    #[must_use]
    pub const fn new(
        modules: &'a [EhFrameModule<'a>],
        seed: DwarfUnwindRegs,
        stack_bounds: (usize, usize),
        read_stack_u64: &'a dyn Fn(usize) -> Option<u64>,
    ) -> Self {
        Self {
            modules,
            state: seed,
            saved_csrs: [None; 32],
            mode: PcLookupMode::ExactExecutingPc,
            stack_bounds,
            read_stack_u64,
            finished: false,
        }
    }
}

impl FrameUnwindCursor for EhFrameUnwindCursor<'_> {
    fn next_frame(&mut self) -> Option<UnwoundFrame> {
        if self.finished {
            return None;
        }
        let prev_sp = match self.state.arch {
            StackMapArch::Aarch64 => {
                let [.., r31] = self.state.regs;
                u64_to_usize(r31)
            }
            StackMapArch::X86_64
            | StackMapArch::X86_64Win64
            | StackMapArch::Wasm32
            | StackMapArch::Wasm64 => {
                let [_, _, _, _, _, _, _, r7, ..] = self.state.regs;
                u64_to_usize(r7)
            }
        };
        if prev_sp >= self.stack_bounds.1 {
            self.finished = true;
            return None;
        }
        let step_mode = self.mode;
        self.mode = PcLookupMode::ReturnAddressAfterCall;
        let Some(frame) = unwind_one_eh_frame(
            self.modules,
            &mut self.state,
            &mut self.saved_csrs,
            step_mode,
            self.stack_bounds,
            self.read_stack_u64,
        ) else {
            self.finished = true;
            return None;
        };
        if frame.call_sp <= prev_sp || frame.call_sp > self.stack_bounds.1 {
            self.finished = true;
            return None;
        }
        Some(frame)
    }
}
