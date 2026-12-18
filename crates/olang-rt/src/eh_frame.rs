// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room DWARF `.eh_frame_hdr` / `.eh_frame` and Mach-O `__unwind_info` virtual stack unwinders.
//!
//! Decodes ELF `PT_GNU_EH_FRAME` binary-search headers, Common Information Entries (`CIE`),
//! Frame Description Entries (`FDE`), and Apple Darwin `__TEXT,__unwind_info` compact-unwind
//! encodings over slice-bounded memory segments, virtually unwinding both active thread stacks
//! and suspended continuation [`MachineContext`](crate::arch::MachineContext) frames across all
//! 5 Tier-1 native CPU architectures (`aarch64`, `x86_64`, `riscv64`, `s390x`, `powerpc64le`)
//! without `libunwind` FFI dependencies.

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

/// Width of the virtual DWARF register file (`0..72`), covering `ppc64le` Link Register `65` and
/// Condition Register `70` across all 5 Tier-1 CPU architectures.
pub const DWARF_REG_FILE_LEN: usize = 72;

/// DWARF hardware register snapshot (`0..72`) stepped across `.eh_frame` and `__unwind_info` activations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DwarfUnwindRegs {
    /// Target architecture (`Aarch64`, `X86_64`, `X86_64Win64`, `Riscv64`, `S390x`, or `Ppc64le`).
    pub arch: StackMapArch,
    /// Current instruction pointer (`PC` / `RIP`).
    pub pc: u64,
    /// DWARF register file (`0..72`, including `ppc64le` `LR = 65` and `CR = 70`).
    pub regs: [u64; DWARF_REG_FILE_LEN],
}

impl DwarfUnwindRegs {
    /// Constructs a live initial seed for `arch` from `(pc, sp, fp, lr)`.
    ///
    /// # Arguments
    /// * `arch` - [`StackMapArch`] target ABI.
    /// * `pc` - Executing instruction pointer of Frame 0.
    /// * `sp` - Executing stack pointer of Frame 0.
    /// * `fp` - Executing frame pointer (`x29` / `%rbp` / `s0` / `%r11` / `r31`) of Frame 0.
    /// * `lr` - Executing link register (`x30` / `ra` / `%r14` / `lr`; unused on `X86_64`).
    ///
    /// # Returns
    /// Initialized [`DwarfUnwindRegs`].
    #[must_use]
    pub fn from_live_seed(arch: StackMapArch, pc: u64, sp: usize, fp: usize, lr: u64) -> Self {
        let mut regs = [0_u64; DWARF_REG_FILE_LEN];
        let sp_u64 = u64::try_from(sp).unwrap_or(0);
        let fp_u64 = u64::try_from(fp).unwrap_or(0);
        let sp_idx = usize::from(arch.sp_dwarf_reg());
        let fp_idx = usize::from(arch.fp_dwarf_reg());
        let ra_idx = usize::from(arch.ra_dwarf_reg());
        let _ = regs.get_mut(fp_idx).map(|slot| *slot = fp_u64);
        let _ = regs.get_mut(sp_idx).map(|slot| *slot = sp_u64);
        let ra_seed = match arch {
            StackMapArch::Aarch64
            | StackMapArch::Riscv64
            | StackMapArch::S390x
            | StackMapArch::Ppc64le => lr,
            StackMapArch::X86_64
            | StackMapArch::X86_64Win64
            | StackMapArch::Wasm32
            | StackMapArch::Wasm64 => pc,
        };
        let _ = regs.get_mut(ra_idx).map(|slot| *slot = ra_seed);
        Self { arch, pc, regs }
    }

    /// Reconstructs [`DwarfUnwindRegs`] from a paused `aarch64` [`MachineContext`].
    ///
    /// # Arguments
    /// * `mc` - Paused fiber [`MachineContext`] saved by `raw_switch_stacks`.
    ///
    /// # Returns
    /// [`DwarfUnwindRegs`] positioned at `raw_switch_stacks`'s resumption label.
    #[must_use]
    pub fn from_aarch64_machine_context(mc: &MachineContext) -> Self {
        let mut regs = [0_u64; DWARF_REG_FILE_LEN];
        for (dst, &val) in regs.iter_mut().skip(19).take(12).zip(mc.words.iter()) {
            *dst = val;
        }
        let sp_val = mc.words.get(20).copied().unwrap_or(0);
        let _ = regs.get_mut(31).map(|sp_slot| *sp_slot = sp_val);
        Self {
            arch: StackMapArch::Aarch64,
            pc: mc.words.get(21).copied().unwrap_or(0),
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
    pub fn from_x86_64_sysv_machine_context(mc: &MachineContext) -> Self {
        let mut regs = [0_u64; DWARF_REG_FILE_LEN];
        for (dwarf_reg, word_idx) in [
            (3_usize, 0_usize),
            (6, 1),
            (12, 2),
            (13, 3),
            (14, 4),
            (15, 5),
            (7, 6),
            (16, 7),
        ] {
            let val = mc.words.get(word_idx).copied().unwrap_or(0);
            let _ = regs.get_mut(dwarf_reg).map(|dst| *dst = val);
        }
        Self {
            arch: StackMapArch::X86_64,
            pc: mc.words.get(7).copied().unwrap_or(0),
            regs,
        }
    }

    /// Reconstructs [`DwarfUnwindRegs`] from a paused `x86_64` Microsoft `Win64` [`MachineContext`].
    ///
    /// # Arguments
    /// * `mc` - Paused `Win64` fiber [`MachineContext`].
    ///
    /// # Returns
    /// [`DwarfUnwindRegs`] positioned at `raw_switch_stacks`'s resumption label.
    #[must_use]
    pub fn from_x86_64_win64_machine_context(mc: &MachineContext) -> Self {
        let mut regs = [0_u64; DWARF_REG_FILE_LEN];
        for (dwarf_reg, word_idx) in [
            (3_usize, 0_usize),
            (6, 1),
            (5, 2),
            (4, 3),
            (12, 4),
            (13, 5),
            (14, 6),
            (15, 7),
            (7, 8),
            (16, 9),
        ] {
            let val = mc.words.get(word_idx).copied().unwrap_or(0);
            let _ = regs.get_mut(dwarf_reg).map(|dst| *dst = val);
        }
        Self {
            arch: StackMapArch::X86_64Win64,
            pc: mc.words.get(9).copied().unwrap_or(0),
            regs,
        }
    }

    /// Reconstructs [`DwarfUnwindRegs`] from a paused `riscv64` (`LP64D` psABI) [`MachineContext`].
    ///
    /// # Arguments
    /// * `mc` - Paused `riscv64` fiber [`MachineContext`].
    ///
    /// # Returns
    /// [`DwarfUnwindRegs`] positioned at `raw_switch_stacks`'s resumption label.
    #[must_use]
    pub fn from_riscv64_machine_context(mc: &MachineContext) -> Self {
        let mut regs = [0_u64; DWARF_REG_FILE_LEN];
        for (dwarf_reg, word_idx) in [
            (1_usize, 0_usize),
            (2, 1),
            (8, 2),
            (9, 3),
            (18, 4),
            (19, 5),
            (20, 6),
            (21, 7),
            (22, 8),
            (23, 9),
            (24, 10),
            (25, 11),
            (26, 12),
            (27, 13),
        ] {
            let val = mc.words.get(word_idx).copied().unwrap_or(0);
            let _ = regs.get_mut(dwarf_reg).map(|dst| *dst = val);
        }
        Self {
            arch: StackMapArch::Riscv64,
            pc: mc.words.get(26).copied().unwrap_or(0),
            regs,
        }
    }

    /// Reconstructs [`DwarfUnwindRegs`] from a paused `s390x` (ELF z/Architecture) [`MachineContext`].
    ///
    /// # Arguments
    /// * `mc` - Paused `s390x` fiber [`MachineContext`].
    ///
    /// # Returns
    /// [`DwarfUnwindRegs`] positioned at `raw_switch_stacks`'s resumption label.
    #[must_use]
    pub fn from_s390x_machine_context(mc: &MachineContext) -> Self {
        let mut regs = [0_u64; DWARF_REG_FILE_LEN];
        for (dst, &val) in regs.iter_mut().skip(6).take(10).zip(mc.words.iter()) {
            *dst = val;
        }
        Self {
            arch: StackMapArch::S390x,
            pc: mc.words.get(18).copied().unwrap_or(0),
            regs,
        }
    }

    /// Reconstructs [`DwarfUnwindRegs`] from a paused `powerpc64le` (`ELFv2`) [`MachineContext`],
    /// including `r1`, `r2` (`TOC`), `r14..r31`, Link Register (`65`), and Condition Register (`70`).
    ///
    /// # Arguments
    /// * `mc` - Paused `ppc64le` fiber [`MachineContext`].
    ///
    /// # Returns
    /// [`DwarfUnwindRegs`] positioned at `raw_switch_stacks`'s resumption label.
    #[must_use]
    pub fn from_ppc64le_machine_context(mc: &MachineContext) -> Self {
        let mut regs = [0_u64; DWARF_REG_FILE_LEN];
        let [_, r1, r2, ..] = &mut regs;
        *r1 = mc.words.first().copied().unwrap_or(0);
        *r2 = mc.words.get(1).copied().unwrap_or(0);
        for (dst, &val) in regs
            .iter_mut()
            .skip(14)
            .take(18)
            .zip(mc.words.iter().skip(2))
        {
            *dst = val;
        }
        let [.., lr, _, _, _, _, cr, _] = &mut regs;
        *lr = mc.words.get(38).copied().unwrap_or(0);
        *cr = mc.words.get(39).copied().unwrap_or(0);
        Self {
            arch: StackMapArch::Ppc64le,
            pc: mc.words.get(40).copied().unwrap_or(0),
            regs,
        }
    }

    /// Reconstructs [`DwarfUnwindRegs`] from `mc` according to `arch`.
    ///
    /// # Arguments
    /// * `arch` - Target [`StackMapArch`] layout stored in `mc`.
    /// * `mc` - Paused fiber [`MachineContext`].
    ///
    /// # Returns
    /// Populated [`DwarfUnwindRegs`] for `arch`.
    #[must_use]
    pub fn from_machine_context_for_arch(arch: StackMapArch, mc: &MachineContext) -> Self {
        match arch {
            StackMapArch::Aarch64 => Self::from_aarch64_machine_context(mc),
            StackMapArch::X86_64 => Self::from_x86_64_sysv_machine_context(mc),
            StackMapArch::X86_64Win64 => Self::from_x86_64_win64_machine_context(mc),
            StackMapArch::Riscv64 => Self::from_riscv64_machine_context(mc),
            StackMapArch::S390x => Self::from_s390x_machine_context(mc),
            StackMapArch::Ppc64le => Self::from_ppc64le_machine_context(mc),
            StackMapArch::Wasm32 | StackMapArch::Wasm64 => Self::from_live_seed(arch, 0, 0, 0, 0),
        }
    }
}

/// Seeds initial CSR slot addresses from a live heap-pinned [`MachineContext`] base address.
///
/// Ensures heap pointers residing strictly inside suspended fiber `MachineContext.words` callee-saved GPRs
/// are traced and relocated in place during minor GC and evacuating `Gc.compact`.
///
/// # Arguments
/// * `arch` - Target [`StackMapArch`] governing `MachineContext.words` CSR offsets.
/// * `mc_mut_addr` - Optional live mutable `MachineContext` virtual address (`with_exposed_provenance_mut`).
///
/// # Returns
/// `[Option<usize>; DWARF_REG_FILE_LEN]` seeded with `&mut (*mc).words[word_idx]` for every GPR CSR on `arch`.
#[must_use]
pub fn seed_csr_slots_from_machine_context_addr(
    arch: StackMapArch,
    mc_mut_addr: Option<usize>,
) -> [Option<usize>; DWARF_REG_FILE_LEN] {
    let mut slots = [None; DWARF_REG_FILE_LEN];
    if let Some(base) = mc_mut_addr
        && base != 0
    {
        for &(dwarf_reg, word_idx) in arch.machine_context_gpr_csr_words() {
            let addr = base.saturating_add(word_idx.saturating_mul(8));
            let _ = slots
                .get_mut(usize::from(dwarf_reg))
                .map(|dst| *dst = Some(addr));
        }
    }
    slots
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
/// * `is_relative` - `true` when `(enc & 0x70) != 0` (`DW_EH_PE_absptr` is signed `intptr_t`).
/// * `bytes` - Source byte slice.
/// * `cursor` - Mutable byte offset.
///
/// # Returns
/// `Some(i128)` decoded value delta, or `None` on unsupported format or truncated input.
fn decode_eh_raw_value(
    fmt: u8,
    is_relative: bool,
    bytes: &[u8],
    cursor: &mut usize,
) -> Option<i128> {
    match fmt {
        0x00 if is_relative => {
            read_fixed_bytes::<8>(bytes, cursor).map(|b| i128::from(i64::from_le_bytes(b)))
        }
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
    let rel_mode = enc & 0x70;
    let delta = decode_eh_raw_value(enc & 0x0f, rel_mode != 0, bytes, cursor)?;
    let base: i128 = match rel_mode {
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
    /// Per-register recovery rules (`0..72`).
    rules: [CfaRegRule; DWARF_REG_FILE_LEN],
    /// Whether `DW_CFA_AARCH64_negate_ra_state` signed `x30` with `PAC-RET`.
    ra_signed: bool,
}

impl Default for CfaRow {
    fn default() -> Self {
        Self {
            cfa_reg: 0,
            cfa_offset: 0,
            rules: [CfaRegRule::SameValue; DWARF_REG_FILE_LEN],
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
/// * `saved_csrs` - Cumulative stack/context spill addresses of callee-saved DWARF registers (`0..72`).
/// * `stack_bounds` - Enclosing `(low_sp, stack_top)` bounds stamped onto the returned [`UnwoundFrame`].
/// * `read_stack_u64` - Safe stack memory reader returning `Some(u64)` for valid 8-byte stack addresses.
///
/// # Returns
/// `Some(UnwoundFrame)` for the caller activation, or `None` when unwinding reaches a terminal frame.
fn materialize_caller_frame(
    row: &CfaRow,
    ra_reg: usize,
    state: &mut DwarfUnwindRegs,
    saved_csrs: &mut [Option<usize>],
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
    for (idx, (dst, &rule)) in next_regs.iter_mut().zip(row.rules.iter()).enumerate() {
        *dst = match rule {
            CfaRegRule::SameValue => *dst,
            CfaRegRule::Undefined => 0,
            CfaRegRule::Offset(off) => {
                let off_isize = isize::try_from(off).unwrap_or(0);
                let slot_addr = cfa_usize.checked_add_signed(off_isize)?;
                let word = read_stack_u64(slot_addr)?;
                let reg_u16 = u16::try_from(idx).unwrap_or(u16::MAX);
                if state.arch.is_unwind_tracked_csr(reg_u16) {
                    let _ = saved_csrs
                        .get_mut(idx)
                        .map(|csr_slot| *csr_slot = Some(slot_addr));
                }
                word
            }
            CfaRegRule::ValOffset(off) => cfa_u64.checked_add_signed(off)?,
            CfaRegRule::Register(src) => state.regs.get(src).copied().unwrap_or(0),
        };
    }

    let sp_idx = usize::from(state.arch.sp_dwarf_reg());
    let _ = next_regs.get_mut(sp_idx).map(|sp_slot| *sp_slot = cfa_u64);
    let raw_ra = next_regs.get(ra_reg).copied().unwrap_or(0);
    let next_pc = if row.ra_signed && state.arch == StackMapArch::Aarch64 {
        strip_aarch64_pac(raw_ra)
    } else {
        raw_ra
    };
    if next_pc == 0 {
        return None;
    }

    let fp_idx = usize::from(state.arch.fp_dwarf_reg());
    let frame_fp = u64_to_usize(next_regs.get(fp_idx).copied().unwrap_or(0));
    let csr_vec = collect_saved_csr_vec(saved_csrs);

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

/// Materializes all `Some(slot_addr)` entries from `saved_csrs` into a sorted `Vec<SavedCsrSlot>`.
///
/// # Arguments
/// * `saved_csrs` - Per-DWARF-register slot address slice.
///
/// # Returns
/// Vector of non-empty [`SavedCsrSlot`] descriptors.
fn collect_saved_csr_vec(saved_csrs: &[Option<usize>]) -> Vec<SavedCsrSlot> {
    let mut csr_vec = Vec::new();
    for (idx, slot_opt) in saved_csrs.iter().enumerate() {
        if let Some(slot_addr) = *slot_opt {
            csr_vec.push(SavedCsrSlot {
                dwarf_reg: u16::try_from(idx).unwrap_or(0),
                slot_addr,
            });
        }
    }
    csr_vec
}

/// Evaluates a single `.eh_frame` / `__eh_frame` FDE starting at `fde_vaddr` inside `module` for `lookup_pc`.
///
/// # Arguments
/// * `module` - Enclosing [`EhFrameModule`] whose `load_segments` cover `fde_vaddr` and its CIE.
/// * `fde_vaddr` - Virtual address of the FDE's 4-byte `length` header.
/// * `lookup_pc` - Adjusted PC (`pc` on Frame 0, `pc - 1` on return-address frames).
/// * `state` - Mutable [`DwarfUnwindRegs`] advanced to the caller activation.
/// * `saved_csrs` - Cumulative CSR stack/context slot tracker.
/// * `stack_bounds` - Enclosing `(low_sp, stack_top)` stack interval.
/// * `read_stack_u64` - Stack memory reader callback.
///
/// # Returns
/// `Some(UnwoundFrame)` when `fde_vaddr` validly covers `lookup_pc` and unwinds to a caller, else `None`.
pub fn unwind_one_fde_at_vaddr(
    module: &EhFrameModule<'_>,
    fde_vaddr: usize,
    lookup_pc: u64,
    state: &mut DwarfUnwindRegs,
    saved_csrs: &mut [Option<usize>],
    stack_bounds: (usize, usize),
    read_stack_u64: &dyn Fn(usize) -> Option<u64>,
) -> Option<UnwoundFrame> {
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

/// Virtually unwinds one activation frame across `modules` using `.eh_frame_hdr` + `.eh_frame`.
///
/// # Arguments
/// * `modules` - Loaded ELF modules exposing `.eh_frame_hdr` and `PT_LOAD` slices.
/// * `state` - Mutable [`DwarfUnwindRegs`] stepped from callee to caller.
/// * `saved_csrs` - Cumulative CSR stack/context slot tracker (`0..72` or `0..32`).
/// * `mode` - [`PcLookupMode`] (`ExactExecutingPc` on Frame 0, `ReturnAddressAfterCall` thereafter).
/// * `stack_bounds` - Enclosing `(low_sp, stack_top)` stack interval.
/// * `read_stack_u64` - Stack memory reader callback.
///
/// # Returns
/// `Some(UnwoundFrame)` of the caller activation, or `None` if `state.pc` has no FDE or hits root.
pub fn unwind_one_eh_frame(
    modules: &[EhFrameModule<'_>],
    state: &mut DwarfUnwindRegs,
    saved_csrs: &mut [Option<usize>],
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
    unwind_one_fde_at_vaddr(
        module,
        fde_vaddr,
        lookup_pc,
        state,
        saved_csrs,
        stack_bounds,
        read_stack_u64,
    )
}

/// Policy controlling frame-pointer fallback bridging across mapped code frames lacking unwind tables.
///
/// Covers `panic = "abort"` Rust FFI frames with `UNWIND_ARM64_MODE_NONE` or omitted `.eh_frame` FDEs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UnwindFpBridgePolicy {
    /// Require an explicit `.eh_frame` FDE or Mach-O `__unwind_info` entry for every frame.
    #[default]
    TableOnly,
    /// Fall back to validated architectural frame-pointer record stepping when a mapped PC has no table entry.
    FramePointerFallback,
}

/// Unwinds one activation frame using its architectural frame-pointer record (`[fp, fp + 8]` on
/// `AArch64`/`x86_64`, `[fp - 16, fp - 8]` on `RISC-V`) when `state.pc` lacks an OS unwind table entry.
///
/// # Arguments
/// * `state` - Mutable [`DwarfUnwindRegs`] advanced to the caller activation.
/// * `saved_csrs` - Cumulative CSR stack/context slot tracker updated with the `FP` spill slot.
/// * `stack_bounds` - Enclosing `(low_sp, stack_top)` stack interval.
/// * `read_stack_u64` - Safe stack-word reader callback.
///
/// # Returns
/// `Some(UnwoundFrame)` when `[fp ..]` forms a strictly monotonic in-bounds frame record, else `None`.
pub fn unwind_fp_record_fallback(
    state: &mut DwarfUnwindRegs,
    saved_csrs: &mut [Option<usize>],
    stack_bounds: (usize, usize),
    read_stack_u64: &dyn Fn(usize) -> Option<u64>,
) -> Option<UnwoundFrame> {
    if state.pc == 0 {
        return None;
    }
    let sp_idx = usize::from(state.arch.sp_dwarf_reg());
    let fp_idx = usize::from(state.arch.fp_dwarf_reg());
    let ra_idx = usize::from(state.arch.ra_dwarf_reg());
    let cur_sp = u64_to_usize(state.regs.get(sp_idx).copied().unwrap_or(0));
    let fp = u64_to_usize(state.regs.get(fp_idx).copied().unwrap_or(0));
    let (fp_slot, ra_slot, caller_sp, strip_pac) = match state.arch {
        StackMapArch::Aarch64 => (fp, fp.checked_add(8)?, fp.checked_add(16)?, true),
        StackMapArch::X86_64 | StackMapArch::X86_64Win64 => {
            (fp, fp.checked_add(8)?, fp.checked_add(16)?, false)
        }
        StackMapArch::Riscv64 => (fp.checked_sub(16)?, fp.checked_sub(8)?, fp, false),
        StackMapArch::S390x
        | StackMapArch::Ppc64le
        | StackMapArch::Wasm32
        | StackMapArch::Wasm64 => return None,
    };
    if fp_slot < cur_sp
        || fp_slot < stack_bounds.0
        || caller_sp > stack_bounds.1
        || fp_slot.trailing_zeros() < 3
    {
        return None;
    }
    let prev_fp = read_stack_u64(fp_slot)?;
    let raw_ra = read_stack_u64(ra_slot)?;
    let ret_pc = if strip_pac {
        strip_aarch64_pac(raw_ra)
    } else {
        raw_ra
    };
    if ret_pc == 0 {
        return None;
    }
    let sp_u64 = u64::try_from(caller_sp).unwrap_or(0);
    let _ = saved_csrs.get_mut(fp_idx).map(|slot| *slot = Some(fp_slot));
    let _ = state.regs.get_mut(fp_idx).map(|reg| *reg = prev_fp);
    let _ = state.regs.get_mut(sp_idx).map(|reg| *reg = sp_u64);
    let _ = state.regs.get_mut(ra_idx).map(|reg| *reg = ret_pc);
    state.pc = ret_pc;
    Some(UnwoundFrame {
        return_pc: ret_pc,
        call_sp: caller_sp,
        frame_fp: u64_to_usize(prev_fp),
        stack_bounds,
        saved_csr_slots: collect_saved_csr_vec(saved_csrs),
    })
}

/// Checks whether `pc` lies inside a mapped ELF segment in `modules` that lacks an `.eh_frame_hdr` FDE.
///
/// # Arguments
/// * `modules` - Loaded [`EhFrameModule`] slice.
/// * `pc` - Current `state.pc`.
/// * `mode` - Active [`PcLookupMode`].
///
/// # Returns
/// `true` iff `lookup_pc` maps into `modules` and has no FDE entry.
fn eh_pc_lacks_table_entry(modules: &[EhFrameModule<'_>], pc: u64, mode: PcLookupMode) -> bool {
    if pc == 0 {
        return false;
    }
    let lookup_pc = match mode {
        PcLookupMode::ExactExecutingPc => pc,
        PcLookupMode::ReturnAddressAfterCall => pc.saturating_sub(1),
    };
    let pc_u = u64_to_usize(lookup_pc);
    let mapped = modules.iter().any(|m| m.slice_at(pc_u).is_some());
    let has_fde = modules
        .iter()
        .any(|m| m.slice_at(pc_u).is_some() && lookup_fde_vaddr_in_hdr(m, lookup_pc).is_some());
    mapped && !has_fde
}

/// Stateful [`FrameUnwindCursor`] stepping outward across ELF `.eh_frame` activations.
pub struct EhFrameUnwindCursor<'a> {
    /// Loaded ELF `.eh_frame_hdr` + `PT_LOAD` modules.
    modules: &'a [EhFrameModule<'a>],
    /// Current register snapshot.
    state: DwarfUnwindRegs,
    /// Cumulative CSR spill slot addresses from inner frames (seeded from `*mut MachineContext` when paused).
    saved_csrs: [Option<usize>; DWARF_REG_FILE_LEN],
    /// Next lookup mode (`ExactExecutingPc` on first step, `ReturnAddressAfterCall` thereafter).
    mode: PcLookupMode,
    /// Enclosing `(low_sp, stack_top)` stack segment bounds.
    stack_bounds: (usize, usize),
    /// Safe stack-word reader callback.
    read_stack_u64: &'a dyn Fn(usize) -> Option<u64>,
    /// Policy governing frame-pointer fallback when a mapped PC lacks an `.eh_frame` FDE.
    fp_bridge_policy: UnwindFpBridgePolicy,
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
            saved_csrs: [None; DWARF_REG_FILE_LEN],
            mode: PcLookupMode::ExactExecutingPc,
            stack_bounds,
            read_stack_u64,
            fp_bridge_policy: UnwindFpBridgePolicy::TableOnly,
            finished: false,
        }
    }

    /// Creates a new [`EhFrameUnwindCursor`] pre-seeded with GPR CSR word addresses inside a paused
    /// fiber's live [`MachineContext`] (`mc_mut_addr`) so unspilled callee-saved register roots are
    /// relocated in place during minor GC and evacuating `Gc.compact`.
    ///
    /// # Arguments
    /// * `modules` - Loaded [`EhFrameModule`] slice.
    /// * `seed` - Frame 0 [`DwarfUnwindRegs`] snapshot reconstructed from the paused [`MachineContext`].
    /// * `stack_bounds` - Enclosing `(low_sp, stack_top)` stack bounds.
    /// * `mc_mut_addr` - Optional live mutable `MachineContext` virtual address.
    /// * `read_stack_u64` - Callback reading an 8-byte `u64` at a stack virtual address.
    ///
    /// # Returns
    /// Initialized [`EhFrameUnwindCursor`] with `saved_csrs` seeded from `mc_mut_addr`.
    #[must_use]
    pub fn with_paused_mc_addr(
        modules: &'a [EhFrameModule<'a>],
        seed: DwarfUnwindRegs,
        stack_bounds: (usize, usize),
        mc_mut_addr: Option<usize>,
        read_stack_u64: &'a dyn Fn(usize) -> Option<u64>,
    ) -> Self {
        let seeded_csrs = seed_csr_slots_from_machine_context_addr(seed.arch, mc_mut_addr);
        Self {
            modules,
            state: seed,
            saved_csrs: seeded_csrs,
            mode: PcLookupMode::ExactExecutingPc,
            stack_bounds,
            read_stack_u64,
            fp_bridge_policy: UnwindFpBridgePolicy::TableOnly,
            finished: false,
        }
    }

    /// Enables [`UnwindFpBridgePolicy::FramePointerFallback`] for mapped frames lacking `.eh_frame` FDEs.
    ///
    /// # Returns
    /// Updated [`EhFrameUnwindCursor`] with frame-pointer fallback active.
    #[must_use]
    pub const fn with_fp_record_fallback(mut self) -> Self {
        self.fp_bridge_policy = UnwindFpBridgePolicy::FramePointerFallback;
        self
    }
}

impl FrameUnwindCursor for EhFrameUnwindCursor<'_> {
    fn next_frame(&mut self) -> Option<UnwoundFrame> {
        if self.finished {
            return None;
        }
        let sp_idx = usize::from(self.state.arch.sp_dwarf_reg());
        let prev_sp = u64_to_usize(self.state.regs.get(sp_idx).copied().unwrap_or(0));
        if prev_sp >= self.stack_bounds.1 {
            self.finished = true;
            return None;
        }
        let step_mode = self.mode;
        self.mode = PcLookupMode::ReturnAddressAfterCall;
        let step_pc = self.state.pc;
        let unwound = unwind_one_eh_frame(
            self.modules,
            &mut self.state,
            &mut self.saved_csrs,
            step_mode,
            self.stack_bounds,
            self.read_stack_u64,
        )
        .or_else(|| match self.fp_bridge_policy {
            UnwindFpBridgePolicy::TableOnly => None,
            UnwindFpBridgePolicy::FramePointerFallback => {
                eh_pc_lacks_table_entry(self.modules, step_pc, step_mode).then(|| {
                    unwind_fp_record_fallback(
                        &mut self.state,
                        &mut self.saved_csrs,
                        self.stack_bounds,
                        self.read_stack_u64,
                    )
                })?
            }
        });
        let Some(frame) = unwound else {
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

/// Loaded Apple Darwin 64-bit Mach-O image exposing `__TEXT,__unwind_info` and optional `__TEXT,__eh_frame`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MachoUnwindModule<'a> {
    /// Slid runtime virtual start address of `__TEXT` (`mach_header_64` base).
    pub mh_base_addr: usize,
    /// Slid runtime virtual end address of `__TEXT`.
    pub text_end_addr: usize,
    /// Raw `__TEXT,__unwind_info` section bytes.
    pub unwind_info_bytes: &'a [u8],
    /// Optional `__TEXT,__eh_frame` backing module (`hdr_base_addr` = `__eh_frame` runtime start) for `MODE_DWARF`.
    pub eh_frame_module: Option<EhFrameModule<'a>>,
}

/// Reads a little-endian `u32` at byte `offset` inside `bytes`.
///
/// # Arguments
/// * `bytes` - Source byte slice.
/// * `offset` - Byte offset of the 4-byte field.
///
/// # Returns
/// `Some(u32)` when 4 bytes exist at `offset`, else `None`.
fn read_u32_le_at(bytes: &[u8], offset: usize) -> Option<u32> {
    let chunk = bytes.get(offset..offset.saturating_add(4))?;
    Some(u32::from_le_bytes(*chunk.first_chunk::<4>()?))
}

/// Reads a little-endian `u16` at byte `offset` inside `bytes`.
///
/// # Arguments
/// * `bytes` - Source byte slice.
/// * `offset` - Byte offset of the 2-byte field.
///
/// # Returns
/// `Some(u16)` when 2 bytes exist at `offset`, else `None`.
fn read_u16_le_at(bytes: &[u8], offset: usize) -> Option<u16> {
    let chunk = bytes.get(offset..offset.saturating_add(2))?;
    Some(u16::from_le_bytes(*chunk.first_chunk::<2>()?))
}

/// Binary-searches a Mach-O `__TEXT,__unwind_info` section for the 32-bit `compact_unwind_encoding_t` covering `lookup_pc`.
///
/// Supports both `UNWIND_SECOND_LEVEL_REGULAR` (`2`) and `UNWIND_SECOND_LEVEL_COMPRESSED` (`3`) second-level pages,
/// including common and page-local encoding tables.
///
/// # Arguments
/// * `module` - [`MachoUnwindModule`] describing the Mach-O image.
/// * `lookup_pc` - Slid runtime virtual instruction address.
///
/// # Returns
/// `Some(encoding)` when `lookup_pc` falls inside `module` and matches a non-zero compact unwind entry, else `None`.
#[must_use]
pub fn lookup_macho_compact_encoding(
    module: &MachoUnwindModule<'_>,
    lookup_pc: u64,
) -> Option<u32> {
    let pc_usize = u64_to_usize(lookup_pc);
    if pc_usize < module.mh_base_addr || pc_usize >= module.text_end_addr {
        return None;
    }
    let target_off = u32::try_from(pc_usize.saturating_sub(module.mh_base_addr)).ok()?;
    let sec = module.unwind_info_bytes;
    if read_u32_le_at(sec, 0)? != 1 {
        return None;
    }
    let common_off = u32_to_usize(read_u32_le_at(sec, 4)?);
    let common_cnt = u32_to_usize(read_u32_le_at(sec, 8)?);
    let idx_off = u32_to_usize(read_u32_le_at(sec, 20)?);
    let idx_cnt = u32_to_usize(read_u32_le_at(sec, 24)?);
    if idx_cnt < 2 {
        return None;
    }
    let idx_bytes = sec.get(idx_off..idx_off.saturating_add(idx_cnt.saturating_mul(12)))?;
    let idx_entries = idx_bytes.as_chunks::<12>().0;
    let split = idx_entries.partition_point(|ent| {
        let &[f0, f1, f2, f3, ..] = ent;
        u32::from_le_bytes([f0, f1, f2, f3]) <= target_off
    });
    if split == 0 || split >= idx_entries.len() {
        return None;
    }
    let &[f0, f1, f2, f3, p0, p1, p2, p3, ..] = idx_entries.get(split.saturating_sub(1))?;
    let first_fn_off = u32::from_le_bytes([f0, f1, f2, f3]);
    let page_off = u32_to_usize(u32::from_le_bytes([p0, p1, p2, p3]));
    if page_off == 0 {
        return None;
    }
    lookup_macho_second_level_page(
        sec,
        (common_off, common_cnt),
        page_off,
        first_fn_off,
        target_off,
    )
}

/// Binary-searches a second-level `__unwind_info` page (`REGULAR = 2` or `COMPRESSED = 3`) for `target_off`.
///
/// # Arguments
/// * `sec` - Full `__unwind_info` byte slice.
/// * `common` - `(common_encodings_offset, common_encodings_count)`.
/// * `page_off` - Byte offset of the second-level page inside `sec`.
/// * `first_fn_off` - Base `functionOffset` from the matched first-level index entry.
/// * `target_off` - Target function offset relative to `mh_base_addr`.
///
/// # Returns
/// `Some(encoding)` when matched and non-zero, else `None`.
fn lookup_macho_second_level_page(
    sec: &[u8],
    common: (usize, usize),
    page_off: usize,
    first_fn_off: u32,
    target_off: u32,
) -> Option<u32> {
    let kind = read_u32_le_at(sec, page_off)?;
    if kind == 2 {
        let entry_off = usize::from(read_u16_le_at(sec, page_off.saturating_add(4))?);
        let entry_cnt = usize::from(read_u16_le_at(sec, page_off.saturating_add(6))?);
        let start = page_off.saturating_add(entry_off);
        let entries = sec
            .get(start..start.saturating_add(entry_cnt.saturating_mul(8)))?
            .as_chunks::<8>()
            .0;
        let split = entries.partition_point(|e| {
            let &[f0, f1, f2, f3, ..] = e;
            u32::from_le_bytes([f0, f1, f2, f3]) <= target_off
        });
        let &[.., e0, e1, e2, e3] = entries.iter().take(split).next_back()?;
        let enc = u32::from_le_bytes([e0, e1, e2, e3]);
        return (enc != 0).then_some(enc);
    }
    if kind != 3 {
        return None;
    }
    let entry_off = usize::from(read_u16_le_at(sec, page_off.saturating_add(4))?);
    let entry_cnt = usize::from(read_u16_le_at(sec, page_off.saturating_add(6))?);
    let encs_off = usize::from(read_u16_le_at(sec, page_off.saturating_add(8))?);
    let encs_cnt = usize::from(read_u16_le_at(sec, page_off.saturating_add(10))?);
    let start = page_off.saturating_add(entry_off);
    let entries = sec
        .get(start..start.saturating_add(entry_cnt.saturating_mul(4)))?
        .as_chunks::<4>()
        .0;
    let split = entries.partition_point(|raw| {
        let word = u32::from_le_bytes(*raw);
        first_fn_off.saturating_add(word & 0x00FF_FFFF) <= target_off
    });
    let &raw = entries.iter().take(split).next_back()?;
    let word = u32::from_le_bytes(raw);
    let enc_idx = u32_to_usize(word >> 24);
    let (common_off, common_cnt) = common;
    let enc = if enc_idx < common_cnt {
        read_u32_le_at(sec, common_off.saturating_add(enc_idx.saturating_mul(4)))?
    } else {
        let local_idx = enc_idx.saturating_sub(common_cnt);
        if local_idx >= encs_cnt {
            return None;
        }
        let local_base = page_off.saturating_add(encs_off);
        read_u32_le_at(sec, local_base.saturating_add(local_idx.saturating_mul(4)))?
    };
    (enc != 0).then_some(enc)
}

/// Applies Apple `ARM64` compact-unwind CSR pair bits (`x19..x28`, `d8..d15`) downward from `first_slot_below`.
///
/// # Arguments
/// * `encoding` - 32-bit Apple `ARM64` compact unwind encoding.
/// * `first_slot_below` - Address of the highest saved register slot (`fp - 8` or `caller_sp - 8`).
/// * `next_regs` - Mutable DWARF register array updated in place.
/// * `saved_csrs` - Mutable CSR slot tracker updated in place.
/// * `read_stack_u64` - Safe stack word reader.
///
/// # Returns
/// `Some(())` on valid stack reads, or `None` if any spilled slot is unreadable.
fn apply_arm64_compact_csr_pairs(
    encoding: u32,
    first_slot_below: usize,
    next_regs: &mut [u64; DWARF_REG_FILE_LEN],
    saved_csrs: &mut [Option<usize>],
    read_stack_u64: &dyn Fn(usize) -> Option<u64>,
) -> Option<()> {
    let mut cursor = first_slot_below;
    for (mask, r_first, r_second) in [
        (0x0000_0001_u32, 19_usize, 20_usize),
        (0x0000_0002, 21, 22),
        (0x0000_0004, 23, 24),
        (0x0000_0008, 25, 26),
        (0x0000_0010, 27, 28),
    ] {
        if (encoding & mask) != 0 {
            for reg in [r_first, r_second] {
                let val = read_stack_u64(cursor)?;
                let _ = next_regs.get_mut(reg).map(|dst| *dst = val);
                let _ = saved_csrs.get_mut(reg).map(|slot| *slot = Some(cursor));
                cursor = cursor.checked_sub(8)?;
            }
        }
    }
    for fp_mask in [0x0100_u32, 0x0200, 0x0400, 0x0800] {
        if (encoding & fp_mask) != 0 {
            let _ = read_stack_u64(cursor)?;
            let second_fp = cursor.checked_sub(8)?;
            let _ = read_stack_u64(second_fp)?;
            cursor = second_fp.saturating_sub(8);
        }
    }
    Some(())
}

/// Unwinds one Apple `ARM64` frame from `encoding` (`MODE_FRAME`, `MODE_FRAMELESS`, or `MODE_DWARF`).
///
/// # Arguments
/// * `module` - Enclosing [`MachoUnwindModule`].
/// * `encoding` - Matched 32-bit compact unwind encoding.
/// * `lookup_pc` - Lookup PC (`pc` or `pc - 1`).
/// * `state` - Mutable [`DwarfUnwindRegs`] advanced to the caller activation.
/// * `saved_csrs` - Cumulative CSR stack/context slot tracker.
/// * `stack_bounds` - Enclosing `(low_sp, stack_top)` stack interval.
/// * `read_stack_u64` - Stack memory reader callback.
///
/// # Returns
/// `Some(UnwoundFrame)` on valid unwind, else `None`.
fn unwind_arm64_macho_encoding(
    module: &MachoUnwindModule<'_>,
    encoding: u32,
    lookup_pc: u64,
    state: &mut DwarfUnwindRegs,
    saved_csrs: &mut [Option<usize>],
    stack_bounds: (usize, usize),
    read_stack_u64: &dyn Fn(usize) -> Option<u64>,
) -> Option<UnwoundFrame> {
    let mode_bits = encoding & 0x0F00_0000;
    if mode_bits == 0x0300_0000 {
        let eh_mod = module.eh_frame_module.as_ref()?;
        let fde_off = u32_to_usize(encoding & 0x00FF_FFFF);
        let fde_vaddr = eh_mod.hdr_base_addr.checked_add(fde_off)?;
        return unwind_one_fde_at_vaddr(
            eh_mod,
            fde_vaddr,
            lookup_pc,
            state,
            saved_csrs,
            stack_bounds,
            read_stack_u64,
        );
    }
    let mut next_regs = state.regs;
    let (caller_sp, next_fp, next_pc) = if mode_bits == 0x0400_0000 {
        let fp = u64_to_usize(state.regs.get(29).copied().unwrap_or(0));
        if fp == 0 {
            return None;
        }
        if (encoding & 0x0000_0F1F) != 0 {
            apply_arm64_compact_csr_pairs(
                encoding,
                fp.checked_sub(8)?,
                &mut next_regs,
                saved_csrs,
                read_stack_u64,
            )?;
        }
        let prev_fp = read_stack_u64(fp)?;
        let raw_lr = read_stack_u64(fp.checked_add(8)?)?;
        let _ = saved_csrs.get_mut(29).map(|fp_slot| *fp_slot = Some(fp));
        let _ = next_regs.get_mut(29).map(|r29| *r29 = prev_fp);
        (
            fp.checked_add(16)?,
            u64_to_usize(prev_fp),
            strip_aarch64_pac(raw_lr),
        )
    } else if mode_bits == 0x0200_0000 {
        let cur_sp = u64_to_usize(state.regs.get(31).copied().unwrap_or(0));
        let stack_size = u32_to_usize((encoding >> 12) & 0x0FFF).saturating_mul(16);
        let c_sp = cur_sp.checked_add(stack_size)?;
        if (encoding & 0x0000_0F1F) != 0 {
            apply_arm64_compact_csr_pairs(
                encoding,
                c_sp.checked_sub(8)?,
                &mut next_regs,
                saved_csrs,
                read_stack_u64,
            )?;
        }
        let fp_now = u64_to_usize(next_regs.get(29).copied().unwrap_or(0));
        let lr_now = strip_aarch64_pac(next_regs.get(30).copied().unwrap_or(0));
        (c_sp, fp_now, lr_now)
    } else {
        return None;
    };
    if next_pc == 0 || caller_sp == 0 {
        return None;
    }
    let sp_u64 = u64::try_from(caller_sp).unwrap_or(0);
    let _ = next_regs.get_mut(31).map(|sp_slot| *sp_slot = sp_u64);
    state.regs = next_regs;
    state.pc = next_pc;
    Some(UnwoundFrame {
        return_pc: next_pc,
        call_sp: caller_sp,
        frame_fp: next_fp,
        stack_bounds,
        saved_csr_slots: collect_saved_csr_vec(saved_csrs),
    })
}

/// Maps an Apple `x86_64` 3-bit compact-unwind register code (`1..=6`) to its DWARF register number.
///
/// # Arguments
/// * `code` - 3-bit Apple `UNWIND_X86_64_REG_*` code.
///
/// # Returns
/// `Some(dwarf_reg)` (`rbx=3, r12=12, r13=13, r14=14, r15=15, rbp=6`), or `None` for `0`/invalid.
const fn map_macho_x86_64_reg(code: u32) -> Option<usize> {
    match code {
        1 => Some(3),
        2 => Some(12),
        3 => Some(13),
        4 => Some(14),
        5 => Some(15),
        6 => Some(6),
        _ => None,
    }
}

/// Decodes a Lehmer-encoded `UNWIND_X86_64_MODE_STACK_IMMD` register permutation (`0..=6` CSRs).
///
/// # Arguments
/// * `reg_count` - Number of saved CSRs (`0..=6`).
/// * `permutation` - 10-bit Lehmer code (`encoding & 0x3FF`).
///
/// # Returns
/// `Some(Vec<dwarf_reg>)` in bottom-to-top stack spill order, or `None` on invalid count.
fn decode_x86_64_frameless_permutation(
    reg_count: usize,
    mut permutation: u32,
) -> Option<Vec<usize>> {
    const FACTORIALS_5: [u32; 5] = [120, 24, 6, 2, 1];
    const FACTORIALS_4: [u32; 4] = [24, 6, 2, 1];
    const FACTORIALS_3: [u32; 3] = [6, 2, 1];
    const FACTORIALS_2: [u32; 2] = [2, 1];
    const FACTORIALS_1: [u32; 1] = [1];
    let divisors: &[u32] = match reg_count {
        0 | 1 => &[],
        2 => &FACTORIALS_1,
        3 => &FACTORIALS_2,
        4 => &FACTORIALS_3,
        5 => &FACTORIALS_4,
        6 => &FACTORIALS_5,
        _ => return None,
    };
    let mut digits = [0_usize; 6];
    for (d, &div) in digits.iter_mut().zip(divisors.iter()) {
        *d = u32_to_usize(permutation.checked_div(div).unwrap_or(0));
        permutation = permutation.checked_rem(div).unwrap_or(0);
    }
    if let Some(last_d) = digits.iter_mut().take(reg_count).next_back() {
        *last_d = u32_to_usize(permutation);
    }
    let mut used = [false; 6];
    let mut out = Vec::with_capacity(reg_count);
    for &lehmer in digits.iter().take(reg_count) {
        let mut seen_free = 0_usize;
        let mut chosen = None;
        for (code, is_used) in (1_u32..=6).zip(used.iter_mut()) {
            if !*is_used {
                if seen_free == lehmer {
                    *is_used = true;
                    chosen = map_macho_x86_64_reg(code);
                    break;
                }
                seen_free = seen_free.saturating_add(1);
            }
        }
        out.push(chosen?);
    }
    Some(out)
}

/// Unwinds one Apple `x86_64` frame from `encoding` (`MODE_RBP_FRAME`, `MODE_STACK_IMMD`, or `MODE_DWARF`).
///
/// # Arguments
/// * `module` - Enclosing [`MachoUnwindModule`].
/// * `encoding` - Matched 32-bit compact unwind encoding.
/// * `lookup_pc` - Lookup PC (`pc` or `pc - 1`).
/// * `state` - Mutable [`DwarfUnwindRegs`] advanced to the caller activation.
/// * `saved_csrs` - Cumulative CSR stack/context slot tracker.
/// * `stack_bounds` - Enclosing `(low_sp, stack_top)` stack interval.
/// * `read_stack_u64` - Stack memory reader callback.
///
/// # Returns
/// `Some(UnwoundFrame)` on valid unwind, else `None`.
fn unwind_x86_64_macho_encoding(
    module: &MachoUnwindModule<'_>,
    encoding: u32,
    lookup_pc: u64,
    state: &mut DwarfUnwindRegs,
    saved_csrs: &mut [Option<usize>],
    stack_bounds: (usize, usize),
    read_stack_u64: &dyn Fn(usize) -> Option<u64>,
) -> Option<UnwoundFrame> {
    let mode_bits = encoding & 0x0F00_0000;
    if mode_bits == 0x0400_0000 {
        let eh_mod = module.eh_frame_module.as_ref()?;
        let fde_off = u32_to_usize(encoding & 0x00FF_FFFF);
        let fde_vaddr = eh_mod.hdr_base_addr.checked_add(fde_off)?;
        return unwind_one_fde_at_vaddr(
            eh_mod,
            fde_vaddr,
            lookup_pc,
            state,
            saved_csrs,
            stack_bounds,
            read_stack_u64,
        );
    }
    let mut next_regs = state.regs;
    let (caller_rsp, next_rbp, ret_rip) = if mode_bits == 0x0100_0000 {
        let rbp = u64_to_usize(state.regs.get(6).copied().unwrap_or(0));
        if rbp == 0 {
            return None;
        }
        let reg_off = u32_to_usize((encoding >> 16) & 0xFF).saturating_mul(8);
        let mut regs_bits = encoding & 0x7FFF;
        let mut slot = rbp.checked_sub(reg_off)?;
        for _ in 0..5_usize {
            let code = regs_bits & 0x7;
            if let Some(dreg) = map_macho_x86_64_reg(code) {
                let val = read_stack_u64(slot)?;
                let _ = next_regs.get_mut(dreg).map(|dst| *dst = val);
                let _ = saved_csrs.get_mut(dreg).map(|cslot| *cslot = Some(slot));
            }
            regs_bits >>= 3;
            slot = slot.saturating_add(8);
        }
        let prev_rbp = read_stack_u64(rbp)?;
        let saved_rip = read_stack_u64(rbp.checked_add(8)?)?;
        let _ = saved_csrs.get_mut(6).map(|cslot| *cslot = Some(rbp));
        let _ = next_regs.get_mut(6).map(|r6| *r6 = prev_rbp);
        (rbp.checked_add(16)?, u64_to_usize(prev_rbp), saved_rip)
    } else if mode_bits == 0x0200_0000 {
        let cur_rsp = u64_to_usize(state.regs.get(7).copied().unwrap_or(0));
        let stack_size = u32_to_usize((encoding >> 16) & 0xFF).saturating_mul(8);
        let c_rsp = cur_rsp.checked_add(stack_size)?;
        let reg_count = u32_to_usize((encoding >> 10) & 0x7);
        let perm_regs = decode_x86_64_frameless_permutation(reg_count, encoding & 0x03FF)?;
        let mut slot = c_rsp.checked_sub(reg_count.saturating_add(1).saturating_mul(8))?;
        for dreg in perm_regs {
            let val = read_stack_u64(slot)?;
            let _ = next_regs.get_mut(dreg).map(|dst| *dst = val);
            let _ = saved_csrs.get_mut(dreg).map(|cslot| *cslot = Some(slot));
            slot = slot.saturating_add(8);
        }
        let saved_rip = read_stack_u64(c_rsp.checked_sub(8)?)?;
        let rbp_now = u64_to_usize(next_regs.get(6).copied().unwrap_or(0));
        (c_rsp, rbp_now, saved_rip)
    } else {
        return None;
    };
    if ret_rip == 0 {
        return None;
    }
    let rsp_u64 = u64::try_from(caller_rsp).unwrap_or(0);
    let _ = next_regs.get_mut(7).map(|r7| *r7 = rsp_u64);
    let _ = next_regs.get_mut(16).map(|r16| *r16 = ret_rip);
    state.regs = next_regs;
    state.pc = ret_rip;
    Some(UnwoundFrame {
        return_pc: ret_rip,
        call_sp: caller_rsp,
        frame_fp: next_rbp,
        stack_bounds,
        saved_csr_slots: collect_saved_csr_vec(saved_csrs),
    })
}

/// Virtually unwinds one activation frame across Mach-O `__TEXT,__unwind_info` (+ `__eh_frame`) modules.
///
/// # Arguments
/// * `modules` - Loaded [`MachoUnwindModule`] slice.
/// * `state` - Mutable [`DwarfUnwindRegs`] (`Aarch64` or `X86_64`) stepped from callee to caller.
/// * `saved_csrs` - Cumulative CSR stack/context slot tracker.
/// * `mode` - [`PcLookupMode`] (`ExactExecutingPc` on Frame 0, `ReturnAddressAfterCall` thereafter).
/// * `stack_bounds` - Enclosing `(low_sp, stack_top)` stack interval.
/// * `read_stack_u64` - Stack memory reader callback.
///
/// # Returns
/// `Some(UnwoundFrame)` of the caller activation, or `None` if `state.pc` is unmapped or terminal.
pub fn unwind_one_macho_frame(
    modules: &[MachoUnwindModule<'_>],
    state: &mut DwarfUnwindRegs,
    saved_csrs: &mut [Option<usize>],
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
    let (module, encoding) = modules
        .iter()
        .find_map(|m| lookup_macho_compact_encoding(m, lookup_pc).map(|enc| (m, enc)))?;
    match state.arch {
        StackMapArch::Aarch64 => unwind_arm64_macho_encoding(
            module,
            encoding,
            lookup_pc,
            state,
            saved_csrs,
            stack_bounds,
            read_stack_u64,
        ),
        StackMapArch::X86_64 => unwind_x86_64_macho_encoding(
            module,
            encoding,
            lookup_pc,
            state,
            saved_csrs,
            stack_bounds,
            read_stack_u64,
        ),
        StackMapArch::X86_64Win64
        | StackMapArch::Riscv64
        | StackMapArch::S390x
        | StackMapArch::Ppc64le
        | StackMapArch::Wasm32
        | StackMapArch::Wasm64 => None,
    }
}

/// Checks whether `pc` lies inside a mapped Mach-O `__TEXT` segment in `modules` with `encoding == 0`.
///
/// # Arguments
/// * `modules` - Loaded [`MachoUnwindModule`] slice.
/// * `pc` - Current `state.pc`.
/// * `mode` - Active [`PcLookupMode`].
///
/// # Returns
/// `true` iff `lookup_pc` maps into `modules` and has no non-zero compact-unwind entry.
fn macho_pc_lacks_table_entry(
    modules: &[MachoUnwindModule<'_>],
    pc: u64,
    mode: PcLookupMode,
) -> bool {
    if pc == 0 {
        return false;
    }
    let lookup_pc = match mode {
        PcLookupMode::ExactExecutingPc => pc,
        PcLookupMode::ReturnAddressAfterCall => pc.saturating_sub(1),
    };
    let pc_u = u64_to_usize(lookup_pc);
    let mapped = modules
        .iter()
        .any(|m| pc_u >= m.mh_base_addr && pc_u < m.text_end_addr);
    let has_entry = modules
        .iter()
        .any(|m| lookup_macho_compact_encoding(m, lookup_pc).is_some());
    mapped && !has_entry
}

/// Stateful [`FrameUnwindCursor`] stepping outward across Apple Darwin Mach-O `__unwind_info` activations.
pub struct MachoCompactUnwindCursor<'a> {
    /// Loaded Mach-O images exposing `__unwind_info` and optional `__eh_frame`.
    modules: &'a [MachoUnwindModule<'a>],
    /// Current register snapshot.
    state: DwarfUnwindRegs,
    /// Cumulative CSR spill slot addresses (seeded from `*mut MachineContext` for paused fibers).
    saved_csrs: [Option<usize>; DWARF_REG_FILE_LEN],
    /// Next lookup mode (`ExactExecutingPc` on first step, `ReturnAddressAfterCall` thereafter).
    mode: PcLookupMode,
    /// Enclosing `(low_sp, stack_top)` stack segment bounds.
    stack_bounds: (usize, usize),
    /// Safe stack-word reader callback.
    read_stack_u64: &'a dyn Fn(usize) -> Option<u64>,
    /// Policy governing frame-pointer fallback when a mapped PC has `encoding == 0`.
    fp_bridge_policy: UnwindFpBridgePolicy,
    /// Terminal flag latched once unwinding exits `stack_bounds` or hits root.
    finished: bool,
}

impl<'a> MachoCompactUnwindCursor<'a> {
    /// Creates a [`MachoCompactUnwindCursor`] optionally seeded from a paused fiber's live `mc_mut_addr`.
    ///
    /// # Arguments
    /// * `modules` - Loaded [`MachoUnwindModule`] slice.
    /// * `seed` - Frame 0 [`DwarfUnwindRegs`] snapshot.
    /// * `stack_bounds` - Enclosing `(low_sp, stack_top)` stack bounds.
    /// * `mc_mut_addr` - Optional live mutable `MachineContext` virtual address for CSR slot seeding.
    /// * `read_stack_u64` - Callback reading an 8-byte `u64` at a stack virtual address.
    ///
    /// # Returns
    /// Initialized [`MachoCompactUnwindCursor`].
    #[must_use]
    pub fn with_paused_mc_addr(
        modules: &'a [MachoUnwindModule<'a>],
        seed: DwarfUnwindRegs,
        stack_bounds: (usize, usize),
        mc_mut_addr: Option<usize>,
        read_stack_u64: &'a dyn Fn(usize) -> Option<u64>,
    ) -> Self {
        let seeded_csrs = seed_csr_slots_from_machine_context_addr(seed.arch, mc_mut_addr);
        Self {
            modules,
            state: seed,
            saved_csrs: seeded_csrs,
            mode: PcLookupMode::ExactExecutingPc,
            stack_bounds,
            read_stack_u64,
            fp_bridge_policy: UnwindFpBridgePolicy::TableOnly,
            finished: false,
        }
    }

    /// Enables [`UnwindFpBridgePolicy::FramePointerFallback`] for mapped frames with `encoding == 0`.
    ///
    /// # Returns
    /// Updated [`MachoCompactUnwindCursor`] with frame-pointer fallback active.
    #[must_use]
    pub const fn with_fp_record_fallback(mut self) -> Self {
        self.fp_bridge_policy = UnwindFpBridgePolicy::FramePointerFallback;
        self
    }
}

impl FrameUnwindCursor for MachoCompactUnwindCursor<'_> {
    fn next_frame(&mut self) -> Option<UnwoundFrame> {
        if self.finished {
            return None;
        }
        let sp_idx = usize::from(self.state.arch.sp_dwarf_reg());
        let prev_sp = u64_to_usize(self.state.regs.get(sp_idx).copied().unwrap_or(0));
        let prev_pc = self.state.pc;
        if prev_sp >= self.stack_bounds.1 {
            self.finished = true;
            return None;
        }
        let step_mode = self.mode;
        self.mode = PcLookupMode::ReturnAddressAfterCall;
        let unwound = unwind_one_macho_frame(
            self.modules,
            &mut self.state,
            &mut self.saved_csrs,
            step_mode,
            self.stack_bounds,
            self.read_stack_u64,
        )
        .or_else(|| match self.fp_bridge_policy {
            UnwindFpBridgePolicy::TableOnly => None,
            UnwindFpBridgePolicy::FramePointerFallback => {
                macho_pc_lacks_table_entry(self.modules, prev_pc, step_mode).then(|| {
                    unwind_fp_record_fallback(
                        &mut self.state,
                        &mut self.saved_csrs,
                        self.stack_bounds,
                        self.read_stack_u64,
                    )
                })?
            }
        });
        let Some(frame) = unwound else {
            self.finished = true;
            return None;
        };
        let leaf_frame0 = step_mode == PcLookupMode::ExactExecutingPc
            && frame.call_sp == prev_sp
            && frame.return_pc != prev_pc;
        if (!leaf_frame0 && frame.call_sp <= prev_sp) || frame.call_sp > self.stack_bounds.1 {
            self.finished = true;
            return None;
        }
        Some(frame)
    }
}
