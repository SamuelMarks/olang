// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room LLVM 23 `StackMap` v3 binary section parser and native relocating stack walker.
//!
//! Decodes `.llvm_stackmaps` / `__llvm_stackmaps` sections emitted by LLVM's
//! `RewriteStatepointsForGC` (`gc "statepoint-example"`) pass into
//! [`CallSiteRecord`]s and
//! [`FrametableDescriptor`](crate::gc_minor::FrametableDescriptor) entries, resolving `SP`- and
//! `FP`-relative stack root slots, derived interior pointer pairs, and callee-saved live-out
//! registers across `aarch64`, `x86_64`, `riscv64`, `s390x`, and `powerpc64le` frames without
//! mutator `volatile` shadow-stack spills.

/// PE32+, Mach-O 64, and ELF ASLR slide and unwind/stackmap section locators.
mod image_locators;
/// Clean-room `.llvm_stackmaps` v3 binary section parser and statepoint relocation decoder.
mod llvm_stackmaps_v3;
pub use image_locators::{
    LoadedImageSlide, Macho64UnwindSections, accumulate_elf_image_slide_step,
    compute_pe_image_slide_and_bounds, detect_needed_stackmap_slide, find_pe_stackmap_section,
    parse_macho64_text_bounds, parse_macho64_unwind_sections, pe_mapped_size_of_image,
    query_host_image_slide_for_addr, query_macho_image_slide_with, resolve_pe_loaded_image_slide,
    resolve_pe_loaded_image_slide_from_path, resolve_slide_for_section_in_images,
};
pub use llvm_stackmaps_v3::{
    CallSiteRecord, ParsedStackMapSection, StackMapSectionParser, StreamedCallSite, apply_vm_slide,
    peek_first_stackmap_function_addr,
};

/// Expected format version byte at offset `0` of an LLVM `StackMap` v3 section.
pub const LLVM_STACKMAP_VERSION_V3: u8 = 3;

/// Default `PatchPointID` (`0xABCD_EF00`) emitted by LLVM `RewriteStatepointsForGC`.
pub const STATEPOINT_PATCHPOINT_ID: u64 = 2_882_400_000;

/// Byte size of the fixed LLVM `StackMap` v3 file header (`version` + reserved + 3 `u32` counts).
const STACKMAP_HEADER_BYTES: usize = 16;

/// Byte size of each `StkSizeRecord` (`FunctionAddress`, `StackSize`, `RecordCount`).
const FUNCTION_ENTRY_BYTES: usize = 24;

/// Byte size of each `Constants` pool entry (`LargeConstant: u64`).
const CONSTANT_ENTRY_BYTES: usize = 8;

/// Byte size of the fixed prefix of each `StkMapRecord` (`PatchPointID`, `InstructionOffset`, `Flags`, `NumLocations`).
const RECORD_PREFIX_BYTES: usize = 16;

/// Byte size of each `Location` descriptor inside a `StkMapRecord`.
const LOCATION_ENTRY_BYTES: usize = 12;

/// Byte size of each `LiveOut` register descriptor inside a `StkMapRecord`.
const LIVE_OUT_ENTRY_BYTES: usize = 4;

/// Root-discovery discipline when LLVM `StackMap` v3 sections are absent (e.g., WebAssembly `ShadowStackExact`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShadowStackRootMode {
    /// Native conservative stack/heap word-pinning fallback when no `.llvm_stackmaps` section is registered.
    ConservativeFallback,
    /// Compiler-guaranteed exact `CamlRootsBlock` shadow-stack rooting (`ShadowStackExact` on WebAssembly).
    ExactShadowStackActive,
}

impl ShadowStackRootMode {
    /// Returns the default [`ShadowStackRootMode`] for the active compilation target.
    ///
    /// # Returns
    /// [`Self::ExactShadowStackActive`] on WebAssembly targets, or [`Self::ConservativeFallback`] on native targets.
    #[must_use]
    pub const fn target_default() -> Self {
        #[cfg(target_family = "wasm")]
        {
            Self::ExactShadowStackActive
        }
        #[cfg(not(target_family = "wasm"))]
        {
            Self::ConservativeFallback
        }
    }

    /// Returns `true` when exact shadow-stack GC mode is active (`Self::ExactShadowStackActive`).
    ///
    /// # Returns
    /// `true` if exact shadow-stack rooting is enabled.
    #[must_use]
    pub const fn is_exact(self) -> bool {
        matches!(self, Self::ExactShadowStackActive)
    }
}

impl Default for ShadowStackRootMode {
    fn default() -> Self {
        Self::target_default()
    }
}

/// Host-testable architectural register and ABI summary for a [`StackMapArch`] target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ArchRegisterDescriptor {
    /// Target [`StackMapArch`].
    pub arch: StackMapArch,
    /// Canonical target architecture identifier (`"aarch64"`, `"x86_64"`, `"riscv64"`, `"s390x"`, `"powerpc64le"`, etc.).
    pub arch_name: &'static str,
    /// DWARF hardware stack-pointer register number.
    pub sp_dwarf_reg: u16,
    /// DWARF hardware frame-pointer register number.
    pub fp_dwarf_reg: u16,
    /// DWARF return-address / link-register column number.
    pub ra_dwarf_reg: u16,
    /// Number of general-purpose callee-saved registers tracked in 16-bit `StackMap` CSR masks.
    pub csr_count: u16,
    /// Native code/data pointer width in bytes (`4` on `Wasm32`, `8` on 64-bit targets).
    pub pointer_byte_width: u8,
}

/// Target CPU architecture and calling ABI governing DWARF `SP`/`FP`/`RA` registers and CSR masks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StackMapArch {
    /// 64-bit ARM (`aarch64` / `arm64`: DWARF `SP = 31`, `FP = 29`, `RA = 30`, CSRs `x19..=x29` = `19..=29`).
    Aarch64,
    /// 64-bit x86 `SysV` (`x86_64`: DWARF `RSP = 7`, `RBP = 6`, `RA = 16`, CSRs `rbx=3, rbp=6, r12..=r15=12..=15`).
    X86_64,
    /// 64-bit x86 Microsoft `Win64` (`x86_64`: DWARF `RSP = 7`, `RBP = 6`, `RA = 16`, CSRs `3, 4, 5, 6, 12..=15`).
    X86_64Win64,
    /// 64-bit RISC-V (`riscv64gc` psABI: DWARF `SP = 2`, `FP = 8`, `RA = 1`, CSRs `s0..s11` = `8, 9, 18..=27`).
    Riscv64,
    /// 64-bit IBM z/Architecture (`s390x` ELF ABI: DWARF `SP = 15`, `FP = 11`, `RA = 14`, CSRs `%r6..=%r15` = `6..=15`).
    S390x,
    /// 64-bit PowerPC `ELFv2` (`powerpc64le`: DWARF `SP = 1`, `FP = 31`, `RA = 65`, CSRs `r14..=r29` = `14..=29`).
    Ppc64le,
    /// 32-bit WebAssembly (`wasm32`: opaque VM evaluation stack; GC roots live in `CamlRootsBlock`).
    Wasm32,
    /// 64-bit WebAssembly (`wasm64` / Memory64: opaque VM evaluation stack; GC roots live in `CamlRootsBlock`).
    Wasm64,
}

impl StackMapArch {
    /// Returns the [`StackMapArch`] of the compiled host runtime binary.
    ///
    /// # Returns
    /// Target [`StackMapArch`] matching the compiled binary architecture.
    #[must_use]
    pub const fn current_host() -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            Self::Wasm32
        }
        #[cfg(target_arch = "wasm64")]
        {
            Self::Wasm64
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self::Aarch64
        }
        #[cfg(target_arch = "riscv64")]
        {
            Self::Riscv64
        }
        #[cfg(target_arch = "s390x")]
        {
            Self::S390x
        }
        #[cfg(target_arch = "powerpc64")]
        {
            Self::Ppc64le
        }
        #[cfg(all(target_arch = "x86_64", windows))]
        {
            Self::X86_64Win64
        }
        #[cfg(all(
            not(any(
                target_arch = "wasm32",
                target_arch = "wasm64",
                target_arch = "aarch64",
                target_arch = "riscv64",
                target_arch = "s390x",
                target_arch = "powerpc64",
                all(target_arch = "x86_64", windows),
            )),
            not(windows)
        ))]
        {
            Self::X86_64
        }
        #[cfg(all(
            not(any(
                target_arch = "wasm32",
                target_arch = "wasm64",
                target_arch = "aarch64",
                target_arch = "riscv64",
                target_arch = "s390x",
                target_arch = "powerpc64",
                target_arch = "x86_64",
            )),
            windows
        ))]
        {
            Self::X86_64Win64
        }
    }

    /// Returns the DWARF hardware stack-pointer register number for this architecture.
    ///
    /// # Returns
    /// Platform DWARF `SP` register number (`31` on `Aarch64`, `7` on `x86_64`/Wasm, `2` on `Riscv64`, `15` on `S390x`, `1` on `Ppc64le`).
    #[must_use]
    pub const fn sp_dwarf_reg(self) -> u16 {
        match self {
            Self::Aarch64 => 31,
            Self::X86_64 | Self::X86_64Win64 | Self::Wasm32 | Self::Wasm64 => 7,
            Self::Riscv64 => 2,
            Self::S390x => 15,
            Self::Ppc64le => 1,
        }
    }

    /// Returns the DWARF hardware frame-pointer register number for this architecture.
    ///
    /// # Returns
    /// Platform DWARF `FP` register number (`29` on `Aarch64`, `6` on `x86_64`/Wasm, `8` on `Riscv64`, `11` on `S390x`, `31` on `Ppc64le`).
    #[must_use]
    pub const fn fp_dwarf_reg(self) -> u16 {
        match self {
            Self::Aarch64 => 29,
            Self::X86_64 | Self::X86_64Win64 | Self::Wasm32 | Self::Wasm64 => 6,
            Self::Riscv64 => 8,
            Self::S390x => 11,
            Self::Ppc64le => 31,
        }
    }

    /// Returns the DWARF return-address / link-register column number for this architecture.
    ///
    /// # Returns
    /// Platform DWARF `RA` column (`30` on `Aarch64`, `16` on `x86_64`/Wasm, `1` on `Riscv64`, `14` on `S390x`, `65` on `Ppc64le`).
    #[must_use]
    pub const fn ra_dwarf_reg(self) -> u16 {
        match self {
            Self::Aarch64 => 30,
            Self::X86_64 | Self::X86_64Win64 | Self::Wasm32 | Self::Wasm64 => 16,
            Self::Riscv64 => 1,
            Self::S390x => 14,
            Self::Ppc64le => 65,
        }
    }

    /// Returns the canonical LLVM/OCaml architecture identifier for `self`.
    ///
    /// # Returns
    /// Static architecture identifier string.
    #[must_use]
    pub const fn triple_arch_name(self) -> &'static str {
        match self {
            Self::Aarch64 => "aarch64",
            Self::X86_64 => "x86_64",
            Self::X86_64Win64 => "x86_64-win64",
            Self::Riscv64 => "riscv64",
            Self::S390x => "s390x",
            Self::Ppc64le => "powerpc64le",
            Self::Wasm32 => "wasm32",
            Self::Wasm64 => "wasm64",
        }
    }

    /// Returns a complete host-testable [`ArchRegisterDescriptor`] summarizing `self`'s DWARF ABI.
    ///
    /// # Returns
    /// Populated [`ArchRegisterDescriptor`].
    #[must_use]
    pub const fn describe_registers(self) -> ArchRegisterDescriptor {
        let (csr_count, pointer_byte_width) = match self {
            Self::Aarch64 => (11, 8),
            Self::X86_64 => (6, 8),
            Self::X86_64Win64 => (8, 8),
            Self::Riscv64 => (12, 8),
            Self::S390x => (10, 8),
            Self::Ppc64le => (16, 8),
            Self::Wasm32 => (0, 4),
            Self::Wasm64 => (0, 8),
        };
        ArchRegisterDescriptor {
            arch: self,
            arch_name: self.triple_arch_name(),
            sp_dwarf_reg: self.sp_dwarf_reg(),
            fp_dwarf_reg: self.fp_dwarf_reg(),
            ra_dwarf_reg: self.ra_dwarf_reg(),
            csr_count,
            pointer_byte_width,
        }
    }

    /// Checks whether `dwarf_reg` is a general-purpose callee-saved register under the platform C ABI.
    ///
    /// # Arguments
    /// * `dwarf_reg` - DWARF register number from a `StackMap` `Location` or `LiveOut` entry.
    ///
    /// # Returns
    /// `true` if `dwarf_reg` is callee-saved on `self` (`false` on WebAssembly virtual registers).
    #[must_use]
    pub const fn is_callee_saved_reg(self, dwarf_reg: u16) -> bool {
        match self {
            Self::Aarch64 => dwarf_reg >= 19 && dwarf_reg <= 29,
            Self::X86_64 => matches!(dwarf_reg, 3 | 6 | 12 | 13 | 14 | 15),
            Self::X86_64Win64 => matches!(dwarf_reg, 3 | 4 | 5 | 6 | 12 | 13 | 14 | 15),
            Self::Riscv64 => {
                dwarf_reg == 8 || dwarf_reg == 9 || (dwarf_reg >= 18 && dwarf_reg <= 27)
            }
            Self::S390x => dwarf_reg >= 6 && dwarf_reg <= 15,
            Self::Ppc64le => dwarf_reg >= 14 && dwarf_reg <= 29,
            Self::Wasm32 | Self::Wasm64 => false,
        }
    }

    /// Encodes a slice of callee-saved DWARF register numbers into a compact 16-bit mask.
    ///
    /// # Arguments
    /// * `regs` - Callee-saved DWARF register numbers.
    ///
    /// # Returns
    /// Packed 16-bit CSR mask bijective with [`Self::decode_csr_mask`].
    #[must_use]
    pub fn encode_csr_mask(self, regs: &[u16]) -> u16 {
        let mut mask = 0_u16;
        for &reg in regs {
            if self.is_callee_saved_reg(reg) {
                let shift = match self {
                    Self::Aarch64 => reg.saturating_sub(19),
                    Self::Riscv64 => {
                        if reg <= 9 {
                            reg.saturating_sub(8)
                        } else {
                            reg.saturating_sub(16)
                        }
                    }
                    Self::Ppc64le => reg.saturating_sub(14),
                    Self::X86_64
                    | Self::X86_64Win64
                    | Self::S390x
                    | Self::Wasm32
                    | Self::Wasm64 => reg,
                };
                mask |= 1_u16 << shift;
            }
        }
        mask
    }

    /// Decodes a compact 16-bit CSR bitmask back into sorted DWARF register numbers.
    ///
    /// # Arguments
    /// * `mask` - Packed 16-bit CSR mask produced by [`Self::encode_csr_mask`].
    ///
    /// # Returns
    /// Sorted DWARF register numbers present in `mask`.
    #[must_use]
    pub fn decode_csr_mask(self, mask: u16) -> Vec<u16> {
        let mut out = Vec::new();
        let mut bits = mask;
        while bits != 0 {
            let shift = u16::try_from(bits.trailing_zeros()).unwrap_or(0);
            let reg = match self {
                Self::Aarch64 => shift.saturating_add(19),
                Self::Riscv64 => {
                    if shift <= 1 {
                        shift.saturating_add(8)
                    } else {
                        shift.saturating_add(16)
                    }
                }
                Self::Ppc64le => shift.saturating_add(14),
                Self::X86_64 | Self::X86_64Win64 | Self::S390x | Self::Wasm32 | Self::Wasm64 => {
                    shift
                }
            };
            out.push(reg);
            bits &= bits.wrapping_sub(1);
        }
        out
    }

    /// Checks whether `dwarf_reg` is a general-purpose callee-saved register tracked during DWARF /
    /// compact-unwind / `.pdata` stack unwinding (including `r30..=r31` on `Ppc64le`).
    ///
    /// # Arguments
    /// * `dwarf_reg` - DWARF register number.
    ///
    /// # Returns
    /// `true` if `dwarf_reg` is preserved across calls in [`crate::arch::MachineContext`].
    #[must_use]
    pub const fn is_unwind_tracked_csr(self, dwarf_reg: u16) -> bool {
        match self {
            Self::Ppc64le => dwarf_reg >= 14 && dwarf_reg <= 31,
            Self::Aarch64
            | Self::X86_64
            | Self::X86_64Win64
            | Self::Riscv64
            | Self::S390x
            | Self::Wasm32
            | Self::Wasm64 => self.is_callee_saved_reg(dwarf_reg),
        }
    }

    /// Returns the static `(dwarf_reg, machine_context_word_index)` mapping for all general-purpose
    /// callee-saved registers stored inside [`crate::arch::MachineContext::words`] on `self`.
    ///
    /// # Returns
    /// Static slice of `(dwarf_reg, word_idx)` pairs (`&[]` on WebAssembly targets).
    #[must_use]
    pub const fn machine_context_gpr_csr_words(self) -> &'static [(u16, usize)] {
        const AARCH64_WORDS: &[(u16, usize)] = &[
            (19, 0),
            (20, 1),
            (21, 2),
            (22, 3),
            (23, 4),
            (24, 5),
            (25, 6),
            (26, 7),
            (27, 8),
            (28, 9),
            (29, 10),
        ];
        const X86_64_SYSV_WORDS: &[(u16, usize)] =
            &[(3, 0), (6, 1), (12, 2), (13, 3), (14, 4), (15, 5)];
        const X86_64_WIN64_WORDS: &[(u16, usize)] = &[
            (3, 0),
            (6, 1),
            (5, 2),
            (4, 3),
            (12, 4),
            (13, 5),
            (14, 6),
            (15, 7),
        ];
        const RISCV64_WORDS: &[(u16, usize)] = &[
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
        ];
        const S390X_WORDS: &[(u16, usize)] = &[
            (6, 0),
            (7, 1),
            (8, 2),
            (9, 3),
            (10, 4),
            (11, 5),
            (12, 6),
            (13, 7),
            (14, 8),
            (15, 9),
        ];
        const PPC64LE_WORDS: &[(u16, usize)] = &[
            (14, 2),
            (15, 3),
            (16, 4),
            (17, 5),
            (18, 6),
            (19, 7),
            (20, 8),
            (21, 9),
            (22, 10),
            (23, 11),
            (24, 12),
            (25, 13),
            (26, 14),
            (27, 15),
            (28, 16),
            (29, 17),
            (30, 18),
            (31, 19),
        ];
        match self {
            Self::Aarch64 => AARCH64_WORDS,
            Self::X86_64 => X86_64_SYSV_WORDS,
            Self::X86_64Win64 => X86_64_WIN64_WORDS,
            Self::Riscv64 => RISCV64_WORDS,
            Self::S390x => S390X_WORDS,
            Self::Ppc64le => PPC64LE_WORDS,
            Self::Wasm32 | Self::Wasm64 => &[],
        }
    }

    /// Resolves `dwarf_reg` to its [`crate::arch::MachineContext::words`] index on `self` when
    /// `dwarf_reg` is a general-purpose callee-saved register.
    ///
    /// # Arguments
    /// * `dwarf_reg` - DWARF hardware register number.
    ///
    /// # Returns
    /// `Some(word_idx)` inside [`crate::arch::MachineContext::words`], or `None`.
    #[must_use]
    pub fn machine_context_csr_word_index(self, dwarf_reg: u16) -> Option<usize> {
        self.machine_context_gpr_csr_words()
            .iter()
            .find_map(|&(reg, idx)| (reg == dwarf_reg).then_some(idx))
    }
}

/// Base address register (`SP` vs `FP`) for stack-slot `Direct` and `Indirect` `StackMap` locations.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StackSlotBase {
    /// Offset relative to the active call-site stack pointer (`SP` / `%rsp`).
    StackPointer = 0,
    /// Offset relative to the active frame pointer (`x29` / `%rbp`).
    FramePointer = 1,
}

impl StackSlotBase {
    /// Classifies `dwarf_reg` on `arch` into `Some(StackSlotBase)` when `dwarf_reg` is `SP` or `FP`.
    ///
    /// # Arguments
    /// * `arch` - Target [`StackMapArch`].
    /// * `dwarf_reg` - DWARF register number encoded in the `StackMap` location.
    ///
    /// # Returns
    /// `Some(StackPointer)` for `SP`, `Some(FramePointer)` for `FP`, or `None` for other registers.
    #[must_use]
    pub const fn from_dwarf_reg(arch: StackMapArch, dwarf_reg: u16) -> Option<Self> {
        if dwarf_reg == arch.sp_dwarf_reg() {
            Some(Self::StackPointer)
        } else if dwarf_reg == arch.fp_dwarf_reg() {
            Some(Self::FramePointer)
        } else {
            None
        }
    }

    /// Returns the hardware DWARF register number corresponding to `self` on `arch`.
    ///
    /// # Arguments
    /// * `arch` - Target [`StackMapArch`].
    ///
    /// # Returns
    /// `arch.sp_dwarf_reg()` for [`Self::StackPointer`] or `arch.fp_dwarf_reg()` for [`Self::FramePointer`].
    #[must_use]
    pub const fn dwarf_reg_on(self, arch: StackMapArch) -> u16 {
        match self {
            Self::StackPointer => arch.sp_dwarf_reg(),
            Self::FramePointer => arch.fp_dwarf_reg(),
        }
    }
}

/// Discriminant for [`CompactStackMapLoc`] (`1` byte).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompactLocKind {
    /// Indirect spilled GC root slot relative to `SP` (`*(SP + byte_offset)`).
    SpIndirect = 1,
    /// Indirect spilled GC root slot relative to `FP` (`*(FP + byte_offset)`).
    FpIndirect = 2,
}

impl CompactLocKind {
    /// Maps a [`StackSlotBase`] to its corresponding [`CompactLocKind`].
    ///
    /// # Arguments
    /// * `base` - [`StackSlotBase`] register (`StackPointer` or `FramePointer`).
    ///
    /// # Returns
    /// [`Self::SpIndirect`] for `StackPointer` or [`Self::FpIndirect`] for `FramePointer`.
    #[must_use]
    pub const fn from_base(base: StackSlotBase) -> Self {
        match base {
            StackSlotBase::StackPointer => Self::SpIndirect,
            StackSlotBase::FramePointer => Self::FpIndirect,
        }
    }
}

/// Compact `8`-byte flat GC stack-root location descriptor stored in [`crate::gc_minor::FrametableRegistry`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CompactStackMapLoc {
    /// Encoded stack location kind (`1` byte).
    pub kind: CompactLocKind,
    /// Base register (`StackPointer` vs `FramePointer`, `1` byte).
    pub base: StackSlotBase,
    /// Architecture DWARF base register number (`2` bytes).
    pub dwarf_reg: u16,
    /// Signed byte offset from `base` (`4` bytes).
    pub byte_offset: i32,
}

/// Compact `24`-byte flat call-site descriptor indexing into contiguous location and derived-pair buffers.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CompactCallSiteEntry {
    /// Exact return PC (`function_addr + instruction_offset`) saved at the call site (`8` bytes).
    pub return_pc: u64,
    /// Total stack frame size in bytes (`4` bytes).
    pub frame_size_bytes: u32,
    /// Starting index inside the flat [`CompactStackMapLoc`] buffer (`4` bytes).
    pub loc_start: u32,
    /// Number of contiguous [`CompactStackMapLoc`] entries for this call site (`2` bytes).
    pub loc_count: u16,
    /// Packed 16-bit bitmask of callee-saved live-out registers at this statepoint (`2` bytes).
    pub csr_mask: u16,
    /// Starting index inside the flat [`DerivedSlotRelocation`] buffer (`2` bytes).
    pub derived_pairs_start: u16,
    /// Number of contiguous [`DerivedSlotRelocation`] entries for this call site (`2` bytes).
    pub derived_pairs_count: u16,
}

/// Lazy sort and deduplication state of [`crate::gc_minor::FrametableRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexSortState {
    /// Flat call-site vector is sorted in strictly ascending `return_pc` order with duplicates removed.
    Sorted,
    /// One or more call-site entries were appended in $O(1)$ amortized time and await lazy sort before binary search.
    Unsorted,
}

/// Decoded LLVM `StackMap` v3 operand location entry (`12` bytes in binary format).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StackMapLocation {
    /// Value resides directly in hardware register `dwarf_reg` (`Type = 0x01`).
    Register {
        /// DWARF hardware register number.
        dwarf_reg: u16,
        /// Value width in bytes.
        byte_size: u16,
    },
    /// Value IS the computed stack address `base + byte_offset` (`Type = 0x02`, `alloca` pointer).
    Direct {
        /// Stack-pointer or frame-pointer base register.
        base: StackSlotBase,
        /// Signed byte displacement from `base`.
        byte_offset: i32,
    },
    /// Value is stored IN stack memory at `*(base + byte_offset)` (`Type = 0x03`, spilled GC root).
    Indirect {
        /// Stack-pointer or frame-pointer base register.
        base: StackSlotBase,
        /// Signed byte displacement from `base`.
        byte_offset: i32,
        /// Slot width in bytes (`8` on 64-bit targets).
        byte_size: u16,
    },
    /// Value is stored at `*(reg + byte_offset)` for a non-`SP`/`FP` base register (`Type = 0x02` / `0x03`).
    OtherRegisterIndirect {
        /// DWARF register number holding the base address.
        dwarf_reg: u16,
        /// Signed byte displacement from `dwarf_reg`.
        byte_offset: i32,
        /// Access width in bytes (`0` for `Direct` address computation).
        byte_size: u16,
    },
    /// Compile-time inline or pool-indexed 64-bit constant (`Type = 0x04` or `0x05`).
    Constant(i64),
}

/// Paired `(base, derived)` GC pointer relocation entry inside an LLVM `gc.statepoint` record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GcRelocationPair {
    /// Location of the object's base heap pointer (`field 0` address).
    pub base: StackMapLocation,
    /// Location of the derived pointer (identical to `base` unless interior `GEP` was hoisted).
    pub derived: StackMapLocation,
}

/// Compact stack-slot relocation descriptor for a derived interior pointer (`derived != base`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DerivedSlotRelocation {
    /// Base register (`SP` or `FP`) of the object base pointer slot.
    pub base_reg: StackSlotBase,
    /// Signed byte offset of the object base pointer slot.
    pub base_offset: i32,
    /// Base register (`SP` or `FP`) of the derived interior pointer slot.
    pub derived_reg: StackSlotBase,
    /// Signed byte offset of the derived interior pointer slot.
    pub derived_offset: i32,
}

/// Runtime fixup record captured before minor Cheney promotion for a live derived interior pointer.
#[derive(Clone, Copy, Debug)]
pub struct DerivedPointerFixup {
    /// Mutable stack slot holding the base OCaml block pointer (promoted in place by GC).
    pub base_slot: *mut u64,
    /// Mutable stack slot holding the derived interior pointer (`initial_base + delta`).
    pub derived_slot: *mut u64,
    /// Raw 64-bit base pointer value observed prior to minor GC promotion.
    pub initial_base: u64,
    /// Raw 64-bit derived pointer value observed prior to minor GC promotion.
    pub initial_derived: u64,
}

/// Recomputes relocated derived interior stack slots after minor Cheney promotion updates `base_slot`.
///
/// # Arguments
/// * `fixups` - Slice of [`DerivedPointerFixup`] records captured before minor GC.
///
/// # Safety
/// Caller must ensure every `base_slot` and `derived_slot` in `fixups` points to a valid live
/// 8-byte-aligned `u64` stack slot on the promoting domain.
pub unsafe fn apply_post_promotion_fixups(fixups: &[DerivedPointerFixup]) {
    for fix in fixups {
        // SAFETY: Caller guarantees `base_slot` and `derived_slot` are valid aligned stack slots.
        let new_base = unsafe { fix.base_slot.read() };
        if new_base != fix.initial_base {
            let delta = fix.initial_derived.wrapping_sub(fix.initial_base);
            // SAFETY: Updating relocated derived interior pointer slot in place.
            unsafe { fix.derived_slot.write(new_base.wrapping_add(delta)) };
        }
    }
}

/// Resolves `(StackSlotBase, byte_offset)` against `(call_sp, base_fp)` inside `[low_sp .. stack_top)`.
///
/// # Arguments
/// * `base` - [`StackSlotBase`] (`StackPointer` or `FramePointer`).
/// * `byte_offset` - Signed byte offset from `base`.
/// * `call_sp` - Active call-site `SP` of the frame.
/// * `base_fp` - Active `FP` of the frame.
/// * `stack_bounds` - Validated `(low_sp, stack_top)` native stack range.
///
/// # Returns
/// `Some(*mut u64)` when the resolved slot is 8-byte aligned and within `stack_bounds`.
#[must_use]
pub fn resolve_frame_slot_ptr(
    base: StackSlotBase,
    byte_offset: i32,
    call_sp: usize,
    base_fp: usize,
    stack_bounds: (usize, usize),
) -> Option<*mut u64> {
    let anchor = match base {
        StackSlotBase::StackPointer => call_sp,
        StackSlotBase::FramePointer => base_fp,
    };
    let delta = isize::try_from(byte_offset).unwrap_or(0);
    let addr = anchor.checked_add_signed(delta)?;
    let (low, high) = stack_bounds;
    if addr.trailing_zeros() >= 3 && addr >= low && addr.saturating_add(8) <= high {
        Some(core::ptr::with_exposed_provenance_mut::<u64>(addr))
    } else {
        None
    }
}

/// Saved stack-slot location of a single callee-saved register recovered while unwinding an activation chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedCsrSlot {
    /// DWARF hardware register number (`3..=15` on `x86_64`, `19..=29` on `aarch64`).
    pub dwarf_reg: u16,
    /// Exact 8-byte-aligned stack slot address where a deeper callee spilled this register.
    pub slot_addr: usize,
}

/// Activation frame coordinates and spilled CSR slots yielded by a [`FrameUnwindCursor`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnwoundFrame {
    /// Exact return PC (`ControlPc`) inside this activation frame.
    pub return_pc: u64,
    /// Active stack pointer (`Rsp` / `Sp`) of this frame at the call site.
    pub call_sp: usize,
    /// Active frame pointer (`Rbp` / `X29`) of this frame at the call site.
    pub frame_fp: usize,
    /// Validated `(low_sp, stack_top)` bounds of the enclosing native or fiber stack.
    pub stack_bounds: (usize, usize),
    /// Non-volatile register spill slots saved by inner frames (`KNONVOLATILE_CONTEXT_POINTERS`).
    pub saved_csr_slots: Vec<SavedCsrSlot>,
}

/// Hexagonal cursor stepping outward from inner runtime/FFI frames through enclosing OCaml activations.
pub trait FrameUnwindCursor {
    /// Advances to the next enclosing activation frame, returning `None` at the bottom of the stack.
    ///
    /// # Returns
    /// `Some(UnwoundFrame)` for the next activation, or `None` when unwinding finishes.
    fn next_frame(&mut self) -> Option<UnwoundFrame>;
}

/// Deterministic in-memory [`FrameUnwindCursor`] driving `.pdata` / `CSR` GC root relocation tests on all OSes.
#[derive(Clone, Debug, Default)]
pub struct SimulatedUnwindCursor {
    /// Ordered inner-to-outer sequence of mock activation frames.
    frames: Vec<UnwoundFrame>,
    /// Next unread index inside `frames`.
    cursor: usize,
}

impl SimulatedUnwindCursor {
    /// Creates a [`SimulatedUnwindCursor`] yielding `frames` in inner-to-outer order.
    ///
    /// # Arguments
    /// * `frames` - Sequence of [`UnwoundFrame`] activations.
    ///
    /// # Returns
    /// Fresh [`SimulatedUnwindCursor`].
    #[must_use]
    pub const fn new(frames: Vec<UnwoundFrame>) -> Self {
        Self { frames, cursor: 0 }
    }

    /// Returns the number of remaining unvisited frames in this cursor.
    ///
    /// # Returns
    /// Unvisited frame count.
    #[must_use]
    pub const fn remaining(&self) -> usize {
        self.frames.len().saturating_sub(self.cursor)
    }
}

impl FrameUnwindCursor for SimulatedUnwindCursor {
    fn next_frame(&mut self) -> Option<UnwoundFrame> {
        let frame = self.frames.get(self.cursor)?.clone();
        self.cursor = self.cursor.saturating_add(1);
        Some(frame)
    }
}
