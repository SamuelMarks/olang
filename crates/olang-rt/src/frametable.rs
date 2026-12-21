// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room LLVM 23 `StackMap` v3 binary section parser and native relocating stack walker.
//!
//! Decodes `.llvm_stackmaps` / `__llvm_stackmaps` sections emitted by LLVM's
//! `RewriteStatepointsForGC` (`gc "statepoint-example"`) pass into
//! [`CallSiteRecord`](crate::frametable::CallSiteRecord)s and
//! [`FrametableDescriptor`](crate::gc_minor::FrametableDescriptor) entries, resolving `SP`- and
//! `FP`-relative stack root slots, derived interior pointer pairs, and callee-saved live-out
//! registers across `aarch64`, `x86_64`, `riscv64`, `s390x`, and `powerpc64le` frames without
//! mutator `volatile` shadow-stack spills.

use olang_error::{OlangError, OlangResult};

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

/// Decoded LLVM `StackMap` v3 call-site record (`StkMapRecord` joined with its owning `StkSizeRecord`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallSiteRecord {
    /// Statepoint/patchpoint identifier (`STATEPOINT_PATCHPOINT_ID` for `gc.statepoint`).
    pub patchpoint_id: u64,
    /// Entry address of the enclosing compiled machine function.
    pub function_addr: u64,
    /// Exact return PC (`function_addr + instruction_offset`) pushed/saved at the call site.
    pub return_pc: u64,
    /// Static stack frame byte size of the enclosing function (`u64::MAX` if dynamically sized).
    pub frame_size_bytes: u64,
    /// Calling convention ID encoded in `Locations[0]` (`0` for non-statepoint records).
    pub calling_conv: u32,
    /// Statepoint flags encoded in `Locations[1]` (`0` for default statepoints).
    pub flags: u32,
    /// Decoded `(base, derived)` GC pointer relocation pairs live across this call site.
    pub relocations: Vec<GcRelocationPair>,
    /// Callee-saved DWARF register numbers reported in the record's `LiveOuts` list.
    pub callee_saved_live_outs: Vec<u16>,
}

/// Validated output of [`StackMapSectionParser::parse_section_bytes`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedStackMapSection {
    /// Number of `StkSizeRecord` function entries decoded from the section.
    pub function_count: usize,
    /// Decoded [`CallSiteRecord`]s across all functions in the section.
    pub call_sites: Vec<CallSiteRecord>,
}

/// Bounds-checked binary cursor over a byte slice (`0` panics, `0` unchecked slices, `0` `as` casts).
struct ByteCursor<'a> {
    /// Backing `StackMap` section slice.
    buf: &'a [u8],
    /// Current read byte offset inside `buf`.
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    /// Wraps `buf` at offset `0`.
    ///
    /// # Arguments
    /// * `buf` - Raw section byte slice.
    ///
    /// # Returns
    /// Fresh [`ByteCursor`].
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    /// Reads exactly `N` bytes from `buf` and advances `pos` by `N`.
    ///
    /// # Arguments
    /// * `context` - Field description for diagnostic error messages.
    ///
    /// # Returns
    /// Fixed `[u8; N]` byte array.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if fewer than `N` bytes remain.
    fn read_array<const N: usize>(&mut self, context: &'static str) -> OlangResult<[u8; N]> {
        let mut arr = [0_u8; N];
        for slot in &mut arr {
            let byte = *self
                .buf
                .get(self.pos)
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "llvm-stackmap",
                    reason: format!(
                        "truncated LLVM StackMap v3 buffer at offset {} while reading {context} (len={})",
                        self.pos,
                        self.buf.len()
                    ),
                })?;
            self.pos = self.pos.saturating_add(1);
            *slot = byte;
        }
        Ok(arr)
    }

    /// Reads one `u8` byte.
    ///
    /// # Arguments
    /// * `context` - Field name for diagnostics.
    ///
    /// # Returns
    /// Decoded `u8`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on EOF.
    fn read_u8(&mut self, context: &'static str) -> OlangResult<u8> {
        let [byte] = self.read_array::<1>(context)?;
        Ok(byte)
    }

    /// Reads a little-endian `u16`.
    ///
    /// # Arguments
    /// * `context` - Field name for diagnostics.
    ///
    /// # Returns
    /// Decoded `u16`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on EOF.
    fn read_u16_le(&mut self, context: &'static str) -> OlangResult<u16> {
        Ok(u16::from_le_bytes(self.read_array::<2>(context)?))
    }

    /// Reads a little-endian `i16`.
    ///
    /// # Arguments
    /// * `context` - Field name for diagnostics.
    ///
    /// # Returns
    /// Decoded `i16`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on EOF.
    fn read_i16_le(&mut self, context: &'static str) -> OlangResult<i16> {
        Ok(i16::from_le_bytes(self.read_array::<2>(context)?))
    }

    /// Reads a little-endian `u32`.
    ///
    /// # Arguments
    /// * `context` - Field name for diagnostics.
    ///
    /// # Returns
    /// Decoded `u32`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on EOF.
    fn read_u32_le(&mut self, context: &'static str) -> OlangResult<u32> {
        Ok(u32::from_le_bytes(self.read_array::<4>(context)?))
    }

    /// Reads a little-endian `i32`.
    ///
    /// # Arguments
    /// * `context` - Field name for diagnostics.
    ///
    /// # Returns
    /// Decoded `i32`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on EOF.
    fn read_i32_le(&mut self, context: &'static str) -> OlangResult<i32> {
        Ok(i32::from_le_bytes(self.read_array::<4>(context)?))
    }

    /// Reads a little-endian `u64`.
    ///
    /// # Arguments
    /// * `context` - Field name for diagnostics.
    ///
    /// # Returns
    /// Decoded `u64`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on EOF.
    fn read_u64_le(&mut self, context: &'static str) -> OlangResult<u64> {
        Ok(u64::from_le_bytes(self.read_array::<8>(context)?))
    }

    /// Advances `pos` to the next 8-byte boundary within `buf`.
    ///
    /// # Arguments
    /// * `context` - Alignment step description for diagnostics.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if the aligned offset exceeds `buf.len()`.
    fn align8(&mut self, context: &'static str) -> OlangResult<()> {
        let aligned = self.pos.saturating_add(7) & !7_usize;
        if aligned > self.buf.len() {
            return Err(OlangError::RuntimeFault {
                subsystem: "llvm-stackmap",
                reason: format!(
                    "truncated 8-byte alignment padding at offset {} for {context} (len={})",
                    self.pos,
                    self.buf.len()
                ),
            });
        }
        self.pos = aligned;
        Ok(())
    }
}

/// Clean-room, bounds-checked LLVM `StackMap` v3 binary parser (`docs/StackMaps.rst`).
#[derive(Clone, Copy, Debug)]
pub struct StackMapSectionParser;

impl StackMapSectionParser {
    /// Computes the exact self-delimited byte length of a valid in-memory LLVM `StackMap` v3 table
    /// starting at `section_ptr`.
    ///
    /// Used by the C-ABI startup hook `@olang_rt_register_llvm_stackmaps` where the assembler/linker
    /// provides `&__LLVM_StackMaps` without a companion section-end symbol.
    ///
    /// # Arguments
    /// * `section_ptr` - Non-null pointer to the start of an initialized LLVM `StackMap` v3 header.
    ///
    /// # Returns
    /// Total byte length of the single-module `StackMap` v3 table at `section_ptr`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `section_ptr` is null, version != `3`, or reserved header fields are non-zero.
    ///
    /// # Safety
    /// Caller must ensure `section_ptr` is either null or points to a complete, valid static LLVM `StackMap` v3 section.
    pub unsafe fn measure_section_byte_len(section_ptr: *const u8) -> OlangResult<usize> {
        if section_ptr.is_null() {
            return Err(OlangError::RuntimeFault {
                subsystem: "llvm-stackmap",
                reason: String::from("cannot measure null __LLVM_StackMaps pointer"),
            });
        }
        // SAFETY: Valid StackMap v3 sections begin with a 16-byte header.
        let hdr = unsafe { core::slice::from_raw_parts(section_ptr, STACKMAP_HEADER_BYTES) };
        let mut hdr_cur = ByteCursor::new(hdr);
        let (num_fns, num_consts, num_recs) = parse_header_from_cursor(&mut hdr_cur)?;
        let fn_bytes = num_fns.saturating_mul(FUNCTION_ENTRY_BYTES);
        let const_bytes = num_consts.saturating_mul(CONSTANT_ENTRY_BYTES);
        let mut cursor = STACKMAP_HEADER_BYTES
            .saturating_add(fn_bytes)
            .saturating_add(const_bytes);
        for _ in 0..num_recs {
            let nlocs_ofs = cursor.saturating_add(14);
            // SAFETY: Stepping across `num_recs` static records inside the StackMap v3 section.
            let nlocs = usize::from(u16::from_le_bytes(unsafe {
                [
                    *section_ptr.add(nlocs_ofs),
                    *section_ptr.add(nlocs_ofs.saturating_add(1)),
                ]
            }));
            let after_locs = cursor
                .saturating_add(RECORD_PREFIX_BYTES)
                .saturating_add(nlocs.saturating_mul(LOCATION_ENTRY_BYTES));
            let aligned_locs = after_locs.saturating_add(7) & !7_usize;
            let nlive_ofs = aligned_locs.saturating_add(2);
            // SAFETY: Reading `NumLiveOuts` (`u16` LE) after 8-byte aligned `Locations`.
            let nlive = usize::from(u16::from_le_bytes(unsafe {
                [
                    *section_ptr.add(nlive_ofs),
                    *section_ptr.add(nlive_ofs.saturating_add(1)),
                ]
            }));
            let after_live = aligned_locs
                .saturating_add(4)
                .saturating_add(nlive.saturating_mul(LIVE_OUT_ENTRY_BYTES));
            cursor = after_live.saturating_add(7) & !7_usize;
        }
        Ok(cursor)
    }

    /// Streams all call-site records across one or more concatenated LLVM `StackMap` v3 tables in `bytes`,
    /// reusing scratch buffers so startup registration allocates zero per-site `Vec`s.
    ///
    /// # Arguments
    /// * `bytes` - Raw `.llvm_stackmaps` / `__llvm_stackmaps` section bytes.
    /// * `arch` - Target [`StackMapArch`] used to classify `SP`, `FP`, and callee-saved registers.
    /// * `on_site` - Visitor invoked in order for each validated [`StreamedCallSite`].
    ///
    /// # Returns
    /// Total number of `StkSizeRecord` function entries encountered across `bytes`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on malformed headers, truncated records, out-of-bounds
    /// constant pool indices, unknown location tags, or mismatched per-function record counts.
    pub fn visit_section_bytes<F: FnMut(&StreamedCallSite<'_>)>(
        bytes: &[u8],
        arch: StackMapArch,
        on_site: F,
    ) -> OlangResult<usize> {
        Self::visit_section_bytes_with_slide(bytes, arch, 0, on_site)
    }

    /// Streams all call-site records across `bytes`, applying ASLR `vm_slide` to every non-zero
    /// `StkSizeRecord.function_addr` so PIE executables resolve `.llvm_stackmaps` return PCs accurately.
    ///
    /// # Arguments
    /// * `bytes` - Raw `.llvm_stackmaps` / `__llvm_stackmaps` section bytes.
    /// * `arch` - Target [`StackMapArch`] used to classify `SP`, `FP`, and callee-saved registers.
    /// * `vm_slide` - Signed ASLR virtual-memory slide offset in bytes (`0` when unslid or pre-relocated).
    /// * `on_site` - Visitor invoked in order for each validated [`StreamedCallSite`].
    ///
    /// # Returns
    /// Total number of `StkSizeRecord` function entries encountered across `bytes`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on malformed headers, truncated records, slide overflow,
    /// out-of-bounds constant pool indices, unknown location tags, or mismatched record counts.
    pub fn visit_section_bytes_with_slide<F: FnMut(&StreamedCallSite<'_>)>(
        bytes: &[u8],
        arch: StackMapArch,
        vm_slide: i64,
        mut on_site: F,
    ) -> OlangResult<usize> {
        if bytes.is_empty() {
            return Ok(0);
        }
        let mut cur = ByteCursor::new(bytes);
        let mut total_fns: usize = 0;
        let mut scratch = StreamScratch::default();
        while cur.pos < bytes.len() {
            let rem = bytes.get(cur.pos..).unwrap_or(&[]);
            if rem.first() == Some(&0) && rem.iter().all(|&b| b == 0) {
                break;
            }
            let fn_cnt = visit_single_module(&mut cur, arch, vm_slide, &mut scratch, &mut on_site)?;
            total_fns = total_fns.saturating_add(fn_cnt);
        }
        Ok(total_fns)
    }

    /// Parses one or more concatenated LLVM `StackMap` v3 tables from `bytes` on `arch`.
    ///
    /// Supports both single-object `StackMap` buffers and linker-concatenated `.llvm_stackmaps`
    /// sections containing multiple back-to-back v3 headers.
    ///
    /// # Arguments
    /// * `bytes` - Raw `.llvm_stackmaps` / `__llvm_stackmaps` section bytes.
    /// * `arch` - Target [`StackMapArch`] used to classify `SP`, `FP`, and callee-saved registers.
    ///
    /// # Returns
    /// Decoded [`ParsedStackMapSection`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on malformed headers, truncated records, out-of-bounds
    /// constant pool indices, unknown location tags, or mismatched per-function record counts.
    pub fn parse_section_bytes(
        bytes: &[u8],
        arch: StackMapArch,
    ) -> OlangResult<ParsedStackMapSection> {
        Self::parse_section_bytes_with_slide(bytes, arch, 0)
    }

    /// Parses one or more concatenated LLVM `StackMap` v3 tables from `bytes` on `arch`,
    /// applying ASLR `vm_slide` to every non-zero function base address.
    ///
    /// # Arguments
    /// * `bytes` - Raw `.llvm_stackmaps` / `__llvm_stackmaps` section bytes.
    /// * `arch` - Target [`StackMapArch`].
    /// * `vm_slide` - Signed ASLR virtual-memory slide offset in bytes.
    ///
    /// # Returns
    /// Decoded [`ParsedStackMapSection`] with slid `function_addr` and `return_pc` addresses.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on structural validation failure or `vm_slide` overflow.
    pub fn parse_section_bytes_with_slide(
        bytes: &[u8],
        arch: StackMapArch,
        vm_slide: i64,
    ) -> OlangResult<ParsedStackMapSection> {
        let mut all_sites = Vec::new();
        let total_fns = Self::visit_section_bytes_with_slide(bytes, arch, vm_slide, |site| {
            all_sites.push(CallSiteRecord {
                patchpoint_id: site.patchpoint_id,
                function_addr: site.function_addr,
                return_pc: site.return_pc,
                frame_size_bytes: site.frame_size_bytes,
                calling_conv: site.calling_conv,
                flags: site.flags,
                relocations: site.relocations.to_vec(),
                callee_saved_live_outs: site.callee_saved_live_outs.to_vec(),
            });
        })?;
        Ok(ParsedStackMapSection {
            function_count: total_fns,
            call_sites: all_sites,
        })
    }
}

/// Borrowed view of a single parsed `StkMapRecord` yielded by [`StackMapSectionParser::visit_section_bytes`].
#[derive(Clone, Copy, Debug)]
pub struct StreamedCallSite<'a> {
    /// Statepoint/patchpoint identifier.
    pub patchpoint_id: u64,
    /// Entry address of the enclosing compiled machine function.
    pub function_addr: u64,
    /// Exact return PC (`function_addr + instruction_offset`).
    pub return_pc: u64,
    /// Total stack frame size in bytes.
    pub frame_size_bytes: u64,
    /// LLVM calling convention ID.
    pub calling_conv: u32,
    /// Statepoint flags word.
    pub flags: u32,
    /// Borrowed slice of `(base, derived)` GC relocation pairs.
    pub relocations: &'a [GcRelocationPair],
    /// Borrowed slice of callee-saved DWARF register numbers live across the call site.
    pub callee_saved_live_outs: &'a [u16],
}

/// Reusable scratch buffers shared across [`visit_single_module`] to avoid per-site heap allocations.
#[derive(Default)]
struct StreamScratch {
    /// Reusable per-module `(fn_addr, stack_sz, rec_cnt)` buffer.
    functions: Vec<(u64, u64, usize)>,
    /// Reusable per-module 64-bit constant pool.
    constants: Vec<i64>,
    /// Reusable per-record decoded `Location` buffer.
    locs: Vec<StackMapLocation>,
    /// Reusable per-record callee-saved register list.
    csr_live_outs: Vec<u16>,
    /// Reusable per-record `(base, derived)` relocation pair buffer.
    relocations: Vec<GcRelocationPair>,
}

/// Reads and validates the 16-byte `StackMap` v3 header from `cur`.
///
/// # Arguments
/// * `cur` - Active [`ByteCursor`].
///
/// # Returns
/// Tuple `(num_functions, num_constants, num_records)`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on EOF, unsupported version, or non-zero reserved bytes.
fn parse_header_from_cursor(cur: &mut ByteCursor<'_>) -> OlangResult<(usize, usize, usize)> {
    let [
        version,
        res0,
        r1a,
        r1b,
        f0,
        f1,
        f2,
        f3,
        c0,
        c1,
        c2,
        c3,
        n0,
        n1,
        n2,
        n3,
    ] = cur.read_array::<STACKMAP_HEADER_BYTES>("StackMap v3 header")?;
    if version != LLVM_STACKMAP_VERSION_V3 {
        return Err(OlangError::RuntimeFault {
            subsystem: "llvm-stackmap",
            reason: format!(
                "unsupported LLVM StackMap version {version} (expected {LLVM_STACKMAP_VERSION_V3})"
            ),
        });
    }
    let res1 = u16::from_le_bytes([r1a, r1b]);
    if res0 != 0 || res1 != 0 {
        return Err(OlangError::RuntimeFault {
            subsystem: "llvm-stackmap",
            reason: format!(
                "non-zero reserved header fields in LLVM StackMap v3 (res0={res0}, res1={res1})"
            ),
        });
    }
    let num_fns = usize::try_from(u32::from_le_bytes([f0, f1, f2, f3])).unwrap_or(0);
    let num_consts = usize::try_from(u32::from_le_bytes([c0, c1, c2, c3])).unwrap_or(0);
    let num_recs = usize::try_from(u32::from_le_bytes([n0, n1, n2, n3])).unwrap_or(0);
    Ok((num_fns, num_consts, num_recs))
}

/// Applies signed ASLR virtual-memory slide `vm_slide` to a non-zero static virtual address.
///
/// # Arguments
/// * `static_addr` - Static link-time virtual address (`0` remains `0`).
/// * `vm_slide` - Signed ASLR slide delta in bytes.
///
/// # Returns
/// `Some(runtime_addr)` on valid non-overflowing slide, or `None` on arithmetic overflow/underflow.
#[must_use]
pub const fn apply_vm_slide(static_addr: u64, vm_slide: i64) -> Option<u64> {
    if static_addr == 0 {
        Some(0)
    } else {
        static_addr.checked_add_signed(vm_slide)
    }
}

/// Streams one complete `StackMap` v3 module starting at `cur.pos` using `scratch`.
///
/// # Arguments
/// * `cur` - Active [`ByteCursor`].
/// * `arch` - Target [`StackMapArch`].
/// * `vm_slide` - Signed ASLR virtual-memory slide offset in bytes.
/// * `scratch` - Reusable [`StreamScratch`] buffers.
/// * `on_site` - Visitor receiving each [`StreamedCallSite`].
///
/// # Returns
/// Number of functions in this module.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on structural, slide, or bounds validation failure.
fn visit_single_module<F: FnMut(&StreamedCallSite<'_>)>(
    cur: &mut ByteCursor<'_>,
    arch: StackMapArch,
    vm_slide: i64,
    scratch: &mut StreamScratch,
    on_site: &mut F,
) -> OlangResult<usize> {
    let (num_fns, num_consts, num_recs) = parse_header_from_cursor(cur)?;
    scratch.functions.clear();
    scratch.functions.reserve(num_fns);
    let mut sum_fn_records: usize = 0;
    for _ in 0..num_fns {
        let raw_fn_addr = cur.read_u64_le("StkSizeRecord.function_addr")?;
        let fn_addr =
            apply_vm_slide(raw_fn_addr, vm_slide).ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "llvm-stackmap",
                reason: format!(
                    "ASLR vm_slide {vm_slide} overflowed function_addr 0x{raw_fn_addr:016x}"
                ),
            })?;
        let stack_sz = cur.read_u64_le("StkSizeRecord.stack_size")?;
        let rec_cnt_u64 = cur.read_u64_le("StkSizeRecord.record_count")?;
        if rec_cnt_u64 > u64::from(u32::MAX) {
            return Err(OlangError::RuntimeFault {
                subsystem: "llvm-stackmap",
                reason: format!("function record_count {rec_cnt_u64} exceeds u32::MAX"),
            });
        }
        let rec_cnt = usize::try_from(rec_cnt_u64).unwrap_or(0);
        sum_fn_records = sum_fn_records.saturating_add(rec_cnt);
        scratch.functions.push((fn_addr, stack_sz, rec_cnt));
    }
    if sum_fn_records != num_recs {
        return Err(OlangError::RuntimeFault {
            subsystem: "llvm-stackmap",
            reason: format!(
                "StkSizeRecord count sum ({sum_fn_records}) != header num_records ({num_recs})"
            ),
        });
    }

    scratch.constants.clear();
    scratch.constants.reserve(num_consts);
    for _ in 0..num_consts {
        scratch
            .constants
            .push(cur.read_u64_le("Constants.large_constant")?.cast_signed());
    }

    let fn_len = scratch.functions.len();
    for fn_idx in 0..fn_len {
        let &(fn_addr, stack_sz, rec_cnt) = scratch.functions.get(fn_idx).unwrap_or(&(0, 0, 0));
        for _ in 0..rec_cnt {
            visit_call_site_record(cur, arch, scratch, fn_addr, stack_sz, on_site)?;
        }
    }
    Ok(num_fns)
}

/// Parses one `StkMapRecord` into `scratch` and yields a [`StreamedCallSite`] to `on_site`.
///
/// # Arguments
/// * `cur` - Active [`ByteCursor`].
/// * `arch` - Target [`StackMapArch`].
/// * `scratch` - Reusable [`StreamScratch`] buffers.
/// * `fn_addr` - Enclosing function start address.
/// * `stack_sz` - Enclosing function frame byte size.
/// * `on_site` - Visitor receiving the decoded [`StreamedCallSite`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on malformed location entries, truncated buffers, or odd relocation pairs.
fn visit_call_site_record<F: FnMut(&StreamedCallSite<'_>)>(
    cur: &mut ByteCursor<'_>,
    arch: StackMapArch,
    scratch: &mut StreamScratch,
    fn_addr: u64,
    stack_sz: u64,
    on_site: &mut F,
) -> OlangResult<()> {
    let patchpoint_id = cur.read_u64_le("StkMapRecord.patchpoint_id")?;
    let inst_offset = cur.read_u32_le("StkMapRecord.instruction_offset")?;
    let _rec_flags = cur.read_u16_le("StkMapRecord.reserved_flags")?;
    let num_locs = usize::from(cur.read_u16_le("StkMapRecord.num_locations")?);
    let return_pc =
        fn_addr
            .checked_add(u64::from(inst_offset))
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "llvm-stackmap",
                reason: format!(
                    "return_pc overflow: fn_addr=0x{fn_addr:016x} + offset={inst_offset}"
                ),
            })?;

    scratch.locs.clear();
    scratch.locs.reserve(num_locs);
    for _ in 0..num_locs {
        scratch
            .locs
            .push(parse_single_location(cur, arch, &scratch.constants)?);
    }
    cur.align8("StkMapRecord.locations_align8")?;

    let _pad2 = cur.read_u16_le("StkMapRecord.live_outs_pad")?;
    let num_live_outs = usize::from(cur.read_u16_le("StkMapRecord.num_live_outs")?);
    scratch.csr_live_outs.clear();
    for _ in 0..num_live_outs {
        let dwarf_reg = cur.read_u16_le("LiveOut.dwarf_reg")?;
        let _reserved = cur.read_u8("LiveOut.reserved")?;
        let _size_bytes = cur.read_u8("LiveOut.size_in_bytes")?;
        if arch.is_callee_saved_reg(dwarf_reg) {
            scratch.csr_live_outs.push(dwarf_reg);
        }
    }
    cur.align8("StkMapRecord.record_end_align8")?;

    let (calling_conv, flags) =
        decode_statepoint_relocations_into(&scratch.locs, &mut scratch.relocations)?;
    let view = StreamedCallSite {
        patchpoint_id,
        function_addr: fn_addr,
        return_pc,
        frame_size_bytes: stack_sz,
        calling_conv,
        flags,
        relocations: &scratch.relocations,
        callee_saved_live_outs: &scratch.csr_live_outs,
    };
    on_site(&view);
    Ok(())
}

/// Decodes a single 12-byte `Location` entry from `cur`.
///
/// # Arguments
/// * `cur` - Active [`ByteCursor`].
/// * `arch` - Target [`StackMapArch`].
/// * `constants` - Module constant pool for `ConstIndex` (`0x05`) entries.
///
/// # Returns
/// Decoded [`StackMapLocation`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on unknown `loc_kind` or out-of-range `ConstIndex`.
fn parse_single_location(
    cur: &mut ByteCursor<'_>,
    arch: StackMapArch,
    constants: &[i64],
) -> OlangResult<StackMapLocation> {
    let loc_kind = cur.read_u8("Location.kind")?;
    let _res0 = cur.read_u8("Location.reserved0")?;
    let byte_size = cur.read_u16_le("Location.size")?;
    let dwarf_reg = cur.read_u16_le("Location.dwarf_reg")?;
    let _res1 = cur.read_i16_le("Location.reserved1")?;
    let ofs_or_imm = cur.read_i32_le("Location.offset_or_constant")?;

    match loc_kind {
        1 => Ok(StackMapLocation::Register {
            dwarf_reg,
            byte_size,
        }),
        2 => Ok(StackSlotBase::from_dwarf_reg(arch, dwarf_reg).map_or(
            StackMapLocation::OtherRegisterIndirect {
                dwarf_reg,
                byte_offset: ofs_or_imm,
                byte_size: 0,
            },
            |base| StackMapLocation::Direct {
                base,
                byte_offset: ofs_or_imm,
            },
        )),
        3 => Ok(StackSlotBase::from_dwarf_reg(arch, dwarf_reg).map_or(
            StackMapLocation::OtherRegisterIndirect {
                dwarf_reg,
                byte_offset: ofs_or_imm,
                byte_size,
            },
            |base| StackMapLocation::Indirect {
                base,
                byte_offset: ofs_or_imm,
                byte_size,
            },
        )),
        4 => Ok(StackMapLocation::Constant(i64::from(ofs_or_imm))),
        5 => {
            let idx = usize::try_from(ofs_or_imm).map_err(|_| OlangError::RuntimeFault {
                subsystem: "llvm-stackmap",
                reason: format!("negative ConstIndex {ofs_or_imm}"),
            })?;
            let &val = constants.get(idx).ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "llvm-stackmap",
                reason: format!(
                    "ConstIndex {idx} out of bounds (num_constants={})",
                    constants.len()
                ),
            })?;
            Ok(StackMapLocation::Constant(val))
        }
        other => Err(OlangError::RuntimeFault {
            subsystem: "llvm-stackmap",
            reason: format!("unknown LLVM StackMap v3 Location kind 0x{other:02x}"),
        }),
    }
}

/// Extracts `(calling_conv, flags)` and appends GC relocation pairs into `out_pairs` from `locs`.
///
/// In LLVM `gc.statepoint` records, `locs[0..3]` encode `(Constant(cc), Constant(flags), Constant(num_deopt))`,
/// followed by `num_deopt` deoptimization values, followed by `(base_ptr, derived_ptr)` GC pairs.
/// Non-statepoint records treat standalone `Indirect` stack locations as self-rooted `(loc, loc)` pairs.
///
/// # Arguments
/// * `locs` - Decoded [`StackMapLocation`] slice of a single `StkMapRecord`.
/// * `out_pairs` - Reusable output buffer cleared and populated with [`GcRelocationPair`] entries.
///
/// # Returns
/// Tuple `(calling_conv, flags)`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `num_deopt` exceeds `locs.len()` or the trailing GC pointer list has odd length.
fn decode_statepoint_relocations_into(
    locs: &[StackMapLocation],
    out_pairs: &mut Vec<GcRelocationPair>,
) -> OlangResult<(u32, u32)> {
    out_pairs.clear();
    if let [
        StackMapLocation::Constant(cc_raw),
        StackMapLocation::Constant(flags_raw),
        StackMapLocation::Constant(deopt_raw),
        rest @ ..,
    ] = locs
    {
        let cc = u32::try_from(*cc_raw).unwrap_or(0);
        let flags = u32::try_from(*flags_raw).unwrap_or(0);
        let num_deopt = usize::try_from(*deopt_raw).map_err(|_| OlangError::RuntimeFault {
            subsystem: "llvm-stackmap",
            reason: format!("negative statepoint deopt count {deopt_raw}"),
        })?;
        let gc_slice = rest
            .get(num_deopt..)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "llvm-stackmap",
                reason: format!(
                    "statepoint deopt count {num_deopt} exceeds remaining locations ({})",
                    rest.len()
                ),
            })?;
        if (gc_slice.len() & 1) != 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "llvm-stackmap",
                reason: format!(
                    "statepoint trailing GC location count ({}) must be even",
                    gc_slice.len()
                ),
            });
        }
        out_pairs.reserve(gc_slice.len() >> 1);
        for &[base, derived] in gc_slice.as_chunks::<2>().0 {
            out_pairs.push(GcRelocationPair { base, derived });
        }
        return Ok((cc, flags));
    }

    for &loc in locs {
        if matches!(loc, StackMapLocation::Indirect { .. }) {
            out_pairs.push(GcRelocationPair {
                base: loc,
                derived: loc,
            });
        }
    }
    Ok((0, 0))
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

/// Constructs an [`OlangError::PeImageParse`] diagnostic at byte `offset`.
///
/// # Arguments
/// * `offset` - Zero-based byte offset within the PE/COFF image where validation failed.
/// * `reason` - Explanation of the malformed header, magic, or section range.
///
/// # Returns
/// [`OlangError::PeImageParse`] error value.
fn pe_parse_err(offset: usize, reason: String) -> OlangError {
    OlangError::PeImageParse {
        artifact: String::from("pe-image"),
        offset,
        reason,
    }
}

/// Validated `PE32+` NT and COFF file header coordinates extracted from an in-memory PE image.
struct Pe32PlusHeaders<'a> {
    /// Number of `IMAGE_SECTION_HEADER` entries (`FileHeader.NumberOfSections`).
    num_sections: usize,
    /// Byte offset of the COFF symbol table (`0` if stripped).
    symtab_offset: usize,
    /// Number of 18-byte COFF symbol records (`FileHeader.NumberOfSymbols`).
    num_symbols: usize,
    /// Byte offset of `IMAGE_OPTIONAL_HEADER64` within the image.
    opt_offset: usize,
    /// Borrowed `IMAGE_OPTIONAL_HEADER64` slice (`len == SizeOfOptionalHeader`).
    opt_bytes: &'a [u8],
    /// Byte offset of the first 40-byte `IMAGE_SECTION_HEADER`.
    section_table_offset: usize,
}

/// Validates `IMAGE_DOS_HEADER` (`MZ` magic) and returns `e_lfanew` as a non-negative byte offset.
///
/// # Arguments
/// * `image_bytes` - Raw PE32+ image byte slice.
///
/// # Returns
/// Validated `PE\0\0` header offset (`e_lfanew`).
///
/// # Errors
/// Returns [`OlangError::PeImageParse`] if `image_bytes.len() < 64`, `e_magic != 0x5A4D`, or `e_lfanew < 0`.
fn parse_dos_lfanew(image_bytes: &[u8]) -> OlangResult<usize> {
    let Some(dos_hdr) = image_bytes.first_chunk::<64>() else {
        return Err(pe_parse_err(
            0,
            format!(
                "PE DOS header shorter than 64 bytes (len={})",
                image_bytes.len()
            ),
        ));
    };
    let &[m0, m1, .., l0, l1, l2, l3] = dos_hdr;
    let dos_magic = u16::from_le_bytes([m0, m1]);
    if dos_magic != 0x5A4D {
        return Err(pe_parse_err(
            0,
            format!("invalid DOS MZ magic 0x{dos_magic:04x}"),
        ));
    }
    let raw_lfanew = i32::from_le_bytes([l0, l1, l2, l3]);
    usize::try_from(raw_lfanew)
        .map_err(|_| pe_parse_err(0x3C, format!("negative e_lfanew {raw_lfanew}")))
}

/// Parses and validates `IMAGE_DOS_HEADER`, `PE\0\0` signature, COFF `FileHeader`, and `PE32+` `OptionalHeader`.
///
/// # Arguments
/// * `image_bytes` - Raw PE32+ image prefix or full mapped image slice.
///
/// # Returns
/// Validated [`Pe32PlusHeaders`].
///
/// # Errors
/// Returns [`OlangError::PeImageParse`] if DOS/PE/PE32+ magic words or header bounds are malformed.
fn parse_pe32_plus_headers(image_bytes: &[u8]) -> OlangResult<Pe32PlusHeaders<'_>> {
    let pe_offset = parse_dos_lfanew(image_bytes)?;
    let Some(nt_fixed) = image_bytes
        .get(pe_offset..)
        .and_then(<[u8]>::first_chunk::<24>)
    else {
        return Err(pe_parse_err(
            pe_offset,
            format!(
                "truncated PE NT/COFF header at offset {pe_offset} (len={})",
                image_bytes.len()
            ),
        ));
    };
    let &[
        p0,
        p1,
        p2,
        p3,
        _,
        _,
        ns0,
        ns1,
        _,
        _,
        _,
        _,
        st0,
        st1,
        st2,
        st3,
        nc0,
        nc1,
        nc2,
        nc3,
        oh0,
        oh1,
        _,
        _,
    ] = nt_fixed;
    if [p0, p1, p2, p3] != *b"PE\0\0" {
        return Err(pe_parse_err(
            pe_offset,
            format!(
                "invalid PE signature 0x{:08x}",
                u32::from_le_bytes([p0, p1, p2, p3])
            ),
        ));
    }
    let opt_offset = pe_offset.saturating_add(24);
    let opt_size = usize::from(u16::from_le_bytes([oh0, oh1]));
    let section_table_offset = opt_offset.saturating_add(opt_size);
    let Some(opt_bytes) = image_bytes.get(opt_offset..section_table_offset) else {
        return Err(pe_parse_err(
            opt_offset,
            format!(
                "PE OptionalHeader end {section_table_offset} exceeds image len {}",
                image_bytes.len()
            ),
        ));
    };
    let Some(&[om0, om1]) = opt_bytes.first_chunk::<2>() else {
        return Err(pe_parse_err(
            opt_offset,
            format!("PE OptionalHeader too small ({opt_size} bytes)"),
        ));
    };
    let opt_magic = u16::from_le_bytes([om0, om1]);
    if opt_magic != 0x020B {
        return Err(pe_parse_err(
            opt_offset,
            format!("unsupported PE OptionalHeader magic 0x{opt_magic:04x} (expected 0x020b)"),
        ));
    }
    Ok(Pe32PlusHeaders {
        num_sections: usize::from(u16::from_le_bytes([ns0, ns1])),
        symtab_offset: usize::try_from(u32::from_le_bytes([st0, st1, st2, st3])).unwrap_or(0),
        num_symbols: usize::try_from(u32::from_le_bytes([nc0, nc1, nc2, nc3])).unwrap_or(0),
        opt_offset,
        opt_bytes,
        section_table_offset,
    })
}

/// Reads `OptionalHeader.SizeOfImage` (`+56`) from a `PE32+` header page (`__ImageBase`).
///
/// # Arguments
/// * `header_bytes` - First `4096` (or more) bytes mapped at `__ImageBase`.
///
/// # Returns
/// Total mapped byte span (`SizeOfImage`) of the `PE32+` module.
///
/// # Errors
/// Returns [`OlangError::PeImageParse`] if `header_bytes` is not a valid `PE32+` header with `SizeOfImage`.
pub fn pe_mapped_size_of_image(header_bytes: &[u8]) -> OlangResult<usize> {
    let hdr = parse_pe32_plus_headers(header_bytes)?;
    let Some(&[s0, s1, s2, s3]) = hdr.opt_bytes.get(56..).and_then(<[u8]>::first_chunk::<4>) else {
        return Err(pe_parse_err(
            hdr.opt_offset,
            format!(
                "PE32+ OptionalHeader ({} bytes) lacks SizeOfImage at +56",
                hdr.opt_bytes.len()
            ),
        ));
    };
    Ok(usize::try_from(u32::from_le_bytes([s0, s1, s2, s3])).unwrap_or(0))
}

/// Resolves a COFF `/<decimal_offset>` long section name against the image's COFF string table.
///
/// # Arguments
/// * `image_bytes` - Complete PE/COFF image byte slice.
/// * `hdr` - Parsed [`Pe32PlusHeaders`].
/// * `sec_off` - Byte offset of the `IMAGE_SECTION_HEADER` being inspected.
/// * `decimal_digits` - ASCII digits following `'/'` in `IMAGE_SECTION_HEADER.Name`.
///
/// # Returns
/// NUL-trimmed section name byte slice from the COFF string table.
///
/// # Errors
/// Returns [`OlangError::PeImageParse`] if the decimal offset or COFF string table is malformed or truncated.
fn resolve_coff_long_section_name<'a>(
    image_bytes: &'a [u8],
    hdr: &Pe32PlusHeaders<'_>,
    sec_off: usize,
    decimal_digits: &[u8],
) -> OlangResult<&'a [u8]> {
    if decimal_digits.is_empty() {
        return Err(pe_parse_err(
            sec_off,
            String::from("empty COFF string-table offset after '/'"),
        ));
    }
    let mut str_ofs: usize = 0;
    for &digit in decimal_digits {
        if !digit.is_ascii_digit() {
            return Err(pe_parse_err(
                sec_off,
                String::from("non-decimal COFF string-table section name"),
            ));
        }
        str_ofs = str_ofs
            .saturating_mul(10)
            .saturating_add(usize::from(digit.saturating_sub(b'0')));
    }
    let strtab_base = hdr
        .symtab_offset
        .saturating_add(hdr.num_symbols.saturating_mul(18));
    let Some(&[sz0, sz1, sz2, sz3]) = image_bytes
        .get(strtab_base..)
        .and_then(<[u8]>::first_chunk::<4>)
    else {
        return Err(pe_parse_err(
            strtab_base,
            String::from("truncated COFF string-table 4-byte size header"),
        ));
    };
    let strtab_size = usize::try_from(u32::from_le_bytes([sz0, sz1, sz2, sz3])).unwrap_or(0);
    let strtab_end = strtab_base.saturating_add(strtab_size);
    let Some(strtab_slice) = image_bytes.get(strtab_base..strtab_end) else {
        return Err(pe_parse_err(
            strtab_base,
            format!(
                "COFF string table end {strtab_end} exceeds image len {}",
                image_bytes.len()
            ),
        ));
    };
    if str_ofs < 4 || str_ofs >= strtab_size {
        return Err(pe_parse_err(
            strtab_base,
            format!("COFF string-table offset {str_ofs} out of range 4..{strtab_size}"),
        ));
    }
    let tail = strtab_slice.get(str_ofs..).unwrap_or(&[]);
    let Some(nul_pos) = tail.iter().position(|&b| b == 0) else {
        return Err(pe_parse_err(
            strtab_base.saturating_add(str_ofs),
            String::from("unterminated COFF string-table section name"),
        ));
    };
    Ok(tail.get(..nul_pos).unwrap_or(&[]))
}

/// Locates the `.llvm_stackmaps` (or 8-byte truncated `.llvm_st`) section inside a `PE32+` image.
///
/// Validates `IMAGE_DOS_HEADER` (`MZ`), `e_lfanew`, `PE\0\0`, COFF `FileHeader` (including COFF
/// string-table `/<decimal_offset>` long section names when `PointerToSymbolTable != 0`),
/// `PE32+` `OptionalHeader`, and `IMAGE_SECTION_HEADER` virtual bounds.
///
/// # Arguments
/// * `image_bytes` - Mapped `PE32+` executable/DLL byte slice starting at `__ImageBase`.
///
/// # Returns
/// `Ok(Some((virtual_address, virtual_size)))` when `.llvm_stackmaps` / `.llvm_st` is present,
/// or `Ok(None)` when no `StackMap` section exists in the image.
///
/// # Errors
/// Returns [`OlangError::PeImageParse`] if DOS/PE/COFF headers, string-table references, or section bounds are invalid.
pub fn find_pe_stackmap_section(image_bytes: &[u8]) -> OlangResult<Option<(usize, usize)>> {
    let hdr = parse_pe32_plus_headers(image_bytes)?;
    let sec_table_end = hdr
        .section_table_offset
        .saturating_add(hdr.num_sections.saturating_mul(40));
    let Some(sec_table) = image_bytes.get(hdr.section_table_offset..sec_table_end) else {
        return Err(pe_parse_err(
            hdr.section_table_offset,
            format!(
                "truncated IMAGE_SECTION_HEADER table at {sec_table_end} (len={})",
                image_bytes.len()
            ),
        ));
    };
    for (idx, sec_hdr) in sec_table.as_chunks::<40>().0.iter().enumerate() {
        let sec_off = hdr
            .section_table_offset
            .saturating_add(idx.saturating_mul(40));
        let &[
            n0,
            n1,
            n2,
            n3,
            n4,
            n5,
            n6,
            n7,
            vs0,
            vs1,
            vs2,
            vs3,
            va0,
            va1,
            va2,
            va3,
            ..,
        ] = sec_hdr;
        let name_arr = [n0, n1, n2, n3, n4, n5, n6, n7];
        let trimmed_len = name_arr.iter().position(|&b| b == 0).unwrap_or(8);
        let raw_name = name_arr.get(..trimmed_len).unwrap_or(&[]);
        let is_stackmap = if raw_name == b".llvm_st" {
            true
        } else if hdr.symtab_offset != 0 && raw_name.first() == Some(&b'/') {
            let resolved = resolve_coff_long_section_name(
                image_bytes,
                &hdr,
                sec_off,
                raw_name.get(1..).unwrap_or(&[]),
            )?;
            resolved == b".llvm_stackmaps" || resolved == b".llvm_st"
        } else {
            false
        };
        if is_stackmap {
            let virtual_size =
                usize::try_from(u32::from_le_bytes([vs0, vs1, vs2, vs3])).unwrap_or(0);
            let virtual_address =
                usize::try_from(u32::from_le_bytes([va0, va1, va2, va3])).unwrap_or(0);
            let end_va = virtual_address.saturating_add(virtual_size);
            if end_va > image_bytes.len() {
                return Err(pe_parse_err(
                    sec_off,
                    format!(
                        "PE stackmap section [0x{virtual_address:x}..0x{end_va:x}) exceeds image len {}",
                        image_bytes.len()
                    ),
                ));
            }
            return Ok(Some((virtual_address, virtual_size)));
        }
    }
    Ok(None)
}

/// Runtime virtual-address interval and ASLR slide of a loaded executable or shared-object image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadedImageSlide {
    /// Inclusive runtime virtual start address of the image's executable/header mapping.
    pub runtime_start: usize,
    /// Exclusive runtime virtual end address of the image's executable/header mapping.
    pub runtime_end: usize,
    /// Signed ASLR virtual-memory slide applied by the OS dynamic loader (`runtime_vma - static_vma`).
    pub vm_slide: i64,
}

/// Resolves the ASLR `vm_slide` for `section_addr` across a table of [`LoadedImageSlide`] descriptors.
///
/// # Arguments
/// * `section_addr` - Runtime address of a `.llvm_stackmaps` section or symbol (`0` selects main image `0`).
/// * `images` - Slice of loaded module intervals (index `0` is the main executable image).
///
/// # Returns
/// Matching image's `vm_slide`, falling back to `images[0]` when `section_addr == 0`, or `0` when unmatched.
#[must_use]
pub fn resolve_slide_for_section_in_images(
    section_addr: usize,
    images: &[LoadedImageSlide],
) -> i64 {
    if section_addr == 0 {
        return images.first().map_or(0, |img| img.vm_slide);
    }
    images
        .iter()
        .find(|img| section_addr >= img.runtime_start && section_addr < img.runtime_end)
        .map_or(0, |img| img.vm_slide)
}

/// Determines whether `candidate_slide` must be added to `raw_fn_addr` from `.llvm_stackmaps`.
///
/// On PIE targets where the dynamic loader has already relocated 64-bit pointers inside `.llvm_stackmaps`,
/// `raw_fn_addr` already lies inside `text_bounds` and must NOT be double-slid (`returns 0`); when
/// `.llvm_stackmaps` carries unslid static link VMAs, `raw_fn_addr + candidate_slide` lands inside
/// `text_bounds` and `candidate_slide` is returned.
///
/// # Arguments
/// * `raw_fn_addr` - Raw `StkSizeRecord.function_addr` read from `.llvm_stackmaps`.
/// * `candidate_slide` - OS-reported ASLR VM slide for the containing image.
/// * `text_bounds` - Optional `(runtime_text_start, runtime_text_end)` of the containing image.
///
/// # Returns
/// Effective `vm_slide` to apply (`0` or `candidate_slide`).
#[must_use]
pub fn detect_needed_stackmap_slide(
    raw_fn_addr: u64,
    candidate_slide: i64,
    text_bounds: Option<(u64, u64)>,
) -> i64 {
    if candidate_slide == 0 || raw_fn_addr == 0 {
        return 0;
    }
    let Some((lo, hi)) = text_bounds else {
        return candidate_slide;
    };
    if raw_fn_addr >= lo && raw_fn_addr < hi {
        return 0;
    }
    if raw_fn_addr
        .checked_add_signed(candidate_slide)
        .is_some_and(|slid| slid >= lo && slid < hi)
    {
        candidate_slide
    } else {
        0
    }
}

/// Peeks the first `StkSizeRecord.function_addr` from a raw LLVM `StackMap` v3 byte slice if present.
///
/// # Arguments
/// * `bytes` - Raw `.llvm_stackmaps` / `__llvm_stackmaps` byte slice.
///
/// # Returns
/// `Some(raw_fn_addr)` when `bytes` begins with a v3 header having `num_functions >= 1`, else `None`.
#[must_use]
pub fn peek_first_stackmap_function_addr(bytes: &[u8]) -> Option<u64> {
    let &[
        ver,
        _,
        _,
        _,
        f0,
        f1,
        f2,
        f3,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        a0,
        a1,
        a2,
        a3,
        a4,
        a5,
        a6,
        a7,
    ] = bytes.first_chunk::<24>()?;
    if ver != LLVM_STACKMAP_VERSION_V3 || u32::from_le_bytes([f0, f1, f2, f3]) == 0 {
        return None;
    }
    Some(u64::from_le_bytes([a0, a1, a2, a3, a4, a5, a6, a7]))
}

/// Parses the slid `[text_start, text_end)` virtual bounds of `__TEXT` (`LC_SEGMENT_64 = 0x19`)
/// from a 64-bit Mach-O header byte slice (`MH_MAGIC_64 = 0xFEED_FACF`).
///
/// # Arguments
/// * `hdr_bytes` - Mapped Mach-O header + load-command prefix slice (typically `4096` bytes).
/// * `vm_slide` - Signed ASLR VM slide reported by `dyld` for this image.
///
/// # Returns
/// `Some((runtime_text_start, runtime_text_end))` on a valid 64-bit Mach-O `__TEXT` segment, else `None`.
#[must_use]
pub fn parse_macho64_text_bounds(hdr_bytes: &[u8], vm_slide: i64) -> Option<(u64, u64)> {
    let (ncmds, cmds_end) = parse_macho64_header_counts(hdr_bytes)?;
    let mut off = 32_usize;
    for _ in 0..ncmds {
        let &[c0, c1, c2, c3, z0, z1, z2, z3] = hdr_bytes
            .get(off..cmds_end)
            .and_then(<[u8]>::first_chunk::<8>)?;
        let cmd = u32::from_le_bytes([c0, c1, c2, c3]);
        let cmdsize = usize::try_from(u32::from_le_bytes([z0, z1, z2, z3])).unwrap_or(0);
        if cmdsize < 8 {
            return None;
        }
        let next_off = off.saturating_add(cmdsize);
        if cmd == 0x19
            && let Some(seg) = hdr_bytes.get(off..next_off)
            && let Some(seg_fixed) = seg.first_chunk::<40>()
        {
            let &[
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                sn0,
                sn1,
                sn2,
                sn3,
                sn4,
                sn5,
                sn6,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                v0,
                v1,
                v2,
                v3,
                v4,
                v5,
                v6,
                v7,
                l0,
                l1,
                l2,
                l3,
                l4,
                l5,
                l6,
                l7,
            ] = seg_fixed;
            if [sn0, sn1, sn2, sn3, sn4, sn5, sn6] == *b"__TEXT\0" {
                let vmaddr = u64::from_le_bytes([v0, v1, v2, v3, v4, v5, v6, v7]);
                let vmsize = u64::from_le_bytes([l0, l1, l2, l3, l4, l5, l6, l7]);
                let start = vmaddr.checked_add_signed(vm_slide)?;
                let end = start.checked_add(vmsize)?;
                return (end > start).then_some((start, end));
            }
        }
        off = next_off;
    }
    None
}

/// Discovered slid runtime bounds of `__TEXT`, `__TEXT,__unwind_info`, and `__TEXT,__eh_frame` in a 64-bit Mach-O image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Macho64UnwindSections {
    /// Inclusive-exclusive slid runtime `(text_start, text_end)` virtual bounds of `__TEXT`.
    pub text_bounds: (u64, u64),
    /// Optional slid `(runtime_addr, byte_len)` of `__TEXT,__unwind_info`.
    pub unwind_info: Option<(usize, usize)>,
    /// Optional slid `(runtime_addr, byte_len)` of `__TEXT,__eh_frame`.
    pub eh_frame: Option<(usize, usize)>,
}

/// Parses `__TEXT` bounds and `__unwind_info` / `__eh_frame` runtime section ranges from a 64-bit Mach-O header.
///
/// # Arguments
/// * `hdr_bytes` - Mapped `mach_header_64` + load-command byte slice.
/// * `vm_slide` - Signed ASLR VM slide reported by `dyld` for this image.
///
/// # Returns
/// `Some(Macho64UnwindSections)` when `hdr_bytes` carries a valid `__TEXT` `LC_SEGMENT_64`, else `None`.
#[must_use]
pub fn parse_macho64_unwind_sections(
    hdr_bytes: &[u8],
    vm_slide: i64,
) -> Option<Macho64UnwindSections> {
    let (ncmds, cmds_end) = parse_macho64_header_counts(hdr_bytes)?;
    let mut off = 32_usize;
    for _ in 0..ncmds {
        let &[c0, c1, c2, c3, z0, z1, z2, z3] = hdr_bytes
            .get(off..cmds_end)
            .and_then(<[u8]>::first_chunk::<8>)?;
        let cmd = u32::from_le_bytes([c0, c1, c2, c3]);
        let cmdsize = usize::try_from(u32::from_le_bytes([z0, z1, z2, z3])).unwrap_or(0);
        if cmdsize < 8 {
            return None;
        }
        let next_off = off.saturating_add(cmdsize);
        if cmd == 0x19
            && let Some(seg) = hdr_bytes.get(off..next_off)
            && let Some(parsed) = decode_macho64_text_unwind_cmd(seg, vm_slide)
        {
            return Some(parsed);
        }
        off = next_off;
    }
    None
}

/// Decodes a single 64-bit Mach-O `LC_SEGMENT_64` load command if its segment name is `"__TEXT"`.
///
/// # Arguments
/// * `seg` - Raw `LC_SEGMENT_64` byte slice (`>= 72` bytes for a valid segment header).
/// * `vm_slide` - Signed ASLR VM slide.
///
/// # Returns
/// `Some(Macho64UnwindSections)` when `seg` is a valid `"__TEXT"` segment, else `None`.
fn decode_macho64_text_unwind_cmd(seg: &[u8], vm_slide: i64) -> Option<Macho64UnwindSections> {
    if seg.len() < 72 || seg.get(8..15) != Some(b"__TEXT\0") {
        return None;
    }
    let vmaddr = seg
        .get(24..32)
        .and_then(<[u8]>::first_chunk::<8>)
        .copied()
        .map_or(0, u64::from_le_bytes);
    let vmsize = seg
        .get(32..40)
        .and_then(<[u8]>::first_chunk::<8>)
        .copied()
        .map_or(0, u64::from_le_bytes);
    let nsects = seg
        .get(64..68)
        .and_then(<[u8]>::first_chunk::<4>)
        .copied()
        .map_or(0, |b| usize::try_from(u32::from_le_bytes(b)).unwrap_or(0));
    let text_start = vmaddr.checked_add_signed(vm_slide)?;
    let text_end = text_start.checked_add(vmsize)?;
    if text_end <= text_start {
        return None;
    }
    let sects_bytes = seg.get(72..72_usize.saturating_add(nsects.saturating_mul(80)))?;
    let mut unwind_info = None;
    let mut eh_frame = None;
    for shdr in sects_bytes.as_chunks::<80>().0 {
        let sname = shdr.get(..16).unwrap_or(&[]);
        let saddr_raw = shdr
            .get(32..40)
            .and_then(<[u8]>::first_chunk::<8>)
            .copied()
            .map_or(0, u64::from_le_bytes);
        let ssize_raw = shdr
            .get(40..48)
            .and_then(<[u8]>::first_chunk::<8>)
            .copied()
            .map_or(0, u64::from_le_bytes);
        if ssize_raw > 0
            && let Some(slid) = saddr_raw.checked_add_signed(vm_slide)
        {
            let addr_u = usize::try_from(slid).unwrap_or(usize::MAX);
            let size_u = usize::try_from(ssize_raw).unwrap_or(usize::MAX);
            if sname == b"__unwind_info\0\0\0" {
                unwind_info = Some((addr_u, size_u));
            } else if sname == b"__eh_frame\0\0\0\0\0\0" {
                eh_frame = Some((addr_u, size_u));
            }
        }
    }
    Some(Macho64UnwindSections {
        text_bounds: (text_start, text_end),
        unwind_info,
        eh_frame,
    })
}

/// Validates a 32-byte `mach_header_64` prefix (`MH_MAGIC_64 = 0xFEED_FACF`) and returns `(ncmds, cmds_end)`.
///
/// # Arguments
/// * `hdr_bytes` - Mapped Mach-O header + load-command prefix slice.
///
/// # Returns
/// `Some((ncmds, cmds_end))` when `hdr_bytes` starts with `MH_MAGIC_64`, else `None`.
fn parse_macho64_header_counts(hdr_bytes: &[u8]) -> Option<(usize, usize)> {
    let &[
        m0,
        m1,
        m2,
        m3,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        n0,
        n1,
        n2,
        n3,
        s0,
        s1,
        s2,
        s3,
        ..,
    ] = hdr_bytes.first_chunk::<32>()?;
    if u32::from_le_bytes([m0, m1, m2, m3]) != 0xFEED_FACF {
        return None;
    }
    let ncmds = usize::try_from(u32::from_le_bytes([n0, n1, n2, n3])).unwrap_or(0);
    let sizeofcmds = usize::try_from(u32::from_le_bytes([s0, s1, s2, s3])).unwrap_or(0);
    let cmds_end = 32_usize.saturating_add(sizeofcmds).min(hdr_bytes.len());
    Some((ncmds, cmds_end))
}

/// Queries `(vm_slide, text_bounds)` for `target_addr` across a slice of Mach-O `(header, vm_slide)` entries.
///
/// # Arguments
/// * `target_addr` - Runtime address inside the target image (`0` selects the first valid image).
/// * `images` - Loaded Mach-O image entries `Option<(header_slice, vm_slide)>`.
///
/// # Returns
/// Pair `(vm_slide, Some((text_start, text_end)))` for the matching or main image, or `(0, None)`.
#[must_use]
pub fn query_macho_image_slide_with(
    target_addr: usize,
    images: &[Option<(&[u8], i64)>],
) -> (i64, Option<(u64, u64)>) {
    let target_u64 = u64::try_from(target_addr).unwrap_or(0);
    let mut fallback: Option<(i64, (u64, u64))> = None;
    for entry in images {
        if let Some((hdr_slice, slide)) = *entry
            && let Some((lo, hi)) = parse_macho64_text_bounds(hdr_slice, slide)
        {
            if fallback.is_none() {
                fallback = Some((slide, (lo, hi)));
            }
            if target_u64 >= lo && target_u64 < hi {
                return (slide, Some((lo, hi)));
            }
        }
    }
    fallback.map_or((0, None), |(slide, bounds)| (slide, Some(bounds)))
}

/// Evaluates one ELF `dl_phdr_info` module's `(p_type, p_vaddr, p_memsz)` program headers for ASLR slide lookup.
///
/// Updates `fallback` with the first valid `PT_LOAD` module bounds and returns `Some((vm_slide, (seg_lo, seg_hi)))`
/// when `target_addr` lies inside `[seg_lo .. seg_hi)`.
///
/// # Arguments
/// * `base_addr` - `dlpi_addr` load base of the ELF module.
/// * `phdr_segments` - Slice of `(p_type, p_vaddr, p_memsz)` program header triples.
/// * `pt_load_tag` - Platform `PT_LOAD` segment type constant (`1`).
/// * `target_addr` - Runtime virtual address being queried (`0` selects `fallback`).
/// * `fallback` - Mutable slot storing the primary executable module's `(slide, bounds)`.
///
/// # Returns
/// `Some((vm_slide, (seg_lo, seg_hi)))` if `target_addr` lies within this module's `PT_LOAD` span, else `None`.
#[must_use]
pub fn accumulate_elf_image_slide_step(
    base_addr: u64,
    phdr_segments: &[(u32, u64, u64)],
    pt_load_tag: u32,
    target_addr: u64,
    fallback: &mut Option<(i64, (u64, u64))>,
) -> Option<(i64, (u64, u64))> {
    let slide = base_addr.cast_signed();
    let mut seg_lo = u64::MAX;
    let mut seg_hi = 0_u64;
    for &(p_type, p_vaddr, p_memsz) in phdr_segments {
        if p_type == pt_load_tag && p_memsz > 0 {
            let lo = base_addr.wrapping_add(p_vaddr);
            let hi = lo.saturating_add(p_memsz);
            seg_lo = seg_lo.min(lo);
            seg_hi = seg_hi.max(hi);
        }
    }
    if seg_lo < seg_hi {
        if fallback.is_none() {
            *fallback = Some((slide, (seg_lo, seg_hi)));
        }
        if target_addr >= seg_lo && target_addr < seg_hi {
            return Some((slide, (seg_lo, seg_hi)));
        }
    }
    None
}

/// Queries the host OS dynamic loader (`dyld` on Apple Darwin, `dl_iterate_phdr` on ELF) for the
/// ASLR `vm_slide` and runtime executable segment bounds containing `target_addr`.
///
/// # Arguments
/// * `target_addr` - Runtime address inside the target binary (`0` queries the primary executable image).
///
/// # Returns
/// Pair `(vm_slide, optional_runtime_text_bounds)`.
#[must_use]
pub fn query_host_image_slide_for_addr(target_addr: usize) -> (i64, Option<(u64, u64)>) {
    #[cfg(target_vendor = "apple")]
    {
        unsafe extern "C" {
            fn _dyld_image_count() -> u32;
            fn _dyld_get_image_header(image_index: u32) -> *const u8;
            fn _dyld_get_image_vmaddr_slide(image_index: u32) -> isize;
        }
        // SAFETY: `dyld` image count and header/slide accessors are read-only process metadata queries.
        let count = unsafe { _dyld_image_count() };
        let mut images = Vec::with_capacity(usize::try_from(count).unwrap_or(0));
        for idx in 0..count {
            // SAFETY: `idx < count` yields a mapped `mach_header_64` page or `NULL`.
            let hdr_ptr = unsafe { _dyld_get_image_header(idx) };
            let entry = (!hdr_ptr.is_null()).then(|| {
                // SAFETY: Every mapped Mach-O image header resides at the start of at least one 4 KiB page.
                let hdr_page = unsafe { core::slice::from_raw_parts(hdr_ptr, 4096) };
                // SAFETY: `idx < count` is valid for `_dyld_get_image_vmaddr_slide`.
                let vm_delta =
                    i64::try_from(unsafe { _dyld_get_image_vmaddr_slide(idx) }).unwrap_or(0);
                (hdr_page, vm_delta)
            });
            images.push(entry);
        }
        query_macho_image_slide_with(target_addr, &images)
    }
    #[cfg(all(unix, not(target_vendor = "apple")))]
    {
        #[repr(C)]
        struct ElfSlideQuery {
            /// Target virtual address being located.
            target: u64,
            /// Exact containing module `(vm_slide, (seg_lo, seg_hi))`.
            matched: Option<(i64, (u64, u64))>,
            /// Primary executable module `(vm_slide, (seg_lo, seg_hi))`.
            fallback: Option<(i64, (u64, u64))>,
        }
        /// `dl_iterate_phdr` callback forwarding each loaded ELF module's `PT_LOAD` headers to [`accumulate_elf_image_slide_step`].
        ///
        /// # Arguments
        /// * `info` - Non-null `libc::dl_phdr_info` pointer supplied by `dl_iterate_phdr`.
        /// * `_size` - Size of `*info` in bytes.
        /// * `data` - Non-null `*mut ElfSlideQuery` accumulator pointer.
        ///
        /// # Returns
        /// `1` once `q.target` matches a module, else `0` to continue scanning.
        unsafe extern "C" fn visit_phdr(
            info: *mut libc::dl_phdr_info,
            _size: libc::size_t,
            data: *mut libc::c_void,
        ) -> libc::c_int {
            // SAFETY: `dl_iterate_phdr` passes valid non-null `info` and `ElfSlideQuery` pointers.
            let (inf, q) = unsafe { (&*info, &mut *data.cast::<ElfSlideQuery>()) };
            let safe_ptr = core::ptr::NonNull::new(inf.dlpi_phdr.cast_mut()).map_or(
                core::ptr::NonNull::<libc::Elf64_Phdr>::dangling()
                    .as_ptr()
                    .cast_const(),
                |nn| nn.as_ptr().cast_const(),
            );
            // SAFETY: `safe_ptr` is aligned and points to `dlpi_phnum` `Elf64_Phdr` entries.
            let phdrs =
                unsafe { core::slice::from_raw_parts(safe_ptr, usize::from(inf.dlpi_phnum)) };
            let triples: Vec<(u32, u64, u64)> = phdrs
                .iter()
                .map(|ph| (ph.p_type, ph.p_vaddr, ph.p_memsz))
                .collect();
            q.matched = accumulate_elf_image_slide_step(
                inf.dlpi_addr,
                &triples,
                libc::PT_LOAD,
                q.target,
                &mut q.fallback,
            );
            i32::from(q.matched.is_some())
        }
        let mut query = ElfSlideQuery {
            target: u64::try_from(target_addr).unwrap_or(0),
            matched: None,
            fallback: None,
        };
        // SAFETY: `visit_phdr` inspects read-only ELF program headers synchronously.
        unsafe {
            let _ =
                libc::dl_iterate_phdr(Some(visit_phdr), (&raw mut query).cast::<libc::c_void>());
        }
        query
            .matched
            .or(query.fallback)
            .map_or((0, None), |(s, b)| (s, Some(b)))
    }
    #[cfg(not(unix))]
    {
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
        let _ = target_addr;
        (0, None)
    }
}
