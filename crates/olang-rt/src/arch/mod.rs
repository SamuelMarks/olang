// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Native and WebAssembly machine-context and fiber trampolines.
//!
//! Provides [`MachineContext`](crate::arch::MachineContext), portable stack-frame initializer calculators across all 5 Tier-1
//! native ABIs (`aarch64`, `x86_64` `SysV`/`Win64`, `riscv64gc` `LP64D`, `s390x` `ELF`, and `ppc64le` `ELFv2`,
//! including Windows `NT_TIB` / `TEB` stack bounds), non-local C/Wasm exception catch/unwind
//! (`arch_try_call` / `arch_restore_context`), WebAssembly [`wasm_fiber`](crate::arch::wasm_fiber) schedulers, and
//! [`HostFiberArchPort`](crate::arch::HostFiberArchPort).

/// WebAssembly Asyncify and `WasmFX` algebraic effect fiber schedulers.
pub mod wasm_fiber;

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

use olang_error::{OlangError, OlangResult};

use crate::frametable::StackMapArch;
use crate::ports::{FiberArchPort, FiberEntryFn, StackContextId};

/// Minimum valid fiber stack buffer size in bytes (`2,048` bytes = `2 KiB` = `256` 64-bit words).
pub const MIN_FIBER_STACK_BYTES: usize = 2048;

/// Fixed 64-bit word capacity of [`MachineContext`] (`44` words = `352` bytes, 16-byte aligned).
pub const MACHINE_CONTEXT_WORDS: usize = 44;

/// 16-byte-aligned callee-saved register, stack/PC, TOC, and `NT_TIB` snapshot (`44` words = `352` bytes).
///
/// Layout on `aarch64` POSIX (`22` active words inside `words[0..22]`):
/// - `words[0..12]`: `x19..x30` (`x29 = fp`, `x30 = lr`)
/// - `words[12..20]`: `d8..d15` (callee-saved SIMD low 64-bit lanes)
/// - `words[20]`: `sp`
/// - `words[21]`: resumption `pc`
///
/// Layout on `aarch64` Windows (`words[0..22]` plus `words[30..33]`, keeping `x18` untouched as `TEB`):
/// - `words[0..12]`: `x19..x30`, `words[12..20]`: `d8..d15`, `words[20]`: `sp`, `words[21]`: `pc`
/// - `words[30]`: `NT_TIB.StackBase` (`[x18, #0x08]`)
/// - `words[31]`: `NT_TIB.StackLimit` (`[x18, #0x10]`)
/// - `words[32]`: `TEB.DeallocationStack` (`[x18, #0x1478]`)
///
/// Layout on `x86_64` `SysV` (`8` active words inside `words[0..8]`):
/// - `words[0..6]`: `rbx, rbp, r12, r13, r14, r15`
/// - `words[6]`: `rsp`, `words[7]`: resumption `rip`
///
/// Layout on `x86_64` Microsoft `Win64` (`33` active words inside `words[0..33]`):
/// - `words[0..8]`: `rbx, rbp, rdi, rsi, r12, r13, r14, r15`
/// - `words[8]`: `rsp`, `words[9]`: resumption `rip`
/// - `words[10..30]`: `xmm6..xmm15` (`10` 128-bit SIMD registers = `20` `u64` words at 16-byte-aligned offset `80`)
/// - `words[30..33]`: `NT_TIB` `[StackBase, StackLimit, DeallocationStack]`
///
/// Layout on `riscv64` `LP64D` psABI (`27` active words inside `words[0..27]`):
/// - `words[0]`: `ra` (`x1`), `words[1]`: `sp` (`x2`), `words[2..14]`: `s0..s11` (`s0 = fp`)
/// - `words[14..26]`: `fs0..fs11`, `words[26]`: resumption `pc`
///
/// Layout on `s390x` ELF z/Architecture ABI (`19` active words inside `words[0..19]`, `160`-byte save-area bias):
/// - `words[0..10]`: `%r6..%r15` (`%r11 = fp`, `%r14 = ra`, `%r15 = sp`)
/// - `words[10..18]`: `%f8..%f15`, `words[18]`: resumption `pc`
///
/// Layout on `powerpc64le` `ELFv2` ABI (`41` active words inside `words[0..41]`, `32`-byte minimum frame):
/// - `words[0]`: `r1` (`sp`), `words[1]`: `r2` (`TOC`), `words[2..20]`: `r14..r31` (`r31 = fp`)
/// - `words[20..38]`: `f14..f31`, `words[38]`: `lr`, `words[39]`: `cr`, `words[40]`: resumption `pc`
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MachineContext {
    /// Fixed 44-word (`352`-byte) register, TOC, and `NT_TIB` save area.
    pub words: [u64; MACHINE_CONTEXT_WORDS],
}

impl Default for MachineContext {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl MachineContext {
    /// Creates an all-zero [`MachineContext`].
    ///
    /// # Returns
    /// Zero-initialized [`MachineContext`].
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            words: [0_u64; MACHINE_CONTEXT_WORDS],
        }
    }

    /// Initializes a portable `aarch64` (`AAPCS64` Mach-O/ELF) [`MachineContext`] for a new fiber stack.
    ///
    /// Places `entry_addr` in `x19` (`words[0]`), `arg_word` in `x20` (`words[1]`), zeroes `x29`/`x30`,
    /// sets `sp` (`words[20]`) to the 16-byte-aligned top of `[stack_base_addr, +stack_byte_len)`,
    /// and sets `pc` (`words[21]`) to `trampoline_pc`.
    ///
    /// # Arguments
    /// * `stack_base_addr` - 16-byte-aligned low address of the stack buffer.
    /// * `stack_byte_len` - Stack capacity in bytes (`>= MIN_FIBER_STACK_BYTES`, multiple of `16`).
    /// * `trampoline_pc` - Address of the `aarch64` entry trampoline.
    /// * `entry_addr` - Address of the [`FiberEntryFn`] stored in `x19`.
    /// * `arg_word` - Opaque `usize` argument stored in `x20`.
    ///
    /// # Returns
    /// Configured `aarch64` [`MachineContext`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if stack bounds are null, misaligned, too small, or overflow.
    pub fn init_aarch64_layout(
        stack_base_addr: usize,
        stack_byte_len: usize,
        trampoline_pc: u64,
        entry_addr: u64,
        arg_word: u64,
    ) -> OlangResult<Self> {
        let top_addr = validate_stack_bounds(stack_base_addr, stack_byte_len)?;
        let sp_u64 = u64::try_from(top_addr & !15_usize).unwrap_or(0);
        let mut words = [0_u64; MACHINE_CONTEXT_WORDS];
        let [
            w0,
            w1,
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
            _,
            _,
            _,
            _,
            _,
            _,
            w20,
            w21,
            ..,
        ] = &mut words;
        *w0 = entry_addr;
        *w1 = arg_word;
        *w20 = sp_u64;
        *w21 = trampoline_pc;
        Ok(Self { words })
    }

    /// Initializes a portable `x86_64` (System V AMD64) [`MachineContext`] for a new fiber stack.
    ///
    /// Places `entry_addr` in `r12` (`words[2]`), `arg_word` in `r13` (`words[3]`), zeroes `rbp` (`words[1]`),
    /// sets `rsp` (`words[6]`) to `(top & !15) - 8` (16-byte `SysV` call-entry alignment),
    /// and sets `rip` (`words[7]`) to `trampoline_pc`.
    ///
    /// # Arguments
    /// * `stack_base_addr` - 16-byte-aligned low address of the stack buffer.
    /// * `stack_byte_len` - Stack capacity in bytes (`>= MIN_FIBER_STACK_BYTES`, multiple of `16`).
    /// * `trampoline_pc` - Address of the `x86_64` entry trampoline.
    /// * `entry_addr` - Address of the [`FiberEntryFn`] stored in `r12`.
    /// * `arg_word` - Opaque `usize` argument stored in `r13`.
    ///
    /// # Returns
    /// Configured `x86_64` `SysV` [`MachineContext`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if stack bounds are null, misaligned, too small, or overflow.
    pub fn init_x86_64_layout(
        stack_base_addr: usize,
        stack_byte_len: usize,
        trampoline_pc: u64,
        entry_addr: u64,
        arg_word: u64,
    ) -> OlangResult<Self> {
        let top_addr = validate_stack_bounds(stack_base_addr, stack_byte_len)?;
        let sp_sysv = (top_addr & !15_usize).saturating_sub(8);
        let sp_u64 = u64::try_from(sp_sysv).unwrap_or(0);
        let mut words = [0_u64; MACHINE_CONTEXT_WORDS];
        let [_, _, w2, w3, _, _, w6, w7, ..] = &mut words;
        *w2 = entry_addr;
        *w3 = arg_word;
        *w6 = sp_u64;
        *w7 = trampoline_pc;
        Ok(Self { words })
    }

    /// Initializes a portable `x86_64` Microsoft `Win64` [`MachineContext`] including `NT_TIB` stack bounds.
    ///
    /// Places `entry_addr` in `r12` (`words[4]`), `arg_word` in `r13` (`words[5]`), sets `rsp` (`words[8]`)
    /// to `(top & !15) - 40` (32-byte `Win64` shadow space + 8-byte return slot), sets `rip` (`words[9]`)
    /// to `trampoline_pc`, and populates `NT_TIB` `[StackBase, StackLimit, DeallocationStack]` in `words[30..=32]`.
    ///
    /// # Arguments
    /// * `stack_base_addr` - 16-byte-aligned allocation base address (`DeallocationStack`).
    /// * `stack_guard_bytes` - 16-byte-aligned leading guard byte size (`StackLimit = stack_base_addr + stack_guard_bytes`).
    /// * `stack_byte_len` - Total reserved byte length (`usable >= MIN_FIBER_STACK_BYTES`, multiple of `16`).
    /// * `trampoline_pc` - Address of the `Win64` fiber entry trampoline.
    /// * `entry_addr` - Address of the [`FiberEntryFn`] stored in `r12`.
    /// * `arg_word` - Opaque `usize` argument stored in `r13` (moved to `rcx` by trampoline).
    ///
    /// # Returns
    /// Configured `x86_64` `Win64` [`MachineContext`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if stack or guard bounds are null, misaligned, too small, or overflow.
    pub fn init_x86_64_win64_layout(
        stack_base_addr: usize,
        stack_guard_bytes: usize,
        stack_byte_len: usize,
        trampoline_pc: u64,
        entry_addr: u64,
        arg_word: u64,
    ) -> OlangResult<Self> {
        let (top_addr, stack_limit) =
            validate_win_stack_bounds(stack_base_addr, stack_guard_bytes, stack_byte_len)?;
        let top_aligned = top_addr & !15_usize;
        let sp_win64 = top_aligned.saturating_sub(40);
        let mut words = [0_u64; MACHINE_CONTEXT_WORDS];
        for (idx, val) in [
            (4_usize, entry_addr),
            (5, arg_word),
            (8, u64::try_from(sp_win64).unwrap_or(0)),
            (9, trampoline_pc),
            (30, u64::try_from(top_aligned).unwrap_or(0)),
            (31, u64::try_from(stack_limit).unwrap_or(0)),
            (32, u64::try_from(stack_base_addr).unwrap_or(0)),
        ] {
            let _ = words.get_mut(idx).map(|slot| *slot = val);
        }
        Ok(Self { words })
    }

    /// Initializes a portable `aarch64` Windows `ARM64` [`MachineContext`] including `NT_TIB` stack bounds.
    ///
    /// Places `entry_addr` in `x19` (`words[0]`), `arg_word` in `x20` (`words[1]`), sets `sp` (`words[20]`)
    /// to `top & !15`, sets `pc` (`words[21]`) to `trampoline_pc`, and populates `NT_TIB`
    /// `[StackBase, StackLimit, DeallocationStack]` in `words[30..=32]` while leaving `x18` untouched.
    ///
    /// # Arguments
    /// * `stack_base_addr` - 16-byte-aligned allocation base address (`DeallocationStack`).
    /// * `stack_guard_bytes` - 16-byte-aligned leading guard byte size (`StackLimit = stack_base_addr + stack_guard_bytes`).
    /// * `stack_byte_len` - Total reserved byte length (`usable >= MIN_FIBER_STACK_BYTES`, multiple of `16`).
    /// * `trampoline_pc` - Address of the `aarch64` fiber entry trampoline.
    /// * `entry_addr` - Address of the [`FiberEntryFn`] stored in `x19`.
    /// * `arg_word` - Opaque `usize` argument stored in `x20`.
    ///
    /// # Returns
    /// Configured `aarch64` Windows [`MachineContext`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if stack or guard bounds are null, misaligned, too small, or overflow.
    pub fn init_aarch64_win_layout(
        stack_base_addr: usize,
        stack_guard_bytes: usize,
        stack_byte_len: usize,
        trampoline_pc: u64,
        entry_addr: u64,
        arg_word: u64,
    ) -> OlangResult<Self> {
        let (top_addr, stack_limit) =
            validate_win_stack_bounds(stack_base_addr, stack_guard_bytes, stack_byte_len)?;
        let top_aligned = top_addr & !15_usize;
        let mut words = [0_u64; MACHINE_CONTEXT_WORDS];
        for (idx, val) in [
            (0_usize, entry_addr),
            (1, arg_word),
            (20, u64::try_from(top_aligned).unwrap_or(0)),
            (21, trampoline_pc),
            (30, u64::try_from(top_aligned).unwrap_or(0)),
            (31, u64::try_from(stack_limit).unwrap_or(0)),
            (32, u64::try_from(stack_base_addr).unwrap_or(0)),
        ] {
            let _ = words.get_mut(idx).map(|slot| *slot = val);
        }
        Ok(Self { words })
    }

    /// Constructs a [`MachineContext`] populated with `(pc, sp, fp, lr)` for `arch`.
    ///
    /// # Arguments
    /// * `arch` - Target [`StackMapArch`] governing word slot offsets.
    /// * `pc` - Program counter word.
    /// * `sp` - Stack pointer address.
    /// * `fp` - Frame pointer address.
    /// * `lr` - Link register / return address word.
    ///
    /// # Returns
    /// Initialized [`MachineContext`].
    #[must_use]
    pub fn from_pc_sp_fp_lr_for_arch(
        arch: StackMapArch,
        pc: u64,
        sp: usize,
        fp: usize,
        lr: u64,
    ) -> Self {
        let sp_u64 = u64::try_from(sp).unwrap_or(0);
        let fp_u64 = u64::try_from(fp).unwrap_or(0);
        let mut words = [0_u64; MACHINE_CONTEXT_WORDS];
        match arch {
            StackMapArch::Aarch64 => {
                let _ = words.get_mut(10).map(|w| *w = fp_u64);
                let _ = words.get_mut(11).map(|w| *w = lr);
                let _ = words.get_mut(20).map(|w| *w = sp_u64);
                let _ = words.get_mut(21).map(|w| *w = pc);
            }
            StackMapArch::X86_64 => {
                let _ = words.get_mut(1).map(|w| *w = fp_u64);
                let _ = words.get_mut(6).map(|w| *w = sp_u64);
                let _ = words.get_mut(7).map(|w| *w = pc);
            }
            StackMapArch::X86_64Win64 => {
                let _ = words.get_mut(1).map(|w| *w = fp_u64);
                let _ = words.get_mut(8).map(|w| *w = sp_u64);
                let _ = words.get_mut(9).map(|w| *w = pc);
            }
            StackMapArch::Riscv64 => {
                let _ = words.get_mut(0).map(|w| *w = lr);
                let _ = words.get_mut(1).map(|w| *w = sp_u64);
                let _ = words.get_mut(2).map(|w| *w = fp_u64);
                let _ = words.get_mut(26).map(|w| *w = pc);
            }
            StackMapArch::S390x => {
                let _ = words.get_mut(5).map(|w| *w = fp_u64);
                let _ = words.get_mut(8).map(|w| *w = lr);
                let _ = words.get_mut(9).map(|w| *w = sp_u64);
                let _ = words.get_mut(18).map(|w| *w = pc);
            }
            StackMapArch::Ppc64le => {
                let _ = words.get_mut(0).map(|w| *w = sp_u64);
                let _ = words.get_mut(19).map(|w| *w = fp_u64);
                let _ = words.get_mut(38).map(|w| *w = lr);
                let _ = words.get_mut(40).map(|w| *w = pc);
            }
            StackMapArch::Wasm32 | StackMapArch::Wasm64 => {}
        }
        Self { words }
    }

    /// Initializes a portable `riscv64` (`riscv64gc` `LP64D` psABI) [`MachineContext`] for a new fiber stack.
    ///
    /// Zeroes `ra` (`words[0]`) and `s0`/`fp` (`words[2]`), sets `sp` (`words[1]`) to `top & !15`,
    /// places `entry_addr` in `s1` (`words[3]`) and `arg_word` in `s2` (`words[4]`), zeroes `fs0..fs11`
    /// (`words[14..26]`), and sets `pc` (`words[26]`) to `trampoline_pc`.
    ///
    /// # Arguments
    /// * `stack_base_addr` - 16-byte-aligned low address of the stack buffer.
    /// * `stack_byte_len` - Stack capacity in bytes (`>= MIN_FIBER_STACK_BYTES`, multiple of `16`).
    /// * `trampoline_pc` - Address of the `riscv64` entry trampoline.
    /// * `entry_addr` - Address of the [`FiberEntryFn`] stored in `s1`.
    /// * `arg_word` - Opaque `usize` argument stored in `s2` (moved to `a0` by trampoline).
    ///
    /// # Returns
    /// Configured `riscv64` [`MachineContext`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if stack bounds are null, misaligned, too small, or overflow.
    pub fn init_riscv64_layout(
        stack_base_addr: usize,
        stack_byte_len: usize,
        trampoline_pc: u64,
        entry_addr: u64,
        arg_word: u64,
    ) -> OlangResult<Self> {
        let top_addr = validate_stack_bounds(stack_base_addr, stack_byte_len)?;
        let sp_u64 = u64::try_from(top_addr & !15_usize).unwrap_or(0);
        let mut words = [0_u64; MACHINE_CONTEXT_WORDS];
        for (idx, val) in [
            (1_usize, sp_u64),
            (3, entry_addr),
            (4, arg_word),
            (26, trampoline_pc),
        ] {
            let _ = words.get_mut(idx).map(|slot| *slot = val);
        }
        Ok(Self { words })
    }

    /// Initializes a portable `s390x` (ELF z/Architecture 64-bit ABI) [`MachineContext`] for a new fiber stack.
    ///
    /// Applies the z/Architecture `160`-byte register save area bias (`%r15 = (top & !15) - 160` in `words[9]`),
    /// places `entry_addr` in `%r6` (`words[0]`) and `arg_word` in `%r7` (`words[1]`), zeroes `%r11`/`fp`
    /// (`words[5]`), `%r14`/`ra` (`words[8]`), and `%f8..%f15` (`words[10..18]`), and sets `pc` (`words[18]`).
    ///
    /// # Arguments
    /// * `stack_base_addr` - 16-byte-aligned low address of the stack buffer.
    /// * `stack_byte_len` - Stack capacity in bytes (`>= MIN_FIBER_STACK_BYTES`, multiple of `16`).
    /// * `trampoline_pc` - Address of the `s390x` entry trampoline.
    /// * `entry_addr` - Address of the [`FiberEntryFn`] stored in `%r6`.
    /// * `arg_word` - Opaque `usize` argument stored in `%r7` (moved to `%r2` by trampoline).
    ///
    /// # Returns
    /// Configured `s390x` [`MachineContext`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if stack bounds are null, misaligned, too small, or overflow.
    pub fn init_s390x_layout(
        stack_base_addr: usize,
        stack_byte_len: usize,
        trampoline_pc: u64,
        entry_addr: u64,
        arg_word: u64,
    ) -> OlangResult<Self> {
        let top_addr = validate_stack_bounds(stack_base_addr, stack_byte_len)?;
        let sp_s390x = (top_addr & !15_usize).saturating_sub(160);
        let sp_u64 = u64::try_from(sp_s390x).unwrap_or(0);
        let mut words = [0_u64; MACHINE_CONTEXT_WORDS];
        for (idx, val) in [
            (0_usize, entry_addr),
            (1, arg_word),
            (9, sp_u64),
            (18, trampoline_pc),
        ] {
            let _ = words.get_mut(idx).map(|slot| *slot = val);
        }
        Ok(Self { words })
    }

    /// Initializes a portable `powerpc64le` (`ppc64le` `ELFv2` ABI) [`MachineContext`] for a new fiber stack.
    ///
    /// Reserves the `32`-byte `ELFv2` minimum stack frame (`r1 = (top & !15) - 32` in `words[0]`),
    /// preserves TOC slot `r2` (`words[1]`), places `entry_addr` in `r14` (`words[2]`) and `arg_word`
    /// in `r15` (`words[3]`), zeroes `r31`/`fp` (`words[19]`), `f14..f31` (`words[20..38]`), `lr` (`words[38]`),
    /// and `cr` (`words[39]`), and sets `pc` (`words[40]`) to `trampoline_pc`.
    ///
    /// # Arguments
    /// * `stack_base_addr` - 16-byte-aligned low address of the stack buffer.
    /// * `stack_byte_len` - Stack capacity in bytes (`>= MIN_FIBER_STACK_BYTES`, multiple of `16`).
    /// * `trampoline_pc` - Address of the `ppc64le` entry trampoline.
    /// * `entry_addr` - Address of the [`FiberEntryFn`] stored in `r14`.
    /// * `arg_word` - Opaque `usize` argument stored in `r15` (moved to `r3` by trampoline).
    ///
    /// # Returns
    /// Configured `ppc64le` [`MachineContext`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if stack bounds are null, misaligned, too small, or overflow.
    pub fn init_ppc64le_layout(
        stack_base_addr: usize,
        stack_byte_len: usize,
        trampoline_pc: u64,
        entry_addr: u64,
        arg_word: u64,
    ) -> OlangResult<Self> {
        let top_addr = validate_stack_bounds(stack_base_addr, stack_byte_len)?;
        let sp_ppc = (top_addr & !15_usize).saturating_sub(32);
        let sp_u64 = u64::try_from(sp_ppc).unwrap_or(0);
        let mut words = [0_u64; MACHINE_CONTEXT_WORDS];
        for (idx, val) in [
            (0_usize, sp_u64),
            (2, entry_addr),
            (3, arg_word),
            (40, trampoline_pc),
        ] {
            let _ = words.get_mut(idx).map(|slot| *slot = val);
        }
        Ok(Self { words })
    }

    /// Extracts the saved stack pointer (`SP` / `RSP` / `%r15` / `r1`) from `self` for `arch`.
    ///
    /// # Arguments
    /// * `arch` - Target [`StackMapArch`] layout governing `self`.
    ///
    /// # Returns
    /// Saved stack-pointer address (`0` on WebAssembly or uninitialized contexts).
    #[must_use]
    pub fn extract_sp_for_arch(&self, arch: StackMapArch) -> usize {
        let word_opt = match arch {
            StackMapArch::Aarch64 => self.words.get(20),
            StackMapArch::X86_64 => self.words.get(6),
            StackMapArch::X86_64Win64 => self.words.get(8),
            StackMapArch::Riscv64 => self.words.get(1),
            StackMapArch::S390x => self.words.get(9),
            StackMapArch::Ppc64le => self.words.first(),
            StackMapArch::Wasm32 | StackMapArch::Wasm64 => None,
        };
        usize::try_from(word_opt.copied().unwrap_or(0)).unwrap_or(0)
    }

    /// Extracts the saved frame pointer (`x29` / `rbp` / `s0` / `%r11` / `r31`) from `self` for `arch`.
    ///
    /// # Arguments
    /// * `arch` - Target [`StackMapArch`] layout governing `self`.
    ///
    /// # Returns
    /// Saved frame-pointer address (`0` on WebAssembly or uninitialized contexts).
    #[must_use]
    pub fn extract_fp_for_arch(&self, arch: StackMapArch) -> usize {
        let word_opt = match arch {
            StackMapArch::Aarch64 => self.words.get(10),
            StackMapArch::X86_64 | StackMapArch::X86_64Win64 => self.words.get(1),
            StackMapArch::Riscv64 => self.words.get(2),
            StackMapArch::S390x => self.words.get(5),
            StackMapArch::Ppc64le => self.words.get(19),
            StackMapArch::Wasm32 | StackMapArch::Wasm64 => None,
        };
        usize::try_from(word_opt.copied().unwrap_or(0)).unwrap_or(0)
    }

    /// Extracts the saved resumption program counter (`PC` / `RIP`) from `self` for `arch`.
    ///
    /// # Arguments
    /// * `arch` - Target [`StackMapArch`] layout governing `self`.
    ///
    /// # Returns
    /// Saved resumption PC (`0` on WebAssembly or uninitialized contexts).
    #[must_use]
    pub fn extract_pc_for_arch(&self, arch: StackMapArch) -> u64 {
        let word_opt = match arch {
            StackMapArch::Aarch64 => self.words.get(21),
            StackMapArch::X86_64 => self.words.get(7),
            StackMapArch::X86_64Win64 => self.words.get(9),
            StackMapArch::Riscv64 => self.words.get(26),
            StackMapArch::S390x => self.words.get(18),
            StackMapArch::Ppc64le => self.words.get(40),
            StackMapArch::Wasm32 | StackMapArch::Wasm64 => None,
        };
        word_opt.copied().unwrap_or(0)
    }
}

/// Validates `stack_base_addr` and `stack_byte_len`, returning `stack_base_addr + stack_byte_len`.
///
/// # Arguments
/// * `stack_base_addr` - Base address of the stack region.
/// * `stack_byte_len` - Byte size of the stack region.
///
/// # Returns
/// Top address `stack_base_addr + stack_byte_len`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `stack_base_addr == 0`, misaligned, `< MIN_FIBER_STACK_BYTES`, or overflows.
fn validate_stack_bounds(stack_base_addr: usize, stack_byte_len: usize) -> OlangResult<usize> {
    if stack_base_addr == 0 || (stack_base_addr & 15) != 0 {
        return Err(OlangError::RuntimeFault {
            subsystem: "arch",
            reason: format!(
                "stack_base 0x{stack_base_addr:016x} must be non-null and 16-byte aligned"
            ),
        });
    }
    if stack_byte_len < MIN_FIBER_STACK_BYTES || (stack_byte_len & 15) != 0 {
        return Err(OlangError::RuntimeFault {
            subsystem: "arch",
            reason: format!(
                "stack_byte_len {stack_byte_len} must be >= {MIN_FIBER_STACK_BYTES} and 16-byte aligned"
            ),
        });
    }
    stack_base_addr
        .checked_add(stack_byte_len)
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "arch",
            reason: String::from("fiber stack top address overflow"),
        })
}

/// Validates Windows fiber stack and guard-page bounds, returning `(top_addr, stack_limit)`.
///
/// # Arguments
/// * `stack_base_addr` - 16-byte-aligned low allocation address (`DeallocationStack`).
/// * `stack_guard_bytes` - 16-byte-aligned guard region byte count.
/// * `stack_byte_len` - Total allocation byte length.
///
/// # Returns
/// Pair `(top_addr, stack_limit)` where `stack_limit = stack_base_addr + stack_guard_bytes`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `stack_base_addr`/`stack_byte_len` is invalid,
/// `stack_guard_bytes` is misaligned, or `stack_byte_len - stack_guard_bytes < MIN_FIBER_STACK_BYTES`.
fn validate_win_stack_bounds(
    stack_base_addr: usize,
    stack_guard_bytes: usize,
    stack_byte_len: usize,
) -> OlangResult<(usize, usize)> {
    let top_addr = validate_stack_bounds(stack_base_addr, stack_byte_len)?;
    if (stack_guard_bytes & 15) != 0 {
        return Err(OlangError::RuntimeFault {
            subsystem: "arch",
            reason: format!("stack_guard_bytes {stack_guard_bytes} must be 16-byte aligned"),
        });
    }
    let Some(usable_bytes) = stack_byte_len.checked_sub(stack_guard_bytes) else {
        return Err(OlangError::RuntimeFault {
            subsystem: "arch",
            reason: format!(
                "stack_guard_bytes {stack_guard_bytes} exceeds stack_byte_len {stack_byte_len}"
            ),
        });
    };
    if usable_bytes < MIN_FIBER_STACK_BYTES {
        return Err(OlangError::RuntimeFault {
            subsystem: "arch",
            reason: format!(
                "usable Win64/ARM64 fiber stack {usable_bytes} bytes must be >= {MIN_FIBER_STACK_BYTES}"
            ),
        });
    }
    Ok((top_addr, stack_base_addr.saturating_add(stack_guard_bytes)))
}

/// Outcome of [`arch_try_call`], capturing either normal return or non-local `arch_restore_context` unwind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchCatchOutcome {
    /// Body returned normally with 64-bit result word.
    Returned(u64),
    /// Body invoked [`arch_restore_context`] with 64-bit raised exception word.
    Raised(u64),
}

/// Naked `aarch64` fiber bootstrap trampoline invoking `x19(x20)` with root `fp = 0`, `lr = 0`.
///
/// # Safety
/// Must only be jumped to via [`raw_switch_stacks`] with `x19` holding a valid [`FiberEntryFn`]
/// and `sp` pointing to a 16-byte-aligned fiber stack top.
#[cfg(target_arch = "aarch64")]
#[unsafe(naked)]
unsafe extern "C" fn host_fiber_entry_trampoline() -> ! {
    core::arch::naked_asm!(
        "mov x29, xzr",
        "mov x30, xzr",
        "mov x0, x20",
        "blr x19",
        "brk #0x1",
    );
}

/// Naked `x86_64` `SysV` fiber bootstrap trampoline invoking `r12(r13)` with root `rbp = 0` and 16-byte stack alignment.
///
/// # Safety
/// Must only be jumped to via [`raw_switch_stacks`] with `r12` holding a valid [`FiberEntryFn`]
/// and `rsp` pointing to a valid fiber stack top.
#[cfg(all(target_arch = "x86_64", not(windows)))]
#[unsafe(naked)]
unsafe extern "C" fn host_fiber_entry_trampoline() -> ! {
    core::arch::naked_asm!(
        "xor ebp, ebp",
        "and rsp, -16",
        "mov rdi, r13",
        "call r12",
        "ud2",
    );
}

/// Naked `x86_64` `Win64` fiber bootstrap trampoline allocating 32-byte shadow space and invoking `r12(rcx = r13)`.
///
/// # Safety
/// Must only be jumped to via [`raw_switch_stacks`] with `r12` holding a valid [`FiberEntryFn`]
/// and `rsp` pointing inside the active fiber's `NT_TIB` `[StackLimit, StackBase)` range.
#[cfg(all(target_arch = "x86_64", windows))]
#[unsafe(naked)]
unsafe extern "C" fn host_fiber_entry_trampoline() -> ! {
    core::arch::naked_asm!(
        "xor ebp, ebp",
        "and rsp, -16",
        "sub rsp, 32",
        "mov rcx, r13",
        "call r12",
        "ud2",
    );
}

/// Naked `riscv64` (`LP64D` psABI) fiber bootstrap trampoline invoking `s1(a0 = s2)` with root `s0 = 0`, `ra = 0`.
///
/// # Safety
/// Must only be jumped to via [`raw_switch_stacks`] with `s1` holding a valid [`FiberEntryFn`]
/// and `sp` pointing to a 16-byte-aligned fiber stack top.
#[cfg(target_arch = "riscv64")]
#[unsafe(naked)]
unsafe extern "C" fn host_fiber_entry_trampoline() -> ! {
    core::arch::naked_asm!(
        "mv s0, zero",
        "mv ra, zero",
        "mv a0, s2",
        "jalr ra, s1, 0",
        "ebreak",
    );
}

/// Naked `s390x` (ELF z/Architecture ABI) fiber bootstrap trampoline invoking `%r6(%r2 = %r7)` with `160`-byte save area.
///
/// # Safety
/// Must only be jumped to via [`raw_switch_stacks`] with `%r6` holding a valid [`FiberEntryFn`]
/// and `%r15` biased by `160` bytes below the 16-byte-aligned stack top.
#[cfg(target_arch = "s390x")]
#[unsafe(naked)]
unsafe extern "C" fn host_fiber_entry_trampoline() -> ! {
    core::arch::naked_asm!(
        "lghi %r11, 0",
        "lghi %r14, 0",
        "xc 0(8,%r15), 0(%r15)",
        "lgr %r2, %r7",
        "lgr %r1, %r6",
        "basr %r14, %r1",
        ".long 0",
    );
}

/// Naked `powerpc64le` (`ELFv2` ABI) fiber bootstrap trampoline setting `r12 = r14` and invoking `r14(r3 = r15)`.
///
/// # Safety
/// Must only be jumped to via [`raw_switch_stacks`] with `r14` holding a valid [`FiberEntryFn`]
/// and `r1` pointing to a 32-byte-reserved, 16-byte-aligned `ELFv2` minimum stack frame.
#[cfg(target_arch = "powerpc64")]
#[unsafe(naked)]
unsafe extern "C" fn host_fiber_entry_trampoline() -> ! {
    core::arch::naked_asm!(
        "li 0, 0",
        "li 31, 0",
        "mtlr 0",
        "std 0, 0(1)",
        "mr 3, 15",
        "mr 12, 14",
        "mtctr 12",
        "bctrl",
        "trap",
    );
}

/// Saves the calling thread's callee-saved registers and `sp` into `*from` and resumes `*to`.
///
/// # Arguments
/// * `from` - Non-null destination [`MachineContext`] receiving the caller's state.
/// * `to` - Non-null source [`MachineContext`] to resume.
///
/// # Safety
/// Caller must ensure `from` and `to` point to valid disjoint [`MachineContext`] instances backed
/// by live 16-byte-aligned stacks.
#[cfg(all(target_arch = "aarch64", not(windows)))]
#[unsafe(naked)]
pub unsafe extern "C" fn raw_switch_stacks(from: *mut MachineContext, to: *const MachineContext) {
    core::arch::naked_asm!(
        "stp x19, x20, [x0, #0]",
        "stp x21, x22, [x0, #16]",
        "stp x23, x24, [x0, #32]",
        "stp x25, x26, [x0, #48]",
        "stp x27, x28, [x0, #64]",
        "stp x29, x30, [x0, #80]",
        "stp d8,  d9,  [x0, #96]",
        "stp d10, d11, [x0, #112]",
        "stp d12, d13, [x0, #128]",
        "stp d14, d15, [x0, #144]",
        "mov x9, sp",
        "adr x10, 2f",
        "stp x9,  x10, [x0, #160]",
        "ldp x19, x20, [x1, #0]",
        "ldp x21, x22, [x1, #16]",
        "ldp x23, x24, [x1, #32]",
        "ldp x25, x26, [x1, #48]",
        "ldp x27, x28, [x1, #64]",
        "ldp x29, x30, [x1, #80]",
        "ldp d8,  d9,  [x1, #96]",
        "ldp d10, d11, [x1, #112]",
        "ldp d12, d13, [x1, #128]",
        "ldp d14, d15, [x1, #144]",
        "ldp x9,  x10, [x1, #160]",
        "mov sp, x9",
        "br x10",
        "2:",
        "ret",
    );
}

/// Saves Windows `ARM64` callee-saved registers, `sp`, and `TEB` stack bounds (`x18`) into `*from` and resumes `*to`.
///
/// # Arguments
/// * `from` - Non-null destination [`MachineContext`] receiving the caller's state.
/// * `to` - Non-null source [`MachineContext`] to resume.
///
/// # Safety
/// Caller must ensure `from` and `to` point to valid disjoint [`MachineContext`] instances backed
/// by live 16-byte-aligned stacks with valid `NT_TIB` bounds in `*to`.
#[cfg(all(target_arch = "aarch64", windows))]
#[unsafe(naked)]
pub unsafe extern "C" fn raw_switch_stacks(from: *mut MachineContext, to: *const MachineContext) {
    core::arch::naked_asm!(
        "stp x19, x20, [x0, #0]",
        "stp x21, x22, [x0, #16]",
        "stp x23, x24, [x0, #32]",
        "stp x25, x26, [x0, #48]",
        "stp x27, x28, [x0, #64]",
        "stp x29, x30, [x0, #80]",
        "stp d8,  d9,  [x0, #96]",
        "stp d10, d11, [x0, #112]",
        "stp d12, d13, [x0, #128]",
        "stp d14, d15, [x0, #144]",
        "mov x9, sp",
        "adr x10, 2f",
        "stp x9,  x10, [x0, #160]",
        "ldp x9,  x10, [x18, #0x08]",
        "stp x9,  x10, [x0, #240]",
        "ldr x9,  [x18, #0x1478]",
        "str x9,  [x0, #256]",
        "ldp x9,  x10, [x1, #240]",
        "stp x9,  x10, [x18, #0x08]",
        "ldr x9,  [x1, #256]",
        "str x9,  [x18, #0x1478]",
        "ldp x19, x20, [x1, #0]",
        "ldp x21, x22, [x1, #16]",
        "ldp x23, x24, [x1, #32]",
        "ldp x25, x26, [x1, #48]",
        "ldp x27, x28, [x1, #64]",
        "ldp x29, x30, [x1, #80]",
        "ldp d8,  d9,  [x1, #96]",
        "ldp d10, d11, [x1, #112]",
        "ldp d12, d13, [x1, #128]",
        "ldp d14, d15, [x1, #144]",
        "ldp x9,  x10, [x1, #160]",
        "mov sp, x9",
        "br x10",
        "2:",
        "ret",
    );
}

/// Saves `SysV` `x86_64` callee-saved registers and `rsp` into `*from` and resumes `*to` (`0`-byte naked frame).
///
/// # Arguments
/// * `from` - Non-null destination [`MachineContext`] receiving the caller's state.
/// * `to` - Non-null source [`MachineContext`] to resume.
///
/// # Safety
/// Caller must ensure `from` and `to` point to valid disjoint [`MachineContext`] instances backed
/// by live 16-byte-aligned stacks.
#[cfg(all(target_arch = "x86_64", not(windows)))]
#[unsafe(naked)]
pub unsafe extern "C" fn raw_switch_stacks(from: *mut MachineContext, to: *const MachineContext) {
    core::arch::naked_asm!(
        "mov [rdi + 0],  rbx",
        "mov [rdi + 8],  rbp",
        "mov [rdi + 16], r12",
        "mov [rdi + 24], r13",
        "mov [rdi + 32], r14",
        "mov [rdi + 40], r15",
        "mov [rdi + 48], rsp",
        "lea rax, [rip + 2f]",
        "mov [rdi + 56], rax",
        "mov rbx, [rsi + 0]",
        "mov rbp, [rsi + 8]",
        "mov r12, [rsi + 16]",
        "mov r13, [rsi + 24]",
        "mov r14, [rsi + 32]",
        "mov r15, [rsi + 40]",
        "mov rsp, [rsi + 48]",
        "mov rax, [rsi + 56]",
        "jmp rax",
        "2:",
        "ret",
    );
}

/// Saves `Win64` non-volatile GPRs, `xmm6..xmm15`, `rsp`, and `NT_TIB` bounds into `*from` and resumes `*to`.
///
/// # Arguments
/// * `from` - Non-null 16-byte-aligned destination [`MachineContext`] receiving the caller's state.
/// * `to` - Non-null 16-byte-aligned source [`MachineContext`] to resume.
///
/// # Safety
/// Caller must ensure `from` and `to` point to valid disjoint 16-byte-aligned [`MachineContext`] instances
/// backed by live stacks with valid `NT_TIB` `[StackBase, StackLimit, DeallocationStack]` in `*to`.
#[cfg(all(target_arch = "x86_64", windows))]
#[unsafe(naked)]
pub unsafe extern "C" fn raw_switch_stacks(from: *mut MachineContext, to: *const MachineContext) {
    core::arch::naked_asm!(
        "mov [rcx + 0],  rbx",
        "mov [rcx + 8],  rbp",
        "mov [rcx + 16], rdi",
        "mov [rcx + 24], rsi",
        "mov [rcx + 32], r12",
        "mov [rcx + 40], r13",
        "mov [rcx + 48], r14",
        "mov [rcx + 56], r15",
        "mov [rcx + 64], rsp",
        "lea rax, [rip + 2f]",
        "mov [rcx + 72], rax",
        "movaps [rcx + 80],  xmm6",
        "movaps [rcx + 96],  xmm7",
        "movaps [rcx + 112], xmm8",
        "movaps [rcx + 128], xmm9",
        "movaps [rcx + 144], xmm10",
        "movaps [rcx + 160], xmm11",
        "movaps [rcx + 176], xmm12",
        "movaps [rcx + 192], xmm13",
        "movaps [rcx + 208], xmm14",
        "movaps [rcx + 224], xmm15",
        "mov rax, gs:[0x08]",
        "mov [rcx + 240], rax",
        "mov rax, gs:[0x10]",
        "mov [rcx + 248], rax",
        "mov rax, gs:[0x1478]",
        "mov [rcx + 256], rax",
        "mov rax, [rdx + 240]",
        "mov gs:[0x08], rax",
        "mov rax, [rdx + 248]",
        "mov gs:[0x10], rax",
        "mov rax, [rdx + 256]",
        "mov gs:[0x1478], rax",
        "movaps xmm6,  [rdx + 80]",
        "movaps xmm7,  [rdx + 96]",
        "movaps xmm8,  [rdx + 112]",
        "movaps xmm9,  [rdx + 128]",
        "movaps xmm10, [rdx + 144]",
        "movaps xmm11, [rdx + 160]",
        "movaps xmm12, [rdx + 176]",
        "movaps xmm13, [rdx + 192]",
        "movaps xmm14, [rdx + 208]",
        "movaps xmm15, [rdx + 224]",
        "mov rbx, [rdx + 0]",
        "mov rbp, [rdx + 8]",
        "mov rdi, [rdx + 16]",
        "mov rsi, [rdx + 24]",
        "mov r12, [rdx + 32]",
        "mov r13, [rdx + 40]",
        "mov r14, [rdx + 48]",
        "mov r15, [rdx + 56]",
        "mov rsp, [rdx + 64]",
        "mov rax, [rdx + 72]",
        "jmp rax",
        "2:",
        "ret",
    );
}

/// Saves `riscv64` (`LP64D` psABI) `ra`, `sp`, `s0..s11`, and `fs0..fs11` into `*from` and resumes `*to`.
///
/// # Arguments
/// * `from` - Non-null destination [`MachineContext`] receiving the caller's state (`a0`).
/// * `to` - Non-null source [`MachineContext`] to resume (`a1`).
///
/// # Safety
/// Caller must ensure `from` and `to` point to valid disjoint [`MachineContext`] instances backed
/// by live 16-byte-aligned stacks.
#[cfg(target_arch = "riscv64")]
#[unsafe(naked)]
pub unsafe extern "C" fn raw_switch_stacks(from: *mut MachineContext, to: *const MachineContext) {
    core::arch::naked_asm!(
        "sd ra,  0(a0)",
        "sd sp,  8(a0)",
        "sd s0,  16(a0)",
        "sd s1,  24(a0)",
        "sd s2,  32(a0)",
        "sd s3,  40(a0)",
        "sd s4,  48(a0)",
        "sd s5,  56(a0)",
        "sd s6,  64(a0)",
        "sd s7,  72(a0)",
        "sd s8,  80(a0)",
        "sd s9,  88(a0)",
        "sd s10, 96(a0)",
        "sd s11, 104(a0)",
        "fsd fs0,  112(a0)",
        "fsd fs1,  120(a0)",
        "fsd fs2,  128(a0)",
        "fsd fs3,  136(a0)",
        "fsd fs4,  144(a0)",
        "fsd fs5,  152(a0)",
        "fsd fs6,  160(a0)",
        "fsd fs7,  168(a0)",
        "fsd fs8,  176(a0)",
        "fsd fs9,  184(a0)",
        "fsd fs10, 192(a0)",
        "fsd fs11, 200(a0)",
        "la t0, 2f",
        "sd t0, 208(a0)",
        "ld ra,  0(a1)",
        "ld sp,  8(a1)",
        "ld s0,  16(a1)",
        "ld s1,  24(a1)",
        "ld s2,  32(a1)",
        "ld s3,  40(a1)",
        "ld s4,  48(a1)",
        "ld s5,  56(a1)",
        "ld s6,  64(a1)",
        "ld s7,  72(a1)",
        "ld s8,  80(a1)",
        "ld s9,  88(a1)",
        "ld s10, 96(a1)",
        "ld s11, 104(a1)",
        "fld fs0,  112(a1)",
        "fld fs1,  120(a1)",
        "fld fs2,  128(a1)",
        "fld fs3,  136(a1)",
        "fld fs4,  144(a1)",
        "fld fs5,  152(a1)",
        "fld fs6,  160(a1)",
        "fld fs7,  168(a1)",
        "fld fs8,  176(a1)",
        "fld fs9,  184(a1)",
        "fld fs10, 192(a1)",
        "fld fs11, 200(a1)",
        "ld t0, 208(a1)",
        "jr t0",
        "2:",
        "ret",
    );
}

/// Saves `s390x` ELF `%r6..%r15` and `%f8..%f15` into `*from` and resumes `*to`.
///
/// # Arguments
/// * `from` - Non-null destination [`MachineContext`] receiving the caller's state (`%r2`).
/// * `to` - Non-null source [`MachineContext`] to resume (`%r3`).
///
/// # Safety
/// Caller must ensure `from` and `to` point to valid disjoint [`MachineContext`] instances backed
/// by live 16-byte-aligned stacks with `160`-byte register save areas.
#[cfg(target_arch = "s390x")]
#[unsafe(naked)]
pub unsafe extern "C" fn raw_switch_stacks(from: *mut MachineContext, to: *const MachineContext) {
    core::arch::naked_asm!(
        "stmg %r6, %r15, 0(%r2)",
        "std %f8,  80(%r2)",
        "std %f9,  88(%r2)",
        "std %f10, 96(%r2)",
        "std %f11, 104(%r2)",
        "std %f12, 112(%r2)",
        "std %f13, 120(%r2)",
        "std %f14, 128(%r2)",
        "std %f15, 136(%r2)",
        "larl %r1, 2f",
        "stg %r1, 144(%r2)",
        "ld %f8,  80(%r3)",
        "ld %f9,  88(%r3)",
        "ld %f10, 96(%r3)",
        "ld %f11, 104(%r3)",
        "ld %f12, 112(%r3)",
        "ld %f13, 120(%r3)",
        "ld %f14, 128(%r3)",
        "ld %f15, 136(%r3)",
        "lg %r1, 144(%r3)",
        "lmg %r6, %r15, 0(%r3)",
        "br %r1",
        "2:",
        "br %r14",
    );
}

/// Saves `ppc64le` `ELFv2` `r1`, `r2` (`TOC`), `r14..r31`, `f14..f31`, `lr`, and `cr` into `*from` and resumes `*to`.
///
/// # Arguments
/// * `from` - Non-null destination [`MachineContext`] receiving the caller's state (`r3`).
/// * `to` - Non-null source [`MachineContext`] to resume (`r4`).
///
/// # Safety
/// Caller must ensure `from` and `to` point to valid disjoint [`MachineContext`] instances backed
/// by live 16-byte-aligned `ELFv2` stacks.
#[cfg(target_arch = "powerpc64")]
#[unsafe(naked)]
pub unsafe extern "C" fn raw_switch_stacks(from: *mut MachineContext, to: *const MachineContext) {
    core::arch::naked_asm!(
        "std 1,   0(3)",
        "std 2,   8(3)",
        "std 14,  16(3)",
        "std 15,  24(3)",
        "std 16,  32(3)",
        "std 17,  40(3)",
        "std 18,  48(3)",
        "std 19,  56(3)",
        "std 20,  64(3)",
        "std 21,  72(3)",
        "std 22,  80(3)",
        "std 23,  88(3)",
        "std 24,  96(3)",
        "std 25,  104(3)",
        "std 26,  112(3)",
        "std 27,  120(3)",
        "std 28,  128(3)",
        "std 29,  136(3)",
        "std 30,  144(3)",
        "std 31,  152(3)",
        "stfd 14, 160(3)",
        "stfd 15, 168(3)",
        "stfd 16, 176(3)",
        "stfd 17, 184(3)",
        "stfd 18, 192(3)",
        "stfd 19, 200(3)",
        "stfd 20, 208(3)",
        "stfd 21, 216(3)",
        "stfd 22, 224(3)",
        "stfd 23, 232(3)",
        "stfd 24, 240(3)",
        "stfd 25, 248(3)",
        "stfd 26, 256(3)",
        "stfd 27, 264(3)",
        "stfd 28, 272(3)",
        "stfd 29, 280(3)",
        "stfd 30, 288(3)",
        "stfd 31, 296(3)",
        "mflr 0",
        "std 0,   304(3)",
        "mfcr 0",
        "std 0,   312(3)",
        "bcl 20, 31, 1f",
        "1:",
        "mflr 11",
        "addi 11, 11, (2f - 1b)",
        "std 11,  320(3)",
        "ld 2,    8(4)",
        "ld 14,   16(4)",
        "ld 15,   24(4)",
        "ld 16,   32(4)",
        "ld 17,   40(4)",
        "ld 18,   48(4)",
        "ld 19,   56(4)",
        "ld 20,   64(4)",
        "ld 21,   72(4)",
        "ld 22,   80(4)",
        "ld 23,   88(4)",
        "ld 24,   96(4)",
        "ld 25,   104(4)",
        "ld 26,   112(4)",
        "ld 27,   120(4)",
        "ld 28,   128(4)",
        "ld 29,   136(4)",
        "ld 30,   144(4)",
        "ld 31,   152(4)",
        "lfd 14,  160(4)",
        "lfd 15,  168(4)",
        "lfd 16,  176(4)",
        "lfd 17,  184(4)",
        "lfd 18,  192(4)",
        "lfd 19,  200(4)",
        "lfd 20,  208(4)",
        "lfd 21,  216(4)",
        "lfd 22,  224(4)",
        "lfd 23,  232(4)",
        "lfd 24,  240(4)",
        "lfd 25,  248(4)",
        "lfd 26,  256(4)",
        "lfd 27,  264(4)",
        "lfd 28,  272(4)",
        "lfd 29,  280(4)",
        "lfd 30,  288(4)",
        "lfd 31,  296(4)",
        "ld 0,    304(4)",
        "mtlr 0",
        "ld 0,    312(4)",
        "mtcrf 0x38, 0",
        "ld 12,   320(4)",
        "mtctr 12",
        "ld 1,    0(4)",
        "bctr",
        "2:",
        "blr",
    );
}

/// Naked `aarch64` POSIX `try_call` helper (`16`-byte stack frame, avoiding `528`-byte `clobber_abi("C")` spills
/// on `2 KiB` `Dynamic2KiB` fibers).
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] storing the unwind landing pad.
/// * `body` - `extern "C"` function invoked with `arg`.
/// * `arg` - Opaque word passed to `body`.
/// * `out_payload` - Non-null writable `*mut u64` receiving the returned or raised payload word.
///
/// # Returns
/// `0` on normal return, or `1` when [`arch_restore_context`] unwinds to `3:`.
///
/// # Safety
/// Caller must ensure `jmp_ctx` and `out_payload` remain valid and pinned until `body` returns or unwinds.
#[cfg(all(target_arch = "aarch64", not(windows)))]
#[unsafe(naked)]
unsafe extern "C" fn olang_rt_raw_aarch64_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
    out_payload: *mut u64,
) -> u64 {
    core::arch::naked_asm!(
        "sub sp, sp, #16",
        "str x3, [sp, #0]",
        "stp x19, x20, [x0, #0]",
        "stp x21, x22, [x0, #16]",
        "stp x23, x24, [x0, #32]",
        "stp x25, x26, [x0, #48]",
        "stp x27, x28, [x0, #64]",
        "stp x29, x30, [x0, #80]",
        "stp d8,  d9,  [x0, #96]",
        "stp d10, d11, [x0, #112]",
        "stp d12, d13, [x0, #128]",
        "stp d14, d15, [x0, #144]",
        "mov x9, sp",
        "adr x10, 3f",
        "stp x9,  x10, [x0, #160]",
        "mov x19, x0",
        "mov x9, x1",
        "mov x0, x2",
        "blr x9",
        "ldr x9, [sp, #0]",
        "str x0, [x9, #0]",
        "mov x0, #0",
        "ldp x29, x30, [x19, #80]",
        "ldp x19, x20, [x19, #0]",
        "add sp, sp, #16",
        "ret",
        "3:",
        "ldr x9, [sp, #0]",
        "str x1, [x9, #0]",
        "add sp, sp, #16",
        "ret",
    );
}

/// Executes `body(arg)` while recording an unwind landing pad in `*jmp_ctx` for [`arch_restore_context`].
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] storing the unwind landing pad.
/// * `body` - `extern "C"` function invoked with `arg`.
/// * `arg` - Opaque word passed to `body`.
///
/// # Returns
/// [`ArchCatchOutcome::Returned`] if `body` returns normally, or [`ArchCatchOutcome::Raised`] if
/// [`arch_restore_context`] unwinds to `jmp_ctx`.
///
/// # Safety
/// Caller must ensure `jmp_ctx` remains valid and pinned until `body` returns or unwinds.
#[cfg(all(target_arch = "aarch64", not(windows)))]
pub unsafe fn arch_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
) -> ArchCatchOutcome {
    let mut payload: u64 = 0;
    // SAFETY: Caller guarantees `jmp_ctx` remains valid until `body` returns or unwinds.
    let status = unsafe { olang_rt_raw_aarch64_try_call(jmp_ctx, body, arg, &raw mut payload) };
    if status == 0 {
        ArchCatchOutcome::Returned(payload)
    } else {
        ArchCatchOutcome::Raised(payload)
    }
}

/// Naked Windows `ARM64` `try_call` helper (`16`-byte stack frame) preserving `TEB` (`x18`) stack bounds.
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] storing the unwind landing pad.
/// * `body` - `extern "C"` function invoked with `arg`.
/// * `arg` - Opaque word passed to `body`.
/// * `out_payload` - Non-null writable `*mut u64` receiving the returned or raised payload word.
///
/// # Returns
/// `0` on normal return, or `1` when [`arch_restore_context`] unwinds to `3:`.
///
/// # Safety
/// Caller must ensure `jmp_ctx` and `out_payload` remain valid and pinned until `body` returns or unwinds.
#[cfg(all(target_arch = "aarch64", windows))]
#[unsafe(naked)]
unsafe extern "C" fn olang_rt_raw_win_arm64_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
    out_payload: *mut u64,
) -> u64 {
    core::arch::naked_asm!(
        "sub sp, sp, #16",
        "str x3, [sp, #0]",
        "stp x19, x20, [x0, #0]",
        "stp x21, x22, [x0, #16]",
        "stp x23, x24, [x0, #32]",
        "stp x25, x26, [x0, #48]",
        "stp x27, x28, [x0, #64]",
        "stp x29, x30, [x0, #80]",
        "stp d8,  d9,  [x0, #96]",
        "stp d10, d11, [x0, #112]",
        "stp d12, d13, [x0, #128]",
        "stp d14, d15, [x0, #144]",
        "mov x9, sp",
        "adr x10, 3f",
        "stp x9,  x10, [x0, #160]",
        "ldp x9,  x10, [x18, #0x08]",
        "stp x9,  x10, [x0, #240]",
        "ldr x9,  [x18, #0x1478]",
        "str x9,  [x0, #256]",
        "mov x19, x0",
        "mov x9, x1",
        "mov x0, x2",
        "blr x9",
        "ldr x9, [sp, #0]",
        "str x0, [x9, #0]",
        "mov x0, #0",
        "ldp x29, x30, [x19, #80]",
        "ldp x19, x20, [x19, #0]",
        "add sp, sp, #16",
        "ret",
        "3:",
        "ldr x9, [sp, #0]",
        "str x1, [x9, #0]",
        "add sp, sp, #16",
        "ret",
    );
}

/// Executes `body(arg)` on Windows `ARM64` while recording an unwind landing pad and `NT_TIB` bounds in `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] storing the unwind landing pad.
/// * `body` - `extern "C"` function invoked with `arg`.
/// * `arg` - Opaque word passed to `body`.
///
/// # Returns
/// [`ArchCatchOutcome::Returned`] or [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `jmp_ctx` remains valid and pinned until `body` returns or unwinds.
#[cfg(all(target_arch = "aarch64", windows))]
pub unsafe fn arch_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
) -> ArchCatchOutcome {
    let mut payload: u64 = 0;
    // SAFETY: Caller guarantees `jmp_ctx` remains valid until `body` returns or unwinds.
    let status = unsafe { olang_rt_raw_win_arm64_try_call(jmp_ctx, body, arg, &raw mut payload) };
    if status == 0 {
        ArchCatchOutcome::Returned(payload)
    } else {
        ArchCatchOutcome::Raised(payload)
    }
}

/// Naked `SysV` `x86_64` `try_call` helper (`8`-byte aligned stack slot, avoiding `528`-byte `clobber_abi("C")` spills).
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] storing the unwind landing pad (`rdi`).
/// * `body` - `extern "C"` function invoked with `arg` (`rsi`).
/// * `arg` - Opaque word passed to `body` (`rdx`).
/// * `out_payload` - Non-null writable `*mut u64` receiving the returned or raised payload word (`rcx`).
///
/// # Returns
/// `0` on normal return, or `1` when [`arch_restore_context`] unwinds to `3:`.
///
/// # Safety
/// Caller must ensure `jmp_ctx` and `out_payload` remain valid and pinned until `body` returns or unwinds.
#[cfg(all(target_arch = "x86_64", not(windows)))]
#[unsafe(naked)]
unsafe extern "C" fn olang_rt_raw_sysv64_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
    out_payload: *mut u64,
) -> u64 {
    core::arch::naked_asm!(
        "sub rsp, 8",
        "mov [rsp], rcx",
        "mov [rdi + 0],  rbx",
        "mov [rdi + 8],  rbp",
        "mov [rdi + 16], r12",
        "mov [rdi + 24], r13",
        "mov [rdi + 32], r14",
        "mov [rdi + 40], r15",
        "mov [rdi + 48], rsp",
        "lea rax, [rip + 3f]",
        "mov [rdi + 56], rax",
        "mov rbx, rdi",
        "mov rax, rsi",
        "mov rdi, rdx",
        "call rax",
        "mov rcx, [rsp]",
        "mov [rcx], rax",
        "xor eax, eax",
        "mov rbx, [rbx + 0]",
        "add rsp, 8",
        "ret",
        "3:",
        "mov rcx, [rsp]",
        "mov [rcx], rdx",
        "add rsp, 8",
        "ret",
    );
}

/// Executes `body(arg)` on `SysV` `x86_64` while recording an unwind landing pad in `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] storing the unwind landing pad.
/// * `body` - `extern "C"` function invoked with `arg`.
/// * `arg` - Opaque word passed to `body`.
///
/// # Returns
/// [`ArchCatchOutcome::Returned`] or [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `jmp_ctx` remains valid and pinned until `body` returns or unwinds.
#[cfg(all(target_arch = "x86_64", not(windows)))]
pub unsafe fn arch_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
) -> ArchCatchOutcome {
    let mut payload: u64 = 0;
    // SAFETY: Caller guarantees `jmp_ctx` remains valid until `body` returns or unwinds.
    let status = unsafe { olang_rt_raw_sysv64_try_call(jmp_ctx, body, arg, &raw mut payload) };
    if status == 0 {
        ArchCatchOutcome::Returned(payload)
    } else {
        ArchCatchOutcome::Raised(payload)
    }
}

/// Naked `Win64` SEH-annotated catch helper (`sub rsp, 40; .seh_stackalloc 40`) executing `body(arg)`
/// while keeping `.pdata`/`.xdata` `UNWIND_INFO` exact across `ntdll!RtlVirtualUnwind`.
///
/// # Arguments
/// * `jmp_ctx` - Non-null 16-byte-aligned writable [`MachineContext`] storing the unwind landing pad.
/// * `body` - `extern "C"` function invoked with `arg` in `rcx` and 32-byte `Win64` shadow space.
/// * `arg` - Opaque word passed to `body`.
/// * `out_payload` - Non-null writable `*mut u64` receiving the returned or raised payload word.
///
/// # Returns
/// `0` when `body` returns normally, or `1` when [`arch_restore_context`] unwinds to landing pad `3:`.
///
/// # Safety
/// Caller must ensure `jmp_ctx` (16-byte-aligned) and `out_payload` remain valid and pinned until
/// `body` returns or unwinds.
#[cfg(all(target_arch = "x86_64", windows))]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
#[unsafe(naked)]
unsafe extern "C" fn olang_rt_raw_win64_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
    out_payload: *mut u64,
) -> u64 {
    core::arch::naked_asm!(
        ".seh_proc olang_rt_raw_win64_try_call",
        "sub rsp, 40",
        ".seh_stackalloc 40",
        ".seh_endprologue",
        "mov [rsp + 32], r9",
        "mov [rcx + 0],  rbx",
        "mov [rcx + 8],  rbp",
        "mov [rcx + 16], rdi",
        "mov [rcx + 24], rsi",
        "mov [rcx + 32], r12",
        "mov [rcx + 40], r13",
        "mov [rcx + 48], r14",
        "mov [rcx + 56], r15",
        "mov [rcx + 64], rsp",
        "lea rax, [rip + 3f]",
        "mov [rcx + 72], rax",
        "movaps [rcx + 80],  xmm6",
        "movaps [rcx + 96],  xmm7",
        "movaps [rcx + 112], xmm8",
        "movaps [rcx + 128], xmm9",
        "movaps [rcx + 144], xmm10",
        "movaps [rcx + 160], xmm11",
        "movaps [rcx + 176], xmm12",
        "movaps [rcx + 192], xmm13",
        "movaps [rcx + 208], xmm14",
        "movaps [rcx + 224], xmm15",
        "mov rax, gs:[0x08]",
        "mov [rcx + 240], rax",
        "mov rax, gs:[0x10]",
        "mov [rcx + 248], rax",
        "mov rax, gs:[0x1478]",
        "mov [rcx + 256], rax",
        "mov rax, rdx",
        "mov rcx, r8",
        "call rax",
        "mov r9, [rsp + 32]",
        "mov [r9], rax",
        "xor eax, eax",
        "add rsp, 40",
        "ret",
        "3:",
        "mov r9, [rsp + 32]",
        "mov [r9], rdx",
        "add rsp, 40",
        "ret",
        ".seh_endproc",
    );
}

/// Executes `body(arg)` on Microsoft `Win64` while recording an unwind landing pad in `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Non-null 16-byte-aligned writable [`MachineContext`] storing the unwind landing pad.
/// * `body` - `extern "C"` function invoked with `arg` in `rcx` and 32-byte `Win64` shadow space.
/// * `arg` - Opaque word passed to `body`.
///
/// # Returns
/// [`ArchCatchOutcome::Returned`] or [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `jmp_ctx` remains 16-byte-aligned, valid, and pinned until `body` returns or unwinds.
#[cfg(all(target_arch = "x86_64", windows))]
pub unsafe fn arch_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
) -> ArchCatchOutcome {
    let mut payload: u64 = 0;
    // SAFETY: Caller guarantees `jmp_ctx` is 16-byte-aligned and valid until `body` returns or unwinds;
    // `payload` resides on `arch_try_call`'s stack frame for the duration of `olang_rt_raw_win64_try_call`.
    let status = unsafe { olang_rt_raw_win64_try_call(jmp_ctx, body, arg, &raw mut payload) };
    if status == 0 {
        ArchCatchOutcome::Returned(payload)
    } else {
        ArchCatchOutcome::Raised(payload)
    }
}

/// Naked `riscv64` (`LP64D` psABI) `try_call` helper (`16`-byte stack frame).
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] storing the unwind landing pad (`a0`).
/// * `body` - `extern "C"` function invoked with `arg` (`a1`).
/// * `arg` - Opaque word passed to `body` (`a2`).
/// * `out_payload` - Non-null writable `*mut u64` receiving the returned or raised payload word (`a3`).
///
/// # Returns
/// `0` on normal return, or `1` when [`arch_restore_context`] unwinds to `3:`.
///
/// # Safety
/// Caller must ensure `jmp_ctx` and `out_payload` remain valid and pinned until `body` returns or unwinds.
#[cfg(target_arch = "riscv64")]
#[unsafe(naked)]
unsafe extern "C" fn olang_rt_raw_riscv64_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
    out_payload: *mut u64,
) -> u64 {
    core::arch::naked_asm!(
        "addi sp, sp, -16",
        "sd a3, 0(sp)",
        "sd ra, 8(sp)",
        "sd ra,  0(a0)",
        "sd sp,  8(a0)",
        "sd s0,  16(a0)",
        "sd s1,  24(a0)",
        "sd s2,  32(a0)",
        "sd s3,  40(a0)",
        "sd s4,  48(a0)",
        "sd s5,  56(a0)",
        "sd s6,  64(a0)",
        "sd s7,  72(a0)",
        "sd s8,  80(a0)",
        "sd s9,  88(a0)",
        "sd s10, 96(a0)",
        "sd s11, 104(a0)",
        "fsd fs0,  112(a0)",
        "fsd fs1,  120(a0)",
        "fsd fs2,  128(a0)",
        "fsd fs3,  136(a0)",
        "fsd fs4,  144(a0)",
        "fsd fs5,  152(a0)",
        "fsd fs6,  160(a0)",
        "fsd fs7,  168(a0)",
        "fsd fs8,  176(a0)",
        "fsd fs9,  184(a0)",
        "fsd fs10, 192(a0)",
        "fsd fs11, 200(a0)",
        "la t0, 3f",
        "sd t0, 208(a0)",
        "mv s1, a0",
        "mv t0, a1",
        "mv a0, a2",
        "jalr ra, t0, 0",
        "ld t1, 0(sp)",
        "sd a0, 0(t1)",
        "li a0, 0",
        "ld s1, 24(s1)",
        "ld ra, 8(sp)",
        "addi sp, sp, 16",
        "ret",
        "3:",
        "ld t1, 0(sp)",
        "sd a1, 0(t1)",
        "ld ra, 8(sp)",
        "addi sp, sp, 16",
        "ret",
    );
}

/// Executes `body(arg)` on `riscv64` while recording an unwind landing pad in `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] storing the unwind landing pad.
/// * `body` - `extern "C"` function invoked with `arg`.
/// * `arg` - Opaque word passed to `body`.
///
/// # Returns
/// [`ArchCatchOutcome::Returned`] or [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `jmp_ctx` remains valid and pinned until `body` returns or unwinds.
#[cfg(target_arch = "riscv64")]
pub unsafe fn arch_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
) -> ArchCatchOutcome {
    let mut payload: u64 = 0;
    // SAFETY: Caller guarantees `jmp_ctx` remains valid until `body` returns or unwinds.
    let status = unsafe { olang_rt_raw_riscv64_try_call(jmp_ctx, body, arg, &raw mut payload) };
    if status == 0 {
        ArchCatchOutcome::Returned(payload)
    } else {
        ArchCatchOutcome::Raised(payload)
    }
}

/// Naked `s390x` ELF `try_call` helper (`176`-byte stack frame preserving the `160`-byte callee register save area).
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] storing the unwind landing pad (`%r2`).
/// * `body` - `extern "C"` function invoked with `arg` (`%r3`).
/// * `arg` - Opaque word passed to `body` (`%r4`).
/// * `out_payload` - Non-null writable `*mut u64` receiving the returned or raised payload word (`%r5`).
///
/// # Returns
/// `0` on normal return, or `1` when [`arch_restore_context`] unwinds to `3:`.
///
/// # Safety
/// Caller must ensure `jmp_ctx` and `out_payload` remain valid and pinned until `body` returns or unwinds.
#[cfg(target_arch = "s390x")]
#[unsafe(naked)]
unsafe extern "C" fn olang_rt_raw_s390x_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
    out_payload: *mut u64,
) -> u64 {
    core::arch::naked_asm!(
        "aghi %r15, -176",
        "stg %r5,  160(%r15)",
        "stg %r14, 168(%r15)",
        "stmg %r6, %r15, 0(%r2)",
        "std %f8,  80(%r2)",
        "std %f9,  88(%r2)",
        "std %f10, 96(%r2)",
        "std %f11, 104(%r2)",
        "std %f12, 112(%r2)",
        "std %f13, 120(%r2)",
        "std %f14, 128(%r2)",
        "std %f15, 136(%r2)",
        "larl %r1, 3f",
        "stg %r1, 144(%r2)",
        "lgr %r6, %r2",
        "lgr %r1, %r3",
        "lgr %r2, %r4",
        "basr %r14, %r1",
        "lg %r1, 160(%r15)",
        "stg %r2, 0(%r1)",
        "lghi %r2, 0",
        "lg %r6, 0(%r6)",
        "lg %r14, 168(%r15)",
        "aghi %r15, 176",
        "br %r14",
        "3:",
        "lg %r1, 160(%r15)",
        "stg %r3, 0(%r1)",
        "lg %r14, 168(%r15)",
        "aghi %r15, 176",
        "br %r14",
    );
}

/// Executes `body(arg)` on `s390x` while recording an unwind landing pad in `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] storing the unwind landing pad.
/// * `body` - `extern "C"` function invoked with `arg`.
/// * `arg` - Opaque word passed to `body`.
///
/// # Returns
/// [`ArchCatchOutcome::Returned`] or [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `jmp_ctx` remains valid and pinned until `body` returns or unwinds.
#[cfg(target_arch = "s390x")]
pub unsafe fn arch_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
) -> ArchCatchOutcome {
    let mut payload: u64 = 0;
    // SAFETY: Caller guarantees `jmp_ctx` remains valid until `body` returns or unwinds.
    let status = unsafe { olang_rt_raw_s390x_try_call(jmp_ctx, body, arg, &raw mut payload) };
    if status == 0 {
        ArchCatchOutcome::Returned(payload)
    } else {
        ArchCatchOutcome::Raised(payload)
    }
}

/// Naked `ppc64le` `ELFv2` `try_call` helper (`48`-byte stack frame preserving `r2` TOC at `24(1)`).
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] storing the unwind landing pad (`r3`).
/// * `body` - `extern "C"` function invoked with `arg` (`r4`).
/// * `arg` - Opaque word passed to `body` (`r5`).
/// * `out_payload` - Non-null writable `*mut u64` receiving the returned or raised payload word (`r6`).
///
/// # Returns
/// `0` on normal return, or `1` when [`arch_restore_context`] unwinds to `3:`.
///
/// # Safety
/// Caller must ensure `jmp_ctx` and `out_payload` remain valid and pinned until `body` returns or unwinds.
#[cfg(target_arch = "powerpc64")]
#[unsafe(naked)]
unsafe extern "C" fn olang_rt_raw_ppc64le_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
    out_payload: *mut u64,
) -> u64 {
    core::arch::naked_asm!(
        "mflr 0",
        "std 0, 16(1)",
        "stdu 1, -48(1)",
        "std 2, 24(1)",
        "std 6, 32(1)",
        "std 1,   0(3)",
        "std 2,   8(3)",
        "std 14,  16(3)",
        "std 15,  24(3)",
        "std 16,  32(3)",
        "std 17,  40(3)",
        "std 18,  48(3)",
        "std 19,  56(3)",
        "std 20,  64(3)",
        "std 21,  72(3)",
        "std 22,  80(3)",
        "std 23,  88(3)",
        "std 24,  96(3)",
        "std 25,  104(3)",
        "std 26,  112(3)",
        "std 27,  120(3)",
        "std 28,  128(3)",
        "std 29,  136(3)",
        "std 30,  144(3)",
        "std 31,  152(3)",
        "stfd 14, 160(3)",
        "stfd 15, 168(3)",
        "stfd 16, 176(3)",
        "stfd 17, 184(3)",
        "stfd 18, 192(3)",
        "stfd 19, 200(3)",
        "stfd 20, 208(3)",
        "stfd 21, 216(3)",
        "stfd 22, 224(3)",
        "stfd 23, 232(3)",
        "stfd 24, 240(3)",
        "stfd 25, 248(3)",
        "stfd 26, 256(3)",
        "stfd 27, 264(3)",
        "stfd 28, 272(3)",
        "stfd 29, 280(3)",
        "stfd 30, 288(3)",
        "stfd 31, 296(3)",
        "std 0,   304(3)",
        "mfcr 11",
        "std 11,  312(3)",
        "bcl 20, 31, 1f",
        "1:",
        "mflr 11",
        "addi 11, 11, (3f - 1b)",
        "std 11,  320(3)",
        "mr 14, 3",
        "mr 12, 4",
        "mr 3,  5",
        "mtctr 12",
        "bctrl",
        "ld 2,  24(1)",
        "ld 11, 32(1)",
        "std 3, 0(11)",
        "li 3,  0",
        "ld 14, 16(14)",
        "addi 1, 1, 48",
        "ld 0,  16(1)",
        "mtlr 0",
        "blr",
        "3:",
        "ld 11, 32(1)",
        "std 4, 0(11)",
        "addi 1, 1, 48",
        "ld 0,  16(1)",
        "mtlr 0",
        "blr",
    );
}

/// Executes `body(arg)` on `ppc64le` `ELFv2` while recording an unwind landing pad in `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] storing the unwind landing pad.
/// * `body` - `extern "C"` function invoked with `arg`.
/// * `arg` - Opaque word passed to `body`.
///
/// # Returns
/// [`ArchCatchOutcome::Returned`] or [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `jmp_ctx` remains valid and pinned until `body` returns or unwinds.
#[cfg(target_arch = "powerpc64")]
pub unsafe fn arch_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
) -> ArchCatchOutcome {
    let mut payload: u64 = 0;
    // SAFETY: Caller guarantees `jmp_ctx` remains valid until `body` returns or unwinds.
    let status = unsafe { olang_rt_raw_ppc64le_try_call(jmp_ctx, body, arg, &raw mut payload) };
    if status == 0 {
        ArchCatchOutcome::Returned(payload)
    } else {
        ArchCatchOutcome::Raised(payload)
    }
}

/// Saves the caller's callee-saved registers, stack pointer, and return address into `*jmp_ctx`
/// (`returns_twice` inline `try ... with` trap header on `aarch64` POSIX).
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] (`field 0` of `ActiveExnTrap`).
///
/// # Returns
/// `0` on initial entry, or `1` when [`arch_restore_context`] unwinds to this call site.
///
/// # Safety
/// Caller must pass a valid 16-byte-aligned `*mut MachineContext` that remains live until popped or unwound.
#[cfg(all(target_arch = "aarch64", not(windows)))]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
#[unsafe(naked)]
pub unsafe extern "C" fn olang_rt_arch_setjmp(jmp_ctx: *mut MachineContext) -> i64 {
    core::arch::naked_asm!(
        "stp x19, x20, [x0, #0]",
        "stp x21, x22, [x0, #16]",
        "stp x23, x24, [x0, #32]",
        "stp x25, x26, [x0, #48]",
        "stp x27, x28, [x0, #64]",
        "stp x29, x30, [x0, #80]",
        "stp d8,  d9,  [x0, #96]",
        "stp d10, d11, [x0, #112]",
        "stp d12, d13, [x0, #128]",
        "stp d14, d15, [x0, #144]",
        "mov x9, sp",
        "stp x9,  x30, [x0, #160]",
        "mov x0, #0",
        "ret",
    );
}

/// Saves the caller's callee-saved registers, stack pointer, `TEB` bounds, and return address into `*jmp_ctx`
/// (`returns_twice` inline `try ... with` trap header on Windows `ARM64`).
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`].
///
/// # Returns
/// `0` on initial entry, or `1` when [`arch_restore_context`] unwinds to this call site.
///
/// # Safety
/// Caller must pass a valid 16-byte-aligned `*mut MachineContext` that remains live until popped or unwound.
#[cfg(all(target_arch = "aarch64", windows))]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
#[unsafe(naked)]
pub unsafe extern "C" fn olang_rt_arch_setjmp(jmp_ctx: *mut MachineContext) -> i64 {
    core::arch::naked_asm!(
        "stp x19, x20, [x0, #0]",
        "stp x21, x22, [x0, #16]",
        "stp x23, x24, [x0, #32]",
        "stp x25, x26, [x0, #48]",
        "stp x27, x28, [x0, #64]",
        "stp x29, x30, [x0, #80]",
        "stp d8,  d9,  [x0, #96]",
        "stp d10, d11, [x0, #112]",
        "stp d12, d13, [x0, #128]",
        "stp d14, d15, [x0, #144]",
        "mov x9, sp",
        "stp x9,  x30, [x0, #160]",
        "ldp x9,  x10, [x18, #0x08]",
        "stp x9,  x10, [x0, #240]",
        "ldr x9,  [x18, #0x1478]",
        "str x9,  [x0, #256]",
        "mov x0, #0",
        "ret",
    );
}

/// Saves the caller's `SysV` `x86_64` callee-saved GPRs, post-`ret` `rsp`, and return `rip` into `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] (`rdi`).
///
/// # Returns
/// `0` on initial entry, or `1` when [`arch_restore_context`] unwinds to this call site.
///
/// # Safety
/// Caller must pass a valid 16-byte-aligned `*mut MachineContext` that remains live until popped or unwound.
#[cfg(all(target_arch = "x86_64", not(windows)))]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
#[unsafe(naked)]
pub unsafe extern "C" fn olang_rt_arch_setjmp(jmp_ctx: *mut MachineContext) -> i64 {
    core::arch::naked_asm!(
        "mov [rdi + 0],  rbx",
        "mov [rdi + 8],  rbp",
        "mov [rdi + 16], r12",
        "mov [rdi + 24], r13",
        "mov [rdi + 32], r14",
        "mov [rdi + 40], r15",
        "lea rax, [rsp + 8]",
        "mov [rdi + 48], rax",
        "mov rax, [rsp]",
        "mov [rdi + 56], rax",
        "xor eax, eax",
        "ret",
    );
}

/// Saves the caller's `Win64` callee-saved GPRs, `xmm6..xmm15`, `TEB` bounds, `rsp`, and `rip` into `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Non-null 16-byte-aligned writable [`MachineContext`] (`rcx`).
///
/// # Returns
/// `0` on initial entry, or `1` when [`arch_restore_context`] unwinds to this call site.
///
/// # Safety
/// Caller must pass a valid 16-byte-aligned `*mut MachineContext` that remains live until popped or unwound.
#[cfg(all(target_arch = "x86_64", windows))]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
#[unsafe(naked)]
pub unsafe extern "C" fn olang_rt_arch_setjmp(jmp_ctx: *mut MachineContext) -> i64 {
    core::arch::naked_asm!(
        "mov [rcx + 0],  rbx",
        "mov [rcx + 8],  rbp",
        "mov [rcx + 16], rdi",
        "mov [rcx + 24], rsi",
        "mov [rcx + 32], r12",
        "mov [rcx + 40], r13",
        "mov [rcx + 48], r14",
        "mov [rcx + 56], r15",
        "lea rax, [rsp + 8]",
        "mov [rcx + 64], rax",
        "mov rax, [rsp]",
        "mov [rcx + 72], rax",
        "movaps [rcx + 80],  xmm6",
        "movaps [rcx + 96],  xmm7",
        "movaps [rcx + 112], xmm8",
        "movaps [rcx + 128], xmm9",
        "movaps [rcx + 144], xmm10",
        "movaps [rcx + 160], xmm11",
        "movaps [rcx + 176], xmm12",
        "movaps [rcx + 192], xmm13",
        "movaps [rcx + 208], xmm14",
        "movaps [rcx + 224], xmm15",
        "mov rax, gs:[0x08]",
        "mov [rcx + 240], rax",
        "mov rax, gs:[0x10]",
        "mov [rcx + 248], rax",
        "mov rax, gs:[0x1478]",
        "mov [rcx + 256], rax",
        "xor eax, eax",
        "ret",
    );
}

/// Saves the caller's `riscv64` (`LP64D`) callee-saved GPRs, FPRs, `sp`, and `ra` into `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] (`a0`).
///
/// # Returns
/// `0` on initial entry, or `1` when [`arch_restore_context`] unwinds to this call site.
///
/// # Safety
/// Caller must pass a valid 16-byte-aligned `*mut MachineContext` that remains live until popped or unwound.
#[cfg(target_arch = "riscv64")]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
#[unsafe(naked)]
pub unsafe extern "C" fn olang_rt_arch_setjmp(jmp_ctx: *mut MachineContext) -> i64 {
    core::arch::naked_asm!(
        "sd ra,  0(a0)",
        "sd sp,  8(a0)",
        "sd s0,  16(a0)",
        "sd s1,  24(a0)",
        "sd s2,  32(a0)",
        "sd s3,  40(a0)",
        "sd s4,  48(a0)",
        "sd s5,  56(a0)",
        "sd s6,  64(a0)",
        "sd s7,  72(a0)",
        "sd s8,  80(a0)",
        "sd s9,  88(a0)",
        "sd s10, 96(a0)",
        "sd s11, 104(a0)",
        "fsd fs0,  112(a0)",
        "fsd fs1,  120(a0)",
        "fsd fs2,  128(a0)",
        "fsd fs3,  136(a0)",
        "fsd fs4,  144(a0)",
        "fsd fs5,  152(a0)",
        "fsd fs6,  160(a0)",
        "fsd fs7,  168(a0)",
        "fsd fs8,  176(a0)",
        "fsd fs9,  184(a0)",
        "fsd fs10, 192(a0)",
        "fsd fs11, 200(a0)",
        "sd ra,  208(a0)",
        "li a0, 0",
        "ret",
    );
}

/// Saves the caller's `s390x` callee-saved `%r6..%r15`, `%f8..%f15`, and return `%r14` into `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] (`%r2`).
///
/// # Returns
/// `0` on initial entry, or `1` when [`arch_restore_context`] unwinds to this call site.
///
/// # Safety
/// Caller must pass a valid 16-byte-aligned `*mut MachineContext` that remains live until popped or unwound.
#[cfg(target_arch = "s390x")]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
#[unsafe(naked)]
pub unsafe extern "C" fn olang_rt_arch_setjmp(jmp_ctx: *mut MachineContext) -> i64 {
    core::arch::naked_asm!(
        "stmg %r6, %r15, 0(%r2)",
        "std %f8,  80(%r2)",
        "std %f9,  88(%r2)",
        "std %f10, 96(%r2)",
        "std %f11, 104(%r2)",
        "std %f12, 112(%r2)",
        "std %f13, 120(%r2)",
        "std %f14, 128(%r2)",
        "std %f15, 136(%r2)",
        "stg %r14, 144(%r2)",
        "lghi %r2, 0",
        "br %r14",
    );
}

/// Saves the caller's `ppc64le` `ELFv2` callee-saved GPRs, FPRs, `sp`, `toc`, `cr`, and `lr` into `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] (`r3`).
///
/// # Returns
/// `0` on initial entry, or `1` when [`arch_restore_context`] unwinds to this call site.
///
/// # Safety
/// Caller must pass a valid 16-byte-aligned `*mut MachineContext` that remains live until popped or unwound.
#[cfg(target_arch = "powerpc64")]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
#[unsafe(naked)]
pub unsafe extern "C" fn olang_rt_arch_setjmp(jmp_ctx: *mut MachineContext) -> i64 {
    core::arch::naked_asm!(
        "mflr 0",
        "mfcr 11",
        "std 1,   0(3)",
        "std 2,   8(3)",
        "std 14,  16(3)",
        "std 15,  24(3)",
        "std 16,  32(3)",
        "std 17,  40(3)",
        "std 18,  48(3)",
        "std 19,  56(3)",
        "std 20,  64(3)",
        "std 21,  72(3)",
        "std 22,  80(3)",
        "std 23,  88(3)",
        "std 24,  96(3)",
        "std 25,  104(3)",
        "std 26,  112(3)",
        "std 27,  120(3)",
        "std 28,  128(3)",
        "std 29,  136(3)",
        "std 30,  144(3)",
        "std 31,  152(3)",
        "stfd 14, 160(3)",
        "stfd 15, 168(3)",
        "stfd 16, 176(3)",
        "stfd 17, 184(3)",
        "stfd 18, 192(3)",
        "stfd 19, 200(3)",
        "stfd 20, 208(3)",
        "stfd 21, 216(3)",
        "stfd 22, 224(3)",
        "stfd 23, 232(3)",
        "stfd 24, 240(3)",
        "stfd 25, 248(3)",
        "stfd 26, 256(3)",
        "stfd 27, 264(3)",
        "stfd 28, 272(3)",
        "stfd 29, 280(3)",
        "stfd 30, 288(3)",
        "stfd 31, 296(3)",
        "std 0,   304(3)",
        "std 11,  312(3)",
        "std 0,   320(3)",
        "li 3,    0",
        "blr",
    );
}

/// WebAssembly stub for `olang_rt_arch_setjmp` (Wasm uses `olang_rt_wasm_try_inline` / `try_table`).
///
/// # Arguments
/// * `_jmp_ctx` - Ignored context pointer on WebAssembly.
///
/// # Returns
/// Always `0`.
///
/// # Safety
/// Safe no-op on WebAssembly.
#[cfg(target_family = "wasm")]
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub const unsafe extern "C" fn olang_rt_arch_setjmp(_jmp_ctx: *mut MachineContext) -> i64 {
    0
}

/// Unwinds non-locally to an active [`arch_try_call`] landing pad stored in `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Active [`MachineContext`] initialized by an enclosing [`arch_try_call`].
/// * `raised_payload` - 64-bit exception `value` word delivered as [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `jmp_ctx` was populated by a still-live enclosing [`arch_try_call`] frame on
/// the current stack and no Rust `Drop` destructors require unwinding across intermediate frames.
#[cfg(all(target_arch = "aarch64", not(windows)))]
pub unsafe fn arch_restore_context(jmp_ctx: *const MachineContext, raised_payload: u64) -> ! {
    // SAFETY: Restores the exact callee-saved registers + `sp` saved by `arch_try_call` and jumps to `3f`.
    unsafe {
        core::arch::asm!(
            "ldp x19, x20, [x0, #0]",
            "ldp x21, x22, [x0, #16]",
            "ldp x23, x24, [x0, #32]",
            "ldp x25, x26, [x0, #48]",
            "ldp x27, x28, [x0, #64]",
            "ldp x29, x30, [x0, #80]",
            "ldp d8,  d9,  [x0, #96]",
            "ldp d10, d11, [x0, #112]",
            "ldp d12, d13, [x0, #128]",
            "ldp d14, d15, [x0, #144]",
            "ldp x9,  x10, [x0, #160]",
            "mov sp, x9",
            "mov x0, #1",
            "br x10",
            in("x0") jmp_ctx,
            in("x1") raised_payload,
            options(noreturn),
        );
    }
}

/// Unwinds non-locally on Windows `ARM64` to an active [`arch_try_call`] landing pad stored in `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Active [`MachineContext`] initialized by an enclosing [`arch_try_call`].
/// * `raised_payload` - 64-bit exception `value` word delivered as [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `jmp_ctx` was populated by a still-live enclosing [`arch_try_call`] frame.
#[cfg(all(target_arch = "aarch64", windows))]
pub unsafe fn arch_restore_context(jmp_ctx: *const MachineContext, raised_payload: u64) -> ! {
    // SAFETY: Restores `NT_TIB` bounds via `x18` without raising `StackLimit` on same-stack unwinds
    // (preserving Windows guard-page commit watermarks for `__chkstk`), then restores registers and `sp`.
    unsafe {
        core::arch::asm!(
            "ldp x9,  x10, [x0, #240]",
            "ldr x11, [x18, #0x08]",
            "cmp x9,  x11",
            "b.eq 2f",
            "stp x9,  x10, [x18, #0x08]",
            "ldr x9,  [x0, #256]",
            "str x9,  [x18, #0x1478]",
            "b 3f",
            "2:",
            "ldr x11, [x18, #0x10]",
            "cmp x10, x11",
            "b.hs 3f",
            "str x10, [x18, #0x10]",
            "3:",
            "ldp x19, x20, [x0, #0]",
            "ldp x21, x22, [x0, #16]",
            "ldp x23, x24, [x0, #32]",
            "ldp x25, x26, [x0, #48]",
            "ldp x27, x28, [x0, #64]",
            "ldp x29, x30, [x0, #80]",
            "ldp d8,  d9,  [x0, #96]",
            "ldp d10, d11, [x0, #112]",
            "ldp d12, d13, [x0, #128]",
            "ldp d14, d15, [x0, #144]",
            "ldp x9,  x10, [x0, #160]",
            "mov sp, x9",
            "mov x0, #1",
            "br x10",
            in("x0") jmp_ctx,
            in("x1") raised_payload,
            options(noreturn),
        );
    }
}

/// Unwinds non-locally on `SysV` `x86_64` to an active [`arch_try_call`] landing pad stored in `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Active [`MachineContext`] initialized by an enclosing [`arch_try_call`].
/// * `raised_payload` - 64-bit exception `value` word delivered as [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `jmp_ctx` was populated by a still-live enclosing [`arch_try_call`] frame.
#[cfg(all(target_arch = "x86_64", not(windows)))]
pub unsafe fn arch_restore_context(jmp_ctx: *const MachineContext, raised_payload: u64) -> ! {
    // SAFETY: Restores `SysV` callee-saved registers + `rsp` saved by `arch_try_call` and jumps to `3f`.
    unsafe {
        core::arch::asm!(
            "mov rbx, [rdi + 0]",
            "mov rbp, [rdi + 8]",
            "mov r12, [rdi + 16]",
            "mov r13, [rdi + 24]",
            "mov r14, [rdi + 32]",
            "mov r15, [rdi + 40]",
            "mov rsp, [rdi + 48]",
            "mov rcx, [rdi + 56]",
            "mov eax, 1",
            "mov rdx, rsi",
            "jmp rcx",
            in("rdi") jmp_ctx,
            in("rsi") raised_payload,
            options(noreturn),
        );
    }
}

/// Unwinds non-locally on Microsoft `Win64` to an active [`arch_try_call`] landing pad stored in `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Active 16-byte-aligned [`MachineContext`] initialized by an enclosing [`arch_try_call`].
/// * `raised_payload` - 64-bit exception `value` word delivered as [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `jmp_ctx` was populated by a still-live enclosing [`arch_try_call`] frame.
#[cfg(all(target_arch = "x86_64", windows))]
pub unsafe fn arch_restore_context(jmp_ctx: *const MachineContext, raised_payload: u64) -> ! {
    // SAFETY: Restores `NT_TIB` stack bounds before `rsp` without raising `TEB.NtTib.StackLimit` (`gs:[0x10]`)
    // on same-stack unwinds after OS guard-page expansion (preventing `vcruntime!__chkstk` from probing into
    // live caller stack frames), then restores `xmm6..xmm15` and `Win64` GPRs and jumps to `3f`.
    unsafe {
        core::arch::asm!(
            "mov rax, [rcx + 240]",
            "cmp rax, gs:[0x08]",
            "je 2f",
            "mov gs:[0x08], rax",
            "mov rax, [rcx + 248]",
            "mov gs:[0x10], rax",
            "mov rax, [rcx + 256]",
            "mov gs:[0x1478], rax",
            "jmp 3f",
            "2:",
            "mov rax, [rcx + 248]",
            "cmp rax, gs:[0x10]",
            "jae 3f",
            "mov gs:[0x10], rax",
            "3:",
            "movaps xmm6,  [rcx + 80]",
            "movaps xmm7,  [rcx + 96]",
            "movaps xmm8,  [rcx + 112]",
            "movaps xmm9,  [rcx + 128]",
            "movaps xmm10, [rcx + 144]",
            "movaps xmm11, [rcx + 160]",
            "movaps xmm12, [rcx + 176]",
            "movaps xmm13, [rcx + 192]",
            "movaps xmm14, [rcx + 208]",
            "movaps xmm15, [rcx + 224]",
            "mov rbx, [rcx + 0]",
            "mov rbp, [rcx + 8]",
            "mov rdi, [rcx + 16]",
            "mov rsi, [rcx + 24]",
            "mov r12, [rcx + 32]",
            "mov r13, [rcx + 40]",
            "mov r14, [rcx + 48]",
            "mov r15, [rcx + 56]",
            "mov rsp, [rcx + 64]",
            "mov r8,  [rcx + 72]",
            "mov eax, 1",
            "jmp r8",
            in("rcx") jmp_ctx,
            in("rdx") raised_payload,
            options(noreturn),
        );
    }
}

/// Unwinds non-locally on `riscv64` (`LP64D` psABI) to an active [`arch_try_call`] landing pad stored in `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Active [`MachineContext`] initialized by an enclosing [`arch_try_call`].
/// * `raised_payload` - 64-bit exception `value` word delivered as [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `jmp_ctx` was populated by a still-live enclosing [`arch_try_call`] frame.
#[cfg(target_arch = "riscv64")]
pub unsafe fn arch_restore_context(jmp_ctx: *const MachineContext, raised_payload: u64) -> ! {
    // SAFETY: Restores `riscv64` callee-saved registers + `sp` saved by `arch_try_call` and jumps to `3f`.
    unsafe {
        core::arch::asm!(
            "ld ra,  0(a0)",
            "ld sp,  8(a0)",
            "ld s0,  16(a0)",
            "ld s1,  24(a0)",
            "ld s2,  32(a0)",
            "ld s3,  40(a0)",
            "ld s4,  48(a0)",
            "ld s5,  56(a0)",
            "ld s6,  64(a0)",
            "ld s7,  72(a0)",
            "ld s8,  80(a0)",
            "ld s9,  88(a0)",
            "ld s10, 96(a0)",
            "ld s11, 104(a0)",
            "fld fs0,  112(a0)",
            "fld fs1,  120(a0)",
            "fld fs2,  128(a0)",
            "fld fs3,  136(a0)",
            "fld fs4,  144(a0)",
            "fld fs5,  152(a0)",
            "fld fs6,  160(a0)",
            "fld fs7,  168(a0)",
            "fld fs8,  176(a0)",
            "fld fs9,  184(a0)",
            "fld fs10, 192(a0)",
            "fld fs11, 200(a0)",
            "ld t0, 208(a0)",
            "li a0, 1",
            "jr t0",
            in("a0") jmp_ctx,
            in("a1") raised_payload,
            options(noreturn),
        );
    }
}

/// Unwinds non-locally on `s390x` ELF to an active [`arch_try_call`] landing pad stored in `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Active [`MachineContext`] initialized by an enclosing [`arch_try_call`].
/// * `raised_payload` - 64-bit exception `value` word delivered as [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `jmp_ctx` was populated by a still-live enclosing [`arch_try_call`] frame.
#[cfg(target_arch = "s390x")]
pub unsafe fn arch_restore_context(jmp_ctx: *const MachineContext, raised_payload: u64) -> ! {
    // SAFETY: Restores `s390x` `%f8..%f15` and `%r6..%r15` saved by `arch_try_call` and jumps to `3f`
    // with `%r2 = 1` and `%r3 = raised_payload`.
    unsafe {
        core::arch::asm!(
            "ld %f8,  80(%r2)",
            "ld %f9,  88(%r2)",
            "ld %f10, 96(%r2)",
            "ld %f11, 104(%r2)",
            "ld %f12, 112(%r2)",
            "ld %f13, 120(%r2)",
            "ld %f14, 128(%r2)",
            "ld %f15, 136(%r2)",
            "lg %r1, 144(%r2)",
            "lmg %r6, %r15, 0(%r2)",
            "lghi %r2, 1",
            "br %r1",
            in("r2") jmp_ctx,
            in("r3") raised_payload,
            options(noreturn),
        );
    }
}

/// Unwinds non-locally on `ppc64le` `ELFv2` to an active [`arch_try_call`] landing pad stored in `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Active [`MachineContext`] initialized by an enclosing [`arch_try_call`].
/// * `raised_payload` - 64-bit exception `value` word delivered as [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `jmp_ctx` was populated by a still-live enclosing [`arch_try_call`] frame.
#[cfg(target_arch = "powerpc64")]
pub unsafe fn arch_restore_context(jmp_ctx: *const MachineContext, raised_payload: u64) -> ! {
    // SAFETY: Restores `ppc64le` `r1`, `r2` TOC, `r14..r31`, `f14..f31`, `lr`, `cr`, and branches to `3f`
    // with `r3 = 1` and `r4 = raised_payload`.
    unsafe {
        core::arch::asm!(
            "ld 2,    8(3)",
            "ld 14,   16(3)",
            "ld 15,   24(3)",
            "ld 16,   32(3)",
            "ld 17,   40(3)",
            "ld 18,   48(3)",
            "ld 19,   56(3)",
            "ld 20,   64(3)",
            "ld 21,   72(3)",
            "ld 22,   80(3)",
            "ld 23,   88(3)",
            "ld 24,   96(3)",
            "ld 25,   104(3)",
            "ld 26,   112(3)",
            "ld 27,   120(3)",
            "ld 28,   128(3)",
            "ld 29,   136(3)",
            "ld 30,   144(3)",
            "ld 31,   152(3)",
            "lfd 14,  160(3)",
            "lfd 15,  168(3)",
            "lfd 16,  176(3)",
            "lfd 17,  184(3)",
            "lfd 18,  192(3)",
            "lfd 19,  200(3)",
            "lfd 20,  208(3)",
            "lfd 21,  216(3)",
            "lfd 22,  224(3)",
            "lfd 23,  232(3)",
            "lfd 24,  240(3)",
            "lfd 25,  248(3)",
            "lfd 26,  256(3)",
            "lfd 27,  264(3)",
            "lfd 28,  272(3)",
            "lfd 29,  280(3)",
            "lfd 30,  288(3)",
            "lfd 31,  296(3)",
            "ld 0,    304(3)",
            "mtlr 0",
            "ld 0,    312(3)",
            "mtcrf 0x38, 0",
            "ld 12,   320(3)",
            "mtctr 12",
            "ld 1,    0(3)",
            "li 3,    1",
            "bctr",
            in("r3") jmp_ctx,
            in("r4") raised_payload,
            options(noreturn),
        );
    }
}

/// Converts a function pointer `unsafe extern "C" fn() -> !` to its raw 64-bit code address without `as`.
///
/// # Arguments
/// * `func` - Naked entry trampoline pointer.
///
/// # Returns
/// 64-bit virtual address.
#[cfg(not(target_family = "wasm"))]
fn naked_fn_addr(func: unsafe extern "C" fn() -> !) -> u64 {
    // SAFETY: On 64-bit `aarch64` and `x86_64`, thin `extern "C" fn` pointers have identical 8-byte size and alignment as `u64`.
    unsafe { core::ptr::from_ref(&func).cast::<u64>().read() }
}

/// Converts a [`FiberEntryFn`] (`extern "C" fn(usize) -> !`) to its raw 64-bit code address without `as`.
///
/// # Arguments
/// * `func` - Fiber entry function pointer.
///
/// # Returns
/// 64-bit virtual address.
#[cfg(not(target_family = "wasm"))]
fn fiber_entry_fn_addr(func: FiberEntryFn) -> u64 {
    // SAFETY: On 64-bit `aarch64` and `x86_64`, thin `extern "C" fn` pointers have identical 8-byte size and alignment as `u64`.
    unsafe { core::ptr::from_ref(&func).cast::<u64>().read() }
}

/// Initializes a [`MachineContext`] for the current host CPU and OS ABI (`aarch64` or `x86_64`).
///
/// # Arguments
/// * `stack_base` - 16-byte-aligned base pointer of the usable fiber stack buffer.
/// * `stack_byte_len` - Stack buffer capacity in bytes (`>= MIN_FIBER_STACK_BYTES`).
/// * `entry` - [`FiberEntryFn`] invoked when the context is first switched into.
/// * `arg` - Opaque word passed to `entry`.
///
/// # Returns
/// Host-configured [`MachineContext`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `stack_base` or `stack_byte_len` is invalid.
#[cfg(not(target_family = "wasm"))]
pub fn init_host_machine_context(
    stack_base: *mut u8,
    stack_byte_len: usize,
    entry: FiberEntryFn,
    arg: usize,
) -> OlangResult<MachineContext> {
    let tramp_pc = naked_fn_addr(host_fiber_entry_trampoline);
    let entry_addr = fiber_entry_fn_addr(entry);
    let arg_u64 = u64::try_from(arg).unwrap_or(0);

    #[cfg(all(target_arch = "aarch64", not(windows)))]
    {
        MachineContext::init_aarch64_layout(
            stack_base.addr(),
            stack_byte_len,
            tramp_pc,
            entry_addr,
            arg_u64,
        )
    }
    #[cfg(all(target_arch = "aarch64", windows))]
    {
        MachineContext::init_aarch64_win_layout(
            stack_base.addr(),
            0,
            stack_byte_len,
            tramp_pc,
            entry_addr,
            arg_u64,
        )
    }
    #[cfg(all(target_arch = "x86_64", not(windows)))]
    {
        MachineContext::init_x86_64_layout(
            stack_base.addr(),
            stack_byte_len,
            tramp_pc,
            entry_addr,
            arg_u64,
        )
    }
    #[cfg(all(target_arch = "x86_64", windows))]
    {
        MachineContext::init_x86_64_win64_layout(
            stack_base.addr(),
            0,
            stack_byte_len,
            tramp_pc,
            entry_addr,
            arg_u64,
        )
    }
    #[cfg(target_arch = "riscv64")]
    {
        MachineContext::init_riscv64_layout(
            stack_base.addr(),
            stack_byte_len,
            tramp_pc,
            entry_addr,
            arg_u64,
        )
    }
    #[cfg(target_arch = "s390x")]
    {
        MachineContext::init_s390x_layout(
            stack_base.addr(),
            stack_byte_len,
            tramp_pc,
            entry_addr,
            arg_u64,
        )
    }
    #[cfg(target_arch = "powerpc64")]
    {
        MachineContext::init_ppc64le_layout(
            stack_base.addr(),
            stack_byte_len,
            tramp_pc,
            entry_addr,
            arg_u64,
        )
    }
}

/// Reads the calling Windows thread's active `NT_TIB` `[StackBase, StackLimit, DeallocationStack]` words.
///
/// # Returns
/// Triple `(stack_base, stack_limit, deallocation_stack)` from the calling thread's `TEB`.
#[cfg(windows)]
fn read_current_win32_teb_stack_bounds() -> (u64, u64, u64) {
    let stack_base: u64;
    let stack_limit: u64;
    let dealloc_stack: u64;
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Reading the calling thread's `TEB` via `gs:[0x08]`, `gs:[0x10]`, `gs:[0x1478]` is side-effect-free.
    unsafe {
        core::arch::asm!(
            "mov {0}, gs:[0x08]",
            "mov {1}, gs:[0x10]",
            "mov {2}, gs:[0x1478]",
            out(reg) stack_base,
            out(reg) stack_limit,
            out(reg) dealloc_stack,
            options(nostack, preserves_flags, readonly),
        );
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `x18` always points to the calling thread's `TEB` on Windows `ARM64`.
    unsafe {
        core::arch::asm!(
            "ldr {0}, [x18, #0x08]",
            "ldr {1}, [x18, #0x10]",
            "ldr {2}, [x18, #0x1478]",
            out(reg) stack_base,
            out(reg) stack_limit,
            out(reg) dealloc_stack,
            options(nostack, preserves_flags, readonly),
        );
    }
    (stack_base, stack_limit, dealloc_stack)
}

/// Snapshot of a paused fiber [`MachineContext`] paired with its optional live mutable heap address.
type PausedContextEntry = (MachineContext, Option<usize>);

/// Keyed map from paused fiber `saved_sp` addresses to [`PausedContextEntry`] descriptors.
type PausedContextMap = BTreeMap<usize, PausedContextEntry>;

/// Global index mapping paused fiber `saved_sp` addresses to [`PausedContextEntry`] records.
///
/// Enables GC unwinders to virtually unwind paused fiber stacks and relocate heap pointers residing
/// directly inside suspended fiber [`MachineContext::words`] callee-saved GPR slots.
static PAUSED_CONTEXTS_BY_SP: OnceLock<Mutex<PausedContextMap>> = OnceLock::new();

/// Extracts the architecture stack pointer (`sp` / `rsp` / `%r15` / `r1`) saved inside `mc`.
///
/// # Arguments
/// * `mc` - Saved [`MachineContext`].
///
/// # Returns
/// Saved stack pointer (`0` if uninitialized).
#[cfg(not(target_family = "wasm"))]
#[must_use]
pub fn extract_machine_context_sp(mc: &MachineContext) -> usize {
    mc.extract_sp_for_arch(StackMapArch::current_host())
}

/// Extracts the architecture frame pointer (`x29` / `rbp` / `s0` / `%r11` / `r31`) saved inside `mc`.
///
/// # Arguments
/// * `mc` - Saved [`MachineContext`].
///
/// # Returns
/// Saved frame pointer (`0` if uninitialized).
#[cfg(not(target_family = "wasm"))]
#[must_use]
pub fn extract_machine_context_fp(mc: &MachineContext) -> usize {
    mc.extract_fp_for_arch(StackMapArch::current_host())
}

/// Returns the global paused [`MachineContext`] index keyed by stack pointer (`low_sp`).
///
/// # Returns
/// Static mutex-guarded `BTreeMap<usize, (MachineContext, Option<usize>)>`.
fn paused_contexts_table() -> &'static Mutex<BTreeMap<usize, (MachineContext, Option<usize>)>> {
    PAUSED_CONTEXTS_BY_SP.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Records `mc` under non-zero `sp` in the global paused-context index without a pinned mutable slot address.
///
/// # Arguments
/// * `sp` - Paused stack pointer (`low_sp`).
/// * `mc` - Saved [`MachineContext`] at `sp`.
pub fn record_paused_context_for_sp(sp: usize, mc: MachineContext) {
    if sp != 0 {
        let mut map = paused_contexts_table()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev_ptr = map
            .get(&sp)
            .and_then(|(old_mc, ptr)| (*old_mc == mc).then_some(*ptr))
            .flatten();
        let _ = map.insert(sp, (mc, prev_ptr));
    }
}

/// Records `mc` together with its live heap-pinned `mc_mut_ptr` under non-zero `sp` so GC unwinders
/// can relocate heap pointers residing inside `(*mc_mut_ptr).words` in place during minor GC and `Gc.compact`.
///
/// # Arguments
/// * `sp` - Paused stack pointer (`low_sp`).
/// * `mc` - Saved [`MachineContext`] snapshot at `sp`.
/// * `mc_mut_ptr` - Nullable live mutable pointer to the pinned [`MachineContext`] owning `mc`.
pub fn record_paused_context_with_ptr_for_sp(
    sp: usize,
    mc: MachineContext,
    mc_mut_ptr: *mut MachineContext,
) {
    if sp != 0 {
        let addr_opt = (!mc_mut_ptr.is_null()).then(|| mc_mut_ptr.expose_provenance());
        let mut map = paused_contexts_table()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = map.insert(sp, (mc, addr_opt));
    }
}

/// Removes any cached [`MachineContext`] associated with `sp` when a fiber context is destroyed.
///
/// # Arguments
/// * `sp` - Paused stack pointer (`low_sp`) to evict.
pub fn remove_paused_context_for_sp(sp: usize) {
    if sp != 0 {
        let mut map = paused_contexts_table()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = map.remove(&sp);
    }
}

/// Captures the calling `aarch64` activation's CSRs, `sp`, `x29`, and `x30 - 4` into `*out` without switching stacks.
///
/// # Arguments
/// * `out` - Non-null 16-byte-aligned destination [`MachineContext`].
///
/// # Safety
/// Caller must ensure `out` points to a valid writable [`MachineContext`].
#[cfg(target_arch = "aarch64")]
#[unsafe(naked)]
pub(crate) unsafe extern "C" fn capture_caller_mc_raw(out: *mut MachineContext) {
    core::arch::naked_asm!(
        "stp x19, x20, [x0, #0]",
        "stp x21, x22, [x0, #16]",
        "stp x23, x24, [x0, #32]",
        "stp x25, x26, [x0, #48]",
        "stp x27, x28, [x0, #64]",
        "stp x29, x30, [x0, #80]",
        "mov x9, sp",
        "sub x10, x30, #4",
        "stp x9,  x10, [x0, #160]",
        "ret",
    );
}

/// Captures the calling `x86_64` SysV activation's CSRs, `rsp + 8`, `rbp`, and `[rsp] - 1` into `*out`.
///
/// # Arguments
/// * `out` - Non-null 16-byte-aligned destination [`MachineContext`].
///
/// # Safety
/// Caller must ensure `out` points to a valid writable [`MachineContext`].
#[cfg(all(target_arch = "x86_64", not(windows)))]
#[unsafe(naked)]
pub(crate) unsafe extern "C" fn capture_caller_mc_raw(out: *mut MachineContext) {
    core::arch::naked_asm!(
        "mov [rdi + 0],  rbx",
        "mov [rdi + 8],  rbp",
        "mov [rdi + 16], r12",
        "mov [rdi + 24], r13",
        "mov [rdi + 32], r14",
        "mov [rdi + 40], r15",
        "lea rax, [rsp + 8]",
        "mov [rdi + 48], rax",
        "mov rax, [rsp]",
        "sub rax, 1",
        "mov [rdi + 56], rax",
        "ret",
    );
}

/// Captures the calling `x86_64` Win64 activation's CSRs, `rsp + 8`, `rbp`, and `[rsp] - 1` into `*out`.
///
/// # Arguments
/// * `out` - Non-null 16-byte-aligned destination [`MachineContext`].
///
/// # Safety
/// Caller must ensure `out` points to a valid writable [`MachineContext`].
#[cfg(all(target_arch = "x86_64", windows))]
#[unsafe(naked)]
pub(crate) unsafe extern "C" fn capture_caller_mc_raw(out: *mut MachineContext) {
    core::arch::naked_asm!(
        "mov [rcx + 0],  rbx",
        "mov [rcx + 8],  rbp",
        "mov [rcx + 16], rdi",
        "mov [rcx + 24], rsi",
        "mov [rcx + 32], r12",
        "mov [rcx + 40], r13",
        "mov [rcx + 48], r14",
        "mov [rcx + 56], r15",
        "lea rax, [rsp + 8]",
        "mov [rcx + 64], rax",
        "mov rax, [rsp]",
        "sub rax, 1",
        "mov [rcx + 72], rax",
        "ret",
    );
}

/// Captures the calling `riscv64` activation's CSRs, `sp`, `s0`, and `ra - 4` into `*out`.
///
/// # Arguments
/// * `out` - Non-null 16-byte-aligned destination [`MachineContext`].
///
/// # Safety
/// Caller must ensure `out` points to a valid writable [`MachineContext`].
#[cfg(target_arch = "riscv64")]
#[unsafe(naked)]
pub(crate) unsafe extern "C" fn capture_caller_mc_raw(out: *mut MachineContext) {
    core::arch::naked_asm!(
        "sd ra,  0(a0)",
        "sd sp,  8(a0)",
        "sd s0,  16(a0)",
        "sd s1,  24(a0)",
        "sd s2,  32(a0)",
        "sd s3,  40(a0)",
        "sd s4,  48(a0)",
        "sd s5,  56(a0)",
        "sd s6,  64(a0)",
        "sd s7,  72(a0)",
        "sd s8,  80(a0)",
        "sd s9,  88(a0)",
        "sd s10, 96(a0)",
        "sd s11, 104(a0)",
        "addi t0, ra, -4",
        "sd t0, 208(a0)",
        "ret",
    );
}

/// Fallback no-op snapshot on shadow-stack architectures (`s390x`, `ppc64le`, `wasm`).
///
/// # Arguments
/// * `out` - Destination [`MachineContext`] pointer.
///
/// # Safety
/// Caller must ensure `out` is non-null when dereferenced.
#[cfg(not(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_arch = "riscv64"
)))]
pub(crate) unsafe extern "C" fn capture_caller_mc_raw(out: *mut MachineContext) {
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    let _ = out;
}

/// Captures the live `(sp, MachineContext)` of the calling STW safepoint frame in place.
///
/// Expands directly inside the caller frame (`poll_safepoint`, `run_stw_handshake`, or
/// `capture_blocking_caller_paused_context`) so the captured `sp`, `fp`, and `pc` belong directly to
/// the pinned caller frame rather than a transient helper activation.
macro_rules! capture_safepoint_paused_context_in_place {
    ($mc:expr) => {{
        let mc_ref: &mut $crate::arch::MachineContext = $mc;
        // SAFETY: `mc_ref` is a live 16-byte-aligned `MachineContext` on the calling thread's stack.
        unsafe { $crate::arch::capture_caller_mc_raw(core::ptr::from_mut(mc_ref)) };
        #[cfg(not(target_family = "wasm"))]
        {
            $crate::arch::extract_machine_context_sp(mc_ref)
        }
        #[cfg(target_family = "wasm")]
        {
            0_usize
        }
    }};
}
pub(crate) use capture_safepoint_paused_context_in_place;

/// Captures a paused `(outer_sp, Some(MachineContext))` at the frozen caller above a blocking C call.
///
/// Steps above `caml_release_runtime_system` to avoid stack-frame mutation races while the blocking C
/// call executes below `outer_sp`.
///
/// # Arguments
/// * `fallback_sp` - Fallback stack pointer inside `caml_release_runtime_system` if FP stepping stops early.
/// * `stack_bounds` - Active `(stack_base, stack_top)` interval of the calling thread/fiber.
///
/// # Returns
/// Pair `(effective_low_sp, optional_paused_mc)`.
#[inline(never)]
#[must_use]
pub fn capture_blocking_caller_paused_context(
    fallback_sp: usize,
    stack_bounds: (usize, usize),
) -> (usize, Option<MachineContext>) {
    #[cfg(target_family = "wasm")]
    {
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
        let _ = stack_bounds;
        (fallback_sp, None)
    }
    #[cfg(not(target_family = "wasm"))]
    {
        let mut rel_mc = MachineContext {
            words: [0_u64; MACHINE_CONTEXT_WORDS],
        };
        let rel_sp = capture_safepoint_paused_context_in_place!(&mut rel_mc);
        unwind_blocking_caller_from_captured_mc(
            StackMapArch::current_host(),
            rel_sp,
            &rel_mc,
            fallback_sp,
            stack_bounds,
        )
    }
}

/// Steps 3 frame-pointer records above a captured safepoint [`MachineContext`] to locate the
/// frozen OCaml caller frame above `caml_release_runtime_system`.
///
/// # Arguments
/// * `host_arch` - Target [`StackMapArch`] governing [`MachineContext`] and FP record layout.
/// * `rel_sp` - Stack pointer extracted from `rel_mc` (`0` when unavailable).
/// * `rel_mc` - Captured safepoint [`MachineContext`] of `capture_blocking_caller_paused_context`.
/// * `fallback_sp` - Fallback stack pointer returned when FP stepping terminates early.
/// * `stack_bounds` - Active `(stack_base, stack_top)` interval of the calling thread or fiber.
///
/// # Returns
/// Pair `(effective_low_sp, optional_paused_mc)`.
#[must_use]
pub fn unwind_blocking_caller_from_captured_mc(
    host_arch: StackMapArch,
    rel_sp: usize,
    rel_mc: &MachineContext,
    fallback_sp: usize,
    stack_bounds: (usize, usize),
) -> (usize, Option<MachineContext>) {
    if rel_sp == 0 || stack_bounds.0 >= stack_bounds.1 {
        return (fallback_sp, None);
    }
    let mut state =
        crate::eh_frame::DwarfUnwindRegs::from_machine_context_for_arch(host_arch, rel_mc);
    let mut csrs = [None; crate::eh_frame::DWARF_REG_FILE_LEN];
    let read_low = rel_sp.min(stack_bounds.0);
    // SAFETY: `[read_low .. stack_bounds.1)` is the caller-validated readable stack interval.
    let read_stack = |addr: usize| unsafe {
        crate::gc_minor::read_aligned_stack_u64(addr, read_low, stack_bounds.1)
    };
    let Some(_rel_fn_frame) = crate::eh_frame::unwind_fp_record_fallback(
        &mut state,
        &mut csrs,
        (read_low, stack_bounds.1),
        &read_stack,
    ) else {
        return (fallback_sp, None);
    };
    let Some(_blocking_fn_frame) = crate::eh_frame::unwind_fp_record_fallback(
        &mut state,
        &mut csrs,
        (read_low, stack_bounds.1),
        &read_stack,
    ) else {
        return (fallback_sp, None);
    };
    let Some(frozen_caller) = crate::eh_frame::unwind_fp_record_fallback(
        &mut state,
        &mut csrs,
        (read_low, stack_bounds.1),
        &read_stack,
    ) else {
        return (fallback_sp, None);
    };
    let frozen_mc = MachineContext::from_pc_sp_fp_lr_for_arch(
        host_arch,
        frozen_caller.return_pc.saturating_sub(1),
        frozen_caller.call_sp,
        frozen_caller.frame_fp,
        frozen_caller.return_pc,
    );
    (frozen_caller.call_sp, Some(frozen_mc))
}

/// Looks up the saved [`MachineContext`] of a paused fiber whose stack begins at `sp`.
///
/// # Arguments
/// * `sp` - Lower stack address (`low_sp`) of a candidate fiber scan interval.
///
/// # Returns
/// `Some(MachineContext)` if `sp` belongs to a registered paused fiber, else `None`.
#[must_use]
pub fn lookup_paused_context_by_sp(sp: usize) -> Option<MachineContext> {
    lookup_paused_context_entry_by_sp(sp).map(|(mc, _)| mc)
}

/// Looks up `(MachineContext, Option<live_mc_mut_addr>)` for a paused fiber whose stack begins at `sp`.
///
/// # Arguments
/// * `sp` - Lower stack address (`low_sp`) of a candidate fiber scan interval.
///
/// # Returns
/// `Some((mc, optional_mc_mut_addr))` when `sp` is registered, else `None`.
#[must_use]
pub fn lookup_paused_context_entry_by_sp(sp: usize) -> Option<(MachineContext, Option<usize>)> {
    let map = paused_contexts_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    map.get(&sp).copied()
}

/// Looks up the live mutable [`MachineContext`] base address (`usize` with exposed provenance) for `sp`.
///
/// # Arguments
/// * `sp` - Lower stack address (`low_sp`) of a paused fiber.
///
/// # Returns
/// `Some(mc_mut_addr)` when `sp` has a live pinned [`MachineContext`] pointer registered, else `None`.
#[must_use]
pub fn lookup_paused_context_mut_addr_by_sp(sp: usize) -> Option<usize> {
    lookup_paused_context_entry_by_sp(sp).and_then(|(_, ptr_opt)| ptr_opt)
}

/// Checks whether `slot_addr` is an 8-byte-aligned word inside the live [`MachineContext`] registered for `low_sp`.
///
/// # Arguments
/// * `low_sp` - Paused fiber stack lower bound (`sp` key in the paused-context registry).
/// * `slot_addr` - Candidate 8-byte-aligned CSR slot virtual address.
///
/// # Returns
/// `true` iff `low_sp` has a live `mc_mut_addr` and `[slot_addr .. slot_addr + 8)` lies within that [`MachineContext`].
#[must_use]
pub fn is_paused_context_word_slot(low_sp: usize, slot_addr: usize) -> bool {
    let Some(mc_addr) = lookup_paused_context_mut_addr_by_sp(low_sp) else {
        return false;
    };
    let mc_end = mc_addr.saturating_add(size_of::<MachineContext>());
    slot_addr.trailing_zeros() >= 3 && slot_addr >= mc_addr && slot_addr.saturating_add(8) <= mc_end
}

/// Active WebAssembly non-local OCaml exception transport mechanism.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WasmEhMode {
    /// Portable MVP fallback unwinding via an [`wasm_fiber::AsyncifyVtable`] or trap context slot.
    #[default]
    AsyncifyUnwind,
    /// Zero-cost native WebAssembly Exception Handling (`try_table` / `throw $__olang_caml_exn`).
    NativeWasmTag,
}

/// Body callback signature passed to [`arch_try_call`] and [`WasmTryCallHook`].
pub type WasmTryBodyFn = extern "C" fn(usize) -> u64;

/// Registered native Wasm EH `try_table (catch $__olang_caml_exn ...)` trampoline hook.
///
/// Invokes `body(arg)`, writes the returned or caught `u64` word into `*out_payload`, and returns
/// `0` on normal return or non-zero (`1`) when `$__olang_caml_exn` was caught.
pub type WasmTryCallHook = unsafe extern "C" fn(
    jmp_ctx: *mut MachineContext,
    body: WasmTryBodyFn,
    arg: usize,
    out_payload: *mut u64,
) -> i32;

/// Registered native Wasm EH `throw $__olang_caml_exn` trampoline hook.
pub type WasmThrowHook = unsafe extern "C" fn(jmp_ctx: *const MachineContext, raised_payload: u64);

/// Registered `WebAssembly` hook reading the current linear shadow-stack pointer (`__stack_pointer`).
pub type WasmGetSpHook = unsafe extern "C" fn() -> usize;

/// Registered `WebAssembly` hook updating the linear shadow-stack pointer (`__stack_pointer`).
pub type WasmSetSpHook = unsafe extern "C" fn(new_sp: usize);

/// Process-wide `WebAssembly` exception handling and shadow-stack pointer hooks.
#[derive(Clone, Copy, Debug, Default)]
struct WasmEhHooks {
    /// Optional native Wasm EH `try_table` trampoline registered by startup.
    try_hook: Option<WasmTryCallHook>,
    /// Optional native Wasm EH `throw` trampoline registered by startup.
    throw_hook: Option<WasmThrowHook>,
    /// Optional [`wasm_fiber::AsyncifyVtable`] used by [`WasmEhMode::AsyncifyUnwind`].
    asyncify_vtable: Option<wasm_fiber::AsyncifyVtable>,
    /// Optional hook reading `global.get __stack_pointer`.
    get_sp_hook: Option<WasmGetSpHook>,
    /// Optional hook writing `global.set __stack_pointer`.
    set_sp_hook: Option<WasmSetSpHook>,
}

/// Returns the process-wide [`WasmEhHooks`] registry mutex.
///
/// # Returns
/// Static mutex-guarded [`WasmEhHooks`].
fn wasm_eh_hooks_cell() -> &'static Mutex<WasmEhHooks> {
    static HOOKS: OnceLock<Mutex<WasmEhHooks>> = OnceLock::new();
    HOOKS.get_or_init(|| Mutex::new(WasmEhHooks::default()))
}

/// Reads a snapshot of the active [`WasmEhHooks`].
///
/// # Returns
/// Copy of [`WasmEhHooks`].
fn wasm_eh_hooks_snapshot() -> WasmEhHooks {
    *wasm_eh_hooks_cell()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Registers or clears the native WebAssembly Exception Handling `try_table` trampoline hook.
///
/// # Arguments
/// * `try_hook` - `Some(hook)` generated by `olang-codegen` Wasm startup, or `None` for Asyncify fallback.
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub extern "C" fn olang_rt_register_wasm_eh_trampoline(try_hook: Option<WasmTryCallHook>) {
    let mut guard = wasm_eh_hooks_cell()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.try_hook = try_hook;
}

/// Registers or clears the native WebAssembly Exception Handling `throw` trampoline hook.
///
/// # Arguments
/// * `throw_hook` - `Some(hook)` executing `throw $__olang_caml_exn`, or `None`.
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub extern "C" fn olang_rt_register_wasm_eh_throw_trampoline(throw_hook: Option<WasmThrowHook>) {
    let mut guard = wasm_eh_hooks_cell()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.throw_hook = throw_hook;
}

/// Registers or clears the [`wasm_fiber::AsyncifyVtable`] used by [`WasmEhMode::AsyncifyUnwind`].
///
/// # Arguments
/// * `vtable` - `Some(vtable)` enabling Asyncify exception unwinds, or `None`.
pub fn olang_rt_register_wasm_eh_asyncify_vtable(vtable: Option<wasm_fiber::AsyncifyVtable>) {
    let mut guard = wasm_eh_hooks_cell()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.asyncify_vtable = vtable;
}

/// Registers or clears the `WebAssembly` linear shadow-stack pointer (`__stack_pointer`) hooks.
///
/// # Arguments
/// * `get_sp` - Optional hook reading `__stack_pointer`.
/// * `set_sp` - Optional hook updating `__stack_pointer`.
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(no_mangle)
)]
pub extern "C" fn olang_rt_register_wasm_sp_hooks(
    get_sp: Option<WasmGetSpHook>,
    set_sp: Option<WasmSetSpHook>,
) {
    let mut guard = wasm_eh_hooks_cell()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.get_sp_hook = get_sp;
    guard.set_sp_hook = set_sp;
}

/// Reads the `WebAssembly` linear shadow-stack pointer via the registered hook (`0` if absent).
///
/// # Returns
/// Current linear shadow-stack address, or `0` when no hook is registered.
#[must_use]
pub fn wasm_get_shadow_sp() -> usize {
    // SAFETY: Registered `__olang_wasm_get_sp` reads `global.get __stack_pointer` without side effects.
    wasm_eh_hooks_snapshot()
        .get_sp_hook
        .map_or(0, |hook| unsafe { hook() })
}

/// Updates the `WebAssembly` linear shadow-stack pointer via the registered hook when non-zero.
///
/// # Arguments
/// * `new_sp` - Target linear shadow-stack address (`0` leaves `__stack_pointer` unchanged).
///
/// # Safety
/// Caller must ensure non-zero `new_sp` points to a valid writable linear shadow-stack region.
pub unsafe fn wasm_set_shadow_sp(new_sp: usize) {
    if new_sp != 0
        && let Some(hook) = wasm_eh_hooks_snapshot().set_sp_hook
    {
        // SAFETY: Caller guarantees non-zero `new_sp` is a valid linear shadow-stack pointer.
        unsafe { hook(new_sp) };
    }
}

/// Queries the currently active [`WasmEhMode`].
///
/// # Returns
/// [`WasmEhMode::NativeWasmTag`] when a `try_table` trampoline is registered, else [`WasmEhMode::AsyncifyUnwind`].
#[must_use]
pub fn active_wasm_eh_mode() -> WasmEhMode {
    if wasm_eh_hooks_snapshot().try_hook.is_some() {
        WasmEhMode::NativeWasmTag
    } else {
        WasmEhMode::AsyncifyUnwind
    }
}

/// Queries the currently registered [`wasm_fiber::AsyncifyVtable`] for exception unwinding.
///
/// # Returns
/// `Option<wasm_fiber::AsyncifyVtable>`.
#[must_use]
pub fn active_wasm_eh_asyncify_vtable() -> Option<wasm_fiber::AsyncifyVtable> {
    wasm_eh_hooks_snapshot().asyncify_vtable
}

/// Process-wide free-list pool of `4 KiB` Asyncify unwind scratch buffers (`0` per-`try` heap allocations).
static WASM_ASYNCIFY_SCRATCH_POOL: OnceLock<Mutex<Vec<Box<[u64; 512]>>>> = OnceLock::new();

/// Returns the process-wide [`WASM_ASYNCIFY_SCRATCH_POOL`] mutex, initializing it once on first access.
///
/// # Returns
/// Static reference to the pooled scratch-buffer mutex.
fn wasm_asyncify_scratch_pool() -> &'static Mutex<Vec<Box<[u64; 512]>>> {
    WASM_ASYNCIFY_SCRATCH_POOL.get_or_init(|| Mutex::new(Vec::new()))
}

/// Acquires a reusable `4 KiB` Asyncify unwind buffer from [`WASM_ASYNCIFY_SCRATCH_POOL`].
///
/// # Returns
/// Pooled `Box<[u64; 512]>`.
fn acquire_wasm_asyncify_scratch() -> Box<[u64; 512]> {
    wasm_asyncify_scratch_pool()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .pop()
        .unwrap_or_else(|| Box::new([0_u64; 512]))
}

/// Returns a `4 KiB` Asyncify unwind buffer to [`WASM_ASYNCIFY_SCRATCH_POOL`] for reuse.
///
/// # Arguments
/// * `buf` - Completed scratch buffer.
fn release_wasm_asyncify_scratch(buf: Box<[u64; 512]>) {
    let mut guard = wasm_asyncify_scratch_pool()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.len() < 16 {
        guard.push(buf);
    }
}

/// Executes `body(arg)` under either the registered native Wasm EH `try_table` hook or the
/// zero-allocation pooled pure-Rust / Asyncify unwind state machine.
///
/// # Arguments
/// * `jmp_ctx` - Optional writable [`MachineContext`] storing unwind status, payload, and Asyncify header pointer.
/// * `body` - `extern "C"` function invoked with `arg`.
/// * `arg` - Opaque word passed to `body`.
/// * `asyncify` - Optional [`wasm_fiber::AsyncifyVtable`] for [`WasmEhMode::AsyncifyUnwind`].
///
/// # Returns
/// [`ArchCatchOutcome::Returned`] on normal completion or [`ArchCatchOutcome::Raised`] on unwind.
///
/// # Safety
/// If `jmp_ctx` is non-null, it must remain valid and writable until `body` returns or unwinds.
pub unsafe fn wasm_eh_try_call(
    jmp_ctx: *mut MachineContext,
    body: WasmTryBodyFn,
    arg: usize,
    asyncify: Option<wasm_fiber::AsyncifyVtable>,
) -> ArchCatchOutcome {
    let hooks = wasm_eh_hooks_snapshot();
    if let Some(hook) = hooks.try_hook {
        let mut payload: u64 = 0;
        // SAFETY: Caller guarantees `jmp_ctx` validity across `body`; `payload` is stack-pinned here.
        let status = unsafe { hook(jmp_ctx, body, arg, &raw mut payload) };
        return if status == 0 {
            ArchCatchOutcome::Returned(payload)
        } else {
            ArchCatchOutcome::Raised(payload)
        };
    }
    if jmp_ctx.is_null() {
        return ArchCatchOutcome::Returned(body(arg));
    }
    let mut pooled_scratch = asyncify.map(|_| acquire_wasm_asyncify_scratch());
    let base_addr = pooled_scratch
        .as_mut()
        .map_or(0, |b| b.as_mut_ptr().expose_provenance());
    if base_addr != 0 {
        let hdr_reserved = size_of::<wasm_fiber::AsyncifyHeader>().max(16);
        // SAFETY: `pooled_scratch` is a 4096-byte buffer; writing `AsyncifyHeader` at offset 0.
        unsafe {
            core::ptr::with_exposed_provenance_mut::<wasm_fiber::AsyncifyHeader>(base_addr).write(
                wasm_fiber::AsyncifyHeader {
                    stack_ptr: base_addr.saturating_add(hdr_reserved),
                    stack_end: base_addr.saturating_add(4096),
                },
            );
        }
    }
    // SAFETY: `jmp_ctx` was verified non-null above.
    unsafe {
        let [w0, w1, w2, ..] = &mut (*jmp_ctx).words;
        *w0 = 0;
        *w1 = 0;
        *w2 = u64::try_from(base_addr).unwrap_or(0);
    }
    let ret = body(arg);
    if let Some(vt) = asyncify {
        // SAFETY: Querying and stopping an active Asyncify exception unwind at the catch frame.
        if wasm_fiber::AsyncifyState::from_raw(unsafe { (vt.get_state)() })
            == wasm_fiber::AsyncifyState::Unwinding
        {
            unsafe { (vt.stop_unwind)() };
        }
    }
    // SAFETY: `jmp_ctx` remains live for the duration of `wasm_eh_try_call`.
    let (status, raised_word) = unsafe {
        let [w0, w1, ..] = &(*jmp_ctx).words;
        (*w0, *w1)
    };
    if let Some(buf) = pooled_scratch {
        release_wasm_asyncify_scratch(buf);
    }
    if status == 0 {
        ArchCatchOutcome::Returned(ret)
    } else {
        ArchCatchOutcome::Raised(raised_word)
    }
}

/// Initiates a WebAssembly exception unwind toward `jmp_ctx` carrying `raised_payload`.
///
/// # Arguments
/// * `jmp_ctx` - Optional enclosing [`MachineContext`] initialized by [`wasm_eh_try_call`].
/// * `raised_payload` - 64-bit raised OCaml exception packet word.
/// * `asyncify` - Optional [`wasm_fiber::AsyncifyVtable`] for [`WasmEhMode::AsyncifyUnwind`].
///
/// # Safety
/// If `jmp_ctx` is non-null, it must point to a live [`MachineContext`] owned by an enclosing catch frame.
pub unsafe fn wasm_eh_begin_unwind(
    jmp_ctx: *const MachineContext,
    raised_payload: u64,
    asyncify: Option<wasm_fiber::AsyncifyVtable>,
) {
    let hdr_addr_u64 = if jmp_ctx.is_null() {
        0
    } else {
        let mut_ctx = jmp_ctx.cast_mut();
        // SAFETY: Caller guarantees non-null `jmp_ctx` references the active trap `MachineContext`.
        unsafe {
            let [w0, w1, w2, ..] = &mut (*mut_ctx).words;
            *w0 = 1;
            *w1 = raised_payload;
            *w2
        }
    };
    let hooks = wasm_eh_hooks_snapshot();
    if let Some(throw_fn) = hooks.throw_hook {
        // SAFETY: Invoking registered native Wasm EH `throw $__olang_caml_exn` hook.
        unsafe { throw_fn(jmp_ctx, raised_payload) };
        return;
    }
    if let Some(vt) = asyncify
        && hdr_addr_u64 != 0
    {
        let hdr_usize = usize::try_from(hdr_addr_u64).unwrap_or(0);
        let hdr_ptr =
            core::ptr::with_exposed_provenance_mut::<wasm_fiber::AsyncifyHeader>(hdr_usize);
        // SAFETY: `hdr_ptr` points to the active `wasm_eh_try_call` scratch `AsyncifyHeader`.
        unsafe { (vt.start_unwind)(hdr_ptr) };
    }
}

/// Emits a WebAssembly `unreachable` trap instruction (`-> !`).
#[cfg(target_family = "wasm")]
fn wasm_unreachable_trap() -> ! {
    #[cfg(target_arch = "wasm32")]
    {
        core::arch::wasm32::unreachable()
    }
    #[cfg(target_arch = "wasm64")]
    {
        core::arch::wasm64::unreachable()
    }
}

/// Executes `body(arg)` on WebAssembly using native Wasm EH (`try_table`) or Asyncify unwind fallback.
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] storing the active catch state.
/// * `body` - `extern "C"` function invoked with `arg`.
/// * `arg` - Opaque word passed to `body`.
///
/// # Returns
/// [`ArchCatchOutcome::Returned`] or [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `jmp_ctx` remains valid and pinned until `body` returns or unwinds.
#[cfg(target_family = "wasm")]
pub unsafe fn arch_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
) -> ArchCatchOutcome {
    // SAFETY: Caller guarantees `jmp_ctx` remains valid across `body`.
    unsafe { wasm_eh_try_call(jmp_ctx, body, arg, active_wasm_eh_asyncify_vtable()) }
}

/// Unwinds non-locally on WebAssembly via native Wasm EH (`throw`) or Asyncify unwind (`-> !`).
///
/// # Arguments
/// * `jmp_ctx` - Active [`MachineContext`] initialized by an enclosing [`arch_try_call`].
/// * `raised_payload` - 64-bit exception `value` word delivered as [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `jmp_ctx` was populated by a still-live enclosing [`arch_try_call`] frame.
#[cfg(target_family = "wasm")]
pub unsafe fn arch_restore_context(jmp_ctx: *const MachineContext, raised_payload: u64) -> ! {
    // SAFETY: Caller guarantees `jmp_ctx` belongs to a live enclosing `arch_try_call` frame.
    unsafe { wasm_eh_begin_unwind(jmp_ctx, raised_payload, active_wasm_eh_asyncify_vtable()) };
    wasm_unreachable_trap()
}

/// Production WebAssembly [`FiberArchPort`] delegating to [`wasm_fiber::AsyncifyFiberScheduler`].
#[cfg(target_family = "wasm")]
#[derive(Debug, Default)]
pub struct HostFiberArchPort {
    /// Underlying Binaryen Asyncify fiber scheduler (lazily binding `"asyncify"` imports).
    inner: wasm_fiber::AsyncifyFiberScheduler,
}

#[cfg(target_family = "wasm")]
impl HostFiberArchPort {
    /// Creates a new WebAssembly [`HostFiberArchPort`].
    ///
    /// # Returns
    /// Fresh [`HostFiberArchPort`] with lazy `"asyncify"` import binding.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Reads the saved linear shadow-stack pointer for `ctx`, if registered and non-zero.
    ///
    /// # Arguments
    /// * `ctx` - [`StackContextId`] registered in `self`.
    ///
    /// # Returns
    /// `Some(saved_sp_addr)` when `ctx` has a non-zero saved shadow stack pointer, else `None`.
    #[must_use]
    pub fn saved_sp(&self, ctx: StackContextId) -> Option<usize> {
        self.inner.saved_sp(ctx)
    }

    /// Initiates a one-way Asyncify unwind returning control to `to` (`-> !`).
    ///
    /// # Arguments
    /// * `to` - Valid parent [`StackContextId`] registered in `self`.
    ///
    /// # Safety
    /// Caller must ensure `to` is a valid live context in `self`.
    pub unsafe fn jump_to_context_noreturn(&self, to: StackContextId) -> ! {
        let _ = self.inner.prepare_return_to_context(to);
        wasm_unreachable_trap()
    }

    /// Schedules `parent` as the next context after a child `WebAssembly` fiber finishes normally.
    ///
    /// # Arguments
    /// * `parent` - Target parent [`StackContextId`] to rewind at the top-level driver loop.
    pub fn wasm_schedule_completed_parent(&self, parent: StackContextId) {
        self.inner.wasm_schedule_completed_parent(parent);
    }

    /// Checks whether an `Asyncify` vtable is installed on this port.
    ///
    /// # Returns
    /// `true` when `Asyncify` unwinding/rewinding is active on `WebAssembly`.
    #[must_use]
    pub fn wasm_has_vtable(&self) -> bool {
        self.inner.wasm_has_vtable()
    }

    /// Updates saved `__stack_pointer` after unwind and selects the next fiber quantum to drive.
    ///
    /// # Arguments
    /// * `active_ctx` - Mutable [`StackContextId`] tracking the currently running context.
    /// * `unwound_sp` - Optional saved `__stack_pointer` captured upon stopping an `Asyncify` unwind.
    ///
    /// # Returns
    /// `Some((target_sp, rewind_hdr, step))` when a pending fiber switch is queued, or `None`.
    pub fn wasm_prepare_next_step(
        &self,
        active_ctx: &mut StackContextId,
        unwound_sp: Option<usize>,
    ) -> Option<(usize, Option<usize>, wasm_fiber::WasmDirectTrampolineStep)> {
        self.inner.wasm_prepare_next_step(active_ctx, unwound_sp)
    }

    /// Switches from `from` to `to` without materializing an `OlangResult` temporary on the active frame,
    /// invoking `abort_fn` if `from` or `to` is invalid.
    ///
    /// # Arguments
    /// * `from` - Source [`StackContextId`].
    /// * `to` - Destination [`StackContextId`].
    /// * `abort_fn` - Diverging error handler invoked on invalid context IDs.
    ///
    /// # Safety
    /// Caller must ensure `from` and `to` follow [`FiberArchPort::switch_stacks`] invariants.
    pub unsafe fn switch_stacks_or_abort(
        &self,
        from: StackContextId,
        to: StackContextId,
        abort_fn: fn(&OlangError) -> !,
    ) {
        // SAFETY: Forwarding stack switch request to `AsyncifyFiberScheduler`.
        if let Err(err) = unsafe { self.inner.switch_stacks(from, to) } {
            abort_fn(&err);
        }
    }
}

#[cfg(target_family = "wasm")]
impl FiberArchPort for HostFiberArchPort {
    fn create_root_context(&self) -> OlangResult<StackContextId> {
        self.inner.create_root_context()
    }

    fn init_stack_context(
        &self,
        stack_base: *mut u8,
        stack_byte_len: usize,
        entry: FiberEntryFn,
        arg: usize,
    ) -> OlangResult<StackContextId> {
        self.inner
            .init_stack_context(stack_base, stack_byte_len, entry, arg)
    }

    unsafe fn switch_stacks(&self, from: StackContextId, to: StackContextId) -> OlangResult<()> {
        // SAFETY: Forwarding stack switch request to `AsyncifyFiberScheduler`.
        unsafe { self.inner.switch_stacks(from, to) }
    }

    fn destroy_context(&self, ctx: StackContextId) -> OlangResult<()> {
        self.inner.destroy_context(ctx)
    }
}

/// Synchronized table of heap-pinned [`MachineContext`] instances inside [`HostFiberArchPort`].
///
/// Stored as a contiguous `Vec` rather than a `BTreeMap` so `opt-level = 0` debug context switches on
/// `2 KiB` (`Dynamic2KiB`) fiber segments use `< 64` bytes of stack instead of `~1.9 KiB` of generic
/// `BTreeMap` search frames.
#[cfg(not(target_family = "wasm"))]
#[derive(Debug, Default)]
struct HostFiberArchState {
    /// Monotonic context identifier generator.
    next_id: u64,
    /// Heap-pinned `Box<MachineContext>` slots whose raw addresses stay stable across vector pushes/removals.
    slots: Vec<(StackContextId, Box<MachineContext>)>,
}

#[cfg(not(target_family = "wasm"))]
impl HostFiberArchState {
    /// Appends a newly allocated `(id, Box<MachineContext>)` pair and returns `id`.
    ///
    /// # Arguments
    /// * `mc` - Initialized [`MachineContext`].
    ///
    /// # Returns
    /// Monotonically allocated [`StackContextId`].
    fn push_slot(&mut self, mc: &MachineContext) -> StackContextId {
        self.next_id = self.next_id.saturating_add(1);
        let id = StackContextId(self.next_id);
        self.slots.push((id, Box::new(*mc)));
        id
    }

    /// Looks up `*const MachineContext` for `id` with a zero-iterator loop (`< 48`-byte stack frame).
    ///
    /// # Arguments
    /// * `id` - Target [`StackContextId`].
    ///
    /// # Returns
    /// `Some(*const MachineContext)` when registered, or `None`.
    fn find_const_ptr(&self, id: StackContextId) -> Option<*const MachineContext> {
        let slice = self.slots.as_slice();
        let mut idx = 0_usize;
        while let Some((slot_id, boxed)) = slice.get(idx) {
            if *slot_id == id {
                return Some(core::ptr::from_ref::<MachineContext>(&**boxed));
            }
            idx = idx.saturating_add(1);
        }
        None
    }

    /// Looks up `*mut MachineContext` for `id` with a zero-iterator loop (`< 48`-byte stack frame).
    ///
    /// # Arguments
    /// * `id` - Target [`StackContextId`].
    ///
    /// # Returns
    /// `Some(*mut MachineContext)` when registered, or `None`.
    fn find_mut_ptr(&mut self, id: StackContextId) -> Option<*mut MachineContext> {
        let slice = self.slots.as_mut_slice();
        let mut idx = 0_usize;
        while let Some((slot_id, boxed)) = slice.get_mut(idx) {
            if *slot_id == id {
                return Some(core::ptr::from_mut::<MachineContext>(&mut **boxed));
            }
            idx = idx.saturating_add(1);
        }
        None
    }

    /// Removes and returns `Box<MachineContext>` for `id` if present.
    ///
    /// # Arguments
    /// * `id` - Target [`StackContextId`].
    ///
    /// # Returns
    /// Removed `Box<MachineContext>`, or `None` if unknown.
    fn remove_slot(&mut self, id: StackContextId) -> Option<Box<MachineContext>> {
        let slice = self.slots.as_slice();
        let mut idx = 0_usize;
        while let Some((slot_id, _)) = slice.get(idx) {
            if *slot_id == id {
                return Some(self.slots.swap_remove(idx).1);
            }
            idx = idx.saturating_add(1);
        }
        None
    }
}

/// Production [`FiberArchPort`] executing real `aarch64` / `x86_64` callee-saved register & stack switches.
#[cfg(not(target_family = "wasm"))]
#[derive(Debug, Default)]
pub struct HostFiberArchPort {
    /// Synchronized pinned context table.
    state: Mutex<HostFiberArchState>,
}

#[cfg(not(target_family = "wasm"))]
impl HostFiberArchPort {
    /// Creates a new [`HostFiberArchPort`].
    ///
    /// # Returns
    /// Fresh [`HostFiberArchPort`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

#[cfg(not(target_family = "wasm"))]
impl FiberArchPort for HostFiberArchPort {
    fn create_root_context(&self) -> OlangResult<StackContextId> {
        #[cfg(not(windows))]
        let root_mc = MachineContext::zeroed();
        #[cfg(windows)]
        let root_mc = {
            let mut mc = MachineContext::zeroed();
            let (sb, sl, ds) = read_current_win32_teb_stack_bounds();
            for (idx, val) in [(30_usize, sb), (31, sl), (32, ds)] {
                if let Some(slot) = mc.words.get_mut(idx) {
                    *slot = val;
                }
            }
            mc
        };
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = guard.push_slot(&root_mc);
        drop(guard);
        Ok(id)
    }

    fn init_stack_context(
        &self,
        stack_base: *mut u8,
        stack_byte_len: usize,
        entry: FiberEntryFn,
        arg: usize,
    ) -> OlangResult<StackContextId> {
        let ctx = init_host_machine_context(stack_base, stack_byte_len, entry, arg)?;
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = guard.push_slot(&ctx);
        drop(guard);
        Ok(id)
    }

    unsafe fn switch_stacks(&self, from: StackContextId, to: StackContextId) -> OlangResult<()> {
        let (from_ptr, to_ptr) = self.resolve_switch_ptrs(from, to)?;
        // SAFETY: Both `from_ptr` and `to_ptr` point to heap-pinned `Box<MachineContext>` instances
        // that remain allocated while active, and `self.state` lock was dropped inside `resolve_switch_ptrs`.
        unsafe { raw_switch_stacks(from_ptr, to_ptr) };
        Ok(())
    }

    fn destroy_context(&self, ctx: StackContextId) -> OlangResult<()> {
        let removed = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove_slot(ctx)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "arch",
                reason: format!("unknown host fiber context {}", ctx.0),
            })?;
        remove_paused_context_for_sp(extract_machine_context_sp(&removed));
        Ok(())
    }
}

#[cfg(not(target_family = "wasm"))]
impl HostFiberArchPort {
    /// Resolves `(from_ptr, to_ptr)` under `self.state` in an isolated leaf stack frame so mutex/map
    /// temporaries are popped before [`raw_switch_stacks`] executes on a `2 KiB` fiber segment.
    ///
    /// # Arguments
    /// * `from` - Source [`StackContextId`].
    /// * `to` - Destination [`StackContextId`].
    ///
    /// # Returns
    /// Pair `(from_mc_ptr, to_mc_ptr)`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `from == to` or either ID is unknown.
    #[inline(never)]
    fn resolve_switch_ptrs(
        &self,
        from: StackContextId,
        to: StackContextId,
    ) -> OlangResult<(*mut MachineContext, *const MachineContext)> {
        if from == to {
            return Err(OlangError::RuntimeFault {
                subsystem: "arch",
                reason: format!("cannot switch host fiber context {} onto itself", from.0),
            });
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let f_ptr = guard
            .find_mut_ptr(from)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "arch",
                reason: format!("unknown source host fiber context {}", from.0),
            })?;
        let t_ptr = guard
            .find_const_ptr(to)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "arch",
                reason: format!("unknown target host fiber context {}", to.0),
            })?;
        drop(guard);
        Ok((f_ptr, t_ptr))
    }

    /// Reads the saved stack pointer (`sp` on `aarch64`, `rsp` on `x86_64`) for `ctx`, if registered.
    ///
    /// # Arguments
    /// * `ctx` - [`StackContextId`] registered in `self`.
    ///
    /// # Returns
    /// `Some(saved_sp_addr)` when `ctx` exists and has a non-zero saved stack pointer, else `None`.
    #[must_use]
    pub fn saved_sp(&self, ctx: StackContextId) -> Option<usize> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: `find_mut_ptr` points to a live heap-pinned `Box<MachineContext>` while `guard` is held.
        let mc_pair = guard.find_mut_ptr(ctx).map(|p| (unsafe { *p }, p));
        drop(guard);
        let (mc, mc_ptr) = mc_pair?;
        let sp = extract_machine_context_sp(&mc);
        if sp != 0 {
            record_paused_context_with_ptr_for_sp(sp, mc, mc_ptr);
            Some(sp)
        } else {
            None
        }
    }

    /// Returns the stable heap-pinned `*mut MachineContext` address for `ctx` while `ctx` remains
    /// registered in `self`, enabling zero-lock `raw_switch_stacks` fast paths.
    ///
    /// # Arguments
    /// * `ctx` - Registered [`StackContextId`].
    ///
    /// # Returns
    /// `Some(*mut MachineContext)` if `ctx` is registered, else `None`.
    #[must_use]
    pub fn context_mut_ptr(&self, ctx: StackContextId) -> Option<*mut MachineContext> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.find_mut_ptr(ctx)
    }

    /// Looks up `(from_ptr, to_ptr)` without constructing any [`OlangResult`] or `format!` stack temporaries
    /// (`< 96`-byte stack frame on `2 KiB` `Dynamic2KiB` fibers).
    ///
    /// # Arguments
    /// * `from` - Source [`StackContextId`].
    /// * `to` - Destination [`StackContextId`].
    ///
    /// # Returns
    /// `Some((from_mc_ptr, to_mc_ptr))` when `from != to` and both exist, else `None`.
    #[inline(never)]
    pub(crate) fn try_lookup_switch_ptrs_fast(
        &self,
        from: StackContextId,
        to: StackContextId,
    ) -> Option<(*mut MachineContext, *const MachineContext)> {
        if from == to {
            return None;
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let f_ptr = guard.find_mut_ptr(from)?;
        let t_ptr = guard.find_const_ptr(to)?;
        drop(guard);
        Some((f_ptr, t_ptr))
    }

    /// Cold error-reporting path for [`Self::resolve_switch_ptrs_or_abort`] constructing the diagnostic
    /// [`OlangError`] only when [`Self::try_lookup_switch_ptrs_fast`] fails.
    ///
    /// # Arguments
    /// * `from` - Source [`StackContextId`].
    /// * `to` - Destination [`StackContextId`].
    /// * `abort_fn` - Diverging error handler.
    #[cold]
    #[inline(never)]
    fn cold_abort_invalid_switch(
        &self,
        from: StackContextId,
        to: StackContextId,
        abort_fn: fn(&OlangError) -> !,
    ) -> ! {
        let _ = self;
        let err = OlangError::RuntimeFault {
            subsystem: "arch",
            reason: format!("invalid host fiber switch {} -> {}", from.0, to.0),
        };
        abort_fn(&err)
    }

    /// Resolves `(from_ptr, to_ptr)` in an isolated `< 96`-byte leaf frame and invokes `abort_fn` on error so
    /// [`Self::switch_stacks_or_abort`] holds zero `OlangResult` stack temporaries across [`raw_switch_stacks`].
    ///
    /// # Arguments
    /// * `from` - Source [`StackContextId`].
    /// * `to` - Destination [`StackContextId`].
    /// * `abort_fn` - Diverging error handler invoked if `from` or `to` is invalid.
    ///
    /// # Returns
    /// Pair `(from_mc_ptr, to_mc_ptr)`.
    #[inline(never)]
    fn resolve_switch_ptrs_or_abort(
        &self,
        from: StackContextId,
        to: StackContextId,
        abort_fn: fn(&OlangError) -> !,
    ) -> (*mut MachineContext, *const MachineContext) {
        self.try_lookup_switch_ptrs_fast(from, to)
            .unwrap_or_else(|| self.cold_abort_invalid_switch(from, to, abort_fn))
    }

    /// Switches from `from` to `to` with a minimal `< 32`-byte stack frame (zero `OlangResult` stack
    /// temporaries across [`raw_switch_stacks`]), invoking `abort_fn` on invalid context IDs.
    ///
    /// # Arguments
    /// * `from` - Source [`StackContextId`].
    /// * `to` - Destination [`StackContextId`].
    /// * `abort_fn` - Diverging error handler invoked if `from` or `to` is invalid.
    ///
    /// # Safety
    /// Caller must ensure `from` and `to` follow [`FiberArchPort::switch_stacks`] invariants.
    pub unsafe fn switch_stacks_or_abort(
        &self,
        from: StackContextId,
        to: StackContextId,
        abort_fn: fn(&OlangError) -> !,
    ) {
        let (from_ptr, to_ptr) = self.resolve_switch_ptrs_or_abort(from, to, abort_fn);
        // SAFETY: `from_ptr` and `to_ptr` point to heap-pinned `MachineContext` slots with `self.state` unlocked.
        unsafe { raw_switch_stacks(from_ptr, to_ptr) };
    }

    /// Resolves `to` under `self.state` in an isolated leaf frame so mutex temporaries pop before [`raw_jump_to_context`].
    ///
    /// # Arguments
    /// * `to` - Valid [`StackContextId`] registered in `self`.
    ///
    /// # Returns
    /// Pointer to the heap-pinned target [`MachineContext`].
    #[inline(never)]
    fn resolve_jump_ptr(&self, to: StackContextId) -> *const MachineContext {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.find_const_ptr(to).unwrap_or(core::ptr::null())
    }

    /// Permanently resumes `to` without saving the departing completed fiber's registers (`-> !`).
    ///
    /// # Arguments
    /// * `to` - Valid [`StackContextId`] registered in `self`.
    ///
    /// # Safety
    /// Caller must ensure `to` is a valid live context in `self` whose stack is ready to resume.
    pub unsafe fn jump_to_context_noreturn(&self, to: StackContextId) -> ! {
        let to_ptr = self.resolve_jump_ptr(to);
        // SAFETY: Caller guarantees `to` exists in `self.slots` so `to_ptr` is non-null and valid.
        unsafe { raw_jump_to_context(to_ptr) }
    }

    /// Exports and removes a suspended fiber's [`MachineContext`] from this domain's [`HostFiberArchPort`]
    /// so the continuation can migrate across OS domains.
    ///
    /// # Arguments
    /// * `ctx` - Suspended [`StackContextId`] to detach.
    ///
    /// # Returns
    /// Removed [`MachineContext`] snapshot.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `ctx` is not registered in `self`.
    pub fn export_and_remove_context(&self, ctx: StackContextId) -> OlangResult<MachineContext> {
        let removed = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove_slot(ctx)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "arch",
                reason: format!("unknown host fiber context {} on export", ctx.0),
            })?;
        let mc = *removed;
        record_paused_context_for_sp(extract_machine_context_sp(&mc), mc);
        Ok(mc)
    }

    /// Imports a migrated [`MachineContext`] into this domain's [`HostFiberArchPort`] prior to resumption.
    ///
    /// # Arguments
    /// * `mc` - Migrated [`MachineContext`] snapshot.
    ///
    /// # Returns
    /// Fresh [`StackContextId`] registered in `self`.
    #[must_use]
    pub fn import_context(&self, mc: MachineContext) -> StackContextId {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = guard.push_slot(&mc);
        drop(guard);
        id
    }
}

/// Restores callee-saved registers and `sp` from `*to` and branches to its saved `pc` (`-> !`).
///
/// # Arguments
/// * `to` - Non-null pointer to a live [`MachineContext`].
///
/// # Safety
/// Caller must ensure `to` points to an initialized [`MachineContext`] backed by a live stack.
#[cfg(all(target_arch = "aarch64", not(windows)))]
pub unsafe fn raw_jump_to_context(to: *const MachineContext) -> ! {
    // SAFETY: Restores AAPCS64 callee-saved registers + `sp` from `*to` (`x0`) and jumps to saved `pc`.
    unsafe {
        core::arch::asm!(
            "ldp x19, x20, [x0, #0]",
            "ldp x21, x22, [x0, #16]",
            "ldp x23, x24, [x0, #32]",
            "ldp x25, x26, [x0, #48]",
            "ldp x27, x28, [x0, #64]",
            "ldp x29, x30, [x0, #80]",
            "ldp d8,  d9,  [x0, #96]",
            "ldp d10, d11, [x0, #112]",
            "ldp d12, d13, [x0, #128]",
            "ldp d14, d15, [x0, #144]",
            "ldp x9,  x10, [x0, #160]",
            "mov sp, x9",
            "br x10",
            in("x0") to,
            options(noreturn),
        );
    }
}

/// Restores Windows `ARM64` `NT_TIB` bounds (`x18`), callee-saved registers, and `sp` from `*to` (`-> !`).
///
/// # Arguments
/// * `to` - Non-null pointer to a live [`MachineContext`].
///
/// # Safety
/// Caller must ensure `to` points to an initialized [`MachineContext`] backed by a live stack.
#[cfg(all(target_arch = "aarch64", windows))]
pub unsafe fn raw_jump_to_context(to: *const MachineContext) -> ! {
    // SAFETY: Restores `NT_TIB` bounds via `x18` without raising `StackLimit` on the active stack,
    // then switches `sp` and branches to saved `pc`.
    unsafe {
        core::arch::asm!(
            "ldp x9,  x10, [x0, #240]",
            "ldr x11, [x18, #0x08]",
            "cmp x9,  x11",
            "b.eq 2f",
            "stp x9,  x10, [x18, #0x08]",
            "ldr x9,  [x0, #256]",
            "str x9,  [x18, #0x1478]",
            "b 3f",
            "2:",
            "ldr x11, [x18, #0x10]",
            "cmp x10, x11",
            "b.hs 3f",
            "str x10, [x18, #0x10]",
            "3:",
            "ldp x19, x20, [x0, #0]",
            "ldp x21, x22, [x0, #16]",
            "ldp x23, x24, [x0, #32]",
            "ldp x25, x26, [x0, #48]",
            "ldp x27, x28, [x0, #64]",
            "ldp x29, x30, [x0, #80]",
            "ldp d8,  d9,  [x0, #96]",
            "ldp d10, d11, [x0, #112]",
            "ldp d12, d13, [x0, #128]",
            "ldp d14, d15, [x0, #144]",
            "ldp x9,  x10, [x0, #160]",
            "mov sp, x9",
            "br x10",
            in("x0") to,
            options(noreturn),
        );
    }
}

/// Restores `SysV` `x86_64` callee-saved registers and `rsp` from `*to` and jumps to its saved `rip` (`-> !`).
///
/// # Arguments
/// * `to` - Non-null pointer to a live [`MachineContext`].
///
/// # Safety
/// Caller must ensure `to` points to an initialized [`MachineContext`] backed by a live stack.
#[cfg(all(target_arch = "x86_64", not(windows)))]
pub unsafe fn raw_jump_to_context(to: *const MachineContext) -> ! {
    // SAFETY: Restores `SysV` callee-saved registers + `rsp` from `*to` (`rdi`) and jumps to saved `rip`.
    unsafe {
        core::arch::asm!(
            "mov rbx, [rdi + 0]",
            "mov rbp, [rdi + 8]",
            "mov r12, [rdi + 16]",
            "mov r13, [rdi + 24]",
            "mov r14, [rdi + 32]",
            "mov r15, [rdi + 40]",
            "mov rsp, [rdi + 48]",
            "mov rax, [rdi + 56]",
            "jmp rax",
            in("rdi") to,
            options(noreturn),
        );
    }
}

/// Restores `Win64` `NT_TIB` bounds, `xmm6..xmm15`, non-volatile GPRs, and `rsp` from `*to` (`-> !`).
///
/// # Arguments
/// * `to` - Non-null 16-byte-aligned pointer to a live [`MachineContext`].
///
/// # Safety
/// Caller must ensure `to` points to an initialized 16-byte-aligned [`MachineContext`] backed by a live stack.
#[cfg(all(target_arch = "x86_64", windows))]
pub unsafe fn raw_jump_to_context(to: *const MachineContext) -> ! {
    // SAFETY: Restores `NT_TIB` bounds before `rsp` without raising `TEB.NtTib.StackLimit` on the active stack,
    // restores `Win64` SIMD/GPRs, and jumps to saved `rip`.
    unsafe {
        core::arch::asm!(
            "mov rax, [rcx + 240]",
            "cmp rax, gs:[0x08]",
            "je 2f",
            "mov gs:[0x08], rax",
            "mov rax, [rcx + 248]",
            "mov gs:[0x10], rax",
            "mov rax, [rcx + 256]",
            "mov gs:[0x1478], rax",
            "jmp 3f",
            "2:",
            "mov rax, [rcx + 248]",
            "cmp rax, gs:[0x10]",
            "jae 3f",
            "mov gs:[0x10], rax",
            "3:",
            "movaps xmm6,  [rcx + 80]",
            "movaps xmm7,  [rcx + 96]",
            "movaps xmm8,  [rcx + 112]",
            "movaps xmm9,  [rcx + 128]",
            "movaps xmm10, [rcx + 144]",
            "movaps xmm11, [rcx + 160]",
            "movaps xmm12, [rcx + 176]",
            "movaps xmm13, [rcx + 192]",
            "movaps xmm14, [rcx + 208]",
            "movaps xmm15, [rcx + 224]",
            "mov rbx, [rcx + 0]",
            "mov rbp, [rcx + 8]",
            "mov rdi, [rcx + 16]",
            "mov rsi, [rcx + 24]",
            "mov r12, [rcx + 32]",
            "mov r13, [rcx + 40]",
            "mov r14, [rcx + 48]",
            "mov r15, [rcx + 56]",
            "mov rsp, [rcx + 64]",
            "mov rax, [rcx + 72]",
            "jmp rax",
            in("rcx") to,
            options(noreturn),
        );
    }
}

/// Restores `riscv64` (`LP64D` psABI) callee-saved registers and `sp` from `*to` and jumps to `pc` (`-> !`).
///
/// # Arguments
/// * `to` - Non-null pointer to a live [`MachineContext`].
///
/// # Safety
/// Caller must ensure `to` points to an initialized [`MachineContext`] backed by a live stack.
#[cfg(target_arch = "riscv64")]
pub unsafe fn raw_jump_to_context(to: *const MachineContext) -> ! {
    // SAFETY: Restores `riscv64` callee-saved registers + `sp` from `*to` (`a0`) and jumps to saved `pc`.
    unsafe {
        core::arch::asm!(
            "ld ra,  0(a0)",
            "ld sp,  8(a0)",
            "ld s0,  16(a0)",
            "ld s1,  24(a0)",
            "ld s2,  32(a0)",
            "ld s3,  40(a0)",
            "ld s4,  48(a0)",
            "ld s5,  56(a0)",
            "ld s6,  64(a0)",
            "ld s7,  72(a0)",
            "ld s8,  80(a0)",
            "ld s9,  88(a0)",
            "ld s10, 96(a0)",
            "ld s11, 104(a0)",
            "fld fs0,  112(a0)",
            "fld fs1,  120(a0)",
            "fld fs2,  128(a0)",
            "fld fs3,  136(a0)",
            "fld fs4,  144(a0)",
            "fld fs5,  152(a0)",
            "fld fs6,  160(a0)",
            "fld fs7,  168(a0)",
            "fld fs8,  176(a0)",
            "fld fs9,  184(a0)",
            "fld fs10, 192(a0)",
            "fld fs11, 200(a0)",
            "ld t0, 208(a0)",
            "jr t0",
            in("a0") to,
            options(noreturn),
        );
    }
}

/// Restores `s390x` ELF `%f8..%f15` and `%r6..%r15` from `*to` and branches to `pc` (`-> !`).
///
/// # Arguments
/// * `to` - Non-null pointer to a live [`MachineContext`].
///
/// # Safety
/// Caller must ensure `to` points to an initialized [`MachineContext`] backed by a live stack.
#[cfg(target_arch = "s390x")]
pub unsafe fn raw_jump_to_context(to: *const MachineContext) -> ! {
    // SAFETY: Restores `s390x` callee-saved FPRs + GPRs (`%r15 = sp`) from `*to` (`%r2`) and jumps to `pc`.
    unsafe {
        core::arch::asm!(
            "ld %f8,  80(%r2)",
            "ld %f9,  88(%r2)",
            "ld %f10, 96(%r2)",
            "ld %f11, 104(%r2)",
            "ld %f12, 112(%r2)",
            "ld %f13, 120(%r2)",
            "ld %f14, 128(%r2)",
            "ld %f15, 136(%r2)",
            "lg %r1, 144(%r2)",
            "lmg %r6, %r15, 0(%r2)",
            "br %r1",
            in("r2") to,
            options(noreturn),
        );
    }
}

/// Restores `ppc64le` `ELFv2` `r1`, `r2` (`TOC`), `r14..r31`, `f14..f31`, `lr`, and `cr` from `*to` (`-> !`).
///
/// # Arguments
/// * `to` - Non-null pointer to a live [`MachineContext`].
///
/// # Safety
/// Caller must ensure `to` points to an initialized [`MachineContext`] backed by a live stack.
#[cfg(target_arch = "powerpc64")]
pub unsafe fn raw_jump_to_context(to: *const MachineContext) -> ! {
    // SAFETY: Restores `ppc64le` `ELFv2` registers + `r2` TOC + `r1` stack pointer and branches to `pc`.
    unsafe {
        core::arch::asm!(
            "ld 2,    8(3)",
            "ld 14,   16(3)",
            "ld 15,   24(3)",
            "ld 16,   32(3)",
            "ld 17,   40(3)",
            "ld 18,   48(3)",
            "ld 19,   56(3)",
            "ld 20,   64(3)",
            "ld 21,   72(3)",
            "ld 22,   80(3)",
            "ld 23,   88(3)",
            "ld 24,   96(3)",
            "ld 25,   104(3)",
            "ld 26,   112(3)",
            "ld 27,   120(3)",
            "ld 28,   128(3)",
            "ld 29,   136(3)",
            "ld 30,   144(3)",
            "ld 31,   152(3)",
            "lfd 14,  160(3)",
            "lfd 15,  168(3)",
            "lfd 16,  176(3)",
            "lfd 17,  184(3)",
            "lfd 18,  192(3)",
            "lfd 19,  200(3)",
            "lfd 20,  208(3)",
            "lfd 21,  216(3)",
            "lfd 22,  224(3)",
            "lfd 23,  232(3)",
            "lfd 24,  240(3)",
            "lfd 25,  248(3)",
            "lfd 26,  256(3)",
            "lfd 27,  264(3)",
            "lfd 28,  272(3)",
            "lfd 29,  280(3)",
            "lfd 30,  288(3)",
            "lfd 31,  296(3)",
            "ld 0,    304(3)",
            "mtlr 0",
            "ld 0,    312(3)",
            "mtcrf 0x38, 0",
            "ld 12,   320(3)",
            "mtctr 12",
            "ld 1,    0(3)",
            "bctr",
            in("r3") to,
            options(noreturn),
        );
    }
}
