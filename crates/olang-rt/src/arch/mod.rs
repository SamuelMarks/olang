// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Native and WebAssembly machine-context and fiber trampolines.
//!
//! Provides [`MachineContext`], portable stack-frame initializer calculators across all 5 Tier-1
//! native ABIs (`aarch64`, `x86_64` `SysV`/`Win64`, `riscv64gc` `LP64D`, `s390x` `ELF`, and `ppc64le` `ELFv2`,
//! including Windows `NT_TIB` / `TEB` stack bounds), non-local C/Wasm exception catch/unwind
//! (`arch_try_call` / `arch_restore_context`), WebAssembly [`wasm_fiber`] schedulers, and
//! [`HostFiberArchPort`].

/// WebAssembly Asyncify and `WasmFX` algebraic effect fiber schedulers.
pub mod wasm_fiber;

/// `riscv64gc`, `s390x`, and `powerpc64le` hardware context switching and exception trampolines.
mod native_riscv_s390x_ppc64;
/// `aarch64` (`AAPCS64`/Windows) and `x86_64` (`SysV`/`Win64`) context switching and exception trampolines.
mod native_x86_64_aarch64;
/// Global paused-fiber `MachineContext` CSR relocation index and native `HostFiberArchPort`.
mod paused_csr_registry;
/// WebAssembly `try_table` / `Asyncify` exception hooks, shadow stack accessors, and `raw_jump_to_context`.
mod wasm_eh_and_asyncify;

use olang_error::{OlangError, OlangResult};

use crate::frametable::StackMapArch;
#[cfg(not(target_family = "wasm"))]
use crate::ports::FiberEntryFn;
#[cfg(any(
    target_arch = "riscv64",
    target_arch = "s390x",
    target_arch = "powerpc64"
))]
use native_riscv_s390x_ppc64::host_fiber_entry_trampoline;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use native_x86_64_aarch64::host_fiber_entry_trampoline;

#[cfg(any(
    target_arch = "riscv64",
    target_arch = "s390x",
    target_arch = "powerpc64"
))]
pub use native_riscv_s390x_ppc64::{
    arch_restore_context, arch_try_call, olang_rt_arch_setjmp, raw_switch_stacks,
};
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub use native_x86_64_aarch64::{
    arch_restore_context, arch_try_call, olang_rt_arch_setjmp, raw_switch_stacks,
};
#[cfg(not(target_family = "wasm"))]
pub use paused_csr_registry::{
    HostFiberArchPort, evict_paused_context_for_pinned_mc, extract_machine_context_fp,
    extract_machine_context_sp,
};
pub use paused_csr_registry::{
    capture_blocking_caller_paused_context, evict_paused_context_sp_and_addr,
    is_paused_context_word_slot, lookup_paused_context_by_sp, lookup_paused_context_entry_by_sp,
    lookup_paused_context_mut_addr_by_sp, record_optional_paused_context_for_sp,
    record_paused_context_for_sp, record_paused_context_with_ptr_for_sp,
    remove_paused_context_for_sp, remove_paused_contexts_in_range,
    unwind_blocking_caller_from_captured_mc,
};
#[cfg(not(target_family = "wasm"))]
pub use wasm_eh_and_asyncify::raw_jump_to_context;
#[cfg(target_family = "wasm")]
pub use wasm_eh_and_asyncify::{
    HostFiberArchPort, arch_restore_context, arch_try_call, olang_rt_arch_setjmp,
};
pub use wasm_eh_and_asyncify::{
    WasmEhMode, WasmGetSpHook, WasmSetSpHook, WasmThrowHook, WasmTryBodyFn, WasmTryCallHook,
    active_wasm_eh_asyncify_vtable, active_wasm_eh_mode, olang_rt_register_wasm_eh_asyncify_vtable,
    olang_rt_register_wasm_eh_throw_trampoline, olang_rt_register_wasm_eh_trampoline,
    olang_rt_register_wasm_sp_hooks, wasm_eh_begin_unwind, wasm_eh_try_call, wasm_get_shadow_sp,
    wasm_set_shadow_sp,
};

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
pub(super) fn read_current_win32_teb_stack_bounds() -> (u64, u64, u64) {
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

/// Captures the calling `x86_64` `SysV` activation's CSRs, `rsp + 8`, `rbp`, and `[rsp] - 1` into `*out`.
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
