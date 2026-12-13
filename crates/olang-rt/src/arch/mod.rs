// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Architecture-specific (`aarch64`, `x86_64`, and WebAssembly) machine-context and fiber trampolines.
//!
//! Provides [`MachineContext`](crate::arch::MachineContext), portable stack-frame initializer calculators for POSIX and
//! Windows `aarch64` and `x86_64` ABIs (including `NT_TIB` / `TEB` stack bounds), non-local C/Wasm exception
//! catch/unwind (`arch_try_call` / `arch_restore_context`), WebAssembly [`wasm_fiber`](crate::arch::wasm_fiber) schedulers, and
//! [`HostFiberArchPort`](crate::arch::HostFiberArchPort).

/// WebAssembly Asyncify and `WasmFX` algebraic effect fiber schedulers.
pub mod wasm_fiber;

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

use olang_error::{OlangError, OlangResult};

use crate::ports::{FiberArchPort, FiberEntryFn, StackContextId};

/// Minimum valid fiber stack buffer size in bytes (`4096`).
pub const MIN_FIBER_STACK_BYTES: usize = 4096;

/// 16-byte-aligned callee-saved register, stack/PC, and `NT_TIB` snapshot (`36` words = `288` bytes).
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
/// - `words[30]`: `NT_TIB.StackBase` (`gs:[0x08]`)
/// - `words[31]`: `NT_TIB.StackLimit` (`gs:[0x10]`)
/// - `words[32]`: `TEB.DeallocationStack` (`gs:[0x1478]`)
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MachineContext {
    /// Fixed 36-word (`288`-byte) register and `NT_TIB` save area.
    pub words: [u64; 36],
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
        Self { words: [0_u64; 36] }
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
        let mut words = [0_u64; 36];
        let [w0, w1, ..] = &mut words;
        *w0 = entry_addr;
        *w1 = arg_word;
        let [.., w20, w21, _, _, _, _, _, _, _, _, _, _, _, _, _, _] = &mut words;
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
        let mut words = [0_u64; 36];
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
        let mut words = [0_u64; 36];
        let [_, _, _, _, w4, w5, _, _, w8, w9, .., w30, w31, w32, _, _, _] = &mut words;
        *w4 = entry_addr;
        *w5 = arg_word;
        *w8 = u64::try_from(sp_win64).unwrap_or(0);
        *w9 = trampoline_pc;
        *w30 = u64::try_from(top_aligned).unwrap_or(0);
        *w31 = u64::try_from(stack_limit).unwrap_or(0);
        *w32 = u64::try_from(stack_base_addr).unwrap_or(0);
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
        let mut words = [0_u64; 36];
        let [w0, w1, ..] = &mut words;
        *w0 = entry_addr;
        *w1 = arg_word;
        let [.., w20, w21, _, _, _, _, _, _, _, _, w30, w31, w32, _, _, _] = &mut words;
        *w20 = u64::try_from(top_aligned).unwrap_or(0);
        *w21 = trampoline_pc;
        *w30 = u64::try_from(top_aligned).unwrap_or(0);
        *w31 = u64::try_from(stack_limit).unwrap_or(0);
        *w32 = u64::try_from(stack_base_addr).unwrap_or(0);
        Ok(Self { words })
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
pub unsafe fn raw_switch_stacks(from: *mut MachineContext, to: *const MachineContext) {
    // SAFETY: Caller guarantees `from` and `to` are valid 16-byte-aligned `MachineContext` pointers
    // and target stack memory is live. `x0` and `x1` are pinned so `to` is never allocated in `x19..x28`.
    unsafe {
        core::arch::asm!(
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
            in("x0") from,
            in("x1") to,
            out("x9") _,
            out("x10") _,
            clobber_abi("C"),
        );
    }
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
pub unsafe fn raw_switch_stacks(from: *mut MachineContext, to: *const MachineContext) {
    // SAFETY: Preserves reserved `TEB` register `x18` and swaps `[x18, #0x08]`, `[x18, #0x10]`, `[x18, #0x1478]`.
    unsafe {
        core::arch::asm!(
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
            in("x0") from,
            in("x1") to,
            out("x9") _,
            out("x10") _,
            clobber_abi("C"),
        );
    }
}

/// Saves `SysV` `x86_64` callee-saved registers and `rsp` into `*from` and resumes `*to`.
///
/// # Arguments
/// * `from` - Non-null destination [`MachineContext`] receiving the caller's state.
/// * `to` - Non-null source [`MachineContext`] to resume.
///
/// # Safety
/// Caller must ensure `from` and `to` point to valid disjoint [`MachineContext`] instances backed
/// by live 16-byte-aligned stacks.
#[cfg(all(target_arch = "x86_64", not(windows)))]
pub unsafe fn raw_switch_stacks(from: *mut MachineContext, to: *const MachineContext) {
    // SAFETY: Caller guarantees `from` and `to` are valid `MachineContext` pointers; `rdi` and `rsi`
    // are pinned so `to` is never allocated in `rbx`, `rbp`, or `r12..r15` and clobbered mid-load.
    unsafe {
        core::arch::asm!(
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
            in("rdi") from,
            in("rsi") to,
            out("rax") _,
            clobber_abi("C"),
        );
    }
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
pub unsafe fn raw_switch_stacks(from: *mut MachineContext, to: *const MachineContext) {
    // SAFETY: `rcx` (`from`) and `rdx` (`to`) are pinned volatile registers, 16-byte-aligned for `movaps`,
    // and `gs:[0x08]`, `gs:[0x10]`, `gs:[0x1478]` are swapped before switching `rsp`.
    unsafe {
        core::arch::asm!(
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
            in("rcx") from,
            in("rdx") to,
            out("rax") _,
            clobber_abi("C"),
        );
    }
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
    let status: u64;
    let payload: u64;
    // SAFETY: Saves AAPCS64 callee-saved registers + `sp` + landing pad `3f` into `*jmp_ctx`,
    // invokes `body(arg)` preserving `jmp_ctx` in `x19`, and restores `x19, x29, x30` on normal return.
    unsafe {
        core::arch::asm!(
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
            "mov x1, x0",
            "mov x0, #0",
            "ldp x29, x30, [x19, #80]",
            "ldp x19, x20, [x19, #0]",
            "b 4f",
            "3:",
            "4:",
            in("x0") jmp_ctx,
            in("x1") body,
            in("x2") arg,
            lateout("x0") status,
            lateout("x1") payload,
            clobber_abi("C"),
        );
    }
    if status == 0 {
        ArchCatchOutcome::Returned(payload)
    } else {
        ArchCatchOutcome::Raised(payload)
    }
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
    let status: u64;
    let payload: u64;
    // SAFETY: Preserves `x18` (`TEB`) and snapshots `[x18, #0x08]`, `[x18, #0x10]`, `[x18, #0x1478]`.
    unsafe {
        core::arch::asm!(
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
            "mov x1, x0",
            "mov x0, #0",
            "ldp x29, x30, [x19, #80]",
            "ldp x19, x20, [x19, #0]",
            "b 4f",
            "3:",
            "4:",
            in("x0") jmp_ctx,
            in("x1") body,
            in("x2") arg,
            lateout("x0") status,
            lateout("x1") payload,
            clobber_abi("C"),
        );
    }
    if status == 0 {
        ArchCatchOutcome::Returned(payload)
    } else {
        ArchCatchOutcome::Raised(payload)
    }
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
    let status: u64;
    let payload: u64;
    // SAFETY: Saves `SysV` callee-saved registers + `rsp` + landing pad `3f` into `*jmp_ctx`.
    unsafe {
        core::arch::asm!(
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
            "mov r12, rsp",
            "sub rsp, 128",
            "and rsp, -16",
            "mov rax, rsi",
            "mov rdi, rdx",
            "call rax",
            "mov rsp, r12",
            "mov rdx, rax",
            "xor eax, eax",
            "mov r12, [rbx + 16]",
            "mov rbx, [rbx + 0]",
            "jmp 4f",
            "3:",
            "4:",
            in("rdi") jmp_ctx,
            in("rsi") body,
            in("rdx") arg,
            lateout("rax") status,
            lateout("rdx") payload,
            clobber_abi("C"),
        );
    }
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
#[unsafe(no_mangle)]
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

/// Global index mapping paused fiber `saved_sp` addresses to their [`MachineContext`] snapshots for GC unwinding.
static PAUSED_CONTEXTS_BY_SP: OnceLock<Mutex<BTreeMap<usize, MachineContext>>> = OnceLock::new();

/// Extracts the saved stack-pointer address from `mc` for the compiled host target ABI.
///
/// # Arguments
/// * `mc` - Snapshot [`MachineContext`].
///
/// Extracts the architecture stack pointer (`sp` / `rsp`) saved inside `mc`.
///
/// # Arguments
/// * `mc` - Saved [`MachineContext`].
///
/// # Returns
/// Saved stack pointer (`0` if uninitialized).
#[cfg(not(target_family = "wasm"))]
#[must_use]
pub fn extract_machine_context_sp(mc: &MachineContext) -> usize {
    #[cfg(target_arch = "aarch64")]
    let raw_sp = mc.words.get(20).copied().unwrap_or(0);
    #[cfg(all(target_arch = "x86_64", not(windows)))]
    let raw_sp = mc.words.get(6).copied().unwrap_or(0);
    #[cfg(all(target_arch = "x86_64", windows))]
    let raw_sp = mc.words.get(8).copied().unwrap_or(0);
    usize::try_from(raw_sp).unwrap_or(0)
}

/// Extracts the architecture frame pointer (`x29` on `aarch64`, `rbp` on `x86_64`) saved inside `mc`.
///
/// # Arguments
/// * `mc` - Saved [`MachineContext`].
///
/// # Returns
/// Saved frame pointer (`0` if uninitialized).
#[cfg(not(target_family = "wasm"))]
#[must_use]
pub fn extract_machine_context_fp(mc: &MachineContext) -> usize {
    #[cfg(target_arch = "aarch64")]
    let raw_fp = mc.words.get(10).copied().unwrap_or(0);
    #[cfg(target_arch = "x86_64")]
    let raw_fp = mc.words.get(1).copied().unwrap_or(0);
    usize::try_from(raw_fp).unwrap_or(0)
}

/// Returns the global paused [`MachineContext`] index keyed by stack pointer (`low_sp`).
///
/// # Returns
/// Static mutex-guarded `BTreeMap<usize, MachineContext>`.
fn paused_contexts_table() -> &'static Mutex<BTreeMap<usize, MachineContext>> {
    PAUSED_CONTEXTS_BY_SP.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Records `mc` under non-zero `sp` in the global paused-context index so `.eh_frame` / `.pdata` GC unwinders
/// can virtually unwind paused parent-handler and continuation fiber stacks.
///
/// # Arguments
/// * `sp` - Paused stack pointer (`low_sp`).
/// * `mc` - Saved [`MachineContext`] at `sp`.
pub fn record_paused_context_for_sp(sp: usize, mc: MachineContext) {
    if sp != 0 {
        let mut map = paused_contexts_table()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = map.insert(sp, mc);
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

/// Looks up the saved [`MachineContext`] of a paused fiber whose stack begins at `sp`.
///
/// # Arguments
/// * `sp` - Lower stack address (`low_sp`) of a candidate fiber scan interval.
///
/// # Returns
/// `Some(MachineContext)` if `sp` belongs to a registered paused fiber, else `None`.
#[must_use]
pub fn lookup_paused_context_by_sp(sp: usize) -> Option<MachineContext> {
    let map = paused_contexts_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    map.get(&sp).copied()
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
#[unsafe(no_mangle)]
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
#[unsafe(no_mangle)]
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
#[unsafe(no_mangle)]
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

/// Executes `body(arg)` under either the registered native Wasm EH `try_table` hook or the
/// portable pure-Rust / Asyncify unwind state machine.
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
    let mut scratch = Box::new([0_u64; 512]);
    let base_addr = scratch.as_mut_ptr().expose_provenance();
    let hdr_reserved = size_of::<wasm_fiber::AsyncifyHeader>().max(16);
    // SAFETY: `scratch` is a 4096-byte heap allocation; `jmp_ctx` was verified non-null above.
    unsafe {
        core::ptr::with_exposed_provenance_mut::<wasm_fiber::AsyncifyHeader>(base_addr).write(
            wasm_fiber::AsyncifyHeader {
                stack_ptr: base_addr.saturating_add(hdr_reserved),
                stack_end: base_addr.saturating_add(4096),
            },
        );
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
    drop(scratch);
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
#[cfg(not(target_family = "wasm"))]
#[derive(Debug, Default)]
struct HostFiberArchState {
    /// Monotonic context identifier generator.
    next_id: u64,
    /// Heap-pinned `Box<MachineContext>` slots whose raw addresses stay stable across map inserts.
    slots: BTreeMap<StackContextId, Box<MachineContext>>,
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
            let [.., w30, w31, w32, _, _, _] = &mut mc.words;
            *w30 = sb;
            *w31 = sl;
            *w32 = ds;
            mc
        };
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.next_id = guard.next_id.saturating_add(1);
        let id = StackContextId(guard.next_id);
        guard.slots.insert(id, Box::new(root_mc));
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
        guard.next_id = guard.next_id.saturating_add(1);
        let id = StackContextId(guard.next_id);
        guard.slots.insert(id, Box::new(ctx));
        drop(guard);
        Ok(id)
    }

    unsafe fn switch_stacks(&self, from: StackContextId, to: StackContextId) -> OlangResult<()> {
        if from == to {
            return Err(OlangError::RuntimeFault {
                subsystem: "arch",
                reason: format!("cannot switch host fiber context {} onto itself", from.0),
            });
        }
        let (from_ptr, to_ptr) = {
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let f_ptr = guard
                .slots
                .get_mut(&from)
                .map(|b| core::ptr::from_mut::<MachineContext>(&mut **b))
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "arch",
                    reason: format!("unknown source host fiber context {}", from.0),
                })?;
            let t_ptr = guard
                .slots
                .get(&to)
                .map(|b| core::ptr::from_ref::<MachineContext>(&**b))
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "arch",
                    reason: format!("unknown target host fiber context {}", to.0),
                })?;
            drop(guard);
            (f_ptr, t_ptr)
        };
        // IMPORTANT: `guard` was dropped BEFORE jumping across stacks so `self.state` is never left locked!
        // SAFETY: Both `from_ptr` and `to_ptr` point to heap-pinned `Box<MachineContext>` instances
        // that remain allocated while active.
        unsafe { raw_switch_stacks(from_ptr, to_ptr) };
        Ok(())
    }

    fn destroy_context(&self, ctx: StackContextId) -> OlangResult<()> {
        let removed = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .slots
            .remove(&ctx)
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
    /// Reads the saved stack pointer (`sp` on `aarch64`, `rsp` on `x86_64`) for `ctx`, if registered.
    ///
    /// # Arguments
    /// * `ctx` - [`StackContextId`] registered in `self`.
    ///
    /// # Returns
    /// `Some(saved_sp_addr)` when `ctx` exists and has a non-zero saved stack pointer, else `None`.
    #[must_use]
    pub fn saved_sp(&self, ctx: StackContextId) -> Option<usize> {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mc_opt = guard.slots.get(&ctx).map(|b| **b);
        drop(guard);
        let mc = mc_opt?;
        let sp = extract_machine_context_sp(&mc);
        if sp != 0 {
            record_paused_context_for_sp(sp, mc);
            Some(sp)
        } else {
            None
        }
    }

    /// Permanently resumes `to` without saving the departing completed fiber's registers (`-> !`).
    ///
    /// # Arguments
    /// * `to` - Valid [`StackContextId`] registered in `self`.
    ///
    /// # Safety
    /// Caller must ensure `to` is a valid live context in `self` whose stack is ready to resume.
    pub unsafe fn jump_to_context_noreturn(&self, to: StackContextId) -> ! {
        let to_ptr = {
            let guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.slots.get(&to).map_or(core::ptr::null(), |b| {
                core::ptr::from_ref::<MachineContext>(&**b)
            })
        };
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
            .slots
            .remove(&ctx)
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
        guard.next_id = guard.next_id.saturating_add(1);
        let id = StackContextId(guard.next_id);
        guard.slots.insert(id, Box::new(mc));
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
