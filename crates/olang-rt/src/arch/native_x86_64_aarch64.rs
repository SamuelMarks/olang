// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `aarch64` (`AAPCS64` / Windows) and `x86_64` (`SysV` / `Win64`) inline-assembly context switches and `arch_try_call`.

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use super::{ArchCatchOutcome, MachineContext};

/// Naked `aarch64` fiber bootstrap trampoline invoking `x19(x20)` with root `fp = 0`, `lr = 0`.
///
/// # Safety
/// Must only be jumped to via [`raw_switch_stacks`] with `x19` holding a valid [`FiberEntryFn`](crate::ports::FiberEntryFn)
/// and `sp` pointing to a 16-byte-aligned fiber stack top.
#[cfg(target_arch = "aarch64")]
#[unsafe(naked)]
pub(super) unsafe extern "C" fn host_fiber_entry_trampoline() -> ! {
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
/// Must only be jumped to via [`raw_switch_stacks`] with `r12` holding a valid [`FiberEntryFn`](crate::ports::FiberEntryFn)
/// and `rsp` pointing to a valid fiber stack top.
#[cfg(all(target_arch = "x86_64", not(windows)))]
#[unsafe(naked)]
pub(super) unsafe extern "C" fn host_fiber_entry_trampoline() -> ! {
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
/// Must only be jumped to via [`raw_switch_stacks`] with `r12` holding a valid [`FiberEntryFn`](crate::ports::FiberEntryFn)
/// and `rsp` pointing inside the active fiber's `NT_TIB` `[StackLimit, StackBase)` range.
#[cfg(all(target_arch = "x86_64", windows))]
#[unsafe(naked)]
pub(super) unsafe extern "C" fn host_fiber_entry_trampoline() -> ! {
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

/// Naked Windows `ARM64` SEH-annotated `try_call` helper (`32`-byte frame) preserving `TEB` (`x18`)
/// stack bounds while keeping `.pdata`/`.xdata` unwind metadata exact across `ntdll!RtlVirtualUnwind`.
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
#[cfg_attr(feature = "c-abi", unsafe(no_mangle))]
#[unsafe(naked)]
unsafe extern "C" fn olang_rt_raw_win_arm64_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
    out_payload: *mut u64,
) -> u64 {
    core::arch::naked_asm!(
        ".seh_proc olang_rt_raw_win_arm64_try_call",
        "stp x29, x30, [sp, #-32]!",
        ".seh_save_fplr_x 32",
        "mov x29, sp",
        ".seh_set_fp",
        ".seh_endprologue",
        "str x3, [sp, #16]",
        "stp x19, x20, [x0, #0]",
        "stp x21, x22, [x0, #16]",
        "stp x23, x24, [x0, #32]",
        "stp x25, x26, [x0, #48]",
        "stp x27, x28, [x0, #64]",
        "ldp x9,  x10, [sp, #0]",
        "stp x9,  x10, [x0, #80]",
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
        "mov x9, x1",
        "mov x0, x2",
        "blr x9",
        "ldr x9, [sp, #16]",
        "str x0, [x9, #0]",
        "mov x0, #0",
        ".seh_startepilogue",
        "ldp x29, x30, [sp], #32",
        ".seh_save_fplr_x 32",
        ".seh_endepilogue",
        "ret",
        "3:",
        "ldr x9, [sp, #16]",
        "str x1, [x9, #0]",
        ".seh_startepilogue",
        "ldp x29, x30, [sp], #32",
        ".seh_save_fplr_x 32",
        ".seh_endepilogue",
        "ret",
        ".seh_endproc",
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
#[cfg_attr(feature = "c-abi", unsafe(no_mangle))]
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
#[cfg_attr(feature = "c-abi", unsafe(no_mangle))]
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
#[cfg_attr(feature = "c-abi", unsafe(no_mangle))]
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
#[cfg_attr(feature = "c-abi", unsafe(no_mangle))]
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
#[cfg_attr(feature = "c-abi", unsafe(no_mangle))]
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
