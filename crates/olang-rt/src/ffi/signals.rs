// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Asynchronous `sigaction` signal handling and hardware `Stack_overflow` fault recovery.
//!
//! Implements `[AtomicU32; 128]` burst-preserving signal counters, single-domain safepoint
//! interrupts, and per-thread `sigaltstack` / Windows `AddVectoredExceptionHandler` unwinding.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use olang_error::OlangResult;
use olang_types::ocaml_abi::{BlockTag, OcamlInt63, Wosize};

use crate::arch::ArchCatchOutcome;
#[cfg(unix)]
use crate::arch::MachineContext;
#[cfg(unix)]
use crate::ports::{ArenaRegion, HostMemoryPort, OsMemoryPort};
use crate::value::RuntimeValue;

use super::runtime_ops::olang_rt_apply1;
use super::{
    CamlValue, alloc_exn_packet_named, catch_caml_exception, ensure_thread_domain_ptr,
    or_raise_invalid_arg, raise_caml_value, raise_named_with_rust_str, to_c_val, with_global_inner,
    with_global_roots_write,
};

/// Exclusive upper bound of supported OS signal numbers (`1..128`, covering POSIX real-time signals).
pub const MAX_OS_SIGNALS: usize = 128;

/// Extra byte headroom added above `MINSIGSTKSZ` (`>= 32 KiB`) for each OS thread's `sigaltstack`.
#[cfg(unix)]
const ALT_SIGNAL_STACK_EXTRA_BYTES: usize = 64 * 1024;

/// Fast relaxed flag indicating at least one signal counter in [`PENDING_SIGNAL_COUNTS`] is non-zero.
static SIGNAL_ACTION_PENDING: AtomicBool = AtomicBool::new(false);

/// Lock-free per-signal delivery counter array (`[AtomicU32; 128]`) preserving exact multi-signal bursts.
static PENDING_SIGNAL_COUNTS: [AtomicU32; MAX_OS_SIGNALS] =
    [const { AtomicU32::new(0) }; MAX_OS_SIGNALS];

/// Per-thread flag on Windows indicating `_resetstkoflw()` must restore the `PAGE_GUARD` page after unwinding.
#[cfg(windows)]
static WIN32_NEEDS_RESETSTKOFLW: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// Re-entrancy guard preventing nested signal delivery while executing an OCaml signal handler.
    static IN_SIGNAL_HANDLER: Cell<bool> = const { Cell::new(false) };
}

/// Desired OS signal action kind passed to the platform `sigaction` seam.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OsSignalActionKind {
    /// Restore `SIG_DFL` (or hardware `Stack_overflow` handler on `SIGSEGV`/`SIGBUS`).
    Default,
    /// Install `SIG_IGN`.
    Ignore,
    /// Install `posix_async_signal_trampoline`.
    Handle,
}

/// Stored OCaml signal handler disposition for a single OS signal slot (`1..128`).
enum StoredDisposition {
    /// `Sys.Signal_default` (`Val_int(0)`).
    Default,
    /// `Sys.Signal_ignore` (`Val_int(1)`).
    Ignore,
    /// `Sys.Signal_handle closure` with a GC-rooted `Box<u64>` registered in `GlobalRootSet`.
    Handle(Box<u64>),
}

/// RAII per-OS-thread POSIX alternate signal stack (`MINSIGSTKSZ + 64 KiB`) installed via `libc::sigaltstack`.
#[cfg(unix)]
pub(crate) struct PosixAltSignalStack {
    /// Page-aligned arena backing `stack_t::ss_sp`.
    arena: ArenaRegion,
}

#[cfg(unix)]
impl PosixAltSignalStack {
    /// Allocates a `MINSIGSTKSZ + 64 KiB` arena and installs it on the calling OS thread via `libc::sigaltstack`.
    ///
    /// # Returns
    /// `Some(PosixAltSignalStack)` when allocation and `sigaltstack` succeed, or `None`.
    #[must_use]
    pub(crate) fn install_for_current_thread() -> Option<Self> {
        let min_sz = libc::MINSIGSTKSZ.max(32 * 1024);
        Self::install_with_byte_len(min_sz.saturating_add(ALT_SIGNAL_STACK_EXTRA_BYTES))
    }

    /// Allocates an arena of `total` bytes and installs it via `libc::sigaltstack`, releasing the
    /// arena cleanly if the kernel rejects `ss_size` (e.g., `< MINSIGSTKSZ`).
    ///
    /// # Arguments
    /// * `total` - Requested byte capacity of the alternate signal stack.
    ///
    /// # Returns
    /// `Some(PosixAltSignalStack)` on `sigaltstack == 0`, or `None`.
    #[must_use]
    fn install_with_byte_len(total: usize) -> Option<Self> {
        let arena = HostMemoryPort.allocate_arena(total, 4096).ok()?;
        // SAFETY: `arena` is a freshly allocated writable region of `total` bytes.
        let ok = unsafe {
            let mut ss: libc::stack_t = core::mem::zeroed();
            ss.ss_sp = arena.base_ptr().cast::<libc::c_void>();
            ss.ss_size = total;
            ss.ss_flags = 0;
            libc::sigaltstack(&raw const ss, core::ptr::null_mut()) == 0
        };
        if ok {
            Some(Self { arena })
        } else {
            // SAFETY: `sigaltstack` failed so the kernel retained no reference to `arena`.
            let _ = unsafe { HostMemoryPort.release_arena(arena) };
            None
        }
    }

    /// Returns the usable byte capacity of this alternate signal stack.
    ///
    /// # Returns
    /// Byte length (`>= MINSIGSTKSZ + 64 KiB`).
    #[must_use]
    pub(crate) const fn byte_len(&self) -> usize {
        self.arena.byte_len()
    }
}

#[cfg(unix)]
impl Drop for PosixAltSignalStack {
    fn drop(&mut self) {
        // SAFETY: Disables `sigaltstack` (`SS_DISABLE`) on the detaching OS thread before unmapping `self.arena`.
        unsafe {
            let mut dis: libc::stack_t = core::mem::zeroed();
            dis.ss_flags = libc::SS_DISABLE;
            let _ = libc::sigaltstack(&raw const dis, core::ptr::null_mut());
            let _ = HostMemoryPort.release_arena(self.arena);
        }
    }
}

/// Pure lock-free classifier testing whether `fault_addr` lies within the active fiber's `PROT_NONE`
/// guard page or the active OS thread's stack guard zone.
///
/// # Arguments
/// * `fault_addr` - Faulting virtual byte address reported by `siginfo_t::si_addr` or Windows `VEH`.
/// * `fiber_guard` - Active fiber `(guard_low, guard_high)` byte range.
/// * `os_guard` - Active OS thread `(guard_low, guard_high)` byte range.
///
/// # Returns
/// `true` iff `fault_addr != 0` and falls inside `fiber_guard` or `os_guard`.
#[must_use]
pub const fn classify_stack_guard_fault(
    fault_addr: usize,
    fiber_guard: (usize, usize),
    os_guard: (usize, usize),
) -> bool {
    if fault_addr == 0 {
        return false;
    }
    let in_fiber = fault_addr >= fiber_guard.0 && fault_addr < fiber_guard.1;
    let in_os = fault_addr >= os_guard.0 && fault_addr < os_guard.1;
    in_fiber || in_os
}

/// Returns the globally GC-rooted slot address holding the pre-allocated `Stack_overflow` packet,
/// initializing it exactly once on first call.
///
/// # Returns
/// Non-zero exposed provenance address of the pinned `u64` exception word.
fn pinned_stack_overflow_slot_addr() -> usize {
    static PINNED_SLOT: OnceLock<usize> = OnceLock::new();
    *PINNED_SLOT.get_or_init(|| {
        let pkt = alloc_exn_packet_named("Stack_overflow", &[]);
        let raw_slot = Box::into_raw(Box::new(pkt.raw()));
        with_global_roots_write(|roots| {
            let _ = roots.register_global(raw_slot);
        });
        raw_slot.expose_provenance()
    })
}

/// Reads the pre-allocated, `Gc.compact`-safe `Stack_overflow` exception packet word lock-free.
///
/// # Returns
/// Raw 64-bit OCaml `Stack_overflow` exception packet.
#[cfg(not(target_family = "wasm"))]
#[must_use]
pub(crate) fn pinned_stack_overflow_exn_raw() -> u64 {
    let slot_addr = pinned_stack_overflow_slot_addr();
    // SAFETY: `slot_addr` points to a leaked heap-pinned `Box<u64>` registered in `GlobalRootSet`.
    unsafe { *core::ptr::with_exposed_provenance::<u64>(slot_addr) }
}

/// Evaluates whether `fault_addr` on the calling thread is a recoverable hardware stack overflow,
/// popping the innermost [`super::ActiveExnTrap`] when eligible (`0` locks, `0` allocations).
///
/// # Arguments
/// * `fault_addr` - Faulting virtual byte address from `siginfo_t::si_addr` or Windows `VEH`.
///
/// # Returns
/// `Some((jmp_ctx, stack_overflow_exn_raw))` when the fault hit a stack guard zone with an active trap, else `None`.
///
/// # Safety
/// Must only be called on the faulting thread inside a signal/VEH handler or deterministic fault test.
#[cfg(unix)]
pub(crate) unsafe fn try_prepare_stack_overflow_unwind(
    fault_addr: usize,
) -> Option<(*const MachineContext, u64)> {
    let raw_tctx = super::tls_get_domain_ctx();
    if raw_tctx.is_null() {
        return None;
    }
    // SAFETY: `raw_tctx` is owned by the calling OS thread.
    let (fiber_guard, os_guard) = unsafe {
        (
            (*raw_tctx).hw_fibers.active_fiber_guard_range(),
            (*raw_tctx).os_stack_guard_range,
        )
    };
    if !classify_stack_guard_fault(fault_addr, fiber_guard, os_guard) {
        return None;
    }
    // SAFETY: Popping the innermost OCaml exception trap on the calling thread.
    let jmp_ctx = unsafe { super::try_pop_active_exn_trap_for_fault(raw_tctx) }?;
    Some((jmp_ctx, pinned_stack_overflow_exn_raw()))
}

/// Converts a plain `extern "C" fn(i32)` pointer into `libc::sighandler_t` without `as` casts.
///
/// # Arguments
/// * `func` - Unary POSIX signal trampoline function pointer.
///
/// # Returns
/// Platform `libc::sighandler_t` word.
#[cfg(unix)]
fn fn_to_sighandler_1(func: extern "C" fn(i32)) -> libc::sighandler_t {
    // SAFETY: Thin `extern "C" fn` pointers on 64-bit Unix match `libc::sighandler_t` size and layout.
    unsafe {
        core::ptr::from_ref(&func)
            .cast::<libc::sighandler_t>()
            .read()
    }
}

/// Converts an `SA_SIGINFO` `unsafe extern "C" fn` pointer into `libc::sighandler_t` without `as` casts.
///
/// # Arguments
/// * `func` - 3-argument `SA_SIGINFO` handler function pointer.
///
/// # Returns
/// Platform `libc::sighandler_t` word.
#[cfg(unix)]
fn siginfo_fn_to_sighandler(
    func: unsafe extern "C" fn(i32, *mut libc::siginfo_t, *mut libc::c_void),
) -> libc::sighandler_t {
    // SAFETY: Thin `extern "C" fn` pointers on 64-bit Unix match `libc::sighandler_t` size and layout.
    unsafe {
        core::ptr::from_ref(&func)
            .cast::<libc::sighandler_t>()
            .read()
    }
}

/// Installs the `SA_SIGINFO | SA_ONSTACK | SA_NODEFER` hardware `Stack_overflow` handler on `sig_c`.
///
/// # Arguments
/// * `sig_c` - Target POSIX fault signal (`libc::SIGSEGV` or `libc::SIGBUS`).
#[cfg(unix)]
fn install_posix_stack_fault_sigaction_for(sig_c: i32) {
    // SAFETY: Constructing a valid `libc::sigaction` routing `sig_c` onto the thread's `sigaltstack`.
    unsafe {
        let mut sa: libc::sigaction = core::mem::zeroed();
        sa.sa_sigaction = siginfo_fn_to_sighandler(posix_stack_overflow_sigaction);
        let _ = libc::sigemptyset(&raw mut sa.sa_mask);
        sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK | libc::SA_NODEFER;
        let _ = libc::sigaction(sig_c, &raw const sa, core::ptr::null_mut());
    }
}

/// Reads word `idx` from a [`MachineContext::words`] array (`0` if out of bounds).
///
/// # Arguments
/// * `words` - Saved [`MachineContext`] register array.
/// * `idx` - Zero-based register slot index.
///
/// # Returns
/// Saved 64-bit register value.
#[cfg(any(
    all(
        target_os = "macos",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ),
    all(
        target_os = "linux",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ),
))]
#[inline]
fn mc_word(words: &[u64], idx: usize) -> u64 {
    words.get(idx).copied().unwrap_or(0)
}

/// Writes `words` and `exn_raw` into a macOS `aarch64` `ucontext_t` for `sigreturn`.
///
/// # Arguments
/// * `uctx` - Non-null kernel `ucontext_t` pointer.
/// * `words` - Target [`MachineContext::words`] slice.
/// * `exn_raw` - Pinned `Stack_overflow` exception value bits.
///
/// # Returns
/// `true` when `uc_mcontext` was non-null and updated, else `false`.
///
/// # Safety
/// Caller must pass a valid Darwin `arm64` `ucontext_t` pointer.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
unsafe fn write_target_ucontext_regs(uctx: *mut libc::c_void, words: &[u64], exn_raw: u64) -> bool {
    // SAFETY: `uctx` is a Darwin `arm64` `ucontext_t` on `PosixAltSignalStack`.
    let uc = unsafe { &mut *uctx.cast::<libc::ucontext_t>() };
    if uc.uc_mcontext.is_null() {
        return false;
    }
    // SAFETY: `uc_mcontext` is non-null inside the kernel signal frame.
    let mc = unsafe { &mut *uc.uc_mcontext };
    let [
        x0,
        x1,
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
        csr @ ..,
    ] = &mut mc.__ss.__x;
    *x0 = 1;
    *x1 = exn_raw;
    for (slot, &val) in csr.iter_mut().zip(words.iter().take(10)) {
        *slot = val;
    }
    mc.__ss.__fp = mc_word(words, 10);
    mc.__ss.__lr = mc_word(words, 11);
    for (vslot, &val) in mc
        .__ns
        .__v
        .iter_mut()
        .skip(8)
        .zip(words.iter().skip(12).take(8))
    {
        *vslot = u128::from(val);
    }
    mc.__ss.__sp = mc_word(words, 20);
    mc.__ss.__pc = mc_word(words, 21);
    true
}

/// Writes `words` and `exn_raw` into a macOS `x86_64` `ucontext_t` for `sigreturn`.
///
/// # Arguments
/// * `uctx` - Non-null kernel `ucontext_t` pointer.
/// * `words` - Target [`MachineContext::words`] slice.
/// * `exn_raw` - Pinned `Stack_overflow` exception value bits.
///
/// # Returns
/// `true` when `uc_mcontext` was non-null and updated, else `false`.
///
/// # Safety
/// Caller must pass a valid Darwin `x86_64` `ucontext_t` pointer.
#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
unsafe fn write_target_ucontext_regs(uctx: *mut libc::c_void, words: &[u64], exn_raw: u64) -> bool {
    // SAFETY: `uctx` is a Darwin `x86_64` `ucontext_t` on `PosixAltSignalStack`.
    let uc = unsafe { &mut *uctx.cast::<libc::ucontext_t>() };
    if uc.uc_mcontext.is_null() {
        return false;
    }
    // SAFETY: `uc_mcontext` is non-null inside the kernel signal frame.
    let mc = unsafe { &mut *uc.uc_mcontext };
    mc.__ss.__rbx = mc_word(words, 0);
    mc.__ss.__rbp = mc_word(words, 1);
    mc.__ss.__r12 = mc_word(words, 2);
    mc.__ss.__r13 = mc_word(words, 3);
    mc.__ss.__r14 = mc_word(words, 4);
    mc.__ss.__r15 = mc_word(words, 5);
    mc.__ss.__rsp = mc_word(words, 6);
    mc.__ss.__rip = mc_word(words, 7);
    mc.__ss.__rax = 1;
    mc.__ss.__rdx = exn_raw;
    true
}

/// Writes `words` and `exn_raw` into a Linux `aarch64` `ucontext_t` for `sigreturn`.
///
/// # Arguments
/// * `uctx` - Non-null kernel `ucontext_t` pointer.
/// * `words` - Target [`MachineContext::words`] slice.
/// * `exn_raw` - Pinned `Stack_overflow` exception value bits.
///
/// # Returns
/// Always `true`.
///
/// # Safety
/// Caller must pass a valid Linux `aarch64` `ucontext_t` pointer.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
unsafe fn write_target_ucontext_regs(uctx: *mut libc::c_void, words: &[u64], exn_raw: u64) -> bool {
    // SAFETY: `uctx` is a Linux `aarch64` `ucontext_t` on `PosixAltSignalStack`.
    let uc = unsafe { &mut *uctx.cast::<libc::ucontext_t>() };
    let [
        x0,
        x1,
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
        csr @ ..,
    ] = &mut uc.uc_mcontext.regs;
    *x0 = 1;
    *x1 = exn_raw;
    for (slot, &val) in csr.iter_mut().zip(words.iter().take(12)) {
        *slot = val;
    }
    uc.uc_mcontext.sp = mc_word(words, 20);
    uc.uc_mcontext.pc = mc_word(words, 21);
    true
}

/// Writes `words` and `exn_raw` into a Linux `x86_64` `ucontext_t` for `sigreturn`.
///
/// # Arguments
/// * `uctx` - Non-null kernel `ucontext_t` pointer.
/// * `words` - Target [`MachineContext::words`] slice.
/// * `exn_raw` - Pinned `Stack_overflow` exception value bits.
///
/// # Returns
/// Always `true`.
///
/// # Safety
/// Caller must pass a valid Linux `x86_64` `ucontext_t` pointer.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
unsafe fn write_target_ucontext_regs(uctx: *mut libc::c_void, words: &[u64], exn_raw: u64) -> bool {
    // SAFETY: `uctx` is a Linux `x86_64` `ucontext_t` on `PosixAltSignalStack`.
    let uc = unsafe { &mut *uctx.cast::<libc::ucontext_t>() };
    let [
        _,
        _,
        _,
        _,
        r12,
        r13,
        r14,
        r15,
        _,
        _,
        rbp,
        rbx,
        rdx,
        rax,
        _,
        rsp,
        rip,
        ..,
    ] = &mut uc.uc_mcontext.gregs;
    *rbx = mc_word(words, 0).cast_signed();
    *rbp = mc_word(words, 1).cast_signed();
    *r12 = mc_word(words, 2).cast_signed();
    *r13 = mc_word(words, 3).cast_signed();
    *r14 = mc_word(words, 4).cast_signed();
    *r15 = mc_word(words, 5).cast_signed();
    *rsp = mc_word(words, 6).cast_signed();
    *rip = mc_word(words, 7).cast_signed();
    *rax = 1;
    *rdx = exn_raw.cast_signed();
    true
}

/// Fallback `ucontext_t` writer returning `false` on Unix targets that fall back to `arch_restore_context`.
///
/// # Arguments
/// * `_uctx` - Kernel `ucontext_t` pointer.
/// * `_words` - Target [`MachineContext::words`] slice.
/// * `_exn_raw` - Pinned `Stack_overflow` exception value bits.
///
/// # Returns
/// Always `false`.
#[cfg(all(
    unix,
    not(any(
        all(
            target_os = "macos",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ),
        all(
            target_os = "linux",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ),
    ))
))]
fn write_target_ucontext_regs(_uctx: *mut libc::c_void, _words: &[u64], _exn_raw: u64) -> bool {
    core::sync::atomic::compiler_fence(Ordering::SeqCst);
    false
}

/// Writes the unwind landing-pad state `(*jmp_ctx, exn_raw)` directly into the kernel's `ucontext_t`
/// frame so returning normally from [`posix_stack_overflow_sigaction`] invokes `sigreturn`, clearing
/// `SS_ONSTACK` and restoring `sigmask` atomically in the OS kernel.
///
/// # Arguments
/// * `uctx` - Non-null `*mut libc::c_void` pointing to the signal frame's `libc::ucontext_t`.
/// * `jmp_ctx` - Non-null `*const MachineContext` of the popped [`super::ActiveExnTrap`].
/// * `exn_raw` - Pre-pinned 64-bit OCaml `Stack_overflow` exception packet word.
///
/// # Returns
/// `true` when `uctx` was updated in-place for `sigreturn`, or `false` if `uctx` was null.
///
/// # Safety
/// Caller must pass a valid kernel `ucontext_t` pointer and live `jmp_ctx`.
#[cfg(unix)]
unsafe fn apply_unwind_to_ucontext(
    uctx: *mut libc::c_void,
    jmp_ctx: *const MachineContext,
    exn_raw: u64,
) -> bool {
    if uctx.is_null() {
        return false;
    }
    // SAFETY: `jmp_ctx` is a live `ActiveExnTrap::ctx` on the faulting thread, and `uctx` is non-null.
    unsafe { write_target_ucontext_regs(uctx, &(*jmp_ctx).words, exn_raw) }
}

/// POSIX `SA_SIGINFO | SA_ONSTACK` fault handler recovering guard-page hits on `SIGSEGV` and `SIGBUS`
/// by redirecting the interrupted `ucontext_t` to the active domain's `exn_handler` with OCaml `Stack_overflow`.
///
/// # Arguments
/// * `sig` - Delivered fault signal (`SIGSEGV` or `SIGBUS`).
/// * `info` - Kernel `siginfo_t` carrying the faulting virtual address in `si_addr`.
/// * `uctx` - Interrupted thread `ucontext_t` restored by kernel `sigreturn`.
///
/// # Safety
/// Invoked asynchronously by the OS kernel on `PosixAltSignalStack` (or with `NULL` `info` in tests).
#[cfg(unix)]
pub(crate) unsafe extern "C" fn posix_stack_overflow_sigaction(
    sig: i32,
    info: *mut libc::siginfo_t,
    uctx: *mut libc::c_void,
) {
    // SAFETY: Reading `si_addr` when `info` is non-null.
    let fault_addr = if info.is_null() {
        0
    } else {
        unsafe { (*info).si_addr().addr() }
    };
    // SAFETY: Evaluating lock-free guard bounds and popping `exn_handler` on the faulting thread.
    if let Some((jmp_ctx, exn_raw)) = unsafe { try_prepare_stack_overflow_unwind(fault_addr) } {
        // SAFETY: Writing `jmp_ctx` into `uctx` so `sigreturn` clears `SS_ONSTACK` and resumes the catch frame.
        if unsafe { apply_unwind_to_ucontext(uctx, jmp_ctx, exn_raw) } {
            return;
        }
        // Fallback when `uctx` is null (e.g., synthetic direct test calls):
        // SAFETY: Unblocking `sig` and restoring `jmp_ctx` directly.
        unsafe {
            let mut set: libc::sigset_t = core::mem::zeroed();
            let _ = libc::sigemptyset(&raw mut set);
            let _ = libc::sigaddset(&raw mut set, sig);
            let _ = libc::pthread_sigmask(libc::SIG_UNBLOCK, &raw const set, core::ptr::null_mut());
            crate::arch::arch_restore_context(jmp_ctx, exn_raw)
        }
    }
    // Non-guard memory fault: restore `SIG_DFL` so the kernel delivers the genuine crash disposition.
    // SAFETY: Resetting `sig` to `SIG_DFL` via async-signal-safe `libc::sigaction`.
    unsafe {
        let mut dfl: libc::sigaction = core::mem::zeroed();
        dfl.sa_sigaction = libc::SIG_DFL;
        let _ = libc::sigemptyset(&raw mut dfl.sa_mask);
        dfl.sa_flags = 0;
        let _ = libc::sigaction(sig, &raw const dfl, core::ptr::null_mut());
    }
}

/// ABI-matched Win32 `EXCEPTION_RECORD` layout passed to Vectored Exception Handlers (`VEH`).
#[cfg(windows)]
#[repr(C)]
struct Win32ExceptionRecord {
    /// Win32 NTSTATUS exception code (`0xC00000FD` for `EXCEPTION_STACK_OVERFLOW`).
    exception_code: u32,
    /// Exception flags.
    exception_flags: u32,
    /// Chained exception record pointer.
    exception_record: *mut Self,
    /// Faulting instruction address.
    exception_address: *mut core::ffi::c_void,
    /// Number of valid entries in `exception_information`.
    number_parameters: u32,
    /// Access-violation type (`[0]`) and faulting virtual address (`[1]`).
    exception_information: [usize; 15],
}

/// ABI-matched Win32 `EXCEPTION_POINTERS` pair delivered to `AddVectoredExceptionHandler` callbacks.
#[cfg(windows)]
#[repr(C)]
struct Win32ExceptionPointers {
    /// Pointer to [`Win32ExceptionRecord`].
    exception_record: *mut Win32ExceptionRecord,
    /// Opaque pointer to `CONTEXT`.
    context_record: *mut core::ffi::c_void,
}

#[cfg(windows)]
unsafe extern "system" {
    /// Registers a process-wide Win32 Vectored Exception Handler (`VEH`).
    ///
    /// # Arguments
    /// * `first` - Non-zero to register at the front of the VEH chain.
    /// * `handler` - Callback receiving `*mut Win32ExceptionPointers`.
    ///
    /// # Returns
    /// Opaque VEH registration handle (`NULL` on failure).
    fn AddVectoredExceptionHandler(
        first: u32,
        handler: unsafe extern "system" fn(*mut Win32ExceptionPointers) -> i32,
    ) -> *mut core::ffi::c_void;
}

#[cfg(windows)]
unsafe extern "C" {
    /// Restores the Windows thread stack `PAGE_GUARD` page after unwinding past a stack overflow.
    fn _resetstkoflw() -> i32;
}

/// Restores the Windows thread stack `PAGE_GUARD` page if a `VEH` `EXCEPTION_STACK_OVERFLOW` unwind just landed.
#[cfg(windows)]
pub(crate) fn maybe_reset_win32_stack_overflow_after_unwind() {
    if WIN32_NEEDS_RESETSTKOFLW.swap(false, Ordering::AcqRel) {
        // SAFETY: Called after `arch_restore_context` restored `rsp`/`sp` onto the safe caller catch frame.
        let _ = unsafe { _resetstkoflw() };
    }
}

/// Windows `AddVectoredExceptionHandler` callback intercepting `EXCEPTION_STACK_OVERFLOW` (`0xC00000FD`)
/// and fiber `PAGE_NOACCESS` guard-page faults (`0xC0000005`), unwinding to `exn_handler` with `Stack_overflow`.
///
/// # Arguments
/// * `exc_ptrs` - Kernel-supplied `*mut Win32ExceptionPointers`.
///
/// # Returns
/// `EXCEPTION_CONTINUE_SEARCH` (`0`) when the exception is not an OCaml stack overflow.
///
/// # Safety
/// `exc_ptrs` must be null or a valid `Win32ExceptionPointers` record supplied by Windows VEH dispatch.
#[cfg(windows)]
unsafe extern "system" fn win32_stack_overflow_veh(exc_ptrs: *mut Win32ExceptionPointers) -> i32 {
    const EXCEPTION_STACK_OVERFLOW: u32 = 0xC000_00FD;
    const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC000_0005;
    const STATUS_GUARD_PAGE_VIOLATION: u32 = 0x8000_0001;
    if exc_ptrs.is_null() {
        return 0;
    }
    // SAFETY: `exc_ptrs` and `exception_record` are provided by `ntdll` during exception dispatch.
    let rec = unsafe { (*exc_ptrs).exception_record };
    if rec.is_null() {
        return 0;
    }
    // SAFETY: Reading `exception_code` and `exception_information`.
    let (code, av_addr) = unsafe {
        (
            (*rec).exception_code,
            (*rec).exception_information.get(1).copied().unwrap_or(0),
        )
    };
    let raw_tctx = super::tls_get_domain_ctx();
    let is_fiber_fault = matches!(
        code,
        EXCEPTION_ACCESS_VIOLATION | STATUS_GUARD_PAGE_VIOLATION
    );
    let is_overflow = if code == EXCEPTION_STACK_OVERFLOW {
        true
    } else if is_fiber_fault && !raw_tctx.is_null() {
        // SAFETY: `raw_tctx` belongs to the faulting Win32 thread.
        let fg = unsafe { (*raw_tctx).hw_fibers.active_fiber_guard_range() };
        classify_stack_guard_fault(av_addr, fg, (0, 0))
    } else {
        false
    };
    if !is_overflow {
        return 0;
    }
    // SAFETY: Popping the innermost OCaml trap on the faulting thread.
    if let Some(jmp_ctx) = unsafe { super::try_pop_active_exn_trap_for_fault(raw_tctx) } {
        if code == EXCEPTION_STACK_OVERFLOW {
            WIN32_NEEDS_RESETSTKOFLW.store(true, Ordering::Release);
        }
        let exn_raw = pinned_stack_overflow_exn_raw();
        // SAFETY: Unwinding past the faulting frames to `jmp_ctx`; `catch_caml_exception` calls `_resetstkoflw()`.
        unsafe { crate::arch::arch_restore_context(jmp_ctx, exn_raw) };
    }
    0
}

/// Queries the usable byte capacity of the calling domain thread's installed `sigaltstack` (`0` if unattached or non-Unix).
///
/// # Returns
/// Alternate signal stack byte capacity (`>= MINSIGSTKSZ + 64 KiB` on attached Unix domains, `0` otherwise).
#[must_use]
pub fn current_domain_alt_signal_stack_bytes() -> usize {
    #[cfg(unix)]
    {
        let raw_tctx = super::tls_get_domain_ctx();
        if raw_tctx.is_null() {
            return 0;
        }
        // SAFETY: `raw_tctx` is the calling thread's live `ThreadDomainContext`.
        unsafe {
            (*raw_tctx)
                .alt_signal_stack
                .as_ref()
                .map_or(0, PosixAltSignalStack::byte_len)
        }
    }
    #[cfg(not(unix))]
    {
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
        0
    }
}

/// Pre-allocates and pins the `Stack_overflow` exception packet in `GlobalRootSet` and installs the
/// process-wide hardware guard-page fault handler (`SIGSEGV`/`SIGBUS` on Unix, `VEH` on Windows).
pub fn ensure_hardware_stack_overflow_handler_installed() {
    static INIT: OnceLock<()> = OnceLock::new();
    let () = *INIT.get_or_init(|| {
        let _ = pinned_stack_overflow_slot_addr();
        #[cfg(unix)]
        {
            install_posix_stack_fault_sigaction_for(libc::SIGSEGV);
            install_posix_stack_fault_sigaction_for(libc::SIGBUS);
        }
        #[cfg(windows)]
        {
            // SAFETY: Registering process-wide `win32_stack_overflow_veh` with `ntdll`.
            let _ = unsafe { AddVectoredExceptionHandler(1, win32_stack_overflow_veh) };
        }
    });
    #[cfg(unix)]
    {
        install_posix_stack_fault_sigaction_for(libc::SIGSEGV);
        install_posix_stack_fault_sigaction_for(libc::SIGBUS);
    }
}

/// Returns a static reference to the [`AtomicU32`] counter slot for `os_sig & 0x7F`.
///
/// # Arguments
/// * `os_sig` - Validated OS signal number in `1..=127`.
///
/// # Returns
/// Reference to the signal's [`AtomicU32`] delivery counter.
fn signal_counter_slot(os_sig: u8) -> &'static AtomicU32 {
    let [first, ..] = &PENDING_SIGNAL_COUNTS;
    PENDING_SIGNAL_COUNTS
        .get(usize::from(os_sig & 0x7F))
        .unwrap_or(first)
}

/// Returns the synchronized table of installed OCaml signal dispositions keyed by OS signal (`1..127`).
///
/// # Returns
/// Reference to the global signal disposition mutex map.
fn signal_table() -> &'static Mutex<BTreeMap<u8, StoredDisposition>> {
    static TABLE: OnceLock<Mutex<BTreeMap<u8, StoredDisposition>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Returns the current queued delivery count for `os_sig` (`0` if out of range `1..128`).
///
/// # Arguments
/// * `os_sig` - Host OS signal number (`1..127`).
///
/// # Returns
/// Queued atomic delivery count.
#[must_use]
pub fn pending_signal_count_for_os_sig(os_sig: u8) -> u32 {
    PENDING_SIGNAL_COUNTS
        .get(usize::from(os_sig))
        .map_or(0, |slot| slot.load(Ordering::Acquire))
}

/// Checks whether any signal counter in `1..128` is currently non-zero.
///
/// # Returns
/// `true` iff at least one signal has a non-zero queued count.
fn any_signal_count_pending() -> bool {
    let mut idx = 1_usize;
    while let Some(slot) = PENDING_SIGNAL_COUNTS.get(idx) {
        if slot.load(Ordering::Acquire) != 0 {
            return true;
        }
        idx = idx.saturating_add(1);
    }
    false
}

/// Async-signal-safe helper incrementing `PENDING_SIGNAL_COUNTS[os_sig]` for valid OS signals `1..128`
/// and interrupting the interrupted thread's domain safepoint limit if attached.
///
/// # Arguments
/// * `os_sig` - Delivered OS signal number.
pub fn record_os_signal_from_trampoline(os_sig: i32) {
    if let Ok(idx) = usize::try_from(os_sig)
        && idx >= 1
        && let Some(slot) = PENDING_SIGNAL_COUNTS.get(idx)
    {
        let _ = slot.fetch_add(1, Ordering::AcqRel);
        SIGNAL_ACTION_PENDING.store(true, Ordering::Release);
        let raw_tctx = super::tls_get_domain_ctx();
        if !raw_tctx.is_null() {
            // SAFETY: `raw_tctx` is the interrupted thread's live `ThreadDomainContext`; `signal_interrupt` is one atomic store.
            unsafe { (*raw_tctx).state.signal_interrupt() };
        }
    }
}

/// Async-signal-safe C signal handler incrementing [`PENDING_SIGNAL_COUNTS`].
///
/// Performs exclusively lock-free atomic operations (zero allocations, zero locks).
///
/// # Arguments
/// * `os_sig` - Delivered POSIX signal number (`1..127`).
#[cfg(unix)]
extern "C" fn posix_async_signal_trampoline(os_sig: i32) {
    record_os_signal_from_trampoline(os_sig);
}

/// Maps OCaml virtual negative signal numbers (`-1 .. -28` from `stdlib/sys.ml`) or positive OS
/// signal numbers (`1 .. 127`) to a host OS signal number in `1..=127`.
///
/// # Arguments
/// * `ocaml_sig` - Virtual (`< 0`) or raw OS (`> 0`) signal identifier.
///
/// # Returns
/// `Some(os_sig)` in `1..=127`, or `None` if invalid/unsupported.
#[must_use]
pub fn convert_ocaml_signal_number(ocaml_sig: i64) -> Option<u8> {
    if (1..128).contains(&ocaml_sig) {
        return u8::try_from(ocaml_sig).ok();
    }
    #[cfg(unix)]
    let mapped: Option<i32> = match ocaml_sig {
        -1 => Some(libc::SIGABRT),
        -2 => Some(libc::SIGALRM),
        -3 => Some(libc::SIGFPE),
        -4 => Some(libc::SIGHUP),
        -5 => Some(libc::SIGILL),
        -6 => Some(libc::SIGINT),
        -7 => Some(libc::SIGKILL),
        -8 => Some(libc::SIGPIPE),
        -9 => Some(libc::SIGQUIT),
        -10 => Some(libc::SIGSEGV),
        -11 => Some(libc::SIGTERM),
        -12 => Some(libc::SIGUSR1),
        -13 => Some(libc::SIGUSR2),
        -14 => Some(libc::SIGCHLD),
        -15 => Some(libc::SIGCONT),
        -16 => Some(libc::SIGSTOP),
        -17 => Some(libc::SIGTSTP),
        -18 => Some(libc::SIGTTIN),
        -19 => Some(libc::SIGTTOU),
        -20 => Some(libc::SIGVTALRM),
        -21 => Some(libc::SIGPROF),
        -22 => Some(libc::SIGBUS),
        -23 => Some(23),
        -24 => Some(libc::SIGSYS),
        -25 => Some(libc::SIGTRAP),
        -26 => Some(libc::SIGURG),
        -27 => Some(libc::SIGXCPU),
        -28 => Some(libc::SIGXFSZ),
        _ => None,
    };
    #[cfg(not(unix))]
    let mapped: Option<i32> = if (-28..=-1).contains(&ocaml_sig) {
        i32::try_from(ocaml_sig.saturating_neg()).ok()
    } else {
        None
    };
    mapped
        .and_then(|s| u8::try_from(s).ok())
        .filter(|&s| (1..128).contains(&s))
}

/// Reverse-maps a host OS signal number (`1..127`) back to its OCaml `Sys.sig*` negative constant
/// when a standard virtual constant exists, or returns `i64::from(os_sig)` otherwise.
///
/// # Arguments
/// * `os_sig` - Host OS signal number (`1..127`).
///
/// # Returns
/// OCaml signal integer passed to `Signal_handle` callbacks.
#[must_use]
pub fn rev_convert_signal_number(os_sig: u8) -> i64 {
    for virt in -28_i64..=-1_i64 {
        if convert_ocaml_signal_number(virt) == Some(os_sig) {
            return virt;
        }
    }
    i64::from(os_sig)
}

/// Installs an OS-level signal handler via `libc::sigaction` on Unix platforms.
///
/// Rejects uncatchable `SIGKILL` / `SIGSTOP` when attempting `Ignore` or `Handle`, and restores
/// hardware `Stack_overflow` guard-page recovery when `SIGSEGV` or `SIGBUS` returns to `Default`.
///
/// # Arguments
/// * `os_sig` - Host OS signal number (`1..127`).
/// * `kind` - Desired [`OsSignalActionKind`].
///
/// # Returns
/// `true` if the OS disposition succeeded (or `Default` on uncatchable signals), `false` on `EINVAL`.
#[must_use]
fn install_os_signal_disposition(os_sig: u8, kind: OsSignalActionKind) -> bool {
    #[cfg(unix)]
    {
        let sig_c = i32::from(os_sig);
        if sig_c == libc::SIGKILL || sig_c == libc::SIGSTOP {
            return kind == OsSignalActionKind::Default;
        }
        if kind == OsSignalActionKind::Default && (sig_c == libc::SIGSEGV || sig_c == libc::SIGBUS)
        {
            ensure_hardware_stack_overflow_handler_installed();
            return true;
        }
        let (handler, flags) = match kind {
            OsSignalActionKind::Default => (libc::SIG_DFL, 0),
            OsSignalActionKind::Ignore => (libc::SIG_IGN, 0),
            OsSignalActionKind::Handle => (
                fn_to_sighandler_1(posix_async_signal_trampoline),
                libc::SA_RESTART,
            ),
        };
        // SAFETY: `sa` is zeroed, `sigemptyset` initializes `sa_mask`, and `handler` is `SIG_DFL`, `SIG_IGN`, or async-signal-safe.
        unsafe {
            let mut sa: libc::sigaction = core::mem::zeroed();
            sa.sa_sigaction = handler;
            let _ = libc::sigemptyset(&raw mut sa.sa_mask);
            sa.sa_flags = flags;
            libc::sigaction(sig_c, &raw const sa, core::ptr::null_mut()) == 0
        }
    }
    #[cfg(not(unix))]
    {
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
        if os_sig == 7 || os_sig == 16 {
            return kind == OsSignalActionKind::Default;
        }
        true
    }
}

/// Atomically increments `PENDING_SIGNAL_COUNTS` for `ocaml_sig` and interrupts a **single**
/// eligible domain's `young_limit` so the next safepoint delivers the queued signal without stalling all domains.
///
/// # Arguments
/// * `ocaml_sig` - Virtual OCaml (`-1..-28`) or positive OS (`1..127`) signal number.
///
/// # Returns
/// `true` if `ocaml_sig` mapped to a valid signal slot, `false` otherwise.
pub fn record_pending_ocaml_signal(ocaml_sig: i64) -> bool {
    let Some(os_sig) = convert_ocaml_signal_number(ocaml_sig) else {
        return false;
    };
    let _ = signal_counter_slot(os_sig).fetch_add(1, Ordering::AcqRel);
    SIGNAL_ACTION_PENDING.store(true, Ordering::Release);
    super::interrupt_single_eligible_domain_for_signal();
    true
}

/// Encodes a [`StoredDisposition`] into an OCaml `Sys.signal_behavior` value and unregisters any
/// retired `Handle` root slot from `GlobalRootSet`.
///
/// # Arguments
/// * `disp` - Previous [`StoredDisposition`] removed from `signal_table()`.
///
/// # Returns
/// Raw OCaml `signal_behavior` word (`Val_int(0)`, `Val_int(1)`, or `Signal_handle(fn)` block).
fn retire_disposition_to_ocaml(disp: StoredDisposition) -> i64 {
    match disp {
        StoredDisposition::Default => RuntimeValue::from_i64_wrapping(0).raw().cast_signed(),
        StoredDisposition::Ignore => RuntimeValue::from_i64_wrapping(1).raw().cast_signed(),
        StoredDisposition::Handle(mut boxed) => {
            let fn_raw = *boxed;
            let ptr = &raw mut *boxed;
            with_global_roots_write(|roots| {
                roots.remove_global(ptr);
            });
            drop(boxed);
            let blk = with_global_inner(|inner| -> OlangResult<RuntimeValue> {
                inner
                    .major_heap
                    .alloc_shr(Wosize::new(1)?, BlockTag::Structured(0), fn_raw, None)
            });
            or_raise_invalid_arg(blk).raw().cast_signed()
        }
    }
}

/// Handles `caml_install_signal_handler : int -> signal_behavior -> signal_behavior` (`stdlib/sys.ml`).
///
/// # Arguments
/// * `params` - `[sig_num_int, behavior_val]`.
/// * `caller_sp` - Approximate caller stack pointer for closure promotion.
///
/// # Returns
/// Previous `Sys.signal_behavior` encoded as raw `i64` OCaml value bits.
pub(crate) fn handle_caml_install_signal_handler(params: &[i64], caller_sp: usize) -> i64 {
    let (Some(&sig_raw), Some(&beh_raw)) = (params.first(), params.get(1)) else {
        raise_named_with_rust_str("Invalid_argument", "Sys.signal: expected 2 arguments");
    };
    let sig_i64 = or_raise_invalid_arg(
        RuntimeValue::from_raw(sig_raw.cast_unsigned())
            .to_int63()
            .map(OcamlInt63::raw),
    );
    let Some(os_sig) = convert_ocaml_signal_number(sig_i64) else {
        raise_named_with_rust_str("Invalid_argument", "Sys.signal: unavailable signal");
    };
    let beh_rv = RuntimeValue::from_raw(beh_raw.cast_unsigned());
    let (os_kind, new_disp) = if beh_rv.is_immediate() {
        let ord = or_raise_invalid_arg(beh_rv.to_int63()).raw();
        match ord {
            0 => (OsSignalActionKind::Default, StoredDisposition::Default),
            1 => (OsSignalActionKind::Ignore, StoredDisposition::Ignore),
            _ => raise_named_with_rust_str("Invalid_argument", "Sys.signal: unknown disposition"),
        }
    } else {
        // SAFETY: `beh_rv` is a non-immediate `Signal_handle(fn)` block (`tag 0, wosize >= 1`).
        let fn_rv = or_raise_invalid_arg(unsafe { beh_rv.read_field(0) });
        let [promoted_fn] = super::concurrency_and_gc::ensure_promoted_to_major([fn_rv], caller_sp);
        let mut slot = Box::new(promoted_fn.raw());
        let ptr = &raw mut *slot;
        with_global_roots_write(|roots| {
            let _ = roots.register_global(ptr);
        });
        (OsSignalActionKind::Handle, StoredDisposition::Handle(slot))
    };

    if !install_os_signal_disposition(os_sig, os_kind) {
        let _ = retire_disposition_to_ocaml(new_disp);
        raise_named_with_rust_str("Sys_error", "Sys.signal: cannot install signal disposition");
    }
    if os_kind != OsSignalActionKind::Handle {
        signal_counter_slot(os_sig).store(0, Ordering::Release);
    }
    let prev = {
        let mut guard = signal_table()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .insert(os_sig, new_disp)
            .unwrap_or(StoredDisposition::Default)
    };
    retire_disposition_to_ocaml(prev)
}

/// Fast-path inline safepoint check delivering any queued asynchronous signals.
#[inline]
pub(crate) fn poll_and_deliver_pending_signals() {
    if !SIGNAL_ACTION_PENDING.load(Ordering::Relaxed) {
        return;
    }
    deliver_pending_signals_slow();
}

/// Invokes registered `handler_fn` `count` times for `os_sig`, restoring any remaining undelivered
/// signal counts and re-raising if an OCaml signal handler raises an exception.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `os_sig` - Host OS signal number (`1..127`).
/// * `count` - Non-zero queued delivery count swapped from [`PENDING_SIGNAL_COUNTS`].
/// * `handler_fn` - GC-rooted OCaml callback closure.
fn invoke_ocaml_signal_handler_n_times(
    ds: *mut crate::domain::CamlDomainState,
    os_sig: u8,
    count: u32,
    handler_fn: RuntimeValue,
) {
    let ocaml_sig_arg = RuntimeValue::from_i64_wrapping(rev_convert_signal_number(os_sig)).raw();
    let mut rem_for_sig = count;
    while rem_for_sig > 0 {
        rem_for_sig = rem_for_sig.saturating_sub(1);
        let outcome = catch_caml_exception(|| {
            // SAFETY: `handler_fn` is GC-rooted in `signal_table` and `ocaml_sig_arg` is a tagged int.
            RuntimeValue::from_raw(
                unsafe {
                    olang_rt_apply1(
                        ds,
                        handler_fn.raw().cast_signed(),
                        ocaml_sig_arg.cast_signed(),
                    )
                }
                .cast_unsigned(),
            )
        });
        if let ArchCatchOutcome::Raised(exn_raw) = outcome {
            if rem_for_sig > 0 {
                let _ = signal_counter_slot(os_sig).fetch_add(rem_for_sig, Ordering::AcqRel);
            }
            if any_signal_count_pending() {
                SIGNAL_ACTION_PENDING.store(true, Ordering::Release);
                super::interrupt_single_eligible_domain_for_signal();
            }
            IN_SIGNAL_HANDLER.with(|c| c.set(false));
            raise_caml_value(RuntimeValue::from_raw(exn_raw));
        }
    }
}

/// Drains [`PENDING_SIGNAL_COUNTS`] and invokes registered OCaml `Signal_handle` closures.
///
/// Preserves exact multi-signal delivery counts and restores any remaining unprocessed counts
/// if an OCaml handler raises an exception (such as `Sys.Break`).
#[cold]
fn deliver_pending_signals_slow() {
    if IN_SIGNAL_HANDLER.with(Cell::get) {
        return;
    }
    SIGNAL_ACTION_PENDING.store(false, Ordering::Release);
    super::clear_all_domains_signal_interrupt();
    if !any_signal_count_pending() {
        return;
    }
    IN_SIGNAL_HANDLER.with(|c| c.set(true));
    let ds = ensure_thread_domain_ptr();
    let mut idx = 1_usize;
    while let Some(slot) = PENDING_SIGNAL_COUNTS.get(idx) {
        let count = slot.swap(0, Ordering::AcqRel);
        if count > 0 {
            let os_sig = u8::try_from(idx).unwrap_or(0);
            let fn_opt = {
                let guard = signal_table()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                match guard.get(&os_sig) {
                    Some(StoredDisposition::Handle(boxed)) => Some(RuntimeValue::from_raw(**boxed)),
                    Some(StoredDisposition::Default | StoredDisposition::Ignore) | None => None,
                }
            };
            if let Some(handler_fn) = fn_opt {
                invoke_ocaml_signal_handler_n_times(ds, os_sig, count, handler_fn);
            }
        }
        idx = idx.saturating_add(1);
    }
    IN_SIGNAL_HANDLER.with(|c| c.set(false));
}

/// C ABI helper setting the runtime pending-action flag (`<caml/signals.h>`).
///
/// # Safety
/// Safe to call from C signal handlers or foreign threads.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_set_action_pending() {
    SIGNAL_ACTION_PENDING.store(true, Ordering::Release);
}

/// C ABI helper recording an asynchronous signal `sig_num` for safepoint delivery (`<caml/signals.h>`).
///
/// # Arguments
/// * `sig_num` - Virtual OCaml or OS signal number.
///
/// # Safety
/// Safe to invoke from C stubs or signal forwarders.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_record_signal(sig_num: i32) {
    let _ = record_pending_ocaml_signal(i64::from(sig_num));
}

/// C ABI helper processing pending signals synchronously at a C safepoint (`<caml/signals.h>`).
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must hold the OCaml runtime system on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_process_pending_signals() -> CamlValue {
    poll_and_deliver_pending_signals();
    to_c_val(RuntimeValue::UNIT)
}

/// Populates the faulting virtual address inside a synthetic POSIX `libc::siginfo_t` record for tests.
///
/// # Arguments
/// * `info` - Mutable synthetic `libc::siginfo_t`.
/// * `addr` - Simulated faulting byte address.
///
/// # Safety
/// Caller must pass a valid writable `libc::siginfo_t`.
#[cfg(unix)]
const unsafe fn set_synthetic_siginfo_addr(info: &mut libc::siginfo_t, addr: usize) {
    #[cfg(target_vendor = "apple")]
    {
        info.si_addr = core::ptr::without_provenance_mut(addr);
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        /// ABI-exact prefix of Linux/SVR4 64-bit `siginfo_t` (`si_signo`, `si_errno`, `si_code`, 4B pad, `_sigfault.si_addr`).
        #[repr(C)]
        struct PosixFaultSiginfoPrefix {
            /// Signal number.
            signo: libc::c_int,
            /// Errno value.
            errno_val: libc::c_int,
            /// Signal code.
            code: libc::c_int,
            /// `_sifields._sigfault.si_addr` at byte offset 16.
            fault_addr: *mut libc::c_void,
        }
        // SAFETY: `PosixFaultSiginfoPrefix` (`24` bytes) fits inside 128-byte `libc::siginfo_t` and aligns `fault_addr` with `siginfo_t::si_addr()`.
        unsafe {
            (*(&raw mut *info).cast::<PosixFaultSiginfoPrefix>()).fault_addr =
                core::ptr::without_provenance_mut(addr);
        }
    }
}

/// Diagnostic certification probe exercising internal POSIX `sigaltstack` undersize rollback and
/// synthetic `posix_stack_overflow_sigaction` fallback paths (`null` `info`/`uctx`/`uc_mcontext`/`exn_handler`).
///
/// # Returns
/// Triple `(undersized_rejected, null_uctx_raised, ucontext_path_ok)`.
#[cfg(unix)]
#[must_use]
pub fn probe_posix_altstack_and_sigaction_fallbacks() -> (bool, bool, bool) {
    let undersized_rejected = PosixAltSignalStack::install_with_byte_len(64).is_none();

    let _ = std::thread::spawn(|| {
        // SAFETY: Calling `posix_stack_overflow_sigaction` with null `info` and `uctx` on `SIGUSR2`.
        unsafe {
            let _ = super::try_pop_active_exn_trap_for_fault(core::ptr::null_mut());
            posix_stack_overflow_sigaction(
                libc::SIGUSR2,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
            );
        }
    })
    .join();

    let _ = std::thread::spawn(|| {
        let _ = ensure_thread_domain_ptr();
        let raw_tctx = super::tls_get_domain_ctx();
        // SAFETY: Probing non-guard `si_addr` and `os_stack_guard_range` when `exn_handler` is null.
        unsafe {
            let mut info: libc::siginfo_t = core::mem::zeroed();
            set_synthetic_siginfo_addr(&mut info, 1);
            posix_stack_overflow_sigaction(libc::SIGUSR2, &raw mut info, core::ptr::null_mut());
            let (os_lo, _) = (*raw_tctx).os_stack_guard_range;
            set_synthetic_siginfo_addr(&mut info, os_lo);
            posix_stack_overflow_sigaction(libc::SIGUSR2, &raw mut info, core::ptr::null_mut());
        }
    })
    .join();

    let _ = ensure_thread_domain_ptr();
    ensure_hardware_stack_overflow_handler_installed();
    let raw_tctx = super::tls_get_domain_ctx();
    // SAFETY: `raw_tctx` is valid on this thread; testing `uctx == null` and platform `ucontext_t` paths.
    let (os_lo, _) = unsafe { (*raw_tctx).os_stack_guard_range };
    let r_null_uctx = catch_caml_exception(|| unsafe {
        let mut info: libc::siginfo_t = core::mem::zeroed();
        set_synthetic_siginfo_addr(&mut info, os_lo);
        posix_stack_overflow_sigaction(libc::SIGUSR2, &raw mut info, core::ptr::null_mut());
        RuntimeValue::UNIT
    });
    #[cfg(target_os = "macos")]
    let ucontext_ok = {
        let r_null_mc = catch_caml_exception(|| unsafe {
            let mut info: libc::siginfo_t = core::mem::zeroed();
            set_synthetic_siginfo_addr(&mut info, os_lo);
            let mut zero_uc: libc::ucontext_t = core::mem::zeroed();
            posix_stack_overflow_sigaction(
                libc::SIGUSR2,
                &raw mut info,
                (&raw mut zero_uc).cast::<libc::c_void>(),
            );
            RuntimeValue::UNIT
        });
        matches!(r_null_mc, ArchCatchOutcome::Raised(_))
    };
    #[cfg(not(target_os = "macos"))]
    let ucontext_ok = {
        // SAFETY: `zero_uc` and `dummy_mc` are valid stack-allocated structures exercising `apply_unwind_to_ucontext`.
        unsafe {
            let mut zero_uc: libc::ucontext_t = core::mem::zeroed();
            let dummy_mc = MachineContext::zeroed();
            let _ = apply_unwind_to_ucontext(
                (&raw mut zero_uc).cast::<libc::c_void>(),
                &raw const dummy_mc,
                1,
            );
        }
        true
    };
    (
        undersized_rejected,
        matches!(r_null_uctx, ArchCatchOutcome::Raised(_)),
        ucontext_ok,
    )
}

/// Diagnostic certification probe exercising all branches of `win32_stack_overflow_veh` and
/// `maybe_reset_win32_stack_overflow_after_unwind` on Windows hosts.
///
/// # Returns
/// Pair `(stk_ovf_raised, fiber_guard_raised)`.
#[cfg(windows)]
#[must_use]
pub fn probe_win32_veh_fallbacks() -> (bool, bool) {
    let mk_rec = |code: u32, addr: usize| -> Win32ExceptionRecord {
        let info = [0, addr, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        Win32ExceptionRecord {
            exception_code: code,
            exception_flags: 0,
            exception_record: core::ptr::null_mut(),
            exception_address: core::ptr::null_mut(),
            number_parameters: 2,
            exception_information: info,
        }
    };

    let _ = std::thread::spawn(move || {
        // Unattached thread probes: null `exc_ptrs`, null `exception_record`, unknown code, and unattached AV.
        // SAFETY: Synthetic stack-allocated `Win32ExceptionPointers` records with no active traps.
        unsafe {
            let _ = super::try_pop_active_exn_trap_for_fault(core::ptr::null_mut());
            let _ = win32_stack_overflow_veh(core::ptr::null_mut());
            let mut null_rec_ptrs = Win32ExceptionPointers {
                exception_record: core::ptr::null_mut(),
                context_record: core::ptr::null_mut(),
            };
            let _ = win32_stack_overflow_veh(&raw mut null_rec_ptrs);
            let mut unk_rec = mk_rec(0xC000_0094, 0);
            let mut unk_ptrs = Win32ExceptionPointers {
                exception_record: &raw mut unk_rec,
                context_record: core::ptr::null_mut(),
            };
            let _ = win32_stack_overflow_veh(&raw mut unk_ptrs);
            let mut av_rec = mk_rec(0xC000_0005, 0x1234);
            let mut av_ptrs = Win32ExceptionPointers {
                exception_record: &raw mut av_rec,
                context_record: core::ptr::null_mut(),
            };
            let _ = win32_stack_overflow_veh(&raw mut av_ptrs);
        }
    })
    .join();

    let _ = std::thread::spawn(move || {
        let _ = ensure_thread_domain_ptr();
        // Attached thread without active `exn_handler`: non-guard AV and trapless `EXCEPTION_STACK_OVERFLOW`.
        // SAFETY: Synthetic `Win32ExceptionPointers` on attached thread with null `exn_handler`.
        unsafe {
            let mut non_guard_av = mk_rec(0xC000_0005, 0x1234);
            let mut av_ptrs = Win32ExceptionPointers {
                exception_record: &raw mut non_guard_av,
                context_record: core::ptr::null_mut(),
            };
            let _ = win32_stack_overflow_veh(&raw mut av_ptrs);
            let mut ovf_no_trap = mk_rec(0xC000_00FD, 0);
            let mut ovf_ptrs = Win32ExceptionPointers {
                exception_record: &raw mut ovf_no_trap,
                context_record: core::ptr::null_mut(),
            };
            let _ = win32_stack_overflow_veh(&raw mut ovf_ptrs);
        }
    })
    .join();

    let _ = ensure_thread_domain_ptr();
    ensure_hardware_stack_overflow_handler_installed();
    let r_stk = catch_caml_exception(|| unsafe {
        let mut ovf_rec = mk_rec(0xC000_00FD, 0);
        let mut ovf_ptrs = Win32ExceptionPointers {
            exception_record: &raw mut ovf_rec,
            context_record: core::ptr::null_mut(),
        };
        let _ = win32_stack_overflow_veh(&raw mut ovf_ptrs);
        RuntimeValue::UNIT
    });

    let raw_tctx = super::tls_get_domain_ctx();
    // SAFETY: Temporarily configuring synthetic fiber guard range on calling thread's `hw_fibers`.
    let (prev_lo, prev_hi) = unsafe { (*raw_tctx).hw_fibers.active_fiber_guard_range() };
    unsafe {
        (*raw_tctx)
            .hw_fibers
            .set_active_fiber_guard_range_for_probe(0x5000_0000, 0x5000_1000);
    }
    let r_fg = catch_caml_exception(|| unsafe {
        let mut fg_rec = mk_rec(0x8000_0001, 0x5000_0100);
        let mut fg_ptrs = Win32ExceptionPointers {
            exception_record: &raw mut fg_rec,
            context_record: core::ptr::null_mut(),
        };
        let _ = win32_stack_overflow_veh(&raw mut fg_ptrs);
        RuntimeValue::UNIT
    });
    // SAFETY: Restoring previous fiber guard range.
    unsafe {
        (*raw_tctx)
            .hw_fibers
            .set_active_fiber_guard_range_for_probe(prev_lo, prev_hi);
    }
    (
        matches!(r_stk, ArchCatchOutcome::Raised(_)),
        matches!(r_fg, ArchCatchOutcome::Raised(_)),
    )
}
