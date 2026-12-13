// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Asynchronous POSIX signal registration and safepoint delivery (`<caml/signals.h>`).

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use olang_error::OlangResult;
use olang_types::ocaml_abi::{BlockTag, OcamlInt63, Wosize};

use crate::arch::ArchCatchOutcome;
use crate::value::RuntimeValue;

use super::runtime_ops::olang_rt_apply1;
use super::{
    CamlValue, catch_caml_exception, ensure_thread_domain_ptr, or_raise_invalid_arg,
    raise_caml_value, raise_named_with_rust_str, to_c_val, with_global_inner,
    with_global_roots_write,
};

/// Fast relaxed flag indicating at least one signal bit is set in [`PENDING_SIGNALS_MASK`].
static SIGNAL_ACTION_PENDING: AtomicBool = AtomicBool::new(false);

/// Lock-free bitmask of pending OS signal numbers (`1 <= os_sig < 64` stored at `1_u64 << os_sig`).
static PENDING_SIGNALS_MASK: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Re-entrancy guard preventing nested signal delivery while executing an OCaml signal handler.
    static IN_SIGNAL_HANDLER: Cell<bool> = const { Cell::new(false) };
}

/// Desired OS signal action kind passed to the platform signal seam.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OsSignalActionKind {
    /// Restore `SIG_DFL`.
    Default,
    /// Install `SIG_IGN`.
    Ignore,
    /// Install [`posix_async_signal_trampoline`].
    Handle,
}

/// Stored OCaml signal handler disposition for a single OS signal slot (`1..64`).
enum StoredDisposition {
    /// `Sys.Signal_default` (`Val_int(0)`).
    Default,
    /// `Sys.Signal_ignore` (`Val_int(1)`).
    Ignore,
    /// `Sys.Signal_handle closure` with a GC-rooted `Box<u64>` registered in `GlobalRootSet`.
    Handle(Box<u64>),
}

/// Returns the synchronized table of installed OCaml signal dispositions keyed by OS signal (`1..63`).
///
/// # Returns
/// Reference to the global signal disposition mutex map.
fn signal_table() -> &'static Mutex<BTreeMap<u8, StoredDisposition>> {
    static TABLE: OnceLock<Mutex<BTreeMap<u8, StoredDisposition>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Async-signal-safe helper setting `1 << os_sig` in `PENDING_SIGNALS_MASK` for valid OS signals `1..64`.
///
/// # Arguments
/// * `os_sig` - Delivered OS signal number.
pub fn record_os_signal_from_trampoline(os_sig: i32) {
    if let Ok(sig_u8) = u8::try_from(os_sig)
        && (1..64).contains(&sig_u8)
    {
        let _ = PENDING_SIGNALS_MASK.fetch_or(1_u64 << u32::from(sig_u8), Ordering::SeqCst);
        SIGNAL_ACTION_PENDING.store(true, Ordering::Release);
    }
}

/// Async-signal-safe C signal handler setting `1 << os_sig` in [`PENDING_SIGNALS_MASK`].
///
/// Performs exclusively lock-free atomic stores (zero allocations, zero locks).
///
/// # Arguments
/// * `os_sig` - Delivered POSIX signal number (`1..63`).
#[cfg(unix)]
extern "C" fn posix_async_signal_trampoline(os_sig: i32) {
    record_os_signal_from_trampoline(os_sig);
}

/// Maps OCaml virtual negative signal numbers (`-1 .. -28` from `stdlib/sys.ml`) or positive OS
/// signal numbers (`1 .. 63`) to a host OS signal number in `1..=63`.
///
/// # Arguments
/// * `ocaml_sig` - Virtual (`< 0`) or raw OS (`> 0`) signal identifier.
///
/// # Returns
/// `Some(os_sig)` in `1..=63`, or `None` if invalid/unsupported.
#[must_use]
pub fn convert_ocaml_signal_number(ocaml_sig: i64) -> Option<u8> {
    if (1..64).contains(&ocaml_sig) {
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
        i32::try_from(-ocaml_sig).ok()
    } else {
        None
    };
    mapped
        .and_then(|s| u8::try_from(s).ok())
        .filter(|&s| (1..64).contains(&s))
}

/// Reverse-maps a host OS signal number (`1..63`) back to its OCaml `Sys.sig*` negative constant
/// when a standard virtual constant exists, or returns `i64::from(os_sig)` otherwise.
///
/// # Arguments
/// * `os_sig` - Host OS signal number (`1..63`).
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

/// Installs an OS-level signal handler via `libc::signal` on Unix platforms.
///
/// Rejects uncatchable `SIGKILL` / `SIGSTOP` when attempting `Ignore` or `Handle`.
///
/// # Arguments
/// * `os_sig` - Host OS signal number (`1..63`).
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
        let handler: libc::sighandler_t = match kind {
            OsSignalActionKind::Default => libc::SIG_DFL,
            OsSignalActionKind::Ignore => libc::SIG_IGN,
            OsSignalActionKind::Handle => {
                let tramp: extern "C" fn(i32) = posix_async_signal_trampoline;
                // SAFETY: `extern "C" fn(i32)` has identical pointer representation to `sighandler_t`.
                unsafe {
                    core::ptr::from_ref(&tramp)
                        .cast::<libc::sighandler_t>()
                        .read()
                }
            }
        };
        // SAFETY: `sig_c` is in `1..64` and `handler` is `SIG_DFL`, `SIG_IGN`, or an async-signal-safe `extern "C" fn`.
        let prev = unsafe { libc::signal(sig_c, handler) };
        prev != libc::SIG_ERR
    }
    #[cfg(not(unix))]
    {
        let _ = (os_sig, kind);
        true
    }
}

/// Atomically marks `ocaml_sig` pending in `PENDING_SIGNALS_MASK` and interrupts the calling domain's
/// `young_limit` so the next allocation safepoint delivers the queued signal immediately.
///
/// # Arguments
/// * `ocaml_sig` - Virtual OCaml (`-1..-28`) or positive OS (`1..63`) signal number.
///
/// # Returns
/// `true` if `ocaml_sig` mapped to a valid signal bit, `false` otherwise.
pub fn record_pending_ocaml_signal(ocaml_sig: i64) -> bool {
    let Some(os_sig) = convert_ocaml_signal_number(ocaml_sig) else {
        return false;
    };
    let _ = PENDING_SIGNALS_MASK.fetch_or(1_u64 << u32::from(os_sig), Ordering::SeqCst);
    SIGNAL_ACTION_PENDING.store(true, Ordering::Release);
    super::interrupt_all_active_domains_for_signal();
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
        let _ = PENDING_SIGNALS_MASK.fetch_and(!(1_u64 << u32::from(os_sig)), Ordering::SeqCst);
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

/// Drains [`PENDING_SIGNALS_MASK`] and invokes registered OCaml `Signal_handle` closures.
///
/// If a handler raises an exception (such as `Sys.Break`), any remaining unprocessed signal bits
/// are restored to [`PENDING_SIGNALS_MASK`] and `IN_SIGNAL_HANDLER` is cleared before re-raising.
#[cold]
fn deliver_pending_signals_slow() {
    if IN_SIGNAL_HANDLER.with(Cell::get) {
        return;
    }
    let mut rem = PENDING_SIGNALS_MASK.swap(0, Ordering::AcqRel);
    SIGNAL_ACTION_PENDING.store(false, Ordering::Release);
    super::clear_all_domains_signal_interrupt();
    if rem == 0 {
        return;
    }
    IN_SIGNAL_HANDLER.with(|c| c.set(true));
    let ds = ensure_thread_domain_ptr();
    while rem != 0 {
        let bit = rem.trailing_zeros();
        let bit_mask = 1_u64.checked_shl(bit).unwrap_or(0);
        rem &= !bit_mask;
        let os_sig = u8::try_from(bit).unwrap_or(0);
        let fn_opt = {
            let guard = signal_table()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match guard.get(&os_sig) {
                Some(StoredDisposition::Handle(boxed)) => Some(RuntimeValue::from_raw(**boxed)),
                Some(StoredDisposition::Default | StoredDisposition::Ignore) | None => None,
            }
        };
        let Some(handler_fn) = fn_opt else {
            continue;
        };
        let ocaml_sig_arg =
            RuntimeValue::from_i64_wrapping(rev_convert_signal_number(os_sig)).raw();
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
            if rem != 0 {
                let _ = PENDING_SIGNALS_MASK.fetch_or(rem, Ordering::SeqCst);
                SIGNAL_ACTION_PENDING.store(true, Ordering::Release);
            }
            IN_SIGNAL_HANDLER.with(|c| c.set(false));
            raise_caml_value(RuntimeValue::from_raw(exn_raw));
        }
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
