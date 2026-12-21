// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Phase 2B certification suite for dynamic `2 KiB` fibers, hardware `Stack_overflow`, and mmap `Runtime_events`.
//!
//! Covers `2 KiB` dynamically grown/chained fibers, `%reperform` cross-domain migration and Major-GC
//! sweep, hardware `PROT_NONE` guard-page `Stack_overflow` recovery (`sigaltstack` + `SA_SIGINFO`),
//! `[AtomicU32; 128]` `sigaction` multi-count signals, and `<dir>/<pid>.events` `SharedMmapPort` telemetry.
//!
//! SPEC: Phase 2B (`TODO_PLAN.md` §6.1–6.3)

use std::ffi::c_void;
use std::path::Path;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};

use olang_error::{OlangError, OlangResult};
use olang_ports::mmap::InMemorySharedMmapDouble;
use olang_rt::arch::{ArchCatchOutcome, HostFiberArchPort};
use olang_rt::domain::{CamlDomainState, DomainId};
use olang_rt::ffi::fiber_engine::{
    FiberGuardMode, FiberSegmentSizing, FiberStackPool, current_domain_fiber_pool_stats,
    is_fault_in_current_domain_fiber_guard, olang_rt_grow_fiber_stack_call,
    probe_internal_fiber_chain_rollbacks,
};
use olang_rt::ffi::runtime_ops::{
    caml_runtime_events_create_cursor, caml_runtime_events_free_cursor, caml_runtime_events_path,
    caml_runtime_events_pause, caml_runtime_events_resume, caml_runtime_events_snapshot_rings,
    caml_runtime_events_start, caml_runtime_events_user_write, olang_rt_alloc_shr, olang_rt_apply4,
    olang_rt_c_call_gc, olang_rt_discontinue, olang_rt_perform,
};
#[cfg(unix)]
use olang_rt::ffi::signals::probe_posix_altstack_and_sigaction_fallbacks;
use olang_rt::ffi::signals::{
    caml_process_pending_signals, caml_record_signal, classify_stack_guard_fault,
    current_domain_alt_signal_stack_bytes, ensure_hardware_stack_overflow_handler_installed,
    pending_signal_count_for_os_sig, record_os_signal_from_trampoline,
};
use olang_rt::ffi::{
    caml_acquire_runtime_system, caml_alloc_float_array, caml_alloc_initialized_string,
    caml_alloc_shr, caml_alloc_small, caml_c_thread_register, caml_c_thread_unregister,
    caml_domain_state_ptr, caml_register_global_root, caml_release_runtime_system,
    caml_remove_global_root, catch_caml_exception, from_c_val, program_entry::olang_rt_stdlib_prim,
    to_c_val,
};
use olang_rt::fiber::{DYNAMIC_2KIB_FIBER_BYTES, SuspendedFiber};
use olang_rt::ports::{FiberArchPort, HostMemoryPort};
use olang_rt::runtime_events::{
    DecodedRuntimeEvent, EVENTS_MMAP_FILE_MAGIC, EVENTS_MMAP_HEADER_BYTES, EventsMmapBackend,
    EventsStartupPolicy, EventsTeardownPolicy, LifecycleKind, RuntimeCounter,
    RuntimeEventsEnvConfig, RuntimeEventsHub, RuntimePhase, decode_mmap_events_views,
    events_path_for_dir_and_pid, is_runtime_events_active_fast, monotonic_now_ns,
    set_global_runtime_events_status_flag,
};
use olang_rt::value::RuntimeValue;
use olang_types::ocaml_abi::BlockTag;

/// Diverging abort callback used to test [`HostFiberArchPort::switch_stacks_or_abort`] self-switch rejection.
///
/// # Arguments
/// * `_err` - Diagnostic [`OlangError`].
fn abort_host_switch_via_raise(_err: &OlangError) -> ! {
    let _ = call_prim("%raise", &[tag_int(404)]);
    std::process::abort()
}

/// 6-word closure body (`2` captures + `4` args) testing `call_closure_fast_1_to_7` arm `total == 6`.
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
/// * `c0` - Capture 0.
/// * `c1` - Capture 1.
/// * `a0` - Arg 0.
/// * `a1` - Arg 1.
/// * `a2` - Arg 2.
/// * `a3` - Arg 3.
///
/// # Returns
/// Sum of untagged values re-tagged as an OCaml int.
const extern "C" fn fast_fn_6(
    _ds: *mut CamlDomainState,
    c0: i64,
    c1: i64,
    a0: i64,
    a1: i64,
    a2: i64,
    a3: i64,
) -> i64 {
    let sum = (c0 >> 1)
        .saturating_add(c1 >> 1)
        .saturating_add(a0 >> 1)
        .saturating_add(a1 >> 1)
        .saturating_add(a2 >> 1)
        .saturating_add(a3 >> 1);
    tag_int(sum)
}

/// 7-word closure body (`3` captures + `4` args) testing `call_closure_fast_1_to_7` arm `total == 7`.
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
/// * `c0` - Capture 0.
/// * `c1` - Capture 1.
/// * `c2` - Capture 2.
/// * `a0` - Arg 0.
/// * `a1` - Arg 1.
/// * `a2` - Arg 2.
/// * `a3` - Arg 3.
///
/// # Returns
/// Sum of untagged values re-tagged as an OCaml int.
const extern "C" fn fast_fn_7(
    _ds: *mut CamlDomainState,
    c0: i64,
    c1: i64,
    c2: i64,
    a0: i64,
    a1: i64,
    a2: i64,
    a3: i64,
) -> i64 {
    let sum = (c0 >> 1)
        .saturating_add(c1 >> 1)
        .saturating_add(c2 >> 1)
        .saturating_add(a0 >> 1)
        .saturating_add(a1 >> 1)
        .saturating_add(a2 >> 1)
        .saturating_add(a3 >> 1);
    tag_int(sum)
}

/// Global counter tracking multi-delivery `[AtomicU32; 128]` signal callbacks.
static BURST_SIG_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Countdown triggering an OCaml exception on a chosen signal delivery iteration.
static RAISE_ON_CALL_INDEX: AtomicUsize = AtomicUsize::new(0);

/// Checks `cond`, returning [`OlangError::RuntimeFault`] with `msg` when `false`.
///
/// # Arguments
/// * `cond` - Boolean invariant to verify.
/// * `msg` - Diagnostic message on failure.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] when `!cond`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "phase2b-test",
            reason: String::from(msg),
        })
    }
}

/// Encodes a 63-bit signed integer as a tagged OCaml immediate `i64`.
///
/// # Arguments
/// * `n` - Signed integer value.
///
/// # Returns
/// Tagged immediate `(n << 1) | 1`.
const fn tag_int(n: i64) -> i64 {
    RuntimeValue::from_i64_wrapping(n).raw().cast_signed()
}

/// Invokes an `olang_rt_stdlib_prim` primitive by name.
///
/// # Arguments
/// * `name` - Primitive symbol name.
/// * `args` - Raw signed `i64` argument slice.
///
/// # Returns
/// Returned raw `i64` OCaml value word.
fn call_prim(name: &str, args: &[i64]) -> i64 {
    olang_rt::ffi::program_entry::olang_rt_enable_all_subsystems();
    let prim_str = mk_str(name);
    let n = i64::try_from(args.len()).unwrap_or(0);
    // SAFETY: `prim_str` is a live `String_tag` block and `args` exposes `n` readable `i64` words.
    unsafe { olang_rt_stdlib_prim(prim_str, n, args.as_ptr()) }
}

/// Allocates a major-heap `String_tag` block initialized from `s`.
///
/// # Arguments
/// * `s` - UTF-8 string slice.
///
/// # Returns
/// Raw OCaml `value` word.
fn mk_str(s: &str) -> i64 {
    let n = u64::try_from(s.len()).unwrap_or(0);
    // SAFETY: `s.as_ptr()` exposes `n` valid readable bytes.
    unsafe { caml_alloc_initialized_string(n, s.as_ptr().cast::<core::ffi::c_char>()) }
}

/// Builds a 0-capture `Closure_tag` block with `code_addr` and `arity`.
///
/// # Arguments
/// * `code_addr` - `extern "C"` function pointer address.
/// * `arity` - Closure arity (`1` or `2`).
///
/// # Returns
/// Raw OCaml closure `value`.
fn mk_closure(code_addr: usize, arity: u64) -> i64 {
    // SAFETY: Allocating a 2-word `Closure_tag` block in `MajorHeap` and writing `(code_ptr, arity_info)`.
    unsafe {
        let cl = caml_alloc_shr(2, u32::from(BlockTag::Closure.to_byte()));
        let p = ptr::with_exposed_provenance_mut::<u64>(
            usize::try_from(cl.cast_unsigned()).unwrap_or(0),
        );
        if !p.is_null() {
            p.write(u64::try_from(code_addr).unwrap_or(0));
            p.add(1).write((arity << 1) | 1);
        }
        cl
    }
}

/// Converts a unary `extern "C" fn(*mut CamlDomainState, i64) -> i64` to its code address without `as`.
///
/// # Arguments
/// * `f` - Unary C-ABI callback pointer.
///
/// # Returns
/// Raw code address as `usize`.
fn fn_addr_1(f: extern "C" fn(*mut CamlDomainState, i64) -> i64) -> usize {
    // SAFETY: Thin `extern "C" fn` pointers match `usize` size and alignment on 64-bit hosts.
    unsafe { ptr::from_ref(&f).cast::<usize>().read() }
}

/// Converts a binary `extern "C" fn(*mut CamlDomainState, i64, i64) -> i64` to its code address without `as`.
///
/// # Arguments
/// * `f` - Binary C-ABI callback pointer.
///
/// # Returns
/// Raw code address as `usize`.
fn fn_addr_2(f: extern "C" fn(*mut CamlDomainState, i64, i64) -> i64) -> usize {
    // SAFETY: Thin `extern "C" fn` pointers match `usize` size and alignment on 64-bit hosts.
    unsafe { ptr::from_ref(&f).cast::<usize>().read() }
}

/// Identity value/exception handler returning its argument unchanged.
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
/// * `v` - Returned OCaml value word.
///
/// # Returns
/// `v` unchanged.
const extern "C" fn hv_id(_ds: *mut CamlDomainState, v: i64) -> i64 {
    v
}

/// Exception handler returning tagged `777` when `Stack_overflow` or discontinue unwinds a fiber.
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
/// * `_exn` - Raised exception packet word.
///
/// # Returns
/// Tagged integer `777`.
const extern "C" fn hx_777(_ds: *mut CamlDomainState, _exn: i64) -> i64 {
    tag_int(777)
}

/// Binary `effc` returning the suspended `Cont_tag` continuation `k` directly.
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
/// * `_eff` - Performed effect word.
/// * `k` - Suspended `Cont_tag` continuation block.
///
/// # Returns
/// Continuation `k`.
const extern "C" fn hf_return_k(_ds: *mut CamlDomainState, _eff: i64, k: i64) -> i64 {
    k
}

/// Binary `effc` forwarding `eff` and `k` to the enclosing parent handler via `%reperform`.
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
/// * `eff` - Performed effect word.
/// * `k` - Inner `Cont_tag` continuation block.
///
/// # Returns
/// Outer handler return value word.
extern "C" fn hf_reperform(_ds: *mut CamlDomainState, eff: i64, k: i64) -> i64 {
    call_prim("%reperform", &[eff, k])
}

/// Inner fiber body performing effect `101` and adding `5` to the resumed integer on the resuming domain.
///
/// # Arguments
/// * `ds` - Originating `*mut CamlDomainState`.
/// * `_arg` - Initial argument word.
///
/// # Returns
/// Tagged integer `resumed + 5`.
extern "C" fn inner_effect_body(ds: *mut CamlDomainState, _arg: i64) -> i64 {
    // SAFETY: Performing effect `101` on active `2 KiB` effect fiber; post-wakeup allocates young tuple to prove TLS `%domain` reload!
    unsafe {
        let resumed = olang_rt_perform(ds.cast::<c_void>(), tag_int(101));
        let _young_probe = caml_alloc_small(2, 0);
        let n = resumed >> 1;
        tag_int(n.saturating_add(5))
    }
}

/// Deliberately overflows the active `2 KiB` fiber stack via unbounded non-tail recursion so the CPU
/// faults directly on the `PooledFiberStack` `PROT_NONE` guard page (`SIGBUS`/`SIGSEGV` -> `Stack_overflow`).
///
/// # Arguments
/// * `ds` - Active `*mut CamlDomainState`.
/// * `depth` - Current recursion depth counter.
///
/// # Returns
/// Tagged integer (diverges via guard-page fault in practice).
#[inline(never)]
extern "C" fn deliberate_hw_guard_page_overflow(ds: *mut CamlDomainState, depth: i64) -> i64 {
    let mut frame_buf = [depth.cast_unsigned(); 16];
    let anchor = core::hint::black_box(frame_buf.as_mut_ptr());
    if depth < 0 && (anchor.is_null() || ds.is_null()) {
        return tag_int(0);
    }
    let next = deliberate_hw_guard_page_overflow(ds, depth.saturating_add(1));
    core::hint::black_box(next)
}

/// Signal callback counting deliveries and optionally raising an OCaml exception on a target call index.
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
/// * `_sig_arg` - Tagged OCaml signal number.
///
/// # Returns
/// Tagged unit (`1`).
extern "C" fn burst_signal_cb(_ds: *mut CamlDomainState, _sig_arg: i64) -> i64 {
    let prev = BURST_SIG_COUNT.fetch_add(1, Ordering::SeqCst);
    let target = RAISE_ON_CALL_INDEX.load(Ordering::Acquire);
    if target != 0 && prev.saturating_add(1) == target {
        let _ = call_prim("%raise", &[tag_int(91)]);
    }
    tag_int(0)
}

/// Exercises `2 KiB` initial fibers, `Gc.set { stack_limit }` chained growth overflow, `%reperform`
/// Major-GC sweep of dropped chains, cross-domain `%reperform` migration, and `SuspendedFiber` typestates.
///
/// # Errors
/// Returns [`OlangError`] if any fiber or typestate assertion fails.
fn test_phase2b_fibers_chaining_migration_and_gc_sweep() -> OlangResult<()> {
    check(DYNAMIC_2KIB_FIBER_BYTES == 2048, "2 KiB fiber constant")?;

    // Exercise `SuspendedFiber` phantom typestate inspections & error branches:
    let sf = SuspendedFiber::new(55, DomainId(1), 2);
    check(
        sf.fiber_id() == 55 && sf.origin_domain() == DomainId(1) && sf.chained_depth() == 2,
        "SuspendedFiber<Unclaimed> getters",
    )?;
    let claimed = sf.claim_for_domain(DomainId(2));
    check(claimed.target_domain() == DomainId(2), "target_domain")?;
    // SAFETY: Passing `NULL` and mismatched `CamlDomainState` pointers to verify typestate rejection branches.
    unsafe {
        check(
            claimed.refresh_domain_ptr(ptr::null_mut()).is_err()
                && claimed
                    .try_refresh_domain_ptr_fast(ptr::null_mut())
                    .is_none(),
            "null domain ptr rejected",
        )?;
        let dom0_ds = caml_domain_state_ptr();
        check(
            claimed.refresh_domain_ptr(dom0_ds).is_err()
                && claimed.try_refresh_domain_ptr_fast(dom0_ds).is_none(),
            "mismatched domain_id rejected",
        )?;
        let ok_claim = SuspendedFiber::new(56, DomainId(9), 1).claim_for_domain(DomainId(0));
        let fast_resumed = ok_claim.try_refresh_domain_ptr_fast(dom0_ds);
        let resumed = ok_claim.refresh_domain_ptr(dom0_ds)?;
        check(
            fast_resumed == Some(resumed)
                && resumed.fiber_id() == 56
                && resumed.migrated_across_domains()
                && resumed.active_domain() == DomainId(0)
                && resumed.chained_depth() == 1
                && resumed.domain_state_ptr() == dom0_ds,
            "ResumedFiber<DomainPtrRefreshed> getters",
        )?;
    }

    let hv = mk_closure(fn_addr_1(hv_id), 1);
    let hx = mk_closure(fn_addr_1(hx_777), 1);
    let eff_capture = mk_closure(fn_addr_2(hf_return_k), 2);
    let eff_forward = mk_closure(fn_addr_2(hf_reperform), 2);
    let body_cl = mk_closure(fn_addr_1(inner_effect_body), 1);

    // 1. Build a 2-level `%reperform` chain (outer handler -> middle `hf_reperform` -> inner `inner_effect_body`),
    // drop ONE unresumed chain and verify `Gc.full_major` sweeps the entire `FiberParentChain` cleanly:
    {
        let s_inner_drop = call_prim("caml_alloc_stack", &[hv, hx, eff_forward]);
        let f_inner_drop = call_prim("caml_continuation_use", &[s_inner_drop]);
        let mid_body_drop = build_nested_resume_thunk(f_inner_drop, body_cl);
        let s_outer_drop = call_prim("caml_alloc_stack", &[hv, hx, eff_capture]);
        let f_outer_drop = call_prim("caml_continuation_use", &[s_outer_drop]);
        let _unrooted_chained_cont = call_prim(
            "%resume",
            &[f_outer_drop, mid_body_drop, tag_int(0), tag_int(0)],
        );
    }
    let _ = call_prim("caml_gc_full_major", &[]);

    // 2. Build a second 2-level `%reperform` chain on Domain 0 and migrate + resume it on Domain B!
    let s_inner = call_prim("caml_alloc_stack", &[hv, hx, eff_forward]);
    let f_inner = call_prim("caml_continuation_use", &[s_inner]);
    let mid_body = build_nested_resume_thunk(f_inner, body_cl);
    let s_outer = call_prim("caml_alloc_stack", &[hv, hx, eff_capture]);
    let f_outer = call_prim("caml_continuation_use", &[s_outer]);
    let mut k_chained = call_prim("%resume", &[f_outer, mid_body, tag_int(0), tag_int(0)]);
    // SAFETY: Root `k_chained` across cross-domain worker thread spawn.
    unsafe { caml_register_global_root(&raw mut k_chained) };
    let k_send = k_chained;
    let worker = std::thread::spawn(move || -> i64 {
        // SAFETY: Registering secondary domain B, resuming `%reperform` chain on Domain B, and detaching.
        unsafe {
            let _ = caml_c_thread_register();
            caml_acquire_runtime_system();
            let raw_outer = call_prim("caml_continuation_use", &[k_send]);
            let out = call_prim("%resume", &[raw_outer, hv, tag_int(37), tag_int(0)]);
            caml_release_runtime_system();
            let _ = caml_c_thread_unregister();
            out
        }
    });
    // SAFETY: Releasing runtime while joining Domain B.
    unsafe { caml_release_runtime_system() };
    let migrated_res = worker.join().unwrap_or(0);
    unsafe {
        caml_acquire_runtime_system();
        caml_remove_global_root(&raw mut k_chained);
    }
    check(
        migrated_res == tag_int(42),
        "cross-domain %reperform continuation chain resumed on Domain B (37 + 5 = 42)",
    )?;

    // 3. Lower `Gc.set { stack_limit = 256 words }` (`2 KiB`) so `2x` chained segment growth (`2 KiB + 4 KiB = 768 words > 256`)
    // raises catchable `Stack_overflow`, then restore original `Gc.get ()`:
    let orig_gc = call_prim("caml_gc_get", &[]);
    set_gc_stack_limit_words(orig_gc, 256)?;
    let s_lim = call_prim("caml_alloc_stack", &[hv, hx, eff_capture]);
    let f_lim = call_prim("caml_continuation_use", &[s_lim]);
    let s_child = call_prim("caml_alloc_stack", &[hv, hx, eff_capture]);
    let f_child = call_prim("caml_continuation_use", &[s_child]);
    let chain_thunk = build_nested_resume_thunk(f_child, hv);
    let lim_out = call_prim("%resume", &[f_lim, chain_thunk, tag_int(1), tag_int(0)]);
    let _ = call_prim("caml_gc_set", &[orig_gc]);
    check(
        lim_out == tag_int(777),
        "Gc.set stack_limit enforced Stack_overflow on 2x chained segment growth",
    )
}

/// Slot passing `(inner_fid, body_closure)` to [`nested_resume_entry`] without closure captures.
static NESTED_FIBER_ARGS: MutexPairSlot = MutexPairSlot::new();

/// Lock-free atomic pair slot for test fiber entry arguments.
struct MutexPairSlot {
    /// Target inner fiber ID.
    fid: AtomicI64,
    /// Target body closure word.
    body: AtomicI64,
}

impl MutexPairSlot {
    /// Creates a zeroed pair slot.
    ///
    /// # Returns
    /// Zero-initialized [`MutexPairSlot`].
    const fn new() -> Self {
        Self {
            fid: AtomicI64::new(0),
            body: AtomicI64::new(0),
        }
    }
}

/// Enters `NESTED_FIBER_ARGS` from inside a `2 KiB` outer fiber (triggering `2x` segment chaining!).
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
/// * `_arg` - Unused tagged unit argument.
///
/// # Returns
/// Inner `%resume` result word.
extern "C" fn nested_resume_entry(_ds: *mut CamlDomainState, _arg: i64) -> i64 {
    let fid = NESTED_FIBER_ARGS.fid.load(Ordering::Acquire);
    let body = NESTED_FIBER_ARGS.body.load(Ordering::Acquire);
    call_prim("%resume", &[fid, body, tag_int(0), tag_int(0)])
}

/// Stores `(inner_fid, body_cl)` and returns a 1-arg closure invoking [`nested_resume_entry`].
///
/// # Arguments
/// * `inner_fid` - Claimed inner fiber handle.
/// * `body_cl` - Body closure word to run inside `inner_fid`.
///
/// # Returns
/// Unary closure block word.
fn build_nested_resume_thunk(inner_fid: i64, body_cl: i64) -> i64 {
    NESTED_FIBER_ARGS.fid.store(inner_fid, Ordering::Release);
    NESTED_FIBER_ARGS.body.store(body_cl, Ordering::Release);
    mk_closure(fn_addr_1(nested_resume_entry), 1)
}

/// Copies `gc_ctrl_blk` with `field[5]` (`stack_limit`) replaced by `limit_words` and calls `caml_gc_set`.
///
/// # Arguments
/// * `gc_ctrl_blk` - `Gc.control` block returned by `caml_gc_get`.
/// * `limit_words` - Replacement `stack_limit` word cap.
///
/// # Errors
/// Returns [`OlangError`] if `gc_ctrl_blk` is not a readable heap block.
fn set_gc_stack_limit_words(gc_ctrl_blk: i64, limit_words: i64) -> OlangResult<()> {
    let src = from_c_val(gc_ctrl_blk);
    // SAFETY: `gc_ctrl_blk` is a valid `Gc.control` record returned by `caml_gc_get`.
    unsafe {
        let n = usize::try_from(src.read_header()?.wosize_words).unwrap_or(11);
        let dst = from_c_val(caml_alloc_shr(u64::try_from(n).unwrap_or(11), 0));
        let dp = dst.as_block_ptr()?;
        for idx in 0..n {
            let w = if idx == 5 {
                tag_int(limit_words).cast_unsigned()
            } else {
                src.read_field(idx)?.raw()
            };
            dp.add(idx).write(w);
        }
        let _ = call_prim("caml_gc_set", &[to_c_val(dst)]);
    }
    Ok(())
}

/// Exercises real hardware `PROT_NONE` guard-page `Stack_overflow` recovery (`sigaltstack` + `SA_SIGINFO`)
/// twice in a row, `classify_stack_guard_fault`, `[AtomicU32; 128]` multi-count signals, and single-domain interrupts.
///
/// # Errors
/// Returns [`OlangError`] if any guard-page recovery or signal count assertion fails.
fn test_phase2b_hardware_stack_overflow_and_atomic_signals() -> OlangResult<()> {
    let _ = unsafe { caml_domain_state_ptr() };
    ensure_hardware_stack_overflow_handler_installed();

    #[cfg(unix)]
    {
        check(
            current_domain_alt_signal_stack_bytes() >= 96 * 1024,
            "attached Unix domain installed >= MINSIGSTKSZ + 64 KiB sigaltstack",
        )?;
        // Unattached OS thread must report `0` altstack bytes:
        // SAFETY: Releasing runtime while spawning unattached probe thread.
        unsafe { caml_release_runtime_system() };
        let unattached_bytes = std::thread::spawn(current_domain_alt_signal_stack_bytes)
            .join()
            .unwrap_or(1);
        unsafe { caml_acquire_runtime_system() };
        check(unattached_bytes == 0, "unattached thread altstack == 0")?;
    }
    #[cfg(not(unix))]
    check(
        current_domain_alt_signal_stack_bytes() == 0,
        "non-Unix domain altstack == 0",
    )?;

    // Pure classifier branch matrix:
    check(
        !classify_stack_guard_fault(0, (0, 4096), (0, 4096))
            && !classify_stack_guard_fault(0x0500, (0x1000, 0x2000), (0x8000, 0x9000))
            && classify_stack_guard_fault(0x1500, (0x1000, 0x2000), (0x8000, 0x9000))
            && classify_stack_guard_fault(0x8500, (0x1000, 0x2000), (0x8000, 0x9000))
            && !classify_stack_guard_fault(0x5000, (0x1000, 0x2000), (0x8000, 0x9000))
            && pending_signal_count_for_os_sig(10) == 0
            && pending_signal_count_for_os_sig(200) == 0,
        "classify_stack_guard_fault and pending_signal_count_for_os_sig all branches",
    )?;

    // Trigger TWO consecutive REAL hardware `PROT_NONE` guard-page overflows on `2 KiB` fibers!
    let hv = mk_closure(fn_addr_1(hv_id), 1);
    let hx = mk_closure(fn_addr_1(hx_777), 1);
    let hf = mk_closure(fn_addr_2(hf_return_k), 2);
    let ovf_cl = mk_closure(fn_addr_1(deliberate_hw_guard_page_overflow), 1);
    for round in 0..2 {
        let s = call_prim("caml_alloc_stack", &[hv, hx, hf]);
        let f = call_prim("caml_continuation_use", &[s]);
        let caught = call_prim("%resume", &[f, ovf_cl, tag_int(1), tag_int(0)]);
        check(
            caught == tag_int(777),
            &format!("hardware PROT_NONE guard-page Stack_overflow recovery round {round}"),
        )?;
    }

    // Resetting `SIGSEGV` (`-10`) and `SIGBUS` (`-22`) to `Signal_default` (`0`) preserves guard-page recovery:
    let _ = call_prim("caml_install_signal_handler", &[tag_int(-10), tag_int(0)]);
    let _ = call_prim("caml_install_signal_handler", &[tag_int(-22), tag_int(0)]);
    let s3 = call_prim("caml_alloc_stack", &[hv, hx, hf]);
    let f3 = call_prim("caml_continuation_use", &[s3]);
    check(
        call_prim("%resume", &[f3, ovf_cl, tag_int(1), tag_int(0)]) == tag_int(777),
        "guard-page Stack_overflow still active after Sys.set_signal sigsegv/sigbus Signal_default",
    )?;

    // `[AtomicU32; 128]` exact multi-delivery burst + mid-burst exception count restoration:
    check(pending_signal_count_for_os_sig(0) == 0, "sig 0 count == 0")?;
    let cb = mk_closure(fn_addr_1(burst_signal_cb), 1);
    // SAFETY: Allocating 1-word `Signal_handle(cb)` block.
    let h_blk = from_c_val(unsafe { caml_alloc_shr(1, 0) });
    unsafe { h_blk.as_block_ptr()?.write(cb.cast_unsigned()) };
    let _ = call_prim(
        "caml_install_signal_handler",
        &[tag_int(-12), to_c_val(h_blk)],
    );

    BURST_SIG_COUNT.store(0, Ordering::SeqCst);
    RAISE_ON_CALL_INDEX.store(0, Ordering::Release);
    // Queue 4 deliveries of `-12` (`SIGUSR1`) before polling once:
    // SAFETY: Queueing 4 signals and delivering at safepoint.
    unsafe {
        for _ in 0..4 {
            caml_record_signal(-12);
        }
        let _ = caml_process_pending_signals();
    }
    check(
        BURST_SIG_COUNT.load(Ordering::SeqCst) == 4,
        "[AtomicU32; 128] delivered all 4 queued SIGUSR1 occurrences without bitmask loss",
    )?;

    // Queue 3 deliveries where delivery #1 raises; verify remaining 2 stay queued and deliver next!
    BURST_SIG_COUNT.store(0, Ordering::SeqCst);
    RAISE_ON_CALL_INDEX.store(1, Ordering::Release);
    // SAFETY: Queueing 3 signals, catching raise on #1, then draining remaining 2.
    unsafe {
        for _ in 0..3 {
            caml_record_signal(-12);
        }
        let r1 = catch_caml_exception(|| {
            let _ = caml_process_pending_signals();
            RuntimeValue::UNIT
        });
        check(matches!(r1, ArchCatchOutcome::Raised(_)), "burst #1 raised")?;
        RAISE_ON_CALL_INDEX.store(0, Ordering::Release);
        let _ = caml_process_pending_signals();
    }
    check(
        BURST_SIG_COUNT.load(Ordering::SeqCst) == 3,
        "remaining 2 queued signal counts restored after raising handler and delivered cleanly",
    )?;

    // Exercise single-domain signal interrupt when calling thread is unattached or in `BlockingSection`
    // (both with a peer `Mutator` domain and when all domains are in `BlockingSection`):
    exercise_single_domain_signal_interrupt_routing();
    let _ = call_prim("caml_install_signal_handler", &[tag_int(-12), tag_int(0)]);
    Ok(())
}

/// Exercises `interrupt_single_eligible_domain_for_signal` across unattached, peer-`Mutator`, and all-`BlockingSection` states.
fn exercise_single_domain_signal_interrupt_routing() {
    // 1. All domains in `BlockingSection` + unattached thread calling `caml_record_signal` and `record_os_signal_from_trampoline`:
    // SAFETY: Releasing runtime so Domain 0 is in `BlockingSection` while unattached thread records signal.
    unsafe {
        caml_release_runtime_system();
        let _ = std::thread::spawn(|| {
            record_os_signal_from_trampoline(10);
            caml_record_signal(-12);
        })
        .join();
        caml_acquire_runtime_system();
        let _ = caml_process_pending_signals();
    }

    // 2. Peer domain in `Mutator` mode while calling thread is in `BlockingSection`:
    let peer_ready = Arc::new(AtomicBool::new(false));
    let peer_done = Arc::new(AtomicBool::new(false));
    let pr = Arc::clone(&peer_ready);
    let pd = Arc::clone(&peer_done);
    let peer = std::thread::spawn(move || {
        // SAFETY: Attaching peer domain in `Mutator` mode until main thread signals `pd`.
        unsafe {
            let _ = caml_c_thread_register();
            caml_acquire_runtime_system();
            pr.store(true, Ordering::Release);
            while !pd.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            caml_release_runtime_system();
            let _ = caml_c_thread_unregister();
        }
    });
    while !peer_ready.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
    // SAFETY: Domain 0 enters `BlockingSection` and records `-12`, routing interrupt to `peer` (`Mutator`)!
    unsafe {
        caml_release_runtime_system();
        caml_record_signal(-12);
        peer_done.store(true, Ordering::Release);
        let _ = peer.join();
        caml_acquire_runtime_system();
        let _ = caml_process_pending_signals();
    }
}

/// Exercises `<dir>/<pid>.events` `SharedMmapPort` backing, `OCAML_RUNTIME_EVENTS_*` config parsing,
/// external `Some (dir, pid)` cursor attachment, `OSEC-2026-25` mmap validations, and live GC/domain telemetry.
///
/// # Errors
/// Returns [`OlangError`] if any mmap ring or telemetry assertion fails.
fn test_phase2b_mmap_runtime_events_and_live_gc_telemetry() -> OlangResult<()> {
    let fallback = Path::new("/tmp/olang_fallback");
    let cfg_auto =
        RuntimeEventsEnvConfig::from_lookup_with_default_dir(4242, fallback, |k| match k {
            "OCAML_RUNTIME_EVENTS_START" => Some(String::from("1")),
            "OCAML_RUNTIME_EVENTS_DIR" => Some(String::from("/tmp/olang_ev_custom")),
            "OCAML_RUNTIME_EVENTS_PRESERVE" => Some(String::from("true")),
            _ => None,
        });
    check(
        cfg_auto.startup == EventsStartupPolicy::AutoStartOnInit
            && cfg_auto.preserve == EventsTeardownPolicy::PreserveFileForPostMortem
            && cfg_auto.events_file_path() == Path::new("/tmp/olang_ev_custom/4242.events"),
        "env config auto-start + preserve parsing",
    )?;
    let cfg_manual =
        RuntimeEventsEnvConfig::from_lookup_with_default_dir(4243, fallback, |k| match k {
            "OCAML_RUNTIME_EVENTS_START" => Some(String::from("0")),
            "OCAML_RUNTIME_EVENTS_DIR" => Some(String::from("   ")),
            "OCAML_RUNTIME_EVENTS_PRESERVE" => Some(String::from("false")),
            _ => None,
        });
    check(
        cfg_manual.startup == EventsStartupPolicy::ManualStart
            && cfg_manual.preserve == EventsTeardownPolicy::RemoveOnCleanExit
            && cfg_manual.directory == fallback,
        "env config manual + fallback dir parsing",
    )?;

    // In-memory `SharedMmapPort` hub test: auto-start, >8 domains directory resize, external cursor, leak-free unmap!
    exercise_in_memory_mmap_hub_and_adversarial_images()?;

    // Live C FFI `<dir>/<pid>.events` producer + `Some (dir, pid)` external cursor + live GC & domain telemetry!
    exercise_live_ffi_gc_and_domain_telemetry()
}

/// Tests `RuntimeEventsHub` over `InMemorySharedMmapDouble` including directory growth (>8 domains),
/// external cursor polling, and leak-free unmap on cleanup.
///
/// # Errors
/// Returns [`OlangError`] if in-memory hub operations or assertions fail.
fn exercise_in_memory_mmap_hub_and_adversarial_images() -> OlangResult<()> {
    let mut hub = RuntimeEventsHub::new(64)?;
    let cfg = RuntimeEventsEnvConfig {
        startup: EventsStartupPolicy::AutoStartOnInit,
        directory: Path::new("/virtual_ev").to_path_buf(),
        preserve: EventsTeardownPolicy::PreserveFileForPostMortem,
        pid: 7777,
    };
    hub.configure_mmap(
        EventsMmapBackend::in_memory(InMemorySharedMmapDouble::new()),
        cfg,
        100,
    )?;
    check(
        hub.status() == olang_rt::runtime_events::RingStatus::Active
            && hub.active_mmap_path() == Some(Path::new("/virtual_ev/7777.events")),
        "auto-started in-memory <pid>.events mapping",
    )?;

    for dom in 1..=10 {
        hub.record_domain_lifecycle(
            dom,
            200_u64.saturating_add(u64::try_from(dom).unwrap_or(0)),
            LifecycleKind::DomainSpawn,
            u32::try_from(dom).ok(),
        )?;
        hub.record_runtime_phase(
            dom,
            250,
            olang_rt::runtime_events::PhaseEdge::Begin,
            RuntimePhase::Minor,
        )?;
        hub.record_runtime_counter(dom, 260, RuntimeCounter::MinorAllocatedWords, 128)?;
        hub.record_runtime_phase(
            dom,
            270,
            olang_rt::runtime_events::PhaseEdge::End,
            RuntimePhase::Minor,
        )?;
    }

    let ext_cur = hub.create_external_cursor(Path::new("/virtual_ev"), 7777)?;
    let mut polled = Vec::new();
    let n = hub.read_poll(ext_cur, None, &mut polled)?;
    let snaps = hub.snapshot_for_cursor(ext_cur)?;
    check(
        n >= 40 && snaps.len() == 11,
        "external cursor polled all 11 domains after resize_mapping",
    )?;
    hub.free_cursor(ext_cur);
    hub.stop_and_cleanup(999)?;
    check(
        hub.mmap_backend()
            .map_or(99, EventsMmapBackend::active_region_count)
            == 0,
        "zero leaked SharedMmapPort regions after free_cursor + stop_and_cleanup",
    )?;
    verify_adversarial_mmap_event_headers()
}

/// Verifies `OSEC-2026-25` malformed `<pid>.events` header and ring-offset rejections.
///
/// # Errors
/// Returns [`OlangError`] if any malformed `<pid>.events` image is unexpectedly accepted.
fn verify_adversarial_mmap_event_headers() -> OlangResult<()> {
    check(
        decode_mmap_events_views(&[0_u8; 16]).is_err(),
        "truncated header",
    )?;
    let mut bad = vec![0_u8; 128];
    check(decode_mmap_events_views(&bad).is_err(), "bad magic")?;
    for (dst, src) in bad.iter_mut().zip(EVENTS_MMAP_FILE_MAGIC.to_le_bytes()) {
        *dst = src;
    }
    for (dst, src) in bad.iter_mut().skip(8).zip(u64::MAX.to_le_bytes()) {
        *dst = src;
    }
    check(
        decode_mmap_events_views(&bad).is_err(),
        "dir_slots overflow",
    )?;
    for (dst, src) in bad.iter_mut().skip(8).zip(1_u64.to_le_bytes()) {
        *dst = src;
    }
    for (dst, src) in bad.iter_mut().skip(16).zip(8_u64.to_le_bytes()) {
        *dst = src;
    }
    check(decode_mmap_events_views(&bad).is_err(), "dir_base < 64")?;
    for (dst, src) in bad.iter_mut().skip(16).zip(
        u64::try_from(EVENTS_MMAP_HEADER_BYTES)
            .unwrap_or(64)
            .to_le_bytes(),
    ) {
        *dst = src;
    }
    for (dst, src) in bad.iter_mut().skip(64).zip(1_u64.to_le_bytes()) {
        *dst = src;
    }
    for (dst, src) in bad.iter_mut().skip(80).zip(8_u64.to_le_bytes()) {
        *dst = src;
    }
    for (dst, src) in bad.iter_mut().skip(104).zip(u64::MAX.to_le_bytes()) {
        *dst = src;
    }
    check(
        decode_mmap_events_views(&bad).is_err(),
        "ring data_ofs overflow",
    )?;
    for (dst, src) in bad.iter_mut().skip(104).zip(9999_u64.to_le_bytes()) {
        *dst = src;
    }
    check(
        decode_mmap_events_views(&bad).is_err(),
        "ring data exceeds file",
    )
}

/// Starts live FFI `Runtime_events`, triggers minor GC, major slice (standard/opportunistic/sweep-only),
/// full major, compaction, direct `alloc_shr`, and secondary domain spawn/terminate, then verifies via
/// an external `Some (dir, pid)` cursor.
///
/// # Errors
/// Returns [`OlangError`] if live FFI telemetry assertions fail.
fn exercise_live_ffi_gc_and_domain_telemetry() -> OlangResult<()> {
    // SAFETY: Exercising C FFI `caml_runtime_events_*` and GC/domain primitives on an attached domain.
    let path_utf8 = unsafe {
        let _ = caml_domain_state_ptr();
        let _ = caml_runtime_events_start();
        check(
            is_runtime_events_active_fast(),
            "RUNTIME_EVENTS_ACTIVE set on start",
        )?;

        let path_val = from_c_val(caml_runtime_events_path());
        check(
            !path_val.is_immediate(),
            "caml_runtime_events_path returns Some",
        )?;
        let path_str_rv = path_val.read_field(0)?;
        let p_utf8 = String::from_utf8_lossy(path_str_rv.string_bytes()?).into_owned();
        let expected_suffix = format!("{}.events", std::process::id());
        check(
            p_utf8.ends_with(&expected_suffix)
                && events_path_for_dir_and_pid(Path::new("/tmp"), 9) == Path::new("/tmp/9.events"),
            "active <dir>/<pid>.events path suffix",
        )?;

        let _ = caml_alloc_small(4, 0);
        let _ = call_prim("caml_gc_minor", &[]);
        let _ = caml_alloc_shr(16, 0);
        let _ = call_prim("caml_gc_major_slice", &[tag_int(4)]);
        let _ = call_prim("caml_gc_major_slice_mode", &[tag_int(4), tag_int(2)]);
        let _ = call_prim("caml_gc_major_slice", &[tag_int(100_000)]);
        let _ = call_prim("caml_gc_full_major", &[]);
        let _ = call_prim("caml_gc_compaction", &[]);

        caml_release_runtime_system();
        let _ = std::thread::spawn(|| {
            let _ = caml_c_thread_register();
            caml_acquire_runtime_system();
            let _ = caml_alloc_small(2, 0);
            caml_release_runtime_system();
            let _ = caml_c_thread_unregister();
        })
        .join();
        caml_acquire_runtime_system();

        let payload = mk_str("olly");
        let _ = caml_runtime_events_user_write(tag_int(1), payload, tag_int(4));
        p_utf8
    };
    verify_external_and_local_ffi_cursors(&path_utf8)
}

/// Opens external `Some (dir, pid)` and local `None` cursors via C FFI and asserts all live GC/domain events.
///
/// # Arguments
/// * `path_utf8` - Active `<dir>/<pid>.events` path string returned by `caml_runtime_events_path`.
///
/// # Errors
/// Returns [`OlangError`] if external or local cursor assertions fail.
fn verify_external_and_local_ffi_cursors(path_utf8: &str) -> OlangResult<()> {
    // SAFETY: Reading live `Runtime_events` snapshots via C FFI on the primary domain.
    let all_decoded = unsafe {
        let dir_parent = Path::new(path_utf8)
            .parent()
            .unwrap_or_else(|| Path::new("/tmp"))
            .to_string_lossy()
            .into_owned();
        let dir_ocaml = mk_str(&dir_parent);
        let pid_ocaml = tag_int(i64::from(std::process::id()));
        let pair_blk = from_c_val(caml_alloc_shr(2, 0));
        pair_blk.as_block_ptr()?.write(dir_ocaml.cast_unsigned());
        pair_blk
            .as_block_ptr()?
            .add(1)
            .write(pid_ocaml.cast_unsigned());
        let some_target = from_c_val(caml_alloc_shr(1, 0));
        some_target.as_block_ptr()?.write(pair_blk.raw());

        let ext_cur = caml_runtime_events_create_cursor(to_c_val(some_target));
        let views_arr = from_c_val(caml_runtime_events_snapshot_rings(ext_cur));
        check(
            !views_arr.is_immediate() && views_arr.read_header()?.wosize_words >= 2,
            "external Some(dir, pid) cursor sees multi-domain <pid>.events rings",
        )?;
        let _ = caml_runtime_events_free_cursor(ext_cur);

        let bad_pair = from_c_val(caml_alloc_shr(2, 0));
        bad_pair.as_block_ptr()?.write(dir_ocaml.cast_unsigned());
        bad_pair
            .as_block_ptr()?
            .add(1)
            .write(tag_int(-1).cast_unsigned());
        let bad_some = from_c_val(caml_alloc_shr(1, 0));
        bad_some.as_block_ptr()?.write(bad_pair.raw());
        let bad_cur_res = catch_caml_exception(|| {
            let _ = caml_runtime_events_create_cursor(to_c_val(bad_some));
            RuntimeValue::UNIT
        });
        check(
            matches!(bad_cur_res, ArchCatchOutcome::Raised(_)),
            "negative pid rejected",
        )?;

        let decoded = decode_all_local_cursor_events()?;
        let _ = caml_runtime_events_pause();
        check(!is_runtime_events_active_fast(), "paused clears fast flag")?;
        let _ = caml_runtime_events_resume();
        check(is_runtime_events_active_fast(), "resume restores fast flag")?;
        let _ = caml_runtime_events_pause();
        set_global_runtime_events_status_flag(olang_rt::runtime_events::RingStatus::Stopped);
        let _ = monotonic_now_ns();
        decoded
    };
    assert_expected_live_telemetry_events(&all_decoded)
}

/// Polls all ring views from a local `caml_runtime_events_create_cursor(None)` handle into a vector.
///
/// # Returns
/// Decoded events across all active domain rings.
///
/// # Errors
/// Returns [`OlangError`] if ring view decoding fails.
///
/// # Safety
/// Caller must hold the OCaml runtime lock on an attached domain.
unsafe fn decode_all_local_cursor_events() -> OlangResult<Vec<DecodedRuntimeEvent>> {
    // SAFETY: Caller holds the runtime lock on an attached domain.
    unsafe {
        let local_cur = caml_runtime_events_create_cursor(tag_int(0));
        let local_views = from_c_val(caml_runtime_events_snapshot_rings(local_cur));
        let mut all_decoded = Vec::new();
        let view_cnt = usize::try_from(local_views.read_header()?.wosize_words).unwrap_or(0);
        for idx in 0..view_cnt {
            let vrec = local_views.read_field(idx)?;
            let dom_id = usize::try_from(vrec.read_field(0)?.to_int63()?.raw()).unwrap_or(0);
            let cap_words = usize::try_from(vrec.read_field(1)?.to_int63()?.raw()).unwrap_or(0);
            let tail_ptr = vrec.read_field(2)?.as_block_ptr()?;
            let head_ptr = vrec.read_field(3)?.as_block_ptr()?;
            let tail_word = tail_ptr.add(1).read();
            let head_word = head_ptr.add(1).read();
            let bytes = vrec.read_field(4)?.string_bytes()?;
            let bview = olang_rt::runtime_events::BorrowedRingView {
                domain_id: dom_id,
                cap_words,
                tail_word,
                head_word,
                payload: bytes,
            };
            let mut cur_w = tail_word;
            let _ = olang_rt::runtime_events::poll_borrowed_ring_slice(
                &bview,
                &mut cur_w,
                None,
                &mut all_decoded,
            )?;
        }
        let _ = caml_runtime_events_free_cursor(local_cur);
        Ok(all_decoded)
    }
}

/// Asserts that `all_decoded` contains `Minor`, `MajorSlice`, `Compact`, `DomainSpawn`, `DomainTerminate`, and `Counter` events.
///
/// # Arguments
/// * `all_decoded` - Decoded `Runtime_events` stream polled from the local cursor.
///
/// # Errors
/// Returns [`OlangError`] if any expected telemetry event category is absent.
fn assert_expected_live_telemetry_events(all_decoded: &[DecodedRuntimeEvent]) -> OlangResult<()> {
    let has_phase = |phase: RuntimePhase| {
        all_decoded.iter().any(|e| {
            matches!(
                e,
                DecodedRuntimeEvent::PhaseBegin { phase_ordinal, .. }
                    if *phase_ordinal == phase.to_ordinal()
            )
        })
    };
    let has_life = |target: LifecycleKind| {
        all_decoded
            .iter()
            .any(|e| matches!(e, DecodedRuntimeEvent::Lifecycle { kind, .. } if *kind == target))
    };
    let has_counter = all_decoded
        .iter()
        .any(|e| matches!(e, DecodedRuntimeEvent::Counter { .. }));
    check(
        has_phase(RuntimePhase::Minor)
            && has_phase(RuntimePhase::MajorSlice)
            && has_phase(RuntimePhase::Compact)
            && has_life(LifecycleKind::DomainSpawn)
            && has_life(LifecycleKind::DomainTerminate)
            && has_counter,
        "live EV_MINOR, EV_MAJOR_SLICE, EV_COMPACT, EV_DOMAIN_SPAWN/TERMINATE, and GC counters emitted",
    )
}

/// Allocates a multi-capture `Closure_tag` block with `code_addr`, `arity`, and `captures`.
///
/// # Arguments
/// * `code_addr` - `extern "C"` function pointer address.
/// * `arity` - Closure arity (`>= 1`).
/// * `captures` - Captured environment words stored at payload indices `2..`.
///
/// # Returns
/// Raw OCaml closure `value` word.
fn mk_closure_with_captures(code_addr: usize, arity: u64, captures: &[i64]) -> i64 {
    let wosize = 2_u64.saturating_add(u64::try_from(captures.len()).unwrap_or(0));
    // SAFETY: Allocating `2 + captures.len()` words in `MajorHeap` and writing code, arity, and captures.
    unsafe {
        let cl = caml_alloc_shr(wosize, u32::from(BlockTag::Closure.to_byte()));
        let p = ptr::with_exposed_provenance_mut::<u64>(
            usize::try_from(cl.cast_unsigned()).unwrap_or(0),
        );
        if !p.is_null() {
            p.write(u64::try_from(code_addr).unwrap_or(0));
            p.add(1).write((arity << 1) | 1);
            for (idx, &cap) in captures.iter().enumerate() {
                p.add(2_usize.saturating_add(idx))
                    .write(cap.cast_unsigned());
            }
        }
        cl
    }
}

/// Binary closure body (`1` capture + `1` arg) testing captured initial fiber body execution (`direct_fn1 == None`).
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
/// * `cap` - Captured tagged integer.
/// * `arg` - Supplied tagged integer.
///
/// # Returns
/// Tagged sum `(cap + arg)`.
const extern "C" fn captured_fiber_body(_ds: *mut CamlDomainState, cap: i64, arg: i64) -> i64 {
    tag_int((cap >> 1).saturating_add(arg >> 1))
}

/// Fiber body executed inside an explicitly grown `8 KiB` chained segment that records backtrace,
/// queries active guard bounds, and suspends via `olang_rt_perform`.
///
/// # Arguments
/// * `ds` - Active `*mut CamlDomainState`.
/// * `_arg` - Initial argument word.
///
/// # Returns
/// Resumed value word.
extern "C" fn grown_segment_suspending_leaf(ds: *mut CamlDomainState, _arg: i64) -> i64 {
    let _bt = call_prim("caml_get_current_callstack", &[tag_int(16)]);
    let _in_guard = is_fault_in_current_domain_fiber_guard(0x10);
    // SAFETY: Performing effect `303` while paused inside a grown `chained_segments` stack!
    unsafe { olang_rt_perform(ds.cast::<c_void>(), tag_int(303)) }
}

/// Pinned immortal closure for [`grown_segment_suspending_leaf`].
static GROWN_SUSPENDING_LEAF_CL: AtomicI64 = AtomicI64::new(1);

/// Pinned immortal closure for [`nested_c_stack_level1_grown`].
static LEVEL1_GROWN_CL: AtomicI64 = AtomicI64::new(1);

/// Pinned immortal closure for [`nested_c_stack_level2_grown`].
static LEVEL2_GROWN_CL: AtomicI64 = AtomicI64::new(1);

/// Pinned immortal closure for [`nested_c_stack_level3_grown`].
static LEVEL3_GROWN_CL: AtomicI64 = AtomicI64::new(1);

/// Pinned immortal closure for [`reperform_given_token_body`].
static REPERFORM_TOK_CL: AtomicI64 = AtomicI64::new(1);

/// Outer fiber body spawning a child fiber that attempts `%reperform` with its active parent's `parent_fid`.
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
/// * `parent_fid` - Tagged raw fiber ID of this active outer fiber (`s.parent.is_some()`).
///
/// # Returns
/// Child fiber result word.
extern "C" fn reperform_parent_fid_outer(_ds: *mut CamlDomainState, parent_fid: i64) -> i64 {
    let sc = call_prim("caml_alloc_stack", &[tag_int(0), tag_int(0), tag_int(0)]);
    let fc = call_prim("caml_continuation_use", &[sc]);
    let rep_cl = REPERFORM_TOK_CL.load(Ordering::Acquire);
    call_prim("%resume", &[fc, rep_cl, parent_fid, tag_int(0)])
}

/// Outer `2 KiB` fiber body forcing `olang_rt_grow_fiber_stack_call(4096, ...)` before suspending.
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
/// * `arg` - Initial argument word.
///
/// # Returns
/// Result from `grown_segment_suspending_leaf`.
extern "C" fn grow_then_suspend_outer(_ds: *mut CamlDomainState, arg: i64) -> i64 {
    let leaf_cl = GROWN_SUSPENDING_LEAF_CL.load(Ordering::Acquire);
    // SAFETY: `leaf_cl` and `arg` are valid OCaml runtime values; `4096 > 2048` forces `2x` segment chaining!
    unsafe { olang_rt_grow_fiber_stack_call(4096, leaf_cl, arg) }
}

/// Grown `16 KiB` continuation of [`nested_c_stack_level3_body`] running GC/stat and optional raise on overflow `CStack`.
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
/// * `mode` - `tag_int(0)` for normal GC/stat return, `tag_int(1)` to raise across `run_on_domain_c_stack_slow`.
///
/// # Returns
/// Tagged integer `88` on normal completion.
extern "C" fn nested_c_stack_level3_grown(_ds: *mut CamlDomainState, mode: i64) -> i64 {
    let _ = call_prim("caml_gc_minor", &[]);
    let _ = call_prim("caml_gc_stat", &[]);
    if mode == tag_int(1) {
        let _ = call_prim("caml_array_sub", &[tag_int(0), tag_int(-1), tag_int(1)]);
    }
    tag_int(88)
}

/// Depth-3 innermost `2 KiB` fiber body invoked while both primary `fast_c_mc` AND secondary `idle_c_workers`
/// are occupied by outer C-stack callbacks, chaining a `16 KiB` segment via `cold_spawn_c_worker_or_raise`.
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
/// * `mode` - `tag_int(0)` for normal GC/stat return, `tag_int(1)` to raise across `run_on_domain_c_stack_slow`.
///
/// # Returns
/// Tagged integer `88` on normal completion.
extern "C" fn nested_c_stack_level3_body(_ds: *mut CamlDomainState, mode: i64) -> i64 {
    let cl_bits = LEVEL3_GROWN_CL.load(Ordering::Acquire);
    // SAFETY: `cl_bits` is a pinned major-heap unary closure initialized on the root stack.
    unsafe { olang_rt_grow_fiber_stack_call(16_384, cl_bits, mode) }
}

/// C external callback invoked via [`olang_rt_c_call_gc`] on a `64 KiB` `CStack` worker so that worker remains
/// occupied while allocating closures (`caml_alloc_shr`) and entering the next nested `2 KiB` fiber level.
///
/// # Arguments
/// * `next_level` - Target depth (`tag_int(2)` or `tag_int(3)`).
/// * `mode` - Mode flag (`tag_int(0)` normal, `tag_int(1)` inner raise on overflow `CStack`).
///
/// # Returns
/// Result of `%resume`.
extern "C" fn alloc_and_run_fiber_inside_c_stack(next_level: i64, mode: i64) -> i64 {
    let hv = mk_closure(fn_addr_1(hv_id), 1);
    let hx = mk_closure(fn_addr_1(hx_777), 1);
    let hf = mk_closure(fn_addr_2(hf_return_k), 2);
    let body_fn: extern "C" fn(*mut CamlDomainState, i64) -> i64 = if next_level == tag_int(2) {
        nested_c_stack_level2_body
    } else {
        nested_c_stack_level3_body
    };
    let body = mk_closure(fn_addr_1(body_fn), 1);
    let s = call_prim("caml_alloc_stack", &[hv, hx, hf]);
    let f = call_prim("caml_continuation_use", &[s]);
    call_prim("%resume", &[f, body, mode, tag_int(0)])
}

/// Invokes [`alloc_and_run_fiber_inside_c_stack`] on the domain's `64 KiB` `CStack` via [`olang_rt_c_call_gc`]
/// using minimal `< 128`-byte stack space on the calling `2 KiB` fiber.
///
/// # Arguments
/// * `ds` - Active `*mut CamlDomainState`.
/// * `next_level` - Target depth (`tag_int(2)` or `tag_int(3)`).
/// * `mode` - Mode flag word.
///
/// # Returns
/// Result word returned by [`alloc_and_run_fiber_inside_c_stack`].
fn invoke_fiber_from_c_stack(ds: *mut CamlDomainState, next_level: i64, mode: i64) -> i64 {
    type Ext2 = extern "C" fn(i64, i64) -> i64;
    let f: Ext2 = alloc_and_run_fiber_inside_c_stack;
    let args = [next_level, mode];
    // SAFETY: Passing exact 2-arg `extern "C"` function address and `args` array to `olang_rt_c_call_gc`.
    unsafe {
        let addr = ptr::from_ref(&f).cast::<usize>().read();
        olang_rt_c_call_gc(
            ds,
            ptr::without_provenance::<c_void>(addr),
            2,
            args.as_ptr(),
        )
    }
}

/// Grown `16 KiB` continuation of [`nested_c_stack_level2_body`] invoking Depth-3 fiber on secondary `CStack`.
///
/// # Arguments
/// * `ds` - Active `*mut CamlDomainState`.
/// * `mode` - Forwarded to [`nested_c_stack_level3_body`].
///
/// # Returns
/// Result of Depth-3 fiber.
extern "C" fn nested_c_stack_level2_grown(ds: *mut CamlDomainState, mode: i64) -> i64 {
    invoke_fiber_from_c_stack(ds, tag_int(3), mode)
}

/// Depth-2 `2 KiB` fiber body chaining a `16 KiB` segment (spawning `CStack #2` via `cold_spawn_c_worker_or_raise`)
/// and then entering Depth-3 `2 KiB` fiber while `CStack #1` and `CStack #2` are both occupied.
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
/// * `mode` - Forwarded to [`nested_c_stack_level3_body`].
///
/// # Returns
/// Result of Depth-3 fiber.
extern "C" fn nested_c_stack_level2_body(_ds: *mut CamlDomainState, mode: i64) -> i64 {
    let cl_bits = LEVEL2_GROWN_CL.load(Ordering::Acquire);
    // SAFETY: `cl_bits` is a pinned major-heap unary closure initialized on the root stack.
    unsafe { olang_rt_grow_fiber_stack_call(16_384, cl_bits, mode) }
}

/// Grown `16 KiB` continuation of [`nested_c_stack_level1_body`] invoking Depth-2 fiber on `fast_c_mc` (`CStack #1`).
///
/// # Arguments
/// * `ds` - Active `*mut CamlDomainState`.
/// * `mode` - Forwarded to [`nested_c_stack_level2_body`].
///
/// # Returns
/// Result of Depth-2 fiber.
extern "C" fn nested_c_stack_level1_grown(ds: *mut CamlDomainState, mode: i64) -> i64 {
    invoke_fiber_from_c_stack(ds, tag_int(2), mode)
}

/// Depth-1 outer `2 KiB` fiber body chaining a `16 KiB` segment before entering Depth-2 `2 KiB` fiber on `fast_c_mc`.
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
/// * `mode` - Forwarded to [`nested_c_stack_level2_body`].
///
/// # Returns
/// Result of Depth-2 fiber.
extern "C" fn nested_c_stack_level1_body(_ds: *mut CamlDomainState, mode: i64) -> i64 {
    let cl_bits = LEVEL1_GROWN_CL.load(Ordering::Acquire);
    // SAFETY: `cl_bits` is a pinned major-heap unary closure initialized on the root stack.
    unsafe { olang_rt_grow_fiber_stack_call(16_384, cl_bits, mode) }
}

/// Fiber body testing `%reperform` with raw fiber IDs (`caml_continuation_use`) and invalid raw/consumed tokens.
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
/// * `k_or_raw` - Target continuation or raw fiber token to forward via `%reperform`.
///
/// # Returns
/// `%reperform` result word.
extern "C" fn reperform_given_token_body(_ds: *mut CamlDomainState, k_or_raw: i64) -> i64 {
    call_prim("%reperform", &[tag_int(505), k_or_raw])
}

/// Exercises nested `CStack` slow paths, `%reperform` raw fiber IDs & error branches, suspended grown
/// `chained_segments` GC/backtrace/discontinue paths, `HostFiberArchPort::switch_stacks_or_abort`,
/// 6/7-word fast closure dispatch, and `Posix`/`InMemory` `RemoveOnCleanExit` `Runtime_events` lifecycles.
///
/// # Errors
/// Returns [`OlangError`] if any edge-case assertion fails.
fn test_phase2b_nested_c_stacks_chained_segments_and_edge_cases() -> OlangResult<()> {
    exercise_arch_fast_apply_and_alloc_edges()?;
    exercise_nested_c_stack_workers_and_pool_queries()?;
    exercise_reperform_raw_tokens_discontinue_and_grown_segments()?;
    exercise_runtime_events_remove_on_exit_and_drop()
}

/// Exercises `HostFiberArchPort::switch_stacks_or_abort`, 6/7-word `olang_rt_apply4`, `caml_alloc_float_array(0/300)`,
/// `caml_alloc_shr(0, 0)`, and `caml_runtime_events_path()` when stopped.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
fn exercise_arch_fast_apply_and_alloc_edges() -> OlangResult<()> {
    type Fn6 = extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64, i64, i64) -> i64;
    type Fn7 = extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64, i64, i64, i64) -> i64;
    // 1. `HostFiberArchPort::switch_stacks_or_abort` self-switch (`from == to`) abort branch:
    let port = HostFiberArchPort::new();
    let root_id = port.create_root_context()?;
    let self_sw = catch_caml_exception(|| {
        // SAFETY: `root_id == root_id` triggers `cold_abort_invalid_switch` -> `abort_host_switch_via_raise` before touching registers.
        unsafe { port.switch_stacks_or_abort(root_id, root_id, abort_host_switch_via_raise) };
        RuntimeValue::UNIT
    });
    check(
        matches!(self_sw, ArchCatchOutcome::Raised(_)),
        "self-switch aborted",
    )?;
    port.destroy_context(root_id)?;

    // 2. `call_closure_fast_1_to_7` arms `total == 6` (`2` captures + `4` args) and `total == 7` (`3` captures + `4` args):
    let f6: Fn6 = fast_fn_6;
    let f7: Fn7 = fast_fn_7;
    // SAFETY: Reading thin `extern "C" fn` addresses and applying 4-arg closures on active domain.
    unsafe {
        let ds = caml_domain_state_ptr();
        let a6 = ptr::from_ref(&f6).cast::<usize>().read();
        let a7 = ptr::from_ref(&f7).cast::<usize>().read();
        let cl6 = mk_closure_with_captures(a6, 4, &[tag_int(10), tag_int(20)]);
        let cl7 = mk_closure_with_captures(a7, 4, &[tag_int(10), tag_int(20), tag_int(30)]);
        let r6 = olang_rt_apply4(ds, cl6, tag_int(1), tag_int(2), tag_int(3), tag_int(4));
        let r7 = olang_rt_apply4(ds, cl7, tag_int(1), tag_int(2), tag_int(3), tag_int(4));
        check(
            r6 == tag_int(40) && r7 == tag_int(70),
            "6-word and 7-word fast apply4",
        )?;

        // 3. `caml_alloc_float_array(0/300)`, `caml_alloc_shr(0, 0)`, `olang_rt_alloc_shr(ds, 0)`,
        // `caml_make_vect(300, 0)`, and `caml_runtime_events_path()` while stopped (`None` == `Val_int(0)`):
        let _fa0 = caml_alloc_float_array(0);
        let _fa300 = caml_alloc_float_array(300);
        let _shr0 = caml_alloc_shr(0, 0);
        let _rt_shr0 = olang_rt_alloc_shr(ds, 0);
        let _mv300 = call_prim("caml_floatarray_create", &[tag_int(300)]);
        check(
            from_c_val(caml_runtime_events_path()).is_immediate(),
            "stopped events path is None",
        )?;
    }

    // 4. `FiberStackPool<HostMemoryPort>` capacity eviction + internal fiber/signal rollback probes:
    let mut host_pool = FiberStackPool::new(
        HostMemoryPort,
        FiberSegmentSizing::Dynamic2KiB,
        FiberGuardMode::platform_default(),
        1,
    );
    let hs1 = host_pool.acquire()?;
    let hs2 = host_pool.acquire()?;
    // SAFETY: Neither `hs1` nor `hs2` was attached to an executing fiber context.
    unsafe {
        host_pool.recycle(hs1)?;
        host_pool.recycle(hs2)?;
    }
    let (rb_ok, empty_ok) = probe_internal_fiber_chain_rollbacks();
    check(
        host_pool.stats().evictions == 1 && rb_ok && empty_ok,
        "HostMemoryPort pool eviction and fiber chain rollbacks",
    )?;
    #[cfg(unix)]
    {
        let (alt_rej, frame_null_ok, regs_null_ok) = probe_posix_altstack_and_sigaction_fallbacks();
        check(
            alt_rej && frame_null_ok && regs_null_ok,
            "POSIX sigaltstack rollback and sigaction null fallbacks",
        )?;
    }
    #[cfg(windows)]
    {
        let (stk_ok, fg_ok) = olang_rt::ffi::signals::probe_win32_veh_fallbacks();
        check(
            stk_ok && fg_ok,
            "Win32 VEH stack overflow and fiber guard fallbacks",
        )?;
    }
    Ok(())
}

/// Exercises 3-level nested `2 KiB` fibers inside C callbacks (`fast_c_mc` -> secondary `CStack` -> overflow `CStack`
/// and `run_on_domain_c_stack_slow` exception propagation), `current_domain_fiber_pool_stats`,
/// `is_fault_in_current_domain_fiber_guard` (attached & unattached), `olang_rt_grow_fiber_stack_call` (unattached),
/// and 1-capture initial fiber body execution.
///
/// # Errors
/// Returns [`OlangError`] if any nested C-stack or pool assertion fails.
fn exercise_nested_c_stack_workers_and_pool_queries() -> OlangResult<()> {
    let hv = mk_closure(fn_addr_1(hv_id), 1);
    let hx = mk_closure(fn_addr_1(hx_777), 1);
    let hf = mk_closure(fn_addr_2(hf_return_k), 2);
    let b1 = mk_closure(fn_addr_1(nested_c_stack_level1_body), 1);
    let cl_leaf = call_prim(
        "caml_pin_immortal_const",
        &[mk_closure(fn_addr_1(grown_segment_suspending_leaf), 1)],
    );
    let cl_l1 = call_prim(
        "caml_pin_immortal_const",
        &[mk_closure(fn_addr_1(nested_c_stack_level1_grown), 1)],
    );
    let cl_l2 = call_prim(
        "caml_pin_immortal_const",
        &[mk_closure(fn_addr_1(nested_c_stack_level2_grown), 1)],
    );
    let cl_l3 = call_prim(
        "caml_pin_immortal_const",
        &[mk_closure(fn_addr_1(nested_c_stack_level3_grown), 1)],
    );
    GROWN_SUSPENDING_LEAF_CL.store(cl_leaf, Ordering::Release);
    LEVEL1_GROWN_CL.store(cl_l1, Ordering::Release);
    LEVEL2_GROWN_CL.store(cl_l2, Ordering::Release);
    LEVEL3_GROWN_CL.store(cl_l3, Ordering::Release);

    // Normal 3-level nested fiber-in-C-stack execution (`mode = 0` -> `88`):
    let s_ok = call_prim("caml_alloc_stack", &[hv, hx, hf]);
    let f_ok = call_prim("caml_continuation_use", &[s_ok]);
    check(
        call_prim("%resume", &[f_ok, b1, tag_int(0), tag_int(0)]) == tag_int(88),
        "3-level nested CStack workers (fast -> secondary -> cold_spawn overflow)",
    )?;

    // Exception raised inside `run_on_domain_c_stack_slow` (`mode = 1` -> caught by `hx_777`):
    let s_ex = call_prim("caml_alloc_stack", &[hv, hx, hf]);
    let f_ex = call_prim("caml_continuation_use", &[s_ex]);
    check(
        call_prim("%resume", &[f_ex, b1, tag_int(1), tag_int(0)]) == tag_int(777),
        "exception propagated across run_on_domain_c_stack_slow",
    )?;

    // 1-capture initial fiber body closure (`step.direct_fn1 == None` -> `olang_rt_apply1`):
    let cap_body = mk_closure_with_captures(fn_addr_2(captured_fiber_body), 1, &[tag_int(30)]);
    let s_cap = call_prim("caml_alloc_stack", &[hv, hx, hf]);
    let f_cap = call_prim("caml_continuation_use", &[s_cap]);
    check(
        call_prim("%resume", &[f_cap, cap_body, tag_int(12), tag_int(0)]) == tag_int(42),
        "1-capture initial fiber body closure",
    )?;

    let (f_stats, c_stats) = current_domain_fiber_pool_stats();
    check(
        f_stats.pool_misses >= 1 && c_stats.pool_misses >= 2,
        "fiber and C-stack pool stats",
    )?;

    // Unattached OS thread queries (`is_fault_in_current_domain_fiber_guard` + `olang_rt_grow_fiber_stack_call`):
    // SAFETY: Releasing runtime while spawning an unattached OS thread.
    unsafe { caml_release_runtime_system() };
    let unattached_ok = std::thread::spawn(move || {
        let g = is_fault_in_current_domain_fiber_guard(0x1000);
        // SAFETY: `hv` is a major-heap 0-capture identity closure; unattached thread runs on root stack.
        let r = unsafe { olang_rt_grow_fiber_stack_call(4096, hv, tag_int(19)) };
        !g && r == tag_int(19)
    })
    .join()
    .unwrap_or(false);
    unsafe { caml_acquire_runtime_system() };
    check(
        unattached_ok,
        "unattached guard check and grow_fiber_stack_call",
    )
}

/// Exercises `%reperform` raw fiber tokens & invalid tokens, `%perform`/`%reperform` on the root stack,
/// `0`-arg `null` primitive dispatch, discontinuing unstarted and `%reperform`-chained continuations,
/// and suspending/inspecting/sweeping grown `chained_segments` continuations.
///
/// # Errors
/// Returns [`OlangError`] if any `%reperform` or grown-segment assertion fails.
fn exercise_reperform_raw_tokens_discontinue_and_grown_segments() -> OlangResult<()> {
    let hv = mk_closure(fn_addr_1(hv_id), 1);
    let hx = mk_closure(fn_addr_1(hx_777), 1);
    let hf = mk_closure(fn_addr_2(hf_return_k), 2);
    let rep_tok_cl = call_prim(
        "caml_pin_immortal_const",
        &[mk_closure(fn_addr_1(reperform_given_token_body), 1)],
    );
    REPERFORM_TOK_CL.store(rep_tok_cl, Ordering::Release);

    // 1. `%perform` (both `(0, null)` and `(1, null)` slices!) and `%reperform` on OS root stack -> `Effect.Unhandled`:
    let r_root_perf = catch_caml_exception(|| {
        // SAFETY: Passing `0` args and `null` pointer to `%perform` on root stack.
        let _ = unsafe { olang_rt_stdlib_prim(mk_str("%perform"), 0, ptr::null()) };
        RuntimeValue::UNIT
    });
    let r_root_perf1 = catch_caml_exception(|| {
        // SAFETY: Passing `1` arg with `null` pointer to exercise `cnt > 0 && !arg_ptr.is_null()` false branch.
        let _ = unsafe { olang_rt_stdlib_prim(mk_str("%perform"), 1, ptr::null()) };
        RuntimeValue::UNIT
    });
    let s_for_root_rep = call_prim("caml_alloc_stack", &[hv, hx, hf]);
    let r_root_rep = catch_caml_exception(|| {
        let _ = call_prim("%reperform", &[tag_int(404), s_for_root_rep]);
        RuntimeValue::UNIT
    });
    check(
        matches!(r_root_perf, ArchCatchOutcome::Raised(_))
            && matches!(r_root_perf1, ArchCatchOutcome::Raised(_))
            && matches!(r_root_rep, ArchCatchOutcome::Raised(_)),
        "root %perform and %reperform raise Effect.Unhandled",
    )?;

    // 2. `%reperform` with a valid raw fiber ID (`caml_continuation_use`), plus `Gc.stat` while suspended:
    let inner_s = call_prim("caml_alloc_stack", &[hv, hx, hf]);
    let inner_body_cl = mk_closure(fn_addr_1(inner_effect_body), 1);
    let inner_f = call_prim("caml_continuation_use", &[inner_s]);
    let k_paused = call_prim("%resume", &[inner_f, inner_body_cl, tag_int(0), tag_int(0)]);
    let raw_paused_fid = call_prim("caml_continuation_use", &[k_paused]);
    let outer_s = call_prim("caml_alloc_stack", &[hv, hx, hf]);
    let outer_f = call_prim("caml_continuation_use", &[outer_s]);
    let k_rep_raw = call_prim(
        "%resume",
        &[outer_f, rep_tok_cl, raw_paused_fid, tag_int(0)],
    );
    let _stat_with_rep_chain = call_prim("caml_gc_stat", &[]);
    // Discontinue `k_rep_raw` via `olang_rt_discontinue` to exercise `%reperform` discontinue (`line 3294`)!
    // SAFETY: Discontinuing `k_rep_raw` and an unstarted `caml_alloc_stack` continuation (`line 2273`).
    unsafe {
        let rep_ptr = ptr::without_provenance_mut::<c_void>(
            usize::try_from(k_rep_raw.cast_unsigned()).unwrap_or(0),
        );
        let disc_rep = olang_rt_discontinue(rep_ptr, tag_int(55));
        let unstarted = call_prim("caml_alloc_stack", &[hv, hx, hf]);
        let unstarted_ptr = ptr::without_provenance_mut::<c_void>(
            usize::try_from(unstarted.cast_unsigned()).unwrap_or(0),
        );
        let disc_unstarted = olang_rt_discontinue(unstarted_ptr, tag_int(55));
        check(
            disc_rep == tag_int(777) && disc_unstarted == tag_int(777),
            "discontinue on %reperform chain and unstarted fiber",
        )?;
    }

    for bad_tok in [
        tag_int(0),
        tag_int(1),
        tag_int(2),
        tag_int(999_999),
        k_paused,
    ] {
        let s_bad = call_prim("caml_alloc_stack", &[hv, hx, hf]);
        let f_bad = call_prim("caml_continuation_use", &[s_bad]);
        check(
            call_prim("%resume", &[f_bad, rep_tok_cl, bad_tok, tag_int(0)]) == tag_int(777),
            "invalid %reperform token raised Continuation_already_resumed",
        )?;
    }
    let s_self = call_prim("caml_alloc_stack", &[hv, hx, hf]);
    let f_self = call_prim("caml_continuation_use", &[s_self]);
    let s_par = call_prim("caml_alloc_stack", &[hv, hx, hf]);
    let f_par = call_prim("caml_continuation_use", &[s_par]);
    let par_cl = mk_closure(fn_addr_1(reperform_parent_fid_outer), 1);
    check(
        call_prim("%resume", &[f_self, rep_tok_cl, f_self, tag_int(0)]) == tag_int(777)
            && call_prim("%resume", &[f_par, par_cl, f_par, tag_int(0)]) == tag_int(777),
        "self and active-parent raw fiber IDs rejected by %reperform",
    )?;

    // 3. Suspend inside a grown `chained_segments` fiber, inspect `Gc.stat` + `caml_get_continuation_callstack`,
    // resume one, and drop a second unconsumed grown continuation so `Gc.full_major` sweeps its `chained_segments`!
    let grow_cl = mk_closure(fn_addr_1(grow_then_suspend_outer), 1);
    let sg1 = call_prim("caml_alloc_stack", &[hv, hx, hf]);
    let fg1 = call_prim("caml_continuation_use", &[sg1]);
    let kg1 = call_prim("%resume", &[fg1, grow_cl, tag_int(0), tag_int(0)]);
    let _cs = call_prim("caml_get_continuation_callstack", &[kg1, tag_int(16)]);
    let _st = call_prim("caml_gc_stat", &[]);
    let rg1 = call_prim("caml_continuation_use", &[kg1]);
    check(
        call_prim("%resume", &[rg1, hv, tag_int(99), tag_int(0)]) == tag_int(99),
        "resumed grown chained-segment continuation",
    )?;
    {
        let sg2 = call_prim("caml_alloc_stack", &[hv, hx, hf]);
        let fg2 = call_prim("caml_continuation_use", &[sg2]);
        let _unrooted_grown = call_prim("%resume", &[fg2, grow_cl, tag_int(0), tag_int(0)]);
        let _st2 = call_prim("caml_gc_stat", &[]);
    }
    let _ = call_prim("caml_gc_full_major", &[]);
    Ok(())
}

/// Exercises `Runtime_events` without mmap, `InMemory` `RemoveOnCleanExit`, empty env string parsing, and `dir_end > image.len()`.
///
/// # Errors
/// Returns [`OlangError`] if any in-memory `Runtime_events` assertion fails.
fn exercise_runtime_events_in_memory_and_plain_edges() -> OlangResult<()> {
    let cfg_empty =
        RuntimeEventsEnvConfig::from_lookup_with_default_dir(1111, Path::new("/tmp"), |_| {
            Some(String::new())
        });
    check(
        cfg_empty.startup == EventsStartupPolicy::ManualStart,
        "empty env string -> ManualStart",
    )?;
    let mut plain_hub = RuntimeEventsHub::new(64)?;
    plain_hub.start(10)?;
    plain_hub.record_runtime_phase(
        0,
        20,
        olang_rt::runtime_events::PhaseEdge::Begin,
        RuntimePhase::Minor,
    )?;
    let closed_cur = plain_hub.create_cursor();
    plain_hub.free_cursor(closed_cur);
    check(
        plain_hub
            .read_poll(closed_cur, None, &mut Vec::new())
            .is_err(),
        "closed cursor read_poll rejected",
    )?;
    plain_hub.stop_and_cleanup(30)?;
    plain_hub.stop_and_cleanup(40)?;
    drop(plain_hub);

    let dbl = InMemorySharedMmapDouble::new();
    let mut mem_hub = RuntimeEventsHub::new(64)?;
    mem_hub.configure_mmap(
        EventsMmapBackend::in_memory(dbl),
        RuntimeEventsEnvConfig {
            startup: EventsStartupPolicy::ManualStart,
            directory: Path::new("/v_rm").to_path_buf(),
            preserve: EventsTeardownPolicy::RemoveOnCleanExit,
            pid: 8888,
        },
        10,
    )?;
    mem_hub.start(15)?;
    mem_hub.stop_and_cleanup(25)?;

    let mut short_dir = vec![0_u8; 128];
    for (d, s) in short_dir
        .iter_mut()
        .zip(EVENTS_MMAP_FILE_MAGIC.to_le_bytes())
    {
        *d = s;
    }
    for (d, s) in short_dir.iter_mut().skip(8).zip(4_u64.to_le_bytes()) {
        *d = s;
    }
    for (d, s) in short_dir.iter_mut().skip(16).zip(64_u64.to_le_bytes()) {
        *d = s;
    }
    check(
        decode_mmap_events_views(&short_dir).is_err(),
        "dir_end > image.len() rejected",
    )
}

/// Exercises `Posix` `RemoveOnCleanExit` + `Drop` and corrupted external `<pid>.events` rejection.
///
/// # Errors
/// Returns [`OlangError`] if any host mmap `Runtime_events` assertion fails.
fn exercise_runtime_events_remove_on_exit_and_drop() -> OlangResult<()> {
    exercise_runtime_events_in_memory_and_plain_edges()?;
    let tmp_dir = std::env::temp_dir().join(format!("olang_ev_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let mut host_hub = RuntimeEventsHub::new(64)?;
    host_hub.ensure_host_mmap_configured();
    check(
        host_hub
            .mmap_backend()
            .map(EventsMmapBackend::active_region_count)
            == Some(0),
        "host active_region_count == 0 before start",
    )?;
    host_hub.configure_mmap(
        EventsMmapBackend::host_default(),
        RuntimeEventsEnvConfig {
            startup: EventsStartupPolicy::AutoStartOnInit,
            directory: tmp_dir.clone(),
            preserve: EventsTeardownPolicy::RemoveOnCleanExit,
            pid: 9901,
        },
        50,
    )?;
    let _ext = host_hub.create_external_cursor(&tmp_dir, 9901)?;
    let mut consumer_only_hub = RuntimeEventsHub::new(64)?;
    let _ext2 = consumer_only_hub.create_external_cursor(&tmp_dir, 9901)?;
    consumer_only_hub.stop_and_cleanup(55)?;
    drop(host_hub);
    check(
        !tmp_dir.join("9901.events").exists(),
        "Drop unlinked 9901.events on RemoveOnCleanExit",
    )?;

    // Write corrupted `9902.events` and verify `create_external_cursor` fails and unmaps cleanly:
    let bad_path = tmp_dir.join("9902.events");
    check(
        std::fs::write(&bad_path, [0xAA_u8; 128]).is_ok(),
        "wrote corrupted 9902.events",
    )?;
    let mut host_hub2 = RuntimeEventsHub::new(64)?;
    host_hub2.configure_mmap(
        EventsMmapBackend::host_default(),
        RuntimeEventsEnvConfig {
            startup: EventsStartupPolicy::AutoStartOnInit,
            directory: tmp_dir.clone(),
            preserve: EventsTeardownPolicy::RemoveOnCleanExit,
            pid: 9903,
        },
        60,
    )?;
    check(
        host_hub2.create_external_cursor(&tmp_dir, 9902).is_err(),
        "corrupted external <pid>.events rejected and unmapped",
    )?;
    host_hub2.stop_and_cleanup(70)?;
    let _ = std::fs::remove_file(&bad_path);
    let _ = std::fs::remove_dir_all(&tmp_dir);
    Ok(())
}

/// Runs the complete Phase 2B certification suite sequentially on one primary domain.
///
/// # Errors
/// Returns [`OlangError`] if any sub-suite fails.
#[test]
fn phase2b_fibers_signals_and_mmap_runtime_events_certified() -> OlangResult<()> {
    test_phase2b_fibers_chaining_migration_and_gc_sweep()?;
    test_phase2b_hardware_stack_overflow_and_atomic_signals()?;
    test_phase2b_nested_c_stacks_chained_segments_and_edge_cases()?;
    test_phase2b_mmap_runtime_events_and_live_gc_telemetry()
}
