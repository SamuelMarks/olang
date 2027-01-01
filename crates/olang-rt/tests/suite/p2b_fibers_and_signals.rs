// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Phase 2B dynamic `2 KiB` fibers, `%reperform` cross-domain migration, `PROT_NONE` `Stack_overflow`, and signals.
//!
//! SPEC: Phase 2B (`TODO_PLAN.md` §6.1–6.3)

use olang_error::{OlangError, OlangResult};
use olang_ports::mmap::InMemorySharedMmapDouble;
use olang_rt::arch::ArchCatchOutcome;
use olang_rt::domain::{CamlDomainState, DomainId};
use olang_rt::ffi::runtime_ops::{
    caml_runtime_events_path, caml_runtime_events_start, caml_runtime_events_user_write,
    olang_rt_alloc_stack, olang_rt_perform, olang_rt_resume, olang_rt_runstack,
};
use olang_rt::ffi::signals::{
    caml_process_pending_signals, caml_record_signal, classify_stack_guard_fault,
    current_domain_alt_signal_stack_bytes, ensure_hardware_stack_overflow_handler_installed,
    pending_signal_count_for_os_sig, record_os_signal_from_trampoline,
};
use olang_rt::ffi::{
    caml_acquire_runtime_system, caml_alloc_initialized_string, caml_alloc_shr, caml_alloc_small,
    caml_c_thread_register, caml_c_thread_unregister, caml_domain_state_ptr,
    caml_register_global_root, caml_release_runtime_system, caml_remove_global_root,
    catch_caml_exception, from_c_val, program_entry::olang_rt_stdlib_prim, to_c_val,
};
use olang_rt::fiber::{DYNAMIC_2KIB_FIBER_BYTES, SuspendedFiber};
use olang_rt::runtime_events::{
    EVENTS_MMAP_FILE_MAGIC, EVENTS_MMAP_HEADER_BYTES, EventsMmapBackend, EventsStartupPolicy,
    EventsTeardownPolicy, LifecycleKind, RuntimeCounter, RuntimeEventsEnvConfig, RuntimeEventsHub,
    RuntimePhase, decode_mmap_events_views, events_path_for_dir_and_pid,
    is_runtime_events_active_fast,
};
use olang_rt::value::RuntimeValue;
use olang_types::ocaml_abi::BlockTag;
use std::ffi::c_void;
use std::path::Path;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};

/// Diverging abort callback used to test [`olang_rt::arch::HostFiberArchPort::switch_stacks_or_abort`] self-switch rejection.
///
/// # Arguments
/// * `_err` - Diagnostic [`OlangError`].
pub(super) fn abort_host_switch_via_raise(_err: &OlangError) -> ! {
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
pub(super) const extern "C" fn fast_fn_6(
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
pub(super) const extern "C" fn fast_fn_7(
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
pub(super) static BURST_SIG_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Countdown triggering an OCaml exception on a chosen signal delivery iteration.
pub(super) static RAISE_ON_CALL_INDEX: AtomicUsize = AtomicUsize::new(0);

/// Checks `cond`, returning [`OlangError::RuntimeFault`] with `msg` when `false`.
///
/// # Arguments
/// * `cond` - Boolean invariant to verify.
/// * `msg` - Diagnostic message on failure.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] when `!cond`.
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
pub(super) const fn tag_int(n: i64) -> i64 {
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
pub(super) fn call_prim(name: &str, args: &[i64]) -> i64 {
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
pub(super) fn mk_str(s: &str) -> i64 {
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
pub(super) fn mk_closure(code_addr: usize, arity: u64) -> i64 {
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
pub(super) fn fn_addr_1(f: extern "C" fn(*mut CamlDomainState, i64) -> i64) -> usize {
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
pub(super) fn fn_addr_2(f: extern "C" fn(*mut CamlDomainState, i64, i64) -> i64) -> usize {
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
pub(super) const extern "C" fn hv_id(_ds: *mut CamlDomainState, v: i64) -> i64 {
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
pub(super) const extern "C" fn hx_777(_ds: *mut CamlDomainState, _exn: i64) -> i64 {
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
pub(super) const extern "C" fn hf_return_k(_ds: *mut CamlDomainState, _eff: i64, k: i64) -> i64 {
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
pub(super) extern "C" fn hf_reperform(_ds: *mut CamlDomainState, eff: i64, k: i64) -> i64 {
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
pub(super) extern "C" fn inner_effect_body(ds: *mut CamlDomainState, _arg: i64) -> i64 {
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
pub(super) extern "C" fn deliberate_hw_guard_page_overflow(
    ds: *mut CamlDomainState,
    depth: i64,
) -> i64 {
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
pub(super) extern "C" fn burst_signal_cb(_ds: *mut CamlDomainState, _sig_arg: i64) -> i64 {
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
pub(super) fn test_phase2b_fibers_chaining_migration_and_gc_sweep() -> OlangResult<()> {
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
pub(super) static NESTED_FIBER_ARGS: MutexPairSlot = MutexPairSlot::new();

/// Lock-free atomic pair slot for test fiber entry arguments.
pub(super) struct MutexPairSlot {
    /// Target inner fiber ID.
    pub(super) fid: AtomicI64,
    /// Target body closure word.
    pub(super) body: AtomicI64,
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
pub(super) extern "C" fn nested_resume_entry(_ds: *mut CamlDomainState, _arg: i64) -> i64 {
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
pub(super) fn build_nested_resume_thunk(inner_fid: i64, body_cl: i64) -> i64 {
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
pub(super) fn set_gc_stack_limit_words(gc_ctrl_blk: i64, limit_words: i64) -> OlangResult<()> {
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
pub(super) fn test_phase2b_hardware_stack_overflow_and_atomic_signals() -> OlangResult<()> {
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
pub(super) fn exercise_single_domain_signal_interrupt_routing() {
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
pub(super) fn test_phase2b_mmap_runtime_events_and_live_gc_telemetry() -> OlangResult<()> {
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
pub(super) fn exercise_in_memory_mmap_hub_and_adversarial_images() -> OlangResult<()> {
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
pub(super) fn verify_adversarial_mmap_event_headers() -> OlangResult<()> {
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
pub(super) fn exercise_live_ffi_gc_and_domain_telemetry() -> OlangResult<()> {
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
    super::p2b_mmap_events_and_nested_c_stacks::verify_external_and_local_ffi_cursors(&path_utf8)
}

/// Unary `EffDispatchMode::TuplePair` effect handler extracting `k` (`Field(pair, 1)`) and
/// resuming it immediately with `eff + 100`.
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
/// * `pair` - 2-tuple `(eff, k)` allocated by `alloc_effect_tuple_pair`.
///
/// # Returns
/// Result of resuming `k` with `eff + 100`.
extern "C" fn hf_tuple_resume_add100(_ds: *mut CamlDomainState, pair: i64) -> i64 {
    let rv = RuntimeValue::from_raw(pair.cast_unsigned());
    // SAFETY: `pair` is a live 2-field major-heap tuple `(eff, k)` allocated by `alloc_effect_tuple_pair`.
    let (eff, k_bits) = unsafe {
        (
            rv.read_field(0).map_or(1, RuntimeValue::raw).cast_signed(),
            rv.read_field(1).map_or(1, RuntimeValue::raw),
        )
    };
    let k_ptr = ptr::with_exposed_provenance_mut::<c_void>(usize::try_from(k_bits).unwrap_or(0));
    let id_cl = mk_closure(fn_addr_1(hv_id), 1);
    let resumed_val = tag_int((eff >> 1).saturating_add(100));
    // SAFETY: Resuming single-shot continuation `k_ptr` with identity thunk and `eff + 100`.
    unsafe { olang_rt_resume(k_ptr, id_cl, resumed_val) }
}

/// Fiber body performing `tag_int(23)` once and adding `5` to the resumed value.
///
/// # Arguments
/// * `ds` - Active `*mut CamlDomainState`.
/// * `arg` - Initial argument passed to `runstack`.
///
/// # Returns
/// Tagged `(resumed_val + (arg >> 1) + 5)`.
extern "C" fn body_perform_23(ds: *mut CamlDomainState, arg: i64) -> i64 {
    // SAFETY: Yielding to enclosing effect handler on active child fiber stack.
    let got = unsafe { olang_rt_perform(ds.cast::<c_void>(), tag_int(23)) };
    tag_int((got >> 1).saturating_add(arg >> 1).saturating_add(5))
}

/// Fiber body allocating a young 2-word extensible-variant-like effect payload `[Val_int(9), arg]`
/// in the child fiber's minor nursery right before `olang_rt_perform`.
///
/// # Arguments
/// * `ds` - Active `*mut CamlDomainState`.
/// * `arg` - Tagged integer step payload stored in field 1 of the young effect block.
///
/// # Returns
/// Tagged `(resumed_val + 5)`.
extern "C" fn body_perform_young_box(ds: *mut CamlDomainState, arg: i64) -> i64 {
    // SAFETY: Allocating a 2-word young block in the active domain nursery and yielding it to `TuplePair` `effc`.
    let young_eff = unsafe {
        let blk = caml_alloc_small(2, 0);
        let rv = from_c_val(blk);
        let ptr = rv.as_block_ptr().unwrap_or(ptr::null_mut());
        ptr.write(tag_int(9).cast_unsigned());
        ptr.add(1).write(arg.cast_unsigned());
        rv.raw().cast_signed()
    };
    // SAFETY: Yielding young block `young_eff` on the active child fiber stack.
    let got = unsafe { olang_rt_perform(ds.cast::<c_void>(), young_eff) };
    tag_int((got >> 1).saturating_add(5))
}

/// Unary `EffDispatchMode::TuplePair` handler unboxing a young 2-word effect block from `Field(pair, 0)`
/// after forcing minor nursery churn and resuming `Field(pair, 1)` with `payload + 100`.
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
/// * `pair` - 2-tuple `(young_eff, k)` allocated in `MajorHeap` by `alloc_effect_tuple_pair`.
///
/// # Returns
/// Result of resuming `k` with `(Field(young_eff, 1) >> 1) + 100`.
extern "C" fn hf_tuple_unbox_young_resume_add100(_ds: *mut CamlDomainState, pair: i64) -> i64 {
    let mut rooted_pair = to_c_val(RuntimeValue::from_raw(pair.cast_unsigned()));
    // SAFETY: Registering `rooted_pair` across a forced minor collection before reading `Field(pair, 0)`
    // so any unrecorded young `eff` inside `pair` would be overwritten if `alloc_effect_tuple_pair`
    // failed to register `&pair[0]` via `caml_initialize`.
    let (step_tagged, k_bits) = unsafe {
        caml_register_global_root(&raw mut rooted_pair);
        let _ = call_prim("caml_gc_minor", &[]);
        let _ = caml_alloc_small(4, 0);
        let pair_rv = from_c_val(rooted_pair);
        caml_remove_global_root(&raw mut rooted_pair);
        let eff_rv = pair_rv.read_field(0).unwrap_or(RuntimeValue::UNIT);
        let step_word = eff_rv
            .read_field(1)
            .map_or(1, RuntimeValue::raw)
            .cast_signed();
        let k_word = pair_rv.read_field(1).map_or(1, RuntimeValue::raw);
        (step_word, k_word)
    };
    let k_ptr = ptr::with_exposed_provenance_mut::<c_void>(usize::try_from(k_bits).unwrap_or(0));
    let id_cl = mk_closure(fn_addr_1(hv_id), 1);
    let resumed_val = tag_int((step_tagged >> 1).saturating_add(100));
    // SAFETY: Resuming single-shot continuation `k_ptr` with `step + 100`.
    unsafe { olang_rt_resume(k_ptr, id_cl, resumed_val) }
}

/// Verifies multi-domain STW `Gc.full_major` racing against `create_fiber_continuation`,
/// `dispatch_parent_yield_event` (`TwoArgs` and `TuplePair`), and Yuasa SATB mark-termination
/// continuation survival (`drain_all_domain_mark_stacks_at_stw`).
///
/// # Errors
/// Returns [`OlangError`] if any continuation is spuriously swept as `Continuation_already_resumed`.
fn verify_multidomain_stw_continuation_table_and_satb_survival() -> OlangResult<()> {
    // 1. Yuasa SATB mark-termination survival: mask `k_satb` off the stack, shade it onto
    //    `dom.mark_stack` during `MajorGcPhase::Marking`, finish mark-termination + sweep, and resume.
    let _ = call_prim("caml_gc_full_major", &[]);
    let mut pad_blocks = Vec::with_capacity(64);
    for idx in 0..64_i64 {
        // SAFETY: Allocating 1-word blocks so Mark-Init retains gray work after a 1-unit slice.
        let b = unsafe { caml_alloc_shr(1, 0) };
        let mut root_word = to_c_val(RuntimeValue::from_raw(b.cast_unsigned()));
        let _ = idx;
        pad_blocks.push(root_word);
        let _ = &mut root_word;
    }
    let id_cl = mk_closure(fn_addr_1(hv_id), 1);
    let ret_k_cl = mk_closure(fn_addr_2(hf_return_k), 2);
    let body_cl = mk_closure(fn_addr_1(body_perform_23), 1);
    let init_k = call_prim("caml_alloc_stack", &[id_cl, id_cl, ret_k_cl]);
    let k_satb = call_prim("%resume", &[init_k, body_cl, tag_int(10)]);
    let mask: u64 = 0x5A5A_5A5A_5A5A_5A5A;
    let k_xored = core::hint::black_box(k_satb.cast_unsigned() ^ mask);
    let _ = call_prim("caml_gc_major_slice", &[tag_int(1)]);
    // SAFETY: Shading the unmasked `Cont_tag` block onto the active domain's Yuasa SATB mark stack.
    unsafe {
        olang_rt::ffi::olang_rt_shade_old_if_marking((k_xored ^ mask).cast_signed());
    }
    let _ = call_prim("caml_gc_major_slice", &[tag_int(200_000)]);
    let k_restored = (k_xored ^ mask).cast_signed();
    let satb_res = call_prim("%resume", &[k_restored, id_cl, tag_int(40)]);
    let _ = core::hint::black_box(&pad_blocks);
    check(
        satb_res == tag_int(55),
        "SATB-captured Cont_tag survived incremental mark-termination and resumed cleanly",
    )?;

    // 1b. Single-domain `TuplePair` with a young effect block across minor GC inside `effc`:
    let single_young_ok = unsafe {
        let hv = mk_closure(fn_addr_1(hv_id), 1);
        let hx = mk_closure(fn_addr_1(hx_777), 1);
        let hf_y = mk_closure(fn_addr_1(hf_tuple_unbox_young_resume_add100), 1);
        let body_y = mk_closure(fn_addr_1(body_perform_young_box), 1);
        let stack_y = olang_rt_alloc_stack(hv, hx, hf_y);
        olang_rt_runstack(stack_y, body_y, tag_int(37)) == tag_int(142)
    };
    check(
        single_young_ok,
        "single-domain TuplePair promoted young effect payload in MajorHeap pair via caml_initialize",
    )?;

    // 2. Concurrent multi-domain STW `Gc.full_major` vs `olang_rt_alloc_stack` + `olang_rt_runstack` (`TuplePair`).
    // SAFETY: Releasing current domain's runtime lock sense while spawning a concurrent GC-and-effect worker domain.
    let worker_ok = unsafe {
        caml_release_runtime_system();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_peer = Arc::clone(&stop);
        let gc_peer = std::thread::spawn(move || {
            let _ = caml_c_thread_register();
            caml_acquire_runtime_system();
            while !stop_peer.load(Ordering::Acquire) {
                let _ = call_prim("caml_gc_full_major", &[]);
            }
            caml_release_runtime_system();
            let _ = caml_c_thread_unregister();
        });
        caml_acquire_runtime_system();
        let mut all_ok = true;
        for iter in 0..24_i64 {
            let hv = mk_closure(fn_addr_1(hv_id), 1);
            let hx = mk_closure(fn_addr_1(hx_777), 1);
            let hf = mk_closure(fn_addr_1(hf_tuple_resume_add100), 1);
            let body = mk_closure(fn_addr_1(body_perform_23), 1);
            let stack_k = olang_rt_alloc_stack(hv, hx, hf);
            let out = olang_rt_runstack(stack_k, body, tag_int(iter));
            let hv2 = mk_closure(fn_addr_1(hv_id), 1);
            let hx2 = mk_closure(fn_addr_1(hx_777), 1);
            let hf_y = mk_closure(fn_addr_1(hf_tuple_unbox_young_resume_add100), 1);
            let body_y = mk_closure(fn_addr_1(body_perform_young_box), 1);
            let stack_y = olang_rt_alloc_stack(hv2, hx2, hf_y);
            let out_y = olang_rt_runstack(stack_y, body_y, tag_int(iter));
            all_ok &= out == tag_int(128_i64.saturating_add(iter))
                && out_y == tag_int(105_i64.saturating_add(iter));
        }
        stop.store(true, Ordering::Release);
        caml_release_runtime_system();
        let _ = gc_peer.join();
        caml_acquire_runtime_system();
        all_ok
    };
    check(
        worker_ok,
        "concurrent multi-domain STW full_major + EffDispatchMode::TuplePair effects succeeded",
    )
}

/// Records the first `effc` stack frame address observed during [`verify_constant_stack_tail_bounce_and_non_tail_resume`].
static TAIL_BOUNCE_FIRST_SP: AtomicUsize = AtomicUsize::new(0);

/// Records the most recent `effc` stack frame address observed during [`verify_constant_stack_tail_bounce_and_non_tail_resume`].
static TAIL_BOUNCE_LAST_SP: AtomicUsize = AtomicUsize::new(0);

/// Fiber body performing `rounds` (`arg` untagged) cooperative yields and returning the sum of resumed values.
///
/// # Arguments
/// * `ds` - Active `*mut CamlDomainState`.
/// * `rounds_tagged` - Tagged iteration count.
///
/// # Returns
/// Tagged sum of resumed integer payloads.
extern "C" fn body_yield_n_rounds(ds: *mut CamlDomainState, rounds_tagged: i64) -> i64 {
    let rounds = rounds_tagged >> 1;
    let mut acc: i64 = 0;
    for step in 1..=rounds {
        // SAFETY: Yielding `tag_int(step)` on the active child fiber stack.
        let resumed = unsafe { olang_rt_perform(ds.cast::<c_void>(), tag_int(step)) };
        acc = acc.saturating_add(resumed >> 1);
    }
    tag_int(acc)
}

/// Tail-resumptive `TuplePair` `effc` recording its native stack address and tail-bouncing `olang_rt_resume`.
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
/// * `pair` - `(eff, k)` tuple word.
///
/// # Returns
/// Bounced `Val_unit` unwound immediately to `drive_fiber_step_on_active_segment`.
extern "C" fn hf_tail_bounce_stack_probe(_ds: *mut CamlDomainState, pair: i64) -> i64 {
    let sp_marker: u64 = 0;
    let sp_now = (&raw const sp_marker).addr();
    let _ = TAIL_BOUNCE_FIRST_SP.compare_exchange(0, sp_now, Ordering::SeqCst, Ordering::SeqCst);
    TAIL_BOUNCE_LAST_SP.store(sp_now, Ordering::SeqCst);
    let rv = RuntimeValue::from_raw(pair.cast_unsigned());
    // SAFETY: `pair` is a live 2-field `(eff, k)` tuple allocated by `alloc_effect_tuple_pair`.
    let (eff, k_bits) = unsafe {
        (
            rv.read_field(0).map_or(1, RuntimeValue::raw).cast_signed(),
            rv.read_field(1).map_or(1, RuntimeValue::raw),
        )
    };
    let k_ptr = ptr::with_exposed_provenance_mut::<c_void>(usize::try_from(k_bits).unwrap_or(0));
    // SAFETY: Tail-resuming `k_ptr` with direct `Val_unit` step function while `fiber_tail_elig == 1`.
    unsafe { olang_rt_resume(k_ptr, 1, eff) }
}

/// Non-tail `TuplePair` `effc` clearing `fiber_tail_elig` before `olang_rt_resume` and doubling the result.
///
/// # Arguments
/// * `ds` - Active `*mut CamlDomainState`.
/// * `pair` - `(eff, k)` tuple word.
///
/// # Returns
/// Doubled handler answer after synchronous child fiber completion.
extern "C" fn hf_non_tail_resume_mul2(ds: *mut CamlDomainState, pair: i64) -> i64 {
    let rv = RuntimeValue::from_raw(pair.cast_unsigned());
    // SAFETY: `pair` is a live 2-field `(eff, k)` tuple allocated by `alloc_effect_tuple_pair`.
    let (eff, k_bits) = unsafe {
        (
            rv.read_field(0).map_or(1, RuntimeValue::raw).cast_signed(),
            rv.read_field(1).map_or(1, RuntimeValue::raw),
        )
    };
    let k_ptr = ptr::with_exposed_provenance_mut::<c_void>(usize::try_from(k_bits).unwrap_or(0));
    let resumed_val = tag_int((eff >> 1).saturating_add(100));
    // SAFETY: Clearing `fiber_tail_elig` around non-tail `olang_rt_resume` matching `olang-lower-oml`.
    let sub = unsafe {
        let prev = core::mem::replace(&mut (*ds).fiber_tail_elig, 0);
        let r = olang_rt_resume(k_ptr, 1, resumed_val);
        (*caml_domain_state_ptr().cast::<CamlDomainState>()).fiber_tail_elig = prev;
        r
    };
    tag_int((sub >> 1).saturating_mul(2))
}

/// Verifies $O(1)$ constant stack depth across `2,500` tail-bounced fiber resumptions and
/// synchronous return preservation on non-tail `fiber_tail_elig == 0` resumptions.
///
/// # Errors
/// Returns [`OlangError`] if stack depth grows across tail resumptions or non-tail arithmetic fails.
fn verify_constant_stack_tail_bounce_and_non_tail_resume() -> OlangResult<()> {
    TAIL_BOUNCE_FIRST_SP.store(0, Ordering::SeqCst);
    TAIL_BOUNCE_LAST_SP.store(0, Ordering::SeqCst);
    // SAFETY: Allocating and running tail-bounced and non-tail fiber handlers on the active domain.
    let (tail_sum, non_tail_out) = unsafe {
        let hv = mk_closure(fn_addr_1(hv_id), 1);
        let hx = mk_closure(fn_addr_1(hx_777), 1);
        let hf_tail = mk_closure(fn_addr_1(hf_tail_bounce_stack_probe), 1);
        let body_loop = mk_closure(fn_addr_1(body_yield_n_rounds), 1);
        let k_tail = olang_rt_alloc_stack(hv, hx, hf_tail);
        let s_out = olang_rt_runstack(k_tail, body_loop, tag_int(2_500));

        let hf_nt = mk_closure(fn_addr_1(hf_non_tail_resume_mul2), 1);
        let body_one = mk_closure(fn_addr_1(body_perform_23), 1);
        let k_nt = olang_rt_alloc_stack(hv, hx, hf_nt);
        let nt_out = olang_rt_runstack(k_nt, body_one, tag_int(7));
        (s_out, nt_out)
    };
    let first_sp = TAIL_BOUNCE_FIRST_SP.load(Ordering::SeqCst);
    let last_sp = TAIL_BOUNCE_LAST_SP.load(Ordering::SeqCst);
    check(
        first_sp != 0
            && first_sp == last_sp
            && tail_sum == tag_int(3_126_250)
            && non_tail_out == tag_int(270),
        "tail-bounced resumptions execute at constant stack address while non-tail resumptions return synchronously",
    )
}

/// Executes all `p2b_fibers_and_signals` test stages sequentially on the active test thread.
///
/// # Errors
/// Returns [`OlangError`] if any sub-test fails.
pub(super) fn run_p2b_fibers_and_signals_suite() -> OlangResult<()> {
    test_phase2b_fibers_chaining_migration_and_gc_sweep()?;
    test_phase2b_hardware_stack_overflow_and_atomic_signals()?;
    verify_multidomain_stw_continuation_table_and_satb_survival()?;
    verify_constant_stack_tail_bounce_and_non_tail_resume()
}
