// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: specs/09-stdlib-and-system-libraries.md#systhreads
//! 100% function, line, and branch coverage suite for Phase 3A domain-multiplexed
//! `olang_rt::ffi::systhreads` and `getprotobynumber`/`getservbyport` in `olang_rt::ffi::unix_ext`.

use std::ffi::c_char;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::time::Duration;

use olang_error::{OlangError, OlangResult};
use olang_rt::{
    arch::ArchCatchOutcome,
    domain::{AbiPtr64, CamlDomainState, CamlRootsBlock},
    ffi::{
        caml_acquire_runtime_system, caml_alloc_initialized_string, caml_alloc_shr,
        caml_local_roots_ptr, caml_release_runtime_system, catch_caml_exception, from_c_val,
        program_entry::olang_rt_stdlib_prim, write_block_words_unchecked,
    },
    ports::{DomainThreadingSupport, set_domain_threading_override},
    value::RuntimeValue,
};

/// Synchronizes child systhread entry into its blocking section with an active `CamlRootsBlock`.
static CHILD_ENTERED_BLOCKING: AtomicBool = AtomicBool::new(false);

/// Releases the suspended child systhread after Minor and Major GC root scans complete.
static RELEASE_BLOCKED_CHILD: AtomicBool = AtomicBool::new(false);

/// Counts cooperative ping-pong turns across multiplexed sibling systhreads.
static YIELD_PING_PONG_STEPS: AtomicI64 = AtomicI64::new(0);

/// Signals that the second sibling systhread has queued onto `turn_cv`.
static YIELD_PEER_QUEUED: AtomicBool = AtomicBool::new(false);

/// Signals that the slow-join child systhread may terminate once `Thread.join` is waiting.
static ALLOW_JOIN_CHILD_EXIT: AtomicBool = AtomicBool::new(false);

/// Encodes `n` as a signed 63-bit OCaml immediate integer (`Val_int(n)`).
///
/// # Arguments
/// * `n` - Integer value.
///
/// # Returns
/// Tagged 63-bit word.
const fn ti(n: i64) -> i64 {
    RuntimeValue::from_i64_wrapping(n).raw().cast_signed()
}

/// Non-panicking boolean check helper returning [`OlangResult`].
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure reason.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] when `!cond`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "phase3a_systhreads_and_netdb_coverage",
            reason: msg.to_owned(),
        })
    }
}

/// Verifies that `f` raises an OCaml exception caught by [`catch_caml_exception`].
///
/// # Arguments
/// * `msg` - Failure message if `f` returns normally.
/// * `f` - Closure expected to raise.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `f` does not raise.
fn check_raises<T>(msg: &str, f: impl FnOnce() -> T) -> OlangResult<()> {
    let mut slot = Some(f);
    let outcome = catch_caml_exception(|| {
        if let Some(cb) = slot.take() {
            let _ = cb();
        }
        RuntimeValue::UNIT
    });
    check(matches!(outcome, ArchCatchOutcome::Raised(_)), msg)
}

/// Allocates a major-heap OCaml `String_tag` block from `s`.
///
/// # Arguments
/// * `s` - UTF-8 string slice.
///
/// # Returns
/// Raw signed `i64` `RuntimeValue` bits.
fn mk_str(s: &str) -> i64 {
    let len_u64 = u64::try_from(s.len()).unwrap_or(0);
    // SAFETY: `s.as_ptr()` points to `s.len()` valid bytes.
    from_c_val(unsafe { caml_alloc_initialized_string(len_u64, s.as_ptr().cast::<c_char>()) })
        .raw()
        .cast_signed()
}

/// Dispatches `prim` through [`olang_rt_stdlib_prim`].
///
/// # Arguments
/// * `prim` - Runtime primitive symbol.
/// * `params` - Raw signed OCaml argument words.
///
/// # Returns
/// Raw signed OCaml result word.
fn call_prim(prim: &str, params: &[i64]) -> i64 {
    olang_rt::ffi::program_entry::olang_rt_enable_all_subsystems();
    let name_bits = mk_str(prim);
    let len = i64::try_from(params.len()).unwrap_or(0);
    let ptr = if params.is_empty() {
        ptr::null()
    } else {
        params.as_ptr()
    };
    // SAFETY: `name_bits` is a valid OCaml string and `ptr` references `len` words.
    unsafe { olang_rt_stdlib_prim(name_bits, len, ptr) }
}

/// Builds a 1-arg `Closure_tag` (`247`) block in the major heap.
///
/// # Arguments
/// * `code` - Unary C ABI closure function pointer.
///
/// # Returns
/// Raw signed `i64` closure bits.
fn mk_closure1(code: extern "C" fn(*mut CamlDomainState, i64) -> i64) -> i64 {
    // SAFETY: Allocating a 2-word `Closure_tag` block in `MajorHeap`.
    let blk = from_c_val(unsafe { caml_alloc_shr(2, 247) });
    // SAFETY: Thin `extern "C" fn` pointer and `usize` have identical 8-byte representation on 64-bit targets.
    let addr = unsafe { ptr::from_ref(&code).cast::<usize>().read() };
    let code_u64 = u64::try_from(addr).unwrap_or(0);
    // SAFETY: Writing `[code_ptr, Val_long(arity = 1)]`.
    unsafe { write_block_words_unchecked(blk, &[code_u64, 3]) };
    blk.raw().cast_signed()
}

/// Child systhread body that installs a live `CamlRootsBlock` chain, enters a blocking section,
/// waits for Minor/Major GC scans, and then resumes cleanly.
///
/// # Arguments
/// * `_ds` - Calling domain state pointer.
/// * `_arg` - OCaml `unit` argument.
///
/// # Returns
/// OCaml `unit` immediate word.
extern "C" fn child_blocking_with_local_roots(_ds: *mut CamlDomainState, _arg: i64) -> i64 {
    let mut rooted_val: u64 = mk_str("systhread_rooted_string").cast_unsigned();
    let slot_ptr: *mut u64 = &raw mut rooted_val;
    // SAFETY: Reading and linking into the current domain's `local_roots` head while holding the domain lock.
    let roots_head = unsafe { caml_local_roots_ptr() };
    let prev_head = unsafe { *roots_head };
    let mut frame = CamlRootsBlock {
        next: prev_head,
        ntables: 1,
        nitems: 1,
        tables: [
            AbiPtr64::from_mut_ptr(slot_ptr),
            AbiPtr64::null(),
            AbiPtr64::null(),
            AbiPtr64::null(),
            AbiPtr64::null(),
        ],
    };
    unsafe {
        *roots_head = AbiPtr64::from_mut_ptr(&raw mut frame);
        caml_release_runtime_system();
    }
    CHILD_ENTERED_BLOCKING.store(true, Ordering::SeqCst);
    while !RELEASE_BLOCKED_CHILD.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(1));
    }
    // SAFETY: Re-acquiring multiplexed domain lock and unlinking `frame` before stack frame exit.
    unsafe {
        caml_acquire_runtime_system();
        let restored_head = caml_local_roots_ptr();
        *restored_head = prev_head;
    }
    ti(0)
}

/// Child systhread body that installs its own inline `ActiveExnTrap` across cooperative `caml_thread_yield` turns.
///
/// # Arguments
/// * `ds` - Calling domain state pointer.
/// * `_arg` - OCaml `unit` argument.
///
/// # Returns
/// OCaml `unit` immediate word.
extern "C" fn child_yield_worker(ds: *mut CamlDomainState, _arg: i64) -> i64 {
    YIELD_PEER_QUEUED.store(true, Ordering::SeqCst);
    // SAFETY: Pushing and releasing an inline `ActiveExnTrap` across cooperative `caml_thread_yield` switches
    // verifies per-systhread `CamlDomainState::exn_handler` isolation.
    let trap_mc = unsafe { olang_rt::ffi::runtime_ops::olang_rt_push_inline_exn_trap(ds) };
    for _ in 0..3 {
        let _ = call_prim("caml_thread_yield", &[]);
        let _ = YIELD_PING_PONG_STEPS.fetch_add(1, Ordering::SeqCst);
    }
    let trap_tok = i64::try_from(trap_mc.expose_provenance()).unwrap_or(0);
    // SAFETY: Releasing the exact inline trap pushed above on normal exit.
    unsafe { olang_rt::ffi::runtime_ops::olang_rt_release_inline_exn_trap(ds, trap_tok) };
    ti(0)
}

/// Child systhread body that blocks outside the runtime lock so `Thread.join` exercises `join_cv.wait`.
///
/// # Arguments
/// * `_ds` - Calling domain state pointer.
/// * `_arg` - OCaml `unit` argument.
///
/// # Returns
/// OCaml `unit` immediate word.
extern "C" fn child_slow_exit_worker(_ds: *mut CamlDomainState, _arg: i64) -> i64 {
    // SAFETY: Release runtime lock while sleeping so parent can enter `join_cv.wait`.
    unsafe { caml_release_runtime_system() };
    std::thread::sleep(Duration::from_millis(25));
    while !ALLOW_JOIN_CHILD_EXIT.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(1));
    }
    // SAFETY: Re-acquire runtime lock before returning to `run_multiplexed_systhread_body`.
    unsafe { caml_acquire_runtime_system() };
    ti(0)
}

/// Verifies unbound `yield`/blocking-section/GC branches on a fresh secondary domain (`dom_id != 0`)
/// before and after `caml_thread_initialize`, including STW GC while all systhreads on a domain are blocked.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_unbound_and_child_domain_systhread_branches() -> OlangResult<()> {
    let domain_all_blocked = std::sync::Arc::new(AtomicBool::new(false));
    let domain_resume = std::sync::Arc::new(AtomicBool::new(false));
    let blocked_flag = std::sync::Arc::clone(&domain_all_blocked);
    let resume_flag = std::sync::Arc::clone(&domain_resume);

    let worker = std::thread::spawn(move || -> OlangResult<()> {
        // Unbound OS thread (`SYSTHREAD_BINDING == None` and `systhread_coord == None`):
        let _ = call_prim("caml_gc_minor", &[]);
        let _ = call_prim("caml_gc_major", &[]);
        let _ = call_prim("caml_thread_yield", &[]);
        // SAFETY: Unbound thread exercises `try_systhread_release_domain == false` / `acquire == false`.
        unsafe {
            caml_release_runtime_system();
            caml_acquire_runtime_system();
        }

        // Now initialize systhreads on this child domain (`dom_id.0 != 0` branch!) and re-init (`already bound` branch!).
        let _ = call_prim("caml_thread_initialize", &[]);
        let _ = call_prim("caml_thread_initialize", &[]);
        let self_desc = call_prim("caml_thread_self", &[]);
        let self_tid =
            RuntimeValue::from_raw(call_prim("caml_thread_id", &[self_desc]).cast_unsigned())
                .to_int63()
                .map_or(-1, olang_types::ocaml_abi::OcamlInt63::raw);
        check(
            self_tid > 0,
            "child domain root systhread gets positive tid",
        )?;

        // Yield with zero waiters (`has_waiters == false`).
        let _ = call_prim("caml_thread_yield", &[]);

        // Enter blocking section so `active_desc_slot` becomes `None` while main thread runs `caml_gc_major`!
        // SAFETY: Entering blocking section on bound systhread.
        unsafe { caml_release_runtime_system() };
        blocked_flag.store(true, Ordering::SeqCst);
        while !resume_flag.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        // SAFETY: Re-acquiring bound systhread domain lock.
        unsafe { caml_acquire_runtime_system() };
        Ok(())
    });

    while !domain_all_blocked.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(1));
    }
    // SAFETY: Re-acquiring main domain lock to run Major GC while child domain has `active_desc_slot == None`.
    unsafe { caml_acquire_runtime_system() };
    let _ = call_prim("caml_gc_major", &[]);
    // SAFETY: Releasing main domain lock so child domain can re-acquire and exit cleanly without STW contention.
    unsafe { caml_release_runtime_system() };
    domain_resume.store(true, Ordering::SeqCst);

    let join_res = worker.join().map_err(|_| OlangError::RuntimeFault {
        subsystem: "phase3a_systhreads",
        reason: String::from("child domain thread panicked"),
    })?;
    // SAFETY: Restoring main domain mutator lock before returning to caller.
    unsafe { caml_acquire_runtime_system() };
    join_res
}

/// Covers all `systhreads.rs` primitives, GC root scans, FIFO ticket waits, `yield`, `join`, and Wasm errors.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn phase3a_multiplexed_systhreads_cover_all_branches() -> OlangResult<()> {
    // Initialize main domain (`dom_id.0 == 0`) first, then enter blocking section while testing child domain (`dom_id.0 != 0`).
    let _ = call_prim("caml_thread_initialize", &[]);
    // SAFETY: Entering blocking section on main domain so child domain can execute STW Minor/Major GC freely.
    unsafe { caml_release_runtime_system() };
    verify_unbound_and_child_domain_systhread_branches()?;

    // Main domain (`dom_id.0 == 0` if first initialized here, or already bound) + single-threaded Wasm error:
    let _ = call_prim("caml_thread_initialize", &[]);
    let self_desc = call_prim("caml_thread_self", &[]);
    let imm_id = call_prim("caml_thread_id", &[ti(77)]);
    let blk_id = call_prim("caml_thread_id", &[self_desc]);
    check(
        imm_id == ti(77) && blk_id >= ti(0),
        "caml_thread_id decodes immediate and block",
    )?;

    // Self-join raises `Sys_error`; unknown `tid` join returns `unit` cleanly.
    check_raises("self-join must raise Sys_error", || {
        call_prim("caml_thread_join", &[self_desc])
    })?;
    check(
        call_prim("caml_thread_join", &[ti(999_999_123)]) == ti(0),
        "unknown tid join returns unit",
    )?;

    // Single-threaded Wasm mode rejects `caml_thread_new` with `Sys_error`.
    let cl_yield = mk_closure1(child_yield_worker);
    set_domain_threading_override(Some(DomainThreadingSupport::SingleThreadedWasm));
    let wasm_res = check_raises(
        "Wasm single-threaded mode must reject Thread.create",
        || call_prim("caml_thread_new", &[cl_yield]),
    );
    set_domain_threading_override(None);
    wasm_res?;

    // Spawn child that installs `CamlRootsBlock` and blocks; run Minor + Major GC while suspended!
    CHILD_ENTERED_BLOCKING.store(false, Ordering::SeqCst);
    RELEASE_BLOCKED_CHILD.store(false, Ordering::SeqCst);
    let cl_roots = mk_closure1(child_blocking_with_local_roots);
    let roots_child = call_prim("caml_thread_new", &[cl_roots]);
    // Release briefly via `caml_release_runtime_system` so child claims its first turn and enters blocking!
    while !CHILD_ENTERED_BLOCKING.load(Ordering::SeqCst) {
        // SAFETY: Handing off domain lock briefly so `roots_child` runs to `caml_release_runtime_system`.
        unsafe {
            caml_release_runtime_system();
            std::thread::sleep(Duration::from_millis(1));
            caml_acquire_runtime_system();
        }
    }
    let _ = call_prim("caml_gc_minor", &[]);
    let _ = call_prim("caml_gc_major", &[]);
    RELEASE_BLOCKED_CHILD.store(true, Ordering::SeqCst);
    let _ = call_prim("caml_thread_join", &[roots_child]);

    // Spawn two `child_yield_worker` siblings inside an active parent exception trap, yield/join across
    // interleaved child inline traps, and verify raising afterwards lands cleanly in the parent's trap!
    YIELD_PING_PONG_STEPS.store(0, Ordering::SeqCst);
    YIELD_PEER_QUEUED.store(false, Ordering::SeqCst);
    check_raises(
        "parent exn_handler survives interleaved child systhread traps and exits",
        || {
            let y1 = call_prim("caml_thread_new", &[cl_yield]);
            let y2 = call_prim("caml_thread_new", &[cl_yield]);
            std::thread::sleep(Duration::from_millis(10));
            let _ = call_prim("caml_thread_yield", &[]);
            let _ = call_prim("caml_thread_join", &[y1]);
            let _ = call_prim("caml_thread_join", &[y2]);
            olang_rt::ffi::raise_named_with_rust_str("Failure", "post_systhread_raise")
        },
    )?;
    check(
        YIELD_PING_PONG_STEPS.load(Ordering::SeqCst) == 6,
        "both multiplexed yield siblings completed all turns",
    )?;

    // Exercise `join_cv.wait` (`while guard.live_tids.contains(&target_tid)` == true then false).
    ALLOW_JOIN_CHILD_EXIT.store(true, Ordering::SeqCst);
    let cl_slow = mk_closure1(child_slow_exit_worker);
    let slow_child = call_prim("caml_thread_new", &[cl_slow]);
    let _ = call_prim("caml_thread_join", &[slow_child]);
    #[cfg(unix)]
    verify_netdb_getprotobynumber_and_getservbyport_branches()?;
    Ok(())
}

/// Covers `caml_unix_getprotobynumber` and `caml_unix_getservbyport` found, empty-proto, out-of-range, and `Not_found` branches.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
fn verify_netdb_getprotobynumber_and_getservbyport_branches() -> OlangResult<()> {
    let tcp_entry =
        RuntimeValue::from_raw(call_prim("caml_unix_getprotobynumber", &[ti(6)]).cast_unsigned());
    let udp_alias =
        RuntimeValue::from_raw(call_prim("unix_getprotobynumber", &[ti(17)]).cast_unsigned());
    check(
        !tcp_entry.is_immediate() && !udp_alias.is_immediate(),
        "getprotobynumber resolves TCP (6) and UDP (17)",
    )?;
    check_raises("getprotobynumber(-1) raises Not_found", || {
        call_prim("caml_unix_getprotobynumber", &[ti(-1)])
    })?;
    check_raises(
        "getprotobynumber(i64::MAX) saturates to -1 and raises Not_found",
        || call_prim("caml_unix_getprotobynumber", &[ti(0x1FFF_FFFF_FFFF)]),
    )?;

    let tcp_str = mk_str("tcp");
    let empty_str = mk_str("");
    let bogus_proto = mk_str("nonexistent_olang_proto_xyz");
    let serv_tcp = RuntimeValue::from_raw(
        call_prim("caml_unix_getservbyport", &[ti(80), tcp_str]).cast_unsigned(),
    );
    let serv_any = RuntimeValue::from_raw(
        call_prim("unix_getservbyport", &[ti(80), empty_str]).cast_unsigned(),
    );
    check(
        !serv_tcp.is_immediate() && !serv_any.is_immediate(),
        "getservbyport(80) resolves with explicit 'tcp' and empty '' protocol",
    )?;
    check_raises(
        "getservbyport out-of-u16-range (-1) raises Not_found",
        || call_prim("caml_unix_getservbyport", &[ti(-1), tcp_str]),
    )?;
    check_raises(
        "getservbyport out-of-u16-range (70000) raises Not_found",
        || call_prim("caml_unix_getservbyport", &[ti(70_000), tcp_str]),
    )?;
    check_raises(
        "getservbyport unknown service/proto raises Not_found",
        || call_prim("caml_unix_getservbyport", &[ti(65_534), bogus_proto]),
    )
}
