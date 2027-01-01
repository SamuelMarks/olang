// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: specs/08-runtime-representation-and-ffi.md#c-foreign-function-interface
//! Dedicated pre-bootstrap and residual-branch integration suite closing 100.00% function, line,
//! and branch test coverage across `olang_rt::arch`, `olang_rt::ffi::backtrace`,
//! `olang_rt::ffi::concurrency_and_gc`, `olang_rt::ffi`, `olang_rt::ffi::program_entry`,
//! `olang_rt::ffi::runtime_ops`, and `olang_rt::ffi::unix_ops`.

use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use olang_error::{OlangError, OlangResult};
use olang_rt::arch::wasm_fiber::SimulatedAsyncifyBackend;
use olang_rt::arch::{
    ArchCatchOutcome, MachineContext, capture_blocking_caller_paused_context,
    unwind_blocking_caller_from_captured_mc, wasm_eh_try_call,
};
use olang_rt::domain::CamlDomainState;
use olang_rt::ffi::backtrace::{
    encode_backtrace_sites_bytes, olang_rt_register_backtrace_sites, resolve_backtrace_debug_entry,
};
use olang_rt::ffi::program_entry::{
    olang_rt_enable_runtime_events_subsys, olang_rt_init_argv,
    olang_rt_register_llvm_stackmap_range_with_slide, olang_rt_run_leaf_main, olang_rt_run_main,
    olang_rt_stdlib_prim,
};
use olang_rt::ffi::runtime_ops::{
    UNIFORM_CLOS_ABI_TAG_BIT, caml_runtime_events_create_cursor, caml_runtime_events_free_cursor,
    caml_runtime_events_path, caml_runtime_events_snapshot_rings, olang_rt_apply1, olang_rt_apply2,
    olang_rt_pop_exn_trap, olang_rt_push_exn_trap, olang_rt_push_inline_exn_trap,
    olang_rt_release_inline_exn_trap,
};
use olang_rt::ffi::unix_ops::dispatch_unix_oo_mod_dynlink_prim;
use olang_rt::ffi::{
    caml_acquire_runtime_system, caml_alloc_final, caml_alloc_shr, caml_alloc_small,
    caml_c_thread_unregister, caml_copy_string, caml_domain_state_ptr, caml_gc_full_major,
    caml_gc_quick_stat, caml_register_global_root, caml_release_runtime_system,
    catch_caml_exception, from_c_val, write_block_words_unchecked,
};
use olang_rt::frametable::StackMapArch;
use olang_rt::value::RuntimeValue;

/// Static pre-bootstrap global root slots (`Val_int(0) == 1`) spanning `BOOTSTRAP_GLOBAL_ROOT_CAP + 1`.
static PRE_BOOTSTRAP_ROOTS: [AtomicI64; 1025] = [const { AtomicI64::new(1) }; 1025];

/// Static lazily encoded empty `OLANGBTS` v1 table outliving bootstrap draining.
static EMPTY_BTS_ONCE: OnceLock<Vec<u8>> = OnceLock::new();

/// Synchronization flag raised when [`slow_sweep_custom_finalizer`] runs inside `GlobalFfiRuntime::inner`.
static SLOW_SWEEP_FIN_ENTERED: AtomicBool = AtomicBool::new(false);

/// Custom finalizer holding `GlobalFfiRuntime::inner` during non-STW concurrent sweep so a contending
/// mutator thread exercises the slow `lock_inner_stw_aware` polling loop.
///
/// # Arguments
/// * `_val` - Swept `Custom_tag` value word.
///
/// # Safety
/// Safe to invoke from `MajorHeap::advance_sweep_cursor` on any swept `Custom_tag` block.
unsafe extern "C" fn slow_sweep_custom_finalizer(_val: i64) {
    SLOW_SWEEP_FIN_ENTERED.store(true, Ordering::Release);
    std::thread::sleep(Duration::from_millis(15));
}

/// Allocates an unrooted `200`-word `Custom_tag` block with [`slow_sweep_custom_finalizer`] in a
/// separate stack frame so no register or stack residual retains the raw value.
#[inline(never)]
fn alloc_unrooted_slow_final_custom() {
    // SAFETY: `200 >= 2` words allocates a valid `large_blocks` `Custom_tag` object in `MajorHeap`.
    let _ = std::hint::black_box(unsafe {
        caml_alloc_final(200, Some(slow_sweep_custom_finalizer), 0, 1)
    });
}

/// Non-panicking assertion helper returning [`OlangError::RuntimeFault`] on failure.
///
/// # Arguments
/// * `cond` - Expected boolean invariant.
/// * `msg` - Diagnostic message reported when `cond` is `false`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "rt_full_coverage_closure",
            reason: msg.to_owned(),
        })
    }
}

/// Function-pointer signature of a unary uniform partial-closure currying trampoline.
type Tramp1Fn = unsafe extern "C" fn(*mut CamlDomainState, i64, i64) -> i64;

/// Minimal runtime-free `@olang_program_entry` returning `Val_unit` (`1`).
///
/// # Arguments
/// * `_ds` - Bootstrap `*mut CamlDomainState`.
///
/// # Returns
/// `Val_unit` (`1`).
///
/// # Safety
/// Safe to invoke with any valid or dummy `*mut CamlDomainState`.
const unsafe extern "C" fn minimal_leaf_entry(_ds: *mut CamlDomainState) -> i64 {
    1
}

/// Binary uniform closure entrypoint `(ds, clos, a0, a1) -> a0 + a1 - 1` (`Val_int` addition).
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
/// * `_clos` - Uniform closure pointer word.
/// * `a0` - First tagged `Val_int` argument.
/// * `a1` - Second tagged `Val_int` argument.
///
/// # Returns
/// Tagged `Val_int` sum.
///
/// # Safety
/// Safe to invoke with any tagged `Val_int` words `a0` and `a1`.
const unsafe extern "C" fn uniform_binary_add_entry(
    _ds: *mut CamlDomainState,
    _clos: i64,
    a0: i64,
    a1: i64,
) -> i64 {
    a0.wrapping_add(a1).wrapping_sub(1)
}

/// Recursive `WasmTryBodyFn` nesting `depth` concurrent `wasm_eh_try_call` Asyncify scratch buffers.
///
/// # Arguments
/// * `depth` - Remaining recursion depth (`0` terminates recursion).
///
/// # Returns
/// Completed recursion depth count.
extern "C" fn nested_wasm_asyncify_try_body(depth: usize) -> u64 {
    if depth == 0 {
        return 0;
    }
    let mut inner_ctx = MachineContext::zeroed();
    // SAFETY: `inner_ctx` is stack-pinned for the duration of `wasm_eh_try_call`.
    let out = unsafe {
        wasm_eh_try_call(
            &raw mut inner_ctx,
            nested_wasm_asyncify_try_body,
            depth.saturating_sub(1),
            Some(SimulatedAsyncifyBackend::vtable()),
        )
    };
    match out {
        ArchCatchOutcome::Returned(v) => v.saturating_add(1),
        ArchCatchOutcome::Raised(v) => v,
    }
}

/// Exercises pre-bootstrap `olang_rt_init_argv`, `caml_register_global_root`,
/// `olang_rt_register_backtrace_sites`, `olang_rt_run_leaf_main`, and `olang_rt_run_main`
/// prior to `HOOK_AT_EXIT_APPLY1` or `GlobalFfiRuntime` initialization.
///
/// # Errors
/// Returns [`OlangError`] if leaf or root program entry status codes deviate from `0`/`2`.
pub(super) fn cover_prebootstrap_hooks_and_leaf_main() -> OlangResult<()> {
    let bts = EMPTY_BTS_ONCE.get_or_init(|| encode_backtrace_sites_bytes(&[]));
    // SAFETY: Passing valid `NULL` or `'static` pointers prior to `global_runtime()` initialization.
    unsafe {
        olang_rt_init_argv(0, ptr::null());
        caml_register_global_root(ptr::null_mut());
        for slot in &PRE_BOOTSTRAP_ROOTS {
            caml_register_global_root(slot.as_ptr());
        }
        for _ in 0..513_usize {
            olang_rt_register_backtrace_sites(bts.as_ptr());
        }
        let leaf_none = olang_rt_run_leaf_main(None);
        let leaf_some = olang_rt_run_leaf_main(Some(minimal_leaf_entry));
        let _ = olang_rt::ffi::fiber_engine::current_domain_fiber_pool_stats();
        let main_pre_atexit = olang_rt_run_main(Some(minimal_leaf_entry));
        let empty_cur = caml_runtime_events_create_cursor(1);
        let empty_snaps = caml_runtime_events_snapshot_rings(empty_cur);
        let _ = caml_runtime_events_free_cursor(empty_cur);
        let cold_qstat = caml_gc_quick_stat(1);
        let below_sp_pcs = olang_rt::gc_minor::unwind_host_stack_pcs(16, 32, 4);
        let _ = resolve_backtrace_debug_entry(0, 0);
        check(
            leaf_none == 2
                && leaf_some == 0
                && main_pre_atexit == 0
                && empty_snaps != 0
                && cold_qstat != 0
                && below_sp_pcs.is_empty(),
            "leaf main None/Some, empty events cursor rings, cold quick_stat, and pre-at_exit olang_rt_run_main",
        )
    }
}

/// Exercises `MachineContext::from_pc_sp_fp_lr_for_arch` across all 8 [`StackMapArch`] variants,
/// 17-deep Asyncify scratch-pool overflow, and all branches of [`unwind_blocking_caller_from_captured_mc`].
///
/// # Errors
/// Returns [`OlangError`] if any architecture layout or blocking-caller unwind check fails.
pub(super) fn cover_arch_layouts_scratch_pool_and_blocking_unwind() -> OlangResult<()> {
    for arch in [
        StackMapArch::Aarch64,
        StackMapArch::X86_64,
        StackMapArch::X86_64Win64,
        StackMapArch::Riscv64,
        StackMapArch::S390x,
        StackMapArch::Ppc64le,
        StackMapArch::Wasm32,
        StackMapArch::Wasm64,
    ] {
        let mc = MachineContext::from_pc_sp_fp_lr_for_arch(arch, 0x1040, 0x2000, 0x2020, 0x3080);
        let expected_pc = match arch {
            StackMapArch::Wasm32 | StackMapArch::Wasm64 => 0_u64,
            StackMapArch::Aarch64
            | StackMapArch::X86_64
            | StackMapArch::X86_64Win64
            | StackMapArch::Riscv64
            | StackMapArch::S390x
            | StackMapArch::Ppc64le => 0x1040_u64,
        };
        check(
            mc.extract_pc_for_arch(arch) == expected_pc,
            "from_pc_sp_fp_lr_for_arch PC roundtrip",
        )?;
    }

    SimulatedAsyncifyBackend::reset();
    let mut top_ctx = MachineContext::zeroed();
    // SAFETY: `top_ctx` is live for the 17-level nested `wasm_eh_try_call` recursion.
    let nested = unsafe {
        wasm_eh_try_call(
            &raw mut top_ctx,
            nested_wasm_asyncify_try_body,
            17,
            Some(SimulatedAsyncifyBackend::vtable()),
        )
    };
    check(
        nested == ArchCatchOutcome::Returned(17),
        "17-level nested Asyncify scratch pool overflow",
    )?;

    cover_synthetic_and_live_blocking_unwind()
}

/// Exercises `rel_sp == 0`, empty `stack_bounds`, 1-/2-/3-frame FP truncation, and 3-frame success
/// in [`unwind_blocking_caller_from_captured_mc`] and [`capture_blocking_caller_paused_context`].
///
/// # Errors
/// Returns [`OlangError`] if any blocking-caller FP unwind outcome disagrees.
fn cover_synthetic_and_live_blocking_unwind() -> OlangResult<()> {
    let zero_mc = MachineContext::zeroed();
    check(
        unwind_blocking_caller_from_captured_mc(
            StackMapArch::Aarch64,
            0,
            &zero_mc,
            0x7777,
            (0x1000, 0x2000),
        ) == (0x7777, None),
        "rel_sp == 0 returns fallback",
    )?;
    check(
        unwind_blocking_caller_from_captured_mc(
            StackMapArch::Aarch64,
            0x5000,
            &zero_mc,
            0x8888,
            (0x5000, 0x5000),
        ) == (0x8888, None),
        "non-zero rel_sp with empty stack_bounds returns fallback",
    )?;
    check(
        capture_blocking_caller_paused_context(0x8888, (0x5000, 0x5000)) == (0x8888, None),
        "empty stack_bounds returns fallback",
    )?;

    let mut stack = [0_u64; 16];
    let base = (&raw const stack).addr();
    let top = base.saturating_add(size_of_val(&stack));
    let fp0 = base.saturating_add(16);
    let fp1 = base.saturating_add(48);
    let fp2 = base.saturating_add(80);
    let fp3 = base.saturating_add(112);

    let mc_bad0 =
        MachineContext::from_pc_sp_fp_lr_for_arch(StackMapArch::Aarch64, 0x100, base, 0, 0x200);
    check(
        unwind_blocking_caller_from_captured_mc(
            StackMapArch::Aarch64,
            base,
            &mc_bad0,
            0x11,
            (base, top),
        )
        .1
        .is_none(),
        "1st FP step None",
    )?;

    let mc_ok =
        MachineContext::from_pc_sp_fp_lr_for_arch(StackMapArch::Aarch64, 0x100, base, fp0, 0x200);
    if let Some(s) = stack.get_mut(2..4) {
        s.copy_from_slice(&[0, 0x4004]);
    }
    check(
        unwind_blocking_caller_from_captured_mc(
            StackMapArch::Aarch64,
            base,
            &mc_ok,
            0x22,
            (base, top),
        )
        .1
        .is_none(),
        "2nd FP step None",
    )?;

    if let Some(s) = stack.get_mut(2..4) {
        s.copy_from_slice(&[u64::try_from(fp1).unwrap_or(0), 0x4004]);
    }
    if let Some(s) = stack.get_mut(6..8) {
        s.copy_from_slice(&[0, 0x5004]);
    }
    check(
        unwind_blocking_caller_from_captured_mc(
            StackMapArch::Aarch64,
            base,
            &mc_ok,
            0x33,
            (base, top),
        )
        .1
        .is_none(),
        "3rd FP step None",
    )?;

    if let Some(s) = stack.get_mut(6..8) {
        s.copy_from_slice(&[u64::try_from(fp2).unwrap_or(0), 0x5004]);
    }
    if let Some(s) = stack.get_mut(10..12) {
        s.copy_from_slice(&[u64::try_from(fp3).unwrap_or(0), 0x6008]);
    }
    let (frozen_sp, frozen_mc) = unwind_blocking_caller_from_captured_mc(
        StackMapArch::Aarch64,
        base,
        &mc_ok,
        0x44,
        (base, top),
    );
    check(
        frozen_sp == fp2.saturating_add(16) && frozen_mc.is_some(),
        "3-frame FP step succeeds",
    )
}

/// Exercises `trap_pool` cap-32 overflow across both `olang_rt_pop_exn_trap` and
/// `olang_rt_release_inline_exn_trap`, plus `caml_release_runtime_system` with a zeroed caller FP.
pub(super) fn cover_trap_pools_and_unwound_blocking_release() {
    // SAFETY: Executing on an attached domain thread with LIFO trap push/pop ordering.
    unsafe {
        let ds = caml_domain_state_ptr();
        let mut dyn_toks = Vec::with_capacity(34);
        for _ in 0..34_usize {
            dyn_toks.push(olang_rt_push_exn_trap(ds));
        }
        while let Some(tok) = dyn_toks.pop() {
            olang_rt_pop_exn_trap(ds, tok);
        }

        let mut inline_toks = Vec::with_capacity(34);
        for _ in 0..34_usize {
            let mc_ptr = olang_rt_push_inline_exn_trap(ds);
            inline_toks.push(i64::try_from(mc_ptr.addr()).unwrap_or(0));
        }
        while let Some(tok) = inline_toks.pop() {
            olang_rt_release_inline_exn_trap(ds, tok);
        }

        #[cfg(target_arch = "aarch64")]
        core::arch::asm!(
            "stp x29, x30, [sp, #-16]!",
            "mov x29, #0",
            "bl {rel}",
            "bl {acq}",
            "ldp x29, x30, [sp], #16",
            rel = sym caml_release_runtime_system,
            acq = sym caml_acquire_runtime_system,
            clobber_abi("C"),
        );
        #[cfg(target_arch = "x86_64")]
        core::arch::asm!(
            "push rbp",
            "sub rsp, 40",
            "xor ebp, ebp",
            "call {rel}",
            "call {acq}",
            "add rsp, 40",
            "pop rbp",
            rel = sym caml_release_runtime_system,
            acq = sym caml_acquire_runtime_system,
            clobber_abi("C"),
        );
    }
}

/// Exercises malformed uniform partial closure trampolines, null-code over-application,
/// 2-word `Infix_tag` fast-apply rejection, `dispatch_runtime_events_ctl_prim` fallback,
/// and [`dispatch_unix_oo_mod_dynlink_prim`].
///
/// # Errors
/// Returns [`OlangError`] if any expected fault trap or primitive dispatch outcome disagrees.
pub(super) fn cover_closure_faults_and_subsystem_dispatchers() -> OlangResult<()> {
    // SAFETY: Allocating and invoking controlled closure blocks under `catch_caml_exception`.
    unsafe {
        let ds = caml_domain_state_ptr();
        let add_fn: unsafe extern "C" fn(*mut CamlDomainState, i64, i64, i64) -> i64 =
            uniform_binary_add_entry;
        let add_addr = u64::try_from(ptr::from_ref(&add_fn).cast::<usize>().read()).unwrap_or(0);
        let good_u2 = caml_alloc_shr(2, 247);
        write_block_words_unchecked(
            from_c_val(good_u2),
            &[add_addr, UNIFORM_CLOS_ABI_TAG_BIT | (2 << 1) | 1],
        );
        let partial_1 = olang_rt_apply1(ds, good_u2, 3);
        let p_ptr = from_c_val(partial_1).as_block_ptr()?;
        let tramp_addr = usize::try_from(p_ptr.read()).unwrap_or(0);
        let tramp_fn = core::mem::transmute::<usize, Tramp1Fn>(tramp_addr);

        let tuple_blk = caml_alloc_shr(3, 0);
        let r_bad_tag = catch_caml_exception(|| {
            RuntimeValue::from_raw(tramp_fn(ptr::null_mut(), tuple_blk, 3).cast_unsigned())
        });
        let r_short_clos = catch_caml_exception(|| {
            RuntimeValue::from_raw(tramp_fn(ds, good_u2, 3).cast_unsigned())
        });

        let null_u1 = caml_alloc_shr(2, 247);
        write_block_words_unchecked(
            from_c_val(null_u1),
            &[0, UNIFORM_CLOS_ABI_TAG_BIT | (1 << 1) | 1],
        );
        let r_null_u1 = catch_caml_exception(|| {
            RuntimeValue::from_raw(olang_rt_apply2(ds, null_u1, 3, 5).cast_unsigned())
        });

        let null_leg1 = caml_alloc_shr(2, 247);
        write_block_words_unchecked(from_c_val(null_leg1), &[0, (1 << 1) | 1]);
        let r_null_leg1 = catch_caml_exception(|| {
            RuntimeValue::from_raw(olang_rt_apply2(ds, null_leg1, 3, 5).cast_unsigned())
        });

        let short_infix = caml_alloc_shr(2, 249);
        write_block_words_unchecked(from_c_val(short_infix), &[0, (2 << 1) | 1]);
        let r_short_infix = catch_caml_exception(|| {
            RuntimeValue::from_raw(olang_rt_apply2(ds, short_infix, 3, 5).cast_unsigned())
        });

        olang_rt_enable_runtime_events_subsys();
        let unk_name = caml_copy_string(c"caml_eventlog_unknown".as_ptr());
        let r_unk_prim = catch_caml_exception(|| {
            RuntimeValue::from_raw(olang_rt_stdlib_prim(unk_name, 0, ptr::null()).cast_unsigned())
        });

        check(
            matches!(r_bad_tag, ArchCatchOutcome::Raised(_))
                && matches!(r_short_clos, ArchCatchOutcome::Raised(_))
                && matches!(r_null_u1, ArchCatchOutcome::Raised(_))
                && matches!(r_null_leg1, ArchCatchOutcome::Raised(_))
                && matches!(r_short_infix, ArchCatchOutcome::Raised(_))
                && matches!(r_unk_prim, ArchCatchOutcome::Raised(_)),
            "all malformed closure and unknown post-event primitive faults raised",
        )?;
    }

    check(
        dispatch_unix_oo_mod_dynlink_prim("caml_mod_alloc_slots", &[3]).is_some()
            && dispatch_unix_oo_mod_dynlink_prim("caml_dynlink_is_native", &[1]).is_some()
            && dispatch_unix_oo_mod_dynlink_prim("caml_unix_getpid", &[1]).is_some()
            && dispatch_unix_oo_mod_dynlink_prim("__unknown_unix_oo_prim", &[]).is_none(),
        "dispatch_unix_oo_mod_dynlink_prim covers mod_oo, dynlink, unix, and None arms",
    )
}

/// Builds a 56-byte 1-record LLVM `StackMap` v3 section and triggers a multi-domain STW major GC
/// while a second OS thread domain is parked in `BlockingSection`.
///
/// # Errors
/// Returns [`OlangError`] if thread synchronization fails.
pub(super) fn cover_multidomain_stackmap_major_gc() -> OlangResult<()> {
    let mut sm = Vec::with_capacity(56);
    sm.extend_from_slice(&[3_u8, 0, 0, 0]);
    sm.extend_from_slice(&1_u32.to_le_bytes());
    sm.extend_from_slice(&0_u32.to_le_bytes());
    sm.extend_from_slice(&1_u32.to_le_bytes());
    sm.extend_from_slice(&0x9900_0000_u64.to_le_bytes());
    sm.extend_from_slice(&32_u64.to_le_bytes());
    sm.extend_from_slice(&1_u64.to_le_bytes());
    sm.extend_from_slice(&1_u64.to_le_bytes());
    sm.extend_from_slice(&0x10_u32.to_le_bytes());
    sm.extend_from_slice(&0_u16.to_le_bytes());
    sm.extend_from_slice(&0_u16.to_le_bytes());
    sm.extend_from_slice(&0_u16.to_le_bytes());
    sm.extend_from_slice(&0_u16.to_le_bytes());
    sm.extend_from_slice(&0_u32.to_le_bytes());

    let start_ptr = sm.as_ptr();
    // SAFETY: `end_ptr` is one-past-end of `sm`.
    let end_ptr = unsafe { start_ptr.add(sm.len()) };
    // SAFETY: `[start_ptr .. end_ptr)` is a valid 56-byte LLVM StackMap v3 buffer.
    unsafe {
        olang_rt_register_llvm_stackmap_range_with_slide(start_ptr, end_ptr, 0);
    }

    let (ready_tx, ready_rx) = mpsc::channel::<()>();
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let worker = std::thread::spawn(move || {
        // SAFETY: Attaching worker domain and parking in blocking section across STW major GC.
        unsafe {
            let _ = caml_domain_state_ptr();
            caml_release_runtime_system();
            let _ = ready_tx.send(());
            let _ = done_rx.recv();
            caml_acquire_runtime_system();
        }
    });
    ready_rx.recv().map_err(|e| OlangError::RuntimeFault {
        subsystem: "rt_full_coverage_closure",
        reason: e.to_string(),
    })?;
    // SAFETY: Triggering full STW major GC while second domain (`dom_id != leader_dom`) is registered.
    unsafe {
        let _ = caml_gc_full_major(1);
    }
    let _ = done_tx.send(());
    let _ = worker.join();
    cover_unattached_young_bump_and_inner_lock_contention()
}

/// Exercises unattached-thread `try_fast_young_bump_raw` (`raw_tctx.is_null()`) and multi-domain
/// contention inside `lock_inner_stw_aware` during non-STW concurrent `Custom_tag` sweeping.
///
/// # Errors
/// Returns [`OlangError`] if the concurrent custom finalizer or contender thread fails.
fn cover_unattached_young_bump_and_inner_lock_contention() -> OlangResult<()> {
    SLOW_SWEEP_FIN_ENTERED.store(false, Ordering::Release);
    let (parked_tx, parked_rx) = mpsc::channel::<()>();
    let contender = std::thread::spawn(move || {
        // SAFETY: Calling `caml_alloc_small` on a fresh unattached OS thread hits `raw_tctx.is_null() == true`
        // in `try_fast_young_bump_raw` before auto-attaching, then parks in blocking section until sweep holds `inner`.
        unsafe {
            let blk = caml_alloc_small(1, 0);
            let _ = std::hint::black_box(blk);
            caml_release_runtime_system();
            let _ = parked_tx.send(());
            while !SLOW_SWEEP_FIN_ENTERED.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            caml_acquire_runtime_system();
            let _ = caml_runtime_events_path();
            caml_release_runtime_system();
            let _ = caml_c_thread_unregister();
        }
    });
    parked_rx.recv().map_err(|e| OlangError::RuntimeFault {
        subsystem: "rt_full_coverage_closure",
        reason: e.to_string(),
    })?;
    alloc_unrooted_slow_final_custom();
    // SAFETY: Running a full-budget concurrent major slice (`Standard(1_000_000)`) marks live roots and sweeps
    // the unrooted 200-word `Custom_tag` block without STW while `contender` contends on `GlobalFfiRuntime::inner`.
    unsafe {
        let prim = caml_copy_string(c"caml_gc_major_slice_mode".as_ptr());
        let args = [2_000_001_i64, 1_i64];
        let _ = olang_rt_stdlib_prim(prim, 2, args.as_ptr());
    }
    let _ = contender.join();
    check(
        SLOW_SWEEP_FIN_ENTERED.load(Ordering::Acquire),
        "concurrent sweep invoked slow_sweep_custom_finalizer and resolved inner lock contention",
    )
}

/// Exercises [`olang_rt::ports::push_host_executable_dwarf_candidates`],
/// [`olang_rt::ffi::backtrace::maybe_append_fallback_os_stack_bounds`], and anonymous
/// [`olang_rt::ffi::backtrace::BacktraceDebugEntry`] filtering inside `format_raw_backtrace_lines`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
pub(super) fn cover_dwarf_exe_candidates_and_os_stack_bounds() -> OlangResult<()> {
    use olang_rt::ffi::backtrace::{
        BacktraceDebugEntry, format_raw_backtrace_lines, maybe_append_fallback_os_stack_bounds,
        register_backtrace_debug_entry,
    };
    use olang_rt::ports::push_host_executable_dwarf_candidates;
    use std::path::PathBuf;

    let mut cands = Vec::new();
    push_host_executable_dwarf_candidates(&mut cands, None, 0);
    check(cands.is_empty(), "None current_exe appends 0 candidates")?;
    push_host_executable_dwarf_candidates(&mut cands, Some(PathBuf::from("/")), 16);
    check(
        cands.len() == 1,
        "root path without file_name skips macos_dsym_dwarf_path and appends 1 candidate",
    )?;
    push_host_executable_dwarf_candidates(&mut cands, Some(PathBuf::from("/tmp/olang_bin")), 32);
    check(
        cands.len() == 3,
        "named executable path appends both .dSYM and executable candidates",
    )?;

    let mut fallback_ranges = Vec::new();
    maybe_append_fallback_os_stack_bounds(&mut fallback_ranges);
    check(
        !fallback_ranges.is_empty(),
        "maybe_append_fallback_os_stack_bounds queries OS thread stack bounds when ranges is empty",
    )?;

    register_backtrace_debug_entry(
        0x7777_0004,
        0,
        BacktraceDebugEntry {
            is_raise: false,
            is_inline: false,
            filename: String::new(),
            line: 1,
            start_char: 0,
            end_char: 0,
            defname: String::new(),
        },
    );
    check(
        format_raw_backtrace_lines(&[0x7777_0004]).is_empty(),
        "format_raw_backtrace_lines skips empty filename+defname debug entry cleanly",
    )?;
    cover_elf_phdr_slide_and_eh_frame_helpers()
}

/// Exercises every branch of [`olang_rt::frametable::accumulate_elf_image_slide_step`] and
/// [`olang_rt::gc_minor::elf_eh_frame_module_from_raw_phdrs`] across all host OSes.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn cover_elf_phdr_slide_and_eh_frame_helpers() -> OlangResult<()> {
    use olang_rt::frametable::accumulate_elf_image_slide_step;
    use olang_rt::gc_minor::elf_eh_frame_module_from_raw_phdrs;

    let mut fb = None;
    check(
        accumulate_elf_image_slide_step(0x1000, &[(7, 0, 64), (1, 0, 0)], 1, 0x1010, &mut fb)
            .is_none()
            && fb.is_none(),
        "non-PT_LOAD and zero-memsz segments leave fallback None",
    )?;
    check(
        accumulate_elf_image_slide_step(0x2000, &[(1, 0x100, 0x200)], 1, 0x1000, &mut fb).is_none()
            && fb == Some((0x2000, (0x2100, 0x2300))),
        "first valid PT_LOAD populates fallback while target < seg_lo misses",
    )?;
    check(
        accumulate_elf_image_slide_step(0x4000, &[(1, 0, 0x100)], 1, 0x5000, &mut fb).is_none()
            && fb == Some((0x2000, (0x2100, 0x2300))),
        "second valid PT_LOAD keeps existing fallback while target >= seg_hi misses",
    )?;
    check(
        accumulate_elf_image_slide_step(0x4000, &[(1, 0, 0x100)], 1, 0x4080, &mut fb)
            == Some((0x4000, (0x4000, 0x4100))),
        "target inside [seg_lo, seg_hi) returns matching module slide",
    )?;

    let dummy_load = [0_u8; 32];
    let dummy_eh = [1_u8, 0x1B, 0x03, 0x3B, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let load_addr = (&raw const dummy_load).expose_provenance();
    let eh_addr = (&raw const dummy_eh).expose_provenance();
    let tags = (1_u32, 0x6474_E550_u32, 4_u32);
    // SAFETY: Non-zero segments point to live stack arrays `dummy_load` and `dummy_eh` outliving `valid_mod`.
    unsafe {
        let missing_eh = elf_eh_frame_module_from_raw_phdrs(
            0,
            &[
                (1, 0, load_addr, 32),
                (1, 4, 0, 32),
                (1, 4, load_addr, 0),
                (0x6474_E550, 4, 0, 16),
                (0x6474_E550, 4, eh_addr, 8),
                (99, 4, load_addr, 16),
            ],
            tags,
        );
        let eh_without_load =
            elf_eh_frame_module_from_raw_phdrs(0, &[(0x6474_E550, 4, eh_addr, 16)], tags);
        let valid_mod = elf_eh_frame_module_from_raw_phdrs(
            0,
            &[(1, 4, load_addr, 32), (0x6474_E550, 4, eh_addr, 16)],
            tags,
        );
        check(
            missing_eh.is_none() && eh_without_load.is_none() && valid_mod.is_some(),
            "elf_eh_frame_module_from_raw_phdrs covers all guard and success branches",
        )
    }
}
