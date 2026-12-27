// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Exception traps, polymorphic comparison, Murmur3 `caml_hash`, `Marshal`, and `Runtime_events` cursor primitives.

use crate::arch::{ArchCatchOutcome, MachineContext};
use crate::compare::{FloatNanPolicy, StructuralOrdering, compare_values, seeded_hash};
use crate::domain::{AbiPtr64, CamlDomainState};
use crate::ffi::{
    ActiveExnTrap, AllocTarget, CamlValue, alloc_block_internal, ensure_thread_domain_ptr,
    from_c_val, or_raise_invalid_arg, raise_raw_bucket_noreturn, to_c_val, untag_c_int,
    with_global_inner, with_thread_domain, write_block_words_unchecked,
};
use crate::marshal::{
    MarshalOptions, marshal_data_size, marshal_to_buffer, marshal_to_vec, unmarshal_from_slice,
};
use crate::runtime_events::CursorId;
use crate::value::RuntimeValue;
use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::BlockTag;
use std::ffi::c_void;
use std::ptr;

use super::array_bytes_atomic::untag_nonneg_usize;
use super::u64_to_usize_fast;

/// Invokes a C `external` primitive `fn_ptr` across `0..=8` `i64` arguments (`@olang_rt_c_call_gc`).
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `fn_ptr` - Target C function address.
/// * `num_args` - Argument count (`0..=8`).
/// * `arg_ptr` - Pointer to `num_args` `i64` arguments (may be `NULL` when `num_args == 0`).
///
/// # Returns
/// Raw 64-bit return word.
///
/// # Safety
/// Caller must ensure `fn_ptr` matches a `num_args`-argument C function signature and `arg_ptr` is valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_c_call_gc(
    ds: *mut CamlDomainState,
    fn_ptr: *const c_void,
    num_args: i64,
    arg_ptr: *const i64,
) -> i64 {
    let _ = ds;
    let addr = fn_ptr.addr();
    let stdlib_fp: unsafe extern "C" fn(i64, i64, *const i64) -> i64 =
        crate::ffi::program_entry::olang_rt_stdlib_prim;
    // SAFETY: Thin `extern "C" fn` pointers and `usize` share identical 1-word size and alignment.
    let stdlib_addr = unsafe { ptr::from_ref(&stdlib_fp).cast::<usize>().read() };
    if addr == stdlib_addr
        && let Ok(cnt) = usize::try_from(num_args)
        && cnt >= 1
        && !arg_ptr.is_null()
    {
        // SAFETY: `arg_ptr` is non-null with `cnt >= 1` words.
        let s = unsafe { core::slice::from_raw_parts(arg_ptr, cnt) };
        let name_bits = s.first().copied().unwrap_or(1);
        let rest = s.get(1..).unwrap_or_default();
        let rest_len = i64::try_from(rest.len()).unwrap_or(0);
        // SAFETY: `name_bits` and `rest` are live runtime words.
        return unsafe {
            crate::ffi::program_entry::olang_rt_stdlib_prim(name_bits, rest_len, rest.as_ptr())
        };
    }
    let enter_ds = ensure_thread_domain_ptr();
    // SAFETY: Clearing `fiber_tail_elig` across external C FFI so C callbacks cannot tail-bounce past C frames.
    let prev_elig = unsafe { core::mem::replace(&mut (*enter_ds).fiber_tail_elig, 0) };
    let out = crate::ffi::fiber_engine::run_on_domain_c_stack(|| {
        let res = match usize::try_from(num_args) {
            Ok(0) if addr != 0 => {
                // SAFETY: 0-arg C external call executed on domain C stack.
                let f =
                    unsafe { core::mem::transmute::<usize, unsafe extern "C" fn() -> i64>(addr) };
                Ok(unsafe { f() })
            }
            Ok(cnt) if addr != 0 && !arg_ptr.is_null() => {
                // SAFETY: `arg_ptr` is non-null with `cnt` elements.
                let s = unsafe { core::slice::from_raw_parts(arg_ptr, cnt) };
                // SAFETY: `addr` and `s` match caller's C external declaration when `cnt` is in `1..=16`.
                unsafe { dispatch_c_external(addr, s) }.ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "ffi",
                    reason: format!("unsupported olang_rt_c_call_gc arity {cnt} (expected 0..=16)"),
                })
            }
            _ => Err(OlangError::RuntimeFault {
                subsystem: "ffi",
                reason: format!(
                    "invalid olang_rt_c_call_gc num_args={num_args} or null fn/arg_ptr"
                ),
            }),
        };
        or_raise_invalid_arg(res)
    });
    let exit_ds = ensure_thread_domain_ptr();
    // SAFETY: Restoring caller's `fiber_tail_elig` after returning from C FFI.
    unsafe { (*exit_ds).fiber_tail_elig = prev_elig };
    out
}

/// Maps a macro repetition token `$arg` to `i64` inside exact-arity `extern "C"` signatures.
macro_rules! closure_param_i64 {
    ($arg:ident) => {
        i64
    };
}

/// Generates an exact-arity `extern "C" fn(i64, ...) -> i64` dispatcher without parameter padding.
macro_rules! define_exact_c_external_dispatcher {
    ($(#[$meta:meta])* $fn_name:ident { $( [$($arg:ident),+ $(,)?] ),+ $(,)? }) => {
        $(#[$meta])*
        unsafe fn $fn_name(addr: usize, args: &[i64]) -> Option<i64> {
            match *args {
                $(
                    [$($arg),+] => {
                        type ExactExtFn = unsafe extern "C" fn(
                            $(closure_param_i64!($arg)),+
                        ) -> i64;
                        // SAFETY: Caller guarantees `addr` matches exact arity `args.len()`.
                        let f = unsafe { core::mem::transmute::<usize, ExactExtFn>(addr) };
                        // SAFETY: Invoking exact-arity C external with zero padded arguments.
                        Some(unsafe { f($($arg),+) })
                    }
                )+
                _ => None,
            }
        }
    };
}

define_exact_c_external_dispatcher! {
    /// Dispatches a validated `1..=16`-argument C `external` call with exact parameter arity.
    ///
    /// # Arguments
    /// * `addr` - Non-zero C function address.
    /// * `args` - Validated argument slice.
    ///
    /// # Returns
    /// `Some(result)` when `args.len()` is in `1..=16`, or `None` when `> 16`.
    ///
    /// # Safety
    /// Caller must ensure `addr` has the matching `1..=16`-arg `extern "C"` signature.
    dispatch_c_external {
        [a0],
        [a0, a1],
        [a0, a1, a2],
        [a0, a1, a2, a3],
        [a0, a1, a2, a3, a4],
        [a0, a1, a2, a3, a4, a5],
        [a0, a1, a2, a3, a4, a5, a6],
        [a0, a1, a2, a3, a4, a5, a6, a7],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15],
    }
}

/// Allocates or reuses a dynamic exception trap token on `ds` (`@olang_rt_push_exn_trap`).
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
///
/// # Returns
/// Positive trap token `tok`.
///
/// # Safety
/// Must pair with `olang_rt_pop_exn_trap` when leaving the lexical `try ... with` scope normally.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_push_exn_trap(ds: *mut CamlDomainState) -> i64 {
    let _ = ds;
    with_thread_domain(|tctx| {
        let tok = tctx.next_trap_tok;
        tctx.next_trap_tok = tctx.next_trap_tok.saturating_add(1);
        let mut trap = tctx
            .trap_pool
            .pop()
            .map_or_else(ActiveExnTrap::zeroed_boxed, |p| p.0);
        trap.prev_exn_handler = tctx.state.exn_handler;
        trap.saved_local_roots = tctx.state.local_roots;
        trap.saved_fiber_tail_elig = core::mem::replace(&mut tctx.state.fiber_tail_elig, 0);
        trap.caught_exn_out = ptr::null_mut();
        trap.recycle_on_raise = 0;
        tctx.dynamic_traps.insert(tok, trap);
        tok
    })
}

/// Pops a dynamic exception trap token `tok` (`@olang_rt_pop_exn_trap`).
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `tok` - Trap token returned by `olang_rt_push_exn_trap`.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_pop_exn_trap(ds: *mut CamlDomainState, tok: i64) {
    let _ = ds;
    with_thread_domain(|tctx| {
        if let Some(mut trap) = tctx.dynamic_traps.remove(&tok) {
            tctx.state.exn_handler = trap.prev_exn_handler;
            tctx.state.fiber_tail_elig = trap.saved_fiber_tail_elig;
            trap.saved_fiber_tail_elig = 0;
            if tctx.trap_pool.len() < 32 {
                tctx.trap_pool.push(crate::ffi::PooledExnTrap(trap));
            }
        }
    });
}

/// Acquires and links a pooled `ActiveExnTrap` onto `ds->exn_handler` (`@olang_rt_push_inline_exn_trap`).
///
/// Immediately followed in the compiled caller by `@olang_rt_arch_setjmp`.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
///
/// # Returns
/// 16-byte-aligned `*mut MachineContext` (`field 0` of the installed `ActiveExnTrap`).
///
/// # Safety
/// Caller must invoke `@olang_rt_arch_setjmp` on the returned pointer and pair normal exits with
/// [`olang_rt_release_inline_exn_trap`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_push_inline_exn_trap(
    ds: *mut CamlDomainState,
) -> *mut MachineContext {
    let _ = ds;
    with_thread_domain(|tctx| {
        let mut boxed = tctx
            .trap_pool
            .pop()
            .map_or_else(ActiveExnTrap::zeroed_boxed, |p| p.0);
        boxed.prev_exn_handler = tctx.state.exn_handler;
        boxed.saved_local_roots = tctx.state.local_roots;
        boxed.saved_fiber_tail_elig = core::mem::replace(&mut tctx.state.fiber_tail_elig, 0);
        boxed.caught_exn_out = &raw mut *tctx.caught_exn_slot;
        boxed.recycle_on_raise = 1;
        let trap_ptr = Box::into_raw(boxed);
        tctx.state.exn_handler = AbiPtr64::from_mut_ptr(trap_ptr.cast::<u8>());
        trap_ptr.cast::<MachineContext>()
    })
}

/// Unlinks and recycles an inline `ActiveExnTrap` on the non-throwing exit of `try ... with`
/// (`@olang_rt_release_inline_exn_trap`).
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `trap_tok` - 16-byte-aligned trap pointer (`i64`) returned by [`olang_rt_push_inline_exn_trap`].
///
/// # Safety
/// Caller must pass a live `trap_tok` from [`olang_rt_push_inline_exn_trap`] exactly once on normal exit.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_release_inline_exn_trap(ds: *mut CamlDomainState, trap_tok: i64) {
    let _ = ds;
    let addr = u64_to_usize_fast(trap_tok.cast_unsigned());
    if addr == 0 || (addr & 1) != 0 {
        return;
    }
    let trap_ptr = ptr::with_exposed_provenance_mut::<ActiveExnTrap>(addr);
    // SAFETY: Caller passes the live `trap_ptr` installed by `olang_rt_push_inline_exn_trap`.
    let (prev, saved_elig) = unsafe {
        (
            (*trap_ptr).prev_exn_handler,
            (*trap_ptr).saved_fiber_tail_elig,
        )
    };
    let active_ds = ensure_thread_domain_ptr();
    // SAFETY: Restoring `prev` and `saved_elig` on the currently executing domain.
    unsafe {
        (*active_ds).exn_handler = prev;
        (*active_ds).fiber_tail_elig = saved_elig;
        crate::ffi::recycle_pooled_exn_trap_raw(trap_ptr);
    }
}

/// Reads and clears the domain-rooted exception packet caught by the most recent inline trap unwind
/// (`@olang_rt_take_caught_exn`).
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
///
/// # Returns
/// Raw 64-bit caught exception packet `RuntimeValue`.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_take_caught_exn(ds: *mut CamlDomainState) -> i64 {
    let _ = ds;
    with_thread_domain(|tctx| {
        let exn = *tctx.caught_exn_slot;
        *tctx.caught_exn_slot = RuntimeValue::UNIT.raw();
        exn.cast_signed()
    })
}

/// Executes an outlined WebAssembly `try` region `body_fn(env_ptr)` (`@olang_rt_wasm_try_inline`).
///
/// Uses native Wasm EH `try_table` (or zero-allocation pooled Asyncify fallback) with zero heap
/// closure or `Ok v` wrapper allocations.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `body_fn` - Outlined `extern "C" fn(usize) -> u64` reading its stack-allocated `%env` buffer.
/// * `env_ptr` - Stack-allocated `%env` pointer passed to `body_fn`.
/// * `out_normal` - Stack-allocated `*mut u64` receiving `body_fn`'s normal return word.
///
/// # Returns
/// `0` on normal return (writing `*out_normal`), or `1` when an exception was caught (stored in `caught_exn_slot`).
///
/// # Safety
/// Caller must pass valid `body_fn`, `env_ptr`, and writable `out_normal`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_wasm_try_inline(
    ds: *mut CamlDomainState,
    body_fn: extern "C" fn(usize) -> u64,
    env_ptr: *mut c_void,
    out_normal: *mut u64,
) -> i64 {
    let _ = ds;
    let trap_ptr = crate::ffi::acquire_pooled_exn_trap_raw();
    // SAFETY: `trap_ptr` is exclusively owned across `catch_caml_exception_raw`.
    let outcome =
        unsafe { crate::ffi::catch_caml_exception_raw(trap_ptr, body_fn, env_ptr.addr()) };
    // SAFETY: Returning `trap_ptr` to the domain `trap_pool`.
    unsafe { crate::ffi::recycle_pooled_exn_trap_raw(trap_ptr) };
    match outcome {
        ArchCatchOutcome::Returned(val) => {
            if !out_normal.is_null() {
                // SAFETY: `out_normal` is a stack-allocated `i64` slot in the caller.
                unsafe { out_normal.write(val) };
            }
            0
        }
        ArchCatchOutcome::Raised(exn_bits) => {
            with_thread_domain(|tctx| {
                *tctx.caught_exn_slot = exn_bits;
            });
            1
        }
    }
}

/// Raises `exn` across the active exception trap (`@olang_rt_raise`).
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `exn` - Raw OCaml exception packet `RuntimeValue`.
///
/// # Safety
/// Must execute inside an active exception handler frame (`catch_caml_exception` / `caml_callback_exn`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_raise(ds: *mut CamlDomainState, exn: i64) -> ! {
    let _ = ds;
    // SAFETY: Caller guarantees an active `exn_handler` trap frame.
    unsafe { raise_raw_bucket_noreturn(exn.cast_unsigned()) }
}

/// Total structural comparison `caml_compare` (`stdlib.ml`).
///
/// # Arguments
/// * `v1` - Left `value`.
/// * `v2` - Right `value`.
///
/// # Returns
/// Tagged OCaml `int` (`Val_int(-1)`, `Val_int(0)`, or `Val_int(1)`).
///
/// # Safety
/// Caller must pass valid live OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_compare(v1: CamlValue, v2: CamlValue) -> CamlValue {
    if ((v1 & v2) & 1) != 0 {
        let ord_i64 = match v1.cmp(&v2) {
            core::cmp::Ordering::Less => -1_i64,
            core::cmp::Ordering::Equal => 0_i64,
            core::cmp::Ordering::Greater => 1_i64,
        };
        return to_c_val(RuntimeValue::from_i64_wrapping(ord_i64));
    }
    // SAFETY: Caller guarantees `v1` and `v2` are live values.
    let ord = or_raise_invalid_arg(unsafe {
        compare_values(from_c_val(v1), from_c_val(v2), FloatNanPolicy::TotalOrder)
    });
    to_c_val(RuntimeValue::from_i64_wrapping(ord.to_total_i64()))
}

/// Direct `olang` runtime entry point for total structural comparison (`@olang_rt_caml_compare`).
///
/// # Arguments
/// * `v1` - Left `value`.
/// * `v2` - Right `value`.
///
/// # Returns
/// Tagged OCaml `int` (`Val_int(-1)`, `Val_int(0)`, or `Val_int(1)`).
///
/// # Safety
/// Caller must pass valid live OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_caml_compare(v1: CamlValue, v2: CamlValue) -> CamlValue {
    // SAFETY: Caller upholds `caml_compare` preconditions.
    unsafe { caml_compare(v1, v2) }
}

/// IEEE-754 structural equality `caml_equal` (`=` in OCaml).
///
/// # Arguments
/// * `v1` - Left `value`.
/// * `v2` - Right `value`.
///
/// # Returns
/// `Val_true` or `Val_false`.
///
/// # Safety
/// Caller must pass valid live OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_equal(v1: CamlValue, v2: CamlValue) -> CamlValue {
    if ((v1 & v2) & 1) != 0 {
        return to_c_val(RuntimeValue::from_bool(v1 == v2));
    }
    // SAFETY: Caller guarantees `v1` and `v2` are live values.
    let ord = or_raise_invalid_arg(unsafe {
        compare_values(from_c_val(v1), from_c_val(v2), FloatNanPolicy::Ieee754)
    });
    to_c_val(RuntimeValue::from_bool(ord == StructuralOrdering::Equal))
}

/// Direct `olang` runtime entry point for IEEE-754 structural equality (`@olang_rt_caml_equal`).
///
/// # Arguments
/// * `v1` - Left `value`.
/// * `v2` - Right `value`.
///
/// # Returns
/// `Val_true` or `Val_false`.
///
/// # Safety
/// Caller must pass valid live OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_caml_equal(v1: CamlValue, v2: CamlValue) -> CamlValue {
    // SAFETY: Caller upholds `caml_equal` preconditions.
    unsafe { caml_equal(v1, v2) }
}

/// IEEE-754 structural inequality `caml_notequal` (`<>` in OCaml).
///
/// # Arguments
/// * `v1` - Left `value`.
/// * `v2` - Right `value`.
///
/// # Returns
/// `Val_true` or `Val_false`.
///
/// # Safety
/// Caller must pass valid live OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_notequal(v1: CamlValue, v2: CamlValue) -> CamlValue {
    if ((v1 & v2) & 1) != 0 {
        return to_c_val(RuntimeValue::from_bool(v1 != v2));
    }
    // SAFETY: Caller guarantees `v1` and `v2` are live values.
    let ord = or_raise_invalid_arg(unsafe {
        compare_values(from_c_val(v1), from_c_val(v2), FloatNanPolicy::Ieee754)
    });
    to_c_val(RuntimeValue::from_bool(ord != StructuralOrdering::Equal))
}

/// Direct `olang` runtime entry point for IEEE-754 structural inequality (`@olang_rt_caml_notequal`).
///
/// # Arguments
/// * `v1` - Left `value`.
/// * `v2` - Right `value`.
///
/// # Returns
/// `Val_true` or `Val_false`.
///
/// # Safety
/// Caller must pass valid live OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_caml_notequal(v1: CamlValue, v2: CamlValue) -> CamlValue {
    // SAFETY: Caller upholds `caml_notequal` preconditions.
    unsafe { caml_notequal(v1, v2) }
}

/// IEEE-754 structural `<` (`caml_lessthan`).
///
/// # Arguments
/// * `v1` - Left `value`.
/// * `v2` - Right `value`.
///
/// # Returns
/// `Val_true` or `Val_false`.
///
/// # Safety
/// Caller must pass valid live OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_lessthan(v1: CamlValue, v2: CamlValue) -> CamlValue {
    // SAFETY: Caller guarantees `v1` and `v2` are live values.
    let ord = or_raise_invalid_arg(unsafe {
        compare_values(from_c_val(v1), from_c_val(v2), FloatNanPolicy::Ieee754)
    });
    to_c_val(RuntimeValue::from_bool(ord == StructuralOrdering::Less))
}

/// IEEE-754 structural `<=` (`caml_lessequal`).
///
/// # Arguments
/// * `v1` - Left `value`.
/// * `v2` - Right `value`.
///
/// # Returns
/// `Val_true` or `Val_false`.
///
/// # Safety
/// Caller must pass valid live OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_lessequal(v1: CamlValue, v2: CamlValue) -> CamlValue {
    // SAFETY: Caller guarantees `v1` and `v2` are live values.
    let ord = or_raise_invalid_arg(unsafe {
        compare_values(from_c_val(v1), from_c_val(v2), FloatNanPolicy::Ieee754)
    });
    to_c_val(RuntimeValue::from_bool(matches!(
        ord,
        StructuralOrdering::Less | StructuralOrdering::Equal
    )))
}

/// IEEE-754 structural `>` (`caml_greaterthan`).
///
/// # Arguments
/// * `v1` - Left `value`.
/// * `v2` - Right `value`.
///
/// # Returns
/// `Val_true` or `Val_false`.
///
/// # Safety
/// Caller must pass valid live OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_greaterthan(v1: CamlValue, v2: CamlValue) -> CamlValue {
    // SAFETY: Caller guarantees `v1` and `v2` are live values.
    let ord = or_raise_invalid_arg(unsafe {
        compare_values(from_c_val(v1), from_c_val(v2), FloatNanPolicy::Ieee754)
    });
    to_c_val(RuntimeValue::from_bool(ord == StructuralOrdering::Greater))
}

/// IEEE-754 structural `>=` (`caml_greaterequal`).
///
/// # Arguments
/// * `v1` - Left `value`.
/// * `v2` - Right `value`.
///
/// # Returns
/// `Val_true` or `Val_false`.
///
/// # Safety
/// Caller must pass valid live OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_greaterequal(v1: CamlValue, v2: CamlValue) -> CamlValue {
    // SAFETY: Caller guarantees `v1` and `v2` are live values.
    let ord = or_raise_invalid_arg(unsafe {
        compare_values(from_c_val(v1), from_c_val(v2), FloatNanPolicy::Ieee754)
    });
    to_c_val(RuntimeValue::from_bool(matches!(
        ord,
        StructuralOrdering::Greater | StructuralOrdering::Equal
    )))
}

/// Murmur3-32 seeded structural hash `caml_hash` (`Hashtbl.seeded_hash_param`).
///
/// # Arguments
/// * `count` - Tagged meaningful-node limit.
/// * `limit` - Tagged total-node limit.
/// * `seed` - Tagged 32-bit seed.
/// * `obj` - Target `value`.
///
/// # Returns
/// Tagged 30-bit non-negative hash `value`.
///
/// # Safety
/// Caller must pass valid live OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_hash(
    count: CamlValue,
    limit: CamlValue,
    seed: CamlValue,
    obj: CamlValue,
) -> CamlValue {
    let c = usize::try_from(untag_c_int(count).max(0)).unwrap_or(0);
    let l = usize::try_from(untag_c_int(limit).max(0)).unwrap_or(0);
    let [s0, s1, s2, s3, ..] = untag_c_int(seed).to_le_bytes();
    let seed_u32 = u32::from_le_bytes([s0, s1, s2, s3]);
    let raw = obj.cast_unsigned();
    if (raw & 1) != 0 && c > 0 && l > 0 {
        let h30 = crate::compare::hash_immediate_u30(seed_u32, raw);
        return to_c_val(RuntimeValue::from_i64_wrapping(i64::from(h30)));
    }
    // SAFETY: Caller guarantees `obj` is a valid live `RuntimeValue`.
    let h = or_raise_invalid_arg(unsafe { seeded_hash(c, l, seed_u32, from_c_val(obj)) });
    to_c_val(RuntimeValue::from_int63(h))
}

/// Decodes an OCaml list of `Marshal.extern_flags` into [`MarshalOptions`].
///
/// # Arguments
/// * `list_val` - Head of OCaml `extern_flags list`.
///
/// # Returns
/// Parsed [`MarshalOptions`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on malformed list nodes or unknown flag ordinals.
///
/// # Safety
/// Caller must pass a live OCaml list `RuntimeValue`.
pub(in crate::ffi) unsafe fn parse_marshal_flag_list(
    mut list_val: RuntimeValue,
) -> OlangResult<MarshalOptions> {
    let mut ords = Vec::new();
    while list_val.is_block() {
        // SAFETY: Cons cell `[hd, tl]`.
        let hd = unsafe { list_val.read_field(0)? };
        // SAFETY: Cons cell `[hd, tl]`.
        list_val = unsafe { list_val.read_field(1)? };
        let Ok(ord) = u8::try_from(hd.to_int63()?.raw()) else {
            return Err(OlangError::RuntimeFault {
                subsystem: "marshal",
                reason: String::from("invalid Marshal flag ordinal"),
            });
        };
        ords.push(ord);
    }
    MarshalOptions::from_flag_ordinals(&ords)
}

/// Serializes `v` to a newly allocated `Bytes` (`String_tag`) block (`Marshal.to_bytes`).
///
/// # Arguments
/// * `v` - Root `value`.
/// * `flags` - OCaml `extern_flags list`.
///
/// # Returns
/// Allocated `String_tag` `value`.
///
/// # Safety
/// Caller must pass live `v` and `flags`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_output_value_to_bytes(v: CamlValue, flags: CamlValue) -> CamlValue {
    // SAFETY: `flags` is a valid OCaml list.
    let opts = or_raise_invalid_arg(unsafe { parse_marshal_flag_list(from_c_val(flags)) });
    // SAFETY: `v` is a live `RuntimeValue`.
    let bytes = or_raise_invalid_arg(unsafe { marshal_to_vec(from_c_val(v), opts) });
    let blk = or_raise_invalid_arg(with_global_inner(|inner| {
        inner.major_heap.alloc_string(&bytes)
    }));
    to_c_val(blk)
}

/// Serializes `v` to an immutable OCaml `string` (`Marshal.to_string`).
///
/// # Arguments
/// * `v` - Root `value`.
/// * `flags` - OCaml `extern_flags list`.
///
/// # Returns
/// Allocated `String_tag` `value`.
///
/// # Safety
/// Caller must pass live `v` and `flags`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_output_value_to_string(v: CamlValue, flags: CamlValue) -> CamlValue {
    // SAFETY: Identical runtime representation (`String_tag`).
    unsafe { caml_output_value_to_bytes(v, flags) }
}

/// Serializes `v` into `buff[ofs .. ofs + len]` (`Marshal.to_buffer`).
///
/// # Arguments
/// * `buff` - Mutable `Bytes` (`String_tag`) `value`.
/// * `ofs` - Tagged start offset.
/// * `len` - Tagged slice capacity.
/// * `v` - Root `value`.
/// * `flags` - OCaml `extern_flags list`.
///
/// # Returns
/// Tagged byte count written.
///
/// # Safety
/// Caller must pass a live mutable `String_tag` `buff` and live `v`, `flags`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_output_value_to_buffer(
    buff: CamlValue,
    ofs: CamlValue,
    len: CamlValue,
    v: CamlValue,
    flags: CamlValue,
) -> CamlValue {
    // SAFETY: `flags` is a valid list.
    let opts = or_raise_invalid_arg(unsafe { parse_marshal_flag_list(from_c_val(flags)) });
    let ofs_u = untag_nonneg_usize(ofs, "marshal", "negative buffer offset");
    let len_u = untag_nonneg_usize(len, "marshal", "negative buffer length");
    let buff_rv = from_c_val(buff);
    // SAFETY: `buff` is a live `String_tag` block.
    let slen = or_raise_invalid_arg(unsafe { buff_rv.string_len() });
    let raw_ptr = or_raise_invalid_arg(buff_rv.as_block_ptr()).cast::<u8>();
    // SAFETY: `raw_ptr` has `slen` mutable payload bytes.
    let dst = unsafe { core::slice::from_raw_parts_mut(raw_ptr, slen) };
    // SAFETY: `v` is live.
    let written =
        or_raise_invalid_arg(unsafe { marshal_to_buffer(dst, ofs_u, len_u, from_c_val(v), opts) });
    to_c_val(RuntimeValue::from_i64_wrapping(
        i64::try_from(written).unwrap_or(0),
    ))
}

/// Deserializes a value from `buff[ofs..]` with **`OSEC-2026-23`** bounds checks (`Marshal.from_bytes`).
///
/// # Arguments
/// * `buff` - `String_tag` buffer `value`.
/// * `ofs` - Tagged byte offset.
///
/// # Returns
/// Reconstructed OCaml `value`.
///
/// # Safety
/// Caller must pass a live `String_tag` `buff`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_input_value_from_bytes(buff: CamlValue, ofs: CamlValue) -> CamlValue {
    let ofs_u = untag_nonneg_usize(ofs, "marshal", "negative Marshal offset (OSEC-2026-23)");
    let buff_rv = from_c_val(buff);
    // SAFETY: `buff_rv` is a live `String_tag` block; copy bytes before locking `major_heap`.
    let bytes = or_raise_invalid_arg(unsafe { buff_rv.string_bytes() }).to_vec();
    let val = or_raise_invalid_arg(with_global_inner(|inner| {
        unmarshal_from_slice(&bytes, ofs_u, &mut inner.major_heap)
    }));
    // SAFETY: `val` is either immediate (`read_header` returns `Err` -> `0` words) or a freshly allocated `MajorHeap` block.
    let words = unsafe { val.read_header() }.map_or(0, |hdr| hdr.wosize_words);
    crate::ffi::memprof::maybe_sample_allocation(
        val,
        words,
        crate::ffi::memprof::MemprofAllocGeneration::SharedMajor,
        crate::ffi::memprof::MemprofAllocSource::Marshal,
    );
    to_c_val(val)
}

/// Deserializes a value from `str_val[ofs..]` (`Marshal.from_string`, **`OSEC-2026-23`**).
///
/// # Arguments
/// * `str_val` - `String_tag` `value`.
/// * `ofs` - Tagged byte offset.
///
/// # Returns
/// Reconstructed OCaml `value`.
///
/// # Safety
/// Caller must pass a live `String_tag` `str_val`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_input_value_from_string(
    str_val: CamlValue,
    ofs: CamlValue,
) -> CamlValue {
    // SAFETY: Identical runtime representation (`String_tag`).
    unsafe { caml_input_value_from_bytes(str_val, ofs) }
}

/// Parses validated `data_size` from the 20-byte header at `buff[ofs]` (`Marshal.data_size`, **`OSEC-2026-23`**).
///
/// # Arguments
/// * `buff` - `String_tag` buffer `value`.
/// * `ofs` - Tagged byte offset.
///
/// # Returns
/// Tagged payload byte length.
///
/// # Safety
/// Caller must pass a live `String_tag` `buff`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_marshal_data_size(buff: CamlValue, ofs: CamlValue) -> CamlValue {
    let ofs_u = untag_nonneg_usize(
        ofs,
        "marshal",
        "negative Marshal header offset (OSEC-2026-23)",
    );
    let buff_rv = from_c_val(buff);
    // SAFETY: `buff_rv` is a live `String_tag` block.
    let bytes = or_raise_invalid_arg(unsafe { buff_rv.string_bytes() });
    let dlen = or_raise_invalid_arg(marshal_data_size(bytes, ofs_u));
    to_c_val(RuntimeValue::from_i64_wrapping(
        i64::try_from(dlen).unwrap_or(0),
    ))
}

/// Serializes `v` to output channel `chan` (`Marshal.to_channel`).
///
/// # Arguments
/// * `chan` - Tagged output channel handle.
/// * `v` - Root `value` to serialize.
/// * `flags` - OCaml `extern_flags list`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass a valid output channel handle and live `v`, `flags`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_output_value(
    chan: CamlValue,
    v: CamlValue,
    flags: CamlValue,
) -> CamlValue {
    crate::ffi::program_entry::marshal_output_value_to_channel(chan, v, flags)
}

/// Deserializes one `Marshal` frame from input channel `chan` (`Marshal.from_channel`, **`OSEC-2026-23`**).
///
/// # Arguments
/// * `chan` - Tagged input channel handle.
///
/// # Returns
/// Reconstructed OCaml `value`.
///
/// # Safety
/// Caller must pass a valid input channel handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_input_value(chan: CamlValue) -> CamlValue {
    crate::ffi::program_entry::marshal_input_value_from_channel(chan)
}

/// Computes payload byte length from the 20-byte `Marshal` header at `str_val[ofs]` (`stdlib/marshal.ml`).
///
/// # Arguments
/// * `str_val` - `String_tag` buffer `value`.
/// * `ofs` - Tagged byte offset.
///
/// # Returns
/// Tagged payload byte count.
///
/// # Safety
/// Caller must pass a live `String_tag` `str_val`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_marshal_string_data_size(
    str_val: CamlValue,
    ofs: CamlValue,
) -> CamlValue {
    // SAFETY: `String_tag` and `Bytes` share identical `String_tag` memory layout in `olang-rt`.
    unsafe { caml_marshal_data_size(str_val, ofs) }
}

/// Starts `Runtime_events` ring buffers and `<dir>/<pid>.events` shared-memory mapping (`Runtime_events.start`).
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_runtime_events_start() -> CamlValue {
    let ts = crate::runtime_events::monotonic_now_ns();
    let status = or_raise_invalid_arg(with_global_inner(|inner| {
        inner.events.ensure_host_mmap_configured();
        inner.events.start(ts)?;
        Ok(inner.events.status())
    }));
    crate::runtime_events::set_global_runtime_events_status_flag(status);
    to_c_val(RuntimeValue::UNIT)
}

/// Pauses `Runtime_events` ring buffers (`Runtime_events.pause`).
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_runtime_events_pause() -> CamlValue {
    let ts = crate::runtime_events::monotonic_now_ns();
    let status = or_raise_invalid_arg(with_global_inner(|inner| {
        inner.events.pause(ts)?;
        Ok(inner.events.status())
    }));
    crate::runtime_events::set_global_runtime_events_status_flag(status);
    to_c_val(RuntimeValue::UNIT)
}

/// Resumes `Runtime_events` ring buffers (`Runtime_events.resume`).
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_runtime_events_resume() -> CamlValue {
    let ts = crate::runtime_events::monotonic_now_ns();
    let status = or_raise_invalid_arg(with_global_inner(|inner| {
        inner.events.resume(ts)?;
        Ok(inner.events.status())
    }));
    crate::runtime_events::set_global_runtime_events_status_flag(status);
    to_c_val(RuntimeValue::UNIT)
}

/// Returns the active `<dir>/<pid>.events` shared-memory file path (`Runtime_events.path : unit -> string option`).
///
/// # Returns
/// `None` (`Val_int(0)`) when stopped/unmapped, or `Some "<dir>/<pid>.events"` when active.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_runtime_events_path() -> CamlValue {
    let path_opt = with_global_inner(|inner| {
        inner
            .events
            .active_mmap_path()
            .map(|p| p.to_string_lossy().into_owned())
    });
    let Some(path_str) = path_opt else {
        return to_c_val(RuntimeValue::from_i64_wrapping(0));
    };
    let str_rv = or_raise_invalid_arg(with_global_inner(|inner| {
        inner.major_heap.alloc_string(path_str.as_bytes())
    }));
    let some_blk = or_raise_invalid_arg(alloc_block_internal(1, 0, AllocTarget::MajorOnly));
    // SAFETY: `some_blk` is a 1-word tag-0 `Some` block.
    unsafe { write_block_words_unchecked(some_blk, &[str_rv.raw()]) };
    to_c_val(some_blk)
}

/// Decodes an OCaml `(string * int) option` cursor target (`None` or `Some (dir, pid)`).
///
/// # Arguments
/// * `target` - Raw OCaml `(string * int) option` value.
///
/// # Returns
/// `Ok(None)` for in-process `None`, or `Ok(Some((dir_path, pid)))` for external `Some (dir, pid)`.
///
/// # Errors
/// Returns [`OlangError`] if `target` is a malformed block or has a negative/overflowing PID.
fn decode_runtime_events_cursor_target(
    target: CamlValue,
) -> OlangResult<Option<(std::path::PathBuf, u32)>> {
    let rv = from_c_val(target);
    if rv.is_immediate() {
        return Ok(None);
    }
    // SAFETY: `rv` is a non-immediate `Some(pair)` block (`wosize >= 1`).
    let pair_rv = unsafe { rv.read_field(0)? };
    // SAFETY: `pair_rv` is a 2-tuple `(dir_string, tagged_pid)`.
    let dir_rv = unsafe { pair_rv.read_field(0)? };
    let pid_rv = unsafe { pair_rv.read_field(1)? };
    // SAFETY: `dir_rv` is an OCaml `String_tag` block.
    let dir_bytes = unsafe { dir_rv.string_bytes()? };
    let dir_str = String::from_utf8_lossy(dir_bytes).into_owned();
    let raw_pid = pid_rv.to_int63()?.raw();
    let parsed_pid = u32::try_from(raw_pid).map_err(|_| OlangError::RuntimeFault {
        subsystem: "runtime-events",
        reason: format!("invalid external cursor pid {raw_pid}"),
    })?;
    Ok(Some((std::path::PathBuf::from(dir_str), parsed_pid)))
}

/// Creates a `Runtime_events` consumer cursor (`Runtime_events.create_cursor`).
///
/// # Arguments
/// * `target` - Optional `(string * int) option` target (`None` attaches in-process rings; `Some (dir, pid)` attaches `<dir>/<pid>.events` via `SharedMmapPort`).
///
/// # Returns
/// Tagged cursor handle.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_runtime_events_create_cursor(target: CamlValue) -> CamlValue {
    let decoded = or_raise_invalid_arg(decode_runtime_events_cursor_target(target));
    let id = match decoded {
        None => with_global_inner(|inner| inner.events.create_cursor()),
        Some((dir, pid)) => or_raise_invalid_arg(with_global_inner(|inner| {
            inner.events.create_external_cursor(&dir, pid)
        })),
    };
    to_c_val(RuntimeValue::from_i64_wrapping(
        i64::try_from(id.0).unwrap_or(0),
    ))
}

/// Frees a `Runtime_events` consumer cursor (`Runtime_events.free_cursor`).
///
/// # Arguments
/// * `cur` - Tagged cursor handle.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Idempotent on any tagged cursor handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_runtime_events_free_cursor(cur: CamlValue) -> CamlValue {
    let cid = CursorId(u64::try_from(untag_c_int(cur).max(0)).unwrap_or(0));
    with_global_inner(|inner| inner.events.free_cursor(cid));
    to_c_val(RuntimeValue::UNIT)
}

/// Snapshots all domain rings into an OCaml `ring_view array` (`stdlib/runtime_events.ml`).
///
/// Each `ring_view` is a 5-field tag-0 record `{ dom_id; cap_words; tail_word; head_word; payload }`.
///
/// # Arguments
/// * `cur` - Tagged cursor handle.
///
/// # Returns
/// Allocated OCaml `ring_view array` `value`.
///
/// # Safety
/// Caller must pass a live tagged cursor handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_runtime_events_snapshot_rings(cur: CamlValue) -> CamlValue {
    let cid = CursorId(u64::try_from(untag_c_int(cur).max(0)).unwrap_or(0));
    let snaps = or_raise_invalid_arg(with_global_inner(|inner| {
        inner.events.snapshot_for_cursor(cid)
    }));
    if snaps.is_empty() {
        return to_c_val(RuntimeValue::atom(BlockTag::Structured(0)));
    }
    let mut rec_words = Vec::with_capacity(snaps.len());
    for (_, view) in &snaps {
        // SAFETY: Allocating boxed `int64` cursors and `Bytes` payload for `ring_view`.
        let tail_v =
            unsafe { crate::ffi::caml_copy_int64(i64::try_from(view.tail_word).unwrap_or(0)) };
        // SAFETY: Same for `head_word`.
        let head_v =
            unsafe { crate::ffi::caml_copy_int64(i64::try_from(view.head_word).unwrap_or(0)) };
        let payload_rv = or_raise_invalid_arg(with_global_inner(|inner| {
            inner.major_heap.alloc_string(&view.payload)
        }));
        let rec = or_raise_invalid_arg(alloc_block_internal(5, 0, AllocTarget::MajorOnly));
        let dom_rv = RuntimeValue::from_i64_wrapping(i64::try_from(view.domain_id).unwrap_or(0));
        let cap_rv = RuntimeValue::from_i64_wrapping(i64::try_from(view.cap_words).unwrap_or(0));
        // SAFETY: `rec` has 5 fields `{ dom_id; cap_words; tail_word; head_word; payload }`.
        unsafe {
            write_block_words_unchecked(
                rec,
                &[
                    dom_rv.raw(),
                    cap_rv.raw(),
                    from_c_val(tail_v).raw(),
                    from_c_val(head_v).raw(),
                    payload_rv.raw(),
                ],
            );
        }
        rec_words.push(rec.raw());
    }
    let arr = or_raise_invalid_arg(alloc_block_internal(
        rec_words.len(),
        0,
        AllocTarget::MajorOnly,
    ));
    // SAFETY: `arr` has `rec_words.len()` slots.
    unsafe { write_block_words_unchecked(arr, &rec_words) };
    to_c_val(arr)
}

/// Advances cursor `cur` for `dom_id` to `new_tail_val` (`stdlib/runtime_events.ml`, **`OSEC-2026-26`**).
///
/// # Arguments
/// * `cur` - Tagged cursor handle.
/// * `dom_id` - Tagged domain ID.
/// * `new_tail_val` - Boxed `int64` `value` holding updated monotonic word cursor.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass a live boxed `int64` `new_tail_val`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_runtime_events_advance_cursor(
    cur: CamlValue,
    dom_id: CamlValue,
    new_tail_val: CamlValue,
) -> CamlValue {
    let cid = CursorId(u64::try_from(untag_c_int(cur).max(0)).unwrap_or(0));
    let dom = usize::try_from(untag_c_int(dom_id).max(0)).unwrap_or(0);
    let tail_rv = from_c_val(new_tail_val);
    let ptr = or_raise_invalid_arg(tail_rv.as_block_ptr());
    // SAFETY: `new_tail_val` is a 2-word boxed `int64` custom block.
    let new_word = unsafe { ptr.add(1).read() };
    or_raise_invalid_arg(with_global_inner(|inner| {
        inner.events.advance_cursor(cid, dom, new_word)
    }));
    to_c_val(RuntimeValue::UNIT)
}

/// Emits a `Runtime_events.User` event into the calling domain's ring (`OSEC-2026-25`).
///
/// # Arguments
/// * `ev_id` - Tagged user event ID.
/// * `buf` - `String_tag` encoded byte buffer `value`.
/// * `len` - Tagged payload length (`<= 1024`).
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass a live `String_tag` `buf` with at least `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_runtime_events_user_write(
    ev_id: CamlValue,
    buf: CamlValue,
    len: CamlValue,
) -> CamlValue {
    let id_u32 = u32::try_from(untag_c_int(ev_id).max(0)).unwrap_or(0);
    let len_u = untag_nonneg_usize(
        len,
        "runtime-events",
        "negative user event length (OSEC-2026-25)",
    );
    let buf_rv = from_c_val(buf);
    // SAFETY: `buf_rv` is a live `String_tag` block.
    let all_bytes = or_raise_invalid_arg(unsafe { buf_rv.string_bytes() });
    let sub_res =
        all_bytes
            .get(..len_u)
            .map(<[u8]>::to_vec)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "runtime-events",
                reason: String::from("user event length exceeds buffer (OSEC-2026-25)"),
            });
    let sub = or_raise_invalid_arg(sub_res);
    let ds = ensure_thread_domain_ptr();
    // SAFETY: `ds` is non-null on the calling thread.
    let dom = unsafe { (*ds).domain_id_usize() };
    let ts = crate::runtime_events::monotonic_now_ns();
    let res = with_global_inner(|inner| {
        let ring = inner.events.domain_ring_mut(dom)?;
        ring.emit_user(ts, id_u32, &sub)?;
        inner.events.sync_mmap_if_dirty()
    });
    or_raise_invalid_arg(res);
    to_c_val(RuntimeValue::UNIT)
}
