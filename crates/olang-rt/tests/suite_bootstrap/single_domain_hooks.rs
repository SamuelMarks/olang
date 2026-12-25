// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: specs/08-runtime-representation-and-ffi.md#c-foreign-function-interface
//! Isolated-process coverage for single- vs multi-domain `caml_modify` and `Domain` / `DLS` hooks.

use std::ffi::CString;
use std::ptr;

use olang_error::{OlangError, OlangResult};
use olang_rt::domain::CamlDomainState;
use olang_rt::ffi::program_entry::olang_rt_stdlib_prim;
use olang_rt::ffi::runtime_ops::{
    olang_rt_dls_get, olang_rt_dls_set, olang_rt_domain_join, olang_rt_domain_spawn,
    olang_rt_lookup_method,
};
use olang_rt::ffi::{
    caml_alloc_shr, caml_alloc_small, caml_c_thread_register, caml_c_thread_unregister,
    caml_copy_string, caml_domain_state_ptr, caml_modify, from_c_val, write_block_words_unchecked,
};
use olang_rt::value::RuntimeValue;

/// Non-panicking assertion helper for `OlangResult<()>` tests.
///
/// # Arguments
/// * `cond` - Condition expected to hold.
/// * `msg` - Failure reason when `cond` is `false`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `!cond`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "domain_hooks_test",
            reason: msg.to_owned(),
        })
    }
}

/// Encodes a signed `i64` into raw tagged `RuntimeValue` `i64` bits.
///
/// # Arguments
/// * `n` - Signed integer to tag.
///
/// # Returns
/// Tagged OCaml integer word.
const fn tag_int(n: i64) -> i64 {
    RuntimeValue::from_i64_wrapping(n).raw().cast_signed()
}

/// Converts a thin C function pointer to its `usize` code address without `as` casts.
///
/// # Arguments
/// * `func` - Function pointer (`size_of::<F>() == size_of::<usize>()`).
///
/// # Returns
/// Raw code address.
const fn fn_addr<F: Copy>(func: F) -> usize {
    const { assert!(size_of::<F>() == size_of::<usize>()) };
    // SAFETY: Thin `extern "C" fn` pointers have pointer-width layout.
    unsafe { ptr::from_ref(&func).cast::<usize>().read() }
}

/// Builds an uncaptured `Closure_tag` (`247`) block with `code_addr` and `arity`.
///
/// # Arguments
/// * `code_addr` - Compiled closure function address.
/// * `arity` - Positive parameter arity (`>= 1`).
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits of the allocated closure.
fn mk_closure_arity(code_addr: usize, arity: u64) -> i64 {
    // SAFETY: Allocating a 2-word `Closure_tag` block in the shared major heap.
    let blk = from_c_val(unsafe { caml_alloc_shr(2, 247) });
    let code_u64 = u64::try_from(code_addr).unwrap_or(0);
    let info_u64 = (arity << 1) | 1;
    // SAFETY: Initializing `[code_ptr, closinfo]` on the fresh 2-word block.
    unsafe { write_block_words_unchecked(blk, &[code_u64, info_u64]) };
    blk.raw().cast_signed()
}

/// Synthetic `Domain.spawn` hook returning `Val_int(501)`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_thunk` - Spawned closure word.
///
/// # Returns
/// Tagged `501`.
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
const unsafe extern "C" fn hook_spawn_fn(_ds: *mut CamlDomainState, _thunk: i64) -> i64 {
    tag_int(501)
}

/// Synthetic `Domain.join` hook returning `handle` unchanged.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `handle` - Domain handle word.
///
/// # Returns
/// `handle`.
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
const unsafe extern "C" fn hook_join_fn(_ds: *mut CamlDomainState, handle: i64) -> i64 {
    handle
}

/// Synthetic `Domain.DLS.get` hook returning `Val_int(707)`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_key` - DLS key word.
///
/// # Returns
/// Tagged `707`.
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
const unsafe extern "C" fn hook_dls_get_fn(_ds: *mut CamlDomainState, _key: i64) -> i64 {
    tag_int(707)
}

/// Synthetic 2-argument `Domain.DLS.set` hook returning `Val_unit`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_key` - DLS key word.
/// * `_val` - Replacement value word.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
const unsafe extern "C" fn hook_dls_set_fn(_ds: *mut CamlDomainState, _key: i64, _val: i64) -> i64 {
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Exercises `olang_rt_lookup_method` cache miss, deterministic cache hit, and vtable-mismatch eviction
/// in an isolated single-test process free of concurrent GC cache invalidations.
///
/// # Errors
/// Returns [`OlangError`] if method lookup or inline-cache verification fails.
fn verify_isolated_method_cache_hit_and_vtable_mismatch() -> OlangResult<()> {
    let getter_cb: unsafe extern "C" fn(*mut CamlDomainState, i64) -> i64 = hook_dls_get_fn;
    let cl_a = mk_closure_arity(fn_addr(getter_cb), 1).cast_unsigned();
    let cl_b = mk_closure_arity(fn_addr(getter_cb), 1).cast_unsigned();
    // SAFETY: Allocating two 4-word vtables `[1, 0, cl, tag=20]` and two `Object_tag` (`248`) blocks.
    unsafe {
        let vt_a = from_c_val(caml_alloc_shr(4, 0));
        write_block_words_unchecked(
            vt_a,
            &[
                tag_int(1).cast_unsigned(),
                tag_int(0).cast_unsigned(),
                cl_a,
                tag_int(20).cast_unsigned(),
            ],
        );
        let vt_b = from_c_val(caml_alloc_shr(4, 0));
        write_block_words_unchecked(
            vt_b,
            &[
                tag_int(1).cast_unsigned(),
                tag_int(0).cast_unsigned(),
                cl_b,
                tag_int(20).cast_unsigned(),
            ],
        );
        let obj_a = from_c_val(caml_alloc_shr(2, 248));
        write_block_words_unchecked(obj_a, &[vt_a.raw(), tag_int(1).cast_unsigned()]);
        let obj_b = from_c_val(caml_alloc_shr(2, 248));
        write_block_words_unchecked(obj_b, &[vt_b.raw(), tag_int(2).cast_unsigned()]);

        let miss_a = olang_rt_lookup_method(obj_a.raw().cast_signed(), 20, 7001);
        let hit_a = olang_rt_lookup_method(obj_a.raw().cast_signed(), 20, 7001);
        let mismatch_b = olang_rt_lookup_method(obj_b.raw().cast_signed(), 20, 7001);
        let hit_b = olang_rt_lookup_method(obj_b.raw().cast_signed(), 20, 7001);
        check(
            miss_a == cl_a.cast_signed()
                && hit_a == miss_a
                && mismatch_b == cl_b.cast_signed()
                && hit_b == mismatch_b,
            "isolated olang_rt_lookup_method hit and vtable mismatch",
        )
    }
}

/// Deterministically covers single- vs multi-domain `caml_modify` and `None` vs `Some` `domain_hooks`.
///
/// # Errors
/// Returns [`OlangError`] if any write-barrier or `Domain` / `DLS` assertion fails.
pub(super) fn single_domain_barrier_and_domain_hooks_covered() -> OlangResult<()> {
    // SAFETY: Attaching the sole initial domain (`NEXT_THREAD_DOMAIN_ID == 1`).
    unsafe {
        let _ = caml_domain_state_ptr();
        let shr_cell = caml_alloc_shr(1, 0);
        let y_first = caml_alloc_small(1, 0);
        caml_modify(from_c_val(shr_cell).as_block_ptr()?.cast::<i64>(), y_first);
    }

    let attached_second = std::thread::spawn(|| {
        // SAFETY: Attaching and detaching a second OS thread increments `NEXT_THREAD_DOMAIN_ID` to `2`.
        unsafe {
            let r = caml_c_thread_register();
            let u = caml_c_thread_unregister();
            r == 1 && u == 1
        }
    })
    .join()
    .unwrap_or(false);
    check(attached_second, "second thread domain registration")?;

    // SAFETY: Exercising multi-domain `caml_modify` and `None`/`Some` `domain_hooks` dispatch.
    unsafe {
        let shr_cell = caml_alloc_shr(1, 0);
        let y_val = caml_alloc_small(1, 0);
        let y_dst = caml_alloc_small(1, 0);
        caml_modify(from_c_val(shr_cell).as_block_ptr()?.cast::<i64>(), 1);
        caml_modify(from_c_val(y_dst).as_block_ptr()?.cast::<i64>(), y_val);
        caml_modify(from_c_val(shr_cell).as_block_ptr()?.cast::<i64>(), y_val);

        let dls_key = from_c_val(caml_alloc_shr(1, 0));
        write_block_words_unchecked(dls_key, &[tag_int(11).cast_unsigned()]);
        let key_bits = dls_key.raw().cast_signed();
        check(olang_rt_dls_get(key_bits) == tag_int(11), "dls_get None")?;
        check(
            olang_rt_dls_set(key_bits, tag_int(22)) == RuntimeValue::UNIT.raw().cast_signed(),
            "dls_set None",
        )?;
        check(olang_rt_dls_get(key_bits) == tag_int(22), "dls_get updated")?;

        let spawn_cb: unsafe extern "C" fn(*mut CamlDomainState, i64) -> i64 = hook_spawn_fn;
        let join_cb: unsafe extern "C" fn(*mut CamlDomainState, i64) -> i64 = hook_join_fn;
        let get_cb: unsafe extern "C" fn(*mut CamlDomainState, i64) -> i64 = hook_dls_get_fn;
        let set_cb: unsafe extern "C" fn(*mut CamlDomainState, i64, i64) -> i64 = hook_dls_set_fn;
        let hooks = [
            mk_closure_arity(fn_addr(spawn_cb), 1),
            mk_closure_arity(fn_addr(join_cb), 1),
            mk_closure_arity(fn_addr(get_cb), 1),
            mk_closure_arity(fn_addr(set_cb), 2),
        ];
        let hook_cstr = CString::new("caml_domain_register_hooks").unwrap_or_default();
        let hook_name_val = from_c_val(caml_copy_string(hook_cstr.as_ptr()))
            .raw()
            .cast_signed();
        let _ = olang_rt_stdlib_prim(hook_name_val, 4, hooks.as_ptr());

        let spawned = olang_rt_domain_spawn(RuntimeValue::UNIT.raw().cast_signed());
        let joined = olang_rt_domain_join(spawned);
        let hooked_get = olang_rt_dls_get(key_bits);
        let hooked_set = olang_rt_dls_set(key_bits, tag_int(33));
        check(
            spawned == tag_int(501)
                && joined == tag_int(501)
                && hooked_get == tag_int(707)
                && hooked_set == RuntimeValue::UNIT.raw().cast_signed(),
            "hooked spawn/join/dls_get/dls_set",
        )?;
    }
    verify_isolated_method_cache_hit_and_vtable_mismatch()
}
