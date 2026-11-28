// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Compiler-lowered `@olang_rt_*` ABI entrypoints and `Compare`/`Marshal`/`Runtime_events` C primitives.
//!
//! Connects LLVM IR emitted by `olang-lower-oml` and `stdlib/*.ml` `external` declarations
//! to `olang-rt`'s GC, closure applicator, fiber engine, `Marshal`, and `Runtime_events` services.

use std::ffi::c_void;
use std::ptr;

use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::BlockTag;

use crate::arch::{ArchCatchOutcome, MachineContext};
use crate::compare::{FloatNanPolicy, StructuralOrdering, compare_values, seeded_hash};
use crate::domain::{CamlDomainState, DomainId, DomainOutcome};
use crate::fiber::{
    ContinuationId, EffHandlerDecision, FiberId, FiberStepOutcome, FiberTrap, HandlerKind,
};
use crate::marshal::{
    MarshalOptions, marshal_data_size, marshal_to_buffer, marshal_to_vec, unmarshal_from_slice,
};
use crate::runtime_events::CursorId;
use crate::value::{DecodedHeader, RuntimeValue};

use super::{
    ActiveExnTrap, AllocTarget, alloc_block_internal, ensure_thread_domain_ptr, from_c_val,
    global_runtime, lookup_named_slot_val, or_raise_invalid_arg, promote_current_domain_minor,
    raise_named_with_rust_str, raise_raw_bucket_noreturn, to_c_val, untag_c_int, with_global_inner,
    with_thread_domain, write_block_words_unchecked,
};

/// Untags C integer `v` into a non-negative `usize`, raising `Invalid_argument` if negative or non-immediate.
///
/// # Arguments
/// * `v` - Tagged OCaml `int` C `value`.
/// * `subsystem` - Subsystem name for [`OlangError::RuntimeFault`].
/// * `reason` - Diagnostic reason on negative input.
///
/// # Returns
/// Non-negative `usize`.
fn untag_nonneg_usize(v: isize, subsystem: &'static str, reason: &'static str) -> usize {
    let raw = untag_c_int(v);
    let Ok(u) = usize::try_from(raw) else {
        return or_raise_invalid_arg(Err(OlangError::RuntimeFault {
            subsystem,
            reason: String::from(reason),
        }));
    };
    u
}

/// Default effect filter intercepting every performed effect on C-allocated fibers.
///
/// # Arguments
/// * `_eff` - Performed effect [`RuntimeValue`].
///
/// # Returns
/// [`EffHandlerDecision::Intercepted`].
const fn intercept_all_effects(_eff: RuntimeValue) -> EffHandlerDecision {
    EffHandlerDecision::Intercepted
}

/// Triggers minor GC promotion and STW safepoint polling when inline bump allocation overflows.
///
/// # Arguments
/// * `ds` - Executing domain's `*mut CamlDomainState` (or `NULL` to resolve via TLS).
/// * `byte_size` - Requested byte allocation that overflowed `young_limit`.
///
/// # Safety
/// Caller must have spilled live GC roots before calling `@olang_rt_call_gc`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_call_gc(ds: *mut CamlDomainState, byte_size: i64) {
    let _ = byte_size;
    let active_ds = if ds.is_null() {
        ensure_thread_domain_ptr()
    } else {
        ds
    };
    // SAFETY: `active_ds` is non-null and valid on the current thread.
    let dom = DomainId(unsafe { (*active_ds).domain_id });
    let _ = global_runtime().stw.poll_safepoint(dom);
    or_raise_invalid_arg(promote_current_domain_minor());
}

/// Allocates a major-heap block directly from an encoded `GcHeaderWord` (`@olang_rt_alloc_shr`).
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `header` - Encoded 64-bit `GcHeaderWord`.
///
/// # Returns
/// Raw 64-bit `RuntimeValue` block word.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_alloc_shr(ds: *mut CamlDomainState, header: i64) -> i64 {
    let _ = ds;
    let decoded = DecodedHeader::from_raw(header.cast_unsigned());
    let blk = or_raise_invalid_arg(alloc_block_internal(
        usize::try_from(decoded.wosize_words).unwrap_or(0),
        decoded.tag.to_byte(),
        AllocTarget::MajorOnly,
    ));
    blk.raw().cast_signed()
}

/// Allocates a flat `Double_array_tag` (`254`) block of `count` elements (`@olang_rt_alloc_double_array`).
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `count` - Element count (`>= 0`).
///
/// # Returns
/// Raw 64-bit `RuntimeValue` block word.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_alloc_double_array(ds: *mut CamlDomainState, count: i64) -> i64 {
    let _ = ds;
    let res = usize::try_from(count).map_err(|_| OlangError::RuntimeFault {
        subsystem: "alloc",
        reason: format!("negative float array count {count}"),
    });
    let len = or_raise_invalid_arg(res);
    // SAFETY: Delegating to `caml_alloc_float_array`.
    let c_val = unsafe { super::caml_alloc_float_array(len) };
    from_c_val(c_val).raw().cast_signed()
}

/// Resolves a public object method closure by 31-bit `tag_hash` with inline caching (`@olang_rt_lookup_method`).
///
/// Supports standard `Object_tag` dispatch tables (`[num_methods, _, cl_0, tag_0, cl_1, tag_1, ...]`).
///
/// # Arguments
/// * `obj` - Raw `Object_tag` (`248`) `RuntimeValue`.
/// * `tag_hash` - Untagged 31-bit method hash.
/// * `cache_slot` - Call-site inline cache identifier.
///
/// # Returns
/// Raw 64-bit method closure `RuntimeValue`.
///
/// # Safety
/// Caller must pass a live `Object_tag` block with a valid method table at `Field(obj, 0)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_lookup_method(obj: i64, tag_hash: i64, cache_slot: i64) -> i64 {
    let obj_rv = RuntimeValue::from_raw(obj.cast_unsigned());
    // SAFETY: Caller guarantees `obj_rv` is a live block with field 0 holding its method table.
    let vtable = or_raise_invalid_arg(unsafe { obj_rv.read_field(0) });
    if let Some(cached_cl) = with_global_inner(|inner| {
        inner
            .method_cache
            .get(&cache_slot)
            .and_then(|&(vt, cl)| (vt == vtable.raw()).then_some(cl))
    }) {
        return cached_cl;
    }
    let found = or_raise_invalid_arg(search_method_table(vtable, tag_hash));
    with_global_inner(|inner| {
        inner
            .method_cache
            .insert(cache_slot, (vtable.raw(), found.raw().cast_signed()));
    });
    found.raw().cast_signed()
}

/// Binary-searches a sorted `(closure_i, tag_i)` method dispatch table at `vtable`.
///
/// # Arguments
/// * `vtable` - Method dispatch table block (or direct `Closure_tag` block).
/// * `tag_hash` - Untagged 31-bit method hash.
///
/// # Returns
/// Resolved method closure [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `vtable` is malformed or `tag_hash` is absent.
fn search_method_table(vtable: RuntimeValue, tag_hash: i64) -> OlangResult<RuntimeValue> {
    // SAFETY: `vtable` is a live heap block (`[num_methods, reserved, cl_0, tag_0, ...]`).
    let hdr = unsafe { vtable.read_header()? };
    if hdr.tag == BlockTag::Closure {
        return Ok(vtable);
    }
    // SAFETY: Field 0 of method table holds tagged `num_methods`.
    let count_rv = unsafe { vtable.read_field(0)? };
    let count = usize::try_from(count_rv.to_int63()?.raw()).unwrap_or(0);
    let mut lo = 0_usize;
    let mut hi = count;
    while lo < hi {
        let mid = lo.saturating_add((hi.saturating_sub(lo)) / 2);
        let cl_slot = mid.saturating_mul(2).saturating_add(2);
        let tag_slot = cl_slot.saturating_add(1);
        // SAFETY: `read_field` bounds-checks `tag_slot` against `hdr.wosize_words`.
        let entry_tag = unsafe { vtable.read_field(tag_slot)? }.to_int63()?.raw();
        match entry_tag.cmp(&tag_hash) {
            core::cmp::Ordering::Equal => {
                // SAFETY: `cl_slot < tag_slot` is in bounds.
                return unsafe { vtable.read_field(cl_slot) };
            }
            core::cmp::Ordering::Less => lo = mid.saturating_add(1),
            core::cmp::Ordering::Greater => hi = mid,
        }
    }
    Err(OlangError::RuntimeFault {
        subsystem: "object",
        reason: format!("method tag hash {tag_hash} not found in dispatch table"),
    })
}

/// Invokes a saturated closure `code_addr` with `(ds, all_args[0..m])` (`1 <= m <= 6`).
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `code_addr` - Compiled closure code address.
/// * `all_args` - Captured environment words followed by explicit arguments.
///
/// # Returns
/// Raw `i64` return word.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on null `code_addr` or unsupported word count.
///
/// # Safety
/// Caller must ensure `code_addr` points to an `extern "C"` closure function matching `all_args.len()`.
unsafe fn call_closure_code(
    ds: *mut CamlDomainState,
    code_addr: usize,
    all_args: &[i64],
) -> OlangResult<i64> {
    if code_addr == 0 {
        return Err(OlangError::RuntimeFault {
            subsystem: "closure",
            reason: String::from("null closure code pointer"),
        });
    }
    match *all_args {
        [a0] => {
            // SAFETY: Saturated 1-word closure call `(ds, a0) -> i64`.
            let f = unsafe {
                core::mem::transmute::<usize, unsafe extern "C" fn(*mut CamlDomainState, i64) -> i64>(
                    code_addr,
                )
            };
            Ok(unsafe { f(ds, a0) })
        }
        [a0, a1] => {
            // SAFETY: Saturated 2-word closure call.
            let f = unsafe {
                core::mem::transmute::<
                    usize,
                    unsafe extern "C" fn(*mut CamlDomainState, i64, i64) -> i64,
                >(code_addr)
            };
            Ok(unsafe { f(ds, a0, a1) })
        }
        [a0, a1, a2] => {
            // SAFETY: Saturated 3-word closure call.
            let f = unsafe {
                core::mem::transmute::<
                    usize,
                    unsafe extern "C" fn(*mut CamlDomainState, i64, i64, i64) -> i64,
                >(code_addr)
            };
            Ok(unsafe { f(ds, a0, a1, a2) })
        }
        [a0, a1, a2, a3] => {
            // SAFETY: Saturated 4-word closure call.
            let f = unsafe {
                core::mem::transmute::<
                    usize,
                    unsafe extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64) -> i64,
                >(code_addr)
            };
            Ok(unsafe { f(ds, a0, a1, a2, a3) })
        }
        [a0, a1, a2, a3, a4] => {
            // SAFETY: Saturated 5-word closure call.
            let f = unsafe {
                core::mem::transmute::<
                    usize,
                    unsafe extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64, i64) -> i64,
                >(code_addr)
            };
            Ok(unsafe { f(ds, a0, a1, a2, a3, a4) })
        }
        [a0, a1, a2, a3, a4, a5] => {
            // SAFETY: Saturated 6-word closure call.
            let f = unsafe {
                core::mem::transmute::<
                    usize,
                    unsafe extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64, i64, i64) -> i64,
                >(code_addr)
            };
            Ok(unsafe { f(ds, a0, a1, a2, a3, a4, a5) })
        }
        _ => Err(OlangError::RuntimeFault {
            subsystem: "closure",
            reason: format!("unsupported total closure word count {}", all_args.len()),
        }),
    }
}

/// Applies `closure_bits` to `args` handling exact saturation, partial application, and over-application.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState` (or `NULL`).
/// * `closure_bits` - Raw `Closure_tag` `RuntimeValue` word.
/// * `args` - Non-empty argument slice.
///
/// # Returns
/// Raw return `RuntimeValue` word.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on malformed closures or arity errors.
///
/// # Safety
/// Caller must ensure `closure_bits` is a live `Closure_tag` block with valid code pointer.
unsafe fn apply_closure_slice(
    ds: *mut CamlDomainState,
    mut closure_bits: u64,
    mut args: &[i64],
) -> OlangResult<i64> {
    let active_ds = if ds.is_null() {
        ensure_thread_domain_ptr()
    } else {
        ds
    };

    loop {
        let cl_rv = RuntimeValue::from_raw(closure_bits);
        // SAFETY: Caller guarantees `cl_rv` is a live `Closure_tag` block.
        let hdr = unsafe { cl_rv.read_header()? };
        if hdr.tag != BlockTag::Closure || hdr.wosize_words < 2 {
            return Err(OlangError::RuntimeFault {
                subsystem: "closure",
                reason: String::from("apply: expected valid Closure_tag block"),
            });
        }
        let ptr = cl_rv.as_block_ptr()?;
        // SAFETY: `hdr.wosize_words >= 2` verified above.
        let code_word = unsafe { ptr.read() };
        // SAFETY: `hdr.wosize_words >= 2` verified above.
        let arity = usize::try_from(unsafe { ptr.add(1).read() }).unwrap_or(0);
        if arity == 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "closure",
                reason: String::from("apply: zero closure arity"),
            });
        }
        let env_len = usize::try_from(hdr.wosize_words)
            .unwrap_or(2)
            .saturating_sub(2);
        let mut captured = Vec::with_capacity(env_len.saturating_add(args.len()));
        for i in 0..env_len {
            // SAFETY: `2 + i < hdr.wosize_words`.
            captured.push(unsafe { ptr.add(i.saturating_add(2)).read().cast_signed() });
        }

        if args.len() < arity {
            captured.extend_from_slice(args);
            let new_arity = u64::try_from(arity.saturating_sub(args.len())).unwrap_or(1);
            let new_wosize = captured.len().saturating_add(2);
            let partial = alloc_block_internal(
                new_wosize,
                BlockTag::Closure.to_byte(),
                AllocTarget::YoungPreferred,
            )?;
            let p_ptr = partial.as_block_ptr()?;
            // SAFETY: `partial` has `captured.len() + 2` words.
            unsafe {
                p_ptr.write(code_word);
                p_ptr.add(1).write(new_arity);
                for (idx, &w) in captured.iter().enumerate() {
                    p_ptr.add(idx.saturating_add(2)).write(w.cast_unsigned());
                }
            }
            return Ok(partial.raw().cast_signed());
        }

        let (take, rest) = args.split_at(arity);
        captured.extend_from_slice(take);
        let code_addr = usize::try_from(code_word).unwrap_or(0);
        // SAFETY: Saturated invocation with `captured = [cap_0..cap_k, arg_0..arg_{arity-1}]`.
        let step_out = unsafe { call_closure_code(active_ds, code_addr, &captured)? };
        if rest.is_empty() {
            return Ok(step_out);
        }
        closure_bits = step_out.cast_unsigned();
        args = rest;
    }
}

/// Applies `closure` to 1 argument `arg` (`@olang_rt_apply1`).
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `closure` - Raw closure `RuntimeValue`.
/// * `arg` - Raw argument `RuntimeValue`.
///
/// # Returns
/// Raw return `RuntimeValue`.
///
/// # Safety
/// Caller must pass a live `Closure_tag` block `closure`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_apply1(ds: *mut CamlDomainState, closure: i64, arg: i64) -> i64 {
    let single = [arg];
    // SAFETY: Delegating to `apply_closure_slice`.
    or_raise_invalid_arg(unsafe { apply_closure_slice(ds, closure.cast_unsigned(), &single) })
}

/// Applies `closure` to `n` arguments at `args` (`@olang_rt_apply_n`).
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `closure` - Raw closure `RuntimeValue`.
/// * `n` - Argument count (`>= 1`).
/// * `args` - Pointer to `n` `i64` argument words.
///
/// # Returns
/// Raw return `RuntimeValue`.
///
/// # Safety
/// Caller must pass a live `Closure_tag` block and `n` readable `i64` words at `args`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_apply_n(
    ds: *mut CamlDomainState,
    closure: i64,
    n: i64,
    args: *const i64,
) -> i64 {
    let res = match usize::try_from(n) {
        Ok(cnt) if cnt > 0 && !args.is_null() => {
            // SAFETY: `args` is non-null with `cnt` elements per caller contract.
            let slice = unsafe { core::slice::from_raw_parts(args, cnt) };
            // SAFETY: `closure` and `slice` are valid live runtime words.
            unsafe { apply_closure_slice(ds, closure.cast_unsigned(), slice) }
        }
        _ => Err(OlangError::RuntimeFault {
            subsystem: "closure",
            reason: format!("invalid apply_n count {n} or null args"),
        }),
    };
    or_raise_invalid_arg(res)
}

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
    let res = match usize::try_from(num_args) {
        Ok(0) if addr != 0 => {
            // SAFETY: 0-arg C external call.
            let f = unsafe { core::mem::transmute::<usize, unsafe extern "C" fn() -> i64>(addr) };
            Ok(unsafe { f() })
        }
        Ok(cnt) if cnt <= 8 && addr != 0 && !arg_ptr.is_null() => {
            // SAFETY: `arg_ptr` is non-null with `cnt` elements.
            let s = unsafe { core::slice::from_raw_parts(arg_ptr, cnt) };
            // SAFETY: `addr` and `s` match caller's C external declaration.
            Ok(unsafe { dispatch_c_external(addr, s) })
        }
        _ => Err(OlangError::RuntimeFault {
            subsystem: "ffi",
            reason: format!("invalid olang_rt_c_call_gc num_args={num_args} or null fn/arg_ptr"),
        }),
    };
    or_raise_invalid_arg(res)
}

/// Dispatches a validated `1..=8`-argument C `external` call.
///
/// # Arguments
/// * `addr` - Non-zero C function address.
/// * `args` - Validated slice of `1..=8` arguments.
///
/// # Returns
/// Raw `i64` return word.
///
/// # Safety
/// Caller must ensure `addr` has the matching `1..=8`-arg `extern "C"` signature.
unsafe fn dispatch_c_external(addr: usize, args: &[i64]) -> i64 {
    match *args {
        [a0] => {
            let f =
                unsafe { core::mem::transmute::<usize, unsafe extern "C" fn(i64) -> i64>(addr) };
            unsafe { f(a0) }
        }
        [a0, a1] => {
            let f = unsafe {
                core::mem::transmute::<usize, unsafe extern "C" fn(i64, i64) -> i64>(addr)
            };
            unsafe { f(a0, a1) }
        }
        [a0, a1, a2] => {
            let f = unsafe {
                core::mem::transmute::<usize, unsafe extern "C" fn(i64, i64, i64) -> i64>(addr)
            };
            unsafe { f(a0, a1, a2) }
        }
        [a0, a1, a2, a3] => {
            let f = unsafe {
                core::mem::transmute::<usize, unsafe extern "C" fn(i64, i64, i64, i64) -> i64>(addr)
            };
            unsafe { f(a0, a1, a2, a3) }
        }
        [a0, a1, a2, a3, a4] => {
            let f = unsafe {
                core::mem::transmute::<usize, unsafe extern "C" fn(i64, i64, i64, i64, i64) -> i64>(
                    addr,
                )
            };
            unsafe { f(a0, a1, a2, a3, a4) }
        }
        [a0, a1, a2, a3, a4, a5] => {
            let f = unsafe {
                core::mem::transmute::<
                    usize,
                    unsafe extern "C" fn(i64, i64, i64, i64, i64, i64) -> i64,
                >(addr)
            };
            unsafe { f(a0, a1, a2, a3, a4, a5) }
        }
        [a0, a1, a2, a3, a4, a5, a6] => {
            let f = unsafe {
                core::mem::transmute::<
                    usize,
                    unsafe extern "C" fn(i64, i64, i64, i64, i64, i64, i64) -> i64,
                >(addr)
            };
            unsafe { f(a0, a1, a2, a3, a4, a5, a6) }
        }
        _ => {
            let mut buf = [0_i64; 8];
            for (dst, &src) in buf.iter_mut().zip(args.iter()) {
                *dst = src;
            }
            let [a0, a1, a2, a3, a4, a5, a6, a7] = buf;
            let f = unsafe {
                core::mem::transmute::<
                    usize,
                    unsafe extern "C" fn(i64, i64, i64, i64, i64, i64, i64, i64) -> i64,
                >(addr)
            };
            unsafe { f(a0, a1, a2, a3, a4, a5, a6, a7) }
        }
    }
}

/// Allocates a dynamic exception trap token on `ds` (`@olang_rt_push_exn_trap`).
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
        let trap = Box::new(ActiveExnTrap {
            ctx: MachineContext::zeroed(),
            prev_exn_handler: tctx.state.exn_handler,
            saved_local_roots: tctx.state.local_roots,
        });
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
        if let Some(trap) = tctx.dynamic_traps.remove(&tok) {
            tctx.state.exn_handler = trap.prev_exn_handler;
        }
    });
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

/// Allocates a continuation fiber stack (`@olang_rt_alloc_stack`).
///
/// # Arguments
/// * `ret_handler` - Value handler closure `RuntimeValue`.
/// * `exn_handler` - Exception handler closure `RuntimeValue`.
/// * `eff_handler` - Effect handler closure `RuntimeValue`.
///
/// # Returns
/// Opaque `*mut c_void` encoding [`FiberId`].
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_alloc_stack(
    ret_handler: i64,
    exn_handler: i64,
    eff_handler: i64,
) -> *mut c_void {
    let res = with_thread_domain(|ctx| {
        ctx.fibers_mut().and_then(|ft| {
            ft.alloc_stack(
                HandlerKind::Deep,
                intercept_all_effects,
                [
                    RuntimeValue::from_raw(ret_handler.cast_unsigned()),
                    RuntimeValue::from_raw(exn_handler.cast_unsigned()),
                    RuntimeValue::from_raw(eff_handler.cast_unsigned()),
                ],
            )
        })
    });
    let fid = or_raise_invalid_arg(res);
    ptr::without_provenance_mut::<c_void>(usize::try_from(fid.0).unwrap_or(0))
}

/// Enters `fiber` and invokes `fn_val(arg_val)` (`@olang_rt_runstack`).
///
/// # Arguments
/// * `fiber` - Opaque fiber handle from `olang_rt_alloc_stack`.
/// * `fn_val` - Body closure `RuntimeValue`.
/// * `arg_val` - Initial argument `RuntimeValue`.
///
/// # Returns
/// Result `RuntimeValue` word.
///
/// # Safety
/// Caller must pass a valid `fiber` handle and live `fn_val` closure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_runstack(fiber: *mut c_void, fn_val: i64, arg_val: i64) -> i64 {
    let fid = FiberId(u64::try_from(fiber.addr()).unwrap_or(0));
    let enter_res = with_thread_domain(|ctx| {
        // SAFETY: `fid` is validated inside `enter_runstack`.
        ctx.fibers_mut()
            .and_then(|ft| unsafe { ft.enter_runstack(fid) })
    });
    or_raise_invalid_arg(enter_res);
    let ds = ensure_thread_domain_ptr();
    // SAFETY: Executing `fn_val(arg_val)` on active fiber.
    let body_res = unsafe { olang_rt_apply1(ds, fn_val, arg_val) };
    let _ = with_thread_domain(|ctx| {
        ctx.fibers_mut().and_then(|ft| {
            // SAFETY: Completing active fiber `fid`.
            unsafe {
                ft.complete_active_fiber(DomainOutcome::Returned(RuntimeValue::from_raw(
                    body_res.cast_unsigned(),
                )))
            }
        })
    });
    body_res
}

/// Resumes one-shot continuation `cont` with `fn_val(arg_val)` (`@olang_rt_resume`).
///
/// # Arguments
/// * `cont` - Opaque [`ContinuationId`] handle.
/// * `fn_val` - Resumption closure `RuntimeValue`.
/// * `arg_val` - Argument `RuntimeValue`.
///
/// # Returns
/// Result `RuntimeValue` word.
///
/// # Safety
/// Raises `Effect.Continuation_already_resumed` if `cont` was already consumed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_resume(cont: *mut c_void, fn_val: i64, arg_val: i64) -> i64 {
    let kid = ContinuationId(u64::try_from(cont.addr()).unwrap_or(0));
    let res = with_thread_domain(|ctx| {
        // SAFETY: `resume` enforces atomic one-shot consumption on `kid`.
        ctx.fibers_mut().and_then(|ft| unsafe {
            ft.resume(kid, RuntimeValue::from_raw(arg_val.cast_unsigned()), None)
        })
    });
    let step = or_raise_invalid_arg(res);
    if matches!(
        step,
        Some(FiberStepOutcome::Trapped(
            FiberTrap::ContinuationAlreadyResumed
        ))
    ) {
        let tag = lookup_named_slot_val("Effect.Continuation_already_resumed")
            .unwrap_or(RuntimeValue::UNIT);
        // SAFETY: Raising `Effect.Continuation_already_resumed` across active trap.
        unsafe { super::caml_raise_constant(to_c_val(tag)) };
    }
    let ds = ensure_thread_domain_ptr();
    // SAFETY: Applying resumption thunk `fn_val(arg_val)`.
    let body_res = unsafe { olang_rt_apply1(ds, fn_val, arg_val) };
    let _ = with_thread_domain(|ctx| {
        ctx.fibers_mut().and_then(|ft| {
            // SAFETY: Completing resumed leaf fiber on normal return.
            unsafe {
                ft.complete_active_fiber(DomainOutcome::Returned(RuntimeValue::from_raw(
                    body_res.cast_unsigned(),
                )))
            }
        })
    });
    body_res
}

/// Performs algebraic effect `eff_val` (`@olang_rt_perform`).
///
/// # Arguments
/// * `ds` - Domain pointer (`*mut c_void`).
/// * `eff_val` - Effect value.
///
/// # Returns
/// Captured continuation ID word, or raises `Effect.Unhandled` when at root fiber.
///
/// # Safety
/// Must execute inside an active exception trap when unhandled.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_perform(ds: *mut c_void, eff_val: i64) -> i64 {
    let _ = ds;
    let res = with_thread_domain(|ctx| {
        // SAFETY: Performing `eff_val` on active fiber in `FiberTable`.
        ctx.fibers_mut()
            .and_then(|ft| unsafe { ft.perform(RuntimeValue::from_raw(eff_val.cast_unsigned())) })
    });
    let outcome = or_raise_invalid_arg(res);
    if let FiberStepOutcome::EffectIntercepted { continuation, .. } = outcome {
        i64::try_from(continuation.0).unwrap_or(0)
    } else {
        let tag = lookup_named_slot_val("Effect.Unhandled").unwrap_or(RuntimeValue::UNIT);
        // SAFETY: Raising `(Effect.Unhandled, eff_val)`.
        unsafe {
            super::caml_raise_with_arg(to_c_val(tag), isize::from_ne_bytes(eff_val.to_ne_bytes()))
        }
    }
}

/// Discontinues one-shot continuation `cont` with `exn_val` (`@olang_rt_discontinue`).
///
/// # Arguments
/// * `cont` - Opaque [`ContinuationId`] handle.
/// * `exn_val` - Exception packet `RuntimeValue`.
///
/// # Returns
/// Raises `Effect.Continuation_already_resumed` if already consumed, otherwise raises `exn_val`.
///
/// # Safety
/// Must execute inside an active exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_discontinue(cont: *mut c_void, exn_val: i64) -> i64 {
    let kid = ContinuationId(u64::try_from(cont.addr()).unwrap_or(0));
    let res = with_thread_domain(|ctx| {
        // SAFETY: `discontinue` atomically consumes `kid`.
        ctx.fibers_mut().and_then(|ft| unsafe {
            ft.discontinue(kid, RuntimeValue::from_raw(exn_val.cast_unsigned()), None)
        })
    });
    let step = or_raise_invalid_arg(res);
    if matches!(
        step,
        Some(FiberStepOutcome::Trapped(
            FiberTrap::ContinuationAlreadyResumed
        ))
    ) {
        let tag = lookup_named_slot_val("Effect.Continuation_already_resumed")
            .unwrap_or(RuntimeValue::UNIT);
        // SAFETY: Raising `Effect.Continuation_already_resumed`.
        unsafe { super::caml_raise_constant(to_c_val(tag)) };
    }
    // SAFETY: Raising discontinued `exn_val`.
    unsafe { raise_raw_bucket_noreturn(exn_val.cast_unsigned()) }
}

/// Reperforms unhandled `eff_val` together with `cont` to the parent fiber (`@olang_rt_reperform`).
///
/// # Arguments
/// * `cont` - Opaque [`ContinuationId`] handle.
/// * `eff_val` - Effect value.
///
/// # Returns
/// Forwarded continuation handle or raises `Effect.Unhandled` at root fiber.
///
/// # Safety
/// Must execute inside an active exception trap when reaching root fiber.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_reperform(cont: *mut c_void, eff_val: i64) -> i64 {
    let kid = ContinuationId(u64::try_from(cont.addr()).unwrap_or(0));
    let res = with_thread_domain(|ctx| {
        // SAFETY: `reperform` chains `kid` and walks up to parent handler.
        ctx.fibers_mut().and_then(|ft| unsafe {
            ft.reperform(RuntimeValue::from_raw(eff_val.cast_unsigned()), kid)
        })
    });
    let outcome = or_raise_invalid_arg(res);
    if let FiberStepOutcome::EffectIntercepted { continuation, .. } = outcome {
        i64::try_from(continuation.0).unwrap_or(0)
    } else {
        let tag = lookup_named_slot_val("Effect.Unhandled").unwrap_or(RuntimeValue::UNIT);
        // SAFETY: Raising `(Effect.Unhandled, eff_val)`.
        unsafe {
            super::caml_raise_with_arg(to_c_val(tag), isize::from_ne_bytes(eff_val.to_ne_bytes()))
        }
    }
}

/// Spawns an OS domain thread executing `closure(Val_unit)` (`@olang_rt_domain_spawn`).
///
/// # Arguments
/// * `closure` - 1-arg `unit -> 'a` closure `RuntimeValue`.
///
/// # Returns
/// Boxed `Custom_tag` handle wrapping the spawned OS thread `JoinHandle`.
///
/// # Safety
/// Caller must pass a live `Closure_tag` block `closure`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_domain_spawn(closure: i64) -> i64 {
    let _ = promote_current_domain_minor();
    let handle = std::thread::spawn(move || {
        let _ = ensure_thread_domain_ptr();
        let outcome = super::catch_caml_exception(|| {
            let ds = ensure_thread_domain_ptr();
            // SAFETY: Applying `closure(Val_unit)` on child OS thread.
            let res =
                unsafe { olang_rt_apply1(ds, closure, RuntimeValue::UNIT.raw().cast_signed()) };
            RuntimeValue::from_raw(res.cast_unsigned())
        });
        let _ = promote_current_domain_minor();
        outcome
    });
    let boxed_handle = Box::into_raw(Box::new(handle));
    let handle_addr = i64::try_from(boxed_handle.addr()).unwrap_or(0);
    // SAFETY: Boxing raw pointer address as `int64` custom handle.
    let c_val = unsafe { super::caml_copy_int64(handle_addr) };
    from_c_val(c_val).raw().cast_signed()
}

/// Joins a domain handle returned by [`olang_rt_domain_spawn`], returning its value or re-raising
/// its uncaught exception (`@olang_rt_domain_join`).
///
/// # Arguments
/// * `handle` - Handle returned by `olang_rt_domain_spawn`.
///
/// # Returns
/// Child domain's returned `RuntimeValue`.
///
/// # Safety
/// Must be called once per `handle` inside an active exception trap if child raised.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_domain_join(handle: i64) -> i64 {
    let rv = RuntimeValue::from_raw(handle.cast_unsigned());
    let ptr = or_raise_invalid_arg(rv.as_block_ptr());
    // SAFETY: `handle` is a 2-word `int64` block holding `Box<JoinHandle<ArchCatchOutcome>>` at word 1.
    let raw_addr = usize::try_from(unsafe { ptr.add(1).read() }).unwrap_or(0);
    if raw_addr == 0 {
        raise_named_with_rust_str(
            "Invalid_argument",
            "Domain.join: null or already joined handle",
        );
    }
    let join_ptr =
        ptr::with_exposed_provenance_mut::<std::thread::JoinHandle<ArchCatchOutcome>>(raw_addr);
    // SAFETY: Reclaiming `Box` created in `olang_rt_domain_spawn` and zeroing word 1 against double-join.
    let jh = unsafe {
        ptr.add(1).write(0);
        *Box::from_raw(join_ptr)
    };
    let Ok(outcome) = jh.join() else {
        raise_named_with_rust_str("Failure", "Domain.join: child thread panicked");
    };
    match outcome {
        ArchCatchOutcome::Returned(bits) => bits.cast_signed(),
        ArchCatchOutcome::Raised(exn_bits) => {
            // SAFETY: Re-raising child domain's uncaught exception in joining domain!
            unsafe { raise_raw_bucket_noreturn(exn_bits) }
        }
    }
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
pub unsafe extern "C" fn caml_compare(v1: isize, v2: isize) -> isize {
    // SAFETY: Caller guarantees `v1` and `v2` are live values.
    let ord = or_raise_invalid_arg(unsafe {
        compare_values(from_c_val(v1), from_c_val(v2), FloatNanPolicy::TotalOrder)
    });
    to_c_val(RuntimeValue::from_i64_wrapping(ord.to_total_i64()))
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
pub unsafe extern "C" fn caml_equal(v1: isize, v2: isize) -> isize {
    // SAFETY: Caller guarantees `v1` and `v2` are live values.
    let ord = or_raise_invalid_arg(unsafe {
        compare_values(from_c_val(v1), from_c_val(v2), FloatNanPolicy::Ieee754)
    });
    to_c_val(RuntimeValue::from_bool(ord == StructuralOrdering::Equal))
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
pub unsafe extern "C" fn caml_notequal(v1: isize, v2: isize) -> isize {
    // SAFETY: Caller guarantees `v1` and `v2` are live values.
    let ord = or_raise_invalid_arg(unsafe {
        compare_values(from_c_val(v1), from_c_val(v2), FloatNanPolicy::Ieee754)
    });
    to_c_val(RuntimeValue::from_bool(ord != StructuralOrdering::Equal))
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
pub unsafe extern "C" fn caml_lessthan(v1: isize, v2: isize) -> isize {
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
pub unsafe extern "C" fn caml_lessequal(v1: isize, v2: isize) -> isize {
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
pub unsafe extern "C" fn caml_greaterthan(v1: isize, v2: isize) -> isize {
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
pub unsafe extern "C" fn caml_greaterequal(v1: isize, v2: isize) -> isize {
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
pub unsafe extern "C" fn caml_hash(count: isize, limit: isize, seed: isize, obj: isize) -> isize {
    let c = usize::try_from(untag_c_int(count).max(0)).unwrap_or(0);
    let l = usize::try_from(untag_c_int(limit).max(0)).unwrap_or(0);
    let [s0, s1, s2, s3, ..] = untag_c_int(seed).to_le_bytes();
    let seed_u32 = u32::from_le_bytes([s0, s1, s2, s3]);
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
unsafe fn parse_marshal_flag_list(mut list_val: RuntimeValue) -> OlangResult<MarshalOptions> {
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
pub unsafe extern "C" fn caml_output_value_to_bytes(v: isize, flags: isize) -> isize {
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
pub unsafe extern "C" fn caml_output_value_to_string(v: isize, flags: isize) -> isize {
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
    buff: isize,
    ofs: isize,
    len: isize,
    v: isize,
    flags: isize,
) -> isize {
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
pub unsafe extern "C" fn caml_input_value_from_bytes(buff: isize, ofs: isize) -> isize {
    let ofs_u = untag_nonneg_usize(ofs, "marshal", "negative Marshal offset (OSEC-2026-23)");
    let buff_rv = from_c_val(buff);
    // SAFETY: `buff_rv` is a live `String_tag` block; copy bytes before locking `major_heap`.
    let bytes = or_raise_invalid_arg(unsafe { buff_rv.string_bytes() }).to_vec();
    let val = or_raise_invalid_arg(with_global_inner(|inner| {
        unmarshal_from_slice(&bytes, ofs_u, &mut inner.major_heap)
    }));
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
pub unsafe extern "C" fn caml_input_value_from_string(str_val: isize, ofs: isize) -> isize {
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
pub unsafe extern "C" fn caml_marshal_data_size(buff: isize, ofs: isize) -> isize {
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

/// Starts `Runtime_events` ring buffers (`Runtime_events.start`).
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_runtime_events_start() -> isize {
    or_raise_invalid_arg(with_global_inner(|inner| inner.events.start(1)));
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
pub unsafe extern "C" fn caml_runtime_events_pause() -> isize {
    or_raise_invalid_arg(with_global_inner(|inner| inner.events.pause(2)));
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
pub unsafe extern "C" fn caml_runtime_events_resume() -> isize {
    or_raise_invalid_arg(with_global_inner(|inner| inner.events.resume(3)));
    to_c_val(RuntimeValue::UNIT)
}

/// Creates a `Runtime_events` consumer cursor (`Runtime_events.create_cursor`).
///
/// # Arguments
/// * `target` - Optional `(string * int) option` target (`None` attaches in-process rings).
///
/// # Returns
/// Tagged cursor handle.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_runtime_events_create_cursor(target: isize) -> isize {
    let _ = target;
    let id = with_global_inner(|inner| inner.events.create_cursor());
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
pub unsafe extern "C" fn caml_runtime_events_free_cursor(cur: isize) -> isize {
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
pub unsafe extern "C" fn caml_runtime_events_snapshot_rings(cur: isize) -> isize {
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
        let tail_v = unsafe { super::caml_copy_int64(i64::try_from(view.tail_word).unwrap_or(0)) };
        // SAFETY: Same for `head_word`.
        let head_v = unsafe { super::caml_copy_int64(i64::try_from(view.head_word).unwrap_or(0)) };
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
    cur: isize,
    dom_id: isize,
    new_tail_val: isize,
) -> isize {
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
    ev_id: isize,
    buf: isize,
    len: isize,
) -> isize {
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
    let dom = unsafe { (*ds).domain_id };
    let res = with_global_inner(|inner| {
        inner
            .events
            .domain_ring_mut(dom)
            .and_then(|ring| ring.emit_user(10, id_u32, &sub))
    });
    or_raise_invalid_arg(res);
    to_c_val(RuntimeValue::UNIT)
}
