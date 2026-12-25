// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Float-array/shr allocation, PAP closure constructors, fiber/domain entrypoints, and `Atomic` write barriers.

#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
use crate::arch::ArchCatchOutcome;
use crate::domain::{AbiPtr64, CamlDomainState};
use crate::ffi::{
    AllocTarget, CamlValue, alloc_block_internal, ensure_thread_domain_ptr, from_c_val,
    global_runtime, or_raise_invalid_arg, promote_current_domain_minor, raise_named_with_rust_str,
    untag_c_int, with_global_inner, with_thread_domain,
};
#[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
use crate::ffi::{raise_raw_bucket_noreturn, with_global_roots_write};
use crate::ports::{
    DomainThreadingSupport, SINGLE_THREADED_WASM_SPAWN_ERR, active_domain_threading_support,
};
use crate::value::{DecodedHeader, RuntimeValue};
use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::BlockTag;
use std::ffi::c_void;
use std::ptr;

use super::{InlineArgBuffer, apply_closure_slice, olang_rt_apply1};

/// Untags C integer `v` into a non-negative `usize`, raising `Invalid_argument` if negative or non-immediate.
///
/// # Arguments
/// * `v` - Tagged OCaml `int` 64-bit C `value`.
/// * `subsystem` - Subsystem name for [`OlangError::RuntimeFault`].
/// * `reason` - Diagnostic reason on negative input.
///
/// # Returns
/// Non-negative `usize`.
pub(super) fn untag_nonneg_usize(
    v: CamlValue,
    subsystem: &'static str,
    reason: &'static str,
) -> usize {
    let raw = untag_c_int(v);
    let Ok(u) = usize::try_from(raw) else {
        return or_raise_invalid_arg(Err(OlangError::RuntimeFault {
            subsystem,
            reason: String::from(reason),
        }));
    };
    u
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
    let sp_anchor: u64 = 0;
    let caller_sp = (&raw const sp_anchor).addr();
    crate::ffi::fiber_engine::run_on_domain_c_stack(|| {
        let active_ds = if ds.is_null() {
            ensure_thread_domain_ptr()
        } else {
            ds
        };
        with_thread_domain(|tctx| {
            tctx.last_safepoint_sp
                .store(caller_sp, std::sync::atomic::Ordering::Release);
        });
        // SAFETY: `active_ds` is non-null and valid on the current thread.
        let dom = unsafe { (*active_ds).domain_id_typed() };
        let _ = global_runtime().stw.poll_safepoint(dom);
        if crate::ffi::memprof::try_advance_inline_memprof_trigger_at_safepoint(byte_size) {
            crate::ffi::signals::poll_and_deliver_pending_signals();
            return;
        }
        crate::ffi::memprof::drain_pending_memprof_samples_at_safepoint();
        or_raise_invalid_arg(promote_current_domain_minor());
        crate::ffi::maybe_trigger_auto_major_at_safepoint(caller_sp);
        crate::ffi::signals::poll_and_deliver_pending_signals();
    });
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
    let res = u64::try_from(count).map_err(|_| OlangError::RuntimeFault {
        subsystem: "alloc",
        reason: format!("negative float array count {count}"),
    });
    let len = or_raise_invalid_arg(res);
    // SAFETY: Delegating to `caml_alloc_float_array`.
    let c_val = unsafe { crate::ffi::caml_alloc_float_array(len) };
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
    let cache_key = (cache_slot, tag_hash);
    if let Some(cached_cl) = with_global_inner(|inner| {
        inner
            .method_cache
            .get(&cache_key)
            .and_then(|&(vt, cl)| (vt == vtable.raw()).then_some(cl))
    }) {
        return cached_cl;
    }
    let found = or_raise_invalid_arg(search_method_table(vtable, tag_hash));
    with_global_inner(|inner| {
        inner
            .method_cache
            .insert(cache_key, (vtable.raw(), found.raw().cast_signed()));
    });
    found.raw().cast_signed()
}

/// Registers a module-private 2-word `{ last_vtable, cached_closure }` inline method cache global
/// so minor and major GC cycles reset it to `[0, 0]` (`@olang_rt_note_inline_method_cache`).
///
/// # Arguments
/// * `slot_ptr` - Address of a static 2-word `[u64; 2]` inline method cache global.
///
/// # Safety
/// Caller must pass the base pointer of a valid static 16-byte (`[u64; 2]`) global variable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_note_inline_method_cache(slot_ptr: *mut u64) {
    let addr = slot_ptr.expose_provenance();
    with_global_inner(|inner| {
        let _ = inner.inline_method_cache_slots.insert(addr);
    });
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
pub(in crate::ffi) fn search_method_table(
    vtable: RuntimeValue,
    tag_hash: i64,
) -> OlangResult<RuntimeValue> {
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

/// Bit 62 of `closinfo` (`Field(clos, 1)`) marking closures whose `code_ptr` uses the
/// uniform `(ds, clos_ptr, arg_0, ..., arg_{arity-1}) -> val` direct entry ABI.
pub const UNIFORM_CLOS_ABI_TAG_BIT: u64 = 1_u64 << 62;

/// Mask over `closinfo` selecting [`UNIFORM_CLOS_ABI_TAG_BIT`], exact 32-bit `arity` (`bits 1..=32`),
/// and the immediate tag bit (`bit 0`), while ignoring `Infix_tag` `env_start` (`bits 33..=61`).
pub(super) const UNIFORM_CLOS_ARITY_MASK: u64 =
    UNIFORM_CLOS_ABI_TAG_BIT | (0xFFFF_FFFF_u64 << 1) | 1;

/// Generates uniform `(ds, partial_clos, rem_arg_0, ..., rem_arg_{K-1}) -> i64` currying trampolines.
macro_rules! define_uniform_partial_trampolines {
    ($( $fn_name:ident ( $($arg:ident),+ ) ),+ $(,)?) => {
        $(
            /// Invokes a partially applied uniform closure on its remaining arguments.
            ///
            /// # Safety
            /// `partial_clos` must be a live `Closure_tag` block `[trampoline, closinfo, base_clos, prev_args...]`.
            unsafe extern "C" fn $fn_name(
                ds: *mut CamlDomainState,
                partial_clos: i64,
                $($arg: i64),+
            ) -> i64 {
                let extra = [$($arg),+];
                // SAFETY: `partial_clos` was constructed by `alloc_uniform_partial_closure`.
                unsafe { eval_uniform_partial_trampoline(ds, partial_clos.cast_unsigned(), &extra) }
            }
        )+
    };
}

define_uniform_partial_trampolines! {
    uniform_partial_trampoline_1(a0),
    uniform_partial_trampoline_2(a0, a1),
    uniform_partial_trampoline_3(a0, a1, a2),
    uniform_partial_trampoline_4(a0, a1, a2, a3),
    uniform_partial_trampoline_5(a0, a1, a2, a3, a4),
    uniform_partial_trampoline_6(a0, a1, a2, a3, a4, a5),
    uniform_partial_trampoline_7(a0, a1, a2, a3, a4, a5, a6),
    uniform_partial_trampoline_8(a0, a1, a2, a3, a4, a5, a6, a7),
}

/// Returns the `(trampoline_code_word, effective_arity)` for a partially applied uniform closure
/// awaiting `rem_arity` (`>= 1`) further arguments.
///
/// # Arguments
/// * `rem_arity` - Remaining unsaturated parameter count (`>= 1`).
///
/// # Returns
/// Pair `(code_word, advertised_arity)` (`rem_arity` for `1..=8`, or `1` step-curried for `> 8`).
fn select_uniform_partial_trampoline(rem_arity: usize) -> (u64, u64) {
    let code_addr: usize = match rem_arity {
        1 => {
            let f: unsafe extern "C" fn(*mut CamlDomainState, i64, i64) -> i64 =
                uniform_partial_trampoline_1;
            // SAFETY: Function pointer and `usize` have identical layout on all 64-bit/wasm32 targets.
            unsafe { ptr::from_ref(&f).cast::<usize>().read() }
        }
        2 => {
            let f: unsafe extern "C" fn(*mut CamlDomainState, i64, i64, i64) -> i64 =
                uniform_partial_trampoline_2;
            unsafe { ptr::from_ref(&f).cast::<usize>().read() }
        }
        3 => {
            let f: unsafe extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64) -> i64 =
                uniform_partial_trampoline_3;
            unsafe { ptr::from_ref(&f).cast::<usize>().read() }
        }
        4 => {
            let f: unsafe extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64, i64) -> i64 =
                uniform_partial_trampoline_4;
            unsafe { ptr::from_ref(&f).cast::<usize>().read() }
        }
        5 => {
            let f: unsafe extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64, i64, i64) -> i64 =
                uniform_partial_trampoline_5;
            unsafe { ptr::from_ref(&f).cast::<usize>().read() }
        }
        6 => {
            let f: unsafe extern "C" fn(
                *mut CamlDomainState,
                i64,
                i64,
                i64,
                i64,
                i64,
                i64,
                i64,
            ) -> i64 = uniform_partial_trampoline_6;
            unsafe { ptr::from_ref(&f).cast::<usize>().read() }
        }
        7 => {
            let f: unsafe extern "C" fn(
                *mut CamlDomainState,
                i64,
                i64,
                i64,
                i64,
                i64,
                i64,
                i64,
                i64,
            ) -> i64 = uniform_partial_trampoline_7;
            unsafe { ptr::from_ref(&f).cast::<usize>().read() }
        }
        8 => {
            let f: unsafe extern "C" fn(
                *mut CamlDomainState,
                i64,
                i64,
                i64,
                i64,
                i64,
                i64,
                i64,
                i64,
                i64,
            ) -> i64 = uniform_partial_trampoline_8;
            unsafe { ptr::from_ref(&f).cast::<usize>().read() }
        }
        _ => {
            let f: unsafe extern "C" fn(*mut CamlDomainState, i64, i64) -> i64 =
                uniform_partial_trampoline_1;
            let addr = unsafe { ptr::from_ref(&f).cast::<usize>().read() };
            return (u64::try_from(addr).unwrap_or(0), 1);
        }
    };
    (
        u64::try_from(code_addr).unwrap_or(0),
        u64::try_from(rem_arity).unwrap_or(1),
    )
}

/// Evaluates a partially applied uniform closure block `[trampoline, closinfo, base_clos, prev_args...]`
/// when `extra_args` arrive.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `partial_bits` - Raw `Closure_tag` word of the partial thunk.
/// * `extra_args` - Newly supplied signed argument words.
///
/// # Returns
/// Raw `i64` closure application result.
///
/// # Safety
/// Caller must ensure `partial_bits` is a live `Closure_tag` block with `wosize >= 3`.
#[inline(never)]
unsafe fn eval_uniform_partial_trampoline(
    ds: *mut CamlDomainState,
    partial_bits: u64,
    extra_args: &[i64],
) -> i64 {
    crate::ffi::fiber_engine::run_on_chained_fiber_segment_if_low_headroom(2048, || {
        let cur_ds = if ds.is_null() {
            ds
        } else {
            ensure_thread_domain_ptr()
        };
        let res = (|| -> OlangResult<i64> {
            let p_rv = RuntimeValue::from_raw(partial_bits);
            // SAFETY: `partial_bits` is a live `Closure_tag` block.
            let hdr = unsafe { p_rv.read_header()? };
            let wosize = usize::try_from(hdr.wosize_words).unwrap_or(0);
            if hdr.tag != BlockTag::Closure || wosize < 3 {
                return Err(OlangError::RuntimeFault {
                    subsystem: "closure",
                    reason: String::from("malformed uniform partial closure"),
                });
            }
            let p_ptr = p_rv.as_block_ptr()?;
            // SAFETY: `wosize >= 3`; word 2 holds `base_clos`, words `3..wosize` hold previously supplied args.
            let base_clos = unsafe { p_ptr.add(2).read() };
            let prev_len = wosize.saturating_sub(3);
            let mut combined = Vec::with_capacity(prev_len.saturating_add(extra_args.len()));
            for i in 0..prev_len {
                // SAFETY: `3 + i < wosize`.
                let w = unsafe { p_ptr.add(3_usize.saturating_add(i)).read() };
                combined.push(w.cast_signed());
            }
            combined.extend_from_slice(extra_args);
            // SAFETY: `base_clos` and `combined` are live runtime words.
            unsafe { apply_closure_slice(cur_ds, base_clos, &combined) }
        })();
        or_raise_invalid_arg(res)
    })
}

/// Allocates a partially applied uniform-ABI `Closure_tag` block `[trampoline, closinfo, base_clos, args...]`
/// rooting `base_clos` and `supplied` across minor-heap GC.
///
/// # Arguments
/// * `active_ds` - Executing `*mut CamlDomainState`.
/// * `base_clos` - Target uniform closure word (either `Closure_tag` or `Infix_tag`).
/// * `rem_arity` - Remaining unsaturated parameter count (`>= 1`).
/// * `supplied` - Newly supplied `u64` argument slice (`len >= 1`).
///
/// # Returns
/// Raw `i64` representation of the newly allocated uniform partial closure.
///
/// # Errors
/// Returns [`OlangError`] if heap allocation fails.
///
/// # Safety
/// `active_ds` must point to the executing thread's valid [`CamlDomainState`].
pub(super) unsafe fn alloc_uniform_partial_closure(
    active_ds: *mut CamlDomainState,
    base_clos: u64,
    rem_arity: usize,
    supplied: &[u64],
) -> OlangResult<i64> {
    // SAFETY: `&raw const base_clos` points to 1 readable `u64` word.
    let mut rooted =
        unsafe { InlineArgBuffer::<16>::from_env_and_args(&raw const base_clos, 1, supplied) };
    let (tramp_code, adv_arity) = select_uniform_partial_trampoline(rem_arity);
    let closinfo = UNIFORM_CLOS_ABI_TAG_BIT | (adv_arity << 1) | 1;
    let slice = rooted.as_mut_slice();
    let new_wosize = slice.len().saturating_add(2);
    // SAFETY: `frame` roots `[base_clos, supplied...]` across `alloc_block_internal`.
    let partial_res = unsafe {
        let mut frame = crate::domain::CamlRootsBlock {
            next: (*active_ds).local_roots,
            ntables: 1,
            nitems: i64::try_from(slice.len()).unwrap_or(0),
            tables: [
                AbiPtr64::from_mut_ptr(slice.as_mut_ptr()),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
            ],
        };
        (*active_ds).local_roots = AbiPtr64::from_mut_ptr(&raw mut frame);
        let res = alloc_block_internal(
            new_wosize,
            BlockTag::Closure.to_byte(),
            AllocTarget::YoungPreferred,
        );
        (*active_ds).local_roots = frame.next;
        res
    };
    let partial = partial_res?;
    let p_ptr = partial.as_block_ptr()?;
    // SAFETY: `partial` has `slice.len() + 2` words.
    unsafe {
        p_ptr.write(tramp_code);
        p_ptr.add(1).write(closinfo);
        for (idx, &w) in slice.iter().enumerate() {
            p_ptr.add(idx.saturating_add(2)).write(w);
        }
    }
    Ok(partial.raw().cast_signed())
}

/// Allocates a partially applied `Closure_tag` block rooting `captured_u64` across young-heap GC.
///
/// # Arguments
/// * `active_ds` - Executing `*mut CamlDomainState`.
/// * `code_word` - Target closure code pointer word.
/// * `new_arity` - Remaining unsaturated parameter count (`>= 1`).
/// * `captured_u64` - Combined parent environment + newly supplied arguments.
///
/// # Returns
/// Raw `i64` representation of the newly allocated partial closure.
///
/// # Errors
/// Returns [`OlangError`] if heap allocation fails.
///
/// # Safety
/// `active_ds` must point to the executing thread's valid [`CamlDomainState`].
pub(super) unsafe fn alloc_partial_closure(
    active_ds: *mut CamlDomainState,
    code_word: u64,
    new_arity: u64,
    captured_u64: &mut [u64],
) -> OlangResult<i64> {
    let new_wosize = captured_u64.len().saturating_add(2);
    // Root `captured_u64` across `alloc_block_internal` in case `young_ptr` overflows!
    // SAFETY: `frame` lives on this stack frame and is popped immediately after allocation.
    let partial_res = unsafe {
        let mut frame = crate::domain::CamlRootsBlock {
            next: (*active_ds).local_roots,
            ntables: 1,
            nitems: i64::try_from(captured_u64.len()).unwrap_or(0),
            tables: [
                AbiPtr64::from_mut_ptr(captured_u64.as_mut_ptr()),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
            ],
        };
        (*active_ds).local_roots = AbiPtr64::from_mut_ptr(&raw mut frame);
        let res = alloc_block_internal(
            new_wosize,
            BlockTag::Closure.to_byte(),
            AllocTarget::YoungPreferred,
        );
        (*active_ds).local_roots = frame.next;
        res
    };
    let partial = partial_res?;
    let p_ptr = partial.as_block_ptr()?;
    // SAFETY: `partial` has `captured_u64.len() + 2` words.
    unsafe {
        p_ptr.write(code_word);
        p_ptr.add(1).write((new_arity << 1) | 1);
        for (idx, &w) in captured_u64.iter().enumerate() {
            p_ptr.add(idx.saturating_add(2)).write(w);
        }
    }
    Ok(partial.raw().cast_signed())
}

/// Allocates a continuation fiber stack (`@olang_rt_alloc_stack`).
///
/// # Arguments
/// * `ret_handler` - Value handler closure `RuntimeValue`.
/// * `exn_handler` - Exception handler closure `RuntimeValue`.
/// * `eff_handler` - Effect handler closure `RuntimeValue`.
///
/// # Returns
/// Opaque `*mut c_void` encoding a `Cont_tag` continuation block.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_alloc_stack(
    ret_handler: i64,
    exn_handler: i64,
    eff_handler: i64,
) -> *mut c_void {
    let k = crate::ffi::fiber_engine::run_on_domain_c_stack(|| {
        let (kind, init_thunk) = if ret_handler.cast_unsigned() == RuntimeValue::UNIT.raw()
            && exn_handler.cast_unsigned() == RuntimeValue::UNIT.raw()
            && !RuntimeValue::from_raw(eff_handler.cast_unsigned()).is_immediate()
        {
            (
                crate::ffi::fiber_engine::HwFiberKind::Shallow,
                eff_handler.cast_unsigned(),
            )
        } else {
            (
                crate::ffi::fiber_engine::HwFiberKind::Deep,
                RuntimeValue::UNIT.raw(),
            )
        };
        or_raise_invalid_arg(crate::ffi::fiber_engine::create_fiber_continuation(
            kind,
            crate::ffi::fiber_engine::EffDispatchMode::TuplePair,
            [
                ret_handler.cast_unsigned(),
                exn_handler.cast_unsigned(),
                eff_handler.cast_unsigned(),
            ],
            init_thunk,
        ))
    });
    ptr::with_exposed_provenance_mut::<c_void>(usize::try_from(k.raw()).unwrap_or(0))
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
    let ds = ensure_thread_domain_ptr();
    let cont_word = i64::try_from(fiber.addr()).unwrap_or(0);
    // SAFETY: Entering allocated hardware fiber on `ds`.
    unsafe { crate::ffi::fiber_engine::runstack_from_compiler_op(ds, cont_word, fn_val, arg_val) }
}

/// Resumes one-shot continuation `cont` with `fn_val(arg_val)` (`@olang_rt_resume`).
///
/// # Arguments
/// * `cont` - Opaque continuation handle.
/// * `fn_val` - Resumption closure `RuntimeValue` (`Val_unit` for direct value delivery).
/// * `arg_val` - Argument `RuntimeValue`.
///
/// # Returns
/// Result `RuntimeValue` word.
///
/// # Safety
/// Raises `Effect.Continuation_already_resumed` if `cont` was already consumed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_resume(cont: *mut c_void, fn_val: i64, arg_val: i64) -> i64 {
    let ds = ensure_thread_domain_ptr();
    let cont_word = i64::try_from(cont.addr()).unwrap_or(0);
    // SAFETY: Resuming consumed hardware fiber on `ds`.
    unsafe { crate::ffi::fiber_engine::resume_from_compiler_op(ds, cont_word, fn_val, arg_val) }
}

/// Performs algebraic effect `eff_val` (`@olang_rt_perform`).
///
/// # Arguments
/// * `ds` - Domain pointer (`*mut c_void`).
/// * `eff_val` - Effect value.
///
/// # Returns
/// Resumed value word, or raises `Effect.Unhandled` when at root fiber.
///
/// # Safety
/// Must execute inside an active exception trap when unhandled.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_perform(ds: *mut c_void, eff_val: i64) -> i64 {
    let _ = ds;
    // SAFETY: Performing `eff_val` on active hardware fiber (`prepare_perform_yield` resolves TLS `ds`).
    unsafe {
        crate::ffi::fiber_engine::perform_on_active_fiber(ptr::null_mut(), eff_val.cast_unsigned())
    }
}

/// Discontinues one-shot continuation `cont` with `exn_val` (`@olang_rt_discontinue`).
///
/// # Arguments
/// * `cont` - Opaque continuation handle.
/// * `exn_val` - Exception packet `RuntimeValue`.
///
/// # Returns
/// Handler return word, or raises `Effect.Continuation_already_resumed` if already consumed.
///
/// # Safety
/// Must execute inside an active exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_discontinue(cont: *mut c_void, exn_val: i64) -> i64 {
    let ds = ensure_thread_domain_ptr();
    let cont_word = i64::try_from(cont.addr()).unwrap_or(0);
    // SAFETY: Discontinuing hardware fiber on `ds`.
    unsafe { crate::ffi::fiber_engine::discontinue_from_compiler_op(ds, cont_word, exn_val) }
}

/// Reperforms unhandled `eff_val` together with `cont` to the parent fiber (`@olang_rt_reperform`).
///
/// # Arguments
/// * `cont` - Opaque continuation handle.
/// * `eff_val` - Effect value.
///
/// # Returns
/// Forwarded handler result or raises `Effect.Unhandled` at root fiber.
///
/// # Safety
/// Must execute inside an active exception trap when reaching root fiber.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_reperform(cont: *mut c_void, eff_val: i64) -> i64 {
    let ds = ensure_thread_domain_ptr();
    let cont_rv = RuntimeValue::from_raw(u64::try_from(cont.addr()).unwrap_or(0));
    // SAFETY: Forwarding `eff_val` and chaining `cont_rv` on `ds`.
    unsafe { crate::ffi::fiber_engine::reperform_and_chain(ds, eff_val.cast_unsigned(), cont_rv) }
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
    if let Some([spawn_cl, _, _, _]) = with_global_inner(|inner| inner.domain_hooks) {
        let ds = ensure_thread_domain_ptr();
        // SAFETY: Invoking `Stdlib` `Domain.spawn` closure with `closure`.
        return unsafe { olang_rt_apply1(ds, spawn_cl.cast_signed(), closure) };
    }
    if active_domain_threading_support() == DomainThreadingSupport::SingleThreadedWasm {
        raise_named_with_rust_str("Sys_error", SINGLE_THREADED_WASM_SPAWN_ERR);
    }
    #[cfg(all(target_family = "wasm", not(olang_wasm_threads)))]
    {
        let _ = closure;
        raise_named_with_rust_str("Sys_error", SINGLE_THREADED_WASM_SPAWN_ERR);
    }
    #[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
    {
        let mut raw_word: u64 = closure.cast_unsigned();
        let ds_parent = ensure_thread_domain_ptr();
        // SAFETY: `frame` lives on the parent stack across `promote_current_domain_minor` and is popped immediately.
        unsafe {
            let mut frame = crate::domain::CamlRootsBlock {
                next: (*ds_parent).local_roots,
                ntables: 1,
                nitems: 1,
                tables: [
                    AbiPtr64::from_mut_ptr(&raw mut raw_word),
                    AbiPtr64::null(),
                    AbiPtr64::null(),
                    AbiPtr64::null(),
                    AbiPtr64::null(),
                ],
            };
            (*ds_parent).local_roots = AbiPtr64::from_mut_ptr(&raw mut frame);
            let _ = promote_current_domain_minor();
            (*ds_parent).local_roots = frame.next;
        }
        let promoted_cl = raw_word.cast_signed();
        let mut pin_slot = Box::new(raw_word);
        let pin_addr = (&raw mut *pin_slot).expose_provenance();
        with_global_roots_write(|roots| {
            let _ = roots.register_global(ptr::with_exposed_provenance_mut::<u64>(pin_addr));
        });

        let parent_dom_id = with_thread_domain(|tctx| tctx.state.domain_id_typed().0);
        let handle = std::thread::spawn(move || {
            let _ = ensure_thread_domain_ptr();
            with_thread_domain(|child_ctx| {
                let child_dom_id = child_ctx.state.domain_id_typed().0;
                let inherited_rate = crate::ffi::memprof::inherit_memprof_for_child_domain(
                    parent_dom_id,
                    child_dom_id,
                );
                if inherited_rate > 0.0 {
                    child_ctx.memprof_trigger.active_rate = inherited_rate;
                    child_ctx
                        .memprof_trigger
                        .rearm_for_domain_state(&child_ctx.state);
                }
            });
            let outcome = crate::ffi::catch_caml_exception(|| {
                let ds = ensure_thread_domain_ptr();
                // SAFETY: Applying promoted `promoted_cl(Val_unit)` on child OS thread.
                let res = unsafe {
                    olang_rt_apply1(ds, promoted_cl, RuntimeValue::UNIT.raw().cast_signed())
                };
                RuntimeValue::from_raw(res.cast_unsigned())
            });
            let sp_anchor: u64 = 0;
            let exit_sp = (&raw const sp_anchor).addr();
            let outcome = match outcome {
                ArchCatchOutcome::Returned(w) => {
                    let [p] = crate::ffi::concurrency_and_gc::ensure_promoted_to_major(
                        [RuntimeValue::from_raw(w)],
                        exit_sp,
                    );
                    ArchCatchOutcome::Returned(p.raw())
                }
                ArchCatchOutcome::Raised(w) => {
                    let [p] = crate::ffi::concurrency_and_gc::ensure_promoted_to_major(
                        [RuntimeValue::from_raw(w)],
                        exit_sp,
                    );
                    ArchCatchOutcome::Raised(p.raw())
                }
            };
            let _ = promote_current_domain_minor();
            with_global_roots_write(|roots| {
                roots.remove_global(ptr::with_exposed_provenance_mut::<u64>(pin_addr));
            });
            drop(pin_slot);
            crate::ffi::detach_current_thread_domain();
            outcome
        });
        let boxed_handle = Box::into_raw(Box::new(handle));
        let handle_addr = i64::try_from(boxed_handle.addr()).unwrap_or(0);
        // SAFETY: Boxing raw pointer address as `int64` custom handle.
        let c_val = unsafe { crate::ffi::caml_copy_int64(handle_addr) };
        from_c_val(c_val).raw().cast_signed()
    }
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
    if let Some([_, join_cl, _, _]) = with_global_inner(|inner| inner.domain_hooks) {
        let ds = ensure_thread_domain_ptr();
        // SAFETY: Invoking `Stdlib` `Domain.join` closure with `handle`.
        return unsafe { olang_rt_apply1(ds, join_cl.cast_signed(), handle) };
    }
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
    #[cfg(all(target_family = "wasm", not(olang_wasm_threads)))]
    {
        raise_named_with_rust_str("Sys_error", SINGLE_THREADED_WASM_SPAWN_ERR);
    }
    #[cfg(any(not(target_family = "wasm"), olang_wasm_threads))]
    {
        let join_ptr =
            ptr::with_exposed_provenance_mut::<std::thread::JoinHandle<ArchCatchOutcome>>(raw_addr);
        // SAFETY: Reclaiming `Box` created in `olang_rt_domain_spawn` and zeroing word 1 against double-join.
        let jh = unsafe {
            ptr.add(1).write(0);
            *Box::from_raw(join_ptr)
        };
        // SAFETY: Release STW participation while blocked waiting for child OS thread exit.
        unsafe { crate::ffi::caml_release_runtime_system() };
        let join_res = jh.join();
        unsafe { crate::ffi::caml_acquire_runtime_system() };
        let Ok(outcome) = join_res else {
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
}

/// Reads `Domain.DLS.get key` (`@olang_rt_dls_get`), delegating to `Stdlib` `Domain.DLS.get` when
/// registered or reading `Field(key, 0)` in standalone tests.
///
/// # Arguments
/// * `key` - DLS key value.
///
/// # Returns
/// Current domain's value for `key`.
///
/// # Safety
/// Caller must pass a live `Domain.DLS.key` block `key`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_dls_get(key: i64) -> i64 {
    if let Some([_, _, get_cl, _]) = with_global_inner(|inner| inner.domain_hooks) {
        let ds = ensure_thread_domain_ptr();
        // SAFETY: Invoking `Stdlib` `Domain.DLS.get` closure with `key`.
        return unsafe { olang_rt_apply1(ds, get_cl.cast_signed(), key) };
    }
    let rv = RuntimeValue::from_raw(key.cast_unsigned());
    // SAFETY: Standalone fallback reads slot 0 of 1-word DLS key block.
    or_raise_invalid_arg(unsafe { rv.read_field(0) })
        .raw()
        .cast_signed()
}

/// Writes `Domain.DLS.set key val` (`@olang_rt_dls_set`), delegating to `Stdlib` `Domain.DLS.set`
/// when registered or writing `Field(key, 0)` in standalone tests.
///
/// # Arguments
/// * `key` - DLS key value.
/// * `val` - Value to associate with `key` on the calling domain.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass live OCaml values `key` and `val`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_dls_set(key: i64, val: i64) -> i64 {
    if let Some([_, _, _, set_cl]) = with_global_inner(|inner| inner.domain_hooks) {
        let ds = ensure_thread_domain_ptr();
        let args = [key, val];
        // SAFETY: Invoking `Stdlib` `Domain.DLS.set` 2-arg closure with `[key, val]`.
        return or_raise_invalid_arg(unsafe { apply_closure_slice(ds, set_cl, &args) });
    }
    let ptr = ptr::with_exposed_provenance_mut::<CamlValue>(usize::try_from(key).unwrap_or(0));
    // SAFETY: Standalone fallback stores `val` into slot 0 of `key`.
    unsafe { crate::ffi::caml_modify(ptr, val) };
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Allocates a `MajorHeap`-registered `Lazy_tag` suspension block (`@olang_rt_make_lazy`).
///
/// # Arguments
/// * `thunk` - 1-arg `unit -> 'a` closure value.
///
/// # Returns
/// Newly allocated `Lazy_tag` `RuntimeValue`.
///
/// # Safety
/// Caller must pass a live closure `thunk`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_make_lazy(thunk: i64) -> i64 {
    let sp_anchor: u64 = 0;
    let caller_sp = (&raw const sp_anchor).addr();
    crate::ffi::concurrency_and_gc::make_lazy_block_rt(thunk, caller_sp)
}

/// Forces a `Lazy.t` value with full `Forward_tag` and `Lazy.Undefined` semantics (`@olang_rt_force_lazy`).
///
/// # Arguments
/// * `lz` - Candidate `Lazy.t` suspension or already-evaluated value.
///
/// # Returns
/// Evaluated result `RuntimeValue`.
///
/// # Safety
/// Caller must pass a live OCaml value `lz`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_force_lazy(lz: i64) -> i64 {
    let sp_anchor: u64 = 0;
    let caller_sp = (&raw const sp_anchor).addr();
    crate::ffi::concurrency_and_gc::force_lazy_block_rt(lz, caller_sp)
}

/// Post-RMW generational + Yuasa SATB write barrier for `Atomic.set`, `Atomic.exchange`,
/// `Atomic.compare_and_set`, and `Atomic.Loc.*` (`@olang_rt_atomic_write_barrier`).
///
/// Shades `old_val` under Yuasa SATB when concurrent major marking is active and records `fp`
/// in the calling domain's flat [`crate::gc_minor::DomainRefTable`] when `new_val` is young,
/// running in $O(1)$ time without ever triggering synchronous minor GC.
///
/// # Arguments
/// * `fp` - Mutated 8-byte-aligned atomic slot pointer.
/// * `old_val` - Previous OCaml `value` replaced by the atomic store/exchange/CAS.
/// * `new_val` - Newly published OCaml `value`.
///
/// # Safety
/// Caller must pass a valid 8-byte-aligned heap slot pointer `fp` and valid OCaml `value` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_atomic_write_barrier(
    fp: *mut CamlValue,
    old_val: CamlValue,
    new_val: CamlValue,
) {
    if fp.is_null() {
        return;
    }
    crate::ffi::shade_old_value_if_marking(from_c_val(old_val));
    let field_u64 = fp.cast::<u64>();
    let new_rv = from_c_val(new_val);
    if !new_rv.is_block() {
        return;
    }
    with_thread_domain(|tctx| {
        let start = tctx.state.young_start.addr();
        let end = tctx.state.young_end.addr();
        if !(start..end).contains(&field_u64.addr())
            && crate::ffi::is_any_domain_young_block(&tctx.state, new_rv)
        {
            tctx.remembered.insert(field_u64);
        }
    });
}

/// Promotes `val` to `MajorHeap` if it currently resides in the calling domain's private minor
/// arena (`@olang_rt_promote_shared`), returning `val` unchanged for immediates or major blocks.
///
/// # Arguments
/// * `val` - OCaml `RuntimeValue` about to be published into an `Atomic` cell or field.
///
/// # Returns
/// Non-moving `MajorHeap` or immediate `RuntimeValue` bits.
///
/// # Safety
/// Caller must pass a live OCaml value `val`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_promote_shared(val: i64) -> i64 {
    let rv = RuntimeValue::from_raw(val.cast_unsigned());
    if rv.is_immediate() {
        return val;
    }
    let sp_anchor: u64 = 0;
    let caller_sp = (&raw const sp_anchor).addr();
    let [promoted] = crate::ffi::concurrency_and_gc::ensure_promoted_to_major([rv], caller_sp);
    promoted.raw().cast_signed()
}
