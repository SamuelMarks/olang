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
use crate::domain::{AbiPtr64, CamlDomainState};
use crate::marshal::{
    MarshalOptions, marshal_data_size, marshal_to_buffer, marshal_to_vec, unmarshal_from_slice,
};
use crate::ports::{
    DomainThreadingSupport, SINGLE_THREADED_WASM_SPAWN_ERR, active_domain_threading_support,
};
use crate::runtime_events::CursorId;
use crate::value::{DecodedHeader, RuntimeValue};

use super::{
    ActiveExnTrap, AllocTarget, CamlValue, alloc_block_internal, ensure_thread_domain_ptr,
    from_c_val, global_runtime, or_raise_invalid_arg, promote_current_domain_minor,
    raise_named_with_rust_str, raise_raw_bucket_noreturn, to_c_val, untag_c_int, with_global_inner,
    with_global_roots_write, with_thread_domain, write_block_words_unchecked,
};

/// Untags C integer `v` into a non-negative `usize`, raising `Invalid_argument` if negative or non-immediate.
///
/// # Arguments
/// * `v` - Tagged OCaml `int` 64-bit C `value`.
/// * `subsystem` - Subsystem name for [`OlangError::RuntimeFault`].
/// * `reason` - Diagnostic reason on negative input.
///
/// # Returns
/// Non-negative `usize`.
fn untag_nonneg_usize(v: CamlValue, subsystem: &'static str, reason: &'static str) -> usize {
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
    let _ = byte_size;
    let sp_anchor: u64 = 0;
    let caller_sp = (&raw const sp_anchor).addr();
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
    or_raise_invalid_arg(promote_current_domain_minor());
    super::maybe_trigger_auto_major_at_safepoint(caller_sp);
    super::signals::poll_and_deliver_pending_signals();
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

/// Stack-first argument/environment buffer avoiding heap `Vec` allocation when `len <= N`.
#[derive(Debug)]
pub enum InlineArgBuffer<const N: usize> {
    /// Stack-resident `[u64; N]` storage for `len <= N` (`0` heap allocations).
    Inline {
        /// Inline fixed word array.
        words: [u64; N],
        /// Active element count (`<= N`).
        len: usize,
    },
    /// Heap-allocated fallback used only for wide closures (`> N` words).
    OverflowHeap(Vec<u64>),
}

impl<const N: usize> InlineArgBuffer<N> {
    /// Copies an `i64` argument slice into stack storage (`len <= N`) or an overflow `Vec`.
    ///
    /// # Arguments
    /// * `src` - Signed C-ABI argument slice.
    ///
    /// # Returns
    /// Initialized [`InlineArgBuffer`].
    #[must_use]
    pub fn from_i64_slice(src: &[i64]) -> Self {
        if src.len() <= N {
            let mut words = [0_u64; N];
            for (dst, &val) in words.iter_mut().zip(src.iter()) {
                *dst = val.cast_unsigned();
            }
            Self::Inline {
                words,
                len: src.len(),
            }
        } else {
            Self::OverflowHeap(src.iter().map(|&w| w.cast_unsigned()).collect())
        }
    }

    /// Combines `env_len` captured words at `env_ptr` with `extra` argument words without `malloc` when `<= N`.
    ///
    /// # Arguments
    /// * `env_ptr` - Pointer to `env_len` captured `u64` words inside the enclosing closure block.
    /// * `env_len` - Number of captured words (`>= 0`).
    /// * `extra` - Newly supplied argument words.
    ///
    /// # Returns
    /// Initialized [`InlineArgBuffer`].
    ///
    /// # Safety
    /// Caller must ensure `env_ptr` has `env_len` readable `u64` words.
    #[must_use]
    pub unsafe fn from_env_and_args(env_ptr: *const u64, env_len: usize, extra: &[u64]) -> Self {
        let total = env_len.saturating_add(extra.len());
        if total <= N {
            let mut words = [0_u64; N];
            for (i, slot) in words.iter_mut().take(env_len).enumerate() {
                // SAFETY: `i < env_len` is readable at `env_ptr` per caller contract.
                *slot = unsafe { env_ptr.add(i).read() };
            }
            let _ = words
                .get_mut(env_len..total)
                .map(|tail| tail.copy_from_slice(extra));
            Self::Inline { words, len: total }
        } else {
            let mut vec = Vec::with_capacity(total);
            for i in 0..env_len {
                // SAFETY: `i < env_len` is readable at `env_ptr` per caller contract.
                vec.push(unsafe { env_ptr.add(i).read() });
            }
            vec.extend_from_slice(extra);
            Self::OverflowHeap(vec)
        }
    }

    /// Borrows the active `u64` word slice.
    ///
    /// # Returns
    /// Immutable slice of `len` `u64` words.
    #[must_use]
    pub fn as_slice(&self) -> &[u64] {
        match self {
            Self::Inline { words, len } => words.get(..*len).unwrap_or(&[]),
            Self::OverflowHeap(v) => v.as_slice(),
        }
    }

    /// Mutably borrows the active `u64` word slice (for GC shadow-stack root registration).
    ///
    /// # Returns
    /// Mutable slice of `len` `u64` words.
    pub fn as_mut_slice(&mut self) -> &mut [u64] {
        match self {
            Self::Inline { words, len } => words.get_mut(..*len).unwrap_or(&mut []),
            Self::OverflowHeap(v) => v.as_mut_slice(),
        }
    }
}

/// Maps any identifier token to the `i64` type inside `define_exact_closure_dispatcher!`.
macro_rules! closure_param_i64 {
    ($id:ident) => {
        i64
    };
}

/// Generates an exact-arity closure dispatch helper matching slice patterns without ABI padding.
macro_rules! define_exact_closure_dispatcher {
    ($(#[$meta:meta])* $fn_name:ident { $( [$($arg:ident),+ $(,)?] ),+ $(,)? }) => {
        $(#[$meta])*
        unsafe fn $fn_name(
            ds: *mut CamlDomainState,
            code_addr: usize,
            all_args: &[u64],
        ) -> Option<i64> {
            match *all_args {
                $(
                    [$($arg),+] => {
                        type ExactClosureFn = unsafe extern "C" fn(
                            *mut CamlDomainState,
                            $(closure_param_i64!($arg)),+
                        ) -> i64;
                        // SAFETY: Caller guarantees `code_addr` matches exact arity `all_args.len()`.
                        let f = unsafe { core::mem::transmute::<usize, ExactClosureFn>(code_addr) };
                        // SAFETY: Passing exact `(*mut CamlDomainState, i64...)` signature with zero padding.
                        Some(unsafe { f(ds, $($arg.cast_signed()),+) })
                    }
                )+
                _ => None,
            }
        }
    };
}

define_exact_closure_dispatcher! {
    /// Dispatches exact-arity closures taking `1..=20` total capture + explicit argument words.
    ///
    /// # Arguments
    /// * `ds` - Executing `*mut CamlDomainState`.
    /// * `code_addr` - Non-zero compiled closure code address.
    /// * `all_args` - Captured environment words followed by explicit arguments.
    ///
    /// # Returns
    /// `Some(result)` when `all_args.len()` is in `1..=20`, else `None`.
    ///
    /// # Safety
    /// Caller must ensure `code_addr` points to an `extern "C"` function matching `all_args.len()`.
    call_closure_code_1_to_20 {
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
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19],
    }
}

define_exact_closure_dispatcher! {
    /// Dispatches exact-arity closures taking `21..=40` total capture + explicit argument words.
    ///
    /// # Arguments
    /// * `ds` - Executing `*mut CamlDomainState`.
    /// * `code_addr` - Non-zero compiled closure code address.
    /// * `all_args` - Captured environment words followed by explicit arguments.
    ///
    /// # Returns
    /// `Some(result)` when `all_args.len()` is in `21..=40`, else `None`.
    ///
    /// # Safety
    /// Caller must ensure `code_addr` points to an `extern "C"` function matching `all_args.len()`.
    call_closure_code_21_to_40 {
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39],
    }
}

define_exact_closure_dispatcher! {
    /// Dispatches exact-arity closures taking `41..=60` total capture + explicit argument words.
    ///
    /// # Arguments
    /// * `ds` - Executing `*mut CamlDomainState`.
    /// * `code_addr` - Non-zero compiled closure code address.
    /// * `all_args` - Captured environment words followed by explicit arguments.
    ///
    /// # Returns
    /// `Some(result)` when `all_args.len()` is in `41..=60`, else `None`.
    ///
    /// # Safety
    /// Caller must ensure `code_addr` points to an `extern "C"` function matching `all_args.len()`.
    call_closure_code_41_to_60 {
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59],
    }
}

define_exact_closure_dispatcher! {
    /// Dispatches exact-arity closures taking `61..=80` total capture + explicit argument words.
    ///
    /// # Arguments
    /// * `ds` - Executing `*mut CamlDomainState`.
    /// * `code_addr` - Non-zero compiled closure code address.
    /// * `all_args` - Captured environment words followed by explicit arguments.
    ///
    /// # Returns
    /// `Some(result)` when `all_args.len()` is in `61..=80`, else `None`.
    ///
    /// # Safety
    /// Caller must ensure `code_addr` points to an `extern "C"` function matching `all_args.len()`.
    call_closure_code_61_to_80 {
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59, a60],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59, a60, a61],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59, a60, a61, a62],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59, a60, a61, a62, a63],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59, a60, a61, a62, a63, a64],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59, a60, a61, a62, a63, a64, a65],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59, a60, a61, a62, a63, a64, a65, a66],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59, a60, a61, a62, a63, a64, a65, a66, a67],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59, a60, a61, a62, a63, a64, a65, a66, a67, a68],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59, a60, a61, a62, a63, a64, a65, a66, a67, a68, a69],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59, a60, a61, a62, a63, a64, a65, a66, a67, a68, a69, a70],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59, a60, a61, a62, a63, a64, a65, a66, a67, a68, a69, a70, a71],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59, a60, a61, a62, a63, a64, a65, a66, a67, a68, a69, a70, a71, a72],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59, a60, a61, a62, a63, a64, a65, a66, a67, a68, a69, a70, a71, a72, a73],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59, a60, a61, a62, a63, a64, a65, a66, a67, a68, a69, a70, a71, a72, a73, a74],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59, a60, a61, a62, a63, a64, a65, a66, a67, a68, a69, a70, a71, a72, a73, a74, a75],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59, a60, a61, a62, a63, a64, a65, a66, a67, a68, a69, a70, a71, a72, a73, a74, a75, a76],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59, a60, a61, a62, a63, a64, a65, a66, a67, a68, a69, a70, a71, a72, a73, a74, a75, a76, a77],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59, a60, a61, a62, a63, a64, a65, a66, a67, a68, a69, a70, a71, a72, a73, a74, a75, a76, a77, a78],
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48, a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59, a60, a61, a62, a63, a64, a65, a66, a67, a68, a69, a70, a71, a72, a73, a74, a75, a76, a77, a78, a79],
    }
}

/// Invokes a saturated closure `code_addr` with `(ds, all_args[0..m])` (`1 <= m <= 80`) using exact
/// WebAssembly-safe `call_indirect` arity signatures (`0` padded indirect calls).
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `code_addr` - Compiled closure code address.
/// * `all_args` - Captured environment `u64` words followed by explicit arguments.
///
/// # Returns
/// Raw `i64` return word.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on null `code_addr` or unsupported word count (`0` or `> 80`).
///
/// # Safety
/// Caller must ensure `code_addr` points to an `extern "C"` closure function matching `all_args.len()`.
unsafe fn call_closure_code(
    ds: *mut CamlDomainState,
    code_addr: usize,
    all_args: &[u64],
) -> OlangResult<i64> {
    if code_addr == 0 {
        return Err(OlangError::RuntimeFault {
            subsystem: "closure",
            reason: String::from("null closure code pointer"),
        });
    }
    // SAFETY: Caller guarantees `code_addr` matches exact arity `all_args.len()` when in `1..=80`.
    unsafe {
        call_closure_code_1_to_20(ds, code_addr, all_args)
            .or_else(|| call_closure_code_21_to_40(ds, code_addr, all_args))
            .or_else(|| call_closure_code_41_to_60(ds, code_addr, all_args))
            .or_else(|| call_closure_code_61_to_80(ds, code_addr, all_args))
    }
    .ok_or_else(|| OlangError::RuntimeFault {
        subsystem: "closure",
        reason: format!("unsupported total closure word count {}", all_args.len()),
    })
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
unsafe fn alloc_partial_closure(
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

/// Applies `closure_bits` to `args` handling exact saturation, partial application, and over-application
/// using stack-first [`InlineArgBuffer`] storage (`0` heap allocations for `<= 16` words).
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
    args: &[i64],
) -> OlangResult<i64> {
    let active_ds = if ds.is_null() {
        ensure_thread_domain_ptr()
    } else {
        ds
    };
    let mut owned_args = InlineArgBuffer::<16>::from_i64_slice(args);
    let total_arg_len = owned_args.as_slice().len();
    let mut arg_cursor: usize = 0;

    loop {
        let rem_len = total_arg_len.saturating_sub(arg_cursor);
        let cl_rv = RuntimeValue::from_raw(closure_bits);
        // SAFETY: Caller guarantees `cl_rv` is a live `Closure_tag` or `Infix_tag` block.
        let hdr = unsafe { cl_rv.read_header()? };
        let is_valid_cl = (hdr.tag == BlockTag::Closure && hdr.wosize_words >= 2)
            || (hdr.tag == BlockTag::Infix && hdr.wosize_words >= 3);
        if !is_valid_cl {
            return Err(OlangError::RuntimeFault {
                subsystem: "closure",
                reason: String::from("apply: expected valid Closure_tag or Infix_tag block"),
            });
        }
        let ptr = cl_rv.as_block_ptr()?;
        // SAFETY: `cl_rv` has at least 2 readable words (`code_ptr`, `closinfo`).
        let code_word = unsafe { ptr.read() };
        // SAFETY: Word 1 stores tagged `(((env_start << 32) | arity) << 1) | 1`.
        let raw_info = unsafe { ptr.add(1).read() } >> 1;
        let arity = usize::try_from(raw_info & 0xFFFF_FFFF).unwrap_or(0);
        if arity == 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "closure",
                reason: String::from("apply: zero closure arity"),
            });
        }
        // SAFETY: `cl_rv` is a verified `Closure_tag` or `Infix_tag` block.
        let parent_rv = unsafe { cl_rv.resolve_enclosing_closure()? };
        // SAFETY: `parent_rv` is the enclosing `Closure_tag` block.
        let parent_hdr = unsafe { parent_rv.read_header()? };
        let parent_ptr = parent_rv.as_block_ptr()?;
        let parent_wosize = usize::try_from(parent_hdr.wosize_words).unwrap_or(2);
        let packed_env_start = usize::try_from(raw_info >> 32).unwrap_or(0);
        let env_start = if packed_env_start > 0 {
            packed_env_start
        } else {
            2
        };
        let env_len = parent_wosize.saturating_sub(env_start);
        // SAFETY: `env_start + env_len <= parent_wosize`.
        let env_ptr = unsafe { parent_ptr.add(env_start).cast_const() };

        if rem_len < arity {
            let tail = owned_args.as_slice().get(arg_cursor..).unwrap_or(&[]);
            // SAFETY: `env_ptr` has `env_len` readable captured words.
            let mut partial_buf =
                unsafe { InlineArgBuffer::<16>::from_env_and_args(env_ptr, env_len, tail) };
            let new_arity = u64::try_from(arity.saturating_sub(rem_len)).unwrap_or(1);
            // SAFETY: `active_ds` is the executing thread's valid `CamlDomainState`.
            return unsafe {
                alloc_partial_closure(active_ds, code_word, new_arity, partial_buf.as_mut_slice())
            };
        }

        let step_args = owned_args
            .as_slice()
            .get(arg_cursor..arg_cursor.saturating_add(arity))
            .unwrap_or(&[]);
        // SAFETY: `env_ptr` has `env_len` readable captured words.
        let call_buf =
            unsafe { InlineArgBuffer::<16>::from_env_and_args(env_ptr, env_len, step_args) };
        arg_cursor = arg_cursor.saturating_add(arity);
        let code_addr = usize::try_from(code_word).unwrap_or(0);
        if arg_cursor >= total_arg_len {
            // SAFETY: Final saturated step; no remaining `owned_args` needed afterward.
            return unsafe { call_closure_code(active_ds, code_addr, call_buf.as_slice()) };
        }
        // Root unconsumed `owned_args[arg_cursor..]` across `call_closure_code`!
        let rem_count = total_arg_len.saturating_sub(arg_cursor);
        let rem_ptr = owned_args
            .as_mut_slice()
            .get_mut(arg_cursor..)
            .map_or(ptr::null_mut(), <[u64]>::as_mut_ptr);
        // SAFETY: `rem_frame` is popped on normal return and restored on unwind.
        let prev_roots = unsafe { (*active_ds).local_roots };
        let mut rem_frame = crate::domain::CamlRootsBlock {
            next: prev_roots,
            ntables: 1,
            nitems: i64::try_from(rem_count).unwrap_or(0),
            tables: [
                AbiPtr64::from_mut_ptr(rem_ptr),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
            ],
        };
        unsafe { (*active_ds).local_roots = AbiPtr64::from_mut_ptr(&raw mut rem_frame) };
        let step_res = unsafe { call_closure_code(active_ds, code_addr, call_buf.as_slice()) };
        unsafe { (*active_ds).local_roots = prev_roots };
        closure_bits = step_res?.cast_unsigned();
    }
}

/// Register-first exact-arity fast path for standalone `Closure_tag` blocks (`0..=3` captures) across `1..=4` arguments.
///
/// # Arguments
/// * `ds` - Non-null or null `*mut CamlDomainState`.
/// * `closure` - Raw `i64` closure word.
/// * `args` - Supplied call arguments (`len` in `1..=4`).
///
/// # Returns
/// `Some(result)` when `closure` is an exact-arity standalone `Closure_tag` with `0..=3` captures,
/// or `None` to fall back to [`apply_closure_slice`].
///
/// # Safety
/// Caller must pass valid OCaml runtime values.
#[inline]
unsafe fn try_fast_apply_exact(
    ds: *mut CamlDomainState,
    closure: i64,
    args: &[i64],
) -> Option<i64> {
    if ds.is_null() || (closure & 1) != 0 || closure == 0 {
        return None;
    }
    let addr = usize::try_from(closure.cast_unsigned()).unwrap_or(0);
    let ptr = ptr::with_exposed_provenance::<u64>(addr);
    // SAFETY: `closure` is a non-null aligned heap block pointer (`LSB == 0`).
    let hdr_raw = unsafe { ptr.sub(1).read() };
    if (hdr_raw & 0xFF) != u64::from(BlockTag::Closure.to_byte()) {
        return None;
    }
    let wosize = usize::try_from(hdr_raw >> 10).unwrap_or(0);
    if !(2..=5).contains(&wosize) {
        return None;
    }
    // SAFETY: `wosize >= 2`, so words `0` (`code`) and `1` (`closinfo`) are readable.
    let code_word = unsafe { ptr.read() };
    // SAFETY: Word `1` is `closinfo`.
    let closinfo = unsafe { ptr.add(1).read() };
    let expected_closinfo = (u64::try_from(args.len()).unwrap_or(0) << 1) | 1;
    if closinfo != expected_closinfo || code_word == 0 {
        return None;
    }
    let code_addr = usize::try_from(code_word).unwrap_or(0);
    let cap_len = wosize.saturating_sub(2);
    let total = cap_len.saturating_add(args.len());
    let mut call_words = [0_u64; 7];
    for (idx, slot) in call_words.iter_mut().take(cap_len).enumerate() {
        // SAFETY: `2 + idx < wosize`, so capture word is readable in `closure`.
        *slot = unsafe { ptr.add(idx.saturating_add(2)).read() };
    }
    for (slot, &arg) in call_words.iter_mut().skip(cap_len).zip(args.iter()) {
        *slot = arg.cast_unsigned();
    }
    // SAFETY: `total` is in `1..=7` (`0..=3` captures + `1..=4` args) and matches `closinfo` arity.
    unsafe { call_closure_code(ds, code_addr, call_words.get(..total).unwrap_or(&[])) }.ok()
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
    // SAFETY: Caller passes valid runtime words; fast path validates tag, wosize, arity, and code pointer.
    if let Some(fast) = unsafe { try_fast_apply_exact(ds, closure, &single) } {
        return fast;
    }
    // SAFETY: Delegating to `apply_closure_slice`.
    or_raise_invalid_arg(unsafe { apply_closure_slice(ds, closure.cast_unsigned(), &single) })
}

/// Applies `closure` to 2 arguments `(arg0, arg1)` without stack-array `alloca` in the caller (`@olang_rt_apply2`).
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `closure` - Raw closure `RuntimeValue`.
/// * `arg0` - First argument word.
/// * `arg1` - Second argument word.
///
/// # Returns
/// Raw return `RuntimeValue`.
///
/// # Safety
/// Caller must pass a live `Closure_tag` block `closure`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_apply2(
    ds: *mut CamlDomainState,
    closure: i64,
    arg0: i64,
    arg1: i64,
) -> i64 {
    let pair = [arg0, arg1];
    // SAFETY: Caller passes valid runtime words; fast path validates tag, wosize, arity, and code pointer.
    if let Some(fast) = unsafe { try_fast_apply_exact(ds, closure, &pair) } {
        return fast;
    }
    // SAFETY: Delegating to `apply_closure_slice`.
    or_raise_invalid_arg(unsafe { apply_closure_slice(ds, closure.cast_unsigned(), &pair) })
}

/// Applies `closure` to 3 arguments `(arg0, arg1, arg2)` (`@olang_rt_apply3`).
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `closure` - Raw closure `RuntimeValue`.
/// * `arg0` - First argument word.
/// * `arg1` - Second argument word.
/// * `arg2` - Third argument word.
///
/// # Returns
/// Raw return `RuntimeValue`.
///
/// # Safety
/// Caller must pass a live `Closure_tag` block `closure`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_apply3(
    ds: *mut CamlDomainState,
    closure: i64,
    arg0: i64,
    arg1: i64,
    arg2: i64,
) -> i64 {
    let triple = [arg0, arg1, arg2];
    // SAFETY: Caller passes valid runtime words; fast path validates tag, wosize, arity, and code pointer.
    if let Some(fast) = unsafe { try_fast_apply_exact(ds, closure, &triple) } {
        return fast;
    }
    // SAFETY: Delegating to `apply_closure_slice`.
    or_raise_invalid_arg(unsafe { apply_closure_slice(ds, closure.cast_unsigned(), &triple) })
}

/// Applies `closure` to 4 arguments `(arg0, arg1, arg2, arg3)` (`@olang_rt_apply4`).
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `closure` - Raw closure `RuntimeValue`.
/// * `arg0` - First argument word.
/// * `arg1` - Second argument word.
/// * `arg2` - Third argument word.
/// * `arg3` - Fourth argument word.
///
/// # Returns
/// Raw return `RuntimeValue`.
///
/// # Safety
/// Caller must pass a live `Closure_tag` block `closure`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn olang_rt_apply4(
    ds: *mut CamlDomainState,
    closure: i64,
    arg0: i64,
    arg1: i64,
    arg2: i64,
    arg3: i64,
) -> i64 {
    let quad = [arg0, arg1, arg2, arg3];
    // SAFETY: Caller passes valid runtime words; fast path validates tag, wosize, arity, and code pointer.
    if let Some(fast) = unsafe { try_fast_apply_exact(ds, closure, &quad) } {
        return fast;
    }
    // SAFETY: Delegating to `apply_closure_slice`.
    or_raise_invalid_arg(unsafe { apply_closure_slice(ds, closure.cast_unsigned(), &quad) })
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
    let stdlib_fp: unsafe extern "C" fn(i64, i64, *const i64) -> i64 =
        super::program_entry::olang_rt_stdlib_prim;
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
            super::program_entry::olang_rt_stdlib_prim(name_bits, rest_len, rest.as_ptr())
        };
    }
    let res = match usize::try_from(num_args) {
        Ok(0) if addr != 0 => {
            // SAFETY: 0-arg C external call.
            let f = unsafe { core::mem::transmute::<usize, unsafe extern "C" fn() -> i64>(addr) };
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
            reason: format!("invalid olang_rt_c_call_gc num_args={num_args} or null fn/arg_ptr"),
        }),
    };
    or_raise_invalid_arg(res)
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
    let (kind, init_thunk) = if ret_handler.cast_unsigned() == RuntimeValue::UNIT.raw()
        && exn_handler.cast_unsigned() == RuntimeValue::UNIT.raw()
        && !RuntimeValue::from_raw(eff_handler.cast_unsigned()).is_immediate()
    {
        (
            super::fiber_engine::HwFiberKind::Shallow,
            eff_handler.cast_unsigned(),
        )
    } else {
        (
            super::fiber_engine::HwFiberKind::Deep,
            RuntimeValue::UNIT.raw(),
        )
    };
    let k = or_raise_invalid_arg(super::fiber_engine::create_fiber_continuation(
        kind,
        super::fiber_engine::EffDispatchMode::TuplePair,
        [
            ret_handler.cast_unsigned(),
            exn_handler.cast_unsigned(),
            eff_handler.cast_unsigned(),
        ],
        init_thunk,
    ));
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
    unsafe { super::fiber_engine::runstack_from_compiler_op(ds, cont_word, fn_val, arg_val) }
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
    unsafe { super::fiber_engine::resume_from_compiler_op(ds, cont_word, fn_val, arg_val) }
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
    let ds_ptr = ensure_thread_domain_ptr();
    // SAFETY: Performing `eff_val` on active hardware fiber.
    unsafe { super::fiber_engine::perform_on_active_fiber(ds_ptr, eff_val.cast_unsigned()) }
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
    unsafe { super::fiber_engine::discontinue_from_compiler_op(ds, cont_word, exn_val) }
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
    unsafe { super::fiber_engine::reperform_and_chain(ds, eff_val.cast_unsigned(), cont_rv) }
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

    let handle = std::thread::spawn(move || {
        let _ = ensure_thread_domain_ptr();
        let outcome = super::catch_caml_exception(|| {
            let ds = ensure_thread_domain_ptr();
            // SAFETY: Applying promoted `promoted_cl(Val_unit)` on child OS thread.
            let res =
                unsafe { olang_rt_apply1(ds, promoted_cl, RuntimeValue::UNIT.raw().cast_signed()) };
            RuntimeValue::from_raw(res.cast_unsigned())
        });
        let sp_anchor: u64 = 0;
        let exit_sp = (&raw const sp_anchor).addr();
        let outcome = match outcome {
            ArchCatchOutcome::Returned(w) => {
                let [p] = super::concurrency_and_gc::ensure_promoted_to_major(
                    [RuntimeValue::from_raw(w)],
                    exit_sp,
                );
                ArchCatchOutcome::Returned(p.raw())
            }
            ArchCatchOutcome::Raised(w) => {
                let [p] = super::concurrency_and_gc::ensure_promoted_to_major(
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
        super::detach_current_thread_domain();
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
    #[cfg(target_os = "unknown")]
    {
        raise_named_with_rust_str("Sys_error", SINGLE_THREADED_WASM_SPAWN_ERR);
    }
    #[cfg(not(target_os = "unknown"))]
    {
        let join_ptr =
            ptr::with_exposed_provenance_mut::<std::thread::JoinHandle<ArchCatchOutcome>>(raw_addr);
        // SAFETY: Reclaiming `Box` created in `olang_rt_domain_spawn` and zeroing word 1 against double-join.
        let jh = unsafe {
            ptr.add(1).write(0);
            *Box::from_raw(join_ptr)
        };
        // SAFETY: Release STW participation while blocked waiting for child OS thread exit.
        unsafe { super::caml_release_runtime_system() };
        let join_res = jh.join();
        unsafe { super::caml_acquire_runtime_system() };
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
    unsafe { super::caml_modify(ptr, val) };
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
    super::concurrency_and_gc::make_lazy_block_rt(thunk, caller_sp)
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
    super::concurrency_and_gc::force_lazy_block_rt(lz, caller_sp)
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
    let [promoted] = super::concurrency_and_gc::ensure_promoted_to_major([rv], caller_sp);
    promoted.raw().cast_signed()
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
pub(super) unsafe fn parse_marshal_flag_list(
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
    super::memprof::maybe_sample_allocation(
        val,
        words,
        false,
        super::memprof::MemprofAllocSource::Marshal,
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
    super::program_entry::marshal_output_value_to_channel(chan, v, flags)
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
    super::program_entry::marshal_input_value_from_channel(chan)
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

/// Starts `Runtime_events` ring buffers (`Runtime_events.start`).
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_runtime_events_start() -> CamlValue {
    let ts = crate::runtime_events::monotonic_now_ns();
    or_raise_invalid_arg(with_global_inner(|inner| inner.events.start(ts)));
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
    or_raise_invalid_arg(with_global_inner(|inner| inner.events.pause(ts)));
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
    or_raise_invalid_arg(with_global_inner(|inner| inner.events.resume(ts)));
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
pub unsafe extern "C" fn caml_runtime_events_create_cursor(target: CamlValue) -> CamlValue {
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
        inner
            .events
            .domain_ring_mut(dom)
            .and_then(|ring| ring.emit_user(ts, id_u32, &sub))
    });
    or_raise_invalid_arg(res);
    to_c_val(RuntimeValue::UNIT)
}
