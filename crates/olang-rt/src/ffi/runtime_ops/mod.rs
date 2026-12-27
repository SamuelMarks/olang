// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Compiler-lowered `@olang_rt_*` closure applicator trampolines and C primitive re-exports.
//!
//! Implements `InlineArgBuffer`, `UniformApplyStep`, `call_closure_fast_1_to_7`, and `olang_rt_apply1..N`.

use super::{ensure_thread_domain_ptr, or_raise_invalid_arg};
use crate::domain::{AbiPtr64, CamlDomainState};
use crate::value::RuntimeValue;
use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::BlockTag;
use std::ptr;

/// GC safepoints, float-array/shr allocation, PAP closure constructors, fiber/domain entrypoints, and `Atomic` barriers.
mod array_bytes_atomic;
pub(in crate::ffi) use array_bytes_atomic::search_method_table;
pub use array_bytes_atomic::{
    UNIFORM_CLOS_ABI_TAG_BIT, olang_rt_alloc_double_array, olang_rt_alloc_shr,
    olang_rt_alloc_stack, olang_rt_atomic_write_barrier, olang_rt_call_gc, olang_rt_discontinue,
    olang_rt_dls_get, olang_rt_dls_set, olang_rt_domain_join, olang_rt_domain_spawn,
    olang_rt_force_lazy, olang_rt_lookup_method, olang_rt_make_lazy,
    olang_rt_note_inline_method_cache, olang_rt_perform, olang_rt_promote_shared,
    olang_rt_reperform, olang_rt_resume, olang_rt_runstack,
};
/// Exception traps, polymorphic comparison, `Hashtbl.seeded_hash` (`caml_hash`), `Marshal`, and `Runtime_events` cursors.
mod events_and_hash;
pub(in crate::ffi) use events_and_hash::parse_marshal_flag_list;
pub use events_and_hash::{
    caml_compare, caml_equal, caml_greaterequal, caml_greaterthan, caml_hash, caml_input_value,
    caml_input_value_from_bytes, caml_input_value_from_string, caml_lessequal, caml_lessthan,
    caml_marshal_data_size, caml_marshal_string_data_size, caml_notequal, caml_output_value,
    caml_output_value_to_buffer, caml_output_value_to_bytes, caml_output_value_to_string,
    caml_runtime_events_advance_cursor, caml_runtime_events_create_cursor,
    caml_runtime_events_free_cursor, caml_runtime_events_path, caml_runtime_events_pause,
    caml_runtime_events_resume, caml_runtime_events_snapshot_rings, caml_runtime_events_start,
    caml_runtime_events_user_write, olang_rt_c_call_gc, olang_rt_caml_compare, olang_rt_caml_equal,
    olang_rt_caml_notequal, olang_rt_pop_exn_trap, olang_rt_push_exn_trap,
    olang_rt_push_inline_exn_trap, olang_rt_raise, olang_rt_release_inline_exn_trap,
    olang_rt_take_caught_exn, olang_rt_wasm_try_inline,
};

use array_bytes_atomic::{
    UNIFORM_CLOS_ARITY_MASK, alloc_partial_closure, alloc_uniform_partial_closure,
};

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

/// Outcome of a single uniform-ABI closure application step inside [`apply_closure_slice`].
enum UniformApplyStep {
    /// Final return word (either exact saturation or newly allocated partial closure).
    Finished(i64),
    /// Over-applied intermediate step returning `(next_closure_bits, new_arg_cursor)`.
    Continue {
        /// Next closure raw bits to apply to remaining unconsumed arguments.
        next_closure: u64,
        /// Updated argument cursor index.
        next_cursor: usize,
    },
}

/// Executes one partial, exact, or over-applied step on a `UNIFORM_CLOS_ABI_TAG_BIT` closure.
///
/// # Arguments
/// * `active_ds` - Executing `*mut CamlDomainState`.
/// * `clos_and_code` - Pair `(closure_bits, code_word)`.
/// * `arity` - Non-zero uniform closure arity.
/// * `owned_args` - Stack-first argument buffer.
/// * `arg_cursor` - Current index in `owned_args`.
///
/// # Returns
/// [`UniformApplyStep`] indicating completion or over-application continuation.
///
/// # Errors
/// Returns [`OlangError`] on allocation or indirect call failure.
///
/// # Safety
/// Caller must ensure `active_ds` is valid and `clos_and_code` comes from a live uniform closure.
unsafe fn apply_uniform_closure_step(
    active_ds: *mut CamlDomainState,
    clos_and_code: (u64, u64),
    arity: usize,
    owned_args: &mut InlineArgBuffer<16>,
    arg_cursor: usize,
) -> OlangResult<UniformApplyStep> {
    let (closure_bits, code_word) = clos_and_code;
    let total_arg_len = owned_args.as_slice().len();
    let rem_len = total_arg_len.saturating_sub(arg_cursor);
    if rem_len < arity {
        let tail = owned_args.as_slice().get(arg_cursor..).unwrap_or(&[]);
        // SAFETY: `active_ds` is valid on the executing domain.
        let p_res = unsafe {
            alloc_uniform_partial_closure(
                active_ds,
                closure_bits,
                arity.saturating_sub(rem_len),
                tail,
            )
        };
        let p = p_res?;
        return Ok(UniformApplyStep::Finished(p));
    }
    let next_cursor = arg_cursor.saturating_add(arity);
    let step_args = owned_args
        .as_slice()
        .get(arg_cursor..next_cursor)
        .unwrap_or(&[]);
    // SAFETY: `&raw const closure_bits` has 1 readable `u64` word (`clos_ptr`).
    let call_buf =
        unsafe { InlineArgBuffer::<16>::from_env_and_args(&raw const closure_bits, 1, step_args) };
    let code_addr = usize::try_from(code_word).unwrap_or(0);
    if next_cursor >= total_arg_len {
        // SAFETY: Final saturated uniform step `(ds, clos_ptr, step_args...)`.
        let out = unsafe { call_closure_code(active_ds, code_addr, call_buf.as_slice()) }?;
        return Ok(UniformApplyStep::Finished(out));
    }
    // SAFETY: `active_ds` is valid and `next_cursor < total_arg_len`.
    let next_closure = unsafe {
        call_overapplied_step_with_rooted_tail(
            active_ds,
            code_addr,
            call_buf.as_slice(),
            owned_args,
            next_cursor,
        )
    }?;
    Ok(UniformApplyStep::Continue {
        next_closure,
        next_cursor,
    })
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
pub(super) unsafe fn apply_closure_slice(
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
        // SAFETY: Word 1 stores tagged `(((env_start << 32) | arity) << 1) | 1` (plus optional bit 62).
        let closinfo_word = unsafe { ptr.add(1).read() };
        let is_uniform_abi = (closinfo_word & UNIFORM_CLOS_ABI_TAG_BIT) != 0;
        let raw_info = closinfo_word >> 1;
        let arity = usize::try_from(raw_info & 0xFFFF_FFFF).unwrap_or(0);
        if arity == 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "closure",
                reason: String::from("apply: zero closure arity"),
            });
        }
        if is_uniform_abi {
            // SAFETY: `active_ds` is valid and `(closure_bits, code_word)` comes from a live uniform closure.
            match unsafe {
                apply_uniform_closure_step(
                    active_ds,
                    (closure_bits, code_word),
                    arity,
                    &mut owned_args,
                    arg_cursor,
                )
            }? {
                UniformApplyStep::Finished(res) => return Ok(res),
                UniformApplyStep::Continue {
                    next_closure,
                    next_cursor,
                } => {
                    closure_bits = next_closure;
                    arg_cursor = next_cursor;
                    continue;
                }
            }
        }
        // SAFETY: `cl_rv` is a verified `Closure_tag` or `Infix_tag` block.
        let parent_rv = unsafe { cl_rv.resolve_enclosing_closure()? };
        // SAFETY: `parent_rv` is the enclosing `Closure_tag` block.
        let parent_hdr = unsafe { parent_rv.read_header()? };
        let parent_ptr = parent_rv.as_block_ptr()?;
        let parent_wosize = usize::try_from(parent_hdr.wosize_words).unwrap_or(2);
        let packed_env_start = usize::try_from((raw_info >> 32) & 0x1FFF_FFFF).unwrap_or(0);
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
        // SAFETY: `active_ds` is valid and `arg_cursor < total_arg_len`.
        closure_bits = unsafe {
            call_overapplied_step_with_rooted_tail(
                active_ds,
                code_addr,
                call_buf.as_slice(),
                &mut owned_args,
                arg_cursor,
            )
        }?;
    }
}

/// Calls `code_addr(active_ds, step_words)` while rooting `owned_args[arg_cursor..]` on `active_ds.local_roots`.
///
/// # Arguments
/// * `active_ds` - Executing `*mut CamlDomainState`.
/// * `code_addr` - Non-zero compiled closure code address.
/// * `step_words` - Saturated argument slice for the current closure step.
/// * `owned_args` - Full argument buffer holding unconsumed tail elements `arg_cursor..`.
/// * `arg_cursor` - Start index of unconsumed tail arguments (`< owned_args.as_slice().len()`).
///
/// # Returns
/// Returned next-closure raw `u64` bits.
///
/// # Errors
/// Returns [`OlangError`] if `call_closure_code` fails.
///
/// # Safety
/// Caller must ensure `active_ds` is valid on the current thread and `code_addr` matches `step_words.len()`.
unsafe fn call_overapplied_step_with_rooted_tail(
    active_ds: *mut CamlDomainState,
    code_addr: usize,
    step_words: &[u64],
    owned_args: &mut InlineArgBuffer<16>,
    arg_cursor: usize,
) -> OlangResult<u64> {
    let total_arg_len = owned_args.as_slice().len();
    let rem_count = total_arg_len.saturating_sub(arg_cursor);
    let rem_ptr = owned_args
        .as_mut_slice()
        .get_mut(arg_cursor..)
        .map_or(ptr::null_mut(), <[u64]>::as_mut_ptr);
    // SAFETY: `rem_frame` is popped before returning (both `Ok` and `Err`).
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
    // SAFETY: Over-applied intermediate step is non-tail because remaining arguments will be applied afterward.
    let prev_elig = unsafe {
        (*active_ds).local_roots = AbiPtr64::from_mut_ptr(&raw mut rem_frame);
        core::mem::replace(&mut (*active_ds).fiber_tail_elig, 0)
    };
    // SAFETY: Invoking non-final step closure with rooted unconsumed tail arguments.
    let step_res = unsafe { call_closure_code(active_ds, code_addr, step_words) };
    let exit_ds = ensure_thread_domain_ptr();
    // SAFETY: Restoring `local_roots` and `fiber_tail_elig` on the active domain before the final step.
    unsafe {
        (*exit_ds).local_roots = prev_roots;
        (*exit_ds).fiber_tail_elig = prev_elig;
    };
    Ok(step_res?.cast_unsigned())
}

/// Converts a `u64` address/count to `usize` with zero `Result` temporaries on 64-bit frames.
///
/// # Arguments
/// * `v` - Unsigned 64-bit word.
///
/// # Returns
/// Truncated `usize` value (`v` unchanged on 64-bit targets).
#[inline]
pub(super) const fn u64_to_usize_fast(v: u64) -> usize {
    #[cfg(target_pointer_width = "64")]
    {
        usize::from_ne_bytes(v.to_ne_bytes())
    }
    #[cfg(target_pointer_width = "32")]
    {
        let [b0, b1, b2, b3, _, _, _, _] = v.to_le_bytes();
        usize::from_le_bytes([b0, b1, b2, b3])
    }
}

/// Converts a `usize` count to `u64` with zero `Result` temporaries on 64-bit frames.
///
/// # Arguments
/// * `v` - Unsigned word count.
///
/// # Returns
/// `u64` value (`v` unchanged on 64-bit targets).
#[inline]
const fn usize_to_u64_fast(v: usize) -> u64 {
    #[cfg(target_pointer_width = "64")]
    {
        u64::from_ne_bytes(v.to_ne_bytes())
    }
    #[cfg(target_pointer_width = "32")]
    {
        let [b0, b1, b2, b3] = v.to_le_bytes();
        u64::from_le_bytes([b0, b1, b2, b3, 0, 0, 0, 0])
    }
}

/// Decodes an exact-arity uniform (`Closure_tag` or `Infix_tag`, any capture count) or legacy standalone
/// `Closure_tag` (`0..=3` captures) block into `call_words` in a `< 96`-byte leaf frame on `2 KiB` fibers.
///
/// # Arguments
/// * `ds` - Non-null or null `*mut CamlDomainState`.
/// * `closure` - Raw `i64` closure word.
/// * `args` - Supplied call arguments (`len` in `1..=4`).
/// * `call_words` - Destination 7-word buffer populated with `0..total` words.
///
/// # Returns
/// `Some((code_addr, total))` when `closure` matches exact arity, or `None`.
///
/// # Safety
/// Caller must pass valid OCaml runtime values and `args.len() <= 4`.
#[inline(never)]
pub(super) const unsafe fn decode_fast_apply_target(
    ds: *mut CamlDomainState,
    closure: i64,
    args: &[i64],
    call_words: &mut [u64; 7],
) -> Option<(usize, usize)> {
    if ds.is_null() || (closure & 1) != 0 || closure == 0 {
        return None;
    }
    let ptr = ptr::with_exposed_provenance::<u64>(u64_to_usize_fast(closure.cast_unsigned()));
    // SAFETY: `closure` is a non-null aligned heap block pointer (`LSB == 0`).
    let hdr_raw = unsafe { ptr.sub(1).read() };
    let tag_byte = hdr_raw & 0xFF;
    let wosize = u64_to_usize_fast(hdr_raw >> 10);
    if !((tag_byte == 247 && wosize >= 2) || (tag_byte == 249 && wosize >= 3)) {
        return None;
    }
    // SAFETY: `Closure_tag` (`wosize >= 2`) and `Infix_tag` (`wosize >= 3`) expose `code` and `closinfo` at `0..=1`.
    let code_word = unsafe { ptr.read() };
    let closinfo = unsafe { ptr.add(1).read() };
    if code_word == 0 {
        return None;
    }
    let arg_len = args.len();
    let expected_arity_tag = (usize_to_u64_fast(arg_len) << 1) | 1;
    let dst = call_words.as_mut_ptr();
    let arg_ptr = args.as_ptr();
    if (closinfo & UNIFORM_CLOS_ARITY_MASK) == (UNIFORM_CLOS_ABI_TAG_BIT | expected_arity_tag) {
        // SAFETY: `dst[0]` holds `closure` and `dst[1..=arg_len]` holds `args` (`1 + arg_len <= 5 <= 7`).
        unsafe { dst.write(closure.cast_unsigned()) };
        let mut aidx = 0;
        while aidx < arg_len {
            // SAFETY: `1 + aidx <= 5 < 7` and `aidx < args.len()`.
            unsafe {
                dst.add(aidx.wrapping_add(1))
                    .write(arg_ptr.add(aidx).read().cast_unsigned());
            }
            aidx = aidx.wrapping_add(1);
        }
        return Some((u64_to_usize_fast(code_word), arg_len.wrapping_add(1)));
    }
    if tag_byte != 247 || wosize > 5 || closinfo != expected_arity_tag {
        return None;
    }
    let cap_len = wosize.wrapping_sub(2);
    let mut cidx = 0;
    while cidx < cap_len {
        // SAFETY: `2 + cidx < wosize <= 5` and `cidx < 3 < 7`.
        unsafe { dst.add(cidx).write(ptr.add(cidx.wrapping_add(2)).read()) };
        cidx = cidx.wrapping_add(1);
    }
    let mut aidx = 0;
    while aidx < arg_len {
        // SAFETY: `cap_len + aidx <= 3 + 4 == 7` and `aidx < args.len()`.
        unsafe {
            dst.add(cap_len.wrapping_add(aidx))
                .write(arg_ptr.add(aidx).read().cast_unsigned());
        }
        aidx = aidx.wrapping_add(1);
    }
    Some((u64_to_usize_fast(code_word), cap_len.wrapping_add(arg_len)))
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
#[inline(never)]
unsafe fn try_fast_apply_exact(
    ds: *mut CamlDomainState,
    closure: i64,
    args: &[i64],
) -> Option<i64> {
    let mut call_words = [0_u64; 7];
    // SAFETY: Caller passes valid OCaml runtime values and `args.len() <= 4`.
    let (code_addr, total) =
        unsafe { decode_fast_apply_target(ds, closure, args, &mut call_words) }?;
    // SAFETY: `total` is guaranteed in `1..=7` (`0..=3` captures + `1..=4` args) and matches `closinfo` arity.
    Some(unsafe { call_closure_fast_1_to_7(ds, code_addr, &call_words, total) })
}

/// Compact-frame (`< 64`-byte stack) exact-arity dispatcher for `2..=7` total closure words
/// (`olang_rt_apply1` dispatches `total == 1` via [`decode_unary_zero_cap_code`]) so closure calls
/// inside `2 KiB` (`Dynamic2KiB`) fibers never allocate wide debug pattern frames.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `code_addr` - Non-zero compiled closure code pointer.
/// * `call_words` - 7-word array holding `0..total` capture + argument words.
/// * `total` - Exact active word count in `2..=7`.
///
/// # Returns
/// Raw `i64` closure return word.
///
/// # Safety
/// Caller must ensure `total` is in `2..=7` and `code_addr` matches an `extern "C"` function taking `(ds, i64 x total)`.
unsafe fn call_closure_fast_1_to_7(
    ds: *mut CamlDomainState,
    code_addr: usize,
    call_words: &[u64; 7],
    total: usize,
) -> i64 {
    if total == 2 {
        type F2 = unsafe extern "C" fn(*mut CamlDomainState, i64, i64) -> i64;
        let w0 = call_words.first().copied().unwrap_or(0).cast_signed();
        let w1 = call_words.get(1).copied().unwrap_or(0).cast_signed();
        // SAFETY: Caller guarantees `code_addr` has exact 2-word signature.
        let f = unsafe { core::mem::transmute::<usize, F2>(code_addr) };
        return unsafe { f(ds, w0, w1) };
    }
    // SAFETY: Delegating `total` in `3..=7` out-of-line so `total == 2` keeps a `< 48`B debug frame on `2 KiB` fibers!
    unsafe { call_closure_fast_3_to_7(ds, code_addr, call_words, total) }
}

/// Out-of-line exact-arity dispatcher for `3..=7` total closure words so [`call_closure_fast_1_to_7`]
/// allocates zero `3..=7`-arity locals on its `total == 2` frame in unoptimized builds.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `code_addr` - Non-zero compiled closure code pointer.
/// * `call_words` - 7-word array holding `0..total` capture + argument words.
/// * `total` - Exact active word count in `3..=7`.
///
/// # Returns
/// Raw `i64` closure return word.
///
/// # Safety
/// Caller must ensure `total` is in `3..=7` and `code_addr` matches an `extern "C"` function taking `(ds, i64 x total)`.
#[inline(never)]
unsafe fn call_closure_fast_3_to_7(
    ds: *mut CamlDomainState,
    code_addr: usize,
    call_words: &[u64; 7],
    total: usize,
) -> i64 {
    let [u0, u1, u2, u3, u4, u5, u6] = *call_words;
    let (w0, w1, w2, w3, w4, w5, w6) = (
        u0.cast_signed(),
        u1.cast_signed(),
        u2.cast_signed(),
        u3.cast_signed(),
        u4.cast_signed(),
        u5.cast_signed(),
        u6.cast_signed(),
    );
    match total {
        3 => {
            type F3 = unsafe extern "C" fn(*mut CamlDomainState, i64, i64, i64) -> i64;
            // SAFETY: Caller guarantees `code_addr` has exact 3-word signature.
            let f = unsafe { core::mem::transmute::<usize, F3>(code_addr) };
            unsafe { f(ds, w0, w1, w2) }
        }
        4 => {
            type F4 = unsafe extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64) -> i64;
            // SAFETY: Caller guarantees `code_addr` has exact 4-word signature.
            let f = unsafe { core::mem::transmute::<usize, F4>(code_addr) };
            unsafe { f(ds, w0, w1, w2, w3) }
        }
        5 => {
            type F5 = unsafe extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64, i64) -> i64;
            // SAFETY: Caller guarantees `code_addr` has exact 5-word signature.
            let f = unsafe { core::mem::transmute::<usize, F5>(code_addr) };
            unsafe { f(ds, w0, w1, w2, w3, w4) }
        }
        6 => {
            type F6 =
                unsafe extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64, i64, i64) -> i64;
            // SAFETY: Caller guarantees `code_addr` has exact 6-word signature.
            let f = unsafe { core::mem::transmute::<usize, F6>(code_addr) };
            unsafe { f(ds, w0, w1, w2, w3, w4, w5) }
        }
        _ => {
            type F7 = unsafe extern "C" fn(
                *mut CamlDomainState,
                i64,
                i64,
                i64,
                i64,
                i64,
                i64,
                i64,
            ) -> i64;
            // SAFETY: `total` is in `1..=7`, so remaining case is `total == 7`.
            let f = unsafe { core::mem::transmute::<usize, F7>(code_addr) };
            unsafe { f(ds, w0, w1, w2, w3, w4, w5, w6) }
        }
    }
}

/// Out-of-line slow-path closure evaluator (`Infix_tag`, >3 captures, currying, or over-application)
/// running on the active OCaml fiber stack (chaining a `2x` segment when `< 2 KiB` headroom remains)
/// so `Effect.perform` inside curried/over-applied closures suspends the fiber stack rather than `c_stack`.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `closure` - Raw `u64` closure word.
/// * `args` - Argument word slice.
///
/// # Returns
/// Raw `i64` closure return word.
///
/// # Safety
/// Caller must pass a live `Closure_tag`/`Infix_tag` block and valid `args`.
#[inline(never)]
unsafe fn apply_closure_slice_or_raise(
    ds: *mut CamlDomainState,
    closure: u64,
    args: &[i64],
) -> i64 {
    super::fiber_engine::run_on_chained_fiber_segment_if_low_headroom(2048, || {
        // SAFETY: Caller guarantees valid closure and argument words; `ds` is refreshed on active domain.
        let cur_ds = if ds.is_null() {
            ds
        } else {
            ensure_thread_domain_ptr()
        };
        or_raise_invalid_arg(unsafe { apply_closure_slice(cur_ds, closure, args) })
    })
}

/// Decodes a 0-capture unary `Closure_tag` code pointer in an isolated leaf frame so [`olang_rt_apply1`]'s
/// live stack frame across `f(ds, arg)` stays `< 48` bytes on `2 KiB` (`Dynamic2KiB`) fibers.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `closure` - Raw `i64` closure word.
///
/// # Returns
/// `Some(fn_ptr)` when `closure` is a non-null 0-capture unary `Closure_tag` block, else `None`.
///
/// # Safety
/// Caller must pass a valid OCaml runtime word `closure`.
#[inline(never)]
pub(super) unsafe fn decode_unary_zero_cap_code(
    ds: *mut CamlDomainState,
    closure: i64,
) -> Option<unsafe extern "C" fn(*mut CamlDomainState, i64) -> i64> {
    type F1 = unsafe extern "C" fn(*mut CamlDomainState, i64) -> i64;
    if ds.is_null() || (closure & 1) != 0 || closure == 0 {
        return None;
    }
    let ptr =
        ptr::with_exposed_provenance::<u64>(usize::try_from(closure.cast_unsigned()).unwrap_or(0));
    // SAFETY: `closure` is a non-null aligned heap block pointer (`LSB == 0`).
    let hdr_raw = unsafe { ptr.sub(1).read() };
    if (hdr_raw & 0xFF) != 247 || (hdr_raw >> 10) != 2 {
        return None;
    }
    // SAFETY: `wosize == 2`, so words `0` (`code`) and `1` (`closinfo`) are readable.
    let code_word = unsafe { ptr.read() };
    // SAFETY: Word `1` is `closinfo`.
    let closinfo = unsafe { ptr.add(1).read() };
    if closinfo != 3 || code_word == 0 {
        return None;
    }
    let code_addr = usize::try_from(code_word).unwrap_or(0);
    // SAFETY: `closinfo == 3` and `wosize == 2` certify a 0-capture unary `extern "C"` entrypoint.
    Some(unsafe { core::mem::transmute::<usize, F1>(code_addr) })
}

/// Out-of-line unary fallback dispatcher for captured/curried/over-applied closures so [`olang_rt_apply1`]
/// allocates zero extra stack temporaries on its hot frame.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `closure` - Raw closure word.
/// * `arg` - Raw argument word.
///
/// # Returns
/// Raw `i64` closure return word.
///
/// # Safety
/// Caller must pass valid OCaml runtime words.
#[inline(never)]
unsafe fn apply1_captured_or_slow(ds: *mut CamlDomainState, closure: i64, arg: i64) -> i64 {
    let single = [arg];
    // SAFETY: Caller passes valid runtime words; fast path validates tag, wosize, arity, and code pointer.
    if let Some(fast) = unsafe { try_fast_apply_exact(ds, closure, &single) } {
        return fast;
    }
    // SAFETY: Delegating slow path to `apply_closure_slice_or_raise`.
    unsafe { apply_closure_slice_or_raise(ds, closure.cast_unsigned(), &single) }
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
    // SAFETY: Leaf decode checks `ds` and `closure` header before returning `Some(f)`.
    if let Some(f) = unsafe { decode_unary_zero_cap_code(ds, closure) } {
        // SAFETY: Invoking 0-capture legacy unary closure with minimal `< 48`-byte caller frame.
        return unsafe { f(ds, arg) };
    }
    // SAFETY: Delegating uniform, captured, and multi-arity closures out-of-line.
    unsafe { apply1_captured_or_slow(ds, closure, arg) }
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
    // SAFETY: Delegating slow path to `apply_closure_slice_or_raise`.
    unsafe { apply_closure_slice_or_raise(ds, closure.cast_unsigned(), &pair) }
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
    // SAFETY: Delegating slow path to `apply_closure_slice_or_raise`.
    unsafe { apply_closure_slice_or_raise(ds, closure.cast_unsigned(), &triple) }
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
    // SAFETY: Delegating slow path to `apply_closure_slice_or_raise`.
    unsafe { apply_closure_slice_or_raise(ds, closure.cast_unsigned(), &quad) }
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
