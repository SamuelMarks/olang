// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `Obj.*` reflection, `Array` helpers, `Weak.*`/`Ephemeron.*` SATB barriers, and `Sys` runtime primitives.

use crate::domain::{AbiPtr64, CamlDomainState, CamlRootsBlock};
use crate::ffi::{
    AllocTarget, alloc_block_internal, ensure_thread_domain_ptr, or_raise_invalid_arg,
    raise_named_with_rust_str, register_named_value_rust, with_global_inner, with_thread_domain,
    write_block_words_unchecked,
};
use crate::gc_major::{EphemeronId, MajorGcPhase, MajorHeap, WeakArrayId};
use crate::gc_minor::MAX_YOUNG_WOSIZE;
use crate::marshal::alloc_boxed_nativeint;
use crate::ports::{HostMemoryPort, active_wasm_host_io_port};
use crate::value::{DecodedHeader, RuntimeValue};
use olang_error::OlangResult;
use olang_types::ocaml_abi::{BlockTag, GcHeaderWord, Wosize};
use std::collections::BTreeSet;
use std::sync::atomic::Ordering;
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
use std::time::{SystemTime, UNIX_EPOCH};

use super::{RUNTIME_WARNINGS_ENABLED, param_int, param_rv, run_minor_gc_coordinated};

/// Scans unpromoted young nursery blocks `[young_ptr, young_end)` on a paused peer domain,
/// pushing any payload `*mut u64` slots that reference `MajorHeap` blocks into `root_slots`.
///
/// # Arguments
/// * `state` - Paused peer domain's [`CamlDomainState`].
/// * `major_heap` - Shared [`MajorHeap`] membership oracle.
/// * `root_slots` - Destination root-slot buffer.
pub(super) fn collect_peer_young_to_major_slots(
    state: &CamlDomainState,
    major_heap: &MajorHeap<HostMemoryPort>,
    root_slots: &mut Vec<*mut u64>,
) {
    let mut cur = state.young_ptr.addr();
    let end = state.young_end.addr();
    while cur.saturating_add(8) <= end {
        let hdr_ptr = core::ptr::with_exposed_provenance_mut::<u64>(cur);
        // SAFETY: `cur` walks aligned block headers inside `[young_ptr, young_end)` of a paused domain.
        let hdr = DecodedHeader::from_raw(unsafe { hdr_ptr.read() });
        let wo = usize::try_from(hdr.wosize_words).unwrap_or(0);
        let step_bytes = wo.saturating_add(1).saturating_mul(8);
        if hdr.is_scannable() {
            // SAFETY: `[hdr_ptr + 1 .. hdr_ptr + 1 + wo)` lies inside `[young_ptr, young_end)`.
            let base = unsafe { hdr_ptr.add(1) };
            // SAFETY: `base` points to `wo` payload words inside `[young_ptr, young_end)`.
            let infix_limit = unsafe { hdr.closure_infix_scan_limit(base) };
            let mut idx = usize::from(hdr.tag == BlockTag::Closure);
            while idx < wo {
                // SAFETY: `idx < wo` inside validated young block.
                let fptr = unsafe { base.add(idx) };
                // SAFETY: Reading aligned 64-bit payload slot.
                let word = unsafe { fptr.read() };
                if DecodedHeader::is_embedded_infix_header_at(word, idx, wo, infix_limit) {
                    idx = idx.saturating_add(2);
                    continue;
                }
                if major_heap.has_block_raw(word) {
                    root_slots.push(fptr);
                }
                idx = idx.saturating_add(1);
            }
        }
        cur = cur.saturating_add(step_bytes);
    }
}

/// Promotes `vals` to `MajorHeap` if any value currently resides in any active domain's young
/// minor arena, returning the updated post-promotion [`RuntimeValue`] array.
///
/// # Arguments
/// * `vals` - Candidate [`RuntimeValue`] array.
/// * `caller_sp` - Approximate caller stack pointer for root scanning.
///
/// # Returns
/// Post-promotion [`RuntimeValue`] array.
pub(in crate::ffi) fn ensure_promoted_to_major<const N: usize>(
    vals: [RuntimeValue; N],
    caller_sp: usize,
) -> [RuntimeValue; N] {
    if !vals.iter().any(|v| v.is_block()) {
        return vals;
    }
    let mut raw_words: [u64; N] = vals.map(RuntimeValue::raw);
    let needs_minor = with_thread_domain(|tctx| {
        vals.iter()
            .any(|v| crate::ffi::is_any_domain_young_block(&tctx.state, *v))
    });
    if needs_minor {
        let ds = ensure_thread_domain_ptr();
        // SAFETY: `ds` is valid on the calling thread; `frame` is popped before returning.
        unsafe {
            let tbl_ptr: *mut u64 = raw_words.as_mut_ptr();
            let mut frame = CamlRootsBlock {
                next: (*ds).local_roots,
                ntables: 1,
                nitems: i64::try_from(N).unwrap_or(0),
                tables: [
                    AbiPtr64::from_mut_ptr(tbl_ptr),
                    AbiPtr64::null(),
                    AbiPtr64::null(),
                    AbiPtr64::null(),
                    AbiPtr64::null(),
                ],
            };
            (*ds).local_roots = AbiPtr64::from_mut_ptr(&raw mut frame);
            let res = run_minor_gc_coordinated(caller_sp);
            (*ds).local_roots = frame.next;
            or_raise_invalid_arg(res);
        }
    }
    raw_words.map(RuntimeValue::from_raw)
}

/// Allocates a block via `alloc_block_internal(wosize, tag_u8, AllocTarget::YoungPreferred)` while
/// rooting `vals` in a stack [`CamlRootsBlock`] across any triggered nursery collection.
///
/// # Arguments
/// * `wosize` - Payload word count.
/// * `tag_u8` - Raw OCaml block tag byte.
/// * `vals` - Live [`RuntimeValue`]s rooted across allocation.
///
/// # Returns
/// Pair `(allocated_block, updated_rooted_vals)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on allocation failure.
pub(super) fn alloc_young_rooted<const N: usize>(
    wosize: usize,
    tag_u8: u8,
    vals: [RuntimeValue; N],
) -> OlangResult<(RuntimeValue, [RuntimeValue; N])> {
    if !vals.iter().any(|v| v.is_block()) {
        let blk = alloc_block_internal(wosize, tag_u8, AllocTarget::YoungPreferred)?;
        return Ok((blk, vals));
    }
    let mut raw_words: [u64; N] = vals.map(RuntimeValue::raw);
    let ds = ensure_thread_domain_ptr();
    // SAFETY: `ds` is valid on the calling thread; `frame` is unlinked before returning even on `Err`.
    let blk_res = unsafe {
        let tbl_ptr: *mut u64 = raw_words.as_mut_ptr();
        let mut frame = CamlRootsBlock {
            next: (*ds).local_roots,
            ntables: 1,
            nitems: i64::try_from(N).unwrap_or(0),
            tables: [
                AbiPtr64::from_mut_ptr(tbl_ptr),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
            ],
        };
        (*ds).local_roots = AbiPtr64::from_mut_ptr(&raw mut frame);
        let res = alloc_block_internal(wosize, tag_u8, AllocTarget::YoungPreferred);
        (*ds).local_roots = frame.next;
        res
    };
    let blk = blk_res?;
    Ok((blk, raw_words.map(RuntimeValue::from_raw)))
}

/// Constructs an OCaml `Option` (`None = Val_int(0)`, `Some x = Block(0, [x])`) in the minor nursery.
///
/// # Arguments
/// * `opt` - Optional [`RuntimeValue`] payload.
///
/// # Returns
/// Encoded OCaml `'a option` word.
fn encode_ocaml_option(opt: Option<RuntimeValue>) -> i64 {
    opt.map_or_else(
        || RuntimeValue::from_i64_wrapping(0).raw().cast_signed(),
        |v| {
            let (blk, [rooted_v]) = or_raise_invalid_arg(alloc_young_rooted(1, 0, [v]));
            // SAFETY: `blk` was freshly allocated with 1 payload word.
            unsafe { write_block_words_unchecked(blk, &[rooted_v.raw()]) };
            blk.raw().cast_signed()
        },
    )
}

/// Decodes an OCaml `'a option` (`None` -> `None`, `Some x` -> `Some(x)`).
///
/// # Arguments
/// * `val` - Encoded OCaml `'a option` [`RuntimeValue`].
///
/// # Returns
/// `Some(payload)` for `Some`, or `None` for `None`.
fn decode_ocaml_option(val: RuntimeValue) -> Option<RuntimeValue> {
    if val.is_immediate() {
        None
    } else {
        // SAFETY: Non-immediate `'a option` is `Some(x)` with field 0 = `x`.
        Some(or_raise_invalid_arg(unsafe { val.read_field(0) }))
    }
}

/// Shallowly clones a heap block into `MajorHeap` (used by `Weak.get_copy` / `Ephemeron.get_*_copy`).
///
/// # Arguments
/// * `val` - Source [`RuntimeValue`] to duplicate if heap-allocated.
///
/// # Returns
/// Cloned `MajorHeap` [`RuntimeValue`] (or `val` unchanged when immediate/zero-sized).
fn shallow_clone_value(val: RuntimeValue) -> RuntimeValue {
    if val.is_immediate() {
        return val;
    }
    // SAFETY: `val` is a live managed block.
    let hdr = or_raise_invalid_arg(unsafe { val.read_header() });
    let n = usize::try_from(hdr.wosize_words).unwrap_or(0);
    if n == 0 {
        return RuntimeValue::atom(hdr.tag);
    }
    let wo = or_raise_invalid_arg(Wosize::new(hdr.wosize_words));
    let dst = or_raise_invalid_arg(with_global_inner(|inner| {
        inner
            .major_heap
            .alloc_shr(wo, hdr.tag, RuntimeValue::UNIT.raw(), None)
    }));
    let s_ptr = or_raise_invalid_arg(val.as_block_ptr());
    let d_ptr = or_raise_invalid_arg(dst.as_block_ptr());
    // SAFETY: Copying `n` payload words from `val` to `dst`.
    unsafe { core::ptr::copy_nonoverlapping(s_ptr, d_ptr, n) };
    dst
}

/// Allocates an OCaml array of `len_bits` elements initialized to `init_bits`, using lock-free
/// minor-nursery bump allocation when `len <= MAX_YOUNG_WOSIZE` without forcing synchronous minor GC.
///
/// # Arguments
/// * `len_bits` - Tagged integer element count.
/// * `init_bits` - Initial element `RuntimeValue` word.
/// * `caller_sp` - Unused native stack anchor retained for caller ABI compatibility.
///
/// # Returns
/// Raw signed `RuntimeValue` of the allocated array or `Atom(0)`.
pub(in crate::ffi) fn make_vect_from_raw(len_bits: i64, init_bits: i64, caller_sp: usize) -> i64 {
    let _ = caller_sp;
    let Ok(len) = usize::try_from(len_bits >> 1) else {
        raise_named_with_rust_str("Invalid_argument", "Array.make");
    };
    if len == 0 {
        return RuntimeValue::atom(BlockTag::Structured(0))
            .raw()
            .cast_signed();
    }
    let init_arg = RuntimeValue::from_raw(init_bits.cast_unsigned());
    let len_u64 = u64::try_from(len).unwrap_or(u64::MAX);
    // SAFETY: `init_arg` is a valid OCaml value; `read_double` succeeds iff `init_arg` is a `Double_tag` block.
    if let Ok(flt) = unsafe { init_arg.read_double() } {
        let bits = flt.to_bits();
        if len_u64 <= MAX_YOUNG_WOSIZE {
            let blk = or_raise_invalid_arg(alloc_block_internal(
                len,
                BlockTag::DoubleArray.to_byte(),
                AllocTarget::YoungPreferred,
            ));
            let ptr = or_raise_invalid_arg(blk.as_block_ptr());
            for idx in 0..len {
                // SAFETY: `blk` was freshly allocated with `len` words.
                unsafe { ptr.add(idx).write(bits) };
            }
            return blk.raw().cast_signed();
        }
        let wo = or_raise_invalid_arg(Wosize::new(len_u64));
        let arr = or_raise_invalid_arg(with_global_inner(|inner| {
            inner
                .major_heap
                .alloc_shr(wo, BlockTag::DoubleArray, bits, None)
        }));
        return arr.raw().cast_signed();
    }

    if len_u64 <= MAX_YOUNG_WOSIZE {
        let (blk, [rooted_init]) = or_raise_invalid_arg(alloc_young_rooted(len, 0, [init_arg]));
        let fill = rooted_init.raw();
        let ptr = or_raise_invalid_arg(blk.as_block_ptr());
        for idx in 0..len {
            // SAFETY: `blk` was freshly allocated with `len` words.
            unsafe { ptr.add(idx).write(fill) };
        }
        return blk.raw().cast_signed();
    }

    let wo = or_raise_invalid_arg(Wosize::new(len_u64));
    let arr = or_raise_invalid_arg(with_global_inner(|inner| {
        if inner.major_heap.phase() == MajorGcPhase::Marking {
            // SAFETY: `init_arg` is a valid runtime value stored into a `BornBlack` large array.
            let _ = unsafe { inner.major_heap.shade_value(init_arg) };
        }
        inner
            .major_heap
            .alloc_shr(wo, BlockTag::Structured(0), init_arg.raw(), None)
    }));
    arr.raw().cast_signed()
}

/// Dispatches `Array`, `Float.Array`, and `Atomic.make_contended` primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
pub(super) fn dispatch_array_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "%floatarray_length" => {
            // SAFETY: Reading `wosize` of `Double_array_tag` block.
            let hdr = or_raise_invalid_arg(unsafe { param_rv(params, 0).read_header() });
            Some(
                RuntimeValue::from_i64_wrapping(i64::try_from(hdr.wosize_words).unwrap_or(0))
                    .raw()
                    .cast_signed(),
            )
        }
        "%floatarray_unsafe_get" | "caml_floatarray_get" => {
            let blk = param_rv(params, 0);
            let idx = usize::try_from(param_int(params, 1)).unwrap_or_else(|_| {
                raise_named_with_rust_str("Invalid_argument", "index out of bounds")
            });
            // SAFETY: `read_double_field` bounds-checks `idx` against `wosize`.
            let f = or_raise_invalid_arg(unsafe { blk.read_double_field(idx) });
            let (boxed, _) = or_raise_invalid_arg(alloc_young_rooted(
                1,
                BlockTag::Double.to_byte(),
                [RuntimeValue::UNIT],
            ));
            // SAFETY: `boxed` has 1 `Double_tag` word.
            unsafe { write_block_words_unchecked(boxed, &[f.to_bits()]) };
            Some(boxed.raw().cast_signed())
        }
        "%floatarray_unsafe_set" | "caml_floatarray_set" => {
            let blk = param_rv(params, 0);
            let idx = usize::try_from(param_int(params, 1)).unwrap_or_else(|_| {
                raise_named_with_rust_str("Invalid_argument", "index out of bounds")
            });
            // SAFETY: `read_double` and `write_double_field` bounds-check `idx` against `wosize`.
            let f = or_raise_invalid_arg(unsafe { param_rv(params, 2).read_double() });
            or_raise_invalid_arg(unsafe { blk.write_double_field(idx, f) });
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_make_vect" => Some(make_vect_from_raw(
            params.first().copied().unwrap_or(1),
            params.get(1).copied().unwrap_or(1),
            0,
        )),
        "caml_floatarray_create" | "caml_make_float_vect" => {
            let Ok(len) = usize::try_from(param_int(params, 0)) else {
                raise_named_with_rust_str("Invalid_argument", "Float.Array.create");
            };
            if len == 0 {
                return Some(
                    RuntimeValue::atom(BlockTag::Structured(0))
                        .raw()
                        .cast_signed(),
                );
            }
            let arr = or_raise_invalid_arg(alloc_block_internal(
                len,
                BlockTag::DoubleArray.to_byte(),
                AllocTarget::YoungPreferred,
            ));
            Some(arr.raw().cast_signed())
        }
        "caml_atomic_make_contended" => {
            let init = param_rv(params, 0);
            let wo = or_raise_invalid_arg(Wosize::new(16));
            let cell = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_shr(
                    wo,
                    BlockTag::Structured(0),
                    RuntimeValue::UNIT.raw(),
                    None,
                )
            }));
            let f0_ptr = or_raise_invalid_arg(cell.as_block_ptr());
            // SAFETY: `f0_ptr` addresses slot 0 of the 16-word contended atomic block; `caml_modify`
            // performs Yuasa SATB shading and `DomainRefTable` recording in $O(1)$ without minor GC.
            unsafe {
                f0_ptr.write(init.raw());
                crate::ffi::runtime_ops::olang_rt_atomic_write_barrier(
                    f0_ptr.cast(),
                    crate::ffi::to_c_val(RuntimeValue::UNIT),
                    crate::ffi::to_c_val(init),
                );
            }
            Some(cell.raw().cast_signed())
        }
        _ => None,
    }
}

/// Dispatches `Obj` (`%obj_*`, `caml_obj_*`) primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
/// * `caller_sp` - Approximate caller stack pointer for GC scanning.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
pub(super) fn dispatch_obj_prim(prim: &str, params: &[i64], caller_sp: usize) -> Option<i64> {
    match prim {
        "%obj_is_int" => Some(
            RuntimeValue::from_bool(param_rv(params, 0).is_immediate())
                .raw()
                .cast_signed(),
        ),
        "caml_obj_tag" => {
            let rv = param_rv(params, 0);
            let tag_i64 = if rv.is_immediate() {
                1000_i64
            } else {
                // SAFETY: Reading tag byte of live block `rv`.
                i64::from(
                    or_raise_invalid_arg(unsafe { rv.read_header() })
                        .tag
                        .to_byte(),
                )
            };
            Some(RuntimeValue::from_i64_wrapping(tag_i64).raw().cast_signed())
        }
        "caml_obj_block" => {
            let tag_u8 = u8::try_from(param_int(params, 0).clamp(0, 255)).unwrap_or(0);
            let sz = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            Some(
                or_raise_invalid_arg(alloc_block_internal(sz, tag_u8, AllocTarget::MajorOnly))
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_obj_dup" | "caml_obj_with_tag" => Some(obj_dup_or_retag(prim, params, caller_sp)),
        "caml_obj_raw_field" => {
            let ptr = or_raise_invalid_arg(param_rv(params, 0).as_block_ptr());
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            // SAFETY: Reading raw 64-bit word at `idx` and boxing as `nativeint`.
            let word = unsafe { ptr.add(idx).read() }.cast_signed();
            let boxed = or_raise_invalid_arg(with_global_inner(|inner| {
                alloc_boxed_nativeint(&mut inner.major_heap, word)
            }));
            Some(boxed.raw().cast_signed())
        }
        "caml_obj_set_raw_field" => {
            let ptr = or_raise_invalid_arg(param_rv(params, 0).as_block_ptr());
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let cptr = or_raise_invalid_arg(param_rv(params, 2).as_block_ptr());
            // SAFETY: Reading `nativeint` payload at word 1 and writing raw slot `idx`.
            unsafe { ptr.add(idx).write(cptr.add(1).read()) };
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_obj_reachable_words" => {
            Some(compute_obj_reachable_words(param_rv(params, 0), caller_sp))
        }
        "caml_obj_truncate" => Some(obj_truncate_impl(params)),
        "caml_obj_add_offset" => Some(obj_add_offset_impl(params)),
        _ => None,
    }
}

/// Traverses the reachable heap subgraph from `raw_root` (`Obj.reachable_words`), handling sharing,
/// cycles, zero-sized atoms (`0` words), `Closure_tag`, and `Infix_tag` interior pointers.
///
/// # Arguments
/// * `raw_root` - Starting [`RuntimeValue`].
/// * `caller_sp` - Approximate caller stack pointer for nursery promotion.
///
/// # Returns
/// Tagged OCaml integer word count (`sum(wosize + 1)` across distinct reachable heap blocks).
fn compute_obj_reachable_words(raw_root: RuntimeValue, caller_sp: usize) -> i64 {
    let _ = caller_sp;
    if raw_root.is_immediate() {
        return RuntimeValue::from_i64_wrapping(0).raw().cast_signed();
    }
    let ds_ptr = ensure_thread_domain_ptr();
    let total = with_global_inner(|inner| -> u64 {
        let mut visited = BTreeSet::new();
        let mut worklist = vec![raw_root];
        let mut words_sum = 0_u64;
        while let Some(cur) = worklist.pop() {
            // SAFETY: `cur` is a live young/major or heap-reachable non-immediate `RuntimeValue`.
            let Some(hdr) = (unsafe { cur.read_header() })
                .ok()
                .filter(|h| h.wosize_words > 0)
            else {
                continue;
            };
            let resolved_opt = if hdr.tag == BlockTag::Infix {
                // SAFETY: `cur` carries `Infix_tag` inside an enclosing `Closure_tag` block.
                unsafe { cur.resolve_enclosing_closure() }
                    .ok()
                    .and_then(|enc| unsafe { enc.read_header() }.ok().map(|ehdr| (enc, ehdr)))
            } else {
                Some((cur, hdr))
            };
            let Some((blk, blk_hdr)) = resolved_opt else {
                continue;
            };
            // SAFETY: `ds_ptr` points to the calling thread's pinned `CamlDomainState`.
            let is_managed = inner.major_heap.contains_block(blk)
                || unsafe { crate::ffi::is_any_domain_young_block(&*ds_ptr, blk) };
            if !is_managed || !visited.insert(blk.raw()) {
                continue;
            }
            words_sum = words_sum.saturating_add(blk_hdr.wosize_words.saturating_add(1));
            if !blk_hdr.is_scannable() {
                continue;
            }
            let _ = blk.as_block_ptr().ok().map(|base| {
                let len = usize::try_from(blk_hdr.wosize_words).unwrap_or(0);
                // SAFETY: `base` points to `len` payload words of live block `blk`.
                let infix_limit = unsafe { blk_hdr.closure_infix_scan_limit(base) };
                let mut idx = usize::from(blk_hdr.tag == BlockTag::Closure);
                while idx < len {
                    // SAFETY: `idx < blk_hdr.wosize_words` on live `MajorHeap` block `blk`.
                    let child_raw = unsafe { base.add(idx).read() };
                    if DecodedHeader::is_embedded_infix_header_at(child_raw, idx, len, infix_limit)
                    {
                        idx = idx.saturating_add(2);
                        continue;
                    }
                    let child_rv = RuntimeValue::from_raw(child_raw);
                    if child_rv.is_block() {
                        worklist.push(child_rv);
                    }
                    idx = idx.saturating_add(1);
                }
            });
        }
        words_sum
    });
    let count_i64 = i64::try_from(total).unwrap_or(i64::MAX >> 1);
    RuntimeValue::from_i64_wrapping(count_i64)
        .raw()
        .cast_signed()
}

/// Shrinks a heap block's `wosize` in-place (`Obj.truncate : t -> int -> unit`).
///
/// # Arguments
/// * `params` - `[block_val, new_wosize_int]`.
///
/// # Returns
/// `Val_unit` bits.
fn obj_truncate_impl(params: &[i64]) -> i64 {
    let blk = param_rv(params, 0);
    let new_sz = param_int(params, 1);
    if blk.is_immediate() || new_sz <= 0 {
        raise_named_with_rust_str("Invalid_argument", "Obj.truncate");
    }
    // SAFETY: `blk` was verified non-immediate.
    let hdr = or_raise_invalid_arg(unsafe { blk.read_header() });
    let new_u64 = u64::try_from(new_sz).unwrap_or(0);
    if new_u64 > hdr.wosize_words
        || hdr.tag == BlockTag::Infix
        || hdr.tag == BlockTag::Forward
        || hdr.tag.to_byte() >= 251
    {
        raise_named_with_rust_str("Invalid_argument", "Obj.truncate");
    }
    if new_u64 < hdr.wosize_words {
        let new_wo = or_raise_invalid_arg(Wosize::new(new_u64));
        let new_hdr = GcHeaderWord::encode(new_wo, hdr.color, hdr.tag);
        // SAFETY: Rewriting `blk`'s header with `0 < new_wosize < old_wosize` preserves block alignment and color.
        or_raise_invalid_arg(unsafe { blk.write_raw_header(new_hdr.raw()) });
    }
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Advances a block pointer by a word-aligned byte offset (`Obj.add_offset : t -> int32 -> t`).
///
/// # Arguments
/// * `params` - `[block_val, byte_offset_int32_or_int]`.
///
/// # Returns
/// Interior [`RuntimeValue`] pointer (`Infix_tag` or `ofs == 0`).
fn obj_add_offset_impl(params: &[i64]) -> i64 {
    let blk = param_rv(params, 0);
    let ofs_arg = param_rv(params, 1);
    let byte_ofs = if ofs_arg.is_immediate() {
        or_raise_invalid_arg(ofs_arg.to_int63()).raw()
    } else {
        let cptr = or_raise_invalid_arg(ofs_arg.as_block_ptr());
        // SAFETY: `ofs_arg` is a 2-word boxed `Int32` (`"_i"`) custom block per `stdlib/obj.ml`.
        i64::from(unsafe { crate::marshal::read_boxed_int32_payload(cptr) })
    };
    if byte_ofs == 0 {
        return blk.raw().cast_signed();
    }
    if blk.is_immediate() || byte_ofs < 0 || (byte_ofs & 7) != 0 {
        raise_named_with_rust_str("Invalid_argument", "Obj.add_offset");
    }
    // SAFETY: `blk` was verified non-immediate.
    let hdr = or_raise_invalid_arg(unsafe { blk.read_header() });
    let word_ofs = u64::try_from(byte_ofs / 8).unwrap_or(u64::MAX);
    if word_ofs >= hdr.wosize_words {
        raise_named_with_rust_str("Invalid_argument", "Obj.add_offset");
    }
    let base = or_raise_invalid_arg(blk.as_block_ptr());
    let ofs_usize = usize::try_from(word_ofs).unwrap_or(0);
    // SAFETY: `word_ofs < hdr.wosize_words` within live heap block `blk`.
    let interior =
        or_raise_invalid_arg(RuntimeValue::from_block_ptr(unsafe { base.add(ofs_usize) }));
    interior.raw().cast_signed()
}

/// Implements `caml_obj_dup` and `caml_obj_with_tag`.
///
/// # Arguments
/// * `prim` - `"caml_obj_dup"` or `"caml_obj_with_tag"`.
/// * `params` - Raw parameter slice.
/// * `caller_sp` - Approximate caller stack pointer for GC scanning.
///
/// # Returns
/// Duplicated block word.
fn obj_dup_or_retag(prim: &str, params: &[i64], caller_sp: usize) -> i64 {
    let (new_tag_opt, raw_src) = if prim == "caml_obj_with_tag" {
        let t = BlockTag::from_byte(u8::try_from(param_int(params, 0).clamp(0, 255)).unwrap_or(0));
        (Some(t), param_rv(params, 1))
    } else {
        (None, param_rv(params, 0))
    };
    if raw_src.is_immediate() {
        return raw_src.raw().cast_signed();
    }
    let [actual_src] = ensure_promoted_to_major([raw_src], caller_sp);
    // SAFETY: Reading payload words of `actual_src`.
    let src_hdr = or_raise_invalid_arg(unsafe { actual_src.read_header() });
    let new_tag = new_tag_opt.unwrap_or(src_hdr.tag);
    let n = usize::try_from(src_hdr.wosize_words).unwrap_or(0);
    if n == 0 {
        return RuntimeValue::atom(new_tag).raw().cast_signed();
    }
    let wo = or_raise_invalid_arg(Wosize::new(src_hdr.wosize_words));
    let dst = or_raise_invalid_arg(with_global_inner(|inner| {
        inner
            .major_heap
            .alloc_shr(wo, new_tag, RuntimeValue::UNIT.raw(), None)
    }));
    let s_ptr = or_raise_invalid_arg(actual_src.as_block_ptr());
    let d_ptr = or_raise_invalid_arg(dst.as_block_ptr());
    // SAFETY: Copying `n` words from `actual_src` to `dst`.
    unsafe { core::ptr::copy_nonoverlapping(s_ptr, d_ptr, n) };
    dst.raw().cast_signed()
}

/// Converts an inline `Weak.t` owner [`RuntimeValue`] into its [`WeakArrayId`].
///
/// # Arguments
/// * `owner` - Inline `Abstract_tag` `Weak.t` block [`RuntimeValue`].
///
/// # Returns
/// [`WeakArrayId`] wrapping `owner.raw()`.
#[inline]
const fn extract_weak_id(owner: RuntimeValue) -> WeakArrayId {
    WeakArrayId(owner.raw())
}

/// Converts an inline `Ephemeron` owner [`RuntimeValue`] into its [`EphemeronId`].
///
/// # Arguments
/// * `owner` - Inline `Abstract_tag` `Ephemeron` block [`RuntimeValue`].
///
/// # Returns
/// [`EphemeronId`] wrapping `owner.raw()`.
#[inline]
const fn extract_ephem_id(owner: RuntimeValue) -> EphemeronId {
    EphemeronId(owner.raw())
}

/// Records `slot_ptr` in the calling domain's [`crate::gc_minor::DomainRefTable`] if `val_opt` is a young block.
///
/// # Arguments
/// * `slot_ptr` - Inline `Weak` or `Ephemeron` `*mut u64` slot inside `MajorHeap`.
/// * `val_opt` - Newly stored optional [`RuntimeValue`].
fn note_inline_weak_or_ephem_slot_barrier(slot_ptr: *mut u64, val_opt: Option<RuntimeValue>) {
    if let Some(v) = val_opt
        && v.is_block()
    {
        with_thread_domain(|tctx| {
            if crate::ffi::is_any_domain_young_block(&tctx.state, v) {
                tctx.remembered.insert(slot_ptr);
            }
        });
    }
}

/// Sets inline weak slot `(wid, idx)` to `target` with Yuasa SATB deletion shading and `DomainRefTable` recording.
///
/// # Arguments
/// * `wid` - Target [`WeakArrayId`].
/// * `idx` - Zero-based weak slot index.
/// * `target` - Replacement optional [`RuntimeValue`].
fn weak_set_with_barriers(wid: WeakArrayId, idx: usize, target: Option<RuntimeValue>) {
    let slot_ptr = with_global_inner(|inner| {
        let ptr = or_raise_invalid_arg(inner.major_heap.weak_raw_slot_ptr(wid, idx));
        if inner.major_heap.phase() == MajorGcPhase::Marking {
            // SAFETY: `ptr` is a validated inline weak slot in `MajorHeap`.
            let old_raw = unsafe { ptr.read() };
            if old_raw != crate::value::ephe_none_sentinel_raw() {
                // SAFETY: `old_raw` is a valid stored weak value shaded on Yuasa deletion.
                or_raise_invalid_arg(unsafe {
                    inner
                        .major_heap
                        .shade_value(RuntimeValue::from_raw(old_raw))
                });
            }
        }
        or_raise_invalid_arg(inner.major_heap.weak_set(wid, idx, target));
        ptr
    });
    note_inline_weak_or_ephem_slot_barrier(slot_ptr, target);
}

/// Sets inline ephemeron key `(eid, idx)` to `kv` with Yuasa SATB deletion shading and `DomainRefTable` recording.
///
/// # Arguments
/// * `eid` - Target [`EphemeronId`].
/// * `idx` - Zero-based key slot index.
/// * `kv` - Replacement optional key [`RuntimeValue`].
fn ephemeron_set_key_with_barriers(eid: EphemeronId, idx: usize, kv: Option<RuntimeValue>) {
    let slot_ptr = with_global_inner(|inner| {
        let ptr = or_raise_invalid_arg(inner.major_heap.ephemeron_key_slot_ptr(eid, idx));
        if inner.major_heap.phase() == MajorGcPhase::Marking {
            // SAFETY: `ptr` is a validated inline ephemeron key slot in `MajorHeap`.
            let old_raw = unsafe { ptr.read() };
            if old_raw != crate::value::ephe_none_sentinel_raw() {
                // SAFETY: `old_raw` is a valid stored key shaded on Yuasa deletion.
                or_raise_invalid_arg(unsafe {
                    inner
                        .major_heap
                        .shade_value(RuntimeValue::from_raw(old_raw))
                });
            }
        }
        or_raise_invalid_arg(inner.major_heap.ephemeron_set_key(eid, idx, kv));
        ptr
    });
    note_inline_weak_or_ephem_slot_barrier(slot_ptr, kv);
}

/// Sets inline ephemeron data `eid` to `dv` with Yuasa SATB deletion shading and `DomainRefTable` recording.
///
/// # Arguments
/// * `eid` - Target [`EphemeronId`].
/// * `dv` - Replacement optional data [`RuntimeValue`].
fn ephemeron_set_data_with_barriers(eid: EphemeronId, dv: Option<RuntimeValue>) {
    let slot_ptr = with_global_inner(|inner| {
        let ptr = or_raise_invalid_arg(inner.major_heap.ephemeron_data_slot_ptr(eid));
        if inner.major_heap.phase() == MajorGcPhase::Marking {
            // SAFETY: `ptr` is a validated inline ephemeron data slot in `MajorHeap`.
            let old_raw = unsafe { ptr.read() };
            if old_raw != crate::value::ephe_none_sentinel_raw() {
                // SAFETY: `old_raw` is a valid stored data value shaded on Yuasa deletion.
                or_raise_invalid_arg(unsafe {
                    inner
                        .major_heap
                        .shade_value(RuntimeValue::from_raw(old_raw))
                });
            }
        }
        or_raise_invalid_arg(inner.major_heap.ephemeron_set_data(eid, dv));
        ptr
    });
    note_inline_weak_or_ephem_slot_barrier(slot_ptr, dv);
}

/// Dispatches `Weak` (`caml_weak_*`) primitives without forcing synchronous minor GC.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
pub(super) fn dispatch_weak_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_weak_create" => {
            let Ok(len) = usize::try_from(param_int(params, 0)) else {
                raise_named_with_rust_str("Invalid_argument", "Weak.create");
            };
            let (_, owner) =
                or_raise_invalid_arg(with_global_inner(|inner| inner.major_heap.weak_create(len)));
            Some(owner.raw().cast_signed())
        }
        "caml_weak_set" => {
            let wid = extract_weak_id(param_rv(params, 0));
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let target = decode_ocaml_option(param_rv(params, 2));
            weak_set_with_barriers(wid, idx, target);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_weak_get" | "caml_weak_get_copy" => {
            let wid = extract_weak_id(param_rv(params, 0));
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let got = with_global_inner(|inner| {
                // SAFETY: Reading weak slot `idx`.
                or_raise_invalid_arg(unsafe { inner.major_heap.weak_get(wid, idx) })
            });
            let out = if prim == "caml_weak_get_copy" {
                got.map(shallow_clone_value)
            } else {
                got
            };
            Some(encode_ocaml_option(out))
        }
        "caml_weak_check" => {
            let wid = extract_weak_id(param_rv(params, 0));
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let live = with_global_inner(|inner| {
                or_raise_invalid_arg(inner.major_heap.weak_check(wid, idx))
            });
            Some(RuntimeValue::from_bool(live).raw().cast_signed())
        }
        "caml_weak_blit" => {
            let src = extract_weak_id(param_rv(params, 0));
            let sofs = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let dst = extract_weak_id(param_rv(params, 2));
            let dofs = usize::try_from(param_int(params, 3).max(0)).unwrap_or(0);
            let len = usize::try_from(param_int(params, 4).max(0)).unwrap_or(0);
            let copied: Vec<Option<RuntimeValue>> = with_global_inner(|inner| {
                let mut tmp = Vec::with_capacity(len);
                for i in 0..len {
                    // SAFETY: Validated weak handle `src`.
                    tmp.push(or_raise_invalid_arg(unsafe {
                        inner.major_heap.weak_get(src, sofs.saturating_add(i))
                    }));
                }
                tmp
            });
            for (i, val) in copied.into_iter().enumerate() {
                weak_set_with_barriers(dst, dofs.saturating_add(i), val);
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}

/// Dispatches `Ephemeron` (`caml_ephemeron_*`) primitives without forcing synchronous minor GC.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
pub(super) fn dispatch_ephemeron_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_ephemeron_create" => {
            let Ok(nkeys) = usize::try_from(param_int(params, 0)) else {
                raise_named_with_rust_str("Invalid_argument", "Ephemeron.create");
            };
            let (_, owner) = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.ephemeron_create(nkeys)
            }));
            Some(owner.raw().cast_signed())
        }
        "caml_ephemeron_set_key" | "caml_ephemeron_unset_key" => {
            let eid = extract_ephem_id(param_rv(params, 0));
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let kv = (prim == "caml_ephemeron_set_key").then(|| param_rv(params, 2));
            ephemeron_set_key_with_barriers(eid, idx, kv);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_ephemeron_get_key" | "caml_ephemeron_get_key_copy" => {
            let eid = extract_ephem_id(param_rv(params, 0));
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let got = with_global_inner(|inner| {
                // SAFETY: Reading ephemeron key `idx`.
                or_raise_invalid_arg(unsafe { inner.major_heap.ephemeron_get_key(eid, idx) })
            });
            let out = if prim == "caml_ephemeron_get_key_copy" {
                got.map(shallow_clone_value)
            } else {
                got
            };
            Some(encode_ocaml_option(out))
        }
        "caml_ephemeron_check_key" => {
            let eid = extract_ephem_id(param_rv(params, 0));
            let idx = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
            let ok = with_global_inner(|inner| {
                or_raise_invalid_arg(inner.major_heap.ephemeron_check_key(eid, idx))
            });
            Some(RuntimeValue::from_bool(ok).raw().cast_signed())
        }
        "caml_ephemeron_blit_key" => Some(ephemeron_blit_key_impl(params)),
        "caml_ephemeron_set_data" | "caml_ephemeron_unset_data" => {
            let eid = extract_ephem_id(param_rv(params, 0));
            let dv = (prim == "caml_ephemeron_set_data").then(|| param_rv(params, 1));
            ephemeron_set_data_with_barriers(eid, dv);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_ephemeron_get_data" | "caml_ephemeron_get_data_copy" => {
            let eid = extract_ephem_id(param_rv(params, 0));
            let got = with_global_inner(|inner| {
                // SAFETY: Reading ephemeron data.
                or_raise_invalid_arg(unsafe { inner.major_heap.ephemeron_get_data(eid) })
            });
            let out = if prim == "caml_ephemeron_get_data_copy" {
                got.map(shallow_clone_value)
            } else {
                got
            };
            Some(encode_ocaml_option(out))
        }
        "caml_ephemeron_check_data" => {
            let eid = extract_ephem_id(param_rv(params, 0));
            let ok = with_global_inner(|inner| {
                or_raise_invalid_arg(inner.major_heap.ephemeron_check_data(eid))
            });
            Some(RuntimeValue::from_bool(ok).raw().cast_signed())
        }
        "caml_ephemeron_blit_data" => {
            let s = extract_ephem_id(param_rv(params, 0));
            let d = extract_ephem_id(param_rv(params, 1));
            let dv = with_global_inner(|inner| {
                // SAFETY: Copying ephemeron data slot.
                or_raise_invalid_arg(unsafe { inner.major_heap.ephemeron_get_data(s) })
            });
            ephemeron_set_data_with_barriers(d, dv);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}

/// Implements `caml_ephemeron_blit_key` with Yuasa SATB and `DomainRefTable` write barriers.
///
/// # Arguments
/// * `params` - `[src, src_ofs, dst, dst_ofs, len]` raw parameter slice.
///
/// # Returns
/// `Val_unit` word.
fn ephemeron_blit_key_impl(params: &[i64]) -> i64 {
    let s = extract_ephem_id(param_rv(params, 0));
    let sofs = usize::try_from(param_int(params, 1).max(0)).unwrap_or(0);
    let d = extract_ephem_id(param_rv(params, 2));
    let dofs = usize::try_from(param_int(params, 3).max(0)).unwrap_or(0);
    let len = usize::try_from(param_int(params, 4).max(0)).unwrap_or(0);
    let copied: Vec<Option<RuntimeValue>> = with_global_inner(|inner| {
        let mut tmp = Vec::with_capacity(len);
        for i in 0..len {
            // SAFETY: Reading source ephemeron key.
            tmp.push(or_raise_invalid_arg(unsafe {
                inner
                    .major_heap
                    .ephemeron_get_key(s, sofs.saturating_add(i))
            }));
        }
        tmp
    });
    for (i, k) in copied.into_iter().enumerate() {
        ephemeron_set_key_with_barriers(d, dofs.saturating_add(i), k);
    }
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Dispatches optional `Sys` environment query primitives (`caml_sys_unsafe_getenv_opt`).
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
pub(super) fn dispatch_sys_env_prim(prim: &str, params: &[i64]) -> Option<i64> {
    if prim != "caml_sys_unsafe_getenv_opt" {
        return None;
    }
    // SAFETY: Reading env var name from `String_tag`.
    let key_b = or_raise_invalid_arg(unsafe { param_rv(params, 0).string_bytes() }).to_vec();
    let key = String::from_utf8_lossy(&key_b);
    let opt = std::env::var(key.as_ref()).ok().map(|v| {
        or_raise_invalid_arg(with_global_inner(|inner| {
            inner.major_heap.alloc_string(v.as_bytes())
        }))
    });
    Some(encode_ocaml_option(opt))
}

/// Dispatches `Callback`, filesystem-query `Sys`, and `Printexc` primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
pub(super) fn dispatch_sys_misc_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_register_named_value" => {
            let name_rv = param_rv(params, 0);
            let val_rv = param_rv(params, 1);
            // SAFETY: `name_rv` is a live `String_tag` block.
            let bytes = or_raise_invalid_arg(unsafe { name_rv.string_bytes() }).to_vec();
            let name = String::from_utf8_lossy(&bytes).into_owned();
            let [vp] = ensure_promoted_to_major([val_rv], (&raw const val_rv).addr());
            register_named_value_rust(&name, vp);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_sys_random_seed" => {
            let nanos = active_wasm_host_io_port()
                .map_or_else(fallback_random_seed_nanos, |host_io| {
                    i64::try_from(host_io.random_u64() & 0x3FFF_FFFF_FFFF_FFFF).unwrap_or(1)
                });
            let arr = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_shr(
                    Wosize::new(1)?,
                    BlockTag::Structured(0),
                    RuntimeValue::from_i64_wrapping(nanos).raw(),
                    None,
                )
            }));
            Some(arr.raw().cast_signed())
        }
        "caml_sys_is_directory" | "caml_sys_is_regular_file" => {
            // SAFETY: Reading path string.
            let pb = or_raise_invalid_arg(unsafe { param_rv(params, 0).string_bytes() }).to_vec();
            let path = std::path::Path::new(std::str::from_utf8(&pb).unwrap_or(""));
            let res = if prim == "caml_sys_is_directory" {
                path.is_dir()
            } else {
                path.is_file()
            };
            Some(RuntimeValue::from_bool(res).raw().cast_signed())
        }
        "caml_sys_time" => {
            let secs = query_process_cpu_time_seconds();
            let b = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_double(secs)
            }));
            Some(b.raw().cast_signed())
        }
        "caml_unix_gettimeofday" => {
            let secs = query_wall_clock_seconds();
            let b = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_double(secs)
            }));
            Some(b.raw().cast_signed())
        }
        "caml_runtime_variant" => {
            let s = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_string(b"")
            }));
            Some(s.raw().cast_signed())
        }
        "caml_runtime_parameters" => {
            let (bt, min_w, maj_i, sp_o, verb) = with_thread_domain(|tctx| {
                let verb = with_global_inner(|inn| inn.gc_control.map_or(0, |c| c.verbose));
                (
                    u8::from(tctx.backtrace_enabled),
                    tctx.runparam.minor_heap.words(),
                    tctx.runparam.major_slice.value(),
                    tctx.runparam.space_overhead.percent(),
                    verb,
                )
            });
            let formatted = format!("b={bt},s={min_w},i={maj_i},o={sp_o},v={verb}");
            let s = or_raise_invalid_arg(with_global_inner(|inner| {
                inner.major_heap.alloc_string(formatted.as_bytes())
            }));
            Some(s.raw().cast_signed())
        }
        "caml_install_signal_handler" => {
            let sp_anchor: u64 = 0;
            Some(crate::ffi::signals::handle_caml_install_signal_handler(
                params,
                (&raw const sp_anchor).addr(),
            ))
        }
        _ => dispatch_warnings_and_backtrace_prim(prim, params),
    }
}

/// Dispatches runtime-warning toggles and `Printexc` backtrace primitives.
///
/// # Arguments
/// * `prim` - C primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
fn dispatch_warnings_and_backtrace_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_sys_enable_runtime_warnings" | "caml_ml_enable_runtime_warnings" => {
            let enable = param_rv(params, 0) != RuntimeValue::FALSE;
            RUNTIME_WARNINGS_ENABLED.store(enable, Ordering::Release);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_sys_runtime_warnings_enabled" | "caml_ml_runtime_warnings_enabled" => {
            let enabled = RUNTIME_WARNINGS_ENABLED.load(Ordering::Acquire);
            Some(RuntimeValue::from_bool(enabled).raw().cast_signed())
        }
        "caml_record_backtrace" => {
            Some(crate::ffi::backtrace::handle_caml_record_backtrace(params))
        }
        "caml_backtrace_status" => Some(crate::ffi::backtrace::handle_caml_backtrace_status()),
        "caml_get_exception_raw_backtrace" => {
            Some(crate::ffi::backtrace::handle_caml_get_exception_raw_backtrace())
        }
        "caml_get_current_callstack" => Some(
            crate::ffi::backtrace::handle_caml_get_current_callstack(params),
        ),
        "caml_resolve_raw_backtrace_slot" => {
            Some(crate::ffi::backtrace::handle_caml_resolve_raw_backtrace_slot(params))
        }
        _ => None,
    }
}

/// Computes a fallback 62-bit positive random-seed word from `SystemTime::now()` on OS-backed hosts.
///
/// # Returns
/// Non-negative 62-bit seed word.
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
fn fallback_random_seed_nanos() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0x5A5A_5A5A_i64, |d| {
            i64::try_from(d.as_nanos() & 0x3FFF_FFFF_FFFF_FFFF).unwrap_or(1)
        })
}

/// Returns a deterministic fallback 62-bit positive random-seed word on freestanding `wasm32-unknown-unknown`.
///
/// # Returns
/// Constant seed word `0x5A5A_5A5A`.
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
const fn fallback_random_seed_nanos() -> i64 {
    0x5A5A_5A5A_i64
}

/// Queries wall-clock seconds since `UNIX_EPOCH` via `active_wasm_host_io_port()` or `SystemTime::now()`.
///
/// # Returns
/// Seconds since `UNIX_EPOCH` as `f64` (`0.0` on freestanding `wasm32-unknown-unknown` without a host I/O port).
#[must_use]
pub(in crate::ffi) fn query_wall_clock_seconds() -> f64 {
    if let Some(host_io) = active_wasm_host_io_port() {
        return host_io.clock_seconds_f64();
    }
    #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
    {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64()
    }
    #[cfg(all(target_family = "wasm", target_os = "unknown"))]
    {
        0.0
    }
}

/// Queries cumulative user + system CPU time consumed by the current process in seconds (`Sys.time`).
///
/// # Returns
/// Process CPU time in seconds (`getrusage(RUSAGE_SELF)` on Unix).
#[must_use]
fn query_process_cpu_time_seconds() -> f64 {
    if let Some(host_io) = active_wasm_host_io_port() {
        return host_io.clock_seconds_f64();
    }
    #[cfg(unix)]
    {
        // SAFETY: `libc::rusage` is a plain-old-data C struct safe to zero-initialize and pass to `getrusage`.
        let mut usage: libc::rusage = unsafe { core::mem::zeroed() };
        // SAFETY: `getrusage(RUSAGE_SELF, &mut usage)` is thread-safe and writes into `usage`.
        let _ = unsafe { libc::getrusage(libc::RUSAGE_SELF, &raw mut usage) };
        let user_whole =
            crate::ffi::memprof::u64_to_f64(usage.ru_utime.tv_sec.max(0).cast_unsigned());
        let user_micros =
            f64::from(u32::try_from(usage.ru_utime.tv_usec.max(0)).unwrap_or(0)) * 1.0e-6;
        let sys_whole =
            crate::ffi::memprof::u64_to_f64(usage.ru_stime.tv_sec.max(0).cast_unsigned());
        let sys_micros =
            f64::from(u32::try_from(usage.ru_stime.tv_usec.max(0)).unwrap_or(0)) * 1.0e-6;
        (user_whole + user_micros) + (sys_whole + sys_micros)
    }
    #[cfg(not(unix))]
    {
        0.0
    }
}
