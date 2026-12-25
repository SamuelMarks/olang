// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration tests achieving 100% function, line, and branch coverage for
//! `olang_rt::ffi::concurrency_and_gc` and `olang_rt::ffi::fiber_engine`.

use std::ffi::{c_char, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::time::Duration;

use olang_error::{OlangError, OlangResult};
use olang_rt::{
    arch::ArchCatchOutcome,
    domain::{AbiPtr64, CamlDomainState, CamlRootsBlock},
    ffi::{
        caml_alloc_initialized_string, caml_alloc_shr, caml_alloc_small, caml_c_thread_register,
        caml_c_thread_unregister, caml_copy_double, caml_domain_state_ptr, caml_local_roots_ptr,
        catch_caml_exception, from_c_val,
        program_entry::{olang_rt_register_unit_frametable, olang_rt_stdlib_prim},
        runtime_ops::{
            olang_rt_alloc_stack, olang_rt_discontinue, olang_rt_force_lazy, olang_rt_make_lazy,
            olang_rt_perform, olang_rt_raise, olang_rt_resume, olang_rt_runstack,
        },
        write_block_words_unchecked,
    },
    value::{LAZY_TAG_BYTE, RuntimeValue},
};
use olang_types::ocaml_abi::BlockTag;

/// Counter incremented by the first-pass `Gc.finalise` test callback.
static FIN_FIRST_PASS_HITS: AtomicI64 = AtomicI64::new(0);

/// Counter incremented by the last-pass `Gc.finalise_last` test callback.
static FIN_LAST_PASS_HITS: AtomicI64 = AtomicI64::new(0);

/// Continuation bits passed into [`cl_reperform_outer_body`] for `%reperform` chaining.
static REPERFORM_INNER_K: AtomicI64 = AtomicI64::new(1);

/// Encodes a signed 63-bit integer into raw signed OCaml `RuntimeValue` bits.
///
/// # Arguments
/// * `n` - Signed integer to tag.
///
/// # Returns
/// Tagged immediate word.
const fn ti(n: i64) -> i64 {
    RuntimeValue::from_i64_wrapping(n).raw().cast_signed()
}

/// Non-panicking boolean check returning [`OlangResult`].
///
/// # Arguments
/// * `cond` - Condition expected to hold.
/// * `msg` - Failure diagnostic text.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] when `!cond`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "concurrency_gc_fiber_test",
            reason: msg.to_owned(),
        })
    }
}

/// Asserts that `f` unwinds with an OCaml exception inside [`catch_caml_exception`].
///
/// # Arguments
/// * `msg` - Diagnostic message if `f` returns normally.
/// * `f` - Closure expected to raise an OCaml exception.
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

/// Allocates a `MajorHeap` `String_tag` block from UTF-8 `s` and returns its raw `i64` bits.
///
/// # Arguments
/// * `s` - UTF-8 string slice.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
fn mk_str(s: &str) -> i64 {
    let len_u64 = u64::try_from(s.len()).unwrap_or(0);
    // SAFETY: `s.as_ptr()` points to `s.len()` valid UTF-8 bytes.
    from_c_val(unsafe { caml_alloc_initialized_string(len_u64, s.as_ptr().cast::<c_char>()) })
        .raw()
        .cast_signed()
}

/// Invokes [`olang_rt_stdlib_prim`] with `prim` and `params`.
///
/// # Arguments
/// * `prim` - Target runtime primitive symbol name.
/// * `params` - Parameter word slice.
///
/// # Returns
/// Raw `i64` OCaml result word.
fn call_prim(prim: &str, params: &[i64]) -> i64 {
    olang_rt::ffi::program_entry::olang_rt_enable_all_subsystems();
    let name_bits = mk_str(prim);
    let len = i64::try_from(params.len()).unwrap_or(0);
    let ptr = if params.is_empty() {
        ptr::null()
    } else {
        params.as_ptr()
    };
    // SAFETY: `name_bits` is a live `String_tag` block and `ptr` exposes `len` words.
    unsafe { olang_rt_stdlib_prim(name_bits, len, ptr) }
}

/// Builds a 1-arg `Closure_tag` (`247`) block in `MajorHeap`.
///
/// # Arguments
/// * `code` - C ABI unary closure entrypoint.
///
/// # Returns
/// Raw `i64` closure `RuntimeValue` bits.
fn mk_closure1(code: extern "C" fn(*mut CamlDomainState, i64) -> i64) -> i64 {
    // SAFETY: Allocating a 2-word `Closure_tag` block in `MajorHeap`.
    let blk = from_c_val(unsafe { caml_alloc_shr(2, 247) });
    // SAFETY: Thin `extern "C" fn` pointers and `usize` share identical 8-byte layout on 64-bit targets.
    let addr = unsafe { ptr::from_ref(&code).cast::<usize>().read() };
    let code_u64 = u64::try_from(addr).unwrap_or(0);
    // SAFETY: Writing `[code_ptr, Val_long(arity = 1)]`.
    unsafe { write_block_words_unchecked(blk, &[code_u64, 3]) };
    blk.raw().cast_signed()
}

/// Builds a 1-arg `Closure_tag` (`247`) block in the **young** bump nursery.
///
/// # Arguments
/// * `code` - C ABI unary closure entrypoint.
///
/// # Returns
/// Raw `i64` young closure `RuntimeValue` bits.
fn mk_young_closure1(code: extern "C" fn(*mut CamlDomainState, i64) -> i64) -> i64 {
    // SAFETY: Allocating a 2-word `Closure_tag` block in the young nursery.
    let blk = from_c_val(unsafe { caml_alloc_small(2, 247) });
    // SAFETY: Thin `extern "C" fn` pointers and `usize` share identical 8-byte layout on 64-bit targets.
    let addr = unsafe { ptr::from_ref(&code).cast::<usize>().read() };
    let code_u64 = u64::try_from(addr).unwrap_or(0);
    // SAFETY: Writing `[code_ptr, Val_long(arity = 1)]`.
    unsafe { write_block_words_unchecked(blk, &[code_u64, 3]) };
    blk.raw().cast_signed()
}

/// Builds a 2-arg curried `Closure_tag` (`247`) block in `MajorHeap`.
///
/// # Arguments
/// * `code` - C ABI binary closure entrypoint.
///
/// # Returns
/// Raw `i64` closure `RuntimeValue` bits.
fn mk_closure2(code: extern "C" fn(*mut CamlDomainState, i64, i64) -> i64) -> i64 {
    // SAFETY: Allocating a 2-word `Closure_tag` block in `MajorHeap`.
    let blk = from_c_val(unsafe { caml_alloc_shr(2, 247) });
    // SAFETY: Thin `extern "C" fn` pointers and `usize` share identical 8-byte layout on 64-bit targets.
    let addr = unsafe { ptr::from_ref(&code).cast::<usize>().read() };
    let code_u64 = u64::try_from(addr).unwrap_or(0);
    // SAFETY: Writing `[code_ptr, Val_long(arity = 2)]`.
    unsafe { write_block_words_unchecked(blk, &[code_u64, 5]) };
    blk.raw().cast_signed()
}

/// Identity unary closure `(ds, x) -> x`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `x` - Input word.
///
/// # Returns
/// Unchanged `x`.
const extern "C" fn cl_id(_ds: *mut CamlDomainState, x: i64) -> i64 {
    x
}

/// Constant unary closure returning `Val_int(77)`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_arg` - Ignored argument.
///
/// # Returns
/// Tagged `77`.
const extern "C" fn cl_const_77(_ds: *mut CamlDomainState, _arg: i64) -> i64 {
    ti(77)
}

/// Exception-handler unary closure returning `Val_int(99)`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_exn` - Caught exception packet.
///
/// # Returns
/// Tagged `99`.
const extern "C" fn cl_exn_99(_ds: *mut CamlDomainState, _exn: i64) -> i64 {
    ti(99)
}

/// Binary closure returning its second argument `(ds, _a, b) -> b`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_a` - First argument.
/// * `b` - Second argument.
///
/// # Returns
/// `b`.
const extern "C" fn cl2_second(_ds: *mut CamlDomainState, _a: i64, b: i64) -> i64 {
    b
}

/// Value-handler unary closure adding `10` to its tagged integer argument.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `x` - Tagged integer argument.
///
/// # Returns
/// Tagged `x + 10`.
const extern "C" fn cl_ret_add10(_ds: *mut CamlDomainState, x: i64) -> i64 {
    let v = x >> 1;
    ti(v.saturating_add(10))
}

/// Unary closure raising `Division_by_zero` across the active exception trap.
///
/// # Arguments
/// * `ds` - Domain state pointer.
/// * `_arg` - Ignored argument.
///
/// # Returns
/// Never returns normally.
extern "C" fn cl_raises_div0(ds: *mut CamlDomainState, _arg: i64) -> i64 {
    let _ = call_prim("%divint", &[ti(1), ti(0)]);
    // SAFETY: Fallback unwind if needed.
    unsafe { olang_rt_raise(ds, 1) }
}

/// Child domain entry closure allocating a young block before returning `Val_unit`.
///
/// # Arguments
/// * `_ds` - Child domain state pointer.
/// * `_arg` - `Val_unit`.
///
/// # Returns
/// `Val_unit`.
extern "C" fn cl_domain_young_alloc(_ds: *mut CamlDomainState, _arg: i64) -> i64 {
    // SAFETY: Allocating a 1-word young block promoted on child domain exit.
    let y = from_c_val(unsafe { caml_alloc_small(1, 0) });
    // SAFETY: Initializing field 0 of `y`.
    unsafe { write_block_words_unchecked(y, &[ti(55).cast_unsigned()]) };
    1
}

/// First-pass `Gc.finalise` callback incrementing [`FIN_FIRST_PASS_HITS`].
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_tgt` - Resurrected target value.
///
/// # Returns
/// `Val_unit`.
extern "C" fn cl_fin_first(_ds: *mut CamlDomainState, _tgt: i64) -> i64 {
    let _ = FIN_FIRST_PASS_HITS.fetch_add(1, Ordering::SeqCst);
    1
}

/// Last-pass `Gc.finalise_last` callback incrementing [`FIN_LAST_PASS_HITS`].
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_unit` - `Val_unit`.
///
/// # Returns
/// `Val_unit`.
extern "C" fn cl_fin_last(_ds: *mut CamlDomainState, _unit: i64) -> i64 {
    let _ = FIN_LAST_PASS_HITS.fetch_add(1, Ordering::SeqCst);
    1
}

/// Binary `effc` handler closure packaging `(eff, k)` as a 2-tuple in `MajorHeap`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `eff` - Performed effect word.
/// * `k` - Suspended `Cont_tag` continuation word.
///
/// # Returns
/// 2-tuple `(eff, k)` word.
extern "C" fn cl2_eff_pair(_ds: *mut CamlDomainState, eff: i64, k: i64) -> i64 {
    // SAFETY: Allocating 2-word tuple `(eff, k)`.
    let pair = from_c_val(unsafe { caml_alloc_shr(2, 0) });
    // SAFETY: Writing 2 words.
    unsafe { write_block_words_unchecked(pair, &[eff.cast_unsigned(), k.cast_unsigned()]) };
    pair.raw().cast_signed()
}

/// Fiber body closure performing `eff` via `%perform`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `eff` - Effect word to perform.
///
/// # Returns
/// Resumed value word.
extern "C" fn cl_perform_stdlib(_ds: *mut CamlDomainState, eff: i64) -> i64 {
    call_prim("%perform", &[eff])
}

/// Fiber body closure performing `eff` via `@olang_rt_perform`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `eff` - Effect word to perform.
///
/// # Returns
/// Resumed value word.
extern "C" fn cl_perform_compiler(_ds: *mut CamlDomainState, eff: i64) -> i64 {
    // SAFETY: Performing `eff` on active hardware fiber.
    unsafe { olang_rt_perform(ptr::null_mut(), eff) }
}

/// Outer fiber body running a nested child fiber + minor GC, then `%reperform`ing [`REPERFORM_INNER_K`].
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `eff` - Forwarded effect word.
///
/// # Returns
/// Chained continuation result word.
extern "C" fn cl_reperform_outer_body(_ds: *mut CamlDomainState, eff: i64) -> i64 {
    let nested_k = call_prim("caml_alloc_stack", &[1, 1, 1]);
    let cl_minor = mk_closure1(cl_child_minor_gc);
    let _ = call_prim("%resume", &[nested_k, cl_minor, ti(1)]);
    let inner_k = REPERFORM_INNER_K.load(Ordering::SeqCst);
    call_prim("%reperform", &[eff, inner_k])
}

/// Nested child fiber body invoking `caml_gc_minor` while a parent fiber is attached.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `x` - Input word.
///
/// # Returns
/// Unchanged `x`.
extern "C" fn cl_child_minor_gc(_ds: *mut CamlDomainState, x: i64) -> i64 {
    // SAFETY: Allocating one young block ensures `young_ptr < young_end` when scanning attached parent fiber.
    let _ = unsafe { caml_alloc_small(1, 0) };
    let _ = call_prim("caml_gc_minor", &[]);
    x
}

/// Fiber body pushing a `CamlRootsBlock` (with 1 live young slot and 1 null table) across `%perform`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `eff` - Effect word to perform.
///
/// # Returns
/// Promoted slot field read after resumption.
extern "C" fn cl_perform_with_local_roots(_ds: *mut CamlDomainState, eff: i64) -> i64 {
    // SAFETY: Rooting a young block in a stack `CamlRootsBlock` across fiber suspension and resumption.
    unsafe {
        let y_blk = from_c_val(caml_alloc_small(1, 0));
        write_block_words_unchecked(y_blk, &[ti(321).cast_unsigned()]);
        let mut slot_u64 = y_blk.raw();
        let head_ptr = caml_local_roots_ptr();
        let prev = *head_ptr;
        let mut frame = CamlRootsBlock {
            next: prev,
            ntables: 2,
            nitems: 1,
            tables: [
                AbiPtr64::from_mut_ptr(&raw mut slot_u64),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
            ],
        };
        *head_ptr = AbiPtr64::from_mut_ptr(&raw mut frame);
        let _ = call_prim("%perform", &[eff]);
        *head_ptr = prev;
        let p = ptr::with_exposed_provenance::<u64>(usize::try_from(slot_u64).unwrap_or(0));
        p.read().cast_signed()
    }
}

/// Fiber body holding a `MajorHeap` block on its native stack across `%perform`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `eff` - Effect word to perform.
///
/// # Returns
/// Field 0 of the stack-held block after resumption.
extern "C" fn cl_perform_with_stack_major(_ds: *mut CamlDomainState, eff: i64) -> i64 {
    // SAFETY: Allocating a 1-word `MajorHeap` block kept only on this suspended fiber's native stack.
    let blk = from_c_val(unsafe { caml_alloc_shr(1, 0) });
    // SAFETY: Initializing field 0 to `Val_int(654)`.
    unsafe { write_block_words_unchecked(blk, &[ti(654).cast_unsigned()]) };
    let raw_hold = core::hint::black_box(blk.raw());
    let _ = call_prim("%perform", &[eff]);
    let p = ptr::with_exposed_provenance::<u64>(usize::try_from(raw_hold).unwrap_or(0));
    // SAFETY: `blk` was kept live by conservative suspended-fiber stack scanning during `Gc.full_major`.
    unsafe { p.read() }.cast_signed()
}

/// Attaches the calling thread's domain from a deep stack frame so caller frames lie above `root.stack_top`.
#[inline(never)]
fn attach_domain_at_deep_stack() {
    let pad = [0_u64; 512];
    let _ = core::hint::black_box(&pad);
    // SAFETY: Attaching thread domain context with `init_sp` anchored inside this deep frame.
    let _ = unsafe { caml_domain_state_ptr() };
}

/// Zeroes 2 KiB of native stack below the caller frame so dead heap targets leave no stale spills.
#[inline(never)]
const fn scrub_stack_frames() {
    let zeros = [0_u64; 256];
    let _ = core::hint::black_box(&zeros);
}

/// Runs `caml_gc_minor` inside a deeper frame where `current_sp < root.stack_top` holds a young block.
///
/// # Arguments
/// * `shr_cell` - Shared `MajorHeap` block whose slot 0 receives an unbarriered young pointer.
///
/// # Errors
/// Returns [`OlangError`] if minor promotion fails to preserve field values.
#[inline(never)]
fn run_minor_with_stack_and_atomic_young(shr_cell: RuntimeValue) -> OlangResult<()> {
    let pad = [0_u64; 64];
    let _ = core::hint::black_box(&pad);
    // SAFETY: Allocating two young blocks in the minor arena.
    let y_atomic = from_c_val(unsafe { caml_alloc_small(1, 0) });
    // SAFETY: Allocating stack-held young block.
    let y_stack = from_c_val(unsafe { caml_alloc_small(1, 0) });
    // SAFETY: Initializing young blocks and storing `y_atomic` raw into `shr_cell` without write barrier.
    unsafe {
        write_block_words_unchecked(y_atomic, &[ti(123).cast_unsigned()]);
        write_block_words_unchecked(y_stack, &[ti(456).cast_unsigned()]);
        write_block_words_unchecked(shr_cell, &[y_atomic.raw()]);
    }
    let held = core::hint::black_box(y_stack.raw());
    let _ = call_prim("caml_gc_minor", &[]);
    let _ = core::hint::black_box(held);
    // SAFETY: `shr_cell` field 0 was promoted in-place by `collect_major_to_young_atomic_slots`.
    let promoted = unsafe { shr_cell.read_field(0)? };
    // SAFETY: Reading field 0 of promoted child block.
    check(
        unsafe { promoted.read_field(0)? }.to_int63()?.raw() == 123,
        "major-to-young atomic slot promoted",
    )
}

/// Step 1: Exercises root stack-top updates, empty/non-empty minor GC, and major-to-young slot scanning.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn step_1_root_stack_and_minor_gc() -> OlangResult<()> {
    attach_domain_at_deep_stack();
    let _ = call_prim("caml_gc_minor", &[]);

    let cl_ident = mk_closure1(cl_id);
    let k1 = call_prim("caml_alloc_stack", &[1, 1, 1]);
    check(
        call_prim("%resume", &[k1, cl_ident, ti(10)]) == ti(10),
        "bump root stack_top",
    )?;
    let k2 = call_prim("caml_alloc_stack", &[1, 1, 1]);
    check(
        call_prim("%resume", &[k2, cl_ident, ti(11)]) == ti(11),
        "steady root stack_top",
    )?;

    let _ = mk_str("unscannable_major_block");
    // SAFETY: Allocating 1-word scannable `MajorHeap` cell.
    let shr_cell = from_c_val(unsafe { caml_alloc_shr(1, 0) });
    run_minor_with_stack_and_atomic_young(shr_cell)
}

/// Step 2: Exercises `Array`, `Float.Array`, `Atomic.make_contended`, and `Obj` primitives.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn step_2_array_and_obj_primitives() -> OlangResult<()> {
    check_raises("floatarray_create(-1)", || {
        call_prim("caml_floatarray_create", &[ti(-1)])
    })?;
    let fa_empty = call_prim("caml_floatarray_create", &[ti(0)]);
    check(
        call_prim("%floatarray_length", &[fa_empty]) == ti(0),
        "empty floatarray",
    )?;
    let fa = call_prim("caml_make_float_vect", &[ti(2)]);
    check(
        call_prim("%floatarray_length", &[fa]) == ti(2),
        "floatarray len 2",
    )?;

    // SAFETY: Boxing `3.5` and `-1.25`.
    let f_a = from_c_val(unsafe { caml_copy_double(3.5) })
        .raw()
        .cast_signed();
    // SAFETY: Boxing `-1.25`.
    let f_b = from_c_val(unsafe { caml_copy_double(-1.25) })
        .raw()
        .cast_signed();
    let _ = call_prim("%floatarray_unsafe_set", &[fa, ti(0), f_a]);
    let _ = call_prim("caml_floatarray_set", &[fa, ti(1), f_b]);
    let got0 =
        RuntimeValue::from_raw(call_prim("%floatarray_unsafe_get", &[fa, ti(0)]).cast_unsigned());
    let got1 =
        RuntimeValue::from_raw(call_prim("caml_floatarray_get", &[fa, ti(1)]).cast_unsigned());
    // SAFETY: `got0` and `got1` are freshly boxed `Double_tag` blocks.
    check(
        unsafe {
            (got0.read_double()? - 3.5).abs() < 1e-9 && (got1.read_double()? + 1.25).abs() < 1e-9
        },
        "floatarray get/set",
    )?;
    check_raises("floatarray_get(-1)", || {
        call_prim("caml_floatarray_get", &[fa, ti(-1)])
    })?;
    check_raises("floatarray_set(-1)", || {
        call_prim("caml_floatarray_set", &[fa, ti(-1), f_a])
    })?;

    check_raises("make_vect(-1)", || {
        call_prim("caml_make_vect", &[ti(-1), ti(0)])
    })?;
    let _ = call_prim("caml_make_vect", &[ti(0), ti(0)]);
    let _ = call_prim("caml_make_vect", &[ti(2), ti(7)]);
    let _ = call_prim("caml_make_vect", &[ti(2), f_a]);
    let _ = call_prim("caml_atomic_make_contended", &[ti(9)]);
    step_2b_obj_primitives()
}

/// Exercises `Obj` (`%obj_is_int`, `caml_obj_*`) primitives across immediates, atoms, and blocks.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn step_2b_obj_primitives() -> OlangResult<()> {
    let atom0 = RuntimeValue::atom(BlockTag::Structured(0))
        .raw()
        .cast_signed();
    let blk2 = call_prim("caml_obj_block", &[ti(2), ti(2)]);
    check(
        call_prim("%obj_is_int", &[ti(5)]) == ti(1)
            && call_prim("%obj_is_int", &[blk2]) == ti(0)
            && call_prim("caml_obj_tag", &[ti(5)]) == ti(1000)
            && call_prim("caml_obj_tag", &[blk2]) == ti(2),
        "obj_is_int & obj_tag",
    )?;
    check(
        call_prim("caml_obj_dup", &[ti(5)]) == ti(5)
            && call_prim("caml_obj_dup", &[atom0]) == atom0
            && call_prim("caml_obj_with_tag", &[ti(4), atom0])
                == RuntimeValue::atom(BlockTag::Structured(4))
                    .raw()
                    .cast_signed(),
        "obj_dup / obj_with_tag on imm & atom",
    )?;
    let dup2 = call_prim("caml_obj_dup", &[blk2]);
    let retag = call_prim("caml_obj_with_tag", &[ti(5), blk2]);
    check(
        dup2 != blk2 && call_prim("caml_obj_tag", &[retag]) == ti(5),
        "obj_dup & obj_with_tag on block",
    )?;
    let raw_f = call_prim("caml_obj_raw_field", &[blk2, ti(0)]);
    let _ = call_prim("caml_obj_set_raw_field", &[blk2, ti(1), raw_f]);
    check(
        call_prim("caml_obj_reachable_words", &[ti(0)]) == ti(0)
            && call_prim("caml_obj_reachable_words", &[blk2]) == ti(3),
        "obj_reachable_words",
    )
}

/// Step 3: Exercises `Mutex` and `Condition` primitives (contended, error-checking, and invalid handles).
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn step_3_mutex_and_condition() -> OlangResult<()> {
    static ENTERED: AtomicBool = AtomicBool::new(false);
    let mtx = call_prim("caml_ml_mutex_new", &[]);
    let cond = call_prim("caml_ml_condition_new", &[]);
    check(
        call_prim("caml_ml_mutex_try_lock", &[mtx]) == ti(1)
            && call_prim("caml_ml_mutex_try_lock", &[mtx]) == ti(0),
        "try_lock true then false",
    )?;
    check_raises("self-deadlock", || call_prim("caml_ml_mutex_lock", &[mtx]))?;
    let _ = call_prim("caml_ml_mutex_unlock", &[mtx]);
    check_raises("unlock unowned", || {
        call_prim("caml_ml_mutex_unlock", &[mtx])
    })?;

    let bad = ti(999_999);
    for (prim, args) in [
        ("caml_ml_mutex_lock", [bad].as_slice()),
        ("caml_ml_mutex_try_lock", [bad].as_slice()),
        ("caml_ml_mutex_unlock", [bad].as_slice()),
        ("caml_ml_condition_wait", [bad, mtx].as_slice()),
        ("caml_ml_condition_wait", [cond, bad].as_slice()),
    ] {
        check_raises(prim, || call_prim(prim, args))?;
    }
    let _ = call_prim("caml_ml_condition_signal", &[bad]);
    let _ = call_prim("caml_ml_condition_broadcast", &[cond]);

    ENTERED.store(false, Ordering::SeqCst);
    let _ = call_prim("caml_ml_mutex_lock", &[mtx]);
    let jh_mtx = std::thread::spawn(move || {
        // SAFETY: Registering and unregistering temporary foreign thread around contended mutex lock.
        unsafe {
            let _ = caml_c_thread_register();
            ENTERED.store(true, Ordering::SeqCst);
            let _ = call_prim("caml_ml_mutex_lock", &[mtx]);
            let _ = call_prim("caml_ml_mutex_unlock", &[mtx]);
            let _ = caml_c_thread_unregister();
        }
    });
    while !ENTERED.load(Ordering::SeqCst) {
        std::thread::yield_now();
    }
    std::thread::sleep(Duration::from_millis(15));
    let _ = call_prim("caml_ml_mutex_unlock", &[mtx]);
    let _ = jh_mtx.join();

    let _ = call_prim("caml_ml_mutex_lock", &[mtx]);
    let jh_cv = std::thread::spawn(move || {
        // SAFETY: Acquiring `mtx` proves waiter unlocked `mtx` while holding `cond.epoch` into `cv.wait`.
        unsafe {
            let _ = caml_c_thread_register();
            let _ = call_prim("caml_ml_mutex_lock", &[mtx]);
            let _ = call_prim("caml_ml_condition_signal", &[cond]);
            let _ = call_prim("caml_ml_mutex_unlock", &[mtx]);
            let _ = caml_c_thread_unregister();
        }
    });
    let _ = call_prim("caml_ml_condition_wait", &[cond, mtx]);
    let _ = call_prim("caml_ml_mutex_unlock", &[mtx]);
    let _ = jh_cv.join();
    Ok(())
}

/// Step 4: Exercises `Domain`, `DLS`, `caml_domain_register_hooks`, and multi-domain `full_major` guard.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn step_4_domain_and_multidomain_gc() -> OlangResult<()> {
    let _ = call_prim("caml_domain_self", &[]);
    let _ = call_prim("caml_ml_domain_cpu_relax", &[]);
    check(
        RuntimeValue::from_raw(call_prim("caml_recommended_domain_count", &[]).cast_unsigned())
            .to_int63()?
            .raw()
            >= 1,
        "recommended_domain_count >= 1",
    )?;
    let dls_blk = mk_str("dls_payload");
    let _ = call_prim("caml_domain_dls_set", &[ti(0)]);
    let _ = call_prim("caml_domain_dls_set", &[dls_blk]);
    check(
        call_prim("caml_domain_dls_get", &[]) == dls_blk,
        "dls get/set",
    )?;

    // Spawn 4 concurrent worker domains back-to-back without parent `mpsc` blocking, covering
    // young closure promotion, major closure fast-skip, exception catch on worker exit, and unique IDs:
    let sp0 = call_prim(
        "caml_domain_spawn",
        &[mk_young_closure1(cl_domain_young_alloc)],
    );
    let sp1 = call_prim("caml_domain_spawn", &[mk_closure1(cl_domain_young_alloc)]);
    let sp2 = call_prim("caml_domain_spawn", &[mk_closure1(cl_const_77)]);
    let sp3 = call_prim("caml_domain_spawn", &[mk_closure1(cl_raises_div0)]);

    let mut seen_ids = std::collections::BTreeSet::new();
    for sp_pair in [sp0, sp1, sp2, sp3] {
        // SAFETY: Each `sp_pair` is a 2-tuple `(raw_handle, child_domain_id)`.
        let (raw_h, dom_id) = unsafe {
            let rv = RuntimeValue::from_raw(sp_pair.cast_unsigned());
            (
                rv.read_field(0)?.raw().cast_signed(),
                rv.read_field(1)?.to_int63()?.raw(),
            )
        };
        check(
            dom_id >= 1 && seen_ids.insert(dom_id),
            "unique positive child domain ID",
        )?;
        let _ = call_prim("caml_domain_join", &[raw_h]);
        let _ = call_prim("caml_domain_join", &[raw_h]);
    }

    // Second spawn wave reuses warm minor-nursery arenas recycled into `RetiredMinorArenaPool`:
    let sp_warm = call_prim("caml_domain_spawn", &[mk_closure1(cl_domain_young_alloc)]);
    // SAFETY: `sp_warm` is a 2-tuple `(raw_handle, child_domain_id)`.
    let raw_warm = unsafe { RuntimeValue::from_raw(sp_warm.cast_unsigned()).read_field(0)? }
        .raw()
        .cast_signed();
    let _ = call_prim("caml_domain_join", &[raw_warm]);

    let (r_tx, r_rx) = std::sync::mpsc::channel::<()>();
    let (d_tx, d_rx) = std::sync::mpsc::channel::<()>();
    let worker = std::thread::spawn(move || {
        // SAFETY: Holding second active domain while main thread tests `active_thread_domain_count() > 1`.
        unsafe {
            let _ = caml_c_thread_register();
            let _ = r_tx.send(());
            let _ = d_rx.recv();
            let _ = caml_c_thread_unregister();
        }
    });
    let _ = r_rx.recv();
    let _ = call_prim("caml_gc_full_major", &[]);
    let _ = d_tx.send(());
    let _ = worker.join();

    let c1 = mk_closure1(cl_id);
    let c2 = mk_closure2(cl2_second);
    let _ = call_prim("caml_domain_register_hooks", &[c1, c1, c1, c2]);
    Ok(())
}

/// Step 5: Exercises `Lazy` (`caml_lazy_*` and `@olang_rt_{make,force}_lazy`) across all lifecycle states.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn step_5_lazy_primitives() -> OlangResult<()> {
    let cl_ok = mk_closure1(cl_const_77);
    let cl_err = mk_closure1(cl_raises_div0);
    let s_blk = mk_str("plain_val");
    let lz_ok = call_prim("caml_lazy_make_block", &[cl_ok]);

    let fv_imm = call_prim("caml_lazy_from_val", &[ti(7)]);
    let fv_str = call_prim("caml_lazy_from_val", &[s_blk]);
    let fv_lz = call_prim("caml_lazy_from_val", &[lz_ok]);
    check(
        fv_imm == ti(7)
            && fv_str == s_blk
            && call_prim("caml_lazy_is_val", &[ti(0)]) == ti(1)
            && call_prim("caml_lazy_is_val", &[lz_ok]) == ti(0)
            && call_prim("caml_lazy_is_val", &[fv_lz]) == ti(1),
        "lazy_from_val & lazy_is_val",
    )?;

    let undef = mk_str("undef");
    check(
        call_prim("caml_lazy_force_block", &[undef, undef, lz_ok]) == ti(77)
            && call_prim("caml_lazy_force_block", &[undef, undef, lz_ok]) == ti(77)
            && call_prim("caml_lazy_force_block", &[undef, undef, ti(5)]) == ti(5),
        "lazy_force_block value & cached value",
    )?;
    // SAFETY: Unregistered compiler-style `Lazy_tag` block forced via `ensure_lazy_registered`.
    let raw_lz = from_c_val(unsafe { caml_alloc_shr(1, u32::from(LAZY_TAG_BYTE)) });
    // SAFETY: Initializing thunk slot 0.
    unsafe { write_block_words_unchecked(raw_lz, &[cl_ok.cast_unsigned()]) };
    check(
        call_prim(
            "caml_lazy_force_block",
            &[undef, undef, raw_lz.raw().cast_signed()],
        ) == ti(77),
        "unregistered Lazy_tag force",
    )?;

    let lz_cached_exn = call_prim("caml_lazy_make_block", &[cl_err]);
    check_raises("force_block exn 1", || {
        call_prim("caml_lazy_force_block", &[undef, undef, lz_cached_exn])
    })?;
    check_raises("force_block cached exn 2", || {
        call_prim("caml_lazy_force_block", &[undef, undef, lz_cached_exn])
    })?;

    let lz_val_exn = call_prim("caml_lazy_make_block", &[cl_err]);
    check_raises("force_val_block exn 1", || {
        call_prim("caml_lazy_force_val_block", &[undef, undef, lz_val_exn])
    })?;
    check_raises("force_val_block poisoned 2", || {
        call_prim("caml_lazy_force_val_block", &[undef, undef, lz_val_exn])
    })?;

    let fwd_imm = call_prim("caml_lazy_make_forward", &[ti(9)]);
    // SAFETY: Exercising `@olang_rt_make_lazy` and all 4 branches of `@olang_rt_force_lazy`.
    unsafe {
        let rt_lz = olang_rt_make_lazy(cl_ok);
        check(
            olang_rt_force_lazy(ti(5)) == ti(5)
                && olang_rt_force_lazy(fwd_imm) == ti(9)
                && olang_rt_force_lazy(s_blk) == s_blk
                && olang_rt_force_lazy(rt_lz) == ti(77),
            "olang_rt_make_lazy & olang_rt_force_lazy",
        )
    }
}

/// Registers dead `Gc.finalise` and `Gc.finalise_last` targets in a child stack frame.
///
/// # Arguments
/// * `cb_first` - First-pass finaliser closure bits.
/// * `cb_last` - Last-pass finaliser closure bits.
#[inline(never)]
fn register_unreachable_finaliser_targets(cb_first: i64, cb_last: i64) {
    // SAFETY: Allocating unreachable `MajorHeap` targets for both finaliser passes.
    let t1 = from_c_val(unsafe { caml_alloc_shr(1, 0) })
        .raw()
        .cast_signed();
    // SAFETY: Allocating second unreachable target.
    let t2 = from_c_val(unsafe { caml_alloc_shr(1, 0) })
        .raw()
        .cast_signed();
    let _ = call_prim("caml_final_register", &[cb_first, t1]);
    let _ = call_prim("caml_final_register_called_without_value", &[cb_last, t2]);
}

/// Step 6: Exercises `Weak`, `Ephemeron`, `Gc` stats/finalisers, and `Sys`/`Callback`/`Printexc` primitives.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn step_6_weak_ephemeron_gc_and_sys() -> OlangResult<()> {
    check_raises("weak_create(-1)", || {
        call_prim("caml_weak_create", &[ti(-1)])
    })?;
    let w1 = call_prim("caml_weak_create", &[ti(2)]);
    let w2 = call_prim("caml_weak_create", &[ti(2)]);
    let atom0 = RuntimeValue::atom(BlockTag::Structured(0))
        .raw()
        .cast_signed();
    let blk = call_prim("caml_obj_block", &[ti(0), ti(2)]);
    let some_blk = call_prim("caml_obj_block", &[ti(0), ti(1)]);
    let some_atom = call_prim("caml_obj_block", &[ti(0), ti(1)]);
    // SAFETY: Writing `Some(blk)` and `Some(atom0)` payloads.
    unsafe {
        write_block_words_unchecked(
            RuntimeValue::from_raw(some_blk.cast_unsigned()),
            &[blk.cast_unsigned()],
        );
        write_block_words_unchecked(
            RuntimeValue::from_raw(some_atom.cast_unsigned()),
            &[atom0.cast_unsigned()],
        );
    }
    let _ = call_prim("caml_weak_set", &[w1, ti(0), some_blk]);
    let _ = call_prim("caml_weak_set", &[w1, ti(1), some_atom]);
    check(
        call_prim("caml_weak_check", &[w1, ti(0)]) == ti(1),
        "weak_check live",
    )?;
    let _ = call_prim("caml_weak_get", &[w1, ti(0)]);
    let _ = call_prim("caml_weak_get_copy", &[w1, ti(0)]);
    let _ = call_prim("caml_weak_get_copy", &[w1, ti(1)]);
    let _ = call_prim("caml_weak_blit", &[w1, ti(0), w2, ti(0), ti(2)]);
    let _ = call_prim("caml_weak_set", &[w1, ti(0), ti(0)]);
    check(
        call_prim("caml_weak_check", &[w1, ti(0)]) == ti(0)
            && call_prim("caml_weak_get_copy", &[w1, ti(0)]) == ti(0),
        "weak cleared",
    )?;
    step_6b_ephemeron_gc_and_sys(blk)
}

/// Continuation of Step 6 covering `Ephemeron`, `Gc` stats/finalisers, and `Sys` misc primitives.
///
/// # Arguments
/// * `blk` - Live 2-word `MajorHeap` block used as key/data fixture.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn step_6b_ephemeron_gc_and_sys(blk: i64) -> OlangResult<()> {
    check_raises("ephemeron_create(-1)", || {
        call_prim("caml_ephemeron_create", &[ti(-1)])
    })?;
    let e1 = call_prim("caml_ephemeron_create", &[ti(1)]);
    let e2 = call_prim("caml_ephemeron_create", &[ti(1)]);
    let _ = call_prim("caml_ephemeron_set_key", &[e1, ti(0), blk]);
    check(
        call_prim("caml_ephemeron_check_key", &[e1, ti(0)]) == ti(1),
        "ephem key set",
    )?;
    let _ = call_prim("caml_ephemeron_get_key", &[e1, ti(0)]);
    let _ = call_prim("caml_ephemeron_get_key_copy", &[e1, ti(0)]);
    let _ = call_prim("caml_ephemeron_set_data", &[e1, ti(42)]);
    let _ = call_prim("caml_ephemeron_get_data_copy", &[e1]);
    let _ = call_prim("caml_ephemeron_set_data", &[e1, blk]);
    check(
        call_prim("caml_ephemeron_check_data", &[e1]) == ti(1),
        "ephem data set",
    )?;
    let _ = call_prim("caml_ephemeron_get_data", &[e1]);
    let _ = call_prim("caml_ephemeron_get_data_copy", &[e1]);
    let _ = call_prim("caml_ephemeron_blit_key", &[e1, ti(0), e2, ti(0), ti(1)]);
    let _ = call_prim("caml_ephemeron_blit_data", &[e1, e2]);
    let _ = call_prim("caml_ephemeron_unset_key", &[e1, ti(0)]);
    let _ = call_prim("caml_ephemeron_unset_data", &[e1]);
    check(
        call_prim("caml_ephemeron_check_key", &[e1, ti(0)]) == ti(0)
            && call_prim("caml_ephemeron_check_data", &[e1]) == ti(0),
        "ephem unset",
    )?;

    check_raises("final_register imm", || {
        call_prim("caml_final_register", &[mk_closure1(cl_fin_first), ti(0)])
    })?;
    register_unreachable_finaliser_targets(mk_closure1(cl_fin_first), mk_closure1(cl_fin_last));
    scrub_stack_frames();
    let (mut groot_lg_a, mut groot_lg_b) = {
        // SAFETY: Allocating a scannable `140`-word `LargeBlockEntry` on `HostMemoryPort`.
        let lg = unsafe { caml_alloc_shr(140, 0) };
        (lg, lg)
    };
    // SAFETY: Registering two temporary global roots to shade `lg` twice (`White -> Gray` and `!= White`).
    unsafe {
        olang_rt::ffi::caml_register_global_root(&raw mut groot_lg_a);
        olang_rt::ffi::caml_register_global_root(&raw mut groot_lg_b);
    }
    let _ = call_prim("caml_gc_full_major", &[]);
    // SAFETY: Unregistering both temporary global roots before `groot_lg_a`/`b` go out of scope.
    unsafe {
        olang_rt::ffi::caml_remove_global_root(&raw mut groot_lg_a);
        olang_rt::ffi::caml_remove_global_root(&raw mut groot_lg_b);
    }
    check(
        FIN_FIRST_PASS_HITS.load(Ordering::SeqCst) >= 1
            && FIN_LAST_PASS_HITS.load(Ordering::SeqCst) >= 1,
        "FirstPass & LastPass finalisers ran",
    )?;

    for p in [
        "caml_gc_major",
        "caml_gc_compaction",
        "caml_final_release",
        "caml_eventlog_pause",
        "caml_eventlog_resume",
        "caml_gc_set",
        "caml_memprof_stop",
        "caml_memprof_discard",
        "caml_memprof_start",
        "caml_get_minor_free",
        "caml_gc_minor_words",
        "caml_gc_counters",
        "caml_gc_stat",
        "caml_gc_quick_stat",
        "caml_gc_get",
        "caml_sys_random_seed",
        "caml_sys_time",
        "caml_runtime_variant",
        "caml_runtime_parameters",
        "caml_get_exception_raw_backtrace",
        "caml_get_current_callstack",
        "caml_resolve_raw_backtrace_slot",
    ] {
        let _ = call_prim(p, &[]);
    }
    let _ = call_prim("caml_gc_major_slice", &[ti(64)]);
    let _ = call_prim("caml_pin_immortal_const", &[blk]);
    step_6c_sys_env_and_fs_queries()
}

/// Exercises `caml_sys_unsafe_getenv_opt`, `caml_register_named_value`, and `caml_sys_is_*`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn step_6c_sys_env_and_fs_queries() -> OlangResult<()> {
    check(
        call_prim("caml_sys_unsafe_getenv_opt", &[mk_str("PATH")]) != ti(0)
            && call_prim(
                "caml_sys_unsafe_getenv_opt",
                &[mk_str("__OLANG_MISSING_ENV_XYZ__")],
            ) == ti(0),
        "unsafe_getenv_opt Some & None",
    )?;
    let cb_name = mk_str("cov_named_cb");
    let _ = call_prim("caml_register_named_value", &[cb_name, ti(11)]);
    let _ = call_prim("caml_register_named_value", &[cb_name, ti(22)]);
    let dot = mk_str(".");
    let cargo_toml = mk_str("Cargo.toml");
    check(
        call_prim("caml_sys_is_directory", &[dot]) == ti(1)
            && call_prim("caml_sys_is_directory", &[cargo_toml]) == ti(0)
            && call_prim("caml_sys_is_regular_file", &[cargo_toml]) == ti(1)
            && call_prim("caml_sys_is_regular_file", &[dot]) == ti(0),
        "sys_is_directory & sys_is_regular_file",
    )
}

/// Step 7: Exercises `Effect.Deep`, `Effect.Shallow`, `%reperform`, and `@olang_rt_*` fiber ops.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn step_7_effects_deep_shallow_and_reperform() -> OlangResult<()> {
    let _ = call_prim("caml_effect_register_exns", &[]);
    let _ = call_prim("caml_get_continuation_callstack", &[ti(0)]);
    check_raises("raise_with_backtrace", || {
        call_prim("%raise_with_backtrace", &[ti(1)])
    })?;
    check_raises("root %perform unhandled", || {
        call_prim("%perform", &[ti(1)])
    })?;

    let cl_ident = mk_closure1(cl_id);
    let cl_ret = mk_closure1(cl_ret_add10);
    let cl_exn = mk_closure1(cl_exn_99);
    let cl_eff2 = mk_closure2(cl2_eff_pair);
    let cl_perf = mk_closure1(cl_perform_stdlib);
    let cl_div0 = mk_closure1(cl_raises_div0);

    let kd_ok = call_prim("caml_alloc_stack", &[cl_ret, cl_exn, cl_eff2]);
    let raw_fib = call_prim("caml_continuation_use", &[kd_ok]);
    check(
        call_prim("%resume", &[raw_fib, cl_ident, ti(5)]) == ti(15),
        "Deep retc(5) == 15",
    )?;
    check_raises("continuation_use(0)", || {
        call_prim("caml_continuation_use", &[ti(0)])
    })?;
    check_raises("resume consumed raw_fib", || {
        call_prim("%resume", &[raw_fib, cl_ident, ti(0)])
    })?;

    let kd_exn_handled = call_prim("caml_alloc_stack", &[cl_ret, cl_exn, cl_eff2]);
    check(
        call_prim("%resume", &[kd_exn_handled, cl_div0, ti(0)]) == ti(99),
        "Deep exnc == 99",
    )?;
    let kd_exn_reraise = call_prim("caml_alloc_stack", &[1, 1, 1]);
    check_raises("Deep imm exnc reraises", || {
        call_prim("%resume", &[kd_exn_reraise, cl_div0, ti(0)])
    })?;

    let kd_eff = call_prim("caml_alloc_stack", &[cl_ret, cl_exn, cl_eff2]);
    let pair_rv =
        RuntimeValue::from_raw(call_prim("%resume", &[kd_eff, cl_perf, ti(7)]).cast_unsigned());
    // SAFETY: `cl2_eff_pair` returned 2-tuple `(eff, k_cont)`.
    let k_cont = unsafe { pair_rv.read_field(1)? }.raw().cast_signed();
    let k_dup = call_prim("caml_obj_dup", &[k_cont]);
    check(
        call_prim("%resume", &[k_cont, cl_ident, ti(20)]) == ti(30),
        "Deep TwoArgs effc + resume == 30",
    )?;
    check_raises("consumed k_cont", || {
        call_prim("%resume", &[k_cont, cl_ident, ti(0)])
    })?;
    check_raises("dup k_cont missing in continuations", || {
        call_prim("%resume", &[k_dup, cl_ident, ti(0)])
    })?;

    let ks1 = call_prim("caml_alloc_shallow_fiber", &[cl_perf]);
    let spair = RuntimeValue::from_raw(
        call_prim(
            "caml_shallow_continue",
            &[ks1, cl_ident, ti(8), cl_ret, cl_exn, cl_eff2],
        )
        .cast_unsigned(),
    );
    // SAFETY: Reading suspended shallow continuation from `(8, ks2)`.
    let ks2 = unsafe { spair.read_field(1)? }.raw().cast_signed();
    check(
        call_prim(
            "caml_shallow_continue_bc",
            &[ks2, cl_ident, ti(12), cl_ret, cl_exn, cl_eff2],
        ) == ti(22),
        "Shallow continue + continue_bc == 22",
    )?;
    step_7b_reperform_and_compiler_ops(cl_ident, cl_ret, cl_exn, cl_eff2, cl_perf)
}

/// Continuation of Step 7 covering `%reperform` (both outcomes) and `@olang_rt_*` fiber entrypoints.
///
/// # Arguments
/// * `cl_ident` - Identity unary closure.
/// * `cl_ret` - Return-handler unary closure.
/// * `cl_exn` - Exception-handler unary closure.
/// * `cl_eff2` - Two-arg effect-handler closure.
/// * `cl_perf` - `%perform` body closure.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn step_7b_reperform_and_compiler_ops(
    cl_ident: i64,
    cl_ret: i64,
    cl_exn: i64,
    cl_eff2: i64,
    cl_perf: i64,
) -> OlangResult<()> {
    let k_in = call_prim("caml_alloc_stack", &[1, 1, 1]);
    let k_susp = call_prim("%resume", &[k_in, cl_perf, ti(3)]);
    REPERFORM_INNER_K.store(k_susp, Ordering::SeqCst);
    let k_out = call_prim("caml_alloc_stack", &[cl_ret, cl_exn, cl_eff2]);
    let out_pair = RuntimeValue::from_raw(
        call_prim(
            "%resume",
            &[k_out, mk_closure1(cl_reperform_outer_body), ti(3)],
        )
        .cast_unsigned(),
    );
    // SAFETY: Extracting outer continuation `k_outer` from `(3, k_outer)`.
    let k_outer_u = unsafe { out_pair.read_field(1)? }.raw();
    let k_outer_ptr =
        ptr::with_exposed_provenance_mut::<c_void>(usize::try_from(k_outer_u).unwrap_or(0));
    // SAFETY: Resuming `k_outer` with `fn_val == Val_unit` (`ResumeCmd::ReturnVal`) so `reperform` chains `50`.
    let chained = unsafe { olang_rt_resume(k_outer_ptr, 1, ti(50)) };
    check(chained == ti(60), "reperform Returned chain == 60")?;

    let k_in2 = call_prim("caml_alloc_stack", &[1, 1, 1]);
    let k_susp2 = call_prim("%resume", &[k_in2, cl_perf, ti(4)]);
    check_raises("root %reperform Raised branch", || {
        call_prim("%reperform", &[ti(4), k_susp2])
    })?;

    let compiler_perf = mk_closure1(cl_perform_compiler);
    // SAFETY: Testing `EffDispatchMode::TuplePair`, `discontinue`, and `Shallow` `olang_rt_alloc_stack` + `olang_rt_resume`.
    unsafe {
        let f_tp = olang_rt_alloc_stack(cl_ret, cl_exn, cl_ident);
        let tp_res =
            RuntimeValue::from_raw(olang_rt_runstack(f_tp, compiler_perf, ti(6)).cast_unsigned());
        let k_tp = tp_res.read_field(1)?.raw();
        let k_tp_ptr =
            ptr::with_exposed_provenance_mut::<c_void>(usize::try_from(k_tp).unwrap_or(0));
        check(
            olang_rt_discontinue(k_tp_ptr, ti(0)) == ti(99),
            "TuplePair + discontinue == 99",
        )?;

        let f_deep = olang_rt_alloc_stack(1, 1, 1);
        let k_d = olang_rt_runstack(f_deep, compiler_perf, ti(1));
        let k_d_ptr = ptr::with_exposed_provenance_mut::<c_void>(
            usize::try_from(k_d.cast_unsigned()).unwrap_or(0),
        );
        check(
            olang_rt_resume(k_d_ptr, cl_ident, ti(33)) == ti(33),
            "olang_rt_resume ApplyFn",
        )?;

        let ks_a = olang_rt_alloc_stack(1, 1, compiler_perf);
        let pair_a = RuntimeValue::from_raw(olang_rt_resume(ks_a, cl_ident, ti(7)).cast_unsigned());
        let ks_a2 = pair_a.read_field(1)?.raw();
        let ks_a2_ptr =
            ptr::with_exposed_provenance_mut::<c_void>(usize::try_from(ks_a2).unwrap_or(0));
        check(
            olang_rt_resume(ks_a2_ptr, 1, ti(9)) == ti(9),
            "Shallow compiler resume != UNIT",
        )?;

        let ks_b = olang_rt_alloc_stack(1, 1, cl_ident);
        check(
            olang_rt_resume(ks_b, 1, ti(14)) == ti(14),
            "Shallow compiler resume == UNIT",
        )
    }
}

/// Allocates and abandons a suspended continuation in a child frame so `Gc.full_major` sweeps it.
///
/// # Arguments
/// * `cl_perf` - `%perform` body closure.
#[inline(never)]
fn create_unreachable_suspended_continuation(cl_perf: i64) {
    let k = call_prim("caml_alloc_stack", &[1, 1, 1]);
    let _dropped_cont = call_prim("%resume", &[k, cl_perf, ti(1)]);
}

/// Step 8: Exercises minor/major GC scanning of suspended/unstarted/consumed/dead fibers, frametable mode, and `Drop`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn step_8_fiber_gc_scanning_frametables_and_drop() -> OlangResult<()> {
    let cl_ident = mk_closure1(cl_id);
    let cl_perf = mk_closure1(cl_perform_stdlib);

    let init_roots_k = call_prim("caml_alloc_stack", &[1, 1, 1]);
    let k_with_roots = call_prim(
        "%resume",
        &[
            init_roots_k,
            mk_closure1(cl_perform_with_local_roots),
            ti(1),
        ],
    );
    let init_stack_k = call_prim("caml_alloc_stack", &[1, 1, 1]);
    let k_no_roots = call_prim(
        "%resume",
        &[
            init_stack_k,
            mk_closure1(cl_perform_with_stack_major),
            ti(1),
        ],
    );
    let k_unstarted = call_prim("caml_alloc_stack", &[1, 1, 1]);
    let k_consumed = call_prim("caml_alloc_stack", &[1, 1, 1]);
    let _ = call_prim("%resume", &[k_consumed, cl_ident, ti(0)]);

    create_unreachable_suspended_continuation(cl_perf);
    scrub_stack_frames();

    let shared_str = mk_str("shared_dag_leaf");
    // SAFETY: Building a 2-tuple `(shared_str, shared_str)` and rooting it in 2 slots for `visited` dedup branches.
    let shared_pair = from_c_val(unsafe { caml_alloc_shr(2, 0) });
    // SAFETY: Initializing both fields to `shared_str`.
    unsafe {
        write_block_words_unchecked(
            shared_pair,
            &[shared_str.cast_unsigned(), shared_str.cast_unsigned()],
        );
    }
    let mut roots_arr = [
        shared_pair.raw(),
        shared_pair.raw(),
        k_with_roots.cast_unsigned(),
        k_no_roots.cast_unsigned(),
        k_unstarted.cast_unsigned(),
        k_consumed.cast_unsigned(),
        cl_ident.cast_unsigned(),
    ];
    // SAFETY: Pushing `CamlRootsBlock` across `caml_gc_minor` and `caml_gc_full_major`.
    unsafe {
        let head_ptr = caml_local_roots_ptr();
        let prev = *head_ptr;
        let mut frame = CamlRootsBlock {
            next: prev,
            ntables: 1,
            nitems: 7,
            tables: [
                AbiPtr64::from_mut_ptr(roots_arr.as_mut_ptr()),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
            ],
        };
        *head_ptr = AbiPtr64::from_mut_ptr(&raw mut frame);
        let _ = call_prim("caml_gc_minor", &[]);
        let _ = call_prim("caml_gc_full_major", &[]);
        *head_ptr = prev;
    }

    let [_, _, with_roots_u, stack_only_u, unstarted_u, _, cl_ident_u] = roots_arr;
    let cl_ident_rooted = cl_ident_u.cast_signed();
    check(
        call_prim(
            "%resume",
            &[with_roots_u.cast_signed(), cl_ident_rooted, ti(0)],
        ) == ti(321)
            && call_prim(
                "%resume",
                &[stack_only_u.cast_signed(), cl_ident_rooted, ti(0)],
            ) == ti(654)
            && call_prim(
                "%resume",
                &[unstarted_u.cast_signed(), cl_ident_rooted, ti(7)],
            ) == ti(7),
        "suspended & unstarted fibers survived minor + full_major",
    )?;
    step_8b_frametable_mode_and_engine_drop(cl_ident_rooted)
}

/// Registers a unit frametable (`use_conservative_stack == false`), runs `Gc.full_major`, and unregisters the thread.
///
/// # Arguments
/// * `cl_ident` - Identity unary closure.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn step_8b_frametable_mode_and_engine_drop(cl_ident: i64) -> OlangResult<()> {
    let k_ft = call_prim("caml_alloc_stack", &[1, 1, 1]);
    let mut rooted = [k_ft.cast_unsigned(), cl_ident.cast_unsigned()];
    let tbl = [1_i64, 100, 1, 1];
    // SAFETY: Rooting `k_ft` and `cl_ident` in `CamlRootsBlock`, registering frametable, and running `Gc.full_major`.
    unsafe {
        let head_ptr = caml_local_roots_ptr();
        let prev = *head_ptr;
        let mut frame = CamlRootsBlock {
            next: prev,
            ntables: 1,
            nitems: 2,
            tables: [
                AbiPtr64::from_mut_ptr(rooted.as_mut_ptr()),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
            ],
        };
        *head_ptr = AbiPtr64::from_mut_ptr(&raw mut frame);
        olang_rt_register_unit_frametable(7, tbl.as_ptr());
        let _ = call_prim("caml_gc_full_major", &[]);
        *head_ptr = prev;
    }
    let [k_ft_u, cl_id_u] = rooted;
    check(
        call_prim(
            "%resume",
            &[k_ft_u.cast_signed(), cl_id_u.cast_signed(), ti(88)],
        ) == ti(88),
        "frametable-mode full_major preserved rooted continuation",
    )?;

    let _unconsumed_for_drop = call_prim("caml_alloc_stack", &[1, 1, 1]);
    // SAFETY: Detaching test thread domain exercises `Drop for DomainFiberEngine` on root + child fiber slots.
    check(
        unsafe { caml_c_thread_unregister() } == 1,
        "unregister domain",
    )
}

/// Orchestrates all concurrency, GC, finaliser, lazy/weak/ephemeron, and hardware fiber coverage steps sequentially.
///
/// # Errors
/// Returns [`OlangError`] if any step fails.
pub(super) fn concurrency_gc_and_fiber_engine_full_coverage() -> OlangResult<()> {
    step_1_root_stack_and_minor_gc()?;
    step_2_array_and_obj_primitives()?;
    step_3_mutex_and_condition()?;
    step_4_domain_and_multidomain_gc()?;
    step_5_lazy_primitives()?;
    step_6_weak_ephemeron_gc_and_sys()?;
    step_7_effects_deep_shallow_and_reperform()?;
    step_8_fiber_gc_scanning_frametables_and_drop()
}
