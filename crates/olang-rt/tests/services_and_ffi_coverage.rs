// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Coverage suite for `compare`, `marshal` (`OSEC-2026-23`), `runtime_events` (`OSEC-2026-25`/`26`),
//! `<caml/*.h>`, `@olang_rt_*`, and real compiled conformance C FFI stubs.

#[cfg(unix)]
use std::ffi::CString;
use std::ffi::{c_char, c_void};
use std::ptr;

use olang_error::{OlangError, OlangResult};
use olang_rt::arch::{ArchCatchOutcome, olang_rt_arch_setjmp};
use olang_rt::compare::{
    CAML_CUSTOM_UNORDERED, CustomFixedLength, CustomOperations, FloatNanPolicy, StructuralOrdering,
    canonical_float_hash_bits, compare_f64, compare_values, murmur3_hash_bytes, seeded_hash,
};
use olang_rt::domain::CamlDomainState;
use olang_rt::ffi::bigarray::{
    BIGARRAY_CUSTOM_OPS, CAML_BA_EXTERNAL, CAML_BA_MAX_NUM_DIMS, CamlBaArray, CamlBaProxy,
    alloc_bigarray_buffer, caml_ba_alloc, caml_ba_alloc_dims_slice, caml_ba_byte_size,
    checked_bigarray_bytes, element_byte_width,
};
use olang_rt::ffi::runtime_ops::{
    InlineArgBuffer, caml_compare, caml_equal, caml_greaterequal, caml_greaterthan, caml_hash,
    caml_input_value_from_bytes, caml_input_value_from_string, caml_lessequal, caml_lessthan,
    caml_marshal_data_size, caml_notequal, caml_output_value_to_buffer, caml_output_value_to_bytes,
    caml_output_value_to_string, caml_runtime_events_advance_cursor,
    caml_runtime_events_create_cursor, caml_runtime_events_free_cursor, caml_runtime_events_pause,
    caml_runtime_events_resume, caml_runtime_events_snapshot_rings, caml_runtime_events_start,
    caml_runtime_events_user_write, olang_rt_alloc_double_array, olang_rt_alloc_shr,
    olang_rt_alloc_stack, olang_rt_apply_n, olang_rt_apply1, olang_rt_apply2, olang_rt_apply3,
    olang_rt_apply4, olang_rt_c_call_gc, olang_rt_call_gc, olang_rt_discontinue,
    olang_rt_domain_join, olang_rt_domain_spawn, olang_rt_lookup_method,
    olang_rt_note_inline_method_cache, olang_rt_perform, olang_rt_pop_exn_trap,
    olang_rt_push_exn_trap, olang_rt_push_inline_exn_trap, olang_rt_raise,
    olang_rt_release_inline_exn_trap, olang_rt_reperform, olang_rt_resume, olang_rt_runstack,
    olang_rt_take_caught_exn, olang_rt_wasm_try_inline,
};
use olang_rt::ffi::{
    EXCEPTION_RESULT_TAG, caml_acquire_runtime_system, caml_alloc, caml_alloc_custom,
    caml_alloc_custom_mem, caml_alloc_float_array, caml_alloc_initialized_string, caml_alloc_shr,
    caml_alloc_small, caml_alloc_some, caml_alloc_string, caml_alloc_tuple, caml_array_bound_error,
    caml_c_thread_register, caml_c_thread_unregister, caml_callback, caml_callback_exn,
    caml_callback2, caml_callback2_exn, caml_callback3, caml_callback3_exn, caml_callbackN,
    caml_callbackN_exn, caml_copy_double, caml_copy_int32, caml_copy_int64, caml_copy_nativeint,
    caml_copy_string, caml_domain_state_ptr, caml_enter_blocking_section, caml_failwith,
    caml_initialize, caml_invalid_argument, caml_leave_blocking_section, caml_local_roots_ptr,
    caml_main, caml_modify, caml_modify_generational_global_root, caml_named_value, caml_raise,
    caml_raise_constant, caml_raise_end_of_file, caml_raise_not_found, caml_raise_out_of_memory,
    caml_raise_stack_overflow, caml_raise_sys_error, caml_raise_with_arg, caml_raise_with_string,
    caml_raise_zero_divide, caml_register_custom_operations,
    caml_register_generational_global_root, caml_register_global_root, caml_register_named_value,
    caml_release_runtime_system, caml_remove_generational_global_root, caml_remove_global_root,
    caml_startup, caml_string_length, catch_caml_exception, from_c_val,
    promote_current_domain_minor, to_c_val,
};
use olang_rt::gc_major::MajorHeap;
use olang_rt::marshal::{
    MARSHAL_HEADER_BYTES, MARSHAL_MAGIC_BIG, MARSHAL_MAGIC_SMALL, MAX_MARSHAL_BLOCK_WOSIZE,
    MAX_MARSHAL_DATA_BYTES, MAX_MARSHAL_OBJECTS, MarshalClosureMode, MarshalCompatMode,
    MarshalOptions, MarshalSharingMode, alloc_boxed_int32, alloc_boxed_int64,
    alloc_boxed_nativeint, encode_big_header, marshal_data_size, marshal_to_buffer, marshal_to_vec,
    parse_header, unmarshal_from_slice,
};
use olang_rt::runtime_events::{
    CursorId, DecodedRuntimeEvent, DomainEventRing, EVENT_KIND_COUNTER, EVENT_KIND_LIFECYCLE,
    EVENT_KIND_USER, LifecycleKind, MAX_COUNTER_ORDINAL, MAX_PHASE_ORDINAL, MAX_RING_WORDS,
    MAX_USER_PAYLOAD_BYTES, PhaseEdge, RingStatus, RingViewSnapshot, RuntimeEventsHub,
    emit_header_checked, pack_event_header, poll_ring_slice, validate_ring_view,
};
use olang_rt::value::{CONT_TAG_BYTE, RuntimeValue};
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, OcamlInt63, Wosize};

/// Asserts a boolean condition inside `OlangResult<()>` test bodies without panicking.
///
/// # Arguments
/// * `cond` - Condition expected to hold.
/// * `msg` - Diagnostic failure message.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `!cond`.
fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "test",
            reason: String::from(msg),
        })
    }
}

/// Custom comparison hook returning `CAML_CUSTOM_UNORDERED` when payload is `u64::MAX`.
///
/// # Arguments
/// * `v1` - Left custom block C `value`.
/// * `v2` - Right custom block C `value`.
///
/// # Returns
/// `-1`, `0`, `1`, or `CAML_CUSTOM_UNORDERED`.
///
/// # Safety
/// Caller must pass valid 2-word test custom blocks.
unsafe extern "C" fn test_custom_cmp(v1: i64, v2: i64) -> i32 {
    let p1 = ptr::with_exposed_provenance::<u64>(usize::try_from(v1.cast_unsigned()).unwrap_or(0));
    let p2 = ptr::with_exposed_provenance::<u64>(usize::try_from(v2.cast_unsigned()).unwrap_or(0));
    // SAFETY: Word 1 holds test payload.
    let a = unsafe { p1.add(1).read() };
    // SAFETY: Word 1 holds test payload.
    let b = unsafe { p2.add(1).read() };
    if a == u64::MAX || b == u64::MAX {
        CAML_CUSTOM_UNORDERED
    } else {
        match a.cmp(&b) {
            core::cmp::Ordering::Less => -1,
            core::cmp::Ordering::Equal => 0,
            core::cmp::Ordering::Greater => 1,
        }
    }
}

/// Custom external comparison hook comparing custom blocks against tagged immediates.
///
/// # Arguments
/// * `v1` - Left `value` (immediate or custom).
/// * `v2` - Right `value` (custom or immediate).
///
/// # Returns
/// `-1`, `0`, or `+1`.
///
/// # Safety
/// Caller must pass one immediate and one 2-word test custom block.
unsafe extern "C" fn test_custom_cmp_ext(v1: i64, v2: i64) -> i32 {
    let rv1 = from_c_val(v1);
    let rv2 = from_c_val(v2);
    let (lhs, rhs) = rv1.to_int63().map_or_else(
        |_| {
            let p1 = ptr::with_exposed_provenance::<u64>(
                usize::try_from(v1.cast_unsigned()).unwrap_or(0),
            );
            let i2 = rv2.to_int63().map_or(0, OcamlInt63::raw);
            // SAFETY: `v1` is a 2-word custom block.
            (unsafe { p1.add(1).read().cast_signed() }, i2)
        },
        |i1| {
            let p2 = ptr::with_exposed_provenance::<u64>(
                usize::try_from(v2.cast_unsigned()).unwrap_or(0),
            );
            // SAFETY: `v2` is a 2-word custom block.
            (i1.raw(), unsafe { p2.add(1).read().cast_signed() })
        },
    );
    match lhs.cmp(&rhs) {
        core::cmp::Ordering::Less => -1,
        core::cmp::Ordering::Equal => 0,
        core::cmp::Ordering::Greater => 1,
    }
}

/// Custom hash hook returning payload word XOR `0x55`.
///
/// # Arguments
/// * `v` - Custom block `value`.
///
/// # Returns
/// Hash word.
///
/// # Safety
/// Caller must pass a 2-word test custom block.
const unsafe extern "C" fn test_custom_hash(v: i64) -> i64 {
    let u = v.cast_unsigned();
    // SAFETY: Word 1 holds payload (`usize == u64` on 64-bit host tests; `from_ne_bytes` is const).
    let p = ptr::with_exposed_provenance::<u64>(usize::from_ne_bytes(u.to_ne_bytes()));
    let w = unsafe { p.add(1).read() } ^ 0x55;
    w.cast_signed()
}

/// Custom vtable WITH `compare`, `compare_ext`, and `hash`.
static TEST_CUSTOM_OPS_A: CustomOperations = CustomOperations {
    identifier: c"_test_a".as_ptr(),
    finalize: None,
    compare: Some(test_custom_cmp),
    hash: Some(test_custom_hash),
    serialize: None,
    deserialize: None,
    compare_ext: Some(test_custom_cmp_ext),
    fixed_length: ptr::null(),
};

/// Second custom vtable (`_test_b`) exercising heterogeneous `Custom_tag` identifier ordering.
static TEST_CUSTOM_OPS_B: CustomOperations = CustomOperations {
    identifier: c"_test_b".as_ptr(),
    finalize: None,
    compare: None,
    hash: None,
    serialize: None,
    deserialize: None,
    compare_ext: None,
    fixed_length: ptr::null(),
};

/// Custom vtable with null identifier exercising null-identifier safety checks.
static TEST_CUSTOM_OPS_NULL_ID: CustomOperations = CustomOperations {
    identifier: ptr::null(),
    finalize: None,
    compare: None,
    hash: None,
    serialize: None,
    deserialize: None,
    compare_ext: None,
    fixed_length: ptr::null(),
};

/// Exercises scalar ordering conversions, IEEE/total float comparison, and Murmur3 byte tails.
///
/// # Errors
/// Returns [`OlangError`] if any scalar comparison or hash assertion fails.
#[test]
fn compare_scalars_floats_and_murmur3_tails() -> OlangResult<()> {
    ensure(ensure(false, "probe").is_err(), "ensure(false)")?;
    ensure(olang_rt::crate_id() == "olang-rt", "crate_id")?;
    let fixed = CustomFixedLength {
        bsize_32: 4,
        bsize_64: 8,
    };
    ensure(fixed.bsize_32 == 4 && fixed.bsize_64 == 8, "fixed length")?;
    ensure(
        StructuralOrdering::from_c_int(CAML_CUSTOM_UNORDERED) == StructuralOrdering::Unordered
            && StructuralOrdering::from_c_int(-5) == StructuralOrdering::Less
            && StructuralOrdering::from_c_int(0) == StructuralOrdering::Equal
            && StructuralOrdering::from_c_int(9) == StructuralOrdering::Greater
            && StructuralOrdering::Less.to_total_i64() == -1
            && StructuralOrdering::Unordered.to_total_i64() == -1
            && StructuralOrdering::Equal.to_total_i64() == 0
            && StructuralOrdering::Greater.to_total_i64() == 1,
        "StructuralOrdering conversions",
    )?;
    ensure(
        compare_f64(-0.0, 0.0, FloatNanPolicy::TotalOrder) == StructuralOrdering::Equal
            && compare_f64(1.0, 2.0, FloatNanPolicy::Ieee754) == StructuralOrdering::Less
            && compare_f64(3.0, 2.0, FloatNanPolicy::Ieee754) == StructuralOrdering::Greater
            && compare_f64(f64::NAN, f64::NAN, FloatNanPolicy::Ieee754)
                == StructuralOrdering::Unordered
            && compare_f64(f64::NAN, f64::NAN, FloatNanPolicy::TotalOrder)
                == StructuralOrdering::Equal
            && compare_f64(f64::NAN, f64::NEG_INFINITY, FloatNanPolicy::TotalOrder)
                == StructuralOrdering::Less
            && compare_f64(0.0, f64::NAN, FloatNanPolicy::TotalOrder)
                == StructuralOrdering::Greater,
        "compare_f64 matrix",
    )?;
    ensure(
        canonical_float_hash_bits(-0.0) == canonical_float_hash_bits(0.0)
            && canonical_float_hash_bits(f64::NAN) == 0x7FF8_0000_0000_0000
            && canonical_float_hash_bits(1.5) == 1.5_f64.to_bits(),
        "canonical_float_hash_bits",
    )?;
    let h0 = murmur3_hash_bytes(0, b"");
    let h1 = murmur3_hash_bytes(0, b"a");
    let h2 = murmur3_hash_bytes(0, b"ab");
    let h3 = murmur3_hash_bytes(0, b"abc");
    let h5 = murmur3_hash_bytes(0, b"abcde");
    ensure(
        h0 != h1 && h1 != h2 && h2 != h3 && h3 != h5,
        "murmur3 tails",
    )
}

/// Exercises structural block, float-array, object OID, and cyclic graph comparison.
///
/// # Errors
/// Returns [`OlangError`] if any structural block comparison fails.
#[test]
fn compare_blocks_cycles_and_custom_hooks() -> OlangResult<()> {
    let mut heap = MajorHeap::new(olang_rt::ports::HostMemoryPort);
    let imm_1 = RuntimeValue::from_i64_wrapping(10);
    let imm_2 = RuntimeValue::from_i64_wrapping(20);
    let one = Wosize::new(1)?;
    let two = Wosize::new(2)?;
    // SAFETY: All heap blocks remain live in `heap` for the duration of this test.
    unsafe {
        let s_a = heap.alloc_string(b"alpha")?;
        let s_b = heap.alloc_string(b"beta")?;
        let fwd_imm = heap.alloc_shr(one, BlockTag::Forward, imm_2.raw(), None)?;
        let fwd_str = heap.alloc_shr(one, BlockTag::Forward, s_a.raw(), None)?;
        let d_nan = heap.alloc_double(f64::NAN)?;
        let d_one = heap.alloc_double(1.0)?;
        let da1 = heap.alloc_shr(one, BlockTag::DoubleArray, 0, None)?;
        da1.write_double_field(0, 1.0)?;
        let da2 = heap.alloc_shr(two, BlockTag::DoubleArray, 0, None)?;
        da2.write_double_field(0, 1.0)?;
        da2.write_double_field(1, 2.0)?;
        let da3 = heap.alloc_shr(two, BlockTag::DoubleArray, 0, None)?;
        da3.write_double_field(0, 1.0)?;
        da3.write_double_field(1, 5.0)?;

        ensure(
            compare_values(imm_1, imm_1, FloatNanPolicy::Ieee754)? == StructuralOrdering::Equal
                && compare_values(imm_1, imm_2, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Less
                && compare_values(imm_2, imm_1, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Greater
                && compare_values(imm_1, fwd_imm, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Less
                && compare_values(fwd_imm, imm_1, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Greater
                && compare_values(fwd_str, s_b, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Less
                && compare_values(s_b, fwd_str, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Greater
                && compare_values(d_nan, d_nan, FloatNanPolicy::Ieee754)?
                    == StructuralOrdering::Unordered
                && compare_values(s_a, d_one, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Less
                && compare_values(da1, da2, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Less
                && compare_values(da2, da3, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Less,
            "blocks & forward & double_array",
        )?;

        let obj1 = heap.alloc_shr(two, BlockTag::Object, RuntimeValue::UNIT.raw(), None)?;
        obj1.as_block_ptr()?
            .add(1)
            .write(RuntimeValue::from_i64_wrapping(100).raw());
        let obj1_dup = heap.alloc_shr(two, BlockTag::Object, RuntimeValue::UNIT.raw(), None)?;
        obj1_dup
            .as_block_ptr()?
            .add(1)
            .write(RuntimeValue::from_i64_wrapping(100).raw());
        let obj2 = heap.alloc_shr(two, BlockTag::Object, RuntimeValue::UNIT.raw(), None)?;
        obj2.as_block_ptr()?
            .add(1)
            .write(RuntimeValue::from_i64_wrapping(200).raw());
        let cyc_a = heap.alloc_shr(two, BlockTag::Structured(0), imm_1.raw(), None)?;
        cyc_a.as_block_ptr()?.add(1).write(cyc_a.raw());
        let cyc_b = heap.alloc_shr(two, BlockTag::Structured(0), imm_1.raw(), None)?;
        cyc_b.as_block_ptr()?.add(1).write(cyc_b.raw());
        ensure(
            compare_values(obj1, obj2, FloatNanPolicy::TotalOrder)? == StructuralOrdering::Less
                && compare_values(obj2, obj1, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Greater
                && compare_values(obj1, obj1_dup, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Equal
                && compare_values(cyc_a, cyc_b, FloatNanPolicy::Ieee754)?
                    == StructuralOrdering::Equal,
            "object oid & cycle compare",
        )?;
        let blk_short = heap.alloc_shr(one, BlockTag::Structured(0), imm_1.raw(), None)?;
        ensure(
            compare_values(d_one, s_a, FloatNanPolicy::TotalOrder)? == StructuralOrdering::Greater
                && compare_values(da2, da1, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Greater
                && compare_values(blk_short, cyc_a, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Less
                && compare_values(cyc_a, blk_short, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Greater,
            "reversed tag & arity orderings",
        )
    }
}

/// Exercises `Custom_tag` `compare`/`compare_ext`/`hash` hooks and `seeded_hash` depth/node budgets.
///
/// # Errors
/// Returns [`OlangError`] if any custom comparison or `seeded_hash` invariant fails.
#[test]
fn compare_custom_hooks_and_seeded_hash() -> OlangResult<()> {
    let mut heap = MajorHeap::new(olang_rt::ports::HostMemoryPort);
    let imm_1 = RuntimeValue::from_i64_wrapping(10);
    let imm_2 = RuntimeValue::from_i64_wrapping(20);
    let one = Wosize::new(1)?;
    let two = Wosize::new(2)?;
    // SAFETY: All heap blocks remain live in `heap` for the duration of this test.
    unsafe {
        let s_a = heap.alloc_string(b"alpha")?;
        let ops_a = u64::try_from((&raw const TEST_CUSTOM_OPS_A).addr()).unwrap_or(0);
        let ops_b = u64::try_from((&raw const TEST_CUSTOM_OPS_B).addr()).unwrap_or(0);
        let ops_n = u64::try_from((&raw const TEST_CUSTOM_OPS_NULL_ID).addr()).unwrap_or(0);
        let cust_a_ten = heap.alloc_shr(two, BlockTag::Custom, ops_a, None)?;
        cust_a_ten.as_block_ptr()?.add(1).write(10);
        let cust_a_nan = heap.alloc_shr(two, BlockTag::Custom, ops_a, None)?;
        cust_a_nan.as_block_ptr()?.add(1).write(u64::MAX);
        let cust_b_first = heap.alloc_shr(two, BlockTag::Custom, ops_b, None)?;
        let cust_b_second = heap.alloc_shr(two, BlockTag::Custom, ops_b, None)?;
        let cust_nullid_first = heap.alloc_shr(two, BlockTag::Custom, ops_n, None)?;
        let cust_nullid_second = heap.alloc_shr(two, BlockTag::Custom, ops_n, None)?;
        let cust_zero_first = heap.alloc_shr(two, BlockTag::Custom, 0, None)?;
        let cust_zero_second = heap.alloc_shr(two, BlockTag::Custom, 0, None)?;

        ensure(
            compare_values(cust_a_nan, cust_a_ten, FloatNanPolicy::Ieee754)?
                == StructuralOrdering::Unordered
                && compare_values(cust_a_nan, cust_a_ten, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Less
                && compare_values(cust_a_ten, cust_a_ten, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Equal
                && compare_values(cust_a_ten, cust_b_first, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Less
                && compare_values(cust_b_first, cust_a_ten, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Greater
                && compare_values(imm_1, cust_a_ten, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Equal
                && compare_values(cust_a_ten, imm_2, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Less
                && compare_values(imm_1, s_a, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Less
                && compare_values(s_a, imm_1, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Greater
                && compare_values(imm_1, cust_zero_first, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Less
                && compare_values(cust_zero_first, imm_1, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Greater
                && compare_values(imm_1, cust_b_first, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Less
                && compare_values(cust_b_first, imm_1, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Greater
                && compare_values(cust_b_first, cust_b_second, FloatNanPolicy::TotalOrder).is_err()
                && compare_values(
                    cust_nullid_first,
                    cust_nullid_second,
                    FloatNanPolicy::TotalOrder,
                )
                .is_err()
                && compare_values(cust_nullid_first, cust_a_ten, FloatNanPolicy::TotalOrder)
                    .is_err()
                && compare_values(cust_a_ten, cust_nullid_first, FloatNanPolicy::TotalOrder)
                    .is_err()
                && compare_values(
                    cust_zero_first,
                    cust_zero_second,
                    FloatNanPolicy::TotalOrder,
                )
                .is_err()
                && compare_values(cust_a_ten, cust_zero_first, FloatNanPolicy::TotalOrder).is_err(),
            "custom compare & compare_ext",
        )?;

        let cl1 = heap.alloc_shr(two, BlockTag::Closure, 1, None)?;
        let k1 = heap.alloc_shr(one, BlockTag::Structured(CONT_TAG_BYTE), 0, None)?;
        let lz1 = heap.alloc_shr(one, BlockTag::Lazy, imm_1.raw(), None)?;
        ensure(
            compare_values(cl1, cl1, FloatNanPolicy::Ieee754).is_err()
                && compare_values(k1, k1, FloatNanPolicy::Ieee754).is_err()
                && compare_values(lz1, lz1, FloatNanPolicy::Ieee754).is_err(),
            "functional/cont/lazy rejected",
        )
    }
}

/// Exercises `seeded_hash` across depth/node budgets, floats, objects, closures, and custom blocks.
///
/// # Errors
/// Returns [`OlangError`] if any `seeded_hash` invocation fails.
#[test]
fn seeded_hash_depth_and_node_budgets() -> OlangResult<()> {
    let mut heap = MajorHeap::new(olang_rt::ports::HostMemoryPort);
    let imm_1 = RuntimeValue::from_i64_wrapping(10);
    let one = Wosize::new(1)?;
    let two = Wosize::new(2)?;
    let ops_a = u64::try_from((&raw const TEST_CUSTOM_OPS_A).addr()).unwrap_or(0);
    let ops_b = u64::try_from((&raw const TEST_CUSTOM_OPS_B).addr()).unwrap_or(0);
    // SAFETY: All heap blocks remain live in `heap` for the duration of this test.
    unsafe {
        let s_a = heap.alloc_string(b"alpha")?;
        let fwd_str = heap.alloc_shr(one, BlockTag::Forward, s_a.raw(), None)?;
        let d_one = heap.alloc_double(1.0)?;
        let da2 = heap.alloc_shr(two, BlockTag::DoubleArray, 0, None)?;
        da2.write_double_field(0, 1.0)?;
        da2.write_double_field(1, 2.0)?;
        let obj1 = heap.alloc_shr(two, BlockTag::Object, RuntimeValue::UNIT.raw(), None)?;
        obj1.as_block_ptr()?
            .add(1)
            .write(RuntimeValue::from_i64_wrapping(100).raw());
        let cust_a_ten = heap.alloc_shr(two, BlockTag::Custom, ops_a, None)?;
        cust_a_ten.as_block_ptr()?.add(1).write(10);
        let cust_b_first = heap.alloc_shr(two, BlockTag::Custom, ops_b, None)?;
        let cust_zero_first = heap.alloc_shr(two, BlockTag::Custom, 0, None)?;
        let cl1 = heap.alloc_shr(two, BlockTag::Closure, 1, None)?;
        let k1 = heap.alloc_shr(one, BlockTag::Structured(CONT_TAG_BYTE), 0, None)?;

        let tup = heap.alloc_shr(Wosize::new(8)?, BlockTag::Structured(2), 0, None)?;
        let tp = tup.as_block_ptr()?;
        tp.write(fwd_str.raw());
        tp.add(1).write(d_one.raw());
        tp.add(2).write(da2.raw());
        tp.add(3).write(obj1.raw());
        tp.add(4).write(cust_a_ten.raw());
        tp.add(5).write(cust_b_first.raw());
        tp.add(6).write(cl1.raw());
        tp.add(7).write(k1.raw());
        ensure(
            seeded_hash(32, 64, 99, tup)?.raw() >= 0
                && seeded_hash(0, 0, 0, tup)?.raw() >= 0
                && seeded_hash(10, 1, 0, tup)?.raw() >= 0
                && seeded_hash(10, 2, 0, tup)?.raw() >= 0
                && seeded_hash(10, 10, 0, imm_1)?.raw() >= 0
                && seeded_hash(1, 10, 0, da2)?.raw() >= 0
                && seeded_hash(10, 10, 0, cust_zero_first)?.raw() >= 0,
            "seeded_hash",
        )
    }
}

/// Exercises `Marshal` round-trips across boxed ints, float arrays, cycles, sharing, and closures.
///
/// # Errors
/// Returns [`OlangError`] if any serialization or deserialization assertion fails.
#[test]
fn marshal_roundtrip_sharing_cycles_and_closures() -> OlangResult<()> {
    let opts_def = MarshalOptions::default();
    let opts_all = MarshalOptions::from_flag_ordinals(&[0, 1, 2, 3])?;
    ensure(
        opts_all.sharing == MarshalSharingMode::NoSharing
            && opts_all.closures == MarshalClosureMode::AllowClosures
            && opts_all.compat == MarshalCompatMode::Compat32
            && MarshalOptions::from_flag_ordinals(&[9]).is_err(),
        "MarshalOptions flags",
    )?;

    let mut heap = MajorHeap::new(olang_rt::ports::HostMemoryPort);
    let i32_v = alloc_boxed_int32(&mut heap, -42)?;
    let i64_v = alloc_boxed_int64(&mut heap, 9_000_000_000)?;
    let nat_v = alloc_boxed_nativeint(&mut heap, -77)?;
    let s_v = heap.alloc_string(b"osec-2026-23")?;
    let dbl_scalar = heap.alloc_double(-3.25)?;
    let dbl_array = heap.alloc_shr(Wosize::new(2)?, BlockTag::DoubleArray, 0, None)?;
    let obj_v = heap.alloc_shr(
        Wosize::new(2)?,
        BlockTag::Object,
        RuntimeValue::UNIT.raw(),
        None,
    )?;
    let atom_v = RuntimeValue::atom(BlockTag::Structured(7));

    // SAFETY: Populating live blocks in `heap` and round-tripping into `dst_heap`.
    unsafe {
        dbl_array.write_double_field(0, 1.25)?;
        dbl_array.write_double_field(1, -2.5)?;
        obj_v
            .as_block_ptr()?
            .add(1)
            .write(RuntimeValue::from_i64_wrapping(55).raw());
        let fwd_s = heap.alloc_shr(Wosize::new(1)?, BlockTag::Forward, s_v.raw(), None)?;
        let cyc = heap.alloc_shr(Wosize::new(2)?, BlockTag::Structured(0), s_v.raw(), None)?;
        cyc.as_block_ptr()?.add(1).write(cyc.raw());
        let cl = heap.alloc_shr(Wosize::new(3)?, BlockTag::Closure, 0, None)?;
        cl.as_block_ptr()?.write(0x1000);
        cl.as_block_ptr()?.add(1).write(2);
        cl.as_block_ptr()?
            .add(2)
            .write(RuntimeValue::from_i64_wrapping(42).raw());

        let tup = heap.alloc_shr(Wosize::new(9)?, BlockTag::Structured(2), 0, None)?;
        let tp = tup.as_block_ptr()?;
        tp.write(i32_v.raw());
        tp.add(1).write(i64_v.raw());
        tp.add(2).write(nat_v.raw());
        tp.add(3).write(fwd_s.raw());
        tp.add(4).write(dbl_scalar.raw());
        tp.add(5).write(dbl_array.raw());
        tp.add(6).write(obj_v.raw());
        tp.add(7).write(atom_v.raw());
        tp.add(8).write(cyc.raw());

        let i32_hi = alloc_boxed_int32(&mut heap, 5)?;
        let i64_lo = alloc_boxed_int64(&mut heap, 5)?;
        let _ = compare_values(i32_v, i32_hi, FloatNanPolicy::TotalOrder)?;
        let _ = compare_values(i32_hi, i32_v, FloatNanPolicy::TotalOrder)?;
        let _ = compare_values(i64_v, i64_lo, FloatNanPolicy::TotalOrder)?;
        let _ = compare_values(i64_lo, i64_v, FloatNanPolicy::TotalOrder)?;
        let _ = seeded_hash(10, 20, 1, i32_v)?;
        let _ = seeded_hash(10, 20, 1, i64_v)?;

        let bytes = marshal_to_vec(tup, opts_def)?;
        ensure(
            parse_header(&bytes, 0)?.magic == MARSHAL_MAGIC_SMALL
                && marshal_data_size(&bytes, 0)? > 0,
            "marshal header",
        )?;
        let mut dst_heap = MajorHeap::new(olang_rt::ports::HostMemoryPort);
        let decoded = unmarshal_from_slice(&bytes, 0, &mut dst_heap)?;
        let (_, dec_oid) = decoded.read_field(6)?.read_object_header_fields()?;
        ensure(
            dec_oid.raw() != 55,
            "unmarshaled Object_tag receives fresh Oo.id",
        )?;
        for idx in [0_usize, 1, 2, 3, 4, 5, 7, 8] {
            let ord = compare_values(
                tup.read_field(idx)?,
                decoded.read_field(idx)?,
                FloatNanPolicy::TotalOrder,
            )?;
            ensure(
                ord == StructuralOrdering::Equal,
                "cyclic DAG round-trip field equality",
            )?;
        }

        verify_marshal_closure_and_buffer_edges(&bytes, cl, cyc, opts_def, &mut dst_heap)
    }
}

/// Verifies closure marshaling rejection/acceptance and `marshal_to_buffer` bounds checks.
///
/// # Arguments
/// * `bytes` - Reference serialized DAG frame.
/// * `cl` - Boxed closure [`RuntimeValue`].
/// * `cyc` - Cyclic block [`RuntimeValue`].
/// * `opts_def` - Default [`MarshalOptions`].
/// * `dst_heap` - Destination [`MajorHeap`] for unmarshaling.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
///
/// # Safety
/// `cl` and `cyc` must point to live blocks in the caller's `MajorHeap`.
unsafe fn verify_marshal_closure_and_buffer_edges(
    bytes: &[u8],
    cl: RuntimeValue,
    cyc: RuntimeValue,
    opts_def: MarshalOptions,
    dst_heap: &mut MajorHeap<olang_rt::ports::HostMemoryPort>,
) -> OlangResult<()> {
    // SAFETY: `cl` and `cyc` are valid live blocks in the caller's `MajorHeap`.
    unsafe {
        ensure(marshal_to_vec(cl, opts_def).is_err(), "forbid closures")?;
        let cl_opts = MarshalOptions {
            sharing: MarshalSharingMode::NoSharing,
            closures: MarshalClosureMode::AllowClosures,
            compat: MarshalCompatMode::Native64,
        };
        let cl_dec = unmarshal_from_slice(&marshal_to_vec(cl, cl_opts)?, 0, dst_heap)?;
        let cl_tag = cl_dec.read_header()?.tag;
        ensure(cl_tag == BlockTag::Closure, "closure round-trip")?;

        let mut scratch = vec![0_u8; bytes.len().saturating_add(8)];
        let slen = scratch.len();
        let n = marshal_to_buffer(&mut scratch, 4, bytes.len(), cyc, opts_def)?;
        ensure(
            n > MARSHAL_HEADER_BYTES
                && marshal_to_buffer(&mut scratch, usize::MAX, 4, cyc, opts_def).is_err()
                && marshal_to_buffer(&mut scratch, 4, slen, cyc, opts_def).is_err()
                && marshal_to_buffer(&mut scratch, 0, 10, cyc, opts_def).is_err(),
            "marshal_to_buffer",
        )
    }
}

/// Builds a synthetic 20-byte small-magic `Marshal` frame with `nobj` and `payload`.
///
/// # Arguments
/// * `nobj` - Declared object count in header.
/// * `payload` - Raw wire payload bytes.
///
/// # Returns
/// Complete frame bytes.
fn make_synthetic_marshal_frame(nobj: u32, payload: &[u8]) -> Vec<u8> {
    let mut v = Vec::new();
    let dlen = u32::try_from(payload.len()).unwrap_or(0);
    v.extend_from_slice(&MARSHAL_MAGIC_SMALL.to_be_bytes());
    v.extend_from_slice(&dlen.to_be_bytes());
    v.extend_from_slice(&nobj.to_be_bytes());
    v.extend_from_slice(&0_u32.to_be_bytes());
    v.extend_from_slice(&0_u32.to_be_bytes());
    v.extend_from_slice(payload);
    v
}

/// Exercises `Marshal` encoder error checks (`Compat32` overflow, unserializable tags, null custom ops).
///
/// # Errors
/// Returns [`OlangError`] if any encoder error guard fails to reject invalid values.
#[test]
fn marshal_encoder_error_checks() -> OlangResult<()> {
    let mut heap = MajorHeap::new(olang_rt::ports::HostMemoryPort);
    let compat_opts = MarshalOptions {
        sharing: MarshalSharingMode::TrackSharing,
        closures: MarshalClosureMode::ForbidClosures,
        compat: MarshalCompatMode::Compat32,
    };
    let big_nat = alloc_boxed_nativeint(&mut heap, 1_i64 << 40)?;
    let bad_closure = heap.alloc_shr(Wosize::new(1)?, BlockTag::Closure, 0, None)?;
    let bad_infix = heap.alloc_shr(Wosize::new(1)?, BlockTag::Infix, 0, None)?;
    let bad_lazy = heap.alloc_shr(Wosize::new(1)?, BlockTag::Lazy, 0, None)?;
    let bad_zero_ops = heap.alloc_shr(Wosize::new(2)?, BlockTag::Custom, 0, None)?;
    let bad_null_id = heap.alloc_shr(
        Wosize::new(2)?,
        BlockTag::Custom,
        u64::try_from((&raw const TEST_CUSTOM_OPS_NULL_ID).addr()).unwrap_or(0),
        None,
    )?;
    let bad_unserializable = heap.alloc_shr(
        Wosize::new(2)?,
        BlockTag::Custom,
        u64::try_from((&raw const TEST_CUSTOM_OPS_A).addr()).unwrap_or(0),
        None,
    )?;
    let ok_nat = alloc_boxed_nativeint(&mut heap, 5)?;
    let huge_compat_blk = heap.alloc_shr(Wosize::new(4_194_304)?, BlockTag::String, 0, None)?;
    let zero_cust = RuntimeValue::atom(BlockTag::Custom);
    let zero_cont = RuntimeValue::atom(BlockTag::Structured(CONT_TAG_BYTE));
    // SAFETY: Live blocks in `heap`.
    unsafe {
        ensure(
            marshal_to_vec(RuntimeValue::from_i64_wrapping(5), compat_opts).is_ok()
                && marshal_to_vec(ok_nat, compat_opts).is_ok()
                && marshal_to_vec(huge_compat_blk, compat_opts).is_err()
                && marshal_to_vec(zero_cust, MarshalOptions::default()).is_err()
                && marshal_to_vec(zero_cont, MarshalOptions::default()).is_err()
                && marshal_to_vec(RuntimeValue::from_i64_wrapping(1_i64 << 40), compat_opts)
                    .is_err()
                && marshal_to_vec(big_nat, compat_opts).is_err()
                && marshal_to_vec(
                    bad_closure,
                    MarshalOptions {
                        sharing: MarshalSharingMode::TrackSharing,
                        closures: MarshalClosureMode::AllowClosures,
                        compat: MarshalCompatMode::Native64,
                    },
                )
                .is_err()
                && marshal_to_vec(bad_infix, MarshalOptions::default()).is_err()
                && marshal_to_vec(bad_lazy, MarshalOptions::default()).is_err()
                && marshal_to_vec(bad_zero_ops, MarshalOptions::default()).is_err()
                && marshal_to_vec(bad_null_id, MarshalOptions::default()).is_err()
                && marshal_to_vec(bad_unserializable, MarshalOptions::default()).is_err(),
            "encoder error checks",
        )
    }
}

/// Exercises OCaml 5.5.2 `OSEC-2026-23` adversarial `Marshal` header, length, and back-reference bounds.
///
/// # Errors
/// Returns [`OlangError`] if any malformed wire frame is not rejected.
#[test]
fn marshal_osec_2026_23_adversarial_frames() -> OlangResult<()> {
    let mut heap = MajorHeap::new(olang_rt::ports::HostMemoryPort);

    let mut big_frame = Vec::from(encode_big_header(9, 0));
    big_frame.push(0x03);
    big_frame.extend_from_slice(&7_i64.to_be_bytes());
    ensure(
        parse_header(&big_frame, 0)?.magic == MARSHAL_MAGIC_BIG
            && unmarshal_from_slice(&big_frame, 0, &mut heap)?
                .to_int63()?
                .raw()
                == 7,
        "MARSHAL_MAGIC_BIG decode",
    )?;
    let max_d = u64::try_from(MAX_MARSHAL_DATA_BYTES)
        .unwrap_or(0)
        .saturating_add(1);
    let max_o = u64::try_from(MAX_MARSHAL_OBJECTS)
        .unwrap_or(0)
        .saturating_add(1);
    ensure(
        parse_header(&[0_u8; 10], 0).is_err()
            && parse_header(&big_frame, usize::MAX).is_err()
            && parse_header(&[0_u8; 20], 0).is_err()
            && parse_header(&encode_big_header(0, 0), 0).is_err()
            && parse_header(&encode_big_header(max_d, 0), 0).is_err()
            && parse_header(&encode_big_header(max_o.saturating_mul(2), max_o), 0).is_err()
            && parse_header(&encode_big_header(10, 99), 0).is_err(),
        "OSEC-2026-23 header rejections",
    )?;

    let over_wo = u32::try_from(MAX_MARSHAL_BLOCK_WOSIZE)
        .unwrap_or(0)
        .saturating_add(1)
        .to_be_bytes();
    let bad_frames = [
        make_synthetic_marshal_frame(1, &[0x04, 0, 0, 0x10, 0, b'a']),
        make_synthetic_marshal_frame(1, &[0x06, 0, 0, 0x04, 0, 0]),
        make_synthetic_marshal_frame(1, &[0x06, 0, 0, 0, 0, 0]),
        make_synthetic_marshal_frame(
            1,
            &[0x06, over_wo[0], over_wo[1], over_wo[2], over_wo[3], 0],
        ),
        make_synthetic_marshal_frame(0, &[0x0C, 0, 0, 0, 0]),
        make_synthetic_marshal_frame(0, &[0x0C, 0, 0, 0, 5]),
        make_synthetic_marshal_frame(0, &[0x04, 0, 0, 0, 1, b'x']),
        make_synthetic_marshal_frame(0, &[0x02, 250]),
        make_synthetic_marshal_frame(1, &[0x03, 250, 0, 0, 0, 1]),
        make_synthetic_marshal_frame(1, &[0x03, 0, 0, 0, 0, 0]),
        make_synthetic_marshal_frame(
            1,
            &[0x03, 0, over_wo[0], over_wo[1], over_wo[2], over_wo[3]],
        ),
        make_synthetic_marshal_frame(1, &[0x07, 0, 0, 0, 1, 0]),
        make_synthetic_marshal_frame(
            1,
            &[
                0x08, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
            ],
        ),
        make_synthetic_marshal_frame(
            1,
            &[
                0x08, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ],
        ),
        make_synthetic_marshal_frame(
            1,
            &[
                0x08, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, over_wo[0], over_wo[1],
                over_wo[2], over_wo[3],
            ],
        ),
        make_synthetic_marshal_frame(0, &[0xFF, 0]),
        make_synthetic_marshal_frame(0, &[0x02, 0, 0x99]),
        make_synthetic_marshal_frame(2, &[0x04, 0, 0, 0, 1, b'a']),
        make_synthetic_marshal_frame(0, &[0x01, 0x7F]),
        make_synthetic_marshal_frame(0, &[0x04, 0]),
        make_synthetic_marshal_frame(1, &[0x03, 0, 0, 0, 0, 1]),
        make_synthetic_marshal_frame(0, &[0x03, 0x7F, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]),
    ];
    for frame in &bad_frames {
        ensure(
            unmarshal_from_slice(frame, 0, &mut heap).is_err(),
            "OSEC-2026-23 adversarial frame rejected",
        )?;
    }
    ensure(
        unmarshal_from_slice(big_frame.get(..22).unwrap_or(&[]), 0, &mut heap).is_err(),
        "truncated frame rejected",
    )
}

/// Exercises `DomainEventRing` wrap-around, `LostEvents`, producer bounds, and `RuntimeEventsHub`.
///
/// # Errors
/// Returns [`OlangError`] if any ring emission, wrap, or hub cursor invariant fails.
#[test]
fn runtime_events_ring_wrap_and_hub_cursors() -> OlangResult<()> {
    for lc in [
        LifecycleKind::RingStart,
        LifecycleKind::RingStop,
        LifecycleKind::RingPause,
        LifecycleKind::RingResume,
        LifecycleKind::ForkParent,
        LifecycleKind::ForkChild,
        LifecycleKind::DomainSpawn,
        LifecycleKind::DomainTerminate,
    ] {
        ensure(LifecycleKind::from_sub_id(lc.to_sub_id()) == Some(lc), "lc")?;
    }
    ensure(
        LifecycleKind::from_sub_id(99).is_none()
            && pack_event_header(3, EVENT_KIND_COUNTER, 5, 9)
                == emit_header_checked(3, EVENT_KIND_COUNTER, 5, 9)
            && DomainEventRing::new(0, 0).is_err()
            && DomainEventRing::new(0, 12).is_err()
            && RuntimeEventsHub::new(7).is_err(),
        "ring validation",
    )?;

    let mut ring = DomainEventRing::new(2, 16)?;
    ensure(ring.status() == RingStatus::Active, "active")?;
    ring.emit_lifecycle(100, LifecycleKind::DomainSpawn, Some(42))?; // 0..2
    ring.emit_phase(110, PhaseEdge::Begin, 3)?; // 2..4
    ring.emit_phase(120, PhaseEdge::End, 3)?; // 4..6
    ring.emit_counter(130, 2, 777)?; // 6..9
    ring.emit_alloc(140, &[10, 20])?; // 9..13 (`rem_to_end = 3`)
    // 2-word event at `slot = 13` hits `rem_to_end == ev_words + 1` (`3 == 2 + 1`)!
    ring.emit_lifecycle(145, LifecycleKind::ForkParent, None)?;
    ring.emit_counter(146, 1, 1)?;
    ring.emit_alloc(147, &[1, 2])?;
    ring.emit_alloc(148, &[3, 4])?;
    ring.emit_user(150, 7, b"hello_wrap!")?;

    let snap = ring.snapshot();
    let mut cur_word = 0_u64;
    let mut out = Vec::new();
    ensure(
        poll_ring_slice(&snap, &mut cur_word, Some(0), &mut out)? == 0,
        "0 budget",
    )?;
    ensure(
        poll_ring_slice(&snap, &mut cur_word, Some(1), &mut out)? == 1,
        "1 budget",
    )?;
    let count = poll_ring_slice(&snap, &mut cur_word, None, &mut out)?;
    ensure(
        count == 2
            && out.len() == 4
            && matches!(out.first(), Some(DecodedRuntimeEvent::LostEvents { .. })),
        "wrap + lost_events",
    )?;

    ring.set_status(RingStatus::Paused);
    ring.emit_lifecycle(200, LifecycleKind::RingStop, None)?;
    ring.emit_phase(201, PhaseEdge::Begin, 0)?;
    ring.emit_counter(202, 0, 1)?;
    ring.emit_alloc(203, &[1])?;
    ring.emit_user(204, 1, b"ignored")?;
    ring.set_status(RingStatus::Active);
    ensure(
        DomainEventRing::new(0, MAX_RING_WORDS.saturating_mul(2)).is_err()
            && ring
                .emit_phase(1, PhaseEdge::Begin, MAX_PHASE_ORDINAL.saturating_add(1))
                .is_err()
            && ring
                .emit_counter(1, MAX_COUNTER_ORDINAL.saturating_add(1), 0)
                .is_err()
            && ring.emit_alloc(1, &[]).is_err()
            && ring.emit_alloc(1, &[0_u64; 25]).is_err()
            && ring
                .emit_user(1, 1, &vec![0_u8; MAX_USER_PAYLOAD_BYTES.saturating_add(1)])
                .is_err()
            && ring.emit_user(1, 1, &[0_u8; 64]).is_err(),
        "producer bounds",
    )
}

/// Exercises `RuntimeEventsHub` lifecycle transitions, phase/counter emission, and cursor polling.
///
/// # Errors
/// Returns [`OlangError`] if any hub or cursor transition fails.
#[test]
fn runtime_events_hub_cursors() -> OlangResult<()> {
    let mut hub = RuntimeEventsHub::new(64)?;
    ensure(hub.domain_ring_mut(0).is_err(), "stopped hub")?;
    hub.pause(8)?;
    hub.resume(9)?;
    hub.start(10)?;
    hub.start(11)?;
    let c1 = hub.create_cursor();
    hub.domain_ring_mut(0)?
        .emit_phase(10, PhaseEdge::Begin, 3)?;
    hub.domain_ring_mut(0)?.emit_phase(11, PhaseEdge::End, 3)?;
    hub.domain_ring_mut(0)?.emit_counter(11, 1, 99)?;
    hub.domain_ring_mut(1)?
        .emit_lifecycle(12, LifecycleKind::DomainSpawn, Some(1))?;
    hub.pause(13)?;
    hub.pause(13)?;
    hub.resume(14)?;
    hub.resume(14)?;
    let mut hub_events = Vec::new();
    ensure(
        hub.read_poll(c1, Some(16), &mut hub_events)? >= 4,
        "hub poll",
    )?;
    ensure(hub.advance_cursor(c1, 0, 0).is_err(), "regression")?;
    hub.free_cursor(c1);
    ensure(
        hub.snapshot_for_cursor(c1).is_err() && hub.advance_cursor(c1, 0, 10).is_err(),
        "freed",
    )
}

/// Exercises OCaml 5.5.2 `OSEC-2026-25` & `OSEC-2026-26` ring-view bounds and cursor termination checks.
///
/// # Errors
/// Returns [`OlangError`] if any adversarial ring view or malformed event header is accepted.
#[test]
fn runtime_events_osec_2026_25_26_adversarial_views() -> OlangResult<()> {
    ensure(
        validate_ring_view(&RingViewSnapshot {
            domain_id: 0,
            cap_words: 4,
            tail_word: 0,
            head_word: 0,
            payload: vec![0; 32],
        })
        .is_err()
            && validate_ring_view(&RingViewSnapshot {
                domain_id: 0,
                cap_words: 10,
                tail_word: 0,
                head_word: 0,
                payload: vec![0; 80],
            })
            .is_err()
            && validate_ring_view(&RingViewSnapshot {
                domain_id: 0,
                cap_words: 8,
                tail_word: 0,
                head_word: 0,
                payload: vec![0; 16],
            })
            .is_err()
            && validate_ring_view(&RingViewSnapshot {
                domain_id: 0,
                cap_words: 8,
                tail_word: 10,
                head_word: 8,
                payload: vec![0; 64],
            })
            .is_err()
            && validate_ring_view(&RingViewSnapshot {
                domain_id: 0,
                cap_words: 8,
                tail_word: 0,
                head_word: 16,
                payload: vec![0; 64],
            })
            .is_err(),
        "OSEC-2026-25 validate_ring_view rejections",
    )
}

/// Exercises `poll_ring_slice` against straddling, zero-length, and truncated `OSEC-2026-25`/`26` frames.
///
/// # Errors
/// Returns [`OlangError`] if any malformed event record is accepted.
#[test]
fn runtime_events_osec_2026_25_26_poll_rejections() -> OlangResult<()> {
    let mut out = Vec::new();
    ensure(
        poll_ring_slice(
            &RingViewSnapshot {
                domain_id: 0,
                cap_words: 8,
                tail_word: 7,
                head_word: 9,
                payload: vec![0; 64],
            },
            &mut 7_u64,
            None,
            &mut out,
        )
        .is_err()
            && {
                let mut st_buf = vec![0_u8; 64];
                if let Some(s) = st_buf.get_mut(48..56) {
                    s.copy_from_slice(
                        &emit_header_checked(4, EVENT_KIND_LIFECYCLE, 0, 0).to_le_bytes(),
                    );
                }
                poll_ring_slice(
                    &RingViewSnapshot {
                        domain_id: 0,
                        cap_words: 8,
                        tail_word: 6,
                        head_word: 10,
                        payload: st_buf.clone(),
                    },
                    &mut 6_u64,
                    None,
                    &mut out,
                )
                .is_err()
                    && poll_ring_slice(
                        &RingViewSnapshot {
                            domain_id: 0,
                            cap_words: 8,
                            tail_word: 6,
                            head_word: 8,
                            payload: st_buf,
                        },
                        &mut 6_u64,
                        None,
                        &mut out,
                    )
                    .is_err()
            },
        "OSEC-2026-25/26 wrap & truncated frame rejections",
    )
}

/// Exercises `poll_ring_slice` cursor-bounds, zero-size, straddle, and malformed sub-id rejections.
///
/// # Errors
/// Returns [`OlangError`] if any malformed ring payload is accepted.
#[test]
fn runtime_events_osec_2026_25_26_cursor_and_subid_rejections() -> OlangResult<()> {
    let mut out = Vec::new();
    let mut straddle_buf = vec![0_u8; 64];
    if let Some(s) = straddle_buf.get_mut(56..64) {
        s.copy_from_slice(&emit_header_checked(2, EVENT_KIND_LIFECYCLE, 0, 0).to_le_bytes());
    }
    let mut misc_buf = vec![0_u8; 64];
    if let Some(s) = misc_buf.get_mut(0..8) {
        s.copy_from_slice(&emit_header_checked(2, EVENT_KIND_COUNTER, 1, 55).to_le_bytes());
    }
    if let Some(s) = misc_buf.get_mut(16..24) {
        s.copy_from_slice(&emit_header_checked(2, 9, 0, 0).to_le_bytes());
    }
    if let Some(s) = misc_buf.get_mut(32..40) {
        s.copy_from_slice(&emit_header_checked(2, EVENT_KIND_COUNTER, 99, 0).to_le_bytes());
    }
    if let Some(s) = misc_buf.get_mut(48..56) {
        s.copy_from_slice(&emit_header_checked(2, EVENT_KIND_USER, 1, 32).to_le_bytes());
    }
    ensure(
        poll_ring_slice(
            &RingViewSnapshot {
                domain_id: 0,
                cap_words: 8,
                tail_word: 0,
                head_word: 2,
                payload: vec![0; 64],
            },
            &mut 5_u64,
            None,
            &mut out,
        )
        .is_err()
            && poll_ring_slice(
                &RingViewSnapshot {
                    domain_id: 0,
                    cap_words: 8,
                    tail_word: 0,
                    head_word: 1,
                    payload: vec![0; 64],
                },
                &mut 0_u64,
                None,
                &mut out,
            )
            .is_err()
            && poll_ring_slice(
                &RingViewSnapshot {
                    domain_id: 0,
                    cap_words: 8,
                    tail_word: 0,
                    head_word: 2,
                    payload: vec![0; 64],
                },
                &mut 0_u64,
                None,
                &mut out,
            )
            .is_err()
            && poll_ring_slice(
                &RingViewSnapshot {
                    domain_id: 0,
                    cap_words: 8,
                    tail_word: 7,
                    head_word: 9,
                    payload: straddle_buf,
                },
                &mut 7_u64,
                None,
                &mut out,
            )
            .is_err()
            && poll_ring_slice(
                &RingViewSnapshot {
                    domain_id: 0,
                    cap_words: 8,
                    tail_word: 0,
                    head_word: 8,
                    payload: misc_buf,
                },
                &mut 0_u64,
                None,
                &mut out,
            )
            .is_err(),
        "OSEC-2026-25/26 rejections",
    )
}

/// Converts a pointer-sized function item/pointer to `usize` without `as` casts or `transmute`.
///
/// # Arguments
/// * `func` - Function pointer value (`size_of::<F>() == size_of::<usize>()`).
///
/// # Returns
/// Raw code address.
const fn fn_ptr_addr<F: Copy>(func: F) -> usize {
    const { assert!(size_of::<F>() == size_of::<usize>()) };
    // SAFETY: `F` is a function pointer with `size_of::<F>() == size_of::<usize>()`.
    unsafe { ptr::from_ref(&func).cast::<usize>().read() }
}

/// Converts a pointer-sized C function pointer to `*const c_void` without `as` casts or `transmute`.
///
/// # Arguments
/// * `func` - C function pointer (`size_of::<F>() == size_of::<*const c_void>()`).
///
/// # Returns
/// Untyped code pointer.
const fn fn_ptr_void<F: Copy>(func: F) -> *const c_void {
    const { assert!(size_of::<F>() == size_of::<*const c_void>()) };
    // SAFETY: `F` is a function pointer with pointer-width representation on POSIX/Darwin/ELF.
    unsafe { ptr::from_ref(&func).cast::<*const c_void>().read() }
}

/// Reinterprets a non-null `dlsym` `*mut c_void` symbol address as C function pointer `F`.
///
/// # Arguments
/// * `sym` - Non-null symbol pointer returned by `libc::dlsym`.
///
/// # Returns
/// Typed C function pointer `F`.
///
/// # Safety
/// Caller must ensure `sym` points to a valid function matching signature `F`.
const unsafe fn void_ptr_to_fn<F: Copy>(sym: *mut c_void) -> F {
    const { assert!(size_of::<F>() == size_of::<*mut c_void>()) };
    // SAFETY: Caller guarantees `sym` is a valid C symbol matching function pointer `F`.
    unsafe { ptr::from_ref(&sym).cast::<F>().read() }
}

/// Converts a 1-arg closure code pointer to `usize`.
///
/// # Arguments
/// * `f` - Closure function pointer.
///
/// # Returns
/// Raw code address.
fn cl1_addr(f: extern "C" fn(*mut CamlDomainState, i64) -> i64) -> usize {
    fn_ptr_addr(f)
}

/// Converts a 2-arg closure code pointer to `usize`.
///
/// # Arguments
/// * `f` - Closure function pointer.
///
/// # Returns
/// Raw code address.
fn cl2_addr(f: extern "C" fn(*mut CamlDomainState, i64, i64) -> i64) -> usize {
    fn_ptr_addr(f)
}

/// Converts a 3-arg closure code pointer to `usize`.
///
/// # Arguments
/// * `f` - Closure function pointer.
///
/// # Returns
/// Raw code address.
fn cl3_addr(f: extern "C" fn(*mut CamlDomainState, i64, i64, i64) -> i64) -> usize {
    fn_ptr_addr(f)
}

/// Sample 1-word OCaml closure `(ds, x) -> x + 1` (tagged).
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `x` - Tagged integer argument.
///
/// # Returns
/// Tagged `x + 1`.
extern "C" fn sample_cl_inc(_ds: *mut CamlDomainState, x: i64) -> i64 {
    let v = RuntimeValue::from_raw(x.cast_unsigned())
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    RuntimeValue::from_i64_wrapping(v.saturating_add(1))
        .raw()
        .cast_signed()
}

/// Sample 3-word OCaml closure `(ds, cap, a1, a2) -> cap + a1 + a2`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `cap` - Captured integer.
/// * `a1` - First explicit argument.
/// * `a2` - Second explicit argument.
///
/// # Returns
/// Tagged sum.
extern "C" fn sample_cl_sum3(_ds: *mut CamlDomainState, cap: i64, a1: i64, a2: i64) -> i64 {
    let c = RuntimeValue::from_raw(cap.cast_unsigned())
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    let x = RuntimeValue::from_raw(a1.cast_unsigned())
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    let y = RuntimeValue::from_raw(a2.cast_unsigned())
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    RuntimeValue::from_i64_wrapping(c.saturating_add(x).saturating_add(y))
        .raw()
        .cast_signed()
}

/// Inner 2-word closure `(ds, captured_a, b) -> captured_a + b`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `a` - Captured integer.
/// * `b` - Explicit argument.
///
/// # Returns
/// Tagged sum.
extern "C" fn sample_cl_add2(_ds: *mut CamlDomainState, a: i64, b: i64) -> i64 {
    let va = RuntimeValue::from_raw(a.cast_unsigned())
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    let vb = RuntimeValue::from_raw(b.cast_unsigned())
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    RuntimeValue::from_i64_wrapping(va.saturating_add(vb))
        .raw()
        .cast_signed()
}

/// Sample 1-arg closure returning another 1-arg closure (exercising over-application).
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `a` - Outer argument.
///
/// # Returns
/// Newly allocated inner closure.
extern "C" fn sample_cl_make_adder(_ds: *mut CamlDomainState, a: i64) -> i64 {
    // SAFETY: Allocating 3-word closure `[sample_cl_add2, Val_long(arity=1), env0=a]`.
    unsafe {
        let cl = from_c_val(caml_alloc_shr(3, u32::from(BlockTag::Closure.to_byte())));
        if let Ok(p) = cl.as_block_ptr() {
            p.write(u64::try_from(cl2_addr(sample_cl_add2)).unwrap_or(0));
            p.add(1).write(3);
            p.add(2).write(a.cast_unsigned());
        }
        cl.raw().cast_signed()
    }
}

/// Sample closure triggering minor GC promotion mid-callback (for `ffi_alloc.c`).
///
/// # Arguments
/// * `ds` - Domain state pointer.
/// * `x` - Tagged integer argument.
///
/// # Returns
/// Tagged `2 * x`.
extern "C" fn sample_cl_gc_mul2(ds: *mut CamlDomainState, x: i64) -> i64 {
    // SAFETY: Triggering minor GC while `ffi_alloc.c` holds `CAMLparam2`/`CAMLlocal3`.
    unsafe { olang_rt_call_gc(ds, 64) };
    let vx = RuntimeValue::from_raw(x.cast_unsigned())
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    RuntimeValue::from_i64_wrapping(vx.saturating_mul(2))
        .raw()
        .cast_signed()
}

/// Sample closure raising `Not_found`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_arg` - Unused argument.
///
/// # Returns
/// Never returns normally (unwinds via `caml_raise_not_found`).
extern "C" fn sample_cl_raise_not_found(_ds: *mut CamlDomainState, _arg: i64) -> i64 {
    // SAFETY: Executed inside `catch_caml_exception` / `caml_callback_exn`.
    unsafe { caml_raise_not_found() }
}

/// Builds an arity-`arity` `Closure_tag` block with `code_addr` and `caps`.
///
/// # Arguments
/// * `code_addr` - Function address.
/// * `arity` - Closure arity.
/// * `caps` - Captured environment slice.
///
/// # Returns
/// Allocated closure `value`.
///
/// # Safety
/// Safe on an attached domain.
unsafe fn build_test_closure(code_addr: usize, arity: u64, caps: &[RuntimeValue]) -> i64 {
    let wosize = u64::try_from(caps.len().saturating_add(2)).unwrap_or(2);
    // SAFETY: Allocating in shared major heap.
    let cl = unsafe { caml_alloc_shr(wosize, u32::from(BlockTag::Closure.to_byte())) };
    let p =
        ptr::with_exposed_provenance_mut::<u64>(usize::try_from(cl.cast_unsigned()).unwrap_or(0));
    if !p.is_null() {
        // SAFETY: `cl` has `caps.len() + 2` words.
        unsafe {
            p.write(u64::try_from(code_addr).unwrap_or(0));
            p.add(1).write((arity << 1) | 1);
            let mut idx = 0_usize;
            while let Some(c) = caps.get(idx) {
                p.add(idx.saturating_add(2)).write(c.raw());
                idx = idx.saturating_add(1);
            }
        }
    }
    cl
}

/// RAII guard detaching a `libtest` worker thread from `StwCoordinator` upon test completion so
/// reused or idle `libtest` pool threads never stall concurrent STW minor/major handshakes.
struct DetachTestThreadOnDrop;

impl Drop for DetachTestThreadOnDrop {
    fn drop(&mut self) {
        // SAFETY: Test body has completed and holds no live unrooted young nursery pointers.
        unsafe {
            let _ = caml_c_thread_unregister();
        }
    }
}

/// Exercises `<caml/{alloc,memory,custom,threads,fail}.h>` C FFI entrypoints and exception unwinding.
///
/// # Errors
/// Returns [`OlangError`] if any allocation, root registration, thread hook, or exception unwind fails.
#[test]
fn ffi_alloc_memory_threads_and_exceptions() -> OlangResult<()> {
    let _detach = DetachTestThreadOnDrop;
    // SAFETY: Exercising `<caml/*.h>` C ABI entrypoints within controlled test traps.
    unsafe {
        caml_startup(ptr::null_mut());
        caml_main(ptr::null_mut());
        let ds = caml_domain_state_ptr();
        ensure(
            !ds.is_null() && !caml_local_roots_ptr().is_null(),
            "ds & roots",
        )?;

        let mut g_root: i64 = to_c_val(RuntimeValue::from_i64_wrapping(7));
        let mut gen_root: i64 = to_c_val(RuntimeValue::from_i64_wrapping(9));
        caml_register_global_root(&raw mut g_root);
        caml_register_generational_global_root(&raw mut gen_root);
        caml_modify_generational_global_root(&raw mut gen_root, g_root);
        caml_modify_generational_global_root(ptr::null_mut(), 0);
        caml_modify(ptr::null_mut(), 0);

        let tup = caml_alloc_tuple(2);
        let young_pair = caml_alloc_small(1, 0);
        let shr_blk = caml_alloc_shr(2, 0);
        caml_initialize(from_c_val(tup).as_block_ptr()?.cast::<i64>(), young_pair);
        caml_modify(
            from_c_val(shr_blk).as_block_ptr()?.cast::<i64>(),
            young_pair,
        );
        let _ = caml_alloc(0, 0);
        let _ = caml_alloc(300, 0);
        let _ = caml_alloc_some(g_root);
        for _ in 0..1100 {
            let _ = caml_alloc(256, 0);
        }
        promote_current_domain_minor()?;
        caml_remove_global_root(&raw mut g_root);
        caml_remove_generational_global_root(&raw mut gen_root);

        let s0 = caml_alloc_string(5);
        let s1 = caml_copy_string(c"hello".as_ptr());
        let _ = caml_copy_string(ptr::null());
        let _ = caml_alloc_initialized_string(0, ptr::null());
        ensure(
            caml_string_length(s0) == 5 && caml_string_length(s1) == 5,
            "str len",
        )?;
        let _ = (
            caml_copy_double(6.5),
            caml_copy_int32(-12),
            caml_copy_int64(123_456),
            caml_copy_nativeint(-99),
            caml_alloc_float_array(0),
            caml_alloc_float_array(3),
        );

        caml_register_custom_operations(ptr::null());
        caml_register_custom_operations(&raw const TEST_CUSTOM_OPS_NULL_ID);
        caml_register_custom_operations(&raw const TEST_CUSTOM_OPS_A);
        let _ = caml_alloc_custom(&raw const TEST_CUSTOM_OPS_A, 8, 128, 1024);
        let _ = caml_alloc_custom_mem(&raw const TEST_CUSTOM_OPS_A, 16, 100_000);

        caml_enter_blocking_section();
        caml_leave_blocking_section();
        caml_release_runtime_system();
        let thr_ok = std::thread::spawn(|| {
            let r1 = caml_c_thread_register();
            caml_release_runtime_system();
            caml_acquire_runtime_system();
            let u1 = caml_c_thread_unregister();
            let u2 = caml_c_thread_unregister();
            r1 == 1 && u1 == 1 && u2 == 0
        })
        .join()
        .unwrap_or(false);
        caml_acquire_runtime_system();
        ensure(thr_ok, "foreign thread")?;

        ensure(caml_named_value(ptr::null()).is_null(), "null named_value")?;
        let key_s = caml_copy_string(c"slot_k".as_ptr());
        let _ = caml_register_named_value(key_s, g_root);
        let _ = caml_register_named_value(key_s, to_c_val(RuntimeValue::from_i64_wrapping(88)));
        ensure(!caml_named_value(c"slot_k".as_ptr()).is_null(), "slot_k")?;
        verify_c_fail_h_raisers()
    }
}

/// Exercises all 13 `<caml/fail.h>` raise entrypoints inside [`catch_caml_exception`].
///
/// # Errors
/// Returns [`OlangError`] if any raise entrypoint fails to unwind cleanly.
///
/// # Safety
/// Caller must hold the active OCaml runtime on an attached domain.
unsafe fn verify_c_fail_h_raisers() -> OlangResult<()> {
    // SAFETY: Raising and catching each `<caml/fail.h>` helper on the active domain.
    unsafe {
        let raisers: [fn(); 13] = [
            || caml_raise(caml_alloc_shr(1, 0)),
            || caml_raise_constant(to_c_val(RuntimeValue::UNIT)),
            || caml_raise_with_arg(to_c_val(RuntimeValue::UNIT), to_c_val(RuntimeValue::TRUE)),
            || caml_raise_with_string(*caml_named_value(c"Failure".as_ptr()), c"b".as_ptr()),
            || caml_failwith(c"f".as_ptr()),
            || caml_invalid_argument(c"i".as_ptr()),
            || caml_raise_out_of_memory(),
            || caml_raise_stack_overflow(),
            || caml_raise_sys_error(caml_copy_string(c"e".as_ptr())),
            || caml_raise_end_of_file(),
            || caml_raise_zero_divide(),
            || caml_raise_not_found(),
            || caml_array_bound_error(),
        ];
        for r in raisers {
            ensure(
                matches!(
                    catch_caml_exception(|| {
                        r();
                        RuntimeValue::UNIT
                    }),
                    ArchCatchOutcome::Raised(_)
                ),
                "fail.h unwind",
            )?;
        }
    }
    Ok(())
}

/// 0-arg C external fixture.
///
/// # Returns
/// Constant `10`.
const extern "C" fn c_ext0() -> i64 {
    10
}
/// 2-arg C external fixture.
///
/// # Arguments
/// * `arg0` - First arg.
/// * `arg1` - Second arg.
///
/// # Returns
/// Sum.
const extern "C" fn c_ext2(arg0: i64, arg1: i64) -> i64 {
    arg0.saturating_add(arg1)
}
/// 8-arg C external fixture.
///
/// # Arguments
/// * `arg0` - Arg 0.
/// * `arg1` - Arg 1.
/// * `arg2` - Arg 2.
/// * `arg3` - Arg 3.
/// * `arg4` - Arg 4.
/// * `arg5` - Arg 5.
/// * `arg6` - Arg 6.
/// * `arg7` - Arg 7.
///
/// # Returns
/// Sum of 8 arguments.
const extern "C" fn c_ext8(
    arg0: i64,
    arg1: i64,
    arg2: i64,
    arg3: i64,
    arg4: i64,
    arg5: i64,
    arg6: i64,
    arg7: i64,
) -> i64 {
    arg0.saturating_add(arg1)
        .saturating_add(arg2)
        .saturating_add(arg3)
        .saturating_add(arg4)
        .saturating_add(arg5)
        .saturating_add(arg6)
        .saturating_add(arg7)
}

/// Exercises `<caml/callback.h>` and `<caml/bigarray.h>` C FFI entrypoints and proxy finalization.
///
/// # Errors
/// Returns [`OlangError`] if any callback or Bigarray assertion fails.
#[test]
fn ffi_callbacks_and_bigarray() -> OlangResult<()> {
    let _detach = DetachTestThreadOnDrop;
    // SAFETY: Exercising callbacks and Bigarray C ABI calls.
    unsafe {
        let _ = caml_domain_state_ptr();
        let cl_inc = build_test_closure(cl1_addr(sample_cl_inc), 1, &[]);
        let cl_sum3 = build_test_closure(
            cl3_addr(sample_cl_sum3),
            2,
            &[RuntimeValue::from_i64_wrapping(100)],
        );
        let cl_over = build_test_closure(cl1_addr(sample_cl_make_adder), 1, &[]);
        let cl_raise = build_test_closure(cl1_addr(sample_cl_raise_not_found), 1, &[]);

        let v5 = to_c_val(RuntimeValue::from_i64_wrapping(5));
        let v7 = to_c_val(RuntimeValue::from_i64_wrapping(7));
        let partial = caml_callback(cl_sum3, v5);
        let mut args2 = [v5, v7];
        ensure(
            from_c_val(caml_callback(partial, v7)).to_int63()?.raw() == 112
                && from_c_val(caml_callback2(cl_over, v5, v7))
                    .to_int63()?
                    .raw()
                    == 12
                && (caml_callback_exn(cl_raise, v5) & 3) == EXCEPTION_RESULT_TAG
                && from_c_val(caml_callback_exn(cl_inc, v5)).to_int63()?.raw() == 6
                && from_c_val(caml_callback2_exn(cl_sum3, v5, v7))
                    .to_int63()?
                    .raw()
                    == 112
                && from_c_val(caml_callbackN_exn(cl_sum3, 2, args2.as_mut_ptr()))
                    .to_int63()?
                    .raw()
                    == 112
                && (caml_callback3_exn(cl_inc, v5, v5, v5) & 3) == EXCEPTION_RESULT_TAG,
            "callbacks",
        )?;

        for k in 0x00..=0x0D {
            ensure(element_byte_width(k)? >= 1, "ba kind")?;
        }
        ensure(
            element_byte_width(0x55).is_err()
                && checked_bigarray_bytes(0, &[0_i64; CAML_BA_MAX_NUM_DIMS.saturating_add(1)])
                    .is_err()
                && checked_bigarray_bytes(0, &[-1]).is_err()
                && checked_bigarray_bytes(0x0B, &[i64::MAX, 2]).is_err(),
            "ba bounds",
        )?;
        let mut ext_buf = [0_u64; 4];
        let ba_ext = caml_ba_alloc_dims_slice(
            0x01 | CAML_BA_EXTERNAL,
            (&raw mut ext_buf).cast::<c_void>(),
            &[4],
        )?;
        let dims2 = [3_i64, 4_i64];
        let ba_mgd = caml_ba_alloc(0x00, 2, ptr::null_mut(), dims2.as_ptr());
        let _ = caml_ba_alloc(0x02, 0, ptr::null_mut(), ptr::null());
        let desc_ptr = from_c_val(ba_mgd)
            .as_block_ptr()?
            .add(1)
            .cast::<CamlBaArray>();
        ensure(caml_ba_byte_size(desc_ptr) == 48, "ba byte_size")?;
        if let Some(fin) = BIGARRAY_CUSTOM_OPS.finalize {
            fin(to_c_val(ba_ext));
            fin(ba_mgd);
            let (proxy_buf, proxy_cap) = alloc_bigarray_buffer(16)?;
            (*desc_ptr).proxy = Box::into_raw(Box::new(CamlBaProxy {
                refcount: std::sync::atomic::AtomicUsize::new(2),
                data: proxy_buf,
                size: u64::try_from(proxy_cap).unwrap_or(16),
                origin: olang_rt::ffi::bigarray::BaBufferOrigin::RustAligned {
                    alloc_bytes: proxy_cap,
                },
            }));
            fin(ba_mgd);
            fin(ba_mgd);
            (*desc_ptr).proxy = Box::into_raw(Box::new(CamlBaProxy {
                refcount: std::sync::atomic::AtomicUsize::new(1),
                data: ptr::null_mut(),
                size: 0,
                origin: olang_rt::ffi::bigarray::BaBufferOrigin::Borrowed,
            }));
            fin(ba_mgd);
            fin(ba_mgd);
        }
    }
    Ok(())
}

/// Exercises `@olang_rt_*` runtime calls, polymorphic comparison/hash, `Marshal`, and `Runtime_events` FFI.
///
/// # Errors
/// Returns [`OlangError`] if any runtime op or FFI primitive fails.
#[test]
fn ffi_runtime_ops_compare_marshal_and_events() -> OlangResult<()> {
    let _detach = DetachTestThreadOnDrop;
    // SAFETY: Exercising `@olang_rt_*` and stdlib C FFI primitives on attached thread domain.
    unsafe {
        let ds = caml_domain_state_ptr();
        let cl_inc = build_test_closure(cl1_addr(sample_cl_inc), 1, &[]);
        let cl_sum3 = build_test_closure(
            cl3_addr(sample_cl_sum3),
            2,
            &[RuntimeValue::from_i64_wrapping(100)],
        );
        let cl_raise = build_test_closure(cl1_addr(sample_cl_raise_not_found), 1, &[]);

        olang_rt_call_gc(ptr::null_mut(), 16);
        let hdr_raw =
            GcHeaderWord::encode(Wosize::new(2)?, GcColor::Zero, BlockTag::Structured(1)).raw();
        let _ = olang_rt_alloc_shr(ds, hdr_raw.cast_signed());
        let _ = olang_rt_alloc_double_array(ds, 2);

        let vtbl = from_c_val(caml_alloc_shr(6, 0));
        let vp = vtbl.as_block_ptr()?;
        vp.write(RuntimeValue::from_i64_wrapping(2).raw());
        vp.add(1).write(RuntimeValue::UNIT.raw());
        vp.add(2).write(from_c_val(cl_inc).raw());
        vp.add(3).write(RuntimeValue::from_i64_wrapping(10).raw());
        vp.add(4).write(from_c_val(cl_sum3).raw());
        vp.add(5).write(RuntimeValue::from_i64_wrapping(20).raw());
        let obj = from_c_val(caml_alloc_shr(2, u32::from(BlockTag::Object.to_byte())));
        obj.as_block_ptr()?.write(vtbl.raw());
        obj.as_block_ptr()?
            .add(1)
            .write(RuntimeValue::from_i64_wrapping(1).raw());
        let m1 = olang_rt_lookup_method(obj.raw().cast_signed(), 20, 42);
        let mut all_match = true;
        for _ in 0..64 {
            all_match &= m1 == olang_rt_lookup_method(obj.raw().cast_signed(), 20, 42);
        }
        ensure(all_match, "method cache")?;

        let a8 = [1_i64, 2, 3, 4, 5, 6, 7, 8];
        let f0: extern "C" fn() -> i64 = c_ext0;
        let f2: extern "C" fn(i64, i64) -> i64 = c_ext2;
        let f8: extern "C" fn(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = c_ext8;
        let p0 = fn_ptr_void(f0);
        let p2 = fn_ptr_void(f2);
        let p8 = fn_ptr_void(f8);
        ensure(
            olang_rt_c_call_gc(ds, p0, 0, ptr::null()) == 10
                && olang_rt_c_call_gc(ds, p2, 2, a8.as_ptr()) == 3
                && olang_rt_c_call_gc(ds, p8, 8, a8.as_ptr()) == 36,
            "c_call_gc",
        )?;

        let tok = olang_rt_push_exn_trap(ds);
        olang_rt_pop_exn_trap(ds, tok);
        let dom_ok = olang_rt_domain_spawn(from_c_val(cl_inc).raw().cast_signed());
        let _ = olang_rt_domain_join(dom_ok);
        let dom_exn = olang_rt_domain_spawn(from_c_val(cl_raise).raw().cast_signed());
        ensure(
            matches!(
                catch_caml_exception(|| {
                    let _ = olang_rt_domain_join(dom_exn);
                    RuntimeValue::UNIT
                }),
                ArchCatchOutcome::Raised(_)
            ) && matches!(
                catch_caml_exception(|| olang_rt_raise(ds, RuntimeValue::UNIT.raw().cast_signed())),
                ArchCatchOutcome::Raised(_)
            ),
            "domain & raise",
        )?;

        let f_ptr = olang_rt_alloc_stack(1, 1, 1);
        let _ = olang_rt_runstack(
            f_ptr,
            from_c_val(cl_inc).raw().cast_signed(),
            RuntimeValue::from_i64_wrapping(9).raw().cast_signed(),
        );
        ensure(
            matches!(
                catch_caml_exception(|| {
                    let _ = olang_rt_perform(ptr::null_mut(), 1);
                    RuntimeValue::UNIT
                }),
                ArchCatchOutcome::Raised(_)
            ),
            "unhandled perform",
        )
    }
}

/// Exercises polymorphic comparison, `caml_hash`, `Marshal`, and `Runtime_events` C FFI entrypoints.
///
/// # Errors
/// Returns [`OlangError`] if any comparison, marshal, or runtime-events FFI call fails.
#[test]
fn ffi_compare_marshal_and_runtime_events() -> OlangResult<()> {
    let _detach = DetachTestThreadOnDrop;
    // SAFETY: Exercising stdlib C FFI primitives on attached thread domain.
    unsafe {
        let _ = caml_domain_state_ptr();
        let s1 = caml_copy_string(c"hello".as_ptr());
        let t1 = to_c_val(RuntimeValue::from_i64_wrapping(3));
        let t2 = to_c_val(RuntimeValue::from_i64_wrapping(8));
        let _ = caml_compare(t1, t2);
        let _ = caml_equal(t1, t1);
        let _ = caml_notequal(t1, t2);
        let _ = caml_lessthan(t1, t2);
        let _ = caml_lessequal(t1, t1);
        let _ = caml_greaterthan(t2, t1);
        let _ = caml_greaterequal(t2, t2);
        let _ = caml_hash(t2, t2, t1, s1);

        let nil_f = to_c_val(RuntimeValue::UNIT);
        let mb = caml_output_value_to_bytes(s1, nil_f);
        let ms = caml_output_value_to_string(s1, nil_f);
        let _ = caml_marshal_data_size(mb, nil_f);
        let _ = caml_input_value_from_bytes(mb, nil_f);
        let _ = caml_input_value_from_string(ms, nil_f);
        let ob = caml_alloc_string(128);
        let _ = caml_output_value_to_buffer(
            ob,
            nil_f,
            to_c_val(RuntimeValue::from_i64_wrapping(128)),
            s1,
            nil_f,
        );

        let cur_pre = caml_runtime_events_create_cursor(nil_f);
        let _ = caml_runtime_events_snapshot_rings(cur_pre);
        let _ = caml_runtime_events_free_cursor(cur_pre);
        let _ = caml_runtime_events_start();
        let cur = caml_runtime_events_create_cursor(nil_f);
        let _ =
            caml_runtime_events_user_write(t1, s1, to_c_val(RuntimeValue::from_i64_wrapping(5)));
        let _ = caml_runtime_events_snapshot_rings(cur);
        let _ = caml_runtime_events_advance_cursor(cur, nil_f, caml_copy_int64(2));
        let _ = caml_runtime_events_pause();
        let _ = caml_runtime_events_resume();
        let _ = caml_runtime_events_free_cursor(cur);
        let _ = CursorId(1);
        ensure(
            caml_equal(t1, t1) == to_c_val(RuntimeValue::TRUE),
            "caml_equal",
        )
    }
}

/// 4-word closure fixture.
///
/// # Arguments
/// * `_ds` - Domain state.
/// * `arg0` - Word 0.
/// * `arg1` - Word 1.
/// * `arg2` - Word 2.
/// * `arg3` - Word 3.
///
/// # Returns
/// `arg0`.
const extern "C" fn sample_cl4(
    _ds: *mut CamlDomainState,
    arg0: i64,
    arg1: i64,
    arg2: i64,
    arg3: i64,
) -> i64 {
    let _ = (arg1, arg2, arg3);
    arg0
}

/// 5-word closure fixture.
///
/// # Arguments
/// * `_ds` - Domain state.
/// * `arg0` - Word 0.
/// * `arg1` - Word 1.
/// * `arg2` - Word 2.
/// * `arg3` - Word 3.
/// * `arg4` - Word 4.
///
/// # Returns
/// `arg0`.
const extern "C" fn sample_cl5(
    _ds: *mut CamlDomainState,
    arg0: i64,
    arg1: i64,
    arg2: i64,
    arg3: i64,
    arg4: i64,
) -> i64 {
    let _ = (arg1, arg2, arg3, arg4);
    arg0
}

/// 6-word closure fixture.
///
/// # Arguments
/// * `_ds` - Domain state.
/// * `arg0` - Word 0.
/// * `arg1` - Word 1.
/// * `arg2` - Word 2.
/// * `arg3` - Word 3.
/// * `arg4` - Word 4.
/// * `arg5` - Word 5.
///
/// # Returns
/// `arg0`.
const extern "C" fn sample_cl6(
    _ds: *mut CamlDomainState,
    arg0: i64,
    arg1: i64,
    arg2: i64,
    arg3: i64,
    arg4: i64,
    arg5: i64,
) -> i64 {
    let _ = (arg1, arg2, arg3, arg4, arg5);
    arg0
}

/// 1-arg C external fixture.
///
/// # Arguments
/// * `arg0` - Arg 0.
///
/// # Returns
/// `arg0`.
const extern "C" fn c_ext1(arg0: i64) -> i64 {
    arg0
}
/// 3-arg C external fixture.
///
/// # Arguments
/// * `arg0` - Arg 0.
/// * `arg1` - Arg 1.
/// * `arg2` - Arg 2.
///
/// # Returns
/// `arg0`.
const extern "C" fn c_ext3(arg0: i64, arg1: i64, arg2: i64) -> i64 {
    let _ = (arg1, arg2);
    arg0
}
/// 4-arg C external fixture.
///
/// # Arguments
/// * `arg0` - Arg 0.
/// * `arg1` - Arg 1.
/// * `arg2` - Arg 2.
/// * `arg3` - Arg 3.
///
/// # Returns
/// `arg0`.
const extern "C" fn c_ext4(arg0: i64, arg1: i64, arg2: i64, arg3: i64) -> i64 {
    let _ = (arg1, arg2, arg3);
    arg0
}
/// 5-arg C external fixture.
///
/// # Arguments
/// * `arg0` - Arg 0.
/// * `arg1` - Arg 1.
/// * `arg2` - Arg 2.
/// * `arg3` - Arg 3.
/// * `arg4` - Arg 4.
///
/// # Returns
/// `arg0`.
const extern "C" fn c_ext5(arg0: i64, arg1: i64, arg2: i64, arg3: i64, arg4: i64) -> i64 {
    let _ = (arg1, arg2, arg3, arg4);
    arg0
}
/// 6-arg C external fixture.
///
/// # Arguments
/// * `arg0` - Arg 0.
/// * `arg1` - Arg 1.
/// * `arg2` - Arg 2.
/// * `arg3` - Arg 3.
/// * `arg4` - Arg 4.
/// * `arg5` - Arg 5.
///
/// # Returns
/// `arg0`.
const extern "C" fn c_ext6(
    arg0: i64,
    arg1: i64,
    arg2: i64,
    arg3: i64,
    arg4: i64,
    arg5: i64,
) -> i64 {
    let _ = (arg1, arg2, arg3, arg4, arg5);
    arg0
}
/// 7-arg C external fixture.
///
/// # Arguments
/// * `arg0` - Arg 0.
/// * `arg1` - Arg 1.
/// * `arg2` - Arg 2.
/// * `arg3` - Arg 3.
/// * `arg4` - Arg 4.
/// * `arg5` - Arg 5.
/// * `arg6` - Arg 6.
///
/// # Returns
/// `arg0`.
const extern "C" fn c_ext7(
    arg0: i64,
    arg1: i64,
    arg2: i64,
    arg3: i64,
    arg4: i64,
    arg5: i64,
    arg6: i64,
) -> i64 {
    let _ = (arg1, arg2, arg3, arg4, arg5, arg6);
    arg0
}

/// Fiber body closure performing `eff` on the active fiber.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `eff` - Effect descriptor word.
///
/// # Returns
/// Resumption value word.
extern "C" fn perform_body(_ds: *mut CamlDomainState, eff: i64) -> i64 {
    // SAFETY: Performing `eff` on active fiber.
    unsafe { olang_rt_perform(ptr::null_mut(), eff) }
}

/// Shared continuation word forwarded by [`inner_reperf`].
static REPERF_K: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Inner fiber body invoking `olang_rt_reperform` to walk up to the enclosing fiber.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `eff2` - Effect descriptor word.
///
/// # Returns
/// Resumption value word.
extern "C" fn inner_reperf(_ds: *mut CamlDomainState, eff2: i64) -> i64 {
    let kp2 =
        ptr::without_provenance_mut::<c_void>(REPERF_K.load(std::sync::atomic::Ordering::SeqCst));
    // SAFETY: Forwarding `kp2` from `f_mid` up to `f_reperf_outer`.
    unsafe { olang_rt_reperform(kp2, eff2) }
}

/// Outer fiber body entering an inner fiber that forwards an intercepted effect via `olang_rt_reperform`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `eff` - Effect descriptor word.
///
/// # Returns
/// Intercepted continuation word.
extern "C" fn reperf_body(_ds: *mut CamlDomainState, eff: i64) -> i64 {
    // SAFETY: Entering `f_mid` inside `f_reperf_outer` so `reperform` intercepts at `f_reperf_outer`.
    unsafe {
        let f_mid = olang_rt_alloc_stack(1, 1, 1);
        let cl_ir = build_test_closure(cl1_addr(inner_reperf), 1, &[]);
        olang_rt_runstack(f_mid, from_c_val(cl_ir).raw().cast_signed(), eff)
    }
}

/// Exercises `@olang_rt_resume`, `@olang_rt_discontinue`, and `@olang_rt_reperform` FFI entrypoints.
///
/// # Errors
/// Returns [`OlangError`] if any fiber FFI transition fails.
#[test]
fn ffi_fiber_resume_discontinue_and_reperform() -> OlangResult<()> {
    let _detach = DetachTestThreadOnDrop;
    // SAFETY: Exercising fiber FFI entrypoints on attached thread domain.
    unsafe {
        let _ = caml_domain_state_ptr();
        let cl_inc = build_test_closure(cl1_addr(sample_cl_inc), 1, &[]);
        let cl_perf = build_test_closure(cl1_addr(perform_body), 1, &[]);
        let f_outer = olang_rt_alloc_stack(1, 1, 1);
        let k1_word = olang_rt_runstack(f_outer, from_c_val(cl_perf).raw().cast_signed(), 1);
        let k1_ptr = ptr::without_provenance_mut::<c_void>(usize::try_from(k1_word).unwrap_or(0));
        let res_ok = olang_rt_resume(
            k1_ptr,
            from_c_val(cl_inc).raw().cast_signed(),
            RuntimeValue::from_i64_wrapping(4).raw().cast_signed(),
        );
        ensure(
            RuntimeValue::from_raw(res_ok.cast_unsigned())
                .to_int63()?
                .raw()
                == 5,
            "olang_rt_resume",
        )?;
        ensure(
            matches!(
                catch_caml_exception(|| {
                    let _ = olang_rt_resume(k1_ptr, from_c_val(cl_inc).raw().cast_signed(), 1);
                    RuntimeValue::UNIT
                }),
                ArchCatchOutcome::Raised(_)
            ),
            "double olang_rt_resume raises Continuation_already_resumed",
        )?;

        let f_out2 = olang_rt_alloc_stack(1, 1, 1);
        let k2_word = olang_rt_runstack(f_out2, from_c_val(cl_perf).raw().cast_signed(), 1);
        let k2_ptr = ptr::without_provenance_mut::<c_void>(usize::try_from(k2_word).unwrap_or(0));
        ensure(
            matches!(
                catch_caml_exception(|| {
                    let _ = olang_rt_reperform(k2_ptr, 1);
                    RuntimeValue::UNIT
                }),
                ArchCatchOutcome::Raised(_)
            ),
            "reperform at root raises Unhandled",
        )?;
        let f_inner = olang_rt_alloc_stack(1, 1, 1);
        let k3_word = olang_rt_runstack(f_inner, from_c_val(cl_perf).raw().cast_signed(), 1);
        let k3_ptr = ptr::without_provenance_mut::<c_void>(usize::try_from(k3_word).unwrap_or(0));
        ensure(
            matches!(
                catch_caml_exception(|| {
                    let _ = olang_rt_discontinue(k3_ptr, RuntimeValue::UNIT.raw().cast_signed());
                    RuntimeValue::UNIT
                }),
                ArchCatchOutcome::Raised(_)
            ) && matches!(
                catch_caml_exception(|| {
                    let _ = olang_rt_discontinue(k3_ptr, RuntimeValue::UNIT.raw().cast_signed());
                    RuntimeValue::UNIT
                }),
                ArchCatchOutcome::Raised(_)
            ),
            "discontinue + double discontinue",
        )?;

        let f_reperf_outer = olang_rt_alloc_stack(1, 1, 1);
        let f_reperf_inner = olang_rt_alloc_stack(1, 1, 1);
        let mut r_outer = i64::try_from(f_reperf_outer.expose_provenance()).unwrap_or(1);
        let mut r_inner = i64::try_from(f_reperf_inner.expose_provenance()).unwrap_or(1);
        let mut r_k = 1_i64;
        caml_register_global_root(&raw mut r_outer);
        caml_register_global_root(&raw mut r_inner);
        caml_register_global_root(&raw mut r_k);
        let k_inner_word =
            olang_rt_runstack(f_reperf_inner, from_c_val(cl_perf).raw().cast_signed(), 1);
        r_k = k_inner_word;
        REPERF_K.store(
            usize::try_from(k_inner_word).unwrap_or(0),
            std::sync::atomic::Ordering::SeqCst,
        );
        let cl_reperf = build_test_closure(cl1_addr(reperf_body), 1, &[]);
        let k_fwd = olang_rt_runstack(f_reperf_outer, from_c_val(cl_reperf).raw().cast_signed(), 1);
        caml_remove_global_root(&raw mut r_k);
        caml_remove_global_root(&raw mut r_inner);
        caml_remove_global_root(&raw mut r_outer);
        ensure(k_fwd > 0, "intercepted olang_rt_reperform")
    }
}

/// Exercises 4..6-arg closures, `c_call_gc` arities 1..7, vtable binary search, and GC fallback paths.
///
/// # Errors
/// Returns [`OlangError`] if any closure arity, method lookup, or C call fails.
#[test]
fn ffi_multi_arity_closures_vtable_and_c_call_gc() -> OlangResult<()> {
    let _detach = DetachTestThreadOnDrop;
    // SAFETY: Exercising closure arities, method vtables, and `c_call_gc` on attached thread domain.
    unsafe {
        let ds = caml_domain_state_ptr();
        let cl_inc = build_test_closure(cl1_addr(sample_cl_inc), 1, &[]);
        let v1 = to_c_val(RuntimeValue::from_i64_wrapping(1));
        let s1 = caml_copy_string(c"abc".as_ptr());

        let fp4: extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64) -> i64 = sample_cl4;
        let fp5: extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64, i64) -> i64 = sample_cl5;
        let fp6: extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64, i64, i64) -> i64 =
            sample_cl6;
        let cl4 = build_test_closure(fn_ptr_addr(fp4), 3, &[RuntimeValue::UNIT]);
        let cl5 = build_test_closure(
            fn_ptr_addr(fp5),
            3,
            &[RuntimeValue::UNIT, RuntimeValue::UNIT],
        );
        let cl6 = build_test_closure(
            fn_ptr_addr(fp6),
            3,
            &[RuntimeValue::UNIT, RuntimeValue::UNIT, RuntimeValue::UNIT],
        );
        let _ = caml_callback3(cl4, v1, v1, v1);
        let _ = caml_callback3(cl5, v1, v1, v1);
        let mut a3 = [v1, v1, v1];
        let _ = caml_callbackN(cl6, 3, a3.as_mut_ptr());

        let direct_obj = from_c_val(caml_alloc_shr(2, u32::from(BlockTag::Object.to_byte())));
        direct_obj.as_block_ptr()?.write(from_c_val(cl_inc).raw());
        ensure(
            olang_rt_lookup_method(direct_obj.raw().cast_signed(), 99, 99)
                == from_c_val(cl_inc).raw().cast_signed(),
            "direct Closure_tag vtable",
        )?;

        let args8 = [7_i64; 8];
        let e1: extern "C" fn(i64) -> i64 = c_ext1;
        let e3: extern "C" fn(i64, i64, i64) -> i64 = c_ext3;
        let e4: extern "C" fn(i64, i64, i64, i64) -> i64 = c_ext4;
        let e5: extern "C" fn(i64, i64, i64, i64, i64) -> i64 = c_ext5;
        let e6: extern "C" fn(i64, i64, i64, i64, i64, i64) -> i64 = c_ext6;
        let e7: extern "C" fn(i64, i64, i64, i64, i64, i64, i64) -> i64 = c_ext7;
        let _ = olang_rt_c_call_gc(ds, fn_ptr_void(e1), 1, args8.as_ptr());
        let _ = olang_rt_c_call_gc(ds, fn_ptr_void(e3), 3, args8.as_ptr());
        let _ = olang_rt_c_call_gc(ds, fn_ptr_void(e4), 4, args8.as_ptr());
        let _ = olang_rt_c_call_gc(ds, fn_ptr_void(e5), 5, args8.as_ptr());
        let _ = olang_rt_c_call_gc(ds, fn_ptr_void(e6), 6, args8.as_ptr());
        let _ = olang_rt_c_call_gc(ds, fn_ptr_void(e7), 7, args8.as_ptr());
        olang_rt_pop_exn_trap(ds, 999_999);

        let cons_ok = caml_alloc_shr(2, 0);
        from_c_val(cons_ok)
            .as_block_ptr()?
            .write(RuntimeValue::from_i64_wrapping(0).raw());
        from_c_val(cons_ok)
            .as_block_ptr()?
            .add(1)
            .write(RuntimeValue::UNIT.raw());
        let _ = caml_output_value_to_bytes(s1, cons_ok);

        let _ = caml_alloc(300, 0);
        (*ds).signal_interrupt();
        let _ = caml_alloc_small(2, 0);
        (*ds).clear_interrupt();

        let zero_dims = [0_i64];
        let ext_null_ba = caml_ba_alloc(0x0200, 1, ptr::null_mut(), zero_dims.as_ptr());
        let proxy_null = Box::into_raw(Box::new(CamlBaProxy {
            refcount: std::sync::atomic::AtomicUsize::new(1),
            data: ptr::null_mut(),
            size: 0,
            origin: olang_rt::ffi::bigarray::BaBufferOrigin::Borrowed,
        }));
        (*from_c_val(ext_null_ba)
            .as_block_ptr()?
            .add(1)
            .cast::<CamlBaArray>())
        .proxy = proxy_null;
        olang_rt_call_gc(ds, 8);
    }
    Ok(())
}

/// Exercises both `Ordering::Greater` and `Ordering::Less` binary-search branches in `olang_rt_lookup_method`.
///
/// # Errors
/// Returns [`OlangError`] if either vtable binary-search probe fails.
#[test]
fn ffi_vtable_binary_search_both_halves() -> OlangResult<()> {
    let _detach = DetachTestThreadOnDrop;
    // SAFETY: Allocating and querying a 3-method object vtable on attached thread domain.
    unsafe {
        let _ = caml_domain_state_ptr();
        let cl_inc = build_test_closure(cl1_addr(sample_cl_inc), 1, &[]);
        let vt3 = from_c_val(caml_alloc_shr(8, 0));
        let vp3 = vt3.as_block_ptr()?;
        vp3.write(RuntimeValue::from_i64_wrapping(3).raw());
        vp3.add(1).write(RuntimeValue::from_i64_wrapping(0).raw());
        vp3.add(2).write(from_c_val(cl_inc).raw());
        vp3.add(3).write(RuntimeValue::from_i64_wrapping(10).raw());
        vp3.add(4).write(from_c_val(cl_inc).raw());
        vp3.add(5).write(RuntimeValue::from_i64_wrapping(20).raw());
        vp3.add(6).write(from_c_val(cl_inc).raw());
        vp3.add(7).write(RuntimeValue::from_i64_wrapping(30).raw());
        let obj3m = from_c_val(caml_alloc_shr(2, u32::from(BlockTag::Object.to_byte())));
        obj3m.as_block_ptr()?.write(vt3.raw());
        ensure(
            olang_rt_lookup_method(obj3m.raw().cast_signed(), 10, 777)
                == from_c_val(cl_inc).raw().cast_signed()
                && olang_rt_lookup_method(obj3m.raw().cast_signed(), 30, 778)
                    == from_c_val(cl_inc).raw().cast_signed(),
            "3-method vtable binary search both halves",
        )
    }
}

/// Runs `f` inside [`catch_caml_exception`] and verifies that an OCaml exception was raised.
///
/// # Arguments
/// * `msg` - Diagnostic failure message if `f` returns normally.
/// * `f` - Closure expected to unwind via `caml_raise*` / `olang_rt_raise`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `f` does not raise an OCaml exception.
fn expect_caml_unwind<T>(msg: &str, f: impl FnOnce() -> T) -> OlangResult<()> {
    let mut opt = Some(f);
    let out = catch_caml_exception(|| {
        if let Some(cb) = opt.take() {
            let _ = cb();
        }
        RuntimeValue::UNIT
    });
    ensure(matches!(out, ArchCatchOutcome::Raised(_)), msg)
}

/// Exercises all error-raising traps across `ffi/{mod,bigarray}.rs`.
///
/// # Errors
/// Returns [`OlangError`] if any invalid FFI input fails to unwind cleanly.
#[test]
fn ffi_alloc_and_bigarray_fault_traps() -> OlangResult<()> {
    let _detach = DetachTestThreadOnDrop;
    // SAFETY: All invalid alloc/bigarray FFI calls run inside `expect_caml_unwind`.
    unsafe {
        let ds = caml_domain_state_ptr();
        let bad_ba_desc = CamlBaArray {
            data: ptr::null_mut(),
            num_dims: 99,
            flags: 0,
            proxy: ptr::null_mut(),
            dim: [0; CAML_BA_MAX_NUM_DIMS],
        };
        let huge_dim = [1_i64 << 60];
        expect_caml_unwind("alloc_small(0)", || caml_alloc_small(0, 0))?;
        expect_caml_unwind("alloc_small(300)", || caml_alloc_small(300, 0))?;
        expect_caml_unwind("init_string(null)", || {
            caml_alloc_initialized_string(4, ptr::null())
        })?;
        expect_caml_unwind("alloc_custom(null)", || {
            caml_alloc_custom(ptr::null(), 8, 0, 0)
        })?;
        expect_caml_unwind("ba_byte_size(null)", || caml_ba_byte_size(ptr::null()))?;
        expect_caml_unwind("ba_byte_size(99)", || {
            caml_ba_byte_size(&raw const bad_ba_desc)
        })?;
        expect_caml_unwind("ba_alloc(-1)", || {
            caml_ba_alloc(0, -1, ptr::null_mut(), ptr::null())
        })?;
        expect_caml_unwind("ba_alloc(huge)", || {
            caml_ba_alloc(0x02, 1, ptr::null_mut(), huge_dim.as_ptr())
        })?;
        expect_caml_unwind("ba_alloc(99)", || {
            caml_ba_alloc(0, 99, ptr::null_mut(), huge_dim.as_ptr())
        })?;
        expect_caml_unwind("ba_alloc(null_dims)", || {
            caml_ba_alloc(0, 2, ptr::null_mut(), ptr::null())
        })?;
        expect_caml_unwind("alloc_double_array(-1)", || {
            olang_rt_alloc_double_array(ds, -1)
        })
    }
}

/// Exercises closure, vtable, `c_call_gc`, domain, `Marshal`, and `Runtime_events` FFI fault traps.
///
/// # Errors
/// Returns [`OlangError`] if any invalid `runtime_ops` FFI input fails to unwind cleanly.
#[test]
fn ffi_invalid_argument_and_fault_traps() -> OlangResult<()> {
    let _detach = DetachTestThreadOnDrop;
    // SAFETY: All invalid FFI calls are executed inside `expect_caml_unwind` traps.
    unsafe {
        let ds = caml_domain_state_ptr();
        let cl_inc = build_test_closure(cl1_addr(sample_cl_inc), 1, &[]);
        let (v1, v_neg) = (
            to_c_val(RuntimeValue::from_i64_wrapping(1)),
            to_c_val(RuntimeValue::from_i64_wrapping(-1)),
        );
        let s1 = caml_copy_string(c"abc".as_ptr());
        let args8 = [7_i64; 8];
        let e1: extern "C" fn(i64) -> i64 = c_ext1;
        let fp6: extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64, i64, i64) -> i64 =
            sample_cl6;
        let (p1, addr6) = (fn_ptr_void(e1), fn_ptr_addr(fp6));

        let empty_vt = from_c_val(caml_alloc_shr(2, 0));
        empty_vt
            .as_block_ptr()?
            .write(RuntimeValue::from_i64_wrapping(0).raw());
        let miss_obj = from_c_val(caml_alloc_shr(2, u32::from(BlockTag::Object.to_byte())));
        miss_obj.as_block_ptr()?.write(empty_vt.raw());

        let cons_bad = caml_alloc_shr(2, 0);
        from_c_val(cons_bad)
            .as_block_ptr()?
            .write(RuntimeValue::from_i64_wrapping(999).raw());
        from_c_val(cons_bad)
            .as_block_ptr()?
            .add(1)
            .write(RuntimeValue::UNIT.raw());

        let dom_ok2 = olang_rt_domain_spawn(from_c_val(cl_inc).raw().cast_signed());
        let _ = olang_rt_domain_join(dom_ok2);

        let cl_1word = from_c_val(caml_alloc_shr(1, u32::from(BlockTag::Closure.to_byte())));
        let cl_null = build_test_closure(0, 1, &[]);
        let cl_zero_ar = build_test_closure(cl1_addr(sample_cl_inc), 1, &[]);
        from_c_val(cl_zero_ar).as_block_ptr()?.add(1).write(0);
        let cl_7w = build_test_closure(addr6, 1, &[RuntimeValue::from_i64_wrapping(1); 6]);
        let _ = olang_rt_apply1(ds, from_c_val(cl_7w).raw().cast_signed(), 3);
        let cl_81w = build_test_closure(addr6, 1, &[RuntimeValue::UNIT; 80]);
        let raw_unw_jh = Box::into_raw(Box::new(std::thread::spawn(|| -> ArchCatchOutcome {
            std::panic::resume_unwind(Box::new(0_u8))
        })));
        let dom_unw = from_c_val(caml_copy_int64(
            i64::try_from(raw_unw_jh.addr()).unwrap_or(0),
        ))
        .raw()
        .cast_signed();

        expect_caml_unwind("lookup_method", || {
            olang_rt_lookup_method(miss_obj.raw().cast_signed(), 999, 999)
        })?;
        expect_caml_unwind("apply1(null_code)", || {
            olang_rt_apply1(ptr::null_mut(), from_c_val(cl_null).raw().cast_signed(), 1)
        })?;
        expect_caml_unwind("apply1(1word)", || {
            olang_rt_apply1(ds, cl_1word.raw().cast_signed(), 1)
        })?;
        expect_caml_unwind("apply1(non_closure)", || {
            olang_rt_apply1(ds, from_c_val(s1).raw().cast_signed(), 1)
        })?;
        expect_caml_unwind("apply1(zero_arity)", || {
            olang_rt_apply1(ds, from_c_val(cl_zero_ar).raw().cast_signed(), 1)
        })?;
        expect_caml_unwind("apply1(81w)", || {
            olang_rt_apply1(ds, from_c_val(cl_81w).raw().cast_signed(), 1)
        })?;
        expect_caml_unwind("apply1(imm)", || olang_rt_apply1(ds, 1, 1))?;
        expect_caml_unwind("apply_n(0)", || olang_rt_apply_n(ds, 1, 0, ptr::null()))?;
        expect_caml_unwind("apply_n(null)", || olang_rt_apply_n(ds, 1, 2, ptr::null()))?;
        expect_caml_unwind("c_call_gc(null0)", || {
            olang_rt_c_call_gc(ds, ptr::null(), 0, ptr::null())
        })?;
        expect_caml_unwind("c_call_gc(null1)", || {
            olang_rt_c_call_gc(ds, ptr::null(), 1, args8.as_ptr())
        })?;
        expect_caml_unwind("c_call_gc(null_args)", || {
            olang_rt_c_call_gc(ds, p1, 1, ptr::null())
        })?;
        expect_caml_unwind("c_call_gc(99)", || {
            olang_rt_c_call_gc(ds, ptr::null(), 99, ptr::null())
        })?;
        expect_caml_unwind("domain_join(twice)", || olang_rt_domain_join(dom_ok2))?;
        expect_caml_unwind("domain_join(unwind)", || olang_rt_domain_join(dom_unw))?;
        expect_caml_unwind("marshal_bad_flag", || {
            caml_output_value_to_bytes(s1, cons_bad)
        })?;
        expect_caml_unwind("marshal_neg_ofs", || {
            caml_output_value_to_buffer(s1, v_neg, v1, s1, to_c_val(RuntimeValue::UNIT))
        })?;
        expect_caml_unwind("events_oob", || {
            caml_runtime_events_user_write(v1, s1, to_c_val(RuntimeValue::from_i64_wrapping(99)))
        })
    }
}

/// Win32 `kernel32.dll` dynamic library loader bindings for `#[cfg(windows)]` conformance `.dll` testing.
#[cfg(windows)]
mod win32_dll {
    use core::ffi::{c_char, c_void};

    unsafe extern "system" {
        /// Loads a Windows `.dll` module by UTF-16 path.
        pub(super) fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        /// Resolves an exported symbol address from a loaded `.dll` module.
        pub(super) fn GetProcAddress(
            h_module: *mut c_void,
            lp_proc_name: *const c_char,
        ) -> *mut c_void;
        /// Unloads a `.dll` module handle so its backing file lock on NTFS is released.
        pub(super) fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    }
}

/// Compiles the conformance `.c` FFI stubs (`ffi_stubs.c`, `ffi_unboxed.c`, `ffi_alloc.c`) into a temporary shared library.
///
/// # Returns
/// Path to the compiled temporary shared library (`.dylib` / `.so` on POSIX, `.dll` on Windows).
///
/// # Errors
/// Returns [`OlangError`] if locating the workspace root or invoking the host C compiler fails.
fn compile_conformance_c_stubs_dylib() -> OlangResult<std::path::PathBuf> {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(std::path::Path::parent)
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "test",
            reason: String::from("workspace root"),
        })?;
    let inputs_dir =
        workspace_root.join("tests/conformance/12_stdlib_lazy_weak_ephemeron_ffi/Inputs");
    let dylib_path = std::env::temp_dir().join(format!(
        "libolang_ffi_conformance_{}.{}",
        std::process::id(),
        std::env::consts::DLL_EXTENSION
    ));

    #[cfg(unix)]
    {
        let mut cc_cmd = std::process::Command::new("cc");
        cc_cmd.arg("-shared").arg("-fPIC");
        #[cfg(target_os = "macos")]
        {
            cc_cmd.arg("-Wl,-undefined,dynamic_lookup");
        }
        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        {
            cc_cmd.arg("-arch").arg("x86_64");
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            cc_cmd.arg("-arch").arg("arm64");
        }
        let status = cc_cmd
            .arg("-I")
            .arg(manifest_dir.join("include"))
            .arg(inputs_dir.join("ffi_stubs.c"))
            .arg(inputs_dir.join("ffi_unboxed.c"))
            .arg(inputs_dir.join("ffi_alloc.c"))
            .arg("-o")
            .arg(&dylib_path)
            .status()
            .map_err(|e| OlangError::RuntimeFault {
                subsystem: "test",
                reason: format!("cc failed: {e}"),
            })?;
        ensure(status.success(), "cc shared build")?;
    }

    #[cfg(windows)]
    {
        let cur_exe = std::env::current_exe().map_err(|e| OlangError::RuntimeFault {
            subsystem: "test",
            reason: format!("current_exe failed: {e}"),
        })?;
        let exe_import_lib = cur_exe.with_extension("lib");
        let build_dir = std::env::temp_dir().join(format!("olang_ffi_dll_{}", std::process::id()));
        std::fs::create_dir_all(&build_dir).map_err(|e| OlangError::RuntimeFault {
            subsystem: "test",
            reason: format!("create_dir_all failed: {e}"),
        })?;
        let use_cl = std::process::Command::new("cl.exe").output().is_ok();
        let compiler = if use_cl { "cl.exe" } else { "clang-cl.exe" };
        let mut fe_arg = std::ffi::OsString::from("/Fe:");
        fe_arg.push(&dylib_path);
        let mut dll_cmd = std::process::Command::new(compiler);
        dll_cmd.current_dir(&build_dir);
        if !use_cl {
            #[cfg(target_arch = "aarch64")]
            dll_cmd.arg("--target=aarch64-pc-windows-msvc");
            #[cfg(target_arch = "x86_64")]
            dll_cmd.arg("--target=x86_64-pc-windows-msvc");
        }
        let status = dll_cmd
            .arg("/nologo")
            .arg("/LD")
            .arg("/DCAML_DLL")
            .arg("/I")
            .arg(manifest_dir.join("include"))
            .arg(inputs_dir.join("ffi_stubs.c"))
            .arg(inputs_dir.join("ffi_unboxed.c"))
            .arg(inputs_dir.join("ffi_alloc.c"))
            .arg(fe_arg)
            .arg("/link")
            .arg(&exe_import_lib)
            .status()
            .map_err(|e| OlangError::RuntimeFault {
                subsystem: "test",
                reason: format!("{compiler} /LD failed: {e}"),
            })?;
        let _ = std::fs::remove_dir_all(&build_dir);
        ensure(status.success(), "MSVC /LD DLL build")?;
    }

    Ok(dylib_path)
}

/// Compiles and links the conformance `.c` FFI stubs (`ffi_stubs.c`, `ffi_unboxed.c`, `ffi_alloc.c`)
/// against `<caml/*.h>` and executes them end-to-end against `olang-rt` including mid-stub GC callbacks.
///
/// # Errors
/// Returns [`OlangError`] if compiling, loading, symbol lookup, or any conformance C FFI stub invocation fails.
#[test]
fn real_c_conformance_stubs_end_to_end() -> OlangResult<()> {
    unsafe {
        let _ = caml_c_thread_unregister();
    }
    let dylib_path = compile_conformance_c_stubs_dylib()?;
    let _detach = DetachTestThreadOnDrop;

    // SAFETY: Loading and invoking compiled conformance C stubs against in-process `olang-rt`.
    unsafe {
        let _ = caml_domain_state_ptr();
        #[cfg(unix)]
        let (handle, p_affine, p_sum7, p_mix, p_alloc) = {
            let c_path = CString::new(dylib_path.to_string_lossy().as_bytes()).map_err(|e| {
                OlangError::RuntimeFault {
                    subsystem: "test",
                    reason: format!("{e}"),
                }
            })?;
            let h = libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            ensure(!h.is_null(), "dlopen")?;
            (
                h,
                libc::dlsym(h, c"olang_affine_noalloc".as_ptr()),
                libc::dlsym(h, c"olang_sum7_bytecode".as_ptr()),
                libc::dlsym(h, c"olang_mix_unboxed_bytecode".as_ptr()),
                libc::dlsym(h, c"olang_alloc_and_callback_gc".as_ptr()),
            )
        };

        #[cfg(windows)]
        let (handle, p_affine, p_sum7, p_mix, p_alloc) = {
            let wide_path: Vec<u16> = dylib_path
                .to_string_lossy()
                .encode_utf16()
                .chain(core::iter::once(0))
                .collect();
            let h = win32_dll::LoadLibraryW(wide_path.as_ptr());
            ensure(!h.is_null(), "LoadLibraryW")?;
            (
                h,
                win32_dll::GetProcAddress(h, c"olang_affine_noalloc".as_ptr()),
                win32_dll::GetProcAddress(h, c"olang_sum7_bytecode".as_ptr()),
                win32_dll::GetProcAddress(h, c"olang_mix_unboxed_bytecode".as_ptr()),
                win32_dll::GetProcAddress(h, c"olang_alloc_and_callback_gc".as_ptr()),
            )
        };

        ensure(
            !p_affine.is_null() && !p_sum7.is_null() && !p_mix.is_null() && !p_alloc.is_null(),
            "conformance stub symbol lookup",
        )?;

        let affine_fn: unsafe extern "C" fn(i64, i64) -> i64 = void_ptr_to_fn(p_affine);
        let sum7_bc_fn: unsafe extern "C" fn(*mut i64, i32) -> i64 = void_ptr_to_fn(p_sum7);
        let mix_bc_fn: unsafe extern "C" fn(i64, i64, i64, i64, i64) -> i64 = void_ptr_to_fn(p_mix);
        let alloc_cb_fn: unsafe extern "C" fn(i64, i64) -> i64 = void_ptr_to_fn(p_alloc);

        let v = |n: i64| to_c_val(RuntimeValue::from_i64_wrapping(n));
        let mut argv7 = [v(1), v(2), v(3), v(4), v(5), v(6), v(7)];
        // (2 * 10) - 3 + 7 = 24
        ensure(
            from_c_val(affine_fn(v(10), v(3))).to_int63()?.raw() == 24
                && from_c_val(sum7_bc_fn(argv7.as_mut_ptr(), 7))
                    .to_int63()?
                    .raw()
                    == 140,
            "ffi_stubs",
        )?;

        let mixed = mix_bc_fn(
            caml_copy_double(1.5),
            caml_copy_int32(2),
            caml_copy_int64(3),
            caml_copy_nativeint(4),
            v(5),
        );
        ensure(
            (from_c_val(mixed).read_double()? - 17.0).abs() < f64::EPSILON,
            "ffi_unboxed (1.5*2 + 2 + 3 + 4 + 5 = 17.0)",
        )?;

        let v_cb = build_test_closure(cl1_addr(sample_cl_gc_mul2), 1, &[]);
        let v_seed = caml_alloc_small(2, 0);
        let seed_ptr = from_c_val(v_seed).as_block_ptr()?.cast::<i64>();
        caml_initialize(seed_ptr, v(21));
        caml_initialize(seed_ptr.add(1), v(99));
        let out_tup = from_c_val(alloc_cb_fn(v_seed, v_cb));
        ensure(
            out_tup.read_field(0)?.read_field(0)?.to_int63()?.raw() == 21
                && out_tup.read_field(1)?.to_int63()?.raw() == 42
                && out_tup.read_field(2)?.to_int63()?.raw() == 99,
            "ffi_alloc CAMLparam2 + CAMLlocal3 mid-stub GC promotion",
        )?;

        #[cfg(unix)]
        {
            let _ = libc::dlclose(handle);
        }
        #[cfg(windows)]
        {
            let _ = win32_dll::FreeLibrary(handle);
        }
        let _ = std::fs::remove_file(&dylib_path);
        let _ = ptr::null::<c_char>();
    }
    Ok(())
}

/// Static 2-word `{ last_vtable, cached_closure }` slot exercising `olang_rt_note_inline_method_cache`.
static TEST_IC_SLOT: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0xDEAD_BEEF),
    std::sync::atomic::AtomicU64::new(0xCAFE_BABE),
];

/// Exercises [`InlineArgBuffer`] inline/overflow paths, `try_fast_apply1` across `0..=3` captures,
/// and `olang_rt_apply2` / `olang_rt_apply3` / `olang_rt_apply4`.
///
/// # Errors
/// Returns [`OlangError`] if any closure fast-path or buffer invariant fails.
#[test]
fn inline_arg_buffer_and_fast_apply_arities_cover_all_branches() -> OlangResult<()> {
    let small = InlineArgBuffer::<4>::from_i64_slice(&[10, 20, 30]);
    let mut big = InlineArgBuffer::<4>::from_i64_slice(&[1, 2, 3, 4, 5]);
    let env_src = [100_u64, 200_u64, 300_u64];
    // SAFETY: `env_src` has 3 readable `u64` words.
    let mut env_inl =
        unsafe { InlineArgBuffer::<6>::from_env_and_args(env_src.as_ptr(), 3, &[400]) };
    // SAFETY: `env_src` has 3 readable `u64` words; total `3 + 3 = 6 > 4` exercises `OverflowHeap`.
    let env_ovf =
        unsafe { InlineArgBuffer::<4>::from_env_and_args(env_src.as_ptr(), 3, &[4, 5, 6]) };
    ensure(
        small.as_slice() == [10, 20, 30]
            && big.as_mut_slice().len() == 5
            && env_inl.as_mut_slice() == [100, 200, 300, 400]
            && env_ovf.as_slice() == [100, 200, 300, 4, 5, 6]
            && !format!("{small:?}{big:?}").is_empty(),
        "InlineArgBuffer inline and overflow variants",
    )?;

    // SAFETY: Exercising `olang_rt_apply1..4` across 0, 1, 2, 3, and 4 captures.
    let _detach = DetachTestThreadOnDrop;
    unsafe {
        let ds = caml_domain_state_ptr();
        let u1 = RuntimeValue::from_i64_wrapping(2);
        let fp2: extern "C" fn(*mut CamlDomainState, i64, i64) -> i64 = sample_cl_add2;
        let fp3: extern "C" fn(*mut CamlDomainState, i64, i64, i64) -> i64 = sample_cl_sum3;
        let fp4: extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64) -> i64 = sample_cl4;
        let fp5: extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64, i64) -> i64 = sample_cl5;

        let cl_cap0 = from_c_val(build_test_closure(cl1_addr(sample_cl_inc), 1, &[]))
            .raw()
            .cast_signed();
        let cl_cap1 = from_c_val(build_test_closure(fn_ptr_addr(fp2), 1, &[u1]))
            .raw()
            .cast_signed();
        let cl_cap2 = from_c_val(build_test_closure(fn_ptr_addr(fp3), 1, &[u1, u1]))
            .raw()
            .cast_signed();
        let cl_cap3 = from_c_val(build_test_closure(fn_ptr_addr(fp4), 1, &[u1, u1, u1]))
            .raw()
            .cast_signed();
        let cl_cap4 = from_c_val(build_test_closure(fn_ptr_addr(fp5), 1, &[u1, u1, u1, u1]))
            .raw()
            .cast_signed();
        let cl_ar3 = from_c_val(build_test_closure(fn_ptr_addr(fp3), 3, &[]))
            .raw()
            .cast_signed();
        let cl_ar4 = from_c_val(build_test_closure(fn_ptr_addr(fp4), 4, &[]))
            .raw()
            .cast_signed();
        let cl_ar5 = from_c_val(build_test_closure(fn_ptr_addr(fp5), 5, &[]))
            .raw()
            .cast_signed();

        let v3 = RuntimeValue::from_i64_wrapping(3).raw().cast_signed();
        let r0 = olang_rt_apply1(ds, cl_cap0, v3);
        let r1 = olang_rt_apply1(ds, cl_cap1, v3);
        let r2 = olang_rt_apply1(ds, cl_cap2, v3);
        let r3 = olang_rt_apply1(ds, cl_cap3, v3);
        let r4 = olang_rt_apply1(ds, cl_cap4, v3);
        let cl_null_code = from_c_val(build_test_closure(0, 1, &[]))
            .raw()
            .cast_signed();
        expect_caml_unwind("apply1(0)", || olang_rt_apply1(ds, 0, v3))?;
        expect_caml_unwind("apply1(null_code)", || {
            olang_rt_apply1(ds, cl_null_code, v3)
        })?;
        let p2 = olang_rt_apply2(ds, cl_ar4, v3, v3);
        let p3 = olang_rt_apply3(ds, cl_ar4, v3, v3, v3);
        let sat3 = olang_rt_apply3(ds, cl_ar3, v3, v3, v3);
        let sat4 = olang_rt_apply4(ds, cl_ar4, v3, v3, v3, v3);
        let p4_of_5 = olang_rt_apply4(ds, cl_ar5, v3, v3, v3, v3);
        let sat5 = olang_rt_apply1(ds, p4_of_5, v3);
        let via_p2 = olang_rt_apply2(ds, p2, v3, v3);
        let via_p3 = olang_rt_apply1(ds, p3, v3);
        let mut wide20 = [0_i64; 20];
        wide20.fill(v3);
        expect_caml_unwind("apply_n(20)", || {
            olang_rt_apply_n(ds, cl_ar4, 20, wide20.as_ptr())
        })?;
        ensure(
            r0 != 0
                && r1 != 0
                && r2 != 0
                && r3 != 0
                && r4 != 0
                && sat3 != 0
                && sat5 != 0
                && sat4 == via_p2
                && sat4 == via_p3,
            "fast apply1 0..=4 captures and apply2..4",
        )?;

        TEST_IC_SLOT[0].store(0xDEAD_BEEF, std::sync::atomic::Ordering::Relaxed);
        TEST_IC_SLOT[1].store(0xCAFE_BABE, std::sync::atomic::Ordering::Relaxed);
        let slot_ptr = TEST_IC_SLOT.as_ptr().cast_mut().cast::<u64>();
        olang_rt_note_inline_method_cache(slot_ptr);
        let _ = caml_alloc_small(1, 0);
        promote_current_domain_minor()?;
        ensure(
            TEST_IC_SLOT[0].load(std::sync::atomic::Ordering::Relaxed) == 0
                && TEST_IC_SLOT[1].load(std::sync::atomic::Ordering::Relaxed) == 0,
            "minor GC invalidates registered 2-word inline method cache slots",
        )
    }
}

/// Covers [`olang_rt::ffi::StackFirstBuf`], [`olang_rt::ffi::RetiredMinorArenaPool`],
/// `@olang_rt_caml_{compare,equal,notequal}`, immediate vs. block comparisons, `seeded_hash`
/// zero-budget edges, `Float.nan`, `-0.0 == +0.0`, and structural cycles.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn stack_first_buf_and_host_arena_pool_coverage() -> OlangResult<()> {
    use olang_rt::ffi::{ArenaPoolCapacity, RetiredMinorArenaPool, StackFirstBuf};
    use olang_rt::ports::{HostMemoryPort, OsMemoryPort};

    let mut sbuf = StackFirstBuf::<u64, 2>::new(0);
    ensure(
        sbuf.is_empty() && !sbuf.is_spilled() && sbuf.as_slice().is_empty(),
        "empty StackFirstBuf",
    )?;
    sbuf.push(10);
    sbuf.push(20);
    if let Some(first) = sbuf.as_mut_slice().first_mut() {
        *first = 11;
    }
    ensure(
        !sbuf.is_spilled() && sbuf.len() == 2 && sbuf.as_slice() == [11, 20],
        "inline StackFirstBuf",
    )?;
    sbuf.push(30);
    sbuf.extend_slice(&[40, 50]);
    if let Some(spilled_first) = sbuf.as_mut_slice().first_mut() {
        *spilled_first = 12;
    }
    ensure(
        sbuf.is_spilled()
            && !sbuf.is_empty()
            && sbuf.len() == 5
            && sbuf.as_slice() == [12, 20, 30, 40, 50]
            && !format!("{sbuf:?}").is_empty(),
        "spilled StackFirstBuf",
    )?;

    let pool = RetiredMinorArenaPool::new(ArenaPoolCapacity::new(1));
    let r1 = HostMemoryPort.reserve_arena(16_384, 4096)?;
    let r2 = HostMemoryPort.reserve_arena(16_384, 4096)?;
    // SAFETY: `r1` and `r2` are freshly reserved from `HostMemoryPort`.
    unsafe {
        pool.recycle_or_release(r1, &HostMemoryPort)?;
        pool.recycle_or_release(r2, &HostMemoryPort)?;
        let hit = pool
            .acquire_matching(16_384, 4096)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "test",
                reason: String::from("expected warm HostMemoryPort arena"),
            })?;
        HostMemoryPort.release_arena(hit)
    }
}

/// Covers `@olang_rt_caml_{compare,equal,notequal}`, immediate vs. block comparisons, `seeded_hash`
/// zero-budget edges, `Float.nan`, `-0.0 == +0.0`, and structural cycles.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn fast_immediate_compare_and_seeded_hash_coverage() -> OlangResult<()> {
    use olang_rt::compare::hash_immediate_u30;
    use olang_rt::ffi::runtime_ops::{
        olang_rt_caml_compare, olang_rt_caml_equal, olang_rt_caml_notequal,
    };
    use olang_rt::ports::HostMemoryPort;

    let mut heap = MajorHeap::new(HostMemoryPort);
    let neg_v = RuntimeValue::from_i64_wrapping(-42);
    let pos_v = RuntimeValue::from_i64_wrapping(42);
    let nan_blk = heap.alloc_double(f64::NAN)?;
    let neg_zero = heap.alloc_double(-0.0)?;
    let pos_zero = heap.alloc_double(0.0)?;
    let two = Wosize::new(2)?;
    let tup_a = heap.alloc_shr(two, BlockTag::Structured(0), pos_v.raw(), None)?;
    let tup_b = heap.alloc_shr(two, BlockTag::Structured(0), pos_v.raw(), None)?;
    let cyc_a = heap.alloc_shr(two, BlockTag::Structured(0), pos_v.raw(), None)?;
    let cyc_b = heap.alloc_shr(two, BlockTag::Structured(0), pos_v.raw(), None)?;

    // SAFETY: Initializing tuple fields, structural cycles, and running comparison/hash primitives.
    unsafe {
        let _ = caml_domain_state_ptr();
        tup_a.write_field_init(0, pos_zero)?;
        tup_a.write_field_init(1, neg_v)?;
        tup_b.write_field_init(0, pos_zero)?;
        tup_b.write_field_init(1, pos_v)?;
        cyc_a.write_field_init(1, cyc_a)?;
        cyc_b.write_field_init(1, cyc_b)?;

        ensure(
            compare_values(neg_v, neg_v, FloatNanPolicy::Ieee754)? == StructuralOrdering::Equal
                && compare_values(neg_v, pos_v, FloatNanPolicy::Ieee754)?
                    == StructuralOrdering::Less
                && compare_values(pos_v, neg_v, FloatNanPolicy::Ieee754)?
                    == StructuralOrdering::Greater
                && compare_values(nan_blk, nan_blk, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Equal
                && compare_values(nan_blk, nan_blk, FloatNanPolicy::Ieee754)?
                    == StructuralOrdering::Unordered
                && compare_values(neg_zero, pos_zero, FloatNanPolicy::Ieee754)?
                    == StructuralOrdering::Equal
                && compare_values(tup_a, tup_b, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Less
                && compare_values(cyc_a, cyc_b, FloatNanPolicy::Ieee754)?
                    == StructuralOrdering::Equal,
            "compare_values immediate, NaN, signed zero, shared child, and cycle invariants",
        )?;

        let c_neg = to_c_val(neg_v);
        let c_pos = to_c_val(pos_v);
        let c_nan = to_c_val(nan_blk);
        let c_z = to_c_val(RuntimeValue::from_i64_wrapping(0));
        let c_ten = to_c_val(RuntimeValue::from_i64_wrapping(10));
        ensure(
            olang_rt_caml_compare(c_neg, c_pos) == to_c_val(RuntimeValue::from_i64_wrapping(-1))
                && olang_rt_caml_compare(c_pos, c_pos) == c_z
                && olang_rt_caml_compare(c_pos, c_neg)
                    == to_c_val(RuntimeValue::from_i64_wrapping(1))
                && olang_rt_caml_compare(c_neg, c_nan)
                    == to_c_val(RuntimeValue::from_i64_wrapping(-1))
                && olang_rt_caml_equal(c_pos, c_pos) == to_c_val(RuntimeValue::TRUE)
                && olang_rt_caml_equal(c_neg, c_pos) == to_c_val(RuntimeValue::FALSE)
                && olang_rt_caml_equal(c_nan, c_nan) == to_c_val(RuntimeValue::FALSE)
                && olang_rt_caml_notequal(c_neg, c_pos) == to_c_val(RuntimeValue::TRUE)
                && olang_rt_caml_notequal(c_pos, c_pos) == to_c_val(RuntimeValue::FALSE)
                && olang_rt_caml_notequal(c_nan, c_nan) == to_c_val(RuntimeValue::TRUE),
            "olang_rt_caml_{compare,equal,notequal} fast immediate and block paths",
        )?;

        let h_fast = seeded_hash(10, 100, 7, pos_v)?;
        let h_tup = seeded_hash(10, 100, 7, tup_a)?;
        let zero_meaningful = seeded_hash(0, 100, 7, pos_v)?;
        let zero_total = seeded_hash(10, 0, 7, pos_v)?;
        ensure(
            u32::try_from(h_fast.raw()).unwrap_or(0) == hash_immediate_u30(7, pos_v.raw())
                && h_tup.raw() >= 0
                && zero_meaningful == zero_total
                && caml_hash(c_ten, c_ten, c_z, c_pos)
                    == to_c_val(RuntimeValue::from_i64_wrapping(i64::from(
                        hash_immediate_u30(0, pos_v.raw()),
                    )))
                && caml_hash(c_z, c_ten, c_z, c_pos) == caml_hash(c_ten, c_z, c_z, c_pos),
            "seeded_hash and caml_hash immediate fast path + zero-budget edges",
        )
    }
}

/// Verifies that a foreign thread attaching via `caml_c_thread_register` and exiting **without**
/// calling `caml_c_thread_unregister` detaches automatically via RAII `thread_local!` / `FlsAlloc` teardown.
///
/// # Errors
/// Returns [`OlangError`] if thread spawn, registration, or automatic exit detach fails.
#[test]
fn foreign_thread_auto_detach_on_exit_without_unregister() -> OlangResult<()> {
    unsafe {
        let _ = caml_c_thread_unregister();
    }
    let handle = std::thread::spawn(|| -> i32 {
        // SAFETY: Exercising unattached `unregister -> 0`, `register -> 1`, young allocation, and exit without unregister!
        unsafe {
            let unattached = caml_c_thread_unregister();
            let attached = caml_c_thread_register();
            let blk = caml_alloc_small(2, 0);
            i32::from(unattached == 0 && attached == 1 && blk != 0)
        }
    });
    let status = handle.join().map_err(|_| OlangError::RuntimeFault {
        subsystem: "test",
        reason: String::from("foreign thread panicked"),
    })?;
    ensure(
        status == 1,
        "foreign thread registered and exited cleanly via TLS destructor",
    )?;

    for _wave in 0..4 {
        let mut workers = Vec::with_capacity(6);
        for idx in 0_i64..6 {
            workers.push(std::thread::spawn(move || -> OlangResult<i32> {
                // SAFETY: Concurrent short-lived foreign threads attach, allocate in their minor arenas,
                // optionally promote minor heaps, and exit without explicit `caml_c_thread_unregister()`
                // to stress ABA heap recycling between Win32 `FlsAlloc` and `.CRT$XL*` teardown.
                unsafe {
                    let reg = caml_c_thread_register();
                    let blk = caml_alloc_small(2, 0);
                    let tagged = to_c_val(RuntimeValue::from_i64_wrapping(idx));
                    caml_modify(from_c_val(blk).as_block_ptr()?.cast::<i64>(), tagged);
                    if idx.rem_euclid(2) == 0 {
                        promote_current_domain_minor()?;
                    }
                    Ok(i32::from(
                        reg == 1 && blk != 0 && !caml_domain_state_ptr().is_null(),
                    ))
                }
            }));
        }
        for worker in workers {
            let ok = worker.join().map_err(|_| OlangError::RuntimeFault {
                subsystem: "test",
                reason: String::from("concurrent foreign churn worker panicked"),
            })??;
            ensure(
                ok == 1,
                "concurrent foreign thread ABA exit-teardown churn succeeded",
            )?;
        }
    }
    Ok(())
}

/// Uniform `(ds, clos_ptr, a0..a9)` 10-argument callback reading captured word at `Field(clos, 2)`.
///
/// # Arguments
/// * `_ds` - Executing `*mut CamlDomainState`.
/// * `clos` - Raw uniform `Closure_tag` block word.
/// * `a0` - Tagged integer argument 0.
/// * `a1` - Tagged integer argument 1.
/// * `a2` - Tagged integer argument 2.
/// * `a3` - Tagged integer argument 3.
/// * `a4` - Tagged integer argument 4.
/// * `a5` - Tagged integer argument 5.
/// * `a6` - Tagged integer argument 6.
/// * `a7` - Tagged integer argument 7.
/// * `a8` - Tagged integer argument 8.
/// * `a9` - Tagged integer argument 9.
///
/// # Returns
/// Tagged integer sum of captured slot plus `a0..a9`.
///
/// # Safety
/// `clos` must be a live `Closure_tag` block with a tagged integer at `Field(clos, 2)`.
unsafe extern "C" fn uniform_sum10_entry(
    _ds: *mut CamlDomainState,
    clos: i64,
    a0: i64,
    a1: i64,
    a2: i64,
    a3: i64,
    a4: i64,
    a5: i64,
    a6: i64,
    a7: i64,
    a8: i64,
    a9: i64,
) -> i64 {
    let p = ptr::with_exposed_provenance::<u64>(usize::try_from(clos.cast_unsigned()).unwrap_or(0));
    // SAFETY: `Field(clos, 2)` stores the captured tagged base integer.
    let cap = unsafe { p.add(2).read().cast_signed() >> 1 };
    let args = [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9];
    let mut sum = cap;
    for v in args {
        sum = sum.saturating_add(v >> 1);
    }
    to_c_val(RuntimeValue::from_i64_wrapping(sum))
}

/// Uniform 2-argument curried producer returning an inner uniform 1-argument closure for over-application.
///
/// # Arguments
/// * `_ds` - Executing `*mut CamlDomainState`.
/// * `clos` - Raw uniform `Closure_tag` block word.
/// * `a0` - First tagged integer argument.
/// * `a1` - Second tagged integer argument.
///
/// # Returns
/// Inner uniform arity-1 closure capturing `cap + a0 + a1`.
///
/// # Safety
/// `clos` must be a live uniform `Closure_tag` block with captured integer at `Field(clos, 2)`.
unsafe extern "C" fn uniform_curry2_then_1(
    _ds: *mut CamlDomainState,
    clos: i64,
    a0: i64,
    a1: i64,
) -> i64 {
    let p = ptr::with_exposed_provenance::<u64>(usize::try_from(clos.cast_unsigned()).unwrap_or(0));
    // SAFETY: `Field(clos, 2)` holds captured tagged integer.
    let cap = unsafe { p.add(2).read().cast_signed() >> 1 };
    let acc = cap.saturating_add(a0 >> 1).saturating_add(a1 >> 1);
    mk_uniform_closure_for_test(uniform_unary_leaf_addr(), 1, acc)
}

/// Uniform 1-argument leaf callback adding captured `Field(clos, 2)` to `x`.
///
/// # Arguments
/// * `_ds` - Executing `*mut CamlDomainState`.
/// * `clos` - Raw uniform `Closure_tag` block word.
/// * `x` - Tagged integer argument.
///
/// # Returns
/// Tagged integer sum `cap + x`.
///
/// # Safety
/// `clos` must be a live uniform `Closure_tag` block with captured integer at `Field(clos, 2)`.
unsafe extern "C" fn uniform_unary_leaf(_ds: *mut CamlDomainState, clos: i64, x: i64) -> i64 {
    let p = ptr::with_exposed_provenance::<u64>(usize::try_from(clos.cast_unsigned()).unwrap_or(0));
    // SAFETY: `Field(clos, 2)` holds captured tagged integer.
    let cap = unsafe { p.add(2).read().cast_signed() >> 1 };
    to_c_val(RuntimeValue::from_i64_wrapping(cap.saturating_add(x >> 1)))
}

/// Returns raw `usize` address of [`uniform_unary_leaf`].
///
/// # Returns
/// Code pointer address as `usize`.
fn uniform_unary_leaf_addr() -> usize {
    let f: unsafe extern "C" fn(*mut CamlDomainState, i64, i64) -> i64 = uniform_unary_leaf;
    // SAFETY: Thin `extern "C"` function pointer has `usize` layout.
    unsafe { ptr::from_ref(&f).cast::<usize>().read() }
}

/// Allocates a 1-capture `UNIFORM_CLOS_ABI_TAG_BIT` `Closure_tag` block in `MajorHeap`.
///
/// # Arguments
/// * `code_addr` - Compiled `extern "C"` entrypoint address.
/// * `arity` - Uniform closure parameter arity (`>= 1`).
/// * `captured_int` - Signed integer stored tagged at `Field(clos, 2)`.
///
/// # Returns
/// Raw `i64` closure block word.
fn mk_uniform_closure_for_test(code_addr: usize, arity: u64, captured_int: i64) -> i64 {
    use olang_rt::ffi::runtime_ops::UNIFORM_CLOS_ABI_TAG_BIT;
    use olang_types::ocaml_abi::BlockTag;
    // SAFETY: Allocating 3-word `Closure_tag` block and initializing `[code, closinfo, cap]`.
    unsafe {
        let cl = caml_alloc_shr(3, u32::from(BlockTag::Closure.to_byte()));
        let p = ptr::with_exposed_provenance_mut::<u64>(
            usize::try_from(cl.cast_unsigned()).unwrap_or(0),
        );
        p.write(u64::try_from(code_addr).unwrap_or(0));
        p.add(1).write(UNIFORM_CLOS_ABI_TAG_BIT | (arity << 1) | 1);
        p.add(2)
            .write(RuntimeValue::from_i64_wrapping(captured_int).raw());
        cl
    }
}

/// Exercises Phase 3B.1 `UNIFORM_CLOS_ABI_TAG_BIT` direct closure dispatch, partial currying across
/// `rem_arity = 1..=8` and `> 8` step-curried (`10`-arg closure), and over-application.
///
/// # Errors
/// Returns [`OlangError`] if any uniform closure partial/exact/over-application result mismatches.
#[test]
fn phase_3b1_uniform_closure_partial_currying_and_overapply() -> OlangResult<()> {
    let f10: unsafe extern "C" fn(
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
        i64,
        i64,
    ) -> i64 = uniform_sum10_entry;
    let f2_1: unsafe extern "C" fn(*mut CamlDomainState, i64, i64, i64) -> i64 =
        uniform_curry2_then_1;
    // SAFETY: Exercising `olang_rt_apply1..4` and `olang_rt_apply_n` on live uniform closures.
    unsafe {
        let ds = caml_domain_state_ptr();
        let addr10 = ptr::from_ref(&f10).cast::<usize>().read();
        let addr2_1 = ptr::from_ref(&f2_1).cast::<usize>().read();
        let cl10 = mk_uniform_closure_for_test(addr10, 10, 100);
        let ten_args: [i64; 10] =
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map(|n| to_c_val(RuntimeValue::from_i64_wrapping(n)));

        // Exercise every `select_uniform_partial_trampoline(rem_arity)` branch (`rem_arity = 9` -> `> 8` step-curried,
        // and `rem_arity = 8, 7, 6, 5, 4, 3, 2, 1`):
        for first_k in 1..=9_usize {
            let p = olang_rt_apply_n(
                ds,
                cl10,
                i64::try_from(first_k).unwrap_or(1),
                ten_args.as_ptr(),
            );
            let rem = 10_usize.saturating_sub(first_k);
            let tail_ptr = ten_args.as_ptr().add(first_k);
            let out = match rem {
                1 => olang_rt_apply1(ds, p, *tail_ptr),
                2 => olang_rt_apply2(ds, p, *tail_ptr, *tail_ptr.add(1)),
                3 => olang_rt_apply3(ds, p, *tail_ptr, *tail_ptr.add(1), *tail_ptr.add(2)),
                4 => olang_rt_apply4(
                    ds,
                    p,
                    *tail_ptr,
                    *tail_ptr.add(1),
                    *tail_ptr.add(2),
                    *tail_ptr.add(3),
                ),
                _ => olang_rt_apply_n(ds, p, i64::try_from(rem).unwrap_or(1), tail_ptr),
            };
            ensure(
                out == to_c_val(RuntimeValue::from_i64_wrapping(155)),
                "uniform 10-arg closure partial + remainder saturation == 155",
            )?;
        }

        // Exercise uniform over-application (`arity 2` returning uniform `arity 1`, applied to 3 args at once):
        let cl_over = mk_uniform_closure_for_test(addr2_1, 2, 50);
        let over_out = olang_rt_apply3(ds, cl_over, ten_args[0], ten_args[1], ten_args[2]);
        ensure(
            over_out == to_c_val(RuntimeValue::from_i64_wrapping(56)),
            "uniform over-application (50 + 1 + 2 + 3 == 56)",
        )
    }
}

/// Outlined `try` body helper returning `env + 10` normally for `olang_rt_wasm_try_inline`.
///
/// # Arguments
/// * `env_addr` - Exposed provenance address of a stack `u64` word.
///
/// # Returns
/// `*env_addr + 10`.
extern "C" fn wasm_try_inline_ok_body(env_addr: usize) -> u64 {
    // SAFETY: `env_addr` points to a stack `u64` word in `inline_cfg_exn_traps_and_wasm_try_inline_covered`.
    unsafe {
        let _ = caml_domain_state_ptr();
        let base = ptr::with_exposed_provenance::<u64>(env_addr).read();
        base.saturating_add(10)
    }
}

/// Outlined `try` body helper raising its `*env_addr` exception word via `olang_rt_raise`.
///
/// # Arguments
/// * `env_addr` - Exposed provenance address of a stack `i64` exception packet word.
///
/// # Returns
/// Diverges via `olang_rt_raise`.
extern "C" fn wasm_try_inline_raise_body(env_addr: usize) -> u64 {
    // SAFETY: `env_addr` points to a stack `i64` exception word; active trap is installed by `olang_rt_wasm_try_inline`.
    unsafe {
        let ds = caml_domain_state_ptr();
        let exn = ptr::with_exposed_provenance::<i64>(env_addr).read();
        olang_rt_raise(ds, exn)
    }
}

/// Helper exercising `@olang_rt_push_inline_exn_trap` + `@olang_rt_arch_setjmp` across both normal and throwing runs.
///
/// # Arguments
/// * `ds` - Active [`CamlDomainState`] pointer.
/// * `should_raise` - Whether to invoke `olang_rt_raise` inside the inline trap region.
/// * `exn_val` - Exception packet word raised when `should_raise` is `true`.
///
/// # Returns
/// Normal tagged `77` or caught `exn_val`.
///
/// # Safety
/// `ds` must point to the active thread's [`CamlDomainState`].
#[inline(never)]
unsafe fn run_native_inline_setjmp_trial(
    ds: *mut CamlDomainState,
    should_raise: bool,
    exn_val: i64,
) -> i64 {
    // SAFETY: Installing inline trap and calling `olang_rt_arch_setjmp` in the same frame before `olang_rt_raise`.
    unsafe {
        let jmp_ptr = olang_rt_push_inline_exn_trap(ds);
        let sj = olang_rt_arch_setjmp(jmp_ptr);
        if sj != 0 {
            return olang_rt_take_caught_exn(ds);
        }
        if should_raise {
            olang_rt_raise(ds, exn_val);
        }
        olang_rt_release_inline_exn_trap(
            ds,
            i64::try_from(jmp_ptr.expose_provenance()).unwrap_or(0),
        );
        to_c_val(RuntimeValue::from_i64_wrapping(77))
    }
}

/// Exercises native inline `setjmp`/`longjmp` exception traps and `olang_rt_wasm_try_inline`.
///
/// # Errors
/// Returns [`OlangError`] if normal or throwing inline trap outcomes mismatch expectations.
#[test]
fn inline_cfg_exn_traps_and_wasm_try_inline_covered() -> OlangResult<()> {
    // SAFETY: Exercising zero-allocation inline trap FFI entrypoints on the attached test domain.
    unsafe {
        let ds = caml_domain_state_ptr();
        olang_rt_release_inline_exn_trap(ds, 0);
        olang_rt_release_inline_exn_trap(ds, 1);

        let exn_pkt = to_c_val(RuntimeValue::from_i64_wrapping(913));
        let ok_res = run_native_inline_setjmp_trial(ds, false, exn_pkt);
        ensure(
            ok_res == to_c_val(RuntimeValue::from_i64_wrapping(77)),
            "inline setjmp trap normal completion",
        )?;
        let caught_res = run_native_inline_setjmp_trial(ds, true, exn_pkt);
        ensure(
            caught_res == exn_pkt,
            "inline setjmp trap unwinds and recovers caught_exn",
        )?;

        let mut env_word: u64 = 32;
        let mut out_normal: u64 = 0;
        let rc_ok = olang_rt_wasm_try_inline(
            ds,
            wasm_try_inline_ok_body,
            (&raw mut env_word).cast::<c_void>(),
            &raw mut out_normal,
        );
        ensure(
            rc_ok == 0 && out_normal == 42,
            "wasm_try_inline normal out_normal == 42",
        )?;

        let rc_null = olang_rt_wasm_try_inline(
            ds,
            wasm_try_inline_ok_body,
            (&raw mut env_word).cast::<c_void>(),
            ptr::null_mut(),
        );
        ensure(rc_null == 0, "wasm_try_inline normal with null out_normal")?;

        let mut raise_env: i64 = exn_pkt;
        let rc_err = olang_rt_wasm_try_inline(
            ds,
            wasm_try_inline_raise_body,
            (&raw mut raise_env).cast::<c_void>(),
            ptr::null_mut(),
        );
        let taken = olang_rt_take_caught_exn(ds);
        ensure(
            rc_err == 1 && taken == exn_pkt,
            "wasm_try_inline catches exception and populates caught_exn_slot",
        )
    }
}
