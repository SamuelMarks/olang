// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Structural `compare`, Murmur3 `seeded_hash`, `Marshal` (`OSEC-2026-23`), and `Runtime_events` (`OSEC-2026-25`/`26`).

use olang_error::{OlangError, OlangResult};
use olang_rt::compare::{
    CAML_CUSTOM_UNORDERED, CustomFixedLength, CustomOperations, FloatNanPolicy, StructuralOrdering,
    canonical_float_hash_bits, compare_f64, compare_values, murmur3_hash_bytes, seeded_hash,
};
use olang_rt::ffi::from_c_val;
use olang_rt::gc_major::MajorHeap;
use olang_rt::marshal::{
    MARSHAL_HEADER_BYTES, MARSHAL_MAGIC_BIG, MARSHAL_MAGIC_SMALL, MAX_MARSHAL_BLOCK_WOSIZE,
    MAX_MARSHAL_DATA_BYTES, MAX_MARSHAL_OBJECTS, MarshalClosureMode, MarshalCompatMode,
    MarshalOptions, MarshalSharingMode, alloc_boxed_int32, alloc_boxed_int64,
    alloc_boxed_nativeint, encode_big_header, marshal_data_size, marshal_to_buffer, marshal_to_vec,
    parse_header, unmarshal_from_slice,
};
use olang_rt::runtime_events::{
    DecodedRuntimeEvent, DomainEventRing, EVENT_KIND_COUNTER, EVENT_KIND_LIFECYCLE,
    EVENT_KIND_USER, LifecycleKind, MAX_COUNTER_ORDINAL, MAX_PHASE_ORDINAL, MAX_RING_WORDS,
    MAX_USER_PAYLOAD_BYTES, PhaseEdge, RingStatus, RingViewSnapshot, RuntimeEventsHub,
    emit_header_checked, pack_event_header, poll_ring_slice, validate_ring_view,
};
use olang_rt::value::{CONT_TAG_BYTE, RuntimeValue};
use olang_types::ocaml_abi::{BlockTag, OcamlInt63, Wosize};
use std::ptr;

/// # Arguments
/// * `cond` - Condition expected to hold.
/// * `msg` - Diagnostic failure message.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `!cond`.
pub(super) fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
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
pub(super) unsafe extern "C" fn test_custom_cmp(v1: i64, v2: i64) -> i32 {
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
pub(super) unsafe extern "C" fn test_custom_cmp_ext(v1: i64, v2: i64) -> i32 {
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
pub(super) const unsafe extern "C" fn test_custom_hash(v: i64) -> i64 {
    let u = v.cast_unsigned();
    // SAFETY: Word 1 holds payload (`usize == u64` on 64-bit host tests; `from_ne_bytes` is const).
    let p = ptr::with_exposed_provenance::<u64>(usize::from_ne_bytes(u.to_ne_bytes()));
    let w = unsafe { p.add(1).read() } ^ 0x55;
    w.cast_signed()
}

/// Custom vtable WITH `compare`, `compare_ext`, and `hash`.
pub(super) static TEST_CUSTOM_OPS_A: CustomOperations = CustomOperations {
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
pub(super) static TEST_CUSTOM_OPS_B: CustomOperations = CustomOperations {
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
pub(super) static TEST_CUSTOM_OPS_NULL_ID: CustomOperations = CustomOperations {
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
pub(super) fn compare_scalars_floats_and_murmur3_tails() -> OlangResult<()> {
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
pub(super) fn compare_blocks_cycles_and_custom_hooks() -> OlangResult<()> {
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
pub(super) fn compare_custom_hooks_and_seeded_hash() -> OlangResult<()> {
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
pub(super) fn seeded_hash_depth_and_node_budgets() -> OlangResult<()> {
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
pub(super) fn marshal_roundtrip_sharing_cycles_and_closures() -> OlangResult<()> {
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
pub(super) unsafe fn verify_marshal_closure_and_buffer_edges(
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
pub(super) fn make_synthetic_marshal_frame(nobj: u32, payload: &[u8]) -> Vec<u8> {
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
pub(super) fn marshal_encoder_error_checks() -> OlangResult<()> {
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
pub(super) fn marshal_osec_2026_23_adversarial_frames() -> OlangResult<()> {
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
pub(super) fn runtime_events_ring_wrap_and_hub_cursors() -> OlangResult<()> {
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
pub(super) fn runtime_events_hub_cursors() -> OlangResult<()> {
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
pub(super) fn runtime_events_osec_2026_25_26_adversarial_views() -> OlangResult<()> {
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
pub(super) fn runtime_events_osec_2026_25_26_poll_rejections() -> OlangResult<()> {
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
pub(super) fn runtime_events_osec_2026_25_26_cursor_and_subid_rejections() -> OlangResult<()> {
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

/// Executes all `services_hash_marshal_events` test stages sequentially on the active test thread.
///
/// # Errors
/// Returns [`OlangError`] if any sub-test fails.
pub(super) fn run_services_hash_marshal_events_suite() -> OlangResult<()> {
    compare_scalars_floats_and_murmur3_tails()?;
    compare_blocks_cycles_and_custom_hooks()?;
    compare_custom_hooks_and_seeded_hash()?;
    seeded_hash_depth_and_node_budgets()?;
    marshal_roundtrip_sharing_cycles_and_closures()?;
    marshal_encoder_error_checks()?;
    marshal_osec_2026_23_adversarial_frames()?;
    runtime_events_ring_wrap_and_hub_cursors()?;
    runtime_events_hub_cursors()?;
    runtime_events_osec_2026_25_26_adversarial_views()?;
    runtime_events_osec_2026_25_26_poll_rejections()?;
    runtime_events_osec_2026_25_26_cursor_and_subid_rejections()
}
