// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: docs/specs/08-runtime-representation-and-ffi.md
//! Phase 2D `<caml/intext.h>` float/sharing/custom streaming codecs and `OSEC-2026-23` adversarial decoder guards.

use super::p2d_marshal_custom_and_code_tables::{
    P2D_BAD_FIXED_OPS, P2D_FAULT_OPS, P2D_FIXED_OPS, P2D_NEG_FIXED_OPS, P2D_NO_DESER_OPS,
    P2D_NO_SER_OPS, P2D_NULL_ID_OPS, P2D_VAR_OPS, P2dVarCustomPayload, check, make_big_frame,
    make_small_frame, p2d_fault_deserialize, p2d_fault_serialize,
};
use olang_error::OlangResult;
use olang_rt::compare::{
    CustomOperations, FloatNanPolicy, StructuralOrdering, compare_values, seeded_hash,
};
use olang_rt::gc_major::MajorHeap;
use olang_rt::marshal::{
    CODE_BLOCK32, CODE_BLOCK64, CODE_CODEPOINTER, CODE_CUSTOM, CODE_CUSTOM_FIXED, CODE_CUSTOM_LEN,
    CODE_DOUBLE_ARRAY8_BIG, CODE_DOUBLE_ARRAY8_LITTLE, CODE_DOUBLE_ARRAY32_BIG,
    CODE_DOUBLE_ARRAY32_LITTLE, CODE_DOUBLE_ARRAY64_BIG, CODE_DOUBLE_ARRAY64_LITTLE,
    CODE_DOUBLE_BIG, CODE_DOUBLE_LITTLE, CODE_INFIXPOINTER, CODE_INT8, CODE_INT16, CODE_INT32,
    CODE_INT64, CODE_SHARED8, CODE_SHARED16, CODE_SHARED32, CODE_SHARED64, CODE_STRING8,
    CODE_STRING32, MARSHAL_HEADER_BYTES, MAX_MARSHAL_BLOCK_WOSIZE, MAX_MARSHAL_DATA_BYTES,
    MAX_MARSHAL_OBJECTS, MarshalClosureMode, MarshalCompatMode, MarshalOptions, MarshalSharingMode,
    PREFIX_SMALL_BLOCK, PREFIX_SMALL_INT, PREFIX_SMALL_STRING, alloc_boxed_int32,
    alloc_boxed_int64, alloc_boxed_nativeint, compute_code_table_digest, encode_big_header,
    lookup_custom_operations_by_id, marshal_to_buffer, marshal_to_vec, parse_header,
    register_code_table, register_custom_operations_table, unmarshal_from_slice,
    unregister_code_table, unregister_custom_operations_by_id,
};
use olang_rt::ports::HostMemoryPort;
use olang_rt::value::{CLOSURE_TAG_BYTE, CONT_TAG_BYTE, OBJECT_TAG_BYTE, RuntimeValue};
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, Wosize};
use std::ffi::CString;
use std::ptr;

/// Exercises `CODE_DOUBLE_BIG`/`LITTLE` and `CODE_DOUBLE_ARRAY{8,32,64}_{BIG,LITTLE}` across both endiannesses.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
#[test]
fn intext_doubles_and_double_arrays_both_endiannesses() -> OlangResult<()> {
    let mut heap = MajorHeap::new(HostMemoryPort);
    let opts = MarshalOptions::default();

    let d_box = heap.alloc_double(-12.75)?;
    let arr_small = heap.alloc_shr(Wosize::new(2)?, BlockTag::DoubleArray, 0, None)?;
    let arr_large = heap.alloc_shr(Wosize::new(260)?, BlockTag::DoubleArray, 0, None)?;
    // SAFETY: Populating and round-tripping float scalar and 2- & 260-element float arrays.
    unsafe {
        arr_small.write_double_field(0, 1.5)?;
        arr_small.write_double_field(1, -4.25)?;
        for idx in 0..260 {
            arr_large.write_double_field(idx, 2.5)?;
        }
        let wb = marshal_to_vec(d_box, opts)?;
        let ws = marshal_to_vec(arr_small, opts)?;
        let wl = marshal_to_vec(arr_large, opts)?;
        check(
            unmarshal_from_slice(&wb, 0, &mut heap)?
                .read_double()?
                .to_bits()
                == (-12.75_f64).to_bits()
                && unmarshal_from_slice(&ws, 0, &mut heap)?
                    .read_double_field(1)?
                    .to_bits()
                    == (-4.25_f64).to_bits()
                && unmarshal_from_slice(&wl, 0, &mut heap)?
                    .read_header()?
                    .wosize_words
                    == 260,
            "native float and float array roundtrips",
        )?;
    }

    // Explicitly decode ALL 8 IEEE-754 wire opcodes (both BIG and LITTLE endian!):
    let sample = 6.125_f64;
    let be = sample.to_bits().to_be_bytes();
    let le = sample.to_bits().to_le_bytes();

    let mut big_scalar = vec![CODE_DOUBLE_BIG];
    big_scalar.extend_from_slice(&be);
    let mut little_scalar = vec![CODE_DOUBLE_LITTLE];
    little_scalar.extend_from_slice(&le);
    let mut big_short_arr = vec![CODE_DOUBLE_ARRAY8_BIG, 1];
    big_short_arr.extend_from_slice(&be);
    let mut little_short_arr = vec![CODE_DOUBLE_ARRAY8_LITTLE, 1];
    little_short_arr.extend_from_slice(&le);
    let mut big_med_arr = vec![CODE_DOUBLE_ARRAY32_BIG, 0, 0, 0, 1];
    big_med_arr.extend_from_slice(&be);
    let mut little_med_arr = vec![CODE_DOUBLE_ARRAY32_LITTLE, 0, 0, 0, 1];
    little_med_arr.extend_from_slice(&le);
    let mut big_wide_arr = vec![CODE_DOUBLE_ARRAY64_BIG];
    big_wide_arr.extend_from_slice(&1_u64.to_be_bytes());
    big_wide_arr.extend_from_slice(&be);
    let mut little_wide_arr = vec![CODE_DOUBLE_ARRAY64_LITTLE];
    little_wide_arr.extend_from_slice(&1_u64.to_be_bytes());
    little_wide_arr.extend_from_slice(&le);

    // SAFETY: Reading decoded `Double_tag` and `Double_array_tag` values.
    unsafe {
        check(
            unmarshal_from_slice(&make_small_frame(1, &big_scalar), 0, &mut heap)?
                .read_double()?
                .to_bits()
                == sample.to_bits()
                && unmarshal_from_slice(&make_small_frame(1, &little_scalar), 0, &mut heap)?
                    .read_double()?
                    .to_bits()
                    == sample.to_bits(),
            "CODE_DOUBLE_BIG and CODE_DOUBLE_LITTLE",
        )?;
        for arr_payload in [
            big_short_arr,
            little_short_arr,
            big_med_arr,
            little_med_arr,
            big_wide_arr,
            little_wide_arr,
        ] {
            let arr = unmarshal_from_slice(&make_small_frame(1, &arr_payload), 0, &mut heap)?;
            check(
                arr.read_double_field(0)?.to_bits() == sample.to_bits(),
                "CODE_DOUBLE_ARRAY{8,32,64}_{BIG,LITTLE}",
            )?;
        }
    }
    Ok(())
}

/// Exercises `CODE_SHARED8`, `CODE_SHARED16`, `CODE_SHARED32`, `CODE_SHARED64`, cycles, `NoSharing`,
/// and deep iterative `PendingSlot` chains (`> 65,536` depth).
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
#[test]
fn intext_shared8_16_32_64_cycles_and_deep_lists() -> OlangResult<()> {
    let mut heap = MajorHeap::new(HostMemoryPort);
    let leaf = heap.alloc_string(b"shared-leaf")?;

    // Build a 65,540-node cons list where the tail shares `leaf` (`rel_ofs > 65,535` -> `CODE_SHARED32`!)
    // and an intermediate node at distance 300 also shares `leaf` (`CODE_SHARED16`!), while node 1 shares `leaf` (`CODE_SHARED8`!):
    let mut list = RuntimeValue::EMPTY_LIST;
    // SAFETY: Building a 65,540-element list in `heap` and round-tripping iteratively without stack overflow.
    unsafe {
        for idx in 0_usize..65_540 {
            let elem = if idx == 0 || idx == 65_200 || idx == 65_538 || idx == 65_539 {
                leaf
            } else {
                RuntimeValue::from_i64_wrapping(1)
            };
            let cell =
                heap.alloc_shr(Wosize::new(2)?, BlockTag::Structured(0), elem.raw(), None)?;
            cell.as_block_ptr()?.add(1).write(list.raw());
            list = cell;
        }
        let wire = marshal_to_vec(list, MarshalOptions::default())?;
        let has_s8 = wire.contains(&CODE_SHARED8);
        let has_s16 = wire.contains(&CODE_SHARED16);
        let has_s32 = wire.contains(&CODE_SHARED32);
        check(
            has_s8 && has_s16 && has_s32,
            "CODE_SHARED8, CODE_SHARED16, and CODE_SHARED32 emitted",
        )?;
        let mut dst_heap = MajorHeap::new(HostMemoryPort);
        let dec_list = unmarshal_from_slice(&wire, 0, &mut dst_heap)?;
        let h0 = dec_list.read_field(0)?;
        let h1 = dec_list.read_field(1)?.read_field(0)?;
        check(
            h0 == h1 && h0.string_bytes()? == b"shared-leaf",
            "shared pointer identity preserved across 65k deep list",
        )?;

        // `NoSharing` duplicates `leaf` into distinct allocations:
        let pair = heap.alloc_shr(Wosize::new(2)?, BlockTag::Structured(0), leaf.raw(), None)?;
        pair.as_block_ptr()?.add(1).write(leaf.raw());
        let no_share_opts = MarshalOptions {
            sharing: MarshalSharingMode::NoSharing,
            closures: MarshalClosureMode::ForbidClosures,
            compat: MarshalCompatMode::Native64,
        };
        let ns_wire = marshal_to_vec(pair, no_share_opts)?;
        let ns_dec = unmarshal_from_slice(&ns_wire, 0, &mut dst_heap)?;
        check(
            ns_dec.read_field(0)? != ns_dec.read_field(1)?
                && ns_dec.read_field(0)?.string_bytes()? == b"shared-leaf",
            "NoSharing expands DAG into distinct tree nodes",
        )?;

        // `marshal_to_buffer` valid write + bounds failures:
        let mut buf = vec![0_u8; ns_wire.len().saturating_add(16)];
        let blen = buf.len();
        let written = marshal_to_buffer(&mut buf, 4, ns_wire.len(), pair, no_share_opts)?;
        check(
            written == ns_wire.len()
                && unmarshal_from_slice(&buf, 4, &mut dst_heap).is_ok()
                && marshal_to_buffer(&mut buf, usize::MAX, 4, pair, no_share_opts).is_err()
                && marshal_to_buffer(&mut buf, 8, blen, pair, no_share_opts).is_err()
                && marshal_to_buffer(&mut buf, 0, 8, pair, no_share_opts).is_err(),
            "marshal_to_buffer success and bounds checks",
        )?;
    }

    // Synthetic `CODE_SHARED64` (`0x14`): 2-tuple `( "s64", backref_64(1) )`:
    let mut s64_tup = vec![
        PREFIX_SMALL_BLOCK | (2 << 4),
        PREFIX_SMALL_STRING | 3,
        b's',
        b'6',
        b'4',
        CODE_SHARED64,
    ];
    s64_tup.extend_from_slice(&1_u64.to_be_bytes());
    let dec_s64 = unmarshal_from_slice(&make_small_frame(2, &s64_tup), 0, &mut heap)?;
    // SAFETY: `dec_s64` is a 2-field tuple.
    check(
        unsafe { dec_s64.read_field(0)? == dec_s64.read_field(1)? },
        "CODE_SHARED64 back-reference",
    )
}

/// Exercises `_i`, `_j`, `_n` (32-bit & 64-bit), user `CODE_CUSTOM_FIXED`, `CODE_CUSTOM_LEN`, and legacy `CODE_CUSTOM`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
#[test]
fn intext_custom_fixed_len_and_legacy_streaming() -> OlangResult<()> {
    let mut heap = MajorHeap::new(HostMemoryPort);
    let opts = MarshalOptions::default();

    let i32_a = alloc_boxed_int32(&mut heap, -42)?;
    let i32_b = alloc_boxed_int32(&mut heap, 99)?;
    let i64_a = alloc_boxed_int64(&mut heap, -9_000_000_000)?;
    let i64_b = alloc_boxed_int64(&mut heap, 9_000_000_000)?;
    let nat_small = alloc_boxed_nativeint(&mut heap, -1234)?;
    let nat_large = alloc_boxed_nativeint(&mut heap, 1_i64 << 44)?;

    // SAFETY: `i32_a`, `i32_b`, `i64_a`, and `i64_b` are live `Custom_tag` blocks in `heap`.
    unsafe {
        check(
            compare_values(i32_a, i32_b, FloatNanPolicy::TotalOrder)? == StructuralOrdering::Less
                && compare_values(i32_a, i32_a, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Equal
                && compare_values(i32_b, i32_a, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Greater
                && compare_values(i64_a, i64_b, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Less
                && compare_values(i64_a, i64_a, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Equal
                && compare_values(i64_b, i64_a, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Greater
                && seeded_hash(10, 20, 0, i32_a)? != seeded_hash(10, 20, 0, i32_b)?
                && seeded_hash(10, 20, 0, i64_a)? != seeded_hash(10, 20, 0, i64_b)?,
            "boxed int32/int64 compare and hash hooks",
        )?;
    }

    // SAFETY: Round-tripping boxed integers and user custom blocks.
    unsafe {
        for boxed in [i32_a, i64_a, nat_small, nat_large] {
            let w = marshal_to_vec(boxed, opts)?;
            check(
                w.get(MARSHAL_HEADER_BYTES).copied() == Some(CODE_CUSTOM_FIXED),
                "boxed ints use CODE_CUSTOM_FIXED",
            )?;
            let dec = unmarshal_from_slice(&w, 0, &mut heap)?;
            check(
                compare_values(boxed, dec, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Equal,
                "boxed int roundtrip equality",
            )?;
        }

        // User `CODE_CUSTOM_FIXED` (`_p2d_fix`):
        register_custom_operations_table(ptr::null());
        register_custom_operations_table(&raw const P2D_NULL_ID_OPS);
        let fix_ops_word = u64::try_from((&raw const P2D_FIXED_OPS).addr()).unwrap_or(0);
        let fix_blk = heap.alloc_shr(Wosize::new(2)?, BlockTag::Custom, fix_ops_word, None)?;
        fix_blk.as_block_ptr()?.add(1).write(0xCAFE_BABE_5566_7788);
        let fix_wire = marshal_to_vec(fix_blk, opts)?;
        check(
            fix_wire.get(MARSHAL_HEADER_BYTES).copied() == Some(CODE_CUSTOM_FIXED)
                && lookup_custom_operations_by_id(b"_p2d_fix").is_some(),
            "user CODE_CUSTOM_FIXED emitted",
        )?;
        let fix_dec = unmarshal_from_slice(&fix_wire, 0, &mut heap)?;
        check(
            fix_dec.as_block_ptr()?.add(1).read() == 0xCAFE_BABE_5566_7788,
            "user CODE_CUSTOM_FIXED roundtrip",
        )?;

        // User `CODE_CUSTOM_LEN` (`_p2d_var`) + legacy streaming `CODE_CUSTOM` (`0x12`):
        verify_var_and_legacy_custom(&mut heap, opts)?;
    }
    Ok(())
}

/// Exercises `CODE_CUSTOM_LEN` (`0x18`) and legacy streaming `CODE_CUSTOM` (`0x12`) round-trips.
///
/// # Arguments
/// * `heap` - Target [`MajorHeap`].
/// * `opts` - [`MarshalOptions`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
///
/// # Safety
/// Allocates and reads custom blocks inside `heap`.
unsafe fn verify_var_and_legacy_custom(
    heap: &mut MajorHeap<HostMemoryPort>,
    opts: MarshalOptions,
) -> OlangResult<()> {
    let sample = P2dVarCustomPayload {
        s1: -12,
        u1: 200,
        s2: -3000,
        u2: 45_000,
        s4: -700_000,
        u4: 0x89AB_CDEF,
        s8: -12_345_678_901,
        u8_word: 0x0123_4567_89AB_CDEF,
        f4: 1.75,
        f8: -9.5,
        b1: [7, 8],
        b2: [0x1122, 0x3344],
        b4: [0x5566_7788, 0x99AA_BBCC],
        b8: [0x1020_3040_5060_7080, 0xFEDC_BA98_7654_3210],
        bf8: [4.5, -0.25],
    };
    let words = (size_of::<P2dVarCustomPayload>().saturating_add(7) >> 3).saturating_add(1);
    let var_ops_word = u64::try_from((&raw const P2D_VAR_OPS).addr()).unwrap_or(0);
    let blk = heap.alloc_shr(
        Wosize::new(u64::try_from(words).unwrap_or(2))?,
        BlockTag::Custom,
        var_ops_word,
        None,
    )?;
    // SAFETY: Writing `sample` into `blk` and round-tripping via `CODE_CUSTOM_LEN` and legacy `CODE_CUSTOM`.
    unsafe {
        blk.as_block_ptr()?
            .add(1)
            .cast::<P2dVarCustomPayload>()
            .write(sample);
        let wire = marshal_to_vec(blk, opts)?;
        check(
            wire.get(MARSHAL_HEADER_BYTES).copied() == Some(CODE_CUSTOM_LEN),
            "user CODE_CUSTOM_LEN emitted",
        )?;
        let dec = unmarshal_from_slice(&wire, 0, heap)?;
        let got = *dec.as_block_ptr()?.add(1).cast::<P2dVarCustomPayload>();
        check(got == sample, "CODE_CUSTOM_LEN roundtrip")?;

        // Build a synthetic legacy `CODE_CUSTOM` (`0x12`) 2-tuple `( legacy_fixed_custom, 42 )`:
        let mut legacy = vec![PREFIX_SMALL_BLOCK | (2 << 4), CODE_CUSTOM];
        legacy.extend_from_slice(b"_p2d_fix\0");
        legacy.extend_from_slice(&0x1122_3344_5566_7788_u64.to_be_bytes());
        legacy.push(PREFIX_SMALL_INT | 0x2A);
        let leg_dec = unmarshal_from_slice(&make_small_frame(2, &legacy), 0, heap)?;
        let leg_c = leg_dec.read_field(0)?;
        check(
            leg_c.as_block_ptr()?.add(1).read() == 0x1122_3344_5566_7788
                && leg_dec.read_field(1)?.to_int63()?.raw() == 42,
            "legacy CODE_CUSTOM streaming cursor advances to sibling",
        )?;
    }
    Ok(())
}

/// Exercises every `Marshal` encoder error guard (`Compat_32`, invalid tags, closures, custom faults).
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any invalid value fails to return `Err`.
#[test]
fn marshal_encoder_fault_coverage() -> OlangResult<()> {
    let mut heap = MajorHeap::new(HostMemoryPort);
    let compat_opts = MarshalOptions {
        sharing: MarshalSharingMode::TrackSharing,
        closures: MarshalClosureMode::AllowClosures,
        compat: MarshalCompatMode::Compat32,
    };
    let forbid_opts = MarshalOptions::default();

    let big_nat = alloc_boxed_nativeint(&mut heap, 1_i64 << 40)?;
    let ok_nat = alloc_boxed_nativeint(&mut heap, 12)?;
    let huge_str = heap.alloc_shr(Wosize::new(4_194_304)?, BlockTag::String, 0, None)?;
    let bad_lazy = heap.alloc_shr(Wosize::new(1)?, BlockTag::Lazy, 1, None)?;
    let bad_abs = heap.alloc_shr(Wosize::new(1)?, BlockTag::AbstractNoScan, 1, None)?;
    let bad_cont = heap.alloc_shr(
        Wosize::new(1)?,
        BlockTag::Structured(CONT_TAG_BYTE),
        1,
        None,
    )?;
    let cl_short = heap.alloc_shr(Wosize::new(1)?, BlockTag::Closure, 1, None)?;
    let cl_zero_code = heap.alloc_shr(Wosize::new(2)?, BlockTag::Closure, 0, None)?;
    let cl_zero_arity = heap.alloc_shr(Wosize::new(2)?, BlockTag::Closure, 0, None)?;
    let inf_forbid = heap.alloc_shr(Wosize::new(1)?, BlockTag::Infix, 1, None)?;
    let cl_null_infix = heap.alloc_shr(Wosize::new(5)?, BlockTag::Closure, 0, None)?;
    let cl_dangling_infix = heap.alloc_shr(Wosize::new(4)?, BlockTag::Closure, 0, None)?;

    // SAFETY: Populating synthetic invalid blocks and asserting encoder rejection.
    unsafe {
        cl_zero_arity.as_block_ptr()?.write(0x5000);
        cl_zero_arity.as_block_ptr()?.add(1).write(0);
        let inf_hdr = GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw();
        let p5 = cl_null_infix.as_block_ptr()?;
        p5.write(0x5000);
        p5.add(1).write((((5_u64 << 32) | 1_u64) << 1) | 1_u64);
        p5.add(2).write(inf_hdr);
        p5.add(3).write(0);
        p5.add(4).write(3);

        let p4 = cl_dangling_infix.as_block_ptr()?;
        p4.write(0x5000);
        p4.add(1).write((((3_u64 << 32) | 1_u64) << 1) | 1_u64);
        p4.add(2).write(inf_hdr);
        p4.add(3).write(1);

        check(
            marshal_to_vec(ok_nat, compat_opts).is_ok()
                && marshal_to_vec(RuntimeValue::from_i64_wrapping(5), compat_opts).is_ok()
                && marshal_to_vec(RuntimeValue::from_i64_wrapping(1_i64 << 40), compat_opts)
                    .is_err()
                && marshal_to_vec(big_nat, compat_opts).is_err()
                && marshal_to_vec(huge_str, compat_opts).is_err()
                && marshal_to_vec(RuntimeValue::atom(BlockTag::Custom), forbid_opts).is_err()
                && marshal_to_vec(
                    RuntimeValue::atom(BlockTag::Structured(CONT_TAG_BYTE)),
                    forbid_opts,
                )
                .is_err()
                && marshal_to_vec(cl_zero_arity, forbid_opts).is_err()
                && marshal_to_vec(inf_forbid, forbid_opts).is_err(),
            "Compat_32, atom, and ForbidClosures rejections",
        )?;

        for bad in [
            bad_lazy,
            bad_abs,
            bad_cont,
            cl_short,
            cl_zero_code,
            cl_zero_arity,
            cl_null_infix,
            cl_dangling_infix,
        ] {
            check(
                marshal_to_vec(bad, compat_opts).is_err(),
                "closure/tag encoder fault rejected",
            )?;
        }
        verify_custom_encoder_faults(&mut heap, compat_opts)?;
    }
    Ok(())
}

/// Exercises all `Custom_tag` encoder error branches (null ops/id, missing serialize, oversized id/payload, fixed mismatch).
///
/// # Arguments
/// * `heap` - Scratch [`MajorHeap`].
/// * `compat_opts` - `Compat_32` [`MarshalOptions`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any invalid custom block succeeds.
///
/// # Safety
/// Allocates and mutates synthetic `Custom_tag` blocks in `heap`.
unsafe fn verify_custom_encoder_faults(
    heap: &mut MajorHeap<HostMemoryPort>,
    compat_opts: MarshalOptions,
) -> OlangResult<()> {
    let long_id = CString::new(vec![b'k'; 65_536]).unwrap_or_default();
    let long_ops = CustomOperations {
        identifier: long_id.as_ptr(),
        finalize: None,
        compare: None,
        hash: None,
        serialize: Some(p2d_fault_serialize),
        deserialize: Some(p2d_fault_deserialize),
        compare_ext: None,
        fixed_length: ptr::null(),
    };
    let c_null_ops = heap.alloc_shr(Wosize::new(2)?, BlockTag::Custom, 0, None)?;
    let c_null_id = heap.alloc_shr(
        Wosize::new(2)?,
        BlockTag::Custom,
        u64::try_from((&raw const P2D_NULL_ID_OPS).addr()).unwrap_or(0),
        None,
    )?;
    let c_no_ser = heap.alloc_shr(
        Wosize::new(2)?,
        BlockTag::Custom,
        u64::try_from((&raw const P2D_NO_SER_OPS).addr()).unwrap_or(0),
        None,
    )?;
    let c_long_id = heap.alloc_shr(
        Wosize::new(3)?,
        BlockTag::Custom,
        u64::try_from((&raw const long_ops).addr()).unwrap_or(0),
        None,
    )?;
    let flt_ops_w = u64::try_from((&raw const P2D_FAULT_OPS).addr()).unwrap_or(0);
    let c_c32 = heap.alloc_shr(Wosize::new(3)?, BlockTag::Custom, flt_ops_w, None)?;
    let c_huge = heap.alloc_shr(Wosize::new(3)?, BlockTag::Custom, flt_ops_w, None)?;
    let c_bad_fix = heap.alloc_shr(
        Wosize::new(2)?,
        BlockTag::Custom,
        u64::try_from((&raw const P2D_BAD_FIXED_OPS).addr()).unwrap_or(0),
        None,
    )?;
    // SAFETY: Populating `(bsize_32, bsize_64)` words and verifying rejection.
    unsafe {
        c_c32
            .as_block_ptr()?
            .add(1)
            .write(u64::from(u32::MAX).saturating_add(1));
        c_c32.as_block_ptr()?.add(2).write(8);
        c_huge.as_block_ptr()?.add(1).write(8);
        c_huge.as_block_ptr()?.add(2).write(
            u64::try_from(MAX_MARSHAL_DATA_BYTES)
                .unwrap_or(0)
                .saturating_add(1),
        );
        for bad in [
            c_null_ops, c_null_id, c_no_ser, c_long_id, c_c32, c_huge, c_bad_fix,
        ] {
            check(
                marshal_to_vec(bad, compat_opts).is_err(),
                "custom encoder fault rejected",
            )?;
        }
    }
    Ok(())
}

/// Exercises `OSEC-2026-23` adversarial wire frames across headers, integers, strings, blocks, and floats.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any malformed wire frame is accepted.
#[test]
fn osec_2026_23_decoder_header_and_scalar_rejections() -> OlangResult<()> {
    let mut heap = MajorHeap::new(HostMemoryPort);
    let max_d = u64::try_from(MAX_MARSHAL_DATA_BYTES)
        .unwrap_or(0)
        .saturating_add(1);
    let max_o = u64::try_from(MAX_MARSHAL_OBJECTS)
        .unwrap_or(0)
        .saturating_add(1);
    let valid_big = make_big_frame(0, &[PREFIX_SMALL_INT | 7]);
    check(
        unmarshal_from_slice(&valid_big, 0, &mut heap)?
            .to_int63()?
            .raw()
            == 7
            && parse_header(&[0_u8; 12], 0).is_err()
            && parse_header(&valid_big, usize::MAX).is_err()
            && parse_header(&[0_u8; 20], 0).is_err()
            && parse_header(&encode_big_header(0, 0), 0).is_err()
            && parse_header(&encode_big_header(max_d, 0), 0).is_err()
            && parse_header(&encode_big_header(max_o, max_o), 0).is_err()
            && parse_header(&encode_big_header(4, 9), 0).is_err()
            && unmarshal_from_slice(valid_big.get(..20).unwrap_or(&[]), 0, &mut heap).is_err(),
        "OSEC-2026-23 header and truncated payload guards",
    )?;

    let [ow0, ow1, ow2, ow3, ow4, ow5, ow6, ow7] = (u64::try_from(MAX_MARSHAL_BLOCK_WOSIZE)
        .unwrap_or(0)
        .saturating_add(1)
        << 10)
        .to_be_bytes();
    let bad_frames: Vec<Vec<u8>> = vec![
        // Truncated integer & out-of-range 63-bit `CODE_INT64`:
        make_small_frame(0, &[CODE_INT8]),
        make_small_frame(0, &[CODE_INT16, 0x12]),
        make_small_frame(0, &[CODE_INT32, 0x12, 0x34]),
        make_small_frame(0, &[CODE_INT64, 0x12, 0x34, 0x56]),
        make_small_frame(
            0,
            &[CODE_INT64, 0x7F, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF],
        ),
        // Out-of-bounds `CODE_SHARED8/16/32/64`:
        make_small_frame(0, &[CODE_SHARED8, 0]),
        make_small_frame(0, &[CODE_SHARED8, 3]),
        make_small_frame(0, &[CODE_SHARED16, 0, 1]),
        make_small_frame(0, &[CODE_SHARED32, 0, 0, 0, 1]),
        make_small_frame(0, &[CODE_SHARED64, 0, 0, 0, 0, 0, 0, 0, 1]),
        // Truncated / budget-exceeding strings & floats & float arrays:
        make_small_frame(0, &[PREFIX_SMALL_STRING | 1, b'a']),
        make_small_frame(1, &[CODE_STRING8, 10, b'a']),
        make_small_frame(1, &[CODE_STRING32, 0, 0, 0, 10, b'a']),
        make_small_frame(1, &[CODE_DOUBLE_BIG, 1, 2, 3]),
        make_small_frame(1, &[CODE_DOUBLE_ARRAY8_LITTLE, 0]),
        make_small_frame(1, &[CODE_DOUBLE_ARRAY8_BIG, 2, 0, 0, 0, 0]),
        make_small_frame(1, &[CODE_DOUBLE_ARRAY32_BIG, 0x7F, 0xFF, 0xFF, 0xFF]),
        // Invalid atoms, oversized `CODE_BLOCK64`, illegal block tags, `Object_tag` wosize=1, trailing/count mismatches, unknown opcodes:
        make_small_frame(0, &[CODE_BLOCK32, 0, 0, 0, CONT_TAG_BYTE]),
        make_small_frame(0, &[CODE_BLOCK64, 0, 0, 0, 0, 0, 0, 0, 255]),
        make_small_frame(1, &[CODE_BLOCK64, ow0, ow1, ow2, ow3, ow4, ow5, ow6, ow7]),
        make_small_frame(1, &[CODE_BLOCK32, 0, 0, 4, 255]),
        make_small_frame(1, &[CODE_BLOCK32, 0, 0, 4, OBJECT_TAG_BYTE]),
        make_small_frame(1, &[PREFIX_SMALL_BLOCK | (1 << 4)]),
        make_small_frame(0, &[PREFIX_SMALL_INT, PREFIX_SMALL_INT]),
        make_big_frame(2, &[PREFIX_SMALL_STRING | 1, b'x']),
        make_small_frame(0, &[CODE_CODEPOINTER]),
        make_small_frame(0, &[0x1F]),
    ];

    for frame in &bad_frames {
        check(
            unmarshal_from_slice(frame, 0, &mut heap).is_err(),
            "OSEC-2026-23 scalar/block adversarial frame rejected",
        )?;
    }
    osec_2026_23_decoder_closure_infix_and_custom_rejections(&mut heap)
}

/// Exercises `OSEC-2026-23` adversarial wire frames for `Closure_tag`, `CODE_INFIXPOINTER`, and `CODE_CUSTOM*`.
///
/// # Arguments
/// * `heap` - Scratch [`MajorHeap`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any malformed closure/infix/custom frame is accepted.
fn osec_2026_23_decoder_closure_infix_and_custom_rejections(
    heap: &mut MajorHeap<HostMemoryPort>,
) -> OlangResult<()> {
    let digest = compute_code_table_digest("Phase2D__DecoderFaults", 1);
    register_code_table(digest, &[0x9000_0100]);
    // SAFETY: Registering custom vtables used by decoder fault tests.
    unsafe {
        register_custom_operations_table(&raw const P2D_FAULT_OPS);
        register_custom_operations_table(&raw const P2D_NO_DESER_OPS);
        register_custom_operations_table(&raw const P2D_VAR_OPS);
        register_custom_operations_table(&raw const P2D_NEG_FIXED_OPS);
        register_custom_operations_table(&raw const P2D_FIXED_OPS);
    }

    let cl_hdr = |wosize: u32| -> [u8; 5] {
        let [h0, h1, h2, h3] = ((wosize << 10) | u32::from(CLOSURE_TAG_BYTE)).to_be_bytes();
        [CODE_BLOCK32, h0, h1, h2, h3]
    };
    let mut valid_code_tok = vec![CODE_CODEPOINTER];
    valid_code_tok.extend_from_slice(&0_u64.to_be_bytes());
    valid_code_tok.extend_from_slice(digest.as_bytes());

    let mut bad_code_tok = vec![CODE_CODEPOINTER];
    bad_code_tok.extend_from_slice(&99_u64.to_be_bytes());
    bad_code_tok.extend_from_slice(digest.as_bytes());

    // Closure wosize=1, non-codepointer byte, unregistered digest, arity=0, dangling infix, bad infix code:
    let cl_w1 = cl_hdr(1).to_vec();
    let mut cl_non_cp = cl_hdr(2).to_vec();
    cl_non_cp.push(PREFIX_SMALL_INT);
    let mut cl_unreg = cl_hdr(2).to_vec();
    cl_unreg.extend_from_slice(&bad_code_tok);
    cl_unreg.extend_from_slice(&3_u64.to_be_bytes());
    let mut cl_arity0 = cl_hdr(2).to_vec();
    cl_arity0.extend_from_slice(&valid_code_tok);
    cl_arity0.extend_from_slice(&0_u64.to_be_bytes());

    let inf_hdr_3 = GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw();
    let mut cl_dangling = cl_hdr(4).to_vec();
    cl_dangling.extend_from_slice(&valid_code_tok);
    cl_dangling.extend_from_slice(&((((3_u64 << 32) | 1_u64) << 1) | 1_u64).to_be_bytes());
    cl_dangling.extend_from_slice(&inf_hdr_3.to_be_bytes());
    cl_dangling.push(PREFIX_SMALL_INT);

    for payload in [cl_w1, cl_non_cp, cl_unreg, cl_arity0, cl_dangling] {
        check(
            unmarshal_from_slice(&make_big_frame(1, &payload), 0, heap).is_err(),
            "closure adversarial frame rejected",
        )?;
    }

    verify_infix_decoder_rejections(heap, &valid_code_tok)?;
    let _ = unregister_code_table(digest);
    verify_custom_decoder_rejections(heap)
}

/// Exercises `OSEC-2026-23` adversarial wire frames for `CODE_INFIXPOINTER` (`0x11`).
///
/// # Arguments
/// * `heap` - Scratch [`MajorHeap`].
/// * `valid_code_tok` - Valid encoded `CODE_CODEPOINTER` byte sequence.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any malformed `CODE_INFIXPOINTER` frame is accepted.
fn verify_infix_decoder_rejections(
    heap: &mut MajorHeap<HostMemoryPort>,
    valid_code_tok: &[u8],
) -> OlangResult<()> {
    let cl_hdr = |wosize: u32| -> [u8; 5] {
        let [h0, h1, h2, h3] = ((wosize << 10) | u32::from(CLOSURE_TAG_BYTE)).to_be_bytes();
        [CODE_BLOCK32, h0, h1, h2, h3]
    };
    let inf_hdr_4 = GcHeaderWord::encode(Wosize::new(4)?, GcColor::Zero, BlockTag::Infix).raw();
    let max_w = u32::try_from(MAX_MARSHAL_BLOCK_WOSIZE).unwrap_or(0);
    let mut inf_ofs2 = vec![CODE_INFIXPOINTER];
    inf_ofs2.extend_from_slice(&2_u32.to_be_bytes());
    let mut inf_cum = vec![CODE_INFIXPOINTER];
    inf_cum.extend_from_slice(&max_w.to_be_bytes());
    inf_cum.push(CODE_INFIXPOINTER);
    inf_cum.extend_from_slice(&3_u32.to_be_bytes());
    let inf_imm = vec![CODE_INFIXPOINTER, 0, 0, 0, 3, PREFIX_SMALL_INT];
    let inf_non_cl = vec![
        CODE_INFIXPOINTER,
        0,
        0,
        0,
        3,
        PREFIX_SMALL_BLOCK | (4 << 4),
        PREFIX_SMALL_INT,
        PREFIX_SMALL_INT,
        PREFIX_SMALL_INT,
        PREFIX_SMALL_INT,
    ];
    let mut inf_oob_cl = vec![CODE_INFIXPOINTER, 0, 0, 0, 3];
    inf_oob_cl.extend_from_slice(&cl_hdr(2));
    inf_oob_cl.extend_from_slice(valid_code_tok);
    inf_oob_cl.extend_from_slice(&3_u64.to_be_bytes());

    let mut inf_bad_tag = vec![CODE_INFIXPOINTER, 0, 0, 0, 3];
    inf_bad_tag.extend_from_slice(&cl_hdr(5));
    inf_bad_tag.extend_from_slice(valid_code_tok);
    inf_bad_tag.extend_from_slice(&3_u64.to_be_bytes());
    inf_bad_tag.extend_from_slice(&[PREFIX_SMALL_INT, PREFIX_SMALL_INT, PREFIX_SMALL_INT]);

    let mut inf_bad_wo = vec![CODE_INFIXPOINTER, 0, 0, 0, 3];
    inf_bad_wo.extend_from_slice(&cl_hdr(5));
    inf_bad_wo.extend_from_slice(valid_code_tok);
    inf_bad_wo.extend_from_slice(&((((5_u64 << 32) | 1_u64) << 1) | 1_u64).to_be_bytes());
    inf_bad_wo.extend_from_slice(&inf_hdr_4.to_be_bytes());
    inf_bad_wo.extend_from_slice(valid_code_tok);
    inf_bad_wo.extend_from_slice(&3_u64.to_be_bytes());

    for payload in [
        inf_ofs2,
        inf_cum,
        inf_imm,
        inf_non_cl,
        inf_oob_cl,
        inf_bad_tag,
        inf_bad_wo,
    ] {
        check(
            unmarshal_from_slice(&make_big_frame(1, &payload), 0, heap).is_err(),
            "infix adversarial frame rejected",
        )?;
    }
    Ok(())
}

/// Exercises all `CODE_CUSTOM_FIXED`, `CODE_CUSTOM_LEN`, and `CODE_CUSTOM` decoder rejection branches.
///
/// # Arguments
/// * `heap` - Scratch [`MajorHeap`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any malformed custom payload succeeds.
fn verify_custom_decoder_rejections(heap: &mut MajorHeap<HostMemoryPort>) -> OlangResult<()> {
    let mk_clen = |id: &[u8], wire: &[u8]| -> Vec<u8> {
        let mut p = vec![CODE_CUSTOM_LEN];
        p.extend_from_slice(id);
        p.push(0);
        p.extend_from_slice(&u32::try_from(wire.len()).unwrap_or(0).to_be_bytes());
        p.extend_from_slice(&u64::try_from(wire.len()).unwrap_or(0).to_be_bytes());
        p.extend_from_slice(wire);
        p
    };

    let bad_custom_payloads: Vec<Vec<u8>> = vec![
        // Missing NUL terminator in custom identifier:
        vec![CODE_CUSTOM_FIXED, b'_', b'i'],
        // Invalid `_n` subcode `99`:
        vec![CODE_CUSTOM_FIXED, b'_', b'n', 0, 99, 0, 0, 0, 0],
        // `CODE_CUSTOM_FIXED` referencing `_p2d_var` (`fixed_length == null`):
        vec![
            CODE_CUSTOM_FIXED,
            b'_',
            b'p',
            b'2',
            b'd',
            b'_',
            b'v',
            b'a',
            b'r',
            0,
            1,
        ],
        // `CODE_CUSTOM_FIXED` referencing `_p2d_negfix` (`fixed_length.bsize_64 < 0`):
        vec![
            CODE_CUSTOM_FIXED,
            b'_',
            b'p',
            b'2',
            b'd',
            b'_',
            b'n',
            b'e',
            b'g',
            b'f',
            b'i',
            b'x',
            0,
        ],
        // Unknown custom identifier & custom ops lacking `deserialize`:
        mk_clen(b"_p2d_unknown", &[1]),
        mk_clen(b"_p2d_nodeser", &[1]),
        // `p2d_fault_deserialize` modes: repeated array EOF, repeated slice EOF, null+secondary error, primary error, oversized reported_bsize, unconsumed trailing bytes:
        mk_clen(b"_p2d_flt", &[1, 0]),
        mk_clen(b"_p2d_flt", &[2, 0]),
        mk_clen(b"_p2d_flt", &[3]),
        mk_clen(b"_p2d_flt", &[5]),
        mk_clen(b"_p2d_flt", &[4]),
        mk_clen(b"_p2d_fix", &[0_u8; 10]),
        // Legacy `CODE_CUSTOM` (`0x12`) hitting stream EOF:
        {
            let mut leg_eof = vec![CODE_CUSTOM];
            leg_eof.extend_from_slice(b"_p2d_fix\0");
            leg_eof.extend_from_slice(&[1, 2, 3]);
            leg_eof
        },
    ];

    for payload in &bad_custom_payloads {
        check(
            unmarshal_from_slice(&make_big_frame(1, payload), 0, heap).is_err(),
            "custom decoder fault rejected",
        )?;
    }
    check(
        unregister_custom_operations_by_id(b"_p2d_flt")
            && !unregister_custom_operations_by_id(b"_p2d_flt"),
        "unregister_custom_operations_by_id true then false",
    )
}
