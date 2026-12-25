// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration tests achieving 100% function, line, and branch coverage for `olang_rt::ffi::program_entry`
//! and routed `@olang_rt_c_call_gc` / `@olang_rt_stdlib_prim` entrypoints.

use std::ffi::{CString, c_void};
use std::ptr;

use olang_error::{OlangError, OlangResult};
use olang_rt::{
    arch::ArchCatchOutcome,
    domain::CamlDomainState,
    ffi::{
        caml_alloc_shr, caml_copy_double, caml_copy_int32, caml_copy_int64, caml_copy_nativeint,
        caml_copy_string, caml_domain_state_ptr, caml_register_global_root,
        caml_remove_global_root, catch_caml_exception, from_c_val,
        program_entry::{
            format_uncaught_exception, olang_rt_init_argv, olang_rt_register_unit_frametable,
            olang_rt_run_main, olang_rt_stdlib_prim, olang_rt_try_region,
        },
        runtime_ops::{olang_rt_c_call_gc, olang_rt_raise},
        write_block_words_unchecked,
    },
    value::RuntimeValue,
};

/// Non-panicking assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Diagnostic message on failure.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "program_entry_test",
            reason: msg.to_owned(),
        })
    }
}

/// Allocates a C-heap `String_tag` block returning its raw `i64` `RuntimeValue` bits.
///
/// # Arguments
/// * `s` - UTF-8 text.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
fn mk_str(s: &str) -> i64 {
    let cs = CString::new(s).unwrap_or_default();
    // SAFETY: `cs` is a valid NUL-terminated string.
    let v = unsafe { caml_copy_string(cs.as_ptr()) };
    from_c_val(v).raw().cast_signed()
}

/// Invokes `olang_rt_stdlib_prim` with `prim` and `params`.
///
/// # Arguments
/// * `prim` - Primitive name.
/// * `params` - Parameter words.
///
/// # Returns
/// Raw `i64` return word.
fn call_prim(prim: &str, params: &[i64]) -> i64 {
    olang_rt::ffi::program_entry::olang_rt_enable_all_subsystems();
    let name_bits = mk_str(prim);
    let num_args = i64::try_from(params.len()).unwrap_or(0);
    let ptr = if params.is_empty() {
        ptr::null()
    } else {
        params.as_ptr()
    };
    // SAFETY: `name_bits` is a live `String_tag` block and `params` has `num_args` words.
    unsafe { olang_rt_stdlib_prim(name_bits, num_args, ptr) }
}

/// Sample 1-word closure code returning `Val_int(77)` normally.
///
/// # Arguments
/// * `_ds` - Domain pointer.
/// * `_arg` - Argument word.
///
/// # Returns
/// Tagged `77`.
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
const unsafe extern "C" fn closure_ok(_ds: *mut CamlDomainState, _arg: i64) -> i64 {
    RuntimeValue::from_i64_wrapping(77).raw().cast_signed()
}

/// Sample 1-word closure code raising a nullary exception packet.
///
/// # Arguments
/// * `ds` - Domain pointer.
/// * `_arg` - Argument word.
///
/// # Returns
/// Unreachable `i64`.
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
unsafe extern "C" fn closure_raises(ds: *mut CamlDomainState, _arg: i64) -> i64 {
    let s = mk_str("%divint");
    let params = [3_i64, 1_i64];
    // SAFETY: Raising `Division_by_zero` inside active trap.
    let _ = unsafe { olang_rt_stdlib_prim(s, 2, params.as_ptr()) };
    // SAFETY: Fallback raise.
    unsafe { olang_rt_raise(ds, 1) }
}

/// Sample 1-word handler closure returning `Val_int(99)` when catching an exception.
///
/// # Arguments
/// * `_ds` - Domain pointer.
/// * `_exn` - Caught exception word.
///
/// # Returns
/// Tagged `99`.
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
const unsafe extern "C" fn handler_recover(_ds: *mut CamlDomainState, _exn: i64) -> i64 {
    RuntimeValue::from_i64_wrapping(99).raw().cast_signed()
}

/// Builds a 2-word `Closure_tag` (`247`) block wrapping `code`.
///
/// # Arguments
/// * `code` - Closure C function pointer.
///
/// # Returns
/// Raw `i64` closure bits.
fn mk_closure1(code: unsafe extern "C" fn(*mut CamlDomainState, i64) -> i64) -> i64 {
    // SAFETY: Allocating 2-word `Closure_tag = 247` block.
    let blk = from_c_val(unsafe { caml_alloc_shr(2, 247) });
    // SAFETY: Thin `extern "C" fn` pointers and `usize` share identical 1-word size and alignment.
    let code_addr = unsafe { ptr::from_ref(&code).cast::<usize>().read() };
    let code_u64 = u64::try_from(code_addr).unwrap_or(0);
    // SAFETY: Writing `[code_ptr, Val_long(arity=1)]`.
    unsafe { write_block_words_unchecked(blk, &[code_u64, 3]) };
    blk.raw().cast_signed()
}

/// Sample `@olang_program_entry` returning normally (`Val_unit`) after exercising compiled-main fiber sizing.
///
/// # Arguments
/// * `_ds` - Domain pointer.
///
/// # Returns
/// `Val_unit` (`1`).
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
unsafe extern "C" fn main_entry_ok(_ds: *mut CamlDomainState) -> i64 {
    // SAFETY: `Val_unit` (`1`) immediate handlers are valid across `olang_rt_alloc_stack`.
    let _ = unsafe { olang_rt::ffi::runtime_ops::olang_rt_alloc_stack(1, 1, 1) };
    1
}

/// Sample `@olang_program_entry` raising `Failure` with 1 payload word.
///
/// # Arguments
/// * `_ds` - Domain pointer.
///
/// # Returns
/// Never returns normally.
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
unsafe extern "C" fn main_entry_raises(_ds: *mut CamlDomainState) -> i64 {
    let _ = call_prim("nonexistent_prim", &[]);
    1
}

/// Sample `@olang_program_entry` raising `Division_by_zero` (`wosize == 2`).
///
/// # Arguments
/// * `_ds` - Domain pointer.
///
/// # Returns
/// Never returns normally.
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
unsafe extern "C" fn main_entry_raises_nullary(_ds: *mut CamlDomainState) -> i64 {
    let _ = call_prim("%divint", &[3, 1]);
    1
}

/// Sample `@olang_program_entry` invoking `caml_sys_exit 7`.
///
/// # Arguments
/// * `_ds` - Domain pointer.
///
/// # Returns
/// Never returns normally.
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
unsafe extern "C" fn main_entry_sys_exit(_ds: *mut CamlDomainState) -> i64 {
    let seven = RuntimeValue::from_i64_wrapping(7).raw().cast_signed();
    let _ = call_prim("caml_sys_exit", &[seven]);
    1
}

/// Exercises `olang_rt_init_argv`, frametables, `olang_rt_try_region`, and `olang_rt_run_main`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn startup_argv_frametable_try_region_and_run_main_covered() -> OlangResult<()> {
    // SAFETY: Testing null/0 argv fallback and populated array.
    unsafe {
        olang_rt_init_argv(-1, ptr::null());
        olang_rt_init_argv(0, ptr::null());
        olang_rt_init_argv(1, ptr::null());
        let a0 = c"my_prog";
        let a1 = c"--flag";
        let ptrs = [a0.as_ptr(), a1.as_ptr(), ptr::null()];
        olang_rt_init_argv(3, ptrs.as_ptr());

        olang_rt_register_unit_frametable(1, ptr::null());
        let neg_tbl = [-1_i64];
        olang_rt_register_unit_frametable(1, neg_tbl.as_ptr());
        let valid_tbl = [2_i64, 100, 4, 0b1011, 200, 1, 0];
        olang_rt_register_unit_frametable(2, valid_tbl.as_ptr());
    }

    let cl_ok = mk_closure1(closure_ok);
    let cl_raise = mk_closure1(closure_raises);
    let cl_rec = mk_closure1(handler_recover);
    // SAFETY: Valid unary closures.
    let r_ok = unsafe { olang_rt_try_region(cl_ok, cl_rec) };
    // SAFETY: Valid unary closures.
    let r_caught = unsafe { olang_rt_try_region(cl_raise, cl_rec) };
    check(
        RuntimeValue::from_raw(r_ok.cast_unsigned())
            .to_int63()?
            .raw()
            == 77
            && RuntimeValue::from_raw(r_caught.cast_unsigned())
                .to_int63()?
                .raw()
                == 99,
        "try_region normal and raised paths",
    )?;

    // SAFETY: Exercising all `olang_rt_run_main` outcomes.
    unsafe {
        check(olang_rt_run_main(None) == 2, "None entry -> 2")?;
        check(olang_rt_run_main(Some(main_entry_ok)) == 0, "ok -> 0")?;
        let _ = call_prim(
            "caml_register_named_value",
            &[mk_str("__olang_do_at_exit"), cl_ok],
        );
        let _ = call_prim("caml_ml_open_descriptor_out", &[1]);
        check(
            olang_rt_run_main(Some(main_entry_ok)) == 0,
            "ok with registered __olang_do_at_exit and open stdout -> 0",
        )?;
        check(
            olang_rt_run_main(Some(main_entry_raises)) == 2,
            "uncaught unary -> 2",
        )?;
        check(
            olang_rt_run_main(Some(main_entry_raises_nullary)) == 2,
            "uncaught nullary -> 2",
        )?;
        check(
            olang_rt_run_main(Some(main_entry_sys_exit)) == 7,
            "caml_sys_exit 7 -> 7",
        )?;
    }
    Ok(())
}

/// Exercises `format_uncaught_exception` across immediate, malformed, nullary, and escaped multi-arg packets.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn uncaught_exception_formatter_covers_all_branches() -> OlangResult<()> {
    check(
        format_uncaught_exception(RuntimeValue::UNIT).contains("Out_of_memory"),
        "immediate fallback",
    )?;
    // SAFETY: 1-word tag-0 `[Val_unit]` (non-Object slot) and tag-244 block fallbacks.
    let plain_blk = from_c_val(unsafe { caml_alloc_shr(1, 0) });
    let short_244 = from_c_val(unsafe { caml_alloc_shr(1, 244) });
    let empty_obj_atom = RuntimeValue::atom(olang_types::ocaml_abi::BlockTag::Object);
    let zero_obj_slot_pkt = from_c_val(unsafe { caml_alloc_shr(1, 0) });
    unsafe { write_block_words_unchecked(zero_obj_slot_pkt, &[empty_obj_atom.raw()]) };
    check(
        format_uncaught_exception(plain_blk).contains("Out_of_memory")
            && format_uncaught_exception(short_244).contains("Out_of_memory")
            && format_uncaught_exception(empty_obj_atom).contains("Out_of_memory")
            && format_uncaught_exception(zero_obj_slot_pkt).contains("Out_of_memory"),
        "non-Object/empty-Object and non-slot tag-0 block fallbacks",
    )?;
    // SAFETY: 2-word `Object_tag (248)` block `[Val_unit, Val_int(0)]` (non-string name -> `"Exn"`).
    let unit_name_pkt = from_c_val(unsafe { caml_alloc_shr(2, 248) });
    // SAFETY: Writing 2 words.
    unsafe { write_block_words_unchecked(unit_name_pkt, &[1, 1]) };
    // Also test 1-word tag-0 `[unit_name_pkt]` (`arg_start == wosize == 1` nullary tag-0 bucket).
    let zero_arg_tag0 = from_c_val(unsafe { caml_alloc_shr(1, 0) });
    unsafe { write_block_words_unchecked(zero_arg_tag0, &[unit_name_pkt.raw()]) };
    check(
        format_uncaught_exception(unit_name_pkt) == "Fatal error: exception Exn\n"
            && format_uncaught_exception(zero_arg_tag0) == "Fatal error: exception Exn\n",
        "nullary Exn fallback",
    )?;
    let tricky_bytes_cs = CString::new("a\\\"b\nc\rd\t\x01").unwrap_or_default();
    // SAFETY: Valid CString.
    let tricky_str = from_c_val(unsafe { caml_copy_string(tricky_bytes_cs.as_ptr()) });
    let name_rv = RuntimeValue::from_raw(mk_str("Assert_failure").cast_unsigned());
    let assert_slot = from_c_val(unsafe { caml_alloc_shr(2, 248) });
    unsafe { write_block_words_unchecked(assert_slot, &[name_rv.raw(), 1]) };
    // SAFETY: Standard 4-word tag-0 exception block `[assert_slot, str, int, blk]`.
    let multi_pkt = from_c_val(unsafe { caml_alloc_shr(4, 0) });
    // SAFETY: Writing 4 words.
    unsafe {
        write_block_words_unchecked(
            multi_pkt,
            &[
                assert_slot.raw(),
                tricky_str.raw(),
                RuntimeValue::from_i64_wrapping(42).raw(),
                plain_blk.raw(),
            ],
        );
    }
    let formatted = format_uncaught_exception(multi_pkt);
    check(
        formatted.contains("Assert_failure(")
            && formatted.contains("\\n")
            && formatted.contains("\\r")
            && formatted.contains("\\t")
            && formatted.contains("\\001")
            && formatted.contains("42, _)"),
        &format!("multi arg format: {formatted}"),
    )
}

/// Exercises scalar/comparison/field `%...` compiler intrinsics and `olang_rt_c_call_gc` routing.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn percent_int_cmp_and_field_intrinsics_covered() -> OlangResult<()> {
    // SAFETY: Attaching thread domain.
    let ds = unsafe { caml_domain_state_ptr() };
    let stdlib_fp: unsafe extern "C" fn(i64, i64, *const i64) -> i64 = olang_rt_stdlib_prim;
    // SAFETY: Function pointers and `*const c_void` share identical representation on target platforms.
    let fn_ptr = unsafe { ptr::from_ref(&stdlib_fp).cast::<*const c_void>().read() };
    let routed = [
        mk_str("%addint"),
        RuntimeValue::from_i64_wrapping(10).raw().cast_signed(),
        RuntimeValue::from_i64_wrapping(32).raw().cast_signed(),
    ];
    // SAFETY: Calling `olang_rt_c_call_gc` targeting `olang_rt_stdlib_prim`.
    let sum_bits = unsafe { olang_rt_c_call_gc(ds, fn_ptr, 3, routed.as_ptr()) };
    check(
        RuntimeValue::from_raw(sum_bits.cast_unsigned())
            .to_int63()?
            .raw()
            == 42,
        "routed %addint",
    )?;
    let bad_c_call = catch_caml_exception(|| {
        // SAFETY: Zero-arg `olang_rt_stdlib_prim` falls through to invalid arg raise.
        let _ = unsafe { olang_rt_c_call_gc(ds, fn_ptr, 0, ptr::null()) };
        RuntimeValue::UNIT
    });
    let neg_c_call = catch_caml_exception(|| {
        // SAFETY: Negative `num_args` rejected cleanly.
        let _ = unsafe { olang_rt_c_call_gc(ds, fn_ptr, -1, ptr::null()) };
        RuntimeValue::UNIT
    });
    let null_c_call = catch_caml_exception(|| {
        // SAFETY: Null `arg_ptr` with `num_args == 1` rejected cleanly.
        let _ = unsafe { olang_rt_c_call_gc(ds, fn_ptr, 1, ptr::null()) };
        RuntimeValue::UNIT
    });
    // SAFETY: Null `arg_ptr` with `num_args == 1` in `olang_rt_stdlib_prim` falls back to `&[]`.
    let free_null = unsafe { olang_rt_stdlib_prim(mk_str("caml_get_minor_free"), 1, ptr::null()) };
    check(
        matches!(bad_c_call, ArchCatchOutcome::Raised(_))
            && matches!(neg_c_call, ArchCatchOutcome::Raised(_))
            && matches!(null_c_call, ArchCatchOutcome::Raised(_))
            && free_null != 0,
        "0-arg, negative, and null-ptr c_call_gc / stdlib_prim paths",
    )?;

    let i10 = RuntimeValue::from_i64_wrapping(10).raw().cast_signed();
    let i3 = RuntimeValue::from_i64_wrapping(3).raw().cast_signed();
    let i0 = RuntimeValue::from_i64_wrapping(0).raw().cast_signed();
    let i1 = RuntimeValue::from_i64_wrapping(1).raw().cast_signed();

    for p in [
        "%identity",
        "%opaque",
        "%obj_magic",
        "%ignore",
        "%boolnot",
        "%negint",
    ] {
        let _ = call_prim(p, &[i0]);
        let _ = call_prim(p, &[i1]);
    }
    for p in [
        "%eq",
        "%noteq",
        "%equal",
        "%notequal",
        "%lessthan",
        "%lessequal",
        "%greaterthan",
        "%greaterequal",
        "%compare",
        "%addint",
        "%subint",
        "%mulint",
        "%divint",
        "%modint",
        "%andint",
        "%orint",
        "%xorint",
        "%lslint",
        "%lsrint",
        "%asrint",
    ] {
        let _ = call_prim(p, &[i10, i3]);
        let _ = call_prim(p, &[i3, i10]);
        let _ = call_prim(p, &[i3, i3]);
    }

    let cell = call_prim("%makemutable", &[i10]);
    check(call_prim("%field0", &[cell]) == i10, "%field0")?;
    let _ = call_prim("%setfield0", &[cell, i3]);
    check(call_prim("%obj_field", &[cell, i0]) == i3, "%obj_field")?;
    let _ = call_prim("%obj_set_field", &[cell, i0, i10]);
    // SAFETY: 2-word pair block.
    let pair = from_c_val(unsafe { caml_alloc_shr(2, 0) });
    // SAFETY: Initializing 2 fields.
    unsafe { write_block_words_unchecked(pair, &[i3.cast_unsigned(), i10.cast_unsigned()]) };
    check(
        call_prim("%field1", &[pair.raw().cast_signed()]) == i10,
        "%field1",
    )?;
    let _ = call_prim("%array_length", &[pair.raw().cast_signed()]);
    let _ = call_prim("%string_length", &[mk_str("abc")]);
    Ok(())
}

/// Exercises float and boxed-int `%...` compiler intrinsics plus zero-divisor and `%raise` unwinds.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn percent_float_and_boxed_int_intrinsics_covered() -> OlangResult<()> {
    let i10 = RuntimeValue::from_i64_wrapping(10).raw().cast_signed();
    let i3 = RuntimeValue::from_i64_wrapping(3).raw().cast_signed();
    let i0 = RuntimeValue::from_i64_wrapping(0).raw().cast_signed();
    let i1 = RuntimeValue::from_i64_wrapping(1).raw().cast_signed();
    // SAFETY: Allocating boxed floats and custom ints.
    let f2 = from_c_val(unsafe { caml_copy_double(2.5) })
        .raw()
        .cast_signed();
    // SAFETY: Boxed float.
    let f4 = from_c_val(unsafe { caml_copy_double(4.0) })
        .raw()
        .cast_signed();
    for fp in [
        "%negfloat",
        "%absfloat",
        "%addfloat",
        "%subfloat",
        "%mulfloat",
        "%divfloat",
        "%intoffloat",
    ] {
        let _ = call_prim(fp, &[f4, f2]);
    }
    let _ = call_prim("%floatofint", &[i10]);

    // SAFETY: Boxed int64/int32/nativeint.
    let b64_a = from_c_val(unsafe { caml_copy_int64(20) })
        .raw()
        .cast_signed();
    // SAFETY: Boxed int64.
    let b64_b = from_c_val(unsafe { caml_copy_int64(4) })
        .raw()
        .cast_signed();
    // SAFETY: Boxed int64 zero.
    let b64_z = from_c_val(unsafe { caml_copy_int64(0) })
        .raw()
        .cast_signed();
    // SAFETY: Boxed int32.
    let b32 = from_c_val(unsafe { caml_copy_int32(12) })
        .raw()
        .cast_signed();
    // SAFETY: Boxed nativeint.
    let bn = from_c_val(unsafe { caml_copy_nativeint(15) })
        .raw()
        .cast_signed();

    for p64 in [
        "%int64_neg",
        "%int64_add",
        "%int64_sub",
        "%int64_mul",
        "%int64_div",
        "%int64_mod",
        "%int64_and",
        "%int64_or",
        "%int64_xor",
    ] {
        let _ = call_prim(p64, &[b64_a, b64_b]);
    }
    for sh_p in ["%int64_lsl", "%int64_lsr", "%int64_asr"] {
        let _ = call_prim(sh_p, &[b64_a, i3]);
    }
    let _ = call_prim("%nativeint_neg", &[bn]);
    let _ = call_prim("%int64_of_int", &[i10]);
    let _ = call_prim("%int64_to_int", &[b64_a]);
    let _ = call_prim("%int32_of_int", &[i10]);
    let _ = call_prim("%int32_to_int", &[b32]);
    let _ = call_prim("%nativeint_of_int", &[i10]);
    let _ = call_prim("%nativeint_to_int", &[bn]);

    for (prim, p_args) in [
        ("%divint", &[i10, i0][..]),
        ("%int64_div", &[b64_a, b64_z][..]),
        ("%raise", &[i1][..]),
        ("%unknown_percent", &[][..]),
    ] {
        let out = catch_caml_exception(|| {
            let _ = call_prim(prim, p_args);
            RuntimeValue::UNIT
        });
        check(matches!(out, ArchCatchOutcome::Raised(_)), "expected raise")?;
    }
    Ok(())
}

/// Exercises `Bytes`/`String`, integer/float formatting/parsing, and IEEE-754 math `caml_*` primitives.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn bytes_format_parse_and_float_math_primitives_covered() -> OlangResult<()> {
    let i0 = RuntimeValue::from_i64_wrapping(0).raw().cast_signed();
    let i2 = RuntimeValue::from_i64_wrapping(2).raw().cast_signed();
    let i5 = RuntimeValue::from_i64_wrapping(5).raw().cast_signed();
    let ineg = RuntimeValue::from_i64_wrapping(-1).raw().cast_signed();
    let ch_a = RuntimeValue::from_i64_wrapping(65).raw().cast_signed();

    let buf = call_prim("caml_create_bytes", &[i5]);
    let _ = call_prim("caml_ml_bytes_length", &[buf]);
    let _ = call_prim("caml_fill_bytes", &[buf, i0, i5, ch_a]);
    let _ = call_prim("caml_fill_bytes", &[buf, i5, i5, ch_a]);
    let src = mk_str("hello");
    let _ = call_prim("caml_blit_string", &[src, i0, buf, i0, i5]);
    let _ = call_prim("caml_blit_bytes", &[buf, i0, buf, i5, i5]);
    let _ = call_prim("caml_string_of_bytes", &[buf]);
    let _ = call_prim("caml_bytes_set", &[buf, i0, ch_a]);
    let _ = call_prim("caml_string_get", &[buf, i0]);

    // SAFETY: Boxed int32/int64.
    let b32 = from_c_val(unsafe { caml_copy_int32(255) })
        .raw()
        .cast_signed();
    // SAFETY: Boxed int64.
    let b64 = from_c_val(unsafe { caml_copy_int64(255) })
        .raw()
        .cast_signed();
    for fmt in ["%d", "%x", "%X", "%o", "%u"] {
        let _ = call_prim("caml_format_int", &[mk_str(fmt), i5]);
    }
    let _ = call_prim("caml_int32_format", &[mk_str("%d"), b32]);
    let _ = call_prim("caml_int64_format", &[mk_str("%d"), b64]);

    for lit in ["42", "-0x1f", "+0o17", "0b101"] {
        let _ = call_prim("caml_int_of_string", &[mk_str(lit)]);
    }
    let _ = call_prim("caml_int32_of_string", &[mk_str("12")]);
    let _ = call_prim("caml_int64_of_string", &[mk_str("12")]);
    let _ = call_prim("caml_nativeint_of_string", &[mk_str("12")]);
    let _ = call_prim("caml_float_of_string", &[mk_str("3.25")]);

    for fval in [0.0, -0.0, 1.5, 1e20] {
        // SAFETY: Boxed float.
        let bf = from_c_val(unsafe { caml_copy_double(fval) })
            .raw()
            .cast_signed();
        let _ = call_prim("caml_format_float", &[mk_str("%.12g"), bf]);
    }
    let nope_s = mk_str("nope");
    let huge_s = mk_str("99999999999999");
    for (prim, p_args) in [
        ("caml_create_bytes", &[ineg][..]),
        ("caml_string_get", &[buf, ineg][..]),
        ("caml_bytes_set", &[buf, ineg, ch_a][..]),
        ("caml_int_of_string", &[nope_s][..]),
        ("caml_int32_of_string", &[huge_s][..]),
        ("caml_float_of_string", &[nope_s][..]),
    ] {
        let out = catch_caml_exception(|| {
            let _ = call_prim(prim, p_args);
            RuntimeValue::UNIT
        });
        check(
            matches!(out, ArchCatchOutcome::Raised(_)),
            "bounds/parse raise",
        )?;
    }

    exercise_ieee754_float_math_prims(i2);
    Ok(())
}

/// Exercises unary and binary IEEE-754 `caml_*_float` math primitives.
///
/// # Arguments
/// * `i2` - Tagged integer `2` word for `ldexp`.
fn exercise_ieee754_float_math_prims(i2: i64) {
    // SAFETY: Boxed floats `0.5` and `2.0`.
    let f_half = from_c_val(unsafe { caml_copy_double(0.5) })
        .raw()
        .cast_signed();
    // SAFETY: Boxed float `2.0`.
    let f_two = from_c_val(unsafe { caml_copy_double(2.0) })
        .raw()
        .cast_signed();
    let bits = call_prim("caml_int64_bits_of_float", &[f_two]);
    let _ = call_prim("caml_int64_float_of_bits", &[bits]);
    for m1 in [
        "caml_sqrt_float",
        "caml_exp_float",
        "caml_log_float",
        "caml_log10_float",
        "caml_expm1_float",
        "caml_log1p_float",
        "caml_cos_float",
        "caml_sin_float",
        "caml_tan_float",
        "caml_acos_float",
        "caml_asin_float",
        "caml_atan_float",
        "caml_cosh_float",
        "caml_sinh_float",
        "caml_tanh_float",
        "caml_asinh_float",
        "caml_atanh_float",
        "caml_ceil_float",
        "caml_floor_float",
        "caml_round_float",
        "caml_trunc_float",
        "caml_cbrt_float",
        "caml_exp2_float",
        "caml_log2_float",
        "caml_modf_float",
    ] {
        let _ = call_prim(m1, &[f_half]);
    }
    let _ = call_prim("caml_acosh_float", &[f_two]);
    let _ = call_prim("caml_fma_float", &[f_two, f_two, f_half]);
    let _ = call_prim("caml_make_vect", &[i2, f_two]);
    for m2 in [
        "caml_power_float",
        "caml_atan2_float",
        "caml_hypot_float",
        "caml_copysign_float",
        "caml_fmod_float",
    ] {
        let _ = call_prim(m2, &[f_two, f_half]);
    }
    let _ = call_prim("caml_ldexp_float", &[f_two, i2]);
}

/// Builds an OCaml cons-list of tagged integer ordinals.
///
/// # Arguments
/// * `ords` - Ordinals in reverse cons order.
///
/// # Returns
/// Raw `i64` list head word.
fn build_int_list(ords: &[i64]) -> i64 {
    let mut flist = RuntimeValue::from_i64_wrapping(0);
    for &ord in ords {
        // SAFETY: 2-word cons cell.
        let cell = from_c_val(unsafe { caml_alloc_shr(2, 0) });
        // SAFETY: Initializing cons cell.
        unsafe {
            write_block_words_unchecked(
                cell,
                &[RuntimeValue::from_i64_wrapping(ord).raw(), flist.raw()],
            );
        }
        flist = cell;
    }
    flist.raw().cast_signed()
}

/// Covers stdio and file channel I/O (`caml_ml_*`, `caml_sys_open`).
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn channel_and_file_io_primitives_covered() -> OlangResult<()> {
    let i0 = RuntimeValue::from_i64_wrapping(0).raw().cast_signed();
    let i1 = RuntimeValue::from_i64_wrapping(1).raw().cast_signed();
    let i2 = RuntimeValue::from_i64_wrapping(2).raw().cast_signed();
    let i6 = RuntimeValue::from_i64_wrapping(6).raw().cast_signed();
    let i9999 = RuntimeValue::from_i64_wrapping(9999).raw().cast_signed();
    let ch_nl = RuntimeValue::from_i64_wrapping(10).raw().cast_signed();

    let _ = call_prim("caml_ml_open_descriptor_in", &[i0]);
    let out1 = call_prim("caml_ml_open_descriptor_out", &[i1]);
    let out2 = call_prim("caml_ml_open_descriptor_out", &[i2]);
    let _ = call_prim("caml_ml_out_channels_list", &[]);
    let _ = call_prim("caml_ml_flush", &[out1]);
    let _ = call_prim("caml_ml_flush", &[i9999]);
    let _ = call_prim("caml_ml_output_char", &[i9999, ch_nl]);
    let _ = call_prim("caml_ml_output", &[i9999, mk_str("x"), i0, i1]);
    let _ = call_prim("caml_ml_close_channel", &[i9999]);
    let _ = call_prim("caml_ml_output_char", &[out1, ch_nl]);
    let _ = call_prim("caml_ml_output", &[out2, mk_str("e"), i0, i1]);
    let _ = call_prim("caml_ml_flush", &[out1]);
    let _ = call_prim("caml_ml_flush", &[out2]);
    let _ = call_prim("caml_ml_set_binary_mode", &[out1, i1]);

    let tmp = std::env::temp_dir().join(format!("olang_rt_io_{}.txt", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let p_str = mk_str(&tmp.display().to_string());

    let bad_path = mk_str("/nonexistent_olang_dir_xyz_999/nope.txt");
    let all_flags = build_int_list(&[8, 7, 6, 5, 4, 3, 2, 1, 0]);
    let open_fail = catch_caml_exception(|| {
        let _ = call_prim("caml_sys_open", &[bad_path, all_flags, i0]);
        RuntimeValue::UNIT
    });
    check(
        matches!(open_fail, ArchCatchOutcome::Raised(_)),
        "sys_open err",
    )?;

    let wfd = call_prim("caml_sys_open", &[p_str, build_int_list(&[4, 3, 1]), i0]);
    let _ = call_prim("caml_ml_output", &[wfd, mk_str("hi\r\nxy"), i0, i6]);
    let _ = call_prim("caml_ml_flush", &[wfd]);
    let _ = call_prim("caml_ml_pos_out", &[wfd]);
    let _ = call_prim("caml_ml_channel_size", &[wfd]);
    let _ = call_prim("caml_ml_close_channel", &[wfd]);
    let _ = call_prim("caml_ml_out_channels_list", &[]);

    let rfd = call_prim("caml_sys_open", &[p_str, build_int_list(&[0]), i0]);
    let _ = call_prim("caml_ml_output_char", &[rfd, ch_nl]);
    let flush_ro_err = catch_caml_exception(|| {
        let _ = call_prim("caml_ml_flush", &[rfd]);
        RuntimeValue::UNIT
    });
    check(
        matches!(flush_ro_err, ArchCatchOutcome::Raised(_)),
        "ro flush err",
    )?;

    let line1 = call_prim("caml_ml_input_scan_line_full", &[rfd]);
    // SAFETY: `line1` is a `String_tag` block.
    check(
        unsafe { RuntimeValue::from_raw(line1.cast_unsigned()).string_bytes()? } == b"hi",
        "scan line 1",
    )?;
    let _ = call_prim("caml_ml_input_char", &[rfd]);
    let _ = call_prim("caml_ml_input_scan_line_full", &[rfd]);
    for eof_op in ["caml_ml_input_char", "caml_ml_input_scan_line_full"] {
        let eof_res = catch_caml_exception(|| {
            let _ = call_prim(eof_op, &[rfd]);
            RuntimeValue::UNIT
        });
        check(matches!(eof_res, ArchCatchOutcome::Raised(_)), "EOF raises")?;
    }
    let _ = call_prim("caml_ml_seek_in", &[rfd, i0]);
    let rbuf = call_prim("caml_create_bytes", &[i6]);
    let _ = call_prim("caml_ml_input", &[rfd, rbuf, i0, i2]);
    let _ = call_prim("caml_ml_input", &[rfd, rbuf, i6, i2]);
    let _ = call_prim("caml_ml_seek_in", &[i9999, i0]);
    let _ = call_prim("caml_ml_pos_in", &[i9999]);
    let _ = call_prim("caml_ml_channel_size", &[i9999]);
    let _ = call_prim("caml_ml_close_channel", &[rfd]);
    let _ = std::fs::remove_file(&tmp);
    Ok(())
}

/// Covers `Sys`, `Gc`, `Obj`, `Lazy`, `Domain`, and `Printexc` runtime queries.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn sys_gc_obj_lazy_and_domain_primitives_covered() -> OlangResult<()> {
    let i0 = RuntimeValue::from_i64_wrapping(0).raw().cast_signed();
    let i1 = RuntimeValue::from_i64_wrapping(1).raw().cast_signed();
    let mut sblk_slot: i64 = mk_str(".");
    // SAFETY: `sblk_slot` remains pinned on this stack frame until `caml_remove_global_root` below.
    unsafe {
        caml_register_global_root(&raw mut sblk_slot);
    }

    for q in [
        "caml_sys_get_argv",
        "caml_sys_argv",
        "caml_sys_executable_name",
        "caml_sys_get_config",
        "caml_sys_const_word_size",
        "caml_sys_const_int_size",
        "caml_sys_const_big_endian",
        "caml_sys_const_ostype_unix",
        "caml_sys_const_ostype_win32",
        "caml_sys_const_ostype_cygwin",
        "caml_sys_getcwd",
        "caml_gc_minor",
        "caml_gc_full_major",
        "caml_get_minor_free",
        "caml_domain_self",
        "caml_recommended_domain_count",
        "caml_backtrace_status",
    ] {
        let _ = call_prim(q, &[]);
    }
    let _ = call_prim("caml_sys_file_exists", &[sblk_slot]);
    let _ = call_prim("caml_sys_getenv", &[mk_str("PATH")]);
    let env_miss = catch_caml_exception(|| {
        let _ = call_prim("caml_sys_getenv", &[mk_str("__OLANG_NONEXISTENT_ENV__")]);
        RuntimeValue::UNIT
    });
    check(
        matches!(env_miss, ArchCatchOutcome::Raised(_)),
        "missing env",
    )?;

    let _ = call_prim("caml_obj_tag", &[i0]);
    let _ = call_prim("caml_obj_tag", &[sblk_slot]);
    // SAFETY: Unregistering `sblk_slot` before it drops out of scope.
    unsafe {
        caml_remove_global_root(&raw mut sblk_slot);
    }
    let _ = call_prim("caml_lazy_is_val", &[i0]);
    let fwd = call_prim("caml_lazy_make_forward", &[i1]);
    let _ = call_prim("caml_lazy_is_val", &[fwd]);
    let _ = call_prim("caml_record_backtrace", &[i1]);

    let fmt_d = mk_str("%d");
    let i42 = RuntimeValue::from_i64_wrapping(42).raw().cast_signed();
    let i2 = RuntimeValue::from_i64_wrapping(2).raw().cast_signed();
    let i10 = RuntimeValue::from_i64_wrapping(10).raw().cast_signed();
    // SAFETY: Exercising direct I/O C entrypoints with valid tagged integers and live `String_tag` blocks.
    unsafe {
        let ds = ptr::null_mut();
        let s42 = olang_rt::ffi::program_entry::olang_rt_io_format_int(ds, fmt_d, i42);
        let slen = olang_rt::ffi::program_entry::olang_rt_io_string_len(ds, s42);
        let ch = olang_rt::ffi::program_entry::olang_rt_io_open_desc_out(ds, i2);
        let u1 = olang_rt::ffi::program_entry::olang_rt_io_output(ds, ch, s42, i0, slen);
        let u2 = olang_rt::ffi::program_entry::olang_rt_io_output_char(ds, ch, i10);
        let u3 = olang_rt::ffi::program_entry::olang_rt_io_flush(ds, ch);
        let mv = olang_rt::ffi::program_entry::olang_rt_make_vect(ds, i2, i42);
        let h0 = olang_rt::ffi::program_entry::olang_rt_hashtbl_ctl(ds, i0);
        let h1 = olang_rt::ffi::program_entry::olang_rt_hashtbl_ctl(ds, i1);
        let h2 = olang_rt::ffi::program_entry::olang_rt_hashtbl_ctl(ds, i2);
        check(
            slen == i2
                && u1 == 1
                && u2 == 1
                && u3 == 1
                && mv != 0
                && h0 == 1
                && h1 == 3
                && (h2 & 1) == 1,
            "direct olang_rt_io_*, make_vect, and hashtbl_ctl entrypoints run cleanly",
        )?;
    }
    Ok(())
}

/// Exercises generic `Clone` implementations without triggering `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Reference to clone.
///
/// # Returns
/// Cloned value.
fn clone_any<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Verifies [`HostOsType`] and [`ChannelTranslationMode`] `CRLF <-> LF` encoders/decoders,
/// stream readers, derived traits, and `caml_ml_set_binary_mode` across all branches.
///
/// # Errors
/// Returns [`OlangError`] if any OS config or `CRLF <-> LF` translation check fails.
fn host_os_type_and_channel_crlf_translation_cover_all_branches() -> OlangResult<()> {
    use olang_rt::ffi::program_entry::{ChannelTranslationMode, HostOsType};
    use std::collections::HashSet;
    use std::io::Cursor;

    let copy_os = |o: HostOsType| o;
    let copy_mode = |m: ChannelTranslationMode| m;

    let mut os_set = HashSet::new();
    let _ = os_set.insert(clone_any(&HostOsType::Unix));
    let _ = os_set.insert(copy_os(HostOsType::Win32));
    let _ = os_set.insert(HostOsType::Cygwin);
    let mut mode_set = HashSet::new();
    let _ = mode_set.insert(clone_any(&ChannelTranslationMode::default()));
    let _ = mode_set.insert(copy_mode(ChannelTranslationMode::TextCrLf));

    check(
        os_set.len() == 3
            && mode_set.len() == 2
            && HostOsType::Unix.config_os_type_bytes() == b"Unix"
            && HostOsType::Win32.config_os_type_bytes() == b"Win32"
            && HostOsType::Cygwin.config_os_type_bytes() == b"Cygwin"
            && HostOsType::Unix.is_unix()
            && !HostOsType::Unix.is_win32()
            && !HostOsType::Unix.is_cygwin()
            && HostOsType::Win32.is_win32()
            && !HostOsType::Win32.is_unix()
            && HostOsType::Cygwin.is_cygwin()
            && HostOsType::Unix.default_channel_translation() == ChannelTranslationMode::Binary
            && HostOsType::Cygwin.default_channel_translation() == ChannelTranslationMode::Binary
            && HostOsType::Win32.default_channel_translation() == ChannelTranslationMode::TextCrLf
            && ChannelTranslationMode::from_binary_flag_on(HostOsType::Win32, true)
                == ChannelTranslationMode::Binary
            && ChannelTranslationMode::from_binary_flag_on(HostOsType::Win32, false)
                == ChannelTranslationMode::TextCrLf
            && !format!(
                "{:?}{:?}",
                HostOsType::current_host(),
                ChannelTranslationMode::TextCrLf
            )
            .is_empty(),
        "HostOsType and ChannelTranslationMode metadata and traits",
    )?;

    check(
        ChannelTranslationMode::Binary.encode_output_bytes(b"a\nb") == b"a\nb"
            && ChannelTranslationMode::TextCrLf.encode_output_bytes(b"a\nb\n") == b"a\r\nb\r\n"
            && ChannelTranslationMode::Binary.decode_input_bytes(b"a\r\nb") == b"a\r\nb"
            && ChannelTranslationMode::TextCrLf.decode_input_bytes(b"a\r\nb\rc\r") == b"a\nb\rc\r",
        "encode_output_bytes and decode_input_bytes CRLF <-> LF roundtrips",
    )?;

    // Streaming `read_translated_byte` & `read_translated_into` across `\r\n`, bare `\r` + `'x'`, and trailing `\r` at EOF:
    let mut cur_crlf = Cursor::new(b"a\r\n\rx\r".to_vec());
    let mut stash = None;
    let mut out_buf = [0_u8; 8];
    let n_read = ChannelTranslationMode::TextCrLf.read_translated_into(
        &mut cur_crlf,
        &mut stash,
        &mut out_buf,
    );
    check(
        out_buf.get(..n_read) == Some(b"a\n\rx\r".as_slice())
            && ChannelTranslationMode::TextCrLf
                .read_translated_byte(&mut cur_crlf, &mut stash)
                .is_none(),
        "TextCrLf streaming read_translated_into & EOF",
    )?;

    // Exercise Binary mode with pre-populated stashed byte vs empty stash, plus exact buffer fill:
    let mut cur_bin = Cursor::new(b"yz".to_vec());
    let mut bin_stash = Some(b'x');
    let mut two_buf = [0_u8; 2];
    let mut two_buf2 = [0_u8; 2];
    let n_bin1 = ChannelTranslationMode::Binary.read_translated_into(
        &mut cur_bin,
        &mut bin_stash,
        &mut two_buf,
    );
    let n_bin2 = ChannelTranslationMode::Binary.read_translated_into(
        &mut cur_bin,
        &mut bin_stash,
        &mut two_buf2,
    );
    check(
        n_bin1 == 2 && two_buf == *b"xy" && n_bin2 == 1 && two_buf2.first() == Some(&b'z'),
        "Binary read_translated_into drains stashed byte then fast-paths",
    )?;

    let i_neg1 = RuntimeValue::from_i64_wrapping(-1).raw().cast_signed();
    let i0 = RuntimeValue::from_i64_wrapping(0).raw().cast_signed();
    let i1 = RuntimeValue::from_i64_wrapping(1).raw().cast_signed();
    let i2 = RuntimeValue::from_i64_wrapping(2).raw().cast_signed();
    let i9999 = RuntimeValue::from_i64_wrapping(9999).raw().cast_signed();
    let out_fd = call_prim("caml_ml_open_descriptor_out", &[i1]);
    let _ = call_prim("caml_ml_set_binary_mode", &[out_fd, i0]);
    let _ = call_prim("caml_ml_set_binary_mode", &[out_fd, i1]);
    let _ = call_prim("caml_ml_set_binary_mode", &[i2, i1]);
    let _ = call_prim("caml_ml_set_binary_mode", &[i2, i0]);
    let _ = call_prim("caml_ml_set_binary_mode", &[i_neg1, i0]);
    let _ = call_prim("caml_ml_set_binary_mode", &[i9999, i1]);
    exercise_pe_image_stackmap_registration_branches();
    Ok(())
}

/// Builds a synthetic `4096`-byte `PE32+` header page for testing [`olang_rt::ffi::program_entry::register_pe_image_stackmaps_from_base`].
///
/// # Arguments
/// * `size_of_image` - `OptionalHeader.SizeOfImage` value.
/// * `sec_name` - 8-byte `IMAGE_SECTION_HEADER.Name`.
/// * `sec_va` - `IMAGE_SECTION_HEADER.VirtualAddress`.
/// * `sec_vsize` - `IMAGE_SECTION_HEADER.VirtualSize`.
///
/// # Returns
/// `4096`-byte synthetic `PE32+` page with a valid 16-byte `StackMap` v3 sentinel at `+0x200`.
fn build_synthetic_pe32_page(
    size_of_image: u32,
    sec_name: [u8; 8],
    sec_va: u32,
    sec_vsize: u32,
) -> [u8; 4096] {
    let mut page = [0_u8; 4096];
    let write_at = |buf: &mut [u8; 4096], offset: usize, src: &[u8]| {
        if let Some(dst) = buf.get_mut(offset..offset.saturating_add(src.len())) {
            dst.copy_from_slice(src);
        }
    };
    write_at(&mut page, 0, b"MZ");
    write_at(&mut page, 0x3C, &0x40_u32.to_le_bytes());
    write_at(&mut page, 0x40, b"PE\0\0");
    write_at(&mut page, 0x46, &1_u16.to_le_bytes());
    write_at(&mut page, 0x54, &64_u16.to_le_bytes());
    write_at(&mut page, 0x58, &0x020B_u16.to_le_bytes());
    write_at(&mut page, 0x90, &size_of_image.to_le_bytes());
    write_at(&mut page, 152, &sec_name);
    write_at(&mut page, 160, &sec_vsize.to_le_bytes());
    write_at(&mut page, 164, &sec_va.to_le_bytes());
    write_at(&mut page, 0x200, &[3_u8, 0, 0, 0]);
    page
}

/// Exercises every branch of [`olang_rt::ffi::program_entry::register_pe_image_stackmaps_from_base`].
fn exercise_pe_image_stackmap_registration_branches() {
    use olang_rt::ffi::program_entry::register_pe_image_stackmaps_from_base;
    use std::sync::OnceLock;

    /// Static synthetic `PE32+` page whose `.llvm_st` range remains valid for the process lifetime.
    static VALID_PE_STACKMAP_PAGE: OnceLock<[u8; 4096]> = OnceLock::new();

    let invalid_hdr = [0_u8; 4096];
    let tiny_img = build_synthetic_pe32_page(2048, *b".llvm_st", 0x200, 16);
    let oob_sec = build_synthetic_pe32_page(4096, *b".llvm_st", 4096, 16);
    let no_stackmap = build_synthetic_pe32_page(4096, *b".text\0\0\0", 0x200, 16);
    let zero_vsize = build_synthetic_pe32_page(4096, *b".llvm_st", 0x200, 0);
    let valid_stackmap = VALID_PE_STACKMAP_PAGE
        .get_or_init(|| build_synthetic_pe32_page(4096, *b".llvm_st", 0x200, 16));
    for page in [
        &invalid_hdr,
        &tiny_img,
        &oob_sec,
        &no_stackmap,
        &zero_vsize,
        valid_stackmap,
    ] {
        // SAFETY: Rejected pages are not retained; `valid_stackmap` has `'static` backing storage.
        unsafe {
            register_pe_image_stackmaps_from_base(page.as_ptr());
        }
    }
}

/// Exercises optional subsystem modularization (`olang_rt_reset_optional_subsystems`, individual
/// `olang_rt_enable_*_subsys` hooks, `olang_rt_enable_all_subsystems`) and `>= 65`-slot multi-word
/// bitmap decoding in [`olang_rt_register_unit_frametable`].
///
/// # Errors
/// Returns [`OlangError`] if disabled-hook fallback or multi-word frametable registration fails.
fn optional_subsystem_modularization_and_multiword_frametable_covered() -> OlangResult<()> {
    use olang_rt::ffi::program_entry::{
        olang_rt_enable_all_subsystems, olang_rt_enable_bigarray_subsys,
        olang_rt_enable_dynlink_subsys, olang_rt_enable_marshal_subsys,
        olang_rt_enable_mod_oo_subsys, olang_rt_enable_runtime_events_subsys,
        olang_rt_enable_unix_subsys, olang_rt_reset_optional_subsystems,
    };

    // Multi-word (66-slot => 2 bitmap words) frametable site: slots 0 and 65 live.
    let multiword_ft: [i64; 5] = [1, 0x0010_0001, 66, 1, 2];
    // SAFETY: `multiword_ft` has `[count=1, loc, slots=66, w0=1, w1=2]` (5 `i64` words).
    unsafe {
        olang_rt_register_unit_frametable(77, multiword_ft.as_ptr());
    }

    olang_rt_reset_optional_subsystems();
    let unit_arg = [RuntimeValue::UNIT.raw().cast_signed()];
    for disabled_prim in [
        "caml_unix_getpid",
        "caml_dynlink_is_native",
        "caml_oo_is_null_self",
        "caml_ba_num_dims",
        "caml_output_value_to_string",
        "caml_eventlog_pause",
        "caml_thread_initialize",
    ] {
        let name_bits = mk_str(disabled_prim);
        let outcome = catch_caml_exception(|| {
            // SAFETY: `name_bits` is a live `String_tag` block and `unit_arg` has 1 element.
            let _ = unsafe { olang_rt_stdlib_prim(name_bits, 1, unit_arg.as_ptr()) };
            RuntimeValue::UNIT
        });
        check(
            matches!(outcome, ArchCatchOutcome::Raised(_)),
            &format!("disabled optional primitive '{disabled_prim}' must raise"),
        )?;
    }

    olang_rt_enable_unix_subsys();
    let pid_name = mk_str("caml_unix_getpid");
    let thr_name = mk_str("caml_thread_initialize");
    // SAFETY: `caml_unix_getpid` and `caml_thread_initialize` take 1 unit argument and Unix/Thread are enabled.
    let pid_val = unsafe { olang_rt_stdlib_prim(pid_name, 1, unit_arg.as_ptr()) };
    // SAFETY: `thr_name` is a live `String_tag` block and `unit_arg` has 1 element.
    let thr_val = unsafe { olang_rt_stdlib_prim(thr_name, 1, unit_arg.as_ptr()) };
    check(
        pid_val != 0 && thr_val == 1,
        "caml_unix_getpid and caml_thread_initialize succeed once enabled",
    )?;

    olang_rt_enable_dynlink_subsys();
    let dl_name = mk_str("caml_dynlink_is_native");
    // SAFETY: `caml_dynlink_is_native` takes 1 unit argument and Dynlink subsystem is enabled.
    let dl_val = unsafe { olang_rt_stdlib_prim(dl_name, 1, unit_arg.as_ptr()) };
    check(dl_val != 0, "caml_dynlink_is_native succeeds once enabled")?;

    olang_rt_enable_mod_oo_subsys();
    let oo_name = mk_str("caml_oo_is_null_self");
    // SAFETY: `caml_oo_is_null_self` takes 1 immediate/obj argument and ModOo subsystem is enabled.
    let oo_val = unsafe { olang_rt_stdlib_prim(oo_name, 1, unit_arg.as_ptr()) };
    check(oo_val != 0, "caml_oo_is_null_self succeeds once enabled")?;

    olang_rt_enable_bigarray_subsys();
    olang_rt_enable_marshal_subsys();
    let m_name = mk_str("caml_output_value_to_string");
    let m_args = [
        RuntimeValue::UNIT.raw().cast_signed(),
        RuntimeValue::from_i64_wrapping(0).raw().cast_signed(),
    ];
    // SAFETY: `caml_output_value_to_string` takes `(val, flags_list)` and Marshal subsystem is enabled.
    let m_val = unsafe { olang_rt_stdlib_prim(m_name, 2, m_args.as_ptr()) };
    olang_rt_enable_runtime_events_subsys();
    let ev_name = mk_str("caml_eventlog_pause");
    // SAFETY: `caml_eventlog_pause` takes 1 unit argument and Runtime_events subsystem is enabled.
    let ev_val = unsafe { olang_rt_stdlib_prim(ev_name, 1, unit_arg.as_ptr()) };
    check(
        m_val != 0 && ev_val == 1,
        "caml_output_value_to_string and caml_eventlog_pause succeed once enabled",
    )?;

    olang_rt_enable_all_subsystems();
    Ok(())
}

/// Orchestrates all `program_entry` startup, `%...` intrinsic, `caml_*` primitive, channel I/O,
/// `Gc.full_major`, and `PE32+` stackmap registration coverage stages sequentially so singleton
/// `GlobalFfiRuntime` (`MajorHeap`, `FrametableRegistry`, `channels`, `argv_strings`) mutations never race.
///
/// # Errors
/// Returns [`OlangError`] if any stage fails.
pub(super) fn program_entry_and_stdlib_primitives_all_branches_covered() -> OlangResult<()> {
    channel_and_file_io_primitives_covered()?;
    startup_argv_frametable_try_region_and_run_main_covered()?;
    uncaught_exception_formatter_covers_all_branches()?;
    percent_int_cmp_and_field_intrinsics_covered()?;
    percent_float_and_boxed_int_intrinsics_covered()?;
    bytes_format_parse_and_float_math_primitives_covered()?;
    sys_gc_obj_lazy_and_domain_primitives_covered()?;
    host_os_type_and_channel_crlf_translation_cover_all_branches()?;
    optional_subsystem_modularization_and_multiword_frametable_covered()
}
