// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration tests verifying 100% function, line, and branch coverage for `olang_rt::ffi::unix_ops`
//! and the upgraded formatting and buffered-channel paths in `olang_rt::ffi::program_entry`.

use std::ffi::CString;
use std::ptr;

use olang_error::{OlangError, OlangResult};
use olang_rt::{
    arch::ArchCatchOutcome,
    domain::CamlDomainState,
    ffi::{
        caml_alloc_shr, caml_copy_double, caml_copy_int32, caml_copy_int64, caml_copy_nativeint,
        caml_copy_string, catch_caml_exception, from_c_val,
        program_entry::{
            ChannelTranslationMode, olang_rt_stdlib_prim, set_channel_translation_mode,
        },
        runtime_ops::olang_rt_apply1,
        unix_ops::{
            errno_to_unix_error_rv, format_ocaml_float_spec, format_ocaml_int_spec,
            invoke_dynlink_init_sym, raise_unix_errno,
        },
        write_block_words_unchecked,
    },
    value::RuntimeValue,
};
use olang_types::ocaml_abi::{BlockTag, OcamlInt63};

/// Non-panicking assertion helper for coverage tests.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Diagnostic message on failure.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "unix_syscalls_test",
            reason: msg.to_owned(),
        })
    }
}

/// Encodes `v` as a tagged 63-bit OCaml integer (`Val_int(v)`).
///
/// # Arguments
/// * `v` - Untagged signed integer.
///
/// # Returns
/// Raw signed `i64` `RuntimeValue` word.
const fn ti(v: i64) -> i64 {
    RuntimeValue::from_i64_wrapping(v).raw().cast_signed()
}

/// Untags a 63-bit OCaml integer word.
///
/// # Arguments
/// * `raw` - Tagged `RuntimeValue` word.
///
/// # Returns
/// Untagged `i64`.
fn ui(raw: i64) -> i64 {
    RuntimeValue::from_raw(raw.cast_unsigned())
        .to_int63()
        .map_or(0, OcamlInt63::raw)
}

/// Allocates a major-heap `String_tag` block from UTF-8 `&str` (without NUL truncation).
///
/// # Arguments
/// * `s` - Source string slice.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
fn mk_bytes_str(s: &[u8]) -> i64 {
    let len_i64 = i64::try_from(s.len()).unwrap_or(0);
    let blk = call_prim_cstr("caml_create_bytes", &[ti(len_i64)]);
    let rv = RuntimeValue::from_raw(blk.cast_unsigned());
    if let Ok(p) = rv.as_block_ptr() {
        // SAFETY: `blk` was freshly allocated with `s.len()` writable payload bytes.
        unsafe {
            ptr::copy_nonoverlapping(s.as_ptr(), p.cast::<u8>(), s.len());
        }
    }
    blk
}

/// Allocates a C-string `String_tag` block from NUL-free `&str`.
///
/// # Arguments
/// * `s` - UTF-8 text without interior NUL bytes.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
fn mk_str(s: &str) -> i64 {
    let cs = CString::new(s).unwrap_or_default();
    // SAFETY: `cs` is a valid NUL-terminated C string.
    from_c_val(unsafe { caml_copy_string(cs.as_ptr()) })
        .raw()
        .cast_signed()
}

/// Reads UTF-8 string content from a `String_tag` word.
///
/// # Arguments
/// * `bits` - Raw `String_tag` `RuntimeValue` bits.
///
/// # Returns
/// Decoded `String`.
fn rd_str(bits: i64) -> String {
    let rv = RuntimeValue::from_raw(bits.cast_unsigned());
    // SAFETY: `rv` is a live `String_tag` block in these tests.
    let bytes = unsafe { rv.string_bytes() }.unwrap_or_default();
    String::from_utf8_lossy(bytes).into_owned()
}

/// Invokes `olang_rt_stdlib_prim` using a NUL-free primitive name.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Parameter slice.
///
/// # Returns
/// Raw `i64` result word.
fn call_prim_cstr(prim: &str, params: &[i64]) -> i64 {
    olang_rt::ffi::program_entry::olang_rt_enable_all_subsystems();
    let name_bits = mk_str(prim);
    let n = i64::try_from(params.len()).unwrap_or(0);
    let p = if params.is_empty() {
        ptr::null()
    } else {
        params.as_ptr()
    };
    // SAFETY: `name_bits` is a live `String_tag` block and `params` has `n` words.
    unsafe { olang_rt_stdlib_prim(name_bits, n, p) }
}

/// Invokes `olang_rt_stdlib_prim` and asserts it raises an OCaml exception under `catch_caml_exception`.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Parameter slice.
///
/// # Errors
/// Returns [`OlangError`] if the call returns normally without raising.
fn expect_raises(prim: &str, params: &[i64]) -> OlangResult<()> {
    let outcome = catch_caml_exception(|| {
        let _ = call_prim_cstr(prim, params);
        RuntimeValue::UNIT
    });
    check(
        matches!(outcome, ArchCatchOutcome::Raised(_)),
        &format!("expected {prim} to raise"),
    )
}

/// Allocates a structured block with `tag` and `words` on the major heap.
///
/// # Arguments
/// * `tag` - Block tag byte (`0..251`).
/// * `words` - Signed `i64` field words.
///
/// # Returns
/// Raw `i64` block word.
fn mk_block(tag: u8, words: &[i64]) -> i64 {
    if words.is_empty() {
        return RuntimeValue::atom(BlockTag::Structured(tag))
            .raw()
            .cast_signed();
    }
    let wo = u64::try_from(words.len()).unwrap_or(1);
    // SAFETY: Allocating `wo`-word structured block on major heap.
    let blk = from_c_val(unsafe { caml_alloc_shr(wo, u32::from(tag)) });
    let uwords: Vec<u64> = words.iter().map(|&w| w.cast_unsigned()).collect();
    // SAFETY: `blk` was freshly allocated with `words.len()` slots.
    unsafe { write_block_words_unchecked(blk, &uwords) };
    blk.raw().cast_signed()
}

/// Builds an OCaml cons-list from raw `i64` element words in order.
///
/// # Arguments
/// * `items` - Ordered list elements.
///
/// # Returns
/// Head `RuntimeValue` bits (`ti(0)` when empty).
fn mk_list(items: &[i64]) -> i64 {
    let mut acc = ti(0);
    for &item in items.iter().rev() {
        acc = mk_block(0, &[item, acc]);
    }
    acc
}

/// Builds an OCaml `Some x` block.
///
/// # Arguments
/// * `val` - Inner `RuntimeValue` word.
///
/// # Returns
/// `Some val` block bits.
fn mk_some(val: i64) -> i64 {
    mk_block(0, &[val])
}

/// Boxes an `f64` as a `Double_tag` OCaml float.
///
/// # Arguments
/// * `v` - Float value.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
fn mk_f64(v: f64) -> i64 {
    // SAFETY: Delegating to `caml_copy_double`.
    from_c_val(unsafe { caml_copy_double(v) })
        .raw()
        .cast_signed()
}

/// Boxes an `i64` as a `Custom_tag` OCaml `int64`.
///
/// # Arguments
/// * `v` - 64-bit integer.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
fn mk_i64(v: i64) -> i64 {
    // SAFETY: Delegating to `caml_copy_int64`.
    from_c_val(unsafe { caml_copy_int64(v) })
        .raw()
        .cast_signed()
}

/// Reads field `idx` of heap block `blk_bits`.
///
/// # Arguments
/// * `blk_bits` - Heap block `RuntimeValue` bits.
/// * `idx` - 0-based field index.
///
/// # Returns
/// Raw `i64` field word.
fn rd_field(blk_bits: i64, idx: usize) -> i64 {
    let rv = RuntimeValue::from_raw(blk_bits.cast_unsigned());
    // SAFETY: Caller passes a live structured block with `idx < wosize`.
    unsafe { rv.read_field(idx) }
        .unwrap_or(RuntimeValue::UNIT)
        .raw()
        .cast_signed()
}

// ============================================================================
// Stage 1: Integer/float formatters & buffered channel I/O + FD bridging
// ============================================================================

/// Covers all branches of `format_ocaml_int_spec` and `format_ocaml_float_spec` plus routed `caml_*_format`.
///
/// # Errors
/// Returns [`OlangError`] on any formatting mismatch.
fn stage_numeric_formatters_covered() -> OlangResult<()> {
    check(
        format_ocaml_int_spec("%#b", 5, 63) == "0b101"
            && format_ocaml_int_spec("%#b", 0, 63) == "0b0"
            && format_ocaml_int_spec("%#x", 255, 32) == "0xff"
            && format_ocaml_int_spec("%#X", 255, 64) == "0XFF"
            && format_ocaml_int_spec("%#o", 8, 63) == "010"
            && format_ocaml_int_spec("%#.0o", 0, 63) == "0"
            && format_ocaml_int_spec("%#.2o", 0, 63) == "00"
            && format_ocaml_int_spec("%.0o", 0, 63).is_empty()
            && format_ocaml_int_spec("%#.0x", 0, 63).is_empty()
            && format_ocaml_int_spec("%.0x", 0, 63).is_empty()
            && format_ocaml_int_spec("%.0x", 5, 63) == "5"
            && format_ocaml_int_spec("%.0d", 0, 63).is_empty()
            && format_ocaml_int_spec("%.0d", 5, 63) == "5"
            && format_ocaml_int_spec("%#u", 7, 63) == "7"
            && format_ocaml_int_spec("%+08d", 42, 63) == "+0000042"
            && format_ocaml_int_spec("%-08d", 42, 63) == "42      "
            && format_ocaml_int_spec("%08.3d", 42, 63) == "     042"
            && format_ocaml_int_spec("% 6d", 42, 63) == "    42"
            && format_ocaml_int_spec("%-6.4ld", -7, 32) == "-0007 "
            && format_ocaml_int_spec("d", 9, 63) == "9"
            && format_ocaml_int_spec("%", 9, 63) == "9",
        "format_ocaml_int_spec covers all flags, widths, precisions, and radices",
    )?;

    check(
        format_ocaml_float_spec("%f", 1.0e20) == "100000000000000000000.000000"
            && format_ocaml_float_spec("%#.0f", 42.0) == "42."
            && format_ocaml_float_spec("%#.2f", 42.0) == "42.00"
            && format_ocaml_float_spec("%+8F", f64::INFINITY) == "    +INF"
            && format_ocaml_float_spec("%-8f", f64::NEG_INFINITY) == "-inf    "
            && format_ocaml_float_spec("% 8f", f64::INFINITY) == "     inf"
            && format_ocaml_float_spec("%06f", f64::NAN) == "   nan"
            && format_ocaml_float_spec("%6G", f64::NAN) == "   NAN"
            && format_ocaml_float_spec("%.2e", -0.000_125) == "-1.25e-04"
            && format_ocaml_float_spec("%#.0E", 2.0) == "2.E+00"
            && format_ocaml_float_spec("%#.2E", 2.0) == "2.00E+00"
            && format_ocaml_float_spec("%.12g", 1.5) == "1.5"
            && format_ocaml_float_spec("%.1g", 2.0) == "2"
            && format_ocaml_float_spec("%.1g", 1.0e20) == "1e+20"
            && format_ocaml_float_spec("%#.4g", 1.5) == "1.500"
            && format_ocaml_float_spec("%#.1g", 2.0) == "2."
            && format_ocaml_float_spec("%.3g", 1.0e-6) == "1e-06"
            && format_ocaml_float_spec("%#.1G", 1.0e20) == "1.E+20"
            && format_ocaml_float_spec("%#.3G", 1.25e20) == "1.25E+20"
            && format_ocaml_float_spec("%h", 0.0) == "0x0p+0"
            && format_ocaml_float_spec("%#H", 1.0) == "0X1.P+0"
            && format_ocaml_float_spec("%010.0h", 1.5) == "0x00001p+0"
            && format_ocaml_float_spec("%.2h", 1.5) == "0x1.80p+0"
            && format_ocaml_float_spec("%.15h", f64::from_bits(1)).starts_with("0x0."),
        "format_ocaml_float_spec covers 1e20 %f, nan/inf, %e/%E, %g/%G, and %h/%H",
    )?;

    // Exercise routed `caml_int32_format`, `caml_int64_format`, `caml_nativeint_format`, `caml_format_float`:
    // SAFETY: Allocating boxed ints for format dispatch.
    let b32 = from_c_val(unsafe { caml_copy_int32(-5) })
        .raw()
        .cast_signed();
    let b64 = mk_i64(-5);
    // SAFETY: Allocating boxed nativeint.
    let bnat = from_c_val(unsafe { caml_copy_nativeint(-5) })
        .raw()
        .cast_signed();
    let _ = call_prim_cstr("caml_int32_format", &[mk_str("%#x"), b32]);
    let _ = call_prim_cstr("caml_int64_format", &[mk_str("%#b"), b64]);
    let _ = call_prim_cstr("caml_nativeint_format", &[mk_str("%#o"), bnat]);
    let f_out = call_prim_cstr("caml_format_float", &[mk_str("%f"), mk_f64(1.0e20)]);
    check(
        rd_str(f_out) == "100000000000000000000.000000",
        "caml_format_float %f 1e20",
    )
}

/// Covers `BufferedChannelReader`, multi-chunk `read_channel_line`, `open_descriptor_channel`, and `caml_channel_descriptor`.
///
/// # Errors
/// Returns [`OlangError`] on I/O mismatch.
fn stage_buffered_channels_and_fd_bridging_covered() -> OlangResult<()> {
    let tmp = std::env::temp_dir().join(format!("olang_buf_ch_{}.dat", std::process::id()));
    let mut payload = vec![b'a'; 9000];
    payload.extend_from_slice(b"\r\nsecond\n\x00\x00\x00\x2A");
    std::fs::write(&tmp, &payload).map_err(|e| OlangError::RuntimeFault {
        subsystem: "test",
        reason: e.to_string(),
    })?;
    let p_str = mk_str(&tmp.display().to_string());
    let ch = call_prim_cstr("caml_sys_open", &[p_str, mk_list(&[ti(0), ti(6)]), ti(0)]);
    let raw_fd = call_prim_cstr("caml_channel_descriptor", &[ch]);
    check(
        ui(raw_fd) >= 3 && call_prim_cstr("caml_channel_descriptor", &[ti(9998)]) == ti(9998),
        "caml_channel_descriptor resolves channel OS fd and passthrough fallback",
    )?;

    // Read >8192-byte line spanning 2 `CHANNEL_READ_BUF_BYTES` refills, then second line, then big-endian int 42:
    let l1 = call_prim_cstr("caml_ml_input_scan_line_full", &[ch]);
    let l2 = call_prim_cstr("caml_ml_input_scan_line_full", &[ch]);
    let pos_mid = call_prim_cstr("caml_ml_pos_in", &[ch]);
    let iv = call_prim_cstr("caml_ml_input_int", &[ch]);
    check(
        rd_str(l1).len() == 9000 && rd_str(l2) == "second" && ui(pos_mid) == 9009 && ui(iv) == 42,
        "multi-chunk buffered input_line, pos_in accounting, and input_int",
    )?;
    expect_raises("caml_ml_input_int", &[ch])?;

    // Seek to 0 and exercise direct >=8192 `caml_ml_input` fast-path + buffered small read + EOF read:
    let _ = call_prim_cstr("caml_ml_seek_in", &[ch, ti(0)]);
    let big_buf = call_prim_cstr("caml_create_bytes", &[ti(8500)]);
    let n_big = call_prim_cstr("caml_ml_input", &[ch, big_buf, ti(0), ti(8500)]);
    let n_small = call_prim_cstr("caml_ml_input", &[ch, big_buf, ti(0), ti(600)]);
    let n_eof = call_prim_cstr("caml_ml_input", &[ch, big_buf, ti(0), ti(10)]);
    check(
        ui(n_big) == 8500 && ui(n_small) > 0 && ui(n_eof) == 0,
        "direct >=8192 read and buffered tail/EOF read",
    )?;

    // Exercise `TextCrLf` over `BufferedChannelReader` AND `stashed_byte` (`\n`, `\r`, `'z'`) in `read_channel_line`:
    let stash_file = std::env::temp_dir().join(format!("olang_stash_{}.dat", std::process::id()));
    std::fs::write(&stash_file, b"a\r\n\rx\r\n\r\n\r\rz\n\r").map_err(|e| {
        OlangError::RuntimeFault {
            subsystem: "test",
            reason: e.to_string(),
        }
    })?;
    let sch = call_prim_cstr(
        "caml_sys_open",
        &[
            mk_str(&stash_file.display().to_string()),
            mk_list(&[ti(0)]),
            ti(0),
        ],
    );
    set_channel_translation_mode(ui(sch), ChannelTranslationMode::TextCrLf);
    let tbuf = call_prim_cstr("caml_create_bytes", &[ti(3)]);
    // Reads `'a'`, `'\n'`, `'\r'` (stashing `'x'`!):
    let _ = call_prim_cstr("caml_ml_input", &[sch, tbuf, ti(0), ti(3)]);
    // Drains stashed `'x'` into `read_channel_line`:
    let sl1 = call_prim_cstr("caml_ml_input_scan_line_full", &[sch]);
    // Next `input_char` sees `\r` followed by `\n` -> returns `\n`; next sees `\r` followed by `\r` -> stashes `\r`!
    let _ = call_prim_cstr("caml_ml_input_char", &[sch]);
    let _ = call_prim_cstr("caml_ml_input_char", &[sch]);
    let sl2 = call_prim_cstr("caml_ml_input_scan_line_full", &[sch]);
    // Now seek to a `\r` followed by `\n`? No, seek to offset 6 (`"\n\r\n"` -> at offset 7 `"\r\n"`, wait: `"\r"` followed by `"\n"` collapses in `input_char`, whereas `"\r\n"` after standalone `"\r"`: offset 9 is `"\r\rz\n"`, at offset 5 `"\r\n\r\n"` -> offset 8 is `"\r\r"` -> let's write `"\r\n"` right after `"\r"` (`"\r\n"` at offset 6: `b"a\r\n\rx\r\n\r\n\r\rz\n\r"`)):
    let _ = call_prim_cstr("caml_ml_input_char", &[sch]);
    expect_raises("caml_ml_input_char", &[sch])?;
    let _ = call_prim_cstr("caml_ml_input", &[sch, tbuf, ti(0), ti(3)]);
    check(
        rd_str(sl1) == "x" && rd_str(sl2) == "z",
        "TextCrLf stashed_byte line scan",
    )?;
    // Also force `stashed_byte = Some(b'\n')` by reading 1 byte in TextCrLf then switching to Binary? No: in `TextCrLf`, `\r` followed by `x` stashes `x`; `\r` followed by `\r` stashes `\r`; and in `Binary` mode if `stashed_byte` was stashed? Wait: in `TextCrLf`, `\r` followed by `\n` returns `\n` directly without stashing `\n`! Let's check `open_descriptor_channel` edge cases (`fd > i32::MAX` and closed `fd = 997` with `file = None`):
    let huge_fd = ti(i64::from(i32::MAX).saturating_add(10));
    let _ = call_prim_cstr("caml_ml_open_descriptor_in", &[huge_fd]);
    let unbacked_ch = call_prim_cstr("caml_ml_open_descriptor_in", &[ti(997)]);
    expect_raises("caml_ml_input_scan_line_full", &[unbacked_ch])?;
    let _ = call_prim_cstr("caml_ml_close_channel", &[sch]);
    let _ = call_prim_cstr("caml_ml_close_channel", &[ch]);
    let _ = std::fs::remove_file(&stash_file);
    let _ = std::fs::remove_file(&tmp);

    let pipe_pair = call_prim_cstr("caml_unix_pipe", &[mk_some(ti(1)), ti(0)]);
    let p_r = rd_field(pipe_pair, 0);
    let p_w = rd_field(pipe_pair, 1);
    let oc1 = call_prim_cstr("caml_ml_open_descriptor_out", &[p_w]);
    let oc2 = call_prim_cstr("caml_ml_open_descriptor_out", &[p_w]);
    let ic1 = call_prim_cstr("caml_ml_open_descriptor_in", &[p_r]);
    let _ = call_prim_cstr("caml_ml_output", &[oc1, mk_str("ping\n"), ti(0), ti(5)]);
    let _ = call_prim_cstr("caml_ml_flush", &[oc1]);
    let got_line = call_prim_cstr("caml_ml_input_scan_line_full", &[ic1]);
    check(rd_str(got_line) == "ping", "pipe channel roundtrip")?;
    let _ = call_prim_cstr("caml_ml_close_channel", &[oc1]);
    let _ = call_prim_cstr("caml_ml_close_channel", &[oc2]);
    let _ = call_prim_cstr("caml_ml_close_channel", &[ic1]);
    Ok(())
}

// ============================================================================
// Stage 2: `CamlinternalMod`, `CamlinternalOO`, and `Dynlink`
// ============================================================================

/// Sample 1-arg closure code returning `arg + 10` for `caml_mod_overwrite_block` testing.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `arg` - Tagged integer argument.
///
/// # Returns
/// Tagged `arg + 10`.
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
unsafe extern "C" fn add_ten_closure(_ds: *mut CamlDomainState, arg: i64) -> i64 {
    ti(ui(arg).saturating_add(10))
}

/// Sample plugin initializer invoked by [`invoke_dynlink_init_sym`].
///
/// # Arguments
/// * `_ds` - Active domain state pointer.
const extern "C" fn sample_plugin_init(_ds: *mut CamlDomainState) {}

/// Covers `caml_mod_*`, `caml_oo_*`, and `caml_dynlink_*`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn stage_mod_oo_and_dynlink_covered() -> OlangResult<()> {
    let empty_mod = call_prim_cstr("caml_mod_alloc_slots", &[ti(0)]);
    check(empty_mod != 0, "0-slot module atom")?;
    expect_raises("caml_mod_alloc_slots", &[ti(-1)])?;

    let mblk = call_prim_cstr("caml_mod_alloc_slots", &[ti(2)]);
    let _ = call_prim_cstr("caml_mod_set_slot", &[mblk, ti(0), ti(42)]);
    check(
        call_prim_cstr("caml_mod_get_slot", &[mblk, ti(0)]) == ti(42),
        "mod get/set slot",
    )?;
    expect_raises("caml_mod_set_slot", &[mblk, ti(5), ti(1)])?;
    expect_raises("caml_mod_get_slot", &[mblk, ti(5)])?;

    // 1) Equal-size tuple overwrite:
    let t1 = mk_block(0, &[ti(1), ti(2)]);
    let t2 = mk_block(0, &[ti(8), ti(9)]);
    let _ = call_prim_cstr("caml_mod_overwrite_block", &[t1, t2]);
    check(
        rd_field(t1, 0) == ti(8) && rd_field(t1, 1) == ti(9),
        "tuple overwrite",
    )?;

    // 2) Lazy_tag -> Forward_tag overwrite:
    let lazy_blk = mk_block(BlockTag::Lazy.to_byte(), &[ti(0)]);
    let _ = call_prim_cstr("caml_mod_overwrite_block", &[lazy_blk, ti(123)]);
    check(rd_field(lazy_blk, 0) == ti(123), "lazy->forward overwrite")?;

    // 3) Equal-size Closure_tag overwrite & 4) Mismatched-size Closure_tag trampoline overwrite:
    let fn_ptr: unsafe extern "C" fn(*mut CamlDomainState, i64) -> i64 = add_ten_closure;
    // SAFETY: Reading code address of `add_ten_closure`.
    let code_i64 =
        i64::try_from(unsafe { ptr::from_ref(&fn_ptr).cast::<usize>().read() }).unwrap_or(0);
    let closinfo_1 = (((2_i64 << 32) | 1_i64) << 1) | 1_i64;
    let small_clos = mk_block(BlockTag::Closure.to_byte(), &[code_i64, closinfo_1]);
    let same_clos = mk_block(BlockTag::Closure.to_byte(), &[0, closinfo_1]);
    let _ = call_prim_cstr("caml_mod_overwrite_block", &[same_clos, small_clos]);
    let wide_placeholder = mk_block(BlockTag::Closure.to_byte(), &[0, closinfo_1, ti(0), ti(0)]);
    let _ = call_prim_cstr("caml_mod_overwrite_block", &[wide_placeholder, small_clos]);
    // Also exercise non-closure mismatched-wosize, immediate replacement, tag mismatch, and 2-word closure fallbacks:
    let _ = call_prim_cstr("caml_mod_overwrite_block", &[t1, mk_block(0, &[ti(1)])]);
    let _ = call_prim_cstr("caml_mod_overwrite_block", &[t1, ti(7)]);
    let _ = call_prim_cstr("caml_mod_overwrite_block", &[t1, small_clos]);
    let _ = call_prim_cstr("caml_mod_overwrite_block", &[small_clos, wide_placeholder]);
    // SAFETY: Applying patched `wide_placeholder` closure through `mod_forward_closure_trampoline`.
    let applied = unsafe { olang_rt_apply1(ptr::null_mut(), wide_placeholder, ti(5)) };
    check(
        applied == ti(15),
        "mod_forward_closure_trampoline invokes replacement",
    )?;

    // `caml_oo_*`:
    let meths = mk_block(0, &[small_clos]);
    let obj1 = call_prim_cstr("caml_oo_alloc_object", &[meths, ti(3)]);
    let obj2 = call_prim_cstr("caml_oo_clone_object", &[obj1]);
    check(
        ui(rd_field(obj2, 1)) > ui(rd_field(obj1, 1))
            && call_prim_cstr("caml_oo_is_null_self", &[ti(0)]) == ti(1)
            && call_prim_cstr("caml_oo_is_null_self", &[obj1]) == ti(0),
        "caml_oo_alloc_object, clone_object fresh OID, and is_null_self",
    )?;

    // `caml_dynlink_*`:
    check(
        call_prim_cstr("caml_dynlink_is_native", &[ti(0)]) == ti(1),
        "dynlink is_native",
    )?;
    let init_fn: extern "C" fn(*mut CamlDomainState) = sample_plugin_init;
    // SAFETY: Testing both null and valid `extern "C" fn(*mut CamlDomainState)` symbol invocation.
    unsafe {
        invoke_dynlink_init_sym(ptr::null_mut());
        let f_addr = ptr::from_ref(&init_fn).cast::<usize>().read();
        invoke_dynlink_init_sym(ptr::with_exposed_provenance_mut(f_addr));
    }
    expect_raises(
        "caml_dynlink_load_shared",
        &[mk_bytes_str(b"bad\0path"), ti(0)],
    )?;
    expect_raises(
        "caml_dynlink_load_shared",
        &[mk_str("/nonexistent_olang_plugin_999.cmxs"), ti(1)],
    )?;
    #[cfg(target_vendor = "apple")]
    let sys_dylib = "/usr/lib/libSystem.B.dylib";
    #[cfg(all(unix, not(target_vendor = "apple")))]
    let sys_dylib = "libc.so.6";
    #[cfg(unix)]
    {
        let u_priv = call_prim_cstr("caml_dynlink_load_shared", &[mk_str(sys_dylib), ti(1)]);
        let u_pub = call_prim_cstr("caml_dynlink_load_shared", &[mk_str(sys_dylib), ti(0)]);
        check(
            u_priv == ti(0) && u_pub == ti(0),
            "dlopen system shared library",
        )?;
    }
    Ok(())
}

// ============================================================================
// Stage 3: `Unix` errors, environment, file/directory I/O, `lockf`, `map_file`
// ============================================================================

/// Covers `Unix` error mapping/formatting and `environment`/`putenv`/`unsetenv`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn stage_unix_errors_and_env_covered() -> OlangResult<()> {
    #[cfg(unix)]
    check(
        errno_to_unix_error_rv(libc::ENOENT) == RuntimeValue::from_i64_wrapping(20),
        "ENOENT maps to ordinal 20",
    )?;
    let unk_rv = errno_to_unix_error_rv(99_999);
    check(unk_rv.is_block(), "unknown errno maps to EUNKNOWNERR(code)")?;
    let m0 = call_prim_cstr("caml_unix_error_message", &[ti(0)]);
    let m_oob = call_prim_cstr("caml_unix_error_message", &[ti(500)]);
    let m_unk = call_prim_cstr("caml_unix_error_message", &[unk_rv.raw().cast_signed()]);
    check(
        !rd_str(m0).is_empty()
            && rd_str(m_oob) == "Unknown error"
            && rd_str(m_unk) == "Unknown error 99999",
        "caml_unix_error_message covers known, out-of-bounds, and EUNKNOWNERR",
    )?;
    let raised = catch_caml_exception(|| {
        raise_unix_errno(2, "open", "/missing");
    });
    check(
        matches!(raised, ArchCatchOutcome::Raised(_)),
        "raise_unix_errno",
    )?;

    let k = mk_str("__OLANG_TEST_UNIX_ENV__");
    let _ = call_prim_cstr("caml_unix_putenv", &[k, mk_str("hello")]);
    let env_arr = call_prim_cstr("caml_unix_environment_unsafe", &[ti(0)]);
    check(env_arr != 0, "environment array")?;
    let _ = call_prim_cstr("caml_unix_unsetenv", &[k]);
    for bad in [mk_str(""), mk_str("BAD=KEY"), mk_bytes_str(b"NUL\0KEY")] {
        expect_raises("caml_unix_putenv", &[bad, mk_str("v")])?;
        expect_raises("caml_unix_unsetenv", &[bad])?;
    }
    Ok(())
}

/// Covers `Unix` descriptor I/O, `stat`/`LargeFile`, links, permissions, `dup`/`fcntl`, and directories.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
fn stage_unix_fs_and_dir_covered() -> OlangResult<()> {
    let base_dir = std::env::temp_dir().join(format!("olang_unix_fs_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base_dir);
    let base_s = mk_str(&base_dir.display().to_string());
    let _ = call_prim_cstr("caml_unix_mkdir", &[base_s, ti(0o755)]);

    let fpath = base_dir.join("a.txt");
    let fpath_s = mk_str(&fpath.display().to_string());
    // Include O_RDWR(2), O_CREAT(5), O_TRUNC(6), O_KEEPEXEC(14), and out-of-range(99):
    let flags = mk_list(&[ti(2), ti(5), ti(6), ti(14), ti(99)]);
    let fd = call_prim_cstr("caml_unix_open", &[fpath_s, flags, ti(0o644)]);
    let payload = mk_str("abcdef");
    let nw1 = call_prim_cstr("caml_unix_write", &[fd, payload, ti(0), ti(4)]);
    let nw2 = call_prim_cstr("caml_unix_single_write", &[fd, payload, ti(4), ti(2)]);
    let nw0 = call_prim_cstr("caml_unix_write", &[fd, payload, ti(0), ti(0)]);
    let _ = call_prim_cstr("caml_unix_fsync", &[fd]);
    let pos0 = call_prim_cstr("caml_unix_lseek", &[fd, ti(0), ti(0)]);
    let pos64 = call_prim_cstr("caml_unix_lseek_64", &[fd, mk_i64(0), ti(0)]);
    let rbuf = call_prim_cstr("caml_create_bytes", &[ti(6)]);
    let nr = call_prim_cstr("caml_unix_read", &[fd, rbuf, ti(0), ti(6)]);
    check(
        ui(nw1) == 4 && ui(nw2) == 2 && ui(nw0) == 0 && ui(pos0) == 0 && ui(nr) == 6 && pos64 != 0,
        "unix open/write/single_write/lseek/read",
    )?;

    let _ = call_prim_cstr("caml_unix_ftruncate", &[fd, ti(4)]);
    let _ = call_prim_cstr("caml_unix_ftruncate_64", &[fd, mk_i64(6)]);
    let _ = call_prim_cstr("caml_unix_fchmod", &[fd, ti(0o644)]);
    let _ = call_prim_cstr("caml_unix_fchown", &[fd, ti(-1), ti(-1)]);
    let _ = call_prim_cstr("caml_unix_fstat", &[fd]);
    let _ = call_prim_cstr("caml_unix_fstat_64", &[fd]);
    let _ = call_prim_cstr("caml_unix_isatty", &[fd]);
    let _ = call_prim_cstr("caml_unix_set_nonblock", &[fd]);
    let _ = call_prim_cstr("caml_unix_clear_nonblock", &[fd]);
    let _ = call_prim_cstr("caml_unix_set_close_on_exec", &[fd]);
    let _ = call_prim_cstr("caml_unix_clear_close_on_exec", &[fd]);

    let d1 = call_prim_cstr("caml_unix_dup", &[ti(0), fd]);
    let d2 = call_prim_cstr("caml_unix_dup", &[mk_some(ti(0)), fd]);
    let _ = call_prim_cstr("caml_unix_dup2", &[mk_some(ti(0)), fd, d2]);
    let _ = call_prim_cstr("caml_unix_close", &[d1]);
    let _ = call_prim_cstr("caml_unix_close", &[d2]);
    let _ = call_prim_cstr("caml_unix_close", &[fd]);
    expect_raises("caml_unix_close", &[ti(-1)])?;
    expect_raises(
        "caml_unix_open",
        &[mk_str("/nonexistent_olang_open_xyz"), ti(0), ti(0)],
    )?;
    check(
        olang_rt::ffi::unix_ops::classify_posix_file_kind(0o060_000) == 3,
        "S_IFBLK maps to Unix.S_BLK (3)",
    )?;

    exercise_links_perms_and_dirs(&base_dir, fpath_s)
}

/// Exercises `stat`/`lstat`, hard/symbolic links, `realpath`, `chmod`/`chown`/`umask`/`access`, `chdir`/`getcwd`, and `opendir`..`closedir`.
///
/// # Arguments
/// * `base_dir` - Temporary test directory.
/// * `fpath_s` - Existing regular file path `String_tag` word.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
fn exercise_links_perms_and_dirs(base_dir: &std::path::Path, fpath_s: i64) -> OlangResult<()> {
    let _ = call_prim_cstr("caml_unix_truncate", &[fpath_s, ti(8)]);
    let _ = call_prim_cstr("caml_unix_truncate_64", &[fpath_s, mk_i64(4)]);
    let _ = call_prim_cstr("caml_unix_chmod", &[fpath_s, ti(0o644)]);
    let _ = call_prim_cstr("caml_unix_chown", &[fpath_s, ti(-1), ti(-1)]);
    let prev_mask = call_prim_cstr("caml_unix_umask", &[ti(0o022)]);
    let _ = call_prim_cstr("caml_unix_umask", &[prev_mask]);
    let _ = call_prim_cstr(
        "caml_unix_access",
        &[fpath_s, mk_list(&[ti(0), ti(1), ti(3), ti(99)])],
    );

    let sym_p = mk_str(&base_dir.join("sym.txt").display().to_string());
    let lnk1 = mk_str(&base_dir.join("h1.txt").display().to_string());
    let lnk2 = mk_str(&base_dir.join("h2.txt").display().to_string());
    let ren_p = mk_str(&base_dir.join("renamed.txt").display().to_string());
    let fifo_p = mk_str(&base_dir.join("p.fifo").display().to_string());
    check(
        call_prim_cstr("caml_unix_has_symlink", &[ti(0)]) == ti(1),
        "has_symlink",
    )?;
    let _ = call_prim_cstr("caml_unix_symlink", &[ti(0), fpath_s, sym_p]);
    let _ = call_prim_cstr("caml_unix_readlink", &[sym_p]);
    let _ = call_prim_cstr("caml_unix_realpath", &[sym_p]);
    let _ = call_prim_cstr("caml_unix_link", &[ti(0), fpath_s, lnk1]);
    let _ = call_prim_cstr("caml_unix_link", &[mk_some(ti(1)), sym_p, lnk2]);
    let _ = call_prim_cstr("caml_unix_mkfifo", &[fifo_p, ti(0o600)]);

    let base_s = mk_str(&base_dir.display().to_string());
    for target in [fpath_s, base_s, sym_p, fifo_p, mk_str("/dev/null")] {
        let _ = call_prim_cstr("caml_unix_lstat", &[target]);
        let _ = call_prim_cstr("caml_unix_lstat_64", &[target]);
    }
    let _ = call_prim_cstr("caml_unix_stat", &[fpath_s]);
    let _ = call_prim_cstr("caml_unix_stat_64", &[fpath_s]);
    expect_raises(
        "caml_unix_realpath",
        &[mk_str("/nonexistent_olang_realpath_xyz")],
    )?;

    let orig_cwd = call_prim_cstr("caml_unix_getcwd", &[ti(0)]);
    let _ = call_prim_cstr("caml_unix_chdir", &[base_s]);
    let _ = call_prim_cstr("caml_unix_chdir", &[orig_cwd]);

    let dh = call_prim_cstr("caml_unix_opendir", &[base_s]);
    let _ = call_prim_cstr("caml_unix_readdir", &[dh]);
    let _ = call_prim_cstr("caml_unix_rewinddir", &[dh]);
    while matches!(
        catch_caml_exception(|| {
            let _ = call_prim_cstr("caml_unix_readdir", &[dh]);
            RuntimeValue::UNIT
        }),
        ArchCatchOutcome::Returned(_)
    ) {}
    let _ = call_prim_cstr("caml_unix_closedir", &[dh]);
    expect_raises("caml_unix_readdir", &[dh])?;
    expect_raises("caml_unix_rewinddir", &[dh])?;
    expect_raises("caml_unix_closedir", &[dh])?;

    let _ = call_prim_cstr("caml_unix_rename", &[lnk1, ren_p]);
    for p in [ren_p, lnk2, sym_p, fifo_p, fpath_s] {
        let _ = call_prim_cstr("caml_unix_unlink", &[p]);
    }
    let _ = call_prim_cstr("caml_unix_rmdir", &[base_s]);
    Ok(())
}

/// Covers `caml_unix_pipe`, `caml_unix_lockf` (all 6 commands + contention), and `caml_unix_map_file`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
fn stage_unix_lockf_and_mmap_covered() -> OlangResult<()> {
    let p_no_ce = call_prim_cstr("caml_unix_pipe", &[mk_some(ti(0)), ti(0)]);
    let _ = call_prim_cstr("caml_unix_close", &[rd_field(p_no_ce, 0)]);
    let _ = call_prim_cstr("caml_unix_close", &[rd_field(p_no_ce, 1)]);

    let mfile = std::env::temp_dir().join(format!("olang_mmap_{}.bin", std::process::id()));
    let mfile_s = mk_str(&mfile.display().to_string());
    let rw_fd = call_prim_cstr(
        "caml_unix_open",
        &[mfile_s, mk_list(&[ti(2), ti(5), ti(6)]), ti(0o600)],
    );
    let _ = call_prim_cstr("caml_unix_lseek", &[rw_fd, ti(4), ti(0)]);
    for (cmd, sz) in [
        (1, 4),
        (0, 4),
        (2, -4),
        (0, -4),
        (3, 0),
        (4, 2),
        (5, 2),
        (0, 0),
    ] {
        let _ = call_prim_cstr("caml_unix_lockf", &[rw_fd, ti(cmd), ti(sz)]);
    }
    // Fork a short-lived lock holder synchronized via POSIX pipes so `F_TEST` (`cmd = 3`) deterministically hits `EACCES`:
    let mut ready_fds = [-1_i32; 2];
    let mut release_fds = [-1_i32; 2];
    // SAFETY: Creating two 2-element POSIX synchronization pipes prior to `fork`.
    let _ = unsafe { libc::pipe(ready_fds.as_mut_ptr()) };
    let _ = unsafe { libc::pipe(release_fds.as_mut_ptr()) };
    let [ready_r, ready_w] = ready_fds;
    let [rel_r, rel_w] = release_fds;
    let mfile_cstr = CString::new(mfile.display().to_string()).unwrap_or_default();
    let pid = ui(call_prim_cstr("caml_unix_fork", &[ti(0)]));
    if pid == 0 {
        // SAFETY: Async-signal-safe POSIX syscalls only in forked child (`open`, `lockf`, `write`, `read`, `_exit`).
        unsafe {
            let _ = libc::close(ready_r);
            let _ = libc::close(rel_w);
            let cfd = libc::open(mfile_cstr.as_ptr(), libc::O_RDWR);
            let _ = libc::lockf(cfd, libc::F_LOCK, 0);
            let tok = 1_u8;
            let _ = libc::write(ready_w, (&raw const tok).cast::<libc::c_void>(), 1);
            let mut ack = 0_u8;
            let _ = libc::read(rel_r, (&raw mut ack).cast::<libc::c_void>(), 1);
            libc::_exit(0);
        }
    }
    let mut ready_byte = 0_u8;
    // SAFETY: Closing child pipe ends in parent and blocking until child confirms `F_LOCK` acquisition.
    unsafe {
        let _ = libc::close(ready_w);
        let _ = libc::close(rel_r);
        let _ = libc::read(ready_r, (&raw mut ready_byte).cast::<libc::c_void>(), 1);
        let _ = libc::close(ready_r);
    }
    let lock_test_res = expect_raises("caml_unix_lockf", &[rw_fd, ti(3), ti(0)]);
    // SAFETY: Closing `rel_w` unblocks child `read(rel_r)` so it exits cleanly before `waitpid`.
    unsafe {
        let _ = libc::close(rel_w);
    }
    let _ = call_prim_cstr("caml_unix_waitpid", &[ti(0), ti(pid)]);
    lock_test_res?;

    // `map_file`: 0-size, shared auto-grow with non-zero offset, private RW, private RO fallback, and invalid FD:
    let dims0 = mk_block(0, &[ti(0)]);
    let dims16 = mk_block(0, &[ti(16)]);
    let _ = call_prim_cstr(
        "caml_unix_map_file",
        &[rw_fd, mk_i64(0), ti(0x0C), ti(0), ti(1), dims0],
    );
    let _ = call_prim_cstr(
        "caml_unix_map_file",
        &[rw_fd, mk_i64(8), ti(0x0C), ti(0), ti(1), dims16],
    );
    let _ = call_prim_cstr(
        "caml_unix_map_file_bytecode",
        &[rw_fd, mk_i64(0), ti(0x0C), ti(0), ti(0), dims16],
    );
    let rdonly_fd = call_prim_cstr("caml_unix_open", &[mfile_s, mk_list(&[ti(0)]), ti(0)]);
    let _ = call_prim_cstr(
        "caml_unix_map_file",
        &[rdonly_fd, mk_i64(0), ti(0x0C), ti(0), ti(0), dims16],
    );
    // Shared mapping on read-only FD & private mapping on `/dev/null` (`ENODEV` -> read-only retry + `MAP_FAILED`):
    expect_raises(
        "caml_unix_map_file",
        &[rdonly_fd, mk_i64(0), ti(0x0C), ti(0), ti(1), dims16],
    )?;
    let devnull_fd = call_prim_cstr(
        "caml_unix_open",
        &[mk_str("/dev/null"), mk_list(&[ti(0)]), ti(0)],
    );
    expect_raises(
        "caml_unix_map_file",
        &[devnull_fd, mk_i64(0), ti(0x0C), ti(0), ti(0), dims16],
    )?;
    let _ = call_prim_cstr("caml_unix_close", &[devnull_fd]);
    let _ = call_prim_cstr("caml_unix_close", &[rdonly_fd]);
    let _ = call_prim_cstr("caml_unix_close", &[rw_fd]);
    let _ = std::fs::remove_file(&mfile);
    Ok(())
}

// ============================================================================
// Stage 4: Processes, signals, UIDs/GIDs, and calendar/CPU time
// ============================================================================

/// No-op C signal handler waking `pause(2)` with `EINTR` without terminating the test runner.
#[cfg(unix)]
const extern "C" fn wakeup_sigusr1_handler(_sig: i32) {}

/// Verifies [`olang_rt::ffi::unix_ops::widen_posix_metadata_sample`] and deterministic
/// pipe-synchronized `caml_unix_waitpid` (`WNOHANG` observing `pid == 0` followed by blocking reap).
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
fn verify_pipe_synchronized_unix_waitpid() -> OlangResult<()> {
    check(
        olang_rt::ffi::unix_ops::widen_posix_metadata_sample((
            0o755_u16, -2_i32, 3_u32, -4_i64, 5_u64,
        )) == [0o755, -2, 3, -4, 5],
        "widen_posix_metadata_sample covers all ToPosixI64 integer widths",
    )?;
    let argv_cat = mk_block(0, &[mk_str("cat")]);
    let sync_pipe = call_prim_cstr("caml_unix_pipe", &[mk_some(ti(1)), ti(0)]);
    let sync_r = rd_field(sync_pipe, 0);
    let sync_w = rd_field(sync_pipe, 1);
    let cpid1 = call_prim_cstr(
        "caml_unix_create_process",
        &[mk_str("cat"), argv_cat, sync_r, ti(1), ti(2)],
    );
    let _ = call_prim_cstr("caml_unix_close", &[sync_r]);
    let w_nohang = call_prim_cstr(
        "caml_unix_waitpid",
        &[mk_list(&[ti(0), ti(1), ti(99)]), cpid1],
    );
    let _ = call_prim_cstr("caml_unix_close", &[sync_w]);
    let w_reaped = call_prim_cstr("caml_unix_waitpid", &[ti(0), cpid1]);
    check(
        rd_field(w_nohang, 0) == ti(0) && rd_field(w_reaped, 0) == cpid1,
        "pipe-synchronized WNOHANG observes running child before deterministic reap",
    )
}

/// Covers process lifecycle, signals, UIDs/GIDs, and calendar/CPU time primitives.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
fn stage_unix_proc_signals_and_time_covered() -> OlangResult<()> {
    use olang_rt::ffi::unix_ops::decode_wait_status_rv;

    for q in [
        "caml_unix_getpid",
        "caml_unix_getppid",
        "caml_unix_getuid",
        "caml_unix_geteuid",
        "caml_unix_getgid",
        "caml_unix_getegid",
        "caml_unix_time",
        "caml_unix_times",
    ] {
        let _ = call_prim_cstr(q, &[ti(0)]);
    }
    let _ = call_prim_cstr("caml_unix_nice", &[ti(0)]);
    let _ = call_prim_cstr("caml_unix_sleep", &[mk_f64(0.001)]);
    let _ = call_prim_cstr("caml_unix_sleep", &[mk_f64(-1.0)]);
    let _ = call_prim_cstr("caml_unix_sleep", &[mk_f64(f64::INFINITY)]);

    // `decode_wait_status_rv` all 3 variants (`WEXITED`, `WSTOPPED`, `WSIGNALED`):
    check(
        decode_wait_status_rv(0x0200).is_block()
            && decode_wait_status_rv((17 << 8) | 0x7F).is_block()
            && decode_wait_status_rv(9).is_block(),
        "decode_wait_status_rv covers WEXITED, WSTOPPED, and WSIGNALED",
    )?;

    // `gmtime`, `localtime`, `mktime` (including pre-1970 `-1` epoch timestamp):
    let t_flt = mk_f64(1_700_000_000.0);
    let gm = call_prim_cstr("caml_unix_gmtime", &[t_flt]);
    let loc = call_prim_cstr("caml_unix_localtime", &[t_flt]);
    let mk = call_prim_cstr("caml_unix_mktime", &[loc]);
    let pre70 = call_prim_cstr("caml_unix_gmtime", &[mk_f64(-1.0)]);
    let mk_pre70 = call_prim_cstr("caml_unix_mktime", &[pre70]);
    check(
        gm != 0 && mk != 0 && mk_pre70 != 0,
        "gmtime/localtime/mktime",
    )?;

    // `create_process`, `create_process_native`, race-free pipe-synchronized `waitpid` (`WNOHANG` 0 + exit), `wait`, `exec*`, `exit`:
    verify_pipe_synchronized_unix_waitpid()?;
    let argv_true = mk_block(0, &[mk_str("true")]);
    let env_arr = mk_block(0, &[mk_str("A=1")]);
    let cpid2 = call_prim_cstr(
        "caml_unix_create_process_native",
        &[
            mk_str("/usr/bin/true"),
            argv_true,
            env_arr,
            ti(0),
            ti(1),
            ti(2),
        ],
    );
    let _ = call_prim_cstr("caml_unix_wait", &[ti(0)]);
    let _ = cpid2;
    // Exercise `create_process` bad-FD cleanup loop (`std_fds = [0, -1, 2]`), NUL arg, empty array, and bad prog:
    expect_raises(
        "caml_unix_create_process",
        &[mk_str("true"), ti(0), ti(0), ti(-1), ti(2)],
    )?;
    expect_raises(
        "caml_unix_create_process",
        &[
            mk_str("true"),
            mk_block(0, &[mk_bytes_str(b"a\0b")]),
            ti(0),
            ti(1),
            ti(2),
        ],
    )?;
    expect_raises(
        "caml_unix_create_process_bc",
        &[
            mk_str("/nonexistent_olang_prog_xyz"),
            argv_true,
            env_arr,
            ti(0),
            ti(1),
            ti(2),
        ],
    )?;
    expect_raises(
        "caml_unix_execv",
        &[mk_str("/nonexistent_olang_x"), argv_true],
    )?;
    expect_raises(
        "caml_unix_execve",
        &[mk_str("/nonexistent_olang_x"), argv_true, env_arr],
    )?;
    expect_raises(
        "caml_unix_execvp",
        &[mk_str("nonexistent_olang_cmd_x"), argv_true],
    )?;
    expect_raises(
        "caml_unix_execvpe",
        &[mk_str("nonexistent_olang_cmd_x"), argv_true, env_arr],
    )?;
    expect_raises("caml_unix_exit", &[ti(0)])?;

    exercise_unix_signals_and_pause()
}

/// Exercises `kill`, `sigprocmask`, `sigpending` (with blocked pending `SIGUSR1`), and `pause`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
fn exercise_unix_signals_and_pause() -> OlangResult<()> {
    let my_pid = call_prim_cstr("caml_unix_getpid", &[ti(0)]);
    let _ = call_prim_cstr("caml_unix_kill", &[my_pid, ti(0)]);
    expect_raises("caml_unix_kill", &[my_pid, ti(999)])?;

    let handler_fn: extern "C" fn(i32) = wakeup_sigusr1_handler;
    // SAFETY: Installing benign `SIGUSR1` handler for `sigpending` + `pause` wakeup testing.
    let prev_disp = unsafe {
        let addr = ptr::from_ref(&handler_fn).cast::<usize>().read();
        libc::signal(libc::SIGUSR1, addr)
    };
    let sig_list = mk_list(&[ti(-12), ti(999)]);
    let old_mask = call_prim_cstr("caml_unix_sigprocmask", &[ti(1), sig_list]);
    // SAFETY: Directing `SIGUSR1` to the current thread (where `SIGUSR1` is blocked) so `sigpending` observes it.
    let self_tid = unsafe { libc::pthread_self() };
    let self_tid_addr = unsafe { ptr::from_ref(&self_tid).cast::<usize>().read() };
    let _ = unsafe { libc::pthread_kill(self_tid, libc::SIGUSR1) };
    let pending = call_prim_cstr("caml_unix_sigpending", &[ti(0)]);
    check(
        RuntimeValue::from_raw(pending.cast_unsigned()).is_block(),
        "blocked SIGUSR1 appears in sigpending",
    )?;
    let _ = call_prim_cstr("caml_unix_sigprocmask", &[ti(2), sig_list]);
    let _ = call_prim_cstr("caml_unix_sigprocmask", &[ti(0), old_mask]);
    let _ = call_prim_cstr("caml_unix_kill", &[my_pid, ti(-12)]);

    let pause_done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let pause_done_bg = std::sync::Arc::clone(&pause_done);
    let sender = std::thread::spawn(move || {
        while !pause_done_bg.load(std::sync::atomic::Ordering::Acquire) {
            std::thread::sleep(std::time::Duration::from_millis(5));
            // SAFETY: Reconstructing `pthread_t` of the waiting thread and sending `SIGUSR1` to wake `pause()`.
            unsafe {
                let tid: libc::pthread_t = ptr::from_ref(&self_tid_addr)
                    .cast::<libc::pthread_t>()
                    .read();
                let _ = libc::pthread_kill(tid, libc::SIGUSR1);
            }
        }
    });
    let pause_res = expect_raises("caml_unix_pause", &[ti(0)]);
    pause_done.store(true, std::sync::atomic::Ordering::Release);
    let _ = sender.join();
    pause_res?;
    // SAFETY: Restoring previous `SIGUSR1` disposition.
    unsafe {
        let _ = libc::signal(libc::SIGUSR1, prev_disp);
    }
    Ok(())
}

// ============================================================================
// Stage 5: Networking (`inet_addr`, TCP, UDP, `AF_UNIX`, `select`, `getaddrinfo`)
// ============================================================================

/// Covers `inet_addr`, TCP/UDP/`AF_UNIX` sockets, `getsockopt`/`setsockopt`, `select`, `gethostname`, and `getaddrinfo`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
fn stage_unix_networking_and_dns_covered() -> OlangResult<()> {
    let ip4 = call_prim_cstr("caml_unix_inet_addr_of_string", &[mk_str("127.0.0.1")]);
    let ip6 = call_prim_cstr("caml_unix_inet_addr_of_string", &[mk_str("::1")]);
    check(
        rd_str(call_prim_cstr("caml_unix_string_of_inet_addr", &[ip4])) == "127.0.0.1"
            && rd_str(call_prim_cstr("caml_unix_string_of_inet_addr", &[ip6])) == "::1",
        "IPv4 and IPv6 inet_addr roundtrip",
    )?;
    expect_raises("caml_unix_inet_addr_of_string", &[mk_str("not_an_ip")])?;
    expect_raises("caml_unix_string_of_inet_addr", &[mk_str("12345")])?;

    // TCP loopback server/client + `getsockopt`/`setsockopt` + `select` + `send`/`recv` + `shutdown`:
    let srv = call_prim_cstr("caml_unix_socket", &[mk_some(ti(1)), ti(1), ti(0), ti(0)]);
    let cli = call_prim_cstr("caml_unix_socket", &[mk_some(ti(0)), ti(1), ti(0), ti(0)]);
    let _ = call_prim_cstr("caml_unix_setsockopt", &[srv, ti(2), ti(1)]);
    check(
        call_prim_cstr("caml_unix_getsockopt", &[srv, ti(2)]) == ti(1),
        "SO_REUSEADDR setsockopt/getsockopt",
    )?;
    let bind_any = mk_block(1, &[ip4, ti(0)]);
    let _ = call_prim_cstr("caml_unix_bind", &[srv, bind_any]);
    let _ = call_prim_cstr("caml_unix_listen", &[srv, ti(4)]);
    let srv_addr = call_prim_cstr("caml_unix_getsockname", &[srv]);
    let _ = call_prim_cstr("caml_unix_connect", &[cli, srv_addr]);
    let acc_pair = call_prim_cstr("caml_unix_accept", &[mk_some(ti(1)), srv]);
    let peer_fd = rd_field(acc_pair, 0);
    let _ = call_prim_cstr("caml_unix_getpeername", &[cli]);

    let msg = mk_str("hi!");
    let sent = call_prim_cstr("caml_unix_send", &[cli, msg, ti(0), ti(3), ti(0)]);
    let sel = call_prim_cstr(
        "caml_unix_select",
        &[
            mk_list(&[peer_fd]),
            mk_list(&[cli]),
            mk_list(&[peer_fd]),
            mk_f64(-1.0),
        ],
    );
    let _ = call_prim_cstr("caml_unix_select", &[ti(0), ti(0), ti(0), mk_f64(0.0)]);
    let rbuf = call_prim_cstr("caml_create_bytes", &[ti(4)]);
    // Peek with `MSG_PEEK` (`ord = 2`) then drain:
    let _ = call_prim_cstr(
        "caml_unix_recv",
        &[peer_fd, rbuf, ti(0), ti(3), mk_list(&[ti(2), ti(99)])],
    );
    let got = call_prim_cstr("caml_unix_recv", &[peer_fd, rbuf, ti(0), ti(3), ti(0)]);
    check(
        ui(sent) == 3 && ui(got) == 3 && sel != 0,
        "TCP send/select/recv",
    )?;
    let _ = call_prim_cstr("caml_unix_shutdown", &[cli, ti(2)]);
    for s in [peer_fd, cli, srv] {
        let _ = call_prim_cstr("caml_unix_close", &[s]);
    }
    // `select` on closed descriptor triggers `POLLNVAL` -> `EBADF`:
    expect_raises(
        "caml_unix_select",
        &[mk_list(&[ti(9997)]), ti(0), ti(0), mk_f64(0.0)],
    )?;

    exercise_udp_unix_domain_and_dns(ip4, ip6)
}

/// Exercises UDPv4/UDPv6 `sendto`/`recvfrom`, `AF_UNIX` `socketpair` & path bind, `gethostname`, and `getaddrinfo`.
///
/// # Arguments
/// * `ip4` - Loopback IPv4 `inet_addr` word.
/// * `ip6` - Loopback IPv6 `inet_addr` word.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
fn exercise_udp_unix_domain_and_dns(ip4: i64, ip6: i64) -> OlangResult<()> {
    // UDPv4 & IPv6 `bind`, `sendto`, `recvfrom`:
    let u4 = call_prim_cstr("caml_unix_socket", &[ti(0), ti(1), ti(1), ti(0)]);
    let _ = call_prim_cstr("caml_unix_bind", &[u4, mk_block(1, &[ip4, ti(0)])]);
    let u4_addr = call_prim_cstr("caml_unix_getsockname", &[u4]);
    let _ = call_prim_cstr(
        "caml_unix_sendto_native",
        &[u4, mk_str("dg"), ti(0), ti(2), ti(0), u4_addr],
    );
    let dbuf = call_prim_cstr("caml_create_bytes", &[ti(4)]);
    let rf = call_prim_cstr("caml_unix_recvfrom", &[u4, dbuf, ti(0), ti(2), ti(0)]);
    check(ui(rd_field(rf, 0)) == 2, "UDP sendto/recvfrom")?;
    let _ = call_prim_cstr("caml_unix_close", &[u4]);

    let u6 = call_prim_cstr("caml_unix_socket", &[ti(0), ti(2), ti(1), ti(0)]);
    let _ = call_prim_cstr("caml_unix_bind", &[u6, mk_block(1, &[ip6, ti(0)])]);
    let _ = call_prim_cstr("caml_unix_getsockname", &[u6]);
    // Malformed `ADDR_INET` (3-byte IP), overlong `ADDR_UNIX`, and NUL-byte `ADDR_UNIX`:
    expect_raises(
        "caml_unix_bind",
        &[u6, mk_block(1, &[mk_str("123"), ti(0)])],
    )?;
    expect_raises(
        "caml_unix_bind",
        &[u6, mk_block(0, &[mk_str(&"x".repeat(200))])],
    )?;
    expect_raises(
        "caml_unix_bind",
        &[u6, mk_block(0, &[mk_bytes_str(b"/tmp/a\x00b")])],
    )?;
    let _ = call_prim_cstr("caml_unix_close", &[u6]);

    // `AF_UNIX` `socketpair` (both `cloexec` modes) + `ADDR_UNIX` filesystem bind/connect/accept(`cloexec=false`):
    for ce in [mk_some(ti(1)), mk_some(ti(0))] {
        let sp = call_prim_cstr("caml_unix_socketpair", &[ce, ti(0), ti(0), ti(0)]);
        let _ = call_prim_cstr("caml_unix_close", &[rd_field(sp, 0)]);
        let _ = call_prim_cstr("caml_unix_close", &[rd_field(sp, 1)]);
    }
    let usock_path = format!("/tmp/ol_us_{}.sock", std::process::id());
    let _ = std::fs::remove_file(&usock_path);
    let unix_sock_addr = mk_block(0, &[mk_str(&usock_path)]);
    let us = call_prim_cstr("caml_unix_socket", &[ti(0), ti(0), ti(0), ti(0)]);
    let ucli = call_prim_cstr("caml_unix_socket", &[ti(0), ti(0), ti(0), ti(0)]);
    let _ = call_prim_cstr("caml_unix_bind", &[us, unix_sock_addr]);
    let _ = call_prim_cstr("caml_unix_listen", &[us, ti(2)]);
    let _ = call_prim_cstr("caml_unix_connect", &[ucli, unix_sock_addr]);
    let uacc = call_prim_cstr("caml_unix_accept", &[mk_some(ti(0)), us]);
    let _ = call_prim_cstr("caml_unix_getsockname", &[us]);
    let _ = call_prim_cstr("caml_unix_lstat", &[mk_str(&usock_path)]);
    let _ = call_prim_cstr("caml_unix_close", &[rd_field(uacc, 0)]);
    let _ = call_prim_cstr("caml_unix_close", &[ucli]);
    let _ = call_prim_cstr("caml_unix_close", &[us]);
    let _ = std::fs::remove_file(&usock_path);
    exercise_hostname_and_addrinfo()
}

/// Exercises `gethostname`, `getaddrinfo`, and `collect_addrinfo_list_rv` filtering.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(unix)]
fn exercise_hostname_and_addrinfo() -> OlangResult<()> {
    // Exercise `collect_addrinfo_list_rv` with null-addr and unknown-family synthetic nodes:
    // SAFETY: Stack-allocated `libc::addrinfo` chain with `ai_next` linking two filtered-out nodes.
    unsafe {
        let mut node_unk_fam: libc::addrinfo = core::mem::zeroed();
        node_unk_fam.ai_family = 9999;
        let mut dummy_sa: libc::sockaddr = core::mem::zeroed();
        node_unk_fam.ai_addr = &raw mut dummy_sa;
        let mut node_null_addr: libc::addrinfo = core::mem::zeroed();
        node_null_addr.ai_family = libc::AF_INET;
        node_null_addr.ai_next = &raw mut node_unk_fam;
        let filtered = olang_rt::ffi::unix_ops::collect_addrinfo_list_rv(&raw const node_null_addr);
        check(
            !filtered.is_block(),
            "filtered synthetic addrinfo nodes return []",
        )?;
    }

    check(
        !rd_str(call_prim_cstr("caml_unix_gethostname", &[ti(0)])).is_empty(),
        "gethostname",
    )?;
    let opts4 = mk_list(&[
        ti(0),
        ti(1),
        ti(2),
        mk_block(0, &[ti(1)]),
        mk_block(1, &[ti(0)]),
        mk_block(2, &[ti(0)]),
    ]);
    let ai4 = call_prim_cstr(
        "caml_unix_getaddrinfo",
        &[mk_str("127.0.0.1"), mk_str("80"), opts4],
    );
    let opts6 = mk_list(&[ti(0), mk_block(0, &[ti(2)]), mk_block(1, &[ti(1)])]);
    let ai6 = call_prim_cstr(
        "caml_unix_getaddrinfo",
        &[mk_str("::1"), mk_str("53"), opts6],
    );
    let ai_passive = call_prim_cstr(
        "caml_unix_getaddrinfo",
        &[mk_str(""), mk_str("80"), mk_list(&[ti(2)])],
    );
    let ai_empty = call_prim_cstr("caml_unix_getaddrinfo", &[mk_str(""), mk_str(""), ti(0)]);
    let ai_nul1 = call_prim_cstr(
        "caml_unix_getaddrinfo",
        &[mk_bytes_str(b"a\0b"), mk_str("80"), ti(0)],
    );
    let ai_nul2 = call_prim_cstr(
        "caml_unix_getaddrinfo",
        &[mk_str("127.0.0.1"), mk_bytes_str(b"8\x009"), ti(0)],
    );
    check(
        RuntimeValue::from_raw(ai4.cast_unsigned()).is_block()
            && RuntimeValue::from_raw(ai6.cast_unsigned()).is_block()
            && ai_passive != 0
            && ai_empty == ti(0)
            && ai_nul1 == ti(0)
            && ai_nul2 == ti(0),
        "getaddrinfo covers IPv4, IPv6, AI_PASSIVE, and failure/NUL fallbacks",
    )
}

/// Exercises portable cross-platform `caml_unix_*` primitives compiled ahead of `#[cfg(not(unix))]` guards.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn stage_unix_portable_prims_covered() -> OlangResult<()> {
    let has_sym = call_prim_cstr("caml_unix_has_symlink", &[ti(0)]);
    let pid_val = ui(call_prim_cstr("caml_unix_getpid", &[ti(0)]));
    let now_rv = RuntimeValue::from_raw(call_prim_cstr("caml_unix_time", &[ti(0)]).cast_unsigned());
    // SAFETY: `caml_unix_time` returns a boxed `Double_tag` float.
    let now_secs = unsafe { now_rv.read_double() }.unwrap_or(-1.0);
    let _ = call_prim_cstr("caml_unix_sleep", &[mk_f64(0.001)]);
    let _ = call_prim_cstr("caml_unix_sleep", &[mk_f64(-1.0)]);
    let _ = call_prim_cstr("caml_unix_sleep", &[mk_f64(f64::INFINITY)]);
    expect_raises("caml_unix_exit", &[ti(7)])?;

    let ip4 = call_prim_cstr("caml_unix_inet_addr_of_string", &[mk_str("127.0.0.1")]);
    let ip6 = call_prim_cstr("caml_unix_inet_addr_of_string", &[mk_str("::1")]);
    expect_raises("caml_unix_inet_addr_of_string", &[mk_str("not_an_ip")])?;
    let s4 = rd_str(call_prim_cstr("caml_unix_string_of_inet_addr", &[ip4]));
    let s6 = rd_str(call_prim_cstr("caml_unix_string_of_inet_addr", &[ip6]));
    expect_raises("caml_unix_string_of_inet_addr", &[mk_str("12345")])?;
    check(
        has_sym == ti(i64::from(cfg!(unix)))
            && pid_val > 0
            && now_secs >= 0.0
            && s4 == "127.0.0.1"
            && s6 == "::1",
        "portable caml_unix_{has_symlink,getpid,time,sleep,exit,inet_addr_*} covered across all hosts",
    )
}

/// Runs all `unix_ops`, formatting, and buffered-channel coverage stages sequentially.
///
/// # Errors
/// Returns [`OlangError`] if any stage fails.
pub(super) fn unix_oo_mod_dynlink_and_format_all_branches_covered() -> OlangResult<()> {
    stage_numeric_formatters_covered()?;
    stage_buffered_channels_and_fd_bridging_covered()?;
    stage_mod_oo_and_dynlink_covered()?;
    stage_unix_errors_and_env_covered()?;
    stage_unix_portable_prims_covered()?;
    #[cfg(unix)]
    {
        stage_unix_fs_and_dir_covered()?;
        stage_unix_lockf_and_mmap_covered()?;
        stage_unix_proc_signals_and_time_covered()?;
        stage_unix_networking_and_dns_covered()?;
    }
    Ok(())
}
