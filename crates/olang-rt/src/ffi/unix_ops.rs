// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! POSIX `Unix`, `CamlinternalMod`, `CamlinternalOO`, and `Dynlink` runtime primitives.

#[cfg(unix)]
use std::collections::BTreeMap;
#[cfg(unix)]
use std::ffi::{CStr, c_char};
use std::ffi::{CString, c_void};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::ptr;
#[cfg(unix)]
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use olang_types::ocaml_abi::{BlockTag, GcHeaderWord, OcamlInt63, Wosize};

use crate::domain::CamlDomainState;
use crate::marshal::{alloc_boxed_int64, fresh_oo_id};
use crate::value::RuntimeValue;

#[cfg(unix)]
use super::c_str_bytes;
use super::{
    AllocTarget, CamlValue, alloc_block_internal, alloc_exn_packet_named, ensure_thread_domain_ptr,
    from_c_val, or_raise_invalid_arg, raise_named_with_rust_str, raise_raw_bucket_noreturn,
    runtime_ops::olang_rt_apply1, to_c_val, with_global_inner, write_block_words_unchecked,
};

/// Typestate-verified `OLANGDYN\x02` `Dynlink` plugin loader and FFI dispatch.
///
#[path = "dynlink.rs"]
pub mod dynlink;

/// Extended POSIX `Unix` subsystems and portable Win32 `Unix` bridge.
///
#[path = "unix_ext.rs"]
pub mod unix_ext;

/// Flag bit for left justification (`'-'`).
const SPEC_FLAG_LEFT: u8 = 1 << 0;
/// Flag bit for explicit `'+'` sign on non-negative numbers (`'+'`).
const SPEC_FLAG_PLUS: u8 = 1 << 1;
/// Flag bit for `' '` sign padding on non-negative numbers (`' '`).
const SPEC_FLAG_SPACE: u8 = 1 << 2;
/// Flag bit for alternate radix/decimal point formatting (`'#'`).
const SPEC_FLAG_ALT: u8 = 1 << 3;
/// Flag bit for leading `'0'` padding (`'0'`).
const SPEC_FLAG_ZERO: u8 = 1 << 4;

/// Parsed C/OCaml numeric format specification (`%[flags][width][.prec][mod]<conv>`).
#[derive(Clone, Copy, Debug)]
struct ParsedNumericSpec {
    /// Bitmask of `SPEC_FLAG_*` formatting flags.
    flags: u8,
    /// Minimum output field width (`0` when unspecified).
    width: usize,
    /// Optional `.precision` digit count.
    precision: Option<usize>,
    /// Final conversion character (`'d'`, `'x'`, `'f'`, `'g'`, `'h'`, etc.).
    conv: char,
}

impl ParsedNumericSpec {
    /// Tests whether `flag` bit is set on `self`.
    ///
    /// # Arguments
    /// * `flag` - One of `SPEC_FLAG_*`.
    ///
    /// # Returns
    /// `true` when `flag` is active.
    #[must_use]
    const fn has(self, flag: u8) -> bool {
        (self.flags & flag) != 0
    }

    /// Computes the sign prefix (`"-"`, `"+"`, `" "`, or `""`) given `is_negative`.
    ///
    /// # Arguments
    /// * `is_negative` - Whether the formatted value carries a negative sign.
    ///
    /// # Returns
    /// Static sign prefix slice.
    #[must_use]
    const fn sign_prefix(self, is_negative: bool) -> &'static str {
        if is_negative {
            "-"
        } else if self.has(SPEC_FLAG_PLUS) {
            "+"
        } else if self.has(SPEC_FLAG_SPACE) {
            " "
        } else {
            ""
        }
    }

    /// Parses a C/OCaml `%[flags][width][.prec][l|L|n]<conv>` string.
    ///
    /// # Arguments
    /// * `fmt_s` - Format string beginning with `'%'` (or bare specifier).
    /// * `default_conv` - Fallback conversion character if `fmt_s` is empty.
    ///
    /// # Returns
    /// Decoded [`ParsedNumericSpec`].
    #[must_use]
    fn parse(fmt_s: &str, default_conv: char) -> Self {
        let body = fmt_s.strip_prefix('%').unwrap_or(fmt_s);
        let bytes = body.as_bytes();
        let mut idx = 0_usize;
        let mut spec = Self {
            flags: 0,
            width: 0,
            precision: None,
            conv: default_conv,
        };
        while let Some(&b) = bytes.get(idx) {
            match b {
                b'-' => spec.flags |= SPEC_FLAG_LEFT,
                b'+' => spec.flags |= SPEC_FLAG_PLUS,
                b' ' => spec.flags |= SPEC_FLAG_SPACE,
                b'#' => spec.flags |= SPEC_FLAG_ALT,
                b'0' => spec.flags |= SPEC_FLAG_ZERO,
                _ => break,
            }
            idx = idx.saturating_add(1);
        }
        let (next_idx, w_opt) = parse_ascii_usize(bytes, idx);
        spec.width = w_opt.unwrap_or(0);
        idx = next_idx;
        if bytes.get(idx) == Some(&b'.') {
            let (after_p, p_opt) = parse_ascii_usize(bytes, idx.saturating_add(1));
            spec.precision = Some(p_opt.unwrap_or(0));
            idx = after_p;
        }
        while matches!(bytes.get(idx), Some(b'l' | b'L' | b'n')) {
            idx = idx.saturating_add(1);
        }
        if let Some(&cb) = bytes.get(idx) {
            spec.conv = char::from(cb);
        }
        spec
    }

    /// Applies width and zero/space alignment padding around `(prefix, body)`.
    ///
    /// # Arguments
    /// * `prefix` - Sign or radix prefix (`"-"`, `"+"`, `"0x"`, `"0b"`, etc.).
    /// * `body` - Formatted magnitude digits.
    /// * `allow_zero_pad` - Whether `'0'` padding is permitted (`false` for `nan`/`inf` or `.prec`).
    ///
    /// # Returns
    /// Final padded `String`.
    #[must_use]
    fn pad_with_prefix(self, prefix: &str, body: &str, allow_zero_pad: bool) -> String {
        let total = prefix.len().saturating_add(body.len());
        if total >= self.width {
            return format!("{prefix}{body}");
        }
        let pad_len = self.width.saturating_sub(total);
        if self.has(SPEC_FLAG_ZERO) && !self.has(SPEC_FLAG_LEFT) && allow_zero_pad {
            format!("{prefix}{}{body}", "0".repeat(pad_len))
        } else if self.has(SPEC_FLAG_LEFT) {
            format!("{prefix}{body}{}", " ".repeat(pad_len))
        } else {
            format!("{}{prefix}{body}", " ".repeat(pad_len))
        }
    }
}

/// Scans an unsigned ASCII decimal integer from `bytes` starting at `start`.
///
/// # Arguments
/// * `bytes` - Source ASCII byte slice.
/// * `start` - Starting byte offset.
///
/// # Returns
/// Pair `(next_offset, parsed_usize_if_any)`.
#[must_use]
fn parse_ascii_usize(bytes: &[u8], start: usize) -> (usize, Option<usize>) {
    let mut idx = start;
    let mut acc = 0_usize;
    let mut saw = false;
    while let Some(&b) = bytes.get(idx) {
        if !b.is_ascii_digit() {
            break;
        }
        saw = true;
        let digit = usize::from(b.saturating_sub(b'0'));
        acc = acc.saturating_mul(10).saturating_add(digit);
        idx = idx.saturating_add(1);
    }
    (idx, saw.then_some(acc))
}

/// Formats a signed or unsigned integer according to OCaml/C `fmt_s` (`%d`, `%i`, `%u`, `%x`, `%X`, `%o`, `%b`).
///
/// # Arguments
/// * `fmt_s` - C/OCaml integer format specification string.
/// * `n` - Signed 64-bit integer value (`int32` sign-extended, 63-bit `int`, or 64-bit `int64`/`nativeint`).
/// * `bit_width` - Logical width in bits (`32`, `63`, or `64`) used when masking unsigned conversions.
///
/// # Returns
/// Formatted integer `String`.
#[must_use]
pub fn format_ocaml_int_spec(fmt_s: &str, n: i64, bit_width: u32) -> String {
    let spec = ParsedNumericSpec::parse(fmt_s, 'd');
    let (prefix, mut digits) = match spec.conv {
        'u' | 'x' | 'X' | 'o' | 'b' => {
            let uval = match bit_width {
                32 => u64::from(i32::try_from(n).unwrap_or(0).cast_unsigned()),
                63 => n.cast_unsigned() & 0x7FFF_FFFF_FFFF_FFFF,
                _ => n.cast_unsigned(),
            };
            let alt_pfx = if spec.has(SPEC_FLAG_ALT) && (spec.conv == 'b' || uval != 0) {
                match spec.conv {
                    'x' => "0x",
                    'X' => "0X",
                    'o' => "0",
                    'b' => "0b",
                    _ => "",
                }
            } else {
                ""
            };
            let raw_d = if spec.precision == Some(0)
                && uval == 0
                && !(spec.has(SPEC_FLAG_ALT) && spec.conv == 'o')
            {
                String::new()
            } else {
                match spec.conv {
                    'x' => format!("{uval:x}"),
                    'X' => format!("{uval:X}"),
                    'o' => format!("{uval:o}"),
                    'b' => format!("{uval:b}"),
                    _ => format!("{uval}"),
                }
            };
            (alt_pfx, raw_d)
        }
        _ => {
            let sgn = spec.sign_prefix(n < 0);
            let mag = n.unsigned_abs();
            let raw_d = if spec.precision == Some(0) && mag == 0 {
                String::new()
            } else {
                format!("{mag}")
            };
            (sgn, raw_d)
        }
    };
    if let Some(prec) = spec.precision
        && digits.len() < prec
    {
        digits = format!("{}{digits}", "0".repeat(prec.saturating_sub(digits.len())));
    }
    spec.pad_with_prefix(prefix, &digits, spec.precision.is_none())
}

/// Formats an IEEE-754 `f64` according to OCaml/C `fmt_s` (`%f`, `%F`, `%e`, `%E`, `%g`, `%G`, `%h`, `%H`).
///
/// Avoids 63-bit integer truncation so large floats (such as `1e20` under `"%f"`) format without overflow.
///
/// # Arguments
/// * `fmt_s` - C/OCaml floating-point format specification string.
/// * `x` - IEEE-754 double-precision value.
///
/// # Returns
/// Formatted floating-point `String`.
#[must_use]
pub fn format_ocaml_float_spec(fmt_s: &str, x: f64) -> String {
    let spec = ParsedNumericSpec::parse(fmt_s, 'g');
    let upper = matches!(spec.conv, 'E' | 'F' | 'G' | 'H');
    let alt = spec.has(SPEC_FLAG_ALT);
    if !x.is_finite() {
        let pfx = if x.is_nan() {
            ""
        } else {
            spec.sign_prefix(x.is_sign_negative())
        };
        let word = match (x.is_nan(), upper) {
            (true, false) => "nan",
            (true, true) => "NAN",
            (false, false) => "inf",
            (false, true) => "INF",
        };
        return spec.pad_with_prefix(pfx, word, false);
    }
    let sign_pfx = spec.sign_prefix(x.is_sign_negative());
    let abs = x.abs();
    if matches!(spec.conv, 'h' | 'H') {
        let (hx_pfx, hx_body) = format_hex_float_magnitude(abs, spec.precision, upper, alt);
        let full_pfx = format!("{sign_pfx}{hx_pfx}");
        return spec.pad_with_prefix(&full_pfx, &hx_body, true);
    }
    let prec = spec.precision.unwrap_or(6);
    let body = match spec.conv {
        'f' | 'F' => {
            let mut s = format!("{abs:.prec$}");
            if alt && prec == 0 {
                s.push('.');
            }
            s
        }
        'e' | 'E' => format_scientific_c_style(abs, prec, upper, alt),
        _ => format_general_g_style(abs, prec.max(1), upper, alt),
    };
    spec.pad_with_prefix(sign_pfx, &body, true)
}

/// Formats `abs >= 0.0` in C-compatible scientific notation (`d.dddde+dd` / `d.ddddE+dd`).
///
/// # Arguments
/// * `abs` - Non-negative finite `f64`.
/// * `prec` - Digits after decimal point.
/// * `upper` - `true` for `'E'`, `false` for `'e'`.
/// * `alt_form` - Whether `'#'` forces a decimal point when `prec == 0`.
///
/// # Returns
/// Formatted scientific magnitude string.
#[must_use]
fn format_scientific_c_style(abs: f64, prec: usize, upper: bool, alt_form: bool) -> String {
    let raw = format!("{abs:.prec$e}");
    let (mant, exp_str) = raw.split_once('e').unwrap_or((&raw, "0"));
    let exp_val = exp_str.parse::<i32>().unwrap_or(0);
    let exp_sign = if exp_val < 0 { '-' } else { '+' };
    let exp_abs = exp_val.unsigned_abs();
    let e_ch = if upper { 'E' } else { 'e' };
    let dot = if alt_form && prec == 0 { "." } else { "" };
    format!("{mant}{dot}{e_ch}{exp_sign}{exp_abs:02}")
}

/// Formats `abs >= 0.0` using C `%g`/`%G` shortest fixed-or-scientific switching rules.
///
/// # Arguments
/// * `abs` - Non-negative finite `f64`.
/// * `sig_digits` - Significant digits (`>= 1`).
/// * `upper` - `true` for `'G'`, `false` for `'g'`.
/// * `alt_form` - Whether `'#'` preserves trailing zeros and decimal point.
///
/// # Returns
/// Formatted `%g`/`%G` magnitude string.
#[must_use]
fn format_general_g_style(abs: f64, sig_digits: usize, upper: bool, alt_form: bool) -> String {
    let sci_prec = sig_digits.saturating_sub(1);
    let probe = format!("{abs:.sci_prec$e}");
    let (mant, exp_str) = probe.split_once('e').unwrap_or((&probe, "0"));
    let exp10 = exp_str.parse::<i32>().unwrap_or(0);
    let sig_i32 = i32::try_from(sig_digits).unwrap_or(6);
    if exp10 >= -4 && exp10 < sig_i32 {
        let frac = usize::try_from(sig_i32.saturating_sub(1).saturating_sub(exp10)).unwrap_or(0);
        let mut fixed = format!("{abs:.frac$}");
        if !alt_form && fixed.contains('.') {
            fixed = fixed.trim_end_matches('0').trim_end_matches('.').to_owned();
        } else if alt_form && !fixed.contains('.') {
            fixed.push('.');
        }
        fixed
    } else {
        let trimmed_mant = if !alt_form && mant.contains('.') {
            mant.trim_end_matches('0').trim_end_matches('.')
        } else {
            mant
        };
        let dot = if alt_form && !trimmed_mant.contains('.') {
            "."
        } else {
            ""
        };
        let exp_sign = if exp10 < 0 { '-' } else { '+' };
        let exp_abs = exp10.unsigned_abs();
        let e_ch = if upper { 'E' } else { 'e' };
        format!("{trimmed_mant}{dot}{e_ch}{exp_sign}{exp_abs:02}")
    }
}

/// Formats `abs >= 0.0` in IEEE-754 hexadecimal float notation (`("0x", "1.8p+0")` / `("0X", "1.8P+0")`).
///
/// # Arguments
/// * `abs` - Non-negative finite `f64`.
/// * `prec_opt` - Optional explicit hex nibble count after `'.'`.
/// * `upper` - `true` for `'H'` (`0X...P`), `false` for `'h'` (`0x...p`).
/// * `alt_form` - Whether `'#'` forces a decimal point even when fractional nibbles are empty.
///
/// # Returns
/// Pair `(hex_prefix, hex_body)` so zero-padding inserts zeros after `"0x"`/`"0X"`.
#[must_use]
fn format_hex_float_magnitude(
    abs: f64,
    prec_opt: Option<usize>,
    upper: bool,
    alt_form: bool,
) -> (&'static str, String) {
    let hx_pfx = if upper { "0X" } else { "0x" };
    let p_ch = if upper { 'P' } else { 'p' };
    let bits = abs.to_bits();
    let exp_raw = i32::try_from((bits >> 52) & 0x7FF).unwrap_or(0);
    let mant = bits & 0x000F_FFFF_FFFF_FFFF;
    let (lead, unbiased): (char, i32) = if exp_raw == 0 && mant == 0 {
        ('0', 0)
    } else if exp_raw == 0 {
        ('0', -1022)
    } else {
        ('1', exp_raw.saturating_sub(1023))
    };
    let raw_hex = if upper {
        format!("{mant:013X}")
    } else {
        format!("{mant:013x}")
    };
    let frac = match prec_opt {
        Some(0) => String::new(),
        Some(p) if p <= 13 => raw_hex.get(..p).unwrap_or(&raw_hex).to_owned(),
        Some(p) => format!("{raw_hex}{}", "0".repeat(p.saturating_sub(13))),
        None => raw_hex.trim_end_matches('0').to_owned(),
    };
    let exp_sign = if unbiased < 0 { '-' } else { '+' };
    let exp_mag = unbiased.unsigned_abs();
    let dot = if !frac.is_empty() || alt_form {
        "."
    } else {
        ""
    };
    (
        hx_pfx,
        format!("{lead}{dot}{frac}{p_ch}{exp_sign}{exp_mag}"),
    )
}

// ============================================================================
// Low-level `RuntimeValue` decoding & allocation helpers
// ============================================================================

/// Extracts `RuntimeValue` parameter `idx` from `params` (`RuntimeValue::UNIT` fallback).
///
/// # Arguments
/// * `params` - Raw signed `i64` parameter slice.
/// * `idx` - 0-based parameter index.
///
/// # Returns
/// Decoded [`RuntimeValue`].
#[must_use]
fn urv(params: &[i64], idx: usize) -> RuntimeValue {
    RuntimeValue::from_raw(params.get(idx).copied().unwrap_or(1).cast_unsigned())
}

/// Extracts untagged 63-bit integer parameter `idx` from `params`.
///
/// # Arguments
/// * `params` - Raw signed `i64` parameter slice.
/// * `idx` - 0-based parameter index.
///
/// # Returns
/// Untagged `i64`.
#[must_use]
fn ui64(params: &[i64], idx: usize) -> i64 {
    urv(params, idx).to_int63().map_or(0, OcamlInt63::raw)
}

/// Extracts untagged `i32` descriptor or integer parameter `idx` from `params`.
///
/// # Arguments
/// * `params` - Raw signed `i64` parameter slice.
/// * `idx` - 0-based parameter index.
///
/// # Returns
/// Truncation-safe `i32` (`-1` on out-of-range values so OS syscalls report `EBADF`/`EINVAL`).
#[must_use]
fn ui32(params: &[i64], idx: usize) -> i32 {
    i32::try_from(ui64(params, idx)).unwrap_or(-1)
}

/// Extracts unboxed `f64` from boxed `Double_tag` parameter `idx`.
///
/// # Arguments
/// * `params` - Raw signed `i64` parameter slice.
/// * `idx` - 0-based parameter index.
///
/// # Returns
/// Unboxed `f64`.
fn uf64(params: &[i64], idx: usize) -> f64 {
    // SAFETY: Caller passes a live `Double_tag` block to float primitives.
    or_raise_invalid_arg(unsafe { urv(params, idx).read_double() })
}

/// Extracts boxed `int64` `Custom_tag` payload from parameter `idx`.
///
/// # Arguments
/// * `params` - Raw signed `i64` parameter slice.
/// * `idx` - 0-based parameter index.
///
/// # Returns
/// Raw 64-bit signed integer.
fn uboxed_i64(params: &[i64], idx: usize) -> i64 {
    let ptr = or_raise_invalid_arg(urv(params, idx).as_block_ptr());
    // SAFETY: Word 1 of 2-word `Custom_tag` `int64` block stores the `i64` payload.
    unsafe { ptr.add(1).read().cast_signed() }
}

/// Encodes `v` as a tagged 63-bit OCaml integer (`Val_int(v)`).
///
/// # Arguments
/// * `v` - Untagged signed integer.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
#[must_use]
const fn tag_int(v: i64) -> i64 {
    RuntimeValue::from_i64_wrapping(v).raw().cast_signed()
}

/// Boxes `val` as a `Double_tag` (`253`) block on the heap.
///
/// # Arguments
/// * `val` - IEEE-754 `f64`.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
fn ubox_f64(val: f64) -> i64 {
    // SAFETY: Delegating to `caml_copy_double`.
    from_c_val(unsafe { super::caml_copy_double(val) })
        .raw()
        .cast_signed()
}

/// Boxes `val` as a `Custom_tag` `int64` block on the major heap.
///
/// # Arguments
/// * `val` - Raw `i64`.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
fn ubox_i64(val: i64) -> i64 {
    let rv = or_raise_invalid_arg(with_global_inner(|inner| {
        alloc_boxed_int64(&mut inner.major_heap, val)
    }));
    rv.raw().cast_signed()
}

/// Allocates a major-heap `String_tag` block initialized from `bytes`.
///
/// # Arguments
/// * `bytes` - Raw byte slice.
///
/// # Returns
/// Allocated [`RuntimeValue`].
fn alloc_str_rv(bytes: &[u8]) -> RuntimeValue {
    or_raise_invalid_arg(with_global_inner(|inner| {
        inner.major_heap.alloc_string(bytes)
    }))
}

/// Allocates a structured block with `tag` and `fields` on the major heap.
///
/// # Arguments
/// * `tag` - Structured constructor/tuple/record tag (`0..244`).
/// * `fields` - Payload `RuntimeValue` words.
///
/// # Returns
/// Allocated [`RuntimeValue`].
fn alloc_tuple_or_adt(tag: u8, fields: &[u64]) -> RuntimeValue {
    if fields.is_empty() {
        return RuntimeValue::atom(BlockTag::Structured(tag));
    }
    let blk = or_raise_invalid_arg(alloc_block_internal(
        fields.len(),
        tag,
        AllocTarget::MajorOnly,
    ));
    // SAFETY: `blk` was freshly allocated with `fields.len()` payload words.
    unsafe { write_block_words_unchecked(blk, fields) };
    blk
}

/// Builds an OCaml cons-list from `items` in order.
///
/// # Arguments
/// * `items` - Slice of element `u64` `RuntimeValue` words.
///
/// # Returns
/// Head [`RuntimeValue`] (`Val_int(0)` for empty list).
fn build_ocaml_list(items: &[u64]) -> RuntimeValue {
    let mut head = RuntimeValue::from_i64_wrapping(0);
    for &item in items.iter().rev() {
        head = alloc_tuple_or_adt(0, &[item, head.raw()]);
    }
    head
}

/// Copies byte slice from `String_tag` parameter `idx` into an owned `Vec<u8>`.
///
/// # Arguments
/// * `params` - Raw signed `i64` parameter slice.
/// * `idx` - 0-based parameter index.
///
/// # Returns
/// Cloned byte vector.
fn ustr_vec(params: &[i64], idx: usize) -> Vec<u8> {
    // SAFETY: `params[idx]` is a live `String_tag` block.
    or_raise_invalid_arg(unsafe { urv(params, idx).string_bytes() }).to_vec()
}

/// Extracts a NUL-checked `CString` and display `String` from `String_tag` parameter `idx`,
/// raising `Unix_error(EINVAL, syscall, arg)` if the string contains an interior NUL byte.
///
/// # Arguments
/// * `params` - Raw signed `i64` parameter slice.
/// * `idx` - 0-based parameter index.
/// * `syscall` - Syscall name for `Unix_error`.
///
/// # Returns
/// Pair `(CString, utf8_lossy_string)`.
fn ucstr_arg(params: &[i64], idx: usize, syscall: &str) -> (CString, String) {
    let raw = ustr_vec(params, idx);
    let disp = String::from_utf8_lossy(&raw).into_owned();
    let Ok(cs) = CString::new(raw) else {
        raise_unix_ordinal(12, syscall, &disp);
    };
    (cs, disp)
}

/// Decodes an OCaml `bool option` (`None` -> `default`, `Some b` -> `b`).
///
/// # Arguments
/// * `rv` - OCaml `bool option` [`RuntimeValue`].
/// * `default` - Value returned for `None`.
///
/// # Returns
/// Resolved boolean.
#[cfg(unix)]
fn decode_bool_option(rv: RuntimeValue, default: bool) -> bool {
    if !rv.is_block() {
        return default;
    }
    // SAFETY: `Some b` is a 1-field `Structured(0)` block.
    let inner = or_raise_invalid_arg(unsafe { rv.read_field(0) });
    inner != RuntimeValue::FALSE
}

/// Collects tagged integer ordinals from an OCaml ` 'a list` of nullary constructors.
///
/// # Arguments
/// * `list_rv` - Head [`RuntimeValue`] of the OCaml list.
///
/// # Returns
/// Ordered `Vec<i64>` of untagged integers.
fn decode_int_list(mut list_rv: RuntimeValue) -> Vec<i64> {
    let mut out = Vec::new();
    while list_rv.is_block() {
        // SAFETY: Cons cell `[hd, tl]`.
        let hd = or_raise_invalid_arg(unsafe { list_rv.read_field(0) });
        out.push(hd.to_int63().map_or(0, OcamlInt63::raw));
        // SAFETY: Cons cell `[hd, tl]`.
        list_rv = or_raise_invalid_arg(unsafe { list_rv.read_field(1) });
    }
    out
}

// ============================================================================
// `CamlinternalMod`, `CamlinternalOO`, and `Dynlink` runtime primitives
// ============================================================================

/// Forwarding 1-capture closure code pointer installed by `caml_mod_overwrite_block` when
/// overwriting a `Closure_tag` placeholder whose `wosize` differs from `replacement`.
///
/// # Arguments
/// * `ds` - Executing `*mut CamlDomainState`.
/// * `target_clos` - Captured finalized closure `RuntimeValue` bits (`env[0]`).
/// * `arg` - First explicit argument `RuntimeValue` bits.
///
/// # Returns
/// Result of applying `target_clos` to `arg`.
///
/// # Safety
/// Caller (`apply_closure_slice`) must pass a valid `ds` and live `Closure_tag` `target_clos`.
unsafe extern "C" fn mod_forward_closure_trampoline(
    ds: *mut CamlDomainState,
    target_clos: i64,
    arg: i64,
) -> i64 {
    // SAFETY: Forwarding application to `olang_rt_apply1` on live promoted closure `target_clos`.
    unsafe { olang_rt_apply1(ds, target_clos, arg) }
}

/// Overwrites `target` in-place with `replacement` for `CamlinternalMod.update_mod`.
///
/// Preserves `target`'s exact `wosize` so `MajorHeap` block boundaries remain invariant:
/// - Equal-tag, equal-`wosize` blocks copy payload words directly via `caml_modify`.
/// - `Closure_tag` blocks of differing `wosize` install [`mod_forward_closure_trampoline`].
/// - `Lazy_tag` / `Forward_tag` blocks rewrite their header tag to `FORWARD_TAG_BYTE` (`250`)
///   pointing field `0` at `replacement`.
///
/// # Arguments
/// * `target` - Placeholder block allocated by `CamlinternalMod.init_mod`.
/// * `replacement` - Finalized recursive module component value.
fn overwrite_recursive_mod_block(target: RuntimeValue, replacement: RuntimeValue) {
    // SAFETY: `target` is a live heap block allocated by `CamlinternalMod.init_mod`.
    let t_hdr = or_raise_invalid_arg(unsafe { target.read_header() });
    let t_wo = usize::try_from(t_hdr.wosize_words).unwrap_or(0);
    let t_ptr = or_raise_invalid_arg(target.as_block_ptr());

    if matches!(t_hdr.tag, BlockTag::Lazy | BlockTag::Forward) {
        let wo = or_raise_invalid_arg(Wosize::new(t_hdr.wosize_words));
        let new_hdr = GcHeaderWord::encode(wo, t_hdr.color, BlockTag::Forward);
        // SAFETY: Updating only the tag byte of `target`'s header while preserving `wosize` and `color`.
        or_raise_invalid_arg(unsafe { target.write_raw_header(new_hdr.raw()) });
        // SAFETY: Writing `replacement` into field 0 with generational write barrier.
        unsafe { super::caml_modify(t_ptr.cast::<CamlValue>(), to_c_val(replacement)) };
        return;
    }

    // SAFETY: Reading `replacement` header when `replacement` is a heap block.
    if let Ok(r_hdr) = unsafe { replacement.read_header() }
        && r_hdr.tag == t_hdr.tag
        && r_hdr.wosize_words == t_hdr.wosize_words
    {
        for idx in 0..t_wo {
            // SAFETY: `idx < t_wo == r_hdr.wosize_words`.
            let w = or_raise_invalid_arg(unsafe { replacement.read_field(idx) });
            if t_hdr.tag == BlockTag::Closure && idx == 0 {
                // SAFETY: Word 0 of `Closure_tag` is an unmanaged raw code pointer.
                unsafe { t_ptr.write(w.raw()) };
            } else {
                // SAFETY: `idx < t_wo` inside `target`.
                unsafe {
                    super::caml_modify(t_ptr.add(idx).cast::<CamlValue>(), to_c_val(w));
                }
            }
        }
        return;
    }

    if t_hdr.tag == BlockTag::Closure && t_wo >= 3 {
        let fn_ptr: unsafe extern "C" fn(*mut CamlDomainState, i64, i64) -> i64 =
            mod_forward_closure_trampoline;
        // SAFETY: `extern "C" fn` pointer and `usize` have identical size and alignment on all supported targets.
        let code_addr = unsafe { ptr::from_ref(&fn_ptr).cast::<usize>().read() };
        let code_u64 = u64::try_from(code_addr).unwrap_or(0);
        let env_slot = t_wo.saturating_sub(1);
        let env_start_u64 = u64::try_from(env_slot).unwrap_or(2);
        let closinfo = (((env_start_u64 << 32) | 1_u64) << 1) | 1_u64;
        // SAFETY: Installing forwarding trampoline code pointer and arity=1 `closinfo` in words 0..1.
        unsafe {
            t_ptr.write(code_u64);
            t_ptr.add(1).write(closinfo);
            for pad in 2..env_slot {
                super::caml_modify(
                    t_ptr.add(pad).cast::<CamlValue>(),
                    to_c_val(RuntimeValue::UNIT),
                );
            }
            super::caml_modify(
                t_ptr.add(env_slot).cast::<CamlValue>(),
                to_c_val(replacement),
            );
        }
    }
}

/// Invokes an optional dynamic-plugin initialization entrypoint `sym` when non-null.
///
/// # Arguments
/// * `sym` - Symbol address resolved via `dlsym` (`NULL` is a safe no-op).
///
/// # Safety
/// When non-null, `sym` must point to an `extern "C" fn(*mut CamlDomainState)` plugin initializer.
pub unsafe fn invoke_dynlink_init_sym(sym: *mut c_void) {
    if !sym.is_null() {
        let ds = ensure_thread_domain_ptr();
        // SAFETY: Caller guarantees non-null `sym` has signature `extern "C" fn(*mut CamlDomainState)`.
        let init_fn: unsafe extern "C" fn(*mut CamlDomainState) = unsafe {
            core::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut CamlDomainState)>(sym)
        };
        // SAFETY: Executing plugin initializer on active domain `ds`.
        unsafe { init_fn(ds) };
    }
}

/// Dispatches `CamlinternalMod`, `CamlinternalOO`, and `Dynlink` runtime primitives.
///
/// # Arguments
/// Dispatches `CamlinternalMod` (`caml_mod_*`) and `CamlinternalOO` (`caml_oo_*`) runtime primitives
/// without pulling in `Dynlink` or `Unix` link dependencies.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
#[must_use]
pub fn dispatch_mod_oo_only_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_mod_alloc_slots" => {
            let n = usize::try_from(ui64(params, 0)).unwrap_or_else(|_| {
                raise_named_with_rust_str("Invalid_argument", "CamlinternalMod.alloc_slots");
            });
            let words = vec![RuntimeValue::UNIT.raw(); n];
            Some(alloc_tuple_or_adt(0, &words).raw().cast_signed())
        }
        "caml_mod_get_slot" => {
            let idx = usize::try_from(ui64(params, 1)).unwrap_or(usize::MAX);
            // SAFETY: `read_field` validates block alignment and `idx < wosize_words`.
            let rv = or_raise_invalid_arg(unsafe { urv(params, 0).read_field(idx) });
            Some(rv.raw().cast_signed())
        }
        "caml_mod_set_slot" => {
            let blk = urv(params, 0);
            let idx = usize::try_from(ui64(params, 1)).unwrap_or(usize::MAX);
            // SAFETY: Validating `blk` header and `idx < wosize_words` before writing.
            let hdr = or_raise_invalid_arg(unsafe { blk.read_header() });
            if u64::try_from(idx).unwrap_or(u64::MAX) >= hdr.wosize_words {
                raise_named_with_rust_str("Invalid_argument", "CamlinternalMod.set_slot");
            }
            let ptr = or_raise_invalid_arg(blk.as_block_ptr());
            // SAFETY: `idx < hdr.wosize_words` verified above.
            unsafe {
                super::caml_modify(ptr.add(idx).cast::<CamlValue>(), to_c_val(urv(params, 2)));
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_mod_overwrite_block" => {
            overwrite_recursive_mod_block(urv(params, 0), urv(params, 1));
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_oo_alloc_object" => {
            let meths = urv(params, 0);
            let sz = usize::try_from(ui64(params, 1).max(2)).unwrap_or(2);
            let oid = RuntimeValue::from_i64_wrapping(fresh_oo_id());
            let mut words = Vec::with_capacity(sz);
            words.push(meths.raw());
            words.push(oid.raw());
            words.resize(sz, RuntimeValue::UNIT.raw());
            let obj = or_raise_invalid_arg(alloc_block_internal(
                sz,
                BlockTag::Object.to_byte(),
                AllocTarget::MajorOnly,
            ));
            // SAFETY: `obj` was allocated with `sz` words.
            unsafe { write_block_words_unchecked(obj, &words) };
            Some(obj.raw().cast_signed())
        }
        "caml_oo_clone_object" => {
            let src = urv(params, 0);
            // SAFETY: `src` is a live `Object_tag` block.
            let hdr = or_raise_invalid_arg(unsafe { src.read_header() });
            let wo = usize::try_from(hdr.wosize_words).unwrap_or(0);
            let mut words = Vec::with_capacity(wo);
            for i in 0..wo {
                // SAFETY: `i < wo`.
                let field_rv = or_raise_invalid_arg(unsafe { src.read_field(i) });
                let val = if i == 1 {
                    RuntimeValue::from_i64_wrapping(fresh_oo_id()).raw()
                } else {
                    field_rv.raw()
                };
                words.push(val);
            }
            let cloned = or_raise_invalid_arg(alloc_block_internal(
                wo,
                hdr.tag.to_byte(),
                AllocTarget::MajorOnly,
            ));
            // SAFETY: `cloned` has `wo` words.
            unsafe { write_block_words_unchecked(cloned, &words) };
            Some(cloned.raw().cast_signed())
        }
        "caml_oo_is_null_self" => Some(
            RuntimeValue::from_bool(!urv(params, 0).is_block())
                .raw()
                .cast_signed(),
        ),
        _ => None,
    }
}

/// Dispatches `Dynlink` (`caml_dynlink_*`) runtime primitives in isolation.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
#[must_use]
pub fn dispatch_dynlink_only_prim(prim: &str, params: &[i64]) -> Option<i64> {
    dynlink::dispatch_dynlink_prim(prim, params)
}

/// Dispatches POSIX / Win32 `Unix` (`caml_unix_*`) runtime primitives in isolation.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
#[must_use]
pub fn dispatch_unix_only_prim(prim: &str, params: &[i64]) -> Option<i64> {
    dispatch_unix_err_and_env(prim, params)
        .or_else(|| dispatch_unix_fd_io(prim, params))
        .or_else(|| dispatch_unix_fs_and_desc(prim, params))
        .or_else(|| dispatch_unix_proc_and_time(prim, params))
        .or_else(|| dispatch_unix_net(prim, params))
        .or_else(|| unix_ext::dispatch_unix_ext_prim(prim, params))
}

// ============================================================================
// `Unix.error` tables, `Unix_error` raising, and environment primitives
// ============================================================================

/// Human-readable error descriptions indexed by `Unix.error` nullary constructor ordinal (`0..=67`).
const UNIX_ERROR_MESSAGES: [&str; 68] = [
    "Argument list too long",
    "Permission denied",
    "Resource temporarily unavailable",
    "Bad file descriptor",
    "Device or resource busy",
    "No child processes",
    "Resource deadlock avoided",
    "Numerical argument out of domain",
    "File exists",
    "Bad address",
    "File too large",
    "Interrupted system call",
    "Invalid argument",
    "Input/output error",
    "Is a directory",
    "Too many open files",
    "Too many links",
    "File name too long",
    "Too many open files in system",
    "No such device",
    "No such file or directory",
    "Exec format error",
    "No locks available",
    "Cannot allocate memory",
    "No space left on device",
    "Function not implemented",
    "Not a directory",
    "Directory not empty",
    "Inappropriate ioctl for device",
    "No such device or address",
    "Operation not permitted",
    "Broken pipe",
    "Numerical result out of range",
    "Read-only file system",
    "Illegal seek",
    "No such process",
    "Invalid cross-device link",
    "Operation would block",
    "Operation now in progress",
    "Operation already in progress",
    "Socket operation on non-socket",
    "Destination address required",
    "Message too long",
    "Protocol wrong type for socket",
    "Protocol not available",
    "Protocol not supported",
    "Socket type not supported",
    "Operation not supported",
    "Protocol family not supported",
    "Address family not supported by protocol",
    "Address already in use",
    "Cannot assign requested address",
    "Network is down",
    "Network is unreachable",
    "Network dropped connection on reset",
    "Software caused connection abort",
    "Connection reset by peer",
    "No buffer space available",
    "Transport endpoint is already connected",
    "Transport endpoint is not connected",
    "Cannot send after transport endpoint shutdown",
    "Too many references: cannot splice",
    "Connection timed out",
    "Connection refused",
    "Host is down",
    "No route to host",
    "Too many levels of symbolic links",
    "Value too large for defined data type",
];

/// Mapping from host POSIX `errno` constants to `Unix.error` nullary constructor ordinals (`0..=67`).
#[cfg(unix)]
const UNIX_ERRNO_TABLE: &[(i32, i64)] = &[
    (libc::E2BIG, 0),
    (libc::EACCES, 1),
    (libc::EAGAIN, 2),
    (libc::EBADF, 3),
    (libc::EBUSY, 4),
    (libc::ECHILD, 5),
    (libc::EDEADLK, 6),
    (libc::EDOM, 7),
    (libc::EEXIST, 8),
    (libc::EFAULT, 9),
    (libc::EFBIG, 10),
    (libc::EINTR, 11),
    (libc::EINVAL, 12),
    (libc::EIO, 13),
    (libc::EISDIR, 14),
    (libc::EMFILE, 15),
    (libc::EMLINK, 16),
    (libc::ENAMETOOLONG, 17),
    (libc::ENFILE, 18),
    (libc::ENODEV, 19),
    (libc::ENOENT, 20),
    (libc::ENOEXEC, 21),
    (libc::ENOLCK, 22),
    (libc::ENOMEM, 23),
    (libc::ENOSPC, 24),
    (libc::ENOSYS, 25),
    (libc::ENOTDIR, 26),
    (libc::ENOTEMPTY, 27),
    (libc::ENOTTY, 28),
    (libc::ENXIO, 29),
    (libc::EPERM, 30),
    (libc::EPIPE, 31),
    (libc::ERANGE, 32),
    (libc::EROFS, 33),
    (libc::ESPIPE, 34),
    (libc::ESRCH, 35),
    (libc::EXDEV, 36),
    (libc::EWOULDBLOCK, 37),
    (libc::EINPROGRESS, 38),
    (libc::EALREADY, 39),
    (libc::ENOTSOCK, 40),
    (libc::EDESTADDRREQ, 41),
    (libc::EMSGSIZE, 42),
    (libc::EPROTOTYPE, 43),
    (libc::ENOPROTOOPT, 44),
    (libc::EPROTONOSUPPORT, 45),
    (libc::ESOCKTNOSUPPORT, 46),
    (libc::EOPNOTSUPP, 47),
    (libc::EPFNOSUPPORT, 48),
    (libc::EAFNOSUPPORT, 49),
    (libc::EADDRINUSE, 50),
    (libc::EADDRNOTAVAIL, 51),
    (libc::ENETDOWN, 52),
    (libc::ENETUNREACH, 53),
    (libc::ENETRESET, 54),
    (libc::ECONNABORTED, 55),
    (libc::ECONNRESET, 56),
    (libc::ENOBUFS, 57),
    (libc::EISCONN, 58),
    (libc::ENOTCONN, 59),
    (libc::ESHUTDOWN, 60),
    (libc::ETOOMANYREFS, 61),
    (libc::ETIMEDOUT, 62),
    (libc::ECONNREFUSED, 63),
    (libc::EHOSTDOWN, 64),
    (libc::EHOSTUNREACH, 65),
    (libc::ELOOP, 66),
    (libc::EOVERFLOW, 67),
];

/// Converts an OS `errno` integer into its OCaml `Unix.error` [`RuntimeValue`]
/// (`Val_int(0..=67)` or 1-field `EUNKNOWNERR(errno)` block with tag `0`).
///
/// # Arguments
/// * `errno` - Raw OS `errno` code.
///
/// # Returns
/// Encoded `Unix.error` [`RuntimeValue`].
#[must_use]
pub fn errno_to_unix_error_rv(errno: i32) -> RuntimeValue {
    #[cfg(unix)]
    if let Some(&(_, ord)) = UNIX_ERRNO_TABLE.iter().find(|&&(code, _)| code == errno) {
        return RuntimeValue::from_i64_wrapping(ord);
    }
    alloc_tuple_or_adt(
        0,
        &[RuntimeValue::from_i64_wrapping(i64::from(errno)).raw()],
    )
}

/// Raises `Unix.Unix_error (err_rv, syscall, arg)` across the active OCaml exception trap.
///
/// # Arguments
/// * `err_rv` - Encoded `Unix.error` [`RuntimeValue`].
/// * `syscall` - Failing system call name.
/// * `arg` - Path or parameter diagnostic string.
fn raise_unix_error_rv(err_rv: RuntimeValue, syscall: &str, arg: &str) -> ! {
    let fn_rv = alloc_str_rv(syscall.as_bytes());
    let arg_rv = alloc_str_rv(arg.as_bytes());
    let pkt = alloc_exn_packet_named("Unix_error", &[err_rv.raw(), fn_rv.raw(), arg_rv.raw()]);
    // SAFETY: Unwinding `Unix_error` across the active `CamlDomainState::exn_handler` trap.
    unsafe { raise_raw_bucket_noreturn(pkt.raw()) }
}

/// Raises `Unix.Unix_error` from a direct `Unix.error` nullary ordinal (`0..=67`).
///
/// # Arguments
/// * `ordinal` - `Unix.error` nullary constructor ordinal (`e.g. 12 = EINVAL`, `25 = ENOSYS`).
/// * `syscall` - Failing system call name.
/// * `arg` - Diagnostic argument string.
fn raise_unix_ordinal(ordinal: i64, syscall: &str, arg: &str) -> ! {
    raise_unix_error_rv(RuntimeValue::from_i64_wrapping(ordinal), syscall, arg)
}

/// Raises `Unix.Unix_error` from an explicit OS `errno` code.
///
/// # Arguments
/// * `errno` - Raw OS `errno` value.
/// * `syscall` - Failing system call name.
/// * `arg` - Diagnostic argument string.
pub fn raise_unix_errno(errno: i32, syscall: &str, arg: &str) -> ! {
    raise_unix_error_rv(errno_to_unix_error_rv(errno), syscall, arg)
}

/// Reads `std::io::Error::last_os_error()` and raises the corresponding `Unix.Unix_error`.
///
/// # Arguments
/// * `syscall` - Failing system call name.
/// * `arg` - Diagnostic argument string.
#[cfg(unix)]
fn raise_last_os_error(syscall: &str, arg: &str) -> ! {
    let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(22);
    raise_unix_errno(errno, syscall, arg)
}

/// Checks a POSIX `0`/`-1` return code, raising [`raise_last_os_error`] when `rc < 0`.
///
/// # Arguments
/// * `rc` - C syscall status code.
/// * `syscall` - Syscall name for `Unix_error`.
/// * `arg` - Diagnostic argument string.
#[cfg(unix)]
fn require_posix_ok(rc: i32, syscall: &str, arg: &str) {
    if rc < 0 {
        raise_last_os_error(syscall, arg);
    }
}

/// Checks a signed POSIX return value (`fd`, byte count, `pid`, or file offset), raising
/// [`raise_last_os_error`] when `rc < 0`.
///
/// # Arguments
/// * `rc` - Signed C syscall result.
/// * `syscall` - Syscall name for `Unix_error`.
/// * `arg` - Diagnostic argument string.
///
/// # Returns
/// Validated non-negative `i64`.
#[cfg(unix)]
fn require_posix_nonneg(rc: i64, syscall: &str, arg: &str) -> i64 {
    if rc < 0 {
        raise_last_os_error(syscall, arg);
    }
    rc
}

/// Checks a nullable C pointer return value, raising [`raise_last_os_error`] when `ptr.is_null()`.
///
/// # Arguments
/// * `ptr` - Type-erased pointer returned by a C library call (`opendir`, `realpath`, `gmtime_r`, etc.).
/// * `syscall` - Syscall name for `Unix_error`.
/// * `arg` - Diagnostic argument string.
#[cfg(unix)]
fn require_nonnull_void(ptr: *const c_void, syscall: &str, arg: &str) {
    if ptr.is_null() {
        raise_last_os_error(syscall, arg);
    }
}

/// Formats `Unix.error_message` for both standard `0..=67` ordinals and `EUNKNOWNERR of int`.
///
/// # Arguments
/// * `err_rv` - `Unix.error` [`RuntimeValue`].
///
/// # Returns
/// Allocated `String_tag` word.
fn exec_unix_error_message(err_rv: RuntimeValue) -> i64 {
    if !err_rv.is_block() {
        let idx =
            usize::try_from(err_rv.to_int63().map_or(-1, OcamlInt63::raw)).unwrap_or(usize::MAX);
        let msg = UNIX_ERROR_MESSAGES
            .get(idx)
            .copied()
            .unwrap_or("Unknown error");
        return alloc_str_rv(msg.as_bytes()).raw().cast_signed();
    }
    // SAFETY: `EUNKNOWNERR code` is a 1-field `Structured(0)` block.
    let code = or_raise_invalid_arg(unsafe { err_rv.read_field(0) })
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    let formatted = format!("Unknown error {code}");
    alloc_str_rv(formatted.as_bytes()).raw().cast_signed()
}

/// Dispatches `Unix.error_message` and process environment primitives (`environment`, `putenv`, `unsetenv`).
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
fn dispatch_unix_err_and_env(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_unix_error_message" => Some(exec_unix_error_message(urv(params, 0))),
        "caml_unix_environment_unsafe" => {
            let mut words = Vec::new();
            for (k, v) in std::env::vars() {
                let entry = format!("{k}={v}");
                words.push(alloc_str_rv(entry.as_bytes()).raw());
            }
            Some(alloc_tuple_or_adt(0, &words).raw().cast_signed())
        }
        "caml_unix_putenv" => {
            let (c_key, key_s) = ucstr_arg(params, 0, "putenv");
            if key_s.is_empty() || key_s.contains('=') {
                raise_unix_ordinal(12, "putenv", &key_s);
            }
            let (c_val, _) = ucstr_arg(params, 1, "putenv");
            #[cfg(unix)]
            {
                // SAFETY: `c_key` (non-empty, no `'='`) and `c_val` are valid NUL-terminated C strings.
                let rc = unsafe { libc::setenv(c_key.as_ptr(), c_val.as_ptr(), 1) };
                require_posix_ok(rc, "putenv", &key_s);
            }
            #[cfg(not(unix))]
            {
                let _ = (c_key, c_val);
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_unsetenv" => {
            let (c_key, key_s) = ucstr_arg(params, 0, "unsetenv");
            if key_s.is_empty() || key_s.contains('=') {
                raise_unix_ordinal(12, "unsetenv", &key_s);
            }
            #[cfg(unix)]
            {
                // SAFETY: `c_key` is a valid non-empty NUL-terminated C string without `'='`.
                let rc = unsafe { libc::unsetenv(c_key.as_ptr()) };
                require_posix_ok(rc, "unsetenv", &key_s);
            }
            #[cfg(not(unix))]
            {
                let _ = c_key;
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}

// ============================================================================
// File I/O, `stat`, filesystem paths, permissions, `dup`/`fcntl`, `dir`, `pipe`, `lockf`, `mmap`
// ============================================================================

/// Widens platform-varying POSIX metadata integers (`u16`, `i32`, `u32`, `i64`, `u64`) into `i64` without casts.
#[cfg(unix)]
trait ToPosixI64 {
    /// Widens or bit-converts `self` into `i64`.
    ///
    /// # Returns
    /// Signed 64-bit integer representation.
    fn to_posix_i64(self) -> i64;
}

#[cfg(unix)]
impl ToPosixI64 for u16 {
    fn to_posix_i64(self) -> i64 {
        i64::from(self)
    }
}

#[cfg(unix)]
impl ToPosixI64 for i32 {
    fn to_posix_i64(self) -> i64 {
        i64::from(self)
    }
}

#[cfg(unix)]
impl ToPosixI64 for u32 {
    fn to_posix_i64(self) -> i64 {
        i64::from(self)
    }
}

#[cfg(unix)]
impl ToPosixI64 for i64 {
    fn to_posix_i64(self) -> i64 {
        self
    }
}

#[cfg(unix)]
impl ToPosixI64 for u64 {
    fn to_posix_i64(self) -> i64 {
        self.cast_signed()
    }
}

/// Platform `O_RSYNC` constant (`libc::O_RSYNC` on Linux, `libc::O_SYNC` on Darwin/BSD).
#[cfg(all(unix, target_os = "linux"))]
const POSIX_O_RSYNC: i32 = libc::O_RSYNC;
/// Platform `O_RSYNC` fallback (`libc::O_SYNC` on Darwin/BSD where `O_RSYNC` is unified with `O_SYNC`).
#[cfg(all(unix, not(target_os = "linux")))]
const POSIX_O_RSYNC: i32 = libc::O_SYNC;

/// Table mapping `Unix.open_flag` ordinals (`0..=14`) to POSIX `open(2)` bitmasks.
#[cfg(unix)]
const OPEN_FLAG_TABLE: [i32; 15] = [
    libc::O_RDONLY,
    libc::O_WRONLY,
    libc::O_RDWR,
    libc::O_NONBLOCK,
    libc::O_APPEND,
    libc::O_CREAT,
    libc::O_TRUNC,
    libc::O_EXCL,
    libc::O_NOCTTY,
    libc::O_DSYNC,
    libc::O_SYNC,
    POSIX_O_RSYNC,
    0,
    libc::O_CLOEXEC,
    0,
];

/// Table mapping `Unix.seek_command` ordinals (`0..=2`) to POSIX `lseek(2)` `whence` constants.
#[cfg(unix)]
const SEEK_CMD_TABLE: [i32; 3] = [libc::SEEK_SET, libc::SEEK_CUR, libc::SEEK_END];

/// Table mapping `Unix.access_permission` ordinals (`0..=3`) to POSIX `access(2)` mode bits.
#[cfg(unix)]
const ACCESS_PERM_TABLE: [i32; 4] = [libc::R_OK, libc::W_OK, libc::X_OK, libc::F_OK];

/// Applies or clears `FD_CLOEXEC` on `fd` via `fcntl(F_GETFD / F_SETFD)`.
///
/// # Arguments
/// * `fd` - Open POSIX file descriptor.
/// * `enable` - `true` to set `FD_CLOEXEC`, `false` to clear it.
/// * `syscall` - Syscall name for `Unix_error`.
#[cfg(unix)]
fn set_fd_cloexec(fd: i32, enable: bool, syscall: &str) {
    // SAFETY: `fcntl(fd, F_GETFD)` reads descriptor flags safely.
    let cur = unsafe { libc::fcntl(fd, libc::F_GETFD) };
    let _ = require_posix_nonneg(i64::from(cur), syscall, "");
    let next = if enable {
        cur | libc::FD_CLOEXEC
    } else {
        cur & !libc::FD_CLOEXEC
    };
    // SAFETY: `fcntl(fd, F_SETFD, next)` updates `FD_CLOEXEC`.
    let rc = unsafe { libc::fcntl(fd, libc::F_SETFD, next) };
    require_posix_ok(rc, syscall, "");
}

/// Applies or clears `O_NONBLOCK` on `fd` via `fcntl(F_GETFL / F_SETFL)`.
///
/// # Arguments
/// * `fd` - Open POSIX file descriptor.
/// * `enable` - `true` to set `O_NONBLOCK`, `false` to clear it.
/// * `syscall` - Syscall name for `Unix_error`.
#[cfg(unix)]
fn set_fd_nonblock(fd: i32, enable: bool, syscall: &str) {
    // SAFETY: `fcntl(fd, F_GETFL)` reads status flags safely.
    let cur = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    let _ = require_posix_nonneg(i64::from(cur), syscall, "");
    let next = if enable {
        cur | libc::O_NONBLOCK
    } else {
        cur & !libc::O_NONBLOCK
    };
    // SAFETY: `fcntl(fd, F_SETFL, next)` updates `O_NONBLOCK`.
    let rc = unsafe { libc::fcntl(fd, libc::F_SETFL, next) };
    require_posix_ok(rc, syscall, "");
}

/// Dispatches core descriptor I/O, seek, and truncation primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
fn dispatch_unix_fd_io(prim: &str, params: &[i64]) -> Option<i64> {
    #[cfg(not(unix))]
    {
        let _ = params;
        if matches!(
            prim,
            "caml_unix_open"
                | "caml_unix_close"
                | "caml_unix_fsync"
                | "caml_unix_read"
                | "caml_unix_write"
                | "caml_unix_single_write"
                | "caml_unix_lseek"
                | "caml_unix_lseek_64"
                | "caml_unix_truncate"
                | "caml_unix_truncate_64"
                | "caml_unix_ftruncate"
                | "caml_unix_ftruncate_64"
                | "caml_unix_isatty"
        ) {
            raise_unix_ordinal(25, prim, "");
        }
        None
    }
    #[cfg(unix)]
    match prim {
        "caml_unix_open" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "open");
            let flag_ords = decode_int_list(urv(params, 1));
            let mut flags = libc::O_CLOEXEC;
            for ord in flag_ords {
                if ord == 14 {
                    flags &= !libc::O_CLOEXEC;
                } else if let Some(&bits) = usize::try_from(ord)
                    .ok()
                    .and_then(|u| OPEN_FLAG_TABLE.get(u))
                {
                    flags |= bits;
                }
            }
            let perm = libc::c_uint::try_from(ui64(params, 2) & 0o7777).unwrap_or(0o666);
            // SAFETY: Releasing runtime system around blocking `open(2)` with valid `c_path`.
            unsafe { super::caml_release_runtime_system() };
            let fd = unsafe { libc::open(c_path.as_ptr(), flags, perm) };
            unsafe { super::caml_acquire_runtime_system() };
            let valid_fd = require_posix_nonneg(i64::from(fd), "open", &path_s);
            Some(tag_int(valid_fd))
        }
        "caml_unix_close" => {
            let fd = ui32(params, 0);
            // SAFETY: Closing caller-provided descriptor `fd`.
            let rc = unsafe { libc::close(fd) };
            require_posix_ok(rc, "close", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_fsync" => {
            let fd = ui32(params, 0);
            // SAFETY: Releasing runtime system around blocking `fsync(2)`.
            unsafe { super::caml_release_runtime_system() };
            let rc = unsafe { libc::fsync(fd) };
            unsafe { super::caml_acquire_runtime_system() };
            require_posix_ok(rc, "fsync", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_read" => Some(exec_unix_read(params)),
        "caml_unix_write" => Some(exec_unix_write(params, true)),
        "caml_unix_single_write" => Some(exec_unix_write(params, false)),
        _ => dispatch_unix_seek_and_truncate(prim, params),
    }
}

/// Dispatches `lseek`, `truncate`, `ftruncate`, and `isatty` descriptor primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
#[cfg(unix)]
fn dispatch_unix_seek_and_truncate(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_unix_lseek" | "caml_unix_lseek_64" => {
            let fd = ui32(params, 0);
            let ofs = if prim == "caml_unix_lseek_64" {
                uboxed_i64(params, 1)
            } else {
                ui64(params, 1)
            };
            let cmd_idx = usize::try_from(ui64(params, 2)).unwrap_or(0);
            let whence = SEEK_CMD_TABLE
                .get(cmd_idx)
                .copied()
                .unwrap_or(libc::SEEK_SET);
            // SAFETY: `libc::lseek` is safe for any `(fd, ofs, whence)`.
            let pos = unsafe { libc::lseek(fd, ofs, whence) };
            let valid = require_posix_nonneg(pos, "lseek", "");
            Some(if prim == "caml_unix_lseek_64" {
                ubox_i64(valid)
            } else {
                tag_int(valid)
            })
        }
        "caml_unix_truncate" | "caml_unix_truncate_64" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "truncate");
            let len = if prim == "caml_unix_truncate_64" {
                uboxed_i64(params, 1)
            } else {
                ui64(params, 1)
            };
            // SAFETY: `c_path` is a valid NUL-terminated path.
            let rc = unsafe { libc::truncate(c_path.as_ptr(), len) };
            require_posix_ok(rc, "truncate", &path_s);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_ftruncate" | "caml_unix_ftruncate_64" => {
            let fd = ui32(params, 0);
            let len = if prim == "caml_unix_ftruncate_64" {
                uboxed_i64(params, 1)
            } else {
                ui64(params, 1)
            };
            // SAFETY: `ftruncate` is safe for any `(fd, len)`.
            let rc = unsafe { libc::ftruncate(fd, len) };
            require_posix_ok(rc, "ftruncate", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_isatty" => {
            let fd = ui32(params, 0);
            // SAFETY: `isatty` is thread-safe for any integer descriptor.
            let tty = unsafe { libc::isatty(fd) } == 1;
            Some(RuntimeValue::from_bool(tty).raw().cast_signed())
        }
        _ => None,
    }
}

/// Executes `caml_unix_read` via a bounce buffer while releasing the OCaml runtime lock.
///
/// # Arguments
/// * `params` - `[fd, bytes_buf, pos, len]`.
///
/// # Returns
/// Tagged count of bytes read.
#[cfg(unix)]
fn exec_unix_read(params: &[i64]) -> i64 {
    let fd = ui32(params, 0);
    let pos = usize::try_from(ui64(params, 2).max(0)).unwrap_or(0);
    let len = usize::try_from(ui64(params, 3).max(0)).unwrap_or(0);
    let mut tmp = vec![0_u8; len];
    // SAFETY: Releasing runtime system around blocking `read(2)` into owned `tmp` buffer.
    unsafe { super::caml_release_runtime_system() };
    let n_read = unsafe { libc::read(fd, tmp.as_mut_ptr().cast::<c_void>(), tmp.len()) };
    unsafe { super::caml_acquire_runtime_system() };
    let got_i64 = require_posix_nonneg(i64::try_from(n_read).unwrap_or(-1), "read", "");
    let got = usize::try_from(got_i64).unwrap_or(0);
    let buf_rv = urv(params, 1);
    // SAFETY: `buf_rv` is a mutable `String_tag` block re-fetched after `caml_acquire_runtime_system`.
    let blen = or_raise_invalid_arg(unsafe { buf_rv.string_len() });
    let bptr = or_raise_invalid_arg(buf_rv.as_block_ptr()).cast::<u8>();
    // SAFETY: `bptr` has `blen` writable payload bytes.
    let dst = unsafe { core::slice::from_raw_parts_mut(bptr, blen) };
    for (slot, &byte) in dst.iter_mut().skip(pos).zip(tmp.iter().take(got)) {
        *slot = byte;
    }
    tag_int(got_i64)
}

/// Executes `caml_unix_write` (`retry_all = true`) or `caml_unix_single_write` (`retry_all = false`).
///
/// # Arguments
/// * `params` - `[fd, bytes_buf, pos, len]`.
/// * `retry_all` - `true` to loop until all `len` bytes are written, `false` for a single syscall.
///
/// # Returns
/// Tagged count of bytes written.
#[cfg(unix)]
fn exec_unix_write(params: &[i64], retry_all: bool) -> i64 {
    let fd = ui32(params, 0);
    let pos = usize::try_from(ui64(params, 2).max(0)).unwrap_or(0);
    let len = usize::try_from(ui64(params, 3).max(0)).unwrap_or(0);
    let raw = ustr_vec(params, 1);
    let slice = raw.get(pos..pos.saturating_add(len)).unwrap_or_default();
    let syscall_name = if retry_all { "write" } else { "single_write" };
    if !retry_all {
        // SAFETY: Releasing runtime lock around single `write(2)` from owned `raw` buffer.
        unsafe { super::caml_release_runtime_system() };
        let nw = unsafe { libc::write(fd, slice.as_ptr().cast::<c_void>(), slice.len()) };
        unsafe { super::caml_acquire_runtime_system() };
        return tag_int(require_posix_nonneg(
            i64::try_from(nw).unwrap_or(-1),
            syscall_name,
            "",
        ));
    }
    let mut done = 0_usize;
    while done < slice.len() {
        let rem = slice.get(done..).unwrap_or_default();
        // SAFETY: Releasing runtime lock around `write(2)` on remaining slice `rem`.
        unsafe { super::caml_release_runtime_system() };
        let nw = unsafe { libc::write(fd, rem.as_ptr().cast::<c_void>(), rem.len()) };
        unsafe { super::caml_acquire_runtime_system() };
        let step = require_posix_nonneg(i64::try_from(nw).unwrap_or(-1), syscall_name, "");
        done = done.saturating_add(usize::try_from(step).unwrap_or(0));
    }
    tag_int(i64::try_from(done).unwrap_or(0))
}

/// Widens a platform `libc::mode_t` constant (`u16` on Darwin/BSD, `u32` on Linux) into `u32` in `const` context.
///
/// # Arguments
/// * `mode` - Platform `libc::mode_t` mask.
///
/// # Returns
/// Zero-extended `u32` mode mask.
#[cfg(all(unix, any(target_os = "linux", target_os = "android")))]
const fn widen_mode_const(mode: libc::mode_t) -> u32 {
    mode
}

/// Widens a 16-bit Darwin/BSD `libc::mode_t` constant into `u32` in `const` context without `as` casts.
///
/// # Arguments
/// * `mode` - 16-bit `libc::mode_t` mask.
///
/// # Returns
/// Zero-extended `u32` mode mask.
#[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
const fn widen_mode_const(mode: libc::mode_t) -> u32 {
    let [lo, hi] = mode.to_le_bytes();
    u32::from_le_bytes([lo, hi, 0, 0])
}

/// Maps POSIX `st_mode` file-type bits (`S_IFMT`) to `Unix.file_kind` constructor ordinals (`0..=6`).
///
/// # Arguments
/// * `mode_bits` - Raw `st_mode` value widened to `u32`.
///
/// # Returns
/// `Unix.file_kind` ordinal (`0`=`S_REG`, `1`=`S_DIR`, `2`=`S_CHR`, `3`=`S_BLK`, `4`=`S_LNK`, `5`=`S_FIFO`, `6`=`S_SOCK`).
#[cfg(unix)]
#[must_use]
pub const fn classify_posix_file_kind(mode_bits: u32) -> i64 {
    let fmt_bits = mode_bits & widen_mode_const(libc::S_IFMT);
    if fmt_bits == widen_mode_const(libc::S_IFDIR) {
        1
    } else if fmt_bits == widen_mode_const(libc::S_IFCHR) {
        2
    } else if fmt_bits == widen_mode_const(libc::S_IFBLK) {
        3
    } else if fmt_bits == widen_mode_const(libc::S_IFLNK) {
        4
    } else if fmt_bits == widen_mode_const(libc::S_IFIFO) {
        5
    } else if fmt_bits == widen_mode_const(libc::S_IFSOCK) {
        6
    } else {
        0
    }
}

/// Builds an OCaml `Unix.stats` (`is_64 = false`) or `Unix.LargeFile.stats` (`is_64 = true`) record.
///
/// # Arguments
/// * `st` - Populated `libc::stat` structure.
/// * `is_64` - `true` to box `st_size` as `int64`, `false` to tag as 63-bit `int`.
///
/// # Returns
/// Raw `i64` `RuntimeValue` record bits.
#[cfg(unix)]
fn build_unix_stats_record(st: &libc::stat, is_64: bool) -> i64 {
    let kind_ord = classify_posix_file_kind(u32::try_from(st.st_mode.to_posix_i64()).unwrap_or(0));
    let perm = st.st_mode.to_posix_i64() & 0o7777;
    let sz_i64 = st.st_size.to_posix_i64();
    let size_word = if is_64 {
        ubox_i64(sz_i64).cast_unsigned()
    } else {
        RuntimeValue::from_i64_wrapping(sz_i64).raw()
    };
    let to_ts = |sec: i64, nsec: i64| -> u64 {
        let s = super::numeric_prims::i64_to_f64(sec);
        let ns = super::numeric_prims::i64_to_f64(nsec) * 1.0e-9;
        ubox_f64(s + ns).cast_unsigned()
    };
    let atime_w = to_ts(st.st_atime.to_posix_i64(), st.st_atime_nsec.to_posix_i64());
    let mtime_w = to_ts(st.st_mtime.to_posix_i64(), st.st_mtime_nsec.to_posix_i64());
    let ctime_w = to_ts(st.st_ctime.to_posix_i64(), st.st_ctime_nsec.to_posix_i64());
    let fields = [
        RuntimeValue::from_i64_wrapping(st.st_dev.to_posix_i64()).raw(),
        RuntimeValue::from_i64_wrapping(st.st_ino.to_posix_i64()).raw(),
        RuntimeValue::from_i64_wrapping(kind_ord).raw(),
        RuntimeValue::from_i64_wrapping(perm).raw(),
        RuntimeValue::from_i64_wrapping(st.st_nlink.to_posix_i64()).raw(),
        RuntimeValue::from_i64_wrapping(st.st_uid.to_posix_i64()).raw(),
        RuntimeValue::from_i64_wrapping(st.st_gid.to_posix_i64()).raw(),
        RuntimeValue::from_i64_wrapping(st.st_rdev.to_posix_i64()).raw(),
        size_word,
        atime_w,
        mtime_w,
        ctime_w,
    ];
    alloc_tuple_or_adt(0, &fields).raw().cast_signed()
}

/// Snapshot state of an open `Unix.dir_handle` stream managed without exposing raw C pointers to GC.
#[cfg(unix)]
#[derive(Debug)]
struct DirHandleEntry {
    /// Ordered directory entry filenames collected at `opendir` time (including `"."` and `".."`).
    names: Vec<Vec<u8>>,
    /// Current read cursor into `names`.
    cursor: usize,
}

/// Returns the process-wide synchronized `Unix.dir_handle` table `(next_id, active_handles)`.
///
/// # Returns
/// Static mutex-guarded directory handle registry.
#[cfg(unix)]
fn dir_handle_table() -> &'static Mutex<(i64, BTreeMap<i64, DirHandleEntry>)> {
    static DIRS: OnceLock<Mutex<(i64, BTreeMap<i64, DirHandleEntry>)>> = OnceLock::new();
    DIRS.get_or_init(|| Mutex::new((1, BTreeMap::new())))
}

/// Executes `caml_unix_opendir`, reading POSIX directory entries via `libc::opendir`/`readdir`.
///
/// # Arguments
/// * `params` - `[dir_path_str]`.
///
/// # Returns
/// Tagged integer `Unix.dir_handle`.
#[cfg(unix)]
fn exec_unix_opendir(params: &[i64]) -> i64 {
    let (c_path, path_s) = ucstr_arg(params, 0, "opendir");
    // SAFETY: `c_path` is a valid NUL-terminated directory path.
    let dir_ptr = unsafe { libc::opendir(c_path.as_ptr()) };
    require_nonnull_void(dir_ptr.cast::<c_void>(), "opendir", &path_s);
    let mut names = Vec::new();
    loop {
        // SAFETY: `dir_ptr` is a valid open `DIR*` stream owned exclusively by this call.
        let ent = unsafe { libc::readdir(dir_ptr) };
        if ent.is_null() {
            break;
        }
        // SAFETY: `(*ent).d_name` is a NUL-terminated C filename inside `dirent`.
        let name_ptr = unsafe { (&raw const (*ent).d_name).cast::<c_char>() };
        // SAFETY: `name_ptr` points to a valid NUL-terminated C string.
        let bytes = unsafe { CStr::from_ptr(name_ptr) }.to_bytes().to_vec();
        names.push(bytes);
    }
    // SAFETY: Closing `dir_ptr` immediately after snapshotting entries so no OS FD can leak.
    let _ = unsafe { libc::closedir(dir_ptr) };
    let mut guard = dir_handle_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = guard.0;
    guard.0 = guard.0.saturating_add(1);
    guard.1.insert(id, DirHandleEntry { names, cursor: 0 });
    drop(guard);
    tag_int(id)
}

/// Dispatches `stat`, path manipulation, permission, `dup`, `fcntl`, `dir`, `pipe`, `lockf`, and `mmap` primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
fn dispatch_unix_fs_and_desc(prim: &str, params: &[i64]) -> Option<i64> {
    if prim == "caml_unix_has_symlink" {
        return Some(RuntimeValue::from_bool(cfg!(unix)).raw().cast_signed());
    }
    #[cfg(not(unix))]
    {
        let _ = (prim, params);
        None
    }
    #[cfg(unix)]
    match prim {
        "caml_unix_stat" | "caml_unix_stat_64" | "caml_unix_lstat" | "caml_unix_lstat_64" => {
            let is_lstat = prim.starts_with("caml_unix_lstat");
            let sname = if is_lstat { "lstat" } else { "stat" };
            let (c_path, path_s) = ucstr_arg(params, 0, sname);
            // SAFETY: `libc::stat` is a plain-old-data C struct safe to zero-initialize.
            let mut st: libc::stat = unsafe { core::mem::zeroed() };
            // SAFETY: `c_path` and `&mut st` are valid pointers.
            let rc = if is_lstat {
                unsafe { libc::lstat(c_path.as_ptr(), &raw mut st) }
            } else {
                unsafe { libc::stat(c_path.as_ptr(), &raw mut st) }
            };
            require_posix_ok(rc, sname, &path_s);
            Some(build_unix_stats_record(&st, prim.ends_with("_64")))
        }
        "caml_unix_fstat" | "caml_unix_fstat_64" => {
            let fd = ui32(params, 0);
            // SAFETY: `libc::stat` is a plain-old-data C struct safe to zero-initialize.
            let mut st: libc::stat = unsafe { core::mem::zeroed() };
            // SAFETY: `fstat` writes into `st` for valid `fd`.
            let rc = unsafe { libc::fstat(fd, &raw mut st) };
            require_posix_ok(rc, "fstat", "");
            Some(build_unix_stats_record(&st, prim.ends_with("_64")))
        }
        "caml_unix_unlink" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "unlink");
            // SAFETY: `c_path` is a valid NUL-terminated path.
            require_posix_ok(unsafe { libc::unlink(c_path.as_ptr()) }, "unlink", &path_s);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_rename" => {
            let (c_src, src_s) = ucstr_arg(params, 0, "rename");
            let (c_dst, _) = ucstr_arg(params, 1, "rename");
            // SAFETY: `c_src` and `c_dst` are valid NUL-terminated paths.
            require_posix_ok(
                unsafe { libc::rename(c_src.as_ptr(), c_dst.as_ptr()) },
                "rename",
                &src_s,
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => dispatch_unix_links_and_realpath(prim, params)
            .or_else(|| dispatch_unix_perm_dup_dir_mmap(prim, params)),
    }
}

/// Dispatches `link`, `symlink`, `readlink`, and `realpath` filesystem link primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
#[cfg(unix)]
fn dispatch_unix_links_and_realpath(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_unix_link" => {
            let follow = decode_bool_option(urv(params, 0), false);
            let (c_src, src_s) = ucstr_arg(params, 1, "link");
            let (c_dst, _) = ucstr_arg(params, 2, "link");
            let at_flags = if follow { libc::AT_SYMLINK_FOLLOW } else { 0 };
            // SAFETY: `c_src` and `c_dst` are valid NUL-terminated paths for `linkat`.
            let rc = unsafe {
                libc::linkat(
                    libc::AT_FDCWD,
                    c_src.as_ptr(),
                    libc::AT_FDCWD,
                    c_dst.as_ptr(),
                    at_flags,
                )
            };
            require_posix_ok(rc, "link", &src_s);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_symlink" => {
            let (c_tgt, tgt_s) = ucstr_arg(params, 1, "symlink");
            let (c_lnk, _) = ucstr_arg(params, 2, "symlink");
            // SAFETY: `c_tgt` and `c_lnk` are valid NUL-terminated paths.
            require_posix_ok(
                unsafe { libc::symlink(c_tgt.as_ptr(), c_lnk.as_ptr()) },
                "symlink",
                &tgt_s,
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_readlink" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "readlink");
            let mut buf = vec![0_u8; 4096];
            // SAFETY: `buf` has `4096` writable bytes.
            let n = unsafe {
                libc::readlink(
                    c_path.as_ptr(),
                    buf.as_mut_ptr().cast::<c_char>(),
                    buf.len(),
                )
            };
            let len = usize::try_from(require_posix_nonneg(
                i64::try_from(n).unwrap_or(-1),
                "readlink",
                &path_s,
            ))
            .unwrap_or(0);
            Some(
                alloc_str_rv(buf.get(..len).unwrap_or_default())
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_unix_realpath" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "realpath");
            // SAFETY: `realpath(c_path, NULL)` allocates a NUL-terminated buffer with `malloc` on success.
            let resolved = unsafe { libc::realpath(c_path.as_ptr(), ptr::null_mut()) };
            require_nonnull_void(resolved.cast::<c_void>(), "realpath", &path_s);
            // SAFETY: `resolved` is non-null and NUL-terminated; freed immediately after copying.
            let bytes = unsafe { CStr::from_ptr(resolved) }.to_bytes().to_vec();
            // SAFETY: `resolved` was allocated by `libc::realpath` via `malloc`.
            unsafe { libc::free(resolved.cast::<c_void>()) };
            Some(alloc_str_rv(&bytes).raw().cast_signed())
        }
        _ => None,
    }
}

/// Dispatches permissions, `dup`/`fcntl`, directories, `pipe`/`mkfifo`, `lockf`, and `map_file` primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
#[cfg(unix)]
fn dispatch_unix_perm_dup_dir_mmap(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_unix_chmod" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "chmod");
            let mode = libc::mode_t::try_from(ui64(params, 1) & 0o7777).unwrap_or(0);
            // SAFETY: `c_path` is a valid NUL-terminated path.
            require_posix_ok(
                unsafe { libc::chmod(c_path.as_ptr(), mode) },
                "chmod",
                &path_s,
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_fchmod" => {
            let fd = ui32(params, 0);
            let mode = libc::mode_t::try_from(ui64(params, 1) & 0o7777).unwrap_or(0);
            // SAFETY: `fchmod` is safe for any `(fd, mode)`.
            require_posix_ok(unsafe { libc::fchmod(fd, mode) }, "fchmod", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_chown" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "chown");
            let uid = ui32(params, 1).cast_unsigned();
            let gid = ui32(params, 2).cast_unsigned();
            // SAFETY: `c_path` is a valid NUL-terminated path (`-1` maps to `u32::MAX` = unchanged in POSIX `chown`).
            require_posix_ok(
                unsafe { libc::chown(c_path.as_ptr(), uid, gid) },
                "chown",
                &path_s,
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_fchown" => {
            let fd = ui32(params, 0);
            let uid = ui32(params, 1).cast_unsigned();
            let gid = ui32(params, 2).cast_unsigned();
            // SAFETY: `fchown` is safe for any `(fd, uid, gid)`.
            require_posix_ok(unsafe { libc::fchown(fd, uid, gid) }, "fchown", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_umask" => {
            let mask = libc::mode_t::try_from(ui64(params, 0) & 0o777).unwrap_or(0);
            // SAFETY: `umask` always succeeds and returns the previous process creation mask.
            let prev = unsafe { libc::umask(mask) };
            Some(tag_int(prev.to_posix_i64()))
        }
        "caml_unix_access" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "access");
            let mut mode = libc::F_OK;
            for ord in decode_int_list(urv(params, 1)) {
                if let Some(&bit) = usize::try_from(ord)
                    .ok()
                    .and_then(|u| ACCESS_PERM_TABLE.get(u))
                {
                    mode |= bit;
                }
            }
            // SAFETY: `c_path` is a valid NUL-terminated path.
            require_posix_ok(
                unsafe { libc::access(c_path.as_ptr(), mode) },
                "access",
                &path_s,
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_dup" => {
            let cloexec = decode_bool_option(urv(params, 0), true);
            let fd = ui32(params, 1);
            let cmd = if cloexec {
                libc::F_DUPFD_CLOEXEC
            } else {
                libc::F_DUPFD
            };
            // SAFETY: `fcntl(fd, cmd, 0)` duplicates `fd` atomically with or without `FD_CLOEXEC`.
            let new_fd =
                require_posix_nonneg(i64::from(unsafe { libc::fcntl(fd, cmd, 0) }), "dup", "");
            Some(tag_int(new_fd))
        }
        "caml_unix_dup2" => {
            let cloexec = decode_bool_option(urv(params, 0), true);
            let src = ui32(params, 1);
            let dst = ui32(params, 2);
            // SAFETY: `dup2(src, dst)` duplicates `src` onto `dst`.
            let _ = require_posix_nonneg(i64::from(unsafe { libc::dup2(src, dst) }), "dup2", "");
            set_fd_cloexec(dst, cloexec, "dup2");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_set_nonblock" => {
            set_fd_nonblock(ui32(params, 0), true, "set_nonblock");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_clear_nonblock" => {
            set_fd_nonblock(ui32(params, 0), false, "clear_nonblock");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_set_close_on_exec" => {
            set_fd_cloexec(ui32(params, 0), true, "set_close_on_exec");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_clear_close_on_exec" => {
            set_fd_cloexec(ui32(params, 0), false, "clear_close_on_exec");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => dispatch_unix_dir_pipe_lock_mmap(prim, params),
    }
}

/// Dispatches `mkdir`, `rmdir`, `chdir`, `getcwd`, `opendir`..`closedir`, `pipe`, `mkfifo`, `lockf`, and `map_file`.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
#[cfg(unix)]
fn dispatch_unix_dir_pipe_lock_mmap(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_unix_mkdir" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "mkdir");
            let mode = libc::mode_t::try_from(ui64(params, 1) & 0o7777).unwrap_or(0o777);
            // SAFETY: `c_path` is a valid NUL-terminated path.
            require_posix_ok(
                unsafe { libc::mkdir(c_path.as_ptr(), mode) },
                "mkdir",
                &path_s,
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_rmdir" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "rmdir");
            // SAFETY: `c_path` is a valid NUL-terminated path.
            require_posix_ok(unsafe { libc::rmdir(c_path.as_ptr()) }, "rmdir", &path_s);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_chdir" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "chdir");
            // SAFETY: `c_path` is a valid NUL-terminated path.
            require_posix_ok(unsafe { libc::chdir(c_path.as_ptr()) }, "chdir", &path_s);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_getcwd" => {
            let mut buf = vec![0_u8; 4096];
            // SAFETY: `buf` provides `4096` writable bytes to POSIX `getcwd`.
            let ptr = unsafe { libc::getcwd(buf.as_mut_ptr().cast::<c_char>(), buf.len()) };
            require_nonnull_void(ptr.cast::<c_void>(), "getcwd", "");
            // SAFETY: Non-null `ptr` points to a NUL-terminated path inside `buf`.
            let bytes = unsafe { CStr::from_ptr(ptr) }.to_bytes().to_vec();
            Some(alloc_str_rv(&bytes).raw().cast_signed())
        }
        "caml_unix_opendir" => Some(exec_unix_opendir(params)),
        "caml_unix_readdir" => Some(exec_unix_readdir(ui64(params, 0))),
        "caml_unix_rewinddir" => {
            let hid = ui64(params, 0);
            let ok = dir_handle_table()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .1
                .get_mut(&hid)
                .map(|e| e.cursor = 0)
                .is_some();
            if !ok {
                raise_unix_ordinal(3, "rewinddir", "");
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_closedir" => {
            let hid = ui64(params, 0);
            let removed = dir_handle_table()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .1
                .remove(&hid)
                .is_some();
            if !removed {
                raise_unix_ordinal(3, "closedir", "");
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_pipe" => {
            let cloexec = decode_bool_option(urv(params, 0), true);
            let mut fds = [0_i32; 2];
            // SAFETY: `fds` is a valid 2-element `c_int` array for `libc::pipe`.
            require_posix_ok(unsafe { libc::pipe(fds.as_mut_ptr()) }, "pipe", "");
            let [r_fd, w_fd] = fds;
            if cloexec {
                set_fd_cloexec(r_fd, true, "pipe");
                set_fd_cloexec(w_fd, true, "pipe");
            }
            let pair = alloc_tuple_or_adt(
                0,
                &[
                    RuntimeValue::from_i64_wrapping(i64::from(r_fd)).raw(),
                    RuntimeValue::from_i64_wrapping(i64::from(w_fd)).raw(),
                ],
            );
            Some(pair.raw().cast_signed())
        }
        "caml_unix_mkfifo" => {
            let (c_path, path_s) = ucstr_arg(params, 0, "mkfifo");
            let mode = libc::mode_t::try_from(ui64(params, 1) & 0o7777).unwrap_or(0o666);
            // SAFETY: `c_path` is a valid NUL-terminated path.
            require_posix_ok(
                unsafe { libc::mkfifo(c_path.as_ptr(), mode) },
                "mkfifo",
                &path_s,
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_lockf" => Some(exec_unix_lockf(params)),
        "caml_unix_map_file" | "caml_unix_map_file_bytecode" => Some(exec_unix_map_file(params)),
        _ => None,
    }
}

/// Reads the next filename from `Unix.dir_handle` `hid`, raising `End_of_file` at stream end or `EBADF` if closed.
///
/// # Arguments
/// * `hid` - Directory handle ID.
///
/// # Returns
/// Allocated `String_tag` word.
#[cfg(unix)]
fn exec_unix_readdir(hid: i64) -> i64 {
    /// Result of advancing a [`DirHandleEntry`] cursor under [`dir_handle_table`].
    enum Step {
        /// Next directory entry filename bytes.
        Entry(Vec<u8>),
        /// End of directory stream reached.
        Eof,
        /// Handle `hid` was closed or unknown.
        BadFd,
    }
    let step = {
        let mut guard = dir_handle_table()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(ent) = guard.1.get_mut(&hid) {
            if let Some(name) = ent.names.get(ent.cursor).cloned() {
                ent.cursor = ent.cursor.saturating_add(1);
                Step::Entry(name)
            } else {
                Step::Eof
            }
        } else {
            Step::BadFd
        }
    };
    match step {
        Step::Entry(bytes) => alloc_str_rv(&bytes).raw().cast_signed(),
        Step::Eof => {
            let pkt = alloc_exn_packet_named("End_of_file", &[]);
            // SAFETY: Raising `End_of_file` across active trap with mutex dropped.
            unsafe { raise_raw_bucket_noreturn(pkt.raw()) }
        }
        Step::BadFd => raise_unix_ordinal(3, "readdir", ""),
    }
}

/// Executes POSIX byte-range advisory locking (`caml_unix_lockf`).
///
/// # Arguments
/// * `params` - `[fd, lock_cmd, size]`.
///
/// # Returns
/// `Val_unit` bits.
#[cfg(unix)]
fn exec_unix_lockf(params: &[i64]) -> i64 {
    let fd = ui32(params, 0);
    let cmd_ord = ui64(params, 1);
    let size = ui64(params, 2);
    // SAFETY: `libc::flock` is a plain-old-data C struct safe to zero-initialize.
    let mut fl: libc::flock = unsafe { core::mem::zeroed() };
    fl.l_whence = libc::SEEK_CUR.try_into().unwrap_or(1);
    if size < 0 {
        fl.l_start = size;
        fl.l_len = 0_i64.saturating_sub(size);
    } else {
        fl.l_start = 0;
        fl.l_len = size;
    }
    let (fcntl_cmd, lock_ty) = match cmd_ord {
        0 => (libc::F_SETLK, libc::F_UNLCK),
        1 => (libc::F_SETLKW, libc::F_WRLCK),
        2 => (libc::F_SETLK, libc::F_WRLCK),
        3 => (libc::F_GETLK, libc::F_WRLCK),
        4 => (libc::F_SETLKW, libc::F_RDLCK),
        _ => (libc::F_SETLK, libc::F_RDLCK),
    };
    #[cfg(target_os = "linux")]
    let lock_short = i16::try_from(lock_ty).unwrap_or(0);
    #[cfg(not(target_os = "linux"))]
    let lock_short = lock_ty;
    fl.l_type = lock_short;
    // SAFETY: Releasing runtime system around potentially blocking `F_SETLKW` `fcntl`.
    unsafe { super::caml_release_runtime_system() };
    let rc = unsafe { libc::fcntl(fd, fcntl_cmd, &raw mut fl) };
    unsafe { super::caml_acquire_runtime_system() };
    require_posix_ok(rc, "lockf", "");
    #[cfg(target_os = "linux")]
    let unlck_short = i16::try_from(libc::F_UNLCK).unwrap_or(0);
    #[cfg(not(target_os = "linux"))]
    let unlck_short = libc::F_UNLCK;
    if cmd_ord == 3 && fl.l_type != unlck_short {
        raise_unix_ordinal(1, "lockf", "");
    }
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Memory-maps an open file into a `Bigarray.Genarray.t` (`caml_unix_map_file` / `caml_unix_map_file_bytecode`).
///
/// # Arguments
/// * `params` - `[fd, pos_int64, kind, layout, shared_bool, dims_int_array]`.
///
/// # Returns
/// Allocated `Bigarray` `Custom_tag` bits.
#[cfg(unix)]
fn exec_unix_map_file(params: &[i64]) -> i64 {
    use super::bigarray::{
        CAML_BA_KIND_MASK, CAML_BA_LAYOUT_MASK, CAML_BA_MANAGED, CAML_BA_MAPPED_FILE,
        alloc_bigarray_checked, checked_bigarray_bytes,
    };
    let fd = ui32(params, 0);
    let pos = uboxed_i64(params, 1);
    let kind = ui64(params, 2) & CAML_BA_KIND_MASK;
    let layout = ui64(params, 3) & CAML_BA_LAYOUT_MASK;
    let shared = urv(params, 4) != RuntimeValue::FALSE;
    let dims_rv = urv(params, 5);
    // SAFETY: `dims_rv` is a live OCaml `int array` validated by `Unix.map_file`.
    let d_hdr = or_raise_invalid_arg(unsafe { dims_rv.read_header() });
    let nd = usize::try_from(d_hdr.wosize_words).unwrap_or(0);
    let mut dims = Vec::with_capacity(nd);
    for i in 0..nd {
        // SAFETY: `i < nd`.
        let v = or_raise_invalid_arg(unsafe { dims_rv.read_field(i) });
        dims.push(v.to_int63().map_or(0, OcamlInt63::raw));
    }
    let byte_size = or_raise_invalid_arg(checked_bigarray_bytes(kind | layout, &dims));
    if byte_size == 0 {
        let empty = or_raise_invalid_arg(alloc_bigarray_checked(
            kind | layout | CAML_BA_MANAGED,
            ptr::null_mut(),
            &dims,
        ));
        return empty.raw().cast_signed();
    }
    // SAFETY: `fstat` inspects current file length to grow `shared` mappings when needed.
    let mut st: libc::stat = unsafe { core::mem::zeroed() };
    require_posix_ok(unsafe { libc::fstat(fd, &raw mut st) }, "map_file", "");
    let needed = pos.saturating_add(i64::try_from(byte_size).unwrap_or(0));
    if shared && st.st_size.to_posix_i64() < needed {
        // SAFETY: Extending shared backing file to cover `[pos .. pos + byte_size)`.
        require_posix_ok(unsafe { libc::ftruncate(fd, needed) }, "map_file", "");
    }
    // SAFETY: Querying kernel page size (`>= 4096`).
    let page_sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096);
    let delta = usize::try_from(pos.checked_rem(page_sz).unwrap_or(0)).unwrap_or(0);
    let aligned_off = pos.saturating_sub(i64::try_from(delta).unwrap_or(0));
    let map_len = delta.saturating_add(byte_size);
    let map_flags = if shared {
        libc::MAP_SHARED
    } else {
        libc::MAP_PRIVATE
    };
    // SAFETY: Mapping `map_len` bytes from `fd` at page-aligned offset `aligned_off`.
    let mut base = unsafe {
        libc::mmap(
            ptr::null_mut(),
            map_len,
            libc::PROT_READ | libc::PROT_WRITE,
            map_flags,
            fd,
            aligned_off,
        )
    };
    if base == libc::MAP_FAILED && !shared {
        // SAFETY: Read-only fallback for private mappings on `O_RDONLY` descriptors.
        base = unsafe {
            libc::mmap(
                ptr::null_mut(),
                map_len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                fd,
                aligned_off,
            )
        };
    }
    if base == libc::MAP_FAILED {
        raise_last_os_error("map_file", "");
    }
    // SAFETY: `delta < page_sz <= map_len` within the mapped region `base`.
    let data_ptr = unsafe { base.cast::<u8>().add(delta).cast::<c_void>() };
    let ba = or_raise_invalid_arg(alloc_bigarray_checked(
        kind | layout | CAML_BA_MAPPED_FILE,
        data_ptr,
        &dims,
    ));
    let mapped_words = u64::try_from(map_len.div_ceil(8)).unwrap_or(1).max(1);
    super::memprof::maybe_sample_allocation(
        ba,
        mapped_words,
        super::memprof::MemprofAllocGeneration::SharedMajor,
        super::memprof::MemprofAllocSource::MapFile,
    );
    ba.raw().cast_signed()
}

// ============================================================================
// Processes, signals, UIDs/GIDs, and calendar/CPU time primitives
// ============================================================================

/// Decodes a raw POSIX `waitpid(2)` status word into an OCaml `Unix.process_status` [`RuntimeValue`]
/// (`WEXITED` tag `0`, `WSIGNALED` tag `1`, or `WSTOPPED` tag `2`).
///
/// # Arguments
/// * `status` - Raw `c_int` status populated by `wait`/`waitpid`.
///
/// # Returns
/// Allocated `Unix.process_status` [`RuntimeValue`].
#[cfg(unix)]
#[must_use]
pub fn decode_wait_status_rv(status: i32) -> RuntimeValue {
    if libc::WIFEXITED(status) {
        let code = i64::from(libc::WEXITSTATUS(status));
        alloc_tuple_or_adt(0, &[RuntimeValue::from_i64_wrapping(code).raw()])
    } else if libc::WIFSTOPPED(status) {
        let os_sig = u8::try_from(libc::WSTOPSIG(status)).unwrap_or(1);
        let ocaml_sig = super::signals::rev_convert_signal_number(os_sig);
        alloc_tuple_or_adt(2, &[RuntimeValue::from_i64_wrapping(ocaml_sig).raw()])
    } else {
        let os_sig = u8::try_from(libc::WTERMSIG(status)).unwrap_or(9);
        let ocaml_sig = super::signals::rev_convert_signal_number(os_sig);
        alloc_tuple_or_adt(1, &[RuntimeValue::from_i64_wrapping(ocaml_sig).raw()])
    }
}

/// Decodes an OCaml `string array` into owned `Vec<CString>` and null-terminated `Vec<*const c_char>`.
///
/// # Arguments
/// * `arr_rv` - OCaml `string array` [`RuntimeValue`].
/// * `syscall` - Syscall name for `Unix_error(EINVAL, ...)` on interior NUL bytes.
///
/// # Returns
/// Vector of validated [`CString`] values.
fn decode_cstring_array(arr_rv: RuntimeValue, syscall: &str) -> Vec<CString> {
    if !arr_rv.is_block() {
        return Vec::new();
    }
    // SAFETY: `arr_rv` is a live `Structured(0)` `string array`.
    let hdr = or_raise_invalid_arg(unsafe { arr_rv.read_header() });
    let len = usize::try_from(hdr.wosize_words).unwrap_or(0);
    let mut out = Vec::with_capacity(len);
    for idx in 0..len {
        // SAFETY: `idx < len`.
        let elem = or_raise_invalid_arg(unsafe { arr_rv.read_field(idx) });
        // SAFETY: Each array element is a `String_tag` block.
        let bytes = or_raise_invalid_arg(unsafe { elem.string_bytes() }).to_vec();
        let Ok(cs) = CString::new(bytes) else {
            raise_unix_ordinal(12, syscall, "");
        };
        out.push(cs);
    }
    out
}

/// Collects the current process environment into `Vec<CString>` of `"KEY=VALUE"` entries.
///
/// # Returns
/// Owned `CString` environment vector.
#[cfg(unix)]
fn current_env_cstrings() -> Vec<CString> {
    std::env::vars()
        .filter_map(|(k, v)| CString::new(format!("{k}={v}")).ok())
        .collect()
}

/// Resolves an executable name across `PATH` when `search_path` is enabled and `prog` has no `'/'`.
///
/// # Arguments
/// * `prog` - Program name or path.
/// * `search_path` - Whether to search `PATH` directories (`execvp`/`execvpe`/`create_process`).
///
/// # Returns
/// Resolved filesystem path candidate (`prog` itself if no executable match is found on `PATH`).
#[cfg(unix)]
#[must_use]
fn resolve_prog_in_path(prog: &str, search_path: bool) -> String {
    if !search_path || prog.contains('/') {
        return prog.to_owned();
    }
    let path_var = std::env::var("PATH").unwrap_or_default();
    for dir in path_var.split(':').filter(|d| !d.is_empty()) {
        let candidate = format!("{dir}/{prog}");
        let c_cand = CString::new(candidate.as_bytes()).unwrap_or_default();
        // SAFETY: Checking `X_OK` execute permission on NUL-terminated `c_cand`.
        if unsafe { libc::access(c_cand.as_ptr(), libc::X_OK) } == 0 {
            return candidate;
        }
    }
    prog.to_owned()
}

/// Replaces the current process image via `libc::execve` (`execv`, `execve`, `execvp`, `execvpe`).
///
/// # Arguments
/// * `params` - `[prog, args_arr, optional_env_arr]`.
/// * `has_env` - Whether `params[2]` carries an explicit `string array` environment.
/// * `search_path` - Whether to resolve `prog` across `PATH`.
/// * `syscall` - Syscall name for `Unix_error`.
#[cfg(unix)]
fn exec_replace_process(params: &[i64], has_env: bool, search_path: bool, syscall: &str) -> ! {
    let (_, raw_prog) = ucstr_arg(params, 0, syscall);
    let resolved = resolve_prog_in_path(&raw_prog, search_path);
    let c_prog = CString::new(resolved).unwrap_or_default();
    let arg_cstrs = decode_cstring_array(urv(params, 1), syscall);
    let env_cstrs = if has_env {
        decode_cstring_array(urv(params, 2), syscall)
    } else {
        current_env_cstrings()
    };
    let mut argv_ptrs: Vec<*const c_char> = arg_cstrs.iter().map(|s| s.as_ptr()).collect();
    argv_ptrs.push(ptr::null());
    let mut envp_ptrs: Vec<*const c_char> = env_cstrs.iter().map(|s| s.as_ptr()).collect();
    envp_ptrs.push(ptr::null());
    // SAFETY: `c_prog`, `argv_ptrs`, and `envp_ptrs` are NUL-terminated and live across `execve`.
    let _ = unsafe { libc::execve(c_prog.as_ptr(), argv_ptrs.as_ptr(), envp_ptrs.as_ptr()) };
    raise_last_os_error(syscall, &raw_prog)
}

/// Spawns a child process via `posix_spawnp` wiring `(fd_in, fd_out, fd_err)` onto `(0, 1, 2)`.
///
/// # Arguments
/// * `params` - `[prog, args, (env), fd_in, fd_out, fd_err]`.
/// * `has_env` - `true` for `create_process_env`, `false` for `create_process`.
///
/// # Returns
/// Tagged child PID.
#[cfg(unix)]
fn exec_unix_create_process(params: &[i64], has_env: bool) -> i64 {
    let syscall = if has_env {
        "create_process_env"
    } else {
        "create_process"
    };
    let (_, prog_s) = ucstr_arg(params, 0, syscall);
    let resolved = resolve_prog_in_path(&prog_s, true);
    let c_prog = CString::new(resolved).unwrap_or_default();
    let arg_cstrs = decode_cstring_array(urv(params, 1), syscall);
    let env_cstrs = if has_env {
        decode_cstring_array(urv(params, 2), syscall)
    } else {
        current_env_cstrings()
    };
    let fd_base = if has_env { 3_usize } else { 2_usize };
    let std_fds = [
        ui32(params, fd_base),
        ui32(params, fd_base.saturating_add(1)),
        ui32(params, fd_base.saturating_add(2)),
    ];
    // Duplicate target descriptors above 2 with `FD_CLOEXEC` so cross-wired `(1, 0, 2)` redirections never clobber.
    let mut safe_fds = [0_i32; 3];
    for (slot, &src_fd) in safe_fds.iter_mut().zip(std_fds.iter()) {
        // SAFETY: `fcntl(src_fd, F_DUPFD_CLOEXEC, 3)` allocates a temporary descriptor `>= 3`.
        let duped = unsafe { libc::fcntl(src_fd, libc::F_DUPFD_CLOEXEC, 3) };
        if duped < 0 {
            let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(9);
            for &opened in &safe_fds {
                if opened >= 3 {
                    // SAFETY: Cleaning up earlier temporary descriptors before raising.
                    let _ = unsafe { libc::close(opened) };
                }
            }
            raise_unix_errno(errno, syscall, &prog_s);
        }
        *slot = duped;
    }
    let mut argv_ptrs: Vec<*mut c_char> = arg_cstrs.iter().map(|s| s.as_ptr().cast_mut()).collect();
    argv_ptrs.push(ptr::null_mut());
    let mut envp_ptrs: Vec<*mut c_char> = env_cstrs.iter().map(|s| s.as_ptr().cast_mut()).collect();
    envp_ptrs.push(ptr::null_mut());

    // SAFETY: Initializing, populating, using, and destroying `posix_spawn_file_actions_t`.
    let (spawn_rc, child_pid) = unsafe {
        let mut actions: libc::posix_spawn_file_actions_t = core::mem::zeroed();
        let _ = libc::posix_spawn_file_actions_init(&raw mut actions);
        let [s0, s1, s2] = safe_fds;
        let _ = libc::posix_spawn_file_actions_adddup2(&raw mut actions, s0, 0);
        let _ = libc::posix_spawn_file_actions_adddup2(&raw mut actions, s1, 1);
        let _ = libc::posix_spawn_file_actions_adddup2(&raw mut actions, s2, 2);
        let mut pid: libc::pid_t = 0;
        let rc = libc::posix_spawn(
            &raw mut pid,
            c_prog.as_ptr(),
            &raw const actions,
            ptr::null(),
            argv_ptrs.as_ptr(),
            envp_ptrs.as_ptr(),
        );
        let _ = libc::posix_spawn_file_actions_destroy(&raw mut actions);
        for tmp_fd in safe_fds {
            let _ = libc::close(tmp_fd);
        }
        (rc, pid)
    };
    if spawn_rc != 0 {
        raise_unix_errno(spawn_rc, syscall, &prog_s);
    }
    tag_int(i64::from(child_pid))
}

/// Converts a `libc::tm` struct into an OCaml 9-field `Unix.tm` record [`RuntimeValue`].
///
/// # Arguments
/// * `tm` - Populated C `tm` calendar breakdown.
///
/// # Returns
/// Allocated `Unix.tm` [`RuntimeValue`].
#[cfg(unix)]
fn build_ocaml_tm_record(tm: &libc::tm) -> RuntimeValue {
    let fields = [
        RuntimeValue::from_i64_wrapping(i64::from(tm.tm_sec)).raw(),
        RuntimeValue::from_i64_wrapping(i64::from(tm.tm_min)).raw(),
        RuntimeValue::from_i64_wrapping(i64::from(tm.tm_hour)).raw(),
        RuntimeValue::from_i64_wrapping(i64::from(tm.tm_mday)).raw(),
        RuntimeValue::from_i64_wrapping(i64::from(tm.tm_mon)).raw(),
        RuntimeValue::from_i64_wrapping(i64::from(tm.tm_year)).raw(),
        RuntimeValue::from_i64_wrapping(i64::from(tm.tm_wday)).raw(),
        RuntimeValue::from_i64_wrapping(i64::from(tm.tm_yday)).raw(),
        RuntimeValue::from_bool(tm.tm_isdst > 0).raw(),
    ];
    alloc_tuple_or_adt(0, &fields)
}

/// Dispatches process, UID/GID, signal, and calendar/CPU time `caml_unix_*` primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
fn dispatch_unix_proc_and_time(prim: &str, params: &[i64]) -> Option<i64> {
    if prim == "caml_unix_exit" {
        let code_rv = RuntimeValue::from_i64_wrapping(ui64(params, 0));
        let pkt = alloc_exn_packet_named("__olang_sys_exit", &[code_rv.raw()]);
        // SAFETY: Unwinding `__olang_sys_exit` without running `Stdlib.do_at_exit`.
        unsafe { raise_raw_bucket_noreturn(pkt.raw()) }
    }
    if prim == "caml_unix_sleep" {
        let secs = uf64(params, 0);
        if secs > 0.0 && secs.is_finite() {
            let dur = Duration::from_secs_f64(secs);
            // SAFETY: Releasing runtime system across sleep so GC proceeds unimpeded.
            unsafe { super::caml_release_runtime_system() };
            std::thread::sleep(dur);
            unsafe { super::caml_acquire_runtime_system() };
        }
        return Some(RuntimeValue::UNIT.raw().cast_signed());
    }
    if prim == "caml_unix_time" {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        return Some(ubox_f64(super::memprof::u64_to_f64(secs).floor()));
    }
    #[cfg(not(unix))]
    {
        let _ = (prim, params);
        None
    }
    #[cfg(unix)]
    match prim {
        "caml_unix_getpid" => {
            // SAFETY: `getpid` is always safe and infallible.
            Some(tag_int(i64::from(unsafe { libc::getpid() })))
        }
        "caml_unix_getppid" => {
            // SAFETY: `getppid` is always safe and infallible.
            Some(tag_int(i64::from(unsafe { libc::getppid() })))
        }
        "caml_unix_getuid" => {
            // SAFETY: `getuid` is always safe and infallible.
            Some(tag_int(i64::from(unsafe { libc::getuid() })))
        }
        "caml_unix_geteuid" => {
            // SAFETY: `geteuid` is always safe and infallible.
            Some(tag_int(i64::from(unsafe { libc::geteuid() })))
        }
        "caml_unix_getgid" => {
            // SAFETY: `getgid` is always safe and infallible.
            Some(tag_int(i64::from(unsafe { libc::getgid() })))
        }
        "caml_unix_getegid" => {
            // SAFETY: `getegid` is always safe and infallible.
            Some(tag_int(i64::from(unsafe { libc::getegid() })))
        }
        "caml_unix_nice" => {
            let inc = ui32(params, 0);
            // SAFETY: Calling POSIX `nice(2)`.
            let res = unsafe { libc::nice(inc) };
            Some(tag_int(i64::from(res)))
        }
        "caml_unix_fork" => {
            // SAFETY: `fork(2)` duplicates the calling single-domain process.
            let pid = require_posix_nonneg(i64::from(unsafe { libc::fork() }), "fork", "");
            Some(tag_int(pid))
        }
        "caml_unix_wait" => Some(exec_unix_waitpid(0, -1, "wait")),
        "caml_unix_waitpid" => {
            let mut flags = 0_i32;
            for ord in decode_int_list(urv(params, 0)) {
                if ord == 0 {
                    flags |= libc::WNOHANG;
                } else if ord == 1 {
                    flags |= libc::WUNTRACED;
                }
            }
            Some(exec_unix_waitpid(flags, ui32(params, 1), "waitpid"))
        }
        "caml_unix_execv" => exec_replace_process(params, false, false, "execv"),
        "caml_unix_execve" => exec_replace_process(params, true, false, "execve"),
        "caml_unix_execvp" => exec_replace_process(params, false, true, "execvp"),
        "caml_unix_execvpe" => exec_replace_process(params, true, true, "execvpe"),
        "caml_unix_create_process" => Some(exec_unix_create_process(params, false)),
        "caml_unix_create_process_bc" | "caml_unix_create_process_native" => {
            Some(exec_unix_create_process(params, true))
        }
        _ => dispatch_unix_signals_and_calendar(prim, params),
    }
}

/// Executes `waitpid(pid, &mut status, flags)` releasing the runtime system while waiting.
///
/// # Arguments
/// * `flags` - Bitwise OR of `WNOHANG` / `WUNTRACED`.
/// * `pid` - Target child PID (`-1` for any child).
/// * `syscall` - `"wait"` or `"waitpid"`.
///
/// # Returns
/// Pair `(pid, process_status)` `RuntimeValue` bits.
#[cfg(unix)]
fn exec_unix_waitpid(flags: i32, pid: i32, syscall: &str) -> i64 {
    let mut status = 0_i32;
    // SAFETY: Releasing runtime lock across blocking `waitpid(2)`.
    unsafe { super::caml_release_runtime_system() };
    let got_pid = unsafe { libc::waitpid(pid, &raw mut status, flags) };
    unsafe { super::caml_acquire_runtime_system() };
    let valid_pid = require_posix_nonneg(i64::from(got_pid), syscall, "");
    let st_rv = if valid_pid == 0 {
        alloc_tuple_or_adt(0, &[RuntimeValue::from_i64_wrapping(0).raw()])
    } else {
        decode_wait_status_rv(status)
    };
    alloc_tuple_or_adt(
        0,
        &[
            RuntimeValue::from_i64_wrapping(valid_pid).raw(),
            st_rv.raw(),
        ],
    )
    .raw()
    .cast_signed()
}

/// Dispatches POSIX signal control (`kill`, `sigprocmask`, `sigpending`, `pause`) and calendar/CPU time (`gmtime`, `localtime`, `mktime`, `times`).
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
#[cfg(unix)]
fn dispatch_unix_signals_and_calendar(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_unix_kill" => {
            let pid = ui32(params, 0);
            let raw_sig = ui64(params, 1);
            let os_sig = if raw_sig == 0 {
                0_i32
            } else if let Some(s) = super::signals::convert_ocaml_signal_number(raw_sig) {
                i32::from(s)
            } else {
                raise_unix_ordinal(12, "kill", "");
            };
            // SAFETY: `libc::kill` is safe for any `(pid, os_sig)`.
            require_posix_ok(unsafe { libc::kill(pid, os_sig) }, "kill", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_sigprocmask" => Some(exec_unix_sigprocmask(params)),
        "caml_unix_sigpending" => Some(exec_unix_sigpending()),
        "caml_unix_pause" => {
            // SAFETY: Releasing runtime system while `pause(2)` awaits signal delivery.
            unsafe { super::caml_release_runtime_system() };
            let _ = unsafe { libc::pause() };
            unsafe { super::caml_acquire_runtime_system() };
            raise_last_os_error("pause", "")
        }
        "caml_unix_gmtime" | "caml_unix_localtime" => {
            let secs = super::numeric_prims::f64_trunc_to_i64(uf64(params, 0));
            let t_val: libc::time_t = secs;
            // SAFETY: `libc::tm` is a plain-old-data C struct safe to zero-initialize.
            let mut tm: libc::tm = unsafe { core::mem::zeroed() };
            let sname = if prim == "caml_unix_gmtime" {
                "gmtime"
            } else {
                "localtime"
            };
            // SAFETY: Thread-safe `gmtime_r`/`localtime_r` writes into stack `tm`.
            let out_ptr = if prim == "caml_unix_gmtime" {
                unsafe { libc::gmtime_r(&raw const t_val, &raw mut tm) }
            } else {
                unsafe { libc::localtime_r(&raw const t_val, &raw mut tm) }
            };
            require_nonnull_void(out_ptr.cast::<c_void>(), sname, "");
            Some(build_ocaml_tm_record(&tm).raw().cast_signed())
        }
        "caml_unix_mktime" => Some(exec_unix_mktime(urv(params, 0))),
        "caml_unix_times" => Some(exec_unix_times()),
        _ => None,
    }
}

/// Updates the calling thread's signal mask (`caml_unix_sigprocmask`) and returns the old blocked signal list.
///
/// # Arguments
/// * `params` - `[sigprocmask_cmd, sig_int_list]`.
///
/// # Returns
/// OCaml `int list` of previously blocked signals.
#[cfg(unix)]
fn exec_unix_sigprocmask(params: &[i64]) -> i64 {
    let how = match ui64(params, 0) {
        0 => libc::SIG_SETMASK,
        1 => libc::SIG_BLOCK,
        _ => libc::SIG_UNBLOCK,
    };
    // SAFETY: Initializing `sigset_t` masks via `sigemptyset`.
    let mut new_set: libc::sigset_t = unsafe { core::mem::zeroed() };
    let mut old_set: libc::sigset_t = unsafe { core::mem::zeroed() };
    unsafe {
        let _ = libc::sigemptyset(&raw mut new_set);
        let _ = libc::sigemptyset(&raw mut old_set);
    }
    for sig_val in decode_int_list(urv(params, 1)) {
        if let Some(os_sig) = super::signals::convert_ocaml_signal_number(sig_val) {
            // SAFETY: `os_sig` is in `1..=63`.
            unsafe {
                let _ = libc::sigaddset(&raw mut new_set, i32::from(os_sig));
            }
        }
    }
    // SAFETY: Applying thread signal mask via `pthread_sigmask`.
    let rc = unsafe { libc::pthread_sigmask(how, &raw const new_set, &raw mut old_set) };
    require_posix_ok(0_i32.saturating_sub(rc), "sigprocmask", "");
    sigset_to_ocaml_list(&old_set)
}

/// Queries pending blocked signals (`caml_unix_sigpending`).
///
/// # Returns
/// OCaml `int list` of pending signals.
#[cfg(unix)]
fn exec_unix_sigpending() -> i64 {
    // SAFETY: Zero-initializing `sigset_t` and calling `sigpending`.
    let mut set: libc::sigset_t = unsafe { core::mem::zeroed() };
    unsafe {
        let _ = libc::sigemptyset(&raw mut set);
    }
    require_posix_ok(unsafe { libc::sigpending(&raw mut set) }, "sigpending", "");
    sigset_to_ocaml_list(&set)
}

/// Converts a populated `libc::sigset_t` into an OCaml `int list` of `Sys.sig*` numbers.
///
/// # Arguments
/// * `set` - Borrowed POSIX signal set.
///
/// # Returns
/// Head `RuntimeValue` bits of the signal list.
#[cfg(unix)]
fn sigset_to_ocaml_list(set: &libc::sigset_t) -> i64 {
    let mut items = Vec::new();
    for os_sig in 1_u8..32_u8 {
        // SAFETY: `sigismember` inspects `os_sig` (`1..31`) inside initialized `set`.
        if unsafe { libc::sigismember(ptr::from_ref(set), i32::from(os_sig)) } == 1 {
            let ocaml_sig = super::signals::rev_convert_signal_number(os_sig);
            items.push(RuntimeValue::from_i64_wrapping(ocaml_sig).raw());
        }
    }
    build_ocaml_list(&items).raw().cast_signed()
}

/// Normalizes an OCaml `Unix.tm` record via `libc::mktime` (`caml_unix_mktime`).
///
/// # Arguments
/// * `tm_rv` - 9-field OCaml `Unix.tm` record [`RuntimeValue`].
///
/// # Returns
/// Pair `(epoch_float, normalized_tm)` `RuntimeValue` bits.
#[cfg(unix)]
fn exec_unix_mktime(tm_rv: RuntimeValue) -> i64 {
    let read_i32 = |idx: usize| -> i32 {
        // SAFETY: `tm_rv` is a 9-field `Structured(0)` record.
        let rv = or_raise_invalid_arg(unsafe { tm_rv.read_field(idx) });
        i32::try_from(rv.to_int63().map_or(0, OcamlInt63::raw)).unwrap_or(0)
    };
    // SAFETY: `libc::tm` is a plain-old-data C struct safe to zero-initialize.
    let mut tm: libc::tm = unsafe { core::mem::zeroed() };
    tm.tm_sec = read_i32(0);
    tm.tm_min = read_i32(1);
    tm.tm_hour = read_i32(2);
    tm.tm_mday = read_i32(3);
    tm.tm_mon = read_i32(4);
    tm.tm_year = read_i32(5);
    tm.tm_wday = -1;
    tm.tm_yday = read_i32(7);
    // SAFETY: Field 8 holds `tm_isdst : bool`.
    let dst_rv = or_raise_invalid_arg(unsafe { tm_rv.read_field(8) });
    tm.tm_isdst = i32::from(dst_rv != RuntimeValue::FALSE);
    // SAFETY: `mktime` normalizes `tm` (setting `tm_wday` in `0..=6` on success, leaving `-1` on failure).
    let epoch = unsafe { libc::mktime(&raw mut tm) };
    require_posix_ok(tm.tm_wday, "mktime", "");
    let f_bits = ubox_f64(super::numeric_prims::i64_to_f64(epoch)).cast_unsigned();
    let norm_tm = build_ocaml_tm_record(&tm);
    alloc_tuple_or_adt(0, &[f_bits, norm_tm.raw()])
        .raw()
        .cast_signed()
}

/// Queries process and child CPU accounting times (`caml_unix_times`) into a flat 4-element `Double_array_tag` record.
///
/// # Returns
/// Allocated `Unix.process_times` `Double_array_tag` (`254`) block bits.
#[cfg(unix)]
fn exec_unix_times() -> i64 {
    // SAFETY: `libc::tms` is a plain-old-data C struct safe to zero-initialize.
    let mut tms: libc::tms = unsafe { core::mem::zeroed() };
    // SAFETY: `libc::times` populates `tms`.
    let _ = unsafe { libc::times(&raw mut tms) };
    // SAFETY: Querying `_SC_CLK_TCK` clock ticks per second (`100` fallback).
    let ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) }.max(1);
    let scale = 1.0 / super::numeric_prims::i64_to_f64(ticks);
    let vals = [
        super::numeric_prims::i64_to_f64(tms.tms_utime.to_posix_i64()) * scale,
        super::numeric_prims::i64_to_f64(tms.tms_stime.to_posix_i64()) * scale,
        super::numeric_prims::i64_to_f64(tms.tms_cutime.to_posix_i64()) * scale,
        super::numeric_prims::i64_to_f64(tms.tms_cstime.to_posix_i64()) * scale,
    ];
    // SAFETY: Allocating 4-element flat `Double_array_tag = 254` record matching `olang-lower-hloml` flat-float layout.
    let blk = from_c_val(unsafe { super::caml_alloc_float_array(4) });
    let raw_words = [
        vals[0].to_bits(),
        vals[1].to_bits(),
        vals[2].to_bits(),
        vals[3].to_bits(),
    ];
    // SAFETY: `blk` has 4 `f64` slots.
    unsafe { write_block_words_unchecked(blk, &raw_words) };
    blk.raw().cast_signed()
}

// ============================================================================
// Networking (`inet_addr`, sockets, `select`, `getsockopt`/`setsockopt`, `getaddrinfo`)
// ============================================================================

/// Table mapping `Unix.socket_domain` ordinals (`0..=2`) to POSIX `AF_*` families.
#[cfg(unix)]
const SOCK_DOMAIN_TABLE: [i32; 3] = [libc::AF_UNIX, libc::AF_INET, libc::AF_INET6];

/// Table mapping `Unix.socket_type` ordinals (`0..=3`) to POSIX `SOCK_*` types.
#[cfg(unix)]
const SOCK_TYPE_TABLE: [i32; 4] = [
    libc::SOCK_STREAM,
    libc::SOCK_DGRAM,
    libc::SOCK_RAW,
    libc::SOCK_SEQPACKET,
];

/// Table mapping `Unix.shutdown_command` ordinals (`0..=2`) to POSIX `SHUT_*` modes.
#[cfg(unix)]
const SHUTDOWN_CMD_TABLE: [i32; 3] = [libc::SHUT_RD, libc::SHUT_WR, libc::SHUT_RDWR];

/// Table mapping `Unix.msg_flag` ordinals (`0..=2`) to POSIX `MSG_*` flags.
#[cfg(unix)]
const MSG_FLAG_TABLE: [i32; 3] = [libc::MSG_OOB, libc::MSG_DONTROUTE, libc::MSG_PEEK];

/// Table mapping `Unix.socket_bool_option` ordinals (`0..=9`) to `(level, optname)` pairs.
#[cfg(unix)]
const SOCKOPT_BOOL_TABLE: [(i32, i32); 10] = [
    (libc::SOL_SOCKET, libc::SO_DEBUG),
    (libc::SOL_SOCKET, libc::SO_BROADCAST),
    (libc::SOL_SOCKET, libc::SO_REUSEADDR),
    (libc::SOL_SOCKET, libc::SO_KEEPALIVE),
    (libc::SOL_SOCKET, libc::SO_DONTROUTE),
    (libc::SOL_SOCKET, libc::SO_OOBINLINE),
    (libc::SOL_SOCKET, libc::SO_ACCEPTCONN),
    (libc::IPPROTO_TCP, libc::TCP_NODELAY),
    (libc::IPPROTO_IPV6, libc::IPV6_V6ONLY),
    (libc::SOL_SOCKET, libc::SO_REUSEPORT),
];

/// Encodes an OCaml `Unix.sockaddr` into `(libc::sockaddr_storage, libc::socklen_t)`.
///
/// # Arguments
/// * `sa_rv` - OCaml `Unix.sockaddr` [`RuntimeValue`] (`ADDR_UNIX` tag `0` or `ADDR_INET` tag `1`).
/// * `syscall` - Syscall name for `Unix_error(EINVAL, ...)` on malformed addresses.
///
/// # Returns
/// Pair `(storage, addr_len)`.
#[cfg(unix)]
fn encode_sockaddr_storage(
    sa_rv: RuntimeValue,
    syscall: &str,
) -> (libc::sockaddr_storage, libc::socklen_t) {
    // SAFETY: `sa_rv` is a heap block (`ADDR_UNIX` tag `0` or `ADDR_INET` tag `1`).
    let hdr = or_raise_invalid_arg(unsafe { sa_rv.read_header() });
    // SAFETY: `sockaddr_storage` is plain-old-data safe to zero-initialize.
    let mut storage: libc::sockaddr_storage = unsafe { core::mem::zeroed() };
    if hdr.tag == BlockTag::Structured(0) {
        // SAFETY: `ADDR_UNIX path` has 1 `String_tag` field.
        let path_rv = or_raise_invalid_arg(unsafe { sa_rv.read_field(0) });
        // SAFETY: Reading `path_rv` bytes.
        let path_bytes = or_raise_invalid_arg(unsafe { path_rv.string_bytes() });
        let sun_ptr = (&raw mut storage).cast::<libc::sockaddr_un>();
        // SAFETY: `sun_path` capacity inside `sockaddr_un`.
        let max_path = size_of_val(unsafe { &(*sun_ptr).sun_path }).saturating_sub(1);
        if path_bytes.len() > max_path || path_bytes.contains(&0) {
            raise_unix_ordinal(17, syscall, "");
        }
        // SAFETY: Writing `AF_UNIX` and `path_bytes` into `sockaddr_un` inside `sockaddr_storage`.
        unsafe {
            (*sun_ptr).sun_family = libc::sa_family_t::try_from(libc::AF_UNIX).unwrap_or(1);
            ptr::copy_nonoverlapping(
                path_bytes.as_ptr(),
                (&raw mut (*sun_ptr).sun_path).cast::<u8>(),
                path_bytes.len(),
            );
        }
        let len = libc::socklen_t::try_from(size_of::<libc::sockaddr_un>()).unwrap_or(0);
        return (storage, len);
    }
    // SAFETY: `ADDR_INET (ip_str, port)` has 2 inline fields `[ip_str, Val_int(port)]`.
    let ip_rv = or_raise_invalid_arg(unsafe { sa_rv.read_field(0) });
    let port_rv = or_raise_invalid_arg(unsafe { sa_rv.read_field(1) });
    // SAFETY: `ip_rv` is a 4-byte or 16-byte `String_tag` block.
    let ip_bytes = or_raise_invalid_arg(unsafe { ip_rv.string_bytes() });
    let port_u16 =
        u16::try_from(port_rv.to_int63().map_or(0, OcamlInt63::raw) & 0xFFFF).unwrap_or(0);
    if let Ok(ip4) = <[u8; 4]>::try_from(ip_bytes) {
        let sin_ptr = (&raw mut storage).cast::<libc::sockaddr_in>();
        // SAFETY: Writing IPv4 `sockaddr_in` inside `sockaddr_storage`.
        unsafe {
            (*sin_ptr).sin_family = libc::sa_family_t::try_from(libc::AF_INET).unwrap_or(2);
            (*sin_ptr).sin_port = port_u16.to_be();
            (*sin_ptr).sin_addr.s_addr = u32::from_ne_bytes(ip4);
        }
        let len = libc::socklen_t::try_from(size_of::<libc::sockaddr_in>()).unwrap_or(0);
        (storage, len)
    } else if let Ok(ip16) = <[u8; 16]>::try_from(ip_bytes) {
        let sin6_ptr = (&raw mut storage).cast::<libc::sockaddr_in6>();
        // SAFETY: Writing IPv6 `sockaddr_in6` inside `sockaddr_storage`.
        unsafe {
            (*sin6_ptr).sin6_family = libc::sa_family_t::try_from(libc::AF_INET6).unwrap_or(10);
            (*sin6_ptr).sin6_port = port_u16.to_be();
            (*sin6_ptr).sin6_addr.s6_addr = ip16;
        }
        let len = libc::socklen_t::try_from(size_of::<libc::sockaddr_in6>()).unwrap_or(0);
        (storage, len)
    } else {
        raise_unix_ordinal(12, syscall, "")
    }
}

/// Decodes a POSIX `(sockaddr_storage, socklen_t)` into an OCaml `Unix.sockaddr` [`RuntimeValue`].
///
/// # Arguments
/// * `storage` - Populated `libc::sockaddr_storage`.
/// * `addr_len` - Populated byte length from the kernel.
///
/// # Returns
/// Allocated `Unix.sockaddr` [`RuntimeValue`].
#[cfg(unix)]
fn decode_sockaddr_storage(
    storage: &libc::sockaddr_storage,
    addr_len: libc::socklen_t,
) -> RuntimeValue {
    let fam = i32::from(storage.ss_family);
    if fam == libc::AF_INET {
        let sin_ptr = ptr::from_ref(storage).cast::<libc::sockaddr_in>();
        // SAFETY: `ss_family == AF_INET` guarantees `sockaddr_in` layout.
        let (ip4, port) = unsafe {
            (
                (*sin_ptr).sin_addr.s_addr.to_ne_bytes(),
                i64::from(u16::from_be((*sin_ptr).sin_port)),
            )
        };
        let ip_rv = alloc_str_rv(&ip4);
        alloc_tuple_or_adt(
            1,
            &[ip_rv.raw(), RuntimeValue::from_i64_wrapping(port).raw()],
        )
    } else if fam == libc::AF_INET6 {
        let sin6_ptr = ptr::from_ref(storage).cast::<libc::sockaddr_in6>();
        // SAFETY: `ss_family == AF_INET6` guarantees `sockaddr_in6` layout.
        let (ip16, port) = unsafe {
            (
                (*sin6_ptr).sin6_addr.s6_addr,
                i64::from(u16::from_be((*sin6_ptr).sin6_port)),
            )
        };
        let ip_rv = alloc_str_rv(&ip16);
        alloc_tuple_or_adt(
            1,
            &[ip_rv.raw(), RuntimeValue::from_i64_wrapping(port).raw()],
        )
    } else {
        let sun_ptr = ptr::from_ref(storage).cast::<libc::sockaddr_un>();
        let path_off = core::mem::offset_of!(libc::sockaddr_un, sun_path);
        let total = usize::try_from(addr_len).unwrap_or(0);
        // SAFETY: `sun_path` slice within `sockaddr_un`.
        let max_len = size_of_val(unsafe { &(*sun_ptr).sun_path });
        let avail = total.saturating_sub(path_off).min(max_len);
        // SAFETY: Reading up to `avail` bytes from `sun_path`.
        let raw_slice = unsafe {
            core::slice::from_raw_parts((&raw const (*sun_ptr).sun_path).cast::<u8>(), avail)
        };
        let nul_pos = raw_slice
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(raw_slice.len());
        let path_rv = alloc_str_rv(raw_slice.get(..nul_pos).unwrap_or_default());
        alloc_tuple_or_adt(0, &[path_rv.raw()])
    }
}

/// Decodes an OCaml `Unix.msg_flag list` into a POSIX `recv`/`send` integer bitmask.
///
/// # Arguments
/// * `list_rv` - OCaml `msg_flag list` [`RuntimeValue`].
///
/// # Returns
/// Combined `MSG_*` flags `i32`.
#[cfg(unix)]
fn decode_msg_flags(list_rv: RuntimeValue) -> i32 {
    let mut flags = 0_i32;
    for ord in decode_int_list(list_rv) {
        if let Some(&bit) = usize::try_from(ord)
            .ok()
            .and_then(|u| MSG_FLAG_TABLE.get(u))
        {
            flags |= bit;
        }
    }
    flags
}

/// Dispatches `inet_addr_of_string`, `string_of_inet_addr`, socket lifecycle, `recv`/`send`,
/// `getsockopt`/`setsockopt`, `select`, `gethostname`, and `getaddrinfo`.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
fn dispatch_unix_net(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_unix_inet_addr_of_string" => {
            let raw = ustr_vec(params, 0);
            let text = String::from_utf8_lossy(&raw);
            let Ok(parsed) = text.parse::<IpAddr>() else {
                raise_named_with_rust_str("Failure", "inet_addr_of_string");
            };
            let rv = match parsed {
                IpAddr::V4(v4) => alloc_str_rv(&v4.octets()),
                IpAddr::V6(v6) => alloc_str_rv(&v6.octets()),
            };
            return Some(rv.raw().cast_signed());
        }
        "caml_unix_string_of_inet_addr" => {
            let raw = ustr_vec(params, 0);
            let formatted = match raw.len() {
                4 => {
                    let b4 = <[u8; 4]>::try_from(raw.as_slice()).unwrap_or([0; 4]);
                    Ipv4Addr::from(b4).to_string()
                }
                16 => {
                    let b16 = <[u8; 16]>::try_from(raw.as_slice()).unwrap_or([0; 16]);
                    Ipv6Addr::from(b16).to_string()
                }
                _ => raise_named_with_rust_str("Invalid_argument", "string_of_inet_addr"),
            };
            return Some(alloc_str_rv(formatted.as_bytes()).raw().cast_signed());
        }
        _ => {}
    }
    #[cfg(not(unix))]
    {
        let _ = (prim, params);
        None
    }
    #[cfg(unix)]
    dispatch_unix_net_posix(prim, params)
}

/// Dispatches POSIX socket, datagram, option, `select`, `gethostname`, and `getaddrinfo` primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
#[cfg(unix)]
fn dispatch_unix_net_posix(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_unix_socket" => {
            let cloexec = decode_bool_option(urv(params, 0), true);
            let dom_idx = usize::try_from(ui64(params, 1)).unwrap_or(1);
            let typ_idx = usize::try_from(ui64(params, 2)).unwrap_or(0);
            let dom = SOCK_DOMAIN_TABLE
                .get(dom_idx)
                .copied()
                .unwrap_or(libc::AF_INET);
            let typ = SOCK_TYPE_TABLE
                .get(typ_idx)
                .copied()
                .unwrap_or(libc::SOCK_STREAM);
            let proto = ui32(params, 3);
            // SAFETY: Creating POSIX socket `(dom, typ, proto)`.
            let fd = require_posix_nonneg(
                i64::from(unsafe { libc::socket(dom, typ, proto) }),
                "socket",
                "",
            );
            if cloexec {
                set_fd_cloexec(i32::try_from(fd).unwrap_or(-1), true, "socket");
            }
            Some(tag_int(fd))
        }
        "caml_unix_socketpair" => {
            let cloexec = decode_bool_option(urv(params, 0), true);
            let dom_idx = usize::try_from(ui64(params, 1)).unwrap_or(0);
            let typ_idx = usize::try_from(ui64(params, 2)).unwrap_or(0);
            let dom = SOCK_DOMAIN_TABLE
                .get(dom_idx)
                .copied()
                .unwrap_or(libc::AF_UNIX);
            let typ = SOCK_TYPE_TABLE
                .get(typ_idx)
                .copied()
                .unwrap_or(libc::SOCK_STREAM);
            let proto = ui32(params, 3);
            let mut fds = [0_i32; 2];
            // SAFETY: `fds` is a valid 2-element array for `socketpair`.
            require_posix_ok(
                unsafe { libc::socketpair(dom, typ, proto, fds.as_mut_ptr()) },
                "socketpair",
                "",
            );
            let [s0, s1] = fds;
            if cloexec {
                set_fd_cloexec(s0, true, "socketpair");
                set_fd_cloexec(s1, true, "socketpair");
            }
            let pair = alloc_tuple_or_adt(
                0,
                &[
                    RuntimeValue::from_i64_wrapping(i64::from(s0)).raw(),
                    RuntimeValue::from_i64_wrapping(i64::from(s1)).raw(),
                ],
            );
            Some(pair.raw().cast_signed())
        }
        "caml_unix_bind" => {
            let fd = ui32(params, 0);
            let (storage, len) = encode_sockaddr_storage(urv(params, 1), "bind");
            // SAFETY: `storage` and `len` encode a valid socket address.
            let rc = unsafe { libc::bind(fd, (&raw const storage).cast::<libc::sockaddr>(), len) };
            require_posix_ok(rc, "bind", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_connect" => {
            let fd = ui32(params, 0);
            let (storage, len) = encode_sockaddr_storage(urv(params, 1), "connect");
            // SAFETY: Releasing runtime system around potentially blocking `connect(2)`.
            unsafe { super::caml_release_runtime_system() };
            let rc =
                unsafe { libc::connect(fd, (&raw const storage).cast::<libc::sockaddr>(), len) };
            unsafe { super::caml_acquire_runtime_system() };
            require_posix_ok(rc, "connect", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_listen" => {
            // SAFETY: `listen(fd, backlog)` is safe for any `(fd, backlog)`.
            require_posix_ok(
                unsafe { libc::listen(ui32(params, 0), ui32(params, 1)) },
                "listen",
                "",
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => dispatch_unix_accept_and_sockname(prim, params)
            .or_else(|| dispatch_unix_net_io_opts_dns(prim, params)),
    }
}

/// Dispatches `accept`, `shutdown`, `getsockname`, and `getpeername` socket primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
#[cfg(unix)]
fn dispatch_unix_accept_and_sockname(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_unix_accept" => {
            let cloexec = decode_bool_option(urv(params, 0), true);
            let fd = ui32(params, 1);
            // SAFETY: `sockaddr_storage` is plain-old-data safe to zero-initialize.
            let mut storage: libc::sockaddr_storage = unsafe { core::mem::zeroed() };
            let mut len =
                libc::socklen_t::try_from(size_of::<libc::sockaddr_storage>()).unwrap_or(0);
            // SAFETY: Releasing runtime system around blocking `accept(2)`.
            unsafe { super::caml_release_runtime_system() };
            let client = unsafe {
                libc::accept(
                    fd,
                    (&raw mut storage).cast::<libc::sockaddr>(),
                    &raw mut len,
                )
            };
            unsafe { super::caml_acquire_runtime_system() };
            let cfd = require_posix_nonneg(i64::from(client), "accept", "");
            if cloexec {
                set_fd_cloexec(client, true, "accept");
            }
            let addr_rv = decode_sockaddr_storage(&storage, len);
            Some(
                alloc_tuple_or_adt(
                    0,
                    &[RuntimeValue::from_i64_wrapping(cfd).raw(), addr_rv.raw()],
                )
                .raw()
                .cast_signed(),
            )
        }
        "caml_unix_shutdown" => {
            let cmd_idx = usize::try_from(ui64(params, 1)).unwrap_or(2);
            let how = SHUTDOWN_CMD_TABLE
                .get(cmd_idx)
                .copied()
                .unwrap_or(libc::SHUT_RDWR);
            // SAFETY: `shutdown(fd, how)` is safe for any `(fd, how)`.
            require_posix_ok(
                unsafe { libc::shutdown(ui32(params, 0), how) },
                "shutdown",
                "",
            );
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_getsockname" | "caml_unix_getpeername" => {
            let fd = ui32(params, 0);
            // SAFETY: `sockaddr_storage` is plain-old-data safe to zero-initialize.
            let mut storage: libc::sockaddr_storage = unsafe { core::mem::zeroed() };
            let mut len =
                libc::socklen_t::try_from(size_of::<libc::sockaddr_storage>()).unwrap_or(0);
            // SAFETY: Populating `storage` via `getsockname` or `getpeername`.
            let (rc, sname) = if prim == "caml_unix_getsockname" {
                (
                    unsafe {
                        libc::getsockname(
                            fd,
                            (&raw mut storage).cast::<libc::sockaddr>(),
                            &raw mut len,
                        )
                    },
                    "getsockname",
                )
            } else {
                (
                    unsafe {
                        libc::getpeername(
                            fd,
                            (&raw mut storage).cast::<libc::sockaddr>(),
                            &raw mut len,
                        )
                    },
                    "getpeername",
                )
            };
            require_posix_ok(rc, sname, "");
            Some(decode_sockaddr_storage(&storage, len).raw().cast_signed())
        }
        _ => None,
    }
}

/// Dispatches socket `recv`/`send`, `getsockopt`/`setsockopt`, `select`, `gethostname`, and `getaddrinfo`.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
#[cfg(unix)]
fn dispatch_unix_net_io_opts_dns(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_unix_recv" | "caml_unix_recvfrom" => {
            Some(exec_unix_recv(params, prim == "caml_unix_recvfrom"))
        }
        "caml_unix_send" => Some(exec_unix_send(params, false)),
        "caml_unix_sendto" | "caml_unix_sendto_native" => Some(exec_unix_send(params, true)),
        "caml_unix_getsockopt" => {
            let fd = ui32(params, 0);
            let opt_idx = usize::try_from(ui64(params, 1)).unwrap_or(0);
            let (level, optname) = SOCKOPT_BOOL_TABLE
                .get(opt_idx)
                .copied()
                .unwrap_or((libc::SOL_SOCKET, libc::SO_REUSEADDR));
            let mut val = 0_i32;
            let mut len = libc::socklen_t::try_from(size_of::<i32>()).unwrap_or(4);
            // SAFETY: Querying 4-byte `c_int` boolean socket option into `val`.
            let rc = unsafe {
                libc::getsockopt(
                    fd,
                    level,
                    optname,
                    (&raw mut val).cast::<c_void>(),
                    &raw mut len,
                )
            };
            require_posix_ok(rc, "getsockopt", "");
            Some(RuntimeValue::from_bool(val != 0).raw().cast_signed())
        }
        "caml_unix_setsockopt" => {
            let fd = ui32(params, 0);
            let opt_idx = usize::try_from(ui64(params, 1)).unwrap_or(0);
            let (level, optname) = SOCKOPT_BOOL_TABLE
                .get(opt_idx)
                .copied()
                .unwrap_or((libc::SOL_SOCKET, libc::SO_REUSEADDR));
            let val = i32::from(urv(params, 2) != RuntimeValue::FALSE);
            let len = libc::socklen_t::try_from(size_of::<i32>()).unwrap_or(4);
            // SAFETY: Setting 4-byte `c_int` boolean socket option from `val`.
            let rc = unsafe {
                libc::setsockopt(fd, level, optname, (&raw const val).cast::<c_void>(), len)
            };
            require_posix_ok(rc, "setsockopt", "");
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_unix_select" => Some(exec_unix_select(params)),
        "caml_unix_gethostname" => {
            let mut buf = vec![0_u8; 256];
            // SAFETY: `buf` provides `256` writable bytes to `gethostname`.
            require_posix_ok(
                unsafe { libc::gethostname(buf.as_mut_ptr().cast::<c_char>(), buf.len()) },
                "gethostname",
                "",
            );
            let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            Some(
                alloc_str_rv(buf.get(..nul).unwrap_or_default())
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_unix_getaddrinfo" => Some(exec_unix_getaddrinfo(params)),
        _ => None,
    }
}

/// Executes `caml_unix_recv` (`with_from = false`) or `caml_unix_recvfrom` (`with_from = true`).
///
/// # Arguments
/// * `params` - `[fd, buf, pos, len, msg_flags]`.
/// * `with_from` - `true` to return `(count, sender_sockaddr)`.
///
/// # Returns
/// Tagged byte count or `(count, sockaddr)` tuple bits.
#[cfg(unix)]
fn exec_unix_recv(params: &[i64], with_from: bool) -> i64 {
    let fd = ui32(params, 0);
    let pos = usize::try_from(ui64(params, 2).max(0)).unwrap_or(0);
    let len = usize::try_from(ui64(params, 3).max(0)).unwrap_or(0);
    let flags = decode_msg_flags(urv(params, 4));
    let mut tmp = vec![0_u8; len];
    // SAFETY: `sockaddr_storage` is plain-old-data safe to zero-initialize.
    let mut storage: libc::sockaddr_storage = unsafe { core::mem::zeroed() };
    let mut alen = libc::socklen_t::try_from(size_of::<libc::sockaddr_storage>()).unwrap_or(0);
    // SAFETY: Releasing runtime lock around blocking `recv` / `recvfrom` into `tmp`.
    unsafe { super::caml_release_runtime_system() };
    let n = if with_from {
        unsafe {
            libc::recvfrom(
                fd,
                tmp.as_mut_ptr().cast::<c_void>(),
                tmp.len(),
                flags,
                (&raw mut storage).cast::<libc::sockaddr>(),
                &raw mut alen,
            )
        }
    } else {
        unsafe { libc::recv(fd, tmp.as_mut_ptr().cast::<c_void>(), tmp.len(), flags) }
    };
    unsafe { super::caml_acquire_runtime_system() };
    let sname = if with_from { "recvfrom" } else { "recv" };
    let got_i64 = require_posix_nonneg(i64::try_from(n).unwrap_or(-1), sname, "");
    let got = usize::try_from(got_i64).unwrap_or(0);
    let buf_rv = urv(params, 1);
    // SAFETY: `buf_rv` is a mutable `String_tag` block re-read after re-acquiring the runtime lock.
    let blen = or_raise_invalid_arg(unsafe { buf_rv.string_len() });
    let bptr = or_raise_invalid_arg(buf_rv.as_block_ptr()).cast::<u8>();
    // SAFETY: `bptr` has `blen` writable payload bytes.
    let dst = unsafe { core::slice::from_raw_parts_mut(bptr, blen) };
    for (slot, &byte) in dst.iter_mut().skip(pos).zip(tmp.iter().take(got)) {
        *slot = byte;
    }
    if with_from {
        let sa = decode_sockaddr_storage(&storage, alen);
        alloc_tuple_or_adt(
            0,
            &[RuntimeValue::from_i64_wrapping(got_i64).raw(), sa.raw()],
        )
        .raw()
        .cast_signed()
    } else {
        tag_int(got_i64)
    }
}

/// Executes `caml_unix_send` (`with_dest = false`) or `caml_unix_sendto` (`with_dest = true`).
///
/// # Arguments
/// * `params` - `[fd, buf, pos, len, msg_flags, (dest_sockaddr)]`.
/// * `with_dest` - `true` to send to `params[5]` via `sendto`.
///
/// # Returns
/// Tagged byte count sent.
#[cfg(unix)]
fn exec_unix_send(params: &[i64], with_dest: bool) -> i64 {
    let fd = ui32(params, 0);
    let pos = usize::try_from(ui64(params, 2).max(0)).unwrap_or(0);
    let len = usize::try_from(ui64(params, 3).max(0)).unwrap_or(0);
    let flags = decode_msg_flags(urv(params, 4));
    let raw = ustr_vec(params, 1);
    let slice = raw.get(pos..pos.saturating_add(len)).unwrap_or_default();
    let sname = if with_dest { "sendto" } else { "send" };
    let dest_opt = with_dest.then(|| encode_sockaddr_storage(urv(params, 5), sname));
    // SAFETY: Releasing runtime lock around potentially blocking `send` / `sendto`.
    unsafe { super::caml_release_runtime_system() };
    let n = if let Some((ref storage, alen)) = dest_opt {
        unsafe {
            libc::sendto(
                fd,
                slice.as_ptr().cast::<c_void>(),
                slice.len(),
                flags,
                ptr::from_ref(storage).cast::<libc::sockaddr>(),
                alen,
            )
        }
    } else {
        unsafe { libc::send(fd, slice.as_ptr().cast::<c_void>(), slice.len(), flags) }
    };
    unsafe { super::caml_acquire_runtime_system() };
    tag_int(require_posix_nonneg(
        i64::try_from(n).unwrap_or(-1),
        sname,
        "",
    ))
}

/// Executes `caml_unix_select` over `(read_fds, write_fds, except_fds, timeout_sec)` via `libc::poll`
/// (eliminating `FD_SETSIZE = 1024` descriptor limits).
///
/// # Arguments
/// * `params` - `[read_list, write_list, except_list, timeout_float]`.
///
/// # Returns
/// 3-tuple `(ready_reads, ready_writes, ready_excepts)` bits.
#[cfg(unix)]
fn exec_unix_select(params: &[i64]) -> i64 {
    let r_fds = decode_int_list(urv(params, 0));
    let w_fds = decode_int_list(urv(params, 1));
    let e_fds = decode_int_list(urv(params, 2));
    let timeout_sec = uf64(params, 3);
    let timeout_ms = if timeout_sec < 0.0 {
        -1_i32
    } else {
        let ms_i64 = super::numeric_prims::f64_trunc_to_i64((timeout_sec * 1000.0).ceil());
        i32::try_from(ms_i64.clamp(0, i64::from(i32::MAX))).unwrap_or(i32::MAX)
    };
    let mut mask_by_fd: BTreeMap<i32, i16> = BTreeMap::new();
    for &fd in &r_fds {
        *mask_by_fd
            .entry(i32::try_from(fd).unwrap_or(-1))
            .or_insert(0) |= libc::POLLIN;
    }
    for &fd in &w_fds {
        *mask_by_fd
            .entry(i32::try_from(fd).unwrap_or(-1))
            .or_insert(0) |= libc::POLLOUT;
    }
    for &fd in &e_fds {
        *mask_by_fd
            .entry(i32::try_from(fd).unwrap_or(-1))
            .or_insert(0) |= libc::POLLPRI;
    }
    let mut poll_vec: Vec<libc::pollfd> = mask_by_fd
        .iter()
        .map(|(&fd, &events)| libc::pollfd {
            fd,
            events,
            revents: 0,
        })
        .collect();
    let nfds = libc::nfds_t::try_from(poll_vec.len()).unwrap_or(0);
    // SAFETY: Releasing runtime system around `poll(2)` over owned `poll_vec`.
    unsafe { super::caml_release_runtime_system() };
    let rc = unsafe { libc::poll(poll_vec.as_mut_ptr(), nfds, timeout_ms) };
    unsafe { super::caml_acquire_runtime_system() };
    require_posix_ok(rc, "select", "");
    if poll_vec.iter().any(|p| (p.revents & libc::POLLNVAL) != 0) {
        raise_unix_ordinal(3, "select", "");
    }
    let revents_map: BTreeMap<i32, i16> = poll_vec.into_iter().map(|p| (p.fd, p.revents)).collect();
    let filter_ready = |orig: &[i64], mask: i16| -> RuntimeValue {
        let ready: Vec<u64> = orig
            .iter()
            .copied()
            .filter(|&fd| {
                let rev = i32::try_from(fd)
                    .ok()
                    .and_then(|k| revents_map.get(&k).copied())
                    .unwrap_or(0);
                (rev & mask) != 0
            })
            .map(|fd| RuntimeValue::from_i64_wrapping(fd).raw())
            .collect();
        build_ocaml_list(&ready)
    };
    let r_out = filter_ready(&r_fds, libc::POLLIN | libc::POLLHUP | libc::POLLERR);
    let w_out = filter_ready(&w_fds, libc::POLLOUT | libc::POLLERR);
    let e_out = filter_ready(&e_fds, libc::POLLPRI);
    alloc_tuple_or_adt(0, &[r_out.raw(), w_out.raw(), e_out.raw()])
        .raw()
        .cast_signed()
}

/// Resolves host and service names into an OCaml `Unix.addr_info list` (`caml_unix_getaddrinfo`).
///
/// # Arguments
/// * `params` - `[host_str, service_str, getaddrinfo_option_list]`.
///
/// # Returns
/// Head `RuntimeValue` bits of the resolved `addr_info list` (`[]` on resolution failure).
#[cfg(unix)]
fn exec_unix_getaddrinfo(params: &[i64]) -> i64 {
    let host_raw = ustr_vec(params, 0);
    let serv_raw = ustr_vec(params, 1);
    let Ok(c_host) = CString::new(host_raw.clone()) else {
        return tag_int(0);
    };
    let Ok(c_serv) = CString::new(serv_raw.clone()) else {
        return tag_int(0);
    };
    // SAFETY: `libc::addrinfo` is plain-old-data safe to zero-initialize.
    let mut hints: libc::addrinfo = unsafe { core::mem::zeroed() };
    let mut opts = urv(params, 2);
    while opts.is_block() {
        // SAFETY: Cons cell `[opt_hd, opt_tl]`.
        let hd = or_raise_invalid_arg(unsafe { opts.read_field(0) });
        opts = or_raise_invalid_arg(unsafe { opts.read_field(1) });
        if hd.is_block() {
            // SAFETY: Payload constructor (`AI_FAMILY` tag 0, `AI_SOCKTYPE` tag 1, `AI_PROTOCOL` tag 2).
            let ohdr = or_raise_invalid_arg(unsafe { hd.read_header() });
            let arg0 = or_raise_invalid_arg(unsafe { hd.read_field(0) })
                .to_int63()
                .map_or(0, OcamlInt63::raw);
            let u0 = usize::try_from(arg0).unwrap_or(0);
            match ohdr.tag.to_byte() {
                0 => {
                    hints.ai_family = SOCK_DOMAIN_TABLE
                        .get(u0)
                        .copied()
                        .unwrap_or(libc::AF_UNSPEC);
                }
                1 => hints.ai_socktype = SOCK_TYPE_TABLE.get(u0).copied().unwrap_or(0),
                _ => hints.ai_protocol = i32::try_from(arg0).unwrap_or(0),
            }
        } else {
            match hd.to_int63().map_or(-1, OcamlInt63::raw) {
                0 => hints.ai_flags |= libc::AI_NUMERICHOST,
                1 => hints.ai_flags |= libc::AI_CANONNAME,
                _ => hints.ai_flags |= libc::AI_PASSIVE,
            }
        }
    }
    let node_ptr = if host_raw.is_empty() {
        ptr::null()
    } else {
        c_host.as_ptr()
    };
    let serv_ptr = if serv_raw.is_empty() {
        ptr::null()
    } else {
        c_serv.as_ptr()
    };
    let mut res_ptr: *mut libc::addrinfo = ptr::null_mut();
    // SAFETY: Releasing runtime system around DNS/NSS `getaddrinfo` lookup.
    unsafe { super::caml_release_runtime_system() };
    let rc = unsafe { libc::getaddrinfo(node_ptr, serv_ptr, &raw const hints, &raw mut res_ptr) };
    unsafe { super::caml_acquire_runtime_system() };
    if rc != 0 {
        return tag_int(0);
    }
    // SAFETY: `res_ptr` is a valid linked list returned by `libc::getaddrinfo` (or `NULL`).
    let list_rv = unsafe { collect_addrinfo_list_rv(res_ptr.cast_const()) };
    // SAFETY: Freeing `res_ptr` linked list allocated by `libc::getaddrinfo`.
    unsafe { libc::freeaddrinfo(res_ptr) };
    list_rv.raw().cast_signed()
}

/// Walks a `libc::addrinfo` linked list and builds the corresponding OCaml `Unix.addr_info list`.
///
/// # Arguments
/// * `cur` - Head pointer of a C `addrinfo` linked list (`NULL` produces `[]`).
///
/// # Returns
/// Head [`RuntimeValue`] of the converted OCaml list.
///
/// # Safety
/// Caller must ensure `cur` is `NULL` or a valid `ai_next`-linked chain of `libc::addrinfo` nodes.
#[cfg(unix)]
#[must_use]
pub unsafe fn collect_addrinfo_list_rv(mut cur: *const libc::addrinfo) -> RuntimeValue {
    let mut records = Vec::new();
    while !cur.is_null() {
        // SAFETY: Caller guarantees `cur` points to a readable `libc::addrinfo`.
        let ai = unsafe { &*cur };
        if let Some(rec_rv) = convert_addrinfo_node(ai) {
            records.push(rec_rv.raw());
        }
        cur = ai.ai_next.cast_const();
    }
    build_ocaml_list(&records)
}

/// Converts one `libc::addrinfo` node into an OCaml `Unix.addr_info` record when its family/socktype are supported.
///
/// # Arguments
/// * `ai` - Borrowed `libc::addrinfo` entry.
///
/// # Returns
/// `Some(addr_info_rv)` for `AF_UNIX`/`AF_INET`/`AF_INET6` with non-null `ai_addr`, else `None`.
#[cfg(unix)]
#[must_use]
pub fn convert_addrinfo_node(ai: &libc::addrinfo) -> Option<RuntimeValue> {
    if ai.ai_addr.is_null() {
        return None;
    }
    let fam_pos = SOCK_DOMAIN_TABLE.iter().position(|&f| f == ai.ai_family)?;
    let fam_ord = i64::try_from(fam_pos).unwrap_or(1);
    let st_ord = SOCK_TYPE_TABLE
        .iter()
        .position(|&t| t == ai.ai_socktype)
        .and_then(|u| i64::try_from(u).ok())
        .unwrap_or(0);
    // SAFETY: `sockaddr_storage` is plain-old-data safe to zero-initialize.
    let mut storage: libc::sockaddr_storage = unsafe { core::mem::zeroed() };
    let copy_len = usize::try_from(ai.ai_addrlen)
        .unwrap_or(0)
        .min(size_of::<libc::sockaddr_storage>());
    // SAFETY: Copying `copy_len` bytes from non-null `ai.ai_addr` into aligned `storage`.
    unsafe {
        ptr::copy_nonoverlapping(
            ai.ai_addr.cast::<u8>(),
            (&raw mut storage).cast::<u8>(),
            copy_len,
        );
    }
    let sa_rv = decode_sockaddr_storage(&storage, ai.ai_addrlen);
    // SAFETY: `c_str_bytes` returns `b""` when `ai.ai_canonname` is `NULL`.
    let canon_bytes = unsafe { c_str_bytes(ai.ai_canonname) }.to_vec();
    let canon_rv = alloc_str_rv(&canon_bytes);
    Some(alloc_tuple_or_adt(
        0,
        &[
            RuntimeValue::from_i64_wrapping(fam_ord).raw(),
            RuntimeValue::from_i64_wrapping(st_ord).raw(),
            RuntimeValue::from_i64_wrapping(i64::from(ai.ai_protocol)).raw(),
            sa_rv.raw(),
            canon_rv.raw(),
        ],
    ))
}

/// Top-level dispatcher for `Unix` (`caml_unix_*`), `CamlinternalMod` (`caml_mod_*`),
/// `CamlinternalOO` (`caml_oo_*`), and `Dynlink` (`caml_dynlink_*`) runtime primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
#[must_use]
pub fn dispatch_unix_oo_mod_dynlink_prim(prim: &str, params: &[i64]) -> Option<i64> {
    dispatch_mod_oo_only_prim(prim, params)
        .or_else(|| dispatch_dynlink_only_prim(prim, params))
        .or_else(|| dispatch_unix_only_prim(prim, params))
}
