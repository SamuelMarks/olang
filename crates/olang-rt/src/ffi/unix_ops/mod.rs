// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! POSIX `Unix`, `CamlinternalMod`, `CamlinternalOO`, and `Dynlink` top-level routers and numeric/list helpers.

use super::runtime_ops::olang_rt_apply1;
use super::{
    AllocTarget, CamlValue, alloc_block_internal, ensure_thread_domain_ptr, from_c_val,
    or_raise_invalid_arg, raise_named_with_rust_str, to_c_val, with_global_inner,
    write_block_words_unchecked,
};
use crate::domain::CamlDomainState;
use crate::marshal::{alloc_boxed_int64, fresh_oo_id};
use crate::value::RuntimeValue;
use olang_types::ocaml_abi::{BlockTag, GcHeaderWord, OcamlInt63, Wosize};
use std::ffi::{CString, c_void};
use std::ptr;

/// `DirHandleEntry` and POSIX file-descriptor / filesystem / `mmap` primitives (`dispatch_unix_fs_and_desc`).
mod fs_and_fds;
#[cfg(unix)]
pub use fs_and_fds::classify_posix_file_kind;
/// `Unix.error` tables, `fork`/`execve`/`create_process`/`waitpid`, POSIX signals, and calendar time primitives.
mod proc_and_time;
#[cfg(unix)]
pub use proc_and_time::decode_wait_status_rv;
pub use proc_and_time::{errno_to_unix_error_rv, raise_unix_errno};
/// POSIX `socket`/`bind`/`listen`/`accept`/`connect`/`sendto`/`recvfrom`, `select`, and `exec_unix_getaddrinfo`.
mod sockets_and_net;
#[cfg(unix)]
pub use sockets_and_net::{collect_addrinfo_list_rv, convert_addrinfo_node};

use fs_and_fds::{dispatch_unix_fd_io, dispatch_unix_fs_and_desc};
use proc_and_time::decode_cstring_array;
use proc_and_time::{dispatch_unix_err_and_env, dispatch_unix_proc_and_time, raise_unix_ordinal};
#[cfg(unix)]
use proc_and_time::{require_posix_nonneg, require_posix_ok};
use sockets_and_net::dispatch_unix_net;
#[cfg(unix)]
use sockets_and_net::encode_sockaddr_storage;

/// Typestate-verified `OLANGDYN\x02` `Dynlink` plugin loader and FFI dispatch.
///
#[path = "../dynlink/mod.rs"]
pub mod dynlink;

/// Extended POSIX `Unix` subsystems and portable Win32 `Unix` bridge.
///
#[path = "../unix_ext/mod.rs"]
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
    pub(super) fn parse(fmt_s: &str, default_conv: char) -> Self {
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
    let upper = matches!(spec.conv, 'E'..='H');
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
pub(super) fn urv(params: &[i64], idx: usize) -> RuntimeValue {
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
pub(super) fn ui64(params: &[i64], idx: usize) -> i64 {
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
pub(super) fn ui32(params: &[i64], idx: usize) -> i32 {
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
pub(super) fn uf64(params: &[i64], idx: usize) -> f64 {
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
pub(super) fn uboxed_i64(params: &[i64], idx: usize) -> i64 {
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
pub(super) const fn tag_int(v: i64) -> i64 {
    RuntimeValue::from_i64_wrapping(v).raw().cast_signed()
}

/// Boxes `val` as a `Double_tag` (`253`) block on the heap.
///
/// # Arguments
/// * `val` - IEEE-754 `f64`.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
pub(super) fn ubox_f64(val: f64) -> i64 {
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
pub(super) fn ubox_i64(val: i64) -> i64 {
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
pub(super) fn alloc_str_rv(bytes: &[u8]) -> RuntimeValue {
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
pub(super) fn alloc_tuple_or_adt(tag: u8, fields: &[u64]) -> RuntimeValue {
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
pub(super) fn build_ocaml_list(items: &[u64]) -> RuntimeValue {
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
pub(super) fn ustr_vec(params: &[i64], idx: usize) -> Vec<u8> {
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
pub(super) fn ucstr_arg(params: &[i64], idx: usize, syscall: &str) -> (CString, String) {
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
pub(super) fn decode_bool_option(rv: RuntimeValue, default: bool) -> bool {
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
pub(super) fn decode_int_list(mut list_rv: RuntimeValue) -> Vec<i64> {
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

/// Widens platform-varying POSIX metadata integers (`u16`, `i32`, `u32`, `i64`, `u64`) into `i64` without casts.
#[cfg(unix)]
pub(super) trait ToPosixI64 {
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

/// Widens a representative `(u16, i32, u32, i64, u64)` POSIX metadata tuple via `ToPosixI64`
/// across all target-varying `libc::stat` and `libc::tms` integer widths.
///
/// # Arguments
/// * `vals` - Sample `(u16, i32, u32, i64, u64)` POSIX integer tuple.
///
/// # Returns
/// Widened `[i64; 5]` array preserving signedness and bit patterns.
#[cfg(unix)]
#[must_use]
pub fn widen_posix_metadata_sample(vals: (u16, i32, u32, i64, u64)) -> [i64; 5] {
    [
        vals.0.to_posix_i64(),
        vals.1.to_posix_i64(),
        vals.2.to_posix_i64(),
        vals.3.to_posix_i64(),
        vals.4.to_posix_i64(),
    ]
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
