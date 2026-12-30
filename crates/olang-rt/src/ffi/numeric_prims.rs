// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! IEEE-754 `Float` and boxed `Int32`/`Int64`/`Nativeint` runtime primitives.

use olang_types::ocaml_abi::OcamlInt63;

use crate::marshal::{alloc_boxed_int32, alloc_boxed_int64, alloc_boxed_nativeint};
use crate::value::RuntimeValue;

use super::memprof::{f64_nonneg_trunc_to_u64, u64_to_f64};
use super::{
    AllocTarget, alloc_block_internal, alloc_exn_packet_named, caml_copy_double, from_c_val,
    or_raise_invalid_arg, raise_raw_bucket_noreturn, with_global_inner,
    write_block_words_unchecked,
};

#[cfg(any(unix, windows))]
unsafe extern "C" {
    /// System C math library (`libm` / Windows UCRT) error function `erf(x)`.
    fn erf(x: f64) -> f64;
    /// System C math library (`libm` / Windows UCRT) complementary error function `erfc(x)`.
    fn erfc(x: f64) -> f64;
}

/// Rounds `q` up by `1` under IEEE-754 round-to-nearest-ties-to-even (`rem > half`, or `rem == half` with odd `q`).
///
/// # Arguments
/// * `q` - Unrounded quotient / significand.
/// * `rem` - Truncated remainder bits.
/// * `half` - Half-ULP midpoint threshold.
///
/// # Returns
/// Rounded `u64` significand.
#[inline]
fn round_ties_to_even(q: u64, rem: u64, half: u64) -> u64 {
    let gt = u64::from(rem > half);
    let tie_odd = u64::from(rem == half) & (q & 1);
    q.saturating_add(gt | tie_odd)
}

/// Converts a signed 64-bit integer to `f64` using IEEE-754 round-to-nearest-ties-to-even without `as` casts.
///
/// # Arguments
/// * `val` - Signed 64-bit integer.
///
/// # Returns
/// Nearest IEEE-754 `f64`.
#[must_use]
pub fn i64_to_f64(val: i64) -> f64 {
    if val == 0 {
        return 0.0;
    }
    let sign_bit = if val < 0 { 1_u64 << 63 } else { 0_u64 };
    let mag = val.unsigned_abs();
    if mag <= (1_u64 << 53) {
        let f = u64_to_f64(mag);
        return if val < 0 { -f } else { f };
    }
    let msb = 63_u32.saturating_sub(mag.leading_zeros());
    let shift = msb.saturating_sub(52);
    let q = mag >> shift;
    let rem_mask = (1_u64 << shift).saturating_sub(1);
    let rem = mag & rem_mask;
    let half = 1_u64 << shift.saturating_sub(1);
    let mut sig = round_ties_to_even(q, rem, half);
    let mut exp = u64::from(msb).saturating_add(1023);
    if sig >= (1_u64 << 53) {
        sig >>= 1;
        exp = exp.saturating_add(1);
    }
    let mant = sig & 0x000F_FFFF_FFFF_FFFF;
    f64::from_bits(sign_bit | (exp << 52) | mant)
}

/// Truncates an IEEE-754 `f64` toward zero into `i64` without `as` casts.
///
/// # Arguments
/// * `val` - Input `f64`.
///
/// # Returns
/// Truncated `i64` (`0` for `NaN`, clamped to `[i64::MIN, i64::MAX]` on overflow).
#[must_use]
pub const fn f64_trunc_to_i64(val: f64) -> i64 {
    if val.is_nan() {
        return 0;
    }
    let mag = f64_nonneg_trunc_to_u64(val.abs());
    if val.is_sign_negative() {
        if mag >= 0x8000_0000_0000_0000 {
            i64::MIN
        } else {
            0_i64.wrapping_sub(mag.cast_signed())
        }
    } else if mag >= 0x7FFF_FFFF_FFFF_FFFF {
        i64::MAX
    } else {
        mag.cast_signed()
    }
}

/// Truncates an IEEE-754 `f64` toward zero into `i32` without `as` casts.
///
/// # Arguments
/// * `val` - Input `f64`.
///
/// # Returns
/// Truncated `i32` (`0` for `NaN`, clamped to `[i32::MIN, i32::MAX]` on overflow).
#[must_use]
pub fn f64_trunc_to_i32(val: f64) -> i32 {
    let wide = f64_trunc_to_i64(val).clamp(i64::from(i32::MIN), i64::from(i32::MAX));
    i32::try_from(wide).unwrap_or(0)
}

/// Converts an `f64` to IEEE-754 binary32 (`f32`) raw bits using round-to-nearest-ties-to-even without `as` casts.
///
/// # Arguments
/// * `val` - Input `f64`.
///
/// # Returns
/// IEEE-754 32-bit float bit pattern.
#[must_use]
pub fn f64_to_f32_bits(val: f64) -> u32 {
    let bits = val.to_bits();
    let sign = u32::try_from(bits >> 63).unwrap_or(0) << 31;
    let exp64 = (bits >> 52) & 0x7FF;
    let frac64 = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp64 == 0x7FF {
        if frac64 != 0 {
            let payload = u32::try_from(frac64 >> 29).unwrap_or(0) & 0x003F_FFFF;
            return sign | 0x7FC0_0000 | payload;
        }
        return sign | 0x7F80_0000;
    }
    if exp64 == 0 {
        return sign;
    }
    let e = exp64.cast_signed().saturating_sub(1023);
    if e > 127 {
        return sign | 0x7F80_0000;
    }
    let sig = (1_u64 << 52) | frac64;
    if e < -126 {
        let shift_i64 = (-126_i64).saturating_sub(e).saturating_add(29);
        let shift = u32::try_from(shift_i64).unwrap_or(64);
        if shift >= 64 {
            return sign;
        }
        let q = sig >> shift;
        let rem = sig & ((1_u64 << shift).saturating_sub(1));
        let half = 1_u64 << shift.saturating_sub(1);
        let rounded = round_ties_to_even(q, rem, half);
        return sign.wrapping_add(u32::try_from(rounded).unwrap_or(0));
    }
    let q = sig >> 29;
    let rem = sig & ((1_u64 << 29) - 1);
    let half = 1_u64 << 28;
    let mut rounded = round_ties_to_even(q, rem, half);
    let mut adj_e = e;
    if rounded >= (1_u64 << 24) {
        rounded >>= 1;
        adj_e = adj_e.saturating_add(1);
        if adj_e > 127 {
            return sign | 0x7F80_0000;
        }
    }
    let exp32 = u32::try_from(adj_e.saturating_add(127)).unwrap_or(0) << 23;
    let mant32 = u32::try_from(rounded & 0x007F_FFFF).unwrap_or(0);
    sign | exp32 | mant32
}

/// Converts IEEE-754 binary32 (`f32`) raw bits to `f64` losslessly.
///
/// # Arguments
/// * `bits` - 32-bit IEEE-754 float bit pattern.
///
/// # Returns
/// Exact `f64` value.
#[must_use]
pub fn f32_bits_to_f64(bits: u32) -> f64 {
    f64::from(f32::from_bits(bits))
}

/// Converts an `f64` to IEEE-754 binary16 (`f16` half-precision) raw bits with round-to-nearest-ties-to-even.
///
/// # Arguments
/// * `val` - Input `f64`.
///
/// # Returns
/// 16-bit IEEE-754 half-precision bit pattern.
#[must_use]
pub fn f64_to_f16_bits(val: f64) -> u16 {
    let bits = val.to_bits();
    let sign = u16::try_from(bits >> 63).unwrap_or(0) << 15;
    let exp64 = (bits >> 52) & 0x7FF;
    let frac64 = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp64 == 0x7FF {
        if frac64 != 0 {
            let payload = u16::try_from(frac64 >> 42).unwrap_or(0) & 0x01FF;
            return sign | 0x7E00 | payload;
        }
        return sign | 0x7C00;
    }
    if exp64 == 0 {
        return sign;
    }
    let e = exp64.cast_signed().saturating_sub(1023);
    if e > 15 {
        return sign | 0x7C00;
    }
    let sig = (1_u64 << 52) | frac64;
    if e < -14 {
        let shift_i64 = (-14_i64).saturating_sub(e).saturating_add(42);
        let shift = u32::try_from(shift_i64).unwrap_or(64);
        if shift >= 64 {
            return sign;
        }
        let q = sig >> shift;
        let rem = sig & ((1_u64 << shift).saturating_sub(1));
        let half = 1_u64 << shift.saturating_sub(1);
        let rounded = round_ties_to_even(q, rem, half);
        return sign.wrapping_add(u16::try_from(rounded).unwrap_or(0));
    }
    let q = sig >> 42;
    let rem = sig & ((1_u64 << 42) - 1);
    let half = 1_u64 << 41;
    let mut rounded = round_ties_to_even(q, rem, half);
    let mut adj_e = e;
    if rounded >= (1_u64 << 11) {
        rounded >>= 1;
        adj_e = adj_e.saturating_add(1);
        if adj_e > 15 {
            return sign | 0x7C00;
        }
    }
    let exp16 = u16::try_from(adj_e.saturating_add(15)).unwrap_or(0) << 10;
    let mant16 = u16::try_from(rounded & 0x03FF).unwrap_or(0);
    sign | exp16 | mant16
}

/// Converts IEEE-754 binary16 (`f16` half-precision) raw bits to `f64` losslessly.
///
/// # Arguments
/// * `bits` - 16-bit IEEE-754 half-precision bit pattern.
///
/// # Returns
/// Exact `f64` value.
#[must_use]
pub const fn f16_bits_to_f64(bits: u16) -> f64 {
    f16_bits_to_f64_inner(bits)
}

/// Cast-free `const` helper decoding binary16 bits into `f64`.
///
/// # Arguments
/// * `bits` - 16-bit IEEE-754 half-precision bit pattern.
///
/// # Returns
/// Exact `f64` value.
#[must_use]
const fn f16_bits_to_f64_inner(bits: u16) -> f64 {
    let [lo, hi] = bits.to_le_bytes();
    let wide = u64::from_le_bytes([lo, hi, 0, 0, 0, 0, 0, 0]);
    let sign64 = (wide >> 15) << 63;
    let exp16 = (wide >> 10) & 0x1F;
    let frac16 = wide & 0x03FF;
    if exp16 == 0x1F {
        if frac16 == 0 {
            return f64::from_bits(sign64 | (0x7FF_u64 << 52));
        }
        return f64::from_bits(sign64 | (0x7FF8_u64 << 48) | (frac16 << 42));
    }
    if exp16 == 0 {
        if frac16 == 0 {
            return f64::from_bits(sign64);
        }
        let mut norm = frac16;
        let mut exp64 = 1023_u64 - 14_u64;
        while (norm & 0x0400) == 0 {
            norm <<= 1;
            exp64 = exp64.saturating_sub(1);
        }
        let mant64 = (norm & 0x03FF) << 42;
        return f64::from_bits(sign64 | (exp64 << 52) | mant64);
    }
    let exp64 = exp16.saturating_add(1023 - 15);
    f64::from_bits(sign64 | (exp64 << 52) | (frac16 << 42))
}

/// Evaluates `erf(x)` (`Float.erf`).
///
/// # Arguments
/// * `x` - Input `f64`.
///
/// # Returns
/// Error function `erf(x)`.
#[must_use]
pub fn eval_erf(x: f64) -> f64 {
    #[cfg(any(unix, windows))]
    {
        // SAFETY: `erf` is a pure IEEE-754 C math library function (`libm` / Windows UCRT).
        unsafe { erf(x) }
    }
    #[cfg(not(any(unix, windows)))]
    {
        eval_erf_portable(x)
    }
}

/// Evaluates `erfc(x)` (`Float.erfc`).
///
/// # Arguments
/// * `x` - Input `f64`.
///
/// # Returns
/// Complementary error function `erfc(x)`.
#[must_use]
pub fn eval_erfc(x: f64) -> f64 {
    #[cfg(any(unix, windows))]
    {
        // SAFETY: `erfc` is a pure IEEE-754 C math library function (`libm` / Windows UCRT).
        unsafe { erfc(x) }
    }
    #[cfg(not(any(unix, windows)))]
    {
        eval_erfc_portable(x)
    }
}

/// Portable IEEE-754 double-precision `erf(x)` for freestanding `WebAssembly` targets.
///
/// Evaluates the positive Kummer confluent hypergeometric series for `|x| < 2.25` (avoiding
/// alternating-sign cancellation and preserving signed `±0.0`) and `1.0 - erfc(|x|)` via
/// [`eval_erfc_pos_cf`] for `|x| >= 2.25`.
///
/// # Arguments
/// * `x` - Input `f64`.
///
/// # Returns
/// IEEE-754 double-precision `erf(x)`.
#[cfg(not(any(unix, windows)))]
fn eval_erf_portable(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.to_bits().trailing_zeros() >= 63 {
        return x;
    }
    if x.is_infinite() {
        return if x.is_sign_negative() { -1.0 } else { 1.0 };
    }
    let ax = x.abs();
    let mag = if ax < 2.25 {
        let x2 = ax * ax;
        let two_x2 = 2.0 * x2;
        let mut term = ax;
        let mut acc = ax;
        let mut denom = 1.0_f64;
        for _ in 0_u8..64 {
            denom += 2.0;
            term = (term * two_x2) / denom;
            let nxt = acc + term;
            if (nxt - acc).abs() <= f64::EPSILON * acc {
                acc = nxt;
                break;
            }
            acc = nxt;
        }
        acc * (-x2).exp() * core::f64::consts::FRAC_2_SQRT_PI
    } else {
        1.0 - eval_erfc_pos_cf(ax)
    };
    if x.is_sign_negative() { -mag } else { mag }
}

/// Portable IEEE-754 double-precision `erfc(x)` for freestanding `WebAssembly` targets.
///
/// # Arguments
/// * `x` - Input `f64`.
///
/// # Returns
/// IEEE-754 double-precision `erfc(x)`.
#[cfg(not(any(unix, windows)))]
fn eval_erfc_portable(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.to_bits().trailing_zeros() >= 63 {
        return 1.0;
    }
    if x.is_infinite() {
        return if x.is_sign_negative() { 2.0 } else { 0.0 };
    }
    let ax = x.abs();
    if ax < 2.25 {
        return 1.0 - eval_erf_portable(x);
    }
    let tail = eval_erfc_pos_cf(ax);
    if x.is_sign_negative() {
        2.0 - tail
    } else {
        tail
    }
}

/// Evaluates `erfc(ax)` for finite `ax >= 2.25` via Laplace's positive continued fraction
/// using modified Lentz iteration.
///
/// # Arguments
/// * `ax` - Finite positive `f64` (`ax >= 2.25`).
///
/// # Returns
/// IEEE-754 double-precision `erfc(ax)`.
#[cfg(not(any(unix, windows)))]
fn eval_erfc_pos_cf(ax: f64) -> f64 {
    const TINY: f64 = 1.0e-300;
    if ax >= 28.0 {
        return 0.0;
    }
    let mut frac = ax;
    let mut c_val = frac;
    let mut d_val = 0.0_f64;
    let mut num_a = 0.0_f64;
    for _ in 0_u16..200 {
        num_a += 0.5;
        d_val = num_a.mul_add(d_val, ax);
        if d_val.abs() < TINY {
            d_val = TINY;
        }
        c_val = ax + (num_a / c_val);
        if c_val.abs() < TINY {
            c_val = TINY;
        }
        d_val = 1.0 / d_val;
        let delta = c_val * d_val;
        frac *= delta;
        if (delta - 1.0).abs() <= 1.0e-16 {
            break;
        }
    }
    let frac_1_sqrt_pi = 0.5 * core::f64::consts::FRAC_2_SQRT_PI;
    ((-ax * ax).exp() * frac_1_sqrt_pi) / frac
}

/// Splits `x` into normalized `(mantissa, exponent)` such that `x == mantissa * 2^exponent` and
/// `0.5 <= |mantissa| < 1.0` (`Float.frexp`).
///
/// # Arguments
/// * `x` - Input `f64`.
///
/// # Returns
/// Pair `(mantissa, exponent)`.
#[must_use]
pub fn eval_frexp(x: f64) -> (f64, i64) {
    if x == 0.0 || !x.is_finite() {
        return (x, 0);
    }
    let mut val = x;
    let mut exp_adjust = 0_i64;
    let mut bits = val.to_bits();
    let mut raw_exp = (bits >> 52) & 0x7FF;
    if raw_exp == 0 {
        val *= f64::from_bits(0x4350_0000_0000_0000); // 2^54
        exp_adjust = -54;
        bits = val.to_bits();
        raw_exp = (bits >> 52) & 0x7FF;
    }
    let sign_and_frac = bits & 0x800F_FFFF_FFFF_FFFF;
    let mantissa = f64::from_bits(sign_and_frac | (1022_u64 << 52));
    let exponent = raw_exp
        .cast_signed()
        .saturating_sub(1022)
        .saturating_add(exp_adjust);
    (mantissa, exponent)
}

/// Computes the next representable IEEE-754 `f64` after `x` in the direction of `y` (`Float.next_after`).
///
/// # Arguments
/// * `x` - Starting `f64`.
/// * `y` - Target direction `f64`.
///
/// # Returns
/// Next representable `f64` toward `y`.
#[must_use]
pub fn eval_nextafter(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    let xb = x.to_bits();
    let yb = y.to_bits();
    if xb == yb || (xb | yb).trailing_zeros() >= 63 {
        return y;
    }
    if xb.trailing_zeros() >= 63 {
        return f64::from_bits(1).copysign(y);
    }
    let bits = x.to_bits();
    let next_bits = if (x > 0.0) == (y > x) {
        bits.wrapping_add(1)
    } else {
        bits.wrapping_sub(1)
    };
    f64::from_bits(next_bits)
}

/// Reads a raw `i64` from a 2-word `Custom_tag` (`int64` / `nativeint`) block.
///
/// # Arguments
/// * `params` - Raw parameter slice.
/// * `idx` - Argument index.
///
/// # Returns
/// Extracted signed 64-bit integer.
fn read_i64_arg(params: &[i64], idx: usize) -> i64 {
    let rv = RuntimeValue::from_raw(params.get(idx).copied().unwrap_or(1).cast_unsigned());
    let ptr = or_raise_invalid_arg(rv.as_block_ptr());
    // SAFETY: Word 1 of 2-word `Custom_tag` block holds the 64-bit integer payload.
    unsafe { ptr.add(1).read().cast_signed() }
}

/// Reads a raw `i32` from a 2-word `Custom_tag` (`int32`) block.
///
/// # Arguments
/// * `params` - Raw parameter slice.
/// * `idx` - Argument index.
///
/// # Returns
/// Extracted signed 32-bit integer.
fn read_i32_arg(params: &[i64], idx: usize) -> i32 {
    let rv = RuntimeValue::from_raw(params.get(idx).copied().unwrap_or(1).cast_unsigned());
    let ptr = or_raise_invalid_arg(rv.as_block_ptr());
    // SAFETY: Word 1 of 2-word `Custom_tag` block holds the low-order 32-bit integer payload.
    unsafe { crate::marshal::read_boxed_int32_payload(ptr) }
}

/// Reads an unboxed `f64` from a `Double_tag` block at `params[idx]`.
///
/// # Arguments
/// * `params` - Raw parameter slice.
/// * `idx` - Argument index.
///
/// # Returns
/// Unboxed `f64`.
fn read_f64_arg(params: &[i64], idx: usize) -> f64 {
    let rv = RuntimeValue::from_raw(params.get(idx).copied().unwrap_or(1).cast_unsigned());
    // SAFETY: Caller passes a live `Double_tag` block.
    or_raise_invalid_arg(unsafe { rv.read_double() })
}

/// Boxes an `f64` in `MajorHeap` and returns raw signed `RuntimeValue` bits.
///
/// # Arguments
/// * `val` - Float value to box.
///
/// # Returns
/// Raw `i64` `Double_tag` block bits.
fn box_f64_bits(val: f64) -> i64 {
    // SAFETY: Safe on any attached domain.
    from_c_val(unsafe { caml_copy_double(val) })
        .raw()
        .cast_signed()
}

/// Boxes an `i64` as `Custom_tag` (`"_j"`).
///
/// # Arguments
/// * `val` - 64-bit integer to box.
///
/// # Returns
/// Raw `i64` `Custom_tag` block bits.
fn box_i64_bits(val: i64) -> i64 {
    or_raise_invalid_arg(with_global_inner(|inner| {
        alloc_boxed_int64(&mut inner.major_heap, val)
    }))
    .raw()
    .cast_signed()
}

/// Boxes an `i32` as `Custom_tag` (`"_i"`).
///
/// # Arguments
/// * `val` - 32-bit integer to box.
///
/// # Returns
/// Raw `i64` `Custom_tag` block bits.
fn box_i32_bits(val: i32) -> i64 {
    or_raise_invalid_arg(with_global_inner(|inner| {
        alloc_boxed_int32(&mut inner.major_heap, val)
    }))
    .raw()
    .cast_signed()
}

/// Boxes an `i64` as `Custom_tag` (`"_n"` `nativeint`).
///
/// # Arguments
/// * `val` - Native integer to box.
///
/// # Returns
/// Raw `i64` `Custom_tag` block bits.
fn box_nat_bits(val: i64) -> i64 {
    or_raise_invalid_arg(with_global_inner(|inner| {
        alloc_boxed_nativeint(&mut inner.major_heap, val)
    }))
    .raw()
    .cast_signed()
}

/// Truncates a 64-bit signed integer to its low 32 bits (`Int64.to_int32` / `Nativeint.to_int32`) without `as` casts.
///
/// # Arguments
/// * `val` - Input 64-bit signed integer.
///
/// # Returns
/// Truncated 32-bit signed integer.
#[must_use]
const fn low_i32_of_i64(val: i64) -> i32 {
    let [b0, b1, b2, b3, ..] = val.to_le_bytes();
    i32::from_le_bytes([b0, b1, b2, b3])
}

/// Dispatches `%int32_*` and `%nativeint_*` arithmetic/bitwise/shift intrinsics.
///
/// # Arguments
/// * `prim` - Intrinsic name starting with `'%'`.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
pub(super) fn dispatch_percent_int32_and_nativeint(prim: &str, params: &[i64]) -> Option<i64> {
    let shift_amt = |mask: i64| -> u32 {
        let n = RuntimeValue::from_raw(params.get(1).copied().unwrap_or(1).cast_unsigned())
            .to_int63()
            .map_or(0, OcamlInt63::raw);
        u32::try_from(n & mask).unwrap_or(0)
    };
    match prim {
        "%int32_neg" => Some(box_i32_bits(0_i32.wrapping_sub(read_i32_arg(params, 0)))),
        "%int32_add" | "%int32_sub" | "%int32_mul" | "%int32_and" | "%int32_or" | "%int32_xor" => {
            let a = read_i32_arg(params, 0);
            let b = read_i32_arg(params, 1);
            let r = match prim {
                "%int32_add" => a.wrapping_add(b),
                "%int32_sub" => a.wrapping_sub(b),
                "%int32_mul" => a.wrapping_mul(b),
                "%int32_and" => a & b,
                "%int32_or" => a | b,
                _ => a ^ b,
            };
            Some(box_i32_bits(r))
        }
        "%int32_div" | "%int32_mod" => {
            let b = read_i32_arg(params, 1);
            if b == 0 {
                let pkt = alloc_exn_packet_named("Division_by_zero", &[]);
                // SAFETY: Unwinding `Division_by_zero` across active trap.
                unsafe { raise_raw_bucket_noreturn(pkt.raw()) };
            }
            let a = read_i32_arg(params, 0);
            let r = if prim == "%int32_div" {
                a.checked_div(b).unwrap_or(i32::MIN)
            } else {
                a.checked_rem(b).unwrap_or(0)
            };
            Some(box_i32_bits(r))
        }
        "%int32_lsl" | "%int32_lsr" | "%int32_asr" => {
            let a = read_i32_arg(params, 0);
            let sh = shift_amt(31);
            let r = match prim {
                "%int32_lsl" => a.wrapping_shl(sh),
                "%int32_lsr" => a.cast_unsigned().wrapping_shr(sh).cast_signed(),
                _ => a.wrapping_shr(sh),
            };
            Some(box_i32_bits(r))
        }
        "%nativeint_add" | "%nativeint_sub" | "%nativeint_mul" | "%nativeint_and"
        | "%nativeint_or" | "%nativeint_xor" => {
            let a = read_i64_arg(params, 0);
            let b = read_i64_arg(params, 1);
            let r = match prim {
                "%nativeint_add" => a.wrapping_add(b),
                "%nativeint_sub" => a.wrapping_sub(b),
                "%nativeint_mul" => a.wrapping_mul(b),
                "%nativeint_and" => a & b,
                "%nativeint_or" => a | b,
                _ => a ^ b,
            };
            Some(box_nat_bits(r))
        }
        "%nativeint_div" | "%nativeint_mod" => {
            let b = read_i64_arg(params, 1);
            if b == 0 {
                let pkt = alloc_exn_packet_named("Division_by_zero", &[]);
                // SAFETY: Unwinding `Division_by_zero` across active trap.
                unsafe { raise_raw_bucket_noreturn(pkt.raw()) };
            }
            let a = read_i64_arg(params, 0);
            let r = if prim == "%nativeint_div" {
                a.checked_div(b).unwrap_or(i64::MIN)
            } else {
                a.checked_rem(b).unwrap_or(0)
            };
            Some(box_nat_bits(r))
        }
        "%nativeint_lsl" | "%nativeint_lsr" | "%nativeint_asr" => {
            let a = read_i64_arg(params, 0);
            let sh = shift_amt(63);
            let r = match prim {
                "%nativeint_lsl" => a.wrapping_shl(sh),
                "%nativeint_lsr" => a.cast_unsigned().wrapping_shr(sh).cast_signed(),
                _ => a.wrapping_shr(sh),
            };
            Some(box_nat_bits(r))
        }
        _ => None,
    }
}

/// Dispatches `caml_erf_float`, `caml_erfc_float`, `caml_frexp_float`, `caml_nextafter_float`,
/// and `caml_{int64,int32,nativeint}_*` conversion primitives.
///
/// # Arguments
/// * `prim` - C primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
pub(super) fn dispatch_extended_float_and_boxed_int_prim(
    prim: &str,
    params: &[i64],
) -> Option<i64> {
    match prim {
        "caml_erf_float" => Some(box_f64_bits(eval_erf(read_f64_arg(params, 0)))),
        "caml_erfc_float" => Some(box_f64_bits(eval_erfc(read_f64_arg(params, 0)))),
        "caml_nextafter_float" => Some(box_f64_bits(eval_nextafter(
            read_f64_arg(params, 0),
            read_f64_arg(params, 1),
        ))),
        "caml_frexp_float" => {
            let (mant, exp) = eval_frexp(read_f64_arg(params, 0));
            let m_bits = box_f64_bits(mant).cast_unsigned();
            let e_bits = RuntimeValue::from_i64_wrapping(exp).raw();
            let pair =
                or_raise_invalid_arg(alloc_block_internal(2, 0, AllocTarget::YoungPreferred));
            // SAFETY: 2-word tuple `(mantissa, exponent)`.
            unsafe { write_block_words_unchecked(pair, &[m_bits, e_bits]) };
            Some(pair.raw().cast_signed())
        }
        "caml_int64_of_int32" => Some(box_i64_bits(i64::from(read_i32_arg(params, 0)))),
        "caml_int64_to_int32" | "caml_nativeint_to_int32" => {
            Some(box_i32_bits(low_i32_of_i64(read_i64_arg(params, 0))))
        }
        "caml_int64_of_nativeint" => Some(box_i64_bits(read_i64_arg(params, 0))),
        "caml_int64_to_nativeint" => Some(box_nat_bits(read_i64_arg(params, 0))),
        "caml_int64_of_float" => Some(box_i64_bits(f64_trunc_to_i64(read_f64_arg(params, 0)))),
        "caml_int64_to_float" | "caml_nativeint_to_float" => {
            Some(box_f64_bits(i64_to_f64(read_i64_arg(params, 0))))
        }
        "caml_int32_of_float" => Some(box_i32_bits(f64_trunc_to_i32(read_f64_arg(params, 0)))),
        "caml_int32_to_float" => Some(box_f64_bits(f64::from(read_i32_arg(params, 0)))),
        "caml_int32_bits_of_float" => {
            let bits = f64_to_f32_bits(read_f64_arg(params, 0));
            Some(box_i32_bits(bits.cast_signed()))
        }
        "caml_int32_float_of_bits" => {
            let bits = read_i32_arg(params, 0).cast_unsigned();
            Some(box_f64_bits(f32_bits_to_f64(bits)))
        }
        "caml_nativeint_of_float" => Some(box_nat_bits(f64_trunc_to_i64(read_f64_arg(params, 0)))),
        "caml_nativeint_of_int32" => Some(box_nat_bits(i64::from(read_i32_arg(params, 0)))),
        _ => None,
    }
}
