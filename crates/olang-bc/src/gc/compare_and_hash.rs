// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Lossless IEEE-754 numeric conversions, structural/physical comparison, and Murmur3 hashing.

use std::collections::BTreeMap;

use olang_rt::compare::{
    FloatNanPolicy, StructuralOrdering, canonical_float_hash_bits, compare_f64, hash_immediate_u30,
    murmur3_hash_bytes,
};

use crate::vm::{HeapCell, HeapId, LazyState, VmValue};

use super::CowHeap;

/// Converts a 64-bit signed integer `n` to IEEE-754 `f64` across the full `i64` range without `as` casts.
///
/// Decomposes `|n|` into upper and lower `u32` halves and performs a single-rounding fused multiply-add.
///
/// # Arguments
/// * `n` - Signed 64-bit integer.
///
/// # Returns
/// Nearest IEEE-754 `f64` representation of `n`.
#[must_use]
pub fn lossless_i64_to_f64(n: i64) -> f64 {
    let mag: u64 = n.unsigned_abs();
    let hi = u32::try_from(mag >> 32_u32).unwrap_or(0);
    let lo = u32::try_from(mag & 0xFFFF_FFFF_u64).unwrap_or(0);
    let abs_f = f64::from(hi).mul_add(4_294_967_296.0_f64, f64::from(lo));
    if n < 0 { -abs_f } else { abs_f }
}

/// Truncates an IEEE-754 `f64` toward zero into a 64-bit signed integer without `as` casts or rounding.
///
/// Decodes `f.to_bits()` sign, 11-bit biased exponent, and 52-bit significand:
/// - `NaN` and `|f| < 1.0` return `0`
/// - `f >= 2^63` (including `+infinity`) clamps to `i64::MAX`
/// - `f <= -2^63` (including `-infinity`) clamps to `i64::MIN`
///
/// # Arguments
/// * `f` - IEEE-754 `f64` value.
///
/// # Returns
/// Truncated-toward-zero `i64`.
#[must_use]
pub fn truncate_f64_to_i64(f: f64) -> i64 {
    if f.is_nan() {
        return 0;
    }
    let bits = f.to_bits();
    let sign_neg = (bits >> 63_u32) != 0;
    let biased_exp = u32::try_from((bits >> 52_u32) & 0x7FF_u64).unwrap_or(0);
    if biased_exp < 1023 {
        return 0;
    }
    let exp = biased_exp.saturating_sub(1023);
    let frac = bits & 0x000F_FFFF_FFFF_FFFF_u64;
    if exp >= 63 {
        return if sign_neg { i64::MIN } else { i64::MAX };
    }
    let mantissa = (1_u64 << 52_u32) | frac;
    let mag = if exp >= 52 {
        mantissa << exp.saturating_sub(52)
    } else {
        mantissa >> 52_u32.saturating_sub(exp)
    };
    let signed = i64::try_from(mag).unwrap_or(i64::MAX);
    if sign_neg {
        signed.wrapping_neg()
    } else {
        signed
    }
}

/// Truncates an IEEE-754 `f64` toward zero into a 32-bit signed integer without `as` casts.
///
/// # Arguments
/// * `f` - IEEE-754 `f64` value.
///
/// # Returns
/// Truncated-toward-zero `i32` clamped to `[i32::MIN, i32::MAX]`.
#[must_use]
pub fn truncate_f64_to_i32(f: f64) -> i32 {
    let wide = truncate_f64_to_i64(f);
    if wide > i64::from(i32::MAX) {
        i32::MAX
    } else if wide < i64::from(i32::MIN) {
        i32::MIN
    } else {
        i32::try_from(wide).unwrap_or(0)
    }
}

/// Assigns a deterministic structural rank to non-functional [`VmValue`] variants.
///
/// Returns [`olang_error::OlangError::VmFunctionalCompare`] on closures, builtins, format accumulators,
/// and continuations.
///
/// # Arguments
/// * `v` - Candidate [`VmValue`].
///
/// # Returns
/// Variant rank byte (`0..=17`).
///
/// # Errors
/// Returns [`olang_error::OlangError::VmFunctionalCompare`] if `v` is a functional or continuation value.
const fn classify_compare_rank(v: &VmValue) -> olang_error::OlangResult<u8> {
    match v {
        VmValue::Closure { .. }
        | VmValue::Builtin { .. }
        | VmValue::PrintfAccum { .. }
        | VmValue::Continuation(_)
        | VmValue::ShallowCont(_) => Err(olang_error::OlangError::VmFunctionalCompare {
            detail: "compare: functional value",
        }),
        VmValue::Unit => Ok(0),
        VmValue::Bool(_) => Ok(1),
        VmValue::Int(_) => Ok(2),
        VmValue::Int32(_) => Ok(3),
        VmValue::Int64(_) => Ok(4),
        VmValue::Nativeint(_) => Ok(5),
        VmValue::Char(_) => Ok(6),
        VmValue::Float(_) => Ok(7),
        VmValue::String(_) => Ok(8),
        VmValue::Bytes(_) => Ok(9),
        VmValue::Tuple(_) => Ok(10),
        VmValue::Variant { .. } => Ok(11),
        VmValue::ExtCtor { .. } | VmValue::ExtVariant { .. } => Ok(12),
        VmValue::Record(_) => Ok(13),
        VmValue::Array(_) => Ok(14),
        VmValue::Lazy(_) => Ok(15),
        VmValue::Object { .. } => Ok(16),
        VmValue::Module(_) => Ok(17),
    }
}

/// Compares two [`VmValue`]s structurally under `policy` (`Ieee754` for `=`, `<`, ... vs `TotalOrder` for `compare`).
///
/// Raises [`olang_error::OlangError::VmFunctionalCompare`] (`Invalid_argument "compare: functional value"`) whenever a
/// closure, builtin, `Printf` accumulator, or delimited continuation is compared.
///
/// # Arguments
/// * `a` - Left [`VmValue`].
/// * `b` - Right [`VmValue`].
/// * `heap` - VM [`CowHeap`].
/// * `policy` - [`FloatNanPolicy`] governing `NaN` comparisons.
///
/// # Returns
/// [`StructuralOrdering`] (`Less`, `Equal`, `Greater`, or `Unordered`).
///
/// # Errors
/// Returns [`olang_error::OlangError::VmFunctionalCompare`] when comparing functional or continuation values.
pub fn structural_compare(
    a: &VmValue,
    b: &VmValue,
    heap: &CowHeap,
    policy: FloatNanPolicy,
) -> olang_error::OlangResult<StructuralOrdering> {
    let ra = classify_compare_rank(a)?;
    let rb = classify_compare_rank(b)?;
    if ra != rb {
        return Ok(StructuralOrdering::from_ordering(ra.cmp(&rb)));
    }
    match (a, b) {
        (VmValue::Unit, VmValue::Unit) => Ok(StructuralOrdering::Equal),
        (VmValue::Bool(x), VmValue::Bool(y)) => Ok(StructuralOrdering::from_ordering(x.cmp(y))),
        (VmValue::Int(x), VmValue::Int(y))
        | (VmValue::Int64(x), VmValue::Int64(y))
        | (VmValue::Nativeint(x), VmValue::Nativeint(y)) => {
            Ok(StructuralOrdering::from_ordering(x.cmp(y)))
        }
        (VmValue::Int32(x), VmValue::Int32(y)) => Ok(StructuralOrdering::from_ordering(x.cmp(y))),
        (VmValue::Char(x), VmValue::Char(y)) => Ok(StructuralOrdering::from_ordering(x.cmp(y))),
        (VmValue::String(x), VmValue::String(y)) => Ok(StructuralOrdering::from_ordering(x.cmp(y))),
        (VmValue::Float(x), VmValue::Float(y)) => Ok(compare_f64(*x, *y, policy)),
        (VmValue::Object { oid: ox, .. }, VmValue::Object { oid: oy, .. }) => {
            Ok(StructuralOrdering::from_ordering(ox.cmp(oy)))
        }
        _ => structural_compare_compound(a, b, heap, policy),
    }
}

/// Compares compound/heap-backed [`VmValue`]s sharing the same rank under `policy`.
///
/// # Arguments
/// * `a` - Left compound [`VmValue`].
/// * `b` - Right compound [`VmValue`].
/// * `heap` - VM [`CowHeap`].
/// * `policy` - [`FloatNanPolicy`].
///
/// # Returns
/// [`StructuralOrdering`].
///
/// # Errors
/// Returns [`olang_error::OlangError::VmFunctionalCompare`] if a nested element is functional.
fn structural_compare_compound(
    a: &VmValue,
    b: &VmValue,
    heap: &CowHeap,
    policy: FloatNanPolicy,
) -> olang_error::OlangResult<StructuralOrdering> {
    match (a, b) {
        (VmValue::Tuple(xs), VmValue::Tuple(ys)) => compare_value_slices(xs, ys, heap, policy),
        (
            VmValue::Variant {
                tag: tx,
                payload: px,
            },
            VmValue::Variant {
                tag: ty,
                payload: py,
            },
        ) => {
            if tx != ty {
                return Ok(StructuralOrdering::from_ordering(tx.cmp(ty)));
            }
            compare_opt_payload(px.as_deref(), py.as_deref(), heap, policy)
        }
        (
            VmValue::ExtVariant {
                id: ix,
                payload: px,
                ..
            },
            VmValue::ExtVariant {
                id: iy,
                payload: py,
                ..
            },
        ) => {
            if ix != iy {
                return Ok(StructuralOrdering::from_ordering(ix.0.cmp(&iy.0)));
            }
            compare_opt_payload(px.as_deref(), py.as_deref(), heap, policy)
        }
        (VmValue::ExtCtor { id: ix, .. }, VmValue::ExtCtor { id: iy, .. }) => {
            Ok(StructuralOrdering::from_ordering(ix.0.cmp(&iy.0)))
        }
        (VmValue::Bytes(bx), VmValue::Bytes(by)) => Ok(compare_heap_bytes(*bx, *by, heap)),
        (VmValue::Record(rx), VmValue::Record(ry)) => compare_heap_records(*rx, *ry, heap, policy),
        (VmValue::Array(ax), VmValue::Array(ay)) => compare_heap_arrays(*ax, *ay, heap, policy),
        (VmValue::Lazy(lx), VmValue::Lazy(ly)) => compare_heap_lazies(*lx, *ly, heap, policy),
        (VmValue::Module(mx), VmValue::Module(my)) => compare_value_maps(mx, my, heap, policy),
        _ => Ok(StructuralOrdering::Equal),
    }
}

/// Compares optional constructor payloads under `policy`.
///
/// # Arguments
/// * `px` - Left optional payload.
/// * `py` - Right optional payload.
/// * `heap` - VM [`CowHeap`].
/// * `policy` - [`FloatNanPolicy`].
///
/// # Returns
/// [`StructuralOrdering`].
///
/// # Errors
/// Returns [`olang_error::OlangError::VmFunctionalCompare`] on nested functional values.
fn compare_opt_payload(
    px: Option<&VmValue>,
    py: Option<&VmValue>,
    heap: &CowHeap,
    policy: FloatNanPolicy,
) -> olang_error::OlangResult<StructuralOrdering> {
    match (px, py) {
        (None, None) => Ok(StructuralOrdering::Equal),
        (None, Some(_)) => Ok(StructuralOrdering::Less),
        (Some(_), None) => Ok(StructuralOrdering::Greater),
        (Some(vx), Some(vy)) => structural_compare(vx, vy, heap, policy),
    }
}

/// Lexicographically compares two `[VmValue]` slices under `policy`.
///
/// # Arguments
/// * `xs` - Left slice.
/// * `ys` - Right slice.
/// * `heap` - VM [`CowHeap`].
/// * `policy` - [`FloatNanPolicy`].
///
/// # Returns
/// [`StructuralOrdering`].
///
/// # Errors
/// Returns [`olang_error::OlangError::VmFunctionalCompare`] on nested functional values.
fn compare_value_slices(
    xs: &[VmValue],
    ys: &[VmValue],
    heap: &CowHeap,
    policy: FloatNanPolicy,
) -> olang_error::OlangResult<StructuralOrdering> {
    for (x, y) in xs.iter().zip(ys.iter()) {
        let ord = structural_compare(x, y, heap, policy)?;
        if ord != StructuralOrdering::Equal {
            return Ok(ord);
        }
    }
    Ok(StructuralOrdering::from_ordering(xs.len().cmp(&ys.len())))
}

/// Lexicographically compares two `BTreeMap<String, VmValue>` maps under `policy`.
///
/// # Arguments
/// * `mx` - Left map.
/// * `my` - Right map.
/// * `heap` - VM [`CowHeap`].
/// * `policy` - [`FloatNanPolicy`].
///
/// # Returns
/// [`StructuralOrdering`].
///
/// # Errors
/// Returns [`olang_error::OlangError::VmFunctionalCompare`] on nested functional values.
fn compare_value_maps(
    mx: &BTreeMap<String, VmValue>,
    my: &BTreeMap<String, VmValue>,
    heap: &CowHeap,
    policy: FloatNanPolicy,
) -> olang_error::OlangResult<StructuralOrdering> {
    for ((kx, vx), (ky, vy)) in mx.iter().zip(my.iter()) {
        if kx != ky {
            return Ok(StructuralOrdering::from_ordering(kx.cmp(ky)));
        }
        let vord = structural_compare(vx, vy, heap, policy)?;
        if vord != StructuralOrdering::Equal {
            return Ok(vord);
        }
    }
    Ok(StructuralOrdering::from_ordering(mx.len().cmp(&my.len())))
}

/// Compares two heap `Bytes` buffers by byte contents.
///
/// # Arguments
/// * `bx` - Left [`HeapId`].
/// * `by` - Right [`HeapId`].
/// * `heap` - VM [`CowHeap`].
///
/// # Returns
/// [`StructuralOrdering`].
fn compare_heap_bytes(bx: HeapId, by: HeapId, heap: &CowHeap) -> StructuralOrdering {
    let ix = usize::try_from(bx.0).unwrap_or(usize::MAX);
    let iy = usize::try_from(by.0).unwrap_or(usize::MAX);
    if let (Some(HeapCell::Bytes(sx)), Some(HeapCell::Bytes(sy))) = (heap.get(ix), heap.get(iy)) {
        StructuralOrdering::from_ordering(sx.cmp(sy))
    } else {
        StructuralOrdering::from_ordering(bx.0.cmp(&by.0))
    }
}

/// Compares two heap `Record` cells structurally under `policy`.
///
/// # Arguments
/// * `rx` - Left [`HeapId`].
/// * `ry` - Right [`HeapId`].
/// * `heap` - VM [`CowHeap`].
/// * `policy` - [`FloatNanPolicy`].
///
/// # Returns
/// [`StructuralOrdering`].
///
/// # Errors
/// Returns [`olang_error::OlangError::VmFunctionalCompare`] on nested functional values.
fn compare_heap_records(
    rx: HeapId,
    ry: HeapId,
    heap: &CowHeap,
    policy: FloatNanPolicy,
) -> olang_error::OlangResult<StructuralOrdering> {
    let ix = usize::try_from(rx.0).unwrap_or(usize::MAX);
    let iy = usize::try_from(ry.0).unwrap_or(usize::MAX);
    if let (Some(HeapCell::Record(fx)), Some(HeapCell::Record(fy))) = (heap.get(ix), heap.get(iy)) {
        compare_value_maps(fx, fy, heap, policy)
    } else {
        Ok(StructuralOrdering::from_ordering(rx.0.cmp(&ry.0)))
    }
}

/// Compares two heap `Array` (or `Bigarray`) cells structurally under `policy`.
///
/// # Arguments
/// * `ax` - Left [`HeapId`].
/// * `ay` - Right [`HeapId`].
/// * `heap` - VM [`CowHeap`].
/// * `policy` - [`FloatNanPolicy`].
///
/// # Returns
/// [`StructuralOrdering`].
///
/// # Errors
/// Returns [`olang_error::OlangError::VmFunctionalCompare`] on nested functional values.
fn compare_heap_arrays(
    ax: HeapId,
    ay: HeapId,
    heap: &CowHeap,
    policy: FloatNanPolicy,
) -> olang_error::OlangResult<StructuralOrdering> {
    let ix = usize::try_from(ax.0).unwrap_or(usize::MAX);
    let iy = usize::try_from(ay.0).unwrap_or(usize::MAX);
    match (heap.get(ix), heap.get(iy)) {
        (Some(HeapCell::Array(sx)), Some(HeapCell::Array(sy))) => {
            compare_value_slices(sx, sy, heap, policy)
        }
        (Some(HeapCell::Bigarray(bx)), Some(HeapCell::Bigarray(by))) => {
            if bx.dims != by.dims {
                return Ok(StructuralOrdering::from_ordering(bx.dims.cmp(&by.dims)));
            }
            compare_value_slices(&bx.data, &by.data, heap, policy)
        }
        _ => Ok(StructuralOrdering::from_ordering(ax.0.cmp(&ay.0))),
    }
}

/// Compares two `Lazy` cells when both are already forced, or raises [`olang_error::OlangError::VmFunctionalCompare`].
///
/// # Arguments
/// * `lx` - Left [`HeapId`].
/// * `ly` - Right [`HeapId`].
/// * `heap` - VM [`CowHeap`].
/// * `policy` - [`FloatNanPolicy`].
///
/// # Returns
/// [`StructuralOrdering`].
///
/// # Errors
/// Returns [`olang_error::OlangError::VmFunctionalCompare`] on unforced lazy thunks or functional payloads.
fn compare_heap_lazies(
    lx: HeapId,
    ly: HeapId,
    heap: &CowHeap,
    policy: FloatNanPolicy,
) -> olang_error::OlangResult<StructuralOrdering> {
    let ix = usize::try_from(lx.0).unwrap_or(usize::MAX);
    let iy = usize::try_from(ly.0).unwrap_or(usize::MAX);
    match (heap.get(ix), heap.get(iy)) {
        (
            Some(HeapCell::Lazy(LazyState::Evaluated(vx))),
            Some(HeapCell::Lazy(LazyState::Evaluated(vy))),
        ) => structural_compare(vx, vy, heap, policy),
        (Some(HeapCell::Lazy(LazyState::Unevaluated(_))), _)
        | (_, Some(HeapCell::Lazy(LazyState::Unevaluated(_)))) => {
            Err(olang_error::OlangError::VmFunctionalCompare {
                detail: "compare: functional value",
            })
        }
        _ => Ok(StructuralOrdering::from_ordering(lx.0.cmp(&ly.0))),
    }
}

/// Evaluates OCaml physical identity (`==`) across immediate scalars, heap handles, and object `oid`s.
///
/// # Arguments
/// * `a` - Left [`VmValue`].
/// * `b` - Right [`VmValue`].
///
/// # Returns
/// `true` iff `a` and `b` share identical immediate representations or heap identity.
#[must_use]
pub fn phys_equal_values(a: &VmValue, b: &VmValue) -> bool {
    match (a, b) {
        (VmValue::Unit, VmValue::Unit) => true,
        (VmValue::Bool(x), VmValue::Bool(y)) => x == y,
        (VmValue::Int(x), VmValue::Int(y))
        | (VmValue::Int64(x), VmValue::Int64(y))
        | (VmValue::Nativeint(x), VmValue::Nativeint(y)) => x == y,
        (VmValue::Int32(x), VmValue::Int32(y)) => x == y,
        (VmValue::Char(x), VmValue::Char(y)) => x == y,
        (
            VmValue::Variant {
                tag: tx,
                payload: None,
            },
            VmValue::Variant {
                tag: ty,
                payload: None,
            },
        ) => tx == ty,
        (VmValue::ExtCtor { id: ix, .. }, VmValue::ExtCtor { id: iy, .. })
        | (
            VmValue::ExtVariant {
                id: ix,
                payload: None,
                ..
            },
            VmValue::ExtVariant {
                id: iy,
                payload: None,
                ..
            },
        ) => ix == iy,
        (VmValue::Object { oid: ox, .. }, VmValue::Object { oid: oy, .. }) => ox == oy,
        (VmValue::Record(x), VmValue::Record(y))
        | (VmValue::Array(x), VmValue::Array(y))
        | (VmValue::Bytes(x), VmValue::Bytes(y))
        | (VmValue::Lazy(x), VmValue::Lazy(y))
        | (VmValue::Continuation(x), VmValue::Continuation(y))
        | (VmValue::ShallowCont(x), VmValue::ShallowCont(y)) => x == y,
        _ => false,
    }
}

/// Computes a seeded 30-bit positive OCaml structural hash (`Hashtbl.seeded_hash` / `Hashtbl.hash`).
///
/// Delegates Murmur3-32 mixing and canonical IEEE-754 float normalization directly to `olang-rt`.
///
/// # Arguments
/// * `seed` - 32-bit hash seed (`0` for `Hashtbl.hash`).
/// * `val` - [`VmValue`] to hash.
/// * `heap` - VM [`CowHeap`].
///
/// # Returns
/// Non-negative 30-bit integer hash matching OCaml `Hashtbl.seeded_hash`.
#[must_use]
pub fn seeded_structural_hash(seed: u32, val: &VmValue, heap: &CowHeap) -> i64 {
    let h = mix_value_hash(seed, val, heap, 0);
    i64::from(h & 0x3FFF_FFFF_u32)
}

/// Recursively mixes `val` into Murmur3 accumulator `acc` up to `depth <= 8`.
///
/// # Arguments
/// * `acc` - Running 32-bit hash state.
/// * `val` - [`VmValue`] node.
/// * `heap` - VM [`CowHeap`].
/// * `depth` - Traversal depth.
///
/// # Returns
/// Updated 32-bit hash state.
fn mix_value_hash(acc: u32, val: &VmValue, heap: &CowHeap, depth: usize) -> u32 {
    if depth > 8 {
        return acc;
    }
    let next_d = depth.saturating_add(1);
    match val {
        VmValue::Unit => hash_immediate_u30(acc, 0),
        VmValue::Bool(b) => hash_immediate_u30(acc, u64::from(*b)),
        VmValue::Char(c) => hash_immediate_u30(acc, u64::from(*c)),
        VmValue::Int(n) | VmValue::Int64(n) | VmValue::Nativeint(n) => {
            murmur3_hash_bytes(acc, &n.to_le_bytes())
        }
        VmValue::Int32(n) => murmur3_hash_bytes(acc, &n.to_le_bytes()),
        VmValue::Float(f) => murmur3_hash_bytes(acc, &canonical_float_hash_bits(*f).to_le_bytes()),
        VmValue::String(s) => murmur3_hash_bytes(acc, s.as_bytes()),
        VmValue::Bytes(hid) => {
            let idx = usize::try_from(hid.0).unwrap_or(usize::MAX);
            if let Some(HeapCell::Bytes(bs)) = heap.get(idx) {
                murmur3_hash_bytes(acc, bs)
            } else {
                hash_immediate_u30(acc, u64::from(hid.0))
            }
        }
        VmValue::Object { oid, .. } => hash_immediate_u30(acc, *oid),
        VmValue::Tuple(items) => {
            let mut h = acc;
            for item in items.iter().take(16) {
                h = mix_value_hash(h, item, heap, next_d);
            }
            h
        }
        VmValue::Variant { tag, payload } => {
            let h = murmur3_hash_bytes(acc, tag.as_bytes());
            payload
                .as_deref()
                .map_or(h, |p| mix_value_hash(h, p, heap, next_d))
        }
        VmValue::ExtCtor { id, .. } => hash_immediate_u30(acc, id.0),
        VmValue::ExtVariant { id, payload, .. } => {
            let h = hash_immediate_u30(acc, id.0);
            payload
                .as_deref()
                .map_or(h, |p| mix_value_hash(h, p, heap, next_d))
        }
        VmValue::Record(hid) => {
            let idx = usize::try_from(hid.0).unwrap_or(usize::MAX);
            let mut h = acc;
            if let Some(HeapCell::Record(m)) = heap.get(idx) {
                for v in m.values().take(16) {
                    h = mix_value_hash(h, v, heap, next_d);
                }
            }
            h
        }
        VmValue::Array(hid) => {
            let idx = usize::try_from(hid.0).unwrap_or(usize::MAX);
            let mut h = acc;
            if let Some(HeapCell::Array(elems)) = heap.get(idx) {
                for v in elems.iter().take(16) {
                    h = mix_value_hash(h, v, heap, next_d);
                }
            }
            h
        }
        VmValue::Lazy(_)
        | VmValue::Continuation(_)
        | VmValue::ShallowCont(_)
        | VmValue::Closure { .. }
        | VmValue::Builtin { .. }
        | VmValue::PrintfAccum { .. }
        | VmValue::Module(_) => acc,
    }
}
