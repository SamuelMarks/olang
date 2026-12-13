// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Polymorphic structural comparison, IEEE equality, and Murmur3-32 seeded hashing.
//!
//! Implements `caml_compare`, `caml_equal`, and `caml_hash` for `olang-rt`.

use core::ffi::{CStr, c_void};
use std::collections::{BTreeSet, VecDeque};
use std::ffi::c_char;

use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::{BlockTag, OcamlInt63};

use crate::domain::AbiPtr64;
use crate::value::{CONT_TAG_BYTE, RuntimeValue};

/// Sentinel returned by `custom_operations::compare` when operands are IEEE-unordered (`NaN`).
pub const CAML_CUSTOM_UNORDERED: i32 = i32::MIN;

/// C-ABI `struct custom_fixed_length` matching `<caml/custom.h>`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CustomFixedLength {
    /// Serialized byte size on 32-bit architectures.
    pub bsize_32: i64,
    /// Serialized byte size on 64-bit architectures.
    pub bsize_64: i64,
}

/// C-ABI `struct custom_operations` virtual method table matching `<caml/custom.h>`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CustomOperations {
    /// NUL-terminated custom type identifier (e.g. `"_i"`, `"_j"`, `"_n"`).
    pub identifier: *const c_char,
    /// Optional GC sweep finalizer (`void (*finalize)(value v)`).
    pub finalize: Option<unsafe extern "C" fn(i64)>,
    /// Optional structural comparison hook (`int (*compare)(value v1, value v2)`).
    pub compare: Option<unsafe extern "C" fn(i64, i64) -> i32>,
    /// Optional structural hash hook (`intnat (*hash)(value v)`).
    pub hash: Option<unsafe extern "C" fn(i64) -> i64>,
    /// Optional `Marshal` serializer hook (`void (*serialize)(value v, uintnat *b32, uintnat *b64)`).
    pub serialize: Option<unsafe extern "C" fn(i64, *mut u64, *mut u64)>,
    /// Optional `Marshal` deserializer hook (`uintnat (*deserialize)(void *dst)`).
    pub deserialize: Option<unsafe extern "C" fn(*mut c_void) -> u64>,
    /// Optional cross-type scalar comparison hook (`int (*compare_ext)(value v1, value v2)`).
    pub compare_ext: Option<unsafe extern "C" fn(i64, i64) -> i32>,
    /// Optional fixed serialized byte-length descriptor.
    pub fixed_length: *const CustomFixedLength,
}

// SAFETY: `CustomOperations` vtables live in static read-only storage and contain thread-safe C hooks.
unsafe impl Sync for CustomOperations {}
// SAFETY: Static `CustomOperations` descriptors can be shared across domains.
unsafe impl Send for CustomOperations {}

/// Four-valued comparison outcome supporting both total order (`caml_compare`) and IEEE `NaN` (`caml_equal`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StructuralOrdering {
    /// Left operand is strictly less than right operand (`-1`).
    Less,
    /// Left and right operands are structurally equal (`0`).
    Equal,
    /// Left operand is strictly greater than right operand (`+1`).
    Greater,
    /// Operands are unordered due to IEEE-754 `NaN` (`caml_custom_unordered`).
    Unordered,
}

impl StructuralOrdering {
    /// Converts a standard total [`core::cmp::Ordering`] into [`Self`].
    ///
    /// # Arguments
    /// * `ord` - Standard three-way [`core::cmp::Ordering`].
    ///
    /// # Returns
    /// Corresponding [`StructuralOrdering`].
    #[must_use]
    pub const fn from_ordering(ord: core::cmp::Ordering) -> Self {
        match ord {
            core::cmp::Ordering::Less => Self::Less,
            core::cmp::Ordering::Equal => Self::Equal,
            core::cmp::Ordering::Greater => Self::Greater,
        }
    }

    /// Converts a signed integer result (`< 0`, `0`, `> 0`, or [`CAML_CUSTOM_UNORDERED`]) into [`Self`].
    ///
    /// # Arguments
    /// * `cmp` - Signed integer comparison code.
    ///
    /// # Returns
    /// Corresponding [`StructuralOrdering`].
    #[must_use]
    pub const fn from_c_int(cmp: i32) -> Self {
        if cmp == CAML_CUSTOM_UNORDERED {
            Self::Unordered
        } else if cmp < 0 {
            Self::Less
        } else if cmp > 0 {
            Self::Greater
        } else {
            Self::Equal
        }
    }

    /// Converts a total-order [`StructuralOrdering`] into `-1`, `0`, or `+1`.
    ///
    /// # Returns
    /// `-1` for `Less`/`Unordered`, `0` for `Equal`, `+1` for `Greater`.
    #[must_use]
    pub const fn to_total_i64(self) -> i64 {
        match self {
            Self::Less | Self::Unordered => -1,
            Self::Equal => 0,
            Self::Greater => 1,
        }
    }
}

/// Mode controlling `NaN` treatment in [`compare_values`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatNanPolicy {
    /// Total ordering (`caml_compare`): `NaN == NaN` and `NaN < -infinity`.
    TotalOrder,
    /// IEEE-754 ordering (`=`, `<`, `<=`, `>`, `>=`): any `NaN` comparison yields [`StructuralOrdering::Unordered`].
    Ieee754,
}

/// Compares two `f64` values according to `policy`.
///
/// # Arguments
/// * `lhs` - First float.
/// * `rhs` - Second float.
/// * `policy` - [`FloatNanPolicy::TotalOrder`] or [`FloatNanPolicy::Ieee754`].
///
/// # Returns
/// [`StructuralOrdering`].
#[must_use]
pub fn compare_f64(lhs: f64, rhs: f64, policy: FloatNanPolicy) -> StructuralOrdering {
    lhs.partial_cmp(&rhs).map_or_else(
        || match policy {
            FloatNanPolicy::Ieee754 => StructuralOrdering::Unordered,
            FloatNanPolicy::TotalOrder => match (lhs.is_nan(), rhs.is_nan()) {
                (true, true) => StructuralOrdering::Equal,
                (true, false) => StructuralOrdering::Less,
                (false, _) => StructuralOrdering::Greater,
            },
        },
        StructuralOrdering::from_ordering,
    )
}

/// Assigns a canonical rank to block tags when comparing heterogeneous blocks structurally.
///
/// # Arguments
/// * `tag` - [`BlockTag`].
///
/// # Returns
/// Monotonic `u8` tag byte.
#[must_use]
const fn canonical_tag_rank(tag: BlockTag) -> u8 {
    tag.to_byte()
}

/// Compares two `Custom_tag` (`255`) blocks via their `CustomOperations` vtables.
///
/// # Arguments
/// * `v1` - Left `Custom_tag` [`RuntimeValue`].
/// * `v2` - Right `Custom_tag` [`RuntimeValue`].
/// * `policy` - [`FloatNanPolicy`].
///
/// # Returns
/// [`StructuralOrdering`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] (`Invalid_argument "compare: abstract value"`) if `ops` is null or lacks `compare`.
///
/// # Safety
/// Caller must ensure `v1` and `v2` are live `Custom_tag` blocks (`wosize >= 1`) with valid `CustomOperations` pointers.
unsafe fn compare_custom_blocks(
    v1: RuntimeValue,
    v2: RuntimeValue,
    policy: FloatNanPolicy,
) -> OlangResult<StructuralOrdering> {
    let p1 = v1.as_block_ptr()?;
    let p2 = v2.as_block_ptr()?;
    // SAFETY: Caller guarantees word 0 of each `Custom_tag` block holds `*const CustomOperations`.
    let ops1 = AbiPtr64::<CustomOperations>::from_raw_u64(unsafe { p1.read() }).as_const_ptr();
    // SAFETY: Same for `p2`.
    let ops2 = AbiPtr64::<CustomOperations>::from_raw_u64(unsafe { p2.read() }).as_const_ptr();
    if ops1.is_null() || ops2.is_null() {
        return Err(OlangError::RuntimeFault {
            subsystem: "compare",
            reason: String::from("compare: Custom_tag block has null custom_operations"),
        });
    }
    if !core::ptr::eq(ops1, ops2) {
        // Compare distinct custom types deterministically by their NUL-terminated `identifier` strings!
        // SAFETY: Valid `CustomOperations` tables carry non-null NUL-terminated `identifier` strings.
        let id1 = unsafe { (*ops1).identifier };
        // SAFETY: Same for `ops2`.
        let id2 = unsafe { (*ops2).identifier };
        if id1.is_null() || id2.is_null() {
            return Err(OlangError::RuntimeFault {
                subsystem: "compare",
                reason: String::from("compare: custom_operations has null identifier"),
            });
        }
        // SAFETY: Both `id1` and `id2` are valid NUL-terminated C strings.
        let s1 = unsafe { CStr::from_ptr(id1).to_bytes() };
        // SAFETY: Same for `id2`.
        let s2 = unsafe { CStr::from_ptr(id2).to_bytes() };
        return Ok(StructuralOrdering::from_ordering(s1.cmp(s2)));
    }
    // SAFETY: `ops1` was checked non-null.
    let Some(cmp_fn) = (unsafe { (*ops1).compare }) else {
        return Err(OlangError::RuntimeFault {
            subsystem: "compare",
            reason: String::from("compare: abstract value"),
        });
    };
    let raw1 = v1.raw().cast_signed();
    let raw2 = v2.raw().cast_signed();
    // SAFETY: `v1` and `v2` share the same `CustomOperations` vtable `ops1`.
    let c_res = unsafe { cmp_fn(raw1, raw2) };
    if c_res == CAML_CUSTOM_UNORDERED && policy == FloatNanPolicy::TotalOrder {
        Ok(StructuralOrdering::Less)
    } else {
        Ok(StructuralOrdering::from_c_int(c_res))
    }
}

/// Inline capacity (in pairs) for zero-allocation structural comparison worklist and cycle tracking.
const INLINE_COMPARE_PAIR_CAP: usize = 16;

/// Stack-first DFS worklist avoiding heap `Vec` allocation when active comparison depth is `<= N`.
struct InlineCompareStack<const N: usize> {
    /// Fixed stack-resident pair buffer.
    inline: [(RuntimeValue, RuntimeValue); N],
    /// Number of active pairs stored in `inline` (`0..=N`).
    inline_len: usize,
    /// Heap overflow stack used only when active DFS depth exceeds `N`.
    overflow: Vec<(RuntimeValue, RuntimeValue)>,
}

impl<const N: usize> InlineCompareStack<N> {
    /// Creates an empty zero-allocation [`InlineCompareStack`].
    ///
    /// # Returns
    /// Empty stack with `0` heap allocations.
    const fn new() -> Self {
        Self {
            inline: [(RuntimeValue::UNIT, RuntimeValue::UNIT); N],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    /// Pushes `pair` onto the comparison DFS stack.
    ///
    /// # Arguments
    /// * `pair` - `(lhs, rhs)` [`RuntimeValue`] pair to compare.
    fn push(&mut self, pair: (RuntimeValue, RuntimeValue)) {
        if self.overflow.is_empty()
            && let Some(slot) = self.inline.get_mut(self.inline_len)
        {
            *slot = pair;
            self.inline_len = self.inline_len.saturating_add(1);
        } else {
            self.overflow.push(pair);
        }
    }

    /// Pops the most recently pushed `(lhs, rhs)` pair from the stack.
    ///
    /// # Returns
    /// `Some((lhs, rhs))` if non-empty, or `None`.
    fn pop(&mut self) -> Option<(RuntimeValue, RuntimeValue)> {
        if let Some(pair) = self.overflow.pop() {
            Some(pair)
        } else if self.inline_len > 0 {
            self.inline_len = self.inline_len.saturating_sub(1);
            self.inline.get(self.inline_len).copied()
        } else {
            None
        }
    }
}

/// Stack-first visited `(lhs_raw, rhs_raw)` pair set that tracks up to `N` block pairs inline
/// on the stack before falling back to a heap [`BTreeSet`] for deep or cyclic graphs.
struct InlineVisitedPairs<const N: usize> {
    /// Stack-resident array holding the first `N` visited block pairs.
    inline: [(u64, u64); N],
    /// Number of populated entries in `inline` (`0..=N`).
    inline_len: usize,
    /// Lazy [`BTreeSet`] allocated only when more than `N` distinct pairs are visited.
    overflow: Option<BTreeSet<(u64, u64)>>,
}

impl<const N: usize> InlineVisitedPairs<N> {
    /// Creates an empty zero-allocation [`InlineVisitedPairs`] tracker.
    ///
    /// # Returns
    /// Empty visited-pair tracker.
    const fn new() -> Self {
        Self {
            inline: [(0, 0); N],
            inline_len: 0,
            overflow: None,
        }
    }

    /// Records `pair` if not yet visited.
    ///
    /// # Arguments
    /// * `pair` - Raw `(lhs_addr, rhs_addr)` heap block pair.
    ///
    /// # Returns
    /// `true` if `pair` was newly inserted, or `false` if already visited (cycle/DAG confluence).
    fn insert(&mut self, pair: (u64, u64)) -> bool {
        let active_inline = self.inline.get(..self.inline_len).unwrap_or(&[]);
        if active_inline.contains(&pair) {
            return false;
        }
        if let Some(set) = self.overflow.as_mut() {
            return set.insert(pair);
        }
        if let Some(slot) = self.inline.get_mut(self.inline_len) {
            *slot = pair;
            self.inline_len = self.inline_len.saturating_add(1);
            return true;
        }
        let mut set = BTreeSet::new();
        let _ = set.insert(pair);
        self.overflow = Some(set);
        true
    }
}

/// Pair of live heap blocks sharing `tag` during [`compare_values`].
#[derive(Clone, Copy)]
struct SameTagBlockPair {
    /// Left block [`RuntimeValue`].
    a: RuntimeValue,
    /// Payload word count of `a`.
    wosize_a: u64,
    /// Shared [`BlockTag`] of `a` (or [`BlockTag::Forward`]).
    tag_a: BlockTag,
    /// Right block [`RuntimeValue`].
    b: RuntimeValue,
    /// Payload word count of `b`.
    wosize_b: u64,
}

/// Compares two live heap blocks `pair.a` and `pair.b` known to share `pair.tag_a`.
///
/// # Arguments
/// * `pair` - [`SameTagBlockPair`] descriptor.
/// * `policy` - [`FloatNanPolicy`].
/// * `stack` - Stack-first DFS comparison worklist.
/// * `visited_pairs` - Stack-first cycle-detection pair set.
///
/// # Returns
/// `Some(ord)` when a decisive inequality/unordered result is found, or `None` to continue DFS.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on functional, continuation, lazy, or abstract values.
///
/// # Safety
/// Caller must ensure `pair.a` and `pair.b` are live heap blocks matching `pair`.
unsafe fn compare_same_tag_blocks(
    pair: SameTagBlockPair,
    policy: FloatNanPolicy,
    stack: &mut InlineCompareStack<INLINE_COMPARE_PAIR_CAP>,
    visited_pairs: &mut InlineVisitedPairs<INLINE_COMPARE_PAIR_CAP>,
) -> OlangResult<Option<StructuralOrdering>> {
    let SameTagBlockPair {
        a,
        wosize_a,
        tag_a,
        b,
        wosize_b,
    } = pair;
    match tag_a {
        BlockTag::Forward => {
            // SAFETY: `a` is a live `Forward_tag` block.
            let target_a = unsafe { a.shortcut_forward()? };
            stack.push((target_a, b));
            Ok(None)
        }
        BlockTag::Closure | BlockTag::Infix => Err(OlangError::RuntimeFault {
            subsystem: "compare",
            reason: String::from("compare: functional value"),
        }),
        BlockTag::Structured(CONT_TAG_BYTE) => Err(OlangError::RuntimeFault {
            subsystem: "compare",
            reason: String::from("compare: continuation value"),
        }),
        BlockTag::AbstractNoScan | BlockTag::Lazy => Err(OlangError::RuntimeFault {
            subsystem: "compare",
            reason: String::from("compare: abstract value"),
        }),
        BlockTag::Double => {
            // SAFETY: Both `a` and `b` have `Double_tag`.
            let fa = unsafe { a.read_double()? };
            // SAFETY: Same for `b`.
            let fb = unsafe { b.read_double()? };
            let ord = compare_f64(fa, fb, policy);
            Ok((ord != StructuralOrdering::Equal).then_some(ord))
        }
        BlockTag::DoubleArray => {
            if wosize_a != wosize_b {
                return Ok(Some(if wosize_a < wosize_b {
                    StructuralOrdering::Less
                } else {
                    StructuralOrdering::Greater
                }));
            }
            let len = usize::try_from(wosize_a).unwrap_or(0);
            let mut idx = 0_usize;
            while idx < len {
                // SAFETY: `idx < len` on both `Double_array_tag` blocks.
                let fa = unsafe { a.read_double_field(idx)? };
                // SAFETY: Same for `b`.
                let fb = unsafe { b.read_double_field(idx)? };
                let ord = compare_f64(fa, fb, policy);
                if ord != StructuralOrdering::Equal {
                    return Ok(Some(ord));
                }
                idx = idx.saturating_add(1);
            }
            Ok(None)
        }
        BlockTag::String => {
            // SAFETY: Both `a` and `b` have `String_tag`.
            let sa = unsafe { a.string_bytes()? };
            // SAFETY: Same for `b`.
            let sb = unsafe { b.string_bytes()? };
            Ok(match sa.cmp(sb) {
                core::cmp::Ordering::Less => Some(StructuralOrdering::Less),
                core::cmp::Ordering::Greater => Some(StructuralOrdering::Greater),
                core::cmp::Ordering::Equal => None,
            })
        }
        BlockTag::Object => {
            // SAFETY: Both `a` and `b` have `Object_tag`.
            let (_, oid_a) = unsafe { a.read_object_header_fields()? };
            // SAFETY: Same for `b`.
            let (_, oid_b) = unsafe { b.read_object_header_fields()? };
            Ok(match oid_a.raw().cmp(&oid_b.raw()) {
                core::cmp::Ordering::Less => Some(StructuralOrdering::Less),
                core::cmp::Ordering::Greater => Some(StructuralOrdering::Greater),
                core::cmp::Ordering::Equal => None,
            })
        }
        BlockTag::Custom => {
            // SAFETY: Both `a` and `b` have `Custom_tag`.
            let ord = unsafe { compare_custom_blocks(a, b, policy)? };
            Ok((ord != StructuralOrdering::Equal).then_some(ord))
        }
        BlockTag::Structured(_) => {
            if wosize_a != wosize_b {
                return Ok(Some(if wosize_a < wosize_b {
                    StructuralOrdering::Less
                } else {
                    StructuralOrdering::Greater
                }));
            }
            if visited_pairs.insert((a.raw(), b.raw())) {
                let len = usize::try_from(wosize_a).unwrap_or(0);
                let mut idx = len;
                while idx > 0 {
                    idx = idx.saturating_sub(1);
                    // SAFETY: `idx < len` on structured blocks `a` and `b`.
                    let fa = unsafe { a.read_field(idx)? };
                    // SAFETY: Same for `b`.
                    let fb = unsafe { b.read_field(idx)? };
                    stack.push((fa, fb));
                }
            }
            Ok(None)
        }
    }
}

/// Performs cycle-safe iterative structural comparison of `left` and `right` under `policy`.
///
/// - Handles immediates (`OcamlInt63` signed order), `Forward_tag` (`250`) transparent dereferencing,
///   `Double_tag` (`253`), `Double_array_tag` (`254`), `String_tag` (`252`), `Object_tag` (`248` by `oid`),
///   `Custom_tag` (`255` via `ops->compare` / `ops->compare_ext`), and structured blocks (`0..=244`).
/// - Raises [`OlangError::RuntimeFault`] (`"compare: functional value"`) on `Closure_tag` (`247`),
///   `Infix_tag` (`249`), or `Cont_tag` (`245`), and `"compare: abstract value"` on `Abstract_tag` (`251`).
/// - Terminates on cyclic object graphs via a visited `(addr1, addr2)` pair set!
///
/// # Arguments
/// * `left` - Left [`RuntimeValue`].
/// * `right` - Right [`RuntimeValue`].
/// * `policy` - [`FloatNanPolicy::TotalOrder`] (`caml_compare`) or [`FloatNanPolicy::Ieee754`] (`caml_equal`).
///
/// # Returns
/// [`StructuralOrdering`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on functional/abstract values or malformed headers.
///
/// # Safety
/// Caller must ensure `left`, `right`, and all reachable heap blocks are valid live [`RuntimeValue`]s.
pub unsafe fn compare_values(
    left: RuntimeValue,
    right: RuntimeValue,
    policy: FloatNanPolicy,
) -> OlangResult<StructuralOrdering> {
    let la = left.raw();
    let rb = right.raw();
    if ((la & rb) & 1) != 0 {
        if la == rb {
            return Ok(StructuralOrdering::Equal);
        }
        return Ok(if la.cast_signed() < rb.cast_signed() {
            StructuralOrdering::Less
        } else {
            StructuralOrdering::Greater
        });
    }
    if la == rb && policy == FloatNanPolicy::TotalOrder {
        return Ok(StructuralOrdering::Equal);
    }
    // SAFETY: Caller upholds `compare_values` liveness invariants.
    unsafe { compare_values_slow(left, right, policy) }
}

/// Iterative graph-walking fallback for [`compare_values`] when at least one operand is a heap block.
///
/// # Arguments
/// * `left` - Left [`RuntimeValue`].
/// * `right` - Right [`RuntimeValue`].
/// * `policy` - [`FloatNanPolicy`] (`TotalOrder` vs `Ieee754`).
///
/// # Returns
/// [`StructuralOrdering`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on functional/abstract values or malformed headers.
///
/// # Safety
/// Caller must ensure `left`, `right`, and all reachable heap blocks are valid live [`RuntimeValue`]s.
unsafe fn compare_values_slow(
    left: RuntimeValue,
    right: RuntimeValue,
    policy: FloatNanPolicy,
) -> OlangResult<StructuralOrdering> {
    let mut next_pair: Option<(RuntimeValue, RuntimeValue)> = Some((left, right));
    let mut stack = InlineCompareStack::<INLINE_COMPARE_PAIR_CAP>::new();
    let mut visited_pairs = InlineVisitedPairs::<INLINE_COMPARE_PAIR_CAP>::new();

    while let Some((a, b)) = next_pair.take().or_else(|| stack.pop()) {
        let ra = a.raw();
        let rb_cur = b.raw();
        if ra == rb_cur && ((ra & 1) != 0 || policy == FloatNanPolicy::TotalOrder) {
            continue;
        }

        match (a.is_immediate(), b.is_immediate()) {
            (true, true) => {
                let ia = a.to_int63()?.raw();
                let ib = b.to_int63()?.raw();
                return Ok(if ia < ib {
                    StructuralOrdering::Less
                } else {
                    StructuralOrdering::Greater
                });
            }
            (true, false) => {
                // SAFETY: `b` is a live block.
                let hb = unsafe { b.read_header()? };
                if hb.tag == BlockTag::Forward {
                    // SAFETY: `b` is a live `Forward_tag` block.
                    stack.push((a, unsafe { b.shortcut_forward()? }));
                    continue;
                }
                if hb.tag == BlockTag::Custom {
                    let pb = b.as_block_ptr()?;
                    // SAFETY: Word 0 of `Custom_tag` holds `*const CustomOperations`.
                    let ops = AbiPtr64::<CustomOperations>::from_raw_u64(unsafe { pb.read() })
                        .as_const_ptr();
                    if !ops.is_null()
                        // SAFETY: `ops` is non-null.
                        && let Some(ext_fn) = unsafe { (*ops).compare_ext }
                    {
                        let ca = a.raw().cast_signed();
                        let cb = b.raw().cast_signed();
                        // SAFETY: Invoking registered `compare_ext(imm, custom)`.
                        return Ok(StructuralOrdering::from_c_int(unsafe { ext_fn(ca, cb) }));
                    }
                }
                return Ok(StructuralOrdering::Less);
            }
            (false, true) => {
                // SAFETY: `a` is a live block.
                let ha = unsafe { a.read_header()? };
                if ha.tag == BlockTag::Forward {
                    // SAFETY: `a` is a live `Forward_tag` block.
                    stack.push((unsafe { a.shortcut_forward()? }, b));
                    continue;
                }
                if ha.tag == BlockTag::Custom {
                    let pa = a.as_block_ptr()?;
                    // SAFETY: Word 0 of `Custom_tag` holds `*const CustomOperations`.
                    let ops = AbiPtr64::<CustomOperations>::from_raw_u64(unsafe { pa.read() })
                        .as_const_ptr();
                    if !ops.is_null()
                        // SAFETY: `ops` is non-null.
                        && let Some(ext_fn) = unsafe { (*ops).compare_ext }
                    {
                        let ca = a.raw().cast_signed();
                        let cb = b.raw().cast_signed();
                        // SAFETY: Invoking registered `compare_ext(custom, imm)`.
                        return Ok(StructuralOrdering::from_c_int(unsafe { ext_fn(ca, cb) }));
                    }
                }
                return Ok(StructuralOrdering::Greater);
            }
            (false, false) => {}
        }

        // SAFETY: Both `a` and `b` are live blocks.
        let ha = unsafe { a.read_header()? };
        // SAFETY: Same for `b`.
        let hb = unsafe { b.read_header()? };

        if hb.tag == BlockTag::Forward {
            // SAFETY: `b` is a live `Forward_tag` block.
            stack.push((a, unsafe { b.shortcut_forward()? }));
            continue;
        }

        let ra = canonical_tag_rank(ha.tag);
        let rb = canonical_tag_rank(hb.tag);
        if ha.tag != BlockTag::Forward && ra != rb {
            return Ok(if ra < rb {
                StructuralOrdering::Less
            } else {
                StructuralOrdering::Greater
            });
        }

        // SAFETY: `a` and `b` are live blocks with headers `ha` and `hb`.
        if let Some(ord) = unsafe {
            compare_same_tag_blocks(
                SameTagBlockPair {
                    a,
                    wosize_a: ha.wosize_words,
                    tag_a: ha.tag,
                    b,
                    wosize_b: hb.wosize_words,
                },
                policy,
                &mut stack,
                &mut visited_pairs,
            )?
        } {
            return Ok(ord);
        }
    }

    Ok(StructuralOrdering::Equal)
}

/// Mixes a single 32-bit word `k` into Murmur3-32 hash state `h`.
///
/// # Arguments
/// * `h` - Current 32-bit hash accumulator.
/// * `k` - 32-bit input word.
///
/// # Returns
/// Updated 32-bit hash state.
#[must_use]
const fn murmur3_mix(h: u32, k: u32) -> u32 {
    let k1 = k
        .wrapping_mul(0xcc9e_2d51)
        .rotate_left(15)
        .wrapping_mul(0x1b87_3593);
    (h ^ k1)
        .rotate_left(13)
        .wrapping_mul(5)
        .wrapping_add(0xe654_6b64)
}

/// Mixes a 64-bit word `w` as two 32-bit lanes into Murmur3-32 hash state `h`.
///
/// # Arguments
/// * `h` - Current 32-bit hash accumulator.
/// * `w` - 64-bit input word.
///
/// # Returns
/// Updated 32-bit hash state.
#[must_use]
const fn murmur3_mix_u64(h: u32, w: u64) -> u32 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = w.to_le_bytes();
    let lo = u32::from_le_bytes([b0, b1, b2, b3]);
    let hi = u32::from_le_bytes([b4, b5, b6, b7]);
    murmur3_mix(murmur3_mix(h, lo), hi)
}

/// Applies the Murmur3-32 finalization avalanche.
///
/// # Arguments
/// * `mut_h` - Mixed 32-bit accumulator.
///
/// # Returns
/// Avalanched 32-bit unsigned hash.
#[must_use]
const fn murmur3_finalize(mut_h: u32) -> u32 {
    let h1 = (mut_h ^ (mut_h >> 16)).wrapping_mul(0x85eb_ca6b);
    let h2 = (h1 ^ (h1 >> 13)).wrapping_mul(0xc2b2_ae35);
    h2 ^ (h2 >> 16)
}

/// Canonicalizes an IEEE-754 `f64` for hashing (`-0.0 == +0.0` -> `0`, all `NaN`s -> canonical quiet `NaN`).
///
/// # Arguments
/// * `val` - Input `f64`.
///
/// # Returns
/// Canonical 64-bit pattern preserving `x = y => hash x = hash y`.
#[must_use]
pub const fn canonical_float_hash_bits(val: f64) -> u64 {
    let bits = val.to_bits();
    if bits.trailing_zeros() >= 63 {
        0_u64
    } else if val.is_nan() {
        0x7FF8_0000_0000_0000_u64
    } else {
        bits
    }
}

/// Hashes a byte slice in 4-byte little-endian chunks plus tail into Murmur3-32 accumulator `h`.
///
/// # Arguments
/// * `h` - Initial 32-bit hash state.
/// * `bytes` - Byte slice to fold.
///
/// # Returns
/// Updated 32-bit hash state.
#[must_use]
pub fn murmur3_hash_bytes(mut h: u32, bytes: &[u8]) -> u32 {
    let (chunks, rem) = bytes.as_chunks::<4>();
    for &chunk in chunks {
        h = murmur3_mix(h, u32::from_le_bytes(chunk));
    }
    let tail_word = match *rem {
        [b0, b1, b2] => (u32::from(b2) << 16) | (u32::from(b1) << 8) | u32::from(b0),
        [b0, b1] => (u32::from(b1) << 8) | u32::from(b0),
        [b0] => u32::from(b0),
        _ => 0_u32,
    };
    if !rem.is_empty() {
        let k1 = tail_word
            .wrapping_mul(0xcc9e_2d51)
            .rotate_left(15)
            .wrapping_mul(0x1b87_3593);
        h ^= k1;
    }
    let len_u32 = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
    h ^ len_u32
}

/// Computes the 30-bit unsigned Murmur3-32 hash of a tagged 63-bit immediate in registers.
///
/// # Arguments
/// * `seed` - 32-bit hash seed.
/// * `raw_imm` - Raw 64-bit tagged immediate word (`(raw_imm & 1) == 1`).
///
/// # Returns
/// Non-negative 30-bit unsigned hash (`0..=0x3FFF_FFFF`).
#[inline]
#[must_use]
pub const fn hash_immediate_u30(seed: u32, raw_imm: u64) -> u32 {
    murmur3_finalize(murmur3_mix_u64(seed, raw_imm)) & 0x3FFF_FFFF
}

/// Computes OCaml 5's bounded breadth-first Murmur3-32 seeded structural hash (`caml_hash`).
///
/// # Arguments
/// * `meaningful_limit` - Maximum meaningful leaf/header values mixed (`count` in `Hashtbl.seeded_hash_param`).
/// * `total_limit` - Maximum total graph nodes visited (`limit` in `Hashtbl.seeded_hash_param`).
/// * `seed` - 32-bit hash seed.
/// * `root` - Root [`RuntimeValue`] to hash.
///
/// # Returns
/// Non-negative 30-bit [`OcamlInt63`] hash value (`0..=0x3FFF_FFFF`).
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] only if a reachable block header is corrupted.
///
/// # Safety
/// Caller must ensure `root` and all reachable heap blocks are valid live [`RuntimeValue`]s.
pub unsafe fn seeded_hash(
    meaningful_limit: usize,
    total_limit: usize,
    seed: u32,
    root: RuntimeValue,
) -> OlangResult<OcamlInt63> {
    let raw = root.raw();
    if (raw & 1) != 0 && meaningful_limit > 0 && total_limit > 0 {
        let final_u30 = hash_immediate_u30(seed, raw);
        return Ok(OcamlInt63::from_wrapping_i64(i64::from(final_u30)));
    }

    let mut h = seed;
    let mut meaningful = meaningful_limit;
    let mut remaining_nodes = total_limit;
    let mut queue: VecDeque<RuntimeValue> = VecDeque::new();
    queue.push_back(root);

    while meaningful > 0 && remaining_nodes > 0 {
        let Some(v) = queue.pop_front() else {
            break;
        };

        if v.is_immediate() {
            remaining_nodes = remaining_nodes.saturating_sub(1);
            h = murmur3_mix_u64(h, v.raw());
            meaningful = meaningful.saturating_sub(1);
            continue;
        }

        // SAFETY: `v` is a live heap block.
        let hdr = unsafe { v.read_header()? };
        match hdr.tag {
            BlockTag::Forward => {
                // SAFETY: `v` is a live `Forward_tag` block.
                let target = unsafe { v.shortcut_forward()? };
                queue.push_front(target);
            }
            BlockTag::String => {
                remaining_nodes = remaining_nodes.saturating_sub(1);
                // SAFETY: `v` has `String_tag`.
                let bytes = unsafe { v.string_bytes()? };
                h = murmur3_hash_bytes(h, bytes);
                meaningful = meaningful.saturating_sub(1);
            }
            BlockTag::Double => {
                remaining_nodes = remaining_nodes.saturating_sub(1);
                // SAFETY: `v` has `Double_tag`.
                let d = unsafe { v.read_double()? };
                h = murmur3_mix_u64(h, canonical_float_hash_bits(d));
                meaningful = meaningful.saturating_sub(1);
            }
            BlockTag::DoubleArray => {
                remaining_nodes = remaining_nodes.saturating_sub(1);
                let len = usize::try_from(hdr.wosize_words).unwrap_or(0);
                let mut idx = 0_usize;
                while idx < len && meaningful > 0 {
                    // SAFETY: `idx < len` inside `Double_array_tag` block `v`.
                    let d = unsafe { v.read_double_field(idx)? };
                    h = murmur3_mix_u64(h, canonical_float_hash_bits(d));
                    meaningful = meaningful.saturating_sub(1);
                    idx = idx.saturating_add(1);
                }
            }
            BlockTag::Object => {
                remaining_nodes = remaining_nodes.saturating_sub(1);
                // SAFETY: `v` has `Object_tag`.
                let (_, oid) = unsafe { v.read_object_header_fields()? };
                h = murmur3_mix_u64(h, oid.encode_tagged_word());
                meaningful = meaningful.saturating_sub(1);
            }
            BlockTag::Custom => {
                remaining_nodes = remaining_nodes.saturating_sub(1);
                let p = v.as_block_ptr()?;
                // SAFETY: Word 0 of `Custom_tag` holds `*const CustomOperations`.
                let ops =
                    AbiPtr64::<CustomOperations>::from_raw_u64(unsafe { p.read() }).as_const_ptr();
                if !ops.is_null()
                    // SAFETY: `ops` is non-null.
                    && let Some(hash_fn) = unsafe { (*ops).hash }
                {
                    let cv = v.raw().cast_signed();
                    // SAFETY: Invoking registered `ops->hash(v)`.
                    let ch = unsafe { hash_fn(cv) };
                    let [b0, b1, b2, b3, ..] = ch.to_le_bytes();
                    h = murmur3_mix(h, u32::from_le_bytes([b0, b1, b2, b3]));
                    meaningful = meaningful.saturating_sub(1);
                }
            }
            BlockTag::Closure | BlockTag::Infix | BlockTag::AbstractNoScan | BlockTag::Lazy => {
                remaining_nodes = remaining_nodes.saturating_sub(1);
                // Functional, lazy, and abstract blocks are ignored by OCaml's polymorphic `Hashtbl.hash`.
            }
            BlockTag::Structured(CONT_TAG_BYTE) => {
                remaining_nodes = remaining_nodes.saturating_sub(1);
            }
            BlockTag::Structured(tag_byte) => {
                remaining_nodes = remaining_nodes.saturating_sub(1);
                let shape_word = ((hdr.wosize_words & 0x003F_FFFF) << 10) | u64::from(tag_byte);
                let [b0, b1, b2, b3, ..] = shape_word.to_le_bytes();
                h = murmur3_mix(h, u32::from_le_bytes([b0, b1, b2, b3]));
                meaningful = meaningful.saturating_sub(1);
                let len = usize::try_from(hdr.wosize_words).unwrap_or(0);
                let mut idx = 0_usize;
                while idx < len && queue.len() < total_limit {
                    // SAFETY: `idx < len` on structured block `v`.
                    let child = unsafe { v.read_field(idx)? };
                    queue.push_back(child);
                    idx = idx.saturating_add(1);
                }
            }
        }
    }

    let final_u30 = murmur3_finalize(h) & 0x3FFF_FFFF;
    Ok(OcamlInt63::from_wrapping_i64(i64::from(final_u30)))
}
