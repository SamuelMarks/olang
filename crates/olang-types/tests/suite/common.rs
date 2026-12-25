// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Shared non-panicking assertion and trait-verification helpers for `olang-types` tests.

use olang_error::{OlangError, OlangResult};

/// Verifies a boolean predicate without panicking.
///
/// # Arguments
/// * `cond` - Condition expected to be `true`.
/// * `msg` - Failure label.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
pub fn from_bool_check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "types_suite",
            message: msg.to_owned(),
        })
    }
}

/// Exercises `Clone::clone` via a generic bound without triggering `clippy::clone_on_copy`.
///
/// # Arguments
/// * `value` - Reference to any [`Clone`] value.
///
/// # Returns
/// Cloned instance of `T`.
pub fn clone_val<T: Clone>(value: &T) -> T {
    value.clone()
}

/// Computes a deterministic hash and exercises `Ord`/`PartialOrd`/`Clone`/`Debug` on `T`.
///
/// # Arguments
/// * `lo` - Smaller value.
/// * `hi` - Larger value.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if ordering, equality, or hashing invariants fail.
pub fn check_ord_hash<T: Clone + std::fmt::Debug + Eq + Ord + std::hash::Hash>(
    lo: &T,
    hi: &T,
) -> OlangResult<()> {
    use std::hash::Hasher as _;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    lo.hash(&mut h);
    let _ = h.finish();
    from_bool_check(
        lo == &clone_val(lo)
            && lo != hi
            && lo < hi
            && lo.cmp(hi).is_lt()
            && !format!("{lo:?}").is_empty(),
        "ord/eq/clone/hash/debug",
    )
}

/// Verifies `Copy`, `Clone`, `Debug`, `PartialEq`, `Eq`, and `Hash` across a slice of domain enum variants.
///
/// # Arguments
/// * `variants` - Slice of distinct `(variant, expected_attr)` pairs.
/// * `to_attr` - `as_attr_str` projector.
/// * `from_attr` - `from_attr_str` parser.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if any roundtrip, inequality, hash, or invalid-token check fails.
pub fn check_attr_enum_domain<T: Copy + Clone + std::fmt::Debug + Eq + std::hash::Hash>(
    variants: &[(T, &'static str)],
    to_attr: fn(T) -> &'static str,
    from_attr: fn(&str) -> Option<T>,
) -> OlangResult<()> {
    use std::hash::Hasher as _;
    let mut seen = std::collections::HashSet::new();
    for (idx, &(val, expected_str)) in variants.iter().enumerate() {
        let copied = val;
        let cloned = clone_val(&val);
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        val.hash(&mut hasher);
        let _ = hasher.finish();
        let _ = seen.insert(val);
        from_bool_check(
            copied == val
                && cloned == val
                && to_attr(val) == expected_str
                && from_attr(expected_str) == Some(val)
                && !format!("{val:?}").is_empty(),
            "attr enum variant roundtrip and traits",
        )?;
        for (other_idx, &(other_val, _)) in variants.iter().enumerate() {
            if idx != other_idx {
                from_bool_check(val != other_val, "attr enum distinct variants ne")?;
            }
        }
    }
    from_bool_check(
        seen.len() == variants.len() && from_attr("unknown").is_none() && from_attr("").is_none(),
        "attr enum set cardinality and unknown rejection",
    )
}
