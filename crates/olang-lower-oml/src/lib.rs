// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Mid-end `hloml` optimizations and multi-level `hloml -> oml -> llvm` MLIR conversion.
//!
//! Pre-registered workspace crate skeleton for Wave `02` (`02A_TODO_PLAN.md`).

use olang_lower_hloml as _;
use olang_mlir as _;
use olang_types as _;

/// Returns the canonical Cargo package identifier for [`olang_lower_oml`](crate).
///
/// # Returns
/// Static `"olang-lower-oml"` package identifier string.
#[must_use]
pub const fn crate_id() -> &'static str {
    "olang-lower-oml"
}

/// Unit tests verifying stub crate metadata.
#[cfg(test)]
mod tests {
    use olang_error::{OlangError, OlangResult};

    use super::crate_id;

    /// Verifies [`crate_id`] returns the canonical package identifier.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if the identifier mismatches.
    #[test]
    fn crate_id_matches_package_name() -> OlangResult<()> {
        (crate_id() == "olang-lower-oml")
            .then_some(())
            .ok_or(OlangError::InvalidDomainValue {
                type_name: "crate_id",
                rejected_value: String::new(),
                constraint: "must equal olang-lower-oml",
            })
    }
}
