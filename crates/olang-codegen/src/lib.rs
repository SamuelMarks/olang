// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! LLVM 23 native target backend, frame pointers, DWARF debug info, and `.ocmx` summaries.
//!
//! Pre-registered workspace crate skeleton for Wave `02` (`02B_TODO_PLAN.md`).

use mlir_sys as _;
use olang_mlir as _;
use olang_ports as _;
use olang_types as _;

/// Returns the canonical Cargo package identifier for [`olang_codegen`](crate).
///
/// # Returns
/// Static `"olang-codegen"` package identifier string.
#[must_use]
pub const fn crate_id() -> &'static str {
    "olang-codegen"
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
        (crate_id() == "olang-codegen")
            .then_some(())
            .ok_or(OlangError::InvalidDomainValue {
                type_name: "crate_id",
                rejected_value: String::new(),
                constraint: "must equal olang-codegen",
            })
    }
}
