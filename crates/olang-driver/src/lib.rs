// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Top-level `olang` compiler driver, separate-compilation stdlib builder, and native linker.
//!
//! Pre-registered workspace crate skeleton for Step `03` (`03_TODO_PLAN.md`).

use olang_codegen as _;
use olang_fc1 as _;
use olang_lower_hloml as _;
use olang_lower_oml as _;
use olang_mlir as _;
use olang_opt as _;
use olang_ports as _;
use olang_rt as _;
use olang_sema as _;
use olang_syntax as _;
use olang_types as _;

/// Returns the canonical Cargo package identifier for [`olang_driver`](crate).
///
/// # Returns
/// Static `"olang-driver"` package identifier string.
#[must_use]
pub const fn crate_id() -> &'static str {
    "olang-driver"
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
        (crate_id() == "olang-driver")
            .then_some(())
            .ok_or(OlangError::InvalidDomainValue {
                type_name: "crate_id",
                rejected_value: String::new(),
                constraint: "must equal olang-driver",
            })
    }
}
