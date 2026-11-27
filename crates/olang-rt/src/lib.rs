// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room OCaml 5.5.2 multicore domains, generational/major GC, fibers, and `<caml/*.h>` C FFI runtime.
//!
//! Pre-registered workspace crate skeleton (`rlib` + `staticlib`) for Wave `02` (`02C_TODO_PLAN.md`).

use libc as _;
use olang_types as _;

/// Returns the canonical Cargo package identifier for [`olang_rt`](crate).
///
/// # Returns
/// Static `"olang-rt"` package identifier string.
#[must_use]
pub const fn crate_id() -> &'static str {
    "olang-rt"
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
        (crate_id() == "olang-rt")
            .then_some(())
            .ok_or(OlangError::InvalidDomainValue {
                type_name: "crate_id",
                rejected_value: String::new(),
                constraint: "must equal olang-rt",
            })
    }
}
