// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Consolidated single-binary integration test suite achieving 100.00% function, line, and branch
//! coverage across all `olang-quality` auditors and the `olang-audit` CLI binary.

/// Core SPDX, `llvm-cov`, Rust/IRDL/C/OCaml/WASM doc, Rust hygiene, and `README.md` shield tests.
#[path = "suite/core_auditors.rs"]
mod core_auditors;
/// Exhaustive branch-closure tests reaching 100.00% function, line, and branch coverage across `olang-quality`.
#[path = "suite/wave01_branch_closure.rs"]
mod wave01_branch_closure;
/// Wave 01/02 Python & Shell doc/hygiene/coverage auditors, parallel cached workspace scanner, and `olang-audit` CLI tests.
#[path = "suite/wave01_multilang_and_scan.rs"]
mod wave01_multilang_and_scan;
