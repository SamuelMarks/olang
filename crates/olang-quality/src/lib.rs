// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Automated repository auditors enforcing SPDX, clean-room specs, 100% docs, 100% coverage, and hygiene.

/// `llvm-cov` JSON summary parser enforcing 100.00% function, line, and branch test coverage.
pub mod coverage_audit;
/// Rust (`syn`), Python, and MLIR IRDL 100% documentation coverage auditor.
pub mod doc_audit;
/// Token-stream code hygiene (`unwrap`/`panic!`/`#[allow]`) and `Cargo.lock` crate ban auditor.
pub mod hygiene;
/// `README.md` `% doc coverage` and `% test coverage` Shields.io badge measurement and updater.
pub mod shields;
/// SPDX `Apache-2.0 WITH LLVM-exception` header and clean-room `SPEC:` traceability auditor.
pub mod spdx;
