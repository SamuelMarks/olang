// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Consolidated single-binary integration test suite achieving 100.00% function, line, and branch
//! coverage for `olang-test` (`< 900` lines per submodule).

/// Shared test helpers and baseline benchmark argument fixtures.
#[path = "suite/common.rs"]
pub mod common;

/// Native benchmark formatting, `hyperfine` JSON parsing, execution pipeline, and `.exe` discovery tests.
#[path = "suite/benchmarks_and_discovery.rs"]
mod benchmarks_and_discovery;
/// CLI parser, workspace audits, shields, `configure-lit`, and readiness matrix tests.
#[path = "suite/cli_and_audits.rs"]
mod cli_and_audits;
/// Parallel `pre-commit-lint`, `pre-commit-coverage`, `pre-commit-test-shield`, and `pre-commit-all` tests.
#[path = "suite/precommit_pipeline.rs"]
mod precommit_pipeline;
/// `check-*` LIT runners, differential oracle, external corpus, `fuzz-gen`, and CLI binary tests.
#[path = "suite/runners_and_corpus.rs"]
mod runners_and_corpus;
/// `WebAssembly` oracle, benchmark, and 4-way differential fuzzing tests.
#[path = "suite/wasm_and_four_way.rs"]
mod wasm_and_four_way;
