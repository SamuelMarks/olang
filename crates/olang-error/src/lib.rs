// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Unified workspace-wide error enum for the `olang` compiler and test harness.
//!
//! Every fallible operation across all `olang` crates returns [`OlangResult`],
//! backed by the single [`OlangError`] enum derived via `derive_more`.

/// Compiler diagnostic and multi-span ANSI errortrace rendering for [`OlangError`].
pub mod diagnostics;
/// Strongly typed representation of all 11 OCaml 5.5 `Dynlink.error` constructors.
pub mod dynlink_kind;
/// Unified [`OlangError`] enum definition (`derive_more`) and ergonomic constructors.
pub mod error_enum;
/// Centralized MLIR and LLVM 23 fault-injection mode selectors for 100% branch test coverage.
pub mod fault_modes;
/// Diagnostic formatting styles, ANSI color modes, UTF-8 error wrappers, and errortrace spans.
pub mod styles;
/// Strongly typed OCaml 5.5 numbered warning codes (`1..=74`) and `-w` / `-warn-error` filter parser.
pub mod warnings;

pub use dynlink_kind::DynlinkErrorKind;
pub use error_enum::OlangError;
pub use fault_modes::{BackendFault, BuilderFault, LlvmBuilderFault, MockCodegenFault};
pub use styles::{
    DiagnosticColorMode, DiagnosticErrorStyle, SecondaryDiagnosticSpan, TerminalAnsiSupport,
    TypeDiffStep, Utf8SourceError,
};

/// Standard result alias used across every `olang` crate and CLI binary.
pub type OlangResult<T> = Result<T, OlangError>;
