// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Diagnostic formatting styles, ANSI color modes, UTF-8 error wrappers, and errortrace spans.

use std::path::PathBuf;

use derive_more::{Display, Error};

use crate::{OlangError, OlangResult};

/// Contextualized UTF-8 decoding failure wrapping standard library UTF-8 errors.
#[derive(Debug, Display, Error)]
pub enum Utf8SourceError {
    /// Borrowed byte slice failed UTF-8 validation.
    #[display("{_0}")]
    Slice(std::str::Utf8Error),
    /// Owned byte vector failed UTF-8 validation.
    #[display("{_0}")]
    Owned(std::string::FromUtf8Error),
}

/// OCaml `-error-style` CLI diagnostic rendering layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DiagnosticErrorStyle {
    /// Multi-line contextual diagnostic including type-diff errortrace frames and secondary spans (`-error-style contextual`).
    #[default]
    Contextual,
    /// Single-line `<file>:<line>:<col>: error: <msg>` output (`-error-style short`).
    Short,
}

impl DiagnosticErrorStyle {
    /// Parses `-error-style <contextual|short>` CLI values.
    ///
    /// # Arguments
    /// * `raw` - CLI value supplied to `-error-style`.
    ///
    /// # Returns
    /// Parsed [`DiagnosticErrorStyle`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `raw` is neither `"contextual"` nor `"short"`.
    pub fn from_cli_value(raw: &str) -> OlangResult<Self> {
        match raw {
            "contextual" => Ok(Self::Contextual),
            "short" => Ok(Self::Short),
            other => Err(OlangError::CliUsage {
                tool: "olang",
                message: format!("expected -error-style contextual|short, got '{other}'"),
            }),
        }
    }

    /// Returns the canonical `-error-style` token (`"contextual"` or `"short"`).
    ///
    /// # Returns
    /// Static CLI value string.
    #[must_use]
    pub const fn as_cli_value(self) -> &'static str {
        match self {
            Self::Contextual => "contextual",
            Self::Short => "short",
        }
    }
}

/// Detected ANSI escape-sequence capability of the destination diagnostic stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TerminalAnsiSupport {
    /// Output stream is an interactive ANSI-capable TTY.
    Supported,
    /// Output stream is redirected, `NO_COLOR` is set, or ANSI escapes are unsupported.
    Unsupported,
}

/// OCaml `-color` CLI ANSI coloring policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DiagnosticColorMode {
    /// Emit ANSI colors iff the output stream reports [`TerminalAnsiSupport::Supported`] (`-color auto`).
    #[default]
    Auto,
    /// Unconditionally emit ANSI SGR color sequences (`-color always`).
    Always,
    /// Never emit ANSI escape sequences (`-color never`).
    Never,
}

impl DiagnosticColorMode {
    /// Parses `-color <auto|always|never>` CLI values.
    ///
    /// # Arguments
    /// * `raw` - CLI value supplied to `-color`.
    ///
    /// # Returns
    /// Parsed [`DiagnosticColorMode`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `raw` is not `"auto"`, `"always"`, or `"never"`.
    pub fn from_cli_value(raw: &str) -> OlangResult<Self> {
        match raw {
            "auto" => Ok(Self::Auto),
            "always" => Ok(Self::Always),
            "never" => Ok(Self::Never),
            other => Err(OlangError::CliUsage {
                tool: "olang",
                message: format!("expected -color auto|always|never, got '{other}'"),
            }),
        }
    }

    /// Returns the canonical `-color` token (`"auto"`, `"always"`, or `"never"`).
    ///
    /// # Returns
    /// Static CLI value string.
    #[must_use]
    pub const fn as_cli_value(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Always => "always",
            Self::Never => "never",
        }
    }

    /// Determines whether ANSI color sequences should be emitted for `terminal`.
    ///
    /// # Arguments
    /// * `terminal` - Detected [`TerminalAnsiSupport`] of the destination stream.
    ///
    /// # Returns
    /// `true` when ANSI color escapes should be emitted.
    #[must_use]
    pub const fn uses_ansi(self, terminal: TerminalAnsiSupport) -> bool {
        match (self, terminal) {
            (Self::Always, _) | (Self::Auto, TerminalAnsiSupport::Supported) => true,
            (Self::Never, _) | (Self::Auto, TerminalAnsiSupport::Unsupported) => false,
        }
    }
}

/// Secondary source location attached to a multi-span diagnostic or unification errortrace step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SecondaryDiagnosticSpan {
    /// Logical source file path of the related declaration or obligation.
    pub file: PathBuf,
    /// 1-based line number of the secondary span.
    pub line: usize,
    /// 1-based UTF-8 column number of the secondary span.
    pub column: usize,
    /// Explanatory note describing why this secondary span is relevant.
    pub label: String,
}

/// Single unification errortrace step contrasting expected and actual head type constructors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypeDiffStep {
    /// Expected OCaml head type constructor or signature component.
    pub expected_head: String,
    /// Observed/inferred OCaml head type constructor or signature component.
    pub actual_head: String,
    /// Optional secondary definition or constraint span explaining the obligation.
    pub secondary_span: Option<SecondaryDiagnosticSpan>,
    /// Optional actionable fix or disambiguation hint (e.g. `"did you mean Float.add?"`).
    pub suggestion: Option<String>,
}
