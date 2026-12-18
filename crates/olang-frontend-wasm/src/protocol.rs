// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed JSON request/response protocol for `olang-frontend-wasm` and `olang-check`.
//!
//! Defines [`FrontendWasmRequest`], [`FrontendWasmResponse`], [`WasmFrontendPhase`],
//! [`WasmDiagnostic`], [`WasmCompletionItem`], [`WasmHoverInfo`], and [`CompiledCmiArtifact`]
//! shared across the linear-memory WebAssembly JSON ABI, the ES Module / TypeScript SDK, and
//! `--json-diagnostics` CLI output.

use std::collections::BTreeMap;

use olang_error::{OlangError, OlangResult};
use olang_sema::{checker::SemaDiagnostic, cmi::CompiledInterface};
use olang_types::modes::DiagnosticKind;
use serde::{Deserialize, Serialize};

/// Virtual workspace directory prefix stripped from user-facing diagnostic paths.
pub const VIRTUAL_WORKSPACE_PREFIX: &str = "/workspace/";

/// Lowercase hexadecimal digit table used to format `.ocmi` binary payloads.
const HEX_LOWER_DIGITS: [u8; 16] = *b"0123456789abcdef";

/// Default logical filename assigned when `filename` is omitted from a JSON request.
///
/// # Returns
/// Default `"main.ml"` filename string.
fn default_request_filename() -> String {
    String::from("main.ml")
}

/// Pure-frontend OCaml 5.5.2 compiler phases supported in WebAssembly without LLVM/MLIR dependencies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WasmFrontendPhase {
    /// Source normalization and `# <line> "<file>"` directive preprocessing (`-E`).
    Preprocess,
    /// UTF-8 OCaml 5.5.2 lexical token stream dump (`-dump-tokens`).
    DumpTokens,
    /// Canonical OCaml 5.5.2 AST formatter / unparser (`-fdebug-unparse`).
    FormatUnparse,
    /// Comment-preserving Wadler-Lindig OCaml 5.5.2 source formatter (`-format`).
    FormatSource,
    /// Full Hindley-Milner, GADT, row/object, functor, and algebraic effect typechecker (`-fsyntax-only`).
    #[default]
    TypeAndEffectCheck,
    /// Lexical `DEF` / `REF` resolved symbol table dump for IDE hover and go-to-definition (`-fdebug-dump-symbols`).
    DumpSymbols,
    /// Verified `OLANGCMI\x01` compiled module interface emission (`-emit-cmi`).
    EmitCmi,
    /// Error-recovering UTF-16 cursor completion across local scope, records, objects, and the 80-unit `stdlib` (`-complete-at`).
    CompleteAt,
    /// Error-recovering UTF-16 cursor hover type + signature query (`-hover-at`).
    HoverAt,
}

impl WasmFrontendPhase {
    /// Parses an `olang-fc1` / `olang-check`-compatible CLI flag into a [`WasmFrontendPhase`].
    ///
    /// # Arguments
    /// * `flag` - CLI flag string (`"-E"`, `"-dump-tokens"`, `"-fdebug-unparse"`, `"-format"`, `"-fsyntax-only"`, `"-fdebug-dump-symbols"`, `"-emit-cmi"`, `"-complete-at"`, or `"-hover-at"`).
    ///
    /// # Returns
    /// Matching [`WasmFrontendPhase`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `flag` is not one of the 9 pure-frontend flags.
    pub fn from_cli_flag(flag: &str) -> OlangResult<Self> {
        match flag {
            "-E" => Ok(Self::Preprocess),
            "-dump-tokens" => Ok(Self::DumpTokens),
            "-fdebug-unparse" => Ok(Self::FormatUnparse),
            "-format" => Ok(Self::FormatSource),
            "-fsyntax-only" => Ok(Self::TypeAndEffectCheck),
            "-fdebug-dump-symbols" => Ok(Self::DumpSymbols),
            "-emit-cmi" => Ok(Self::EmitCmi),
            "-complete-at" => Ok(Self::CompleteAt),
            "-hover-at" => Ok(Self::HoverAt),
            unknown => Err(OlangError::CliUsage {
                tool: "olang-check",
                message: format!("unrecognized frontend phase flag '{unknown}'"),
            }),
        }
    }

    /// Returns the `olang-fc1`-compatible CLI flag string for this phase.
    ///
    /// # Returns
    /// Static CLI flag string.
    #[must_use]
    pub const fn cli_flag(self) -> &'static str {
        match self {
            Self::Preprocess => "-E",
            Self::DumpTokens => "-dump-tokens",
            Self::FormatUnparse => "-fdebug-unparse",
            Self::FormatSource => "-format",
            Self::TypeAndEffectCheck => "-fsyntax-only",
            Self::DumpSymbols => "-fdebug-dump-symbols",
            Self::EmitCmi => "-emit-cmi",
            Self::CompleteAt => "-complete-at",
            Self::HoverAt => "-hover-at",
        }
    }
}

/// Controls whether the embedded 80-unit OCaml 5.5.2 standard library is exposed during checking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StdlibMode {
    /// Stage transitively referenced units from the embedded 80-unit `stdlib/*.mli` library.
    #[default]
    EmbeddedStdlib,
    /// Restrict resolution to the built-in core prelude and explicit workspace/`-I` `.ocmi` units (`--no-stdlib`).
    CorePreludeOnly,
}

/// Severity classification of a [`WasmDiagnostic`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WasmDiagnosticSeverity {
    /// Non-fatal semantic warning (e.g. non-exhaustive or redundant pattern match).
    Warning,
    /// Fatal lexical, syntax, resolution, type, GADT, module, or request error.
    Error,
}

impl WasmDiagnosticSeverity {
    /// Returns the lowercase canonical label (`"warning"` or `"error"`).
    ///
    /// # Returns
    /// Static severity label string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

/// Strips the internal `/workspace/` prefix from virtual source paths for clean diagnostics.
///
/// # Arguments
/// * `raw_path` - Raw path string from `SourceMap` or [`OlangError`].
///
/// # Returns
/// User-facing path string.
#[must_use]
pub fn strip_virtual_workspace_prefix(raw_path: &str) -> String {
    raw_path
        .strip_prefix(VIRTUAL_WORKSPACE_PREFIX)
        .unwrap_or(raw_path)
        .to_owned()
}

/// Structured compiler diagnostic carrying 1-based source coordinates and severity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmDiagnostic {
    /// Logical source file path associated with the diagnostic.
    pub file: String,
    /// 1-based logical line number (`0` for non-source CLI/request errors).
    pub line: usize,
    /// 1-based UTF-8 column number (`0` for non-source CLI/request errors).
    pub column: usize,
    /// Severity (`"warning"` or `"error"`).
    pub severity: WasmDiagnosticSeverity,
    /// Human-readable compiler diagnostic message.
    pub message: String,
}

impl WasmDiagnostic {
    /// Formats this diagnostic as `<file>:<line>:<col>: <severity>: <message>` (or `olang-check <severity>: <message>` when `line == 0`).
    ///
    /// # Returns
    /// Single-line canonical diagnostic string without trailing newline.
    #[must_use]
    pub fn format_line(&self) -> String {
        if self.line > 0 {
            format!(
                "{}:{}:{}: {}: {}",
                self.file,
                self.line,
                self.column,
                self.severity.as_str(),
                self.message
            )
        } else {
            format!("olang-check {}: {}", self.severity.as_str(), self.message)
        }
    }

    /// Converts an `olang-sema` [`SemaDiagnostic`] into a structured [`WasmDiagnostic`].
    ///
    /// # Arguments
    /// * `diag` - Semantic warning or error emitted by `olang-sema`.
    ///
    /// # Returns
    /// Normalized [`WasmDiagnostic`].
    #[must_use]
    pub fn from_sema_diagnostic(diag: &SemaDiagnostic) -> Self {
        let severity = match diag.kind {
            DiagnosticKind::Warning => WasmDiagnosticSeverity::Warning,
            DiagnosticKind::Error => WasmDiagnosticSeverity::Error,
        };
        let raw_file = diag.file.to_string_lossy();
        Self {
            file: strip_virtual_workspace_prefix(&raw_file),
            line: diag.line,
            column: diag.column,
            severity,
            message: diag.message.clone(),
        }
    }

    /// Parses a formatted `<file>:<line>:<col>: error: <message>` compiler diagnostic line.
    ///
    /// Falls back to `(fallback_file, 0, 0)` if `formatted` does not carry `<file>:<line>:<col>: error: `.
    ///
    /// # Arguments
    /// * `formatted` - Formatted diagnostic text.
    /// * `fallback_file` - Default filename used when coordinates are absent.
    ///
    /// # Returns
    /// Parsed [`WasmDiagnostic`] with [`WasmDiagnosticSeverity::Error`].
    #[must_use]
    pub fn parse_compiler_error_line(formatted: &str, fallback_file: &str) -> Self {
        if let Some((loc_prefix, msg)) = formatted.split_once(": error: ")
            && let Some((before_col, col_str)) = loc_prefix.rsplit_once(':')
            && let Some((file_part, line_str)) = before_col.rsplit_once(':')
            && let Ok(line) = line_str.parse::<usize>()
            && let Ok(column) = col_str.parse::<usize>()
        {
            return Self {
                file: strip_virtual_workspace_prefix(file_part),
                line,
                column,
                severity: WasmDiagnosticSeverity::Error,
                message: msg.to_owned(),
            };
        }
        Self {
            file: strip_virtual_workspace_prefix(fallback_file),
            line: 0,
            column: 0,
            severity: WasmDiagnosticSeverity::Error,
            message: formatted.to_owned(),
        }
    }

    /// Converts any [`OlangError`] into a structured [`WasmDiagnostic`].
    ///
    /// # Arguments
    /// * `err` - Compiler, domain, I/O, or JSON error.
    /// * `fallback_file` - Logical filename attached when `err` lacks source coordinates.
    ///
    /// # Returns
    /// Structured [`WasmDiagnostic`].
    #[must_use]
    pub fn from_olang_error(err: &OlangError, fallback_file: &str) -> Self {
        err.format_compiler_diagnostic().map_or_else(
            || Self {
                file: strip_virtual_workspace_prefix(fallback_file),
                line: 0,
                column: 0,
                severity: WasmDiagnosticSeverity::Error,
                message: err.to_string(),
            },
            |formatted| Self::parse_compiler_error_line(&formatted, fallback_file),
        )
    }
}

/// Encodes arbitrary binary bytes as lowercase hexadecimal text (`2` ASCII hex chars per byte).
///
/// # Arguments
/// * `bytes` - Input byte slice.
///
/// # Returns
/// Lowercase hexadecimal string.
#[must_use]
pub fn encode_hex_lowercase(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for &b in bytes {
        let hi = usize::from(b >> 4);
        let lo = usize::from(b & 0x0F);
        out.push(char::from(
            HEX_LOWER_DIGITS.get(hi).copied().unwrap_or(b'0'),
        ));
        out.push(char::from(
            HEX_LOWER_DIGITS.get(lo).copied().unwrap_or(b'0'),
        ));
    }
    out
}

/// Verified `.ocmi` compiled module interface artifact returned by [`WasmFrontendPhase::EmitCmi`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledCmiArtifact {
    /// Capitalized OCaml compilation-unit module name (`"Demo"`, `"Math"`).
    pub module_name: String,
    /// Canonical lowercase `.ocmi` filename (`"demo.ocmi"`, `"math.ocmi"`).
    pub ocmi_filename: String,
    /// Canonical multi-line OCaml 5.5.2 signature text.
    pub canonical_signature: String,
    /// Lowercase hexadecimal encoding of `ocmi_bytes`.
    pub ocmi_hex: String,
    /// Raw SHA-256-enveloped `OLANGCMI\x01` `.ocmi` binary bytes.
    pub ocmi_bytes: Vec<u8>,
}

impl CompiledCmiArtifact {
    /// Encodes a [`CompiledCmiArtifact`] from an elaborated module name and canonical signature.
    ///
    /// # Arguments
    /// * `module_name` - Capitalized OCaml module identifier.
    /// * `canonical_signature` - Canonical OCaml 5.5.2 signature text.
    ///
    /// # Returns
    /// Populated [`CompiledCmiArtifact`].
    #[must_use]
    pub fn from_signature(module_name: String, canonical_signature: String) -> Self {
        let ocmi_filename = format!("{}.ocmi", module_name.to_ascii_lowercase());
        let cmi = CompiledInterface {
            module_name: module_name.clone(),
            canonical_signature: canonical_signature.clone(),
        };
        let ocmi_bytes = cmi.encode_bytes();
        let ocmi_hex = encode_hex_lowercase(&ocmi_bytes);
        Self {
            module_name,
            ocmi_filename,
            canonical_signature,
            ocmi_hex,
            ocmi_bytes,
        }
    }
}

/// Structured IDE completion candidate returned by [`WasmFrontendPhase::CompleteAt`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmCompletionItem {
    /// Identifier label matched or inserted at the cursor (`"map"`, `"fold_left"`, `"List"`).
    pub label: String,
    /// LSP 3.17 `CompletionItemKind` code (`2` = Method, `3` = Function, `5` = Field, `6` = Variable, `9` = Module, `20` = `EnumMember`, `22` = Struct/Type).
    pub kind: u8,
    /// Inferred OCaml 5.5.2 type scheme or declaration summary.
    pub detail: String,
}

/// Structured IDE hover card returned by [`WasmFrontendPhase::HoverAt`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmHoverInfo {
    /// Rendered Markdown hover card (` ```ocaml\n...\n``` `).
    pub markdown: String,
    /// Canonical OCaml 5.5.2 inferred type or declaration header.
    pub inferred_type: String,
    /// 0-based inclusive start line of the hovered span.
    pub start_line: usize,
    /// 0-based inclusive UTF-16 start character offset of the hovered span.
    pub start_character: usize,
    /// 0-based exclusive end line of the hovered span.
    pub end_line: usize,
    /// 0-based exclusive UTF-16 end character offset of the hovered span.
    pub end_character: usize,
}

/// Overall execution outcome of a [`FrontendWasmResponse`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WasmResponseStatus {
    /// Phase completed cleanly (non-fatal warnings may still be present in `diagnostics`).
    Ok,
    /// Phase or request failed with one or more error diagnostics.
    Error,
}

/// JSON request payload consumed by `olang-frontend-wasm`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrontendWasmRequest {
    /// Pure-frontend phase to run (defaults to [`WasmFrontendPhase::TypeAndEffectCheck`]).
    #[serde(default)]
    pub phase: WasmFrontendPhase,
    /// Logical `.ml` or `.mli` filename of the primary unit (defaults to `"main.ml"`).
    #[serde(default = "default_request_filename")]
    pub filename: String,
    /// UTF-8 OCaml 5.5.2 source code of the primary unit.
    pub source: String,
    /// Virtual multi-file workspace mapping relative `.mli`/`.ml` paths to UTF-8 source text.
    #[serde(default)]
    pub virtual_files: BTreeMap<String, String>,
    /// Optional precompiled `.ocmi` binary payloads (`"math.ocmi" -> [..]`) staged before checking.
    #[serde(default)]
    pub precompiled_cmis: BTreeMap<String, Vec<u8>>,
    /// Embedded 80-unit OCaml 5.5.2 virtual stdlib policy.
    #[serde(default)]
    pub stdlib_mode: StdlibMode,
    /// Optional 0-based cursor line index for [`WasmFrontendPhase::CompleteAt`] and [`WasmFrontendPhase::HoverAt`].
    #[serde(default)]
    pub cursor_line: Option<usize>,
    /// Optional 0-based UTF-16 code-unit cursor column for [`WasmFrontendPhase::CompleteAt`] and [`WasmFrontendPhase::HoverAt`].
    #[serde(default)]
    pub cursor_character: Option<usize>,
}

/// JSON response payload produced by `olang-frontend-wasm`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrontendWasmResponse {
    /// Execution status (`"ok"` or `"error"`).
    pub status: WasmResponseStatus,
    /// Executed [`WasmFrontendPhase`].
    pub phase: WasmFrontendPhase,
    /// Capitalized OCaml compilation-unit name (empty when filename validation or JSON parsing failed).
    pub unit_name: String,
    /// Primary phase textual output.
    pub output: String,
    /// Canonical inferred OCaml 5.5.2 module signature when semantic elaboration succeeded.
    pub inferred_signature: Option<String>,
    /// Primary unit `.ocmi` binary + hex artifact when `phase == WasmFrontendPhase::EmitCmi` succeeded.
    pub cmi_artifact: Option<CompiledCmiArtifact>,
    /// Compiled `.ocmi` artifacts for virtual workspace peer units keyed by `.ocmi` filename.
    pub workspace_cmis: BTreeMap<String, CompiledCmiArtifact>,
    /// Ordered warning and error diagnostics.
    pub diagnostics: Vec<WasmDiagnostic>,
    /// Ordered completion candidates populated when `phase == WasmFrontendPhase::CompleteAt`.
    #[serde(default)]
    pub completions: Vec<WasmCompletionItem>,
    /// Structured hover card populated when `phase == WasmFrontendPhase::HoverAt` resolved a target.
    #[serde(default)]
    pub hover: Option<WasmHoverInfo>,
}

impl FrontendWasmResponse {
    /// Constructs a single-diagnostic error [`FrontendWasmResponse`].
    ///
    /// # Arguments
    /// * `phase` - Active [`WasmFrontendPhase`].
    /// * `diagnostic` - Primary error [`WasmDiagnostic`].
    ///
    /// # Returns
    /// Error [`FrontendWasmResponse`].
    #[must_use]
    pub fn from_error_diagnostic(phase: WasmFrontendPhase, diagnostic: WasmDiagnostic) -> Self {
        Self {
            status: WasmResponseStatus::Error,
            phase,
            unit_name: String::new(),
            output: String::new(),
            inferred_signature: None,
            cmi_artifact: None,
            workspace_cmis: BTreeMap::new(),
            diagnostics: vec![diagnostic],
            completions: Vec::new(),
            hover: None,
        }
    }
}
