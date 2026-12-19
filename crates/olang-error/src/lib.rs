// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Unified workspace-wide error enum for the `olang` compiler and test harness.
//!
//! Every fallible operation across all `olang` crates returns [`OlangResult`],
//! backed by the single [`OlangError`] enum derived via `derive_more`.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use derive_more::{Display, Error, From};

/// Strongly typed OCaml 5.5 numbered warning codes (`1..=74`) and `-w` / `-warn-error` filter parser.
pub mod warnings;

/// Standard result alias used across every `olang` crate and CLI binary.
pub type OlangResult<T> = Result<T, OlangError>;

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

/// Exhaustive strongly typed representation of all 11 OCaml 5.5 `Dynlink.error` constructors.
#[derive(Clone, Debug, PartialEq, Eq, Display)]
pub enum DynlinkErrorKind {
    /// `Dynlink.Not_a_bytecode_file`: target artifact lacks valid bytecode or `.cmxs` plugin magic.
    #[display("not a valid plugin file: {_0}")]
    NotABytecodeFile(String),
    /// `Dynlink.Inconsistent_import`: plugin imported an interface whose SHA-256 digest differs from the host program.
    #[display("inconsistent import of unit '{_0}'")]
    InconsistentImport(String),
    /// `Dynlink.Unavailable_unit`: plugin depends on a compilation unit not linked or prohibited in the host program.
    #[display("unavailable unit '{_0}'")]
    UnavailableUnit(String),
    /// `Dynlink.Unsafe_file`: plugin uses unsafe C FFI primitives while `Dynlink.allow_unsafe_modules false` is active.
    #[display("unsafe plugin file rejected by Dynlink policy")]
    UnsafeFile,
    /// `Dynlink.Linking_error`: dynamic symbol or relocation error while binding the plugin.
    #[display("linking error in '{file}': {detail}")]
    LinkingError {
        /// Plugin file path or archive member name.
        file: String,
        /// Unresolved symbol or relocation diagnostic.
        detail: String,
    },
    /// `Dynlink.Corrupted_interface`: plugin interface descriptor failed checksum or structural decoding.
    #[display("corrupted interface for '{_0}'")]
    CorruptedInterface(String),
    /// `Dynlink.Cannot_open_dynamic_library`: OS loader (`dlopen` / `LoadLibraryW`) failed to map the shared object.
    #[display("cannot open dynamic library: {_0}")]
    CannotOpenDynamicLibrary(String),
    /// `Dynlink.Library's_module_initializers_failed`: plugin top-level initializer raised an uncaught OCaml exception.
    #[display("plugin module initializers failed with: {_0}")]
    LibraryModuleInitializersFailed(String),
    /// `Dynlink.Inconsistent_implementation`: plugin implementation digest conflicted with an already-loaded unit.
    #[display("inconsistent implementation for unit '{_0}'")]
    InconsistentImplementation(String),
    /// `Dynlink.Module_already_loaded`: public plugin defines a unit already present in the host or prior public loads.
    #[display("module '{_0}' is already loaded")]
    ModuleAlreadyLoaded(String),
    /// `Dynlink.Private_library_cannot_implement_interface`: `loadfile_private` attempted to satisfy a pending host interface.
    #[display("private library cannot implement public interface '{_0}'")]
    PrivateLibraryCannotImplementInterface(String),
}

/// Top-level error enum covering all I/O, domain validation, MLIR, LIT, oracle, and audit failures.
#[derive(Debug, Display, Error, From)]
pub enum OlangError {
    /// Filesystem I/O failure annotated with the offending path.
    #[display("I/O error at '{}': {source}", path.display())]
    #[from(ignore)]
    Io {
        /// Filesystem path where the I/O operation failed.
        path: PathBuf,
        /// Underlying operating system I/O error.
        source: std::io::Error,
    },

    /// UTF-8 decoding failure annotated with artifact context.
    #[display("UTF-8 decode error in '{context}': {source}")]
    #[from(ignore)]
    Utf8 {
        /// Description of the stream or buffer being decoded.
        context: String,
        /// Underlying UTF-8 validation error.
        source: Utf8SourceError,
    },

    /// Strongly typed domain primitive rejected an invalid raw value.
    #[display("invalid value '{rejected_value}' for domain type '{type_name}': {constraint}")]
    #[from(ignore)]
    InvalidDomainValue {
        /// Name of the domain newtype or enum.
        type_name: &'static str,
        /// String representation of the rejected input.
        rejected_value: String,
        /// Invariant constraint that was violated.
        constraint: &'static str,
    },

    /// Integer value exceeded target or 63-bit OCaml immediate bounds.
    #[display("integer '{value_repr}' is outside bounds '{bounds}'")]
    #[from(ignore)]
    IntegerOutOfRange {
        /// Formatted representation of the out-of-range integer.
        value_repr: String,
        /// Expected inclusive range description.
        bounds: &'static str,
    },

    /// Failed to spawn an external subprocess.
    #[display("failed to spawn '{binary}' ({args_summary}): {source}", binary = binary.display())]
    #[from(ignore)]
    ProcessSpawn {
        /// Executable path that failed to spawn.
        binary: PathBuf,
        /// Summary of CLI arguments passed to the executable.
        args_summary: String,
        /// Underlying OS spawn error.
        source: std::io::Error,
    },

    /// External subprocess exceeded its configured execution timeout.
    #[display(
        "process '{}' timed out after {elapsed_ms} ms (limit: {limit_ms} ms)",
        binary.display()
    )]
    #[from(ignore)]
    ProcessTimeout {
        /// Executable path that timed out.
        binary: PathBuf,
        /// Observed elapsed wall-clock milliseconds.
        elapsed_ms: u64,
        /// Configured timeout threshold in milliseconds.
        limit_ms: u64,
    },

    /// External subprocess exited with an unexpected non-zero status code.
    #[display(
        "process '{}' failed with exit code {exit_code}: {stderr}",
        binary.display()
    )]
    #[from(ignore)]
    ProcessNonZeroExit {
        /// Executable path that exited non-zero.
        binary: PathBuf,
        /// Raw exit status code.
        exit_code: i32,
        /// Normalized standard error output.
        stderr: String,
    },

    /// MLIR module or IRDL text failed to parse.
    #[display("MLIR parse failure in '{artifact}': {diagnostic}")]
    #[from(ignore)]
    MlirParse {
        /// Name or path of the MLIR source artifact.
        artifact: String,
        /// Diagnostic message describing the parse error.
        diagnostic: String,
    },

    /// Dynamic MLIR IRDL dialect registration failed.
    #[display("MLIR IRDL registration failed for dialect '{dialect}': {reason}")]
    #[from(ignore)]
    MlirIrdlRegistration {
        /// Dialect namespace (`hloml` or `oml`).
        dialect: String,
        /// Explanation of registration failure.
        reason: String,
    },

    /// MLIR operation/module verification failed.
    #[display("MLIR verification failed in '{artifact}': {diagnostic}")]
    #[from(ignore)]
    MlirVerification {
        /// Name or path of the MLIR module being verified.
        artifact: String,
        /// Verifier diagnostic details.
        diagnostic: String,
    },

    /// Inline test comment directive (`ERROR:`, `WARNING:`, `DEF:`, `CMI:`) had malformed syntax.
    #[display("malformed directive in '{}' at line {line}: {raw_text}", file.display())]
    #[from(ignore)]
    DirectiveSyntax {
        /// Source file containing the malformed directive.
        file: PathBuf,
        /// 1-based line number of the directive.
        line: usize,
        /// Raw text of the malformed directive comment.
        raw_text: String,
    },

    /// Expected inline `ERROR:` or `WARNING:` directive did not match compiler diagnostics.
    #[display(
        "directive mismatch in '{}' at line {line}: expected '{expected}', observed '{observed}'",
        file.display()
    )]
    #[from(ignore)]
    DirectiveMismatch {
        /// Source file under test.
        file: PathBuf,
        /// 1-based line number associated with the mismatch.
        line: usize,
        /// Expected diagnostic substring or rejection marker.
        expected: String,
        /// Observed compiler diagnostic output.
        observed: String,
    },

    /// Symbol resolution dump differed from inline `DEF:` / `REF:` expectations.
    #[display(
        "symbol dump mismatch in '{}' for '{symbol}': expected '{expected}', actual '{actual}'",
        file.display()
    )]
    #[from(ignore)]
    SymbolDumpMismatch {
        /// Source file under test.
        file: PathBuf,
        /// Symbol identifier whose metadata differed.
        symbol: String,
        /// Expected symbol signature/scope description.
        expected: String,
        /// Actual symbol dump entry.
        actual: String,
    },

    /// Compiled module interface (`.ocmi`) roundtrip unparse differed from expected signature.
    #[display(
        "CMI roundtrip mismatch in '{}': expected '{expected}', unparsed '{actual}'",
        file.display()
    )]
    #[from(ignore)]
    CmiRoundtripMismatch {
        /// Interface or implementation file under test.
        file: PathBuf,
        /// Expected canonical OCaml signature block.
        expected: String,
        /// Unparsed signature produced from `.ocmi`.
        actual: String,
    },

    /// Reference `ocamlc.opt` bytecode and `ocamlopt.opt` native runs disagreed during calibration.
    #[display("oracle calibration failed for '{}': {details}", test_path.display())]
    #[from(ignore)]
    OracleCalibrationFailure {
        /// OCaml conformance test path.
        test_path: PathBuf,
        /// Detailed diff between bytecode and native reference executions.
        details: String,
    },

    /// `olang` execution diverged from the black-box `ocamlopt.opt` 5.x oracle.
    #[display("differential oracle mismatch for '{}': {details}", test_path.display())]
    #[from(ignore)]
    OracleComparisonMismatch {
        /// OCaml conformance test path.
        test_path: PathBuf,
        /// Detailed diff between `olang` and `ocamlopt.opt` executions.
        details: String,
    },

    /// File violated `Apache-2.0 WITH LLVM-exception` SPDX or clean-room `SPEC:` policy.
    #[display("provenance violation in '{}': {reason}", path.display())]
    #[from(ignore)]
    ProvenanceViolation {
        /// Offending repository file path.
        path: PathBuf,
        /// Explanation of missing SPDX header, prohibited license text, or missing `SPEC:` link.
        reason: String,
    },

    /// Downloaded external corpus archive failed SHA-256 verification.
    #[display(
        "SHA-256 mismatch for corpus suite '{suite}': expected {expected_hex}, got {actual_hex}"
    )]
    #[from(ignore)]
    CorpusChecksumMismatch {
        /// Name of the external permissive test suite.
        suite: String,
        /// Expected 64-character lowercase hex SHA-256 digest.
        expected_hex: String,
        /// Computed 64-character lowercase hex SHA-256 digest.
        actual_hex: String,
    },

    /// Downloaded external corpus archive contained an unlisted or non-permissive license.
    #[display(
        "disallowed license '{detected}' for corpus suite '{suite}' (allowed: {allowed_summary})"
    )]
    #[from(ignore)]
    CorpusDisallowedLicense {
        /// Name of the external test suite.
        suite: String,
        /// Detected license identifier or header summary.
        detected: String,
        /// Comma-separated list of allowed permissive SPDX identifiers.
        allowed_summary: String,
    },

    /// TOML manifest failed to parse or validate.
    #[display("failed to parse manifest '{}': {message}", path.display())]
    #[from(ignore)]
    ManifestParse {
        /// Path to the TOML manifest file.
        path: PathBuf,
        /// Parser error message.
        message: String,
    },

    /// JSON document failed to parse or validate.
    #[display("failed to parse JSON in '{context}': {message}")]
    #[from(ignore)]
    JsonParse {
        /// Context or path of the JSON payload.
        context: String,
        /// Parser error message.
        message: String,
    },

    /// File, module, struct/enum/trait, function, or function argument lacked required documentation.
    #[display(
        "documentation coverage violation in '{}' ({item_kind} '{item_name}'): {missing_element}",
        file.display()
    )]
    #[from(ignore)]
    DocCoverageViolation {
        /// Source file missing documentation.
        file: PathBuf,
        /// Category of item (`file`, `module`, `struct`, `enum`, `trait`, `function`, `argument`).
        item_kind: &'static str,
        /// Identifier of the undocumented item.
        item_name: String,
        /// Specific missing doc requirement (e.g., `# Arguments` entry for `param`).
        missing_element: String,
    },

    /// Function, line, or branch test coverage fell below 100.00%.
    #[display(
        "test coverage violation for metric '{metric}': {percent_bps} bps ({uncovered_count} uncovered)"
    )]
    #[from(ignore)]
    TestCoverageViolation {
        /// Coverage dimension (`functions`, `lines`, or `branches`).
        metric: &'static str,
        /// Coverage expressed in basis points (`10000` == `100.00%`) to avoid float imprecision.
        percent_bps: u32,
        /// Exact number of uncovered functions, lines, or branches.
        uncovered_count: u64,
    },

    /// Source file contained a forbidden construct (`unwrap`, `panic!`, `Box<dyn Error>`, `#[allow]`).
    #[display("code hygiene violation in '{}' at line {line}: {construct}", file.display())]
    #[from(ignore)]
    CodeHygieneViolation {
        /// Source file containing the forbidden construct.
        file: PathBuf,
        /// 1-based line number of the violation.
        line: usize,
        /// Description of the forbidden syntax or attribute.
        construct: String,
    },

    /// Deterministic OCaml 5 fuzzer encountered a generation or shrinking invariant error.
    #[display("fuzz generator error (seed {seed}): {reason}")]
    #[from(ignore)]
    FuzzGeneration {
        /// Deterministic seed associated with the generation run.
        seed: u64,
        /// Description of the generation failure.
        reason: String,
    },

    /// Requested frontend phase in `olang-fc1` stub is not yet implemented (used for LIT `XFAIL`).
    #[display("frontend phase '{phase_name}' ({cli_flag}) is not yet implemented")]
    #[from(ignore)]
    PhaseNotImplemented {
        /// Canonical name of the frontend compiler phase.
        phase_name: &'static str,
        /// CLI flag that selected the phase.
        cli_flag: &'static str,
    },

    /// Invalid or missing command-line arguments supplied to an `olang` CLI tool.
    #[display("CLI usage error in '{tool}': {message}")]
    #[from(ignore)]
    CliUsage {
        /// Name of the binary or subcommand.
        tool: &'static str,
        /// Actionable explanation of the invalid flag or argument.
        message: String,
    },

    /// Source preprocessor or `# <line> "<file>"` directive validation failure.
    #[display("preprocess error in '{}' at line {line}: {message}", file.display())]
    #[from(ignore)]
    Preprocess {
        /// Source file path where preprocessing failed.
        file: PathBuf,
        /// 1-based physical line number of the error.
        line: usize,
        /// Description of the malformed directive or preprocessor filter failure.
        message: String,
    },

    /// Lexical tokenization error in an OCaml `.ml` or `.mli` source unit.
    #[display(
        "lexical error in '{}' at {line}:{column}: {message}",
        file.display()
    )]
    #[from(ignore)]
    Lexical {
        /// Logical source file path.
        file: PathBuf,
        /// 1-based logical line number.
        line: usize,
        /// 1-based UTF-8 column number.
        column: usize,
        /// Explanation of the invalid literal, escape, or unterminated token.
        message: String,
    },

    /// Surface syntax parse error in an OCaml `.ml` or `.mli` source unit.
    #[display(
        "syntax error in '{}' at {line}:{column}: expected {expected}, found {found}",
        file.display()
    )]
    #[from(ignore)]
    Syntax {
        /// Logical source file path.
        file: PathBuf,
        /// 1-based logical line number.
        line: usize,
        /// 1-based UTF-8 column number.
        column: usize,
        /// Expected grammar construct or token summary.
        expected: String,
        /// Observed offending token description.
        found: String,
    },

    /// Unbound or ambiguous identifier during multi-namespace lexical scope resolution.
    #[display(
        "name resolution error in '{}' at {line}:{column} ({namespace} '{symbol}'): {reason}",
        file.display()
    )]
    #[from(ignore)]
    NameResolution {
        /// Logical source file path.
        file: PathBuf,
        /// 1-based logical line number.
        line: usize,
        /// 1-based UTF-8 column number.
        column: usize,
        /// Unbound or colliding identifier text.
        symbol: String,
        /// OCaml namespace (`value`, `type`, `constructor`, `label`, `module`, `module-type`, `class`).
        namespace: &'static str,
        /// Explanation of why resolution failed.
        reason: String,
    },

    /// Hindley-Milner, row, higher-rank, or labeled-tuple type unification failure.
    #[display(
        "type error in '{}' at {line}:{column}: expected type '{expected_ty}', got '{actual_ty}' ({detail})",
        file.display()
    )]
    #[from(ignore)]
    TypeMismatch {
        /// Logical source file path.
        file: PathBuf,
        /// 1-based logical line number.
        line: usize,
        /// 1-based UTF-8 column number.
        column: usize,
        /// Formatted expected OCaml type expression.
        expected_ty: String,
        /// Formatted inferred OCaml type expression.
        actual_ty: String,
        /// Additional unification context (occurs check, value restriction, row tag, etc.).
        detail: String,
    },

    /// Existential GADT skolem or local `let type` constructor escaped its lexical scope.
    #[display(
        "type scope escape in '{}' at {line}:{column}: local/existential type '{skolem_name}' would escape its scope",
        file.display()
    )]
    #[from(ignore)]
    GadtScopeEscape {
        /// Logical source file path.
        file: PathBuf,
        /// 1-based logical line number.
        line: usize,
        /// 1-based UTF-8 column number.
        column: usize,
        /// Name of the escaping skolem or local generative type constructor.
        skolem_name: String,
    },

    /// Module structure, functor application, or `.mli` signature conformance error.
    #[display(
        "module signature mismatch in '{}' at {line}:{column} for '{component}': {reason}",
        file.display()
    )]
    #[from(ignore)]
    ModuleSignatureMismatch {
        /// Logical source file path.
        file: PathBuf,
        /// 1-based logical line number.
        line: usize,
        /// 1-based UTF-8 column number.
        column: usize,
        /// Module, type, or value component name where mismatch occurred.
        component: String,
        /// Explanation of missing component, variance mismatch, or incompatible type equation.
        reason: String,
    },

    /// `module rec` or `let rec` violated static constructive initialization safety rules.
    #[display(
        "unsafe recursive definition in '{}' at line {line}: {cycle_summary}",
        file.display()
    )]
    #[from(ignore)]
    RecursiveModuleUnsafe {
        /// Logical source file path.
        file: PathBuf,
        /// 1-based logical line number.
        line: usize,
        /// Description of the unguarded initialization dependency cycle.
        cycle_summary: String,
    },

    /// Pattern matrix typing, or-pattern variable mismatch, or invalid refutation clause error.
    #[display(
        "pattern error in '{}' at {line}:{column}: {reason}",
        file.display()
    )]
    #[from(ignore)]
    PatternCheck {
        /// Logical source file path.
        file: PathBuf,
        /// 1-based logical line number.
        line: usize,
        /// 1-based UTF-8 column number.
        column: usize,
        /// Explanation of the pattern error (e.g., inhabited refutation `.` or mismatched `|` bindings).
        reason: String,
    },

    /// `.ocmi` compiled module interface binary/canonical codec failure.
    #[display("CMI serialization error at '{}': {reason}", path.display())]
    #[from(ignore)]
    CmiSerialization {
        /// Path to the `.ocmi` interface artifact.
        path: PathBuf,
        /// Explanation of magic mismatch, corrupted payload, or version skew.
        reason: String,
    },

    /// Typed AST to `hloml` MLIR lowering failure.
    #[display(
        "AST lowering failure ({phase}) in '{}' at line {line}: {reason}",
        file.display()
    )]
    #[from(ignore)]
    AstLowering {
        /// Lowering sub-phase name (`pattern-matrix`, `closure-lower`, `module-lower`, etc.).
        phase: &'static str,
        /// Source file being lowered.
        file: PathBuf,
        /// 1-based logical line number.
        line: usize,
        /// Description of the lowering invariant failure.
        reason: String,
    },

    /// Mid-end MLIR optimization or dialect conversion pass failure (`hloml` -> `oml` -> `llvm`).
    #[display("MLIR pass '{pass_name}' failed on '{artifact}': {diagnostic}")]
    #[from(ignore)]
    MlirPassFailure {
        /// Canonical name of the optimization or conversion pass.
        pass_name: &'static str,
        /// Module or source artifact identifier.
        artifact: String,
        /// Detailed pass diagnostic message.
        diagnostic: String,
    },

    /// LLVM 23 IR translation, `PassBuilder` optimization, or native object emission failure.
    #[display("LLVM codegen failed for target '{target_triple}' on '{artifact}': {reason}")]
    #[from(ignore)]
    LlvmCodegen {
        /// Target triple string (`aarch64-apple-darwin`, `x86_64-unknown-linux-gnu`, etc.).
        target_triple: String,
        /// Module or object artifact identifier.
        artifact: String,
        /// Underlying LLVM diagnostic message.
        reason: String,
    },

    /// Native executable or static archive linking failure in `olang-driver`.
    #[display("native link failed for '{}': {reason}", executable.display())]
    #[from(ignore)]
    NativeLink {
        /// Target output executable path.
        executable: PathBuf,
        /// Linker error summary.
        reason: String,
    },

    /// Clean-room `olang-rt` runtime initialization, GC, fiber, or demarshaling fault.
    #[display("olang-rt fault in '{subsystem}': {reason}")]
    #[from(ignore)]
    RuntimeFault {
        /// Runtime subsystem label (`domain`, `gc-minor`, `gc-major`, `fiber`, `marshal`, `events`).
        subsystem: &'static str,
        /// Detailed runtime error reason.
        reason: String,
    },

    /// In-memory `melior` / MLIR `llvm` dialect operation construction or verification failure.
    #[display("LLVM dialect build error in '{operation}': {reason}")]
    #[from(ignore)]
    LlvmDialectBuild {
        /// Name or context of the `llvm` dialect operation or module being constructed.
        operation: String,
        /// Detailed builder or MLIR operation verifier failure message.
        reason: String,
    },

    /// Visual Studio C++ toolset, Windows SDK/UCRT, or LLVM 23 COFF tool discovery failure.
    #[display(
        "MSVC toolchain discovery failed for '{component}' (searched: {searched_locations}): {reason}"
    )]
    #[from(ignore)]
    MsvcToolchainDiscovery {
        /// Missing or incompatible toolchain component (`cl.exe`, `lld-link.exe`, `ucrt.lib`, etc.).
        component: &'static str,
        /// Summary of environment variables, registry/vswhere queries, and directories probed.
        searched_locations: String,
        /// Actionable explanation of why discovery or validation failed.
        reason: String,
    },

    /// Malformed DOS/PE/COFF header or invalid `.llvm_stackmaps` section bounds in a Windows image.
    #[display("PE/COFF image parse error in '{artifact}' at byte offset {offset}: {reason}")]
    #[from(ignore)]
    PeImageParse {
        /// Name or path of the PE/COFF executable or object artifact.
        artifact: String,
        /// Zero-based byte offset within the image where validation failed.
        offset: usize,
        /// Detailed explanation of the malformed header, magic, or section range.
        reason: String,
    },

    /// Profile-Guided Optimization (`-fprofile-generate` / `-fprofile-use`) profile failure.
    #[display(
        "PGO profile error during '{stage}' at '{}': {reason}",
        profile_path.display()
    )]
    #[from(ignore)]
    PgoProfile {
        /// Filesystem path to the `.profraw` directory or merged `.profdata` artifact.
        profile_path: PathBuf,
        /// PGO pipeline stage (`instrument-generate` or `profile-use`).
        stage: &'static str,
        /// Explanation of the missing, unreadable, or incompatible profile data.
        reason: String,
    },

    /// WebAssembly toolchain, WASI sysroot, or target runtime (`libolang_rt.a`) discovery failure.
    #[display(
        "WASM toolchain discovery failed for '{component}' (target '{target_triple}', searched: {searched_locations}): {reason}"
    )]
    #[from(ignore)]
    WasmToolchainDiscovery {
        /// Missing or incompatible WASM toolchain component (`wasm-ld`, `libolang_rt.a`, `wasi-sysroot`, etc.).
        component: &'static str,
        /// Target WebAssembly triple (`wasm32-wasip1`, `wasm32-unknown-unknown`, etc.).
        target_triple: String,
        /// Summary of environment variables and filesystem paths probed.
        searched_locations: String,
        /// Actionable explanation of why discovery or validation failed.
        reason: String,
    },

    /// Malformed WebAssembly binary header, LEB128 section, or post-link import/export invariant failure.
    #[display(
        "WASM binary validation failed in '{}' at byte offset {offset}: {reason}",
        artifact.display()
    )]
    #[from(ignore)]
    WasmBinaryValidation {
        /// Path to the `.wasm` module or relocatable `.o` object artifact.
        artifact: PathBuf,
        /// Zero-based byte offset within the binary where validation failed.
        offset: usize,
        /// Detailed explanation of the malformed magic, section bounds, or unresolved import/export.
        reason: String,
    },

    /// WebAssembly ES Module (`.mjs`), TypeScript (`.d.ts`), or WIT (`.wit`) bindings generation failure.
    #[display(
        "WASM bindings generation failed for '{}' (profile '{target_profile}'): {reason}",
        artifact.display()
    )]
    #[from(ignore)]
    WasmBindingsGeneration {
        /// Target bindings artifact path (`.mjs`, `.d.ts`, or `.wit`).
        artifact: PathBuf,
        /// Target WebAssembly profile label (`wasm32-unknown-unknown`, `wasm32-wasip2`, etc.).
        target_profile: &'static str,
        /// Explanation of the unsupported FFI type or conflicting export signature.
        reason: String,
    },

    /// Post-link WebAssembly optimization (`wasm-opt`, `--asyncify`, split-DWARF, or componentization) failure.
    #[display(
        "WASM post-link optimization failed during '{stage}' on '{}': {reason}",
        binary_path.display()
    )]
    #[from(ignore)]
    WasmOptimization {
        /// Path to the `.wasm` binary being optimized or componentized.
        binary_path: PathBuf,
        /// Optimization or packaging stage (`wasm-opt`, `asyncify`, `split-dwarf`, `wasip2-component`).
        stage: &'static str,
        /// Detailed optimizer or post-processor error reason.
        reason: String,
    },

    /// Unexpanded `[%ext ...]` or `[%%ext ...]` PPX extension node survived into semantic checking.
    #[display(
        "uninterpreted extension '{ext_name}' in '{}' at {line}:{column}",
        file.display()
    )]
    #[from(ignore)]
    UninterpretedExtension {
        /// Logical source file path.
        file: PathBuf,
        /// 1-based logical line number.
        line: usize,
        /// 1-based UTF-8 column number.
        column: usize,
        /// Name of the unexpanded extension node.
        ext_name: String,
    },

    /// Imported `.ocmi` / `.ocmx` SHA-256 assumption digest mismatched during separate compilation or linking.
    #[display(
        "inconsistent assumptions over interface '{interface_name}' imported by '{importing_unit}' at '{}' ({digest_mismatch})",
        artifact_path.display()
    )]
    #[from(ignore)]
    InconsistentAssumptions {
        /// Compilation unit importing the stale interface.
        importing_unit: String,
        /// Module name whose interface digest mismatched.
        interface_name: String,
        /// Summary of expected vs observed SHA-256 interface digests.
        digest_mismatch: String,
        /// Path of the conflicting `.ocmi` or `.ocmx` artifact.
        artifact_path: PathBuf,
    },

    /// Direct construction or implicit unification violated a `private` type or `private` row declaration.
    #[display(
        "private type error in '{}' at {line}:{column} on '{type_name}': {reason}",
        file.display()
    )]
    #[from(ignore)]
    PrivateTypeViolation {
        /// Logical source file path.
        file: PathBuf,
        /// 1-based logical line number.
        line: usize,
        /// 1-based UTF-8 column number.
        column: usize,
        /// Name of the `private` type constructor.
        type_name: String,
        /// Explanation of the forbidden construction or non-coerced unification.
        reason: String,
    },

    /// Declared variance (`+`, `-`) or injectivity (`!`) annotation contradicted type definition body.
    #[display(
        "variance/injectivity error in '{}' at {line}:{column} on '{type_name}': {reason}",
        file.display()
    )]
    #[from(ignore)]
    InvalidVarianceOrInjectivity {
        /// Logical source file path.
        file: PathBuf,
        /// 1-based logical line number.
        line: usize,
        /// 1-based UTF-8 column number.
        column: usize,
        /// Name of the offending type constructor.
        type_name: String,
        /// Explanation of the variance or injectivity contradiction.
        reason: String,
    },

    /// Invalid `[@@unboxed]`, `[@@immediate]`, or `[@@immediate64]` representation attribute on a type declaration.
    #[display(
        "representation attribute error in '{}' at {line}:{column} on '{type_name}': {reason}",
        file.display()
    )]
    #[from(ignore)]
    UnboxedAttributeInvalid {
        /// Logical source file path.
        file: PathBuf,
        /// 1-based logical line number.
        line: usize,
        /// 1-based UTF-8 column number.
        column: usize,
        /// Name of the offending type declaration.
        type_name: String,
        /// Explanation of why unboxing or immediacy is illegal.
        reason: String,
    },

    /// Unguarded cyclic type abbreviation (`type t = t` or non-`-rectypes` cycle).
    #[display(
        "cyclic type abbreviation in '{}' at {line}:{column}: {cycle_path}",
        file.display()
    )]
    #[from(ignore)]
    CyclicTypeAbbreviation {
        /// Logical source file path.
        file: PathBuf,
        /// 1-based logical line number.
        line: usize,
        /// 1-based UTF-8 column number.
        column: usize,
        /// Description of the cyclic type abbreviation path.
        cycle_path: String,
    },

    /// Invalid or truncated `Printf` / `Format` / `Scanf` format-string specifier.
    #[display(
        "invalid format string in '{}' at {line}:{column}: {reason}",
        file.display()
    )]
    #[from(ignore)]
    FormatStringInvalid {
        /// Logical source file path.
        file: PathBuf,
        /// 1-based logical line number.
        line: usize,
        /// 1-based UTF-8 column number.
        column: usize,
        /// Detailed explanation of the invalid conversion specifier.
        reason: String,
    },

    /// Library archive (`.cmxa`/`.ocmxa`), shared plugin (`.cmxs`), or `-pack` packaging failure.
    #[display(
        "archive packaging error ({format}) at '{}': {reason}",
        archive_path.display()
    )]
    #[from(ignore)]
    ArchivePackaging {
        /// Target archive or plugin output path.
        archive_path: PathBuf,
        /// Archive format (`cmxa`, `cmxs`, `cma`, `pack`).
        format: &'static str,
        /// Explanation of the packaging or assumption failure.
        reason: String,
    },

    /// Bytecode compilation (`olangc`), verification, or VM execution (`olangrun`) failure.
    #[display("bytecode error in '{artifact}': {reason}")]
    #[from(ignore)]
    BytecodeExecution {
        /// Bytecode file or phrase label.
        artifact: String,
        /// Detailed verification or execution error reason.
        reason: String,
    },

    /// Lexer/parser generator (`olang-lex`, `olang-yacc`) or platform tool (`olang-dep`, `olang-doc`) error.
    #[display("tool '{tool}' error in '{}' at {line}:{column}: {reason}", path.display())]
    #[from(ignore)]
    ToolGeneration {
        /// Platform tool name (`olang-lex`, `olang-yacc`, `olang-dep`, `olang-doc`, `olang-fmt`).
        tool: &'static str,
        /// Input grammar or source path.
        path: PathBuf,
        /// 1-based line number.
        line: usize,
        /// 1-based column number.
        column: usize,
        /// Detailed error description.
        reason: String,
    },

    /// JSON-RPC Language Server Protocol (`olang-lsp`) framing or request failure.
    #[display("LSP protocol error ({method}): {reason}")]
    #[from(ignore)]
    LspProtocol {
        /// JSON-RPC method or transport stage.
        method: String,
        /// Detailed protocol error description.
        reason: String,
    },

    /// Binary `.cmi`/`.ocmi` v2 or `.cmt`/`.ocmt` v2 schema version or structural codec failure.
    #[display(
        "binary {format} codec error at '{}' (expected v{expected_version}, found v{observed_version}): {reason}",
        path.display()
    )]
    #[from(ignore)]
    BinaryArtifactCodec {
        /// Filesystem path of the `.cmi`/`.ocmi` or `.cmt`/`.ocmt` artifact.
        path: PathBuf,
        /// Artifact family (`"cmi"` or `"cmt"`).
        format: &'static str,
        /// Expected binary schema version (`2`).
        expected_version: u32,
        /// Observed schema version in header (`0` if magic header was unrecognized).
        observed_version: u32,
        /// Detailed codec validation failure message.
        reason: String,
    },

    /// Runtime `Dynlink` plugin verification, policy, or OS dynamic-loader failure.
    #[display("Dynlink error loading '{}': {kind}", plugin_path.display())]
    #[from(ignore)]
    DynlinkError {
        /// Filesystem path of the `.cmxs` or `.cmo`/`.cma` plugin.
        plugin_path: PathBuf,
        /// Typed `Dynlink.error` failure classification.
        kind: DynlinkErrorKind,
    },

    /// Out-of-process binary-AST `-ppx` bridge protocol, magic, or AST conversion failure.
    #[display("PPX bridge error for '{rewriter}' during '{stage}': {reason}")]
    #[from(ignore)]
    PpxBridgeProtocol {
        /// Command or executable name of the external PPX rewriter.
        rewriter: String,
        /// Protocol stage (`"encode-ast"`, `"invoke-rewriter"`, `"decode-ast"`, `"cookie-sync"`).
        stage: &'static str,
        /// Detailed protocol or magic mismatch description.
        reason: String,
    },

    /// Hardware guard-page (`sigaltstack` / Windows VEH) or fiber stack overflow classified for OCaml `Stack_overflow`.
    #[display(
        "recovered stack overflow on domain {domain_id} at fault address 0x{fault_addr:016x} ({context})"
    )]
    #[from(ignore)]
    StackOverflowRecovered {
        /// Numeric runtime domain identifier where stack exhaustion occurred.
        domain_id: u32,
        /// Faulting guard-page or stack-limit virtual address.
        fault_addr: u64,
        /// Execution context (`"os-thread-stack"`, `"fiber-guard-page"`, or `"bytecode-call-stack"`).
        context: String,
    },

    /// `[@@ocaml.alert]` triggered on a referenced item while promoted to a fatal error via `-alert @<name>`.
    #[display(
        "alert '{alert_name}' in '{}' at {line}:{column}: {message}",
        file.display()
    )]
    #[from(ignore)]
    FatalAlert {
        /// Logical source file path of the reference site.
        file: PathBuf,
        /// 1-based logical line number.
        line: usize,
        /// 1-based UTF-8 column number.
        column: usize,
        /// Alert category identifier (e.g. `"deprecated"`, `"unsafe"`).
        alert_name: String,
        /// Alert payload message attached to the target declaration.
        message: String,
    },

    /// Syntax construct or `Stdlib` module requires a newer target `OcamlStandard` than configured.
    #[display(
        "feature '{feature}' in '{}' at {line}:{column} requires {required_standard}, but target standard is {active_standard}",
        file.display()
    )]
    #[from(ignore)]
    UnsupportedOcamlStandard {
        /// Logical source file path.
        file: PathBuf,
        /// 1-based logical line number.
        line: usize,
        /// 1-based UTF-8 column number.
        column: usize,
        /// Name of the era-gated OCaml syntax construct or `Stdlib` module.
        feature: String,
        /// Minimum OCaml standard token required (e.g. `"ocaml5.4"`).
        required_standard: &'static str,
        /// Active configured OCaml standard token (e.g. `"ocaml5.2"`).
        active_standard: &'static str,
    },
}

impl OlangError {
    /// Constructs a contextualized [`OlangError::Io`] from a path and [`std::io::Error`].
    ///
    /// # Arguments
    /// * `path` - Filesystem path associated with the failed I/O operation.
    /// * `source` - Underlying OS error returned by `std::fs` or `std::io`.
    ///
    /// # Returns
    /// A populated [`OlangError::Io`] variant.
    #[must_use]
    pub fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }

    /// Constructs a contextualized [`OlangError::Utf8`] from a borrowed slice decode error.
    ///
    /// # Arguments
    /// * `context` - Human-readable label identifying the byte slice being decoded.
    /// * `source` - Underlying [`std::str::Utf8Error`].
    ///
    /// # Returns
    /// A populated [`OlangError::Utf8`] variant.
    #[must_use]
    pub fn utf8_slice(context: impl Into<String>, source: std::str::Utf8Error) -> Self {
        Self::Utf8 {
            context: context.into(),
            source: Utf8SourceError::Slice(source),
        }
    }

    /// Constructs a contextualized [`OlangError::Utf8`] from an owned byte vector decode error.
    ///
    /// # Arguments
    /// * `context` - Human-readable label identifying the byte vector being decoded.
    /// * `source` - Underlying [`std::string::FromUtf8Error`].
    ///
    /// # Returns
    /// A populated [`OlangError::Utf8`] variant.
    #[must_use]
    pub fn utf8_owned(context: impl Into<String>, source: std::string::FromUtf8Error) -> Self {
        Self::Utf8 {
            context: context.into(),
            source: Utf8SourceError::Owned(source),
        }
    }

    /// Constructs an [`OlangError::InconsistentAssumptions`] recording expected and actual SHA-256 hex digests.
    ///
    /// # Arguments
    /// * `importing_unit` - Name of the compilation unit importing the stale interface.
    /// * `interface_name` - Module name whose SHA-256 interface digest conflicted.
    /// * `expected_sha256` - Expected 64-character hex SHA-256 digest recorded in assumptions.
    /// * `actual_sha256` - Observed 64-character hex SHA-256 digest on disk or at link time.
    /// * `artifact_path` - Path to the conflicting `.cmi`/`.ocmi` or `.cmx`/`.ocmx` file.
    ///
    /// # Returns
    /// Populated [`OlangError::InconsistentAssumptions`] variant.
    #[must_use]
    pub fn inconsistent_assumptions(
        importing_unit: impl Into<String>,
        interface_name: impl Into<String>,
        expected_sha256: &str,
        actual_sha256: &str,
        artifact_path: impl Into<PathBuf>,
    ) -> Self {
        Self::InconsistentAssumptions {
            importing_unit: importing_unit.into(),
            interface_name: interface_name.into(),
            digest_mismatch: format!(
                "expected SHA-256 {expected_sha256}, observed {actual_sha256}"
            ),
            artifact_path: artifact_path.into(),
        }
    }

    /// Renders a compiler diagnostic honoring `-error-style`, `-color`, and multi-span [`TypeDiffStep`] errortraces.
    ///
    /// # Arguments
    /// * `style` - [`DiagnosticErrorStyle`] (`Contextual` multi-line errortrace vs `Short` single-line).
    /// * `color` - [`DiagnosticColorMode`] (`Auto`, `Always`, or `Never`).
    /// * `terminal` - [`TerminalAnsiSupport`] capability of the output stream.
    /// * `errortrace` - Ordered unification [`TypeDiffStep`] frames (appended when `style` is `Contextual`).
    ///
    /// # Returns
    /// `Some(rendered_diagnostic)` for source-located compiler errors, or `None` for non-diagnostic errors.
    #[must_use]
    pub fn format_styled_diagnostic(
        &self,
        style: DiagnosticErrorStyle,
        color: DiagnosticColorMode,
        terminal: TerminalAnsiSupport,
        errortrace: &[TypeDiffStep],
    ) -> Option<String> {
        let primary = self.format_compiler_diagnostic()?;
        let ansi = color.uses_ansi(terminal);
        let styled_primary = if ansi {
            primary.replacen(": error: ", ": \x1b[1;31merror:\x1b[0m ", 1)
        } else {
            primary
        };
        if style == DiagnosticErrorStyle::Short || errortrace.is_empty() {
            return Some(styled_primary);
        }
        let (trace_tag, note_tag, help_tag) = if ansi {
            (
                "\x1b[1;36mtrace:\x1b[0m",
                "\x1b[1;34mnote:\x1b[0m",
                "\x1b[1;32mhelp:\x1b[0m",
            )
        } else {
            ("trace:", "note:", "help:")
        };
        let mut out = styled_primary;
        for step in errortrace {
            let _ = write!(
                out,
                "\n  = {trace_tag} type '{}' is not compatible with type '{}'",
                step.actual_head, step.expected_head
            );
            if let Some(span) = &step.secondary_span {
                let _ = write!(
                    out,
                    "\n  --> {}:{}:{}: {note_tag} {}",
                    span.file.display(),
                    span.line,
                    span.column,
                    span.label
                );
            }
            if let Some(hint) = &step.suggestion {
                let _ = write!(out, "\n  = {help_tag} {hint}");
            }
        }
        Some(out)
    }

    /// Formats source-location compiler errors as `<file>:<line>:<col>: error: <message>`.
    ///
    /// # Returns
    /// `Some(formatted_line)` for frontend/semantic/lowering diagnostics carrying source coordinates,
    /// or `None` for infrastructure, CLI, oracle, audit, codegen, and runtime errors.
    #[must_use]
    pub fn format_compiler_diagnostic(&self) -> Option<String> {
        match self {
            Self::Preprocess {
                file,
                line,
                message,
            } => Some(fmt_loc_err(file, *line, 1, message)),
            Self::Lexical {
                file,
                line,
                column,
                message,
            } => Some(fmt_loc_err(file, *line, *column, message)),
            Self::Syntax {
                file,
                line,
                column,
                expected,
                found,
            } => Some(fmt_loc_err(
                file,
                *line,
                *column,
                format!("syntax error: expected {expected}, found {found}"),
            )),
            Self::NameResolution { .. }
            | Self::TypeMismatch { .. }
            | Self::GadtScopeEscape { .. }
            | Self::ModuleSignatureMismatch { .. }
            | Self::RecursiveModuleUnsafe { .. }
            | Self::PatternCheck { .. }
            | Self::AstLowering { .. }
            | Self::Io { .. }
            | Self::Utf8 { .. }
            | Self::InvalidDomainValue { .. }
            | Self::IntegerOutOfRange { .. }
            | Self::ProcessSpawn { .. }
            | Self::ProcessTimeout { .. }
            | Self::ProcessNonZeroExit { .. }
            | Self::MlirParse { .. }
            | Self::MlirIrdlRegistration { .. }
            | Self::MlirVerification { .. }
            | Self::DirectiveSyntax { .. }
            | Self::DirectiveMismatch { .. }
            | Self::SymbolDumpMismatch { .. }
            | Self::CmiRoundtripMismatch { .. }
            | Self::OracleCalibrationFailure { .. }
            | Self::OracleComparisonMismatch { .. }
            | Self::ProvenanceViolation { .. }
            | Self::CorpusChecksumMismatch { .. }
            | Self::CorpusDisallowedLicense { .. }
            | Self::ManifestParse { .. }
            | Self::JsonParse { .. }
            | Self::DocCoverageViolation { .. }
            | Self::TestCoverageViolation { .. }
            | Self::CodeHygieneViolation { .. }
            | Self::FuzzGeneration { .. }
            | Self::PhaseNotImplemented { .. }
            | Self::CliUsage { .. }
            | Self::CmiSerialization { .. }
            | Self::MlirPassFailure { .. }
            | Self::LlvmCodegen { .. }
            | Self::NativeLink { .. }
            | Self::RuntimeFault { .. }
            | Self::LlvmDialectBuild { .. }
            | Self::MsvcToolchainDiscovery { .. }
            | Self::PeImageParse { .. }
            | Self::PgoProfile { .. }
            | Self::WasmToolchainDiscovery { .. }
            | Self::WasmBinaryValidation { .. }
            | Self::WasmBindingsGeneration { .. }
            | Self::WasmOptimization { .. }
            | Self::UninterpretedExtension { .. }
            | Self::InconsistentAssumptions { .. }
            | Self::PrivateTypeViolation { .. }
            | Self::InvalidVarianceOrInjectivity { .. }
            | Self::UnboxedAttributeInvalid { .. }
            | Self::CyclicTypeAbbreviation { .. }
            | Self::FormatStringInvalid { .. }
            | Self::ArchivePackaging { .. }
            | Self::BytecodeExecution { .. }
            | Self::ToolGeneration { .. }
            | Self::LspProtocol { .. }
            | Self::BinaryArtifactCodec { .. }
            | Self::DynlinkError { .. }
            | Self::PpxBridgeProtocol { .. }
            | Self::StackOverflowRecovered { .. }
            | Self::FatalAlert { .. }
            | Self::UnsupportedOcamlStandard { .. } => self.format_typing_diagnostic(),
        }
    }

    /// Formats name-resolution, type-mismatch, and downstream semantic diagnostics.
    ///
    /// # Returns
    /// `Some(formatted_line)` for typing/semantic/lowering diagnostics, or `None` otherwise.
    #[must_use]
    fn format_typing_diagnostic(&self) -> Option<String> {
        match self {
            Self::NameResolution {
                file,
                line,
                column,
                symbol,
                namespace,
                reason,
            } => Some(fmt_loc_err(
                file,
                *line,
                *column,
                format!("{reason} ({namespace} '{symbol}')"),
            )),
            Self::TypeMismatch {
                file,
                line,
                column,
                expected_ty,
                actual_ty,
                detail,
            } => Some(fmt_type_mismatch(
                file,
                *line,
                *column,
                expected_ty,
                actual_ty,
                detail,
            )),
            Self::Preprocess { .. }
            | Self::Lexical { .. }
            | Self::Syntax { .. }
            | Self::GadtScopeEscape { .. }
            | Self::ModuleSignatureMismatch { .. }
            | Self::RecursiveModuleUnsafe { .. }
            | Self::PatternCheck { .. }
            | Self::AstLowering { .. }
            | Self::Io { .. }
            | Self::Utf8 { .. }
            | Self::InvalidDomainValue { .. }
            | Self::IntegerOutOfRange { .. }
            | Self::ProcessSpawn { .. }
            | Self::ProcessTimeout { .. }
            | Self::ProcessNonZeroExit { .. }
            | Self::MlirParse { .. }
            | Self::MlirIrdlRegistration { .. }
            | Self::MlirVerification { .. }
            | Self::DirectiveSyntax { .. }
            | Self::DirectiveMismatch { .. }
            | Self::SymbolDumpMismatch { .. }
            | Self::CmiRoundtripMismatch { .. }
            | Self::OracleCalibrationFailure { .. }
            | Self::OracleComparisonMismatch { .. }
            | Self::ProvenanceViolation { .. }
            | Self::CorpusChecksumMismatch { .. }
            | Self::CorpusDisallowedLicense { .. }
            | Self::ManifestParse { .. }
            | Self::JsonParse { .. }
            | Self::DocCoverageViolation { .. }
            | Self::TestCoverageViolation { .. }
            | Self::CodeHygieneViolation { .. }
            | Self::FuzzGeneration { .. }
            | Self::PhaseNotImplemented { .. }
            | Self::CliUsage { .. }
            | Self::CmiSerialization { .. }
            | Self::MlirPassFailure { .. }
            | Self::LlvmCodegen { .. }
            | Self::NativeLink { .. }
            | Self::RuntimeFault { .. }
            | Self::LlvmDialectBuild { .. }
            | Self::MsvcToolchainDiscovery { .. }
            | Self::PeImageParse { .. }
            | Self::PgoProfile { .. }
            | Self::WasmToolchainDiscovery { .. }
            | Self::WasmBinaryValidation { .. }
            | Self::WasmBindingsGeneration { .. }
            | Self::WasmOptimization { .. }
            | Self::UninterpretedExtension { .. }
            | Self::InconsistentAssumptions { .. }
            | Self::PrivateTypeViolation { .. }
            | Self::InvalidVarianceOrInjectivity { .. }
            | Self::UnboxedAttributeInvalid { .. }
            | Self::CyclicTypeAbbreviation { .. }
            | Self::FormatStringInvalid { .. }
            | Self::ArchivePackaging { .. }
            | Self::BytecodeExecution { .. }
            | Self::ToolGeneration { .. }
            | Self::LspProtocol { .. }
            | Self::BinaryArtifactCodec { .. }
            | Self::DynlinkError { .. }
            | Self::PpxBridgeProtocol { .. }
            | Self::StackOverflowRecovered { .. }
            | Self::FatalAlert { .. }
            | Self::UnsupportedOcamlStandard { .. } => self.format_sema_diagnostic(),
        }
    }

    /// Formats GADT, module, pattern, soundness, and AST-lowering compiler diagnostics with source coordinates.
    ///
    /// # Returns
    /// `Some(formatted_line)` for advanced semantic/lowering diagnostics, or `None` otherwise.
    #[must_use]
    pub fn format_sema_diagnostic(&self) -> Option<String> {
        match self {
            Self::GadtScopeEscape {
                file,
                line,
                column,
                skolem_name,
            } => Some(fmt_loc_err(
                file,
                *line,
                *column,
                format!("existential/local type '{skolem_name}' would escape its scope"),
            )),
            Self::ModuleSignatureMismatch {
                file,
                line,
                column,
                component,
                reason,
            } => Some(fmt_loc_err(
                file,
                *line,
                *column,
                format!("signature mismatch for '{component}': {reason}"),
            )),
            Self::RecursiveModuleUnsafe { .. }
            | Self::PatternCheck { .. }
            | Self::AstLowering { .. }
            | Self::UninterpretedExtension { .. }
            | Self::PrivateTypeViolation { .. }
            | Self::InvalidVarianceOrInjectivity { .. }
            | Self::UnboxedAttributeInvalid { .. }
            | Self::CyclicTypeAbbreviation { .. }
            | Self::FormatStringInvalid { .. }
            | Self::Preprocess { .. }
            | Self::Lexical { .. }
            | Self::Syntax { .. }
            | Self::NameResolution { .. }
            | Self::TypeMismatch { .. }
            | Self::Io { .. }
            | Self::Utf8 { .. }
            | Self::InvalidDomainValue { .. }
            | Self::IntegerOutOfRange { .. }
            | Self::ProcessSpawn { .. }
            | Self::ProcessTimeout { .. }
            | Self::ProcessNonZeroExit { .. }
            | Self::MlirParse { .. }
            | Self::MlirIrdlRegistration { .. }
            | Self::MlirVerification { .. }
            | Self::DirectiveSyntax { .. }
            | Self::DirectiveMismatch { .. }
            | Self::SymbolDumpMismatch { .. }
            | Self::CmiRoundtripMismatch { .. }
            | Self::OracleCalibrationFailure { .. }
            | Self::OracleComparisonMismatch { .. }
            | Self::ProvenanceViolation { .. }
            | Self::CorpusChecksumMismatch { .. }
            | Self::CorpusDisallowedLicense { .. }
            | Self::ManifestParse { .. }
            | Self::JsonParse { .. }
            | Self::DocCoverageViolation { .. }
            | Self::TestCoverageViolation { .. }
            | Self::CodeHygieneViolation { .. }
            | Self::FuzzGeneration { .. }
            | Self::PhaseNotImplemented { .. }
            | Self::CliUsage { .. }
            | Self::CmiSerialization { .. }
            | Self::MlirPassFailure { .. }
            | Self::LlvmCodegen { .. }
            | Self::NativeLink { .. }
            | Self::RuntimeFault { .. }
            | Self::LlvmDialectBuild { .. }
            | Self::MsvcToolchainDiscovery { .. }
            | Self::PeImageParse { .. }
            | Self::PgoProfile { .. }
            | Self::WasmToolchainDiscovery { .. }
            | Self::WasmBinaryValidation { .. }
            | Self::WasmBindingsGeneration { .. }
            | Self::WasmOptimization { .. }
            | Self::InconsistentAssumptions { .. }
            | Self::ArchivePackaging { .. }
            | Self::BytecodeExecution { .. }
            | Self::ToolGeneration { .. }
            | Self::LspProtocol { .. }
            | Self::BinaryArtifactCodec { .. }
            | Self::DynlinkError { .. }
            | Self::PpxBridgeProtocol { .. }
            | Self::StackOverflowRecovered { .. }
            | Self::FatalAlert { .. }
            | Self::UnsupportedOcamlStandard { .. } => self.format_lowering_diagnostic(),
        }
    }

    /// Formats recursive-module, pattern-matrix, AST-lowering, and soundness diagnostics.
    ///
    /// # Returns
    /// `Some(formatted_line)` for lowering/soundness variants, or `None` otherwise.
    #[must_use]
    fn format_lowering_diagnostic(&self) -> Option<String> {
        match self {
            Self::RecursiveModuleUnsafe {
                file,
                line,
                cycle_summary,
            } => Some(fmt_loc_err(
                file,
                *line,
                1,
                format!("unsafe recursive definition: {cycle_summary}"),
            )),
            Self::PatternCheck {
                file,
                line,
                column,
                reason,
            } => Some(fmt_loc_err(file, *line, *column, reason)),
            Self::AstLowering {
                phase,
                file,
                line,
                reason,
            } => Some(fmt_loc_err(
                file,
                *line,
                1,
                format!("lowering ({phase}): {reason}"),
            )),
            Self::UninterpretedExtension { .. }
            | Self::PrivateTypeViolation { .. }
            | Self::InvalidVarianceOrInjectivity { .. }
            | Self::UnboxedAttributeInvalid { .. }
            | Self::CyclicTypeAbbreviation { .. }
            | Self::FormatStringInvalid { .. }
            | Self::Preprocess { .. }
            | Self::Lexical { .. }
            | Self::Syntax { .. }
            | Self::NameResolution { .. }
            | Self::TypeMismatch { .. }
            | Self::GadtScopeEscape { .. }
            | Self::ModuleSignatureMismatch { .. }
            | Self::Io { .. }
            | Self::Utf8 { .. }
            | Self::InvalidDomainValue { .. }
            | Self::IntegerOutOfRange { .. }
            | Self::ProcessSpawn { .. }
            | Self::ProcessTimeout { .. }
            | Self::ProcessNonZeroExit { .. }
            | Self::MlirParse { .. }
            | Self::MlirIrdlRegistration { .. }
            | Self::MlirVerification { .. }
            | Self::DirectiveSyntax { .. }
            | Self::DirectiveMismatch { .. }
            | Self::SymbolDumpMismatch { .. }
            | Self::CmiRoundtripMismatch { .. }
            | Self::OracleCalibrationFailure { .. }
            | Self::OracleComparisonMismatch { .. }
            | Self::ProvenanceViolation { .. }
            | Self::CorpusChecksumMismatch { .. }
            | Self::CorpusDisallowedLicense { .. }
            | Self::ManifestParse { .. }
            | Self::JsonParse { .. }
            | Self::DocCoverageViolation { .. }
            | Self::TestCoverageViolation { .. }
            | Self::CodeHygieneViolation { .. }
            | Self::FuzzGeneration { .. }
            | Self::PhaseNotImplemented { .. }
            | Self::CliUsage { .. }
            | Self::CmiSerialization { .. }
            | Self::MlirPassFailure { .. }
            | Self::LlvmCodegen { .. }
            | Self::NativeLink { .. }
            | Self::RuntimeFault { .. }
            | Self::LlvmDialectBuild { .. }
            | Self::MsvcToolchainDiscovery { .. }
            | Self::PeImageParse { .. }
            | Self::PgoProfile { .. }
            | Self::WasmToolchainDiscovery { .. }
            | Self::WasmBinaryValidation { .. }
            | Self::WasmBindingsGeneration { .. }
            | Self::WasmOptimization { .. }
            | Self::InconsistentAssumptions { .. }
            | Self::ArchivePackaging { .. }
            | Self::BytecodeExecution { .. }
            | Self::ToolGeneration { .. }
            | Self::LspProtocol { .. }
            | Self::BinaryArtifactCodec { .. }
            | Self::DynlinkError { .. }
            | Self::PpxBridgeProtocol { .. }
            | Self::StackOverflowRecovered { .. }
            | Self::FatalAlert { .. }
            | Self::UnsupportedOcamlStandard { .. } => self.format_soundness_diagnostic(),
        }
    }

    /// Formats OCaml 5.5 extension, private-type, and variance/injectivity diagnostics.
    ///
    /// # Returns
    /// `Some(formatted_line)` for soundness/format variants, or `None` otherwise.
    #[must_use]
    fn format_soundness_diagnostic(&self) -> Option<String> {
        match self {
            Self::UninterpretedExtension {
                file,
                line,
                column,
                ext_name,
            } => Some(fmt_loc_err(
                file,
                *line,
                *column,
                format!("uninterpreted extension '{ext_name}'"),
            )),
            Self::PrivateTypeViolation {
                file,
                line,
                column,
                type_name,
                reason,
            } => Some(fmt_named_type_err(
                file,
                *line,
                *column,
                "private type",
                type_name,
                reason,
            )),
            Self::UnboxedAttributeInvalid { .. }
            | Self::InvalidVarianceOrInjectivity { .. }
            | Self::CyclicTypeAbbreviation { .. }
            | Self::FormatStringInvalid { .. }
            | Self::Preprocess { .. }
            | Self::Lexical { .. }
            | Self::Syntax { .. }
            | Self::NameResolution { .. }
            | Self::TypeMismatch { .. }
            | Self::GadtScopeEscape { .. }
            | Self::ModuleSignatureMismatch { .. }
            | Self::RecursiveModuleUnsafe { .. }
            | Self::PatternCheck { .. }
            | Self::AstLowering { .. }
            | Self::Io { .. }
            | Self::Utf8 { .. }
            | Self::InvalidDomainValue { .. }
            | Self::IntegerOutOfRange { .. }
            | Self::ProcessSpawn { .. }
            | Self::ProcessTimeout { .. }
            | Self::ProcessNonZeroExit { .. }
            | Self::MlirParse { .. }
            | Self::MlirIrdlRegistration { .. }
            | Self::MlirVerification { .. }
            | Self::DirectiveSyntax { .. }
            | Self::DirectiveMismatch { .. }
            | Self::SymbolDumpMismatch { .. }
            | Self::CmiRoundtripMismatch { .. }
            | Self::OracleCalibrationFailure { .. }
            | Self::OracleComparisonMismatch { .. }
            | Self::ProvenanceViolation { .. }
            | Self::CorpusChecksumMismatch { .. }
            | Self::CorpusDisallowedLicense { .. }
            | Self::ManifestParse { .. }
            | Self::JsonParse { .. }
            | Self::DocCoverageViolation { .. }
            | Self::TestCoverageViolation { .. }
            | Self::CodeHygieneViolation { .. }
            | Self::FuzzGeneration { .. }
            | Self::PhaseNotImplemented { .. }
            | Self::CliUsage { .. }
            | Self::CmiSerialization { .. }
            | Self::MlirPassFailure { .. }
            | Self::LlvmCodegen { .. }
            | Self::NativeLink { .. }
            | Self::RuntimeFault { .. }
            | Self::LlvmDialectBuild { .. }
            | Self::MsvcToolchainDiscovery { .. }
            | Self::PeImageParse { .. }
            | Self::PgoProfile { .. }
            | Self::WasmToolchainDiscovery { .. }
            | Self::WasmBinaryValidation { .. }
            | Self::WasmBindingsGeneration { .. }
            | Self::WasmOptimization { .. }
            | Self::InconsistentAssumptions { .. }
            | Self::ArchivePackaging { .. }
            | Self::BytecodeExecution { .. }
            | Self::ToolGeneration { .. }
            | Self::LspProtocol { .. }
            | Self::BinaryArtifactCodec { .. }
            | Self::DynlinkError { .. }
            | Self::PpxBridgeProtocol { .. }
            | Self::StackOverflowRecovered { .. }
            | Self::FatalAlert { .. }
            | Self::UnsupportedOcamlStandard { .. } => {
                self.format_variance_and_unboxed_diagnostic()
            }
        }
    }

    /// Formats variance/injectivity and unboxed-representation diagnostics.
    ///
    /// # Returns
    /// `Some(formatted_line)` for variance/representation/format variants, or `None` otherwise.
    #[must_use]
    fn format_variance_and_unboxed_diagnostic(&self) -> Option<String> {
        match self {
            Self::InvalidVarianceOrInjectivity {
                file,
                line,
                column,
                type_name,
                reason,
            } => Some(fmt_named_type_err(
                file, *line, *column, "type", type_name, reason,
            )),
            Self::UnboxedAttributeInvalid {
                file,
                line,
                column,
                type_name,
                reason,
            } => Some(fmt_named_type_err(
                file,
                *line,
                *column,
                "unboxed/immediate type",
                type_name,
                reason,
            )),
            Self::CyclicTypeAbbreviation { .. }
            | Self::FormatStringInvalid { .. }
            | Self::Preprocess { .. }
            | Self::Lexical { .. }
            | Self::Syntax { .. }
            | Self::NameResolution { .. }
            | Self::TypeMismatch { .. }
            | Self::GadtScopeEscape { .. }
            | Self::ModuleSignatureMismatch { .. }
            | Self::RecursiveModuleUnsafe { .. }
            | Self::PatternCheck { .. }
            | Self::AstLowering { .. }
            | Self::Io { .. }
            | Self::Utf8 { .. }
            | Self::InvalidDomainValue { .. }
            | Self::IntegerOutOfRange { .. }
            | Self::ProcessSpawn { .. }
            | Self::ProcessTimeout { .. }
            | Self::ProcessNonZeroExit { .. }
            | Self::MlirParse { .. }
            | Self::MlirIrdlRegistration { .. }
            | Self::MlirVerification { .. }
            | Self::DirectiveSyntax { .. }
            | Self::DirectiveMismatch { .. }
            | Self::SymbolDumpMismatch { .. }
            | Self::CmiRoundtripMismatch { .. }
            | Self::OracleCalibrationFailure { .. }
            | Self::OracleComparisonMismatch { .. }
            | Self::ProvenanceViolation { .. }
            | Self::CorpusChecksumMismatch { .. }
            | Self::CorpusDisallowedLicense { .. }
            | Self::ManifestParse { .. }
            | Self::JsonParse { .. }
            | Self::DocCoverageViolation { .. }
            | Self::TestCoverageViolation { .. }
            | Self::CodeHygieneViolation { .. }
            | Self::FuzzGeneration { .. }
            | Self::PhaseNotImplemented { .. }
            | Self::CliUsage { .. }
            | Self::CmiSerialization { .. }
            | Self::MlirPassFailure { .. }
            | Self::LlvmCodegen { .. }
            | Self::NativeLink { .. }
            | Self::RuntimeFault { .. }
            | Self::LlvmDialectBuild { .. }
            | Self::MsvcToolchainDiscovery { .. }
            | Self::PeImageParse { .. }
            | Self::PgoProfile { .. }
            | Self::WasmToolchainDiscovery { .. }
            | Self::WasmBinaryValidation { .. }
            | Self::WasmBindingsGeneration { .. }
            | Self::WasmOptimization { .. }
            | Self::UninterpretedExtension { .. }
            | Self::PrivateTypeViolation { .. }
            | Self::InconsistentAssumptions { .. }
            | Self::ArchivePackaging { .. }
            | Self::BytecodeExecution { .. }
            | Self::ToolGeneration { .. }
            | Self::LspProtocol { .. }
            | Self::BinaryArtifactCodec { .. }
            | Self::DynlinkError { .. }
            | Self::PpxBridgeProtocol { .. }
            | Self::StackOverflowRecovered { .. }
            | Self::FatalAlert { .. }
            | Self::UnsupportedOcamlStandard { .. } => self
                .format_repr_diagnostic()
                .or_else(|| self.format_alert_or_standard_diagnostic()),
        }
    }

    /// Formats cyclic-abbreviation and format6 diagnostics.
    ///
    /// # Returns
    /// `Some(formatted_line)` for cyclic/format variants, or `None` otherwise.
    #[must_use]
    fn format_repr_diagnostic(&self) -> Option<String> {
        match self {
            Self::CyclicTypeAbbreviation {
                file,
                line,
                column,
                cycle_path,
            } => Some(fmt_loc_err(
                file,
                *line,
                *column,
                format!("cyclic type abbreviation: {cycle_path}"),
            )),
            Self::FormatStringInvalid {
                file,
                line,
                column,
                reason,
            } => Some(fmt_loc_err(
                file,
                *line,
                *column,
                format!("invalid format string: {reason}"),
            )),
            Self::FatalAlert { .. }
            | Self::UnsupportedOcamlStandard { .. }
            | Self::InvalidVarianceOrInjectivity { .. }
            | Self::UnboxedAttributeInvalid { .. }
            | Self::Preprocess { .. }
            | Self::Lexical { .. }
            | Self::Syntax { .. }
            | Self::NameResolution { .. }
            | Self::TypeMismatch { .. }
            | Self::GadtScopeEscape { .. }
            | Self::ModuleSignatureMismatch { .. }
            | Self::RecursiveModuleUnsafe { .. }
            | Self::PatternCheck { .. }
            | Self::AstLowering { .. }
            | Self::Io { .. }
            | Self::Utf8 { .. }
            | Self::InvalidDomainValue { .. }
            | Self::IntegerOutOfRange { .. }
            | Self::ProcessSpawn { .. }
            | Self::ProcessTimeout { .. }
            | Self::ProcessNonZeroExit { .. }
            | Self::MlirParse { .. }
            | Self::MlirIrdlRegistration { .. }
            | Self::MlirVerification { .. }
            | Self::DirectiveSyntax { .. }
            | Self::DirectiveMismatch { .. }
            | Self::SymbolDumpMismatch { .. }
            | Self::CmiRoundtripMismatch { .. }
            | Self::OracleCalibrationFailure { .. }
            | Self::OracleComparisonMismatch { .. }
            | Self::ProvenanceViolation { .. }
            | Self::CorpusChecksumMismatch { .. }
            | Self::CorpusDisallowedLicense { .. }
            | Self::ManifestParse { .. }
            | Self::JsonParse { .. }
            | Self::DocCoverageViolation { .. }
            | Self::TestCoverageViolation { .. }
            | Self::CodeHygieneViolation { .. }
            | Self::FuzzGeneration { .. }
            | Self::PhaseNotImplemented { .. }
            | Self::CliUsage { .. }
            | Self::CmiSerialization { .. }
            | Self::MlirPassFailure { .. }
            | Self::LlvmCodegen { .. }
            | Self::NativeLink { .. }
            | Self::RuntimeFault { .. }
            | Self::LlvmDialectBuild { .. }
            | Self::MsvcToolchainDiscovery { .. }
            | Self::PeImageParse { .. }
            | Self::PgoProfile { .. }
            | Self::WasmToolchainDiscovery { .. }
            | Self::WasmBinaryValidation { .. }
            | Self::WasmBindingsGeneration { .. }
            | Self::WasmOptimization { .. }
            | Self::UninterpretedExtension { .. }
            | Self::PrivateTypeViolation { .. }
            | Self::InconsistentAssumptions { .. }
            | Self::ArchivePackaging { .. }
            | Self::BytecodeExecution { .. }
            | Self::ToolGeneration { .. }
            | Self::LspProtocol { .. }
            | Self::BinaryArtifactCodec { .. }
            | Self::DynlinkError { .. }
            | Self::PpxBridgeProtocol { .. }
            | Self::StackOverflowRecovered { .. } => None,
        }
    }

    /// Formats fatal alert and OCaml target-standard era gate diagnostics.
    ///
    /// # Returns
    /// `Some(formatted_line)` for alert/standard variants, or `None` otherwise.
    #[must_use]
    fn format_alert_or_standard_diagnostic(&self) -> Option<String> {
        match self {
            Self::FatalAlert {
                file,
                line,
                column,
                alert_name,
                message,
            } => Some(fmt_loc_err(
                file,
                *line,
                *column,
                format!("alert {alert_name}: {message}"),
            )),
            Self::UnsupportedOcamlStandard {
                file,
                line,
                column,
                feature,
                required_standard,
                active_standard,
            } => Some(fmt_loc_err(
                file,
                *line,
                *column,
                format!(
                    "{feature} requires {required_standard} (active target standard: {active_standard})"
                ),
            )),
            Self::CyclicTypeAbbreviation { .. }
            | Self::FormatStringInvalid { .. }
            | Self::InvalidVarianceOrInjectivity { .. }
            | Self::UnboxedAttributeInvalid { .. }
            | Self::Preprocess { .. }
            | Self::Lexical { .. }
            | Self::Syntax { .. }
            | Self::NameResolution { .. }
            | Self::TypeMismatch { .. }
            | Self::GadtScopeEscape { .. }
            | Self::ModuleSignatureMismatch { .. }
            | Self::RecursiveModuleUnsafe { .. }
            | Self::PatternCheck { .. }
            | Self::AstLowering { .. }
            | Self::Io { .. }
            | Self::Utf8 { .. }
            | Self::InvalidDomainValue { .. }
            | Self::IntegerOutOfRange { .. }
            | Self::ProcessSpawn { .. }
            | Self::ProcessTimeout { .. }
            | Self::ProcessNonZeroExit { .. }
            | Self::MlirParse { .. }
            | Self::MlirIrdlRegistration { .. }
            | Self::MlirVerification { .. }
            | Self::DirectiveSyntax { .. }
            | Self::DirectiveMismatch { .. }
            | Self::SymbolDumpMismatch { .. }
            | Self::CmiRoundtripMismatch { .. }
            | Self::OracleCalibrationFailure { .. }
            | Self::OracleComparisonMismatch { .. }
            | Self::ProvenanceViolation { .. }
            | Self::CorpusChecksumMismatch { .. }
            | Self::CorpusDisallowedLicense { .. }
            | Self::ManifestParse { .. }
            | Self::JsonParse { .. }
            | Self::DocCoverageViolation { .. }
            | Self::TestCoverageViolation { .. }
            | Self::CodeHygieneViolation { .. }
            | Self::FuzzGeneration { .. }
            | Self::PhaseNotImplemented { .. }
            | Self::CliUsage { .. }
            | Self::CmiSerialization { .. }
            | Self::MlirPassFailure { .. }
            | Self::LlvmCodegen { .. }
            | Self::NativeLink { .. }
            | Self::RuntimeFault { .. }
            | Self::LlvmDialectBuild { .. }
            | Self::MsvcToolchainDiscovery { .. }
            | Self::PeImageParse { .. }
            | Self::PgoProfile { .. }
            | Self::WasmToolchainDiscovery { .. }
            | Self::WasmBinaryValidation { .. }
            | Self::WasmBindingsGeneration { .. }
            | Self::WasmOptimization { .. }
            | Self::UninterpretedExtension { .. }
            | Self::PrivateTypeViolation { .. }
            | Self::InconsistentAssumptions { .. }
            | Self::ArchivePackaging { .. }
            | Self::BytecodeExecution { .. }
            | Self::ToolGeneration { .. }
            | Self::LspProtocol { .. }
            | Self::BinaryArtifactCodec { .. }
            | Self::DynlinkError { .. }
            | Self::PpxBridgeProtocol { .. }
            | Self::StackOverflowRecovered { .. } => None,
        }
    }
}

/// Formats a named-type semantic diagnostic line (`<kind> '<type_name>': <reason>`).
///
/// # Arguments
/// * `file` - Source [`Path`].
/// * `line` - 1-based line number.
/// * `col` - 1-based column number.
/// * `kind` - Type category prefix (`"type"`, `"private type"`, etc.).
/// * `type_name` - Offending type constructor name.
/// * `reason` - Rejection explanation.
///
/// # Returns
/// Formatted diagnostic string.
fn fmt_named_type_err(
    file: &Path,
    line: usize,
    col: usize,
    kind: &str,
    type_name: &str,
    reason: &str,
) -> String {
    fmt_loc_err(file, line, col, format!("{kind} '{type_name}': {reason}"))
}

/// Formats a type-mismatch compiler diagnostic line.
///
/// # Arguments
/// * `file` - Source [`Path`].
/// * `line` - 1-based line number.
/// * `col` - 1-based column number.
/// * `expected_ty` - Expected type expression.
/// * `actual_ty` - Actual inferred type expression.
/// * `detail` - Unification failure detail.
///
/// # Returns
/// Formatted diagnostic string.
fn fmt_type_mismatch(
    file: &Path,
    line: usize,
    col: usize,
    expected_ty: &str,
    actual_ty: &str,
    detail: &str,
) -> String {
    fmt_loc_err(
        file,
        line,
        col,
        format!(
            "expression of type {actual_ty} is not compatible with type {expected_ty} ({detail})"
        ),
    )
}

/// Formats `<file>:<line>:<col>: error: <msg>`.
///
/// # Arguments
/// * `file` - Source [`Path`].
/// * `line` - 1-based line number.
/// * `col` - 1-based column number.
/// * `msg` - Diagnostic message body.
///
/// # Returns
/// Formatted diagnostic string.
fn fmt_loc_err(file: &Path, line: usize, col: usize, msg: impl std::fmt::Display) -> String {
    format!("{}:{line}:{col}: error: {msg}", file.display())
}

impl From<Utf8SourceError> for OlangError {
    /// Converts an uncontextualized [`Utf8SourceError`] into [`OlangError::Utf8`].
    ///
    /// # Arguments
    /// * `source` - Underlying [`Utf8SourceError`] value.
    ///
    /// # Returns
    /// An [`OlangError::Utf8`] with default `"<utf8>"` context.
    fn from(source: Utf8SourceError) -> Self {
        Self::Utf8 {
            context: String::from("<utf8>"),
            source,
        }
    }
}
