// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Unified [`OlangError`] enum definition (`derive_more`) and ergonomic constructors.

use std::path::PathBuf;

use derive_more::{Display, Error, From};

use crate::dynlink_kind::DynlinkErrorKind;
use crate::styles::Utf8SourceError;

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

    /// Tracked source file (`*.rs`, `*.py`, `*.sh`) exceeded the maximum allowed line count.
    #[display(
        "file line limit exceeded in '{}': {line_count} lines (maximum allowed: {max_lines})",
        file.display()
    )]
    #[from(ignore)]
    FileLineLimitExceeded {
        /// Source file that exceeded the configured line limit.
        file: PathBuf,
        /// Observed line count in the file.
        line_count: usize,
        /// Maximum allowed line count (`2000`).
        max_lines: usize,
    },

    /// Python (`*.py`) file violated strong-typing, unified-error, or coverage-pragma hygiene rules.
    #[display("Python hygiene violation in '{}' at line {line}: {construct}", file.display())]
    #[from(ignore)]
    PythonHygieneViolation {
        /// Python file containing the forbidden or untyped construct.
        file: PathBuf,
        /// 1-based line number of the violation.
        line: usize,
        /// Description of the missing type annotation or banned construct.
        construct: String,
    },

    /// Shell (`*.sh`) script violated strict POSIX hygiene, quoting, or unified-error dispatch rules.
    #[display("shell hygiene violation in '{}' at line {line}: {construct}", file.display())]
    #[from(ignore)]
    ShellHygieneViolation {
        /// Shell script containing the violation.
        file: PathBuf,
        /// 1-based line number of the violation.
        line: usize,
        /// Description of the forbidden shell construct or missing safety guard.
        construct: String,
    },

    /// Python (`*.py`) or Shell (`*.sh`) function, line, or branch test coverage fell below 100.00%.
    #[display(
        "{language} test coverage violation in '{}' for metric '{metric}': {percent_bps} bps ({uncovered_count} uncovered)",
        file.display()
    )]
    #[from(ignore)]
    ScriptCoverageViolation {
        /// Script language label (`"Python"` or `"Shell"`).
        language: &'static str,
        /// Audited script or coverage summary file path.
        file: PathBuf,
        /// Coverage metric (`"functions"`, `"lines"`, or `"branches"`).
        metric: &'static str,
        /// Measured coverage in integer basis points (`0..=10_000`).
        percent_bps: u32,
        /// Exact count of uncovered items.
        uncovered_count: u64,
    },

    /// Low-level OS dynamic-library (`dlopen`/`dlsym`/`dlclose` or `LoadLibraryW`) operation failure.
    #[display("dynamic library '{operation}' error at '{}': {reason}", path.display())]
    #[from(ignore)]
    DynamicLibraryOp {
        /// Library path or handle label associated with the dynamic-loader call.
        path: PathBuf,
        /// Loader operation name (`"open"`, `"symbol"`, `"sections"`, `"close"`).
        operation: &'static str,
        /// Diagnostic message returned by the OS loader or validator.
        reason: String,
    },

    /// Bytecode VM virtualized filesystem operation failure.
    #[display("VM filesystem '{operation}' error at '{}': {reason}", path.display())]
    #[from(ignore)]
    VmFilesystemOp {
        /// Virtual or host file path targeted by the VM operation.
        path: PathBuf,
        /// Filesystem operation stage (`"read"`, `"write"`, `"remove"`).
        operation: &'static str,
        /// Diagnostic message returned by the active `FsPort`.
        reason: String,
    },

    /// Bytecode VM structural comparison or marshaling encountered a functional or continuation value.
    #[display("functional comparison error: {detail}")]
    #[from(ignore)]
    VmFunctionalCompare {
        /// Static description of the rejected functional or unforced lazy value.
        detail: &'static str,
    },

    /// Attempted to resume or discontinue an OCaml 5 one-shot continuation more than once.
    #[display("Effect.Continuation_already_resumed")]
    #[from(ignore)]
    FiberContinuationAlreadyResumed,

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

    /// Constructs a contextualized [`OlangError::DynamicLibraryOp`] failure.
    ///
    /// # Arguments
    /// * `path` - Library path or handle label associated with the operation.
    /// * `operation` - Operation stage (`"open"`, `"symbol"`, `"sections"`, `"close"`).
    /// * `reason` - Diagnostic failure message.
    ///
    /// # Returns
    /// Populated [`OlangError::DynamicLibraryOp`] variant.
    #[must_use]
    pub fn dynamic_library_op(
        path: impl Into<PathBuf>,
        operation: &'static str,
        reason: impl Into<String>,
    ) -> Self {
        Self::DynamicLibraryOp {
            path: path.into(),
            operation,
            reason: reason.into(),
        }
    }

    /// Constructs a contextualized [`OlangError::VmFilesystemOp`] failure.
    ///
    /// # Arguments
    /// * `path` - Virtual or host file path associated with the operation.
    /// * `operation` - Operation stage (`"read"`, `"write"`, `"remove"`).
    /// * `reason` - Diagnostic failure message.
    ///
    /// # Returns
    /// Populated [`OlangError::VmFilesystemOp`] variant.
    #[must_use]
    pub fn vm_filesystem_op(
        path: impl Into<PathBuf>,
        operation: &'static str,
        reason: impl Into<String>,
    ) -> Self {
        Self::VmFilesystemOp {
            path: path.into(),
            operation,
            reason: reason.into(),
        }
    }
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
