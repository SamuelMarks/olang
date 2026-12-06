// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Library core for `olang-opt` (cf. LLVM Flang's `fir-opt`).
//!
//! Provides strongly typed CLI parsing, [`OptPassPipeline`] execution (`--hloml-canonicalize`,
//! `--hloml-opt`, `--convert-hloml-to-oml`, `--oml-opt`, `--convert-oml-to-llvm`, `--O2`),
//! `hloml`/`oml` roundtrip verification, and `// -----` split-file diagnostic verification.

use std::fmt::Write as _;

use olang_error::{OlangError, OlangResult};
use olang_lower_oml::{run_hloml_stack_alloc, run_opt_pipeline};
use olang_mlir::{MlirBackendPort, MlirEngine, Unregistered};
use olang_ports::fs::FsPort;
use olang_types::{compiler::OptPassPipeline, paths::MlirSourcePath};

/// Input source location for `olang-opt`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OptInputSource {
    /// Read textual MLIR from standard input (`-` or omitted path).
    Stdin,
    /// Read textual MLIR from a validated `.mlir` file path.
    File(MlirSourcePath),
}

/// Operation mode selected on the `olang-opt` command line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptAction {
    /// Parse, verify, and canonically print the MLIR module (`--roundtrip` or default).
    RoundtripPrint,
    /// Execute a mid-end optimization or dialect conversion [`OptPassPipeline`].
    RunPipeline(OptPassPipeline),
    /// Execute aggregate forwarding and non-escaping stack promotion (`--hloml-stack-alloc`).
    RunHlomlStackAlloc,
    /// Split input on `// -----` and verify `// expected-error` expectations (`--verify-diagnostics`).
    VerifyDiagnostics,
    /// Print dynamically registered `olang` IRDL dialect names (`--dump-dialects`).
    DumpRegisteredDialects,
}

/// Validated command-line configuration for `olang-opt`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OlangOptArgs {
    /// Selected verification, pass pipeline, or printing action.
    pub action: OptAction,
    /// Source of the MLIR text.
    pub input: OptInputSource,
}

impl OlangOptArgs {
    /// Parses command-line arguments (excluding `argv[0]`) into [`OlangOptArgs`].
    ///
    /// # Arguments
    /// * `raw_args` - Slice of CLI argument strings following the binary name.
    ///
    /// # Returns
    /// Validated [`OlangOptArgs`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] or [`OlangError::InvalidDomainValue`] on invalid flags or paths.
    pub fn parse(raw_args: &[String]) -> OlangResult<Self> {
        let mut action = OptAction::RoundtripPrint;
        let mut input = OptInputSource::Stdin;
        let mut saw_positional = false;

        for arg in raw_args {
            match arg.as_str() {
                "--roundtrip" => action = OptAction::RoundtripPrint,
                "--hloml-stack-alloc" => action = OptAction::RunHlomlStackAlloc,
                "--verify-diagnostics" => action = OptAction::VerifyDiagnostics,
                "--dump-dialects" => action = OptAction::DumpRegisteredDialects,
                "-" if !saw_positional => {
                    input = OptInputSource::Stdin;
                    saw_positional = true;
                }
                flag if flag.starts_with('-') => {
                    let pipeline = OptPassPipeline::from_cli_flag(flag)?;
                    action = OptAction::RunPipeline(pipeline);
                }
                path_str if !saw_positional => {
                    input = OptInputSource::File(MlirSourcePath::new(path_str)?);
                    saw_positional = true;
                }
                extra => {
                    return Err(OlangError::CliUsage {
                        tool: "olang-opt",
                        message: format!("unexpected extra positional argument '{extra}'"),
                    });
                }
            }
        }
        Ok(Self { action, input })
    }
}

/// Verifies `// -----`-delimited MLIR chunks against inline `// expected-error` annotations.
///
/// # Arguments
/// * `engine` - Dialect-registered [`MlirEngine`].
/// * `source_label` - Filename or `<stdin>` for error messages.
/// * `full_source` - Full MLIR source text potentially split by `// -----`.
///
/// # Returns
/// Summary message confirming verified chunk count.
///
/// # Errors
/// Returns [`OlangError::MlirVerification`] if an `expected-error` chunk parses cleanly or a clean chunk fails.
fn run_verify_diagnostics(
    engine: &MlirEngine<'_, olang_mlir::DialectsRegistered>,
    source_label: &str,
    full_source: &str,
) -> OlangResult<String> {
    let mut verified_chunks: usize = 0;
    for chunk in full_source.split("// -----") {
        if chunk.trim().is_empty() {
            continue;
        }
        let expects_error = chunk.contains("// expected-error");
        let parse_res = engine.parse_and_verify_stdin(chunk);
        match (expects_error, parse_res) {
            (true, Err(_)) | (false, Ok(_)) => {
                verified_chunks = verified_chunks.saturating_add(1);
            }
            (true, Ok(_)) => {
                return Err(OlangError::MlirVerification {
                    artifact: source_label.to_owned(),
                    diagnostic: String::from(
                        "chunk marked '// expected-error' unexpectedly succeeded verification",
                    ),
                });
            }
            (false, Err(err)) => {
                return Err(OlangError::MlirVerification {
                    artifact: source_label.to_owned(),
                    diagnostic: format!("unexpected verification error: {err}"),
                });
            }
        }
    }
    let mut msg = String::new();
    let _ = writeln!(msg, "verified {verified_chunks} diagnostic chunk(s)");
    Ok(msg)
}

/// Executes `olang-opt` over injectable filesystem, stdin text, and MLIR backend ports.
///
/// # Arguments
/// * `args` - Validated [`OlangOptArgs`].
/// * `fs` - [`FsPort`] used to read `.mlir` files.
/// * `stdin_text` - Captured standard input text when `args.input == OptInputSource::Stdin`.
/// * `backend` - Mutable [`MlirBackendPort`] instance to register dialects into.
///
/// # Returns
/// Formatted stdout text to emit.
///
/// # Errors
/// Returns an [`OlangError`] on I/O, dialect registration, parse, pass conversion, or verification failure.
pub fn execute_olang_opt(
    args: &OlangOptArgs,
    fs: &dyn FsPort,
    stdin_text: &str,
    backend: &mut dyn MlirBackendPort,
) -> OlangResult<String> {
    let engine = MlirEngine::<Unregistered>::new(backend).register_olang_dialects()?;
    match args.action {
        OptAction::DumpRegisteredDialects => {
            let mut out = String::new();
            for dialect in engine.registered_dialects() {
                let _ = writeln!(out, "{dialect}");
            }
            Ok(out)
        }
        OptAction::RoundtripPrint => match &args.input {
            OptInputSource::Stdin => Ok(engine
                .parse_and_verify_stdin(stdin_text)?
                .as_str()
                .to_owned()),
            OptInputSource::File(path) => {
                let content = fs.read_to_string(path.as_path())?;
                Ok(engine
                    .parse_and_verify_module(path, &content)?
                    .as_str()
                    .to_owned())
            }
        },
        OptAction::RunPipeline(pipeline) => {
            let (label, content) = match &args.input {
                OptInputSource::Stdin => (String::from("<stdin>"), stdin_text.to_owned()),
                OptInputSource::File(path) => (
                    path.as_path().display().to_string(),
                    fs.read_to_string(path.as_path())?,
                ),
            };
            Ok(run_opt_pipeline(pipeline, &label, &content, &engine)?
                .as_str()
                .to_owned())
        }
        OptAction::RunHlomlStackAlloc => {
            let (label, content) = match &args.input {
                OptInputSource::Stdin => (String::from("<stdin>"), stdin_text.to_owned()),
                OptInputSource::File(path) => (
                    path.as_path().display().to_string(),
                    fs.read_to_string(path.as_path())?,
                ),
            };
            Ok(run_hloml_stack_alloc(&label, &content, &engine)?
                .as_str()
                .to_owned())
        }
        OptAction::VerifyDiagnostics => {
            let (label, content) = match &args.input {
                OptInputSource::Stdin => (String::from("<stdin>"), stdin_text.to_owned()),
                OptInputSource::File(path) => (
                    path.as_path().display().to_string(),
                    fs.read_to_string(path.as_path())?,
                ),
            };
            run_verify_diagnostics(&engine, &label, &content)
        }
    }
}
