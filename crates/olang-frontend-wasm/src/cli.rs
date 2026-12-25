// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Standalone WASI Preview 1 and host CLI driver (`olang-check` / `olang-check.wasm`).
//!
//! Supports `--version`, `-E`, `-dump-tokens`, `-fdebug-unparse`, `-format`, `-fsyntax-only`,
//! `-fdebug-dump-symbols`, `-emit-cmi`, `-complete-at`, `-hover-at`, `-I <dir>`, `-o <path>`,
//! `--no-stdlib`, and `--json-diagnostics` over any [`olang_ports::fs::FsPort`].

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, StdFs};

use crate::{
    engine::{FrontendSourceKind, classify_virtual_source_path, execute_frontend_request},
    protocol::{
        FrontendWasmRequest, StdlibMode, WasmDiagnostic, WasmFrontendPhase, WasmResponseStatus,
    },
};

/// Selects human-readable `<file>:<line>:<col>` text vs JSON diagnostic array output on `stderr`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CliDiagnosticFormat {
    /// Classic `<file>:<line>:<col>: warning|error: <message>` lines.
    #[default]
    HumanText,
    /// Single-line JSON array of [`WasmDiagnostic`] objects (`--json-diagnostics`).
    JsonArray,
}

/// Validated command parsed from `olang-check` CLI arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OlangCheckCommand {
    /// Print version banner (`--version`).
    ShowVersion,
    /// Execute one of the 9 pure-frontend compiler phases on a `.ml` or `.mli` file.
    RunPhase {
        /// Selected [`WasmFrontendPhase`].
        phase: WasmFrontendPhase,
        /// Input `.ml` or `.mli` file path.
        input_path: PathBuf,
        /// Ordered `-I <dir>` `.ocmi` search directories.
        include_dirs: Vec<PathBuf>,
        /// Optional `-o <path>` `.ocmi` binary destination for `-emit-cmi`.
        output_path: Option<PathBuf>,
        /// Embedded 80-unit virtual stdlib resolution mode.
        stdlib_mode: StdlibMode,
        /// Diagnostic rendering format for `stderr`.
        diag_format: CliDiagnosticFormat,
    },
}

/// Outcome of [`OlangCheckCommand::parse_with_format`] preserving [`CliDiagnosticFormat`] on CLI errors.
pub enum CliParseOutcome {
    /// Validated [`OlangCheckCommand`] ready for execution.
    Command(OlangCheckCommand),
    /// CLI flag or input error paired with the active [`CliDiagnosticFormat`].
    ParseFailure {
        /// Active diagnostic rendering format (`--json-diagnostics` vs human text).
        diag_format: CliDiagnosticFormat,
        /// Boxed [`OlangError`] describing the CLI parse failure.
        error: Box<OlangError>,
    },
}

/// Deterministic exit status of `olang-check` convertible to [`ExitCode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CliExitStatus {
    /// Clean completion (`0`).
    Success,
    /// Compiler diagnostic, I/O, or CLI usage error (`1`).
    Failure,
}

impl CliExitStatus {
    /// Converts this [`CliExitStatus`] into a standard [`ExitCode`].
    ///
    /// # Returns
    /// [`ExitCode::SUCCESS`] or [`ExitCode::FAILURE`].
    pub const fn to_exit_code(self) -> ExitCode {
        match self {
            Self::Success => ExitCode::SUCCESS,
            Self::Failure => ExitCode::FAILURE,
        }
    }
}

/// Captured `stdout`, `stderr`, and [`CliExitStatus`] produced by [`execute_olang_check_cli`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CliExecutionOutcome {
    /// Text written to standard output.
    pub stdout: String,
    /// Diagnostics written to standard error.
    pub stderr: String,
    /// Process exit status (`Success` or `Failure`).
    pub status: CliExitStatus,
}

/// Consumes the path argument immediately following `flag` (`"-I"` or `"-o"`).
///
/// # Arguments
/// * `flag` - Flag name string.
/// * `iter` - Remaining CLI argument iterator.
///
/// # Returns
/// Parsed [`PathBuf`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `iter` has no remaining argument.
fn take_path_arg<'a>(
    flag: &str,
    iter: &mut impl Iterator<Item = &'a String>,
) -> OlangResult<PathBuf> {
    iter.next()
        .map(PathBuf::from)
        .ok_or_else(|| OlangError::CliUsage {
            tool: "olang-check",
            message: format!("missing path value after '{flag}'"),
        })
}

/// Detects the active [`CliDiagnosticFormat`] by scanning raw CLI arguments for `--json-diagnostics`.
///
/// # Arguments
/// * `raw_args` - CLI arguments following the binary name.
///
/// # Returns
/// [`CliDiagnosticFormat::JsonArray`] if `--json-diagnostics` is present, otherwise [`CliDiagnosticFormat::HumanText`].
fn detect_cli_diagnostic_format(raw_args: &[String]) -> CliDiagnosticFormat {
    if raw_args.iter().any(|a| a == "--json-diagnostics") {
        CliDiagnosticFormat::JsonArray
    } else {
        CliDiagnosticFormat::HumanText
    }
}

impl OlangCheckCommand {
    /// Parses `olang-check` CLI arguments (excluding `argv[0]`).
    ///
    /// # Arguments
    /// * `raw_args` - CLI arguments following the binary name.
    ///
    /// # Returns
    /// Validated [`OlangCheckCommand`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid flags, non-OCaml extensions, or missing source path.
    pub fn parse(raw_args: &[String]) -> OlangResult<Self> {
        if raw_args.len() == 1 && raw_args.first().map(String::as_str) == Some("--version") {
            return Ok(Self::ShowVersion);
        }

        let diag_format = detect_cli_diagnostic_format(raw_args);
        let mut phase = WasmFrontendPhase::TypeAndEffectCheck;
        let mut input_path: Option<PathBuf> = None;
        let mut include_dirs = Vec::new();
        let mut output_path = None;
        let mut stdlib_mode = StdlibMode::EmbeddedStdlib;
        let mut iter = raw_args.iter();

        while let Some(arg) = iter.next() {
            if arg == "-I" {
                let dir = take_path_arg("-I", &mut iter)?;
                include_dirs.push(dir);
            } else if arg == "-o" {
                let out = take_path_arg("-o", &mut iter)?;
                output_path = Some(out);
            } else if arg == "--no-stdlib" {
                stdlib_mode = StdlibMode::CorePreludeOnly;
            } else if arg == "--json-diagnostics" {
                // Already recorded in `diag_format` pre-scan above.
            } else if arg.starts_with('-') {
                phase = WasmFrontendPhase::from_cli_flag(arg)?;
            } else if input_path.is_none() {
                let _ = classify_virtual_source_path(arg)?;
                input_path = Some(PathBuf::from(arg));
            } else {
                return Err(OlangError::CliUsage {
                    tool: "olang-check",
                    message: format!("unexpected extra input argument '{arg}'"),
                });
            }
        }

        let Some(validated_input) = input_path else {
            return Err(OlangError::CliUsage {
                tool: "olang-check",
                message: String::from("missing required .ml or .mli source file path"),
            });
        };

        Ok(Self::RunPhase {
            phase,
            input_path: validated_input,
            include_dirs,
            output_path,
            stdlib_mode,
            diag_format,
        })
    }

    /// Parses `olang-check` CLI arguments (excluding `argv[0]`), preserving [`CliDiagnosticFormat`] on failure.
    ///
    /// # Arguments
    /// * `raw_args` - CLI arguments following the binary name.
    ///
    /// # Returns
    /// [`CliParseOutcome::Command`] on valid arguments or [`CliParseOutcome::ParseFailure`] on CLI errors.
    #[must_use]
    pub fn parse_with_format(raw_args: &[String]) -> CliParseOutcome {
        match Self::parse(raw_args) {
            Ok(cmd) => CliParseOutcome::Command(cmd),
            Err(err) => CliParseOutcome::ParseFailure {
                diag_format: detect_cli_diagnostic_format(raw_args),
                error: Box::new(err),
            },
        }
    }
}

/// Renders a slice of [`WasmDiagnostic`] items according to `diag_format`.
///
/// # Arguments
/// * `diagnostics` - Warning and error diagnostics to format.
/// * `diag_format` - [`CliDiagnosticFormat`] selection.
///
/// # Returns
/// Formatted `stderr` text (empty string when `HumanText` has 0 diagnostics; `"[]\n"` when `JsonArray` has 0).
#[must_use]
pub fn format_cli_diagnostics(
    diagnostics: &[WasmDiagnostic],
    diag_format: CliDiagnosticFormat,
) -> String {
    match diag_format {
        CliDiagnosticFormat::HumanText => {
            let mut out = String::new();
            for diag in diagnostics {
                out.push_str(&diag.format_line());
                out.push('\n');
            }
            out
        }
        CliDiagnosticFormat::JsonArray => {
            let json = serde_json::to_string(diagnostics).unwrap_or_default();
            format!("{json}\n")
        }
    }
}

/// Loads primary source, optional sibling `.mli`, and `-I <dir>` `.ocmi` files from `host_fs`.
///
/// # Arguments
/// * `phase` - Selected [`WasmFrontendPhase`].
/// * `input_path` - Primary `.ml` or `.mli` path on `host_fs`.
/// * `include_dirs` - Ordered `-I <dir>` paths on `host_fs`.
/// * `stdlib_mode` - [`StdlibMode`] selection.
/// * `host_fs` - Host or WASI [`FsPort`].
///
/// # Returns
/// Assembled [`FrontendWasmRequest`].
///
/// # Errors
/// Returns [`OlangError`] on [`FsPort`] read or directory listing failure.
fn load_request_from_host_fs(
    phase: WasmFrontendPhase,
    input_path: &Path,
    include_dirs: &[PathBuf],
    stdlib_mode: StdlibMode,
    host_fs: &dyn FsPort,
) -> OlangResult<FrontendWasmRequest> {
    let filename = input_path.to_string_lossy().into_owned();
    let source = host_fs.read_to_string(input_path)?;
    let (kind, _, _) = classify_virtual_source_path(&filename)?;

    let mut virtual_files = BTreeMap::new();
    if kind == FrontendSourceKind::Implementation && !include_dirs.is_empty() {
        let sibling_mli = input_path.with_extension("mli");
        if host_fs.exists(&sibling_mli) {
            let mli_src = host_fs.read_to_string(&sibling_mli)?;
            virtual_files.insert(sibling_mli.to_string_lossy().into_owned(), mli_src);
        }
    }

    let mut precompiled_cmis = BTreeMap::new();
    for dir in include_dirs {
        if !host_fs.exists(dir) {
            continue;
        }
        for fpath in host_fs.list_files_recursive(dir)? {
            if fpath.extension().and_then(|e| e.to_str()) == Some("ocmi") {
                let fname = fpath
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("unit.ocmi")
                    .to_owned();
                let bytes = host_fs.read_bytes(&fpath)?;
                precompiled_cmis.insert(fname, bytes);
            }
        }
    }

    Ok(FrontendWasmRequest {
        phase,
        filename,
        source,
        virtual_files,
        precompiled_cmis,
        stdlib_mode,
        cursor_line: None,
        cursor_character: None,
    })
}

/// Executes a parsed [`OlangCheckCommand`] against `host_fs`.
///
/// # Arguments
/// * `cmd` - Validated [`OlangCheckCommand`].
/// * `host_fs` - [`FsPort`] used for reading sources/`.ocmi`s and writing `-o` outputs.
///
/// # Returns
/// [`CliExecutionOutcome`] containing `stdout`, `stderr`, and [`CliExitStatus`].
#[must_use]
pub fn execute_olang_check_command(
    cmd: &OlangCheckCommand,
    host_fs: &dyn FsPort,
) -> CliExecutionOutcome {
    match cmd {
        OlangCheckCommand::ShowVersion => CliExecutionOutcome {
            stdout: format!(
                "olang-check {} (clean-room OCaml 5.5.2 WebAssembly frontend)\n",
                env!("CARGO_PKG_VERSION")
            ),
            stderr: String::new(),
            status: CliExitStatus::Success,
        },
        OlangCheckCommand::RunPhase {
            phase,
            input_path,
            include_dirs,
            output_path,
            stdlib_mode,
            diag_format,
        } => {
            let fallback_name = input_path.to_string_lossy().into_owned();
            let req = match load_request_from_host_fs(
                *phase,
                input_path,
                include_dirs,
                *stdlib_mode,
                host_fs,
            ) {
                Ok(r) => r,
                Err(io_err) => {
                    let diag = WasmDiagnostic::from_olang_error(&io_err, &fallback_name);
                    return CliExecutionOutcome {
                        stdout: String::new(),
                        stderr: format_cli_diagnostics(&[diag], *diag_format),
                        status: CliExitStatus::Failure,
                    };
                }
            };

            let resp = execute_frontend_request(&req);
            if resp.status == WasmResponseStatus::Error {
                return CliExecutionOutcome {
                    stdout: String::new(),
                    stderr: format_cli_diagnostics(&resp.diagnostics, *diag_format),
                    status: CliExitStatus::Failure,
                };
            }

            if let (Some(out_path), Some(art)) =
                (output_path.as_deref(), resp.cmi_artifact.as_ref())
                && let Err(write_err) = host_fs.write_bytes(out_path, &art.ocmi_bytes)
            {
                let mut diags = resp.diagnostics;
                diags.push(WasmDiagnostic::from_olang_error(
                    &write_err,
                    &out_path.to_string_lossy(),
                ));
                return CliExecutionOutcome {
                    stdout: String::new(),
                    stderr: format_cli_diagnostics(&diags, *diag_format),
                    status: CliExitStatus::Failure,
                };
            }

            let stdout = match phase {
                WasmFrontendPhase::TypeAndEffectCheck => String::new(),
                WasmFrontendPhase::Preprocess
                | WasmFrontendPhase::DumpTokens
                | WasmFrontendPhase::FormatUnparse
                | WasmFrontendPhase::FormatSource
                | WasmFrontendPhase::DumpSymbols
                | WasmFrontendPhase::EmitCmi
                | WasmFrontendPhase::CompleteAt
                | WasmFrontendPhase::HoverAt => resp.output,
            };
            CliExecutionOutcome {
                stdout,
                stderr: format_cli_diagnostics(&resp.diagnostics, *diag_format),
                status: CliExitStatus::Success,
            }
        }
    }
}

/// Parses `raw_args` and runs `olang-check` against `host_fs`, returning captured streams and exit status.
///
/// # Arguments
/// * `raw_args` - CLI arguments excluding `argv[0]`.
/// * `host_fs` - [`FsPort`] implementation.
///
/// # Returns
/// [`CliExecutionOutcome`] ready to flush to standard streams.
#[must_use]
pub fn execute_olang_check_cli(raw_args: &[String], host_fs: &dyn FsPort) -> CliExecutionOutcome {
    match OlangCheckCommand::parse_with_format(raw_args) {
        CliParseOutcome::Command(cmd) => execute_olang_check_command(&cmd, host_fs),
        CliParseOutcome::ParseFailure { diag_format, error } => {
            let diag = WasmDiagnostic::from_olang_error(&error, "<cli>");
            CliExecutionOutcome {
                stdout: String::new(),
                stderr: format_cli_diagnostics(&[diag], diag_format),
                status: CliExitStatus::Failure,
            }
        }
    }
}

/// Runs `olang-check` with injectable arguments, [`FsPort`], and `stdout`/`stderr` writers.
///
/// # Arguments
/// * `raw_args` - CLI arguments excluding `argv[0]`.
/// * `host_fs` - [`FsPort`] implementation.
/// * `stdout` - Standard output stream writer.
/// * `stderr` - Standard error stream writer.
///
/// # Returns
/// [`ExitCode::SUCCESS`] on clean execution, [`ExitCode::FAILURE`] on errors.
pub fn run_olang_check_main_with_io(
    raw_args: &[String],
    host_fs: &dyn FsPort,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> ExitCode {
    let outcome = execute_olang_check_cli(raw_args, host_fs);
    let _ = stderr.write_all(outcome.stderr.as_bytes());
    let _ = stdout.write_all(outcome.stdout.as_bytes());
    outcome.status.to_exit_code()
}

/// Entrypoint invoked by `src/bin/olang_check.rs` binding process `argv`, [`StdFs`], `stdout`, and `stderr`.
///
/// # Returns
/// [`ExitCode::SUCCESS`] or [`ExitCode::FAILURE`].
pub fn run_olang_check_process_env() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let mut stdout = std::io::stdout().lock();
    let mut stderr = std::io::stderr().lock();
    run_olang_check_main_with_io(&raw_args, &StdFs, &mut stdout, &mut stderr)
}
