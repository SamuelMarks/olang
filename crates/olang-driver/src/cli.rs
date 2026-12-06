// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed command-line argument parser for the top-level `olang` compiler driver.

use std::path::{Path, PathBuf};

use olang_codegen::{DebugInfoMode, LtoMode};
use olang_error::{OlangError, OlangResult};
use olang_types::compiler::{DriverOutputKind, OptimizationLevel};

/// Policy governing whether `stdlib` is automatically opened and linked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StdlibLinkMode {
    /// Automatically include and link the clean-room `stdlib` archive (default).
    #[default]
    LinkStdlib,
    /// Omit automatic `stdlib` search path and archive linking (`-nostdlib`).
    NoStdlib,
}

/// Companion OCaml 5.5.2 system library requested via `.cmxa` or `.cma` archive inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CompanionLibrary {
    /// POSIX system call library (`unix.cmxa` / `unix.cma`).
    Unix,
    /// Regular-expression library (`str.cmxa` / `str.cma`).
    Str,
    /// Legacy POSIX threads compatibility alias (`threads.cmxa` / `threads.cma`).
    Threads,
    /// Ring-buffer runtime tracing library (`runtime_events.cmxa` / `runtime_events.cma`).
    RuntimeEvents,
}

impl CompanionLibrary {
    /// Returns the `stdlib/` unit stems brought into link scope by this companion archive.
    ///
    /// # Returns
    /// Static slice of `stdlib/` unit stems.
    #[must_use]
    pub const fn unit_stems(self) -> &'static [&'static str] {
        match self {
            Self::Unix => &["unix", "unixLabels"],
            Self::Str => &["str"],
            Self::Threads => &["domain", "mutex", "condition", "semaphore"],
            Self::RuntimeEvents => &["runtime_events"],
        }
    }
}

/// Validated positional input supplied on the `olang` command line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DriverInput {
    /// OCaml module signature file (`.mli`).
    Interface(PathBuf),
    /// OCaml module implementation file (`.ml`).
    Implementation(PathBuf),
    /// C FFI stub source file (`.c`).
    CSource(PathBuf),
    /// Precompiled native object or static archive (`.o` or `.a`).
    NativeObject(PathBuf),
    /// Companion system library archive (`unix.cmxa`, `str.cmxa`, `threads.cmxa`, `runtime_events.cmxa`).
    CompanionArchive(CompanionLibrary),
}

impl DriverInput {
    /// Classifies a single positional CLI argument by filename/extension.
    ///
    /// # Arguments
    /// * `raw` - Positional CLI argument string.
    ///
    /// # Returns
    /// Classified [`DriverInput`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `raw` is empty or has an unsupported file extension.
    pub fn parse(raw: &str) -> OlangResult<Self> {
        let path = Path::new(raw);
        let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        match file_name {
            "unix.cmxa" | "unix.cma" => return Ok(Self::CompanionArchive(CompanionLibrary::Unix)),
            "str.cmxa" | "str.cma" => return Ok(Self::CompanionArchive(CompanionLibrary::Str)),
            "threads.cmxa" | "threads.cma" => {
                return Ok(Self::CompanionArchive(CompanionLibrary::Threads));
            }
            "runtime_events.cmxa" | "runtime_events.cma" => {
                return Ok(Self::CompanionArchive(CompanionLibrary::RuntimeEvents));
            }
            _ => {}
        }
        match path.extension().and_then(|e| e.to_str()) {
            Some("mli") => Ok(Self::Interface(path.to_path_buf())),
            Some("ml") => Ok(Self::Implementation(path.to_path_buf())),
            Some("c") => Ok(Self::CSource(path.to_path_buf())),
            Some("o" | "a") => Ok(Self::NativeObject(path.to_path_buf())),
            _ => Err(OlangError::CliUsage {
                tool: "olang",
                message: format!(
                    "unsupported input file '{raw}' (expected .mli, .ml, .c, .o, .a, or companion .cmxa/.cma)"
                ),
            }),
        }
    }
}

/// Validated compilation/linking configuration parsed from `olang` CLI flags.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OlangDriverArgs {
    /// Requested output representation (`NativeExecutable` by default).
    pub output_kind: DriverOutputKind,
    /// Optional explicit `-o <path>` output destination.
    pub output_path: Option<PathBuf>,
    /// Ordered `-I <dir>` `.ocmi` interface search directories.
    pub include_dirs: Vec<PathBuf>,
    /// Whether `stdlib` is automatically included and linked.
    pub stdlib_mode: StdlibLinkMode,
    /// Optimization pipeline level (`-O0`..`-O3`, default `O2`).
    pub opt_level: OptimizationLevel,
    /// DWARF debug metadata mode (`-g`).
    pub debug_info: DebugInfoMode,
    /// Link-Time Optimization mode (`-flto=thin` / `-fno-lto`, default `Disabled`).
    pub lto_mode: LtoMode,
    /// Optional `-w <spec>` warning filter specification.
    pub warning_spec: Option<String>,
    /// Optional `-warn-error <spec>` fatal warning specification.
    pub warn_error_spec: Option<String>,
    /// Optional `-pp <cmd>` external source preprocessor command.
    pub preprocessor_cmd: Option<String>,
    /// Ordered positional inputs.
    pub inputs: Vec<DriverInput>,
}

/// Top-level command parsed from `olang` CLI arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OlangDriverCommand {
    /// Print compiler version banner (`-version`, `--version`, or `-vnum`).
    ShowVersion,
    /// Execute compilation and/or native linking.
    Compile(OlangDriverArgs),
}

/// Consumes a mandatory string argument following `flag`.
///
/// # Arguments
/// * `flag` - Preceding CLI flag name.
/// * `iter` - Remaining CLI argument iterator.
///
/// # Returns
/// Next argument string.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `iter` is empty.
fn take_next_value<'a>(
    flag: &str,
    iter: &mut impl Iterator<Item = &'a String>,
) -> OlangResult<String> {
    iter.next().cloned().ok_or_else(|| OlangError::CliUsage {
        tool: "olang",
        message: format!("missing value after '{flag}'"),
    })
}

/// Maps an output-mode CLI flag to its corresponding [`DriverOutputKind`].
///
/// # Arguments
/// * `flag` - Candidate CLI flag.
///
/// # Returns
/// `Some(DriverOutputKind)` if `flag` selects an output stage, else `None`.
fn parse_output_kind_flag(flag: &str) -> Option<DriverOutputKind> {
    match flag {
        "-E" => Some(DriverOutputKind::PreprocessedSource),
        "-dump-tokens" => Some(DriverOutputKind::TokenDump),
        "-fdebug-unparse" => Some(DriverOutputKind::UnparsedSource),
        "-emit-cmi" => Some(DriverOutputKind::CompiledInterface),
        "-emit-hloml" => Some(DriverOutputKind::HlomlMlir),
        "-emit-oml" => Some(DriverOutputKind::OmlMlir),
        "-emit-llvm-dialect" => Some(DriverOutputKind::LlvmDialectMlir),
        "-emit-llvm" => Some(DriverOutputKind::LlvmIrText),
        "-S" => Some(DriverOutputKind::NativeAssembly),
        "-c" => Some(DriverOutputKind::NativeObject),
        _ => None,
    }
}

impl OlangDriverCommand {
    /// Parses `olang` CLI arguments (excluding `argv[0]`).
    ///
    /// # Arguments
    /// * `raw_args` - Slice of CLI argument strings following the program name.
    ///
    /// # Returns
    /// Validated [`OlangDriverCommand`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] on unknown flags, missing flag values, or empty inputs.
    pub fn parse(raw_args: &[String]) -> OlangResult<Self> {
        if raw_args.len() == 1
            && matches!(
                raw_args.first().map(String::as_str),
                Some("-version" | "--version" | "-vnum")
            )
        {
            return Ok(Self::ShowVersion);
        }

        let mut args = OlangDriverArgs {
            output_kind: DriverOutputKind::NativeExecutable,
            output_path: None,
            include_dirs: Vec::new(),
            stdlib_mode: StdlibLinkMode::LinkStdlib,
            opt_level: OptimizationLevel::O2,
            debug_info: DebugInfoMode::Disabled,
            lto_mode: LtoMode::Disabled,
            warning_spec: None,
            warn_error_spec: None,
            preprocessor_cmd: None,
            inputs: Vec::new(),
        };

        let mut iter = raw_args.iter();
        while let Some(tok) = iter.next() {
            if let Some(kind) = parse_output_kind_flag(tok) {
                args.output_kind = kind;
            } else if tok == "-o" {
                args.output_path = Some(PathBuf::from(take_next_value("-o", &mut iter)?));
            } else if tok == "-I" {
                args.include_dirs
                    .push(PathBuf::from(take_next_value("-I", &mut iter)?));
            } else if tok == "-nostdlib" {
                args.stdlib_mode = StdlibLinkMode::NoStdlib;
            } else if tok == "-g" {
                args.debug_info = DebugInfoMode::DwarfLineTables;
            } else if tok == "-flto=thin" {
                args.lto_mode = LtoMode::ThinLto;
            } else if tok == "-fno-lto" {
                args.lto_mode = LtoMode::Disabled;
            } else if tok == "-w" {
                args.warning_spec = Some(take_next_value("-w", &mut iter)?);
            } else if tok == "-warn-error" {
                args.warn_error_spec = Some(take_next_value("-warn-error", &mut iter)?);
            } else if tok == "-pp" {
                args.preprocessor_cmd = Some(take_next_value("-pp", &mut iter)?);
            } else if tok.starts_with("-O") {
                args.opt_level = OptimizationLevel::from_cli_flag(tok)?;
            } else if tok.starts_with('-') {
                return Err(OlangError::CliUsage {
                    tool: "olang",
                    message: format!("unknown flag '{tok}'"),
                });
            } else {
                args.inputs.push(DriverInput::parse(tok)?);
            }
        }

        if args.inputs.is_empty() {
            return Err(OlangError::CliUsage {
                tool: "olang",
                message: String::from("no input files specified"),
            });
        }

        Ok(Self::Compile(args))
    }
}
