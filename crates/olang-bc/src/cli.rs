// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Command-line driver for `olang-bc` (`olangc` / `ocamlc`, `olangrun` / `ocamlrun`,
//! `olang-repl` / `ocaml`, and `olang-debug` / `ocamldebug`).
//!
//! Supports `argv[0]` binary-alias dispatch (including `ocamlc`, `ocamlc.byte`, `ocamlc.opt`,
//! `ocamlrun`, `ocamlrun.opt`, `ocaml`, and `ocamldebug`), full `ocamlc` flag parity (`-c`, `-a`,
//! `-I`, `-H`, `-o`, `-g`, `-w`, `-warn-error`, `-open`, `-no-alias-deps`, `-bin-annot`, `-linkall`,
//! `-pp`, `-ppx`, `--cookie`, `-impl`, `-intf`, `-custom`, `-dllib`, `-dllpath`, `-config`,
//! `-config-var`, `-where`, `-vnum`), and interactive [`olang_ports::tty::TtyReadlinePort`] REPL/debugger loops.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult, warnings::WarningFilterSet};
use olang_ports::{
    fs::FsPort,
    process::OSProcessRunner,
    tty::{PhraseReadOutcome, ReadlineOutcome, TtyReadlinePort},
};
use olang_sema::{
    SemaAliasDepsMode, SemaConfig,
    cmi::{CompiledInterface, CompiledTypedArtifact},
    emit_verified_cmi,
    types::format_digest_hex,
};
use olang_syntax::{PpxSyntaxKind, load_filtered_source_with_cookies};

use crate::{
    bytecode::{BytecodeArtifact, BytecodeUnit},
    compiler::{
        check_bc_implementation_with_opens, check_bc_interface_with_opens, compile_source_to_unit,
        compile_typed_module_with_opens,
    },
    debugger::{DebugCommandOutcome, TimeTravelDebugger},
    repl::{ReplOutcome, ReplSession, read_interactive_phrase},
    vm::{Vm, VmStepFuel},
};

/// Package version banner printed by `--version` / `-version`.
pub const OLANG_BC_VERSION: &str = "olang-bc 0.0.2 (OCaml 5.5.2 clean-room bytecode)";

/// Standard OCaml version number printed by `-vnum`.
pub const OCAML_STD_VERSION_NUM: &str = "5.5.2";

/// Logical standard library directory printed by `-where` and `-config`.
pub const DEFAULT_STDLIB_WHERE: &str = "/usr/local/lib/ocaml";

/// Selects clean-room `.ocmo`/`.ocmi`/`.ocma`/`.ocmt` vs standard OCaml `.cmo`/`.cmi`/`.cma`/`.cmt` extensions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BcArtifactStyle {
    /// Clean-room `olangc` naming (`.ocmo`, `.ocmi`, `.ocma`, `.ocmt`).
    #[default]
    OlangCleanRoom,
    /// Standard `ocamlc` naming (`.cmo`, `.cmi`, `.cma`, `.cmt` / `.cmti`).
    OcamlStandard,
}

impl BcArtifactStyle {
    /// Default single-unit bytecode object extension (`"ocmo"` or `"cmo"`).
    ///
    /// # Returns
    /// Extension without leading dot.
    #[must_use]
    pub const fn object_ext(self) -> &'static str {
        match self {
            Self::OlangCleanRoom => "ocmo",
            Self::OcamlStandard => "cmo",
        }
    }

    /// Default compiled interface extension (`"ocmi"` or `"cmi"`).
    ///
    /// # Returns
    /// Extension without leading dot.
    #[must_use]
    pub const fn interface_ext(self) -> &'static str {
        match self {
            Self::OlangCleanRoom => "ocmi",
            Self::OcamlStandard => "cmi",
        }
    }

    /// Default bytecode library archive extension (`"ocma"` or `"cma"`).
    ///
    /// # Returns
    /// Extension without leading dot.
    #[must_use]
    pub const fn archive_ext(self) -> &'static str {
        match self {
            Self::OlangCleanRoom => "ocma",
            Self::OcamlStandard => "cma",
        }
    }

    /// Default `-bin-annot` typed-tree artifact extension (`"ocmt"`, `"cmt"`, or `"cmti"`).
    ///
    /// # Arguments
    /// * `syntax` - Whether the unit is an implementation or interface.
    ///
    /// # Returns
    /// Extension without leading dot.
    #[must_use]
    pub const fn typed_annot_ext(self, syntax: BcInputSyntax) -> &'static str {
        match (self, syntax) {
            (Self::OlangCleanRoom, BcInputSyntax::Implementation | BcInputSyntax::Interface) => {
                "ocmt"
            }
            (Self::OcamlStandard, BcInputSyntax::Implementation) => "cmt",
            (Self::OcamlStandard, BcInputSyntax::Interface) => "cmti",
        }
    }
}

/// Source syntax flavor for compiler input files (`-impl` vs `-intf`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BcInputSyntax {
    /// OCaml implementation structure (`.ml` or `-impl <file>`).
    #[default]
    Implementation,
    /// OCaml interface signature (`.mli` or `-intf <file>`).
    Interface,
}

/// Controls whether `-bin-annot` emits `.ocmt` / `.cmt` / `.cmti` typed artifacts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BcBinAnnotMode {
    /// Do not emit binary typed-tree annotations.
    #[default]
    Disabled,
    /// Emit `OLANGCMT\x02` binary typed-tree annotations (`-bin-annot`).
    EmitBinAnnot,
}

/// Controls `-g` debug line-table / local-variable symbol retention.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BcDebugInfoMode {
    /// Standard compilation flags.
    #[default]
    Standard,
    /// Explicit `-g` debug symbol flag passed on CLI.
    WithDebugSymbols,
}

/// Controls `-linkall` archive linking retention.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BcLinkAllMode {
    /// Standard archive linking.
    #[default]
    DemandDriven,
    /// Retain all archive units unconditionally (`-linkall`).
    LinkAll,
}

/// Controls `-custom` custom C-runtime bytecode linking mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BcCustomRuntimeMode {
    /// Pure portable `#!` bytecode output.
    #[default]
    PortableBytecode,
    /// Custom runtime linking requested (`-custom`).
    CustomRuntime,
}

/// Ordered compiler input paired with an optional `-impl` / `-intf` syntax override.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BcSourceInput {
    /// Input file path.
    pub path: PathBuf,
    /// Explicit `-impl` or `-intf` override (`None` infers from file extension).
    pub explicit_syntax: Option<BcInputSyntax>,
}

/// Extended `ocamlc` / `olangc` compilation and linking options.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BcCompileOptions {
    /// Default artifact extension family (`OlangCleanRoom` vs `OcamlStandard`).
    pub artifact_style: BcArtifactStyle,
    /// Ordered `-H <dir>` hidden transitive `.cmi`/`.ocmi` directories.
    pub hidden_include_dirs: Vec<PathBuf>,
    /// Ordered `-open <Mod>` implicitly opened module names.
    pub open_modules: Vec<String>,
    /// `-no-alias-deps` alias dependency deferral mode.
    pub alias_deps: SemaAliasDepsMode,
    /// Active `-w` / `-warn-error` warning filter set.
    pub warning_filters: WarningFilterSet,
    /// `-bin-annot` typed artifact emission mode.
    pub bin_annot: BcBinAnnotMode,
    /// `-g` debug metadata mode.
    pub debug_info: BcDebugInfoMode,
    /// `-linkall` archive retention mode.
    pub link_all: BcLinkAllMode,
    /// `-custom` runtime linking mode.
    pub custom_runtime: BcCustomRuntimeMode,
    /// Optional `-pp <cmd>` text preprocessor command.
    pub pp_cmd: Option<String>,
    /// Ordered `-ppx <cmd>` AST rewriter commands.
    pub ppx_cmds: Vec<String>,
    /// Ordered `--cookie <k=v>` bindings forwarded to PPX/deriving stages.
    pub cookies: Vec<(String, String)>,
    /// Ordered `-dllib <lib>` dynamic C stub library names.
    pub dllibs: Vec<String>,
    /// Ordered `-dllpath <dir>` dynamic C stub search directories.
    pub dllpaths: Vec<PathBuf>,
    /// Ordered input specs preserving `-impl` / `-intf` overrides.
    pub explicit_inputs: Vec<BcSourceInput>,
}

/// Bytecode compiler output mode (`-c`, `-a`, or linked standalone executable).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompileLinkMode {
    /// Compile single `.ml` -> `.ocmo`/`.cmo` (+ `.ocmi`/`.cmi`) or `.mli` -> `.ocmi`/`.cmi` (`-c`).
    CompileOnly,
    /// Package compiled units into a `.ocma`/`.cma` bytecode library archive (`-a`).
    ArchiveLibrary,
    /// Link compiled units into a standalone `#!` bytecode executable (default).
    Executable,
}

/// Parsed command for the `olang-bc` CLI suite.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BcCommand {
    /// Print `--version` / `-version` banner.
    ShowVersion,
    /// Print `-vnum` numeric OCaml version (`5.5.2`).
    ShowVnum,
    /// Print `-where` standard library path.
    ShowWhere,
    /// Print `-config` compiler configuration key-value table.
    ShowConfig,
    /// Print `-config-var <key>` single configuration variable.
    ShowConfigVar(String),
    /// `olangc` / `ocamlc`: compile/archive/link OCaml 5.5 `.mli`, `.ml`, `.cmo`/`.ocmo`, and `.cma`/`.ocma`.
    Compile {
        /// Output mode (`-c`, `-a`, or executable).
        mode: CompileLinkMode,
        /// Ordered `-I <dir>` search directories.
        include_dirs: Vec<PathBuf>,
        /// Optional `-o <path>` output target.
        output: Option<PathBuf>,
        /// Input source/bytecode paths.
        inputs: Vec<PathBuf>,
        /// Extended `ocamlc` compiler options.
        options: BcCompileOptions,
    },
    /// `olangrun` / `ocamlrun`: execute a compiled bytecode artifact or `#!` / `.ml` script.
    Run {
        /// Target bytecode file or `.ml` script path.
        target: PathBuf,
        /// Ordered `-I <dir>` search directories (for `.ml` script execution).
        include_dirs: Vec<PathBuf>,
        /// Ordered `-dllpath <dir>` dynamic library search paths.
        dllpaths: Vec<PathBuf>,
        /// Ordered `-dllib <lib>` dynamic C stub libraries.
        dllibs: Vec<String>,
        /// VM step fuel policy (`Unbounded` by default, or `Bounded(n)` when `--fuel <n>` is passed).
        fuel: VmStepFuel,
        /// Trailing target arguments exposed in `Sys.argv`.
        target_args: Vec<String>,
    },
    /// `olang-repl` / `ocaml`: evaluate an interactive/scripted toplevel session.
    Repl {
        /// Ordered `-I <dir>` search directories.
        include_dirs: Vec<PathBuf>,
        /// Ordered `-open <Mod>` implicitly opened module names.
        open_modules: Vec<String>,
        /// Inline `-e <phrase>` expressions/directives.
        eval_phrases: Vec<String>,
        /// Optional script file to evaluate.
        script_file: Option<PathBuf>,
        /// Trailing arguments passed after `script_file` for `Sys.argv`.
        script_args: Vec<String>,
    },
    /// `olang-debug` / `ocamldebug`: run the time-travel debugger on a bytecode or `.ml` target.
    Debug {
        /// Target `.ocmo`/`.cmo`, executable, or `.ml` path.
        target: PathBuf,
        /// Ordered `-I <dir>` search directories.
        include_dirs: Vec<PathBuf>,
        /// Semicolon- or newline-separated debugger commands (`-e <cmds>`).
        commands: Vec<String>,
    },
}

/// Captured `stdout` and `stderr` streams returned by [`execute_bc_command`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BcCliExecution {
    /// Captured standard output text.
    pub stdout: String,
    /// Captured standard error text.
    pub stderr: String,
}

/// Selected tool persona resolved from `argv[0]` or the first subcommand token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ToolPersona {
    /// `olangc` / `ocamlc` bytecode compiler/linker.
    Olangc,
    /// `olangrun` / `ocamlrun` portable bytecode VM runner.
    Olangrun,
    /// `olang-repl` / `ocaml` interactive toplevel.
    OlangRepl,
    /// `olang-debug` / `ocamldebug` time-travel debugger.
    OlangDebug,
}

/// Parses raw process `std::env::args()` (`argv[0]` + arguments) and executes against `fs`.
///
/// # Arguments
/// * `env_args` - Full argument slice including `argv[0]`.
/// * `stdin_fallback` - Fallback input text used by `repl` / `debug` when no `-e` or script is given.
/// * `fs` - Hexagonal [`FsPort`].
///
/// # Returns
/// [`BcCliExecution`] containing `stdout` and `stderr`.
///
/// # Errors
/// Returns [`OlangError`] on invalid CLI usage, compile error, or runtime fault.
pub fn execute_bc_from_env_args(
    env_args: &[String],
    stdin_fallback: &str,
    fs: &dyn FsPort,
) -> OlangResult<BcCliExecution> {
    execute_bc_from_env_args_with_tty(env_args, stdin_fallback, None, fs)
}

/// Parses raw process `std::env::args()` and executes against `fs` and an optional interactive [`TtyReadlinePort`].
///
/// # Arguments
/// * `env_args` - Full argument slice including `argv[0]`.
/// * `stdin_fallback` - Non-TTY script/command fallback when `tty` is `None` or non-empty fallback is supplied.
/// * `tty` - Optional interactive [`TtyReadlinePort`] used by interactive `olang-repl`/`ocaml` and `olang-debug`/`ocamldebug`.
/// * `fs` - Hexagonal [`FsPort`].
///
/// # Returns
/// [`BcCliExecution`] containing `stdout` and `stderr`.
///
/// # Errors
/// Returns [`OlangError`] on invalid CLI usage, compile error, or runtime fault.
pub fn execute_bc_from_env_args_with_tty(
    env_args: &[String],
    stdin_fallback: &str,
    tty: Option<&mut dyn TtyReadlinePort>,
    fs: &dyn FsPort,
) -> OlangResult<BcCliExecution> {
    let argv0 = env_args.first().map_or("olang-bc", String::as_str);
    let tail = env_args.get(1..).unwrap_or(&[]);
    let cmd = BcCommand::parse_with_argv0(argv0, tail)?;
    execute_bc_command_with_tty(&cmd, stdin_fallback, tty, fs)
}

impl BcCommand {
    /// Parses CLI arguments given `argv0` (binary path/name) and remaining `args`.
    ///
    /// # Arguments
    /// * `argv0` - Invoked executable name (`olang-bc`, `olangc`, `ocamlc`, `olangrun`, `ocamlrun`, `olang-repl`, `ocaml`, `olang-debug`, `ocamldebug`).
    /// * `args` - Arguments after `argv0`.
    ///
    /// # Returns
    /// Validated [`BcCommand`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] on unknown subcommands, missing flag values, or missing inputs.
    pub fn parse_with_argv0(argv0: &str, args: &[String]) -> OlangResult<Self> {
        if let Some(info_cmd) = try_parse_info_query(args)? {
            return Ok(info_cmd);
        }
        let raw_name = Path::new(argv0)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("olang-bc");
        let exe_name = raw_name
            .strip_suffix(".exe")
            .or_else(|| raw_name.strip_suffix(".EXE"))
            .unwrap_or(raw_name);
        let ((persona, style), rest) = if let Some(ps) = resolve_persona_and_style(exe_name) {
            (ps, args)
        } else {
            let Some(sub) = args.first() else {
                return Err(OlangError::CliUsage {
                    tool: "olang-bc",
                    message: String::from(
                        "expected subcommand: compile (olangc), run (olangrun), repl, or debug",
                    ),
                });
            };
            let Some(ps) = resolve_persona_and_style(sub) else {
                return Err(OlangError::CliUsage {
                    tool: "olang-bc",
                    message: format!("unknown subcommand '{sub}'"),
                });
            };
            (ps, args.get(1..).unwrap_or(&[]))
        };
        match persona {
            ToolPersona::Olangc => parse_olangc_args(rest, style),
            ToolPersona::Olangrun => parse_olangrun_args(rest),
            ToolPersona::OlangRepl => parse_repl_args(rest),
            ToolPersona::OlangDebug => parse_debug_args(rest),
        }
    }
}

/// Checks for global compiler metadata query flags (`--version`, `-version`, `-vnum`, `-where`, `-config`, `-config-var`).
///
/// # Arguments
/// * `args` - Raw CLI argument slice.
///
/// # Returns
/// `Ok(Some(BcCommand))` if an info flag was requested, `Ok(None)` otherwise.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `-config-var` is missing its key argument.
fn try_parse_info_query(args: &[String]) -> OlangResult<Option<BcCommand>> {
    let mut i: usize = 0;
    while let Some(arg) = args.get(i) {
        match arg.as_str() {
            "--version" | "-version" => return Ok(Some(BcCommand::ShowVersion)),
            "-vnum" => return Ok(Some(BcCommand::ShowVnum)),
            "-where" => return Ok(Some(BcCommand::ShowWhere)),
            "-config" => return Ok(Some(BcCommand::ShowConfig)),
            "-config-var" => {
                let key = next_arg_val("ocamlc", "-config-var", args, i)?;
                return Ok(Some(BcCommand::ShowConfigVar(key.to_owned())));
            }
            _ => {}
        }
        i = i.saturating_add(1);
    }
    Ok(None)
}

/// Maps an `argv[0]` stem or subcommand token to `(ToolPersona, BcArtifactStyle)`.
///
/// # Arguments
/// * `token` - Executable stem or subcommand string.
///
/// # Returns
/// `Some((ToolPersona, BcArtifactStyle))` if recognized.
fn resolve_persona_and_style(token: &str) -> Option<(ToolPersona, BcArtifactStyle)> {
    match token {
        "olangc" | "compile" => Some((ToolPersona::Olangc, BcArtifactStyle::OlangCleanRoom)),
        "ocamlc" | "ocamlc.byte" | "ocamlc.opt" => {
            Some((ToolPersona::Olangc, BcArtifactStyle::OcamlStandard))
        }
        "olangrun" | "run" => Some((ToolPersona::Olangrun, BcArtifactStyle::OlangCleanRoom)),
        "ocamlrun" | "ocamlrun.opt" => {
            Some((ToolPersona::Olangrun, BcArtifactStyle::OcamlStandard))
        }
        "olang-repl" | "repl" => Some((ToolPersona::OlangRepl, BcArtifactStyle::OlangCleanRoom)),
        "ocaml" => Some((ToolPersona::OlangRepl, BcArtifactStyle::OcamlStandard)),
        "olang-debug" | "debug" => Some((ToolPersona::OlangDebug, BcArtifactStyle::OlangCleanRoom)),
        "ocamldebug" => Some((ToolPersona::OlangDebug, BcArtifactStyle::OcamlStandard)),
        _ => None,
    }
}

/// Normalizes an `-I` / `-H` directory string (expanding `+<subdir>` against [`DEFAULT_STDLIB_WHERE`]).
///
/// # Arguments
/// * `raw_dir` - Raw `-I` or `-H` directory argument.
///
/// # Returns
/// Normalized [`PathBuf`].
fn normalize_include_dir(raw_dir: &str) -> PathBuf {
    raw_dir.strip_prefix('+').map_or_else(
        || PathBuf::from(raw_dir),
        |sub| {
            if sub.is_empty() || sub == "stdlib" {
                PathBuf::from(DEFAULT_STDLIB_WHERE)
            } else {
                Path::new(DEFAULT_STDLIB_WHERE).join(sub)
            }
        },
    )
}

/// Parses `olangc` / `ocamlc` compiler flags.
///
/// # Arguments
/// * `args` - Argument slice.
/// * `artifact_style` - Default artifact extension family.
///
/// # Returns
/// [`BcCommand::Compile`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on invalid flags, malformed warning specs, or empty inputs.
fn parse_olangc_args(args: &[String], artifact_style: BcArtifactStyle) -> OlangResult<BcCommand> {
    let mut mode = CompileLinkMode::Executable;
    let mut include_dirs = Vec::new();
    let mut output = None;
    let mut inputs = Vec::new();
    let mut options = BcCompileOptions {
        artifact_style,
        ..BcCompileOptions::default()
    };
    let mut i: usize = 0;
    while let Some(arg) = args.get(i) {
        match arg.as_str() {
            "-c" => mode = CompileLinkMode::CompileOnly,
            "-a" => mode = CompileLinkMode::ArchiveLibrary,
            "-g" => options.debug_info = BcDebugInfoMode::WithDebugSymbols,
            "-bin-annot" => options.bin_annot = BcBinAnnotMode::EmitBinAnnot,
            "-no-alias-deps" => options.alias_deps = SemaAliasDepsMode::NoAliasDeps,
            "-linkall" => options.link_all = BcLinkAllMode::LinkAll,
            "-custom" => options.custom_runtime = BcCustomRuntimeMode::CustomRuntime,
            "-I" => {
                let dir = next_arg_val("olangc", "-I", args, i)?;
                include_dirs.push(normalize_include_dir(dir));
                i = i.saturating_add(1);
            }
            "-o" => {
                let out = next_arg_val("olangc", "-o", args, i)?;
                output = Some(PathBuf::from(out));
                i = i.saturating_add(1);
            }
            flag if flag.starts_with('-') => {
                i = parse_olangc_extended_flag(flag, args, i, &mut inputs, &mut options)?;
            }
            path => {
                let pb = PathBuf::from(path);
                inputs.push(pb.clone());
                options.explicit_inputs.push(BcSourceInput {
                    path: pb,
                    explicit_syntax: None,
                });
            }
        }
        i = i.saturating_add(1);
    }
    if inputs.is_empty() {
        return Err(OlangError::CliUsage {
            tool: "olangc",
            message: String::from(
                "at least one input file (.mli, .ml, .cmo/.ocmo, .cma/.ocma) is required",
            ),
        });
    }
    Ok(BcCommand::Compile {
        mode,
        include_dirs,
        output,
        inputs,
        options,
    })
}

/// Parses extended value-taking `ocamlc` flags (`-H`, `-w`, `-warn-error`, `-open`, `-pp`, `-ppx`, `--cookie`, `-impl`, `-intf`, `-dllib`, `-dllpath`).
///
/// # Arguments
/// * `flag` - Current flag token starting with `'-'`.
/// * `args` - Full argument slice.
/// * `idx` - Current index of `flag`.
/// * `inputs` - Ordered input path accumulator.
/// * `options` - Mutable [`BcCompileOptions`].
///
/// # Returns
/// Updated index `idx` after consuming any flag argument.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on unknown flags or malformed values.
fn parse_olangc_extended_flag(
    flag: &str,
    args: &[String],
    idx: usize,
    inputs: &mut Vec<PathBuf>,
    options: &mut BcCompileOptions,
) -> OlangResult<usize> {
    match flag {
        "-H" => {
            let val = next_arg_val("olangc", flag, args, idx)?;
            options.hidden_include_dirs.push(normalize_include_dir(val));
        }
        "-w" => {
            let val = next_arg_val("olangc", flag, args, idx)?;
            options.warning_filters.apply_warning_spec(val)?;
        }
        "-warn-error" => {
            let val = next_arg_val("olangc", flag, args, idx)?;
            options.warning_filters.apply_warn_error_spec(val)?;
        }
        "-open" => {
            let val = next_arg_val("olangc", flag, args, idx)?;
            options.open_modules.push(val.to_owned());
        }
        "-pp" => {
            let val = next_arg_val("olangc", flag, args, idx)?;
            options.pp_cmd = Some(val.to_owned());
        }
        "-ppx" => {
            let val = next_arg_val("olangc", flag, args, idx)?;
            options.ppx_cmds.push(val.to_owned());
        }
        "--cookie" | "-cookie" => {
            let val = next_arg_val("olangc", flag, args, idx)?;
            let Some((k, v)) = val.split_once('=') else {
                return Err(OlangError::CliUsage {
                    tool: "olangc",
                    message: format!("--cookie expects 'key=expr', got '{val}'"),
                });
            };
            if k.trim().is_empty() {
                return Err(OlangError::CliUsage {
                    tool: "olangc",
                    message: format!("--cookie key must not be empty in '{val}'"),
                });
            }
            options
                .cookies
                .push((k.trim().to_owned(), v.trim().to_owned()));
        }
        "-impl" => {
            let val = next_arg_val("olangc", flag, args, idx)?;
            let pb = PathBuf::from(val);
            inputs.push(pb.clone());
            options.explicit_inputs.push(BcSourceInput {
                path: pb,
                explicit_syntax: Some(BcInputSyntax::Implementation),
            });
        }
        "-intf" => {
            let val = next_arg_val("olangc", flag, args, idx)?;
            let pb = PathBuf::from(val);
            inputs.push(pb.clone());
            options.explicit_inputs.push(BcSourceInput {
                path: pb,
                explicit_syntax: Some(BcInputSyntax::Interface),
            });
        }
        "-dllib" => {
            let val = next_arg_val("olangc", flag, args, idx)?;
            options.dllibs.push(val.to_owned());
        }
        "-dllpath" => {
            let val = next_arg_val("olangc", flag, args, idx)?;
            options.dllpaths.push(PathBuf::from(val));
        }
        _ => {
            return Err(OlangError::CliUsage {
                tool: "olangc",
                message: format!("unknown flag '{flag}'"),
            });
        }
    }
    Ok(idx.saturating_add(1))
}

/// Parses `olangrun` / `ocamlrun` flags (`-I <dir>`, `-dllpath <dir>`, `-dllib <lib>`, `--fuel <n>`, `<target> [args...]`).
///
/// Defaults `fuel` to [`VmStepFuel::Unbounded`] when `--fuel` is omitted.
///
/// # Arguments
/// * `args` - Argument slice.
///
/// # Returns
/// [`BcCommand::Run`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on invalid flags or missing target.
fn parse_olangrun_args(args: &[String]) -> OlangResult<BcCommand> {
    let mut include_dirs = Vec::new();
    let mut dllpaths = Vec::new();
    let mut dllibs = Vec::new();
    let mut fuel = VmStepFuel::Unbounded;
    let mut target: Option<PathBuf> = None;
    let mut target_args = Vec::new();
    let mut i: usize = 0;
    while let Some(arg) = args.get(i) {
        if target.is_some() {
            target_args.push(arg.clone());
            i = i.saturating_add(1);
            continue;
        }
        match arg.as_str() {
            "-I" => {
                let dir = next_arg_val("olangrun", "-I", args, i)?;
                include_dirs.push(normalize_include_dir(dir));
                i = i.saturating_add(1);
            }
            "-dllpath" => {
                let dir = next_arg_val("olangrun", "-dllpath", args, i)?;
                dllpaths.push(PathBuf::from(dir));
                i = i.saturating_add(1);
            }
            "-dllib" => {
                let lib = next_arg_val("olangrun", "-dllib", args, i)?;
                dllibs.push(lib.to_owned());
                i = i.saturating_add(1);
            }
            "--fuel" => {
                let raw = next_arg_val("olangrun", "--fuel", args, i)?;
                let parsed = raw.parse::<u64>().map_err(|_| OlangError::CliUsage {
                    tool: "olangrun",
                    message: format!("invalid --fuel integer '{raw}'"),
                })?;
                fuel = VmStepFuel::Bounded(parsed);
                i = i.saturating_add(1);
            }
            s if s.starts_with('-') => {
                return Err(OlangError::CliUsage {
                    tool: "olangrun",
                    message: format!("unknown flag '{s}'"),
                });
            }
            path => target = Some(PathBuf::from(path)),
        }
        i = i.saturating_add(1);
    }
    let Some(target) = target else {
        return Err(OlangError::CliUsage {
            tool: "olangrun",
            message: String::from("missing bytecode file or script path"),
        });
    };
    Ok(BcCommand::Run {
        target,
        include_dirs,
        dllpaths,
        dllibs,
        fuel,
        target_args,
    })
}

/// Parses `olang-repl` / `ocaml` flags (`-I <dir>`, `-open <Mod>`, `-e <phrase>`, `[script.ml args...]`).
///
/// # Arguments
/// * `args` - Argument slice.
///
/// # Returns
/// [`BcCommand::Repl`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on unknown flags.
fn parse_repl_args(args: &[String]) -> OlangResult<BcCommand> {
    let mut include_dirs = Vec::new();
    let mut open_modules = Vec::new();
    let mut eval_phrases = Vec::new();
    let mut script_file = None;
    let mut script_args = Vec::new();
    let mut i: usize = 0;
    while let Some(arg) = args.get(i) {
        if script_file.is_some() {
            script_args.push(arg.clone());
            i = i.saturating_add(1);
            continue;
        }
        match arg.as_str() {
            "-I" => {
                let dir = next_arg_val("olang-repl", "-I", args, i)?;
                include_dirs.push(normalize_include_dir(dir));
                i = i.saturating_add(1);
            }
            "-open" => {
                let m = next_arg_val("olang-repl", "-open", args, i)?;
                open_modules.push(m.to_owned());
                i = i.saturating_add(1);
            }
            "-e" => {
                let code = next_arg_val("olang-repl", "-e", args, i)?;
                eval_phrases.push(code.to_owned());
                i = i.saturating_add(1);
            }
            s if s.starts_with('-') => {
                return Err(OlangError::CliUsage {
                    tool: "olang-repl",
                    message: format!("unknown flag '{s}'"),
                });
            }
            path => script_file = Some(PathBuf::from(path)),
        }
        i = i.saturating_add(1);
    }
    Ok(BcCommand::Repl {
        include_dirs,
        open_modules,
        eval_phrases,
        script_file,
        script_args,
    })
}

/// Parses `olang-debug` / `ocamldebug` flags (`-I <dir>`, `-e <cmds>`, `<target>`).
///
/// # Arguments
/// * `args` - Argument slice.
///
/// # Returns
/// [`BcCommand::Debug`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on missing target or unknown flags.
fn parse_debug_args(args: &[String]) -> OlangResult<BcCommand> {
    let mut include_dirs = Vec::new();
    let mut commands = Vec::new();
    let mut target = None;
    let mut i: usize = 0;
    while let Some(arg) = args.get(i) {
        match arg.as_str() {
            "-I" => {
                let dir = next_arg_val("olang-debug", "-I", args, i)?;
                include_dirs.push(normalize_include_dir(dir));
                i = i.saturating_add(1);
            }
            "-e" => {
                let cmds = next_arg_val("olang-debug", "-e", args, i)?;
                for piece in cmds.split(';') {
                    let t = piece.trim();
                    if !t.is_empty() {
                        commands.push(t.to_owned());
                    }
                }
                i = i.saturating_add(1);
            }
            s if s.starts_with('-') => {
                return Err(OlangError::CliUsage {
                    tool: "olang-debug",
                    message: format!("unknown flag '{s}'"),
                });
            }
            path => target = Some(PathBuf::from(path)),
        }
        i = i.saturating_add(1);
    }
    let Some(target) = target else {
        return Err(OlangError::CliUsage {
            tool: "olang-debug",
            message: String::from("missing target .ocmo/.cmo or .ml file"),
        });
    };
    Ok(BcCommand::Debug {
        target,
        include_dirs,
        commands,
    })
}

/// Fetches `args[idx + 1]` for a value-taking CLI flag.
///
/// # Arguments
/// * `tool` - Tool name for diagnostics.
/// * `flag` - Flag name (`"-I"`, `"-o"`).
/// * `args` - Full argument slice.
/// * `idx` - Index of `flag`.
///
/// # Returns
/// Borrowed flag value string.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `flag` is the last argument.
fn next_arg_val<'a>(
    tool: &'static str,
    flag: &str,
    args: &'a [String],
    idx: usize,
) -> OlangResult<&'a str> {
    args.get(idx.saturating_add(1))
        .map(String::as_str)
        .ok_or_else(|| OlangError::CliUsage {
            tool,
            message: format!("flag '{flag}' requires a value"),
        })
}

/// Standard `ocamlc -config` key-value configuration table.
const OCAML_CONFIG_VARS: &[(&str, &str)] = &[
    ("version", OCAML_STD_VERSION_NUM),
    ("standard_library_default", DEFAULT_STDLIB_WHERE),
    ("standard_library", DEFAULT_STDLIB_WHERE),
    ("ccomp_type", "cc"),
    ("os_type", "Unix"),
    ("ext_obj", ".o"),
    ("ext_asm", ".s"),
    ("ext_lib", ".a"),
    ("ext_dll", ".so"),
    ("ext_exe", ""),
    ("bytecode_runtime", "olangrun"),
    ("architecture", "bytecode"),
    ("model", "default"),
    ("system", "cleanroom"),
];

/// Formats `-config` or `-config-var <key>` output.
///
/// # Arguments
/// * `var_key` - `None` for full `-config` dump, `Some(key)` for `-config-var <key>`.
///
/// # Returns
/// [`BcCliExecution`] with formatted `stdout`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `var_key` is unknown.
fn format_config_output(var_key: Option<&str>) -> OlangResult<BcCliExecution> {
    if let Some(key) = var_key {
        for &(k, v) in OCAML_CONFIG_VARS {
            if k == key {
                return Ok(BcCliExecution {
                    stdout: format!("{v}\n"),
                    stderr: String::new(),
                });
            }
        }
        return Err(OlangError::CliUsage {
            tool: "ocamlc",
            message: format!("unknown config variable '{key}'"),
        });
    }
    let mut stdout = String::new();
    for &(k, v) in OCAML_CONFIG_VARS {
        let _ = writeln!(stdout, "{k}: {v}");
    }
    Ok(BcCliExecution {
        stdout,
        stderr: String::new(),
    })
}

/// Executes a parsed [`BcCommand`] against `fs` without an interactive TTY port.
///
/// # Arguments
/// * `cmd` - Validated [`BcCommand`].
/// * `stdin_fallback` - Script/commands used by `Repl`/`Debug` when no inline `-e` or file is provided.
/// * `fs` - Hexagonal [`FsPort`].
///
/// # Returns
/// [`BcCliExecution`] with `stdout` and `stderr`.
///
/// # Errors
/// Returns [`OlangError`] on compilation, assumption verification, or VM execution failure.
pub fn execute_bc_command(
    cmd: &BcCommand,
    stdin_fallback: &str,
    fs: &dyn FsPort,
) -> OlangResult<BcCliExecution> {
    execute_bc_command_with_tty(cmd, stdin_fallback, None, fs)
}

/// Executes a parsed [`BcCommand`] against `fs` and an optional interactive [`TtyReadlinePort`].
///
/// # Arguments
/// * `cmd` - Validated [`BcCommand`].
/// * `stdin_fallback` - Fallback script/commands when `tty` is `None` or non-empty fallback is supplied.
/// * `tty` - Optional interactive [`TtyReadlinePort`].
/// * `fs` - Hexagonal [`FsPort`].
///
/// # Returns
/// [`BcCliExecution`] with `stdout` and `stderr`.
///
/// # Errors
/// Returns [`OlangError`] on compilation, assumption verification, or VM execution failure.
pub fn execute_bc_command_with_tty(
    cmd: &BcCommand,
    stdin_fallback: &str,
    tty: Option<&mut dyn TtyReadlinePort>,
    fs: &dyn FsPort,
) -> OlangResult<BcCliExecution> {
    match cmd {
        BcCommand::ShowVersion => Ok(BcCliExecution {
            stdout: format!("{OLANG_BC_VERSION}\n"),
            stderr: String::new(),
        }),
        BcCommand::ShowVnum => Ok(BcCliExecution {
            stdout: format!("{OCAML_STD_VERSION_NUM}\n"),
            stderr: String::new(),
        }),
        BcCommand::ShowWhere => Ok(BcCliExecution {
            stdout: format!("{DEFAULT_STDLIB_WHERE}\n"),
            stderr: String::new(),
        }),
        BcCommand::ShowConfig => format_config_output(None),
        BcCommand::ShowConfigVar(key) => format_config_output(Some(key)),
        BcCommand::Compile {
            mode,
            include_dirs,
            output,
            inputs,
            options,
        } => exec_compile(*mode, include_dirs, output.as_deref(), inputs, options, fs),
        BcCommand::Run {
            target,
            include_dirs,
            fuel,
            target_args,
            ..
        } => exec_run(target, include_dirs, *fuel, target_args, fs),
        BcCommand::Repl {
            include_dirs,
            open_modules,
            eval_phrases,
            script_file,
            script_args,
        } => exec_repl(
            (include_dirs, open_modules),
            (eval_phrases, script_file.as_deref(), script_args),
            stdin_fallback,
            tty,
            fs,
        ),
        BcCommand::Debug {
            target,
            include_dirs,
            commands,
        } => exec_debug(target, include_dirs, commands, stdin_fallback, tty, fs),
    }
}

/// Resolves the ordered [`BcSourceInput`] list from `options.explicit_inputs` or raw `inputs`.
///
/// # Arguments
/// * `inputs` - Raw input paths.
/// * `options` - Compiler options.
///
/// # Returns
/// Ordered [`BcSourceInput`] vector.
fn resolved_source_inputs(inputs: &[PathBuf], options: &BcCompileOptions) -> Vec<BcSourceInput> {
    if options.explicit_inputs.len() == inputs.len() {
        options.explicit_inputs.clone()
    } else {
        inputs
            .iter()
            .map(|p| BcSourceInput {
                path: p.clone(),
                explicit_syntax: None,
            })
            .collect()
    }
}

/// Builds a [`SemaConfig`] from `include_dirs`, `options`, and `emit_ocmi_output`.
///
/// # Arguments
/// * `include_dirs` - Visible `-I` directories.
/// * `options` - Extended [`BcCompileOptions`].
/// * `emit_ocmi_output` - Optional `.ocmi`/`.cmi` output path.
///
/// # Returns
/// Configured [`SemaConfig`].
fn build_sema_cfg(
    include_dirs: &[PathBuf],
    options: &BcCompileOptions,
    emit_ocmi_output: Option<PathBuf>,
) -> SemaConfig {
    SemaConfig {
        include_dirs: include_dirs.to_vec(),
        hidden_include_dirs: options.hidden_include_dirs.clone(),
        emit_ocmi_output,
        warning_filters: options.warning_filters,
        alias_deps: options.alias_deps,
        ..SemaConfig::default()
    }
}

/// Loads and preprocesses `.ml` or `.mli` source via [`load_filtered_source_with_cookies`].
///
/// # Arguments
/// * `input` - Input file path.
/// * `syntax` - [`BcInputSyntax`].
/// * `options` - [`BcCompileOptions`] (`-pp`, `-ppx`, `--cookie`).
/// * `fs` - [`FsPort`].
///
/// # Returns
/// Preprocessed UTF-8 OCaml source string.
///
/// # Errors
/// Returns [`OlangError`] on file I/O, `-pp`, `-ppx`, or `[@@deriving ...]` failure.
fn load_compiler_source(
    input: &Path,
    syntax: BcInputSyntax,
    options: &BcCompileOptions,
    fs: &dyn FsPort,
) -> OlangResult<String> {
    let ppx_kind = match syntax {
        BcInputSyntax::Implementation => PpxSyntaxKind::Implementation,
        BcInputSyntax::Interface => PpxSyntaxKind::Interface,
    };
    load_filtered_source_with_cookies(
        input,
        ppx_kind,
        options.pp_cmd.as_deref(),
        &options.ppx_cmds,
        &options.cookies,
        fs,
        &OSProcessRunner,
    )
}

/// Emits `-bin-annot` (`.ocmt` / `.cmt` / `.cmti`) when [`BcBinAnnotMode::EmitBinAnnot`] is enabled.
///
/// # Arguments
/// * `typed` - Elaborated [`olang_sema::TypedModule`].
/// * `source_path` - Source file path.
/// * `base_artifact` - Companion `.ocmo`/`.cmo` or `.ocmi`/`.cmi` output path.
/// * `syntax` - [`BcInputSyntax`].
/// * `options` - [`BcCompileOptions`].
/// * `fs` - [`FsPort`].
///
/// # Errors
/// Returns [`OlangError`] if writing the binary typed artifact fails.
fn maybe_emit_bin_annot(
    typed: &olang_sema::TypedModule,
    source_path: &Path,
    base_artifact: &Path,
    syntax: BcInputSyntax,
    options: &BcCompileOptions,
    fs: &dyn FsPort,
) -> OlangResult<()> {
    if options.bin_annot == BcBinAnnotMode::EmitBinAnnot {
        let ext = options.artifact_style.typed_annot_ext(syntax);
        let annot_path = base_artifact.with_extension(ext);
        let artifact = CompiledTypedArtifact::from_typed_module(typed, source_path);
        fs.write_bytes(&annot_path, &artifact.encode_bytes())?;
    }
    Ok(())
}

/// Implements `olangc` / `ocamlc` compilation (`-c`, `-a`, and executable linking).
///
/// # Arguments
/// * `mode` - [`CompileLinkMode`].
/// * `include_dirs` - `-I` search directories.
/// * `output` - Optional `-o` path.
/// * `inputs` - Ordered input paths.
/// * `options` - Extended [`BcCompileOptions`].
/// * `fs` - [`FsPort`].
///
/// # Returns
/// [`BcCliExecution`] with any emitted compiler warnings on `stderr`.
///
/// # Errors
/// Returns [`OlangError`] on compile, I/O, or assumption mismatch failure.
fn exec_compile(
    mode: CompileLinkMode,
    include_dirs: &[PathBuf],
    output: Option<&Path>,
    inputs: &[PathBuf],
    options: &BcCompileOptions,
    fs: &dyn FsPort,
) -> OlangResult<BcCliExecution> {
    let mut stderr = String::new();
    let resolved_inputs = resolved_source_inputs(inputs, options);
    if mode == CompileLinkMode::CompileOnly {
        for item in &resolved_inputs {
            compile_only_single_input(item, include_dirs, output, options, fs, &mut stderr)?;
        }
        return Ok(BcCliExecution {
            stdout: String::new(),
            stderr,
        });
    }

    let mut units = Vec::new();
    for item in &resolved_inputs {
        load_or_compile_input_units(item, include_dirs, options, fs, &mut stderr, &mut units)?;
    }
    let out_path = output.map_or_else(
        || {
            if mode == CompileLinkMode::ArchiveLibrary {
                PathBuf::from(format!("library.{}", options.artifact_style.archive_ext()))
            } else {
                PathBuf::from("a.out")
            }
        },
        Path::to_path_buf,
    );
    verify_linked_assumptions(&out_path, &units)?;

    let artifact = match mode {
        CompileLinkMode::ArchiveLibrary => BytecodeArtifact::Archive(units),
        CompileLinkMode::Executable | CompileLinkMode::CompileOnly => {
            BytecodeArtifact::Executable(units)
        }
    };
    fs.write_bytes(&out_path, &artifact.encode_bytes())?;
    if mode == CompileLinkMode::Executable {
        fs.set_executable(&out_path)?;
    }
    Ok(BcCliExecution {
        stdout: String::new(),
        stderr,
    })
}

/// Compiles one `-c` input (`.mli` / `-intf` or `.ml` / `-impl`) and emits `.cmi`/`.ocmi`, `.cmo`/`.ocmo`, and optional `-bin-annot`.
///
/// # Arguments
/// * `item` - [`BcSourceInput`].
/// * `include_dirs` - `-I` search directories.
/// * `output` - Optional `-o` path.
/// * `options` - [`BcCompileOptions`].
/// * `fs` - [`FsPort`].
/// * `stderr` - Warning output buffer.
///
/// # Errors
/// Returns [`OlangError`] on compile or filesystem I/O failure.
fn compile_only_single_input(
    item: &BcSourceInput,
    include_dirs: &[PathBuf],
    output: Option<&Path>,
    options: &BcCompileOptions,
    fs: &dyn FsPort,
    stderr: &mut String,
) -> OlangResult<()> {
    let input = item.path.as_path();
    let ext = input.extension().and_then(|e| e.to_str()).unwrap_or("");
    let syntax = item.explicit_syntax.unwrap_or(if ext == "mli" {
        BcInputSyntax::Interface
    } else {
        BcInputSyntax::Implementation
    });
    let cmi_ext = options.artifact_style.interface_ext();
    let obj_ext = options.artifact_style.object_ext();
    let src = load_compiler_source(input, syntax, options, fs)?;
    match syntax {
        BcInputSyntax::Interface => {
            let cmi_out = output.map_or_else(|| input.with_extension(cmi_ext), Path::to_path_buf);
            let cfg = build_sema_cfg(include_dirs, options, Some(cmi_out.clone()));
            let typed =
                check_bc_interface_with_opens(input, &src, &cfg, &options.open_modules, Some(fs))?;
            append_typed_warnings(&typed, stderr);
            let _ = emit_verified_cmi(&typed, input, &cfg, Some(fs))?;
            maybe_emit_bin_annot(&typed, input, &cmi_out, syntax, options, fs)
        }
        BcInputSyntax::Implementation => {
            let obj_out = output.map_or_else(|| input.with_extension(obj_ext), Path::to_path_buf);
            let cmi_out = obj_out.with_extension(cmi_ext);
            let cfg = build_sema_cfg(include_dirs, options, Some(cmi_out));
            let typed = check_bc_implementation_with_opens(
                input,
                &src,
                &cfg,
                &options.open_modules,
                Some(fs),
            )?;
            append_typed_warnings(&typed, stderr);
            let _ = emit_verified_cmi(&typed, input, &cfg, Some(fs))?;
            maybe_emit_bin_annot(&typed, input, &obj_out, syntax, options, fs)?;
            let unit = compile_typed_module_with_opens(&typed, input, &options.open_modules)?;
            fs.write_bytes(&obj_out, &unit.encode_ocmo_bytes())
        }
    }
}

/// Loads `.cmo`/`.ocmo`/`.cma`/`.ocma` units, compiles `.mli` interfaces, or compiles `.ml` sources into `units`.
///
/// # Arguments
/// * `item` - [`BcSourceInput`].
/// * `include_dirs` - `-I` search directories.
/// * `options` - [`BcCompileOptions`].
/// * `fs` - [`FsPort`].
/// * `stderr` - Compiler warning buffer.
/// * `units` - Destination [`BytecodeUnit`] vector.
///
/// # Errors
/// Returns [`OlangError`] on unsupported extension, I/O error, or compilation failure.
fn load_or_compile_input_units(
    item: &BcSourceInput,
    include_dirs: &[PathBuf],
    options: &BcCompileOptions,
    fs: &dyn FsPort,
    stderr: &mut String,
    units: &mut Vec<BytecodeUnit>,
) -> OlangResult<()> {
    let input = item.path.as_path();
    let ext = input.extension().and_then(|e| e.to_str()).unwrap_or("");
    if item.explicit_syntax.is_none() && matches!(ext, "ocmo" | "cmo" | "ocma" | "cma") {
        let bytes = fs.read_bytes(input)?;
        let art = BytecodeArtifact::decode_bytes(input, &bytes)?;
        units.extend(art.into_units());
        return Ok(());
    }
    let syntax = match (item.explicit_syntax, ext) {
        (Some(s), _) => s,
        (None, "mli") => BcInputSyntax::Interface,
        (None, "ml") => BcInputSyntax::Implementation,
        (None, _) => {
            return Err(OlangError::CliUsage {
                tool: "olangc",
                message: format!("unsupported link input '{}'", input.display()),
            });
        }
    };
    let src = load_compiler_source(input, syntax, options, fs)?;
    match syntax {
        BcInputSyntax::Interface => {
            let cmi_out = input.with_extension(options.artifact_style.interface_ext());
            let cfg = build_sema_cfg(include_dirs, options, Some(cmi_out.clone()));
            let typed =
                check_bc_interface_with_opens(input, &src, &cfg, &options.open_modules, Some(fs))?;
            append_typed_warnings(&typed, stderr);
            let _ = emit_verified_cmi(&typed, input, &cfg, Some(fs))?;
            maybe_emit_bin_annot(&typed, input, &cmi_out, syntax, options, fs)
        }
        BcInputSyntax::Implementation => {
            let cfg = build_sema_cfg(include_dirs, options, None);
            let typed = check_bc_implementation_with_opens(
                input,
                &src,
                &cfg,
                &options.open_modules,
                Some(fs),
            )?;
            append_typed_warnings(&typed, stderr);
            maybe_emit_bin_annot(&typed, input, input, syntax, options, fs)?;
            units.push(compile_typed_module_with_opens(
                &typed,
                input,
                &options.open_modules,
            )?);
            Ok(())
        }
    }
}

/// Appends formatted compiler diagnostics from `typed.warnings` onto `stderr`.
///
/// # Arguments
/// * `typed` - Checked [`olang_sema::TypedModule`].
/// * `stderr` - Mutable compiler stderr buffer.
fn append_typed_warnings(typed: &olang_sema::TypedModule, stderr: &mut String) {
    for w in &typed.warnings {
        let _ = writeln!(stderr, "{}", w.format_line());
    }
}

/// Verifies that all cross-unit `(module_name, interface_sha256)` assumptions match across `units`.
///
/// # Arguments
/// * `artifact_path` - Output path for diagnostics.
/// * `units` - Linked [`BytecodeUnit`] sequence.
///
/// # Errors
/// Returns [`OlangError::InconsistentAssumptions`] if an imported unit's signature digest differs.
fn verify_linked_assumptions(artifact_path: &Path, units: &[BytecodeUnit]) -> OlangResult<()> {
    let mut provided: BTreeMap<String, [u8; 32]> = BTreeMap::new();
    for u in units {
        let cmi = CompiledInterface {
            module_name: u.unit_name.clone(),
            canonical_signature: u.canonical_signature.clone(),
        };
        provided.insert(u.unit_name.clone(), cmi.interface_digest());
    }
    for u in units {
        for (dep_mod, expected_digest) in &u.assumptions {
            if let Some(actual_digest) = provided.get(dep_mod)
                && actual_digest != expected_digest
            {
                return Err(OlangError::InconsistentAssumptions {
                    importing_unit: u.unit_name.clone(),
                    interface_name: dep_mod.clone(),
                    digest_mismatch: format!(
                        "expected {}, got {}",
                        format_digest_hex(expected_digest),
                        format_digest_hex(actual_digest)
                    ),
                    artifact_path: artifact_path.to_path_buf(),
                });
            }
        }
    }
    Ok(())
}

/// Implements `olangrun` / `ocamlrun` on either a binary `OLANGBC\x01` artifact or a `.ml` / `#!` source script.
///
/// # Arguments
/// * `target` - Target file path.
/// * `include_dirs` - `-I` search directories.
/// * `fuel` - [`VmStepFuel`] step budget (`Unbounded` by default).
/// * `target_args` - Arguments exposed in `Sys.argv` after `target`.
/// * `fs` - [`FsPort`].
///
/// # Returns
/// [`BcCliExecution`] with captured VM `stdout` and `stderr`.
///
/// # Errors
/// Returns [`OlangError`] on decode, compile, or uncaught exception failure.
fn exec_run(
    target: &Path,
    include_dirs: &[PathBuf],
    fuel: VmStepFuel,
    target_args: &[String],
    fs: &dyn FsPort,
) -> OlangResult<BcCliExecution> {
    let raw_bytes = fs.read_bytes(target)?;
    let units = if is_binary_bytecode(&raw_bytes) {
        BytecodeArtifact::decode_bytes(target, &raw_bytes)?.into_units()
    } else {
        let src = fs.read_to_string(target)?;
        let cfg = SemaConfig {
            include_dirs: include_dirs.to_vec(),
            emit_ocmi_output: None,
            ..SemaConfig::default()
        };
        vec![compile_source_to_unit(target, &src, &cfg, Some(fs))?]
    };

    let mut argv = Vec::with_capacity(target_args.len().saturating_add(1));
    argv.push(target.to_string_lossy().into_owned());
    argv.extend_from_slice(target_args);

    let mut vm = Vm::new()?;
    vm.set_step_fuel(fuel);
    vm.set_argv(argv);
    let _ = vm.eval_units_with_fs(units, fs)?;
    Ok(BcCliExecution {
        stdout: vm.stdout().to_owned(),
        stderr: vm.stderr().to_owned(),
    })
}

/// Checks whether `bytes` contains an `OLANGBC\x01` header (directly or after a `#!` shebang line).
///
/// # Arguments
/// * `bytes` - File contents.
///
/// # Returns
/// `true` if `bytes` is a compiled `OLANGBC\x01` binary artifact.
fn is_binary_bytecode(bytes: &[u8]) -> bool {
    if bytes.starts_with(crate::bytecode::OLANGBC_MAGIC) {
        return true;
    }
    if bytes.starts_with(b"#!")
        && let Some(nl) = bytes.iter().position(|&b| b == b'\n')
    {
        return bytes
            .get(nl.saturating_add(1)..)
            .unwrap_or(&[])
            .starts_with(crate::bytecode::OLANGBC_MAGIC);
    }
    false
}

/// Appends non-empty [`ReplOutcome::Evaluated`] text to `stdout`.
///
/// # Arguments
/// * `outcome` - Toplevel evaluation outcome.
/// * `stdout` - Output accumulator.
fn append_repl_outcome(outcome: ReplOutcome, stdout: &mut String) {
    if let ReplOutcome::Evaluated(out) = outcome
        && !out.is_empty()
    {
        let _ = writeln!(stdout, "{out}");
    }
}

/// Runs an interactive REPL loop over `tty` (`"# "` and `"  "` prompts).
///
/// Records non-empty phrases in `tty` history and reports phrase errors without terminating the session.
///
/// # Arguments
/// * `session` - Mutable [`ReplSession`].
/// * `tty` - Interactive [`TtyReadlinePort`].
/// * `fs` - Hexagonal [`FsPort`].
///
/// # Returns
/// [`BcCliExecution`] containing accumulated `stdout` and non-fatal error lines on `stderr`.
///
/// # Errors
/// Returns [`OlangError`] only if underlying [`TtyReadlinePort`] stream I/O fails.
pub fn run_interactive_repl_tty(
    session: &mut ReplSession,
    tty: &mut dyn TtyReadlinePort,
    fs: &dyn FsPort,
) -> OlangResult<BcCliExecution> {
    let mut stdout = String::new();
    let mut stderr = String::new();
    loop {
        match read_interactive_phrase(tty, "# ", "  ")? {
            PhraseReadOutcome::EndOfInput => break,
            PhraseReadOutcome::Phrase(phrase) => {
                tty.add_history(phrase.trim());
                match session.eval_script(&phrase, fs) {
                    Ok(ReplOutcome::Quit) => break,
                    Ok(outcome @ ReplOutcome::Evaluated(_)) => {
                        append_repl_outcome(outcome, &mut stdout);
                    }
                    Err(err) => {
                        let _ = writeln!(stderr, "Error: {err}");
                    }
                }
            }
        }
    }
    Ok(BcCliExecution { stdout, stderr })
}

/// Runs an interactive `olang-debug` / `ocamldebug` loop over `tty` (`"(odb) "` prompt).
///
/// Records commands in `tty` history and catches invalid command errors without crashing the session.
///
/// # Arguments
/// * `dbg` - Mutable [`TimeTravelDebugger`].
/// * `tty` - Interactive [`TtyReadlinePort`].
///
/// # Returns
/// [`BcCliExecution`] containing debugger command `stdout` and recoverable command errors on `stderr`.
///
/// # Errors
/// Returns [`OlangError`] only if underlying [`TtyReadlinePort`] stream I/O fails.
pub fn run_interactive_debug_tty(
    dbg: &mut TimeTravelDebugger,
    tty: &mut dyn TtyReadlinePort,
) -> OlangResult<BcCliExecution> {
    let mut stdout = String::new();
    let mut stderr = String::new();
    loop {
        match tty.read_line("(odb) ")? {
            ReadlineOutcome::EndOfInput => break,
            ReadlineOutcome::Line(line) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                tty.add_history(trimmed);
                match dbg.execute_command(trimmed) {
                    Ok(DebugCommandOutcome::Quit) => break,
                    Ok(DebugCommandOutcome::Output(out)) => {
                        if !out.is_empty() {
                            let _ = writeln!(stdout, "{out}");
                        }
                    }
                    Err(err) => {
                        let _ = writeln!(stderr, "Error: {err}");
                    }
                }
            }
        }
    }
    Ok(BcCliExecution { stdout, stderr })
}

/// Implements `olang-repl` / `ocaml` execution over `-e` phrases, an optional script file, fallback text, or interactive `tty`.
///
/// # Arguments
/// * `search_cfg` - Pair `(include_dirs, open_modules)`.
/// * `inputs` - Triple `(eval_phrases, script_file, script_args)`.
/// * `stdin_fallback` - Fallback toplevel input when neither `-e` nor `script_file` is supplied.
/// * `tty` - Optional interactive [`TtyReadlinePort`].
/// * `fs` - [`FsPort`].
///
/// # Returns
/// [`BcCliExecution`].
///
/// # Errors
/// Returns [`OlangError`] on phrase evaluation errors in batch mode or TTY I/O failure.
fn exec_repl(
    search_cfg: (&[PathBuf], &[String]),
    inputs: (&[String], Option<&Path>, &[String]),
    stdin_fallback: &str,
    tty: Option<&mut dyn TtyReadlinePort>,
    fs: &dyn FsPort,
) -> OlangResult<BcCliExecution> {
    let (include_dirs, open_modules) = search_cfg;
    let (eval_phrases, script_file, script_args) = inputs;
    let mut session = ReplSession::new()?;
    for dir in include_dirs {
        session.add_include_dir(dir.clone());
    }
    for mname in open_modules {
        session.add_open_module(mname, fs)?;
    }
    if let Some(spath) = script_file {
        let mut argv = Vec::with_capacity(script_args.len().saturating_add(1));
        argv.push(spath.to_string_lossy().into_owned());
        argv.extend_from_slice(script_args);
        session.set_argv(argv);
    }

    if eval_phrases.is_empty()
        && script_file.is_none()
        && stdin_fallback.trim().is_empty()
        && let Some(tty_port) = tty
    {
        return run_interactive_repl_tty(&mut session, tty_port, fs);
    }

    let mut stdout = String::new();
    for phrase in eval_phrases {
        append_repl_outcome(session.eval_script(phrase, fs)?, &mut stdout);
    }
    if let Some(spath) = script_file {
        let src = fs.read_to_string(spath)?;
        append_repl_outcome(session.eval_script(&src, fs)?, &mut stdout);
    } else if eval_phrases.is_empty() && !stdin_fallback.trim().is_empty() {
        append_repl_outcome(session.eval_script(stdin_fallback, fs)?, &mut stdout);
    }
    Ok(BcCliExecution {
        stdout,
        stderr: String::new(),
    })
}

/// Implements `olang-debug` / `ocamldebug` scripted or interactive time-travel debugging.
///
/// # Arguments
/// * `target` - Bytecode or `.ml` path.
/// * `include_dirs` - `-I` search directories.
/// * `commands` - `-e` debugger commands.
/// * `stdin_fallback` - Fallback debugger commands separated by newlines.
/// * `tty` - Optional interactive [`TtyReadlinePort`].
/// * `fs` - [`FsPort`].
///
/// # Returns
/// [`BcCliExecution`].
///
/// # Errors
/// Returns [`OlangError`] on load, compile, invalid batch command, or TTY I/O failure.
fn exec_debug(
    target: &Path,
    include_dirs: &[PathBuf],
    commands: &[String],
    stdin_fallback: &str,
    tty: Option<&mut dyn TtyReadlinePort>,
    fs: &dyn FsPort,
) -> OlangResult<BcCliExecution> {
    let raw_bytes = fs.read_bytes(target)?;
    let units = if is_binary_bytecode(&raw_bytes) {
        BytecodeArtifact::decode_bytes(target, &raw_bytes)?.into_units()
    } else {
        let src = fs.read_to_string(target)?;
        let cfg = SemaConfig {
            include_dirs: include_dirs.to_vec(),
            emit_ocmi_output: None,
            ..SemaConfig::default()
        };
        vec![compile_source_to_unit(target, &src, &cfg, Some(fs))?]
    };
    let mut dbg = TimeTravelDebugger::new(units)?;
    if commands.is_empty()
        && stdin_fallback.trim().is_empty()
        && let Some(tty_port) = tty
    {
        return run_interactive_debug_tty(&mut dbg, tty_port);
    }

    let mut stdout = String::new();
    let effective_cmds: Vec<String> = if commands.is_empty() {
        stdin_fallback
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect()
    } else {
        commands.to_vec()
    };
    for cmd_line in effective_cmds {
        match dbg.execute_command(&cmd_line)? {
            DebugCommandOutcome::Quit => break,
            DebugCommandOutcome::Output(out) => {
                if !out.is_empty() {
                    let _ = writeln!(stdout, "{out}");
                }
            }
        }
    }
    Ok(BcCliExecution {
        stdout,
        stderr: String::new(),
    })
}
