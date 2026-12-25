// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Command-line parser and option types for `olangc`, `olangrun`, `olang-repl`, and `olang-debug`.
//!
//! Supports `argv[0]` binary-alias dispatch (`ocamlc`, `ocamlc.byte`, `ocamlc.opt`, `ocamlrun`,
//! `ocamlrun.opt`, `ocaml`, `ocamldebug`), full `ocamlc` flag parity (`-c`, `-a`, `-I`, `-H`, `-o`,
//! `-g`, `-w`, `-warn-error`, `-open`, `-no-alias-deps`, `-bin-annot`, `-linkall`, `-pp`, `-ppx`,
//! `--cookie`, `-impl`, `-intf`, `-custom`, `-dllib`, `-dllpath`, `-config`, `-config-var`,
//! `-where`, `-vnum`), and interactive [`olang_ports::tty::TtyReadlinePort`] execution loops.

/// Command execution engine for compilation, linking, VM runs, REPL, and debugger sessions.
mod runner;

use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult, warnings::WarningFilterSet};
use olang_ports::{fs::FsPort, tty::TtyReadlinePort};
use olang_sema::SemaAliasDepsMode;

use crate::vm::VmStepFuel;

pub use runner::{
    execute_bc_command, execute_bc_command_with_tty, run_interactive_debug_tty,
    run_interactive_repl_tty,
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

/// Parses raw process `std::env::args()` and executes against `fs` and an optional [`TtyReadlinePort`].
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
