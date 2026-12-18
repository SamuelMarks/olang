// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Command-line driver for `olang-tools` (`lex`, `yacc`, `dep`, `objinfo`, `fmt`, `doc`, and `lsp`).
//!
//! Supports both `argv[0]` binary-alias dispatch (`olang-lex`, `olang-yacc`, `olang-dep`,
//! `olang-objinfo`, `olang-fmt`, `olang-doc`, `olang-lsp`) and unified `olang-tools <subcommand>`
//! execution over hexagonal [`olang_ports::fs::FsPort`] and `BufRead` / `Write` stream ports.

use std::fmt::Write as _;
use std::io::{BufRead, Cursor, Write};
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;

use crate::{
    dep_tool::{
        DepAliasDepsPolicy, DepAllMode, DepAsMapMode, DepConfig, DepFileKind, DepLineStyle,
        DepOutputMode, DepSharedMode, DepSlashStyle, DepTargetFilter, analyze_dependencies,
    },
    doc_gen::{DocFormat, generate_docs_for_source},
    fmt_tool::{
        FmtGrammarKind, FmtMode, FmtOptions, FmtOutsideProjectPolicy, FmtProfile,
        execute_fmt_with_options,
    },
    lex_gen::compile_mll_to_ocaml,
    lsp::{ContentLengthTransport, LspServer},
    objinfo::{ObjInfoSummary, inspect_artifact_file, summarize_artifact_file},
    yacc_gen::compile_mly_grammar,
};

/// Package version banner printed by `--version`.
pub const OLANG_TOOLS_VERSION: &str = "olang-tools 0.0.2 (OCaml 5.5.2 clean-room platform tools)";

/// Whether `olang-yacc` should also write the `<base>.output` state/conflict report (`-v`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum YaccReportMode {
    /// Emit only `<base>.ml` and `<base>.mli`.
    #[default]
    Quiet,
    /// Also emit `<base>.output` (`-v`).
    EmitOutputReport,
}

/// Output representation for `olang-objinfo`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ObjInfoOutputFormat {
    /// Human-readable `olang-objinfo` text report.
    #[default]
    Human,
    /// Pretty-printed JSON array of [`ObjInfoSummary`] records (`--json`).
    Json,
}

/// Parsed command for the `olang-tools` suite.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolsCommand {
    /// Print `--version` banner.
    ShowVersion,
    /// `olang-lex`: compile an `.mll` lexer specification into `.ml`.
    Lex {
        /// Input `.mll` path.
        input: PathBuf,
        /// Optional `-o <out.ml>` destination (defaults to `<input_stem>.ml`).
        output: Option<PathBuf>,
    },
    /// `olang-yacc`: compile an `.mly` grammar specification into `.ml` + `.mli` (+ `.output`).
    Yacc {
        /// Input `.mly` path.
        input: PathBuf,
        /// Optional `-b <prefix>` output stem prefix.
        base_prefix: Option<PathBuf>,
        /// Whether `-v` was passed to emit `<base>.output`.
        report_mode: YaccReportMode,
    },
    /// `olang-dep`: run AST-scoped OCaml dependency analysis.
    Dep {
        /// Analyzer options (`-modules`, `-sort`, `-native`, `-bytecode`, `-one-line`, `-I`, `-open`).
        config: DepConfig,
        /// Input `.ml` / `.mli` files.
        files: Vec<PathBuf>,
    },
    /// `olang-objinfo`: inspect `.ocmi`, `.ocmx`, `.ocmo`, `.ocma`, and `.cmxa` artifacts.
    ObjInfo {
        /// Human text vs `--json` output.
        format: ObjInfoOutputFormat,
        /// Artifact paths to inspect.
        files: Vec<PathBuf>,
    },
    /// `olang-fmt`: format or check OCaml `.ml` / `.mli` source files.
    Fmt {
        /// Strongly typed formatter configuration (`--write`/`--inplace`/`-i`, `--check`, `--margin`, `--name`, `--impl`, `--intf`, `--profile`).
        options: FmtOptions,
        /// Input source files (empty reads `stdin` in `EmitStdout` mode).
        files: Vec<PathBuf>,
    },
    /// `olang-doc`: render Markdown or HTML5 API reference documentation from `.mli` / `.ml`.
    Doc {
        /// `Markdown` (`--markdown`) or `Html` (`--html`).
        format: DocFormat,
        /// Optional `-o <file_or_dir>` output path.
        output: Option<PathBuf>,
        /// Input `.mli` / `.ml` source files.
        files: Vec<PathBuf>,
    },
    /// `olang-lsp`: run the `Content-Length`-framed `JSON-RPC 2.0` language server.
    Lsp {
        /// Ordered `-I <dir>` search directories for `.ocmi` interfaces.
        include_dirs: Vec<PathBuf>,
    },
}

/// Captured `stdout` and `stderr` text produced by [`execute_tools_command`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolsCliExecution {
    /// Captured standard output text.
    pub stdout: String,
    /// Captured standard error text.
    pub stderr: String,
}

/// Resolved tool persona from `argv[0]` or the first subcommand argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ToolPersona {
    /// `olang-lex` lexer generator.
    Lex,
    /// `olang-yacc` LALR(1) parser generator.
    Yacc,
    /// `olang-dep` dependency analyzer.
    Dep,
    /// `olang-objinfo` artifact inspector.
    ObjInfo,
    /// `olang-fmt` source formatter.
    Fmt,
    /// `olang-doc` documentation generator.
    Doc,
    /// `olang-lsp` language server.
    Lsp,
}

/// Parses raw process `argv` and executes the selected tool using in-memory `stdin_bytes`.
///
/// Any framed `olang-lsp` responses written to the output stream are appended to
/// [`ToolsCliExecution::stdout`].
///
/// # Arguments
/// * `env_args` - Full argument slice including `argv[0]`.
/// * `stdin_bytes` - Simulated standard input bytes (used by `fmt` stdin mode and `lsp`).
/// * `fs` - Hexagonal [`FsPort`].
///
/// # Returns
/// [`ToolsCliExecution`] containing captured `stdout` and `stderr`.
///
/// # Errors
/// Returns [`OlangError`] on invalid CLI usage, tool generation failure, or I/O error.
pub fn execute_tools_from_env_args(
    env_args: &[String],
    stdin_bytes: &[u8],
    fs: &dyn FsPort,
) -> OlangResult<ToolsCliExecution> {
    let mut reader = Cursor::new(stdin_bytes);
    let mut lsp_out: Vec<u8> = Vec::new();
    let mut exec = execute_tools_from_env_args_with_stdio(env_args, &mut reader, &mut lsp_out, fs)?;
    if !lsp_out.is_empty() {
        exec.stdout.push_str(&String::from_utf8_lossy(&lsp_out));
    }
    Ok(exec)
}

/// Parses raw process `argv` and executes against explicit `BufRead` / `Write` stdio ports and `fs`.
///
/// # Arguments
/// * `env_args` - Full argument slice including `argv[0]`.
/// * `stdin_reader` - Buffered input stream for `olang-fmt` stdin fallback and `olang-lsp`.
/// * `lsp_writer` - Output byte stream receiving live framed `olang-lsp` responses.
/// * `fs` - Hexagonal [`FsPort`].
///
/// # Returns
/// [`ToolsCliExecution`] containing buffered `stdout` and `stderr`.
///
/// # Errors
/// Returns [`OlangError`] on invalid CLI usage, generation failure, or I/O error.
pub fn execute_tools_from_env_args_with_stdio(
    env_args: &[String],
    stdin_reader: &mut dyn BufRead,
    lsp_writer: &mut dyn Write,
    fs: &dyn FsPort,
) -> OlangResult<ToolsCliExecution> {
    let cmd = parse_tools_env_args(env_args)?;
    execute_tools_command(cmd, stdin_reader, lsp_writer, fs)
}

/// Parses `env_args` (`argv[0]` + CLI flags) into a strongly typed [`ToolsCommand`].
///
/// # Arguments
/// * `env_args` - Full process argument slice.
///
/// # Returns
/// Validated [`ToolsCommand`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on unknown subcommands, unknown flags, or missing arguments.
pub fn parse_tools_env_args(env_args: &[String]) -> OlangResult<ToolsCommand> {
    let argv0 = env_args.first().map_or("olang-tools", String::as_str);
    let tail = env_args.get(1..).unwrap_or(&[]);
    if tail
        .first()
        .is_some_and(|a| a == "--version" || a == "-version")
    {
        return Ok(ToolsCommand::ShowVersion);
    }
    if let Some(persona) = persona_from_argv0(argv0) {
        return parse_persona_args(persona, tail);
    }
    let Some(sub) = tail.first().map(String::as_str) else {
        return Err(cli_err(
            "olang-tools",
            "expected subcommand: lex, yacc, dep, objinfo, fmt, doc, lsp, or --version",
        ));
    };
    let rest = tail.get(1..).unwrap_or(&[]);
    let persona = match sub {
        "lex" | "olang-lex" => ToolPersona::Lex,
        "yacc" | "olang-yacc" => ToolPersona::Yacc,
        "dep" | "olang-dep" => ToolPersona::Dep,
        "objinfo" | "olang-objinfo" => ToolPersona::ObjInfo,
        "fmt" | "olang-fmt" => ToolPersona::Fmt,
        "doc" | "olang-doc" => ToolPersona::Doc,
        "lsp" | "olang-lsp" => ToolPersona::Lsp,
        _ => {
            return Err(cli_err(
                "olang-tools",
                format!("unknown subcommand '{sub}'"),
            ));
        }
    };
    parse_persona_args(persona, rest)
}

/// Resolves an `argv[0]` binary path stem to an alias [`ToolPersona`], if any.
///
/// # Arguments
/// * `argv0` - Process `argv[0]` string.
///
/// # Returns
/// `Some(ToolPersona)` for alias binaries (`olang-lex`, `olang-lsp`, ...), `None` for `olang-tools`.
fn persona_from_argv0(argv0: &str) -> Option<ToolPersona> {
    let stem = Path::new(argv0)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(argv0);
    match stem {
        "olang-lex" | "ocamllex" => Some(ToolPersona::Lex),
        "olang-yacc" | "ocamlyacc" => Some(ToolPersona::Yacc),
        "olang-dep" | "ocamldep" => Some(ToolPersona::Dep),
        "olang-objinfo" | "ocamlobjinfo" => Some(ToolPersona::ObjInfo),
        "olang-fmt" | "ocamlformat" => Some(ToolPersona::Fmt),
        "olang-doc" | "ocamldoc" => Some(ToolPersona::Doc),
        "olang-lsp" | "ocamllsp" => Some(ToolPersona::Lsp),
        _ => None,
    }
}

/// Dispatches flag parsing for a resolved [`ToolPersona`].
///
/// # Arguments
/// * `persona` - Selected tool persona.
/// * `args` - Arguments following the binary or subcommand name.
///
/// # Returns
/// Parsed [`ToolsCommand`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on invalid flags or missing required inputs.
fn parse_persona_args(persona: ToolPersona, args: &[String]) -> OlangResult<ToolsCommand> {
    if args
        .first()
        .is_some_and(|a| a == "--version" || a == "-version")
    {
        return Ok(ToolsCommand::ShowVersion);
    }
    match persona {
        ToolPersona::Lex => parse_lex_args(args),
        ToolPersona::Yacc => parse_yacc_args(args),
        ToolPersona::Dep => parse_dep_args(args),
        ToolPersona::ObjInfo => parse_objinfo_args(args),
        ToolPersona::Fmt => parse_fmt_args(args),
        ToolPersona::Doc => parse_doc_args(args),
        ToolPersona::Lsp => parse_lsp_args(args),
    }
}

/// Parses `olang-lex [-q] [-o <out.ml>] <input.mll>`.
///
/// # Arguments
/// * `args` - Argument slice.
///
/// # Returns
/// [`ToolsCommand::Lex`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on unknown flags or missing `.mll` input.
fn parse_lex_args(args: &[String]) -> OlangResult<ToolsCommand> {
    let mut output: Option<PathBuf> = None;
    let mut input: Option<PathBuf> = None;
    let mut i = 0_usize;
    while let Some(arg) = args.get(i) {
        if arg == "-o" {
            let val = next_flag_val("olang-lex", args, i, "-o")?;
            output = Some(PathBuf::from(val));
            i = i.saturating_add(2);
        } else if arg == "-q" {
            i = i.saturating_add(1);
        } else if arg.starts_with('-') {
            return Err(cli_err("olang-lex", format!("unknown flag '{arg}'")));
        } else if input.is_none() {
            input = Some(PathBuf::from(arg));
            i = i.saturating_add(1);
        } else {
            return Err(cli_err("olang-lex", "expected exactly one .mll input file"));
        }
    }
    let Some(input) = input else {
        return Err(cli_err("olang-lex", "missing <input.mll> path"));
    };
    Ok(ToolsCommand::Lex { input, output })
}

/// Parses `olang-yacc [-v] [-q] [-b <prefix>] <input.mly>`.
///
/// # Arguments
/// * `args` - Argument slice.
///
/// # Returns
/// [`ToolsCommand::Yacc`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on unknown flags or missing `.mly` input.
fn parse_yacc_args(args: &[String]) -> OlangResult<ToolsCommand> {
    let mut base_prefix: Option<PathBuf> = None;
    let mut report_mode = YaccReportMode::Quiet;
    let mut input: Option<PathBuf> = None;
    let mut i = 0_usize;
    while let Some(arg) = args.get(i) {
        if arg == "-b" {
            let val = next_flag_val("olang-yacc", args, i, "-b")?;
            base_prefix = Some(PathBuf::from(val));
            i = i.saturating_add(2);
        } else if arg == "-v" {
            report_mode = YaccReportMode::EmitOutputReport;
            i = i.saturating_add(1);
        } else if arg == "-q" {
            i = i.saturating_add(1);
        } else if arg.starts_with('-') {
            return Err(cli_err("olang-yacc", format!("unknown flag '{arg}'")));
        } else if input.is_none() {
            input = Some(PathBuf::from(arg));
            i = i.saturating_add(1);
        } else {
            return Err(cli_err(
                "olang-yacc",
                "expected exactly one .mly input file",
            ));
        }
    }
    let Some(input) = input else {
        return Err(cli_err("olang-yacc", "missing <input.mly> path"));
    };
    Ok(ToolsCommand::Yacc {
        input,
        base_prefix,
        report_mode,
    })
}

/// Mutable accumulator used while parsing `olang-dep` command-line arguments.
struct DepParseState {
    /// Analyzer configuration accumulator.
    config: DepConfig,
    /// Bytecode/native Makefile target filter.
    targets: DepTargetFilter,
    /// Multi-line vs single-line Makefile wrapping policy.
    line_style: DepLineStyle,
    /// Explicit `-modules` or `-sort` override mode.
    explicit_mode: Option<DepOutputMode>,
    /// Ordered input source files.
    files: Vec<PathBuf>,
}

/// Parses `olang-dep` command-line flags and input source files.
///
/// Supports `-modules`, `-sort`, `-native`, `-bytecode`, `-all`, `-shared`, `-one-line`, `-slash`,
/// `-as-map`, `-map`, `-no-alias-deps`, `-pp`, `-ppx`, `-impl`, `-intf`, `-intf-suffix`, `-I`, `-H`, and `-open`.
///
/// # Arguments
/// * `args` - Argument slice.
///
/// # Returns
/// [`ToolsCommand::Dep`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on unknown flags or empty input file list.
fn parse_dep_args(args: &[String]) -> OlangResult<ToolsCommand> {
    let mut st = DepParseState {
        config: DepConfig::default(),
        targets: DepTargetFilter::Both,
        line_style: DepLineStyle::MultiLine,
        explicit_mode: None,
        files: Vec::new(),
    };
    let mut i = 0_usize;
    while i < args.len() {
        let step = apply_dep_flag(&mut st, args, i)?;
        i = i.saturating_add(step);
    }
    if st.files.is_empty() {
        return Err(cli_err(
            "olang-dep",
            "expected at least one .ml or .mli input file",
        ));
    }
    st.config.mode = st.explicit_mode.unwrap_or(DepOutputMode::Makefile {
        targets: st.targets,
        line_style: st.line_style,
    });
    Ok(ToolsCommand::Dep {
        config: st.config,
        files: st.files,
    })
}

/// Applies one `olang-dep` CLI argument at `idx`, returning the number of consumed arguments (`1` or `2`).
///
/// # Arguments
/// * `st` - Mutable [`DepParseState`].
/// * `args` - Full argument slice.
/// * `idx` - Current index in `args`.
///
/// # Returns
/// Count of arguments consumed (`1` or `2`).
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on unknown flags or missing flag arguments.
fn apply_dep_flag(st: &mut DepParseState, args: &[String], idx: usize) -> OlangResult<usize> {
    let arg = args.get(idx).map_or("", String::as_str);
    match arg {
        "-modules" => st.explicit_mode = Some(DepOutputMode::Modules),
        "-sort" => st.explicit_mode = Some(DepOutputMode::TopologicalSort),
        "-native" => st.targets = DepTargetFilter::NativeOnly,
        "-bytecode" => st.targets = DepTargetFilter::BytecodeOnly,
        "-one-line" => st.line_style = DepLineStyle::OneLine,
        "-all" => st.config.all_mode = DepAllMode::AllDependencies,
        "-as-map" => st.config.as_map_mode = DepAsMapMode::AsMap,
        "-no-alias-deps" => st.config.alias_deps = DepAliasDepsPolicy::NoAliasDeps,
        "-slash" => st.config.slash_style = DepSlashStyle::ForwardSlash,
        "-shared" => st.config.shared_mode = DepSharedMode::SharedPlugin,
        "-I" | "-H" | "-open" | "-map" | "-pp" | "-ppx" | "-impl" | "-intf" | "-intf-suffix" => {
            apply_dep_valued_flag(st, arg, next_flag_val("olang-dep", args, idx, arg)?);
            return Ok(2);
        }
        _ if arg.starts_with('-') => {
            return Err(cli_err("olang-dep", format!("unknown flag '{arg}'")));
        }
        _ => st.files.push(PathBuf::from(arg)),
    }
    Ok(1)
}

/// Records a two-token `olang-dep` flag (`flag` followed by `val`) into `st`.
///
/// # Arguments
/// * `st` - Mutable [`DepParseState`].
/// * `flag` - Validated two-argument flag name.
/// * `val` - Argument string following `flag`.
fn apply_dep_valued_flag(st: &mut DepParseState, flag: &str, val: &str) {
    match flag {
        "-I" => st.config.include_dirs.push(PathBuf::from(val)),
        "-H" => st.config.hidden_include_dirs.push(PathBuf::from(val)),
        "-open" => st.config.implicit_opens.push(val.to_owned()),
        "-map" => st.config.map_files.push(PathBuf::from(val)),
        "-pp" => st.config.pp_command = Some(val.to_owned()),
        "-ppx" => st.config.ppx_commands.push(val.to_owned()),
        "-impl" => {
            let p = PathBuf::from(val);
            st.config
                .file_kind_overrides
                .insert(p.clone(), DepFileKind::Implementation);
            st.files.push(p);
        }
        "-intf" => {
            let p = PathBuf::from(val);
            st.config
                .file_kind_overrides
                .insert(p.clone(), DepFileKind::Interface);
            st.files.push(p);
        }
        _ => st.config.intf_suffix = Some(val.to_owned()),
    }
}

/// Parses `olang-objinfo [--json] <artifacts...>`.
///
/// # Arguments
/// * `args` - Argument slice.
///
/// # Returns
/// [`ToolsCommand::ObjInfo`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on unknown flags or missing artifact paths.
fn parse_objinfo_args(args: &[String]) -> OlangResult<ToolsCommand> {
    let mut format = ObjInfoOutputFormat::Human;
    let mut files = Vec::new();
    for arg in args {
        if arg == "--json" {
            format = ObjInfoOutputFormat::Json;
        } else if arg.starts_with('-') {
            return Err(cli_err("olang-objinfo", format!("unknown flag '{arg}'")));
        } else {
            files.push(PathBuf::from(arg));
        }
    }
    if files.is_empty() {
        return Err(cli_err(
            "olang-objinfo",
            "expected at least one artifact file (.ocmi, .ocmx, .ocmo, .ocma, .cmxa)",
        ));
    }
    Ok(ToolsCommand::ObjInfo { format, files })
}

/// Parses `olang-fmt` flags (`--check`, `--write` / `--inplace` / `-i`, `--margin` / `-m`, `--name`, `--impl`, `--intf`, `--profile`, `--enable-outside-detected-project`) and files.
///
/// # Arguments
/// * `args` - Argument slice.
///
/// # Returns
/// [`ToolsCommand::Fmt`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on conflicting, malformed, or unknown flags.
fn parse_fmt_args(args: &[String]) -> OlangResult<ToolsCommand> {
    let mut options = FmtOptions::default();
    let mut files = Vec::new();
    let mut i = 0_usize;
    while let Some(arg) = args.get(i) {
        let step = apply_fmt_flag(&mut options, &mut files, arg, args, i)?;
        i = i.saturating_add(step);
    }
    let _ = options.to_style_config()?;
    Ok(ToolsCommand::Fmt { options, files })
}

/// Applies one `olang-fmt` CLI argument at `idx`, returning the number of consumed tokens (`1` or `2`).
///
/// # Arguments
/// * `options` - Mutable [`FmtOptions`].
/// * `files` - Mutable input file list.
/// * `arg` - Current argument string.
/// * `args` - Full argument slice.
/// * `idx` - Index of `arg` in `args`.
///
/// # Returns
/// Count of consumed arguments (`1` or `2`).
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on conflicting, invalid, or unknown flags.
fn apply_fmt_flag(
    options: &mut FmtOptions,
    files: &mut Vec<PathBuf>,
    arg: &str,
    args: &[String],
    idx: usize,
) -> OlangResult<usize> {
    match arg {
        "--check" => {
            if options.mode == FmtMode::WriteInPlace {
                return Err(cli_err("olang-fmt", "cannot combine --check and --write"));
            }
            options.mode = FmtMode::CheckFormatted;
        }
        "--write" | "--inplace" | "-i" => {
            if options.mode == FmtMode::CheckFormatted {
                return Err(cli_err("olang-fmt", "cannot combine --check and --write"));
            }
            options.mode = FmtMode::WriteInPlace;
        }
        "--impl" => {
            if options.grammar == FmtGrammarKind::ForceInterface {
                return Err(cli_err("olang-fmt", "cannot combine --impl and --intf"));
            }
            options.grammar = FmtGrammarKind::ForceImplementation;
        }
        "--intf" => {
            if options.grammar == FmtGrammarKind::ForceImplementation {
                return Err(cli_err("olang-fmt", "cannot combine --impl and --intf"));
            }
            options.grammar = FmtGrammarKind::ForceInterface;
        }
        "--enable-outside-detected-project" => {
            options.outside_project = FmtOutsideProjectPolicy::EnabledOutsideProject;
        }
        "--margin" | "-m" => {
            let val = next_flag_val("olang-fmt", args, idx, arg)?;
            options.margin = Some(parse_fmt_margin_str(val)?);
            return Ok(2);
        }
        "--name" => {
            let val = next_flag_val("olang-fmt", args, idx, arg)?;
            options.logical_name = Some(PathBuf::from(val));
            return Ok(2);
        }
        "--profile" => {
            let val = next_flag_val("olang-fmt", args, idx, arg)?;
            options.profile = FmtProfile::parse_name(val)?;
            return Ok(2);
        }
        _ => apply_fmt_eq_or_file(options, files, arg)?,
    }
    Ok(1)
}

/// Parses `--margin=<N>`, `--name=<path>`, `--profile=<name>`, or a positional source file for `olang-fmt`.
///
/// # Arguments
/// * `options` - Mutable [`FmtOptions`].
/// * `files` - Mutable input file list.
/// * `arg` - Current argument string.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on unknown flags or invalid `--margin=` / `--profile=` values.
fn apply_fmt_eq_or_file(
    options: &mut FmtOptions,
    files: &mut Vec<PathBuf>,
    arg: &str,
) -> OlangResult<()> {
    if let Some(val) = arg.strip_prefix("--margin=") {
        options.margin = Some(parse_fmt_margin_str(val)?);
    } else if let Some(val) = arg.strip_prefix("--name=") {
        if val.is_empty() {
            return Err(cli_err(
                "olang-fmt",
                "--name=<path> requires a non-empty path",
            ));
        }
        options.logical_name = Some(PathBuf::from(val));
    } else if let Some(val) = arg.strip_prefix("--profile=") {
        options.profile = FmtProfile::parse_name(val)?;
    } else if arg.starts_with('-') {
        return Err(cli_err("olang-fmt", format!("unknown flag '{arg}'")));
    } else {
        files.push(PathBuf::from(arg));
    }
    Ok(())
}

/// Parses an integer `--margin` string into `usize`.
///
/// # Arguments
/// * `raw` - Raw numeric string.
///
/// # Returns
/// Parsed `usize` column width.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `raw` is not a valid non-negative integer.
fn parse_fmt_margin_str(raw: &str) -> OlangResult<usize> {
    raw.parse::<usize>()
        .map_err(|_| cli_err("olang-fmt", format!("invalid --margin integer '{raw}'")))
}

/// Parses `olang-doc [--html | --markdown] [-o <path>] <files...>`.
///
/// # Arguments
/// * `args` - Argument slice.
///
/// # Returns
/// [`ToolsCommand::Doc`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on unknown flags or missing input files.
fn parse_doc_args(args: &[String]) -> OlangResult<ToolsCommand> {
    let mut format = DocFormat::Markdown;
    let mut output: Option<PathBuf> = None;
    let mut files = Vec::new();
    let mut i = 0_usize;
    while let Some(arg) = args.get(i) {
        if arg == "--html" {
            format = DocFormat::Html;
            i = i.saturating_add(1);
        } else if arg == "--markdown" || arg == "--md" {
            format = DocFormat::Markdown;
            i = i.saturating_add(1);
        } else if arg == "-o" {
            let out = next_flag_val("olang-doc", args, i, "-o")?;
            output = Some(PathBuf::from(out));
            i = i.saturating_add(2);
        } else if arg.starts_with('-') {
            return Err(cli_err("olang-doc", format!("unknown flag '{arg}'")));
        } else {
            files.push(PathBuf::from(arg));
            i = i.saturating_add(1);
        }
    }
    if files.is_empty() {
        return Err(cli_err(
            "olang-doc",
            "expected at least one .mli or .ml source file",
        ));
    }
    Ok(ToolsCommand::Doc {
        format,
        output,
        files,
    })
}

/// Parses `olang-lsp [--stdio] [-I <dir>...]`.
///
/// # Arguments
/// * `args` - Argument slice.
///
/// # Returns
/// [`ToolsCommand::Lsp`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on unknown flags.
fn parse_lsp_args(args: &[String]) -> OlangResult<ToolsCommand> {
    let mut include_dirs = Vec::new();
    let mut i = 0_usize;
    while let Some(arg) = args.get(i) {
        if arg == "-I" {
            let dir = next_flag_val("olang-lsp", args, i, "-I")?;
            include_dirs.push(PathBuf::from(dir));
            i = i.saturating_add(2);
        } else if arg == "--stdio" {
            i = i.saturating_add(1);
        } else {
            return Err(cli_err("olang-lsp", format!("unknown argument '{arg}'")));
        }
    }
    Ok(ToolsCommand::Lsp { include_dirs })
}

/// Executes a parsed [`ToolsCommand`] against `stdin_reader`, `lsp_writer`, and `fs`.
///
/// # Arguments
/// * `cmd` - Validated [`ToolsCommand`].
/// * `stdin_reader` - Buffered stdin stream.
/// * `lsp_writer` - Output stream for live `olang-lsp` JSON-RPC framing.
/// * `fs` - Hexagonal [`FsPort`].
///
/// # Returns
/// [`ToolsCliExecution`] containing captured `stdout` and `stderr`.
///
/// # Errors
/// Returns [`OlangError`] on I/O, tool generation, formatting, or LSP protocol errors.
pub fn execute_tools_command(
    cmd: ToolsCommand,
    stdin_reader: &mut dyn BufRead,
    lsp_writer: &mut dyn Write,
    fs: &dyn FsPort,
) -> OlangResult<ToolsCliExecution> {
    match cmd {
        ToolsCommand::ShowVersion => Ok(ToolsCliExecution {
            stdout: format!("{OLANG_TOOLS_VERSION}\n"),
            stderr: String::new(),
        }),
        ToolsCommand::Lex { input, output } => run_lex_command(&input, output.as_deref(), fs),
        ToolsCommand::Yacc {
            input,
            base_prefix,
            report_mode,
        } => run_yacc_command(&input, base_prefix.as_deref(), report_mode, fs),
        ToolsCommand::Dep { config, files } => {
            let stdout = analyze_dependencies(&files, &config, fs)?;
            Ok(ToolsCliExecution {
                stdout,
                stderr: String::new(),
            })
        }
        ToolsCommand::ObjInfo { format, files } => run_objinfo_command(format, &files, fs),
        ToolsCommand::Fmt { options, files } => run_fmt_command(&options, &files, stdin_reader, fs),
        ToolsCommand::Doc {
            format,
            output,
            files,
        } => run_doc_command(format, output.as_deref(), &files, fs),
        ToolsCommand::Lsp { include_dirs } => {
            let mut transport = ContentLengthTransport::new(stdin_reader, lsp_writer);
            let mut server = LspServer::new(include_dirs);
            server.serve_loop(&mut transport, Some(fs))?;
            Ok(ToolsCliExecution::default())
        }
    }
}

/// Executes `olang-lex` on `input` and writes the generated `.ml` file to `fs`.
///
/// # Arguments
/// * `input` - `.mll` input path.
/// * `output` - Optional explicit `-o` `.ml` path.
/// * `fs` - [`FsPort`].
///
/// # Returns
/// Empty [`ToolsCliExecution`].
///
/// # Errors
/// Returns [`OlangError`] on I/O or `.mll` compilation errors.
fn run_lex_command(
    input: &Path,
    output: Option<&Path>,
    fs: &dyn FsPort,
) -> OlangResult<ToolsCliExecution> {
    let source = fs.read_to_string(input)?;
    let ml_code = compile_mll_to_ocaml(input, &source)?;
    let out_path = output.map_or_else(|| input.with_extension("ml"), Path::to_path_buf);
    fs.write_bytes(&out_path, ml_code.as_bytes())?;
    Ok(ToolsCliExecution::default())
}

/// Executes `olang-yacc` on `input` and writes `.ml`, `.mli`, and optional `.output` files to `fs`.
///
/// # Arguments
/// * `input` - `.mly` input path.
/// * `base_prefix` - Optional `-b` prefix path.
/// * `report_mode` - Whether `-v` was passed to write `<base>.output`.
/// * `fs` - [`FsPort`].
///
/// # Returns
/// [`ToolsCliExecution`] with any shift/reduce or reduce/reduce conflict summary on `stderr`.
///
/// # Errors
/// Returns [`OlangError`] on I/O or `.mly` compilation errors.
fn run_yacc_command(
    input: &Path,
    base_prefix: Option<&Path>,
    report_mode: YaccReportMode,
    fs: &dyn FsPort,
) -> OlangResult<ToolsCliExecution> {
    let source = fs.read_to_string(input)?;
    let generated = compile_mly_grammar(input, &source)?;
    let base = base_prefix.map_or_else(|| input.with_extension(""), Path::to_path_buf);
    let ml_path = add_ext(&base, "ml");
    let mli_path = add_ext(&base, "mli");
    fs.write_bytes(&ml_path, generated.ml_source.as_bytes())?;
    fs.write_bytes(&mli_path, generated.mli_source.as_bytes())?;
    if report_mode == YaccReportMode::EmitOutputReport {
        let out_report = add_ext(&base, "output");
        fs.write_bytes(&out_report, generated.report_output.as_bytes())?;
    }
    let mut stderr = String::new();
    if generated.shift_reduce_conflicts > 0 || generated.reduce_reduce_conflicts > 0 {
        let _ = writeln!(
            stderr,
            "olang-yacc: {} shift/reduce conflict(s), {} reduce/reduce conflict(s)",
            generated.shift_reduce_conflicts, generated.reduce_reduce_conflicts
        );
    }
    Ok(ToolsCliExecution {
        stdout: String::new(),
        stderr,
    })
}

/// Executes `olang-objinfo` across `files` in human-readable or JSON format.
///
/// # Arguments
/// * `format` - [`ObjInfoOutputFormat`].
/// * `files` - Artifact paths.
/// * `fs` - [`FsPort`].
///
/// # Returns
/// [`ToolsCliExecution`] containing the formatted report on `stdout`.
///
/// # Errors
/// Returns [`OlangError`] on corrupt or unreadable artifacts.
fn run_objinfo_command(
    format: ObjInfoOutputFormat,
    files: &[PathBuf],
    fs: &dyn FsPort,
) -> OlangResult<ToolsCliExecution> {
    let stdout = match format {
        ObjInfoOutputFormat::Human => {
            let mut reports = Vec::with_capacity(files.len());
            for path in files {
                reports.push(inspect_artifact_file(path, fs)?);
            }
            reports.join("\n")
        }
        ObjInfoOutputFormat::Json => {
            let mut summaries: Vec<ObjInfoSummary> = Vec::with_capacity(files.len());
            for path in files {
                summaries.push(summarize_artifact_file(path, fs)?);
            }
            let mut json_text = serde_json::to_string_pretty(&summaries).unwrap_or_default();
            json_text.push('\n');
            json_text
        }
    };
    Ok(ToolsCliExecution {
        stdout,
        stderr: String::new(),
    })
}

/// Executes `olang-fmt` over `files` or buffered `stdin_reader` under explicit [`FmtOptions`].
///
/// # Arguments
/// * `options` - [`FmtOptions`] configuration.
/// * `files` - Explicit `.ml` / `.mli` paths.
/// * `stdin_reader` - Fallback `stdin` stream read when `files.is_empty()` in `EmitStdout` mode.
/// * `fs` - [`FsPort`].
///
/// # Returns
/// [`ToolsCliExecution`] containing formatted `stdout` (when in `EmitStdout` mode).
///
/// # Errors
/// Returns [`OlangError`] on unformatted `--check` files, syntax errors, or I/O errors.
fn run_fmt_command(
    options: &FmtOptions,
    files: &[PathBuf],
    stdin_reader: &mut dyn BufRead,
    fs: &dyn FsPort,
) -> OlangResult<ToolsCliExecution> {
    let mut stdin_buf = String::new();
    if files.is_empty() && options.mode == FmtMode::EmitStdout {
        stdin_reader
            .read_to_string(&mut stdin_buf)
            .map_err(|e| OlangError::Io {
                path: PathBuf::from("<stdin>"),
                source: e,
            })?;
    }
    let stdout = execute_fmt_with_options(options, files, &stdin_buf, fs)?;
    Ok(ToolsCliExecution {
        stdout,
        stderr: String::new(),
    })
}

/// Executes `olang-doc` over `files`, writing either to `stdout`, a single file, or an output directory.
///
/// # Arguments
/// * `format` - [`DocFormat`] (`Markdown` or `Html`).
/// * `output` - Optional `-o` file or directory path.
/// * `files` - Input `.mli` / `.ml` paths.
/// * `fs` - [`FsPort`].
///
/// # Returns
/// [`ToolsCliExecution`] with rendered docs on `stdout` when `output` is `None`.
///
/// # Errors
/// Returns [`OlangError`] on syntax or I/O errors.
fn run_doc_command(
    format: DocFormat,
    output: Option<&Path>,
    files: &[PathBuf],
    fs: &dyn FsPort,
) -> OlangResult<ToolsCliExecution> {
    let ext = match format {
        DocFormat::Markdown => "md",
        DocFormat::Html => "html",
    };
    let mut rendered_docs: Vec<(PathBuf, String)> = Vec::with_capacity(files.len());
    for path in files {
        let src = fs.read_to_string(path)?;
        let doc = generate_docs_for_source(path, &src, format)?;
        rendered_docs.push((path.clone(), doc));
    }

    let Some(out_target) = output else {
        let mut stdout = String::new();
        for (_p, doc) in rendered_docs {
            stdout.push_str(&doc);
        }
        return Ok(ToolsCliExecution {
            stdout,
            stderr: String::new(),
        });
    };

    if rendered_docs.len() == 1 && out_target.extension().is_some() {
        let bytes = rendered_docs
            .first()
            .map_or(&[][..], |(_, doc)| doc.as_bytes());
        fs.write_bytes(out_target, bytes)?;
        return Ok(ToolsCliExecution::default());
    }

    fs.create_dir_all(out_target)?;
    for (src_path, doc) in rendered_docs {
        let stem = src_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("module");
        let dest = out_target.join(format!("{stem}.{ext}"));
        fs.write_bytes(&dest, doc.as_bytes())?;
    }
    Ok(ToolsCliExecution::default())
}

/// Appends `.ext` onto a base path (preserving prefixes that contain dots, such as `-b dir/foo.bar`).
///
/// # Arguments
/// * `base` - Base stem path.
/// * `ext` - Extension without leading dot.
///
/// # Returns
/// Path `<base>.<ext>`.
fn add_ext(base: &Path, ext: &str) -> PathBuf {
    let mut s = base.as_os_str().to_os_string();
    s.push(".");
    s.push(ext);
    PathBuf::from(s)
}

/// Extracts the argument immediately following `flag` at index `idx`.
///
/// # Arguments
/// * `tool` - Tool identifier for diagnostics.
/// * `args` - Full flag slice.
/// * `idx` - Index of `flag`.
/// * `flag` - Flag name (`"-o"`, `"-I"`, ...).
///
/// # Returns
/// Value slice at `idx + 1`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if no value follows `flag`.
fn next_flag_val<'a>(
    tool: &'static str,
    args: &'a [String],
    idx: usize,
    flag: &str,
) -> OlangResult<&'a str> {
    args.get(idx.saturating_add(1))
        .map(String::as_str)
        .ok_or_else(|| cli_err(tool, format!("missing argument after '{flag}'")))
}

/// Constructs an [`OlangError::CliUsage`] value.
///
/// # Arguments
/// * `tool` - Static tool identifier.
/// * `message` - Diagnostic description.
///
/// # Returns
/// [`OlangError::CliUsage`].
fn cli_err(tool: &'static str, message: impl Into<String>) -> OlangError {
    OlangError::CliUsage {
        tool,
        message: message.into(),
    }
}
