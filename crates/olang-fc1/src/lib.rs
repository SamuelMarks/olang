// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Frontend phase driver (`olang-fc1`, modeled on LLVM Flang's `flang -fc1`).
//!
//! Executes preprocessing (`-E`), UTF-8 lexical tokenization (`-dump-tokens`), canonical
//! AST unparsing (`-fdebug-unparse`), OCaml 5.5.2 semantic type-checking (`-fsyntax-only`),
//! resolved symbol table dumping (`-fdebug-dump-symbols`), `.ocmi` compiled interface
//! emission (`-emit-cmi`), `hloml` lowering (`-emit-hloml`), `oml` lowering (`-emit-oml`),
//! and MLIR `llvm` dialect lowering with GC frametables (`-emit-llvm-dialect`).

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use olang_codegen::{CrossModuleInlineMode, ImportedOcmxTable};
use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::{
    lower_implementation_to_hloml, lower_interface_to_hloml, lower_typed_module_with_ocmx,
};
use olang_lower_oml::{
    GcRootLoweringMode, lower_hloml_spec_to_llvm_dialect,
    lower_hloml_spec_to_llvm_dialect_with_mode, lower_hloml_spec_to_oml,
    lower_hloml_spec_with_stack_alloc,
};
use olang_mlir::{MeliorBackend, MlirBackendPort};
use olang_ports::{
    fs::FsPort,
    process::{CommandSpec, OSProcessRunner, ProcessPort, merge_essential_host_env},
};
use olang_sema::{
    SemaConfig, TypedModule, check_implementation, check_interface, checker::SemaDiagnostic,
    dump_symbols_implementation, dump_symbols_interface, emit_verified_cmi,
};
use olang_syntax::{
    lexer::tokenize_and_format,
    parser::{parse_implementation, parse_interface},
    preprocess::{PreprocessConfig, preprocess_source},
    unparse::{parse_and_unparse_implementation, parse_and_unparse_interface},
};
use olang_types::{
    compiler::TargetTriple,
    modes::{FrontendPhase, TimeoutMillis},
    paths::{OcamlInterfacePath, OcamlSourcePath},
};

/// Source unit grammar flavor supplied to [`run_ppx_pipeline`] and [`load_filtered_source`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PpxSyntaxKind {
    /// OCaml implementation unit (`.ml`).
    Implementation,
    /// OCaml interface signature unit (`.mli`).
    Interface,
}

/// Indicates whether the initial PPX stage can read `file` directly or must stage an intermediate buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PpxInputOrigin {
    /// No prior `-pp` stage ran; stage 0 may pass `file` directly on `fs`.
    DirectSourceFile,
    /// A prior `-pp` filter transformed the buffer in memory; stage 0 must write a temporary file.
    PreprocessedBuffer,
}

/// Quote state while splitting a shell-quoted `-pp`, `-ppx`, `-ccopt`, or `-cclib` command string.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ShellQuoteMode {
    /// Outside any quote delimiter.
    Unquoted,
    /// Inside `'...'` single quotes.
    SingleQuoted,
    /// Inside `"..."` double quotes.
    DoubleQuoted,
}

/// Token accumulation state while splitting shell-quoted command words.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ShellTokenState {
    /// Between whitespace-delimited words.
    Idle,
    /// Actively building a word (including empty `""` or `''`).
    Active,
}

/// Splits a shell-like command string (`-pp`, `-ppx`, `-ccopt`, `-cclib`) honoring single quotes,
/// double quotes, and backslash escapes.
///
/// # Arguments
/// * `tool` - CLI tool name (`"olang"` or `"olang-fc1"`) for error reporting.
/// * `raw_cmd` - Raw command or flag string to split into words.
///
/// # Returns
/// Non-empty vector of unquoted argument strings.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `raw_cmd` is blank, has an unterminated quote, or ends in a lone `\`.
pub fn split_shell_words(tool: &'static str, raw_cmd: &str) -> OlangResult<Vec<String>> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let mut mode = ShellQuoteMode::Unquoted;
    let mut tok_state = ShellTokenState::Idle;
    let mut chars = raw_cmd.chars();

    while let Some(ch) = chars.next() {
        match mode {
            ShellQuoteMode::Unquoted => {
                if ch.is_ascii_whitespace() {
                    if tok_state == ShellTokenState::Active {
                        words.push(std::mem::take(&mut cur));
                        tok_state = ShellTokenState::Idle;
                    }
                } else if ch == '\'' {
                    mode = ShellQuoteMode::SingleQuoted;
                    tok_state = ShellTokenState::Active;
                } else if ch == '"' {
                    mode = ShellQuoteMode::DoubleQuoted;
                    tok_state = ShellTokenState::Active;
                } else if ch == '\\' {
                    let Some(escaped) = chars.next() else {
                        return Err(OlangError::CliUsage {
                            tool,
                            message: format!("trailing backslash in command '{raw_cmd}'"),
                        });
                    };
                    cur.push(escaped);
                    tok_state = ShellTokenState::Active;
                } else {
                    cur.push(ch);
                    tok_state = ShellTokenState::Active;
                }
            }
            ShellQuoteMode::SingleQuoted => {
                if ch == '\'' {
                    mode = ShellQuoteMode::Unquoted;
                } else {
                    cur.push(ch);
                }
            }
            ShellQuoteMode::DoubleQuoted => {
                if ch == '"' {
                    mode = ShellQuoteMode::Unquoted;
                } else if ch == '\\' {
                    let Some(escaped) = chars.next() else {
                        return Err(OlangError::CliUsage {
                            tool,
                            message: format!(
                                "unterminated escape inside double quotes in '{raw_cmd}'"
                            ),
                        });
                    };
                    if !matches!(escaped, '"' | '\\') {
                        cur.push('\\');
                    }
                    cur.push(escaped);
                } else {
                    cur.push(ch);
                }
            }
        }
    }

    if mode != ShellQuoteMode::Unquoted {
        return Err(OlangError::CliUsage {
            tool,
            message: format!("unterminated quote in command '{raw_cmd}'"),
        });
    }
    if tok_state == ShellTokenState::Active {
        words.push(cur);
    }
    if words.is_empty() {
        return Err(OlangError::CliUsage {
            tool,
            message: String::from("command string must not be empty"),
        });
    }
    Ok(words)
}

/// Extracts transformed OCaml source from either raw OCaml stdout or a JSON `{"source": "..."}` AST envelope.
///
/// # Arguments
/// * `file` - Logical source path for JSON diagnostic context.
/// * `payload` - Raw UTF-8 payload emitted by a `-ppx` rewriter.
///
/// # Returns
/// Decoded OCaml source text.
///
/// # Errors
/// Returns [`OlangError::JsonParse`] if `payload` begins with a JSON object header (`{"...`) that is malformed.
pub fn decode_ppx_output_payload(file: &Path, payload: &str) -> OlangResult<String> {
    let trimmed = payload.trim_start();
    let looks_like_json_obj = trimmed
        .strip_prefix('{')
        .is_some_and(|after| after.trim_start().starts_with('"'));
    if !looks_like_json_obj {
        return Ok(payload.to_owned());
    }
    let Some((_, after_key)) = trimmed.split_once("\"source\"") else {
        return Err(OlangError::JsonParse {
            context: file.display().to_string(),
            message: String::from("JSON -ppx envelope missing required \"source\" field"),
        });
    };
    let after_colon =
        after_key
            .trim_start()
            .strip_prefix(':')
            .ok_or_else(|| OlangError::JsonParse {
                context: file.display().to_string(),
                message: String::from("expected ':' after \"source\" in JSON -ppx envelope"),
            })?;
    let str_body =
        after_colon
            .trim_start()
            .strip_prefix('"')
            .ok_or_else(|| OlangError::JsonParse {
                context: file.display().to_string(),
                message: String::from("expected string value for \"source\" in JSON -ppx envelope"),
            })?;
    let mut out = String::new();
    let mut chars = str_body.chars();
    let mut closed = false;
    while let Some(ch) = chars.next() {
        if ch == '"' {
            closed = true;
            break;
        } else if ch == '\\' {
            let Some(esc) = chars.next() else {
                break;
            };
            match esc {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                other => out.push(other),
            }
        } else {
            out.push(ch);
        }
    }
    if !closed || !chars.as_str().trim_end().ends_with('}') {
        return Err(OlangError::JsonParse {
            context: file.display().to_string(),
            message: String::from("unterminated string or object in JSON -ppx envelope"),
        });
    }
    Ok(out)
}

/// Validates that `source` parses as a valid `.ml` or `.mli` surface AST for `kind`.
///
/// # Arguments
/// * `file` - Logical source path for diagnostics.
/// * `kind` - [`PpxSyntaxKind`] (`Implementation` vs `Interface`).
/// * `source` - Candidate OCaml source text.
///
/// # Errors
/// Returns [`OlangError`] on lexical or syntax errors.
fn validate_ppx_surface_ast(file: &Path, kind: PpxSyntaxKind, source: &str) -> OlangResult<()> {
    match kind {
        PpxSyntaxKind::Implementation => {
            let _ = parse_implementation(file, source)?;
        }
        PpxSyntaxKind::Interface => {
            let _ = parse_interface(file, source)?;
        }
    }
    Ok(())
}

/// Executes a single `-ppx` command stage over `current` using `fs` and `runner`.
///
/// # Arguments
/// * `file` - Logical source file path.
/// * `kind` - [`PpxSyntaxKind`].
/// * `stage` - `(stage_index, origin, ppx_raw)` descriptor.
/// * `current` - Current UTF-8 OCaml source text.
/// * `fs` - [`FsPort`] used for staged `--as-ppx` or multi-stage intermediate files.
/// * `runner` - [`ProcessPort`] executing the external `-ppx` filter.
///
/// # Returns
/// Transformed UTF-8 OCaml source text.
///
/// # Errors
/// Returns [`OlangError`] on command parse failure, non-zero exit, JSON error, or I/O error.
fn run_single_ppx_stage(
    file: &Path,
    kind: PpxSyntaxKind,
    stage: (usize, PpxInputOrigin, &str),
    current: &str,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    let (idx, origin, ppx_raw) = stage;
    let ext = match kind {
        PpxSyntaxKind::Implementation => "ml",
        PpxSyntaxKind::Interface => "mli",
    };
    let mut prog = String::new();
    let mut extra = Vec::new();
    for (w_idx, word) in split_shell_words("olang", ppx_raw)?.into_iter().enumerate() {
        if w_idx == 0 {
            prog = word;
        } else {
            extra.push(word);
        }
    }
    let is_as_ppx = extra.iter().any(|a| a == "--as-ppx");

    let pid = std::process::id();
    let staged_in = (idx > 0 || origin == PpxInputOrigin::PreprocessedBuffer || is_as_ppx)
        .then(|| file.with_file_name(format!(".olang_ppx_in_{pid}_{idx}.{ext}")));
    let in_path = if let Some(ref st_in) = staged_in {
        let canonical = match kind {
            PpxSyntaxKind::Implementation => parse_and_unparse_implementation(file, current)?,
            PpxSyntaxKind::Interface => parse_and_unparse_interface(file, current)?,
        };
        fs.write_bytes(st_in, canonical.as_bytes())?;
        st_in.as_path()
    } else {
        validate_ppx_surface_ast(file, kind, current)?;
        file
    };

    let out_path = file.with_file_name(format!(".olang_ppx_out_{pid}_{idx}.{ext}"));
    let mut cmd_args: Vec<OsString> = extra.iter().map(OsString::from).collect();
    cmd_args.push(in_path.as_os_str().to_owned());
    if is_as_ppx {
        cmd_args.push(out_path.as_os_str().to_owned());
    }

    let mut env = BTreeMap::new();
    merge_essential_host_env(&mut env);
    let spec = CommandSpec {
        binary: PathBuf::from(&prog),
        args: cmd_args,
        working_dir: None,
        env,
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    let res = runner.run_command(&spec);
    if let Some(ref st_in) = staged_in {
        let _ = fs.remove_file(st_in);
    }
    let out = res?;
    if !out.exit_code.is_success() {
        if is_as_ppx {
            let _ = fs.remove_file(&out_path);
        }
        return Err(OlangError::ProcessNonZeroExit {
            binary: PathBuf::from(prog),
            exit_code: out.exit_code.raw_code(),
            stderr: out.stderr_utf8()?,
        });
    }
    let raw_payload = if is_as_ppx && fs.exists(&out_path) {
        let text = fs.read_to_string(&out_path)?;
        let _ = fs.remove_file(&out_path);
        text
    } else {
        out.stdout_utf8()?
    };
    decode_ppx_output_payload(file, &raw_payload)
}

/// Pipes `raw_source` through an ordered chain of external `-ppx <cmd>` AST rewriters and re-verifies syntax.
///
/// # Arguments
/// * `file` - Logical source `.ml` or `.mli` path.
/// * `kind` - [`PpxSyntaxKind`].
/// * `raw_source` - Input UTF-8 OCaml source text.
/// * `ppx_cmds` - Ordered `-ppx` command strings.
/// * `origin` - [`PpxInputOrigin`] indicating whether `file` already holds `raw_source` verbatim.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Final transformed and syntax-validated UTF-8 OCaml source text.
///
/// # Errors
/// Returns [`OlangError`] on syntax, subprocess, JSON decode, or I/O failure.
pub fn run_ppx_pipeline(
    file: &Path,
    kind: PpxSyntaxKind,
    raw_source: &str,
    ppx_cmds: &[String],
    origin: PpxInputOrigin,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    let mut current = raw_source.to_owned();
    for (idx, ppx_raw) in ppx_cmds.iter().enumerate() {
        current = run_single_ppx_stage(file, kind, (idx, origin, ppx_raw), &current, fs, runner)?;
    }
    if !ppx_cmds.is_empty() {
        validate_ppx_surface_ast(file, kind, &current)?;
    }
    Ok(current)
}

/// Loads `file` from `fs`, running optional shell-quoted `-pp <cmd>` and chained `-ppx <cmd>` filters.
///
/// # Arguments
/// * `file` - Input source file path.
/// * `kind` - [`PpxSyntaxKind`] (`Implementation` or `Interface`).
/// * `pp_cmd` - Optional `-pp <cmd>` text preprocessor command string.
/// * `ppx_cmds` - Ordered `-ppx <cmd>` AST rewriter command strings.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Preprocessed UTF-8 OCaml source text.
///
/// # Errors
/// Returns [`OlangError`] on file read, command split, `-pp`, or `-ppx` failure.
pub fn load_filtered_source(
    file: &Path,
    kind: PpxSyntaxKind,
    pp_cmd: Option<&str>,
    ppx_cmds: &[String],
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    let mut source = fs.read_to_string(file)?;
    let origin = if let Some(cmd_str) = pp_cmd {
        let cfg = PreprocessConfig {
            external_pp: Some(split_shell_words("olang", cmd_str)?),
        };
        source = preprocess_source(file, &source, &cfg, Some(runner))?.text;
        PpxInputOrigin::PreprocessedBuffer
    } else {
        PpxInputOrigin::DirectSourceFile
    };
    if !ppx_cmds.is_empty() {
        source = run_ppx_pipeline(file, kind, &source, ppx_cmds, origin, fs, runner)?;
    }
    Ok(source)
}

/// Validated OCaml source or interface input supplied to `olang-fc1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fc1SourceInput {
    /// OCaml implementation unit (`.ml`).
    Implementation(OcamlSourcePath),
    /// OCaml module signature interface unit (`.mli`).
    Interface(OcamlInterfacePath),
}

impl Fc1SourceInput {
    /// Parses a path into either `.ml` [`Fc1SourceInput::Implementation`] or `.mli` [`Fc1SourceInput::Interface`].
    ///
    /// # Arguments
    /// * `raw` - Candidate source file path string.
    ///
    /// # Returns
    /// Validated [`Fc1SourceInput`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` ends in neither `.ml` nor `.mli`.
    pub fn parse(raw: &str) -> OlangResult<Self> {
        if let Ok(ml) = OcamlSourcePath::new(raw) {
            return Ok(Self::Implementation(ml));
        }
        if let Ok(mli) = OcamlInterfacePath::new(raw) {
            return Ok(Self::Interface(mli));
        }
        Err(OlangError::InvalidDomainValue {
            type_name: "Fc1SourceInput",
            rejected_value: raw.to_owned(),
            constraint: "input file must end with .ml or .mli",
        })
    }

    /// Borrows the underlying filesystem [`Path`].
    ///
    /// # Returns
    /// Reference to the `.ml` or `.mli` path.
    #[must_use]
    pub fn as_path(&self) -> &Path {
        match self {
            Self::Implementation(p) => p.as_path(),
            Self::Interface(p) => p.as_path(),
        }
    }

    /// Returns the [`PpxSyntaxKind`] corresponding to this `.ml` or `.mli` input.
    ///
    /// # Returns
    /// [`PpxSyntaxKind::Implementation`] for `.ml` or [`PpxSyntaxKind::Interface`] for `.mli`.
    #[must_use]
    pub const fn syntax_kind(&self) -> PpxSyntaxKind {
        match self {
            Self::Implementation(_) => PpxSyntaxKind::Implementation,
            Self::Interface(_) => PpxSyntaxKind::Interface,
        }
    }
}

/// External `-pp` and `-ppx` filter configuration attached to an [`Fc1Command`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Fc1FilterOptions {
    /// Optional `-pp <cmd>` external text preprocessor command.
    pub pp_cmd: Option<String>,
    /// Ordered `-ppx <cmd>` external AST rewriter commands.
    pub ppx_cmds: Vec<String>,
}

/// Top-level command parsed from `olang-fc1` CLI arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fc1Command {
    /// Print driver version banner (`--version`).
    ShowVersion,
    /// Execute a frontend compiler phase on a validated `.ml` or `.mli` unit.
    RunPhase {
        /// Selected [`FrontendPhase`].
        phase: FrontendPhase,
        /// Validated input source unit.
        input: Fc1SourceInput,
        /// Ordered `-I <dir>` search directories scanned for `.ocmi` interfaces.
        include_dirs: Vec<PathBuf>,
        /// Optional `-o <path>` binary `.ocmi` output path for `-emit-cmi`.
        output_path: Option<PathBuf>,
    },
    /// Emit optimized and stack-promoted `hloml` MLIR (`--hloml-stack-alloc`).
    EmitHlomlStackAlloc {
        /// Validated input source unit.
        input: Fc1SourceInput,
        /// Ordered `-I <dir>` search directories scanned for `.ocmi` interfaces.
        include_dirs: Vec<PathBuf>,
    },
    /// Emit MLIR `llvm` dialect under an explicit target or GC root lowering mode (`--target` / `--gc-mode`).
    EmitLlvmDialectWithGc {
        /// Selected [`GcRootLoweringMode`] (`StatepointStackmaps`, `ShadowStackFallback`, or `WasmLinearShadowStack`).
        gc_mode: GcRootLoweringMode,
        /// Validated input source unit.
        input: Fc1SourceInput,
        /// Ordered `-I <dir>` search directories scanned for `.ocmi` interfaces.
        include_dirs: Vec<PathBuf>,
    },
    /// Execute an inner [`Fc1Command`] after applying `-pp` and/or `-ppx` external source/AST filters.
    WithFilters {
        /// Inner phase or lowering [`Fc1Command`].
        command: Box<Self>,
        /// Configured `-pp` and `-ppx` filter commands.
        filters: Fc1FilterOptions,
    },
}

/// Tracks whether `--hloml-stack-alloc` was requested during CLI argument parsing.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StackAllocCliSelection {
    /// Standard phase execution.
    Standard,
    /// `--hloml-stack-alloc` emission requested.
    Requested,
}

/// Consumes the next CLI argument following `flag`.
///
/// # Arguments
/// * `flag` - Flag name (`"-I"` or `"-o"`).
/// * `iter` - Remaining CLI argument iterator.
///
/// # Returns
/// Owned [`PathBuf`] value.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `iter` is exhausted.
fn take_path_arg<'a>(
    flag: &str,
    iter: &mut impl Iterator<Item = &'a String>,
) -> OlangResult<PathBuf> {
    iter.next()
        .map(PathBuf::from)
        .ok_or_else(|| OlangError::CliUsage {
            tool: "olang-fc1",
            message: format!("missing path value after '{flag}'"),
        })
}

/// Consumes the next CLI string value following `flag`.
///
/// # Arguments
/// * `flag` - Flag name (`"--target"` or `"--gc-mode"`).
/// * `iter` - Remaining CLI argument iterator.
///
/// # Returns
/// Borrowed value slice.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `iter` is exhausted.
fn take_str_arg<'a>(
    flag: &str,
    iter: &mut impl Iterator<Item = &'a String>,
) -> OlangResult<&'a str> {
    iter.next()
        .map(String::as_str)
        .ok_or_else(|| OlangError::CliUsage {
            tool: "olang-fc1",
            message: format!("missing value after '{flag}'"),
        })
}

/// Parses a `--gc-mode=<mode>` value (`statepoints`, `shadow-stack`, or `wasm-shadow-stack`).
///
/// # Arguments
/// * `raw` - Mode string supplied to `--gc-mode`.
///
/// # Returns
/// Validated [`GcRootLoweringMode`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on unknown mode strings.
fn parse_fc1_gc_mode(raw: &str) -> OlangResult<GcRootLoweringMode> {
    match raw {
        "statepoints" => Ok(GcRootLoweringMode::StatepointStackmaps),
        "shadow-stack" => Ok(GcRootLoweringMode::ShadowStackFallback),
        "wasm-shadow-stack" => Ok(GcRootLoweringMode::WasmLinearShadowStack),
        other => Err(OlangError::CliUsage {
            tool: "olang-fc1",
            message: format!(
                "expected --gc-mode=statepoints|shadow-stack|wasm-shadow-stack, got '{other}'"
            ),
        }),
    }
}

impl Fc1Command {
    /// Parses `olang-fc1` CLI arguments (excluding `argv[0]`).
    ///
    /// # Arguments
    /// * `raw_args` - Slice of CLI strings following the executable name.
    ///
    /// # Returns
    /// Validated [`Fc1Command`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] or [`OlangError::InvalidDomainValue`] on bad flags or missing input.
    pub fn parse(raw_args: &[String]) -> OlangResult<Self> {
        if raw_args.len() == 1 && raw_args.first().map(String::as_str) == Some("--version") {
            return Ok(Self::ShowVersion);
        }

        let mut phase = FrontendPhase::SyntaxOnly;
        let mut stack_sel = StackAllocCliSelection::Standard;
        let mut target_gc: Option<GcRootLoweringMode> = None;
        let mut explicit_gc: Option<GcRootLoweringMode> = None;
        let mut input: Option<Fc1SourceInput> = None;
        let mut include_dirs = Vec::new();
        let mut output_path = None;
        let mut filters = Fc1FilterOptions::default();
        let mut iter = raw_args.iter();

        while let Some(arg) = iter.next() {
            if arg == "-I" {
                include_dirs.push(take_path_arg("-I", &mut iter)?);
            } else if arg == "-o" {
                output_path = Some(take_path_arg("-o", &mut iter)?);
            } else if arg == "-pp" {
                let raw_pp = take_str_arg("-pp", &mut iter)?;
                let _ = split_shell_words("olang-fc1", raw_pp)?;
                filters.pp_cmd = Some(raw_pp.to_owned());
            } else if arg == "-ppx" {
                let raw_ppx = take_str_arg("-ppx", &mut iter)?;
                let _ = split_shell_words("olang-fc1", raw_ppx)?;
                filters.ppx_cmds.push(raw_ppx.to_owned());
            } else if arg == "--hloml-stack-alloc" {
                stack_sel = StackAllocCliSelection::Requested;
            } else if arg == "--target" {
                let triple = TargetTriple::new(take_str_arg("--target", &mut iter)?)?;
                target_gc = Some(GcRootLoweringMode::default_for_target(&triple));
            } else if let Some(raw_triple) = arg.strip_prefix("--target=") {
                let triple = TargetTriple::new(raw_triple)?;
                target_gc = Some(GcRootLoweringMode::default_for_target(&triple));
            } else if arg == "--gc-mode" {
                explicit_gc = Some(parse_fc1_gc_mode(take_str_arg("--gc-mode", &mut iter)?)?);
            } else if let Some(raw_mode) = arg.strip_prefix("--gc-mode=") {
                explicit_gc = Some(parse_fc1_gc_mode(raw_mode)?);
            } else if arg.starts_with('-') {
                phase = FrontendPhase::from_cli_flag(arg)?;
            } else if input.is_none() {
                input = Some(Fc1SourceInput::parse(arg)?);
            } else {
                return Err(OlangError::CliUsage {
                    tool: "olang-fc1",
                    message: format!("unexpected extra input argument '{arg}'"),
                });
            }
        }

        let Some(validated_input) = input else {
            return Err(OlangError::CliUsage {
                tool: "olang-fc1",
                message: String::from("missing required .ml or .mli source file path"),
            });
        };

        let base_cmd = if stack_sel == StackAllocCliSelection::Requested {
            Self::EmitHlomlStackAlloc {
                input: validated_input,
                include_dirs,
            }
        } else if let Some(gc_mode) = explicit_gc.or_else(|| {
            (phase == FrontendPhase::EmitLlvmDialect)
                .then_some(target_gc)
                .flatten()
        }) {
            Self::EmitLlvmDialectWithGc {
                gc_mode,
                input: validated_input,
                include_dirs,
            }
        } else {
            Self::RunPhase {
                phase,
                input: validated_input,
                include_dirs,
                output_path,
            }
        };
        if filters.pp_cmd.is_some() || !filters.ppx_cmds.is_empty() {
            Ok(Self::WithFilters {
                command: Box::new(base_cmd),
                filters,
            })
        } else {
            Ok(base_cmd)
        }
    }
}

/// Captured `stdout` phase output and non-fatal `stderr` warnings produced by [`execute_fc1_full`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Fc1Execution {
    /// Phase payload written to standard output.
    pub stdout: String,
    /// Non-fatal `<file>:<line>:<col>: warning: ...` diagnostics written to standard error.
    pub stderr: String,
}

/// Formats non-fatal [`SemaDiagnostic`] warnings with trailing newlines for `stderr`.
///
/// # Arguments
/// * `warnings` - Emitted [`SemaDiagnostic`] slice.
///
/// # Returns
/// Concatenated stderr string.
fn format_warnings(warnings: &[SemaDiagnostic]) -> String {
    let mut out = String::new();
    for diag in warnings {
        out.push_str(&diag.format_line());
        out.push('\n');
    }
    out
}

/// Formats an [`OlangError`] for `olang-fc1` standard error output.
///
/// # Arguments
/// * `err` - Frontend or CLI [`OlangError`].
///
/// # Returns
/// `<file>:<line>:<col>: error: ...` for source diagnostics, or `olang-fc1 error: ...` otherwise.
#[must_use]
pub fn format_fc1_error(err: &OlangError) -> String {
    err.format_compiler_diagnostic()
        .unwrap_or_else(|| format!("olang-fc1 error: {err}"))
}

/// Type-checks either a `.ml` implementation or `.mli` interface unit.
///
/// # Arguments
/// * `input` - Validated [`Fc1SourceInput`].
/// * `source_text` - UTF-8 source text.
/// * `sema_cfg` - [`SemaConfig`].
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Elaborated [`TypedModule`].
///
/// # Errors
/// Returns an [`OlangError`] on lexical, syntax, or semantic failure.
fn typecheck_unit(
    input: &Fc1SourceInput,
    source_text: &str,
    sema_cfg: &SemaConfig,
    fs: &dyn FsPort,
) -> OlangResult<TypedModule> {
    match input {
        Fc1SourceInput::Implementation(ml) => {
            check_implementation(ml.as_path(), source_text, sema_cfg, Some(fs))
        }
        Fc1SourceInput::Interface(mli) => {
            check_interface(mli.as_path(), source_text, sema_cfg, Some(fs))
        }
    }
}

/// Executes an [`Fc1Command`] over injectable [`FsPort`], [`ProcessPort`], and [`MlirBackendPort`] ports.
///
/// # Arguments
/// * `cmd` - Validated [`Fc1Command`].
/// * `fs` - [`FsPort`] used to read inputs, load `-I` `.ocmi` units, and persist `-o` artifacts.
/// * `runner` - [`ProcessPort`] used for external `-pp` and `-ppx` filter commands.
/// * `backend` - [`MlirBackendPort`] used by `-emit-hloml`, `-emit-oml`, and `-emit-llvm-dialect`.
///
/// # Returns
/// [`Fc1Execution`] containing `stdout` and `stderr`.
///
/// # Errors
/// Returns an [`OlangError`] on I/O, `-pp`/`-ppx`, lexical, syntax, semantic, or MLIR lowering/verification failures.
pub fn execute_fc1_with_ports(
    cmd: &Fc1Command,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
    backend: &mut dyn MlirBackendPort,
) -> OlangResult<Fc1Execution> {
    let default_filters = Fc1FilterOptions::default();
    execute_fc1_inner(cmd, &default_filters, fs, runner, backend)
}

/// Internal dispatcher executing `cmd` under active `-pp` / `-ppx` `filters`.
///
/// # Arguments
/// * `cmd` - Validated [`Fc1Command`].
/// * `filters` - Active [`Fc1FilterOptions`].
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
/// * `backend` - [`MlirBackendPort`] implementation.
///
/// # Returns
/// [`Fc1Execution`] containing `stdout` and `stderr`.
///
/// # Errors
/// Returns an [`OlangError`] on I/O, filter, frontend, semantic, or MLIR failures.
fn execute_fc1_inner(
    cmd: &Fc1Command,
    filters: &Fc1FilterOptions,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
    backend: &mut dyn MlirBackendPort,
) -> OlangResult<Fc1Execution> {
    match cmd {
        Fc1Command::WithFilters {
            command,
            filters: inner_filters,
        } => execute_fc1_inner(command, inner_filters, fs, runner, backend),
        Fc1Command::ShowVersion => {
            let mut banner = String::from(concat!(
                "olang-fc1 ",
                env!("CARGO_PKG_VERSION"),
                " (clean-room OCaml 5.5.2 frontend)"
            ));
            banner.push(char::from(0x0A));
            Ok(Fc1Execution {
                stdout: banner,
                stderr: String::new(),
            })
        }
        Fc1Command::RunPhase {
            phase,
            input,
            include_dirs,
            output_path,
        } => {
            let source_text = load_filtered_source(
                input.as_path(),
                input.syntax_kind(),
                filters.pp_cmd.as_deref(),
                &filters.ppx_cmds,
                fs,
                runner,
            )?;
            let sema_cfg = SemaConfig {
                include_dirs: include_dirs.clone(),
                emit_ocmi_output: output_path.clone(),
            };
            run_fc1_phase(*phase, input, &source_text, &sema_cfg, fs, backend)
        }
        Fc1Command::EmitHlomlStackAlloc {
            input,
            include_dirs,
        } => {
            let source_text = load_filtered_source(
                input.as_path(),
                input.syntax_kind(),
                filters.pp_cmd.as_deref(),
                &filters.ppx_cmds,
                fs,
                runner,
            )?;
            let sema_cfg = SemaConfig {
                include_dirs: include_dirs.clone(),
                emit_ocmi_output: None,
            };
            let typed = typecheck_unit(input, &source_text, &sema_cfg, fs)?;
            let imported = ImportedOcmxTable::load_from_include_dirs(
                &sema_cfg.include_dirs,
                fs,
                None,
                CrossModuleInlineMode::Disabled,
            )?;
            let (hloml_spec, _) = lower_typed_module_with_ocmx(&typed, &imported)?;
            let verified =
                lower_hloml_spec_with_stack_alloc(&typed.unit_name, &hloml_spec, backend)?;
            Ok(Fc1Execution {
                stdout: verified.as_str().to_owned(),
                stderr: format_warnings(&typed.warnings),
            })
        }
        Fc1Command::EmitLlvmDialectWithGc {
            gc_mode,
            input,
            include_dirs,
        } => {
            let source_text = load_filtered_source(
                input.as_path(),
                input.syntax_kind(),
                filters.pp_cmd.as_deref(),
                &filters.ppx_cmds,
                fs,
                runner,
            )?;
            let sema_cfg = SemaConfig {
                include_dirs: include_dirs.clone(),
                emit_ocmi_output: None,
            };
            run_midend_lowering_phase(
                FrontendPhase::EmitLlvmDialect,
                Some(*gc_mode),
                input,
                &source_text,
                &sema_cfg,
                fs,
                backend,
            )
        }
    }
}

/// Executes an [`Fc1Command`] with an injectable [`MlirBackendPort`].
///
/// # Arguments
/// * `cmd` - Validated [`Fc1Command`].
/// * `fs` - [`FsPort`] used to read inputs, load `-I` `.ocmi` units, and persist `-o` artifacts.
/// * `backend` - [`MlirBackendPort`] used by `-emit-hloml`, `-emit-oml`, and `-emit-llvm-dialect`.
///
/// # Returns
/// [`Fc1Execution`] containing `stdout` and `stderr`.
///
/// # Errors
/// Returns an [`OlangError`] on I/O, lexical, syntax, semantic, or MLIR lowering/verification failures.
pub fn execute_fc1_with_backend(
    cmd: &Fc1Command,
    fs: &dyn FsPort,
    backend: &mut dyn MlirBackendPort,
) -> OlangResult<Fc1Execution> {
    execute_fc1_with_ports(cmd, fs, &OSProcessRunner, backend)
}

/// Executes an [`Fc1Command`], returning both `stdout` and non-fatal `stderr` warnings.
///
/// # Arguments
/// * `cmd` - Validated [`Fc1Command`].
/// * `fs` - [`FsPort`] used to read inputs, load `-I` `.ocmi` units, and persist `-o` artifacts.
///
/// # Returns
/// [`Fc1Execution`] containing `stdout` and `stderr`.
///
/// # Errors
/// Returns an [`OlangError`] on I/O, lexical, syntax, semantic, or MLIR lowering/verification failures.
pub fn execute_fc1_full(cmd: &Fc1Command, fs: &dyn FsPort) -> OlangResult<Fc1Execution> {
    let mut backend = MeliorBackend::new();
    execute_fc1_with_backend(cmd, fs, &mut backend)
}

/// Dispatches a single [`FrontendPhase`] on pre-loaded `source_text`.
///
/// # Arguments
/// * `phase` - Selected [`FrontendPhase`].
/// * `input` - Validated [`Fc1SourceInput`].
/// * `source_text` - UTF-8 source buffer.
/// * `sema_cfg` - [`SemaConfig`].
/// * `fs` - [`FsPort`] implementation.
/// * `backend` - [`MlirBackendPort`] implementation.
///
/// # Returns
/// [`Fc1Execution`] containing `stdout` and `stderr`.
///
/// # Errors
/// Returns an [`OlangError`] on frontend, semantic, or MLIR lowering/verification errors.
fn run_fc1_phase(
    phase: FrontendPhase,
    input: &Fc1SourceInput,
    source_text: &str,
    sema_cfg: &SemaConfig,
    fs: &dyn FsPort,
    backend: &mut dyn MlirBackendPort,
) -> OlangResult<Fc1Execution> {
    match phase {
        FrontendPhase::Preprocess => {
            let unit = preprocess_source(
                input.as_path(),
                source_text,
                &PreprocessConfig::default(),
                None,
            )?;
            Ok(Fc1Execution {
                stdout: unit.text,
                stderr: String::new(),
            })
        }
        FrontendPhase::DumpTokens => Ok(Fc1Execution {
            stdout: tokenize_and_format(input.as_path(), source_text)?,
            stderr: String::new(),
        }),
        FrontendPhase::DebugUnparse => {
            let stdout = match input {
                Fc1SourceInput::Implementation(ml) => {
                    parse_and_unparse_implementation(ml.as_path(), source_text)?
                }
                Fc1SourceInput::Interface(mli) => {
                    parse_and_unparse_interface(mli.as_path(), source_text)?
                }
            };
            Ok(Fc1Execution {
                stdout,
                stderr: String::new(),
            })
        }
        FrontendPhase::SyntaxOnly => {
            let typed = typecheck_unit(input, source_text, sema_cfg, fs)?;
            Ok(Fc1Execution {
                stdout: String::new(),
                stderr: format_warnings(&typed.warnings),
            })
        }
        FrontendPhase::DumpSymbols => {
            let (stdout, warnings) = match input {
                Fc1SourceInput::Implementation(ml) => {
                    dump_symbols_implementation(ml.as_path(), source_text, sema_cfg, Some(fs))?
                }
                Fc1SourceInput::Interface(mli) => {
                    dump_symbols_interface(mli.as_path(), source_text, sema_cfg, Some(fs))?
                }
            };
            Ok(Fc1Execution {
                stdout,
                stderr: format_warnings(&warnings),
            })
        }
        FrontendPhase::EmitCmi => {
            let typed = typecheck_unit(input, source_text, sema_cfg, fs)?;
            let mut stdout = emit_verified_cmi(&typed, input.as_path(), sema_cfg, Some(fs))?;
            if !stdout.is_empty() {
                stdout.push(char::from(0x0A));
            }
            Ok(Fc1Execution {
                stdout,
                stderr: format_warnings(&typed.warnings),
            })
        }
        FrontendPhase::EmitHloml => {
            let (verified, warnings) = match input {
                Fc1SourceInput::Implementation(ml) => lower_implementation_to_hloml(
                    ml.as_path(),
                    source_text,
                    sema_cfg,
                    Some(fs),
                    backend,
                )?,
                Fc1SourceInput::Interface(mli) => lower_interface_to_hloml(
                    mli.as_path(),
                    source_text,
                    sema_cfg,
                    Some(fs),
                    backend,
                )?,
            };
            Ok(Fc1Execution {
                stdout: verified.as_str().to_owned(),
                stderr: format_warnings(&warnings),
            })
        }
        FrontendPhase::EmitOml | FrontendPhase::EmitLlvmDialect => {
            run_midend_lowering_phase(phase, None, input, source_text, sema_cfg, fs, backend)
        }
    }
}

/// Lowers a `.ml` or `.mli` unit through `hloml` into verified `oml` or MLIR `llvm` dialect IR.
///
/// # Arguments
/// * `phase` - [`FrontendPhase::EmitOml`] or [`FrontendPhase::EmitLlvmDialect`].
/// * `gc_override` - Optional explicit [`GcRootLoweringMode`] for `-emit-llvm-dialect`.
/// * `input` - Validated [`Fc1SourceInput`].
/// * `source_text` - UTF-8 source buffer.
/// * `sema_cfg` - [`SemaConfig`].
/// * `fs` - [`FsPort`] implementation.
/// * `backend` - [`MlirBackendPort`] implementation.
///
/// # Returns
/// [`Fc1Execution`] containing verified MLIR `stdout` and semantic warning `stderr`.
///
/// # Errors
/// Returns an [`OlangError`] on semantic or MLIR lowering/verification failure.
fn run_midend_lowering_phase(
    phase: FrontendPhase,
    gc_override: Option<GcRootLoweringMode>,
    input: &Fc1SourceInput,
    source_text: &str,
    sema_cfg: &SemaConfig,
    fs: &dyn FsPort,
    backend: &mut dyn MlirBackendPort,
) -> OlangResult<Fc1Execution> {
    let typed = typecheck_unit(input, source_text, sema_cfg, fs)?;
    let imported = ImportedOcmxTable::load_from_include_dirs(
        &sema_cfg.include_dirs,
        fs,
        None,
        CrossModuleInlineMode::Disabled,
    )?;
    let (hloml_spec, _) = lower_typed_module_with_ocmx(&typed, &imported)?;
    let verified = if phase == FrontendPhase::EmitOml {
        lower_hloml_spec_to_oml(&typed.unit_name, &hloml_spec, backend)?
    } else if let Some(gc_mode) = gc_override {
        lower_hloml_spec_to_llvm_dialect_with_mode(&typed.unit_name, &hloml_spec, gc_mode, backend)?
    } else {
        lower_hloml_spec_to_llvm_dialect(&typed.unit_name, &hloml_spec, backend)?
    };
    Ok(Fc1Execution {
        stdout: verified.as_str().to_owned(),
        stderr: format_warnings(&typed.warnings),
    })
}

/// Executes an [`Fc1Command`] and returns its `stdout` string.
///
/// # Arguments
/// * `cmd` - Validated [`Fc1Command`].
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Phase `stdout` output string.
///
/// # Errors
/// Returns an [`OlangError`] on I/O, lexical, syntax, semantic, or unimplemented-phase failures.
pub fn execute_fc1(cmd: &Fc1Command, fs: &dyn FsPort) -> OlangResult<String> {
    execute_fc1_full(cmd, fs).map(|exec| exec.stdout)
}
