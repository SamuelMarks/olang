// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Frontend phase driver (`olang-fc1`, modeled on LLVM Flang's `flang -fc1`).
//!
//! Executes preprocessing (`-E`), UTF-8 lexical tokenization (`-dump-tokens`), canonical
//! AST unparsing (`-fdebug-unparse`), OCaml 5.5.2 semantic type-checking (`-fsyntax-only`),
//! resolved symbol table dumping (`-fdebug-dump-symbols`), `.ocmi` compiled interface
//! emission (`-emit-cmi`), `hloml` lowering (`-emit-hloml`), `oml` lowering (`-emit-oml`),
//! and MLIR `llvm` dialect lowering with GC frametables (`-emit-llvm-dialect`).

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
    process::{OSProcessRunner, ProcessPort},
};
use olang_sema::{
    SemaConfig, TypedModule, check_implementation, check_interface, checker::SemaDiagnostic,
    dump_symbols_implementation, dump_symbols_interface, emit_verified_cmi,
};
use olang_syntax::{
    lexer::tokenize_and_format,
    preprocess::{PreprocessConfig, preprocess_source},
    unparse::{parse_and_unparse_implementation, parse_and_unparse_interface},
};
use olang_types::{
    compiler::TargetTriple,
    modes::FrontendPhase,
    paths::{OcamlInterfacePath, OcamlSourcePath},
};

pub use olang_syntax::deriving;
pub use olang_syntax::deriving::expand_builtin_deriving;
pub use olang_syntax::ppx::{
    PpxBinaryBridgePolicy, PpxInputOrigin, PpxLocationDirective, PpxStageOptions, PpxSyntaxKind,
    convert_binary_ast_to_source, convert_binary_ast_to_source_with_bridge,
    decode_ppx_output_payload, detect_binary_ast_magic, is_binary_ast_magic_rejection,
    load_filtered_source, load_filtered_source_with_cookies, parse_ppx_cookie,
    resolve_ocaml_ast_bridge_cmd, resolve_ppx_binary_bridge_policy, run_ppx_pipeline,
    run_ppx_pipeline_with_cookies, run_ppx_pipeline_with_options, split_shell_words,
};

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

/// External `-pp`, `-ppx`, and `--cookie` filter configuration attached to an [`Fc1Command`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Fc1FilterOptions {
    /// Optional `-pp <cmd>` external text preprocessor command.
    pub pp_cmd: Option<String>,
    /// Ordered `-ppx <cmd>` external AST rewriter commands.
    pub ppx_cmds: Vec<String>,
    /// Ordered `--cookie <key=expr>` PPX cookie bindings `(key, expr)`.
    pub cookies: Vec<(String, String)>,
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

/// Outcome of probing a CLI token against `-pp`, `-ppx`, and `--cookie` filter flags.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fc1FilterFlagOutcome {
    /// Flag (and any trailing value) was parsed into [`Fc1FilterOptions`].
    Consumed,
    /// Token is not a `-pp`, `-ppx`, or `--cookie` flag.
    NotFilterFlag,
}

/// Attempts to parse `-pp`, `-ppx`, `--cookie`, or `--cookie=` into `filters`.
///
/// # Arguments
/// * `arg` - Current CLI flag token.
/// * `iter` - Remaining CLI argument iterator.
/// * `filters` - Mutable [`Fc1FilterOptions`] accumulator.
///
/// # Returns
/// [`Fc1FilterFlagOutcome::Consumed`] when `arg` was handled, [`Fc1FilterFlagOutcome::NotFilterFlag`] otherwise.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on missing or malformed `-pp`, `-ppx`, or `--cookie` arguments.
fn try_parse_fc1_filter_flag<'a>(
    arg: &str,
    iter: &mut impl Iterator<Item = &'a String>,
    filters: &mut Fc1FilterOptions,
) -> OlangResult<Fc1FilterFlagOutcome> {
    if arg == "-pp" {
        let raw_pp = take_str_arg("-pp", iter)?;
        let _ = split_shell_words("olang-fc1", raw_pp)?;
        filters.pp_cmd = Some(raw_pp.to_owned());
        Ok(Fc1FilterFlagOutcome::Consumed)
    } else if arg == "-ppx" {
        let raw_ppx = take_str_arg("-ppx", iter)?;
        let _ = split_shell_words("olang-fc1", raw_ppx)?;
        filters.ppx_cmds.push(raw_ppx.to_owned());
        Ok(Fc1FilterFlagOutcome::Consumed)
    } else if arg == "--cookie" {
        let raw_cookie = take_str_arg("--cookie", iter)?;
        filters
            .cookies
            .push(parse_ppx_cookie("olang-fc1", raw_cookie)?);
        Ok(Fc1FilterFlagOutcome::Consumed)
    } else if let Some(raw_cookie) = arg.strip_prefix("--cookie=") {
        filters
            .cookies
            .push(parse_ppx_cookie("olang-fc1", raw_cookie)?);
        Ok(Fc1FilterFlagOutcome::Consumed)
    } else {
        Ok(Fc1FilterFlagOutcome::NotFilterFlag)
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
            if try_parse_fc1_filter_flag(arg, &mut iter, &mut filters)?
                == Fc1FilterFlagOutcome::Consumed
            {
                continue;
            }
            if arg == "-I" {
                include_dirs.push(take_path_arg("-I", &mut iter)?);
            } else if arg == "-o" {
                output_path = Some(take_path_arg("-o", &mut iter)?);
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
        if filters.pp_cmd.is_some() || !filters.ppx_cmds.is_empty() || !filters.cookies.is_empty() {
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

/// Executes `Fc1Command::EmitHlomlStackAlloc` after preprocessing `input`.
///
/// # Arguments
/// * `input` - Validated `.ml` or `.mli` input path.
/// * `include_dirs` - `-I <dir>` search directories.
/// * `filters` - `-pp`, `-ppx`, and `--cookie` filter configuration.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
/// * `backend` - [`MlirBackendPort`] implementation.
///
/// # Returns
/// [`Fc1Execution`] with verified `hloml` stack-allocation IR and warnings.
///
/// # Errors
/// Returns [`OlangError`] on preprocessing, typing, or MLIR verification failure.
fn execute_emit_hloml_stack_alloc(
    input: &Fc1SourceInput,
    include_dirs: &[PathBuf],
    filters: &Fc1FilterOptions,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
    backend: &mut dyn MlirBackendPort,
) -> OlangResult<Fc1Execution> {
    let source_text = load_filtered_source_with_cookies(
        input.as_path(),
        input.syntax_kind(),
        filters.pp_cmd.as_deref(),
        &filters.ppx_cmds,
        &filters.cookies,
        fs,
        runner,
    )?;
    let sema_cfg = SemaConfig {
        include_dirs: include_dirs.to_vec(),
        emit_ocmi_output: None,
        ..SemaConfig::default()
    };
    let typed = typecheck_unit(input, &source_text, &sema_cfg, fs)?;
    let imported = ImportedOcmxTable::load_from_include_dirs(
        &sema_cfg.include_dirs,
        fs,
        None,
        CrossModuleInlineMode::Disabled,
    )?;
    let (hloml_spec, _) = lower_typed_module_with_ocmx(&typed, &imported)?;
    let verified = lower_hloml_spec_with_stack_alloc(&typed.unit_name, &hloml_spec, backend)?;
    Ok(Fc1Execution {
        stdout: verified.as_str().to_owned(),
        stderr: format_warnings(&typed.warnings),
    })
}

/// Internal implementation of [`execute_fc1_with_ports`] tracking accumulated `-pp` / `-ppx` filters.
///
/// # Arguments
/// * `cmd` - Validated [`Fc1Command`].
/// * `filters` - Accumulated [`Fc1FilterOptions`].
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
            let source_text = load_filtered_source_with_cookies(
                input.as_path(),
                input.syntax_kind(),
                filters.pp_cmd.as_deref(),
                &filters.ppx_cmds,
                &filters.cookies,
                fs,
                runner,
            )?;
            let sema_cfg = SemaConfig {
                include_dirs: include_dirs.clone(),
                emit_ocmi_output: output_path.clone(),
                ..SemaConfig::default()
            };
            run_fc1_phase(*phase, input, &source_text, &sema_cfg, fs, backend)
        }
        Fc1Command::EmitHlomlStackAlloc {
            input,
            include_dirs,
        } => execute_emit_hloml_stack_alloc(input, include_dirs, filters, fs, runner, backend),
        Fc1Command::EmitLlvmDialectWithGc {
            gc_mode,
            input,
            include_dirs,
        } => {
            let source_text = load_filtered_source_with_cookies(
                input.as_path(),
                input.syntax_kind(),
                filters.pp_cmd.as_deref(),
                &filters.ppx_cmds,
                &filters.cookies,
                fs,
                runner,
            )?;
            let sema_cfg = SemaConfig {
                include_dirs: include_dirs.clone(),
                emit_ocmi_output: None,
                ..SemaConfig::default()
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
