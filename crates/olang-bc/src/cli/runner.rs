// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Command execution engine for compilation, linking, VM runs, REPL, and debugger sessions.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::FsPort,
    process::OSProcessRunner,
    tty::{PhraseReadOutcome, ReadlineOutcome, TtyReadlinePort},
};
use olang_sema::{
    SemaConfig,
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

use super::{
    BcBinAnnotMode, BcCliExecution, BcCommand, BcCompileOptions, BcInputSyntax, BcSourceInput,
    CompileLinkMode, DEFAULT_STDLIB_WHERE, OCAML_STD_VERSION_NUM, OLANG_BC_VERSION,
};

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

/// Implements `olang-repl` / `ocaml` execution over `-e` phrases, a script file, fallback text, or `tty`.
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
