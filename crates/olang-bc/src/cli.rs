// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Command-line driver for `olang-bc` (`olangc`, `olangrun`, `olang-repl`, and `olang-debug`).
//!
//! Supports both `argv[0]` binary-alias dispatch (`olangc`, `olangrun`, `olang-repl`, `olang-debug`)
//! and unified `olang-bc <subcommand>` invocation backed by hexagonal [`olang_ports::fs::FsPort`] I/O.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;
use olang_sema::{
    SemaConfig, check_interface, cmi::CompiledInterface, emit_verified_cmi,
    types::format_digest_hex,
};

use crate::{
    bytecode::{BytecodeArtifact, BytecodeUnit},
    compiler::{check_bc_implementation, compile_source_to_unit, compile_typed_module},
    debugger::{DebugCommandOutcome, TimeTravelDebugger},
    repl::{ReplOutcome, ReplSession},
    vm::{DEFAULT_VM_FUEL, Vm},
};

/// Package version string printed by `--version`.
pub const OLANG_BC_VERSION: &str = "olang-bc 0.0.2 (OCaml 5.5.2 clean-room bytecode)";

/// Bytecode compiler output mode (`-c`, `-a`, or linked standalone executable).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompileLinkMode {
    /// Compile single `.ml` -> `.ocmo` (+ `.ocmi`) or `.mli` -> `.ocmi` (`-c`).
    CompileOnly,
    /// Package compiled units into a `.ocma` bytecode library archive (`-a`).
    ArchiveLibrary,
    /// Link compiled units into a standalone `#!` bytecode executable (default).
    Executable,
}

/// Parsed command for the `olang-bc` CLI suite.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BcCommand {
    /// Print `--version` banner.
    ShowVersion,
    /// `olangc`: compile/archive/link OCaml 5.5 `.mli`, `.ml`, `.ocmo`, and `.ocma` files.
    Compile {
        /// Output mode (`-c`, `-a`, or executable).
        mode: CompileLinkMode,
        /// Ordered `-I <dir>` search directories.
        include_dirs: Vec<PathBuf>,
        /// Optional `-o <path>` output target.
        output: Option<PathBuf>,
        /// Input source/bytecode paths.
        inputs: Vec<PathBuf>,
    },
    /// `olangrun`: execute a compiled bytecode artifact or `#!` / `.ml` script.
    Run {
        /// Target bytecode file or `.ml` script path.
        target: PathBuf,
        /// Ordered `-I <dir>` search directories (for `.ml` script execution).
        include_dirs: Vec<PathBuf>,
        /// Maximum VM step fuel budget.
        fuel: u64,
    },
    /// `olang-repl`: evaluate an interactive/scripted toplevel session.
    Repl {
        /// Ordered `-I <dir>` search directories.
        include_dirs: Vec<PathBuf>,
        /// Inline `-e <phrase>` expressions/directives.
        eval_phrases: Vec<String>,
        /// Optional script file to evaluate.
        script_file: Option<PathBuf>,
    },
    /// `olang-debug`: run the checkpoint time-travel debugger on a bytecode or `.ml` target.
    Debug {
        /// Target `.ocmo`, executable, or `.ml` path.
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
    /// `olangc` bytecode compiler/linker.
    Olangc,
    /// `olangrun` portable bytecode VM runner.
    Olangrun,
    /// `olang-repl` interactive toplevel.
    OlangRepl,
    /// `olang-debug` time-travel debugger.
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
    let argv0 = env_args.first().map_or("olang-bc", String::as_str);
    let tail = env_args.get(1..).unwrap_or(&[]);
    let cmd = BcCommand::parse_with_argv0(argv0, tail)?;
    execute_bc_command(&cmd, stdin_fallback, fs)
}

impl BcCommand {
    /// Parses CLI arguments given `argv0` (binary path/name) and remaining `args`.
    ///
    /// # Arguments
    /// * `argv0` - Invoked executable name (`olang-bc`, `olangc`, `olangrun`, `olang-repl`, `olang-debug`).
    /// * `args` - Arguments after `argv0`.
    ///
    /// # Returns
    /// Validated [`BcCommand`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] on unknown subcommands, missing flag values, or missing inputs.
    pub fn parse_with_argv0(argv0: &str, args: &[String]) -> OlangResult<Self> {
        if args.iter().any(|a| a == "--version" || a == "-version") {
            return Ok(Self::ShowVersion);
        }
        let stem = Path::new(argv0)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("olang-bc");
        let (persona, rest) = if let Some(p) = resolve_persona_name(stem) {
            (p, args)
        } else {
            let Some(sub) = args.first() else {
                return Err(OlangError::CliUsage {
                    tool: "olang-bc",
                    message: String::from(
                        "expected subcommand: compile (olangc), run (olangrun), repl, or debug",
                    ),
                });
            };
            let Some(p) = resolve_persona_name(sub) else {
                return Err(OlangError::CliUsage {
                    tool: "olang-bc",
                    message: format!("unknown subcommand '{sub}'"),
                });
            };
            (p, args.get(1..).unwrap_or(&[]))
        };
        match persona {
            ToolPersona::Olangc => parse_olangc_args(rest),
            ToolPersona::Olangrun => parse_olangrun_args(rest),
            ToolPersona::OlangRepl => parse_repl_args(rest),
            ToolPersona::OlangDebug => parse_debug_args(rest),
        }
    }
}

/// Maps an `argv[0]` stem or subcommand token to a [`ToolPersona`].
///
/// # Arguments
/// * `token` - Executable stem or subcommand string.
///
/// # Returns
/// `Some(ToolPersona)` if recognized.
fn resolve_persona_name(token: &str) -> Option<ToolPersona> {
    match token {
        "olangc" | "compile" => Some(ToolPersona::Olangc),
        "olangrun" | "run" => Some(ToolPersona::Olangrun),
        "olang-repl" | "repl" => Some(ToolPersona::OlangRepl),
        "olang-debug" | "debug" => Some(ToolPersona::OlangDebug),
        _ => None,
    }
}

/// Parses `olangc` compiler flags (`-c`, `-a`, `-I <dir>`, `-o <out>`, `<inputs...>`).
///
/// # Arguments
/// * `args` - Argument slice.
///
/// # Returns
/// [`BcCommand::Compile`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on invalid flags or empty inputs.
fn parse_olangc_args(args: &[String]) -> OlangResult<BcCommand> {
    let mut mode = CompileLinkMode::Executable;
    let mut include_dirs = Vec::new();
    let mut output = None;
    let mut inputs = Vec::new();
    let mut i: usize = 0;
    while let Some(arg) = args.get(i) {
        match arg.as_str() {
            "-c" => mode = CompileLinkMode::CompileOnly,
            "-a" => mode = CompileLinkMode::ArchiveLibrary,
            "-I" => {
                let dir = next_arg_val("olangc", "-I", args, i)?;
                include_dirs.push(PathBuf::from(dir));
                i = i.saturating_add(1);
            }
            "-o" => {
                let out = next_arg_val("olangc", "-o", args, i)?;
                output = Some(PathBuf::from(out));
                i = i.saturating_add(1);
            }
            s if s.starts_with('-') => {
                return Err(OlangError::CliUsage {
                    tool: "olangc",
                    message: format!("unknown flag '{s}'"),
                });
            }
            path => inputs.push(PathBuf::from(path)),
        }
        i = i.saturating_add(1);
    }
    if inputs.is_empty() {
        return Err(OlangError::CliUsage {
            tool: "olangc",
            message: String::from("at least one input file (.mli, .ml, .ocmo, .ocma) is required"),
        });
    }
    Ok(BcCommand::Compile {
        mode,
        include_dirs,
        output,
        inputs,
    })
}

/// Parses `olangrun` flags (`-I <dir>`, `--fuel <n>`, `<target>`).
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
    let mut fuel = DEFAULT_VM_FUEL;
    let mut target: Option<PathBuf> = None;
    let mut i: usize = 0;
    while let Some(arg) = args.get(i) {
        match arg.as_str() {
            "-I" => {
                let dir = next_arg_val("olangrun", "-I", args, i)?;
                include_dirs.push(PathBuf::from(dir));
                i = i.saturating_add(1);
            }
            "--fuel" => {
                let raw = next_arg_val("olangrun", "--fuel", args, i)?;
                fuel = raw.parse::<u64>().map_err(|_| OlangError::CliUsage {
                    tool: "olangrun",
                    message: format!("invalid --fuel integer '{raw}'"),
                })?;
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
        fuel,
    })
}

/// Parses `olang-repl` flags (`-I <dir>`, `-e <phrase>`, `[script.ml]`).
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
    let mut eval_phrases = Vec::new();
    let mut script_file = None;
    let mut i: usize = 0;
    while let Some(arg) = args.get(i) {
        match arg.as_str() {
            "-I" => {
                let dir = next_arg_val("olang-repl", "-I", args, i)?;
                include_dirs.push(PathBuf::from(dir));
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
        eval_phrases,
        script_file,
    })
}

/// Parses `olang-debug` flags (`-I <dir>`, `-e <cmds>`, `<target>`).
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
                include_dirs.push(PathBuf::from(dir));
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
            message: String::from("missing target .ocmo or .ml file"),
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

/// Executes a parsed [`BcCommand`] against `fs`.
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
    match cmd {
        BcCommand::ShowVersion => Ok(BcCliExecution {
            stdout: format!("{OLANG_BC_VERSION}\n"),
            stderr: String::new(),
        }),
        BcCommand::Compile {
            mode,
            include_dirs,
            output,
            inputs,
        } => exec_compile(*mode, include_dirs, output.as_deref(), inputs, fs),
        BcCommand::Run {
            target,
            include_dirs,
            fuel,
        } => exec_run(target, include_dirs, *fuel, fs),
        BcCommand::Repl {
            include_dirs,
            eval_phrases,
            script_file,
        } => exec_repl(
            include_dirs,
            eval_phrases,
            script_file.as_deref(),
            stdin_fallback,
            fs,
        ),
        BcCommand::Debug {
            target,
            include_dirs,
            commands,
        } => exec_debug(target, include_dirs, commands, stdin_fallback, fs),
    }
}

/// Implements `olangc` compilation (`-c`, `-a`, and executable linking).
///
/// # Arguments
/// * `mode` - [`CompileLinkMode`].
/// * `include_dirs` - `-I` search directories.
/// * `output` - Optional `-o` path.
/// * `inputs` - Ordered input paths.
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
    fs: &dyn FsPort,
) -> OlangResult<BcCliExecution> {
    let mut stderr = String::new();
    if mode == CompileLinkMode::CompileOnly {
        for input in inputs {
            let ext = input.extension().and_then(|e| e.to_str()).unwrap_or("");
            let src = fs.read_to_string(input)?;
            if ext == "mli" {
                let cmi_out =
                    output.map_or_else(|| input.with_extension("ocmi"), Path::to_path_buf);
                let cfg = SemaConfig {
                    include_dirs: include_dirs.to_vec(),
                    emit_ocmi_output: Some(cmi_out),
                };
                let typed = check_interface(input, &src, &cfg, Some(fs))?;
                let _ = emit_verified_cmi(&typed, input, &cfg, Some(fs))?;
            } else {
                let ocmo_out =
                    output.map_or_else(|| input.with_extension("ocmo"), Path::to_path_buf);
                let cmi_out = ocmo_out.with_extension("ocmi");
                let cfg = SemaConfig {
                    include_dirs: include_dirs.to_vec(),
                    emit_ocmi_output: Some(cmi_out),
                };
                let typed = check_bc_implementation(input, &src, &cfg, Some(fs))?;
                for w in &typed.warnings {
                    let _ = writeln!(stderr, "{}", w.format_line());
                }
                let _ = emit_verified_cmi(&typed, input, &cfg, Some(fs))?;
                let unit = compile_typed_module(&typed, input)?;
                fs.write_bytes(&ocmo_out, &unit.encode_ocmo_bytes())?;
            }
        }
        return Ok(BcCliExecution {
            stdout: String::new(),
            stderr,
        });
    }

    let mut units = Vec::new();
    for input in inputs {
        load_or_compile_input_units(input, include_dirs, fs, &mut stderr, &mut units)?;
    }
    let out_path = output.map_or_else(
        || {
            if mode == CompileLinkMode::ArchiveLibrary {
                PathBuf::from("library.ocma")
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

/// Loads `.ocmo`/`.ocma` units or compiles a `.ml` input into `units` (emitting `.ocmi` into memory/disk).
///
/// # Arguments
/// * `input` - Input `.ml`, `.mli`, `.ocmo`, or `.ocma` path.
/// * `include_dirs` - `-I` search directories.
/// * `fs` - [`FsPort`].
/// * `stderr` - Compiler warning buffer.
/// * `units` - Destination [`BytecodeUnit`] vector.
///
/// # Errors
/// Returns [`OlangError`] on unsupported extension, I/O error, or compilation failure.
fn load_or_compile_input_units(
    input: &Path,
    include_dirs: &[PathBuf],
    fs: &dyn FsPort,
    stderr: &mut String,
    units: &mut Vec<BytecodeUnit>,
) -> OlangResult<()> {
    let ext = input.extension().and_then(|e| e.to_str()).unwrap_or("");
    match ext {
        "ocmo" | "ocma" => {
            let bytes = fs.read_bytes(input)?;
            let art = BytecodeArtifact::decode_bytes(input, &bytes)?;
            units.extend(art.into_units());
            Ok(())
        }
        "ml" => {
            let src = fs.read_to_string(input)?;
            let cfg = SemaConfig {
                include_dirs: include_dirs.to_vec(),
                emit_ocmi_output: None,
            };
            let typed = check_bc_implementation(input, &src, &cfg, Some(fs))?;
            for w in &typed.warnings {
                let _ = writeln!(stderr, "{}", w.format_line());
            }
            units.push(compile_typed_module(&typed, input)?);
            Ok(())
        }
        _ => Err(OlangError::CliUsage {
            tool: "olangc",
            message: format!("unsupported link input '{}'", input.display()),
        }),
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

/// Implements `olangrun` on either a binary `OLANGBC\x01` artifact or a `.ml` / `#!` source script.
///
/// # Arguments
/// * `target` - Target file path.
/// * `include_dirs` - `-I` search directories.
/// * `fuel` - VM step fuel limit.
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
    fuel: u64,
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
        };
        vec![compile_source_to_unit(target, &src, &cfg, Some(fs))?]
    };

    let mut vm = Vm::new()?;
    vm.set_fuel_limit(fuel);
    let _ = vm.eval_units(units)?;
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

/// Implements `olang-repl` execution over `-e` phrases, an optional script file, or fallback text.
///
/// # Arguments
/// * `include_dirs` - `-I` search directories.
/// * `eval_phrases` - Inline `-e` phrases.
/// * `script_file` - Optional `.ml` script path.
/// * `stdin_fallback` - Fallback toplevel input when neither `-e` nor `script_file` is supplied.
/// * `fs` - [`FsPort`].
///
/// # Returns
/// [`BcCliExecution`].
///
/// # Errors
/// Returns [`OlangError`] on phrase evaluation errors.
fn exec_repl(
    include_dirs: &[PathBuf],
    eval_phrases: &[String],
    script_file: Option<&Path>,
    stdin_fallback: &str,
    fs: &dyn FsPort,
) -> OlangResult<BcCliExecution> {
    let mut session = ReplSession::new()?;
    for dir in include_dirs {
        session.add_include_dir(dir.clone());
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

/// Implements `olang-debug` scripted/interactive time-travel debugging.
///
/// # Arguments
/// * `target` - Bytecode or `.ml` path.
/// * `include_dirs` - `-I` search directories.
/// * `commands` - `-e` debugger commands.
/// * `stdin_fallback` - Fallback debugger commands separated by newlines.
/// * `fs` - [`FsPort`].
///
/// # Returns
/// [`BcCliExecution`].
///
/// # Errors
/// Returns [`OlangError`] on load, compile, or invalid command failure.
fn exec_debug(
    target: &Path,
    include_dirs: &[PathBuf],
    commands: &[String],
    stdin_fallback: &str,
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
        };
        vec![compile_source_to_unit(target, &src, &cfg, Some(fs))?]
    };
    let mut dbg = TimeTravelDebugger::new(units)?;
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
