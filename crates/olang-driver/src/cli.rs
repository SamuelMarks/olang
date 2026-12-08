// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed command-line argument parser for the top-level `olang` compiler driver.

use std::path::{Path, PathBuf};

use olang_codegen::{DebugInfoMode, LtoMode};
use olang_error::{OlangError, OlangResult};
use olang_types::{
    compiler::{
        DriverOutputKind, MsvcCrtLinkage, OptimizationLevel, PgoMode, TargetCpuPolicy, TargetTriple,
    },
    paths::NonEmptyText,
};

/// Policy governing whether `stdlib` is automatically opened and linked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StdlibLinkMode {
    /// Automatically include and link the clean-room `stdlib` archive (default).
    #[default]
    LinkStdlib,
    /// Omit automatic `stdlib` search path and archive linking (`-nostdlib`).
    NoStdlib,
}

/// Explicit `-fuse-ld=<flavor>` CLI linker override on COFF/PE targets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LinkerOverride {
    /// Prefer LLVM `lld-link.exe` with automatic `link.exe` fallback when LTO is disabled (default).
    #[default]
    Auto,
    /// Require LLVM `lld-link.exe` (`-fuse-ld=lld`).
    ForceLld,
    /// Require Microsoft Visual C++ `link.exe` (`-fuse-ld=link`, incompatible with LTO).
    ForceMsvcLink,
}

impl LinkerOverride {
    /// Parses a `-fuse-ld=<value>` token into a [`LinkerOverride`].
    ///
    /// # Arguments
    /// * `raw` - Value following `-fuse-ld=`.
    ///
    /// # Returns
    /// Parsed [`LinkerOverride`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `raw` is not `"lld"`, `"lld-link"`, or `"link"`.
    pub fn from_cli_value(raw: &str) -> OlangResult<Self> {
        match raw {
            "lld" | "lld-link" => Ok(Self::ForceLld),
            "link" => Ok(Self::ForceMsvcLink),
            other => Err(OlangError::CliUsage {
                tool: "olang",
                message: format!("expected -fuse-ld=lld or -fuse-ld=link, got '{other}'"),
            }),
        }
    }
}

/// Records how `OlangDriverArgs::debug_info` was requested on the CLI.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DebugFlagOrigin {
    /// Debug info was left disabled or explicitly pinned via `-gcodeview` / `-gdwarf-4`.
    #[default]
    ExplicitMode,
    /// Generic `-g` was passed and should select `CodeViewPdb` on COFF/PE or `DwarfLineTables` on ELF/Mach-O.
    AutoFromDashG,
}

/// Companion OCaml 5.5.2 system library requested via `.cmxa` or `.cma` archive inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CompanionLibrary {
    /// System call library (`unix.cmxa` / `unix.cma`).
    Unix,
    /// Regular-expression library (`str.cmxa` / `str.cma`).
    Str,
    /// Threads compatibility alias (`threads.cmxa` / `threads.cma`).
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
    /// Precompiled native object or static archive (`.o`, `.a`, `.obj`, or `.lib`).
    NativeObject(PathBuf),
    /// Companion system library archive (`unix.cmxa`, `str.cmxa`, `threads.cmxa`, `runtime_events.cmxa`).
    CompanionArchive(CompanionLibrary),
}

impl DriverInput {
    /// Classifies a single positional CLI argument by case-insensitive filename/extension.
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
        let lower_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match lower_name.as_str() {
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
        let lower_ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);
        match lower_ext.as_deref() {
            Some("mli") => Ok(Self::Interface(path.to_path_buf())),
            Some("ml") => Ok(Self::Implementation(path.to_path_buf())),
            Some("c") => Ok(Self::CSource(path.to_path_buf())),
            Some("o" | "a" | "obj" | "lib") => Ok(Self::NativeObject(path.to_path_buf())),
            _ => Err(OlangError::CliUsage {
                tool: "olang",
                message: format!(
                    "unsupported input file '{raw}' (expected .mli, .ml, .c, .o, .a, .obj, .lib, or companion .cmxa/.cma)"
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
    /// Optional explicit `--target <triple>` cross/target override.
    pub target_triple: Option<TargetTriple>,
    /// Ordered `-I <dir>` `.ocmi` interface search directories.
    pub include_dirs: Vec<PathBuf>,
    /// Whether `stdlib` is automatically included and linked.
    pub stdlib_mode: StdlibLinkMode,
    /// Optimization pipeline level (`-O0`..`-O3`, default `O2`).
    pub opt_level: OptimizationLevel,
    /// Debug metadata mode (`-g`, `-gcodeview`, `-gdwarf-4`).
    pub debug_info: DebugInfoMode,
    /// Whether `debug_info` should auto-adapt to the resolved target triple (`-g`).
    pub debug_origin: DebugFlagOrigin,
    /// Link-Time Optimization mode (`-flto=thin`, `-flto` / `-flto=full`, `-fno-lto`).
    pub lto_mode: LtoMode,
    /// Target CPU microarchitecture vectorization/atomics policy (`-march=` / `-mcpu=`).
    pub cpu_policy: TargetCpuPolicy,
    /// Profile-Guided Optimization mode (`-fprofile-generate` / `-fprofile-use`).
    pub pgo_mode: PgoMode,
    /// Explicit COFF linker override (`-fuse-ld=lld` / `-fuse-ld=link`).
    pub linker_override: LinkerOverride,
    /// Windows MSVC CRT linkage mode (`-mscrt=md` / `-mscrt=mt`, default `DynamicMd`).
    pub msvc_crt: MsvcCrtLinkage,
    /// Optional `-w <spec>` warning filter specification.
    pub warning_spec: Option<String>,
    /// Optional `-warn-error <spec>` fatal warning specification.
    pub warn_error_spec: Option<String>,
    /// Optional `-pp <cmd>` external source preprocessor command.
    pub preprocessor_cmd: Option<String>,
    /// Ordered positional inputs.
    pub inputs: Vec<DriverInput>,
}

impl OlangDriverArgs {
    /// Resolves the active [`DebugInfoMode`] for `triple`, adapting generic `-g` to `CodeViewPdb` on COFF/PE.
    ///
    /// # Arguments
    /// * `triple` - Resolved target [`TargetTriple`].
    ///
    /// # Returns
    /// Effective [`DebugInfoMode`] for `triple`.
    #[must_use]
    pub fn effective_debug_info(&self, triple: &TargetTriple) -> DebugInfoMode {
        match self.debug_origin {
            DebugFlagOrigin::ExplicitMode => self.debug_info,
            DebugFlagOrigin::AutoFromDashG => DebugInfoMode::default_for_g_flag(triple),
        }
    }
}

/// Top-level command parsed from `olang` CLI arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OlangDriverCommand {
    /// Print compiler version banner (`-version`, `--version`, or `-vnum`).
    ShowVersion,
    /// Execute compilation and/or native linking.
    Compile(Box<OlangDriverArgs>),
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

/// Parses `-march=<val>` and `-mcpu=<val>` flags into a [`TargetCpuPolicy`].
///
/// # Arguments
/// * `tok` - Raw CLI flag starting with `-march=` or `-mcpu=`.
///
/// # Returns
/// Validated [`TargetCpuPolicy`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if the CPU/architecture value is empty or unrecognized.
fn parse_cpu_policy_flag(tok: &str) -> OlangResult<TargetCpuPolicy> {
    if let Some(arch) = tok.strip_prefix("-march=") {
        return match arch {
            "native" => Ok(TargetCpuPolicy::HostNative),
            "x86-64-v3" => Ok(TargetCpuPolicy::X86_64V3Avx2Fma),
            "arm64-neon-lse" | "armv8.1-a" => Ok(TargetCpuPolicy::Arm64NeonLse),
            "generic" | "x86-64" => Ok(TargetCpuPolicy::GenericBaseline),
            other => Err(OlangError::CliUsage {
                tool: "olang",
                message: format!(
                    "unsupported -march value '{other}' (expected native, x86-64-v3, arm64-neon-lse, or generic)"
                ),
            }),
        };
    }
    let cpu_raw = tok.strip_prefix("-mcpu=").unwrap_or("");
    if cpu_raw == "native" {
        return Ok(TargetCpuPolicy::HostNative);
    }
    let validated = NonEmptyText::new(cpu_raw).map_err(|_| OlangError::CliUsage {
        tool: "olang",
        message: String::from("missing CPU identifier in '-mcpu='"),
    })?;
    Ok(TargetCpuPolicy::ExplicitCpu(validated))
}

/// Parses `-fprofile-generate[=<dir>]` and `-fprofile-use=<path>` into a [`PgoMode`].
///
/// # Arguments
/// * `tok` - Raw PGO CLI token.
///
/// # Returns
/// Parsed [`PgoMode`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if an `=` path value is empty.
fn parse_pgo_flag(tok: &str) -> OlangResult<PgoMode> {
    if tok == "-fprofile-generate" {
        return Ok(PgoMode::InstrumentGenerate(None));
    }
    if let Some(dir) = tok.strip_prefix("-fprofile-generate=") {
        if dir.trim().is_empty() {
            return Err(OlangError::CliUsage {
                tool: "olang",
                message: String::from("empty directory in '-fprofile-generate='"),
            });
        }
        return Ok(PgoMode::InstrumentGenerate(Some(PathBuf::from(dir))));
    }
    let prof = tok.strip_prefix("-fprofile-use=").unwrap_or("");
    if prof.trim().is_empty() {
        return Err(OlangError::CliUsage {
            tool: "olang",
            message: String::from("empty profile path in '-fprofile-use='"),
        });
    }
    Ok(PgoMode::ProfileUse(PathBuf::from(prof)))
}

/// Applies a codegen/linker optimization or target flag token onto `args`.
///
/// # Arguments
/// * `tok` - Current CLI flag token.
/// * `iter` - Remaining CLI argument iterator.
/// * `args` - Mutable [`OlangDriverArgs`] accumulator.
///
/// # Returns
/// `Ok(true)` if `tok` was consumed, `Ok(false)` if unrecognized.
///
/// # Errors
/// Returns [`OlangError`] on malformed flag values.
fn apply_extended_codegen_flag<'a>(
    tok: &str,
    iter: &mut impl Iterator<Item = &'a String>,
    args: &mut OlangDriverArgs,
) -> OlangResult<bool> {
    if tok == "--target" {
        let raw_triple = take_next_value("--target", iter)?;
        args.target_triple = Some(TargetTriple::new(raw_triple)?);
    } else if let Some(raw_triple) = tok.strip_prefix("--target=") {
        args.target_triple = Some(TargetTriple::new(raw_triple)?);
    } else if tok == "-g" {
        args.debug_info = DebugInfoMode::DwarfLineTables;
        args.debug_origin = DebugFlagOrigin::AutoFromDashG;
    } else if tok == "-gcodeview" {
        args.debug_info = DebugInfoMode::CodeViewPdb;
        args.debug_origin = DebugFlagOrigin::ExplicitMode;
    } else if tok == "-gdwarf-4" {
        args.debug_info = DebugInfoMode::DwarfLineTables;
        args.debug_origin = DebugFlagOrigin::ExplicitMode;
    } else if tok == "-flto=thin" {
        args.lto_mode = LtoMode::ThinLto;
    } else if matches!(tok, "-flto" | "-flto=full") {
        args.lto_mode = LtoMode::FullLto;
    } else if tok == "-fno-lto" {
        args.lto_mode = LtoMode::Disabled;
    } else if tok.starts_with("-march=") || tok.starts_with("-mcpu=") {
        args.cpu_policy = parse_cpu_policy_flag(tok)?;
    } else if tok == "-fprofile-generate"
        || tok.starts_with("-fprofile-generate=")
        || tok.starts_with("-fprofile-use=")
    {
        args.pgo_mode = parse_pgo_flag(tok)?;
    } else if let Some(ld_val) = tok.strip_prefix("-fuse-ld=") {
        args.linker_override = LinkerOverride::from_cli_value(ld_val)?;
    } else if let Some(crt_val) = tok.strip_prefix("-mscrt=") {
        args.msvc_crt = MsvcCrtLinkage::from_cli_value(crt_val)?;
    } else {
        return Ok(false);
    }
    Ok(true)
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
    /// Returns [`OlangError`] on unknown flags, missing flag values, invalid target triples, or empty inputs.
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
            target_triple: None,
            include_dirs: Vec::new(),
            stdlib_mode: StdlibLinkMode::LinkStdlib,
            opt_level: OptimizationLevel::O2,
            debug_info: DebugInfoMode::Disabled,
            debug_origin: DebugFlagOrigin::ExplicitMode,
            lto_mode: LtoMode::Disabled,
            cpu_policy: TargetCpuPolicy::GenericBaseline,
            pgo_mode: PgoMode::Disabled,
            linker_override: LinkerOverride::Auto,
            msvc_crt: MsvcCrtLinkage::DynamicMd,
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
            } else if apply_extended_codegen_flag(tok, &mut iter, &mut args)? {
                // Extended target/debug/LTO/CPU/PGO/MSVC flag applied.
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

        if let Some(triple) = &args.target_triple
            && args.debug_origin == DebugFlagOrigin::AutoFromDashG
        {
            args.debug_info = DebugInfoMode::default_for_g_flag(triple);
        }

        if args.inputs.is_empty() {
            return Err(OlangError::CliUsage {
                tool: "olang",
                message: String::from("no input files specified"),
            });
        }

        Ok(Self::Compile(Box::new(args)))
    }
}
