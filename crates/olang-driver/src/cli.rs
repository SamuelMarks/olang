// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed command-line argument parser for the top-level `olang` compiler driver.

use std::path::{Path, PathBuf};

use olang_codegen::{DebugInfoMode, LtoMode};
use olang_error::{OlangError, OlangResult};
use olang_types::{
    WasmBindingsMode, WasmEhMode, WasmExecModel, WasmFiberMode, WasmMemoryBounds,
    WasmMemorySharing, WasmOptMode, WasmPageCount, WasmStackBytes,
    compiler::{
        DriverOutputKind, MsvcCrtLinkage, OptimizationLevel, PgoMode, TargetAbiEnv,
        TargetArchFamily, TargetCpuPolicy, TargetTriple,
    },
    paths::NonEmptyText,
};

/// Default `wasm32-wasip1-threads` shared linear-memory maximum (`256 MiB` = `268,435,456` bytes).
pub const DEFAULT_WASM_SHARED_MAX_MEMORY_BYTES: u64 = 256 * 1024 * 1024;

/// Minimum `wasm32-wasip1-threads` shared linear-memory initial capacity (`16 MiB` = `16,777,216` bytes).
pub const DEFAULT_WASM_SHARED_MIN_INITIAL_BYTES: u64 = 16 * 1024 * 1024;

/// Policy governing whether `stdlib` is automatically opened and linked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DebugFlagOrigin {
    /// Debug info was left disabled or explicitly pinned via `-gcodeview` / `-gdwarf-4`.
    #[default]
    ExplicitMode,
    /// Generic `-g` was passed and should select `CodeViewPdb` on COFF/PE or `DwarfLineTables` on ELF/Mach-O/`WebAssembly`.
    AutoFromDashG,
}

/// Symbol export policy forwarded to `wasm-ld` (`--wasm-export` vs `--wasm-export-all`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WasmExportPolicy {
    /// Export only `_start`/`_initialize`, runtime helpers, `[@@wasm_export]`, and `--wasm-export=<sym>`.
    #[default]
    ExplicitOnly,
    /// Pass `--export-all` to `wasm-ld` (`--wasm-export-all`).
    ExportAll,
}

/// DWARF custom-section placement policy on `WebAssembly` (`--wasm-split-dwarf`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WasmDwarfSplitMode {
    /// Keep `.debug_*` custom sections inline inside `<out>.wasm` (when `-g` is active).
    #[default]
    InlineSections,
    /// Split `.debug_*` custom sections into `<out>.debug.wasm` and link via `external_debug_info`.
    SplitDebugFile,
}

/// Companion `WebAssembly` Text (`.wat`) emission policy (`--emit-wat`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WasmWatEmitMode {
    /// Do not emit a `.wat` disassembly file alongside `<out>.wasm`.
    #[default]
    Disabled,
    /// Emit `<stem>.wat` via `wasm2wat`, `wasm-tools print`, or `wasm-opt -S`.
    EmitWat,
}

/// Companion OCaml 5.5.2 system library requested via `.cmxa` or `.cma` archive inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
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
    /// Precompiled native/Wasm object or static archive (`.o`, `.a`, `.obj`, `.lib`, or `.wasm`).
    NativeObject(PathBuf),
    /// WASI Preview 2 WIT interface definition file (`.wit`).
    WitInterface(PathBuf),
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
            Some("o" | "a" | "obj" | "lib" | "wasm") => Ok(Self::NativeObject(path.to_path_buf())),
            Some("wit") => Ok(Self::WitInterface(path.to_path_buf())),
            _ => Err(OlangError::CliUsage {
                tool: "olang",
                message: format!(
                    "unsupported input file '{raw}' (expected .mli, .ml, .c, .o, .a, .obj, .lib, .wasm, .wit, or companion .cmxa/.cma)"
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
    /// Optional `WebAssembly` execution model override (`--wasm-exec-model=command|reactor`).
    pub wasm_exec_model: Option<WasmExecModel>,
    /// Optional `WebAssembly` initial linear-memory byte size (`--wasm-initial-memory=<bytes>`).
    pub wasm_initial_memory_bytes: Option<u64>,
    /// Optional `WebAssembly` maximum linear-memory byte size (`--wasm-max-memory=<bytes>`).
    pub wasm_max_memory_bytes: Option<u64>,
    /// Validated `WebAssembly` linear shadow-stack size (`--wasm-stack-size=<bytes>`, default `8 MiB`).
    pub wasm_stack_bytes: WasmStackBytes,
    /// Additional exported `WebAssembly` symbols (`--wasm-export=<symbol>`).
    pub wasm_exports: Vec<String>,
    /// Symbol export policy (`ExplicitOnly` vs `ExportAll` via `--wasm-export-all`).
    pub wasm_export_policy: WasmExportPolicy,
    /// Post-link `Binaryen` `wasm-opt` optimization policy (`--wasm-opt` / `--no-wasm-opt`).
    pub wasm_opt_mode: WasmOptMode,
    /// OCaml 5 algebraic effect fiber strategy on `WebAssembly` (`--wasm-effects=auto|asyncify|wasmfx|trap`).
    pub wasm_fiber_mode: WasmFiberMode,
    /// OCaml exception unwinding strategy on `WebAssembly` (`--wasm-eh=native|asyncify`).
    pub wasm_eh_mode: WasmEhMode,
    /// DWARF custom-section split policy (`--wasm-split-dwarf`).
    pub wasm_dwarf_mode: WasmDwarfSplitMode,
    /// Host bindings emission mode (`--emit-js` / `--emit-bindings` / `--emit-wit`).
    pub wasm_bindings_mode: WasmBindingsMode,
    /// Companion `.wat` disassembly emission mode (`--emit-wat`).
    pub wasm_wat_mode: WasmWatEmitMode,
    /// Optional explicit WASI sysroot directory (`--wasi-sysroot=<dir>`).
    pub wasi_sysroot: Option<PathBuf>,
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

    /// Resolves the active [`WasmExecModel`] for `triple` (`Reactor` on freestanding, `Command` on WASI).
    ///
    /// # Arguments
    /// * `triple` - Resolved target [`TargetTriple`].
    ///
    /// # Returns
    /// Effective [`WasmExecModel`].
    #[must_use]
    pub fn effective_wasm_exec_model(&self, triple: &TargetTriple) -> WasmExecModel {
        self.wasm_exec_model
            .unwrap_or_else(|| WasmExecModel::default_for_abi(triple.abi_env()))
    }

    /// Validates `WebAssembly` initial/maximum linear-memory bounds and stack headroom for `triple`.
    ///
    /// # Arguments
    /// * `triple` - Target [`TargetTriple`].
    ///
    /// # Returns
    /// Validated [`WasmMemoryBounds`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if page multiples are violated, `initial <= stack_size`, or `initial > maximum`.
    pub fn effective_wasm_memory_bounds(
        &self,
        triple: &TargetTriple,
    ) -> OlangResult<WasmMemoryBounds> {
        let arch = triple.arch_family();
        let stack_b = self.wasm_stack_bytes.bytes();
        if let Some(explicit_init) = self.wasm_initial_memory_bytes
            && explicit_init <= stack_b
        {
            return Err(OlangError::CliUsage {
                tool: "olang",
                message: format!(
                    "--wasm-initial-memory ({explicit_init} bytes) must strictly exceed --wasm-stack-size ({stack_b} bytes)"
                ),
            });
        }
        if triple.abi_env() == TargetAbiEnv::WasiPreview1Threads {
            let max_b = self
                .wasm_max_memory_bytes
                .unwrap_or(DEFAULT_WASM_SHARED_MAX_MEMORY_BYTES);
            let default_init = stack_b
                .saturating_add(8 * 1024 * 1024)
                .max(DEFAULT_WASM_SHARED_MIN_INITIAL_BYTES);
            let init_b = self.wasm_initial_memory_bytes.unwrap_or(default_init);
            let init_pages = WasmPageCount::from_exact_bytes(init_b, arch)?;
            let max_pages = WasmPageCount::from_exact_bytes(max_b, arch)?;
            return WasmMemoryBounds::new(
                Some(init_pages),
                Some(max_pages),
                WasmMemorySharing::SharedThreads,
            );
        }
        let init_pages = self
            .wasm_initial_memory_bytes
            .map(|b| WasmPageCount::from_exact_bytes(b, arch))
            .transpose()?;
        let max_pages = self
            .wasm_max_memory_bytes
            .map(|b| WasmPageCount::from_exact_bytes(b, arch))
            .transpose()?;
        WasmMemoryBounds::new(init_pages, max_pages, WasmMemorySharing::Unshared)
    }
}

/// Top-level command parsed from `olang` CLI arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OlangDriverCommand {
    /// Print compiler version banner (`-version`, `--version`, or `-vnum`).
    ShowVersion,
    /// Execute compilation and/or native/`WebAssembly` linking.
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

/// Parses a `u64` integer value for a CLI byte-size flag.
///
/// # Arguments
/// * `flag` - CLI flag label for diagnostics.
/// * `raw` - Raw decimal integer string.
///
/// # Returns
/// Parsed `u64` byte count.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `raw` is not a valid unsigned 64-bit integer.
fn parse_u64_cli_bytes(flag: &str, raw: &str) -> OlangResult<u64> {
    raw.parse::<u64>().map_err(|_| OlangError::CliUsage {
        tool: "olang",
        message: format!("invalid byte count '{raw}' for '{flag}'"),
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
            "wasm-relaxed-simd" => Ok(TargetCpuPolicy::WasmRelaxedSimd),
            "wasm-simd128" => Ok(TargetCpuPolicy::WasmSimd128TailCall),
            "generic" | "x86-64" => Ok(TargetCpuPolicy::GenericBaseline),
            other => Err(OlangError::CliUsage {
                tool: "olang",
                message: format!(
                    "unsupported -march value '{other}' (expected native, x86-64-v3, arm64-neon-lse, wasm-relaxed-simd, wasm-simd128, or generic)"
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

/// Applies a `WebAssembly`-specific CLI flag token onto `args`.
///
/// # Arguments
/// * `tok` - Current CLI flag token.
/// * `iter` - Remaining CLI argument iterator.
/// * `args` - Mutable [`OlangDriverArgs`] accumulator.
///
/// # Returns
/// `Ok(true)` if `tok` was consumed, `Ok(false)` if not a `WebAssembly` flag.
///
/// # Errors
/// Returns [`OlangError`] on invalid `WebAssembly` flag values.
fn apply_wasm_cli_flag<'a>(
    tok: &str,
    iter: &mut impl Iterator<Item = &'a String>,
    args: &mut OlangDriverArgs,
) -> OlangResult<bool> {
    if let Some(raw) = tok
        .strip_prefix("--wasm-exec-model=")
        .or_else(|| tok.strip_prefix("-mexec-model="))
    {
        args.wasm_exec_model = Some(WasmExecModel::from_cli_value(raw)?);
    } else if tok == "--wasm-exec-model" {
        let raw = take_next_value("--wasm-exec-model", iter)?;
        args.wasm_exec_model = Some(WasmExecModel::from_cli_value(&raw)?);
    } else if apply_wasm_memory_or_export_flag(tok, iter, args)? {
        // Memory/stack/export flag applied.
    } else if tok == "--wasm-opt" {
        args.wasm_opt_mode = WasmOptMode::O3;
    } else if let Some(raw) = tok.strip_prefix("--wasm-opt=") {
        args.wasm_opt_mode = WasmOptMode::from_cli_value(raw)?;
    } else if tok == "--no-wasm-opt" {
        args.wasm_opt_mode = WasmOptMode::Disabled;
    } else if let Some(raw) = tok.strip_prefix("--wasm-effects=") {
        args.wasm_fiber_mode = WasmFiberMode::from_cli_value(raw)?;
    } else if tok == "--wasm-effects" {
        let raw = take_next_value("--wasm-effects", iter)?;
        args.wasm_fiber_mode = WasmFiberMode::from_cli_value(&raw)?;
    } else if let Some(raw) = tok.strip_prefix("--wasm-eh=") {
        args.wasm_eh_mode = WasmEhMode::from_cli_value(raw)?;
    } else if tok == "--wasm-eh" {
        let raw = take_next_value("--wasm-eh", iter)?;
        args.wasm_eh_mode = WasmEhMode::from_cli_value(&raw)?;
    } else if tok == "--wasm-relaxed-simd" {
        args.cpu_policy = TargetCpuPolicy::WasmRelaxedSimd;
    } else if tok == "--wasm-split-dwarf" {
        args.wasm_dwarf_mode = WasmDwarfSplitMode::SplitDebugFile;
    } else if matches!(tok, "--emit-js" | "--emit-bindings") {
        args.wasm_bindings_mode = args.wasm_bindings_mode.with_esm_ts();
    } else if tok == "--emit-wit" {
        args.wasm_bindings_mode = args.wasm_bindings_mode.with_wit();
    } else if tok == "--emit-wat" {
        args.wasm_wat_mode = WasmWatEmitMode::EmitWat;
    } else if let Some(dir) = tok.strip_prefix("--wasi-sysroot=") {
        set_wasi_sysroot_arg(dir, args)?;
    } else if tok == "--wasi-sysroot" {
        let dir = take_next_value("--wasi-sysroot", iter)?;
        set_wasi_sysroot_arg(&dir, args)?;
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// Validates and stores `--wasi-sysroot` onto `args`.
///
/// # Arguments
/// * `raw` - Raw sysroot directory string.
/// * `args` - Mutable [`OlangDriverArgs`] accumulator.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `raw` is empty.
fn set_wasi_sysroot_arg(raw: &str, args: &mut OlangDriverArgs) -> OlangResult<()> {
    if raw.trim().is_empty() {
        return Err(OlangError::CliUsage {
            tool: "olang",
            message: String::from("empty directory in '--wasi-sysroot'"),
        });
    }
    args.wasi_sysroot = Some(PathBuf::from(raw));
    Ok(())
}

/// Applies `--wasm-initial-memory`, `--wasm-max-memory`, `--wasm-stack-size`, and `--wasm-export*` flags.
///
/// # Arguments
/// * `tok` - Current CLI flag token.
/// * `iter` - Remaining CLI argument iterator.
/// * `args` - Mutable [`OlangDriverArgs`] accumulator.
///
/// # Returns
/// `Ok(true)` if `tok` was handled, `Ok(false)` otherwise.
///
/// # Errors
/// Returns [`OlangError`] on invalid byte multiples or empty export names.
fn apply_wasm_memory_or_export_flag<'a>(
    tok: &str,
    iter: &mut impl Iterator<Item = &'a String>,
    args: &mut OlangDriverArgs,
) -> OlangResult<bool> {
    if let Some(raw) = tok.strip_prefix("--wasm-initial-memory=") {
        let b = parse_u64_cli_bytes("--wasm-initial-memory", raw)?;
        let _ = WasmPageCount::from_exact_bytes(b, TargetArchFamily::Wasm64)?;
        args.wasm_initial_memory_bytes = Some(b);
    } else if tok == "--wasm-initial-memory" {
        let raw = take_next_value("--wasm-initial-memory", iter)?;
        let b = parse_u64_cli_bytes("--wasm-initial-memory", &raw)?;
        let _ = WasmPageCount::from_exact_bytes(b, TargetArchFamily::Wasm64)?;
        args.wasm_initial_memory_bytes = Some(b);
    } else if let Some(raw) = tok.strip_prefix("--wasm-max-memory=") {
        let b = parse_u64_cli_bytes("--wasm-max-memory", raw)?;
        let _ = WasmPageCount::from_exact_bytes(b, TargetArchFamily::Wasm64)?;
        args.wasm_max_memory_bytes = Some(b);
    } else if tok == "--wasm-max-memory" {
        let raw = take_next_value("--wasm-max-memory", iter)?;
        let b = parse_u64_cli_bytes("--wasm-max-memory", &raw)?;
        let _ = WasmPageCount::from_exact_bytes(b, TargetArchFamily::Wasm64)?;
        args.wasm_max_memory_bytes = Some(b);
    } else if let Some(raw) = tok.strip_prefix("--wasm-stack-size=") {
        args.wasm_stack_bytes =
            WasmStackBytes::new(parse_u64_cli_bytes("--wasm-stack-size", raw)?)?;
    } else if tok == "--wasm-stack-size" {
        let raw = take_next_value("--wasm-stack-size", iter)?;
        args.wasm_stack_bytes =
            WasmStackBytes::new(parse_u64_cli_bytes("--wasm-stack-size", &raw)?)?;
    } else if let Some(sym) = tok.strip_prefix("--wasm-export=") {
        push_validated_wasm_export(sym, args)?;
    } else if tok == "--wasm-export" {
        let sym = take_next_value("--wasm-export", iter)?;
        push_validated_wasm_export(&sym, args)?;
    } else if tok == "--wasm-export-all" {
        args.wasm_export_policy = WasmExportPolicy::ExportAll;
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// Validates and appends a `--wasm-export` symbol name onto `args.wasm_exports`.
///
/// # Arguments
/// * `sym` - Candidate export symbol string.
/// * `args` - Mutable [`OlangDriverArgs`] accumulator.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `sym` is blank.
fn push_validated_wasm_export(sym: &str, args: &mut OlangDriverArgs) -> OlangResult<()> {
    let trimmed = sym.trim();
    if trimmed.is_empty() {
        return Err(OlangError::CliUsage {
            tool: "olang",
            message: String::from("empty symbol in '--wasm-export'"),
        });
    }
    if !args.wasm_exports.iter().any(|e| e == trimmed) {
        args.wasm_exports.push(trimmed.to_owned());
    }
    Ok(())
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
    } else if apply_wasm_cli_flag(tok, iter, args)? {
        // WebAssembly CLI flag applied.
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// Constructs default [`OlangDriverArgs`] prior to CLI token folding.
///
/// # Returns
/// Baseline [`OlangDriverArgs`].
fn default_driver_args() -> OlangDriverArgs {
    OlangDriverArgs {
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
        wasm_exec_model: None,
        wasm_initial_memory_bytes: None,
        wasm_max_memory_bytes: None,
        wasm_stack_bytes: WasmStackBytes::default(),
        wasm_exports: Vec::new(),
        wasm_export_policy: WasmExportPolicy::ExplicitOnly,
        wasm_opt_mode: WasmOptMode::AutoByOptLevel,
        wasm_fiber_mode: WasmFiberMode::AutoDemandAsyncify,
        wasm_eh_mode: WasmEhMode::NativeWasmTag,
        wasm_dwarf_mode: WasmDwarfSplitMode::InlineSections,
        wasm_bindings_mode: WasmBindingsMode::Disabled,
        wasm_wat_mode: WasmWatEmitMode::Disabled,
        wasi_sysroot: None,
        warning_spec: None,
        warn_error_spec: None,
        preprocessor_cmd: None,
        inputs: Vec::new(),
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

        let mut args = default_driver_args();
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
                // Extended target/debug/LTO/CPU/PGO/MSVC/Wasm flag applied.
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

        if args.wasm_initial_memory_bytes.is_some() || args.wasm_max_memory_bytes.is_some() {
            let check_triple = match &args.target_triple {
                Some(t) => t.clone(),
                None => TargetTriple::new("wasm32-wasip1")?,
            };
            let _ = args.effective_wasm_memory_bounds(&check_triple)?;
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
