// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed command-line argument parser for the top-level `olang` compiler driver.

/// Dune, `ocamlopt`, `ocamlc`, PGO, `WebAssembly`, and PPX flag parsers for [`OlangDriverCommand`].
pub mod flag_parser;

use std::path::{Path, PathBuf};

use olang_codegen::{DebugInfoMode, LtoMode};
use olang_error::{OlangError, OlangResult, warnings::WarningFilterSet};
use olang_types::{
    WasmBindingsMode, WasmEhMode, WasmExecModel, WasmFiberMode, WasmMemoryBounds,
    WasmMemorySharing, WasmOptMode, WasmPageCount, WasmStackBytes,
    compiler::{
        DriverOutputKind, MsvcCrtLinkage, OptimizationLevel, PgoMode, TargetAbiEnv,
        TargetCpuPolicy, TargetTriple,
    },
};

use crate::{
    archive::ConfigMagicStyle, dep_graph::AliasDepsMode, mklib::OlangMklibCommand,
    stdlib_cache::OpaqueMode,
};

pub(crate) use flag_parser::default_driver_args_for_mklib;
use flag_parser::{require_non_empty_cli_val, take_next_value};

/// Active binary persona resolved from `argv[0]` or `--ocaml-persona=<name>`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DriverPersona {
    /// Clean-room `olang` native compiler driver (default).
    #[default]
    OlangNative,
    /// Drop-in `ocamlopt` / `ocamlopt.opt` native compiler persona.
    OcamlOpt,
    /// Drop-in `ocamlmklib` / `olang-mklib` mixed C/OCaml library builder persona.
    OcamlMklib,
}

impl DriverPersona {
    /// Resolves a [`DriverPersona`] from an `argv[0]` program path.
    ///
    /// Preserves `.opt` / `.byte` suffixes while stripping trailing `.exe` on Windows.
    ///
    /// # Arguments
    /// * `argv0` - Process `argv[0]` string.
    ///
    /// # Returns
    /// Resolved [`DriverPersona`].
    #[must_use]
    pub fn from_argv0(argv0: &str) -> Self {
        let fname = argv0
            .rsplit_once(['/', '\\'])
            .map_or(argv0, |(_, tail)| tail);
        let lower = fname.to_ascii_lowercase();
        let stripped = lower.strip_suffix(".exe").unwrap_or(&lower);
        match stripped {
            "ocamlopt" | "ocamlopt.opt" | "ocamlopt.byte" => Self::OcamlOpt,
            "ocamlmklib" | "olang-mklib" | "olang_mklib" => Self::OcamlMklib,
            _ => Self::OlangNative,
        }
    }

    /// Parses an explicit `--ocaml-persona=<value>` token.
    ///
    /// # Arguments
    /// * `raw` - Persona identifier (`"olang"`, `"ocamlopt"`, or `"ocamlmklib"`).
    ///
    /// # Returns
    /// Parsed [`DriverPersona`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] on unknown persona values.
    pub fn from_cli_value(raw: &str) -> OlangResult<Self> {
        match raw {
            "olang" => Ok(Self::OlangNative),
            "ocamlopt" | "ocamlopt.opt" => Ok(Self::OcamlOpt),
            "ocamlmklib" | "olang-mklib" => Ok(Self::OcamlMklib),
            other => Err(OlangError::CliUsage {
                tool: "olang",
                message: format!(
                    "unsupported --ocaml-persona value '{other}' (expected olang, ocamlopt, or ocamlmklib)"
                ),
            }),
        }
    }
}

/// Filename extension policy for compiled sidecar artifacts (`.ocmi`/`.ocmx`/`.ocmt` vs `.cmi`/`.cmx`/`.cmt`/`.cmti`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ArtifactExtensionStyle {
    /// Emit `.ocmi`, `.ocmx`, and `.ocmt` sidecars (default when invoked as `olang`).
    #[default]
    OlangCleanRoom,
    /// Emit standard `.cmi`, `.cmx`, `.cmt`, and `.cmti` sidecars (`ocamlopt` persona or `--ocaml-bridge`).
    OcamlStandard,
}

impl ArtifactExtensionStyle {
    /// Default compiled interface extension (without leading dot).
    ///
    /// # Returns
    /// `"ocmi"` or `"cmi"`.
    #[must_use]
    pub const fn cmi_ext(self) -> &'static str {
        match self {
            Self::OlangCleanRoom => "ocmi",
            Self::OcamlStandard => "cmi",
        }
    }

    /// Default unit optimization summary extension (without leading dot).
    ///
    /// # Returns
    /// `"ocmx"` or `"cmx"`.
    #[must_use]
    pub const fn cmx_ext(self) -> &'static str {
        match self {
            Self::OlangCleanRoom => "ocmx",
            Self::OcamlStandard => "cmx",
        }
    }

    /// Default `-bin-annot` typed summary extension for `.mli` interfaces (without leading dot).
    ///
    /// # Returns
    /// `"ocmt"` or `"cmti"`.
    #[must_use]
    pub const fn cmt_intf_ext(self) -> &'static str {
        match self {
            Self::OlangCleanRoom => "ocmt",
            Self::OcamlStandard => "cmti",
        }
    }

    /// Default `-bin-annot` typed summary extension for `.ml` implementations (without leading dot).
    ///
    /// # Returns
    /// `"ocmt"` or `"cmt"`.
    #[must_use]
    pub const fn cmt_impl_ext(self) -> &'static str {
        match self {
            Self::OlangCleanRoom => "ocmt",
            Self::OcamlStandard => "cmt",
        }
    }
}

/// Left-hand sequence `unit`-type enforcement policy (`-strict-sequence` vs `-no-strict-sequence`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StrictSequenceMode {
    /// Emit non-fatal Warning 10 on non-`unit` sequence expressions (default).
    #[default]
    Relaxed,
    /// Promote non-`unit` sequence expressions to fatal errors (`-strict-sequence`).
    Strict,
}

/// Format-string GADT typing strictness policy (`-strict-formats` vs `-no-strict-formats`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StrictFormatsMode {
    /// Enforce strict OCaml 5.5 GADT format strings (default, `-strict-formats`).
    #[default]
    Strict,
    /// Accept legacy format string flag (`-no-strict-formats`).
    Legacy,
}

/// Type path abbreviation policy in diagnostics (`-short-paths`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ShortPathsMode {
    /// Render canonical module paths in diagnostics (default).
    #[default]
    Standard,
    /// Prefer shortest visible type paths in diagnostics (`-short-paths`).
    ShortPaths,
}

/// `.cmi` source location retention policy (`-keep-locs` vs `-no-keep-locs`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum KeepLocsMode {
    /// Retain declaration locations in compiled interfaces (`-keep-locs`, default).
    #[default]
    KeepLocs,
    /// Omit declaration locations (`-no-keep-locs`).
    StripLocs,
}

/// `.cmi` docstring retention policy (`-keep-docs` vs `-no-keep-docs`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum KeepDocsMode {
    /// Omit docstrings from `.cmi` payloads (`-no-keep-docs`, default).
    #[default]
    DropDocs,
    /// Retain `(** ... *)` docstrings (`-keep-docs`).
    KeepDocs,
}

pub use olang_error::{DiagnosticColorMode, DiagnosticErrorStyle};

/// Diagnostic path canonicalization policy (`-absname` vs `-no-absname`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AbsnameMode {
    /// Display paths as supplied on the CLI (default, `-no-absname`).
    #[default]
    Relative,
    /// Expand diagnostic filenames to absolute paths (`-absname`).
    CanonicalAbsolute,
}

/// Single-field record/variant unboxed representation default (`-unboxed-types` vs `-no-unboxed-types`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum UnboxedTypesPolicy {
    /// Require explicit `[@@unboxed]` attribute (`-no-unboxed-types`, default).
    #[default]
    ExplicitAttrOnly,
    /// Allow implicit single-field unboxing (`-unboxed-types`).
    DefaultUnboxed,
}

/// Equirecursive type cycle policy (`-rectypes`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RectypesMode {
    /// Require variant or object indirection in recursive types (default).
    #[default]
    Disabled,
    /// Enable unrestricted equirecursive types (`-rectypes`).
    Equirecursive,
}

/// Labeled argument commuting policy (`-nolabels`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LabelsMode {
    /// Enforce standard OCaml labeled argument matching (default).
    #[default]
    TypedLabels,
    /// Ignore non-optional argument labels in application order (`-nolabels`).
    IgnoreLabels,
}

/// Principal type-inference checking policy (`-principal` vs `-no-principal`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PrincipalTypingMode {
    /// Standard Hindley-Milner + GADT propagation (`-no-principal`, default).
    #[default]
    Standard,
    /// Track information-path principality (`-principal`).
    Principal,
}

/// System threads library flag state (`-thread` / `-vmthread`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ThreadFlagMode {
    /// Multicore domains enabled; `threads.cmxa` linked only when explicitly requested (default).
    #[default]
    DefaultDomains,
    /// `-thread` passed (`+threads` search path and `Thread` support active).
    SysthreadsEnabled,
}

/// Custom C-runtime embedding compatibility flag (`-custom`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CustomRuntimeMode {
    /// Standard native linking against `libolang_rt` (default).
    #[default]
    StandardNative,
    /// Explicit `-custom` runtime embedding flag passed.
    CustomEmbedded,
}

/// Legacy `.annot` textual type-annotation emission policy (`-annot`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextAnnotMode {
    /// Do not emit `<stem>.annot` (default).
    #[default]
    Disabled,
    /// Write `<stem>.annot` textual type annotations (`-annot`).
    EmitTextAnnot,
}

/// `-bin-annot-occurrences` identifier occurrence index policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BinAnnotOccurrencesMode {
    /// Standard `-bin-annot` payload (default).
    #[default]
    Disabled,
    /// Record identifier occurrences for `ocamllsp` / `merlin` (`-bin-annot-occurrences`).
    TrackOccurrences,
}

/// Pipeline early-stop selector (`-stop-after {parsing|typing}`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StopAfterStage {
    /// Run full requested compilation/linking pipeline (default).
    #[default]
    FullPipeline,
    /// Stop immediately after surface lexing, PPX filtering, and AST parsing (`-stop-after parsing`).
    Parsing,
    /// Stop immediately after type-checking and `.cmi`/`.cmt` emission (`-stop-after typing`).
    Typing,
}

impl StopAfterStage {
    /// Parses a `-stop-after <stage>` token.
    ///
    /// # Arguments
    /// * `raw` - Stage name (`"parsing"` or `"typing"`).
    ///
    /// # Returns
    /// Parsed [`StopAfterStage`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] on unsupported stage names.
    pub fn from_cli_value(raw: &str) -> OlangResult<Self> {
        match raw {
            "parsing" => Ok(Self::Parsing),
            "typing" => Ok(Self::Typing),
            other => Err(OlangError::CliUsage {
                tool: "olang",
                message: format!(
                    "unsupported -stop-after stage '{other}' (expected parsing or typing)"
                ),
            }),
        }
    }
}

/// Inferred `.mli` interface printing mode (`-i`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PrintInferredIntfMode {
    /// Normal compilation without printing inferred signature to `stdout` (default).
    #[default]
    Disabled,
    /// Print inferred canonical `.mli` signature to `stdout` (`-i`).
    PrintMliToStdout,
}

/// Implicit `open Stdlib` prelude policy (`-nopervasives`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PervasivesOpenMode {
    /// Implicitly prepend `open Stdlib` when `Stdlib` is available (default).
    #[default]
    ImplicitStdlibOpen,
    /// Suppress implicit `open Stdlib` (`-nopervasives`).
    NoPervasives,
}

/// Per-function ELF/COFF/Mach-O code-section emission policy (`-function-sections`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FunctionSectionsMode {
    /// Emit per-function sections enabling dead-code stripping (default, `-function-sections`).
    #[default]
    Enabled,
    /// Disable explicit per-function section splitting (`-no-function-sections`).
    Disabled,
}

/// Boolean-free toggle for `-dsource`, `-dparsetree`, and `-dtypedtree` debug dumps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DumpIrFlag {
    /// Dump disabled (default).
    #[default]
    Disabled,
    /// Dump enabled.
    Enabled,
}

/// Compiler intermediate tree dump switches (`-dsource`, `-dparsetree`, `-dtypedtree`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CompilerDumpFlags {
    /// `-dsource`: dump unparsed canonical OCaml source text.
    pub source: DumpIrFlag,
    /// `-dparsetree`: dump parsed surface AST summary.
    pub parsetree: DumpIrFlag,
    /// `-dtypedtree`: dump elaborated typed signature and symbol table.
    pub typedtree: DumpIrFlag,
}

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

/// Target assembly retention mode when both `-c` and `-S` are supplied (`ocamlopt -c -S`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum KeepAsmMode {
    /// Do not emit an extra `.s`/`.asm` file alongside `.o`/`.obj` (default).
    #[default]
    Disabled,
    /// Retain target assembly (`.s`/`.asm`) alongside `.o`/`.obj` when both `-c` and `-S` are passed.
    EmitAssemblyAlongsideObject,
}

/// Binary typed-annotation summary emission policy (`-bin-annot`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BinAnnotMode {
    /// Do not write a companion `.ocmt` typed summary file (default).
    #[default]
    Disabled,
    /// Write `<stem>.ocmt` typed summary alongside `<stem>.ocmi` (`-bin-annot`).
    EmitOcmt,
}

/// Linker dead-code / unused-unit elimination policy (`-linkall`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LinkAllMode {
    /// Enable dead-symbol stripping (`-Wl,-dead_strip` / `-Wl,--gc-sections`) when debug info is off (default).
    #[default]
    DefaultDeadStrip,
    /// Retain all linked units and omit `-Wl,-dead_strip` / `-Wl,--gc-sections` (`-linkall`).
    LinkAll,
}

/// ELF position-independent executable (PIE / ASLR) linker policy (`-no-pie` vs default PIE).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PieLinkMode {
    /// Emit ASLR-hardened PIE executables by default on ELF targets.
    #[default]
    DefaultPie,
    /// Pass explicit `-no-pie` to the ELF linker (`-no-pie`).
    ExplicitNoPie,
}

/// Native executable symbol-table retention policy (retained by default vs stripped via `-s`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SymbolStripMode {
    /// Retain function symbol names in the linked executable for backtraces and profiling (default).
    #[default]
    RetainSymbols,
    /// Pass `-Wl,-x -Wl,-S` (Mach-O) or `-Wl,-s` (ELF) to strip symbol tables (`-s`).
    StripSymbols,
}

/// High-level multi-unit link or archive packaging mode (`-a`, `-shared`, `-pack`, `-output-obj`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LinkArtifactMode {
    /// Link a standalone native executable or `.wasm` binary (default).
    #[default]
    Executable,
    /// Build an OCaml `.cmxa` library manifest alongside a `.a`/`.lib` static archive (`-a`).
    LibraryArchive,
    /// Link a native dynamically loadable `.cmxs` shared plugin (`-shared`).
    SharedPlugin,
    /// Pack multiple child units into a composite `.o` + `.ocmi` + `.ocmx` module (`-pack`).
    PackedModule,
    /// Produce an embeddable C-callable object/library containing compiled OCaml units (`-output-obj`).
    OutputObj,
    /// Produce a self-contained C-callable object/library bundling `stdlib` and `libolang_rt` (`-output-complete-obj`).
    OutputCompleteObj,
    /// Produce a self-contained native executable bundling `stdlib` and `libolang_rt` (`-output-complete-exe`).
    OutputCompleteExe,
}

/// Tracks whether any positional source unit was explicitly classified via `-impl` or `-intf`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ExplicitSourceOverride {
    /// All source inputs used standard filename-extension classification.
    #[default]
    StandardExtensions,
    /// At least one input was supplied via `-impl <file>` or `-intf <file>`.
    ExplicitImplOrIntf,
}

/// Toolchain metadata query requested via `-vnum`, `-where`, `-config`, or `-config-var <key>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DriverProbeQuery {
    /// Print raw OCaml version number `"5.5.2\n"` (`-vnum`).
    VersionNumber,
    /// Print resolved `stdlib` directory path + `\n` (`-where`).
    WhereStdlib,
    /// Print full `ocamlopt -config` key-value configuration table (`-config`).
    FullConfig {
        /// Optional `--target <triple>` override for cross-target config queries.
        target_triple: Option<TargetTriple>,
        /// Clean-room `OLANG*` vs `--ocaml-bridge` `Caml1999*` magic style.
        magic_style: ConfigMagicStyle,
    },
    /// Print a single `-config` variable's value + `\n` (`-config-var <key>`).
    ConfigVar {
        /// Queried configuration variable key.
        key: String,
        /// Optional `--target <triple>` override.
        target_triple: Option<TargetTriple>,
        /// Clean-room `OLANG*` vs `--ocaml-bridge` `Caml1999*` magic style.
        magic_style: ConfigMagicStyle,
    },
}

/// Companion OCaml 5.5.2 system library requested via `.cmxa` or `.cma` archive inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CompanionLibrary {
    /// System call library (`unix.cmxa` / `unix.cma`).
    Unix,
    /// Regular-expression library (`str.cmxa` / `str.cma`).
    Str,
    /// POSIX/domain threads library (`threads.cmxa` / `threads.cma`).
    Threads,
    /// Ring-buffer runtime tracing library (`runtime_events.cmxa` / `runtime_events.cma`).
    RuntimeEvents,
    /// Native dynamic plugin loader library (`dynlink.cmxa` / `dynlink.cma`).
    Dynlink,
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
            Self::Threads => &[
                "domain",
                "mutex",
                "condition",
                "semaphore",
                "thread",
                "event",
            ],
            Self::RuntimeEvents => &["runtime_events"],
            Self::Dynlink => &["dynlink"],
        }
    }
}

/// Validated positional input supplied on the `olang` command line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DriverInput {
    /// OCaml module signature file (`.mli` or `-intf <file>` / `-intf-suffix`).
    Interface(PathBuf),
    /// OCaml module implementation file (`.ml` or `-impl <file>`).
    Implementation(PathBuf),
    /// C FFI stub source file (`.c`).
    CSource(PathBuf),
    /// Precompiled native/Wasm object or static archive (`.o`, `.a`, `.obj`, `.lib`, or `.wasm`).
    NativeObject(PathBuf),
    /// Precompiled OCaml unit optimization summary (`.cmx` or `.ocmx`) paired with a companion `.o`/`.obj`.
    OcamlCompiledUnit(PathBuf),
    /// User-built `.cmxa` library archive manifest paired with its static `.a`/`.lib` archive.
    LibraryArchive(PathBuf),
    /// WASI Preview 2 WIT interface definition file (`.wit`).
    WitInterface(PathBuf),
    /// Companion system library archive (`unix.cmxa`, `str.cmxa`, `threads.cmxa`, `runtime_events.cmxa`, `dynlink.cmxa`).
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
        Self::parse_with_intf_suffix(raw, None)
    }

    /// Classifies a positional CLI argument honoring an optional custom `-intf-suffix <ext>`.
    ///
    /// # Arguments
    /// * `raw` - Positional CLI argument string.
    /// * `intf_suffix` - Optional custom interface extension configured via `-intf-suffix`.
    ///
    /// # Returns
    /// Classified [`DriverInput`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `raw` has an unsupported file extension.
    pub fn parse_with_intf_suffix(raw: &str, intf_suffix: Option<&str>) -> OlangResult<Self> {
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
            "dynlink.cmxa" | "dynlink.cma" => {
                return Ok(Self::CompanionArchive(CompanionLibrary::Dynlink));
            }
            _ => {}
        }
        if let Some(sfx) = intf_suffix {
            let clean_sfx = sfx.trim_start_matches('.').to_ascii_lowercase();
            let dotted_sfx = format!(".{clean_sfx}");
            if !clean_sfx.is_empty()
                && lower_name.len() > dotted_sfx.len()
                && lower_name.ends_with(&dotted_sfx)
            {
                return Ok(Self::Interface(path.to_path_buf()));
            }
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
            Some("cmx" | "ocmx") => Ok(Self::OcamlCompiledUnit(path.to_path_buf())),
            Some("cmxa") => Ok(Self::LibraryArchive(path.to_path_buf())),
            Some("wit") => Ok(Self::WitInterface(path.to_path_buf())),
            _ => Err(OlangError::CliUsage {
                tool: "olang",
                message: format!(
                    "unsupported input file '{raw}' (expected .mli, .ml, .c, .o, .a, .obj, .lib, .cmx, .ocmx, .cmxa, .wasm, .wit, or companion .cmxa/.cma)"
                ),
            }),
        }
    }
}

/// Validated compilation/linking configuration parsed from `olang` CLI flags.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OlangDriverArgs {
    /// Active binary persona (`OlangNative`, `OcamlOpt`, or `OcamlMklib`).
    pub persona: DriverPersona,
    /// Default sidecar filename extension style (`.ocmi`/`.ocmx` vs `.cmi`/`.cmx`).
    pub artifact_ext_style: ArtifactExtensionStyle,
    /// `-config` magic-number style (`CleanRoomOlang` vs `Ocaml55Bridge`).
    pub config_magic_style: ConfigMagicStyle,
    /// Requested output representation (`NativeExecutable` by default).
    pub output_kind: DriverOutputKind,
    /// Optional explicit `-o <path>` output destination.
    pub output_path: Option<PathBuf>,
    /// Optional explicit `--target <triple>` cross/target override.
    pub target_triple: Option<TargetTriple>,
    /// Ordered `-I <dir>` `.ocmi` interface search directories (supports `+<subdir>` stdlib-relative paths).
    pub include_dirs: Vec<PathBuf>,
    /// Ordered `-H <dir>` hidden transitive `.ocmi` interface search directories.
    pub hidden_include_dirs: Vec<PathBuf>,
    /// Ordered `-open <Module>` implicit module opens applied in CLI order after `Stdlib`.
    pub opened_modules: Vec<String>,
    /// Whether pure `module M = Target` aliases introduce dependency edges (`-no-alias-deps`).
    pub alias_deps: AliasDepsMode,
    /// Cross-module `.ocmx` opacity policy (`-opaque`).
    pub opaque_mode: OpaqueMode,
    /// Optional `-intf-suffix <ext>` custom interface file suffix.
    pub intf_suffix: Option<String>,
    /// Optional `-cmi-file <path>` precompiled `.ocmi` interface enforced during `.ml` compilation.
    pub cmi_file: Option<PathBuf>,
    /// Binary typed-annotation `.ocmt` emission policy (`-bin-annot`).
    pub bin_annot: BinAnnotMode,
    /// Linker dead-strip / whole-archive policy (`-linkall`).
    pub link_all: LinkAllMode,
    /// ELF PIE / `-no-pie` executable relocation policy.
    pub pie_mode: PieLinkMode,
    /// Native symbol-table stripping policy (`RetainSymbols` by default, `StripSymbols` under `-s`).
    pub symbol_strip: SymbolStripMode,
    /// Whether `-c` and `-S` were combined to retain `.s`/`.asm` alongside `.o`/`.obj`.
    pub keep_asm: KeepAsmMode,
    /// High-level link or archive packaging mode (`-a`, `-shared`, `-pack`, `-output-obj`, `-output-complete-obj`).
    pub link_artifact_mode: LinkArtifactMode,
    /// Optional `-for-pack <Prefix>` enclosing packed-module path recorded during `-c`.
    pub for_pack_prefix: Option<String>,
    /// Forwarded `-ccopt <arg>` C compiler and native linker options.
    pub ccopts: Vec<String>,
    /// Forwarded `-cclib <arg>` native linker library flags.
    pub cclibs: Vec<String>,
    /// Ordered `-ppx <cmd>` external AST rewriter filter commands.
    pub ppx_cmds: Vec<String>,
    /// Evaluated OCaml 5.5 numbered warning filter set folded across all `-w` and `-warn-error` flags.
    pub warning_filters: WarningFilterSet,
    /// Ordered `-w <spec>` modifiers forwarded into `olang-sema` warning configuration.
    pub warning_specs_ordered: Vec<String>,
    /// Whether `-impl` or `-intf` was used to override file extension classification.
    pub explicit_source_override: ExplicitSourceOverride,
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
    /// `-strict-sequence` non-`unit` sequence enforcement mode.
    pub strict_sequence: StrictSequenceMode,
    /// `-strict-formats` format GADT policy.
    pub strict_formats: StrictFormatsMode,
    /// `-short-paths` diagnostic path abbreviation policy.
    pub short_paths: ShortPathsMode,
    /// `-keep-locs` `.cmi` location retention mode.
    pub keep_locs: KeepLocsMode,
    /// `-keep-docs` `.cmi` docstring retention mode.
    pub keep_docs: KeepDocsMode,
    /// Ordered `-alert <spec>` alert filter specifications.
    pub alert_specs: Vec<String>,
    /// `-color <mode>` ANSI diagnostic coloring mode.
    pub color_mode: DiagnosticColorMode,
    /// `-error-style <mode>` diagnostic style.
    pub error_style: DiagnosticErrorStyle,
    /// `-absname` diagnostic filename canonicalization mode.
    pub absname_mode: AbsnameMode,
    /// `-unboxed-types` / `-no-unboxed-types` representation policy.
    pub unboxed_types_policy: UnboxedTypesPolicy,
    /// `-rectypes` equirecursive types policy.
    pub rectypes_mode: RectypesMode,
    /// `-nolabels` labeled application commuting policy.
    pub labels_mode: LabelsMode,
    /// `-principal` principality checking policy.
    pub principal_mode: PrincipalTypingMode,
    /// `-thread` system threads flag mode.
    pub thread_mode: ThreadFlagMode,
    /// `-custom` runtime embedding compatibility mode.
    pub custom_runtime: CustomRuntimeMode,
    /// `-dllib <lib>` dynamic C stub library specifications.
    pub dllibs: Vec<String>,
    /// `-dllpath <dir>` runtime shared-library search directories.
    pub dllpaths: Vec<PathBuf>,
    /// `-annot` legacy text annotation emission mode.
    pub text_annot: TextAnnotMode,
    /// `-bin-annot-occurrences` occurrence table mode.
    pub bin_annot_occurrences: BinAnnotOccurrencesMode,
    /// `-stop-after {parsing|typing}` early pipeline termination stage.
    pub stop_after: StopAfterStage,
    /// `-dsource` / `-dparsetree` / `-dtypedtree` intermediate dump switches.
    pub dump_flags: CompilerDumpFlags,
    /// `-i` inferred `.mli` signature printing mode.
    pub print_inferred_intf: PrintInferredIntfMode,
    /// `-nopervasives` implicit `open Stdlib` suppression policy.
    pub pervasives_mode: PervasivesOpenMode,
    /// `-match-context-rows <n>` exhaustiveness witness context row limit (default `32`).
    pub match_context_rows: u32,
    /// `-function-sections` code-section splitting policy.
    pub function_sections: FunctionSectionsMode,
    /// `--cookie <key=expr>` PPX driver cookies.
    pub ppx_cookies: Vec<(String, String)>,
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

/// Top-level command parsed from `olang` / `ocamlopt` / `olang-mklib` CLI arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OlangDriverCommand {
    /// Print compiler version banner (`-version` or `--version`).
    ShowVersion,
    /// Execute a metadata/configuration probe (`-vnum`, `-where`, `-config`, or `-config-var <key>`).
    Probe(DriverProbeQuery),
    /// Execute compilation and/or native/`WebAssembly`/archive linking.
    Compile(Box<OlangDriverArgs>),
    /// Execute mixed C/OCaml library packaging (`olang-mklib` / `ocamlmklib`).
    Mklib(Box<OlangMklibCommand>),
    /// Install opam switch tool wrappers and prebuilt `<where>/stdlib.{cmi,cmxa,a,cma}` (`--install-opam-aliases <bin_dir>`).
    InstallOpamAliases {
        /// Destination `bin/` directory receiving the 14 OCaml toolchain wrappers.
        bin_dir: PathBuf,
    },
}

/// Scans `raw_args` for a leading `--ocaml-persona=<name>` or `--install-opam-aliases` directive.
///
/// # Arguments
/// * `argv0` - Process `argv[0]`.
/// * `raw_args` - Raw CLI arguments excluding `argv[0]`.
///
/// # Returns
/// Tuple `(resolved_persona, optional_opam_bin_dir, filtered_args)`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on malformed `--ocaml-persona` or empty `--install-opam-aliases`.
pub(super) fn extract_persona_and_install_cmd(
    argv0: &str,
    raw_args: &[String],
) -> OlangResult<(DriverPersona, Option<PathBuf>, Vec<String>)> {
    let mut persona = DriverPersona::from_argv0(argv0);
    let mut install_dir: Option<PathBuf> = None;
    let mut filtered = Vec::with_capacity(raw_args.len());
    let mut iter = raw_args.iter();
    while let Some(tok) = iter.next() {
        if let Some(p_val) = tok.strip_prefix("--ocaml-persona=") {
            persona = DriverPersona::from_cli_value(p_val)?;
        } else if tok == "--install-opam-aliases" {
            let dir_raw = take_next_value("--install-opam-aliases", &mut iter)?;
            let clean = require_non_empty_cli_val("--install-opam-aliases", &dir_raw)?;
            install_dir = Some(PathBuf::from(clean));
        } else if let Some(dir_raw) = tok.strip_prefix("--install-opam-aliases=") {
            let clean = require_non_empty_cli_val("--install-opam-aliases", dir_raw)?;
            install_dir = Some(PathBuf::from(clean));
        } else {
            filtered.push(tok.clone());
        }
    }
    Ok((persona, install_dir, filtered))
}
