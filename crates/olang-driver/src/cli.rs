// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed command-line argument parser for the top-level `olang` compiler driver.

use std::path::{Path, PathBuf};

use olang_codegen::{DebugInfoMode, LtoMode};
use olang_error::{OlangError, OlangResult, warnings::WarningFilterSet};
use olang_fc1::split_shell_words;
use olang_types::{
    WasmBindingsMode, WasmEhMode, WasmExecModel, WasmFiberMode, WasmMemoryBounds,
    WasmMemorySharing, WasmOptMode, WasmPageCount, WasmStackBytes,
    compiler::{
        DriverOutputKind, MsvcCrtLinkage, OptimizationLevel, PgoMode, TargetAbiEnv,
        TargetArchFamily, TargetCpuPolicy, TargetTriple, UpperIdent,
    },
    paths::NonEmptyText,
};

use crate::{
    archive::ConfigMagicStyle,
    dep_graph::AliasDepsMode,
    mklib::{MklibDebugMode, OlangMklibCommand},
    stdlib_cache::OpaqueMode,
};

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

/// Terminal ANSI coloring policy for compiler diagnostics (`-color <mode>`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DiagnosticColorMode {
    /// Auto-detect terminal coloring (`-color auto`, default).
    #[default]
    Auto,
    /// Emit ANSI escape sequences unconditionally (`-color always`).
    Always,
    /// Never emit ANSI escape sequences (`-color never`).
    Never,
}

impl DiagnosticColorMode {
    /// Parses a `-color` value (`"auto"`, `"always"`, `"never"`).
    ///
    /// # Arguments
    /// * `raw` - Raw `-color` mode string.
    ///
    /// # Returns
    /// Parsed [`DiagnosticColorMode`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] on unrecognized mode strings.
    pub fn from_cli_value(raw: &str) -> OlangResult<Self> {
        match raw {
            "auto" => Ok(Self::Auto),
            "always" => Ok(Self::Always),
            "never" => Ok(Self::Never),
            other => Err(OlangError::CliUsage {
                tool: "olang",
                message: format!("invalid -color mode '{other}' (expected auto, always, or never)"),
            }),
        }
    }
}

/// Diagnostic formatting verbosity (`-error-style <mode>`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DiagnosticErrorStyle {
    /// Full contextual diagnostics (`-error-style contextual`, default).
    #[default]
    Contextual,
    /// Compact single-header diagnostics (`-error-style short`).
    Short,
}

impl DiagnosticErrorStyle {
    /// Parses an `-error-style` value (`"contextual"` or `"short"`).
    ///
    /// # Arguments
    /// * `raw` - Raw `-error-style` mode string.
    ///
    /// # Returns
    /// Parsed [`DiagnosticErrorStyle`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] on unrecognized mode strings.
    pub fn from_cli_value(raw: &str) -> OlangResult<Self> {
        match raw {
            "contextual" => Ok(Self::Contextual),
            "short" => Ok(Self::Short),
            other => Err(OlangError::CliUsage {
                tool: "olang",
                message: format!(
                    "invalid -error-style mode '{other}' (expected contextual or short)"
                ),
            }),
        }
    }
}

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
    } else if tok == "-s" {
        args.symbol_strip = SymbolStripMode::StripSymbols;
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

/// Validates a dotted OCaml uppercase module path (`Foo` or `Foo.Bar`) for `-open` and `-for-pack`.
///
/// # Arguments
/// * `flag` - Originating CLI flag (`"-open"` or `"-for-pack"`).
/// * `raw` - Candidate module identifier or dotted path.
///
/// # Returns
/// Trimmed validated module path string.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `raw` is empty or any segment violates [`UpperIdent`].
fn validate_dotted_module_path(flag: &str, raw: &str) -> OlangResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(OlangError::CliUsage {
            tool: "olang",
            message: format!("empty module identifier for '{flag}'"),
        });
    }
    for seg in trimmed.split('.') {
        let _ = UpperIdent::new(seg).map_err(|_| OlangError::CliUsage {
            tool: "olang",
            message: format!("invalid OCaml module identifier '{raw}' for '{flag}'"),
        })?;
    }
    Ok(trimmed.to_owned())
}

/// Validates a non-empty path value supplied to `-impl`, `-intf`, `-cmi-file`, or `-intf-suffix`.
///
/// # Arguments
/// * `flag` - Originating CLI flag name.
/// * `raw` - Raw value string.
///
/// # Returns
/// Trimmed non-empty value slice.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `raw` is blank.
fn require_non_empty_cli_val<'a>(flag: &str, raw: &'a str) -> OlangResult<&'a str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(OlangError::CliUsage {
            tool: "olang",
            message: format!("empty value supplied to '{flag}'"),
        });
    }
    Ok(trimmed)
}

/// Applies Dune and `ocamlfind` build-system CLI flags onto `args`.
///
/// Handles `-open`, `-opaque`, `-no-alias-deps`, `-H`, `-impl`, `-intf`, `-intf-suffix`,
/// `-cmi-file`, `-bin-annot`, `-linkall`, `-no-pie`, `-ccopt`, `-cclib`, and `-ppx`.
///
/// # Arguments
/// * `tok` - Current CLI token.
/// * `iter` - Remaining CLI argument iterator.
/// * `args` - Mutable [`OlangDriverArgs`] accumulator.
///
/// # Returns
/// `Ok(true)` if `tok` was handled, `Ok(false)` otherwise.
///
/// # Errors
/// Returns [`OlangError`] on missing values, invalid module identifiers, or malformed shell quoting.
fn apply_build_system_cli_flag<'a>(
    tok: &str,
    iter: &mut impl Iterator<Item = &'a String>,
    args: &mut OlangDriverArgs,
) -> OlangResult<bool> {
    if tok == "-open" {
        let raw = take_next_value("-open", iter)?;
        args.opened_modules
            .push(validate_dotted_module_path("-open", &raw)?);
    } else if tok == "-no-alias-deps" {
        args.alias_deps = AliasDepsMode::NoAliasDeps;
    } else if tok == "-opaque" {
        args.opaque_mode = OpaqueMode::Opaque;
    } else if tok == "-H" {
        args.hidden_include_dirs
            .push(PathBuf::from(take_next_value("-H", iter)?));
    } else if tok == "-impl" {
        let raw = take_next_value("-impl", iter)?;
        let clean = require_non_empty_cli_val("-impl", &raw)?;
        args.explicit_source_override = ExplicitSourceOverride::ExplicitImplOrIntf;
        args.inputs
            .push(DriverInput::Implementation(PathBuf::from(clean)));
    } else if tok == "-intf" {
        let raw = take_next_value("-intf", iter)?;
        let clean = require_non_empty_cli_val("-intf", &raw)?;
        args.explicit_source_override = ExplicitSourceOverride::ExplicitImplOrIntf;
        args.inputs
            .push(DriverInput::Interface(PathBuf::from(clean)));
    } else if tok == "-intf-suffix" {
        let raw = take_next_value("-intf-suffix", iter)?;
        args.intf_suffix = Some(require_non_empty_cli_val("-intf-suffix", &raw)?.to_owned());
    } else if tok == "-cmi-file" {
        let raw = take_next_value("-cmi-file", iter)?;
        args.cmi_file = Some(PathBuf::from(require_non_empty_cli_val("-cmi-file", &raw)?));
    } else if tok == "-bin-annot" {
        args.bin_annot = BinAnnotMode::EmitOcmt;
    } else if tok == "-linkall" {
        args.link_all = LinkAllMode::LinkAll;
    } else if tok == "-no-pie" {
        args.pie_mode = PieLinkMode::ExplicitNoPie;
    } else if tok == "-pie" {
        args.pie_mode = PieLinkMode::DefaultPie;
    } else if apply_c_or_ppx_passthrough_flag(tok, iter, args)? {
        // `-ccopt`, `-cclib`, `-ppx`, `-a`, `-shared`, `-pack`, `-for-pack`, `-output-obj` applied.
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// Applies `-ccopt`, `-cclib`, `-ppx`, `-a`, `-shared`, `-pack`, `-for-pack`, `-output-obj`, and `-output-complete-obj`.
///
/// # Arguments
/// * `tok` - Current CLI token.
/// * `iter` - Remaining CLI argument iterator.
/// * `args` - Mutable [`OlangDriverArgs`] accumulator.
///
/// # Returns
/// `Ok(true)` if `tok` was handled, `Ok(false)` otherwise.
///
/// # Errors
/// Returns [`OlangError`] on missing values, malformed quoting, or invalid `-for-pack` module prefixes.
fn apply_c_or_ppx_passthrough_flag<'a>(
    tok: &str,
    iter: &mut impl Iterator<Item = &'a String>,
    args: &mut OlangDriverArgs,
) -> OlangResult<bool> {
    if tok == "-ccopt" {
        let raw = take_next_value("-ccopt", iter)?;
        args.ccopts.extend(split_shell_words("olang", &raw)?);
    } else if tok == "-cclib" {
        let raw = take_next_value("-cclib", iter)?;
        args.cclibs.extend(split_shell_words("olang", &raw)?);
    } else if tok == "-ppx" {
        let raw = take_next_value("-ppx", iter)?;
        let _ = split_shell_words("olang", &raw)?;
        args.ppx_cmds.push(raw);
    } else if tok == "-a" {
        args.link_artifact_mode = LinkArtifactMode::LibraryArchive;
    } else if tok == "-shared" {
        args.link_artifact_mode = LinkArtifactMode::SharedPlugin;
    } else if tok == "-pack" {
        args.link_artifact_mode = LinkArtifactMode::PackedModule;
    } else if tok == "-for-pack" {
        let raw = take_next_value("-for-pack", iter)?;
        args.for_pack_prefix = Some(validate_dotted_module_path("-for-pack", &raw)?);
    } else if tok == "-output-obj" {
        args.link_artifact_mode = LinkArtifactMode::OutputObj;
    } else if tok == "-output-complete-obj" {
        args.link_artifact_mode = LinkArtifactMode::OutputCompleteObj;
    } else if tok == "-output-complete-exe" {
        args.link_artifact_mode = LinkArtifactMode::OutputCompleteExe;
    } else if apply_dune_compat_cli_flag(tok, iter, args)? {
        // Dune / opam compatibility flag applied.
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// Parses a `--cookie <key=expr>` or `-cookie <key=expr>` token into `(key, expr)`.
///
/// # Arguments
/// * `raw` - Raw `key=expr` string.
///
/// # Returns
/// Validated `(key, expr)` pair.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `=` is absent or `key` is blank.
fn parse_ppx_cookie_kv(raw: &str) -> OlangResult<(String, String)> {
    let Some((k, v)) = raw.split_once('=') else {
        return Err(OlangError::CliUsage {
            tool: "olang",
            message: format!("invalid --cookie '{raw}' (expected key=expr)"),
        });
    };
    let clean_k = k.trim();
    if clean_k.is_empty() {
        return Err(OlangError::CliUsage {
            tool: "olang",
            message: format!("empty cookie key in '{raw}'"),
        });
    }
    Ok((clean_k.to_owned(), v.trim().to_owned()))
}

/// Applies OCaml 5.5 `dune` / `opam` compatibility flags onto `args`.
///
/// Handles `-strict-sequence`, `-short-paths`, `-alert`, `-color`, `-error-style`, `-absname`,
/// `-unboxed-types`, `-rectypes`, `-nolabels`, `-principal`, `-safe-string`, `-thread`, `-custom`,
/// `-dllib`, `-dllpath`, `-annot`, `-bin-annot-occurrences`, `-stop-after`, `-dparsetree`,
/// `-dtypedtree`, `-dsource`, `-i`, `-nopervasives`, `-match-context-rows`, `-function-sections`,
/// `--ocaml-bridge`, and `--cookie`.
///
/// # Arguments
/// * `tok` - Current CLI token.
/// * `iter` - Remaining CLI argument iterator.
/// * `args` - Mutable [`OlangDriverArgs`] accumulator.
///
/// # Returns
/// `Ok(true)` if `tok` was consumed, `Ok(false)` otherwise.
///
/// # Errors
/// Returns [`OlangError`] on invalid values or missing arguments.
fn apply_dune_compat_cli_flag<'a>(
    tok: &str,
    iter: &mut impl Iterator<Item = &'a String>,
    args: &mut OlangDriverArgs,
) -> OlangResult<bool> {
    if tok == "-strict-sequence" {
        args.strict_sequence = StrictSequenceMode::Strict;
        args.warning_filters.apply_warning_spec("+10")?;
        args.warning_filters.apply_warn_error_spec("+10")?;
    } else if tok == "-no-strict-sequence" {
        args.strict_sequence = StrictSequenceMode::Relaxed;
    } else if tok == "-strict-formats" {
        args.strict_formats = StrictFormatsMode::Strict;
    } else if tok == "-no-strict-formats" {
        args.strict_formats = StrictFormatsMode::Legacy;
    } else if tok == "-short-paths" {
        args.short_paths = ShortPathsMode::ShortPaths;
    } else if tok == "-keep-locs" {
        args.keep_locs = KeepLocsMode::KeepLocs;
    } else if tok == "-no-keep-locs" {
        args.keep_locs = KeepLocsMode::StripLocs;
    } else if tok == "-keep-docs" {
        args.keep_docs = KeepDocsMode::KeepDocs;
    } else if tok == "-no-keep-docs" {
        args.keep_docs = KeepDocsMode::DropDocs;
    } else if tok == "-absname" {
        args.absname_mode = AbsnameMode::CanonicalAbsolute;
    } else if tok == "-no-absname" {
        args.absname_mode = AbsnameMode::Relative;
    } else if tok == "-unboxed-types" {
        args.unboxed_types_policy = UnboxedTypesPolicy::DefaultUnboxed;
    } else if tok == "-no-unboxed-types" {
        args.unboxed_types_policy = UnboxedTypesPolicy::ExplicitAttrOnly;
    } else if tok == "-rectypes" {
        args.rectypes_mode = RectypesMode::Equirecursive;
    } else if tok == "-nolabels" {
        args.labels_mode = LabelsMode::IgnoreLabels;
    } else if tok == "-principal" {
        args.principal_mode = PrincipalTypingMode::Principal;
    } else if tok == "-no-principal" {
        args.principal_mode = PrincipalTypingMode::Standard;
    } else if tok == "-safe-string" {
        // Default and sole string mutability mode in OCaml 5.5.
    } else if matches!(tok, "-thread" | "-vmthread") {
        args.thread_mode = ThreadFlagMode::SysthreadsEnabled;
    } else if tok == "-custom" {
        args.custom_runtime = CustomRuntimeMode::CustomEmbedded;
    } else if apply_dune_diag_or_pipeline_flag(tok, iter, args)? {
        // Diagnostic, stop-after, dump, or DLL flag applied.
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// Applies diagnostic, pipeline-stage, dump, DLL, and cookie flags onto `args`.
///
/// # Arguments
/// * `tok` - Current CLI token.
/// * `iter` - Remaining CLI argument iterator.
/// * `args` - Mutable [`OlangDriverArgs`] accumulator.
///
/// # Returns
/// `Ok(true)` if consumed, `Ok(false)` otherwise.
///
/// # Errors
/// Returns [`OlangError`] on malformed option values.
fn apply_dune_diag_or_pipeline_flag<'a>(
    tok: &str,
    iter: &mut impl Iterator<Item = &'a String>,
    args: &mut OlangDriverArgs,
) -> OlangResult<bool> {
    if tok == "-alert" {
        let raw = take_next_value("-alert", iter)?;
        let clean = require_non_empty_cli_val("-alert", &raw)?.to_owned();
        if clean.starts_with("++") || clean.starts_with('@') {
            args.warning_filters.apply_warning_spec("+3")?;
            args.warning_filters.apply_warn_error_spec("+3")?;
        } else if clean.starts_with("--") || clean.starts_with('-') {
            args.warning_filters.apply_warning_spec("-3")?;
        }
        args.alert_specs.push(clean);
    } else if tok == "-color" {
        let raw = take_next_value("-color", iter)?;
        args.color_mode = DiagnosticColorMode::from_cli_value(&raw)?;
    } else if let Some(raw) = tok.strip_prefix("-color=") {
        args.color_mode = DiagnosticColorMode::from_cli_value(raw)?;
    } else if tok == "-error-style" {
        let raw = take_next_value("-error-style", iter)?;
        args.error_style = DiagnosticErrorStyle::from_cli_value(&raw)?;
    } else if let Some(raw) = tok.strip_prefix("-error-style=") {
        args.error_style = DiagnosticErrorStyle::from_cli_value(raw)?;
    } else if tok == "-dllib" {
        let raw = take_next_value("-dllib", iter)?;
        args.dllibs.extend(split_shell_words("olang", &raw)?);
    } else if tok == "-dllpath" {
        let raw = take_next_value("-dllpath", iter)?;
        args.dllpaths
            .push(PathBuf::from(require_non_empty_cli_val("-dllpath", &raw)?));
    } else if tok == "-annot" {
        args.text_annot = TextAnnotMode::EmitTextAnnot;
    } else if tok == "-bin-annot-occurrences" {
        args.bin_annot = BinAnnotMode::EmitOcmt;
        args.bin_annot_occurrences = BinAnnotOccurrencesMode::TrackOccurrences;
    } else if tok == "-stop-after" {
        let raw = take_next_value("-stop-after", iter)?;
        args.stop_after = StopAfterStage::from_cli_value(&raw)?;
    } else if tok == "-dsource" {
        args.dump_flags.source = DumpIrFlag::Enabled;
    } else if tok == "-dparsetree" {
        args.dump_flags.parsetree = DumpIrFlag::Enabled;
    } else if tok == "-dtypedtree" {
        args.dump_flags.typedtree = DumpIrFlag::Enabled;
    } else if tok == "-i" {
        args.print_inferred_intf = PrintInferredIntfMode::PrintMliToStdout;
    } else if tok == "-nopervasives" {
        args.pervasives_mode = PervasivesOpenMode::NoPervasives;
    } else if tok == "-match-context-rows" {
        let raw = take_next_value("-match-context-rows", iter)?;
        let rows =
            raw.parse::<u32>()
                .ok()
                .filter(|&n| n >= 1)
                .ok_or_else(|| OlangError::CliUsage {
                    tool: "olang",
                    message: format!("invalid -match-context-rows '{raw}' (expected integer >= 1)"),
                })?;
        args.match_context_rows = rows;
    } else if tok == "-function-sections" {
        args.function_sections = FunctionSectionsMode::Enabled;
    } else if tok == "-no-function-sections" {
        args.function_sections = FunctionSectionsMode::Disabled;
    } else if tok == "--ocaml-bridge" {
        args.config_magic_style = ConfigMagicStyle::Ocaml55Bridge;
        args.artifact_ext_style = ArtifactExtensionStyle::OcamlStandard;
    } else if matches!(tok, "--cookie" | "-cookie") {
        let raw = take_next_value(tok, iter)?;
        args.ppx_cookies.push(parse_ppx_cookie_kv(&raw)?);
    } else if let Some(raw) = tok.strip_prefix("--cookie=") {
        args.ppx_cookies.push(parse_ppx_cookie_kv(raw)?);
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// Pending probe selector recorded while scanning CLI flags (`-vnum`, `-where`, `-config`, `-config-var`).
enum PendingProbe {
    /// `-vnum` probe.
    VersionNumber,
    /// `-where` probe.
    WhereStdlib,
    /// `-config` probe.
    FullConfig,
    /// `-config-var <key>` probe.
    ConfigVar(String),
}

/// Tracks whether `-c` and/or `-S` have been encountered on the command line.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct ObjectAsmFlagState {
    /// `-c` was seen.
    saw_c: bool,
    /// `-S` was seen.
    saw_s: bool,
}

/// Constructs default [`OlangDriverArgs`] prior to CLI token folding.
///
/// # Returns
/// Baseline [`OlangDriverArgs`].
fn default_driver_args() -> OlangDriverArgs {
    OlangDriverArgs {
        persona: DriverPersona::OlangNative,
        artifact_ext_style: ArtifactExtensionStyle::OlangCleanRoom,
        config_magic_style: ConfigMagicStyle::CleanRoomOlang,
        output_kind: DriverOutputKind::NativeExecutable,
        output_path: None,
        target_triple: None,
        include_dirs: Vec::new(),
        hidden_include_dirs: Vec::new(),
        opened_modules: Vec::new(),
        alias_deps: AliasDepsMode::TrackAliasDeps,
        opaque_mode: OpaqueMode::StandardCrossModule,
        intf_suffix: None,
        cmi_file: None,
        bin_annot: BinAnnotMode::Disabled,
        link_all: LinkAllMode::DefaultDeadStrip,
        pie_mode: PieLinkMode::DefaultPie,
        symbol_strip: SymbolStripMode::RetainSymbols,
        keep_asm: KeepAsmMode::Disabled,
        link_artifact_mode: LinkArtifactMode::Executable,
        for_pack_prefix: None,
        ccopts: Vec::new(),
        cclibs: Vec::new(),
        ppx_cmds: Vec::new(),
        warning_filters: WarningFilterSet::default(),
        warning_specs_ordered: Vec::new(),
        explicit_source_override: ExplicitSourceOverride::StandardExtensions,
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
        strict_sequence: StrictSequenceMode::Relaxed,
        strict_formats: StrictFormatsMode::Strict,
        short_paths: ShortPathsMode::Standard,
        keep_locs: KeepLocsMode::KeepLocs,
        keep_docs: KeepDocsMode::DropDocs,
        alert_specs: Vec::new(),
        color_mode: DiagnosticColorMode::Auto,
        error_style: DiagnosticErrorStyle::Contextual,
        absname_mode: AbsnameMode::Relative,
        unboxed_types_policy: UnboxedTypesPolicy::ExplicitAttrOnly,
        rectypes_mode: RectypesMode::Disabled,
        labels_mode: LabelsMode::TypedLabels,
        principal_mode: PrincipalTypingMode::Standard,
        thread_mode: ThreadFlagMode::DefaultDomains,
        custom_runtime: CustomRuntimeMode::StandardNative,
        dllibs: Vec::new(),
        dllpaths: Vec::new(),
        text_annot: TextAnnotMode::Disabled,
        bin_annot_occurrences: BinAnnotOccurrencesMode::Disabled,
        stop_after: StopAfterStage::FullPipeline,
        dump_flags: CompilerDumpFlags::default(),
        print_inferred_intf: PrintInferredIntfMode::Disabled,
        pervasives_mode: PervasivesOpenMode::ImplicitStdlibOpen,
        match_context_rows: 32,
        function_sections: FunctionSectionsMode::Enabled,
        ppx_cookies: Vec::new(),
        inputs: Vec::new(),
    }
}

/// Builds baseline [`OlangDriverArgs`] used internally by `olang-mklib` when compiling `.c` or `.cmxa` units.
///
/// # Arguments
/// * `target_triple` - Optional `--target` triple.
/// * `debug_mode` - [`MklibDebugMode`] (`-g`).
/// * `ccopts` - Forwarded `-ccopt` options.
///
/// # Returns
/// Configured [`OlangDriverArgs`].
pub(crate) fn default_driver_args_for_mklib(
    target_triple: Option<TargetTriple>,
    debug_mode: MklibDebugMode,
    ccopts: Vec<String>,
) -> OlangDriverArgs {
    let mut args = default_driver_args();
    args.target_triple = target_triple;
    if debug_mode == MklibDebugMode::Enabled {
        args.debug_info = DebugInfoMode::DwarfLineTables;
        args.debug_origin = DebugFlagOrigin::AutoFromDashG;
    }
    args.ccopts = ccopts;
    args
}

/// Folds a single output-stage token (`-c`, `-S`, `-emit-*`, `-E`, etc.) preserving non-clobbering `-c -S`.
///
/// # Arguments
/// * `tok` - Current CLI token.
/// * `obj_asm` - Mutable [`ObjectAsmFlagState`] tracking `-c` + `-S` combinations.
/// * `args` - Mutable [`OlangDriverArgs`] accumulator.
///
/// # Returns
/// `true` if `tok` was an output-stage flag, `false` otherwise.
fn apply_output_stage_token(
    tok: &str,
    obj_asm: &mut ObjectAsmFlagState,
    args: &mut OlangDriverArgs,
) -> bool {
    if tok == "-c" {
        obj_asm.saw_c = true;
        args.output_kind = DriverOutputKind::NativeObject;
        if obj_asm.saw_s {
            args.keep_asm = KeepAsmMode::EmitAssemblyAlongsideObject;
        }
        return true;
    }
    if tok == "-S" {
        obj_asm.saw_s = true;
        if obj_asm.saw_c {
            args.keep_asm = KeepAsmMode::EmitAssemblyAlongsideObject;
        } else {
            args.output_kind = DriverOutputKind::NativeAssembly;
        }
        return true;
    }
    if let Some(kind) = parse_output_kind_flag(tok) {
        args.output_kind = kind;
        return true;
    }
    false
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
fn extract_persona_and_install_cmd(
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

impl OlangDriverCommand {
    /// Parses `olang` CLI arguments (excluding `argv[0]`) under [`DriverPersona::OlangNative`].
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
        Self::parse_with_argv0("olang", raw_args)
    }

    /// Parses CLI arguments honoring `argv0` toolchain personas (`olang`, `ocamlopt`, `ocamlopt.opt`,
    /// `olang-mklib`, `ocamlmklib`).
    ///
    /// # Arguments
    /// * `argv0` - Invoked executable name (`argv[0]`).
    /// * `raw_args` - Slice of CLI argument strings following `argv[0]`.
    ///
    /// # Returns
    /// Validated [`OlangDriverCommand`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on unknown flags, missing flag values, invalid target triples, or empty inputs.
    pub fn parse_with_argv0(argv0: &str, raw_args: &[String]) -> OlangResult<Self> {
        let (persona, install_dir, eff_args) = extract_persona_and_install_cmd(argv0, raw_args)?;
        if let Some(bin_dir) = install_dir {
            return Ok(Self::InstallOpamAliases { bin_dir });
        }
        if persona == DriverPersona::OcamlMklib {
            return Ok(Self::Mklib(Box::new(OlangMklibCommand::parse(&eff_args)?)));
        }
        if eff_args.len() == 1
            && matches!(
                eff_args.first().map(String::as_str),
                Some("-version" | "--version")
            )
        {
            return Ok(Self::ShowVersion);
        }

        let mut args = default_driver_args();
        args.persona = persona;
        if persona == DriverPersona::OcamlOpt {
            args.artifact_ext_style = ArtifactExtensionStyle::OcamlStandard;
        }
        let mut obj_asm = ObjectAsmFlagState::default();
        let mut pending_probe: Option<PendingProbe> = None;
        let mut iter = eff_args.iter();
        while let Some(tok) = iter.next() {
            if tok == "-vnum" {
                pending_probe = Some(PendingProbe::VersionNumber);
            } else if tok == "-where" {
                pending_probe = Some(PendingProbe::WhereStdlib);
            } else if tok == "-config" {
                pending_probe = Some(PendingProbe::FullConfig);
            } else if tok == "-config-var" {
                pending_probe = Some(PendingProbe::ConfigVar(take_next_value(
                    "-config-var",
                    &mut iter,
                )?));
            } else if apply_output_stage_token(tok, &mut obj_asm, &mut args) {
                // Output mode applied.
            } else if tok == "-o" {
                args.output_path = Some(PathBuf::from(take_next_value("-o", &mut iter)?));
            } else if tok == "-I" {
                args.include_dirs
                    .push(PathBuf::from(take_next_value("-I", &mut iter)?));
            } else if tok == "-nostdlib" {
                args.stdlib_mode = StdlibLinkMode::NoStdlib;
            } else if apply_extended_codegen_flag(tok, &mut iter, &mut args)?
                || apply_build_system_cli_flag(tok, &mut iter, &mut args)?
            {
                // Extended codegen, WebAssembly, or Dune build-system flag applied.
            } else if tok == "-w" {
                let spec = take_next_value("-w", &mut iter)?;
                args.warning_filters.apply_warning_spec(&spec)?;
                args.warning_specs_ordered.push(spec.clone());
                args.warning_spec = Some(spec);
            } else if tok == "-warn-error" {
                let spec = take_next_value("-warn-error", &mut iter)?;
                args.warning_filters.apply_warn_error_spec(&spec)?;
                args.warn_error_spec = Some(spec);
            } else if tok == "-pp" {
                let raw_pp = take_next_value("-pp", &mut iter)?;
                let _ = split_shell_words("olang", &raw_pp)?;
                args.preprocessor_cmd = Some(raw_pp);
            } else if tok == "-Oclassic" {
                args.opt_level = OptimizationLevel::O1;
            } else if tok.starts_with("-O") {
                args.opt_level = OptimizationLevel::from_cli_flag(tok)?;
            } else if tok.starts_with('-') {
                return Err(OlangError::CliUsage {
                    tool: "olang",
                    message: format!("unknown flag '{tok}'"),
                });
            } else {
                args.inputs.push(DriverInput::parse_with_intf_suffix(
                    tok,
                    args.intf_suffix.as_deref(),
                )?);
            }
        }

        finalize_parsed_driver_command(args, pending_probe)
    }
}

/// Finalizes probe dispatch, `-g` target adaptation, `-thread` `+threads` injection, Wasm memory bounds,
/// and non-empty input validation on `args`.
///
/// # Arguments
/// * `args` - Populated [`OlangDriverArgs`].
/// * `pending_probe` - Optional [`PendingProbe`] (`-vnum`, `-where`, `-config`, `-config-var`).
///
/// # Returns
/// Validated [`OlangDriverCommand`].
///
/// # Errors
/// Returns [`OlangError`] on invalid Wasm memory bounds or empty compilation inputs.
fn finalize_parsed_driver_command(
    mut args: OlangDriverArgs,
    pending_probe: Option<PendingProbe>,
) -> OlangResult<OlangDriverCommand> {
    if let Some(probe) = pending_probe {
        let query = match probe {
            PendingProbe::VersionNumber => DriverProbeQuery::VersionNumber,
            PendingProbe::WhereStdlib => DriverProbeQuery::WhereStdlib,
            PendingProbe::FullConfig => DriverProbeQuery::FullConfig {
                target_triple: args.target_triple,
                magic_style: args.config_magic_style,
            },
            PendingProbe::ConfigVar(key) => DriverProbeQuery::ConfigVar {
                key,
                target_triple: args.target_triple,
                magic_style: args.config_magic_style,
            },
        };
        return Ok(OlangDriverCommand::Probe(query));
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

    Ok(OlangDriverCommand::Compile(Box::new(args)))
}
