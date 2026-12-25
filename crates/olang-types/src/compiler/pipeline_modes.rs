// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Compiler optimization levels, driver output kinds, pass pipelines, GC root modes, and `OcamlStandard`.

use olang_error::{OlangError, OlangResult};

use super::target_triple::{ObjectContainerFormat, TargetArchFamily, TargetTriple};

/// Optimization level selectable on the `olang` and `olang-opt` command lines (`-O0`..`-O3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimizationLevel {
    /// No optimization; fastest compile time (`-O0`).
    O0,
    /// Local scalar and CFG cleanup optimizations (`-O1`).
    O1,
    /// Standard functor, closure, unboxing, barrier, and LLVM mid-end optimizations (`-O2`).
    O2,
    /// Aggressive cross-function specialization and loop vectorization (`-O3`).
    O3,
}

impl OptimizationLevel {
    /// Parses a CLI optimization flag (`"-O0"`, `"-O1"`, `"-O2"`, or `"-O3"`).
    ///
    /// # Arguments
    /// * `flag` - CLI flag string to validate.
    ///
    /// # Returns
    /// Matching [`OptimizationLevel`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `flag` is not `-O0`..`-O3`.
    pub fn from_cli_flag(flag: &str) -> OlangResult<Self> {
        match flag {
            "-O0" => Ok(Self::O0),
            "-O1" => Ok(Self::O1),
            "-O2" => Ok(Self::O2),
            "-O3" => Ok(Self::O3),
            other => Err(OlangError::CliUsage {
                tool: "olang",
                message: format!("expected -O0, -O1, -O2, or -O3, got '{other}'"),
            }),
        }
    }

    /// Returns the canonical CLI flag (`"-O0"`..`"-O3"`).
    ///
    /// # Returns
    /// Static CLI flag slice.
    #[must_use]
    pub const fn as_cli_flag(self) -> &'static str {
        match self {
            Self::O0 => "-O0",
            Self::O1 => "-O1",
            Self::O2 => "-O2",
            Self::O3 => "-O3",
        }
    }
}

/// Artifact kind requested from the `olang` top-level compiler driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriverOutputKind {
    /// Normalized source with `#line` directives expanded (`-E`).
    PreprocessedSource,
    /// Lexical token stream dump (`-dump-tokens`).
    TokenDump,
    /// Canonical pretty-printed OCaml AST (`-fdebug-unparse`).
    UnparsedSource,
    /// Serialized `.ocmi` module signature interface (`-emit-cmi`).
    CompiledInterface,
    /// High-level `hloml` MLIR module (`-emit-hloml`).
    HlomlMlir,
    /// Low-level `oml` MLIR module (`-emit-oml`).
    OmlMlir,
    /// Lowered MLIR `llvm` dialect module (`-emit-llvm-dialect`).
    LlvmDialectMlir,
    /// Textual LLVM 23 IR `.ll` module (`-emit-llvm`).
    LlvmIrText,
    /// Target native assembly `.s` text (`-S`).
    NativeAssembly,
    /// Relocatable native object `.o` file (`-c`).
    NativeObject,
    /// Linked standalone native executable (default or `-o <exe>`).
    NativeExecutable,
}

/// Pass pipeline stage selectable in `olang-opt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptPassPipeline {
    /// Parse, verify IRDL constraints, and roundtrip-print without transforming IR.
    RoundtripOnly,
    /// Canonicalize and fold `hloml` operations (`--hloml-canonicalize`).
    HlomlCanonicalize,
    /// Promote non-escaping mutable `ref` cells to SSA registers (`--hloml-sroa-refs`).
    HlomlSroaRefs,
    /// Run high-level functor, closure, SROA, unboxing, and effect passes (`--hloml-opt`).
    HlomlOptimize,
    /// Lower `hloml` operations and types into the `oml` runtime dialect (`--convert-hloml-to-oml`).
    ConvertHlomlToOml,
    /// Run write-barrier elimination, young-alloc coalescing, and safepoint pruning (`--oml-opt`).
    OmlOptimize,
    /// Lower `oml` operations to MLIR `llvm` dialect with shadow-stack GC frametables (`--convert-oml-to-llvm`).
    ConvertOmlToLlvm,
    /// Lower `oml` operations to MLIR `llvm` dialect with `ptr addrspace(1)` `"statepoint-example"` GC (`--convert-oml-to-llvm-statepoints`).
    ConvertOmlToLlvmStatepoints,
    /// Lower `oml` operations to MLIR `llvm` dialect with coalesced `WebAssembly` linear shadow-stack GC (`--convert-oml-to-llvm-wasm`).
    ConvertOmlToLlvmWasm,
    /// Execute the complete `hloml -> oml -> llvm` optimization and lowering pipeline (`--O2`).
    FullO2Pipeline,
}

impl OptPassPipeline {
    /// Parses an `olang-opt` pass pipeline flag.
    ///
    /// # Arguments
    /// * `flag` - CLI pass selection flag.
    ///
    /// # Returns
    /// Matching [`OptPassPipeline`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `flag` is not a recognized pipeline flag.
    pub fn from_cli_flag(flag: &str) -> OlangResult<Self> {
        match flag {
            "--roundtrip" => Ok(Self::RoundtripOnly),
            "--hloml-canonicalize" => Ok(Self::HlomlCanonicalize),
            "--hloml-sroa-refs" => Ok(Self::HlomlSroaRefs),
            "--hloml-opt" => Ok(Self::HlomlOptimize),
            "--convert-hloml-to-oml" => Ok(Self::ConvertHlomlToOml),
            "--oml-opt" => Ok(Self::OmlOptimize),
            "--convert-oml-to-llvm" => Ok(Self::ConvertOmlToLlvm),
            "--convert-oml-to-llvm-statepoints" => Ok(Self::ConvertOmlToLlvmStatepoints),
            "--convert-oml-to-llvm-wasm" => Ok(Self::ConvertOmlToLlvmWasm),
            "--O2" => Ok(Self::FullO2Pipeline),
            other => Err(OlangError::CliUsage {
                tool: "olang-opt",
                message: format!("unknown pass pipeline flag '{other}'"),
            }),
        }
    }
}

/// GC stack-root representation and lowering strategy across `oml -> llvm` and LLVM 23 codegen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GcRootLoweringMode {
    /// Lower boxed `!oml.value` SSA values as `ptr addrspace(1)` under LLVM `"statepoint-example"`,
    /// emitting PC-indexed `.llvm_stackmaps` / `__llvm_stackmaps` tables with zero `volatile` spills.
    #[default]
    StatepointStackmaps,
    /// Fallback explicit `%gc_frame` `alloca` + `CamlDomainState::local_roots` linked shadow stack.
    ShadowStackFallback,
    /// Coalesced `GcLeaf`-elided linear-memory `CamlRootsBlock` shadow stack on WebAssembly.
    WasmLinearShadowStack,
}

impl GcRootLoweringMode {
    /// Selects the default [`GcRootLoweringMode`] for `triple`.
    ///
    /// # Arguments
    /// * `triple` - Target [`TargetTriple`].
    ///
    /// # Returns
    /// [`Self::WasmLinearShadowStack`] on [`ObjectContainerFormat::Wasm`],
    /// [`Self::StatepointStackmaps`] on `x86_64`, `aarch64`, and `riscv64` native targets, or
    /// [`Self::ShadowStackFallback`] on `s390x`/`ppc64le` ([`TargetArchFamily::Other`]).
    #[must_use]
    pub fn default_for_target(triple: &TargetTriple) -> Self {
        match (triple.object_format(), triple.arch_family()) {
            (ObjectContainerFormat::Wasm, _)
            | (_, TargetArchFamily::Wasm32 | TargetArchFamily::Wasm64) => {
                Self::WasmLinearShadowStack
            }
            (
                ObjectContainerFormat::MachO
                | ObjectContainerFormat::Elf
                | ObjectContainerFormat::CoffPe,
                TargetArchFamily::X86_64 | TargetArchFamily::Aarch64 | TargetArchFamily::Riscv64,
            ) => Self::StatepointStackmaps,
            (
                ObjectContainerFormat::MachO
                | ObjectContainerFormat::Elf
                | ObjectContainerFormat::CoffPe,
                TargetArchFamily::Other,
            ) => Self::ShadowStackFallback,
        }
    }

    /// Reports whether this mode lowers boxed `!oml.value` slots via `ptr addrspace(1)` LLVM statepoints.
    ///
    /// # Returns
    /// `true` iff `self == Self::StatepointStackmaps`.
    #[must_use]
    pub const fn uses_statepoints(self) -> bool {
        matches!(self, Self::StatepointStackmaps)
    }
}

/// Exhaustive OCaml 5.x language and standard library target era (`"ocaml5.0"`..`"ocaml5.5"`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OcamlStandard {
    /// OCaml 5.0 language and standard library surface (`"ocaml5.0"`).
    V5_0,
    /// OCaml 5.1 language and standard library surface (`"ocaml5.1"`, adds `Type`).
    V5_1,
    /// OCaml 5.2 language and standard library surface (`"ocaml5.2"`, adds `Dynarray` and local open patterns).
    V5_2,
    /// OCaml 5.3 language and standard library surface (`"ocaml5.3"`, adds `match ... with effect` arms and UTF-8 identifiers).
    V5_3,
    /// OCaml 5.4 language and standard library surface (`"ocaml5.4"`, adds labeled tuples, `iarray`, `Pair`, `Pqueue`, and `[@atomic]`).
    V5_4,
    /// OCaml 5.5 language and 80-unit standard library surface (`"ocaml5.5"`, adds polymorphic parameters, modular explicits, `let type`, and `Repr`).
    #[default]
    V5_5,
}

impl OcamlStandard {
    /// Ordered array of all 6 supported OCaml 5.x language standards from `V5_0` through `V5_5`.
    pub const ALL: [Self; 6] = [
        Self::V5_0,
        Self::V5_1,
        Self::V5_2,
        Self::V5_3,
        Self::V5_4,
        Self::V5_5,
    ];

    /// Parses an OCaml standard selector token (`"ocaml5.0"`..`"ocaml5.5"` or `"5.0"`..`"5.5"` / `"5.5.2"`).
    ///
    /// # Arguments
    /// * `raw` - Standard token string (case-insensitive ASCII).
    ///
    /// # Returns
    /// Matching [`OcamlStandard`] variant.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` is not a recognized OCaml 5.0–5.5 standard token.
    pub fn parse_token(raw: &str) -> OlangResult<Self> {
        let norm = raw.trim().to_ascii_lowercase();
        match norm.as_str() {
            "ocaml5.0" | "5.0" => Ok(Self::V5_0),
            "ocaml5.1" | "5.1" => Ok(Self::V5_1),
            "ocaml5.2" | "5.2" => Ok(Self::V5_2),
            "ocaml5.3" | "5.3" => Ok(Self::V5_3),
            "ocaml5.4" | "5.4" => Ok(Self::V5_4),
            "ocaml5.5" | "5.5" | "5.5.2" | "ocaml5.5.2" => Ok(Self::V5_5),
            _ => Err(OlangError::InvalidDomainValue {
                type_name: "OcamlStandard",
                rejected_value: raw.to_owned(),
                constraint: "expected one of ocaml5.0, ocaml5.1, ocaml5.2, ocaml5.3, ocaml5.4, or ocaml5.5",
            }),
        }
    }

    /// Returns the canonical `"ocaml5.x"` CLI/protocol token for this standard.
    ///
    /// # Returns
    /// Static `"ocaml5.0"`..`"ocaml5.5"` token slice.
    #[must_use]
    pub const fn as_token(self) -> &'static str {
        match self {
            Self::V5_0 => "ocaml5.0",
            Self::V5_1 => "ocaml5.1",
            Self::V5_2 => "ocaml5.2",
            Self::V5_3 => "ocaml5.3",
            Self::V5_4 => "ocaml5.4",
            Self::V5_5 => "ocaml5.5",
        }
    }

    /// Returns the human-readable `"OCaml 5.x"` display label for diagnostics.
    ///
    /// # Returns
    /// Static `"OCaml 5.0"`..`"OCaml 5.5"` label.
    #[must_use]
    pub const fn display_version(self) -> &'static str {
        match self {
            Self::V5_0 => "OCaml 5.0",
            Self::V5_1 => "OCaml 5.1",
            Self::V5_2 => "OCaml 5.2",
            Self::V5_3 => "OCaml 5.3",
            Self::V5_4 => "OCaml 5.4",
            Self::V5_5 => "OCaml 5.5",
        }
    }

    /// Returns the numeric minor release number (`0..=5`) within the OCaml 5.x series.
    ///
    /// # Returns
    /// Minor version integer `0`..=`5`.
    #[must_use]
    pub const fn minor_version(self) -> u8 {
        match self {
            Self::V5_0 => 0,
            Self::V5_1 => 1,
            Self::V5_2 => 2,
            Self::V5_3 => 3,
            Self::V5_4 => 4,
            Self::V5_5 => 5,
        }
    }

    /// Reports whether this target standard enables features introduced in `required`.
    ///
    /// # Arguments
    /// * `required` - Minimum [`OcamlStandard`] in which a feature or `Stdlib` module was introduced.
    ///
    /// # Returns
    /// `true` iff `self.minor_version() >= required.minor_version()`.
    #[must_use]
    pub const fn supports(self, required: Self) -> bool {
        self.minor_version() >= required.minor_version()
    }

    /// Returns the minimum [`OcamlStandard`] in which a `Stdlib` compilation unit was introduced.
    ///
    /// # Arguments
    /// * `module_name` - Capitalized `Stdlib` module identifier (e.g. `"Dynarray"`, `"Iarray"`, `"List"`).
    ///
    /// # Returns
    /// Minimum [`OcamlStandard`] providing `module_name` (`V5_0` for pre-5.1 modules).
    #[must_use]
    pub fn stdlib_module_min_standard(module_name: &str) -> Self {
        match module_name {
            "Type" => Self::V5_1,
            "Dynarray" => Self::V5_2,
            "Iarray" | "Pair" | "Pqueue" => Self::V5_4,
            "Repr" => Self::V5_5,
            _ => Self::V5_0,
        }
    }
}

impl std::fmt::Display for OcamlStandard {
    /// Formats this [`OcamlStandard`] as its canonical `"ocaml5.x"` token.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_token())
    }
}
