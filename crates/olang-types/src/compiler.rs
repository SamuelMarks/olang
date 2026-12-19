// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Validated compiler pipeline modes, target triples, arena node indices, and OCaml 5.5.2 identifiers.

use std::path::PathBuf;

use olang_error::{OlangError, OlangResult};

use crate::paths::NonEmptyText;
pub use crate::wasm::{
    PointerBitWidth, WASM_PAGE_SIZE_BYTES, WASM32_MAX_PAGES, WASM64_MAX_PAGES, WasmBindingsMode,
    WasmEhMode, WasmExecModel, WasmFeatureFlag, WasmFeatureSet, WasmFiberMode, WasmMemoryBounds,
    WasmMemorySharing, WasmOptMode, WasmPageCount, WasmStackBytes,
};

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

/// Validated LLVM target triple string (e.g. `"aarch64-apple-darwin"`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TargetTriple(String);

impl TargetTriple {
    /// Validates that `raw` contains at least two `-`-separated non-empty target components and no whitespace.
    ///
    /// # Arguments
    /// * `raw` - Candidate LLVM target triple string.
    ///
    /// # Returns
    /// Validated [`TargetTriple`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` contains whitespace or lacks `-`-separated segments.
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let owned = raw.into();
        let has_ws = owned.chars().any(char::is_whitespace);
        let mut parts = owned.split('-');
        let valid_segments = match (parts.next(), parts.next()) {
            (Some(arch), Some(vendor_or_os)) => {
                !arch.is_empty() && !vendor_or_os.is_empty() && parts.all(|seg| !seg.is_empty())
            }
            _ => false,
        };
        if has_ws || !valid_segments {
            return Err(OlangError::InvalidDomainValue {
                type_name: "TargetTriple",
                rejected_value: owned,
                constraint: "target triple must have >= 2 non-empty '-' segments and no whitespace",
            });
        }
        Ok(Self(owned))
    }

    /// Borrows the validated target triple string slice.
    ///
    /// # Returns
    /// Target triple `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Classifies the instruction-set architecture prefix of this target triple.
    ///
    /// # Returns
    /// [`TargetArchFamily`] matching the leading architecture component.
    #[must_use]
    pub fn arch_family(&self) -> TargetArchFamily {
        let lower = self.0.to_ascii_lowercase();
        if lower.starts_with("x86_64-") || lower.starts_with("amd64-") {
            TargetArchFamily::X86_64
        } else if lower.starts_with("aarch64-")
            || lower.starts_with("arm64-")
            || lower.starts_with("arm64e-")
        {
            TargetArchFamily::Aarch64
        } else if lower.starts_with("riscv64") {
            TargetArchFamily::Riscv64
        } else if lower.starts_with("wasm32-") {
            TargetArchFamily::Wasm32
        } else if lower.starts_with("wasm64-") {
            TargetArchFamily::Wasm64
        } else {
            TargetArchFamily::Other
        }
    }

    /// Reports whether this target triple targets 32-bit or 64-bit WebAssembly (`wasm32-*` / `wasm64-*`).
    ///
    /// # Returns
    /// `true` for [`TargetArchFamily::Wasm32`] and [`TargetArchFamily::Wasm64`].
    #[must_use]
    pub fn is_wasm(&self) -> bool {
        matches!(
            self.arch_family(),
            TargetArchFamily::Wasm32 | TargetArchFamily::Wasm64
        )
    }

    /// Classifies the operating-system and C/toolchain ABI environment of this target triple.
    ///
    /// # Returns
    /// [`TargetAbiEnv`] distinguishing WebAssembly (WASI p1/threads/p2/freestanding), Darwin Mach-O, Windows MSVC/GNU, and POSIX `SysV`.
    #[must_use]
    pub fn abi_env(&self) -> TargetAbiEnv {
        let lower = self.0.to_ascii_lowercase();
        if self.is_wasm() {
            if lower.contains("wasip2") {
                TargetAbiEnv::WasiPreview2
            } else if lower.contains("threads") && lower.contains("wasi") {
                TargetAbiEnv::WasiPreview1Threads
            } else if lower.contains("wasi") {
                TargetAbiEnv::WasiPreview1
            } else {
                TargetAbiEnv::WasmFreestanding
            }
        } else if lower.contains("apple") || lower.contains("darwin") {
            TargetAbiEnv::AppleDarwin
        } else if lower.contains("windows") {
            if lower.contains("gnu") {
                TargetAbiEnv::WindowsGnu
            } else {
                TargetAbiEnv::WindowsMsvc
            }
        } else {
            TargetAbiEnv::PosixSysV
        }
    }

    /// Determines the binary object and executable container format for this target triple.
    ///
    /// # Returns
    /// [`ObjectContainerFormat`] (`Wasm`, `MachO`, `CoffPe`, or `Elf`).
    #[must_use]
    pub fn object_format(&self) -> ObjectContainerFormat {
        match self.abi_env() {
            TargetAbiEnv::WasiPreview1
            | TargetAbiEnv::WasiPreview1Threads
            | TargetAbiEnv::WasiPreview2
            | TargetAbiEnv::WasmFreestanding => ObjectContainerFormat::Wasm,
            TargetAbiEnv::AppleDarwin => ObjectContainerFormat::MachO,
            TargetAbiEnv::WindowsMsvc | TargetAbiEnv::WindowsGnu => ObjectContainerFormat::CoffPe,
            TargetAbiEnv::PosixSysV => ObjectContainerFormat::Elf,
        }
    }

    /// Returns the canonical file-extension and library-naming convention for this target triple.
    ///
    /// # Returns
    /// [`ArtifactNamingConvention`] (`Posix`, `WindowsMsvc`, or `Wasm`).
    #[must_use]
    pub fn artifact_naming(&self) -> ArtifactNamingConvention {
        ArtifactNamingConvention::for_object_format(self.object_format())
    }
}

/// Typed index into an expression arena (`AstArena` / `TypedModule`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExprId(u32);

impl ExprId {
    /// Wraps a raw 0-based arena index into an [`ExprId`].
    ///
    /// # Arguments
    /// * `index` - 0-based slot index.
    ///
    /// # Returns
    /// [`ExprId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` slot index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Typed index into a pattern arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PatId(u32);

impl PatId {
    /// Wraps a raw 0-based arena index into a [`PatId`].
    ///
    /// # Arguments
    /// * `index` - 0-based slot index.
    ///
    /// # Returns
    /// [`PatId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` slot index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Typed index into a surface type-expression arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TypeExprId(u32);

impl TypeExprId {
    /// Wraps a raw 0-based arena index into a [`TypeExprId`].
    ///
    /// # Arguments
    /// * `index` - 0-based slot index.
    ///
    /// # Returns
    /// [`TypeExprId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` slot index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Typed index into a module-expression arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ModExprId(u32);

impl ModExprId {
    /// Wraps a raw 0-based arena index into a [`ModExprId`].
    ///
    /// # Arguments
    /// * `index` - 0-based slot index.
    ///
    /// # Returns
    /// [`ModExprId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` slot index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Typed index into a module-type (signature) arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ModTypeId(u32);

impl ModTypeId {
    /// Wraps a raw 0-based arena index into a [`ModTypeId`].
    ///
    /// # Arguments
    /// * `index` - 0-based slot index.
    ///
    /// # Returns
    /// [`ModTypeId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` slot index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Typed index into a class-expression arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ClassExprId(u32);

impl ClassExprId {
    /// Wraps a raw 0-based arena index into a [`ClassExprId`].
    ///
    /// # Arguments
    /// * `index` - 0-based slot index.
    ///
    /// # Returns
    /// [`ClassExprId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` slot index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Typed index into a class-type arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ClassTypeId(u32);

impl ClassTypeId {
    /// Wraps a raw 0-based arena index into a [`ClassTypeId`].
    ///
    /// # Arguments
    /// * `index` - 0-based slot index.
    ///
    /// # Returns
    /// [`ClassTypeId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` slot index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Typed index into a structure-item arena (`.ml` items).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StructItemId(u32);

impl StructItemId {
    /// Wraps a raw 0-based arena index into a [`StructItemId`].
    ///
    /// # Arguments
    /// * `index` - 0-based slot index.
    ///
    /// # Returns
    /// [`StructItemId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` slot index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Typed index into a signature-item arena (`.mli` items).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SigItemId(u32);

impl SigItemId {
    /// Wraps a raw 0-based arena index into a [`SigItemId`].
    ///
    /// # Arguments
    /// * `index` - 0-based slot index.
    ///
    /// # Returns
    /// [`SigItemId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` slot index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Unique resolved symbol identifier assigned by `olang-sema`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SymbolId(u32);

impl SymbolId {
    /// Wraps a raw 0-based symbol index into a [`SymbolId`].
    ///
    /// # Arguments
    /// * `index` - 0-based symbol table index.
    ///
    /// # Returns
    /// [`SymbolId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` symbol index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Inference type-variable identifier inside `TypeArena`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TypeVarId(u32);

impl TypeVarId {
    /// Wraps a raw 0-based unification variable slot into a [`TypeVarId`].
    ///
    /// # Arguments
    /// * `index` - 0-based unification variable index.
    ///
    /// # Returns
    /// [`TypeVarId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` variable index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Rémy Hindley-Milner generalization binding level (`0` = top-level).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TypeLevel(u32);

impl TypeLevel {
    /// Root binding level (`0`).
    pub const ROOT: Self = Self(0);

    /// Wraps a raw binding depth into a [`TypeLevel`].
    ///
    /// # Arguments
    /// * `depth` - Lexical `let`-generalization depth.
    ///
    /// # Returns
    /// [`TypeLevel`] value.
    #[must_use]
    pub const fn new(depth: u32) -> Self {
        Self(depth)
    }

    /// Returns the nested child [`TypeLevel`] (`depth + 1` saturating).
    ///
    /// # Returns
    /// Incremented [`TypeLevel`].
    #[must_use]
    pub const fn next_nested(self) -> Self {
        Self(self.0.saturating_add(1))
    }

    /// Returns the raw integer depth.
    ///
    /// # Returns
    /// Underlying `u32` depth.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Rigid skolem identifier minted for locally abstract `(type a)` and GADT existential witnesses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SkolemId(u32);

impl SkolemId {
    /// Wraps a raw skolem counter into a [`SkolemId`].
    ///
    /// # Arguments
    /// * `index` - Unique 0-based skolem counter.
    ///
    /// # Returns
    /// [`SkolemId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw `u32` skolem counter.
    ///
    /// # Returns
    /// Underlying `u32` counter.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Generative identity stamp minted for types, exceptions, and generative functor applications.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StampId(u32);

impl StampId {
    /// Wraps a raw generative stamp counter into a [`StampId`].
    ///
    /// # Arguments
    /// * `index` - Unique 0-based stamp counter.
    ///
    /// # Returns
    /// [`StampId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw `u32` stamp counter.
    ///
    /// # Returns
    /// Underlying `u32` counter.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Reports whether `ch` is a valid OCaml 5.5.2 identifier continuation character.
///
/// # Arguments
/// * `ch` - Unicode scalar character after position 0 of an identifier.
///
/// # Returns
/// `true` if `ch` is alphanumeric (ASCII or UTF-8), `'_'`, or `'\''`.
#[must_use]
pub fn is_ocaml_ident_continue(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_' || ch == '\''
}

/// Reports whether `ch` is a valid OCaml 5.5.2 lowercase identifier initial character (including UTF-8 5.3+).
///
/// # Arguments
/// * `ch` - First Unicode scalar character of a candidate lowercase identifier.
///
/// # Returns
/// `true` if `ch` is `'_'` or a lowercase Unicode/ASCII letter.
#[must_use]
pub const fn is_ocaml_lower_start(ch: char) -> bool {
    ch == '_' || ch.is_lowercase()
}

/// Validated OCaml lowercase identifier (`value`, `type`, `method`, or `instance-variable` name; not bare `"_"`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LowerIdent(String);

impl LowerIdent {
    /// Validates an OCaml lowercase identifier (rejecting empty strings, bare `"_"`, and non-lowercase initials).
    ///
    /// # Arguments
    /// * `raw` - Candidate identifier text.
    ///
    /// # Returns
    /// Validated [`LowerIdent`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` violates OCaml lowercase identifier syntax.
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let s = raw.into();
        let mut chars = s.chars();
        let valid = chars.next().is_some_and(|first| {
            s != "_" && is_ocaml_lower_start(first) && chars.all(is_ocaml_ident_continue)
        });
        if !valid {
            return Err(OlangError::InvalidDomainValue {
                type_name: "LowerIdent",
                rejected_value: s,
                constraint: "must start with lowercase letter or '_' (not bare '_') followed by ident chars",
            });
        }
        Ok(Self(s))
    }

    /// Borrows the validated identifier slice.
    ///
    /// # Returns
    /// Identifier `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Validated OCaml uppercase identifier (`Constructor`, `Exception`, `Module`, or `Functor` name).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct UpperIdent(String);

impl UpperIdent {
    /// Validates an OCaml uppercase identifier starting with ASCII `'A'..='Z'`.
    ///
    /// # Arguments
    /// * `raw` - Candidate uppercase identifier text.
    ///
    /// # Returns
    /// Validated [`UpperIdent`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` does not start with `'A'..='Z'` or has invalid chars.
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let s = raw.into();
        let mut chars = s.chars();
        let valid = chars
            .next()
            .is_some_and(|first| first.is_ascii_uppercase() && chars.all(is_ocaml_ident_continue));
        if !valid {
            return Err(OlangError::InvalidDomainValue {
                type_name: "UpperIdent",
                rejected_value: s,
                constraint: "must start with ASCII 'A'..='Z' followed by identifier characters",
            });
        }
        Ok(Self(s))
    }

    /// Constructs the special OCaml `()` unit variant constructor identifier (`type t = | ()`).
    ///
    /// # Returns
    /// [`UpperIdent`] representing `"()"`.
    #[must_use]
    pub fn unit_ctor() -> Self {
        Self(String::from("()"))
    }

    /// Constructs the special OCaml `[]` nil variant/GADT constructor identifier (`type ('a, 'b) t = [] : ('a, 'a) t`).
    ///
    /// # Returns
    /// [`UpperIdent`] representing `"[]"`.
    #[must_use]
    pub fn nil_ctor() -> Self {
        Self(String::from("[]"))
    }

    /// Constructs the special OCaml `( :: )` cons variant/GADT constructor identifier (`| ( :: ) : 'a * ('b, 'c) t -> ('a -> 'b, 'c) t`).
    ///
    /// # Returns
    /// [`UpperIdent`] representing `"( :: )"`.
    #[must_use]
    pub fn cons_ctor() -> Self {
        Self(String::from("( :: )"))
    }

    /// Borrows the validated uppercase identifier slice.
    ///
    /// # Returns
    /// Identifier `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Validated OCaml parameter or labeled-tuple label identifier (without leading `~` or `?` or trailing `:`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LabelIdent(String);

impl LabelIdent {
    /// Validates a parameter or tuple label name using [`LowerIdent`] lexical rules.
    ///
    /// # Arguments
    /// * `raw` - Candidate label name without `~`, `?`, or `:`.
    ///
    /// # Returns
    /// Validated [`LabelIdent`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` is not a valid lowercase label identifier.
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let s = raw.into();
        if LowerIdent::new(s.clone()).is_err() {
            return Err(OlangError::InvalidDomainValue {
                type_name: "LabelIdent",
                rejected_value: s,
                constraint: "label must obey OCaml lowercase identifier syntax",
            });
        }
        Ok(Self(s))
    }

    /// Borrows the validated label slice.
    ///
    /// # Returns
    /// Label `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<LowerIdent> for LabelIdent {
    /// Converts a validated [`LowerIdent`] into a [`LabelIdent`] without re-allocating.
    ///
    /// # Arguments
    /// * `ident` - Validated lowercase identifier.
    ///
    /// # Returns
    /// Equivalent [`LabelIdent`].
    fn from(ident: LowerIdent) -> Self {
        Self(ident.0)
    }
}

impl From<LabelIdent> for LowerIdent {
    /// Converts a validated [`LabelIdent`] into a [`LowerIdent`] without re-allocating.
    ///
    /// # Arguments
    /// * `label` - Validated parameter or tuple label.
    ///
    /// # Returns
    /// Equivalent [`LowerIdent`].
    fn from(label: LabelIdent) -> Self {
        Self(label.0)
    }
}

/// Validated polymorphic variant constructor name (without the leading backtick `` ` ``).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PolyVarName(String);

impl PolyVarName {
    /// Validates a polymorphic variant tag identifier (non-empty, starting with alphabetic or `'_'`).
    ///
    /// # Arguments
    /// * `raw` - Tag name following `` ` ``.
    ///
    /// # Returns
    /// Validated [`PolyVarName`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` is empty or contains non-identifier characters.
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let s = raw.into();
        let mut chars = s.chars();
        let valid = chars.next().is_some_and(|first| {
            (first.is_alphabetic() || first == '_') && chars.all(is_ocaml_ident_continue)
        });
        if !valid {
            return Err(OlangError::InvalidDomainValue {
                type_name: "PolyVarName",
                rejected_value: s,
                constraint: "polymorphic variant tag must start with letter or '_' followed by ident chars",
            });
        }
        Ok(Self(s))
    }

    /// Borrows the validated polymorphic variant tag name.
    ///
    /// # Returns
    /// Tag name `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Validated OCaml symbolic prefix or infix operator token (e.g. `"|+>"`, `"@@"`, `"!+"`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct OperatorIdent(String);

impl OperatorIdent {
    /// Validates that `raw` is non-empty and consists solely of legal OCaml operator punctuation characters.
    ///
    /// # Arguments
    /// * `raw` - Candidate operator symbol text.
    ///
    /// # Returns
    /// Validated [`OperatorIdent`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` is empty or contains non-operator characters.
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let s = raw.into();
        let sym_chars = |ch: char| "!$&*+-./:<=>?@^|~%#".contains(ch);
        let is_let_op = (s.starts_with("let") || s.starts_with("and"))
            && s.len() > 3
            && s.chars().skip(3).all(sym_chars);
        let valid = (!s.is_empty() && s.chars().all(sym_chars)) || is_let_op;
        if !valid {
            return Err(OlangError::InvalidDomainValue {
                type_name: "OperatorIdent",
                rejected_value: s,
                constraint: "operator must be non-empty and contain only '!$&*+-./:<=>?@^|~%#'",
            });
        }
        Ok(Self(s))
    }

    /// Borrows the validated operator string slice.
    ///
    /// # Returns
    /// Operator `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Validated OCaml 5.5 nominal FFI external type tag (`type t = external "tag"`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExternalTypeTag(String);

impl ExternalTypeTag {
    /// Validates that the external type tag string is non-empty after trimming whitespace.
    ///
    /// # Arguments
    /// * `raw` - External type string literal contents.
    ///
    /// # Returns
    /// Validated [`ExternalTypeTag`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` is empty or whitespace-only.
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let s = raw.into();
        if s.trim().is_empty() {
            return Err(OlangError::InvalidDomainValue {
                type_name: "ExternalTypeTag",
                rejected_value: s,
                constraint: "external nominal type tag must not be empty or whitespace",
            });
        }
        Ok(Self(s))
    }

    /// Borrows the external nominal type tag slice.
    ///
    /// # Returns
    /// Tag `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Validated OCaml attribute or extension dotted identifier (e.g. `"unboxed"`, `"atomic.loc"`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AttrName(String);

impl AttrName {
    /// Validates a non-empty `.`-separated attribute or extension identifier path.
    ///
    /// # Arguments
    /// * `raw` - Attribute or extension name without `[@`, `[%`, or `]`.
    ///
    /// # Returns
    /// Validated [`AttrName`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if any `.`-separated segment is empty or non-identifier.
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let s = raw.into();
        let valid = !s.is_empty()
            && s.split('.')
                .all(|seg| !seg.is_empty() && seg.chars().all(is_ocaml_ident_continue));
        if !valid {
            return Err(OlangError::InvalidDomainValue {
                type_name: "AttrName",
                rejected_value: s,
                constraint: "attribute/extension name must have non-empty identifier segments",
            });
        }
        Ok(Self(s))
    }

    /// Borrows the validated attribute or extension name slice.
    ///
    /// # Returns
    /// Attribute name `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Static array element representation classification resolved during semantic/lowering analysis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArrayStorageKind {
    /// Polymorphic or uniform 64-bit tagged/boxed OCaml `value` array requiring tag/barrier dispatch.
    GenericValue,
    /// Statically proven contiguous unboxed IEEE-754 `f64` array (`Double_array_tag = 254` / `floatarray`).
    UniformFloat64,
}

impl ArrayStorageKind {
    /// Returns the canonical MLIR attribute string representation for `self`.
    ///
    /// # Returns
    /// Static `snake_case` attribute token (`"generic_value"` or `"uniform_float64"`).
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::GenericValue => "generic_value",
            Self::UniformFloat64 => "uniform_float64",
        }
    }

    /// Parses an MLIR attribute string into an [`ArrayStorageKind`].
    ///
    /// # Arguments
    /// * `raw` - Raw attribute token string to decode.
    ///
    /// # Returns
    /// `Some(kind)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "generic_value" => Some(Self::GenericValue),
            "uniform_float64" => Some(Self::UniformFloat64),
            _ => None,
        }
    }
}

/// Explicit array/bytes/string bounds-checking policy replacing raw boolean flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BoundsCheckMode {
    /// Emit a runtime unsigned bounds guard raising `Invalid_argument("index out of bounds")` on failure.
    Checked,
    /// Statically proven `0 <= idx < len` by induction-interval analysis; omit runtime branch safely.
    ProvablyInBounds,
    /// Explicit `Array.unsafe_get` / `Array.unsafe_set` / `Float.Array.unsafe_*` requested in source.
    ExplicitUnsafe,
}

impl BoundsCheckMode {
    /// Returns the canonical MLIR `bounds_mode` attribute string representation for `self`.
    ///
    /// # Returns
    /// Static `snake_case` attribute token (`"checked"`, `"provably_in_bounds"`, or `"explicit_unsafe"`).
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::Checked => "checked",
            Self::ProvablyInBounds => "provably_in_bounds",
            Self::ExplicitUnsafe => "explicit_unsafe",
        }
    }

    /// Parses an MLIR `bounds_mode` attribute string into a [`BoundsCheckMode`].
    ///
    /// # Arguments
    /// * `raw` - Raw attribute token string to decode.
    ///
    /// # Returns
    /// `Some(mode)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "checked" => Some(Self::Checked),
            "provably_in_bounds" => Some(Self::ProvablyInBounds),
            "explicit_unsafe" => Some(Self::ExplicitUnsafe),
            _ => None,
        }
    }
}

/// Memory placement decision produced by aggregate escape analysis (`hloml-stack-alloc`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AllocPlacement {
    /// Value may escape the frame or cross a loop backedge; allocate on the domain minor heap.
    MinorHeap,
    /// Value is provably non-escaping and non-loop-carried; allocate on the function entry `alloca` frame.
    StackFrame,
}

impl AllocPlacement {
    /// Returns the canonical MLIR attribute string representation for `self`.
    ///
    /// # Returns
    /// Static `snake_case` attribute token (`"minor_heap"` or `"stack_frame"`).
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::MinorHeap => "minor_heap",
            Self::StackFrame => "stack_frame",
        }
    }

    /// Parses an MLIR attribute string into an [`AllocPlacement`].
    ///
    /// # Arguments
    /// * `raw` - Raw attribute token string to decode.
    ///
    /// # Returns
    /// `Some(placement)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "minor_heap" => Some(Self::MinorHeap),
            "stack_frame" => Some(Self::StackFrame),
            _ => None,
        }
    }
}

/// Effect-handler region lowering strategy classified by `hloml-fuse-local-effects`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EffectFusionKind {
    /// Body performs zero effects; inline directly and elide fiber stack allocation completely.
    EffectFreeBody,
    /// Every handled arm resumes `k` at most once in tail position without `k` escaping; lower to CFG jumps.
    OneShotTailResumptive,
    /// Continuation `k` escapes or resumes non-tail; lower via full OCaml 5 runtime fiber stack switching.
    GeneralFiber,
}

impl EffectFusionKind {
    /// Returns the canonical MLIR attribute string representation for `self`.
    ///
    /// # Returns
    /// Static `snake_case` attribute token (`"effect_free_body"`, `"one_shot_tail_resumptive"`, or `"general_fiber"`).
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::EffectFreeBody => "effect_free_body",
            Self::OneShotTailResumptive => "one_shot_tail_resumptive",
            Self::GeneralFiber => "general_fiber",
        }
    }

    /// Parses an MLIR attribute string into an [`EffectFusionKind`].
    ///
    /// # Arguments
    /// * `raw` - Raw attribute token string to decode.
    ///
    /// # Returns
    /// `Some(kind)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "effect_free_body" => Some(Self::EffectFreeBody),
            "one_shot_tail_resumptive" => Some(Self::OneShotTailResumptive),
            "general_fiber" => Some(Self::GeneralFiber),
            _ => None,
        }
    }
}

/// Interprocedural GC safepoint and heap-relocation effect summary for an `oml`/`llvm` function.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GcLeafStatus {
    /// Function (and its transitive call SCC) never allocates, polls safepoints, or triggers GC relocation.
    GcLeaf,
    /// Function may allocate on the heap, switch fibers, poll safepoints, or invoke a non-leaf callee.
    MayTriggerGc,
}

impl GcLeafStatus {
    /// Returns the canonical MLIR attribute string representation for `self`.
    ///
    /// # Returns
    /// Static `snake_case` attribute token (`"gc_leaf"` or `"may_trigger_gc"`).
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::GcLeaf => "gc_leaf",
            Self::MayTriggerGc => "may_trigger_gc",
        }
    }

    /// Parses an MLIR attribute string into a [`GcLeafStatus`].
    ///
    /// # Arguments
    /// * `raw` - Raw attribute token string to decode.
    ///
    /// # Returns
    /// `Some(status)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "gc_leaf" => Some(Self::GcLeaf),
            "may_trigger_gc" => Some(Self::MayTriggerGc),
            _ => None,
        }
    }
}

/// Static equality representation hint guiding polymorphic `=` / `<>` (`hloml.cmp`) lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalarEqHint {
    /// Requires structural `@olang_rt_caml_equal` inspection (floats, strings, boxed ints, aggregates, `'a`).
    GenericVal,
    /// At least one operand is a pure tagged immediate (`int`, `bool`, `char`, `unit`, nullary ADT); 1-cycle `icmp` is exact.
    ImmediateScalar,
}

impl ScalarEqHint {
    /// Returns the canonical MLIR `eq_hint` attribute string representation for `self`.
    ///
    /// # Returns
    /// Static `snake_case` attribute token (`"generic_val"` or `"immediate_scalar"`).
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::GenericVal => "generic_val",
            Self::ImmediateScalar => "immediate_scalar",
        }
    }

    /// Parses an MLIR `eq_hint` attribute string into a [`ScalarEqHint`].
    ///
    /// # Arguments
    /// * `raw` - Raw attribute token string to decode.
    ///
    /// # Returns
    /// `Some(hint)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "generic_val" => Some(Self::GenericVal),
            "immediate_scalar" => Some(Self::ImmediateScalar),
            _ => None,
        }
    }
}

/// Instruction-set architecture family derived from a [`TargetTriple`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TargetArchFamily {
    /// 64-bit x86 (`x86_64` / `amd64`).
    X86_64,
    /// 64-bit ARM (`aarch64` / `arm64` / `arm64e`).
    Aarch64,
    /// 64-bit RISC-V (`riscv64` / `riscv64gc`).
    Riscv64,
    /// 32-bit WebAssembly (`wasm32-*`).
    Wasm32,
    /// 64-bit Memory64 WebAssembly (`wasm64-*`).
    Wasm64,
    /// Any other LLVM target architecture prefix.
    Other,
}

impl TargetArchFamily {
    /// Returns the native pointer bit width for `self` (`32` bits on `Wasm32`, `64` bits on 64-bit architectures).
    ///
    /// # Returns
    /// [`PointerBitWidth::Bits32`] for [`Self::Wasm32`], or [`PointerBitWidth::Bits64`] otherwise.
    #[must_use]
    pub const fn pointer_bit_width(self) -> PointerBitWidth {
        match self {
            Self::Wasm32 => PointerBitWidth::Bits32,
            Self::X86_64 | Self::Aarch64 | Self::Riscv64 | Self::Wasm64 | Self::Other => {
                PointerBitWidth::Bits64
            }
        }
    }

    /// Returns the canonical lowercase token for `self`.
    ///
    /// # Returns
    /// Static architecture family token.
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::Aarch64 => "aarch64",
            Self::Riscv64 => "riscv64",
            Self::Wasm32 => "wasm32",
            Self::Wasm64 => "wasm64",
            Self::Other => "other",
        }
    }

    /// Parses a canonical token into a [`TargetArchFamily`].
    ///
    /// # Arguments
    /// * `raw` - Architecture family token to decode.
    ///
    /// # Returns
    /// `Some(family)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "x86_64" => Some(Self::X86_64),
            "aarch64" => Some(Self::Aarch64),
            "riscv64" => Some(Self::Riscv64),
            "wasm32" => Some(Self::Wasm32),
            "wasm64" => Some(Self::Wasm64),
            "other" => Some(Self::Other),
            _ => None,
        }
    }
}

/// Binary object and executable container format derived from a [`TargetTriple`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ObjectContainerFormat {
    /// Apple Mach-O object/executable container (`*-apple-*`).
    MachO,
    /// Executable and Linkable Format (`*-linux-*`, `*-freebsd-*`, etc.).
    Elf,
    /// Portable Executable / Common Object File Format (`*-windows-*`).
    CoffPe,
    /// WebAssembly binary format (`\0asm\x01\0\0\0`, `wasm32-*` / `wasm64-*`).
    Wasm,
}

impl ObjectContainerFormat {
    /// Returns the canonical lowercase token for `self`.
    ///
    /// # Returns
    /// Static container format token (`"macho"`, `"elf"`, `"coff_pe"`, or `"wasm"`).
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::MachO => "macho",
            Self::Elf => "elf",
            Self::CoffPe => "coff_pe",
            Self::Wasm => "wasm",
        }
    }

    /// Parses a canonical token into an [`ObjectContainerFormat`].
    ///
    /// # Arguments
    /// * `raw` - Container format token to decode.
    ///
    /// # Returns
    /// `Some(fmt)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "macho" => Some(Self::MachO),
            "elf" => Some(Self::Elf),
            "coff_pe" => Some(Self::CoffPe),
            "wasm" => Some(Self::Wasm),
            _ => None,
        }
    }
}

/// Operating-system and C/toolchain ABI environment classified from a [`TargetTriple`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TargetAbiEnv {
    /// POSIX System V ELF ABI (Linux, BSD, etc.).
    PosixSysV,
    /// Apple Darwin Mach-O ABI (macOS, iOS).
    AppleDarwin,
    /// Native Windows Microsoft Visual C++ (`*-windows-msvc`) PE/COFF ABI.
    WindowsMsvc,
    /// Windows MinGW/GNU (`*-windows-gnu` / `*-windows-gnullvm`) PE/COFF ABI.
    WindowsGnu,
    /// WASI Preview 1 (`wasm32-wasip1`, `wasm32-wasi`, `wasm64-wasip1`).
    WasiPreview1,
    /// Multithreaded WASI Preview 1 with shared linear memory and atomics (`wasm32-wasip1-threads`).
    WasiPreview1Threads,
    /// WASI Preview 2 Component Model (`wasm32-wasip2`).
    WasiPreview2,
    /// Freestanding WebAssembly (`wasm32-unknown-unknown`, `wasm64-unknown-unknown`).
    WasmFreestanding,
}

impl TargetAbiEnv {
    /// Returns the canonical lowercase token for `self`.
    ///
    /// # Returns
    /// Static ABI environment token.
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::PosixSysV => "posix_sysv",
            Self::AppleDarwin => "apple_darwin",
            Self::WindowsMsvc => "windows_msvc",
            Self::WindowsGnu => "windows_gnu",
            Self::WasiPreview1 => "wasi_p1",
            Self::WasiPreview1Threads => "wasi_p1_threads",
            Self::WasiPreview2 => "wasi_p2",
            Self::WasmFreestanding => "wasm_freestanding",
        }
    }

    /// Parses a canonical token into a [`TargetAbiEnv`].
    ///
    /// # Arguments
    /// * `raw` - ABI environment token to decode.
    ///
    /// # Returns
    /// `Some(env)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "posix_sysv" => Some(Self::PosixSysV),
            "apple_darwin" => Some(Self::AppleDarwin),
            "windows_msvc" => Some(Self::WindowsMsvc),
            "windows_gnu" => Some(Self::WindowsGnu),
            "wasi_p1" => Some(Self::WasiPreview1),
            "wasi_p1_threads" => Some(Self::WasiPreview1Threads),
            "wasi_p2" => Some(Self::WasiPreview2),
            "wasm_freestanding" => Some(Self::WasmFreestanding),
            _ => None,
        }
    }
}

/// LLVM calling convention attached to lowered `llvm.func` definitions and `llvm.call` sites.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LlvmCallingConv {
    /// Target platform C ABI (`#llvm.cconv<ccc>`).
    #[default]
    Ccc,
    /// Guaranteed tail-call / register-rich calling convention (`#llvm.cconv<tailcc>`).
    TailCc,
    /// Fast internal LLVM register calling convention (`#llvm.cconv<fastcc>`).
    FastCc,
    /// Explicit Microsoft x64 calling convention (`#llvm.cconv<win64cc>`).
    Win64Cc,
}

impl LlvmCallingConv {
    /// Returns the MLIR `llvm` dialect `#llvm.cconv<...>` attribute syntax for `self`.
    ///
    /// # Returns
    /// Static MLIR `#llvm.cconv<...>` syntax slice.
    #[must_use]
    pub const fn mlir_attr_syntax(self) -> &'static str {
        match self {
            Self::Ccc => "#llvm.cconv<ccc>",
            Self::TailCc => "#llvm.cconv<tailcc>",
            Self::FastCc => "#llvm.cconv<fastcc>",
            Self::Win64Cc => "#llvm.cconv<win64cc>",
        }
    }

    /// Returns the short LLVM calling-convention keyword (`"ccc"`, `"tailcc"`, `"fastcc"`, `"win64cc"`).
    ///
    /// # Returns
    /// Static calling-convention keyword.
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::Ccc => "ccc",
            Self::TailCc => "tailcc",
            Self::FastCc => "fastcc",
            Self::Win64Cc => "win64cc",
        }
    }

    /// Parses a short LLVM calling-convention keyword into an [`LlvmCallingConv`].
    ///
    /// # Arguments
    /// * `raw` - Calling-convention keyword to decode.
    ///
    /// # Returns
    /// `Some(cc)` if `raw` matches a supported keyword, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "ccc" => Some(Self::Ccc),
            "tailcc" => Some(Self::TailCc),
            "fastcc" => Some(Self::FastCc),
            "win64cc" => Some(Self::Win64Cc),
            _ => None,
        }
    }
}

/// Microsoft Visual C++ Universal CRT linkage mode (`/MD` vs `/MT`) keeping C stubs and `olang_rt.lib` aligned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MsvcCrtLinkage {
    /// Dynamic multithreaded DLL CRT (`/MD` -> `msvcrt.lib` + `vcruntime.lib` + `ucrt.lib`).
    #[default]
    DynamicMd,
    /// Static multithreaded CRT (`/MT` -> `libcmt.lib` + `libvcruntime.lib` + `libucrt.lib`).
    StaticMt,
}

impl MsvcCrtLinkage {
    /// Returns the `cl.exe` / `clang-cl.exe` compiler flag (`"/MD"` or `"/MT"`).
    ///
    /// # Returns
    /// Static `cl.exe` CRT flag.
    #[must_use]
    pub const fn cl_flag(self) -> &'static str {
        match self {
            Self::DynamicMd => "/MD",
            Self::StaticMt => "/MT",
        }
    }

    /// Returns the lowercase canonical CLI/attribute value (`"md"` or `"mt"`).
    ///
    /// # Returns
    /// Static lowercase CRT linkage token.
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::DynamicMd => "md",
            Self::StaticMt => "mt",
        }
    }

    /// Parses a lowercase canonical token (`"md"` or `"mt"`) into an [`MsvcCrtLinkage`].
    ///
    /// # Arguments
    /// * `raw` - Token string to decode.
    ///
    /// # Returns
    /// `Some(linkage)` if `raw` is `"md"` or `"mt"`, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "md" => Some(Self::DynamicMd),
            "mt" => Some(Self::StaticMt),
            _ => None,
        }
    }

    /// Parses an `olang` CLI `-mscrt=<mode>` argument (`"md"`, `"/MD"`, `"mt"`, or `"/MT"`).
    ///
    /// # Arguments
    /// * `raw` - Raw `-mscrt=` value supplied on the CLI.
    ///
    /// # Returns
    /// Validated [`MsvcCrtLinkage`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `raw` is neither `md`/`/MD` nor `mt`/`/MT`.
    pub fn from_cli_value(raw: &str) -> OlangResult<Self> {
        match raw {
            "md" | "/MD" => Ok(Self::DynamicMd),
            "mt" | "/MT" => Ok(Self::StaticMt),
            other => Err(OlangError::CliUsage {
                tool: "olang",
                message: format!("expected -mscrt=md or -mscrt=mt, got '{other}'"),
            }),
        }
    }
}

/// Host C compiler CLI flavor used to compile `.c` FFI stub units.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CCompilerFlavor {
    /// POSIX `cc` / `clang` / `gcc` driver accepting `-c -O3 -I<dir> -o <out.o>`.
    PosixCc,
    /// Microsoft Visual C++ `cl.exe` accepting `/nologo /c /TC /MD /O2 /Z7 /I<dir> /Fo<out.obj>`.
    MsvcCl,
    /// LLVM `clang-cl.exe` accepting MSVC `/Fo` flags plus `/clang:-flto=thin` for cross-FFI `ThinLTO`.
    ClangCl,
    /// LLVM `clang` cross-compiling to WASI (`--target=wasm32-wasip1 --sysroot=<wasi-sysroot>`).
    WasiClang,
    /// LLVM `clang` cross-compiling freestanding `<caml/*.h>` C stubs (`-ffreestanding`).
    FreestandingWasmClang,
}

impl CCompilerFlavor {
    /// Returns the canonical token for `self`.
    ///
    /// # Returns
    /// Static compiler flavor token.
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::PosixCc => "posix_cc",
            Self::MsvcCl => "msvc_cl",
            Self::ClangCl => "clang_cl",
            Self::WasiClang => "wasi_clang",
            Self::FreestandingWasmClang => "freestanding_wasm_clang",
        }
    }

    /// Parses a canonical token into a [`CCompilerFlavor`].
    ///
    /// # Arguments
    /// * `raw` - Compiler flavor token to decode.
    ///
    /// # Returns
    /// `Some(flavor)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "posix_cc" => Some(Self::PosixCc),
            "msvc_cl" => Some(Self::MsvcCl),
            "clang_cl" => Some(Self::ClangCl),
            "wasi_clang" => Some(Self::WasiClang),
            "freestanding_wasm_clang" => Some(Self::FreestandingWasmClang),
            _ => None,
        }
    }
}

/// Static library archiver CLI flavor used to package precompiled `Stdlib` object archives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StaticArchiverFlavor {
    /// POSIX `ar` accepting `rcs <libfoo.a> <objs...>`.
    PosixAr,
    /// LLVM `llvm-ar` indexing WebAssembly `.o` and LLVM `ThinLTO` bitcode archives.
    LlvmAr,
    /// LLVM `llvm-lib.exe` accepting `/NOLOGO /OUT:<foo.lib> <objs...>` and indexing LLVM `ThinLTO` bitcode.
    LlvmLib,
    /// Microsoft Visual C++ `lib.exe` accepting `/NOLOGO /OUT:<foo.lib> <objs...>` for native COFF objects.
    MsvcLibExe,
}

impl StaticArchiverFlavor {
    /// Returns the canonical token for `self`.
    ///
    /// # Returns
    /// Static archiver flavor token.
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::PosixAr => "posix_ar",
            Self::LlvmAr => "llvm_ar",
            Self::LlvmLib => "llvm_lib",
            Self::MsvcLibExe => "msvc_lib_exe",
        }
    }

    /// Parses a canonical token into a [`StaticArchiverFlavor`].
    ///
    /// # Arguments
    /// * `raw` - Archiver flavor token to decode.
    ///
    /// # Returns
    /// `Some(flavor)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "posix_ar" => Some(Self::PosixAr),
            "llvm_ar" => Some(Self::LlvmAr),
            "llvm_lib" => Some(Self::LlvmLib),
            "msvc_lib_exe" => Some(Self::MsvcLibExe),
            _ => None,
        }
    }
}

/// Executable or WebAssembly module linker flavor selected by `olang-driver`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NativeLinkerFlavor {
    /// Direct Apple `ld` invocation on Darwin Mach-O targets.
    MachODirectLd,
    /// POSIX `cc` / `clang` compiler-driver link invocation on ELF targets.
    PosixCcDriver,
    /// Direct LLVM `lld-link.exe` COFF/PE invocation supporting `ThinLTO`, `/OPT:REF`, `/OPT:ICF`, and `/DEBUG:GHASH`.
    LldLinkCoff,
    /// Direct Microsoft `link.exe` COFF/PE fallback invocation for non-LTO native COFF objects.
    MsvcLinkExe,
    /// Direct LLVM `wasm-ld` WebAssembly linker (`--lto-O3`, `--gc-sections`, `--stack-first`).
    WasmLd,
    /// LLVM/Rust `wasm-component-ld` WASI Preview 2 (`wasm32-wasip2`) Component Model linker.
    WasmComponentLd,
}

impl NativeLinkerFlavor {
    /// Returns the canonical token for `self`.
    ///
    /// # Returns
    /// Static linker flavor token.
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::MachODirectLd => "macho_direct_ld",
            Self::PosixCcDriver => "posix_cc_driver",
            Self::LldLinkCoff => "lld_link_coff",
            Self::MsvcLinkExe => "msvc_link_exe",
            Self::WasmLd => "wasm_ld",
            Self::WasmComponentLd => "wasm_component_ld",
        }
    }

    /// Parses a canonical token into a [`NativeLinkerFlavor`].
    ///
    /// # Arguments
    /// * `raw` - Linker flavor token to decode.
    ///
    /// # Returns
    /// `Some(flavor)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "macho_direct_ld" => Some(Self::MachODirectLd),
            "posix_cc_driver" => Some(Self::PosixCcDriver),
            "lld_link_coff" => Some(Self::LldLinkCoff),
            "msvc_link_exe" => Some(Self::MsvcLinkExe),
            "wasm_ld" => Some(Self::WasmLd),
            "wasm_component_ld" => Some(Self::WasmComponentLd),
            _ => None,
        }
    }
}

/// Target CPU microarchitecture and SIMD/atomic instruction-set tuning policy for LLVM 23 `TargetMachine`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TargetCpuPolicy {
    /// Portable baseline architecture (`x86-64` SSE2 / generic `aarch64` / modern Wasm 3.0 baseline).
    #[default]
    GenericBaseline,
    /// `x86-64-v3` microarchitecture unlocking 256-bit `AVX2`, hardware `FMA3`, `BMI1`/`BMI2`, `LZCNT`, and `POPCNT`.
    X86_64V3Avx2Fma,
    /// Modern ARM64 baseline unlocking `NEON`, ARMv8.1 `LSE` single-instruction atomics, `RCPC`, and `DotProd`.
    Arm64NeonLse,
    /// WebAssembly `SIMD128` + `Tail-Call` + `Bulk-Memory` + `Native-EH` standard baseline.
    WasmSimd128TailCall,
    /// WebAssembly `Relaxed-SIMD` profile unlocking single-instruction `f64x2.relaxed_madd` FMA vectorization.
    WasmRelaxedSimd,
    /// Detect and target the running host CPU and feature flags (`LLVMGetHostCPUName` / `LLVMGetHostCPUFeatures`).
    HostNative,
    /// Explicit validated LLVM `-mcpu=<name>` target CPU identifier.
    ExplicitCpu(NonEmptyText),
}

impl TargetCpuPolicy {
    /// Returns a deterministic slug suitable for keying `Stdlib` object/bitcode cache directories.
    ///
    /// # Returns
    /// Cache-directory token identifying this CPU policy.
    #[must_use]
    pub fn cache_key_token(&self) -> &str {
        match self {
            Self::GenericBaseline => "generic",
            Self::X86_64V3Avx2Fma => "x86-64-v3",
            Self::Arm64NeonLse => "arm64-neon-lse",
            Self::WasmSimd128TailCall => "wasm-simd128-tailcall",
            Self::WasmRelaxedSimd => "wasm-relaxed-simd",
            Self::HostNative => "host-native",
            Self::ExplicitCpu(cpu) => cpu.as_str(),
        }
    }
}

/// Profile-Guided Optimization (`-fprofile-generate` / `-fprofile-use`) pipeline configuration.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PgoMode {
    /// Standard compilation without PGO instrumentation or profile consumption.
    #[default]
    Disabled,
    /// Emit LLVM IR PGO counter instrumentation (`-fprofile-generate` or `-fprofile-generate=<dir>`).
    InstrumentGenerate(Option<PathBuf>),
    /// Consume a merged `.profdata` profile (`-fprofile-use=<path>`) for branch weights and hot inlining.
    ProfileUse(PathBuf),
}

/// Platform artifact file-extension and library-naming convention derived from [`ObjectContainerFormat`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArtifactNamingConvention {
    /// POSIX Mach-O / ELF naming (`.o`, `.s`, `lib<name>.a`, `libolang_rt.a`, `a.out`).
    Posix,
    /// Windows MSVC PE/COFF naming (`.obj`, `.asm`, `<name>.lib`, `olang_rt.lib`, `a.exe`, `.pdb`).
    WindowsMsvc,
    /// WebAssembly naming (`.o`, `.s`, `lib<name>.a`, `libolang_rt.a`, `a.wasm`).
    Wasm,
}

impl ArtifactNamingConvention {
    /// Selects the canonical artifact naming convention for `fmt`.
    ///
    /// # Arguments
    /// * `fmt` - Target [`ObjectContainerFormat`].
    ///
    /// # Returns
    /// Matching [`ArtifactNamingConvention`] (`Wasm`, `WindowsMsvc`, or `Posix`).
    #[must_use]
    pub const fn for_object_format(fmt: ObjectContainerFormat) -> Self {
        match fmt {
            ObjectContainerFormat::MachO | ObjectContainerFormat::Elf => Self::Posix,
            ObjectContainerFormat::CoffPe => Self::WindowsMsvc,
            ObjectContainerFormat::Wasm => Self::Wasm,
        }
    }

    /// Returns the relocatable object file extension without a leading dot (`"o"` or `"obj"`).
    ///
    /// # Returns
    /// Object extension slice.
    #[must_use]
    pub const fn object_extension(self) -> &'static str {
        match self {
            Self::Posix | Self::Wasm => "o",
            Self::WindowsMsvc => "obj",
        }
    }

    /// Returns the textual assembly file extension without a leading dot (`"s"` or `"asm"`).
    ///
    /// # Returns
    /// Assembly extension slice.
    #[must_use]
    pub const fn assembly_extension(self) -> &'static str {
        match self {
            Self::Posix | Self::Wasm => "s",
            Self::WindowsMsvc => "asm",
        }
    }

    /// Returns the static library filename prefix (`"lib"` on POSIX/Wasm, `""` on Windows MSVC).
    ///
    /// # Returns
    /// Static library prefix slice.
    #[must_use]
    pub const fn static_lib_prefix(self) -> &'static str {
        match self {
            Self::Posix | Self::Wasm => "lib",
            Self::WindowsMsvc => "",
        }
    }

    /// Returns the static library extension without a leading dot (`"a"` or `"lib"`).
    ///
    /// # Returns
    /// Static library extension slice.
    #[must_use]
    pub const fn static_lib_extension(self) -> &'static str {
        match self {
            Self::Posix | Self::Wasm => "a",
            Self::WindowsMsvc => "lib",
        }
    }

    /// Returns the executable file extension without a leading dot (`""` on POSIX, `"exe"` on MSVC, `"wasm"` on Wasm).
    ///
    /// # Returns
    /// Executable extension slice.
    #[must_use]
    pub const fn executable_extension(self) -> &'static str {
        match self {
            Self::Posix => "",
            Self::WindowsMsvc => "exe",
            Self::Wasm => "wasm",
        }
    }

    /// Returns the default output executable filename when `-o` is omitted (`"a.out"`, `"a.exe"`, or `"a.wasm"`).
    ///
    /// # Returns
    /// Default output executable filename.
    #[must_use]
    pub const fn default_executable_name(self) -> &'static str {
        match self {
            Self::Posix => "a.out",
            Self::WindowsMsvc => "a.exe",
            Self::Wasm => "a.wasm",
        }
    }

    /// Returns the canonical `olang-rt` static runtime archive filename (`"libolang_rt.a"` or `"olang_rt.lib"`).
    ///
    /// # Returns
    /// Runtime static archive filename.
    #[must_use]
    pub const fn runtime_static_lib_filename(self) -> &'static str {
        match self {
            Self::Posix | Self::Wasm => "libolang_rt.a",
            Self::WindowsMsvc => "olang_rt.lib",
        }
    }

    /// Formats a static archive filename for `stem` (`"lib<stem>.a"` on POSIX/Wasm, `"<stem>.lib"` on Windows MSVC).
    ///
    /// # Arguments
    /// * `stem` - Base library stem without `lib` prefix or extension.
    ///
    /// # Returns
    /// Formatted static archive filename.
    #[must_use]
    pub fn format_static_lib_filename(self, stem: &str) -> String {
        format!(
            "{}{stem}.{}",
            self.static_lib_prefix(),
            self.static_lib_extension()
        )
    }

    /// Returns the canonical token for `self`.
    ///
    /// # Returns
    /// Static naming-convention token.
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::Posix => "posix",
            Self::WindowsMsvc => "windows_msvc",
            Self::Wasm => "wasm",
        }
    }

    /// Parses a canonical token into an [`ArtifactNamingConvention`].
    ///
    /// # Arguments
    /// * `raw` - Naming-convention token to decode.
    ///
    /// # Returns
    /// `Some(conv)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "posix" => Some(Self::Posix),
            "windows_msvc" => Some(Self::WindowsMsvc),
            "wasm" => Some(Self::Wasm),
            _ => None,
        }
    }
}

/// Separate-compilation artifact extension policy selecting standard OCaml extensions vs explicit `olang` extensions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ArtifactExtensionPolicy {
    /// Emit and prioritize standard OCaml extensions (`.cmi`, `.cmx`, `.cmxa`, `.cmxs`, `.cmt`, `.cmti`, `.cmo`, `.cma`).
    ///
    /// Required for drop-in `dune`, `opam`, `ocamlfind`, and `ocamlmklib` compatibility.
    #[default]
    StandardOcamlExtensions,
    /// Emit and prioritize explicit `olang`-prefixed extensions (`.ocmi`, `.ocmx`, `.ocmxa`, `.ocmt`, `.ocmo`).
    ExplicitOlangExtensions,
}

impl ArtifactExtensionPolicy {
    /// Returns the primary compiled module interface extension without leading dot (`"cmi"` or `"ocmi"`).
    ///
    /// # Returns
    /// Interface extension slice.
    #[must_use]
    pub const fn cmi_extension(self) -> &'static str {
        match self {
            Self::StandardOcamlExtensions => "cmi",
            Self::ExplicitOlangExtensions => "ocmi",
        }
    }

    /// Returns the primary cross-module native summary extension without leading dot (`"cmx"` or `"ocmx"`).
    ///
    /// # Returns
    /// Native unit summary extension slice.
    #[must_use]
    pub const fn cmx_extension(self) -> &'static str {
        match self {
            Self::StandardOcamlExtensions => "cmx",
            Self::ExplicitOlangExtensions => "ocmx",
        }
    }

    /// Returns the primary native library archive descriptor extension without leading dot (`"cmxa"` or `"ocmxa"`).
    ///
    /// # Returns
    /// Native archive manifest extension slice.
    #[must_use]
    pub const fn cmxa_extension(self) -> &'static str {
        match self {
            Self::StandardOcamlExtensions => "cmxa",
            Self::ExplicitOlangExtensions => "ocmxa",
        }
    }

    /// Returns the native shared plugin extension without leading dot (`"cmxs"`).
    ///
    /// # Returns
    /// Shared plugin extension slice (`"cmxs"`).
    #[must_use]
    pub const fn cmxs_extension(self) -> &'static str {
        match self {
            Self::StandardOcamlExtensions | Self::ExplicitOlangExtensions => "cmxs",
        }
    }

    /// Returns the binary typed-tree implementation artifact extension without leading dot (`"cmt"` or `"ocmt"`).
    ///
    /// # Returns
    /// Typed implementation artifact extension slice.
    #[must_use]
    pub const fn cmt_extension(self) -> &'static str {
        match self {
            Self::StandardOcamlExtensions => "cmt",
            Self::ExplicitOlangExtensions => "ocmt",
        }
    }

    /// Returns the binary typed-tree interface artifact extension without leading dot (`"cmti"` or `"ocmti"`).
    ///
    /// # Returns
    /// Typed interface artifact extension slice.
    #[must_use]
    pub const fn cmti_extension(self) -> &'static str {
        match self {
            Self::StandardOcamlExtensions => "cmti",
            Self::ExplicitOlangExtensions => "ocmti",
        }
    }

    /// Returns the bytecode object extension without leading dot (`"cmo"` or `"ocmo"`).
    ///
    /// # Returns
    /// Bytecode unit extension slice.
    #[must_use]
    pub const fn cmo_extension(self) -> &'static str {
        match self {
            Self::StandardOcamlExtensions => "cmo",
            Self::ExplicitOlangExtensions => "ocmo",
        }
    }

    /// Returns the bytecode library archive extension without leading dot (`"cma"` or `"ocma"`).
    ///
    /// # Returns
    /// Bytecode archive extension slice.
    #[must_use]
    pub const fn cma_extension(self) -> &'static str {
        match self {
            Self::StandardOcamlExtensions => "cma",
            Self::ExplicitOlangExtensions => "ocma",
        }
    }

    /// Returns the ordered pair of interface extensions probed when resolving `-I` / `-H` imports.
    ///
    /// # Returns
    /// Two-element array of candidate extensions (`["cmi", "ocmi"]` or `["ocmi", "cmi"]`).
    #[must_use]
    pub const fn cmi_lookup_order(self) -> [&'static str; 2] {
        match self {
            Self::StandardOcamlExtensions => ["cmi", "ocmi"],
            Self::ExplicitOlangExtensions => ["ocmi", "cmi"],
        }
    }

    /// Returns the ordered pair of native cross-module summary extensions probed during optimization/linking.
    ///
    /// # Returns
    /// Two-element array of candidate extensions (`["cmx", "ocmx"]` or `["ocmx", "cmx"]`).
    #[must_use]
    pub const fn cmx_lookup_order(self) -> [&'static str; 2] {
        match self {
            Self::StandardOcamlExtensions => ["cmx", "ocmx"],
            Self::ExplicitOlangExtensions => ["ocmx", "cmx"],
        }
    }
}

/// Validated hierarchical module prefix supplied to `-for-pack <Prefix>` (e.g. `"Mylib"` or `"Outer.Inner"`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PackModulePrefix {
    /// Original `.`-separated capitalized module hierarchy (`"Outer.Inner"`).
    dotted: String,
    /// Double-underscore-mangled native symbol prefix (`"Outer__Inner"`).
    mangled: String,
}

impl PackModulePrefix {
    /// Validates a `.`-separated capitalized OCaml module prefix for `-for-pack`.
    ///
    /// # Arguments
    /// * `raw` - Candidate module pack prefix (e.g. `"Pack"` or `"Top.Sub"`).
    ///
    /// # Returns
    /// Validated [`PackModulePrefix`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` is empty or any `.`-segment is not a valid [`UpperIdent`].
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let s = raw.into();
        let mut mangled = String::new();
        for (idx, seg) in s.split('.').enumerate() {
            if UpperIdent::new(seg).is_err() {
                return Err(OlangError::InvalidDomainValue {
                    type_name: "PackModulePrefix",
                    rejected_value: s,
                    constraint: "pack prefix must consist of '.'-separated capitalized OCaml module names",
                });
            }
            if idx > 0 {
                mangled.push_str("__");
            }
            mangled.push_str(seg);
        }
        Ok(Self { dotted: s, mangled })
    }

    /// Borrows the `.`-separated module path prefix (e.g. `"Outer.Inner"`).
    ///
    /// # Returns
    /// Dotted prefix `&str`.
    #[must_use]
    pub fn as_dotted_str(&self) -> &str {
        &self.dotted
    }

    /// Borrows the `__`-joined symbol mangling prefix (e.g. `"Outer__Inner"`).
    ///
    /// # Returns
    /// Mangled symbol prefix `&str`.
    #[must_use]
    pub fn as_mangled_prefix(&self) -> &str {
        &self.mangled
    }

    /// Formats the packed compilation-unit symbol prefix for a child module `unit` (`"<Prefix>__<Unit>"`).
    ///
    /// # Arguments
    /// * `unit` - Capitalized child compilation unit name.
    ///
    /// # Returns
    /// Mangled packed unit identifier (e.g. `"Outer__Inner__Helper"`).
    #[must_use]
    pub fn qualify_unit(&self, unit: &UpperIdent) -> String {
        format!("{}__{}", self.mangled, unit.as_str())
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
