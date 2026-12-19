// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Hexagonal [`LlvmTargetPort`] trait, codegen domain configuration types, and [`MockLlvmTarget`].
//!
//! Defines strongly typed code-generation requests ([`CodegenRequest`]), output artifacts
//! ([`CodegenArtifactKind`], [`CodegenOutput`]), DWARF debug modes ([`DebugInfoMode`]), and
//! frame-pointer preservation policies ([`FramePointerMode`]), alongside a deterministic
//! fault-injecting [`MockLlvmTarget`] test double.

use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use olang_error::{OlangError, OlangResult};
use olang_mlir::VerifiedMlirText;
pub use olang_types::compiler::{
    GcRootLoweringMode, ObjectContainerFormat, PgoMode, PointerBitWidth, TargetArchFamily,
    TargetCpuPolicy, WasmExecModel, WasmFeatureFlag, WasmFeatureSet,
};
use olang_types::{
    compiler::{OptimizationLevel, TargetTriple},
    paths::NonEmptyText,
    span::LineNumber,
};

#[cfg(not(target_arch = "wasm32"))]
use crate::llvm_backend::OwnedLlvmModule;

/// Output artifact representation requested from the LLVM 23 target backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CodegenArtifactKind {
    /// Textual LLVM 23 intermediate representation (`.ll`).
    LlvmIrText,
    /// Native target assembly text (`.s`).
    TargetAssembly,
    /// Relocatable native object code (`.o` Mach-O, ELF, or COFF).
    NativeObject,
}

impl CodegenArtifactKind {
    /// Returns the canonical POSIX file extension (without leading dot) for this artifact kind.
    ///
    /// # Returns
    /// `"ll"`, `"s"`, or `"o"`.
    #[must_use]
    pub const fn file_extension(self) -> &'static str {
        self.file_extension_for_format(ObjectContainerFormat::Elf)
    }

    /// Returns the container-specific file extension (`"obj"`/`"asm"` on `CoffPe`, `"o"`/`"s"` elsewhere).
    ///
    /// # Arguments
    /// * `fmt` - Target [`ObjectContainerFormat`].
    ///
    /// # Returns
    /// Canonical file extension without leading dot.
    #[must_use]
    pub const fn file_extension_for_format(self, fmt: ObjectContainerFormat) -> &'static str {
        match (self, fmt) {
            (Self::LlvmIrText, _) => "ll",
            (Self::TargetAssembly, ObjectContainerFormat::CoffPe) => "asm",
            (
                Self::TargetAssembly,
                ObjectContainerFormat::MachO
                | ObjectContainerFormat::Elf
                | ObjectContainerFormat::Wasm,
            ) => "s",
            (Self::NativeObject, ObjectContainerFormat::CoffPe) => "obj",
            (
                Self::NativeObject,
                ObjectContainerFormat::MachO
                | ObjectContainerFormat::Elf
                | ObjectContainerFormat::Wasm,
            ) => "o",
        }
    }
}

/// Debug metadata emission policy for LLVM 23 IR and native object code.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DebugInfoMode {
    /// Omit debug metadata (default).
    #[default]
    Disabled,
    /// Attach DWARF v4 OCaml compile-unit, subprogram, and instruction line tables (`-gdwarf-4`, or `-g` on ELF/Mach-O).
    DwarfLineTables,
    /// Attach Microsoft `CodeView` `.debug$S`/`.debug$T` and `.debug$H` GHASH metadata (`-gcodeview`, or `-g` on MSVC COFF).
    CodeViewPdb,
}

impl DebugInfoMode {
    /// Selects the target-native [`DebugInfoMode`] for the `-g` flag on `triple`.
    ///
    /// # Arguments
    /// * `triple` - Validated [`TargetTriple`].
    ///
    /// # Returns
    /// [`Self::CodeViewPdb`] on [`ObjectContainerFormat::CoffPe`], or [`Self::DwarfLineTables`] on Mach-O/ELF/`WebAssembly`.
    #[must_use]
    pub fn default_for_g_flag(triple: &TargetTriple) -> Self {
        match triple.object_format() {
            ObjectContainerFormat::CoffPe => Self::CodeViewPdb,
            ObjectContainerFormat::MachO
            | ObjectContainerFormat::Elf
            | ObjectContainerFormat::Wasm => Self::DwarfLineTables,
        }
    }
}

/// Link-time optimization mode governing LLVM pass pipelines and bitcode vs native object emission.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LtoMode {
    /// Standard per-unit native machine object emission (`.o` / `.obj`).
    #[default]
    Disabled,
    /// Emit summary-indexed LLVM `ThinLTO` bitcode objects (`-flto=thin`).
    ThinLto,
    /// Emit monolithic LLVM `FullLTO` bitcode objects (`-flto` / `-flto=full`).
    FullLto,
}

/// Dialect purity guarantee for an in-memory `MlirModule` supplied to [`LlvmTargetPort::compile_in_memory_mlir_module`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MlirDialectPurity {
    /// Module already contains exclusively `llvm`-dialect operations and translates directly without passes.
    #[default]
    PureLlvmDialect,
    /// Module contains `func`, `cf`, or `arith` operations requiring in-place LLVM dialect conversion passes.
    RequiresStandardConversion,
}

/// Binary container and entrypoint ABI format synthesized for `olang_startup.o`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StartupBinaryFormat {
    /// 64-bit Apple Mach-O startup object (`_LLVM_StackMaps` + C `@main`).
    MachO64,
    /// 64-bit System V ELF startup object (`.llvm_stackmaps` sentinel + C `@main`).
    Elf64,
    /// 64-bit Windows PE/COFF startup object (`uwtable(sync)` + C `@main`, zero `StackMap` globals).
    CoffPe64,
    /// 32-bit or 64-bit `WebAssembly` startup object (`@_start` command or `@_initialize` reactor).
    Wasm {
        /// `WebAssembly` execution model (`Command` vs `Reactor`).
        exec_model: WasmExecModel,
        /// Target linear-memory pointer bit width (`Bits32` or `Bits64`).
        pointer_width: PointerBitWidth,
    },
}

impl StartupBinaryFormat {
    /// Resolves the [`StartupBinaryFormat`] for `triple` and optional explicit `wasm_exec_model`.
    ///
    /// # Arguments
    /// * `triple` - Validated target [`TargetTriple`].
    /// * `wasm_exec_model` - Optional [`WasmExecModel`] override (`None` selects `default_for_abi`).
    ///
    /// # Returns
    /// Target-matched [`StartupBinaryFormat`].
    #[must_use]
    pub fn for_target(triple: &TargetTriple, wasm_exec_model: Option<WasmExecModel>) -> Self {
        match triple.object_format() {
            ObjectContainerFormat::MachO => Self::MachO64,
            ObjectContainerFormat::Elf => Self::Elf64,
            ObjectContainerFormat::CoffPe => Self::CoffPe64,
            ObjectContainerFormat::Wasm => Self::Wasm {
                exec_model: wasm_exec_model
                    .unwrap_or_else(|| WasmExecModel::default_for_abi(triple.abi_env())),
                pointer_width: triple.arch_family().pointer_bit_width(),
            },
        }
    }
}

/// C runtime `_start` synthesis policy for [`WasmExecModel::Command`] startup objects.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WasmStartupCrtMode {
    /// Emit both exported `@_start()` and `@main(argc, argv)` for zero-`wasi-sdk` WASI linking.
    #[default]
    StandaloneWasiStart,
    /// Emit only `@main(argc, argv)` so `wasi-sdk` `crt1-command.o` supplies `_start`.
    ExternalCrtMain,
}

/// Child-fiber dispatch policy for `WebAssembly` startup objects (`@__olang_wasm_drive_child_fiber`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WasmStartupEffectsMode {
    /// Emit a no-op `@__olang_wasm_drive_child_fiber` so `wasm-ld --gc-sections` strips the fiber engine.
    #[default]
    ElidedNoop,
    /// Emit a direct call to `@olang_rt_wasm_drive_child_fiber` for `Binaryen` `--asyncify` effect stacks.
    DirectFiberDriver,
}

/// Optional heavy `olang-rt` runtime subsystems registered on demand by `@olang_program_entry`
/// so unreferenced subsystems dead-strip cleanly under `-Wl,-dead_strip` / `-Wl,--gc-sections`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RtOptionalSubsystem {
    /// POSIX / Win32 `Unix` system-call primitives (`caml_unix_*`).
    Unix,
    /// Native `Dynlink` dynamic plugin loader (`caml_dynlink_*`).
    Dynlink,
    /// Recursive module (`CamlinternalMod`) and object (`CamlinternalOO`) runtime helpers.
    ModOo,
    /// Multi-dimensional `Bigarray` C/Fortran typed buffers (`caml_ba_*`).
    Bigarray,
    /// Polymorphic `Marshal` binary value serializer and deserializer (`caml_output_value*`, `caml_input_value*`).
    Marshal,
    /// `Runtime_events` ring-buffer tracing subsystem (`caml_runtime_events_*`, `caml_eventlog_*`).
    RuntimeEvents,
}

impl RtOptionalSubsystem {
    /// All optional runtime subsystems in canonical registration order.
    pub const ALL: [Self; 6] = [
        Self::Unix,
        Self::Dynlink,
        Self::ModOo,
        Self::Bigarray,
        Self::Marshal,
        Self::RuntimeEvents,
    ];

    /// Returns the `extern "C"` `olang-rt` registration symbol name (`"olang_rt_enable_*_subsys"`).
    ///
    /// # Returns
    /// Static symbol name string.
    #[must_use]
    pub const fn enable_symbol_name(self) -> &'static str {
        match self {
            Self::Unix => "olang_rt_enable_unix_subsys",
            Self::Dynlink => "olang_rt_enable_dynlink_subsys",
            Self::ModOo => "olang_rt_enable_mod_oo_subsys",
            Self::Bigarray => "olang_rt_enable_bigarray_subsys",
            Self::Marshal => "olang_rt_enable_marshal_subsys",
            Self::RuntimeEvents => "olang_rt_enable_runtime_events_subsys",
        }
    }

    /// Returns the NUL-terminated `extern "C"` registration symbol `&'static CStr` for LLVM C-API calls.
    ///
    /// # Returns
    /// Static NUL-terminated [`std::ffi::CStr`].
    #[must_use]
    pub const fn enable_symbol_cstr(self) -> &'static std::ffi::CStr {
        match self {
            Self::Unix => c"olang_rt_enable_unix_subsys",
            Self::Dynlink => c"olang_rt_enable_dynlink_subsys",
            Self::ModOo => c"olang_rt_enable_mod_oo_subsys",
            Self::Bigarray => c"olang_rt_enable_bigarray_subsys",
            Self::Marshal => c"olang_rt_enable_marshal_subsys",
            Self::RuntimeEvents => c"olang_rt_enable_runtime_events_subsys",
        }
    }
}

/// Runtime driver entrypoint selected for `@main` in `olang_startup.o`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StartupRuntimeMode {
    /// Full `@olang_rt_run_main` driver supporting GC, fibers, exceptions, channels, and `Stdlib.at_exit`.
    #[default]
    FullRuntime,
    /// Zero-`std` `@olang_rt_run_leaf_main` bootstrap when all linked units are proven runtime-free.
    LeafBootstrap,
}

/// Specification for `< 1 ms` direct LLVM C-API synthesis of the executable startup object.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StartupEntrySpec {
    /// Validated LLVM target triple for the startup object.
    pub target_triple: TargetTriple,
    /// Link-time optimization mode (`Disabled` native `.o` or `ThinLto` bitcode `.o`).
    pub lto_mode: LtoMode,
    /// Optional linker `StackMap` section symbol (`Some("__LLVM_StackMaps")`, `Some("__llvm_stackmaps")`, or `None`).
    pub stackmap_symbol: Option<String>,
    /// Ordered per-unit initialization symbol names (`@<Unit>__init`) invoked by `@olang_program_entry`.
    pub unit_init_symbols: Vec<String>,
    /// Optional `WebAssembly` execution model override (`None` uses [`WasmExecModel::default_for_abi`]).
    pub wasm_exec_model: Option<WasmExecModel>,
    /// `WebAssembly` command `_start` synthesis policy (`StandaloneWasiStart` vs `ExternalCrtMain`).
    pub wasm_crt_mode: WasmStartupCrtMode,
    /// `WebAssembly` child-fiber bridge policy (`ElidedNoop` vs `DirectFiberDriver`).
    pub wasm_effects_mode: WasmStartupEffectsMode,
    /// Optional heavy runtime subsystems explicitly linked into `@olang_program_entry`.
    pub enabled_subsystems: Vec<RtOptionalSubsystem>,
    /// Selected `@olang_rt_run_main` vs `@olang_rt_run_leaf_main` startup driver mode.
    pub runtime_mode: StartupRuntimeMode,
}

impl StartupEntrySpec {
    /// Constructs a [`StartupEntrySpec`] for direct LLVM C-API startup object synthesis.
    ///
    /// # Arguments
    /// * `target_triple` - Validated target triple (`aarch64-apple-darwin`, `wasm32-wasip1`, etc.).
    /// * `lto_mode` - Link-time optimization mode (`Disabled`, `ThinLto`, or `FullLto`).
    /// * `stackmap_symbol` - Optional `StackMap` v3 start symbol name (`Some("__LLVM_StackMaps")`, `Some("__llvm_stackmaps")`, or `None`).
    /// * `unit_init_symbols` - Ordered `@<Unit>__init` function names.
    ///
    /// # Returns
    /// Populated [`StartupEntrySpec`].
    #[must_use]
    pub const fn new(
        target_triple: TargetTriple,
        lto_mode: LtoMode,
        stackmap_symbol: Option<String>,
        unit_init_symbols: Vec<String>,
    ) -> Self {
        Self {
            target_triple,
            lto_mode,
            stackmap_symbol,
            unit_init_symbols,
            wasm_exec_model: None,
            wasm_crt_mode: WasmStartupCrtMode::StandaloneWasiStart,
            wasm_effects_mode: WasmStartupEffectsMode::ElidedNoop,
            enabled_subsystems: Vec::new(),
            runtime_mode: StartupRuntimeMode::FullRuntime,
        }
    }

    /// Overrides the [`WasmExecModel`] (`Command` vs `Reactor`) on this startup specification.
    ///
    /// # Arguments
    /// * `exec_model` - Explicit [`WasmExecModel`] to synthesize when targeting `WebAssembly`.
    ///
    /// # Returns
    /// Updated [`StartupEntrySpec`].
    #[must_use]
    pub const fn with_wasm_exec_model(mut self, exec_model: WasmExecModel) -> Self {
        self.wasm_exec_model = Some(exec_model);
        self
    }

    /// Overrides the [`WasmStartupCrtMode`] (`StandaloneWasiStart` vs `ExternalCrtMain`).
    ///
    /// # Arguments
    /// * `crt_mode` - Desired [`WasmStartupCrtMode`].
    ///
    /// # Returns
    /// Updated [`StartupEntrySpec`].
    #[must_use]
    pub const fn with_wasm_crt_mode(mut self, crt_mode: WasmStartupCrtMode) -> Self {
        self.wasm_crt_mode = crt_mode;
        self
    }

    /// Overrides the [`WasmStartupEffectsMode`] (`ElidedNoop` vs `DirectFiberDriver`).
    ///
    /// # Arguments
    /// * `effects_mode` - Desired [`WasmStartupEffectsMode`].
    ///
    /// # Returns
    /// Updated [`StartupEntrySpec`].
    #[must_use]
    pub const fn with_wasm_effects_mode(mut self, effects_mode: WasmStartupEffectsMode) -> Self {
        self.wasm_effects_mode = effects_mode;
        self
    }

    /// Attaches the ordered set of optional [`RtOptionalSubsystem`] hooks registered at program startup.
    ///
    /// # Arguments
    /// * `subsystems` - Required [`RtOptionalSubsystem`] list.
    ///
    /// # Returns
    /// Updated [`StartupEntrySpec`].
    #[must_use]
    pub fn with_enabled_subsystems(mut self, subsystems: Vec<RtOptionalSubsystem>) -> Self {
        self.enabled_subsystems = subsystems;
        self
    }

    /// Selects [`StartupRuntimeMode::LeafBootstrap`] or [`StartupRuntimeMode::FullRuntime`] on `@main`.
    ///
    /// # Arguments
    /// * `runtime_mode` - Desired [`StartupRuntimeMode`].
    ///
    /// # Returns
    /// Updated [`StartupEntrySpec`].
    #[must_use]
    pub const fn with_runtime_mode(mut self, runtime_mode: StartupRuntimeMode) -> Self {
        self.runtime_mode = runtime_mode;
        self
    }

    /// Resolves the [`StartupBinaryFormat`] selected by `self.target_triple` and `self.wasm_exec_model`.
    ///
    /// # Returns
    /// Resolved [`StartupBinaryFormat`].
    #[must_use]
    pub fn binary_format(&self) -> StartupBinaryFormat {
        StartupBinaryFormat::for_target(&self.target_triple, self.wasm_exec_model)
    }
}

/// Native frame-pointer preservation policy matching OCaml 5.5.2 and statistical profiler requirements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FramePointerMode {
    /// Omit frame pointers where permitted by target ABI (`"frame-pointer"="none"`, default at `-O2`/`-O3` without `-g`).
    None,
    /// Preserve frame pointers (`x29` on `aarch64`, `%rbp` on `x86_64`) across all leaf and non-leaf frames.
    #[default]
    AllFrames,
    /// Preserve frame pointers on non-leaf functions while permitting omission in leaf functions.
    OmitIfLeaf,
}

impl FramePointerMode {
    /// Selects the baseline target [`FramePointerMode`] for `triple` at unoptimized or `-g` builds.
    ///
    /// Returns [`Self::None`] on `WebAssembly` (`wasm32`/`wasm64`) and `x86_64` COFF/PE (`Win64`
    /// unwinds via `.pdata`/`.xdata` and reserves `%rbp` for `ghccc`), [`Self::AllFrames`] on POSIX
    /// `x86_64` and `aarch64`/`arm64`, and [`Self::OmitIfLeaf`] on other target architectures.
    ///
    /// # Arguments
    /// * `triple` - Validated [`TargetTriple`] being targeted.
    ///
    /// # Returns
    /// Default [`FramePointerMode`] for `triple`.
    #[must_use]
    pub fn default_for_target(triple: &TargetTriple) -> Self {
        match (triple.arch_family(), triple.object_format()) {
            (TargetArchFamily::Wasm32 | TargetArchFamily::Wasm64, _)
            | (TargetArchFamily::X86_64, ObjectContainerFormat::CoffPe) => Self::None,
            (TargetArchFamily::Aarch64 | TargetArchFamily::X86_64, _) => Self::AllFrames,
            (TargetArchFamily::Riscv64 | TargetArchFamily::Other, _) => Self::OmitIfLeaf,
        }
    }

    /// Clamps `self` to [`Self::None`] on `WebAssembly` (`wasm32`/`wasm64`) and `x86_64` COFF/PE (`Win64`).
    ///
    /// # Arguments
    /// * `triple` - Validated [`TargetTriple`] being targeted.
    ///
    /// # Returns
    /// [`Self::None`] on `WebAssembly` and `Win64` COFF/PE, or `self` unchanged on all other targets.
    #[must_use]
    pub fn clamp_for_target(self, triple: &TargetTriple) -> Self {
        if matches!(
            (triple.arch_family(), triple.object_format()),
            (TargetArchFamily::Wasm32 | TargetArchFamily::Wasm64, _)
                | (TargetArchFamily::X86_64, ObjectContainerFormat::CoffPe)
        ) {
            Self::None
        } else {
            self
        }
    }

    /// Selects the default [`FramePointerMode`] given `(triple, opt_level, debug_info)`.
    ///
    /// Always clamps to [`Self::None`] on `Win64` COFF/PE; otherwise returns [`Self::AllFrames`]
    /// whenever `-g` ([`DebugInfoMode::DwarfLineTables`]) is enabled, [`Self::None`] at `-O2`/`-O3`
    /// without `-g` (matching `ocamlopt 5.5.2`'s `with_frame_pointers: false`), and
    /// `Self::default_for_target(triple)` at `-O0`/`-O1`.
    ///
    /// # Arguments
    /// * `triple` - Validated [`TargetTriple`] being targeted.
    /// * `opt_level` - Active [`OptimizationLevel`].
    /// * `debug_info` - Active [`DebugInfoMode`].
    ///
    /// # Returns
    /// Effective [`FramePointerMode`].
    #[must_use]
    pub fn select_for_build(
        triple: &TargetTriple,
        opt_level: OptimizationLevel,
        debug_info: DebugInfoMode,
    ) -> Self {
        let base = if debug_info == DebugInfoMode::DwarfLineTables {
            Self::AllFrames
        } else if matches!(opt_level, OptimizationLevel::O2 | OptimizationLevel::O3) {
            Self::None
        } else {
            Self::default_for_target(triple)
        };
        base.clamp_for_target(triple)
    }

    /// Returns the LLVM IR `"frame-pointer"` function attribute value string.
    ///
    /// # Returns
    /// `"none"` for [`Self::None`], `"all"` for [`Self::AllFrames`], or `"non-leaf"` for [`Self::OmitIfLeaf`].
    #[must_use]
    pub const fn llvm_attr_value(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::AllFrames => "all",
            Self::OmitIfLeaf => "non-leaf",
        }
    }
}

/// Maximum number of lowered function line maps retained in the global cross-stage source-line cache.
pub const MAX_REGISTERED_FUNCTION_LINE_MAPS: usize = 2048;

/// Per-instruction `.ml` source-line mapping strategy for a compiled function body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InstructionLineMapping {
    /// Exact 1-to-1 per-instruction 1-based line numbers (`None` or out-of-range falls back to `default_line`).
    Exact(Vec<Option<LineNumber>>),
    /// Ordered lowered `.ml` expression source lines mapped proportionally across expanded LLVM instructions.
    ProportionalSpans(Vec<LineNumber>),
}

/// Source-line attribution for a single compiled function (`!DISubprogram`) and its instructions (`!DILocation`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionLineMap {
    /// 1-based `.ml` source line where the function is defined.
    pub definition_line: LineNumber,
    /// Per-instruction source-line mapping strategy.
    pub instruction_lines: InstructionLineMapping,
}

impl FunctionLineMap {
    /// Constructs an exact per-instruction [`FunctionLineMap`].
    ///
    /// # Arguments
    /// * `definition_line` - 1-based function definition [`LineNumber`].
    /// * `lines` - Ordered optional 1-based [`LineNumber`] per instruction (`None` falls back to `default_line`).
    ///
    /// # Returns
    /// Configured [`FunctionLineMap`].
    #[must_use]
    pub const fn exact(definition_line: LineNumber, lines: Vec<Option<LineNumber>>) -> Self {
        Self {
            definition_line,
            instruction_lines: InstructionLineMapping::Exact(lines),
        }
    }

    /// Constructs a proportional `.ml` expression-span [`FunctionLineMap`].
    ///
    /// # Arguments
    /// * `definition_line` - 1-based function definition [`LineNumber`].
    /// * `spans` - Ordered 1-based `.ml` expression [`LineNumber`]s recorded during `hloml` lowering.
    ///
    /// # Returns
    /// Configured [`FunctionLineMap`].
    #[must_use]
    pub const fn proportional(definition_line: LineNumber, spans: Vec<LineNumber>) -> Self {
        Self {
            definition_line,
            instruction_lines: InstructionLineMapping::ProportionalSpans(spans),
        }
    }

    /// Resolves the 1-based [`LineNumber`] for 0-based instruction `inst_idx` out of `total_insts`.
    ///
    /// # Arguments
    /// * `inst_idx` - 0-based instruction index within the defined function.
    /// * `total_insts` - Total number of LLVM instructions (`>= 1`) in the defined function.
    /// * `fallback_line` - Unit `default_line` used when an exact slot has no explicit line.
    ///
    /// # Returns
    /// Resolved 1-based [`LineNumber`].
    #[must_use]
    pub fn resolve_instruction_line(
        &self,
        inst_idx: usize,
        total_insts: usize,
        fallback_line: LineNumber,
    ) -> LineNumber {
        match &self.instruction_lines {
            InstructionLineMapping::Exact(lines) => lines
                .get(inst_idx)
                .copied()
                .flatten()
                .unwrap_or(fallback_line),
            InstructionLineMapping::ProportionalSpans(spans) => {
                let denom = total_insts.max(1);
                let idx = inst_idx
                    .saturating_mul(spans.len())
                    .checked_div(denom)
                    .unwrap_or(0);
                spans.get(idx).copied().unwrap_or(self.definition_line)
            }
        }
    }
}

/// Bounded FIFO-evicting map storing lowered `.ml` function source-line mappings across pipeline stages.
#[derive(Default)]
struct LoweredLineRegistry {
    /// Insertion-ordered symbol queue bounding `entries` to [`MAX_REGISTERED_FUNCTION_LINE_MAPS`].
    order: VecDeque<String>,
    /// Active `sym_name -> FunctionLineMap` entries.
    entries: BTreeMap<String, FunctionLineMap>,
}

/// Returns the process-global thread-safe lowered-function source-line registry.
///
/// # Returns
/// Static [`Mutex`]-guarded [`LoweredLineRegistry`].
fn global_lowered_line_registry() -> &'static Mutex<LoweredLineRegistry> {
    /// Global [`OnceLock`] cell owning the [`LoweredLineRegistry`].
    static REGISTRY: OnceLock<Mutex<LoweredLineRegistry>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(LoweredLineRegistry::default()))
}

/// Registers `.ml` source-line attribution for a lowered function symbol (`@Unit__fn`).
///
/// # Arguments
/// * `sym_name` - Lifted or exported LLVM/MLIR function symbol name.
/// * `line_map` - Resolved `.ml` [`FunctionLineMap`] for `sym_name`.
pub fn register_lowered_function_lines(sym_name: impl Into<String>, line_map: FunctionLineMap) {
    insert_lowered_function_lines(sym_name.into(), line_map);
}

/// Inserts `line_map` under `key` in [`global_lowered_line_registry`] with bounded FIFO eviction.
///
/// # Arguments
/// * `key` - Owned LLVM/MLIR function symbol name.
/// * `line_map` - Resolved `.ml` [`FunctionLineMap`].
fn insert_lowered_function_lines(key: String, line_map: FunctionLineMap) {
    let mut guard = global_lowered_line_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !guard.entries.contains_key(&key) {
        if guard.entries.len() >= MAX_REGISTERED_FUNCTION_LINE_MAPS {
            let _ = guard
                .order
                .pop_front()
                .and_then(|oldest| guard.entries.remove(&oldest));
        }
        guard.order.push_back(key.clone());
    }
    let _ = guard.entries.insert(key, line_map);
}

/// Looks up previously registered `.ml` source-line attribution for `sym_name`.
///
/// # Arguments
/// * `sym_name` - LLVM/MLIR function symbol name.
///
/// # Returns
/// Cloned [`FunctionLineMap`] when `sym_name` was registered during `.ml` lowering.
#[must_use]
pub fn lookup_lowered_function_lines(sym_name: &str) -> Option<FunctionLineMap> {
    global_lowered_line_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .entries
        .get(sym_name)
        .cloned()
}

/// Checks whether LLVM 23's backend for `triple` implements `TargetOpcode::STATEPOINT` stackmap emission.
///
/// # Arguments
/// * `triple` - Validated target [`TargetTriple`].
///
/// # Returns
/// `true` on `x86_64`, `aarch64`, and `riscv64`, where LLVM 23 `AsmPrinter` lowers `@llvm.experimental.gc.statepoint`.
#[must_use]
pub fn target_supports_llvm_statepoints(triple: &TargetTriple) -> bool {
    matches!(
        triple.arch_family(),
        TargetArchFamily::X86_64 | TargetArchFamily::Aarch64 | TargetArchFamily::Riscv64
    )
}

/// Source compilation unit metadata attached to LLVM modules and DWARF `DIFile`/`DICompileUnit` nodes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceUnitMetadata {
    /// Logical compilation unit identifier (e.g. `"Counter"` or `"olang_program_entry"`).
    pub unit_name: NonEmptyText,
    /// Source file basename or relative filename (e.g. `"counter.ml"`).
    pub source_filename: NonEmptyText,
    /// Directory containing `source_filename` for DWARF `DIFile` resolution.
    pub source_directory: PathBuf,
    /// Base 1-based source line number attributed when a function or instruction has no explicit source line.
    pub default_line: LineNumber,
    /// Optional explicit per-function `.ml` source-line mappings keyed by LLVM function symbol name.
    pub function_lines: BTreeMap<String, FunctionLineMap>,
}

impl SourceUnitMetadata {
    /// Constructs [`SourceUnitMetadata`] for an OCaml or startup compilation unit.
    ///
    /// # Arguments
    /// * `unit_name` - Validated non-empty compilation unit name.
    /// * `source_filename` - Validated non-empty source file name.
    /// * `source_directory` - Directory path containing the source unit.
    /// * `default_line` - Base 1-based [`LineNumber`] for DWARF subprogram fallback attribution.
    ///
    /// # Returns
    /// Populated [`SourceUnitMetadata`].
    #[must_use]
    pub fn new(
        unit_name: NonEmptyText,
        source_filename: NonEmptyText,
        source_directory: impl Into<PathBuf>,
        default_line: LineNumber,
    ) -> Self {
        Self {
            unit_name,
            source_filename,
            source_directory: source_directory.into(),
            default_line,
            function_lines: BTreeMap::new(),
        }
    }

    /// Attaches an explicit [`FunctionLineMap`] for defined function symbol `sym_name`.
    ///
    /// # Arguments
    /// * `sym_name` - LLVM/MLIR function symbol name.
    /// * `line_map` - [`FunctionLineMap`] describing `sym_name`'s definition and instruction lines.
    ///
    /// # Returns
    /// Updated [`SourceUnitMetadata`].
    #[must_use]
    pub fn with_function_line_map(
        mut self,
        sym_name: impl Into<String>,
        line_map: FunctionLineMap,
    ) -> Self {
        let _ = self.function_lines.insert(sym_name.into(), line_map);
        self
    }
}

/// Complete strongly typed request driving MLIR-to-LLVM translation, optimization, and emission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodegenRequest {
    /// Validated LLVM target triple (`aarch64-apple-darwin`, `x86_64-unknown-linux-gnu`, etc.).
    pub target_triple: TargetTriple,
    /// Optimization pipeline level (`-O0`..`-O3`).
    pub opt_level: OptimizationLevel,
    /// DWARF debug metadata emission mode.
    pub debug_info: DebugInfoMode,
    /// Frame-pointer preservation policy.
    pub frame_pointer: FramePointerMode,
    /// GC stack-root lowering mode (`StatepointStackmaps`, `ShadowStackFallback`, or `WasmLinearShadowStack`).
    pub gc_mode: GcRootLoweringMode,
    /// Link-time optimization mode (`Disabled`, `ThinLto`, or `FullLto`).
    pub lto_mode: LtoMode,
    /// Microarchitectural target CPU & SIMD/LSE feature policy.
    pub cpu_policy: TargetCpuPolicy,
    /// Optional explicit `WebAssembly` proposal feature-set override (`None` derives from `(target_triple, cpu_policy)`).
    pub wasm_features_override: Option<WasmFeatureSet>,
    /// Profile-guided optimization mode (`Disabled`, `InstrumentGenerate`, or `ProfileUse`).
    pub pgo_mode: PgoMode,
    /// Requested output artifact kind (`.ll`, `.s`/`.asm`, or `.o`/`.obj`).
    pub artifact_kind: CodegenArtifactKind,
    /// Source unit naming and DWARF file metadata.
    pub source_unit: SourceUnitMetadata,
}

/// Canonical alias for [`CodegenRequest`] options supplied to [`LlvmTargetPort`].
pub type CodegenOptions = CodegenRequest;

impl CodegenRequest {
    /// Creates a [`CodegenRequest`] with target-default [`GcRootLoweringMode`] and [`FramePointerMode`].
    ///
    /// Defaults to [`DebugInfoMode::Disabled`], [`LtoMode::Disabled`],
    /// [`GcRootLoweringMode::default_for_target`], and [`FramePointerMode::select_for_build`].
    ///
    /// # Arguments
    /// * `target_triple` - Validated target triple.
    /// * `opt_level` - Optimization level (`O0`..`O3`).
    /// * `artifact_kind` - Output artifact kind to emit.
    /// * `source_unit` - Compilation unit source metadata.
    ///
    /// # Returns
    /// Configured [`CodegenRequest`].
    #[must_use]
    pub fn new(
        target_triple: TargetTriple,
        opt_level: OptimizationLevel,
        artifact_kind: CodegenArtifactKind,
        source_unit: SourceUnitMetadata,
    ) -> Self {
        let frame_pointer =
            FramePointerMode::select_for_build(&target_triple, opt_level, DebugInfoMode::Disabled);
        let gc_mode = GcRootLoweringMode::default_for_target(&target_triple);
        Self {
            target_triple,
            opt_level,
            debug_info: DebugInfoMode::Disabled,
            frame_pointer,
            gc_mode,
            lto_mode: LtoMode::Disabled,
            cpu_policy: TargetCpuPolicy::GenericBaseline,
            wasm_features_override: None,
            pgo_mode: PgoMode::Disabled,
            artifact_kind,
            source_unit,
        }
    }

    /// Overrides the [`DebugInfoMode`] on this request, promoting [`FramePointerMode::None`]
    /// to [`FramePointerMode::AllFrames`] when `-g` ([`DebugInfoMode::DwarfLineTables`]) is enabled
    /// on targets that preserve frame pointers (clamped to [`FramePointerMode::None`] on `Win64` COFF/PE).
    ///
    /// # Arguments
    /// * `debug_info` - Desired [`DebugInfoMode`].
    ///
    /// # Returns
    /// Updated [`CodegenRequest`].
    #[must_use]
    pub fn with_debug_info(mut self, debug_info: DebugInfoMode) -> Self {
        self.debug_info = debug_info;
        if matches!(debug_info, DebugInfoMode::DwarfLineTables)
            && matches!(self.frame_pointer, FramePointerMode::None)
        {
            self.frame_pointer = FramePointerMode::AllFrames.clamp_for_target(&self.target_triple);
        }
        self
    }

    /// Overrides the [`FramePointerMode`] on this request.
    ///
    /// # Arguments
    /// * `frame_pointer` - Desired [`FramePointerMode`].
    ///
    /// # Returns
    /// Updated [`CodegenRequest`].
    #[must_use]
    pub const fn with_frame_pointer(mut self, frame_pointer: FramePointerMode) -> Self {
        self.frame_pointer = frame_pointer;
        self
    }

    /// Overrides the [`GcRootLoweringMode`] on this request.
    ///
    /// # Arguments
    /// * `gc_mode` - Desired [`GcRootLoweringMode`].
    ///
    /// # Returns
    /// Updated [`CodegenRequest`].
    #[must_use]
    pub const fn with_gc_mode(mut self, gc_mode: GcRootLoweringMode) -> Self {
        self.gc_mode = gc_mode;
        self
    }

    /// Overrides the [`LtoMode`] on this request.
    ///
    /// # Arguments
    /// * `lto_mode` - Desired [`LtoMode`].
    ///
    /// # Returns
    /// Updated [`CodegenRequest`].
    #[must_use]
    pub const fn with_lto_mode(mut self, lto_mode: LtoMode) -> Self {
        self.lto_mode = lto_mode;
        self
    }

    /// Overrides the [`TargetCpuPolicy`] on this request.
    ///
    /// # Arguments
    /// * `cpu_policy` - Desired [`TargetCpuPolicy`].
    ///
    /// # Returns
    /// Updated [`CodegenRequest`].
    #[must_use]
    pub fn with_cpu_policy(mut self, cpu_policy: TargetCpuPolicy) -> Self {
        self.cpu_policy = cpu_policy;
        self
    }

    /// Overrides the [`WasmFeatureSet`] forwarded to the `WebAssembly` LLVM 23 `TargetMachine`.
    ///
    /// # Arguments
    /// * `features` - Explicit [`WasmFeatureSet`] override.
    ///
    /// # Returns
    /// Updated [`CodegenRequest`].
    #[must_use]
    pub fn with_wasm_features(mut self, features: WasmFeatureSet) -> Self {
        self.wasm_features_override = Some(features);
        self
    }

    /// Overrides the [`PgoMode`] on this request.
    ///
    /// # Arguments
    /// * `pgo_mode` - Desired [`PgoMode`].
    ///
    /// # Returns
    /// Updated [`CodegenRequest`].
    #[must_use]
    pub fn with_pgo_mode(mut self, pgo_mode: PgoMode) -> Self {
        self.pgo_mode = pgo_mode;
        self
    }

    /// Returns the LLVM 23 new `PassManager` pipeline specification for `(self.pgo_mode, self.gc_mode, self.lto_mode, self.opt_level)`.
    ///
    /// # Returns
    /// `PassBuilder` pipeline string.
    #[must_use]
    pub fn llvm_pass_pipeline(&self) -> String {
        let pgo_prefix = match &self.pgo_mode {
            PgoMode::Disabled => "",
            PgoMode::InstrumentGenerate(_) => "pgo-instr-gen,instrprof,",
            PgoMode::ProfileUse(_) => "pgo-instr-use,",
        };
        let core_pipe = match (self.lto_mode, self.opt_level) {
            (LtoMode::Disabled | LtoMode::ThinLto | LtoMode::FullLto, OptimizationLevel::O0) => {
                "default<O0>"
            }
            (LtoMode::Disabled, OptimizationLevel::O1) => "default<O1>",
            (LtoMode::Disabled, OptimizationLevel::O2) => "default<O2>",
            (LtoMode::Disabled, OptimizationLevel::O3) => "default<O3>",
            (LtoMode::ThinLto, OptimizationLevel::O1) => "thinlto-pre-link<O1>",
            (LtoMode::ThinLto, OptimizationLevel::O2) => "thinlto-pre-link<O2>",
            (LtoMode::ThinLto, OptimizationLevel::O3) => "thinlto-pre-link<O3>",
            (LtoMode::FullLto, OptimizationLevel::O1) => "lto-pre-link<O1>",
            (LtoMode::FullLto, OptimizationLevel::O2) => "lto-pre-link<O2>",
            (LtoMode::FullLto, OptimizationLevel::O3) => "lto-pre-link<O3>",
        };
        let gc_suffix = if target_supports_llvm_statepoints(&self.target_triple) {
            match self.gc_mode {
                GcRootLoweringMode::StatepointStackmaps => {
                    ",rewrite-statepoints-for-gc,function(dce)"
                }
                GcRootLoweringMode::ShadowStackFallback
                | GcRootLoweringMode::WasmLinearShadowStack => "",
            }
        } else {
            ""
        };
        format!("{pgo_prefix}{core_pipe}{gc_suffix}")
    }
}

/// Emitted codegen artifact returned by [`LlvmTargetPort::emit_machine_artifact`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodegenOutput {
    /// Textual LLVM 23 IR module (`.ll`).
    LlvmIrText(String),
    /// Native target assembly text (`.s`).
    TargetAssembly(String),
    /// Relocatable native object bytes (`.o`).
    NativeObject(Vec<u8>),
}

impl CodegenOutput {
    /// Returns the [`CodegenArtifactKind`] corresponding to this output payload.
    ///
    /// # Returns
    /// Matching [`CodegenArtifactKind`].
    #[must_use]
    pub const fn kind(&self) -> CodegenArtifactKind {
        match self {
            Self::LlvmIrText(_) => CodegenArtifactKind::LlvmIrText,
            Self::TargetAssembly(_) => CodegenArtifactKind::TargetAssembly,
            Self::NativeObject(_) => CodegenArtifactKind::NativeObject,
        }
    }

    /// Borrows the raw serialized bytes of the emitted artifact.
    ///
    /// # Returns
    /// UTF-8 bytes for `.ll`/`.s` outputs or raw object file bytes for `.o`.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8] {
        match self {
            Self::LlvmIrText(ir) => ir.as_bytes(),
            Self::TargetAssembly(asm) => asm.as_bytes(),
            Self::NativeObject(obj) => obj.as_slice(),
        }
    }
}

/// Pure-Rust synthetic module representation used by [`MockLlvmTarget`] in unit tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SyntheticLlvmModule {
    /// Compilation unit identifier.
    pub(crate) unit_name: String,
    /// Synthetic textual LLVM IR accumulated across translation and mock pass execution.
    pub(crate) ir_text: String,
    /// Recorded frame-pointer policy.
    pub(crate) frame_pointer: FramePointerMode,
}

/// Backing representation inside [`LlvmIrModule`].
#[derive(Debug)]
pub(crate) enum LlvmIrModuleInner {
    /// Real RAII-managed LLVM 23 `LLVMContextRef` and `LLVMModuleRef`.
    #[cfg(not(target_arch = "wasm32"))]
    Native(OwnedLlvmModule),
    /// Deterministic pure-Rust module state created by [`MockLlvmTarget`].
    Synthetic(SyntheticLlvmModule),
}

/// Opaque translated LLVM 23 module handle passed across [`LlvmTargetPort`] stages.
#[derive(Debug)]
pub struct LlvmIrModule(pub(crate) LlvmIrModuleInner);

/// Hexagonal port abstracting MLIR-to-LLVM-23 translation, `PassBuilder`, and `TargetMachine` emission.
pub trait LlvmTargetPort: std::fmt::Debug + Send + Sync {
    /// Queries and validates the default host LLVM [`TargetTriple`].
    ///
    /// # Returns
    /// Host [`TargetTriple`] (e.g. `arm64-apple-darwin27.2.0` or `x86_64-unknown-linux-gnu`).
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] or [`OlangError::InvalidDomainValue`] if host detection fails.
    fn host_target_triple(&self) -> OlangResult<TargetTriple>;

    /// Translates a verified MLIR `llvm`-dialect module into an [`LlvmIrModule`].
    ///
    /// Abstracts `mlirTranslateModuleToLLVMIR`, target triple & data-layout assignment,
    /// `"frame-pointer"` function attributes, and optional `-g` DWARF debug line table construction.
    ///
    /// # Arguments
    /// * `mlir` - Verified MLIR `llvm` (or `func`/`cf`/`arith` + `llvm`) module text.
    /// * `request` - Target, debug, frame-pointer, and source unit configuration.
    ///
    /// # Returns
    /// Translated [`LlvmIrModule`] ready for optimization and emission.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] if target lookup or MLIR-to-LLVM translation fails.
    fn translate_mlir_to_llvm(
        &self,
        mlir: &VerifiedMlirText,
        request: &CodegenRequest,
    ) -> OlangResult<LlvmIrModule>;

    /// Executes the LLVM 23 new `PassManager` pipeline (`default<O0>`..`default<O3>`) on `module`.
    ///
    /// Abstracts `LLVMCreateTargetMachine` and `LLVMRunPasses`.
    ///
    /// # Arguments
    /// * `module` - Mutable [`LlvmIrModule`] to optimize in place.
    /// * `request` - Optimization level and target configuration.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] if target machine setup or `LLVMRunPasses` fails.
    fn run_llvm_passes(
        &self,
        module: &mut LlvmIrModule,
        request: &CodegenRequest,
    ) -> OlangResult<()>;

    /// Emits `.ll` textual IR, `.s` native assembly, or `.o` relocatable object code from `module`.
    ///
    /// Abstracts `LLVMPrintModuleToString`, `LLVMCreateTargetMachine`, and
    /// `LLVMTargetMachineEmitToMemoryBuffer` (`LLVMAssemblyFile` / `LLVMObjectFile`).
    ///
    /// # Arguments
    /// * `module` - Translated and optimized [`LlvmIrModule`].
    /// * `request` - Target and [`CodegenArtifactKind`] specification.
    ///
    /// # Returns
    /// Materialized [`CodegenOutput`].
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] or [`OlangError::Utf8`] if machine emission fails.
    fn emit_machine_artifact(
        &self,
        module: &LlvmIrModule,
        request: &CodegenRequest,
    ) -> OlangResult<CodegenOutput>;

    /// Translates, optimizes, and emits machine code directly from an in-memory `MlirModule`
    /// without textual MLIR serialization or `mlirModuleCreateParse` string re-parsing.
    ///
    /// Test doubles that do not inspect raw MLIR C-API handles delegate through `fallback_text`
    /// when supplied.
    ///
    /// # Arguments
    /// * `raw_module` - Live borrowed `mlir_sys::MlirModule` handle owned by the caller.
    /// * `purity` - [`MlirDialectPurity`] indicating whether `func`/`cf`/`arith` conversion passes are needed.
    /// * `fallback_text` - Optional [`VerifiedMlirText`] used by pure-Rust mock targets.
    /// * `req` - Target, optimization, debug, frame-pointer, and artifact configuration.
    ///
    /// # Returns
    /// Materialized [`CodegenOutput`].
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] or [`OlangError::Utf8`] if translation, optimization, or emission fails.
    #[cfg(not(target_arch = "wasm32"))]
    fn compile_in_memory_mlir_module(
        &self,
        raw_module: mlir_sys::MlirModule,
        purity: MlirDialectPurity,
        fallback_text: Option<&VerifiedMlirText>,
        req: &CodegenRequest,
    ) -> OlangResult<CodegenOutput> {
        let _ = (raw_module, purity);
        match fallback_text {
            Some(mlir_text) => {
                let mut module = self.translate_mlir_to_llvm(mlir_text, req)?;
                self.run_llvm_passes(&mut module, req)?;
                self.emit_machine_artifact(&module, req)
            }
            None => Err(OlangError::LlvmCodegen {
                target_triple: req.target_triple.as_str().to_owned(),
                artifact: req.source_unit.source_filename.as_str().to_owned(),
                reason: String::from(
                    "target port requires fallback_text for compile_in_memory_mlir_module",
                ),
            }),
        }
    }

    /// Translates and runs `LLVMRunPasses` **once** on `raw_module`, then emits both the primary
    /// native object (`.o` / bitcode) and target assembly (`.s`) from the single optimized module (`-c -S`).
    ///
    /// # Arguments
    /// * `raw_module` - Live borrowed `mlir_sys::MlirModule` handle owned by the caller.
    /// * `purity` - [`MlirDialectPurity`] indicating whether `func`/`cf`/`arith` conversion passes are needed.
    /// * `fallback_text` - Optional [`VerifiedMlirText`] used by pure-Rust mock targets.
    /// * `object_req` - Primary [`CodegenRequest`] (`NativeObject`).
    ///
    /// # Returns
    /// Pair `(object_output, assembly_output)`.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] or [`OlangError::Utf8`] if translation, optimization, or emission fails.
    #[cfg(not(target_arch = "wasm32"))]
    fn compile_in_memory_mlir_module_object_and_asm(
        &self,
        raw_module: mlir_sys::MlirModule,
        purity: MlirDialectPurity,
        fallback_text: Option<&VerifiedMlirText>,
        object_req: &CodegenRequest,
    ) -> OlangResult<(CodegenOutput, CodegenOutput)> {
        let _ = (raw_module, purity);
        match fallback_text {
            Some(mlir_text) => {
                let mut module = self.translate_mlir_to_llvm(mlir_text, object_req)?;
                self.run_llvm_passes(&mut module, object_req)?;
                let mut asm_req = object_req.clone();
                asm_req.artifact_kind = CodegenArtifactKind::TargetAssembly;
                let asm_out = self.emit_machine_artifact(&module, &asm_req)?;
                let obj_out = self.emit_machine_artifact(&module, object_req)?;
                Ok((obj_out, asm_out))
            }
            None => Err(OlangError::LlvmCodegen {
                target_triple: object_req.target_triple.as_str().to_owned(),
                artifact: object_req.source_unit.source_filename.as_str().to_owned(),
                reason: String::from(
                    "target port requires fallback_text for compile_in_memory_mlir_module_object_and_asm",
                ),
            }),
        }
    }

    /// Synthesizes and emits the executable `@main` + `@olang_program_entry` startup object (`.o`)
    /// directly via LLVM C APIs without MLIR parsing or conversion passes.
    ///
    /// # Arguments
    /// * `spec` - [`StartupEntrySpec`] specifying target triple, LTO mode, optional `StackMap` symbol, and ordered `@<Unit>__init` symbols.
    ///
    /// # Returns
    /// [`CodegenOutput::NativeObject`] containing Mach-O/ELF machine code or `ThinLTO` bitcode.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] if target lookup, IR construction, or object emission fails.
    fn emit_startup_entry_object(&self, spec: &StartupEntrySpec) -> OlangResult<CodegenOutput>;
}

/// Runs the complete MLIR-to-LLVM-23 translation, `LLVMRunPasses`, and target emission pipeline.
///
/// # Arguments
/// * `port` - [`LlvmTargetPort`] implementation (`Llvm23TargetBackend` or `MockLlvmTarget`).
/// * `mlir` - Verified MLIR module in the `llvm` dialect.
/// * `request` - Target, optimization, debug, frame-pointer, and artifact configuration.
///
/// # Returns
/// Emitted [`CodegenOutput`] (`.ll`, `.s`, or `.o`).
///
/// # Errors
/// Returns [`OlangError::LlvmCodegen`] or [`OlangError::Utf8`] if any pipeline stage fails.
pub fn compile_llvm_dialect_module(
    port: &dyn LlvmTargetPort,
    mlir: &VerifiedMlirText,
    request: &CodegenRequest,
) -> OlangResult<CodegenOutput> {
    let mut module = port.translate_mlir_to_llvm(mlir, request)?;
    port.run_llvm_passes(&mut module, request)?;
    port.emit_machine_artifact(&module, request)
}

/// Programmable failure stage injected into [`MockLlvmTarget`] for deterministic branch testing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MockCodegenFault {
    /// All stages succeed deterministically.
    #[default]
    None,
    /// Fail [`LlvmTargetPort::host_target_triple`] with [`OlangError::LlvmCodegen`].
    HostTripleLookup,
    /// Fail target lookup during [`LlvmTargetPort::translate_mlir_to_llvm`].
    TargetLookup,
    /// Fail `mlirTranslateModuleToLLVMIR` during [`LlvmTargetPort::translate_mlir_to_llvm`].
    MlirToLlvmTranslation,
    /// Fail `LLVMRunPasses` during [`LlvmTargetPort::run_llvm_passes`].
    PassPipeline,
    /// Fail `LLVMCreateTargetMachine` during [`LlvmTargetPort::emit_machine_artifact`].
    TargetMachineCreation,
    /// Fail `LLVMTargetMachineEmitToMemoryBuffer` during [`LlvmTargetPort::emit_machine_artifact`].
    ArtifactEmission,
}

/// Default 8-byte Mach-O 64-bit little-endian header stub returned by [`MockLlvmTarget`].
const DEFAULT_MOCK_OBJECT_BYTES: [u8; 8] = [0xCF, 0xFA, 0xED, 0xFE, 0x0C, 0x00, 0x00, 0x01];

/// Default 8-byte LLVM bitcode magic header (`BC\xC0\xDE`) returned by [`MockLlvmTarget`] under [`LtoMode::ThinLto`].
const DEFAULT_MOCK_BITCODE_BYTES: [u8; 8] = [b'B', b'C', 0xC0, 0xDE, 0x35, 0x14, 0x00, 0x00];

/// Deterministic in-memory [`LlvmTargetPort`] test double with programmable fault injection.
#[derive(Debug)]
pub struct MockLlvmTarget {
    /// Configured host [`TargetTriple`].
    host_triple: TargetTriple,
    /// Active fault-injection selector.
    fault: MockCodegenFault,
    /// Canned relocatable object bytes returned for [`CodegenArtifactKind::NativeObject`].
    canned_object_bytes: Vec<u8>,
    /// Number of [`LlvmTargetPort::translate_mlir_to_llvm`] invocations observed.
    translate_calls: AtomicUsize,
    /// Number of [`LlvmTargetPort::run_llvm_passes`] invocations observed.
    pass_calls: AtomicUsize,
    /// Number of [`LlvmTargetPort::emit_machine_artifact`] invocations observed.
    emit_calls: AtomicUsize,
}

impl MockLlvmTarget {
    /// Creates a fault-free [`MockLlvmTarget`] reporting `host_triple`.
    ///
    /// # Arguments
    /// * `host_triple` - Host [`TargetTriple`] returned by [`LlvmTargetPort::host_target_triple`].
    ///
    /// # Returns
    /// Ready-to-use [`MockLlvmTarget`].
    #[must_use]
    pub fn new(host_triple: TargetTriple) -> Self {
        Self::with_fault(host_triple, MockCodegenFault::None)
    }

    /// Creates a [`MockLlvmTarget`] preconfigured with `fault`.
    ///
    /// # Arguments
    /// * `host_triple` - Host [`TargetTriple`] returned when [`MockCodegenFault::HostTripleLookup`] is inactive.
    /// * `fault` - Initial [`MockCodegenFault`] mode.
    ///
    /// # Returns
    /// Configured [`MockLlvmTarget`].
    #[must_use]
    pub fn with_fault(host_triple: TargetTriple, fault: MockCodegenFault) -> Self {
        Self {
            host_triple,
            fault,
            canned_object_bytes: DEFAULT_MOCK_OBJECT_BYTES.to_vec(),
            translate_calls: AtomicUsize::new(0),
            pass_calls: AtomicUsize::new(0),
            emit_calls: AtomicUsize::new(0),
        }
    }

    /// Updates the active [`MockCodegenFault`] mode.
    ///
    /// # Arguments
    /// * `fault` - New [`MockCodegenFault`] to inject on subsequent calls.
    pub const fn set_fault(&mut self, fault: MockCodegenFault) {
        self.fault = fault;
    }

    /// Replaces the canned byte vector emitted for [`CodegenArtifactKind::NativeObject`].
    ///
    /// # Arguments
    /// * `bytes` - Synthetic object payload bytes.
    pub fn set_canned_object_bytes(&mut self, bytes: Vec<u8>) {
        self.canned_object_bytes = bytes;
    }

    /// Returns the number of [`LlvmTargetPort::translate_mlir_to_llvm`] calls recorded.
    ///
    /// # Returns
    /// Invocation count.
    #[must_use]
    pub fn translate_call_count(&self) -> usize {
        self.translate_calls.load(Ordering::Relaxed)
    }

    /// Returns the number of [`LlvmTargetPort::run_llvm_passes`] calls recorded.
    ///
    /// # Returns
    /// Invocation count.
    #[must_use]
    pub fn pass_call_count(&self) -> usize {
        self.pass_calls.load(Ordering::Relaxed)
    }

    /// Returns the number of [`LlvmTargetPort::emit_machine_artifact`] calls recorded.
    ///
    /// # Returns
    /// Invocation count.
    #[must_use]
    pub fn emit_call_count(&self) -> usize {
        self.emit_calls.load(Ordering::Relaxed)
    }
}

impl LlvmTargetPort for MockLlvmTarget {
    fn host_target_triple(&self) -> OlangResult<TargetTriple> {
        match self.fault {
            MockCodegenFault::HostTripleLookup => Err(OlangError::LlvmCodegen {
                target_triple: String::from("<host>"),
                artifact: String::from("<host-triple>"),
                reason: String::from("injected MockLlvmTarget host target lookup failure"),
            }),
            MockCodegenFault::None
            | MockCodegenFault::TargetLookup
            | MockCodegenFault::MlirToLlvmTranslation
            | MockCodegenFault::PassPipeline
            | MockCodegenFault::TargetMachineCreation
            | MockCodegenFault::ArtifactEmission => Ok(self.host_triple.clone()),
        }
    }

    fn translate_mlir_to_llvm(
        &self,
        mlir: &VerifiedMlirText,
        request: &CodegenRequest,
    ) -> OlangResult<LlvmIrModule> {
        let _ = self.translate_calls.fetch_add(1, Ordering::Relaxed);
        let triple = request.target_triple.as_str().to_owned();
        let artifact = request.source_unit.source_filename.as_str().to_owned();

        match self.fault {
            MockCodegenFault::TargetLookup => Err(OlangError::LlvmCodegen {
                target_triple: triple,
                artifact,
                reason: String::from("injected MockLlvmTarget target lookup failure"),
            }),
            MockCodegenFault::MlirToLlvmTranslation => Err(OlangError::LlvmCodegen {
                target_triple: triple,
                artifact,
                reason: String::from("injected MockLlvmTarget mlirTranslateModuleToLLVMIR failure"),
            }),
            MockCodegenFault::None
            | MockCodegenFault::HostTripleLookup
            | MockCodegenFault::PassPipeline
            | MockCodegenFault::TargetMachineCreation
            | MockCodegenFault::ArtifactEmission => {
                let nl = char::from(0x0A_u8);
                let dbg_marker = match request.debug_info {
                    DebugInfoMode::Disabled => "",
                    DebugInfoMode::DwarfLineTables => "!llvm.dbg.cu = !{!0}",
                    DebugInfoMode::CodeViewPdb => "!llvm.dbg.cu = !{!0} ; CodeViewGHash",
                };
                let ir_text = format!(
                    r#"; ModuleID = '{unit}'{nl}source_filename = "{src}"{nl}target triple = "{triple}"{nl}; frame-pointer={fp}{nl}; mlir-bytes={len}{nl}{dbg}{nl}"#,
                    unit = request.source_unit.unit_name.as_str(),
                    src = request.source_unit.source_filename.as_str(),
                    triple = request.target_triple.as_str(),
                    fp = request.frame_pointer.llvm_attr_value(),
                    len = mlir.as_str().len(),
                    dbg = dbg_marker,
                );
                Ok(LlvmIrModule(LlvmIrModuleInner::Synthetic(
                    SyntheticLlvmModule {
                        unit_name: request.source_unit.unit_name.as_str().to_owned(),
                        ir_text,
                        frame_pointer: request.frame_pointer,
                    },
                )))
            }
        }
    }

    fn run_llvm_passes(
        &self,
        module: &mut LlvmIrModule,
        request: &CodegenRequest,
    ) -> OlangResult<()> {
        let _ = self.pass_calls.fetch_add(1, Ordering::Relaxed);
        let triple = request.target_triple.as_str().to_owned();
        let artifact = request.source_unit.source_filename.as_str().to_owned();

        match &mut module.0 {
            #[cfg(not(target_arch = "wasm32"))]
            LlvmIrModuleInner::Native(_) => Err(OlangError::LlvmCodegen {
                target_triple: triple,
                artifact,
                reason: String::from("MockLlvmTarget cannot run passes on native LLVM module"),
            }),
            LlvmIrModuleInner::Synthetic(syn) => match self.fault {
                MockCodegenFault::PassPipeline => Err(OlangError::LlvmCodegen {
                    target_triple: triple,
                    artifact,
                    reason: format!(
                        "injected MockLlvmTarget LLVMRunPasses failure for '{}'",
                        request.llvm_pass_pipeline()
                    ),
                }),
                MockCodegenFault::None
                | MockCodegenFault::HostTripleLookup
                | MockCodegenFault::TargetLookup
                | MockCodegenFault::MlirToLlvmTranslation
                | MockCodegenFault::TargetMachineCreation
                | MockCodegenFault::ArtifactEmission => {
                    syn.ir_text.push_str("; passes=");
                    syn.ir_text.push_str(&request.llvm_pass_pipeline());
                    syn.ir_text.push(char::from(0x0A_u8));
                    Ok(())
                }
            },
        }
    }

    fn emit_machine_artifact(
        &self,
        module: &LlvmIrModule,
        request: &CodegenRequest,
    ) -> OlangResult<CodegenOutput> {
        let _ = self.emit_calls.fetch_add(1, Ordering::Relaxed);
        let triple = request.target_triple.as_str().to_owned();
        let artifact = request.source_unit.source_filename.as_str().to_owned();

        match &module.0 {
            #[cfg(not(target_arch = "wasm32"))]
            LlvmIrModuleInner::Native(_) => Err(OlangError::LlvmCodegen {
                target_triple: triple,
                artifact,
                reason: String::from("MockLlvmTarget cannot emit from native LLVM module"),
            }),
            LlvmIrModuleInner::Synthetic(syn) => match self.fault {
                MockCodegenFault::TargetMachineCreation => Err(OlangError::LlvmCodegen {
                    target_triple: triple,
                    artifact,
                    reason: String::from("injected MockLlvmTarget LLVMCreateTargetMachine failure"),
                }),
                MockCodegenFault::ArtifactEmission => Err(OlangError::LlvmCodegen {
                    target_triple: triple,
                    artifact,
                    reason: String::from(
                        "injected MockLlvmTarget LLVMTargetMachineEmitToMemoryBuffer failure",
                    ),
                }),
                MockCodegenFault::None
                | MockCodegenFault::HostTripleLookup
                | MockCodegenFault::TargetLookup
                | MockCodegenFault::MlirToLlvmTranslation
                | MockCodegenFault::PassPipeline => match request.artifact_kind {
                    CodegenArtifactKind::LlvmIrText => {
                        Ok(CodegenOutput::LlvmIrText(syn.ir_text.clone()))
                    }
                    CodegenArtifactKind::TargetAssembly => {
                        let asm = format!(
                            "	.text
	; unit={} frame-pointer={}
",
                            syn.unit_name,
                            syn.frame_pointer.llvm_attr_value()
                        );
                        Ok(CodegenOutput::TargetAssembly(asm))
                    }
                    CodegenArtifactKind::NativeObject => match request.lto_mode {
                        LtoMode::Disabled => Ok(CodegenOutput::NativeObject(
                            self.canned_object_bytes.clone(),
                        )),
                        LtoMode::ThinLto | LtoMode::FullLto => Ok(CodegenOutput::NativeObject(
                            DEFAULT_MOCK_BITCODE_BYTES.to_vec(),
                        )),
                    },
                },
            },
        }
    }

    fn emit_startup_entry_object(&self, spec: &StartupEntrySpec) -> OlangResult<CodegenOutput> {
        let _ = self.emit_calls.fetch_add(1, Ordering::Relaxed);
        let triple = spec.target_triple.as_str().to_owned();
        let artifact = String::from("olang_startup.o");
        match self.fault {
            MockCodegenFault::TargetLookup | MockCodegenFault::TargetMachineCreation => {
                Err(OlangError::LlvmCodegen {
                    target_triple: triple,
                    artifact,
                    reason: String::from(
                        "injected MockLlvmTarget startup target machine lookup failure",
                    ),
                })
            }
            MockCodegenFault::ArtifactEmission => Err(OlangError::LlvmCodegen {
                target_triple: triple,
                artifact,
                reason: String::from("injected MockLlvmTarget startup object emission failure"),
            }),
            MockCodegenFault::None
            | MockCodegenFault::HostTripleLookup
            | MockCodegenFault::MlirToLlvmTranslation
            | MockCodegenFault::PassPipeline => match spec.lto_mode {
                LtoMode::Disabled => Ok(CodegenOutput::NativeObject(
                    self.canned_object_bytes.clone(),
                )),
                LtoMode::ThinLto | LtoMode::FullLto => Ok(CodegenOutput::NativeObject(
                    DEFAULT_MOCK_BITCODE_BYTES.to_vec(),
                )),
            },
        }
    }
}
