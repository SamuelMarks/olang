// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Hexagonal [`LlvmTargetPort`] trait, codegen domain configuration types, and [`MockLlvmTarget`].
//!
//! Defines strongly typed code-generation requests ([`CodegenRequest`]), output artifacts
//! ([`CodegenArtifactKind`], [`CodegenOutput`]), DWARF debug modes ([`DebugInfoMode`]), and
//! frame-pointer preservation policies ([`FramePointerMode`]), alongside a deterministic
//! fault-injecting [`MockLlvmTarget`] test double.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use olang_error::{OlangError, OlangResult};
use olang_mlir::VerifiedMlirText;
use olang_types::{
    compiler::{OptimizationLevel, TargetTriple},
    paths::NonEmptyText,
    span::LineNumber,
};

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
    /// Returns the canonical file extension (without leading dot) for this artifact kind.
    ///
    /// # Returns
    /// `"ll"`, `"s"`, or `"o"`.
    #[must_use]
    pub const fn file_extension(self) -> &'static str {
        match self {
            Self::LlvmIrText => "ll",
            Self::TargetAssembly => "s",
            Self::NativeObject => "o",
        }
    }
}

/// Debug metadata emission policy for LLVM 23 IR and native object code.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DebugInfoMode {
    /// Omit DWARF debug metadata (default).
    #[default]
    Disabled,
    /// Attach DWARF v4 OCaml compile-unit, subprogram, and instruction line tables (`-g`).
    DwarfLineTables,
}

/// Native frame-pointer preservation policy matching OCaml 5.4+ statistical profiler requirements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FramePointerMode {
    /// Preserve frame pointers (`x29` on `aarch64`, `%rbp` on `x86_64`) across all leaf and non-leaf frames.
    #[default]
    AllFrames,
    /// Preserve frame pointers on non-leaf functions while permitting omission in leaf functions.
    OmitIfLeaf,
}

impl FramePointerMode {
    /// Selects the default [`FramePointerMode`] for `triple`.
    ///
    /// Returns [`Self::AllFrames`] on `aarch64`/`arm64` and `x86_64` for OCaml 5.4+ stack-walker
    /// profiling parity, and [`Self::OmitIfLeaf`] on other target architectures.
    ///
    /// # Arguments
    /// * `triple` - Validated [`TargetTriple`] being targeted.
    ///
    /// # Returns
    /// Default [`FramePointerMode`] for `triple`.
    #[must_use]
    pub fn default_for_target(triple: &TargetTriple) -> Self {
        let arch = triple.as_str().split('-').next().unwrap_or("");
        match arch {
            "aarch64" | "arm64" | "x86_64" => Self::AllFrames,
            _ => Self::OmitIfLeaf,
        }
    }

    /// Returns the LLVM IR `"frame-pointer"` function attribute value string.
    ///
    /// # Returns
    /// `"all"` for [`Self::AllFrames`] or `"non-leaf"` for [`Self::OmitIfLeaf`].
    #[must_use]
    pub const fn llvm_attr_value(self) -> &'static str {
        match self {
            Self::AllFrames => "all",
            Self::OmitIfLeaf => "non-leaf",
        }
    }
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
    /// Base 1-based source line number attributed to synthesized subprograms.
    pub default_line: LineNumber,
}

impl SourceUnitMetadata {
    /// Constructs [`SourceUnitMetadata`] for an OCaml or startup compilation unit.
    ///
    /// # Arguments
    /// * `unit_name` - Validated non-empty compilation unit name.
    /// * `source_filename` - Validated non-empty source file name.
    /// * `source_directory` - Directory path containing the source unit.
    /// * `default_line` - Base 1-based [`LineNumber`] for DWARF subprogram attribution.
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
        }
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
    /// Requested output artifact kind (`.ll`, `.s`, or `.o`).
    pub artifact_kind: CodegenArtifactKind,
    /// Source unit naming and DWARF file metadata.
    pub source_unit: SourceUnitMetadata,
}

impl CodegenRequest {
    /// Creates a [`CodegenRequest`] with [`DebugInfoMode::Disabled`] and target-default [`FramePointerMode`].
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
        let frame_pointer = FramePointerMode::default_for_target(&target_triple);
        Self {
            target_triple,
            opt_level,
            debug_info: DebugInfoMode::Disabled,
            frame_pointer,
            artifact_kind,
            source_unit,
        }
    }

    /// Overrides the [`DebugInfoMode`] on this request.
    ///
    /// # Arguments
    /// * `debug_info` - Desired [`DebugInfoMode`].
    ///
    /// # Returns
    /// Updated [`CodegenRequest`].
    #[must_use]
    pub const fn with_debug_info(mut self, debug_info: DebugInfoMode) -> Self {
        self.debug_info = debug_info;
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

    /// Returns the LLVM 23 new `PassManager` pipeline specification for `self.opt_level`.
    ///
    /// # Returns
    /// `"default<O0>"`, `"default<O1>"`, `"default<O2>"`, or `"default<O3>"`.
    #[must_use]
    pub const fn llvm_pass_pipeline(&self) -> &'static str {
        match self.opt_level {
            OptimizationLevel::O0 => "default<O0>",
            OptimizationLevel::O1 => "default<O1>",
            OptimizationLevel::O2 => "default<O2>",
            OptimizationLevel::O3 => "default<O3>",
        }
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
                    syn.ir_text.push_str(request.llvm_pass_pipeline());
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
                    CodegenArtifactKind::NativeObject => Ok(CodegenOutput::NativeObject(
                        self.canned_object_bytes.clone(),
                    )),
                },
            },
        }
    }
}
