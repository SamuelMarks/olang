// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Validated compiler pipeline modes, target triples, arena node indices, and OCaml 5.5.2 identifiers.

/// Strongly typed arena handles, bytecode/dynlib indices, and OCaml 5.5.2 lexical identifiers.
pub mod arena_ids;
/// Optimization and representation domain enums (`ArrayStorageKind`, `BoundsCheckMode`, etc.).
pub mod opt_domains;
/// Compiler optimization levels, driver output kinds, pass pipelines, GC modes, and `OcamlStandard`.
pub mod pipeline_modes;
/// Target triples, architectures, container formats, calling conventions, and toolchain flavors.
pub mod target_triple;

pub use crate::wasm::{
    PointerBitWidth, WASM_PAGE_SIZE_BYTES, WASM32_MAX_PAGES, WASM64_MAX_PAGES, WasmBindingsMode,
    WasmEhMode, WasmExecModel, WasmFeatureFlag, WasmFeatureSet, WasmFiberMode, WasmMemoryBounds,
    WasmMemorySharing, WasmOptMode, WasmPageCount, WasmStackBytes,
};
pub use arena_ids::{
    AttrName, BytecodeFuncIdx, BytecodeUnitIdx, ClassExprId, ClassTypeId, ConstPoolIdx, ExprId,
    ExternalTypeTag, LabelIdent, LocalSlotIdx, LowerIdent, ModExprId, ModTypeId, OperatorIdent,
    PatId, PolyVarName, RawDynlibHandle, SigItemId, SkolemId, StampId, StructItemId, SymbolId,
    TypeExprId, TypeLevel, TypeVarId, UpperIdent, is_ocaml_ident_continue, is_ocaml_lower_start,
};
pub use opt_domains::{
    AllocPlacement, ArrayStorageKind, BoundsCheckMode, EffectFusionKind, GcLeafStatus, ScalarEqHint,
};
pub use pipeline_modes::{
    DriverOutputKind, GcRootLoweringMode, OcamlStandard, OptPassPipeline, OptimizationLevel,
};
pub use target_triple::{
    ArtifactExtensionPolicy, ArtifactNamingConvention, CCompilerFlavor, LlvmCallingConv,
    MsvcCrtLinkage, NativeLinkerFlavor, ObjectContainerFormat, PackModulePrefix, PgoMode,
    StaticArchiverFlavor, TargetAbiEnv, TargetArchFamily, TargetCpuPolicy, TargetTriple,
};
