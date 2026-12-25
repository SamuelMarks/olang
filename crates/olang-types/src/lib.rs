// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed domain primitives for paths, spans, provenance, OCaml 5 ABI, and harness modes.
//!
//! All domain boundaries across the `olang` workspace exchange validated types from this crate
//! rather than raw strings, unchecked integers, or boolean flags. Includes optimization and
//! representation domain enums ([`ArrayStorageKind`], [`BoundsCheckMode`], [`AllocPlacement`],
//! [`EffectFusionKind`], [`GcLeafStatus`], and [`ScalarEqHint`]) re-exported at the crate root.

/// Validated compiler optimization levels, target triples, arena IDs, and OCaml 5.5.2 identifiers.
pub mod compiler;
/// Execution, phase, diagnostic, and concurrency policy enums.
pub mod modes;
/// OCaml 5 runtime value tagging, block headers, and polymorphic variant hash primitives.
pub mod ocaml_abi;
/// Validated non-empty strings and extension-checked source/sandbox paths.
pub mod paths;
/// Cryptographic SHA-256 digests, Git commit revisions, and SPDX license identifiers.
pub mod provenance;
/// 1-based line/column numbers and byte-offset source spans.
pub mod span;
/// Zero-sized phantom typestate markers for `.cmi` loading, Major GC, fibers, and `Dynlink`.
pub mod typestates;
/// Strongly typed WebAssembly target profiles, memory bounds, feature sets, and execution modes.
pub mod wasm;

pub use compiler::{
    AllocPlacement, ArrayStorageKind, ArtifactExtensionPolicy, ArtifactNamingConvention,
    BoundsCheckMode, BytecodeFuncIdx, BytecodeUnitIdx, CCompilerFlavor, ConstPoolIdx,
    EffectFusionKind, GcLeafStatus, LlvmCallingConv, LocalSlotIdx, MsvcCrtLinkage,
    NativeLinkerFlavor, ObjectContainerFormat, OcamlStandard, PackModulePrefix, PgoMode,
    RawDynlibHandle, ScalarEqHint, StaticArchiverFlavor, TargetAbiEnv, TargetArchFamily,
    TargetCpuPolicy,
};
pub use modes::{VmFuelTracker, VmStepFuel};
pub use ocaml_abi::{ArbitraryRootBitmap, CAbiBlockTag};
pub use span::{Utf16LineCol, Utf16Span};
pub use wasm::{
    PointerBitWidth, WASM_PAGE_SIZE_BYTES, WASM32_MAX_PAGES, WASM64_MAX_PAGES, WasmBindingsMode,
    WasmEhMode, WasmExecModel, WasmFeatureFlag, WasmFeatureSet, WasmFiberMode, WasmMemoryBounds,
    WasmMemorySharing, WasmOptMode, WasmPageCount, WasmStackBytes,
};
