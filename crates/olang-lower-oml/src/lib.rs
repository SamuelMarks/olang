// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Mid-end `hloml` optimizations and multi-level `hloml -> oml -> llvm` MLIR dialect conversion.
//!
//! Implements Flang-inspired progressive lowering across three abstraction tiers:
//! 1. High-level [`hloml_passes`] (`hloml-specialize-modules`, `hloml-devirtualize-closures`,
//!    `hloml-unbox-scalars-and-fold`, `hloml-fuse-local-effects`).
//! 2. Representation, GC, atomic, safepoint, fiber, and FFI lowering [`hloml_to_oml`].
//! 3. Low-level [`oml_passes`] (`oml-elim-write-barriers`, `oml-coalesce-young-allocs`,
//!    `oml-prune-leaf-safepoints`) and MLIR `llvm` dialect + `@olang_frametable_<unit>` emission
//!    [`oml_to_llvm`].

/// High-level `hloml` optimization passes.
///
pub mod hloml_passes;
/// `hloml -> oml` uniform value, GC barrier, safepoint, atomic, fiber, and FFI lowering.
///
pub mod hloml_to_oml;
/// Zero-allocation inline CFG `try ... with` analysis and `WebAssembly` SESE region outlining.
///
pub mod inline_try;
/// Canonical verified MLIR text lifter producing [`olang_mlir::builder::MlirModuleSpec`].
///
pub mod mlir_parser;
/// Low-level `oml` write-barrier, young-allocation, and leaf-safepoint passes.
///
pub mod oml_passes;
/// `oml -> llvm` dialect conversion, inline bump allocation, frametables, and tail-call preservation.
#[cfg(not(target_arch = "wasm32"))]
pub mod oml_to_llvm;
/// Pure-Rust MLIR, LLVM IR, `.wat`/`.wasm`, `x86_64`, and `AArch64` showcase emitter.
///
pub mod showcase_emit;
/// Non-escaping mutable `ref` SROA promotion (`hloml-sroa-refs`) and dead-block simplification.
///
pub mod sroa_refs;

use olang_error::OlangResult;
#[cfg(not(target_arch = "wasm32"))]
use olang_mlir::PersistentMlirSession;
use olang_mlir::{
    DialectsRegistered, MlirBackendPort, MlirEngine, VerifiedMlirText, builder::MlirModuleSpec,
};
pub use olang_types::compiler::GcRootLoweringMode;
#[cfg(not(target_arch = "wasm32"))]
use olang_types::compiler::OptPassPipeline;
use olang_types::paths::MlirSourcePath;

#[cfg(not(target_arch = "wasm32"))]
use crate::hloml_passes::canonicalize_hloml;
#[cfg(not(target_arch = "wasm32"))]
pub use crate::oml_to_llvm::{convert_oml_to_llvm_in_memory, convert_oml_to_llvm_with_builder};
#[cfg(not(target_arch = "wasm32"))]
use crate::oml_to_llvm::{
    convert_oml_to_llvm_verified, convert_oml_to_llvm_verified_with_mode, sanitize_frametable_unit,
};
use crate::{
    hloml_passes::optimize_hloml, hloml_to_oml::convert_hloml_to_oml,
    mlir_parser::parse_verified_mlir_to_spec, oml_passes::optimize_oml,
};
pub use crate::{
    hloml_passes::{optimize_hloml_for_oml, stack_alloc_locals},
    oml_passes::{compute_gc_leaf_set, elide_provable_float_array_bounds},
    showcase_emit::{ShowcaseTargetArtifacts, lower_hloml_spec_to_showcase_artifacts},
};

/// Returns the canonical crate identifier for `olang-lower-oml`.
///
/// # Returns
/// Static crate identifier `"olang-lower-oml"`.
#[must_use]
pub const fn crate_id() -> &'static str {
    "olang-lower-oml"
}

/// Executes `--hloml-stack-alloc` over textual MLIR source using a typestate-verified [`MlirEngine`].
///
/// Forwards local tuple/ADT scalar projections and promotes remaining non-escaping,
/// non-loop-carried aggregates to `hloml.stack_construct_tuple` and `hloml.stack_construct_adt`.
///
/// # Arguments
/// * `unit_label` - Source filename or `"<stdin>"` label.
/// * `source` - Raw textual MLIR input.
/// * `engine` - Typestate-verified [`MlirEngine<'_, DialectsRegistered>`].
///
/// # Returns
/// Stack-promoted and MLIR-verified [`VerifiedMlirText`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on MLIR parse or dialect verification failure.
pub fn run_hloml_stack_alloc(
    unit_label: &str,
    source: &str,
    engine: &MlirEngine<'_, DialectsRegistered>,
) -> OlangResult<VerifiedMlirText> {
    let initial_verified = if unit_label == "<stdin>" {
        engine.parse_and_verify_stdin(source)?
    } else {
        let path = MlirSourcePath::new(unit_label)?;
        engine.parse_and_verify_module(&path, source)?
    };
    let spec = parse_verified_mlir_to_spec(unit_label, &initial_verified)?;
    let promoted = stack_alloc_locals(&spec);
    engine.build_and_verify_module(unit_label, &promoted)
}

/// Optimizes a `hloml` [`MlirModuleSpec`] with [`optimize_hloml_for_oml`] (`--hloml-stack-alloc`)
/// and verifies the resulting `hloml` MLIR text.
///
/// # Arguments
/// * `unit_name` - Compilation unit label.
/// * `hloml_spec` - Lowered `hloml` [`MlirModuleSpec`].
/// * `backend` - Mutable [`MlirBackendPort`] instance.
///
/// # Returns
/// Verified `hloml` [`VerifiedMlirText`] with stack-promoted local aggregates.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on dialect registration or MLIR verification failure.
pub fn lower_hloml_spec_with_stack_alloc(
    unit_name: &str,
    hloml_spec: &MlirModuleSpec,
    backend: &mut dyn MlirBackendPort,
) -> OlangResult<VerifiedMlirText> {
    let engine = MlirEngine::<olang_mlir::Unregistered>::new(backend).register_olang_dialects()?;
    let promoted = optimize_hloml_for_oml(hloml_spec);
    engine.build_and_verify_module(unit_name, &promoted)
}

/// Executes an [`OptPassPipeline`] over textual MLIR source using a typestate-verified [`MlirEngine`].
///
/// # Arguments
/// * `pipeline` - Selected [`OptPassPipeline`].
/// * `unit_label` - Source filename or `"<stdin>"` label.
/// * `source` - Raw textual MLIR input.
/// * `engine` - Typestate-verified [`MlirEngine<'_, DialectsRegistered>`].
///
/// # Returns
/// Transformed and MLIR-verified [`VerifiedMlirText`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on MLIR parse, pass conversion, or dialect verification failure.
#[cfg(not(target_arch = "wasm32"))]
pub fn run_opt_pipeline(
    pipeline: OptPassPipeline,
    unit_label: &str,
    source: &str,
    engine: &MlirEngine<'_, DialectsRegistered>,
) -> OlangResult<VerifiedMlirText> {
    let initial_verified = if unit_label == "<stdin>" {
        engine.parse_and_verify_stdin(source)?
    } else {
        let path = MlirSourcePath::new(unit_label)?;
        engine.parse_and_verify_module(&path, source)?
    };

    match pipeline {
        OptPassPipeline::RoundtripOnly => Ok(initial_verified),
        OptPassPipeline::HlomlCanonicalize => {
            let spec = parse_verified_mlir_to_spec(unit_label, &initial_verified)?;
            let canon = canonicalize_hloml(&spec);
            engine.build_and_verify_module(unit_label, &canon)
        }
        OptPassPipeline::HlomlSroaRefs => {
            let spec = parse_verified_mlir_to_spec(unit_label, &initial_verified)?;
            let sroa = sroa_refs::sroa_local_refs(&spec);
            engine.build_and_verify_module(unit_label, &sroa)
        }
        OptPassPipeline::HlomlOptimize => {
            let spec = parse_verified_mlir_to_spec(unit_label, &initial_verified)?;
            let opt = optimize_hloml(&spec);
            engine.build_and_verify_module(unit_label, &opt)
        }
        OptPassPipeline::ConvertHlomlToOml => {
            let spec = parse_verified_mlir_to_spec(unit_label, &initial_verified)?;
            let oml = convert_hloml_to_oml(&spec)?;
            engine.build_and_verify_module(unit_label, &oml)
        }
        OptPassPipeline::OmlOptimize => {
            let spec = parse_verified_mlir_to_spec(unit_label, &initial_verified)?;
            let opt = optimize_oml(&spec);
            engine.build_and_verify_module(unit_label, &opt)
        }
        OptPassPipeline::ConvertOmlToLlvm => {
            let spec = parse_verified_mlir_to_spec(unit_label, &initial_verified)?;
            let unit_stem = unit_label.strip_suffix(".mlir").unwrap_or(unit_label);
            convert_oml_to_llvm_verified(unit_stem, &spec, engine)
        }
        OptPassPipeline::ConvertOmlToLlvmStatepoints => {
            let spec = parse_verified_mlir_to_spec(unit_label, &initial_verified)?;
            let unit_stem = unit_label.strip_suffix(".mlir").unwrap_or(unit_label);
            convert_oml_to_llvm_verified_with_mode(
                unit_stem,
                &spec,
                GcRootLoweringMode::StatepointStackmaps,
                engine,
            )
        }
        OptPassPipeline::ConvertOmlToLlvmWasm => {
            let spec = parse_verified_mlir_to_spec(unit_label, &initial_verified)?;
            let unit_stem = unit_label.strip_suffix(".mlir").unwrap_or(unit_label);
            convert_oml_to_llvm_verified_with_mode(
                unit_stem,
                &spec,
                GcRootLoweringMode::WasmLinearShadowStack,
                engine,
            )
        }
        OptPassPipeline::FullO2Pipeline => {
            let spec = parse_verified_mlir_to_spec(unit_label, &initial_verified)?;
            let hloml_opt = optimize_hloml(&spec);
            let oml_raw = convert_hloml_to_oml(&hloml_opt)?;
            let oml_opt = optimize_oml(&oml_raw);
            let _verified_oml = engine.build_and_verify_module(unit_label, &oml_opt)?;
            let unit_stem = unit_label.strip_suffix(".mlir").unwrap_or(unit_label);
            convert_oml_to_llvm_verified_with_mode(
                unit_stem,
                &oml_opt,
                GcRootLoweringMode::StatepointStackmaps,
                engine,
            )
        }
    }
}

/// Optimizes and lowers a `hloml` [`MlirModuleSpec`] to verified `oml` [`VerifiedMlirText`].
///
/// # Arguments
/// * `unit_name` - Compilation unit label.
/// * `hloml_spec` - High-level `hloml` [`MlirModuleSpec`].
/// * `backend` - [`MlirBackendPort`] implementation.
///
/// # Returns
/// Verified `oml` [`VerifiedMlirText`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on IRDL registration, lowering, or verification failure.
pub fn lower_hloml_spec_to_oml(
    unit_name: &str,
    hloml_spec: &MlirModuleSpec,
    backend: &mut dyn MlirBackendPort,
) -> OlangResult<VerifiedMlirText> {
    let engine = MlirEngine::new(backend).register_olang_dialects()?;
    let hloml_opt = optimize_hloml(hloml_spec);
    let oml_raw = convert_hloml_to_oml(&hloml_opt)?;
    let oml_opt = optimize_oml(&oml_raw);
    engine.build_and_verify_module(unit_name, &oml_opt)
}

/// Optimizes and lowers a `hloml` [`MlirModuleSpec`] all the way to verified MLIR `llvm` dialect [`VerifiedMlirText`].
///
/// # Arguments
/// * `unit_name` - Compilation unit label (used for `@olang_frametable_<unit>`).
/// * `hloml_spec` - High-level `hloml` [`MlirModuleSpec`].
/// * `backend` - [`MlirBackendPort`] implementation.
///
/// # Returns
/// Verified MLIR `llvm` dialect [`VerifiedMlirText`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on IRDL registration, lowering, or verification failure.
#[cfg(not(target_arch = "wasm32"))]
pub fn lower_hloml_spec_to_llvm_dialect(
    unit_name: &str,
    hloml_spec: &MlirModuleSpec,
    backend: &mut dyn MlirBackendPort,
) -> OlangResult<VerifiedMlirText> {
    lower_hloml_spec_to_llvm_dialect_with_mode(
        unit_name,
        hloml_spec,
        GcRootLoweringMode::StatepointStackmaps,
        backend,
    )
}

/// Optimizes and lowers a `hloml` [`MlirModuleSpec`] to verified MLIR `llvm` dialect [`VerifiedMlirText`]
/// under an explicit [`GcRootLoweringMode`] (`StatepointStackmaps`, `ShadowStackFallback`, or `WasmLinearShadowStack`).
///
/// # Arguments
/// * `unit_name` - Compilation unit label.
/// * `hloml_spec` - High-level `hloml` [`MlirModuleSpec`].
/// * `gc_mode` - Selected [`GcRootLoweringMode`].
/// * `backend` - [`MlirBackendPort`] implementation.
///
/// # Returns
/// Verified MLIR `llvm` dialect [`VerifiedMlirText`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on IRDL registration, lowering, or verification failure.
#[cfg(not(target_arch = "wasm32"))]
pub fn lower_hloml_spec_to_llvm_dialect_with_mode(
    unit_name: &str,
    hloml_spec: &MlirModuleSpec,
    gc_mode: GcRootLoweringMode,
    backend: &mut dyn MlirBackendPort,
) -> OlangResult<VerifiedMlirText> {
    let engine = MlirEngine::new(backend).register_olang_dialects()?;
    let hloml_opt = optimize_hloml(hloml_spec);
    let oml_raw = convert_hloml_to_oml(&hloml_opt)?;
    let oml_opt = optimize_oml(&oml_raw);
    let _verified_oml = engine.build_and_verify_module(unit_name, &oml_opt)?;
    let clean_unit = sanitize_frametable_unit(unit_name);
    convert_oml_to_llvm_verified_with_mode(&clean_unit, &oml_opt, gc_mode, &engine)
}

/// Optimizes and lowers a `hloml` [`MlirModuleSpec`] directly to an in-memory verified
/// `melior::ir::Module<'c>` inside `session` without intermediate textual MLIR round-trips.
///
/// # Arguments
/// * `unit_name` - Compilation unit label (used for `@olang_frametable_<unit>`).
/// * `hloml_spec` - High-level `hloml` [`MlirModuleSpec`].
/// * `session` - Persistent [`PersistentMlirSession`] context.
///
/// # Returns
/// Verified in-memory [`melior::ir::Module`] in the MLIR `llvm` dialect.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lowering or MLIR verification failure.
#[cfg(not(target_arch = "wasm32"))]
pub fn lower_hloml_spec_to_llvm_in_memory<'c>(
    unit_name: &str,
    hloml_spec: &MlirModuleSpec,
    session: &'c PersistentMlirSession,
) -> OlangResult<melior::ir::Module<'c>> {
    lower_hloml_spec_to_llvm_in_memory_with_mode(
        unit_name,
        hloml_spec,
        GcRootLoweringMode::StatepointStackmaps,
        session,
    )
}

/// Optimizes and lowers a `hloml` [`MlirModuleSpec`] directly to an in-memory verified
/// `melior::ir::Module<'c>` inside `session` under an explicit [`GcRootLoweringMode`].
///
/// # Arguments
/// * `unit_name` - Compilation unit label.
/// * `hloml_spec` - High-level `hloml` [`MlirModuleSpec`].
/// * `gc_mode` - Selected [`GcRootLoweringMode`].
/// * `session` - Persistent [`PersistentMlirSession`] context.
///
/// # Returns
/// Verified in-memory [`melior::ir::Module`] in the MLIR `llvm` dialect.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lowering or MLIR verification failure.
#[cfg(not(target_arch = "wasm32"))]
pub fn lower_hloml_spec_to_llvm_in_memory_with_mode<'c>(
    unit_name: &str,
    hloml_spec: &MlirModuleSpec,
    gc_mode: GcRootLoweringMode,
    session: &'c PersistentMlirSession,
) -> OlangResult<melior::ir::Module<'c>> {
    let hloml_opt = optimize_hloml(hloml_spec);
    let oml_raw = convert_hloml_to_oml(&hloml_opt)?;
    let oml_opt = optimize_oml(&oml_raw);
    let clean_unit = sanitize_frametable_unit(unit_name);
    convert_oml_to_llvm_in_memory(&clean_unit, &oml_opt, gc_mode, session)
}
