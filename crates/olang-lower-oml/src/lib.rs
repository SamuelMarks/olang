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
pub mod hloml_passes;
/// `hloml -> oml` uniform value, GC barrier, safepoint, atomic, fiber, and FFI lowering.
pub mod hloml_to_oml;
/// Canonical verified MLIR text lifter producing [`olang_mlir::builder::MlirModuleSpec`].
pub mod mlir_parser;
/// Low-level `oml` write-barrier, young-allocation, and leaf-safepoint passes.
pub mod oml_passes;
/// `oml -> llvm` dialect conversion, inline bump allocation, frametables, and tail-call preservation.
pub mod oml_to_llvm;

use olang_error::OlangResult;
use olang_mlir::{
    DialectsRegistered, MlirBackendPort, MlirEngine, VerifiedMlirText, builder::MlirModuleSpec,
};
use olang_types::{compiler::OptPassPipeline, paths::MlirSourcePath};

use crate::{
    hloml_passes::{canonicalize_hloml, optimize_hloml},
    hloml_to_oml::convert_hloml_to_oml,
    mlir_parser::parse_verified_mlir_to_spec,
    oml_passes::optimize_oml,
    oml_to_llvm::{convert_oml_to_llvm_verified, sanitize_frametable_unit},
};

/// Returns the canonical crate identifier for `olang-lower-oml`.
///
/// # Returns
/// Static crate identifier `"olang-lower-oml"`.
#[must_use]
pub const fn crate_id() -> &'static str {
    "olang-lower-oml"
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
        OptPassPipeline::FullO2Pipeline => {
            let spec = parse_verified_mlir_to_spec(unit_label, &initial_verified)?;
            let hloml_opt = optimize_hloml(&spec);
            let oml_raw = convert_hloml_to_oml(&hloml_opt)?;
            let oml_opt = optimize_oml(&oml_raw);
            let _verified_oml = engine.build_and_verify_module(unit_label, &oml_opt)?;
            let unit_stem = unit_label.strip_suffix(".mlir").unwrap_or(unit_label);
            convert_oml_to_llvm_verified(unit_stem, &oml_opt, engine)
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
pub fn lower_hloml_spec_to_llvm_dialect(
    unit_name: &str,
    hloml_spec: &MlirModuleSpec,
    backend: &mut dyn MlirBackendPort,
) -> OlangResult<VerifiedMlirText> {
    let engine = MlirEngine::new(backend).register_olang_dialects()?;
    let hloml_opt = optimize_hloml(hloml_spec);
    let oml_raw = convert_hloml_to_oml(&hloml_opt)?;
    let oml_opt = optimize_oml(&oml_raw);
    let _verified_oml = engine.build_and_verify_module(unit_name, &oml_opt)?;
    let clean_unit = sanitize_frametable_unit(unit_name);
    convert_oml_to_llvm_verified(&clean_unit, &oml_opt, &engine)
}
