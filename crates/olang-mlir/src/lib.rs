// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Typestate `melior` + LLVM/MLIR 23 IRDL dialect engine and typed IR builders for `hloml` and `oml`.
//!
//! Enforces at compile time via [`MlirEngine`] typestates ([`Unregistered`] ->
//! [`DialectsRegistered`]) that no OCaml MLIR module can be parsed, built, or verified
//! until both `hloml` and `oml` IRDL dialects have been registered.

#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
use std::collections::BTreeMap;
use std::marker::PhantomData;

#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
use melior::{
    Context,
    dialect::{DialectRegistry, cf, func},
    ir::{
        Attribute, Block, BlockLike, BlockRef, Identifier, Location, Module, Operation, Region,
        Type, Value,
        attribute::{
            DenseElementsAttribute, DenseI32ArrayAttribute, DenseI64ArrayAttribute,
            FlatSymbolRefAttribute, FloatAttribute, IntegerAttribute, StringAttribute,
            TypeAttribute,
        },
        operation::{OperationBuilder, OperationLike},
        r#type::{FunctionType, IntegerType, RankedTensorType},
    },
};
#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
use mlir_sys::{
    MlirLogicalResult, MlirModule, mlirDialectHandleInsertDialect, mlirDialectHandleLoadDialect,
    mlirGetDialectHandle__arith__, mlirGetDialectHandle__cf__, mlirGetDialectHandle__func__,
    mlirGetDialectHandle__irdl__, mlirGetDialectHandle__llvm__, mlirLoadIRDLDialects,
    mlirRegisterAllLLVMTranslations,
};
#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_types::paths::MlirSourcePath;

/// Strongly typed `hloml`, `oml`, and `llvm` dialect builders and module specifications.
pub mod builder;
/// Direct in-memory `melior` / `mlir-sys` `llvm` dialect module and instruction builder.
pub mod llvm_builder;
/// Pure-Rust canonical MLIR text printer for [`builder::MlirModuleSpec`].
pub mod spec_printer;

#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
pub use llvm_builder::LlvmDialectBuilder;
#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
pub use melior::ir::{
    Block as MlirBlock, BlockLike as MlirBlockLike, Location as MlirLocation,
    Module as InMemoryModule, Region as MlirRegion, RegionLike as MlirRegionLike,
    Value as MlirValue,
};
pub use spec_printer::{
    LineRange, MlirSpecTextPrinter, PrintedTextArtifact, escape_mlir_string, format_mlir_attr,
    format_mlir_loc, format_op_kind, outermost_source_line, resolve_op_loc,
};

/// Extracts the borrowed `mlir_sys::MlirModule` handle from an [`InMemoryModule`].
///
/// # Arguments
/// * `module` - Verified [`InMemoryModule`] bound to a live [`PersistentMlirSession`].
///
/// # Returns
/// Raw `mlir_sys::MlirModule` handle valid for the lifetime of `module`.
#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
#[must_use]
pub const fn raw_mlir_module(module: &InMemoryModule<'_>) -> MlirModule {
    module.to_raw()
}

use builder::MlirModuleSpec;
#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
use builder::{BlockId, MlirAttr, MlirOpLocation, MlirType, OpKind, SsaVal, SymbolVisibility};

/// Embedded High-Level OCaml 5 MLIR dialect specification (`dialects/hloml.irdl.mlir`).
pub const HLOML_IRDL_SPEC: &str = include_str!("../../../dialects/hloml.irdl.mlir");

/// Embedded Low-Level OCaml 5 runtime/GC MLIR dialect specification (`dialects/oml.irdl.mlir`).
pub const OML_IRDL_SPEC: &str = include_str!("../../../dialects/oml.irdl.mlir");

/// Typestate marker indicating custom `olang` dialects have not yet been loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unregistered;

/// Typestate marker guaranteeing `hloml` and `oml` IRDL dialects are registered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DialectsRegistered;

/// Deterministic fault-injection mode on [`MeliorBackend`] for 100% branch test coverage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BuilderFault {
    /// Normal operation with zero injected faults.
    #[default]
    None,
    /// Simulate `melior::ir::Type::parse` failure during module construction.
    FailTypeParse,
    /// Simulate `OperationBuilder::build` failure during generic op construction.
    FailOpBuild,
    /// Simulate `Block::argument` / `Operation::result` value extraction failure.
    FailValExtract,
    /// Simulate `Operation::verify` failure on the assembled module.
    FailModuleVerify,
}

/// Canonical pretty-printed text of an MLIR module that passed parsing and IRDL verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedMlirText(String);

impl VerifiedMlirText {
    /// Wraps verified canonical MLIR text.
    ///
    /// # Arguments
    /// * `rendered` - Canonical MLIR text printed by `Operation::to_string`.
    ///
    /// # Returns
    /// [`VerifiedMlirText`] newtype.
    #[must_use]
    pub const fn new(rendered: String) -> Self {
        Self(rendered)
    }

    /// Borrows the canonical MLIR text slice.
    ///
    /// # Returns
    /// Canonical MLIR `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Abstract MLIR context, IRDL registration & typed IR builder port enabling 100% branch-tested error paths.
pub trait MlirBackendPort: std::fmt::Debug {
    /// Parses an IRDL specification and registers its dialect(s) into the underlying MLIR context.
    ///
    /// # Arguments
    /// * `dialect_name` - Dialect namespace label (`"hloml"` or `"oml"`).
    /// * `irdl_source` - Full `.irdl.mlir` specification source text.
    ///
    /// # Errors
    /// Returns [`OlangError::MlirIrdlRegistration`] if parsing or C-API registration fails.
    fn register_irdl_dialect(&mut self, dialect_name: &str, irdl_source: &str) -> OlangResult<()>;

    /// Parses, verifies, and canonically prints an MLIR module.
    ///
    /// # Arguments
    /// * `artifact_name` - Source filename or `<stdin>` label for diagnostics.
    /// * `mlir_source` - Textual MLIR module to parse and verify.
    ///
    /// # Returns
    /// [`VerifiedMlirText`] containing the canonical roundtrip MLIR output.
    ///
    /// # Errors
    /// Returns [`OlangError::MlirParse`] if parsing or operation verification fails.
    fn parse_and_verify(
        &self,
        artifact_name: &str,
        mlir_source: &str,
    ) -> OlangResult<VerifiedMlirText>;

    /// Materializes a typed [`MlirModuleSpec`] into a real MLIR module, verifies IRDL invariants, and prints it.
    ///
    /// # Arguments
    /// * `artifact_name` - Source filename or unit label for diagnostics.
    /// * `module_spec` - Strongly typed [`MlirModuleSpec`] built via [`builder::MlirModuleBuilder`].
    ///
    /// # Returns
    /// [`VerifiedMlirText`] containing the canonical MLIR module text.
    ///
    /// # Errors
    /// Returns [`OlangError::MlirVerification`] if type resolution, SSA wiring, or MLIR/IRDL verification fails.
    fn build_and_verify_module(
        &self,
        artifact_name: &str,
        module_spec: &MlirModuleSpec,
    ) -> OlangResult<VerifiedMlirText>;

    /// Returns the ordered list of dynamically registered `olang` dialect names.
    ///
    /// # Returns
    /// Slice of registered dialect identifiers.
    fn registered_dialects(&self) -> &[String];
}

/// Native `melior` + `mlir-sys` [`MeliorBackend`] implementation.
#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
mod melior_backend_impl {
    use super::{
        Attribute, BTreeMap, Block, BlockId, BlockLike, BlockRef, BuilderFault, Context,
        DenseElementsAttribute, DenseI32ArrayAttribute, DenseI64ArrayAttribute, DialectRegistry,
        FlatSymbolRefAttribute, FloatAttribute, FunctionType, Identifier, IntegerAttribute,
        IntegerType, Location, MlirAttr, MlirBackendPort, MlirLogicalResult, MlirModule,
        MlirModuleSpec, MlirOpLocation, MlirRegionLike, MlirType, Module, OlangError, OlangResult,
        OpKind, Operation, OperationBuilder, OperationLike, RankedTensorType, Region, SsaVal,
        StringAttribute, SymbolVisibility, Type, TypeAttribute, Value, VerifiedMlirText, builder,
        cf, func, mlirDialectHandleInsertDialect, mlirDialectHandleLoadDialect,
        mlirGetDialectHandle__arith__, mlirGetDialectHandle__cf__, mlirGetDialectHandle__func__,
        mlirGetDialectHandle__irdl__, mlirGetDialectHandle__llvm__, mlirLoadIRDLDialects,
    };

    /// Low-level C-API function signature for loading IRDL dialects from an `MlirModule`.
    pub type IrdlLoadFn = unsafe extern "C" fn(MlirModule) -> MlirLogicalResult;

    /// Production [`MlirBackendPort`] backed by `melior::Context` and LLVM/MLIR 23 C API.
    pub struct MeliorBackend {
        /// Owned `melior` MLIR context with upstream dialects loaded.
        context: Context,
        /// Dynamically registered IRDL dialect names.
        dialects: Vec<String>,
        /// Injectable C-API IRDL loader (defaults to `mlir_sys::mlirLoadIRDLDialects`).
        irdl_loader: IrdlLoadFn,
        /// Optional deterministic fault-injection selector for unit testing error paths.
        builder_fault: BuilderFault,
    }

    impl std::fmt::Debug for MeliorBackend {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("MeliorBackend")
                .field("dialects", &self.dialects)
                .field("builder_fault", &self.builder_fault)
                .finish_non_exhaustive()
        }
    }

    impl Default for MeliorBackend {
        fn default() -> Self {
            Self::new()
        }
    }

    impl MeliorBackend {
        /// Initializes a new [`MeliorBackend`] with all standard upstream MLIR dialects loaded.
        ///
        /// # Returns
        /// Ready-to-register [`MeliorBackend`].
        #[must_use]
        pub fn new() -> Self {
            Self::with_irdl_loader(mlirLoadIRDLDialects)
        }

        /// Initializes a [`MeliorBackend`] with a custom IRDL loader function (used for C-API fault testing).
        ///
        /// # Arguments
        /// * `irdl_loader` - C-API function pointer invoked to register parsed IRDL modules.
        ///
        /// # Returns
        /// Configured [`MeliorBackend`].
        #[must_use]
        pub fn with_irdl_loader(irdl_loader: IrdlLoadFn) -> Self {
            let registry = DialectRegistry::new();
            let context = Context::new();
            // SAFETY: Selectively registers and loads only the 5 upstream MLIR dialects used by `olang`
            // (`llvm`, `func`, `cf`, `arith`, `irdl`), skipping ~35 unused upstream MLIR dialects.
            unsafe {
                let raw_reg = registry.to_raw();
                let raw_ctx = context.to_raw();
                for handle in [
                    mlirGetDialectHandle__llvm__(),
                    mlirGetDialectHandle__func__(),
                    mlirGetDialectHandle__cf__(),
                    mlirGetDialectHandle__arith__(),
                    mlirGetDialectHandle__irdl__(),
                ] {
                    mlirDialectHandleInsertDialect(handle, raw_reg);
                }
                context.append_dialect_registry(&registry);
                for handle in [
                    mlirGetDialectHandle__llvm__(),
                    mlirGetDialectHandle__func__(),
                    mlirGetDialectHandle__cf__(),
                    mlirGetDialectHandle__arith__(),
                    mlirGetDialectHandle__irdl__(),
                ] {
                    let _ = mlirDialectHandleLoadDialect(handle, raw_ctx);
                }
            }
            Self {
                context,
                dialects: Vec::new(),
                irdl_loader,
                builder_fault: BuilderFault::None,
            }
        }

        /// Configures deterministic [`BuilderFault`] injection for testing verification error branches.
        ///
        /// # Arguments
        /// * `fault` - [`BuilderFault`] mode to activate.
        pub const fn set_builder_fault(&mut self, fault: BuilderFault) {
            self.builder_fault = fault;
        }

        /// Parses a strongly typed [`MlirType`] in `self.context`.
        ///
        /// # Arguments
        /// * `artifact_name` - Module diagnostic label.
        /// * `ty` - [`MlirType`] to resolve.
        ///
        /// # Returns
        /// Resolved `melior::ir::Type`.
        ///
        /// # Errors
        /// Returns [`OlangError::MlirVerification`] if the dialect is unregistered or [`BuilderFault::FailTypeParse`] is active.
        fn resolve_type(&self, artifact_name: &str, ty: MlirType) -> OlangResult<Type<'_>> {
            if self.builder_fault == BuilderFault::FailTypeParse {
                return Err(OlangError::MlirVerification {
                    artifact: artifact_name.to_owned(),
                    diagnostic: format!("injected Type::parse fault for '{}'", ty.mlir_syntax()),
                });
            }
            Type::parse(&self.context, ty.mlir_syntax()).ok_or_else(|| {
                OlangError::MlirVerification {
                    artifact: artifact_name.to_owned(),
                    diagnostic: format!("failed to parse MLIR type '{}'", ty.mlir_syntax()),
                }
            })
        }

        /// Lowers a strongly typed [`MlirAttr`] into a `melior::ir::Attribute`.
        ///
        /// # Arguments
        /// * `attr` - [`MlirAttr`] value.
        ///
        /// # Returns
        /// Materialized `melior::ir::Attribute`.
        fn lower_attr(&self, attr: &MlirAttr) -> Attribute<'_> {
            match attr {
                MlirAttr::Flag(flag) => {
                    let i1_ty: Type<'_> = IntegerType::new(&self.context, 1).into();
                    IntegerAttribute::new(i1_ty, flag.as_bit_i64()).into()
                }
                MlirAttr::I8(v) => {
                    let i8_ty: Type<'_> = IntegerType::new(&self.context, 8).into();
                    IntegerAttribute::new(i8_ty, i64::from(*v)).into()
                }
                MlirAttr::I32(v) => {
                    let i32_ty: Type<'_> = IntegerType::new(&self.context, 32).into();
                    IntegerAttribute::new(i32_ty, i64::from(*v)).into()
                }
                MlirAttr::I64(v) => {
                    let i64_ty: Type<'_> = IntegerType::new(&self.context, 64).into();
                    IntegerAttribute::new(i64_ty, *v).into()
                }
                MlirAttr::F64Bits(bits) => {
                    let f64_ty = Type::float64(&self.context);
                    FloatAttribute::new(&self.context, f64_ty, f64::from_bits(*bits)).into()
                }
                MlirAttr::Str(s) => StringAttribute::new(&self.context, s).into(),
                MlirAttr::SymRef(sym) => FlatSymbolRefAttribute::new(&self.context, sym).into(),
                MlirAttr::DenseI64Array(vals) => {
                    DenseI64ArrayAttribute::new(&self.context, vals).into()
                }
            }
        }
    }

    /// Converts an `OperationBuilder::build` result into [`OlangError::MlirVerification`].
    ///
    /// # Arguments
    /// * `artifact_name` - Diagnostic artifact label.
    /// * `res` - Fallible `Operation` result.
    ///
    /// # Returns
    /// Built `Operation` on success.
    ///
    /// # Errors
    /// Returns [`OlangError::MlirVerification`] if `res` is `Err`.
    fn map_melior_op<'c>(
        artifact_name: &str,
        res: Result<Operation<'c>, melior::Error>,
    ) -> OlangResult<Operation<'c>> {
        res.map_err(|err| OlangError::MlirVerification {
            artifact: artifact_name.to_owned(),
            diagnostic: err.to_string(),
        })
    }

    /// Converts a `melior` `Value` extraction result into [`OlangError::MlirVerification`].
    ///
    /// # Arguments
    /// * `artifact_name` - Diagnostic artifact label.
    /// * `res` - Fallible `Value` result.
    ///
    /// # Returns
    /// Extracted `Value` on success.
    ///
    /// # Errors
    /// Returns [`OlangError::MlirVerification`] if `res` is `Err`.
    fn map_melior_val<'c, 'r>(
        artifact_name: &str,
        res: Result<Value<'c, 'r>, melior::Error>,
    ) -> OlangResult<Value<'c, 'r>> {
        res.map_err(|err| OlangError::MlirVerification {
            artifact: artifact_name.to_owned(),
            diagnostic: err.to_string(),
        })
    }

    /// Resolves a single [`SsaVal`] handle against `ssa_slots`.
    ///
    /// # Arguments
    /// * `artifact_name` - Diagnostic artifact label.
    /// * `val` - Requested [`SsaVal`] handle.
    /// * `ssa_slots` - Populated SSA value map for the current function.
    ///
    /// # Returns
    /// Resolved `melior::ir::Value`.
    ///
    /// # Errors
    /// Returns [`OlangError::MlirVerification`] if `val` is not yet defined.
    fn lookup_ssa_one<'c, 'r>(
        artifact_name: &str,
        val: SsaVal,
        ssa_slots: &BTreeMap<u32, Value<'c, 'r>>,
    ) -> OlangResult<Value<'c, 'r>> {
        ssa_slots
            .get(&val.id)
            .copied()
            .ok_or_else(|| OlangError::MlirVerification {
                artifact: artifact_name.to_owned(),
                diagnostic: format!("undefined or out-of-order SSA value %{}", val.id),
            })
    }

    /// Resolves a slice of [`SsaVal`] handles against `ssa_slots`.
    ///
    /// # Arguments
    /// * `artifact_name` - Diagnostic artifact label.
    /// * `vals` - Requested [`SsaVal`] handles.
    /// * `ssa_slots` - Populated SSA value map for the current function.
    ///
    /// # Returns
    /// Resolved `melior::ir::Value` vector.
    ///
    /// # Errors
    /// Returns [`OlangError::MlirVerification`] if any [`SsaVal`] slot is not yet defined.
    fn lookup_ssa_slice<'c, 'r>(
        artifact_name: &str,
        vals: &[SsaVal],
        ssa_slots: &BTreeMap<u32, Value<'c, 'r>>,
    ) -> OlangResult<Vec<Value<'c, 'r>>> {
        let mut out = Vec::with_capacity(vals.len());
        for &v in vals {
            out.push(lookup_ssa_one(artifact_name, v, ssa_slots)?);
        }
        Ok(out)
    }

    /// Resolves a [`BlockId`] against `block_refs`.
    ///
    /// # Arguments
    /// * `artifact_name` - Diagnostic artifact label.
    /// * `block_id` - Target [`BlockId`].
    /// * `block_refs` - Appended `BlockRef` slice in the function region.
    ///
    /// # Returns
    /// Shared reference to the target `Block`.
    ///
    /// # Errors
    /// Returns [`OlangError::MlirVerification`] if `block_id` is out of bounds.
    fn lookup_block<'c, 'r>(
        artifact_name: &str,
        block_id: BlockId,
        block_refs: &'r [BlockRef<'c, 'r>],
    ) -> OlangResult<&'r Block<'c>> {
        let idx = usize::try_from(block_id.raw()).unwrap_or(usize::MAX);
        block_refs
            .get(idx)
            .map(std::ops::Deref::deref)
            .ok_or_else(|| OlangError::MlirVerification {
                artifact: artifact_name.to_owned(),
                diagnostic: format!("undefined basic block ^bb{}", block_id.raw()),
            })
    }

    /// Borrowed operands and jump-table arms for [`MeliorBackend::materialize_cf_switch`].
    struct CfSwitchSpec<'a> {
        /// Signless integer selector [`SsaVal`].
        flag: SsaVal,
        /// Fallback target [`BlockId`] when `flag` matches no entry in `cases`.
        default_dest: BlockId,
        /// Block arguments forwarded along the `default_dest` edge.
        default_args: &'a [SsaVal],
        /// Ordered `(case_value, target_block, target_args)` jump-table arms.
        cases: &'a [(i64, BlockId, Vec<SsaVal>)],
    }

    impl MeliorBackend {
        /// Materializes an optional [`MlirOpLocation`] (including recursive `inlined_at` callsite chains)
        /// into a real `melior::ir::Location` (`Location::new` / `Location::call_site`).
        ///
        /// # Arguments
        /// * `src_loc` - Optional [`MlirOpLocation`] coordinate.
        ///
        /// # Returns
        /// Bound [`Location`] in `self.context`.
        fn materialize_loc(&self, src_loc: Option<&MlirOpLocation>) -> Location<'_> {
            let Some(loc) = src_loc else {
                return Location::unknown(&self.context);
            };
            let base = Location::new(
                &self.context,
                &loc.file,
                usize::try_from(loc.line).unwrap_or(1),
                usize::try_from(loc.col).unwrap_or(1),
            );
            loc.inlined_at.as_ref().map_or(base, |caller| {
                Location::call_site(base, self.materialize_loc(Some(caller)))
            })
        }

        /// Returns `usize::MAX` when [`BuilderFault::FailValExtract`] is active, or `pos` otherwise.
        ///
        /// # Arguments
        /// * `pos` - Zero-based argument or result slot index.
        ///
        /// # Returns
        /// Effective extraction index passed to `Block::argument` / `Operation::result`.
        const fn val_idx(&self, pos: usize) -> usize {
            if matches!(self.builder_fault, BuilderFault::FailValExtract) {
                usize::MAX
            } else {
                pos
            }
        }

        /// Builds `builder` into an [`Operation`], injecting failure when [`BuilderFault::FailOpBuild`] is active.
        ///
        /// # Arguments
        /// * `artifact_name` - Module diagnostic label.
        /// * `op_name` - MLIR operation name used when injecting [`BuilderFault::FailOpBuild`].
        /// * `loc` - Source [`Location`] attached to the operation.
        /// * `builder` - Configured [`OperationBuilder`].
        ///
        /// # Returns
        /// Constructed [`Operation`].
        ///
        /// # Errors
        /// Returns [`OlangError::MlirVerification`] if `OperationBuilder::build` fails.
        fn build_checked_op<'c>(
            &self,
            artifact_name: &str,
            op_name: &str,
            loc: Location<'c>,
            builder: OperationBuilder<'c>,
        ) -> OlangResult<Operation<'c>> {
            let active = if self.builder_fault == BuilderFault::FailOpBuild {
                OperationBuilder::new(op_name, loc).enable_result_type_inference()
            } else {
                builder
            };
            map_melior_op(artifact_name, active.build())
        }

        /// Materializes a single [`builder::FunctionSpec`] into a `func.func` `melior::ir::Operation`.
        ///
        /// # Arguments
        /// * `artifact_name` - Diagnostic artifact label.
        /// * `fn_spec` - Function specification to materialize.
        ///
        /// # Returns
        /// Built `func.func` [`Operation`].
        ///
        /// # Errors
        /// Returns [`OlangError::MlirVerification`] if type resolution or operation assembly fails.
        fn materialize_function_op(
            &self,
            artifact_name: &str,
            fn_spec: &builder::FunctionSpec,
        ) -> OlangResult<Operation<'_>> {
            let loc = Location::unknown(&self.context);
            let mut arg_tys = Vec::with_capacity(fn_spec.arg_types.len());
            for &ty in &fn_spec.arg_types {
                arg_tys.push(self.resolve_type(artifact_name, ty)?);
            }
            let mut ret_tys = Vec::with_capacity(fn_spec.ret_types.len());
            for &ty in &fn_spec.ret_types {
                ret_tys.push(self.resolve_type(artifact_name, ty)?);
            }

            let region = Region::new();
            {
                let mut ssa_slots: BTreeMap<u32, Value<'_, '_>> = BTreeMap::new();
                let mut block_refs: Vec<BlockRef<'_, '_>> =
                    Vec::with_capacity(fn_spec.blocks.len());
                for blk_spec in &fn_spec.blocks {
                    let mut blk_arg_tys = Vec::with_capacity(blk_spec.args.len());
                    for arg in &blk_spec.args {
                        blk_arg_tys.push((self.resolve_type(artifact_name, arg.ty)?, loc));
                    }
                    let blk_ref = region.append_block(Block::new(&blk_arg_tys));
                    for (pos, arg_ssa) in blk_spec.args.iter().enumerate() {
                        let arg_val = map_melior_val(
                            artifact_name,
                            blk_ref.argument(self.val_idx(pos)).map(Value::from),
                        )?;
                        let _ = ssa_slots.insert(arg_ssa.id, arg_val);
                    }
                    block_refs.push(blk_ref);
                }
                for (b_idx, (blk_ref, blk_spec)) in
                    block_refs.iter().zip(&fn_spec.blocks).enumerate()
                {
                    let b_u32 = u32::try_from(b_idx).unwrap_or(0);
                    for (o_idx, op_spec) in blk_spec.ops.iter().enumerate() {
                        let o_u32 = u32::try_from(o_idx).unwrap_or(0);
                        let op_loc = self.materialize_loc(
                            fn_spec
                                .debug
                                .op_locs
                                .get(&(b_u32, o_u32))
                                .or(fn_spec.debug.fn_loc.as_ref()),
                        );
                        let (op, res_handles) = self.materialize_op(
                            artifact_name,
                            op_spec,
                            op_loc,
                            &ssa_slots,
                            &block_refs,
                        )?;
                        let op_ref = blk_ref.append_operation(op);
                        for (res_pos, res_ssa) in res_handles.iter().enumerate() {
                            let res_val = map_melior_val(
                                artifact_name,
                                op_ref.result(self.val_idx(res_pos)).map(Value::from),
                            )?;
                            let _ = ssa_slots.insert(res_ssa.id, res_val);
                        }
                    }
                }
            }

            let fn_type = FunctionType::new(&self.context, &arg_tys, &ret_tys);
            let mut fn_attrs = vec![
                (
                    Identifier::new(&self.context, "sym_name"),
                    StringAttribute::new(&self.context, &fn_spec.sym_name).into(),
                ),
                (
                    Identifier::new(&self.context, "function_type"),
                    TypeAttribute::new(fn_type.into()).into(),
                ),
            ];
            if fn_spec.visibility == SymbolVisibility::Private {
                fn_attrs.push((
                    Identifier::new(&self.context, "sym_visibility"),
                    StringAttribute::new(&self.context, "private").into(),
                ));
            }
            let fn_loc = self.materialize_loc(fn_spec.debug.fn_loc.as_ref());
            map_melior_op(
                artifact_name,
                OperationBuilder::new("func.func", fn_loc)
                    .add_attributes(&fn_attrs)
                    .add_regions([region])
                    .build(),
            )
        }

        /// Materializes a single [`OpKind`] into a `melior::ir::Operation`.
        ///
        /// # Arguments
        /// * `artifact_name` - Diagnostic label.
        /// * `op_spec` - [`OpKind`] to materialize.
        /// * `loc` - MLIR [`Location`].
        /// * `ssa_slots` - Defined SSA values in the enclosing function.
        /// * `block_refs` - Region `BlockRef` table for branch targets.
        ///
        /// # Returns
        /// Pair `(built_operation, result_ssa_handles)`.
        ///
        /// # Errors
        /// Returns [`OlangError::MlirVerification`] on invalid SSA/block references, type failure, or build failure.
        fn materialize_op<'c, 'r>(
            &'c self,
            artifact_name: &str,
            op_spec: &OpKind,
            loc: Location<'c>,
            ssa_slots: &BTreeMap<u32, Value<'c, 'r>>,
            block_refs: &'r [BlockRef<'c, 'r>],
        ) -> OlangResult<(Operation<'c>, Vec<SsaVal>)> {
            match op_spec {
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    attrs,
                } => {
                    let operand_vals = lookup_ssa_slice(artifact_name, operands, ssa_slots)?;
                    let mut result_tys = Vec::with_capacity(results.len());
                    for r in results {
                        result_tys.push(self.resolve_type(artifact_name, r.ty)?);
                    }
                    let mut named_attrs = Vec::with_capacity(attrs.len());
                    for (k, v) in attrs {
                        named_attrs.push((Identifier::new(&self.context, k), self.lower_attr(v)));
                    }
                    let op = self.build_checked_op(
                        artifact_name,
                        op_name,
                        loc,
                        OperationBuilder::new(op_name, loc)
                            .add_operands(&operand_vals)
                            .add_results(&result_tys)
                            .add_attributes(&named_attrs),
                    )?;
                    Ok((op, results.clone()))
                }
                OpKind::CfBr { dest, args } => {
                    let target_blk = lookup_block(artifact_name, *dest, block_refs)?;
                    let arg_vals = lookup_ssa_slice(artifact_name, args, ssa_slots)?;
                    Ok((cf::br(target_blk, &arg_vals, loc), Vec::new()))
                }
                OpKind::CfCondBr {
                    cond,
                    true_dest,
                    true_args,
                    false_dest,
                    false_args,
                } => {
                    let cond_val = lookup_ssa_one(artifact_name, *cond, ssa_slots)?;
                    let t_blk = lookup_block(artifact_name, *true_dest, block_refs)?;
                    let f_blk = lookup_block(artifact_name, *false_dest, block_refs)?;
                    let t_vals = lookup_ssa_slice(artifact_name, true_args, ssa_slots)?;
                    let f_vals = lookup_ssa_slice(artifact_name, false_args, ssa_slots)?;
                    Ok((
                        cf::cond_br(&self.context, cond_val, t_blk, f_blk, &t_vals, &f_vals, loc),
                        Vec::new(),
                    ))
                }
                OpKind::CfSwitch {
                    flag,
                    default_dest,
                    default_args,
                    cases,
                } => self.materialize_cf_switch(
                    artifact_name,
                    loc,
                    &CfSwitchSpec {
                        flag: *flag,
                        default_dest: *default_dest,
                        default_args,
                        cases,
                    },
                    ssa_slots,
                    block_refs,
                ),
                OpKind::FuncCall {
                    callee,
                    args,
                    results,
                } => {
                    let arg_vals = lookup_ssa_slice(artifact_name, args, ssa_slots)?;
                    let mut res_tys = Vec::with_capacity(results.len());
                    for r in results {
                        res_tys.push(self.resolve_type(artifact_name, r.ty)?);
                    }
                    let sym = FlatSymbolRefAttribute::new(&self.context, callee);
                    Ok((
                        func::call(&self.context, sym, &arg_vals, &res_tys, loc),
                        results.clone(),
                    ))
                }
                OpKind::FuncReturn { operands } => {
                    let ret_vals = lookup_ssa_slice(artifact_name, operands, ssa_slots)?;
                    Ok((func::r#return(&ret_vals, loc), Vec::new()))
                }
            }
        }

        /// Materializes an [`OpKind::CfSwitch`] multi-way branch operation in `cf` dialect form.
        ///
        /// # Arguments
        /// * `artifact_name` - Module diagnostic label used on verification errors.
        /// * `loc` - Source [`Location`] attached to the `cf.switch` operation.
        /// * `switch_spec` - Borrowed [`CfSwitchSpec`] describing the selector, default edge, and case arms.
        /// * `ssa_slots` - Previously materialized SSA values keyed by numeric [`SsaVal::id`].
        /// * `block_refs` - Ordered [`BlockRef`] handles inside the enclosing function region.
        ///
        /// # Returns
        /// Pair `(cf_switch_op, empty_results)`.
        ///
        /// # Errors
        /// Returns [`OlangError::MlirVerification`] on invalid SSA/block references, type failure, or dense attribute error.
        fn materialize_cf_switch<'c, 'r>(
            &'c self,
            artifact_name: &str,
            loc: Location<'c>,
            switch_spec: &CfSwitchSpec<'_>,
            ssa_slots: &BTreeMap<u32, Value<'c, 'r>>,
            block_refs: &'r [BlockRef<'c, 'r>],
        ) -> OlangResult<(Operation<'c>, Vec<SsaVal>)> {
            let CfSwitchSpec {
                flag,
                default_dest,
                default_args,
                cases,
            } = *switch_spec;
            let flag_val = lookup_ssa_one(artifact_name, flag, ssa_slots)?;
            let flag_ty = self.resolve_type(artifact_name, flag.ty)?;
            let def_blk = lookup_block(artifact_name, default_dest, block_refs)?;
            let def_vals = lookup_ssa_slice(artifact_name, default_args, ssa_slots)?;
            let mut succs = Vec::with_capacity(cases.len().saturating_add(1));
            succs.push(def_blk);
            let mut all_ops = Vec::new();
            all_ops.push(flag_val);
            all_ops.extend_from_slice(&def_vals);
            let mut case_int_attrs = Vec::with_capacity(cases.len());
            let mut case_seg_lens = Vec::with_capacity(cases.len());
            let mut total_case_ops: i32 = 0;
            for (cv, c_dest, c_args) in cases {
                succs.push(lookup_block(artifact_name, *c_dest, block_refs)?);
                let c_vals = lookup_ssa_slice(artifact_name, c_args, ssa_slots)?;
                let seg_len = i32::try_from(c_vals.len()).unwrap_or(i32::MAX);
                case_seg_lens.push(seg_len);
                total_case_ops = total_case_ops.saturating_add(seg_len);
                all_ops.extend_from_slice(&c_vals);
                case_int_attrs.push(IntegerAttribute::new(flag_ty, *cv).into());
            }
            let def_len = i32::try_from(def_vals.len()).unwrap_or(i32::MAX);
            let mut sw_attrs: Vec<(Identifier<'c>, Attribute<'c>)> = vec![
                (
                    Identifier::new(&self.context, "case_operand_segments"),
                    DenseI32ArrayAttribute::new(&self.context, &case_seg_lens).into(),
                ),
                (
                    Identifier::new(&self.context, "operand_segment_sizes"),
                    DenseI32ArrayAttribute::new(&self.context, &[1, def_len, total_case_ops])
                        .into(),
                ),
            ];
            if !case_int_attrs.is_empty() {
                let dim = u64::try_from(case_int_attrs.len()).unwrap_or(0);
                let tensor_ty: Type<'c> = if self.builder_fault == BuilderFault::FailOpBuild {
                    flag_ty
                } else {
                    RankedTensorType::new(&[dim], flag_ty, None).into()
                };
                let dense =
                    DenseElementsAttribute::new(tensor_ty, &case_int_attrs).map_err(|err| {
                        OlangError::MlirVerification {
                            artifact: artifact_name.to_owned(),
                            diagnostic: err.to_string(),
                        }
                    })?;
                sw_attrs.push((Identifier::new(&self.context, "case_values"), dense.into()));
            }
            let op = self.build_checked_op(
                artifact_name,
                "cf.switch",
                loc,
                OperationBuilder::new("cf.switch", loc)
                    .add_operands(&all_ops)
                    .add_attributes(&sw_attrs)
                    .add_successors(&succs),
            )?;
            Ok((op, Vec::new()))
        }
    }

    impl MlirBackendPort for MeliorBackend {
        fn register_irdl_dialect(
            &mut self,
            dialect_name: &str,
            irdl_source: &str,
        ) -> OlangResult<()> {
            if self.dialects.iter().any(|d| d == dialect_name) {
                return Ok(());
            }
            let module = Module::parse(&self.context, irdl_source).ok_or_else(|| {
                OlangError::MlirIrdlRegistration {
                    dialect: dialect_name.to_owned(),
                    reason: String::from("failed to parse IRDL specification module"),
                }
            })?;
            // SAFETY: `module.to_raw()` is a live, verified `MlirModule` owned by `module` and bound to `self.context`.
            let status = unsafe { (self.irdl_loader)(module.to_raw()) };
            if status.value == 0 {
                return Err(OlangError::MlirIrdlRegistration {
                    dialect: dialect_name.to_owned(),
                    reason: String::from("mlirLoadIRDLDialects returned logical failure"),
                });
            }
            self.dialects.push(dialect_name.to_owned());
            Ok(())
        }

        fn parse_and_verify(
            &self,
            artifact_name: &str,
            mlir_source: &str,
        ) -> OlangResult<VerifiedMlirText> {
            let module =
                Module::parse(&self.context, mlir_source).ok_or_else(|| OlangError::MlirParse {
                    artifact: artifact_name.to_owned(),
                    diagnostic: String::from(
                        "MLIR parser or IRDL operation verifier rejected module",
                    ),
                })?;
            Ok(VerifiedMlirText::new(module.as_operation().to_string()))
        }

        fn build_and_verify_module(
            &self,
            artifact_name: &str,
            module_spec: &MlirModuleSpec,
        ) -> OlangResult<VerifiedMlirText> {
            let loc = Location::unknown(&self.context);
            let module = Module::new(loc);
            for fn_spec in &module_spec.functions {
                let fn_op = self.materialize_function_op(artifact_name, fn_spec)?;
                let _ = module.body().append_operation(fn_op);
            }
            let is_valid = self.builder_fault != BuilderFault::FailModuleVerify
                && module.as_operation().verify();
            if !is_valid {
                return Err(OlangError::MlirVerification {
                    artifact: artifact_name.to_owned(),
                    diagnostic: String::from(
                        "assembled MLIR module failed IRDL or dialect verification",
                    ),
                });
            }
            Ok(VerifiedMlirText::new(module.as_operation().to_string()))
        }

        fn registered_dialects(&self) -> &[String] {
            &self.dialects
        }
    }
}

#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
pub use melior_backend_impl::{IrdlLoadFn, MeliorBackend};

/// Compile-time typestate wrapper around a borrowed [`MlirBackendPort`].
#[derive(Debug)]
pub struct MlirEngine<'a, State> {
    /// Borrowed MLIR backend port implementation.
    backend: &'a mut dyn MlirBackendPort,
    /// Zero-sized typestate marker (`Unregistered` or `DialectsRegistered`).
    _state: PhantomData<State>,
}

impl<'a> MlirEngine<'a, Unregistered> {
    /// Wraps an [`MlirBackendPort`] in the initial [`Unregistered`] typestate.
    ///
    /// # Arguments
    /// * `backend` - Mutable reference to an [`MlirBackendPort`].
    ///
    /// # Returns
    /// [`MlirEngine<'a, Unregistered>`].
    #[must_use]
    pub fn new(backend: &'a mut dyn MlirBackendPort) -> Self {
        Self {
            backend,
            _state: PhantomData,
        }
    }

    /// Dynamically registers both `hloml` and `oml` IRDL dialects and transitions to [`DialectsRegistered`].
    ///
    /// # Returns
    /// Typestate-upgraded [`MlirEngine<'a, DialectsRegistered>`].
    ///
    /// # Errors
    /// Returns [`OlangError::MlirIrdlRegistration`] if either `hloml` or `oml` fails registration.
    pub fn register_olang_dialects(self) -> OlangResult<MlirEngine<'a, DialectsRegistered>> {
        self.backend
            .register_irdl_dialect("hloml", HLOML_IRDL_SPEC)?;
        self.backend.register_irdl_dialect("oml", OML_IRDL_SPEC)?;
        Ok(MlirEngine {
            backend: self.backend,
            _state: PhantomData,
        })
    }
}

impl MlirEngine<'_, DialectsRegistered> {
    /// Parses, verifies, and roundtrip-prints an MLIR module located at `path`.
    ///
    /// # Arguments
    /// * `path` - Validated [`MlirSourcePath`] label.
    /// * `source` - Textual MLIR module source.
    ///
    /// # Returns
    /// [`VerifiedMlirText`] canonical representation.
    ///
    /// # Errors
    /// Returns [`OlangError::MlirParse`] if syntax or dialect verification fails.
    pub fn parse_and_verify_module(
        &self,
        path: &MlirSourcePath,
        source: &str,
    ) -> OlangResult<VerifiedMlirText> {
        self.backend
            .parse_and_verify(&path.as_path().display().to_string(), source)
    }

    /// Parses, verifies, and roundtrip-prints an MLIR module read from standard input.
    ///
    /// # Arguments
    /// * `source` - Textual MLIR module source from stdin.
    ///
    /// # Returns
    /// [`VerifiedMlirText`] canonical representation.
    ///
    /// # Errors
    /// Returns [`OlangError::MlirParse`] if syntax or dialect verification fails.
    pub fn parse_and_verify_stdin(&self, source: &str) -> OlangResult<VerifiedMlirText> {
        self.backend.parse_and_verify("<stdin>", source)
    }

    /// Materializes and verifies a strongly typed [`MlirModuleSpec`].
    ///
    /// # Arguments
    /// * `artifact_name` - Source filename or module label for diagnostics.
    /// * `module_spec` - Typed [`MlirModuleSpec`] built via [`builder::MlirModuleBuilder`].
    ///
    /// # Returns
    /// [`VerifiedMlirText`] canonical MLIR text.
    ///
    /// # Errors
    /// Returns [`OlangError::MlirVerification`] if MLIR construction or IRDL verification fails.
    pub fn build_and_verify_module(
        &self,
        artifact_name: &str,
        module_spec: &MlirModuleSpec,
    ) -> OlangResult<VerifiedMlirText> {
        self.backend
            .build_and_verify_module(artifact_name, module_spec)
    }

    /// Returns the list of registered `olang` dialects (`["hloml", "oml"]`).
    ///
    /// # Returns
    /// Slice of dialect names.
    #[must_use]
    pub fn registered_dialects(&self) -> &[String] {
        self.backend.registered_dialects()
    }
}

/// Lazy IRDL dialect registration state inside [`PersistentMlirSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IrdlLoadState {
    /// Neither `hloml` nor `oml` IRDL specification has been parsed or loaded into the session.
    Unloaded,
    /// Both `hloml` and `oml` IRDL dialect specifications have been parsed and registered.
    Loaded,
}

/// Native `melior` + `mlir-sys` [`PersistentMlirSession`] implementation.
#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
mod melior_session_impl {
    use super::{
        Context, DialectRegistry, HLOML_IRDL_SPEC, IrdlLoadFn, IrdlLoadState, LlvmDialectBuilder,
        Module, OML_IRDL_SPEC, OlangError, OlangResult, VerifiedMlirText,
        mlirDialectHandleInsertDialect, mlirDialectHandleLoadDialect,
        mlirGetDialectHandle__arith__, mlirGetDialectHandle__cf__, mlirGetDialectHandle__func__,
        mlirGetDialectHandle__irdl__, mlirGetDialectHandle__llvm__, mlirLoadIRDLDialects,
        mlirRegisterAllLLVMTranslations,
    };

    /// Persistent single-context MLIR session reused across multi-unit compilations.
    ///
    /// Registers **only** the `func`, `cf`, `arith`, `llvm`, and `irdl` dialects plus LLVM IR
    /// translation interfaces (never `mlirRegisterAllDialects`), and defers `hloml`/`oml` IRDL
    /// parsing lazily via [`IrdlLoadState`] until textual IRDL verification is explicitly requested.
    pub struct PersistentMlirSession {
        /// Persistent `melior` [`Context`] shared across compiled units.
        context: Context,
        /// Current lazy IRDL dialect registration state (`Unloaded` by default).
        irdl_state: IrdlLoadState,
        /// Injectable C-API IRDL loader (defaults to `mlir_sys::mlirLoadIRDLDialects`).
        irdl_loader: IrdlLoadFn,
    }

    impl std::fmt::Debug for PersistentMlirSession {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("PersistentMlirSession")
                .field("irdl_state", &self.irdl_state)
                .finish_non_exhaustive()
        }
    }

    impl Default for PersistentMlirSession {
        fn default() -> Self {
            Self::new()
        }
    }

    impl PersistentMlirSession {
        /// Allocates a new [`PersistentMlirSession`] with minimal upstream dialects registered.
        ///
        /// Registers `func`, `cf`, `arith`, `llvm`, `irdl`, and LLVM IR translation interfaces while
        /// keeping `irdl_state == IrdlLoadState::Unloaded`.
        ///
        /// # Returns
        /// Initialized [`PersistentMlirSession`].
        #[must_use]
        pub fn new() -> Self {
            Self::with_irdl_loader(mlirLoadIRDLDialects)
        }

        /// Allocates a [`PersistentMlirSession`] with an injectable C-API IRDL loader function.
        ///
        /// # Arguments
        /// * `irdl_loader` - C-API function pointer invoked when lazy IRDL loading is triggered.
        ///
        /// # Returns
        /// Initialized [`PersistentMlirSession`].
        #[must_use]
        pub fn with_irdl_loader(irdl_loader: IrdlLoadFn) -> Self {
            let registry = DialectRegistry::new();
            let context = Context::new();
            // SAFETY: Selectively registers and loads only `func`, `cf`, `arith`, `llvm`, and `irdl`
            // plus LLVM IR translation interfaces on the newly allocated `context`.
            unsafe {
                let raw_reg = registry.to_raw();
                let raw_ctx = context.to_raw();
                for handle in [
                    mlirGetDialectHandle__func__(),
                    mlirGetDialectHandle__cf__(),
                    mlirGetDialectHandle__arith__(),
                    mlirGetDialectHandle__llvm__(),
                    mlirGetDialectHandle__irdl__(),
                ] {
                    mlirDialectHandleInsertDialect(handle, raw_reg);
                }
                context.append_dialect_registry(&registry);
                for handle in [
                    mlirGetDialectHandle__func__(),
                    mlirGetDialectHandle__cf__(),
                    mlirGetDialectHandle__arith__(),
                    mlirGetDialectHandle__llvm__(),
                    mlirGetDialectHandle__irdl__(),
                ] {
                    let _ = mlirDialectHandleLoadDialect(handle, raw_ctx);
                }
                mlirRegisterAllLLVMTranslations(raw_ctx);
            }
            Self {
                context,
                irdl_state: IrdlLoadState::Unloaded,
                irdl_loader,
            }
        }

        /// Borrows the underlying persistent `melior` [`Context`].
        ///
        /// # Returns
        /// Shared reference to `self.context`.
        #[must_use]
        pub const fn context(&self) -> &Context {
            &self.context
        }

        /// Returns whether `hloml` and `oml` IRDL dialects have been loaded into this session.
        ///
        /// # Returns
        /// Current [`IrdlLoadState`].
        #[must_use]
        pub const fn irdl_state(&self) -> IrdlLoadState {
            self.irdl_state
        }

        /// Creates a fresh [`LlvmDialectBuilder`] bound to this session's persistent [`Context`] without loading IRDL.
        ///
        /// # Returns
        /// Initialized [`LlvmDialectBuilder`] for a single compilation unit.
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if attribute initialization fails.
        pub fn new_llvm_builder(&self) -> OlangResult<LlvmDialectBuilder<'_>> {
            LlvmDialectBuilder::new_module(&self.context)
        }

        /// Lazily parses and loads the embedded `hloml` and `oml` IRDL dialect specifications on first demand.
        ///
        /// Subsequent calls when `self.irdl_state == IrdlLoadState::Loaded` are zero-cost no-ops.
        ///
        /// # Errors
        /// Returns [`OlangError::MlirIrdlRegistration`] if IRDL parsing or registration fails.
        pub fn ensure_irdl_loaded(&mut self) -> OlangResult<()> {
            self.ensure_irdl_loaded_with_specs(HLOML_IRDL_SPEC, OML_IRDL_SPEC)
        }

        /// Lazily parses and registers explicit `hloml` and `oml` IRDL specification strings.
        ///
        /// # Arguments
        /// * `hloml_spec` - `hloml.irdl.mlir` specification text.
        /// * `oml_spec` - `oml.irdl.mlir` specification text.
        ///
        /// # Errors
        /// Returns [`OlangError::MlirIrdlRegistration`] if parsing or `self.irdl_loader` fails.
        pub fn ensure_irdl_loaded_with_specs(
            &mut self,
            hloml_spec: &str,
            oml_spec: &str,
        ) -> OlangResult<()> {
            if self.irdl_state == IrdlLoadState::Loaded {
                return Ok(());
            }
            for (dialect_name, spec_src) in [("hloml", hloml_spec), ("oml", oml_spec)] {
                let module = Module::parse(&self.context, spec_src).ok_or_else(|| {
                    OlangError::MlirIrdlRegistration {
                        dialect: dialect_name.to_owned(),
                        reason: String::from("failed to parse IRDL specification module"),
                    }
                })?;
                // SAFETY: `module.to_raw()` is a live `MlirModule` bound to `self.context`.
                let status = unsafe { (self.irdl_loader)(module.to_raw()) };
                if status.value == 0 {
                    return Err(OlangError::MlirIrdlRegistration {
                        dialect: dialect_name.to_owned(),
                        reason: String::from("mlirLoadIRDLDialects returned logical failure"),
                    });
                }
            }
            self.irdl_state = IrdlLoadState::Loaded;
            Ok(())
        }

        /// Lazily loads `hloml` and `oml` IRDL dialects (if unloaded) and parses + verifies textual MLIR.
        ///
        /// # Arguments
        /// * `artifact_name` - Source filename or diagnostic label.
        /// * `mlir_source` - Textual `hloml`, `oml`, or `llvm` MLIR module source.
        ///
        /// # Returns
        /// Canonical [`VerifiedMlirText`] representation.
        ///
        /// # Errors
        /// Returns [`OlangError::MlirIrdlRegistration`] or [`OlangError::MlirParse`] on failure.
        pub fn parse_and_verify_with_irdl(
            &mut self,
            artifact_name: &str,
            mlir_source: &str,
        ) -> OlangResult<VerifiedMlirText> {
            self.ensure_irdl_loaded()?;
            let module =
                Module::parse(&self.context, mlir_source).ok_or_else(|| OlangError::MlirParse {
                    artifact: artifact_name.to_owned(),
                    diagnostic: String::from(
                        "MLIR parser or IRDL operation verifier rejected module",
                    ),
                })?;
            Ok(VerifiedMlirText::new(module.as_operation().to_string()))
        }
    }
}

#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
pub use melior_session_impl::PersistentMlirSession;
