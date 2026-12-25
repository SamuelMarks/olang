// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! MLIR operation, basic-block, function, and module AST specs plus FunctionBuilder & MlirModuleBuilder.

use super::hloml_ops::HlomlBuilder;
use super::oml_and_cf_ops::{LlvmDialectBuilder, OmlBuilder};
use super::{
    AttrFlag, BlockId, BuiltinScalarType, FunctionDebugInfo, FunctionInlinePolicy, MlirAttr,
    MlirDebugVar, MlirOpLocation, MlirType, SsaVal, SymbolVisibility,
};
use olang_error::OlangError;
use olang_error::OlangResult;

/// Specification of a single MLIR operation inside a [`BlockSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpKind {
    /// Generic or dialect operation built via `OperationBuilder::new`.
    Generic {
        /// Full MLIR operation name (e.g. `"hloml.int_add"`, `"oml.tag_int"`, `"llvm.add"`).
        op_name: String,
        /// Input SSA operand handles.
        operands: Vec<SsaVal>,
        /// Output SSA result handles.
        results: Vec<SsaVal>,
        /// Named operation attributes.
        attrs: Vec<(String, MlirAttr)>,
    },
    /// Unconditional `cf.br ^dest(args...)` terminator.
    CfBr {
        /// Target basic block.
        dest: BlockId,
        /// Block arguments passed to `dest`.
        args: Vec<SsaVal>,
    },
    /// Conditional `cf.cond_br %cond, ^true_dest(...), ^false_dest(...)` terminator.
    CfCondBr {
        /// `i1` condition value.
        cond: SsaVal,
        /// Target block when `cond == 1`.
        true_dest: BlockId,
        /// Arguments forwarded to `true_dest`.
        true_args: Vec<SsaVal>,
        /// Target block when `cond == 0`.
        false_dest: BlockId,
        /// Arguments forwarded to `false_dest`.
        false_args: Vec<SsaVal>,
    },
    /// Multi-way `cf.switch %flag : int_ty, [default: ^default_dest(...), val_i: ^case_i(...)]` terminator.
    CfSwitch {
        /// Signless integer (`i8`, `i32`, or `i64`) selector value.
        flag: SsaVal,
        /// Fallback target block when `flag` matches none of `cases`.
        default_dest: BlockId,
        /// Arguments forwarded to `default_dest`.
        default_args: Vec<SsaVal>,
        /// Ordered `(case_value, dest_block, dest_args)` jump-table arms.
        cases: Vec<(i64, BlockId, Vec<SsaVal>)>,
    },
    /// Direct `func.call @callee(args...)` operation.
    FuncCall {
        /// Callee symbol name (without `@`).
        callee: String,
        /// Call operand SSA values.
        args: Vec<SsaVal>,
        /// Produced result SSA values (`0` or `1` elements).
        results: Vec<SsaVal>,
    },
    /// `func.return` terminator returning zero or more SSA values.
    FuncReturn {
        /// Returned SSA values.
        operands: Vec<SsaVal>,
    },
}

/// Specification of a basic block inside a [`FunctionSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockSpec {
    /// Block parameter SSA values (`(SsaVal)` in order).
    pub args: Vec<SsaVal>,
    /// Ordered operations in this basic block.
    pub ops: Vec<OpKind>,
}

/// Specification of a `func.func` definition or external declaration inside [`MlirModuleSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionSpec {
    /// Function symbol name (without leading `@`).
    pub sym_name: String,
    /// Public vs private symbol visibility.
    pub visibility: SymbolVisibility,
    /// Entry parameter types.
    pub arg_types: Vec<MlirType>,
    /// Function return types.
    pub ret_types: Vec<MlirType>,
    /// Basic blocks (empty for external `func.func private @decl(...)` declarations).
    pub blocks: Vec<BlockSpec>,
    /// Total count of SSA value slots minted inside this function.
    pub num_ssa_vals: u32,
    /// Source-span locations and DWARF variable descriptors.
    pub debug: FunctionDebugInfo,
}

/// Complete typed MLIR module specification materialized by [`crate::MlirBackendPort::build_and_verify_module`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MlirModuleSpec {
    /// Ordered `func.func` declarations and definitions in the module.
    pub functions: Vec<FunctionSpec>,
}

/// Builder for a single `func.func` CFG body supporting [`HlomlBuilder`], [`OmlBuilder`], and [`LlvmDialectBuilder`].
#[derive(Debug)]
pub struct FunctionBuilder {
    /// Underlying [`FunctionSpec`] being populated.
    pub(super) spec: FunctionSpec,
    /// Currently active basic block receiving emitted operations.
    pub(super) current_block: BlockId,
    /// Entry parameter [`SsaVal`]s.
    pub(super) entry_args: Vec<SsaVal>,
    /// Active [`MlirOpLocation`] stamped onto newly emitted operations.
    pub(super) current_loc: Option<MlirOpLocation>,
}

impl FunctionBuilder {
    /// Creates a new [`FunctionBuilder`] with an initialized entry block (`^bb0`).
    ///
    /// # Arguments
    /// * `sym_name` - Function symbol name without leading `@`.
    /// * `visibility` - [`SymbolVisibility`] (`Public` or `Private`).
    /// * `arg_types` - Slice of parameter [`MlirType`]s.
    /// * `ret_types` - Slice of result [`MlirType`]s.
    ///
    /// # Returns
    /// Initialized [`FunctionBuilder`] positioned at [`BlockId::ENTRY`].
    #[must_use]
    pub fn new(
        sym_name: impl Into<String>,
        visibility: SymbolVisibility,
        arg_types: &[MlirType],
        ret_types: &[MlirType],
    ) -> Self {
        let mut next_id: u32 = 0;
        let mut entry_args = Vec::with_capacity(arg_types.len());
        for &ty in arg_types {
            entry_args.push(SsaVal { id: next_id, ty });
            next_id = next_id.saturating_add(1);
        }
        let entry_block = BlockSpec {
            args: entry_args.clone(),
            ops: Vec::new(),
        };
        Self {
            spec: FunctionSpec {
                sym_name: sym_name.into(),
                visibility,
                arg_types: arg_types.to_vec(),
                ret_types: ret_types.to_vec(),
                blocks: vec![entry_block],
                num_ssa_vals: next_id,
                debug: FunctionDebugInfo::default(),
            },
            current_block: BlockId::ENTRY,
            entry_args,
            current_loc: None,
        }
    }

    /// Reconstructs a [`FunctionBuilder`] from an existing [`FunctionSpec`] and active [`BlockId`].
    ///
    /// # Arguments
    /// * `spec` - Existing [`FunctionSpec`].
    /// * `current_block` - Active [`BlockId`] cursor.
    ///
    /// # Returns
    /// Rehydrated [`FunctionBuilder`].
    #[must_use]
    pub fn from_spec(spec: FunctionSpec, current_block: BlockId) -> Self {
        let entry_args = spec
            .blocks
            .first()
            .map_or_else(Vec::new, |b| b.args.clone());
        let current_loc = spec.debug.fn_loc.clone();
        Self {
            spec,
            current_block,
            entry_args,
            current_loc,
        }
    }

    /// Records the function definition [`MlirOpLocation`] and sets it as the default current op location.
    ///
    /// # Arguments
    /// * `loc` - Function definition [`MlirOpLocation`].
    pub fn set_fn_loc(&mut self, loc: MlirOpLocation) {
        if self.current_loc.is_none() {
            self.current_loc = Some(loc.clone());
        }
        self.spec.debug.fn_loc = Some(loc);
    }

    /// Replaces the active operation [`MlirOpLocation`] cursor and returns the previous cursor.
    ///
    /// # Arguments
    /// * `loc` - New active [`MlirOpLocation`] (or `None`).
    ///
    /// # Returns
    /// Previous `Option<MlirOpLocation>`.
    pub const fn set_current_loc(&mut self, loc: Option<MlirOpLocation>) -> Option<MlirOpLocation> {
        std::mem::replace(&mut self.current_loc, loc)
    }

    /// Borrows the currently active operation [`MlirOpLocation`], if set.
    ///
    /// # Returns
    /// `Option<&MlirOpLocation>`.
    #[must_use]
    pub const fn current_loc(&self) -> Option<&MlirOpLocation> {
        self.current_loc.as_ref()
    }

    /// Appends a DWARF formal-parameter or `let`-local [`MlirDebugVar`] descriptor to this function.
    ///
    /// # Arguments
    /// * `var` - [`MlirDebugVar`] binding metadata.
    pub fn record_debug_var(&mut self, var: MlirDebugVar) {
        self.spec.debug.variables.push(var);
    }

    /// Returns the entry parameter [`SsaVal`]s of this function.
    ///
    /// # Returns
    /// Slice of entry [`SsaVal`]s.
    #[must_use]
    pub fn entry_args(&self) -> &[SsaVal] {
        &self.entry_args
    }

    /// Returns the currently active [`BlockId`].
    ///
    /// # Returns
    /// Active [`BlockId`].
    #[must_use]
    pub const fn current_block(&self) -> BlockId {
        self.current_block
    }

    /// Appends a new basic block with `arg_types` parameters without switching the insertion cursor.
    ///
    /// # Arguments
    /// * `arg_types` - Block parameter [`MlirType`]s.
    ///
    /// # Returns
    /// Pair `(new_block_id, block_arg_values)`.
    pub fn create_block(&mut self, arg_types: &[MlirType]) -> (BlockId, Vec<SsaVal>) {
        let blk_idx = u32::try_from(self.spec.blocks.len()).unwrap_or(u32::MAX);
        let mut args = Vec::with_capacity(arg_types.len());
        for &ty in arg_types {
            args.push(SsaVal {
                id: self.spec.num_ssa_vals,
                ty,
            });
            self.spec.num_ssa_vals = self.spec.num_ssa_vals.saturating_add(1);
        }
        self.spec.blocks.push(BlockSpec {
            args: args.clone(),
            ops: Vec::new(),
        });
        (BlockId::new(blk_idx), args)
    }

    /// Moves the insertion cursor to `block`.
    ///
    /// # Arguments
    /// * `block` - Target [`BlockId`] created in this function.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `block` does not exist in this function.
    pub fn switch_to_block(&mut self, block: BlockId) -> OlangResult<()> {
        let idx = usize::try_from(block.raw()).unwrap_or(usize::MAX);
        if idx >= self.spec.blocks.len() {
            return Err(OlangError::InvalidDomainValue {
                type_name: "BlockId",
                rejected_value: block.raw().to_string(),
                constraint: "block index out of bounds for FunctionBuilder",
            });
        }
        self.current_block = block;
        Ok(())
    }

    /// Mints a fresh [`SsaVal`] of type `ty`.
    ///
    /// # Arguments
    /// * `ty` - Result [`MlirType`].
    ///
    /// # Returns
    /// Newly minted [`SsaVal`].
    pub(super) const fn fresh_val(&mut self, ty: MlirType) -> SsaVal {
        let v = SsaVal {
            id: self.spec.num_ssa_vals,
            ty,
        };
        self.spec.num_ssa_vals = self.spec.num_ssa_vals.saturating_add(1);
        v
    }

    /// Appends an [`OpKind`] to the currently active basic block, stamping `self.current_loc` if set.
    ///
    /// # Arguments
    /// * `op` - Operation specification to append.
    pub fn push_raw_op(&mut self, op: OpKind) {
        let b_raw = self.current_block.raw();
        let idx = usize::try_from(b_raw).unwrap_or(0);
        if let Some(blk) = self.spec.blocks.get_mut(idx) {
            if let Some(ref loc) = self.current_loc {
                let op_raw = u32::try_from(blk.ops.len()).unwrap_or(0);
                self.spec.debug.op_locs.insert((b_raw, op_raw), loc.clone());
                match &op {
                    OpKind::Generic { results, .. } | OpKind::FuncCall { results, .. } => {
                        for r in results {
                            self.spec.debug.ssa_locs.insert(r.id, loc.clone());
                        }
                    }
                    OpKind::CfBr { .. }
                    | OpKind::CfCondBr { .. }
                    | OpKind::CfSwitch { .. }
                    | OpKind::FuncReturn { .. } => {}
                }
            }
            blk.ops.push(op);
        }
    }

    /// Emits a single-result dialect operation into the active basic block.
    ///
    /// # Arguments
    /// * `op_name` - Full MLIR operation name.
    /// * `operands` - Input [`SsaVal`]s.
    /// * `attrs` - Named [`MlirAttr`] pairs.
    /// * `res_ty` - Result [`MlirType`].
    ///
    /// # Returns
    /// Produced [`SsaVal`].
    pub fn emit_op1(
        &mut self,
        op_name: &str,
        operands: &[SsaVal],
        attrs: Vec<(String, MlirAttr)>,
        res_ty: MlirType,
    ) -> SsaVal {
        let out = self.fresh_val(res_ty);
        self.push_raw_op(OpKind::Generic {
            op_name: op_name.to_owned(),
            operands: operands.to_vec(),
            results: vec![out],
            attrs,
        });
        out
    }

    /// Emits a zero-result dialect operation into the active basic block.
    ///
    /// # Arguments
    /// * `op_name` - Full MLIR operation name.
    /// * `operands` - Input [`SsaVal`]s.
    /// * `attrs` - Named [`MlirAttr`] pairs.
    pub fn emit_op0(&mut self, op_name: &str, operands: &[SsaVal], attrs: Vec<(String, MlirAttr)>) {
        self.push_raw_op(OpKind::Generic {
            op_name: op_name.to_owned(),
            operands: operands.to_vec(),
            results: Vec::new(),
            attrs,
        });
    }

    /// Emits a multi-result dialect operation into the active basic block.
    ///
    /// # Arguments
    /// * `op_name` - Full MLIR operation name.
    /// * `operands` - Input [`SsaVal`]s.
    /// * `attrs` - Named [`MlirAttr`] pairs.
    /// * `res_tys` - Result [`MlirType`] slice.
    ///
    /// # Returns
    /// Vector of produced [`SsaVal`]s matching `res_tys`.
    pub fn emit_op_multi(
        &mut self,
        op_name: &str,
        operands: &[SsaVal],
        attrs: Vec<(String, MlirAttr)>,
        res_tys: &[MlirType],
    ) -> Vec<SsaVal> {
        let mut outs = Vec::with_capacity(res_tys.len());
        for &ty in res_tys {
            outs.push(self.fresh_val(ty));
        }
        self.push_raw_op(OpKind::Generic {
            op_name: op_name.to_owned(),
            operands: operands.to_vec(),
            results: outs.clone(),
            attrs,
        });
        outs
    }

    /// Emits `arith.constant` producing an `i1` scalar.
    ///
    /// # Arguments
    /// * `flag` - [`AttrFlag`] value (`Disabled` = `false`, `Enabled` = `true`).
    ///
    /// # Returns
    /// `i1` [`SsaVal`].
    pub fn arith_const_i1(&mut self, flag: AttrFlag) -> SsaVal {
        self.emit_op1(
            "arith.constant",
            &[],
            vec![(String::from("value"), MlirAttr::Flag(flag))],
            MlirType::Builtin(BuiltinScalarType::I1),
        )
    }

    /// Emits `arith.constant` producing an `i8` scalar.
    ///
    /// # Arguments
    /// * `val` - Signed 8-bit integer value.
    ///
    /// # Returns
    /// `i8` [`SsaVal`].
    pub fn arith_const_i8(&mut self, val: i8) -> SsaVal {
        self.emit_op1(
            "arith.constant",
            &[],
            vec![(String::from("value"), MlirAttr::I8(val))],
            MlirType::Builtin(BuiltinScalarType::I8),
        )
    }

    /// Emits `arith.constant` producing an `i32` scalar.
    ///
    /// # Arguments
    /// * `val` - Signed 32-bit integer value.
    ///
    /// # Returns
    /// `i32` [`SsaVal`].
    pub fn arith_const_i32(&mut self, val: i32) -> SsaVal {
        self.emit_op1(
            "arith.constant",
            &[],
            vec![(String::from("value"), MlirAttr::I32(val))],
            MlirType::Builtin(BuiltinScalarType::I32),
        )
    }

    /// Emits `arith.constant` producing an `i64` scalar.
    ///
    /// # Arguments
    /// * `val` - Signed 64-bit integer value.
    ///
    /// # Returns
    /// `i64` [`SsaVal`].
    pub fn arith_const_i64(&mut self, val: i64) -> SsaVal {
        self.emit_op1(
            "arith.constant",
            &[],
            vec![(String::from("value"), MlirAttr::I64(val))],
            MlirType::Builtin(BuiltinScalarType::I64),
        )
    }

    /// Emits `arith.constant` producing an `f64` IEEE-754 scalar.
    ///
    /// # Arguments
    /// * `val` - 64-bit floating-point constant.
    ///
    /// # Returns
    /// `f64` [`SsaVal`].
    pub fn arith_const_f64(&mut self, val: f64) -> SsaVal {
        self.emit_op1(
            "arith.constant",
            &[],
            vec![(String::from("value"), MlirAttr::F64Bits(val.to_bits()))],
            MlirType::Builtin(BuiltinScalarType::F64),
        )
    }

    /// Emits an unconditional `cf.br ^dest(args...)` block terminator.
    ///
    /// # Arguments
    /// * `dest` - Target [`BlockId`].
    /// * `args` - Arguments passed to `dest`.
    pub fn cf_br(&mut self, dest: BlockId, args: &[SsaVal]) {
        self.push_raw_op(OpKind::CfBr {
            dest,
            args: args.to_vec(),
        });
    }

    /// Emits a conditional `cf.cond_br` block terminator on an `i1` condition.
    ///
    /// # Arguments
    /// * `cond` - `i1` predicate [`SsaVal`].
    /// * `true_dest` - Target [`BlockId`] when `cond` is `1`.
    /// * `true_args` - Block arguments passed to `true_dest`.
    /// * `false_dest` - Target [`BlockId`] when `cond` is `0`.
    /// * `false_args` - Block arguments passed to `false_dest`.
    pub fn cf_cond_br(
        &mut self,
        cond: SsaVal,
        true_dest: BlockId,
        true_args: &[SsaVal],
        false_dest: BlockId,
        false_args: &[SsaVal],
    ) {
        self.push_raw_op(OpKind::CfCondBr {
            cond,
            true_dest,
            true_args: true_args.to_vec(),
            false_dest,
            false_args: false_args.to_vec(),
        });
    }

    /// Emits a multi-way `cf.switch` block terminator on an integer `flag` value.
    ///
    /// Lowered directly to [`Self::cf_br`] when `cases` is empty.
    ///
    /// # Arguments
    /// * `flag` - Signless integer selector [`SsaVal`] (`i8`, `i32`, or `i64`).
    /// * `default_dest` - Fallback [`BlockId`] when `flag` matches no entry in `cases`.
    /// * `default_args` - Block arguments forwarded to `default_dest`.
    /// * `cases` - Slice of `(case_value, target_block, target_args)` arms.
    pub fn cf_switch(
        &mut self,
        flag: SsaVal,
        default_dest: BlockId,
        default_args: &[SsaVal],
        cases: &[(i64, BlockId, Vec<SsaVal>)],
    ) {
        if cases.is_empty() {
            self.cf_br(default_dest, default_args);
            return;
        }
        self.push_raw_op(OpKind::CfSwitch {
            flag,
            default_dest,
            default_args: default_args.to_vec(),
            cases: cases.to_vec(),
        });
    }

    /// Emits a direct `func.call @callee(args...)` returning a single [`SsaVal`].
    ///
    /// # Arguments
    /// * `callee` - Target function symbol name without `@`.
    /// * `args` - Argument [`SsaVal`]s.
    /// * `ret_ty` - Return [`MlirType`].
    ///
    /// # Returns
    /// Result [`SsaVal`].
    pub fn func_call(&mut self, callee: &str, args: &[SsaVal], ret_ty: MlirType) -> SsaVal {
        let out = self.fresh_val(ret_ty);
        self.push_raw_op(OpKind::FuncCall {
            callee: callee.to_owned(),
            args: args.to_vec(),
            results: vec![out],
        });
        out
    }

    /// Emits a `func.return` terminator returning `operands`.
    ///
    /// # Arguments
    /// * `operands` - Returned [`SsaVal`] slice.
    pub fn func_return(&mut self, operands: &[SsaVal]) {
        self.push_raw_op(OpKind::FuncReturn {
            operands: operands.to_vec(),
        });
    }

    /// Borrows a [`HlomlBuilder`] view over this [`FunctionBuilder`].
    ///
    /// # Returns
    /// [`HlomlBuilder`] bound to `self`.
    pub const fn hloml(&mut self) -> HlomlBuilder<'_> {
        HlomlBuilder { fb: self }
    }

    /// Borrows an [`OmlBuilder`] view over this [`FunctionBuilder`].
    ///
    /// # Returns
    /// [`OmlBuilder`] bound to `self`.
    pub const fn oml(&mut self) -> OmlBuilder<'_> {
        OmlBuilder { fb: self }
    }

    /// Borrows an [`LlvmDialectBuilder`] view over this [`FunctionBuilder`].
    ///
    /// # Returns
    /// [`LlvmDialectBuilder`] bound to `self`.
    pub const fn llvm(&mut self) -> LlvmDialectBuilder<'_> {
        LlvmDialectBuilder { fb: self }
    }

    /// Consumes this [`FunctionBuilder`] and returns the completed [`FunctionSpec`].
    ///
    /// # Returns
    /// Completed [`FunctionSpec`].
    #[must_use]
    pub fn finish(self) -> FunctionSpec {
        self.spec
    }
}

/// Top-level builder accumulating `func.func` declarations and definitions into an [`MlirModuleSpec`].
#[derive(Clone, Debug, Default)]
pub struct MlirModuleBuilder {
    /// Underlying [`MlirModuleSpec`].
    pub(super) spec: MlirModuleSpec,
}

impl MlirModuleBuilder {
    /// Creates an empty [`MlirModuleBuilder`].
    ///
    /// # Returns
    /// Empty [`MlirModuleBuilder`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            spec: MlirModuleSpec {
                functions: Vec::new(),
            },
        }
    }

    /// Adds an external `func.func private @sym_name(...)` declaration with zero body blocks.
    ///
    /// # Arguments
    /// * `sym_name` - External symbol name without `@`.
    /// * `arg_types` - Parameter [`MlirType`] slice.
    /// * `ret_types` - Result [`MlirType`] slice.
    pub fn declare_external_func(
        &mut self,
        sym_name: impl Into<String>,
        arg_types: &[MlirType],
        ret_types: &[MlirType],
    ) {
        self.spec.functions.push(FunctionSpec {
            sym_name: sym_name.into(),
            visibility: SymbolVisibility::Private,
            arg_types: arg_types.to_vec(),
            ret_types: ret_types.to_vec(),
            blocks: Vec::new(),
            num_ssa_vals: 0,
            debug: FunctionDebugInfo::default(),
        });
    }

    /// Appends a completed [`FunctionSpec`] to the module.
    ///
    /// # Arguments
    /// * `func` - Completed [`FunctionSpec`] from [`FunctionBuilder::finish`].
    pub fn add_function(&mut self, func: FunctionSpec) {
        self.spec.functions.push(func);
    }

    /// Returns the number of [`FunctionSpec`]s currently recorded in this module builder.
    ///
    /// # Returns
    /// Current function count.
    #[must_use]
    pub const fn function_count(&self) -> usize {
        self.spec.functions.len()
    }

    /// Stamps `debug.inline_policy` to `policy` on every [`FunctionSpec`] appended at or after `start_index`.
    ///
    /// # Arguments
    /// * `start_index` - Inclusive starting index obtained from [`Self::function_count`].
    /// * `policy` - [`FunctionInlinePolicy`] to apply.
    pub fn set_inline_policy_from(&mut self, start_index: usize, policy: FunctionInlinePolicy) {
        for f in self.spec.functions.iter_mut().skip(start_index) {
            f.debug.inline_policy = policy;
        }
    }

    /// Consumes this builder and returns the completed [`MlirModuleSpec`].
    ///
    /// # Returns
    /// Completed [`MlirModuleSpec`].
    #[must_use]
    pub fn finish(self) -> MlirModuleSpec {
        self.spec
    }
}
