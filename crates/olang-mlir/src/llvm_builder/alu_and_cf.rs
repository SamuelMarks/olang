// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Scalar constants, integer/float ALU, comparisons, atomics, tail/musttail calls, and CFG branch terminators.

use super::FastMathMode;
use super::LlvmAtomicBinOp;
use super::LlvmAtomicOrdering;
use super::LlvmBuilderFault;
use super::LlvmDialectBuilder;
use super::LlvmFcmpPred;
use super::LlvmFloatBinOp;
use super::LlvmIcmpPred;
use super::LlvmTailKind;
use crate::builder::LlvmIntBinOp;
use melior::ir::Attribute;
use melior::ir::Block;
use melior::ir::Identifier;
use melior::ir::Type;
use melior::ir::Value;
use melior::ir::ValueLike as _;
use melior::ir::attribute::DenseElementsAttribute;
use melior::ir::attribute::DenseI32ArrayAttribute;
use melior::ir::attribute::FlatSymbolRefAttribute;
use melior::ir::attribute::IntegerAttribute;
use melior::ir::operation::OperationBuilder;
use melior::ir::r#type::RankedTensorType;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_types::compiler::LlvmCallingConv;

impl<'c> LlvmDialectBuilder<'c> {
    /// Emits an integer arithmetic or bitwise binary instruction (`llvm.add`, `llvm.sub`, `llvm.shl`, etc.).
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `op` - [`LlvmIntBinOp`] opcode selector.
    /// * `lhs` - Left integer operand [`Value`].
    /// * `rhs` - Right integer operand [`Value`].
    ///
    /// # Returns
    /// Resulting integer SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn int_binop<'b>(
        &self,
        block: &'b Block<'c>,
        op: LlvmIntBinOp,
        lhs: Value<'c, 'b>,
        rhs: Value<'c, 'b>,
    ) -> OlangResult<Value<'c, 'b>> {
        let name = op.op_name();
        self.append_op1(
            block,
            name,
            OperationBuilder::new(name, self.loc)
                .add_operands(&[lhs, rhs])
                .add_results(&[lhs.r#type()]),
        )
    }

    /// Emits an IEEE-754 binary floating-point instruction with [`FastMathMode`] (`Strict` or `Contract`).
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `op` - [`LlvmFloatBinOp`] opcode selector.
    /// * `lhs` - Left `f64` operand [`Value`].
    /// * `rhs` - Right `f64` operand [`Value`].
    /// * `fastmath` - [`FastMathMode`] (`Contract` attaches `#llvm.fastmath<contract>` for hardware FMA).
    ///
    /// # Returns
    /// Resulting `f64` SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn float_binop<'b>(
        &self,
        block: &'b Block<'c>,
        op: LlvmFloatBinOp,
        lhs: Value<'c, 'b>,
        rhs: Value<'c, 'b>,
        fastmath: FastMathMode,
    ) -> OlangResult<Value<'c, 'b>> {
        let name = op.op_name();
        let fm_attr = self.fastmath_attr(fastmath);
        self.append_op1(
            block,
            name,
            OperationBuilder::new(name, self.loc)
                .add_operands(&[lhs, rhs])
                .add_attributes(&[(Identifier::new(self.context, "fastmathFlags"), fm_attr)])
                .add_results(&[lhs.r#type()]),
        )
    }

    /// Emits `llvm.fneg` negating an IEEE-754 floating-point operand.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `operand` - Input `f64` [`Value`].
    /// * `fastmath` - [`FastMathMode`] (`Strict` or `Contract`).
    ///
    /// # Returns
    /// Negated `f64` SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn fneg<'b>(
        &self,
        block: &'b Block<'c>,
        operand: Value<'c, 'b>,
        fastmath: FastMathMode,
    ) -> OlangResult<Value<'c, 'b>> {
        let fm_attr = self.fastmath_attr(fastmath);
        self.append_op1(
            block,
            "llvm.fneg",
            OperationBuilder::new("llvm.fneg", self.loc)
                .add_operands(&[operand])
                .add_attributes(&[(Identifier::new(self.context, "fastmathFlags"), fm_attr)])
                .add_results(&[operand.r#type()]),
        )
    }

    /// Emits `llvm.icmp` comparing two equal-width integer or pointer SSA values.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `pred` - [`LlvmIcmpPred`] comparison predicate.
    /// * `lhs` - Left operand [`Value`].
    /// * `rhs` - Right operand [`Value`].
    ///
    /// # Returns
    /// `i1` predicate SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn icmp<'b>(
        &self,
        block: &'b Block<'c>,
        pred: LlvmIcmpPred,
        lhs: Value<'c, 'b>,
        rhs: Value<'c, 'b>,
    ) -> OlangResult<Value<'c, 'b>> {
        let pred_attr: Attribute<'c> = IntegerAttribute::new(self.ty_i64, pred.code()).into();
        self.append_op1(
            block,
            "llvm.icmp",
            OperationBuilder::new("llvm.icmp", self.loc)
                .add_operands(&[lhs, rhs])
                .add_attributes(&[(Identifier::new(self.context, "predicate"), pred_attr)])
                .add_results(&[self.ty_i1]),
        )
    }

    /// Emits `llvm.fcmp` comparing two IEEE-754 floating-point SSA values.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `pred` - [`LlvmFcmpPred`] comparison predicate.
    /// * `lhs` - Left `f64` operand [`Value`].
    /// * `rhs` - Right `f64` operand [`Value`].
    ///
    /// # Returns
    /// `i1` predicate SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn fcmp<'b>(
        &self,
        block: &'b Block<'c>,
        pred: LlvmFcmpPred,
        lhs: Value<'c, 'b>,
        rhs: Value<'c, 'b>,
    ) -> OlangResult<Value<'c, 'b>> {
        let pred_attr: Attribute<'c> = IntegerAttribute::new(self.ty_i64, pred.code()).into();
        self.append_op1(
            block,
            "llvm.fcmp",
            OperationBuilder::new("llvm.fcmp", self.loc)
                .add_operands(&[lhs, rhs])
                .add_attributes(&[
                    (Identifier::new(self.context, "predicate"), pred_attr),
                    (
                        Identifier::new(self.context, "fastmathFlags"),
                        self.attr_fastmath_none,
                    ),
                ])
                .add_results(&[self.ty_i1]),
        )
    }

    /// Emits `llvm.sext` sign-extending `src` to wider integer `dst_ty`.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `src` - Narrow integer [`Value`].
    /// * `dst_ty` - Wider target integer [`Type`].
    ///
    /// # Returns
    /// Sign-extended SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn sext<'b>(
        &self,
        block: &'b Block<'c>,
        src: Value<'c, 'b>,
        dst_ty: Type<'c>,
    ) -> OlangResult<Value<'c, 'b>> {
        self.unary_cast(block, "llvm.sext", src, dst_ty)
    }

    /// Emits `llvm.zext` zero-extending `src` to wider integer `dst_ty`.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `src` - Narrow integer [`Value`].
    /// * `dst_ty` - Wider target integer [`Type`].
    ///
    /// # Returns
    /// Zero-extended SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn zext<'b>(
        &self,
        block: &'b Block<'c>,
        src: Value<'c, 'b>,
        dst_ty: Type<'c>,
    ) -> OlangResult<Value<'c, 'b>> {
        self.unary_cast(block, "llvm.zext", src, dst_ty)
    }

    /// Emits `llvm.trunc` truncating `src` to narrower integer `dst_ty`.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `src` - Wide integer [`Value`].
    /// * `dst_ty` - Narrower target integer [`Type`].
    ///
    /// # Returns
    /// Truncated SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn trunc<'b>(
        &self,
        block: &'b Block<'c>,
        src: Value<'c, 'b>,
        dst_ty: Type<'c>,
    ) -> OlangResult<Value<'c, 'b>> {
        self.unary_cast(block, "llvm.trunc", src, dst_ty)
    }

    /// Emits `llvm.atomicrmw` performing `bin_op` on `*ptr` with `val` under `ordering`.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `bin_op` - [`LlvmAtomicBinOp`] (`Xchg`, `Add`, or `Sub`).
    /// * `ptr` - Target memory pointer [`Value`].
    /// * `val` - Operand [`Value`].
    /// * `ordering` - [`LlvmAtomicOrdering`] memory model specifier.
    ///
    /// # Returns
    /// Previous value loaded atomically from `ptr`.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn atomicrmw<'b>(
        &self,
        block: &'b Block<'c>,
        bin_op: LlvmAtomicBinOp,
        ptr: Value<'c, 'b>,
        val: Value<'c, 'b>,
        ordering: LlvmAtomicOrdering,
    ) -> OlangResult<Value<'c, 'b>> {
        let op_attr: Attribute<'c> = IntegerAttribute::new(self.ty_i64, bin_op.code()).into();
        let ord_attr: Attribute<'c> = IntegerAttribute::new(self.ty_i64, ordering.code()).into();
        self.append_op1(
            block,
            "llvm.atomicrmw",
            OperationBuilder::new("llvm.atomicrmw", self.loc)
                .add_operands(&[ptr, val])
                .add_attributes(&[
                    (Identifier::new(self.context, "bin_op"), op_attr),
                    (Identifier::new(self.context, "ordering"), ord_attr),
                ])
                .add_results(&[val.r#type()]),
        )
    }

    /// Emits `llvm.atomicrmw add` atomically adding `val` to `*ptr` under `ordering`.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `ptr` - Target memory pointer [`Value`].
    /// * `val` - Integer delta [`Value`].
    /// * `ordering` - [`LlvmAtomicOrdering`] memory model specifier.
    ///
    /// # Returns
    /// Previous integer value loaded from `ptr`.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn atomicrmw_add<'b>(
        &self,
        block: &'b Block<'c>,
        ptr: Value<'c, 'b>,
        val: Value<'c, 'b>,
        ordering: LlvmAtomicOrdering,
    ) -> OlangResult<Value<'c, 'b>> {
        self.atomicrmw(block, LlvmAtomicBinOp::Add, ptr, val, ordering)
    }

    /// Emits `llvm.cmpxchg ... seq_cst seq_cst` returning `!llvm.struct<(T, i1)>`.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `ptr` - Target memory pointer [`Value`].
    /// * `expected` - Expected current [`Value`].
    /// * `desired` - Replacement [`Value`].
    ///
    /// # Returns
    /// `!llvm.struct<(T, i1)>` pair `(loaded_val, succeeded_i1)`.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn cmpxchg_seqcst<'b>(
        &self,
        block: &'b Block<'c>,
        ptr: Value<'c, 'b>,
        expected: Value<'c, 'b>,
        desired: Value<'c, 'b>,
    ) -> OlangResult<Value<'c, 'b>> {
        let seqcst_code = LlvmAtomicOrdering::SeqCst.code();
        let seqcst_attr: Attribute<'c> = IntegerAttribute::new(self.ty_i64, seqcst_code).into();
        let res_struct_ty = self.struct_type(&[expected.r#type(), self.ty_i1]);
        self.append_op1(
            block,
            "llvm.cmpxchg",
            OperationBuilder::new("llvm.cmpxchg", self.loc)
                .add_operands(&[ptr, expected, desired])
                .add_attributes(&[
                    (
                        Identifier::new(self.context, "success_ordering"),
                        seqcst_attr,
                    ),
                    (
                        Identifier::new(self.context, "failure_ordering"),
                        seqcst_attr,
                    ),
                ])
                .add_results(&[res_struct_ty]),
        )
    }

    /// Shared `llvm.call` emitter handling `None`/`Some` return values and `tail`/`musttail` attributes.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `callee_sym` - `Some(sym)` for direct calls or `None` for indirect function-pointer calls.
    /// * `operands` - Call operands (`args` for direct calls; `[fn_ptr, args...]` for indirect calls).
    /// * `ret_ty` - Optional return [`Type`] (`None` for `void`).
    /// * `tail_kind` - [`LlvmTailKind`] (`None`, `Tail`, or `MustTail`).
    /// * `call_conv` - [`LlvmCallingConv`] matching the target callee declaration/definition.
    ///
    /// # Returns
    /// `Some(result_val)` if `ret_ty` is `Some`, or `None` for void calls.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub(super) fn emit_call_common<'b>(
        &self,
        block: &'b Block<'c>,
        callee_sym: Option<&str>,
        operands: &[Value<'c, 'b>],
        ret_ty: Option<Type<'c>>,
        tail_kind: LlvmTailKind,
        call_conv: LlvmCallingConv,
    ) -> OlangResult<Option<Value<'c, 'b>>> {
        let callee_ops_i32 = i32::try_from(operands.len()).unwrap_or(i32::MAX);
        let mut attrs: Vec<(Identifier<'c>, Attribute<'c>)> = vec![
            (
                Identifier::new(self.context, "CConv"),
                self.cconv_attr(call_conv),
            ),
            (
                Identifier::new(self.context, "TailCallKind"),
                self.tail_attr(tail_kind),
            ),
            (
                Identifier::new(self.context, "fastmathFlags"),
                self.attr_fastmath_none,
            ),
            (
                Identifier::new(self.context, "op_bundle_sizes"),
                DenseI32ArrayAttribute::new(self.context, &[]).into(),
            ),
            (
                Identifier::new(self.context, "operandSegmentSizes"),
                DenseI32ArrayAttribute::new(self.context, &[callee_ops_i32, 0]).into(),
            ),
        ];
        if let Some(sym) = callee_sym {
            attrs.push((
                Identifier::new(self.context, "callee"),
                FlatSymbolRefAttribute::new(self.context, sym).into(),
            ));
        }
        let op_builder = OperationBuilder::new("llvm.call", self.loc)
            .add_operands(operands)
            .add_attributes(&attrs);
        match ret_ty {
            Some(rt) => self
                .append_op1(block, "llvm.call", op_builder.add_results(&[rt]))
                .map(Some),
            None => self
                .append_op0(block, "llvm.call", op_builder)
                .map(|()| None),
        }
    }

    /// Emits a direct `llvm.call @callee(args...)` with `tail` / `musttail` support.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `callee` - Direct symbol name (without `@`).
    /// * `args` - Call argument [`Value`] slice.
    /// * `ret_ty` - Return [`Type`], or `None` for `!llvm.void`.
    /// * `tail_kind` - [`LlvmTailKind`] (`None`, `Tail`, or `MustTail`).
    ///
    /// # Returns
    /// `Some(result_val)` if `ret_ty` is `Some`, or `None` for void calls.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn call_direct<'b>(
        &self,
        block: &'b Block<'c>,
        callee: &str,
        args: &[Value<'c, 'b>],
        ret_ty: Option<Type<'c>>,
        tail_kind: LlvmTailKind,
    ) -> OlangResult<Option<Value<'c, 'b>>> {
        self.call_direct_with_cconv(block, callee, args, ret_ty, tail_kind, LlvmCallingConv::Ccc)
    }

    /// Emits a direct `llvm.call` with an explicit [`LlvmCallingConv`] (`ccc`, `tailcc`, `fastcc`, `win64cc`).
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `callee` - Direct symbol name (without `@`).
    /// * `args` - Call argument [`Value`] slice.
    /// * `ret_ty` - Return [`Type`], or `None` for `!llvm.void`.
    /// * `tail_kind` - [`LlvmTailKind`] (`None`, `Tail`, or `MustTail`).
    /// * `call_conv` - [`LlvmCallingConv`] matching `@callee`.
    ///
    /// # Returns
    /// `Some(result_val)` if `ret_ty` is `Some`, or `None` for void calls.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn call_direct_with_cconv<'b>(
        &self,
        block: &'b Block<'c>,
        callee: &str,
        args: &[Value<'c, 'b>],
        ret_ty: Option<Type<'c>>,
        tail_kind: LlvmTailKind,
        call_conv: LlvmCallingConv,
    ) -> OlangResult<Option<Value<'c, 'b>>> {
        self.emit_call_common(block, Some(callee), args, ret_ty, tail_kind, call_conv)
    }

    /// Emits an indirect `llvm.call %fn_ptr(args...)` with `tail` / `musttail` support.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `fn_ptr` - Code pointer `!llvm.ptr` [`Value`].
    /// * `args` - Call argument [`Value`] slice.
    /// * `ret_ty` - Return [`Type`], or `None` for `!llvm.void`.
    /// * `tail_kind` - [`LlvmTailKind`] (`None`, `Tail`, or `MustTail`).
    ///
    /// # Returns
    /// `Some(result_val)` if `ret_ty` is `Some`, or `None` for void calls.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn call_indirect<'b>(
        &self,
        block: &'b Block<'c>,
        fn_ptr: Value<'c, 'b>,
        args: &[Value<'c, 'b>],
        ret_ty: Option<Type<'c>>,
        tail_kind: LlvmTailKind,
    ) -> OlangResult<Option<Value<'c, 'b>>> {
        self.call_indirect_with_cconv(block, fn_ptr, args, ret_ty, tail_kind, LlvmCallingConv::Ccc)
    }

    /// Emits an indirect `llvm.call %fn_ptr(args...)` with an explicit [`LlvmCallingConv`].
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `fn_ptr` - Code pointer `!llvm.ptr` [`Value`].
    /// * `args` - Call argument [`Value`] slice.
    /// * `ret_ty` - Return [`Type`], or `None` for `!llvm.void`.
    /// * `tail_kind` - [`LlvmTailKind`] (`None`, `Tail`, or `MustTail`).
    /// * `call_conv` - [`LlvmCallingConv`] matching `%fn_ptr`.
    ///
    /// # Returns
    /// `Some(result_val)` if `ret_ty` is `Some`, or `None` for void calls.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn call_indirect_with_cconv<'b>(
        &self,
        block: &'b Block<'c>,
        fn_ptr: Value<'c, 'b>,
        args: &[Value<'c, 'b>],
        ret_ty: Option<Type<'c>>,
        tail_kind: LlvmTailKind,
        call_conv: LlvmCallingConv,
    ) -> OlangResult<Option<Value<'c, 'b>>> {
        let mut operands = Vec::with_capacity(args.len().saturating_add(1));
        operands.push(fn_ptr);
        operands.extend_from_slice(args);
        self.emit_call_common(block, None, &operands, ret_ty, tail_kind, call_conv)
    }

    /// Emits an unconditional `llvm.br ^dest(dest_operands...)` terminator.
    ///
    /// # Arguments
    /// * `block` - Terminated [`Block`].
    /// * `dest` - Target successor [`Block`].
    /// * `dest_operands` - Block argument [`Value`]s forwarded to `dest`.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn br<'b>(
        &self,
        block: &'b Block<'c>,
        dest: &Block<'c>,
        dest_operands: &[Value<'c, 'b>],
    ) -> OlangResult<()> {
        self.append_op0(
            block,
            "llvm.br",
            OperationBuilder::new("llvm.br", self.loc)
                .add_operands(dest_operands)
                .add_successors(&[dest]),
        )
    }

    /// Emits a conditional `llvm.cond_br` terminator with optional `branch_weights` (`(true_w, false_w)`).
    ///
    /// # Arguments
    /// * `block` - Terminated [`Block`].
    /// * `cond` - `i1` branch predicate [`Value`].
    /// * `targets` - `(true_dest, false_dest)` successor [`Block`] pair.
    /// * `operands` - `(true_operands, false_operands)` forwarded block argument slices.
    /// * `branch_weights` - Optional `(true_weight, false_weight)` profile weights (e.g. `Some((2000, 1))`).
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn cond_br<'b>(
        &self,
        block: &'b Block<'c>,
        cond: Value<'c, 'b>,
        targets: (&Block<'c>, &Block<'c>),
        operands: (&[Value<'c, 'b>], &[Value<'c, 'b>]),
        branch_weights: Option<(i32, i32)>,
    ) -> OlangResult<()> {
        let succs = <[&Block<'c>; 2]>::from(targets);
        let (true_ops, false_ops) = operands;
        let total = 1_usize
            .saturating_add(true_ops.len())
            .saturating_add(false_ops.len());
        let mut all_ops = Vec::with_capacity(total);
        all_ops.push(cond);
        all_ops.extend_from_slice(true_ops);
        all_ops.extend_from_slice(false_ops);

        let true_len_i32 = i32::try_from(true_ops.len()).unwrap_or(i32::MAX);
        let false_len_i32 = i32::try_from(false_ops.len()).unwrap_or(i32::MAX);
        let mut attrs: Vec<(Identifier<'c>, Attribute<'c>)> = vec![(
            Identifier::new(self.context, "operandSegmentSizes"),
            DenseI32ArrayAttribute::new(self.context, &[1, true_len_i32, false_len_i32]).into(),
        )];
        if let Some(weights) = branch_weights {
            let weight_pair = <[i32; 2]>::from(weights);
            attrs.push((
                Identifier::new(self.context, "branch_weights"),
                DenseI32ArrayAttribute::new(self.context, &weight_pair).into(),
            ));
        }

        self.append_op0(
            block,
            "llvm.cond_br",
            OperationBuilder::new("llvm.cond_br", self.loc)
                .add_operands(&all_ops)
                .add_attributes(&attrs)
                .add_successors(&succs),
        )
    }

    /// Emits a multi-way `llvm.switch` jump-table / binary-search terminator on `value`.
    ///
    /// # Arguments
    /// * `block` - Terminated [`Block`].
    /// * `value` - Signless integer selector [`Value`] (e.g. `i64` or `i32`).
    /// * `default_edge` - `(default_dest, default_operands)` fallback target and block arguments.
    /// * `cases` - Slice of `(case_value, case_dest, case_operands)` jump-table arms.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if attribute or instruction construction fails.
    pub fn switch<'b>(
        &self,
        block: &'b Block<'c>,
        value: Value<'c, 'b>,
        default_edge: (&Block<'c>, &[Value<'c, 'b>]),
        cases: &[(i64, &Block<'c>, &[Value<'c, 'b>])],
    ) -> OlangResult<()> {
        let (def_dest, def_ops) = default_edge;
        let val_ty = value.r#type();
        let mut succs = Vec::with_capacity(cases.len().saturating_add(1));
        succs.push(def_dest);
        let mut all_ops = Vec::new();
        all_ops.push(value);
        all_ops.extend_from_slice(def_ops);

        let mut case_int_attrs = Vec::with_capacity(cases.len());
        let mut case_seg_lens = Vec::with_capacity(cases.len());
        let mut total_case_ops: i32 = 0;
        for &(cv, c_dest, c_ops) in cases {
            succs.push(c_dest);
            let seg_len = i32::try_from(c_ops.len()).unwrap_or(i32::MAX);
            case_seg_lens.push(seg_len);
            total_case_ops = total_case_ops.saturating_add(seg_len);
            all_ops.extend_from_slice(c_ops);
            case_int_attrs.push(IntegerAttribute::new(val_ty, cv).into());
        }

        let def_len_i32 = i32::try_from(def_ops.len()).unwrap_or(i32::MAX);
        let mut attrs: Vec<(Identifier<'c>, Attribute<'c>)> = vec![
            (
                Identifier::new(self.context, "operandSegmentSizes"),
                DenseI32ArrayAttribute::new(self.context, &[1, def_len_i32, total_case_ops]).into(),
            ),
            (
                Identifier::new(self.context, "case_operand_segments"),
                DenseI32ArrayAttribute::new(self.context, &case_seg_lens).into(),
            ),
        ];
        if !case_int_attrs.is_empty() {
            let dim = u64::try_from(case_int_attrs.len()).unwrap_or(0);
            let tensor_ty: Type<'c> = if self.fault == LlvmBuilderFault::FailOpBuild {
                val_ty
            } else {
                RankedTensorType::new(&[dim], val_ty, None).into()
            };
            let dense = DenseElementsAttribute::new(tensor_ty, &case_int_attrs).map_err(|err| {
                OlangError::LlvmDialectBuild {
                    operation: String::from("llvm.switch"),
                    reason: err.to_string(),
                }
            })?;
            attrs.push((Identifier::new(self.context, "case_values"), dense.into()));
        }

        self.append_op0(
            block,
            "llvm.switch",
            OperationBuilder::new("llvm.switch", self.loc)
                .add_operands(&all_ops)
                .add_attributes(&attrs)
                .add_successors(&succs),
        )
    }

    /// Emits `llvm.return %val` returning a non-void SSA [`Value`].
    ///
    /// # Arguments
    /// * `block` - Terminated [`Block`].
    /// * `val` - Returned SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn return_val<'b>(&self, block: &'b Block<'c>, val: Value<'c, 'b>) -> OlangResult<()> {
        self.append_op0(
            block,
            "llvm.return",
            OperationBuilder::new("llvm.return", self.loc).add_operands(&[val]),
        )
    }

    /// Emits `llvm.return` returning void from `!llvm.void` functions.
    ///
    /// # Arguments
    /// * `block` - Terminated [`Block`].
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn return_void(&self, block: &Block<'c>) -> OlangResult<()> {
        self.append_op0(
            block,
            "llvm.return",
            OperationBuilder::new("llvm.return", self.loc),
        )
    }
}
