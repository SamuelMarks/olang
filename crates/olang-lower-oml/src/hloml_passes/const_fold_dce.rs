// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Scalar/float constant folding, algebraic identities, boxed-int deduplication, and effect-body inlining.

use super::closure_devirt::{collapse_trivial_jump_chains, count_ssa_uses};
use super::inliner_and_partials::{
    ChosenInlineSite, build_module_call_graph, call_graph_reaches, clone_and_inline_call_site,
    total_ops_in_fn,
};
use super::loop_scalar_unbox::{Int63BinOp, fold_int63_binop, fold_int63_cmp};
use super::{find_attr, fold_pack_unpack_and_box_in_fn, hloml_op_at, rewrite_op_operands};
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_types::ocaml_abi::OcamlInt63;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Folds or unboxes a single `hloml.float_*` unary or binary operation when unboxed `f64` origins exist.
///
/// # Arguments
/// * `op_name` - `hloml.float_*` operation name.
/// * `operands` - Operation operands.
/// * `results` - Operation results.
/// * `f64_consts` - Known `f64` bit constants.
/// * `unboxed_f64` - Mapping from `!hloml.float` SSA ID to raw `f64` [`SsaVal`].
/// * `next_ssa` - Mutable SSA allocator.
/// * `new_ops` - Output operation buffer.
///
/// # Returns
/// `true` if the operation was folded/unboxed into `new_ops`.
pub(super) fn try_unbox_or_fold_float_op(
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    f64_consts: &mut BTreeMap<u32, u64>,
    unboxed_f64: &mut BTreeMap<u32, SsaVal>,
    next_ssa: &mut u32,
    new_ops: &mut Vec<OpKind>,
) -> bool {
    let lhs_v = hloml_op_at(operands, 0);
    let res = hloml_op_at(results, 0);
    if op_name == "hloml.float_neg" {
        let Some(&raw0) = unboxed_f64.get(&lhs_v.id) else {
            return false;
        };
        let raw_res = SsaVal {
            id: *next_ssa,
            ty: MlirType::Builtin(BuiltinScalarType::F64),
        };
        *next_ssa = next_ssa.saturating_add(1);
        if let Some(&bits) = f64_consts.get(&raw0.id) {
            let neg_bits = (-f64::from_bits(bits)).to_bits();
            f64_consts.insert(raw_res.id, neg_bits);
            new_ops.push(OpKind::Generic {
                op_name: String::from("arith.constant"),
                operands: Vec::new(),
                results: vec![raw_res],
                attrs: vec![(String::from("value"), MlirAttr::F64Bits(neg_bits))],
            });
        } else {
            new_ops.push(OpKind::Generic {
                op_name: String::from("llvm.fneg"),
                operands: vec![raw0],
                results: vec![raw_res],
                attrs: Vec::new(),
            });
        }
        unboxed_f64.insert(res.id, raw_res);
        new_ops.push(OpKind::Generic {
            op_name: String::from("hloml.const_float"),
            operands: vec![raw_res],
            results: vec![res],
            attrs: Vec::new(),
        });
        return true;
    }

    let rhs_v = hloml_op_at(operands, 1);
    let (Some(&rl), Some(&rr)) = (unboxed_f64.get(&lhs_v.id), unboxed_f64.get(&rhs_v.id)) else {
        return false;
    };
    let raw_res = SsaVal {
        id: *next_ssa,
        ty: MlirType::Builtin(BuiltinScalarType::F64),
    };
    *next_ssa = next_ssa.saturating_add(1);
    if let (Some(&bl), Some(&br)) = (f64_consts.get(&rl.id), f64_consts.get(&rr.id)) {
        let fl = f64::from_bits(bl);
        let fr = f64::from_bits(br);
        let fv = match op_name {
            "hloml.float_add" => fl + fr,
            "hloml.float_sub" => fl - fr,
            "hloml.float_mul" => fl * fr,
            _ => fl / fr,
        };
        let out_bits = fv.to_bits();
        f64_consts.insert(raw_res.id, out_bits);
        new_ops.push(OpKind::Generic {
            op_name: String::from("arith.constant"),
            operands: Vec::new(),
            results: vec![raw_res],
            attrs: vec![(String::from("value"), MlirAttr::F64Bits(out_bits))],
        });
    } else {
        let llvm_fop = match op_name {
            "hloml.float_add" => "llvm.fadd",
            "hloml.float_sub" => "llvm.fsub",
            "hloml.float_mul" => "llvm.fmul",
            _ => "llvm.fdiv",
        };
        new_ops.push(OpKind::Generic {
            op_name: String::from(llvm_fop),
            operands: vec![rl, rr],
            results: vec![raw_res],
            attrs: Vec::new(),
        });
    }
    unboxed_f64.insert(res.id, raw_res);
    new_ops.push(OpKind::Generic {
        op_name: String::from("hloml.const_float"),
        operands: vec![raw_res],
        results: vec![res],
        attrs: Vec::new(),
    });
    true
}

/// Deduplicates `box_int32` / `box_int64` / `box_nativeint` on identical raw scalar inputs.
///
/// # Arguments
/// * `operands` - Box op operands.
/// * `results` - Box op results.
/// * `table` - Canonical `raw_id -> boxed_val` map.
/// * `subst` - Active SSA substitution map.
///
/// # Returns
/// `true` if a duplicate box operation was folded into `subst`.
pub(super) fn dedup_boxed_int(
    operands: &[SsaVal],
    results: &[SsaVal],
    table: &mut BTreeMap<u32, SsaVal>,
    subst: &mut BTreeMap<u32, SsaVal>,
) -> bool {
    let raw_v = hloml_op_at(operands, 0);
    let res = hloml_op_at(results, 0);
    if let Some(&existing) = table.get(&raw_v.id) {
        subst.insert(res.id, existing);
        return true;
    }
    table.insert(raw_v.id, res);
    false
}

/// Mutable constant and scalar-unboxing state used during `fold_scalars_and_unbox_in_fn`.
#[derive(Default)]
pub(super) struct ScalarFoldState {
    /// Known `i1` constants (`ssa_id -> AttrFlag`).
    pub(super) i1_consts: BTreeMap<u32, AttrFlag>,
    /// Known `i64` constants (`ssa_id -> i64`).
    pub(super) i64_consts: BTreeMap<u32, i64>,
    /// Known `f64` constants (`ssa_id -> raw_bits`).
    pub(super) f64_consts: BTreeMap<u32, u64>,
    /// Known 63-bit OCaml `int` constants (`ssa_id -> OcamlInt63`).
    pub(super) int63_consts: BTreeMap<u32, OcamlInt63>,
    /// Known `!hloml.bool` constants (`ssa_id -> AttrFlag`).
    pub(super) bool_consts: BTreeMap<u32, AttrFlag>,
    /// Unboxed `f64` scalar companion for `!hloml.float` values.
    pub(super) unboxed_f64: BTreeMap<u32, SsaVal>,
    /// Canonical `box_int32` table (`raw_id -> boxed`).
    pub(super) boxed_i32: BTreeMap<u32, SsaVal>,
    /// Canonical `box_int64` table (`raw_id -> boxed`).
    pub(super) boxed_i64: BTreeMap<u32, SsaVal>,
    /// Canonical `box_nativeint` table (`raw_id -> boxed`).
    pub(super) boxed_nat: BTreeMap<u32, SsaVal>,
    /// Active SSA substitution map.
    pub(super) subst: BTreeMap<u32, SsaVal>,
}

impl ScalarFoldState {
    /// Records constant definitions (`arith.constant`, `const_int`, `const_bool`, `const_float`).
    ///
    /// # Arguments
    /// * `op_name` - Operation name string.
    /// * `operands` - Operation operands.
    /// * `results` - Operation results.
    /// * `attrs` - Operation attributes.
    pub(super) fn record_const_def(
        &mut self,
        op_name: &str,
        operands: &[SsaVal],
        results: &[SsaVal],
        attrs: &[(String, MlirAttr)],
    ) {
        let op0 = hloml_op_at(operands, 0);
        let res = hloml_op_at(results, 0);
        match op_name {
            "arith.constant" => match find_attr(attrs, "value") {
                Some(MlirAttr::Flag(fl)) => {
                    self.i1_consts.insert(res.id, *fl);
                }
                Some(MlirAttr::I64(v)) => {
                    self.i64_consts.insert(res.id, *v);
                }
                Some(MlirAttr::F64Bits(bits)) => {
                    self.f64_consts.insert(res.id, *bits);
                }
                _ => {}
            },
            "hloml.const_int" => {
                if let Some(&raw) = self.i64_consts.get(&op0.id) {
                    self.int63_consts
                        .insert(res.id, OcamlInt63::from_wrapping_i64(raw));
                }
            }
            "hloml.const_bool" => {
                if let Some(&fl) = self.i1_consts.get(&op0.id) {
                    self.bool_consts.insert(res.id, fl);
                }
            }
            "hloml.const_float" => {
                self.unboxed_f64.insert(res.id, op0);
            }
            _ => {}
        }
    }

    /// Attempts to constant-fold `hloml.cmp` on two known [`OcamlInt63`] operands.
    ///
    /// # Arguments
    /// * `operands` - `[lhs, rhs]`.
    /// * `results` - `[res_bool]`.
    /// * `attrs` - Optional `predicate` attribute.
    /// * `next_ssa` - Mutable SSA allocator.
    /// * `new_ops` - Output operation buffer.
    ///
    /// # Returns
    /// `true` if folded into `arith.constant` + `hloml.const_bool`.
    pub(super) fn try_fold_cmp(
        &mut self,
        operands: &[SsaVal],
        results: &[SsaVal],
        attrs: &[(String, MlirAttr)],
        next_ssa: &mut u32,
        new_ops: &mut Vec<OpKind>,
    ) -> bool {
        let lhs_v = hloml_op_at(operands, 0);
        let rhs_v = hloml_op_at(operands, 1);
        let res = hloml_op_at(results, 0);
        let pred_s = match find_attr(attrs, "predicate") {
            Some(MlirAttr::Str(s)) => s.as_str(),
            _ => "eq",
        };
        let (Some(&lc), Some(&rc)) = (
            self.int63_consts.get(&lhs_v.id),
            self.int63_consts.get(&rhs_v.id),
        ) else {
            return false;
        };
        let Some(flag) = fold_int63_cmp(pred_s, lc, rc) else {
            return false;
        };
        let raw_b = SsaVal {
            id: *next_ssa,
            ty: MlirType::Builtin(BuiltinScalarType::I1),
        };
        *next_ssa = next_ssa.saturating_add(1);
        self.i1_consts.insert(raw_b.id, flag);
        self.bool_consts.insert(res.id, flag);
        new_ops.push(OpKind::Generic {
            op_name: String::from("arith.constant"),
            operands: Vec::new(),
            results: vec![raw_b],
            attrs: vec![(String::from("value"), MlirAttr::Flag(flag))],
        });
        new_ops.push(OpKind::Generic {
            op_name: String::from("hloml.const_bool"),
            operands: vec![raw_b],
            results: vec![res],
            attrs: Vec::new(),
        });
        true
    }

    /// Attempts to fold `hloml.int_neg` or boolean `hloml.switch_int`.
    ///
    /// # Arguments
    /// * `op_name` - Operation name string.
    /// * `operands` - Unary operand slice.
    /// * `results` - Single result slice.
    /// * `next_ssa` - Mutable SSA allocator.
    /// * `new_ops` - Output operation buffer.
    ///
    /// # Returns
    /// `true` if folded.
    pub(super) fn try_fold_unary_scalar(
        &mut self,
        op_name: &str,
        operands: &[SsaVal],
        results: &[SsaVal],
        next_ssa: &mut u32,
        new_ops: &mut Vec<OpKind>,
    ) -> bool {
        let op0 = hloml_op_at(operands, 0);
        let res = hloml_op_at(results, 0);
        if op_name == "hloml.int_neg"
            && let Some(&c) = self.int63_consts.get(&op0.id)
        {
            let folded = OcamlInt63::from_wrapping_i64(0_i64.wrapping_sub(c.raw()));
            emit_const_int63(
                folded,
                res,
                next_ssa,
                &mut self.i64_consts,
                &mut self.int63_consts,
                new_ops,
            );
            return true;
        }
        if op_name == "hloml.switch_int"
            && res.ty == MlirType::Builtin(BuiltinScalarType::I1)
            && let Some(&flag) = self.bool_consts.get(&op0.id)
        {
            self.i1_consts.insert(res.id, flag);
            new_ops.push(OpKind::Generic {
                op_name: String::from("arith.constant"),
                operands: Vec::new(),
                results: vec![res],
                attrs: vec![(String::from("value"), MlirAttr::Flag(flag))],
            });
            return true;
        }
        false
    }
}

/// Performs a single pass of 63-bit integer constant folding and local scalar unboxing inside `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to transform in place.
pub(super) fn fold_scalars_and_unbox_in_fn(fn_spec: &mut FunctionSpec) {
    let mut st = ScalarFoldState::default();
    let mut next_ssa = fn_spec.num_ssa_vals;

    for blk in &mut fn_spec.blocks {
        let old_ops = std::mem::take(&mut blk.ops);
        let mut new_ops = Vec::with_capacity(old_ops.len());

        for mut op in old_ops {
            rewrite_op_operands(&mut op, &st.subst);
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = &op
            {
                st.record_const_def(op_name, operands, results, attrs);
                match op_name.as_str() {
                    "hloml.box_int32"
                        if dedup_boxed_int(operands, results, &mut st.boxed_i32, &mut st.subst) =>
                    {
                        continue;
                    }
                    "hloml.box_int64"
                        if dedup_boxed_int(operands, results, &mut st.boxed_i64, &mut st.subst) =>
                    {
                        continue;
                    }
                    "hloml.box_nativeint"
                        if dedup_boxed_int(operands, results, &mut st.boxed_nat, &mut st.subst) =>
                    {
                        continue;
                    }
                    "hloml.int_neg" | "hloml.switch_int"
                        if st.try_fold_unary_scalar(
                            op_name,
                            operands,
                            results,
                            &mut next_ssa,
                            &mut new_ops,
                        ) =>
                    {
                        continue;
                    }
                    "hloml.cmp"
                        if st.try_fold_cmp(
                            operands,
                            results,
                            attrs,
                            &mut next_ssa,
                            &mut new_ops,
                        ) =>
                    {
                        continue;
                    }
                    "hloml.float_neg" | "hloml.float_add" | "hloml.float_sub"
                    | "hloml.float_mul" | "hloml.float_div"
                        if try_unbox_or_fold_float_op(
                            op_name,
                            operands,
                            results,
                            &mut st.f64_consts,
                            &mut st.unboxed_f64,
                            &mut next_ssa,
                            &mut new_ops,
                        ) =>
                    {
                        continue;
                    }
                    other
                        if Int63BinOp::from_op_name(other).is_some_and(|binop| {
                            try_fold_int63_op(
                                binop,
                                (operands, results),
                                &mut next_ssa,
                                &mut st.i64_consts,
                                &mut st.int63_consts,
                                &mut st.subst,
                                &mut new_ops,
                            )
                        }) =>
                    {
                        continue;
                    }
                    _ => {}
                }
            }
            new_ops.push(op);
        }
        blk.ops = new_ops;
    }
    fn_spec.num_ssa_vals = next_ssa;
    fold_pack_unpack_and_box_in_fn(fn_spec);
}

/// Attempts constant folding or algebraic identity simplification (`+ 0`, `- 0`, `* 1`) on `hloml.int_*`.
///
/// # Arguments
/// * `binop` - [`Int63BinOp`] binary operation kind.
/// * `io` - Pair `(operands, results)` slices.
/// * `next_ssa` - Mutable SSA allocator.
/// * `i64_consts` - Known `i64` constant map.
/// * `int63_consts` - Known [`OcamlInt63`] constant map.
/// * `subst` - Active SSA substitution map.
/// * `new_ops` - Output operation buffer.
///
/// # Returns
/// `true` if `binop` was constant-folded or simplified.
pub(super) fn try_fold_int63_op(
    binop: Int63BinOp,
    io: (&[SsaVal], &[SsaVal]),
    next_ssa: &mut u32,
    i64_consts: &mut BTreeMap<u32, i64>,
    int63_consts: &mut BTreeMap<u32, OcamlInt63>,
    subst: &mut BTreeMap<u32, SsaVal>,
    new_ops: &mut Vec<OpKind>,
) -> bool {
    let (operands, results) = io;
    let lhs_v = hloml_op_at(operands, 0);
    let rhs_v = hloml_op_at(operands, 1);
    let res = hloml_op_at(results, 0);
    if let (Some(&lc), Some(&rc)) = (int63_consts.get(&lhs_v.id), int63_consts.get(&rhs_v.id))
        && let Some(folded) = fold_int63_binop(binop, lc, rc)
    {
        emit_const_int63(folded, res, next_ssa, i64_consts, int63_consts, new_ops);
        return true;
    }
    if binop == Int63BinOp::Add && int63_consts.get(&rhs_v.id).is_some_and(|c| c.raw() == 0) {
        subst.insert(res.id, lhs_v);
        return true;
    }
    if binop == Int63BinOp::Add && int63_consts.get(&lhs_v.id).is_some_and(|c| c.raw() == 0) {
        subst.insert(res.id, rhs_v);
        return true;
    }
    if binop == Int63BinOp::Sub && int63_consts.get(&rhs_v.id).is_some_and(|c| c.raw() == 0) {
        subst.insert(res.id, lhs_v);
        return true;
    }
    if binop == Int63BinOp::Mul && int63_consts.get(&rhs_v.id).is_some_and(|c| c.raw() == 1) {
        subst.insert(res.id, lhs_v);
        return true;
    }
    if binop == Int63BinOp::Mul && int63_consts.get(&lhs_v.id).is_some_and(|c| c.raw() == 1) {
        subst.insert(res.id, rhs_v);
        return true;
    }
    false
}

/// Appends `arith.constant` + `hloml.const_int` for a folded [`OcamlInt63`] into `out_ops`.
///
/// # Arguments
/// * `val` - Folded [`OcamlInt63`] value.
/// * `res` - Destination `!hloml.int` [`SsaVal`].
/// * `next_ssa` - Mutable SSA ID allocator.
/// * `i64_consts` - Known `i64` constant map.
/// * `int63_consts` - Known [`OcamlInt63`] constant map.
/// * `out_ops` - Output block operation buffer.
pub(super) fn emit_const_int63(
    val: OcamlInt63,
    res: SsaVal,
    next_ssa: &mut u32,
    i64_consts: &mut BTreeMap<u32, i64>,
    int63_consts: &mut BTreeMap<u32, OcamlInt63>,
    out_ops: &mut Vec<OpKind>,
) {
    let raw_ssa = SsaVal {
        id: *next_ssa,
        ty: MlirType::Builtin(BuiltinScalarType::I64),
    };
    *next_ssa = next_ssa.saturating_add(1);
    i64_consts.insert(raw_ssa.id, val.raw());
    int63_consts.insert(res.id, val);
    out_ops.push(OpKind::Generic {
        op_name: String::from("arith.constant"),
        operands: Vec::new(),
        results: vec![raw_ssa],
        attrs: vec![(String::from("value"), MlirAttr::I64(val.raw()))],
    });
    out_ops.push(OpKind::Generic {
        op_name: String::from("hloml.const_int"),
        operands: vec![raw_ssa],
        results: vec![res],
        attrs: Vec::new(),
    });
}

/// Expands non-recursive local helper calls (`<= 32` ops) inside a cloned effect handler `body_fn`.
///
/// # Arguments
/// * `body_fn` - Handler body [`FunctionSpec`].
/// * `module_fns` - Defined functions in the enclosing module.
///
/// # Returns
/// Helper-inlined [`FunctionSpec`] clone.
pub(super) fn inline_helpers_for_effect_body(
    body_fn: &FunctionSpec,
    module_fns: &BTreeMap<String, FunctionSpec>,
) -> FunctionSpec {
    let mut work = body_fn.clone();
    collapse_trivial_jump_chains(&mut work);
    let all_fns: Vec<FunctionSpec> = module_fns.values().cloned().collect();
    let call_graph = build_module_call_graph(&all_fns);

    for _round in 0..3_u8 {
        let mut chosen: Option<ChosenInlineSite> = None;
        for (b_idx, blk) in work.blocks.iter().enumerate() {
            for (o_idx, op) in blk.ops.iter().enumerate() {
                if let OpKind::FuncCall {
                    callee,
                    args,
                    results,
                } = op
                    && let Some(callee_fn) = module_fns.get(callee)
                    && total_ops_in_fn(callee_fn) <= 32
                    && !call_graph_reaches(&call_graph, callee, callee)
                {
                    let mut clean_callee = callee_fn.clone();
                    collapse_trivial_jump_chains(&mut clean_callee);
                    chosen = Some(((b_idx, o_idx), args.clone(), results.clone(), clean_callee));
                    break;
                }
            }
            if chosen.is_some() {
                break;
            }
        }
        let Some((site, c_args, c_res, callee_fn)) = chosen else {
            break;
        };
        clone_and_inline_call_site(&mut work, site, (&c_args, &c_res), &callee_fn);
    }
    fold_pack_unpack_and_box_in_fn(&mut work);
    work
}

/// Checks whether `op_name` may dynamically perform an effect or transfer control across fibers.
///
/// # Arguments
/// * `op_name` - Generic operation name.
///
/// # Returns
/// `true` if `op_name` is an opaque call or fiber/handler operation.
pub(super) fn is_opaque_effect_op(op_name: &str) -> bool {
    matches!(
        op_name,
        "hloml.apply"
            | "hloml.direct_call"
            | "hloml.external_call"
            | "hloml.apply_functor"
            | "hloml.send_method"
            | "hloml.match_with_deep"
            | "hloml.try_region"
            | "hloml.push_try_trap"
            | "hloml.pop_try_trap"
            | "hloml.caught_exn"
            | "hloml.continue_deep"
            | "hloml.discontinue_deep"
            | "hloml.continue_with_shallow"
    )
}

/// Checks whether `callee` (and all its transitive callees in `module_fns`) is provably effect-free.
///
/// # Arguments
/// * `callee` - Root callee symbol name.
/// * `module_fns` - Defined functions in the module.
///
/// # Returns
/// `true` when every reachable callee is defined in `module_fns` and contains zero effect/opaque ops.
pub(super) fn is_effect_free_callee(
    callee: &str,
    module_fns: &BTreeMap<String, FunctionSpec>,
) -> bool {
    let mut visited: BTreeSet<&str> = BTreeSet::new();
    let mut worklist: Vec<&str> = vec![callee];
    while let Some(sym) = worklist.pop() {
        if !visited.insert(sym) {
            continue;
        }
        let Some(fn_spec) = module_fns.get(sym) else {
            return false;
        };
        for blk in &fn_spec.blocks {
            for op in &blk.ops {
                match op {
                    OpKind::Generic { op_name, .. } => {
                        if op_name == "hloml.perform" || is_opaque_effect_op(op_name) {
                            return false;
                        }
                    }
                    OpKind::FuncCall { callee: next, .. } => {
                        worklist.push(next.as_str());
                    }
                    OpKind::FuncReturn { .. }
                    | OpKind::CfBr { .. }
                    | OpKind::CfCondBr { .. }
                    | OpKind::CfSwitch { .. } => {}
                }
            }
        }
    }
    true
}

/// Parameter layout of a deep effect clause `effc_fn`.
#[derive(Clone, Debug)]
pub(super) enum EffcParamLayout {
    /// Direct `(caps..., %eff: !hloml.effect, %k: !hloml.cont_deep)` layout.
    Direct {
        /// Number of leading captured environment arguments.
        num_caps: usize,
        /// SSA ID of the `!hloml.effect` parameter.
        eff_id: u32,
        /// SSA ID of the `!hloml.cont_deep` parameter.
        k_id: u32,
    },
    /// Tuple-packed `(caps..., %pair: !hloml.tuple)` layout emitted by `pattern_compile.rs`.
    TuplePair {
        /// Number of leading captured environment arguments.
        num_caps: usize,
        /// SSA ID of the `!hloml.tuple` `(eff, k)` parameter.
        pair_id: u32,
        /// Projected `!hloml.effect` SSA IDs (`project_field(%pair, 0)`).
        eff_ids: BTreeSet<u32>,
        /// Projected `!hloml.cont_deep` SSA IDs (`project_field(%pair, 1)`).
        k_ids: BTreeSet<u32>,
    },
}

impl EffcParamLayout {
    /// Returns the number of leading captured environment parameters on `effc_fn`.
    ///
    /// # Returns
    /// Capture parameter count.
    pub(super) const fn num_caps(&self) -> usize {
        match self {
            Self::Direct { num_caps, .. } | Self::TuplePair { num_caps, .. } => *num_caps,
        }
    }
}

/// Extracts and validates the `(eff, k)` parameter layout of `effc_fn`.
///
/// # Arguments
/// * `effc_fn` - Reachability-pruned effect-clause [`FunctionSpec`].
/// * `int_consts` - Pre-scanned `!hloml.int` constant map for `effc_fn`.
///
/// # Returns
/// Validated [`EffcParamLayout`], or `None` if `effc_fn` has an incompatible parameter signature.
pub(super) fn extract_effc_param_layout(
    effc_fn: &FunctionSpec,
    int_consts: &BTreeMap<u32, i64>,
) -> Option<EffcParamLayout> {
    let entry_args: &[SsaVal] = effc_fn.blocks.first().map_or(&[], |b| b.args.as_slice());
    let len = entry_args.len();
    let last_arg = entry_args.last().copied()?;

    if len >= 2 && last_arg.ty == MlirType::Hloml(HlomlType::ContDeep) {
        let eff_arg = hloml_op_at(entry_args, len.saturating_sub(2));
        if eff_arg.ty == MlirType::Hloml(HlomlType::Effect) {
            return Some(EffcParamLayout::Direct {
                num_caps: len.saturating_sub(2),
                eff_id: eff_arg.id,
                k_id: last_arg.id,
            });
        }
    }

    if last_arg.ty != MlirType::Hloml(HlomlType::Tuple) {
        return None;
    }
    let pair_id = last_arg.id;
    let mut eff_ids = BTreeSet::new();
    let mut k_ids = BTreeSet::new();

    for blk in &effc_fn.blocks {
        for op in &blk.ops {
            match op {
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    ..
                } => {
                    if operands.iter().any(|v| v.id == pair_id) {
                        if op_name != "hloml.project_field" {
                            return None;
                        }
                        let idx_val = int_consts.get(&hloml_op_at(operands, 1).id).copied()?;
                        let res = hloml_op_at(results, 0);
                        if idx_val == 0 && res.ty == MlirType::Hloml(HlomlType::Effect) {
                            eff_ids.insert(res.id);
                        } else if idx_val == 1 && res.ty == MlirType::Hloml(HlomlType::ContDeep) {
                            k_ids.insert(res.id);
                        } else {
                            return None;
                        }
                    }
                }
                OpKind::FuncCall { args: ops, .. }
                | OpKind::FuncReturn { operands: ops }
                | OpKind::CfBr { args: ops, .. } => {
                    if ops.iter().any(|v| v.id == pair_id) {
                        return None;
                    }
                }
                OpKind::CfCondBr {
                    true_args,
                    false_args,
                    ..
                } => {
                    if true_args
                        .iter()
                        .chain(false_args.iter())
                        .any(|v| v.id == pair_id)
                    {
                        return None;
                    }
                }
                OpKind::CfSwitch {
                    default_args,
                    cases,
                    ..
                } => {
                    if default_args.iter().any(|v| v.id == pair_id)
                        || cases
                            .iter()
                            .any(|(_, _, c_args)| c_args.iter().any(|v| v.id == pair_id))
                    {
                        return None;
                    }
                }
            }
        }
    }

    Some(EffcParamLayout::TuplePair {
        num_caps: len.saturating_sub(1),
        pair_id,
        eff_ids,
        k_ids,
    })
}

/// Path state while verifying one-shot tail-resumptiveness across an acyclic `effc_fn` DAG.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum EffcPathState {
    /// No terminal continuation or abort action has executed on this path yet.
    NoneYet,
    /// `hloml.continue_deep(k, val)` executed; `u32` tracks the expected tail-returned SSA ID.
    TailResumed(u32),
    /// `hloml.discontinue_deep` or `hloml.raise` executed on this path.
    Aborted,
}

/// Verifies that `k_ids` never escape and all `perform` ops inside `effc_fn` are default forwards.
///
/// # Arguments
/// * `effc_fn` - Reachability-pruned `effc_fn`.
/// * `eff_ids` - Valid `!hloml.effect` parameter/projection SSA IDs.
/// * `k_ids` - Valid `!hloml.cont_deep` parameter/projection SSA IDs.
///
/// # Returns
/// `true` if `k_ids` are used exclusively as the continuation operand of `continue_deep`/`discontinue_deep`.
pub(super) fn verify_effc_k_and_performs(
    effc_fn: &FunctionSpec,
    eff_ids: &BTreeSet<u32>,
    k_ids: &BTreeSet<u32>,
) -> bool {
    let use_counts = count_ssa_uses(effc_fn);
    for blk in &effc_fn.blocks {
        let mut forwarded_perf_ids: BTreeSet<u32> = BTreeSet::new();
        for op in &blk.ops {
            match op {
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    ..
                } => {
                    let k_in_ops = operands.iter().any(|v| k_ids.contains(&v.id));
                    if op_name == "hloml.continue_deep" || op_name == "hloml.discontinue_deep" {
                        let k0 = hloml_op_at(operands, 0).id;
                        let tail_has_k = operands
                            .get(1..)
                            .is_some_and(|rest| rest.iter().any(|v| k_ids.contains(&v.id)));
                        if !k_ids.contains(&k0) || tail_has_k {
                            return false;
                        }
                        if op_name == "hloml.continue_deep" {
                            forwarded_perf_ids.remove(&hloml_op_at(operands, 1).id);
                        }
                    } else if k_in_ops || is_opaque_effect_op(op_name) {
                        return false;
                    } else if op_name == "hloml.perform" {
                        let eff_arg = hloml_op_at(operands, 0).id;
                        let perf_res = hloml_op_at(results, 0).id;
                        if !eff_ids.contains(&eff_arg) || use_counts.get(&perf_res) != Some(&1) {
                            return false;
                        }
                        forwarded_perf_ids.insert(perf_res);
                    } else if (op_name == "hloml.box_val" || op_name == "hloml.unbox_val")
                        && forwarded_perf_ids.remove(&hloml_op_at(operands, 0).id)
                    {
                        let r_id = hloml_op_at(results, 0).id;
                        if use_counts.get(&r_id) != Some(&1) {
                            return false;
                        }
                        forwarded_perf_ids.insert(r_id);
                    }
                }
                OpKind::FuncCall { args: ops, .. }
                | OpKind::FuncReturn { operands: ops }
                | OpKind::CfBr { args: ops, .. } => {
                    if ops.iter().any(|v| k_ids.contains(&v.id)) {
                        return false;
                    }
                }
                OpKind::CfCondBr {
                    true_args,
                    false_args,
                    ..
                } => {
                    if true_args
                        .iter()
                        .chain(false_args.iter())
                        .any(|v| k_ids.contains(&v.id))
                    {
                        return false;
                    }
                }
                OpKind::CfSwitch {
                    default_args,
                    cases,
                    ..
                } => {
                    if default_args.iter().any(|v| k_ids.contains(&v.id))
                        || cases
                            .iter()
                            .any(|(_, _, c_args)| c_args.iter().any(|v| k_ids.contains(&v.id)))
                    {
                        return false;
                    }
                }
            }
        }
        if !forwarded_perf_ids.is_empty() {
            return false;
        }
    }
    true
}
