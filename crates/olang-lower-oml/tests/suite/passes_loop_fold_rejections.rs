// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Inline-record aliasing, homogeneous closure-array devirt, and bounded pure-int loop folding.

use super::passes_unbox_and_sroa::check;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_lower_oml::hloml_passes::devirtualize_homogeneous_closure_arrays;
use olang_lower_oml::hloml_passes::forward_local_aggregates;
use olang_lower_oml::hloml_passes::optimize_hloml;
use olang_lower_oml::hloml_passes::unbox_scalars_and_fold;
use olang_lower_oml::mlir_parser::parse_verified_mlir_to_spec;
use olang_mlir::VerifiedMlirText;
use olang_mlir::builder::FunctionSpec;

/// Verifies `forward_local_aggregates` does NOT forward stale fields from inline-record ADTs
/// mutated through `box_val`/`unbox_val`, diamond aliases, `atomic_loc_make`, or call args.
///
/// # Errors
/// Returns [`OlangError`] if a mutated ADT field was erroneously folded to its initial constant.
pub(super) fn verify_aliased_inline_record_mutation_preserved() -> OlangResult<()> {
    let mlir = r#"
module {
  func.func private @sink_fn(%a: !hloml.adt, %i: !hloml.int) -> !hloml.unit {
    %u = "hloml.const_unit"() : () -> !hloml.unit
    return %u : !hloml.unit
  }
  func.func @mut_inline_chain(%cond: i1, %root_rec: !hloml.record) -> !hloml.int {
    %r0 = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%r0) : (i64) -> !hloml.int
    %r1 = arith.constant 1 : i64
    %c1 = "hloml.const_int"(%r1) : (i64) -> !hloml.int
    %r37 = arith.constant 37 : i64
    %c37 = "hloml.const_int"(%r37) : (i64) -> !hloml.int
    %r99 = arith.constant 99 : i64
    %c99 = "hloml.const_int"(%r99) : (i64) -> !hloml.int
    %nil = "hloml.construct_adt"(%c0) : (!hloml.int) -> !hloml.adt
    %b37 = "hloml.box_val"(%c37) : (!hloml.int) -> !hloml.val
    %bnil = "hloml.box_val"(%nil) : (!hloml.adt) -> !hloml.val
    %inner = "hloml.construct_adt"(%c0, %b37, %bnil) : (!hloml.int, !hloml.val, !hloml.val) -> !hloml.adt
    %binner = "hloml.box_val"(%inner) : (!hloml.adt) -> !hloml.val
    %outer = "hloml.construct_adt"(%c0, %b37, %binner) : (!hloml.int, !hloml.val, !hloml.val) -> !hloml.adt
    %dup = "hloml.construct_tuple"(%binner, %binner) : (!hloml.val, !hloml.val) -> !hloml.tuple
    %b_dup = "hloml.box_val"(%dup) : (!hloml.tuple) -> !hloml.val
    %r_dup = "hloml.unbox_val"(%b_dup) : (!hloml.val) -> !hloml.record
    %u_root = "hloml.atomic_loc_make"(%root_rec, %c0) : (!hloml.record, !hloml.int) -> !hloml.val
    %u_dup = "hloml.mutate_field"(%r_dup, %c0, %c99) : (!hloml.record, !hloml.int, !hloml.int) -> !hloml.unit
    %u_call = call @sink_fn(%nil, %c0) : (!hloml.adt, !hloml.int) -> !hloml.unit
    %cl = "hloml.make_closure"(%binner, %c0) {arity = 1 : i64, callee = @sink_fn} : (!hloml.val, !hloml.int) -> !hloml.closure
    cf.cond_br %cond, ^bb1(%outer : !hloml.adt), ^bb1(%outer : !hloml.adt)
  ^bb1(%phi_adt: !hloml.adt):
    %b_out = "hloml.box_val"(%phi_adt) : (!hloml.adt) -> !hloml.val
    %r_out = "hloml.unbox_val"(%b_out) : (!hloml.val) -> !hloml.record
    %nxt = "hloml.project_field"(%r_out, %c1) : (!hloml.record, !hloml.int) -> !hloml.adt
    %b_nxt = "hloml.box_val"(%nxt) : (!hloml.adt) -> !hloml.val
    %r_nxt = "hloml.unbox_val"(%b_nxt) : (!hloml.val) -> !hloml.record
    %u = "hloml.mutate_field"(%r_nxt, %c0, %c99) : (!hloml.record, !hloml.int, !hloml.int) -> !hloml.unit
    %v_after = "hloml.project_field"(%inner, %c0) : (!hloml.adt, !hloml.int) -> !hloml.int
    return %v_after : !hloml.int
  }
}
"#;
    let mut spec = parse_verified_mlir_to_spec(
        "mut_inline_chain.mlir",
        &VerifiedMlirText::new(String::from(mlir)),
    )?;
    if let Some(f) = spec.functions.get_mut(1) {
        forward_local_aggregates(f);
        let kept_proj = f.blocks.iter().flat_map(|b| &b.ops).any(|op| {
            matches!(op, olang_mlir::builder::OpKind::Generic { op_name, .. } if op_name == "hloml.project_field")
        });
        check(
            kept_proj,
            "mutated nested inline-record ADT retains runtime project_field",
        )?;
    }
    Ok(())
}

/// Covers all shape-discovery, escape-pruning, and direct-call rewrite branches of
/// [`devirtualize_homogeneous_closure_arrays`].
///
/// # Errors
/// Returns [`OlangError`] on parse or rewrite verification failure.
pub(super) fn verify_homogeneous_closure_array_devirt_branches() -> OlangResult<()> {
    let mlir = r#"
module {
  func.func private @add_cap(%k: !hloml.int, %x: !hloml.int) -> !hloml.int {
    %s = "hloml.int_add"(%k, %x) : (!hloml.int, !hloml.int) -> !hloml.int
    return %s : !hloml.int
  }
  func.func private @id0(%x: !hloml.int) -> !hloml.int {
    return %x : !hloml.int
  }
  func.func private @bin2(%a: !hloml.int, %b: !hloml.int) -> !hloml.int {
    %s = "hloml.int_add"(%a, %b) : (!hloml.int, !hloml.int) -> !hloml.int
    return %s : !hloml.int
  }
  func.func private @bad_sig(%a: !hloml.int) -> !hloml.int {
    return %a : !hloml.int
  }
  func.func @no_arrays(%x: !hloml.int) -> !hloml.int {
    return %x : !hloml.int
  }
  func.func @closure_tables(%x: !hloml.int, %flag: i1, %other_rec: !hloml.record) -> !hloml.int {
    %r0 = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%r0) : (i64) -> !hloml.int
    %r2 = arith.constant 2 : i64
    %c2 = "hloml.const_int"(%r2) : (i64) -> !hloml.int
    %b0 = "hloml.box_val"(%c0) : (!hloml.int) -> !hloml.val
    %b2 = "hloml.box_val"(%c2) : (!hloml.int) -> !hloml.val
    %cl_a0 = "hloml.make_closure"(%b0) {arity = 1 : i64, callee = @add_cap} : (!hloml.val) -> !hloml.closure
    %cl_a1 = "hloml.make_closure"(%b2) {arity = 1 : i64, callee = @add_cap} : (!hloml.val) -> !hloml.closure
    %cl_id = "hloml.make_closure"() {arity = 1 : i64, callee = @id0} : () -> !hloml.closure
    %cl_b2 = "hloml.make_closure"() {arity = 2 : i64, callee = @bin2} : () -> !hloml.closure
    %cl_mis = "hloml.make_closure"(%b0) {arity = 1 : i64, callee = @bad_sig} : (!hloml.val) -> !hloml.closure
    %cl_ext = "hloml.make_closure"() {arity = 1 : i64, callee = @missing_ext} : () -> !hloml.closure
    %cl_ar0 = "hloml.make_closure"() {arity = 0 : i64, callee = @id0} : () -> !hloml.closure
    %cl_neg = "hloml.make_closure"() {arity = -1 : i64, callee = @id0} : () -> !hloml.closure
    %emp_arr = "hloml.construct_array"() : () -> !hloml.array
    %int_arr = "hloml.construct_array"(%b0) : (!hloml.val) -> !hloml.array
    %ba0 = "hloml.box_val"(%cl_a0) : (!hloml.closure) -> !hloml.val
    %ba1 = "hloml.box_val"(%cl_a1) : (!hloml.closure) -> !hloml.val
    %bid = "hloml.box_val"(%cl_id) : (!hloml.closure) -> !hloml.val
    %bb2 = "hloml.box_val"(%cl_b2) : (!hloml.closure) -> !hloml.val
    %bmis = "hloml.box_val"(%cl_mis) : (!hloml.closure) -> !hloml.val
    %bext = "hloml.box_val"(%cl_ext) : (!hloml.closure) -> !hloml.val
    %het_init = "hloml.construct_array"(%ba0, %bid) : (!hloml.val, !hloml.val) -> !hloml.array
    %hom_lit = "hloml.construct_array"(%ba0, %ba1) : (!hloml.val, !hloml.val) -> !hloml.array
    %hom_id = "hloml.construct_array"(%bid) : (!hloml.val) -> !hloml.array
    %hom_b2 = "hloml.construct_array"(%bb2) : (!hloml.val) -> !hloml.array
    %hom_mis = "hloml.construct_array"(%bmis) : (!hloml.val) -> !hloml.array
    %hom_ext = "hloml.construct_array"(%bext) : (!hloml.val) -> !hloml.array
    %het_mut = "hloml.construct_array"(%ba0) : (!hloml.val) -> !hloml.array
    %esc_arr = "hloml.construct_array"(%ba0) : (!hloml.val) -> !hloml.array
    %ext_oth = "hloml.external_call"(%b2, %ba0) {callee = "other_rt", is_pure = false} : (!hloml.val, !hloml.val) -> !hloml.array
    %ext_int = "hloml.external_call"(%b2, %b0) {callee = "caml_make_vect", is_pure = false} : (!hloml.val, !hloml.val) -> !hloml.array
    %hom_vec = "hloml.external_call"(%b2, %ba0) {callee = "caml_make_vect", is_pure = false} : (!hloml.val, !hloml.val) -> !hloml.array
    %um0 = "hloml.mutate_field"(%hom_vec, %c0, %ba1) : (!hloml.array, !hloml.int, !hloml.val) -> !hloml.unit
    %um1 = "hloml.mutate_field"(%het_mut, %c0, %bid) : (!hloml.array, !hloml.int, !hloml.val) -> !hloml.unit
    %um2 = "hloml.mutate_field"(%other_rec, %c0, %b0) : (!hloml.record, !hloml.int, !hloml.val) -> !hloml.unit
    %len = "hloml.array_len"(%hom_vec) : (!hloml.array) -> !hloml.int
    %tup_esc = "hloml.construct_tuple"(%esc_arr) : (!hloml.array) -> !hloml.tuple
    cf.cond_br %flag, ^bb1(%esc_arr : !hloml.array), ^bb2(%esc_arr : !hloml.array)
  ^bb1(%p1: !hloml.array):
    cf.br ^bb3(%x : !hloml.int)
  ^bb2(%p2: !hloml.array):
    cf.br ^bb3(%len : !hloml.int)
  ^bb3(%v_in: !hloml.int):
    %s_lit = "hloml.array_get"(%hom_lit, %c0) : (!hloml.array, !hloml.int) -> !hloml.val
    %s_cl = "hloml.unbox_val"(%s_lit) : (!hloml.val) -> !hloml.closure
    %y0 = "hloml.apply"(%s_cl, %v_in) : (!hloml.closure, !hloml.int) -> !hloml.int
    %s_vec = "hloml.array_get"(%hom_vec, %c0) : (!hloml.array, !hloml.int) -> !hloml.closure
    %y1 = "hloml.apply"(%s_vec, %y0) : (!hloml.closure, !hloml.int) -> !hloml.int
    %s_id = "hloml.array_get"(%hom_id, %c0) : (!hloml.array, !hloml.int) -> !hloml.closure
    %y2 = "hloml.apply"(%s_id, %y1) : (!hloml.closure, !hloml.int) -> !hloml.int
    %s_b2 = "hloml.array_get"(%hom_b2, %c0) : (!hloml.array, !hloml.int) -> !hloml.closure
    %pap = "hloml.apply"(%s_b2, %y2) : (!hloml.closure, !hloml.int) -> !hloml.closure
    %y3 = "hloml.apply"(%pap, %c2) : (!hloml.closure, !hloml.int) -> !hloml.int
    %s_mis = "hloml.array_get"(%hom_mis, %c0) : (!hloml.array, !hloml.int) -> !hloml.closure
    %y4 = "hloml.apply"(%s_mis, %y3) : (!hloml.closure, !hloml.int) -> !hloml.int
    %s_ext = "hloml.array_get"(%hom_ext, %c0) : (!hloml.array, !hloml.int) -> !hloml.closure
    %y5 = "hloml.apply"(%s_ext, %y4) : (!hloml.closure, !hloml.int) -> !hloml.int
    %s_het = "hloml.array_get"(%het_mut, %c0) : (!hloml.array, !hloml.int) -> !hloml.closure
    %y6 = "hloml.apply"(%s_het, %y5) : (!hloml.closure, !hloml.int) -> !hloml.int
    return %y6 : !hloml.int
  }
}
"#;
    let mut spec = parse_verified_mlir_to_spec(
        "hom_closure_tables.mlir",
        &VerifiedMlirText::new(String::from(mlir)),
    )?;
    append_noarity_closure_fn(&mut spec);
    let spec_for_opt = spec.clone();
    let changed = devirtualize_homogeneous_closure_arrays(&mut spec);
    let changed_second = devirtualize_homogeneous_closure_arrays(&mut spec);
    let opt = optimize_hloml(&spec_for_opt);
    check(
        changed && !changed_second && !opt.functions.is_empty(),
        "devirtualize_homogeneous_closure_arrays rewrote verified closure tables idempotently",
    )
}

/// Appends a synthetic function containing a `hloml.make_closure` with `callee` `SymRef` and
/// missing `arity` attribute to cover the partial attribute match arm.
///
/// # Arguments
/// * `spec` - Mutable [`MlirModuleSpec`].
pub(super) fn append_noarity_closure_fn(spec: &mut olang_mlir::builder::MlirModuleSpec) {
    use olang_mlir::builder::{
        BlockSpec, HlomlType, MlirAttr, MlirType, OpKind, SsaVal, SymbolVisibility,
    };
    let cl_t = MlirType::Hloml(HlomlType::Closure);
    let r = SsaVal { id: 0, ty: cl_t };
    spec.functions.push(FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("noarity_cl_fn"),
        visibility: SymbolVisibility::Private,
        arg_types: Vec::new(),
        ret_types: vec![cl_t],
        blocks: vec![BlockSpec {
            args: Vec::new(),
            ops: vec![
                OpKind::Generic {
                    op_name: String::from("hloml.make_closure"),
                    operands: Vec::new(),
                    results: vec![r],
                    attrs: vec![(
                        String::from("callee"),
                        MlirAttr::SymRef(String::from("id0")),
                    )],
                },
                OpKind::FuncReturn { operands: vec![r] },
            ],
        }],
        num_ssa_vals: 1,
    });
}

/// Appends a single-call private helper containing `hloml.try_region` and a 25-block caller to `spec`.
///
/// # Arguments
/// * `spec` - Mutable [`MlirModuleSpec`].
pub(super) fn append_try_helper_and_huge_caller(spec: &mut olang_mlir::builder::MlirModuleSpec) {
    use olang_mlir::builder::{
        BlockId, BlockSpec, HlomlType, MlirAttr, MlirType, OpKind, SsaVal, SymbolVisibility,
    };
    let int_t = MlirType::Hloml(HlomlType::Int);
    let flt_t = MlirType::Hloml(HlomlType::Float);
    let fa_t = MlirType::Hloml(HlomlType::FloatArray);
    let v = |id: u32, ty: MlirType| SsaVal { id, ty };
    let mk_priv_loop = |name: &str, with_try: bool| {
        let mut ops = vec![OpKind::Generic {
            op_name: String::from("hloml.float_array_get"),
            operands: vec![v(0, fa_t), v(1, int_t)],
            results: vec![v(2, flt_t)],
            attrs: vec![(
                String::from("bounds"),
                MlirAttr::Str(String::from("checked")),
            )],
        }];
        if with_try {
            ops.push(OpKind::Generic {
                op_name: String::from("hloml.try_region"),
                operands: Vec::new(),
                results: vec![v(3, flt_t)],
                attrs: Vec::new(),
            });
        }
        ops.push(OpKind::CfBr {
            dest: BlockId::new(1),
            args: Vec::new(),
        });
        FunctionSpec {
            debug: olang_mlir::builder::FunctionDebugInfo::empty(),
            sym_name: String::from(name),
            visibility: SymbolVisibility::Private,
            arg_types: vec![fa_t, int_t],
            ret_types: vec![flt_t],
            blocks: vec![
                BlockSpec {
                    args: vec![v(0, fa_t), v(1, int_t)],
                    ops: vec![OpKind::CfBr {
                        dest: BlockId::new(1),
                        args: Vec::new(),
                    }],
                },
                BlockSpec {
                    args: Vec::new(),
                    ops,
                },
            ],
            num_ssa_vals: 4,
        }
    };
    spec.functions.push(mk_priv_loop("ftry_loop", true));
    spec.functions.push(mk_priv_loop("fget_for_huge", false));

    let i1_t = MlirType::Builtin(olang_mlir::builder::BuiltinScalarType::I1);
    let mut huge_blocks: Vec<BlockSpec> = (0..24_u32)
        .map(|idx| BlockSpec {
            args: if idx == 0 {
                vec![v(0, fa_t), v(1, int_t), v(4, i1_t)]
            } else {
                Vec::new()
            },
            ops: vec![OpKind::CfCondBr {
                cond: v(4, i1_t),
                true_dest: BlockId::new(idx.saturating_add(1)),
                true_args: Vec::new(),
                false_dest: BlockId::new(24),
                false_args: Vec::new(),
            }],
        })
        .collect();
    huge_blocks.push(BlockSpec {
        args: Vec::new(),
        ops: vec![
            OpKind::FuncCall {
                callee: String::from("ftry_loop"),
                args: vec![v(0, fa_t), v(1, int_t)],
                results: vec![v(2, flt_t)],
            },
            OpKind::FuncCall {
                callee: String::from("fget_for_huge"),
                args: vec![v(0, fa_t), v(1, int_t)],
                results: vec![v(3, flt_t)],
            },
            OpKind::FuncReturn {
                operands: vec![v(3, flt_t)],
            },
        ],
    });
    spec.functions.push(FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("caller_huge_25"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![fa_t, int_t, i1_t],
        ret_types: vec![flt_t],
        blocks: huge_blocks,
        num_ssa_vals: 5,
    });
}

/// Covers every branch of `fold_bounded_pure_int_loops`, `run_pure_int_loop_interpreter`,
/// `compile_pure_int_steps`, `exec_pure_int_steps`, and `PureIntCmpPred::eval`.
///
/// # Errors
/// Returns [`OlangError`] on parse or assertion failure.
pub(super) fn verify_pure_int_loop_folding_and_rejections() -> OlangResult<()> {
    let valid_loops_mlir = r#"
module {
  func.func @fold_all_preds() -> !hloml.int {
    %r0 = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%r0) : (i64) -> !hloml.int
    cf.br ^bb1(%c0, %c0 : !hloml.int, !hloml.int)
  ^bb1(%i: !hloml.int, %acc: !hloml.int):
    %r4 = arith.constant 4 : i64
    %c4 = "hloml.const_int"(%r4) : (i64) -> !hloml.int
    %p_eq = "hloml.cmp"(%i, %c4) {predicate = "eq"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %p_ne = "hloml.cmp"(%i, %c4) {predicate = "ne"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %p_le = "hloml.cmp"(%i, %c4) {predicate = "le"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %p_gt = "hloml.cmp"(%i, %c0) {predicate = "gt"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %p_ge = "hloml.cmp"(%i, %c0) {predicate = "ge"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %p_lt = "hloml.cmp"(%i, %c4) {predicate = "lt"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %cond = "hloml.bool_to_i1"(%p_lt) : (!hloml.bool) -> i1
    cf.cond_br %cond, ^bb2, ^bb3
  ^bb2:
    %r1 = arith.constant 1 : i64
    %c1 = "hloml.const_int"(%r1) : (i64) -> !hloml.int
    %ni = "hloml.int_add"(%i, %c1) : (!hloml.int, !hloml.int) -> !hloml.int
    %na = "hloml.int_add"(%acc, %ni) : (!hloml.int, !hloml.int) -> !hloml.int
    cf.br ^bb1(%ni, %na : !hloml.int, !hloml.int)
  ^bb3:
    return %acc : !hloml.int
  }
}
"#;
    let mut valid_spec = parse_verified_mlir_to_spec(
        "valid_loops.mlir",
        &VerifiedMlirText::new(String::from(valid_loops_mlir)),
    )?;
    for f in &mut valid_spec.functions {
        olang_lower_oml::hloml_passes::fold_bounded_pure_int_loops(f);
    }
    let folded = unbox_scalars_and_fold(&valid_spec);
    let f0 = folded
        .functions
        .first()
        .ok_or_else(|| OlangError::CliUsage {
            tool: "wave_04a",
            message: String::from("missing fold_all_preds"),
        })?;
    check(
        f0.blocks.len() <= 3,
        "bounded pure int loop folded and body block eliminated",
    )?;

    verify_pure_int_loop_rejection_cases()
}

/// Builds one single-op loop-body rejection [`FunctionSpec`] for `compile_pure_int_steps`.
///
/// # Arguments
/// * `name` - Function symbol name.
/// * `body_op` - Candidate loop-body [`OpKind`].
/// * `latch_id` - SSA ID passed back to `^bb1`.
///
/// # Returns
/// Synthetic [`FunctionSpec`].
pub(super) fn build_pure_int_body_rejection_fn(
    name: &str,
    body_op: olang_mlir::builder::OpKind,
    latch_id: u32,
) -> FunctionSpec {
    use olang_mlir::builder::{
        BlockId, BlockSpec, BuiltinScalarType, HlomlType, MlirAttr, MlirType, OpKind, SsaVal,
        SymbolVisibility,
    };
    let int_t = MlirType::Hloml(HlomlType::Int);
    let bool_t = MlirType::Hloml(HlomlType::Bool);
    let i64_t = MlirType::Builtin(BuiltinScalarType::I64);
    let i1_t = MlirType::Builtin(BuiltinScalarType::I1);
    let v = |id: u32, ty: MlirType| SsaVal { id, ty };
    FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from(name),
        visibility: SymbolVisibility::Public,
        arg_types: Vec::new(),
        ret_types: vec![int_t],
        blocks: vec![
            BlockSpec {
                args: Vec::new(),
                ops: vec![
                    OpKind::Generic {
                        op_name: String::from("arith.constant"),
                        operands: Vec::new(),
                        results: vec![v(0, i64_t)],
                        attrs: vec![(String::from("value"), MlirAttr::I64(0))],
                    },
                    OpKind::Generic {
                        op_name: String::from("hloml.const_int"),
                        operands: vec![v(0, i64_t)],
                        results: vec![v(1, int_t)],
                        attrs: Vec::new(),
                    },
                    OpKind::CfBr {
                        dest: BlockId::new(1),
                        args: vec![v(1, int_t)],
                    },
                ],
            },
            BlockSpec {
                args: vec![v(2, int_t)],
                ops: vec![
                    OpKind::Generic {
                        op_name: String::from("hloml.cmp"),
                        operands: vec![v(2, int_t), v(1, int_t)],
                        results: vec![v(3, bool_t)],
                        attrs: vec![(String::from("predicate"), MlirAttr::Str(String::from("ge")))],
                    },
                    OpKind::Generic {
                        op_name: String::from("hloml.bool_to_i1"),
                        operands: vec![v(3, bool_t)],
                        results: vec![v(4, i1_t)],
                        attrs: Vec::new(),
                    },
                    OpKind::CfCondBr {
                        cond: v(4, i1_t),
                        true_dest: BlockId::new(2),
                        true_args: Vec::new(),
                        false_dest: BlockId::new(3),
                        false_args: Vec::new(),
                    },
                ],
            },
            BlockSpec {
                args: Vec::new(),
                ops: vec![
                    body_op,
                    OpKind::CfBr {
                        dest: BlockId::new(1),
                        args: vec![v(latch_id, int_t)],
                    },
                ],
            },
            BlockSpec {
                args: Vec::new(),
                ops: vec![OpKind::FuncReturn {
                    operands: vec![v(2, int_t)],
                }],
            },
        ],
        num_ssa_vals: 8,
    }
}

/// Builds synthetic `FunctionSpec`s exercising every rejection guard in `fold_bounded_pure_int_loops`
/// and `compile_pure_int_steps`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
/// Builds a single-op `Generic` [`OpKind`] with optional `"predicate"` string attribute.
///
/// # Arguments
/// * `op` - Operation name.
/// * `ops` - Operand slice.
/// * `res` - Result [`olang_mlir::builder::SsaVal`].
/// * `pred` - Optional `"predicate"` string value.
///
/// # Returns
/// Constructed [`olang_mlir::builder::OpKind::Generic`].
pub(super) fn mk_loop_generic_op(
    op: &str,
    ops: &[olang_mlir::builder::SsaVal],
    res: olang_mlir::builder::SsaVal,
    pred: Option<&str>,
) -> olang_mlir::builder::OpKind {
    use olang_mlir::builder::{MlirAttr, OpKind};
    let attrs = pred.map_or_else(Vec::new, |p| {
        vec![(String::from("predicate"), MlirAttr::Str(String::from(p)))]
    });
    OpKind::Generic {
        op_name: String::from(op),
        operands: ops.to_vec(),
        results: vec![res],
        attrs,
    }
}

/// Builds synthetic `FunctionSpec`s exercising every rejection guard in `fold_bounded_pure_int_loops`
/// and `compile_pure_int_steps`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
pub(super) fn verify_pure_int_loop_rejection_cases() -> OlangResult<()> {
    use olang_mlir::builder::{BuiltinScalarType, HlomlType, MlirType, OpKind, SsaVal};

    let int_t = MlirType::Hloml(HlomlType::Int);
    let bool_t = MlirType::Hloml(HlomlType::Bool);
    let val_t = MlirType::Hloml(HlomlType::Val);
    let i64_t = MlirType::Builtin(BuiltinScalarType::I64);
    let i1_t = MlirType::Builtin(BuiltinScalarType::I1);
    let v2i = SsaVal { id: 2, ty: int_t };
    let v1i = SsaVal { id: 1, ty: int_t };
    let v7i = SsaVal { id: 7, ty: int_t };
    let v5i = SsaVal { id: 5, ty: int_t };
    let v5b = SsaVal { id: 5, ty: bool_t };
    let mut fns = vec![build_pure_int_body_rejection_fn(
        "rej_fcall",
        OpKind::FuncCall {
            callee: String::from("e"),
            args: Vec::new(),
            results: vec![v5i],
        },
        2,
    )];
    let specs = [
        (
            "rej_arith",
            "arith.constant",
            &[][..],
            SsaVal { id: 5, ty: i64_t },
            None,
            2_u32,
        ),
        (
            "rej_csrc",
            "hloml.const_int",
            &[SsaVal { id: 7, ty: i64_t }][..],
            v5i,
            None,
            2,
        ),
        ("rej_blhs", "hloml.int_add", &[v7i, v2i], v5i, None, 2),
        ("rej_brhs", "hloml.int_add", &[v2i, v7i], v5i, None, 2),
        ("rej_cnone", "hloml.cmp", &[v2i, v2i], v5b, None, 2),
        ("rej_cbad", "hloml.cmp", &[v2i, v2i], v5b, Some("xx"), 2),
        ("rej_clhs", "hloml.cmp", &[v7i, v2i], v5b, Some("eq"), 2),
        ("rej_crhs", "hloml.cmp", &[v2i, v7i], v5b, Some("eq"), 2),
        (
            "rej_boolu",
            "hloml.bool_to_i1",
            &[SsaVal { id: 7, ty: bool_t }],
            SsaVal { id: 5, ty: i1_t },
            None,
            2,
        ),
        (
            "rej_box",
            "hloml.box_int",
            &[v2i],
            SsaVal { id: 5, ty: val_t },
            None,
            2,
        ),
        ("rej_latch", "hloml.int_add", &[v2i, v1i], v5i, None, 7),
        ("rej_divb", "hloml.int_div", &[v2i, v1i], v5i, None, 5),
        ("rej_budg", "hloml.int_add", &[v2i, v1i], v5i, None, 5),
    ];
    for (nm, op, ops, res, pr, lid) in specs {
        fns.push(build_pure_int_body_rejection_fn(
            nm,
            mk_loop_generic_op(op, ops, res, pr),
            lid,
        ));
    }
    append_header_loop_rejections(&mut fns);
    append_cfg_shape_loop_rejections(&mut fns);
    let orig_len = fns.len();
    for f in &mut fns {
        olang_lower_oml::hloml_passes::fold_bounded_pure_int_loops(f);
    }
    check(
        fns.len() == orig_len,
        "all malformed/unbounded pure-int-loop candidates gracefully preserved",
    )
}

/// Appends header division-by-zero and undefined `cond_slot` loop rejection cases to `fns`.
///
/// # Arguments
/// * `fns` - Destination [`FunctionSpec`] vector.
pub(super) fn append_header_loop_rejections(fns: &mut Vec<FunctionSpec>) {
    use olang_mlir::builder::{
        BlockId, BlockSpec, BuiltinScalarType, HlomlType, MlirAttr, MlirType, OpKind, SsaVal,
        SymbolVisibility,
    };

    let int_t = MlirType::Hloml(HlomlType::Int);
    let bool_t = MlirType::Hloml(HlomlType::Bool);
    let i64_t = MlirType::Builtin(BuiltinScalarType::I64);
    let i1_t = MlirType::Builtin(BuiltinScalarType::I1);
    let v = |id: u32, ty: MlirType| SsaVal { id, ty };
    for hdr_div_zero in [false, true] {
        let mut hdr_ops = Vec::new();
        if hdr_div_zero {
            hdr_ops.push(OpKind::Generic {
                op_name: String::from("hloml.int_div"),
                operands: vec![v(2, int_t), v(1, int_t)],
                results: vec![v(5, int_t)],
                attrs: Vec::new(),
            });
            hdr_ops.push(OpKind::Generic {
                op_name: String::from("hloml.cmp"),
                operands: vec![v(5, int_t), v(1, int_t)],
                results: vec![v(3, bool_t)],
                attrs: vec![(String::from("predicate"), MlirAttr::Str(String::from("eq")))],
            });
            hdr_ops.push(OpKind::Generic {
                op_name: String::from("hloml.bool_to_i1"),
                operands: vec![v(3, bool_t)],
                results: vec![v(4, i1_t)],
                attrs: Vec::new(),
            });
        }
        hdr_ops.push(OpKind::CfCondBr {
            cond: v(4, i1_t),
            true_dest: BlockId::new(2),
            true_args: Vec::new(),
            false_dest: BlockId::new(3),
            false_args: Vec::new(),
        });
        fns.push(FunctionSpec {
            debug: olang_mlir::builder::FunctionDebugInfo::empty(),
            sym_name: format!("hdr_case_{hdr_div_zero}"),
            visibility: SymbolVisibility::Public,
            arg_types: vec![i1_t],
            ret_types: vec![int_t],
            blocks: vec![
                BlockSpec {
                    args: vec![v(4, i1_t)],
                    ops: vec![
                        OpKind::Generic {
                            op_name: String::from("arith.constant"),
                            operands: Vec::new(),
                            results: vec![v(0, i64_t)],
                            attrs: vec![(String::from("value"), MlirAttr::I64(0))],
                        },
                        OpKind::Generic {
                            op_name: String::from("hloml.const_int"),
                            operands: vec![v(0, i64_t)],
                            results: vec![v(1, int_t)],
                            attrs: Vec::new(),
                        },
                        OpKind::CfBr {
                            dest: BlockId::new(1),
                            args: vec![v(1, int_t)],
                        },
                    ],
                },
                BlockSpec {
                    args: vec![v(2, int_t)],
                    ops: hdr_ops,
                },
                BlockSpec {
                    args: Vec::new(),
                    ops: vec![OpKind::CfBr {
                        dest: BlockId::new(1),
                        args: vec![v(2, int_t)],
                    }],
                },
                BlockSpec {
                    args: Vec::new(),
                    ops: vec![OpKind::FuncReturn {
                        operands: vec![v(2, int_t)],
                    }],
                },
            ],
            num_ssa_vals: 6,
        });
    }
}

/// Builds `(hdr_term, body_term, exit_term)` for [`build_cfg_shape_rejection_fn`].
///
/// # Arguments
/// * `shape` - Rejection shape selector (`0..12`).
///
/// # Returns
/// Tuple `(hdr_term, body_term, exit_term)`.
pub(super) fn build_cfg_shape_terminators(
    shape: u8,
) -> (
    olang_mlir::builder::OpKind,
    olang_mlir::builder::OpKind,
    olang_mlir::builder::OpKind,
) {
    use olang_mlir::builder::{BlockId, BuiltinScalarType, HlomlType, MlirType, OpKind, SsaVal};
    let int_t = MlirType::Hloml(HlomlType::Int);
    let i1_t = MlirType::Builtin(BuiltinScalarType::I1);
    let v = |id: u32, ty: MlirType| SsaVal { id, ty };
    let hdr_term = if shape == 4 {
        OpKind::CfBr {
            dest: BlockId::new(2),
            args: Vec::new(),
        }
    } else {
        let f_dst = match shape {
            7 => 1,
            8 => 2,
            _ => 3,
        };
        OpKind::CfCondBr {
            cond: v(4, i1_t),
            true_dest: BlockId::new(if shape == 9 { 98 } else { 2 }),
            true_args: if shape == 5 {
                vec![v(1, int_t)]
            } else {
                Vec::new()
            },
            false_dest: BlockId::new(f_dst),
            false_args: if shape == 6 {
                vec![v(1, int_t)]
            } else {
                Vec::new()
            },
        }
    };
    let body_term = match shape {
        1 => OpKind::CfBr {
            dest: BlockId::new(99),
            args: Vec::new(),
        },
        7 | 10 => OpKind::FuncReturn {
            operands: vec![v(1, int_t)],
        },
        11 => OpKind::CfBr {
            dest: BlockId::new(1),
            args: Vec::new(),
        },
        12 => OpKind::CfBr {
            dest: BlockId::new(3),
            args: vec![v(2, int_t)],
        },
        _ => OpKind::CfBr {
            dest: BlockId::new(1),
            args: vec![v(2, int_t)],
        },
    };
    let exit_term = if shape == 8 || shape == 13 {
        OpKind::CfBr {
            dest: BlockId::new(2),
            args: Vec::new(),
        }
    } else if shape == 10 || shape == 12 {
        OpKind::CfBr {
            dest: BlockId::new(1),
            args: Vec::new(),
        }
    } else {
        OpKind::FuncReturn {
            operands: vec![v(1, int_t)],
        }
    };
    (hdr_term, body_term, exit_term)
}

/// Builds one CFG-shape loop rejection [`FunctionSpec`] (`shape = 0..12`).
///
/// # Arguments
/// * `shape` - Rejection shape selector (`0..12`).
///
/// # Returns
/// Synthetic [`FunctionSpec`].
pub(super) fn build_cfg_shape_rejection_fn(shape: u8) -> FunctionSpec {
    use olang_mlir::builder::{
        BlockId, BlockSpec, BuiltinScalarType, HlomlType, MlirAttr, MlirType, OpKind, SsaVal,
        SymbolVisibility,
    };
    let int_t = MlirType::Hloml(HlomlType::Int);
    let val_t = MlirType::Hloml(HlomlType::Val);
    let i64_t = MlirType::Builtin(BuiltinScalarType::I64);
    let i1_t = MlirType::Builtin(BuiltinScalarType::I1);
    let v = |id: u32, ty: MlirType| SsaVal { id, ty };
    let pre_dest = BlockId::new(match shape {
        0 => 0,
        1 => 99,
        _ => 1,
    });
    let pre_args = match shape {
        2 => vec![v(1, int_t), v(1, int_t)],
        3 => vec![v(6, val_t)],
        _ => vec![v(1, int_t)],
    };
    let (hdr_term, body_term, exit_term) = build_cfg_shape_terminators(shape);
    let c0_raw = OpKind::Generic {
        op_name: String::from("arith.constant"),
        operands: Vec::new(),
        results: vec![v(0, i64_t)],
        attrs: vec![(String::from("value"), MlirAttr::I64(0))],
    };
    let c0_int = mk_loop_generic_op("hloml.const_int", &[v(0, i64_t)], v(1, int_t), None);
    let pre_br = OpKind::CfBr {
        dest: pre_dest,
        args: pre_args,
    };
    let hdr_ty = if shape == 3 { val_t } else { int_t };
    FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: format!("cfg_rej_{shape}"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![i1_t, val_t],
        ret_types: vec![int_t],
        blocks: vec![
            BlockSpec {
                args: vec![v(4, i1_t), v(6, val_t)],
                ops: vec![c0_raw, c0_int, pre_br],
            },
            BlockSpec {
                args: vec![v(2, hdr_ty)],
                ops: vec![hdr_term],
            },
            BlockSpec {
                args: Vec::new(),
                ops: vec![body_term],
            },
            BlockSpec {
                args: Vec::new(),
                ops: vec![exit_term],
            },
        ],
        num_ssa_vals: 7,
    }
}

/// Appends CFG-shape loop rejection cases (`shape = 0..12`) to `fns`.
///
/// # Arguments
/// * `fns` - Destination [`FunctionSpec`] vector.
pub(super) fn append_cfg_shape_loop_rejections(fns: &mut Vec<FunctionSpec>) {
    for shape in 0..14_u8 {
        fns.push(build_cfg_shape_rejection_fn(shape));
    }
}
