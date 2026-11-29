// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! High-level `hloml` optimization passes (`specialize`, `devirtualize`, `unbox`, `fuse-effects`).

use std::collections::{BTreeMap, BTreeSet};

use olang_mlir::builder::{
    AttrFlag, BuiltinScalarType, FunctionSpec, HlomlType, MlirAttr, MlirModuleSpec, MlirType,
    OpKind, SsaVal, SymbolVisibility,
};
use olang_types::ocaml_abi::OcamlInt63;

/// Looks up a named [`MlirAttr`] in an operation attribute slice.
///
/// # Arguments
/// * `attrs` - Operation `(name, MlirAttr)` attribute slice.
/// * `key` - Attribute name to search for.
///
/// # Returns
/// Borrowed [`MlirAttr`] if present.
pub(crate) fn find_attr<'a>(attrs: &'a [(String, MlirAttr)], key: &str) -> Option<&'a MlirAttr> {
    attrs.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

/// Fallback sentinel [`SsaVal`] returned when indexing past an empty operand/result slice.
const SENTINEL_HLOML_VAL: SsaVal = SsaVal {
    id: u32::MAX,
    ty: MlirType::Hloml(HlomlType::Val),
};

/// Safe panic-free operand/result lookup returning [`SENTINEL_HLOML_VAL`] if out of bounds.
///
/// # Arguments
/// * `vals` - Operand or result [`SsaVal`] slice.
/// * `idx` - 0-based slot index.
///
/// # Returns
/// [`SsaVal`] at `idx`, or [`SENTINEL_HLOML_VAL`].
#[inline]
fn hloml_op_at(vals: &[SsaVal], idx: usize) -> SsaVal {
    vals.get(idx).copied().unwrap_or(SENTINEL_HLOML_VAL)
}

/// Applies an SSA substitution map (`old_id -> SsaVal`) to a single [`SsaVal`].
///
/// # Arguments
/// * `subst` - Mapping from replaced SSA slot ID to replacement [`SsaVal`].
/// * `val` - Input [`SsaVal`].
///
/// # Returns
/// Transitively resolved [`SsaVal`].
fn resolve_ssa(subst: &BTreeMap<u32, SsaVal>, val: SsaVal) -> SsaVal {
    let mut cur = val;
    while let Some(&next) = subst.get(&cur.id) {
        cur = next;
    }
    cur
}

/// Rewrites all operand references in `op` through `subst`.
///
/// # Arguments
/// * `op` - [`OpKind`] to rewrite in place.
/// * `subst` - Active SSA substitution map.
fn rewrite_op_operands(op: &mut OpKind, subst: &BTreeMap<u32, SsaVal>) {
    match op {
        OpKind::Generic { operands, .. } | OpKind::FuncReturn { operands } => {
            for item in operands {
                *item = resolve_ssa(subst, *item);
            }
        }
        OpKind::FuncCall { args, .. } | OpKind::CfBr { args, .. } => {
            for item in args {
                *item = resolve_ssa(subst, *item);
            }
        }
        OpKind::CfCondBr {
            cond,
            true_args,
            false_args,
            ..
        } => {
            *cond = resolve_ssa(subst, *cond);
            for item in true_args {
                *item = resolve_ssa(subst, *item);
            }
            for item in false_args {
                *item = resolve_ssa(subst, *item);
            }
        }
    }
}

/// Emits a type-preserving coercion from `src` to `target_ty` into `out_ops` when types differ.
///
/// # Arguments
/// * `src` - Source [`SsaVal`].
/// * `target_ty` - Desired [`MlirType`].
/// * `next_ssa` - Mutable SSA counter for minting intermediate values.
/// * `out_ops` - Output operation buffer.
///
/// # Returns
/// [`SsaVal`] guaranteed to have type `target_ty`.
fn coerce_hloml_val(
    src: SsaVal,
    target_ty: MlirType,
    next_ssa: &mut u32,
    out_ops: &mut Vec<OpKind>,
) -> SsaVal {
    if src.ty == target_ty {
        return src;
    }
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let boxed = if src.ty == val_ty {
        src
    } else {
        let b = SsaVal {
            id: *next_ssa,
            ty: val_ty,
        };
        *next_ssa = next_ssa.saturating_add(1);
        out_ops.push(OpKind::Generic {
            op_name: String::from("hloml.box_val"),
            operands: vec![src],
            results: vec![b],
            attrs: Vec::new(),
        });
        b
    };
    if target_ty == val_ty {
        return boxed;
    }
    let unboxed = SsaVal {
        id: *next_ssa,
        ty: target_ty,
    };
    *next_ssa = next_ssa.saturating_add(1);
    out_ops.push(OpKind::Generic {
        op_name: String::from("hloml.unbox_val"),
        operands: vec![boxed],
        results: vec![unboxed],
        attrs: Vec::new(),
    });
    unboxed
}

/// Checks whether a generic `hloml` / `arith` / `llvm` operation is side-effect-free and safe to DCE.
///
/// # Arguments
/// * `op_name` - Full MLIR operation name.
///
/// # Returns
/// `true` if the operation has no observable side effects when all results are unused.
fn is_pure_hloml_op(op_name: &str) -> bool {
    matches!(
        op_name,
        "arith.constant"
            | "hloml.const_unit"
            | "hloml.const_bool"
            | "hloml.const_char"
            | "hloml.const_int"
            | "hloml.const_float"
            | "hloml.const_string"
            | "hloml.box_int32"
            | "hloml.box_int64"
            | "hloml.box_nativeint"
            | "hloml.int_add"
            | "hloml.int_sub"
            | "hloml.int_mul"
            | "hloml.int_neg"
            | "hloml.int_and"
            | "hloml.int_or"
            | "hloml.int_xor"
            | "hloml.int_shl"
            | "hloml.int_lshr"
            | "hloml.int_ashr"
            | "hloml.float_add"
            | "hloml.float_sub"
            | "hloml.float_mul"
            | "hloml.float_div"
            | "hloml.float_neg"
            | "hloml.cmp"
            | "hloml.pack_module"
            | "hloml.unpack_module"
            | "hloml.make_closure"
            | "hloml.make_rec_closures"
            | "hloml.box_val"
            | "hloml.unbox_val"
            | "hloml.effect_new"
            | "llvm.fadd"
            | "llvm.fsub"
            | "llvm.fmul"
            | "llvm.fdiv"
            | "llvm.fneg"
            | "llvm.add"
            | "llvm.sub"
            | "llvm.mul"
    )
}

/// Collects the set of all SSA value IDs referenced as operands across `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to scan.
///
/// # Returns
/// [`BTreeSet`] of referenced [`SsaVal::id`] values.
fn collect_used_ssa_ids(fn_spec: &FunctionSpec) -> BTreeSet<u32> {
    let mut used_ids = BTreeSet::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            match op {
                OpKind::Generic { operands, .. } | OpKind::FuncReturn { operands } => {
                    for v in operands {
                        used_ids.insert(v.id);
                    }
                }
                OpKind::FuncCall { args, .. } | OpKind::CfBr { args, .. } => {
                    for v in args {
                        used_ids.insert(v.id);
                    }
                }
                OpKind::CfCondBr {
                    cond,
                    true_args,
                    false_args,
                    ..
                } => {
                    used_ids.insert(cond.id);
                    for v in true_args {
                        used_ids.insert(v.id);
                    }
                    for v in false_args {
                        used_ids.insert(v.id);
                    }
                }
            }
        }
    }
    used_ids
}

/// Removes unused side-effect-free operations from `fn_spec` iteratively to a fixed point.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to prune in place.
pub(crate) fn eliminate_dead_pure_ops(fn_spec: &mut FunctionSpec) {
    loop {
        let used_ids = collect_used_ssa_ids(fn_spec);

        let mut removed_any = false;
        for blk in &mut fn_spec.blocks {
            let before = blk.ops.len();
            blk.ops.retain(|op| match op {
                OpKind::Generic {
                    op_name, results, ..
                } if is_pure_hloml_op(op_name) => results.iter().any(|r| used_ids.contains(&r.id)),
                OpKind::Generic { .. }
                | OpKind::CfBr { .. }
                | OpKind::CfCondBr { .. }
                | OpKind::FuncCall { .. }
                | OpKind::FuncReturn { .. } => true,
            });
            if blk.ops.len() != before {
                removed_any = true;
            }
        }
        if !removed_any {
            break;
        }
    }
}

/// Collects SSA value IDs mutated in-place by `hloml.mutate_field` inside `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to inspect.
///
/// # Returns
/// [`BTreeSet`] of mutated base block SSA IDs.
fn collect_mutated_ssa_ids(fn_spec: &FunctionSpec) -> BTreeSet<u32> {
    let mut mutated = BTreeSet::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name, operands, ..
            } = op
                && op_name == "hloml.mutate_field"
            {
                mutated.insert(hloml_op_at(operands, 0).id);
            }
        }
    }
    mutated
}

/// Folds `hloml.box_val` -> `hloml.unbox_val` and `hloml.pack_module` -> `hloml.unpack_module` inside `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to fold in place.
fn fold_pack_unpack_and_box_in_fn(fn_spec: &mut FunctionSpec) {
    let mutated_ids = collect_mutated_ssa_ids(fn_spec);
    let mut raw_i64_consts: BTreeMap<u32, i64> = BTreeMap::new();
    let mut hloml_int_consts: BTreeMap<u32, i64> = BTreeMap::new();
    let mut boxed_origins: BTreeMap<u32, SsaVal> = BTreeMap::new();
    let mut packed_modules: BTreeMap<u32, Vec<SsaVal>> = BTreeMap::new();
    let mut subst: BTreeMap<u32, SsaVal> = BTreeMap::new();
    let mut next_ssa = fn_spec.num_ssa_vals;

    for blk in &mut fn_spec.blocks {
        let old_ops = std::mem::take(&mut blk.ops);
        let mut new_ops = Vec::with_capacity(old_ops.len());
        for mut op in old_ops {
            rewrite_op_operands(&mut op, &subst);
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = &op
            {
                let op0 = hloml_op_at(operands, 0);
                let op1 = hloml_op_at(operands, 1);
                let res = hloml_op_at(results, 0);
                if op_name == "arith.constant"
                    && let Some(MlirAttr::I64(v)) = find_attr(attrs, "value")
                {
                    raw_i64_consts.insert(res.id, *v);
                } else if op_name == "hloml.const_int"
                    && let Some(&v) = raw_i64_consts.get(&op0.id)
                {
                    hloml_int_consts.insert(res.id, v);
                } else if op_name == "hloml.box_val" {
                    if op0.ty == res.ty {
                        subst.insert(res.id, op0);
                        continue;
                    }
                    boxed_origins.insert(res.id, op0);
                } else if op_name == "hloml.unbox_val" {
                    if op0.ty == res.ty {
                        subst.insert(res.id, op0);
                        continue;
                    }
                    if let Some(&orig) = boxed_origins.get(&op0.id)
                        && orig.ty == res.ty
                    {
                        subst.insert(res.id, orig);
                        continue;
                    }
                } else if op_name == "hloml.pack_module" && !mutated_ids.contains(&res.id) {
                    packed_modules.insert(res.id, operands.clone());
                } else if op_name == "hloml.unpack_module"
                    && let Some(comps) = packed_modules.get(&op0.id)
                    && let Some(&slot_idx) = hloml_int_consts.get(&op1.id)
                    && let Ok(u_idx) = usize::try_from(slot_idx)
                    && let Some(&comp) = comps.get(u_idx)
                {
                    let resolved_comp = boxed_origins.get(&comp.id).copied().unwrap_or(comp);
                    let coerced =
                        coerce_hloml_val(resolved_comp, res.ty, &mut next_ssa, &mut new_ops);
                    subst.insert(res.id, coerced);
                    continue;
                }
            }
            new_ops.push(op);
        }
        blk.ops = new_ops;
    }
    fn_spec.num_ssa_vals = next_ssa;
    eliminate_dead_pure_ops(fn_spec);
}

/// Clones `callee_spec` into a module-specialized function replacing parameter `mod_param_idx` with `comp_tys`.
///
/// # Arguments
/// * `callee_spec` - Original [`FunctionSpec`] accepting a `!hloml.module` parameter.
/// * `spec_name` - Newly minted specialized symbol name.
/// * `mod_param_idx` - 0-based parameter index of the `!hloml.module` argument.
/// * `comp_tys` - Concrete [`MlirType`]s of the unpacked module components.
///
/// # Returns
/// Specialized and folded [`FunctionSpec`].
fn clone_specialized_module_fn(
    callee_spec: &FunctionSpec,
    spec_name: String,
    mod_param_idx: usize,
    comp_tys: &[MlirType],
) -> FunctionSpec {
    let mut spec = callee_spec.clone();
    spec.sym_name = spec_name;
    spec.visibility = SymbolVisibility::Private;

    let mut next_ssa = spec.num_ssa_vals;
    let mut new_arg_types = Vec::new();
    let mut new_entry_args = Vec::new();
    let mut comp_ssas = Vec::with_capacity(comp_tys.len());

    let old_entry_args = spec
        .blocks
        .first()
        .map_or_else(Vec::new, |b| b.args.clone());
    let mut old_mod_ssa: Option<SsaVal> = None;

    for (idx, (&arg_ty, &old_ssa)) in callee_spec
        .arg_types
        .iter()
        .zip(old_entry_args.iter())
        .enumerate()
    {
        if idx == mod_param_idx {
            old_mod_ssa = Some(old_ssa);
            for &cty in comp_tys {
                let c_ssa = SsaVal {
                    id: next_ssa,
                    ty: cty,
                };
                next_ssa = next_ssa.saturating_add(1);
                new_arg_types.push(cty);
                new_entry_args.push(c_ssa);
                comp_ssas.push(c_ssa);
            }
        } else {
            new_arg_types.push(arg_ty);
            new_entry_args.push(old_ssa);
        }
    }

    spec.arg_types = new_arg_types;
    let _ = spec.blocks.first_mut().map(|entry_blk| {
        entry_blk.args = new_entry_args;
        let _ = old_mod_ssa.map(|mod_target| {
            let mut prefix_ops = Vec::new();
            let val_ty = MlirType::Hloml(HlomlType::Val);
            let mut boxed_comps = Vec::with_capacity(comp_ssas.len());
            for c_ssa in comp_ssas {
                boxed_comps.push(coerce_hloml_val(
                    c_ssa,
                    val_ty,
                    &mut next_ssa,
                    &mut prefix_ops,
                ));
            }
            prefix_ops.push(OpKind::Generic {
                op_name: String::from("hloml.pack_module"),
                operands: boxed_comps,
                results: vec![mod_target],
                attrs: Vec::new(),
            });
            prefix_ops.append(&mut entry_blk.ops);
            entry_blk.ops = prefix_ops;
        });
    });
    spec.num_ssa_vals = next_ssa;
    fold_pack_unpack_and_box_in_fn(&mut spec);
    spec
}

/// Collects static `pack_module` component lists and 1-slot functor callees inside `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to inspect.
///
/// # Returns
/// Pair `(packed_module_defs, functor_module_callees)`.
fn collect_packed_modules_in_fn(
    fn_spec: &FunctionSpec,
) -> (BTreeMap<u32, Vec<SsaVal>>, BTreeMap<u32, String>) {
    let mutated_ids = collect_mutated_ssa_ids(fn_spec);
    let mut packed_defs: BTreeMap<u32, Vec<SsaVal>> = BTreeMap::new();
    let mut closure_callees: BTreeMap<u32, String> = BTreeMap::new();
    let mut functor_callees: BTreeMap<u32, String> = BTreeMap::new();

    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = op
            {
                let op0 = hloml_op_at(operands, 0);
                let res = hloml_op_at(results, 0);
                if op_name == "hloml.pack_module" && !mutated_ids.contains(&res.id) {
                    packed_defs.insert(res.id, operands.clone());
                    if operands.len() == 1
                        && let Some(sym) = closure_callees.get(&op0.id)
                    {
                        functor_callees.insert(res.id, sym.clone());
                    }
                } else if op_name == "hloml.make_closure"
                    && let Some(MlirAttr::SymRef(sym)) = find_attr(attrs, "callee")
                {
                    closure_callees.insert(res.id, sym.clone());
                } else if op_name == "hloml.box_val"
                    && let Some(sym) = closure_callees.get(&op0.id)
                {
                    closure_callees.insert(res.id, sym.clone());
                }
            }
        }
    }
    (packed_defs, functor_callees)
}

/// Rewrites a single `func.call` or `hloml.apply_functor` with a static module argument into a specialized call.
///
/// # Arguments
/// * `op` - Mutable [`OpKind`] statement.
/// * `host_sym` - Enclosing caller function symbol name.
/// * `fn_snapshot` - Module function definition table.
/// * `packed_info` - Pair `(packed_defs, functor_callees)` in `host_sym`.
/// * `specialized_defs` - Output list of newly specialized [`FunctionSpec`]s.
/// * `spec_counter` - Monotonic specialization suffix counter.
fn rewrite_module_call_site(
    op: &mut OpKind,
    host_sym: &str,
    fn_snapshot: &BTreeMap<String, FunctionSpec>,
    packed_info: &(BTreeMap<u32, Vec<SsaVal>>, BTreeMap<u32, String>),
    specialized_defs: &mut Vec<FunctionSpec>,
    spec_counter: &mut u32,
) {
    let (packed_defs, functor_callees) = packed_info;
    match op {
        OpKind::FuncCall { callee, args, .. } => {
            let maybe_mod_pos = args.iter().enumerate().find_map(|(idx, a)| {
                (a.ty == MlirType::Hloml(HlomlType::Module) && packed_defs.contains_key(&a.id))
                    .then_some(idx)
            });
            if let Some(mod_idx) = maybe_mod_pos
                && let Some(target_fn) = fn_snapshot.get(callee.as_str())
                && target_fn.sym_name != host_sym
            {
                let mod_arg = hloml_op_at(args, mod_idx);
                let comps = packed_defs.get(&mod_arg.id).cloned().unwrap_or_default();
                let spec_sym = format!("{callee}__modspec_{spec_counter}");
                *spec_counter = spec_counter.saturating_add(1);
                let comp_tys: Vec<MlirType> = comps.iter().map(|c| c.ty).collect();
                specialized_defs.push(clone_specialized_module_fn(
                    target_fn,
                    spec_sym.clone(),
                    mod_idx,
                    &comp_tys,
                ));
                let mut new_args = Vec::new();
                for (i, &a) in args.iter().enumerate() {
                    if i == mod_idx {
                        new_args.extend_from_slice(&comps);
                    } else {
                        new_args.push(a);
                    }
                }
                *callee = spec_sym;
                *args = new_args;
            }
        }
        OpKind::Generic {
            op_name,
            operands,
            results,
            attrs,
        } if op_name == "hloml.apply_functor" => {
            let fn_m = hloml_op_at(operands, 0);
            let arg_m = hloml_op_at(operands, 1);
            let explicit_callee = find_attr(attrs, "callee").and_then(|a| {
                if let MlirAttr::SymRef(s) = a {
                    Some(s.clone())
                } else {
                    None
                }
            });
            let resolved_callee =
                explicit_callee.or_else(|| functor_callees.get(&fn_m.id).cloned());
            if let Some(fn_sym) = resolved_callee
                && let Some(target_fn) = fn_snapshot.get(&fn_sym)
                && target_fn.arg_types.len() == 1
                && let Some(comps) = packed_defs.get(&arg_m.id)
            {
                let spec_sym = format!("{fn_sym}__funcspec_{spec_counter}");
                *spec_counter = spec_counter.saturating_add(1);
                let comp_tys: Vec<MlirType> = comps.iter().map(|c| c.ty).collect();
                specialized_defs.push(clone_specialized_module_fn(
                    target_fn,
                    spec_sym.clone(),
                    0,
                    &comp_tys,
                ));
                *op = OpKind::FuncCall {
                    callee: spec_sym,
                    args: comps.clone(),
                    results: results.clone(),
                };
            }
        }
        OpKind::Generic { .. }
        | OpKind::CfBr { .. }
        | OpKind::CfCondBr { .. }
        | OpKind::FuncReturn { .. } => {}
    }
}

/// Iteratively eliminates unreferenced `private` functions when at least one `public` root exists.
///
/// # Arguments
/// * `module` - [`MlirModuleSpec`] to prune in place.
fn prune_dead_private_functions(module: &mut MlirModuleSpec) {
    if !module
        .functions
        .iter()
        .any(|f| f.visibility == SymbolVisibility::Public)
    {
        return;
    }
    loop {
        let mut referenced: BTreeSet<String> = BTreeSet::new();
        for f in &module.functions {
            for blk in &f.blocks {
                for op in &blk.ops {
                    match op {
                        OpKind::FuncCall { callee, .. } => {
                            referenced.insert(callee.clone());
                        }
                        OpKind::Generic { attrs, .. } => {
                            for (k, attr) in attrs {
                                if let MlirAttr::SymRef(s) = attr {
                                    referenced.insert(s.clone());
                                } else if let MlirAttr::Str(joined) = attr
                                    && k == "callees"
                                {
                                    for sym in joined.split(',').filter(|s| !s.is_empty()) {
                                        referenced.insert(sym.to_owned());
                                    }
                                }
                            }
                        }
                        OpKind::CfBr { .. }
                        | OpKind::CfCondBr { .. }
                        | OpKind::FuncReturn { .. } => {}
                    }
                }
            }
        }
        let before = module.functions.len();
        module.functions.retain(|f| {
            f.visibility == SymbolVisibility::Public || referenced.contains(&f.sym_name)
        });
        if module.functions.len() == before {
            break;
        }
    }
}

/// Runs `hloml-specialize-modules`, folding `pack_module`/`unpack_module` and specializing module calls.
///
/// # Arguments
/// * `module` - Input [`MlirModuleSpec`] in the `hloml` dialect.
///
/// # Returns
/// Specialized [`MlirModuleSpec`].
#[must_use]
pub fn specialize_modules(module: &MlirModuleSpec) -> MlirModuleSpec {
    let mut out = module.clone();
    for f in &mut out.functions {
        fold_pack_unpack_and_box_in_fn(f);
    }

    let fn_snapshot: BTreeMap<String, FunctionSpec> = out
        .functions
        .iter()
        .filter(|f| !f.blocks.is_empty())
        .map(|f| (f.sym_name.clone(), f.clone()))
        .collect();

    let mut specialized_defs: Vec<FunctionSpec> = Vec::new();
    let mut spec_counter: u32 = 0;

    for f in &mut out.functions {
        let packed_info = collect_packed_modules_in_fn(f);
        let host_sym = f.sym_name.clone();
        for blk in &mut f.blocks {
            for op in &mut blk.ops {
                rewrite_module_call_site(
                    op,
                    &host_sym,
                    &fn_snapshot,
                    &packed_info,
                    &mut specialized_defs,
                    &mut spec_counter,
                );
            }
        }
        fold_pack_unpack_and_box_in_fn(f);
    }

    let mut combined = specialized_defs;
    combined.append(&mut out.functions);
    out.functions = combined;
    prune_dead_private_functions(&mut out);
    out
}

/// Static descriptor of a known `hloml.make_closure` or `hloml.make_rec_closures` value.
#[derive(Clone)]
struct KnownClosure {
    /// Target `func.func` symbol name.
    callee: String,
    /// Captured environment operands prepended before call arguments.
    prefix_args: Vec<SsaVal>,
    /// Explicit arity attribute when present on `make_closure`.
    explicit_arity: Option<usize>,
}

/// Attempts to rewrite `hloml.apply(callee_val, call_args...) -> res` into a direct `func.call`.
///
/// # Arguments
/// * `kc` - Resolved [`KnownClosure`] descriptor.
/// * `sig` - Callee `(arg_types, ret_types)` pair.
/// * `call_args` - Runtime arguments supplied to `hloml.apply`.
/// * `res` - Result [`SsaVal`] of `hloml.apply`.
/// * `subst` - Mutable SSA substitution map.
/// * `next_ssa` - Mutable SSA ID allocator.
/// * `new_ops` - Output operation buffer.
///
/// # Returns
/// `true` if `hloml.apply` was rewritten into `func.call` (and optional residual over-application).
fn try_devirtualize_known_apply(
    kc: KnownClosure,
    sig: &(Vec<MlirType>, Vec<MlirType>),
    call_args: &[SsaVal],
    res: SsaVal,
    subst: &mut BTreeMap<u32, SsaVal>,
    next_ssa: &mut u32,
    new_ops: &mut Vec<OpKind>,
) -> bool {
    let (param_tys, ret_tys) = sig;
    let expected_params = param_tys.len().saturating_sub(kc.prefix_args.len());
    let arity = kc.explicit_arity.unwrap_or(expected_params);
    let Some(&fn_ret_ty) = ret_tys.first() else {
        return false;
    };
    if arity == 0 || arity != expected_params || call_args.len() < arity {
        return false;
    }

    let direct_slice = call_args.get(..arity).unwrap_or(call_args);
    let mut full_raw = Vec::with_capacity(param_tys.len());
    full_raw.extend_from_slice(&kc.prefix_args);
    full_raw.extend_from_slice(direct_slice);
    let mut coerced_args = Vec::with_capacity(param_tys.len());
    for (&arg_v, &pty) in full_raw.iter().zip(param_tys.iter()) {
        coerced_args.push(coerce_hloml_val(arg_v, pty, next_ssa, new_ops));
    }

    if call_args.len() == arity {
        let call_res = SsaVal {
            id: *next_ssa,
            ty: fn_ret_ty,
        };
        *next_ssa = next_ssa.saturating_add(1);
        new_ops.push(OpKind::FuncCall {
            callee: kc.callee,
            args: coerced_args,
            results: vec![call_res],
        });
        let final_v = coerce_hloml_val(call_res, res.ty, next_ssa, new_ops);
        subst.insert(res.id, final_v);
        true
    } else if fn_ret_ty == MlirType::Hloml(HlomlType::Closure) {
        let mid_cl = SsaVal {
            id: *next_ssa,
            ty: fn_ret_ty,
        };
        *next_ssa = next_ssa.saturating_add(1);
        new_ops.push(OpKind::FuncCall {
            callee: kc.callee,
            args: coerced_args,
            results: vec![mid_cl],
        });
        let rem_slice = call_args.get(arity..).unwrap_or_default();
        let mut tail_ops = Vec::with_capacity(rem_slice.len().saturating_add(1));
        tail_ops.push(mid_cl);
        tail_ops.extend_from_slice(rem_slice);
        new_ops.push(OpKind::Generic {
            op_name: String::from("hloml.apply"),
            operands: tail_ops,
            results: vec![res],
            attrs: Vec::new(),
        });
        true
    } else {
        false
    }
}

/// Records statically known `make_closure` and `make_rec_closures` definitions into `known_closures`.
///
/// # Arguments
/// * `op_name` - Generic operation name.
/// * `operands` - Captured environment operands.
/// * `results` - Closure result SSA values.
/// * `attrs` - Closure attributes (`callee`, `arity`, `callees`).
/// * `fn_sigs` - Module function signature map.
/// * `known_closures` - Destination table.
fn record_known_closure_def(
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
    fn_sigs: &BTreeMap<String, (Vec<MlirType>, Vec<MlirType>)>,
    known_closures: &mut BTreeMap<u32, KnownClosure>,
) {
    if op_name == "hloml.make_closure"
        && let Some(MlirAttr::SymRef(sym)) = find_attr(attrs, "callee")
    {
        let res = hloml_op_at(results, 0);
        let explicit_arity = match find_attr(attrs, "arity") {
            Some(MlirAttr::I64(n)) => usize::try_from(*n).ok(),
            _ => None,
        };
        known_closures.insert(
            res.id,
            KnownClosure {
                callee: sym.clone(),
                prefix_args: operands.to_vec(),
                explicit_arity,
            },
        );
    } else if op_name == "hloml.make_rec_closures"
        && let Some(MlirAttr::Str(joined)) = find_attr(attrs, "callees")
    {
        let syms: Vec<&str> = joined.split(',').filter(|s| !s.is_empty()).collect();
        for (&res, &sym) in results.iter().zip(syms.iter()) {
            let mut pref = operands.to_vec();
            if let Some((param_tys, _)) = fn_sigs.get(sym)
                && param_tys
                    .get(operands.len()..operands.len().saturating_add(results.len()))
                    .is_some_and(|sl| {
                        param_tys.len() > operands.len().saturating_add(results.len())
                            && sl.iter().all(|&t| t == MlirType::Hloml(HlomlType::Closure))
                    })
            {
                pref.extend_from_slice(results);
            }
            known_closures.insert(
                res.id,
                KnownClosure {
                    callee: sym.to_owned(),
                    prefix_args: pref,
                    explicit_arity: None,
                },
            );
        }
    }
}

/// Executes one devirtualization and curried-application fusion round over `f`.
///
/// # Arguments
/// * `f` - Mutable [`FunctionSpec`] to rewrite.
/// * `fn_sigs` - Module-wide `(arg_types, ret_types)` signature table.
///
/// # Returns
/// `true` if at least one `hloml.apply` site was fused or devirtualized.
fn devirtualize_closures_round(
    f: &mut FunctionSpec,
    fn_sigs: &BTreeMap<String, (Vec<MlirType>, Vec<MlirType>)>,
) -> bool {
    let mut partial_applies: BTreeMap<u32, (SsaVal, Vec<SsaVal>)> = BTreeMap::new();
    let mut known_closures: BTreeMap<u32, KnownClosure> = BTreeMap::new();
    let mut subst: BTreeMap<u32, SsaVal> = BTreeMap::new();
    let mut next_ssa = f.num_ssa_vals;
    let mut changed = false;

    for blk in &mut f.blocks {
        let old_ops = std::mem::take(&mut blk.ops);
        let mut new_ops = Vec::with_capacity(old_ops.len());

        for mut op in old_ops {
            rewrite_op_operands(&mut op, &subst);
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = &op
            {
                record_known_closure_def(
                    op_name,
                    operands,
                    results,
                    attrs,
                    fn_sigs,
                    &mut known_closures,
                );
                if op_name == "hloml.apply" {
                    let callee_val = hloml_op_at(operands, 0);
                    let res = hloml_op_at(results, 0);
                    let call_args: Vec<SsaVal> =
                        operands.get(1..).map_or_else(Vec::new, <[SsaVal]>::to_vec);
                    if let Some((root_cl, prev_args)) = partial_applies.get(&callee_val.id) {
                        let mut merged_ops = Vec::with_capacity(
                            prev_args
                                .len()
                                .saturating_add(call_args.len())
                                .saturating_add(1),
                        );
                        merged_ops.push(*root_cl);
                        merged_ops.extend_from_slice(prev_args);
                        merged_ops.extend_from_slice(&call_args);
                        if res.ty == MlirType::Hloml(HlomlType::Closure) {
                            let combined_args = merged_ops
                                .get(1..)
                                .map_or_else(Vec::new, <[SsaVal]>::to_vec);
                            partial_applies.insert(res.id, (*root_cl, combined_args));
                        }
                        new_ops.push(OpKind::Generic {
                            op_name: String::from("hloml.apply"),
                            operands: merged_ops,
                            results: vec![res],
                            attrs: attrs.clone(),
                        });
                        changed = true;
                        continue;
                    }
                    if let Some(kc) = known_closures.get(&callee_val.id).cloned()
                        && let Some(sig) = fn_sigs.get(&kc.callee)
                        && try_devirtualize_known_apply(
                            kc,
                            sig,
                            &call_args,
                            res,
                            &mut subst,
                            &mut next_ssa,
                            &mut new_ops,
                        )
                    {
                        changed = true;
                        continue;
                    }
                    if res.ty == MlirType::Hloml(HlomlType::Closure) {
                        partial_applies.insert(res.id, (callee_val, call_args));
                    }
                }
            }
            new_ops.push(op);
        }
        blk.ops = new_ops;
    }
    f.num_ssa_vals = next_ssa;
    changed
}

/// Eliminates unused under-saturated `hloml.apply` PAP allocations on statically known closures.
///
/// In OCaml, applying fewer than `arity` arguments only constructs a partial-application closure
/// without invoking the callee body, making unused under-saturated `hloml.apply` operations pure.
///
/// # Arguments
/// * `f` - Mutable [`FunctionSpec`] to prune.
/// * `fn_sigs` - Module-wide `(arg_types, ret_types)` signature table.
fn prune_dead_partial_applies(
    f: &mut FunctionSpec,
    fn_sigs: &BTreeMap<String, (Vec<MlirType>, Vec<MlirType>)>,
) {
    let mut known_closures: BTreeMap<u32, KnownClosure> = BTreeMap::new();
    for blk in &f.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = op
            {
                record_known_closure_def(
                    op_name,
                    operands,
                    results,
                    attrs,
                    fn_sigs,
                    &mut known_closures,
                );
                if op_name == "hloml.apply" {
                    let cl_v = hloml_op_at(operands, 0);
                    let res = hloml_op_at(results, 0);
                    if let Some(kc) = known_closures.get(&cl_v.id).cloned() {
                        let supplied = operands.len().saturating_sub(1);
                        let expected_rem = fn_sigs
                            .get(&kc.callee)
                            .map_or(0, |(pts, _)| pts.len().saturating_sub(kc.prefix_args.len()));
                        let arity = kc.explicit_arity.unwrap_or(expected_rem);
                        if supplied > 0 && supplied < arity {
                            let mut next_pref = kc.prefix_args;
                            next_pref.extend_from_slice(operands.get(1..).unwrap_or_default());
                            known_closures.insert(
                                res.id,
                                KnownClosure {
                                    callee: kc.callee,
                                    prefix_args: next_pref,
                                    explicit_arity: Some(arity.saturating_sub(supplied)),
                                },
                            );
                        }
                    }
                }
            }
        }
    }

    loop {
        let used_ids = collect_used_ssa_ids(f);
        let mut removed = false;
        for blk in &mut f.blocks {
            let before = blk.ops.len();
            blk.ops.retain(|op| {
                if let OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    ..
                } = op
                    && op_name == "hloml.apply"
                {
                    let cl_v = hloml_op_at(operands, 0);
                    let res = hloml_op_at(results, 0);
                    if !used_ids.contains(&res.id)
                        && let Some(kc) = known_closures.get(&cl_v.id)
                    {
                        let supplied = operands.len().saturating_sub(1);
                        let expected_rem = fn_sigs
                            .get(&kc.callee)
                            .map_or(0, |(pts, _)| pts.len().saturating_sub(kc.prefix_args.len()));
                        let arity = kc.explicit_arity.unwrap_or(expected_rem);
                        if supplied > 0 && supplied < arity {
                            return false;
                        }
                    }
                }
                true
            });
            if blk.ops.len() != before {
                removed = true;
            }
        }
        if !removed {
            break;
        }
    }
}

/// Runs `hloml-devirtualize-closures`, fusing curried applications and rewriting known calls to `func.call`.
///
/// # Arguments
/// * `module` - Input [`MlirModuleSpec`] in the `hloml` dialect.
///
/// # Returns
/// Devirtualized [`MlirModuleSpec`].
#[must_use]
pub fn devirtualize_closures(module: &MlirModuleSpec) -> MlirModuleSpec {
    let mut out = module.clone();
    let fn_sigs: BTreeMap<String, (Vec<MlirType>, Vec<MlirType>)> = out
        .functions
        .iter()
        .map(|f| {
            (
                f.sym_name.clone(),
                (f.arg_types.clone(), f.ret_types.clone()),
            )
        })
        .collect();

    for f in &mut out.functions {
        for _round in 0..4_u8 {
            if !devirtualize_closures_round(f, &fn_sigs) {
                break;
            }
        }
        prune_dead_partial_applies(f, &fn_sigs);
        fold_pack_unpack_and_box_in_fn(f);
    }
    out
}

/// Strongly typed 63-bit OCaml integer binary operation kind for [`fold_int63_binop`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Int63BinOp {
    /// 63-bit wrapping addition (`hloml.int_add`).
    Add,
    /// 63-bit wrapping subtraction (`hloml.int_sub`).
    Sub,
    /// 63-bit wrapping multiplication (`hloml.int_mul`).
    Mul,
    /// 63-bit signed truncating division (`hloml.int_div`).
    Div,
    /// 63-bit signed remainder (`hloml.int_rem`).
    Rem,
    /// 63-bit bitwise AND (`hloml.int_and`).
    And,
    /// 63-bit bitwise OR (`hloml.int_or`).
    Or,
    /// 63-bit bitwise XOR (`hloml.int_xor`).
    Xor,
    /// 63-bit logical left shift (`hloml.int_shl`).
    Shl,
    /// 63-bit logical right shift (`hloml.int_lshr`).
    Lshr,
    /// 63-bit arithmetic right shift (`hloml.int_ashr`).
    Ashr,
}

impl Int63BinOp {
    /// Parses an `hloml.int_*` operation name into [`Int63BinOp`].
    ///
    /// # Arguments
    /// * `op_name` - Candidate MLIR operation name.
    ///
    /// # Returns
    /// Matching [`Int63BinOp`], or `None` if `op_name` is not a binary 63-bit integer op.
    fn from_op_name(op_name: &str) -> Option<Self> {
        match op_name {
            "hloml.int_add" => Some(Self::Add),
            "hloml.int_sub" => Some(Self::Sub),
            "hloml.int_mul" => Some(Self::Mul),
            "hloml.int_div" => Some(Self::Div),
            "hloml.int_rem" => Some(Self::Rem),
            "hloml.int_and" => Some(Self::And),
            "hloml.int_or" => Some(Self::Or),
            "hloml.int_xor" => Some(Self::Xor),
            "hloml.int_shl" => Some(Self::Shl),
            "hloml.int_lshr" => Some(Self::Lshr),
            "hloml.int_ashr" => Some(Self::Ashr),
            _ => None,
        }
    }
}

/// Evaluates a pure binary 63-bit two's-complement [`OcamlInt63`] arithmetic operation when safe to fold.
///
/// Division and remainder by `0` return `None` so runtime `Division_by_zero` semantics are preserved.
///
/// # Arguments
/// * `binop` - [`Int63BinOp`] binary operation kind.
/// * `lhs` - Left [`OcamlInt63`] constant.
/// * `rhs` - Right [`OcamlInt63`] constant.
///
/// # Returns
/// Folded [`OcamlInt63`] if constant-foldable.
fn fold_int63_binop(binop: Int63BinOp, lhs: OcamlInt63, rhs: OcamlInt63) -> Option<OcamlInt63> {
    let a = lhs.raw();
    let b = rhs.raw();
    match binop {
        Int63BinOp::Add => Some(OcamlInt63::from_wrapping_i64(a.wrapping_add(b))),
        Int63BinOp::Sub => Some(OcamlInt63::from_wrapping_i64(a.wrapping_sub(b))),
        Int63BinOp::Mul => Some(OcamlInt63::from_wrapping_i64(a.wrapping_mul(b))),
        Int63BinOp::Div => a.checked_div(b).map(OcamlInt63::from_wrapping_i64),
        Int63BinOp::Rem => a.checked_rem(b).map(OcamlInt63::from_wrapping_i64),
        Int63BinOp::And => Some(OcamlInt63::from_wrapping_i64(a & b)),
        Int63BinOp::Or => Some(OcamlInt63::from_wrapping_i64(a | b)),
        Int63BinOp::Xor => Some(OcamlInt63::from_wrapping_i64(a ^ b)),
        Int63BinOp::Shl => {
            let sh = u32::try_from(b & 63).unwrap_or(0);
            Some(OcamlInt63::from_wrapping_i64(a.wrapping_shl(sh)))
        }
        Int63BinOp::Lshr => {
            let sh = u32::try_from(b & 63).unwrap_or(0);
            let mask63 = u64::MAX >> 1;
            let unsigned63 = u64::from_ne_bytes(a.to_ne_bytes()) & mask63;
            let shifted = unsigned63.wrapping_shr(sh);
            Some(OcamlInt63::from_wrapping_i64(i64::from_ne_bytes(
                shifted.to_ne_bytes(),
            )))
        }
        Int63BinOp::Ashr => {
            let sh = u32::try_from(b & 63).unwrap_or(0);
            Some(OcamlInt63::from_wrapping_i64(a.wrapping_shr(sh)))
        }
    }
}

/// Evaluates a constant `hloml.cmp` predicate on two [`OcamlInt63`] constants.
///
/// # Arguments
/// * `pred` - Predicate string (`"eq"`, `"ne"`, `"lt"`, `"le"`, `"gt"`, `"ge"`, `"phys_eq"`, `"phys_ne"`).
/// * `lhs` - Left [`OcamlInt63`].
/// * `rhs` - Right [`OcamlInt63`].
///
/// # Returns
/// Optional [`AttrFlag`] comparison outcome.
fn fold_int63_cmp(pred: &str, lhs: OcamlInt63, rhs: OcamlInt63) -> Option<AttrFlag> {
    let a = lhs.raw();
    let b = rhs.raw();
    let res = match pred {
        "eq" | "phys_eq" => a == b,
        "ne" | "phys_ne" => a != b,
        "lt" => a < b,
        "le" => a <= b,
        "gt" => a > b,
        "ge" => a >= b,
        _ => return None,
    };
    Some(if res {
        AttrFlag::Enabled
    } else {
        AttrFlag::Disabled
    })
}

/// Maps a boxed scalar `hloml` block argument type to its `(raw_scalar_ty, rebox_op_name)`.
///
/// # Arguments
/// * `ty` - Block parameter [`MlirType`].
///
/// # Returns
/// Optional `(raw_scalar_ty, box_op_name)` pair.
const fn classify_boxable_block_arg(ty: MlirType) -> Option<(MlirType, &'static str)> {
    match ty {
        MlirType::Hloml(HlomlType::Float) => Some((
            MlirType::Builtin(BuiltinScalarType::F64),
            "hloml.const_float",
        )),
        MlirType::Hloml(HlomlType::Int32) => {
            Some((MlirType::Builtin(BuiltinScalarType::I32), "hloml.box_int32"))
        }
        MlirType::Hloml(HlomlType::Int64) => {
            Some((MlirType::Builtin(BuiltinScalarType::I64), "hloml.box_int64"))
        }
        MlirType::Hloml(HlomlType::Nativeint) => Some((
            MlirType::Builtin(BuiltinScalarType::I64),
            "hloml.box_nativeint",
        )),
        MlirType::Hloml(_) | MlirType::Oml(_) | MlirType::Builtin(_) => None,
    }
}

/// Checks whether every incoming branch to `(b_idx, a_idx)` supplies a value in `raw_scalar_of`.
///
/// # Arguments
/// * `fn_spec` - Enclosing [`FunctionSpec`].
/// * `b_idx` - Target block index.
/// * `a_idx` - Target block parameter index.
/// * `raw_scalar_of` - Known `boxed_id -> raw_ssa` mapping.
///
/// # Returns
/// `true` if all incoming edges to `(b_idx, a_idx)` have known raw scalar origins.
fn all_predecessors_have_raw_scalar(
    fn_spec: &FunctionSpec,
    b_idx: usize,
    a_idx: usize,
    raw_scalar_of: &BTreeMap<u32, SsaVal>,
) -> bool {
    fn_spec.blocks.iter().all(|pred| {
        pred.ops.iter().all(|op| match op {
            OpKind::CfBr { dest, args } if usize::try_from(dest.raw()) == Ok(b_idx) => args
                .get(a_idx)
                .is_some_and(|v| raw_scalar_of.contains_key(&v.id)),
            OpKind::CfCondBr {
                true_dest,
                true_args,
                false_dest,
                false_args,
                ..
            } => {
                let t_ok = usize::try_from(true_dest.raw()) != Ok(b_idx)
                    || true_args
                        .get(a_idx)
                        .is_some_and(|v| raw_scalar_of.contains_key(&v.id));
                let f_ok = usize::try_from(false_dest.raw()) != Ok(b_idx)
                    || false_args
                        .get(a_idx)
                        .is_some_and(|v| raw_scalar_of.contains_key(&v.id));
                t_ok && f_ok
            }
            OpKind::Generic { .. }
            | OpKind::CfBr { .. }
            | OpKind::FuncCall { .. }
            | OpKind::FuncReturn { .. } => true,
        })
    })
}

/// Scans `fn_spec` for boxed scalar operations (`const_float`, `box_int*`) and maps `boxed_id -> raw_ssa`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to scan.
///
/// # Returns
/// Initial `boxed_id -> raw_ssa` map.
fn collect_initial_raw_scalars(fn_spec: &FunctionSpec) -> BTreeMap<u32, SsaVal> {
    let mut raw_scalar_of: BTreeMap<u32, SsaVal> = BTreeMap::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                ..
            } = op
                && matches!(
                    op_name.as_str(),
                    "hloml.const_float"
                        | "hloml.box_int32"
                        | "hloml.box_int64"
                        | "hloml.box_nativeint"
                )
            {
                let raw_v = hloml_op_at(operands, 0);
                let boxed_v = hloml_op_at(results, 0);
                raw_scalar_of.insert(boxed_v.id, raw_v);
            }
        }
    }
    raw_scalar_of
}

/// Unboxes loop-carried `!hloml.float`, `!hloml.int32`, `!hloml.int64`, and `!hloml.nativeint` block parameters.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] whose non-entry CFG loop block arguments are inspected and unboxed.
fn unbox_loop_carried_scalars(fn_spec: &mut FunctionSpec) {
    let mut raw_scalar_of = collect_initial_raw_scalars(fn_spec);
    let mut next_ssa = fn_spec.num_ssa_vals;
    let num_blocks = fn_spec.blocks.len();

    for b_idx in 1..num_blocks {
        let candidates: Vec<(usize, SsaVal, MlirType, &'static str)> =
            fn_spec.blocks.get(b_idx).map_or_else(Vec::new, |blk| {
                blk.args
                    .iter()
                    .enumerate()
                    .filter_map(|(a_idx, &arg)| {
                        let (rty, bop) = classify_boxable_block_arg(arg.ty)?;
                        Some((a_idx, arg, rty, bop))
                    })
                    .collect()
            });

        for (a_idx, old_arg, raw_ty, box_op) in candidates {
            if !all_predecessors_have_raw_scalar(fn_spec, b_idx, a_idx, &raw_scalar_of) {
                continue;
            }
            let new_raw_arg = SsaVal {
                id: next_ssa,
                ty: raw_ty,
            };
            next_ssa = next_ssa.saturating_add(1);
            raw_scalar_of.insert(old_arg.id, new_raw_arg);

            for pred in &mut fn_spec.blocks {
                for op in &mut pred.ops {
                    match op {
                        OpKind::CfBr { dest, args } if usize::try_from(dest.raw()) == Ok(b_idx) => {
                            let _ = args.get_mut(a_idx).map(|slot| {
                                *slot = raw_scalar_of.get(&slot.id).copied().unwrap_or(*slot);
                            });
                        }
                        OpKind::CfCondBr {
                            true_dest,
                            true_args,
                            false_dest,
                            false_args,
                            ..
                        } => {
                            if usize::try_from(true_dest.raw()) == Ok(b_idx) {
                                let _ = true_args.get_mut(a_idx).map(|slot| {
                                    *slot = raw_scalar_of.get(&slot.id).copied().unwrap_or(*slot);
                                });
                            }
                            if usize::try_from(false_dest.raw()) == Ok(b_idx) {
                                let _ = false_args.get_mut(a_idx).map(|slot| {
                                    *slot = raw_scalar_of.get(&slot.id).copied().unwrap_or(*slot);
                                });
                            }
                        }
                        OpKind::Generic { .. }
                        | OpKind::CfBr { .. }
                        | OpKind::FuncCall { .. }
                        | OpKind::FuncReturn { .. } => {}
                    }
                }
            }

            let _ = fn_spec.blocks.get_mut(b_idx).map(|target_blk| {
                let _ = target_blk
                    .args
                    .get_mut(a_idx)
                    .map(|arg_slot| *arg_slot = new_raw_arg);
                let mut rebox_prefix = vec![OpKind::Generic {
                    op_name: String::from(box_op),
                    operands: vec![new_raw_arg],
                    results: vec![old_arg],
                    attrs: Vec::new(),
                }];
                rebox_prefix.append(&mut target_blk.ops);
                target_blk.ops = rebox_prefix;
            });
        }
    }
    fn_spec.num_ssa_vals = next_ssa;
}

/// Runs `hloml-unbox-scalars-and-fold`: folds 63-bit two's-complement [`OcamlInt63`] constants
/// and unboxes local basic-block and CFG loop `float`, `int32`, `int64`, and `nativeint` operations.
///
/// # Arguments
/// * `module` - Input [`MlirModuleSpec`] in the `hloml` dialect.
///
/// # Returns
/// Constant-folded and scalar-unboxed [`MlirModuleSpec`].
#[must_use]
pub fn unbox_scalars_and_fold(module: &MlirModuleSpec) -> MlirModuleSpec {
    let mut out = module.clone();
    for f in &mut out.functions {
        fold_scalars_and_unbox_in_fn(f);
        unbox_loop_carried_scalars(f);
        fold_scalars_and_unbox_in_fn(f);
    }
    out
}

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
fn try_unbox_or_fold_float_op(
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
fn dedup_boxed_int(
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
struct ScalarFoldState {
    /// Known `i1` constants (`ssa_id -> AttrFlag`).
    i1_consts: BTreeMap<u32, AttrFlag>,
    /// Known `i64` constants (`ssa_id -> i64`).
    i64_consts: BTreeMap<u32, i64>,
    /// Known `f64` constants (`ssa_id -> raw_bits`).
    f64_consts: BTreeMap<u32, u64>,
    /// Known 63-bit OCaml `int` constants (`ssa_id -> OcamlInt63`).
    int63_consts: BTreeMap<u32, OcamlInt63>,
    /// Known `!hloml.bool` constants (`ssa_id -> AttrFlag`).
    bool_consts: BTreeMap<u32, AttrFlag>,
    /// Unboxed `f64` scalar companion for `!hloml.float` values.
    unboxed_f64: BTreeMap<u32, SsaVal>,
    /// Canonical `box_int32` table (`raw_id -> boxed`).
    boxed_i32: BTreeMap<u32, SsaVal>,
    /// Canonical `box_int64` table (`raw_id -> boxed`).
    boxed_i64: BTreeMap<u32, SsaVal>,
    /// Canonical `box_nativeint` table (`raw_id -> boxed`).
    boxed_nat: BTreeMap<u32, SsaVal>,
    /// Active SSA substitution map.
    subst: BTreeMap<u32, SsaVal>,
}

impl ScalarFoldState {
    /// Records constant definitions (`arith.constant`, `const_int`, `const_bool`, `const_float`).
    ///
    /// # Arguments
    /// * `op_name` - Operation name string.
    /// * `operands` - Operation operands.
    /// * `results` - Operation results.
    /// * `attrs` - Operation attributes.
    fn record_const_def(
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
    fn try_fold_cmp(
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
    fn try_fold_unary_scalar(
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
fn fold_scalars_and_unbox_in_fn(fn_spec: &mut FunctionSpec) {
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
fn try_fold_int63_op(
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
fn emit_const_int63(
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

/// Validates whether `effc_fn` is a single-block linear `continue_deep` handler safe to inline.
///
/// # Arguments
/// * `effc_fn` - Candidate effect-clause [`FunctionSpec`].
/// * `num_caps` - Number of leading captured environment arguments on `effc_fn`.
///
/// # Returns
/// `true` if `effc_fn` resumes its continuation `%k` linearly once and returns that result.
fn is_linear_effc_handler(effc_fn: &FunctionSpec, num_caps: usize) -> bool {
    if effc_fn.arg_types.len() != num_caps.saturating_add(2) || effc_fn.ret_types.len() != 1 {
        return false;
    }
    let mut continue_res: Option<u32> = None;
    let mut k_uses: usize = 0;

    for blk in effc_fn.blocks.iter().take(1) {
        let k_param = hloml_op_at(&blk.args, num_caps.saturating_add(1));
        for op in &blk.ops {
            match op {
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    ..
                } => {
                    for v in operands {
                        if v.id == k_param.id {
                            k_uses = k_uses.saturating_add(1);
                        }
                    }
                    if op_name == "hloml.continue_deep" {
                        if continue_res.is_some() || hloml_op_at(operands, 0).id != k_param.id {
                            return false;
                        }
                        continue_res = Some(hloml_op_at(results, 0).id);
                    } else if matches!(
                        op_name.as_str(),
                        "hloml.perform" | "hloml.discontinue_deep" | "hloml.raise"
                    ) {
                        return false;
                    }
                }
                OpKind::FuncCall { args, .. } => {
                    if args.iter().any(|v| v.id == k_param.id) {
                        return false;
                    }
                }
                OpKind::FuncReturn { operands } => {
                    if Some(hloml_op_at(operands, 0).id) != continue_res {
                        return false;
                    }
                }
                OpKind::CfBr { .. } | OpKind::CfCondBr { .. } => return false,
            }
        }
    }
    k_uses == 1
}

/// Inlines a validated linear `effc_fn` at a `hloml.perform(%eff)` site, computing the resumed value.
///
/// # Arguments
/// * `effc_fn` - Validated linear handler [`FunctionSpec`].
/// * `effc_caps` - Captured environment values of `effc_fn`.
/// * `eff_val` - Performed `!hloml.effect` value.
/// * `perf_res_ty` - Expected result [`MlirType`] of `hloml.perform`.
/// * `next_ssa` - Mutable SSA allocator of the host function.
/// * `out_ops` - Host block operation list.
///
/// # Returns
/// Resumed [`SsaVal`] of type `perf_res_ty`.
fn inline_linear_effc_resume(
    effc_fn: &FunctionSpec,
    effc_caps: &[SsaVal],
    eff_val: SsaVal,
    perf_res_ty: MlirType,
    next_ssa: &mut u32,
    out_ops: &mut Vec<OpKind>,
) -> SsaVal {
    let mut map: BTreeMap<u32, SsaVal> = BTreeMap::new();
    let mut resumed_val = eff_val;

    for blk in effc_fn.blocks.iter().take(1) {
        for (cap_v, param_v) in effc_caps.iter().zip(blk.args.iter()) {
            let coerced = coerce_hloml_val(*cap_v, param_v.ty, next_ssa, out_ops);
            map.insert(param_v.id, coerced);
        }
        let eff_param = hloml_op_at(&blk.args, effc_caps.len());
        let coerced_eff = coerce_hloml_val(eff_val, eff_param.ty, next_ssa, out_ops);
        map.insert(eff_param.id, coerced_eff);

        for op in &blk.ops {
            match op {
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    attrs,
                } => {
                    if op_name == "hloml.continue_deep" {
                        let arg_v = hloml_op_at(operands, 1);
                        let raw_resume = map.get(&arg_v.id).copied().unwrap_or(arg_v);
                        resumed_val = coerce_hloml_val(raw_resume, perf_res_ty, next_ssa, out_ops);
                    } else {
                        let mapped_ops: Vec<SsaVal> = operands
                            .iter()
                            .map(|v| map.get(&v.id).copied().unwrap_or(*v))
                            .collect();
                        let mut mapped_res = Vec::with_capacity(results.len());
                        for r in results {
                            let nr = SsaVal {
                                id: *next_ssa,
                                ty: r.ty,
                            };
                            *next_ssa = next_ssa.saturating_add(1);
                            map.insert(r.id, nr);
                            mapped_res.push(nr);
                        }
                        out_ops.push(OpKind::Generic {
                            op_name: op_name.clone(),
                            operands: mapped_ops,
                            results: mapped_res,
                            attrs: attrs.clone(),
                        });
                    }
                }
                OpKind::FuncCall {
                    callee,
                    args,
                    results,
                } => {
                    let mapped_args: Vec<SsaVal> = args
                        .iter()
                        .map(|v| map.get(&v.id).copied().unwrap_or(*v))
                        .collect();
                    let mut mapped_res = Vec::with_capacity(results.len());
                    for r in results {
                        let nr = SsaVal {
                            id: *next_ssa,
                            ty: r.ty,
                        };
                        *next_ssa = next_ssa.saturating_add(1);
                        map.insert(r.id, nr);
                        mapped_res.push(nr);
                    }
                    out_ops.push(OpKind::FuncCall {
                        callee: callee.clone(),
                        args: mapped_args,
                        results: mapped_res,
                    });
                }
                OpKind::FuncReturn { .. } | OpKind::CfBr { .. } | OpKind::CfCondBr { .. } => {}
            }
        }
    }
    resumed_val
}

/// Runs `hloml-fuse-local-effects`: fuses non-escaping linear state/reader `hloml.match_with_deep` +
/// `hloml.perform` + `hloml.continue_deep` handlers inline within the caller region without allocating fibers.
///
/// # Arguments
/// * `module` - Input [`MlirModuleSpec`] in the `hloml` dialect.
///
/// # Returns
/// Effect-fused [`MlirModuleSpec`].
#[must_use]
pub fn fuse_local_effects(module: &MlirModuleSpec) -> MlirModuleSpec {
    let mut out = module.clone();
    let fn_map: BTreeMap<String, FunctionSpec> = out
        .functions
        .iter()
        .filter(|f| !f.blocks.is_empty())
        .map(|f| (f.sym_name.clone(), f.clone()))
        .collect();

    for f in &mut out.functions {
        let mut closures: BTreeMap<u32, (String, Vec<SsaVal>)> = BTreeMap::new();
        let mut subst: BTreeMap<u32, SsaVal> = BTreeMap::new();
        let mut next_ssa = f.num_ssa_vals;

        for blk in &mut f.blocks {
            let old_ops: Vec<OpKind> = std::mem::take(&mut blk.ops);
            let mut new_ops = Vec::with_capacity(old_ops.len());

            for mut op in old_ops {
                rewrite_op_operands(&mut op, &subst);
                if let OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    attrs,
                } = &op
                {
                    if op_name == "hloml.make_closure"
                        && let Some(MlirAttr::SymRef(sym)) = find_attr(attrs, "callee")
                    {
                        let res = hloml_op_at(results, 0);
                        closures.insert(res.id, (sym.clone(), operands.clone()));
                    } else if op_name == "hloml.match_with_deep" {
                        let body_cl = hloml_op_at(operands, 0);
                        let init_arg = hloml_op_at(operands, 1);
                        let retc_cl = hloml_op_at(operands, 2);
                        let effc_cl = hloml_op_at(operands, 4);
                        let match_res = hloml_op_at(results, 0);
                        if let (Some((body_sym, body_caps)), Some((retc_sym, retc_caps))) =
                            (closures.get(&body_cl.id), closures.get(&retc_cl.id))
                            && let (Some(body_fn), Some(retc_fn)) =
                                (fn_map.get(body_sym), fn_map.get(retc_sym))
                            && retc_fn.arg_types.len() == retc_caps.len().saturating_add(1)
                        {
                            let linear_effc =
                                closures.get(&effc_cl.id).and_then(|(esym, ecaps)| {
                                    let efn = fn_map.get(esym)?;
                                    is_linear_effc_handler(efn, ecaps.len()).then_some((efn, ecaps))
                                });
                            let bundle = EffectFusionBundle {
                                body: (body_fn, body_caps),
                                retc: (retc_fn, retc_caps),
                                effc: linear_effc,
                            };
                            if let Some(fused_val) = inline_with_bundle(
                                &bundle,
                                init_arg,
                                match_res.ty,
                                &mut next_ssa,
                                &mut new_ops,
                            ) {
                                subst.insert(match_res.id, fused_val);
                                continue;
                            }
                        }
                    }
                }
                new_ops.push(op);
            }
            blk.ops = new_ops;
        }
        f.num_ssa_vals = next_ssa;
        eliminate_dead_pure_ops(f);
    }
    out
}

/// Bundles handler specifications for [`inline_with_bundle`].
struct EffectFusionBundle<'a> {
    /// Body [`FunctionSpec`] and its captured environment operands.
    body: (&'a FunctionSpec, &'a [SsaVal]),
    /// Return-clause [`FunctionSpec`] and its captured environment operands.
    retc: (&'a FunctionSpec, &'a [SsaVal]),
    /// Optional linear effect-clause [`FunctionSpec`] and its captured environment operands.
    effc: Option<(&'a FunctionSpec, &'a Vec<SsaVal>)>,
}

/// Executes single-block handler validation and linear effect fusion from an [`EffectFusionBundle`].
///
/// # Arguments
/// * `bundle` - [`EffectFusionBundle`] containing body, `retc`, and optional `effc`.
/// * `init_arg` - Initial argument [`SsaVal`] passed to `body`.
/// * `match_res_ty` - Expected result [`MlirType`] of `hloml.match_with_deep`.
/// * `next_ssa` - Mutable SSA allocator.
/// * `out_ops` - Output operation buffer.
///
/// # Returns
/// Optional fused [`SsaVal`].
fn inline_with_bundle(
    bundle: &EffectFusionBundle<'_>,
    init_arg: SsaVal,
    match_res_ty: MlirType,
    next_ssa: &mut u32,
    out_ops: &mut Vec<OpKind>,
) -> Option<SsaVal> {
    let (body_fn, body_caps) = bundle.body;
    let (retc_fn, retc_caps) = bundle.retc;
    if body_fn.arg_types.len() != body_caps.len().saturating_add(1) || body_fn.ret_types.len() != 1
    {
        return None;
    }
    let mut trial_ssa = *next_ssa;
    let mut map: BTreeMap<u32, SsaVal> = BTreeMap::new();
    let mut trial_ops = Vec::new();
    let mut b_val = init_arg;

    for body_blk in body_fn.blocks.iter().take(1) {
        for (cap_v, param_v) in body_caps.iter().zip(body_blk.args.iter()) {
            let c = coerce_hloml_val(*cap_v, param_v.ty, &mut trial_ssa, &mut trial_ops);
            map.insert(param_v.id, c);
        }
        let arg_param = hloml_op_at(&body_blk.args, body_caps.len());
        let coerced_init = coerce_hloml_val(init_arg, arg_param.ty, &mut trial_ssa, &mut trial_ops);
        map.insert(arg_param.id, coerced_init);

        for op in &body_blk.ops {
            match op {
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    attrs,
                } => {
                    if matches!(
                        op_name.as_str(),
                        "hloml.apply"
                            | "hloml.raise"
                            | "hloml.match_with_deep"
                            | "hloml.continue_with_shallow"
                    ) {
                        return None;
                    }
                    if op_name == "hloml.perform" {
                        let (effc_fn, effc_caps) = bundle.effc?;
                        let eff_op = hloml_op_at(operands, 0);
                        let eff_in = map.get(&eff_op.id).copied().unwrap_or(eff_op);
                        let perf_res = hloml_op_at(results, 0);
                        let resumed = inline_linear_effc_resume(
                            effc_fn,
                            effc_caps,
                            eff_in,
                            perf_res.ty,
                            &mut trial_ssa,
                            &mut trial_ops,
                        );
                        map.insert(perf_res.id, resumed);
                        continue;
                    }
                    let mapped_ops: Vec<SsaVal> = operands
                        .iter()
                        .map(|v| map.get(&v.id).copied().unwrap_or(*v))
                        .collect();
                    let mut mapped_res = Vec::with_capacity(results.len());
                    for r in results {
                        let nr = SsaVal {
                            id: trial_ssa,
                            ty: r.ty,
                        };
                        trial_ssa = trial_ssa.saturating_add(1);
                        map.insert(r.id, nr);
                        mapped_res.push(nr);
                    }
                    trial_ops.push(OpKind::Generic {
                        op_name: op_name.clone(),
                        operands: mapped_ops,
                        results: mapped_res,
                        attrs: attrs.clone(),
                    });
                }
                OpKind::FuncReturn { operands } => {
                    let ret_op = hloml_op_at(operands, 0);
                    b_val = map.get(&ret_op.id).copied().unwrap_or(ret_op);
                }
                OpKind::FuncCall { .. } | OpKind::CfBr { .. } | OpKind::CfCondBr { .. } => {
                    return None;
                }
            }
        }
    }

    let final_val = emit_inlined_retc_call(
        retc_fn,
        retc_caps,
        b_val,
        match_res_ty,
        &mut trial_ssa,
        &mut trial_ops,
    );
    *next_ssa = trial_ssa;
    out_ops.append(&mut trial_ops);
    Some(final_val)
}

/// Emits the return-clause call and result coercion for a fused `hloml.match_with_deep` site.
///
/// # Arguments
/// * `retc_fn` - Return-clause [`FunctionSpec`].
/// * `retc_caps` - Captured environment operands of `retc_fn`.
/// * `body_val` - Normal return [`SsaVal`] computed by the fused body.
/// * `match_res_ty` - Expected result [`MlirType`] of `hloml.match_with_deep`.
/// * `trial_ssa` - Mutable SSA allocator.
/// * `trial_ops` - Output operation buffer.
///
/// # Returns
/// Coerced final [`SsaVal`] of type `match_res_ty`.
fn emit_inlined_retc_call(
    retc_fn: &FunctionSpec,
    retc_caps: &[SsaVal],
    body_val: SsaVal,
    match_res_ty: MlirType,
    trial_ssa: &mut u32,
    trial_ops: &mut Vec<OpKind>,
) -> SsaVal {
    let retc_ret_ty = retc_fn
        .ret_types
        .first()
        .copied()
        .unwrap_or(MlirType::Hloml(HlomlType::Val));
    let mut retc_args = Vec::with_capacity(retc_fn.arg_types.len());
    for (&cap_v, &pty) in retc_caps.iter().zip(retc_fn.arg_types.iter()) {
        retc_args.push(coerce_hloml_val(cap_v, pty, trial_ssa, trial_ops));
    }
    let val_pty = retc_fn
        .arg_types
        .get(retc_caps.len())
        .copied()
        .unwrap_or(MlirType::Hloml(HlomlType::Val));
    retc_args.push(coerce_hloml_val(body_val, val_pty, trial_ssa, trial_ops));

    let retc_out = SsaVal {
        id: *trial_ssa,
        ty: retc_ret_ty,
    };
    *trial_ssa = trial_ssa.saturating_add(1);
    trial_ops.push(OpKind::FuncCall {
        callee: retc_fn.sym_name.clone(),
        args: retc_args,
        results: vec![retc_out],
    });
    coerce_hloml_val(retc_out, match_res_ty, trial_ssa, trial_ops)
}

/// Runs `--hloml-canonicalize`: local `box_val`/`unbox_val` & `pack_module`/`unpack_module` folding,
/// 63-bit integer constant folding, and pure dead-code elimination.
///
/// # Arguments
/// * `module` - Input [`MlirModuleSpec`] in the `hloml` dialect.
///
/// # Returns
/// Canonicalized [`MlirModuleSpec`].
#[must_use]
pub fn canonicalize_hloml(module: &MlirModuleSpec) -> MlirModuleSpec {
    let mut out = module.clone();
    for f in &mut out.functions {
        fold_pack_unpack_and_box_in_fn(f);
        fold_scalars_and_unbox_in_fn(f);
    }
    out
}

/// Runs the complete `--hloml-opt` pipeline (`specialize_modules` -> `devirtualize_closures` ->
/// `fuse_local_effects` -> `devirtualize_closures` -> `unbox_scalars_and_fold`).
///
/// # Arguments
/// * `module` - Input [`MlirModuleSpec`] in the `hloml` dialect.
///
/// # Returns
/// Optimized [`MlirModuleSpec`].
#[must_use]
pub fn optimize_hloml(module: &MlirModuleSpec) -> MlirModuleSpec {
    let s1 = specialize_modules(module);
    let s2 = devirtualize_closures(&s1);
    let s3 = fuse_local_effects(&s2);
    let s4 = devirtualize_closures(&s3);
    let mut s5 = unbox_scalars_and_fold(&s4);
    prune_dead_private_functions(&mut s5);
    s5
}
