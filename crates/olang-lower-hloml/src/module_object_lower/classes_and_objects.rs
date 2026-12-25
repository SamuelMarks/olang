// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multiple-inheritance class linearization, shared vtable layout, and Caml-hashed `#method` dispatch.

use super::sig_coercion::{resolve_external_mod_path_val, resolve_mod_path_val};
use super::{
    ActiveObjectSelf, ClassDesc, InheritedExternalClass, LinearizedClass, ObjectVtablePlan,
    is_runtime_param,
};
use crate::LowerCtx;
use crate::closure_lower::SavedScope;
use crate::closure_lower::bind_runtime_func_params;
use crate::closure_lower::scan_expr_free_vars;
use crate::closure_lower::scan_params_free_vars;
use crate::compute_tag_hash_i64;
use crate::lower_expr;
use crate::pattern_compile::bind_irrefutable_pattern;
use crate::pattern_compile::collect_pattern_vars;
use olang_codegen::ExactArity;
use olang_codegen::OcmxClassMethod;
use olang_codegen::UncurriedSymbolName;
use olang_error::OlangResult;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::HlomlIntBinOp;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_syntax::ast::ClassExpr;
use olang_syntax::ast::ClassField;
use olang_syntax::ast::Expr;
use olang_syntax::ast::FuncParam;
use olang_syntax::ast::ObjectBody;
use olang_syntax::ast::QualIdent;
use olang_types::compiler::ClassExprId;
use olang_types::compiler::ExprId;
use olang_types::compiler::LowerIdent;
use olang_types::compiler::PatId;
use olang_types::paths::NonEmptyText;
use olang_types::span::ByteOffset;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Linearizes `ClassExpr` (`Fun`, `Structure`, `Inherit` diamond superclasses, `Let`, `Apply`, `Constraint`).
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `ce_id` - Surface [`ClassExprId`].
/// * `lin` - Mutable [`LinearizedClass`] accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn linearize_class_expr(
    ctx: &LowerCtx<'_>,
    ce_id: ClassExprId,
    lin: &mut LinearizedClass,
) -> OlangResult<()> {
    match ctx.ast.get(ce_id)?.kind.clone() {
        ClassExpr::Fun { param, body } => {
            lin.params.push(param);
            linearize_class_expr(ctx, body, lin)
        }
        ClassExpr::Constraint { class_expr, .. } => linearize_class_expr(ctx, class_expr, lin),
        ClassExpr::Apply { class_expr, args } => {
            let ext_before = lin.external_inherits.len();
            linearize_class_expr(ctx, class_expr, lin)?;
            let mut remaining = Vec::with_capacity(lin.params.len());
            let mut arg_iter = args.iter();
            for p in lin.params.drain(..) {
                if let FuncParam::Val { pat, .. } = &p
                    && let Some(carg) = arg_iter.next()
                {
                    lin.inherited_bindings.push((*pat, carg.expr));
                } else {
                    remaining.push(p);
                }
            }
            lin.params = remaining;
            for ext in lin.external_inherits.iter_mut().skip(ext_before) {
                while ext.forwarded_param_count > 0
                    && let Some(carg) = arg_iter.next()
                {
                    ext.applied_args.push(carg.expr);
                    ext.forwarded_param_count = ext.forwarded_param_count.saturating_sub(1);
                }
            }
            Ok(())
        }
        ClassExpr::Let {
            bindings,
            body: class_expr,
            ..
        } => {
            for b in &bindings {
                lin.inherited_bindings.push((b.pat, b.expr));
            }
            linearize_class_expr(ctx, class_expr, lin)
        }
        ClassExpr::Path { path, .. } => {
            resolve_class_path_inheritance(ctx, &path, lin);
            Ok(())
        }
        ClassExpr::Structure(obody) => {
            if obody.self_pat.is_some() {
                lin.self_pat = obody.self_pat;
            }
            linearize_object_fields(ctx, &obody.fields, lin)
        }
        ClassExpr::Extension { .. } => Ok(()),
    }
}

/// Resolves an unqualified, submodule-qualified (`Sub.cls`), or cross-module `.ocmx` (`OtherMod.cls`)
/// superclass path into `lin`.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `path` - Superclass [`QualIdent<LowerIdent>`].
/// * `lin` - Mutable [`LinearizedClass`] accumulator.
pub(super) fn resolve_class_path_inheritance(
    ctx: &LowerCtx<'_>,
    path: &QualIdent<LowerIdent>,
    lin: &mut LinearizedClass,
) {
    let cname = path.name.as_str();
    let local_hit = path.module_path.as_ref().map_or_else(
        || ctx.classes.get(cname).cloned(),
        |mp| {
            let flat = crate::format_mod_path_resolved(ctx, mp);
            ctx.classes.get(&format!("{flat}.{cname}")).cloned()
        },
    );
    if let Some(parent) = local_hit {
        lin.params.extend(parent.params.iter().cloned());
        merge_inherited_members(&parent, lin);
        return;
    }
    let Some(mp) = &path.module_path else {
        return;
    };
    let flat = crate::format_mod_path_resolved(ctx, mp);
    let stripped = flat.strip_prefix("Stdlib.").unwrap_or(flat.as_str());
    let ocmx_layout = if ctx.typed.external_modules.contains_key(stripped) {
        ctx.imported_ocmx
            .lookup(stripped, cname)
            .and_then(|e| e.class_layout.clone())
    } else if let Some((ext_unit, sub_prefix)) = stripped.split_once('.')
        && ctx.typed.external_modules.contains_key(ext_unit)
    {
        ctx.imported_ocmx
            .lookup(ext_unit, &format!("{sub_prefix}.{cname}"))
            .and_then(|e| e.class_layout.clone())
    } else {
        None
    };
    if let Some(layout) = ocmx_layout {
        let forwarded_param_count = usize::from(layout.runtime_param_count);
        lin.external_inherits.push(InheritedExternalClass {
            layout,
            applied_args: Vec::new(),
            forwarded_param_count,
            alias: None,
        });
    }
}

/// Merges superclass ivars, methods, external parents, and initializers into `lin`.
///
/// # Arguments
/// * `parent` - Superclass [`ClassDesc`].
/// * `lin` - Subclass [`LinearizedClass`] accumulator.
pub(super) fn merge_inherited_members(parent: &ClassDesc, lin: &mut LinearizedClass) {
    if lin.self_pat.is_none() {
        lin.self_pat = parent.self_pat;
    }
    lin.inherited_bindings
        .extend(parent.inherited_bindings.iter().copied());
    lin.external_inherits
        .extend(parent.external_inherits.iter().cloned());
    for (iname, iexpr) in &parent.ivar_inits {
        if let Some(slot) = lin.ivar_inits.iter_mut().find(|(n, _)| n == iname) {
            if iexpr.is_some() {
                slot.1 = *iexpr;
            }
        } else {
            lin.ivar_inits.push((iname.clone(), *iexpr));
        }
    }
    for (mname, mparams, mbody) in &parent.methods {
        if let Some(slot) = lin.methods.iter_mut().find(|(n, _, _)| n == mname) {
            slot.1.clone_from(mparams);
            slot.2 = *mbody;
        } else {
            lin.methods.push((mname.clone(), mparams.clone(), *mbody));
        }
    }
    lin.initializers.extend(parent.initializers.iter().copied());
}

/// Collects `Inherit`, `Val`, `Method`, and `Initializer` items from an [`ObjectBody`].
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fields` - [`ClassField`] slice.
/// * `lin` - [`LinearizedClass`] accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn linearize_object_fields(
    ctx: &LowerCtx<'_>,
    fields: &[ClassField],
    lin: &mut LinearizedClass,
) -> OlangResult<()> {
    for cf in fields {
        match cf {
            ClassField::Inherit {
                class_expr, alias, ..
            } => {
                let mut parent_lin = LinearizedClass::default();
                linearize_class_expr(ctx, *class_expr, &mut parent_lin)?;
                if let Some(super_id) = alias {
                    let sname = super_id.as_str().to_owned();
                    for ext in &mut parent_lin.external_inherits {
                        if ext.alias.is_none() {
                            ext.alias = Some(sname.clone());
                        }
                    }
                }
                let temp_desc = ClassDesc {
                    ctor_val: SsaVal {
                        id: 0,
                        ty: MlirType::Hloml(HlomlType::Closure),
                    },
                    self_pat: parent_lin.self_pat,
                    params: parent_lin.params,
                    inherited_bindings: parent_lin.inherited_bindings,
                    external_inherits: parent_lin.external_inherits,
                    ivar_inits: parent_lin.ivar_inits,
                    methods: parent_lin.methods.clone(),
                    initializers: parent_lin.initializers,
                };
                merge_inherited_members(&temp_desc, lin);
                if let Some(super_id) = alias {
                    for (mname, mparams, mbody) in parent_lin.methods {
                        let skey = format!("{}#{mname}", super_id.as_str());
                        if let Some(slot) = lin.methods.iter_mut().find(|(n, _, _)| n == &skey) {
                            slot.1 = mparams;
                            slot.2 = mbody;
                        } else {
                            lin.methods.push((skey, mparams, mbody));
                        }
                    }
                }
            }
            ClassField::Val { name, init, .. } => {
                let key = name.as_str().to_owned();
                if let Some(slot) = lin.ivar_inits.iter_mut().find(|(n, _)| n == &key) {
                    if init.is_some() {
                        slot.1 = *init;
                    }
                } else {
                    lin.ivar_inits.push((key, *init));
                }
            }
            ClassField::Method {
                name, params, body, ..
            } => {
                if let Some(b_id) = body {
                    let key = name.as_str().to_owned();
                    if let Some(slot) = lin.methods.iter_mut().find(|(n, _, _)| n == &key) {
                        slot.1.clone_from(params);
                        slot.2 = *b_id;
                    } else {
                        lin.methods.push((key, params.clone(), *b_id));
                    }
                }
            }
            ClassField::Initializer(e_id) => lin.initializers.push(*e_id),
            ClassField::Attributed { field, .. } => {
                linearize_object_fields(ctx, std::slice::from_ref(field.as_ref()), lin)?;
            }
            ClassField::Constraint(_, _)
            | ClassField::FloatingAttr(_)
            | ClassField::Extension { .. } => {}
        }
    }
    Ok(())
}

/// Lowers an immediate `object (self) ... end` expression into a shared-vtable `hloml.make_object`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `body` - Surface [`ObjectBody`].
///
/// # Returns
/// `!hloml.object` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on field/method lowering failure.
pub fn lower_immediate_object(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    body: &ObjectBody,
) -> OlangResult<SsaVal> {
    let mut lin = LinearizedClass {
        self_pat: body.self_pat,
        ..LinearizedClass::default()
    };
    linearize_object_fields(ctx, &body.fields, &mut lin)?;
    let (obj_val, _) = instantiate_linearized_object(
        ctx,
        fb,
        ("imm_obj", "imm_obj"),
        SymbolVisibility::Private,
        &lin,
        &[],
    )?;
    Ok(obj_val)
}

/// Emits one static read-only `@__olang_vtable_<Unit>_<Class>` dispatch table, allocates ONLY the
/// `Object_tag (248)` instance block, runs inherited `.ocmx` `cprep`/`cinit` helpers, and runs `initializers`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `labels` - Pair `(short_class_label, qualified_vtable_label)`.
/// * `meth_vis` - [`SymbolVisibility`] for lifted 0-capture method functions.
/// * `lin` - [`LinearizedClass`] layout.
/// * `forwarded_args` - Forwarded unapplied external superclass constructor arguments.
///
/// # Returns
/// Pair `(instantiated_object_ssa, ObjectVtablePlan)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on method/initializer lowering failure.
pub(super) fn instantiate_linearized_object(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    labels: (&str, &str),
    meth_vis: SymbolVisibility,
    lin: &LinearizedClass,
    forwarded_args: &[SsaVal],
) -> OlangResult<(SsaVal, ObjectVtablePlan)> {
    let (class_label, vtable_label) = labels;
    let saved_outer_vals = ctx.val_env.clone();
    let zero_span = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    for &(pat_id, expr_id) in &lin.inherited_bindings {
        let bv = lower_expr(ctx, fb, expr_id)?;
        bind_irrefutable_pattern(ctx, fb, pat_id, bv, zero_span)?;
    }

    let plan = build_object_vtable_and_layout(ctx, vtable_label, meth_vis, lin)?;
    let unit_val = fb.hloml().const_unit();
    let mut local_vals = Vec::with_capacity(plan.inline_local_ivars.len());
    for &(_, init_opt) in &plan.inline_local_ivars {
        let v = match init_opt {
            Some(eid) => lower_expr(ctx, fb, eid)?,
            None => unit_val,
        };
        local_vals.push(v);
    }
    let m_saved = SavedScope::capture(ctx, Some(&plan.method_free_vars));
    let ext_prefix_len = plan
        .total_payload_len
        .saturating_sub(local_vals.len().saturating_add(m_saved.captures.len()));
    let mut payload_fields = vec![unit_val; ext_prefix_len];
    payload_fields.extend(local_vals);
    for &(_, cap_v) in &m_saved.captures {
        payload_fields.push(cap_v);
    }
    payload_fields.resize(plan.total_payload_len, unit_val);

    let obj_val = fb.hloml().make_object_with_vtable(
        class_label,
        &plan.vtable_sym,
        &plan.sorted_vtable,
        &payload_fields,
    );

    let ext_arg_sets = if lin.external_inherits.is_empty() {
        Vec::new()
    } else {
        emit_external_parent_cpreps(
            ctx,
            fb,
            obj_val,
            None,
            (&lin.external_inherits, &plan.ext_deltas),
            forwarded_args,
        )?
    };
    for &(obj_slot, eid) in &plan.post_prep_overrides {
        let v = lower_expr(ctx, fb, eid)?;
        let idx = fb.hloml().const_int(obj_slot);
        let _ = fb.hloml().mutate_field(obj_val, idx, v);
    }
    if !ext_arg_sets.is_empty() {
        emit_external_parent_cinits(
            fb,
            obj_val,
            None,
            (&lin.external_inherits, &plan.ext_deltas),
            &ext_arg_sets,
        );
    }
    run_local_object_initializers(
        ctx,
        fb,
        obj_val,
        None,
        &plan.ivar_slots,
        lin.self_pat,
        &lin.initializers,
    )?;
    ctx.val_env = saved_outer_vals;
    Ok((obj_val, plan))
}

/// Computes `Object_tag (248)` field offsets, hidden capture slots, and lifts 0-capture methods into
/// a shared static `@__olang_vtable_<Unit>_<Class>` dispatch table.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `vtable_label` - Class or immediate-object label for vtable symbol naming.
/// * `meth_vis` - [`SymbolVisibility`] for lifted 0-capture method functions.
/// * `lin` - [`LinearizedClass`].
///
/// # Returns
/// Populated [`ObjectVtablePlan`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on free-variable scan or method body lowering failure.
pub(super) fn build_object_vtable_and_layout(
    ctx: &mut LowerCtx<'_>,
    vtable_label: &str,
    meth_vis: SymbolVisibility,
    lin: &LinearizedClass,
) -> OlangResult<ObjectVtablePlan> {
    let mut ivar_slots = BTreeMap::new();
    let mut ordered_ivar_names = Vec::new();
    let mut ext_deltas = Vec::with_capacity(lin.external_inherits.len());
    let mut cursor = 0_usize;

    for ext in &lin.external_inherits {
        let delta = cursor;
        ext_deltas.push(delta);
        for (idx, iname) in ext.layout.ivar_names.iter().enumerate() {
            let slot = i64::try_from(delta.saturating_add(idx).saturating_add(2)).unwrap_or(2);
            ivar_slots.insert(iname.clone(), slot);
            if delta == 0 && ext.layout.hidden_capture_count == 0 {
                ordered_ivar_names.push(iname.clone());
            }
        }
        cursor = cursor
            .saturating_add(ext.layout.ivar_names.len())
            .saturating_add(usize::from(ext.layout.hidden_capture_count));
    }

    let mut inline_local_ivars = Vec::new();
    let mut post_prep_overrides = Vec::new();
    let can_append_ordered = lin.external_inherits.is_empty() || ordered_ivar_names.len() == cursor;
    for (iname, init_opt) in &lin.ivar_inits {
        if let Some(&existing_slot) = ivar_slots.get(iname) {
            if let Some(eid) = init_opt {
                post_prep_overrides.push((existing_slot, *eid));
            }
        } else {
            let slot = i64::try_from(cursor.saturating_add(2)).unwrap_or(2);
            ivar_slots.insert(iname.clone(), slot);
            inline_local_ivars.push((cursor, *init_opt));
            if can_append_ordered {
                ordered_ivar_names.push(iname.clone());
            }
            cursor = cursor.saturating_add(1);
        }
    }

    let method_free_vars = collect_object_method_free_vars(ctx, lin, &ivar_slots)?;
    let probe_saved = SavedScope::capture(ctx, Some(&method_free_vars));
    let cap_base_slot = i64::try_from(cursor.saturating_add(2)).unwrap_or(2);
    let total_payload_len = cursor.saturating_add(probe_saved.captures.len());

    let mut vtable_map: BTreeMap<String, (String, i64, FunctionSpec)> = BTreeMap::new();
    populate_external_vtable_methods(
        ctx,
        vtable_label,
        meth_vis,
        (&lin.external_inherits, &ext_deltas),
        &mut vtable_map,
    );
    for (mname, mparams, mbody) in &lin.methods {
        let (msym, arity, mspec) = lift_zero_cap_object_method(
            ctx,
            (vtable_label, mname, meth_vis),
            lin.self_pat,
            (&ivar_slots, &method_free_vars, cap_base_slot),
            (mparams, *mbody),
        )?;
        vtable_map.insert(mname.clone(), (msym, arity, mspec));
    }

    let (sorted_vtable, ocmx_methods) =
        collect_sorted_vtable_and_ocmx_methods(vtable_map, meth_vis)?;
    let vtable_sym = ctx.alloc_vtable_symbol(vtable_label);

    Ok(ObjectVtablePlan {
        vtable_sym,
        sorted_vtable,
        ocmx_methods,
        ivar_slots,
        ordered_ivar_names,
        ext_deltas,
        inline_local_ivars,
        post_prep_overrides,
        method_free_vars,
        cap_base_slot,
        total_payload_len,
    })
}

/// Sorted `(method_sym, tag_hash, arity)` vtable entries paired with public `.ocmx` method specs.
pub(super) type SortedVtableAndOcmxMethods = (Vec<(String, i64, i64)>, Vec<OcmxClassMethod>);

/// Sorts `vtable_map` by 31-bit OCaml method tag hash and builds exported [`OcmxClassMethod`] specs when public.
///
/// # Arguments
/// * `vtable_map` - Map `method_name -> (method_sym, arity, method_ir)`.
/// * `meth_vis` - [`SymbolVisibility`] of the owning class.
///
/// # Returns
/// [`SortedVtableAndOcmxMethods`] pair `(sorted_vtable_entries, public_ocmx_methods)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on domain-type validation failure.
pub(super) fn collect_sorted_vtable_and_ocmx_methods(
    vtable_map: BTreeMap<String, (String, i64, FunctionSpec)>,
    meth_vis: SymbolVisibility,
) -> OlangResult<SortedVtableAndOcmxMethods> {
    let mut ocmx_methods = Vec::with_capacity(vtable_map.len());
    let mut by_hash: BTreeMap<i64, (String, i64)> = BTreeMap::new();
    for (mname, (msym, arity, mspec)) in vtable_map {
        by_hash.insert(compute_tag_hash_i64(&mname), (msym.clone(), arity));
        if meth_vis == SymbolVisibility::Public {
            let m_txt = NonEmptyText::new(&mname)?;
            let m_ar = ExactArity::new(u16::try_from(arity.max(1)).unwrap_or(1))?;
            let m_usym = UncurriedSymbolName::new(&msym)?;
            ocmx_methods.push(OcmxClassMethod {
                method_name: m_txt,
                arity: m_ar,
                method_symbol: m_usym,
                method_ir: mspec,
            });
        }
    }
    let sorted_vtable = by_hash.into_iter().map(|(h, (s, a))| (s, h, a)).collect();
    Ok((sorted_vtable, ocmx_methods))
}

/// Inserts inherited `.ocmx` superclass methods (and `alias#method` entries) into `vtable_map`,
/// emitting slot-shifted method copies whenever `delta > 0` under multiple inheritance.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `vtable_label` - Subclass label.
/// * `meth_vis` - [`SymbolVisibility`] for synthesized slot-shifted methods.
/// * `ext_pair` - Pair `(external_inherits, ext_deltas)`.
/// * `vtable_map` - Destination `method_name -> (code_sym, arity, method_ir)` map.
pub(super) fn populate_external_vtable_methods(
    ctx: &mut LowerCtx<'_>,
    vtable_label: &str,
    meth_vis: SymbolVisibility,
    ext_pair: (&[InheritedExternalClass], &[usize]),
    vtable_map: &mut BTreeMap<String, (String, i64, FunctionSpec)>,
) {
    let (exts, deltas) = ext_pair;
    for (ext, &delta) in exts.iter().zip(deltas.iter()) {
        for m in &ext.layout.methods {
            let raw_name = m.method_name.as_str();
            if raw_name.contains('#') {
                continue;
            }
            let (msym, mir) = if delta == 0 {
                (m.method_symbol.as_str().to_owned(), m.method_ir.clone())
            } else {
                let shifted_sym =
                    ctx.fresh_symbol(&format!("cmeth_shift_{vtable_label}_{raw_name}"));
                let shifted_ir = remap_method_ir_self_slots(
                    &m.method_ir,
                    &shifted_sym,
                    meth_vis,
                    i64::try_from(delta).unwrap_or(0),
                );
                ctx.module_builder.add_function(shifted_ir.clone());
                (shifted_sym, shifted_ir)
            };
            let ar_i64 = i64::from(m.arity.get());
            vtable_map.insert(raw_name.to_owned(), (msym.clone(), ar_i64, mir.clone()));
            if let Some(alias_name) = &ext.alias {
                vtable_map.insert(format!("{alias_name}#{raw_name}"), (msym, ar_i64, mir));
            }
        }
    }
}

/// Clones a 0-capture method [`FunctionSpec`] and shifts all `hloml.project_field` / `hloml.mutate_field`
/// constant slot indices (`>= 2`) targeting `%arg0` (`self_obj`) by `+ delta`.
///
/// # Arguments
/// * `orig` - Imported `.ocmx` method [`FunctionSpec`].
/// * `new_sym` - Fresh local symbol name.
/// * `vis` - [`SymbolVisibility`] of the shifted clone.
/// * `delta` - Positive payload slot offset.
///
/// # Returns
/// Slot-shifted [`FunctionSpec`].
pub(super) fn remap_method_ir_self_slots(
    orig: &FunctionSpec,
    new_sym: &str,
    vis: SymbolVisibility,
    delta: i64,
) -> FunctionSpec {
    let mut spec = orig.clone();
    new_sym.clone_into(&mut spec.sym_name);
    spec.visibility = vis;
    let Some(self_id) = spec
        .blocks
        .first()
        .and_then(|b| b.args.first())
        .map(|a| a.id)
    else {
        return spec;
    };
    let mut arith_i64: BTreeMap<u32, i64> = BTreeMap::new();
    let mut const_vals: BTreeMap<u32, i64> = BTreeMap::new();
    for blk in &spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = op
            {
                if op_name == "arith.constant"
                    && let [r0] = results.as_slice()
                    && let Some((_, MlirAttr::I64(v))) = attrs.first()
                {
                    arith_i64.insert(r0.id, *v);
                } else if op_name == "hloml.const_int"
                    && let ([op0], [r0]) = (operands.as_slice(), results.as_slice())
                    && let Some(&v) = arith_i64.get(&op0.id)
                {
                    const_vals.insert(r0.id, v);
                }
            }
        }
    }
    let mut next_ssa = spec.num_ssa_vals;
    for blk in &mut spec.blocks {
        let old_ops = std::mem::take(&mut blk.ops);
        let mut new_ops = Vec::with_capacity(old_ops.len().saturating_add(4));
        for mut op in old_ops {
            if let OpKind::Generic {
                op_name, operands, ..
            } = &mut op
                && matches!(
                    op_name.as_str(),
                    "hloml.project_field" | "hloml.mutate_field"
                )
                && let [obj_op, idx_slot, ..] = operands.as_mut_slice()
                && obj_op.id == self_id
                && let Some(&orig_c) = const_vals.get(&idx_slot.id)
                && orig_c >= 2
            {
                let fresh_raw = SsaVal {
                    id: next_ssa,
                    ty: MlirType::Builtin(BuiltinScalarType::I64),
                };
                let fresh_c = SsaVal {
                    id: next_ssa.saturating_add(1),
                    ty: MlirType::Hloml(HlomlType::Int),
                };
                next_ssa = next_ssa.saturating_add(2);
                new_ops.push(OpKind::Generic {
                    op_name: String::from("arith.constant"),
                    operands: Vec::new(),
                    results: vec![fresh_raw],
                    attrs: vec![(
                        String::from("value"),
                        MlirAttr::I64(orig_c.saturating_add(delta)),
                    )],
                });
                new_ops.push(OpKind::Generic {
                    op_name: String::from("hloml.const_int"),
                    operands: vec![fresh_raw],
                    results: vec![fresh_c],
                    attrs: Vec::new(),
                });
                *idx_slot = fresh_c;
            }
            new_ops.push(op);
        }
        blk.ops = new_ops;
    }
    spec.num_ssa_vals = next_ssa;
    spec
}

/// Collects free lexical variable identifiers referenced across all local AST methods of `lin`
/// (excluding `ivar_slots`, `self_pat`, and method parameters).
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `lin` - [`LinearizedClass`].
/// * `ivar_slots` - Instance-variable slot map.
///
/// # Returns
/// Sorted [`BTreeSet`] of free lexical variable names.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn collect_object_method_free_vars(
    ctx: &LowerCtx<'_>,
    lin: &LinearizedClass,
    ivar_slots: &BTreeMap<String, i64>,
) -> OlangResult<BTreeSet<String>> {
    let mut base_bound: BTreeSet<String> = ivar_slots.keys().cloned().collect();
    if let Some(sp) = lin.self_pat {
        collect_pattern_vars(ctx.ast, sp, &mut base_bound)?;
    }
    let mut free = BTreeSet::new();
    for (_, mparams, mbody) in &lin.methods {
        let mut mb = base_bound.clone();
        scan_params_free_vars(ctx.ast, mparams, &mut mb, &mut free)?;
        scan_expr_free_vars(ctx.ast, *mbody, &mut mb, &mut free)?;
    }
    Ok(free)
}

/// Lifts a single object method `(self_obj, params...) -> body` as a **0-capture** function projecting
/// any captured outer lexical bindings from hidden `self_obj` fields (`cap_base_slot..`).
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `meta` - Tuple `(class_label, method_name, visibility)`.
/// * `self_pat` - Optional `self` [`PatId`].
/// * `layout_env` - Tuple `(ivar_slots, method_free_vars, cap_base_slot)`.
/// * `spec` - `(method_params, method_body)` pair.
///
/// # Returns
/// Tuple `(method_symbol, arity_i64, finished_FunctionSpec)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on body lowering failure.
pub(super) fn lift_zero_cap_object_method(
    ctx: &mut LowerCtx<'_>,
    meta: (&str, &str, SymbolVisibility),
    self_pat: Option<PatId>,
    layout_env: (&BTreeMap<String, i64>, &BTreeSet<String>, i64),
    spec: (&[FuncParam], ExprId),
) -> OlangResult<(String, i64, FunctionSpec)> {
    let (class_label, method_name, vis) = meta;
    let (ivar_slots, method_free_vars, cap_base_slot) = layout_env;
    let (mparams, mbody) = spec;
    let saved = SavedScope::capture(ctx, Some(method_free_vars));
    let val_param_count = mparams.iter().filter(|p| is_runtime_param(p)).count();
    let obj_ty = MlirType::Hloml(HlomlType::Object);
    let mut arg_tys = Vec::with_capacity(val_param_count.saturating_add(1));
    arg_tys.push(obj_ty);
    arg_tys.resize(
        val_param_count.saturating_add(1),
        MlirType::Hloml(HlomlType::Val),
    );

    let ret_ty = ctx.expr_mlir_type(mbody);
    let sym = ctx.fresh_symbol(&format!("cmeth_{class_label}_{method_name}"));
    let mut m_fb = FunctionBuilder::new(&sym, vis, &arg_tys, &[ret_ty]);
    let entry = m_fb.entry_args().to_vec();
    let self_val = entry
        .first()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: obj_ty });

    let mut projected_caps = Vec::with_capacity(saved.captures.len());
    for (idx, (_, outer_v)) in saved.captures.iter().enumerate() {
        let slot_i64 = cap_base_slot.saturating_add(i64::try_from(idx).unwrap_or(0));
        let idx_ssa = m_fb.hloml().const_int(slot_i64);
        projected_caps.push(m_fb.hloml().project_field(self_val, idx_ssa, outer_v.ty));
    }
    saved.enter_sub_fn(ctx, &projected_caps);
    for ivar_key in ivar_slots.keys() {
        ctx.val_env.remove(ivar_key);
    }
    ctx.active_self = Some(ActiveObjectSelf {
        self_obj: self_val,
        ivar_slots: ivar_slots.clone(),
        slot_delta: None,
    });
    let body_span = ctx.ast.get(mbody)?.span;
    if let Some(sp) = self_pat {
        bind_irrefutable_pattern(ctx, &mut m_fb, sp, self_val, body_span)?;
    }
    bind_runtime_func_params(ctx, &mut m_fb, mparams, &entry, 1, body_span)?;

    let out = lower_expr(ctx, &mut m_fb, mbody)?;
    let coerced = m_fb.hloml().coerce_to(out, ret_ty);
    m_fb.func_return(&[coerced]);
    let finished = m_fb.finish();
    let cloned = finished.clone();
    ctx.module_builder.add_function(finished);
    saved.restore(ctx);

    let arity = i64::try_from(val_param_count.saturating_add(1)).unwrap_or(1);
    Ok((sym, arity, cloned))
}

/// Evaluates explicit `applied_args` and forwarded constructor parameters for each external `.ocmx` superclass.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `exts` - [`InheritedExternalClass`] slice.
/// * `forwarded_args` - Forwarded unapplied constructor parameters.
///
/// # Returns
/// Per-external-parent evaluated `!hloml.val` argument vectors.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on argument lowering failure.
pub(super) fn evaluate_external_inherit_args(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    exts: &[InheritedExternalClass],
    forwarded_args: &[SsaVal],
) -> OlangResult<Vec<Vec<SsaVal>>> {
    let mut fwd_cursor = 0_usize;
    let mut out = Vec::with_capacity(exts.len());
    for ext in exts {
        let mut args = Vec::with_capacity(
            ext.applied_args
                .len()
                .saturating_add(ext.forwarded_param_count)
                .max(1),
        );
        for &eid in &ext.applied_args {
            let v = lower_expr(ctx, fb, eid)?;
            args.push(fb.hloml().ensure_val(v));
        }
        for _ in 0..ext.forwarded_param_count {
            let fv = forwarded_args
                .get(fwd_cursor)
                .copied()
                .unwrap_or_else(|| fb.hloml().const_unit());
            fwd_cursor = fwd_cursor.saturating_add(1);
            args.push(fb.hloml().ensure_val(fv));
        }
        if args.is_empty() {
            let u = fb.hloml().const_unit();
            args.push(fb.hloml().ensure_val(u));
        }
        out.push(args);
    }
    Ok(out)
}

/// Evaluates external superclass arguments and emits `hloml.direct_call`s to each `@<Unit>__cprep_*`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `self_obj` - Target `!hloml.object` instance.
/// * `extra_delta` - Optional outer dynamic `slot_delta` `!hloml.int`.
/// * `ext_pair` - Pair `(external_inherits, ext_deltas)`.
/// * `forwarded_args` - Forwarded unapplied constructor parameters.
///
/// # Returns
/// Evaluated per-parent argument vectors reusable by [`emit_external_parent_cinits`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on argument lowering failure.
pub(super) fn emit_external_parent_cpreps(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    self_obj: SsaVal,
    extra_delta: Option<SsaVal>,
    ext_pair: (&[InheritedExternalClass], &[usize]),
    forwarded_args: &[SsaVal],
) -> OlangResult<Vec<Vec<SsaVal>>> {
    let (exts, deltas) = ext_pair;
    let arg_sets = evaluate_external_inherit_args(ctx, fb, exts, forwarded_args)?;
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let obj_v = fb.hloml().ensure_val(self_obj);
    for ((ext, &delta), pargs) in exts.iter().zip(deltas.iter()).zip(arg_sets.iter()) {
        let base_d = fb.hloml().const_int(i64::try_from(delta).unwrap_or(0));
        let eff_d = extra_delta.map_or(base_d, |ed| {
            fb.hloml().int_binop(HlomlIntBinOp::Add, base_d, ed)
        });
        let mut call_args = Vec::with_capacity(pargs.len().saturating_add(2));
        call_args.push(obj_v);
        call_args.push(fb.hloml().ensure_val(eff_d));
        call_args.extend_from_slice(pargs);
        let _ = fb
            .hloml()
            .direct_call(ext.layout.prep_symbol.as_str(), &call_args, val_ty);
    }
    Ok(arg_sets)
}

/// Emits `hloml.direct_call`s to each external superclass `@<Unit>__cinit_*` hook in inheritance order.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `self_obj` - Target `!hloml.object` instance.
/// * `extra_delta` - Optional outer dynamic `slot_delta` `!hloml.int`.
/// * `ext_pair` - Pair `(external_inherits, ext_deltas)`.
/// * `arg_sets` - Pre-evaluated per-parent argument vectors.
pub(super) fn emit_external_parent_cinits(
    fb: &mut FunctionBuilder,
    self_obj: SsaVal,
    extra_delta: Option<SsaVal>,
    ext_pair: (&[InheritedExternalClass], &[usize]),
    arg_sets: &[Vec<SsaVal>],
) {
    let (exts, deltas) = ext_pair;
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let obj_v = fb.hloml().ensure_val(self_obj);
    for ((ext, &delta), pargs) in exts.iter().zip(deltas.iter()).zip(arg_sets.iter()) {
        let Some(init_sym) = &ext.layout.init_symbol else {
            continue;
        };
        let base_d = fb.hloml().const_int(i64::try_from(delta).unwrap_or(0));
        let eff_d = extra_delta.map_or(base_d, |ed| {
            fb.hloml().int_binop(HlomlIntBinOp::Add, base_d, ed)
        });
        let mut call_args = Vec::with_capacity(pargs.len().saturating_add(2));
        call_args.push(obj_v);
        call_args.push(fb.hloml().ensure_val(eff_d));
        call_args.extend_from_slice(pargs);
        let _ = fb
            .hloml()
            .direct_call(init_sym.as_str(), &call_args, val_ty);
    }
}

/// Executes local `initializer` expressions with `self_obj`, `ivar_slots`, and `self_pat` bound.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `self_obj` - Receiver `!hloml.object`.
/// * `slot_delta` - Optional dynamic `slot_delta` `!hloml.int`.
/// * `ivar_slots` - Instance-variable slot map.
/// * `self_pat` - Optional `self` [`PatId`].
/// * `initializers` - Ordered `initializer` [`ExprId`] slice.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on initializer expression lowering failure.
pub(super) fn run_local_object_initializers(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    self_obj: SsaVal,
    slot_delta: Option<SsaVal>,
    ivar_slots: &BTreeMap<String, i64>,
    self_pat: Option<PatId>,
    initializers: &[ExprId],
) -> OlangResult<()> {
    if initializers.is_empty() {
        return Ok(());
    }
    let zero_span = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    let prev_obj = ctx.active_self.take();
    let saved_vals = ctx.val_env.clone();
    for ivar_key in ivar_slots.keys() {
        ctx.val_env.remove(ivar_key);
    }
    ctx.active_self = Some(ActiveObjectSelf {
        self_obj,
        ivar_slots: ivar_slots.clone(),
        slot_delta,
    });
    if let Some(sp) = self_pat {
        bind_irrefutable_pattern(ctx, fb, sp, self_obj, zero_span)?;
    }
    for &init_id in initializers {
        let _ = lower_expr(ctx, fb, init_id)?;
    }
    ctx.val_env = saved_vals;
    ctx.active_self = prev_obj;
    Ok(())
}

/// Computes an object field slot index `!hloml.int` (`const_int(slot) + optional slot_delta`).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `slot` - Base 0-based `Object_tag` field index (`>= 2`).
/// * `slot_delta` - Optional dynamic slot shift `!hloml.int`.
///
/// # Returns
/// Effective `!hloml.int` field index [`SsaVal`].
pub(super) fn ivar_slot_index_ssa(
    fb: &mut FunctionBuilder,
    slot: i64,
    slot_delta: Option<SsaVal>,
) -> SsaVal {
    let base = fb.hloml().const_int(slot);
    slot_delta.map_or(base, |d| fb.hloml().int_binop(HlomlIntBinOp::Add, base, d))
}

/// Lowers standalone `recv#method_name` (`hloml.method_lookup` when expected as a closure, else `hloml.send_method`).
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `recv` - Receiver [`ExprId`].
/// * `method_name` - Public/super method identifier.
/// * `expected_ty` - Expected result [`MlirType`].
///
/// # Returns
/// Method return or method closure [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on receiver lowering failure.
pub fn lower_send_method(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    recv: ExprId,
    method_name: &str,
    expected_ty: MlirType,
) -> OlangResult<SsaVal> {
    if let Expr::Ident(q) = &ctx.ast.get(recv)?.kind.clone()
        && q.module_path.is_none()
        && let Some(self_ctx) = &ctx.active_self
    {
        let recv_name = crate::value_name_str(&q.name);
        if !ctx.val_env.contains_key(&recv_name) {
            let super_key = format!("{recv_name}#{method_name}");
            let tag = fb.hloml().const_int(compute_tag_hash_i64(&super_key));
            if expected_ty == MlirType::Hloml(HlomlType::Closure) {
                return Ok(fb.hloml().method_lookup(self_ctx.self_obj, tag));
            }
            return Ok(fb
                .hloml()
                .send_method(self_ctx.self_obj, tag, &[], expected_ty));
        }
    }
    let recv_val = lower_expr(ctx, fb, recv)?;
    let tag = fb.hloml().const_int(compute_tag_hash_i64(method_name));
    if expected_ty == MlirType::Hloml(HlomlType::Closure) {
        Ok(fb.hloml().method_lookup(recv_val, tag))
    } else {
        Ok(fb.hloml().send_method(recv_val, tag, &[], expected_ty))
    }
}

/// Lowers `new cls` (`Expr::NewInstance`) into a constructor closure or instantiated `!hloml.object`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `cls_path` - Qualified class path.
/// * `expected_ty` - Expected [`MlirType`] (`Closure` vs `Object`).
///
/// # Returns
/// Class constructor closure or instantiated `!hloml.object` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lookup failure.
pub fn lower_new_instance(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    cls_path: &QualIdent<LowerIdent>,
    expected_ty: MlirType,
) -> OlangResult<SsaVal> {
    let cname = cls_path.name.as_str();
    let cl_ty = MlirType::Hloml(HlomlType::Closure);
    let ctor_cl = if let Some(mp) = &cls_path.module_path
        && let Some(mdesc) =
            resolve_mod_path_val(ctx, fb, mp).or_else(|| resolve_external_mod_path_val(ctx, fb, mp))
    {
        let pos = mdesc
            .slot_names
            .iter()
            .position(|s| s == cname)
            .unwrap_or(0);
        let idx = fb.hloml().const_int(i64::try_from(pos).unwrap_or(0));
        fb.hloml().unpack_module(mdesc.ssa, idx, cl_ty)
    } else if let Some(meta) = ctx.classes.get(cname) {
        meta.ctor_val
    } else if let Some(&v) = ctx.val_env.get(cname) {
        fb.hloml().coerce_to(v, cl_ty)
    } else {
        return Ok(fb.hloml().make_object(cname, &[]));
    };

    if expected_ty == cl_ty {
        Ok(ctor_cl)
    } else {
        let u = fb.hloml().const_unit();
        Ok(fb
            .hloml()
            .apply(ctor_cl, &[u], MlirType::Hloml(HlomlType::Object)))
    }
}

/// Lowers mutable object instance-variable assignment `ivar_name <- value`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `name` - Instance variable name.
/// * `value` - Assigned [`ExprId`].
///
/// # Returns
/// `!hloml.unit` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on RHS lowering failure.
pub fn lower_set_inst_var(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    name: &str,
    value: ExprId,
) -> OlangResult<SsaVal> {
    let rhs = lower_expr(ctx, fb, value)?;
    let Some(self_ctx) = ctx.active_self.clone() else {
        return Ok(fb.hloml().const_unit());
    };
    let slot = self_ctx.ivar_slots.get(name).copied().unwrap_or(0);
    let idx = ivar_slot_index_ssa(fb, slot, self_ctx.slot_delta);
    Ok(fb.hloml().mutate_field(self_ctx.self_obj, idx, rhs))
}

/// Lowers functional object copy `{< f1 = e1; f2 = e2 >}` via `hloml.clone_object` + `hloml.mutate_field`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `updates` - Updated instance variable pairs.
///
/// # Returns
/// Cloned `!hloml.object` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on expression lowering failure.
pub fn lower_clone_object(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    updates: &[(LowerIdent, ExprId)],
) -> OlangResult<SsaVal> {
    let mut evaluated = Vec::with_capacity(updates.len());
    for (ivar, eid) in updates {
        evaluated.push((ivar.as_str().to_owned(), lower_expr(ctx, fb, *eid)?));
    }
    let Some(obj_ctx) = ctx.active_self.clone() else {
        return Ok(fb.hloml().make_object("cloned", &[]));
    };
    let cloned = fb.hloml().clone_object(obj_ctx.self_obj);
    for (iname, val) in evaluated {
        let slot = obj_ctx.ivar_slots.get(&iname).copied().unwrap_or(0);
        let idx = ivar_slot_index_ssa(fb, slot, obj_ctx.slot_delta);
        let _ = fb.hloml().mutate_field(cloned, idx, val);
    }
    Ok(cloned)
}
