// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Module, functor, `module rec`, OCaml 5.5 modular-explicit, class, and object lowerer.
//!
//! Lowers structures (`hloml.pack_module`), signature ascription slot-thinning coercions
//! (`hloml.unpack_module` + `hloml.pack_module`), applicative and generative functors
//! (`hloml.apply_functor`), `module rec` `CamlinternalMod`-style placeholder initialization,
//! classes with multiple inheritance, immediate objects (`hloml.make_object`), and `{< ... >}`
//! functional object cloning (`hloml.clone_object`).

use std::collections::BTreeMap;

use olang_error::OlangResult;
use olang_mlir::builder::{FunctionBuilder, HlomlType, MlirType, SsaVal, SymbolVisibility};
use olang_sema::types::ModuleCoercion;
use olang_syntax::ast::{
    AttrPayload, ClassDecl, ClassExpr, ClassField, Expr, FuncParam, FunctorParam, LocalDeclItem,
    ModExpr, ModPath, ModuleBinding, ObjectBody, QualIdent, RecModuleBinding, StructItem,
};
use olang_types::{
    compiler::{ClassExprId, ExprId, LowerIdent, ModExprId, PatId, StructItemId},
    span::{ByteOffset, SourceSpan},
};

use crate::{
    LowerCtx,
    closure_lower::{SavedScope, bind_runtime_func_params, lower_let_group},
    compute_tag_hash_i64, lower_expr,
    pattern_compile::bind_irrefutable_pattern,
    register_exception_meta, register_external_meta, register_type_decls_meta,
    register_type_ext_meta,
};

/// Runtime representation of a lowered OCaml module or functor in `hloml`.
#[derive(Clone, Debug)]
pub struct ModValDesc {
    /// `!hloml.module` SSA value.
    pub ssa: SsaVal,
    /// Ordered dynamic value/exception/class/submodule slot names (`0..N`).
    pub slot_names: Vec<String>,
    /// Nested submodule descriptors (`SubName -> ModValDesc`).
    pub sub_modules: BTreeMap<String, Self>,
}

/// Elaborated class metadata supporting `new cls`, multiple `inherit`, and `{< ... >}` cloning.
#[derive(Clone, Debug)]
pub struct ClassDesc {
    /// Class constructor `!hloml.closure`.
    pub ctor_val: SsaVal,
    /// Linearized `(name, default_expr)` ivar initializers for subclasses.
    pub ivar_inits: Vec<(String, Option<ExprId>)>,
    /// Linearized `(method_name, params, body_expr)` definitions for subclasses.
    pub methods: Vec<(String, Vec<FuncParam>, ExprId)>,
    /// Ordered `initializer expr` hooks inherited by subclasses.
    pub initializers: Vec<ExprId>,
}

/// Active object `self` handle and instance-variable slot offsets inside methods and `initializer`s.
#[derive(Clone, Debug)]
pub struct ActiveObjectSelf {
    /// Receiver `!hloml.object` SSA value.
    pub self_obj: SsaVal,
    /// Linearized instance variable 0-based field slots (`ivar_name -> slot`).
    pub ivar_slots: BTreeMap<String, i64>,
}

/// Accumulator populated while linearizing a `ClassExpr` or `ObjectBody`.
#[derive(Default)]
struct LinearizedClass {
    /// Collected constructor value parameters.
    params: Vec<FuncParam>,
    /// Optional `object (self)` binder pattern.
    self_pat: Option<PatId>,
    /// Linearized `(ivar_name, init_expr)` list.
    ivar_inits: Vec<(String, Option<ExprId>)>,
    /// Linearized `(method_name, params, body_expr)` list.
    methods: Vec<(String, Vec<FuncParam>, ExprId)>,
    /// Ordered `initializer` hook expressions.
    initializers: Vec<ExprId>,
}

/// Checks whether a [`FuncParam`] contributes a runtime SSA argument (all except `(type a)`).
///
/// # Arguments
/// * `param` - Formal [`FuncParam`].
///
/// # Returns
/// `true` iff `param` is `Val` or `Module`.
const fn is_runtime_param(param: &FuncParam) -> bool {
    match param {
        FuncParam::Val { .. } | FuncParam::Module { .. } => true,
        FuncParam::NewType(_) => false,
    }
}

/// Registers an unpacked first-class or functor parameter module in `ctx.val_env` and `ctx.mod_env`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `mod_name` - Uppercase module identifier.
/// * `mod_ssa` - `!hloml.module` [`SsaVal`].
pub fn bind_unpacked_module(ctx: &mut LowerCtx<'_>, mod_name: &str, mod_ssa: SsaVal) {
    ctx.val_env.insert(mod_name.to_owned(), mod_ssa);
    ctx.mod_env.insert(
        mod_name.to_owned(),
        ModValDesc {
            ssa: mod_ssa,
            slot_names: Vec::new(),
            sub_modules: BTreeMap::new(),
        },
    );
}

/// Applies a [`ModuleCoercion`] witness by unpacking surviving slots in target signature order and re-packing.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `source_mod` - Unsealed `!hloml.module` [`SsaVal`].
/// * `coercion` - [`ModuleCoercion`] slot permutation/thinning map.
///
/// # Returns
/// Sealed `!hloml.module` [`SsaVal`].
pub fn apply_module_coercion(
    fb: &mut FunctionBuilder,
    source_mod: SsaVal,
    coercion: &ModuleCoercion,
) -> SsaVal {
    let mut thinned = Vec::with_capacity(coercion.exported_to_source_slots.len());
    for &src_idx in &coercion.exported_to_source_slots {
        let slot_i = fb.hloml().const_int(i64::try_from(src_idx).unwrap_or(0));
        let comp = fb
            .hloml()
            .unpack_module(source_mod, slot_i, MlirType::Hloml(HlomlType::Val));
        thinned.push(comp);
    }
    fb.hloml().pack_module(&thinned)
}

/// Lowers a sequence of [`StructItemId`]s into `fb` and packs exported dynamic slots into a [`ModValDesc`].
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `items` - Slice of [`StructItemId`]s.
///
/// # Returns
/// Pair `(ModValDesc, slot_vals)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on item lowering failure.
pub fn lower_struct_items_into_slots(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    items: &[StructItemId],
) -> OlangResult<(ModValDesc, Vec<SsaVal>)> {
    let mut slot_vals: Vec<SsaVal> = Vec::new();
    let mut slot_names: Vec<String> = Vec::new();
    let mut sub_modules: BTreeMap<String, ModValDesc> = BTreeMap::new();

    for &item_id in items {
        lower_single_struct_item(
            ctx,
            fb,
            item_id,
            &mut slot_vals,
            &mut slot_names,
            &mut sub_modules,
        )?;
    }

    let raw_mod = fb.hloml().pack_module(&slot_vals);
    Ok((
        ModValDesc {
            ssa: raw_mod,
            slot_names,
            sub_modules,
        },
        slot_vals,
    ))
}

/// Appends or overwrites a named module slot in `(slot_vals, slot_names)`.
///
/// # Arguments
/// * `slot_vals` - Dynamic slot values.
/// * `slot_names` - Corresponding slot names.
/// * `name` - Exported identifier.
/// * `val` - Exported [`SsaVal`].
fn push_module_slot(
    slot_vals: &mut Vec<SsaVal>,
    slot_names: &mut Vec<String>,
    name: String,
    val: SsaVal,
) {
    slot_vals.push(val);
    slot_names.push(name);
}

/// Lowers one [`StructItemId`] and appends its dynamic slots into `slot_vals` / `slot_names` / `sub_modules`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `item_id` - Surface [`StructItemId`].
/// * `slot_vals` - Dynamic slot value accumulator.
/// * `slot_names` - Dynamic slot name accumulator.
/// * `sub_modules` - Submodule descriptor accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on item lowering failure.
fn lower_single_struct_item(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    item_id: StructItemId,
    slot_vals: &mut Vec<SsaVal>,
    slot_names: &mut Vec<String>,
    sub_modules: &mut BTreeMap<String, ModValDesc>,
) -> OlangResult<()> {
    let node = ctx.ast.get(item_id)?.clone();
    match node.kind {
        StructItem::Eval(expr_id) => {
            let _ = lower_expr(ctx, fb, expr_id)?;
        }
        StructItem::Value { rec_flag, bindings } => {
            let names = lower_let_group(ctx, fb, rec_flag, &bindings)?;
            let unit_fallback = fb.hloml().const_unit();
            for name in names {
                let v = ctx.val_env.get(&name).copied().unwrap_or(unit_fallback);
                push_module_slot(slot_vals, slot_names, name, v);
            }
        }
        StructItem::External(ext) => {
            let (name, cl) = register_external_meta(ctx, fb, &ext);
            push_module_slot(slot_vals, slot_names, name, cl);
        }
        StructItem::Type { decls, .. } => register_type_decls_meta(ctx, &decls),
        StructItem::TypeExt(ext) => register_type_ext_meta(ctx, &ext),
        StructItem::Exception(exn) => {
            let exn_token = register_exception_meta(ctx, fb, &exn);
            push_module_slot(
                slot_vals,
                slot_names,
                exn.name.as_str().to_owned(),
                exn_token,
            );
        }
        StructItem::Module(mb) => {
            if let Some((mname, mval)) = lower_module_binding_full(ctx, fb, &mb)? {
                push_module_slot(slot_vals, slot_names, mname.clone(), mval.ssa);
                sub_modules.insert(mname, mval);
            }
        }
        StructItem::RecModule(rec_list) => {
            lower_rec_modules(ctx, fb, &rec_list, slot_vals, slot_names, sub_modules)?;
        }
        StructItem::ModuleType { .. } | StructItem::ClassType(_) | StructItem::FloatingAttr(_) => {}
        StructItem::Open { expr, .. } => {
            let mval = lower_mod_expr(ctx, fb, expr)?;
            open_module_val_into_env(ctx, fb, &mval);
        }
        StructItem::Include(expr) => {
            let mval = lower_mod_expr(ctx, fb, expr)?;
            open_module_val_into_env(ctx, fb, &mval);
            for (idx, k) in mval.slot_names.iter().enumerate() {
                let s = fb.hloml().const_int(i64::try_from(idx).unwrap_or(0));
                let v = fb
                    .hloml()
                    .unpack_module(mval.ssa, s, MlirType::Hloml(HlomlType::Val));
                push_module_slot(slot_vals, slot_names, k.clone(), v);
            }
            for (sub_k, sub_v) in &mval.sub_modules {
                sub_modules.insert(sub_k.clone(), sub_v.clone());
            }
        }
        StructItem::Class(cdecls) => {
            for cdecl in &cdecls {
                let (cname, ctor_val) = register_class_decl_meta(ctx, fb, cdecl)?;
                push_module_slot(slot_vals, slot_names, cname, ctor_val);
            }
        }
        StructItem::Extension { payload, .. } => {
            if let AttrPayload::Expr(e) = payload {
                let _ = lower_expr(ctx, fb, e)?;
            }
        }
    }
    Ok(())
}

/// Lowers OCaml 5.5 generalized local `let <item> in body` declarations.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `item` - Local [`LocalDeclItem`].
/// * `body` - Scoped body [`ExprId`].
///
/// # Returns
/// Evaluated body [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on declaration or body lowering failure.
pub fn lower_let_local_item(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    item: &LocalDeclItem,
    body: ExprId,
) -> OlangResult<SsaVal> {
    let saved_vals = ctx.val_env.clone();
    let saved_mods = ctx.mod_env.clone();
    let saved_classes = ctx.classes.clone();
    let saved_ctors = ctx.ctors.clone();
    let saved_fields = ctx.fields.clone();

    match item {
        LocalDeclItem::Type { decls, .. } => register_type_decls_meta(ctx, decls),
        LocalDeclItem::Module(mb) => {
            let _ = lower_module_binding_full(ctx, fb, mb)?;
        }
        LocalDeclItem::ModuleType { .. } | LocalDeclItem::ClassType(_) => {}
        LocalDeclItem::Class(cdecls) => {
            for cdecl in cdecls {
                let _ = register_class_decl_meta(ctx, fb, cdecl)?;
            }
        }
        LocalDeclItem::Exception(exn) => {
            let _ = register_exception_meta(ctx, fb, exn);
        }
        LocalDeclItem::Open { expr, .. } => {
            let mval = lower_mod_expr(ctx, fb, *expr)?;
            open_module_val_into_env(ctx, fb, &mval);
        }
    }

    let out = lower_expr(ctx, fb, body)?;
    ctx.val_env = saved_vals;
    ctx.mod_env = saved_mods;
    ctx.classes = saved_classes;
    ctx.ctors = saved_ctors;
    ctx.fields = saved_fields;
    Ok(out)
}

/// Lowers a [`ModuleBinding`] (`module M (X : S) = body`) and registers `M` in `ctx.mod_env` + `ctx.val_env`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `mb` - Surface [`ModuleBinding`].
///
/// # Returns
/// Optional `(module_name, ModValDesc)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on body lowering failure.
fn lower_module_binding_full(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    mb: &ModuleBinding,
) -> OlangResult<Option<(String, ModValDesc)>> {
    let mval = lower_functor_params_chain(ctx, fb, &mb.params, mb.expr)?;
    if let Some(name) = &mb.name {
        let key = name.as_str().to_owned();
        ctx.val_env.insert(key.clone(), mval.ssa);
        ctx.mod_env.insert(key.clone(), mval.clone());
        Ok(Some((key, mval)))
    } else {
        Ok(None)
    }
}

/// Wraps `body_mod_id` inside zero or more shorthand functor parameters `(P1) ... (PN)`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `params` - Formal [`FunctorParam`] slice.
/// * `body_mod_id` - Body [`ModExprId`].
///
/// # Returns
/// Lowered [`ModValDesc`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on body lowering failure.
fn lower_functor_params_chain(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    params: &[FunctorParam],
    body_mod_id: ModExprId,
) -> OlangResult<ModValDesc> {
    let Some((first, rest)) = params.split_first() else {
        return lower_mod_expr(ctx, fb, body_mod_id);
    };
    lift_functor_abstraction(ctx, fb, first, rest, body_mod_id)
}

/// Lifts a functor `(X : S) -> body` or `() -> body` into a function accepting `!hloml.module` and returning `!hloml.module`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Enclosing [`FunctionBuilder`].
/// * `param` - Leading [`FunctorParam`].
/// * `rest_params` - Remaining [`FunctorParam`]s.
/// * `body_mod_id` - Innermost [`ModExprId`].
///
/// # Returns
/// Packed functor [`ModValDesc`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on body lowering failure.
fn lift_functor_abstraction(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    param: &FunctorParam,
    rest_params: &[FunctorParam],
    body_mod_id: ModExprId,
) -> OlangResult<ModValDesc> {
    let saved = SavedScope::capture(ctx, None);
    let outer_caps = saved.outer_capture_vals();
    let mod_ty = MlirType::Hloml(HlomlType::Module);
    let mut arg_tys: Vec<MlirType> = outer_caps.iter().map(|v| v.ty).collect();
    arg_tys.push(mod_ty);

    let sym = ctx.fresh_symbol("functor");
    let mut sub_fb = FunctionBuilder::new(&sym, SymbolVisibility::Private, &arg_tys, &[mod_ty]);
    let entry = sub_fb.entry_args().to_vec();
    saved.enter_sub_fn(ctx, &entry);
    let arg_mod_ssa = entry
        .last()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: mod_ty });
    if let FunctorParam::Named {
        name: Some(pname), ..
    } = param
    {
        bind_unpacked_module(ctx, pname.as_str(), arg_mod_ssa);
    }

    let body_mv = lower_functor_params_chain(ctx, &mut sub_fb, rest_params, body_mod_id)?;
    sub_fb.func_return(&[body_mv.ssa]);
    ctx.module_builder.add_function(sub_fb.finish());
    saved.restore(ctx);

    let fn_cl = fb.hloml().make_closure(&sym, 1, &outer_caps);
    let functor_mod = fb.hloml().pack_module(&[fn_cl]);
    Ok(ModValDesc {
        ssa: functor_mod,
        slot_names: body_mv.slot_names,
        sub_modules: body_mv.sub_modules,
    })
}

/// Lowers a surface [`ModExprId`] (`Path`, `Struct`, `Functor`, `Apply`, `Constraint`, `Unpack`) to a [`ModValDesc`].
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `mod_expr_id` - Surface [`ModExprId`].
///
/// # Returns
/// Lowered [`ModValDesc`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lowering failure.
pub fn lower_mod_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    mod_expr_id: ModExprId,
) -> OlangResult<ModValDesc> {
    match ctx.ast.get(mod_expr_id)?.kind.clone() {
        ModExpr::Path(mp) => Ok(
            resolve_mod_path_val(ctx, fb, &mp).unwrap_or_else(|| ModValDesc {
                ssa: fb.hloml().pack_module(&[]),
                slot_names: Vec::new(),
                sub_modules: BTreeMap::new(),
            }),
        ),
        ModExpr::Struct(items) => {
            let saved_vals = ctx.val_env.clone();
            let saved_mods = ctx.mod_env.clone();
            let (mv, _) = lower_struct_items_into_slots(ctx, fb, &items)?;
            ctx.val_env = saved_vals;
            ctx.mod_env = saved_mods;
            Ok(mv)
        }
        ModExpr::Functor { param, body } => lift_functor_abstraction(ctx, fb, &param, &[], body),
        ModExpr::Apply { functor, arg } => {
            let f_mv = lower_mod_expr(ctx, fb, functor)?;
            let a_ssa = match arg {
                Some(arg_id) => lower_mod_expr(ctx, fb, arg_id)?.ssa,
                None => fb.hloml().pack_module(&[]),
            };
            let applied = fb.hloml().apply_functor(f_mv.ssa, a_ssa);
            Ok(ModValDesc {
                ssa: applied,
                slot_names: f_mv.slot_names,
                sub_modules: f_mv.sub_modules,
            })
        }
        ModExpr::Constraint { expr, .. } => lower_mod_expr(ctx, fb, expr),
        ModExpr::Unpack { expr, .. } => {
            let raw = lower_expr(ctx, fb, expr)?;
            let ssa = fb
                .hloml()
                .coerce_to(raw, MlirType::Hloml(HlomlType::Module));
            Ok(ModValDesc {
                ssa,
                slot_names: Vec::new(),
                sub_modules: BTreeMap::new(),
            })
        }
    }
}

/// Resolves a [`ModPath`] (`M`, `M.N`, `F(A)`) when rooted in a local or functor-bound module.
///
/// Returns `None` for external stdlib module prefixes (`List`, `Array`, `Effect`) so builtin intrinsics handle them.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `mp` - Surface [`ModPath`].
///
/// # Returns
/// `Some(ModValDesc)` if locally bound, else `None`.
pub fn resolve_mod_path_val(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    mp: &ModPath,
) -> Option<ModValDesc> {
    match mp {
        ModPath::Ident(u) => {
            if let Some(mv) = ctx.mod_env.get(u.as_str()).cloned() {
                return Some(mv);
            }
            if let Some(&v) = ctx.val_env.get(u.as_str()) {
                return Some(ModValDesc {
                    ssa: fb.hloml().coerce_to(v, MlirType::Hloml(HlomlType::Module)),
                    slot_names: Vec::new(),
                    sub_modules: BTreeMap::new(),
                });
            }
            None
        }
        ModPath::Dot(base, sub) => {
            let parent = resolve_mod_path_val(ctx, fb, base)?;
            let slot = parent
                .slot_names
                .iter()
                .position(|s| s == sub.as_str())
                .unwrap_or(0);
            let s_val = fb.hloml().const_int(i64::try_from(slot).unwrap_or(0));
            let unpacked =
                fb.hloml()
                    .unpack_module(parent.ssa, s_val, MlirType::Hloml(HlomlType::Module));
            if let Some(mut sub_mv) = parent.sub_modules.get(sub.as_str()).cloned() {
                sub_mv.ssa = unpacked;
                return Some(sub_mv);
            }
            Some(ModValDesc {
                ssa: unpacked,
                slot_names: Vec::new(),
                sub_modules: BTreeMap::new(),
            })
        }
        ModPath::Apply(f_path, a_path) => {
            let f_mv = resolve_mod_path_val(ctx, fb, f_path)?;
            let a_ssa = match resolve_mod_path_val(ctx, fb, a_path) {
                Some(amv) => amv.ssa,
                None => fb.hloml().pack_module(&[]),
            };
            let res = fb.hloml().apply_functor(f_mv.ssa, a_ssa);
            Some(ModValDesc {
                ssa: res,
                slot_names: f_mv.slot_names,
                sub_modules: f_mv.sub_modules,
            })
        }
    }
}

/// Opens all dynamically known slots and submodules of `mval` into `ctx.val_env` and `ctx.mod_env`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `mval` - Opened [`ModValDesc`].
pub fn open_module_val_into_env(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    mval: &ModValDesc,
) {
    for (slot, name) in mval.slot_names.iter().enumerate() {
        let s_val = fb.hloml().const_int(i64::try_from(slot).unwrap_or(0));
        let unpacked = fb
            .hloml()
            .unpack_module(mval.ssa, s_val, MlirType::Hloml(HlomlType::Val));
        ctx.val_env.insert(name.clone(), unpacked);
    }
    for (sub_name, sub_mv) in &mval.sub_modules {
        let slot = mval
            .slot_names
            .iter()
            .position(|s| s == sub_name)
            .unwrap_or(0);
        let s_val = fb.hloml().const_int(i64::try_from(slot).unwrap_or(0));
        let unpacked =
            fb.hloml()
                .unpack_module(mval.ssa, s_val, MlirType::Hloml(HlomlType::Module));
        let mut updated = sub_mv.clone();
        updated.ssa = unpacked;
        ctx.mod_env.insert(sub_name.clone(), updated);
    }
}

/// Lowers `module rec A : SA = EA and B : SB = EB` (`CamlinternalMod.init_mod` / `update_mod` pattern).
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `rec_list` - [`RecModuleBinding`] slice.
/// * `slot_vals` - Dynamic slot value accumulator.
/// * `slot_names` - Dynamic slot name accumulator.
/// * `sub_modules` - Submodule descriptor accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on module body lowering failure.
fn lower_rec_modules(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    rec_list: &[RecModuleBinding],
    slot_vals: &mut Vec<SsaVal>,
    slot_names: &mut Vec<String>,
    sub_modules: &mut BTreeMap<String, ModValDesc>,
) -> OlangResult<()> {
    let mut placeholders = Vec::with_capacity(rec_list.len());
    let dummy_cl = fb.hloml().const_unit();
    for rb in rec_list {
        let mname = rb.name.as_str().to_owned();
        let dummy_slots = vec![dummy_cl; 8];
        let ph_mod = fb.hloml().pack_module(&dummy_slots);
        bind_unpacked_module(ctx, &mname, ph_mod);
        placeholders.push((mname, ph_mod, rb.expr));
    }

    for (mname, ph_mod, expr_id) in placeholders {
        let evaluated = lower_mod_expr(ctx, fb, expr_id)?;
        let count = evaluated.slot_names.len().clamp(1, 8);
        for pos in 0..count {
            let idx = fb.hloml().const_int(i64::try_from(pos).unwrap_or(0));
            let val = fb
                .hloml()
                .unpack_module(evaluated.ssa, idx, MlirType::Hloml(HlomlType::Val));
            let _ = fb.hloml().mutate_field(ph_mod, idx, val);
        }
        let finalized = ModValDesc {
            ssa: ph_mod,
            slot_names: evaluated.slot_names,
            sub_modules: evaluated.sub_modules,
        };
        ctx.mod_env.insert(mname.clone(), finalized.clone());
        push_module_slot(slot_vals, slot_names, mname.clone(), ph_mod);
        sub_modules.insert(mname, finalized);
    }
    Ok(())
}

/// Elaborates and compiles a `class` declaration (including `inherit` linearization) into a constructor closure.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `cdecl` - Surface [`ClassDecl`].
///
/// # Returns
/// Pair `(class_name, constructor_closure_ssa)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on method/initializer lowering failure.
pub fn register_class_decl_meta(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    cdecl: &ClassDecl,
) -> OlangResult<(String, SsaVal)> {
    let mut lin = LinearizedClass {
        params: cdecl.term_params.clone(),
        ..LinearizedClass::default()
    };
    linearize_class_expr(ctx, cdecl.body, &mut lin)?;

    let cname = cdecl.name.as_str().to_owned();
    let ctor_sym = ctx.fresh_symbol(&format!("class_{cname}"));
    let runtime_arity = lin.params.iter().filter(|p| is_runtime_param(p)).count();
    let param_tys = if runtime_arity == 0 {
        vec![MlirType::Hloml(HlomlType::Unit)]
    } else {
        vec![MlirType::Hloml(HlomlType::Val); runtime_arity]
    };

    let saved = SavedScope::capture(ctx, None);
    let outer_caps = saved.outer_capture_vals();
    let mut full_arg_tys: Vec<MlirType> = outer_caps.iter().map(|v| v.ty).collect();
    full_arg_tys.extend_from_slice(&param_tys);

    let mut ctor_fb = FunctionBuilder::new(
        &ctor_sym,
        SymbolVisibility::Private,
        &full_arg_tys,
        &[MlirType::Hloml(HlomlType::Object)],
    );
    let entry = ctor_fb.entry_args().to_vec();
    saved.enter_sub_fn(ctx, &entry);
    bind_runtime_func_params(
        ctx,
        &mut ctor_fb,
        &lin.params,
        &entry,
        outer_caps.len(),
        cdecl.span,
    )?;

    let obj_val = instantiate_linearized_object(ctx, &mut ctor_fb, &cname, &lin)?;
    ctor_fb.func_return(&[obj_val]);
    ctx.module_builder.add_function(ctor_fb.finish());
    saved.restore(ctx);

    let eff_arity = i64::try_from(runtime_arity.max(1)).unwrap_or(1);
    let ctor_cl = fb.hloml().make_closure(&ctor_sym, eff_arity, &outer_caps);
    ctx.classes.insert(
        cname.clone(),
        ClassDesc {
            ctor_val: ctor_cl,
            ivar_inits: lin.ivar_inits,
            methods: lin.methods,
            initializers: lin.initializers,
        },
    );
    ctx.val_env.insert(cname.clone(), ctor_cl);
    Ok((cname, ctor_cl))
}

/// Linearizes `ClassExpr` (`Fun`, `Structure`, `Inherit` diamond superclasses, `Let`, `Apply`, `Constraint`).
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `ce_id` - Surface [`ClassExprId`].
/// * `lin` - Mutable [`LinearizedClass`] accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn linearize_class_expr(
    ctx: &LowerCtx<'_>,
    ce_id: ClassExprId,
    lin: &mut LinearizedClass,
) -> OlangResult<()> {
    match ctx.ast.get(ce_id)?.kind.clone() {
        ClassExpr::Fun { param, body } => {
            lin.params.push(param);
            linearize_class_expr(ctx, body, lin)
        }
        ClassExpr::Constraint { class_expr, .. }
        | ClassExpr::Apply { class_expr, .. }
        | ClassExpr::Let {
            body: class_expr, ..
        } => linearize_class_expr(ctx, class_expr, lin),
        ClassExpr::Path { path, .. } => {
            if let Some(parent) = ctx.classes.get(path.name.as_str()).cloned() {
                merge_inherited_members(&parent, lin);
            }
            Ok(())
        }
        ClassExpr::Structure(obody) => {
            if obody.self_pat.is_some() {
                lin.self_pat = obody.self_pat;
            }
            linearize_object_fields(ctx, &obody.fields, lin)
        }
    }
}

/// Merges superclass ivars, methods, and initializers into `lin`.
///
/// # Arguments
/// * `parent` - Superclass [`ClassDesc`].
/// * `lin` - Subclass [`LinearizedClass`] accumulator.
fn merge_inherited_members(parent: &ClassDesc, lin: &mut LinearizedClass) {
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
fn linearize_object_fields(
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
                let temp_desc = ClassDesc {
                    ctor_val: SsaVal {
                        id: 0,
                        ty: MlirType::Hloml(HlomlType::Closure),
                    },
                    ivar_inits: parent_lin.ivar_inits,
                    methods: parent_lin.methods.clone(),
                    initializers: parent_lin.initializers,
                };
                merge_inherited_members(&temp_desc, lin);
                if let Some(super_id) = alias {
                    for (mname, mparams, mbody) in parent_lin.methods {
                        lin.methods.push((
                            format!("{}#{mname}", super_id.as_str()),
                            mparams,
                            mbody,
                        ));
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
            ClassField::Constraint(_, _) => {}
        }
    }
    Ok(())
}

/// Lowers an immediate `object (self) ... end` expression into `hloml.make_object`.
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
    instantiate_linearized_object(ctx, fb, "imm_obj", &lin)
}

/// Allocates method closures + ivar slots, constructs `!hloml.object`, binds `self`, and runs `initializers`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `class_label` - Diagnostic class label.
/// * `lin` - [`LinearizedClass`] layout.
///
/// # Returns
/// Instantiated `!hloml.object` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on method/initializer lowering failure.
fn instantiate_linearized_object(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    class_label: &str,
    lin: &LinearizedClass,
) -> OlangResult<SsaVal> {
    let method_count = lin.methods.len();
    let mut ivar_slots = BTreeMap::new();
    for (idx, (iname, _)) in lin.ivar_inits.iter().enumerate() {
        let raw_slot = method_count.saturating_add(idx);
        ivar_slots.insert(iname.clone(), i64::try_from(raw_slot).unwrap_or(0));
    }

    let mut obj_fields = Vec::with_capacity(method_count.saturating_add(lin.ivar_inits.len()));
    for (mname, mparams, mbody) in &lin.methods {
        let mcl = lift_object_method_closure(
            ctx,
            fb,
            class_label,
            mname,
            lin.self_pat,
            &ivar_slots,
            (mparams, *mbody),
        )?;
        obj_fields.push(mcl);
    }

    for (_, init_opt) in &lin.ivar_inits {
        let v = match init_opt {
            Some(eid) => lower_expr(ctx, fb, *eid)?,
            None => fb.hloml().const_unit(),
        };
        obj_fields.push(v);
    }

    let obj_val = fb.hloml().make_object(class_label, &obj_fields);
    if !lin.initializers.is_empty() {
        let prev_obj = ctx.active_self.take();
        let saved_vals = ctx.val_env.clone();
        ctx.active_self = Some(ActiveObjectSelf {
            self_obj: obj_val,
            ivar_slots,
        });
        if let Some(sp) = lin.self_pat {
            let zero_span = SourceSpan::from_ordered(ByteOffset::new(0), 0);
            bind_irrefutable_pattern(ctx, fb, sp, obj_val, zero_span)?;
        }
        for &init_id in &lin.initializers {
            let _ = lower_expr(ctx, fb, init_id)?;
        }
        ctx.val_env = saved_vals;
        ctx.active_self = prev_obj;
    }
    Ok(obj_val)
}

/// Lifts a single object method `(self, params...) -> body` into a `!hloml.closure`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Enclosing [`FunctionBuilder`].
/// * `class_label` - Owning class label.
/// * `method_name` - Method name.
/// * `self_pat` - Optional `self` [`PatId`].
/// * `ivar_slots` - Instance-variable slot map.
/// * `spec` - `(method_params, method_body)` pair.
///
/// # Returns
/// Method `!hloml.closure` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on body lowering failure.
fn lift_object_method_closure(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    class_label: &str,
    method_name: &str,
    self_pat: Option<PatId>,
    ivar_slots: &BTreeMap<String, i64>,
    spec: (&[FuncParam], ExprId),
) -> OlangResult<SsaVal> {
    let (mparams, mbody) = spec;
    let saved = SavedScope::capture(ctx, None);
    let outer_caps = saved.outer_capture_vals();
    let val_param_count = mparams.iter().filter(|p| is_runtime_param(p)).count();
    let obj_ty = MlirType::Hloml(HlomlType::Object);
    let mut arg_tys: Vec<MlirType> = outer_caps.iter().map(|v| v.ty).collect();
    arg_tys.push(obj_ty);
    for _ in 0..val_param_count {
        arg_tys.push(MlirType::Hloml(HlomlType::Val));
    }

    let ret_ty = ctx.expr_mlir_type(mbody);
    let sym = ctx.fresh_symbol(&format!("meth_{class_label}_{method_name}"));
    let mut m_fb = FunctionBuilder::new(&sym, SymbolVisibility::Private, &arg_tys, &[ret_ty]);
    let entry = m_fb.entry_args().to_vec();
    saved.enter_sub_fn(ctx, &entry);

    let self_idx = outer_caps.len();
    let self_val = entry
        .get(self_idx)
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: obj_ty });
    ctx.active_self = Some(ActiveObjectSelf {
        self_obj: self_val,
        ivar_slots: ivar_slots.clone(),
    });
    let body_span = ctx.ast.get(mbody)?.span;
    if let Some(sp) = self_pat {
        bind_irrefutable_pattern(ctx, &mut m_fb, sp, self_val, body_span)?;
    }
    bind_runtime_func_params(
        ctx,
        &mut m_fb,
        mparams,
        &entry,
        self_idx.saturating_add(1),
        body_span,
    )?;

    let out = lower_expr(ctx, &mut m_fb, mbody)?;
    let coerced = m_fb.hloml().coerce_to(out, ret_ty);
    m_fb.func_return(&[coerced]);
    ctx.module_builder.add_function(m_fb.finish());
    saved.restore(ctx);

    let arity = i64::try_from(val_param_count.saturating_add(1)).unwrap_or(1);
    Ok(fb.hloml().make_closure(&sym, arity, &outer_caps))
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
        let super_key = format!("{recv_name}#{method_name}");
        let tag = fb.hloml().const_int(compute_tag_hash_i64(&super_key));
        if expected_ty == MlirType::Hloml(HlomlType::Closure) {
            return Ok(fb.hloml().method_lookup(self_ctx.self_obj, tag));
        }
        if !ctx.val_env.contains_key(&recv_name) {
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
        && let Some(mdesc) = resolve_mod_path_val(ctx, fb, mp)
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
    let idx = fb.hloml().const_int(slot);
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
        let idx = fb.hloml().const_int(slot);
        let _ = fb.hloml().mutate_field(cloned, idx, val);
    }
    Ok(cloned)
}
