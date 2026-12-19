// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Module, functor, `module rec`, OCaml 5.5 modular-explicit, class, and object lowerer.
//!
//! Lowers structures (`hloml.pack_module`), signature ascription slot-thinning coercions
//! (`hloml.unpack_module` + `hloml.pack_module`), applicative and generative functors
//! (`hloml.apply_functor`), `module rec` `CamlinternalMod`-style placeholder initialization,
//! classes with multiple inheritance, immediate objects (`hloml.make_object`), and `{< ... >}`
//! functional object cloning (`hloml.clone_object`).

use std::collections::{BTreeMap, BTreeSet};

use olang_codegen::{ExactArity, OcmxClassLayout, OcmxClassMethod, UncurriedSymbolName};
use olang_error::OlangResult;
use olang_mlir::builder::{
    AttrFlag, BuiltinScalarType, FunctionBuilder, FunctionSpec, HlomlIntBinOp, HlomlType, MlirAttr,
    MlirType, OpKind, SsaVal, SymbolVisibility,
};
use olang_sema::types::{DynamicSlot, ModuleCoercion, SemSig};
use olang_syntax::ast::{
    AttrPayload, ClassDecl, ClassExpr, ClassField, Expr, FuncParam, FunctorParam, LocalDeclItem,
    ModExpr, ModPath, ModType, ModuleBinding, ObjectBody, QualIdent, RecModuleBinding, SigItem,
    StructItem,
};
use olang_types::{
    compiler::{ClassExprId, ExprId, LowerIdent, ModExprId, ModTypeId, PatId, StructItemId},
    paths::NonEmptyText,
    span::{ByteOffset, SourceSpan},
};

use crate::{
    LowerCtx,
    closure_lower::{
        SavedScope, bind_runtime_func_params, lower_let_group, scan_expr_free_vars,
        scan_params_free_vars,
    },
    compute_tag_hash_i64, lower_expr,
    ocmx_lower::{DirectEntryEligibility, TopLevelCapExportFn, ZeroCapFn},
    pattern_compile::{bind_irrefutable_pattern, collect_pattern_vars},
    register_exception_meta, register_external_meta, register_type_decls_meta,
    register_type_ext_meta_with_stamps, sanitize_symbol,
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

/// Cross-module `.ocmx` superclass inheritance step inside [`ClassDesc`] and `LinearizedClass`.
#[derive(Clone, Debug)]
pub struct InheritedExternalClass {
    /// Imported `.ocmx` class field, capture, method, and initializer layout.
    pub layout: OcmxClassLayout,
    /// Explicit constructor argument [`ExprId`]s supplied via `ClassExpr::Apply`.
    pub applied_args: Vec<ExprId>,
    /// Number of remaining unapplied superclass parameters forwarded from the subclass constructor.
    pub forwarded_param_count: usize,
    /// Optional `inherit ... as super` alias prefix.
    pub alias: Option<String>,
}

/// Elaborated class metadata supporting `new cls`, multiple `inherit`, and `{< ... >}` cloning.
#[derive(Clone, Debug)]
pub struct ClassDesc {
    /// Class constructor `!hloml.closure`.
    pub ctor_val: SsaVal,
    /// Optional `object (self)` binder pattern inherited by subclasses.
    pub self_pat: Option<PatId>,
    /// Declared constructor value parameters inherited on `inherit cls args...`.
    pub params: Vec<FuncParam>,
    /// Inherited `(pat, expr)` bindings from superclass `inherit` applications or `let ... in object`.
    pub inherited_bindings: Vec<(PatId, ExprId)>,
    /// Transitive cross-module `.ocmx` superclass inheritance steps.
    pub external_inherits: Vec<InheritedExternalClass>,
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
    /// Optional dynamic multi-inheritance slot shift inside `@<Unit>__cinit_*`.
    pub slot_delta: Option<SsaVal>,
}

/// Accumulator populated while linearizing a `ClassExpr` or `ObjectBody`.
#[derive(Default)]
struct LinearizedClass {
    /// Collected constructor value parameters.
    params: Vec<FuncParam>,
    /// Evaluated `(pat, expr)` bindings introduced by `ClassExpr::Apply` or `ClassExpr::Let`.
    inherited_bindings: Vec<(PatId, ExprId)>,
    /// Cross-module `.ocmx` superclass inheritance steps.
    external_inherits: Vec<InheritedExternalClass>,
    /// Optional `object (self)` binder pattern.
    self_pat: Option<PatId>,
    /// Linearized `(ivar_name, init_expr)` list.
    ivar_inits: Vec<(String, Option<ExprId>)>,
    /// Linearized `(method_name, params, body_expr)` list.
    methods: Vec<(String, Vec<FuncParam>, ExprId)>,
    /// Ordered `initializer` hook expressions.
    initializers: Vec<ExprId>,
}

/// Computed per-class/object `Object_tag (248)` field layout and static `@__olang_vtable_*` table.
struct ObjectVtablePlan {
    /// Static `@__olang_vtable_<Unit>_<Class>` symbol name.
    vtable_sym: String,
    /// Method entries `(code_sym, tag_hash_31, arity)` sorted ascending by `tag_hash_31`.
    sorted_vtable: Vec<(String, i64, i64)>,
    /// Exportable `.ocmx` method descriptors in deterministic name order.
    ocmx_methods: Vec<OcmxClassMethod>,
    /// Map `ivar_name -> object_field_slot` (`>= 2`).
    ivar_slots: BTreeMap<String, i64>,
    /// Ordered ivar names at payload slots `0 .. ordered_ivar_names.len()` when single-chain.
    ordered_ivar_names: Vec<String>,
    /// Per-external-parent payload slot delta (`0` for the primary superclass).
    ext_deltas: Vec<usize>,
    /// Local non-external ivar payload slots `(payload_idx, init_expr)`.
    inline_local_ivars: Vec<(usize, Option<ExprId>)>,
    /// Subclass `val! x = expr` overrides targeting external parent ivar object slots `(obj_slot, expr_id)`.
    post_prep_overrides: Vec<(i64, ExprId)>,
    /// Free lexical variable set captured into hidden object fields for 0-capture methods.
    method_free_vars: BTreeSet<String>,
    /// Object field slot (`>= 2`) where hidden lexical captures begin.
    cap_base_slot: i64,
    /// Total `payload_fields` length (`Field(obj, 2..)`).
    total_payload_len: usize,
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
    bind_unpacked_module_with_slots(ctx, mod_name, mod_ssa, Vec::new());
}

/// Registers an unpacked first-class or functor parameter module with explicit `slot_names`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `mod_name` - Uppercase module identifier.
/// * `mod_ssa` - `!hloml.module` [`SsaVal`].
/// * `slot_names` - Ordered exported dynamic slot names.
pub fn bind_unpacked_module_with_slots(
    ctx: &mut LowerCtx<'_>,
    mod_name: &str,
    mod_ssa: SsaVal,
    slot_names: Vec<String>,
) {
    ctx.val_env.insert(mod_name.to_owned(), mod_ssa);
    ctx.mod_env.insert(
        mod_name.to_owned(),
        ModValDesc {
            ssa: mod_ssa,
            slot_names,
            sub_modules: BTreeMap::new(),
        },
    );
}

/// Extracts ordered dynamic slot names from a semantic [`SigId`](olang_sema::types::SigId) (unwrapping functor codomains).
///
/// # Arguments
/// * `arena` - Semantic [`olang_sema::types::TypeArena`].
/// * `sid` - Target [`olang_sema::types::SigId`].
///
/// # Returns
/// Ordered dynamic slot names.
#[must_use]
pub fn extract_sem_sig_slot_names(
    arena: &olang_sema::types::TypeArena,
    sid: olang_sema::types::SigId,
) -> Vec<String> {
    let mut cur = sid;
    while let Ok(sem_sig) = arena.get_sig(cur) {
        match sem_sig {
            SemSig::Structure(b) => {
                return b
                    .dynamic_slots
                    .iter()
                    .map(|s| match s {
                        DynamicSlot::Value(n)
                        | DynamicSlot::Exception(n)
                        | DynamicSlot::Module(n)
                        | DynamicSlot::Class(n) => n.clone(),
                    })
                    .collect();
            }
            SemSig::Functor { result, .. } => cur = *result,
        }
    }
    Vec::new()
}

/// Resolves dynamic slot names from a qualified module-type identifier `q`.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `q` - Qualified [`olang_syntax::ast::ModTypeName`] path.
///
/// # Returns
/// Ordered dynamic slot names.
fn lookup_mod_type_path_slots(
    ctx: &LowerCtx<'_>,
    q: &QualIdent<olang_syntax::ast::ModTypeName>,
) -> Vec<String> {
    let mname_s = match &q.name {
        olang_syntax::ast::ModTypeName::Upper(u) => u.as_str(),
        olang_syntax::ast::ModTypeName::Lower(l) => l.as_str(),
    };
    let key = q.module_path.as_ref().map_or_else(
        || mname_s.to_owned(),
        |mp| format!("{}.{mname_s}", crate::format_mod_path_flat(mp)),
    );
    if let Some(slots) = ctx.local_mod_type_slots.get(&key) {
        return slots.clone();
    }
    if let Some(&sid) = ctx.typed.sig_body.mod_types.get(&key) {
        return extract_sem_sig_slot_names(&ctx.typed.arena, sid);
    }
    if let Some(mp) = q.module_path.as_ref()
        && let Some(sid) = resolve_external_mod_type_sig(
            &ctx.typed.arena,
            &ctx.typed.external_modules,
            mp,
            mname_s,
        )
    {
        return extract_sem_sig_slot_names(&ctx.typed.arena, sid);
    }
    Vec::new()
}

/// Walks `mp` inside `external_modules` to locate an imported `module type <mtype_name>` [`olang_sema::types::SigId`].
///
/// # Arguments
/// * `arena` - Semantic [`olang_sema::types::TypeArena`].
/// * `external_modules` - Imported `.ocmi` `(UnitName -> SigId)` map.
/// * `mp` - Enclosing [`ModPath`] (`Hashtbl`, `Ephemeron.K1`, etc.).
/// * `mtype_name` - Target module-type identifier (`HashedType`, `SeededHashedType`, `S`).
///
/// # Returns
/// `Some(SigId)` if found, else `None`.
fn resolve_external_mod_type_sig(
    arena: &olang_sema::types::TypeArena,
    external_modules: &BTreeMap<String, olang_sema::types::SigId>,
    mp: &ModPath,
    mtype_name: &str,
) -> Option<olang_sema::types::SigId> {
    let container_sid = resolve_external_mod_sig_path(arena, external_modules, mp)?;
    let mut cur = container_sid;
    while let Ok(SemSig::Functor { result, .. }) = arena.get_sig(cur) {
        cur = *result;
    }
    if let Ok(SemSig::Structure(b)) = arena.get_sig(cur) {
        return b.mod_types.get(mtype_name).copied();
    }
    None
}

/// Resolves a [`ModPath`] inside `external_modules` to its [`olang_sema::types::SigId`].
///
/// # Arguments
/// * `arena` - Semantic [`olang_sema::types::TypeArena`].
/// * `external_modules` - Imported `.ocmi` `(UnitName -> SigId)` map.
/// * `mp` - Surface [`ModPath`].
///
/// # Returns
/// `Some(SigId)` if resolved, else `None`.
fn resolve_external_mod_sig_path(
    arena: &olang_sema::types::TypeArena,
    external_modules: &BTreeMap<String, olang_sema::types::SigId>,
    mp: &ModPath,
) -> Option<olang_sema::types::SigId> {
    match mp {
        ModPath::Ident(u) => external_modules.get(u.as_str()).copied(),
        ModPath::Dot(base, sub) => {
            let mut cur = resolve_external_mod_sig_path(arena, external_modules, base)?;
            while let Ok(SemSig::Functor { result, .. }) = arena.get_sig(cur) {
                cur = *result;
            }
            if let Ok(SemSig::Structure(b)) = arena.get_sig(cur) {
                return b.modules.get(sub.as_str()).map(|m| m.sig_id);
            }
            None
        }
        ModPath::Apply(f, _) => resolve_external_mod_sig_path(arena, external_modules, f),
    }
}

/// Appends any exported dynamic slot names introduced by `item` onto `out`.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `item` - Surface [`SigItem`].
/// * `out` - Destination slot-name list.
fn append_sig_item_slot_names(ctx: &LowerCtx<'_>, item: &SigItem, out: &mut Vec<String>) {
    if let SigItem::Value { name, .. } = item {
        out.push(crate::value_name_str(name));
    } else if let SigItem::External(ext) = item {
        out.push(crate::value_name_str(&ext.name));
    } else if let SigItem::Exception(ex) = item {
        out.push(ex.name.as_str().to_owned());
    } else if let SigItem::Module { name: Some(mn), .. } = item {
        out.push(mn.as_str().to_owned());
    } else if let SigItem::RecModule(rlist) = item {
        for rm in rlist {
            out.push(rm.0.as_str().to_owned());
        }
    } else if let SigItem::Class(cls_list) = item {
        for cd in cls_list {
            out.push(cd.name.as_str().to_owned());
        }
    } else if let SigItem::Include(inc_mty) = item {
        out.extend(extract_mod_type_slot_names(ctx, *inc_mty));
    }
}

/// Resolves exported dynamic slot names from surface [`ModTypeId`] `mty_id` (consulting both
/// `typed.sig_body.mod_types` and inline `ModType::Sig` items).
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `mty_id` - Surface [`ModTypeId`].
///
/// # Returns
/// Ordered dynamic slot names.
#[must_use]
pub fn extract_mod_type_slot_names(ctx: &LowerCtx<'_>, mty_id: ModTypeId) -> Vec<String> {
    let Ok(mnode) = ctx.ast.get(mty_id) else {
        return Vec::new();
    };
    match &mnode.kind {
        ModType::Path(q) => lookup_mod_type_path_slots(ctx, q),
        ModType::With { base, .. } => extract_mod_type_slot_names(ctx, *base),
        ModType::ModuleTypeOf(me_id) => {
            if let Ok(me) = ctx.ast.get(*me_id)
                && let ModExpr::Path(ModPath::Ident(u)) = &me.kind
                && let Some(mv) = ctx.mod_env.get(u.as_str())
            {
                return mv.slot_names.clone();
            }
            Vec::new()
        }
        ModType::Sig(items) => {
            let mut out = Vec::new();
            for &it_id in items {
                if let Ok(it) = ctx.ast.get(it_id) {
                    append_sig_item_slot_names(ctx, &it.kind, &mut out);
                }
            }
            out
        }
        ModType::Functor { result, .. } => extract_mod_type_slot_names(ctx, *result),
        ModType::Alias(_) | ModType::Extension { .. } => Vec::new(),
    }
}

/// Coerces `mval` into `target_slots` order via `rposition` (so later `let` definitions shadow `include`).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `mval` - Source [`ModValDesc`].
/// * `target_slots` - Target signature dynamic slot names.
///
/// # Returns
/// Thinned and reordered [`ModValDesc`].
pub fn coerce_mod_val_to_slots(
    fb: &mut FunctionBuilder,
    mval: ModValDesc,
    target_slots: &[String],
) -> ModValDesc {
    if target_slots.is_empty() {
        return mval;
    }
    if mval.slot_names.is_empty() {
        return ModValDesc {
            ssa: mval.ssa,
            slot_names: target_slots.to_vec(),
            sub_modules: mval.sub_modules,
        };
    }
    let mut thinned = Vec::with_capacity(target_slots.len());
    for tname in target_slots {
        let src_idx = mval
            .slot_names
            .iter()
            .rposition(|s| s == tname)
            .unwrap_or(0);
        let idx_v = fb.hloml().const_int(i64::try_from(src_idx).unwrap_or(0));
        thinned.push(
            fb.hloml()
                .unpack_module(mval.ssa, idx_v, MlirType::Hloml(HlomlType::Val)),
        );
    }
    let mut kept_subs = BTreeMap::new();
    for (k, v) in mval.sub_modules {
        if target_slots.contains(&k) {
            kept_subs.insert(k, v);
        }
    }
    ModValDesc {
        ssa: fb.hloml().pack_module(&thinned),
        slot_names: target_slots.to_vec(),
        sub_modules: kept_subs,
    }
}

/// Extracts dynamic slot names from an inferred `Ty::Package` on `expr_id`.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `expr_id` - Package-typed [`ExprId`].
///
/// # Returns
/// Ordered package dynamic slot names.
fn extract_package_expr_slots(ctx: &LowerCtx<'_>, expr_id: ExprId) -> Vec<String> {
    if let Some(&ty_id) = ctx.typed.expr_types.get(&expr_id)
        && let Ok(root) = ctx.typed.arena.repr(ty_id)
        && let Ok(olang_sema::types::Ty::Package { sig_id, .. }) = ctx.typed.arena.get(root)
    {
        return extract_sem_sig_slot_names(&ctx.typed.arena, *sig_id);
    }
    Vec::new()
}

/// Lowers `(module M [: S])` (`Expr::PackModule`) with runtime slot thinning to `S`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `pack_expr_id` - Enclosing `PackModule` [`ExprId`].
/// * `mod_expr_id` - Packed [`ModExprId`].
/// * `sig_ty` - Optional explicit [`olang_syntax::ast::PackageType`].
///
/// # Returns
/// Thinned `!hloml.module` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on module expression lowering failure.
pub fn lower_pack_module_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    pack_expr_id: ExprId,
    mod_expr_id: ModExprId,
    sig_ty: Option<&olang_syntax::ast::PackageType>,
) -> OlangResult<SsaVal> {
    let mv = lower_mod_expr(ctx, fb, mod_expr_id)?;
    let mut target_slots =
        sig_ty.map_or_else(Vec::new, |pkg| lookup_mod_type_path_slots(ctx, &pkg.path));
    if target_slots.is_empty() {
        target_slots = extract_package_expr_slots(ctx, pack_expr_id);
    }
    Ok(coerce_mod_val_to_slots(fb, mv, &target_slots).ssa)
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
    for (exp_idx, &src_idx) in coercion.exported_to_source_slots.iter().enumerate() {
        let slot_i = fb.hloml().const_int(i64::try_from(src_idx).unwrap_or(0));
        let mut comp =
            fb.hloml()
                .unpack_module(source_mod, slot_i, MlirType::Hloml(HlomlType::Val));
        if let Some(sub_c) = coercion.sub_coercions.get(&exp_idx) {
            let sub_mod = fb
                .hloml()
                .coerce_to(comp, MlirType::Hloml(HlomlType::Module));
            let coerced_sub = apply_module_coercion(fb, sub_mod, sub_c);
            comp = fb
                .hloml()
                .coerce_to(coerced_sub, MlirType::Hloml(HlomlType::Val));
        }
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
        StructItem::TypeExt(ext) => {
            for (cname, stamp) in register_type_ext_meta_with_stamps(ctx, fb, &ext) {
                push_module_slot(slot_vals, slot_names, cname, stamp);
            }
        }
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
            if let Some(uname) = &mb.name
                && ctx
                    .typed
                    .sig_body
                    .module_aliases
                    .contains_key(uname.as_str())
            {
                return Ok(());
            }
            if let Some((mname, mval)) = lower_module_binding_full(ctx, fb, &mb)? {
                push_module_slot(slot_vals, slot_names, mname.clone(), mval.ssa);
                sub_modules.insert(mname, mval);
            }
        }
        StructItem::RecModule(rec_list) => {
            lower_rec_modules(ctx, fb, &rec_list, slot_vals, slot_names, sub_modules)?;
        }
        StructItem::ModuleType {
            name,
            sig_ty: Some(mty_id),
        } => {
            let mname_s = match &name {
                olang_syntax::ast::ModTypeName::Upper(u) => u.as_str().to_owned(),
                olang_syntax::ast::ModTypeName::Lower(l) => l.as_str().to_owned(),
            };
            let slots = extract_mod_type_slot_names(ctx, mty_id);
            ctx.local_mod_type_slots.insert(mname_s, slots);
        }
        StructItem::ModuleType { sig_ty: None, .. }
        | StructItem::ClassType(_)
        | StructItem::FloatingAttr(_) => {}
        StructItem::Open { expr, .. } => lower_open_struct_item(ctx, fb, expr)?,
        StructItem::Include(expr) => {
            lower_include_struct_item(ctx, fb, expr, slot_vals, slot_names, sub_modules)?;
        }
        StructItem::Class(cdecls) => {
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
            for cdecl in &cdecls {
                let (cname, ctor_val) = register_class_decl_meta(ctx, fb, cdecl)?;
                push_module_slot(slot_vals, slot_names, cname, ctor_val);
            }
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            for cdecl in &cdecls {
                push_module_slot(
                    slot_vals,
                    slot_names,
                    cdecl.name.as_str().to_owned(),
                    fb.hloml().const_unit(),
                );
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

/// Lowers an `open M` structure item (handling pervasive `open Stdlib` shadowing cleanly).
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `expr` - Opened [`olang_types::compiler::ModExprId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on module expression lowering failure.
fn lower_open_struct_item(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    expr: ModExprId,
) -> OlangResult<()> {
    if let ModExpr::Path(ModPath::Ident(u)) = &ctx.ast.get(expr)?.kind
        && u.as_str() == "Stdlib"
        && !ctx.mod_env.contains_key("Stdlib")
    {
        if let Some(&stdlib_sid) = ctx.typed.external_modules.get("Stdlib") {
            for name in extract_sem_sig_slot_names(&ctx.typed.arena, stdlib_sid) {
                ctx.val_env.remove(&name);
            }
        }
    } else {
        let mval = lower_mod_expr(ctx, fb, expr)?;
        open_module_val_into_env(ctx, fb, &mval);
    }
    Ok(())
}

/// Lowers an `include M` structure item, unpacking all exported value and submodule slots.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `expr` - Included [`olang_types::compiler::ModExprId`].
/// * `slot_vals` - Dynamic slot value accumulator.
/// * `slot_names` - Dynamic slot name accumulator.
/// * `sub_modules` - Submodule descriptor accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on module expression lowering failure.
fn lower_include_struct_item(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    expr: ModExprId,
    slot_vals: &mut Vec<SsaVal>,
    slot_names: &mut Vec<String>,
    sub_modules: &mut BTreeMap<String, ModValDesc>,
) -> OlangResult<()> {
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
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
            for cdecl in cdecls {
                let _ = register_class_decl_meta(ctx, fb, cdecl)?;
            }
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            let _ = cdecls;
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

/// Checks whether surface [`ModTypeId`] `mty_id` denotes a functor signature (`functor (...) -> ...`).
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `mty_id` - Surface [`ModTypeId`].
///
/// # Returns
/// `true` iff `mty_id` resolves to a functor signature.
fn is_functor_mod_type(ctx: &LowerCtx<'_>, mty_id: ModTypeId) -> bool {
    let Ok(mnode) = ctx.ast.get(mty_id) else {
        return false;
    };
    match &mnode.kind {
        ModType::Functor { .. } => true,
        ModType::With { base, .. } => is_functor_mod_type(ctx, *base),
        ModType::Path(q) => {
            let mname_s = match &q.name {
                olang_syntax::ast::ModTypeName::Upper(u) => u.as_str(),
                olang_syntax::ast::ModTypeName::Lower(l) => l.as_str(),
            };
            let key = q.module_path.as_ref().map_or_else(
                || mname_s.to_owned(),
                |mp| format!("{}.{mname_s}", crate::format_mod_path_flat(mp)),
            );
            ctx.typed.sig_body.mod_types.get(&key).is_some_and(|&sid| {
                matches!(ctx.typed.arena.get_sig(sid), Ok(SemSig::Functor { .. }))
            })
        }
        ModType::Sig(_)
        | ModType::ModuleTypeOf(_)
        | ModType::Alias(_)
        | ModType::Extension { .. } => false,
    }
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
/// Resolves the `.mli`-exported [`olang_sema::types::SigId`] for a static module binding `name_opt`
/// at `ctx.active_mod_prefix` when the compilation unit is sealed by a sibling `.mli`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `name_opt` - Optional bound [`olang_types::compiler::UpperIdent`] module name.
///
/// # Returns
/// `Some(sig_id)` when `ctx.typed.mli_coercion` is active and `name_opt` is exported in `.mli`.
fn resolve_active_mli_module_sem_sig(
    ctx: &LowerCtx<'_>,
    name_opt: Option<&olang_types::compiler::UpperIdent>,
) -> Option<olang_sema::types::SigId> {
    ctx.typed.mli_coercion.as_ref()?;
    let mname = name_opt?.as_str();
    let mut body = &ctx.typed.sig_body;
    for seg in &ctx.active_mod_prefix {
        let sub_sid = body.modules.get(seg.as_str())?.sig_id;
        let Ok(SemSig::Structure(sub_body)) = ctx.typed.arena.get_sig(sub_sid) else {
            return None;
        };
        body = sub_body;
    }
    body.modules
        .get(mname)
        .map(|entry| entry.sig_id)
        .filter(|&sid| matches!(ctx.typed.arena.get_sig(sid), Ok(SemSig::Functor { .. })))
}

/// Peels one leading [`SemSig::Functor`] parameter from `expected_sem_sig`, returning its result [`olang_sema::types::SigId`].
///
/// # Arguments
/// * `arena` - Semantic [`olang_sema::types::TypeArena`].
/// * `expected_sem_sig` - Optional enclosing functor [`olang_sema::types::SigId`].
///
/// # Returns
/// `Some(result_sig_id)` when `expected_sem_sig` resolves to [`SemSig::Functor`].
fn peel_functor_result_sem_sig(
    arena: &olang_sema::types::TypeArena,
    expected_sem_sig: Option<olang_sema::types::SigId>,
) -> Option<olang_sema::types::SigId> {
    let sid = expected_sem_sig?;
    if let Ok(SemSig::Functor { result, .. }) = arena.get_sig(sid) {
        Some(*result)
    } else {
        None
    }
}

/// Lowers a non-recursive `module [Name] (Params...) [: Sig] = Expr` binding and registers it in `ctx.mod_env`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `mb` - Surface [`ModuleBinding`].
///
/// # Returns
/// `Some((module_name, ModValDesc))` for named module bindings, or `None` for anonymous `module _ = ...`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on module expression or functor lifting failure.
fn lower_module_binding_full(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    mb: &ModuleBinding,
) -> OlangResult<Option<(String, ModValDesc)>> {
    let expected_sem_sig = if ctx.dynamic_scope_depth == 0 {
        resolve_active_mli_module_sem_sig(ctx, mb.name.as_ref())
    } else {
        None
    };
    let pushed_prefix = if ctx.dynamic_scope_depth == 0 && mb.params.is_empty() {
        mb.name.as_ref().map(|n| {
            let s = n.as_str().to_owned();
            ctx.active_mod_prefix.push(s.clone());
            s
        })
    } else {
        None
    };
    let mval_res =
        lower_functor_params_chain(ctx, fb, &mb.params, mb.sig_ty, expected_sem_sig, mb.expr);
    if pushed_prefix.is_some() {
        let _ = ctx.active_mod_prefix.pop();
    }
    let mval = mval_res?;
    if let Some(name) = &mb.name {
        let key = name.as_str().to_owned();
        if ctx.dynamic_scope_depth == 0
            && let Some(fsym) = ctx
                .functor_zero_cap_fns
                .get(&format!("$ssa_{}", mval.ssa.id))
                .cloned()
        {
            let qual_name = if ctx.active_mod_prefix.is_empty() {
                key.clone()
            } else {
                format!("{}.{key}", ctx.active_mod_prefix.join("."))
            };
            ctx.functor_zero_cap_fns.insert(qual_name, fsym);
        }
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
/// * `result_sig_ty` - Optional result signature constraint applied to the innermost functor body.
/// * `expected_sem_sig` - Optional `.mli` target [`olang_sema::types::SigId`] sealing functor result structures.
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
    result_sig_ty: Option<ModTypeId>,
    expected_sem_sig: Option<olang_sema::types::SigId>,
    body_mod_id: ModExprId,
) -> OlangResult<ModValDesc> {
    let next_sem_sig = peel_functor_result_sem_sig(&ctx.typed.arena, expected_sem_sig);
    let Some((first, rest)) = params.split_first() else {
        if let ModExpr::Functor { param, body } = ctx.ast.get(body_mod_id)?.kind.clone() {
            return lift_functor_abstraction(ctx, fb, &param, &[], None, next_sem_sig, body);
        }
        let mut mval = lower_mod_expr(ctx, fb, body_mod_id)?;
        if let Some(sig_ty) = result_sig_ty
            && !is_functor_mod_type(ctx, sig_ty)
        {
            let target_slots = extract_mod_type_slot_names(ctx, sig_ty);
            mval = coerce_mod_val_to_slots(fb, mval, &target_slots);
        } else if let Some(sid) = expected_sem_sig
            && !mval.slot_names.is_empty()
            && matches!(ctx.typed.arena.get_sig(sid), Ok(SemSig::Structure(_)))
        {
            let target_slots = extract_sem_sig_slot_names(&ctx.typed.arena, sid);
            mval = coerce_mod_val_to_slots(fb, mval, &target_slots);
        }
        return Ok(mval);
    };
    lift_functor_abstraction(
        ctx,
        fb,
        first,
        rest,
        result_sig_ty,
        next_sem_sig,
        body_mod_id,
    )
}

/// Lifts a functor `(X : S) -> body` or `() -> body` into a function accepting `!hloml.module` and returning `!hloml.module`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Enclosing [`FunctionBuilder`].
/// * `param` - Leading [`FunctorParam`].
/// * `rest_params` - Remaining [`FunctorParam`]s.
/// * `result_sig_ty` - Optional result signature constraint applied to the innermost body.
/// * `expected_sem_sig` - Optional `.mli` target [`olang_sema::types::SigId`] for the remaining functor chain.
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
    result_sig_ty: Option<ModTypeId>,
    expected_sem_sig: Option<olang_sema::types::SigId>,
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
    ctx.dynamic_scope_depth = ctx.dynamic_scope_depth.saturating_add(1);
    let arg_mod_ssa = entry
        .last()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: mod_ty });
    if let FunctorParam::Named {
        name: Some(pname),
        sig_ty,
    } = param
    {
        let slots = extract_mod_type_slot_names(ctx, *sig_ty);
        bind_unpacked_module_with_slots(ctx, pname.as_str(), arg_mod_ssa, slots);
    }

    let body_mv = lower_functor_params_chain(
        ctx,
        &mut sub_fb,
        rest_params,
        result_sig_ty,
        expected_sem_sig,
        body_mod_id,
    )?;
    sub_fb.func_return(&[body_mv.ssa]);
    ctx.module_builder.add_function(sub_fb.finish());
    saved.restore(ctx);

    let fn_cl = fb.hloml().make_closure(&sym, 1, &outer_caps);
    let functor_mod = fb.hloml().pack_module(&[fn_cl]);
    if outer_caps.is_empty() {
        ctx.functor_zero_cap_fns
            .insert(format!("$ssa_{}", functor_mod.id), sym);
    }
    Ok(ModValDesc {
        ssa: functor_mod,
        slot_names: body_mv.slot_names,
        sub_modules: body_mv.sub_modules,
    })
}

/// Builds nested submodule descriptors for a semantic [`SigId`](olang_sema::types::SigId).
///
/// # Arguments
/// * `arena` - Semantic [`olang_sema::types::TypeArena`].
/// * `dummy_ssa` - Placeholder module [`SsaVal`] replaced on unpack.
/// * `sid` - Enclosing [`olang_sema::types::SigId`].
///
/// # Returns
/// Nested `sub_modules` map.
pub(crate) fn build_sem_sig_submodules(
    arena: &olang_sema::types::TypeArena,
    dummy_ssa: SsaVal,
    sid: olang_sema::types::SigId,
) -> BTreeMap<String, ModValDesc> {
    let mut subs = BTreeMap::new();
    let mut cur = sid;
    while let Ok(SemSig::Functor { result, .. }) = arena.get_sig(cur) {
        cur = *result;
    }
    if let Ok(SemSig::Structure(b)) = arena.get_sig(cur) {
        for (sub_name, sub_entry) in &b.modules {
            let sub_slots = extract_sem_sig_slot_names(arena, sub_entry.sig_id);
            let nested = build_sem_sig_submodules(arena, dummy_ssa, sub_entry.sig_id);
            subs.insert(
                sub_name.clone(),
                ModValDesc {
                    ssa: dummy_ssa,
                    slot_names: sub_slots,
                    sub_modules: nested,
                },
            );
        }
    }
    subs
}

/// Resolves a surface [`ModPath`] (`Ephemeron.K1.Make`, `Pqueue.MakeMin`, etc.) rooted in an
/// imported `.ocmi` compilation unit when not locally shadowed in `ctx.mod_env`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `mp` - Surface [`ModPath`].
///
/// # Returns
/// `Some(ModValDesc)` if rooted in `ctx.typed.external_modules`, else `None`.
fn resolve_external_mod_path_val(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    mp: &ModPath,
) -> Option<ModValDesc> {
    match mp {
        ModPath::Ident(u) => resolve_external_mod_val(ctx, fb, u.as_str()),
        ModPath::Dot(base, sub) => {
            let parent = resolve_mod_path_val(ctx, fb, base)
                .or_else(|| resolve_external_mod_path_val(ctx, fb, base))?;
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
            let f_mv = resolve_mod_path_val(ctx, fb, f_path)
                .or_else(|| resolve_external_mod_path_val(ctx, fb, f_path))?;
            let a_ssa = match resolve_mod_path_val(ctx, fb, a_path)
                .or_else(|| resolve_external_mod_path_val(ctx, fb, a_path))
            {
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

/// Materializes an external `.ocmi` compilation unit (`open Bigarray`) into a [`ModValDesc`].
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `mod_name` - Capitalized external module identifier.
///
/// # Returns
/// `Some(ModValDesc)` if `mod_name` is an imported external unit.
fn resolve_external_mod_val(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    mod_name: &str,
) -> Option<ModValDesc> {
    if mod_name == "Stdlib" || mod_name == ctx.typed.unit_name {
        return None;
    }
    let &sid = ctx.typed.external_modules.get(mod_name)?;
    let slot_names = extract_sem_sig_slot_names(&ctx.typed.arena, sid);
    let v_ty = MlirType::Hloml(HlomlType::Val);
    let mut slot_vals = Vec::with_capacity(slot_names.len());
    for sname in &slot_names {
        let gsym = format!(
            "olang_global_{}",
            sanitize_symbol(&format!("{mod_name}.{sname}"))
        );
        slot_vals.push(
            fb.hloml()
                .external_call(&gsym, AttrFlag::Disabled, &[], v_ty),
        );
    }
    let ssa = fb.hloml().pack_module(&slot_vals);
    let sub_modules = build_sem_sig_submodules(&ctx.typed.arena, ssa, sid);
    Some(ModValDesc {
        ssa,
        slot_names,
        sub_modules,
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
        ModExpr::Path(mp) => Ok(resolve_mod_path_val(ctx, fb, &mp)
            .or_else(|| resolve_external_mod_path_val(ctx, fb, &mp))
            .unwrap_or_else(|| ModValDesc {
                ssa: fb.hloml().pack_module(&[]),
                slot_names: Vec::new(),
                sub_modules: BTreeMap::new(),
            })),
        ModExpr::Struct(items) => {
            let saved_vals = ctx.val_env.clone();
            let saved_mods = ctx.mod_env.clone();
            let saved_classes = ctx.classes.clone();
            let (mv, _) = lower_struct_items_into_slots(ctx, fb, &items)?;
            let mut restored_classes = saved_classes;
            for (ck, cv) in &ctx.classes {
                if ck.contains('.') {
                    restored_classes.insert(ck.clone(), cv.clone());
                }
            }
            ctx.classes = restored_classes;
            ctx.val_env = saved_vals;
            ctx.mod_env = saved_mods;
            Ok(mv)
        }
        ModExpr::Functor { param, body } => {
            lift_functor_abstraction(ctx, fb, &param, &[], None, None, body)
        }
        ModExpr::Apply { functor, arg } => {
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
            if let ModExpr::Path(f_mp) = ctx.ast.get(functor)?.kind.clone()
                && let Some(spec_mv) =
                    crate::ocmx_lower::try_lower_cross_module_functor_apply(ctx, fb, &f_mp, arg)?
            {
                return Ok(spec_mv);
            }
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
        ModExpr::Constraint { expr, sig_ty } => {
            let mv = lower_mod_expr(ctx, fb, expr)?;
            if is_functor_mod_type(ctx, sig_ty) {
                Ok(mv)
            } else {
                let target_slots = extract_mod_type_slot_names(ctx, sig_ty);
                Ok(coerce_mod_val_to_slots(fb, mv, &target_slots))
            }
        }
        ModExpr::Unpack { expr, sig_ty } => {
            let raw = lower_expr(ctx, fb, expr)?;
            let ssa = fb
                .hloml()
                .coerce_to(raw, MlirType::Hloml(HlomlType::Module));
            let mut slot_names = sig_ty
                .as_ref()
                .map_or_else(Vec::new, |pkg| lookup_mod_type_path_slots(ctx, &pkg.path));
            if slot_names.is_empty() {
                slot_names = extract_package_expr_slots(ctx, expr);
            }
            Ok(ModValDesc {
                ssa,
                slot_names,
                sub_modules: BTreeMap::new(),
            })
        }
        ModExpr::Extension { .. } => Ok(ModValDesc {
            ssa: fb.hloml().pack_module(&[]),
            slot_names: Vec::new(),
            sub_modules: BTreeMap::new(),
        }),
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

/// Synthesizes a 1-arg trap closure raising `Undefined_recursive_module (file, line, col)` at `span`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `span` - Recursive module [`SourceSpan`].
///
/// # Returns
/// `!hloml.closure` [`SsaVal`].
fn synthesize_undef_rec_mod_closure(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    span: SourceSpan,
) -> SsaVal {
    let v_ty = MlirType::Hloml(HlomlType::Val);
    let sym = ctx.fresh_symbol("undef_rec_mod");
    let mut sub_fb = FunctionBuilder::new(&sym, SymbolVisibility::Private, &[v_ty], &[v_ty]);
    let loc = ctx.typed.source_map.resolve_offset(span.start());
    let fs = sub_fb.hloml().const_string(&loc.file.display().to_string());
    let li = sub_fb
        .hloml()
        .const_int(i64::try_from(loc.line.get()).unwrap_or(1));
    let ci = sub_fb
        .hloml()
        .const_int(i64::try_from(loc.column.get()).unwrap_or(1));
    let tup = sub_fb.hloml().construct_tuple(&[fs, li, ci]);
    let exn = sub_fb
        .hloml()
        .make_exn("Undefined_recursive_module", &[tup]);
    let out = sub_fb.hloml().raise(exn, v_ty);
    sub_fb.func_return(&[out]);
    ctx.module_builder.add_function(sub_fb.finish());
    fb.hloml().make_closure(&sym, 1, &[])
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
    for rb in rec_list {
        let mname = rb.name.as_str().to_owned();
        let target_slots = extract_mod_type_slot_names(ctx, rb.sig_ty);
        let slot_cap = target_slots.len().max(8);
        let trap_cl = synthesize_undef_rec_mod_closure(ctx, fb, rb.span);
        let dummy_slots = vec![trap_cl; slot_cap];
        let ph_mod = fb.hloml().pack_module(&dummy_slots);
        bind_unpacked_module_with_slots(ctx, &mname, ph_mod, target_slots.clone());
        placeholders.push((mname, ph_mod, slot_cap, target_slots, rb.expr));
    }

    for (mname, ph_mod, slot_cap, target_slots, expr_id) in placeholders {
        let raw_evaluated = lower_mod_expr(ctx, fb, expr_id)?;
        let evaluated = coerce_mod_val_to_slots(fb, raw_evaluated, &target_slots);
        let count = evaluated.slot_names.len().clamp(1, slot_cap);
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

/// Elaborates and compiles a `class` declaration (including intra-unit and `.ocmx` `inherit`
/// linearization) into a shared-vtable constructor closure and optional `.ocmx` class layout.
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
    let qual_label = if ctx.active_mod_prefix.is_empty() {
        cname.clone()
    } else {
        format!("{}.{cname}", ctx.active_mod_prefix.join("."))
    };
    let meth_vis = if ctx.dynamic_scope_depth == 0 {
        SymbolVisibility::Public
    } else {
        SymbolVisibility::Private
    };
    let ctor_sym = ctx.fresh_symbol(&format!("class_{qual_label}"));
    let declared_rt = lin.params.iter().filter(|p| is_runtime_param(p)).count();
    let forwarded_rt: usize = lin
        .external_inherits
        .iter()
        .map(|e| e.forwarded_param_count)
        .sum();
    let runtime_arity = declared_rt.saturating_add(forwarded_rt);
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
    let fwd_offset = outer_caps.len().saturating_add(declared_rt);
    let fwd_vals = entry.get(fwd_offset..).unwrap_or_default();

    let (obj_val, plan) = instantiate_linearized_object(
        ctx,
        &mut ctor_fb,
        (&cname, &qual_label),
        meth_vis,
        &lin,
        fwd_vals,
    )?;
    ctor_fb.func_return(&[obj_val]);
    ctx.module_builder.add_function(ctor_fb.finish());
    saved.restore(ctx);

    let eff_arity = i64::try_from(runtime_arity.max(1)).unwrap_or(1);
    let ctor_cl = fb.hloml().make_closure(&ctor_sym, eff_arity, &outer_caps);
    if meth_vis == SymbolVisibility::Public {
        let names = (cname.as_str(), qual_label.as_str(), ctor_sym.as_str());
        let cinfo = (param_tys.as_slice(), runtime_arity, ctor_cl);
        register_exported_class_metadata(ctx, names, cinfo, &outer_caps, &lin, &plan, cdecl.span)?;
    }
    let cdesc = ClassDesc {
        ctor_val: ctor_cl,
        self_pat: lin.self_pat,
        params: lin.params,
        inherited_bindings: lin.inherited_bindings,
        external_inherits: lin.external_inherits,
        ivar_inits: lin.ivar_inits,
        methods: lin.methods,
        initializers: lin.initializers,
    };
    if !ctx.active_mod_prefix.is_empty() {
        ctx.classes.insert(qual_label, cdesc.clone());
    }
    ctx.classes.insert(cname.clone(), cdesc);
    ctx.val_env.insert(cname.clone(), ctor_cl);
    Ok((cname, ctor_cl))
}

/// Emits public `@<Unit>__cprep_*` / `@<Unit>__cinit_*` helpers and registers [`OcmxClassLayout`]
/// and constructor direct-call metadata for top-level and static submodule classes.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `names` - Tuple `(cname, qual_label, ctor_sym)`.
/// * `ctor_info` - Tuple `(param_tys, runtime_arity, ctor_cl)`.
/// * `outer_caps` - Outer lexical [`SsaVal`]s captured by the class constructor.
/// * `lin` - Elaborated [`LinearizedClass`].
/// * `plan` - Computed [`ObjectVtablePlan`].
/// * `span` - Class declaration [`SourceSpan`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on helper lowering failure.
fn register_exported_class_metadata(
    ctx: &mut LowerCtx<'_>,
    names: (&str, &str, &str),
    ctor_info: (&[MlirType], usize, SsaVal),
    outer_caps: &[SsaVal],
    lin: &LinearizedClass,
    plan: &ObjectVtablePlan,
    span: SourceSpan,
) -> OlangResult<()> {
    let (cname, qual_label, ctor_sym) = names;
    let (param_tys, runtime_arity, ctor_cl) = ctor_info;
    if outer_caps.is_empty() {
        let z = ZeroCapFn {
            sym: ctor_sym.to_owned(),
            leading_opt_labels: Vec::new(),
            semantic_param_tys: param_tys.to_vec(),
            param_tys: param_tys.to_vec(),
            ret_ty: MlirType::Hloml(HlomlType::Object),
            eligibility: DirectEntryEligibility::Eligible,
            defining_ssa_id: Some(ctor_cl.id),
            unboxed_worker: None,
        };
        if !ctx.active_mod_prefix.is_empty() {
            ctx.nested_zero_cap_fns
                .insert(qual_label.to_owned(), z.clone());
        }
        ctx.zero_cap_fns.insert(cname.to_owned(), z);
    } else if ctx.active_mod_prefix.is_empty() {
        ctx.top_level_cap_exports.insert(
            cname.to_owned(),
            TopLevelCapExportFn {
                arity: runtime_arity.max(1),
                defining_ssa_id: Some(ctor_cl.id),
            },
        );
    }

    let prep_raw = emit_class_cprep_fn(ctx, qual_label, runtime_arity, lin, plan, span)?;
    let has_any_init = !lin.initializers.is_empty()
        || lin
            .external_inherits
            .iter()
            .any(|e| e.layout.init_symbol.is_some());
    let init_symbol = if has_any_init {
        let init_raw = emit_class_cinit_fn(ctx, qual_label, runtime_arity, lin, plan, span)?;
        UncurriedSymbolName::new(init_raw).ok()
    } else {
        None
    };
    let prep_symbol = UncurriedSymbolName::new(prep_raw)?;
    let hidden_total = plan
        .total_payload_len
        .saturating_sub(plan.ordered_ivar_names.len());
    let layout = OcmxClassLayout {
        runtime_param_count: u16::try_from(runtime_arity).unwrap_or(0),
        ivar_names: plan.ordered_ivar_names.clone(),
        hidden_capture_count: u16::try_from(hidden_total).unwrap_or(0),
        prep_symbol,
        init_symbol,
        methods: plan.ocmx_methods.clone(),
    };
    ctx.exported_classes.insert(qual_label.to_owned(), layout);
    Ok(())
}

/// Emits `@<Unit>__cprep_<Class>(%self_obj, %slot_delta, %arg_0...) -> !hloml.unit` initializing
/// inherited ivars and hidden capture slots inside cross-module subclass instances.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `qual_label` - Qualified class label (`"cls"` or `"Sub.cls"`).
/// * `runtime_arity` - Number of constructor value parameters (`0` uses 1 unit parameter).
/// * `lin` - [`LinearizedClass`].
/// * `plan` - [`ObjectVtablePlan`].
/// * `span` - Declaration [`SourceSpan`].
///
/// # Returns
/// Emitted `SymbolVisibility::Public` function symbol name.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on expression lowering failure.
fn emit_class_cprep_fn(
    ctx: &mut LowerCtx<'_>,
    qual_label: &str,
    runtime_arity: usize,
    lin: &LinearizedClass,
    plan: &ObjectVtablePlan,
    span: SourceSpan,
) -> OlangResult<String> {
    let prep_sym = ctx.fresh_symbol(&format!("cprep_{qual_label}"));
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let arg_cnt = 2_usize.saturating_add(runtime_arity.max(1));
    let saved = SavedScope::capture(ctx, None);
    let mut pfb = FunctionBuilder::new(
        &prep_sym,
        SymbolVisibility::Public,
        &vec![val_ty; arg_cnt],
        &[val_ty],
    );
    let entry = pfb.entry_args().to_vec();
    let raw_obj = entry
        .first()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: val_ty });
    let raw_delta = entry.get(1).copied().unwrap_or(raw_obj);
    let self_obj = pfb
        .hloml()
        .coerce_to(raw_obj, MlirType::Hloml(HlomlType::Object));
    let delta_i = pfb
        .hloml()
        .coerce_to(raw_delta, MlirType::Hloml(HlomlType::Int));

    reload_class_outer_caps_from_global(ctx, &mut pfb, &saved, qual_label);
    let declared_rt = lin.params.iter().filter(|p| is_runtime_param(p)).count();
    bind_runtime_func_params(ctx, &mut pfb, &lin.params, &entry, 2, span)?;
    let zero_span = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    for &(pat_id, expr_id) in &lin.inherited_bindings {
        let bv = lower_expr(ctx, &mut pfb, expr_id)?;
        bind_irrefutable_pattern(ctx, &mut pfb, pat_id, bv, zero_span)?;
    }
    let fwd_vals = entry
        .get(2_usize.saturating_add(declared_rt)..)
        .unwrap_or_default();
    let ext_pair = (lin.external_inherits.as_slice(), plan.ext_deltas.as_slice());
    let _ =
        emit_external_parent_cpreps(ctx, &mut pfb, self_obj, Some(delta_i), ext_pair, fwd_vals)?;

    for &(payload_idx, init_opt) in &plan.inline_local_ivars {
        let v = match init_opt {
            Some(eid) => lower_expr(ctx, &mut pfb, eid)?,
            None => pfb.hloml().const_unit(),
        };
        let slot_i64 = i64::try_from(payload_idx.saturating_add(2)).unwrap_or(2);
        let idx = ivar_slot_index_ssa(&mut pfb, slot_i64, Some(delta_i));
        let _ = pfb.hloml().mutate_field(self_obj, idx, v);
    }
    for &(obj_slot, eid) in &plan.post_prep_overrides {
        let v = lower_expr(ctx, &mut pfb, eid)?;
        let idx = ivar_slot_index_ssa(&mut pfb, obj_slot, Some(delta_i));
        let _ = pfb.hloml().mutate_field(self_obj, idx, v);
    }
    let m_saved = SavedScope::capture(ctx, Some(&plan.method_free_vars));
    for (k, (_, cap_v)) in m_saved.captures.iter().enumerate() {
        let slot_i64 = plan
            .cap_base_slot
            .saturating_add(i64::try_from(k).unwrap_or(0));
        let idx = ivar_slot_index_ssa(&mut pfb, slot_i64, Some(delta_i));
        let _ = pfb.hloml().mutate_field(self_obj, idx, *cap_v);
    }
    let u = pfb.hloml().const_unit();
    let ret = pfb.hloml().ensure_val(u);
    pfb.func_return(&[ret]);
    ctx.module_builder.add_function(pfb.finish());
    saved.restore(ctx);
    Ok(prep_sym)
}

/// Emits `@<Unit>__cinit_<Class>(%self_obj, %slot_delta, %arg_0...) -> !hloml.unit` running
/// inherited `initializer` hooks against `self_obj`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `qual_label` - Qualified class label (`"cls"` or `"Sub.cls"`).
/// * `runtime_arity` - Number of constructor value parameters.
/// * `lin` - [`LinearizedClass`].
/// * `plan` - [`ObjectVtablePlan`].
/// * `span` - Declaration [`SourceSpan`].
///
/// # Returns
/// Emitted `SymbolVisibility::Public` function symbol name.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on initializer lowering failure.
fn emit_class_cinit_fn(
    ctx: &mut LowerCtx<'_>,
    qual_label: &str,
    runtime_arity: usize,
    lin: &LinearizedClass,
    plan: &ObjectVtablePlan,
    span: SourceSpan,
) -> OlangResult<String> {
    let init_sym = ctx.fresh_symbol(&format!("cinit_{qual_label}"));
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let arg_cnt = 2_usize.saturating_add(runtime_arity.max(1));
    let saved = SavedScope::capture(ctx, None);
    let mut ifb = FunctionBuilder::new(
        &init_sym,
        SymbolVisibility::Public,
        &vec![val_ty; arg_cnt],
        &[val_ty],
    );
    let entry = ifb.entry_args().to_vec();
    let raw_obj = entry
        .first()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: val_ty });
    let raw_delta = entry.get(1).copied().unwrap_or(raw_obj);
    let self_obj = ifb
        .hloml()
        .coerce_to(raw_obj, MlirType::Hloml(HlomlType::Object));
    let delta_i = ifb
        .hloml()
        .coerce_to(raw_delta, MlirType::Hloml(HlomlType::Int));

    reload_class_outer_caps_from_global(ctx, &mut ifb, &saved, qual_label);
    let declared_rt = lin.params.iter().filter(|p| is_runtime_param(p)).count();
    bind_runtime_func_params(ctx, &mut ifb, &lin.params, &entry, 2, span)?;
    let zero_span = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    for &(pat_id, expr_id) in &lin.inherited_bindings {
        let bv = lower_expr(ctx, &mut ifb, expr_id)?;
        bind_irrefutable_pattern(ctx, &mut ifb, pat_id, bv, zero_span)?;
    }
    let fwd_vals = entry
        .get(2_usize.saturating_add(declared_rt)..)
        .unwrap_or_default();
    let ext_arg_sets =
        evaluate_external_inherit_args(ctx, &mut ifb, &lin.external_inherits, fwd_vals)?;
    emit_external_parent_cinits(
        &mut ifb,
        self_obj,
        Some(delta_i),
        (&lin.external_inherits, &plan.ext_deltas),
        &ext_arg_sets,
    );
    let slots = &plan.ivar_slots;
    let inits = &lin.initializers;
    run_local_object_initializers(
        ctx,
        &mut ifb,
        self_obj,
        Some(delta_i),
        slots,
        lin.self_pat,
        inits,
    )?;
    let u = ifb.hloml().const_unit();
    let ret = ifb.hloml().ensure_val(u);
    ifb.func_return(&[ret]);
    ctx.module_builder.add_function(ifb.finish());
    saved.restore(ctx);
    Ok(init_sym)
}

/// Rebinds `saved.captures` inside `@<Unit>__cprep_*` / `@<Unit>__cinit_*` by projecting any captured
/// module-level values from `@olang_global_<Unit>_<root_slot>`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active helper [`FunctionBuilder`].
/// * `saved` - Enclosing [`SavedScope`] of the class declaration.
/// * `qual_label` - Dot-separated class path within the unit (`"cls"` or `"Sub.cls"`).
fn reload_class_outer_caps_from_global(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    saved: &SavedScope,
    qual_label: &str,
) {
    if saved.captures.is_empty() {
        saved.enter_sub_fn(ctx, &[]);
        return;
    }
    let unit_sym = sanitize_symbol(&ctx.typed.unit_name);
    let mut parts = qual_label.split('.');
    let root_slot = parts.next().unwrap_or(qual_label);
    let gsym = format!("olang_global_{unit_sym}_{}", sanitize_symbol(root_slot));
    let mut cur_val = fb.hloml().external_call(
        &gsym,
        AttrFlag::Disabled,
        &[],
        MlirType::Hloml(HlomlType::Val),
    );
    let mut cur_sid_opt = ctx.typed.sig_body.modules.get(root_slot).map(|m| m.sig_id);
    for seg in parts {
        let mut slot_pos = 0_usize;
        if let Some(sid) = cur_sid_opt {
            let names = extract_sem_sig_slot_names(&ctx.typed.arena, sid);
            slot_pos = names.iter().position(|s| s == seg).unwrap_or(0);
            cur_sid_opt = match ctx.typed.arena.get_sig(sid) {
                Ok(SemSig::Structure(sb)) => sb.modules.get(seg).map(|m| m.sig_id),
                Ok(SemSig::Functor { .. }) | Err(_) => None,
            };
        }
        let mod_v = fb
            .hloml()
            .coerce_to(cur_val, MlirType::Hloml(HlomlType::Module));
        let idx = fb.hloml().const_int(i64::try_from(slot_pos).unwrap_or(0));
        cur_val = fb
            .hloml()
            .unpack_module(mod_v, idx, MlirType::Hloml(HlomlType::Val));
    }
    let mut reloaded = Vec::with_capacity(saved.captures.len());
    for (idx, (_, orig_v)) in saved.captures.iter().enumerate() {
        let fld_idx = fb
            .hloml()
            .const_int(i64::try_from(idx.saturating_add(2)).unwrap_or(2));
        reloaded.push(fb.hloml().project_field(cur_val, fld_idx, orig_v.ty));
    }
    saved.enter_sub_fn(ctx, &reloaded);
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
fn resolve_class_path_inheritance(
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
fn merge_inherited_members(parent: &ClassDesc, lin: &mut LinearizedClass) {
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
fn instantiate_linearized_object(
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
fn build_object_vtable_and_layout(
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
type SortedVtableAndOcmxMethods = (Vec<(String, i64, i64)>, Vec<OcmxClassMethod>);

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
fn collect_sorted_vtable_and_ocmx_methods(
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
fn populate_external_vtable_methods(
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
fn remap_method_ir_self_slots(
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
fn collect_object_method_free_vars(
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
fn lift_zero_cap_object_method(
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
fn evaluate_external_inherit_args(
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
fn emit_external_parent_cpreps(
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
fn emit_external_parent_cinits(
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
fn run_local_object_initializers(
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
fn ivar_slot_index_ssa(fb: &mut FunctionBuilder, slot: i64, slot_delta: Option<SsaVal>) -> SsaVal {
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
