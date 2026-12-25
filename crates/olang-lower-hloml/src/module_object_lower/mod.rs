// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Module, functor, `module rec`, OCaml 5.5 modular-explicit, class, and object lowerer.
//!
//! Lowers structures (`hloml.pack_module`), signature ascription slot-thinning coercions
//! (`hloml.unpack_module` + `hloml.pack_module`), applicative and generative functors
//! (`hloml.apply_functor`), `module rec` `CamlinternalMod`-style placeholder initialization,
//! classes with multiple inheritance, immediate objects (`hloml.make_object`), and `{< ... >}`
//! functional object cloning (`hloml.clone_object`).

/// Multiple-inheritance class linearization, shared vtable layout, and Caml-hashed `#method` dispatch.
mod classes_and_objects;
/// Functor chains, submodule slot maps, `open`/`include` bindings, `module rec`, and class metadata export.
///
pub mod sig_coercion;

use crate::LowerCtx;
use crate::closure_lower::lower_let_group;
use crate::lower_expr;
use crate::register_exception_meta;
use crate::register_external_meta;
use crate::register_type_decls_meta;
use crate::register_type_ext_meta_with_stamps;
use olang_codegen::OcmxClassLayout;
use olang_codegen::OcmxClassMethod;
use olang_error::OlangResult;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::SsaVal;
use olang_sema::types::DynamicSlot;
use olang_sema::types::ModuleCoercion;
use olang_sema::types::SemSig;
use olang_syntax::ast::AttrPayload;
use olang_syntax::ast::FuncParam;
use olang_syntax::ast::LocalDeclItem;
use olang_syntax::ast::ModExpr;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::ModType;
use olang_syntax::ast::ModuleBinding;
use olang_syntax::ast::QualIdent;
use olang_syntax::ast::SigItem;
use olang_syntax::ast::StructItem;
use olang_types::compiler::ExprId;
use olang_types::compiler::ModExprId;
use olang_types::compiler::ModTypeId;
use olang_types::compiler::PatId;
use olang_types::compiler::StructItemId;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

pub use self::classes_and_objects::{
    lower_clone_object, lower_immediate_object, lower_new_instance, lower_send_method,
    lower_set_inst_var,
};
pub(crate) use self::sig_coercion::build_sem_sig_submodules;
use self::sig_coercion::{lower_functor_params_chain, lower_rec_modules};
pub use self::sig_coercion::{
    lower_mod_expr, open_module_val_into_env, register_class_decl_meta, resolve_mod_path_val,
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
