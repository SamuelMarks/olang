// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Semantic-to-Hloml type translation, declaration metadata registration, and `[@@noalloc]`/`[@@unboxed]` C FFI.

use crate::expr_lower::format_mod_path_flat;
use crate::ocmx_lower::ZeroCapFn;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use crate::wasm_ffi;
use crate::{
    CtorDesc, CtorFlavor, ExternalDesc, FieldDesc, LowerCtx, attrs_have, ocmx_lower, value_name_str,
};
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_sema::types::AtomicFieldFlag;
use olang_sema::types::CtorPayload;
use olang_sema::types::PrimTy;
use olang_sema::types::SemTypeKind;
use olang_sema::types::Ty;
use olang_sema::types::TypeArena;
use olang_sema::types::TypeId;
use olang_sema::types::UnboxedFlag;
use olang_sema::types::builtin_stamps;
use olang_syntax::ast::Attribute;
use olang_syntax::ast::ConstructorArgs;
use olang_syntax::ast::ExceptionDecl;
use olang_syntax::ast::ExceptionDeclKind;
use olang_syntax::ast::ExternalDecl;
use olang_syntax::ast::MutableFlag;
use olang_syntax::ast::ParamLabel;
use olang_syntax::ast::PolyVariantField;
use olang_syntax::ast::QualIdent;
use olang_syntax::ast::TypeDecl;
use olang_syntax::ast::TypeDeclKind;
use olang_syntax::ast::TypeExpr;
use olang_syntax::ast::TypeExtension;
use olang_types::compiler::LowerIdent;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeExprId;
use std::collections::BTreeMap;

/// Maps a semantic [`PrimTy`] to its corresponding [`HlomlType`].
///
/// # Arguments
/// * `prim` - Built-in [`PrimTy`].
///
/// # Returns
/// Matching [`HlomlType`].
pub(super) const fn lower_prim_ty(prim: PrimTy) -> HlomlType {
    match prim {
        PrimTy::Unit => HlomlType::Unit,
        PrimTy::Bool => HlomlType::Bool,
        PrimTy::Char => HlomlType::Char,
        PrimTy::Int => HlomlType::Int,
        PrimTy::Int32 => HlomlType::Int32,
        PrimTy::Int64 => HlomlType::Int64,
        PrimTy::Nativeint => HlomlType::Nativeint,
        PrimTy::Float => HlomlType::Float,
        PrimTy::String => HlomlType::String,
        PrimTy::Bytes => HlomlType::Bytes,
        PrimTy::Exn => HlomlType::Adt,
    }
}

/// Maximum recursion depth when unwrapping nested `[@@unboxed]` nominal single-field wrappers.
pub(super) const MAX_UNBOXED_TYPE_DEPTH: u8 = 16;

/// Extracts the sole inner payload [`TypeId`] of an `[@@unboxed]` single-field record or variant declaration.
///
/// # Arguments
/// * `decl` - Nominal [`olang_sema::types::TypeDeclInfo`].
///
/// # Returns
/// `Some(inner_ty)` when `decl` is `[@@unboxed]` with a single field or single-argument constructor.
pub(super) fn extract_unboxed_decl_inner_type(
    decl: &olang_sema::types::TypeDeclInfo,
) -> Option<TypeId> {
    if decl.unboxed != UnboxedFlag::Unboxed {
        return None;
    }
    match &decl.kind {
        SemTypeKind::Record(flds) if flds.len() == 1 => flds.first().map(|sole| sole.field_ty),
        SemTypeKind::Variant(ctors) if ctors.len() == 1 => {
            ctors.first().and_then(|sole| match &sole.payload {
                CtorPayload::Tuple(tys) if tys.len() == 1 => tys.first().copied(),
                CtorPayload::InlineRecord(flds) if flds.len() == 1 => {
                    flds.first().map(|sole_f| sole_f.field_ty)
                }
                CtorPayload::Nullary | CtorPayload::Tuple(_) | CtorPayload::InlineRecord(_) => None,
            })
        }
        SemTypeKind::Record(_)
        | SemTypeKind::Variant(_)
        | SemTypeKind::Abstract
        | SemTypeKind::Alias(_)
        | SemTypeKind::Open
        | SemTypeKind::External(_) => None,
    }
}

/// Maps a nominal `Ty::Constr` [`StampId`] and type arguments to its [`MlirType`].
///
/// Preserves monomorphic and polymorphic `[@@unboxed]` single-field erasure (`type 'a wrap = Wrap of 'a [@@unboxed]`)
/// by substituting `decl.param_vars -> args` and recursively lowering the underlying payload type.
///
/// # Arguments
/// * `arena` - Semantic [`TypeArena`].
/// * `stamp` - Nominal [`StampId`].
/// * `args` - Applied type arguments.
///
/// # Returns
/// Lowered [`MlirType`].
pub(super) fn lower_constr_stamp(arena: &TypeArena, stamp: StampId, args: &[TypeId]) -> MlirType {
    lower_constr_stamp_with_subst(arena, stamp, args, &BTreeMap::new(), 0)
}

/// Maps a nominal `Ty::Constr` [`StampId`] under active polymorphic parameter substitutions `subst`.
///
/// # Arguments
/// * `arena` - Semantic [`TypeArena`].
/// * `stamp` - Nominal [`StampId`].
/// * `args` - Applied type arguments.
/// * `subst` - Active `TypeVarId -> TypeId` map from outer `[@@unboxed]` declarations.
/// * `depth` - Current `[@@unboxed]` unwrapping recursion depth.
///
/// # Returns
/// Lowered [`MlirType`].
pub(super) fn lower_constr_stamp_with_subst(
    arena: &TypeArena,
    stamp: StampId,
    args: &[TypeId],
    subst: &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
    depth: u8,
) -> MlirType {
    if stamp == builtin_stamps::ARRAY {
        if let Some(&elem) = args.first()
            && lower_type_id_with_subst(arena, elem, subst, depth)
                == MlirType::Hloml(HlomlType::Float)
        {
            return MlirType::Hloml(HlomlType::FloatArray);
        }
        return MlirType::Hloml(HlomlType::Array);
    }
    for (target, hl_ty) in [
        (builtin_stamps::FLOATARRAY, HlomlType::FloatArray),
        (builtin_stamps::IARRAY, HlomlType::Iarray),
        (builtin_stamps::REF, HlomlType::Record),
        (builtin_stamps::LAZY_T, HlomlType::Lazy),
        (builtin_stamps::EFFECT_T, HlomlType::Effect),
        (builtin_stamps::DEEP_CONT, HlomlType::ContDeep),
        (builtin_stamps::SHALLOW_CONT, HlomlType::ContShallow),
        (builtin_stamps::ATOMIC_T, HlomlType::Atomic),
        (builtin_stamps::ATOMIC_LOC, HlomlType::AtomicLoc),
        (builtin_stamps::DOMAIN_T, HlomlType::Domain),
        (builtin_stamps::DLS_KEY, HlomlType::DlsKey),
    ] {
        if stamp == target {
            return MlirType::Hloml(hl_ty);
        }
    }
    let Some(decl) = arena.get_type_decl(stamp) else {
        return MlirType::Hloml(HlomlType::Adt);
    };
    if depth < MAX_UNBOXED_TYPE_DEPTH
        && let Some(inner) = extract_unboxed_decl_inner_type(decl)
    {
        let mut inner_subst = BTreeMap::new();
        for (&pvar, &arg_tid) in decl.param_vars.iter().zip(args.iter()) {
            let root_arg = arena.peel_aliases_and_links(arg_tid);
            let mapped = match arena.get(root_arg) {
                Ok(Ty::Var(v)) => subst.get(v).copied().unwrap_or(arg_tid),
                _ => arg_tid,
            };
            inner_subst.insert(pvar, mapped);
        }
        return lower_type_id_with_subst(arena, inner, &inner_subst, depth.saturating_add(1));
    }
    match &decl.kind {
        SemTypeKind::Record(_) => MlirType::Hloml(HlomlType::Record),
        SemTypeKind::Variant(_) | SemTypeKind::Open => MlirType::Hloml(HlomlType::Adt),
        SemTypeKind::Alias(_) | SemTypeKind::Abstract | SemTypeKind::External(_) => {
            MlirType::Hloml(HlomlType::Val)
        }
    }
}

/// Maps any semantic [`TypeId`] in `arena` to its corresponding `hloml` [`MlirType`].
///
/// # Arguments
/// * `arena` - Semantic [`TypeArena`].
/// * `ty_id` - Semantic [`TypeId`].
///
/// # Returns
/// Concrete or uniform `!hloml.*` [`MlirType`].
#[must_use]
pub fn lower_type_id(arena: &TypeArena, ty_id: TypeId) -> MlirType {
    lower_type_id_with_subst(arena, ty_id, &BTreeMap::new(), 0)
}

/// Maps any semantic [`TypeId`] in `arena` under active `[@@unboxed]` parameter substitutions `subst`.
///
/// # Arguments
/// * `arena` - Semantic [`TypeArena`].
/// * `ty_id` - Semantic [`TypeId`].
/// * `subst` - Active `TypeVarId -> TypeId` map.
/// * `depth` - Current `[@@unboxed]` unwrapping recursion depth.
///
/// # Returns
/// Concrete or uniform `!hloml.*` [`MlirType`].
pub(super) fn lower_type_id_with_subst(
    arena: &TypeArena,
    ty_id: TypeId,
    subst: &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
    depth: u8,
) -> MlirType {
    let root = arena.peel_aliases_and_links(ty_id);
    let Ok(node) = arena.get(root) else {
        return MlirType::Hloml(HlomlType::Val);
    };
    match node {
        Ty::Prim(p) => MlirType::Hloml(lower_prim_ty(*p)),
        Ty::Tuple(_) => MlirType::Hloml(HlomlType::Tuple),
        Ty::Arrow { .. } | Ty::ModArrow { .. } => MlirType::Hloml(HlomlType::Closure),
        Ty::Constr {
            stamp,
            display_name,
            args,
        } => {
            if display_name == "floatarray" || display_name == "Float.Array.t" {
                return MlirType::Hloml(HlomlType::FloatArray);
            }
            lower_constr_stamp_with_subst(arena, *stamp, args, subst, depth)
        }
        Ty::Var(v) => match subst.get(v) {
            Some(&mapped) if depth < MAX_UNBOXED_TYPE_DEPTH => {
                lower_type_id_with_subst(arena, mapped, &BTreeMap::new(), depth.saturating_add(1))
            }
            _ => MlirType::Hloml(HlomlType::Val),
        },
        Ty::PolyVariant(_) => MlirType::Hloml(HlomlType::PolyVar),
        Ty::Object(_) => MlirType::Hloml(HlomlType::Object),
        Ty::Package { .. } => MlirType::Hloml(HlomlType::Module),
        Ty::Poly(_) | Ty::Skolem(_) => MlirType::Hloml(HlomlType::Val),
    }
}

/// Checks whether a [`olang_syntax::ast::RecordFieldDecl`] carries OCaml 5.4 `[@atomic]` (on field or type).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `field` - Surface [`olang_syntax::ast::RecordFieldDecl`].
///
/// # Returns
/// [`AtomicFieldFlag::Atomic`] if annotated with `[@atomic]`, else [`AtomicFieldFlag::Standard`].
pub(super) fn detect_atomic_field(
    ctx: &LowerCtx<'_>,
    field: &olang_syntax::ast::RecordFieldDecl,
) -> AtomicFieldFlag {
    let on_field = attrs_have(&field.attrs, "atomic");
    let on_ty = ctx
        .ast
        .get(field.ty)
        .is_ok_and(|tn| attrs_have(&tn.attrs, "atomic"));
    if on_field || on_ty {
        AtomicFieldFlag::Atomic
    } else {
        AtomicFieldFlag::Standard
    }
}

/// Registers runtime constructor, record-field, `[@@unboxed]`, `[@atomic]`, and `#type` metadata from `decls`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `decls` - Surface [`TypeDecl`] slice.
pub fn register_type_decls_meta(ctx: &mut LowerCtx<'_>, decls: &[TypeDecl]) {
    for decl in decls {
        let unboxed_flag = if attrs_have(&decl.attrs, "unboxed") {
            UnboxedFlag::Unboxed
        } else {
            UnboxedFlag::Boxed
        };
        if let Some(tnode) = decl.manifest.and_then(|mid| ctx.ast.get(mid).ok())
            && let TypeExpr::PolyVariant { fields, .. } = &tnode.kind
        {
            let mut tags = Vec::new();
            for pf in fields {
                match pf {
                    PolyVariantField::Tag { name, .. } => {
                        tags.push(name.as_str().to_owned());
                    }
                    PolyVariantField::Inherit(inh_ty) => {
                        if let Ok(inode) = ctx.ast.get(*inh_ty)
                            && let TypeExpr::Constr { path, .. } = &inode.kind
                            && let Some(inherited) = ctx.poly_type_tags.get(path.name.as_str())
                        {
                            tags.extend(inherited.iter().cloned());
                        }
                    }
                }
            }
            ctx.poly_type_tags
                .insert(decl.name.as_str().to_owned(), tags);
        }
        match &decl.kind {
            TypeDeclKind::Variant(ctors) => {
                register_variant_ctors(ctx, ctors, unboxed_flag);
            }
            TypeDeclKind::Record(flds) => {
                let all_names: Vec<String> =
                    flds.iter().map(|f| f.name.as_str().to_owned()).collect();
                let has_mutable_field = flds.iter().any(|f| {
                    f.mutable_flag == MutableFlag::Mutable
                        || detect_atomic_field(ctx, f) == AtomicFieldFlag::Atomic
                });
                let rec_unboxed = if flds.len() == 1 {
                    unboxed_flag
                } else {
                    UnboxedFlag::Boxed
                };
                let is_flat_float = rec_unboxed == UnboxedFlag::Boxed
                    && !flds.is_empty()
                    && flds.iter().all(|f| {
                        detect_atomic_field(ctx, f) == AtomicFieldFlag::Standard
                            && classify_c_abi_type(ctx, f.ty, None, true, false) == "f64"
                    });
                for (idx, f) in flds.iter().enumerate() {
                    let atomic = detect_atomic_field(ctx, f);
                    ctx.fields.insert(
                        f.name.as_str().to_owned(),
                        FieldDesc {
                            slot_index: i64::try_from(idx).unwrap_or(0),
                            atomic,
                            unboxed: rec_unboxed,
                            has_mutable_field,
                            is_flat_float,
                            all_fields: all_names.clone(),
                        },
                    );
                }
            }
            TypeDeclKind::Abstract | TypeDeclKind::Open | TypeDeclKind::External(_) => {}
        }
    }
}

/// Registers variant constructors and any inline-record fields into `ctx`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `ctors` - Variant [`olang_syntax::ast::ConstructorDecl`] slice.
/// * `unboxed_flag` - Declaration `[@@unboxed]` marker.
pub(super) fn register_variant_ctors(
    ctx: &mut LowerCtx<'_>,
    ctors: &[olang_syntax::ast::ConstructorDecl],
    unboxed_flag: UnboxedFlag,
) {
    let mut nullary_tag: i64 = 0;
    let mut payload_tag: i64 = 0;
    let ctor_unboxed = if ctors.len() == 1 {
        unboxed_flag
    } else {
        UnboxedFlag::Boxed
    };
    for c in ctors {
        let (tag, arity, inline_names) = match &c.args {
            ConstructorArgs::Tuple(tys) if tys.is_empty() => {
                let t = nullary_tag;
                nullary_tag = nullary_tag.saturating_add(1);
                (t, 0, Vec::new())
            }
            ConstructorArgs::Tuple(tys) => {
                let t = payload_tag;
                payload_tag = payload_tag.saturating_add(1);
                (t, tys.len(), Vec::new())
            }
            ConstructorArgs::InlineRecord(flds) => {
                let t = payload_tag;
                payload_tag = payload_tag.saturating_add(1);
                let names: Vec<String> = flds.iter().map(|f| f.name.as_str().to_owned()).collect();
                let has_mutable_field = flds.iter().any(|f| {
                    f.mutable_flag == MutableFlag::Mutable
                        || detect_atomic_field(ctx, f) == AtomicFieldFlag::Atomic
                });
                for (idx, f) in flds.iter().enumerate() {
                    let atomic = detect_atomic_field(ctx, f);
                    ctx.fields.insert(
                        f.name.as_str().to_owned(),
                        FieldDesc {
                            slot_index: i64::try_from(idx).unwrap_or(0),
                            atomic,
                            unboxed: UnboxedFlag::Boxed,
                            has_mutable_field,
                            is_flat_float: false,
                            all_fields: names.clone(),
                        },
                    );
                }
                (t, flds.len(), names)
            }
        };
        ctx.ctors.insert(
            c.name.as_str().to_owned(),
            CtorDesc {
                runtime_tag: tag,
                arity,
                unboxed: ctor_unboxed,
                flavor: CtorFlavor::Adt,
                inline_fields: inline_names,
            },
        );
    }
}

/// Registers extensible constructors (`type _ Effect.t += ...` or `type exn += ...`) in `ctx.ctors`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `ext` - Surface [`TypeExtension`].
pub fn register_type_ext_meta(ctx: &mut LowerCtx<'_>, ext: &TypeExtension) {
    let is_eff = ext.path.name.as_str() == "t"
        && ext
            .path
            .module_path
            .as_ref()
            .is_some_and(|mp| format_mod_path_flat(mp) == "Effect");
    let flavor = if is_eff {
        CtorFlavor::Effect
    } else {
        CtorFlavor::Exn
    };
    for c in &ext.constructors {
        let arity = match &c.args {
            ConstructorArgs::Tuple(ts) => ts.len(),
            ConstructorArgs::InlineRecord(fs) => fs.len(),
        };
        ctx.ctors.insert(
            c.name.as_str().to_owned(),
            CtorDesc {
                runtime_tag: 0,
                arity,
                unboxed: UnboxedFlag::Boxed,
                flavor,
                inline_fields: Vec::new(),
            },
        );
    }
}

/// Registers extensible constructors and emits generative runtime `%fresh_exn_id` stamps when
/// `ctx.dynamic_scope_depth > 0` (e.g. `let module W = struct type _ witness += Tag ... end` in `Type.Id.make`).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `ext` - Surface [`TypeExtension`].
///
/// # Returns
/// Ordered `(constructor_name, stamp_ssa)` pairs to export as dynamic module slots.
pub fn register_type_ext_meta_with_stamps(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    ext: &TypeExtension,
) -> Vec<(String, SsaVal)> {
    register_type_ext_meta(ctx, ext);
    let is_eff = ext.path.name.as_str() == "t"
        && ext
            .path
            .module_path
            .as_ref()
            .is_some_and(|mp| format_mod_path_flat(mp) == "Effect");
    if ctx.dynamic_scope_depth == 0 || is_eff {
        return Vec::new();
    }
    let mut stamps = Vec::with_capacity(ext.constructors.len());
    for c in &ext.constructors {
        let cname = c.name.as_str().to_owned();
        let dyn_id = fb.hloml().external_call(
            "%fresh_exn_id",
            AttrFlag::Enabled,
            &[],
            MlirType::Hloml(HlomlType::Int),
        );
        ctx.val_env.insert(format!("$exn_stamp${cname}"), dyn_id);
        stamps.push((cname, dyn_id));
    }
    stamps
}

/// Registers a standalone `exception` declaration in `ctx.ctors` and emits its generative identity slot.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `exn` - Surface [`ExceptionDecl`].
///
/// # Returns
/// `!hloml.adt` or dynamic stamp [`SsaVal`] for the exception slot.
pub fn register_exception_meta(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    exn: &ExceptionDecl,
) -> SsaVal {
    let (arity, inline_fields) = match &exn.kind {
        ExceptionDeclKind::Constructor {
            args: ConstructorArgs::InlineRecord(flds),
            ..
        } => {
            let names: Vec<String> = flds.iter().map(|f| f.name.as_str().to_owned()).collect();
            let has_mutable_field = flds.iter().any(|f| {
                f.mutable_flag == MutableFlag::Mutable
                    || detect_atomic_field(ctx, f) == AtomicFieldFlag::Atomic
            });
            for (idx, f) in flds.iter().enumerate() {
                ctx.fields.insert(
                    f.name.as_str().to_owned(),
                    FieldDesc {
                        slot_index: i64::try_from(idx).unwrap_or(0),
                        atomic: AtomicFieldFlag::Standard,
                        unboxed: UnboxedFlag::Boxed,
                        has_mutable_field,
                        is_flat_float: false,
                        all_fields: names.clone(),
                    },
                );
            }
            (flds.len(), names)
        }
        ExceptionDeclKind::Constructor {
            args: ConstructorArgs::Tuple(ts),
            ..
        } => (ts.len(), Vec::new()),
        ExceptionDeclKind::Rebind(_) => (1, Vec::new()),
    };
    let ename = exn.name.as_str();
    ctx.ctors.insert(
        ename.to_owned(),
        CtorDesc {
            runtime_tag: 0,
            arity,
            unboxed: UnboxedFlag::Boxed,
            flavor: CtorFlavor::Exn,
            inline_fields,
        },
    );
    if ctx.dynamic_scope_depth > 0 {
        let dyn_id = fb.hloml().external_call(
            "%fresh_exn_id",
            AttrFlag::Enabled,
            &[],
            MlirType::Hloml(HlomlType::Int),
        );
        ctx.val_env.insert(format!("$exn_stamp${ename}"), dyn_id);
        return dyn_id;
    }
    fb.hloml().make_exn(ename, &[])
}

/// Registers an `external` declaration and synthesizes its first-class wrapper closure in `ctx.val_env`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `ext` - Surface [`ExternalDecl`].
///
/// # Returns
/// Pair `(bound_name, closure_val)`.
pub fn register_external_meta(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    ext: &ExternalDecl,
) -> (String, SsaVal) {
    let name = value_name_str(&ext.name);
    let prim = ext
        .primitives
        .last()
        .cloned()
        .unwrap_or_else(|| name.clone());
    let noalloc = if attrs_have(&ext.attrs, "noalloc") {
        AttrFlag::Enabled
    } else {
        AttrFlag::Disabled
    };
    let (arrow_arity, arrow_elig) = classify_external_arrow_arity(ctx, ext.ty);
    let (arity, eligibility) = match prim.as_str() {
        "%identity" | "%opaque" | "%obj_magic" | "%obj_size" | "%obj_tag" | "%obj_is_int"
        | "%field0" | "%field1" | "%raise" | "%raise_notrace" | "%reraise" | "%negint"
        | "%boolnot" | "%bswap16" | "%bswap_int32" | "%bswap_int64" | "%bswap_native" => {
            (1, arrow_elig)
        }
        _ => (arrow_arity, arrow_elig),
    };
    let ret_ty = MlirType::Hloml(HlomlType::Val);
    let sem_sig_ty = ctx
        .typed
        .sig_body
        .values
        .get(&name)
        .map(|sv| sv.scheme.body);
    let explicit_abi = extract_external_c_abi_sig(ctx, ext.ty, sem_sig_ty, &ext.attrs);
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    let (abi_sig, wasm_import, wasm_unit_domain) =
        match wasm_ffi::extract_external_wasm_import(ctx.typed, ctx.ast, ext, &[]) {
            Some((imp, wasm_sig, sole_unit)) => (
                explicit_abi.or(Some(wasm_sig)),
                Some((imp.import_module, imp.import_name)),
                if sole_unit {
                    AttrFlag::Enabled
                } else {
                    AttrFlag::Disabled
                },
            ),
            None => (explicit_abi, None, AttrFlag::Disabled),
        };
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    let (abi_sig, wasm_import, wasm_unit_domain) = (explicit_abi, None, AttrFlag::Disabled);
    let ext_desc = ExternalDesc {
        primitive: prim,
        noalloc,
        arity,
        ret_ty,
        abi_sig,
        wasm_import,
        wasm_unit_domain,
    };
    ctx.externals.insert(name.clone(), ext_desc.clone());
    let stub_sym = ctx.fresh_symbol("ext_wrap");
    let effective_arity = arity.max(1);
    let arg_tys = vec![MlirType::Hloml(HlomlType::Val); effective_arity];
    let mut wrap_fb =
        FunctionBuilder::new(&stub_sym, SymbolVisibility::Private, &arg_tys, &[ret_ty]);
    let call_args: Vec<SsaVal> = if arity == 0 || ext_desc.wasm_unit_domain == AttrFlag::Enabled {
        Vec::new()
    } else {
        wrap_fb.entry_args().to_vec()
    };
    let res = emit_hloml_external_call(&mut wrap_fb, &ext_desc, &call_args, ret_ty);
    wrap_fb.func_return(&[res]);
    ctx.module_builder.add_function(wrap_fb.finish());

    let cl = fb
        .hloml()
        .make_closure(&stub_sym, i64::try_from(effective_arity).unwrap_or(1), &[]);
    let final_elig = if arity == 0 {
        ocmx_lower::DirectEntryEligibility::Ineligible
    } else {
        eligibility
    };
    let z_ext = ZeroCapFn {
        sym: stub_sym,
        leading_opt_labels: Vec::new(),
        semantic_param_tys: arg_tys.clone(),
        param_tys: arg_tys,
        ret_ty,
        eligibility: final_elig,
        defining_ssa_id: Some(cl.id),
        unboxed_worker: None,
    };
    if ctx.dynamic_scope_depth == 0 && !ctx.active_mod_prefix.is_empty() {
        let qual_key = format!("{}.{name}", ctx.active_mod_prefix.join("."));
        ctx.nested_zero_cap_fns.insert(qual_key, z_ext.clone());
    }
    ctx.zero_cap_fns.insert(name.clone(), z_ext);
    ctx.val_env.insert(name.clone(), cl);
    (name, cl)
}

/// Emits `hloml.external_call` carrying optional `@@abi:<sig>` and `[@@wasm_import]` metadata.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `ext` - Resolved [`ExternalDesc`].
/// * `args` - Lowered argument [`SsaVal`]s.
/// * `ret_ty` - Lowered return [`MlirType`].
///
/// # Returns
/// Result [`SsaVal`].
pub(super) fn emit_hloml_external_call(
    fb: &mut FunctionBuilder,
    ext: &ExternalDesc,
    args: &[SsaVal],
    ret_ty: MlirType,
) -> SsaVal {
    let encoded_prim = ext.abi_sig.as_ref().map_or_else(
        || ext.primitive.clone(),
        |sig| format!("{}@@abi:{sig}", ext.primitive),
    );
    if let Some((imp_mod, imp_name)) = &ext.wasm_import {
        let call_ops: &[SsaVal] = if ext.wasm_unit_domain == AttrFlag::Enabled {
            &[]
        } else {
            args
        };
        return fb.emit_op1(
            "hloml.external_call",
            call_ops,
            vec![
                (String::from("primitive"), MlirAttr::Str(encoded_prim)),
                (String::from("noalloc"), MlirAttr::Flag(ext.noalloc)),
                (
                    String::from("wasm_import_module"),
                    MlirAttr::Str(imp_mod.clone()),
                ),
                (
                    String::from("wasm_import_name"),
                    MlirAttr::Str(imp_name.clone()),
                ),
            ],
            ret_ty,
        );
    }
    fb.hloml()
        .external_call(&encoded_prim, ext.noalloc, args, ret_ty)
}

/// Unboxed/untagged C ABI scalar classification.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CScalarKind {
    /// IEEE-754 `double` (`"f64"`).
    Float64,
    /// 32-bit integer (`"i32"`).
    Int32,
    /// 64-bit integer (`"i64"`).
    Int64,
    /// Word-sized native integer (`"nat"`).
    Nativeint,
    /// 63-bit OCaml `int` untagged to `intnat` (`"untagged"`).
    Int63,
}

/// Maps an [`MlirType`] to [`CScalarKind`] when it is an unboxable or untaggable scalar.
///
/// # Arguments
/// * `ty` - Lowered [`MlirType`].
///
/// # Returns
/// `Some(CScalarKind)` for scalar `hloml` types, else `None`.
pub(super) const fn mlir_type_to_c_scalar(ty: MlirType) -> Option<CScalarKind> {
    match ty {
        MlirType::Hloml(HlomlType::Float) => Some(CScalarKind::Float64),
        MlirType::Hloml(HlomlType::Int32) => Some(CScalarKind::Int32),
        MlirType::Hloml(HlomlType::Int64) => Some(CScalarKind::Int64),
        MlirType::Hloml(HlomlType::Nativeint) => Some(CScalarKind::Nativeint),
        MlirType::Hloml(HlomlType::Int) => Some(CScalarKind::Int63),
        MlirType::Hloml(_) | MlirType::Oml(_) | MlirType::Builtin(_) => None,
    }
}

/// Resolves a surface constructor path (`float`, `Float.t`, `Stdlib.Int64.t`, or nominal scalar alias)
/// to its underlying [`CScalarKind`] for C FFI `[@unboxed]` / `[@untagged]` classification.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `path` - Surface [`QualIdent<LowerIdent>`].
///
/// # Returns
/// `Some(CScalarKind)` when `path` denotes an unboxable/untaggable scalar type or alias.
pub(super) fn resolve_surface_c_scalar_type(
    ctx: &LowerCtx<'_>,
    path: &QualIdent<LowerIdent>,
) -> Option<CScalarKind> {
    let tname = path.name.as_str();
    let direct = path.module_path.as_ref().map_or_else(
        || match tname {
            "float" => Some(CScalarKind::Float64),
            "int32" => Some(CScalarKind::Int32),
            "int64" => Some(CScalarKind::Int64),
            "nativeint" => Some(CScalarKind::Nativeint),
            "int" => Some(CScalarKind::Int63),
            _ => None,
        },
        |mp| match (format_mod_path_flat(mp).as_str(), tname) {
            ("Float" | "Stdlib.Float", "t") | ("Stdlib", "float") => Some(CScalarKind::Float64),
            ("Int32" | "Stdlib.Int32", "t") | ("Stdlib", "int32") => Some(CScalarKind::Int32),
            ("Int64" | "Stdlib.Int64", "t") | ("Stdlib", "int64") => Some(CScalarKind::Int64),
            ("Nativeint" | "Stdlib.Nativeint", "t") | ("Stdlib", "nativeint") => {
                Some(CScalarKind::Nativeint)
            }
            ("Int" | "Stdlib.Int", "t") | ("Stdlib", "int") => Some(CScalarKind::Int63),
            _ => None,
        },
    );
    if direct.is_some() {
        return direct;
    }
    for (stamp, decl) in ctx.typed.arena.type_decls_iter() {
        let leaf_name = decl
            .display_name
            .rsplit('.')
            .next()
            .unwrap_or(decl.display_name.as_str());
        if leaf_name == tname && decl.param_vars.is_empty() {
            let lowered = decl.manifest.map_or_else(
                || lower_constr_stamp(&ctx.typed.arena, *stamp, &[]),
                |mid| lower_type_id(&ctx.typed.arena, mid),
            );
            if let Some(kind) = mlir_type_to_c_scalar(lowered) {
                return Some(kind);
            }
        }
    }
    None
}

/// Classifies a single `external` parameter or return [`TypeExprId`] under `[@unboxed]` / `[@untagged]`.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `ty_id` - Surface [`TypeExprId`].
/// * `sem_ty` - Optional semantic [`TypeId`] resolved from the elaborated signature.
/// * `default_unboxed` - Declaration-level `[@@unboxed]` flag.
/// * `default_untagged` - Declaration-level `[@@untagged]` flag.
///
/// # Returns
/// Canonical ABI tag (`"f64"`, `"i32"`, `"i64"`, `"nat"`, `"untagged"`, or `"val"`).
pub(super) fn classify_c_abi_type(
    ctx: &LowerCtx<'_>,
    mut ty_id: TypeExprId,
    sem_ty: Option<TypeId>,
    default_unboxed: bool,
    default_untagged: bool,
) -> &'static str {
    let mut is_unboxed = default_unboxed;
    let mut is_untagged = default_untagged;
    let mut constr_path = None;
    while let Ok(tnode) = ctx.ast.get(ty_id) {
        is_unboxed |= attrs_have(&tnode.attrs, "unboxed");
        is_untagged |= attrs_have(&tnode.attrs, "untagged");
        if let TypeExpr::Alias { ty, .. } | TypeExpr::Poly { body: ty, .. } = &tnode.kind {
            ty_id = *ty;
        } else {
            if let TypeExpr::Constr { path, args } = &tnode.kind
                && args.is_empty()
            {
                constr_path = Some(path.clone());
            }
            break;
        }
    }
    if !is_unboxed && !is_untagged {
        return "val";
    }
    let sem_scalar =
        sem_ty.and_then(|tid| mlir_type_to_c_scalar(lower_type_id(&ctx.typed.arena, tid)));
    let surf_scalar = constr_path
        .as_ref()
        .and_then(|p| resolve_surface_c_scalar_type(ctx, p));
    let Some(scalar) = surf_scalar.or(sem_scalar) else {
        return "val";
    };
    match scalar {
        CScalarKind::Int63 if is_untagged => "untagged",
        CScalarKind::Float64 if is_unboxed => "f64",
        CScalarKind::Int32 if is_unboxed => "i32",
        CScalarKind::Int64 if is_unboxed => "i64",
        CScalarKind::Nativeint if is_unboxed => "nat",
        CScalarKind::Int63
        | CScalarKind::Float64
        | CScalarKind::Int32
        | CScalarKind::Int64
        | CScalarKind::Nativeint => "val",
    }
}

/// Steps one semantic arrow `(domain, codomain)` on `sem_ty`, returning `(Some(domain), Some(codomain))`.
///
/// # Arguments
/// * `arena` - Semantic [`TypeArena`].
/// * `sem_ty` - Optional active semantic arrow [`TypeId`].
///
/// # Returns
/// Pair `(domain_ty, next_codomain_ty)`.
pub(super) fn step_sem_arrow(
    arena: &TypeArena,
    sem_ty: Option<TypeId>,
) -> (Option<TypeId>, Option<TypeId>) {
    let Some(tid) = sem_ty else {
        return (None, None);
    };
    let root = arena.peel_aliases_and_links(tid);
    if let Ok(Ty::Arrow {
        domain, codomain, ..
    }) = arena.get(root)
    {
        (Some(*domain), Some(*codomain))
    } else {
        (None, None)
    }
}

/// Extracts `"arg0,arg1,...->ret"` when an `external` declaration carries `[@unboxed]` or `[@untagged]`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `ty_id` - Surface [`TypeExprId`].
/// * `sem_ty` - Optional semantic arrow [`TypeId`] from `typed.sig_body`.
/// * `item_attrs` - Declaration-level [`Attribute`] slice.
///
/// # Returns
/// `Some(sig_str)` when at least one parameter or return position is unboxed/untagged, else `None`.
pub(super) fn extract_external_c_abi_sig(
    ctx: &LowerCtx<'_>,
    mut ty_id: TypeExprId,
    mut sem_ty: Option<TypeId>,
    item_attrs: &[Attribute],
) -> Option<String> {
    let all_unboxed = attrs_have(item_attrs, "unboxed");
    let all_untagged = attrs_have(item_attrs, "untagged");
    let mut arg_tags = Vec::new();
    while let Ok(node) = ctx.ast.get(ty_id) {
        if let TypeExpr::Arrow {
            domain, codomain, ..
        } = &node.kind
        {
            let (sem_dom, sem_cod) = step_sem_arrow(&ctx.typed.arena, sem_ty);
            arg_tags.push(classify_c_abi_type(
                ctx,
                *domain,
                sem_dom,
                all_unboxed,
                all_untagged,
            ));
            ty_id = *codomain;
            sem_ty = sem_cod;
        } else if let TypeExpr::Poly { body, .. } = &node.kind {
            ty_id = *body;
        } else {
            break;
        }
    }
    let ret_tag = classify_c_abi_type(ctx, ty_id, sem_ty, all_unboxed, all_untagged);
    let any_special = ret_tag != "val" || arg_tags.iter().any(|&t| t != "val");
    any_special.then(|| format!("{}->{ret_tag}", arg_tags.join(",")))
}

/// Counts arrow parameters and checks whether all parameter labels are positional (`Nolabel`)
/// on a surface `TypeExprId` for `external` wrapper generation and `.ocmx` eligibility.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `ty_id` - Surface [`TypeExprId`].
///
/// # Returns
/// Pair `(arrow_arity, DirectEntryEligibility)`.
pub(super) fn classify_external_arrow_arity(
    ctx: &LowerCtx<'_>,
    mut ty_id: TypeExprId,
) -> (usize, ocmx_lower::DirectEntryEligibility) {
    let mut count: usize = 0;
    let mut elig = ocmx_lower::DirectEntryEligibility::Eligible;
    while let Ok(node) = ctx.ast.get(ty_id) {
        match &node.kind {
            TypeExpr::Arrow {
                label, codomain, ..
            } => {
                if !matches!(label, ParamLabel::Nolabel) {
                    elig = ocmx_lower::DirectEntryEligibility::Ineligible;
                }
                count = count.saturating_add(1);
                ty_id = *codomain;
            }
            TypeExpr::Poly { body, .. } => ty_id = *body,
            TypeExpr::Any
            | TypeExpr::Var(_)
            | TypeExpr::Tuple(_)
            | TypeExpr::ModArrow { .. }
            | TypeExpr::Constr { .. }
            | TypeExpr::Object { .. }
            | TypeExpr::ClassPath { .. }
            | TypeExpr::Alias { .. }
            | TypeExpr::PolyVariant { .. }
            | TypeExpr::Package(_)
            | TypeExpr::Extension { .. } => break,
        }
    }
    (count, elig)
}
