// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Record/variant declaration elaboration, cyclic alias & unboxed validation, variance, and injectivity.

use super::TypeChecker;
use super::expr_apply::{collect_free_vars, extract_gadt_ret_args, partition_gadt_vars};
use crate::ocaml55_typing::extract_atomic_field_flag;
use crate::resolve::Namespace;
use crate::types::AtomicFieldFlag;
use crate::types::CtorInfo;
use crate::types::CtorPayload;
use crate::types::FieldInfo;
use crate::types::GadtFlag;
use crate::types::Polarity;
use crate::types::PolyTagSpec;
use crate::types::SemTypeKind;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeDeclInfo;
use crate::types::TypeId;
use crate::types::UnboxedFlag;
use crate::unify::UnifyMode;
use crate::unify::constructor_param_injective;
use crate::unify::constructor_param_variance;
use crate::unify::span_to_site;
use crate::unify::unify;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_error::warnings::OcamlWarningNumber;
use olang_syntax::ast::ConstructorArgs;
use olang_syntax::ast::ConstructorDecl;
use olang_syntax::ast::InjectivityFlag;
use olang_syntax::ast::MutableFlag;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::RecordFieldDecl;
use olang_syntax::ast::TypeDecl;
use olang_syntax::ast::Variance;
use olang_syntax::source_map::SourceMap;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeLevel;
use olang_types::compiler::TypeVarId;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

impl TypeChecker<'_> {
    /// Elaborates the record field list of a `TypeDeclKind::Record` declaration, enforcing `[@atomic]` representation rules.
    ///
    /// # Arguments
    /// * `d` - Enclosing surface [`TypeDecl`].
    /// * `rfields` - Declared [`RecordFieldDecl`] slice.
    /// * `stamp` - Assigned record [`StampId`].
    /// * `param_vars` - Quantified type parameter [`TypeVarId`]s.
    /// * `param_tys` - Type parameter [`TypeId`]s.
    ///
    /// # Returns
    /// Elaborated [`FieldInfo`] vector registered in `self.env`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid field types or `[@atomic]` inside an all-float flat record.
    pub(super) fn elaborate_record_decl_fields(
        &mut self,
        d: &TypeDecl,
        rfields: &[RecordFieldDecl],
        stamp: StampId,
        param_vars: &[TypeVarId],
        param_tys: &[TypeId],
    ) -> OlangResult<Vec<FieldInfo>> {
        let mut fields = Vec::with_capacity(rfields.len());
        for (slot_idx, rf) in rfields.iter().enumerate() {
            let atomic = extract_atomic_field_flag(self, rf, d.span)?;
            let fty = self.lower_type_expr(rf.ty)?;
            let finfo = FieldInfo {
                name: rf.name.as_str().to_owned(),
                owner_stamp: stamp,
                owner_name: d.name.as_str().to_owned(),
                type_params: param_vars.to_vec(),
                owner_args: param_tys.to_vec(),
                field_ty: fty,
                mutability: rf.mutable_flag,
                atomic,
                slot_index: slot_idx,
            };
            let fsym = self.symbols.record_def(
                Namespace::Label,
                rf.name.as_str(),
                Some(self.source_map.resolve_offset(d.span.start())),
                None,
            );
            let f_alerts =
                self.collect_item_alerts_and_docs(&rf.attrs, Some(rf.name.as_str()), d.span);
            self.env.insert_field_with_symbol(finfo.clone(), Some(fsym));
            if !f_alerts.is_empty() {
                self.env
                    .insert_alerts(Namespace::Label, rf.name.as_str(), f_alerts);
            }
            fields.push(finfo);
        }
        let mut all_concrete_float = !fields.is_empty();
        for f in &fields {
            if !self.arena.is_concrete_float(f.field_ty)? {
                all_concrete_float = false;
                break;
            }
        }
        if all_concrete_float && fields.iter().any(|f| f.atomic == AtomicFieldFlag::Atomic) {
            let loc = self.source_map.resolve_offset(d.span.start());
            return Err(OlangError::TypeMismatch {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                expected_ty: String::from("boxed word-sized record representation"),
                actual_ty: format!("all-float flat record '{}'", d.name.as_str()),
                detail: String::from("[@atomic] fields are forbidden in all-float flat records"),
            });
        }
        Ok(fields)
    }

    /// Unifies `constraint 'a = ty` clauses on `d` and records parameter constraints on `stamp`.
    ///
    /// # Arguments
    /// * `d` - Enclosing [`TypeDecl`].
    /// * `stamp` - Assigned [`StampId`].
    /// * `params` - Pair of `(param_vars, param_tys)` slices.
    /// * `manifest` - Optional lowered manifest [`TypeId`].
    /// * `kind` - Elaborated [`SemTypeKind`].
    ///
    /// # Returns
    /// Updated `(manifest, kind)` after re-generalizing constrained parameter variables.
    ///
    /// # Errors
    /// Returns [`OlangError`] if any `constraint` equation fails unification.
    pub(super) fn apply_type_decl_constraints(
        &mut self,
        d: &TypeDecl,
        stamp: StampId,
        params: (&[TypeVarId], &[TypeId]),
        manifest: Option<TypeId>,
        kind: SemTypeKind,
    ) -> OlangResult<(Option<TypeId>, SemTypeKind)> {
        let (param_vars, param_tys) = params;
        for (lhs_id, rhs_id) in &d.constraints {
            let lt = self.lower_type_expr(*lhs_id)?;
            let rt = self.lower_type_expr(*rhs_id)?;
            let site = span_to_site(self.source_map, d.span);
            unify(self.arena, lt, rt, UnifyMode::Standard, &site)?;
        }

        let mut param_constraints = Vec::new();
        let mut final_manifest = manifest;
        let mut final_kind = kind;
        for (idx, (&pv, &pty)) in param_vars.iter().zip(param_tys.iter()).enumerate() {
            if let crate::types::TypeVarState::Link(bound_ty) = self.arena.var_state(pv)? {
                let bound_root = self.arena.repr(bound_ty)?;
                let matches_manifest = match final_manifest {
                    Some(m) => self.arena.repr(m)? == bound_root,
                    None => false,
                };
                self.arena.set_var_state(
                    pv,
                    crate::types::TypeVarState::Unbound {
                        level: TypeLevel::ROOT,
                        weak: crate::types::WeakFlag::Generalizable,
                    },
                )?;
                param_constraints.push((idx, bound_root));
                if matches_manifest {
                    final_manifest = Some(pty);
                    if matches!(final_kind, SemTypeKind::Alias(_)) {
                        final_kind = SemTypeKind::Alias(pty);
                    }
                }
            }
        }
        self.arena
            .set_type_param_constraints(stamp, param_constraints);
        Ok((final_manifest, final_kind))
    }

    /// Elaborates all [`ConstructorDecl`]s of an ADT, GADT, or `+=` type extension.
    ///
    /// Partitions nullary and payload constructors into independent 0-based `runtime_tag` sequences!
    ///
    /// # Arguments
    /// * `cdecls` - Slice of [`ConstructorDecl`]s.
    /// * `owner_stamp` - Owning type [`StampId`].
    /// * `owner_name` - Owning type display name.
    /// * `decl_param_vars` - Type declaration parameter [`TypeVarId`]s.
    /// * `decl_param_tys` - Type declaration parameter [`TypeId`]s.
    ///
    /// # Returns
    /// Vector of elaborated [`CtorInfo`]s.
    ///
    /// # Errors
    /// Returns [`OlangError`] if a GADT return type does not target `owner_stamp`.
    pub(super) fn elaborate_variant_ctors(
        &mut self,
        cdecls: &[ConstructorDecl],
        owner_stamp: StampId,
        owner_name: &str,
        decl_param_vars: &[TypeVarId],
        decl_param_tys: &[TypeId],
    ) -> OlangResult<Vec<CtorInfo>> {
        let saved_tvenv = self.type_var_env.clone();
        let mut const_tag: u16 = 0;
        let mut block_tag: u16 = 0;
        let mut out = Vec::with_capacity(cdecls.len());

        for cd in cdecls {
            let is_gadt = cd.gadt_ret.is_some();
            if is_gadt {
                self.type_var_env.clear();
                for explicit_v in &cd.vars {
                    let (_, vty) = self.arena.fresh_var(TypeLevel::ROOT);
                    self.type_var_env.insert(explicit_v.clone(), vty);
                }
            } else {
                self.type_var_env = saved_tvenv.clone();
            }

            let payload = self.lower_ctor_args(
                &cd.args,
                owner_stamp,
                owner_name,
                decl_param_vars,
                decl_param_tys,
                cd.span,
            )?;
            let runtime_tag = if matches!(payload, CtorPayload::Nullary) {
                let t = const_tag;
                const_tag = const_tag.saturating_add(1);
                t
            } else {
                let t = block_tag;
                block_tag = block_tag.saturating_add(1);
                t
            };

            let (universal_vars, existential_vars, ret_args, gadt_flag) =
                if let Some(ret_id) = cd.gadt_ret {
                    let ret_ty = self.lower_type_expr(ret_id)?;
                    let r_args = extract_gadt_ret_args(
                        self.arena,
                        ret_ty,
                        owner_stamp,
                        self.source_map,
                        cd.span,
                    )?;
                    let (uvs, evs) = partition_gadt_vars(self.arena, &self.type_var_env, &r_args)?;
                    (uvs, evs, r_args, GadtFlag::GeneralizedGadt)
                } else {
                    (
                        decl_param_vars.to_vec(),
                        Vec::new(),
                        decl_param_tys.to_vec(),
                        GadtFlag::StandardAdt,
                    )
                };

            let cinfo = CtorInfo {
                name: cd.name.as_str().to_owned(),
                owner_stamp,
                owner_name: owner_name.to_owned(),
                universal_vars,
                existential_vars,
                payload,
                ret_args,
                gadt_flag,
                runtime_tag,
            };
            if cd.name.as_str() == "()" {
                self.emit_warning(
                    cd.span,
                    OcamlWarningNumber::REDEFINING_UNIT,
                    "this type declaration is defining a new '()' constructor.",
                )?;
            }
            let c_alerts =
                self.collect_item_alerts_and_docs(&cd.attrs, Some(cd.name.as_str()), cd.span);
            let sym = self.symbols.record_def(
                Namespace::Constructor,
                cd.name.as_str(),
                Some(self.source_map.resolve_offset(cd.span.start())),
                None,
            );
            self.env.insert_ctor(cinfo.clone(), Some(sym));
            if !c_alerts.is_empty() {
                self.env
                    .insert_alerts(Namespace::Constructor, cd.name.as_str(), c_alerts);
            }
            out.push(cinfo);
        }
        self.type_var_env = saved_tvenv;
        Ok(out)
    }

    /// Lowers [`ConstructorArgs`] (`Tuple` or `InlineRecord`) into [`CtorPayload`].
    ///
    /// Inline-record fields are scoped strictly to their owning constructor (never inserted into
    /// ambient `self.env.fields`) and forbid `[@atomic]` attributes.
    ///
    /// # Arguments
    /// * `args` - Surface [`ConstructorArgs`].
    /// * `owner_stamp` - Owning type [`StampId`].
    /// * `owner_name` - Owning type display name.
    /// * `param_vars` - Type parameter [`TypeVarId`]s.
    /// * `param_tys` - Type parameter [`TypeId`]s.
    /// * `ctor_span` - Enclosing constructor [`SourceSpan`].
    ///
    /// # Returns
    /// Lowered [`CtorPayload`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid argument type expressions or `[@atomic]` on an inline record.
    pub(super) fn lower_ctor_args(
        &mut self,
        args: &ConstructorArgs,
        owner_stamp: StampId,
        owner_name: &str,
        param_vars: &[TypeVarId],
        param_tys: &[TypeId],
        ctor_span: SourceSpan,
    ) -> OlangResult<CtorPayload> {
        let _ = owner_stamp;
        match args {
            ConstructorArgs::Tuple(tys) => {
                if tys.is_empty() {
                    Ok(CtorPayload::Nullary)
                } else {
                    let mut out = Vec::with_capacity(tys.len());
                    for &tid in tys {
                        out.push(self.lower_type_expr(tid)?);
                    }
                    Ok(CtorPayload::Tuple(out))
                }
            }
            ConstructorArgs::InlineRecord(rfields) => {
                let inline_stamp = self.arena.fresh_stamp();
                self.inline_record_stamps.insert(inline_stamp);
                let mut fields = Vec::with_capacity(rfields.len());
                for (idx, rf) in rfields.iter().enumerate() {
                    if extract_atomic_field_flag(self, rf, ctor_span)? == AtomicFieldFlag::Atomic {
                        let loc = self.source_map.resolve_offset(ctor_span.start());
                        return Err(OlangError::TypeMismatch {
                            file: loc.file,
                            line: loc.line.get(),
                            column: loc.column.get(),
                            expected_ty: String::from("top-level record field"),
                            actual_ty: format!("inline record field '{}'", rf.name.as_str()),
                            detail: String::from(
                                "[@atomic] attribute is forbidden on inline record fields",
                            ),
                        });
                    }
                    let fty = self.lower_type_expr(rf.ty)?;
                    let finfo = FieldInfo {
                        name: rf.name.as_str().to_owned(),
                        owner_stamp: inline_stamp,
                        owner_name: owner_name.to_owned(),
                        type_params: param_vars.to_vec(),
                        owner_args: param_tys.to_vec(),
                        field_ty: fty,
                        mutability: rf.mutable_flag,
                        atomic: AtomicFieldFlag::Standard,
                        slot_index: idx,
                    };
                    fields.push(finfo);
                }
                self.arena.register_type_decl(TypeDeclInfo {
                    stamp: inline_stamp,
                    display_name: owner_name.to_owned(),
                    param_vars: param_vars.to_vec(),
                    variances: vec![Variance::Invariant; param_vars.len()],
                    injectivities: vec![InjectivityFlag::Injective; param_vars.len()],
                    manifest: None,
                    kind: SemTypeKind::Record(fields.clone()),
                    private_flag: PrivateFlag::Public,
                    unboxed: UnboxedFlag::Boxed,
                    local_scope_depth: None,
                });
                Ok(CtorPayload::InlineRecord(fields))
            }
        }
    }
}

/// Validates cycle-freedom, `[@@unboxed]` representation legality, and variance/injectivity on a `type` group.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `decls` - Surface [`TypeDecl`] slice.
/// * `elaborated` - Mutable elaborated [`TypeDeclInfo`] slice (updated in place and in `arena`).
/// * `source_map` - [`SourceMap`] for diagnostics.
///
/// # Errors
/// Returns [`OlangError::CyclicTypeAbbreviation`], [`OlangError::UnboxedAttributeInvalid`], or
/// [`OlangError::InvalidVarianceOrInjectivity`] on unsound declarations.
pub(super) fn validate_and_infer_type_decl_group(
    arena: &mut TypeArena,
    decls: &[TypeDecl],
    elaborated: &mut [TypeDeclInfo],
    source_map: &SourceMap,
) -> OlangResult<()> {
    for (d, info) in decls.iter().zip(elaborated.iter()) {
        if let Some(man) = info.manifest {
            let mut active = BTreeSet::new();
            active.insert(info.stamp);
            if alias_reaches_unguarded_stamp(arena, man, info.stamp, &mut active)? {
                let loc = source_map.resolve_offset(d.span.start());
                return Err(OlangError::CyclicTypeAbbreviation {
                    file: loc.file,
                    line: loc.line.get(),
                    column: loc.column.get(),
                    cycle_path: format!("type abbreviation '{}' is cyclic", info.display_name),
                });
            }
        }
    }
    for (d, info) in decls.iter().zip(elaborated.iter()) {
        if info.unboxed == UnboxedFlag::Unboxed {
            validate_unboxed_type_decl(arena, d, info, source_map)?;
        }
    }
    infer_and_validate_group_variances(arena, decls, elaborated, source_map)?;
    infer_and_validate_group_injectivities(arena, decls, elaborated, source_map)
}

/// Dereferences only [`crate::types::TypeVarState::Link`] chains without expanding type aliases or skolem equations.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty` - Starting [`TypeId`].
///
/// # Returns
/// Unlinked [`TypeId`].
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn deref_var_links_only(arena: &TypeArena, mut ty: TypeId) -> OlangResult<TypeId> {
    for _ in 0..256 {
        if let Ty::Var(v) = arena.get(ty)?
            && let crate::types::TypeVarState::Link(next) = arena.var_state(*v)?
        {
            ty = next;
            continue;
        }
        break;
    }
    Ok(ty)
}

/// Checks whether expanding `ty` reaches `target_stamp` without crossing a contractive row (`PolyVariant`/`Object`).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Current [`TypeId`].
/// * `target_stamp` - Starting abbreviation [`StampId`].
/// * `active_stamps` - Cycle guard over intermediate abbreviation [`StampId`]s.
///
/// # Returns
/// `Ok(true)` if an unguarded cycle back to `target_stamp` exists.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn alias_reaches_unguarded_stamp(
    arena: &mut TypeArena,
    ty: TypeId,
    target_stamp: StampId,
    active_stamps: &mut BTreeSet<StampId>,
) -> OlangResult<bool> {
    let root = deref_var_links_only(arena, ty)?;
    match arena.get(root)?.clone() {
        Ty::Prim(_)
        | Ty::Var(_)
        | Ty::Skolem(_)
        | Ty::PolyVariant(_)
        | Ty::Object(_)
        | Ty::Poly(_) => Ok(false),
        Ty::Tuple(items) => {
            for (_, sub) in items {
                if alias_reaches_unguarded_stamp(arena, sub, target_stamp, active_stamps)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Ty::Arrow {
            domain, codomain, ..
        } => Ok(
            alias_reaches_unguarded_stamp(arena, domain, target_stamp, active_stamps)?
                || alias_reaches_unguarded_stamp(arena, codomain, target_stamp, active_stamps)?,
        ),
        Ty::ModArrow { codomain, .. } => {
            alias_reaches_unguarded_stamp(arena, codomain, target_stamp, active_stamps)
        }
        Ty::Package { constraints, .. } => {
            for (_, ct) in constraints {
                if alias_reaches_unguarded_stamp(arena, ct, target_stamp, active_stamps)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Ty::Constr { stamp, args, .. } => {
            if stamp == target_stamp {
                return Ok(true);
            }
            if let Some(expanded) = arena.expand_manifest_including_private(stamp, &args)? {
                if !active_stamps.insert(stamp) {
                    return Ok(false);
                }
                let hit =
                    alias_reaches_unguarded_stamp(arena, expanded, target_stamp, active_stamps)?;
                active_stamps.remove(&stamp);
                return Ok(hit);
            }
            for a in args {
                if alias_reaches_unguarded_stamp(arena, a, target_stamp, active_stamps)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
    }
}

/// Validates OCaml `[@@unboxed]` legality (single non-mutable record field or 1-ctor 1-arg variant, non-cyclic).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `decl` - Surface [`TypeDecl`].
/// * `info` - Elaborated [`TypeDeclInfo`].
/// * `source_map` - [`SourceMap`].
///
/// # Errors
/// Returns [`OlangError::UnboxedAttributeInvalid`] if `[@@unboxed]` is illegal or cyclic.
pub(super) fn validate_unboxed_type_decl(
    arena: &mut TypeArena,
    decl: &TypeDecl,
    info: &TypeDeclInfo,
    source_map: &SourceMap,
) -> OlangResult<()> {
    let loc = source_map.resolve_offset(decl.span.start());
    let bad = |reason: &str| OlangError::UnboxedAttributeInvalid {
        file: loc.file.clone(),
        line: loc.line.get(),
        column: loc.column.get(),
        type_name: info.display_name.clone(),
        reason: String::from(reason),
    };
    let inner_ty = match &info.kind {
        SemTypeKind::Record(fields) => match fields.as_slice() {
            [only] if only.mutability == MutableFlag::Immutable => only.field_ty,
            [_] => return Err(bad("[@@unboxed] record field cannot be mutable")),
            _ => return Err(bad("[@@unboxed] record must have exactly one field")),
        },
        SemTypeKind::Variant(ctors) => match ctors.as_slice() {
            [only_ctor] => match &only_ctor.payload {
                CtorPayload::Tuple(tys) => match tys.as_slice() {
                    [only_ty] => *only_ty,
                    _ => {
                        return Err(bad(
                            "[@@unboxed] variant constructor must take exactly one argument",
                        ));
                    }
                },
                CtorPayload::InlineRecord(ifields) => match ifields.as_slice() {
                    [only_f] if only_f.mutability == MutableFlag::Immutable => only_f.field_ty,
                    [_] => return Err(bad("[@@unboxed] inline record field cannot be mutable")),
                    _ => {
                        return Err(bad("[@@unboxed] inline record must have exactly one field"));
                    }
                },
                CtorPayload::Nullary => {
                    return Err(bad(
                        "[@@unboxed] variant constructor cannot be nullary (must wrap one field)",
                    ));
                }
            },
            _ => return Err(bad("[@@unboxed] variant must have exactly one constructor")),
        },
        SemTypeKind::Abstract
        | SemTypeKind::Alias(_)
        | SemTypeKind::Open
        | SemTypeKind::External(_) => {
            return Err(bad(
                "[@@unboxed] is only valid on single-field records or single-constructor variants",
            ));
        }
    };
    let mut visited = BTreeSet::new();
    visited.insert(info.stamp);
    if unboxed_chain_reaches_stamp(arena, inner_ty, info.stamp, &mut visited)? {
        return Err(bad("[@@unboxed] representation is cyclic"));
    }
    Ok(())
}

/// Follows aliases and `[@@unboxed]` single-field wrappers from `ty` to detect unboxed representation cycles.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Wrapped inner [`TypeId`].
/// * `target` - Root `[@@unboxed]` [`StampId`].
/// * `visited` - Cycle guard set.
///
/// # Returns
/// `Ok(true)` if peeling aliases and `[@@unboxed]` wrappers reaches `target`.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn unboxed_chain_reaches_stamp(
    arena: &mut TypeArena,
    ty: TypeId,
    target: StampId,
    visited: &mut BTreeSet<StampId>,
) -> OlangResult<bool> {
    let root = deref_var_links_only(arena, ty)?;
    let Ty::Constr { stamp, args, .. } = arena.get(root)?.clone() else {
        return Ok(false);
    };
    if stamp == target {
        return Ok(true);
    }
    if !visited.insert(stamp) {
        return Ok(false);
    }
    if let Some(exp) = arena.expand_manifest_including_private(stamp, &args)? {
        return unboxed_chain_reaches_stamp(arena, exp, target, visited);
    }
    let Some(decl) = arena
        .get_type_decl(stamp)
        .cloned()
        .filter(|d| d.unboxed == UnboxedFlag::Unboxed)
    else {
        return Ok(false);
    };
    let raw_inner = match &decl.kind {
        SemTypeKind::Record(fs) => fs.first().map(|f| f.field_ty),
        SemTypeKind::Variant(cs) => cs.first().and_then(|c| match &c.payload {
            CtorPayload::Tuple(ts) => ts.first().copied(),
            CtorPayload::InlineRecord(fs) => fs.first().map(|f| f.field_ty),
            CtorPayload::Nullary => None,
        }),
        SemTypeKind::Abstract
        | SemTypeKind::Alias(_)
        | SemTypeKind::Open
        | SemTypeKind::External(_) => None,
    };
    let Some(inner) = raw_inner else {
        return Ok(false);
    };
    let mut subst = BTreeMap::new();
    for (&pv, &at) in decl.param_vars.iter().zip(args.iter()) {
        subst.insert(pv, at);
    }
    let inst = arena.substitute_vars(inner, &subst, &mut BTreeMap::new(), &mut BTreeMap::new())?;
    unboxed_chain_reaches_stamp(arena, inst, target, visited)
}

/// Fixed-point variance inference and `+`/`-` annotation validation across a `type` declaration group.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `decls` - Surface [`TypeDecl`] slice.
/// * `elaborated` - Mutable elaborated [`TypeDeclInfo`] slice.
/// * `source_map` - [`SourceMap`].
///
/// # Errors
/// Returns [`OlangError::InvalidVarianceOrInjectivity`] when `+` or `-` contradicts actual parameter polarity.
pub(super) fn infer_and_validate_group_variances(
    arena: &TypeArena,
    decls: &[TypeDecl],
    elaborated: &mut [TypeDeclInfo],
    source_map: &SourceMap,
) -> OlangResult<()> {
    let mut group_pols: BTreeMap<(StampId, usize), (bool, bool)> = BTreeMap::new();
    for info in elaborated.iter() {
        let is_opaque = matches!(info.kind, SemTypeKind::Abstract) && info.manifest.is_none();
        if !is_opaque {
            for idx in 0..info.param_vars.len() {
                group_pols.insert((info.stamp, idx), (false, false));
            }
        }
    }

    for _ in 0..=elaborated.len() {
        let mut changed = false;
        for info in elaborated.iter() {
            if matches!(info.kind, SemTypeKind::Abstract) {
                continue;
            }
            let obs = compute_decl_param_polarities(arena, info, &group_pols)?;
            for (idx, &pair) in obs.iter().enumerate() {
                let entry = group_pols
                    .entry((info.stamp, idx))
                    .or_insert((false, false));
                let merged = (entry.0 || pair.0, entry.1 || pair.1);
                if *entry != merged {
                    *entry = merged;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    for (d, info) in decls.iter().zip(elaborated.iter_mut()) {
        if matches!(info.kind, SemTypeKind::Abstract) {
            continue;
        }
        for ((idx, param), slot) in d.params.iter().enumerate().zip(info.variances.iter_mut()) {
            let (has_pos, has_neg) = group_pols
                .get(&(info.stamp, idx))
                .copied()
                .unwrap_or((false, false));
            match param.variance {
                Variance::Covariant if has_neg => {
                    let loc = source_map.resolve_offset(d.span.start());
                    return Err(OlangError::InvalidVarianceOrInjectivity {
                        file: loc.file,
                        line: loc.line.get(),
                        column: loc.column.get(),
                        type_name: info.display_name.clone(),
                        reason: format!(
                            "covariant '+' parameter {} occurs in contravariant or invariant position",
                            idx.saturating_add(1)
                        ),
                    });
                }
                Variance::Contravariant if has_pos => {
                    let loc = source_map.resolve_offset(d.span.start());
                    return Err(OlangError::InvalidVarianceOrInjectivity {
                        file: loc.file,
                        line: loc.line.get(),
                        column: loc.column.get(),
                        type_name: info.display_name.clone(),
                        reason: format!(
                            "contravariant '-' parameter {} occurs in covariant or invariant position",
                            idx.saturating_add(1)
                        ),
                    });
                }
                Variance::Bivariant if has_pos || has_neg => {
                    let loc = source_map.resolve_offset(d.span.start());
                    return Err(OlangError::InvalidVarianceOrInjectivity {
                        file: loc.file,
                        line: loc.line.get(),
                        column: loc.column.get(),
                        type_name: info.display_name.clone(),
                        reason: format!(
                            "bivariant '+-' phantom parameter {} occurs in type definition body",
                            idx.saturating_add(1)
                        ),
                    });
                }
                Variance::Invariant
                | Variance::Covariant
                | Variance::Contravariant
                | Variance::Bivariant => {}
            }
            *slot = match (has_pos, has_neg) {
                (false, false) => Variance::Bivariant,
                (true, false) => Variance::Covariant,
                (false, true) => Variance::Contravariant,
                (true, true) => Variance::Invariant,
            };
        }
    }
    Ok(())
}

/// Computes observed `(has_pos, has_neg)` polarities for each parameter of `info`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `info` - Target [`TypeDeclInfo`].
/// * `group_pols` - Current fixed-point polarity map for the active declaration group.
///
/// # Returns
/// Vector of `(has_pos, has_neg)` booleans aligned with `info.param_vars`.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn compute_decl_param_polarities(
    arena: &TypeArena,
    info: &TypeDeclInfo,
    group_pols: &BTreeMap<(StampId, usize), (bool, bool)>,
) -> OlangResult<Vec<(bool, bool)>> {
    let mut var_pols: BTreeMap<TypeVarId, (bool, bool)> = info
        .param_vars
        .iter()
        .map(|&v| (v, (false, false)))
        .collect();
    if let Some(man) = info.manifest {
        acc_type_polarities(
            arena,
            man,
            Polarity::Covariant,
            group_pols,
            &mut var_pols,
            &mut BTreeSet::new(),
        )?;
    }
    match &info.kind {
        SemTypeKind::Record(fields) => {
            for f in fields {
                let pol = if f.mutability == MutableFlag::Mutable {
                    Polarity::Invariant
                } else {
                    Polarity::Covariant
                };
                acc_type_polarities(
                    arena,
                    f.field_ty,
                    pol,
                    group_pols,
                    &mut var_pols,
                    &mut BTreeSet::new(),
                )?;
            }
        }
        SemTypeKind::Variant(ctors) => {
            for c in ctors {
                acc_ctor_polarities(arena, info, c, group_pols, &mut var_pols)?;
            }
        }
        SemTypeKind::Abstract
        | SemTypeKind::Alias(_)
        | SemTypeKind::Open
        | SemTypeKind::External(_) => {}
    }
    Ok(info
        .param_vars
        .iter()
        .map(|v| var_pols.get(v).copied().unwrap_or((false, false)))
        .collect())
}

/// Accumulates parameter polarities contributed by one variant/GADT constructor `ctor`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `info` - Enclosing [`TypeDeclInfo`].
/// * `ctor` - [`CtorInfo`].
/// * `group_pols` - Active declaration group polarities.
/// * `var_pols` - Output `TypeVarId -> (has_pos, has_neg)` map.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn acc_ctor_polarities(
    arena: &TypeArena,
    info: &TypeDeclInfo,
    ctor: &CtorInfo,
    group_pols: &BTreeMap<(StampId, usize), (bool, bool)>,
    var_pols: &mut BTreeMap<TypeVarId, (bool, bool)>,
) -> OlangResult<()> {
    if ctor.gadt_flag == GadtFlag::GeneralizedGadt {
        let mut per_arg_vars: Vec<BTreeSet<TypeVarId>> = Vec::with_capacity(ctor.ret_args.len());
        for &ra in &ctor.ret_args {
            let mut fvs = BTreeSet::new();
            collect_free_vars(arena, ra, &mut fvs, &mut BTreeSet::new())?;
            per_arg_vars.push(fvs);
        }
        let mut gadt_map: BTreeMap<TypeVarId, (bool, bool)> = BTreeMap::new();
        let mut idx_to_uv: Vec<Option<TypeVarId>> = Vec::with_capacity(info.param_vars.len());
        for (idx, &ra) in ctor.ret_args.iter().enumerate() {
            let rroot = arena.repr(ra)?;
            let shared_elsewhere = |uv: TypeVarId| -> bool {
                per_arg_vars
                    .iter()
                    .enumerate()
                    .any(|(j, fvs)| j != idx && fvs.contains(&uv))
            };
            if let Ty::Var(uv) = arena.get(rroot)?
                && !shared_elsewhere(*uv)
            {
                gadt_map.insert(*uv, (false, false));
                idx_to_uv.push(Some(*uv));
            } else {
                idx_to_uv.push(None);
            }
        }
        acc_payload_polarities(arena, &ctor.payload, group_pols, &mut gadt_map)?;
        for (idx, &pvar) in info.param_vars.iter().enumerate() {
            let pol_pair = idx_to_uv
                .get(idx)
                .copied()
                .flatten()
                .map_or((true, true), |uv| {
                    gadt_map.get(&uv).copied().unwrap_or((false, false))
                });
            let entry = var_pols.entry(pvar).or_insert((false, false));
            entry.0 |= pol_pair.0;
            entry.1 |= pol_pair.1;
        }
        return Ok(());
    }
    acc_payload_polarities(arena, &ctor.payload, group_pols, var_pols)
}

/// Accumulates polarities across a [`CtorPayload`].
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `payload` - [`CtorPayload`].
/// * `group_pols` - Active declaration group polarities.
/// * `var_pols` - Output `TypeVarId -> (has_pos, has_neg)` map.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn acc_payload_polarities(
    arena: &TypeArena,
    payload: &CtorPayload,
    group_pols: &BTreeMap<(StampId, usize), (bool, bool)>,
    var_pols: &mut BTreeMap<TypeVarId, (bool, bool)>,
) -> OlangResult<()> {
    match payload {
        CtorPayload::Nullary => Ok(()),
        CtorPayload::Tuple(tys) => {
            for &t in tys {
                acc_type_polarities(
                    arena,
                    t,
                    Polarity::Covariant,
                    group_pols,
                    var_pols,
                    &mut BTreeSet::new(),
                )?;
            }
            Ok(())
        }
        CtorPayload::InlineRecord(fields) => {
            for f in fields {
                let pol = if f.mutability == MutableFlag::Mutable {
                    Polarity::Invariant
                } else {
                    Polarity::Covariant
                };
                acc_type_polarities(
                    arena,
                    f.field_ty,
                    pol,
                    group_pols,
                    var_pols,
                    &mut BTreeSet::new(),
                )?;
            }
            Ok(())
        }
    }
}

/// Recursively walks `ty` at `cur_pol` recording `(has_pos, has_neg)` occurrences for parameters in `var_pols`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty` - Inspected [`TypeId`].
/// * `cur_pol` - Current [`Polarity`].
/// * `group_pols` - Active group `(stamp, idx) -> (has_pos, has_neg)`.
/// * `var_pols` - Output parameter polarity accumulator.
/// * `visited` - Coinductive `(TypeId, u8)` cycle guard.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn acc_type_polarities(
    arena: &TypeArena,
    ty: TypeId,
    cur_pol: Polarity,
    group_pols: &BTreeMap<(StampId, usize), (bool, bool)>,
    var_pols: &mut BTreeMap<TypeVarId, (bool, bool)>,
    visited: &mut BTreeSet<(TypeId, u8)>,
) -> OlangResult<()> {
    let root = arena.repr(ty)?;
    let ptag = match cur_pol {
        Polarity::Covariant => 0,
        Polarity::Contravariant => 1,
        Polarity::Invariant => 2,
    };
    if !visited.insert((root, ptag)) {
        return Ok(());
    }
    match arena.get(root)? {
        Ty::Var(v) => {
            if let Some(slot) = var_pols.get_mut(v) {
                match cur_pol {
                    Polarity::Covariant => slot.0 = true,
                    Polarity::Contravariant => slot.1 = true,
                    Polarity::Invariant => {
                        slot.0 = true;
                        slot.1 = true;
                    }
                }
            }
            Ok(())
        }
        Ty::Prim(_) | Ty::Skolem(_) => Ok(()),
        Ty::Tuple(items) => {
            for (_, sub) in items {
                acc_type_polarities(arena, *sub, cur_pol, group_pols, var_pols, visited)?;
            }
            Ok(())
        }
        Ty::Arrow {
            domain, codomain, ..
        } => {
            acc_type_polarities(
                arena,
                *domain,
                cur_pol.flip(),
                group_pols,
                var_pols,
                visited,
            )?;
            acc_type_polarities(arena, *codomain, cur_pol, group_pols, var_pols, visited)
        }
        Ty::ModArrow { codomain, .. } => {
            acc_type_polarities(arena, *codomain, cur_pol, group_pols, var_pols, visited)
        }
        Ty::Poly(scheme) => {
            acc_type_polarities(arena, scheme.body, cur_pol, group_pols, var_pols, visited)
        }
        Ty::Constr { stamp, args, .. } => acc_constr_arg_polarities(
            arena,
            (*stamp, args),
            cur_pol,
            group_pols,
            var_pols,
            visited,
        ),
        Ty::PolyVariant(rid) => {
            acc_poly_row_polarities(arena, *rid, cur_pol, group_pols, var_pols, visited)
        }
        Ty::Object(oid) => {
            let (_, row) = arena.repr_obj_row(*oid)?;
            for entry in row.methods.values() {
                acc_type_polarities(arena, entry.ty, cur_pol, group_pols, var_pols, visited)?;
            }
            Ok(())
        }
        Ty::Package { constraints, .. } => {
            for (_, ct) in constraints {
                acc_type_polarities(
                    arena,
                    *ct,
                    Polarity::Invariant,
                    group_pols,
                    var_pols,
                    visited,
                )?;
            }
            Ok(())
        }
    }
}

/// Accumulates parameter polarities across the type arguments of a [`Ty::Constr`] application.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `constr` - Pair `(stamp, args)` of the applied type constructor and its argument slice.
/// * `cur_pol` - Enclosing [`Polarity`].
/// * `group_pols` - Active declaration group `(stamp, idx) -> (has_pos, has_neg)` map.
/// * `var_pols` - Output parameter polarity accumulator.
/// * `visited` - Coinductive `(TypeId, u8)` cycle guard.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn acc_constr_arg_polarities(
    arena: &TypeArena,
    constr: (StampId, &[TypeId]),
    cur_pol: Polarity,
    group_pols: &BTreeMap<(StampId, usize), (bool, bool)>,
    var_pols: &mut BTreeMap<TypeVarId, (bool, bool)>,
    visited: &mut BTreeSet<(TypeId, u8)>,
) -> OlangResult<()> {
    let (stamp, args) = constr;
    for (idx, &arg) in args.iter().enumerate() {
        if let Some(&(gp, gn)) = group_pols.get(&(stamp, idx)) {
            if gp {
                acc_type_polarities(arena, arg, cur_pol, group_pols, var_pols, visited)?;
            }
            if gn {
                acc_type_polarities(arena, arg, cur_pol.flip(), group_pols, var_pols, visited)?;
            }
        } else {
            let param_v = constructor_param_variance(arena, stamp, idx);
            if param_v == Variance::Bivariant {
                continue;
            }
            let child_pol = match param_v {
                Variance::Covariant | Variance::Bivariant => cur_pol,
                Variance::Contravariant => cur_pol.flip(),
                Variance::Invariant => Polarity::Invariant,
            };
            acc_type_polarities(arena, arg, child_pol, group_pols, var_pols, visited)?;
        }
    }
    Ok(())
}

/// Accumulates parameter polarities across all tag payloads of a polymorphic variant row `rid`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `rid` - [`crate::types::PolyRowId`].
/// * `cur_pol` - Current [`Polarity`].
/// * `group_pols` - Active declaration group polarities.
/// * `var_pols` - Output parameter polarity accumulator.
/// * `visited` - Coinductive cycle guard.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
pub(super) fn acc_poly_row_polarities(
    arena: &TypeArena,
    rid: crate::types::PolyRowId,
    cur_pol: Polarity,
    group_pols: &BTreeMap<(StampId, usize), (bool, bool)>,
    var_pols: &mut BTreeMap<TypeVarId, (bool, bool)>,
    visited: &mut BTreeSet<(TypeId, u8)>,
) -> OlangResult<()> {
    let (_, row) = arena.repr_poly_row(rid)?;
    for spec in row.tags.values() {
        match spec {
            PolyTagSpec::Nullary => {}
            PolyTagSpec::Single(p) => {
                acc_type_polarities(arena, *p, cur_pol, group_pols, var_pols, visited)?;
            }
            PolyTagSpec::Conjunctive { payloads, .. } => {
                for p in payloads {
                    acc_type_polarities(arena, *p, cur_pol, group_pols, var_pols, visited)?;
                }
            }
        }
    }
    Ok(())
}

/// Infers parameter injectivity and validates explicit `!` annotations across `elaborated`, updating `arena`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `decls` - Surface [`TypeDecl`] slice.
/// * `elaborated` - Mutable [`TypeDeclInfo`] slice.
/// * `source_map` - [`SourceMap`].
///
/// # Errors
/// Returns [`OlangError::InvalidVarianceOrInjectivity`] if `!` is written on a non-injective type abbreviation.
pub(super) fn infer_and_validate_group_injectivities(
    arena: &mut TypeArena,
    decls: &[TypeDecl],
    elaborated: &mut [TypeDeclInfo],
    source_map: &SourceMap,
) -> OlangResult<()> {
    let mut group_inj: BTreeMap<(StampId, usize), bool> = BTreeMap::new();
    for info in elaborated.iter() {
        let init_val = match &info.kind {
            SemTypeKind::Variant(_)
            | SemTypeKind::Record(_)
            | SemTypeKind::Open
            | SemTypeKind::External(_) => Some(true),
            SemTypeKind::Abstract => None,
            SemTypeKind::Alias(_) => Some(false),
        };
        if let Some(flag) = init_val {
            for idx in 0..info.param_vars.len() {
                group_inj.insert((info.stamp, idx), flag);
            }
        }
    }

    for _ in 0..=elaborated.len() {
        let mut changed = false;
        for info in elaborated.iter() {
            let SemTypeKind::Alias(man) = info.kind else {
                continue;
            };
            let mut inj_vars = BTreeSet::new();
            collect_injective_vars(arena, man, &group_inj, &mut inj_vars, &mut BTreeSet::new())?;
            for (idx, &pvar) in info.param_vars.iter().enumerate() {
                if inj_vars.contains(&pvar)
                    && !group_inj.get(&(info.stamp, idx)).copied().unwrap_or(true)
                {
                    group_inj.insert((info.stamp, idx), true);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    apply_and_validate_group_injectivities(arena, decls, elaborated, &group_inj, source_map)
}

/// Validates explicit `!` annotations against `group_inj` and writes inferred injectivities into `arena`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `decls` - Surface [`TypeDecl`] slice.
/// * `elaborated` - Mutable [`TypeDeclInfo`] slice.
/// * `group_inj` - Fixed-point `(StampId, usize) -> bool` injectivity map.
/// * `source_map` - [`SourceMap`].
///
/// # Errors
/// Returns [`OlangError::InvalidVarianceOrInjectivity`] if `!` is declared on a non-injective parameter.
pub(super) fn apply_and_validate_group_injectivities(
    arena: &mut TypeArena,
    decls: &[TypeDecl],
    elaborated: &mut [TypeDeclInfo],
    group_inj: &BTreeMap<(StampId, usize), bool>,
    source_map: &SourceMap,
) -> OlangResult<()> {
    for (d, info) in decls.iter().zip(elaborated.iter_mut()) {
        match &info.kind {
            SemTypeKind::Variant(_)
            | SemTypeKind::Record(_)
            | SemTypeKind::Open
            | SemTypeKind::External(_) => {
                info.injectivities = vec![InjectivityFlag::Injective; info.param_vars.len()];
            }
            SemTypeKind::Abstract => {}
            SemTypeKind::Alias(_) => {
                for ((idx, param), slot) in d
                    .params
                    .iter()
                    .enumerate()
                    .zip(info.injectivities.iter_mut())
                {
                    let is_inj = group_inj.get(&(info.stamp, idx)).copied().unwrap_or(false);
                    if param.injectivity == InjectivityFlag::Injective && !is_inj {
                        let loc = source_map.resolve_offset(d.span.start());
                        return Err(OlangError::InvalidVarianceOrInjectivity {
                            file: loc.file,
                            line: loc.line.get(),
                            column: loc.column.get(),
                            type_name: info.display_name.clone(),
                            reason: format!(
                                "parameter {} is marked injective ('!') but does not appear at an injective position",
                                idx.saturating_add(1)
                            ),
                        });
                    }
                    *slot = if is_inj {
                        InjectivityFlag::Injective
                    } else {
                        InjectivityFlag::NonInjective
                    };
                }
            }
        }
        arena.register_type_decl(info.clone());
    }
    Ok(())
}

/// Collects [`TypeVarId`]s appearing at injective positions inside `ty`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty` - Inspected [`TypeId`].
/// * `group_inj` - Current fixed-point injectivity map for the active declaration group.
/// * `out` - Destination injective [`TypeVarId`] set.
/// * `visited` - Cycle guard set.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn collect_injective_vars(
    arena: &TypeArena,
    ty: TypeId,
    group_inj: &BTreeMap<(StampId, usize), bool>,
    out: &mut BTreeSet<TypeVarId>,
    visited: &mut BTreeSet<TypeId>,
) -> OlangResult<()> {
    let root = arena.repr(ty)?;
    if !visited.insert(root) {
        return Ok(());
    }
    match arena.get(root)?.clone() {
        Ty::Var(v) => {
            out.insert(v);
        }
        Ty::Prim(_) | Ty::Skolem(_) => {}
        Ty::Tuple(items) => {
            for (_, sub) in items {
                collect_injective_vars(arena, sub, group_inj, out, visited)?;
            }
        }
        Ty::Arrow {
            domain, codomain, ..
        } => {
            collect_injective_vars(arena, domain, group_inj, out, visited)?;
            collect_injective_vars(arena, codomain, group_inj, out, visited)?;
        }
        Ty::ModArrow { codomain, .. } => {
            collect_injective_vars(arena, codomain, group_inj, out, visited)?;
        }
        Ty::Poly(scheme) => collect_injective_vars(arena, scheme.body, group_inj, out, visited)?,
        Ty::Constr { stamp, args, .. } => {
            for (idx, arg) in args.into_iter().enumerate() {
                let param_inj = group_inj
                    .get(&(stamp, idx))
                    .copied()
                    .unwrap_or_else(|| constructor_param_injective(arena, stamp, idx));
                if param_inj {
                    collect_injective_vars(arena, arg, group_inj, out, visited)?;
                }
            }
        }
        Ty::PolyVariant(rid) => {
            for spec in arena.repr_poly_row(rid)?.1.tags.values() {
                match spec {
                    PolyTagSpec::Nullary => {}
                    PolyTagSpec::Single(p) => {
                        collect_injective_vars(arena, *p, group_inj, out, visited)?;
                    }
                    PolyTagSpec::Conjunctive { payloads, .. } => {
                        for p in payloads {
                            collect_injective_vars(arena, *p, group_inj, out, visited)?;
                        }
                    }
                }
            }
        }
        Ty::Object(oid) => {
            for entry in arena.repr_obj_row(oid)?.1.methods.values() {
                collect_injective_vars(arena, entry.ty, group_inj, out, visited)?;
            }
        }
        Ty::Package { constraints, .. } => {
            for (_, ct) in constraints {
                collect_injective_vars(arena, ct, group_inj, out, visited)?;
            }
        }
    }
    Ok(())
}
