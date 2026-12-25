// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! TypeArena manifest expansion, variable substitution, instantiation, and unskolemization.

use super::sigs_and_decls::{CtorPayload, SemTypeKind};
use super::{
    ObjMethodEntry, ObjRowId, ObjRowState, PolyRowId, PolyRowState, PolyTagSpec, PrimTy, SigId,
    SkolemOrigin, Ty, TypeArena, TypeId, TypeScheme, builtin_stamps,
};
use olang_error::OlangResult;
use olang_syntax::ast::ClosedFlag;
use olang_syntax::ast::PolyVariantKind;
use olang_syntax::ast::PrivateFlag;
use olang_types::compiler::ArrayStorageKind;
use olang_types::compiler::LabelIdent;
use olang_types::compiler::ScalarEqHint;
use olang_types::compiler::SkolemId;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeLevel;
use olang_types::compiler::TypeVarId;
use olang_types::compiler::UpperIdent;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

impl TypeArena {
    /// Classifies whether `ty` statically guarantees flat unboxed `Double_array_tag = 254` storage.
    ///
    /// # Arguments
    /// * `ty` - Candidate expression [`TypeId`].
    ///
    /// # Returns
    /// [`ArrayStorageKind::UniformFloat64`] for `floatarray`, `Float.Array.t`, or `float array`,
    /// otherwise [`ArrayStorageKind::GenericValue`].
    #[must_use]
    pub fn resolve_array_storage_kind(&self, ty: TypeId) -> ArrayStorageKind {
        let peeled = self.peel_aliases_and_links(ty);
        let Ok(Ty::Constr {
            stamp,
            display_name,
            args,
        }) = self.get(peeled)
        else {
            return ArrayStorageKind::GenericValue;
        };
        if *stamp == builtin_stamps::FLOATARRAY
            || display_name == "floatarray"
            || display_name == "Float.Array.t"
        {
            return ArrayStorageKind::UniformFloat64;
        }
        if *stamp == builtin_stamps::ARRAY
            && let Some(&elem) = args.first()
            && matches!(
                self.get(self.peel_aliases_and_links(elem)),
                Ok(Ty::Prim(PrimTy::Float))
            )
        {
            return ArrayStorageKind::UniformFloat64;
        }
        ArrayStorageKind::GenericValue
    }

    /// Classifies whether `ty` admits single-instruction tagged-immediate structural equality (`icmp`).
    ///
    /// # Arguments
    /// * `ty` - Candidate expression [`TypeId`].
    ///
    /// # Returns
    /// [`ScalarEqHint::ImmediateScalar`] for `int`, `bool`, `char`, `unit`, and closed all-nullary
    /// nominal variants; [`ScalarEqHint::GenericVal`] for all boxed, float, open, or polymorphic types.
    #[must_use]
    pub fn resolve_scalar_eq_hint(&self, ty: TypeId) -> ScalarEqHint {
        let peeled = self.peel_aliases_and_links(ty);
        let Ok(node) = self.get(peeled) else {
            return ScalarEqHint::GenericVal;
        };
        match node {
            Ty::Prim(PrimTy::Int | PrimTy::Bool | PrimTy::Char | PrimTy::Unit) => {
                ScalarEqHint::ImmediateScalar
            }
            Ty::Prim(
                PrimTy::Float
                | PrimTy::Int32
                | PrimTy::Int64
                | PrimTy::Nativeint
                | PrimTy::String
                | PrimTy::Bytes
                | PrimTy::Exn,
            )
            | Ty::Var(_)
            | Ty::Tuple(_)
            | Ty::Arrow { .. }
            | Ty::ModArrow { .. }
            | Ty::Skolem(_)
            | Ty::Poly(_)
            | Ty::PolyVariant(_)
            | Ty::Object(_)
            | Ty::Package { .. } => ScalarEqHint::GenericVal,
            Ty::Constr { stamp, .. } => {
                let Some(decl) = self.type_decls.get(stamp) else {
                    return ScalarEqHint::GenericVal;
                };
                let SemTypeKind::Variant(ctors) = &decl.kind else {
                    return ScalarEqHint::GenericVal;
                };
                if !ctors.is_empty()
                    && ctors
                        .iter()
                        .all(|ctor| matches!(ctor.payload, CtorPayload::Nullary))
                {
                    ScalarEqHint::ImmediateScalar
                } else {
                    ScalarEqHint::GenericVal
                }
            }
        }
    }

    /// Expands a public parameterized type alias (`Ty::Constr` whose [`super::sigs_and_decls::TypeDeclInfo`] has a `manifest`) one step.
    ///
    /// Does NOT expand `private` type abbreviations (`type t = private int`), which require explicit `:>` coercion.
    ///
    /// # Arguments
    /// * `stamp` - Type constructor [`StampId`].
    /// * `args` - Applied type argument slice.
    ///
    /// # Returns
    /// `Ok(Some(expanded_ty))` if `stamp` is a public transparent alias/manifest, or `Ok(None)` if nominal/abstract/private.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::InvalidDomainValue`] if any internal handle is invalid.
    pub fn expand_manifest(
        &mut self,
        stamp: StampId,
        args: &[TypeId],
    ) -> OlangResult<Option<TypeId>> {
        self.expand_manifest_inner(stamp, args, false)
    }

    /// Expands a parameterized type alias or `private` type abbreviation one step (used on the subtype side of `:>`).
    ///
    /// # Arguments
    /// * `stamp` - Type constructor [`StampId`].
    /// * `args` - Applied type argument slice.
    ///
    /// # Returns
    /// `Ok(Some(expanded_ty))` if `stamp` carries a manifest (public or `private`), or `Ok(None)` if opaque.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::InvalidDomainValue`] if any internal handle is invalid.
    pub fn expand_manifest_including_private(
        &mut self,
        stamp: StampId,
        args: &[TypeId],
    ) -> OlangResult<Option<TypeId>> {
        self.expand_manifest_inner(stamp, args, true)
    }

    /// Internal manifest expansion helper parameterized by `allow_private`.
    ///
    /// # Arguments
    /// * `stamp` - Type constructor [`StampId`].
    /// * `args` - Applied type argument slice.
    /// * `allow_private` - Whether `PrivateFlag::Private` manifests may be expanded.
    ///
    /// # Returns
    /// Optional expanded [`TypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::InvalidDomainValue`] if any internal handle is invalid.
    pub(super) fn expand_manifest_inner(
        &mut self,
        stamp: StampId,
        args: &[TypeId],
        allow_private: bool,
    ) -> OlangResult<Option<TypeId>> {
        let Some(decl) = self.type_decls.get(&stamp).cloned() else {
            return Ok(None);
        };
        if !allow_private && decl.private_flag == PrivateFlag::Private {
            return Ok(None);
        }
        let Some(manifest) = decl.manifest else {
            return Ok(None);
        };
        if decl.param_vars.len() != args.len() {
            return Ok(None);
        }
        let mut subst = BTreeMap::new();
        for (&pvar, &arg_ty) in decl.param_vars.iter().zip(args.iter()) {
            subst.insert(pvar, arg_ty);
        }
        let mut row_memo = BTreeMap::new();
        let mut obj_memo = BTreeMap::new();
        let expanded = self.substitute_vars(manifest, &subst, &mut row_memo, &mut obj_memo)?;
        Ok(Some(expanded))
    }

    /// Clones a [`TypeId`] while substituting [`TypeVarId`]s present in `subst`.
    ///
    /// # Arguments
    /// * `ty` - Root [`TypeId`] to transform.
    /// * `subst` - Mapping from quantified [`TypeVarId`] to replacement [`TypeId`].
    /// * `poly_memo` - Coinductive memo for [`PolyRowId`] cycles.
    /// * `obj_memo` - Coinductive memo for [`ObjRowId`] cycles.
    ///
    /// # Returns
    /// Substituted [`TypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
    pub fn substitute_vars(
        &mut self,
        ty: TypeId,
        subst: &BTreeMap<TypeVarId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let root = self.repr(ty)?;
        let node = self.get(root)?.clone();
        match node {
            Ty::Var(v) => Ok(subst.get(&v).copied().unwrap_or(root)),
            Ty::Prim(_) | Ty::Skolem(_) => Ok(root),
            Ty::Tuple(items) => {
                let mut out = Vec::with_capacity(items.len());
                for (lbl, item_ty) in items {
                    out.push((
                        lbl,
                        self.substitute_vars(item_ty, subst, poly_memo, obj_memo)?,
                    ));
                }
                Ok(self.alloc(Ty::Tuple(out)))
            }
            Ty::Arrow {
                label,
                domain,
                codomain,
            } => {
                let d = self.substitute_vars(domain, subst, poly_memo, obj_memo)?;
                let c = self.substitute_vars(codomain, subst, poly_memo, obj_memo)?;
                Ok(self.alloc(Ty::Arrow {
                    label,
                    domain: d,
                    codomain: c,
                }))
            }
            Ty::ModArrow {
                param_name,
                param_stamp,
                sig_id,
                codomain,
            } => self.substitute_mod_arrow(
                (param_name, param_stamp, sig_id, codomain),
                subst,
                poly_memo,
                obj_memo,
            ),
            Ty::Constr {
                stamp,
                display_name,
                args,
            } => {
                let mut new_args = Vec::with_capacity(args.len());
                for a in args {
                    new_args.push(self.substitute_vars(a, subst, poly_memo, obj_memo)?);
                }
                Ok(self.alloc(Ty::Constr {
                    stamp,
                    display_name,
                    args: new_args,
                }))
            }
            Ty::Poly(scheme) => {
                let mut filtered = subst.clone();
                for bv in &scheme.vars {
                    filtered.remove(bv);
                }
                let new_body = self.substitute_vars(scheme.body, &filtered, poly_memo, obj_memo)?;
                Ok(self.alloc(Ty::Poly(TypeScheme {
                    vars: scheme.vars,
                    body: new_body,
                })))
            }
            Ty::PolyVariant(row_id) => self.substitute_poly_row(row_id, subst, poly_memo, obj_memo),
            Ty::Object(obj_id) => self.substitute_obj_row(obj_id, subst, poly_memo, obj_memo),
            Ty::Package {
                sig_name,
                sig_id,
                constraints,
            } => {
                let mut new_cs = Vec::with_capacity(constraints.len());
                for (cname, cty) in constraints {
                    new_cs.push((
                        cname,
                        self.substitute_vars(cty, subst, poly_memo, obj_memo)?,
                    ));
                }
                Ok(self.alloc(Ty::Package {
                    sig_name,
                    sig_id,
                    constraints: new_cs,
                }))
            }
        }
    }

    /// Coinductively substitutes `subst` into a [`PolyRowId`].
    ///
    /// # Arguments
    /// * `row_id` - Target [`PolyRowId`].
    /// * `subst` - Variable substitution map.
    /// * `poly_memo` - Coinductive memo for [`PolyRowId`]s.
    /// * `obj_memo` - Coinductive memo for [`ObjRowId`]s.
    ///
    /// # Returns
    /// Substituted [`TypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
    pub(super) fn substitute_poly_row(
        &mut self,
        row_id: PolyRowId,
        subst: &BTreeMap<TypeVarId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let (canon_id, row_ref) = self.repr_poly_row(row_id)?;
        if let Some(&cached) = poly_memo.get(&canon_id) {
            return Ok(cached);
        }
        let cloned_row = row_ref.clone();
        if subst.is_empty() && cloned_row.level != TypeLevel::new(u32::MAX) {
            return Ok(self.alloc(Ty::PolyVariant(canon_id)));
        }
        let row_lvl = if cloned_row.level == TypeLevel::new(u32::MAX) {
            TypeLevel::ROOT.next_nested()
        } else {
            cloned_row.level
        };
        let new_tail = if cloned_row.kind == PolyVariantKind::Exact {
            None
        } else if cloned_row.level == TypeLevel::new(u32::MAX) {
            Some(self.fresh_var(row_lvl).1)
        } else if let Some(rt) = cloned_row.row_tail {
            Some(self.substitute_vars(rt, subst, poly_memo, obj_memo)?)
        } else {
            Some(self.fresh_var(row_lvl).1)
        };
        let (new_row_id, placeholder_ty) = self.alloc_poly_row(PolyRowState {
            kind: cloned_row.kind,
            tags: BTreeMap::new(),
            gt_tags: cloned_row.gt_tags.clone(),
            row_tail: new_tail,
            link: None,
            level: row_lvl,
        });
        poly_memo.insert(canon_id, placeholder_ty);
        let mut new_tags = BTreeMap::new();
        for (tag_name, spec) in cloned_row.tags {
            let new_spec = match spec {
                PolyTagSpec::Nullary => PolyTagSpec::Nullary,
                PolyTagSpec::Single(p) => {
                    PolyTagSpec::Single(self.substitute_vars(p, subst, poly_memo, obj_memo)?)
                }
                PolyTagSpec::Conjunctive {
                    empty_present,
                    payloads,
                } => {
                    let mut ps = Vec::with_capacity(payloads.len());
                    for p in payloads {
                        ps.push(self.substitute_vars(p, subst, poly_memo, obj_memo)?);
                    }
                    PolyTagSpec::Conjunctive {
                        empty_present,
                        payloads: ps,
                    }
                }
            };
            new_tags.insert(tag_name, new_spec);
        }
        self.set_poly_row(
            new_row_id,
            PolyRowState {
                kind: cloned_row.kind,
                tags: new_tags,
                gt_tags: cloned_row.gt_tags,
                row_tail: new_tail,
                link: None,
                level: row_lvl,
            },
        )?;
        Ok(placeholder_ty)
    }

    /// Coinductively substitutes `subst` into an [`ObjRowId`].
    ///
    /// # Arguments
    /// * `obj_id` - Target [`ObjRowId`].
    /// * `subst` - Variable substitution map.
    /// * `poly_memo` - Coinductive memo for [`PolyRowId`]s.
    /// * `obj_memo` - Coinductive memo for [`ObjRowId`]s.
    ///
    /// # Returns
    /// Substituted [`TypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
    pub(super) fn substitute_obj_row(
        &mut self,
        obj_id: ObjRowId,
        subst: &BTreeMap<TypeVarId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let (canon_id, row_ref) = self.repr_obj_row(obj_id)?;
        if let Some(&cached) = obj_memo.get(&canon_id) {
            return Ok(cached);
        }
        let cloned_row = row_ref.clone();
        if subst.is_empty() && cloned_row.level != TypeLevel::new(u32::MAX) {
            return Ok(self.alloc(Ty::Object(canon_id)));
        }
        let row_lvl = if cloned_row.level == TypeLevel::new(u32::MAX) {
            TypeLevel::ROOT.next_nested()
        } else {
            cloned_row.level
        };
        let new_tail = if cloned_row.open_flag == ClosedFlag::Closed {
            None
        } else if cloned_row.level == TypeLevel::new(u32::MAX) {
            Some(self.fresh_var(row_lvl).1)
        } else if let Some(rt) = cloned_row.row_tail {
            Some(self.substitute_vars(rt, subst, poly_memo, obj_memo)?)
        } else {
            Some(self.fresh_var(row_lvl).1)
        };
        let (new_id, placeholder_ty) = self.alloc_obj_row(ObjRowState {
            methods: BTreeMap::new(),
            open_flag: cloned_row.open_flag,
            row_tail: new_tail,
            link: None,
            level: row_lvl,
        });
        obj_memo.insert(canon_id, placeholder_ty);
        let mut new_methods = BTreeMap::new();
        for (mname, entry) in cloned_row.methods {
            let mty = self.substitute_vars(entry.ty, subst, poly_memo, obj_memo)?;
            new_methods.insert(
                mname,
                ObjMethodEntry {
                    ty: mty,
                    visibility: entry.visibility,
                },
            );
        }
        self.set_obj_row(
            new_id,
            ObjRowState {
                methods: new_methods,
                open_flag: cloned_row.open_flag,
                row_tail: new_tail,
                link: None,
                level: row_lvl,
            },
        )?;
        Ok(placeholder_ty)
    }

    /// Instantiates a [`TypeScheme`] at `level` with fresh unification variables and cloned generic rows.
    ///
    /// # Arguments
    /// * `scheme` - Quantified [`TypeScheme`].
    /// * `level` - Target [`TypeLevel`] for fresh variables.
    ///
    /// # Returns
    /// Instantiated [`TypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
    pub fn instantiate(&mut self, scheme: &TypeScheme, level: TypeLevel) -> OlangResult<TypeId> {
        let mut subst = BTreeMap::new();
        for &v in &scheme.vars {
            let (_, fresh_ty) = self.fresh_var(level);
            subst.insert(v, fresh_ty);
        }
        let mut poly_memo = BTreeMap::new();
        let mut obj_memo = BTreeMap::new();
        self.substitute_vars(scheme.body, &subst, &mut poly_memo, &mut obj_memo)
    }

    /// Skolemizes all universally quantified variables of `scheme` into rigid [`SkolemOrigin::PolyCheck`] constants.
    ///
    /// Used when verifying polymorphic signature and first-class module `(module M : S)` conformance
    /// so monomorphic values (`int -> int`) cannot unsoundly satisfy universal specs (`'a -> 'a`).
    ///
    /// # Arguments
    /// * `scheme` - Target universal [`TypeScheme`].
    ///
    /// # Returns
    /// Skolemized body [`TypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
    pub fn skolemize_poly_check(&mut self, scheme: &TypeScheme) -> OlangResult<TypeId> {
        let mut all_vars = scheme.vars.clone();
        let mut body = scheme.body;
        if let Some(Ty::Poly(inner)) = self.repr(body).ok().and_then(|r| self.get(r).ok()).cloned()
        {
            for v in inner.vars {
                if !all_vars.contains(&v) {
                    all_vars.push(v);
                }
            }
            body = inner.body;
        }
        if all_vars.is_empty() {
            return Ok(body);
        }
        let mut subst = BTreeMap::new();
        for (idx, &v) in all_vars.iter().enumerate() {
            let sk_name = format!("$poly{idx}");
            let (_, sk_ty) = self.fresh_skolem(&sk_name, u32::MAX, SkolemOrigin::PolyCheck);
            subst.insert(v, sk_ty);
        }
        self.substitute_vars(body, &subst, &mut BTreeMap::new(), &mut BTreeMap::new())
    }

    /// Tests whether `ty` concretely resolves (expanding public/private aliases) to `float`.
    ///
    /// # Arguments
    /// * `ty` - Candidate [`TypeId`].
    ///
    /// # Returns
    /// `Ok(true)` iff `ty` resolves concretely to IEEE-754 `float`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
    pub fn is_concrete_float(&self, ty: TypeId) -> OlangResult<bool> {
        let mut cur = ty;
        let mut seen = BTreeSet::new();
        loop {
            let root = self.repr(cur)?;
            match self.get(root)? {
                Ty::Prim(PrimTy::Float) => return Ok(true),
                Ty::Constr { stamp, args, .. } => {
                    if *stamp == PrimTy::Float.builtin_stamp() {
                        return Ok(true);
                    }
                    let Some(decl) = self.get_type_decl(*stamp) else {
                        return Ok(false);
                    };
                    let Some(man) = decl.manifest else {
                        return Ok(false);
                    };
                    if !seen.insert(*stamp) || !decl.param_vars.is_empty() || !args.is_empty() {
                        return Ok(false);
                    }
                    cur = man;
                }
                Ty::Var(_)
                | Ty::Prim(_)
                | Ty::Tuple(_)
                | Ty::Arrow { .. }
                | Ty::ModArrow { .. }
                | Ty::Skolem(_)
                | Ty::Poly(_)
                | Ty::PolyVariant(_)
                | Ty::Object(_)
                | Ty::Package { .. } => return Ok(false),
            }
        }
    }

    /// Replaces [`SkolemOrigin::LocallyAbstract`] skolems created at `>= min_depth` with fresh
    /// generalizable unification variables at `target_level` once their defining function exits!
    ///
    /// # Arguments
    /// * `ty` - Function [`TypeId`] exiting `(type a ...)` scope.
    /// * `min_depth` - Scope depth threshold.
    /// * `target_level` - [`TypeLevel`] for minted unification variables.
    ///
    /// # Returns
    /// Rewritten [`TypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
    pub fn unskolemize_locally_abstract(
        &mut self,
        ty: TypeId,
        min_depth: u32,
        target_level: TypeLevel,
    ) -> OlangResult<TypeId> {
        let mut sk_map = BTreeMap::new();
        let mut poly_memo = BTreeMap::new();
        let mut obj_memo = BTreeMap::new();
        self.unskolemize_walk(
            ty,
            (min_depth, target_level),
            &mut sk_map,
            &mut poly_memo,
            &mut obj_memo,
        )
    }

    /// Recursive worker for [`TypeArena::unskolemize_locally_abstract`].
    ///
    /// # Arguments
    /// * `ty` - Current [`TypeId`].
    /// * `depth_lvl` - `(min_depth, target_level)` scope depth threshold and target variable level.
    /// * `sk_map` - Memo mapping `SkolemId` -> fresh `TypeId`.
    /// * `poly_memo` - Coinductive memo for [`PolyRowId`] cycles.
    /// * `obj_memo` - Coinductive memo for [`ObjRowId`] cycles.
    ///
    /// # Returns
    /// Rewritten [`TypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
    pub(super) fn unskolemize_walk(
        &mut self,
        ty: TypeId,
        depth_lvl: (u32, TypeLevel),
        sk_map: &mut BTreeMap<SkolemId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let (min_depth, target_level) = depth_lvl;
        let root = self.repr(ty)?;
        match self.get(root)?.clone() {
            Ty::Skolem(sk)
                if sk.origin == SkolemOrigin::LocallyAbstract && sk.scope_depth >= min_depth =>
            {
                if let Some(&vty) = sk_map.get(&sk.id) {
                    return Ok(vty);
                }
                let (_, vty) = self.fresh_var(target_level);
                sk_map.insert(sk.id, vty);
                Ok(vty)
            }
            Ty::Var(_) | Ty::Prim(_) | Ty::Skolem(_) => Ok(root),
            Ty::Arrow {
                label,
                domain,
                codomain,
            } => {
                let d = self.unskolemize_walk(domain, depth_lvl, sk_map, poly_memo, obj_memo)?;
                let c = self.unskolemize_walk(codomain, depth_lvl, sk_map, poly_memo, obj_memo)?;
                Ok(self.alloc(Ty::Arrow {
                    label,
                    domain: d,
                    codomain: c,
                }))
            }
            Ty::ModArrow {
                param_name,
                param_stamp,
                sig_id,
                codomain,
            } => self.unskolemize_mod_arrow(
                (param_name, param_stamp, sig_id, codomain),
                depth_lvl,
                sk_map,
                poly_memo,
                obj_memo,
            ),
            Ty::Poly(scheme) => {
                let nb =
                    self.unskolemize_walk(scheme.body, depth_lvl, sk_map, poly_memo, obj_memo)?;
                Ok(self.alloc(Ty::Poly(TypeScheme {
                    vars: scheme.vars,
                    body: nb,
                })))
            }
            Ty::PolyVariant(rid) => {
                self.unskolemize_poly_row(rid, depth_lvl, sk_map, poly_memo, obj_memo)
            }
            Ty::Object(oid) => {
                self.unskolemize_obj_row(oid, depth_lvl, sk_map, poly_memo, obj_memo)
            }
            Ty::Tuple(items) => {
                self.unskolemize_tuple(items, depth_lvl, sk_map, poly_memo, obj_memo)
            }
            Ty::Constr {
                stamp,
                display_name,
                args,
            } => self.unskolemize_constr(
                (stamp, display_name, args),
                depth_lvl,
                sk_map,
                poly_memo,
                obj_memo,
            ),
            Ty::Package {
                sig_name,
                sig_id,
                constraints,
            } => self.unskolemize_package(
                (sig_name, sig_id, constraints),
                depth_lvl,
                sk_map,
                poly_memo,
                obj_memo,
            ),
        }
    }

    /// Unskolemizes a [`Ty::Tuple`] payload for [`TypeArena::unskolemize_walk`].
    ///
    /// # Arguments
    /// * `items` - Tuple element `(Option<LabelIdent>, TypeId)` vector.
    /// * `depth_lvl` - `(min_depth, target_level)`.
    /// * `sk_map` - Skolem-to-var memo.
    /// * `poly_memo` - Coinductive [`PolyRowId`] memo.
    /// * `obj_memo` - Coinductive [`ObjRowId`] memo.
    ///
    /// # Returns
    /// Rewritten [`TypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
    pub(super) fn unskolemize_tuple(
        &mut self,
        items: Vec<(Option<LabelIdent>, TypeId)>,
        depth_lvl: (u32, TypeLevel),
        sk_map: &mut BTreeMap<SkolemId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let out = items
            .into_iter()
            .map(|(l, sub)| {
                Ok((
                    l,
                    self.unskolemize_walk(sub, depth_lvl, sk_map, poly_memo, obj_memo)?,
                ))
            })
            .collect::<OlangResult<Vec<_>>>()?;
        Ok(self.alloc(Ty::Tuple(out)))
    }

    /// Unskolemizes a [`Ty::Constr`] node for [`TypeArena::unskolemize_walk`].
    ///
    /// # Arguments
    /// * `constr` - `(stamp, display_name, args)` components.
    /// * `depth_lvl` - `(min_depth, target_level)`.
    /// * `sk_map` - Skolem-to-var memo.
    /// * `poly_memo` - Coinductive [`PolyRowId`] memo.
    /// * `obj_memo` - Coinductive [`ObjRowId`] memo.
    ///
    /// # Returns
    /// Rewritten [`TypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
    pub(super) fn unskolemize_constr(
        &mut self,
        constr: (StampId, String, Vec<TypeId>),
        depth_lvl: (u32, TypeLevel),
        sk_map: &mut BTreeMap<SkolemId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let (stamp, display_name, args) = constr;
        let new_args = args
            .into_iter()
            .map(|a| self.unskolemize_walk(a, depth_lvl, sk_map, poly_memo, obj_memo))
            .collect::<OlangResult<Vec<_>>>()?;
        Ok(self.alloc(Ty::Constr {
            stamp,
            display_name,
            args: new_args,
        }))
    }

    /// Unskolemizes a [`Ty::Package`] node for [`TypeArena::unskolemize_walk`].
    ///
    /// # Arguments
    /// * `pkg` - `(sig_name, sig_id, constraints)` components.
    /// * `depth_lvl` - `(min_depth, target_level)`.
    /// * `sk_map` - Skolem-to-var memo.
    /// * `poly_memo` - Coinductive [`PolyRowId`] memo.
    /// * `obj_memo` - Coinductive [`ObjRowId`] memo.
    ///
    /// # Returns
    /// Rewritten [`TypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
    pub(super) fn unskolemize_package(
        &mut self,
        pkg: (String, SigId, Vec<(String, TypeId)>),
        depth_lvl: (u32, TypeLevel),
        sk_map: &mut BTreeMap<SkolemId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let (sig_name, sig_id, constraints) = pkg;
        let new_cs = constraints
            .into_iter()
            .map(|(cname, cty)| {
                Ok((
                    cname,
                    self.unskolemize_walk(cty, depth_lvl, sk_map, poly_memo, obj_memo)?,
                ))
            })
            .collect::<OlangResult<Vec<_>>>()?;
        Ok(self.alloc(Ty::Package {
            sig_name,
            sig_id,
            constraints: new_cs,
        }))
    }

    /// Substitutes `subst` into a [`Ty::ModArrow`]'s parameter signature and codomain.
    ///
    /// # Arguments
    /// * `ma` - `(param_name, param_stamp, sig_id, codomain)` components.
    /// * `subst` - Variable substitution map.
    /// * `poly_memo` - Coinductive [`PolyRowId`] memo.
    /// * `obj_memo` - Coinductive [`ObjRowId`] memo.
    ///
    /// # Returns
    /// Rewritten [`TypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
    pub(super) fn substitute_mod_arrow(
        &mut self,
        ma: (Option<UpperIdent>, StampId, SigId, TypeId),
        subst: &BTreeMap<TypeVarId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let (param_name, param_stamp, sig_id, codomain) = ma;
        let new_sig = if subst.is_empty() {
            sig_id
        } else {
            crate::modules::map_mod_arrow_sig_types(self, sig_id, &mut |ar, t| {
                ar.substitute_vars(t, subst, poly_memo, obj_memo)
            })?
        };
        let c = self.substitute_vars(codomain, subst, poly_memo, obj_memo)?;
        Ok(self.alloc(Ty::ModArrow {
            param_name,
            param_stamp,
            sig_id: new_sig,
            codomain: c,
        }))
    }

    /// Unskolemizes locally abstract types inside a [`Ty::ModArrow`]'s parameter signature and codomain.
    ///
    /// # Arguments
    /// * `ma` - `(param_name, param_stamp, sig_id, codomain)` components.
    /// * `depth_lvl` - `(min_depth, target_level)`.
    /// * `sk_map` - Skolem-to-var memo.
    /// * `poly_memo` - Coinductive [`PolyRowId`] memo.
    /// * `obj_memo` - Coinductive [`ObjRowId`] memo.
    ///
    /// # Returns
    /// Rewritten [`TypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
    pub(super) fn unskolemize_mod_arrow(
        &mut self,
        ma: (Option<UpperIdent>, StampId, SigId, TypeId),
        depth_lvl: (u32, TypeLevel),
        sk_map: &mut BTreeMap<SkolemId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let (param_name, param_stamp, sig_id, codomain) = ma;
        let new_sig = crate::modules::map_mod_arrow_sig_types(self, sig_id, &mut |ar, t| {
            ar.unskolemize_walk(t, depth_lvl, sk_map, poly_memo, obj_memo)
        })?;
        let c = self.unskolemize_walk(codomain, depth_lvl, sk_map, poly_memo, obj_memo)?;
        Ok(self.alloc(Ty::ModArrow {
            param_name,
            param_stamp,
            sig_id: new_sig,
            codomain: c,
        }))
    }

    /// Coinductively unskolemizes locally abstract types inside a [`PolyRowId`].
    ///
    /// # Arguments
    /// * `row_id` - Target [`PolyRowId`].
    /// * `depth_lvl` - `(min_depth, target_level)`.
    /// * `sk_map` - Skolem-to-var memo.
    /// * `poly_memo` - Coinductive [`PolyRowId`] memo.
    /// * `obj_memo` - Coinductive [`ObjRowId`] memo.
    ///
    /// # Returns
    /// Rewritten [`TypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
    pub(super) fn unskolemize_poly_row(
        &mut self,
        row_id: PolyRowId,
        depth_lvl: (u32, TypeLevel),
        sk_map: &mut BTreeMap<SkolemId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let (canon, row_ref) = self.repr_poly_row(row_id)?;
        if let Some(&cached) = poly_memo.get(&canon) {
            return Ok(cached);
        }
        let cloned = row_ref.clone();
        let new_tail = match cloned.row_tail {
            Some(rt) => Some(self.unskolemize_walk(rt, depth_lvl, sk_map, poly_memo, obj_memo)?),
            None => None,
        };
        let (new_id, placeholder) = self.alloc_poly_row(PolyRowState {
            kind: cloned.kind,
            tags: BTreeMap::new(),
            gt_tags: cloned.gt_tags.clone(),
            row_tail: new_tail,
            link: None,
            level: cloned.level,
        });
        poly_memo.insert(canon, placeholder);
        let mut new_tags = BTreeMap::new();
        for (tag, spec) in cloned.tags {
            let nspec = match spec {
                PolyTagSpec::Nullary => PolyTagSpec::Nullary,
                PolyTagSpec::Single(p) => PolyTagSpec::Single(
                    self.unskolemize_walk(p, depth_lvl, sk_map, poly_memo, obj_memo)?,
                ),
                PolyTagSpec::Conjunctive {
                    empty_present,
                    payloads,
                } => {
                    let mut ps = Vec::with_capacity(payloads.len());
                    for p in payloads {
                        ps.push(self.unskolemize_walk(p, depth_lvl, sk_map, poly_memo, obj_memo)?);
                    }
                    PolyTagSpec::Conjunctive {
                        empty_present,
                        payloads: ps,
                    }
                }
            };
            new_tags.insert(tag, nspec);
        }
        self.set_poly_row(
            new_id,
            PolyRowState {
                kind: cloned.kind,
                tags: new_tags,
                gt_tags: cloned.gt_tags,
                row_tail: new_tail,
                link: None,
                level: cloned.level,
            },
        )?;
        Ok(placeholder)
    }

    /// Coinductively unskolemizes locally abstract types inside an [`ObjRowId`].
    ///
    /// # Arguments
    /// * `obj_id` - Target [`ObjRowId`].
    /// * `depth_lvl` - `(min_depth, target_level)`.
    /// * `sk_map` - Skolem-to-var memo.
    /// * `poly_memo` - Coinductive [`PolyRowId`] memo.
    /// * `obj_memo` - Coinductive [`ObjRowId`] memo.
    ///
    /// # Returns
    /// Rewritten [`TypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
    pub(super) fn unskolemize_obj_row(
        &mut self,
        obj_id: ObjRowId,
        depth_lvl: (u32, TypeLevel),
        sk_map: &mut BTreeMap<SkolemId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let (canon, row_ref) = self.repr_obj_row(obj_id)?;
        if let Some(&cached) = obj_memo.get(&canon) {
            return Ok(cached);
        }
        let cloned = row_ref.clone();
        let new_tail = match cloned.row_tail {
            Some(rt) => Some(self.unskolemize_walk(rt, depth_lvl, sk_map, poly_memo, obj_memo)?),
            None => None,
        };
        let (new_id, placeholder) = self.alloc_obj_row(ObjRowState {
            methods: BTreeMap::new(),
            open_flag: cloned.open_flag,
            row_tail: new_tail,
            link: None,
            level: cloned.level,
        });
        obj_memo.insert(canon, placeholder);
        let mut new_methods = BTreeMap::new();
        for (mname, entry) in cloned.methods {
            let uty = self.unskolemize_walk(entry.ty, depth_lvl, sk_map, poly_memo, obj_memo)?;
            new_methods.insert(
                mname,
                ObjMethodEntry {
                    ty: uty,
                    visibility: entry.visibility,
                },
            );
        }
        self.set_obj_row(
            new_id,
            ObjRowState {
                methods: new_methods,
                open_flag: cloned.open_flag,
                row_tail: new_tail,
                link: None,
                level: cloned.level,
            },
        )?;
        Ok(placeholder)
    }
}
