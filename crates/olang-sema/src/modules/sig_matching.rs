// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Signature subsumption, structure thinning coercions, and ascribed signature sealing.

use super::functor_subst::{
    align_functor_result_param_stamps, replace_stamps_in_ty, rewrite_body_stamps,
    rewrite_sig_stamps,
};
use crate::checker::TypeChecker;
use crate::classes::check_subtype;
use crate::types::ClassInfo;
use crate::types::CtorInfo;
use crate::types::CtorPayload;
use crate::types::DynamicSlot;
use crate::types::FieldInfo;
use crate::types::ModuleCoercion;
use crate::types::ModuleSigBody;
use crate::types::PrimTy;
use crate::types::SemFunctorParam;
use crate::types::SemSig;
use crate::types::SemTypeKind;
use crate::types::SigId;
use crate::types::SigOrderedItem;
use crate::types::SkolemOrigin;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeDeclInfo;
use crate::types::TypeId;
use crate::types::TypeScheme;
use crate::unify::UnifyMode;
use crate::unify::UnifySite;
use crate::unify::span_to_site;
use crate::unify::unify;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_syntax::ast::InjectivityFlag;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::Variance;
use olang_syntax::ast::VirtualFlag;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeLevel;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;

/// Diagnostic location context shared by [`TypeChecker`] and pure [`TypeArena`] signature subsumption.
#[derive(Clone, Copy)]
pub(super) enum SigLocCtx<'a> {
    /// Span-aware [`olang_syntax::source_map::SourceMap`] resolution.
    SourceMap(&'a olang_syntax::source_map::SourceMap),
    /// Pre-resolved [`UnifySite`] (used inside [`unify`] and [`check_subtype`]).
    Site(&'a UnifySite),
}

impl SigLocCtx<'_> {
    /// Resolves `span` into a [`UnifySite`].
    ///
    /// # Arguments
    /// * `span` - Item [`SourceSpan`].
    ///
    /// # Returns
    /// Resolved [`UnifySite`].
    pub(super) fn site_at(&self, span: SourceSpan) -> UnifySite {
        match self {
            Self::SourceMap(sm) => span_to_site(sm, span),
            Self::Site(site) => (*site).clone(),
        }
    }

    /// Builds an [`OlangError::ModuleSignatureMismatch`] at `span`.
    ///
    /// # Arguments
    /// * `span` - Offending [`SourceSpan`].
    /// * `component` - Mismatched component name.
    /// * `reason` - Detailed mismatch reason.
    ///
    /// # Returns
    /// [`OlangError::ModuleSignatureMismatch`].
    pub(super) fn err_at(&self, span: SourceSpan, component: &str, reason: &str) -> OlangError {
        let site = self.site_at(span);
        OlangError::ModuleSignatureMismatch {
            file: site.file,
            line: site.line,
            column: site.column,
            component: component.to_owned(),
            reason: reason.to_owned(),
        }
    }
}

/// Verifies `impl_sig <: target_sig` signature conformance and computes the runtime [`ModuleCoercion`]!
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `impl_sig` - Implementation [`SigId`].
/// * `target_sig` - Expected signature [`SigId`].
/// * `span` - [`SourceSpan`] for error reporting.
///
/// # Returns
/// [`ModuleCoercion`] mapping exported dynamic slots to implementation slot indices.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] if any required value, type, or submodule is missing or incompatible.
pub fn check_sig_subsumption(
    tc: &mut TypeChecker<'_>,
    impl_sig: SigId,
    target_sig: SigId,
    span: SourceSpan,
) -> OlangResult<ModuleCoercion> {
    check_arena_sig_subsumption(tc.arena, impl_sig, target_sig, tc.source_map, span)
}

/// Pure [`TypeArena`]-level `impl_sig <: target_sig` signature conformance check resolved via `source_map`.
///
/// Used by functor path applications `F(A).t` in [`crate::resolve`] as well as module expressions.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `impl_sig` - Implementation [`SigId`].
/// * `target_sig` - Expected signature [`SigId`].
/// * `source_map` - [`olang_syntax::source_map::SourceMap`] for diagnostics.
/// * `span` - [`SourceSpan`] for error reporting.
///
/// # Returns
/// [`ModuleCoercion`] witness.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on missing or incompatible components.
pub(crate) fn check_arena_sig_subsumption(
    arena: &mut TypeArena,
    impl_sig: SigId,
    target_sig: SigId,
    source_map: &olang_syntax::source_map::SourceMap,
    span: SourceSpan,
) -> OlangResult<ModuleCoercion> {
    let loc = SigLocCtx::SourceMap(source_map);
    check_sig_subsumption_mode(arena, impl_sig, target_sig, span, &loc)
}

/// Pure [`TypeArena`]-level `impl_sig <: target_sig` signature conformance check at a pre-resolved [`UnifySite`].
///
/// Used by [`Ty::ModArrow`] contravariant/equivalence unification and `(module M)` package skolemization.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `impl_sig` - Implementation [`SigId`].
/// * `target_sig` - Expected signature [`SigId`].
/// * `site` - Pre-resolved [`UnifySite`].
///
/// # Returns
/// [`ModuleCoercion`] witness.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on missing or incompatible components.
pub(crate) fn check_arena_sig_subsumption_at_site(
    arena: &mut TypeArena,
    impl_sig: SigId,
    target_sig: SigId,
    site: &UnifySite,
) -> OlangResult<ModuleCoercion> {
    let zero_span = SourceSpan::from_ordered(olang_types::span::ByteOffset::new(0), 0);
    let loc = SigLocCtx::Site(site);
    check_sig_subsumption_mode(arena, impl_sig, target_sig, zero_span, &loc)
}

/// Internal signature subsumption worker operating directly on [`TypeArena`].
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `impl_sig` - Implementation [`SigId`].
/// * `target_sig` - Target [`SigId`].
/// * `span` - [`SourceSpan`] for error reporting.
/// * `loc` - [`SigLocCtx`] diagnostic location resolver.
///
/// # Returns
/// [`ModuleCoercion`].
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on missing or incompatible components.
pub(super) fn check_sig_subsumption_mode(
    arena: &mut TypeArena,
    impl_sig: SigId,
    target_sig: SigId,
    span: SourceSpan,
    loc: &SigLocCtx<'_>,
) -> OlangResult<ModuleCoercion> {
    let left = arena.get_sig(impl_sig)?.clone();
    let right = arena.get_sig(target_sig)?.clone();
    match (left, right) {
        (
            SemSig::Functor {
                param: p_impl,
                result: r_impl,
            },
            SemSig::Functor {
                param: p_targ,
                result: r_targ,
            },
        ) => {
            match (p_impl, p_targ) {
                (SemFunctorParam::Unit, SemFunctorParam::Unit) => {}
                (
                    SemFunctorParam::Named { sig_id: s_impl, .. },
                    SemFunctorParam::Named {
                        name: t_name,
                        sig_id: s_targ,
                        ..
                    },
                ) => {
                    let _ = check_sig_subsumption_mode(arena, s_targ, s_impl, span, loc)?;
                    let r_impl_aligned = if t_name.is_some() {
                        align_functor_result_param_stamps(arena, r_impl, s_impl, s_targ)?
                    } else {
                        r_impl
                    };
                    return check_sig_subsumption_mode(arena, r_impl_aligned, r_targ, span, loc);
                }
                _ => {
                    return Err(loc.err_at(
                        span,
                        "functor",
                        "functor parameter generativity mismatch",
                    ));
                }
            }
            check_sig_subsumption_mode(arena, r_impl, r_targ, span, loc)
        }
        (SemSig::Structure(ibody), SemSig::Structure(tbody)) => {
            check_structure_subsumption(arena, &ibody, &tbody, span, loc)
        }
        _ => Err(loc.err_at(span, "module", "structure vs functor signature mismatch")),
    }
}

/// Verifies `ibody <: tbody` structure signature conformance and computes [`ModuleCoercion`].
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ibody` - Implementation [`ModuleSigBody`].
/// * `tbody` - Target [`ModuleSigBody`].
/// * `span` - [`SourceSpan`] for error reporting.
/// * `loc` - [`SigLocCtx`] diagnostic resolver.
///
/// # Returns
/// [`ModuleCoercion`].
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on missing or incompatible components.
pub(super) fn check_structure_subsumption(
    arena: &mut TypeArena,
    ibody: &ModuleSigBody,
    tbody: &ModuleSigBody,
    span: SourceSpan,
    loc: &SigLocCtx<'_>,
) -> OlangResult<ModuleCoercion> {
    let item_sp = |tag: u8, name: &str| -> SourceSpan {
        tbody
            .item_spans
            .get(&(tag, name.to_owned()))
            .copied()
            .unwrap_or(span)
    };
    let mut type_align: BTreeMap<StampId, TypeId> = BTreeMap::new();
    let mut aligned_type_pairs = Vec::with_capacity(tbody.types.len());
    for (tname, &targ_stamp) in &tbody.types {
        let ispan = item_sp(1, tname);
        let Some(&impl_stamp) = ibody.types.get(tname) else {
            return Err(loc.err_at(ispan, tname, "missing required type declaration"));
        };
        if let Some(id) = arena.get_type_decl(impl_stamp).cloned() {
            let impl_con = arena.alloc(Ty::Constr {
                stamp: impl_stamp,
                display_name: id.display_name,
                args: Vec::new(),
            });
            type_align.insert(targ_stamp, impl_con);
        }
        aligned_type_pairs.push((tname.as_str(), impl_stamp, targ_stamp, ispan));
    }

    collect_nested_submodule_type_alignments(arena, ibody, tbody, &mut type_align);

    for (tname, impl_stamp, targ_stamp, ispan) in aligned_type_pairs {
        check_type_decl_subsumption(
            arena,
            tname,
            (impl_stamp, targ_stamp),
            &type_align,
            ispan,
            loc,
        )?;
    }

    check_exceptions_and_mod_types_subsumption(arena, ibody, tbody, &type_align, span, loc)?;
    check_classes_subsumption(arena, ibody, tbody, &type_align, span, loc)?;

    for (vname, targ_val) in &tbody.values {
        let ispan = item_sp(2, vname);
        let Some(impl_val) = ibody.values.get(vname) else {
            return Err(loc.err_at(ispan, vname, "missing required value component"));
        };
        check_scheme_instance(
            arena,
            &impl_val.scheme,
            &targ_val.scheme,
            &type_align,
            (vname, ispan),
            loc,
        )?;
    }

    let mut sub_by_name = BTreeMap::new();
    for (mname, targ_mod) in &tbody.modules {
        let ispan = item_sp(4, mname);
        if let Some(targ_alias) = tbody.module_aliases.get(mname) {
            if ibody.module_aliases.get(mname) == Some(targ_alias)
                || ibody.modules.contains_key(mname)
            {
                continue;
            }
            return Err(loc.err_at(ispan, mname, "missing required module alias"));
        }
        let Some(impl_mod) = ibody.modules.get(mname) else {
            return Err(loc.err_at(ispan, mname, "missing required submodule"));
        };
        let is_struct = matches!(arena.get_sig(impl_mod.sig_id), Ok(SemSig::Structure(_)))
            && matches!(arena.get_sig(targ_mod.sig_id), Ok(SemSig::Structure(_)));
        let aligned_targ_sig = rewrite_sig_stamps(arena, targ_mod.sig_id, &type_align)?;
        let sub_c =
            check_sig_subsumption_mode(arena, impl_mod.sig_id, aligned_targ_sig, ispan, loc)?;
        if is_struct {
            sub_by_name.insert(mname.clone(), sub_c);
        }
    }

    Ok(build_structure_coercion(ibody, tbody, &sub_by_name))
}

/// Recursively aligns nested submodule type stamps (`M.Sub.t`) into `type_align` so sibling
/// submodules and enclosing values/types referencing `Sub.t` unify across `.ml` / `.mli` boundaries.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ibody` - Implementation [`ModuleSigBody`].
/// * `tbody` - Target [`ModuleSigBody`].
/// * `type_align` - Output `target_stamp -> impl_constr_ty` substitution table.
pub(super) fn collect_nested_submodule_type_alignments(
    arena: &mut TypeArena,
    ibody: &ModuleSigBody,
    tbody: &ModuleSigBody,
    type_align: &mut BTreeMap<StampId, TypeId>,
) {
    for (mname, targ_mod) in &tbody.modules {
        if tbody.module_aliases.contains_key(mname) {
            continue;
        }
        let Some(impl_mod) = ibody.modules.get(mname) else {
            continue;
        };
        let (Ok(SemSig::Structure(sub_i)), Ok(SemSig::Structure(sub_t))) = (
            arena.get_sig(impl_mod.sig_id).cloned(),
            arena.get_sig(targ_mod.sig_id).cloned(),
        ) else {
            continue;
        };
        for (sub_tname, &sub_targ_st) in &sub_t.types {
            if let Some(&sub_impl_st) = sub_i.types.get(sub_tname)
                && let Some(id) = arena.get_type_decl(sub_impl_st).cloned()
            {
                let impl_con = arena.alloc(Ty::Constr {
                    stamp: sub_impl_st,
                    display_name: id.display_name,
                    args: Vec::new(),
                });
                type_align.insert(sub_targ_st, impl_con);
            }
        }
        collect_nested_submodule_type_alignments(arena, &sub_i, &sub_t, type_align);
    }
}

/// Computes runtime dynamic slot remapping ([`ModuleCoercion`]) from `ibody` to `tbody`.
///
/// # Arguments
/// * `ibody` - Implementation [`ModuleSigBody`].
/// * `tbody` - Target [`ModuleSigBody`].
/// * `sub_by_name` - Nested structure coercions keyed by submodule name.
///
/// # Returns
/// Constructed [`ModuleCoercion`].
pub(super) fn build_structure_coercion(
    ibody: &ModuleSigBody,
    tbody: &ModuleSigBody,
    sub_by_name: &BTreeMap<String, ModuleCoercion>,
) -> ModuleCoercion {
    let mut slot_map = Vec::with_capacity(tbody.dynamic_slots.len());
    let mut sub_coercions = BTreeMap::new();
    for (exp_idx, exported) in tbody.dynamic_slots.iter().enumerate() {
        let src_idx = ibody
            .dynamic_slots
            .iter()
            .rposition(|s| s == exported)
            .unwrap_or(0);
        slot_map.push(src_idx);
        if let DynamicSlot::Module(mname) = exported
            && let Some(sub_c) = sub_by_name.get(mname)
        {
            sub_coercions.insert(exp_idx, sub_c.clone());
        }
    }
    ModuleCoercion {
        exported_to_source_slots: slot_map,
        sub_coercions,
    }
}

/// Verifies arity, variance/injectivity, `private`, manifest, variant constructor, and record field conformance for `tname`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `tname` - Type component name.
/// * `stamps` - `(impl_stamp, targ_stamp)` pair.
/// * `type_align` - Sibling stamp alignment map.
/// * `span` - Item [`SourceSpan`].
/// * `loc` - [`SigLocCtx`] diagnostic resolver.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on representation, variance, injectivity, or manifest mismatch.
pub(super) fn check_type_decl_subsumption(
    arena: &mut TypeArena,
    tname: &str,
    stamps: (StampId, StampId),
    type_align: &BTreeMap<StampId, TypeId>,
    span: SourceSpan,
    loc: &SigLocCtx<'_>,
) -> OlangResult<()> {
    let (impl_stamp, targ_stamp) = stamps;
    let (Some(td), Some(id)) = (
        arena.get_type_decl(targ_stamp).cloned(),
        arena.get_type_decl(impl_stamp).cloned(),
    ) else {
        return Ok(());
    };
    if td.param_vars.len() != id.param_vars.len() {
        return Err(loc.err_at(span, tname, "type constructor arity mismatch"));
    }
    if td.private_flag == PrivateFlag::Public
        && id.private_flag == PrivateFlag::Private
        && !matches!(td.kind, SemTypeKind::Abstract)
    {
        return Err(loc.err_at(
            span,
            tname,
            "private implementation type cannot satisfy public signature specification",
        ));
    }
    if matches!(td.kind, SemTypeKind::Abstract) {
        for (&tv, &iv) in td.variances.iter().zip(id.variances.iter()) {
            if matches!(tv, Variance::Covariant | Variance::Contravariant)
                && iv != tv
                && iv != Variance::Bivariant
            {
                return Err(loc.err_at(span, tname, "type parameter variance mismatch"));
            }
        }
        for (&ti, &ii) in td.injectivities.iter().zip(id.injectivities.iter()) {
            if ti == InjectivityFlag::Injective && ii != InjectivityFlag::Injective {
                return Err(loc.err_at(
                    span,
                    tname,
                    "type parameter injectivity '!' specification not satisfied",
                ));
            }
        }
    }

    let snap = arena.snapshot();
    let res = check_type_body_and_manifest_subsumption(
        arena,
        tname,
        (&id, impl_stamp),
        &td,
        type_align,
        span,
        loc,
    );
    if res.is_err() || !td.param_vars.is_empty() {
        arena.rollback(snap);
    }
    res
}

/// Checks manifest equation and concrete `Variant`/`Record`/`Open` representation conformance under parameter skolems.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `tname` - Type component name.
/// * `impl_pair` - `(&impl_decl, impl_stamp)`.
/// * `td` - Target [`TypeDeclInfo`].
/// * `type_align` - Stamp alignment map.
/// * `span` - Item [`SourceSpan`].
/// * `loc` - [`SigLocCtx`] diagnostic resolver.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on manifest, constructor, or field mismatch.
pub(super) fn check_type_body_and_manifest_subsumption(
    arena: &mut TypeArena,
    tname: &str,
    impl_pair: (&TypeDeclInfo, StampId),
    td: &TypeDeclInfo,
    type_align: &BTreeMap<StampId, TypeId>,
    span: SourceSpan,
    loc: &SigLocCtx<'_>,
) -> OlangResult<()> {
    let (id, impl_stamp) = impl_pair;
    let site = loc.site_at(span);
    let mut subst_i = BTreeMap::new();
    let mut subst_t = BTreeMap::new();
    let mut sk_args = Vec::with_capacity(td.param_vars.len());
    for (&iv, &tv) in id.param_vars.iter().zip(td.param_vars.iter()) {
        let (_, sk_ty) = arena.fresh_skolem("$tparam", u32::MAX, SkolemOrigin::PolyCheck);
        subst_i.insert(iv, sk_ty);
        subst_t.insert(tv, sk_ty);
        sk_args.push(sk_ty);
    }
    if let Some(tman) = td.manifest {
        let raw_impl = if let Some(iman) = id.manifest {
            arena.substitute_vars(iman, &subst_i, &mut BTreeMap::new(), &mut BTreeMap::new())?
        } else {
            arena.alloc(Ty::Constr {
                stamp: impl_stamp,
                display_name: id.display_name.clone(),
                args: sk_args,
            })
        };
        let inst_tman =
            arena.substitute_vars(tman, &subst_t, &mut BTreeMap::new(), &mut BTreeMap::new())?;
        let aligned_tman = replace_stamps_in_ty(arena, inst_tman, type_align)?;
        unify(arena, raw_impl, aligned_tman, UnifyMode::Standard, &site)
            .map_err(|_| loc.err_at(span, tname, "manifest type equation mismatch"))?;
    }
    match (&id.kind, &td.kind) {
        (_, SemTypeKind::Abstract | SemTypeKind::Alias(_))
        | (SemTypeKind::Open, SemTypeKind::Open) => Ok(()),
        (SemTypeKind::External(ia), SemTypeKind::External(ta)) if ia == ta => Ok(()),
        (SemTypeKind::Variant(ics), SemTypeKind::Variant(tcs)) => check_variant_ctors_subsumption(
            arena,
            (tname, span),
            (ics, tcs),
            (&subst_i, &subst_t),
            type_align,
            loc,
        ),
        (SemTypeKind::Record(ifs), SemTypeKind::Record(tfs)) => check_record_fields_subsumption(
            arena,
            (tname, span),
            (ifs, tfs),
            (&subst_i, &subst_t),
            type_align,
            loc,
        ),
        _ => Err(loc.err_at(
            span,
            tname,
            "type representation kind does not match signature specification",
        )),
    }
}

/// Checks variant constructor names, arities, payloads, and GADT return indices between `ics` and `tcs`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `owner_span` - `(tname, span)` pair.
/// * `ctor_slices` - `(&impl_ctors, &targ_ctors)`.
/// * `substs` - `(&impl_param_subst, &targ_param_subst)`.
/// * `type_align` - Stamp alignment map.
/// * `loc` - [`SigLocCtx`] diagnostic resolver.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on mismatched constructors.
pub(super) fn check_variant_ctors_subsumption(
    arena: &mut TypeArena,
    owner_span: (&str, SourceSpan),
    ctor_slices: (&[CtorInfo], &[CtorInfo]),
    substs: (
        &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
        &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
    ),
    type_align: &BTreeMap<StampId, TypeId>,
    loc: &SigLocCtx<'_>,
) -> OlangResult<()> {
    let (tname, span) = owner_span;
    let (ics, tcs) = ctor_slices;
    if ics.len() != tcs.len() {
        return Err(loc.err_at(span, tname, "variant constructor count mismatch"));
    }
    for (ic, tc_ctor) in ics.iter().zip(tcs.iter()) {
        if ic.name != tc_ctor.name {
            return Err(loc.err_at(
                span,
                &tc_ctor.name,
                "variant constructor name or order mismatch",
            ));
        }
        check_single_ctor_subsumption(arena, (ic, tc_ctor), substs, type_align, span, loc)?;
    }
    Ok(())
}

/// Checks payload and GADT return compatibility for a single constructor pair `(ic, tc_ctor)`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ctors` - `(&impl_ctor, &targ_ctor)`.
/// * `substs` - `(&impl_param_subst, &targ_param_subst)`.
/// * `type_align` - Stamp alignment map.
/// * `span` - Item [`SourceSpan`].
/// * `loc` - [`SigLocCtx`] diagnostic resolver.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on constructor payload or return mismatch.
pub(super) fn check_single_ctor_subsumption(
    arena: &mut TypeArena,
    ctors: (&CtorInfo, &CtorInfo),
    substs: (
        &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
        &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
    ),
    type_align: &BTreeMap<StampId, TypeId>,
    span: SourceSpan,
    loc: &SigLocCtx<'_>,
) -> OlangResult<()> {
    let (ic, tc_ctor) = ctors;
    let site = loc.site_at(span);
    let (mut si, mut st) = (substs.0.clone(), substs.1.clone());
    if ic.gadt_flag == crate::types::GadtFlag::GeneralizedGadt
        || tc_ctor.gadt_flag == crate::types::GadtFlag::GeneralizedGadt
    {
        for &uv in &ic.universal_vars {
            si.entry(uv)
                .or_insert_with(|| arena.fresh_var(TypeLevel::new(u32::MAX - 1)).1);
        }
        for (_, ev) in &ic.existential_vars {
            si.entry(*ev)
                .or_insert_with(|| arena.fresh_var(TypeLevel::new(u32::MAX - 1)).1);
        }
        for &uv in &tc_ctor.universal_vars {
            st.entry(uv).or_insert_with(|| {
                arena
                    .fresh_skolem("$gadt_sig", u32::MAX, SkolemOrigin::PolyCheck)
                    .1
            });
        }
        for (_, ev) in &tc_ctor.existential_vars {
            st.entry(*ev).or_insert_with(|| {
                arena
                    .fresh_skolem("$gadt_ex", u32::MAX, SkolemOrigin::PolyCheck)
                    .1
            });
        }
    }
    match (&ic.payload, &tc_ctor.payload) {
        (CtorPayload::Nullary, CtorPayload::Nullary) => {}
        (CtorPayload::Tuple(its), CtorPayload::Tuple(tts)) if its.len() == tts.len() => {
            for (&it, &tt) in its.iter().zip(tts.iter()) {
                let i_inst =
                    arena.substitute_vars(it, &si, &mut BTreeMap::new(), &mut BTreeMap::new())?;
                let t_inst =
                    arena.substitute_vars(tt, &st, &mut BTreeMap::new(), &mut BTreeMap::new())?;
                let t_aligned = replace_stamps_in_ty(arena, t_inst, type_align)?;
                unify(arena, i_inst, t_aligned, UnifyMode::Standard, &site).map_err(|_| {
                    loc.err_at(span, &tc_ctor.name, "constructor payload type mismatch")
                })?;
            }
        }
        (CtorPayload::InlineRecord(ifs), CtorPayload::InlineRecord(tfs)) => {
            check_record_fields_subsumption(
                arena,
                (&tc_ctor.name, span),
                (ifs, tfs),
                (&si, &st),
                type_align,
                loc,
            )?;
        }
        _ => {
            return Err(loc.err_at(
                span,
                &tc_ctor.name,
                "constructor payload arity or inline-record mismatch",
            ));
        }
    }
    for (&ira, &tra) in ic.ret_args.iter().zip(tc_ctor.ret_args.iter()) {
        let i_inst = arena.substitute_vars(ira, &si, &mut BTreeMap::new(), &mut BTreeMap::new())?;
        let t_inst = arena.substitute_vars(tra, &st, &mut BTreeMap::new(), &mut BTreeMap::new())?;
        let t_aligned = replace_stamps_in_ty(arena, t_inst, type_align)?;
        unify(arena, i_inst, t_aligned, UnifyMode::Standard, &site)
            .map_err(|_| loc.err_at(span, &tc_ctor.name, "GADT return type mismatch"))?;
    }
    Ok(())
}

/// Checks record field names, order, mutability, `[@atomic]`, and field types between `ifs` and `tfs`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `owner_span` - `(owner_name, span)`.
/// * `field_slices` - `(&impl_fields, &targ_fields)`.
/// * `substs` - `(&impl_param_subst, &targ_param_subst)`.
/// * `type_align` - Stamp alignment map.
/// * `loc` - [`SigLocCtx`] diagnostic resolver.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on field name, mutability, `[@atomic]`, or type mismatch.
pub(super) fn check_record_fields_subsumption(
    arena: &mut TypeArena,
    owner_span: (&str, SourceSpan),
    field_slices: (&[FieldInfo], &[FieldInfo]),
    substs: (
        &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
        &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
    ),
    type_align: &BTreeMap<StampId, TypeId>,
    loc: &SigLocCtx<'_>,
) -> OlangResult<()> {
    let (owner, span) = owner_span;
    let (ifs, tfs) = field_slices;
    if ifs.len() != tfs.len() {
        return Err(loc.err_at(span, owner, "record field count mismatch"));
    }
    let site = loc.site_at(span);
    for (ifld, tfld) in ifs.iter().zip(tfs.iter()) {
        if ifld.name != tfld.name {
            return Err(loc.err_at(span, &tfld.name, "record field name or order mismatch"));
        }
        if ifld.mutability != tfld.mutability || ifld.atomic != tfld.atomic {
            return Err(loc.err_at(
                span,
                &tfld.name,
                "record field mutability or [@atomic] mismatch",
            ));
        }
        let i_inst = arena.substitute_vars(
            ifld.field_ty,
            substs.0,
            &mut BTreeMap::new(),
            &mut BTreeMap::new(),
        )?;
        let t_inst = arena.substitute_vars(
            tfld.field_ty,
            substs.1,
            &mut BTreeMap::new(),
            &mut BTreeMap::new(),
        )?;
        let t_aligned = replace_stamps_in_ty(arena, t_inst, type_align)?;
        unify(arena, i_inst, t_aligned, UnifyMode::Standard, &site)
            .map_err(|_| loc.err_at(span, &tfld.name, "record field type mismatch"))?;
    }
    Ok(())
}

/// Verifies `exception` declarations and `module type` specifications in `tbody` against `ibody`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ibody` - Implementation [`ModuleSigBody`].
/// * `tbody` - Target [`ModuleSigBody`].
/// * `type_align` - Stamp alignment map.
/// * `span` - Fallback [`SourceSpan`].
/// * `loc` - [`SigLocCtx`] diagnostic resolver.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on missing or incompatible `exception` or `module type` items.
pub(super) fn check_exceptions_and_mod_types_subsumption(
    arena: &mut TypeArena,
    ibody: &ModuleSigBody,
    tbody: &ModuleSigBody,
    type_align: &BTreeMap<StampId, TypeId>,
    span: SourceSpan,
    loc: &SigLocCtx<'_>,
) -> OlangResult<()> {
    let empty_s = BTreeMap::new();
    for item in &tbody.ordered_items {
        match item {
            SigOrderedItem::Exception(ename) => {
                let ispan = tbody
                    .item_spans
                    .get(&(3, ename.clone()))
                    .copied()
                    .unwrap_or(span);
                tbody.ctors.get(ename).into_iter().try_for_each(|t_exn| {
                    let Some(i_exn) = ibody
                        .ctors
                        .get(ename)
                        .filter(|c| c.owner_stamp == PrimTy::Exn.builtin_stamp())
                    else {
                        return Err(loc.err_at(
                            ispan,
                            ename,
                            "missing required exception declaration",
                        ));
                    };
                    let snap = arena.snapshot();
                    let res = check_single_ctor_subsumption(
                        arena,
                        (i_exn, t_exn),
                        (&empty_s, &empty_s),
                        type_align,
                        ispan,
                        loc,
                    );
                    arena.rollback(snap);
                    res
                })?;
            }
            SigOrderedItem::ModuleType(mtname, targ_sid_opt) => {
                let ispan = tbody
                    .item_spans
                    .get(&(5, mtname.clone()))
                    .copied()
                    .unwrap_or(span);
                let Some(&impl_mt_sid) = ibody.mod_types.get(mtname) else {
                    return Err(loc.err_at(
                        ispan,
                        mtname,
                        "missing required module type declaration",
                    ));
                };
                if let Some(targ_mt_sid) = targ_sid_opt {
                    let impl_has_manifest = ibody.ordered_items.iter().any(
                        |it| matches!(it, SigOrderedItem::ModuleType(n, Some(_)) if n == mtname),
                    );
                    if !impl_has_manifest {
                        return Err(loc.err_at(
                            ispan,
                            mtname,
                            "abstract module type cannot satisfy manifest module type specification",
                        ));
                    }
                    let aligned_targ = rewrite_sig_stamps(arena, *targ_mt_sid, type_align)?;
                    let _ =
                        check_sig_subsumption_mode(arena, impl_mt_sid, aligned_targ, ispan, loc)?;
                    let _ =
                        check_sig_subsumption_mode(arena, aligned_targ, impl_mt_sid, ispan, loc)?;
                }
            }
            SigOrderedItem::Type(..)
            | SigOrderedItem::Value(_)
            | SigOrderedItem::Module(_)
            | SigOrderedItem::ModuleAlias(..)
            | SigOrderedItem::Class(_)
            | SigOrderedItem::ClassType(_) => {}
        }
    }
    Ok(())
}

/// Verifies `class` and `class type` specifications in `tbody` against `ibody`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ibody` - Implementation [`ModuleSigBody`].
/// * `tbody` - Target [`ModuleSigBody`].
/// * `type_align` - Stamp alignment map.
/// * `span` - Fallback [`SourceSpan`].
/// * `loc` - [`SigLocCtx`] diagnostic resolver.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on missing or incompatible `class` / `class type` specs.
pub(super) fn check_classes_subsumption(
    arena: &mut TypeArena,
    ibody: &ModuleSigBody,
    tbody: &ModuleSigBody,
    type_align: &BTreeMap<StampId, TypeId>,
    span: SourceSpan,
    loc: &SigLocCtx<'_>,
) -> OlangResult<()> {
    for (cname, t_cls) in &tbody.classes {
        let ispan = tbody
            .item_spans
            .get(&(6, cname.clone()))
            .copied()
            .unwrap_or(span);
        let Some(i_cls) = ibody.classes.get(cname) else {
            return Err(loc.err_at(ispan, cname, "missing required class specification"));
        };
        check_single_class_info_subsumption(
            arena,
            (cname, ispan),
            (i_cls, t_cls),
            type_align,
            loc,
        )?;
    }
    for (ctname, t_ct) in &tbody.class_types {
        let ispan = tbody
            .item_spans
            .get(&(7, ctname.clone()))
            .copied()
            .unwrap_or(span);
        let Some(i_ct) = ibody.class_types.get(ctname) else {
            return Err(loc.err_at(ispan, ctname, "missing required class type specification"));
        };
        check_single_class_info_subsumption(arena, (ctname, ispan), (i_ct, t_ct), type_align, loc)?;
    }
    Ok(())
}

/// Verifies virtuality, parameter arity, and constructor/object type conformance between two [`ClassInfo`]s.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `name_span` - `(name, span)` pair.
/// * `classes` - `(&impl_class, &targ_class)`.
/// * `type_align` - Stamp alignment map.
/// * `loc` - [`SigLocCtx`] diagnostic resolver.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on arity, virtuality, or method/ivar mismatch.
pub(super) fn check_single_class_info_subsumption(
    arena: &mut TypeArena,
    name_span: (&str, SourceSpan),
    classes: (&ClassInfo, &ClassInfo),
    type_align: &BTreeMap<StampId, TypeId>,
    loc: &SigLocCtx<'_>,
) -> OlangResult<()> {
    let (name, span) = name_span;
    let (i_cls, t_cls) = classes;
    if i_cls.type_params.len() != t_cls.type_params.len() {
        return Err(loc.err_at(span, name, "class type parameter arity mismatch"));
    }
    if t_cls.virtual_flag == VirtualFlag::Concrete && i_cls.virtual_flag == VirtualFlag::Virtual {
        return Err(loc.err_at(
            span,
            name,
            "virtual class cannot satisfy concrete class specification",
        ));
    }
    let snap = arena.snapshot();
    let res = (|| {
        let mut si = BTreeMap::new();
        let mut st = BTreeMap::new();
        for (&iv, &tv) in i_cls.type_params.iter().zip(t_cls.type_params.iter()) {
            let (_, sk) = arena.fresh_skolem("$cparam", u32::MAX, SkolemOrigin::PolyCheck);
            si.insert(iv, sk);
            st.insert(tv, sk);
        }
        let i_ty = arena.substitute_vars(
            i_cls.constructor_ty,
            &si,
            &mut BTreeMap::new(),
            &mut BTreeMap::new(),
        )?;
        let t_ty = arena.substitute_vars(
            t_cls.constructor_ty,
            &st,
            &mut BTreeMap::new(),
            &mut BTreeMap::new(),
        )?;
        let t_aligned = replace_stamps_in_ty(arena, t_ty, type_align)?;
        let site = loc.site_at(span);
        check_subtype(arena, i_ty, t_aligned, &site)
            .map_err(|_| loc.err_at(span, name, "class signature mismatch"))
    })();
    arena.rollback(snap);
    res
}

/// Verifies that `impl_scheme` is at least as polymorphic as `targ_scheme` under `type_align`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `impl_scheme` - Implementation [`TypeScheme`].
/// * `targ_scheme` - Target signature [`TypeScheme`].
/// * `type_align` - Abstract-to-implementation stamp substitution map.
/// * `name_span` - `(vname, span)` pair.
/// * `loc` - [`SigLocCtx`] diagnostic resolver.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] if `impl_scheme` cannot instantiate to `targ_scheme`.
pub(super) fn check_scheme_instance(
    arena: &mut TypeArena,
    impl_scheme: &TypeScheme,
    targ_scheme: &TypeScheme,
    type_align: &BTreeMap<StampId, TypeId>,
    name_span: (&str, SourceSpan),
    loc: &SigLocCtx<'_>,
) -> OlangResult<()> {
    let (vname, span) = name_span;
    let snap = arena.snapshot();
    let mut impl_vars = impl_scheme.vars.clone();
    let mut impl_body = impl_scheme.body;
    if let Some(Ty::Poly(inner)) = arena
        .repr(impl_body)
        .ok()
        .and_then(|r| arena.get(r).ok())
        .cloned()
    {
        for v in inner.vars {
            if !impl_vars.contains(&v) {
                impl_vars.push(v);
            }
        }
        impl_body = inner.body;
    }
    let eff_impl = TypeScheme {
        vars: impl_vars,
        body: impl_body,
    };
    let inst_impl = arena.instantiate(&eff_impl, TypeLevel::new(u32::MAX - 1))?;
    let skolemized_targ = arena.skolemize_poly_check(targ_scheme)?;
    let aligned_targ = replace_stamps_in_ty(arena, skolemized_targ, type_align)?;
    let site = loc.site_at(span);
    let ok = unify(
        arena,
        inst_impl,
        aligned_targ,
        UnifyMode::SignatureSubsumption,
        &site,
    )
    .is_ok();
    arena.rollback(snap);
    if !ok {
        return Err(loc.err_at(
            span,
            vname,
            "value type does not match signature specification",
        ));
    }
    Ok(())
}

/// Seals abstract types in `target_sig` with fresh generative stamps (e.g. `A.t` vs `B.t`).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `target_sig` - Target [`SigId`].
/// * `mod_prefix` - Optional module prefix (`Some("A")` -> `"A.t"`).
///
/// # Returns
/// Cloned and sealed [`SigId`].
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn seal_ascribed_signature(
    arena: &mut TypeArena,
    target_sig: SigId,
    mod_prefix: Option<&str>,
) -> OlangResult<SigId> {
    let SemSig::Structure(mut body) = arena.get_sig(target_sig)?.clone() else {
        return Ok(target_sig);
    };
    let mut stamp_subst = BTreeMap::new();
    for (tname, &old_stamp) in &body.types.clone() {
        if let Some(mut decl) = arena.get_type_decl(old_stamp).cloned()
            && ((decl.manifest.is_none() && matches!(decl.kind, SemTypeKind::Abstract))
                || decl.private_flag == PrivateFlag::Private)
        {
            let fresh = arena.fresh_stamp();
            let disp = mod_prefix.map_or_else(|| tname.clone(), |p| format!("{p}.{tname}"));
            match &mut decl.kind {
                SemTypeKind::Variant(ctors) => {
                    for c in ctors {
                        c.owner_stamp = fresh;
                        c.owner_name.clone_from(&disp);
                    }
                    for bc in body.ctors.values_mut() {
                        if bc.owner_stamp == old_stamp {
                            bc.owner_stamp = fresh;
                            bc.owner_name.clone_from(&disp);
                        }
                    }
                }
                SemTypeKind::Record(fields) => {
                    for f in fields {
                        f.owner_stamp = fresh;
                        f.owner_name.clone_from(&disp);
                    }
                    for bf in body.fields.values_mut() {
                        if bf.owner_stamp == old_stamp {
                            bf.owner_stamp = fresh;
                            bf.owner_name.clone_from(&disp);
                        }
                    }
                }
                SemTypeKind::Abstract
                | SemTypeKind::Alias(_)
                | SemTypeKind::Open
                | SemTypeKind::External(_) => {}
            }
            arena.register_type_decl(TypeDeclInfo {
                stamp: fresh,
                display_name: disp.clone(),
                ..decl
            });
            body.types.insert(tname.clone(), fresh);
            for item in &mut body.ordered_items {
                if let SigOrderedItem::Type(n, st) = item
                    && n == tname
                {
                    *st = fresh;
                }
            }
            let repl = arena.alloc(Ty::Constr {
                stamp: fresh,
                display_name: disp,
                args: Vec::new(),
            });
            stamp_subst.insert(old_stamp, repl);
        }
    }
    if !stamp_subst.is_empty() {
        rewrite_body_stamps(arena, &mut body, &stamp_subst)?;
    }
    for (sub_name, mentry) in &mut body.modules {
        let sub_prefix = mod_prefix.map_or_else(|| sub_name.clone(), |p| format!("{p}.{sub_name}"));
        mentry.sig_id = seal_ascribed_signature(arena, mentry.sig_id, Some(&sub_prefix))?;
    }
    Ok(arena.alloc_sig(SemSig::Structure(body)))
}
