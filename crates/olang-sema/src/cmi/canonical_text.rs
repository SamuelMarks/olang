// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Deterministic canonical OCaml 5.5 signature pretty-printer and self-prefix stripper.

use crate::types::AtomicFieldFlag;
use crate::types::ClassInfo;
use crate::types::CtorInfo;
use crate::types::CtorPayload;
use crate::types::FieldInfo;
use crate::types::GadtFlag;
use crate::types::ImmediateFlag;
use crate::types::ModuleSigBody;
use crate::types::PolyTagSpec;
use crate::types::PrimTy;
use crate::types::SemFunctorParam;
use crate::types::SemSig;
use crate::types::SemTypeKind;
use crate::types::SigId;
use crate::types::SigOrderedItem;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeDeclInfo;
use crate::types::TypeId;
use crate::types::UnboxedFlag;
use crate::types::builtin_stamps;
use olang_syntax::ast::InjectivityFlag;
use olang_syntax::ast::MutableFlag;
use olang_syntax::ast::ParamLabel;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::Variance;
use olang_syntax::ast::VirtualFlag;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeVarId;
use olang_types::compiler::UpperIdent;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::fmt::Write as _;

/// Renders the `idx`-th canonical OCaml type parameter identifier (`'a`..`'z`, `'a1`..`'z1`, `'a2`...).
///
/// Matches [`TypeArena::seed_param_var_names`] so declarations with `> 26` type parameters never collide.
///
/// # Arguments
/// * `idx` - 0-based parameter index.
///
/// # Returns
/// Canonical type variable token with leading `'`.
pub(super) fn canonical_param_var_name(idx: usize) -> String {
    let rem = idx.checked_rem(26).unwrap_or(0);
    let cycle = idx.checked_div(26).unwrap_or(0);
    let letter = char::from(b'a'.saturating_add(u8::try_from(rem).unwrap_or(0)));
    if cycle == 0 {
        format!("'{letter}")
    } else {
        format!("'{letter}{cycle}")
    }
}

/// Formats `[@@deprecated ...]` and `[@@alert ...]` suffixes attached to `(ns_tag, item_name)` in `body`.
///
/// # Arguments
/// * `body` - Enclosing [`ModuleSigBody`].
/// * `ns_tag` - Namespace tag (`1` = `Type`, `2` = `Value`, `3` = `Exception`/`Ctor`, `4` = `Module`, `5` = `ModuleType`, `6` = `Class`, `7` = `ClassType`).
/// * `item_name` - Item identifier string.
///
/// # Returns
/// Formatted attribute suffix (empty when no alerts are attached).
pub(super) fn format_item_alert_suffix(
    body: &ModuleSigBody,
    ns_tag: u8,
    item_name: &str,
) -> String {
    let Some(alerts) = body.item_alerts.get(&(ns_tag, item_name.to_owned())) else {
        return String::new();
    };
    let mut out = String::new();
    for (alert_name, alert_msg) in alerts {
        if alert_name == "deprecated" {
            if alert_msg.is_empty() {
                out.push_str(" [@@deprecated]");
            } else {
                let _ = write!(out, " [@@deprecated {alert_msg:?}]");
            }
        } else if alert_msg.is_empty() {
            let _ = write!(out, " [@@alert {alert_name}]");
        } else {
            let _ = write!(out, " [@@alert {alert_name} {alert_msg:?}]");
        }
    }
    out
}

/// Keyword introducing a `type` or mutually recursive `and` specification line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TypeDeclKeyword {
    /// Leading `type` keyword.
    Type,
    /// Mutually recursive `and` continuation keyword.
    And,
}

impl TypeDeclKeyword {
    /// Returns `"type"` or `"and"`.
    ///
    /// # Returns
    /// Canonical keyword slice.
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Type => "type",
            Self::And => "and",
        }
    }
}

/// Computes `type` vs `and` keywords for `ordered_items` so forward-referencing mutually recursive
/// type blocks emit `type ... and ...` while non-mutual declarations remain separate `type` lines.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `items` - Ordered [`SigOrderedItem`] slice.
///
/// # Returns
/// Per-item [`TypeDeclKeyword`] table aligned with `items`.
pub(super) fn compute_type_item_keywords(
    arena: &TypeArena,
    items: &[SigOrderedItem],
) -> Vec<TypeDeclKeyword> {
    let mut kws = vec![TypeDeclKeyword::Type; items.len()];
    let mut i = 0;
    while i < items.len() {
        let Some(SigOrderedItem::Type(_, _)) = items.get(i) else {
            i = i.saturating_add(1);
            continue;
        };
        let run_start = i;
        let mut stamp_to_idx = BTreeMap::new();
        let mut run_stamps = Vec::new();
        while let Some(SigOrderedItem::Type(_, st)) = items.get(i) {
            stamp_to_idx.insert(*st, i);
            run_stamps.push((i, *st));
            i = i.saturating_add(1);
        }
        let mut mutual_until: Option<usize> = None;
        for ((pos, st), slot) in run_stamps.into_iter().zip(kws.iter_mut().skip(run_start)) {
            if mutual_until.is_some_and(|end_idx| pos <= end_idx) {
                *slot = TypeDeclKeyword::And;
            }
            let mut refs = BTreeSet::new();
            collect_decl_referenced_stamps(arena, st, &mut refs);
            for ref_st in refs {
                if let Some(&target_pos) = stamp_to_idx.get(&ref_st)
                    && target_pos > pos
                {
                    mutual_until = Some(mutual_until.map_or(target_pos, |c| c.max(target_pos)));
                }
            }
        }
    }
    kws
}

/// Collects all [`StampId`]s referenced inside `stamp`'s [`TypeDeclInfo`] and parameter constraints.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `stamp` - Owner [`StampId`].
/// * `out` - Destination [`StampId`] set.
pub(super) fn collect_decl_referenced_stamps(
    arena: &TypeArena,
    stamp: StampId,
    out: &mut BTreeSet<StampId>,
) {
    let Some(decl) = arena.get_type_decl(stamp) else {
        return;
    };
    let mut seen_tys = BTreeSet::new();
    let mut seen_rows = BTreeSet::new();
    if let Some(m) = decl.manifest {
        collect_ty_referenced_stamps(arena, m, &mut seen_tys, &mut seen_rows, out);
    }
    for &(_, bound_ty) in arena.type_param_constraints(stamp) {
        collect_ty_referenced_stamps(arena, bound_ty, &mut seen_tys, &mut seen_rows, out);
    }
    match &decl.kind {
        SemTypeKind::Abstract | SemTypeKind::Open | SemTypeKind::External(_) => {}
        SemTypeKind::Alias(t) => {
            collect_ty_referenced_stamps(arena, *t, &mut seen_tys, &mut seen_rows, out);
        }
        SemTypeKind::Record(fields) => {
            for f in fields {
                collect_ty_referenced_stamps(arena, f.field_ty, &mut seen_tys, &mut seen_rows, out);
            }
        }
        SemTypeKind::Variant(ctors) => {
            for c in ctors {
                for &rt in &c.ret_args {
                    collect_ty_referenced_stamps(arena, rt, &mut seen_tys, &mut seen_rows, out);
                }
                match &c.payload {
                    CtorPayload::Nullary => {}
                    CtorPayload::Tuple(ts) => {
                        for &t in ts {
                            collect_ty_referenced_stamps(
                                arena,
                                t,
                                &mut seen_tys,
                                &mut seen_rows,
                                out,
                            );
                        }
                    }
                    CtorPayload::InlineRecord(fs) => {
                        for f in fs {
                            collect_ty_referenced_stamps(
                                arena,
                                f.field_ty,
                                &mut seen_tys,
                                &mut seen_rows,
                                out,
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Recursively collects nominal [`StampId`]s reachable from `ty_id` with cycle guards.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty_id` - Root [`TypeId`].
/// * `seen_tys` - Visited canonical [`TypeId`] guard set.
/// * `seen_rows` - Visited `(kind, raw_row_idx)` guard set for cyclic rows.
/// * `out` - Destination [`StampId`] set.
pub(crate) fn collect_ty_referenced_stamps(
    arena: &TypeArena,
    ty_id: TypeId,
    seen_tys: &mut BTreeSet<TypeId>,
    seen_rows: &mut BTreeSet<(u8, u32)>,
    out: &mut BTreeSet<StampId>,
) {
    let Ok((root, node)) = arena.repr(ty_id).and_then(|r| arena.get(r).map(|n| (r, n))) else {
        return;
    };
    if !seen_tys.insert(root) {
        return;
    }
    match node {
        Ty::Var(_) | Ty::Prim(_) | Ty::Skolem(_) => {}
        Ty::Tuple(slots) => {
            for &(_, sub_t) in slots {
                collect_ty_referenced_stamps(arena, sub_t, seen_tys, seen_rows, out);
            }
        }
        Ty::Arrow {
            domain, codomain, ..
        } => {
            collect_ty_referenced_stamps(arena, *domain, seen_tys, seen_rows, out);
            collect_ty_referenced_stamps(arena, *codomain, seen_tys, seen_rows, out);
        }
        Ty::ModArrow { codomain, .. } => {
            collect_ty_referenced_stamps(arena, *codomain, seen_tys, seen_rows, out);
        }
        Ty::Constr { stamp, args, .. } => {
            out.insert(*stamp);
            for &arg_t in args {
                collect_ty_referenced_stamps(arena, arg_t, seen_tys, seen_rows, out);
            }
        }
        Ty::Poly(scheme) => {
            collect_ty_referenced_stamps(arena, scheme.body, seen_tys, seen_rows, out);
        }
        Ty::PolyVariant(pr_id) => {
            if let Ok((canon, row)) = arena.repr_poly_row(*pr_id)
                && seen_rows.insert((0, canon.raw()))
            {
                for spec in row.tags.values() {
                    match spec {
                        PolyTagSpec::Nullary => {}
                        PolyTagSpec::Single(p) => {
                            collect_ty_referenced_stamps(arena, *p, seen_tys, seen_rows, out);
                        }
                        PolyTagSpec::Conjunctive { payloads, .. } => {
                            for &p in payloads {
                                collect_ty_referenced_stamps(arena, p, seen_tys, seen_rows, out);
                            }
                        }
                    }
                }
                if let Some(rt) = row.row_tail {
                    collect_ty_referenced_stamps(arena, rt, seen_tys, seen_rows, out);
                }
            }
        }
        Ty::Object(or_id) => {
            if let Ok((canon, row)) = arena.repr_obj_row(*or_id)
                && seen_rows.insert((1, canon.raw()))
            {
                for entry in row.methods.values() {
                    collect_ty_referenced_stamps(arena, entry.ty, seen_tys, seen_rows, out);
                }
                if let Some(rt) = row.row_tail {
                    collect_ty_referenced_stamps(arena, rt, seen_tys, seen_rows, out);
                }
            }
        }
        Ty::Package { constraints, .. } => {
            for &(_, ct) in constraints {
                collect_ty_referenced_stamps(arena, ct, seen_tys, seen_rows, out);
            }
        }
    }
}

/// Formats a `class` or `class type` specification line into `out`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `head_kw` - `"class"` or `"class type"`.
/// * `sep` - `":"` for classes or `"="` for class types.
/// * `info` - [`ClassInfo`].
/// * `alert_s` - Alert suffix string.
/// * `out` - Destination string buffer.
pub(super) fn format_class_or_type_sig_line(
    arena: &TypeArena,
    head_kw: &str,
    sep: &str,
    info: &ClassInfo,
    alert_s: &str,
    out: &mut String,
) {
    let tp = format_class_params_prefix(arena, info.stamp, &info.type_params);
    let virt = if info.virtual_flag == VirtualFlag::Virtual {
        "virtual "
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "{head_kw} {virt}{tp}{} {sep} {}{alert_s}",
        info.name,
        format_class_sig_inline(arena, info)
    );
}

/// Formats a [`ModuleSigBody`] into deterministic canonical OCaml signature lines (without `;;`).
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `body` - Elaborated [`ModuleSigBody`].
///
/// # Returns
/// Canonical multi-line signature string verified by `olang-test check-cmi`.
#[must_use]
pub fn format_sig_body_canonical(arena: &TypeArena, body: &ModuleSigBody) -> String {
    let mut out = String::new();
    let mut emitted_exceptions = BTreeSet::new();
    let type_kws = compute_type_item_keywords(arena, &body.ordered_items);
    for (idx, item) in body.ordered_items.iter().enumerate() {
        match item {
            SigOrderedItem::Type(name, stamp) => {
                let alert_s = format_item_alert_suffix(body, 1, name);
                let kw = type_kws.get(idx).copied().unwrap_or(TypeDeclKeyword::Type);
                format_type_decl_sig(arena, kw, name, *stamp, &alert_s, &mut out);
            }
            SigOrderedItem::Value(name) => {
                if let Some(v) = body.values.get(name) {
                    let display_key = format_sig_val_name(name);
                    let alert_s = format_item_alert_suffix(body, 2, name);
                    let _ = writeln!(
                        out,
                        "val {display_key} : {}{alert_s}",
                        arena.format_scheme(&v.scheme)
                    );
                }
            }
            SigOrderedItem::Exception(name) => {
                emitted_exceptions.insert(name.clone());
                if let Some(c) = body.ctors.get(name) {
                    let alert_s = format_item_alert_suffix(body, 3, name);
                    format_exception_sig(arena, name, c, &alert_s, &mut out);
                }
            }
            SigOrderedItem::Module(mname) => {
                if let Some(m) = body.modules.get(mname) {
                    let raw_sig = format_sem_sig_inline(arena, m.sig_id);
                    let sig_s = strip_unqualified_self_mod_prefix(&raw_sig, mname);
                    let alert_s = format_item_alert_suffix(body, 4, mname);
                    let _ = writeln!(out, "module {mname} : {sig_s}{alert_s}");
                }
            }
            SigOrderedItem::ModuleType(mtname, sid_opt) => {
                let alert_s = format_item_alert_suffix(body, 5, mtname);
                if let Some(sid) = sid_opt {
                    let sig_s = format_sem_sig_inline(arena, *sid);
                    let _ = writeln!(out, "module type {mtname} = {sig_s}{alert_s}");
                } else {
                    let _ = writeln!(out, "module type {mtname}{alert_s}");
                }
            }
            SigOrderedItem::Class(cname) => {
                if let Some(c) = body.classes.get(cname) {
                    let alert_s = format_item_alert_suffix(body, 6, cname);
                    format_class_or_type_sig_line(arena, "class", ":", c, &alert_s, &mut out);
                }
            }
            SigOrderedItem::ClassType(ctname) => {
                if let Some(ct) = body.class_types.get(ctname) {
                    let alert_s = format_item_alert_suffix(body, 7, ctname);
                    format_class_or_type_sig_line(arena, "class type", "=", ct, &alert_s, &mut out);
                }
            }
            SigOrderedItem::ModuleAlias(mname, target) => {
                let alert_s = format_item_alert_suffix(body, 4, mname);
                let _ = writeln!(out, "module {mname} = {target}{alert_s}");
            }
        }
    }
    for ext_c in &body.ext_ctors {
        if ext_c.owner_stamp == PrimTy::Exn.builtin_stamp()
            && emitted_exceptions.contains(&ext_c.name)
        {
            continue;
        }
        let alert_s = format_item_alert_suffix(body, 3, &ext_c.name);
        format_ext_ctor_sig(arena, ext_c, &alert_s, &mut out);
    }
    out
}

/// Formats a `type ... += [private] ...` extensible variant constructor specification line into `out`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `c` - Extensible [`CtorInfo`].
/// * `alert_suffix` - Formatted `[@@deprecated]` / `[@@alert]` suffix.
/// * `out` - Destination string buffer.
pub(super) fn format_ext_ctor_sig(
    arena: &TypeArena,
    c: &CtorInfo,
    alert_suffix: &str,
    out: &mut String,
) {
    let arity = arena.get_type_decl(c.owner_stamp).map_or_else(
        || {
            if c.owner_stamp == builtin_stamps::EFFECT_T {
                1
            } else {
                c.ret_args.len()
            }
        },
        |d| d.param_vars.len(),
    );
    let mut seeded = TypeArena::seed_param_var_names(&c.universal_vars);
    let params_prefix = if arity == 0 {
        String::new()
    } else if arity == 1 {
        if c.gadt_flag == GadtFlag::GeneralizedGadt {
            String::from("_ ")
        } else {
            String::from("'a ")
        }
    } else {
        let ps: Vec<String> = (0..arity)
            .map(|i| {
                if c.gadt_flag == GadtFlag::GeneralizedGadt {
                    String::from("_")
                } else {
                    canonical_param_var_name(i)
                }
            })
            .collect();
        format!("({}) ", ps.join(", "))
    };
    let priv_kw = if arena.is_private_ext_ctor(c.owner_stamp, &c.name) {
        "private "
    } else {
        ""
    };
    let ctor_s = format_variant_ctor_sig(arena, &c.owner_name, c, &mut seeded);
    let _ = writeln!(
        out,
        "type {params_prefix}{} += {priv_kw}{ctor_s}{alert_suffix}",
        c.owner_name
    );
}

/// Formats an `exception` specification line into `out`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `name` - Exception constructor name.
/// * `c` - [`CtorInfo`].
/// * `alert_suffix` - Formatted `[@@deprecated]` / `[@@alert]` suffix.
/// * `out` - Destination string buffer.
pub(super) fn format_exception_sig(
    arena: &TypeArena,
    name: &str,
    c: &CtorInfo,
    alert_suffix: &str,
    out: &mut String,
) {
    let mut vars = BTreeMap::new();
    match &c.payload {
        CtorPayload::Nullary => {
            let _ = writeln!(out, "exception {name}{alert_suffix}");
        }
        CtorPayload::Tuple(tys) => {
            let parts: Vec<String> = tys
                .iter()
                .map(|&t| arena.format_type_seeded(t, true, &mut vars))
                .collect();
            let _ = writeln!(
                out,
                "exception {name} of {}{alert_suffix}",
                parts.join(" * ")
            );
        }
        CtorPayload::InlineRecord(fields) => {
            let f_s = format_record_fields_inline(arena, fields, &mut vars);
            let _ = writeln!(out, "exception {name} of {{ {f_s} }}{alert_suffix}");
        }
    }
}

/// Formats bracketed `[+'a, -'b] ` class type parameters (preserving variances and `> 26` parameters).
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `class_stamp` - Class or class-type [`StampId`].
/// * `type_params` - Formal class [`TypeVarId`]s.
///
/// # Returns
/// Bracketed parameter prefix string with trailing space, or empty string when nullary.
pub(super) fn format_class_params_prefix(
    arena: &TypeArena,
    class_stamp: StampId,
    type_params: &[TypeVarId],
) -> String {
    if type_params.is_empty() {
        return String::new();
    }
    let variances = arena.class_variances(class_stamp);
    let parts: Vec<String> = (0..type_params.len())
        .map(|idx| {
            let v = variances
                .and_then(|vs| vs.get(idx))
                .copied()
                .unwrap_or(Variance::Invariant);
            let v_str = param_prefix(v, InjectivityFlag::NonInjective);
            format!("{v_str}{}", canonical_param_var_name(idx))
        })
        .collect();
    format!("[{}] ", parts.join(", "))
}

/// Formats the `+'a ` or `('a, 'b, ..., 'a1) ` type parameter prefix of a [`TypeDeclInfo`].
///
/// # Arguments
/// * `decl` - [`TypeDeclInfo`].
///
/// # Returns
/// Trailing-space parameter prefix string (empty when nullary).
pub(super) fn format_type_params_prefix(decl: &TypeDeclInfo) -> String {
    let emit_inj =
        matches!(decl.kind, SemTypeKind::Abstract) || decl.private_flag == PrivateFlag::Private;
    let p_marker = |idx: usize| -> &'static str {
        let v = decl
            .variances
            .get(idx)
            .copied()
            .unwrap_or(Variance::Invariant);
        let inj = if emit_inj {
            decl.injectivities
                .get(idx)
                .copied()
                .unwrap_or(InjectivityFlag::NonInjective)
        } else {
            InjectivityFlag::NonInjective
        };
        param_prefix(v, inj)
    };
    if decl.param_vars.is_empty() {
        String::new()
    } else if decl.param_vars.len() == 1 {
        let v_str = p_marker(0);
        format!("{v_str}'a ")
    } else {
        let ps: Vec<String> = (0..decl.param_vars.len())
            .map(|i| {
                let v_str = p_marker(i);
                format!("{v_str}{}", canonical_param_var_name(i))
            })
            .collect();
        format!("({}) ", ps.join(", "))
    }
}

/// Formats a semicolon-separated `{ [mutable] name : ty [@atomic]; ... }` record field list body.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `fields` - [`FieldInfo`] slice.
/// * `var_names` - Shared variable alpha-renaming map.
///
/// # Returns
/// Formatted field specification list without surrounding braces.
pub(super) fn format_record_fields_inline(
    arena: &TypeArena,
    fields: &[FieldInfo],
    var_names: &mut BTreeMap<TypeVarId, String>,
) -> String {
    fields
        .iter()
        .map(|f| {
            let m = if f.mutability == MutableFlag::Mutable {
                "mutable "
            } else {
                ""
            };
            let atomic_s = if f.atomic == AtomicFieldFlag::Atomic {
                " [@atomic]"
            } else {
                ""
            };
            format!(
                "{m}{} : {}{atomic_s}",
                f.name,
                arena.format_type_seeded(f.field_ty, false, var_names)
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// Formats one variant or GADT constructor clause inside `type ... = ...` or `type ... += ...`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `type_name` - Enclosing type name (used for GADT return types).
/// * `c` - [`CtorInfo`].
/// * `decl_vars` - Declaration-level seeded variable map for standard ADTs.
///
/// # Returns
/// Canonical constructor declaration clause.
pub(super) fn format_variant_ctor_sig(
    arena: &TypeArena,
    type_name: &str,
    c: &CtorInfo,
    decl_vars: &mut BTreeMap<TypeVarId, String>,
) -> String {
    if c.gadt_flag == GadtFlag::GeneralizedGadt {
        let mut gvars = BTreeMap::new();
        let ret_s = match c.ret_args.as_slice() {
            [] => type_name.to_owned(),
            [single] => format!(
                "{} {type_name}",
                arena.format_type_seeded(*single, true, &mut gvars)
            ),
            many => {
                let args_s: Vec<String> = many
                    .iter()
                    .map(|&r| arena.format_type_seeded(r, false, &mut gvars))
                    .collect();
                format!("({}) {type_name}", args_s.join(", "))
            }
        };
        return match &c.payload {
            CtorPayload::Nullary => format!("{} : {ret_s}", c.name),
            CtorPayload::Tuple(ts) => {
                let t_s: Vec<String> = ts
                    .iter()
                    .map(|&t| arena.format_type_seeded(t, true, &mut gvars))
                    .collect();
                format!("{} : {} -> {ret_s}", c.name, t_s.join(" * "))
            }
            CtorPayload::InlineRecord(fs) => {
                let f_s = format_record_fields_inline(arena, fs, &mut gvars);
                format!("{} : {{ {f_s} }} -> {ret_s}", c.name)
            }
        };
    }
    match &c.payload {
        CtorPayload::Nullary => c.name.clone(),
        CtorPayload::Tuple(ts) => {
            let t_s: Vec<String> = ts
                .iter()
                .map(|&t| arena.format_type_seeded(t, true, decl_vars))
                .collect();
            format!("{} of {}", c.name, t_s.join(" * "))
        }
        CtorPayload::InlineRecord(fs) => {
            let f_s = format_record_fields_inline(arena, fs, decl_vars);
            format!("{} of {{ {f_s} }}", c.name)
        }
    }
}

/// Formats `constraint`, `[@@unboxed]`, `[@@immediate]`, and alert suffixes of a type declaration.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `stamp` - Type [`StampId`].
/// * `decl` - [`TypeDeclInfo`].
/// * `decl_vars` - Seeded parameter variable map.
/// * `alert_suffix` - Alert suffix string.
///
/// # Returns
/// Concatenated trailing suffix string.
pub(super) fn format_type_decl_tail(
    arena: &TypeArena,
    stamp: StampId,
    decl: &TypeDeclInfo,
    decl_vars: &mut BTreeMap<TypeVarId, String>,
    alert_suffix: &str,
) -> String {
    let unboxed_s = if decl.unboxed == UnboxedFlag::Unboxed {
        " [@@unboxed]"
    } else {
        ""
    };
    let imm_s = match arena.type_immediate(stamp) {
        ImmediateFlag::Standard => "",
        ImmediateFlag::Immediate => " [@@immediate]",
        ImmediateFlag::Immediate64 => " [@@immediate64]",
    };
    let mut constraint_s = String::new();
    for &(pidx, bound_ty) in arena.type_param_constraints(stamp) {
        let pname = canonical_param_var_name(pidx);
        let rhs = arena.format_type_seeded(bound_ty, false, decl_vars);
        let _ = write!(constraint_s, " constraint {pname} = {rhs}");
    }
    format!("{constraint_s}{unboxed_s}{imm_s}{alert_suffix}")
}

/// Formats a single `type` or `and` specification line into `out`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `kw` - [`TypeDeclKeyword`] (`"type"` or `"and"`).
/// * `name` - Unqualified type name.
/// * `stamp` - Type [`StampId`].
/// * `alert_suffix` - Formatted `[@@deprecated]` / `[@@alert]` suffix.
/// * `out` - Destination string buffer.
pub(super) fn format_type_decl_sig(
    arena: &TypeArena,
    kw: TypeDeclKeyword,
    name: &str,
    stamp: StampId,
    alert_suffix: &str,
    out: &mut String,
) {
    let kw_s = kw.as_str();
    let Some(decl) = arena.get_type_decl(stamp) else {
        let _ = writeln!(out, "{kw_s} {name}{alert_suffix}");
        return;
    };
    let params_prefix = format_type_params_prefix(decl);
    let mut decl_vars = TypeArena::seed_param_var_names(&decl.param_vars);
    let priv_kw = if decl.private_flag == PrivateFlag::Private {
        "private "
    } else {
        ""
    };
    let tail = format_type_decl_tail(arena, stamp, decl, &mut decl_vars, alert_suffix);
    let manifest_eq = decl.manifest.map_or_else(String::new, |m| {
        let mf = arena.format_type_seeded(m, false, &mut decl_vars);
        if mf.contains('.') {
            format!("{mf} = ")
        } else {
            String::new()
        }
    });
    match &decl.kind {
        SemTypeKind::Abstract => {
            if let Some(m) = decl.manifest {
                let _ = writeln!(
                    out,
                    "{kw_s} {params_prefix}{name} = {priv_kw}{}{tail}",
                    arena.format_type_seeded(m, false, &mut decl_vars)
                );
            } else {
                let _ = writeln!(out, "{kw_s} {params_prefix}{name}{tail}");
            }
        }
        SemTypeKind::Alias(t) => {
            let _ = writeln!(
                out,
                "{kw_s} {params_prefix}{name} = {priv_kw}{}{tail}",
                arena.format_type_seeded(*t, false, &mut decl_vars)
            );
        }
        SemTypeKind::Open => {
            let _ = writeln!(out, "{kw_s} {params_prefix}{name} = {manifest_eq}..{tail}");
        }
        SemTypeKind::External(ext_tag) => {
            let _ = writeln!(
                out,
                "{kw_s} {params_prefix}{name} = external {:?}{tail}",
                ext_tag.as_str()
            );
        }
        SemTypeKind::Variant(ctors) => {
            let parts: Vec<String> = ctors
                .iter()
                .map(|c| format_variant_ctor_sig(arena, name, c, &mut decl_vars))
                .collect();
            let _ = writeln!(
                out,
                "{kw_s} {params_prefix}{name} = {manifest_eq}{priv_kw}{}{tail}",
                parts.join(" | ")
            );
        }
        SemTypeKind::Record(fields) => {
            let f_s = format_record_fields_inline(arena, fields, &mut decl_vars);
            let _ = writeln!(
                out,
                "{kw_s} {params_prefix}{name} = {manifest_eq}{priv_kw}{{ {f_s} }}{tail}"
            );
        }
    }
}

/// Formats a [`ClassInfo`] as valid OCaml `.mli` class-type syntax (`t1 -> object ... end`).
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `info` - [`ClassInfo`].
///
/// # Returns
/// Canonical class signature string.
pub(super) fn format_class_sig_inline(arena: &TypeArena, info: &ClassInfo) -> String {
    let mut cls_vars = TypeArena::seed_param_var_names(&info.type_params);
    let mut prefix = String::new();
    let mut cur = info.constructor_ty;
    while let Ok(root) = arena.repr(cur)
        && let Ok(Ty::Arrow {
            label,
            domain,
            codomain,
        }) = arena.get(root).cloned()
    {
        let dom_s = arena.format_type_seeded(domain, true, &mut cls_vars);
        match label {
            ParamLabel::Nolabel => {
                let _ = write!(prefix, "{dom_s} -> ");
            }
            ParamLabel::Labeled(l) => {
                let _ = write!(prefix, "{}:{dom_s} -> ", l.as_str());
            }
            ParamLabel::Optional(l) => {
                let _ = write!(prefix, "?{}:{dom_s} -> ", l.as_str());
            }
        }
        cur = codomain;
    }
    let mut members = Vec::new();
    for (vname, (vty, mf)) in &info.inst_vars {
        let mut_kw = if *mf == MutableFlag::Mutable {
            "mutable "
        } else {
            ""
        };
        let virt_kw = if info.virtual_members.contains(vname) {
            "virtual "
        } else {
            ""
        };
        members.push(format!(
            "val {mut_kw}{virt_kw}{vname} : {}",
            arena.format_type_seeded(*vty, false, &mut cls_vars)
        ));
    }
    for (mname, mty) in &info.public_methods {
        let virt_kw = if info.virtual_members.contains(mname) {
            "virtual "
        } else {
            ""
        };
        members.push(format!(
            "method {virt_kw}{mname} : {}",
            arena.format_type_seeded(*mty, false, &mut cls_vars)
        ));
    }
    if members.is_empty() {
        format!("{prefix}object end")
    } else {
        format!("{prefix}object {} end", members.join(" "))
    }
}

/// Formats a [`SigId`] inline (`sig ... end` or `functor (...) -> ...`).
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `sig_id` - [`SigId`].
///
/// # Returns
/// Inline OCaml module type text.
pub(super) fn format_sem_sig_inline(arena: &TypeArena, sig_id: SigId) -> String {
    let Ok(sem) = arena.get_sig(sig_id) else {
        return String::from("sig end");
    };
    match sem {
        SemSig::Structure(b) => {
            let inner = format_sig_body_canonical(arena, b);
            let single_line = inner.lines().collect::<Vec<_>>().join("; ");
            if single_line.is_empty() {
                String::from("sig end")
            } else {
                format!("sig {} end", inner.trim())
            }
        }
        SemSig::Functor { param, result } => {
            let res_s = format_sem_sig_inline(arena, *result);
            match param {
                SemFunctorParam::Unit => format!("functor () -> {res_s}"),
                SemFunctorParam::Named {
                    name, sig_id: ps, ..
                } => {
                    let pname = name.as_ref().map_or("_", UpperIdent::as_str);
                    let raw_ps = format_sem_sig_inline(arena, *ps);
                    let ps_s = if pname == "_" {
                        raw_ps
                    } else {
                        raw_ps.replace(&format!("{pname}."), "")
                    };
                    format!("functor ({pname} : {ps_s}) -> {res_s}")
                }
            }
        }
    }
}

/// Extracts `(lhs_type_name, alias_or_manifest_end_byte)` when `line` is a pure type alias
/// (`type t = M.t`) or carries a type-equation manifest (`type r = M.r = { ... }`).
///
/// # Arguments
/// * `line` - Single signature line.
///
/// # Returns
/// `Some((lhs_name, max_pos))` where `<mname>.<lhs_name>` before `max_pos` must be preserved.
pub(super) fn extract_lhs_manifest_guard(line: &str) -> Option<(&str, usize)> {
    let trimmed = line.trim_start();
    let rest = trimmed.strip_prefix("sig ").unwrap_or(trimmed).trim_start();
    let after_kw = rest
        .strip_prefix("type ")
        .or_else(|| rest.strip_prefix("and "))?;
    let (lhs, rhs_full) = after_kw.split_once(" = ")?;
    let lhs_name = lhs.split_whitespace().last()?;
    let rhs_offset = line.len().saturating_sub(rhs_full.len());
    if let Some((manifest_part, _)) = rhs_full.split_once(" = ") {
        return Some((lhs_name, rhs_offset.saturating_add(manifest_part.len())));
    }
    let rhs_body = rhs_full
        .trim_start()
        .strip_prefix("private ")
        .unwrap_or_else(|| rhs_full.trim_start());
    let is_pure_alias = !rhs_body.starts_with('{')
        && !rhs_body.contains(" | ")
        && !rhs_body.contains(" of ")
        && !rhs_body.contains(" : ");
    is_pure_alias.then_some((lhs_name, line.len()))
}

/// Strips standalone `<mname>.` prefixes inside inline `module M : sig ... end` signatures,
/// preserving `<mname>.<t>` on `type ... <t> = <mname>.<t>` manifest/alias equations.
///
/// # Arguments
/// * `sig_text` - Inline `sig ... end` text.
/// * `mname` - Enclosing submodule name.
///
/// # Returns
/// Canonical signature text with unqualified `<mname>.` prefixes removed.
pub(super) fn strip_unqualified_self_mod_prefix(sig_text: &str, mname: &str) -> String {
    let needle = format!("{mname}.");
    let lines: Vec<String> = sig_text
        .lines()
        .map(|line| {
            let guard = extract_lhs_manifest_guard(line);
            strip_prefix_occurrences_in_line(line, &needle, guard)
        })
        .collect();
    lines.join("\n")
}

/// Strips standalone `needle` (`"<mname>."`) tokens from a single signature line unless the
/// immediately following identifier matches `preserve_guard` within the manifest byte range.
///
/// # Arguments
/// * `line` - Single signature line.
/// * `needle` - `"<mname>."` token prefix.
/// * `preserve_guard` - Optional `(lhs_name, manifest_end_byte)` guard preventing `type t = t`.
///
/// # Returns
/// Rewritten line.
pub(super) fn strip_prefix_occurrences_in_line(
    line: &str,
    needle: &str,
    preserve_guard: Option<(&str, usize)>,
) -> String {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut cursor = 0;
    while let Some(rel) = line.get(cursor..).and_then(|s| s.find(needle)) {
        let pos = cursor.saturating_add(rel);
        let preceded_by_path = pos
            .checked_sub(1)
            .and_then(|prev| bytes.get(prev))
            .is_some_and(|&b| {
                b == b'.' || olang_types::compiler::is_ocaml_ident_continue(char::from(b))
            });
        let after_pos = pos.saturating_add(needle.len());
        let after_tail = line.get(after_pos..).unwrap_or_default();
        let after_len = after_tail
            .chars()
            .take_while(|&c| olang_types::compiler::is_ocaml_ident_continue(c))
            .map(char::len_utf8)
            .sum::<usize>();
        let after_ident = after_tail.get(..after_len).unwrap_or_default();
        let keep = preceded_by_path
            || preserve_guard.is_some_and(|(g, max_pos)| pos < max_pos && g == after_ident);
        out.push_str(line.get(cursor..pos).unwrap_or_default());
        if keep {
            out.push_str(needle);
        }
        cursor = after_pos;
    }
    out.push_str(line.get(cursor..).unwrap_or_default());
    out
}

/// Formats operator value names in parentheses (`( + )`).
///
/// # Arguments
/// * `name` - Raw value key.
///
/// # Returns
/// Valid OCaml `val` identifier syntax.
pub(super) fn format_sig_val_name(name: &str) -> String {
    let is_ident = name
        .chars()
        .next()
        .is_some_and(olang_types::compiler::is_ocaml_lower_start)
        && name
            .chars()
            .all(olang_types::compiler::is_ocaml_ident_continue);
    if is_ident
        && !matches!(
            name,
            "mod" | "land" | "lor" | "lxor" | "lsl" | "lsr" | "asr" | "or"
        )
    {
        name.to_owned()
    } else {
        format!("( {name} )")
    }
}

/// Returns combined variance + injectivity prefix (`"+!"`, `"-!"`, `"!"`, `"+"`, `"-"`, `"+-"`, `"+-!"`, or `""`).
///
/// # Arguments
/// * `v` - [`Variance`].
/// * `inj` - [`InjectivityFlag`].
///
/// # Returns
/// Static variance/injectivity marker accepted by `olang-syntax`.
pub(super) const fn param_prefix(v: Variance, inj: InjectivityFlag) -> &'static str {
    match (v, inj) {
        (Variance::Invariant, InjectivityFlag::NonInjective) => "",
        (Variance::Covariant, InjectivityFlag::NonInjective) => "+",
        (Variance::Contravariant, InjectivityFlag::NonInjective) => "-",
        (Variance::Bivariant, InjectivityFlag::NonInjective) => "+-",
        (Variance::Invariant, InjectivityFlag::Injective) => "!",
        (Variance::Covariant, InjectivityFlag::Injective) => "+!",
        (Variance::Contravariant, InjectivityFlag::Injective) => "-!",
        (Variance::Bivariant, InjectivityFlag::Injective) => "+-!",
    }
}
