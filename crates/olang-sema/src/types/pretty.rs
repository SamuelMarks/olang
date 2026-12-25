// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Human-readable OCaml 5.5 type/scheme formatters and optional-label spine helpers.

use super::{
    ObjRowId, PolyRowId, PolyTagSpec, Ty, TypeArena, TypeId, TypeScheme, TypeVarState, WeakFlag,
    builtin_stamps,
};
use olang_syntax::ast::ClosedFlag;
use olang_syntax::ast::ParamLabel;
use olang_syntax::ast::PolyVariantKind;
use olang_syntax::ast::PrivateFlag;
use olang_types::compiler::LabelIdent;
use olang_types::compiler::TypeVarId;
use olang_types::compiler::UpperIdent;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

impl TypeArena {
    /// Formats a [`TypeId`] into canonical OCaml 5.5.2 surface syntax (`int -> string`, `'a list`).
    ///
    /// Assigns deterministic `'a`, `'b`, ... names to encountered [`TypeVarId`]s in left-to-right order.
    ///
    /// # Arguments
    /// * `ty` - [`TypeId`] to format.
    ///
    /// # Returns
    /// Human-readable canonical OCaml type string.
    #[must_use]
    pub fn format_type(&self, ty: TypeId) -> String {
        let mut var_names = BTreeMap::new();
        let mut visited_rows = BTreeSet::new();
        self.fmt_inner(ty, false, &mut var_names, &mut visited_rows)
    }

    /// Pre-seeds a `TypeVarId -> String` alpha-renaming map with `'a`, `'b`, ... for `param_vars`.
    ///
    /// # Arguments
    /// * `param_vars` - Ordered formal type parameter [`TypeVarId`]s.
    ///
    /// # Returns
    /// Seeded variable name map matching formal declaration order.
    #[must_use]
    pub fn seed_param_var_names(param_vars: &[TypeVarId]) -> BTreeMap<TypeVarId, String> {
        param_vars
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, alpha_var_name(i, false)))
            .collect()
    }

    /// Formats `ty` using a caller-supplied `var_names` map so multi-parameter declarations
    /// preserve consistent `'a`, `'b`, ... names across all constructors and fields.
    ///
    /// # Arguments
    /// * `ty` - [`TypeId`] to format.
    /// * `wrap_arrow_or_tuple` - Whether top-level arrows or tuples must be parenthesized.
    /// * `var_names` - Shared variable alpha-renaming map.
    ///
    /// # Returns
    /// Canonical OCaml type string.
    #[must_use]
    pub(crate) fn format_type_seeded(
        &self,
        ty: TypeId,
        wrap_arrow_or_tuple: bool,
        var_names: &mut BTreeMap<TypeVarId, String>,
    ) -> String {
        let mut visited_rows = BTreeSet::new();
        self.fmt_inner(ty, wrap_arrow_or_tuple, var_names, &mut visited_rows)
    }

    /// Formats a [`TypeScheme`] into canonical OCaml syntax (`'a -> 'a` or `int`).
    ///
    /// # Arguments
    /// * `scheme` - [`TypeScheme`] to format.
    ///
    /// # Returns
    /// Canonical OCaml type string.
    #[must_use]
    pub fn format_scheme(&self, scheme: &TypeScheme) -> String {
        self.format_type(scheme.body)
    }

    /// Recursive helper formatting [`TypeId`] with parenthesization control and cycle guards.
    ///
    /// # Arguments
    /// * `ty` - Target [`TypeId`].
    /// * `wrap_arrow_or_tuple` - Whether arrows/tuples must be parenthesized.
    /// * `var_names` - Deterministic variable alpha-renaming map.
    /// * `visited_rows` - Cycle guard for equirecursive row types.
    ///
    /// # Returns
    /// Formatted substring.
    pub(super) fn fmt_inner(
        &self,
        ty: TypeId,
        wrap_arrow_or_tuple: bool,
        var_names: &mut BTreeMap<TypeVarId, String>,
        visited_rows: &mut BTreeSet<(u8, u32)>,
    ) -> String {
        let Ok(node) = self.repr(ty).and_then(|root| self.get(root)) else {
            return String::from("_");
        };
        match node {
            Ty::Var(v) => {
                let next_idx = var_names.len();
                let is_weak = matches!(
                    self.var_state(*v),
                    Ok(TypeVarState::Unbound {
                        weak: WeakFlag::WeakMonomorphic,
                        ..
                    })
                );
                var_names
                    .entry(*v)
                    .or_insert_with(|| alpha_var_name(next_idx, is_weak))
                    .clone()
            }
            Ty::Prim(p) => p.as_str().to_owned(),
            Ty::Skolem(sk) => sk.name.clone(),
            Ty::Tuple(items) => {
                let parts: Vec<String> = items
                    .iter()
                    .map(|(lbl, sub)| {
                        let inner = self.fmt_inner(*sub, true, var_names, visited_rows);
                        lbl.as_ref()
                            .map_or_else(|| inner.clone(), |l| format!("{}:{inner}", l.as_str()))
                    })
                    .collect();
                let joined = parts.join(" * ");
                if wrap_arrow_or_tuple {
                    format!("({joined})")
                } else {
                    joined
                }
            }
            Ty::Arrow {
                label,
                domain,
                codomain,
            } => {
                let eff_dom = if matches!(label, ParamLabel::Optional(_)) {
                    match self.repr(*domain).and_then(|root| self.get(root)) {
                        Ok(Ty::Constr { stamp, args, .. }) if *stamp == builtin_stamps::OPTION => {
                            args.first().copied().unwrap_or(*domain)
                        }
                        _ => *domain,
                    }
                } else {
                    *domain
                };
                let dom_s = self.fmt_inner(eff_dom, true, var_names, visited_rows);
                let cod_s = self.fmt_inner(*codomain, false, var_names, visited_rows);
                let prefix = match label {
                    ParamLabel::Nolabel => dom_s,
                    ParamLabel::Labeled(l) => format!("{}:{dom_s}", l.as_str()),
                    ParamLabel::Optional(l) => format!("?{}:{dom_s}", l.as_str()),
                };
                let arrow_s = format!("{prefix} -> {cod_s}");
                if wrap_arrow_or_tuple {
                    format!("({arrow_s})")
                } else {
                    arrow_s
                }
            }
            Ty::ModArrow {
                param_name,
                codomain,
                ..
            } => {
                let cod_s = self.fmt_inner(*codomain, false, var_names, visited_rows);
                let pname = param_name.as_ref().map_or("_", UpperIdent::as_str);
                let s = format!("(module {pname}) -> {cod_s}");
                if wrap_arrow_or_tuple {
                    format!("({s})")
                } else {
                    s
                }
            }
            Ty::Constr {
                display_name, args, ..
            } => self.fmt_constr(display_name, args, var_names, visited_rows),
            Ty::Poly(scheme) => self.fmt_poly_scheme(scheme, var_names, visited_rows),
            Ty::PolyVariant(row_id) => self.fmt_poly_row(*row_id, var_names, visited_rows),
            Ty::Object(obj_id) => self.fmt_obj_row(*obj_id, var_names, visited_rows),
            Ty::Package {
                sig_name,
                constraints,
                ..
            } => self.fmt_package(sig_name, constraints, var_names, visited_rows),
        }
    }

    /// Formats a `Ty::Constr` application (`int`, `'a list`, `('a, 'b) result`).
    ///
    /// # Arguments
    /// * `display_name` - Constructor display name.
    /// * `args` - Applied type arguments.
    /// * `var_names` - Variable alpha-renaming map.
    /// * `visited_rows` - Cycle guard set.
    ///
    /// # Returns
    /// Formatted nominal constructor string.
    pub(super) fn fmt_constr(
        &self,
        display_name: &str,
        args: &[TypeId],
        var_names: &mut BTreeMap<TypeVarId, String>,
        visited_rows: &mut BTreeSet<(u8, u32)>,
    ) -> String {
        if args.is_empty() {
            display_name.to_owned()
        } else if let [single] = args {
            let single_fmt = self.fmt_inner(*single, true, var_names, visited_rows);
            format!("{single_fmt} {display_name}")
        } else {
            let parts: Vec<String> = args
                .iter()
                .map(|a| self.fmt_inner(*a, false, var_names, visited_rows))
                .collect();
            format!("({}) {display_name}", parts.join(", "))
        }
    }

    /// Formats a universal `Ty::Poly` scheme (`'a. 'a -> 'a`).
    ///
    /// # Arguments
    /// * `scheme` - [`TypeScheme`].
    /// * `var_names` - Variable alpha-renaming map.
    /// * `visited_rows` - Cycle guard set.
    ///
    /// # Returns
    /// Formatted polytype string.
    pub(super) fn fmt_poly_scheme(
        &self,
        scheme: &TypeScheme,
        var_names: &mut BTreeMap<TypeVarId, String>,
        visited_rows: &mut BTreeSet<(u8, u32)>,
    ) -> String {
        let mut qnames = Vec::new();
        for &v in &scheme.vars {
            let next_idx = var_names.len();
            let name = var_names
                .entry(v)
                .or_insert_with(|| alpha_var_name(next_idx, false))
                .clone();
            qnames.push(name);
        }
        let body_s = self.fmt_inner(scheme.body, false, var_names, visited_rows);
        if qnames.is_empty() {
            body_s
        } else {
            format!("{}. {body_s}", qnames.join(" "))
        }
    }

    /// Formats a `Ty::Package` first-class module type.
    ///
    /// # Arguments
    /// * `sig_name` - Module signature name.
    /// * `constraints` - `(type_name, TypeId)` pairs.
    /// * `var_names` - Variable alpha-renaming map.
    /// * `visited_rows` - Cycle guard set.
    ///
    /// # Returns
    /// Formatted `(module S ...)` string.
    pub(super) fn fmt_package(
        &self,
        sig_name: &str,
        constraints: &[(String, TypeId)],
        var_names: &mut BTreeMap<TypeVarId, String>,
        visited_rows: &mut BTreeSet<(u8, u32)>,
    ) -> String {
        if constraints.is_empty() {
            format!("(module {sig_name})")
        } else {
            let cs: Vec<String> = constraints
                .iter()
                .map(|(k, t)| {
                    format!(
                        "type {k} = {}",
                        self.fmt_inner(*t, false, var_names, visited_rows)
                    )
                })
                .collect();
            format!("(module {sig_name} with {})", cs.join(" and "))
        }
    }

    /// Formats a [`PolyRowId`] into `[ ... ]`, `[> ... ]`, or `[< ... ]`.
    ///
    /// # Arguments
    /// * `row_id` - Target [`PolyRowId`].
    /// * `var_names` - Variable alpha-renaming map.
    /// * `visited_rows` - Cycle guard set.
    ///
    /// # Returns
    /// Formatted polymorphic variant string.
    pub(super) fn fmt_poly_row(
        &self,
        row_id: PolyRowId,
        var_names: &mut BTreeMap<TypeVarId, String>,
        visited_rows: &mut BTreeSet<(u8, u32)>,
    ) -> String {
        let Ok((canon, row)) = self.repr_poly_row(row_id) else {
            return String::from("[> ]");
        };
        if !visited_rows.insert((1, canon.raw())) {
            return String::from("'cycle");
        }
        let open_delim = match row.kind {
            PolyVariantKind::Exact => "[",
            PolyVariantKind::Open => "[>",
            PolyVariantKind::Closed => "[<",
        };
        let parts: Vec<String> = row
            .tags
            .iter()
            .map(|(tag, spec)| match spec {
                PolyTagSpec::Nullary => format!("`{tag}"),
                PolyTagSpec::Single(p) => {
                    format!(
                        "`{tag} of {}",
                        self.fmt_inner(*p, false, var_names, visited_rows)
                    )
                }
                PolyTagSpec::Conjunctive { payloads, .. } => {
                    let ps: Vec<String> = payloads
                        .iter()
                        .map(|p| self.fmt_inner(*p, false, var_names, visited_rows))
                        .collect();
                    format!("`{tag} of {}", ps.join(" & "))
                }
            })
            .collect();
        visited_rows.remove(&(1, canon.raw()));
        format!("{open_delim} {} ]", parts.join(" | "))
    }

    /// Formats an [`ObjRowId`] into `< m : ty; .. >` or `< m : ty >`.
    ///
    /// # Arguments
    /// * `obj_id` - Target [`ObjRowId`].
    /// * `var_names` - Variable alpha-renaming map.
    /// * `visited_rows` - Cycle guard set.
    ///
    /// # Returns
    /// Formatted object row string.
    pub(super) fn fmt_obj_row(
        &self,
        obj_id: ObjRowId,
        var_names: &mut BTreeMap<TypeVarId, String>,
        visited_rows: &mut BTreeSet<(u8, u32)>,
    ) -> String {
        let Ok((canon, row)) = self.repr_obj_row(obj_id) else {
            return String::from("< .. >");
        };
        if !visited_rows.insert((2, canon.raw())) {
            return String::from("< .. >");
        }
        let mut parts: Vec<String> = row
            .methods
            .iter()
            .filter(|(_, entry)| entry.visibility == PrivateFlag::Public)
            .map(|(m, entry)| {
                format!(
                    "{m} : {}",
                    self.fmt_inner(entry.ty, false, var_names, visited_rows)
                )
            })
            .collect();
        if row.open_flag == ClosedFlag::Open {
            parts.push(String::from(".."));
        }
        visited_rows.remove(&(2, canon.raw()));
        if parts.is_empty() {
            String::from("< >")
        } else {
            format!("< {} >", parts.join("; "))
        }
    }

    /// Unfolds top-level unification links and nullary/parameterized manifest type aliases on `start_ty`.
    ///
    /// # Arguments
    /// * `start_ty` - Starting [`TypeId`].
    ///
    /// # Returns
    /// Unfolded root [`TypeId`].
    #[must_use]
    pub fn expand_all_top_aliases(&mut self, start_ty: TypeId) -> TypeId {
        let mut cur = start_ty;
        loop {
            cur = self.repr(cur).unwrap_or(cur);
            if let Ok(Ty::Constr { stamp, args, .. }) = self.get(cur).cloned()
                && let Ok(Some(expanded)) = self.expand_manifest(stamp, &args)
            {
                cur = expanded;
                continue;
            }
            return cur;
        }
    }

    /// Checks whether the curried arrow spine starting at `start_ty` contains `?target_lbl`.
    ///
    /// # Arguments
    /// * `start_ty` - Root arrow [`TypeId`].
    /// * `target_lbl` - Optional parameter [`LabelIdent`] to look for.
    ///
    /// # Returns
    /// `true` iff any parameter along `start_ty`'s arrow spine carries `ParamLabel::Optional(target_lbl)`.
    #[must_use]
    pub fn arrow_spine_has_optional_label(
        &mut self,
        start_ty: TypeId,
        target_lbl: &LabelIdent,
    ) -> bool {
        let mut cur = start_ty;
        loop {
            let peeled = self.expand_all_top_aliases(cur);
            let Ok(Ty::Arrow {
                label, codomain, ..
            }) = self.get(peeled).cloned()
            else {
                return false;
            };
            if matches!(label, ParamLabel::Optional(lbl) if &lbl == target_lbl) {
                return true;
            }
            cur = codomain;
        }
    }

    /// Peels leading [`ParamLabel::Optional`] parameters from `raw_ty` when `exp_ty` resolves to an
    /// arrow type (including parameterized aliases such as `'a Shrink.t`) that does not accept those optional labels.
    ///
    /// # Arguments
    /// * `raw_ty` - Raw inferred [`TypeId`] of the expression.
    /// * `exp_ty` - Expected [`TypeId`] from bidirectional context.
    ///
    /// # Returns
    /// Pair `(effective_ty, erased_optional_count)`.
    #[must_use]
    pub fn erase_unmatched_leading_optionals(
        &mut self,
        raw_ty: TypeId,
        exp_ty: TypeId,
    ) -> (TypeId, usize) {
        let exp_head = self.peel_head_type(exp_ty);
        if !matches!(self.get(exp_head), Ok(Ty::Arrow { .. })) {
            return (raw_ty, 0);
        }
        let mut cur = raw_ty;
        let mut erased = 0usize;
        loop {
            let expanded = self.expand_all_top_aliases(cur);
            let Ok(Ty::Arrow {
                label: ParamLabel::Optional(opt_lbl),
                codomain,
                ..
            }) = self.get(expanded).cloned()
            else {
                break;
            };
            let cod_head = self.peel_head_type(codomain);
            if !matches!(
                self.get(cod_head),
                Ok(Ty::Arrow { .. } | Ty::ModArrow { .. })
            ) || self.arrow_spine_has_optional_label(exp_ty, &opt_lbl)
            {
                break;
            }
            cur = codomain;
            erased = erased.saturating_add(1);
        }
        (cur, erased)
    }
}

/// Renders the `idx`-th canonical OCaml type variable (`'a`..`'z`, `'a1`, or `'_weak0`).
///
/// # Arguments
/// * `idx` - 0-based sequential index.
/// * `is_weak` - Whether to prefix with `'_weak`.
///
/// # Returns
/// Formatted type variable name.
pub(super) fn alpha_var_name(idx: usize, is_weak: bool) -> String {
    if is_weak {
        return format!("'_weak{}", idx.saturating_add(1));
    }
    let letter_offset = u8::try_from(idx % 26).unwrap_or(0);
    let ch = char::from(b'a'.saturating_add(letter_offset));
    let cycle = idx / 26;
    if cycle == 0 {
        format!("'{ch}")
    } else {
        format!("'{ch}{cycle}")
    }
}

/// Renders a 32-byte SHA-256 digest as a 64-character lowercase hexadecimal string.
///
/// # Arguments
/// * `digest` - 32-byte SHA-256 digest array.
///
/// # Returns
/// Lowercase 64-character hex string.
#[must_use]
pub fn format_digest_hex(digest: &[u8; 32]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}
