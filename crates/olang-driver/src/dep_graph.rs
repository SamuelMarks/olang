// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multi-unit OCaml module dependency DAG extractor and Kahn topological sorter.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_syntax::{
    ast::{
        AstArena, FunctorParam, ModExpr, ModPath, ModType, ModTypeName, SigItem, StructItem,
        WithConstraint,
    },
    lexer::{TokenKind, tokenize},
    parser::{parse_implementation, parse_interface},
};
use olang_types::compiler::{ModExprId, ModTypeId, SigItemId, StructItemId};

/// Canonical 71-unit acyclic compilation sequence from `stdlib/BUILD_ORDER.md`.
pub const STDLIB_BUILD_ORDER: [&str; 71] = [
    "camlinternalFormatBasics",
    "camlinternalAtomic",
    "camlinternalLazy",
    "camlinternalMod",
    "camlinternalOO",
    "stdlib",
    "unit",
    "bool",
    "char",
    "uchar",
    "sys",
    "obj",
    "int",
    "int32",
    "int64",
    "nativeint",
    "float",
    "bytes",
    "bytesLabels",
    "string",
    "stringLabels",
    "fun",
    "option",
    "result",
    "either",
    "pair",
    "list",
    "listLabels",
    "seq",
    "array",
    "arrayLabels",
    "iarray",
    "dynarray",
    "pqueue",
    "repr",
    "queue",
    "stack",
    "hashtbl",
    "map",
    "set",
    "buffer",
    "digest",
    "random",
    "lexing",
    "parsing",
    "effect",
    "atomic",
    "mutex",
    "condition",
    "semaphore",
    "domain",
    "lazy",
    "weak",
    "ephemeron",
    "gc",
    "callback",
    "marshal",
    "printexc",
    "camlinternalFormat",
    "printf",
    "format",
    "scanf",
    "in_channel",
    "out_channel",
    "filename",
    "arg",
    "bigarray",
    "unix",
    "unixLabels",
    "str",
    "runtime_events",
];

/// Derives the canonical OCaml uppercase compilation unit name from a file path (`foo_bar.ml` -> `"Foo_bar"`).
///
/// # Arguments
/// * `path` - `.ml`, `.mli`, or `.o` file path.
///
/// # Returns
/// Capitalized OCaml unit name.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] if `path` lacks an ASCII-alphabetic file stem.
pub fn unit_name_from_path(path: &Path) -> OlangResult<String> {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let mut chars = stem.chars();
    let Some(first) = chars.next() else {
        return Err(OlangError::InvalidDomainValue {
            type_name: "UnitName",
            rejected_value: path.display().to_string(),
            constraint: "source path must have a non-empty file stem",
        });
    };
    if !first.is_ascii_alphabetic() {
        return Err(OlangError::InvalidDomainValue {
            type_name: "UnitName",
            rejected_value: stem.to_owned(),
            constraint: "OCaml unit stem must start with an ASCII letter",
        });
    }
    let mut out = String::with_capacity(stem.len());
    out.push(first.to_ascii_uppercase());
    for ch in chars {
        out.push(ch);
    }
    Ok(out)
}

/// Records root uppercase module names referenced inside `mp` that are not in `bound`.
///
/// # Arguments
/// * `mp` - Inspected [`ModPath`].
/// * `bound` - Locally bound module identifiers to ignore.
/// * `out` - Output external module set.
fn collect_mod_path_roots(mp: &ModPath, bound: &BTreeSet<String>, out: &mut BTreeSet<String>) {
    match mp {
        ModPath::Ident(u) => {
            if !bound.contains(u.as_str()) {
                out.insert(u.as_str().to_owned());
            }
        }
        ModPath::Dot(base, _) => collect_mod_path_roots(base, bound, out),
        ModPath::Apply(func, arg) => {
            collect_mod_path_roots(func, bound, out);
            collect_mod_path_roots(arg, bound, out);
        }
    }
}

/// Collects external module references inside a [`ModTypeId`].
///
/// # Arguments
/// * `arena` - Owning [`AstArena`].
/// * `mt_id` - Target [`ModTypeId`].
/// * `bound` - Locally bound module names.
/// * `out` - Output external module set.
///
/// # Errors
/// Returns [`OlangError`] on out-of-bounds arena indices.
fn collect_mod_type_refs(
    arena: &AstArena,
    mt_id: ModTypeId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(mt_id)?.kind {
        ModType::Path(q) => {
            if let Some(mp) = &q.module_path {
                collect_mod_path_roots(mp, bound, out);
            } else if let ModTypeName::Upper(u) = &q.name
                && !bound.contains(u.as_str())
            {
                out.insert(u.as_str().to_owned());
            }
        }
        ModType::Alias(mp) => collect_mod_path_roots(mp, bound, out),
        ModType::Sig(items) => collect_sig_items_refs(arena, items, bound.clone(), out)?,
        ModType::Functor { param, result } => {
            let mut inner_bound = bound.clone();
            if let FunctorParam::Named { name, sig_ty } = param {
                collect_mod_type_refs(arena, *sig_ty, &inner_bound, out)?;
                if let Some(n) = name {
                    inner_bound.insert(n.as_str().to_owned());
                }
            }
            collect_mod_type_refs(arena, *result, &inner_bound, out)?;
        }
        ModType::With { base, constraints } => {
            collect_mod_type_refs(arena, *base, bound, out)?;
            for c in constraints {
                if let WithConstraint::ModuleEq { target, .. }
                | WithConstraint::ModuleSubst { target, .. } = c
                {
                    collect_mod_path_roots(target, bound, out);
                }
            }
        }
        ModType::ModuleTypeOf(me) => collect_mod_expr_refs(arena, *me, bound, out)?,
    }
    Ok(())
}

/// Collects external module references inside a [`ModExprId`].
///
/// # Arguments
/// * `arena` - Owning [`AstArena`].
/// * `me_id` - Target [`ModExprId`].
/// * `bound` - Locally bound module names.
/// * `out` - Output external module set.
///
/// # Errors
/// Returns [`OlangError`] on out-of-bounds arena indices.
fn collect_mod_expr_refs(
    arena: &AstArena,
    me_id: ModExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(me_id)?.kind {
        ModExpr::Path(mp) => collect_mod_path_roots(mp, bound, out),
        ModExpr::Struct(items) => collect_struct_items_refs(arena, items, bound.clone(), out)?,
        ModExpr::Functor { param, body } => {
            let mut inner_bound = bound.clone();
            if let FunctorParam::Named { name, sig_ty } = param {
                collect_mod_type_refs(arena, *sig_ty, &inner_bound, out)?;
                if let Some(n) = name {
                    inner_bound.insert(n.as_str().to_owned());
                }
            }
            collect_mod_expr_refs(arena, *body, &inner_bound, out)?;
        }
        ModExpr::Apply { functor, arg } => {
            collect_mod_expr_refs(arena, *functor, bound, out)?;
            if let Some(a) = arg {
                collect_mod_expr_refs(arena, *a, bound, out)?;
            }
        }
        ModExpr::Constraint { expr, sig_ty } => {
            collect_mod_expr_refs(arena, *expr, bound, out)?;
            collect_mod_type_refs(arena, *sig_ty, bound, out)?;
        }
        ModExpr::Unpack { sig_ty, .. } => {
            if let Some(pkg) = sig_ty
                && let Some(mp) = &pkg.path.module_path
            {
                collect_mod_path_roots(mp, bound, out);
            }
        }
    }
    Ok(())
}

/// Walks ordered [`StructItemId`]s accumulating external module references while tracking local `module` bindings.
///
/// # Arguments
/// * `arena` - Owning [`AstArena`].
/// * `items` - Ordered structure item handles.
/// * `bound` - Initial locally bound module names.
/// * `out` - Output external module set.
///
/// # Errors
/// Returns [`OlangError`] on out-of-bounds arena indices.
fn collect_struct_items_refs(
    arena: &AstArena,
    items: &[StructItemId],
    mut bound: BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for &id in items {
        match &arena.get(id)?.kind {
            StructItem::Module(mb) => {
                let mut inner_bound = bound.clone();
                for p in &mb.params {
                    if let FunctorParam::Named { name, sig_ty } = p {
                        collect_mod_type_refs(arena, *sig_ty, &inner_bound, out)?;
                        if let Some(n) = name {
                            inner_bound.insert(n.as_str().to_owned());
                        }
                    }
                }
                if let Some(st) = mb.sig_ty {
                    collect_mod_type_refs(arena, st, &inner_bound, out)?;
                }
                collect_mod_expr_refs(arena, mb.expr, &inner_bound, out)?;
                if let Some(n) = &mb.name {
                    bound.insert(n.as_str().to_owned());
                }
            }
            StructItem::RecModule(rbs) => {
                for rb in rbs {
                    bound.insert(rb.name.as_str().to_owned());
                }
                for rb in rbs {
                    collect_mod_type_refs(arena, rb.sig_ty, &bound, out)?;
                    collect_mod_expr_refs(arena, rb.expr, &bound, out)?;
                }
            }
            StructItem::ModuleType {
                sig_ty: Some(st), ..
            } => {
                collect_mod_type_refs(arena, *st, &bound, out)?;
            }
            StructItem::Open { expr, .. } | StructItem::Include(expr) => {
                collect_mod_expr_refs(arena, *expr, &bound, out)?;
            }
            StructItem::Eval(_)
            | StructItem::Value { .. }
            | StructItem::External(_)
            | StructItem::Type { .. }
            | StructItem::TypeExt(_)
            | StructItem::Exception(_)
            | StructItem::ModuleType { sig_ty: None, .. }
            | StructItem::Class(_)
            | StructItem::ClassType(_)
            | StructItem::FloatingAttr(_)
            | StructItem::Extension { .. } => {}
        }
    }
    Ok(())
}

/// Walks ordered [`SigItemId`]s accumulating external module references while tracking local `module` specs.
///
/// # Arguments
/// * `arena` - Owning [`AstArena`].
/// * `items` - Ordered signature item handles.
/// * `bound` - Initial locally bound module names.
/// * `out` - Output external module set.
///
/// # Errors
/// Returns [`OlangError`] on out-of-bounds arena indices.
fn collect_sig_items_refs(
    arena: &AstArena,
    items: &[SigItemId],
    mut bound: BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for &id in items {
        match &arena.get(id)?.kind {
            SigItem::Module {
                name,
                params,
                sig_ty,
            } => {
                let mut inner_bound = bound.clone();
                for p in params {
                    if let FunctorParam::Named {
                        name: pn,
                        sig_ty: pst,
                    } = p
                    {
                        collect_mod_type_refs(arena, *pst, &inner_bound, out)?;
                        if let Some(n) = pn {
                            inner_bound.insert(n.as_str().to_owned());
                        }
                    }
                }
                collect_mod_type_refs(arena, *sig_ty, &inner_bound, out)?;
                if let Some(n) = name {
                    bound.insert(n.as_str().to_owned());
                }
            }
            SigItem::RecModule(rbs) => {
                for (n, _) in rbs {
                    bound.insert(n.as_str().to_owned());
                }
                for (_, st) in rbs {
                    collect_mod_type_refs(arena, *st, &bound, out)?;
                }
            }
            SigItem::ModuleType {
                sig_ty: Some(st), ..
            } => {
                collect_mod_type_refs(arena, *st, &bound, out)?;
            }
            SigItem::Open { path, .. } => collect_mod_path_roots(path, &bound, out),
            SigItem::Include(st) => collect_mod_type_refs(arena, *st, &bound, out)?,
            SigItem::Value { .. }
            | SigItem::External(_)
            | SigItem::Type { .. }
            | SigItem::TypeExt(_)
            | SigItem::Exception(_)
            | SigItem::ModuleType { sig_ty: None, .. }
            | SigItem::Class(_)
            | SigItem::ClassType(_)
            | SigItem::FloatingAttr(_)
            | SigItem::Extension { .. } => {}
        }
    }
    Ok(())
}

/// Scans lexical tokens for dotted root module prefixes `M.` while ignoring locally defined `module M` names.
///
/// # Arguments
/// * `path` - Source file path.
/// * `source` - UTF-8 OCaml source text.
/// * `self_unit` - Enclosing compilation unit name.
/// * `out` - Output external module set.
///
/// # Errors
/// Returns [`OlangError`] on lexical failure.
fn scan_dotted_module_tokens(
    path: &Path,
    source: &str,
    self_unit: &str,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let (tokens, _) = tokenize(path, source)?;
    let mut local_defs = BTreeSet::new();
    local_defs.insert(self_unit.to_owned());
    for (idx, cur) in tokens.iter().enumerate() {
        if let TokenKind::Upper(u) = &cur.kind {
            let prev_kind = idx
                .checked_sub(1)
                .and_then(|p| tokens.get(p))
                .map(|t| &t.kind);
            let next_kind = tokens.get(idx.saturating_add(1)).map(|t| &t.kind);
            if matches!(
                prev_kind,
                Some(TokenKind::Keyword(
                    olang_syntax::lexer::Keyword::Module | olang_syntax::lexer::Keyword::And
                ))
            ) {
                local_defs.insert(u.as_str().to_owned());
            } else if !matches!(prev_kind, Some(TokenKind::Dot))
                && matches!(next_kind, Some(TokenKind::Dot))
                && !local_defs.contains(u.as_str())
            {
                out.insert(u.as_str().to_owned());
            }
        }
    }
    Ok(())
}

/// Extracts all free external uppercase module references from a `.ml` implementation unit.
///
/// # Arguments
/// * `path` - `.ml` file path.
/// * `source` - UTF-8 OCaml implementation text.
///
/// # Returns
/// Sorted set of referenced external module unit names.
///
/// # Errors
/// Returns [`OlangError`] on lexical or syntax errors.
pub fn extract_free_module_refs_ml(path: &Path, source: &str) -> OlangResult<BTreeSet<String>> {
    let self_unit = unit_name_from_path(path)?;
    let unit = parse_implementation(path, source)?;
    let mut bound = BTreeSet::new();
    bound.insert(self_unit.clone());
    let mut out = BTreeSet::new();
    collect_struct_items_refs(&unit.arena, &unit.items, bound, &mut out)?;
    scan_dotted_module_tokens(path, source, &self_unit, &mut out)?;
    out.remove(&self_unit);
    Ok(out)
}

/// Extracts all free external uppercase module references from a `.mli` interface unit.
///
/// # Arguments
/// * `path` - `.mli` file path.
/// * `source` - UTF-8 OCaml interface text.
///
/// # Returns
/// Sorted set of referenced external module unit names.
///
/// # Errors
/// Returns [`OlangError`] on lexical or syntax errors.
pub fn extract_free_module_refs_mli(path: &Path, source: &str) -> OlangResult<BTreeSet<String>> {
    let self_unit = unit_name_from_path(path)?;
    let unit = parse_interface(path, source)?;
    let mut bound = BTreeSet::new();
    bound.insert(self_unit.clone());
    let mut out = BTreeSet::new();
    collect_sig_items_refs(&unit.arena, &unit.items, bound, &mut out)?;
    scan_dotted_module_tokens(path, source, &self_unit, &mut out)?;
    out.remove(&self_unit);
    Ok(out)
}

/// Node in a multi-unit compilation dependency DAG.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitDepNode {
    /// Capitalized OCaml compilation unit name (e.g. `"Foo"`).
    pub unit_name: String,
    /// Source `.ml` file path.
    pub path: PathBuf,
    /// Referenced external module names.
    pub deps: BTreeSet<String>,
}

/// Topologically sorts `units` via Kahn's algorithm, rejecting cyclic `.ml` dependencies.
///
/// # Arguments
/// * `units` - Ordered slice of [`UnitDepNode`]s supplied to the driver.
///
/// # Returns
/// Topological permutation of `0..units.len()` indices where every dependency precedes its dependents.
///
/// # Errors
/// Returns [`OlangError::RecursiveModuleUnsafe`] if `units` contains a dependency cycle or duplicate unit name.
pub fn toposort_units(units: &[UnitDepNode]) -> OlangResult<Vec<usize>> {
    let mut name_to_idx: BTreeMap<&str, usize> = BTreeMap::new();
    for (idx, u) in units.iter().enumerate() {
        if name_to_idx.insert(u.unit_name.as_str(), idx).is_some() {
            return Err(OlangError::RecursiveModuleUnsafe {
                file: u.path.clone(),
                line: 1,
                cycle_summary: format!("duplicate implementation unit '{}'", u.unit_name),
            });
        }
    }

    let n = units.len();
    let mut in_degree = vec![0_usize; n];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (v_idx, u) in units.iter().enumerate() {
        for dep_name in &u.deps {
            if let Some(&u_idx) = name_to_idx.get(dep_name.as_str()) {
                let _ = in_degree
                    .get_mut(v_idx)
                    .map(|deg| *deg = deg.saturating_add(1));
                let _ = dependents.get_mut(u_idx).map(|adj| adj.push(v_idx));
            }
        }
    }

    let mut ready = BTreeSet::new();
    for (idx, &deg) in in_degree.iter().enumerate() {
        if deg == 0 {
            ready.insert(idx);
        }
    }

    let mut order = Vec::with_capacity(n);
    while let Some(u_idx) = ready.pop_first() {
        order.push(u_idx);
        for &v_idx in dependents.get(u_idx).into_iter().flatten() {
            let next_deg = in_degree.get_mut(v_idx).map(|deg| {
                *deg = deg.saturating_sub(1);
                *deg
            });
            if next_deg == Some(0) {
                ready.insert(v_idx);
            }
        }
    }

    if order.len() == n {
        return Ok(order);
    }

    let cycle_summary = format_remaining_cycle(units, &in_degree, &name_to_idx);
    let empty_path = PathBuf::new();
    let first_cyclic_path = in_degree
        .iter()
        .enumerate()
        .find(|(_, d)| **d > 0)
        .and_then(|(i, _)| units.get(i))
        .map_or(empty_path, |u| u.path.clone());
    Err(OlangError::RecursiveModuleUnsafe {
        file: first_cyclic_path,
        line: 1,
        cycle_summary,
    })
}

/// Extracts a human-readable `A -> B -> A` cycle witness from unscheduled Kahn nodes.
///
/// # Arguments
/// * `units` - Input [`UnitDepNode`] slice.
/// * `in_degree` - Residual in-degree counts (`> 0` indicates cycle membership/reachability).
/// * `name_to_idx` - Map from unit name to index.
///
/// # Returns
/// Formatted cycle string.
fn format_remaining_cycle(
    units: &[UnitDepNode],
    in_degree: &[usize],
    name_to_idx: &BTreeMap<&str, usize>,
) -> String {
    let start = in_degree
        .iter()
        .enumerate()
        .find(|(_, d)| **d > 0)
        .map_or(0, |(i, _)| i);
    let mut trail: Vec<usize> = Vec::new();
    let mut cur = start;
    while !trail.contains(&cur) {
        trail.push(cur);
        let next_opt = units.get(cur).and_then(|u| {
            u.deps
                .iter()
                .filter_map(|d| name_to_idx.get(d.as_str()).copied())
                .find(|&dep_i| in_degree.get(dep_i).copied().unwrap_or(0) > 0)
        });
        cur = next_opt.unwrap_or(cur);
    }
    let pos = trail.iter().position(|&x| x == cur).unwrap_or(0);
    let mut names: Vec<&str> = trail
        .get(pos..)
        .unwrap_or_default()
        .iter()
        .rev()
        .filter_map(|&i| units.get(i).map(|u| u.unit_name.as_str()))
        .collect();
    names.extend(names.first().copied());
    format!("cyclic module dependency: {}", names.join(" -> "))
}
