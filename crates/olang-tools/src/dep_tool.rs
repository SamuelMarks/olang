// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! AST-scoped OCaml 5.5 dependency analyzer (`olang-dep`).
//!
//! `ocamldep`-compatible module dependency extractor and Kahn topological sorter supporting
//! `-modules`, `-sort`, `-native`, `-bytecode`, `-one-line`, `-I <dir>`, and `-open <Mod>`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;
use olang_syntax::{
    ast::{
        AstArena, ClassExpr, ClassField, ClassSigField, ClassType, ConstructorArgs,
        ConstructorHead, ExceptionDeclKind, Expr, FuncParam, FunctionExpr, FunctorParam,
        LocalDeclItem, MatchRhs, ModExpr, ModPath, ModType, ObjectTypeField, Pattern,
        PolyVariantField, SigItem, StructItem, TypeDecl, TypeDeclKind, TypeExpr, WithConstraint,
    },
    parser::{parse_implementation, parse_interface},
};
use olang_types::compiler::{
    ClassExprId, ClassTypeId, ExprId, ModExprId, ModTypeId, PatId, SigItemId, StructItemId,
    TypeExprId, UpperIdent,
};

/// Target rule filter in Makefile dependency output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DepTargetFilter {
    /// Emit both bytecode (`.cmo`/`.cmi`) and native (`.cmx`/`.cmi`) Makefile rules.
    #[default]
    Both,
    /// Emit only native (`.cmx` / `.cmi`) rules (`-native`).
    NativeOnly,
    /// Emit only bytecode (`.cmo` / `.cmi`) rules (`-bytecode`).
    BytecodeOnly,
}

/// Line-wrapping policy in Makefile dependency output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DepLineStyle {
    /// Wrap long Makefile dependency lines with ` \` continuations.
    #[default]
    MultiLine,
    /// Emit each Makefile rule on a single unwrapped line (`-one-line`).
    OneLine,
}

/// Primary output format of `olang-dep`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepOutputMode {
    /// Standard Makefile target dependency lines.
    Makefile {
        /// Bytecode/native target filter.
        targets: DepTargetFilter,
        /// Single-line vs wrapped style.
        line_style: DepLineStyle,
    },
    /// Raw external module list `<file>: Mod1 Mod2` (`-modules`).
    Modules,
    /// Topologically sorted input file list (`-sort`).
    TopologicalSort,
}

impl Default for DepOutputMode {
    /// Returns the default multi-line Makefile output mode for both native and bytecode targets.
    ///
    /// # Returns
    /// [`DepOutputMode::Makefile`] with [`DepTargetFilter::Both`] and [`DepLineStyle::MultiLine`].
    fn default() -> Self {
        Self::Makefile {
            targets: DepTargetFilter::Both,
            line_style: DepLineStyle::MultiLine,
        }
    }
}

/// Configuration options for [`analyze_dependencies`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DepConfig {
    /// Output format (`Makefile`, `Modules`, or `TopologicalSort`).
    pub mode: DepOutputMode,
    /// `-I <dir>` search directories used to resolve external modules to `.ml`/`.mli` paths.
    pub include_dirs: Vec<PathBuf>,
    /// `-open <Mod>` implicitly opened module names added to every other unit's dependencies.
    pub implicit_opens: Vec<String>,
}

/// Derives the capitalized OCaml module name from a `.ml` or `.mli` file stem (`foo_bar.ml` -> `"Foo_bar"`).
///
/// # Arguments
/// * `path` - Source path.
///
/// # Returns
/// Capitalized unit name.
#[must_use]
pub fn module_name_of_file(path: &Path) -> String {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("Unit");
    let mut chars = stem.chars();
    let first = chars.next().unwrap_or('U');
    let mut out = String::with_capacity(stem.len());
    out.push(first.to_ascii_uppercase());
    for c in chars {
        out.push(c);
    }
    out
}

/// Extracts sorted external uppercase module names referenced by an OCaml `.ml` or `.mli` buffer.
///
/// Respects lexical module shadowing (`module M = ...`, `module rec`, `let module`, functor parameters).
///
/// # Arguments
/// * `path` - File path (`.mli` parsed as interface, all others as `.ml` implementation).
/// * `source` - UTF-8 OCaml source text.
/// * `implicit_opens` - `-open <Mod>` modules implicitly referenced unless matching `path`'s own unit.
///
/// # Returns
/// Sorted [`BTreeSet`] of external module names.
///
/// # Errors
/// Returns [`OlangError`] on lexical or syntax errors.
pub fn extract_unit_dependencies(
    path: &Path,
    source: &str,
    implicit_opens: &[String],
) -> OlangResult<BTreeSet<String>> {
    let self_mod = module_name_of_file(path);
    let mut bound = BTreeSet::from([self_mod.clone()]);
    let mut out = BTreeSet::new();
    for opened in implicit_opens {
        if opened != &self_mod {
            out.insert(opened.clone());
        }
    }
    if is_mli(path) {
        let iface = parse_interface(path, source)?;
        walk_sig_items(&iface.arena, &iface.items, &mut bound, &mut out)?;
    } else {
        let unit = parse_implementation(path, source)?;
        walk_struct_items(&unit.arena, &unit.items, &mut bound, &mut out)?;
    }
    out.remove(&self_mod);
    Ok(out)
}

/// Runs `olang-dep` over `files` according to `config`, returning formatted stdout text.
///
/// # Arguments
/// * `files` - Input `.ml` and `.mli` paths.
/// * `config` - [`DepConfig`].
/// * `fs` - Hexagonal [`FsPort`].
///
/// # Returns
/// Formatted `ocamldep`-compatible output string.
///
/// # Errors
/// Returns [`OlangError`] on I/O errors, syntax errors, or dependency cycles under `-sort`.
pub fn analyze_dependencies(
    files: &[PathBuf],
    config: &DepConfig,
    fs: &dyn FsPort,
) -> OlangResult<String> {
    let mut per_file_deps: Vec<(PathBuf, BTreeSet<String>)> = Vec::with_capacity(files.len());
    for path in files {
        let src = fs.read_to_string(path)?;
        let deps = extract_unit_dependencies(path, &src, &config.implicit_opens)?;
        per_file_deps.push((path.clone(), deps));
    }

    match config.mode {
        DepOutputMode::Modules => Ok(render_modules_mode(&per_file_deps)),
        DepOutputMode::TopologicalSort => render_sorted_mode(&per_file_deps),
        DepOutputMode::Makefile {
            targets,
            line_style,
        } => {
            let index = build_unit_location_index(files, &config.include_dirs, fs);
            Ok(render_makefile_mode(
                &per_file_deps,
                &index,
                targets,
                line_style,
            ))
        }
    }
}

/// Checks whether `path` ends with `.mli`.
///
/// # Arguments
/// * `path` - File path.
///
/// # Returns
/// `true` if extension is `"mli"`.
fn is_mli(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()) == Some("mli")
}

/// Presence descriptor for a discovered compilation unit in input files or `-I` directories.
#[derive(Clone, Debug)]
struct UnitPaths {
    /// Base path without extension (`dir/foo`).
    stem_path: PathBuf,
    /// Whether `<stem>.ml` exists.
    has_ml: bool,
    /// Whether `<stem>.mli` exists.
    has_mli: bool,
}

/// Indexes available `.ml` / `.mli` stems across `files`, their parent directories, and `include_dirs`.
///
/// # Arguments
/// * `files` - Explicit CLI input paths.
/// * `include_dirs` - `-I` search directories.
/// * `fs` - [`FsPort`].
///
/// # Returns
/// Map `ModuleName -> UnitPaths`.
fn build_unit_location_index(
    files: &[PathBuf],
    include_dirs: &[PathBuf],
    fs: &dyn FsPort,
) -> BTreeMap<String, UnitPaths> {
    let mut map: BTreeMap<String, UnitPaths> = BTreeMap::new();
    for f in files {
        let mname = module_name_of_file(f);
        let stem = f.with_extension("");
        let entry = map.entry(mname).or_insert_with(|| UnitPaths {
            has_ml: fs.exists(&stem.with_extension("ml")),
            has_mli: fs.exists(&stem.with_extension("mli")),
            stem_path: stem.clone(),
        });
        if is_mli(f) {
            entry.has_mli = true;
        } else {
            entry.has_ml = true;
        }
    }
    for dir in include_dirs {
        for fp in fs.list_files_recursive(dir).unwrap_or_default() {
            let ext = fp.extension().and_then(|e| e.to_str()).unwrap_or("");
            if ext != "ml" && ext != "mli" {
                continue;
            }
            let mname = module_name_of_file(&fp);
            let stem = fp.with_extension("");
            let entry = map.entry(mname).or_insert_with(|| UnitPaths {
                stem_path: stem,
                has_ml: false,
                has_mli: false,
            });
            if ext == "mli" {
                entry.has_mli = true;
            } else {
                entry.has_ml = true;
            }
        }
    }
    map
}

/// Renders `-modules` output (`<path>: Mod1 Mod2\n`).
///
/// # Arguments
/// * `per_file` - `(path, external_modules)` pairs.
///
/// # Returns
/// Formatted string.
fn render_modules_mode(per_file: &[(PathBuf, BTreeSet<String>)]) -> String {
    let mut out = String::new();
    for (path, deps) in per_file {
        if deps.is_empty() {
            let _ = writeln!(out, "{}:", path.display());
        } else {
            let joined: Vec<&str> = deps.iter().map(String::as_str).collect();
            let _ = writeln!(out, "{}: {}", path.display(), joined.join(" "));
        }
    }
    out
}

/// Renders `-sort` output via deterministic Kahn topological sorting (with `.mli` preceding sibling `.ml`).
///
/// # Arguments
/// * `per_file` - `(path, external_modules)` pairs.
///
/// # Returns
/// Space-separated file list ending with `\n`.
///
/// # Errors
/// Returns [`OlangError::ToolGeneration`] if a dependency cycle exists among `per_file`.
fn render_sorted_mode(per_file: &[(PathBuf, BTreeSet<String>)]) -> OlangResult<String> {
    if per_file.is_empty() {
        return Ok(String::new());
    }
    let n = per_file.len();
    let mut iface_idx_by_mod = BTreeMap::new();
    let mut impl_idx_by_mod = BTreeMap::new();
    for (idx, (p, _)) in per_file.iter().enumerate() {
        let m = module_name_of_file(p);
        if is_mli(p) {
            iface_idx_by_mod.insert(m, idx);
        } else {
            impl_idx_by_mod.insert(m, idx);
        }
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indeg: Vec<usize> = vec![0; n];
    let add_edge = |u: usize, v: usize, g: &mut [Vec<usize>], deg: &mut [usize]| {
        let _ = g.get_mut(u).map(|neighbors| neighbors.push(v));
        let _ = deg.get_mut(v).map(|d| *d = d.saturating_add(1));
    };

    for (idx, (p, deps)) in per_file.iter().enumerate() {
        let self_m = module_name_of_file(p);
        if !is_mli(p)
            && let Some(&mli_idx) = iface_idx_by_mod.get(&self_m)
        {
            add_edge(mli_idx, idx, &mut adj, &mut indeg);
        }
        for dep_m in deps {
            if let Some(&dep_mli) = iface_idx_by_mod.get(dep_m) {
                add_edge(dep_mli, idx, &mut adj, &mut indeg);
            }
            if !is_mli(p)
                && let Some(&dep_ml) = impl_idx_by_mod.get(dep_m)
            {
                add_edge(dep_ml, idx, &mut adj, &mut indeg);
            }
        }
    }

    let mut ready: BTreeSet<usize> = indeg
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| if d == 0 { Some(i) } else { None })
        .collect();
    let mut order = Vec::with_capacity(n);
    while let Some(&u) = ready.first() {
        let _ = ready.remove(&u);
        order.push(u);
        for v in adj.get(u).cloned().unwrap_or_default() {
            let _ = indeg.get_mut(v).map(|d| {
                *d = d.saturating_sub(1);
                if *d == 0 {
                    ready.insert(v);
                }
            });
        }
    }
    if order.len() != n {
        let cycle_path = per_file.first().map_or_default(|(p, _)| p.clone());
        return Err(OlangError::ToolGeneration {
            tool: "olang-dep",
            path: cycle_path,
            line: 1,
            column: 1,
            reason: String::from("cyclic module dependency detected during -sort"),
        });
    }
    let names: Vec<String> = order
        .into_iter()
        .filter_map(|i| per_file.get(i).map(|(p, _)| p.display().to_string()))
        .collect();
    Ok(format!("{}\n", names.join(" ")))
}

/// Renders Makefile rules (`foo.cmi:`, `foo.cmo:`, `foo.cmx:`) for `per_file`.
///
/// # Arguments
/// * `per_file` - `(path, external_modules)` pairs.
/// * `index` - Known unit stem index.
/// * `targets` - [`DepTargetFilter`].
/// * `line_style` - [`DepLineStyle`].
///
/// # Returns
/// Makefile dependency rules text.
fn render_makefile_mode(
    per_file: &[(PathBuf, BTreeSet<String>)],
    index: &BTreeMap<String, UnitPaths>,
    targets: DepTargetFilter,
    line_style: DepLineStyle,
) -> String {
    let mut out = String::new();
    for (path, deps) in per_file {
        let self_mod = module_name_of_file(path);
        let stem = path.with_extension("");
        if is_mli(path) {
            let mut prereqs = Vec::new();
            for dm in deps {
                if let Some(up) = index.get(dm) {
                    prereqs.push(up.stem_path.with_extension("cmi").display().to_string());
                }
            }
            emit_make_rule(
                &mut out,
                &stem.with_extension("cmi").display().to_string(),
                &prereqs,
                line_style,
            );
            continue;
        }
        let has_own_mli = index.get(&self_mod).is_some_and(|u| u.has_mli);
        if targets != DepTargetFilter::NativeOnly {
            let mut bc_reqs = Vec::new();
            for dm in deps {
                if let Some(up) = index.get(dm) {
                    bc_reqs.push(up.stem_path.with_extension("cmi").display().to_string());
                }
            }
            if has_own_mli {
                bc_reqs.push(stem.with_extension("cmi").display().to_string());
            }
            emit_make_rule(
                &mut out,
                &stem.with_extension("cmo").display().to_string(),
                &bc_reqs,
                line_style,
            );
        }
        if targets != DepTargetFilter::BytecodeOnly {
            let mut nat_reqs = Vec::new();
            for dm in deps {
                if let Some(up) = index.get(dm) {
                    let ext = if up.has_ml { "cmx" } else { "cmi" };
                    nat_reqs.push(up.stem_path.with_extension(ext).display().to_string());
                }
            }
            if has_own_mli {
                nat_reqs.push(stem.with_extension("cmi").display().to_string());
            }
            emit_make_rule(
                &mut out,
                &stem.with_extension("cmx").display().to_string(),
                &nat_reqs,
                line_style,
            );
        }
    }
    out
}

/// Appends one formatted Makefile rule `target: req1 req2` to `out`.
///
/// # Arguments
/// * `out` - Destination buffer.
/// * `target` - LHS target artifact path.
/// * `prereqs` - Ordered prerequisite paths.
/// * `line_style` - [`DepLineStyle`].
fn emit_make_rule(out: &mut String, target: &str, prereqs: &[String], line_style: DepLineStyle) {
    if prereqs.is_empty() {
        let _ = writeln!(out, "{target} :");
        return;
    }
    if line_style == DepLineStyle::OneLine {
        let _ = writeln!(out, "{target} : {}", prereqs.join(" "));
        return;
    }
    let mut col = target.len().saturating_add(2);
    let _ = write!(out, "{target} :");
    for req in prereqs {
        if col.saturating_add(1).saturating_add(req.len()) > 75 {
            out.push_str(" \\\n   ");
            col = 3;
        }
        let _ = write!(out, " {req}");
        col = col.saturating_add(1).saturating_add(req.len());
    }
    out.push('\n');
}

/// Records the root uppercase module name of `mp` into `out` if not in `bound`.
///
/// # Arguments
/// * `mp` - Inspected [`ModPath`].
/// * `bound` - Locally bound module names.
/// * `out` - Output external module set.
fn record_mod_path(mp: &ModPath, bound: &BTreeSet<String>, out: &mut BTreeSet<String>) {
    match mp {
        ModPath::Ident(u) => {
            if !bound.contains(u.as_str()) {
                out.insert(u.as_str().to_owned());
            }
        }
        ModPath::Dot(base, _) => record_mod_path(base, bound, out),
        ModPath::Apply(f, a) => {
            record_mod_path(f, bound, out);
            record_mod_path(a, bound, out);
        }
    }
}

/// Records an optional [`ModPath`] reference when `Some`.
///
/// # Arguments
/// * `mp` - Optional [`ModPath`].
/// * `bound` - Locally bound module names.
/// * `out` - Output external module set.
fn record_opt_mod_path(mp: Option<&ModPath>, bound: &BTreeSet<String>, out: &mut BTreeSet<String>) {
    let _ = mp.map(|p| record_mod_path(p, bound, out));
}

/// Inserts an optional [`UpperIdent`] module binder into `bound` when `Some`.
///
/// # Arguments
/// * `name` - Optional [`UpperIdent`].
/// * `bound` - Mutable locally bound module set.
fn bind_opt_upper(name: Option<&UpperIdent>, bound: &mut BTreeSet<String>) {
    let _ = name.map(|u| bound.insert(u.as_str().to_owned()));
}

/// Walks an optional [`TypeExprId`] when `Some`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `ty_opt` - Optional [`TypeExprId`].
/// * `bound` - Locally bound module names.
/// * `out` - Output external module set.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_opt_type_expr(
    arena: &AstArena,
    ty_opt: Option<TypeExprId>,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    if let Some(t) = ty_opt {
        walk_type_expr(arena, t, bound, out)?;
    }
    Ok(())
}

/// Walks an optional [`ExprId`] when `Some`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `expr_opt` - Optional [`ExprId`].
/// * `bound` - Locally bound module names.
/// * `out` - Output external module set.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_opt_expr(
    arena: &AstArena,
    expr_opt: Option<ExprId>,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    if let Some(e) = expr_opt {
        walk_expr(arena, e, bound, out)?;
    }
    Ok(())
}

/// Walks a [`FunctorParam`] list, extending `bound` for named parameters.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `param` - [`FunctorParam`].
/// * `bound` - Mutable locally bound module set.
/// * `out` - Output external module set.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_functor_param(
    arena: &AstArena,
    param: &FunctorParam,
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    if let FunctorParam::Named { name, sig_ty } = param {
        walk_mod_type(arena, *sig_ty, bound, out)?;
        bind_opt_upper(name.as_ref(), bound);
    }
    Ok(())
}

/// Walks a slice of [`StructItemId`]s collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `items` - Structure item handles.
/// * `bound` - Mutable locally bound module set.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on out-of-bounds arena handles.
fn walk_struct_items(
    arena: &AstArena,
    items: &[StructItemId],
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for &id in items {
        match &arena.get(id)?.kind {
            StructItem::Eval(e) => walk_expr(arena, *e, bound, out)?,
            StructItem::Value { bindings, .. } => {
                for b in bindings {
                    let mut inner = bound.clone();
                    walk_pat(arena, b.pat, &mut inner, out)?;
                    for p in &b.params {
                        walk_func_param(arena, p, &mut inner, out)?;
                    }
                    walk_expr(arena, b.expr, &inner, out)?;
                }
            }
            StructItem::External(ext) => walk_type_expr(arena, ext.ty, bound, out)?,
            StructItem::Type { decls, .. } => {
                for d in decls {
                    walk_type_decl(arena, d, bound, out)?;
                }
            }
            StructItem::TypeExt(te) => {
                record_opt_mod_path(te.path.module_path.as_ref(), bound, out);
                for c in &te.constructors {
                    walk_ctor_args(arena, &c.args, bound, out)?;
                    walk_opt_type_expr(arena, c.gadt_ret, bound, out)?;
                }
            }
            StructItem::Exception(ed) => walk_exception_kind(arena, &ed.kind, bound, out)?,
            StructItem::Module(mb) => {
                let mut inner = bound.clone();
                for fp in &mb.params {
                    walk_functor_param(arena, fp, &mut inner, out)?;
                }
                if let Some(st) = mb.sig_ty {
                    walk_mod_type(arena, st, &inner, out)?;
                }
                walk_mod_expr(arena, mb.expr, &inner, out)?;
                bind_opt_upper(mb.name.as_ref(), bound);
            }
            StructItem::RecModule(recs) => {
                for r in recs {
                    bound.insert(r.name.as_str().to_owned());
                }
                for r in recs {
                    walk_mod_type(arena, r.sig_ty, bound, out)?;
                    walk_mod_expr(arena, r.expr, bound, out)?;
                }
            }
            StructItem::ModuleType {
                sig_ty: Some(st), ..
            } => {
                walk_mod_type(arena, *st, bound, out)?;
            }
            StructItem::Open { expr, .. } | StructItem::Include(expr) => {
                walk_mod_expr(arena, *expr, bound, out)?;
            }
            StructItem::Class(cdecls) => {
                for cd in cdecls {
                    let mut inner = bound.clone();
                    for p in &cd.term_params {
                        walk_func_param(arena, p, &mut inner, out)?;
                    }
                    if let Some(ct) = cd.sig_ty {
                        walk_class_type(arena, ct, &inner, out)?;
                    }
                    walk_class_expr(arena, cd.body, &inner, out)?;
                }
            }
            StructItem::ClassType(ctdecls) => {
                for ctd in ctdecls {
                    walk_class_type(arena, ctd.body, bound, out)?;
                }
            }
            StructItem::ModuleType { sig_ty: None, .. }
            | StructItem::FloatingAttr(_)
            | StructItem::Extension { .. } => {}
        }
    }
    Ok(())
}

/// Walks a slice of [`SigItemId`]s collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `items` - Signature item handles.
/// * `bound` - Mutable locally bound module set.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on out-of-bounds arena handles.
fn walk_sig_items(
    arena: &AstArena,
    items: &[SigItemId],
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for &id in items {
        match &arena.get(id)?.kind {
            SigItem::Value { ty, .. } => walk_type_expr(arena, *ty, bound, out)?,
            SigItem::External(ext) => walk_type_expr(arena, ext.ty, bound, out)?,
            SigItem::Type { decls, .. } => {
                for d in decls {
                    walk_type_decl(arena, d, bound, out)?;
                }
            }
            SigItem::TypeExt(te) => {
                record_opt_mod_path(te.path.module_path.as_ref(), bound, out);
                for c in &te.constructors {
                    walk_ctor_args(arena, &c.args, bound, out)?;
                }
            }
            SigItem::Exception(ed) => walk_exception_kind(arena, &ed.kind, bound, out)?,
            SigItem::Module {
                name,
                params,
                sig_ty,
            } => {
                let mut inner = bound.clone();
                for fp in params {
                    walk_functor_param(arena, fp, &mut inner, out)?;
                }
                walk_mod_type(arena, *sig_ty, &inner, out)?;
                bind_opt_upper(name.as_ref(), bound);
            }
            SigItem::RecModule(recs) => {
                for (u, _) in recs {
                    bound.insert(u.as_str().to_owned());
                }
                for (_, st) in recs {
                    walk_mod_type(arena, *st, bound, out)?;
                }
            }
            SigItem::ModuleType {
                sig_ty: Some(st), ..
            }
            | SigItem::Include(st) => {
                walk_mod_type(arena, *st, bound, out)?;
            }
            SigItem::Open { path, .. } => record_mod_path(path, bound, out),
            SigItem::Class(cts) | SigItem::ClassType(cts) => {
                for ctd in cts {
                    walk_class_type(arena, ctd.body, bound, out)?;
                }
            }
            SigItem::ModuleType { sig_ty: None, .. }
            | SigItem::FloatingAttr(_)
            | SigItem::Extension { .. } => {}
        }
    }
    Ok(())
}

/// Walks a [`TypeDecl`] collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `decl` - [`TypeDecl`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_type_decl(
    arena: &AstArena,
    decl: &TypeDecl,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    if let Some(m) = decl.manifest {
        walk_type_expr(arena, m, bound, out)?;
    }
    match &decl.kind {
        TypeDeclKind::Variant(ctors) => {
            for c in ctors {
                walk_ctor_args(arena, &c.args, bound, out)?;
                if let Some(r) = c.gadt_ret {
                    walk_type_expr(arena, r, bound, out)?;
                }
            }
        }
        TypeDeclKind::Record(fields) => {
            for f in fields {
                walk_type_expr(arena, f.ty, bound, out)?;
            }
        }
        TypeDeclKind::Abstract | TypeDeclKind::Open | TypeDeclKind::External(_) => {}
    }
    for (t1, t2) in &decl.constraints {
        walk_type_expr(arena, *t1, bound, out)?;
        walk_type_expr(arena, *t2, bound, out)?;
    }
    Ok(())
}

/// Walks [`ConstructorArgs`] collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `args` - [`ConstructorArgs`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_ctor_args(
    arena: &AstArena,
    args: &ConstructorArgs,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match args {
        ConstructorArgs::Tuple(tys) => {
            for &t in tys {
                walk_type_expr(arena, t, bound, out)?;
            }
        }
        ConstructorArgs::InlineRecord(fields) => {
            for f in fields {
                walk_type_expr(arena, f.ty, bound, out)?;
            }
        }
    }
    Ok(())
}

/// Walks an [`ExceptionDeclKind`] collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `kind` - [`ExceptionDeclKind`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_exception_kind(
    arena: &AstArena,
    kind: &ExceptionDeclKind,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match kind {
        ExceptionDeclKind::Constructor { args, gadt_ret } => {
            walk_ctor_args(arena, args, bound, out)?;
            walk_opt_type_expr(arena, *gadt_ret, bound, out)?;
        }
        ExceptionDeclKind::Rebind(qid) => {
            record_opt_mod_path(qid.module_path.as_ref(), bound, out);
        }
    }
    Ok(())
}

/// Walks a [`TypeExprId`] collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `ty_id` - Type expression handle.
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_type_expr(
    arena: &AstArena,
    ty_id: TypeExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(ty_id)?.kind {
        TypeExpr::Any | TypeExpr::Var(_) => {}
        TypeExpr::Tuple(items) => {
            for (_, t) in items {
                walk_type_expr(arena, *t, bound, out)?;
            }
        }
        TypeExpr::Arrow {
            domain, codomain, ..
        } => {
            walk_type_expr(arena, *domain, bound, out)?;
            walk_type_expr(arena, *codomain, bound, out)?;
        }
        TypeExpr::ModArrow { name, sig_ty, body } => {
            walk_mod_type(arena, *sig_ty, bound, out)?;
            let mut inner = bound.clone();
            inner.insert(name.as_str().to_owned());
            walk_type_expr(arena, *body, &inner, out)?;
        }
        TypeExpr::Constr { args, path } | TypeExpr::ClassPath { args, path } => {
            record_opt_mod_path(path.module_path.as_ref(), bound, out);
            for &a in args {
                walk_type_expr(arena, a, bound, out)?;
            }
        }
        TypeExpr::Object { fields, .. } => {
            for f in fields {
                match f {
                    ObjectTypeField::Method { ty, .. } | ObjectTypeField::Inherit(ty) => {
                        walk_type_expr(arena, *ty, bound, out)?;
                    }
                }
            }
        }
        TypeExpr::Alias { ty, .. } | TypeExpr::Poly { body: ty, .. } => {
            walk_type_expr(arena, *ty, bound, out)?;
        }
        TypeExpr::PolyVariant { fields, .. } => {
            for f in fields {
                match f {
                    PolyVariantField::Tag { payloads, .. } => {
                        for &t in payloads {
                            walk_type_expr(arena, t, bound, out)?;
                        }
                    }
                    PolyVariantField::Inherit(t) => walk_type_expr(arena, *t, bound, out)?,
                }
            }
        }
        TypeExpr::Package(pkg) => {
            record_opt_mod_path(pkg.path.module_path.as_ref(), bound, out);
            for (q, t) in &pkg.constraints {
                record_opt_mod_path(q.module_path.as_ref(), bound, out);
                walk_type_expr(arena, *t, bound, out)?;
            }
        }
    }
    Ok(())
}

/// Walks a [`ModTypeId`] collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `mt_id` - Module-type handle.
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_mod_type(
    arena: &AstArena,
    mt_id: ModTypeId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(mt_id)?.kind {
        ModType::Path(q) => record_opt_mod_path(q.module_path.as_ref(), bound, out),
        ModType::Sig(items) => {
            let mut inner = bound.clone();
            walk_sig_items(arena, items, &mut inner, out)?;
        }
        ModType::Functor { param, result } => {
            let mut inner = bound.clone();
            walk_functor_param(arena, param, &mut inner, out)?;
            walk_mod_type(arena, *result, &inner, out)?;
        }
        ModType::With { base, constraints } => {
            walk_mod_type(arena, *base, bound, out)?;
            for c in constraints {
                match c {
                    WithConstraint::TypeEq { ty, .. } | WithConstraint::TypeSubst { ty, .. } => {
                        walk_type_expr(arena, *ty, bound, out)?;
                    }
                    WithConstraint::ModuleEq { target, .. }
                    | WithConstraint::ModuleSubst { target, .. } => {
                        record_mod_path(target, bound, out);
                    }
                }
            }
        }
        ModType::ModuleTypeOf(me) => walk_mod_expr(arena, *me, bound, out)?,
        ModType::Alias(mp) => record_mod_path(mp, bound, out),
    }
    Ok(())
}

/// Walks a [`ModExprId`] collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `me_id` - Module-expression handle.
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_mod_expr(
    arena: &AstArena,
    me_id: ModExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(me_id)?.kind {
        ModExpr::Path(mp) => record_mod_path(mp, bound, out),
        ModExpr::Struct(items) => {
            let mut inner = bound.clone();
            walk_struct_items(arena, items, &mut inner, out)?;
        }
        ModExpr::Functor { param, body } => {
            let mut inner = bound.clone();
            walk_functor_param(arena, param, &mut inner, out)?;
            walk_mod_expr(arena, *body, &inner, out)?;
        }
        ModExpr::Apply { functor, arg } => {
            walk_mod_expr(arena, *functor, bound, out)?;
            if let Some(a) = arg {
                walk_mod_expr(arena, *a, bound, out)?;
            }
        }
        ModExpr::Constraint { expr, sig_ty } => {
            walk_mod_expr(arena, *expr, bound, out)?;
            walk_mod_type(arena, *sig_ty, bound, out)?;
        }
        ModExpr::Unpack { expr, sig_ty } => {
            walk_expr(arena, *expr, bound, out)?;
            record_opt_mod_path(
                sig_ty
                    .as_ref()
                    .and_then(|pkg| pkg.path.module_path.as_ref()),
                bound,
                out,
            );
        }
    }
    Ok(())
}

/// Walks a [`FuncParam`], extending `bound` when `(module M : S)` is encountered.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `param` - [`FuncParam`].
/// * `bound` - Mutable locally bound module set.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_func_param(
    arena: &AstArena,
    param: &FuncParam,
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match param {
        FuncParam::Val { default, pat, .. } => {
            walk_opt_expr(arena, *default, bound, out)?;
            walk_pat(arena, *pat, bound, out)?;
        }
        FuncParam::Module { name, sig_ty } => {
            walk_mod_type(arena, *sig_ty, bound, out)?;
            bind_opt_upper(name.as_ref(), bound);
        }
        FuncParam::NewType(_) => {}
    }
    Ok(())
}

/// Walks a [`PatId`], extending `bound` if `(module M)` unpacks a first-class module.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `pat_id` - Pattern handle.
/// * `bound` - Mutable locally bound module set.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_pat(
    arena: &AstArena,
    pat_id: PatId,
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(pat_id)?.kind {
        Pattern::Alias { pat, .. } | Pattern::Lazy(pat) | Pattern::Exception(pat) => {
            walk_pat(arena, *pat, bound, out)?;
        }
        Pattern::Tuple { items, .. } => {
            for (_, p) in items {
                walk_pat(arena, *p, bound, out)?;
            }
        }
        Pattern::Construct { ctor, arg, .. } => {
            match ctor {
                ConstructorHead::Named(q) => {
                    record_opt_mod_path(q.module_path.as_ref(), bound, out);
                }
                ConstructorHead::Cons(h, t) => {
                    walk_pat(arena, *h, bound, out)?;
                    walk_pat(arena, *t, bound, out)?;
                }
                ConstructorHead::Nil => {}
            }
            if let Some(a) = arg {
                walk_pat(arena, *a, bound, out)?;
            }
        }
        Pattern::PolyVariant { arg: Some(a), .. } => walk_pat(arena, *a, bound, out)?,
        Pattern::Record { fields, .. } => {
            for rf in fields {
                record_opt_mod_path(rf.field.module_path.as_ref(), bound, out);
                if let Some(p) = rf.pat {
                    walk_pat(arena, p, bound, out)?;
                }
            }
        }
        Pattern::Array { elems, .. } => {
            for &e in elems {
                walk_pat(arena, e, bound, out)?;
            }
        }
        Pattern::Or { left, right } => {
            walk_pat(arena, *left, bound, out)?;
            walk_pat(arena, *right, bound, out)?;
        }
        Pattern::Constraint { pat, ty } => {
            walk_pat(arena, *pat, bound, out)?;
            walk_type_expr(arena, *ty, bound, out)?;
        }
        Pattern::TypeDispatch(q) => record_opt_mod_path(q.module_path.as_ref(), bound, out),
        Pattern::UnpackModule { name, sig_ty } => {
            record_opt_mod_path(
                sig_ty
                    .as_ref()
                    .and_then(|pkg| pkg.path.module_path.as_ref()),
                bound,
                out,
            );
            bind_opt_upper(name.as_ref(), bound);
        }
        Pattern::Effect { eff_pat, cont_pat } => {
            walk_pat(arena, *eff_pat, bound, out)?;
            walk_pat(arena, *cont_pat, bound, out)?;
        }
        Pattern::Open { module_path, pat } => {
            record_mod_path(module_path, bound, out);
            walk_pat(arena, *pat, bound, out)?;
        }
        Pattern::Any
        | Pattern::Var(_)
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::PolyVariant { arg: None, .. } => {}
    }
    Ok(())
}

/// Walks an [`ExprId`] collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `expr_id` - Expression handle.
/// * `bound` - Locally bound module names.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_expr(
    arena: &AstArena,
    expr_id: ExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(expr_id)?.kind {
        Expr::Ident(q) => record_opt_mod_path(q.module_path.as_ref(), bound, out),
        Expr::NewInstance(q) => record_opt_mod_path(q.module_path.as_ref(), bound, out),
        Expr::Constant(_) | Expr::PolyVariant { arg: None, .. } | Expr::Extension { .. } => {}
        Expr::Let { bindings, body, .. } => walk_let_expr(arena, bindings, *body, bound, out)?,
        Expr::LetOp {
            first, ands, body, ..
        } => walk_let_op_expr(arena, first, ands, *body, bound, out)?,
        Expr::LetLocalItem { item, body } => walk_local_item(arena, item, *body, bound, out)?,
        Expr::Function(FunctionExpr::Fun {
            params,
            ret_ty,
            body,
        }) => walk_fun_expr(arena, params, *ret_ty, *body, bound, out)?,
        Expr::Function(FunctionExpr::Cases(arms)) => walk_arms(arena, arms, bound, out)?,
        Expr::Apply { func, args } => {
            walk_expr(arena, *func, bound, out)?;
            for a in args {
                walk_expr(arena, a.expr, bound, out)?;
            }
        }
        Expr::Match { scrutinee, arms }
        | Expr::Try {
            body: scrutinee,
            arms,
        } => {
            walk_expr(arena, *scrutinee, bound, out)?;
            walk_arms(arena, arms, bound, out)?;
        }
        Expr::Tuple(items) => {
            for (_, e) in items {
                walk_expr(arena, *e, bound, out)?;
            }
        }
        Expr::Construct { ctor, arg } => walk_construct_expr(arena, ctor, *arg, bound, out)?,
        Expr::PolyVariant { arg: Some(a), .. }
        | Expr::Assert(a)
        | Expr::Lazy(a)
        | Expr::SendMethod { recv: a, .. }
        | Expr::SetInstVar { value: a, .. }
        | Expr::Attributed { expr: a, .. } => walk_expr(arena, *a, bound, out)?,
        Expr::Record { base, fields } => walk_record_expr(arena, *base, fields, bound, out)?,
        Expr::Field { base, field } | Expr::AtomicLoc { base, field } => {
            walk_field_access(arena, *base, field, None, bound, out)?;
        }
        Expr::SetField { base, field, value } => {
            walk_field_access(arena, *base, field, Some(*value), bound, out)?;
        }
        Expr::Index {
            base,
            indices,
            assign,
            ..
        } => walk_index_expr(arena, *base, indices, *assign, bound, out)?,
        Expr::Array { elems, .. } => {
            for &e in elems {
                walk_expr(arena, e, bound, out)?;
            }
        }
        Expr::IfThenElse {
            cond,
            then_br,
            else_br,
        } => walk_if_expr(arena, *cond, *then_br, *else_br, bound, out)?,
        Expr::Sequence { first, second }
        | Expr::While {
            cond: first,
            body: second,
        } => {
            walk_expr(arena, *first, bound, out)?;
            walk_expr(arena, *second, bound, out)?;
        }
        Expr::For {
            start,
            finish,
            body,
            ..
        } => {
            for &sub in &[start, finish, body] {
                walk_expr(arena, *sub, bound, out)?;
            }
        }
        Expr::Constraint { expr, ty } => walk_coerce_expr(arena, *expr, None, *ty, bound, out)?,
        Expr::Coerce {
            expr,
            ground,
            target,
        } => {
            walk_coerce_expr(arena, *expr, *ground, *target, bound, out)?;
        }
        Expr::CloneObject(fields) => {
            for (_, e) in fields {
                walk_expr(arena, *e, bound, out)?;
            }
        }
        Expr::ImmediateObject(ob) => walk_object_body(arena, ob, bound, out)?,
        Expr::PackModule { expr, .. } => walk_mod_expr(arena, *expr, bound, out)?,
    }
    Ok(())
}

/// Walks `base.field`, `[%atomic.loc base.field]`, or `base.field <- value`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `base` - Base [`ExprId`].
/// * `field` - Qualified field identifier.
/// * `rhs` - Optional assigned [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_field_access(
    arena: &AstArena,
    base: ExprId,
    field: &olang_syntax::ast::QualIdent<olang_types::compiler::LowerIdent>,
    rhs: Option<ExprId>,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    walk_expr(arena, base, bound, out)?;
    record_opt_mod_path(field.module_path.as_ref(), bound, out);
    walk_opt_expr(arena, rhs, bound, out)
}

/// Walks `if cond then then_br [else else_br]`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `cond` - Condition [`ExprId`].
/// * `then_br` - `then` [`ExprId`].
/// * `else_br` - Optional `else` [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_if_expr(
    arena: &AstArena,
    cond: ExprId,
    then_br: ExprId,
    else_br: Option<ExprId>,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    walk_expr(arena, cond, bound, out)?;
    walk_expr(arena, then_br, bound, out)?;
    if let Some(eb) = else_br {
        walk_expr(arena, eb, bound, out)?;
    }
    Ok(())
}

/// Walks `let` / `let rec` value bindings and continuation body.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `bindings` - [`olang_syntax::ast::LetBinding`] slice.
/// * `body` - Continuation [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_let_expr(
    arena: &AstArena,
    bindings: &[olang_syntax::ast::LetBinding],
    body: ExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let mut inner = bound.clone();
    for b in bindings {
        walk_pat(arena, b.pat, &mut inner, out)?;
        for p in &b.params {
            walk_func_param(arena, p, &mut inner, out)?;
        }
        walk_expr(arena, b.expr, &inner, out)?;
    }
    walk_expr(arena, body, &inner, out)
}

/// Walks `let+ ... and+ ... in body` binding operators.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `first` - Head [`olang_syntax::ast::LetOpBinding`].
/// * `ands` - Additional `(op, binding)` clauses.
/// * `body` - Continuation [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_let_op_expr(
    arena: &AstArena,
    first: &olang_syntax::ast::LetOpBinding,
    ands: &[(String, olang_syntax::ast::LetOpBinding)],
    body: ExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let mut inner = bound.clone();
    walk_pat(arena, first.pat, &mut inner, out)?;
    walk_expr(arena, first.expr, bound, out)?;
    for (_, ab) in ands {
        walk_pat(arena, ab.pat, &mut inner, out)?;
        walk_expr(arena, ab.expr, bound, out)?;
    }
    walk_expr(arena, body, &inner, out)
}

/// Walks `fun params [: ret_ty] -> body`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `params` - Parameter list.
/// * `ret_ty` - Optional return [`TypeExprId`].
/// * `body` - Body [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_fun_expr(
    arena: &AstArena,
    params: &[FuncParam],
    ret_ty: Option<TypeExprId>,
    body: ExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let mut inner = bound.clone();
    for p in params {
        walk_func_param(arena, p, &mut inner, out)?;
    }
    walk_opt_type_expr(arena, ret_ty, &inner, out)?;
    walk_expr(arena, body, &inner, out)
}

/// Walks `(expr [: ground] :> target)` coercions.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `expr` - Inner [`ExprId`].
/// * `ground` - Optional ground [`TypeExprId`].
/// * `target` - Target [`TypeExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_coerce_expr(
    arena: &AstArena,
    expr: ExprId,
    ground: Option<TypeExprId>,
    target: TypeExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    walk_expr(arena, expr, bound, out)?;
    if let Some(g) = ground {
        walk_type_expr(arena, g, bound, out)?;
    }
    walk_type_expr(arena, target, bound, out)
}

/// Walks [`Expr::Construct`] heads and optional payload.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `ctor` - [`ConstructorHead`].
/// * `arg` - Optional payload [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_construct_expr(
    arena: &AstArena,
    ctor: &ConstructorHead<ExprId>,
    arg: Option<ExprId>,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match ctor {
        ConstructorHead::Named(q) => record_opt_mod_path(q.module_path.as_ref(), bound, out),
        ConstructorHead::Cons(h, t) => {
            walk_expr(arena, *h, bound, out)?;
            walk_expr(arena, *t, bound, out)?;
        }
        ConstructorHead::Nil => {}
    }
    walk_opt_expr(arena, arg, bound, out)
}

/// Walks [`Expr::Record`] base and field initializers.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `base` - Optional base record [`ExprId`].
/// * `fields` - Record field list.
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_record_expr(
    arena: &AstArena,
    base: Option<ExprId>,
    fields: &[olang_syntax::ast::RecordExprField],
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    walk_opt_expr(arena, base, bound, out)?;
    for rf in fields {
        record_opt_mod_path(rf.field.module_path.as_ref(), bound, out);
        walk_opt_expr(arena, rf.value, bound, out)?;
    }
    Ok(())
}

/// Walks [`Expr::Index`] base, indices, and optional assignment value.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `base` - Container [`ExprId`].
/// * `indices` - Index expression slice.
/// * `assign` - Optional RHS [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_index_expr(
    arena: &AstArena,
    base: ExprId,
    indices: &[ExprId],
    assign: Option<ExprId>,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    walk_expr(arena, base, bound, out)?;
    for &i in indices {
        walk_expr(arena, i, bound, out)?;
    }
    if let Some(v) = assign {
        walk_expr(arena, v, bound, out)?;
    }
    Ok(())
}

/// Walks `let <local_item> in body`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `item` - [`LocalDeclItem`].
/// * `body` - Continuation [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_local_item(
    arena: &AstArena,
    item: &LocalDeclItem,
    body: ExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let mut inner = bound.clone();
    match item {
        LocalDeclItem::Module(mb) => {
            walk_mod_expr(arena, mb.expr, &inner, out)?;
            bind_opt_upper(mb.name.as_ref(), &mut inner);
        }
        LocalDeclItem::Open { expr, .. } => walk_mod_expr(arena, *expr, &inner, out)?,
        LocalDeclItem::Type { decls, .. } => {
            for d in decls {
                walk_type_decl(arena, d, &inner, out)?;
            }
        }
        LocalDeclItem::ModuleType {
            sig_ty: Some(st), ..
        } => {
            walk_mod_type(arena, *st, &inner, out)?;
        }
        LocalDeclItem::Exception(ed) => walk_exception_kind(arena, &ed.kind, &inner, out)?,
        LocalDeclItem::Class(cs) => {
            for c in cs {
                walk_class_expr(arena, c.body, &inner, out)?;
            }
        }
        LocalDeclItem::ClassType(cts) => {
            for ct in cts {
                walk_class_type(arena, ct.body, &inner, out)?;
            }
        }
        LocalDeclItem::ModuleType { sig_ty: None, .. } => {}
    }
    walk_expr(arena, body, &inner, out)
}

/// Walks match/function arms collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `arms` - [`olang_syntax::ast::MatchArm`] slice.
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_arms(
    arena: &AstArena,
    arms: &[olang_syntax::ast::MatchArm],
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for arm in arms {
        let mut inner = bound.clone();
        walk_pat(arena, arm.pat, &mut inner, out)?;
        if let Some(g) = arm.guard {
            walk_expr(arena, g, &inner, out)?;
        }
        if let MatchRhs::Expr(e) = &arm.rhs {
            walk_expr(arena, *e, &inner, out)?;
        }
    }
    Ok(())
}

/// Walks an [`olang_syntax::ast::ObjectBody`].
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `ob` - [`olang_syntax::ast::ObjectBody`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_object_body(
    arena: &AstArena,
    ob: &olang_syntax::ast::ObjectBody,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for f in &ob.fields {
        match f {
            ClassField::Inherit { class_expr, .. } => {
                walk_class_expr(arena, *class_expr, bound, out)?;
            }
            ClassField::Val { ty, init, .. } => {
                walk_opt_type_expr(arena, *ty, bound, out)?;
                walk_opt_expr(arena, *init, bound, out)?;
            }
            ClassField::Method { params, body, .. } => {
                let mut inner = bound.clone();
                for p in params {
                    walk_func_param(arena, p, &mut inner, out)?;
                }
                walk_opt_expr(arena, *body, &inner, out)?;
            }
            ClassField::Initializer(e) => walk_expr(arena, *e, bound, out)?,
            ClassField::Constraint(t1, t2) => {
                walk_type_expr(arena, *t1, bound, out)?;
                walk_type_expr(arena, *t2, bound, out)?;
            }
        }
    }
    Ok(())
}

/// Walks a [`ClassExprId`].
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `ce_id` - Class expression handle.
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_class_expr(
    arena: &AstArena,
    ce_id: ClassExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(ce_id)?.kind {
        ClassExpr::Path { args, path } => {
            record_opt_mod_path(path.module_path.as_ref(), bound, out);
            for &t in args {
                walk_type_expr(arena, t, bound, out)?;
            }
        }
        ClassExpr::Structure(ob) => walk_object_body(arena, ob, bound, out)?,
        ClassExpr::Fun { param, body } => {
            let mut inner = bound.clone();
            walk_func_param(arena, param, &mut inner, out)?;
            walk_class_expr(arena, *body, &inner, out)?;
        }
        ClassExpr::Apply { class_expr, args } => {
            walk_class_expr(arena, *class_expr, bound, out)?;
            for a in args {
                walk_expr(arena, a.expr, bound, out)?;
            }
        }
        ClassExpr::Let { bindings, body, .. } => {
            let mut inner = bound.clone();
            for b in bindings {
                walk_pat(arena, b.pat, &mut inner, out)?;
                walk_expr(arena, b.expr, &inner, out)?;
            }
            walk_class_expr(arena, *body, &inner, out)?;
        }
        ClassExpr::Constraint {
            class_expr,
            class_ty,
        } => {
            walk_class_expr(arena, *class_expr, bound, out)?;
            walk_class_type(arena, *class_ty, bound, out)?;
        }
    }
    Ok(())
}

/// Walks a [`ClassTypeId`].
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `ct_id` - Class-type handle.
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_class_type(
    arena: &AstArena,
    ct_id: ClassTypeId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(ct_id)?.kind {
        ClassType::Path { args, path } => {
            record_opt_mod_path(path.module_path.as_ref(), bound, out);
            for &t in args {
                walk_type_expr(arena, t, bound, out)?;
            }
        }
        ClassType::Signature { self_ty, fields } => {
            walk_opt_type_expr(arena, *self_ty, bound, out)?;
            for f in fields {
                match f {
                    ClassSigField::Inherit(ct) => walk_class_type(arena, *ct, bound, out)?,
                    ClassSigField::Val { ty, .. } | ClassSigField::Method { ty, .. } => {
                        walk_type_expr(arena, *ty, bound, out)?;
                    }
                    ClassSigField::Constraint(t1, t2) => {
                        walk_type_expr(arena, *t1, bound, out)?;
                        walk_type_expr(arena, *t2, bound, out)?;
                    }
                }
            }
        }
        ClassType::Arrow {
            domain, codomain, ..
        } => {
            walk_type_expr(arena, *domain, bound, out)?;
            walk_class_type(arena, *codomain, bound, out)?;
        }
    }
    Ok(())
}
