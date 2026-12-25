// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Tarjan SCC `module rec` static initialization degree analysis and AST dependency walker.

use super::mod_exprs::{
    check_mod_expr, prepopulate_rec_sig_type_skeletons, rebind_prepopulated_rec_stamps,
};
use super::mod_types_with::check_mod_type;
use super::sig_matching::{check_sig_subsumption, seal_ascribed_signature};
use crate::checker::TypeChecker;
use crate::resolve::value_name_key;
use crate::types::PrimTy;
use crate::types::SemSig;
use crate::types::SigId;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeId;
use crate::types::builtin_stamps;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::ClassDecl;
use olang_syntax::ast::ClassExpr;
use olang_syntax::ast::ClassField;
use olang_syntax::ast::ConstructorHead;
use olang_syntax::ast::Expr;
use olang_syntax::ast::FuncParam;
use olang_syntax::ast::LocalDeclItem;
use olang_syntax::ast::ModExpr;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::RecModuleBinding;
use olang_syntax::ast::StructItem;
use olang_types::compiler::ClassExprId;
use olang_types::compiler::ModExprId;
use olang_types::compiler::StampId;
use olang_types::compiler::StructItemId;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Checks `module rec A : SA = EA and B : SB = EB`, running Tarjan SCC static initialization safety
/// verification before checking mutual implementations against their signatures!
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `rec_list` - [`RecModuleBinding`] slice.
///
/// # Returns
/// Vector of `(name, stamp, sig_id)` triples.
///
/// # Errors
/// Returns [`OlangError::RecursiveModuleUnsafe`] on unguarded dereference cycles or signature errors.
pub fn check_rec_modules(
    tc: &mut TypeChecker<'_>,
    rec_list: &[RecModuleBinding],
) -> OlangResult<Vec<(String, StampId, SigId)>> {
    let mut placeholders = Vec::with_capacity(rec_list.len());
    for rb in rec_list {
        let st = tc.arena.fresh_stamp();
        let sid = prepopulate_rec_sig_type_skeletons(tc, rb.sig_ty, rb.name.as_str())?;
        tc.env.insert_module(rb.name.as_str(), st, sid, None);
        placeholders.push((rb.name.as_str().to_owned(), st, sid));
    }

    for (rb, (mname, _, sid)) in rec_list.iter().zip(placeholders.iter()) {
        let elab_sig = check_mod_type(tc, rb.sig_ty)?;
        let sealed = seal_ascribed_signature(tc.arena, elab_sig, Some(mname))?;
        let rebound = rebind_prepopulated_rec_stamps(tc.arena, *sid, sealed)?;
        let sem = tc.arena.get_sig(rebound)?.clone();
        tc.arena.replace_sig(*sid, sem)?;
    }

    verify_rec_module_tarjan_safety(tc.ast, tc.arena, rec_list, &placeholders, tc.source_map)?;

    for (rb, (_, _, sid)) in rec_list.iter().zip(placeholders.iter()) {
        let (_, impl_sig, _) = check_mod_expr(tc, rb.expr)?;
        let _ = check_sig_subsumption(tc, impl_sig, *sid, rb.span)?;
    }

    Ok(placeholders)
}

/// Static access degree lattice (`Rec_check`) for runtime references between `module rec` peers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum RecAccessDegree {
    /// Guarded reference inside a `fun`, `function`, `lazy`, `functor`, or `method` body.
    Delayed,
    /// Value/module reference evaluated eagerly during module initialization (`let x = B.f 1`).
    Dereferenced,
    /// Unguarded class construction or inheritance reference (`class c = B.c`, `inherit B.c`, `new B.c`).
    DereferencedClass,
}

impl RecAccessDegree {
    /// Returns the active runtime access degree when entering a delaying abstraction (`fun`/`lazy`/`functor`/`method`).
    ///
    /// # Returns
    /// [`Self::Delayed`].
    pub(super) const fn enter_delay(self) -> Self {
        let _ = self;
        Self::Delayed
    }

    /// Promotes a class reference degree to [`Self::DereferencedClass`] when not delayed.
    ///
    /// # Returns
    /// [`Self::Delayed`] when already delayed, otherwise [`Self::DereferencedClass`].
    pub(super) const fn as_class_access(self) -> Self {
        match self {
            Self::Delayed => Self::Delayed,
            Self::Dereferenced | Self::DereferencedClass => Self::DereferencedClass,
        }
    }
}

/// Checks whether a recursive module signature `sig_id` has a backpatchable dummy shape
/// (`CamlinternalMod` safe module: functions, `lazy_t`, exceptions, and safe submodules, with no classes or eager values).
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `sig_id` - Recursive peer [`SigId`].
///
/// # Returns
/// `true` iff `sig_id` can be pre-allocated as a safe dummy block before evaluation.
pub(super) fn is_safe_rec_module_sig(arena: &TypeArena, sig_id: SigId) -> bool {
    arena.get_sig(sig_id).is_ok_and(|sem| match sem {
        SemSig::Functor { .. } => true,
        SemSig::Structure(body) => {
            body.classes.is_empty()
                && body
                    .values
                    .values()
                    .all(|v| is_safe_rec_value_ty(arena, v.scheme.body))
                && body
                    .modules
                    .values()
                    .all(|m| is_safe_rec_module_sig(arena, m.sig_id))
        }
    })
}

/// Checks whether `ty` has a backpatchable `CamlinternalMod` value shape (`Arrow`, `ModArrow`, or `lazy_t`).
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty` - Value [`TypeId`].
///
/// # Returns
/// `true` iff `ty` unfolds to a function or `lazy_t` block.
pub(super) fn is_safe_rec_value_ty(arena: &TypeArena, ty: TypeId) -> bool {
    let peeled = arena.peel_head_type(ty);
    arena.get(peeled).is_ok_and(|node| match node {
        Ty::Arrow { .. } | Ty::ModArrow { .. } => true,
        Ty::Constr { stamp, .. } => *stamp == builtin_stamps::LAZY_T,
        Ty::Var(_)
        | Ty::Prim(_)
        | Ty::Tuple(_)
        | Ty::Skolem(_)
        | Ty::Poly(_)
        | Ty::PolyVariant(_)
        | Ty::Object(_)
        | Ty::Package { .. } => false,
    })
}

/// Runs Tarjan's strongly connected components algorithm over `module rec` runtime dependency edges!
///
/// Rejects any runtime cycle that contains no safe dummy-allocatable module (`!is_safe_rec_module_sig`)
/// or contains an unguarded class/inheritance cycle.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `rec_list` - [`RecModuleBinding`] slice.
/// * `sigs` - Elaborated `(name, stamp, sig_id)` triples.
/// * `source_map` - [`olang_syntax::source_map::SourceMap`].
///
/// # Errors
/// Returns [`OlangError::RecursiveModuleUnsafe`] if an unsafe initialization cycle exists.
pub(super) fn verify_rec_module_tarjan_safety(
    ast: &AstArena,
    arena: &TypeArena,
    rec_list: &[RecModuleBinding],
    sigs: &[(String, StampId, SigId)],
    source_map: &olang_syntax::source_map::SourceMap,
) -> OlangResult<()> {
    let mut name_to_idx: BTreeMap<String, (usize, SigId)> = BTreeMap::new();
    let mut is_safe_sig = Vec::with_capacity(sigs.len());
    for (idx, (mname, _, sid)) in sigs.iter().enumerate() {
        name_to_idx.insert(mname.clone(), (idx, *sid));
        is_safe_sig.push(is_safe_rec_module_sig(arena, *sid));
    }

    let n = rec_list.len();
    let mut adj: Vec<Vec<(usize, RecAccessDegree)>> = Vec::with_capacity(n);
    for rb in rec_list {
        let mut walker = RecDepWalker {
            ast,
            arena,
            peers: &name_to_idx,
            opened_peers: Vec::new(),
            shadowed_values: BTreeSet::new(),
            edges: Vec::new(),
        };
        walker.collect_mod_expr(rb.expr, RecAccessDegree::Dereferenced)?;
        adj.push(walker.edges);
    }

    let mut tarjan = TarjanState {
        index: 0,
        indices: vec![None; n],
        lowlink: vec![0; n],
        on_stack: vec![false; n],
        stack: Vec::new(),
        sccs: Vec::new(),
    };
    for v in 0..n {
        if tarjan.indices.get(v).copied().flatten().is_none() {
            tarjan_dfs(v, &adj, &mut tarjan);
        }
    }

    let zero_span = SourceSpan::from_ordered(olang_types::span::ByteOffset::new(0), 0);
    for scc in &tarjan.sccs {
        let in_scc: BTreeSet<usize> = scc.iter().copied().collect();
        let all_unsafe = scc
            .iter()
            .all(|&idx| !is_safe_sig.get(idx).copied().unwrap_or(false));
        let mut has_internal_runtime_edge = false;
        let mut has_eager_class_edge = false;
        let mut culprit = None;
        for &u in scc {
            for edges in adj.iter().skip(u).take(1) {
                for &(v, deg) in edges {
                    if in_scc.contains(&v) {
                        has_internal_runtime_edge = true;
                        if culprit.is_none() {
                            culprit = Some(u);
                        }
                        if deg == RecAccessDegree::DereferencedClass {
                            has_eager_class_edge = true;
                        }
                    }
                }
            }
        }
        if has_internal_runtime_edge && (all_unsafe || has_eager_class_edge) {
            let u = culprit.unwrap_or(0);
            let span = rec_list.get(u).map_or(zero_span, |r| r.span);
            let loc = source_map.resolve_offset(span.start());
            let names: Vec<&str> = scc
                .iter()
                .filter_map(|&i| rec_list.get(i).map(|r| r.name.as_str()))
                .collect();
            return Err(OlangError::RecursiveModuleUnsafe {
                file: loc.file,
                line: loc.line.get(),
                cycle_summary: format!(
                    "unguarded eager dereference cycle in 'module rec': {}",
                    names.join(" -> ")
                ),
            });
        }
    }
    Ok(())
}

/// Mutable state for Tarjan's strongly-connected-components DFS.
pub(super) struct TarjanState {
    /// Discovery counter.
    pub(super) index: usize,
    /// Per-vertex discovery index (`None` if unvisited).
    pub(super) indices: Vec<Option<usize>>,
    /// Per-vertex lowlink value.
    pub(super) lowlink: Vec<usize>,
    /// Whether vertex is currently on the active Tarjan stack.
    pub(super) on_stack: Vec<bool>,
    /// Active DFS stack.
    pub(super) stack: Vec<usize>,
    /// Discovered strongly connected components.
    pub(super) sccs: Vec<Vec<usize>>,
}

/// Recursive Tarjan SCC DFS visitor over runtime (`!= Ignore`) dependency edges.
///
/// # Arguments
/// * `v` - Current vertex index.
/// * `adj` - Adjacency list.
/// * `st` - Mutable [`TarjanState`].
pub(super) fn tarjan_dfs(v: usize, adj: &[Vec<(usize, RecAccessDegree)>], st: &mut TarjanState) {
    for slot in st.indices.iter_mut().skip(v).take(1) {
        *slot = Some(st.index);
    }
    for ll in st.lowlink.iter_mut().skip(v).take(1) {
        *ll = st.index;
    }
    st.index = st.index.saturating_add(1);
    st.stack.push(v);
    for os in st.on_stack.iter_mut().skip(v).take(1) {
        *os = true;
    }

    for neighbors in adj.iter().skip(v).take(1) {
        for &(w, _) in neighbors {
            let w_idx = st.indices.get(w).copied().flatten();
            if let Some(wi) = w_idx {
                if st.on_stack.get(w).copied().unwrap_or(false) {
                    for v_ll in st.lowlink.iter_mut().skip(v).take(1) {
                        *v_ll = (*v_ll).min(wi);
                    }
                }
            } else {
                tarjan_dfs(w, adj, st);
                let w_ll = st.lowlink.get(w).copied().unwrap_or(0);
                for v_ll in st.lowlink.iter_mut().skip(v).take(1) {
                    *v_ll = (*v_ll).min(w_ll);
                }
            }
        }
    }

    let is_root = st.indices.get(v).copied().flatten() == st.lowlink.get(v).copied();
    if is_root {
        let split_at = st.stack.iter().rposition(|&x| x == v).unwrap_or(0);
        let scc: Vec<usize> = st.stack.drain(split_at..).rev().collect();
        for &w in &scc {
            for os in st.on_stack.iter_mut().skip(w).take(1) {
                *os = false;
            }
        }
        st.sccs.push(scc);
    }
}

/// Scoped `Rec_check` dependency collector tracking `open Peer` and local value shadowing.
pub(super) struct RecDepWalker<'a> {
    /// Surface [`AstArena`].
    pub(super) ast: &'a AstArena,
    /// Elaborated [`TypeArena`].
    pub(super) arena: &'a TypeArena,
    /// Recursive peers `name -> (vertex_idx, sig_id)`.
    pub(super) peers: &'a BTreeMap<String, (usize, SigId)>,
    /// Stack of lexically opened recursive peers `(vertex_idx, sig_id)`.
    pub(super) opened_peers: Vec<(usize, SigId)>,
    /// Locally bound value names shadowing opened peer values.
    pub(super) shadowed_values: BTreeSet<String>,
    /// Recorded `(target_peer_idx, access_degree)` runtime edges.
    pub(super) edges: Vec<(usize, RecAccessDegree)>,
}

impl RecDepWalker<'_> {
    /// Records an edge to `mp`'s root module if it names a `module rec` peer, plus functor argument paths.
    ///
    /// # Arguments
    /// * `mp` - [`ModPath`].
    /// * `deg` - Active [`RecAccessDegree`].
    pub(super) fn record_mod_path(&mut self, mp: &ModPath, deg: RecAccessDegree) {
        match mp {
            ModPath::Ident(u) => {
                if let Some(&(idx, _)) = self.peers.get(u.as_str()) {
                    self.edges.push((idx, deg));
                } else {
                    for &(idx, sid) in self.opened_peers.iter().rev() {
                        if let Ok(SemSig::Structure(b)) = self.arena.get_sig(sid)
                            && b.modules.contains_key(u.as_str())
                        {
                            self.edges.push((idx, deg));
                            break;
                        }
                    }
                }
            }
            ModPath::Dot(parent, _) => self.record_mod_path(parent, deg),
            ModPath::Apply(f, a) => {
                self.record_mod_path(f, deg);
                self.record_mod_path(a, deg);
            }
        }
    }

    /// Resolves an unqualified value name against lexically `open`ed peers when not locally shadowed.
    ///
    /// # Arguments
    /// * `vname` - Canonical value name.
    /// * `deg` - Active [`RecAccessDegree`].
    pub(super) fn record_unqualified_value(&mut self, vname: &str, deg: RecAccessDegree) {
        if self.shadowed_values.contains(vname) {
            return;
        }
        for &(idx, sid) in self.opened_peers.iter().rev() {
            if let Ok(SemSig::Structure(b)) = self.arena.get_sig(sid)
                && b.values.contains_key(vname)
            {
                self.edges.push((idx, deg));
                break;
            }
        }
    }

    /// Resolves a qualified or `open`ed class path against `module rec` peers.
    ///
    /// # Arguments
    /// * `qcls` - Qualified class identifier.
    /// * `deg` - Active [`RecAccessDegree`].
    pub(super) fn record_class_path(
        &mut self,
        qcls: &olang_syntax::ast::QualIdent<olang_types::compiler::LowerIdent>,
        deg: RecAccessDegree,
    ) {
        let cls_deg = deg.as_class_access();
        if let Some(mp) = &qcls.module_path {
            self.record_mod_path(mp, cls_deg);
            return;
        }
        for &(idx, sid) in self.opened_peers.iter().rev() {
            if let Ok(SemSig::Structure(b)) = self.arena.get_sig(sid)
                && b.classes.contains_key(qcls.name.as_str())
            {
                self.edges.push((idx, cls_deg));
                break;
            }
        }
    }

    /// Records a runtime dependency when a constructor expression refers to a generative `exception` of a peer.
    ///
    /// # Arguments
    /// * `qctor` - Qualified uppercase constructor identifier.
    /// * `deg` - Active [`RecAccessDegree`].
    pub(super) fn record_ctor_if_exception(
        &mut self,
        qctor: &olang_syntax::ast::QualIdent<olang_types::compiler::UpperIdent>,
        deg: RecAccessDegree,
    ) {
        if let Some(mp) = &qctor.module_path {
            let root = root_mod_name(mp);
            if let Some(&(idx, sid)) = self.peers.get(root) {
                let is_pure_adt_ctor = self.arena.get_sig(sid).is_ok_and(|s| {
                    matches!(s, SemSig::Structure(b) if b.ctors.get(qctor.name.as_str()).is_some_and(|c| c.owner_stamp != PrimTy::Exn.builtin_stamp()))
                });
                if !is_pure_adt_ctor {
                    self.edges.push((idx, deg));
                }
            }
            return;
        }
        for &(idx, sid) in self.opened_peers.iter().rev() {
            if let Ok(SemSig::Structure(b)) = self.arena.get_sig(sid)
                && b.ctors
                    .get(qctor.name.as_str())
                    .is_some_and(|c| c.owner_stamp == PrimTy::Exn.builtin_stamp())
            {
                self.edges.push((idx, deg));
                break;
            }
        }
    }

    /// Handles `open ModExpr`: pure peer paths extend `opened_peers` statically; dynamic expressions evaluate.
    ///
    /// # Arguments
    /// * `me_id` - Opened [`ModExprId`].
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    pub(super) fn collect_open_mod_expr(
        &mut self,
        me_id: ModExprId,
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        if let ModExpr::Path(ModPath::Ident(u)) = &self.ast.get(me_id)?.kind
            && let Some(&entry) = self.peers.get(u.as_str())
        {
            self.opened_peers.push(entry);
            return Ok(());
        }
        self.collect_mod_expr(me_id, deg)
    }

    /// Collects `module rec` peer references inside `ModExprId`.
    ///
    /// # Arguments
    /// * `id` - [`ModExprId`].
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    pub(super) fn collect_mod_expr(
        &mut self,
        id: ModExprId,
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        match &self.ast.get(id)?.kind {
            ModExpr::Path(mp) => self.record_mod_path(mp, deg),
            ModExpr::Functor { body, .. } => {
                self.collect_mod_expr(*body, deg.enter_delay())?;
            }
            ModExpr::Apply { functor, arg } => {
                self.collect_mod_expr(*functor, deg)?;
                if let Some(a) = arg {
                    self.collect_mod_expr(*a, deg)?;
                }
            }
            ModExpr::Constraint { expr, .. } => self.collect_mod_expr(*expr, deg)?,
            ModExpr::Unpack { expr, .. } => self.collect_expr(*expr, deg)?,
            ModExpr::Extension { .. } => {}
            ModExpr::Struct(items) => self.collect_struct_items(items, deg)?,
        }
        Ok(())
    }

    /// Collects `module rec` peer references across a structure item sequence, scoping `open` and local bindings.
    ///
    /// # Arguments
    /// * `items` - Slice of [`StructItemId`]s.
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    pub(super) fn collect_struct_items(
        &mut self,
        items: &[StructItemId],
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        let saved_opens = self.opened_peers.len();
        let saved_shadows = self.shadowed_values.clone();
        for &it in items {
            match &self.ast.get(it)?.kind {
                StructItem::Eval(e) => self.collect_expr(*e, deg)?,
                StructItem::Value {
                    rec_flag, bindings, ..
                } => {
                    if *rec_flag == olang_syntax::ast::RecFlag::Recursive {
                        for b in bindings {
                            record_pat_shadows(self.ast, b.pat, &mut self.shadowed_values)?;
                        }
                    }
                    for b in bindings {
                        let b_deg = if b.params.is_empty() {
                            deg
                        } else {
                            deg.enter_delay()
                        };
                        self.collect_expr(b.expr, b_deg)?;
                    }
                    if *rec_flag == olang_syntax::ast::RecFlag::NonRecursive {
                        for b in bindings {
                            record_pat_shadows(self.ast, b.pat, &mut self.shadowed_values)?;
                        }
                    }
                }
                StructItem::Module(mb) => {
                    let m_deg = if mb.params.is_empty() {
                        deg
                    } else {
                        deg.enter_delay()
                    };
                    self.collect_mod_expr(mb.expr, m_deg)?;
                }
                StructItem::RecModule(rbs) => {
                    for rb in rbs {
                        self.collect_mod_expr(rb.expr, deg)?;
                    }
                }
                StructItem::Include(me) => self.collect_mod_expr(*me, deg)?,
                StructItem::Open { expr: me, .. } => self.collect_open_mod_expr(*me, deg)?,
                StructItem::Class(cdecls) => {
                    for cd in cdecls {
                        self.collect_class_decl(cd, deg)?;
                    }
                }
                StructItem::External(_)
                | StructItem::Type { .. }
                | StructItem::TypeExt(_)
                | StructItem::Exception(_)
                | StructItem::ModuleType { .. }
                | StructItem::ClassType(_)
                | StructItem::FloatingAttr(_)
                | StructItem::Extension { .. } => {}
            }
        }
        self.opened_peers.truncate(saved_opens);
        self.shadowed_values = saved_shadows;
        Ok(())
    }

    /// Collects `module rec` peer references inside a [`ClassDecl`].
    ///
    /// # Arguments
    /// * `cd` - [`ClassDecl`].
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    pub(super) fn collect_class_decl(
        &mut self,
        cd: &ClassDecl,
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        let body_deg = if cd.term_params.is_empty() {
            deg
        } else {
            deg.enter_delay()
        };
        self.collect_class_expr(cd.body, body_deg)
    }

    /// Collects `module rec` peer references inside a [`ClassExprId`].
    ///
    /// # Arguments
    /// * `ce_id` - [`ClassExprId`].
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    pub(super) fn collect_class_expr(
        &mut self,
        ce_id: ClassExprId,
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        match &self.ast.get(ce_id)?.kind {
            ClassExpr::Path { path, .. } => self.record_class_path(path, deg),
            ClassExpr::Structure(obody) => self.collect_immediate_obj(obody, deg)?,
            ClassExpr::Fun { body, .. } => self.collect_class_expr(*body, deg.enter_delay())?,
            ClassExpr::Apply { class_expr, args } => {
                self.collect_class_expr(*class_expr, deg)?;
                for a in args {
                    self.collect_expr(a.expr, deg)?;
                }
            }
            ClassExpr::Let { bindings, body, .. } => {
                for b in bindings {
                    let b_deg = if b.params.is_empty() {
                        deg
                    } else {
                        deg.enter_delay()
                    };
                    self.collect_expr(b.expr, b_deg)?;
                }
                self.collect_class_expr(*body, deg)?;
            }
            ClassExpr::Constraint { class_expr, .. } => {
                self.collect_class_expr(*class_expr, deg)?;
            }
            ClassExpr::Extension { .. } => {}
        }
        Ok(())
    }

    /// Collects `module rec` peer references inside `fun params -> body` under delayed access.
    ///
    /// # Arguments
    /// * `params` - Formal [`FuncParam`] slice.
    /// * `body` - Body [`olang_types::compiler::ExprId`].
    /// * `deg` - Enclosing [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    pub(super) fn collect_fun_expr(
        &mut self,
        params: &[FuncParam],
        body: olang_types::compiler::ExprId,
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        let saved = self.shadowed_values.clone();
        for fp in params {
            if let FuncParam::Val { pat, default, .. } = fp {
                if let Some(def_e) = default {
                    self.collect_expr(*def_e, deg.enter_delay())?;
                }
                record_pat_shadows(self.ast, *pat, &mut self.shadowed_values)?;
            }
        }
        let res = self.collect_expr(body, deg.enter_delay());
        self.shadowed_values = saved;
        res
    }

    /// Collects `module rec` peer references inside `let [rec] bindings in body`.
    ///
    /// # Arguments
    /// * `rec_flag` - Recursive binding flag.
    /// * `bindings` - Surface `let` binding slice.
    /// * `body` - Body [`olang_types::compiler::ExprId`].
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    pub(super) fn collect_let_expr(
        &mut self,
        rec_flag: olang_syntax::ast::RecFlag,
        bindings: &[olang_syntax::ast::LetBinding],
        body: olang_types::compiler::ExprId,
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        let saved = self.shadowed_values.clone();
        if rec_flag == olang_syntax::ast::RecFlag::Recursive {
            for b in bindings {
                record_pat_shadows(self.ast, b.pat, &mut self.shadowed_values)?;
            }
        }
        for b in bindings {
            let b_deg = if b.params.is_empty() {
                deg
            } else {
                deg.enter_delay()
            };
            self.collect_expr(b.expr, b_deg)?;
        }
        if rec_flag == olang_syntax::ast::RecFlag::NonRecursive {
            for b in bindings {
                record_pat_shadows(self.ast, b.pat, &mut self.shadowed_values)?;
            }
        }
        let res = self.collect_expr(body, deg);
        self.shadowed_values = saved;
        res
    }

    /// Collects `module rec` peer references inside `ExprId`.
    ///
    /// # Arguments
    /// * `id` - [`olang_types::compiler::ExprId`].
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
    pub(super) fn collect_expr(
        &mut self,
        id: olang_types::compiler::ExprId,
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        let kind = &self.ast.get(id)?.kind;
        match kind {
            Expr::Function(olang_syntax::ast::FunctionExpr::Fun { params, body, .. }) => {
                self.collect_fun_expr(params, *body, deg)
            }
            Expr::Lazy(body) => self.collect_expr(*body, deg.enter_delay()),
            Expr::Function(olang_syntax::ast::FunctionExpr::Cases(arms)) => {
                self.collect_match_arms(arms, deg.enter_delay())
            }
            Expr::Ident(qv) => {
                if let Some(mp) = &qv.module_path {
                    self.record_mod_path(mp, deg);
                } else {
                    self.record_unqualified_value(&value_name_key(&qv.name), deg);
                }
                Ok(())
            }
            Expr::NewInstance(qcls) => {
                self.record_class_path(qcls, deg);
                Ok(())
            }
            Expr::Apply { func, args } => {
                self.collect_expr(*func, deg)?;
                args.iter().try_for_each(|a| self.collect_expr(a.expr, deg))
            }
            Expr::Let {
                rec_flag,
                bindings,
                body,
            } => self.collect_let_expr(*rec_flag, bindings, *body, deg),
            Expr::LetOp {
                first, ands, body, ..
            } => self.collect_let_op((first, ands, *body), deg),
            Expr::LetLocalItem { item, body } => {
                let saved_opens = self.opened_peers.len();
                self.collect_local_item(item, deg)?;
                let res = self.collect_expr(*body, deg);
                self.opened_peers.truncate(saved_opens);
                res
            }
            Expr::Sequence { first, second }
            | Expr::SetField {
                base: first,
                value: second,
                ..
            }
            | Expr::While {
                cond: first,
                body: second,
            } => {
                self.collect_expr(*first, deg)?;
                self.collect_expr(*second, deg)
            }
            Expr::IfThenElse {
                cond,
                then_br,
                else_br,
            } => {
                self.collect_expr(*cond, deg)?;
                self.collect_expr(*then_br, deg)?;
                else_br.map_or(Ok(()), |eb| self.collect_expr(eb, deg))
            }
            Expr::Match { .. }
            | Expr::Try { .. }
            | Expr::Tuple(_)
            | Expr::Construct { .. }
            | Expr::PolyVariant { .. }
            | Expr::Field { .. }
            | Expr::AtomicLoc { .. }
            | Expr::Constraint { .. }
            | Expr::Coerce { .. }
            | Expr::SendMethod { .. }
            | Expr::SetInstVar { .. }
            | Expr::Assert(_)
            | Expr::Attributed { .. }
            | Expr::Record { .. }
            | Expr::Index { .. }
            | Expr::Array { .. }
            | Expr::For { .. }
            | Expr::CloneObject(_)
            | Expr::ImmediateObject(_)
            | Expr::PackModule { .. }
            | Expr::Constant(_)
            | Expr::Extension { .. } => self.collect_aggregate_expr(kind, deg),
        }
    }

    /// Collects `module rec` peer references inside aggregate, loop, constructor, and OO expressions.
    ///
    /// # Arguments
    /// * `kind` - Surface [`Expr`] node.
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    pub(super) fn collect_aggregate_expr(
        &mut self,
        kind: &Expr,
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        match kind {
            Expr::Match { scrutinee, arms }
            | Expr::Try {
                body: scrutinee,
                arms,
            } => {
                self.collect_expr(*scrutinee, deg)?;
                self.collect_match_arms(arms, deg)
            }
            Expr::Tuple(items) => items
                .iter()
                .try_for_each(|(_, e)| self.collect_expr(*e, deg)),
            Expr::Construct { ctor, arg } => {
                match ctor {
                    ConstructorHead::Cons(hd, tl) => {
                        self.collect_expr(*hd, deg)?;
                        self.collect_expr(*tl, deg)?;
                    }
                    ConstructorHead::Named(qctor) => self.record_ctor_if_exception(qctor, deg),
                    ConstructorHead::Nil => {}
                }
                arg.map_or(Ok(()), |a| self.collect_expr(a, deg))
            }
            Expr::PolyVariant { arg: Some(a), .. }
            | Expr::Field { base: a, .. }
            | Expr::AtomicLoc { base: a, .. }
            | Expr::Constraint { expr: a, .. }
            | Expr::Coerce { expr: a, .. }
            | Expr::SendMethod { recv: a, .. }
            | Expr::SetInstVar { value: a, .. }
            | Expr::Assert(a)
            | Expr::Attributed { expr: a, .. } => self.collect_expr(*a, deg),
            Expr::Record { base, fields } => {
                if let Some(b) = base {
                    self.collect_expr(*b, deg)?;
                }
                for rf in fields {
                    if let Some(v) = rf.value {
                        self.collect_expr(v, deg)?;
                    } else if rf.field.module_path.is_none() {
                        self.record_unqualified_value(rf.field.name.as_str(), deg);
                    }
                }
                Ok(())
            }
            Expr::Index {
                op_module_path,
                base,
                indices,
                assign,
                ..
            } => {
                if let Some(mp) = op_module_path {
                    self.record_mod_path(mp, deg);
                }
                self.collect_expr(*base, deg)?;
                for &i in indices {
                    self.collect_expr(i, deg)?;
                }
                assign.map_or(Ok(()), |a| self.collect_expr(a, deg))
            }
            Expr::Array { elems, .. } => elems.iter().try_for_each(|e| self.collect_expr(*e, deg)),
            Expr::For {
                var,
                start,
                finish,
                body,
                ..
            } => self.collect_for_expr(var.as_ref(), (*start, *finish, *body), deg),
            Expr::CloneObject(updates) => updates
                .iter()
                .try_for_each(|(_, ue)| self.collect_expr(*ue, deg)),
            Expr::ImmediateObject(obody) => self.collect_immediate_obj(obody, deg),
            Expr::PackModule { expr, .. } => self.collect_mod_expr(*expr, deg),
            Expr::Constant(_)
            | Expr::PolyVariant { arg: None, .. }
            | Expr::NewInstance(_)
            | Expr::Extension { .. }
            | Expr::Function(_)
            | Expr::Lazy(_)
            | Expr::Ident(_)
            | Expr::Apply { .. }
            | Expr::Let { .. }
            | Expr::LetOp { .. }
            | Expr::LetLocalItem { .. }
            | Expr::Sequence { .. }
            | Expr::SetField { .. }
            | Expr::While { .. }
            | Expr::IfThenElse { .. } => Ok(()),
        }
    }

    /// Collects `module rec` peer references across a `for var = start to/downto finish do body done` loop.
    ///
    /// # Arguments
    /// * `var` - Optional loop binder identifier.
    /// * `bounds_and_body` - Triple `(start_expr, finish_expr, body_expr)`.
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    pub(super) fn collect_for_expr(
        &mut self,
        var: Option<&olang_types::compiler::LowerIdent>,
        bounds_and_body: (
            olang_types::compiler::ExprId,
            olang_types::compiler::ExprId,
            olang_types::compiler::ExprId,
        ),
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        let (start, finish, body) = bounds_and_body;
        self.collect_expr(start, deg)?;
        self.collect_expr(finish, deg)?;
        let saved = self.shadowed_values.clone();
        if let Some(v) = var {
            self.shadowed_values.insert(v.as_str().to_owned());
        }
        let res = self.collect_expr(body, deg);
        self.shadowed_values = saved;
        res
    }

    /// Collects `module rec` peer references inside a `let* ... and+ ... in ...` expression.
    ///
    /// # Arguments
    /// * `let_op` - `(first, ands, body)` components.
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    pub(super) fn collect_let_op(
        &mut self,
        let_op: (
            &olang_syntax::ast::LetOpBinding,
            &[(String, olang_syntax::ast::LetOpBinding)],
            olang_types::compiler::ExprId,
        ),
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        let (first, ands, body) = let_op;
        let saved = self.shadowed_values.clone();
        let f_deg = if first.params.is_empty() {
            deg
        } else {
            deg.enter_delay()
        };
        self.collect_expr(first.expr, f_deg)?;
        for (_, ab) in ands {
            let a_deg = if ab.params.is_empty() {
                deg
            } else {
                deg.enter_delay()
            };
            self.collect_expr(ab.expr, a_deg)?;
        }
        record_pat_shadows(self.ast, first.pat, &mut self.shadowed_values)?;
        for (_, ab) in ands {
            record_pat_shadows(self.ast, ab.pat, &mut self.shadowed_values)?;
        }
        let res = self.collect_expr(body, deg);
        self.shadowed_values = saved;
        res
    }

    /// Collects `module rec` peer references inside match/try/cases arms.
    ///
    /// # Arguments
    /// * `arms` - Slice of [`olang_syntax::ast::MatchArm`]s.
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    pub(super) fn collect_match_arms(
        &mut self,
        arms: &[olang_syntax::ast::MatchArm],
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        for arm in arms {
            let saved = self.shadowed_values.clone();
            record_pat_shadows(self.ast, arm.pat, &mut self.shadowed_values)?;
            if let Some(g) = arm.guard {
                self.collect_expr(g, deg)?;
            }
            if let olang_syntax::ast::MatchRhs::Expr(e) = arm.rhs {
                self.collect_expr(e, deg)?;
            }
            self.shadowed_values = saved;
        }
        Ok(())
    }

    /// Collects `module rec` peer references inside a local `let module` / `let open` / `let class` item.
    ///
    /// # Arguments
    /// * `item` - [`LocalDeclItem`].
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    pub(super) fn collect_local_item(
        &mut self,
        item: &LocalDeclItem,
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        match item {
            LocalDeclItem::Module(mb) => {
                let m_deg = if mb.params.is_empty() {
                    deg
                } else {
                    deg.enter_delay()
                };
                self.collect_mod_expr(mb.expr, m_deg)
            }
            LocalDeclItem::Open { expr, .. } => self.collect_open_mod_expr(*expr, deg),
            LocalDeclItem::Class(cdecls) => {
                for cd in cdecls {
                    self.collect_class_decl(cd, deg)?;
                }
                Ok(())
            }
            LocalDeclItem::Type { .. }
            | LocalDeclItem::ModuleType { .. }
            | LocalDeclItem::ClassType(_)
            | LocalDeclItem::Exception(_) => Ok(()),
        }
    }

    /// Collects `module rec` peer references inside an immediate `object ... end` body.
    ///
    /// # Arguments
    /// * `obody` - [`olang_syntax::ast::ObjectBody`].
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    pub(super) fn collect_immediate_obj(
        &mut self,
        obody: &olang_syntax::ast::ObjectBody,
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        let saved = self.shadowed_values.clone();
        if let Some(sp) = obody.self_pat {
            record_pat_shadows(self.ast, sp, &mut self.shadowed_values)?;
        }
        for f in &obody.fields {
            self.collect_class_field(f, deg)?;
        }
        self.shadowed_values = saved;
        Ok(())
    }

    /// Collects `module rec` peer references inside a single [`ClassField`].
    ///
    /// # Arguments
    /// * `field` - [`ClassField`].
    /// * `deg` - Active [`RecAccessDegree`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    pub(super) fn collect_class_field(
        &mut self,
        field: &ClassField,
        deg: RecAccessDegree,
    ) -> OlangResult<()> {
        match field {
            ClassField::Inherit { class_expr, .. } => {
                self.collect_class_expr(*class_expr, deg.as_class_access())?;
            }
            ClassField::Val { init: Some(e), .. } | ClassField::Initializer(e) => {
                self.collect_expr(*e, deg)?;
            }
            ClassField::Method { body: Some(e), .. } => {
                self.collect_expr(*e, deg.enter_delay())?;
            }
            ClassField::Attributed { field: sub, .. } => {
                self.collect_class_field(sub, deg)?;
            }
            ClassField::Val { init: None, .. }
            | ClassField::Method { body: None, .. }
            | ClassField::Constraint(..)
            | ClassField::FloatingAttr(_)
            | ClassField::Extension { .. } => {}
        }
        Ok(())
    }
}

/// Records all value variable names bound inside `pat_id` into `shadows`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Root [`olang_types::compiler::PatId`].
/// * `shadows` - Mutable set of shadowed value names.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
pub(super) fn record_pat_shadows(
    ast: &AstArena,
    pat_id: olang_types::compiler::PatId,
    shadows: &mut BTreeSet<String>,
) -> OlangResult<()> {
    use olang_syntax::ast::Pattern;
    match &ast.get(pat_id)?.kind {
        Pattern::Var(vname) => {
            shadows.insert(value_name_key(vname));
        }
        Pattern::Alias { pat, alias } => {
            shadows.insert(alias.as_str().to_owned());
            record_pat_shadows(ast, *pat, shadows)?;
        }
        Pattern::Tuple { items, .. } => {
            for (_, p) in items {
                record_pat_shadows(ast, *p, shadows)?;
            }
        }
        Pattern::Construct { ctor, arg, .. } => {
            if let ConstructorHead::Cons(hd, tl) = ctor {
                record_pat_shadows(ast, *hd, shadows)?;
                record_pat_shadows(ast, *tl, shadows)?;
            }
            if let Some(a) = arg {
                record_pat_shadows(ast, *a, shadows)?;
            }
        }
        Pattern::PolyVariant { arg: Some(a), .. }
        | Pattern::Constraint { pat: a, .. }
        | Pattern::Attributed { pat: a, .. }
        | Pattern::Lazy(a)
        | Pattern::Exception(a)
        | Pattern::Open { pat: a, .. } => record_pat_shadows(ast, *a, shadows)?,
        Pattern::Record { fields, .. } => {
            for rf in fields {
                if let Some(sub) = rf.pat {
                    record_pat_shadows(ast, sub, shadows)?;
                } else {
                    shadows.insert(rf.field.name.as_str().to_owned());
                }
            }
        }
        Pattern::Array { elems, .. } => {
            for e in elems {
                record_pat_shadows(ast, *e, shadows)?;
            }
        }
        Pattern::Or { left, right }
        | Pattern::Effect {
            eff_pat: left,
            cont_pat: right,
        } => {
            record_pat_shadows(ast, *left, shadows)?;
            record_pat_shadows(ast, *right, shadows)?;
        }
        Pattern::Any
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::PolyVariant { arg: None, .. }
        | Pattern::TypeDispatch(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Extension { .. } => {}
    }
    Ok(())
}

/// Extracts the leading root uppercase identifier of a [`ModPath`].
///
/// # Arguments
/// * `mp` - [`ModPath`].
///
/// # Returns
/// Root module name `&str`.
pub(super) fn root_mod_name(mp: &ModPath) -> &str {
    match mp {
        ModPath::Ident(u) => u.as_str(),
        ModPath::Dot(p, _) | ModPath::Apply(p, _) => root_mod_name(p),
    }
}
