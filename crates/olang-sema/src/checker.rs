// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Core OCaml 5.5.2 `TypeChecker` for declarations, patterns, and expressions.
//!
//! Coordinates `resolve`, `unify`, `gadts`, `rows`, `classes`, `ocaml55_typing`, `modules`, and
//! `patterns` to decorate every expression with its inferred [`TypeId`] and emit exhaustiveness
//! and redundancy diagnostics.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::{OlangError, OlangResult};
use olang_syntax::{
    ast::{
        AstArena, CallArg, ClosedFlag, Constant, ConstructorArgs, ConstructorDecl, ConstructorHead,
        ExceptionDecl, ExceptionDeclKind, Expr, ExternalDecl, FuncParam, FunctionExpr, LetBinding,
        LetOpBinding, LetTypeConstraint, MatchArm, MatchRhs, MutableFlag, ObjectTypeField,
        PackageType, ParamLabel, Pattern, PolyVariantField, PolyVariantKind, PresenceFlag,
        PrivateFlag, QualIdent, RecFlag, RecordExprField, RecordPatField, TypeDecl, TypeDeclKind,
        TypeExpr, TypeExtension, ValueName,
    },
    lexer::IntSuffix,
    source_map::SourceMap,
};
use olang_types::{
    compiler::{
        ExprId, LabelIdent, LowerIdent, PatId, StampId, SymbolId, TypeExprId, TypeLevel, TypeVarId,
    },
    modes::DiagnosticKind,
    span::SourceSpan,
};

use crate::{
    classes::{check_immediate_object, check_new_instance, check_subtype},
    gadts::{
        bind_locally_abstract_types, check_no_scope_escape, instantiate_ctor_expr,
        instantiate_ctor_pat, unify_ctor_pattern_head, verify_refutation_clause,
    },
    modules::{check_mod_expr, check_mod_type},
    ocaml55_typing::{
        check_array_expr, check_atomic_loc_expr, check_effect_arm_pattern, check_let_local_item,
        check_poly_argument, check_tuple_pattern, expected_head_is_iarray,
        extract_atomic_field_flag, has_attr_named,
    },
    patterns::analyze_match_arms,
    resolve::{LexicalEnv, Namespace, SymbolTable, arr, arr2, value_name_key},
    rows::{PolyTagHashTable, expand_poly_type_dispatch},
    types::{
        AtomicFieldFlag, CtorInfo, CtorPayload, FieldInfo, GadtFlag, ObjMethodEntry, ObjRowState,
        PolyRowState, PolyTagSpec, PrimTy, SemSig, SemTypeKind, SkolemInfo, Ty, TypeArena,
        TypeDeclInfo, TypeId, TypeScheme, UnboxedFlag, builtin_stamps,
    },
    unify::{UnifyMode, classify_expansiveness, generalize, labels_equal, span_to_site, unify},
};

/// Non-fatal compiler warning or diagnostic emitted during semantic analysis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SemaDiagnostic {
    /// Logical source file path.
    pub file: std::path::PathBuf,
    /// 1-based logical line number.
    pub line: usize,
    /// 1-based UTF-8 column number.
    pub column: usize,
    /// Diagnostic severity (`Warning` or `Error`).
    pub kind: DiagnosticKind,
    /// Human-readable diagnostic text.
    pub message: String,
}

impl SemaDiagnostic {
    /// Formats this diagnostic as `<file>:<line>:<col>: warning|error: <message>` for `olang-fc1`.
    ///
    /// # Returns
    /// Single-line canonical diagnostic string.
    #[must_use]
    pub fn format_line(&self) -> String {
        let sev = match self.kind {
            DiagnosticKind::Error => "error",
            DiagnosticKind::Warning => "warning",
        };
        format!(
            "{}:{}:{}: {sev}: {}",
            self.file.display(),
            self.line,
            self.column,
            self.message
        )
    }
}

/// Bindings and existential skolems introduced while checking a [`Pattern`].
#[derive(Clone, Debug, Default)]
pub struct PatBindings {
    /// Bound value identifiers `(name -> (TypeId, SymbolId))`.
    pub vars: BTreeMap<String, (TypeId, SymbolId)>,
    /// Existential skolems minted inside GADT constructor patterns.
    pub existentials: Vec<SkolemInfo>,
}

/// Decrements a [`TypeLevel`] by `1` (saturating at `0`).
///
/// # Arguments
/// * `lvl` - Current [`TypeLevel`].
///
/// # Returns
/// Parent [`TypeLevel`].
#[must_use]
pub const fn prev_level(lvl: TypeLevel) -> TypeLevel {
    TypeLevel::new(lvl.raw().saturating_sub(1))
}

/// Stateful OCaml 5.5.2 typechecker operating over a parsed [`AstArena`].
pub struct TypeChecker<'a> {
    /// Read-only surface [`AstArena`].
    pub ast: &'a AstArena,
    /// `#line`-aware [`SourceMap`].
    pub source_map: &'a SourceMap,
    /// Mutable semantic [`TypeArena`].
    pub arena: &'a mut TypeArena,
    /// Multi-namespace [`LexicalEnv`].
    pub env: &'a mut LexicalEnv,
    /// Symbol `DEF`/`REF` recorder.
    pub symbols: &'a mut SymbolTable,
    /// 31-bit polymorphic variant tag hash collision table.
    pub poly_hashes: PolyTagHashTable,
    /// Active Hindley-Milner [`TypeLevel`].
    pub level: TypeLevel,
    /// Active lexical/branch scope depth for GADT & local-type escape checks.
    pub scope_depth: u32,
    /// Surface `'a` -> [`TypeId`] table scoped to the current declaration/annotation.
    pub type_var_env: BTreeMap<String, TypeId>,
    /// Active enclosing object `self` [`TypeId`] (for `{< ... >}` functional cloning).
    pub active_self_ty: Option<TypeId>,
    /// Decorated inferred [`TypeId`] per [`ExprId`].
    pub expr_types: BTreeMap<ExprId, TypeId>,
    /// Accumulated non-fatal warnings (`not exhaustive`, `unused` arm).
    pub warnings: Vec<SemaDiagnostic>,
}

impl<'a> TypeChecker<'a> {
    /// Creates a new [`TypeChecker`] over `ast`, `source_map`, `arena`, `env`, and `symbols`.
    ///
    /// # Arguments
    /// * `ast` - Surface [`AstArena`].
    /// * `source_map` - [`SourceMap`].
    /// * `arena` - Mutable [`TypeArena`].
    /// * `env` - Initialized [`LexicalEnv`].
    /// * `symbols` - Mutable [`SymbolTable`].
    ///
    /// # Returns
    /// Initialized [`TypeChecker`].
    pub const fn new(
        ast: &'a AstArena,
        source_map: &'a SourceMap,
        arena: &'a mut TypeArena,
        env: &'a mut LexicalEnv,
        symbols: &'a mut SymbolTable,
    ) -> Self {
        Self {
            ast,
            source_map,
            arena,
            env,
            symbols,
            poly_hashes: PolyTagHashTable::new(),
            level: TypeLevel::ROOT,
            scope_depth: 0,
            type_var_env: BTreeMap::new(),
            active_self_ty: None,
            expr_types: BTreeMap::new(),
            warnings: Vec::new(),
        }
    }

    /// Lowers a surface [`TypeExprId`] into a semantic [`TypeId`].
    ///
    /// # Arguments
    /// * `id` - Surface [`TypeExprId`].
    ///
    /// # Returns
    /// Lowered [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on unbound type constructors, arity mismatches, or hash collisions.
    pub fn lower_type_expr(&mut self, id: TypeExprId) -> OlangResult<TypeId> {
        let node = self.ast.get(id)?.clone();
        match node.kind {
            TypeExpr::Any => Ok(self.arena.fresh_var(self.level).1),
            TypeExpr::Var(name) => {
                if let Some(&existing) = self.type_var_env.get(&name) {
                    return Ok(existing);
                }
                let (_, fresh) = self.arena.fresh_var(self.level);
                self.type_var_env.insert(name, fresh);
                Ok(fresh)
            }
            TypeExpr::Tuple(items) => {
                let mut out = Vec::with_capacity(items.len());
                for (lbl, sub) in items {
                    out.push((lbl, self.lower_type_expr(sub)?));
                }
                Ok(self.arena.alloc(Ty::Tuple(out)))
            }
            TypeExpr::Arrow {
                label,
                domain,
                codomain,
            } => {
                let dom_ty = self.lower_type_expr(domain)?;
                let cod_ty = self.lower_type_expr(codomain)?;
                let final_dom = if let ParamLabel::Optional(_) = &label {
                    self.arena.alloc(Ty::Constr {
                        stamp: builtin_stamps::OPTION,
                        display_name: String::from("option"),
                        args: vec![dom_ty],
                    })
                } else {
                    dom_ty
                };
                Ok(self.arena.alloc(Ty::Arrow {
                    label,
                    domain: final_dom,
                    codomain: cod_ty,
                }))
            }
            TypeExpr::ModArrow { name, sig_ty, body } => {
                let sig_id = check_mod_type(self, sig_ty)?;
                let p_stamp = self.arena.fresh_stamp();
                self.env.push_scope();
                self.env.insert_module(name.as_str(), p_stamp, sig_id, None);
                let cod_ty = self.lower_type_expr(body)?;
                self.env.pop_scope();
                Ok(self.arena.alloc(Ty::ModArrow {
                    param_name: Some(name),
                    param_stamp: p_stamp,
                    sig_id,
                    codomain: cod_ty,
                }))
            }
            TypeExpr::Constr { args, path } => self.lower_type_constr(&args, &path, node.span),
            TypeExpr::Object { fields, open_row } => {
                self.lower_object_type(&fields, open_row, node.span)
            }
            TypeExpr::ClassPath { args, path } => {
                self.lower_class_path_type(&args, &path, node.span)
            }
            TypeExpr::Alias { ty, alias } => {
                let placeholder = self.type_var_env.get(&alias).copied().unwrap_or_else(|| {
                    let (_, v) = self.arena.fresh_var(self.level);
                    self.type_var_env.insert(alias.clone(), v);
                    v
                });
                let lowered = self.lower_type_expr(ty)?;
                let site = span_to_site(self.source_map, node.span);
                unify(self.arena, lowered, placeholder, UnifyMode::Standard, &site)?;
                Ok(lowered)
            }
            TypeExpr::Poly { vars, body } => self.lower_poly_type(&vars, body),
            TypeExpr::PolyVariant {
                kind,
                fields,
                gt_tags,
            } => self.lower_poly_variant_type(kind, &fields, &gt_tags, node.span),
            TypeExpr::Package(pkg) => self.lower_package_type(&pkg, node.span),
        }
    }

    /// Lowers a `#cls` class-row abbreviation [`TypeExpr::ClassPath`].
    ///
    /// # Arguments
    /// * `args` - Applied [`TypeExprId`] slice.
    /// * `path` - Qualified class-type path.
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// Open [`Ty::Object`] [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if the class type is unbound.
    fn lower_class_path_type(
        &mut self,
        args: &[TypeExprId],
        path: &QualIdent<LowerIdent>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let cls =
            self.env
                .resolve_class(self.arena, path, true, self.source_map, span, self.symbols)?;
        let mut subst = BTreeMap::new();
        for (&pv, &aid) in cls.type_params.iter().zip(args.iter()) {
            subst.insert(pv, self.lower_type_expr(aid)?);
        }
        let mut pm = BTreeMap::new();
        let mut om = BTreeMap::new();
        let mut entries = BTreeMap::new();
        for (k, &mt) in &cls.public_methods {
            let inst_mty = self.arena.substitute_vars(mt, &subst, &mut pm, &mut om)?;
            entries.insert(
                k.clone(),
                ObjMethodEntry {
                    ty: inst_mty,
                    visibility: PrivateFlag::Public,
                },
            );
        }
        Ok(self
            .arena
            .alloc_obj_row(ObjRowState {
                methods: entries,
                open_flag: ClosedFlag::Open,
                link: None,
                level: self.level,
            })
            .1)
    }

    /// Lowers a `TypeExpr::Constr` node (`int`, `a`, `'a list`, `F(A).t`).
    ///
    /// # Arguments
    /// * `args` - Prefix [`TypeExprId`] slice.
    /// * `path` - Qualified type name.
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// Semantic [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if unbound or arity mismatches.
    fn lower_type_constr(
        &mut self,
        args: &[TypeExprId],
        path: &QualIdent<LowerIdent>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        if path.module_path.is_none()
            && args.is_empty()
            && let Some(rigid) = self.env.lookup_rigid_type(path.name.as_str())
        {
            return Ok(rigid);
        }
        let mut lowered_args = Vec::with_capacity(args.len());
        for &a in args {
            lowered_args.push(self.lower_type_expr(a)?);
        }
        let (stamp, raw_disp) =
            self.env
                .resolve_type_stamp(self.arena, path, self.source_map, span, self.symbols)?;
        let disp = match &path.module_path {
            Some(mp) => {
                let mp_str = crate::resolve::format_mod_path(mp);
                let qualified = format!("{mp_str}.{}", path.name.as_str());
                if !raw_disp.contains('.') || qualified.ends_with(&format!(".{raw_disp}")) {
                    qualified
                } else {
                    raw_disp
                }
            }
            None => raw_disp,
        };
        if lowered_args.is_empty() {
            for p in [
                PrimTy::Unit,
                PrimTy::Bool,
                PrimTy::Char,
                PrimTy::Int,
                PrimTy::Int32,
                PrimTy::Int64,
                PrimTy::Nativeint,
                PrimTy::Float,
                PrimTy::String,
                PrimTy::Bytes,
                PrimTy::Exn,
            ] {
                if stamp == p.builtin_stamp() {
                    return Ok(self.arena.alloc(Ty::Prim(p)));
                }
            }
        }
        Ok(self.arena.alloc(Ty::Constr {
            stamp,
            display_name: disp,
            args: lowered_args,
        }))
    }

    /// Lowers an `< m : t; .. >` structural object type.
    ///
    /// # Arguments
    /// * `fields` - [`ObjectTypeField`] slice.
    /// * `open_row` - [`ClosedFlag`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// Object [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid inherited object types.
    fn lower_object_type(
        &mut self,
        fields: &[ObjectTypeField],
        open_row: ClosedFlag,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let _ = span;
        let mut methods = BTreeMap::new();
        for f in fields {
            match f {
                ObjectTypeField::Method { name, ty } => {
                    let mty = self.lower_type_expr(*ty)?;
                    methods.insert(
                        name.as_str().to_owned(),
                        ObjMethodEntry {
                            ty: mty,
                            visibility: PrivateFlag::Public,
                        },
                    );
                }
                ObjectTypeField::Inherit(inh_id) => {
                    let ity = self.lower_type_expr(*inh_id)?;
                    let root = self.arena.repr(ity)?;
                    if let Ty::Object(oid) = self.arena.get(root)?.clone() {
                        let (_, row) = self.arena.repr_obj_row(oid)?;
                        methods.extend(row.methods.clone());
                    }
                }
            }
        }
        Ok(self
            .arena
            .alloc_obj_row(ObjRowState {
                methods,
                open_flag: open_row,
                link: None,
                level: self.level,
            })
            .1)
    }

    /// Lowers an explicit universal `'a 'b. body` [`TypeExpr::Poly`] into [`Ty::Poly`].
    ///
    /// # Arguments
    /// * `vars` - Quantified variable names.
    /// * `body` - Body [`TypeExprId`].
    ///
    /// # Returns
    /// [`Ty::Poly`] [`TypeId`].
    ///
    /// Lowers a `'a 'b. body` universal [`TypeScheme`].
    ///
    /// # Arguments
    /// * `vars` - Quantified variable names.
    /// * `body` - Body [`TypeExprId`].
    ///
    /// # Returns
    /// Lowered [`TypeScheme`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid body type expressions.
    fn lower_poly_scheme(&mut self, vars: &[String], body: TypeExprId) -> OlangResult<TypeScheme> {
        let mut saved = Vec::new();
        let mut qvars = Vec::with_capacity(vars.len());
        for vname in vars {
            let (vid, vty) = self.arena.fresh_var(self.level.next_nested());
            let prev = self.type_var_env.insert(vname.clone(), vty);
            saved.push((vname.clone(), prev));
            qvars.push(vid);
        }
        let body_ty = self.lower_type_expr(body)?;
        for (vname, prev_opt) in saved {
            if let Some(prev) = prev_opt {
                self.type_var_env.insert(vname, prev);
            } else {
                self.type_var_env.remove(&vname);
            }
        }
        Ok(TypeScheme {
            vars: qvars,
            body: body_ty,
        })
    }

    /// Lowers a `'a 'b. body` universal polytype [`Ty::Poly`].
    ///
    /// # Arguments
    /// * `vars` - Quantified variable names.
    /// * `body` - Body [`TypeExprId`].
    ///
    /// # Returns
    /// Allocated [`Ty::Poly`] [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid body type expressions.
    fn lower_poly_type(&mut self, vars: &[String], body: TypeExprId) -> OlangResult<TypeId> {
        let scheme = self.lower_poly_scheme(vars, body)?;
        Ok(self.arena.alloc(Ty::Poly(scheme)))
    }

    /// Lowers a `[ ... ]` / `[> ... ]` / `[< ... ]` polymorphic variant type.
    ///
    /// # Arguments
    /// * `kind` - [`PolyVariantKind`].
    /// * `fields` - [`PolyVariantField`] slice.
    /// * `gt_tags` - Required lower-bound tags.
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// [`Ty::PolyVariant`] [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on 31-bit tag hash collision or bad inherited row.
    fn lower_poly_variant_type(
        &mut self,
        kind: PolyVariantKind,
        fields: &[PolyVariantField],
        gt_tags: &[olang_types::compiler::PolyVarName],
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let mut tags = BTreeMap::new();
        for f in fields {
            match f {
                PolyVariantField::Tag {
                    name,
                    empty_conjunct,
                    payloads,
                } => {
                    let _ = self
                        .poly_hashes
                        .register_tag(name.as_str(), self.source_map, span)?;
                    let spec = if payloads.is_empty() {
                        PolyTagSpec::Nullary
                    } else if let [single] = payloads.as_slice()
                        && *empty_conjunct == PresenceFlag::Absent
                    {
                        PolyTagSpec::Single(self.lower_type_expr(*single)?)
                    } else {
                        let mut ps = Vec::with_capacity(payloads.len());
                        for &p in payloads {
                            ps.push(self.lower_type_expr(p)?);
                        }
                        PolyTagSpec::Conjunctive {
                            empty_present: *empty_conjunct,
                            payloads: ps,
                        }
                    };
                    tags.insert(name.as_str().to_owned(), spec);
                }
                PolyVariantField::Inherit(inh_id) => {
                    let ity = self.lower_type_expr(*inh_id)?;
                    let root = self.arena.repr(ity)?;
                    if let Ty::PolyVariant(rid) = self.arena.get(root)?.clone() {
                        let (_, r) = self.arena.repr_poly_row(rid)?;
                        tags.extend(r.tags.clone());
                    }
                }
            }
        }
        let gt_set: BTreeSet<String> = gt_tags.iter().map(|t| t.as_str().to_owned()).collect();
        Ok(self
            .arena
            .alloc_poly_row(PolyRowState {
                kind,
                tags,
                gt_tags: gt_set,
                link: None,
                level: self.level,
            })
            .1)
    }

    /// Lowers a `(module S with type t = int)` first-class module [`PackageType`], returning `(pkg_ty, sig_id)`.
    ///
    /// # Arguments
    /// * `pkg` - Surface [`PackageType`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// Pair `(pkg_ty, sig_id)`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if module type `S` is unbound.
    fn lower_package_type_with_sig(
        &mut self,
        pkg: &PackageType,
        span: SourceSpan,
    ) -> OlangResult<(TypeId, crate::types::SigId)> {
        let sig_id = self.env.resolve_mod_type(
            self.arena,
            &pkg.path,
            self.source_map,
            span,
            self.symbols,
        )?;
        let mut cs = Vec::with_capacity(pkg.constraints.len());
        for (qpath, ty_id) in &pkg.constraints {
            cs.push((
                qpath.name.as_str().to_owned(),
                self.lower_type_expr(*ty_id)?,
            ));
        }
        cs.sort_by(|a, b| a.0.cmp(&b.0));
        let refined_sig =
            crate::modules::apply_package_constraints_to_sig(self.arena, sig_id, &cs)?;
        let sig_name = crate::resolve::mod_type_name_str(&pkg.path.name).to_owned();
        let pkg_ty = self.arena.alloc(Ty::Package {
            sig_name,
            sig_id,
            constraints: cs,
        });
        Ok((pkg_ty, refined_sig))
    }

    /// Lowers a `(module S with type t = int)` first-class module [`PackageType`].
    ///
    /// # Arguments
    /// * `pkg` - Surface [`PackageType`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// [`Ty::Package`] [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if module type `S` is unbound.
    pub fn lower_package_type(
        &mut self,
        pkg: &PackageType,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let (pkg_ty, _) = self.lower_package_type_with_sig(pkg, span)?;
        Ok(pkg_ty)
    }

    /// Lowers the target [`TypeId`] of a [`LetTypeConstraint`].
    ///
    /// # Arguments
    /// * `annot` - Surface [`LetTypeConstraint`].
    ///
    /// # Returns
    /// Lowered [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid type expressions.
    pub fn lower_let_constraint_ty(&mut self, annot: &LetTypeConstraint) -> OlangResult<TypeId> {
        match annot {
            LetTypeConstraint::Simple(ty) => self.lower_type_expr(*ty),
            LetTypeConstraint::Poly { vars, ty } => self.lower_poly_type(vars, *ty),
            LetTypeConstraint::LocallyAbstract { types, ty } => {
                self.env.push_scope();
                let _ = bind_locally_abstract_types(
                    self.arena,
                    self.env,
                    types,
                    self.scope_depth.saturating_add(1),
                );
                let lowered = self.lower_type_expr(*ty)?;
                self.env.pop_scope();
                Ok(lowered)
            }
            LetTypeConstraint::Coerce { target, .. } => self.lower_type_expr(*target),
        }
    }

    /// Registers a mutually recursive or `nonrec` `type` declaration group in `arena` and `env`.
    ///
    /// # Arguments
    /// * `rec_flag` - `Recursive` vs `NonRecursive`.
    /// * `decls` - Slice of [`TypeDecl`]s.
    /// * `local_scope_depth` - `Some(depth)` for OCaml 5.5 `let type ... in`, `None` otherwise.
    ///
    /// # Returns
    /// Elaborated [`TypeDeclInfo`] descriptors in declaration order.
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid `[@atomic]` / `[@@unboxed]` attributes or ill-typed bodies.
    pub fn register_type_decls(
        &mut self,
        rec_flag: RecFlag,
        decls: &[TypeDecl],
        local_scope_depth: Option<u32>,
    ) -> OlangResult<Vec<TypeDeclInfo>> {
        let mut stamps = Vec::with_capacity(decls.len());
        for d in decls {
            let stamp = self.arena.fresh_stamp();
            let variances: Vec<_> = d.params.iter().map(|p| p.variance).collect();
            let injectivities: Vec<_> = d.params.iter().map(|p| p.injectivity).collect();
            let placeholder_vars: Vec<TypeVarId> = d
                .params
                .iter()
                .map(|_| self.arena.fresh_var(TypeLevel::ROOT).0)
                .collect();
            self.arena.register_type_decl(TypeDeclInfo {
                stamp,
                display_name: d.name.as_str().to_owned(),
                param_vars: placeholder_vars,
                variances,
                injectivities,
                manifest: None,
                kind: SemTypeKind::Abstract,
                private_flag: d.private_flag,
                unboxed: if has_attr_named(&d.attrs, "unboxed") {
                    UnboxedFlag::Unboxed
                } else {
                    UnboxedFlag::Boxed
                },
                local_scope_depth,
            });
            stamps.push(stamp);
            if rec_flag == RecFlag::Recursive {
                let sym = self.symbols.record_def(
                    Namespace::Type,
                    d.name.as_str(),
                    Some(self.source_map.resolve_offset(d.span.start())),
                    None,
                );
                self.env.insert_type(d.name.as_str(), stamp, Some(sym));
            }
        }

        let mut elaborated = Vec::with_capacity(decls.len());
        for (d, &stamp) in decls.iter().zip(stamps.iter()) {
            let info = self.elaborate_single_type_decl(d, stamp, local_scope_depth)?;
            elaborated.push(info);
            if rec_flag == RecFlag::NonRecursive {
                let sym = self.symbols.record_def(
                    Namespace::Type,
                    d.name.as_str(),
                    Some(self.source_map.resolve_offset(d.span.start())),
                    None,
                );
                self.env.insert_type(d.name.as_str(), stamp, Some(sym));
            }
        }
        Ok(elaborated)
    }

    /// Elaborates the manifest and representation body of one [`TypeDecl`].
    ///
    /// # Arguments
    /// * `d` - Surface [`TypeDecl`].
    /// * `stamp` - Assigned [`StampId`].
    /// * `local_scope_depth` - Optional OCaml 5.5 local type depth.
    ///
    /// # Returns
    /// Registered [`TypeDeclInfo`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid constructor/field types or constraints.
    fn elaborate_single_type_decl(
        &mut self,
        d: &TypeDecl,
        stamp: StampId,
        local_scope_depth: Option<u32>,
    ) -> OlangResult<TypeDeclInfo> {
        self.type_var_env.clear();
        let mut param_vars = Vec::with_capacity(d.params.len());
        let mut param_tys = Vec::with_capacity(d.params.len());
        for p in &d.params {
            let (v, ty) = self.arena.fresh_var(TypeLevel::ROOT);
            if let Some(name) = &p.name {
                self.type_var_env.insert(name.clone(), ty);
            }
            param_vars.push(v);
            param_tys.push(ty);
        }

        let manifest = if let Some(mid) = d.manifest {
            Some(self.lower_type_expr(mid)?)
        } else {
            None
        };

        let kind = match &d.kind {
            TypeDeclKind::Abstract => manifest.map_or(SemTypeKind::Abstract, SemTypeKind::Alias),
            TypeDeclKind::Open => SemTypeKind::Open,
            TypeDeclKind::External(ext_tag) => SemTypeKind::External(ext_tag.clone()),
            TypeDeclKind::Record(rfields) => {
                let mut fields = Vec::with_capacity(rfields.len());
                for (slot_idx, rf) in rfields.iter().enumerate() {
                    let atomic = extract_atomic_field_flag(self, rf, d.span)?;
                    let fty = self.lower_type_expr(rf.ty)?;
                    let finfo = FieldInfo {
                        name: rf.name.as_str().to_owned(),
                        owner_stamp: stamp,
                        owner_name: d.name.as_str().to_owned(),
                        type_params: param_vars.clone(),
                        owner_args: param_tys.clone(),
                        field_ty: fty,
                        mutability: rf.mutable_flag,
                        atomic,
                        slot_index: slot_idx,
                    };
                    self.env.insert_field(finfo.clone());
                    fields.push(finfo);
                }
                SemTypeKind::Record(fields)
            }
            TypeDeclKind::Variant(cdecls) => {
                let ctors = self.elaborate_variant_ctors(
                    cdecls,
                    stamp,
                    d.name.as_str(),
                    &param_vars,
                    &param_tys,
                )?;
                SemTypeKind::Variant(ctors)
            }
        };

        for (lhs_id, rhs_id) in &d.constraints {
            let lt = self.lower_type_expr(*lhs_id)?;
            let rt = self.lower_type_expr(*rhs_id)?;
            let site = span_to_site(self.source_map, d.span);
            unify(self.arena, lt, rt, UnifyMode::Standard, &site)?;
        }

        let info = TypeDeclInfo {
            stamp,
            display_name: d.name.as_str().to_owned(),
            param_vars,
            variances: d.params.iter().map(|p| p.variance).collect(),
            injectivities: d.params.iter().map(|p| p.injectivity).collect(),
            manifest,
            kind,
            private_flag: d.private_flag,
            unboxed: if has_attr_named(&d.attrs, "unboxed") {
                UnboxedFlag::Unboxed
            } else {
                UnboxedFlag::Boxed
            },
            local_scope_depth,
        };
        self.arena.register_type_decl(info.clone());
        Ok(info)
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
    fn elaborate_variant_ctors(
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
            let sym = self.symbols.record_def(
                Namespace::Constructor,
                cd.name.as_str(),
                Some(self.source_map.resolve_offset(cd.span.start())),
                None,
            );
            self.env.insert_ctor(cinfo.clone(), Some(sym));
            out.push(cinfo);
        }
        self.type_var_env = saved_tvenv;
        Ok(out)
    }

    /// Lowers [`ConstructorArgs`] (`Tuple` or `InlineRecord`) into [`CtorPayload`].
    ///
    /// # Arguments
    /// * `args` - Surface [`ConstructorArgs`].
    /// * `owner_stamp` - Owning type [`StampId`].
    /// * `owner_name` - Owning type display name.
    /// * `param_vars` - Type parameter [`TypeVarId`]s.
    /// * `param_tys` - Type parameter [`TypeId`]s.
    ///
    /// # Returns
    /// Lowered [`CtorPayload`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid argument type expressions.
    fn lower_ctor_args(
        &mut self,
        args: &ConstructorArgs,
        owner_stamp: StampId,
        owner_name: &str,
        param_vars: &[TypeVarId],
        param_tys: &[TypeId],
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
                let mut fields = Vec::with_capacity(rfields.len());
                for (idx, rf) in rfields.iter().enumerate() {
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
                    self.env.insert_field(finfo.clone());
                    fields.push(finfo);
                }
                self.arena.register_type_decl(TypeDeclInfo {
                    stamp: inline_stamp,
                    display_name: owner_name.to_owned(),
                    param_vars: param_vars.to_vec(),
                    variances: vec![olang_syntax::ast::Variance::Invariant; param_vars.len()],
                    injectivities: vec![
                        olang_syntax::ast::InjectivityFlag::Injective;
                        param_vars.len()
                    ],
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

    /// Registers a `type ... += ...` extensible type extension (e.g. `type _ Effect.t += AskInt : int Effect.t`).
    ///
    /// # Arguments
    /// * `ext` - Surface [`TypeExtension`].
    ///
    /// # Returns
    /// Elaborated [`CtorInfo`] list.
    ///
    /// # Errors
    /// Returns [`OlangError`] if the target type is not extensible (`SemTypeKind::Open`).
    pub fn register_type_extension(&mut self, ext: &TypeExtension) -> OlangResult<Vec<CtorInfo>> {
        let (stamp, disp) = self.env.resolve_type_stamp(
            self.arena,
            &ext.path,
            self.source_map,
            ext.span,
            self.symbols,
        )?;
        if let Some(decl) = self.arena.get_type_decl(stamp)
            && !matches!(decl.kind, SemTypeKind::Open)
        {
            let loc = self.source_map.resolve_offset(ext.span.start());
            return Err(OlangError::TypeMismatch {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                expected_ty: String::from("extensible type '..'"),
                actual_ty: disp,
                detail: String::from("type extension '+=' requires an open extensible type"),
            });
        }
        self.type_var_env.clear();
        let mut pvars = Vec::with_capacity(ext.params.len());
        let mut ptys = Vec::with_capacity(ext.params.len());
        for p in &ext.params {
            let (v, ty) = self.arena.fresh_var(TypeLevel::ROOT);
            if let Some(name) = &p.name {
                self.type_var_env.insert(name.clone(), ty);
            }
            pvars.push(v);
            ptys.push(ty);
        }
        self.elaborate_variant_ctors(&ext.constructors, stamp, &disp, &pvars, &ptys)
    }

    /// Registers a generative or aliased `exception E ...` declaration.
    ///
    /// # Arguments
    /// * `exn` - Surface [`ExceptionDecl`].
    ///
    /// # Returns
    /// Registered [`CtorInfo`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on unbound rebound exceptions or invalid payload types.
    pub fn register_exception_decl(&mut self, exn: &ExceptionDecl) -> OlangResult<CtorInfo> {
        let info = match &exn.kind {
            ExceptionDeclKind::Rebind(target) => {
                let base = self.env.resolve_ctor(
                    self.arena,
                    target,
                    self.source_map,
                    exn.span,
                    self.symbols,
                )?;
                CtorInfo {
                    name: exn.name.as_str().to_owned(),
                    ..base
                }
            }
            ExceptionDeclKind::Constructor { args, .. } => {
                self.type_var_env.clear();
                let payload =
                    self.lower_ctor_args(args, PrimTy::Exn.builtin_stamp(), "exn", &[], &[])?;
                CtorInfo {
                    name: exn.name.as_str().to_owned(),
                    owner_stamp: PrimTy::Exn.builtin_stamp(),
                    owner_name: String::from("exn"),
                    universal_vars: Vec::new(),
                    existential_vars: Vec::new(),
                    payload,
                    ret_args: Vec::new(),
                    gadt_flag: GadtFlag::StandardAdt,
                    runtime_tag: 0,
                }
            }
        };
        let sym = self.symbols.record_def(
            Namespace::Constructor,
            exn.name.as_str(),
            Some(self.source_map.resolve_offset(exn.span.start())),
            None,
        );
        self.env.insert_ctor(info.clone(), Some(sym));
        Ok(info)
    }

    /// Registers an `external f : ty = "..."` C FFI declaration.
    ///
    /// # Arguments
    /// * `ext` - Surface [`ExternalDecl`].
    ///
    /// # Returns
    /// Pair `(name_key, TypeScheme)`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid FFI signature types.
    pub fn register_external_decl(
        &mut self,
        ext: &ExternalDecl,
    ) -> OlangResult<(String, TypeScheme)> {
        self.type_var_env.clear();
        let inner_lvl = self.level.next_nested();
        let saved_lvl = self.level;
        self.level = inner_lvl;
        let ty = self.lower_type_expr(ext.ty)?;
        self.level = saved_lvl;
        let scheme = generalize(
            self.arena,
            ty,
            self.level,
            crate::types::Expansiveness::NonExpansive,
        )?;
        let key = value_name_key(&ext.name);
        let sym = self.symbols.record_def(
            Namespace::Value,
            &key,
            Some(self.source_map.resolve_offset(ext.span.start())),
            Some(scheme.clone()),
        );
        self.env
            .insert_value(key.clone(), scheme.clone(), Some(sym));
        Ok((key, scheme))
    }

    /// Binds one [`FuncParam`] in the current scope, returning `Some((label, domain_ty))` for value parameters.
    ///
    /// # Arguments
    /// * `param` - Surface [`FuncParam`].
    ///
    /// # Returns
    /// `Ok(Some((label, domain_ty)))` for `FuncParam::Val`, or `Ok(None)` for `(type a)` / `(module M)`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on ill-typed parameter patterns or default values.
    pub fn bind_func_param(
        &mut self,
        param: &FuncParam,
    ) -> OlangResult<Option<(ParamLabel, TypeId)>> {
        match param {
            FuncParam::NewType(names) => {
                let _ = bind_locally_abstract_types(
                    self.arena,
                    self.env,
                    names,
                    self.scope_depth.saturating_add(1),
                );
                Ok(None)
            }
            FuncParam::Module { name, sig_ty } => {
                let sid = check_mod_type(self, *sig_ty)?;
                if let Some(uname) = name {
                    let p_stamp = self.arena.fresh_stamp();
                    self.env.insert_module(uname.as_str(), p_stamp, sid, None);
                }
                Ok(None)
            }
            FuncParam::Val {
                label,
                default,
                pat,
            } => Ok(Some(self.bind_val_param(label, *default, *pat)?)),
        }
    }

    /// Binds a value parameter `(label, default, pat)` into `self.env` and returns `(label, domain_ty)`.
    ///
    /// # Arguments
    /// * `label` - [`ParamLabel`].
    /// * `default` - Optional default value [`ExprId`].
    /// * `pat` - Bound parameter [`PatId`].
    ///
    /// # Returns
    /// Pair `(label, arrow_domain_ty)`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on pattern or default expression type mismatch.
    fn bind_val_param(
        &mut self,
        label: &ParamLabel,
        default: Option<ExprId>,
        pat: PatId,
    ) -> OlangResult<(ParamLabel, TypeId)> {
        let (_, raw_dom) = self.arena.fresh_var(self.level);
        let arrow_dom = if let ParamLabel::Optional(_) = label {
            let opt_dom = self.arena.alloc(Ty::Constr {
                stamp: builtin_stamps::OPTION,
                display_name: String::from("option"),
                args: vec![raw_dom],
            });
            if let Some(def_expr) = default {
                let def_ty = self.check_expr(def_expr, Some(raw_dom))?;
                let site = span_to_site(self.source_map, self.ast.get(def_expr)?.span);
                unify(self.arena, def_ty, raw_dom, UnifyMode::Standard, &site)?;
                let bindings = self.check_pattern(pat, raw_dom, None)?;
                self.commit_pat_bindings(&bindings);
                return Ok((label.clone(), opt_dom));
            }
            let bindings = self.check_pattern(pat, opt_dom, None)?;
            self.commit_pat_bindings(&bindings);
            opt_dom
        } else {
            let bindings = self.check_pattern(pat, raw_dom, None)?;
            self.commit_pat_bindings(&bindings);
            // Preserve OCaml 5.5 `(f : 'a. 'a -> 'a)` polytype on the arrow domain!
            extract_explicit_poly_param(self, pat)?.unwrap_or(raw_dom)
        };
        Ok((label.clone(), arrow_dom))
    }

    /// Commits [`PatBindings`] into `self.env` as monomorphic scheme bindings (or `Ty::Poly` if annotated!).
    ///
    /// # Arguments
    /// * `bindings` - [`PatBindings`] from [`Self::check_pattern`].
    pub fn commit_pat_bindings(&mut self, bindings: &PatBindings) {
        for (name, &(ty, sym)) in &bindings.vars {
            let scheme = TypeScheme::mono(ty);
            self.symbols.update_scheme(sym, scheme.clone());
            self.env.insert_value(name.clone(), scheme, Some(sym));
        }
    }

    /// Extracts the nominal head [`StampId`] of `ty` if known (`Some(stamp)` for `Ty::Constr`).
    ///
    /// # Arguments
    /// * `ty` - Candidate [`TypeId`].
    ///
    /// # Returns
    /// `Ok(Some(stamp))` if `ty` resolves to `Ty::Constr`.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
    pub fn head_stamp_of(&mut self, ty: TypeId) -> OlangResult<Option<StampId>> {
        let root = self.arena.repr(ty)?;
        if let Ty::Constr { stamp, args, .. } = self.arena.get(root)?.clone() {
            if self
                .arena
                .get_type_decl(stamp)
                .is_some_and(|d| matches!(d.kind, SemTypeKind::Record(_) | SemTypeKind::Variant(_)))
            {
                return Ok(Some(stamp));
            }
            if let Some(expanded) = self.arena.expand_manifest(stamp, &args)? {
                return self.head_stamp_of(expanded);
            }
            return Ok(Some(stamp));
        }
        Ok(None)
    }

    /// Instantiates a [`FieldInfo`] at `self.level`, returning `(record_ty, field_ty)`.
    ///
    /// Preserves [`Ty::Poly`] on higher-rank record fields (like `Effect.Deep.effc`)!
    ///
    /// # Arguments
    /// * `finfo` - Resolved [`FieldInfo`].
    ///
    /// # Returns
    /// Pair `(instantiated_record_ty, instantiated_field_ty)`.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
    pub fn instantiate_field(&mut self, finfo: &FieldInfo) -> OlangResult<(TypeId, TypeId)> {
        let mut subst = BTreeMap::new();
        for &pv in &finfo.type_params {
            let (_, fv) = self.arena.fresh_var(self.level);
            subst.insert(pv, fv);
        }
        let mut pm = BTreeMap::new();
        let mut om = BTreeMap::new();
        let mut rec_args = Vec::with_capacity(finfo.owner_args.len());
        for &oa in &finfo.owner_args {
            rec_args.push(self.arena.substitute_vars(oa, &subst, &mut pm, &mut om)?);
        }
        let rec_ty = self.arena.alloc(Ty::Constr {
            stamp: finfo.owner_stamp,
            display_name: finfo.owner_name.clone(),
            args: rec_args,
        });
        let field_ty = self
            .arena
            .substitute_vars(finfo.field_ty, &subst, &mut pm, &mut om)?;
        Ok((rec_ty, field_ty))
    }

    /// Checks a [`Pattern`] against `scrutinee_ty`, returning all bound variables and GADT existentials.
    ///
    /// # Arguments
    /// * `pat_id` - Surface [`PatId`].
    /// * `scrutinee_ty` - Expected [`TypeId`] of the matched value.
    /// * `inline_fields` - Optional inline-record field slice when inside `Ctor { ... }`.
    ///
    /// # Returns
    /// [`PatBindings`] introduced by `pat_id`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on pattern type mismatch, mismatched or-pattern variables, or unbound constructors.
    pub fn check_pattern(
        &mut self,
        pat_id: PatId,
        scrutinee_ty: TypeId,
        inline_fields: Option<&[FieldInfo]>,
    ) -> OlangResult<PatBindings> {
        let node = self.ast.get(pat_id)?.clone();
        let site = span_to_site(self.source_map, node.span);
        match node.kind {
            Pattern::Any => Ok(PatBindings::default()),
            Pattern::Var(vname) => {
                let key = value_name_key(&vname);
                let sym = self.symbols.record_def(
                    Namespace::Value,
                    &key,
                    Some(self.source_map.resolve_offset(node.span.start())),
                    None,
                );
                let mut b = PatBindings::default();
                b.vars.insert(key, (scrutinee_ty, sym));
                Ok(b)
            }
            Pattern::Alias { pat, alias } => {
                self.check_alias_pattern(pat, &alias, scrutinee_ty, inline_fields, node.span)
            }
            Pattern::Constant(c) => {
                let cty = self.constant_type(&c);
                unify(self.arena, cty, scrutinee_ty, UnifyMode::Standard, &site)?;
                Ok(PatBindings::default())
            }
            Pattern::Interval { lo, hi } => {
                let lty = self.constant_type(&lo);
                let hty = self.constant_type(&hi);
                unify(self.arena, lty, hty, UnifyMode::Standard, &site)?;
                unify(self.arena, lty, scrutinee_ty, UnifyMode::Standard, &site)?;
                Ok(PatBindings::default())
            }
            Pattern::Tuple { items, closed } => {
                check_tuple_pattern(self, &items, closed, scrutinee_ty, node.span)
            }
            Pattern::Construct {
                ctor,
                type_vars,
                arg,
            } => self.check_construct_pattern(&ctor, &type_vars, arg, scrutinee_ty, node.span),
            Pattern::PolyVariant { tag, arg } => {
                self.check_poly_variant_pattern(tag.as_str(), arg, scrutinee_ty, node.span)
            }
            Pattern::Record { fields, .. } => {
                self.check_record_pattern(&fields, scrutinee_ty, inline_fields, node.span)
            }
            Pattern::Array { kind: ak, elems } => {
                self.check_array_pattern(ak, &elems, scrutinee_ty, node.span)
            }
            Pattern::Or { left, right } => {
                self.check_or_pattern(left, right, scrutinee_ty, inline_fields, node.span)
            }
            Pattern::Constraint { pat, ty } => {
                self.check_constraint_pattern(pat, ty, scrutinee_ty, inline_fields, node.span)
            }
            Pattern::TypeDispatch(qtype) => {
                self.check_type_dispatch_pattern(&qtype, scrutinee_ty, node.span)
            }
            Pattern::Lazy(inner) => self.check_lazy_pattern(inner, scrutinee_ty, node.span),
            Pattern::UnpackModule { name, sig_ty } => self.check_unpack_module_pattern(
                name.as_ref(),
                sig_ty.as_ref(),
                scrutinee_ty,
                node.span,
            ),
            Pattern::Exception(ex_pat) => {
                let exn_ty = self.arena.alloc(Ty::Prim(PrimTy::Exn));
                self.check_pattern(ex_pat, exn_ty, None)
            }
            Pattern::Effect { eff_pat, cont_pat } => {
                check_effect_arm_pattern(self, eff_pat, cont_pat, scrutinee_ty)
            }
            Pattern::Open { module_path, pat } => {
                self.check_open_pattern(&module_path, pat, scrutinee_ty, inline_fields, node.span)
            }
        }
    }

    /// Checks a backtick polymorphic variant pattern (`` `Tag `` or `` `Tag sub_pat ``).
    ///
    /// # Arguments
    /// * `tag` - Backtick tag name.
    /// * `arg` - Optional payload [`PatId`].
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on 31-bit hash collision or row unification mismatch.
    fn check_poly_variant_pattern(
        &mut self,
        tag: &str,
        arg: Option<PatId>,
        scrutinee_ty: TypeId,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let _ = self.poly_hashes.register_tag(tag, self.source_map, span)?;
        let mut b = PatBindings::default();
        let spec = if let Some(sub_pat) = arg {
            let (_, pty) = self.arena.fresh_var(self.level);
            b = self.check_pattern(sub_pat, pty, None)?;
            PolyTagSpec::Single(pty)
        } else {
            PolyTagSpec::Nullary
        };
        let mut tags = BTreeMap::new();
        tags.insert(tag.to_owned(), spec);
        let (_, row_ty) = self.arena.alloc_poly_row(PolyRowState {
            kind: PolyVariantKind::Open,
            tags,
            gt_tags: BTreeSet::new(),
            link: None,
            level: self.level,
        });
        let site = span_to_site(self.source_map, span);
        unify(self.arena, row_ty, scrutinee_ty, UnifyMode::Standard, &site)?;
        Ok(b)
    }

    /// Checks `pat as alias`, narrowing `#type as alias` to `[ #type ]`.
    ///
    /// # Arguments
    /// * `pat` - Inner [`PatId`].
    /// * `alias` - Bound [`LowerIdent`].
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `inline_fields` - Optional inline record fields.
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on inner pattern mismatch.
    fn check_alias_pattern(
        &mut self,
        pat: PatId,
        alias: &LowerIdent,
        scrutinee_ty: TypeId,
        inline_fields: Option<&[FieldInfo]>,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let mut b = self.check_pattern(pat, scrutinee_ty, inline_fields)?;
        let alias_ty = if let Pattern::TypeDispatch(qtype) = &self.ast.get(pat)?.kind {
            let (stamp, _) = self.env.resolve_type_stamp(
                self.arena,
                qtype,
                self.source_map,
                span,
                self.symbols,
            )?;
            let tags = expand_poly_type_dispatch(self.arena, stamp, self.source_map, span)?;
            self.arena
                .alloc_poly_row(PolyRowState {
                    kind: PolyVariantKind::Exact,
                    tags,
                    gt_tags: BTreeSet::new(),
                    link: None,
                    level: self.level,
                })
                .1
        } else {
            scrutinee_ty
        };
        let sym = self.symbols.record_def(
            Namespace::Value,
            alias.as_str(),
            Some(self.source_map.resolve_offset(span.start())),
            None,
        );
        b.vars.insert(alias.as_str().to_owned(), (alias_ty, sym));
        Ok(b)
    }

    /// Checks `(pat : ty)` type-constrained patterns (preserving OCaml 5.5 `'a. ...` polytypes!).
    ///
    /// # Arguments
    /// * `pat` - Inner [`PatId`].
    /// * `ty` - Annotation [`TypeExprId`].
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `inline_fields` - Optional inline-record fields.
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on type mismatch.
    fn check_constraint_pattern(
        &mut self,
        pat: PatId,
        ty: TypeExprId,
        scrutinee_ty: TypeId,
        inline_fields: Option<&[FieldInfo]>,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let annot_ty = self.lower_type_expr(ty)?;
        let root_annot = self.arena.repr(annot_ty)?;
        if matches!(self.arena.get(root_annot)?, Ty::Poly(_)) {
            return self.check_pattern(pat, annot_ty, inline_fields);
        }
        let site = span_to_site(self.source_map, span);
        unify(
            self.arena,
            annot_ty,
            scrutinee_ty,
            UnifyMode::Standard,
            &site,
        )?;
        self.check_pattern(pat, annot_ty, inline_fields)
    }

    /// Checks `#type` polymorphic variant dispatch patterns.
    ///
    /// # Arguments
    /// * `qtype` - Qualified type [`LowerIdent`].
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// Empty [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `qtype` is not an exact polymorphic variant alias.
    fn check_type_dispatch_pattern(
        &mut self,
        qtype: &QualIdent<LowerIdent>,
        scrutinee_ty: TypeId,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let (stamp, _) =
            self.env
                .resolve_type_stamp(self.arena, qtype, self.source_map, span, self.symbols)?;
        let tags = expand_poly_type_dispatch(self.arena, stamp, self.source_map, span)?;
        let (_, row_ty) = self.arena.alloc_poly_row(PolyRowState {
            kind: PolyVariantKind::Open,
            tags,
            gt_tags: BTreeSet::new(),
            link: None,
            level: self.level,
        });
        let site = span_to_site(self.source_map, span);
        unify(self.arena, row_ty, scrutinee_ty, UnifyMode::Standard, &site)?;
        Ok(PatBindings::default())
    }

    /// Checks `lazy inner` patterns against `'a lazy_t`.
    ///
    /// # Arguments
    /// * `inner` - Forced payload [`PatId`].
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on type mismatch.
    fn check_lazy_pattern(
        &mut self,
        inner: PatId,
        scrutinee_ty: TypeId,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let (_, val_ty) = self.arena.fresh_var(self.level);
        let b = self.check_pattern(inner, val_ty, None)?;
        let lzy_ty = self.arena.alloc(Ty::Constr {
            stamp: builtin_stamps::LAZY_T,
            display_name: String::from("lazy_t"),
            args: vec![val_ty],
        });
        let site = span_to_site(self.source_map, span);
        unify(self.arena, lzy_ty, scrutinee_ty, UnifyMode::Standard, &site)?;
        Ok(b)
    }

    /// Checks `ModPath.(pat)` local module open patterns.
    ///
    /// # Arguments
    /// * `module_path` - Opened [`olang_syntax::ast::ModPath`].
    /// * `pat` - Inner [`PatId`].
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `inline_fields` - Optional inline-record fields.
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on unbound module or pattern errors.
    fn check_open_pattern(
        &mut self,
        module_path: &olang_syntax::ast::ModPath,
        pat: PatId,
        scrutinee_ty: TypeId,
        inline_fields: Option<&[FieldInfo]>,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let (_, sig_id, _) = self.env.resolve_mod_path(
            self.arena,
            module_path,
            self.source_map,
            span,
            self.symbols,
        )?;
        self.env.push_scope();
        if let SemSig::Structure(sbody) = self.arena.get_sig(sig_id)?.clone() {
            self.env.open_sig_body(&sbody);
        }
        let res = self.check_pattern(pat, scrutinee_ty, inline_fields);
        self.env.pop_scope();
        res
    }

    /// Checks `left | right` disjunctive patterns, enforcing identical variable sets.
    ///
    /// # Arguments
    /// * `left` - Left [`PatId`].
    /// * `right` - Right [`PatId`].
    /// * `scrutinee_ty` - Expected [`TypeId`].
    /// * `inline_fields` - Optional inline record [`FieldInfo`] slice.
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// Unified [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError::PatternCheck`] if bound variable sets differ.
    fn check_or_pattern(
        &mut self,
        left: PatId,
        right: PatId,
        scrutinee_ty: TypeId,
        inline_fields: Option<&[FieldInfo]>,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let mut lb = self.check_pattern(left, scrutinee_ty, inline_fields)?;
        let rb = self.check_pattern(right, scrutinee_ty, inline_fields)?;
        if lb.vars.keys().collect::<Vec<_>>() != rb.vars.keys().collect::<Vec<_>>() {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::PatternCheck {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                reason: String::from(
                    "both sides of an or-pattern '|' must bind the exact same variables",
                ),
            });
        }
        let site = span_to_site(self.source_map, span);
        for (&(lty, _), &(rty, _)) in lb.vars.values().zip(rb.vars.values()) {
            unify(self.arena, lty, rty, UnifyMode::Standard, &site)?;
        }
        lb.existentials.extend(rb.existentials);
        Ok(lb)
    }

    /// Checks `[| p1; ... |]` and `[|: p1; ... :|]` array patterns.
    ///
    /// # Arguments
    /// * `ak` - [`olang_syntax::ast::ArrayKind`].
    /// * `elems` - Element [`PatId`] slice.
    /// * `scrutinee_ty` - Expected [`TypeId`].
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// Combined [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on element or container mismatch.
    fn check_array_pattern(
        &mut self,
        ak: olang_syntax::ast::ArrayKind,
        elems: &[PatId],
        scrutinee_ty: TypeId,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let is_iarr = match ak {
            olang_syntax::ast::ArrayKind::ImmutableIarray => true,
            olang_syntax::ast::ArrayKind::MutableOrInferred => {
                expected_head_is_iarray(self, Some(scrutinee_ty))?
            }
        };
        let (_, elem_ty) = self.arena.fresh_var(self.level);
        let mut combined = PatBindings::default();
        for &ep in elems {
            let sub_b = self.check_pattern(ep, elem_ty, None)?;
            for (k, v) in sub_b.vars {
                combined.vars.insert(k, v);
            }
            combined.existentials.extend(sub_b.existentials);
        }
        let (stamp, name) = if is_iarr {
            (builtin_stamps::IARRAY, "iarray")
        } else {
            (builtin_stamps::ARRAY, "array")
        };
        let arr_ty = self.arena.alloc(Ty::Constr {
            stamp,
            display_name: String::from(name),
            args: vec![elem_ty],
        });
        let site = span_to_site(self.source_map, span);
        unify(self.arena, arr_ty, scrutinee_ty, UnifyMode::Standard, &site)?;
        Ok(combined)
    }

    /// Checks `(module M : S)` first-class module unpacking patterns.
    ///
    /// # Arguments
    /// * `name` - Optional bound module [`olang_types::compiler::UpperIdent`].
    /// * `sig_ty` - Optional [`PackageType`].
    /// * `scrutinee_ty` - Expected [`TypeId`].
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// Empty [`PatBindings`] (module binding is inserted directly into `self.env`).
    ///
    /// # Errors
    /// Returns [`OlangError`] if `sig_ty` is omitted or mismatched.
    fn check_unpack_module_pattern(
        &mut self,
        name: Option<&olang_types::compiler::UpperIdent>,
        sig_ty: Option<&PackageType>,
        scrutinee_ty: TypeId,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let Some(pkg) = sig_ty else {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::PatternCheck {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                reason: String::from("(module M : S) pattern requires a package signature"),
            });
        };
        let (pkg_ty, sig_id) = self.lower_package_type_with_sig(pkg, span)?;
        let site = span_to_site(self.source_map, span);
        unify(self.arena, pkg_ty, scrutinee_ty, UnifyMode::Standard, &site)?;
        if let Some(uname) = name {
            let mstamp = self.arena.fresh_stamp();
            self.env.insert_module(uname.as_str(), mstamp, sig_id, None);
        }
        Ok(PatBindings::default())
    }

    /// Allocates `'a` and `'a list` and unifies `'a list` with `scrutinee_ty`.
    ///
    /// # Arguments
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `site` - Diagnostic [`crate::unify::UnifySite`].
    ///
    /// # Returns
    /// Pair `(elem_ty, list_ty)`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on list unification failure.
    fn unify_list_scrutinee(
        &mut self,
        scrutinee_ty: TypeId,
        site: &crate::unify::UnifySite,
    ) -> OlangResult<(TypeId, TypeId)> {
        let (_, elem_ty) = self.arena.fresh_var(self.level);
        let list_ty = self.arena.alloc(Ty::Constr {
            stamp: builtin_stamps::LIST,
            display_name: String::from("list"),
            args: vec![elem_ty],
        });
        unify(self.arena, list_ty, scrutinee_ty, UnifyMode::Standard, site)?;
        Ok((elem_ty, list_ty))
    }

    /// Checks a variant/list constructor pattern (`None`, `Some x`, `h :: t`, `VCons (x, xs)`).
    ///
    /// # Arguments
    /// * `ctor` - [`ConstructorHead<PatId>`].
    /// * `type_vars` - Explicit `(type a)` existential binders.
    /// * `arg` - Optional payload [`PatId`].
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on constructor arity or GADT return index mismatch.
    fn check_construct_pattern(
        &mut self,
        ctor: &ConstructorHead<PatId>,
        type_vars: &[LowerIdent],
        arg: Option<PatId>,
        scrutinee_ty: TypeId,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let site = span_to_site(self.source_map, span);
        match ctor {
            ConstructorHead::Nil => {
                let _ = self.unify_list_scrutinee(scrutinee_ty, &site)?;
                Ok(PatBindings::default())
            }
            ConstructorHead::Cons(hd_pat, tl_pat) => {
                let (elem_ty, list_ty) = self.unify_list_scrutinee(scrutinee_ty, &site)?;
                let mut hb = self.check_pattern(*hd_pat, elem_ty, None)?;
                let tb = self.check_pattern(*tl_pat, list_ty, None)?;
                for (k, v) in tb.vars {
                    hb.vars.insert(k, v);
                }
                hb.existentials.extend(tb.existentials);
                Ok(hb)
            }
            ConstructorHead::Named(qctor) => {
                let cinfo = self.env.resolve_ctor(
                    self.arena,
                    qctor,
                    self.source_map,
                    span,
                    self.symbols,
                )?;
                let inst = instantiate_ctor_pat(
                    self.arena,
                    self.env,
                    &cinfo,
                    type_vars,
                    self.level,
                    self.scope_depth,
                )?;
                unify_ctor_pattern_head(
                    self.arena,
                    cinfo.gadt_flag,
                    inst.ret_ty,
                    scrutinee_ty,
                    &site,
                )?;
                let mut bindings = match (&inst.payload, arg) {
                    (CtorPayload::Nullary, None) => PatBindings::default(),
                    (CtorPayload::Tuple(arg_tys), Some(arg_pat)) => {
                        let expected_arg = if let [single] = arg_tys.as_slice() {
                            *single
                        } else {
                            let slots: Vec<_> = arg_tys.iter().map(|&t| (None, t)).collect();
                            self.arena.alloc(Ty::Tuple(slots))
                        };
                        self.check_pattern(arg_pat, expected_arg, None)?
                    }
                    (CtorPayload::InlineRecord(ifields), Some(arg_pat)) => {
                        let pat_ty =
                            if matches!(self.ast.get(arg_pat)?.kind, Pattern::Record { .. }) {
                                inst.ret_ty
                            } else {
                                ifields.first().map_or(inst.ret_ty, |first_f| {
                                    self.arena.alloc(Ty::Constr {
                                        stamp: first_f.owner_stamp,
                                        display_name: first_f.owner_name.clone(),
                                        args: first_f.owner_args.clone(),
                                    })
                                })
                            };
                        self.check_pattern(arg_pat, pat_ty, Some(ifields))?
                    }
                    _ => {
                        let loc = self.source_map.resolve_offset(span.start());
                        return Err(OlangError::PatternCheck {
                            file: loc.file,
                            line: loc.line.get(),
                            column: loc.column.get(),
                            reason: format!("constructor '{}' payload arity mismatch", cinfo.name),
                        });
                    }
                };
                bindings.existentials.extend(inst.minted_existentials);
                Ok(bindings)
            }
        }
    }

    /// Checks a record or inline-record destructuring pattern (`{ x; y = p }`).
    ///
    /// # Arguments
    /// * `fields` - [`RecordPatField`] slice.
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `inline_fields` - Optional inline-record fields.
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on unbound fields or field type mismatch.
    fn check_record_pattern(
        &mut self,
        fields: &[RecordPatField],
        scrutinee_ty: TypeId,
        inline_fields: Option<&[FieldInfo]>,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let site = span_to_site(self.source_map, span);
        let expected_owner = self.head_stamp_of(scrutinee_ty)?;
        let mut combined = PatBindings::default();
        for rf in fields {
            let fty = if let Some(ifields) = inline_fields {
                ifields
                    .iter()
                    .find(|f| f.name == rf.field.name.as_str())
                    .map(|f| f.field_ty)
                    .ok_or_else(|| {
                        crate::resolve::name_err(
                            self.source_map,
                            span,
                            rf.field.name.as_str(),
                            "label",
                            "unknown inline record field",
                        )
                    })?
            } else {
                let finfo = self.env.resolve_field(
                    self.arena,
                    &rf.field,
                    expected_owner,
                    self.source_map,
                    span,
                    self.symbols,
                )?;
                let (rec_ty, field_ty) = self.instantiate_field(&finfo)?;
                unify(self.arena, rec_ty, scrutinee_ty, UnifyMode::Standard, &site)?;
                field_ty
            };
            if let Some(sub_pat) = rf.pat {
                let sub_b = self.check_pattern(sub_pat, fty, None)?;
                for (k, v) in sub_b.vars {
                    combined.vars.insert(k, v);
                }
                combined.existentials.extend(sub_b.existentials);
            } else {
                let sym = self.symbols.record_def(
                    Namespace::Value,
                    rf.field.name.as_str(),
                    Some(self.source_map.resolve_offset(span.start())),
                    None,
                );
                combined
                    .vars
                    .insert(rf.field.name.as_str().to_owned(), (fty, sym));
            }
        }
        Ok(combined)
    }

    /// Returns the semantic [`TypeId`] of a surface [`Constant`].
    ///
    /// # Arguments
    /// * `c` - Surface [`Constant`].
    ///
    /// # Returns
    /// Primitive [`TypeId`].
    pub fn constant_type(&mut self, c: &Constant) -> TypeId {
        let p = match c {
            Constant::Int(_, IntSuffix::Int63) => PrimTy::Int,
            Constant::Int(_, IntSuffix::Int32) => PrimTy::Int32,
            Constant::Int(_, IntSuffix::Int64) => PrimTy::Int64,
            Constant::Int(_, IntSuffix::NativeInt) => PrimTy::Nativeint,
            Constant::Float(_) => PrimTy::Float,
            Constant::Char(_) => PrimTy::Char,
            Constant::String(_) | Constant::RawString { .. } => PrimTy::String,
            Constant::Bool(_) => PrimTy::Bool,
            Constant::Unit => PrimTy::Unit,
        };
        self.arena.alloc(Ty::Prim(p))
    }

    /// Checks a surface [`Constant`] against an optional `expected` [`TypeId`], elaborating OCaml `format6` literals.
    ///
    /// # Arguments
    /// * `c` - Surface [`Constant`].
    /// * `expected` - Optional expected [`TypeId`] from an enclosing call or annotation.
    ///
    /// # Returns
    /// Elaborated [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid arena handles.
    fn check_constant_expr(
        &mut self,
        c: &Constant,
        expected: Option<TypeId>,
    ) -> OlangResult<TypeId> {
        let fmt_bytes: Option<&[u8]> = match c {
            Constant::String(bytes) => Some(bytes.as_slice()),
            Constant::RawString { body, .. } => Some(body.as_bytes()),
            Constant::Int(_, _)
            | Constant::Float(_)
            | Constant::Char(_)
            | Constant::Bool(_)
            | Constant::Unit => None,
        };
        if let (Some(bytes), Some(exp_ty)) = (fmt_bytes, expected)
            && let Some(params) = extract_format6_params(self.arena, exp_ty)?
        {
            return Ok(self.build_format6_literal_type(bytes, params));
        }
        Ok(self.constant_type(c))
    }

    /// Parses an OCaml format specification byte slice into its curried `format6` [`TypeId`].
    ///
    /// # Arguments
    /// * `bytes` - Raw format specification bytes.
    /// * `params` - Extracted `[a, b, c, d, e, f]` [`TypeId`] parameters of the target `format6`.
    ///
    /// # Returns
    /// Constructed `(('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) * string` [`TypeId`].
    fn build_format6_literal_type(&mut self, bytes: &[u8], params: [TypeId; 6]) -> TypeId {
        let [_a, b_ty, c_ty, d_ty, e_ty, f_ty] = params;
        let arg_tys = self.collect_format_spec_arg_types(bytes, b_ty, c_ty);
        let mut consumer_ty = f_ty;
        for dom in arg_tys.into_iter().rev() {
            consumer_ty = self.arena.alloc(Ty::Arrow {
                label: ParamLabel::Nolabel,
                domain: dom,
                codomain: consumer_ty,
            });
        }
        let t_unit = self.arena.alloc(Ty::Prim(PrimTy::Unit));
        let t_str = self.arena.alloc(Ty::Prim(PrimTy::String));
        let mut witness = t_unit;
        for step_dom in [f_ty, e_ty, d_ty, c_ty, b_ty, consumer_ty] {
            witness = self.arena.alloc(Ty::Arrow {
                label: ParamLabel::Nolabel,
                domain: step_dom,
                codomain: witness,
            });
        }
        let opt_witness = self.arena.alloc(Ty::Constr {
            stamp: builtin_stamps::OPTION,
            display_name: String::from("option"),
            args: vec![witness],
        });
        let str_list = self.arena.alloc(Ty::Constr {
            stamp: builtin_stamps::LIST,
            display_name: String::from("list"),
            args: vec![t_str],
        });
        let inner_pair = self
            .arena
            .alloc(Ty::Tuple(vec![(None, opt_witness), (None, str_list)]));
        self.arena
            .alloc(Ty::Tuple(vec![(None, inner_pair), (None, t_str)]))
    }

    /// Scans OCaml `Printf`/`Format` conversion specifiers in `bytes`, returning ordered argument [`TypeId`]s.
    ///
    /// # Arguments
    /// * `bytes` - Format string bytes.
    /// * `b_ty` - Channel/formatter `'b` [`TypeId`].
    /// * `c_ty` - Printer return `'c` [`TypeId`].
    ///
    /// # Returns
    /// Ordered conversion argument [`TypeId`] vector.
    fn collect_format_spec_arg_types(
        &mut self,
        bytes: &[u8],
        b_ty: TypeId,
        c_ty: TypeId,
    ) -> Vec<TypeId> {
        let mut args = Vec::new();
        let mut i = 0_usize;
        while let Some(&ch) = bytes.get(i) {
            if ch == b'@' {
                i = i.saturating_add(if bytes.get(i.saturating_add(1)).is_some() {
                    2
                } else {
                    1
                });
                continue;
            }
            if ch != b'%' {
                i = i.saturating_add(1);
                continue;
            }
            i = skip_format_flags_and_width(self.arena, bytes, i.saturating_add(1), &mut args);
            let Some(&conv) = bytes.get(i) else {
                break;
            };
            i = self.push_format_conv_arg(bytes, i, conv, b_ty, c_ty, &mut args);
        }
        args
    }

    /// Appends argument types for conversion byte `conv` at `idx` and returns the next scan offset.
    ///
    /// # Arguments
    /// * `bytes` - Format string bytes.
    /// * `idx` - Index of `conv`.
    /// * `conv` - Conversion specifier byte.
    /// * `b_ty` - Channel/formatter `'b` [`TypeId`].
    /// * `c_ty` - Printer return `'c` [`TypeId`].
    /// * `args` - Output argument [`TypeId`] accumulator.
    ///
    /// # Returns
    /// Next byte index after the conversion specifier.
    fn push_format_conv_arg(
        &mut self,
        bytes: &[u8],
        idx: usize,
        conv: u8,
        b_ty: TypeId,
        c_ty: TypeId,
        args: &mut Vec<TypeId>,
    ) -> usize {
        match conv {
            b'd' | b'i' | b'u' | b'x' | b'X' | b'o' => {
                args.push(self.arena.alloc(Ty::Prim(PrimTy::Int)));
                idx.saturating_add(1)
            }
            b's' | b'S' => {
                args.push(self.arena.alloc(Ty::Prim(PrimTy::String)));
                idx.saturating_add(1)
            }
            b'c' | b'C' => {
                args.push(self.arena.alloc(Ty::Prim(PrimTy::Char)));
                idx.saturating_add(1)
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' | b'h' | b'H' => {
                args.push(self.arena.alloc(Ty::Prim(PrimTy::Float)));
                idx.saturating_add(1)
            }
            b'b' | b'B' => {
                args.push(self.arena.alloc(Ty::Prim(PrimTy::Bool)));
                idx.saturating_add(1)
            }
            b'l' => {
                args.push(self.arena.alloc(Ty::Prim(PrimTy::Int32)));
                idx.saturating_add(
                    usize::from(bytes.get(idx.saturating_add(1)).is_some()).saturating_add(1),
                )
            }
            b'L' => {
                args.push(self.arena.alloc(Ty::Prim(PrimTy::Int64)));
                idx.saturating_add(
                    usize::from(bytes.get(idx.saturating_add(1)).is_some()).saturating_add(1),
                )
            }
            b'n' => {
                args.push(self.arena.alloc(Ty::Prim(PrimTy::Nativeint)));
                idx.saturating_add(
                    usize::from(bytes.get(idx.saturating_add(1)).is_some()).saturating_add(1),
                )
            }
            b'a' => {
                let (_, x_ty) = self.arena.fresh_var(self.level);
                let step = self.arena.alloc(Ty::Arrow {
                    label: ParamLabel::Nolabel,
                    domain: x_ty,
                    codomain: c_ty,
                });
                let printer = self.arena.alloc(Ty::Arrow {
                    label: ParamLabel::Nolabel,
                    domain: b_ty,
                    codomain: step,
                });
                args.push(printer);
                args.push(x_ty);
                idx.saturating_add(1)
            }
            b't' => {
                let thunk = self.arena.alloc(Ty::Arrow {
                    label: ParamLabel::Nolabel,
                    domain: b_ty,
                    codomain: c_ty,
                });
                args.push(thunk);
                idx.saturating_add(1)
            }
            _ => idx.saturating_add(1),
        }
    }

    /// Checks a `let [rec] b1 and b2` binding group, returning generalized `(name, TypeScheme)` pairs.
    ///
    /// Supports polymorphic recursion (`let rec f : 'a. 'a nested -> int = ...`), locally abstract
    /// annotations (`let f : type a. a -> a = ...`), and Garrigue's relaxed value restriction!
    ///
    /// # Arguments
    /// * `rec_flag` - `NonRecursive` vs `Recursive`.
    /// * `bindings` - [`LetBinding`] slice.
    ///
    /// # Returns
    /// Vector of `(bound_name, generalized_scheme)` pairs.
    ///
    /// # Errors
    /// Returns [`OlangError`] on ill-typed bindings, unsafe `let rec` cycles, or escaping GADT skolems.
    pub fn check_let_bindings(
        &mut self,
        rec_flag: RecFlag,
        bindings: &[LetBinding],
    ) -> OlangResult<Vec<(String, TypeScheme)>> {
        if rec_flag == RecFlag::Recursive {
            verify_let_rec_safety(self.ast, bindings, self.source_map)?;
        }
        let outer_lvl = self.level;
        let inner_lvl = outer_lvl.next_nested();

        // Pre-bind recursive slots (including explicit `'a. ...` polymorphic recursion schemes!).
        let mut pre_slots: Vec<(PatBindings, Option<TypeScheme>)> =
            Vec::with_capacity(bindings.len());
        if rec_flag == RecFlag::Recursive {
            self.level = inner_lvl;
            for b in bindings {
                let poly_scheme_opt = match &b.ty_constraint {
                    Some(LetTypeConstraint::Poly { vars, ty }) => {
                        self.type_var_env.clear();
                        Some(self.lower_poly_scheme(vars, *ty)?)
                    }
                    Some(LetTypeConstraint::LocallyAbstract { types, ty }) => {
                        self.type_var_env.clear();
                        self.env.push_scope();
                        let mut qvars = Vec::with_capacity(types.len());
                        for tname in types {
                            let (v, vty) = self.arena.fresh_var(TypeLevel::new(u32::MAX));
                            self.env.insert_rigid_type(tname.as_str(), vty);
                            qvars.push(v);
                        }
                        let bty = self.lower_type_expr(*ty)?;
                        self.env.pop_scope();
                        Some(TypeScheme {
                            vars: qvars,
                            body: bty,
                        })
                    }
                    _ => None,
                };
                if let Some(scheme) = poly_scheme_opt {
                    let pb = self.check_pattern(b.pat, scheme.body, None)?;
                    for (name, &(_, sym)) in &pb.vars {
                        self.env
                            .insert_value(name.clone(), scheme.clone(), Some(sym));
                    }
                    pre_slots.push((pb, Some(scheme)));
                    continue;
                }
                let (_, slot_ty) = self.arena.fresh_var(inner_lvl);
                let pb = self.check_pattern(b.pat, slot_ty, None)?;
                self.commit_pat_bindings(&pb);
                pre_slots.push((pb, None));
            }
            self.level = outer_lvl;
        }

        let mut evaluated = Vec::with_capacity(bindings.len());
        for (idx, b) in bindings.iter().enumerate() {
            self.level = inner_lvl;
            self.type_var_env.clear();
            let rhs_ty = self.check_single_let_rhs(b)?;
            self.level = outer_lvl;

            let exp = classify_expansiveness(self.ast, b.expr, !b.params.is_empty())?;
            if let Some((pb, Some(poly_scheme))) = pre_slots.get(idx) {
                for (name, &(_, sym)) in &pb.vars {
                    self.symbols.update_scheme(sym, poly_scheme.clone());
                    self.env
                        .insert_value(name.clone(), poly_scheme.clone(), Some(sym));
                    evaluated.push((name.clone(), poly_scheme.clone()));
                }
            } else if let Some((pb, None)) = pre_slots.get(idx) {
                let site = span_to_site(self.source_map, b.span);
                if let Some((_, &(slot_ty, _))) = pb.vars.iter().next() {
                    unify(self.arena, rhs_ty, slot_ty, UnifyMode::Standard, &site)?;
                }
                for (name, &(vty, sym)) in &pb.vars {
                    let scheme = generalize(self.arena, vty, outer_lvl, exp)?;
                    self.symbols.update_scheme(sym, scheme.clone());
                    self.env
                        .insert_value(name.clone(), scheme.clone(), Some(sym));
                    evaluated.push((name.clone(), scheme));
                }
            } else {
                let pb = self.check_pattern(b.pat, rhs_ty, None)?;
                for (name, &(vty, sym)) in &pb.vars {
                    let scheme = generalize(self.arena, vty, outer_lvl, exp)?;
                    self.symbols.update_scheme(sym, scheme.clone());
                    self.env
                        .insert_value(name.clone(), scheme.clone(), Some(sym));
                    evaluated.push((name.clone(), scheme));
                }
            }
        }
        Ok(evaluated)
    }

    /// Evaluates the parameters, optional constraint, and body of one [`LetBinding`].
    ///
    /// # Arguments
    /// * `b` - Surface [`LetBinding`].
    ///
    /// # Returns
    /// Inferred [`TypeId`] of the entire binding value/function.
    ///
    /// # Errors
    /// Returns [`OlangError`] on body mismatch or escaping GADT existential skolems.
    fn check_single_let_rhs(&mut self, b: &LetBinding) -> OlangResult<TypeId> {
        let saved_depth = self.scope_depth;
        let inner_depth = saved_depth.saturating_add(1);
        self.scope_depth = inner_depth;
        self.env.push_scope();

        if let Some(LetTypeConstraint::LocallyAbstract { types, ty }) = &b.ty_constraint {
            let param_snap = self.arena.snapshot();
            let _ = bind_locally_abstract_types(self.arena, self.env, types, inner_depth);
            let annot_ty = self.lower_type_expr(*ty)?;
            let val_ty = self.check_params_and_body(&b.params, b.expr, Some(annot_ty), b.span)?;
            let site = span_to_site(self.source_map, b.span);
            unify(self.arena, val_ty, annot_ty, UnifyMode::Standard, &site)?;
            self.arena.rollback_skolems_only(param_snap);
            self.env.pop_scope();
            self.scope_depth = saved_depth;
            check_no_scope_escape(
                self.arena,
                val_ty,
                inner_depth,
                self.source_map,
                self.ast.get(b.expr)?.span,
            )?;
            let fresh_out =
                self.arena
                    .unskolemize_locally_abstract(annot_ty, inner_depth, self.level)?;
            return Ok(fresh_out);
        }

        if let Some(LetTypeConstraint::Poly { vars, ty }) = &b.ty_constraint {
            let mut rigid_map = BTreeMap::new();
            for vname in vars {
                let (_, sk_ty) = self.arena.fresh_skolem(
                    vname,
                    inner_depth,
                    crate::types::SkolemOrigin::PolyCheck,
                );
                rigid_map.insert(vname.clone(), sk_ty);
            }
            self.type_var_env = rigid_map;
            let rigid_annot = self.lower_type_expr(*ty)?;
            let val_ty =
                self.check_params_and_body(&b.params, b.expr, Some(rigid_annot), b.span)?;
            let site = span_to_site(self.source_map, b.span);
            unify(self.arena, val_ty, rigid_annot, UnifyMode::Standard, &site)?;
            self.env.pop_scope();
            self.scope_depth = saved_depth;
            self.type_var_env.clear();
            let fresh_annot = self.lower_type_expr(*ty)?;
            return Ok(fresh_annot);
        }

        let expected_opt = match &b.ty_constraint {
            Some(LetTypeConstraint::Simple(tid)) if b.params.is_empty() => {
                Some(self.lower_type_expr(*tid)?)
            }
            _ => None,
        };
        let param_snap = self.arena.snapshot();
        let val_ty = self.check_params_and_body(&b.params, b.expr, expected_opt, b.span)?;
        let final_ty = match &b.ty_constraint {
            Some(LetTypeConstraint::Simple(tid)) => {
                let annot = expected_opt.map_or_else(|| self.lower_type_expr(*tid), Ok)?;
                let site = span_to_site(self.source_map, b.span);
                if b.params.is_empty() {
                    unify(self.arena, val_ty, annot, UnifyMode::Standard, &site)?;
                    annot
                } else {
                    let arrow_cnt = b
                        .params
                        .iter()
                        .filter(|p| !matches!(p, FuncParam::NewType(_)))
                        .count();
                    let ret = peel_arrow_codomain(self.arena, val_ty, arrow_cnt)?;
                    unify(self.arena, ret, annot, UnifyMode::Standard, &site)?;
                    val_ty
                }
            }
            Some(LetTypeConstraint::Coerce { ground, target }) => {
                let site = span_to_site(self.source_map, b.span);
                if let Some(gid) = ground {
                    let gty = self.lower_type_expr(*gid)?;
                    unify(self.arena, val_ty, gty, UnifyMode::Standard, &site)?;
                }
                let tty = self.lower_type_expr(*target)?;
                check_subtype(self.arena, val_ty, tty, &site)?;
                tty
            }
            Some(LetTypeConstraint::Poly { .. } | LetTypeConstraint::LocallyAbstract { .. })
            | None => val_ty,
        };

        self.arena.rollback_skolems_only(param_snap);
        self.env.pop_scope();
        self.scope_depth = saved_depth;
        check_no_scope_escape(
            self.arena,
            final_ty,
            inner_depth,
            self.source_map,
            self.ast.get(b.expr)?.span,
        )?;
        self.arena
            .unskolemize_locally_abstract(final_ty, inner_depth, self.level)
    }

    /// Checks a parameter list `params` followed by `body`, constructing `Arrow` / `ModArrow` types!
    ///
    /// # Arguments
    /// * `params` - [`FuncParam`] slice.
    /// * `body` - Function body [`ExprId`].
    /// * `expected` - Optional expected [`TypeId`] for the whole function/expression.
    /// * `span` - Enclosing [`SourceSpan`].
    ///
    /// # Returns
    /// Constructed [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on parameter or body type errors.
    pub fn check_params_and_body(
        &mut self,
        params: &[FuncParam],
        body: ExprId,
        expected: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        if params.is_empty() {
            return self.check_expr(body, expected);
        }
        let mut cur_expected = expected;
        let mut steps: Vec<ParamArrowStep> = Vec::with_capacity(params.len());
        let site = span_to_site(self.source_map, span);

        for param in params {
            match param {
                FuncParam::NewType(names) => {
                    let _ =
                        bind_locally_abstract_types(self.arena, self.env, names, self.scope_depth);
                }
                FuncParam::Module { name, sig_ty } => {
                    let sid = check_mod_type(self, *sig_ty)?;
                    let p_stamp = self.arena.fresh_stamp();
                    if let Some(uname) = name {
                        self.env.insert_module(uname.as_str(), p_stamp, sid, None);
                    }
                    cur_expected = None;
                    steps.push(ParamArrowStep::Mod {
                        name: name.clone(),
                        stamp: p_stamp,
                        sig_id: sid,
                    });
                }
                FuncParam::Val {
                    label,
                    default,
                    pat,
                } => {
                    let (lbl, dom) = self.bind_val_param(label, *default, *pat)?;
                    if let Some(exp) = cur_expected {
                        let root = self.arena.repr(exp)?;
                        if let Ty::Arrow {
                            label: elbl,
                            domain: edom,
                            codomain: ecod,
                        } = self.arena.get(root)?.clone()
                            && labels_equal(&lbl, &elbl)
                        {
                            unify(self.arena, dom, edom, UnifyMode::Standard, &site)?;
                            cur_expected = Some(ecod);
                        } else {
                            cur_expected = None;
                        }
                    }
                    steps.push(ParamArrowStep::Val { label: lbl, dom });
                }
            }
        }

        let body_ty = self.check_expr(body, cur_expected)?;
        let mut acc = body_ty;
        for step in steps.into_iter().rev() {
            acc = match step {
                ParamArrowStep::Val { label, dom } => self.arena.alloc(Ty::Arrow {
                    label,
                    domain: dom,
                    codomain: acc,
                }),
                ParamArrowStep::Mod {
                    name,
                    stamp,
                    sig_id,
                } => self.arena.alloc(Ty::ModArrow {
                    param_name: name,
                    param_stamp: stamp,
                    sig_id,
                    codomain: acc,
                }),
            };
        }
        Ok(acc)
    }

    /// Type-checks a surface [`ExprId`], recording its [`TypeId`] in `self.expr_types`.
    ///
    /// # Arguments
    /// * `expr_id` - Surface [`ExprId`].
    /// * `expected` - Optional bidirectional expected [`TypeId`].
    ///
    /// # Returns
    /// Inferred [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on name, type, GADT escape, row, or pattern errors.
    pub fn check_expr(&mut self, expr_id: ExprId, expected: Option<TypeId>) -> OlangResult<TypeId> {
        let node = self.ast.get(expr_id)?.clone();
        let ty = self.check_expr_kind(&node.kind, node.span, expected)?;
        self.expr_types.insert(expr_id, ty);
        Ok(ty)
    }

    /// Dispatches expression type-checking over [`Expr`] variants.
    ///
    /// # Arguments
    /// * `kind` - Surface [`Expr`].
    /// * `span` - Expression [`SourceSpan`].
    /// * `expected` - Optional expected [`TypeId`].
    ///
    /// # Returns
    /// Inferred [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on semantic errors.
    fn check_expr_kind(
        &mut self,
        kind: &Expr,
        span: SourceSpan,
        expected: Option<TypeId>,
    ) -> OlangResult<TypeId> {
        match kind {
            Expr::Ident(qval) => self.check_ident_expr(qval, span, expected),
            Expr::Constant(c) => self.check_constant_expr(c, expected),
            Expr::Let {
                rec_flag,
                bindings,
                body,
            } => self.check_let_expr(*rec_flag, bindings, *body, expected),
            Expr::LetOp {
                let_op,
                first,
                ands,
                body,
            } => self.check_let_op_expr(let_op, first, ands, *body, span),
            Expr::LetLocalItem { item, body } => check_let_local_item(self, item, *body, expected),
            Expr::Function(fn_expr) => self.check_function_expr(fn_expr, expected, span),
            Expr::Apply { func, args } => self.check_apply_expr(*func, args, span),
            Expr::Match { scrutinee, arms } => {
                let scrut_ty = self.check_expr(*scrutinee, None)?;
                self.check_match_arms(scrut_ty, arms, expected, span, true)
            }
            Expr::Try { body, arms } => self.check_try_expr(*body, arms, expected, span),
            Expr::Tuple(items) => self.check_tuple_expr(items, expected),
            Expr::Construct { ctor, arg } => self.check_construct_expr(ctor, *arg, expected, span),
            Expr::PolyVariant { tag, arg } => {
                self.check_poly_variant_expr(tag.as_str(), *arg, span)
            }
            Expr::Record { base, fields } => {
                self.check_record_expr(*base, fields, expected, span, None)
            }
            Expr::Field { base, field } => self.check_field_proj_expr(*base, field, span),
            Expr::SetField { base, field, value } => {
                self.check_set_field_expr(*base, field, *value, span)
            }
            Expr::Index {
                bracket,
                base,
                indices,
                assign,
                ..
            } => self.check_index_expr(*bracket, *base, indices, *assign, span),
            Expr::AtomicLoc { base, field } => check_atomic_loc_expr(self, *base, field, span),
            Expr::Array { kind, elems } => check_array_expr(self, *kind, elems, expected, span),
            Expr::IfThenElse {
                cond,
                then_br,
                else_br,
            } => self.check_if_expr(*cond, *then_br, *else_br, expected, span),
            Expr::Sequence { first, second } => {
                let _ = self.check_expr(*first, None)?;
                self.check_expr(*second, expected)
            }
            Expr::While { cond, body } => self.check_while_expr(*cond, *body, span),
            Expr::For {
                var,
                start,
                finish,
                body,
                ..
            } => self.check_for_expr(var.as_ref(), *start, *finish, *body, span),
            Expr::Constraint { expr, ty } => self.check_constraint_expr(*expr, *ty, span),
            Expr::Coerce {
                expr,
                ground,
                target,
            } => self.check_coerce_expr(*expr, *ground, *target, span),
            Expr::SendMethod { recv, method_name } => {
                self.check_send_method_expr(*recv, method_name.as_str(), span)
            }
            Expr::NewInstance(qcls) => check_new_instance(self, qcls, span),
            Expr::SetInstVar { name, value } => {
                self.check_set_inst_var_expr(name.as_str(), *value, span)
            }
            Expr::CloneObject(updates) => self.check_clone_object_expr(updates, span),
            Expr::ImmediateObject(obody) => check_immediate_object(self, obody, span),
            Expr::PackModule { expr, sig_ty } => {
                self.check_pack_module_expr(*expr, sig_ty.as_ref(), expected, span)
            }
            Expr::Assert(cond) => self.check_assert_expr(*cond, span),
            Expr::Lazy(inner) => self.check_lazy_expr(*inner),
            Expr::Attributed { expr, .. } => self.check_expr(*expr, expected),
            Expr::Extension { .. } => Ok(self.arena.fresh_var(self.level).1),
        }
    }

    /// Checks a value identifier reference `qval`, instantiating outer schemes and `Ty::Poly` parameters.
    ///
    /// # Arguments
    /// * `qval` - Qualified [`ValueName`].
    /// * `span` - Reference [`SourceSpan`].
    /// * `expected` - Optional expected [`TypeId`].
    ///
    /// # Returns
    /// Instantiated [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if unbound.
    fn check_ident_expr(
        &mut self,
        qval: &QualIdent<ValueName>,
        span: SourceSpan,
        expected: Option<TypeId>,
    ) -> OlangResult<TypeId> {
        let scheme =
            self.env
                .resolve_value(self.arena, qval, self.source_map, span, self.symbols)?;
        let inst = self.arena.instantiate(&scheme, self.level)?;
        let root = self.arena.repr(inst)?;
        if let Ty::Poly(inner_poly) = self.arena.get(root)?.clone() {
            let keep_poly = if let Some(exp) = expected {
                let eroot = self.arena.repr(exp)?;
                matches!(self.arena.get(eroot)?, Ty::Poly(_))
            } else {
                false
            };
            if !keep_poly {
                return self.arena.instantiate(&inner_poly, self.level);
            }
        }
        Ok(inst)
    }

    /// Checks a `let [rec] ... in body` expression.
    ///
    /// # Arguments
    /// * `rec_flag` - `Recursive` vs `NonRecursive`.
    /// * `bindings` - [`LetBinding`] slice.
    /// * `body` - Continuation [`ExprId`].
    /// * `expected` - Optional expected [`TypeId`].
    ///
    /// # Returns
    /// Body [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on binding or body errors.
    fn check_let_expr(
        &mut self,
        rec_flag: RecFlag,
        bindings: &[LetBinding],
        body: ExprId,
        expected: Option<TypeId>,
    ) -> OlangResult<TypeId> {
        self.env.push_scope();
        let bind_res = self.check_let_bindings(rec_flag, bindings);
        if let Err(err) = bind_res {
            self.env.pop_scope();
            return Err(err);
        }
        let res = self.check_expr(body, expected);
        self.env.pop_scope();
        res
    }

    /// Checks `try body with arms`.
    ///
    /// # Arguments
    /// * `body` - Protected [`ExprId`].
    /// * `arms` - Exception [`MatchArm`] slice.
    /// * `expected` - Optional expected [`TypeId`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// Unified result [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on mismatch.
    fn check_try_expr(
        &mut self,
        body: ExprId,
        arms: &[MatchArm],
        expected: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let body_ty = self.check_expr(body, expected)?;
        let exn_ty = self.arena.alloc(Ty::Prim(PrimTy::Exn));
        let arm_ty = self.check_match_arms(exn_ty, arms, Some(body_ty), span, false)?;
        let site = span_to_site(self.source_map, span);
        unify(self.arena, arm_ty, body_ty, UnifyMode::Standard, &site)?;
        Ok(body_ty)
    }

    /// Checks `(expr : ty)` type constraint expressions.
    ///
    /// # Arguments
    /// * `expr` - Constrained [`ExprId`].
    /// * `ty` - Annotation [`TypeExprId`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// Annotation [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on type mismatch.
    fn check_constraint_expr(
        &mut self,
        expr: ExprId,
        ty: TypeExprId,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let annot = self.lower_type_expr(ty)?;
        let actual = self.check_expr(expr, Some(annot))?;
        let site = span_to_site(self.source_map, span);
        unify(self.arena, actual, annot, UnifyMode::Standard, &site)?;
        Ok(annot)
    }

    /// Checks `(expr [: ground] :> target)` explicit subtyping coercions.
    ///
    /// # Arguments
    /// * `expr` - Coerced [`ExprId`].
    /// * `ground` - Optional ground [`TypeExprId`].
    /// * `target` - Target supertype [`TypeExprId`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// Target [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `expr` is not a subtype of `target`.
    fn check_coerce_expr(
        &mut self,
        expr: ExprId,
        ground: Option<TypeExprId>,
        target: TypeExprId,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let site = span_to_site(self.source_map, span);
        let actual = self.check_expr(expr, None)?;
        if let Some(gid) = ground {
            let gty = self.lower_type_expr(gid)?;
            unify(self.arena, actual, gty, UnifyMode::Standard, &site)?;
        }
        let tty = self.lower_type_expr(target)?;
        check_subtype(self.arena, actual, tty, &site)?;
        Ok(tty)
    }

    /// Checks `{< f = v >}` functional object cloning expressions.
    ///
    /// # Arguments
    /// * `updates` - `(LowerIdent, ExprId)` slice.
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// Enclosing `self` [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on instance variable type mismatch.
    fn check_clone_object_expr(
        &mut self,
        updates: &[(LowerIdent, ExprId)],
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let site = span_to_site(self.source_map, span);
        for (iname, uexpr) in updates {
            if let Some((ivar_ty, _, _)) = self.env.lookup_inst_var(iname.as_str()) {
                let uty = self.check_expr(*uexpr, Some(ivar_ty))?;
                unify(self.arena, uty, ivar_ty, UnifyMode::Standard, &site)?;
            } else {
                let _ = self.check_expr(*uexpr, None)?;
            }
        }
        Ok(self
            .active_self_ty
            .unwrap_or_else(|| self.arena.fresh_var(self.level).1))
    }

    /// Checks `assert cond` (`assert false` diverges with polymorphic `'a`, else returns `unit`).
    ///
    /// # Arguments
    /// * `cond` - Condition [`ExprId`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// `'a` for `assert false` or `unit`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `cond` is not `bool`.
    fn check_assert_expr(&mut self, cond: ExprId, span: SourceSpan) -> OlangResult<TypeId> {
        let bty = self.arena.alloc(Ty::Prim(PrimTy::Bool));
        let cty = self.check_expr(cond, Some(bty))?;
        let site = span_to_site(self.source_map, span);
        unify(self.arena, cty, bty, UnifyMode::Standard, &site)?;
        if matches!(
            self.ast.get(cond)?.kind,
            Expr::Constant(Constant::Bool(olang_syntax::ast::BoolLit::False))
        ) {
            return Ok(self.arena.fresh_var(self.level).1);
        }
        Ok(self.arena.alloc(Ty::Prim(PrimTy::Unit)))
    }

    /// Checks `lazy inner` expressions (`'a lazy_t`).
    ///
    /// # Arguments
    /// * `inner` - Thunk [`ExprId`].
    ///
    /// # Returns
    /// `'a lazy_t` [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on inner expression errors.
    fn check_lazy_expr(&mut self, inner: ExprId) -> OlangResult<TypeId> {
        let vty = self.check_expr(inner, None)?;
        Ok(self.arena.alloc(Ty::Constr {
            stamp: builtin_stamps::LAZY_T,
            display_name: String::from("lazy_t"),
            args: vec![vty],
        }))
    }

    /// Checks `while cond do body done` loop expressions.
    ///
    /// # Arguments
    /// * `cond` - Loop condition [`ExprId`].
    /// * `body` - Loop body [`ExprId`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// `unit` [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `cond` does not unify with `bool`.
    fn check_while_expr(
        &mut self,
        cond: ExprId,
        body: ExprId,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let bty = self.arena.alloc(Ty::Prim(PrimTy::Bool));
        let cty = self.check_expr(cond, Some(bty))?;
        let site = span_to_site(self.source_map, span);
        unify(self.arena, cty, bty, UnifyMode::Standard, &site)?;
        let _ = self.check_expr(body, None)?;
        Ok(self.arena.alloc(Ty::Prim(PrimTy::Unit)))
    }

    /// Checks `for var = start to/downto finish do body done` loop expressions.
    ///
    /// # Arguments
    /// * `var` - Optional loop index [`LowerIdent`].
    /// * `start` - Lower/initial bound [`ExprId`].
    /// * `finish` - Upper/terminal bound [`ExprId`].
    /// * `body` - Loop body [`ExprId`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// `unit` [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if bounds do not unify with `int`.
    fn check_for_expr(
        &mut self,
        var: Option<&LowerIdent>,
        start: ExprId,
        finish: ExprId,
        body: ExprId,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let ity = self.arena.alloc(Ty::Prim(PrimTy::Int));
        let sty = self.check_expr(start, Some(ity))?;
        let fty = self.check_expr(finish, Some(ity))?;
        let site = span_to_site(self.source_map, span);
        unify(self.arena, sty, ity, UnifyMode::Standard, &site)?;
        unify(self.arena, fty, ity, UnifyMode::Standard, &site)?;
        self.env.push_scope();
        if let Some(v) = var {
            self.env
                .insert_value(v.as_str(), TypeScheme::mono(ity), None);
        }
        let res = self.check_expr(body, None);
        self.env.pop_scope();
        let _ = res?;
        Ok(self.arena.alloc(Ty::Prim(PrimTy::Unit)))
    }

    /// Checks `recv#method_name` object method dispatch.
    ///
    /// # Arguments
    /// * `recv` - Receiver [`ExprId`].
    /// * `method_name` - Method identifier.
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// Method return [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `recv` lacks `method_name`.
    fn check_send_method_expr(
        &mut self,
        recv: ExprId,
        method_name: &str,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let recv_ty = self.check_expr(recv, None)?;
        let (_, res_ty) = self.arena.fresh_var(self.level);
        let mut req = BTreeMap::new();
        req.insert(
            method_name.to_owned(),
            ObjMethodEntry {
                ty: res_ty,
                visibility: PrivateFlag::Public,
            },
        );
        let (_, req_obj) = self.arena.alloc_obj_row(ObjRowState {
            methods: req,
            open_flag: ClosedFlag::Open,
            link: None,
            level: self.level,
        });
        let site = span_to_site(self.source_map, span);
        unify(self.arena, recv_ty, req_obj, UnifyMode::Standard, &site)?;
        let resolved_res = self.arena.repr(res_ty)?;
        if let Ty::Poly(scheme) = self.arena.get(resolved_res)?.clone() {
            return self.arena.instantiate(&scheme, self.level);
        }
        Ok(res_ty)
    }

    /// Checks `ivar <- value` mutable object instance variable mutation.
    ///
    /// # Arguments
    /// * `name` - Instance variable name.
    /// * `value` - Assigned [`ExprId`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// `unit` [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `name` is unbound or immutable.
    fn check_set_inst_var_expr(
        &mut self,
        name: &str,
        value: ExprId,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let Some((ivar_ty, mf, _)) = self.env.lookup_inst_var(name) else {
            return Err(crate::resolve::name_err(
                self.source_map,
                span,
                name,
                "ivar",
                "unbound instance variable",
            ));
        };
        if mf == MutableFlag::Immutable {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::TypeMismatch {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                expected_ty: String::from("mutable instance variable"),
                actual_ty: name.to_owned(),
                detail: String::from("cannot mutate immutable instance variable"),
            });
        }
        let vty = self.check_expr(value, Some(ivar_ty))?;
        let site = span_to_site(self.source_map, span);
        unify(self.arena, vty, ivar_ty, UnifyMode::Standard, &site)?;
        Ok(self.arena.alloc(Ty::Prim(PrimTy::Unit)))
    }

    /// Checks `(module M [: S])` first-class module packing.
    ///
    /// # Arguments
    /// * `expr` - Packed [`olang_types::compiler::ModExprId`].
    /// * `sig_ty` - Optional [`PackageType`].
    /// * `expected` - Optional expected [`TypeId`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// [`Ty::Package`] [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on signature mismatch.
    fn check_pack_module_expr(
        &mut self,
        expr: olang_types::compiler::ModExprId,
        sig_ty: Option<&PackageType>,
        expected: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let (_, impl_sig, _) = check_mod_expr(self, expr)?;
        if let Some(pkg) = sig_ty {
            let (pkg_ty, sig_id) = self.lower_package_type_with_sig(pkg, span)?;
            let _ = crate::modules::check_sig_subsumption(self, impl_sig, sig_id, span)?;
            return Ok(pkg_ty);
        }
        if let Some(exp_ty) = expected {
            let root = self.arena.repr(exp_ty)?;
            if let Ty::Package {
                sig_id,
                constraints,
                ..
            } = self.arena.get(root)?.clone()
            {
                let refined_sig = crate::modules::apply_package_constraints_to_sig(
                    self.arena,
                    sig_id,
                    &constraints,
                )?;
                let _ = crate::modules::check_sig_subsumption(self, impl_sig, refined_sig, span)?;
                return Ok(root);
            }
        }
        Ok(self.arena.alloc(Ty::Package {
            sig_name: String::from("$anon"),
            sig_id: impl_sig,
            constraints: Vec::new(),
        }))
    }

    /// Checks `fun params [: ret] -> body` or `function | arms`.
    ///
    /// # Arguments
    /// * `fn_expr` - Surface [`FunctionExpr`].
    /// * `expected` - Optional expected [`TypeId`].
    /// * `span` - Enclosing [`SourceSpan`].
    ///
    /// # Returns
    /// Function arrow [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on arm or body type errors.
    fn check_function_expr(
        &mut self,
        fn_expr: &FunctionExpr,
        expected: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let saved_depth = self.scope_depth;
        self.scope_depth = saved_depth.saturating_add(1);
        self.env.push_scope();
        let res = match fn_expr {
            FunctionExpr::Fun {
                params,
                ret_ty,
                body,
            } => {
                let param_snap = self.arena.snapshot();
                let fty = self.check_params_and_body(params, *body, expected, span)?;
                if let Some(rt_id) = ret_ty {
                    let annot = self.lower_type_expr(*rt_id)?;
                    let arrow_cnt = params
                        .iter()
                        .filter(|p| !matches!(p, FuncParam::NewType(_)))
                        .count();
                    let cod = peel_arrow_codomain(self.arena, fty, arrow_cnt)?;
                    let site = span_to_site(self.source_map, span);
                    unify(self.arena, cod, annot, UnifyMode::Standard, &site)?;
                }
                self.arena.rollback_skolems_only(param_snap);
                check_no_scope_escape(
                    self.arena,
                    fty,
                    self.scope_depth,
                    self.source_map,
                    self.ast.get(*body)?.span,
                )?;
                self.arena
                    .unskolemize_locally_abstract(fty, self.scope_depth, self.level)
            }
            FunctionExpr::Cases(arms) => {
                let (_, dom_ty) = self.arena.fresh_var(self.level);
                let mut exp_res = None;
                if let Some(exp) = expected {
                    let root = self.arena.repr(exp)?;
                    if let Ty::Arrow {
                        domain: ed,
                        codomain: ec,
                        ..
                    } = self.arena.get(root)?.clone()
                    {
                        let site = span_to_site(self.source_map, span);
                        unify(self.arena, dom_ty, ed, UnifyMode::Standard, &site)?;
                        exp_res = Some(ec);
                    }
                }
                let cod_ty = self.check_match_arms(dom_ty, arms, exp_res, span, true)?;
                Ok(arr(self.arena, dom_ty, cod_ty))
            }
        };
        self.env.pop_scope();
        self.scope_depth = saved_depth;
        res
    }

    /// Checks function application `func arg1 ... argN`, supporting labeled/optional argument
    /// commutation, OCaml 5.5 higher-rank polymorphic parameters, and OCaml 5.5 `(module A)` calls!
    ///
    /// # Arguments
    /// * `func` - Callee [`ExprId`].
    /// * `args` - [`CallArg`] slice.
    /// * `span` - Call [`SourceSpan`].
    ///
    /// # Returns
    /// Result [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on argument type or module signature mismatch.
    fn check_apply_expr(
        &mut self,
        func: ExprId,
        args: &[CallArg],
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        if let [single_arg] = args
            && matches!(single_arg.label, ParamLabel::Nolabel)
            && let Expr::Ident(qv) = &self.ast.get(func)?.kind
            && qv.module_path.is_none()
            && matches!(value_name_key(&qv.name).as_str(), "~-" | "~+" | "-")
            && let Expr::Constant(c) = &self.ast.get(single_arg.expr)?.kind
            && matches!(
                c,
                Constant::Float(_)
                    | Constant::Int(
                        _,
                        IntSuffix::Int32 | IntSuffix::Int64 | IntSuffix::NativeInt
                    )
            )
        {
            return self.check_expr(single_arg.expr, None);
        }
        let mut cur_fn_ty = self.check_expr(func, None)?;
        let mut remaining: Vec<CallArg> = args.to_vec();

        while !remaining.is_empty() {
            let Some(next_fn_ty) = self.step_apply_arg(cur_fn_ty, &mut remaining, span)? else {
                break;
            };
            cur_fn_ty = next_fn_ty;
        }

        if args.iter().any(|a| matches!(a.label, ParamLabel::Nolabel)) {
            loop {
                let root = self.arena.repr(cur_fn_ty)?;
                if let Ty::Arrow {
                    label: ParamLabel::Optional(_),
                    codomain,
                    ..
                } = self.arena.get(root)?.clone()
                {
                    cur_fn_ty = codomain;
                } else {
                    break;
                }
            }
        }
        Ok(cur_fn_ty)
    }

    /// Consumes one matching argument (or erases an omitted `?opt` parameter) from `remaining`.
    ///
    /// # Arguments
    /// * `cur_fn_ty` - Current callee [`TypeId`].
    /// * `remaining` - Mutable queue of unconsumed [`CallArg`]s.
    /// * `span` - Call [`SourceSpan`].
    ///
    /// # Returns
    /// `Ok(Some(next_fn_ty))` when a parameter step succeeded, or `Ok(None)` when partial application stops.
    ///
    /// # Errors
    /// Returns [`OlangError`] on argument mismatch.
    fn step_apply_arg(
        &mut self,
        cur_fn_ty: TypeId,
        remaining: &mut Vec<CallArg>,
        span: SourceSpan,
    ) -> OlangResult<Option<TypeId>> {
        let root = self.arena.repr(cur_fn_ty)?;
        let node = self.arena.get(root)?.clone();
        match node {
            Ty::ModArrow {
                param_stamp,
                sig_id,
                codomain,
                ..
            } => self.step_mod_arrow_arg(root, param_stamp, sig_id, codomain, remaining),
            Ty::Arrow {
                label: ParamLabel::Optional(opt_lbl),
                domain,
                codomain,
            } => self.step_optional_arg(&opt_lbl, domain, codomain, remaining),
            Ty::Arrow {
                label: ParamLabel::Labeled(req_lbl),
                domain,
                codomain,
            } => {
                let pos = remaining
                    .iter()
                    .position(|ca| matches!(&ca.label, ParamLabel::Labeled(l) if l == &req_lbl))
                    .unwrap_or(0);
                let matched = remaining.remove(pos);
                let arg_span = self.ast.get(matched.expr)?.span;
                let site = span_to_site(self.source_map, arg_span);
                if !matches!(&matched.label, ParamLabel::Labeled(l) if l == &req_lbl) {
                    return Err(site.mismatch(
                        self.arena,
                        domain,
                        root,
                        format!("expected labeled argument ~{}", req_lbl.as_str()),
                    ));
                }
                self.apply_single_value_arg(matched.expr, domain, arg_span)?;
                Ok(Some(codomain))
            }
            Ty::Arrow {
                label: ParamLabel::Nolabel,
                domain,
                codomain,
            } => {
                let pos = remaining
                    .iter()
                    .position(|ca| matches!(ca.label, ParamLabel::Nolabel))
                    .unwrap_or(0);
                let matched = remaining.remove(pos);
                let arg_span = self.ast.get(matched.expr)?.span;
                self.apply_single_value_arg(matched.expr, domain, arg_span)?;
                Ok(Some(codomain))
            }
            Ty::Var(_)
            | Ty::Prim(_)
            | Ty::Tuple(_)
            | Ty::Constr { .. }
            | Ty::Skolem(_)
            | Ty::Poly(_)
            | Ty::PolyVariant(_)
            | Ty::Object(_)
            | Ty::Package { .. } => {
                let call_arg = remaining.remove(0);
                let arg_ty = self.check_expr(call_arg.expr, None)?;
                let (_, res_ty) = self.arena.fresh_var(self.level);
                let expected_arrow = self.arena.alloc(Ty::Arrow {
                    label: call_arg.label,
                    domain: arg_ty,
                    codomain: res_ty,
                });
                let site = span_to_site(self.source_map, span);
                unify(
                    self.arena,
                    cur_fn_ty,
                    expected_arrow,
                    UnifyMode::Standard,
                    &site,
                )?;
                Ok(Some(res_ty))
            }
        }
    }

    /// Consumes a `(module M)` argument against an OCaml 5.5 [`Ty::ModArrow`] parameter.
    ///
    /// # Arguments
    /// * `root` - Callee [`TypeId`].
    /// * `param_stamp` - Formal module parameter [`StampId`].
    /// * `sig_id` - Required [`crate::types::SigId`].
    /// * `codomain` - Arrow result [`TypeId`].
    /// * `remaining` - Unconsumed [`CallArg`] queue.
    ///
    /// # Returns
    /// `Ok(Some(substituted_codomain))`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if the argument is not `(module M)` or fails `sig_id` subsumption.
    fn step_mod_arrow_arg(
        &mut self,
        root: TypeId,
        param_stamp: StampId,
        sig_id: crate::types::SigId,
        codomain: TypeId,
        remaining: &mut Vec<CallArg>,
    ) -> OlangResult<Option<TypeId>> {
        let call_arg = remaining.remove(0);
        let arg_span = self.ast.get(call_arg.expr)?.span;
        let (arg_stamp, arg_sig, arg_disp) = if let Expr::PackModule { expr: mod_expr, .. } =
            self.ast.get(call_arg.expr)?.kind.clone()
        {
            check_mod_expr(self, mod_expr)?
        } else {
            let expr_ty = self.check_expr(call_arg.expr, None)?;
            let eroot = self.arena.repr(expr_ty)?;
            let Ty::Package {
                sig_id: pkg_sig,
                constraints,
                sig_name,
            } = self.arena.get(eroot)?.clone()
            else {
                let site = span_to_site(self.source_map, arg_span);
                return Err(site.mismatch(
                    self.arena,
                    root,
                    codomain,
                    "expected (module M) argument for module-dependent parameter",
                ));
            };
            let refined =
                crate::modules::refine_unpacked_package_sig(self.arena, pkg_sig, &constraints)?;
            (self.arena.fresh_stamp(), refined, sig_name)
        };
        let _ = crate::modules::check_sig_subsumption(self, arg_sig, sig_id, arg_span)?;
        let _ = (arg_stamp, arg_disp);
        let next = crate::modules::substitute_mod_arrow_sig_in_ty(
            self.arena,
            codomain,
            Some(sig_id),
            param_stamp,
            arg_sig,
        )?;
        Ok(Some(next))
    }

    /// Matches or erases an optional `?opt_lbl` formal parameter against `remaining`.
    ///
    /// # Arguments
    /// * `opt_lbl` - Optional parameter [`LabelIdent`].
    /// * `domain` - Formal `'a option` [`TypeId`].
    /// * `codomain` - Arrow result [`TypeId`].
    /// * `remaining` - Unconsumed [`CallArg`] queue.
    ///
    /// # Returns
    /// `Ok(Some(codomain))` when matched or erased, or `Ok(None)` when awaiting arguments.
    ///
    /// # Errors
    /// Returns [`OlangError`] on argument type mismatch.
    fn step_optional_arg(
        &mut self,
        opt_lbl: &LabelIdent,
        domain: TypeId,
        codomain: TypeId,
        remaining: &mut Vec<CallArg>,
    ) -> OlangResult<Option<TypeId>> {
        if let Some(pos) = remaining.iter().position(|ca| match &ca.label {
            ParamLabel::Labeled(l) | ParamLabel::Optional(l) => l == opt_lbl,
            ParamLabel::Nolabel => false,
        }) {
            let matched = remaining.remove(pos);
            let arg_span = self.ast.get(matched.expr)?.span;
            let site = span_to_site(self.source_map, arg_span);
            if matches!(matched.label, ParamLabel::Optional(_)) {
                let aty = self.check_expr(matched.expr, Some(domain))?;
                unify(self.arena, aty, domain, UnifyMode::Standard, &site)?;
            } else {
                let payload_ty = unwrap_option_arg(self.arena, domain)?;
                let aty = self.check_expr(matched.expr, Some(payload_ty))?;
                unify(self.arena, aty, payload_ty, UnifyMode::Standard, &site)?;
            }
            Ok(Some(codomain))
        } else if remaining
            .iter()
            .any(|ca| matches!(ca.label, ParamLabel::Nolabel))
        {
            Ok(Some(codomain))
        } else {
            Ok(None)
        }
    }

    /// Checks a single call argument against `domain` (handling OCaml 5.5 `Ty::Poly` parameters!).
    ///
    /// # Arguments
    /// * `arg_expr` - Argument [`ExprId`].
    /// * `domain` - Formal parameter [`TypeId`].
    /// * `arg_span` - Argument [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError::TypeMismatch`] on incompatibility.
    fn apply_single_value_arg(
        &mut self,
        arg_expr: ExprId,
        domain: TypeId,
        arg_span: SourceSpan,
    ) -> OlangResult<()> {
        let dom_root = self.arena.repr(domain)?;
        if let Ty::Poly(scheme) = self.arena.get(dom_root)?.clone() {
            return check_poly_argument(self, arg_expr, &scheme, arg_span);
        }
        let arg_ty = self.check_expr(arg_expr, Some(domain))?;
        let site = span_to_site(self.source_map, arg_span);
        unify(self.arena, arg_ty, domain, UnifyMode::Standard, &site)
    }

    /// Checks `match` / `function` / `try` arms with per-arm GADT snapshots, refutation `.` checks,
    /// existential escape checks, and Maranget exhaustiveness + redundancy warnings!
    ///
    /// # Arguments
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `arms` - [`MatchArm`] slice.
    /// * `expected` - Optional expected result [`TypeId`].
    /// * `match_span` - Enclosing `match` / `function` [`SourceSpan`].
    /// * `run_exhaustiveness` - `true` for `match`/`function`, `false` for `try ... with` (`exn` is open).
    ///
    /// # Returns
    /// Unified result [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on arm type mismatch, invalid `.` refutation, or GADT escape.
    fn check_match_arms(
        &mut self,
        scrutinee_ty: TypeId,
        arms: &[MatchArm],
        expected: Option<TypeId>,
        match_span: SourceSpan,
        run_exhaustiveness: bool,
    ) -> OlangResult<TypeId> {
        let res_ty = expected.unwrap_or_else(|| self.arena.fresh_var(self.level).1);
        let mut covered_top_ctors = BTreeSet::new();

        for arm in arms {
            let pat_node = self.ast.get(arm.pat)?.clone();
            let saved_depth = self.scope_depth;
            let arm_depth = saved_depth.saturating_add(1);
            self.scope_depth = arm_depth;
            self.env.push_scope();

            let is_effect_arm = matches!(pat_node.kind, Pattern::Effect { .. });
            let is_exn_arm = matches!(pat_node.kind, Pattern::Exception(_));

            match &arm.rhs {
                MatchRhs::RefutationDot => {
                    let explicit_ctor = if let Pattern::Construct {
                        ctor: ConstructorHead::Named(qc),
                        ..
                    } = &pat_node.kind
                    {
                        Some(self.env.resolve_ctor(
                            self.arena,
                            qc,
                            self.source_map,
                            arm.span,
                            self.symbols,
                        )?)
                    } else {
                        None
                    };
                    verify_refutation_clause(
                        self.arena,
                        scrutinee_ty,
                        &covered_top_ctors,
                        explicit_ctor.as_ref(),
                        self.source_map,
                        arm.span,
                    )?;
                }
                MatchRhs::Expr(rhs_expr) => {
                    let gadt_snap = self.arena.snapshot();
                    let pat_target = if is_effect_arm { res_ty } else { scrutinee_ty };
                    let pat_res = self.check_pattern(arm.pat, pat_target, None);
                    let pb = match pat_res {
                        Ok(b) => b,
                        Err(e) => {
                            self.arena.rollback(gadt_snap);
                            self.env.pop_scope();
                            self.scope_depth = saved_depth;
                            return Err(e);
                        }
                    };
                    self.commit_pat_bindings(&pb);

                    if arm.guard.is_none() && !is_exn_arm && !is_effect_arm {
                        if let Pattern::Construct {
                            ctor: ConstructorHead::Named(qc),
                            ..
                        } = &pat_node.kind
                        {
                            covered_top_ctors.insert(qc.name.as_str().to_owned());
                        } else if let Pattern::Tuple { items, .. } = &pat_node.kind {
                            let mut names = Vec::with_capacity(items.len());
                            for (_, sub_p) in items {
                                if let Pattern::Construct {
                                    ctor: ConstructorHead::Named(qc),
                                    ..
                                } = &self.ast.get(*sub_p)?.kind
                                {
                                    names.push(qc.name.as_str().to_owned());
                                }
                            }
                            if names.len() == items.len() {
                                covered_top_ctors.insert(names.join(","));
                            }
                        }
                    }

                    if let Some(guard_expr) = arm.guard {
                        let bool_ty = self.arena.alloc(Ty::Prim(PrimTy::Bool));
                        let gty = self.check_expr(guard_expr, Some(bool_ty))?;
                        let gsite = span_to_site(self.source_map, self.ast.get(guard_expr)?.span);
                        unify(self.arena, gty, bool_ty, UnifyMode::Standard, &gsite)?;
                    }

                    let rhs_span = self.ast.get(*rhs_expr)?.span;
                    let arm_ty = self.check_expr(*rhs_expr, Some(res_ty))?;
                    let rsite = span_to_site(self.source_map, rhs_span);
                    unify(self.arena, arm_ty, res_ty, UnifyMode::Standard, &rsite)?;
                    check_no_scope_escape(
                        self.arena,
                        res_ty,
                        arm_depth,
                        self.source_map,
                        rhs_span,
                    )?;

                    // Restore ONLY branch-local GADT skolem equations while keeping HM refinements!
                    self.arena.clear_skolem_equations_since(gadt_snap);
                }
            }

            self.env.pop_scope();
            self.scope_depth = saved_depth;
        }

        if run_exhaustiveness {
            analyze_match_arms(self, scrutinee_ty, arms, match_span)?;
        }
        Ok(res_ty)
    }

    /// Checks a `let* x = e1 and+ y = e2 in body` monadic/applicative binding chain.
    ///
    /// # Arguments
    /// * `let_op` - Operator name (`"let*"`).
    /// * `first` - First [`LetOpBinding`].
    /// * `ands` - Additional `(and_op, LetOpBinding)` pairs.
    /// * `body` - Continuation [`ExprId`].
    /// * `span` - Enclosing [`SourceSpan`].
    ///
    /// # Returns
    /// Result [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `let*` / `and+` operators are unbound or types mismatch.
    fn check_let_op_expr(
        &mut self,
        let_op: &str,
        first: &LetOpBinding,
        ands: &[(String, LetOpBinding)],
        body: ExprId,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let mut combined_rhs = self.check_expr(first.expr, None)?;
        let (_, first_pat_ty) = self.arena.fresh_var(self.level);
        let mut acc_pat_ty = first_pat_ty;
        let mut pat_pairs = vec![(first.pat, first_pat_ty)];

        for (and_op, ab) in ands {
            let and_ident = olang_types::compiler::OperatorIdent::new(and_op.clone())?;
            let and_scheme = self.env.resolve_value(
                self.arena,
                &QualIdent {
                    module_path: None,
                    name: ValueName::Operator(and_ident),
                },
                self.source_map,
                span,
                self.symbols,
            )?;
            let and_fn = self.arena.instantiate(&and_scheme, self.level)?;
            let rhs_b = self.check_expr(ab.expr, None)?;
            let (_, next_combined) = self.arena.fresh_var(self.level);
            let exp_and = arr2(self.arena, combined_rhs, rhs_b, next_combined);
            let site = span_to_site(self.source_map, span);
            unify(self.arena, and_fn, exp_and, UnifyMode::Standard, &site)?;
            combined_rhs = next_combined;

            let (_, next_p_ty) = self.arena.fresh_var(self.level);
            acc_pat_ty = self
                .arena
                .alloc(Ty::Tuple(vec![(None, acc_pat_ty), (None, next_p_ty)]));
            pat_pairs.push((ab.pat, next_p_ty));
        }

        let op_ident = olang_types::compiler::OperatorIdent::new(let_op.to_owned())?;
        let op_scheme = self.env.resolve_value(
            self.arena,
            &QualIdent {
                module_path: None,
                name: ValueName::Operator(op_ident),
            },
            self.source_map,
            span,
            self.symbols,
        )?;
        let op_fn = self.arena.instantiate(&op_scheme, self.level)?;

        self.env.push_scope();
        for (pid, pty) in pat_pairs {
            let pb = self.check_pattern(pid, pty, None)?;
            self.commit_pat_bindings(&pb);
        }
        let body_ty = self.check_expr(body, None)?;
        self.env.pop_scope();

        let cont_fn = arr(self.arena, acc_pat_ty, body_ty);
        let (_, final_res) = self.arena.fresh_var(self.level);
        let exp_let = arr2(self.arena, combined_rhs, cont_fn, final_res);
        let site = span_to_site(self.source_map, span);
        unify(self.arena, op_fn, exp_let, UnifyMode::Standard, &site)?;
        Ok(final_res)
    }

    /// Checks a tuple expression (`(1, 2)` or `(~x:1, ~y:2)`).
    ///
    /// # Arguments
    /// * `items` - Tuple element `(Option<LabelIdent>, ExprId)` slice.
    /// * `expected` - Optional expected [`TypeId`].
    ///
    /// # Returns
    /// [`Ty::Tuple`] [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on element type errors.
    fn check_tuple_expr(
        &mut self,
        items: &[(Option<LabelIdent>, ExprId)],
        expected: Option<TypeId>,
    ) -> OlangResult<TypeId> {
        let exp_slots = if let Some(exp) = expected {
            let root = self.arena.repr(exp)?;
            if let Ty::Tuple(s) = self.arena.get(root)?.clone()
                && s.len() == items.len()
            {
                Some(s)
            } else {
                None
            }
        } else {
            None
        };
        let mut out = Vec::with_capacity(items.len());
        for (idx, (lbl, eid)) in items.iter().enumerate() {
            let slot_exp = exp_slots.as_ref().and_then(|s| s.get(idx)).map(|(_, t)| *t);
            out.push((lbl.clone(), self.check_expr(*eid, slot_exp)?));
        }
        Ok(self.arena.alloc(Ty::Tuple(out)))
    }

    /// Checks a variant or list constructor expression (`None`, `Some 1`, `[]`, `h :: t`, `Inline { ... }`).
    ///
    /// # Arguments
    /// * `ctor` - [`ConstructorHead<ExprId>`].
    /// * `arg` - Optional payload [`ExprId`].
    /// * `expected` - Optional expected [`TypeId`].
    /// * `span` - Expression [`SourceSpan`].
    ///
    /// # Returns
    /// Constructed [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on payload arity or type mismatch.
    fn check_construct_expr(
        &mut self,
        ctor: &ConstructorHead<ExprId>,
        arg: Option<ExprId>,
        expected: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let site = span_to_site(self.source_map, span);
        match ctor {
            ConstructorHead::Nil => {
                let (_, elem_ty) = self.arena.fresh_var(self.level);
                Ok(self.arena.alloc(Ty::Constr {
                    stamp: builtin_stamps::LIST,
                    display_name: String::from("list"),
                    args: vec![elem_ty],
                }))
            }
            ConstructorHead::Cons(hd, tl) => {
                let hd_ty = self.check_expr(*hd, None)?;
                let list_ty = self.arena.alloc(Ty::Constr {
                    stamp: builtin_stamps::LIST,
                    display_name: String::from("list"),
                    args: vec![hd_ty],
                });
                let tl_ty = self.check_expr(*tl, Some(list_ty))?;
                let tl_site = span_to_site(self.source_map, self.ast.get(*tl)?.span);
                unify(self.arena, tl_ty, list_ty, UnifyMode::Standard, &tl_site)?;
                Ok(list_ty)
            }
            ConstructorHead::Named(qctor) => {
                let cinfo = self.env.resolve_ctor(
                    self.arena,
                    qctor,
                    self.source_map,
                    span,
                    self.symbols,
                )?;
                let inst = instantiate_ctor_expr(self.arena, &cinfo, self.level)?;
                if let Some(exp_ty) = expected {
                    let _ = unify(self.arena, inst.ret_ty, exp_ty, UnifyMode::Standard, &site);
                }
                match (&inst.payload, arg) {
                    (CtorPayload::Nullary, None) => Ok(inst.ret_ty),
                    (CtorPayload::Tuple(arg_tys), Some(arg_expr)) => {
                        let exp_arg = if let [single] = arg_tys.as_slice() {
                            *single
                        } else {
                            let slots: Vec<_> = arg_tys.iter().map(|&t| (None, t)).collect();
                            self.arena.alloc(Ty::Tuple(slots))
                        };
                        let actual_arg = self.check_expr(arg_expr, Some(exp_arg))?;
                        let arg_site = span_to_site(self.source_map, self.ast.get(arg_expr)?.span);
                        unify(
                            self.arena,
                            actual_arg,
                            exp_arg,
                            UnifyMode::Standard,
                            &arg_site,
                        )?;
                        Ok(inst.ret_ty)
                    }
                    (CtorPayload::InlineRecord(ifields), Some(arg_expr)) => {
                        let Expr::Record { base, fields } = self.ast.get(arg_expr)?.kind.clone()
                        else {
                            return Err(site.mismatch(
                                self.arena,
                                inst.ret_ty,
                                inst.ret_ty,
                                "inline record constructor requires '{ ... }' argument",
                            ));
                        };
                        let _ = self.check_record_expr(
                            base,
                            &fields,
                            Some(inst.ret_ty),
                            span,
                            Some(ifields),
                        )?;
                        Ok(inst.ret_ty)
                    }
                    _ => Err(site.mismatch(
                        self.arena,
                        inst.ret_ty,
                        inst.ret_ty,
                        format!("constructor '{}' arity mismatch", cinfo.name),
                    )),
                }
            }
        }
    }

    /// Checks a polymorphic variant constructor expression (`` `Tag `` or `` `Tag payload ``).
    ///
    /// # Arguments
    /// * `tag` - Backtick tag name.
    /// * `arg` - Optional payload [`ExprId`].
    /// * `span` - Expression [`SourceSpan`].
    ///
    /// # Returns
    /// Open [`Ty::PolyVariant`] [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on 31-bit hash collision or payload errors.
    fn check_poly_variant_expr(
        &mut self,
        tag: &str,
        arg: Option<ExprId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let _ = self.poly_hashes.register_tag(tag, self.source_map, span)?;
        let spec = if let Some(pexpr) = arg {
            PolyTagSpec::Single(self.check_expr(pexpr, None)?)
        } else {
            PolyTagSpec::Nullary
        };
        let mut tags = BTreeMap::new();
        tags.insert(tag.to_owned(), spec);
        Ok(self
            .arena
            .alloc_poly_row(PolyRowState {
                kind: PolyVariantKind::Open,
                tags,
                gt_tags: BTreeSet::new(),
                link: None,
                level: self.level,
            })
            .1)
    }

    /// Checks a record literal `{ f = e }` or functional update `{ base with f = e }`, including
    /// higher-rank polymorphic record fields (like `Effect.Deep.effc`)!
    ///
    /// # Arguments
    /// * `base` - Optional base record [`ExprId`].
    /// * `fields` - [`RecordExprField`] slice.
    /// * `expected` - Optional expected [`TypeId`] (enabling type-directed record disambiguation!).
    /// * `span` - Record [`SourceSpan`].
    /// * `inline_fields` - Optional inline-record field slice.
    ///
    /// # Returns
    /// Record [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on unbound/missing fields or field type mismatch.
    fn check_record_expr(
        &mut self,
        base: Option<ExprId>,
        fields: &[RecordExprField],
        expected: Option<TypeId>,
        span: SourceSpan,
        inline_fields: Option<&[FieldInfo]>,
    ) -> OlangResult<TypeId> {
        let site = span_to_site(self.source_map, span);
        let rec_ty = if let Some(b_id) = base {
            self.check_expr(b_id, expected)?
        } else {
            expected.unwrap_or_else(|| self.arena.fresh_var(self.level).1)
        };

        for rf in fields {
            let expected_fty = if let Some(ifields) = inline_fields {
                ifields
                    .iter()
                    .find(|f| f.name == rf.field.name.as_str())
                    .map(|f| f.field_ty)
                    .ok_or_else(|| {
                        crate::resolve::name_err(
                            self.source_map,
                            span,
                            rf.field.name.as_str(),
                            "label",
                            "unknown inline record field",
                        )
                    })?
            } else {
                let expected_owner = self.head_stamp_of(rec_ty)?;
                let finfo = self.env.resolve_field(
                    self.arena,
                    &rf.field,
                    expected_owner,
                    self.source_map,
                    span,
                    self.symbols,
                )?;
                let (inst_rec, inst_fty) = self.instantiate_field(&finfo)?;
                unify(self.arena, rec_ty, inst_rec, UnifyMode::Standard, &site)?;
                inst_fty
            };

            if let Some(val_expr) = rf.value {
                let val_span = self.ast.get(val_expr)?.span;
                let froot = self.arena.repr(expected_fty)?;
                if let Ty::Poly(scheme) = self.arena.get(froot)?.clone() {
                    check_poly_argument(self, val_expr, &scheme, val_span)?;
                } else {
                    let vty = self.check_expr(val_expr, Some(expected_fty))?;
                    let vsite = span_to_site(self.source_map, val_span);
                    unify(self.arena, vty, expected_fty, UnifyMode::Standard, &vsite)?;
                }
            } else {
                let pun_scheme = self.env.resolve_value(
                    self.arena,
                    &QualIdent {
                        module_path: None,
                        name: ValueName::Ident(rf.field.name.clone()),
                    },
                    self.source_map,
                    span,
                    self.symbols,
                )?;
                let pun_ty = self.arena.instantiate(&pun_scheme, self.level)?;
                unify(self.arena, pun_ty, expected_fty, UnifyMode::Standard, &site)?;
            }
        }
        Ok(rec_ty)
    }

    /// Checks record field projection `base.field`, instantiating higher-rank polymorphic fields!
    ///
    /// # Arguments
    /// * `base` - Base [`ExprId`].
    /// * `field` - Qualified field [`LowerIdent`].
    /// * `span` - Projection [`SourceSpan`].
    ///
    /// # Returns
    /// Projected field [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `field` is unbound or incompatible with `base`.
    fn check_field_proj_expr(
        &mut self,
        base: ExprId,
        field: &QualIdent<LowerIdent>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let base_ty = self.check_expr(base, None)?;
        let expected_owner = self.head_stamp_of(base_ty)?;
        let finfo = self.env.resolve_field(
            self.arena,
            field,
            expected_owner,
            self.source_map,
            span,
            self.symbols,
        )?;
        let (rec_ty, fty) = self.instantiate_field(&finfo)?;
        let site = span_to_site(self.source_map, span);
        unify(self.arena, base_ty, rec_ty, UnifyMode::Standard, &site)?;
        let froot = self.arena.repr(fty)?;
        if let Ty::Poly(scheme) = self.arena.get(froot)?.clone() {
            return self.arena.instantiate(&scheme, self.level);
        }
        Ok(fty)
    }

    /// Checks mutable record field assignment `base.field <- value`.
    ///
    /// # Arguments
    /// * `base` - Base [`ExprId`].
    /// * `field` - Qualified field [`LowerIdent`].
    /// * `value` - Assigned [`ExprId`].
    /// * `span` - Assignment [`SourceSpan`].
    ///
    /// # Returns
    /// `unit` [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `field` is immutable or `value` mismatches.
    fn check_set_field_expr(
        &mut self,
        base: ExprId,
        field: &QualIdent<LowerIdent>,
        value: ExprId,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let base_ty = self.check_expr(base, None)?;
        let expected_owner = self.head_stamp_of(base_ty)?;
        let finfo = self.env.resolve_field(
            self.arena,
            field,
            expected_owner,
            self.source_map,
            span,
            self.symbols,
        )?;
        if finfo.mutability == MutableFlag::Immutable {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::TypeMismatch {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                expected_ty: String::from("mutable record field"),
                actual_ty: finfo.name,
                detail: String::from("record field is not mutable"),
            });
        }
        let (rec_ty, fty) = self.instantiate_field(&finfo)?;
        let site = span_to_site(self.source_map, span);
        unify(self.arena, base_ty, rec_ty, UnifyMode::Standard, &site)?;
        let vty = self.check_expr(value, Some(fty))?;
        let vsite = span_to_site(self.source_map, self.ast.get(value)?.span);
        unify(self.arena, vty, fty, UnifyMode::Standard, &vsite)?;
        Ok(self.arena.alloc(Ty::Prim(PrimTy::Unit)))
    }

    /// Checks array/string/bigarray indexing `base.(i)` / `base.[i]` / `base.{i}` (forbidding mutation on `iarray`!).
    ///
    /// # Arguments
    /// * `bracket` - [`olang_syntax::ast::IndexBracket`].
    /// * `base` - Container [`ExprId`].
    /// * `indices` - Index [`ExprId`] slice.
    /// * `assign` - Optional RHS [`ExprId`].
    /// * `span` - Expression [`SourceSpan`].
    ///
    /// # Returns
    /// Element [`TypeId`] (or `unit` when `assign.is_some()`).
    ///
    /// # Errors
    /// Returns [`OlangError`] on mutating an immutable `iarray`/`string` or element mismatch.
    fn check_index_expr(
        &mut self,
        bracket: olang_syntax::ast::IndexBracket,
        base: ExprId,
        indices: &[ExprId],
        assign: Option<ExprId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let int_ty = self.arena.alloc(Ty::Prim(PrimTy::Int));
        let site = span_to_site(self.source_map, span);
        for &idx_e in indices {
            let ity = self.check_expr(idx_e, Some(int_ty))?;
            unify(self.arena, ity, int_ty, UnifyMode::Standard, &site)?;
        }
        let base_ty = self.check_expr(base, None)?;
        let elem_ty = match bracket {
            olang_syntax::ast::IndexBracket::Paren => {
                if assign.is_some() && expected_head_is_iarray(self, Some(base_ty))? {
                    return Err(site.mismatch(
                        self.arena,
                        base_ty,
                        base_ty,
                        "cannot mutate immutable iarray via '.() <-'",
                    ));
                }
                let (_, ety) = self.arena.fresh_var(self.level);
                let arr_ty = self.arena.alloc(Ty::Constr {
                    stamp: builtin_stamps::ARRAY,
                    display_name: String::from("array"),
                    args: vec![ety],
                });
                if !expected_head_is_iarray(self, Some(base_ty))? {
                    unify(self.arena, base_ty, arr_ty, UnifyMode::Standard, &site)?;
                }
                ety
            }
            olang_syntax::ast::IndexBracket::Bracket => {
                let expected_seq = if assign.is_some() {
                    self.arena.alloc(Ty::Prim(PrimTy::Bytes))
                } else {
                    self.arena.alloc(Ty::Prim(PrimTy::String))
                };
                unify(
                    self.arena,
                    base_ty,
                    expected_seq,
                    UnifyMode::Standard,
                    &site,
                )?;
                self.arena.alloc(Ty::Prim(PrimTy::Char))
            }
            olang_syntax::ast::IndexBracket::Brace => self.arena.fresh_var(self.level).1,
        };
        if let Some(rhs) = assign {
            let rty = self.check_expr(rhs, Some(elem_ty))?;
            unify(self.arena, rty, elem_ty, UnifyMode::Standard, &site)?;
            return Ok(self.arena.alloc(Ty::Prim(PrimTy::Unit)));
        }
        Ok(elem_ty)
    }

    /// Checks `if cond then then_br [else else_br]`.
    ///
    /// # Arguments
    /// * `cond` - Condition [`ExprId`].
    /// * `then_br` - `then` [`ExprId`].
    /// * `else_br` - Optional `else` [`ExprId`].
    /// * `expected` - Optional expected [`TypeId`].
    /// * `span` - Conditional [`SourceSpan`].
    ///
    /// # Returns
    /// Branch result [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on non-`bool` condition or mismatched branches.
    fn check_if_expr(
        &mut self,
        cond: ExprId,
        then_br: ExprId,
        else_br: Option<ExprId>,
        expected: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let bty = self.arena.alloc(Ty::Prim(PrimTy::Bool));
        let cty = self.check_expr(cond, Some(bty))?;
        let csite = span_to_site(self.source_map, self.ast.get(cond)?.span);
        unify(self.arena, cty, bty, UnifyMode::Standard, &csite)?;
        if let Some(ebr) = else_br {
            let t_ty = self.check_expr(then_br, expected)?;
            let e_ty = self.check_expr(ebr, Some(t_ty))?;
            let esite = span_to_site(self.source_map, self.ast.get(ebr)?.span);
            unify(self.arena, e_ty, t_ty, UnifyMode::Standard, &esite)?;
            Ok(t_ty)
        } else {
            let uty = self.arena.alloc(Ty::Prim(PrimTy::Unit));
            let t_ty = self.check_expr(then_br, Some(uty))?;
            let site = span_to_site(self.source_map, span);
            unify(self.arena, t_ty, uty, UnifyMode::Standard, &site)?;
            Ok(uty)
        }
    }
}

/// Extension methods on [`TypeArena`] for GADT equation scoping.
impl TypeArena {
    /// Rolls back ONLY branch-local GADT skolem equations added after `snap` (leaving HM variable links intact).
    ///
    /// # Arguments
    /// * `snap` - [`crate::types::SnapshotId`] captured upon entering a match arm.
    pub fn clear_skolem_equations_since(&mut self, snap: crate::types::SnapshotId) {
        self.rollback_skolems_only(snap);
    }
}

/// Helper step for reconstructing `Arrow` and `ModArrow` parameter chains.
enum ParamArrowStep {
    /// Value parameter step.
    Val {
        /// Parameter label.
        label: ParamLabel,
        /// Domain [`TypeId`].
        dom: TypeId,
    },
    /// OCaml 5.5 module-dependent parameter step.
    Mod {
        /// Optional parameter uppercase name.
        name: Option<olang_types::compiler::UpperIdent>,
        /// Parameter [`StampId`].
        stamp: StampId,
        /// Parameter [`crate::types::SigId`].
        sig_id: crate::types::SigId,
    },
}

/// Extracts an explicit OCaml 5.5 `(p : 'a. 'a -> 'a)` polytype from a parameter [`PatId`] if present.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `pat_id` - Parameter [`PatId`].
///
/// # Returns
/// `Ok(Some(poly_ty))` if `pat_id` is `Pattern::Constraint` with a `TypeExpr::Poly` annotation.
///
/// # Errors
/// Returns [`OlangError`] on invalid type expressions.
fn extract_explicit_poly_param(
    tc: &mut TypeChecker<'_>,
    pat_id: PatId,
) -> OlangResult<Option<TypeId>> {
    if let Pattern::Constraint { ty, .. } = tc.ast.get(pat_id)?.kind
        && matches!(tc.ast.get(ty)?.kind, TypeExpr::Poly { .. })
    {
        return Ok(Some(tc.lower_type_expr(ty)?));
    }
    Ok(None)
}

/// Extracts the GADT return type arguments applied to `owner_stamp` from `ret_ty`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ret_ty` - Lowered GADT return [`TypeId`].
/// * `owner_stamp` - Expected owning type [`StampId`].
/// * `source_map` - [`SourceMap`].
/// * `span` - Constructor [`SourceSpan`].
///
/// # Returns
/// Vector of return index [`TypeId`]s.
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if `ret_ty` does not construct `owner_stamp`.
fn extract_gadt_ret_args(
    arena: &TypeArena,
    ret_ty: TypeId,
    owner_stamp: StampId,
    source_map: &SourceMap,
    span: SourceSpan,
) -> OlangResult<Vec<TypeId>> {
    let root = arena.repr(ret_ty)?;
    if let Ty::Constr { stamp, args, .. } = arena.get(root)?
        && *stamp == owner_stamp
    {
        return Ok(args.clone());
    }
    let loc = source_map.resolve_offset(span.start());
    Err(OlangError::TypeMismatch {
        file: loc.file,
        line: loc.line.get(),
        column: loc.column.get(),
        expected_ty: String::from("owning GADT type constructor"),
        actual_ty: arena.format_type(ret_ty),
        detail: String::from("GADT constructor return type must apply the declared type"),
    })
}

/// Pair of `(universal_vars, existential_vars)` partitioned from a GADT constructor signature.
type GadtVarPartition = (Vec<TypeVarId>, Vec<(String, TypeVarId)>);

/// Partitions type variables in `tvenv` into `(universal_vars, existential_vars)` based on `ret_args`.
///
/// Variables appearing anywhere inside `ret_args` are universal; variables absent from `ret_args`
/// are existential witnesses skolemized per pattern match arm!
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `tvenv` - Surface `'a -> TypeId` map collected while lowering the GADT constructor.
/// * `ret_args` - GADT return index [`TypeId`]s.
///
/// # Returns
/// [`GadtVarPartition`] pair.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn partition_gadt_vars(
    arena: &TypeArena,
    tvenv: &BTreeMap<String, TypeId>,
    ret_args: &[TypeId],
) -> OlangResult<GadtVarPartition> {
    let mut ret_var_set = BTreeSet::new();
    let mut visited = BTreeSet::new();
    for &ra in ret_args {
        collect_free_vars(arena, ra, &mut ret_var_set, &mut visited)?;
    }
    let mut univ = Vec::new();
    let mut exist = Vec::new();
    for (name, &vty) in tvenv {
        let root = arena.repr(vty)?;
        if let Ty::Var(vid) = arena.get(root)? {
            if ret_var_set.contains(vid) {
                univ.push(*vid);
            } else {
                exist.push((name.clone(), *vid));
            }
        }
    }
    for vid in ret_var_set {
        if !univ.contains(&vid) {
            univ.push(vid);
        }
    }
    Ok((univ, exist))
}

/// Collects all unbound [`TypeVarId`]s reachable inside `ty`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty` - Root [`TypeId`].
/// * `out` - Output [`TypeVarId`] set.
/// * `visited` - Cycle guard set.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn collect_free_vars(
    arena: &TypeArena,
    ty: TypeId,
    out: &mut BTreeSet<TypeVarId>,
    visited: &mut BTreeSet<TypeId>,
) -> OlangResult<()> {
    let root = arena.repr(ty)?;
    if !visited.insert(root) {
        return Ok(());
    }
    match arena.get(root)? {
        Ty::Var(v) => {
            out.insert(*v);
        }
        Ty::Prim(_) | Ty::Skolem(_) => {}
        Ty::Tuple(items) => {
            for (_, sub) in items {
                collect_free_vars(arena, *sub, out, visited)?;
            }
        }
        Ty::Arrow {
            domain, codomain, ..
        } => {
            collect_free_vars(arena, *domain, out, visited)?;
            collect_free_vars(arena, *codomain, out, visited)?;
        }
        Ty::ModArrow { codomain, .. } => collect_free_vars(arena, *codomain, out, visited)?,
        Ty::Constr { args, .. } => {
            for a in args {
                collect_free_vars(arena, *a, out, visited)?;
            }
        }
        Ty::Poly(s) => collect_free_vars(arena, s.body, out, visited)?,
        Ty::PolyVariant(rid) => {
            let (_, r) = arena.repr_poly_row(*rid)?;
            for spec in r.tags.values() {
                match spec {
                    PolyTagSpec::Nullary => {}
                    PolyTagSpec::Single(p) => collect_free_vars(arena, *p, out, visited)?,
                    PolyTagSpec::Conjunctive { payloads, .. } => {
                        for p in payloads {
                            collect_free_vars(arena, *p, out, visited)?;
                        }
                    }
                }
            }
        }
        Ty::Object(oid) => {
            let (_, r) = arena.repr_obj_row(*oid)?;
            for e in r.methods.values() {
                collect_free_vars(arena, e.ty, out, visited)?;
            }
        }
        Ty::Package { constraints, .. } => {
            for (_, ct) in constraints {
                collect_free_vars(arena, *ct, out, visited)?;
            }
        }
    }
    Ok(())
}

/// Peels up to `max_arrows` outer `Arrow` / `ModArrow` layers to obtain the return codomain [`TypeId`].
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty` - Function [`TypeId`].
/// * `max_arrows` - Maximum number of parameter layers to peel.
///
/// # Returns
/// Inner codomain [`TypeId`].
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub fn peel_arrow_codomain(
    arena: &TypeArena,
    mut ty: TypeId,
    max_arrows: usize,
) -> OlangResult<TypeId> {
    for _ in 0..max_arrows {
        let root = arena.repr(ty)?;
        if let Ty::Arrow { codomain, .. } | Ty::ModArrow { codomain, .. } = arena.get(root)? {
            ty = *codomain;
        } else {
            break;
        }
    }
    Ok(ty)
}

/// Extracts `'a` from `'a option` when applying a mandatory value argument `~opt:v` to `?opt`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `opt_ty` - `'a option` [`TypeId`].
///
/// # Returns
/// Inner `'a` [`TypeId`] (or `opt_ty` if not an option constructor).
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn unwrap_option_arg(arena: &TypeArena, opt_ty: TypeId) -> OlangResult<TypeId> {
    let root = arena.repr(opt_ty)?;
    if let Ty::Constr { stamp, args, .. } = arena.get(root)?
        && *stamp == builtin_stamps::OPTION
    {
        return Ok(args.first().copied().unwrap_or(opt_ty));
    }
    Ok(opt_ty)
}

/// Verifies static constructive safety of `let rec` bindings (`let rec x = x` rejected, `let rec ones = 1 :: ones` allowed).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `bindings` - [`LetBinding`] slice.
/// * `source_map` - [`SourceMap`].
///
/// # Errors
/// Returns [`OlangError::RecursiveModuleUnsafe`] if a non-function `let rec` RHS dereferences a sibling unguarded.
fn verify_let_rec_safety(
    ast: &AstArena,
    bindings: &[LetBinding],
    source_map: &SourceMap,
) -> OlangResult<()> {
    let mut rec_names = BTreeSet::new();
    for b in bindings {
        if let Pattern::Var(v) = &ast.get(b.pat)?.kind {
            rec_names.insert(value_name_key(v));
        }
    }
    for b in bindings {
        if !b.params.is_empty() {
            continue;
        }
        if !is_constructive_rec_rhs(ast, b.expr, &rec_names)? {
            let loc = source_map.resolve_offset(b.span.start());
            return Err(OlangError::RecursiveModuleUnsafe {
                file: loc.file,
                line: loc.line.get(),
                cycle_summary: String::from(
                    "unguarded recursive value definition in 'let rec' (not a function or contractive constructor)",
                ),
            });
        }
    }
    Ok(())
}

/// Checks whether a parameterless `let rec` RHS is statically constructive (lambda, `lazy`, or constructor/tuple/record).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - Candidate [`ExprId`].
/// * `rec_names` - Names bound in the `let rec` group.
///
/// # Returns
/// `Ok(true)` if constructive or free of `rec_names`.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn is_constructive_rec_rhs(
    ast: &AstArena,
    expr_id: ExprId,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    match &ast.get(expr_id)?.kind {
        Expr::Function(_) | Expr::Lazy(_) | Expr::Constant(_) => Ok(true),
        Expr::Ident(qv) => {
            Ok(!(qv.module_path.is_none() && rec_names.contains(&value_name_key(&qv.name))))
        }
        Expr::Construct { ctor, arg } => {
            if let ConstructorHead::Cons(hd, tl) = ctor {
                return Ok(expr_guarded_under_ctor(ast, *hd, rec_names)?
                    && expr_guarded_under_ctor(ast, *tl, rec_names)?);
            }
            arg.map_or(Ok(true), |a| expr_guarded_under_ctor(ast, a, rec_names))
        }
        Expr::Tuple(items) => {
            for (_, e) in items {
                if !expr_guarded_under_ctor(ast, *e, rec_names)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Expr::Record { base: None, fields } => {
            for rf in fields {
                if let Some(ve) = rf.value
                    && !expr_guarded_under_ctor(ast, ve, rec_names)?
                {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Expr::Let { .. }
        | Expr::LetOp { .. }
        | Expr::LetLocalItem { .. }
        | Expr::Apply { .. }
        | Expr::Match { .. }
        | Expr::Try { .. }
        | Expr::PolyVariant { .. }
        | Expr::Record { base: Some(_), .. }
        | Expr::Field { .. }
        | Expr::SetField { .. }
        | Expr::Index { .. }
        | Expr::AtomicLoc { .. }
        | Expr::Array { .. }
        | Expr::IfThenElse { .. }
        | Expr::Sequence { .. }
        | Expr::While { .. }
        | Expr::For { .. }
        | Expr::Constraint { .. }
        | Expr::Coerce { .. }
        | Expr::SendMethod { .. }
        | Expr::NewInstance(_)
        | Expr::SetInstVar { .. }
        | Expr::CloneObject(_)
        | Expr::ImmediateObject(_)
        | Expr::PackModule { .. }
        | Expr::Assert(_)
        | Expr::Extension { .. }
        | Expr::Attributed { .. } => Ok(!expr_mentions_rec(ast, expr_id, rec_names)?),
    }
}

/// Checks that an expression appearing directly under a contractive constructor does not apply functions to `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - Sub-expression [`ExprId`].
/// * `rec_names` - Recursive names.
///
/// # Returns
/// `Ok(true)` if valid under a contractive constructor.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn expr_guarded_under_ctor(
    ast: &AstArena,
    expr_id: ExprId,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    if matches!(
        ast.get(expr_id)?.kind,
        Expr::Ident(_) | Expr::Constant(_) | Expr::Function(_) | Expr::Lazy(_)
    ) {
        return Ok(true);
    }
    is_constructive_rec_rhs(ast, expr_id, rec_names)
}

/// Checks whether `expr_id` references any identifier in `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - Root [`ExprId`].
/// * `rec_names` - Recursive binding names.
///
/// # Returns
/// `Ok(true)` if any recursive name is mentioned.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn expr_mentions_rec(
    ast: &AstArena,
    expr_id: ExprId,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    match &ast.get(expr_id)?.kind {
        Expr::Ident(qv) => {
            Ok(qv.module_path.is_none() && rec_names.contains(&value_name_key(&qv.name)))
        }
        Expr::Apply { func, args } => {
            if expr_mentions_rec(ast, *func, rec_names)? {
                return Ok(true);
            }
            for a in args {
                if expr_mentions_rec(ast, a.expr, rec_names)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Expr::Constant(_)
        | Expr::Let { .. }
        | Expr::LetOp { .. }
        | Expr::LetLocalItem { .. }
        | Expr::Function(_)
        | Expr::Match { .. }
        | Expr::Try { .. }
        | Expr::Tuple(_)
        | Expr::Construct { .. }
        | Expr::PolyVariant { .. }
        | Expr::Record { .. }
        | Expr::Field { .. }
        | Expr::SetField { .. }
        | Expr::Index { .. }
        | Expr::AtomicLoc { .. }
        | Expr::Array { .. }
        | Expr::IfThenElse { .. }
        | Expr::Sequence { .. }
        | Expr::While { .. }
        | Expr::For { .. }
        | Expr::Constraint { .. }
        | Expr::Coerce { .. }
        | Expr::SendMethod { .. }
        | Expr::NewInstance(_)
        | Expr::SetInstVar { .. }
        | Expr::CloneObject(_)
        | Expr::ImmediateObject(_)
        | Expr::PackModule { .. }
        | Expr::Assert(_)
        | Expr::Lazy(_)
        | Expr::Extension { .. }
        | Expr::Attributed { .. } => Ok(false),
    }
}

/// Expands transparent type aliases (`format`, `format4`, `format6`) until reaching the underlying head [`TypeId`].
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Candidate [`TypeId`].
///
/// # Returns
/// Alias-expanded representative [`TypeId`].
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn peel_type_aliases(arena: &mut TypeArena, mut ty: TypeId) -> OlangResult<TypeId> {
    for _ in 0..16 {
        let root = arena.repr(ty)?;
        if let Ty::Constr { stamp, args, .. } = arena.get(root)?.clone()
            && let Some(expanded) = arena.expand_manifest(stamp, &args)?
        {
            ty = expanded;
        } else {
            break;
        }
    }
    arena.repr(ty)
}

/// Extracts the 6 type arguments `[a, b, c, d, e, f]` if `exp_ty` has the `CamlinternalFormatBasics.format6` shape.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`] to inspect and expand aliases in.
/// * `exp_ty` - Candidate expected [`TypeId`].
///
/// # Returns
/// `Ok(Some([a, b, c, d, e, f]))` when `exp_ty` expands to `(('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) * string`.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn extract_format6_params(
    arena: &mut TypeArena,
    exp_ty: TypeId,
) -> OlangResult<Option<[TypeId; 6]>> {
    let root = peel_type_aliases(arena, exp_ty)?;
    let Ty::Tuple(outer) = arena.get(root)?.clone() else {
        return Ok(None);
    };
    let [(_, pair_id), (_, str_id)] = outer.as_slice() else {
        return Ok(None);
    };
    let str_root = peel_type_aliases(arena, *str_id)?;
    if !matches!(arena.get(str_root)?, Ty::Prim(PrimTy::String)) {
        return Ok(None);
    }
    let pair_root = peel_type_aliases(arena, *pair_id)?;
    let Ty::Tuple(inner) = arena.get(pair_root)?.clone() else {
        return Ok(None);
    };
    let [(_, opt_id), _] = inner.as_slice() else {
        return Ok(None);
    };
    let opt_root = peel_type_aliases(arena, *opt_id)?;
    let Ty::Constr { stamp, args, .. } = arena.get(opt_root)?.clone() else {
        return Ok(None);
    };
    if stamp != builtin_stamps::OPTION {
        return Ok(None);
    }
    let mut cur = args.first().copied().unwrap_or(opt_root);
    let mut extracted = [cur; 6];
    for slot in &mut extracted {
        let step_root = peel_type_aliases(arena, cur)?;
        let Ty::Arrow {
            label: ParamLabel::Nolabel,
            domain,
            codomain,
        } = arena.get(step_root)?.clone()
        else {
            return Ok(None);
        };
        *slot = domain;
        cur = codomain;
    }
    let tail_root = peel_type_aliases(arena, cur)?;
    if matches!(arena.get(tail_root)?, Ty::Prim(PrimTy::Unit)) {
        Ok(Some(extracted))
    } else {
        Ok(None)
    }
}

/// Skips optional OCaml format flags, dynamic/static field width, and `.precision`, pushing `int` args for `*`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `bytes` - Format string bytes.
/// * `start` - Byte index right after `%`.
/// * `args` - Output argument [`TypeId`] accumulator.
///
/// # Returns
/// Byte index of the conversion character.
fn skip_format_flags_and_width(
    arena: &mut TypeArena,
    bytes: &[u8],
    start: usize,
    args: &mut Vec<TypeId>,
) -> usize {
    let mut i = start;
    while matches!(bytes.get(i), Some(b'-' | b'+' | b' ' | b'0' | b'#')) {
        i = i.saturating_add(1);
    }
    if bytes.get(i) == Some(&b'*') {
        args.push(arena.alloc(Ty::Prim(PrimTy::Int)));
        i = i.saturating_add(1);
    } else {
        while bytes.get(i).is_some_and(u8::is_ascii_digit) {
            i = i.saturating_add(1);
        }
    }
    if bytes.get(i) == Some(&b'.') {
        i = i.saturating_add(1);
        if bytes.get(i) == Some(&b'*') {
            args.push(arena.alloc(Ty::Prim(PrimTy::Int)));
            i = i.saturating_add(1);
        } else {
            while bytes.get(i).is_some_and(u8::is_ascii_digit) {
                i = i.saturating_add(1);
            }
        }
    }
    i
}
