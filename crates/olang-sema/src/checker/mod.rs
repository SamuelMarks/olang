// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Core OCaml 5.5.2 `TypeChecker` for declarations, patterns, and expressions.
//!
//! Coordinates `resolve`, `unify`, `gadts`, `rows`, `classes`, `ocaml55_typing`, `modules`, and
//! `patterns` to decorate every expression with its inferred [`TypeId`] and emit exhaustiveness
//! and redundancy diagnostics.

/// Function parameter elaboration, commuting labeled/optional call spine application, and poly args.
mod expr_apply;
/// Tuples, ADT/poly-variant constructors, records, projections, custom indexing, and Bigarray `.{}`.
mod expr_containers;
/// Let bindings, `function`/`match` arms, deep/shallow effect handlers, `let*` ops, and `@tail_mod_cons`.
mod expr_control_effects;
/// Core expression dispatch, constants, identifiers, sequences, loops, coercions, and object sends.
mod expr_core;
/// OCaml 5.5 constructive `let rec` value-initialization staticness and recursion-safety analysis.
mod let_and_rec;
/// Pattern type inference, GADT/record/variant pattern checking, and asymmetric or-pattern checks.
mod pat_typing;
/// OCaml 5.0-5.5 standard feature gates, scoped warning/alert filters, and attribute payload extractors.
mod standards_and_diag;
/// Surface TypeExpr lowering, type/extension/exception/external registration, and PPX error extensions.
mod struct_and_ext;
/// Record/variant declaration elaboration, cyclic alias & unboxed validation, variance, and injectivity.
mod type_decls;

use crate::format_gadt::FormatGadtNode;
use crate::gadts::bind_locally_abstract_types_at_level;
use crate::modules::check_mod_type;
use crate::resolve::LexicalEnv;
use crate::resolve::SymbolTable;
use crate::types::ExtractedDocstring;
use crate::types::FieldInfo;
use crate::types::LexicalScopeSnapshot;
use crate::types::PrimTy;
use crate::types::ResolvedIndexOp;
use crate::types::SemTypeKind;
use crate::types::SkolemInfo;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeId;
use crate::types::TypeScheme;
use crate::types::builtin_stamps;
use crate::unify::UnifyMode;
use crate::unify::span_to_site;
use crate::unify::unify;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_error::warnings::AlertFilterSet;
use olang_error::warnings::OcamlWarningNumber;
use olang_error::warnings::WarningFilterSet;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::Attribute;
use olang_syntax::ast::Constant;
use olang_syntax::ast::Expr;
use olang_syntax::ast::FuncParam;
use olang_syntax::ast::ParamLabel;
use olang_syntax::lexer::IntSuffix;
use olang_syntax::source_map::SourceMap;
use olang_types::compiler::ExprId;
use olang_types::compiler::PatId;
use olang_types::compiler::StampId;
use olang_types::compiler::SymbolId;
use olang_types::compiler::TypeLevel;
use olang_types::modes::DiagnosticKind;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

use self::expr_apply::extract_explicit_poly_param;
pub use self::expr_apply::peel_arrow_codomain;
pub use self::standards_and_diag::extract_attr_string_payload;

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
    /// Constructs a numbered OCaml semantic warning (`[W<code>] <detail>`).
    ///
    /// # Arguments
    /// * `file` - Logical source file path.
    /// * `line` - 1-based logical line number.
    /// * `column` - 1-based UTF-8 column number.
    /// * `code` - [`OcamlWarningNumber`] code (`W8`, `W10`, `W11`, `W23`, etc.).
    /// * `detail` - Human-readable warning message body.
    ///
    /// # Returns
    /// Initialized [`SemaDiagnostic`] warning.
    #[must_use]
    pub fn warning_with_code(
        file: std::path::PathBuf,
        line: usize,
        column: usize,
        code: OcamlWarningNumber,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            file,
            line,
            column,
            kind: DiagnosticKind::Warning,
            message: format!("[W{}] {}", code.code(), detail.into()),
        }
    }

    /// Extracts the [`OcamlWarningNumber`] attached to this warning diagnostic, if present.
    ///
    /// # Returns
    /// `Some(OcamlWarningNumber)` for warning diagnostics carrying a `[W<code>]` tag.
    #[must_use]
    pub fn warning_number(&self) -> Option<OcamlWarningNumber> {
        if self.kind != DiagnosticKind::Warning {
            return None;
        }
        if let Some(rest) = self.message.strip_prefix("[W")
            && let Some((digits, _)) = rest.split_once(']')
            && let Ok(num) = digits.parse::<u8>()
            && let Ok(code) = OcamlWarningNumber::new(num)
        {
            return Some(code);
        }
        None
    }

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

    /// Converts a fatal [`OlangError`] into a structured [`SemaDiagnostic`] error record.
    ///
    /// # Arguments
    /// * `err` - Source [`OlangError`] emitted by lexing, parsing, or semantic checking.
    /// * `fallback_file` - Default file path used when `err` does not carry source coordinates.
    ///
    /// # Returns
    /// [`SemaDiagnostic`] with [`DiagnosticKind::Error`] severity.
    #[must_use]
    pub fn from_olang_error(err: &OlangError, fallback_file: &std::path::Path) -> Self {
        if let OlangError::UnsupportedOcamlStandard {
            file,
            line,
            column,
            feature,
            required_standard,
            active_standard,
        } = err
        {
            return Self {
                file: file.clone(),
                line: *line,
                column: *column,
                kind: DiagnosticKind::Error,
                message: format!(
                    "{feature} requires {required_standard}, but active target standard is {active_standard}"
                ),
            };
        }
        Self {
            file: fallback_file.to_path_buf(),
            line: 1,
            column: 1,
            kind: DiagnosticKind::Error,
            message: err.to_string(),
        }
    }
}

/// Bindings and existential skolems introduced while checking a [`olang_syntax::ast::Pattern`].
#[derive(Clone, Debug, Default)]
pub struct PatBindings {
    /// Bound value identifiers `(name -> (TypeId, SymbolId))`.
    pub vars: BTreeMap<String, (TypeId, SymbolId)>,
    /// Existential skolems minted inside GADT constructor patterns.
    pub existentials: Vec<SkolemInfo>,
}

impl PatBindings {
    /// Inserts a bound pattern variable, rejecting duplicate bindings within the same non-`Or` pattern.
    ///
    /// # Arguments
    /// * `name` - Bound variable name.
    /// * `binding` - `(TypeId, SymbolId)` pair.
    /// * `source_map` - [`SourceMap`] for diagnostics.
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError::PatternCheck`] if `name` is already bound in `self`.
    pub fn insert_unique(
        &mut self,
        name: String,
        binding: (TypeId, SymbolId),
        source_map: &SourceMap,
        span: SourceSpan,
    ) -> OlangResult<()> {
        if self.vars.contains_key(&name) {
            let loc = source_map.resolve_offset(span.start());
            return Err(OlangError::PatternCheck {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                reason: format!("variable '{name}' is bound several times in this matching"),
            });
        }
        self.vars.insert(name, binding);
        Ok(())
    }

    /// Merges disjoint [`PatBindings`] from a sibling sub-pattern into `self`.
    ///
    /// # Arguments
    /// * `other` - Sibling [`PatBindings`] to merge.
    /// * `source_map` - [`SourceMap`] for diagnostics.
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError::PatternCheck`] if any variable appears in both `self` and `other`.
    pub fn merge_disjoint(
        &mut self,
        other: Self,
        source_map: &SourceMap,
        span: SourceSpan,
    ) -> OlangResult<()> {
        for (name, binding) in other.vars {
            self.insert_unique(name, binding, source_map, span)?;
        }
        self.existentials.extend(other.existentials);
        Ok(())
    }
}

/// Generalized `(name, TypeScheme)` bindings paired with [`BoundVarSymbol`] records for a `let` group.
type LetBindingGroupOutput = (Vec<(String, TypeScheme)>, Vec<BoundVarSymbol>);

/// Accumulator for generalized schemes and symbol records across a `let ... and ...` binding group.
struct LetGroupAcc {
    /// Variable names already bound in the active `let` group.
    group_seen: BTreeSet<String>,
    /// Generalized `(name, TypeScheme)` pairs in declaration order.
    evaluated: Vec<(String, TypeScheme)>,
    /// Minted [`BoundVarSymbol`] records for unused-variable and `unused-rec-flag` checks.
    sym_records: Vec<BoundVarSymbol>,
}

/// Bound variable record returned by [`TypeChecker::check_let_bindings_detailed`] for unused/rec warning checks.
#[derive(Clone, Debug)]
pub struct BoundVarSymbol {
    /// Source-level bound variable identifier.
    pub name: String,
    /// Minted [`SymbolId`] in [`SymbolTable`].
    pub sym: SymbolId,
    /// Source span of the enclosing `let` binding.
    pub span: SourceSpan,
    /// Combined binding and pattern [`Attribute`]s (for scoped `[@warning]`).
    pub attrs: Vec<Attribute>,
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
    /// Active Hindley-Milner [`TypeLevel`].
    pub level: TypeLevel,
    /// Active lexical/branch scope depth for GADT & local-type escape checks.
    pub scope_depth: u32,
    /// Surface `'a` -> [`TypeId`] table scoped to the current declaration/annotation.
    pub type_var_env: BTreeMap<String, TypeId>,
    /// Active enclosing object `self` [`TypeId`] (sealed to public methods for `{< ... >}` and escaping `self`).
    pub active_self_ty: Option<TypeId>,
    /// Active internal `(self_binder_names, internal_self_ty)` allowing `self#private_method` inside object bodies.
    pub active_internal_self: Option<(BTreeSet<String>, TypeId)>,
    /// Decorated inferred [`TypeId`] per [`ExprId`].
    pub expr_types: BTreeMap<ExprId, TypeId>,
    /// Leading [`ParamLabel::Optional`] argument erasure counts (`?opt:None`) keyed by [`ExprId`].
    pub erased_optional_args: BTreeMap<ExprId, usize>,
    /// Decorated inferred [`TypeId`] per [`PatId`].
    pub pat_types: BTreeMap<PatId, TypeId>,
    /// Resolved custom and `Bigarray` indexing operators keyed by [`ExprId`].
    pub resolved_index_ops: BTreeMap<ExprId, ResolvedIndexOp>,
    /// Synthesized compile-time `CamlinternalFormatBasics` GADT AST nodes keyed by [`ExprId`].
    pub format_gadt_ast: BTreeMap<ExprId, FormatGadtNode>,
    /// Local lexical scope snapshots for `olang-lsp` completion and `.ocmt` v2 serialization.
    pub scope_snapshots: Vec<LexicalScopeSnapshot>,
    /// Extracted `(** ... *)` docstrings attached to items.
    pub docstrings: Vec<ExtractedDocstring>,
    /// Synthetic [`StampId`]s minted for `ConstructorArgs::InlineRecord` payloads (excluded from ambient `self.env.fields`).
    pub inline_record_stamps: BTreeSet<StampId>,
    /// Accumulated non-fatal warnings (`not exhaustive`, `unused` arm, `useless-record-with`).
    pub warnings: Vec<SemaDiagnostic>,
    /// Active OCaml 5.5 numbered warning filter set (`-w` / `[@@@ocaml.warning]`).
    pub warning_filters: WarningFilterSet,
    /// Active OCaml 5.5 alert filter set (`-alert` / `[@@@ocaml.alert]`).
    pub alert_filters: AlertFilterSet,
    /// Whether `-no-alias-deps` deferred root module-alias binding is active.
    pub alias_deps: crate::SemaAliasDepsMode,
    /// Active OCaml 5.0–5.5 target language standard enforced on era-gated syntax and types.
    pub standard: olang_types::OcamlStandard,
    /// Whether the currently evaluated expression sits in syntactic tail position (for `W51` `[@tailcall]`).
    pub in_tail_position: bool,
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
    pub fn new(
        ast: &'a AstArena,
        source_map: &'a SourceMap,
        arena: &'a mut TypeArena,
        env: &'a mut LexicalEnv,
        symbols: &'a mut SymbolTable,
    ) -> Self {
        let standard = env.standard();
        Self {
            ast,
            source_map,
            arena,
            env,
            symbols,
            level: TypeLevel::ROOT,
            scope_depth: 0,
            type_var_env: BTreeMap::new(),
            active_self_ty: None,
            active_internal_self: None,
            expr_types: BTreeMap::new(),
            erased_optional_args: BTreeMap::new(),
            pat_types: BTreeMap::new(),
            resolved_index_ops: BTreeMap::new(),
            format_gadt_ast: BTreeMap::new(),
            scope_snapshots: Vec::new(),
            docstrings: Vec::new(),
            inline_record_stamps: BTreeSet::new(),
            warnings: Vec::new(),
            warning_filters: WarningFilterSet::default(),
            alert_filters: AlertFilterSet::default(),
            alias_deps: crate::SemaAliasDepsMode::TrackAliasDeps,
            standard,
            in_tail_position: false,
        }
    }
}

impl TypeChecker<'_> {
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
                let _ = bind_locally_abstract_types_at_level(
                    self.arena,
                    self.env,
                    names,
                    self.scope_depth.saturating_add(1),
                    self.level,
                );
                Ok(None)
            }
            FuncParam::Module { name, sig_ty } => {
                let mt_span = self.ast.get(*sig_ty)?.span;
                let sid = check_mod_type(self, *sig_ty)?;
                self.check_module_param_era(*sig_ty, sid, None, mt_span)?;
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
            } => {
                let (lbl, dom, _) = self.bind_val_param(label, *default, *pat)?;
                Ok(Some((lbl, dom)))
            }
        }
    }

    /// Binds a value parameter `(label, default, pat)` into `self.env` and returns `(label, domain_ty, bindings)`.
    ///
    /// # Arguments
    /// * `label` - [`ParamLabel`].
    /// * `default` - Optional default value [`ExprId`].
    /// * `pat` - Bound parameter [`PatId`].
    ///
    /// # Returns
    /// Triple `(label, arrow_domain_ty, PatBindings)`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on pattern or default expression type mismatch.
    fn bind_val_param(
        &mut self,
        label: &ParamLabel,
        default: Option<ExprId>,
        pat: PatId,
    ) -> OlangResult<(ParamLabel, TypeId, PatBindings)> {
        let (_, raw_dom) = self.arena.fresh_var(self.level);
        if let ParamLabel::Optional(_) = label {
            let opt_dom = self.arena.alloc(Ty::Constr {
                stamp: builtin_stamps::OPTION,
                display_name: String::from("option"),
                args: vec![raw_dom],
            });
            if let Some(def_expr) = default {
                let def_ty = self.check_expr_non_tail(def_expr, Some(raw_dom))?;
                let site = span_to_site(self.source_map, self.ast.get(def_expr)?.span);
                unify(self.arena, def_ty, raw_dom, UnifyMode::Standard, &site)?;
                let bindings = self.check_pattern(pat, raw_dom, None)?;
                self.commit_pat_bindings(&bindings);
                return Ok((label.clone(), opt_dom, bindings));
            }
            let bindings = self.check_pattern(pat, opt_dom, None)?;
            self.commit_pat_bindings(&bindings);
            Ok((label.clone(), opt_dom, bindings))
        } else {
            let bindings = self.check_pattern(pat, raw_dom, None)?;
            self.commit_pat_bindings(&bindings);
            // Preserve OCaml 5.5 `(f : 'a. 'a -> 'a)` polytype on the arrow domain!
            let dom = extract_explicit_poly_param(self, pat)?.unwrap_or(raw_dom);
            Ok((label.clone(), dom, bindings))
        }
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
}

impl TypeChecker<'_> {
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
}

impl TypeChecker<'_> {
    /// Type-checks `expr_id` in non-tail position, restoring `self.in_tail_position` afterward.
    ///
    /// # Arguments
    /// * `expr_id` - Surface [`ExprId`].
    /// * `expected` - Optional expected [`TypeId`].
    ///
    /// # Returns
    /// Inferred [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on semantic errors.
    pub fn check_expr_non_tail(
        &mut self,
        expr_id: ExprId,
        expected: Option<TypeId>,
    ) -> OlangResult<TypeId> {
        let saved = self.in_tail_position;
        self.in_tail_position = false;
        let res = self.check_expr(expr_id, expected);
        self.in_tail_position = saved;
        res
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
        let raw_ty = self.check_expr_kind(expr_id, &node.kind, node.span, expected)?;
        let (ty, erased_opts) = if matches!(node.kind, Expr::Function(_)) {
            (raw_ty, 0)
        } else {
            self.maybe_erase_leading_optionals(raw_ty, expected)
        };
        if erased_opts > 0 {
            self.erased_optional_args.insert(expr_id, erased_opts);
        }
        self.expr_types.insert(expr_id, ty);
        Ok(ty)
    }

    /// Peels leading [`ParamLabel::Optional`] parameters from `raw_ty` when `expected` is a concrete
    /// arrow type (including parameterized aliases like `'a Shrink.t`) that does not accept those optional labels.
    ///
    /// # Arguments
    /// * `raw_ty` - Raw inferred [`TypeId`] of the expression.
    /// * `expected` - Optional expected [`TypeId`] from bidirectional context.
    ///
    /// # Returns
    /// Pair `(effective_ty, erased_optional_count)`.
    fn maybe_erase_leading_optionals(
        &mut self,
        raw_ty: TypeId,
        expected: Option<TypeId>,
    ) -> (TypeId, usize) {
        expected.map_or((raw_ty, 0), |exp_ty| {
            self.arena.erase_unmatched_leading_optionals(raw_ty, exp_ty)
        })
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
