// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Core OCaml 5.5.2 `TypeChecker` for declarations, patterns, and expressions.
//!
//! Coordinates `resolve`, `unify`, `gadts`, `rows`, `classes`, `ocaml55_typing`, `modules`, and
//! `patterns` to decorate every expression with its inferred [`TypeId`] and emit exhaustiveness
//! and redundancy diagnostics.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::{
    OlangError, OlangResult,
    warnings::{
        AlertDisposition, AlertFilterSet, AlertName, OcamlWarningNumber, WarningDisposition,
        WarningFilterSet,
    },
};
use olang_syntax::{
    ast::{
        AstArena, AttrPayload, Attribute, BoolLit, CallArg, ClassDecl, ClassExpr, ClassField,
        ClosedFlag, Constant, ConstructorArgs, ConstructorDecl, ConstructorHead, CustomIndexOp,
        ExceptionDecl, ExceptionDeclKind, Expr, ExternalDecl, FuncParam, FunctionExpr,
        IndexBracket, IndexOpAccess, IndexOpArity, InjectivityFlag, LetBinding, LetOpBinding,
        LetTypeConstraint, LocalDeclItem, MatchArm, MatchRhs, ModExpr, ModPath, MutableFlag,
        ObjectBody, ObjectTypeField, OverrideFlag, PackageType, ParamLabel, Pattern,
        PolyVariantField, PolyVariantKind, PresenceFlag, PrivateFlag, QualIdent, RecFlag,
        RecordExprField, RecordFieldDecl, RecordPatField, StructItem, TypeDecl, TypeDeclKind,
        TypeExpr, TypeExtension, ValueName, Variance,
    },
    lexer::IntSuffix,
    source_map::SourceMap,
};
use olang_types::{
    compiler::{
        ClassExprId, ExprId, LabelIdent, LowerIdent, ModExprId, OperatorIdent, PatId, StampId,
        SymbolId, TypeExprId, TypeLevel, TypeVarId, UpperIdent,
    },
    modes::DiagnosticKind,
    span::SourceSpan,
};

use crate::{
    classes::{check_immediate_object, check_new_instance, check_subtype},
    format_gadt::{FormatGadtNode, extract_expected_format6, synthesize_format6_gadt},
    gadts::{
        bind_locally_abstract_types_at_level, check_no_scope_escape, instantiate_ctor_expr,
        instantiate_ctor_pat, unify_ctor_pattern_head, verify_refutation_clause,
    },
    modules::{check_mod_expr, check_mod_type},
    ocaml55_typing::{
        check_array_expr, check_atomic_loc_expr, check_effect_arm_pattern, check_let_local_item,
        check_poly_argument, check_tuple_pattern, expected_head_is_iarray,
        extract_atomic_field_flag, has_attr_named,
    },
    patterns::analyze_match_arms,
    resolve::{
        DisambiguationOutcome, LexicalEnv, Namespace, SymbolTable, arr, arr2, value_name_key,
    },
    rows::{PolyTagHashTable, expand_poly_type_dispatch},
    types::{
        AtomicFieldFlag, CtorInfo, CtorPayload, ExternalAllocMode, ExternalDeclMeta,
        ExtractedDocstring, FieldInfo, GadtFlag, LexicalScopeSnapshot, ModuleSigBody,
        ObjMethodEntry, ObjRowState, Polarity, PolyRowState, PolyTagSpec, PrimTy, ResolvedIndexOp,
        SemSig, SemTypeKind, SkolemInfo, Ty, TypeArena, TypeDeclInfo, TypeId, TypeScheme,
        UnboxedFlag, builtin_stamps,
    },
    unify::{
        UnifyMode, classify_expansiveness, constructor_param_injective, constructor_param_variance,
        generalize, is_unifiable_speculative, labels_equal, span_to_site, unify,
    },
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

/// Bindings and existential skolems introduced while checking a [`Pattern`].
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

    /// Verifies that [`Self::standard`] enables a language feature introduced in `required`.
    ///
    /// # Arguments
    /// * `required` - Minimum [`olang_types::OcamlStandard`] supporting `feature`.
    /// * `feature` - Human-readable description of the gated construct.
    /// * `span` - Offending [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError::UnsupportedOcamlStandard`] when `!self.standard.supports(required)`.
    pub fn require_standard(
        &self,
        required: olang_types::OcamlStandard,
        feature: &str,
        span: SourceSpan,
    ) -> OlangResult<()> {
        if !self.standard.supports(required) {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::UnsupportedOcamlStandard {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                feature: feature.to_owned(),
                required_standard: required.as_token(),
                active_standard: self.standard.as_token(),
            });
        }
        Ok(())
    }

    /// Enforces OCaml 5.5 era gating on `(module M : S)` function parameters when `S` is a
    /// non-package module type (`sig ... end` or functor) or when abstract types of `S` escape
    /// into `codomain`.
    ///
    /// # Arguments
    /// * `sig_ty` - Surface [`olang_types::compiler::ModTypeId`] annotation on the module parameter.
    /// * `sid` - Elaborated [`crate::types::SigId`] of `sig_ty`.
    /// * `codomain` - Optional arrow codomain [`TypeId`] checked for dependent abstract stamps.
    /// * `span` - Parameter or function [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError::UnsupportedOcamlStandard`] when OCaml 5.5 modular explicits are used under `< V5_5`.
    fn check_module_param_era(
        &self,
        sig_ty: olang_types::compiler::ModTypeId,
        sid: crate::types::SigId,
        codomain: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<()> {
        if self.standard.supports(olang_types::OcamlStandard::V5_5) {
            return Ok(());
        }
        let is_inline_mod_type = self.ast.get(sig_ty).is_ok_and(|mt_node| {
            !matches!(
                mt_node.kind,
                olang_syntax::ast::ModType::Path(_) | olang_syntax::ast::ModType::With { .. }
            )
        });
        let requires_55 = is_inline_mod_type
            || self.arena.get_sig(sid).is_ok_and(|sem| match sem {
                SemSig::Functor { .. } => true,
                SemSig::Structure(body) => codomain.is_some_and(|cod| {
                    let mut referenced = BTreeSet::new();
                    crate::cmi::collect_ty_referenced_stamps(
                        self.arena,
                        cod,
                        &mut BTreeSet::new(),
                        &mut BTreeSet::new(),
                        &mut referenced,
                    );
                    body.types.values().any(|st| {
                        referenced.contains(st)
                            && self
                                .arena
                                .get_type_decl(*st)
                                .is_some_and(|d| matches!(d.kind, SemTypeKind::Abstract))
                    })
                }),
            });
        if requires_55 {
            return self.require_standard(
                olang_types::OcamlStandard::V5_5,
                "modular explicits",
                span,
            );
        }
        Ok(())
    }

    /// Emits a numbered OCaml semantic warning according to `self.warning_filters`.
    ///
    /// # Arguments
    /// * `span` - Offending [`SourceSpan`].
    /// * `code` - [`OcamlWarningNumber`] code.
    /// * `detail` - Human-readable warning message.
    ///
    /// # Errors
    /// Returns [`OlangError::PatternCheck`] if `code` is configured as [`WarningDisposition::FatalError`].
    pub fn emit_warning(
        &mut self,
        span: SourceSpan,
        code: OcamlWarningNumber,
        detail: impl Into<String>,
    ) -> OlangResult<()> {
        let loc = self.source_map.resolve_offset(span.start());
        let msg = detail.into();
        match self.warning_filters.disposition(code) {
            WarningDisposition::Suppressed => Ok(()),
            WarningDisposition::EmitWarning => {
                self.warnings.push(SemaDiagnostic::warning_with_code(
                    loc.file,
                    loc.line.get(),
                    loc.column.get(),
                    code,
                    msg,
                ));
                Ok(())
            }
            WarningDisposition::FatalError => Err(OlangError::PatternCheck {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                reason: format!("warning {} promoted to fatal error: {msg}", code.code()),
            }),
        }
    }

    /// Emits an OCaml `[@@deprecated]` (`W3`) or `[@@alert <name> "<msg>"]` diagnostic gated by
    /// `self.alert_filters` and `self.warning_filters`.
    ///
    /// # Arguments
    /// * `span` - Reference [`SourceSpan`].
    /// * `alert_category` - Alert category name (`"deprecated"`, `"unsafe"`, etc.).
    /// * `item_label` - Human-readable referenced item description.
    /// * `message` - Optional custom message attached to the alert attribute.
    ///
    /// # Errors
    /// Returns [`OlangError::PatternCheck`] if the alert or `W3` is configured as fatal.
    pub fn emit_alert(
        &mut self,
        span: SourceSpan,
        alert_category: &str,
        item_label: &str,
        message: &str,
    ) -> OlangResult<()> {
        let detail = if message.is_empty() {
            format!("alert {alert_category}: {item_label}")
        } else {
            format!("alert {alert_category}: {item_label}\n{message}")
        };
        if let Ok(aname) = AlertName::new(alert_category) {
            match self.alert_filters.disposition(&aname) {
                AlertDisposition::Suppressed => return Ok(()),
                AlertDisposition::FatalError => {
                    let loc = self.source_map.resolve_offset(span.start());
                    return Err(OlangError::PatternCheck {
                        file: loc.file,
                        line: loc.line.get(),
                        column: loc.column.get(),
                        reason: format!("alert {alert_category} promoted to fatal error: {detail}"),
                    });
                }
                AlertDisposition::EmitAlert => {}
            }
        }
        if alert_category == "deprecated" {
            let dep_msg = if message.is_empty() {
                format!("deprecated: {item_label}")
            } else {
                format!("deprecated: {item_label} — {message}")
            };
            return self.emit_warning(span, OcamlWarningNumber::DEPRECATED, dep_msg);
        }
        let loc = self.source_map.resolve_offset(span.start());
        self.warnings.push(SemaDiagnostic {
            file: loc.file,
            line: loc.line.get(),
            column: loc.column.get(),
            kind: DiagnosticKind::Warning,
            message: format!("[alert {alert_category}] {detail}"),
        });
        Ok(())
    }

    /// Checks and emits any `[@@deprecated]` / `[@@alert]` annotations attached to `(ns, module_path, name)`.
    ///
    /// # Arguments
    /// * `ns` - Target [`Namespace`].
    /// * `module_path` - Optional qualifying [`ModPath`].
    /// * `name` - Unqualified identifier string.
    /// * `span` - Reference [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if a triggered alert is promoted to a fatal error.
    pub fn check_and_emit_item_alerts(
        &mut self,
        ns: Namespace,
        module_path: Option<&ModPath>,
        name: &str,
        span: SourceSpan,
    ) -> OlangResult<()> {
        let alerts = self.env.lookup_item_alerts(
            self.arena,
            (ns, module_path, name),
            self.source_map,
            span,
            self.symbols,
        );
        if alerts.is_empty() {
            return Ok(());
        }
        let label = module_path.map_or_else(
            || name.to_owned(),
            |mp| format!("{}.{name}", crate::resolve::format_mod_path(mp)),
        );
        for (cat, msg) in alerts {
            self.emit_alert(span, &cat, &label, &msg)?;
        }
        Ok(())
    }

    /// Emits `W40` (`name-out-of-scope`), `W41` (`ambiguous-name`), or `W42` (`disambiguated-name`)
    /// based on a constructor or record-field [`DisambiguationOutcome`].
    ///
    /// # Arguments
    /// * `outcome` - [`DisambiguationOutcome`] produced by [`LexicalEnv`].
    /// * `kind_noun` - `"constructor"` or `"field"`.
    /// * `name` - Resolved identifier text.
    /// * `owner_name` - Owning type display name.
    /// * `span` - Reference [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if the triggered disambiguation warning is promoted to fatal.
    pub fn emit_disambiguation_warning(
        &mut self,
        outcome: DisambiguationOutcome,
        kind_noun: &str,
        name: &str,
        owner_name: &str,
        span: SourceSpan,
    ) -> OlangResult<()> {
        match outcome {
            DisambiguationOutcome::Direct => Ok(()),
            DisambiguationOutcome::OutOfScope => self.emit_warning(
                span,
                OcamlWarningNumber::NAME_OUT_OF_SCOPE,
                format!(
                    "{name} was selected from type {owner_name}. It is not visible in the current scope."
                ),
            ),
            DisambiguationOutcome::Ambiguous => self.emit_warning(
                span,
                OcamlWarningNumber::AMBIGUOUS_NAME,
                format!("{kind_noun} {name} belongs to several types in scope"),
            ),
            DisambiguationOutcome::Disambiguated => self.emit_warning(
                span,
                OcamlWarningNumber::DISAMBIGUATED_NAME,
                format!(
                    "this use of {kind_noun} {name} relies on type-directed disambiguation (selected from {owner_name})"
                ),
            ),
        }
    }

    /// Opens `body` into `self.env` while tracking `W33`/`W66` unused opens and emitting `W44`/`W45`
    /// open-shadowing warnings on non-`open!` statements.
    ///
    /// # Arguments
    /// * `body` - Opened [`ModuleSigBody`].
    /// * `module_name` - Display name of the opened module.
    /// * `override_flag` - `Fresh` (`open`) vs `Override` (`open!`).
    /// * `span` - [`SourceSpan`] of the `open` statement.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `W44` or `W45` is promoted to fatal.
    pub fn open_sig_body_with_warnings(
        &mut self,
        body: &ModuleSigBody,
        module_name: &str,
        override_flag: OverrideFlag,
        span: SourceSpan,
    ) -> OlangResult<()> {
        let (shadowed_idents, shadowed_labels_ctors) =
            self.env
                .open_sig_body_tracked(body, module_name, override_flag, span);
        if override_flag == OverrideFlag::Fresh {
            for desc in shadowed_idents {
                self.emit_warning(
                    span,
                    OcamlWarningNumber::OPEN_SHADOW_IDENTIFIER,
                    format!("this open statement shadows the {desc}"),
                )?;
            }
            for desc in shadowed_labels_ctors {
                self.emit_warning(
                    span,
                    OcamlWarningNumber::OPEN_SHADOW_LABEL_CONSTRUCTOR,
                    format!("this open statement shadows the {desc}"),
                )?;
            }
        }
        Ok(())
    }

    /// Emits `W33` (`unused-open`) and `W66` (`unused-open-bang`) for all unused `open` statements
    /// in the innermost [`LexicalEnv`] scope frame before popping it.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `W33` or `W66` is promoted to fatal.
    pub fn emit_unused_opens_in_top_scope(&mut self) -> OlangResult<()> {
        for unused in self.env.take_unused_opens_in_top_scope() {
            match unused.override_flag {
                OverrideFlag::Fresh => self.emit_warning(
                    unused.span,
                    OcamlWarningNumber::UNUSED_OPEN,
                    format!("unused open {}.", unused.module_name),
                )?,
                OverrideFlag::Override => self.emit_warning(
                    unused.span,
                    OcamlWarningNumber::UNUSED_OPEN_BANG,
                    format!("unused open! {}.", unused.module_name),
                )?,
            }
        }
        Ok(())
    }

    /// Extracts `[@@deprecated ...]` and `[@@alert <cat> "<msg>"]` pairs from `attrs`, plus any
    /// `(** ... *)` `ocaml.doc` / `ocaml.text` docstrings into `self.docstrings`.
    ///
    /// # Arguments
    /// * `attrs` - Surface [`Attribute`] slice.
    /// * `item_name` - Optional item identifier for docstring attachment.
    /// * `fallback_span` - Item [`SourceSpan`].
    ///
    /// # Returns
    /// Extracted `(alert_category, message)` list.
    pub fn collect_item_alerts_and_docs(
        &mut self,
        attrs: &[Attribute],
        item_name: Option<&str>,
        fallback_span: SourceSpan,
    ) -> Vec<(String, String)> {
        let mut alerts = Vec::new();
        for attr in attrs {
            let raw = attr.name.as_str();
            if matches!(raw, "deprecated" | "ocaml.deprecated") {
                let msg = extract_attr_string_payload(self.ast, &attr.payload).unwrap_or_default();
                alerts.push((String::from("deprecated"), msg));
            } else if matches!(raw, "alert" | "ocaml.alert") {
                if let Some((cat, msg)) = extract_alert_attr_payload(self.ast, &attr.payload) {
                    alerts.push((cat, msg));
                }
            } else if matches!(raw, "ocaml.doc" | "doc" | "ocaml.text")
                && let Some(doc_body) = extract_attr_string_payload(self.ast, &attr.payload)
            {
                self.docstrings.push(ExtractedDocstring {
                    span: fallback_span,
                    item_name: item_name.map(str::to_owned),
                    body: doc_body,
                });
            }
        }
        alerts
    }

    /// Validates built-in compiler attributes on `attrs`, emitting `W54` (`duplicated-attribute`)
    /// on duplicate built-ins and `W53` (`misplaced-attribute`) on built-in attributes outside `allowed_builtins`.
    ///
    /// Unknown user/PPX attributes (`[@my_ppx]`, `[@attr]`) are ignored without warning.
    ///
    /// # Arguments
    /// * `attrs` - Surface [`Attribute`] slice.
    /// * `allowed_builtins` - Base built-in attribute names valid in this context (`"unboxed"`, `"inline"`, etc.).
    ///
    /// # Errors
    /// Returns [`OlangError`] if `W53` or `W54` is promoted to fatal.
    pub fn validate_builtin_attributes(
        &mut self,
        attrs: &[Attribute],
        allowed_builtins: &[&str],
    ) -> OlangResult<()> {
        const KNOWN_BUILTINS: &[&str] = &[
            "unboxed",
            "untagged",
            "noalloc",
            "immediate",
            "immediate64",
            "tailcall",
            "tail_mod_cons",
            "atomic",
            "inline",
            "inlined",
            "specialise",
            "specialised",
            "local",
            "poll",
            "cold",
        ];
        let mut seen = BTreeSet::new();
        for attr in attrs {
            let raw = attr.name.as_str();
            if matches!(
                raw,
                "warning"
                    | "ocaml.warning"
                    | "w"
                    | "warnerror"
                    | "ocaml.warnerror"
                    | "warn_error"
                    | "ocaml.warn_error"
                    | "alert"
                    | "ocaml.alert"
                    | "deprecated"
                    | "ocaml.deprecated"
                    | "doc"
                    | "ocaml.doc"
                    | "ocaml.text"
            ) {
                continue;
            }
            let base = raw.strip_prefix("ocaml.").unwrap_or(raw);
            if !KNOWN_BUILTINS.contains(&base) {
                continue;
            }
            if !seen.insert(base) {
                self.emit_warning(
                    attr.span,
                    OcamlWarningNumber::DUPLICATED_ATTRIBUTE,
                    format!("the '{raw}' attribute is used more than once on this item"),
                )?;
            }
            if !allowed_builtins.contains(&base) {
                self.emit_warning(
                    attr.span,
                    OcamlWarningNumber::MISPLACED_ATTRIBUTE,
                    format!("the '{raw}' attribute cannot appear in this context"),
                )?;
            }
        }
        Ok(())
    }

    /// Runs `op` under any scoped `[@warning "..."]`, `[@warnerror "..."]`, or `[@alert "..."]`
    /// modifiers present in `attrs`, restoring the outer filter state afterward.
    ///
    /// # Arguments
    /// * `attrs` - Scoped [`Attribute`] slice.
    /// * `op` - Closure executed under the modified warning/alert filters.
    ///
    /// # Returns
    /// Result returned by `op`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if a filter string is malformed or `op` fails.
    pub fn with_scoped_warning_attrs<R, F>(&mut self, attrs: &[Attribute], op: F) -> OlangResult<R>
    where
        F: FnOnce(&mut Self) -> OlangResult<R>,
    {
        let saved_w = self.warning_filters;
        let saved_a = self.alert_filters.clone();
        let res = self
            .apply_scoped_warning_attrs(attrs)
            .and_then(|()| op(self));
        self.warning_filters = saved_w;
        self.alert_filters = saved_a;
        res
    }

    /// Applies scoped `[@warning "..."]`, `[@warnerror "..."]`, and `[@alert "..."]` attributes in `attrs`.
    ///
    /// # Arguments
    /// * `attrs` - Scoped [`Attribute`] slice to apply onto active warning and alert filter sets.
    ///
    /// # Errors
    /// Returns [`OlangError`] if any warning, warn-error, or alert specification string is invalid.
    fn apply_scoped_warning_attrs(&mut self, attrs: &[Attribute]) -> OlangResult<()> {
        for attr in attrs {
            let aname = attr.name.as_str();
            if matches!(aname, "warning" | "ocaml.warning" | "w") {
                if let Some(spec) = extract_attr_string_payload(self.ast, &attr.payload) {
                    self.warning_filters.apply_warning_spec(&spec)?;
                }
            } else if matches!(
                aname,
                "warnerror" | "ocaml.warnerror" | "warn_error" | "ocaml.warn_error"
            ) {
                if let Some(spec) = extract_attr_string_payload(self.ast, &attr.payload) {
                    self.warning_filters.apply_warn_error_spec(&spec)?;
                }
            } else if matches!(aname, "alert" | "ocaml.alert")
                && let Some(spec) = extract_attr_string_payload(self.ast, &attr.payload)
            {
                self.alert_filters.apply_alert_spec(&spec)?;
            }
        }
        Ok(())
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
                if items.iter().any(|(lbl, _)| lbl.is_some()) {
                    self.require_standard(
                        olang_types::OcamlStandard::V5_4,
                        "labeled tuple types",
                        node.span,
                    )?;
                }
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
            } => self.lower_arrow_type_expr(label, domain, codomain, node.span),
            TypeExpr::ModArrow { name, sig_ty, body } => {
                self.lower_mod_arrow_type_expr(name, sig_ty, body, node.span)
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
            TypeExpr::Extension { name, payload } => {
                Err(self.extension_error(name.as_str(), &payload, node.span))
            }
        }
    }

    /// Lowers a value arrow type `label:domain -> codomain` (enforcing OCaml `5.5` on polymorphic parameters).
    ///
    /// # Arguments
    /// * `label` - Parameter label (`Nolabel`, `Labelled`, or `Optional`).
    /// * `domain` - Domain [`TypeExprId`].
    /// * `codomain` - Codomain [`TypeExprId`].
    /// * `span` - Enclosing [`SourceSpan`].
    ///
    /// # Returns
    /// Lowered [`Ty::Arrow`] [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on sub-expression lowering or OCaml `< 5.5` polymorphic parameter rejection.
    fn lower_arrow_type_expr(
        &mut self,
        label: ParamLabel,
        domain: TypeExprId,
        codomain: TypeExprId,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let dom_ty = self.lower_type_expr(domain)?;
        if self
            .arena
            .repr(dom_ty)
            .ok()
            .and_then(|r| self.arena.get(r).ok())
            .is_some_and(|t| matches!(t, Ty::Poly(_)))
        {
            self.require_standard(
                olang_types::OcamlStandard::V5_5,
                "polymorphic function parameters",
                span,
            )?;
        }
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

    /// Lowers an OCaml `5.5` modular explicit arrow `(module M : S) -> body`.
    ///
    /// # Arguments
    /// * `name` - Bound module parameter [`UpperIdent`].
    /// * `sig_ty` - Parameter signature [`olang_types::compiler::ModTypeId`].
    /// * `body` - Result [`TypeExprId`].
    /// * `span` - Enclosing [`SourceSpan`].
    ///
    /// # Returns
    /// Lowered [`Ty::ModArrow`] [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on OCaml `< 5.5` standard rejection or signature error.
    fn lower_mod_arrow_type_expr(
        &mut self,
        name: UpperIdent,
        sig_ty: olang_types::compiler::ModTypeId,
        body: TypeExprId,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        self.require_standard(
            olang_types::OcamlStandard::V5_5,
            "modular explicits `(module M : S) -> ...`",
            span,
        )?;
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
        if args.len() != cls.type_params.len() {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::TypeMismatch {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                expected_ty: format!(
                    "{} type argument(s) for #{}",
                    cls.type_params.len(),
                    cls.name
                ),
                actual_ty: format!("{} type argument(s)", args.len()),
                detail: format!(
                    "class type #{} expects {} argument(s), applied to {}",
                    cls.name,
                    cls.type_params.len(),
                    args.len()
                ),
            });
        }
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
                row_tail: None,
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
        if stamp == builtin_stamps::IARRAY {
            self.require_standard(
                olang_types::OcamlStandard::V5_4,
                "immutable `'a iarray` type",
                span,
            )?;
        }
        self.check_and_emit_item_alerts(
            Namespace::Type,
            path.module_path.as_ref(),
            path.name.as_str(),
            span,
        )?;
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
        } else {
            let constraints = self.arena.type_param_constraints(stamp).to_vec();
            if !constraints.is_empty() {
                let param_vars = self
                    .arena
                    .get_type_decl(stamp)
                    .map_or_else(Vec::new, |d| d.param_vars.clone());
                if param_vars.len() == lowered_args.len() {
                    let mut subst = BTreeMap::new();
                    for (&pv, &arg_ty) in param_vars.iter().zip(lowered_args.iter()) {
                        subst.insert(pv, arg_ty);
                    }
                    let mut pm = BTreeMap::new();
                    let mut om = BTreeMap::new();
                    let site = span_to_site(self.source_map, span);
                    for (pidx, &arg_ty) in lowered_args.iter().enumerate() {
                        for &(c_idx, c_template) in &constraints {
                            if c_idx == pidx {
                                let inst_c = self
                                    .arena
                                    .substitute_vars(c_template, &subst, &mut pm, &mut om)?;
                                unify(self.arena, arg_ty, inst_c, UnifyMode::Standard, &site)?;
                            }
                        }
                    }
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
                row_tail: None,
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
        let mut row_hashes = PolyTagHashTable::new();
        let mut tags = BTreeMap::new();
        for f in fields {
            match f {
                PolyVariantField::Tag {
                    name,
                    empty_conjunct,
                    payloads,
                } => {
                    let _ = row_hashes.register_tag(name.as_str(), self.source_map, span)?;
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
                        for inh_tag in r.tags.keys() {
                            let _ = row_hashes.register_tag(inh_tag, self.source_map, span)?;
                        }
                        tags.extend(r.tags.clone());
                    }
                }
            }
        }
        let mut gt_set = BTreeSet::new();
        for t in gt_tags {
            let _ = row_hashes.register_tag(t.as_str(), self.source_map, span)?;
            gt_set.insert(t.as_str().to_owned());
        }
        Ok(self
            .arena
            .alloc_poly_row(PolyRowState {
                kind,
                tags,
                gt_tags: gt_set,
                row_tail: None,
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
                let _ = bind_locally_abstract_types_at_level(
                    self.arena,
                    self.env,
                    types,
                    self.scope_depth.saturating_add(1),
                    self.level,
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
            if local_scope_depth.is_some() {
                self.arena.set_local_stamp_level(stamp, self.level);
            }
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
        let mut group_ctors: BTreeSet<String> = BTreeSet::new();
        let mut group_fields: BTreeSet<String> = BTreeSet::new();
        for (d, &stamp) in decls.iter().zip(stamps.iter()) {
            self.validate_builtin_attributes(&d.attrs, &["unboxed", "immediate", "immediate64"])?;
            let t_alerts =
                self.collect_item_alerts_and_docs(&d.attrs, Some(d.name.as_str()), d.span);
            let info = self.elaborate_single_type_decl(d, stamp, local_scope_depth)?;
            if decls.len() > 1 {
                self.check_duplicate_type_group_members(
                    &info.kind,
                    &mut group_ctors,
                    &mut group_fields,
                    d.span,
                )?;
            }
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
            if !t_alerts.is_empty() {
                self.env
                    .insert_alerts(Namespace::Type, d.name.as_str(), t_alerts);
            }
        }
        validate_and_infer_type_decl_group(self.arena, decls, &mut elaborated, self.source_map)?;
        Ok(elaborated)
    }

    /// Emits `W30` (`duplicate-definitions`) when two mutually recursive types define the same constructor or label.
    ///
    /// # Arguments
    /// * `kind` - Elaborated [`SemTypeKind`] of the current declaration.
    /// * `group_ctors` - Constructor names already defined earlier in the recursive type group.
    /// * `group_fields` - Record field names already defined earlier in the recursive type group.
    /// * `span` - Current type declaration [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `W30` is promoted to a fatal warning-error.
    fn check_duplicate_type_group_members(
        &mut self,
        kind: &SemTypeKind,
        group_ctors: &mut BTreeSet<String>,
        group_fields: &mut BTreeSet<String>,
        span: SourceSpan,
    ) -> OlangResult<()> {
        match kind {
            SemTypeKind::Variant(ctors) => {
                for c in ctors {
                    if !group_ctors.insert(c.name.clone()) {
                        self.emit_warning(
                            span,
                            OcamlWarningNumber::DUPLICATE_DEFINITIONS,
                            format!(
                                "the constructor {} is defined in two mutually recursive types",
                                c.name
                            ),
                        )?;
                    }
                }
            }
            SemTypeKind::Record(fields) => {
                for f in fields {
                    if !group_fields.insert(f.name.clone()) {
                        self.emit_warning(
                            span,
                            OcamlWarningNumber::DUPLICATE_DEFINITIONS,
                            format!(
                                "the label {} is defined in two mutually recursive types",
                                f.name
                            ),
                        )?;
                    }
                }
            }
            SemTypeKind::Abstract
            | SemTypeKind::Alias(_)
            | SemTypeKind::Open
            | SemTypeKind::External(_) => {}
        }
        Ok(())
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
            TypeDeclKind::Record(rfields) => SemTypeKind::Record(
                self.elaborate_record_decl_fields(d, rfields, stamp, &param_vars, &param_tys)?,
            ),
            TypeDeclKind::Variant(cdecls) => {
                if !d.constraints.is_empty() && cdecls.iter().any(|cd| cd.gadt_ret.is_some()) {
                    self.emit_warning(
                        d.span,
                        OcamlWarningNumber::CONSTRAINT_ON_GADT,
                        "type constraints do not apply to GADT cases of variant types.",
                    )?;
                }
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

        let (final_manifest, final_kind) =
            self.apply_type_decl_constraints(d, stamp, (&param_vars, &param_tys), manifest, kind)?;
        let imm_flag = if has_attr_named(&d.attrs, "immediate") {
            crate::types::ImmediateFlag::Immediate
        } else if has_attr_named(&d.attrs, "immediate64") {
            crate::types::ImmediateFlag::Immediate64
        } else {
            crate::types::ImmediateFlag::Standard
        };
        self.arena.set_type_immediate(stamp, imm_flag);

        let info = TypeDeclInfo {
            stamp,
            display_name: d.name.as_str().to_owned(),
            param_vars,
            variances: d.params.iter().map(|p| p.variance).collect(),
            injectivities: d.params.iter().map(|p| p.injectivity).collect(),
            manifest: final_manifest,
            kind: final_kind,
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
    fn elaborate_record_decl_fields(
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
    fn apply_type_decl_constraints(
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
    fn lower_ctor_args(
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
        let ctors = self.elaborate_variant_ctors(&ext.constructors, stamp, &disp, &pvars, &ptys)?;
        if ext.private_flag == PrivateFlag::Private {
            for c in &ctors {
                self.arena.mark_private_ext_ctor(stamp, &c.name);
            }
        }
        Ok(ctors)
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
                let payload = self.lower_ctor_args(
                    args,
                    PrimTy::Exn.builtin_stamp(),
                    "exn",
                    &[],
                    &[],
                    exn.span,
                )?;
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
        let exn_alerts =
            self.collect_item_alerts_and_docs(&exn.attrs, Some(exn.name.as_str()), exn.span);
        let sym = self.symbols.record_def(
            Namespace::Constructor,
            exn.name.as_str(),
            Some(self.source_map.resolve_offset(exn.span.start())),
            None,
        );
        self.env.insert_ctor(info.clone(), Some(sym));
        if !exn_alerts.is_empty() {
            self.env
                .insert_alerts(Namespace::Constructor, exn.name.as_str(), exn_alerts);
        }
        Ok(info)
    }

    /// Extracts C ABI [`ExternalDeclMeta`] (`[@@noalloc]`, `[@unboxed]` / `[@untagged]`) from `ext`.
    ///
    /// # Arguments
    /// * `ext` - Surface [`ExternalDecl`].
    ///
    /// # Returns
    /// Populated [`ExternalDeclMeta`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    pub fn extract_external_meta(&self, ext: &ExternalDecl) -> OlangResult<ExternalDeclMeta> {
        let alloc_mode = if has_attr_named(&ext.attrs, "noalloc") {
            ExternalAllocMode::Noalloc
        } else {
            ExternalAllocMode::MayAllocate
        };
        let top_unboxed =
            has_attr_named(&ext.attrs, "unboxed") || has_attr_named(&ext.attrs, "untagged");
        let mut unboxed_args = Vec::new();
        let mut cur = ext.ty;
        loop {
            let tnode = self.ast.get(cur)?;
            if let TypeExpr::Arrow {
                domain, codomain, ..
            } = &tnode.kind
            {
                let dnode = self.ast.get(*domain)?;
                let arg_u = if top_unboxed
                    || has_attr_named(&dnode.attrs, "unboxed")
                    || has_attr_named(&dnode.attrs, "untagged")
                {
                    UnboxedFlag::Unboxed
                } else {
                    UnboxedFlag::Boxed
                };
                unboxed_args.push(arg_u);
                cur = *codomain;
            } else {
                let unboxed_return = if top_unboxed
                    || has_attr_named(&tnode.attrs, "unboxed")
                    || has_attr_named(&tnode.attrs, "untagged")
                {
                    UnboxedFlag::Unboxed
                } else {
                    UnboxedFlag::Boxed
                };
                return Ok(ExternalDeclMeta {
                    prim_names: ext.primitives.clone(),
                    alloc_mode,
                    unboxed_return,
                    unboxed_args,
                });
            }
        }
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
        self.validate_builtin_attributes(&ext.attrs, &["noalloc", "unboxed", "untagged"])?;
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
        let ext_alerts = self.collect_item_alerts_and_docs(&ext.attrs, Some(&key), ext.span);
        let sym = self.symbols.record_def(
            Namespace::Value,
            &key,
            Some(self.source_map.resolve_offset(ext.span.start())),
            Some(scheme.clone()),
        );
        self.env
            .insert_value(key.clone(), scheme.clone(), Some(sym));
        if !ext_alerts.is_empty() {
            self.env.insert_alerts(Namespace::Value, &key, ext_alerts);
        }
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
        self.pat_types.insert(pat_id, scrutinee_ty);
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
            Pattern::Record { fields, closed } => {
                self.check_record_pattern(&fields, closed, scrutinee_ty, inline_fields, node.span)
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
                check_effect_arm_pattern(self, eff_pat, cont_pat, scrutinee_ty, node.span)
            }
            Pattern::Open { module_path, pat } => {
                self.check_open_pattern(&module_path, pat, scrutinee_ty, inline_fields, node.span)
            }
            Pattern::Attributed { pat, attrs } => {
                self.validate_builtin_attributes(&attrs, &[])?;
                self.with_scoped_warning_attrs(&attrs, |tc| {
                    tc.check_pattern(pat, scrutinee_ty, inline_fields)
                })
            }
            Pattern::Extension { name, payload } => {
                Err(self.extension_error(name.as_str(), &payload, node.span))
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
        let mut b = PatBindings::default();
        let spec = if let Some(sub_pat) = arg {
            let (_, pty) = self.arena.fresh_var(self.level);
            b = self.check_pattern(sub_pat, pty, None)?;
            let is_wild_or_var =
                matches!(self.ast.get(sub_pat)?.kind, Pattern::Any | Pattern::Var(_));
            let sroot = self.arena.repr(scrutinee_ty)?;
            if is_wild_or_var
                && let Ty::PolyVariant(rid) = self.arena.get(sroot)?.clone()
                && let (_, srow) = self.arena.repr_poly_row(rid)?
                && srow.kind == PolyVariantKind::Closed
                && let Some(PolyTagSpec::Conjunctive { empty_present, .. }) = srow.tags.get(tag)
            {
                PolyTagSpec::Conjunctive {
                    empty_present: *empty_present,
                    payloads: vec![pty],
                }
            } else {
                PolyTagSpec::Single(pty)
            }
        } else {
            PolyTagSpec::Nullary
        };
        let mut tags = BTreeMap::new();
        tags.insert(tag.to_owned(), spec);
        let (_, row_ty) = self.arena.alloc_poly_row(PolyRowState {
            kind: PolyVariantKind::Open,
            tags,
            gt_tags: BTreeSet::new(),
            row_tail: None,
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
                    row_tail: None,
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
        b.insert_unique(
            alias.as_str().to_owned(),
            (alias_ty, sym),
            self.source_map,
            span,
        )?;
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
            self.require_standard(
                olang_types::OcamlStandard::V5_5,
                "polymorphic function parameters",
                span,
            )?;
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
            row_tail: None,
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
        module_path: &ModPath,
        pat: PatId,
        scrutinee_ty: TypeId,
        inline_fields: Option<&[FieldInfo]>,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        self.require_standard(
            olang_types::OcamlStandard::V5_2,
            "local open patterns `M.(...)`",
            span,
        )?;
        let (_, sig_id, mod_disp) = self.env.resolve_mod_path(
            self.arena,
            module_path,
            self.source_map,
            span,
            self.symbols,
        )?;
        self.env.push_scope();
        let open_res = (|| -> OlangResult<PatBindings> {
            if let SemSig::Structure(sbody) = self.arena.get_sig(sig_id)?.clone() {
                self.open_sig_body_with_warnings(&sbody, &mod_disp, OverrideFlag::Fresh, span)?;
            }
            let out = self.check_pattern(pat, scrutinee_ty, inline_fields)?;
            self.emit_unused_opens_in_top_scope()?;
            Ok(out)
        })();
        self.env.pop_scope();
        open_res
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
        let pre_eqs = self.arena.active_skolem_equations();
        let snap_left = self.arena.snapshot();
        let mut lb = self.check_pattern(left, scrutinee_ty, inline_fields)?;
        let left_eqs = self.arena.active_skolem_equations();
        self.arena.rollback_skolems_only(snap_left);

        let snap_right = self.arena.snapshot();
        let rb = self.check_pattern(right, scrutinee_ty, inline_fields)?;
        let right_eqs = self.arena.active_skolem_equations();
        self.arena.rollback_skolems_only(snap_right);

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
        for (sk_id, l_rhs) in left_eqs {
            if pre_eqs.get(&sk_id) != Some(&l_rhs)
                && let Some(&r_rhs) = right_eqs.get(&sk_id)
                && self.arena.format_type(l_rhs) == self.arena.format_type(r_rhs)
                && is_unifiable_speculative(self.arena, l_rhs, r_rhs, UnifyMode::Standard)
            {
                self.arena.bind_skolem_equation(sk_id, l_rhs);
            }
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
            olang_syntax::ast::ArrayKind::ImmutableIarray => {
                self.require_standard(
                    olang_types::OcamlStandard::V5_4,
                    "immutable `iarray` patterns",
                    span,
                )?;
                true
            }
            olang_syntax::ast::ArrayKind::MutableOrInferred => {
                expected_head_is_iarray(self, Some(scrutinee_ty))?
            }
        };
        let (_, elem_ty) = self.arena.fresh_var(self.level);
        let mut combined = PatBindings::default();
        for &ep in elems {
            let sub_b = self.check_pattern(ep, elem_ty, None)?;
            combined.merge_disjoint(sub_b, self.source_map, span)?;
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
        name: Option<&UpperIdent>,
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

    /// Probes whether `[]` or `( :: )` resolves to a custom user/stdlib variant or GADT constructor
    /// (such as `Printf.Args.t` or `Format.Args.t`) rather than built-in `'a list`.
    ///
    /// # Arguments
    /// * `ident` - [`UpperIdent::nil_ctor`] (`"[]"`) or [`UpperIdent::cons_ctor`] (`"( :: )"`).
    /// * `expected_ty` - Optional expected expression or scrutinee [`TypeId`].
    /// * `span` - Expression or pattern [`SourceSpan`].
    ///
    /// # Returns
    /// `Ok(Some(cinfo))` when a non-`list` constructor matches; `Ok(None)` for standard `'a list`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid arena handles.
    fn try_resolve_custom_list_ctor(
        &mut self,
        ident: UpperIdent,
        expected_ty: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<Option<CtorInfo>> {
        let expected_owner = if let Some(exp) = expected_ty {
            self.head_stamp_of(exp)?
        } else {
            None
        };
        if expected_owner == Some(builtin_stamps::LIST) {
            return Ok(None);
        }
        let qctor = QualIdent {
            module_path: None,
            name: ident,
        };
        Ok(self
            .env
            .resolve_ctor_with_expected(
                self.arena,
                &qctor,
                expected_owner,
                self.source_map,
                span,
                self.symbols,
            )
            .ok())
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
                if let Some(cinfo) = self.try_resolve_custom_list_ctor(
                    UpperIdent::nil_ctor(),
                    Some(scrutinee_ty),
                    span,
                )? {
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
                    let mut bindings = PatBindings::default();
                    bindings.existentials.extend(inst.minted_existentials);
                    return Ok(bindings);
                }
                let _ = self.unify_list_scrutinee(scrutinee_ty, &site)?;
                Ok(PatBindings::default())
            }
            ConstructorHead::Cons(hd_pat, tl_pat) => {
                if let Some(cinfo) = self.try_resolve_custom_list_ctor(
                    UpperIdent::cons_ctor(),
                    Some(scrutinee_ty),
                    span,
                )? {
                    return self.check_custom_cons_pattern(
                        &cinfo,
                        type_vars,
                        (*hd_pat, *tl_pat),
                        scrutinee_ty,
                        span,
                    );
                }
                let (elem_ty, list_ty) = self.unify_list_scrutinee(scrutinee_ty, &site)?;
                let mut hb = self.check_pattern(*hd_pat, elem_ty, None)?;
                let tb = self.check_pattern(*tl_pat, list_ty, None)?;
                hb.merge_disjoint(tb, self.source_map, span)?;
                Ok(hb)
            }
            ConstructorHead::Named(qctor) => {
                self.check_named_construct_pattern(qctor, type_vars, arg, scrutinee_ty, span)
            }
        }
    }

    /// Checks a `hd :: tl` pattern against a custom 2-argument variant or GADT `( :: )` constructor.
    ///
    /// # Arguments
    /// * `cinfo` - Resolved custom `( :: )` [`CtorInfo`].
    /// * `type_vars` - Explicit GADT existential binders.
    /// * `hd_tl` - Pair `(hd_pat, tl_pat)`.
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// Merged [`PatBindings`] including GADT existentials.
    ///
    /// # Errors
    /// Returns [`OlangError`] on arity or GADT index mismatch.
    fn check_custom_cons_pattern(
        &mut self,
        cinfo: &CtorInfo,
        type_vars: &[LowerIdent],
        hd_tl: (PatId, PatId),
        scrutinee_ty: TypeId,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let site = span_to_site(self.source_map, span);
        let inst = instantiate_ctor_pat(
            self.arena,
            self.env,
            cinfo,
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
        let CtorPayload::Tuple(arg_tys) = &inst.payload else {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::PatternCheck {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                reason: format!("constructor '{}' payload arity mismatch", cinfo.name),
            });
        };
        let [head_arg_ty, tail_arg_ty] = arg_tys.as_slice() else {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::PatternCheck {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                reason: format!("constructor '{}' requires 2 arguments", cinfo.name),
            });
        };
        let mut hb = self.check_pattern(hd_tl.0, *head_arg_ty, None)?;
        let tb = self.check_pattern(hd_tl.1, *tail_arg_ty, None)?;
        hb.merge_disjoint(tb, self.source_map, span)?;
        hb.existentials.extend(inst.minted_existentials);
        Ok(hb)
    }

    /// Checks a named variant, GADT, or extensible constructor pattern (`Some x`, `Inline { ... }`).
    ///
    /// # Arguments
    /// * `qctor` - Qualified constructor [`QualIdent<UpperIdent>`].
    /// * `type_vars` - Explicit GADT existential binders.
    /// * `arg` - Optional payload [`PatId`].
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on constructor arity or GADT return index mismatch.
    fn check_named_construct_pattern(
        &mut self,
        qctor: &QualIdent<UpperIdent>,
        type_vars: &[LowerIdent],
        arg: Option<PatId>,
        scrutinee_ty: TypeId,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let site = span_to_site(self.source_map, span);
        let expected_owner = self.head_stamp_of(scrutinee_ty)?;
        let (cinfo, disambig) = self.env.resolve_ctor_with_expected_and_diag(
            self.arena,
            qctor,
            expected_owner,
            self.source_map,
            span,
            self.symbols,
        )?;
        self.emit_disambiguation_warning(
            disambig,
            "constructor",
            &cinfo.name,
            &cinfo.owner_name,
            span,
        )?;
        self.check_and_emit_item_alerts(
            Namespace::Constructor,
            qctor.module_path.as_ref(),
            qctor.name.as_str(),
            span,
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
                let pat_ty = if matches!(self.ast.get(arg_pat)?.kind, Pattern::Record { .. }) {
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

    /// Checks a record or inline-record destructuring pattern (`{ x; y = p; _ }`).
    ///
    /// Supports candidate-set multi-field record disambiguation (`W40`..`W42`) and `W9`
    /// (`missing-record-field-pattern`) when `closed == ClosedFlag::Closed`.
    ///
    /// # Arguments
    /// * `fields` - [`RecordPatField`] slice.
    /// * `closed` - `Closed` vs `Open` (`; _`).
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
        closed: ClosedFlag,
        scrutinee_ty: TypeId,
        inline_fields: Option<&[FieldInfo]>,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let site = span_to_site(self.source_map, span);
        let mut expected_owner = self.head_stamp_of(scrutinee_ty)?;
        let pre_disambiguated = if inline_fields.is_none() && expected_owner.is_none() {
            let qfields: Vec<&QualIdent<LowerIdent>> = fields.iter().map(|rf| &rf.field).collect();
            let (winner, pre_flag) = self.disambiguate_record_field_set(&qfields, span)?;
            expected_owner = winner;
            pre_flag
        } else {
            false
        };
        let mut combined = PatBindings::default();
        let mut matched_names = BTreeSet::new();
        for rf in fields {
            matched_names.insert(rf.field.name.as_str().to_owned());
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
                let cur_owner = expected_owner.or(self.head_stamp_of(scrutinee_ty)?);
                let (finfo, disambig) = self.env.resolve_field_with_diag(
                    self.arena,
                    &rf.field,
                    cur_owner,
                    self.source_map,
                    span,
                    self.symbols,
                )?;
                if !pre_disambiguated {
                    self.emit_disambiguation_warning(
                        disambig,
                        "field",
                        &finfo.name,
                        &finfo.owner_name,
                        span,
                    )?;
                }
                self.check_and_emit_item_alerts(
                    Namespace::Label,
                    rf.field.module_path.as_ref(),
                    rf.field.name.as_str(),
                    span,
                )?;
                let (rec_ty, field_ty) = self.instantiate_field(&finfo)?;
                unify(self.arena, rec_ty, scrutinee_ty, UnifyMode::Standard, &site)?;
                field_ty
            };
            if let Some(sub_pat) = rf.pat {
                let sub_b = self.check_pattern(sub_pat, fty, None)?;
                combined.merge_disjoint(sub_b, self.source_map, span)?;
            } else {
                let sym = self.symbols.record_def(
                    Namespace::Value,
                    rf.field.name.as_str(),
                    Some(self.source_map.resolve_offset(span.start())),
                    None,
                );
                combined.insert_unique(
                    rf.field.name.as_str().to_owned(),
                    (fty, sym),
                    self.source_map,
                    span,
                )?;
            }
        }
        if closed == ClosedFlag::Closed {
            self.emit_missing_record_pat_fields_warning(
                &matched_names,
                scrutinee_ty,
                inline_fields,
                span,
            )?;
        }
        Ok(combined)
    }

    /// Disambiguates a multi-field record candidate set when no expected owner stamp is known yet.
    ///
    /// # Arguments
    /// * `qfields` - Qualified field identifiers written in the record pattern or literal.
    /// * `span` - Enclosing record [`SourceSpan`].
    ///
    /// # Returns
    /// Pair `(winning_owner_stamp, was_disambiguated_warning_emitted)`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on fatal disambiguation warnings (`W40`..`W42`).
    fn disambiguate_record_field_set(
        &mut self,
        qfields: &[&QualIdent<LowerIdent>],
        span: SourceSpan,
    ) -> OlangResult<(Option<StampId>, bool)> {
        if let Some((winner, outcome)) = self.env.disambiguate_record_fields(
            self.arena,
            qfields,
            self.source_map,
            span,
            self.symbols,
        )? {
            let owner_name = self
                .arena
                .get_type_decl(winner)
                .map_or_else(String::new, |d| d.display_name.clone());
            let first_lbl = qfields.first().map_or("", |qf| qf.name.as_str());
            self.emit_disambiguation_warning(outcome, "field", first_lbl, &owner_name, span)?;
            return Ok((Some(winner), outcome != DisambiguationOutcome::Direct));
        }
        Ok((None, false))
    }

    /// Emits `W9` (`missing-record-field-pattern`) for unbound fields in a closed record pattern.
    ///
    /// # Arguments
    /// * `matched_names` - Set of field labels matched in the pattern.
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `inline_fields` - Optional inline-record [`FieldInfo`] slice.
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `W9` is promoted to a fatal warning-error.
    fn emit_missing_record_pat_fields_warning(
        &mut self,
        matched_names: &BTreeSet<String>,
        scrutinee_ty: TypeId,
        inline_fields: Option<&[FieldInfo]>,
        span: SourceSpan,
    ) -> OlangResult<()> {
        let decl_fields: Vec<String> = match inline_fields {
            Some(ifields) => ifields.iter().map(|f| f.name.clone()).collect(),
            None => self
                .head_stamp_of(scrutinee_ty)?
                .into_iter()
                .filter_map(|st| self.arena.get_type_decl(st))
                .flat_map(TypeDeclInfo::record_fields)
                .map(|f| f.name.clone())
                .collect(),
        };
        let missing: Vec<String> = decl_fields
            .into_iter()
            .filter(|df| !matched_names.contains(df))
            .collect();
        if !missing.is_empty() {
            self.emit_warning(
                span,
                OcamlWarningNumber::MISSING_RECORD_FIELD_PATTERN,
                format!(
                    "the following labels are not bound in this record pattern: {}",
                    missing.join(", ")
                ),
            )?;
        }
        Ok(())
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

    /// Checks a surface [`Constant`] against an optional `expected` [`TypeId`], synthesizing
    /// compile-time `CamlinternalFormatBasics` GADT AST trees for `format6` literals.
    ///
    /// # Arguments
    /// * `expr_id` - Enclosing [`ExprId`] for recording [`Self::format_gadt_ast`].
    /// * `c` - Surface [`Constant`].
    /// * `expected` - Optional expected [`TypeId`] from an enclosing call or annotation.
    /// * `span` - Constant [`SourceSpan`].
    ///
    /// # Returns
    /// Elaborated [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::FormatStringInvalid`] on malformed format specifiers or [`OlangError`] on invalid handles.
    fn check_constant_expr(
        &mut self,
        expr_id: ExprId,
        c: &Constant,
        expected: Option<TypeId>,
        span: SourceSpan,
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
            && let Some(shape) = extract_expected_format6(self.arena, exp_ty)?
        {
            let (fmt_ty, gadt_node) = synthesize_format6_gadt(
                self.arena,
                self.level,
                bytes,
                &shape,
                self.source_map,
                span,
            )?;
            self.format_gadt_ast.insert(expr_id, gadt_node);
            return Ok(fmt_ty);
        }
        Ok(self.constant_type(c))
    }

    /// Checks a `let [rec] b1 and b2` binding group, returning generalized `(name, TypeScheme)` pairs.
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
        let (evaluated, _) = self.check_let_bindings_detailed(rec_flag, bindings)?;
        Ok(evaluated)
    }

    /// Checks a `let [rec] b1 and b2` binding group, returning both generalized `(name, TypeScheme)`
    /// pairs and [`BoundVarSymbol`] records for `W26`/`W32`/`W39`.
    ///
    /// # Arguments
    /// * `rec_flag` - `NonRecursive` vs `Recursive`.
    /// * `bindings` - [`LetBinding`] slice.
    ///
    /// # Returns
    /// Pair `(generalized_schemes, bound_symbol_records)`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on ill-typed bindings, unsafe `let rec` cycles, or escaping GADT skolems.
    pub fn check_let_bindings_detailed(
        &mut self,
        rec_flag: RecFlag,
        bindings: &[LetBinding],
    ) -> OlangResult<LetBindingGroupOutput> {
        let outer_lvl = self.level;
        let inner_lvl = outer_lvl.next_nested();
        let pre_slots = if rec_flag == RecFlag::Recursive {
            self.prebind_recursive_let_slots(bindings, inner_lvl, outer_lvl)?
        } else {
            Vec::new()
        };

        let mut acc = LetGroupAcc {
            group_seen: BTreeSet::new(),
            evaluated: Vec::with_capacity(bindings.len()),
            sym_records: Vec::new(),
        };
        for (idx, b) in bindings.iter().enumerate() {
            self.validate_builtin_attributes(
                &b.attrs,
                &[
                    "inline",
                    "specialise",
                    "local",
                    "poll",
                    "cold",
                    "tail_mod_cons",
                ],
            )?;
            let mut combined_attrs = b.attrs.clone();
            combined_attrs.extend(collect_pattern_attrs(self.ast, b.pat)?);

            self.level = inner_lvl;
            self.type_var_env.clear();
            let rhs_ty =
                self.with_scoped_warning_attrs(&combined_attrs, |tc| tc.check_single_let_rhs(b))?;
            self.level = outer_lvl;

            if bindings.len() == 1
                && has_attr_named(&b.attrs, "tail_mod_cons")
                && !expr_has_tmc_constructor_call(self.ast, b.expr)?
            {
                self.with_scoped_warning_attrs(&combined_attrs, |tc| {
                    tc.emit_warning(
                        b.span,
                        OcamlWarningNumber::UNUSED_TMC_ATTRIBUTE,
                        "unused [@tail_mod_cons] attribute: no tail-modulo-cons constructor application found.",
                    )
                })?;
            }

            self.commit_let_binding_vars(b, &combined_attrs, rhs_ty, pre_slots.get(idx), &mut acc)?;
        }
        if rec_flag == RecFlag::Recursive {
            verify_let_rec_safety(
                self.ast,
                self.arena,
                &self.expr_types,
                bindings,
                self.source_map,
            )?;
            let any_self_ref = acc
                .sym_records
                .iter()
                .any(|rec| self.symbols.is_referenced(rec.sym));
            if !any_self_ref
                && let Some(first_rec) = acc.sym_records.first().cloned()
                && !first_rec.name.starts_with('_')
            {
                self.with_scoped_warning_attrs(&first_rec.attrs, |tc| {
                    tc.emit_warning(
                        first_rec.span,
                        OcamlWarningNumber::UNUSED_REC_FLAG,
                        format!("unused rec flag on '{}'.", first_rec.name),
                    )
                })?;
            }
        }
        Ok((acc.evaluated, acc.sym_records))
    }

    /// Generalizes and commits all pattern-bound variables of a single [`LetBinding`] into `acc`.
    ///
    /// # Arguments
    /// * `b` - Evaluated [`LetBinding`].
    /// * `combined_attrs` - Combined binding and pattern [`Attribute`]s.
    /// * `rhs_ty` - Inferred right-hand-side [`TypeId`].
    /// * `pre_slot` - Optional pre-bound recursive `(PatBindings, Option<TypeScheme>)` slot.
    /// * `acc` - Group accumulator receiving generalized schemes and symbol records.
    ///
    /// # Errors
    /// Returns [`OlangError`] on pattern mismatch, duplicate group variables, or unification failure.
    fn commit_let_binding_vars(
        &mut self,
        b: &LetBinding,
        combined_attrs: &[Attribute],
        rhs_ty: TypeId,
        pre_slot: Option<&(PatBindings, Option<TypeScheme>)>,
        acc: &mut LetGroupAcc,
    ) -> OlangResult<()> {
        let outer_lvl = self.level;
        let inner_lvl = outer_lvl.next_nested();
        let exp = classify_expansiveness(
            self.ast,
            self.arena,
            &self.expr_types,
            b.expr,
            !b.params.is_empty(),
        )?;
        if let Some((pb, Some(poly_scheme))) = pre_slot {
            for (name, &(_, sym)) in &pb.vars {
                self.record_generalized_let_var(
                    b,
                    combined_attrs,
                    (name.as_str(), sym),
                    poly_scheme.clone(),
                    acc,
                )?;
            }
        } else if let Some((pb, None)) = pre_slot {
            let site = span_to_site(self.source_map, b.span);
            if let Some((_, &(slot_ty, _))) = pb.vars.iter().next() {
                unify(self.arena, rhs_ty, slot_ty, UnifyMode::Standard, &site)?;
            }
            for (name, &(vty, sym)) in &pb.vars {
                let scheme = generalize(self.arena, vty, outer_lvl, exp)?;
                self.record_generalized_let_var(
                    b,
                    combined_attrs,
                    (name.as_str(), sym),
                    scheme,
                    acc,
                )?;
            }
        } else {
            let saved_depth = self.scope_depth;
            self.scope_depth = saved_depth.saturating_add(1);
            self.level = inner_lvl;
            let pat_res = self.check_pattern(b.pat, rhs_ty, None);
            self.level = outer_lvl;
            self.scope_depth = saved_depth;
            let pb = pat_res?;
            for (name, &(vty, sym)) in &pb.vars {
                let scheme = generalize(self.arena, vty, outer_lvl, exp)?;
                self.record_generalized_let_var(
                    b,
                    combined_attrs,
                    (name.as_str(), sym),
                    scheme,
                    acc,
                )?;
            }
        }
        Ok(())
    }

    /// Registers one generalized variable from a [`LetBinding`] in `self.symbols`, `self.env`, and `acc`.
    ///
    /// # Arguments
    /// * `b` - Enclosing [`LetBinding`].
    /// * `combined_attrs` - Combined binding and pattern [`Attribute`]s.
    /// * `var_info` - Pair `(name, sym)` of bound identifier and [`SymbolId`].
    /// * `scheme` - Generalized [`TypeScheme`].
    /// * `acc` - Group accumulator.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `name` duplicates another variable in the same `let ... and ...` group.
    fn record_generalized_let_var(
        &mut self,
        b: &LetBinding,
        combined_attrs: &[Attribute],
        var_info: (&str, SymbolId),
        scheme: TypeScheme,
        acc: &mut LetGroupAcc,
    ) -> OlangResult<()> {
        let (name, sym) = var_info;
        ensure_unique_group_var(&mut acc.group_seen, name, self.source_map, b.span)?;
        let alerts = self.collect_item_alerts_and_docs(&b.attrs, Some(name), b.span);
        self.symbols.update_scheme(sym, scheme.clone());
        self.env
            .insert_value(name.to_owned(), scheme.clone(), Some(sym));
        if !alerts.is_empty() {
            self.env
                .insert_alerts(Namespace::Value, name.to_owned(), alerts);
        }
        acc.evaluated.push((name.to_owned(), scheme));
        acc.sym_records.push(BoundVarSymbol {
            name: name.to_owned(),
            sym,
            span: b.span,
            attrs: combined_attrs.to_vec(),
        });
        Ok(())
    }

    /// Pre-binds recursive `let rec` pattern slots (including explicit `'a.` / `type a.` recursion schemes).
    ///
    /// # Arguments
    /// * `bindings` - [`LetBinding`] slice.
    /// * `inner_lvl` - Nested [`TypeLevel`] of the binding group.
    /// * `outer_lvl` - Enclosing [`TypeLevel`].
    ///
    /// # Returns
    /// Pre-bound `(PatBindings, Option<TypeScheme>)` vector.
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid annotations or duplicate pattern variables.
    fn prebind_recursive_let_slots(
        &mut self,
        bindings: &[LetBinding],
        inner_lvl: TypeLevel,
        outer_lvl: TypeLevel,
    ) -> OlangResult<Vec<(PatBindings, Option<TypeScheme>)>> {
        let mut pre_slots = Vec::with_capacity(bindings.len());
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
        Ok(pre_slots)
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
            let _ = bind_locally_abstract_types_at_level(
                self.arena,
                self.env,
                types,
                inner_depth,
                self.level,
            );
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
            return self.check_poly_constrained_let_rhs(b, vars, *ty, inner_depth, saved_depth);
        }

        let (expected_opt, body_ret_annot) = match &b.ty_constraint {
            Some(LetTypeConstraint::Simple(tid)) if b.params.is_empty() => {
                (Some(self.lower_type_expr(*tid)?), None)
            }
            Some(LetTypeConstraint::Simple(tid)) => (None, Some(*tid)),
            _ => (None, None),
        };
        let param_snap = self.arena.snapshot();
        let val_ty = self.check_params_and_body_with_ret_annot(
            &b.params,
            b.expr,
            expected_opt,
            body_ret_annot,
            b.span,
        )?;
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

    /// Checks a `let x : 'a. ty = rhs` explicitly polymorphic `let` right-hand side against rigid skolems.
    ///
    /// # Arguments
    /// * `b` - Surface [`LetBinding`].
    /// * `vars` - Explicitly quantified `'a` variable names.
    /// * `ty` - Quantified body [`TypeExprId`].
    /// * `inner_depth` - Inner scope depth.
    /// * `saved_depth` - Outer scope depth to restore.
    ///
    /// # Returns
    /// Freshly instantiated [`TypeId`] of `ty` for outer generalization.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `b.expr` is less polymorphic than `vars. ty`.
    fn check_poly_constrained_let_rhs(
        &mut self,
        b: &LetBinding,
        vars: &[String],
        ty: TypeExprId,
        inner_depth: u32,
        saved_depth: u32,
    ) -> OlangResult<TypeId> {
        let mut rigid_map = BTreeMap::new();
        for vname in vars {
            let (_, sk_ty) = self.arena.fresh_skolem_at_level(
                vname,
                inner_depth,
                self.level,
                crate::types::SkolemOrigin::PolyCheck,
            );
            rigid_map.insert(vname.clone(), sk_ty);
        }
        self.type_var_env = rigid_map;
        let rigid_annot = self.lower_type_expr(ty)?;
        let val_ty = self.check_params_and_body(&b.params, b.expr, Some(rigid_annot), b.span)?;
        let site = span_to_site(self.source_map, b.span);
        unify(self.arena, val_ty, rigid_annot, UnifyMode::Standard, &site)?;
        self.env.pop_scope();
        self.scope_depth = saved_depth;
        self.type_var_env.clear();
        self.lower_type_expr(ty)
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
        self.check_params_and_body_with_ret_annot(params, body, expected, None, span)
    }

    /// Binds function parameters, lowers an optional in-scope return type annotation, and checks `body`.
    ///
    /// # Arguments
    /// * `params` - Ordered [`FuncParam`] slice.
    /// * `body` - Function body [`ExprId`].
    /// * `expected` - Optional outer expected arrow/body [`TypeId`].
    /// * `ret_annot` - Optional body return [`TypeExprId`] lowered after binding `params`.
    /// * `span` - Enclosing [`SourceSpan`].
    ///
    /// # Returns
    /// Reconstructed arrow [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on parameter or body type errors.
    fn check_params_and_body_with_ret_annot(
        &mut self,
        params: &[FuncParam],
        body: ExprId,
        expected: Option<TypeId>,
        ret_annot: Option<TypeExprId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        if params.is_empty() {
            return self.check_expr(body, expected);
        }
        let mut cur_expected = expected;
        let mut steps: Vec<ParamArrowStep> = Vec::with_capacity(params.len());
        let mut param_syms: Vec<BoundVarSymbol> = Vec::new();

        for (p_idx, param) in params.iter().enumerate() {
            match param {
                FuncParam::NewType(names) => {
                    let _ = bind_locally_abstract_types_at_level(
                        self.arena,
                        self.env,
                        names,
                        self.scope_depth,
                        self.level,
                    );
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
                        mod_type_id: *sig_ty,
                    });
                }
                FuncParam::Val {
                    label,
                    default,
                    pat,
                } => {
                    let rest = params.get(p_idx.saturating_add(1)..).unwrap_or(&[]);
                    let step = self.check_val_func_param(
                        (label, *default, *pat),
                        (rest, body),
                        &mut cur_expected,
                        &mut param_syms,
                        span,
                    )?;
                    steps.push(step);
                }
            }
        }

        if cur_expected.is_none()
            && let Some(rt) = ret_annot
        {
            cur_expected = Some(self.lower_type_expr(rt)?);
        }
        let prev_tail = self.in_tail_position;
        self.in_tail_position = true;
        let body_res = self.check_expr(body, cur_expected);
        self.in_tail_position = prev_tail;
        let body_ty = body_res?;
        self.finish_params_and_body(body_ty, steps, param_syms, span)
    }

    /// Type-checks and binds a single [`FuncParam::Val`] parameter, emitting `W16` if unerasable.
    ///
    /// # Arguments
    /// * `val_param` - Tuple `(label, default, pat)` of the value parameter.
    /// * `rest_ctx` - Pair `(trailing_params, body)` used to check optional-argument erasability.
    /// * `cur_expected` - Bidirectional expected arrow [`TypeId`], peeled in-place when matched.
    /// * `param_syms` - Accumulator of bound parameter symbols for `W27` unused-variable checks.
    /// * `span` - Enclosing function [`SourceSpan`].
    ///
    /// # Returns
    /// Constructed [`ParamArrowStep::Val`] step.
    ///
    /// # Errors
    /// Returns [`OlangError`] on pattern/default type errors or fatal `W16`.
    fn check_val_func_param(
        &mut self,
        val_param: (&ParamLabel, Option<ExprId>, PatId),
        rest_ctx: (&[FuncParam], ExprId),
        cur_expected: &mut Option<TypeId>,
        param_syms: &mut Vec<BoundVarSymbol>,
        span: SourceSpan,
    ) -> OlangResult<ParamArrowStep> {
        let (label, default, pat) = val_param;
        let (rest, body) = rest_ctx;
        let site = span_to_site(self.source_map, span);
        let pat_span = self.ast.get(pat)?.span;
        let pat_attrs = collect_pattern_attrs(self.ast, pat)?;
        if matches!(label, ParamLabel::Optional(_)) {
            let followed_by_erasable = rest.iter().any(|rp| {
                matches!(
                    rp,
                    FuncParam::Val {
                        label: ParamLabel::Nolabel,
                        ..
                    } | FuncParam::Module { .. }
                )
            }) || body_supplies_positional_param(self.ast, body)?;
            if !followed_by_erasable {
                self.with_scoped_warning_attrs(&pat_attrs, |tc| {
                    tc.emit_warning(
                        pat_span,
                        OcamlWarningNumber::UNERASABLE_OPTIONAL_ARGUMENT,
                        "this optional argument cannot be erased.",
                    )
                })?;
            }
        }
        let (lbl, dom, pb) = self.bind_val_param(label, default, pat)?;
        for (vname, &(_, vsym)) in &pb.vars {
            param_syms.push(BoundVarSymbol {
                name: vname.clone(),
                sym: vsym,
                span: pat_span,
                attrs: pat_attrs.clone(),
            });
        }
        if let Some(exp) = *cur_expected {
            let expanded = self.arena.expand_all_top_aliases(exp);
            let root = self.arena.repr(expanded)?;
            if let Ty::Arrow {
                label: elbl,
                domain: edom,
                codomain: ecod,
            } = self.arena.get(root)?.clone()
                && labels_equal(&lbl, &elbl)
            {
                unify(self.arena, dom, edom, UnifyMode::Standard, &site)?;
                *cur_expected = Some(ecod);
            } else {
                *cur_expected = None;
            }
        }
        Ok(ParamArrowStep::Val { label: lbl, dom })
    }

    /// Emits `W27` (`unused-var-strict`) diagnostics for unreferenced parameters and folds `steps` into a function [`TypeId`].
    ///
    /// # Arguments
    /// * `body_ty` - Inferred body [`TypeId`].
    /// * `steps` - Ordered [`ParamArrowStep`]s collected from left to right.
    /// * `param_syms` - Bound parameter [`BoundVarSymbol`] records.
    /// * `span` - Enclosing function [`SourceSpan`].
    ///
    /// # Returns
    /// Reconstructed [`Ty::Arrow`] / [`Ty::ModArrow`] spine [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `W27` is promoted to a fatal warning-error or modular explicits violate `self.standard`.
    fn finish_params_and_body(
        &mut self,
        body_ty: TypeId,
        steps: Vec<ParamArrowStep>,
        param_syms: Vec<BoundVarSymbol>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        for prec in param_syms {
            if !prec.name.starts_with('_') && !self.symbols.is_referenced(prec.sym) {
                let pname = prec.name;
                let pspan = prec.span;
                self.with_scoped_warning_attrs(&prec.attrs, |tc| {
                    tc.emit_warning(
                        pspan,
                        OcamlWarningNumber::UNUSED_VAR_STRICT,
                        format!("unused variable {pname}."),
                    )
                })?;
            }
        }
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
                    mod_type_id,
                } => {
                    self.check_module_param_era(mod_type_id, sig_id, Some(acc), span)?;
                    self.arena.alloc(Ty::ModArrow {
                        param_name: name,
                        param_stamp: stamp,
                        sig_id,
                        codomain: acc,
                    })
                }
            };
        }
        Ok(acc)
    }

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

    /// Dispatches expression type-checking over [`Expr`] variants.
    ///
    /// # Arguments
    /// * `expr_id` - Enclosing [`ExprId`].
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
        expr_id: ExprId,
        kind: &Expr,
        span: SourceSpan,
        expected: Option<TypeId>,
    ) -> OlangResult<TypeId> {
        match kind {
            Expr::Ident(qval) => self.check_ident_expr(qval, span, expected),
            Expr::Constant(c) => self.check_constant_expr(expr_id, c, expected, span),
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
            Expr::LetLocalItem { item, body } => {
                check_let_local_item(self, item, *body, expected, span)
            }
            Expr::Function(fn_expr) => self.check_function_expr(fn_expr, expected, span),
            Expr::Apply { func, args } => self.check_apply_expr(*func, args, span),
            Expr::Match { scrutinee, arms } => {
                self.check_match_expr(*scrutinee, arms, expected, span)
            }
            Expr::Try { body, arms } => self.check_try_expr(*body, arms, expected, span),
            Expr::Tuple(items) => self.check_tuple_expr(items, expected, span),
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
                op_module_path,
                custom_op,
                base,
                indices,
                assign,
            } => self.check_index_expr(
                expr_id,
                (*bracket, op_module_path.as_ref(), custom_op.as_ref()),
                *base,
                indices,
                *assign,
                span,
            ),
            Expr::AtomicLoc { base, field } => check_atomic_loc_expr(self, *base, field, span),
            Expr::Array { kind, elems } => check_array_expr(self, *kind, elems, expected, span),
            Expr::IfThenElse {
                cond,
                then_br,
                else_br,
            } => self.check_if_expr(*cond, *then_br, *else_br, expected, span),
            Expr::Sequence { first, second } => self.check_sequence_expr(*first, *second, expected),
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
            Expr::Attributed { expr, attr } => self.check_attributed_expr(*expr, attr, expected),
            Expr::Extension { name, payload } => {
                self.check_extension_expr(name.as_str(), payload, span)
            }
        }
    }

    /// Checks a `match scrutinee with | ...` expression, disabling tail-call context when handler arms are present.
    ///
    /// # Arguments
    /// * `scrutinee` - Scrutinee [`ExprId`].
    /// * `arms` - Ordered [`MatchArm`] slice.
    /// * `expected` - Optional expected result [`TypeId`].
    /// * `span` - Match expression [`SourceSpan`].
    ///
    /// # Returns
    /// Unified arm result [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on scrutinee, pattern, or arm body type errors.
    fn check_match_expr(
        &mut self,
        scrutinee: ExprId,
        arms: &[MatchArm],
        expected: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let scrut_ty = self.check_expr_non_tail(scrutinee, None)?;
        let has_handler_arms = arms.iter().any(|arm| {
            self.ast
                .get(arm.pat)
                .is_ok_and(|n| matches!(n.kind, Pattern::Effect { .. } | Pattern::Exception(_)))
        });
        let saved_tail = self.in_tail_position;
        if has_handler_arms {
            self.in_tail_position = false;
        }
        let res = self.check_match_arms(scrut_ty, arms, expected, span, true);
        self.in_tail_position = saved_tail;
        res
    }

    /// Checks an imperative sequence `first; second`, emitting statement warnings on `first`.
    ///
    /// # Arguments
    /// * `first` - Left-hand side statement [`ExprId`].
    /// * `second` - Continuation [`ExprId`].
    /// * `expected` - Optional expected [`TypeId`] for `second`.
    ///
    /// # Returns
    /// Inferred [`TypeId`] of `second`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on sub-expression errors or fatal statement warnings.
    fn check_sequence_expr(
        &mut self,
        first: ExprId,
        second: ExprId,
        expected: Option<TypeId>,
    ) -> OlangResult<TypeId> {
        let first_span = self.ast.get(first)?.span;
        let first_ty = self.check_expr_non_tail(first, None)?;
        self.check_statement_warnings(first, first_ty, first_span, true)?;
        self.check_expr(second, expected)
    }

    /// Checks `expr [@attr]`, enforcing `W51` (`wrong-tailcall-expectation`), `W53`
    /// (`misplaced-attribute`), `W54` (`duplicated-attribute`), and scoped `[@warning]` / `[@alert]`.
    ///
    /// # Arguments
    /// * `expr` - Inner [`ExprId`].
    /// * `attr` - Attached [`Attribute`].
    /// * `expected` - Optional expected [`TypeId`].
    ///
    /// # Returns
    /// Inferred [`TypeId`] of `expr`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on inner expression errors or fatal warnings.
    fn check_attributed_expr(
        &mut self,
        expr: ExprId,
        attr: &Attribute,
        expected: Option<TypeId>,
    ) -> OlangResult<TypeId> {
        let mut chain_attrs = vec![attr.clone()];
        let mut inner = expr;
        while let Expr::Attributed {
            expr: next_e,
            attr: next_a,
        } = self.ast.get(inner)?.kind.clone()
        {
            chain_attrs.push(next_a);
            inner = next_e;
        }
        let inner_kind = &self.ast.get(inner)?.kind;
        let inner_is_apply = matches!(inner_kind, Expr::Apply { .. });
        let inner_is_callee = matches!(inner_kind, Expr::Ident(_) | Expr::Field { .. });
        let allowed: &[&str] = if inner_is_apply {
            &[
                "tailcall",
                "tail_mod_cons",
                "inlined",
                "specialised",
                "poll",
            ]
        } else if inner_is_callee {
            &[
                "tailcall",
                "tail_mod_cons",
                "inline",
                "inlined",
                "specialise",
                "specialised",
                "local",
                "poll",
                "cold",
            ]
        } else {
            &["inline", "specialise", "local", "poll", "cold"]
        };
        self.validate_builtin_attributes(&chain_attrs, allowed)?;

        let in_tail = self.in_tail_position;
        self.with_scoped_warning_attrs(&chain_attrs, |tc| {
            if inner_is_apply {
                for a in &chain_attrs {
                    if matches!(a.name.as_str(), "tailcall" | "ocaml.tailcall") {
                        let expect_tail = extract_tailcall_bool_payload(tc.ast, &a.payload);
                        if expect_tail != in_tail {
                            tc.emit_warning(
                                a.span,
                                OcamlWarningNumber::WRONG_TAILCALL_EXPECTATION,
                                if expect_tail {
                                    "expected tailcall, but this call is not in tail position."
                                } else {
                                    "expected non-tailcall, but this call is in tail position."
                                },
                            )?;
                        }
                    }
                }
            }
            tc.check_expr(inner, expected)
        })
    }

    /// Emits statement-context warnings `W21` (`nonreturning-statement`), `W5`
    /// (`ignored-partial-application`), and `W10` (`non-unit-statement`).
    ///
    /// # Arguments
    /// * `stmt_expr` - Evaluated statement [`ExprId`].
    /// * `stmt_ty` - Inferred statement [`TypeId`].
    /// * `stmt_span` - Statement [`SourceSpan`].
    /// * `is_sequence_lhs` - `true` when `stmt_expr` precedes `; second` (`W21` + `W10` apply).
    ///
    /// # Errors
    /// Returns [`OlangError`] if a triggered warning is promoted to fatal.
    fn check_statement_warnings(
        &mut self,
        stmt_expr: ExprId,
        stmt_ty: TypeId,
        stmt_span: SourceSpan,
        is_sequence_lhs: bool,
    ) -> OlangResult<()> {
        if is_sequence_lhs && self.expr_definitely_diverges(stmt_expr)? {
            self.emit_warning(
                stmt_span,
                OcamlWarningNumber::NONRETURNING_STATEMENT,
                "this statement never returns (or has an unsound type.).",
            )?;
            return Ok(());
        }
        let head = self.arena.peel_head_type(stmt_ty);
        let node = self.arena.get(head)?.clone();
        if matches!(node, Ty::Arrow { .. } | Ty::ModArrow { .. }) {
            return self.emit_warning(
                stmt_span,
                OcamlWarningNumber::IGNORED_PARTIAL_APPLICATION,
                "this function application is partial, maybe some arguments are missing.",
            );
        }
        if is_sequence_lhs {
            let unit_ty = self.arena.alloc(Ty::Prim(PrimTy::Unit));
            if is_unifiable_speculative(self.arena, stmt_ty, unit_ty, UnifyMode::Standard) {
                let site = span_to_site(self.source_map, stmt_span);
                let _ = unify(self.arena, stmt_ty, unit_ty, UnifyMode::Standard, &site);
            } else {
                self.emit_warning(
                    stmt_span,
                    OcamlWarningNumber::NON_UNIT_STATEMENT,
                    "this expression should have type unit.",
                )?;
            }
        }
        Ok(())
    }

    /// Reports whether `expr_id` statically diverges with a polymorphic unconstrained return type
    /// (`assert false`, or full application of `raise` / `failwith` / `invalid_arg` / `exit`).
    ///
    /// # Arguments
    /// * `expr_id` - Candidate [`ExprId`].
    ///
    /// # Returns
    /// `Ok(true)` if `expr_id` is a diverging statement/callee.
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    fn expr_definitely_diverges(&mut self, expr_id: ExprId) -> OlangResult<bool> {
        let mut cur = expr_id;
        while let Expr::Attributed { expr: inner, .. } | Expr::Constraint { expr: inner, .. } =
            self.ast.get(cur)?.kind.clone()
        {
            cur = inner;
        }
        match self.ast.get(cur)?.kind.clone() {
            Expr::Assert(cond) => Ok(matches!(
                self.ast.get(cond)?.kind,
                Expr::Constant(Constant::Bool(BoolLit::False))
            )),
            Expr::Apply { func, args } => {
                if let Expr::Ident(qval) = self.ast.get(func)?.kind.clone() {
                    let mut scratch = SymbolTable::new();
                    let dummy_span = self.ast.get(func)?.span;
                    let scheme = self.env.resolve_value(
                        self.arena,
                        &qval,
                        self.source_map,
                        dummy_span,
                        &mut scratch,
                    )?;
                    if let Some(arity) = diverging_scheme_arity(self.arena, &scheme)? {
                        return Ok(args.len() >= arity);
                    }
                }
                Ok(false)
            }
            Expr::Ident(_)
            | Expr::Constant(_)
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
            | Expr::Lazy(_)
            | Expr::Extension { .. }
            | Expr::Attributed { .. } => Ok(false),
        }
    }

    /// Evaluates built-in `[%atomic.loc e.f]` / `[%ocaml.error "msg"]` extensions or rejects unexpanded `[%ext]`.
    ///
    /// # Arguments
    /// * `ext_name` - Dotted extension name.
    /// * `payload` - [`AttrPayload`].
    /// * `span` - Extension [`SourceSpan`].
    ///
    /// # Returns
    /// Inferred [`TypeId`] for built-in expression extensions.
    ///
    /// # Errors
    /// Returns [`OlangError::Preprocess`] on `[%ocaml.error]` or [`OlangError::UninterpretedExtension`] on unknown `[%ext]`.
    fn check_extension_expr(
        &self,
        ext_name: &str,
        payload: &AttrPayload,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        Err(self.extension_error(ext_name, payload, span))
    }

    /// Evaluates `[%%ocaml.error "msg"]` or rejects unexpanded `[%%ext]` item extensions.
    ///
    /// # Arguments
    /// * `ext_name` - Dotted extension name.
    /// * `payload` - [`AttrPayload`].
    /// * `span` - Extension [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError::Preprocess`] on `ocaml.error` or [`OlangError::UninterpretedExtension`] otherwise.
    pub fn check_item_extension(
        &self,
        ext_name: &str,
        payload: &AttrPayload,
        span: SourceSpan,
    ) -> OlangResult<()> {
        Err(self.extension_error(ext_name, payload, span))
    }

    /// Builds [`OlangError::Preprocess`] for `[%ocaml.error]` or [`OlangError::UninterpretedExtension`] otherwise.
    ///
    /// # Arguments
    /// * `ext_name` - Dotted extension name.
    /// * `payload` - [`AttrPayload`].
    /// * `span` - Extension [`SourceSpan`].
    ///
    /// # Returns
    /// Constructed [`OlangError`].
    pub(crate) fn extension_error(
        &self,
        ext_name: &str,
        payload: &AttrPayload,
        span: SourceSpan,
    ) -> OlangError {
        let loc = self.source_map.resolve_offset(span.start());
        if ext_name == "ocaml.error" || ext_name == "error" {
            let msg = extract_attr_string_payload(self.ast, payload)
                .unwrap_or_else(|| String::from("explicit [%ocaml.error] directive"));
            return OlangError::Preprocess {
                file: loc.file,
                line: loc.line.get(),
                message: msg,
            };
        }
        OlangError::UninterpretedExtension {
            file: loc.file,
            line: loc.line.get(),
            column: loc.column.get(),
            ext_name: ext_name.to_owned(),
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
        let key = value_name_key(&qval.name);
        self.check_and_emit_item_alerts(Namespace::Value, qval.module_path.as_ref(), &key, span)?;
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
        let pat_depth = self.scope_depth.saturating_add(1);
        self.env.push_scope();
        let saved_tail = self.in_tail_position;
        self.in_tail_position = false;
        let bind_res = self.check_let_bindings_detailed(rec_flag, bindings);
        self.in_tail_position = saved_tail;
        let (_, sym_records) = match bind_res {
            Ok(pair) => pair,
            Err(err) => {
                self.env.pop_scope();
                return Err(err);
            }
        };
        let pre_counts: Vec<usize> = sym_records
            .iter()
            .map(|rec| self.symbols.ref_count_for(rec.sym))
            .collect();
        let res = self.check_expr(body, expected);
        self.env.pop_scope();
        let body_ty = res?;
        for (rec, before) in sym_records.into_iter().zip(pre_counts) {
            if !rec.name.starts_with('_') && self.symbols.ref_count_for(rec.sym) == before {
                let bname = rec.name;
                let bspan = rec.span;
                self.with_scoped_warning_attrs(&rec.attrs, |tc| {
                    tc.emit_warning(
                        bspan,
                        OcamlWarningNumber::UNUSED_VAR,
                        format!("unused variable {bname}."),
                    )
                })?;
            }
        }
        check_no_scope_escape(
            self.arena,
            body_ty,
            pat_depth,
            self.source_map,
            self.ast.get(body)?.span,
        )?;
        Ok(body_ty)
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
        let body_ty = self.check_expr_non_tail(body, expected)?;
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
        let Some(self_ty) = self.active_self_ty else {
            return Err(crate::resolve::name_err(
                self.source_map,
                span,
                "{< ... >}",
                "ivar",
                "functional object copy '{< ... >}' is only valid inside a class or object body",
            ));
        };
        let site = span_to_site(self.source_map, span);
        for (iname, uexpr) in updates {
            let Some((ivar_ty, _, _)) = self.env.lookup_inst_var(iname.as_str()) else {
                return Err(crate::resolve::name_err(
                    self.source_map,
                    span,
                    iname.as_str(),
                    "ivar",
                    "unbound instance variable in '{< ... >}' functional object copy",
                ));
            };
            let uty = self.check_expr(*uexpr, Some(ivar_ty))?;
            unify(self.arena, uty, ivar_ty, UnifyMode::Standard, &site)?;
        }
        Ok(self_ty)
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
            Expr::Constant(Constant::Bool(BoolLit::False))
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
        let cty = self.check_expr_non_tail(cond, Some(bty))?;
        let site = span_to_site(self.source_map, span);
        unify(self.arena, cty, bty, UnifyMode::Standard, &site)?;
        let body_span = self.ast.get(body)?.span;
        let body_ty = self.check_expr_non_tail(body, None)?;
        self.check_statement_warnings(body, body_ty, body_span, false)?;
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
        let sty = self.check_expr_non_tail(start, Some(ity))?;
        let fty = self.check_expr_non_tail(finish, Some(ity))?;
        let site = span_to_site(self.source_map, span);
        unify(self.arena, sty, ity, UnifyMode::Standard, &site)?;
        unify(self.arena, fty, ity, UnifyMode::Standard, &site)?;
        self.env.push_scope();
        let loop_var_sym = if let Some(v) = var {
            let scheme = TypeScheme::mono(ity);
            let sym = self.symbols.record_def(
                Namespace::Value,
                v.as_str(),
                Some(self.source_map.resolve_offset(span.start())),
                Some(scheme.clone()),
            );
            self.env.insert_value(v.as_str(), scheme, Some(sym));
            Some((v.as_str().to_owned(), sym))
        } else {
            None
        };
        let body_span = self.ast.get(body)?.span;
        let res = self.check_expr_non_tail(body, None);
        self.env.pop_scope();
        let body_ty = res?;
        self.check_statement_warnings(body, body_ty, body_span, false)?;
        if let Some((vname, vsym)) = loop_var_sym
            && !vname.starts_with('_')
            && !self.symbols.is_referenced(vsym)
        {
            self.emit_warning(
                span,
                OcamlWarningNumber::UNUSED_FOR_INDEX,
                format!("unused for-loop index {vname}."),
            )?;
        }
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
        let checked_recv_ty = self.check_expr(recv, None)?;
        let recv_ty = if let Some((self_names, internal_ty)) = &self.active_internal_self
            && let Expr::Ident(qv) = &self.ast.get(recv)?.kind
            && qv.module_path.is_none()
            && self_names.contains(&value_name_key(&qv.name))
        {
            *internal_ty
        } else {
            checked_recv_ty
        };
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
            row_tail: None,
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
        expr: ModExprId,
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
        let saved_level = self.level;
        self.scope_depth = saved_depth.saturating_add(1);
        self.env.push_scope();
        let res = match fn_expr {
            FunctionExpr::Fun {
                params,
                ret_ty,
                body,
            } => {
                let param_snap = self.arena.snapshot();
                self.level = saved_level.next_nested();
                let body_res = self.check_params_and_body(params, *body, expected, span);
                let fty = match body_res {
                    Ok(t) => t,
                    Err(e) => {
                        self.level = saved_level;
                        self.env.pop_scope();
                        self.scope_depth = saved_depth;
                        return Err(e);
                    }
                };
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
                self.level = saved_level;
                self.arena.rollback_skolems_only(param_snap);
                check_no_scope_escape(
                    self.arena,
                    fty,
                    self.scope_depth,
                    self.source_map,
                    self.ast.get(*body)?.span,
                )?;
                self.arena
                    .unskolemize_locally_abstract(fty, self.scope_depth, saved_level)
            }
            FunctionExpr::Cases(arms) => {
                let (_, dom_ty) = self.arena.fresh_var(self.level);
                let mut exp_res = None;
                if let Some(exp) = expected {
                    let expanded = self.arena.expand_all_top_aliases(exp);
                    let root = self.arena.repr(expanded)?;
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
                let prev_tail = self.in_tail_position;
                self.in_tail_position = true;
                let cod_res = self.check_match_arms(dom_ty, arms, exp_res, span, true);
                self.in_tail_position = prev_tail;
                let cod_ty = cod_res?;
                Ok(arr(self.arena, dom_ty, cod_ty))
            }
        };
        self.level = saved_level;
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
        let saved_tail = self.in_tail_position;
        self.in_tail_position = false;
        let apply_res = (|| -> OlangResult<TypeId> {
            let mut cur_fn_ty = self.check_expr(func, None)?;
            let mut diverge_after = if self.expr_definitely_diverges(func)? {
                Some(0_usize)
            } else if let Expr::Ident(qval) = self.ast.get(func)?.kind.clone() {
                let mut scratch = SymbolTable::new();
                let fspan = self.ast.get(func)?.span;
                self.env
                    .resolve_value(self.arena, &qval, self.source_map, fspan, &mut scratch)
                    .ok()
                    .and_then(|sc| diverging_scheme_arity(self.arena, &sc).ok().flatten())
            } else {
                None
            };

            if args.iter().all(|a| matches!(a.label, ParamLabel::Nolabel))
                && let Some(spine) =
                    extract_pure_labeled_total_spine(self.arena, cur_fn_ty, args.len())?
            {
                for (call_arg, (omitted_lbl, dom_ty)) in args.iter().zip(spine.slots) {
                    let arg_span = self.ast.get(call_arg.expr)?.span;
                    self.emit_warning(
                        arg_span,
                        OcamlWarningNumber::LABELS_OMITTED,
                        format!(
                            "label {omitted_lbl} was omitted in the application of this function."
                        ),
                    )?;
                    self.apply_single_value_arg(call_arg.expr, dom_ty, arg_span)?;
                }
                return Ok(spine.ret_ty);
            }

            for (idx, call_arg) in args.iter().enumerate() {
                if let Some(div_arity) = diverge_after
                    && idx >= div_arity
                {
                    let extra_span = self.ast.get(call_arg.expr)?.span;
                    self.emit_warning(
                        extra_span,
                        OcamlWarningNumber::IGNORED_EXTRA_ARGUMENT,
                        "this argument will not be used by the function.",
                    )?;
                    diverge_after = None;
                }
                let later_args = args.get(idx.saturating_add(1)..).unwrap_or(&[]);
                cur_fn_ty =
                    self.consume_commuting_call_arg(cur_fn_ty, call_arg, later_args, span)?;
            }

            if args.iter().any(|a| matches!(a.label, ParamLabel::Nolabel)) {
                cur_fn_ty = self.erase_terminal_optional_params(cur_fn_ty, span)?;
            }
            Ok(cur_fn_ty)
        })();
        self.in_tail_position = saved_tail;
        apply_res
    }

    /// Erases trailing `?opt` parameters at the end of a call containing a positional argument
    /// ONLY when no non-optional parameters follow those `?opt` parameters, emitting `W48` when enabled.
    ///
    /// # Arguments
    /// * `fn_ty` - Residual function [`TypeId`].
    /// * `call_span` - Call [`SourceSpan`] for `W48` (`eliminated-optional-arguments`).
    ///
    /// # Returns
    /// [`TypeId`] with unerasable terminal `?opt` arrows stripped, or `fn_ty` unchanged if further arrows remain.
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid arena handles or fatal `W48`.
    fn erase_terminal_optional_params(
        &mut self,
        fn_ty: TypeId,
        call_span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let mut cursor = fn_ty;
        let mut erased_names = Vec::new();
        loop {
            let root = self.arena.repr(cursor)?;
            match self.arena.get(root)?.clone() {
                Ty::Arrow {
                    label: ParamLabel::Optional(opt_lbl),
                    codomain,
                    ..
                } => {
                    erased_names.push(opt_lbl.as_str().to_owned());
                    cursor = codomain;
                }
                Ty::Arrow { .. } | Ty::ModArrow { .. } => return Ok(fn_ty),
                Ty::Constr { stamp, args, .. } => {
                    if let Some(exp) = self.arena.expand_manifest(stamp, &args)? {
                        cursor = exp;
                        continue;
                    }
                    break;
                }
                Ty::Var(_)
                | Ty::Prim(_)
                | Ty::Tuple(_)
                | Ty::Skolem(_)
                | Ty::Poly(_)
                | Ty::PolyVariant(_)
                | Ty::Object(_)
                | Ty::Package { .. } => break,
            }
        }
        if !erased_names.is_empty() {
            self.emit_warning(
                call_span,
                OcamlWarningNumber::ELIMINATED_OPTIONAL_ARGUMENTS,
                format!(
                    "implicit elimination of optional argument(s) {}",
                    erased_names.join(", ")
                ),
            )?;
            return Ok(cursor);
        }
        Ok(fn_ty)
    }

    /// Consumes a single [`CallArg`] from `cur_fn_ty`'s arrow spine using OCaml commuting label rules,
    /// constructing the residual arrow over any skipped parameters!
    ///
    /// # Arguments
    /// * `cur_fn_ty` - Current callee [`TypeId`].
    /// * `call_arg` - Active [`CallArg`].
    /// * `later_args` - Remaining [`CallArg`]s later in the same call expression.
    /// * `call_span` - Enclosing call [`SourceSpan`].
    ///
    /// # Returns
    /// Residual [`TypeId`] after consuming `call_arg`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on label mismatch, non-function callee, or argument type mismatch.
    fn consume_commuting_call_arg(
        &mut self,
        cur_fn_ty: TypeId,
        call_arg: &CallArg,
        later_args: &[CallArg],
        call_span: SourceSpan,
    ) -> OlangResult<TypeId> {
        match &call_arg.label {
            ParamLabel::Nolabel => {
                self.consume_positional_call_arg(cur_fn_ty, call_arg, later_args, call_span)
            }
            ParamLabel::Labeled(lbl) | ParamLabel::Optional(lbl) => {
                self.consume_labeled_call_arg(cur_fn_ty, call_arg, lbl.as_str(), call_span)
            }
        }
    }

    /// Consumes a positional (`ParamLabel::Nolabel`) argument along `cur_fn_ty`'s arrow spine.
    ///
    /// # Arguments
    /// * `cur_fn_ty` - Current callee [`TypeId`].
    /// * `call_arg` - Positional [`CallArg`].
    /// * `later_args` - Remaining [`CallArg`]s later in the same call expression.
    /// * `call_span` - Enclosing call [`SourceSpan`].
    ///
    /// # Returns
    /// Residual [`TypeId`] after consuming `call_arg` and wrapping skipped labeled parameters.
    ///
    /// # Errors
    /// Returns [`OlangError`] on non-function callee, missing labeled argument, or domain mismatch.
    fn consume_positional_call_arg(
        &mut self,
        cur_fn_ty: TypeId,
        call_arg: &CallArg,
        later_args: &[CallArg],
        call_span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let arg_span = self.ast.get(call_arg.expr)?.span;
        let mut skipped: Vec<(ParamLabel, TypeId)> = Vec::new();
        let mut cursor = cur_fn_ty;

        loop {
            let root = self.arena.repr(cursor)?;
            let node = self.arena.get(root)?.clone();
            if let Ty::Constr { stamp, args, .. } = &node
                && let Some(exp) = self.arena.expand_manifest(*stamp, args)?
            {
                cursor = exp;
                continue;
            }
            match node {
                Ty::ModArrow {
                    param_name: _,
                    param_stamp,
                    sig_id,
                    codomain,
                } if skipped.is_empty() => {
                    return self.consume_mod_arrow_arg(
                        root,
                        param_stamp,
                        sig_id,
                        codomain,
                        call_arg,
                    );
                }
                Ty::Arrow {
                    label: ParamLabel::Nolabel,
                    domain,
                    codomain,
                } => {
                    self.apply_single_value_arg(call_arg.expr, domain, arg_span)?;
                    return Ok(self.rebuild_skipped_arrows(&skipped, codomain));
                }
                Ty::Arrow {
                    label: ParamLabel::Optional(opt_lbl),
                    domain,
                    codomain,
                } => {
                    let supplied_later = later_args.iter().any(|la| match &la.label {
                        ParamLabel::Labeled(l) | ParamLabel::Optional(l) => l == &opt_lbl,
                        ParamLabel::Nolabel => false,
                    });
                    if supplied_later {
                        skipped.push((ParamLabel::Optional(opt_lbl), domain));
                    }
                    cursor = codomain;
                }
                Ty::Arrow {
                    label: ParamLabel::Labeled(req_lbl),
                    domain,
                    codomain,
                } => {
                    skipped.push((ParamLabel::Labeled(req_lbl), domain));
                    cursor = codomain;
                }
                Ty::Var(_) => {
                    return self.unify_positional_arrow_callee(
                        cursor,
                        &skipped,
                        call_arg.expr,
                        call_span,
                    );
                }
                Ty::ModArrow { .. }
                | Ty::Prim(_)
                | Ty::Tuple(_)
                | Ty::Constr { .. }
                | Ty::Skolem(_)
                | Ty::Poly(_)
                | Ty::PolyVariant(_)
                | Ty::Object(_)
                | Ty::Package { .. } => {
                    return self.finish_non_arrow_positional_callee(
                        (cur_fn_ty, cursor),
                        &skipped,
                        (call_arg.expr, arg_span),
                        call_span,
                    );
                }
            }
        }
    }

    /// Rejects missing required `~lbl` parameters or falls back to arrow unification on a non-arrow tail `cursor`.
    ///
    /// # Arguments
    /// * `callees` - Pair `(cur_fn_ty, cursor)` of outer and tail callee [`TypeId`]s.
    /// * `skipped` - Ordered `(ParamLabel, domain_ty)` pairs skipped during commutation.
    /// * `arg_loc` - Pair `(arg_expr, arg_span)` of the positional argument.
    /// * `call_span` - Enclosing call [`SourceSpan`].
    ///
    /// # Returns
    /// Residual [`TypeId`] if unification succeeds.
    ///
    /// # Errors
    /// Returns [`OlangError`] when a skipped required `~lbl` remains unsatisfied or `cursor` is not a function.
    fn finish_non_arrow_positional_callee(
        &mut self,
        callees: (TypeId, TypeId),
        skipped: &[(ParamLabel, TypeId)],
        arg_loc: (ExprId, SourceSpan),
        call_span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let (cur_fn_ty, cursor) = callees;
        let (arg_expr, arg_span) = arg_loc;
        if let Some(req_lbl) = skipped.iter().find_map(|(lbl, _)| match lbl {
            ParamLabel::Labeled(l) => Some(l),
            ParamLabel::Nolabel | ParamLabel::Optional(_) => None,
        }) {
            let site = span_to_site(self.source_map, arg_span);
            return Err(site.mismatch(
                self.arena,
                cur_fn_ty,
                cur_fn_ty,
                format!("expected labeled argument ~{}", req_lbl.as_str()),
            ));
        }
        self.unify_positional_arrow_callee(cursor, skipped, arg_expr, call_span)
    }

    /// Synthesizes a fresh `arg_ty -> out_ty` positional arrow and unifies `cursor` against it.
    ///
    /// # Arguments
    /// * `cursor` - Tail callee [`TypeId`] reached after any skipped parameters.
    /// * `skipped` - Ordered `(ParamLabel, domain_ty)` pairs skipped during commutation.
    /// * `arg_expr` - Positional argument [`ExprId`].
    /// * `call_span` - Enclosing call [`SourceSpan`].
    ///
    /// # Returns
    /// Residual [`TypeId`] wrapping `skipped` around the fresh codomain variable.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `arg_expr` is ill-typed or `cursor` cannot unify with an arrow.
    fn unify_positional_arrow_callee(
        &mut self,
        cursor: TypeId,
        skipped: &[(ParamLabel, TypeId)],
        arg_expr: ExprId,
        call_span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let arg_ty = self.check_expr(arg_expr, None)?;
        let (_, out_ty) = self.arena.fresh_var(self.level);
        let expected_arrow = self.arena.alloc(Ty::Arrow {
            label: ParamLabel::Nolabel,
            domain: arg_ty,
            codomain: out_ty,
        });
        let call_site = span_to_site(self.source_map, call_span);
        unify(
            self.arena,
            cursor,
            expected_arrow,
            UnifyMode::Standard,
            &call_site,
        )?;
        Ok(self.rebuild_skipped_arrows(skipped, out_ty))
    }

    /// Consumes a `~lbl:` or `?lbl:` labeled argument along `cur_fn_ty`'s arrow spine.
    ///
    /// # Arguments
    /// * `cur_fn_ty` - Current callee [`TypeId`].
    /// * `call_arg` - Labeled or optional [`CallArg`].
    /// * `lbl_name` - Label string carried by `call_arg`.
    /// * `call_span` - Enclosing call [`SourceSpan`].
    ///
    /// # Returns
    /// Residual [`TypeId`] after consuming `call_arg` and rebuilding skipped arrows.
    ///
    /// # Errors
    /// Returns [`OlangError`] if the callee rejects `lbl_name` or the argument type mismatches.
    fn consume_labeled_call_arg(
        &mut self,
        cur_fn_ty: TypeId,
        call_arg: &CallArg,
        lbl_name: &str,
        call_span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let arg_span = self.ast.get(call_arg.expr)?.span;
        let site = span_to_site(self.source_map, arg_span);
        let mut skipped: Vec<(ParamLabel, TypeId)> = Vec::new();
        let mut cursor = cur_fn_ty;

        loop {
            let root = self.arena.repr(cursor)?;
            let node = self.arena.get(root)?.clone();
            if let Ty::Constr { stamp, args, .. } = &node
                && let Some(exp) = self.arena.expand_manifest(*stamp, args)?
            {
                cursor = exp;
                continue;
            }
            match node {
                Ty::ModArrow { .. } => {
                    return Err(site.mismatch(
                        self.arena,
                        cur_fn_ty,
                        cur_fn_ty,
                        format!(
                            "cannot pass labeled argument '{lbl_name}' to (module M) parameter"
                        ),
                    ));
                }
                Ty::Arrow {
                    label,
                    domain,
                    codomain,
                } => {
                    if self.try_match_labeled_arrow_step(call_arg, (&label, domain), arg_span)? {
                        return Ok(self.rebuild_skipped_arrows(&skipped, codomain));
                    }
                    skipped.push((label, domain));
                    cursor = codomain;
                }
                Ty::Var(_) if skipped.is_empty() => {
                    return self
                        .unify_var_callee_with_labeled_arg(cursor, call_arg, arg_span, call_span);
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
                    return Err(site.mismatch(
                        self.arena,
                        cur_fn_ty,
                        cur_fn_ty,
                        format!("function does not accept labeled argument '{lbl_name}'"),
                    ));
                }
            }
        }
    }

    /// Attempts to consume one [`Ty::Arrow`] parameter against a labeled or optional `call_arg`.
    ///
    /// # Arguments
    /// * `call_arg` - Active labeled or optional [`CallArg`].
    /// * `param_arrow` - Pair `(param_label, domain)` of the candidate arrow parameter.
    /// * `arg_span` - Argument [`SourceSpan`].
    ///
    /// # Returns
    /// `Ok(true)` if `param_arrow` matched and consumed `call_arg`, else `Ok(false)` to commute past it.
    ///
    /// # Errors
    /// Returns [`OlangError`] on argument type mismatch or fatal `W43` (`nonoptional-label`).
    fn try_match_labeled_arrow_step(
        &mut self,
        call_arg: &CallArg,
        param_arrow: (&ParamLabel, TypeId),
        arg_span: SourceSpan,
    ) -> OlangResult<bool> {
        let (param_label, domain) = param_arrow;
        let site = span_to_site(self.source_map, arg_span);
        match (&call_arg.label, param_label) {
            (ParamLabel::Labeled(arg_lbl), ParamLabel::Labeled(param_lbl))
                if arg_lbl == param_lbl =>
            {
                self.apply_single_value_arg(call_arg.expr, domain, arg_span)?;
                Ok(true)
            }
            (ParamLabel::Labeled(arg_lbl), ParamLabel::Optional(opt_lbl)) if arg_lbl == opt_lbl => {
                let payload_ty = unwrap_option_arg(self.arena, domain)?;
                let aty = self.check_expr(call_arg.expr, Some(payload_ty))?;
                unify(self.arena, aty, payload_ty, UnifyMode::Standard, &site)?;
                Ok(true)
            }
            (ParamLabel::Optional(arg_lbl), ParamLabel::Labeled(param_lbl))
                if arg_lbl == param_lbl =>
            {
                self.emit_warning(
                    arg_span,
                    OcamlWarningNumber::NONOPTIONAL_LABEL,
                    format!("the label {} is not optional.", arg_lbl.as_str()),
                )?;
                let aty = self.check_expr(call_arg.expr, Some(domain))?;
                unify(self.arena, aty, domain, UnifyMode::Standard, &site)?;
                Ok(true)
            }
            (ParamLabel::Optional(arg_lbl), ParamLabel::Optional(opt_lbl))
                if arg_lbl == opt_lbl =>
            {
                let aty = self.check_expr(call_arg.expr, Some(domain))?;
                unify(self.arena, aty, domain, UnifyMode::Standard, &site)?;
                Ok(true)
            }
            (
                ParamLabel::Nolabel | ParamLabel::Labeled(_) | ParamLabel::Optional(_),
                ParamLabel::Nolabel | ParamLabel::Labeled(_) | ParamLabel::Optional(_),
            ) => Ok(false),
        }
    }

    /// Unifies an unconstrained [`Ty::Var`] callee directly against a labeled or optional `call_arg`.
    ///
    /// # Arguments
    /// * `cursor` - Unconstrained [`Ty::Var`] callee [`TypeId`].
    /// * `call_arg` - Supplied labeled or optional [`CallArg`].
    /// * `arg_span` - Argument [`SourceSpan`].
    /// * `call_span` - Enclosing call [`SourceSpan`].
    ///
    /// # Returns
    /// Fresh result [`TypeId`] of the synthesized labeled arrow.
    ///
    /// # Errors
    /// Returns [`OlangError`] if an `?opt:` argument does not unify with `'a option`.
    fn unify_var_callee_with_labeled_arg(
        &mut self,
        cursor: TypeId,
        call_arg: &CallArg,
        arg_span: SourceSpan,
        call_span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let site = span_to_site(self.source_map, arg_span);
        let arg_ty = self.check_expr(call_arg.expr, None)?;
        let (_, out_ty) = self.arena.fresh_var(self.level);
        let arrow_dom = if matches!(call_arg.label, ParamLabel::Optional(_)) {
            let (_, elem_ty) = self.arena.fresh_var(self.level);
            let opt_dom = self.arena.alloc(Ty::Constr {
                stamp: builtin_stamps::OPTION,
                display_name: String::from("option"),
                args: vec![elem_ty],
            });
            unify(self.arena, arg_ty, opt_dom, UnifyMode::Standard, &site)?;
            opt_dom
        } else {
            arg_ty
        };
        let expected_arrow = self.arena.alloc(Ty::Arrow {
            label: call_arg.label.clone(),
            domain: arrow_dom,
            codomain: out_ty,
        });
        let call_site = span_to_site(self.source_map, call_span);
        unify(
            self.arena,
            cursor,
            expected_arrow,
            UnifyMode::Standard,
            &call_site,
        )?;
        Ok(out_ty)
    }

    /// Reconstructs a residual function arrow wrapping `skipped` parameters around `tail`.
    ///
    /// # Arguments
    /// * `skipped` - Ordered `(ParamLabel, domain_ty)` pairs skipped during commutation.
    /// * `tail` - Remaining codomain [`TypeId`].
    ///
    /// # Returns
    /// Reconstructed [`TypeId`].
    fn rebuild_skipped_arrows(&mut self, skipped: &[(ParamLabel, TypeId)], tail: TypeId) -> TypeId {
        let mut acc = tail;
        for (lbl, dom) in skipped.iter().rev() {
            acc = self.arena.alloc(Ty::Arrow {
                label: lbl.clone(),
                domain: *dom,
                codomain: acc,
            });
        }
        acc
    }

    /// Consumes a `(module M)` argument against an OCaml 5.5 [`Ty::ModArrow`] parameter.
    ///
    /// # Arguments
    /// * `root` - Callee [`TypeId`].
    /// * `param_stamp` - Formal module parameter [`StampId`].
    /// * `sig_id` - Required [`crate::types::SigId`].
    /// * `codomain` - Arrow result [`TypeId`].
    /// * `call_arg` - Supplied [`CallArg`].
    ///
    /// # Returns
    /// Substituted codomain [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if the argument is not `(module M)` or fails `sig_id` subsumption.
    fn consume_mod_arrow_arg(
        &mut self,
        root: TypeId,
        param_stamp: StampId,
        sig_id: crate::types::SigId,
        codomain: TypeId,
        call_arg: &CallArg,
    ) -> OlangResult<TypeId> {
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
        crate::modules::substitute_mod_arrow_sig_in_ty(
            self.arena,
            codomain,
            Some(sig_id),
            param_stamp,
            arg_sig,
        )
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
            let saved_level = self.level;
            let arm_depth = saved_depth.saturating_add(1);
            self.scope_depth = arm_depth;
            self.env.push_scope();

            let arm_res: OlangResult<()> = match &arm.rhs {
                MatchRhs::RefutationDot => {
                    let explicit_ctor = if let Pattern::Construct {
                        ctor: ConstructorHead::Named(qc),
                        ..
                    } = &pat_node.kind
                    {
                        let exp_owner = self.head_stamp_of(scrutinee_ty)?;
                        Some(self.env.resolve_ctor_with_expected(
                            self.arena,
                            qc,
                            exp_owner,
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
                    )
                }
                MatchRhs::Expr(rhs_expr) => {
                    self.level = saved_level.next_nested();
                    self.check_single_value_arm(
                        arm,
                        &pat_node.kind,
                        *rhs_expr,
                        (scrutinee_ty, res_ty, arm_depth),
                        &mut covered_top_ctors,
                    )
                }
            };

            self.level = saved_level;
            self.env.pop_scope();
            self.scope_depth = saved_depth;
            arm_res?;
        }

        if run_exhaustiveness {
            analyze_match_arms(self, scrutinee_ty, arms, match_span)?;
        }
        Ok(res_ty)
    }

    /// Type-checks one evaluated `match` / `function` / `try` arm (`MatchRhs::Expr`).
    ///
    /// # Arguments
    /// * `arm` - Surface [`MatchArm`].
    /// * `pat_kind` - Surface [`Pattern`] kind.
    /// * `rhs_expr` - Branch body [`ExprId`].
    /// * `ctx_tys` - `(scrutinee_ty, res_ty, arm_depth)`.
    /// * `covered_top_ctors` - Mutable covered-constructor set for `.` refutation verification.
    ///
    /// # Errors
    /// Returns [`OlangError`] on pattern, guard, body, or GADT escape errors.
    fn check_single_value_arm(
        &mut self,
        arm: &MatchArm,
        pat_kind: &Pattern,
        rhs_expr: ExprId,
        ctx_tys: (TypeId, TypeId, u32),
        covered_top_ctors: &mut BTreeSet<String>,
    ) -> OlangResult<()> {
        let (scrutinee_ty, res_ty, arm_depth) = ctx_tys;
        let is_effect_arm = matches!(pat_kind, Pattern::Effect { .. });
        let is_exn_arm = matches!(pat_kind, Pattern::Exception(_));
        let gadt_snap = self.arena.snapshot();
        let pat_target = if is_effect_arm { res_ty } else { scrutinee_ty };
        let pb = match self.check_pattern(arm.pat, pat_target, None) {
            Ok(b) => b,
            Err(e) => {
                self.arena.rollback(gadt_snap);
                return Err(e);
            }
        };
        self.commit_pat_bindings(&pb);

        if arm.guard.is_none() && !is_exn_arm && !is_effect_arm {
            record_covered_arm_ctor(self.ast, pat_kind, covered_top_ctors)?;
        }

        let pat_span = self.ast.get(arm.pat)?.span;
        let pat_attrs = collect_pattern_attrs(self.ast, arm.pat)?;
        let eval_res: OlangResult<()> = (|| {
            if let Some(guard_expr) = arm.guard {
                let pre_guard_refs: BTreeMap<String, (SymbolId, usize)> = pb
                    .vars
                    .iter()
                    .map(|(k, &(_, sym))| (k.clone(), (sym, self.symbols.ref_count_for(sym))))
                    .collect();
                let bool_ty = self.arena.alloc(Ty::Prim(PrimTy::Bool));
                let gty = self.check_expr_non_tail(guard_expr, Some(bool_ty))?;
                let gsite = span_to_site(self.source_map, self.ast.get(guard_expr)?.span);
                unify(self.arena, gty, bool_ty, UnifyMode::Standard, &gsite)?;
                let ambig_vars = collect_asymmetric_or_vars(self.ast, arm.pat)?;
                for (ambig_var, &(sym, before)) in &pre_guard_refs {
                    if ambig_vars.contains(ambig_var) && self.symbols.ref_count_for(sym) > before {
                        self.emit_warning(
                            self.ast.get(guard_expr)?.span,
                            OcamlWarningNumber::AMBIGUOUS_VAR_IN_PATTERN_GUARD,
                            format!(
                                "ambiguous or-pattern variables under guard; variable {ambig_var} appears in different places in different or-pattern alternatives."
                            ),
                        )?;
                    }
                }
            }
            let rhs_span = self.ast.get(rhs_expr)?.span;
            let arm_ty = self.check_expr(rhs_expr, Some(res_ty))?;
            let rsite = span_to_site(self.source_map, rhs_span);
            unify(self.arena, arm_ty, res_ty, UnifyMode::Standard, &rsite)?;
            check_no_scope_escape(self.arena, res_ty, arm_depth, self.source_map, rhs_span)?;
            for (vname, &(_, vsym)) in &pb.vars {
                if !vname.starts_with('_') && !self.symbols.is_referenced(vsym) {
                    self.with_scoped_warning_attrs(&pat_attrs, |tc| {
                        tc.emit_warning(
                            pat_span,
                            OcamlWarningNumber::UNUSED_VAR_STRICT,
                            format!("unused variable {vname}."),
                        )
                    })?;
                }
            }
            Ok(())
        })();
        self.arena.clear_skolem_equations_since(gadt_snap);
        eval_res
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
        let mut combined_rhs = self.check_let_op_binding_rhs(first, span)?;
        let (_, first_pat_ty) = self.arena.fresh_var(self.level);
        let mut acc_pat_ty = first_pat_ty;
        let mut pat_pairs = vec![(first.pat, first_pat_ty)];

        for (and_op, ab) in ands {
            let and_ident = OperatorIdent::new(and_op.clone())?;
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
            let rhs_b = self.check_let_op_binding_rhs(ab, span)?;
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

        let op_ident = OperatorIdent::new(let_op.to_owned())?;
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
        let mut combined_pb = PatBindings::default();
        for (pid, pty) in pat_pairs {
            let pspan = self.ast.get(pid)?.span;
            let pb = self.check_pattern(pid, pty, None)?;
            if let Err(err) = combined_pb.merge_disjoint(pb, self.source_map, pspan) {
                self.env.pop_scope();
                return Err(err);
            }
        }
        self.commit_pat_bindings(&combined_pb);
        let body_res = self.check_expr_non_tail(body, None);
        self.env.pop_scope();
        let body_ty = body_res?;
        for (vname, &(_, vsym)) in &combined_pb.vars {
            if !vname.starts_with('_') && !self.symbols.is_referenced(vsym) {
                self.emit_warning(
                    span,
                    OcamlWarningNumber::UNUSED_VAR,
                    format!("unused variable {vname}."),
                )?;
            }
        }

        let cont_fn = arr(self.arena, acc_pat_ty, body_ty);
        let (_, final_res) = self.arena.fresh_var(self.level);
        let exp_let = arr2(self.arena, combined_rhs, cont_fn, final_res);
        let site = span_to_site(self.source_map, span);
        unify(self.arena, op_fn, exp_let, UnifyMode::Standard, &site)?;
        Ok(final_res)
    }

    /// Evaluates one [`LetOpBinding`] RHS, honoring optional `params` and `: ty` constraint!
    ///
    /// # Arguments
    /// * `lb` - Surface [`LetOpBinding`].
    /// * `span` - Enclosing [`SourceSpan`].
    ///
    /// # Returns
    /// Elaborated RHS [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on parameter, constraint, or body type mismatch.
    fn check_let_op_binding_rhs(
        &mut self,
        lb: &LetOpBinding,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let site = span_to_site(self.source_map, span);
        if lb.params.is_empty() {
            if let Some(tid) = lb.ty {
                let annot = self.lower_type_expr(tid)?;
                let rty = self.check_expr(lb.expr, Some(annot))?;
                unify(self.arena, rty, annot, UnifyMode::Standard, &site)?;
                return Ok(annot);
            }
            return self.check_expr(lb.expr, None);
        }
        let saved_depth = self.scope_depth;
        let saved_level = self.level;
        let inner_depth = saved_depth.saturating_add(1);
        self.scope_depth = inner_depth;
        self.level = saved_level.next_nested();
        self.env.push_scope();
        let param_snap = self.arena.snapshot();
        let res: OlangResult<TypeId> = (|| {
            let fty = self.check_params_and_body(&lb.params, lb.expr, None, span)?;
            if let Some(tid) = lb.ty {
                let annot = self.lower_type_expr(tid)?;
                let arrow_cnt = lb
                    .params
                    .iter()
                    .filter(|p| !matches!(p, FuncParam::NewType(_)))
                    .count();
                let cod = peel_arrow_codomain(self.arena, fty, arrow_cnt)?;
                unify(self.arena, cod, annot, UnifyMode::Standard, &site)?;
            }
            Ok(fty)
        })();
        self.arena.rollback_skolems_only(param_snap);
        self.level = saved_level;
        self.env.pop_scope();
        self.scope_depth = saved_depth;
        let fty = res?;
        check_no_scope_escape(
            self.arena,
            fty,
            inner_depth,
            self.source_map,
            self.ast.get(lb.expr)?.span,
        )?;
        self.arena
            .unskolemize_locally_abstract(fty, inner_depth, saved_level)
    }

    /// Checks a tuple expression (`(1, 2)` or `(~x:1, ~y:2)`).
    ///
    /// # Arguments
    /// * `items` - Tuple element `(Option<LabelIdent>, ExprId)` slice.
    /// * `expected` - Optional expected [`TypeId`].
    /// * `span` - Tuple expression [`SourceSpan`].
    ///
    /// # Returns
    /// [`Ty::Tuple`] [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on element type errors or labeled tuples under `< V5_4`.
    fn check_tuple_expr(
        &mut self,
        items: &[(Option<LabelIdent>, ExprId)],
        expected: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        if items.iter().any(|(lbl, _)| lbl.is_some()) {
            self.require_standard(olang_types::OcamlStandard::V5_4, "labeled tuples", span)?;
        }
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
        match ctor {
            ConstructorHead::Nil => {
                if let Some(cinfo) =
                    self.try_resolve_custom_list_ctor(UpperIdent::nil_ctor(), expected, span)?
                {
                    self.verify_not_private_ctor_value(&cinfo, span)?;
                    let inst = instantiate_ctor_expr(self.arena, &cinfo, self.level)?;
                    if let Some(exp_ty) = expected {
                        let site = span_to_site(self.source_map, span);
                        let _ = unify(self.arena, inst.ret_ty, exp_ty, UnifyMode::Standard, &site);
                    }
                    return Ok(inst.ret_ty);
                }
                let (_, elem_ty) = self.arena.fresh_var(self.level);
                Ok(self.arena.alloc(Ty::Constr {
                    stamp: builtin_stamps::LIST,
                    display_name: String::from("list"),
                    args: vec![elem_ty],
                }))
            }
            ConstructorHead::Cons(hd, tl) => {
                if let Some(cinfo) =
                    self.try_resolve_custom_list_ctor(UpperIdent::cons_ctor(), expected, span)?
                {
                    return self.check_custom_cons_expr(&cinfo, (*hd, *tl), expected, span);
                }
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
                self.check_named_construct_expr(qctor, arg, expected, span)
            }
        }
    }

    /// Checks a `hd :: tl` expression against a custom 2-argument variant or GADT `( :: )` constructor.
    ///
    /// # Arguments
    /// * `cinfo` - Resolved custom `( :: )` [`CtorInfo`].
    /// * `hd_tl` - Pair `(hd_expr, tl_expr)`.
    /// * `expected` - Optional expected [`TypeId`] driving GADT return index propagation.
    /// * `span` - Expression [`SourceSpan`].
    ///
    /// # Returns
    /// Instantiated constructor result [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on private constructor, arity, or argument type mismatch.
    fn check_custom_cons_expr(
        &mut self,
        cinfo: &CtorInfo,
        hd_tl: (ExprId, ExprId),
        expected: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let site = span_to_site(self.source_map, span);
        self.verify_not_private_ctor_value(cinfo, span)?;
        let inst = instantiate_ctor_expr(self.arena, cinfo, self.level)?;
        if let Some(exp_ty) = expected {
            let _ = unify(self.arena, inst.ret_ty, exp_ty, UnifyMode::Standard, &site);
        }
        let CtorPayload::Tuple(arg_tys) = &inst.payload else {
            return Err(site.mismatch(
                self.arena,
                inst.ret_ty,
                inst.ret_ty,
                format!("constructor '{}' arity mismatch", cinfo.name),
            ));
        };
        let [hd_exp, tl_exp] = arg_tys.as_slice() else {
            return Err(site.mismatch(
                self.arena,
                inst.ret_ty,
                inst.ret_ty,
                format!("constructor '{}' requires 2 arguments", cinfo.name),
            ));
        };
        let actual_hd = self.check_expr(hd_tl.0, Some(*hd_exp))?;
        let hd_site = span_to_site(self.source_map, self.ast.get(hd_tl.0)?.span);
        unify(
            self.arena,
            actual_hd,
            *hd_exp,
            UnifyMode::Standard,
            &hd_site,
        )?;
        let actual_tl = self.check_expr(hd_tl.1, Some(*tl_exp))?;
        let tl_site = span_to_site(self.source_map, self.ast.get(hd_tl.1)?.span);
        unify(
            self.arena,
            actual_tl,
            *tl_exp,
            UnifyMode::Standard,
            &tl_site,
        )?;
        Ok(inst.ret_ty)
    }

    /// Resolves and checks a named variant, GADT, or extensible constructor expression (`Some 1`, `Inline { ... }`).
    ///
    /// # Arguments
    /// * `qctor` - Qualified constructor [`QualIdent<UpperIdent>`].
    /// * `arg` - Optional payload [`ExprId`].
    /// * `expected` - Optional expected [`TypeId`] for type-directed disambiguation.
    /// * `span` - Expression [`SourceSpan`].
    ///
    /// # Returns
    /// Instantiated constructor result [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on unbound/private constructors or payload arity/type mismatch.
    fn check_named_construct_expr(
        &mut self,
        qctor: &QualIdent<UpperIdent>,
        arg: Option<ExprId>,
        expected: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let site = span_to_site(self.source_map, span);
        let expected_owner = if let Some(exp_ty) = expected {
            self.head_stamp_of(exp_ty)?
        } else {
            None
        };
        let (cinfo, disambig) = self.env.resolve_ctor_with_expected_and_diag(
            self.arena,
            qctor,
            expected_owner,
            self.source_map,
            span,
            self.symbols,
        )?;
        self.emit_disambiguation_warning(
            disambig,
            "constructor",
            &cinfo.name,
            &cinfo.owner_name,
            span,
        )?;
        self.check_and_emit_item_alerts(
            Namespace::Constructor,
            qctor.module_path.as_ref(),
            qctor.name.as_str(),
            span,
        )?;
        self.verify_not_private_ctor_value(&cinfo, span)?;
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
                let Expr::Record { base, fields } = self.ast.get(arg_expr)?.kind.clone() else {
                    return Err(site.mismatch(
                        self.arena,
                        inst.ret_ty,
                        inst.ret_ty,
                        "inline record constructor requires '{ ... }' argument",
                    ));
                };
                let _ =
                    self.check_record_expr(base, &fields, Some(inst.ret_ty), span, Some(ifields))?;
                Ok(inst.ret_ty)
            }
            (CtorPayload::Nullary, Some(_))
            | (CtorPayload::Tuple(_) | CtorPayload::InlineRecord(_), None) => Err(site.mismatch(
                self.arena,
                inst.ret_ty,
                inst.ret_ty,
                format!("constructor '{}' arity mismatch", cinfo.name),
            )),
        }
    }

    /// Rejects direct value construction of a `private` variant or `+= private` extensible constructor.
    ///
    /// # Arguments
    /// * `cinfo` - Resolved [`CtorInfo`].
    /// * `span` - Construction [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError::PrivateTypeViolation`] when `cinfo` belongs to a `private` type/extension.
    fn verify_not_private_ctor_value(&self, cinfo: &CtorInfo, span: SourceSpan) -> OlangResult<()> {
        if self
            .arena
            .is_private_ext_ctor(cinfo.owner_stamp, &cinfo.name)
            || self
                .arena
                .get_type_decl(cinfo.owner_stamp)
                .is_some_and(|d| d.private_flag == PrivateFlag::Private)
        {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::PrivateTypeViolation {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                type_name: cinfo.owner_name.clone(),
                reason: format!(
                    "cannot create values of private type via constructor '{}'",
                    cinfo.name
                ),
            });
        }
        Ok(())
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
        let _ = span;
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
                row_tail: None,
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
            self.check_expr_non_tail(b_id, expected)?
        } else {
            expected.unwrap_or_else(|| self.arena.fresh_var(self.level).1)
        };

        let mut pre_owner = if inline_fields.is_none() {
            self.head_stamp_of(rec_ty)?
        } else {
            None
        };
        let pre_disambiguated = if inline_fields.is_none() && pre_owner.is_none() {
            let qfields: Vec<&QualIdent<LowerIdent>> = fields.iter().map(|rf| &rf.field).collect();
            let (winner, pre_flag) = self.disambiguate_record_field_set(&qfields, span)?;
            pre_owner = winner;
            pre_flag
        } else {
            false
        };

        let mut seen_labels = BTreeSet::new();
        for rf in fields {
            if !seen_labels.insert(rf.field.name.as_str().to_owned()) {
                return Err(site.mismatch(
                    self.arena,
                    rec_ty,
                    rec_ty,
                    format!("duplicate record field '{}'", rf.field.name.as_str()),
                ));
            }
            let expected_fty = self.resolve_record_expr_field_ty(
                &rf.field,
                rec_ty,
                inline_fields,
                (pre_owner, pre_disambiguated),
                span,
            )?;
            self.check_record_expr_field_value(rf, expected_fty, span)?;
        }
        self.verify_record_completeness(base.is_some(), &seen_labels, inline_fields, rec_ty, span)?;
        Ok(rec_ty)
    }

    /// Resolves a single record expression field label against `inline_fields` or `self.env`, unifying `rec_ty`.
    ///
    /// # Arguments
    /// * `field` - Qualified field label [`QualIdent<LowerIdent>`].
    /// * `rec_ty` - Enclosing record [`TypeId`].
    /// * `inline_fields` - Optional inline-record [`FieldInfo`] slice.
    /// * `disambig_ctx` - Pair `(pre_owner, pre_disambiguated)` from candidate-set disambiguation.
    /// * `span` - Enclosing record [`SourceSpan`].
    ///
    /// # Returns
    /// Instantiated expected [`TypeId`] for `field`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on unknown fields, private record construction, or owner mismatch.
    fn resolve_record_expr_field_ty(
        &mut self,
        field: &QualIdent<LowerIdent>,
        rec_ty: TypeId,
        inline_fields: Option<&[FieldInfo]>,
        disambig_ctx: (Option<StampId>, bool),
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        if let Some(ifields) = inline_fields {
            return ifields
                .iter()
                .find(|f| f.name == field.name.as_str())
                .map(|f| f.field_ty)
                .ok_or_else(|| {
                    crate::resolve::name_err(
                        self.source_map,
                        span,
                        field.name.as_str(),
                        "label",
                        "unknown inline record field",
                    )
                });
        }
        let (pre_owner, pre_disambiguated) = disambig_ctx;
        let site = span_to_site(self.source_map, span);
        let expected_owner = pre_owner.or(self.head_stamp_of(rec_ty)?);
        let mut construction_scratch = SymbolTable::new();
        let (finfo, disambig) = self.env.resolve_field_with_diag(
            self.arena,
            field,
            expected_owner,
            self.source_map,
            span,
            &mut construction_scratch,
        )?;
        if !pre_disambiguated {
            self.emit_disambiguation_warning(
                disambig,
                "field",
                &finfo.name,
                &finfo.owner_name,
                span,
            )?;
        }
        self.check_and_emit_item_alerts(
            Namespace::Label,
            field.module_path.as_ref(),
            field.name.as_str(),
            span,
        )?;
        if self
            .arena
            .get_type_decl(finfo.owner_stamp)
            .is_some_and(|d| d.private_flag == PrivateFlag::Private)
        {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::PrivateTypeViolation {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                type_name: finfo.owner_name.clone(),
                reason: String::from(
                    "cannot create or functionally update values of a private record type",
                ),
            });
        }
        let (inst_rec, inst_fty) = self.instantiate_field(&finfo)?;
        unify(self.arena, rec_ty, inst_rec, UnifyMode::Standard, &site)?;
        Ok(inst_fty)
    }

    /// Checks the explicit value or punned identifier binding of a [`RecordExprField`] against `expected_fty`.
    ///
    /// # Arguments
    /// * `rf` - Surface [`RecordExprField`].
    /// * `expected_fty` - Expected field [`TypeId`] (possibly [`Ty::Poly`]).
    /// * `span` - Enclosing record [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on unbound punned variable or value type mismatch.
    fn check_record_expr_field_value(
        &mut self,
        rf: &RecordExprField,
        expected_fty: TypeId,
        span: SourceSpan,
    ) -> OlangResult<()> {
        let site = span_to_site(self.source_map, span);
        let froot = self.arena.repr(expected_fty)?;
        let expected_poly = if let Ty::Poly(scheme) = self.arena.get(froot)?.clone() {
            Some(scheme)
        } else {
            None
        };
        if let Some(val_expr) = rf.value {
            let val_span = self.ast.get(val_expr)?.span;
            if let Some(scheme) = expected_poly {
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
            let target_ty = expected_poly.map_or(expected_fty, |sc| {
                self.arena.skolemize_poly_check(&sc).unwrap_or(expected_fty)
            });
            let raw_pun = self.arena.instantiate(&pun_scheme, self.level)?;
            let pun_ty = if let Some(Ty::Poly(inner)) = self
                .arena
                .repr(raw_pun)
                .ok()
                .and_then(|r| self.arena.get(r).ok())
                .cloned()
            {
                self.arena
                    .instantiate(&inner, self.level)
                    .unwrap_or(raw_pun)
            } else {
                raw_pun
            };
            unify(self.arena, pun_ty, target_ty, UnifyMode::Standard, &site)?;
        }
        Ok(())
    }

    /// Enforces complete field sets on fresh record literals (`base.is_none()`) and emits `W23` on redundant `with` updates.
    ///
    /// # Arguments
    /// * `has_base` - Whether `{ base with ... }` was written.
    /// * `seen_labels` - Field names initialized in this record expression.
    /// * `inline_fields` - Optional inline-record [`FieldInfo`] slice.
    /// * `rec_ty` - Resolved record [`TypeId`].
    /// * `span` - Record [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError::TypeMismatch`] if `has_base == false` omits required fields.
    fn verify_record_completeness(
        &mut self,
        has_base: bool,
        seen_labels: &BTreeSet<String>,
        inline_fields: Option<&[FieldInfo]>,
        rec_ty: TypeId,
        span: SourceSpan,
    ) -> OlangResult<()> {
        let decl_fields: Vec<String> = match inline_fields {
            Some(ifields) => ifields.iter().map(|f| f.name.clone()).collect(),
            None => self
                .head_stamp_of(rec_ty)?
                .into_iter()
                .filter_map(|st| self.arena.get_type_decl(st))
                .flat_map(TypeDeclInfo::record_fields)
                .map(|f| f.name.clone())
                .collect(),
        };
        if !has_base {
            let site = span_to_site(self.source_map, span);
            for req in &decl_fields {
                if !seen_labels.contains(req) {
                    return Err(site.mismatch(
                        self.arena,
                        rec_ty,
                        rec_ty,
                        format!("missing required record field '{req}'"),
                    ));
                }
            }
        } else if seen_labels.len() == decl_fields.len() {
            self.emit_warning(
                span,
                OcamlWarningNumber::USELESS_RECORD_WITH,
                "all the fields are explicitly listed in this record: the 'with' clause is useless",
            )?;
        }
        Ok(())
    }

    /// Resolves a record field for `base.field` or `base.field <- v`.
    ///
    /// Supports constructor-scoped inline records when `expected_owner` belongs to
    /// `self.inline_record_stamps` without exposing inline record labels in ambient `self.env.fields`.
    ///
    /// # Arguments
    /// * `field` - Qualified field [`LowerIdent`].
    /// * `expected_owner` - Optional head [`StampId`] of `base`.
    /// * `span` - Projection/assignment [`SourceSpan`].
    ///
    /// # Returns
    /// Resolved [`FieldInfo`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `field` is unbound.
    fn resolve_proj_field(
        &mut self,
        field: &QualIdent<LowerIdent>,
        expected_owner: Option<StampId>,
        span: SourceSpan,
    ) -> OlangResult<FieldInfo> {
        if field.module_path.is_none()
            && let Some(owner_st) = expected_owner
            && self.inline_record_stamps.contains(&owner_st)
            && let Some(found) = self
                .arena
                .get_type_decl(owner_st)
                .into_iter()
                .flat_map(TypeDeclInfo::record_fields)
                .find(|f| f.name == field.name.as_str())
        {
            return Ok(found.clone());
        }
        let (finfo, disambig) = self.env.resolve_field_with_diag(
            self.arena,
            field,
            expected_owner,
            self.source_map,
            span,
            self.symbols,
        )?;
        self.emit_disambiguation_warning(disambig, "field", &finfo.name, &finfo.owner_name, span)?;
        self.check_and_emit_item_alerts(
            Namespace::Label,
            field.module_path.as_ref(),
            field.name.as_str(),
            span,
        )?;
        Ok(finfo)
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
        let finfo = self.resolve_proj_field(field, expected_owner, span)?;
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
        let finfo = self.resolve_proj_field(field, expected_owner, span)?;
        if self
            .arena
            .get_type_decl(finfo.owner_stamp)
            .is_some_and(|d| d.private_flag == PrivateFlag::Private)
        {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::PrivateTypeViolation {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                type_name: finfo.owner_name.clone(),
                reason: format!(
                    "cannot assign field '{}' of private record type",
                    finfo.name
                ),
            });
        }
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
        let val_span = self.ast.get(value)?.span;
        let froot = self.arena.repr(fty)?;
        if let Ty::Poly(scheme) = self.arena.get(froot)?.clone() {
            check_poly_argument(self, value, &scheme, val_span)?;
        } else {
            let vty = self.check_expr(value, Some(fty))?;
            let vsite = span_to_site(self.source_map, val_span);
            unify(self.arena, vty, fty, UnifyMode::Standard, &vsite)?;
        }
        Ok(self.arena.alloc(Ty::Prim(PrimTy::Unit)))
    }

    /// Checks array/iarray/string/bytes/`Bigarray` indexing and user-defined custom indexing operators
    /// (`base.(i)`, `base.[i]`, `base.{i1, ..., iN}`, `base.%(i)`, `base.M.%(i1; i2) <- v`).
    ///
    /// # Arguments
    /// * `expr_id` - Enclosing [`ExprId`] for recording [`Self::resolved_index_ops`].
    /// * `syntax` - `(bracket, op_module_path, custom_op)` descriptor.
    /// * `base` - Container [`ExprId`].
    /// * `indices` - Index [`ExprId`] slice.
    /// * `assign` - Optional RHS [`ExprId`].
    /// * `span` - Expression [`SourceSpan`].
    ///
    /// # Returns
    /// Element/result [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on mutating an immutable `iarray`/`string`, unbound custom operator, or type mismatch.
    fn check_index_expr(
        &mut self,
        expr_id: ExprId,
        syntax: (IndexBracket, Option<&ModPath>, Option<&OperatorIdent>),
        base: ExprId,
        indices: &[ExprId],
        assign: Option<ExprId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let (bracket, op_module_path, custom_op) = syntax;
        let arity = if indices.len() > 1 {
            IndexOpArity::MultiIndex
        } else {
            IndexOpArity::Single
        };
        let access = if assign.is_some() {
            IndexOpAccess::Set
        } else {
            IndexOpAccess::Get
        };
        let custom_desc = CustomIndexOp {
            op: custom_op.cloned(),
            bracket,
            arity,
            access,
        };
        let canonical = custom_desc.canonical_name();
        let use_custom = custom_op.is_some()
            || op_module_path.is_some()
            || self.env.has_unqualified_value(&canonical)
            || (matches!(bracket, IndexBracket::Paren | IndexBracket::Bracket)
                && indices.len() > 1);
        if use_custom {
            return self.check_custom_index_op_expr(
                expr_id,
                (op_module_path, custom_desc),
                base,
                indices,
                assign,
                span,
            );
        }

        let site = span_to_site(self.source_map, span);
        let base_ty = self.check_expr(base, None)?;
        if bracket == IndexBracket::Brace {
            return self.check_bigarray_brace_expr(expr_id, base_ty, indices, assign, span);
        }

        let int_ty = self.arena.alloc(Ty::Prim(PrimTy::Int));
        for &idx_e in indices {
            let ity = self.check_expr(idx_e, Some(int_ty))?;
            unify(self.arena, ity, int_ty, UnifyMode::Standard, &site)?;
        }
        let elem_ty = match bracket {
            IndexBracket::Paren => {
                let (_, ety) = self.arena.fresh_var(self.level);
                if expected_head_is_iarray(self, Some(base_ty))? {
                    if assign.is_some() {
                        return Err(site.mismatch(
                            self.arena,
                            base_ty,
                            base_ty,
                            "cannot mutate immutable iarray via '.() <-'",
                        ));
                    }
                    let iarr_ty = self.arena.alloc(Ty::Constr {
                        stamp: builtin_stamps::IARRAY,
                        display_name: String::from("iarray"),
                        args: vec![ety],
                    });
                    unify(self.arena, base_ty, iarr_ty, UnifyMode::Standard, &site)?;
                } else {
                    let arr_ty = self.arena.alloc(Ty::Constr {
                        stamp: builtin_stamps::ARRAY,
                        display_name: String::from("array"),
                        args: vec![ety],
                    });
                    unify(self.arena, base_ty, arr_ty, UnifyMode::Standard, &site)?;
                }
                ety
            }
            IndexBracket::Bracket | IndexBracket::Brace => {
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
        };
        if let Some(rhs) = assign {
            let rty = self.check_expr(rhs, Some(elem_ty))?;
            unify(self.arena, rty, elem_ty, UnifyMode::Standard, &site)?;
            return Ok(self.arena.alloc(Ty::Prim(PrimTy::Unit)));
        }
        Ok(elem_ty)
    }

    /// Resolves and checks a user-defined custom indexing operator (`.%()`, `.M.%(;..)<-`, `( .{} )`).
    ///
    /// # Arguments
    /// * `expr_id` - Enclosing [`ExprId`].
    /// * `op_spec` - `(op_module_path, CustomIndexOp)`.
    /// * `base` - Container [`ExprId`].
    /// * `indices` - Index [`ExprId`] slice.
    /// * `assign` - Optional RHS [`ExprId`].
    /// * `span` - Expression [`SourceSpan`].
    ///
    /// # Returns
    /// Result [`TypeId`] of the custom indexing operator call.
    ///
    /// # Errors
    /// Returns [`OlangError`] if the custom operator is unbound or operand types mismatch.
    fn check_custom_index_op_expr(
        &mut self,
        expr_id: ExprId,
        op_spec: (Option<&ModPath>, CustomIndexOp),
        base: ExprId,
        indices: &[ExprId],
        assign: Option<ExprId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let (op_mod, custom_desc) = op_spec;
        let arity = custom_desc.arity;
        let access = custom_desc.access;
        let op_name = custom_desc.canonical_name();
        let mod_path_str = op_mod.map(crate::resolve::format_mod_path);
        let qval = QualIdent {
            module_path: op_mod.cloned(),
            name: ValueName::IndexOperator(custom_desc),
        };
        let scheme =
            self.env
                .resolve_value(self.arena, &qval, self.source_map, span, self.symbols)?;
        let op_fn_ty = self.arena.instantiate(&scheme, self.level)?;
        let site = span_to_site(self.source_map, span);
        let base_ty = self.check_expr(base, None)?;
        let idx_arg_ty = if let (IndexOpArity::Single, [single_idx]) = (arity, indices) {
            self.check_expr(*single_idx, None)?
        } else {
            let (_, elem_idx_ty) = self.arena.fresh_var(self.level);
            for &idx_e in indices {
                let ity = self.check_expr(idx_e, Some(elem_idx_ty))?;
                unify(self.arena, ity, elem_idx_ty, UnifyMode::Standard, &site)?;
            }
            self.arena.alloc(Ty::Constr {
                stamp: builtin_stamps::ARRAY,
                display_name: String::from("array"),
                args: vec![elem_idx_ty],
            })
        };
        let (_, out_ty) = self.arena.fresh_var(self.level);
        let expected_fn_ty = if let Some(rhs_e) = assign {
            let rhs_ty = self.check_expr(rhs_e, None)?;
            let step2 = arr(self.arena, rhs_ty, out_ty);
            let step1 = arr(self.arena, idx_arg_ty, step2);
            arr(self.arena, base_ty, step1)
        } else {
            arr2(self.arena, base_ty, idx_arg_ty, out_ty)
        };
        unify(
            self.arena,
            op_fn_ty,
            expected_fn_ty,
            UnifyMode::Standard,
            &site,
        )?;
        self.resolved_index_ops.insert(
            expr_id,
            ResolvedIndexOp {
                module_path: mod_path_str,
                operator_name: op_name,
                arity,
                access,
            },
        );
        Ok(out_ty)
    }

    /// Checks `Bigarray` `.{i1, ..., iN}` and `.{...} <- v` against `Bigarray.{Array1, Array2, Array3, Genarray}`.
    ///
    /// # Arguments
    /// * `expr_id` - Enclosing [`ExprId`].
    /// * `base_ty` - Inferred container [`TypeId`].
    /// * `indices` - Index [`ExprId`] slice.
    /// * `assign` - Optional RHS [`ExprId`].
    /// * `span` - Expression [`SourceSpan`].
    ///
    /// # Returns
    /// Unified element [`TypeId`] (or `unit` on `<-` assignment).
    ///
    /// # Errors
    /// Returns [`OlangError`] on container, index, or assigned value mismatch.
    fn check_bigarray_brace_expr(
        &mut self,
        expr_id: ExprId,
        base_ty: TypeId,
        indices: &[ExprId],
        assign: Option<ExprId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let site = span_to_site(self.source_map, span);
        let int_ty = self.arena.alloc(Ty::Prim(PrimTy::Int));
        let int_arr_ty = self.arena.alloc(Ty::Constr {
            stamp: builtin_stamps::ARRAY,
            display_name: String::from("array"),
            args: vec![int_ty],
        });
        let (submod, idx_param_tys, arity) = match indices {
            [only_idx] => {
                let idx0_ty = self.check_expr(*only_idx, None)?;
                let idx_root = self.arena.repr(idx0_ty)?;
                let base_root = self.arena.repr(base_ty)?;
                let is_array_idx = matches!(
                    self.arena.get(idx_root)?,
                    Ty::Constr { stamp, .. } if *stamp == builtin_stamps::ARRAY
                );
                let is_genarray_base = matches!(
                    self.arena.get(base_root)?,
                    Ty::Constr { stamp, display_name, .. }
                        if *stamp == builtin_stamps::BA_GENARRAY
                            || display_name.ends_with("Genarray.t")
                );
                if is_array_idx || is_genarray_base {
                    unify(self.arena, idx0_ty, int_arr_ty, UnifyMode::Standard, &site)?;
                    ("Genarray", vec![int_arr_ty], IndexOpArity::MultiIndex)
                } else {
                    unify(self.arena, idx0_ty, int_ty, UnifyMode::Standard, &site)?;
                    ("Array1", vec![int_ty], IndexOpArity::Single)
                }
            }
            [i1, i2] => {
                for &ie in [i1, i2] {
                    let ity = self.check_expr(ie, Some(int_ty))?;
                    unify(self.arena, ity, int_ty, UnifyMode::Standard, &site)?;
                }
                ("Array2", vec![int_ty, int_ty], IndexOpArity::MultiIndex)
            }
            [i1, i2, i3] => {
                for &ie in [i1, i2, i3] {
                    let ity = self.check_expr(ie, Some(int_ty))?;
                    unify(self.arena, ity, int_ty, UnifyMode::Standard, &site)?;
                }
                (
                    "Array3",
                    vec![int_ty, int_ty, int_ty],
                    IndexOpArity::MultiIndex,
                )
            }
            many => {
                for &ie in many {
                    let ity = self.check_expr(ie, Some(int_ty))?;
                    unify(self.arena, ity, int_ty, UnifyMode::Standard, &site)?;
                }
                ("Genarray", vec![int_arr_ty], IndexOpArity::MultiIndex)
            }
        };

        let (op_str, access) = if assign.is_some() {
            ("set", IndexOpAccess::Set)
        } else {
            ("get", IndexOpAccess::Get)
        };
        let ba_mod = ModPath::Dot(
            Box::new(ModPath::Ident(UpperIdent::new("Bigarray")?)),
            UpperIdent::new(submod)?,
        );
        let qop = QualIdent {
            module_path: Some(ba_mod),
            name: ValueName::Ident(LowerIdent::new(op_str)?),
        };
        let scheme =
            self.env
                .resolve_value(self.arena, &qop, self.source_map, span, self.symbols)?;
        let fn_ty = self.arena.instantiate(&scheme, self.level)?;
        let (_, out_ty) = self.arena.fresh_var(self.level);
        let mut tail = if let Some(rhs_e) = assign {
            let rhs_ty = self.check_expr(rhs_e, None)?;
            arr(self.arena, rhs_ty, out_ty)
        } else {
            out_ty
        };
        for &idx_t in idx_param_tys.iter().rev() {
            tail = arr(self.arena, idx_t, tail);
        }
        let expected_fn = arr(self.arena, base_ty, tail);
        unify(self.arena, fn_ty, expected_fn, UnifyMode::Standard, &site)?;
        self.resolved_index_ops.insert(
            expr_id,
            ResolvedIndexOp {
                module_path: Some(format!("Bigarray.{submod}")),
                operator_name: String::from(op_str),
                arity,
                access,
            },
        );
        Ok(out_ty)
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
        let cty = self.check_expr_non_tail(cond, Some(bty))?;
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
        name: Option<UpperIdent>,
        /// Parameter [`StampId`].
        stamp: StampId,
        /// Parameter [`crate::types::SigId`].
        sig_id: crate::types::SigId,
        /// Surface [`olang_types::compiler::ModTypeId`] annotation.
        mod_type_id: olang_types::compiler::ModTypeId,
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

/// Checks whether `ty_opt` resolves to a `[@@unboxed]` single-constructor variant or single-field record.
///
/// # Arguments
/// * `arena` - Elaborated [`TypeArena`].
/// * `ty_opt` - Optional inferred [`TypeId`].
///
/// # Returns
/// `true` iff `ty_opt`'s head nominal declaration carries [`UnboxedFlag::Unboxed`].
fn expr_ty_is_unboxed(arena: &TypeArena, ty_opt: Option<TypeId>) -> bool {
    let Some(ty) = ty_opt else {
        return false;
    };
    let peeled = arena.peel_head_type(ty);
    let Ok(Ty::Constr { stamp, .. }) = arena.get(peeled) else {
        return false;
    };
    arena
        .get_type_decl(*stamp)
        .is_some_and(|decl| decl.unboxed == UnboxedFlag::Unboxed)
}

/// Verifies static constructive safety of `let rec` bindings (`let rec x = x` and `[@@unboxed]`
/// wrappers `let rec x = Wrap x` rejected; `let rec ones = 1 :: ones` allowed).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `expr_types` - Inferred expression [`TypeId`]s.
/// * `bindings` - [`LetBinding`] slice.
/// * `source_map` - [`SourceMap`].
///
/// # Errors
/// Returns [`OlangError::RecursiveModuleUnsafe`] if a non-function `let rec` RHS dereferences a sibling unguarded.
fn verify_let_rec_safety(
    ast: &AstArena,
    arena: &TypeArena,
    expr_types: &BTreeMap<ExprId, TypeId>,
    bindings: &[LetBinding],
    source_map: &SourceMap,
) -> OlangResult<()> {
    let mut rec_names = BTreeSet::new();
    for b in bindings {
        collect_pat_var_names(ast, b.pat, &mut rec_names)?;
    }
    for b in bindings {
        if !b.params.is_empty() {
            continue;
        }
        if !is_constructive_rec_rhs(ast, arena, expr_types, b.expr, &rec_names)? {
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

/// Collects all bound value identifier keys introduced anywhere inside `pat_id`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Root [`PatId`].
/// * `out` - Destination identifier set.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn collect_pat_var_names(
    ast: &AstArena,
    pat_id: PatId,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &ast.get(pat_id)?.kind {
        Pattern::Var(v) => {
            out.insert(value_name_key(v));
        }
        Pattern::Alias { pat, alias } => {
            out.insert(alias.as_str().to_owned());
            collect_pat_var_names(ast, *pat, out)?;
        }
        Pattern::Tuple { items, .. } => {
            for (_, p) in items {
                collect_pat_var_names(ast, *p, out)?;
            }
        }
        Pattern::Construct { ctor, arg, .. } => {
            if let ConstructorHead::Cons(hd, tl) = ctor {
                collect_pat_var_names(ast, *hd, out)?;
                collect_pat_var_names(ast, *tl, out)?;
            }
            if let Some(a) = arg {
                collect_pat_var_names(ast, *a, out)?;
            }
        }
        Pattern::PolyVariant { arg: Some(a), .. }
        | Pattern::Constraint { pat: a, .. }
        | Pattern::Attributed { pat: a, .. }
        | Pattern::Lazy(a)
        | Pattern::Exception(a)
        | Pattern::Open { pat: a, .. } => {
            collect_pat_var_names(ast, *a, out)?;
        }
        Pattern::Record { fields, .. } => {
            for rf in fields {
                if let Some(sub) = rf.pat {
                    collect_pat_var_names(ast, sub, out)?;
                } else {
                    out.insert(rf.field.name.as_str().to_owned());
                }
            }
        }
        Pattern::Array { elems, .. } => {
            for e in elems {
                collect_pat_var_names(ast, *e, out)?;
            }
        }
        Pattern::Or { left, right }
        | Pattern::Effect {
            eff_pat: left,
            cont_pat: right,
        } => {
            collect_pat_var_names(ast, *left, out)?;
            collect_pat_var_names(ast, *right, out)?;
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

/// Checks whether a parameterless `let rec` RHS is statically constructive (lambda, `lazy`, or
/// contractive boxed constructor/tuple/record; `[@@unboxed]` wrappers are runtime-transparent!).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `expr_types` - Inferred expression [`TypeId`]s.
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
    arena: &TypeArena,
    expr_types: &BTreeMap<ExprId, TypeId>,
    expr_id: ExprId,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    match &ast.get(expr_id)?.kind {
        Expr::Function(_) | Expr::Lazy(_) | Expr::Constant(_) => Ok(true),
        Expr::Constraint { expr, .. } | Expr::Attributed { expr, .. } => {
            is_constructive_rec_rhs(ast, arena, expr_types, *expr, rec_names)
        }
        Expr::Ident(qv) => {
            Ok(!(qv.module_path.is_none() && rec_names.contains(&value_name_key(&qv.name))))
        }
        Expr::Construct { ctor, arg } => {
            is_constructive_construct_rhs(ast, arena, expr_types, (expr_id, *arg), ctor, rec_names)
        }
        Expr::PolyVariant { arg, .. } => arg.map_or(Ok(true), |a| {
            expr_guarded_under_ctor(ast, arena, expr_types, a, rec_names)
        }),
        Expr::Tuple(items) => {
            for (_, e) in items {
                if !expr_guarded_under_ctor(ast, arena, expr_types, *e, rec_names)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Expr::Record { base: None, fields } => {
            let unboxed = if expr_ty_is_unboxed(arena, expr_types.get(&expr_id).copied()) {
                UnboxedFlag::Unboxed
            } else {
                UnboxedFlag::Boxed
            };
            are_record_fields_constructive(ast, arena, expr_types, fields, rec_names, unboxed)
        }
        Expr::Let { .. }
        | Expr::LetOp { .. }
        | Expr::LetLocalItem { .. }
        | Expr::Apply { .. }
        | Expr::Match { .. }
        | Expr::Try { .. }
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
        | Expr::Coerce { .. }
        | Expr::SendMethod { .. }
        | Expr::NewInstance(_)
        | Expr::SetInstVar { .. }
        | Expr::CloneObject(_)
        | Expr::ImmediateObject(_)
        | Expr::PackModule { .. }
        | Expr::Assert(_)
        | Expr::Extension { .. } => Ok(!expr_mentions_rec(ast, expr_id, rec_names)?),
    }
}

/// Checks whether a variant or `[@@unboxed]` constructor application is a constructive `let rec` RHS.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `expr_types` - Inferred expression [`TypeId`]s.
/// * `construct_node` - Pair `(expr_id, arg)` of the constructor expression and optional payload.
/// * `ctor` - [`ConstructorHead<ExprId>`].
/// * `rec_names` - Names bound in the `let rec` group.
///
/// # Returns
/// `Ok(true)` if the constructor application is statically constructive.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn is_constructive_construct_rhs(
    ast: &AstArena,
    arena: &TypeArena,
    expr_types: &BTreeMap<ExprId, TypeId>,
    construct_node: (ExprId, Option<ExprId>),
    ctor: &ConstructorHead<ExprId>,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    let (expr_id, arg) = construct_node;
    if let ConstructorHead::Cons(hd, tl) = ctor {
        return Ok(
            expr_guarded_under_ctor(ast, arena, expr_types, *hd, rec_names)?
                && expr_guarded_under_ctor(ast, arena, expr_types, *tl, rec_names)?,
        );
    }
    if expr_ty_is_unboxed(arena, expr_types.get(&expr_id).copied()) {
        return arg.map_or(Ok(true), |a| {
            if let Expr::Record { base: None, fields } = &ast.get(a)?.kind {
                are_record_fields_constructive(
                    ast,
                    arena,
                    expr_types,
                    fields,
                    rec_names,
                    UnboxedFlag::Unboxed,
                )
            } else {
                is_constructive_rec_rhs(ast, arena, expr_types, a, rec_names)
            }
        });
    }
    arg.map_or(Ok(true), |a| {
        expr_guarded_under_ctor(ast, arena, expr_types, a, rec_names)
    })
}

/// Checks whether all field initializers of a record literal satisfy `let rec` constructiveness.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `expr_types` - Inferred expression [`TypeId`]s.
/// * `fields` - [`RecordExprField`] slice.
/// * `rec_names` - Names bound in the `let rec` group.
/// * `unboxed` - Whether the enclosing record or inline-record wrapper is `[@@unboxed]`.
///
/// # Returns
/// `Ok(true)` if every field initializer is constructive (when unboxed) or guarded (when boxed).
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn are_record_fields_constructive(
    ast: &AstArena,
    arena: &TypeArena,
    expr_types: &BTreeMap<ExprId, TypeId>,
    fields: &[RecordExprField],
    rec_names: &BTreeSet<String>,
    unboxed: UnboxedFlag,
) -> OlangResult<bool> {
    let is_unboxed = unboxed == UnboxedFlag::Unboxed;
    for rf in fields {
        match rf.value {
            Some(ve) => {
                let ok = if is_unboxed {
                    is_constructive_rec_rhs(ast, arena, expr_types, ve, rec_names)?
                } else {
                    expr_guarded_under_ctor(ast, arena, expr_types, ve, rec_names)?
                };
                if !ok {
                    return Ok(false);
                }
            }
            None if is_unboxed
                && rf.field.module_path.is_none()
                && rec_names.contains(rf.field.name.as_str()) =>
            {
                return Ok(false);
            }
            None => {}
        }
    }
    Ok(true)
}

/// Checks that an expression appearing directly under a contractive constructor does not apply functions to `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `expr_types` - Inferred expression [`TypeId`]s.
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
    arena: &TypeArena,
    expr_types: &BTreeMap<ExprId, TypeId>,
    expr_id: ExprId,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    if matches!(
        ast.get(expr_id)?.kind,
        Expr::Ident(_) | Expr::Constant(_) | Expr::Function(_) | Expr::Lazy(_)
    ) {
        return Ok(true);
    }
    is_constructive_rec_rhs(ast, arena, expr_types, expr_id, rec_names)
}

/// Checks whether `expr_id` references any identifier in `rec_names` (respecting local shadowing).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - Root [`ExprId`].
/// * `rec_names` - Recursive binding names.
///
/// # Returns
/// `Ok(true)` if any unshadowed recursive name is mentioned.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn expr_mentions_rec(
    ast: &AstArena,
    expr_id: ExprId,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    if rec_names.is_empty() {
        return Ok(false);
    }
    match &ast.get(expr_id)?.kind {
        Expr::Ident(qv) => {
            Ok(qv.module_path.is_none() && rec_names.contains(&value_name_key(&qv.name)))
        }
        Expr::Constant(_) | Expr::NewInstance(_) | Expr::Extension { .. } => Ok(false),
        Expr::PackModule { expr, .. } => mod_expr_mentions_rec(ast, *expr, rec_names),
        Expr::ImmediateObject(obody) => object_body_mentions_rec(ast, obody, rec_names),
        Expr::LetLocalItem { item, body } => Ok(local_item_mentions_rec(ast, item, rec_names)?
            || expr_mentions_rec(ast, *body, rec_names)?),
        Expr::Apply { func, args } => Ok(expr_mentions_rec(ast, *func, rec_names)?
            || any_expr_mentions_rec(ast, args.iter().map(|a| a.expr), rec_names)?),
        Expr::Sequence { first, second }
        | Expr::SetField {
            base: first,
            value: second,
            ..
        }
        | Expr::While {
            cond: first,
            body: second,
        } => Ok(expr_mentions_rec(ast, *first, rec_names)?
            || expr_mentions_rec(ast, *second, rec_names)?),
        Expr::IfThenElse {
            cond,
            then_br,
            else_br,
        } => Ok(expr_mentions_rec(ast, *cond, rec_names)?
            || expr_mentions_rec(ast, *then_br, rec_names)?
            || match *else_br {
                Some(e) => expr_mentions_rec(ast, e, rec_names)?,
                None => false,
            }),
        Expr::Let {
            rec_flag,
            bindings,
            body,
        } => expr_mentions_rec_in_let(ast, *rec_flag, bindings, *body, rec_names),
        Expr::LetOp {
            first, ands, body, ..
        } => expr_mentions_rec_in_let_op(ast, first, ands, *body, rec_names),
        Expr::Match { scrutinee, arms }
        | Expr::Try {
            body: scrutinee,
            arms,
        } => Ok(expr_mentions_rec(ast, *scrutinee, rec_names)?
            || expr_mentions_rec_in_arms(ast, arms, rec_names)?),
        Expr::Function(FunctionExpr::Fun { params, body, .. }) => {
            expr_mentions_rec_in_fun(ast, params, *body, rec_names)
        }
        Expr::Function(FunctionExpr::Cases(arms)) => {
            expr_mentions_rec_in_arms(ast, arms, rec_names)
        }
        Expr::Tuple(items) => any_expr_mentions_rec(ast, items.iter().map(|(_, e)| *e), rec_names),
        Expr::Array { elems, .. } => any_expr_mentions_rec(ast, elems.iter().copied(), rec_names),
        Expr::CloneObject(updates) => {
            any_expr_mentions_rec(ast, updates.iter().map(|(_, e)| *e), rec_names)
        }
        Expr::Construct { ctor, arg } => {
            if let ConstructorHead::Cons(hd, tl) = ctor {
                Ok(expr_mentions_rec(ast, *hd, rec_names)?
                    || expr_mentions_rec(ast, *tl, rec_names)?)
            } else {
                arg.map_or(Ok(false), |a| expr_mentions_rec(ast, a, rec_names))
            }
        }
        Expr::PolyVariant { arg, .. } => {
            arg.map_or(Ok(false), |a| expr_mentions_rec(ast, a, rec_names))
        }
        Expr::Record { base, fields } => expr_mentions_rec_in_record(ast, *base, fields, rec_names),
        Expr::Field { base: e, .. }
        | Expr::AtomicLoc { base: e, .. }
        | Expr::Constraint { expr: e, .. }
        | Expr::Coerce { expr: e, .. }
        | Expr::SendMethod { recv: e, .. }
        | Expr::SetInstVar { value: e, .. }
        | Expr::Assert(e)
        | Expr::Lazy(e)
        | Expr::Attributed { expr: e, .. } => expr_mentions_rec(ast, *e, rec_names),
        Expr::Index {
            base,
            indices,
            assign,
            ..
        } => expr_mentions_rec_in_index(ast, *base, indices, *assign, rec_names),
        Expr::For {
            var,
            start,
            finish,
            body,
            ..
        } => expr_mentions_rec_in_for(ast, var.as_ref(), (*start, *finish, *body), rec_names),
    }
}

/// Checks whether a [`LocalDeclItem`] mentions any unshadowed identifier in `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `item` - [`LocalDeclItem`].
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if `item` mentions any name in `rec_names`.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
fn local_item_mentions_rec(
    ast: &AstArena,
    item: &LocalDeclItem,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    match item {
        LocalDeclItem::Module(mb) => mod_expr_mentions_rec(ast, mb.expr, rec_names),
        LocalDeclItem::Open { expr, .. } => mod_expr_mentions_rec(ast, *expr, rec_names),
        LocalDeclItem::Class(cdecls) => {
            for cd in cdecls {
                if class_decl_mentions_rec(ast, cd, rec_names)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        LocalDeclItem::Type { .. }
        | LocalDeclItem::ModuleType { .. }
        | LocalDeclItem::ClassType(_)
        | LocalDeclItem::Exception(_) => Ok(false),
    }
}

/// Checks whether a [`ModExprId`] mentions any unshadowed identifier in `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `me_id` - [`ModExprId`].
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if `me_id` mentions any unshadowed name in `rec_names`.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
fn mod_expr_mentions_rec(
    ast: &AstArena,
    me_id: ModExprId,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    match &ast.get(me_id)?.kind {
        ModExpr::Path(_) | ModExpr::Extension { .. } => Ok(false),
        ModExpr::Functor { body, .. } | ModExpr::Constraint { expr: body, .. } => {
            mod_expr_mentions_rec(ast, *body, rec_names)
        }
        ModExpr::Apply { functor, arg } => Ok(mod_expr_mentions_rec(ast, *functor, rec_names)?
            || match arg {
                Some(a) => mod_expr_mentions_rec(ast, *a, rec_names)?,
                None => false,
            }),
        ModExpr::Unpack { expr, .. } => expr_mentions_rec(ast, *expr, rec_names),
        ModExpr::Struct(items) => struct_items_mention_rec(ast, items, rec_names),
    }
}

/// Checks whether a structure item sequence mentions any unshadowed identifier in `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `items` - Slice of [`olang_types::compiler::StructItemId`]s.
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if any item mentions an unshadowed name in `rec_names`.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
fn struct_items_mention_rec(
    ast: &AstArena,
    items: &[olang_types::compiler::StructItemId],
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    let mut active = rec_names.clone();
    for &it in items {
        if active.is_empty() {
            return Ok(false);
        }
        match &ast.get(it)?.kind {
            StructItem::Eval(e) => {
                if expr_mentions_rec(ast, *e, &active)? {
                    return Ok(true);
                }
            }
            StructItem::Value {
                rec_flag, bindings, ..
            } => {
                let mut bound = BTreeSet::new();
                for b in bindings {
                    collect_pat_var_names(ast, b.pat, &mut bound)?;
                }
                if *rec_flag == RecFlag::Recursive {
                    for k in &bound {
                        active.remove(k);
                    }
                }
                for b in bindings {
                    let mut pvars = BTreeSet::new();
                    for p in &b.params {
                        if let FuncParam::Val { pat, .. } = p {
                            collect_pat_var_names(ast, *pat, &mut pvars)?;
                        }
                    }
                    let sub: BTreeSet<String> = active.difference(&pvars).cloned().collect();
                    if expr_mentions_rec(ast, b.expr, &sub)? {
                        return Ok(true);
                    }
                }
                if *rec_flag == RecFlag::NonRecursive {
                    for k in &bound {
                        active.remove(k);
                    }
                }
            }
            StructItem::Module(mb) => {
                if mod_expr_mentions_rec(ast, mb.expr, &active)? {
                    return Ok(true);
                }
            }
            StructItem::RecModule(rbs) => {
                for rb in rbs {
                    if mod_expr_mentions_rec(ast, rb.expr, &active)? {
                        return Ok(true);
                    }
                }
            }
            StructItem::Include(me) | StructItem::Open { expr: me, .. } => {
                if mod_expr_mentions_rec(ast, *me, &active)? {
                    return Ok(true);
                }
            }
            StructItem::Class(cdecls) => {
                for cd in cdecls {
                    if class_decl_mentions_rec(ast, cd, &active)? {
                        return Ok(true);
                    }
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
    Ok(false)
}

/// Checks whether a [`ClassDecl`] mentions any unshadowed identifier in `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `cd` - [`ClassDecl`].
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if `cd` mentions an unshadowed name in `rec_names`.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
fn class_decl_mentions_rec(
    ast: &AstArena,
    cd: &ClassDecl,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    let mut active = rec_names.clone();
    for p in &cd.term_params {
        if let FuncParam::Val { pat, default, .. } = p {
            if let Some(def_e) = default
                && expr_mentions_rec(ast, *def_e, &active)?
            {
                return Ok(true);
            }
            let mut pvars = BTreeSet::new();
            collect_pat_var_names(ast, *pat, &mut pvars)?;
            for k in pvars {
                active.remove(&k);
            }
        }
    }
    class_expr_mentions_rec(ast, cd.body, &active)
}

/// Checks whether a [`ClassExprId`] mentions any unshadowed identifier in `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `ce_id` - [`ClassExprId`].
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if `ce_id` mentions an unshadowed name in `rec_names`.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
fn class_expr_mentions_rec(
    ast: &AstArena,
    ce_id: ClassExprId,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    match &ast.get(ce_id)?.kind {
        ClassExpr::Path { .. } | ClassExpr::Extension { .. } => Ok(false),
        ClassExpr::Structure(obody) => object_body_mentions_rec(ast, obody, rec_names),
        ClassExpr::Constraint { class_expr, .. } => {
            class_expr_mentions_rec(ast, *class_expr, rec_names)
        }
        ClassExpr::Apply { class_expr, args } => {
            Ok(class_expr_mentions_rec(ast, *class_expr, rec_names)?
                || any_expr_mentions_rec(ast, args.iter().map(|a| a.expr), rec_names)?)
        }
        ClassExpr::Fun { param, body } => {
            let mut active = rec_names.clone();
            if let FuncParam::Val { pat, default, .. } = param {
                if let Some(def_e) = default
                    && expr_mentions_rec(ast, *def_e, &active)?
                {
                    return Ok(true);
                }
                let mut pvars = BTreeSet::new();
                collect_pat_var_names(ast, *pat, &mut pvars)?;
                for k in pvars {
                    active.remove(&k);
                }
            }
            class_expr_mentions_rec(ast, *body, &active)
        }
        ClassExpr::Let {
            rec_flag,
            bindings,
            body,
        } => {
            let mut shadowed = BTreeSet::new();
            for b in bindings {
                collect_pat_var_names(ast, b.pat, &mut shadowed)?;
            }
            let filtered: BTreeSet<String> = rec_names.difference(&shadowed).cloned().collect();
            let rhs_names = if *rec_flag == RecFlag::Recursive {
                &filtered
            } else {
                rec_names
            };
            for b in bindings {
                let mut pvars = BTreeSet::new();
                for p in &b.params {
                    if let FuncParam::Val { pat, .. } = p {
                        collect_pat_var_names(ast, *pat, &mut pvars)?;
                    }
                }
                let sub: BTreeSet<String> = rhs_names.difference(&pvars).cloned().collect();
                if expr_mentions_rec(ast, b.expr, &sub)? {
                    return Ok(true);
                }
            }
            class_expr_mentions_rec(ast, *body, &filtered)
        }
    }
}

/// Checks whether an immediate [`ObjectBody`] mentions any unshadowed identifier in `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `obody` - [`ObjectBody`].
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if any field or initializer mentions an unshadowed name in `rec_names`.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
fn object_body_mentions_rec(
    ast: &AstArena,
    obody: &ObjectBody,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    let mut active = rec_names.clone();
    if let Some(sp) = obody.self_pat {
        let mut svars = BTreeSet::new();
        collect_pat_var_names(ast, sp, &mut svars)?;
        for k in svars {
            active.remove(&k);
        }
    }
    for f in &obody.fields {
        if class_field_mentions_rec(ast, f, &active)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Checks whether a [`ClassField`] mentions any unshadowed identifier in `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `field` - [`ClassField`].
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if `field` mentions an unshadowed name in `rec_names`.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
fn class_field_mentions_rec(
    ast: &AstArena,
    field: &ClassField,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    match field {
        ClassField::Inherit { class_expr, .. } => {
            class_expr_mentions_rec(ast, *class_expr, rec_names)
        }
        ClassField::Val { init: Some(e), .. } | ClassField::Initializer(e) => {
            expr_mentions_rec(ast, *e, rec_names)
        }
        ClassField::Method {
            params,
            body: Some(e),
            ..
        } => expr_mentions_rec_in_fun(ast, params, *e, rec_names),
        ClassField::Attributed { field: sub, .. } => class_field_mentions_rec(ast, sub, rec_names),
        ClassField::Val { init: None, .. }
        | ClassField::Method { body: None, .. }
        | ClassField::Constraint(..)
        | ClassField::FloatingAttr(_)
        | ClassField::Extension { .. } => Ok(false),
    }
}

/// Returns `Ok(true)` if an indexing/slice assignment expression mentions any recursive binding.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `base` - Indexed container [`ExprId`].
/// * `indices` - Index operand [`ExprId`]s.
/// * `assign` - Optional RHS [`ExprId`].
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if any sub-expression mentions an unshadowed identifier in `rec_names`.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn expr_mentions_rec_in_index(
    ast: &AstArena,
    base: ExprId,
    indices: &[ExprId],
    assign: Option<ExprId>,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    Ok(expr_mentions_rec(ast, base, rec_names)?
        || any_expr_mentions_rec(ast, indices.iter().copied(), rec_names)?
        || match assign {
            Some(a) => expr_mentions_rec(ast, a, rec_names)?,
            None => false,
        })
}

/// Returns `Ok(true)` if any expression in `exprs` mentions an unshadowed identifier in `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `exprs` - Iterator of [`ExprId`]s.
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if any element mentions `rec_names`.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn any_expr_mentions_rec<I: IntoIterator<Item = ExprId>>(
    ast: &AstArena,
    exprs: I,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    for e in exprs {
        if expr_mentions_rec(ast, e, rec_names)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Checks `let` bindings and continuation body for references to `rec_names`, accounting for shadowing.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `rec_flag` - `Recursive` vs `NonRecursive`.
/// * `bindings` - [`LetBinding`] slice.
/// * `body` - Continuation [`ExprId`].
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if any unshadowed name in `rec_names` is mentioned.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn expr_mentions_rec_in_let(
    ast: &AstArena,
    rec_flag: RecFlag,
    bindings: &[LetBinding],
    body: ExprId,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    let mut shadowed = BTreeSet::new();
    for b in bindings {
        collect_pat_var_names(ast, b.pat, &mut shadowed)?;
    }
    let filtered: BTreeSet<String> = rec_names.difference(&shadowed).cloned().collect();
    let rhs_names = if rec_flag == RecFlag::Recursive {
        &filtered
    } else {
        rec_names
    };
    for b in bindings {
        let mut param_shadow = BTreeSet::new();
        for p in &b.params {
            if let FuncParam::Val { pat, .. } = p {
                collect_pat_var_names(ast, *pat, &mut param_shadow)?;
            }
        }
        let b_names: BTreeSet<String> = rhs_names.difference(&param_shadow).cloned().collect();
        if expr_mentions_rec(ast, b.expr, &b_names)? {
            return Ok(true);
        }
    }
    expr_mentions_rec(ast, body, &filtered)
}

/// Checks `match` / `function` / `try` arms for unshadowed references to `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arms` - [`MatchArm`] slice.
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if any unshadowed recursive name is mentioned.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn expr_mentions_rec_in_arms(
    ast: &AstArena,
    arms: &[MatchArm],
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    for arm in arms {
        let mut pat_vars = BTreeSet::new();
        collect_pat_var_names(ast, arm.pat, &mut pat_vars)?;
        let filtered: BTreeSet<String> = rec_names.difference(&pat_vars).cloned().collect();
        if let Some(g) = arm.guard
            && expr_mentions_rec(ast, g, &filtered)?
        {
            return Ok(true);
        }
        if let MatchRhs::Expr(rhs) = arm.rhs
            && expr_mentions_rec(ast, rhs, &filtered)?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Checks `fun params -> body` for unshadowed references to `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `params` - Function [`FuncParam`] slice.
/// * `body` - Body [`ExprId`].
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if any unshadowed recursive name is mentioned.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn expr_mentions_rec_in_fun(
    ast: &AstArena,
    params: &[FuncParam],
    body: ExprId,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    let mut shadowed = BTreeSet::new();
    for p in params {
        if let FuncParam::Val { pat, .. } = p {
            collect_pat_var_names(ast, *pat, &mut shadowed)?;
        }
    }
    let filtered: BTreeSet<String> = rec_names.difference(&shadowed).cloned().collect();
    expr_mentions_rec(ast, body, &filtered)
}

/// Checks `let* ... and+ ... in body` for unshadowed references to `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `first` - Leading [`LetOpBinding`].
/// * `ands` - Parallel `and+` bindings.
/// * `body` - Continuation [`ExprId`].
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if any unshadowed recursive name is mentioned.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn expr_mentions_rec_in_let_op(
    ast: &AstArena,
    first: &LetOpBinding,
    ands: &[(String, LetOpBinding)],
    body: ExprId,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    if expr_mentions_rec(ast, first.expr, rec_names)? {
        return Ok(true);
    }
    let mut shadowed = BTreeSet::new();
    collect_pat_var_names(ast, first.pat, &mut shadowed)?;
    for (_, ab) in ands {
        if expr_mentions_rec(ast, ab.expr, rec_names)? {
            return Ok(true);
        }
        collect_pat_var_names(ast, ab.pat, &mut shadowed)?;
    }
    let filtered: BTreeSet<String> = rec_names.difference(&shadowed).cloned().collect();
    expr_mentions_rec(ast, body, &filtered)
}

/// Checks `{ base with f = e; ... }` record literals (including punned fields) for references to `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `base` - Optional `with` base [`ExprId`].
/// * `fields` - [`RecordExprField`] slice.
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if any recursive name is mentioned.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn expr_mentions_rec_in_record(
    ast: &AstArena,
    base: Option<ExprId>,
    fields: &[RecordExprField],
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    if let Some(b) = base
        && expr_mentions_rec(ast, b, rec_names)?
    {
        return Ok(true);
    }
    for rf in fields {
        if let Some(ve) = rf.value {
            if expr_mentions_rec(ast, ve, rec_names)? {
                return Ok(true);
            }
        } else if rec_names.contains(rf.field.name.as_str()) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Checks `for var = start to finish do body done` for unshadowed references to `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `var` - Optional loop variable [`LowerIdent`].
/// * `bounds_body` - `(start, finish, body)` [`ExprId`] triple.
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if any unshadowed recursive name is mentioned.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn expr_mentions_rec_in_for(
    ast: &AstArena,
    var: Option<&LowerIdent>,
    bounds_body: (ExprId, ExprId, ExprId),
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    let (start, finish, body) = bounds_body;
    if expr_mentions_rec(ast, start, rec_names)? || expr_mentions_rec(ast, finish, rec_names)? {
        return Ok(true);
    }
    let mut filtered = rec_names.clone();
    if let Some(v) = var {
        filtered.remove(v.as_str());
    }
    expr_mentions_rec(ast, body, &filtered)
}

/// Records top-level unguarded constructor patterns into `covered_top_ctors` for `.` refutation checking.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_kind` - Arm [`Pattern`] kind.
/// * `covered_top_ctors` - Destination covered constructor set.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn record_covered_arm_ctor(
    ast: &AstArena,
    pat_kind: &Pattern,
    covered_top_ctors: &mut BTreeSet<String>,
) -> OlangResult<()> {
    if let Pattern::Construct {
        ctor: ConstructorHead::Named(qc),
        ..
    } = pat_kind
    {
        covered_top_ctors.insert(qc.name.as_str().to_owned());
    } else if let Pattern::Tuple { items, .. } = pat_kind {
        let mut names = Vec::with_capacity(items.len());
        for (_, sub_p) in items {
            if let Pattern::Construct {
                ctor: ConstructorHead::Named(qc),
                ..
            } = &ast.get(*sub_p)?.kind
            {
                names.push(qc.name.as_str().to_owned());
            }
        }
        if names.len() == items.len() {
            covered_top_ctors.insert(names.join(","));
        }
    }
    Ok(())
}

/// Ensures simultaneous `let b1 and b2` bindings do not bind the same variable twice.
///
/// # Arguments
/// * `seen` - Set of variable names already bound in this `let ... and ...` group.
/// * `name` - Candidate variable name.
/// * `source_map` - [`SourceMap`].
/// * `span` - Binding [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError::PatternCheck`] if `name` was already bound in `seen`.
fn ensure_unique_group_var(
    seen: &mut BTreeSet<String>,
    name: &str,
    source_map: &SourceMap,
    span: SourceSpan,
) -> OlangResult<()> {
    if !seen.insert(name.to_owned()) {
        let loc = source_map.resolve_offset(span.start());
        return Err(OlangError::PatternCheck {
            file: loc.file,
            line: loc.line.get(),
            column: loc.column.get(),
            reason: format!("variable '{name}' is bound several times in this 'let' group"),
        });
    }
    Ok(())
}

/// Extracts a string literal from an [`AttrPayload::Expr`] or single-eval [`AttrPayload::Structure`].
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `payload` - [`AttrPayload`].
///
/// # Returns
/// `Some(string)` when `payload` holds a string or raw-string constant, else `None`.
#[must_use]
pub fn extract_attr_string_payload(ast: &AstArena, payload: &AttrPayload) -> Option<String> {
    let eid = extract_single_payload_expr(ast, payload)?;
    extract_expr_string_const(ast, eid)
}

/// Extracts the inner [`ExprId`] from [`AttrPayload::Expr`] or a single-item [`AttrPayload::Structure`].
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `payload` - [`AttrPayload`].
///
/// # Returns
/// `Some(ExprId)` if `payload` wraps one expression, else `None`.
fn extract_single_payload_expr(ast: &AstArena, payload: &AttrPayload) -> Option<ExprId> {
    match payload {
        AttrPayload::Expr(eid) => Some(*eid),
        AttrPayload::Structure(items) => {
            if let [single] = items.as_slice()
                && let StructItem::Eval(eid) = ast.get(*single).ok()?.kind
            {
                Some(eid)
            } else {
                None
            }
        }
        AttrPayload::Empty
        | AttrPayload::Signature(_)
        | AttrPayload::Type(_)
        | AttrPayload::Pattern { .. } => None,
    }
}

/// Extracts a string constant from `eid` if it is a string or raw-string literal.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `eid` - Candidate [`ExprId`].
///
/// # Returns
/// `Some(String)` if `eid` is a string constant.
fn extract_expr_string_const(ast: &AstArena, eid: ExprId) -> Option<String> {
    if let Expr::Constant(c) = &ast.get(eid).ok()?.kind {
        match c {
            Constant::String(bytes) => Some(String::from_utf8_lossy(bytes).into_owned()),
            Constant::RawString { body, .. } => Some(body.clone()),
            Constant::Int(..)
            | Constant::Float(_)
            | Constant::Char(_)
            | Constant::Bool(_)
            | Constant::Unit => None,
        }
    } else {
        None
    }
}

/// Extracts `(alert_category, message)` from `[@@alert unsafe "msg"]` or `[@@alert unsafe]`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `payload` - [`AttrPayload`].
///
/// # Returns
/// `Some((category, message))` if `payload` encodes an alert identifier and optional string message.
fn extract_alert_attr_payload(ast: &AstArena, payload: &AttrPayload) -> Option<(String, String)> {
    let eid = extract_single_payload_expr(ast, payload)?;
    match &ast.get(eid).ok()?.kind {
        Expr::Ident(qv) => qv
            .module_path
            .is_none()
            .then(|| (value_name_key(&qv.name), String::new())),
        Expr::Apply { func, args } => {
            if let Expr::Ident(qv) = &ast.get(*func).ok()?.kind
                && qv.module_path.is_none()
            {
                let msg = args
                    .first()
                    .and_then(|ca| extract_expr_string_const(ast, ca.expr))
                    .unwrap_or_default();
                Some((value_name_key(&qv.name), msg))
            } else {
                None
            }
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
        | Expr::Attributed { .. } => None,
    }
}

/// Evaluates `[@tailcall]`, `[@tailcall true]`, or `[@tailcall false]` payload expectation.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `payload` - [`AttrPayload`].
///
/// # Returns
/// `false` iff `payload` explicitly passes boolean `false`; `true` otherwise.
fn extract_tailcall_bool_payload(ast: &AstArena, payload: &AttrPayload) -> bool {
    !extract_single_payload_expr(ast, payload)
        .and_then(|eid| ast.get(eid).ok())
        .is_some_and(|node| matches!(node.kind, Expr::Constant(Constant::Bool(BoolLit::False))))
}

/// Collects all [`Attribute`]s attached along the root spine of `pat_id` (`AstNode::attrs` + `Pattern::Attributed`).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Inspected [`PatId`].
///
/// # Returns
/// Flattened [`Attribute`] list.
///
/// # Errors
/// Returns [`OlangError`] on invalid [`PatId`] handles.
fn collect_pattern_attrs(ast: &AstArena, pat_id: PatId) -> OlangResult<Vec<Attribute>> {
    let node = ast.get(pat_id)?;
    let mut out = node.attrs.clone();
    match &node.kind {
        Pattern::Attributed { pat, attrs } => {
            out.extend(attrs.iter().cloned());
            out.extend(collect_pattern_attrs(ast, *pat)?);
        }
        Pattern::Constraint { pat, .. } => {
            out.extend(collect_pattern_attrs(ast, *pat)?);
        }
        Pattern::Any
        | Pattern::Var(_)
        | Pattern::Alias { .. }
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::Tuple { .. }
        | Pattern::Construct { .. }
        | Pattern::PolyVariant { .. }
        | Pattern::Record { .. }
        | Pattern::Array { .. }
        | Pattern::Or { .. }
        | Pattern::TypeDispatch(_)
        | Pattern::Lazy(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Exception(_)
        | Pattern::Effect { .. }
        | Pattern::Open { .. }
        | Pattern::Extension { .. } => {}
    }
    Ok(out)
}

/// Checks whether a function body `body_id` syntactically supplies a subsequent positional parameter (`fun x -> ...` or `function ...`).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `body_id` - Function body [`ExprId`].
///
/// # Returns
/// `Ok(true)` if `body_id` immediately abstracts a positional argument.
///
/// # Errors
/// Returns [`OlangError`] on invalid [`ExprId`] handles.
fn body_supplies_positional_param(ast: &AstArena, body_id: ExprId) -> OlangResult<bool> {
    let node = ast.get(body_id)?;
    match &node.kind {
        Expr::Function(FunctionExpr::Cases(_)) => Ok(true),
        Expr::Function(FunctionExpr::Fun { params, body, .. }) => {
            if params.iter().any(|p| {
                matches!(
                    p,
                    FuncParam::Val {
                        label: ParamLabel::Nolabel,
                        ..
                    } | FuncParam::Module { .. }
                )
            }) {
                return Ok(true);
            }
            body_supplies_positional_param(ast, *body)
        }
        Expr::Attributed { expr, .. } | Expr::Constraint { expr, .. } => {
            body_supplies_positional_param(ast, *expr)
        }
        Expr::Ident(_)
        | Expr::Constant(_)
        | Expr::Let { .. }
        | Expr::LetOp { .. }
        | Expr::LetLocalItem { .. }
        | Expr::Apply { .. }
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
        | Expr::Coerce { .. }
        | Expr::SendMethod { .. }
        | Expr::NewInstance(_)
        | Expr::SetInstVar { .. }
        | Expr::CloneObject(_)
        | Expr::ImmediateObject(_)
        | Expr::PackModule { .. }
        | Expr::Assert(_)
        | Expr::Lazy(_)
        | Expr::Extension { .. } => Ok(false),
    }
}

/// Computes the arrow arity of a diverging polymorphic [`TypeScheme`] (e.g. `raise : exn -> 'a` -> `Some(1)`),
/// returning `Some(arity)` iff the return type is a quantified variable `'r` absent from all parameter domains.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `scheme` - Candidate [`TypeScheme`].
///
/// # Returns
/// `Ok(Some(arity))` for diverging schemes (`arity >= 1`), else `Ok(None)`.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn diverging_scheme_arity(arena: &TypeArena, scheme: &TypeScheme) -> OlangResult<Option<usize>> {
    if scheme.vars.is_empty() {
        return Ok(None);
    }
    let mut domains = Vec::new();
    let mut cursor = scheme.body;
    loop {
        let root = arena.peel_head_type(cursor);
        match arena.get(root)? {
            Ty::Arrow {
                domain, codomain, ..
            } => {
                domains.push(*domain);
                cursor = *codomain;
            }
            Ty::Var(ret_v) => {
                if !domains.is_empty() && scheme.vars.contains(ret_v) {
                    let mut dom_vars = BTreeSet::new();
                    for d in domains.iter().copied() {
                        collect_free_type_vars(arena, d, &mut dom_vars, &mut BTreeSet::new())?;
                    }
                    if !dom_vars.contains(ret_v) {
                        return Ok(Some(domains.len()));
                    }
                }
                return Ok(None);
            }
            Ty::Prim(_)
            | Ty::Tuple(_)
            | Ty::ModArrow { .. }
            | Ty::Constr { .. }
            | Ty::Skolem(_)
            | Ty::Poly(_)
            | Ty::PolyVariant(_)
            | Ty::Object(_)
            | Ty::Package { .. } => return Ok(None),
        }
    }
}

/// Collects all [`TypeVarId`]s reachable inside `ty`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty` - Root [`TypeId`].
/// * `out` - Destination [`TypeVarId`] set.
/// * `visited` - Cycle guard set.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn collect_free_type_vars(
    arena: &TypeArena,
    ty: TypeId,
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
            for (_, s) in items {
                collect_free_type_vars(arena, s, out, visited)?;
            }
        }
        Ty::Arrow {
            domain, codomain, ..
        } => {
            collect_free_type_vars(arena, domain, out, visited)?;
            collect_free_type_vars(arena, codomain, out, visited)?;
        }
        Ty::ModArrow { codomain, .. } => {
            collect_free_type_vars(arena, codomain, out, visited)?;
        }
        Ty::Constr { args, .. } => {
            for a in args {
                collect_free_type_vars(arena, a, out, visited)?;
            }
        }
        Ty::Poly(sc) => collect_free_type_vars(arena, sc.body, out, visited)?,
        Ty::PolyVariant(rid) => {
            for spec in arena.repr_poly_row(rid)?.1.tags.values() {
                match spec {
                    PolyTagSpec::Nullary => {}
                    PolyTagSpec::Single(p) => collect_free_type_vars(arena, *p, out, visited)?,
                    PolyTagSpec::Conjunctive { payloads, .. } => {
                        for p in payloads {
                            collect_free_type_vars(arena, *p, out, visited)?;
                        }
                    }
                }
            }
        }
        Ty::Object(oid) => {
            for entry in arena.repr_obj_row(oid)?.1.methods.values() {
                collect_free_type_vars(arena, entry.ty, out, visited)?;
            }
        }
        Ty::Package { constraints, .. } => {
            for (_, ct) in constraints {
                collect_free_type_vars(arena, ct, out, visited)?;
            }
        }
    }
    Ok(())
}

/// Extracted parameter slots and final return type of a pure all-labeled function spine.
struct PureLabeledSpine {
    /// Ordered `(label_name, domain_ty)` parameter slots along the labeled arrow spine.
    slots: Vec<(String, TypeId)>,
    /// Terminal concrete non-arrow return [`TypeId`].
    ret_ty: TypeId,
}

/// Checks if `fn_ty` is a pure all-labeled function spine eligible for `W6` (`labels-omitted`).
///
/// Matches `~l1:t1 -> ... -> ~lk:tk -> ret` where `k == arg_count >= 1`, zero positional
/// parameters exist, and `ret` is a concrete non-arrow/non-var type.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `fn_ty` - Callee [`TypeId`].
/// * `arg_count` - Number of positional arguments at the call site.
///
/// # Returns
/// `Ok(Some(PureLabeledSpine))` when `fn_ty` is a pure labeled spine of length `arg_count`.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn extract_pure_labeled_total_spine(
    arena: &TypeArena,
    fn_ty: TypeId,
    arg_count: usize,
) -> OlangResult<Option<PureLabeledSpine>> {
    let mut slots = Vec::with_capacity(arg_count);
    let mut cursor = fn_ty;
    loop {
        let root = arena.peel_head_type(cursor);
        match arena.get(root)? {
            Ty::Arrow {
                label: ParamLabel::Labeled(lbl),
                domain,
                codomain,
            } => {
                slots.push((lbl.as_str().to_owned(), *domain));
                cursor = *codomain;
            }
            Ty::Arrow {
                label: ParamLabel::Optional(_),
                codomain,
                ..
            } => {
                cursor = *codomain;
            }
            Ty::Arrow {
                label: ParamLabel::Nolabel,
                ..
            }
            | Ty::ModArrow { .. }
            | Ty::Var(_) => return Ok(None),
            Ty::Prim(_)
            | Ty::Tuple(_)
            | Ty::Constr { .. }
            | Ty::Skolem(_)
            | Ty::Poly(_)
            | Ty::PolyVariant(_)
            | Ty::Object(_)
            | Ty::Package { .. } => {
                if slots.len() == arg_count {
                    return Ok(Some(PureLabeledSpine {
                        slots,
                        ret_ty: root,
                    }));
                }
                return Ok(None);
            }
        }
    }
}

/// Checks whether `expr_id` contains at least one variant/list constructor application with an
/// application sub-argument (for `W71` `unused-tmc-attribute`).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - Inspected [`ExprId`].
///
/// # Returns
/// `Ok(true)` if a constructor wrapping a call exists inside `expr_id`.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
fn expr_has_tmc_constructor_call(ast: &AstArena, expr_id: ExprId) -> OlangResult<bool> {
    match &ast.get(expr_id)?.kind {
        Expr::Construct { ctor, arg } => match ctor {
            ConstructorHead::Cons(hd, tl) => {
                Ok(expr_contains_apply(ast, *hd)? || expr_contains_apply(ast, *tl)?)
            }
            ConstructorHead::Named(_) => {
                if let Some(a) = arg {
                    Ok(expr_contains_apply(ast, *a)?)
                } else {
                    Ok(false)
                }
            }
            ConstructorHead::Nil => Ok(false),
        },
        Expr::Function(FunctionExpr::Fun { body, .. })
        | Expr::Let { body, .. }
        | Expr::LetOp { body, .. }
        | Expr::LetLocalItem { body, .. }
        | Expr::Sequence { second: body, .. }
        | Expr::Constraint { expr: body, .. }
        | Expr::Attributed { expr: body, .. } => expr_has_tmc_constructor_call(ast, *body),
        Expr::Function(FunctionExpr::Cases(arms)) | Expr::Match { arms, .. } => {
            for arm in arms {
                if let MatchRhs::Expr(rhs) = arm.rhs
                    && expr_has_tmc_constructor_call(ast, rhs)?
                {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Expr::IfThenElse {
            then_br, else_br, ..
        } => {
            if expr_has_tmc_constructor_call(ast, *then_br)? {
                return Ok(true);
            }
            if let Some(ebr) = else_br {
                return expr_has_tmc_constructor_call(ast, *ebr);
            }
            Ok(false)
        }
        Expr::Tuple(items) => {
            for (_, e) in items {
                if expr_contains_apply(ast, *e)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Expr::Record {
            base: None, fields, ..
        } => {
            for rf in fields {
                if let Some(ve) = rf.value
                    && expr_contains_apply(ast, ve)?
                {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Expr::Ident(_)
        | Expr::Constant(_)
        | Expr::Apply { .. }
        | Expr::Try { .. }
        | Expr::PolyVariant { .. }
        | Expr::Record { base: Some(_), .. }
        | Expr::Field { .. }
        | Expr::SetField { .. }
        | Expr::Index { .. }
        | Expr::AtomicLoc { .. }
        | Expr::Array { .. }
        | Expr::While { .. }
        | Expr::For { .. }
        | Expr::Coerce { .. }
        | Expr::SendMethod { .. }
        | Expr::NewInstance(_)
        | Expr::SetInstVar { .. }
        | Expr::CloneObject(_)
        | Expr::ImmediateObject(_)
        | Expr::PackModule { .. }
        | Expr::Assert(_)
        | Expr::Lazy(_)
        | Expr::Extension { .. } => Ok(false),
    }
}

/// Checks whether `expr_id` contains an `Expr::Apply` node (either directly or inside a tuple/record argument).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - Candidate [`ExprId`].
///
/// # Returns
/// `Ok(true)` if an `Apply` exists in `expr_id`.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
fn expr_contains_apply(ast: &AstArena, expr_id: ExprId) -> OlangResult<bool> {
    match &ast.get(expr_id)?.kind {
        Expr::Apply { .. } => Ok(true),
        Expr::Tuple(items) => {
            for (_, e) in items {
                if expr_contains_apply(ast, *e)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Expr::Record { fields, .. } => {
            for rf in fields {
                if let Some(ve) = rf.value
                    && expr_contains_apply(ast, ve)?
                {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Expr::Attributed { expr, .. }
        | Expr::Constraint { expr, .. }
        | Expr::Coerce { expr, .. }
        | Expr::Let { body: expr, .. }
        | Expr::Sequence { second: expr, .. } => expr_contains_apply(ast, *expr),
        Expr::Construct { ctor, arg } => match ctor {
            ConstructorHead::Cons(hd, tl) => {
                Ok(expr_contains_apply(ast, *hd)? || expr_contains_apply(ast, *tl)?)
            }
            ConstructorHead::Named(_) => arg.map_or(Ok(false), |a| expr_contains_apply(ast, a)),
            ConstructorHead::Nil => Ok(false),
        },
        Expr::IfThenElse {
            then_br, else_br, ..
        } => {
            if expr_contains_apply(ast, *then_br)? {
                Ok(true)
            } else {
                else_br.map_or(Ok(false), |eb| expr_contains_apply(ast, eb))
            }
        }
        Expr::Match { arms, .. } => {
            for arm in arms {
                if let MatchRhs::Expr(rhs) = arm.rhs
                    && expr_contains_apply(ast, rhs)?
                {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Expr::Ident(_)
        | Expr::Constant(_)
        | Expr::LetOp { .. }
        | Expr::LetLocalItem { .. }
        | Expr::Function(_)
        | Expr::Try { .. }
        | Expr::PolyVariant { .. }
        | Expr::Field { .. }
        | Expr::SetField { .. }
        | Expr::Index { .. }
        | Expr::AtomicLoc { .. }
        | Expr::Array { .. }
        | Expr::While { .. }
        | Expr::For { .. }
        | Expr::SendMethod { .. }
        | Expr::NewInstance(_)
        | Expr::SetInstVar { .. }
        | Expr::CloneObject(_)
        | Expr::ImmediateObject(_)
        | Expr::PackModule { .. }
        | Expr::Assert(_)
        | Expr::Lazy(_)
        | Expr::Extension { .. } => Ok(false),
    }
}

/// Collects pattern variables bound at different structural paths across `Pattern::Or` alternatives (`W57`).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Root [`PatId`].
///
/// # Returns
/// Sorted set of asymmetrically positioned or-pattern variable names.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
fn collect_asymmetric_or_vars(ast: &AstArena, pat_id: PatId) -> OlangResult<BTreeSet<String>> {
    let mut out = BTreeSet::new();
    collect_asymmetric_or_vars_inner(ast, pat_id, &mut out)?;
    Ok(out)
}

/// Recursive helper collecting asymmetric `Or` pattern variables into `out`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Current [`PatId`].
/// * `out` - Destination variable name set.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
fn collect_asymmetric_or_vars_inner(
    ast: &AstArena,
    pat_id: PatId,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &ast.get(pat_id)?.kind {
        Pattern::Or { left, right } => {
            let mut lpaths = BTreeMap::new();
            let mut rpaths = BTreeMap::new();
            collect_pat_var_paths(ast, *left, String::new(), &mut lpaths)?;
            collect_pat_var_paths(ast, *right, String::new(), &mut rpaths)?;
            for (v, lp) in &lpaths {
                if rpaths.get(v) != Some(lp) {
                    out.insert(v.clone());
                }
            }
            collect_asymmetric_or_vars_inner(ast, *left, out)?;
            collect_asymmetric_or_vars_inner(ast, *right, out)?;
        }
        Pattern::Tuple { items, .. } => {
            for (_, p) in items {
                collect_asymmetric_or_vars_inner(ast, *p, out)?;
            }
        }
        Pattern::Construct { ctor, arg, .. } => {
            if let ConstructorHead::Cons(hd, tl) = ctor {
                collect_asymmetric_or_vars_inner(ast, *hd, out)?;
                collect_asymmetric_or_vars_inner(ast, *tl, out)?;
            }
            if let Some(a) = arg {
                collect_asymmetric_or_vars_inner(ast, *a, out)?;
            }
        }
        Pattern::Record { fields, .. } => {
            for rf in fields {
                if let Some(p) = rf.pat {
                    collect_asymmetric_or_vars_inner(ast, p, out)?;
                }
            }
        }
        Pattern::Array { elems, .. } => {
            for p in elems {
                collect_asymmetric_or_vars_inner(ast, *p, out)?;
            }
        }
        Pattern::Alias { pat, .. }
        | Pattern::PolyVariant { arg: Some(pat), .. }
        | Pattern::Constraint { pat, .. }
        | Pattern::Lazy(pat)
        | Pattern::Exception(pat)
        | Pattern::Open { pat, .. }
        | Pattern::Attributed { pat, .. } => collect_asymmetric_or_vars_inner(ast, *pat, out)?,
        Pattern::Effect { eff_pat, cont_pat } => {
            collect_asymmetric_or_vars_inner(ast, *eff_pat, out)?;
            collect_asymmetric_or_vars_inner(ast, *cont_pat, out)?;
        }
        Pattern::Any
        | Pattern::Var(_)
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::PolyVariant { arg: None, .. }
        | Pattern::TypeDispatch(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Extension { .. } => {}
    }
    Ok(())
}

/// Records the structural access path of each variable bound in `pat_id` (`"tup0"`, `"ctor:Some"`, etc.).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Current [`PatId`].
/// * `prefix` - Structural path prefix.
/// * `paths` - Destination `var_name -> path` map.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
fn collect_pat_var_paths(
    ast: &AstArena,
    pat_id: PatId,
    prefix: String,
    paths: &mut BTreeMap<String, String>,
) -> OlangResult<()> {
    match &ast.get(pat_id)?.kind {
        Pattern::Var(vn) => {
            paths.insert(value_name_key(vn), prefix);
        }
        Pattern::Alias { pat, alias } => {
            paths.insert(alias.as_str().to_owned(), prefix.clone());
            collect_pat_var_paths(ast, *pat, prefix, paths)?;
        }
        Pattern::Tuple { items, .. } => {
            for (i, (_, p)) in items.iter().enumerate() {
                collect_pat_var_paths(ast, *p, format!("{prefix}.t{i}"), paths)?;
            }
        }
        Pattern::Construct { ctor, arg, .. } => match ctor {
            ConstructorHead::Nil => {}
            ConstructorHead::Cons(hd, tl) => {
                collect_pat_var_paths(ast, *hd, format!("{prefix}.hd"), paths)?;
                collect_pat_var_paths(ast, *tl, format!("{prefix}.tl"), paths)?;
            }
            ConstructorHead::Named(qc) => {
                if let Some(a) = arg {
                    collect_pat_var_paths(
                        ast,
                        *a,
                        format!("{prefix}.c:{}", qc.name.as_str()),
                        paths,
                    )?;
                }
            }
        },
        Pattern::PolyVariant {
            tag,
            arg: Some(sub),
        } => {
            collect_pat_var_paths(ast, *sub, format!("{prefix}.pv:{}", tag.as_str()), paths)?;
        }
        Pattern::Record { fields, .. } => {
            for rf in fields {
                let fp = format!("{prefix}.f:{}", rf.field.name.as_str());
                if let Some(sub) = rf.pat {
                    collect_pat_var_paths(ast, sub, fp, paths)?;
                } else {
                    paths.insert(rf.field.name.as_str().to_owned(), fp);
                }
            }
        }
        Pattern::Array { elems, .. } => {
            for (i, p) in elems.iter().enumerate() {
                collect_pat_var_paths(ast, *p, format!("{prefix}.a{i}"), paths)?;
            }
        }
        Pattern::Or { left, .. } => collect_pat_var_paths(ast, *left, prefix, paths)?,
        Pattern::Constraint { pat, .. }
        | Pattern::Attributed { pat, .. }
        | Pattern::Open { pat, .. } => collect_pat_var_paths(ast, *pat, prefix, paths)?,
        Pattern::Lazy(pat) => collect_pat_var_paths(ast, *pat, format!("{prefix}.lazy"), paths)?,
        Pattern::Any
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::PolyVariant { arg: None, .. }
        | Pattern::TypeDispatch(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Exception(_)
        | Pattern::Effect { .. }
        | Pattern::Extension { .. } => {}
    }
    Ok(())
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
fn validate_and_infer_type_decl_group(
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
fn deref_var_links_only(arena: &TypeArena, mut ty: TypeId) -> OlangResult<TypeId> {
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
fn alias_reaches_unguarded_stamp(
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
fn validate_unboxed_type_decl(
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
fn unboxed_chain_reaches_stamp(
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
fn infer_and_validate_group_variances(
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
fn compute_decl_param_polarities(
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
fn acc_ctor_polarities(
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
fn acc_payload_polarities(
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
fn acc_type_polarities(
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
fn acc_constr_arg_polarities(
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
fn acc_poly_row_polarities(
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
fn infer_and_validate_group_injectivities(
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
fn apply_and_validate_group_injectivities(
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
fn collect_injective_vars(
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
