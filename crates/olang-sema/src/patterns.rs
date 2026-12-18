// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Maranget pattern-matrix usefulness, exhaustiveness witness synthesis, and redundancy warnings.
//!
//! Analyzes `match` and `function` arms under OCaml 5.5.2 `-w +A` rules:
//! * Propagates GADT equations across correlated multi-column tuples, constructors, and inline
//!   records via [`TypeArena::snapshot`] / [`TypeArena::rollback`] specialization checkpoints.
//! * Verifies `| pat -> .` refutation arms after accounting for prior unguarded arms (`is_useful`).
//! * Splits character (`0..=255`) and integer (`i128`) intervals along matrix cut-points and
//!   normalizes decimal/hex/octal/binary/underscored integer literals numerically.
//! * Projects OCaml 5.4 reordered and open (`..`) labeled-tuple patterns onto canonical slot order.
//! * Emits `W8` (`PARTIAL_MATCH`), `W11` (`REDUNDANT_CASE`), `W12` (`REDUNDANT_SUBPATTERN`), and
//!   `W52` (`FRAGILE_LITERAL_PATTERN`).

use std::collections::{BTreeMap, BTreeSet};

use olang_error::{OlangError, OlangResult, warnings::OcamlWarningNumber};
use olang_syntax::{
    ast::{
        AstArena, AttrPayload, Attribute, BoolLit, ClosedFlag, Constant, ConstructorHead, Expr,
        MatchArm, MatchRhs, Pattern, PolyVariantKind, RecordPatField, StructItem,
    },
    lexer::IntSuffix,
};
use olang_types::{
    compiler::{LabelIdent, LowerIdent, PatId, SkolemId, TypeVarId, UpperIdent},
    span::SourceSpan,
};

use crate::{
    checker::TypeChecker,
    gadts::{
        are_types_jointly_inhabited, instantiate_and_unify_ctor_speculative, is_ctor_inhabited,
        resolve_non_private_aliases,
    },
    types::{CtorPayload, PolyTagSpec, PrimTy, SemTypeKind, Ty, TypeArena, TypeId, builtin_stamps},
};

/// Maximum recursion depth for Maranget usefulness and uncovered-witness synthesis.
const MAX_MARANGET_DEPTH: u8 = 64;

/// Ordered width/boxing tag mirroring [`IntSuffix`] for canonical integer token ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum IntSuffixKind {
    /// Unboxed 63-bit tagged `int` (no suffix).
    Int63,
    /// Boxed 32-bit `int32` (`l` suffix).
    Int32,
    /// Boxed 64-bit `int64` (`L` suffix).
    Int64,
    /// Boxed word-sized `nativeint` (`n` suffix).
    NativeInt,
}

impl IntSuffixKind {
    /// Converts a surface [`IntSuffix`] into an ordered `IntSuffixKind`.
    ///
    /// # Arguments
    /// * `suffix` - Surface [`IntSuffix`].
    ///
    /// # Returns
    /// Corresponding `IntSuffixKind`.
    const fn from_ast(suffix: IntSuffix) -> Self {
        match suffix {
            IntSuffix::Int63 => Self::Int63,
            IntSuffix::Int32 => Self::Int32,
            IntSuffix::Int64 => Self::Int64,
            IntSuffix::NativeInt => Self::NativeInt,
        }
    }

    /// Returns the OCaml literal suffix character slice (`""`, `"l"`, `"L"`, or `"n"`).
    ///
    /// # Returns
    /// Static suffix string.
    const fn suffix_str(self) -> &'static str {
        match self {
            Self::Int63 => "",
            Self::Int32 => "l",
            Self::Int64 => "L",
            Self::NativeInt => "n",
        }
    }
}

/// Simplified head constructor token used by the Maranget specialization matrix.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum HeadToken {
    /// Boolean literal (`false` or `true`).
    Bool(bool),
    /// Unit `()`.
    Unit,
    /// Named ADT / GADT constructor with positional sub-pattern arity.
    Variant {
        /// Constructor name.
        name: String,
        /// Flattened positional sub-pattern arity (`0` for nullary, `1` for unary/tuple-wrapped).
        arity: usize,
    },
    /// Empty list `[]`.
    Nil,
    /// Non-empty list `_ :: _`.
    Cons,
    /// Polymorphic variant backtick tag with arity (`0` or `1`).
    PolyTag {
        /// Tag name without `` ` ``.
        tag: String,
        /// `0` or `1`.
        arity: usize,
    },
    /// Tuple of fixed canonical `arity`.
    Tuple(usize),
    /// Nominal or inline record product constructor with canonical ordered field names.
    Record(Vec<String>),
    /// Array literal of fixed `len`.
    Array(usize),
    /// Inclusive 8-bit character interval (`lo <= hi`).
    CharRange {
        /// Inclusive lower byte bound.
        lo: u8,
        /// Inclusive upper byte bound.
        hi: u8,
    },
    /// Inclusive normalized integer interval (`lo <= hi`) tagged with OCaml width suffix.
    IntRange {
        /// Inclusive lower integer bound.
        lo: i128,
        /// Inclusive upper integer bound.
        hi: i128,
        /// Integer literal width suffix.
        suffix: IntSuffixKind,
    },
    /// Non-char, non-integer scalar literal (`string`, `float`, or huge unparseable integer).
    Scalar(String),
}

/// Normalized Maranget pattern tree with `|` or-patterns preserved and wrappers stripped.
#[derive(Clone, Debug)]
enum NormPat {
    /// Empty uninhabited pattern (e.g. inverted interval `'z'..'a'` or `10..0`).
    Empty,
    /// Wildcard `_` or variable `x`.
    Wildcard,
    /// Disjunctive `p1 | p2`.
    Or(Box<Self>, Box<Self>),
    /// Constructed head with `args.len() == head_arity`.
    Constructed(HeadToken, Vec<Self>),
}

/// Outcome of specializing column-0 type `head_ty` on constructor `tok`.
enum SpecializedColumn {
    /// Constructor `tok` conflicts with active GADT equations on `head_ty` and has `0` witnesses.
    Uninhabited,
    /// Constructor `tok` unifies with `head_ty`; sub-column types and active GADT equations are ready.
    Inhabited(Vec<TypeId>),
}

/// Runs Maranget usefulness (`W11` / `W12`), `W52` fragile-literal checks, refutation (`.`)
/// verification, and exhaustiveness (`W8`) checks over `arms`!
///
/// `exception` and OCaml 5.3 `effect` handler arms live in separate control-flow channels and are
/// excluded from the value pattern matrix, matching OCaml 5.5.2 semantics.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `scrutinee_ty` - Scrutinee [`TypeId`].
/// * `arms` - Surface [`MatchArm`] slice.
/// * `match_span` - Enclosing `match` / `function` [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError`] on reachable `.` refutation clauses, fatal-promoted warnings, or invalid handles.
pub fn analyze_match_arms(
    tc: &mut TypeChecker<'_>,
    scrutinee_ty: TypeId,
    arms: &[MatchArm],
    match_span: SourceSpan,
) -> OlangResult<()> {
    let mut prior_unguarded: Vec<Vec<NormPat>> = Vec::new();

    for arm in arms {
        check_fragile_literal_in_pat(tc, arm.pat, scrutinee_ty)?;

        if matches!(arm.rhs, MatchRhs::RefutationDot) {
            if arm.guard.is_some() {
                return Err(pattern_check_err(
                    tc,
                    arm.span,
                    "refutation clause '.' cannot carry a 'when' guard",
                ));
            }
            let norm = lower_norm_pat(tc, arm.pat, scrutinee_ty)?;
            if is_useful(
                tc.arena,
                &prior_unguarded,
                std::slice::from_ref(&norm),
                &[scrutinee_ty],
                0,
            )? {
                return Err(pattern_check_err(
                    tc,
                    arm.span,
                    "this refutation clause '.' is reachable by an inhabited value",
                ));
            }
            prior_unguarded.push(vec![norm]);
            continue;
        }

        let pat_kind = tc.ast.get(arm.pat)?.kind.clone();
        if matches!(pat_kind, Pattern::Exception(_) | Pattern::Effect { .. }) {
            continue;
        }

        let norm = lower_norm_pat(tc, arm.pat, scrutinee_ty)?;
        let arm_useful = is_useful(
            tc.arena,
            &prior_unguarded,
            std::slice::from_ref(&norm),
            &[scrutinee_ty],
            0,
        )?;
        if !arm_useful {
            emit_pat_scoped_warning(
                tc,
                arm.pat,
                arm.span,
                OcamlWarningNumber::REDUNDANT_CASE,
                "this match case is unused",
            )?;
        } else if pat_contains_or(tc.ast, arm.pat)? {
            let mut running_prior = prior_unguarded.clone();
            check_or_subpatterns(
                tc,
                arm.pat,
                scrutinee_ty,
                scrutinee_ty,
                &mut running_prior,
                &|hole| hole,
            )?;
        }

        if arm.guard.is_none() {
            prior_unguarded.push(vec![norm]);
        }
    }

    if let Some(witness) = find_uncovered_witness(tc.arena, &prior_unguarded, &[scrutinee_ty], 0)? {
        tc.emit_warning(
            match_span,
            OcamlWarningNumber::PARTIAL_MATCH,
            format!("this pattern-matching is not exhaustive (missing: {witness})"),
        )?;
    }
    Ok(())
}

/// Builds an [`OlangError::PatternCheck`] located at `span`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `span` - Offending [`SourceSpan`].
/// * `reason` - Diagnostic message.
///
/// # Returns
/// Populated [`OlangError::PatternCheck`].
fn pattern_check_err(tc: &TypeChecker<'_>, span: SourceSpan, reason: &str) -> OlangError {
    let loc = tc.source_map.resolve_offset(span.start());
    OlangError::PatternCheck {
        file: loc.file,
        line: loc.line.get(),
        column: loc.column.get(),
        reason: reason.to_owned(),
    }
}

/// Emits a warning at `span`, honoring any outer `[@warning "..."]` attributes wrapping `pat_id`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `pat_id` - Pattern handle inspected for outer `[@warning]` attributes.
/// * `span` - Diagnostic [`SourceSpan`].
/// * `code` - [`OcamlWarningNumber`].
/// * `msg` - Warning text.
///
/// # Errors
/// Returns [`OlangError`] if the warning is promoted to fatal error or an attribute spec is invalid.
fn emit_pat_scoped_warning(
    tc: &mut TypeChecker<'_>,
    pat_id: PatId,
    span: SourceSpan,
    code: OcamlWarningNumber,
    msg: &str,
) -> OlangResult<()> {
    let saved = tc.warning_filters;
    apply_outer_pat_warning_attrs(tc, pat_id)?;
    let res = tc.emit_warning(span, code, msg);
    tc.warning_filters = saved;
    res
}

/// Applies any outer `Pattern::Attributed` warning modifiers wrapping `pat_id` to `tc.warning_filters`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `pat_id` - Surface [`PatId`].
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles or malformed warning specifications.
fn apply_outer_pat_warning_attrs(tc: &mut TypeChecker<'_>, pat_id: PatId) -> OlangResult<()> {
    let node = tc.ast.get(pat_id)?.clone();
    if let Pattern::Attributed { pat, attrs } = &node.kind {
        apply_warning_attrs_slice(tc, attrs)?;
        apply_outer_pat_warning_attrs(tc, *pat)?;
    }
    Ok(())
}

/// Applies `[@warning "..."]` and `[@warnerror "..."]` attributes from `attrs` to `tc.warning_filters`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `attrs` - Slice of [`Attribute`]s.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if a warning specification string is malformed.
fn apply_warning_attrs_slice(tc: &mut TypeChecker<'_>, attrs: &[Attribute]) -> OlangResult<()> {
    for attr in attrs {
        let aname = attr.name.as_str();
        if matches!(aname, "warning" | "ocaml.warning" | "w") {
            if let Some(spec) = extract_warning_payload_str(tc.ast, &attr.payload) {
                tc.warning_filters.apply_warning_spec(&spec)?;
            }
        } else if matches!(
            aname,
            "warnerror" | "ocaml.warnerror" | "warn_error" | "ocaml.warn_error"
        ) && let Some(spec) = extract_warning_payload_str(tc.ast, &attr.payload)
        {
            tc.warning_filters.apply_warn_error_spec(&spec)?;
        }
    }
    Ok(())
}

/// Extracts a string literal from an [`AttrPayload`] (`Expr` or single-eval `Structure`).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `payload` - [`AttrPayload`] to inspect.
///
/// # Returns
/// `Some(string)` when `payload` carries a string literal, otherwise `None`.
fn extract_warning_payload_str(ast: &AstArena, payload: &AttrPayload) -> Option<String> {
    match payload {
        AttrPayload::Expr(eid) => extract_expr_string_lit(ast, *eid),
        AttrPayload::Structure(items) => {
            let first = items.first()?;
            if let StructItem::Eval(expr) = &ast.get(*first).ok()?.kind {
                extract_expr_string_lit(ast, *expr)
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

/// Extracts a UTF-8 string value if `expr_id` is an `Expr::Constant` string or raw string literal.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - Expression handle.
///
/// # Returns
/// `Some(text)` on string constants, else `None`.
fn extract_expr_string_lit(
    ast: &AstArena,
    expr_id: olang_types::compiler::ExprId,
) -> Option<String> {
    if let Expr::Constant(c) = &ast.get(expr_id).ok()?.kind {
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

/// Scans `pat_id` for Warning 52 (`FRAGILE_LITERAL_PATTERN`): matching a string literal inside an
/// `exn` constructor payload (such as `Invalid_argument "foo"` or `Failure "bar"`).
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `pat_id` - Surface [`PatId`].
/// * `col_ty` - Expected column [`TypeId`] of `pat_id`.
///
/// # Errors
/// Returns [`OlangError`] if `W52` is promoted to a fatal error or on invalid arena handles.
fn check_fragile_literal_in_pat(
    tc: &mut TypeChecker<'_>,
    pat_id: PatId,
    col_ty: TypeId,
) -> OlangResult<()> {
    let node = tc.ast.get(pat_id)?.clone();
    match &node.kind {
        Pattern::Any
        | Pattern::Var(_)
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::TypeDispatch(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Extension { .. } => Ok(()),
        Pattern::Exception(inner) => {
            let exn_ty = tc.arena.alloc(Ty::Prim(PrimTy::Exn));
            check_fragile_literal_in_pat(tc, *inner, exn_ty)
        }
        Pattern::Effect { eff_pat, cont_pat } => {
            let unit_ty = tc.arena.alloc(Ty::Prim(PrimTy::Unit));
            check_fragile_literal_in_pat(tc, *eff_pat, unit_ty)?;
            check_fragile_literal_in_pat(tc, *cont_pat, unit_ty)
        }
        Pattern::Alias { pat, .. }
        | Pattern::Constraint { pat, .. }
        | Pattern::Open { pat, .. } => check_fragile_literal_in_pat(tc, *pat, col_ty),
        Pattern::Attributed { pat, attrs } => {
            let saved = tc.warning_filters;
            apply_warning_attrs_slice(tc, attrs)?;
            let res = check_fragile_literal_in_pat(tc, *pat, col_ty);
            tc.warning_filters = saved;
            res
        }
        Pattern::Lazy(pat) => {
            let inner_ty = unwrap_first_constr_arg(tc.arena, col_ty)?;
            check_fragile_literal_in_pat(tc, *pat, inner_ty)
        }
        Pattern::Or { left, right } => {
            check_fragile_literal_in_pat(tc, *left, col_ty)?;
            check_fragile_literal_in_pat(tc, *right, col_ty)
        }
        Pattern::Tuple { items, closed } => check_fragile_in_tuple(tc, items, *closed, col_ty),
        Pattern::Array { elems, .. } => {
            let elem_ty = unwrap_first_constr_arg(tc.arena, col_ty)?;
            for &ep in elems {
                check_fragile_literal_in_pat(tc, ep, elem_ty)?;
            }
            Ok(())
        }
        Pattern::Record { fields, .. } => {
            let fmap = extract_record_field_map(tc.arena, col_ty)?;
            for rf in fields {
                if let Some(sp) = rf.pat {
                    let fty = fmap.get(rf.field.name.as_str()).copied().unwrap_or(col_ty);
                    check_fragile_literal_in_pat(tc, sp, fty)?;
                }
            }
            Ok(())
        }
        Pattern::PolyVariant { tag, arg } => {
            if let Some(a) = arg {
                let tok = HeadToken::PolyTag {
                    tag: tag.as_str().to_owned(),
                    arity: 1,
                };
                let sty = preview_first_sub_ty(tc.arena, col_ty, &tok)?;
                check_fragile_literal_in_pat(tc, *a, sty)?;
            }
            Ok(())
        }
        Pattern::Construct { ctor, arg, .. } => check_fragile_in_construct(tc, ctor, *arg, col_ty),
    }
}

/// Checks `W52` inside a [`Pattern::Tuple`] after projecting onto canonical tuple slots if known.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `items` - Surface tuple pattern components.
/// * `closed` - [`ClosedFlag`].
/// * `col_ty` - Tuple column [`TypeId`].
///
/// # Errors
/// Returns [`OlangError`] on fatal-promoted `W52` or invalid arena handles.
fn check_fragile_in_tuple(
    tc: &mut TypeChecker<'_>,
    items: &[(Option<LabelIdent>, PatId)],
    closed: ClosedFlag,
    col_ty: TypeId,
) -> OlangResult<()> {
    let root = resolve_non_private_aliases(tc.arena, col_ty)?;
    if let Ty::Tuple(slots) = tc.arena.get(root)?.clone()
        && let Some(projected) = project_tuple_pat_items(items, closed, &slots)
    {
        for ((_, sty), pat_opt) in slots.into_iter().zip(projected) {
            if let Some(sub_p) = pat_opt {
                check_fragile_literal_in_pat(tc, sub_p, sty)?;
            }
        }
        return Ok(());
    }
    for (_, sub_p) in items {
        check_fragile_literal_in_pat(tc, *sub_p, col_ty)?;
    }
    Ok(())
}

/// Checks `W52` inside a [`Pattern::Construct`], emitting `FRAGILE_LITERAL_PATTERN` when a string
/// constant is matched inside an `exn` constructor argument!
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `ctor` - [`ConstructorHead<PatId>`].
/// * `arg` - Optional payload [`PatId`].
/// * `col_ty` - Scrutinee column [`TypeId`].
///
/// # Errors
/// Returns [`OlangError`] on fatal-promoted `W52` or invalid arena handles.
fn check_fragile_in_construct(
    tc: &mut TypeChecker<'_>,
    ctor: &ConstructorHead<PatId>,
    arg: Option<PatId>,
    col_ty: TypeId,
) -> OlangResult<()> {
    match ctor {
        ConstructorHead::Nil => Ok(()),
        ConstructorHead::Cons(hd, tl) => {
            let elem_ty = unwrap_first_constr_arg(tc.arena, col_ty)?;
            check_fragile_literal_in_pat(tc, *hd, elem_ty)?;
            check_fragile_literal_in_pat(tc, *tl, col_ty)
        }
        ConstructorHead::Named(qc) => {
            let Some(arg_pat) = arg else {
                return Ok(());
            };
            if is_exn_column_or_ctor(tc, qc, col_ty)? {
                emit_w52_on_exn_payload_strings(tc, arg_pat)?;
            }
            let tok = HeadToken::Variant {
                name: qc.name.as_str().to_owned(),
                arity: 1,
            };
            let sty = preview_first_sub_ty(tc.arena, col_ty, &tok)?;
            if !is_exn_type(tc.arena, col_ty)? {
                check_fragile_literal_in_pat(tc, arg_pat, sty)?;
            }
            Ok(())
        }
    }
}

/// Reports whether `col_ty` resolves to `exn` or `qc` resolves to an `exn` constructor in `tc.env`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `qc` - Constructor path.
/// * `col_ty` - Column [`TypeId`].
///
/// # Returns
/// `Ok(true)` if the matched constructor belongs to `exn`.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn is_exn_column_or_ctor(
    tc: &mut TypeChecker<'_>,
    qc: &olang_syntax::ast::QualIdent<UpperIdent>,
    col_ty: TypeId,
) -> OlangResult<bool> {
    if is_exn_type(tc.arena, col_ty)? {
        return Ok(true);
    }
    let root = resolve_non_private_aliases(tc.arena, col_ty)?;
    if matches!(tc.arena.get(root)?, Ty::Var(_)) {
        let zspan = SourceSpan::from_ordered(olang_types::span::ByteOffset::new(0), 0);
        if let Ok(cinfo) = tc.env.resolve_ctor_with_expected(
            tc.arena,
            qc,
            Some(PrimTy::Exn.builtin_stamp()),
            tc.source_map,
            zspan,
            tc.symbols,
        ) && cinfo.owner_stamp == PrimTy::Exn.builtin_stamp()
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Reports whether `ty` resolves to `PrimTy::Exn`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Candidate [`TypeId`].
///
/// # Returns
/// `Ok(true)` if `ty` is `exn`.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn is_exn_type(arena: &mut TypeArena, ty: TypeId) -> OlangResult<bool> {
    let root = resolve_non_private_aliases(arena, ty)?;
    Ok(match arena.get(root)? {
        Ty::Prim(PrimTy::Exn) => true,
        Ty::Constr { stamp, .. } => *stamp == PrimTy::Exn.builtin_stamp(),
        Ty::Var(_)
        | Ty::Prim(
            PrimTy::Unit
            | PrimTy::Bool
            | PrimTy::Char
            | PrimTy::Int
            | PrimTy::Int32
            | PrimTy::Int64
            | PrimTy::Nativeint
            | PrimTy::Float
            | PrimTy::String
            | PrimTy::Bytes,
        )
        | Ty::Tuple(_)
        | Ty::Arrow { .. }
        | Ty::ModArrow { .. }
        | Ty::Skolem(_)
        | Ty::Poly(_)
        | Ty::PolyVariant(_)
        | Ty::Object(_)
        | Ty::Package { .. } => false,
    })
}

/// Walks an `exn` constructor's payload pattern and emits `W52` (`FRAGILE_LITERAL_PATTERN`) on any
/// directly matched string constant (`Invalid_argument "foo"`, `Failure "bar"`, etc.).
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `pat_id` - Payload [`PatId`] of an `exn` constructor.
///
/// # Errors
/// Returns [`OlangError`] on fatal-promoted `W52` or invalid arena handles.
fn emit_w52_on_exn_payload_strings(tc: &mut TypeChecker<'_>, pat_id: PatId) -> OlangResult<()> {
    let node = tc.ast.get(pat_id)?.clone();
    match &node.kind {
        Pattern::Constant(Constant::String(_) | Constant::RawString { .. }) => tc.emit_warning(
            node.span,
            OcamlWarningNumber::FRAGILE_LITERAL_PATTERN,
            "Code should not depend on the actual values of this constructor's arguments",
        ),
        Pattern::Constant(
            Constant::Int(..)
            | Constant::Float(_)
            | Constant::Char(_)
            | Constant::Bool(_)
            | Constant::Unit,
        )
        | Pattern::Any
        | Pattern::Var(_)
        | Pattern::Interval { .. }
        | Pattern::TypeDispatch(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Exception(_)
        | Pattern::Effect { .. }
        | Pattern::Extension { .. } => Ok(()),
        Pattern::Alias { pat, .. }
        | Pattern::Constraint { pat, .. }
        | Pattern::Open { pat, .. }
        | Pattern::Lazy(pat) => emit_w52_on_exn_payload_strings(tc, *pat),
        Pattern::Attributed { pat, attrs } => {
            let saved = tc.warning_filters;
            apply_warning_attrs_slice(tc, attrs)?;
            let res = emit_w52_on_exn_payload_strings(tc, *pat);
            tc.warning_filters = saved;
            res
        }
        Pattern::Or { left, right } => {
            emit_w52_on_exn_payload_strings(tc, *left)?;
            emit_w52_on_exn_payload_strings(tc, *right)
        }
        Pattern::Tuple { items, .. } => {
            for (_, sp) in items {
                emit_w52_on_exn_payload_strings(tc, *sp)?;
            }
            Ok(())
        }
        Pattern::Record { fields, .. } => {
            for rf in fields {
                if let Some(sp) = rf.pat {
                    emit_w52_on_exn_payload_strings(tc, sp)?;
                }
            }
            Ok(())
        }
        Pattern::Array { elems, .. } => {
            for &ep in elems {
                emit_w52_on_exn_payload_strings(tc, ep)?;
            }
            Ok(())
        }
        Pattern::PolyVariant { arg, .. } => {
            if let Some(a) = arg {
                emit_w52_on_exn_payload_strings(tc, *a)?;
            }
            Ok(())
        }
        Pattern::Construct { ctor, arg, .. } => {
            if let ConstructorHead::Cons(hd, tl) = ctor {
                emit_w52_on_exn_payload_strings(tc, *hd)?;
                emit_w52_on_exn_payload_strings(tc, *tl)?;
            } else if let Some(a) = arg {
                let unit_ty = tc.arena.alloc(Ty::Prim(PrimTy::Unit));
                check_fragile_literal_in_pat(tc, *a, unit_ty)?;
            }
            Ok(())
        }
    }
}

/// Fast AST scan testing whether `pat_id` contains at least one [`Pattern::Or`] node.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Pattern handle to inspect.
///
/// # Returns
/// `Ok(true)` if an or-pattern occurs inside `pat_id`.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn pat_contains_or(ast: &AstArena, pat_id: PatId) -> OlangResult<bool> {
    match &ast.get(pat_id)?.kind {
        Pattern::Or { .. } => Ok(true),
        Pattern::Any
        | Pattern::Var(_)
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::TypeDispatch(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Exception(_)
        | Pattern::Effect { .. }
        | Pattern::Extension { .. } => Ok(false),
        Pattern::Alias { pat, .. }
        | Pattern::Constraint { pat, .. }
        | Pattern::Attributed { pat, .. }
        | Pattern::Open { pat, .. }
        | Pattern::Lazy(pat) => pat_contains_or(ast, *pat),
        Pattern::Tuple { items, .. } => {
            for (_, sp) in items {
                if pat_contains_or(ast, *sp)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Pattern::Array { elems, .. } => {
            for &ep in elems {
                if pat_contains_or(ast, ep)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Pattern::Record { fields, .. } => {
            for rf in fields {
                if let Some(sp) = rf.pat
                    && pat_contains_or(ast, sp)?
                {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Pattern::PolyVariant { arg, .. } => arg.map_or(Ok(false), |a| pat_contains_or(ast, a)),
        Pattern::Construct { ctor, arg, .. } => match ctor {
            ConstructorHead::Nil => Ok(false),
            ConstructorHead::Cons(hd, tl) => {
                Ok(pat_contains_or(ast, *hd)? || pat_contains_or(ast, *tl)?)
            }
            ConstructorHead::Named(_) => arg.map_or(Ok(false), |a| pat_contains_or(ast, a)),
        },
    }
}

/// Checks every [`Pattern::Or`] sub-pattern inside a useful arm, emitting `W12` when a branch is unused.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `pat_id` - Current sub-pattern [`PatId`].
/// * `col_ty` - Column [`TypeId`] at `pat_id`.
/// * `root_ty` - Top-level scrutinee [`TypeId`] of the enclosing `match`.
/// * `running_prior` - Mutable prior pattern rows accumulated across prior arms and left `Or` branches.
/// * `wrap` - One-hole [`NormPat`] context embedding `pat_id` back at `root_ty`.
///
/// # Errors
/// Returns [`OlangError`] on fatal-promoted `W12` or invalid arena handles.
fn check_or_subpatterns(
    tc: &mut TypeChecker<'_>,
    pat_id: PatId,
    col_ty: TypeId,
    root_ty: TypeId,
    running_prior: &mut Vec<Vec<NormPat>>,
    wrap: &dyn Fn(NormPat) -> NormPat,
) -> OlangResult<()> {
    let node = tc.ast.get(pat_id)?.clone();
    match &node.kind {
        Pattern::Or { left, right } => {
            check_single_or_branch(tc, *left, col_ty, root_ty, running_prior, wrap)?;
            check_single_or_branch(tc, *right, col_ty, root_ty, running_prior, wrap)
        }
        Pattern::Alias { pat, .. }
        | Pattern::Constraint { pat, .. }
        | Pattern::Open { pat, .. } => {
            check_or_subpatterns(tc, *pat, col_ty, root_ty, running_prior, wrap)
        }
        Pattern::Attributed { pat, attrs } => {
            let saved = tc.warning_filters;
            apply_warning_attrs_slice(tc, attrs)?;
            let res = check_or_subpatterns(tc, *pat, col_ty, root_ty, running_prior, wrap);
            tc.warning_filters = saved;
            res
        }
        Pattern::Lazy(pat) => {
            let inner_ty = unwrap_first_constr_arg(tc.arena, col_ty)?;
            check_or_subpatterns(tc, *pat, inner_ty, root_ty, running_prior, wrap)
        }
        Pattern::PolyVariant { tag, arg: Some(a) } => {
            let tok = HeadToken::PolyTag {
                tag: tag.as_str().to_owned(),
                arity: 1,
            };
            let sty = preview_first_sub_ty(tc.arena, col_ty, &tok)?;
            check_or_subpatterns(tc, *a, sty, root_ty, running_prior, &|h| {
                wrap(NormPat::Constructed(tok.clone(), vec![h]))
            })
        }
        Pattern::Construct { ctor, arg, .. } => {
            check_or_in_construct(tc, ctor, *arg, col_ty, root_ty, running_prior, wrap)
        }
        Pattern::Tuple { items, closed } => {
            check_or_in_tuple(tc, items, *closed, col_ty, root_ty, running_prior, wrap)
        }
        Pattern::Record { fields, .. } => {
            check_or_in_record(tc, fields, col_ty, root_ty, running_prior, wrap)
        }
        Pattern::Array { elems, .. } => {
            check_or_in_array(tc, elems, col_ty, root_ty, running_prior, wrap)
        }
        Pattern::Any
        | Pattern::Var(_)
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::PolyVariant { arg: None, .. }
        | Pattern::TypeDispatch(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Exception(_)
        | Pattern::Effect { .. }
        | Pattern::Extension { .. } => Ok(()),
    }
}

/// Evaluates usefulness of one `Or` branch `branch_pat` under `wrap`, emitting `W12` if unused.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `branch_pat` - Left or right [`PatId`] of a [`Pattern::Or`].
/// * `col_ty` - Column [`TypeId`] at `branch_pat`.
/// * `root_ty` - Enclosing match scrutinee [`TypeId`].
/// * `running_prior` - Mutable prior rows.
/// * `wrap` - One-hole [`NormPat`] context.
///
/// # Errors
/// Returns [`OlangError`] on fatal-promoted `W12` or invalid arena handles.
fn check_single_or_branch(
    tc: &mut TypeChecker<'_>,
    branch_pat: PatId,
    col_ty: TypeId,
    root_ty: TypeId,
    running_prior: &mut Vec<Vec<NormPat>>,
    wrap: &dyn Fn(NormPat) -> NormPat,
) -> OlangResult<()> {
    let branch_norm = lower_norm_pat(tc, branch_pat, col_ty)?;
    let wrapped = wrap(branch_norm);
    let useful = is_useful(
        tc.arena,
        running_prior,
        std::slice::from_ref(&wrapped),
        &[root_ty],
        0,
    )?;
    if useful {
        let mut local_prior = running_prior.clone();
        check_or_subpatterns(tc, branch_pat, col_ty, root_ty, &mut local_prior, wrap)?;
        running_prior.push(vec![wrapped]);
        Ok(())
    } else {
        let span = tc.ast.get(branch_pat)?.span;
        emit_pat_scoped_warning(
            tc,
            branch_pat,
            span,
            OcamlWarningNumber::REDUNDANT_SUBPATTERN,
            "this sub-pattern is unused",
        )
    }
}

/// Checks nested `Or` sub-patterns inside [`Pattern::Construct`].
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `ctor` - [`ConstructorHead<PatId>`].
/// * `arg` - Optional payload [`PatId`].
/// * `col_ty` - Column [`TypeId`].
/// * `root_ty` - Enclosing match scrutinee [`TypeId`].
/// * `running_prior` - Mutable prior rows.
/// * `wrap` - One-hole [`NormPat`] context.
///
/// # Errors
/// Returns [`OlangError`] on fatal-promoted `W12` or invalid arena handles.
fn check_or_in_construct(
    tc: &mut TypeChecker<'_>,
    ctor: &ConstructorHead<PatId>,
    arg: Option<PatId>,
    col_ty: TypeId,
    root_ty: TypeId,
    running_prior: &mut Vec<Vec<NormPat>>,
    wrap: &dyn Fn(NormPat) -> NormPat,
) -> OlangResult<()> {
    match ctor {
        ConstructorHead::Nil => Ok(()),
        ConstructorHead::Cons(hd, tl) => {
            let elem_ty = unwrap_first_constr_arg(tc.arena, col_ty)?;
            let tl_norm = lower_norm_pat(tc, *tl, col_ty)?;
            let mut left_prior = running_prior.clone();
            check_or_subpatterns(tc, *hd, elem_ty, root_ty, &mut left_prior, &|h| {
                wrap(NormPat::Constructed(
                    HeadToken::Cons,
                    vec![h, tl_norm.clone()],
                ))
            })?;
            let hd_norm = lower_norm_pat(tc, *hd, elem_ty)?;
            let mut right_prior = running_prior.clone();
            check_or_subpatterns(tc, *tl, col_ty, root_ty, &mut right_prior, &|h| {
                wrap(NormPat::Constructed(
                    HeadToken::Cons,
                    vec![hd_norm.clone(), h],
                ))
            })
        }
        ConstructorHead::Named(qc) => {
            let Some(a) = arg else {
                return Ok(());
            };
            let tok = HeadToken::Variant {
                name: qc.name.as_str().to_owned(),
                arity: 1,
            };
            let sty = preview_first_sub_ty(tc.arena, col_ty, &tok)?;
            check_or_subpatterns(tc, a, sty, root_ty, running_prior, &|h| {
                wrap(NormPat::Constructed(tok.clone(), vec![h]))
            })
        }
    }
}

/// Clones `template` while replacing the element at `target_idx` with `replacement`.
///
/// # Arguments
/// * `template` - Baseline [`NormPat`] slice.
/// * `target_idx` - Slot index to replace.
/// * `replacement` - Substituted [`NormPat`] at `target_idx`.
///
/// # Returns
/// Updated [`NormPat`] vector of length `template.len()`.
fn replace_norm_at(template: &[NormPat], target_idx: usize, replacement: &NormPat) -> Vec<NormPat> {
    template
        .iter()
        .enumerate()
        .map(|(i, item)| {
            if i == target_idx {
                replacement.clone()
            } else {
                item.clone()
            }
        })
        .collect()
}

/// Checks nested `Or` sub-patterns inside [`Pattern::Tuple`].
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `items` - Surface tuple pattern components.
/// * `closed` - [`ClosedFlag`].
/// * `col_ty` - Tuple column [`TypeId`].
/// * `root_ty` - Enclosing match scrutinee [`TypeId`].
/// * `running_prior` - Prior pattern rows slice.
/// * `wrap` - One-hole [`NormPat`] context.
///
/// # Errors
/// Returns [`OlangError`] on fatal-promoted `W12` or invalid arena handles.
fn check_or_in_tuple(
    tc: &mut TypeChecker<'_>,
    items: &[(Option<LabelIdent>, PatId)],
    closed: ClosedFlag,
    col_ty: TypeId,
    root_ty: TypeId,
    running_prior: &[Vec<NormPat>],
    wrap: &dyn Fn(NormPat) -> NormPat,
) -> OlangResult<()> {
    let resolved = resolve_projected_tuple_slots(tc, items, closed, col_ty)?;
    let arity = resolved.len();
    let mut lowered_all = Vec::with_capacity(arity);
    for (sty, pat_opt) in &resolved {
        let np = if let Some(pid) = pat_opt {
            lower_norm_pat(tc, *pid, *sty)?
        } else {
            NormPat::Wildcard
        };
        lowered_all.push(np);
    }
    for (idx, (sty, pat_opt)) in resolved.iter().enumerate() {
        let Some(pid) = pat_opt else {
            continue;
        };
        if !pat_contains_or(tc.ast, *pid)? {
            continue;
        }
        let template = lowered_all.clone();
        let mut slot_prior = running_prior.to_vec();
        check_or_subpatterns(tc, *pid, *sty, root_ty, &mut slot_prior, &|h| {
            let args = replace_norm_at(&template, idx, &h);
            wrap(NormPat::Constructed(HeadToken::Tuple(arity), args))
        })?;
    }
    Ok(())
}

/// Checks nested `Or` sub-patterns inside [`Pattern::Record`].
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `fields` - Record pattern fields.
/// * `col_ty` - Record column [`TypeId`].
/// * `root_ty` - Enclosing match scrutinee [`TypeId`].
/// * `running_prior` - Prior pattern rows slice.
/// * `wrap` - One-hole [`NormPat`] context.
///
/// # Errors
/// Returns [`OlangError`] on fatal-promoted `W12` or invalid arena handles.
fn check_or_in_record(
    tc: &mut TypeChecker<'_>,
    fields: &[RecordPatField],
    col_ty: TypeId,
    root_ty: TypeId,
    running_prior: &[Vec<NormPat>],
    wrap: &dyn Fn(NormPat) -> NormPat,
) -> OlangResult<()> {
    let Some(canon_fields) = extract_record_fields_with_env(tc, fields, col_ty)? else {
        return Ok(());
    };
    let names: Vec<String> = canon_fields.iter().map(|(n, _)| n.clone()).collect();
    let mut slot_pats: Vec<(TypeId, Option<PatId>, NormPat)> =
        Vec::with_capacity(canon_fields.len());
    for (fname, fty) in canon_fields {
        let pat_opt = fields
            .iter()
            .find(|r| r.field.name.as_str() == fname)
            .and_then(|r| r.pat);
        let np = if let Some(sp) = pat_opt {
            lower_norm_pat(tc, sp, fty)?
        } else {
            NormPat::Wildcard
        };
        slot_pats.push((fty, pat_opt, np));
    }
    let template_norms: Vec<NormPat> = slot_pats.iter().map(|(_, _, np)| np.clone()).collect();
    for (idx, (fty, pat_opt, _)) in slot_pats.iter().enumerate() {
        let Some(sp) = pat_opt else {
            continue;
        };
        if !pat_contains_or(tc.ast, *sp)? {
            continue;
        }
        let names_cl = names.clone();
        let tmpl = template_norms.clone();
        let mut field_prior = running_prior.to_vec();
        check_or_subpatterns(tc, *sp, *fty, root_ty, &mut field_prior, &|h| {
            let args = replace_norm_at(&tmpl, idx, &h);
            wrap(NormPat::Constructed(
                HeadToken::Record(names_cl.clone()),
                args,
            ))
        })?;
    }
    Ok(())
}

/// Checks nested `Or` sub-patterns inside [`Pattern::Array`].
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `elems` - Array element [`PatId`] slice.
/// * `col_ty` - Array column [`TypeId`].
/// * `root_ty` - Enclosing match scrutinee [`TypeId`].
/// * `running_prior` - Prior pattern rows slice.
/// * `wrap` - One-hole [`NormPat`] context.
///
/// # Errors
/// Returns [`OlangError`] on fatal-promoted `W12` or invalid arena handles.
fn check_or_in_array(
    tc: &mut TypeChecker<'_>,
    elems: &[PatId],
    col_ty: TypeId,
    root_ty: TypeId,
    running_prior: &[Vec<NormPat>],
    wrap: &dyn Fn(NormPat) -> NormPat,
) -> OlangResult<()> {
    let elem_ty = unwrap_first_constr_arg(tc.arena, col_ty)?;
    let arity = elems.len();
    let mut lowered_all = Vec::with_capacity(arity);
    for &ep in elems {
        lowered_all.push(lower_norm_pat(tc, ep, elem_ty)?);
    }
    for (idx, &ep) in elems.iter().enumerate() {
        if !pat_contains_or(tc.ast, ep)? {
            continue;
        }
        let tmpl = lowered_all.clone();
        let mut elem_prior = running_prior.to_vec();
        check_or_subpatterns(tc, ep, elem_ty, root_ty, &mut elem_prior, &|h| {
            let args = replace_norm_at(&tmpl, idx, &h);
            wrap(NormPat::Constructed(HeadToken::Array(arity), args))
        })?;
    }
    Ok(())
}

/// Lowers a surface [`PatId`] into a [`NormPat`], normalizing records, `#type`, intervals, and labeled tuples.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `pat_id` - [`PatId`].
/// * `col_ty` - Expected column [`TypeId`] of `pat_id`.
///
/// # Returns
/// Normalized [`NormPat`].
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles or unbound `#type` paths.
fn lower_norm_pat(tc: &mut TypeChecker<'_>, pat_id: PatId, col_ty: TypeId) -> OlangResult<NormPat> {
    let node = tc.ast.get(pat_id)?.clone();
    match &node.kind {
        Pattern::Any
        | Pattern::Var(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Exception(_)
        | Pattern::Effect { .. }
        | Pattern::Extension { .. } => Ok(NormPat::Wildcard),
        Pattern::Record { fields, .. } => lower_record_norm_pat(tc, fields, col_ty),
        Pattern::TypeDispatch(qtype) => lower_type_dispatch_norm_pat(tc, qtype, node.span),
        Pattern::Alias { pat, .. }
        | Pattern::Constraint { pat, .. }
        | Pattern::Attributed { pat, .. }
        | Pattern::Open { pat, .. } => lower_norm_pat(tc, *pat, col_ty),
        Pattern::Lazy(pat) => {
            let inner_ty = unwrap_first_constr_arg(tc.arena, col_ty)?;
            lower_norm_pat(tc, *pat, inner_ty)
        }
        Pattern::Or { left, right } => Ok(NormPat::Or(
            Box::new(lower_norm_pat(tc, *left, col_ty)?),
            Box::new(lower_norm_pat(tc, *right, col_ty)?),
        )),
        Pattern::Constant(c) => Ok(constant_to_norm(c)),
        Pattern::Interval { lo, hi } => Ok(interval_to_norm(lo, hi)),
        Pattern::Tuple { items, closed } => lower_tuple_norm_pat(tc, items, *closed, col_ty),
        Pattern::Array { elems, .. } => {
            let tok = HeadToken::Array(elems.len());
            let elem_ty = unwrap_first_constr_arg(tc.arena, col_ty)?;
            let mut subs = Vec::with_capacity(elems.len());
            for &p in elems {
                subs.push(lower_norm_pat(tc, p, elem_ty)?);
            }
            Ok(NormPat::Constructed(tok, subs))
        }
        Pattern::PolyVariant { tag, arg } => {
            let tok = HeadToken::PolyTag {
                tag: tag.as_str().to_owned(),
                arity: usize::from(arg.is_some()),
            };
            let subs = if let Some(a) = arg {
                let sty = preview_first_sub_ty(tc.arena, col_ty, &tok)?;
                vec![lower_norm_pat(tc, *a, sty)?]
            } else {
                Vec::new()
            };
            Ok(NormPat::Constructed(tok, subs))
        }
        Pattern::Construct { ctor, arg, .. } => lower_construct_norm_pat(tc, ctor, *arg, col_ty),
    }
}

/// Checks whether `col_ty` resolves to a custom user/stdlib variant declaring `[]` or `( :: )`
/// (e.g. `Printf.Args.t` / `Format.Args.t`) rather than built-in `'a list`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `col_ty` - Scrutinee column [`TypeId`].
///
/// # Returns
/// `Ok(true)` when `col_ty` is a custom variant defining `[]` or `( :: )`.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn is_custom_list_variant_ty(arena: &mut TypeArena, col_ty: TypeId) -> OlangResult<bool> {
    let root = resolve_non_private_aliases(arena, col_ty)?;
    if let Ty::Constr { stamp, .. } = arena.get(root)?
        && *stamp != builtin_stamps::LIST
        && let Some(decl) = arena.get_type_decl(*stamp)
        && let SemTypeKind::Variant(ctors) = &decl.kind
    {
        return Ok(ctors.iter().any(|c| c.name == "[]" || c.name == "( :: )"));
    }
    Ok(false)
}

/// Lowers a [`Pattern::Construct`] into a [`NormPat`], binding speculative GADT equations while
/// lowering payload sub-patterns and rolling them back on exit.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `ctor` - [`ConstructorHead<PatId>`].
/// * `arg` - Optional payload [`PatId`].
/// * `col_ty` - Scrutinee column [`TypeId`].
///
/// # Returns
/// Lowered [`NormPat`].
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn lower_construct_norm_pat(
    tc: &mut TypeChecker<'_>,
    ctor: &ConstructorHead<PatId>,
    arg: Option<PatId>,
    col_ty: TypeId,
) -> OlangResult<NormPat> {
    match ctor {
        ConstructorHead::Nil => {
            if is_custom_list_variant_ty(tc.arena, col_ty)? {
                return Ok(NormPat::Constructed(
                    HeadToken::Variant {
                        name: String::from("[]"),
                        arity: 0,
                    },
                    Vec::new(),
                ));
            }
            Ok(NormPat::Constructed(HeadToken::Nil, Vec::new()))
        }
        ConstructorHead::Cons(hd, tl) => {
            if is_custom_list_variant_ty(tc.arena, col_ty)? {
                let snap = tc.arena.snapshot();
                let sub_res = (|| -> OlangResult<(NormPat, NormPat)> {
                    let sty = lower_variant_arg_sub_ty(tc.arena, col_ty, "( :: )")?;
                    let root_sty = resolve_non_private_aliases(tc.arena, sty)?;
                    let (hd_ty, tl_ty) = if let Ty::Tuple(slots) = tc.arena.get(root_sty)?.clone()
                        && let [(_, h), (_, t)] = slots.as_slice()
                    {
                        (*h, *t)
                    } else {
                        (col_ty, col_ty)
                    };
                    Ok((
                        lower_norm_pat(tc, *hd, hd_ty)?,
                        lower_norm_pat(tc, *tl, tl_ty)?,
                    ))
                })();
                tc.arena.rollback(snap);
                let (nh, nt) = sub_res?;
                return Ok(NormPat::Constructed(
                    HeadToken::Variant {
                        name: String::from("( :: )"),
                        arity: 1,
                    },
                    vec![NormPat::Constructed(HeadToken::Tuple(2), vec![nh, nt])],
                ));
            }
            let elem_ty = unwrap_first_constr_arg(tc.arena, col_ty)?;
            Ok(NormPat::Constructed(
                HeadToken::Cons,
                vec![
                    lower_norm_pat(tc, *hd, elem_ty)?,
                    lower_norm_pat(tc, *tl, col_ty)?,
                ],
            ))
        }
        ConstructorHead::Named(qc) => {
            let tok = HeadToken::Variant {
                name: qc.name.as_str().to_owned(),
                arity: usize::from(arg.is_some()),
            };
            let subs = if let Some(a) = arg {
                let snap = tc.arena.snapshot();
                let sty = lower_variant_arg_sub_ty(tc.arena, col_ty, qc.name.as_str())?;
                let sub_res = lower_norm_pat(tc, a, sty);
                tc.arena.rollback(snap);
                vec![sub_res?]
            } else {
                Vec::new()
            };
            Ok(NormPat::Constructed(tok, subs))
        }
    }
}

/// Projects an OCaml 5.4 [`Pattern::Tuple`] onto `col_ty`'s canonical slots, filling `..` omissions with wildcards.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `items` - Surface `(Option<LabelIdent>, PatId)` tuple items.
/// * `closed` - [`ClosedFlag::Closed`] vs [`ClosedFlag::Open`] (`..`).
/// * `col_ty` - Scrutinee column [`TypeId`].
///
/// # Returns
/// Canonicalized [`NormPat::Constructed`] with [`HeadToken::Tuple`].
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn lower_tuple_norm_pat(
    tc: &mut TypeChecker<'_>,
    items: &[(Option<LabelIdent>, PatId)],
    closed: ClosedFlag,
    col_ty: TypeId,
) -> OlangResult<NormPat> {
    let snap = tc.arena.snapshot();
    let res = (|| -> OlangResult<NormPat> {
        let resolved = resolve_projected_tuple_slots(tc, items, closed, col_ty)?;
        for (sty, pat_opt) in &resolved {
            if let Some(pid) = pat_opt {
                bind_top_ctor_equation_speculative(tc, *pid, *sty)?;
            }
        }
        let arity = resolved.len();
        let mut subs = Vec::with_capacity(arity);
        for (sty, pat_opt) in resolved {
            let np = if let Some(pid) = pat_opt {
                lower_norm_pat(tc, pid, sty)?
            } else {
                NormPat::Wildcard
            };
            subs.push(np);
        }
        Ok(NormPat::Constructed(HeadToken::Tuple(arity), subs))
    })();
    tc.arena.rollback(snap);
    res
}

/// Computes canonical `(slot_ty, Option<PatId>)` pairs for a tuple pattern against `col_ty`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `items` - Surface `(Option<LabelIdent>, PatId)` tuple items.
/// * `closed` - [`ClosedFlag`].
/// * `col_ty` - Column [`TypeId`].
///
/// # Returns
/// Canonical slot vector `(slot_ty, matched_pat_opt)`.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn resolve_projected_tuple_slots(
    tc: &mut TypeChecker<'_>,
    items: &[(Option<LabelIdent>, PatId)],
    closed: ClosedFlag,
    col_ty: TypeId,
) -> OlangResult<Vec<(TypeId, Option<PatId>)>> {
    let root = resolve_non_private_aliases(tc.arena, col_ty)?;
    if let Ty::Tuple(slots) = tc.arena.get(root)?.clone()
        && let Some(projected) = project_tuple_pat_items(items, closed, &slots)
    {
        return Ok(slots
            .into_iter()
            .zip(projected)
            .map(|((_, sty), p)| (sty, p))
            .collect());
    }
    Ok(items.iter().map(|(_, p)| (col_ty, Some(*p))).collect())
}

/// Projects `items` onto `slots` by matching optional [`LabelIdent`]s left-to-right onto unused
/// canonical slots, filling omitted slots with `None` when `closed == ClosedFlag::Open`.
///
/// # Arguments
/// * `items` - Surface `(Option<LabelIdent>, PatId)` components.
/// * `closed` - [`ClosedFlag::Closed`] vs [`ClosedFlag::Open`].
/// * `slots` - Canonical [`Ty::Tuple`] slot list.
///
/// # Returns
/// `Some(projected_pats)` (`len == slots.len()`) when projection succeeds, else `None`.
fn project_tuple_pat_items(
    items: &[(Option<LabelIdent>, PatId)],
    closed: ClosedFlag,
    slots: &[(Option<LabelIdent>, TypeId)],
) -> Option<Vec<Option<PatId>>> {
    let mut matched: BTreeMap<usize, PatId> = BTreeMap::new();
    for (lbl_opt, pat_id) in items {
        let slot_idx = slots.iter().enumerate().find_map(|(idx, (slbl, _))| {
            if !matched.contains_key(&idx) && slbl == lbl_opt {
                Some(idx)
            } else {
                None
            }
        })?;
        matched.insert(slot_idx, *pat_id);
    }
    if closed == ClosedFlag::Closed && matched.len() != slots.len() {
        return None;
    }
    Some((0..slots.len()).map(|idx| matched.remove(&idx)).collect())
}

/// Speculatively binds a sibling tuple slot's head GADT constructor equation so sibling slots see refined types.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `pat_id` - Slot [`PatId`].
/// * `slot_ty` - Slot [`TypeId`].
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn bind_top_ctor_equation_speculative(
    tc: &mut TypeChecker<'_>,
    pat_id: PatId,
    slot_ty: TypeId,
) -> OlangResult<()> {
    let kind = tc.ast.get(pat_id)?.kind.clone();
    match kind {
        Pattern::Alias { pat, .. }
        | Pattern::Constraint { pat, .. }
        | Pattern::Attributed { pat, .. }
        | Pattern::Open { pat, .. } => bind_top_ctor_equation_speculative(tc, pat, slot_ty),
        Pattern::Construct {
            ctor: ConstructorHead::Named(qc),
            arg,
            ..
        } => {
            let tok = HeadToken::Variant {
                name: qc.name.as_str().to_owned(),
                arity: usize::from(arg.is_some()),
            };
            let _ = specialize_column_types(tc.arena, slot_ty, &tok)?;
            Ok(())
        }
        Pattern::Any
        | Pattern::Var(_)
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::Tuple { .. }
        | Pattern::Construct {
            ctor: ConstructorHead::Nil | ConstructorHead::Cons(_, _),
            ..
        }
        | Pattern::PolyVariant { .. }
        | Pattern::Record { .. }
        | Pattern::Array { .. }
        | Pattern::Or { .. }
        | Pattern::TypeDispatch(_)
        | Pattern::Lazy(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Exception(_)
        | Pattern::Effect { .. }
        | Pattern::Extension { .. } => Ok(()),
    }
}

/// Lowers a [`Pattern::Record`] into a product [`HeadToken::Record`] in Maranget's matrix.
///
/// # Arguments
/// * `tc` - Mutable [`TypeChecker`].
/// * `fields` - Record field sub-patterns.
/// * `col_ty` - Scrutinee column [`TypeId`].
///
/// # Returns
/// Lowered [`NormPat`].
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn lower_record_norm_pat(
    tc: &mut TypeChecker<'_>,
    fields: &[RecordPatField],
    col_ty: TypeId,
) -> OlangResult<NormPat> {
    let Some(canon_fields) = extract_record_fields_with_env(tc, fields, col_ty)? else {
        return Ok(NormPat::Wildcard);
    };
    let mut names = Vec::with_capacity(canon_fields.len());
    let mut subs = Vec::with_capacity(canon_fields.len());
    for (fname, fty) in canon_fields {
        let sub_norm = if let Some(rf) = fields.iter().find(|r| r.field.name.as_str() == fname) {
            if let Some(sp) = rf.pat {
                lower_norm_pat(tc, sp, fty)?
            } else {
                NormPat::Wildcard
            }
        } else {
            NormPat::Wildcard
        };
        names.push(fname);
        subs.push(sub_norm);
    }
    Ok(NormPat::Constructed(HeadToken::Record(names), subs))
}

/// Extracts canonical record fields from `col_ty`, falling back to resolving the first pattern
/// field in `tc.env` when `col_ty` is an unrefined skolem or type variable.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `fields` - Surface [`RecordPatField`] slice.
/// * `col_ty` - Column [`TypeId`].
///
/// # Returns
/// Optional ordered `(field_name, field_ty)` pairs.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn extract_record_fields_with_env(
    tc: &mut TypeChecker<'_>,
    fields: &[RecordPatField],
    col_ty: TypeId,
) -> OlangResult<Option<Vec<(String, TypeId)>>> {
    if let Some(found) = extract_record_fields(tc.arena, col_ty)? {
        return Ok(Some(found));
    }
    let Some(first_rf) = fields.first() else {
        return Ok(None);
    };
    let zspan = SourceSpan::from_ordered(olang_types::span::ByteOffset::new(0), 0);
    let Ok(finfo) = tc.env.resolve_field(
        tc.arena,
        &first_rf.field,
        None,
        tc.source_map,
        zspan,
        tc.symbols,
    ) else {
        return Ok(None);
    };
    let Some(decl) = tc.arena.get_type_decl(finfo.owner_stamp).cloned() else {
        return Ok(None);
    };
    if let SemTypeKind::Record(dfields) = decl.kind {
        return Ok(Some(
            dfields.into_iter().map(|f| (f.name, f.field_ty)).collect(),
        ));
    }
    Ok(None)
}

/// Lowers a `#type_path` polymorphic-variant dispatch pattern into a balanced [`NormPat::Or`] tree.
///
/// # Arguments
/// * `tc` - Mutable [`TypeChecker`].
/// * `qtype` - Qualified type path.
/// * `span` - Pattern [`SourceSpan`].
///
/// # Returns
/// Expanded [`NormPat`].
///
/// # Errors
/// Returns [`OlangError`] on unbound or non-polymorphic-variant type paths.
fn lower_type_dispatch_norm_pat(
    tc: &mut TypeChecker<'_>,
    qtype: &olang_syntax::ast::QualIdent<LowerIdent>,
    span: SourceSpan,
) -> OlangResult<NormPat> {
    let (stamp, _) = tc
        .env
        .resolve_type_stamp(tc.arena, qtype, tc.source_map, span, tc.symbols)?;
    let tags = crate::rows::expand_poly_type_dispatch(tc.arena, stamp, tc.source_map, span)?;
    let mut leaves = Vec::with_capacity(tags.len());
    for (tag, spec) in tags {
        let arity = usize::from(!matches!(spec, PolyTagSpec::Nullary));
        leaves.push(NormPat::Constructed(
            HeadToken::PolyTag { tag, arity },
            vec![NormPat::Wildcard; arity],
        ));
    }
    Ok(build_balanced_or(&leaves).unwrap_or(NormPat::Wildcard))
}

/// Folds a non-empty slice of [`NormPat`] alternatives into a balanced binary [`NormPat::Or`] tree.
///
/// # Arguments
/// * `pats` - Slice of disjunctive [`NormPat`]s.
///
/// # Returns
/// `Some(NormPat)` when `pats` is non-empty, else `None`.
fn build_balanced_or(pats: &[NormPat]) -> Option<NormPat> {
    if let [single] = pats {
        return Some(single.clone());
    }
    if pats.is_empty() {
        return None;
    }
    let mid = pats.len().checked_div(2)?;
    let left = build_balanced_or(pats.get(..mid)?)?;
    let right = build_balanced_or(pats.get(mid..)?)?;
    Some(NormPat::Or(Box::new(left), Box::new(right)))
}

/// Converts a [`Constant`] into a normalized [`NormPat::Constructed`].
///
/// Normalizes integer literals numerically (`"42"`, `"0x2a"`, `"0X2A"`, `"0o52"`, `"0b101010"`,
/// `"42_"` all map to `IntRange { lo: 42, hi: 42, suffix }`) and characters to `CharRange`.
///
/// # Arguments
/// * `c` - Surface [`Constant`].
///
/// # Returns
/// Normalized [`NormPat`].
fn constant_to_norm(c: &Constant) -> NormPat {
    match c {
        Constant::Unit => NormPat::Constructed(HeadToken::Unit, Vec::new()),
        Constant::Bool(BoolLit::False) => NormPat::Constructed(HeadToken::Bool(false), Vec::new()),
        Constant::Bool(BoolLit::True) => NormPat::Constructed(HeadToken::Bool(true), Vec::new()),
        Constant::Char(b) => {
            NormPat::Constructed(HeadToken::CharRange { lo: *b, hi: *b }, Vec::new())
        }
        Constant::Int(raw, suf) => {
            let suffix = IntSuffixKind::from_ast(*suf);
            parse_ocaml_int_literal(raw, *suf).map_or_else(
                || {
                    let cleaned: String = raw.chars().filter(|&ch| ch != '_').collect();
                    NormPat::Constructed(
                        HeadToken::Scalar(format!("int:{cleaned}{}", suffix.suffix_str())),
                        Vec::new(),
                    )
                },
                |val| {
                    NormPat::Constructed(
                        HeadToken::IntRange {
                            lo: val,
                            hi: val,
                            suffix,
                        },
                        Vec::new(),
                    )
                },
            )
        }
        Constant::Float(raw) => {
            let cleaned: String = raw.chars().filter(|&ch| ch != '_').collect();
            NormPat::Constructed(HeadToken::Scalar(format!("float:{cleaned}")), Vec::new())
        }
        Constant::String(bs) => NormPat::Constructed(
            HeadToken::Scalar(format!("str:{}", String::from_utf8_lossy(bs))),
            Vec::new(),
        ),
        Constant::RawString { body, .. } => {
            NormPat::Constructed(HeadToken::Scalar(format!("str:{body}")), Vec::new())
        }
    }
}

/// Converts an inclusive [`Pattern::Interval`] (`lo .. hi`) into a normalized [`NormPat`].
///
/// Inverted intervals (`'z'..'a'`, `10..0`) lower to [`NormPat::Empty`].
///
/// # Arguments
/// * `lo` - Lower bound [`Constant`].
/// * `hi` - Upper bound [`Constant`].
///
/// # Returns
/// Normalized [`NormPat`].
fn interval_to_norm(lo: &Constant, hi: &Constant) -> NormPat {
    match (lo, hi) {
        (Constant::Char(a), Constant::Char(b)) => {
            if a <= b {
                NormPat::Constructed(HeadToken::CharRange { lo: *a, hi: *b }, Vec::new())
            } else {
                NormPat::Empty
            }
        }
        (Constant::Int(s_lo, suf_lo), Constant::Int(s_hi, suf_hi)) => {
            let suffix = IntSuffixKind::from_ast(*suf_lo);
            if let (Some(v_lo), Some(v_hi)) = (
                parse_ocaml_int_literal(s_lo, *suf_lo),
                parse_ocaml_int_literal(s_hi, *suf_hi),
            ) {
                if v_lo <= v_hi {
                    NormPat::Constructed(
                        HeadToken::IntRange {
                            lo: v_lo,
                            hi: v_hi,
                            suffix,
                        },
                        Vec::new(),
                    )
                } else {
                    NormPat::Empty
                }
            } else {
                NormPat::Constructed(HeadToken::Scalar(format!("{lo:?}..{hi:?}")), Vec::new())
            }
        }
        (
            Constant::Char(_)
            | Constant::Int(..)
            | Constant::Float(_)
            | Constant::String(_)
            | Constant::RawString { .. }
            | Constant::Bool(_)
            | Constant::Unit,
            _,
        ) => NormPat::Constructed(HeadToken::Scalar(format!("{lo:?}..{hi:?}")), Vec::new()),
    }
}

/// Strips an optional leading `-` or `+` sign from `cleaned`.
///
/// # Arguments
/// * `cleaned` - Underscore-free integer literal string.
///
/// # Returns
/// Pair `(is_negative, unsigned_slice)`.
fn strip_int_sign(cleaned: &str) -> (bool, &str) {
    match cleaned.as_bytes().first().copied() {
        Some(b'-') => (true, cleaned.get(1..).unwrap_or("")),
        Some(b'+') => (false, cleaned.get(1..).unwrap_or("")),
        _ => (false, cleaned),
    }
}

/// Strips an optional OCaml radix prefix (`0x`/`0X`, `0o`/`0O`, `0b`/`0B`) from `unsigned_str`.
///
/// # Arguments
/// * `unsigned_str` - Unsigned integer literal slice.
///
/// # Returns
/// Pair `(radix, digits_slice)`.
fn strip_int_radix(unsigned_str: &str) -> (u32, &str) {
    match unsigned_str.as_bytes() {
        [b'0', b'x' | b'X', ..] => (16_u32, unsigned_str.get(2..).unwrap_or("")),
        [b'0', b'o' | b'O', ..] => (8_u32, unsigned_str.get(2..).unwrap_or("")),
        [b'0', b'b' | b'B', ..] => (2_u32, unsigned_str.get(2..).unwrap_or("")),
        _ => (10_u32, unsigned_str),
    }
}

/// Parses an OCaml decimal, hex, octal, or binary integer literal (with optional sign and `_`) into `i128`.
///
/// # Arguments
/// * `raw` - Surface integer literal text (excluding suffix character).
/// * `suffix` - [`IntSuffix`] governing 32/64-bit unsigned radix wrapping.
///
/// # Returns
/// `Some(value)` when `raw` fits in `i128`, or `None` on overflow.
fn parse_ocaml_int_literal(raw: &str, suffix: IntSuffix) -> Option<i128> {
    let cleaned: String = raw.chars().filter(|&ch| ch != '_').collect();
    let (is_neg, unsigned_str) = strip_int_sign(&cleaned);
    let (radix, digits) = strip_int_radix(unsigned_str);
    let mag = u128::from_str_radix(digits, radix).ok()?;
    if mag == 0 {
        return Some(0);
    }
    if radix != 10 && !is_neg {
        match suffix {
            IntSuffix::Int32 => {
                if let Ok(u32_val) = u32::try_from(mag) {
                    return Some(i128::from(i32::from_le_bytes(u32_val.to_le_bytes())));
                }
            }
            IntSuffix::Int64 => {
                if let Ok(u64_val) = u64::try_from(mag) {
                    return Some(i128::from(i64::from_le_bytes(u64_val.to_le_bytes())));
                }
            }
            IntSuffix::Int63 | IntSuffix::NativeInt => {}
        }
    }
    if is_neg {
        if mag == 170_141_183_460_469_231_731_687_303_715_884_105_728_u128 {
            Some(i128::MIN)
        } else {
            let pos = i128::try_from(mag).ok()?;
            0_i128.checked_sub(pos)
        }
    } else {
        i128::try_from(mag).ok()
    }
}

/// Reports whether `pat` matches every value of its column type unconditionally (`Wildcard` or universal `Or`).
///
/// # Arguments
/// * `pat` - [`NormPat`] cell.
///
/// # Returns
/// `true` if `pat` covers all values without constructor discrimination.
fn pat_is_universal(pat: &NormPat) -> bool {
    match pat {
        NormPat::Wildcard => true,
        NormPat::Or(l, r) => pat_is_universal(l) || pat_is_universal(r),
        NormPat::Empty | NormPat::Constructed(_, _) => false,
    }
}

/// Reports whether `matrix` already contains at least one row whose columns are all universal (`Wildcard`).
///
/// # Arguments
/// * `matrix` - Pattern matrix.
///
/// # Returns
/// `true` if some row in `matrix` matches every tuple of column values.
fn matrix_has_universal_row(matrix: &[Vec<NormPat>]) -> bool {
    matrix.iter().any(|row| row.iter().all(pat_is_universal))
}

/// Collects free [`TypeVarId`]s and [`SkolemId`]s reachable inside `ty` for correlated-GADT detection.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty` - Root [`TypeId`].
/// * `vars` - Destination [`TypeVarId`] set.
/// * `skolems` - Destination [`SkolemId`] set.
/// * `visited` - Cycle guard set.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn collect_free_vars_and_skolems(
    arena: &TypeArena,
    ty: TypeId,
    vars: &mut BTreeSet<TypeVarId>,
    skolems: &mut BTreeSet<SkolemId>,
    visited: &mut BTreeSet<TypeId>,
) -> OlangResult<()> {
    let root = arena.repr(ty)?;
    if !visited.insert(root) {
        return Ok(());
    }
    match arena.get(root)?.clone() {
        Ty::Var(v) => {
            vars.insert(v);
        }
        Ty::Skolem(sk) => {
            skolems.insert(sk.id);
        }
        Ty::Prim(_) => {}
        Ty::Tuple(slots) => {
            for (_, s) in slots {
                collect_free_vars_and_skolems(arena, s, vars, skolems, visited)?;
            }
        }
        Ty::Arrow {
            domain, codomain, ..
        } => {
            collect_free_vars_and_skolems(arena, domain, vars, skolems, visited)?;
            collect_free_vars_and_skolems(arena, codomain, vars, skolems, visited)?;
        }
        Ty::ModArrow { codomain, .. } => {
            collect_free_vars_and_skolems(arena, codomain, vars, skolems, visited)?;
        }
        Ty::Constr { args, .. } => {
            for a in args {
                collect_free_vars_and_skolems(arena, a, vars, skolems, visited)?;
            }
        }
        Ty::Poly(sc) => {
            collect_free_vars_and_skolems(arena, sc.body, vars, skolems, visited)?;
        }
        Ty::PolyVariant(rid) => {
            for spec in arena.repr_poly_row(rid)?.1.tags.values() {
                match spec {
                    PolyTagSpec::Nullary => {}
                    PolyTagSpec::Single(p) => {
                        collect_free_vars_and_skolems(arena, *p, vars, skolems, visited)?;
                    }
                    PolyTagSpec::Conjunctive { payloads, .. } => {
                        for p in payloads {
                            collect_free_vars_and_skolems(arena, *p, vars, skolems, visited)?;
                        }
                    }
                }
            }
        }
        Ty::Object(oid) => {
            for entry in arena.repr_obj_row(oid)?.1.methods.values() {
                collect_free_vars_and_skolems(arena, entry.ty, vars, skolems, visited)?;
            }
        }
        Ty::Package { constraints, .. } => {
            for (_, cty) in constraints {
                collect_free_vars_and_skolems(arena, cty, vars, skolems, visited)?;
            }
        }
    }
    Ok(())
}

/// Reports whether `head_ty` shares any free [`TypeVarId`] or [`SkolemId`] with `tail_tys`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `head_ty` - Column-0 [`TypeId`].
/// * `tail_tys` - Remaining column [`TypeId`]s.
///
/// # Returns
/// `Ok(true)` if refining `head_ty` via GADT equations could constrain `tail_tys`.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn shares_vars_or_skolems_with_tail(
    arena: &TypeArena,
    head_ty: TypeId,
    tail_tys: &[TypeId],
) -> OlangResult<bool> {
    if tail_tys.is_empty() {
        return Ok(false);
    }
    let mut head_vars = BTreeSet::new();
    let mut head_skolems = BTreeSet::new();
    collect_free_vars_and_skolems(
        arena,
        head_ty,
        &mut head_vars,
        &mut head_skolems,
        &mut BTreeSet::new(),
    )?;
    if head_vars.is_empty() && head_skolems.is_empty() {
        return Ok(false);
    }
    let mut tail_vars = BTreeSet::new();
    let mut tail_skolems = BTreeSet::new();
    let mut tail_visited = BTreeSet::new();
    for &t in tail_tys {
        collect_free_vars_and_skolems(
            arena,
            t,
            &mut tail_vars,
            &mut tail_skolems,
            &mut tail_visited,
        )?;
    }
    Ok(!head_vars.is_disjoint(&tail_vars) || !head_skolems.is_disjoint(&tail_skolems))
}

/// Maranget `U(P, q)` predicate testing whether pattern vector `q` matches at least one inhabited
/// value uncovered by `matrix` under active GADT equations.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`] (for correlated GADT equation propagation and pruning).
/// * `matrix` - Prior unguarded pattern rows.
/// * `q` - Candidate pattern vector.
/// * `col_tys` - Column [`TypeId`]s.
/// * `depth` - Recursion depth bound (`<= 64`).
///
/// # Returns
/// `Ok(true)` if `q` is useful relative to `matrix`.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn is_useful(
    arena: &mut TypeArena,
    matrix: &[Vec<NormPat>],
    q: &[NormPat],
    col_tys: &[TypeId],
    depth: u8,
) -> OlangResult<bool> {
    if depth > MAX_MARANGET_DEPTH || matrix_has_universal_row(matrix) {
        return Ok(false);
    }
    let Some((q_head, q_tail)) = q.split_first() else {
        return Ok(matrix.is_empty());
    };
    let unit_ty = arena.alloc(Ty::Prim(PrimTy::Unit));
    let head_ty = col_tys.first().copied().unwrap_or(unit_ty);
    let tail_tys = col_tys.get(1..).unwrap_or(&[]);

    match q_head {
        NormPat::Empty => Ok(false),
        NormPat::Or(left, right) => {
            let mut q_left = vec![(**left).clone()];
            q_left.extend_from_slice(q_tail);
            if is_useful(arena, matrix, &q_left, col_tys, depth.saturating_add(1))? {
                return Ok(true);
            }
            let mut q_right = vec![(**right).clone()];
            q_right.extend_from_slice(q_tail);
            is_useful(arena, matrix, &q_right, col_tys, depth.saturating_add(1))
        }
        NormPat::Constructed(tok, sub_args) => is_useful_constructed(
            arena,
            matrix,
            (tok, sub_args, q_tail),
            (head_ty, tail_tys),
            depth,
        ),
        NormPat::Wildcard => is_useful_wildcard(arena, matrix, q_tail, (head_ty, tail_tys), depth),
    }
}

/// Evaluates `U(P, (c(r_1..r_a) :: q_tail))` with interval splitting and GADT equation rollback.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `matrix` - Prior pattern matrix.
/// * `q_parts` - `(tok, sub_args, q_tail)`.
/// * `tys` - `(head_ty, tail_tys)`.
/// * `depth` - Current recursion depth.
///
/// # Returns
/// `Ok(true)` if at least one elementary specialization of `tok` is useful.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn is_useful_constructed(
    arena: &mut TypeArena,
    matrix: &[Vec<NormPat>],
    q_parts: (&HeadToken, &[NormPat], &[NormPat]),
    tys: (TypeId, &[TypeId]),
    depth: u8,
) -> OlangResult<bool> {
    let (tok, sub_args, q_tail) = q_parts;
    let (head_ty, tail_tys) = tys;

    if let HeadToken::CharRange { lo, hi } = tok {
        for (seg_lo, seg_hi) in split_char_interval(*lo, *hi, matrix) {
            let part = HeadToken::CharRange {
                lo: seg_lo,
                hi: seg_hi,
            };
            let spec_m = specialize_matrix(matrix, &part);
            if is_useful(arena, &spec_m, q_tail, tail_tys, depth.saturating_add(1))? {
                return Ok(true);
            }
        }
        return Ok(false);
    }
    if let HeadToken::IntRange { lo, hi, suffix } = tok {
        for part in split_int_interval(*lo, *hi, *suffix, matrix) {
            let spec_m = specialize_matrix(matrix, &part);
            if is_useful(arena, &spec_m, q_tail, tail_tys, depth.saturating_add(1))? {
                return Ok(true);
            }
        }
        return Ok(false);
    }

    let snap = arena.snapshot();
    let res = match specialize_column_types(arena, head_ty, tok)? {
        SpecializedColumn::Uninhabited => Ok(false),
        SpecializedColumn::Inhabited(sub_tys) => {
            let mut next_tys = sub_tys;
            next_tys.extend_from_slice(tail_tys);
            let spec_m = specialize_matrix(matrix, tok);
            let mut spec_q = sub_args.to_vec();
            spec_q.extend_from_slice(q_tail);
            is_useful(arena, &spec_m, &spec_q, &next_tys, depth.saturating_add(1))
        }
    };
    arena.rollback(snap);
    res
}

/// Evaluates `U(P, (_ :: q_tail))` with GADT-aware complete signature splitting.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `matrix` - Prior pattern matrix.
/// * `q_tail` - Remaining query patterns after column 0.
/// * `tys` - `(head_ty, tail_tys)`.
/// * `depth` - Current recursion depth.
///
/// # Returns
/// `Ok(true)` if `(_ :: q_tail)` is useful relative to `matrix`.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn is_useful_wildcard(
    arena: &mut TypeArena,
    matrix: &[Vec<NormPat>],
    q_tail: &[NormPat],
    tys: (TypeId, &[TypeId]),
    depth: u8,
) -> OlangResult<bool> {
    let (head_ty, tail_tys) = tys;
    if matrix.is_empty() && q_tail.iter().all(|p| matches!(p, NormPat::Wildcard)) {
        let mut all_tys = Vec::with_capacity(1_usize.saturating_add(tail_tys.len()));
        all_tys.push(head_ty);
        all_tys.extend_from_slice(tail_tys);
        return are_types_jointly_inhabited(arena, &all_tys, 0);
    }

    if let Some(complete_sig) = complete_type_signature(arena, head_ty, matrix)? {
        if complete_sig.is_empty() {
            return Ok(false);
        }
        let is_pure_scalar_sig = complete_sig
            .iter()
            .all(|t| matches!(t, HeadToken::Bool(_) | HeadToken::CharRange { .. }));
        let used_heads = collect_column0_heads(matrix);
        let wildcard_depth_cap = if complete_sig.len() <= 1 {
            8
        } else if complete_sig.len() <= 4 {
            2
        } else {
            1
        };
        let skip_unreferenced_col0 = used_heads.is_empty()
            && (depth > wildcard_depth_cap
                || !shares_vars_or_skolems_with_tail(arena, head_ty, tail_tys)?);
        if skip_unreferenced_col0 && !are_types_jointly_inhabited(arena, &[head_ty], 0)? {
            return Ok(false);
        }
        let all_present = complete_sig
            .iter()
            .all(|t| used_heads.iter().any(|u| head_token_covers(u, t)));

        if !skip_unreferenced_col0 && (!is_pure_scalar_sig || all_present) {
            for want_zero_arity in [true, false] {
                for tok in &complete_sig {
                    if (head_token_arity(tok) == 0) != want_zero_arity {
                        continue;
                    }
                    let snap = arena.snapshot();
                    let branch_useful = match specialize_column_types(arena, head_ty, tok)? {
                        SpecializedColumn::Uninhabited => Ok(false),
                        SpecializedColumn::Inhabited(sub_tys) => {
                            let arity = sub_tys.len();
                            let mut next_tys = sub_tys;
                            next_tys.extend_from_slice(tail_tys);
                            let spec_m = specialize_matrix(matrix, tok);
                            let mut spec_q = vec![NormPat::Wildcard; arity];
                            spec_q.extend_from_slice(q_tail);
                            is_useful(arena, &spec_m, &spec_q, &next_tys, depth.saturating_add(1))
                        }
                    };
                    arena.rollback(snap);
                    if branch_useful? {
                        return Ok(true);
                    }
                }
            }
            return Ok(false);
        }
    }

    let def_m = default_matrix(matrix);
    is_useful(arena, &def_m, q_tail, tail_tys, depth.saturating_add(1))
}

/// Synthesizes a human-readable uncovered value witness if `matrix` is non-exhaustive, or `None` if exhaustive!
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `matrix` - Unguarded pattern rows.
/// * `col_tys` - Column [`TypeId`]s.
/// * `depth` - Recursion bound (`<= 64`).
///
/// # Returns
/// `Ok(Some(witness_str))` when non-exhaustive, `Ok(None)` when exhaustive.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn find_uncovered_witness(
    arena: &mut TypeArena,
    matrix: &[Vec<NormPat>],
    col_tys: &[TypeId],
    depth: u8,
) -> OlangResult<Option<String>> {
    Ok(find_uncovered_witness_vec(arena, matrix, col_tys, depth)?
        .and_then(|v| v.into_iter().next()))
}

/// Multi-column Maranget uncovered-witness synthesizer returning one witness string per column in `col_tys`.
///
/// Propagates GADT equations across sibling columns via [`TypeArena::snapshot`] / [`TypeArena::rollback`].
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `matrix` - Unguarded pattern rows.
/// * `col_tys` - Column [`TypeId`]s.
/// * `depth` - Recursion bound (`<= 64`).
///
/// # Returns
/// `Ok(Some(witness_vec))` when non-exhaustive, `Ok(None)` when exhaustive.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn find_uncovered_witness_vec(
    arena: &mut TypeArena,
    matrix: &[Vec<NormPat>],
    col_tys: &[TypeId],
    depth: u8,
) -> OlangResult<Option<Vec<String>>> {
    if depth > MAX_MARANGET_DEPTH || matrix_has_universal_row(matrix) {
        return Ok(None);
    }
    let Some(&head_ty) = col_tys.first() else {
        return Ok(Some(Vec::new()));
    };
    if matrix.is_empty() && depth > 0 {
        return if are_types_jointly_inhabited(arena, col_tys, 0)? {
            Ok(Some(vec![String::from("_"); col_tys.len()]))
        } else {
            Ok(None)
        };
    }
    let tail_tys = col_tys.get(1..).unwrap_or(&[]);

    if let Some(complete_sig) = complete_type_signature(arena, head_ty, matrix)? {
        if complete_sig.is_empty() {
            return Ok(None);
        }
        let used_heads = collect_column0_heads(matrix);
        let wildcard_depth_cap = if complete_sig.len() <= 1 {
            8
        } else if complete_sig.len() <= 4 {
            2
        } else {
            1
        };
        let skip_unreferenced_col0 = used_heads.is_empty()
            && (depth > wildcard_depth_cap
                || !shares_vars_or_skolems_with_tail(arena, head_ty, tail_tys)?);
        if skip_unreferenced_col0 && !are_types_jointly_inhabited(arena, &[head_ty], 0)? {
            return Ok(None);
        }
        if !skip_unreferenced_col0 {
            let tuple_labels = extract_tuple_labels(arena, head_ty)?;
            for tok in &complete_sig {
                let snap = arena.snapshot();
                let sub_res = match specialize_column_types(arena, head_ty, tok)? {
                    SpecializedColumn::Uninhabited => Ok(None),
                    SpecializedColumn::Inhabited(sub_tys) => {
                        let arity = sub_tys.len();
                        let mut next_tys = sub_tys;
                        next_tys.extend_from_slice(tail_tys);
                        let spec_m = specialize_matrix(matrix, tok);
                        find_uncovered_witness_vec(
                            arena,
                            &spec_m,
                            &next_tys,
                            depth.saturating_add(1),
                        )
                        .map(|opt| opt.map(|v| (arity, v)))
                    }
                };
                arena.rollback(snap);
                if let Some((arity, sub_vec)) = sub_res? {
                    let child_args = sub_vec.get(..arity).unwrap_or(&[]);
                    let mut out = Vec::with_capacity(1_usize.saturating_add(tail_tys.len()));
                    out.push(format_head_witness(
                        tok,
                        child_args,
                        tuple_labels.as_deref(),
                    ));
                    out.extend(sub_vec.into_iter().skip(arity));
                    return Ok(Some(out));
                }
            }
            return Ok(None);
        }
    }

    let def_m = default_matrix(matrix);
    if let Some(tail_vec) =
        find_uncovered_witness_vec(arena, &def_m, tail_tys, depth.saturating_add(1))?
    {
        let mut out = Vec::with_capacity(1_usize.saturating_add(tail_vec.len()));
        out.push(String::from("_"));
        out.extend(tail_vec);
        return Ok(Some(out));
    }
    Ok(None)
}

/// Extracts optional tuple slot labels from `ty` for witness pretty-printing.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Candidate tuple [`TypeId`].
///
/// # Returns
/// Optional vector of `Option<String>` slot label names.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn extract_tuple_labels(
    arena: &mut TypeArena,
    ty: TypeId,
) -> OlangResult<Option<Vec<Option<String>>>> {
    let root = resolve_non_private_aliases(arena, ty)?;
    if let Ty::Tuple(slots) = arena.get(root)?.clone() {
        return Ok(Some(
            slots
                .into_iter()
                .map(|(lbl, _)| lbl.map(|l| l.as_str().to_owned()))
                .collect(),
        ));
    }
    Ok(None)
}

/// Formats a [`HeadToken`] witness string from its `child_args` sub-witnesses for exhaustiveness diagnostics.
///
/// # Arguments
/// * `tok` - Missing [`HeadToken`].
/// * `child_args` - Sub-column witness strings (`len == head_token_arity(tok)`).
/// * `tuple_labels` - Optional OCaml 5.4 tuple slot labels.
///
/// # Returns
/// Formatted OCaml constructor witness (`"Blue"`, `"None"`, `"'a'"`, `"{ a = false; b = false }"`).
fn format_head_witness(
    tok: &HeadToken,
    child_args: &[String],
    tuple_labels: Option<&[Option<String>]>,
) -> String {
    let first = child_args.first().map_or("_", String::as_str);
    match tok {
        HeadToken::Bool(b) => b.to_string(),
        HeadToken::Unit
        | HeadToken::Array(_)
        | HeadToken::IntRange { .. }
        | HeadToken::Scalar(_) => String::from("()"),
        HeadToken::CharRange { lo, hi } => format_char_range_witness(*lo, *hi),
        HeadToken::Nil => String::from("[]"),
        HeadToken::Cons => format!("({first} :: _)"),
        HeadToken::Variant { name, arity: 0 } => name.clone(),
        HeadToken::Variant { name, .. } => format!("{name} {first}"),
        HeadToken::PolyTag { tag, arity: 0 } => format!("`{tag}"),
        HeadToken::PolyTag { tag, .. } => format!("`{tag} {first}"),
        HeadToken::Tuple(n) => {
            let elems: Vec<String> = (0..*n)
                .map(|i| {
                    let val = child_args.get(i).map_or("_", String::as_str);
                    if let Some(Some(lbl)) = tuple_labels.and_then(|ls| ls.get(i)) {
                        format!("~{lbl}:{val}")
                    } else {
                        val.to_owned()
                    }
                })
                .collect();
            format!("({})", elems.join(", "))
        }
        HeadToken::Record(names) => {
            let fields: Vec<String> = names
                .iter()
                .enumerate()
                .map(|(i, fname)| {
                    let v = child_args.get(i).map_or("_", String::as_str);
                    format!("{fname} = {v}")
                })
                .collect();
            format!("{{ {} }}", fields.join("; "))
        }
    }
}

/// Picks a readable OCaml character literal witness inside `lo..=hi` (preferring `'a'`, `'_'`, `'0'`, `'A'`).
///
/// # Arguments
/// * `lo` - Inclusive lower byte bound.
/// * `hi` - Inclusive upper byte bound.
///
/// # Returns
/// Valid OCaml character literal string (`"'a'"`, `"'_'"`, `"'\\000'"`).
fn format_char_range_witness(lo: u8, hi: u8) -> String {
    let chosen = (*b"a_0A")
        .into_iter()
        .find(|&pref| (lo..=hi).contains(&pref))
        .unwrap_or(lo);
    match chosen {
        b'\'' => String::from("'\\''"),
        b'\\' => String::from("'\\\\'"),
        b'\n' => String::from("'\\n'"),
        b'\r' => String::from("'\\r'"),
        b'\t' => String::from("'\\t'"),
        b' '..=b'~' => format!("'{}'", char::from(chosen)),
        _ => format!("'\\{chosen:03}'"),
    }
}

/// Ranks character intervals `lo..=hi` so readable witness characters (`'a'`, `'_'`, `'0'`, `'A'`)
/// are tried ahead of control bytes during uncovered-witness synthesis.
///
/// # Arguments
/// * `lo` - Inclusive lower byte bound.
/// * `hi` - Inclusive upper byte bound.
///
/// # Returns
/// Priority key (`0` highest .. `3` lowest).
fn char_witness_priority(lo: u8, hi: u8) -> u8 {
    if (lo..=hi).contains(&b'a') {
        0_u8
    } else if (lo..=hi).contains(&b'_') || (lo..=hi).contains(&b'0') || (lo..=hi).contains(&b'A') {
        1_u8
    } else if hi >= b' ' && lo <= b'~' {
        2_u8
    } else {
        3_u8
    }
}

/// Computes the complete inhabited constructor signature of `ty` if `ty` is a finite closed type!
///
/// Includes partitioned 8-bit character intervals (`0..=255` on [`PrimTy::Char`]) and prunes
/// provably uninhabited GADT constructors under active `arena` equations via [`is_ctor_inhabited`].
/// Returns `Ok(None)` for infinite/open types (`int`, `float`, `string`, `array`, `exn`, `[> ...]`).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Scrutinee column [`TypeId`].
/// * `matrix` - Active pattern matrix (used to partition `PrimTy::Char` along column-0 endpoints).
///
/// # Returns
/// `Ok(Some(tokens))` for closed finite types, `Ok(None)` for open/infinite types.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn complete_type_signature(
    arena: &mut TypeArena,
    ty: TypeId,
    matrix: &[Vec<NormPat>],
) -> OlangResult<Option<Vec<HeadToken>>> {
    let root = resolve_non_private_aliases(arena, ty)?;
    match arena.get(root)?.clone() {
        Ty::Prim(PrimTy::Unit) => Ok(Some(vec![HeadToken::Unit])),
        Ty::Prim(PrimTy::Bool) => Ok(Some(vec![HeadToken::Bool(false), HeadToken::Bool(true)])),
        Ty::Prim(PrimTy::Char) => {
            let mut parts = split_char_interval(0, u8::MAX, matrix);
            parts.sort_by_key(|&(lo, hi)| char_witness_priority(lo, hi));
            Ok(Some(
                parts
                    .into_iter()
                    .map(|(lo, hi)| HeadToken::CharRange { lo, hi })
                    .collect(),
            ))
        }
        Ty::Tuple(slots) => Ok(Some(vec![HeadToken::Tuple(slots.len())])),
        Ty::Constr { stamp, .. } => {
            if stamp == builtin_stamps::LIST {
                return Ok(Some(vec![HeadToken::Nil, HeadToken::Cons]));
            }
            if let Some(decl) = arena.get_type_decl(stamp).cloned() {
                match decl.kind {
                    SemTypeKind::Variant(ctors) => {
                        let mut inhabited = Vec::new();
                        for c in &ctors {
                            if is_ctor_inhabited(arena, c, root)? {
                                let arity = usize::from(!matches!(c.payload, CtorPayload::Nullary));
                                inhabited.push(HeadToken::Variant {
                                    name: c.name.clone(),
                                    arity,
                                });
                            }
                        }
                        return Ok(Some(inhabited));
                    }
                    SemTypeKind::Record(fields) => {
                        let names = fields.into_iter().map(|f| f.name).collect();
                        return Ok(Some(vec![HeadToken::Record(names)]));
                    }
                    SemTypeKind::Alias(_)
                    | SemTypeKind::Abstract
                    | SemTypeKind::Open
                    | SemTypeKind::External(_) => {
                        return Ok(None);
                    }
                }
            }
            Ok(None)
        }
        Ty::PolyVariant(rid) => {
            let (_, row) = arena.repr_poly_row(rid)?;
            if matches!(row.kind, PolyVariantKind::Exact | PolyVariantKind::Closed) {
                let toks = row
                    .tags
                    .iter()
                    .map(|(tag, spec)| HeadToken::PolyTag {
                        tag: tag.clone(),
                        arity: usize::from(!matches!(spec, PolyTagSpec::Nullary)),
                    })
                    .collect();
                return Ok(Some(toks));
            }
            Ok(None)
        }
        Ty::Var(_)
        | Ty::Prim(
            PrimTy::Int
            | PrimTy::Int32
            | PrimTy::Int64
            | PrimTy::Nativeint
            | PrimTy::Float
            | PrimTy::String
            | PrimTy::Bytes
            | PrimTy::Exn,
        )
        | Ty::Arrow { .. }
        | Ty::ModArrow { .. }
        | Ty::Skolem(_)
        | Ty::Poly(_)
        | Ty::Object(_)
        | Ty::Package { .. } => Ok(None),
    }
}

/// Previews the first sub-column [`TypeId`] of `head_ty` specialized on `tok`, rolling back any
/// speculative GADT equations immediately.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `head_ty` - Parent column [`TypeId`].
/// * `tok` - Constructor [`HeadToken`].
///
/// # Returns
/// First sub-column [`TypeId`] (falling back to `head_ty`).
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn preview_first_sub_ty(
    arena: &mut TypeArena,
    head_ty: TypeId,
    tok: &HeadToken,
) -> OlangResult<TypeId> {
    let snap = arena.snapshot();
    let res = specialize_column_types(arena, head_ty, tok);
    arena.rollback(snap);
    Ok(match res? {
        SpecializedColumn::Inhabited(sub_tys) => sub_tys.first().copied().unwrap_or(head_ty),
        SpecializedColumn::Uninhabited => head_ty,
    })
}

/// Extracts the first type argument of a single-parameter container (`list`, `array`, `Lazy.t`),
/// falling back to `col_ty`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `col_ty` - Container [`TypeId`].
///
/// # Returns
/// First type argument [`TypeId`] or `col_ty`.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn unwrap_first_constr_arg(arena: &mut TypeArena, col_ty: TypeId) -> OlangResult<TypeId> {
    let root = resolve_non_private_aliases(arena, col_ty)?;
    if let Ty::Constr { args, .. } = arena.get(root)?.clone() {
        Ok(args.first().copied().unwrap_or(col_ty))
    } else {
        Ok(col_ty)
    }
}

/// Specializes `head_ty` on `tok`, binding active GADT constructor equations in `arena` across remaining columns.
///
/// Callers must hold a [`TypeArena::snapshot`] and roll it back after inspecting the specialized
/// sub-matrix.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `head_ty` - Scrutinee column-0 [`TypeId`].
/// * `tok` - Specialized [`HeadToken`].
///
/// # Returns
/// [`SpecializedColumn::Inhabited`] with sub-column types, or [`SpecializedColumn::Uninhabited`].
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn specialize_column_types(
    arena: &mut TypeArena,
    head_ty: TypeId,
    tok: &HeadToken,
) -> OlangResult<SpecializedColumn> {
    let root = resolve_non_private_aliases(arena, head_ty)?;
    let unit_ty = arena.alloc(Ty::Prim(PrimTy::Unit));
    match tok {
        HeadToken::Bool(_)
        | HeadToken::Unit
        | HeadToken::Nil
        | HeadToken::CharRange { .. }
        | HeadToken::IntRange { .. }
        | HeadToken::Scalar(_) => Ok(SpecializedColumn::Inhabited(Vec::new())),
        HeadToken::Tuple(n) => {
            if let Ty::Tuple(slots) = arena.get(root)?.clone()
                && slots.len() == *n
            {
                return Ok(SpecializedColumn::Inhabited(
                    slots.into_iter().map(|(_, t)| t).collect(),
                ));
            }
            Ok(SpecializedColumn::Inhabited(vec![unit_ty; *n]))
        }
        HeadToken::Record(_) => Ok(SpecializedColumn::Inhabited(
            extract_record_fields(arena, root)?
                .into_iter()
                .flatten()
                .map(|(_, t)| t)
                .collect(),
        )),
        HeadToken::Cons => {
            let elem = if let Ty::Constr { args, .. } = arena.get(root)?.clone() {
                args.into_iter().next().unwrap_or(unit_ty)
            } else {
                unit_ty
            };
            Ok(SpecializedColumn::Inhabited(vec![elem, root]))
        }
        HeadToken::Variant { name, arity } => {
            specialize_variant_column(arena, root, name, *arity, unit_ty)
        }
        HeadToken::PolyTag { tag, arity } => {
            if *arity == 0 {
                return Ok(SpecializedColumn::Inhabited(Vec::new()));
            }
            if let Ty::PolyVariant(rid) = arena.get(root)?.clone() {
                let (_, r) = arena.repr_poly_row(rid)?;
                if let Some(spec) = r.tags.get(tag) {
                    match spec {
                        PolyTagSpec::Nullary => {
                            return Ok(SpecializedColumn::Inhabited(vec![unit_ty; *arity]));
                        }
                        PolyTagSpec::Single(p) => {
                            return Ok(SpecializedColumn::Inhabited(vec![*p]));
                        }
                        PolyTagSpec::Conjunctive { payloads, .. } => {
                            let first_p = payloads.first().copied().unwrap_or(unit_ty);
                            return Ok(SpecializedColumn::Inhabited(vec![first_p]));
                        }
                    }
                }
            }
            Ok(SpecializedColumn::Inhabited(vec![unit_ty; *arity]))
        }
        HeadToken::Array(n) => {
            let elem = if let Ty::Constr { args, .. } = arena.get(root)?.clone() {
                args.into_iter().next().unwrap_or(unit_ty)
            } else {
                unit_ty
            };
            Ok(SpecializedColumn::Inhabited(vec![elem; *n]))
        }
    }
}

/// Specializes a variant/GADT column `root` on constructor `name`, binding GADT equations in `arena`
/// and packaging tuple or `$inline_record` sub-column types.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `root` - Canonical column-0 [`TypeId`].
/// * `name` - Variant constructor name.
/// * `arity` - Sub-pattern arity (`0` or `1`).
/// * `unit_ty` - Fallback `unit` [`TypeId`].
///
/// # Returns
/// [`SpecializedColumn`] indicating inhabitability and sub-column [`TypeId`]s.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn specialize_variant_column(
    arena: &mut TypeArena,
    root: TypeId,
    name: &str,
    arity: usize,
    unit_ty: TypeId,
) -> OlangResult<SpecializedColumn> {
    if let Ty::Constr { stamp, .. } = arena.get(root)?.clone()
        && let Some(decl) = arena.get_type_decl(stamp).cloned()
        && let SemTypeKind::Variant(ctors) = decl.kind
    {
        let Some(ctor) = ctors.iter().find(|c| c.name == name) else {
            return Ok(SpecializedColumn::Uninhabited);
        };
        let Some(inst_payload) = instantiate_and_unify_ctor_speculative(arena, ctor, root)? else {
            return Ok(SpecializedColumn::Uninhabited);
        };
        if arity == 0 {
            return Ok(SpecializedColumn::Inhabited(Vec::new()));
        }
        return Ok(SpecializedColumn::Inhabited(vec![
            payload_to_sub_column_ty(arena, inst_payload, unit_ty),
        ]));
    }
    if arity == 0 {
        Ok(SpecializedColumn::Inhabited(Vec::new()))
    } else {
        Ok(SpecializedColumn::Inhabited(vec![root; arity]))
    }
}

/// Resolves a variant constructor argument's sub-column [`TypeId`], falling back to ununified payload on `.` arms.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `col_ty` - Scrutinee column [`TypeId`].
/// * `name` - Constructor name.
///
/// # Returns
/// Resolved payload sub-column [`TypeId`] (falling back to `col_ty` for open/non-variant types).
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn lower_variant_arg_sub_ty(
    arena: &mut TypeArena,
    col_ty: TypeId,
    name: &str,
) -> OlangResult<TypeId> {
    let root = resolve_non_private_aliases(arena, col_ty)?;
    let unit_ty = arena.alloc(Ty::Prim(PrimTy::Unit));
    if let Ty::Constr { stamp, .. } = arena.get(root)?.clone()
        && let Some(decl) = arena.get_type_decl(stamp).cloned()
        && let SemTypeKind::Variant(ctors) = decl.kind
        && let Some(ctor) = ctors.iter().find(|c| c.name == name)
    {
        if let Some(inst_payload) = instantiate_and_unify_ctor_speculative(arena, ctor, root)? {
            return Ok(payload_to_sub_column_ty(arena, inst_payload, unit_ty));
        }
        let inst =
            crate::gadts::instantiate_ctor_expr(arena, ctor, crate::gadts::SPECULATIVE_LEVEL)?;
        return Ok(payload_to_sub_column_ty(arena, inst.payload, unit_ty));
    }
    Ok(col_ty)
}

/// Packages an instantiated [`CtorPayload`] into its single flattened Maranget sub-column [`TypeId`].
///
/// Inline records preserve their substituted GADT field types inside a `$inline_record` [`Ty::Constr`]
/// carrier paired with `first_f.owner_stamp`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `payload` - Instantiated [`CtorPayload`].
/// * `unit_ty` - Fallback `unit` [`TypeId`].
///
/// # Returns
/// Sub-column [`TypeId`].
fn payload_to_sub_column_ty(
    arena: &mut TypeArena,
    payload: CtorPayload,
    unit_ty: TypeId,
) -> TypeId {
    match payload {
        CtorPayload::Nullary => unit_ty,
        CtorPayload::Tuple(ts) => {
            if let [single] = ts.as_slice() {
                *single
            } else {
                let slots: Vec<_> = ts.into_iter().map(|t| (None, t)).collect();
                arena.alloc(Ty::Tuple(slots))
            }
        }
        CtorPayload::InlineRecord(ifields) => {
            let field_tys: Vec<TypeId> = ifields.iter().map(|f| f.field_ty).collect();
            ifields.first().map_or(unit_ty, |first_f| {
                arena.alloc(Ty::Constr {
                    stamp: first_f.owner_stamp,
                    display_name: String::from("$inline_record"),
                    args: field_tys,
                })
            })
        }
    }
}

/// Splits character interval `lo..=hi` (`lo <= hi`) into disjoint `(seg_lo, seg_hi)` parts along `matrix` cuts.
///
/// # Arguments
/// * `lo` - Inclusive lower byte bound.
/// * `hi` - Inclusive upper byte bound (`lo <= hi`).
/// * `matrix` - Active pattern matrix.
///
/// # Returns
/// Ordered non-overlapping `(seg_lo, seg_hi)` vector partitioning `lo..=hi`.
fn split_char_interval(lo: u8, hi: u8, matrix: &[Vec<NormPat>]) -> Vec<(u8, u8)> {
    let mut cuts = BTreeSet::new();
    cuts.insert(lo);
    for row_first in matrix.iter().filter_map(|r| r.first()) {
        collect_char_cuts(row_first, lo, hi, &mut cuts);
    }
    let sorted: Vec<u8> = cuts.into_iter().collect();
    let mut out = Vec::with_capacity(sorted.len());
    for (idx, &seg_lo) in sorted.iter().enumerate() {
        let seg_hi = sorted
            .get(idx.saturating_add(1))
            .map_or(hi, |next_lo| next_lo.saturating_sub(1));
        out.push((seg_lo, seg_hi));
    }
    out
}

/// Collects character interval boundary cut-points inside `(q_lo..=q_hi)` from `pat`.
///
/// # Arguments
/// * `pat` - Column-0 [`NormPat`].
/// * `q_lo` - Query lower byte bound.
/// * `q_hi` - Query upper byte bound.
/// * `cuts` - Destination cut-point set.
fn collect_char_cuts(pat: &NormPat, q_lo: u8, q_hi: u8, cuts: &mut BTreeSet<u8>) {
    match pat {
        NormPat::Or(l, r) => {
            collect_char_cuts(l, q_lo, q_hi, cuts);
            collect_char_cuts(r, q_lo, q_hi, cuts);
        }
        NormPat::Constructed(HeadToken::CharRange { lo: r_lo, hi: r_hi }, _) => {
            if *r_lo > q_lo && *r_lo <= q_hi {
                cuts.insert(*r_lo);
            }
            if *r_hi >= q_lo && *r_hi < q_hi {
                cuts.insert(r_hi.saturating_add(1));
            }
        }
        NormPat::Empty
        | NormPat::Wildcard
        | NormPat::Constructed(
            HeadToken::Bool(_)
            | HeadToken::Unit
            | HeadToken::Variant { .. }
            | HeadToken::Nil
            | HeadToken::Cons
            | HeadToken::PolyTag { .. }
            | HeadToken::Tuple(_)
            | HeadToken::Record(_)
            | HeadToken::Array(_)
            | HeadToken::IntRange { .. }
            | HeadToken::Scalar(_),
            _,
        ) => {}
    }
}

/// Splits integer interval `lo..=hi` (`lo <= hi`) into disjoint [`HeadToken::IntRange`] parts along `matrix` cuts.
///
/// # Arguments
/// * `lo` - Inclusive lower integer bound.
/// * `hi` - Inclusive upper integer bound (`lo <= hi`).
/// * `suffix` - Integer literal width suffix.
/// * `matrix` - Active pattern matrix.
///
/// # Returns
/// Ordered non-overlapping [`HeadToken::IntRange`] vector partitioning `lo..=hi`.
fn split_int_interval(
    lo: i128,
    hi: i128,
    suffix: IntSuffixKind,
    matrix: &[Vec<NormPat>],
) -> Vec<HeadToken> {
    let mut cuts = BTreeSet::new();
    cuts.insert(lo);
    for row_first in matrix.iter().filter_map(|r| r.first()) {
        collect_int_cuts(row_first, lo, hi, suffix, &mut cuts);
    }
    let sorted: Vec<i128> = cuts.into_iter().collect();
    let mut out = Vec::with_capacity(sorted.len());
    for (idx, &seg_lo) in sorted.iter().enumerate() {
        let seg_hi = sorted
            .get(idx.saturating_add(1))
            .map_or(hi, |next_lo| next_lo.saturating_sub(1));
        out.push(HeadToken::IntRange {
            lo: seg_lo,
            hi: seg_hi,
            suffix,
        });
    }
    out
}

/// Collects integer interval boundary cut-points inside `(q_lo..=q_hi)` from `pat`.
///
/// # Arguments
/// * `pat` - Column-0 [`NormPat`].
/// * `q_lo` - Query lower integer bound.
/// * `q_hi` - Query upper integer bound.
/// * `suffix` - Target [`IntSuffixKind`].
/// * `cuts` - Destination cut-point set.
fn collect_int_cuts(
    pat: &NormPat,
    q_lo: i128,
    q_hi: i128,
    suffix: IntSuffixKind,
    cuts: &mut BTreeSet<i128>,
) {
    match pat {
        NormPat::Or(l, r) => {
            collect_int_cuts(l, q_lo, q_hi, suffix, cuts);
            collect_int_cuts(r, q_lo, q_hi, suffix, cuts);
        }
        NormPat::Constructed(
            HeadToken::IntRange {
                lo: r_lo,
                hi: r_hi,
                suffix: r_suf,
            },
            _,
        ) => {
            if *r_suf == suffix {
                if *r_lo > q_lo && *r_lo <= q_hi {
                    cuts.insert(*r_lo);
                }
                if *r_hi >= q_lo && *r_hi < q_hi {
                    cuts.insert(r_hi.saturating_add(1));
                }
            }
        }
        NormPat::Empty
        | NormPat::Wildcard
        | NormPat::Constructed(
            HeadToken::Bool(_)
            | HeadToken::Unit
            | HeadToken::Variant { .. }
            | HeadToken::Nil
            | HeadToken::Cons
            | HeadToken::PolyTag { .. }
            | HeadToken::Tuple(_)
            | HeadToken::Record(_)
            | HeadToken::Array(_)
            | HeadToken::CharRange { .. }
            | HeadToken::Scalar(_),
            _,
        ) => {}
    }
}

/// Reports whether row head token `row_tok` covers elementary target token `target`.
///
/// Because `target` is always pre-split along `matrix`'s column-0 boundaries, interval containment
/// (`r_lo <= t_lo && t_hi <= r_hi`) is exact!
///
/// # Arguments
/// * `row_tok` - [`HeadToken`] from a row of `matrix`.
/// * `target` - Elementary target [`HeadToken`] being specialized.
///
/// # Returns
/// `true` if `row_tok` matches every value represented by `target`.
fn head_token_covers(row_tok: &HeadToken, target: &HeadToken) -> bool {
    match (row_tok, target) {
        (
            HeadToken::CharRange { lo: r_lo, hi: r_hi },
            HeadToken::CharRange { lo: t_lo, hi: t_hi },
        ) => *r_lo <= *t_lo && *t_hi <= *r_hi,
        (
            HeadToken::IntRange {
                lo: r_lo,
                hi: r_hi,
                suffix: r_s,
            },
            HeadToken::IntRange {
                lo: t_lo,
                hi: t_hi,
                suffix: t_s,
            },
        ) => r_s == t_s && *r_lo <= *t_lo && *t_hi <= *r_hi,
        (
            HeadToken::Bool(_)
            | HeadToken::Unit
            | HeadToken::Variant { .. }
            | HeadToken::Nil
            | HeadToken::Cons
            | HeadToken::PolyTag { .. }
            | HeadToken::Tuple(_)
            | HeadToken::Record(_)
            | HeadToken::Array(_)
            | HeadToken::CharRange { .. }
            | HeadToken::IntRange { .. }
            | HeadToken::Scalar(_),
            _,
        ) => row_tok == target,
    }
}

/// Collects all distinct [`HeadToken`]s appearing in column 0 of `matrix`.
///
/// # Arguments
/// * `matrix` - Pattern matrix.
///
/// # Returns
/// Ordered set of [`HeadToken`]s.
fn collect_column0_heads(matrix: &[Vec<NormPat>]) -> BTreeSet<HeadToken> {
    let mut out = BTreeSet::new();
    for first in matrix.iter().filter_map(|r| r.first()) {
        collect_pat_heads(first, &mut out);
    }
    out
}

/// Recursively collects [`HeadToken`]s from a [`NormPat`] (descending into `Or`).
///
/// # Arguments
/// * `p` - [`NormPat`].
/// * `out` - Output [`HeadToken`] set.
fn collect_pat_heads(p: &NormPat, out: &mut BTreeSet<HeadToken>) {
    match p {
        NormPat::Empty | NormPat::Wildcard => {}
        NormPat::Or(l, r) => {
            collect_pat_heads(l, out);
            collect_pat_heads(r, out);
        }
        NormPat::Constructed(tok, _) => {
            out.insert(tok.clone());
        }
    }
}

/// Specializes `matrix` on elementary column-0 constructor `target` (`S(c, P)` in Maranget's algorithm).
///
/// # Arguments
/// * `matrix` - Input pattern rows.
/// * `target` - Elementary constructor [`HeadToken`].
///
/// # Returns
/// Specialized matrix.
fn specialize_matrix(matrix: &[Vec<NormPat>], target: &HeadToken) -> Vec<Vec<NormPat>> {
    let mut out = Vec::new();
    let arity = head_token_arity(target);
    for (head, tail) in matrix.iter().filter_map(|r| r.split_first()) {
        specialize_row(head, tail, target, arity, &mut out);
    }
    out
}

/// Expands a single row `(head, tail)` during `S(c, P)` specialization.
///
/// # Arguments
/// * `head` - Column-0 [`NormPat`].
/// * `tail` - Remaining row columns.
/// * `target` - Elementary target [`HeadToken`].
/// * `arity` - Sub-pattern count of `target`.
/// * `out` - Output specialized rows.
fn specialize_row(
    head: &NormPat,
    tail: &[NormPat],
    target: &HeadToken,
    arity: usize,
    out: &mut Vec<Vec<NormPat>>,
) {
    match head {
        NormPat::Empty => {}
        NormPat::Wildcard => {
            let mut r = vec![NormPat::Wildcard; arity];
            r.extend_from_slice(tail);
            out.push(r);
        }
        NormPat::Or(l, r) => {
            specialize_row(l, tail, target, arity, out);
            specialize_row(r, tail, target, arity, out);
        }
        NormPat::Constructed(tok, args) => {
            if head_token_covers(tok, target) {
                let mut r = args.clone();
                r.extend_from_slice(tail);
                out.push(r);
            }
        }
    }
}

/// Computes the default matrix `D(P)` retaining rows whose column 0 is a wildcard.
///
/// # Arguments
/// * `matrix` - Input pattern matrix.
///
/// # Returns
/// Default matrix with column 0 removed.
fn default_matrix(matrix: &[Vec<NormPat>]) -> Vec<Vec<NormPat>> {
    let mut out = Vec::new();
    for (head, tail) in matrix.iter().filter_map(|r| r.split_first()) {
        default_row(head, tail, &mut out);
    }
    out
}

/// Expands one row during `D(P)` default matrix construction.
///
/// # Arguments
/// * `head` - Column-0 [`NormPat`].
/// * `tail` - Remaining columns.
/// * `out` - Output rows.
fn default_row(head: &NormPat, tail: &[NormPat], out: &mut Vec<Vec<NormPat>>) {
    match head {
        NormPat::Wildcard => out.push(tail.to_vec()),
        NormPat::Or(l, r) => {
            default_row(l, tail, out);
            default_row(r, tail, out);
        }
        NormPat::Empty | NormPat::Constructed(_, _) => {}
    }
}

/// Returns the sub-pattern column arity of `tok`.
///
/// # Arguments
/// * `tok` - [`HeadToken`].
///
/// # Returns
/// Sub-pattern count.
const fn head_token_arity(tok: &HeadToken) -> usize {
    match tok {
        HeadToken::Bool(_)
        | HeadToken::Unit
        | HeadToken::Nil
        | HeadToken::CharRange { .. }
        | HeadToken::IntRange { .. }
        | HeadToken::Scalar(_) => 0,
        HeadToken::Cons => 2,
        HeadToken::Variant { arity, .. } | HeadToken::PolyTag { arity, .. } => *arity,
        HeadToken::Tuple(n) | HeadToken::Array(n) => *n,
        HeadToken::Record(names) => names.len(),
    }
}

/// Builds a `field_name -> TypeId` map if `ty` resolves to a record or `$inline_record` type.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Candidate column [`TypeId`].
///
/// # Returns
/// Map from field name to instantiated [`TypeId`].
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn extract_record_field_map(
    arena: &mut TypeArena,
    ty: TypeId,
) -> OlangResult<BTreeMap<String, TypeId>> {
    Ok(extract_record_fields(arena, ty)?
        .unwrap_or_default()
        .into_iter()
        .collect())
}

/// Extracts canonical ordered `(field_name, instantiated_field_ty)` pairs if `ty` resolves to a
/// nominal record or `$inline_record` carrier type.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Candidate column [`TypeId`].
///
/// # Returns
/// `Ok(Some(fields))` when `ty` is a record (after expanding public aliases), or `Ok(None)` otherwise.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn extract_record_fields(
    arena: &mut TypeArena,
    ty: TypeId,
) -> OlangResult<Option<Vec<(String, TypeId)>>> {
    let root = resolve_non_private_aliases(arena, ty)?;
    let Ty::Constr {
        stamp,
        display_name,
        args,
    } = arena.get(root)?.clone()
    else {
        return Ok(None);
    };
    let Some((param_vars, SemTypeKind::Record(dfields))) = arena
        .get_type_decl(stamp)
        .map(|d| (d.param_vars.clone(), d.kind.clone()))
    else {
        return Ok(None);
    };
    if display_name == "$inline_record" {
        return Ok(Some(
            dfields
                .into_iter()
                .zip(args)
                .map(|(f, aty)| (f.name, aty))
                .collect(),
        ));
    }
    let mut subst = BTreeMap::new();
    for (&pv, &at) in param_vars.iter().zip(args.iter()) {
        subst.insert(pv, at);
    }
    let mut pm = BTreeMap::new();
    let mut om = BTreeMap::new();
    let mut out = Vec::with_capacity(dfields.len());
    for f in dfields {
        let fty = arena.substitute_vars(f.field_ty, &subst, &mut pm, &mut om)?;
        out.push((f.name, fty));
    }
    Ok(Some(out))
}
