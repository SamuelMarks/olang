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

/// Surface-pattern to NormPat lowering, GADT head equations, and usefulness entrypoints.
mod normalize;
/// Maranget matrix specialization, uncovered witness synthesis, and interval splitting.
mod usefulness;

use crate::checker::TypeChecker;
use crate::gadts::resolve_non_private_aliases;
use crate::types::PrimTy;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeId;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_error::warnings::OcamlWarningNumber;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::AttrPayload;
use olang_syntax::ast::Attribute;
use olang_syntax::ast::ClosedFlag;
use olang_syntax::ast::Constant;
use olang_syntax::ast::ConstructorHead;
use olang_syntax::ast::Expr;
use olang_syntax::ast::MatchArm;
use olang_syntax::ast::MatchRhs;
use olang_syntax::ast::Pattern;
use olang_syntax::ast::RecordPatField;
use olang_syntax::ast::StructItem;
use olang_syntax::lexer::IntSuffix;
use olang_types::compiler::LabelIdent;
use olang_types::compiler::PatId;
use olang_types::compiler::UpperIdent;
use olang_types::span::SourceSpan;

use self::normalize::{
    extract_record_fields_with_env, is_useful, lower_norm_pat, project_tuple_pat_items,
    resolve_projected_tuple_slots,
};
use self::usefulness::{
    extract_record_field_map, find_uncovered_witness, preview_first_sub_ty, unwrap_first_constr_arg,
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
