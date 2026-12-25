// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! OCaml 5 `[@tail_mod_cons]` (TMC) destination-passing transformation and W71/W72 diagnostics.
//!
//! Transforms single and mutually recursive `let[@tail_mod_cons] rec` SCCs whose recursive calls
//! appear inside algebraic variant constructors (unqualified, module-qualified, and inline-record),
//! list `(::)`, tuples, or uniform boxed records—including across intermediate `let`, `if/else`,
//! `match`, and `;` sequence frames and across positional, `~labeled`, `?optional`, and
//! `(module M : S)` parameters—into `O(1)`-stack destination-passing companions
//! (`@<Unit>__tmc_dps_<fn>_<id>`), initializing write-once nursery holes with `tmc_init`
//! (`oml.store_init`) and emitting Warning 71 (`unused-tmc-attribute`) and Warning 72
//! (`tmc-breaks-tailcall`).

/// Destination-passing leaf lowering, SCC fixed-point productivity, W71/W72 diagnostics, and DPS/entry compilation.
mod dps_scc;

use std::collections::{BTreeMap, BTreeSet};

use olang_error::OlangResult;
use olang_mlir::builder::{AttrFlag, FunctionBuilder, HlomlType, MlirAttr, MlirType, SsaVal};
use olang_sema::types::{AtomicFieldFlag, UnboxedFlag};
use olang_syntax::ast::{
    AstArena, AttrPayload, Attribute, BoolLit, CallArg, Constant, ConstructorHead, Expr, MatchRhs,
    ParamLabel, Pattern, RecordExprField, StructItem,
};
use olang_types::{
    compiler::{ExprId, PatId},
    span::SourceSpan,
};

use crate::{
    CtorFlavor, LowerCtx,
    closure_lower::{ClosureParamSpec, lower_call_args_rtl, match_call_slot},
    pattern_compile::{collect_pattern_vars, has_dynamic_exn_stamp},
    value_name_str,
};

pub use self::dps_scc::{lower_tmc_leaf_expr, try_lower_tmc_rec_group};

/// Signature and symbol metadata for one active TMC peer inside a mutually recursive TMC SCC.
#[derive(Clone, Debug)]
pub struct ActiveTmcPeer {
    /// Formal call-slot descriptors (`Nolabel`, `Labeled`, `Optional`) including trailing `function` scrutinee.
    pub param_specs: Vec<ClosureParamSpec>,
    /// Lifted direct-return entry `func.func` symbol (`@Unit__rec_<fn>_<id>`).
    pub entry_sym: String,
    /// Lifted destination-passing `func.func` symbol (`@Unit__tmc_dps_<fn>_<id>`).
    pub dps_sym: String,
    /// Formal parameter [`MlirType`]s of `entry_sym`.
    pub entry_arg_tys: Vec<MlirType>,
    /// Formal parameter [`MlirType`]s of `dps_sym`.
    pub dps_arg_tys: Vec<MlirType>,
    /// Return [`MlirType`] of `entry_sym`.
    pub entry_ret_ty: MlirType,
}

/// Active destination-passing TMC lowering state installed on [`LowerCtx`] while compiling a TMC body.
#[derive(Clone, Debug)]
pub struct ActiveTmcContext {
    /// Source OCaml recursive binding identifier currently being lowered.
    pub fn_name: String,
    /// All peer function names in the enclosing `let rec` group (used to detect local lexical shadowing).
    pub all_peer_names: BTreeSet<String>,
    /// Active TMC peers in the enclosing mutually recursive SCC keyed by binding name.
    pub peers: BTreeMap<String, ActiveTmcPeer>,
    /// Prefix capture + peer-closure [`SsaVal`]s forwarded to `entry_sym` calls.
    pub entry_prefix_args: Vec<SsaVal>,
    /// Prefix capture (+ optional peer-closure) [`SsaVal`]s forwarded to `dps_sym` calls.
    pub dps_prefix_args: Vec<SsaVal>,
    /// Return [`MlirType`] of the currently lowering TMC function's `entry_sym`.
    pub entry_ret_ty: MlirType,
    /// Active destination `(dst_block, dst_field_idx)` inside `dps_sym` (`None` in `entry_sym`).
    pub dst: Option<(SsaVal, SsaVal)>,
    /// All [`ExprId`]s in tail context (including enclosing `match`/`if`/`let`/`sequence` frames).
    pub all_tail_ids: BTreeSet<ExprId>,
    /// Leaf tail [`ExprId`]s intercepted by [`lower_tmc_leaf_expr`].
    pub leaf_tail_ids: BTreeSet<ExprId>,
}

/// Heap block constructor flavor allocated by a TMC step.
#[derive(Clone, Copy)]
enum TmcBlockKind {
    /// Uniform boxed ADT or `(::)` block with `runtime_tag` (`hloml.construct_adt`).
    Adt {
        /// 0-based non-constant constructor tag (`0` for `(::)`).
        runtime_tag: i64,
    },
    /// Uniform tuple block (`hloml.construct_tuple`).
    Tuple,
    /// Uniform boxed non-flat-float, non-atomic record block (`hloml.construct_record`).
    Record,
}

/// Evaluatable field source inside a [`TmcBlockCall`].
#[derive(Clone)]
enum TmcFieldSlot {
    /// Explicit field/element expression.
    Expr(ExprId),
    /// Punned record or inline-record field `{ fname }` resolved from `ctx.val_env`.
    PunnedVar(String),
}

/// Extracted TMC block constructor decomposition `Block(slot_0, ..., slot_{rec_slot}, ..., slot_{m-1})`.
struct TmcBlockCall {
    /// Block allocation flavor (`Adt`, `Tuple`, or `Record`).
    kind: TmcBlockKind,
    /// Ordered payload slots in canonical runtime layout order.
    slots: Vec<TmcFieldSlot>,
    /// 0-based index in `slots` carrying the recursive TMC subexpression.
    rec_slot: usize,
    /// Recursive subexpression [`ExprId`] at `slots[rec_slot]`.
    rec_expr: ExprId,
    /// Any `[@tailcall]` attribute spans on non-selected sibling arguments broken by TMC selection.
    broken_tailcalls: Vec<SourceSpan>,
}

/// Outcome of decomposing a candidate TMC block constructor expression.
enum TmcExtractOutcome {
    /// Valid unambiguous TMC block constructor call.
    Valid(TmcBlockCall),
    /// Not a TMC-capable block constructor or zero recursive arguments.
    NonProductive,
    /// Multiple productive recursive arguments without unique `[@tail_mod_cons]` disambiguation.
    Ambiguous {
        /// Any `[@tailcall]` attribute spans inside the ambiguous constructor arguments.
        broken_tailcalls: Vec<SourceSpan>,
    },
}

/// Productivity classification of a single constructor argument expression (across intermediate frames).
enum TmcArgStatus {
    /// Argument contains `>= 1` unambiguous TMC recursive leaf call.
    Productive,
    /// Argument contains zero TMC recursive leaf calls.
    NonProductive,
    /// Argument contains an un-disambiguated multi-recursive constructor.
    Ambiguous {
        /// Any `[@tailcall]` attribute spans inside the ambiguous subexpression.
        broken_tailcalls: Vec<SourceSpan>,
    },
}

/// Checks whether `attrs` contains `[@tail_mod_cons]` or `[@ocaml.tail_mod_cons]`.
///
/// # Arguments
/// * `attrs` - Slice of AST [`Attribute`]s.
///
/// # Returns
/// `true` iff a TMC attribute is present.
#[must_use]
pub fn has_tmc_attr(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|a| {
        let n = a.name.as_str();
        n == "tail_mod_cons" || n == "ocaml.tail_mod_cons"
    })
}

/// Checks whether `expr_id` (or its callee node inside an application chain) carries `[@tail_mod_cons]`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - Candidate [`ExprId`].
///
/// # Returns
/// `true` when `expr_id` or an inner applied node is annotated with `[@tail_mod_cons]`.
fn expr_has_call_tmc_attr(ast: &AstArena, expr_id: ExprId) -> bool {
    ast.get(expr_id).is_ok_and(|node| {
        if let Expr::Attributed { attr, expr } = &node.kind {
            has_tmc_attr(std::slice::from_ref(attr)) || expr_has_call_tmc_attr(ast, *expr)
        } else if let Expr::Constraint { expr, .. }
        | Expr::Coerce { expr, .. }
        | Expr::Apply { func: expr, .. } = &node.kind
        {
            expr_has_call_tmc_attr(ast, *expr)
        } else {
            false
        }
    })
}

/// Checks whether an `[@tailcall]` [`AttrPayload`] requests a tail call (`Empty` or `true`).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `payload` - [`AttrPayload`] attached to `[@tailcall]`.
///
/// # Returns
/// `true` unless the payload explicitly specifies `false`.
fn tailcall_payload_is_positive(ast: &AstArena, payload: &AttrPayload) -> bool {
    let eid_opt = match payload {
        AttrPayload::Expr(eid) => Some(*eid),
        AttrPayload::Structure(items) => items.first().and_then(|&sid| {
            if let StructItem::Eval(eid) = ast.get(sid).ok()?.kind {
                Some(eid)
            } else {
                None
            }
        }),
        AttrPayload::Empty
        | AttrPayload::Signature(_)
        | AttrPayload::Type(_)
        | AttrPayload::Pattern { .. } => None,
    };
    !eid_opt.is_some_and(|eid| {
        matches!(
            ast.get(eid).map(|n| &n.kind),
            Ok(Expr::Constant(Constant::Bool(BoolLit::False)))
        )
    })
}

/// Finds any positive `[@tailcall]` / `[@ocaml.tailcall]` attribute span attached to `expr_id` or its callee.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - Candidate [`ExprId`].
///
/// # Returns
/// `Some(attr_span)` if a positive `[@tailcall]` annotation is present.
fn find_positive_tailcall_attr_span(ast: &AstArena, expr_id: ExprId) -> Option<SourceSpan> {
    let node = ast.get(expr_id).ok()?;
    if let Expr::Attributed { attr, expr } = &node.kind {
        let n = attr.name.as_str();
        if (n == "tailcall" || n == "ocaml.tailcall")
            && tailcall_payload_is_positive(ast, &attr.payload)
        {
            Some(attr.span)
        } else {
            find_positive_tailcall_attr_span(ast, *expr)
        }
    } else if let Expr::Constraint { expr, .. }
    | Expr::Coerce { expr, .. }
    | Expr::Apply { func: expr, .. } = &node.kind
    {
        find_positive_tailcall_attr_span(ast, *expr)
    } else {
        None
    }
}

/// Collects all positive `[@tailcall]` attribute spans anywhere inside tail leaves of `expr_id`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `all_peer_names` - Enclosing `let rec` peer names for shadowing checks.
/// * `expr_id` - Root [`ExprId`] of a non-selected or ambiguous constructor slot.
/// * `out` - Destination span vector.
fn collect_tailcall_spans_in_arg(
    ast: &AstArena,
    all_peer_names: &BTreeSet<String>,
    expr_id: ExprId,
    out: &mut Vec<SourceSpan>,
) {
    let mut sub_all = BTreeSet::new();
    let mut sub_leaves = BTreeSet::new();
    if collect_tail_exprs(ast, all_peer_names, expr_id, &mut sub_all, &mut sub_leaves).is_ok() {
        for lid in sub_all {
            if let Some(sp) = find_positive_tailcall_attr_span(ast, lid) {
                out.push(sp);
            }
        }
    }
}

/// Flattens curried applications `((f a) b)` into `(callee_expr_id, ordered_call_args)`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - Candidate application [`ExprId`].
///
/// # Returns
/// Pair `(head_expr_id, flattened_args)`.
fn flatten_apply_chain(ast: &AstArena, mut expr_id: ExprId) -> (ExprId, Vec<CallArg>) {
    let mut segments: Vec<Vec<CallArg>> = Vec::new();
    while let Ok(node) = ast.get(expr_id) {
        if let Expr::Attributed { expr, .. }
        | Expr::Constraint { expr, .. }
        | Expr::Coerce { expr, .. } = &node.kind
        {
            expr_id = *expr;
        } else if let Expr::Apply { func, args } = &node.kind {
            segments.push(args.clone());
            expr_id = *func;
        } else {
            break;
        }
    }
    let mut flat = Vec::new();
    for seg in segments.into_iter().rev() {
        flat.extend(seg);
    }
    (expr_id, flat)
}

/// Verifies statically that `args` saturates formal `specs` (supporting `~lbl`, `?opt`, and `(module M)`).
///
/// # Arguments
/// * `specs` - Formal [`ClosureParamSpec`] slice of the target TMC peer.
/// * `args` - Flattened [`CallArg`] slice at the call site.
///
/// # Returns
/// `true` iff every slot in `specs` is satisfied (or optional-erased) with zero extra arguments.
fn call_args_saturate_specs(specs: &[ClosureParamSpec], args: &[CallArg]) -> bool {
    let has_unlabeled = args.iter().any(|a| matches!(a.label, ParamLabel::Nolabel));
    let mut consumed = BTreeSet::new();
    for pspec in specs {
        match &pspec.label {
            ParamLabel::Nolabel => {
                let Some((idx, _)) = args
                    .iter()
                    .enumerate()
                    .find(|(i, a)| !consumed.contains(i) && matches!(a.label, ParamLabel::Nolabel))
                else {
                    return false;
                };
                let _ = consumed.insert(idx);
            }
            ParamLabel::Labeled(target) => {
                let Some((idx, _)) = args.iter().enumerate().find(|(i, a)| {
                    !consumed.contains(i)
                        && matches!(&a.label, ParamLabel::Labeled(l) if l.as_str() == target.as_str())
                }) else {
                    return false;
                };
                let _ = consumed.insert(idx);
            }
            ParamLabel::Optional(target) => {
                if let Some((idx, _)) = args.iter().enumerate().find(|(i, a)| {
                    !consumed.contains(i)
                        && matches!(
                            &a.label,
                            ParamLabel::Labeled(l) | ParamLabel::Optional(l)
                                if l.as_str() == target.as_str()
                        )
                }) {
                    let _ = consumed.insert(idx);
                } else if !has_unlabeled {
                    return false;
                }
            }
        }
    }
    consumed.len() == args.len()
}

/// Matches `expr_id` as a saturated direct call to any active TMC peer in `peers`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `peers` - Map `peer_name -> peer_entry` for candidate TMC peers.
/// * `get_specs` - Projections from `peer_entry` to its formal [`ClosureParamSpec`] slice.
/// * `expr_id` - Candidate call [`ExprId`].
///
/// # Returns
/// `Some((target_peer_name, peer_entry, flattened_call_args))` when `expr_id` is a direct saturated peer call.
fn match_direct_peer_call_with<'a, V, F>(
    ast: &AstArena,
    peers: &'a BTreeMap<String, V>,
    get_specs: F,
    expr_id: ExprId,
) -> Option<(String, &'a V, Vec<CallArg>)>
where
    F: FnOnce(&'a V) -> &'a [ClosureParamSpec],
{
    let (head_id, args) = flatten_apply_chain(ast, expr_id);
    if args.is_empty() {
        return None;
    }
    let head_node = ast.get(head_id).ok()?;
    if let Expr::Ident(q) = &head_node.kind
        && q.module_path.is_none()
    {
        let callee_name = value_name_str(&q.name);
        let entry = peers.get(&callee_name)?;
        if call_args_saturate_specs(get_specs(entry), &args) {
            return Some((callee_name, entry, args));
        }
    }
    None
}

/// Matches `expr_id` as a saturated direct call to any active TMC peer in `peer_specs`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `peer_specs` - Map `peer_name -> formal_param_specs` for candidate TMC peers.
/// * `expr_id` - Candidate call [`ExprId`].
///
/// # Returns
/// `Some((target_peer_name, flattened_call_args))` when `expr_id` is a direct saturated peer call.
fn match_direct_peer_call(
    ast: &AstArena,
    peer_specs: &BTreeMap<String, Vec<ClosureParamSpec>>,
    expr_id: ExprId,
) -> Option<(String, Vec<CallArg>)> {
    match_direct_peer_call_with(ast, peer_specs, Vec::as_slice, expr_id)
        .map(|(callee_name, _, args)| (callee_name, args))
}

/// Evaluates `call_args` right-to-left and permutes/wraps them into `specs` formal parameter order.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `specs` - Target peer's formal [`ClosureParamSpec`] slice.
/// * `call_args` - Flattened call-site [`CallArg`]s.
///
/// # Returns
/// Formal-order argument [`SsaVal`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on argument expression lowering failure.
fn evaluate_aligned_peer_call_args(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    specs: &[ClosureParamSpec],
    call_args: &[CallArg],
) -> OlangResult<Vec<SsaVal>> {
    let vals = lower_call_args_rtl(ctx, fb, call_args)?;
    let evaluated: Vec<(ParamLabel, SsaVal)> = call_args
        .iter()
        .zip(vals)
        .map(|(a, v)| (a.label.clone(), v))
        .collect();
    let has_unlabeled = call_args
        .iter()
        .any(|a| matches!(a.label, ParamLabel::Nolabel));
    let mut consumed = BTreeSet::new();
    let mut out = Vec::with_capacity(specs.len());
    let fallback_unit = SsaVal {
        id: 0,
        ty: MlirType::Hloml(HlomlType::Unit),
    };
    for pspec in specs {
        let slot_v = match_call_slot(fb, pspec, &evaluated, &mut consumed, has_unlabeled)
            .unwrap_or(fallback_unit);
        out.push(slot_v);
    }
    Ok(out)
}

/// Checks whether `pat_id` is a pure value pattern (neither `exception` nor `effect`).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Candidate [`PatId`].
///
/// # Returns
/// `Ok(true)` when `pat_id` has no top-level `exception` or `effect` handler wrapper.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn is_pure_value_arm_pat(ast: &AstArena, pat_id: PatId) -> OlangResult<bool> {
    Ok(!matches!(
        ast.get(pat_id)?.kind,
        Pattern::Exception(_) | Pattern::Effect { .. }
    ))
}

/// Collects `all_tail` and `leaf_tail` expressions reachable in tail position from `expr_id`.
///
/// Stops descending into sub-bodies that lexically shadow any identifier in `peer_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `peer_names` - Recursive peer identifiers in the enclosing `let rec` group.
/// * `expr_id` - Tail-position [`ExprId`].
/// * `all_tail` - Output set of all tail-context [`ExprId`]s.
/// * `leaf_tail` - Output set of leaf tail [`ExprId`]s.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn collect_tail_exprs(
    ast: &AstArena,
    peer_names: &BTreeSet<String>,
    expr_id: ExprId,
    all_tail: &mut BTreeSet<ExprId>,
    leaf_tail: &mut BTreeSet<ExprId>,
) -> OlangResult<()> {
    let _ = all_tail.insert(expr_id);
    let kind = ast.get(expr_id)?.kind.clone();
    match kind {
        Expr::Let { bindings, body, .. } => {
            let mut bound = BTreeSet::new();
            for lb in &bindings {
                collect_pattern_vars(ast, lb.pat, &mut bound)?;
            }
            if bound.iter().any(|b| peer_names.contains(b)) {
                let _ = leaf_tail.insert(expr_id);
            } else {
                collect_tail_exprs(ast, peer_names, body, all_tail, leaf_tail)?;
            }
        }
        Expr::Sequence { second, .. } => {
            collect_tail_exprs(ast, peer_names, second, all_tail, leaf_tail)?;
        }
        Expr::IfThenElse {
            then_br,
            else_br: Some(eb),
            ..
        } => {
            collect_tail_exprs(ast, peer_names, then_br, all_tail, leaf_tail)?;
            collect_tail_exprs(ast, peer_names, eb, all_tail, leaf_tail)?;
        }
        Expr::Match { arms, .. } => {
            let mut all_pure = true;
            for arm in &arms {
                if !is_pure_value_arm_pat(ast, arm.pat)? {
                    all_pure = false;
                }
            }
            if all_pure {
                for arm in &arms {
                    if let MatchRhs::Expr(rhs) = arm.rhs {
                        let mut arm_bound = BTreeSet::new();
                        collect_pattern_vars(ast, arm.pat, &mut arm_bound)?;
                        if arm_bound.iter().any(|b| peer_names.contains(b)) {
                            let _ = all_tail.insert(rhs);
                            let _ = leaf_tail.insert(rhs);
                        } else {
                            collect_tail_exprs(ast, peer_names, rhs, all_tail, leaf_tail)?;
                        }
                    }
                }
            } else {
                let _ = leaf_tail.insert(expr_id);
            }
        }
        Expr::Constraint { expr, .. }
        | Expr::Coerce { expr, .. }
        | Expr::Attributed { expr, .. } => {
            collect_tail_exprs(ast, peer_names, expr, all_tail, leaf_tail)?;
        }
        Expr::Ident(_)
        | Expr::Constant(_)
        | Expr::LetOp { .. }
        | Expr::LetLocalItem { .. }
        | Expr::Function(_)
        | Expr::Apply { .. }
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
        | Expr::IfThenElse { else_br: None, .. }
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
        | Expr::Extension { .. } => {
            let _ = leaf_tail.insert(expr_id);
        }
    }
    Ok(())
}

/// Peels `Expr::Attributed`, `Expr::Constraint`, and `Expr::Coerce` wrappers around `expr_id`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - Wrapped [`ExprId`].
///
/// # Returns
/// Innermost unwrapped [`ExprId`].
fn peel_wrappers(ast: &AstArena, mut expr_id: ExprId) -> ExprId {
    while let Ok(n) = ast.get(expr_id) {
        if let Expr::Attributed { expr, .. }
        | Expr::Constraint { expr, .. }
        | Expr::Coerce { expr, .. } = &n.kind
        {
            expr_id = *expr;
        } else {
            break;
        }
    }
    expr_id
}

/// Orders `fields` into canonical slot order `canonical_names`, producing [`TmcFieldSlot`]s.
///
/// # Arguments
/// * `canonical_names` - Ordered field names from the record or inline-record declaration.
/// * `fields` - Surface [`RecordExprField`] slice.
///
/// # Returns
/// `Some(ordered_slots)` when every canonical field is present, or `None`.
fn build_ordered_record_slots(
    canonical_names: &[String],
    fields: &[RecordExprField],
) -> Option<Vec<TmcFieldSlot>> {
    if canonical_names.is_empty() {
        return None;
    }
    let mut slots = Vec::with_capacity(canonical_names.len());
    for cname in canonical_names {
        let rf = fields.iter().find(|f| f.field.name.as_str() == cname)?;
        match rf.value {
            Some(eid) => slots.push(TmcFieldSlot::Expr(eid)),
            None => slots.push(TmcFieldSlot::PunnedVar(cname.clone())),
        }
    }
    Some(slots)
}

/// Extracts raw `(TmcBlockKind, Vec<TmcFieldSlot>)` from a boxed ADT, `(::)`, tuple, or record node.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `raw_expr_id` - Candidate block [`ExprId`].
///
/// # Returns
/// `Some((kind, slots))` when `raw_expr_id` constructs a uniform boxed heap block.
fn extract_raw_block_slots(
    ctx: &LowerCtx<'_>,
    raw_expr_id: ExprId,
) -> Option<(TmcBlockKind, Vec<TmcFieldSlot>)> {
    let expr_id = peel_wrappers(ctx.ast, raw_expr_id);
    let node = ctx.ast.get(expr_id).ok()?;
    if let Expr::Construct { ctor, arg } = &node.kind {
        match ctor {
            ConstructorHead::Cons(hd, tl) => Some((
                TmcBlockKind::Adt { runtime_tag: 0 },
                vec![TmcFieldSlot::Expr(*hd), TmcFieldSlot::Expr(*tl)],
            )),
            ConstructorHead::Named(qual) => {
                let cname = qual.name.as_str();
                if has_dynamic_exn_stamp(ctx, qual.module_path.as_ref(), cname) {
                    return None;
                }
                let sem_ty = ctx
                    .typed
                    .expr_types
                    .get(&expr_id)
                    .or_else(|| ctx.typed.expr_types.get(&raw_expr_id))
                    .copied();
                let desc = ctx.resolve_ctor_for_sem_ty(sem_ty, qual.module_path.as_ref(), cname)?;
                if desc.flavor != CtorFlavor::Adt
                    || desc.unboxed != UnboxedFlag::Boxed
                    || desc.arity == 0
                {
                    return None;
                }
                let aid = peel_wrappers(ctx.ast, (*arg)?);
                let arg_kind = &ctx.ast.get(aid).ok()?.kind;
                let slots = if !desc.inline_fields.is_empty() {
                    let Expr::Record {
                        base: None, fields, ..
                    } = arg_kind
                    else {
                        return None;
                    };
                    build_ordered_record_slots(&desc.inline_fields, fields)?
                } else if desc.arity > 1
                    && let Expr::Tuple(items) = arg_kind
                    && items.iter().all(|(lbl, _)| lbl.is_none())
                {
                    items
                        .iter()
                        .map(|(_, eid)| TmcFieldSlot::Expr(*eid))
                        .collect()
                } else {
                    vec![TmcFieldSlot::Expr(aid)]
                };
                Some((
                    TmcBlockKind::Adt {
                        runtime_tag: desc.runtime_tag,
                    },
                    slots,
                ))
            }
            ConstructorHead::Nil => None,
        }
    } else if let Expr::Tuple(items) = &node.kind
        && !items.is_empty()
    {
        Some((
            TmcBlockKind::Tuple,
            items
                .iter()
                .map(|(_, eid)| TmcFieldSlot::Expr(*eid))
                .collect(),
        ))
    } else if let Expr::Record {
        base: None, fields, ..
    } = &node.kind
        && !fields.is_empty()
    {
        let first_rf = fields.first()?;
        let fd = ctx
            .resolve_field_for_expr(expr_id, first_rf.field.name.as_str())
            .or_else(|| ctx.resolve_field_for_expr(raw_expr_id, first_rf.field.name.as_str()))?;
        if fd.unboxed != UnboxedFlag::Boxed || fd.is_flat_float {
            return None;
        }
        let has_atomic = fd.all_fields.iter().any(|fname| {
            ctx.resolve_field_for_expr(expr_id, fname)
                .is_some_and(|d| d.atomic == AtomicFieldFlag::Atomic)
        });
        if has_atomic {
            return None;
        }
        let slots = build_ordered_record_slots(&fd.all_fields, fields)?;
        Some((TmcBlockKind::Record, slots))
    } else {
        None
    }
}

/// Classifies whether a constructor field expression `feid` (possibly wrapping `let`/`if`/`match`/`;`)
/// reaches at least one unambiguous TMC call targeting `peer_specs`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `peer_specs` - Candidate TMC peer signature map.
/// * `all_peer_names` - All peer names in the `let rec` group (for lexical shadowing checks).
/// * `feid` - Field [`ExprId`] to inspect.
///
/// # Returns
/// [`TmcArgStatus`] indicating productivity or ambiguity.
fn classify_tmc_arg_expr(
    ctx: &LowerCtx<'_>,
    peer_specs: &BTreeMap<String, Vec<ClosureParamSpec>>,
    all_peer_names: &BTreeSet<String>,
    feid: ExprId,
) -> TmcArgStatus {
    let mut sub_all = BTreeSet::new();
    let mut sub_leaves = BTreeSet::new();
    if collect_tail_exprs(ctx.ast, all_peer_names, feid, &mut sub_all, &mut sub_leaves).is_err() {
        return TmcArgStatus::NonProductive;
    }
    let mut saw_productive = false;
    for lid in sub_leaves {
        let is_shadowed_let = matches!(ctx.ast.get(lid).map(|n| &n.kind), Ok(Expr::Let { .. }));
        if is_shadowed_let {
            continue;
        }
        if match_direct_peer_call(ctx.ast, peer_specs, lid).is_some() {
            saw_productive = true;
            continue;
        }
        match extract_tmc_block_call(ctx, peer_specs, all_peer_names, lid) {
            TmcExtractOutcome::Valid(_) => saw_productive = true,
            TmcExtractOutcome::Ambiguous { broken_tailcalls } => {
                return TmcArgStatus::Ambiguous { broken_tailcalls };
            }
            TmcExtractOutcome::NonProductive => {}
        }
    }
    if saw_productive {
        TmcArgStatus::Productive
    } else {
        TmcArgStatus::NonProductive
    }
}

/// Decomposes `expr_id` as a TMC block constructor (`Adt`, `(::)`, `Tuple`, or `Record`) with one
/// unique or `[@tail_mod_cons]`-disambiguated recursive argument slot.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `peer_specs` - Candidate TMC peer signature map.
/// * `all_peer_names` - All peer names in the `let rec` group.
/// * `expr_id` - Candidate block [`ExprId`].
///
/// # Returns
/// [`TmcExtractOutcome`] describing the extracted call, non-productivity, or ambiguity.
fn extract_tmc_block_call(
    ctx: &LowerCtx<'_>,
    peer_specs: &BTreeMap<String, Vec<ClosureParamSpec>>,
    all_peer_names: &BTreeSet<String>,
    expr_id: ExprId,
) -> TmcExtractOutcome {
    let Some((kind, slots)) = extract_raw_block_slots(ctx, expr_id) else {
        return TmcExtractOutcome::NonProductive;
    };
    let mut productive: Vec<(usize, ExprId)> = Vec::new();
    for (idx, slot) in slots.iter().enumerate() {
        if let TmcFieldSlot::Expr(feid) = slot {
            match classify_tmc_arg_expr(ctx, peer_specs, all_peer_names, *feid) {
                TmcArgStatus::Productive => productive.push((idx, *feid)),
                TmcArgStatus::NonProductive => {}
                TmcArgStatus::Ambiguous { broken_tailcalls } => {
                    return TmcExtractOutcome::Ambiguous { broken_tailcalls };
                }
            }
        }
    }
    if productive.is_empty() {
        return TmcExtractOutcome::NonProductive;
    }
    let explicit: Vec<(usize, ExprId)> = productive
        .iter()
        .copied()
        .filter(|&(_, feid)| expr_has_call_tmc_attr(ctx.ast, feid))
        .collect();
    if explicit.len() > 1 {
        let mut broken = Vec::new();
        for &(_, feid) in &productive {
            collect_tailcall_spans_in_arg(ctx.ast, all_peer_names, feid, &mut broken);
        }
        return TmcExtractOutcome::Ambiguous {
            broken_tailcalls: broken,
        };
    }
    let (rec_slot, rec_expr) = if let &[(s_idx, s_eid)] = explicit.as_slice() {
        (s_idx, s_eid)
    } else if let &[(s_idx, s_eid)] = productive.as_slice() {
        (s_idx, s_eid)
    } else {
        let mut broken = Vec::new();
        for &(_, feid) in &productive {
            collect_tailcall_spans_in_arg(ctx.ast, all_peer_names, feid, &mut broken);
        }
        return TmcExtractOutcome::Ambiguous {
            broken_tailcalls: broken,
        };
    };

    let mut broken_tailcalls = Vec::new();
    for (idx, slot) in slots.iter().enumerate() {
        if idx != rec_slot
            && let TmcFieldSlot::Expr(feid) = slot
        {
            collect_tailcall_spans_in_arg(ctx.ast, all_peer_names, *feid, &mut broken_tailcalls);
        }
    }
    TmcExtractOutcome::Valid(TmcBlockCall {
        kind,
        slots,
        rec_slot,
        rec_expr,
        broken_tailcalls,
    })
}

/// Emits a write-once TMC hole initialization `hloml.mutate_field` tagged with `tmc_init = true`.
///
/// Lowered to `oml.store_init` (`0` write barrier) whenever `dst_blk` is in the current nursery
/// epoch or `val` is provably immediate (`[]`, `Empty`, `Leaf`, `None`).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `dst_blk` - Destination block [`SsaVal`].
/// * `dst_idx` - 0-based destination slot [`SsaVal`].
/// * `val` - Value [`SsaVal`] written into the hole.
///
/// # Returns
/// `!hloml.unit` result [`SsaVal`].
fn emit_tmc_hole_store(
    fb: &mut FunctionBuilder,
    dst_blk: SsaVal,
    dst_idx: SsaVal,
    val: SsaVal,
) -> SsaVal {
    let idx_i = fb
        .hloml()
        .coerce_to(dst_idx, MlirType::Hloml(HlomlType::Int));
    fb.emit_op1(
        "hloml.mutate_field",
        &[dst_blk, idx_i, val],
        vec![(String::from("tmc_init"), MlirAttr::Flag(AttrFlag::Enabled))],
        MlirType::Hloml(HlomlType::Unit),
    )
}

/// Allocates a [`TmcBlockKind`] (`Adt`, `Tuple`, or `Record`) from evaluated `field_vals`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `kind` - [`TmcBlockKind`] flavor.
/// * `field_vals` - Evaluated payload [`SsaVal`]s (with `const_unit` placeholder at `rec_slot`).
///
/// # Returns
/// Newly allocated block [`SsaVal`].
fn construct_tmc_block(
    fb: &mut FunctionBuilder,
    kind: TmcBlockKind,
    field_vals: &[SsaVal],
) -> SsaVal {
    match kind {
        TmcBlockKind::Adt { runtime_tag } => {
            let tag_v = fb.hloml().const_int(runtime_tag);
            fb.hloml().construct_adt(tag_v, field_vals)
        }
        TmcBlockKind::Tuple => fb.hloml().construct_tuple(field_vals),
        TmcBlockKind::Record => fb.hloml().construct_record(field_vals),
    }
}

/// Coerces each call argument in `args` to the formal [`MlirType`] in `expected_tys`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `args` - Raw call operand [`SsaVal`]s.
/// * `expected_tys` - Target formal parameter [`MlirType`]s.
///
/// # Returns
/// Coerced [`SsaVal`] vector.
fn coerce_call_args(
    fb: &mut FunctionBuilder,
    args: &[SsaVal],
    expected_tys: &[MlirType],
) -> Vec<SsaVal> {
    args.iter()
        .enumerate()
        .map(|(i, &v)| {
            let ty = expected_tys.get(i).copied().unwrap_or(v.ty);
            fb.hloml().coerce_to(v, ty)
        })
        .collect()
}
