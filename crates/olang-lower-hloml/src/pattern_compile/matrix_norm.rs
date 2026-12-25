// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Maranget pattern-matrix cell classification, unboxed peeling, and tuple/record column expansion.

use super::leaf_checks::range_int_bound;
use super::{PatBindings, ScrutineeSpec, pattern_contains_lazy};
use crate::CtorDesc;
use crate::CtorFlavor;
use crate::LowerCtx;
use crate::compute_tag_hash_i64;
use crate::parse_ocaml_int_lit;
use crate::value_name_str;
use olang_error::OlangResult;
use olang_mlir::builder::BlockId;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::SsaVal;
use olang_sema::types::Ty;
use olang_sema::types::TypeId;
use olang_sema::types::UnboxedFlag;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::BoolLit;
use olang_syntax::ast::Constant;
use olang_syntax::ast::ConstructorHead;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::Pattern;
use olang_syntax::ast::QualIdent;
use olang_syntax::ast::RecordPatField;
use olang_syntax::lexer::IntSuffix;
use olang_types::compiler::BoundsCheckMode;
use olang_types::compiler::ExprId;
use olang_types::compiler::LabelIdent;
use olang_types::compiler::PatId;
use olang_types::compiler::UpperIdent;
use olang_types::ocaml_abi::OcamlInt63;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Immediate vs heap-block ADT constructor partition key in the Maranget pattern matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum AdtTagKind {
    /// Immediate `Val_int(tag)` nullary constructor (`0..4095`).
    Immediate(i64),
    /// Heap-allocated block constructor with 8-bit header tag (`0..245`).
    Block(i64),
}

/// Classified head test of a peeled matrix cell `(row, col)`.
#[derive(Clone, Debug)]
pub(super) enum MatrixCellHead {
    /// Wildcard cell requiring zero runtime checks.
    Wild,
    /// Empty interval (`'z'..'a'` or `10..0`) that is statically uninhabited.
    Dead,
    /// Unguarded, `Lazy`-free `Pattern::Or(left, right)` split into two rows sharing `arm_idx`.
    OrSplit(PatId, PatId),
    /// Product tuple pattern destructured into projected element columns.
    Tuple(Vec<(Option<LabelIdent>, PatId)>),
    /// Non-unboxed product record pattern destructured into projected field columns.
    Record(Vec<RecordPatField>),
    /// `lazy p` forcing column into a forced sub-column.
    Lazy(PatId),
    /// Standard algebraic data type constructor (`AdtTagKind` + `(slot_index, child_pat)` projections).
    AdtCtor {
        /// Immediate or block constructor tag discriminant.
        tag: AdtTagKind,
        /// Projected payload `(0-based_word_slot, sub_pat)` pairs on block constructors.
        sub_slots: Vec<(i64, PatId)>,
    },
    /// Switchable `63`-bit integer or boolean constants (`is_bool == true` for `bool` domain `0..=1`).
    IntCases {
        /// Sorted deduplicated `i64` case values.
        vals: Vec<i64>,
        /// Closed domain cardinality (`Some(2)` for `bool`, `None` for 63-bit `int`).
        closed_dom: Option<usize>,
    },
    /// Switchable `8`-bit `char` literal or `lo..=hi` byte interval (`closed_dom == 256`).
    CharCases(Vec<i64>),
    /// Switchable `31`-bit polymorphic variant tag hashes (`Pattern::PolyVariant` / `Pattern::TypeDispatch`).
    PolyVar {
        /// Sorted deduplicated 31-bit tag hash values.
        hashes: Vec<i64>,
        /// Optional payload sub-pattern at field `1` of a 2-word polymorphic variant block.
        arg: Option<PatId>,
    },
    /// Binary fallback test (wide 63-bit intervals, boxed floats/strings/ints, arrays, extensible exn, guarded `Or`).
    SingleTest(PatId),
}

/// Active row inside the Maranget pattern matrix.
#[derive(Clone, Debug)]
pub(super) struct MatrixRow {
    /// Index into `val_arms`.
    pub(super) arm_idx: usize,
    /// Optional `when` guard expression of the owning [`olang_syntax::ast::MatchArm`].
    pub(super) guard: Option<ExprId>,
    /// Per-column pattern handle (`None` denotes an already-peeled wildcard).
    pub(super) cells: Vec<Option<PatId>>,
    /// Variable and unpacked-module bindings accumulated along the path reaching this row.
    pub(super) bindings: PatBindings,
}

impl MatrixRow {
    /// Checks whether this row has zero remaining column tests and no `when` guard.
    ///
    /// # Returns
    /// `true` if every cell in `self.cells` is `None` and `self.guard` is `None`.
    pub(super) fn is_unguarded_all_wild(&self) -> bool {
        self.guard.is_none() && self.cells.iter().all(Option::is_none)
    }
}

/// Shared decision-tree accumulator recording leaf hits per arm and unmatched failure predecessors.
pub(super) struct MarangetTreeAcc {
    /// Per-arm list of `(leaf_block_id, accumulated_bindings)` edges entering `val_arms[arm_idx]`.
    pub(super) arm_hits: Vec<Vec<(BlockId, PatBindings)>>,
    /// Predecessor blocks where the remaining pattern matrix became empty (`Match_failure`).
    pub(super) fail_preds: Vec<BlockId>,
}

/// Checks without mutating `fb` whether constructor `cname` under `mod_path` resolves to a dynamic
/// generative exception stamp in `ctx`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `mod_path` - Optional qualifying [`ModPath`].
/// * `cname` - Unqualified constructor name.
///
/// # Returns
/// `true` if `(mod_path, cname)` references a runtime generative exception slot.
#[must_use]
pub fn has_dynamic_exn_stamp(ctx: &LowerCtx<'_>, mod_path: Option<&ModPath>, cname: &str) -> bool {
    let Some(mp) = mod_path else {
        return ctx.val_env.contains_key(&format!("$exn_stamp${cname}"));
    };
    let mut cur = mp;
    let mut chain = Vec::new();
    let root_name = loop {
        match cur {
            ModPath::Ident(u) => break u.as_str(),
            ModPath::Dot(base, sub) => {
                chain.push(sub.as_str());
                cur = base;
            }
            ModPath::Apply(_, _) => return true,
        }
    };
    let Some(mut mdesc) = ctx.mod_env.get(root_name) else {
        return false;
    };
    for &sub in chain.iter().rev() {
        let Some(next) = mdesc.sub_modules.get(sub) else {
            return mdesc.slot_names.iter().any(|s| s == sub);
        };
        mdesc = next;
    }
    mdesc.slot_names.iter().any(|s| s == cname)
}

/// Extracts `(0-based_word_slot, sub_pat)` payload projections for a boxed standard ADT constructor.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arg_pat` - Constructor payload [`PatId`].
/// * `ctor_arity` - Declared constructor arity.
/// * `inline_fields` - Declared inline-record field names (empty for non-inline-record constructors).
///
/// # Returns
/// Ordered `(slot_index, child_pat)` vector, or `None` if an inline-record payload uses punning or whole-record binding.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handle lookup.
pub(super) fn extract_adt_ctor_sub_slots(
    ast: &AstArena,
    arg_pat: PatId,
    ctor_arity: usize,
    inline_fields: &[String],
) -> OlangResult<Option<Vec<(i64, PatId)>>> {
    let mut cur = arg_pat;
    while let Pattern::Constraint { pat, .. }
    | Pattern::Attributed { pat, .. }
    | Pattern::Open { pat, .. } = &ast.get(cur)?.kind
    {
        cur = *pat;
    }
    let arg_node = ast.get(cur)?;
    if !inline_fields.is_empty() {
        if let Pattern::Record { fields, .. } = &arg_node.kind {
            let mut slots = Vec::with_capacity(fields.len());
            for rf in fields {
                let Some(sub) = rf.pat else {
                    return Ok(None);
                };
                let fname = rf.field.name.as_str();
                let slot = inline_fields
                    .iter()
                    .position(|n| n == fname)
                    .and_then(|p| i64::try_from(p).ok())
                    .unwrap_or(0);
                slots.push((slot, sub));
            }
            return Ok(Some(slots));
        }
        if matches!(arg_node.kind, Pattern::Any) {
            return Ok(Some(Vec::new()));
        }
        return Ok(None);
    }
    if ctor_arity > 1
        && let Pattern::Tuple { items, .. } = &arg_node.kind
        && items.iter().all(|(lbl, _)| lbl.is_none())
    {
        let mut slots = Vec::with_capacity(items.len());
        for (i, (_, sub_pat)) in items.iter().enumerate() {
            slots.push((i64::try_from(i).unwrap_or(0), *sub_pat));
        }
        return Ok(Some(slots));
    }
    Ok(Some(vec![(0, arg_pat)]))
}

/// Zero-allocation fallback [`ScrutineeSpec`] used only when indexing a verified column position.
pub(super) const DUMMY_SCRUT: ScrutineeSpec = ScrutineeSpec {
    val: SsaVal {
        id: 0,
        ty: MlirType::Hloml(HlomlType::Val),
    },
    sem_ty: None,
};

/// Indicates whether a pattern-matrix row carries a `when` guard expression.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RowGuardPresence {
    /// Row has no `when` guard (`Or` patterns may expand eagerly into separate rows).
    Unguarded,
    /// Row has a `when` guard (`Or` patterns test sequentially to preserve guard evaluation count).
    Guarded,
}

/// Scalar domain configuration for [`super::maranget_driver::compile_scalar_switch_column`].
#[derive(Clone, Copy)]
pub(super) enum ScalarSwitchDomain {
    /// 8-bit `char` domain (`0..=255`, closed domain cardinality `256`).
    Char256,
    /// Tagged `int` (`closed_dom = None`) or `bool` (`closed_dom = Some(2)`) domain.
    IntOrBool {
        /// Closed domain cardinality when known (`Some(2)` for `bool`, `None` for open `int`).
        closed_dom: Option<usize>,
    },
}

/// Classifies a [`Constant`] pattern cell into its [`MatrixCellHead`].
///
/// # Arguments
/// * `cur` - Pattern [`PatId`] being classified.
/// * `c` - Borrowed [`Constant`].
///
/// # Returns
/// Classified `(remaining_opt_pat, MatrixCellHead)`.
pub(super) fn classify_constant_cell(cur: PatId, c: &Constant) -> (Option<PatId>, MatrixCellHead) {
    match c {
        Constant::Bool(BoolLit::False) => (
            Some(cur),
            MatrixCellHead::IntCases {
                vals: vec![0],
                closed_dom: Some(2),
            },
        ),
        Constant::Bool(BoolLit::True) => (
            Some(cur),
            MatrixCellHead::IntCases {
                vals: vec![1],
                closed_dom: Some(2),
            },
        ),
        Constant::Int(lit, IntSuffix::Int63) => (
            Some(cur),
            MatrixCellHead::IntCases {
                vals: vec![OcamlInt63::from_wrapping_i64(parse_ocaml_int_lit(lit)).raw()],
                closed_dom: None,
            },
        ),
        Constant::Char(b) => (Some(cur), MatrixCellHead::CharCases(vec![i64::from(*b)])),
        Constant::Unit => (None, MatrixCellHead::Wild),
        Constant::Int(_, IntSuffix::Int32 | IntSuffix::Int64 | IntSuffix::NativeInt)
        | Constant::Float(_)
        | Constant::String(_)
        | Constant::RawString { .. } => (Some(cur), MatrixCellHead::SingleTest(cur)),
    }
}

/// Classifies a [`Pattern::Interval`] cell `lo ..= hi` into its [`MatrixCellHead`].
///
/// # Arguments
/// * `cur` - Pattern [`PatId`] being classified.
/// * `lo` - Lower bound [`Constant`].
/// * `hi` - Upper bound [`Constant`].
///
/// # Returns
/// Classified `(remaining_opt_pat, MatrixCellHead)`.
pub(super) fn classify_interval_cell(
    cur: PatId,
    lo: &Constant,
    hi: &Constant,
) -> (Option<PatId>, MatrixCellHead) {
    let head = match (lo, hi) {
        (Constant::Char(lo_b), Constant::Char(hi_b)) => {
            if lo_b > hi_b {
                MatrixCellHead::Dead
            } else {
                MatrixCellHead::CharCases((*lo_b..=*hi_b).map(i64::from).collect())
            }
        }
        (Constant::Int(_, IntSuffix::Int63), Constant::Int(_, IntSuffix::Int63)) => {
            let lo_i = range_int_bound(lo);
            let hi_i = range_int_bound(hi);
            if lo_i > hi_i {
                MatrixCellHead::Dead
            } else if hi_i.checked_sub(lo_i).is_some_and(|span| span <= 64) {
                MatrixCellHead::IntCases {
                    vals: (lo_i..=hi_i).collect(),
                    closed_dom: None,
                }
            } else {
                MatrixCellHead::SingleTest(cur)
            }
        }
        _ => MatrixCellHead::SingleTest(cur),
    };
    (Some(cur), head)
}

/// Outcome of inspecting a named constructor pattern cell in [`classify_named_ctor_cell`].
pub(super) enum NamedCtorPeelStep {
    /// Constructor was `[@@unboxed]` with an inner payload pattern that should continue peeling.
    ContinuePeeling(PatId, ScrutineeSpec),
    /// Constructor classification terminated with `(remaining_opt_pat, MatrixCellHead)`.
    Done(Option<PatId>, MatrixCellHead),
}

/// Classifies a [`ConstructorHead::Named`] cell or peels an `[@@unboxed]` single-payload wrapper.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `cur` - Enclosing constructor [`PatId`].
/// * `qctor` - Qualified constructor identifier.
/// * `arg` - Optional payload [`PatId`].
/// * `scrut` - Current column [`ScrutineeSpec`].
///
/// # Returns
/// [`NamedCtorPeelStep`] indicating either an `[@@unboxed]` peel or final [`MatrixCellHead`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handle lookup.
pub(super) fn classify_named_ctor_cell(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    cur: PatId,
    qctor: &QualIdent<UpperIdent>,
    arg: Option<PatId>,
    scrut: ScrutineeSpec,
) -> OlangResult<NamedCtorPeelStep> {
    let cname = qctor.name.as_str();
    let has_dyn_exn = has_dynamic_exn_stamp(ctx, qctor.module_path.as_ref(), cname);
    let default_desc = CtorDesc {
        runtime_tag: 0,
        arity: usize::from(arg.is_some()),
        unboxed: UnboxedFlag::Boxed,
        flavor: CtorFlavor::Adt,
        inline_fields: Vec::new(),
    };
    let sem_ty = scrut
        .sem_ty
        .or_else(|| ctx.typed.pat_types.get(&cur).copied());
    let desc = ctx
        .resolve_ctor_for_sem_ty(sem_ty, qctor.module_path.as_ref(), cname)
        .unwrap_or(default_desc);
    if !has_dyn_exn && desc.unboxed == UnboxedFlag::Unboxed {
        if let Some(sub) = arg {
            let sub_sem = ctx.typed.pat_types.get(&sub).copied();
            let coerced = sub_sem.map_or(scrut.val, |sty| {
                fb.hloml()
                    .coerce_to(scrut.val, crate::lower_type_id(&ctx.typed.arena, sty))
            });
            return Ok(NamedCtorPeelStep::ContinuePeeling(
                sub,
                ScrutineeSpec {
                    val: coerced,
                    sem_ty: sub_sem,
                },
            ));
        }
        return Ok(NamedCtorPeelStep::Done(None, MatrixCellHead::Wild));
    }
    if has_dyn_exn || desc.flavor != CtorFlavor::Adt {
        return Ok(NamedCtorPeelStep::Done(
            Some(cur),
            MatrixCellHead::SingleTest(cur),
        ));
    }
    let Some(arg_pat) = arg else {
        return Ok(NamedCtorPeelStep::Done(
            Some(cur),
            MatrixCellHead::AdtCtor {
                tag: AdtTagKind::Immediate(desc.runtime_tag),
                sub_slots: Vec::new(),
            },
        ));
    };
    if let Some(sub_slots) =
        extract_adt_ctor_sub_slots(ctx.ast, arg_pat, desc.arity, &desc.inline_fields)?
    {
        return Ok(NamedCtorPeelStep::Done(
            Some(cur),
            MatrixCellHead::AdtCtor {
                tag: AdtTagKind::Block(desc.runtime_tag),
                sub_slots,
            },
        ));
    }
    Ok(NamedCtorPeelStep::Done(
        Some(cur),
        MatrixCellHead::SingleTest(cur),
    ))
}

/// Peels zero-test wrappers (`Var`, `Any`, `Unit`, `Alias`, `Constraint`, `UnpackModule`, `[@@unboxed]`)
/// on `opt_pat` against `col_scrut`, recording bindings into `bindings` and classifying the head test.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `opt_pat` - Cell pattern (`None` = already wildcard).
/// * `col_scrut` - Column [`ScrutineeSpec`].
/// * `guard_mode` - [`RowGuardPresence`] of the owning row.
/// * `bindings` - Mutable row [`PatBindings`] accumulating peeled bindings.
///
/// # Returns
/// Pair `(remaining_opt_pat, MatrixCellHead)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handle lookup.
pub(super) fn peel_and_classify_cell(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    opt_pat: Option<PatId>,
    col_scrut: ScrutineeSpec,
    guard_mode: RowGuardPresence,
    bindings: &mut PatBindings,
) -> OlangResult<(Option<PatId>, MatrixCellHead)> {
    let Some(mut cur) = opt_pat else {
        return Ok((None, MatrixCellHead::Wild));
    };
    let mut scrut = col_scrut;
    loop {
        let node = ctx.ast.get(cur)?;
        match &node.kind {
            Pattern::Any | Pattern::Extension { .. } => {
                return Ok((None, MatrixCellHead::Wild));
            }
            Pattern::Var(v) => {
                bindings.vals.insert(value_name_str(v), scrut.val);
                return Ok((None, MatrixCellHead::Wild));
            }
            Pattern::Alias { pat, alias } => {
                bindings.vals.insert(alias.as_str().to_owned(), scrut.val);
                cur = *pat;
            }
            Pattern::Constraint { pat: inner, .. }
            | Pattern::Attributed { pat: inner, .. }
            | Pattern::Open { pat: inner, .. } => {
                cur = *inner;
            }
            Pattern::UnpackModule { name, .. } => {
                if let Some(mod_ident) = name {
                    let mod_ssa = fb
                        .hloml()
                        .coerce_to(scrut.val, MlirType::Hloml(HlomlType::Module));
                    bindings.mods.insert(mod_ident.as_str().to_owned(), mod_ssa);
                }
                return Ok((None, MatrixCellHead::Wild));
            }
            Pattern::Or { left, right } => {
                if guard_mode == RowGuardPresence::Unguarded
                    && !pattern_contains_lazy(ctx.ast, *left)?
                    && !pattern_contains_lazy(ctx.ast, *right)?
                {
                    return Ok((Some(cur), MatrixCellHead::OrSplit(*left, *right)));
                }
                return Ok((Some(cur), MatrixCellHead::SingleTest(cur)));
            }
            Pattern::Tuple { items, .. } => {
                return Ok((Some(cur), MatrixCellHead::Tuple(items.clone())));
            }
            Pattern::Record { fields, .. } => {
                if let Some((next_pat, next_scrut)) =
                    try_peel_unboxed_record_cell(ctx, fb, fields, scrut, bindings)
                {
                    let Some(sub) = next_pat else {
                        return Ok((None, MatrixCellHead::Wild));
                    };
                    cur = sub;
                    scrut = next_scrut;
                    continue;
                }
                return Ok((Some(cur), MatrixCellHead::Record(fields.clone())));
            }
            Pattern::Lazy(inner) => return Ok((Some(cur), MatrixCellHead::Lazy(*inner))),
            Pattern::Constant(c) => return Ok(classify_constant_cell(cur, c)),
            Pattern::Interval { lo, hi } => return Ok(classify_interval_cell(cur, lo, hi)),
            Pattern::PolyVariant { tag, arg } => {
                return Ok((
                    Some(cur),
                    MatrixCellHead::PolyVar {
                        hashes: vec![compute_tag_hash_i64(tag.as_str())],
                        arg: *arg,
                    },
                ));
            }
            Pattern::TypeDispatch(qtype) => {
                return Ok(classify_type_dispatch_cell(ctx, cur, qtype.name.as_str()));
            }
            Pattern::Construct { ctor, arg, .. } => {
                match classify_ctor_head_cell(ctx, fb, cur, ctor, *arg, scrut)? {
                    NamedCtorPeelStep::ContinuePeeling(sub, next_scrut) => {
                        cur = sub;
                        scrut = next_scrut;
                    }
                    NamedCtorPeelStep::Done(rem, head) => return Ok((rem, head)),
                }
            }
            Pattern::Array { .. } | Pattern::Exception(_) | Pattern::Effect { .. } => {
                return Ok((Some(cur), MatrixCellHead::SingleTest(cur)));
            }
        }
    }
}

/// Classifies any [`ConstructorHead`] (`Nil`, `Cons`, or `Named`) into a [`NamedCtorPeelStep`].
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `cur` - Enclosing constructor [`PatId`].
/// * `ctor` - [`ConstructorHead`] variant.
/// * `arg` - Optional payload [`PatId`].
/// * `scrut` - Current column [`ScrutineeSpec`].
///
/// # Returns
/// [`NamedCtorPeelStep`] indicating either an `[@@unboxed]` peel or final [`MatrixCellHead`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handle lookup.
pub(super) fn classify_ctor_head_cell(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    cur: PatId,
    ctor: &ConstructorHead<PatId>,
    arg: Option<PatId>,
    scrut: ScrutineeSpec,
) -> OlangResult<NamedCtorPeelStep> {
    match ctor {
        ConstructorHead::Nil => Ok(NamedCtorPeelStep::Done(
            Some(cur),
            MatrixCellHead::AdtCtor {
                tag: AdtTagKind::Immediate(0),
                sub_slots: Vec::new(),
            },
        )),
        ConstructorHead::Cons(hd, tl) => Ok(NamedCtorPeelStep::Done(
            Some(cur),
            MatrixCellHead::AdtCtor {
                tag: AdtTagKind::Block(0),
                sub_slots: vec![(0, *hd), (1, *tl)],
            },
        )),
        ConstructorHead::Named(qctor) => classify_named_ctor_cell(ctx, fb, cur, qctor, arg, scrut),
    }
}

/// Peels empty or single-field `[@@unboxed]` record patterns before general record expansion.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `fields` - Record field patterns on the cell.
/// * `scrut` - Current column [`ScrutineeSpec`].
/// * `bindings` - Mutable row [`PatBindings`].
///
/// # Returns
/// `Some((Some(sub_pat), next_scrut))` to continue peeling, `Some((None, scrut))` when fully discharged as `Wild`, or `None` for normal boxed records.
pub(super) fn try_peel_unboxed_record_cell(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    fields: &[RecordPatField],
    scrut: ScrutineeSpec,
    bindings: &mut PatBindings,
) -> Option<(Option<PatId>, ScrutineeSpec)> {
    if fields.is_empty() {
        return Some((None, scrut));
    }
    if let [rf] = fields {
        let fname = rf.field.name.as_str();
        if ctx
            .resolve_field_for_sem_ty(scrut.sem_ty, fname)
            .is_some_and(|m| m.unboxed == UnboxedFlag::Unboxed)
        {
            if let Some(sub) = rf.pat {
                let sub_sem = ctx.typed.pat_types.get(&sub).copied();
                let coerced = sub_sem.map_or(scrut.val, |sty| {
                    fb.hloml()
                        .coerce_to(scrut.val, crate::lower_type_id(&ctx.typed.arena, sty))
                });
                return Some((
                    Some(sub),
                    ScrutineeSpec {
                        val: coerced,
                        sem_ty: sub_sem,
                    },
                ));
            }
            bindings.vals.insert(fname.to_owned(), scrut.val);
            return Some((None, scrut));
        }
    }
    None
}

/// Classifies a `#poly_variant_type` [`Pattern::TypeDispatch`] cell into its sorted tag-hash [`MatrixCellHead`].
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `cur` - Enclosing [`PatId`].
/// * `type_name` - Dispatched polymorphic variant type name.
///
/// # Returns
/// Pair `(remaining_opt_pat, MatrixCellHead)`.
pub(super) fn classify_type_dispatch_cell(
    ctx: &LowerCtx<'_>,
    cur: PatId,
    type_name: &str,
) -> (Option<PatId>, MatrixCellHead) {
    let tags = ctx
        .poly_type_tags
        .get(type_name)
        .cloned()
        .unwrap_or_default();
    if tags.is_empty() {
        return (None, MatrixCellHead::Wild);
    }
    let mut hashes: Vec<i64> = tags.iter().map(|t| compute_tag_hash_i64(t)).collect();
    hashes.sort_unstable();
    hashes.dedup();
    (Some(cur), MatrixCellHead::PolyVar { hashes, arg: None })
}

/// Normalizes all rows in `rows` across `cols`, expanding unguarded `OrSplit` cells in place and
/// pruning statically uninhabited `Dead` rows and rows following an unguarded all-wildcard row.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `rows` - Input [`MatrixRow`] vector.
/// * `cols` - Active column [`ScrutineeSpec`] slice.
///
/// # Returns
/// Pair `(normalized_rows, per_row_per_col_heads)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handle lookup.
pub(super) fn normalize_matrix_rows(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    rows: Vec<MatrixRow>,
    cols: &[ScrutineeSpec],
) -> OlangResult<(Vec<MatrixRow>, Vec<Vec<MatrixCellHead>>)> {
    let mut work: Vec<MatrixRow> = rows.into_iter().rev().collect();
    let mut out_rows = Vec::new();
    let mut out_heads = Vec::new();

    'row_loop: while let Some(mut row) = work.pop() {
        let guard_mode = if row.guard.is_some() {
            RowGuardPresence::Guarded
        } else {
            RowGuardPresence::Unguarded
        };
        let mut heads = Vec::with_capacity(cols.len());
        let mut split_at: Option<(usize, PatId, PatId)> = None;
        for (j, (&col_scrut, cell_slot)) in cols.iter().zip(row.cells.iter_mut()).enumerate() {
            let (rem_pat, head) = peel_and_classify_cell(
                ctx,
                fb,
                *cell_slot,
                col_scrut,
                guard_mode,
                &mut row.bindings,
            )?;
            *cell_slot = rem_pat;
            match head {
                MatrixCellHead::Dead => continue 'row_loop,
                MatrixCellHead::OrSplit(left, right) => {
                    split_at = Some((j, left, right));
                    break;
                }
                other @ (MatrixCellHead::Wild
                | MatrixCellHead::Tuple(_)
                | MatrixCellHead::Record(_)
                | MatrixCellHead::Lazy(_)
                | MatrixCellHead::AdtCtor { .. }
                | MatrixCellHead::IntCases { .. }
                | MatrixCellHead::CharCases(_)
                | MatrixCellHead::PolyVar { .. }
                | MatrixCellHead::SingleTest(_)) => heads.push(other),
            }
        }
        if let Some((j, left, right)) = split_at {
            let mut right_row = row.clone();
            for slot in right_row.cells.iter_mut().skip(j).take(1) {
                *slot = Some(right);
            }
            for slot in row.cells.iter_mut().skip(j).take(1) {
                *slot = Some(left);
            }
            work.push(right_row);
            work.push(row);
            continue 'row_loop;
        }
        let stops_matrix = row.is_unguarded_all_wild();
        out_rows.push(row);
        out_heads.push(heads);
        if stops_matrix {
            break;
        }
    }
    Ok((out_rows, out_heads))
}

/// Removes columns that are `None` (`Wild`) across every row in `rows`.
///
/// # Arguments
/// * `rows` - Mutable [`MatrixRow`] vector.
/// * `cols` - Mutable [`ScrutineeSpec`] vector.
pub(super) fn prune_all_wild_columns(rows: &mut [MatrixRow], cols: &mut Vec<ScrutineeSpec>) {
    if rows.is_empty() {
        return;
    }
    let keep: Vec<bool> = (0..cols.len())
        .map(|j| {
            rows.iter()
                .any(|r| r.cells.get(j).copied().flatten().is_some())
        })
        .collect();
    if keep.iter().all(|&k| k) {
        return;
    }
    let mut new_cols = Vec::with_capacity(cols.len());
    for (j, &c) in cols.iter().enumerate() {
        if keep.get(j).copied().unwrap_or(false) {
            new_cols.push(c);
        }
    }
    *cols = new_cols;
    for r in rows {
        let mut new_cells = Vec::with_capacity(cols.len());
        for (j, cell) in r.cells.drain(..).enumerate() {
            if keep.get(j).copied().unwrap_or(false) {
                new_cells.push(cell);
            }
        }
        r.cells = new_cells;
    }
}

/// Expands a `Tuple` column `col_idx` across `(rows, cols)`, aligning OCaml 5.4 labeled/reordered slots.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `col_idx` - Column index in `cols` to expand.
/// * `top_items` - Top row's tuple element patterns.
/// * `rows` - Normalized [`MatrixRow`] vector.
/// * `heads` - Per-row [`MatrixCellHead`] matrix.
/// * `cols` - Active [`ScrutineeSpec`] vector.
///
/// # Returns
/// Expanded `(new_rows, new_cols)`.
pub(super) fn expand_tuple_column(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    col_idx: usize,
    top_items: &[(Option<LabelIdent>, PatId)],
    rows: Vec<MatrixRow>,
    heads: &[Vec<MatrixCellHead>],
    mut cols: Vec<ScrutineeSpec>,
) -> (Vec<MatrixRow>, Vec<ScrutineeSpec>) {
    let scrut = cols.get(col_idx).copied().unwrap_or(DUMMY_SCRUT);
    let sem_slots: Option<Vec<(Option<String>, Option<TypeId>)>> = scrut
        .sem_ty
        .and_then(|tid| ctx.typed.arena.repr(tid).ok())
        .and_then(|root| ctx.typed.arena.get(root).ok())
        .and_then(|ty_node| match ty_node {
            Ty::Tuple(elems) => Some(
                elems
                    .iter()
                    .map(|(lbl, ety)| (lbl.as_ref().map(|l| l.as_str().to_owned()), Some(*ety)))
                    .collect(),
            ),
            Ty::Var(_)
            | Ty::Prim(_)
            | Ty::Arrow { .. }
            | Ty::ModArrow { .. }
            | Ty::Constr { .. }
            | Ty::Skolem(_)
            | Ty::Poly(_)
            | Ty::PolyVariant(_)
            | Ty::Object(_)
            | Ty::Package { .. } => None,
        });
    let expected_slots = sem_slots.unwrap_or_else(|| {
        let max_arity = heads
            .iter()
            .filter_map(|rh| match rh.get(col_idx) {
                Some(MatrixCellHead::Tuple(it)) => Some(it.len()),
                _ => None,
            })
            .max()
            .unwrap_or(top_items.len());
        (0..max_arity)
            .map(|i| {
                let lbl = top_items
                    .get(i)
                    .and_then(|(l, _)| l.as_ref().map(|x| x.as_str().to_owned()));
                (lbl, None)
            })
            .collect()
    });
    let k = expected_slots.len();
    for (slot_i, (_, child_sem)) in expected_slots.iter().enumerate() {
        let idx_val = fb.hloml().const_int(i64::try_from(slot_i).unwrap_or(0));
        let elem = fb
            .hloml()
            .project_field(scrut.val, idx_val, MlirType::Hloml(HlomlType::Val));
        cols.push(ScrutineeSpec {
            val: elem,
            sem_ty: *child_sem,
        });
    }
    let mut new_rows = rows;
    for (r_idx, row) in new_rows.iter_mut().enumerate() {
        if let Some(MatrixCellHead::Tuple(items)) = heads.get(r_idx).and_then(|h| h.get(col_idx)) {
            for slot in row.cells.iter_mut().skip(col_idx).take(1) {
                *slot = None;
            }
            let mut assigned: BTreeMap<usize, PatId> = BTreeMap::new();
            let mut used = BTreeSet::new();
            for (pos, (pat_lbl, sub_pat)) in items.iter().enumerate() {
                let want_lbl = pat_lbl.as_ref().map(LabelIdent::as_str);
                let target_idx = expected_slots
                    .iter()
                    .enumerate()
                    .find(|(i, (slot_lbl, _))| !used.contains(i) && slot_lbl.as_deref() == want_lbl)
                    .map_or(pos, |(i, _)| i);
                let _ = used.insert(target_idx);
                assigned.insert(target_idx, *sub_pat);
            }
            row.cells.extend((0..k).map(|i| assigned.get(&i).copied()));
        } else {
            row.cells.extend(std::iter::repeat_n(None, k));
        }
    }
    prune_all_wild_columns(&mut new_rows, &mut cols);
    (new_rows, cols)
}

/// Expands a `Record` column `col_idx` across `(rows, cols)`, projecting each referenced field once.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `col_idx` - Column index in `cols` to expand.
/// * `rows` - Normalized [`MatrixRow`] vector.
/// * `heads` - Per-row [`MatrixCellHead`] matrix.
/// * `cols` - Active [`ScrutineeSpec`] vector.
///
/// # Returns
/// Expanded `(new_rows, new_cols)`.
pub(super) fn expand_record_column(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    col_idx: usize,
    rows: Vec<MatrixRow>,
    heads: &[Vec<MatrixCellHead>],
    mut cols: Vec<ScrutineeSpec>,
) -> (Vec<MatrixRow>, Vec<ScrutineeSpec>) {
    let scrut = cols.get(col_idx).copied().unwrap_or(DUMMY_SCRUT);
    let mut field_order: Vec<String> = Vec::new();
    let mut field_seen: BTreeSet<String> = BTreeSet::new();
    for rh in heads {
        if let Some(MatrixCellHead::Record(rfs)) = rh.get(col_idx) {
            for rf in rfs {
                let fname = rf.field.name.as_str().to_owned();
                if field_seen.insert(fname.clone()) {
                    field_order.push(fname);
                }
            }
        }
    }
    let mut projected: Vec<(String, SsaVal)> = Vec::with_capacity(field_order.len());
    for fname in &field_order {
        let meta = ctx.resolve_field_for_sem_ty(scrut.sem_ty, fname);
        let slot = meta.as_ref().map_or(0, |m| m.slot_index);
        let idx = fb.hloml().const_int(slot);
        let fv = if meta.as_ref().is_some_and(|m| m.is_flat_float) {
            let fa = fb
                .hloml()
                .coerce_to(scrut.val, MlirType::Hloml(HlomlType::FloatArray));
            fb.hloml()
                .float_array_get(fa, idx, BoundsCheckMode::ProvablyInBounds)
        } else {
            fb.hloml()
                .project_field(scrut.val, idx, MlirType::Hloml(HlomlType::Val))
        };
        cols.push(ScrutineeSpec {
            val: fv,
            sem_ty: None,
        });
        projected.push((fname.clone(), fv));
    }
    let k = projected.len();
    let mut new_rows = rows;
    for (r_idx, row) in new_rows.iter_mut().enumerate() {
        if let Some(MatrixCellHead::Record(rfs)) = heads.get(r_idx).and_then(|h| h.get(col_idx)) {
            for slot in row.cells.iter_mut().skip(col_idx).take(1) {
                *slot = None;
            }
            for rf in rfs {
                if rf.pat.is_none() {
                    let fname = rf.field.name.as_str();
                    for (n, fv) in &projected {
                        if n == fname {
                            row.bindings.vals.insert(fname.to_owned(), *fv);
                        }
                    }
                }
            }
            row.cells.extend(projected.iter().map(|(fname, _)| {
                rfs.iter()
                    .find(|rf| rf.field.name.as_str() == fname)
                    .and_then(|rf| rf.pat)
            }));
        } else {
            row.cells.extend(std::iter::repeat_n(None, k));
        }
    }
    prune_all_wild_columns(&mut new_rows, &mut cols);
    (new_rows, cols)
}
