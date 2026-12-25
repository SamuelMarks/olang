// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Heuristic column selection, scalar/ADT/poly-variant switch specialization, and decision-tree compilation.

use super::leaf_checks::compile_single_pattern;
use super::matrix_norm::{
    AdtTagKind, DUMMY_SCRUT, MarangetTreeAcc, MatrixCellHead, MatrixRow, ScalarSwitchDomain,
    expand_record_column, expand_tuple_column, normalize_matrix_rows, prune_all_wild_columns,
};
use super::{ScrutineeSpec, closed_adt_counts, install_bindings};
use crate::LowerCtx;
use crate::lower_expr;
use olang_error::OlangResult;
use olang_mlir::builder::BlockId;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::HlomlCmpPred;
use olang_mlir::builder::HlomlIntBinOp;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::SsaVal;
use olang_types::compiler::LabelIdent;
use olang_types::compiler::PatId;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Product or `Lazy` column flavor selected for upfront expansion in [`compile_maranget_matrix`].
pub(super) enum ExpandColKind {
    /// `lazy p` column requiring a single `hloml.force_lazy`.
    Lazy,
    /// Product tuple column with leading row items.
    Tuple(Vec<(Option<LabelIdent>, PatId)>),
    /// Boxed or flat-float product record column.
    Record,
}

/// Finds the first leading-row column in `heads` that expands a `Tuple`, `Record`, or `Lazy` cell.
///
/// # Arguments
/// * `heads` - Per-row [`MatrixCellHead`] matrix.
///
/// # Returns
/// `Some((col_idx, ExpandColKind))` when row `0` contains a product or `Lazy` column.
pub(super) fn find_expandable_column(
    heads: &[Vec<MatrixCellHead>],
) -> Option<(usize, ExpandColKind)> {
    for top_heads in heads.iter().take(1) {
        for (idx, h) in top_heads.iter().enumerate() {
            match h {
                MatrixCellHead::Lazy(_) => return Some((idx, ExpandColKind::Lazy)),
                MatrixCellHead::Tuple(items) => {
                    return Some((idx, ExpandColKind::Tuple(items.clone())));
                }
                MatrixCellHead::Record(_) => return Some((idx, ExpandColKind::Record)),
                MatrixCellHead::Wild
                | MatrixCellHead::Dead
                | MatrixCellHead::OrSplit(_, _)
                | MatrixCellHead::AdtCtor { .. }
                | MatrixCellHead::IntCases { .. }
                | MatrixCellHead::CharCases(_)
                | MatrixCellHead::PolyVar { .. }
                | MatrixCellHead::SingleTest(_) => {}
            }
        }
    }
    None
}

/// Expands a needed product (`Tuple`, `Record`) or `Lazy` column `col_idx` across the entire matrix,
/// projecting each tuple slot, record field, or `force_lazy` result **strictly once**.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `col_idx` - Column index in `cols` to expand.
/// * `kind` - [`ExpandColKind`] of `col_idx`.
/// * `rows` - Normalized [`MatrixRow`] slice.
/// * `heads` - Per-row [`MatrixCellHead`] matrix.
/// * `cols` - Active [`ScrutineeSpec`] vector.
///
/// # Returns
/// Expanded `(new_rows, new_cols)`.
pub(super) fn expand_product_or_lazy_column(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    col_idx: usize,
    kind: &ExpandColKind,
    rows: Vec<MatrixRow>,
    heads: &[Vec<MatrixCellHead>],
    mut cols: Vec<ScrutineeSpec>,
) -> (Vec<MatrixRow>, Vec<ScrutineeSpec>) {
    let scrut = cols.get(col_idx).copied().unwrap_or(DUMMY_SCRUT);
    match kind {
        ExpandColKind::Lazy => {
            let forced_v = fb
                .hloml()
                .force_lazy(scrut.val, MlirType::Hloml(HlomlType::Val));
            cols.push(ScrutineeSpec {
                val: forced_v,
                sem_ty: None,
            });
            let mut new_rows = rows;
            for (r_idx, row) in new_rows.iter_mut().enumerate() {
                if let Some(MatrixCellHead::Lazy(inner)) =
                    heads.get(r_idx).and_then(|h| h.get(col_idx))
                {
                    for slot in row.cells.iter_mut().skip(col_idx).take(1) {
                        *slot = None;
                    }
                    row.cells.push(Some(*inner));
                } else {
                    row.cells.push(None);
                }
            }
            prune_all_wild_columns(&mut new_rows, &mut cols);
            (new_rows, cols)
        }
        ExpandColKind::Tuple(top_items) => {
            expand_tuple_column(ctx, fb, col_idx, top_items, rows, heads, cols)
        }
        ExpandColKind::Record => expand_record_column(ctx, fb, col_idx, rows, heads, cols),
    }
}

/// Dispatch strategy for a non-product, non-wild column selected by [`select_maranget_column`].
#[derive(Clone, Copy)]
pub(super) enum SwitchColKind {
    /// Algebraic data type constructor tag switch.
    Adt,
    /// `63`-bit integer or `bool` switch (`closed_dom == Some(2)` for `bool`).
    Int {
        /// Closed domain cardinality when known.
        closed_dom: Option<usize>,
    },
    /// `8`-bit `char` switch (`closed_dom == 256`).
    Char,
    /// `31`-bit polymorphic variant tag-hash switch.
    PolyVar,
    /// Sequential binary pattern test on the leading row.
    SingleTest(PatId),
}

/// Selects the optimal needed column index via Maranget's prefix + branching (`P`) heuristic.
///
/// # Arguments
/// * `heads` - Non-empty per-row [`MatrixCellHead`] matrix whose row `0` has at least one non-wild cell.
///
/// # Returns
/// Pair `(selected_col_idx, SwitchColKind)`.
pub(super) fn select_maranget_column(heads: &[Vec<MatrixCellHead>]) -> (usize, SwitchColKind) {
    let mut best_col = 0_usize;
    let mut best_kind = SwitchColKind::Int { closed_dom: None };
    let mut best_score = (0_usize, 0_usize);
    let mut found = false;
    for top_heads in heads.iter().take(1) {
        for (j, cell0) in top_heads.iter().enumerate() {
            let col_kind = match cell0 {
                MatrixCellHead::AdtCtor { .. } => SwitchColKind::Adt,
                MatrixCellHead::IntCases { closed_dom, .. } => SwitchColKind::Int {
                    closed_dom: *closed_dom,
                },
                MatrixCellHead::CharCases(_) => SwitchColKind::Char,
                MatrixCellHead::PolyVar { .. } => SwitchColKind::PolyVar,
                MatrixCellHead::SingleTest(pid) => SwitchColKind::SingleTest(*pid),
                MatrixCellHead::Wild
                | MatrixCellHead::Dead
                | MatrixCellHead::OrSplit(_, _)
                | MatrixCellHead::Tuple(_)
                | MatrixCellHead::Record(_)
                | MatrixCellHead::Lazy(_) => continue,
            };
            let mut prefix_len = 0_usize;
            let mut prefix_open = true;
            let mut distinct_cases = BTreeSet::new();
            for rh in heads {
                for cell in rh.iter().skip(j).take(1) {
                    if matches!(cell, MatrixCellHead::Wild) {
                        prefix_open = false;
                        continue;
                    }
                    if prefix_open {
                        prefix_len = prefix_len.saturating_add(1);
                    }
                    match cell {
                        MatrixCellHead::AdtCtor {
                            tag: AdtTagKind::Immediate(t),
                            ..
                        } => {
                            distinct_cases.insert((0_u8, *t));
                        }
                        MatrixCellHead::AdtCtor {
                            tag: AdtTagKind::Block(t),
                            ..
                        } => {
                            distinct_cases.insert((1_u8, *t));
                        }
                        MatrixCellHead::IntCases { vals, .. } | MatrixCellHead::CharCases(vals) => {
                            for &v in vals {
                                distinct_cases.insert((2_u8, v));
                            }
                        }
                        MatrixCellHead::PolyVar { hashes, .. } => {
                            for &h in hashes {
                                distinct_cases.insert((3_u8, h));
                            }
                        }
                        MatrixCellHead::SingleTest(_)
                        | MatrixCellHead::Tuple(_)
                        | MatrixCellHead::Record(_)
                        | MatrixCellHead::Lazy(_)
                        | MatrixCellHead::OrSplit(_, _)
                        | MatrixCellHead::Dead
                        | MatrixCellHead::Wild => {}
                    }
                }
            }
            let score = (prefix_len, distinct_cases.len());
            if !found || score > best_score {
                found = true;
                best_col = j;
                best_kind = col_kind;
                best_score = score;
            }
        }
    }
    (best_col, best_kind)
}

/// Emits an optimal branch or multi-way `hloml.switch_int` -> `cf.switch` terminator over `case_entries`.
///
/// When `default_blk` is `None` (statically exhaustive closed domain), promotes the most frequent
/// target [`BlockId`] in `case_entries` to `default:` and elides all matching case entries.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut_imm` - Immediate `!hloml.int`, `!hloml.bool`, or `!hloml.char` selector [`SsaVal`].
/// * `case_entries` - Non-empty sorted `(case_val, target_blk)` dispatch entries.
/// * `default_blk` - Optional fallback [`BlockId`] (`None` iff `case_entries` exhausts the domain).
pub(super) fn emit_domain_switch(
    fb: &mut FunctionBuilder,
    scrut_imm: SsaVal,
    case_entries: Vec<(i64, BlockId)>,
    default_blk: Option<BlockId>,
) {
    let effective_default = default_blk.unwrap_or_else(|| {
        let mut freq: BTreeMap<u32, (usize, BlockId)> = BTreeMap::new();
        for &(_, bid) in &case_entries {
            let entry = freq.entry(bid.raw()).or_insert((0, bid));
            entry.0 = entry.0.saturating_add(1);
        }
        let mut chosen = case_entries.last().map_or(BlockId::ENTRY, |&(_, bid)| bid);
        let mut best_cnt = 0_usize;
        for &(_, bid) in &case_entries {
            let cnt = freq.get(&bid.raw()).map_or(0, |&(c, _)| c);
            if cnt >= best_cnt {
                best_cnt = cnt;
                chosen = bid;
            }
        }
        chosen
    });

    let active: Vec<(i64, BlockId)> = case_entries
        .into_iter()
        .filter(|&(_, bid)| bid != effective_default)
        .collect();

    if active.is_empty() {
        fb.cf_br(effective_default, &[]);
        return;
    }
    if let [(val0, blk0)] = active.as_slice() {
        if scrut_imm.ty == MlirType::Hloml(HlomlType::Bool) {
            let cond = fb.hloml().bool_to_i1(scrut_imm);
            if *val0 == 1 {
                fb.cf_cond_br(cond, *blk0, &[], effective_default, &[]);
            } else {
                fb.cf_cond_br(cond, effective_default, &[], *blk0, &[]);
            }
            return;
        }
        let expected = if scrut_imm.ty == MlirType::Hloml(HlomlType::Char) {
            let byte = u8::try_from(*val0).unwrap_or(0);
            fb.hloml().const_char(byte)
        } else {
            fb.hloml().const_int(*val0)
        };
        let eq = fb.hloml().cmp(HlomlCmpPred::StructEq, scrut_imm, expected);
        let cond = fb.hloml().bool_to_i1(eq);
        fb.cf_cond_br(cond, *blk0, &[], effective_default, &[]);
        return;
    }

    let case_vals: Vec<i64> = active.iter().map(|(v, _)| *v).collect();
    let sel = fb.hloml().switch_int(scrut_imm, &case_vals);
    let cf_cases: Vec<(i64, BlockId, Vec<SsaVal>)> = active
        .into_iter()
        .map(|(v, b)| (v, b, Vec::new()))
        .collect();
    fb.cf_switch(sel, effective_default, &[], &cf_cases);
}

/// Key identifying a deduplicated specialized 0-arity scalar submatrix (`IntCases` / `CharCases`).
pub(super) type ScalarSubmatrixKey = Vec<(
    usize,
    Vec<Option<PatId>>,
    Vec<(String, u32)>,
    Vec<(String, u32)>,
)>;

/// Computes the canonical deduplication key for a specialized scalar submatrix.
///
/// # Arguments
/// * `sub_rows` - Specialized [`MatrixRow`] slice.
///
/// # Returns
/// [`ScalarSubmatrixKey`] uniquely identifying control flow and SSA bindings of `sub_rows`.
pub(super) fn scalar_submatrix_key(sub_rows: &[MatrixRow]) -> ScalarSubmatrixKey {
    sub_rows
        .iter()
        .map(|r| {
            let vals: Vec<(String, u32)> = r
                .bindings
                .vals
                .iter()
                .map(|(k, v)| (k.clone(), v.id))
                .collect();
            let mods: Vec<(String, u32)> = r
                .bindings
                .mods
                .iter()
                .map(|(k, v)| (k.clone(), v.id))
                .collect();
            (r.arm_idx, r.cells.clone(), vals, mods)
        })
        .collect()
}

/// Specializes `rows` at `col_idx` for a single scalar constant `cv` in `domain`.
///
/// # Arguments
/// * `col_idx` - Switched column index.
/// * `domain` - [`ScalarSwitchDomain`] (`Char256` or `IntOrBool`).
/// * `cv` - Scalar constant being specialized.
/// * `rows` - Parent [`MatrixRow`] slice.
/// * `heads` - Parent [`MatrixCellHead`] matrix.
///
/// # Returns
/// Specialized [`MatrixRow`] vector for `cv`.
pub(super) fn specialize_scalar_subrows(
    col_idx: usize,
    domain: ScalarSwitchDomain,
    cv: i64,
    rows: &[MatrixRow],
    heads: &[Vec<MatrixCellHead>],
) -> Vec<MatrixRow> {
    let is_char = matches!(domain, ScalarSwitchDomain::Char256);
    let mut sub_rows = Vec::new();
    for (r_idx, row) in rows.iter().enumerate() {
        let keep_cleared = match heads.get(r_idx).and_then(|h| h.get(col_idx)) {
            None | Some(MatrixCellHead::Wild) => Some(true),
            Some(MatrixCellHead::CharCases(vs)) if is_char => vs.contains(&cv).then_some(true),
            Some(MatrixCellHead::IntCases { vals, .. }) if !is_char => {
                vals.contains(&cv).then_some(true)
            }
            Some(
                MatrixCellHead::SingleTest(_)
                | MatrixCellHead::IntCases { .. }
                | MatrixCellHead::CharCases(_)
                | MatrixCellHead::AdtCtor { .. }
                | MatrixCellHead::PolyVar { .. }
                | MatrixCellHead::Tuple(_)
                | MatrixCellHead::Record(_)
                | MatrixCellHead::Lazy(_)
                | MatrixCellHead::OrSplit(_, _)
                | MatrixCellHead::Dead,
            ) => Some(false),
        };
        if let Some(clear_col) = keep_cleared {
            let mut cloned = row.clone();
            if clear_col {
                for slot in cloned.cells.iter_mut().skip(col_idx).take(1) {
                    *slot = None;
                }
            }
            let stops = cloned.is_unguarded_all_wild();
            sub_rows.push(cloned);
            if stops {
                break;
            }
        }
    }
    sub_rows
}

/// Compiles a scalar (`int`, `bool`, or `char`) multi-way switch column `col_idx` in the Maranget tree.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `acc` - Mutable [`MarangetTreeAcc`].
/// * `col_idx` - Selected column index.
/// * `domain` - [`ScalarSwitchDomain`] (`Char256` or `IntOrBool`).
/// * `matrix` - `(rows, heads, cols)` matrix state.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if recursive matrix compilation fails.
pub(super) fn compile_scalar_switch_column(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    acc: &mut MarangetTreeAcc,
    col_idx: usize,
    domain: ScalarSwitchDomain,
    matrix: (&[MatrixRow], &[Vec<MatrixCellHead>], &[ScrutineeSpec]),
) -> OlangResult<()> {
    let (rows, heads, cols) = matrix;
    let scrut = cols.get(col_idx).copied().unwrap_or(DUMMY_SCRUT);
    let (is_char, closed_dom) = match domain {
        ScalarSwitchDomain::Char256 => (true, Some(256)),
        ScalarSwitchDomain::IntOrBool { closed_dom } => (false, closed_dom),
    };
    let mut all_vals = BTreeSet::new();
    for rh in heads {
        match rh.get(col_idx) {
            Some(MatrixCellHead::CharCases(vs)) if is_char => all_vals.extend(vs.iter().copied()),
            Some(MatrixCellHead::IntCases { vals, .. }) if !is_char => {
                all_vals.extend(vals.iter().copied());
            }
            _ => {}
        }
    }

    let entry_blk = fb.current_block();
    let mut dedup_blks: BTreeMap<ScalarSubmatrixKey, BlockId> = BTreeMap::new();
    let mut pending_submatrices: Vec<(BlockId, Vec<MatrixRow>, Vec<ScrutineeSpec>)> = Vec::new();
    let mut case_entries: Vec<(i64, BlockId)> = Vec::with_capacity(all_vals.len());

    for &cv in &all_vals {
        let mut sub_rows = specialize_scalar_subrows(col_idx, domain, cv, rows, heads);
        let key = scalar_submatrix_key(&sub_rows);
        let target_blk = if let Some(&existing) = dedup_blks.get(&key) {
            existing
        } else {
            let (b_id, _) = fb.create_block(&[]);
            dedup_blks.insert(key, b_id);
            let mut sub_cols = cols.to_vec();
            prune_all_wild_columns(&mut sub_rows, &mut sub_cols);
            pending_submatrices.push((b_id, sub_rows, sub_cols));
            b_id
        };
        case_entries.push((cv, target_blk));
    }

    let default_blk = if closed_dom == Some(all_vals.len()) {
        None
    } else {
        let mut def_rows = Vec::new();
        for (r_idx, row) in rows.iter().enumerate() {
            let matched_domain = matches!(
                (is_char, heads.get(r_idx).and_then(|h| h.get(col_idx))),
                (true, Some(MatrixCellHead::CharCases(_)))
                    | (false, Some(MatrixCellHead::IntCases { .. }))
            );
            if !matched_domain {
                let cloned = row.clone();
                let stops = cloned.is_unguarded_all_wild();
                def_rows.push(cloned);
                if stops {
                    break;
                }
            }
        }
        let key = scalar_submatrix_key(&def_rows);
        if let Some(&existing) = dedup_blks.get(&key) {
            Some(existing)
        } else {
            let (b_id, _) = fb.create_block(&[]);
            let mut def_cols = cols.to_vec();
            prune_all_wild_columns(&mut def_rows, &mut def_cols);
            pending_submatrices.push((b_id, def_rows, def_cols));
            Some(b_id)
        }
    };

    fb.switch_to_block(entry_blk)?;
    let target_ty = if is_char {
        MlirType::Hloml(HlomlType::Char)
    } else if closed_dom == Some(2) {
        MlirType::Hloml(HlomlType::Bool)
    } else {
        MlirType::Hloml(HlomlType::Int)
    };
    let scrut_imm = fb.hloml().coerce_to(scrut.val, target_ty);
    emit_domain_switch(fb, scrut_imm, case_entries, default_blk);

    for (b_id, sub_rows, sub_cols) in pending_submatrices {
        fb.switch_to_block(b_id)?;
        compile_maranget_matrix(ctx, fb, acc, sub_rows, sub_cols)?;
    }
    Ok(())
}

/// Collects the specialized submatrix rows and referenced payload slot offsets for `target_tag` at `col_idx`.
///
/// # Arguments
/// * `col_idx` - Switched column index.
/// * `target_tag` - [`AdtTagKind`] being specialized.
/// * `rows` - Parent [`MatrixRow`] slice.
/// * `heads` - Parent [`MatrixCellHead`] matrix.
///
/// # Returns
/// Pair `(ordered_payload_slots, specialized_sub_rows)`.
pub(super) fn collect_specialized_adt_subrows(
    col_idx: usize,
    target_tag: AdtTagKind,
    rows: &[MatrixRow],
    heads: &[Vec<MatrixCellHead>],
) -> (Vec<i64>, Vec<MatrixRow>) {
    let mut needed_slots = BTreeSet::new();
    for rh in heads {
        if let Some(MatrixCellHead::AdtCtor { tag, sub_slots }) = rh.get(col_idx)
            && *tag == target_tag
        {
            for &(slot_i, _) in sub_slots {
                needed_slots.insert(slot_i);
            }
        }
    }
    let ordered_slots: Vec<i64> = needed_slots.into_iter().collect();
    let mut sub_rows = Vec::new();
    for (r_idx, row) in rows.iter().enumerate() {
        match heads.get(r_idx).and_then(|h| h.get(col_idx)) {
            Some(MatrixCellHead::AdtCtor { tag, sub_slots }) => {
                if *tag != target_tag {
                    continue;
                }
                let mut cloned = row.clone();
                for slot in cloned.cells.iter_mut().skip(col_idx).take(1) {
                    *slot = None;
                }
                for &want_slot in &ordered_slots {
                    let sub_pat = sub_slots
                        .iter()
                        .find(|&&(s, _)| s == want_slot)
                        .map(|&(_, p)| p);
                    cloned.cells.push(sub_pat);
                }
                let stops = cloned.is_unguarded_all_wild();
                sub_rows.push(cloned);
                if stops {
                    break;
                }
            }
            None | Some(MatrixCellHead::Wild) => {
                let mut cloned = row.clone();
                cloned
                    .cells
                    .extend(std::iter::repeat_n(None, ordered_slots.len()));
                let stops = cloned.is_unguarded_all_wild();
                sub_rows.push(cloned);
                if stops {
                    break;
                }
            }
            Some(
                MatrixCellHead::SingleTest(_)
                | MatrixCellHead::IntCases { .. }
                | MatrixCellHead::CharCases(_)
                | MatrixCellHead::PolyVar { .. }
                | MatrixCellHead::Tuple(_)
                | MatrixCellHead::Record(_)
                | MatrixCellHead::Lazy(_)
                | MatrixCellHead::OrSplit(_, _)
                | MatrixCellHead::Dead,
            ) => {
                let mut cloned = row.clone();
                cloned
                    .cells
                    .extend(std::iter::repeat_n(None, ordered_slots.len()));
                sub_rows.push(cloned);
            }
        }
    }
    (ordered_slots, sub_rows)
}

/// Specializes `(rows, heads, cols)` at `col_idx` for a single [`AdtTagKind`] constructor into a new block.
///
/// Projects any referenced block payload slots **strictly once** inside the constructor's target block.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `acc` - Mutable [`MarangetTreeAcc`].
/// * `col_idx` - Switched column index.
/// * `target_tag` - [`AdtTagKind`] being specialized.
/// * `matrix` - `(rows, heads, cols)` parent matrix.
/// * `dedup_imm` - Deduplication cache for 0-arity immediate constructor submatrices.
///
/// # Returns
/// Target [`BlockId`] for `target_tag`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if recursive matrix compilation fails.
pub(super) fn specialize_adt_tag_arm(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    acc: &mut MarangetTreeAcc,
    col_idx: usize,
    target_tag: AdtTagKind,
    matrix: (&[MatrixRow], &[Vec<MatrixCellHead>], &[ScrutineeSpec]),
    dedup_imm: &mut BTreeMap<ScalarSubmatrixKey, BlockId>,
) -> OlangResult<BlockId> {
    let (rows, heads, cols) = matrix;
    let scrut_val = cols.get(col_idx).copied().unwrap_or(DUMMY_SCRUT).val;
    let (ordered_slots, mut sub_rows) =
        collect_specialized_adt_subrows(col_idx, target_tag, rows, heads);

    if ordered_slots.is_empty() {
        let key = scalar_submatrix_key(&sub_rows);
        if let Some(&existing) = dedup_imm.get(&key) {
            return Ok(existing);
        }
        let (arm_blk, _) = fb.create_block(&[]);
        dedup_imm.insert(key, arm_blk);
        fb.switch_to_block(arm_blk)?;
        let mut sub_cols = cols.to_vec();
        prune_all_wild_columns(&mut sub_rows, &mut sub_cols);
        compile_maranget_matrix(ctx, fb, acc, sub_rows, sub_cols)?;
        return Ok(arm_blk);
    }

    let (arm_blk, _) = fb.create_block(&[]);
    fb.switch_to_block(arm_blk)?;
    let mut sub_cols = cols.to_vec();
    for (ord_pos, &slot_i) in ordered_slots.iter().enumerate() {
        let pos = cols.len().saturating_add(ord_pos);
        let child_sem = sub_rows
            .iter()
            .filter_map(|r| r.cells.get(pos).copied().flatten())
            .find_map(|pid| ctx.typed.pat_types.get(&pid).copied());
        let idx_v = fb.hloml().const_int(slot_i);
        let fv = fb
            .hloml()
            .project_field(scrut_val, idx_v, MlirType::Hloml(HlomlType::Val));
        sub_cols.push(ScrutineeSpec {
            val: fv,
            sem_ty: child_sem,
        });
    }
    prune_all_wild_columns(&mut sub_rows, &mut sub_cols);
    compile_maranget_matrix(ctx, fb, acc, sub_rows, sub_cols)?;
    Ok(arm_blk)
}

/// Bundled immediate/block ADT dispatch tables and fallback targets for [`emit_adt_tag_partition_dispatch`].
pub(super) struct AdtPartitionDispatch {
    /// Scrutinee [`SsaVal`].
    pub(super) scrut_val: SsaVal,
    /// Closed ADT `(total_immediate_ctors, total_block_ctors)` counts when statically closed.
    pub(super) adt_counts: Option<(usize, usize)>,
    /// Specialized `(imm_tag, target_blk)` arms.
    pub(super) imm_entries: Vec<(i64, BlockId)>,
    /// Specialized `(blk_tag, target_blk)` arms.
    pub(super) blk_entries: Vec<(i64, BlockId)>,
    /// Fallback block when neither immediate nor block arm matches.
    pub(super) shared_default_blk: Option<BlockId>,
    /// Fallback block for immediate dispatch (`None` when immediate domain is exhausted).
    pub(super) imm_def: Option<BlockId>,
    /// Fallback block for block dispatch (`None` when block domain is exhausted).
    pub(super) blk_def: Option<BlockId>,
}

/// Emits the entry-block immediate-vs-block tag partition and `hloml.switch_int` jump tables for [`AdtPartitionDispatch`].
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `entry_blk` - Entry [`BlockId`] of the ADT switch node.
/// * `disp` - [`AdtPartitionDispatch`] specification.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if switching blocks fails.
pub(super) fn emit_adt_tag_partition_dispatch(
    fb: &mut FunctionBuilder,
    entry_blk: BlockId,
    disp: AdtPartitionDispatch,
) -> OlangResult<()> {
    fb.switch_to_block(entry_blk)?;
    if disp.blk_entries.is_empty() {
        if disp.adt_counts.is_some_and(|(_, tb)| tb == 0) {
            let scrut_i = fb
                .hloml()
                .coerce_to(disp.scrut_val, MlirType::Hloml(HlomlType::Int));
            emit_domain_switch(fb, scrut_i, disp.imm_entries, disp.imm_def);
        } else {
            let tag = fb.hloml().read_tag(disp.scrut_val);
            emit_domain_switch(fb, tag, disp.imm_entries, disp.shared_default_blk);
        }
    } else if disp.imm_entries.is_empty() {
        let tag = fb.hloml().read_tag(disp.scrut_val);
        let c4096 = fb.hloml().const_int(4096);
        let btag = fb.hloml().int_binop(HlomlIntBinOp::Sub, tag, c4096);
        let only_blk_def = if disp.adt_counts.is_some_and(|(ti, _)| ti == 0) {
            disp.blk_def
        } else {
            disp.shared_default_blk
        };
        emit_domain_switch(fb, btag, disp.blk_entries, only_blk_def);
    } else if disp.imm_def.is_none() && disp.imm_entries.len() == 1 {
        let &(imm_t, imm_b) = disp.imm_entries.first().unwrap_or(&(0, entry_blk));
        let s_val = fb
            .hloml()
            .coerce_to(disp.scrut_val, MlirType::Hloml(HlomlType::Val));
        let c_tag = fb.hloml().const_int(imm_t);
        let t_val = fb.hloml().coerce_to(c_tag, MlirType::Hloml(HlomlType::Val));
        let eq = fb.hloml().cmp(HlomlCmpPred::PhysEq, s_val, t_val);
        let cond = fb.hloml().bool_to_i1(eq);
        if disp.blk_def.is_none() && disp.blk_entries.len() == 1 {
            let &(_, blk_b) = disp.blk_entries.first().unwrap_or(&(0, entry_blk));
            fb.cf_cond_br(cond, imm_b, &[], blk_b, &[]);
        } else {
            let (blk_disp, _) = fb.create_block(&[]);
            fb.cf_cond_br(cond, imm_b, &[], blk_disp, &[]);
            fb.switch_to_block(blk_disp)?;
            let tag = fb.hloml().read_tag(disp.scrut_val);
            let c4096 = fb.hloml().const_int(4096);
            let btag = fb.hloml().int_binop(HlomlIntBinOp::Sub, tag, c4096);
            emit_domain_switch(fb, btag, disp.blk_entries, disp.blk_def);
        }
    } else {
        let tag = fb.hloml().read_tag(disp.scrut_val);
        let c4096 = fb.hloml().const_int(4096);
        let is_imm = fb.hloml().cmp(HlomlCmpPred::Lt, tag, c4096);
        let is_imm_i1 = fb.hloml().bool_to_i1(is_imm);
        let (imm_disp, _) = fb.create_block(&[]);
        let (blk_disp, _) = fb.create_block(&[]);
        fb.cf_cond_br(is_imm_i1, imm_disp, &[], blk_disp, &[]);

        fb.switch_to_block(imm_disp)?;
        emit_domain_switch(fb, tag, disp.imm_entries, disp.imm_def);

        fb.switch_to_block(blk_disp)?;
        let btag = fb.hloml().int_binop(HlomlIntBinOp::Sub, tag, c4096);
        emit_domain_switch(fb, btag, disp.blk_entries, disp.blk_def);
    }
    Ok(())
}

/// Compiles an ADT constructor column `col_idx`, partitioning immediate vs block constructors **once**
/// and emitting dense `0`-based `hloml.switch_int` -> `cf.switch` (`llvm.switch`) jump tables.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `acc` - Mutable [`MarangetTreeAcc`].
/// * `col_idx` - Selected column index.
/// * `matrix` - `(rows, heads, cols)` matrix state.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if recursive matrix compilation fails.
pub(super) fn compile_adt_switch_column(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    acc: &mut MarangetTreeAcc,
    col_idx: usize,
    matrix: (&[MatrixRow], &[Vec<MatrixCellHead>], &[ScrutineeSpec]),
) -> OlangResult<()> {
    let (rows, heads, cols) = matrix;
    let scrut = cols.get(col_idx).copied().unwrap_or(DUMMY_SCRUT);
    let adt_counts = closed_adt_counts(ctx, scrut.sem_ty);

    let mut imm_tags = BTreeSet::new();
    let mut blk_tags = BTreeSet::new();
    for rh in heads {
        if let Some(MatrixCellHead::AdtCtor { tag, .. }) = rh.get(col_idx) {
            match *tag {
                AdtTagKind::Immediate(t) => {
                    imm_tags.insert(t);
                }
                AdtTagKind::Block(t) => {
                    blk_tags.insert(t);
                }
            }
        }
    }

    let entry_blk = fb.current_block();
    let mut dedup_imm: BTreeMap<ScalarSubmatrixKey, BlockId> = BTreeMap::new();
    let mut imm_entries = Vec::with_capacity(imm_tags.len());
    for &t in &imm_tags {
        let tag = AdtTagKind::Immediate(t);
        let b_id = specialize_adt_tag_arm(ctx, fb, acc, col_idx, tag, matrix, &mut dedup_imm)?;
        imm_entries.push((t, b_id));
    }
    let mut blk_entries = Vec::with_capacity(blk_tags.len());
    for &t in &blk_tags {
        let tag = AdtTagKind::Block(t);
        let b_id = specialize_adt_tag_arm(ctx, fb, acc, col_idx, tag, matrix, &mut dedup_imm)?;
        blk_entries.push((t, b_id));
    }

    let imm_exhausted = adt_counts.is_some_and(|(ti, _)| imm_tags.len() == ti);
    let blk_exhausted = adt_counts.is_some_and(|(_, tb)| blk_tags.len() == tb);
    let shared_default_blk = if imm_exhausted && blk_exhausted {
        None
    } else {
        let mut def_rows = Vec::new();
        for (r_idx, row) in rows.iter().enumerate() {
            if !matches!(
                heads.get(r_idx).and_then(|h| h.get(col_idx)),
                Some(MatrixCellHead::AdtCtor { .. })
            ) {
                let cloned = row.clone();
                let stops = cloned.is_unguarded_all_wild();
                def_rows.push(cloned);
                if stops {
                    break;
                }
            }
        }
        let key = scalar_submatrix_key(&def_rows);
        if let Some(&existing) = dedup_imm.get(&key) {
            Some(existing)
        } else {
            let (def_b, _) = fb.create_block(&[]);
            fb.switch_to_block(def_b)?;
            let mut def_cols = cols.to_vec();
            prune_all_wild_columns(&mut def_rows, &mut def_cols);
            compile_maranget_matrix(ctx, fb, acc, def_rows, def_cols)?;
            Some(def_b)
        }
    };

    emit_adt_tag_partition_dispatch(
        fb,
        entry_blk,
        AdtPartitionDispatch {
            scrut_val: scrut.val,
            adt_counts,
            imm_entries,
            blk_entries,
            shared_default_blk,
            imm_def: if imm_exhausted {
                None
            } else {
                shared_default_blk
            },
            blk_def: if blk_exhausted {
                None
            } else {
                shared_default_blk
            },
        },
    )
}

/// Collects the specialized submatrix rows for polymorphic-variant hash `hv` at `col_idx`.
///
/// # Arguments
/// * `col_idx` - Switched column index.
/// * `hv` - 31-bit polymorphic variant tag hash being specialized.
/// * `rows` - Parent [`MatrixRow`] slice.
/// * `heads` - Parent [`MatrixCellHead`] matrix.
///
/// # Returns
/// Pair `(has_payload_column, specialized_sub_rows)`.
pub(super) fn collect_specialized_poly_var_subrows(
    col_idx: usize,
    hv: i64,
    rows: &[MatrixRow],
    heads: &[Vec<MatrixCellHead>],
) -> (bool, Vec<MatrixRow>) {
    let has_payload = heads.iter().any(|rh| {
        matches!(
            rh.get(col_idx),
            Some(MatrixCellHead::PolyVar { hashes, arg: Some(_) }) if hashes.contains(&hv)
        )
    });
    let mut sub_rows = Vec::new();
    for (r_idx, row) in rows.iter().enumerate() {
        match heads.get(r_idx).and_then(|h| h.get(col_idx)) {
            Some(MatrixCellHead::PolyVar { hashes, arg }) => {
                if !hashes.contains(&hv) {
                    continue;
                }
                let mut cloned = row.clone();
                for slot in cloned.cells.iter_mut().skip(col_idx).take(1) {
                    *slot = None;
                }
                if has_payload {
                    cloned.cells.push(*arg);
                }
                let stops = cloned.is_unguarded_all_wild();
                sub_rows.push(cloned);
                if stops {
                    break;
                }
            }
            None | Some(MatrixCellHead::Wild) => {
                let mut cloned = row.clone();
                if has_payload {
                    cloned.cells.push(None);
                }
                let stops = cloned.is_unguarded_all_wild();
                sub_rows.push(cloned);
                if stops {
                    break;
                }
            }
            Some(
                MatrixCellHead::SingleTest(_)
                | MatrixCellHead::IntCases { .. }
                | MatrixCellHead::CharCases(_)
                | MatrixCellHead::AdtCtor { .. }
                | MatrixCellHead::Tuple(_)
                | MatrixCellHead::Record(_)
                | MatrixCellHead::Lazy(_)
                | MatrixCellHead::OrSplit(_, _)
                | MatrixCellHead::Dead,
            ) => {
                let mut cloned = row.clone();
                if has_payload {
                    cloned.cells.push(None);
                }
                sub_rows.push(cloned);
            }
        }
    }
    (has_payload, sub_rows)
}

/// Compiles a 31-bit polymorphic variant hash switch column `col_idx` via `hloml.poly_var_hash` + `hloml.switch_int`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `acc` - Mutable [`MarangetTreeAcc`].
/// * `col_idx` - Selected column index.
/// * `matrix` - `(rows, heads, cols)` matrix state.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if recursive matrix compilation fails.
pub(super) fn compile_poly_var_switch_column(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    acc: &mut MarangetTreeAcc,
    col_idx: usize,
    matrix: (&[MatrixRow], &[Vec<MatrixCellHead>], &[ScrutineeSpec]),
) -> OlangResult<()> {
    let (rows, heads, cols) = matrix;
    let scrut_val = cols.get(col_idx).copied().unwrap_or(DUMMY_SCRUT).val;

    let mut all_hashes = BTreeSet::new();
    for rh in heads {
        if let Some(MatrixCellHead::PolyVar { hashes, .. }) = rh.get(col_idx) {
            all_hashes.extend(hashes.iter().copied());
        }
    }

    let entry_blk = fb.current_block();
    let mut dedup_nullary: BTreeMap<ScalarSubmatrixKey, BlockId> = BTreeMap::new();
    let mut case_entries = Vec::with_capacity(all_hashes.len());

    for &hv in &all_hashes {
        let (has_payload, mut sub_rows) =
            collect_specialized_poly_var_subrows(col_idx, hv, rows, heads);
        let target_blk = if has_payload {
            let (b_id, _) = fb.create_block(&[]);
            fb.switch_to_block(b_id)?;
            let idx1 = fb.hloml().const_int(1);
            let payload =
                fb.hloml()
                    .project_field(scrut_val, idx1, MlirType::Hloml(HlomlType::Val));
            let child_sem = sub_rows
                .iter()
                .filter_map(|r| r.cells.get(cols.len()).copied().flatten())
                .find_map(|pid| ctx.typed.pat_types.get(&pid).copied());
            let mut sub_cols = cols.to_vec();
            sub_cols.push(ScrutineeSpec {
                val: payload,
                sem_ty: child_sem,
            });
            prune_all_wild_columns(&mut sub_rows, &mut sub_cols);
            compile_maranget_matrix(ctx, fb, acc, sub_rows, sub_cols)?;
            b_id
        } else {
            let key = scalar_submatrix_key(&sub_rows);
            if let Some(&existing) = dedup_nullary.get(&key) {
                existing
            } else {
                let (b_id, _) = fb.create_block(&[]);
                dedup_nullary.insert(key, b_id);
                fb.switch_to_block(b_id)?;
                let mut sub_cols = cols.to_vec();
                prune_all_wild_columns(&mut sub_rows, &mut sub_cols);
                compile_maranget_matrix(ctx, fb, acc, sub_rows, sub_cols)?;
                b_id
            }
        };
        case_entries.push((hv, target_blk));
    }

    let mut def_rows = Vec::new();
    for (r_idx, row) in rows.iter().enumerate() {
        if !matches!(
            heads.get(r_idx).and_then(|h| h.get(col_idx)),
            Some(MatrixCellHead::PolyVar { .. })
        ) {
            let cloned = row.clone();
            let stops = cloned.is_unguarded_all_wild();
            def_rows.push(cloned);
            if stops {
                break;
            }
        }
    }
    let def_key = scalar_submatrix_key(&def_rows);
    let def_blk = if let Some(&existing) = dedup_nullary.get(&def_key) {
        existing
    } else {
        let (b_id, _) = fb.create_block(&[]);
        fb.switch_to_block(b_id)?;
        let mut def_cols = cols.to_vec();
        prune_all_wild_columns(&mut def_rows, &mut def_cols);
        compile_maranget_matrix(ctx, fb, acc, def_rows, def_cols)?;
        b_id
    };

    fb.switch_to_block(entry_blk)?;
    let pv_hash = fb.hloml().poly_var_hash(scrut_val);
    emit_domain_switch(fb, pv_hash, case_entries, Some(def_blk));
    Ok(())
}

/// Compiles a single-row test cell (`MatrixCellHead::SingleTest`) on the leading row of `full_rows` at `col_idx`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `acc` - Mutable [`MarangetTreeAcc`].
/// * `col_idx` - Selected column index.
/// * `pat_id` - Single-test [`PatId`] in the leading row.
/// * `full_rows` - Non-empty normalized [`MatrixRow`] vector.
/// * `cols` - Active [`ScrutineeSpec`] column vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if pattern lowering fails.
pub(super) fn compile_single_test_column(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    acc: &mut MarangetTreeAcc,
    col_idx: usize,
    pat_id: PatId,
    mut full_rows: Vec<MatrixRow>,
    cols: Vec<ScrutineeSpec>,
) -> OlangResult<()> {
    let rest_rows: Vec<MatrixRow> = full_rows.drain(1..).collect();
    let scrut = cols.get(col_idx).copied().unwrap_or(DUMMY_SCRUT);
    let (miss_blk, _) = fb.create_block(&[]);
    let mut hit_rows = Vec::with_capacity(rest_rows.len().saturating_add(1));
    let mut stops = false;
    for mut top_row in full_rows {
        compile_single_pattern(ctx, fb, pat_id, scrut, miss_blk, &mut top_row.bindings)?;
        for slot in top_row.cells.iter_mut().skip(col_idx).take(1) {
            *slot = None;
        }
        stops = top_row.is_unguarded_all_wild();
        hit_rows.push(top_row);
    }
    if !stops {
        hit_rows.extend(rest_rows.clone());
    }
    let mut hit_cols = cols.clone();
    prune_all_wild_columns(&mut hit_rows, &mut hit_cols);
    compile_maranget_matrix(ctx, fb, acc, hit_rows, hit_cols)?;

    fb.switch_to_block(miss_blk)?;
    let mut miss_rows = rest_rows;
    let mut miss_cols = cols;
    prune_all_wild_columns(&mut miss_rows, &mut miss_cols);
    compile_maranget_matrix(ctx, fb, acc, miss_rows, miss_cols)
}

/// Recursively compiles a Maranget pattern matrix `(rows, cols)` into an optimal decision-tree CFG.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `acc` - Mutable [`MarangetTreeAcc`].
/// * `rows` - Active [`MatrixRow`] vector.
/// * `cols` - Active [`ScrutineeSpec`] column vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if pattern or guard lowering fails.
pub(super) fn compile_maranget_matrix(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    acc: &mut MarangetTreeAcc,
    rows: Vec<MatrixRow>,
    cols: Vec<ScrutineeSpec>,
) -> OlangResult<()> {
    let (norm_rows, heads) = normalize_matrix_rows(ctx, fb, rows, &cols)?;
    let mut row_iter = norm_rows.into_iter();
    let Some(top_row) = row_iter.next() else {
        acc.fail_preds.push(fb.current_block());
        return Ok(());
    };
    let rest_rows: Vec<MatrixRow> = row_iter.collect();

    if top_row.cells.iter().all(Option::is_none) {
        if let Some(guard_id) = top_row.guard {
            let saved_vals = ctx.val_env.clone();
            let saved_mods = ctx.mod_env.clone();
            install_bindings(ctx, &top_row.bindings);
            let g_res = lower_expr(ctx, fb, guard_id);
            ctx.val_env = saved_vals;
            ctx.mod_env = saved_mods;
            let g_val = g_res?;
            let g_i1 = fb.hloml().bool_to_i1(g_val);
            let (hit_blk, _) = fb.create_block(&[]);
            let (miss_blk, _) = fb.create_block(&[]);
            fb.cf_cond_br(g_i1, hit_blk, &[], miss_blk, &[]);
            for hits in acc.arm_hits.iter_mut().skip(top_row.arm_idx).take(1) {
                hits.push((hit_blk, top_row.bindings.clone()));
            }
            fb.switch_to_block(miss_blk)?;
            return compile_maranget_matrix(ctx, fb, acc, rest_rows, cols);
        }
        for hits in acc.arm_hits.iter_mut().skip(top_row.arm_idx).take(1) {
            hits.push((fb.current_block(), top_row.bindings.clone()));
        }
        return Ok(());
    }

    let mut full_rows = Vec::with_capacity(rest_rows.len().saturating_add(1));
    full_rows.push(top_row);
    full_rows.extend(rest_rows);

    if let Some((expand_col, expand_kind)) = find_expandable_column(&heads) {
        let (exp_rows, exp_cols) = expand_product_or_lazy_column(
            ctx,
            fb,
            expand_col,
            &expand_kind,
            full_rows,
            &heads,
            cols,
        );
        return compile_maranget_matrix(ctx, fb, acc, exp_rows, exp_cols);
    }

    let (col_idx, col_kind) = select_maranget_column(&heads);
    match col_kind {
        SwitchColKind::Adt => {
            compile_adt_switch_column(ctx, fb, acc, col_idx, (&full_rows, &heads, &cols))
        }
        SwitchColKind::Int { closed_dom } => compile_scalar_switch_column(
            ctx,
            fb,
            acc,
            col_idx,
            ScalarSwitchDomain::IntOrBool { closed_dom },
            (&full_rows, &heads, &cols),
        ),
        SwitchColKind::Char => compile_scalar_switch_column(
            ctx,
            fb,
            acc,
            col_idx,
            ScalarSwitchDomain::Char256,
            (&full_rows, &heads, &cols),
        ),
        SwitchColKind::PolyVar => {
            compile_poly_var_switch_column(ctx, fb, acc, col_idx, (&full_rows, &heads, &cols))
        }
        SwitchColKind::SingleTest(pat_id) => {
            compile_single_test_column(ctx, fb, acc, col_idx, pat_id, full_rows, cols)
        }
    }
}
