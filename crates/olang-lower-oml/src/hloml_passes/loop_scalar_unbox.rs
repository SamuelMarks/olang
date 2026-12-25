// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! 63-bit integer arithmetic helpers, loop-carried scalar unboxing, and bounded pure-int loop evaluation.

use super::const_fold_dce::{emit_const_int63, fold_scalars_and_unbox_in_fn};
use super::{find_attr, hloml_op_at};
use crate::sroa_refs::block_idx_usize;
use crate::sroa_refs::fold_single_predecessor_block_args;
use crate::sroa_refs::remove_unreachable_blocks;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::BlockId;
use olang_mlir::builder::BlockSpec;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirModuleSpec;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_types::ocaml_abi::OcamlInt63;
use std::collections::BTreeMap;

/// Strongly typed 63-bit OCaml integer binary operation kind for [`fold_int63_binop`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Int63BinOp {
    /// 63-bit wrapping addition (`hloml.int_add`).
    Add,
    /// 63-bit wrapping subtraction (`hloml.int_sub`).
    Sub,
    /// 63-bit wrapping multiplication (`hloml.int_mul`).
    Mul,
    /// 63-bit signed truncating division (`hloml.int_div`).
    Div,
    /// 63-bit signed remainder (`hloml.int_rem`).
    Rem,
    /// 63-bit bitwise AND (`hloml.int_and`).
    And,
    /// 63-bit bitwise OR (`hloml.int_or`).
    Or,
    /// 63-bit bitwise XOR (`hloml.int_xor`).
    Xor,
    /// 63-bit logical left shift (`hloml.int_shl`).
    Shl,
    /// 63-bit logical right shift (`hloml.int_lshr`).
    Lshr,
    /// 63-bit arithmetic right shift (`hloml.int_ashr`).
    Ashr,
}

impl Int63BinOp {
    /// Parses an `hloml.int_*` operation name into [`Int63BinOp`].
    ///
    /// # Arguments
    /// * `op_name` - Candidate MLIR operation name.
    ///
    /// # Returns
    /// Matching [`Int63BinOp`], or `None` if `op_name` is not a binary 63-bit integer op.
    pub(super) fn from_op_name(op_name: &str) -> Option<Self> {
        match op_name {
            "hloml.int_add" => Some(Self::Add),
            "hloml.int_sub" => Some(Self::Sub),
            "hloml.int_mul" => Some(Self::Mul),
            "hloml.int_div" => Some(Self::Div),
            "hloml.int_rem" => Some(Self::Rem),
            "hloml.int_and" => Some(Self::And),
            "hloml.int_or" => Some(Self::Or),
            "hloml.int_xor" => Some(Self::Xor),
            "hloml.int_shl" => Some(Self::Shl),
            "hloml.int_lshr" => Some(Self::Lshr),
            "hloml.int_ashr" => Some(Self::Ashr),
            _ => None,
        }
    }
}

/// Evaluates a pure binary 63-bit two's-complement [`OcamlInt63`] arithmetic operation when safe to fold.
///
/// Division and remainder by `0` return `None` so runtime `Division_by_zero` semantics are preserved.
///
/// # Arguments
/// * `binop` - [`Int63BinOp`] binary operation kind.
/// * `lhs` - Left [`OcamlInt63`] constant.
/// * `rhs` - Right [`OcamlInt63`] constant.
///
/// # Returns
/// Folded [`OcamlInt63`] if constant-foldable.
pub(super) fn fold_int63_binop(
    binop: Int63BinOp,
    lhs: OcamlInt63,
    rhs: OcamlInt63,
) -> Option<OcamlInt63> {
    let a = lhs.raw();
    let b = rhs.raw();
    match binop {
        Int63BinOp::Add => Some(OcamlInt63::from_wrapping_i64(a.wrapping_add(b))),
        Int63BinOp::Sub => Some(OcamlInt63::from_wrapping_i64(a.wrapping_sub(b))),
        Int63BinOp::Mul => Some(OcamlInt63::from_wrapping_i64(a.wrapping_mul(b))),
        Int63BinOp::Div => a.checked_div(b).map(OcamlInt63::from_wrapping_i64),
        Int63BinOp::Rem => a.checked_rem(b).map(OcamlInt63::from_wrapping_i64),
        Int63BinOp::And => Some(OcamlInt63::from_wrapping_i64(a & b)),
        Int63BinOp::Or => Some(OcamlInt63::from_wrapping_i64(a | b)),
        Int63BinOp::Xor => Some(OcamlInt63::from_wrapping_i64(a ^ b)),
        Int63BinOp::Shl => {
            let sh = u32::try_from(b & 63).unwrap_or(0);
            Some(OcamlInt63::from_wrapping_i64(a.wrapping_shl(sh)))
        }
        Int63BinOp::Lshr => {
            let sh = u32::try_from(b & 63).unwrap_or(0);
            let mask63 = u64::MAX >> 1;
            let unsigned63 = u64::from_ne_bytes(a.to_ne_bytes()) & mask63;
            let shifted = unsigned63.wrapping_shr(sh);
            Some(OcamlInt63::from_wrapping_i64(i64::from_ne_bytes(
                shifted.to_ne_bytes(),
            )))
        }
        Int63BinOp::Ashr => {
            let sh = u32::try_from(b & 63).unwrap_or(0);
            Some(OcamlInt63::from_wrapping_i64(a.wrapping_shr(sh)))
        }
    }
}

/// Evaluates a constant `hloml.cmp` predicate on two [`OcamlInt63`] constants.
///
/// # Arguments
/// * `pred` - Predicate string (`"eq"`, `"ne"`, `"lt"`, `"le"`, `"gt"`, `"ge"`, `"phys_eq"`, `"phys_ne"`).
/// * `lhs` - Left [`OcamlInt63`].
/// * `rhs` - Right [`OcamlInt63`].
///
/// # Returns
/// Optional [`AttrFlag`] comparison outcome.
pub(super) fn fold_int63_cmp(pred: &str, lhs: OcamlInt63, rhs: OcamlInt63) -> Option<AttrFlag> {
    let a = lhs.raw();
    let b = rhs.raw();
    let res = match pred {
        "eq" | "phys_eq" => a == b,
        "ne" | "phys_ne" => a != b,
        "lt" => a < b,
        "le" => a <= b,
        "gt" => a > b,
        "ge" => a >= b,
        _ => return None,
    };
    Some(if res {
        AttrFlag::Enabled
    } else {
        AttrFlag::Disabled
    })
}

/// Maps a boxed scalar `hloml` block argument type to its `(raw_scalar_ty, rebox_op_name)`.
///
/// # Arguments
/// * `ty` - Block parameter [`MlirType`].
///
/// # Returns
/// Optional `(raw_scalar_ty, box_op_name)` pair.
pub(super) const fn classify_boxable_block_arg(ty: MlirType) -> Option<(MlirType, &'static str)> {
    match ty {
        MlirType::Hloml(HlomlType::Float) => Some((
            MlirType::Builtin(BuiltinScalarType::F64),
            "hloml.const_float",
        )),
        MlirType::Hloml(HlomlType::Int32) => {
            Some((MlirType::Builtin(BuiltinScalarType::I32), "hloml.box_int32"))
        }
        MlirType::Hloml(HlomlType::Int64) => {
            Some((MlirType::Builtin(BuiltinScalarType::I64), "hloml.box_int64"))
        }
        MlirType::Hloml(HlomlType::Nativeint) => Some((
            MlirType::Builtin(BuiltinScalarType::I64),
            "hloml.box_nativeint",
        )),
        MlirType::Hloml(_) | MlirType::Oml(_) | MlirType::Builtin(_) => None,
    }
}

/// Checks whether every incoming branch to `(b_idx, a_idx)` supplies a value in `raw_scalar_of`.
///
/// # Arguments
/// * `fn_spec` - Enclosing [`FunctionSpec`].
/// * `b_idx` - Target block index.
/// * `a_idx` - Target block parameter index.
/// * `raw_scalar_of` - Known `boxed_id -> raw_ssa` mapping.
///
/// # Returns
/// `true` if all incoming edges to `(b_idx, a_idx)` have known raw scalar origins.
pub(super) fn all_predecessors_have_raw_scalar(
    fn_spec: &FunctionSpec,
    b_idx: usize,
    a_idx: usize,
    raw_scalar_of: &BTreeMap<u32, SsaVal>,
) -> bool {
    fn_spec.blocks.iter().all(|pred| {
        pred.ops.iter().all(|op| match op {
            OpKind::CfBr { dest, args } if usize::try_from(dest.raw()) == Ok(b_idx) => args
                .get(a_idx)
                .is_some_and(|v| raw_scalar_of.contains_key(&v.id)),
            OpKind::CfCondBr {
                true_dest,
                true_args,
                false_dest,
                false_args,
                ..
            } => {
                let t_ok = usize::try_from(true_dest.raw()) != Ok(b_idx)
                    || true_args
                        .get(a_idx)
                        .is_some_and(|v| raw_scalar_of.contains_key(&v.id));
                let f_ok = usize::try_from(false_dest.raw()) != Ok(b_idx)
                    || false_args
                        .get(a_idx)
                        .is_some_and(|v| raw_scalar_of.contains_key(&v.id));
                t_ok && f_ok
            }
            OpKind::CfSwitch {
                default_dest,
                default_args,
                cases,
                ..
            } => {
                let d_ok = usize::try_from(default_dest.raw()) != Ok(b_idx)
                    || default_args
                        .get(a_idx)
                        .is_some_and(|v| raw_scalar_of.contains_key(&v.id));
                d_ok && cases.iter().all(|(_, c_dest, c_args)| {
                    usize::try_from(c_dest.raw()) != Ok(b_idx)
                        || c_args
                            .get(a_idx)
                            .is_some_and(|v| raw_scalar_of.contains_key(&v.id))
                })
            }
            OpKind::Generic { .. }
            | OpKind::CfBr { .. }
            | OpKind::FuncCall { .. }
            | OpKind::FuncReturn { .. } => true,
        })
    })
}

/// Scans `fn_spec` for boxed scalar operations (`const_float`, `box_int*`) and maps `boxed_id -> raw_ssa`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to scan.
///
/// # Returns
/// Initial `boxed_id -> raw_ssa` map.
pub(super) fn collect_initial_raw_scalars(fn_spec: &FunctionSpec) -> BTreeMap<u32, SsaVal> {
    let mut raw_scalar_of: BTreeMap<u32, SsaVal> = BTreeMap::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                ..
            } = op
                && matches!(
                    op_name.as_str(),
                    "hloml.const_float"
                        | "hloml.box_int32"
                        | "hloml.box_int64"
                        | "hloml.box_nativeint"
                )
            {
                let raw_v = hloml_op_at(operands, 0);
                let boxed_v = hloml_op_at(results, 0);
                raw_scalar_of.insert(boxed_v.id, raw_v);
            }
        }
    }
    raw_scalar_of
}

/// Unboxes loop-carried `!hloml.float`, `!hloml.int32`, `!hloml.int64`, and `!hloml.nativeint` block parameters.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] whose non-entry CFG loop block arguments are inspected and unboxed.
pub(super) fn unbox_loop_carried_scalars(fn_spec: &mut FunctionSpec) {
    let mut raw_scalar_of = collect_initial_raw_scalars(fn_spec);
    let mut next_ssa = fn_spec.num_ssa_vals;
    let num_blocks = fn_spec.blocks.len();

    for b_idx in 1..num_blocks {
        let candidates: Vec<(usize, SsaVal, MlirType, &'static str)> =
            fn_spec.blocks.get(b_idx).map_or_else(Vec::new, |blk| {
                blk.args
                    .iter()
                    .enumerate()
                    .filter_map(|(a_idx, &arg)| {
                        let (rty, bop) = classify_boxable_block_arg(arg.ty)?;
                        Some((a_idx, arg, rty, bop))
                    })
                    .collect()
            });

        for (a_idx, old_arg, raw_ty, box_op) in candidates {
            if !all_predecessors_have_raw_scalar(fn_spec, b_idx, a_idx, &raw_scalar_of) {
                continue;
            }
            let new_raw_arg = SsaVal {
                id: next_ssa,
                ty: raw_ty,
            };
            next_ssa = next_ssa.saturating_add(1);
            raw_scalar_of.insert(old_arg.id, new_raw_arg);

            for pred in &mut fn_spec.blocks {
                for op in &mut pred.ops {
                    match op {
                        OpKind::CfBr { dest, args } if usize::try_from(dest.raw()) == Ok(b_idx) => {
                            let _ = args.get_mut(a_idx).map(|slot| {
                                *slot = raw_scalar_of.get(&slot.id).copied().unwrap_or(*slot);
                            });
                        }
                        OpKind::CfCondBr {
                            true_dest,
                            true_args,
                            false_dest,
                            false_args,
                            ..
                        } => {
                            if usize::try_from(true_dest.raw()) == Ok(b_idx) {
                                let _ = true_args.get_mut(a_idx).map(|slot| {
                                    *slot = raw_scalar_of.get(&slot.id).copied().unwrap_or(*slot);
                                });
                            }
                            if usize::try_from(false_dest.raw()) == Ok(b_idx) {
                                let _ = false_args.get_mut(a_idx).map(|slot| {
                                    *slot = raw_scalar_of.get(&slot.id).copied().unwrap_or(*slot);
                                });
                            }
                        }
                        OpKind::CfSwitch {
                            default_dest,
                            default_args,
                            cases,
                            ..
                        } => {
                            if usize::try_from(default_dest.raw()) == Ok(b_idx) {
                                let _ = default_args.get_mut(a_idx).map(|slot| {
                                    *slot = raw_scalar_of.get(&slot.id).copied().unwrap_or(*slot);
                                });
                            }
                            for (_, c_dest, c_args) in cases {
                                if usize::try_from(c_dest.raw()) == Ok(b_idx) {
                                    let _ = c_args.get_mut(a_idx).map(|slot| {
                                        *slot =
                                            raw_scalar_of.get(&slot.id).copied().unwrap_or(*slot);
                                    });
                                }
                            }
                        }
                        OpKind::Generic { .. }
                        | OpKind::CfBr { .. }
                        | OpKind::FuncCall { .. }
                        | OpKind::FuncReturn { .. } => {}
                    }
                }
            }

            let _ = fn_spec.blocks.get_mut(b_idx).map(|target_blk| {
                let _ = target_blk
                    .args
                    .get_mut(a_idx)
                    .map(|arg_slot| *arg_slot = new_raw_arg);
                let mut rebox_prefix = vec![OpKind::Generic {
                    op_name: String::from(box_op),
                    operands: vec![new_raw_arg],
                    results: vec![old_arg],
                    attrs: Vec::new(),
                }];
                rebox_prefix.append(&mut target_blk.ops);
                target_blk.ops = rebox_prefix;
            });
        }
    }
    fn_spec.num_ssa_vals = next_ssa;
}

/// Maximum iteration fuel for [`fold_bounded_pure_int_loops`] compile-time `OcamlInt63` evaluation.
pub(super) const MAX_PURE_INT_LOOP_STEPS: usize = 2_000_000;

/// Pre-decoded integer comparison predicate for [`PureIntStep`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PureIntCmpPred {
    /// `==` / `=`.
    Eq,
    /// `!=` / `<>`.
    Ne,
    /// `<`.
    Lt,
    /// `<=`.
    Le,
    /// `>`.
    Gt,
    /// `>=`.
    Ge,
}

impl PureIntCmpPred {
    /// Parses a `hloml.cmp` predicate attribute string.
    ///
    /// # Arguments
    /// * `s` - Predicate attribute text.
    ///
    /// # Returns
    /// Matching [`PureIntCmpPred`], or `None`.
    pub(super) fn from_attr(s: &str) -> Option<Self> {
        match s {
            "eq" | "phys_eq" => Some(Self::Eq),
            "ne" | "phys_ne" => Some(Self::Ne),
            "lt" => Some(Self::Lt),
            "le" => Some(Self::Le),
            "gt" => Some(Self::Gt),
            "ge" => Some(Self::Ge),
            _ => None,
        }
    }

    /// Evaluates the predicate on two [`OcamlInt63`] values.
    ///
    /// # Arguments
    /// * `lhs` - Left operand.
    /// * `rhs` - Right operand.
    ///
    /// # Returns
    /// [`AttrFlag::Enabled`] when true, [`AttrFlag::Disabled`] when false.
    pub(super) const fn eval(self, lhs: OcamlInt63, rhs: OcamlInt63) -> AttrFlag {
        let a = lhs.raw();
        let b = rhs.raw();
        let ok = match self {
            Self::Eq => a == b,
            Self::Ne => a != b,
            Self::Lt => a < b,
            Self::Le => a <= b,
            Self::Gt => a > b,
            Self::Ge => a >= b,
        };
        if ok {
            AttrFlag::Enabled
        } else {
            AttrFlag::Disabled
        }
    }
}

/// Pre-decoded side-effect-free instruction step operating on flat SSA-indexed slot slices.
#[derive(Clone, Copy, Debug)]
pub(super) enum PureIntStep {
    /// Writes a constant [`OcamlInt63`] into `dst`.
    ConstInt {
        /// Destination integer register slot index.
        dst: usize,
        /// Constant 63-bit integer value to store.
        val: OcamlInt63,
    },
    /// Evaluates [`Int63BinOp`] on `(lhs, rhs)` into `dst`.
    BinOp {
        /// Binary 63-bit integer arithmetic/bitwise operator.
        op: Int63BinOp,
        /// Destination integer register slot index.
        dst: usize,
        /// Left-hand integer register slot index.
        lhs: usize,
        /// Right-hand integer register slot index.
        rhs: usize,
    },
    /// Evaluates [`PureIntCmpPred`] on `(lhs, rhs)` into `bool_slots[dst]`.
    Cmp {
        /// Integer relational comparison predicate.
        pred: PureIntCmpPred,
        /// Destination boolean register slot index.
        dst: usize,
        /// Left-hand integer register slot index.
        lhs: usize,
        /// Right-hand integer register slot index.
        rhs: usize,
    },
    /// Copies `bool_slots[src]` into `bool_slots[dst]`.
    CopyBool {
        /// Destination boolean register slot index.
        dst: usize,
        /// Source boolean register slot index.
        src: usize,
    },
}

/// Compiles a non-terminator slice of block [`OpKind`]s into flat [`PureIntStep`]s.
///
/// # Arguments
/// * `ops` - Non-terminator block operations.
/// * `raw_i64` - Mutable `SSA ID -> raw i64` map for `arith.constant`.
/// * `defined_int` - Mutable `SSA slot -> bool` bitset tracking initialized integer slots.
/// * `defined_bool` - Mutable `SSA slot -> bool` bitset tracking initialized boolean slots.
///
/// # Returns
/// `Some(steps)` if every operation is a supported pure integer/boolean op, else `None`.
pub(super) fn compile_pure_int_steps(
    ops: &[OpKind],
    raw_i64: &mut BTreeMap<u32, i64>,
    defined_int: &mut [AttrFlag],
    defined_bool: &mut [AttrFlag],
) -> Option<Vec<PureIntStep>> {
    let mut steps = Vec::with_capacity(ops.len());
    for op in ops {
        let OpKind::Generic {
            op_name,
            operands,
            results,
            attrs,
        } = op
        else {
            return None;
        };
        let dst = usize::try_from(hloml_op_at(results, 0).id).ok()?;
        if op_name == "arith.constant" {
            let Some(MlirAttr::I64(v)) = find_attr(attrs, "value") else {
                return None;
            };
            raw_i64.insert(hloml_op_at(results, 0).id, *v);
        } else if op_name == "hloml.const_int" {
            let src_id = hloml_op_at(operands, 0).id;
            let &v = raw_i64.get(&src_id)?;
            *defined_int.get_mut(dst)? = AttrFlag::Enabled;
            steps.push(PureIntStep::ConstInt {
                dst,
                val: OcamlInt63::from_wrapping_i64(v),
            });
        } else if let Some(bop) = Int63BinOp::from_op_name(op_name) {
            let lhs = usize::try_from(hloml_op_at(operands, 0).id).ok()?;
            let rhs = usize::try_from(hloml_op_at(operands, 1).id).ok()?;
            if defined_int.get(lhs) != Some(&AttrFlag::Enabled)
                || defined_int.get(rhs) != Some(&AttrFlag::Enabled)
            {
                return None;
            }
            *defined_int.get_mut(dst)? = AttrFlag::Enabled;
            steps.push(PureIntStep::BinOp {
                op: bop,
                dst,
                lhs,
                rhs,
            });
        } else if op_name == "hloml.cmp" {
            let lhs = usize::try_from(hloml_op_at(operands, 0).id).ok()?;
            let rhs = usize::try_from(hloml_op_at(operands, 1).id).ok()?;
            let Some(MlirAttr::Str(ps)) = find_attr(attrs, "predicate") else {
                return None;
            };
            let pred = PureIntCmpPred::from_attr(ps)?;
            if defined_int.get(lhs) != Some(&AttrFlag::Enabled)
                || defined_int.get(rhs) != Some(&AttrFlag::Enabled)
            {
                return None;
            }
            *defined_bool.get_mut(dst)? = AttrFlag::Enabled;
            steps.push(PureIntStep::Cmp {
                pred,
                dst,
                lhs,
                rhs,
            });
        } else if matches!(op_name.as_str(), "hloml.switch_int" | "hloml.bool_to_i1") {
            let src = usize::try_from(hloml_op_at(operands, 0).id).ok()?;
            if defined_bool.get(src) != Some(&AttrFlag::Enabled) {
                return None;
            }
            *defined_bool.get_mut(dst)? = AttrFlag::Enabled;
            steps.push(PureIntStep::CopyBool { dst, src });
        } else {
            return None;
        }
    }
    Some(steps)
}

/// Executes a pre-decoded [`PureIntStep`] slice over flat `int_slots` and `bool_slots`.
///
/// # Arguments
/// * `steps` - Pre-decoded [`PureIntStep`] slice.
/// * `int_slots` - Mutable flat [`OcamlInt63`] register file.
/// * `bool_slots` - Mutable flat [`AttrFlag`] boolean register file.
///
/// # Returns
/// `true` if all arithmetic operations succeeded without division by zero, else `false`.
#[inline]
pub(super) fn exec_pure_int_steps(
    steps: &[PureIntStep],
    int_slots: &mut [OcamlInt63],
    bool_slots: &mut [AttrFlag],
) -> bool {
    let z_int = OcamlInt63::from_wrapping_i64(0);
    let mut sink_int = z_int;
    let mut sink_bool = AttrFlag::Disabled;
    for step in steps {
        match *step {
            PureIntStep::ConstInt { dst, val } => {
                *int_slots.get_mut(dst).unwrap_or(&mut sink_int) = val;
            }
            PureIntStep::BinOp { op, dst, lhs, rhs } => {
                let lv = int_slots.get(lhs).copied().unwrap_or(z_int);
                let rv = int_slots.get(rhs).copied().unwrap_or(z_int);
                let Some(folded) = fold_int63_binop(op, lv, rv) else {
                    return false;
                };
                *int_slots.get_mut(dst).unwrap_or(&mut sink_int) = folded;
            }
            PureIntStep::Cmp {
                pred,
                dst,
                lhs,
                rhs,
            } => {
                let lv = int_slots.get(lhs).copied().unwrap_or(z_int);
                let rv = int_slots.get(rhs).copied().unwrap_or(z_int);
                *bool_slots.get_mut(dst).unwrap_or(&mut sink_bool) = pred.eval(lv, rv);
            }
            PureIntStep::CopyBool { dst, src } => {
                let flag = bool_slots.get(src).copied().unwrap_or(AttrFlag::Disabled);
                *bool_slots.get_mut(dst).unwrap_or(&mut sink_bool) = flag;
            }
        }
    }
    true
}

/// Evaluates a candidate `(hdr_blk, body_ops, latch_args)` pure `!hloml.int` natural loop up to [`MAX_PURE_INT_LOOP_STEPS`].
///
/// # Arguments
/// * `num_ssa` - Upper SSA slot count for flat register vectors.
/// * `hdr_blk` - Loop header [`BlockSpec`] ending in `CfCondBr`.
/// * `body_latch` - `(body_ops, latch_args)` of the single-predecessor latch block.
/// * `cond_id` - Condition SSA ID of `hdr_blk`'s `CfCondBr`.
/// * `init_vals` - Initial [`OcamlInt63`] values supplied by the preheader edge.
/// * `base_raw_i64` - Function-wide `arith.constant` `i64` map.
/// * `base_int63` - Function-wide invariant `hloml.const_int` map.
///
/// # Returns
/// `Some(final_vals)` when the loop terminates cleanly within [`MAX_PURE_INT_LOOP_STEPS`], else `None`.
pub(super) fn run_pure_int_loop_interpreter(
    num_ssa: u32,
    hdr_blk: &BlockSpec,
    body_latch: (&[OpKind], &[SsaVal]),
    cond_id: u32,
    init_vals: Vec<OcamlInt63>,
    base_raw_i64: &BTreeMap<u32, i64>,
    base_int63: &BTreeMap<u32, OcamlInt63>,
) -> Option<Vec<OcamlInt63>> {
    let (body_ops, latch_args) = body_latch;
    let slot_cap = usize::try_from(num_ssa).ok()?.saturating_add(1);
    let cond_slot = usize::try_from(cond_id).ok()?;
    let hdr_non_term = hdr_blk.ops.len().checked_sub(1)?;
    let mut int_slots = vec![OcamlInt63::from_wrapping_i64(0); slot_cap];
    let mut bool_slots = vec![AttrFlag::Disabled; slot_cap];
    let mut defined_int = vec![AttrFlag::Disabled; slot_cap];
    let mut defined_bool = vec![AttrFlag::Disabled; slot_cap];
    for (&ssa_id, &val) in base_int63 {
        let idx = usize::try_from(ssa_id).ok()?;
        *int_slots.get_mut(idx)? = val;
        *defined_int.get_mut(idx)? = AttrFlag::Enabled;
    }
    let mut param_slots = Vec::with_capacity(hdr_blk.args.len());
    for param in &hdr_blk.args {
        let idx = usize::try_from(param.id).ok()?;
        *defined_int.get_mut(idx)? = AttrFlag::Enabled;
        param_slots.push(idx);
    }
    let mut raw_i64 = base_raw_i64.clone();
    let hdr_steps = compile_pure_int_steps(
        hdr_blk.ops.get(..hdr_non_term)?,
        &mut raw_i64,
        &mut defined_int,
        &mut defined_bool,
    )?;
    if defined_bool.get(cond_slot) != Some(&AttrFlag::Enabled) {
        return None;
    }
    let body_steps =
        compile_pure_int_steps(body_ops, &mut raw_i64, &mut defined_int, &mut defined_bool)?;
    let mut latch_slots = Vec::with_capacity(latch_args.len());
    for arg in latch_args {
        let idx = usize::try_from(arg.id).ok()?;
        if defined_int.get(idx) != Some(&AttrFlag::Enabled) {
            return None;
        }
        latch_slots.push(idx);
    }

    let z_int = OcamlInt63::from_wrapping_i64(0);
    let mut sink_int = z_int;
    let mut cur_vals = init_vals;
    for _ in 0..MAX_PURE_INT_LOOP_STEPS {
        for (&slot, &val) in param_slots.iter().zip(&cur_vals) {
            *int_slots.get_mut(slot).unwrap_or(&mut sink_int) = val;
        }
        if !exec_pure_int_steps(&hdr_steps, &mut int_slots, &mut bool_slots) {
            return None;
        }
        if bool_slots.get(cond_slot) == Some(&AttrFlag::Disabled) {
            return Some(cur_vals);
        }
        if !exec_pure_int_steps(&body_steps, &mut int_slots, &mut bool_slots) {
            return None;
        }
        for (val_dst, &l_slot) in cur_vals.iter_mut().zip(&latch_slots) {
            *val_dst = int_slots.get(l_slot).copied().unwrap_or(z_int);
        }
    }
    None
}

/// Collects constant `i64`/`OcamlInt63` SSA maps and CFG predecessor counts for `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - Inspected [`FunctionSpec`].
///
/// # Returns
/// Tuple `(raw_i64, int63, pred_counts)`.
pub(super) fn collect_loop_fold_constants_and_preds(
    fn_spec: &FunctionSpec,
) -> (
    BTreeMap<u32, i64>,
    BTreeMap<u32, OcamlInt63>,
    BTreeMap<usize, usize>,
) {
    let mut raw_i64 = BTreeMap::new();
    let mut int63 = BTreeMap::new();
    let mut pred_counts: BTreeMap<usize, usize> = BTreeMap::new();
    let bump = |map: &mut BTreeMap<usize, usize>, idx: usize| {
        let e = map.entry(idx).or_insert(0);
        *e = e.saturating_add(1);
    };
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            match op {
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    attrs,
                } => {
                    if op_name == "arith.constant"
                        && let Some(MlirAttr::I64(v)) = find_attr(attrs, "value")
                    {
                        raw_i64.insert(hloml_op_at(results, 0).id, *v);
                    } else if op_name == "hloml.const_int"
                        && let Some(&v) = raw_i64.get(&hloml_op_at(operands, 0).id)
                    {
                        int63.insert(hloml_op_at(results, 0).id, OcamlInt63::from_wrapping_i64(v));
                    }
                }
                OpKind::CfBr { dest, .. } => bump(&mut pred_counts, block_idx_usize(*dest)),
                OpKind::CfCondBr {
                    true_dest,
                    false_dest,
                    ..
                } => {
                    bump(&mut pred_counts, block_idx_usize(*true_dest));
                    bump(&mut pred_counts, block_idx_usize(*false_dest));
                }
                OpKind::CfSwitch {
                    default_dest,
                    cases,
                    ..
                } => {
                    bump(&mut pred_counts, block_idx_usize(*default_dest));
                    for (_, c_dest, _) in cases {
                        bump(&mut pred_counts, block_idx_usize(*c_dest));
                    }
                }
                OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
            }
        }
    }
    (raw_i64, int63, pred_counts)
}

/// Evaluates bounded pure-integer natural loops with known initial values at compile time.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to simplify in place.
pub fn fold_bounded_pure_int_loops(fn_spec: &mut FunctionSpec) {
    let (mut raw_i64, mut int63, pred_counts) = collect_loop_fold_constants_and_preds(fn_spec);

    let mut folded_any = false;
    let mut next_ssa = fn_spec.num_ssa_vals;
    let num_blocks = fn_spec.blocks.len();
    for pre_idx in 0..num_blocks {
        let Some(OpKind::CfBr {
            dest: hdr_id,
            args: init_args,
        }) = fn_spec
            .blocks
            .get(pre_idx)
            .and_then(|b| b.ops.last())
            .cloned()
        else {
            continue;
        };
        let hdr_idx = block_idx_usize(hdr_id);
        if hdr_idx == pre_idx || pred_counts.get(&hdr_idx) != Some(&2) {
            continue;
        }
        let Some(hdr_blk) = fn_spec.blocks.get(hdr_idx) else {
            continue;
        };
        if hdr_blk.args.is_empty()
            || hdr_blk.args.len() != init_args.len()
            || !hdr_blk
                .args
                .iter()
                .all(|p| p.ty == MlirType::Hloml(HlomlType::Int))
        {
            continue;
        }
        let mut init_vals = Vec::with_capacity(init_args.len());
        for a in &init_args {
            if let Some(&v) = int63.get(&a.id) {
                init_vals.push(v);
            }
        }
        if init_vals.len() != init_args.len() {
            continue;
        }
        let Some(OpKind::CfCondBr {
            cond,
            true_dest: body_id,
            true_args,
            false_dest: exit_id,
            false_args,
        }) = hdr_blk.ops.last().cloned()
        else {
            continue;
        };
        let body_idx = block_idx_usize(body_id);
        if !true_args.is_empty()
            || !false_args.is_empty()
            || exit_id == hdr_id
            || exit_id == body_id
            || pred_counts.get(&body_idx) != Some(&1)
        {
            continue;
        }
        let Some(body_blk) = fn_spec.blocks.get(body_idx) else {
            continue;
        };
        let Some((OpKind::CfBr { dest, args }, body_ops)) = body_blk.ops.split_last() else {
            continue;
        };
        if *dest != hdr_id || args.len() != hdr_blk.args.len() {
            continue;
        }
        let Some(final_vals) = run_pure_int_loop_interpreter(
            next_ssa,
            hdr_blk,
            (body_ops, args),
            cond.id,
            init_vals,
            &raw_i64,
            &int63,
        ) else {
            continue;
        };
        splice_folded_loop_constants(
            fn_spec,
            (pre_idx, hdr_idx, hdr_id, exit_id),
            final_vals,
            &mut next_ssa,
            &mut raw_i64,
            &mut int63,
        );
        folded_any = true;
    }
    if folded_any {
        fn_spec.num_ssa_vals = next_ssa;
        remove_unreachable_blocks(fn_spec);
        fold_single_predecessor_block_args(fn_spec);
    }
}

/// Replaces a folded pure-integer loop's preheader terminator and header body with `final_vals`.
///
/// # Arguments
/// * `fn_spec` - Target [`FunctionSpec`].
/// * `cfg_ids` - `(pre_idx, hdr_idx, hdr_id, exit_id)` loop block indices and [`BlockId`]s.
/// * `final_vals` - Evaluated final [`OcamlInt63`] values for the loop header parameters.
/// * `next_ssa` - Mutable SSA allocator.
/// * `raw_i64` - Known `arith.constant` `i64` map.
/// * `int63` - Known `!hloml.int` [`OcamlInt63`] map.
pub(super) fn splice_folded_loop_constants(
    fn_spec: &mut FunctionSpec,
    cfg_ids: (usize, usize, BlockId, BlockId),
    final_vals: Vec<OcamlInt63>,
    next_ssa: &mut u32,
    raw_i64: &mut BTreeMap<u32, i64>,
    int63: &mut BTreeMap<u32, OcamlInt63>,
) {
    let (pre_idx, hdr_idx, hdr_id, exit_id) = cfg_ids;
    let mut final_vals = final_vals;
    for (idx, blk) in fn_spec.blocks.iter_mut().enumerate() {
        if idx == pre_idx {
            let _ = blk.ops.pop();
            let mut final_ssas = Vec::with_capacity(final_vals.len());
            for val in std::mem::take(&mut final_vals) {
                let res_ssa = SsaVal {
                    id: *next_ssa,
                    ty: MlirType::Hloml(HlomlType::Int),
                };
                *next_ssa = next_ssa.saturating_add(1);
                emit_const_int63(val, res_ssa, next_ssa, raw_i64, int63, &mut blk.ops);
                final_ssas.push(res_ssa);
            }
            blk.ops.push(OpKind::CfBr {
                dest: hdr_id,
                args: final_ssas,
            });
        } else if idx == hdr_idx {
            blk.ops = vec![OpKind::CfBr {
                dest: exit_id,
                args: Vec::new(),
            }];
        }
    }
}

/// Runs `hloml-unbox-scalars-and-fold`: folds 63-bit two's-complement [`OcamlInt63`] constants,
/// evaluates bounded pure scalar loops, and unboxes local basic-block and CFG loop scalar operations.
///
/// # Arguments
/// * `module` - Input [`MlirModuleSpec`] in the `hloml` dialect.
///
/// # Returns
/// Constant-folded and scalar-unboxed [`MlirModuleSpec`].
#[must_use]
pub fn unbox_scalars_and_fold(module: &MlirModuleSpec) -> MlirModuleSpec {
    let mut out = module.clone();
    for f in &mut out.functions {
        fold_scalars_and_unbox_in_fn(f);
        unbox_loop_carried_scalars(f);
        fold_bounded_pure_int_loops(f);
        fold_scalars_and_unbox_in_fn(f);
    }
    out
}
