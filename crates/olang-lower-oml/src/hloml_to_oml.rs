// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Progressive `hloml -> oml` value, GC barrier, safepoint, atomic, fiber, and FFI lowering.
//!
//! Lowers high-level OCaml 5 `hloml` values to uniform 64-bit `!oml.value` words (and `!oml.fiber`
//! continuations), threads `%domain: !oml.domain_state` explicitly through all OCaml functions,
//! lowers 63-bit tagged arithmetic (`(a + b) - 1`, `(a - b) + 1`, `((a >> 1) * (b - 1)) + 1`,
//! zero-checked `/` & `mod` raising `Division_by_zero`, and overflow-safe `Int.min_int / -1`),
//! lowers ADTs, polymorphic variants, `Double_tag` (`253`) floats, dynamic `Double_array_tag` (`254`)
//! arrays, `oml.store_init` vs `oml.caml_modify` write barriers, OCaml 5.4/5.5.2 `[@atomic]` interior
//! field operations, prologue/backedge `oml.poll_safepoint`s, deep/shallow fibers, and C FFI calls.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::OlangResult;
use olang_lower_hloml::compute_tag_hash_i64;
use olang_mlir::{
    builder::{
        AttrFlag, BlockId, BuiltinScalarType, FunctionBuilder, FunctionSpec, HlomlType,
        LlvmIntBinOp, MlirAttr, MlirModuleBuilder, MlirModuleSpec, MlirType, OmlType, OpKind,
        SsaVal,
    },
    llvm_builder::LlvmIcmpPred,
};
use olang_types::{BoundsCheckMode, ScalarEqHint, ocaml_abi::BlockTag};

use crate::{hloml_passes::find_attr, oml_to_llvm::sanitize_frametable_unit};

/// Structured block tag reserved for extensible exception and effect packets (`244 < No_scan_tag`).
const EXN_PACKET_TAG: i64 = 244;

/// Maximum minor-heap payload word size (`Max_young_wosize = 256`); larger blocks use `oml.alloc_shr`.
const MAX_YOUNG_WOSIZE: i64 = 256;

/// Returns `true` when an [`MlirType`] in `hloml` is statically guaranteed to be an `LSB == 1` immediate.
///
/// # Arguments
/// * `ty` - Source [`MlirType`].
///
/// # Returns
/// `true` for `!hloml.unit`, `!hloml.bool`, `!hloml.char`, and `!hloml.int`.
const fn is_provably_immediate_hloml_ty(ty: MlirType) -> bool {
    matches!(
        ty,
        MlirType::Hloml(HlomlType::Unit | HlomlType::Bool | HlomlType::Char | HlomlType::Int)
    )
}

/// Maps an [`MlirType`] from `hloml` into its lowered `oml` / scalar representation.
///
/// Continuation handles (`!hloml.cont_deep`, `!hloml.cont_shallow`) lower to `!oml.fiber`;
/// all other OCaml `hloml` value types lower to uniform 64-bit `!oml.value`.
///
/// # Arguments
/// * `ty` - Source [`MlirType`].
///
/// # Returns
/// Lowered `oml` or builtin [`MlirType`].
#[must_use]
pub const fn lower_type_to_oml(ty: MlirType) -> MlirType {
    match ty {
        MlirType::Hloml(HlomlType::ContDeep | HlomlType::ContShallow) => {
            MlirType::Oml(OmlType::Fiber)
        }
        MlirType::Hloml(_) => MlirType::Oml(OmlType::Value),
        MlirType::Oml(_) | MlirType::Builtin(_) => ty,
    }
}

/// Emits a binary `llvm.*` integer operation (`i64, i64 -> i64`).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `op` - [`LlvmIntBinOp`] opcode.
/// * `lhs` - Left `i64` [`SsaVal`].
/// * `rhs` - Right `i64` [`SsaVal`].
///
/// # Returns
/// `i64` result [`SsaVal`].
fn emit_llvm_i64_binop(
    fb: &mut FunctionBuilder,
    op: LlvmIntBinOp,
    lhs: SsaVal,
    rhs: SsaVal,
) -> SsaVal {
    fb.emit_op1(
        op.op_name(),
        &[lhs, rhs],
        Vec::new(),
        MlirType::Builtin(BuiltinScalarType::I64),
    )
}

/// Emits `oml.const_block_global {sym_name = "..."}` producing `!oml.value`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `sym_name` - Static block symbol name.
///
/// # Returns
/// `!oml.value` [`SsaVal`].
fn emit_const_block_global(fb: &mut FunctionBuilder, sym_name: &str) -> SsaVal {
    fb.emit_op1(
        "oml.const_block_global",
        &[],
        vec![(String::from("sym_name"), MlirAttr::Str(sym_name.to_owned()))],
        MlirType::Oml(OmlType::Value),
    )
}

/// Emits `oml.box_float(%domain, %raw_f)` producing `!oml.value`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - `!oml.domain_state`.
/// * `raw_f` - Unboxed `f64` [`SsaVal`].
///
/// # Returns
/// Boxed `Double_tag = 253` `!oml.value`.
fn emit_box_float(fb: &mut FunctionBuilder, domain: SsaVal, raw_f: SsaVal) -> SsaVal {
    fb.emit_op1(
        "oml.box_float",
        &[domain, raw_f],
        Vec::new(),
        MlirType::Oml(OmlType::Value),
    )
}

/// Emits `oml.unbox_float(%boxed)` producing `f64`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `boxed` - `!oml.value` `Double_tag = 253` block.
///
/// # Returns
/// Unboxed `f64` [`SsaVal`].
fn emit_unbox_float(fb: &mut FunctionBuilder, boxed: SsaVal) -> SsaVal {
    fb.emit_op1(
        "oml.unbox_float",
        &[boxed],
        Vec::new(),
        MlirType::Builtin(BuiltinScalarType::F64),
    )
}

/// Emits `oml.header_tag(%blk)` extracting the 8-bit tag byte widened to `i64`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `blk` - `!oml.value` heap block.
///
/// # Returns
/// `i64` tag byte [`SsaVal`].
fn emit_header_tag(fb: &mut FunctionBuilder, blk: SsaVal) -> SsaVal {
    fb.emit_op1(
        "oml.header_tag",
        &[blk],
        Vec::new(),
        MlirType::Builtin(BuiltinScalarType::I64),
    )
}

/// Emits `oml.header_wosize(%blk)` extracting the 54-bit payload word count.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `blk` - `!oml.value` heap block.
///
/// # Returns
/// `i64` word count [`SsaVal`].
fn emit_header_wosize(fb: &mut FunctionBuilder, blk: SsaVal) -> SsaVal {
    fb.emit_op1(
        "oml.header_wosize",
        &[blk],
        Vec::new(),
        MlirType::Builtin(BuiltinScalarType::I64),
    )
}

/// Collects all source `hloml` SSA value IDs consumed in boxed `!oml.value` operand positions.
///
/// Operands consumed directly as unboxed `f64` (`hloml.float_*`, `hloml.float_array_set` value,
/// `hloml.float_array_alloc` initializer, `hloml.construct_float_array`) or unboxed `i1`
/// (`hloml.switch_int -> i1`) are excluded unless they also appear in a boxed `!oml.value` use.
///
/// # Arguments
/// * `fn_spec` - Source `hloml` [`FunctionSpec`].
///
/// # Returns
/// Set of source SSA IDs requiring a `!oml.value` binding in `val_map`.
fn collect_boxed_val_uses(fn_spec: &FunctionSpec) -> BTreeSet<u32> {
    let mut boxed = BTreeSet::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            match op {
                OpKind::FuncCall { args, .. } | OpKind::CfBr { args, .. } => {
                    for a in args {
                        boxed.insert(a.id);
                    }
                }
                OpKind::CfCondBr {
                    cond,
                    true_args,
                    false_args,
                    ..
                } => {
                    boxed.insert(cond.id);
                    for a in true_args.iter().chain(false_args.iter()) {
                        boxed.insert(a.id);
                    }
                }
                OpKind::FuncReturn { operands } => {
                    for a in operands {
                        boxed.insert(a.id);
                    }
                }
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    ..
                } => match op_name.as_str() {
                    "hloml.float_neg"
                    | "hloml.construct_float_array"
                    | "hloml.float_add"
                    | "hloml.float_sub"
                    | "hloml.float_mul"
                    | "hloml.float_div" => {}
                    "hloml.float_array_alloc" => {
                        if let Some(cnt) = operands.first() {
                            boxed.insert(cnt.id);
                        }
                    }
                    "hloml.float_array_set" => {
                        for a in operands.iter().take(2) {
                            boxed.insert(a.id);
                        }
                    }
                    "hloml.array_set"
                        if operands.first().map(|v| v.ty)
                            == Some(MlirType::Hloml(HlomlType::FloatArray)) =>
                    {
                        for a in operands.iter().take(2) {
                            boxed.insert(a.id);
                        }
                    }
                    "hloml.switch_int"
                        if results.first().map(|r| lower_type_to_oml(r.ty))
                            == Some(MlirType::Builtin(BuiltinScalarType::I1)) => {}
                    _ => {
                        for a in operands {
                            boxed.insert(a.id);
                        }
                    }
                },
            }
        }
    }
    boxed
}

/// Checks whether a `hloml.cmp` operation lowers directly to `llvm.icmp` without calling C runtime helpers.
///
/// # Arguments
/// * `operands` - Source `hloml.cmp` operands.
/// * `attrs` - Source `hloml.cmp` attributes.
///
/// # Returns
/// `true` if `hloml.cmp` lowers directly to a 64-bit integer comparison.
fn is_direct_scalar_cmp(operands: &[SsaVal], attrs: &[(String, MlirAttr)]) -> bool {
    let pred = match find_attr(attrs, "predicate") {
        Some(MlirAttr::Str(s)) => s.as_str(),
        _ => "eq",
    };
    let eq_hint = match find_attr(attrs, "eq_hint") {
        Some(MlirAttr::Str(s)) => {
            ScalarEqHint::from_attr_str(s).unwrap_or(ScalarEqHint::GenericVal)
        }
        _ => ScalarEqHint::GenericVal,
    };
    let lhs_ty = operands.first().map(|v| v.ty);
    let is_known_imm = matches!(
        lhs_ty,
        Some(MlirType::Hloml(
            HlomlType::Int | HlomlType::Bool | HlomlType::Char | HlomlType::Unit
        ))
    );
    matches!(pred, "phys_eq" | "phys_ne")
        || is_known_imm
        || eq_hint == ScalarEqHint::ImmediateScalar
}

/// Parses the optional `bounds_mode` attribute on `hloml.float_array_get` / `hloml.float_array_set`.
///
/// # Arguments
/// * `attrs` - Operation attribute slice.
///
/// # Returns
/// Parsed [`BoundsCheckMode`] (defaulting to [`BoundsCheckMode::Checked`]).
fn parse_bounds_mode_attr(attrs: &[(String, MlirAttr)]) -> BoundsCheckMode {
    match find_attr(attrs, "bounds_mode") {
        Some(MlirAttr::Str(s)) => {
            BoundsCheckMode::from_attr_str(s).unwrap_or(BoundsCheckMode::Checked)
        }
        _ => BoundsCheckMode::Checked,
    }
}

/// Checks whether a `hloml` [`FunctionSpec`] allocates, calls, or performs effects (requiring prologue safepoint).
///
/// # Arguments
/// * `fn_spec` - Source `hloml` [`FunctionSpec`].
/// * `boxed_uses` - Source SSA IDs consumed in boxed `!oml.value` positions.
///
/// # Returns
/// `true` if `fn_spec` may allocate heap blocks, invoke functions/closures/FFI, or switch fibers.
fn function_needs_prologue_safepoint(fn_spec: &FunctionSpec, boxed_uses: &BTreeSet<u32>) -> bool {
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            match op {
                OpKind::FuncCall { .. } => return true,
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    attrs,
                } => match op_name.as_str() {
                    "arith.constant"
                    | "hloml.const_unit"
                    | "hloml.const_bool"
                    | "hloml.const_char"
                    | "hloml.const_int"
                    | "hloml.int_neg"
                    | "hloml.int_add"
                    | "hloml.int_sub"
                    | "hloml.int_mul"
                    | "hloml.int_and"
                    | "hloml.int_or"
                    | "hloml.int_xor"
                    | "hloml.int_shl"
                    | "hloml.int_lshr"
                    | "hloml.int_ashr"
                    | "hloml.read_tag"
                    | "hloml.project_field"
                    | "hloml.poly_var_hash"
                    | "hloml.unpack_module"
                    | "hloml.box_val"
                    | "hloml.unbox_val"
                    | "hloml.switch_int"
                    | "hloml.switch_tag"
                    | "hloml.float_array_len"
                    | "hloml.float_array_get"
                    | "hloml.float_array_set"
                    | "hloml.stack_construct_tuple"
                    | "hloml.stack_construct_adt" => {}
                    "hloml.const_float" | "hloml.float_neg" | "hloml.float_add"
                    | "hloml.float_sub" | "hloml.float_mul" | "hloml.float_div" => {
                        if results.first().is_some_and(|r| boxed_uses.contains(&r.id)) {
                            return true;
                        }
                    }
                    "hloml.cmp" => {
                        if !is_direct_scalar_cmp(operands, attrs) {
                            return true;
                        }
                    }
                    _ => return true,
                },
                OpKind::CfBr { .. } | OpKind::CfCondBr { .. } | OpKind::FuncReturn { .. } => {}
            }
        }
    }
    false
}

/// Mutable per-function state during `hloml -> oml` lowering.
struct FnLowerState {
    /// Sanitized enclosing function symbol prefix for unique string literal globals.
    fn_sym: String,
    /// Lowered `%domain: !oml.domain_state` entry parameter.
    domain: SsaVal,
    /// Mapping from source `hloml` SSA IDs to lowered `oml` [`SsaVal`]s.
    val_map: BTreeMap<u32, SsaVal>,
    /// Mapping from source `hloml` `!hloml.float` SSA IDs to unboxed `f64` [`SsaVal`]s.
    raw_f64_map: BTreeMap<u32, SsaVal>,
    /// Mapping from source `hloml` `!hloml.bool` SSA IDs to unboxed `i1` [`SsaVal`]s.
    raw_i1_map: BTreeMap<u32, SsaVal>,
    /// Source `hloml` SSA IDs consumed in boxed `!oml.value` operand positions.
    boxed_uses: BTreeSet<u32>,
    /// Mapping from source [`BlockId`] raw index to target [`BlockId`] in `fb`.
    block_map: BTreeMap<u32, BlockId>,
    /// Known `i64` constant table (`source_ssa_id -> i64`) for static `wosize`/`tag`/`hash` specialization.
    const_i64: BTreeMap<u32, i64>,
    /// Known `hloml.const_int` table (`source_ssa_id -> i64`).
    const_hloml_int: BTreeMap<u32, i64>,
    /// Fast-path interior atomic field locations (`source_loc_id -> (lowered_rec, lowered_i64_idx)`).
    atomic_locs: BTreeMap<u32, (SsaVal, SsaVal)>,
    /// Monotonic counter for inline method cache slot IDs and anonymous string globals.
    inline_slot_counter: i64,
    /// Functions declared in the enclosing module that accept a leading `!oml.domain_state`.
    threaded_callees: BTreeSet<String>,
    /// Mapping from function symbol name to its `hloml` parameter count (excluding `%domain`).
    fn_hloml_arities: BTreeMap<String, usize>,
}

impl FnLowerState {
    /// Resolves a source [`SsaVal`] to its lowered [`SsaVal`] (falling back to a tagged `Val_unit`).
    ///
    /// # Arguments
    /// * `fb` - Active [`FunctionBuilder`].
    /// * `src` - Source `hloml` [`SsaVal`].
    ///
    /// # Returns
    /// Lowered [`SsaVal`].
    fn get_val(&self, fb: &mut FunctionBuilder, src: SsaVal) -> SsaVal {
        if let Some(&v) = self.val_map.get(&src.id) {
            v
        } else {
            emit_val_unit(fb)
        }
    }

    /// Resolves a source `!hloml.float` [`SsaVal`] directly as an unboxed `f64` [`SsaVal`].
    ///
    /// # Arguments
    /// * `fb` - Active [`FunctionBuilder`].
    /// * `src` - Source `hloml` [`SsaVal`].
    ///
    /// # Returns
    /// Unboxed `f64` [`SsaVal`].
    fn get_f64_val(&self, fb: &mut FunctionBuilder, src: SsaVal) -> SsaVal {
        if let Some(&f) = self.raw_f64_map.get(&src.id) {
            f
        } else {
            let oml_v = self.get_oml_val(fb, src);
            emit_unbox_float(fb, oml_v)
        }
    }

    /// Resolves operand `idx` of `operands` directly as an unboxed `f64` [`SsaVal`].
    ///
    /// # Arguments
    /// * `fb` - Active [`FunctionBuilder`].
    /// * `operands` - Source operand slice.
    /// * `idx` - 0-based operand index.
    ///
    /// # Returns
    /// Unboxed `f64` [`SsaVal`].
    fn op_f64(&self, fb: &mut FunctionBuilder, operands: &[SsaVal], idx: usize) -> SsaVal {
        if let Some(&o) = operands.get(idx) {
            self.get_f64_val(fb, o)
        } else {
            fb.emit_op1(
                "arith.constant",
                &[],
                vec![(String::from("value"), MlirAttr::F64Bits(0))],
                MlirType::Builtin(BuiltinScalarType::F64),
            )
        }
    }

    /// Records `raw_f` (`f64`) for `results[0]`, boxing via `oml.box_float` only when `boxed_uses` requires it.
    ///
    /// # Arguments
    /// * `fb` - Active [`FunctionBuilder`].
    /// * `results` - Single-result slice.
    /// * `raw_f` - Unboxed `f64` [`SsaVal`].
    fn bind_float_res(&mut self, fb: &mut FunctionBuilder, results: &[SsaVal], raw_f: SsaVal) {
        if let Some(r0) = results.first() {
            self.raw_f64_map.insert(r0.id, raw_f);
            if self.boxed_uses.contains(&r0.id) {
                let boxed = emit_box_float(fb, self.domain, raw_f);
                self.val_map.insert(r0.id, boxed);
            }
        }
    }

    /// Records `flag_i1` (`i1`) for `results[0]`, tagging via `oml.tag_int` only when `boxed_uses` requires it.
    ///
    /// # Arguments
    /// * `fb` - Active [`FunctionBuilder`].
    /// * `results` - Single-result slice.
    /// * `flag_i1` - Unboxed `i1` [`SsaVal`].
    fn bind_bool_i1_res(&mut self, fb: &mut FunctionBuilder, results: &[SsaVal], flag_i1: SsaVal) {
        if let Some(r0) = results.first() {
            self.raw_i1_map.insert(r0.id, flag_i1);
            if self.boxed_uses.contains(&r0.id) {
                let tagged = fb.oml().tag_int(flag_i1);
                self.val_map.insert(r0.id, tagged);
            }
        }
    }

    /// Resolves a source [`SsaVal`] and ensures its type is `!oml.value`.
    ///
    /// # Arguments
    /// * `fb` - Active [`FunctionBuilder`].
    /// * `src` - Source `hloml` [`SsaVal`].
    ///
    /// # Returns
    /// `!oml.value` [`SsaVal`].
    fn get_oml_val(&self, fb: &mut FunctionBuilder, src: SsaVal) -> SsaVal {
        let v = self.get_val(fb, src);
        ensure_oml_value(fb, v)
    }

    /// Resolves operand `idx` of `operands` to its lowered [`SsaVal`].
    ///
    /// # Arguments
    /// * `fb` - Active [`FunctionBuilder`].
    /// * `operands` - Source operand slice.
    /// * `idx` - 0-based operand index.
    ///
    /// # Returns
    /// Lowered [`SsaVal`].
    fn op_val(&self, fb: &mut FunctionBuilder, operands: &[SsaVal], idx: usize) -> SsaVal {
        if let Some(&o) = operands.get(idx) {
            self.get_val(fb, o)
        } else {
            emit_val_unit(fb)
        }
    }

    /// Resolves operand `idx` of `operands` and ensures its type is `!oml.value`.
    ///
    /// # Arguments
    /// * `fb` - Active [`FunctionBuilder`].
    /// * `operands` - Source operand slice.
    /// * `idx` - 0-based operand index.
    ///
    /// # Returns
    /// `!oml.value` [`SsaVal`].
    fn op_oml(&self, fb: &mut FunctionBuilder, operands: &[SsaVal], idx: usize) -> SsaVal {
        let v = self.op_val(fb, operands, idx);
        ensure_oml_value(fb, v)
    }

    /// Resolves operand `idx` of `operands` and ensures its type is `!oml.fiber`.
    ///
    /// # Arguments
    /// * `fb` - Active [`FunctionBuilder`].
    /// * `operands` - Source operand slice.
    /// * `idx` - 0-based operand index.
    ///
    /// # Returns
    /// `!oml.fiber` [`SsaVal`].
    fn op_fiber(&self, fb: &mut FunctionBuilder, operands: &[SsaVal], idx: usize) -> SsaVal {
        let v = self.op_val(fb, operands, idx);
        if v.ty == MlirType::Oml(OmlType::Fiber) {
            v
        } else {
            cast_type(fb, v, MlirType::Oml(OmlType::Fiber))
        }
    }

    /// Binds `out` to the primary result of `results` (if present).
    ///
    /// # Arguments
    /// * `results` - Operation result slice.
    /// * `out` - Lowered [`SsaVal`].
    fn bind_res(&mut self, results: &[SsaVal], out: SsaVal) {
        let _ = results.first().map(|r0| self.val_map.insert(r0.id, out));
    }

    /// Coerces `out` to the lowered type of `results[0]` and binds it in `val_map`.
    ///
    /// # Arguments
    /// * `fb` - Active [`FunctionBuilder`].
    /// * `results` - Operation result slice.
    /// * `out` - Raw lowered [`SsaVal`].
    fn bind_res_typed(&mut self, fb: &mut FunctionBuilder, results: &[SsaVal], out: SsaVal) {
        let _ = results.first().map(|r0| {
            let tgt = lower_type_to_oml(r0.ty);
            self.val_map.insert(r0.id, cast_type(fb, out, tgt))
        });
    }
}

/// Emits a `builtin.unrealized_conversion_cast` between equal-width runtime representations.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `src` - Source [`SsaVal`].
/// * `dst_ty` - Target [`MlirType`].
///
/// # Returns
/// Cast [`SsaVal`] of type `dst_ty`.
fn cast_type(fb: &mut FunctionBuilder, src: SsaVal, dst_ty: MlirType) -> SsaVal {
    if src.ty == dst_ty {
        return src;
    }
    fb.emit_op1(
        "builtin.unrealized_conversion_cast",
        &[src],
        Vec::new(),
        dst_ty,
    )
}

/// Coerces an arbitrary lowered [`SsaVal`] (`!oml.value`, `!oml.fiber`, or scalar) into `!oml.value`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `val` - Lowered [`SsaVal`].
///
/// # Returns
/// `!oml.value` [`SsaVal`].
fn ensure_oml_value(fb: &mut FunctionBuilder, val: SsaVal) -> SsaVal {
    match val.ty {
        MlirType::Oml(OmlType::Value) => val,
        MlirType::Builtin(
            BuiltinScalarType::I1
            | BuiltinScalarType::I8
            | BuiltinScalarType::I32
            | BuiltinScalarType::I64,
        ) => fb.oml().tag_int(val),
        MlirType::Oml(_) | MlirType::Builtin(_) | MlirType::Hloml(_) => {
            cast_type(fb, val, MlirType::Oml(OmlType::Value))
        }
    }
}

/// Materializes OCaml `()` / `false` (`Val_int(0) = 1`) as `!oml.value`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
///
/// # Returns
/// `!oml.value` tagged immediate `1`.
fn emit_val_unit(fb: &mut FunctionBuilder) -> SsaVal {
    let z = fb.arith_const_i64(0);
    fb.oml().tag_int(z)
}

/// Materializes a `!oml.c_ptr` code/C-symbol pointer for `sym_name`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `sym_name` - Target function or C symbol name without `@`.
///
/// # Returns
/// `!oml.c_ptr` [`SsaVal`].
fn emit_symbol_c_ptr(fb: &mut FunctionBuilder, sym_name: &str) -> SsaVal {
    let blk = emit_const_block_global(fb, sym_name);
    fb.emit_op1(
        "builtin.unrealized_conversion_cast",
        &[blk],
        vec![(String::from("sym_name"), MlirAttr::Str(sym_name.to_owned()))],
        MlirType::Oml(OmlType::CPtr),
    )
}

/// Emits `llvm.icmp` comparing `lhs` and `rhs` (`i64`) under `pred`, returning `i1`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `pred` - [`LlvmIcmpPred`] comparison predicate.
/// * `lhs` - Left `i64` [`SsaVal`].
/// * `rhs` - Right `i64` [`SsaVal`].
///
/// # Returns
/// `i1` comparison result [`SsaVal`].
fn emit_llvm_icmp(
    fb: &mut FunctionBuilder,
    pred: LlvmIcmpPred,
    lhs: SsaVal,
    rhs: SsaVal,
) -> SsaVal {
    fb.emit_op1(
        "llvm.icmp",
        &[lhs, rhs],
        vec![(String::from("predicate"), MlirAttr::I64(pred.code()))],
        MlirType::Builtin(BuiltinScalarType::I1),
    )
}

/// Tests `val == 0 : i64` returning `i1` via `llvm.icmp "eq"`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `val` - 64-bit integer [`SsaVal`].
///
/// # Returns
/// `i1` [`SsaVal`] equal to `1` iff `val == 0`.
fn emit_i64_eq_zero(fb: &mut FunctionBuilder, val: SsaVal) -> SsaVal {
    let zero = fb.arith_const_i64(0);
    emit_llvm_icmp(fb, LlvmIcmpPred::Eq, val, zero)
}

/// Tests `lhs == rhs : i64` returning `i1` via `llvm.icmp "eq"`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `lhs` - Left `i64` [`SsaVal`].
/// * `rhs` - Right `i64` [`SsaVal`].
///
/// # Returns
/// `i1` [`SsaVal`] equal to `1` iff `lhs == rhs`.
fn emit_i64_eq(fb: &mut FunctionBuilder, lhs: SsaVal, rhs: SsaVal) -> SsaVal {
    emit_llvm_icmp(fb, LlvmIcmpPred::Eq, lhs, rhs)
}

/// Tests `lhs != rhs : i64` returning `i1` via `llvm.icmp "ne"`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `lhs` - Left `i64` [`SsaVal`].
/// * `rhs` - Right `i64` [`SsaVal`].
///
/// # Returns
/// `i1` [`SsaVal`] equal to `1` iff `lhs != rhs`.
fn emit_i64_ne(fb: &mut FunctionBuilder, lhs: SsaVal, rhs: SsaVal) -> SsaVal {
    emit_llvm_icmp(fb, LlvmIcmpPred::Ne, lhs, rhs)
}

/// Tests unsigned `idx >=u len : i64` (covers both `idx < 0` and `idx >= len` in one `uge` check).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `idx` - Candidate 0-based index `i64`.
/// * `len` - Unsigned length `i64`.
///
/// # Returns
/// `i1` [`SsaVal`] equal to `1` iff `idx` is out of bounds (`idx < 0 || idx >= len`).
fn emit_i64_uge_bounds_fail(fb: &mut FunctionBuilder, idx: SsaVal, len: SsaVal) -> SsaVal {
    emit_llvm_icmp(fb, LlvmIcmpPred::Uge, idx, len)
}

/// Allocates a uniform heap block with `tag_val` and initializes its payload words with `oml.store_init`.
///
/// Uses `oml.alloc_small` for `fields.len() <= 256` and `oml.alloc_shr` for larger blocks.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - `!oml.domain_state` [`SsaVal`].
/// * `tag_val` - `i64` block tag byte [`SsaVal`].
/// * `fields` - Payload `!oml.value` [`SsaVal`] slice.
///
/// # Returns
/// Initialized `!oml.value` heap block pointer.
fn emit_alloc_and_init_block(
    fb: &mut FunctionBuilder,
    domain: SsaVal,
    tag_val: SsaVal,
    fields: &[SsaVal],
) -> SsaVal {
    let wosize_i64 = i64::try_from(fields.len()).unwrap_or(0);
    let wosize_v = fb.arith_const_i64(wosize_i64);
    let hdr = fb.oml().make_header(wosize_v, tag_val);
    let blk = if wosize_i64 <= MAX_YOUNG_WOSIZE {
        fb.oml().alloc_small(domain, hdr)
    } else {
        fb.emit_op1(
            "oml.alloc_shr",
            &[domain, hdr],
            Vec::new(),
            MlirType::Oml(OmlType::Value),
        )
    };
    for (idx, &f_val) in fields.iter().enumerate() {
        let idx_v = fb.arith_const_i64(i64::try_from(idx).unwrap_or(0));
        let ensured = ensure_oml_value(fb, f_val);
        fb.oml().store_init(blk, idx_v, ensured);
    }
    blk
}

/// Materializes a static OCaml `String_tag` (`252`) constant global for `text`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`] supplying function-unique symbol numbering.
/// * `fb` - Active [`FunctionBuilder`].
/// * `text` - String literal payload.
///
/// # Returns
/// `!oml.value` [`SsaVal`] pointing to Field 0 of the static `String_tag` block.
fn emit_string_literal_global(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    text: &str,
) -> SsaVal {
    let idx = state.inline_slot_counter;
    state.inline_slot_counter = state.inline_slot_counter.saturating_add(1);
    let sym = format!("olang_str_{}_{idx}", state.fn_sym);
    fb.emit_op1(
        "oml.const_block_global",
        &[],
        vec![
            (String::from("sym_name"), MlirAttr::Str(sym)),
            (String::from("string_value"), MlirAttr::Str(text.to_owned())),
        ],
        MlirType::Oml(OmlType::Value),
    )
}

/// Atomically mints a fresh monotonically increasing tagged OCaml `int` (`> 2^30`) from `@__olang_oo_id_block`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
///
/// # Returns
/// Fresh tagged `!oml.value` integer (`Val_int(1_500_000_001 + k)`).
fn emit_fresh_runtime_id_tagged(fb: &mut FunctionBuilder) -> SsaVal {
    let val_ty = MlirType::Oml(OmlType::Value);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let base_hdr = emit_const_block_global(fb, "__olang_oo_id_block");
    let base_i64 = cast_type(fb, base_hdr, i64_ty);
    let eight = fb.arith_const_i64(8);
    let cell_i64 = fb.emit_op1("llvm.add", &[base_i64, eight], Vec::new(), i64_ty);
    let cell = cast_type(fb, cell_i64, val_ty);
    let one = fb.arith_const_i64(1);
    let tagged_one = fb.oml().tag_int(one);
    fb.emit_op1(
        "oml.atomic_faa_seqcst",
        &[cell, tagged_one],
        Vec::new(),
        val_ty,
    )
}

/// Copies all `0..wo` fields from `src_blk` into freshly allocated `dst_blk`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `src_blk` - Source `!oml.value` heap block.
/// * `dst_blk` - Destination `!oml.value` heap block.
/// * `wo` - `i64` payload word count (`wosize`).
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
fn emit_copy_block_fields(
    fb: &mut FunctionBuilder,
    src_blk: SsaVal,
    dst_blk: SsaVal,
    wo: SsaVal,
) -> OlangResult<()> {
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let c0 = fb.arith_const_i64(0);
    let c1 = fb.arith_const_i64(1);
    let (hdr_blk, hdr_args) = fb.create_block(&[i64_ty]);
    let (body_blk, _) = fb.create_block(&[]);
    let (exit_blk, _) = fb.create_block(&[]);
    fb.cf_br(hdr_blk, &[c0]);
    fb.switch_to_block(hdr_blk)?;
    let idx = hdr_args.first().copied().unwrap_or(c0);
    let keep_going = emit_llvm_icmp(fb, LlvmIcmpPred::Slt, idx, wo);
    fb.cf_cond_br(keep_going, body_blk, &[], exit_blk, &[]);
    fb.switch_to_block(body_blk)?;
    let v = fb.oml().load_field(src_blk, idx);
    fb.oml().store_init(dst_blk, idx, v);
    let next_idx = emit_llvm_i64_binop(fb, LlvmIntBinOp::Add, idx, c1);
    fb.cf_br(hdr_blk, &[next_idx]);
    fb.switch_to_block(exit_blk)
}

/// Allocates a unified `EXN_PACKET_TAG` (`244`) block `[payload..., tagged_hash, name_str]`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `tag_name` - Exception or effect constructor name.
/// * `payload` - Lowered `!oml.value` payload slice.
/// * `explicit_tag` - Optional runtime `!oml.value` tagged stamp overriding the static hash.
///
/// # Returns
/// Allocated `!oml.value` packet block.
fn emit_exn_or_eff_packet_ext(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    tag_name: &str,
    payload: &[SsaVal],
    explicit_tag: Option<SsaVal>,
) -> SsaVal {
    let tagged_hash = explicit_tag.unwrap_or_else(|| {
        let hc = fb.arith_const_i64(compute_tag_hash_i64(tag_name));
        fb.oml().tag_int(hc)
    });
    let name_str = emit_string_literal_global(state, fb, tag_name);
    let mut words = Vec::with_capacity(payload.len().saturating_add(2));
    words.extend_from_slice(payload);
    words.push(tagged_hash);
    words.push(name_str);
    let tag_v = fb.arith_const_i64(EXN_PACKET_TAG);
    emit_alloc_and_init_block(fb, state.domain, tag_v, &words)
}

/// Allocates a unified `EXN_PACKET_TAG` (`244`) block with a static 31-bit constructor hash.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `tag_name` - Exception or effect constructor name.
/// * `payload` - Lowered `!oml.value` payload slice.
///
/// # Returns
/// Allocated `!oml.value` packet block.
fn emit_exn_or_eff_packet(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    tag_name: &str,
    payload: &[SsaVal],
) -> SsaVal {
    emit_exn_or_eff_packet_ext(state, fb, tag_name, payload, None)
}

/// Closed sorted table of built-in `Stdlib` and `olang-rt` `caml_*` runtime primitives routed
/// through `@olang_rt_stdlib_prim` (excluding direct C-ABI symbols and third-party FFI stubs).
const ROUTED_STDLIB_CAML_PRIMS: &[&str] = &[
    "caml_acos_float",
    "caml_acosh_float",
    "caml_alloc_shallow_fiber",
    "caml_alloc_stack",
    "caml_asin_float",
    "caml_asinh_float",
    "caml_atan2_float",
    "caml_atan_float",
    "caml_atanh_float",
    "caml_atomic_make_contended",
    "caml_ba_blit",
    "caml_ba_change_layout",
    "caml_ba_create",
    "caml_ba_dim",
    "caml_ba_fill",
    "caml_ba_get_1",
    "caml_ba_get_2",
    "caml_ba_get_3",
    "caml_ba_get_generic",
    "caml_ba_kind",
    "caml_ba_layout",
    "caml_ba_num_dims",
    "caml_ba_reshape",
    "caml_ba_set_1",
    "caml_ba_set_2",
    "caml_ba_set_3",
    "caml_ba_set_generic",
    "caml_ba_size_in_bytes",
    "caml_ba_slice",
    "caml_ba_sub",
    "caml_ba_uint8_size_in_bytes",
    "caml_backtrace_status",
    "caml_blit_bytes",
    "caml_blit_string",
    "caml_bytes_get",
    "caml_bytes_of_string",
    "caml_bytes_set",
    "caml_bytes_unsafe_get",
    "caml_bytes_unsafe_set",
    "caml_cbrt_float",
    "caml_ceil_float",
    "caml_channel_descriptor",
    "caml_continuation_use",
    "caml_copysign_float",
    "caml_cos_float",
    "caml_cosh_float",
    "caml_create_bytes",
    "caml_create_local_bytes",
    "caml_domain_dls_get",
    "caml_domain_dls_set",
    "caml_domain_join",
    "caml_domain_register_hooks",
    "caml_domain_self",
    "caml_domain_spawn",
    "caml_dynlink_is_native",
    "caml_dynlink_load_shared",
    "caml_effect_register_exns",
    "caml_ephemeron_blit_data",
    "caml_ephemeron_blit_key",
    "caml_ephemeron_check_data",
    "caml_ephemeron_check_key",
    "caml_ephemeron_create",
    "caml_ephemeron_get_data",
    "caml_ephemeron_get_data_copy",
    "caml_ephemeron_get_key",
    "caml_ephemeron_get_key_copy",
    "caml_ephemeron_set_data",
    "caml_ephemeron_set_key",
    "caml_ephemeron_unset_data",
    "caml_ephemeron_unset_key",
    "caml_erf_float",
    "caml_erfc_float",
    "caml_eventlog_pause",
    "caml_eventlog_resume",
    "caml_exp2_float",
    "caml_exp_float",
    "caml_expm1_float",
    "caml_fill_bytes",
    "caml_final_register",
    "caml_final_register_called_without_value",
    "caml_final_release",
    "caml_float_of_string",
    "caml_floatarray_create",
    "caml_floatarray_get",
    "caml_floatarray_set",
    "caml_floor_float",
    "caml_fma_float",
    "caml_fmod_float",
    "caml_format_float",
    "caml_format_int",
    "caml_frexp_float",
    "caml_gc_compaction",
    "caml_gc_counters",
    "caml_gc_full_major",
    "caml_gc_get",
    "caml_gc_major",
    "caml_gc_major_slice",
    "caml_gc_minor",
    "caml_gc_minor_words",
    "caml_gc_quick_stat",
    "caml_gc_set",
    "caml_gc_stat",
    "caml_get_continuation_callstack",
    "caml_get_current_callstack",
    "caml_get_exception_raw_backtrace",
    "caml_get_minor_free",
    "caml_hashtbl_ctl",
    "caml_hypot_float",
    "caml_input_value",
    "caml_install_signal_handler",
    "caml_int32_bits_of_float",
    "caml_int32_float_of_bits",
    "caml_int32_format",
    "caml_int32_of_float",
    "caml_int32_of_string",
    "caml_int32_to_float",
    "caml_int64_bits_of_float",
    "caml_int64_float_of_bits",
    "caml_int64_format",
    "caml_int64_of_float",
    "caml_int64_of_int32",
    "caml_int64_of_nativeint",
    "caml_int64_of_string",
    "caml_int64_to_float",
    "caml_int64_to_int32",
    "caml_int64_to_nativeint",
    "caml_int_of_string",
    "caml_lazy_force_block",
    "caml_lazy_force_val_block",
    "caml_lazy_from_val",
    "caml_lazy_is_val",
    "caml_lazy_make_block",
    "caml_lazy_make_forward",
    "caml_ldexp_float",
    "caml_log10_float",
    "caml_log1p_float",
    "caml_log2_float",
    "caml_log_float",
    "caml_make_float_vect",
    "caml_make_vect",
    "caml_marshal_string_data_size",
    "caml_memprof_discard",
    "caml_memprof_start",
    "caml_memprof_stop",
    "caml_ml_binary_mode",
    "caml_ml_bytes_length",
    "caml_ml_channel_size",
    "caml_ml_channel_size_64",
    "caml_ml_close_channel",
    "caml_ml_condition_broadcast",
    "caml_ml_condition_new",
    "caml_ml_condition_signal",
    "caml_ml_condition_wait",
    "caml_ml_domain_cpu_relax",
    "caml_ml_enable_runtime_warnings",
    "caml_ml_flush",
    "caml_ml_input",
    "caml_ml_input_char",
    "caml_ml_input_int",
    "caml_ml_input_scan_line_full",
    "caml_ml_is_binary_mode",
    "caml_ml_is_buffered",
    "caml_ml_isatty",
    "caml_ml_mutex_lock",
    "caml_ml_mutex_new",
    "caml_ml_mutex_try_lock",
    "caml_ml_mutex_unlock",
    "caml_ml_open_descriptor_in",
    "caml_ml_open_descriptor_out",
    "caml_ml_out_channels_list",
    "caml_ml_output",
    "caml_ml_output_bytes",
    "caml_ml_output_char",
    "caml_ml_output_int",
    "caml_ml_pos_in",
    "caml_ml_pos_in_64",
    "caml_ml_pos_out",
    "caml_ml_pos_out_64",
    "caml_ml_runtime_warnings_enabled",
    "caml_ml_seek_in",
    "caml_ml_seek_in_64",
    "caml_ml_seek_out",
    "caml_ml_seek_out_64",
    "caml_ml_set_binary_mode",
    "caml_ml_set_buffered",
    "caml_ml_string_length",
    "caml_mod_alloc_slots",
    "caml_mod_get_slot",
    "caml_mod_overwrite_block",
    "caml_mod_set_slot",
    "caml_modf_float",
    "caml_nativeint_format",
    "caml_nativeint_of_float",
    "caml_nativeint_of_int32",
    "caml_nativeint_of_string",
    "caml_nativeint_to_float",
    "caml_nativeint_to_int32",
    "caml_nextafter_float",
    "caml_obj_add_offset",
    "caml_obj_block",
    "caml_obj_dup",
    "caml_obj_raw_field",
    "caml_obj_reachable_words",
    "caml_obj_set_raw_field",
    "caml_obj_tag",
    "caml_obj_truncate",
    "caml_obj_with_tag",
    "caml_oo_alloc_object",
    "caml_oo_clone_object",
    "caml_oo_is_null_self",
    "caml_output_value",
    "caml_pin_immortal_const",
    "caml_power_float",
    "caml_recommended_domain_count",
    "caml_record_backtrace",
    "caml_register_named_value",
    "caml_resolve_raw_backtrace_slot",
    "caml_round_float",
    "caml_runtime_parameters",
    "caml_runtime_variant",
    "caml_shallow_continue",
    "caml_shallow_continue_bc",
    "caml_sin_float",
    "caml_sinh_float",
    "caml_sqrt_float",
    "caml_string_get",
    "caml_string_of_bytes",
    "caml_string_unsafe_get",
    "caml_sys_argv",
    "caml_sys_chdir",
    "caml_sys_close",
    "caml_sys_const_big_endian",
    "caml_sys_const_int_size",
    "caml_sys_const_ostype_cygwin",
    "caml_sys_const_ostype_unix",
    "caml_sys_const_ostype_win32",
    "caml_sys_const_word_size",
    "caml_sys_enable_runtime_warnings",
    "caml_sys_executable_name",
    "caml_sys_exit",
    "caml_sys_file_exists",
    "caml_sys_get_argv",
    "caml_sys_get_config",
    "caml_sys_getcwd",
    "caml_sys_getenv",
    "caml_sys_is_directory",
    "caml_sys_is_regular_file",
    "caml_sys_isatty",
    "caml_sys_mkdir",
    "caml_sys_open",
    "caml_sys_random_seed",
    "caml_sys_read_directory",
    "caml_sys_remove",
    "caml_sys_rename",
    "caml_sys_rmdir",
    "caml_sys_runtime_warnings_enabled",
    "caml_sys_system_command",
    "caml_sys_time",
    "caml_sys_unsafe_getenv_opt",
    "caml_tan_float",
    "caml_tanh_float",
    "caml_trunc_float",
    "caml_unix_accept",
    "caml_unix_access",
    "caml_unix_bind",
    "caml_unix_chdir",
    "caml_unix_chmod",
    "caml_unix_chown",
    "caml_unix_clear_close_on_exec",
    "caml_unix_clear_nonblock",
    "caml_unix_close",
    "caml_unix_closedir",
    "caml_unix_connect",
    "caml_unix_create_process",
    "caml_unix_create_process_bc",
    "caml_unix_create_process_native",
    "caml_unix_dup",
    "caml_unix_dup2",
    "caml_unix_environment_unsafe",
    "caml_unix_error_message",
    "caml_unix_execv",
    "caml_unix_execve",
    "caml_unix_execvp",
    "caml_unix_execvpe",
    "caml_unix_exit",
    "caml_unix_fchmod",
    "caml_unix_fchown",
    "caml_unix_fork",
    "caml_unix_fstat",
    "caml_unix_fstat_64",
    "caml_unix_fsync",
    "caml_unix_ftruncate",
    "caml_unix_ftruncate_64",
    "caml_unix_getaddrinfo",
    "caml_unix_getcwd",
    "caml_unix_getegid",
    "caml_unix_geteuid",
    "caml_unix_getgid",
    "caml_unix_gethostname",
    "caml_unix_getpeername",
    "caml_unix_getpid",
    "caml_unix_getppid",
    "caml_unix_getsockname",
    "caml_unix_getsockopt",
    "caml_unix_gettimeofday",
    "caml_unix_getuid",
    "caml_unix_gmtime",
    "caml_unix_has_symlink",
    "caml_unix_inet_addr_of_string",
    "caml_unix_isatty",
    "caml_unix_kill",
    "caml_unix_link",
    "caml_unix_listen",
    "caml_unix_localtime",
    "caml_unix_lockf",
    "caml_unix_lseek",
    "caml_unix_lseek_64",
    "caml_unix_lstat",
    "caml_unix_lstat_64",
    "caml_unix_map_file",
    "caml_unix_map_file_bytecode",
    "caml_unix_mkdir",
    "caml_unix_mkfifo",
    "caml_unix_mktime",
    "caml_unix_nice",
    "caml_unix_open",
    "caml_unix_opendir",
    "caml_unix_pause",
    "caml_unix_pipe",
    "caml_unix_putenv",
    "caml_unix_read",
    "caml_unix_readdir",
    "caml_unix_readlink",
    "caml_unix_realpath",
    "caml_unix_recv",
    "caml_unix_recvfrom",
    "caml_unix_rename",
    "caml_unix_rewinddir",
    "caml_unix_rmdir",
    "caml_unix_select",
    "caml_unix_send",
    "caml_unix_sendto",
    "caml_unix_sendto_native",
    "caml_unix_set_close_on_exec",
    "caml_unix_set_nonblock",
    "caml_unix_setsockopt",
    "caml_unix_shutdown",
    "caml_unix_sigpending",
    "caml_unix_sigprocmask",
    "caml_unix_single_write",
    "caml_unix_sleep",
    "caml_unix_socket",
    "caml_unix_socketpair",
    "caml_unix_stat",
    "caml_unix_stat_64",
    "caml_unix_string_of_inet_addr",
    "caml_unix_symlink",
    "caml_unix_time",
    "caml_unix_times",
    "caml_unix_truncate",
    "caml_unix_truncate_64",
    "caml_unix_umask",
    "caml_unix_unlink",
    "caml_unix_unsetenv",
    "caml_unix_wait",
    "caml_unix_waitpid",
    "caml_unix_write",
    "caml_weak_blit",
    "caml_weak_check",
    "caml_weak_create",
    "caml_weak_get",
    "caml_weak_get_copy",
    "caml_weak_set",
];

/// Checks whether `prim` should be dispatched through `@olang_rt_stdlib_prim`.
///
/// # Arguments
/// * `prim` - `external` primitive symbol string.
///
/// # Returns
/// `true` for `%...` intrinsics and built-in `Stdlib` `caml_*` primitives in [`ROUTED_STDLIB_CAML_PRIMS`].
fn is_routed_stdlib_prim(prim: &str) -> bool {
    prim.starts_with('%') || ROUTED_STDLIB_CAML_PRIMS.binary_search(&prim).is_ok()
}

/// Emits zero-checked and `Int.min_int / -1`-safe 63-bit integer `/` or `mod`, raising
/// `Division_by_zero` via `oml.raise_value` when the divisor is `0`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - `!oml.domain_state` [`SsaVal`].
/// * `lhs` - Left `!oml.value` tagged integer.
/// * `rhs` - Right `!oml.value` tagged integer.
/// * `is_rem` - [`AttrFlag::Enabled`] for `mod`, [`AttrFlag::Disabled`] for `/`.
///
/// # Returns
/// Tagged `!oml.value` quotient or remainder.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid block switching.
fn emit_checked_div_or_rem(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    domain: SsaVal,
    lhs: SsaVal,
    rhs: SsaVal,
    is_rem: AttrFlag,
) -> OlangResult<SsaVal> {
    let x = fb.oml().untag_int(lhs);
    let y = fb.oml().untag_int(rhs);
    let is_zero = emit_i64_eq_zero(fb, y);

    let (raise_blk, _) = fb.create_block(&[]);
    let (check_neg1_blk, _) = fb.create_block(&[]);
    let (neg1_blk, _) = fb.create_block(&[]);
    let (safe_div_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[MlirType::Oml(OmlType::Value)]);

    fb.cf_cond_br(is_zero, raise_blk, &[], check_neg1_blk, &[]);

    fb.switch_to_block(raise_blk)?;
    let div_zero_exn = emit_exn_or_eff_packet(state, fb, "Division_by_zero", &[]);
    let raised = fb.oml().raise_value(domain, div_zero_exn);
    fb.cf_br(join_blk, &[raised]);

    fb.switch_to_block(check_neg1_blk)?;
    let neg_one = fb.arith_const_i64(-1);
    let is_neg1 = emit_i64_eq(fb, y, neg_one);
    fb.cf_cond_br(is_neg1, neg1_blk, &[], safe_div_blk, &[]);

    fb.switch_to_block(neg1_blk)?;
    let zero = fb.arith_const_i64(0);
    let raw_neg1_out = match is_rem {
        AttrFlag::Enabled => zero,
        AttrFlag::Disabled => emit_llvm_i64_binop(fb, LlvmIntBinOp::Sub, zero, x),
    };
    let tagged_neg1 = fb.oml().tag_int(raw_neg1_out);
    fb.cf_br(join_blk, &[tagged_neg1]);

    fb.switch_to_block(safe_div_blk)?;
    let raw_safe = match is_rem {
        AttrFlag::Enabled => emit_llvm_i64_binop(fb, LlvmIntBinOp::Srem, x, y),
        AttrFlag::Disabled => emit_llvm_i64_binop(fb, LlvmIntBinOp::Sdiv, x, y),
    };
    let tagged_safe = fb.oml().tag_int(raw_safe);
    fb.cf_br(join_blk, &[tagged_safe]);

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(tagged_safe))
}

/// Emits bounds-checked `Array.get` (`arr.(idx)`), omitting `Double_array_tag` (`254`) float-boxing
/// when `res_ty` is statically guaranteed not to be `float` (`!hloml.closure`, `!hloml.int`, etc.).
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - `!oml.domain_state`.
/// * `arr` - `!oml.value` array block.
/// * `idx_tagged` - `!oml.value` tagged index.
/// * `res_ty` - Optional HLOML result [`MlirType`].
///
/// # Returns
/// Loaded `!oml.value` element (boxed via `oml.box_float` only when `res_ty` may hold `float`).
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid block switching.
fn emit_array_get(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    domain: SsaVal,
    arr: SsaVal,
    idx_tagged: SsaVal,
    res_ty: Option<MlirType>,
) -> OlangResult<SsaVal> {
    let idx = fb.oml().untag_int(idx_tagged);
    let len = emit_header_wosize(fb, arr);
    let oob = emit_i64_uge_bounds_fail(fb, idx, len);

    let (oob_blk, _) = fb.create_block(&[]);
    let (inb_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[MlirType::Oml(OmlType::Value)]);

    fb.cf_cond_br(oob, oob_blk, &[], inb_blk, &[]);

    fb.switch_to_block(oob_blk)?;
    let oob_msg = emit_string_literal_global(state, fb, "index out of bounds");
    let inv_exn = emit_exn_or_eff_packet(state, fb, "Invalid_argument", &[oob_msg]);
    let raised = fb.oml().raise_value(domain, inv_exn);
    fb.cf_br(join_blk, &[raised]);

    let may_be_float = matches!(
        res_ty,
        None | Some(MlirType::Hloml(HlomlType::Float | HlomlType::Val))
    );
    fb.switch_to_block(inb_blk)?;
    if may_be_float {
        let (flat_blk, _) = fb.create_block(&[]);
        let (gen_blk, _) = fb.create_block(&[]);
        let tag = emit_header_tag(fb, arr);
        let c254 = fb.arith_const_i64(i64::from(BlockTag::DoubleArray.to_byte()));
        let is_flat = emit_i64_eq(fb, tag, c254);
        fb.cf_cond_br(is_flat, flat_blk, &[], gen_blk, &[]);

        fb.switch_to_block(flat_blk)?;
        let raw_slot = fb.oml().load_field(arr, idx);
        let bits = cast_type(fb, raw_slot, MlirType::Builtin(BuiltinScalarType::I64));
        let f_val = fb.emit_op1(
            "llvm.bitcast",
            &[bits],
            Vec::new(),
            MlirType::Builtin(BuiltinScalarType::F64),
        );
        let boxed_f = emit_box_float(fb, domain, f_val);
        fb.cf_br(join_blk, &[boxed_f]);

        fb.switch_to_block(gen_blk)?;
    }
    let elem = fb.oml().load_field(arr, idx);
    fb.cf_br(join_blk, &[elem]);

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(elem))
}

/// Emits bounds-checked and `Double_array_tag` (`254`)-dispatched `Array.set` (`arr.(idx) <- val`).
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - `!oml.domain_state`.
/// * `arr` - `!oml.value` array block.
/// * `idx_val` - `(idx_tagged, val)` `!oml.value` pair.
/// * `elem_ty` - Optional static `hloml` element [`MlirType`].
///
/// # Returns
/// `Val_unit` `!oml.value`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid block switching.
fn emit_array_set(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    domain: SsaVal,
    arr: SsaVal,
    idx_val: (SsaVal, SsaVal),
    elem_ty: Option<MlirType>,
) -> OlangResult<SsaVal> {
    let (idx_tagged, val) = idx_val;
    let idx = fb.oml().untag_int(idx_tagged);
    let len = emit_header_wosize(fb, arr);
    let oob = emit_i64_uge_bounds_fail(fb, idx, len);

    let (oob_blk, _) = fb.create_block(&[]);
    let (inb_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[MlirType::Oml(OmlType::Value)]);

    fb.cf_cond_br(oob, oob_blk, &[], inb_blk, &[]);

    fb.switch_to_block(oob_blk)?;
    let oob_msg = emit_string_literal_global(state, fb, "index out of bounds");
    let inv_exn = emit_exn_or_eff_packet(state, fb, "Invalid_argument", &[oob_msg]);
    let raised = fb.oml().raise_value(domain, inv_exn);
    fb.cf_br(join_blk, &[raised]);

    let may_be_float = matches!(
        elem_ty,
        None | Some(MlirType::Hloml(HlomlType::Float | HlomlType::Val))
    );
    let is_imm = elem_ty.is_some_and(is_provably_immediate_hloml_ty);

    fb.switch_to_block(inb_blk)?;
    if may_be_float {
        let (flat_blk, _) = fb.create_block(&[]);
        let (gen_blk, _) = fb.create_block(&[]);
        let tag = emit_header_tag(fb, arr);
        let c254 = fb.arith_const_i64(i64::from(BlockTag::DoubleArray.to_byte()));
        let is_flat = emit_i64_eq(fb, tag, c254);
        fb.cf_cond_br(is_flat, flat_blk, &[], gen_blk, &[]);

        fb.switch_to_block(flat_blk)?;
        let raw_f = emit_unbox_float(fb, val);
        let bits = fb.emit_op1(
            "llvm.bitcast",
            &[raw_f],
            Vec::new(),
            MlirType::Builtin(BuiltinScalarType::I64),
        );
        let word_v = cast_type(fb, bits, MlirType::Oml(OmlType::Value));
        fb.oml().store_init(arr, idx, word_v);
        let u1 = emit_val_unit(fb);
        fb.cf_br(join_blk, &[u1]);

        fb.switch_to_block(gen_blk)?;
    }
    if is_imm {
        fb.oml().store_init(arr, idx, val);
    } else {
        fb.oml().caml_modify(domain, arr, idx, val);
    }
    let u_out = emit_val_unit(fb);
    fb.cf_br(join_blk, &[u_out]);

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(u_out))
}

/// Allocates a flat `Double_array_tag` (`254`) block via `oml.alloc_double_array` and initializes
/// all `count` unboxed `f64` elements via `oml.float_array_set` (`ProvablyInBounds`) with zero
/// float boxing or write barriers.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - `!oml.domain_state` [`SsaVal`].
/// * `count_i64` - Untagged element count `i64` [`SsaVal`].
/// * `init_f` - Unboxed `f64` element initializer [`SsaVal`].
///
/// # Returns
/// Allocated and initialized `!oml.value` flat float array.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block switching.
fn emit_float_array_alloc_loop(
    fb: &mut FunctionBuilder,
    domain: SsaVal,
    count_i64: SsaVal,
    init_f: SsaVal,
) -> OlangResult<SsaVal> {
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let arr = fb.oml().alloc_double_array(domain, count_i64);
    let (hdr_blk, hdr_args) = fb.create_block(&[i64_ty]);
    let (body_blk, _) = fb.create_block(&[]);
    let (exit_blk, _) = fb.create_block(&[]);

    let zero = fb.arith_const_i64(0);
    fb.cf_br(hdr_blk, &[zero]);

    fb.switch_to_block(hdr_blk)?;
    let idx = hdr_args.first().copied().unwrap_or(zero);
    let in_bounds = emit_llvm_icmp(fb, LlvmIcmpPred::Slt, idx, count_i64);
    fb.cf_cond_br(in_bounds, body_blk, &[], exit_blk, &[]);

    fb.switch_to_block(body_blk)?;
    fb.oml()
        .float_array_set(arr, idx, init_f, BoundsCheckMode::ProvablyInBounds);
    let one = fb.arith_const_i64(1);
    let next = emit_llvm_i64_binop(fb, LlvmIntBinOp::Add, idx, one);
    fb.cf_br(hdr_blk, &[next]);

    fb.switch_to_block(exit_blk)?;
    Ok(arr)
}

/// Allocates a non-escaping stack-frame block via `oml.make_header` + `oml.alloc_stack_block`
/// and initializes its payload slots with `oml.store_init`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `tag_val` - `i64` block tag byte [`SsaVal`].
/// * `fields` - Ordered `!oml.value` payload [`SsaVal`] slice.
///
/// # Returns
/// Initialized stack-frame `!oml.value` block.
fn emit_stack_alloc_and_init_block(
    fb: &mut FunctionBuilder,
    tag_val: SsaVal,
    fields: &[SsaVal],
) -> SsaVal {
    let wosize = fb.arith_const_i64(i64::try_from(fields.len()).unwrap_or(0));
    let hdr = fb.oml().make_header(wosize, tag_val);
    let blk = fb.oml().alloc_stack_block(hdr);
    for (idx, &f_val) in fields.iter().enumerate() {
        let idx_v = fb.arith_const_i64(i64::try_from(idx).unwrap_or(0));
        fb.oml().store_init(blk, idx_v, f_val);
    }
    blk
}

/// Emits dynamic `Double_array_tag = 254` vs tag-`0` dispatch for polymorphic `[| e0; ... |]`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - `!oml.domain_state`.
/// * `elems` - Lowered `!oml.value` element slice.
///
/// # Returns
/// Allocated `!oml.value` array block.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid block switching.
fn emit_dynamic_construct_array(
    fb: &mut FunctionBuilder,
    domain: SsaVal,
    elems: &[SsaVal],
) -> OlangResult<SsaVal> {
    let Some(&first) = elems.first() else {
        let tag0 = fb.arith_const_i64(0);
        return Ok(emit_alloc_and_init_block(fb, domain, tag0, &[]));
    };

    let is_blk = fb.oml().is_block(first);
    let (check_tag_blk, _) = fb.create_block(&[]);
    let (flat_blk, _) = fb.create_block(&[]);
    let (boxed_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[MlirType::Oml(OmlType::Value)]);

    fb.cf_cond_br(is_blk, check_tag_blk, &[], boxed_blk, &[]);

    fb.switch_to_block(check_tag_blk)?;
    let htag = emit_header_tag(fb, first);
    let c253 = fb.arith_const_i64(i64::from(BlockTag::Double.to_byte()));
    let is_double = emit_i64_eq(fb, htag, c253);
    fb.cf_cond_br(is_double, flat_blk, &[], boxed_blk, &[]);

    fb.switch_to_block(flat_blk)?;
    let count_v = fb.arith_const_i64(i64::try_from(elems.len()).unwrap_or(0));
    let farr = fb.emit_op1(
        "oml.alloc_double_array",
        &[domain, count_v],
        Vec::new(),
        MlirType::Oml(OmlType::Value),
    );
    for (i, &el) in elems.iter().enumerate() {
        let idx_v = fb.arith_const_i64(i64::try_from(i).unwrap_or(0));
        let uf = emit_unbox_float(fb, el);
        let bits = fb.emit_op1(
            "llvm.bitcast",
            &[uf],
            Vec::new(),
            MlirType::Builtin(BuiltinScalarType::I64),
        );
        let w = cast_type(fb, bits, MlirType::Oml(OmlType::Value));
        fb.oml().store_init(farr, idx_v, w);
    }
    fb.cf_br(join_blk, &[farr]);

    fb.switch_to_block(boxed_blk)?;
    let tag0 = fb.arith_const_i64(0);
    let uarr = emit_alloc_and_init_block(fb, domain, tag0, elems);
    fb.cf_br(join_blk, &[uarr]);

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(uarr))
}

/// Resolves an interior atomic field location operand into `(record_block, untagged_field_idx)`.
///
/// # Arguments
/// * `state` - Active [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `src_loc` - Source `!hloml.atomic_loc` [`SsaVal`].
///
/// # Returns
/// Pair `(record_val, field_idx_i64)`.
fn resolve_atomic_loc(
    state: &FnLowerState,
    fb: &mut FunctionBuilder,
    src_loc: SsaVal,
) -> (SsaVal, SsaVal) {
    if let Some(&pair) = state.atomic_locs.get(&src_loc.id) {
        return pair;
    }
    let loc_v = state.get_oml_val(fb, src_loc);
    let c0 = fb.arith_const_i64(0);
    let c1 = fb.arith_const_i64(1);
    let rec = fb.oml().load_field(loc_v, c0);
    let tagged_idx = fb.oml().load_field(loc_v, c1);
    let idx = fb.oml().untag_int(tagged_idx);
    (rec, idx)
}

/// Lowers a single `OpKind::Generic` operation from `hloml` into `fb`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op_name` - Operation name string.
/// * `operands` - Source operand [`SsaVal`] slice.
/// * `results` - Source result [`SsaVal`] slice.
/// * `attrs` - Operation attribute slice.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
fn lower_generic_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let domain = state.domain;

    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "arith.constant" => {
            let _ = results.first().map(|r0| {
                if let Some(MlirAttr::I64(v)) = find_attr(attrs, "value") {
                    state.const_i64.insert(r0.id, *v);
                }
                let out = fb.emit_op1("arith.constant", &[], attrs.to_vec(), r0.ty);
                state.val_map.insert(r0.id, out)
            });
        }
        "hloml.const_unit" => {
            let u = emit_val_unit(fb);
            bind1(state, u);
        }
        "hloml.const_bool" | "hloml.const_char" => {
            let raw = state.op_val(fb, operands, 0);
            let tagged = fb.oml().tag_int(raw);
            bind1(state, tagged);
        }
        "hloml.const_int" => {
            let o0_id = operands.first().map_or(u32::MAX, |o| o.id);
            if let Some(&k) = state.const_i64.get(&o0_id) {
                let _ = results
                    .first()
                    .map(|r0| state.const_hloml_int.insert(r0.id, k));
            }
            let raw = state.op_val(fb, operands, 0);
            let tagged = fb.oml().tag_int(raw);
            bind1(state, tagged);
        }
        "hloml.const_float" => {
            let raw_f = state.op_val(fb, operands, 0);
            state.bind_float_res(fb, results, raw_f);
        }
        "hloml.const_string" => {
            let sblk = if let Some(MlirAttr::Str(s)) = find_attr(attrs, "sym_name") {
                emit_const_block_global(fb, s)
            } else {
                let text = match find_attr(attrs, "value") {
                    Some(MlirAttr::Str(s)) => s.as_str(),
                    _ => "",
                };
                emit_string_literal_global(state, fb, text)
            };
            bind1(state, sblk);
        }
        "hloml.box_int32" | "hloml.box_int64" | "hloml.box_nativeint" => {
            let raw_v = state.op_val(fb, operands, 0);
            let ops_sym = match op_name {
                "hloml.box_int32" => "olang_custom_int32_ops",
                "hloml.box_int64" => "olang_custom_int64_ops",
                _ => "olang_custom_nativeint_ops",
            };
            let val_ty = MlirType::Oml(OmlType::Value);
            let sym_addr = emit_symbol_c_ptr(fb, ops_sym);
            let ops_val = cast_type(fb, sym_addr, val_ty);
            let payload = if op_name == "hloml.box_int32" {
                let tagged = ensure_oml_value(fb, raw_v);
                let sext_v = fb.oml().untag_int(tagged);
                cast_type(fb, sext_v, val_ty)
            } else {
                cast_type(fb, raw_v, val_ty)
            };
            let custom_tag = fb.arith_const_i64(i64::from(BlockTag::Custom.to_byte()));
            let blk = emit_alloc_and_init_block(fb, domain, custom_tag, &[ops_val, payload]);
            bind1(state, blk);
        }
        _ => lower_arith_generic_op(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Lowers 63-bit tagged integer arithmetic, float arithmetic, and comparisons into `fb`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op_name` - Operation name string.
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
/// * `attrs` - Operation attribute slice.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
fn lower_arith_generic_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let val_ty = MlirType::Oml(OmlType::Value);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let domain = state.domain;
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "hloml.int_neg" => {
            let a = state.op_oml(fb, operands, 0);
            let a_w = cast_type(fb, a, i64_ty);
            let c2 = fb.arith_const_i64(2);
            let neg_w = emit_llvm_i64_binop(fb, LlvmIntBinOp::Sub, c2, a_w);
            bind1(state, cast_type(fb, neg_w, val_ty));
        }
        "hloml.int_add" => {
            // (a + b) - 1
            let a = state.op_oml(fb, operands, 0);
            let b = state.op_oml(fb, operands, 1);
            let aw = cast_type(fb, a, i64_ty);
            let bw = cast_type(fb, b, i64_ty);
            let c1 = fb.arith_const_i64(1);
            let sum = emit_llvm_i64_binop(fb, LlvmIntBinOp::Add, aw, bw);
            let res_w = emit_llvm_i64_binop(fb, LlvmIntBinOp::Sub, sum, c1);
            bind1(state, cast_type(fb, res_w, val_ty));
        }
        "hloml.int_sub" => {
            // (a - b) + 1
            let a = state.op_oml(fb, operands, 0);
            let b = state.op_oml(fb, operands, 1);
            let aw = cast_type(fb, a, i64_ty);
            let bw = cast_type(fb, b, i64_ty);
            let c1 = fb.arith_const_i64(1);
            let diff = emit_llvm_i64_binop(fb, LlvmIntBinOp::Sub, aw, bw);
            let res_w = emit_llvm_i64_binop(fb, LlvmIntBinOp::Add, diff, c1);
            bind1(state, cast_type(fb, res_w, val_ty));
        }
        "hloml.int_mul" => {
            // ((a >> 1) * (b - 1)) + 1
            let a = state.op_oml(fb, operands, 0);
            let b = state.op_oml(fb, operands, 1);
            let a_shr = fb.oml().untag_int(a);
            let bw = cast_type(fb, b, i64_ty);
            let c1 = fb.arith_const_i64(1);
            let b_m1 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Sub, bw, c1);
            let prod = emit_llvm_i64_binop(fb, LlvmIntBinOp::Mul, a_shr, b_m1);
            let res_w = emit_llvm_i64_binop(fb, LlvmIntBinOp::Add, prod, c1);
            bind1(state, cast_type(fb, res_w, val_ty));
        }
        "hloml.int_div" | "hloml.int_rem" => {
            let a = state.op_oml(fb, operands, 0);
            let b = state.op_oml(fb, operands, 1);
            let rem_flag = if op_name == "hloml.int_rem" {
                AttrFlag::Enabled
            } else {
                AttrFlag::Disabled
            };
            let out = emit_checked_div_or_rem(state, fb, domain, a, b, rem_flag)?;
            bind1(state, out);
        }
        "hloml.int_and" | "hloml.int_or" | "hloml.int_xor" => {
            let a = state.op_oml(fb, operands, 0);
            let b = state.op_oml(fb, operands, 1);
            let aw = cast_type(fb, a, i64_ty);
            let bw = cast_type(fb, b, i64_ty);
            let res_w = match op_name {
                "hloml.int_and" => emit_llvm_i64_binop(fb, LlvmIntBinOp::And, aw, bw),
                "hloml.int_or" => emit_llvm_i64_binop(fb, LlvmIntBinOp::Or, aw, bw),
                _ => {
                    let x = emit_llvm_i64_binop(fb, LlvmIntBinOp::Xor, aw, bw);
                    let c1 = fb.arith_const_i64(1);
                    emit_llvm_i64_binop(fb, LlvmIntBinOp::Or, x, c1)
                }
            };
            bind1(state, cast_type(fb, res_w, val_ty));
        }
        "hloml.int_shl" | "hloml.int_lshr" | "hloml.int_ashr" => {
            let a = state.op_oml(fb, operands, 0);
            let b = state.op_oml(fb, operands, 1);
            let x = fb.oml().untag_int(a);
            let raw_sh = fb.oml().untag_int(b);
            let mask63 = fb.arith_const_i64(63);
            let sh = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, raw_sh, mask63);
            let shifted = match op_name {
                "hloml.int_shl" => emit_llvm_i64_binop(fb, LlvmIntBinOp::Shl, x, sh),
                "hloml.int_lshr" => {
                    let u63_mask = fb.arith_const_i64(i64::MAX);
                    let masked_x = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, x, u63_mask);
                    emit_llvm_i64_binop(fb, LlvmIntBinOp::Lshr, masked_x, sh)
                }
                _ => emit_llvm_i64_binop(fb, LlvmIntBinOp::Ashr, x, sh),
            };
            bind1(state, fb.oml().tag_int(shifted));
        }
        _ => lower_float_and_cmp_op(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Lowers `hloml.float_*` operations and `hloml.cmp` into `fb`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op_name` - Operation name string.
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
/// * `attrs` - Operation attribute slice.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
fn lower_float_and_cmp_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    match op_name {
        "hloml.float_neg" => {
            let uf = state.op_f64(fb, operands, 0);
            let nf = fb.emit_op1(
                "llvm.fneg",
                &[uf],
                Vec::new(),
                MlirType::Builtin(BuiltinScalarType::F64),
            );
            state.bind_float_res(fb, results, nf);
        }
        "hloml.float_add" | "hloml.float_sub" | "hloml.float_mul" | "hloml.float_div" => {
            let fa = state.op_f64(fb, operands, 0);
            let fb_val = state.op_f64(fb, operands, 1);
            let fop = match op_name {
                "hloml.float_add" => "llvm.fadd",
                "hloml.float_sub" => "llvm.fsub",
                "hloml.float_mul" => "llvm.fmul",
                _ => "llvm.fdiv",
            };
            let fres = fb.emit_op1(
                fop,
                &[fa, fb_val],
                Vec::new(),
                MlirType::Builtin(BuiltinScalarType::F64),
            );
            state.bind_float_res(fb, results, fres);
        }
        "hloml.cmp" => emit_hloml_cmp_op(state, fb, operands, results, attrs)?,
        _ => lower_aggregate_generic_op(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Lowers `hloml.cmp` into direct integer `llvm.icmp`, fast-path immediate `eq`/`ne`, or `@caml_*`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `operands` - `[lhs, rhs]` operand slice.
/// * `results` - Single boolean result slice.
/// * `attrs` - Operation attributes (`predicate`, `scalar_eq`).
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
fn emit_hloml_cmp_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let a = state.op_oml(fb, operands, 0);
    let b = state.op_oml(fb, operands, 1);
    let pred = match find_attr(attrs, "predicate") {
        Some(MlirAttr::Str(s)) => s.as_str(),
        _ => "eq",
    };
    if is_direct_scalar_cmp(operands, attrs) {
        let aw = cast_type(fb, a, i64_ty);
        let bw = cast_type(fb, b, i64_ty);
        let icmp_pred = match pred {
            "ne" | "phys_ne" => LlvmIcmpPred::Ne,
            "lt" => LlvmIcmpPred::Slt,
            "le" => LlvmIcmpPred::Sle,
            "gt" => LlvmIcmpPred::Sgt,
            "ge" => LlvmIcmpPred::Sge,
            _ => LlvmIcmpPred::Eq,
        };
        let flag_i1 = emit_llvm_icmp(fb, icmp_pred, aw, bw);
        state.bind_bool_i1_res(fb, results, flag_i1);
    } else if matches!(pred, "eq" | "ne") {
        let aw = cast_type(fb, a, i64_ty);
        let bw = cast_type(fb, b, i64_ty);
        let either_bits = emit_llvm_i64_binop(fb, LlvmIntBinOp::Or, aw, bw);
        let c1 = fb.arith_const_i64(1);
        let c0 = fb.arith_const_i64(0);
        let low_bit = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, either_bits, c1);
        let any_imm = emit_llvm_icmp(fb, LlvmIcmpPred::Ne, low_bit, c0);
        let (imm_blk, _) = fb.create_block(&[]);
        let (blk_blk, _) = fb.create_block(&[]);
        let (join_blk, join_args) = fb.create_block(&[MlirType::Oml(OmlType::Value)]);
        fb.cf_cond_br(any_imm, imm_blk, &[], blk_blk, &[]);

        fb.switch_to_block(imm_blk)?;
        let icmp_p = if pred == "ne" {
            LlvmIcmpPred::Ne
        } else {
            LlvmIcmpPred::Eq
        };
        let flag_i1 = emit_llvm_icmp(fb, icmp_p, aw, bw);
        let flag_i64 = fb.emit_op1("llvm.zext", &[flag_i1], Vec::new(), i64_ty);
        let imm_res = fb.oml().tag_int(flag_i64);
        fb.cf_br(join_blk, &[imm_res]);

        fb.switch_to_block(blk_blk)?;
        let c_sym = if pred == "ne" {
            "caml_notequal"
        } else {
            "caml_equal"
        };
        let c_ptr = emit_symbol_c_ptr(fb, c_sym);
        let slow_res = fb.emit_op1(
            "oml.c_call_noalloc",
            &[c_ptr, a, b],
            Vec::new(),
            MlirType::Oml(OmlType::Value),
        );
        fb.cf_br(join_blk, &[slow_res]);

        fb.switch_to_block(join_blk)?;
        state.bind_res(results, join_args.first().copied().unwrap_or(imm_res));
    } else {
        let c_sym = match pred {
            "lt" => "caml_lessthan",
            "le" => "caml_lessequal",
            "gt" => "caml_greaterthan",
            _ => "caml_greaterequal",
        };
        let c_ptr = emit_symbol_c_ptr(fb, c_sym);
        let out = fb.emit_op1(
            "oml.c_call_noalloc",
            &[c_ptr, a, b],
            Vec::new(),
            MlirType::Oml(OmlType::Value),
        );
        state.bind_res(results, out);
    }
    Ok(())
}

/// Emits `hloml.read_tag` CFG branching across immediate, exception-packet (`tag 248`), and block tags.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
fn emit_read_tag_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    operands: &[SsaVal],
    results: &[SsaVal],
) -> OlangResult<()> {
    let val_ty = MlirType::Oml(OmlType::Value);
    let adt_v = state.op_oml(fb, operands, 0);
    let is_imm = fb.oml().is_immediate(adt_v);
    let (imm_blk, _) = fb.create_block(&[]);
    let (blk_blk, _) = fb.create_block(&[]);
    let (exn_blk, _) = fb.create_block(&[]);
    let (std_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[val_ty]);
    fb.cf_cond_br(is_imm, imm_blk, &[], blk_blk, &[]);
    fb.switch_to_block(imm_blk)?;
    fb.cf_br(join_blk, &[adt_v]);
    fb.switch_to_block(blk_blk)?;
    let htag = emit_header_tag(fb, adt_v);
    let exn_c = fb.arith_const_i64(EXN_PACKET_TAG);
    let is_exn = emit_i64_eq(fb, htag, exn_c);
    fb.cf_cond_br(is_exn, exn_blk, &[], std_blk, &[]);
    fb.switch_to_block(exn_blk)?;
    let wo = emit_header_wosize(fb, adt_v);
    let c2 = fb.arith_const_i64(2);
    let h_idx = emit_llvm_i64_binop(fb, LlvmIntBinOp::Sub, wo, c2);
    let h_val = fb.oml().load_field(adt_v, h_idx);
    fb.cf_br(join_blk, &[h_val]);
    fb.switch_to_block(std_blk)?;
    let blk_bias = fb.arith_const_i64(4096);
    let biased = emit_llvm_i64_binop(fb, LlvmIntBinOp::Add, htag, blk_bias);
    let ttag = fb.oml().tag_int(biased);
    fb.cf_br(join_blk, &[ttag]);
    fb.switch_to_block(join_blk)?;
    state.bind_res(results, join_args.first().copied().unwrap_or(adt_v));
    Ok(())
}

/// Lowers tuple, record, ADT, polymorphic variant, and array `hloml` operations into `fb`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op_name` - Operation name string.
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
/// * `attrs` - Operation attribute slice.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
fn lower_aggregate_generic_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let domain = state.domain;
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "hloml.construct_tuple"
        | "hloml.construct_record"
        | "hloml.construct_iarray"
        | "hloml.pack_module" => {
            let mut fields = Vec::with_capacity(operands.len());
            for &o in operands {
                fields.push(state.get_oml_val(fb, o));
            }
            let tag0 = fb.arith_const_i64(0);
            let blk = emit_alloc_and_init_block(fb, domain, tag0, &fields);
            bind1(state, blk);
        }
        "hloml.stack_construct_tuple" => {
            let mut fields = Vec::with_capacity(operands.len());
            for &o in operands {
                fields.push(state.get_oml_val(fb, o));
            }
            let tag0 = fb.arith_const_i64(0);
            let blk = emit_stack_alloc_and_init_block(fb, tag0, &fields);
            bind1(state, blk);
        }
        "hloml.make_exn" => {
            let mut fields = Vec::with_capacity(operands.len());
            for &o in operands {
                fields.push(state.get_oml_val(fb, o));
            }
            let exn_name = match find_attr(attrs, "exn") {
                Some(MlirAttr::Str(s)) => s.clone(),
                _ => String::from("Exn"),
            };
            let explicit_tag = if matches!(
                find_attr(attrs, "dynamic_tag"),
                Some(MlirAttr::Flag(AttrFlag::Enabled))
            ) {
                fields.pop()
            } else {
                None
            };
            let blk = emit_exn_or_eff_packet_ext(state, fb, &exn_name, &fields, explicit_tag);
            bind1(state, blk);
        }
        "hloml.record_with_update" => {
            lower_record_with_update(state, fb, operands, results, attrs)?;
        }
        "hloml.construct_adt" | "hloml.stack_construct_adt" => {
            let tag_op = state.op_oml(fb, operands, 0);
            let payload_ops = operands.get(1..).unwrap_or_default();
            if payload_ops.is_empty() {
                bind1(state, tag_op);
            } else {
                let mut fields = Vec::with_capacity(payload_ops.len());
                for &o in payload_ops {
                    fields.push(state.get_oml_val(fb, o));
                }
                let raw_tag = fb.oml().untag_int(tag_op);
                let blk = if op_name == "hloml.stack_construct_adt" {
                    emit_stack_alloc_and_init_block(fb, raw_tag, &fields)
                } else {
                    emit_alloc_and_init_block(fb, domain, raw_tag, &fields)
                };
                bind1(state, blk);
            }
        }
        "hloml.read_tag" => {
            emit_read_tag_op(state, fb, operands, results)?;
        }
        "hloml.project_field" | "hloml.unpack_module" => {
            let agg = state.op_oml(fb, operands, 0);
            let idx_t = state.op_oml(fb, operands, 1);
            let idx = fb.oml().untag_int(idx_t);
            let loaded = fb.oml().load_field(agg, idx);
            state.bind_res_typed(fb, results, loaded);
        }
        "hloml.mutate_field" => {
            let agg = state.op_oml(fb, operands, 0);
            let idx_t = state.op_oml(fb, operands, 1);
            let val = state.op_oml(fb, operands, 2);
            let idx = fb.oml().untag_int(idx_t);
            if operands
                .get(2)
                .is_some_and(|op| is_provably_immediate_hloml_ty(op.ty))
            {
                fb.oml().store_init(agg, idx, val);
            } else {
                fb.oml().caml_modify(domain, agg, idx, val);
            }
            bind1(state, emit_val_unit(fb));
        }
        _ => lower_polyvar_and_array_op(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Allocates and initializes a flat `Double_array_tag` (`254`) block for `hloml.construct_float_array`.
///
/// # Arguments
/// * `state` - Enclosing [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - Domain state [`SsaVal`].
/// * `operands` - Float element [`SsaVal`] slice.
///
/// # Returns
/// Initialized flat float array [`SsaVal`].
fn emit_construct_float_array(
    state: &FnLowerState,
    fb: &mut FunctionBuilder,
    domain: SsaVal,
    operands: &[SsaVal],
) -> SsaVal {
    let count_v = fb.arith_const_i64(i64::try_from(operands.len()).unwrap_or(0));
    let farr = fb.oml().alloc_double_array(domain, count_v);
    for (i, &op_s) in operands.iter().enumerate() {
        let idx_v = fb.arith_const_i64(i64::try_from(i).unwrap_or(0));
        let uf = state.get_f64_val(fb, op_s);
        fb.oml()
            .float_array_set(farr, idx_v, uf, BoundsCheckMode::ProvablyInBounds);
    }
    farr
}

/// Lowers static `hloml.float_array_*` and `hloml.construct_float_array` operations into `fb`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op_name` - Operation name string.
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
/// * `attrs` - Operation attribute slice.
///
/// # Returns
/// `true` if `op_name` was handled as a static float-array operation.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
fn lower_static_float_array_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<bool> {
    let domain = state.domain;
    match op_name {
        "hloml.construct_float_array" => {
            let farr = emit_construct_float_array(state, fb, domain, operands);
            state.bind_res(results, farr);
        }
        "hloml.float_array_alloc" => {
            let count_t = state.op_oml(fb, operands, 0);
            let count_i64 = fb.oml().untag_int(count_t);
            let init_f = state.op_f64(fb, operands, 1);
            let farr = emit_float_array_alloc_loop(fb, domain, count_i64, init_f)?;
            state.bind_res(results, farr);
        }
        "hloml.float_array_len" | "hloml.array_len" => {
            let seq = state.op_oml(fb, operands, 0);
            let wo = emit_header_wosize(fb, seq);
            state.bind_res(results, fb.oml().tag_int(wo));
        }
        "hloml.float_array_get" => {
            let bounds_mode = parse_bounds_mode_attr(attrs);
            let arr = state.op_oml(fb, operands, 0);
            let idx_t = state.op_oml(fb, operands, 1);
            let idx = fb.oml().untag_int(idx_t);
            let got_f = fb.oml().float_array_get(arr, idx, bounds_mode);
            state.bind_float_res(fb, results, got_f);
        }
        "hloml.float_array_set" => {
            let bounds_mode = parse_bounds_mode_attr(attrs);
            let arr = state.op_oml(fb, operands, 0);
            let idx_t = state.op_oml(fb, operands, 1);
            let idx = fb.oml().untag_int(idx_t);
            let val_f = state.op_f64(fb, operands, 2);
            fb.oml().float_array_set(arr, idx, val_f, bounds_mode);
            state.bind_res(results, emit_val_unit(fb));
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Lowers polymorphic variants and uniform/flat-float arrays into `fb`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op_name` - Operation name string.
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
/// * `attrs` - Operation attribute slice.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
fn lower_polyvar_and_array_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    if lower_static_float_array_op(state, fb, op_name, operands, results, attrs)? {
        return Ok(());
    }
    let val_ty = MlirType::Oml(OmlType::Value);
    let domain = state.domain;
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "hloml.poly_var_make" => {
            let hash_v = if let Some(&h_op) = operands.first() {
                state.get_oml_val(fb, h_op)
            } else {
                let tag_name = match find_attr(attrs, "tag_name") {
                    Some(MlirAttr::Str(s)) => s.as_str(),
                    _ => "Tag",
                };
                let hc = fb.arith_const_i64(compute_tag_hash_i64(tag_name));
                fb.oml().tag_int(hc)
            };
            if let Some(&payload_src) = operands.get(1) {
                let payload_v = state.get_oml_val(fb, payload_src);
                let tag0 = fb.arith_const_i64(0);
                let blk = emit_alloc_and_init_block(fb, domain, tag0, &[hash_v, payload_v]);
                bind1(state, blk);
            } else {
                bind1(state, hash_v);
            }
        }
        "hloml.poly_var_hash" => {
            let pv = state.op_oml(fb, operands, 0);
            let is_imm = fb.oml().is_immediate(pv);
            let (imm_blk, _) = fb.create_block(&[]);
            let (blk_blk, _) = fb.create_block(&[]);
            let (join_blk, join_args) = fb.create_block(&[val_ty]);
            fb.cf_cond_br(is_imm, imm_blk, &[], blk_blk, &[]);
            fb.switch_to_block(imm_blk)?;
            fb.cf_br(join_blk, &[pv]);
            fb.switch_to_block(blk_blk)?;
            let c0 = fb.arith_const_i64(0);
            let h = fb.oml().load_field(pv, c0);
            fb.cf_br(join_blk, &[h]);
            fb.switch_to_block(join_blk)?;
            bind1(state, join_args.first().copied().unwrap_or(pv));
        }
        "hloml.construct_array" => {
            let mut elems = Vec::with_capacity(operands.len());
            for &o in operands {
                elems.push(state.get_oml_val(fb, o));
            }
            let arr = emit_dynamic_construct_array(fb, domain, &elems)?;
            bind1(state, arr);
        }
        "hloml.array_get" => {
            let is_static_float_arr =
                operands.first().map(|v| v.ty) == Some(MlirType::Hloml(HlomlType::FloatArray));
            let seq = state.op_oml(fb, operands, 0);
            let idx_t = state.op_oml(fb, operands, 1);
            if is_static_float_arr {
                let idx = fb.oml().untag_int(idx_t);
                let got_f = fb.oml().float_array_get(seq, idx, BoundsCheckMode::Checked);
                state.bind_float_res(fb, results, got_f);
            } else {
                let res_ty = results.first().map(|r| r.ty);
                let got = emit_array_get(state, fb, domain, seq, idx_t, res_ty)?;
                bind1(state, got);
            }
        }
        "hloml.array_set" => {
            let is_static_float_arr =
                operands.first().map(|v| v.ty) == Some(MlirType::Hloml(HlomlType::FloatArray));
            let seq = state.op_oml(fb, operands, 0);
            let idx_t = state.op_oml(fb, operands, 1);
            if is_static_float_arr {
                let idx = fb.oml().untag_int(idx_t);
                let val_f = state.op_f64(fb, operands, 2);
                fb.oml()
                    .float_array_set(seq, idx, val_f, BoundsCheckMode::Checked);
                bind1(state, emit_val_unit(fb));
            } else {
                let elem_ty = operands.get(2).map(|v| v.ty);
                let val = state.op_oml(fb, operands, 2);
                let unit_v = emit_array_set(state, fb, domain, seq, (idx_t, val), elem_ty)?;
                bind1(state, unit_v);
            }
        }
        _ => lower_advanced_generic_op(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Lowers `hloml.record_with_update` by cloning fields of the base record and overriding updated slots.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `operands` - `[base, update0, ...]` (with `slots` attribute) or `[base, idx0, val0, ...]`.
/// * `results` - Single `!hloml.record` result slice.
/// * `attrs` - Operation attribute slice.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
fn lower_record_with_update(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let base = state.op_oml(fb, operands, 0);
    let wo = emit_header_wosize(fb, base);
    let tag = emit_header_tag(fb, base);
    let hdr = fb.oml().make_header(wo, tag);
    let copy_blk = fb.oml().alloc_small(state.domain, hdr);
    emit_copy_block_fields(fb, base, copy_blk, wo)?;

    let rest = operands.get(1..).unwrap_or_default();
    if let Some(MlirAttr::DenseI64Array(slots)) = find_attr(attrs, "slots") {
        for (&slot_idx, &val_s) in slots.iter().zip(rest.iter()) {
            let v = state.get_oml_val(fb, val_s);
            let raw_i = fb.arith_const_i64(slot_idx);
            fb.oml().store_init(copy_blk, raw_i, v);
        }
    } else {
        let mut i = 0;
        while let (Some(&idx_s), Some(&val_s)) = (rest.get(i), rest.get(i.saturating_add(1))) {
            let v = state.get_oml_val(fb, val_s);
            let raw_i = if let Some(&k) = state.const_hloml_int.get(&idx_s.id) {
                fb.arith_const_i64(k)
            } else {
                let idx_t = state.get_oml_val(fb, idx_s);
                fb.oml().untag_int(idx_t)
            };
            fb.oml().store_init(copy_blk, raw_i, v);
            i = i.saturating_add(2);
        }
    }

    state.bind_res(results, copy_blk);
    Ok(())
}

/// Emits an `Infix_tag`-interleaved mutual closure block for `hloml.make_rec_closures`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `operands` - Captured environment [`SsaVal`]s.
/// * `results` - Peer closure result [`SsaVal`]s.
/// * `attrs` - Operation attributes (`callees`).
fn emit_make_rec_closures_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) {
    let domain = state.domain;
    let joined = match find_attr(attrs, "callees") {
        Some(MlirAttr::Str(s)) => s.as_str(),
        _ => "olang_rec_closure",
    };
    let syms: Vec<&str> = joined.split(',').filter(|s| !s.is_empty()).collect();
    let first_sym = syms.first().copied().unwrap_or("olang_rec_closure");
    let mut env = Vec::with_capacity(operands.len());
    for &o in operands {
        env.push(state.get_oml_val(fb, o));
    }
    let num_fns = results.len().max(1);
    let env_prefix_len = env.len().saturating_add(num_fns);
    let env_start = num_fns.saturating_mul(3).saturating_sub(1);
    let infix_extra = num_fns.saturating_sub(1).saturating_mul(3);
    let unit_val = emit_val_unit(fb);
    let mut tail_words = vec![unit_val; infix_extra];
    tail_words.extend_from_slice(&env);
    tail_words.resize(infix_extra.saturating_add(env_prefix_len), unit_val);
    let wosize_words = i64::try_from(env_start.saturating_add(env_prefix_len)).unwrap_or(3);
    let wosize = fb.arith_const_i64(wosize_words);
    let cl_tag = fb.arith_const_i64(i64::from(BlockTag::Closure.to_byte()));
    let hdr = fb.oml().make_header(wosize, cl_tag);

    let first_arity = state
        .fn_hloml_arities
        .get(first_sym)
        .copied()
        .map_or(1, |cnt| cnt.saturating_sub(env_prefix_len).max(1));
    let env_start_i64 = i64::try_from(env_start).unwrap_or(2);
    let packed_info0 = (env_start_i64 << 32) | i64::try_from(first_arity).unwrap_or(1);
    let code_ptr0 = emit_symbol_c_ptr(fb, first_sym);
    let info0_v = fb.arith_const_i64(packed_info0);
    let root_cl = fb
        .oml()
        .alloc_closure(domain, hdr, code_ptr0, info0_v, &tail_words);

    let val_ty = MlirType::Oml(OmlType::Value);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let root_i64 = cast_type(fb, root_cl, i64_ty);
    let mut peer_cls = Vec::with_capacity(num_fns);
    peer_cls.push(root_cl);
    for idx in 1..num_fns {
        let sym_i = syms.get(idx).copied().unwrap_or(first_sym);
        let peer_arity = state
            .fn_hloml_arities
            .get(sym_i)
            .copied()
            .map_or(1, |cnt| cnt.saturating_sub(env_prefix_len).max(1));
        let off_words = i64::try_from(idx.saturating_mul(3)).unwrap_or(3);
        let infix_hdr_raw = (off_words << 10) | i64::from(BlockTag::Infix.to_byte());
        let infix_hdr_c = fb.arith_const_i64(infix_hdr_raw);
        let infix_hdr_v = cast_type(fb, infix_hdr_c, val_ty);
        let hdr_slot = fb.arith_const_i64(off_words.saturating_sub(1));
        fb.oml().store_init(root_cl, hdr_slot, infix_hdr_v);

        let code_ptr_i = emit_symbol_c_ptr(fb, sym_i);
        let code_val = cast_type(fb, code_ptr_i, val_ty);
        let code_slot = fb.arith_const_i64(off_words);
        fb.oml().store_init(root_cl, code_slot, code_val);

        let packed_info_i = (env_start_i64 << 32) | i64::try_from(peer_arity).unwrap_or(1);
        let packed_info_c = fb.arith_const_i64(packed_info_i);
        let info_val = fb.oml().tag_int(packed_info_c);
        let info_slot = fb.arith_const_i64(off_words.saturating_add(1));
        fb.oml().store_init(root_cl, info_slot, info_val);

        let byte_off = fb.arith_const_i64(off_words.saturating_mul(8));
        let infix_i64 = fb.emit_op1("llvm.add", &[root_i64, byte_off], Vec::new(), i64_ty);
        peer_cls.push(cast_type(fb, infix_i64, val_ty));
    }
    let peer_base_slot = env_start.saturating_add(operands.len());
    for (p_idx, &peer_cl) in peer_cls.iter().enumerate() {
        let slot_v =
            fb.arith_const_i64(i64::try_from(peer_base_slot.saturating_add(p_idx)).unwrap_or(2));
        fb.oml().caml_modify(domain, root_cl, slot_v, peer_cl);
    }
    for (res_s, &cl_i) in results.iter().zip(peer_cls.iter()) {
        state.val_map.insert(res_s.id, cl_i);
    }
}

/// Lowers closure, effect/fiber, domain, atomic, lazy, and object `hloml` operations.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op_name` - Operation name string.
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
/// * `attrs` - Operation attribute slice.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
fn lower_advanced_generic_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let domain = state.domain;
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "hloml.make_closure" => {
            let callee = match find_attr(attrs, "callee") {
                Some(MlirAttr::SymRef(s)) => s.as_str(),
                _ => "olang_anon_closure",
            };
            let arity = match find_attr(attrs, "arity") {
                Some(MlirAttr::I64(n)) => *n,
                _ => 1,
            };
            let mut env = Vec::with_capacity(operands.len());
            for &o in operands {
                env.push(state.get_oml_val(fb, o));
            }
            let wosize =
                fb.arith_const_i64(i64::try_from(env.len()).unwrap_or(0).saturating_add(2));
            let cl_tag = fb.arith_const_i64(i64::from(BlockTag::Closure.to_byte()));
            let hdr = fb.oml().make_header(wosize, cl_tag);
            let code_ptr = emit_symbol_c_ptr(fb, callee);
            let arity_v = fb.arith_const_i64(arity);
            let cl = fb.oml().alloc_closure(domain, hdr, code_ptr, arity_v, &env);
            bind1(state, cl);
        }
        "hloml.make_rec_closures" => {
            emit_make_rec_closures_op(state, fb, operands, results, attrs);
        }
        "hloml.apply" => {
            let cl = state.op_oml(fb, operands, 0);
            let mut args = Vec::new();
            for &o in operands.get(1..).unwrap_or_default() {
                args.push(state.get_oml_val(fb, o));
            }
            let app = fb.oml().apply_closure(domain, cl, &args);
            state.bind_res_typed(fb, results, app);
        }
        "hloml.direct_call" => {
            let callee = match find_attr(attrs, "callee") {
                Some(MlirAttr::SymRef(s)) => s.as_str(),
                _ => "olang_direct_callee",
            };
            let mut args = Vec::with_capacity(operands.len());
            for &o in operands {
                args.push(state.get_oml_val(fb, o));
            }
            let call_res = fb.oml().direct_call(domain, callee, &args);
            state.bind_res_typed(fb, results, call_res);
        }
        "hloml.apply_functor" => {
            let f_mod = state.op_oml(fb, operands, 0);
            let zero = fb.arith_const_i64(0);
            let f_cl = fb.oml().load_field(f_mod, zero);
            let mut args = Vec::new();
            for &o in operands.get(1..).unwrap_or_default() {
                args.push(state.get_oml_val(fb, o));
            }
            let app = fb.oml().apply_closure(domain, f_cl, &args);
            state.bind_res_typed(fb, results, app);
        }
        "hloml.make_lazy" => {
            let thunk = state.op_oml(fb, operands, 0);
            let c_fn = emit_symbol_c_ptr(fb, "olang_rt_make_lazy");
            let blk = fb.emit_op1(
                "oml.c_call_gc",
                &[domain, c_fn, thunk],
                Vec::new(),
                MlirType::Oml(OmlType::Value),
            );
            bind1(state, blk);
        }
        "hloml.force_lazy" => {
            let lz = state.op_oml(fb, operands, 0);
            let forced = emit_force_lazy(fb, domain, lz);
            state.bind_res_typed(fb, results, forced);
        }
        _ => lower_object_generic_op(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Lowers object allocation, cached `CamlinternalOO` method lookup/send, and object cloning.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op_name` - Operation name string.
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
/// * `attrs` - Operation attribute slice.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
fn lower_object_generic_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let domain = state.domain;
    let val_ty = MlirType::Oml(OmlType::Value);
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "hloml.make_object" => {
            let mut slots = Vec::with_capacity(operands.len().max(2));
            for &o in operands {
                slots.push(state.get_oml_val(fb, o));
            }
            while slots.len() < 2 {
                slots.push(emit_val_unit(fb));
            }
            let obj_tag = fb.arith_const_i64(i64::from(BlockTag::Object.to_byte()));
            let obj = emit_alloc_and_init_block(fb, domain, obj_tag, &slots);
            let c1 = fb.arith_const_i64(1);
            let oid = emit_fresh_runtime_id_tagged(fb);
            fb.oml().store_init(obj, c1, oid);
            bind1(state, obj);
        }
        "hloml.method_lookup" => {
            let recv = state.op_oml(fb, operands, 0);
            let tag_t = state.op_oml(fb, operands, 1);
            let tag_hash = fb.oml().untag_int(tag_t);
            let cache_slot = fb.arith_const_i64(state.inline_slot_counter);
            state.inline_slot_counter = state.inline_slot_counter.saturating_add(1);
            let mfn = fb.emit_op1(
                "oml.lookup_method_cached",
                &[recv, tag_hash, cache_slot],
                Vec::new(),
                val_ty,
            );
            bind1(state, mfn);
        }
        "hloml.send_method" => {
            let recv = state.op_oml(fb, operands, 0);
            let tag_t = state.op_oml(fb, operands, 1);
            let tag_hash = fb.oml().untag_int(tag_t);
            let cache_slot = fb.arith_const_i64(state.inline_slot_counter);
            state.inline_slot_counter = state.inline_slot_counter.saturating_add(1);
            let mfn = fb.emit_op1(
                "oml.lookup_method_cached",
                &[recv, tag_hash, cache_slot],
                Vec::new(),
                val_ty,
            );
            let mut call_args = vec![recv];
            for &extra in operands.get(2..).unwrap_or_default() {
                call_args.push(state.get_oml_val(fb, extra));
            }
            let res_v = fb.oml().apply_closure(domain, mfn, &call_args);
            state.bind_res_typed(fb, results, res_v);
        }
        "hloml.clone_object" => {
            let src_obj = state.op_oml(fb, operands, 0);
            let wo = emit_header_wosize(fb, src_obj);
            let obj_tag = fb.arith_const_i64(i64::from(BlockTag::Object.to_byte()));
            let hdr = fb.oml().make_header(wo, obj_tag);
            let cloned = fb.oml().alloc_small(domain, hdr);
            emit_copy_block_fields(fb, src_obj, cloned, wo)?;
            let c1 = fb.arith_const_i64(1);
            let oid = emit_fresh_runtime_id_tagged(fb);
            fb.oml().store_init(cloned, c1, oid);
            bind1(state, cloned);
        }
        _ => lower_effect_generic_op(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Lowers deep and shallow OCaml 5 algebraic effect operations into `oml` fiber operations.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op_name` - Operation name string.
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
/// * `attrs` - Operation attribute slice.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
fn lower_effect_generic_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let domain = state.domain;
    let val_ty = MlirType::Oml(OmlType::Value);
    let fib_ty = MlirType::Oml(OmlType::Fiber);
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "hloml.effect_new" => {
            let mut payload = Vec::with_capacity(operands.len());
            for &o in operands {
                payload.push(state.get_oml_val(fb, o));
            }
            let eff_name = match find_attr(attrs, "effect") {
                Some(MlirAttr::Str(s)) => s.clone(),
                _ => String::from("Effect"),
            };
            let eff = emit_exn_or_eff_packet(state, fb, &eff_name, &payload);
            bind1(state, eff);
        }
        "hloml.perform" => {
            let eff = state.op_oml(fb, operands, 0);
            let resumed = fb.emit_op1("oml.perform_switch", &[domain, eff], Vec::new(), val_ty);
            state.bind_res_typed(fb, results, resumed);
        }
        "hloml.match_with_deep" => {
            let body = state.op_oml(fb, operands, 0);
            let arg = state.op_oml(fb, operands, 1);
            let retc = state.op_oml(fb, operands, 2);
            let exnc = state.op_oml(fb, operands, 3);
            let effc = state.op_oml(fb, operands, 4);
            let fib = fb.emit_op1("oml.alloc_fiber", &[retc, exnc, effc], Vec::new(), fib_ty);
            let out = fb.emit_op1("oml.runstack", &[fib, body, arg], Vec::new(), val_ty);
            state.bind_res_typed(fb, results, out);
        }
        "hloml.fiber_shallow" => {
            let body = state.op_oml(fb, operands, 0);
            let u = emit_val_unit(fb);
            let fib = fb.emit_op1("oml.alloc_fiber", &[u, u, body], Vec::new(), fib_ty);
            bind1(state, fib);
        }
        "hloml.continue_deep" => {
            let fib = state.op_fiber(fb, operands, 0);
            let arg = state.op_oml(fb, operands, 1);
            let id_sentinel = emit_val_unit(fb);
            let out = fb.emit_op1(
                "oml.resume_fiber",
                &[fib, id_sentinel, arg],
                Vec::new(),
                val_ty,
            );
            state.bind_res_typed(fb, results, out);
        }
        "hloml.discontinue_deep" => {
            let fib = state.op_fiber(fb, operands, 0);
            let exn = state.op_oml(fb, operands, 1);
            let out = fb.emit_op1("oml.discontinue_fiber", &[fib, exn], Vec::new(), val_ty);
            state.bind_res_typed(fb, results, out);
        }
        "hloml.continue_with_shallow" => {
            let fib = state.op_fiber(fb, operands, 0);
            let arg = state.op_oml(fb, operands, 1);
            let effc = state.op_oml(fb, operands, 4);
            let out = fb.emit_op1("oml.resume_fiber", &[fib, effc, arg], Vec::new(), val_ty);
            state.bind_res_typed(fb, results, out);
        }
        "hloml.reperform" => {
            let fib = state.op_fiber(fb, operands, 0);
            let eff = state.op_oml(fb, operands, 1);
            let out = fb.emit_op1("oml.reperform_unhandled", &[fib, eff], Vec::new(), val_ty);
            bind1(state, out);
        }
        _ => lower_atomics_domains_exn_and_ffi(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Emits `@olang_rt_force_lazy(%lz)` via `oml.c_call_gc` for full `Forward_tag` / `Undefined` semantics.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - `!oml.domain_state`.
/// * `lz` - `!oml.value` lazy block or already-evaluated value.
///
/// # Returns
/// Forced `!oml.value`.
fn emit_force_lazy(fb: &mut FunctionBuilder, domain: SsaVal, lz: SsaVal) -> SsaVal {
    let val_ty = MlirType::Oml(OmlType::Value);
    let c_fn = emit_symbol_c_ptr(fb, "olang_rt_force_lazy");
    fb.emit_op1("oml.c_call_gc", &[domain, c_fn, lz], Vec::new(), val_ty)
}

/// Promotes `val` to `MajorHeap` before publishing it into a shared `Atomic` cell or `[@atomic]` field.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - `!oml.domain_state`.
/// * `val` - `!oml.value` candidate to promote if young.
///
/// # Returns
/// Non-moving `!oml.value`.
fn emit_promote_shared_oml(fb: &mut FunctionBuilder, domain: SsaVal, val: SsaVal) -> SsaVal {
    let val_ty = MlirType::Oml(OmlType::Value);
    let c_fn = emit_symbol_c_ptr(fb, "olang_rt_promote_shared");
    fb.emit_op1("oml.c_call_gc", &[domain, c_fn, val], Vec::new(), val_ty)
}

/// Allocates a non-moving `MajorHeap` block via `oml.alloc_shr` and initializes `fields`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - `!oml.domain_state`.
/// * `tag_val` - `i64` structured block tag.
/// * `fields` - Payload `!oml.value` slice.
///
/// # Returns
/// Initialized `!oml.value` `MajorHeap` block.
fn emit_alloc_shr_block(
    fb: &mut FunctionBuilder,
    domain: SsaVal,
    tag_val: SsaVal,
    fields: &[SsaVal],
) -> SsaVal {
    let wosize_v = fb.arith_const_i64(i64::try_from(fields.len()).unwrap_or(0));
    let hdr = fb.oml().make_header(wosize_v, tag_val);
    let blk = fb.emit_op1(
        "oml.alloc_shr",
        &[domain, hdr],
        Vec::new(),
        MlirType::Oml(OmlType::Value),
    );
    for (idx, &f_val) in fields.iter().enumerate() {
        let idx_v = fb.arith_const_i64(i64::try_from(idx).unwrap_or(0));
        let ensured = ensure_oml_value(fb, f_val);
        fb.oml().store_init(blk, idx_v, ensured);
    }
    blk
}

/// Lowers `Atomic`, OCaml 5.4/5.5.2 `[@atomic]` interior fields, domains, DLS, exceptions, switches,
/// `box_val`/`unbox_val`, and `external` C FFI calls.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op_name` - Operation name string.
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
/// * `attrs` - Operation attribute slice.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
fn lower_atomics_domains_exn_and_ffi(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let domain = state.domain;
    let val_ty = MlirType::Oml(OmlType::Value);
    let i1_ty = MlirType::Builtin(BuiltinScalarType::I1);
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "hloml.atomic_make" => {
            let init_raw = state.op_oml(fb, operands, 0);
            let init = emit_promote_shared_oml(fb, domain, init_raw);
            let tag0 = fb.arith_const_i64(0);
            let cell = emit_alloc_shr_block(fb, domain, tag0, &[init]);
            bind1(state, cell);
        }
        "hloml.atomic_get" => {
            let cell = state.op_oml(fb, operands, 0);
            let loaded = fb.emit_op1("oml.atomic_load_acq", &[cell], Vec::new(), val_ty);
            bind1(state, loaded);
        }
        "hloml.atomic_set" => {
            let cell = state.op_oml(fb, operands, 0);
            let des_raw = state.op_oml(fb, operands, 1);
            let des = emit_promote_shared_oml(fb, domain, des_raw);
            fb.emit_op0("oml.atomic_store_rel", &[domain, cell, des], Vec::new());
            bind1(state, emit_val_unit(fb));
        }
        "hloml.atomic_exchange" => {
            let cell = state.op_oml(fb, operands, 0);
            let des_raw = state.op_oml(fb, operands, 1);
            let des = emit_promote_shared_oml(fb, domain, des_raw);
            let c0 = fb.arith_const_i64(0);
            let prev = fb.emit_op1(
                "oml.atomic_field_xchg_seqcst",
                &[domain, cell, c0, des],
                Vec::new(),
                val_ty,
            );
            bind1(state, prev);
        }
        "hloml.atomic_cas" => {
            let cell = state.op_oml(fb, operands, 0);
            let exp_raw = state.op_oml(fb, operands, 1);
            let des_raw = state.op_oml(fb, operands, 2);
            let exp = emit_promote_shared_oml(fb, domain, exp_raw);
            let des = emit_promote_shared_oml(fb, domain, des_raw);
            let ok = fb.emit_op1(
                "oml.atomic_cas_seqcst",
                &[domain, cell, exp, des],
                Vec::new(),
                i1_ty,
            );
            bind1(state, fb.oml().tag_int(ok));
        }
        "hloml.atomic_fetch_add" => {
            let cell = state.op_oml(fb, operands, 0);
            let delta = state.op_oml(fb, operands, 1);
            let prev = fb.emit_op1("oml.atomic_faa_seqcst", &[cell, delta], Vec::new(), val_ty);
            bind1(state, prev);
        }
        _ => lower_interior_atomic_loc_op(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Lowers OCaml 5.4 `[@atomic]` interior record field ops (enforcing OCaml 5.5.2 Bugfix #1).
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op_name` - Operation name string.
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
/// * `attrs` - Operation attribute slice.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
fn lower_interior_atomic_loc_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let domain = state.domain;
    let val_ty = MlirType::Oml(OmlType::Value);
    let i1_ty = MlirType::Builtin(BuiltinScalarType::I1);
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "hloml.atomic_field_loc" => {
            let rec_raw = state.op_oml(fb, operands, 0);
            let rec = emit_promote_shared_oml(fb, domain, rec_raw);
            let idx_t = state.op_oml(fb, operands, 1);
            let idx = fb.oml().untag_int(idx_t);
            let tag0 = fb.arith_const_i64(0);
            let loc_blk = emit_alloc_shr_block(fb, domain, tag0, &[rec, idx_t]);
            let _ = results.first().map(|r0| {
                state.atomic_locs.insert(r0.id, (rec, idx));
                state.val_map.insert(r0.id, loc_blk)
            });
        }
        "hloml.atomic_loc_get" => {
            let src_loc = operands
                .first()
                .copied()
                .unwrap_or(SsaVal { id: 0, ty: val_ty });
            let (rec, idx) = resolve_atomic_loc(state, fb, src_loc);
            let loaded = fb.oml().atomic_field_load_acq(rec, idx);
            bind1(state, loaded);
        }
        "hloml.atomic_loc_set" => {
            let src_loc = operands
                .first()
                .copied()
                .unwrap_or(SsaVal { id: 0, ty: val_ty });
            let des_raw = state.op_oml(fb, operands, 1);
            let des = emit_promote_shared_oml(fb, domain, des_raw);
            let (rec, idx) = resolve_atomic_loc(state, fb, src_loc);
            fb.oml().atomic_field_store_rel(domain, rec, idx, des);
            bind1(state, emit_val_unit(fb));
        }
        "hloml.atomic_loc_exchange" => {
            let src_loc = operands
                .first()
                .copied()
                .unwrap_or(SsaVal { id: 0, ty: val_ty });
            let des_raw = state.op_oml(fb, operands, 1);
            let des = emit_promote_shared_oml(fb, domain, des_raw);
            let (rec, idx) = resolve_atomic_loc(state, fb, src_loc);
            let prev = fb.emit_op1(
                "oml.atomic_field_xchg_seqcst",
                &[domain, rec, idx, des],
                Vec::new(),
                val_ty,
            );
            bind1(state, prev);
        }
        "hloml.atomic_loc_cas" => {
            let src_loc = operands
                .first()
                .copied()
                .unwrap_or(SsaVal { id: 0, ty: val_ty });
            let exp_raw = state.op_oml(fb, operands, 1);
            let des_raw = state.op_oml(fb, operands, 2);
            let exp = emit_promote_shared_oml(fb, domain, exp_raw);
            let des = emit_promote_shared_oml(fb, domain, des_raw);
            let (rec, idx) = resolve_atomic_loc(state, fb, src_loc);
            let ok = fb.emit_op1(
                "oml.atomic_field_cas_seqcst",
                &[domain, rec, idx, exp, des],
                Vec::new(),
                i1_ty,
            );
            bind1(state, fb.oml().tag_int(ok));
        }
        "hloml.atomic_loc_faa" => {
            let src_loc = operands
                .first()
                .copied()
                .unwrap_or(SsaVal { id: 0, ty: val_ty });
            let delta = state.op_oml(fb, operands, 1);
            let (rec, idx) = resolve_atomic_loc(state, fb, src_loc);
            let prev = fb.emit_op1(
                "oml.atomic_field_faa_seqcst",
                &[rec, idx, delta],
                Vec::new(),
                val_ty,
            );
            bind1(state, prev);
        }
        _ => lower_domains_exn_and_ffi(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Lowers domains, DLS, exceptions, switches, `box_val`/`unbox_val`, and `external` C FFI calls.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op_name` - Operation name string.
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
/// * `attrs` - Operation attribute slice.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
fn lower_domains_exn_and_ffi(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let domain = state.domain;
    let val_ty = MlirType::Oml(OmlType::Value);
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "hloml.domain_spawn" => {
            let cl = state.op_oml(fb, operands, 0);
            let c_fn = emit_symbol_c_ptr(fb, "olang_rt_domain_spawn");
            let handle = fb.emit_op1("oml.c_call_gc", &[domain, c_fn, cl], Vec::new(), val_ty);
            bind1(state, handle);
        }
        "hloml.domain_join" => {
            let dh = state.op_oml(fb, operands, 0);
            let c_fn = emit_symbol_c_ptr(fb, "olang_rt_domain_join");
            let res_v = fb.emit_op1("oml.c_call_gc", &[domain, c_fn, dh], Vec::new(), val_ty);
            state.bind_res_typed(fb, results, res_v);
        }
        "hloml.dls_get" => {
            let key = state.op_oml(fb, operands, 0);
            let c_fn = emit_symbol_c_ptr(fb, "olang_rt_dls_get");
            let v = fb.emit_op1("oml.c_call_gc", &[domain, c_fn, key], Vec::new(), val_ty);
            state.bind_res_typed(fb, results, v);
        }
        "hloml.dls_set" => {
            let key = state.op_oml(fb, operands, 0);
            let val = state.op_oml(fb, operands, 1);
            let c_fn = emit_symbol_c_ptr(fb, "olang_rt_dls_set");
            let _ = fb.emit_op1(
                "oml.c_call_gc",
                &[domain, c_fn, key, val],
                Vec::new(),
                val_ty,
            );
            bind1(state, emit_val_unit(fb));
        }
        "hloml.raise" => {
            let exn = state.op_oml(fb, operands, 0);
            let raised = fb.oml().raise_value(domain, exn);
            state.bind_res_typed(fb, results, raised);
        }
        "hloml.try_region" => {
            let body = state.op_oml(fb, operands, 0);
            let handler = state.op_oml(fb, operands, 1);
            fb.oml().frametable_anchor(&[body, handler]);
            let tok = fb.oml().push_exn_trap(domain);
            let c_fn = emit_symbol_c_ptr(fb, "olang_rt_try_region");
            let out = fb.emit_op1(
                "oml.c_call_gc",
                &[domain, c_fn, body, handler],
                Vec::new(),
                val_ty,
            );
            fb.oml().pop_exn_trap(domain, tok);
            state.bind_res_typed(fb, results, out);
        }
        "hloml.external_call" => {
            lower_external_call_op(state, fb, operands, results, attrs);
        }
        _ => lower_switch_and_passthrough_op(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Lowers `%wasm_*` inline scalar/value marshaling primitives emitted by `[@@wasm_export]` wrappers.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `prim` - Normalized `%wasm_*` primitive name.
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
///
/// # Returns
/// `true` if `prim` was handled as a `WebAssembly` FFI marshaling intrinsic.
fn try_lower_wasm_ffi_prim(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    prim: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
) -> bool {
    let val_ty = MlirType::Oml(OmlType::Value);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let i32_ty = MlirType::Builtin(BuiltinScalarType::I32);
    match prim {
        "%wasm_export_marker" => {
            let out = emit_val_unit(fb);
            state.bind_res_typed(fb, results, out);
            true
        }
        "%wasm_box_bool_i32" => {
            let raw_i32 = state.op_val(fb, operands, 0);
            let wide = fb.emit_op1("llvm.zext", &[raw_i32], Vec::new(), i64_ty);
            let z0 = fb.arith_const_i64(0);
            let flag_i1 = emit_llvm_icmp(fb, LlvmIcmpPred::Ne, wide, z0);
            let out = fb.oml().tag_int(flag_i1);
            state.bind_res_typed(fb, results, out);
            true
        }
        "%wasm_box_i32" => {
            let raw_i32 = state.op_val(fb, operands, 0);
            let sext_i64 = fb.emit_op1("llvm.sext", &[raw_i32], Vec::new(), i64_ty);
            let payload = cast_type(fb, sext_i64, val_ty);
            let sym_addr = emit_symbol_c_ptr(fb, "olang_custom_int32_ops");
            let ops_val = cast_type(fb, sym_addr, val_ty);
            let ctag = fb.arith_const_i64(i64::from(BlockTag::Custom.to_byte()));
            let blk = emit_alloc_and_init_block(fb, state.domain, ctag, &[ops_val, payload]);
            state.bind_res_typed(fb, results, blk);
            true
        }
        "%wasm_unbox_int63" => {
            let v = state.op_oml(fb, operands, 0);
            let raw = fb.oml().untag_int(v);
            state.bind_res(results, raw);
            true
        }
        "%wasm_unbox_f64" => {
            let fv = state.op_f64(fb, operands, 0);
            state.bind_res(results, fv);
            true
        }
        "%wasm_unbox_bool_i32" => {
            let v = state.op_oml(fb, operands, 0);
            let raw64 = fb.oml().untag_int(v);
            let c1 = fb.arith_const_i64(1);
            let bit64 = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, raw64, c1);
            let out = fb.emit_op1("llvm.trunc", &[bit64], Vec::new(), i32_ty);
            state.bind_res(results, out);
            true
        }
        "%wasm_unbox_i32" | "%wasm_unbox_i64" => {
            let v = state.op_oml(fb, operands, 0);
            let c1 = fb.arith_const_i64(1);
            let fld = fb.oml().load_field(v, c1);
            let w = cast_type(fb, fld, i64_ty);
            let out = if prim == "%wasm_unbox_i32" {
                fb.emit_op1("llvm.trunc", &[w], Vec::new(), i32_ty)
            } else {
                w
            };
            state.bind_res(results, out);
            true
        }
        "%wasm_unbox_raw_val" => {
            let v = state.op_oml(fb, operands, 0);
            let w = cast_type(fb, v, i64_ty);
            state.bind_res(results, w);
            true
        }
        "%wasm_box_raw_val" => {
            let raw_i64 = state.op_val(fb, operands, 0);
            let v = cast_type(fb, raw_i64, val_ty);
            state.bind_res_typed(fb, results, v);
            true
        }
        _ => false,
    }
}

/// Lowers `%identity`, `%obj_magic`, `%ignore`, `%obj_is_int`, `%floatofint`, `%intoffloat`, `%fresh_exn_id`, and `%wasm_*`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `prim` - Normalized primitive name.
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
///
/// # Returns
/// `true` if `prim` was handled inline.
fn try_lower_inline_builtin_prim(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    prim: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
) -> bool {
    if try_lower_wasm_ffi_prim(state, fb, prim, operands, results) {
        return true;
    }
    match prim {
        "%identity" | "%obj_magic" => {
            let v = state.op_oml(fb, operands, 0);
            state.bind_res_typed(fb, results, v);
            true
        }
        "%ignore" => {
            let _ = state.op_oml(fb, operands, 0);
            let out = emit_val_unit(fb);
            state.bind_res_typed(fb, results, out);
            true
        }
        "%obj_is_int" => {
            let v = state.op_oml(fb, operands, 0);
            let b = fb.oml().is_immediate(v);
            let out = fb.oml().tag_int(b);
            state.bind_res_typed(fb, results, out);
            true
        }
        "%floatofint" => {
            let op0 = state.op_oml(fb, operands, 0);
            let iv = fb.oml().untag_int(op0);
            let fv = fb.emit_op1(
                "llvm.sitofp",
                &[iv],
                Vec::new(),
                MlirType::Builtin(BuiltinScalarType::F64),
            );
            state.bind_float_res(fb, results, fv);
            true
        }
        "%intoffloat" => {
            let fv = state.op_f64(fb, operands, 0);
            let iv = fb.emit_op1(
                "llvm.fptosi",
                &[fv],
                Vec::new(),
                MlirType::Builtin(BuiltinScalarType::I64),
            );
            let tv = fb.oml().tag_int(iv);
            state.bind_res_typed(fb, results, tv);
            true
        }
        "%fresh_exn_id" => {
            let out = emit_fresh_runtime_id_tagged(fb);
            state.bind_res_typed(fb, results, out);
            true
        }
        _ => false,
    }
}

/// Extracts `[@@wasm_import]` passthrough attributes (`wasm_import_module`, `wasm_import_name`, `wasm_may_gc`)
/// from an `hloml.external_call` attribute list.
///
/// # Arguments
/// * `attrs` - Source `hloml.external_call` attribute slice.
/// * `is_noalloc` - Whether `[@@noalloc]` is attached to the external declaration.
///
/// # Returns
/// Pair `(forwarded_oml_attrs, has_wasm_import)`.
fn collect_wasm_import_call_attrs(
    attrs: &[(String, MlirAttr)],
    is_noalloc: bool,
) -> (Vec<(String, MlirAttr)>, bool) {
    let mut out = Vec::new();
    if let Some(MlirAttr::Str(m)) = find_attr(attrs, "wasm_import_module")
        && let Some(MlirAttr::Str(n)) = find_attr(attrs, "wasm_import_name")
    {
        out.push((String::from("wasm_import_module"), MlirAttr::Str(m.clone())));
        out.push((String::from("wasm_import_name"), MlirAttr::Str(n.clone())));
        if !is_noalloc {
            out.push((
                String::from("wasm_may_gc"),
                MlirAttr::Flag(AttrFlag::Enabled),
            ));
        }
        return (out, true);
    }
    (out, false)
}

/// Lowers `hloml.external_call` primitives (`%identity`, `%floatofint`, `@olang_rt_io_*`, C/Wasm FFI).
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
/// * `attrs` - Operation attribute slice.
fn lower_external_call_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) {
    let domain = state.domain;
    let val_ty = MlirType::Oml(OmlType::Value);
    let full_raw_prim = match find_attr(attrs, "primitive") {
        Some(MlirAttr::Str(s)) => s.clone(),
        _ => String::from("caml_c_primitive"),
    };
    let (raw_prim, inline_abi_sig) = match full_raw_prim.split_once("@@abi:") {
        Some((sym, sig)) => (sym.to_owned(), Some(sig.to_owned())),
        None => (full_raw_prim, None),
    };
    let prim = match raw_prim.as_str() {
        "%bytes_unsafe_get" => String::from("caml_bytes_unsafe_get"),
        "%bytes_unsafe_set" => String::from("caml_bytes_unsafe_set"),
        "%floatarray_length" => String::from("%array_length"),
        "%raise_with_backtrace" => String::from("%raise"),
        _ => raw_prim,
    };
    if try_lower_inline_builtin_prim(state, fb, &prim, operands, results) {
        return;
    }
    if let Some(boxed_out) = try_lower_boxed_word_prim(state, fb, &prim, operands) {
        state.bind_res_typed(fb, results, boxed_out);
        return;
    }
    if try_lower_direct_io_prim(state, fb, &prim, operands, results) {
        return;
    }
    if is_routed_stdlib_prim(&prim) {
        let p_str = emit_string_literal_global(state, fb, &prim);
        let c_ptr = emit_symbol_c_ptr(fb, "olang_rt_stdlib_prim");
        let mut args = Vec::with_capacity(operands.len().saturating_add(1));
        args.push(p_str);
        for &o in operands {
            args.push(state.get_oml_val(fb, o));
        }
        fb.oml().frametable_anchor(&args);
        let mut ops = Vec::with_capacity(args.len().saturating_add(2));
        ops.push(domain);
        ops.push(c_ptr);
        ops.extend_from_slice(&args);
        let out = fb.emit_op1("oml.c_call_gc", &ops, Vec::new(), val_ty);
        state.bind_res_typed(fb, results, out);
        return;
    }
    let is_noalloc = matches!(
        find_attr(attrs, "noalloc"),
        Some(MlirAttr::Flag(AttrFlag::Enabled))
    );
    let (wasm_attrs, has_wasm_import) = collect_wasm_import_call_attrs(attrs, is_noalloc);
    let c_ptr = emit_symbol_c_ptr(fb, &prim);
    let abi_opt = inline_abi_sig
        .as_deref()
        .or_else(|| match find_attr(attrs, "abi_sig") {
            Some(MlirAttr::Str(s)) => Some(s.as_str()),
            _ => None,
        });
    if let Some(abi_sig) = abi_opt {
        lower_unboxed_c_call(
            state,
            fb,
            c_ptr,
            operands,
            results,
            abi_sig,
            (wasm_attrs, has_wasm_import, is_noalloc),
        );
        return;
    }
    if is_noalloc || has_wasm_import {
        let mut ops = Vec::with_capacity(operands.len().saturating_add(1));
        ops.push(c_ptr);
        let mut anchored = Vec::new();
        for &o in operands {
            let v = state.get_oml_val(fb, o);
            if has_wasm_import && !is_noalloc {
                anchored.push(v);
            }
            ops.push(v);
        }
        if !anchored.is_empty() {
            fb.oml().frametable_anchor(&anchored);
        }
        let res_ty = results.first().map_or(val_ty, |r| lower_type_to_oml(r.ty));
        let out = fb.emit_op1("oml.c_call_noalloc", &ops, wasm_attrs, res_ty);
        state.bind_res(results, out);
    } else {
        let mut args = Vec::with_capacity(operands.len());
        for &o in operands {
            args.push(state.get_oml_val(fb, o));
        }
        if !args.is_empty() {
            fb.oml().frametable_anchor(&args);
        }
        let mut ops = Vec::with_capacity(args.len().saturating_add(2));
        ops.push(domain);
        ops.push(c_ptr);
        ops.extend_from_slice(&args);
        let out = fb.emit_op1("oml.c_call_gc", &ops, Vec::new(), val_ty);
        state.bind_res_typed(fb, results, out);
    }
}

/// Unboxes `operands` according to `arg_specs` for [`lower_unboxed_c_call`].
///
/// # Arguments
/// * `state` - Active [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `c_ptr` - Callee symbol pointer [`SsaVal`].
/// * `operands` - Source `hloml` operand slice.
/// * `arg_specs` - Parsed per-parameter ABI tags.
/// * `anchor_vals` - Whether to anchor `!oml.value` arguments across a GC-capable `[@@wasm_import]`.
///
/// # Returns
/// Lowered `oml.c_call_noalloc` operand vector starting with `c_ptr`.
fn unbox_c_call_operands(
    state: &FnLowerState,
    fb: &mut FunctionBuilder,
    c_ptr: SsaVal,
    operands: &[SsaVal],
    arg_specs: &[&str],
    anchor_vals: AttrFlag,
) -> Vec<SsaVal> {
    let val_ty = MlirType::Oml(OmlType::Value);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let i32_ty = MlirType::Builtin(BuiltinScalarType::I32);
    let mut ops = Vec::with_capacity(operands.len().saturating_add(1));
    let mut anchored = Vec::new();
    ops.push(c_ptr);
    for (idx, _o) in operands.iter().enumerate() {
        let spec = arg_specs.get(idx).copied().unwrap_or("val");
        let v = state.op_oml(fb, operands, idx);
        let lowered = match spec {
            "f64" => emit_unbox_float(fb, v),
            "i32" => {
                let c1 = fb.arith_const_i64(1);
                let lf = fb.oml().load_field(v, c1);
                let w = cast_type(fb, lf, i64_ty);
                fb.emit_op1("llvm.trunc", &[w], Vec::new(), i32_ty)
            }
            "i64" | "nat" => {
                let c1 = fb.arith_const_i64(1);
                let lf = fb.oml().load_field(v, c1);
                cast_type(fb, lf, i64_ty)
            }
            "bool_i32" => {
                let raw = fb.oml().untag_int(v);
                let c1 = fb.arith_const_i64(1);
                let bit = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, raw, c1);
                fb.emit_op1("llvm.trunc", &[bit], Vec::new(), i32_ty)
            }
            "untagged" => fb.oml().untag_int(v),
            _ => {
                let cv = cast_type(fb, v, val_ty);
                if anchor_vals == AttrFlag::Enabled {
                    anchored.push(cv);
                }
                cv
            }
        };
        ops.push(lowered);
    }
    if !anchored.is_empty() {
        fb.oml().frametable_anchor(&anchored);
    }
    ops
}

/// Packs heterogeneous variadic `oml.c_call_noalloc` arguments into uniform `i64` SSA values
/// (recording `c_arg_tys = "..."`) so `oml`'s `variadic %any` IRDL verifier constraint holds.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `ops` - Mutable `oml.c_call_noalloc` operand vector (`[c_ptr, arg0, ...]`).
/// * `call_attrs` - Mutable attribute vector receiving `c_arg_tys` when heterogeneous.
fn homogenize_c_call_noalloc_operands(
    fb: &mut FunctionBuilder,
    ops: &mut [SsaVal],
    call_attrs: &mut Vec<(String, MlirAttr)>,
) {
    let c_args = ops.get(1..).unwrap_or_default();
    let is_heterogeneous = c_args
        .first()
        .is_some_and(|first| c_args.iter().any(|v| v.ty != first.ty));
    if !is_heterogeneous {
        return;
    }
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let mut tags = Vec::with_capacity(c_args.len());
    for slot in ops.iter_mut().skip(1) {
        let cur = *slot;
        let (tag, packed) = match cur.ty {
            MlirType::Builtin(BuiltinScalarType::F64) => (
                "f64",
                fb.emit_op1("llvm.bitcast", &[cur], Vec::new(), i64_ty),
            ),
            MlirType::Builtin(BuiltinScalarType::I32) => {
                ("i32", fb.emit_op1("llvm.zext", &[cur], Vec::new(), i64_ty))
            }
            MlirType::Builtin(BuiltinScalarType::I64) => ("i64", cur),
            MlirType::Hloml(_) | MlirType::Oml(_) | MlirType::Builtin(_) => {
                ("i64", cast_type(fb, cur, i64_ty))
            }
        };
        tags.push(tag);
        *slot = packed;
    }
    call_attrs.push((String::from("c_arg_tys"), MlirAttr::Str(tags.join(","))));
}

/// Lowers an `[@unboxed]` / `[@untagged]` / `[@@wasm_import]` FFI call carrying `abi_sig = "a0,a1,...->ret"`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `c_ptr` - Target C/Wasm symbol pointer [`SsaVal`].
/// * `operands` - Source `hloml` operand slice.
/// * `results` - Source `hloml` result slice.
/// * `abi_sig` - Encoded `"arg0,arg1,...->ret"` C/Wasm ABI descriptor.
/// * `call_ctx` - `(forwarded_wasm_attrs, has_wasm_import, is_noalloc)` tuple.
fn lower_unboxed_c_call(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    c_ptr: SsaVal,
    operands: &[SsaVal],
    results: &[SsaVal],
    abi_sig: &str,
    call_ctx: (Vec<(String, MlirAttr)>, bool, bool),
) {
    let (mut call_attrs, has_wasm_import, is_noalloc) = call_ctx;
    let val_ty = MlirType::Oml(OmlType::Value);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let i32_ty = MlirType::Builtin(BuiltinScalarType::I32);
    let f64_ty = MlirType::Builtin(BuiltinScalarType::F64);
    let (arg_part, ret_part) = abi_sig.split_once("->").unwrap_or(("", "val"));
    let arg_specs: Vec<&str> = if arg_part.is_empty() {
        Vec::new()
    } else {
        arg_part.split(',').collect()
    };
    let may_gc = if is_noalloc {
        AttrFlag::Disabled
    } else {
        if !has_wasm_import {
            call_attrs.push((
                String::from("wasm_may_gc"),
                MlirAttr::Flag(AttrFlag::Enabled),
            ));
        }
        AttrFlag::Enabled
    };
    let mut ops = unbox_c_call_operands(state, fb, c_ptr, operands, &arg_specs, may_gc);
    homogenize_c_call_noalloc_operands(fb, &mut ops, &mut call_attrs);
    if ret_part == "void" {
        call_attrs.push((
            String::from("c_ret_void"),
            MlirAttr::Flag(AttrFlag::Enabled),
        ));
    }
    let c_ret_ty = match ret_part {
        "f64" => f64_ty,
        "i32" | "bool_i32" => i32_ty,
        "i64" | "nat" | "untagged" => i64_ty,
        _ => val_ty,
    };
    let raw_out = fb.emit_op1("oml.c_call_noalloc", &ops, call_attrs, c_ret_ty);
    let boxed_out = box_unboxed_c_call_return(state.domain, fb, raw_out, ret_part, has_wasm_import);
    state.bind_res_typed(fb, results, boxed_out);
}

/// Boxes or tags the raw scalar result `raw_out` of an unboxed C/`WebAssembly` FFI call.
///
/// # Arguments
/// * `domain` - Active `!oml.domain_state` [`SsaVal`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `raw_out` - Raw `oml.c_call_noalloc` result [`SsaVal`].
/// * `ret_part` - Return ABI tag (`"f64"`, `"i32"`, `"i64"`, `"nat"`, `"bool_i32"`, `"untagged"`, `"void"`, `"val"`).
/// * `inline_custom_box` - When `true` (`[@@wasm_import]`), allocates `Custom_tag` blocks inline instead of `c_call_gc`.
///
/// # Returns
/// Boxed or tagged OCaml [`SsaVal`].
fn box_unboxed_c_call_return(
    domain: SsaVal,
    fb: &mut FunctionBuilder,
    raw_out: SsaVal,
    ret_part: &str,
    inline_custom_box: bool,
) -> SsaVal {
    let val_ty = MlirType::Oml(OmlType::Value);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    match ret_part {
        "f64" => emit_box_float(fb, domain, raw_out),
        "bool_i32" => {
            let wide = fb.emit_op1("llvm.zext", &[raw_out], Vec::new(), i64_ty);
            let z0 = fb.arith_const_i64(0);
            let flag_i1 = emit_llvm_icmp(fb, LlvmIcmpPred::Ne, wide, z0);
            fb.oml().tag_int(flag_i1)
        }
        "i32" if inline_custom_box => {
            let ext = fb.emit_op1("llvm.sext", &[raw_out], Vec::new(), i64_ty);
            let payload = cast_type(fb, ext, val_ty);
            let sym_p = emit_symbol_c_ptr(fb, "olang_custom_int32_ops");
            let ops_val = cast_type(fb, sym_p, val_ty);
            let ctag = fb.arith_const_i64(i64::from(BlockTag::Custom.to_byte()));
            emit_alloc_and_init_block(fb, domain, ctag, &[ops_val, payload])
        }
        "i64" | "nat" if inline_custom_box => {
            let sym = if ret_part == "i64" {
                "olang_custom_int64_ops"
            } else {
                "olang_custom_nativeint_ops"
            };
            let payload = cast_type(fb, raw_out, val_ty);
            let sym_p = emit_symbol_c_ptr(fb, sym);
            let ops_val = cast_type(fb, sym_p, val_ty);
            let ctag = fb.arith_const_i64(i64::from(BlockTag::Custom.to_byte()));
            emit_alloc_and_init_block(fb, domain, ctag, &[ops_val, payload])
        }
        "i32" => {
            let ext = fb.emit_op1("llvm.sext", &[raw_out], Vec::new(), i64_ty);
            let payload = cast_type(fb, ext, val_ty);
            let fn_p = emit_symbol_c_ptr(fb, "caml_copy_int32");
            fb.emit_op1(
                "oml.c_call_gc",
                &[domain, fn_p, payload],
                Vec::new(),
                val_ty,
            )
        }
        "i64" => {
            let payload = cast_type(fb, raw_out, val_ty);
            let fn_p = emit_symbol_c_ptr(fb, "caml_copy_int64");
            fb.emit_op1(
                "oml.c_call_gc",
                &[domain, fn_p, payload],
                Vec::new(),
                val_ty,
            )
        }
        "nat" => {
            let payload = cast_type(fb, raw_out, val_ty);
            let fn_p = emit_symbol_c_ptr(fb, "caml_copy_nativeint");
            fb.emit_op1(
                "oml.c_call_gc",
                &[domain, fn_p, payload],
                Vec::new(),
                val_ty,
            )
        }
        "untagged" => fb.oml().tag_int(raw_out),
        _ => raw_out,
    }
}

/// Emits boxed `int32`/`nativeint` division or remainder by delegating to `%int64_div`/`%int64_mod`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `suffix` - `"div"` or `"mod"`.
/// * `lhs` - Sign-extended 64-bit dividend [`SsaVal`].
/// * `rhs` - Sign-extended 64-bit divisor [`SsaVal`].
///
/// # Returns
/// Computed 64-bit quotient or remainder [`SsaVal`].
fn emit_boxed_div_mod_i64(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    suffix: &str,
    lhs: SsaVal,
    rhs: SsaVal,
) -> SsaVal {
    let val_ty = MlirType::Oml(OmlType::Value);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let c1 = fb.arith_const_i64(1);
    let i64_sym = emit_symbol_c_ptr(fb, "olang_custom_int64_ops");
    let i64_ops = cast_type(fb, i64_sym, val_ty);
    let ctag = fb.arith_const_i64(i64::from(BlockTag::Custom.to_byte()));
    let lhs_v = cast_type(fb, lhs, val_ty);
    let rhs_v = cast_type(fb, rhs, val_ty);
    let b_l = emit_alloc_and_init_block(fb, state.domain, ctag, &[i64_ops, lhs_v]);
    let b_r = emit_alloc_and_init_block(fb, state.domain, ctag, &[i64_ops, rhs_v]);
    let p_name = if suffix == "div" {
        "%int64_div"
    } else {
        "%int64_mod"
    };
    let p_str = emit_string_literal_global(state, fb, p_name);
    let c_ptr = emit_symbol_c_ptr(fb, "olang_rt_stdlib_prim");
    fb.oml().frametable_anchor(&[p_str, b_l, b_r]);
    let quot_blk = fb.emit_op1(
        "oml.c_call_gc",
        &[state.domain, c_ptr, p_str, b_l, b_r],
        Vec::new(),
        val_ty,
    );
    let quot_field = fb.oml().load_field(quot_blk, c1);
    cast_type(fb, quot_field, i64_ty)
}

/// Lowers core `Stdlib` string-length and output primitives directly to `@olang_rt_io_*` entrypoints.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `prim` - Normalized primitive name.
/// * `operands` - Call operand slice.
/// * `results` - Call result slice.
///
/// # Returns
/// `true` if `prim` was lowered and bound into `results`, else `false`.
fn try_lower_direct_io_prim(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    prim: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
) -> bool {
    let domain = state.domain;
    match prim {
        "caml_ml_string_length" | "%string_length" => {
            let s = state.op_oml(fb, operands, 0);
            let out = fb.oml().direct_call(domain, "olang_rt_io_string_len", &[s]);
            state.bind_res_typed(fb, results, out);
            true
        }
        "caml_format_int" => {
            let fmt = state.op_oml(fb, operands, 0);
            let n = state.op_oml(fb, operands, 1);
            let out = fb
                .oml()
                .direct_call(domain, "olang_rt_io_format_int", &[fmt, n]);
            state.bind_res_typed(fb, results, out);
            true
        }
        "caml_ml_open_descriptor_out" => {
            let fd = state.op_oml(fb, operands, 0);
            let out = fb
                .oml()
                .direct_call(domain, "olang_rt_io_open_desc_out", &[fd]);
            state.bind_res_typed(fb, results, out);
            true
        }
        "caml_ml_output" | "caml_ml_output_bytes" => {
            let ch = state.op_oml(fb, operands, 0);
            let buf = state.op_oml(fb, operands, 1);
            let pos = state.op_oml(fb, operands, 2);
            let len = state.op_oml(fb, operands, 3);
            let out = fb
                .oml()
                .direct_call(domain, "olang_rt_io_output", &[ch, buf, pos, len]);
            state.bind_res(results, out);
            true
        }
        "caml_ml_output_char" => {
            let ch = state.op_oml(fb, operands, 0);
            let c = state.op_oml(fb, operands, 1);
            let out = fb
                .oml()
                .direct_call(domain, "olang_rt_io_output_char", &[ch, c]);
            state.bind_res(results, out);
            true
        }
        "caml_ml_flush" => {
            let ch = state.op_oml(fb, operands, 0);
            let out = fb.oml().direct_call(domain, "olang_rt_io_flush", &[ch]);
            state.bind_res(results, out);
            true
        }
        "caml_make_vect" => {
            let n = state.op_oml(fb, operands, 0);
            let init = state.op_oml(fb, operands, 1);
            let out = fb
                .oml()
                .direct_call(domain, "olang_rt_make_vect", &[n, init]);
            state.bind_res_typed(fb, results, out);
            true
        }
        "caml_hashtbl_ctl" => {
            let cmd = state.op_oml(fb, operands, 0);
            let out = fb.oml().direct_call(domain, "olang_rt_hashtbl_ctl", &[cmd]);
            state.bind_res_typed(fb, results, out);
            true
        }
        "caml_hash" if operands.len() == 4 => {
            emit_inline_caml_hash_op(state, fb, operands, results);
            true
        }
        _ => false,
    }
}

/// Mixes one 32-bit unsigned lane `k_u32` (stored zero-extended in `i64`) into Murmur3-32 state `h_u32`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `h_u32` - Zero-extended 32-bit Murmur3 accumulator (`i64` with bits `32..63 == 0`).
/// * `k_u32` - Zero-extended 32-bit input lane (`i64`).
///
/// # Returns
/// Updated zero-extended 32-bit Murmur3 accumulator (`i64` with bits `32..63 == 0`).
fn emit_murmur3_mix32_lane(fb: &mut FunctionBuilder, h_u32: SsaVal, k_u32: SsaVal) -> SsaVal {
    let mask32 = fb.arith_const_i64(0xFFFF_FFFF);
    let c1 = fb.arith_const_i64(0xcc9e_2d51);
    let c2 = fb.arith_const_i64(0x1b87_3593);
    let c3 = fb.arith_const_i64(0xe654_6b64);
    let c5 = fb.arith_const_i64(5);
    let s15 = fb.arith_const_i64(15);
    let s17 = fb.arith_const_i64(17);
    let s13 = fb.arith_const_i64(13);
    let s19 = fb.arith_const_i64(19);

    let m1_raw = emit_llvm_i64_binop(fb, LlvmIntBinOp::Mul, k_u32, c1);
    let m1 = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, m1_raw, mask32);
    let r1_lo = emit_llvm_i64_binop(fb, LlvmIntBinOp::Shl, m1, s15);
    let r1_hi = emit_llvm_i64_binop(fb, LlvmIntBinOp::Lshr, m1, s17);
    let r1 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Or, r1_lo, r1_hi);
    let k1 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Mul, r1, c2);
    let hx_raw = emit_llvm_i64_binop(fb, LlvmIntBinOp::Xor, h_u32, k1);
    let hx = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, hx_raw, mask32);
    let r2_lo = emit_llvm_i64_binop(fb, LlvmIntBinOp::Shl, hx, s13);
    let r2_hi = emit_llvm_i64_binop(fb, LlvmIntBinOp::Lshr, hx, s19);
    let r2 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Or, r2_lo, r2_hi);
    let mul5 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Mul, r2, c5);
    let add_c3 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Add, mul5, c3);
    emit_llvm_i64_binop(fb, LlvmIntBinOp::And, add_c3, mask32)
}

/// Emits an inline immediate Murmur3-32 fast path for `caml_hash(count, limit, seed, obj)`,
/// falling back to `@caml_hash` `oml.c_call_noalloc` for heap blocks or non-positive limits.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `operands` - `[count, limit, seed, obj]` operand slice.
/// * `results` - Destination result slice.
fn emit_inline_caml_hash_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let i1_ty = MlirType::Builtin(BuiltinScalarType::I1);
    let val_ty = MlirType::Oml(OmlType::Value);

    let count_v = state.op_oml(fb, operands, 0);
    let limit_v = state.op_oml(fb, operands, 1);
    let seed_v = state.op_oml(fb, operands, 2);
    let obj_v = state.op_oml(fb, operands, 3);

    let count_w = cast_type(fb, count_v, i64_ty);
    let limit_w = cast_type(fb, limit_v, i64_ty);
    let obj_w = cast_type(fb, obj_v, i64_ty);
    let c0 = fb.arith_const_i64(0);
    let c1 = fb.arith_const_i64(1);

    let low_bit = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, obj_w, c1);
    let is_imm = emit_llvm_icmp(fb, LlvmIcmpPred::Ne, low_bit, c0);
    let cnt_pos = emit_llvm_icmp(fb, LlvmIcmpPred::Sgt, count_w, c1);
    let lim_pos = emit_llvm_icmp(fb, LlvmIcmpPred::Sgt, limit_w, c1);
    let both_pos = fb.emit_op1("llvm.and", &[cnt_pos, lim_pos], Vec::new(), i1_ty);
    let fast_ok = fb.emit_op1("llvm.and", &[is_imm, both_pos], Vec::new(), i1_ty);

    let (imm_blk, _) = fb.create_block(&[]);
    let (slow_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[val_ty]);
    fb.cf_cond_br(fast_ok, imm_blk, &[], slow_blk, &[]);

    let _ = fb.switch_to_block(imm_blk);
    let mask32 = fb.arith_const_i64(0xFFFF_FFFF);
    let mask30 = fb.arith_const_i64(0x3FFF_FFFF);
    let s32 = fb.arith_const_i64(32);
    let s16 = fb.arith_const_i64(16);
    let s13 = fb.arith_const_i64(13);
    let fc1 = fb.arith_const_i64(0x85eb_ca6b);
    let fc2 = fb.arith_const_i64(0xc2b2_ae35);

    let seed_untagged = fb.oml().untag_int(seed_v);
    let seed_u32 = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, seed_untagged, mask32);
    let lo_u32 = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, obj_w, mask32);
    let hi_u32 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Lshr, obj_w, s32);
    let h_lo = emit_murmur3_mix32_lane(fb, seed_u32, lo_u32);
    let h_hi = emit_murmur3_mix32_lane(fb, h_lo, hi_u32);

    let h_hi_s16 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Lshr, h_hi, s16);
    let f1_x = emit_llvm_i64_binop(fb, LlvmIntBinOp::Xor, h_hi, h_hi_s16);
    let f1_mul = emit_llvm_i64_binop(fb, LlvmIntBinOp::Mul, f1_x, fc1);
    let f1 = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, f1_mul, mask32);
    let f1_s13 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Lshr, f1, s13);
    let f2_x = emit_llvm_i64_binop(fb, LlvmIntBinOp::Xor, f1, f1_s13);
    let f2_mul = emit_llvm_i64_binop(fb, LlvmIntBinOp::Mul, f2_x, fc2);
    let f2 = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, f2_mul, mask32);
    let f2_s16 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Lshr, f2, s16);
    let f3 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Xor, f2, f2_s16);
    let h30 = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, f3, mask30);
    let imm_res = fb.oml().tag_int(h30);
    fb.cf_br(join_blk, &[imm_res]);

    let _ = fb.switch_to_block(slow_blk);
    let c_ptr = emit_symbol_c_ptr(fb, "caml_hash");
    let slow_res = fb.emit_op1(
        "oml.c_call_noalloc",
        &[c_ptr, count_v, limit_v, seed_v, obj_v],
        Vec::new(),
        val_ty,
    );
    fb.cf_br(join_blk, &[slow_res]);

    let _ = fb.switch_to_block(join_blk);
    let merged = join_args.first().copied().unwrap_or(imm_res);
    state.bind_res_typed(fb, results, merged);
}

/// Lowers `%int32_*` and `%nativeint_*` arithmetic, bitwise, shift, and division intrinsics.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `prim` - Intrinsic name string.
/// * `operands` - Source operand slice.
///
/// # Returns
/// `Some(boxed_val)` when `prim` is a `%int32_*` or `%nativeint_*` arithmetic/bitwise/shift intrinsic.
fn try_lower_boxed_word_prim(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    prim: &str,
    operands: &[SsaVal],
) -> Option<SsaVal> {
    let (is_i32, suffix) = prim
        .strip_prefix("%int32_")
        .map(|s| (true, s))
        .or_else(|| prim.strip_prefix("%nativeint_").map(|s| (false, s)))?;
    if matches!(suffix, "of_int" | "to_int") || (!is_i32 && suffix == "neg") {
        return None;
    }
    let val_ty = MlirType::Oml(OmlType::Value);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let c1 = fb.arith_const_i64(1);
    let c32 = fb.arith_const_i64(32);
    let sext_low32 = |b: &mut FunctionBuilder, v: SsaVal| -> SsaVal {
        let sh = emit_llvm_i64_binop(b, LlvmIntBinOp::Shl, v, c32);
        emit_llvm_i64_binop(b, LlvmIntBinOp::Ashr, sh, c32)
    };
    let lhs_blk = state.op_oml(fb, operands, 0);
    let lhs_f = fb.oml().load_field(lhs_blk, c1);
    let lhs_w = cast_type(fb, lhs_f, i64_ty);
    let lhs = if is_i32 { sext_low32(fb, lhs_w) } else { lhs_w };

    let computed_i64 = match suffix {
        "neg" => {
            let zero = fb.arith_const_i64(0);
            emit_llvm_i64_binop(fb, LlvmIntBinOp::Sub, zero, lhs)
        }
        "add" | "sub" | "mul" | "and" | "or" | "xor" => {
            let rhs_blk = state.op_oml(fb, operands, 1);
            let rhs_f = fb.oml().load_field(rhs_blk, c1);
            let rhs_w = cast_type(fb, rhs_f, i64_ty);
            let rhs = if is_i32 { sext_low32(fb, rhs_w) } else { rhs_w };
            let op = match suffix {
                "add" => LlvmIntBinOp::Add,
                "sub" => LlvmIntBinOp::Sub,
                "mul" => LlvmIntBinOp::Mul,
                "and" => LlvmIntBinOp::And,
                "or" => LlvmIntBinOp::Or,
                _ => LlvmIntBinOp::Xor,
            };
            emit_llvm_i64_binop(fb, op, lhs, rhs)
        }
        "lsl" | "lsr" | "asr" => {
            let sh_tagged = state.op_oml(fb, operands, 1);
            let sh_raw = fb.oml().untag_int(sh_tagged);
            let mask = fb.arith_const_i64(if is_i32 { 31 } else { 63 });
            let amt = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, sh_raw, mask);
            let base = if is_i32 && suffix == "lsr" {
                let u32_mask = fb.arith_const_i64(0xFFFF_FFFF);
                emit_llvm_i64_binop(fb, LlvmIntBinOp::And, lhs, u32_mask)
            } else {
                lhs
            };
            let op = match suffix {
                "lsl" => LlvmIntBinOp::Shl,
                "lsr" => LlvmIntBinOp::Lshr,
                _ => LlvmIntBinOp::Ashr,
            };
            emit_llvm_i64_binop(fb, op, base, amt)
        }
        "div" | "mod" => {
            let rhs_blk = state.op_oml(fb, operands, 1);
            let rhs_f = fb.oml().load_field(rhs_blk, c1);
            let rhs_w = cast_type(fb, rhs_f, i64_ty);
            let rhs = if is_i32 { sext_low32(fb, rhs_w) } else { rhs_w };
            emit_boxed_div_mod_i64(state, fb, suffix, lhs, rhs)
        }
        _ => return None,
    };

    let final_i64 = if is_i32 {
        sext_low32(fb, computed_i64)
    } else {
        computed_i64
    };
    let ops_sym = if is_i32 {
        "olang_custom_int32_ops"
    } else {
        "olang_custom_nativeint_ops"
    };
    let sym_addr = emit_symbol_c_ptr(fb, ops_sym);
    let ops_val = cast_type(fb, sym_addr, val_ty);
    let ctag = fb.arith_const_i64(i64::from(BlockTag::Custom.to_byte()));
    let final_val = cast_type(fb, final_i64, val_ty);
    Some(emit_alloc_and_init_block(
        fb,
        state.domain,
        ctag,
        &[ops_val, final_val],
    ))
}

/// Lowers `switch_int`, `switch_tag`, `box_val`, `unbox_val`, and already-lowered passthrough ops.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op_name` - Operation name string.
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
/// * `attrs` - Operation attribute slice.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
fn lower_switch_and_passthrough_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let val_ty = MlirType::Oml(OmlType::Value);
    let i1_ty = MlirType::Builtin(BuiltinScalarType::I1);
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "hloml.switch_int" | "hloml.switch_tag" => {
            let res_ty = results
                .first()
                .map_or(MlirType::Builtin(BuiltinScalarType::I64), |r| {
                    lower_type_to_oml(r.ty)
                });
            if res_ty == i1_ty {
                if op_name == "hloml.switch_int"
                    && let Some(flag_i1) = operands
                        .first()
                        .and_then(|s0| state.raw_i1_map.get(&s0.id))
                        .copied()
                {
                    bind1(state, flag_i1);
                } else {
                    let scrut = state.op_oml(fb, operands, 0);
                    let raw = fb.oml().untag_int(scrut);
                    let z0 = fb.arith_const_i64(0);
                    let flag = emit_i64_ne(fb, raw, z0);
                    bind1(state, flag);
                }
            } else {
                let scrut = state.op_oml(fb, operands, 0);
                let raw = if op_name == "hloml.switch_tag" {
                    let is_imm = fb.oml().is_immediate(scrut);
                    let (imm_b, _) = fb.create_block(&[]);
                    let (blk_b, _) = fb.create_block(&[]);
                    let (join_b, join_args) =
                        fb.create_block(&[MlirType::Builtin(BuiltinScalarType::I64)]);
                    fb.cf_cond_br(is_imm, imm_b, &[], blk_b, &[]);
                    fb.switch_to_block(imm_b)?;
                    let u_imm = fb.oml().untag_int(scrut);
                    fb.cf_br(join_b, &[u_imm]);
                    fb.switch_to_block(blk_b)?;
                    let h_tag = emit_header_tag(fb, scrut);
                    fb.cf_br(join_b, &[h_tag]);
                    fb.switch_to_block(join_b)?;
                    join_args.first().copied().unwrap_or(u_imm)
                } else {
                    fb.oml().untag_int(scrut)
                };
                bind1(state, cast_type(fb, raw, res_ty));
            }
        }
        "hloml.box_val" | "hloml.unbox_val" => {
            let src = state.op_val(fb, operands, 0);
            let _ = results.first().map(|r0| {
                let tgt = lower_type_to_oml(r0.ty);
                let out = if tgt == val_ty {
                    ensure_oml_value(fb, src)
                } else {
                    cast_type(fb, src, tgt)
                };
                state.val_map.insert(r0.id, out)
            });
        }
        _ => {
            let mut mapped_ops = Vec::with_capacity(operands.len());
            for &o in operands {
                mapped_ops.push(state.get_val(fb, o));
            }
            let mapped_res_tys: Vec<MlirType> =
                results.iter().map(|r| lower_type_to_oml(r.ty)).collect();
            let minted = fb.emit_op_multi(op_name, &mapped_ops, attrs.to_vec(), &mapped_res_tys);
            for (src_r, dst_r) in results.iter().zip(minted) {
                state.val_map.insert(src_r.id, dst_r);
            }
        }
    }
    Ok(())
}

/// Lowers a single `func.func` from `hloml` into `oml`, threading `%domain: !oml.domain_state`
/// and inserting `oml.poll_safepoint(%domain)` at allocating prologues and CFG loop backedges.
///
/// # Arguments
/// * `fn_spec` - Source [`FunctionSpec`].
/// * `threaded_callees` - Module functions accepting a prepended `!oml.domain_state` argument.
/// * `fn_hloml_arities` - Module function `hloml` parameter counts (excluding `%domain`).
///
/// # Returns
/// Lowered `oml` [`FunctionSpec`].
/// Marks lowered `!oml.value` block parameters originating from `hloml` scalar immediate types
/// (`Int`, `Bool`, `Char`, `Unit`) with `LSB == 1` (`w | 1`) before any safepoint so downstream
/// `oml` parity analysis (`ValueRepKind::ImmediateInt63`) excludes them from GC root spilling.
///
/// # Arguments
/// * `state` - Active [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `b_idx` - Source basic block index (`0` for entry block).
/// * `src_blk` - Original `hloml` [`olang_mlir::builder::BlockSpec`].
fn mark_immediate_block_args(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    b_idx: usize,
    src_blk: &olang_mlir::builder::BlockSpec,
) {
    if b_idx > 0
        && matches!(
            src_blk.ops.as_slice(),
            [OpKind::FuncReturn { .. } | OpKind::CfBr { .. }]
        )
    {
        return;
    }
    let src_args = &src_blk.args;
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let val_ty = MlirType::Oml(OmlType::Value);
    for &src_a in src_args {
        if matches!(
            src_a.ty,
            MlirType::Hloml(HlomlType::Int | HlomlType::Bool | HlomlType::Char | HlomlType::Unit)
        ) {
            let dst_a = state.val_map.get(&src_a.id).copied().unwrap_or(SsaVal {
                id: src_a.id,
                ty: val_ty,
            });
            let w = cast_type(fb, dst_a, i64_ty);
            let c1 = fb.arith_const_i64(1);
            let odd_w = emit_llvm_i64_binop(fb, LlvmIntBinOp::Or, w, c1);
            state.val_map.insert(src_a.id, cast_type(fb, odd_w, val_ty));
        }
    }
}

/// Extracts the exported `WebAssembly` symbol name if `fn_spec` carries `wasm_export_name = "..."`.
///
/// # Arguments
/// * `fn_spec` - Inspected `hloml` or `oml` [`FunctionSpec`].
///
/// # Returns
/// `Some(export_name)` if `fn_spec` is a synthesized `[@@wasm_export]` C-ABI wrapper.
pub(crate) fn fn_wasm_export_name(fn_spec: &FunctionSpec) -> Option<String> {
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic { attrs, .. } = op
                && let Some(MlirAttr::Str(s)) = find_attr(attrs, "wasm_export_name")
            {
                return Some(s.clone());
            }
        }
    }
    None
}

/// Resolves `%domain: !oml.domain_state` and entry parameter offset for [`lower_function_to_oml`].
///
/// Synthesized `[@@wasm_export]` C-ABI wrappers preserve their exact C-ABI parameter list
/// (`param_offset = 0`) and obtain `%domain` via `oml.c_call_noalloc(@caml_domain_state_ptr)`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`] positioned at `BlockId::ENTRY`.
/// * `entry_args` - Lowered entry block formal arguments.
/// * `has_leading_domain` - Whether `fn_spec` already declared a leading `!oml.domain_state` parameter.
/// * `wasm_export_opt` - Optional `[@@wasm_export]` symbol name.
///
/// # Returns
/// Pair `(domain_ssa, param_offset)`.
fn prepare_oml_entry_domain(
    fb: &mut FunctionBuilder,
    entry_args: &[SsaVal],
    has_leading_domain: bool,
    wasm_export_opt: Option<String>,
) -> (SsaVal, usize) {
    if let Some(exp_name) = wasm_export_opt {
        let fn_p = emit_symbol_c_ptr(fb, "caml_domain_state_ptr");
        let ds = fb.emit_op1(
            "oml.c_call_noalloc",
            &[fn_p],
            vec![(String::from("wasm_export_name"), MlirAttr::Str(exp_name))],
            MlirType::Oml(OmlType::DomainState),
        );
        return (ds, 0);
    }
    let ds = entry_args.first().copied().unwrap_or(SsaVal {
        id: 0,
        ty: MlirType::Oml(OmlType::DomainState),
    });
    (ds, usize::from(!has_leading_domain))
}

/// Lowers a single `hloml` [`FunctionSpec`] into an `oml` [`FunctionSpec`].
///
/// # Arguments
/// * `fn_spec` - Source `hloml` [`FunctionSpec`].
/// * `threaded_callees` - Callees receiving a prepended `!oml.domain_state` parameter.
/// * `fn_hloml_arities` - Map from symbol name to `hloml` parameter count.
///
/// # Returns
/// Lowered `oml` [`FunctionSpec`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block construction.
fn lower_function_to_oml(
    fn_spec: &FunctionSpec,
    threaded_callees: &BTreeSet<String>,
    fn_hloml_arities: &BTreeMap<String, usize>,
) -> OlangResult<FunctionSpec> {
    let has_leading_domain = fn_spec
        .arg_types
        .first()
        .is_some_and(|&t| t == MlirType::Oml(OmlType::DomainState));
    let wasm_export_opt = fn_wasm_export_name(fn_spec);

    let mut lowered_arg_types = Vec::with_capacity(fn_spec.arg_types.len().saturating_add(1));
    if !has_leading_domain && wasm_export_opt.is_none() {
        lowered_arg_types.push(MlirType::Oml(OmlType::DomainState));
    }
    for &aty in &fn_spec.arg_types {
        lowered_arg_types.push(lower_type_to_oml(aty));
    }
    let lowered_ret_types: Vec<MlirType> = fn_spec
        .ret_types
        .iter()
        .map(|&r| lower_type_to_oml(r))
        .collect();

    if fn_spec.blocks.is_empty() {
        return Ok(FunctionSpec {
            sym_name: fn_spec.sym_name.clone(),
            visibility: fn_spec.visibility,
            arg_types: lowered_arg_types,
            ret_types: lowered_ret_types,
            blocks: Vec::new(),
            num_ssa_vals: 0,
        });
    }

    let mut fb = FunctionBuilder::new(
        fn_spec.sym_name.clone(),
        fn_spec.visibility,
        &lowered_arg_types,
        &lowered_ret_types,
    );
    let entry_args = fb.entry_args().to_vec();
    let (domain, param_offset) =
        prepare_oml_entry_domain(&mut fb, &entry_args, has_leading_domain, wasm_export_opt);

    let mut val_map = BTreeMap::new();
    for (idx, &src_arg) in fn_spec
        .blocks
        .first()
        .into_iter()
        .flat_map(|b| &b.args)
        .enumerate()
    {
        let _ = entry_args
            .get(idx.saturating_add(param_offset))
            .map(|&dst_arg| val_map.insert(src_arg.id, dst_arg));
    }

    let mut block_map = BTreeMap::new();
    block_map.insert(0, BlockId::ENTRY);
    for (b_idx, src_blk) in fn_spec.blocks.iter().enumerate().skip(1) {
        let mapped_tys: Vec<MlirType> = src_blk
            .args
            .iter()
            .map(|a| lower_type_to_oml(a.ty))
            .collect();
        let (new_bid, new_args) = fb.create_block(&mapped_tys);
        for (&src_a, &dst_a) in src_blk.args.iter().zip(new_args.iter()) {
            val_map.insert(src_a.id, dst_a);
        }
        block_map.insert(u32::try_from(b_idx).unwrap_or(0), new_bid);
    }

    let boxed_uses = collect_boxed_val_uses(fn_spec);
    let needs_prologue_poll = function_needs_prologue_safepoint(fn_spec, &boxed_uses);
    let mut state = FnLowerState {
        fn_sym: sanitize_frametable_unit(&fn_spec.sym_name),
        domain,
        val_map,
        raw_f64_map: BTreeMap::new(),
        raw_i1_map: BTreeMap::new(),
        boxed_uses,
        block_map,
        const_i64: BTreeMap::new(),
        const_hloml_int: BTreeMap::new(),
        atomic_locs: BTreeMap::new(),
        inline_slot_counter: 0,
        threaded_callees: threaded_callees.clone(),
        fn_hloml_arities: fn_hloml_arities.clone(),
    };

    for (b_idx, src_blk) in fn_spec.blocks.iter().enumerate() {
        let src_bid_u32 = u32::try_from(b_idx).unwrap_or(0);
        let dst_bid = state
            .block_map
            .get(&src_bid_u32)
            .copied()
            .unwrap_or(BlockId::ENTRY);
        fb.switch_to_block(dst_bid)?;
        mark_immediate_block_args(&mut state, &mut fb, b_idx, src_blk);

        if b_idx == 0 && needs_prologue_poll {
            fb.oml().poll_safepoint(domain);
        }

        for op in &src_blk.ops {
            lower_single_op_in_block(&mut state, &mut fb, src_bid_u32, &lowered_ret_types, op)?;
        }
    }

    let mut lowered = fb.finish();
    reorder_blocks_rpo(&mut lowered);
    Ok(lowered)
}

/// Depth-first postorder CFG walk from `blk_idx` collecting block indices into `postorder`.
///
/// # Arguments
/// * `blk_idx` - Current 0-based block index.
/// * `blocks` - Enclosing block slice.
/// * `visited` - Visited block index set.
/// * `postorder` - Output postorder index list.
fn dfs_postorder(
    blk_idx: usize,
    blocks: &[olang_mlir::builder::BlockSpec],
    visited: &mut BTreeSet<usize>,
    postorder: &mut Vec<usize>,
) {
    if !visited.insert(blk_idx) {
        return;
    }
    for op in blocks.get(blk_idx).into_iter().flat_map(|b| &b.ops) {
        match op {
            OpKind::CfBr { dest, .. } => {
                let next = usize::try_from(dest.raw()).unwrap_or(0);
                dfs_postorder(next, blocks, visited, postorder);
            }
            OpKind::CfCondBr {
                true_dest,
                false_dest,
                ..
            } => {
                let t_next = usize::try_from(true_dest.raw()).unwrap_or(0);
                let f_next = usize::try_from(false_dest.raw()).unwrap_or(0);
                dfs_postorder(t_next, blocks, visited, postorder);
                dfs_postorder(f_next, blocks, visited, postorder);
            }
            OpKind::Generic { .. } | OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
        }
    }
    postorder.push(blk_idx);
}

/// Reorders `fn_spec.blocks` into reverse postorder from entry block `0` so dominating split blocks
/// always precede dominated blocks during single-pass MLIR materialization.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to reorder in place.
fn reorder_blocks_rpo(fn_spec: &mut FunctionSpec) {
    let num_blocks = fn_spec.blocks.len();
    if num_blocks <= 1 {
        return;
    }
    let mut visited = BTreeSet::new();
    let mut order = Vec::with_capacity(num_blocks);
    dfs_postorder(0, &fn_spec.blocks, &mut visited, &mut order);
    order.reverse();
    for idx in 0..num_blocks {
        if !visited.contains(&idx) {
            order.push(idx);
        }
    }
    let mut old_to_new: BTreeMap<u32, BlockId> = BTreeMap::new();
    for (new_idx, &old_idx) in order.iter().enumerate() {
        old_to_new.insert(
            u32::try_from(old_idx).unwrap_or(0),
            BlockId::new(u32::try_from(new_idx).unwrap_or(0)),
        );
    }
    let mut old_map: BTreeMap<usize, olang_mlir::builder::BlockSpec> =
        fn_spec.blocks.drain(..).enumerate().collect();
    let mut new_blocks: Vec<olang_mlir::builder::BlockSpec> = order
        .into_iter()
        .filter_map(|old_idx| old_map.remove(&old_idx))
        .collect();
    for blk in &mut new_blocks {
        for op in &mut blk.ops {
            match op {
                OpKind::CfBr { dest, .. } => {
                    *dest = old_to_new.get(&dest.raw()).copied().unwrap_or(*dest);
                }
                OpKind::CfCondBr {
                    true_dest,
                    false_dest,
                    ..
                } => {
                    *true_dest = old_to_new
                        .get(&true_dest.raw())
                        .copied()
                        .unwrap_or(*true_dest);
                    *false_dest = old_to_new
                        .get(&false_dest.raw())
                        .copied()
                        .unwrap_or(*false_dest);
                }
                OpKind::Generic { .. } | OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
            }
        }
    }
    fn_spec.blocks = new_blocks;
}

/// Lowers one [`OpKind`] statement inside block `src_bid_u32` during `hloml -> oml` function lowering.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `src_bid_u32` - Source basic-block index (used to detect loop backedges).
/// * `lowered_ret_types` - Lowered return [`MlirType`] slice of the enclosing function.
/// * `op` - Source [`OpKind`] to lower.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
fn lower_single_op_in_block(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    src_bid_u32: u32,
    lowered_ret_types: &[MlirType],
    op: &OpKind,
) -> OlangResult<()> {
    let domain = state.domain;
    match op {
        OpKind::Generic {
            op_name,
            operands,
            results,
            attrs,
        } => {
            lower_generic_op(state, fb, op_name, operands, results, attrs)?;
        }
        OpKind::FuncCall {
            callee,
            args,
            results,
        } => {
            let mut call_args = Vec::with_capacity(args.len().saturating_add(1));
            if state.threaded_callees.contains(callee) {
                call_args.push(domain);
            }
            for &a in args {
                call_args.push(state.get_val(fb, a));
            }
            if let Some(first_res) = results.first() {
                let rty = lower_type_to_oml(first_res.ty);
                let out = fb.func_call(callee, &call_args, rty);
                state.val_map.insert(first_res.id, out);
            } else {
                fb.push_raw_op(OpKind::FuncCall {
                    callee: callee.clone(),
                    args: call_args,
                    results: Vec::new(),
                });
            }
        }
        OpKind::CfBr { dest, args } => {
            if dest.raw() <= src_bid_u32 {
                fb.oml().poll_safepoint(domain);
            }
            let dst_target = state
                .block_map
                .get(&dest.raw())
                .copied()
                .unwrap_or(BlockId::ENTRY);
            let mut mapped_args = Vec::with_capacity(args.len());
            for &a in args {
                mapped_args.push(state.get_val(fb, a));
            }
            fb.cf_br(dst_target, &mapped_args);
        }
        OpKind::CfCondBr {
            cond,
            true_dest,
            true_args,
            false_dest,
            false_args,
        } => {
            if true_dest.raw() <= src_bid_u32 || false_dest.raw() <= src_bid_u32 {
                fb.oml().poll_safepoint(domain);
            }
            let c_val = state.get_val(fb, *cond);
            let t_dst = state
                .block_map
                .get(&true_dest.raw())
                .copied()
                .unwrap_or(BlockId::ENTRY);
            let f_dst = state
                .block_map
                .get(&false_dest.raw())
                .copied()
                .unwrap_or(BlockId::ENTRY);
            let mut t_args = Vec::with_capacity(true_args.len());
            for &a in true_args {
                t_args.push(state.get_val(fb, a));
            }
            let mut f_args = Vec::with_capacity(false_args.len());
            for &a in false_args {
                f_args.push(state.get_val(fb, a));
            }
            fb.cf_cond_br(c_val, t_dst, &t_args, f_dst, &f_args);
        }
        OpKind::FuncReturn { operands } => {
            let mut mapped = Vec::with_capacity(operands.len());
            for (&op_v, &ret_ty) in operands.iter().zip(lowered_ret_types.iter()) {
                let v = state.get_val(fb, op_v);
                let coerced = if ret_ty == MlirType::Oml(OmlType::Value) {
                    ensure_oml_value(fb, v)
                } else {
                    cast_type(fb, v, ret_ty)
                };
                mapped.push(coerced);
            }
            fb.func_return(&mapped);
        }
    }
    Ok(())
}

/// Converts a `hloml` [`MlirModuleSpec`] into a verified-ready `oml` [`MlirModuleSpec`].
///
/// # Arguments
/// * `module` - Input `hloml` [`MlirModuleSpec`].
///
/// # Returns
/// Lowered `oml` [`MlirModuleSpec`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any CFG block transition is malformed.
pub fn convert_hloml_to_oml(module: &MlirModuleSpec) -> OlangResult<MlirModuleSpec> {
    let mut threaded_callees = BTreeSet::new();
    let mut fn_hloml_arities = BTreeMap::new();
    for f in &module.functions {
        let already_has_domain = f
            .arg_types
            .first()
            .is_some_and(|&t| t == MlirType::Oml(OmlType::DomainState));
        let hloml_param_len = f
            .arg_types
            .len()
            .saturating_sub(usize::from(already_has_domain));
        let is_wasm_export = fn_wasm_export_name(f).is_some();
        fn_hloml_arities.insert(f.sym_name.clone(), hloml_param_len);
        if !already_has_domain && !is_wasm_export {
            threaded_callees.insert(f.sym_name.clone());
        }
    }

    let mut mb = MlirModuleBuilder::new();
    for f in &module.functions {
        mb.add_function(lower_function_to_oml(
            f,
            &threaded_callees,
            &fn_hloml_arities,
        )?);
    }
    Ok(mb.finish())
}
