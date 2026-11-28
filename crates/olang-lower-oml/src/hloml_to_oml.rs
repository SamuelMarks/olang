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
use olang_mlir::builder::{
    AttrFlag, BlockId, BuiltinScalarType, FunctionBuilder, FunctionSpec, HlomlType, LlvmIntBinOp,
    MlirAttr, MlirModuleBuilder, MlirModuleSpec, MlirType, OmlType, OpKind, SsaVal,
};
use olang_types::ocaml_abi::BlockTag;

use crate::hloml_passes::find_attr;

/// Maximum minor-heap payload word size (`Max_young_wosize = 256`); larger blocks use `oml.alloc_shr`.
const MAX_YOUNG_WOSIZE: i64 = 256;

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

/// Checks whether a `hloml` [`FunctionSpec`] allocates, calls, or performs effects (requiring prologue safepoint).
///
/// # Arguments
/// * `fn_spec` - Source `hloml` [`FunctionSpec`].
///
/// # Returns
/// `true` if `fn_spec` may allocate heap blocks, invoke functions/closures/FFI, or switch fibers.
fn function_needs_prologue_safepoint(fn_spec: &FunctionSpec) -> bool {
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            match op {
                OpKind::FuncCall { .. } => return true,
                OpKind::Generic { op_name, .. } => {
                    if !matches!(
                        op_name.as_str(),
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
                            | "hloml.cmp"
                            | "hloml.read_tag"
                            | "hloml.project_field"
                            | "hloml.poly_var_hash"
                            | "hloml.unpack_module"
                            | "hloml.box_val"
                            | "hloml.unbox_val"
                            | "hloml.switch_int"
                            | "hloml.switch_tag"
                    ) {
                        return true;
                    }
                }
                OpKind::CfBr { .. } | OpKind::CfCondBr { .. } | OpKind::FuncReturn { .. } => {}
            }
        }
    }
    false
}

/// Mutable per-function state during `hloml -> oml` lowering.
struct FnLowerState {
    /// Lowered `%domain: !oml.domain_state` entry parameter.
    domain: SsaVal,
    /// Mapping from source `hloml` SSA IDs to lowered `oml` [`SsaVal`]s.
    val_map: BTreeMap<u32, SsaVal>,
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

/// Tests `val == 0 : i64` returning `i1` using overflow-free bit manipulation + `oml.is_block`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `val` - 64-bit integer [`SsaVal`].
///
/// # Returns
/// `i1` [`SsaVal`] equal to `1` iff `val == 0`.
fn emit_i64_eq_zero(fb: &mut FunctionBuilder, val: SsaVal) -> SsaVal {
    let zero = fb.arith_const_i64(0);
    let sh63 = fb.arith_const_i64(63);
    let neg = emit_llvm_i64_binop(fb, LlvmIntBinOp::Sub, zero, val);
    let ored = emit_llvm_i64_binop(fb, LlvmIntBinOp::Or, val, neg);
    let msb = emit_llvm_i64_binop(fb, LlvmIntBinOp::Lshr, ored, sh63);
    let as_val = cast_type(fb, msb, MlirType::Oml(OmlType::Value));
    fb.oml().is_block(as_val)
}

/// Tests `lhs == rhs : i64` returning `i1`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `lhs` - Left `i64` [`SsaVal`].
/// * `rhs` - Right `i64` [`SsaVal`].
///
/// # Returns
/// `i1` [`SsaVal`] equal to `1` iff `lhs == rhs`.
fn emit_i64_eq(fb: &mut FunctionBuilder, lhs: SsaVal, rhs: SsaVal) -> SsaVal {
    let diff = emit_llvm_i64_binop(fb, LlvmIntBinOp::Xor, lhs, rhs);
    emit_i64_eq_zero(fb, diff)
}

/// Tests `lhs != rhs : i64` returning `i1`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `lhs` - Left `i64` [`SsaVal`].
/// * `rhs` - Right `i64` [`SsaVal`].
///
/// # Returns
/// `i1` [`SsaVal`] equal to `1` iff `lhs != rhs`.
fn emit_i64_ne(fb: &mut FunctionBuilder, lhs: SsaVal, rhs: SsaVal) -> SsaVal {
    let diff = emit_llvm_i64_binop(fb, LlvmIntBinOp::Xor, lhs, rhs);
    let zero = fb.arith_const_i64(0);
    let sh63 = fb.arith_const_i64(63);
    let neg = emit_llvm_i64_binop(fb, LlvmIntBinOp::Sub, zero, diff);
    let ored = emit_llvm_i64_binop(fb, LlvmIntBinOp::Or, diff, neg);
    let msb = emit_llvm_i64_binop(fb, LlvmIntBinOp::Lshr, ored, sh63);
    let as_val = cast_type(fb, msb, MlirType::Oml(OmlType::Value));
    fb.oml().is_immediate(as_val)
}

/// Tests signed `lhs <s rhs : i64` without overflow (Hacker's Delight §2-12) returning `i1`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `lhs` - Left signed `i64` [`SsaVal`].
/// * `rhs` - Right signed `i64` [`SsaVal`].
/// * `invert` - [`AttrFlag::Enabled`] to invert `<` into `>=`.
///
/// # Returns
/// `i1` [`SsaVal`] equal to `1` iff `lhs < rhs` (or `lhs >= rhs` when `invert` is enabled).
fn emit_i64_slt_or_sge(
    fb: &mut FunctionBuilder,
    lhs: SsaVal,
    rhs: SsaVal,
    invert: AttrFlag,
) -> SsaVal {
    let all_ones = fb.arith_const_i64(-1);
    let sh63 = fb.arith_const_i64(63);
    let not_rhs = emit_llvm_i64_binop(fb, LlvmIntBinOp::Xor, rhs, all_ones);
    let a_and_not_b = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, lhs, not_rhs);
    let a_xor_b = emit_llvm_i64_binop(fb, LlvmIntBinOp::Xor, lhs, rhs);
    let not_axb = emit_llvm_i64_binop(fb, LlvmIntBinOp::Xor, a_xor_b, all_ones);
    let a_sub_b = emit_llvm_i64_binop(fb, LlvmIntBinOp::Sub, lhs, rhs);
    let same_sign_lt = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, not_axb, a_sub_b);
    let lt_word = emit_llvm_i64_binop(fb, LlvmIntBinOp::Or, a_and_not_b, same_sign_lt);
    let msb = emit_llvm_i64_binop(fb, LlvmIntBinOp::Lshr, lt_word, sh63);
    let as_val = cast_type(fb, msb, MlirType::Oml(OmlType::Value));
    match invert {
        AttrFlag::Disabled => fb.oml().is_immediate(as_val),
        AttrFlag::Enabled => fb.oml().is_block(as_val),
    }
}

/// Tests unsigned `idx >=u len : i64` (covers both `idx < 0` and `idx >= len` in one check).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `idx` - Candidate 0-based index `i64`.
/// * `len` - Unsigned length `i64`.
///
/// # Returns
/// `i1` [`SsaVal`] equal to `1` iff `idx` is out of bounds (`idx < 0 || idx >= len`).
fn emit_i64_uge_bounds_fail(fb: &mut FunctionBuilder, idx: SsaVal, len: SsaVal) -> SsaVal {
    let all_ones = fb.arith_const_i64(-1);
    let sh63 = fb.arith_const_i64(63);
    let not_a = emit_llvm_i64_binop(fb, LlvmIntBinOp::Xor, idx, all_ones);
    let na_and_b = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, not_a, len);
    let na_or_b = emit_llvm_i64_binop(fb, LlvmIntBinOp::Or, not_a, len);
    let a_sub_b = emit_llvm_i64_binop(fb, LlvmIntBinOp::Sub, idx, len);
    let borrow_same = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, na_or_b, a_sub_b);
    let ult_word = emit_llvm_i64_binop(fb, LlvmIntBinOp::Or, na_and_b, borrow_same);
    let msb = emit_llvm_i64_binop(fb, LlvmIntBinOp::Lshr, ult_word, sh63);
    let as_val = cast_type(fb, msb, MlirType::Oml(OmlType::Value));
    fb.oml().is_block(as_val)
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

/// Emits zero-checked and `Int.min_int / -1`-safe 63-bit integer `/` or `mod`, raising
/// `@olang_exn_Division_by_zero` via `oml.raise_value` when the divisor is `0`.
///
/// # Arguments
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
    let div_zero_exn = emit_const_block_global(fb, "olang_exn_Division_by_zero");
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

/// Emits bounds-checked and `Double_array_tag` (`254`)-dispatched `Array.get` (`arr.(idx)`).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - `!oml.domain_state`.
/// * `arr` - `!oml.value` array block.
/// * `idx_tagged` - `!oml.value` tagged index.
///
/// # Returns
/// Loaded `!oml.value` element (boxed via `oml.box_float` if `tag == 254`).
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid block switching.
fn emit_array_get(
    fb: &mut FunctionBuilder,
    domain: SsaVal,
    arr: SsaVal,
    idx_tagged: SsaVal,
) -> OlangResult<SsaVal> {
    let idx = fb.oml().untag_int(idx_tagged);
    let len = emit_header_wosize(fb, arr);
    let oob = emit_i64_uge_bounds_fail(fb, idx, len);

    let (oob_blk, _) = fb.create_block(&[]);
    let (inb_blk, _) = fb.create_block(&[]);
    let (flat_blk, _) = fb.create_block(&[]);
    let (gen_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[MlirType::Oml(OmlType::Value)]);

    fb.cf_cond_br(oob, oob_blk, &[], inb_blk, &[]);

    fb.switch_to_block(oob_blk)?;
    let inv_exn = emit_const_block_global(fb, "olang_exn_Invalid_argument");
    let raised = fb.oml().raise_value(domain, inv_exn);
    fb.cf_br(join_blk, &[raised]);

    fb.switch_to_block(inb_blk)?;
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
    let elem = fb.oml().load_field(arr, idx);
    fb.cf_br(join_blk, &[elem]);

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(elem))
}

/// Emits bounds-checked and `Double_array_tag` (`254`)-dispatched `Array.set` (`arr.(idx) <- val`).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - `!oml.domain_state`.
/// * `arr` - `!oml.value` array block.
/// * `idx_tagged` - `!oml.value` tagged index.
/// * `val` - `!oml.value` element to store.
///
/// # Returns
/// `Val_unit` `!oml.value`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid block switching.
fn emit_array_set(
    fb: &mut FunctionBuilder,
    domain: SsaVal,
    arr: SsaVal,
    idx_tagged: SsaVal,
    val: SsaVal,
) -> OlangResult<SsaVal> {
    let idx = fb.oml().untag_int(idx_tagged);
    let len = emit_header_wosize(fb, arr);
    let oob = emit_i64_uge_bounds_fail(fb, idx, len);

    let (oob_blk, _) = fb.create_block(&[]);
    let (inb_blk, _) = fb.create_block(&[]);
    let (flat_blk, _) = fb.create_block(&[]);
    let (gen_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[MlirType::Oml(OmlType::Value)]);

    fb.cf_cond_br(oob, oob_blk, &[], inb_blk, &[]);

    fb.switch_to_block(oob_blk)?;
    let inv_exn = emit_const_block_global(fb, "olang_exn_Invalid_argument");
    let raised = fb.oml().raise_value(domain, inv_exn);
    fb.cf_br(join_blk, &[raised]);

    fb.switch_to_block(inb_blk)?;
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
    fb.oml().caml_modify(domain, arr, idx, val);
    let u2 = emit_val_unit(fb);
    fb.cf_br(join_blk, &[u2]);

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(u2))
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
            let boxed = emit_box_float(fb, domain, raw_f);
            bind1(state, boxed);
        }
        "hloml.const_string" => {
            let sym = if let Some(MlirAttr::Str(s)) = find_attr(attrs, "sym_name") {
                s.clone()
            } else {
                let idx = state.inline_slot_counter;
                state.inline_slot_counter = state.inline_slot_counter.saturating_add(1);
                format!("olang_str_const_{idx}")
            };
            let sblk = emit_const_block_global(fb, &sym);
            bind1(state, sblk);
        }
        "hloml.box_int32" | "hloml.box_int64" | "hloml.box_nativeint" => {
            let raw_v = state.op_val(fb, operands, 0);
            let ops_sym = match op_name {
                "hloml.box_int32" => "olang_custom_int32_ops",
                "hloml.box_int64" => "olang_custom_int64_ops",
                _ => "olang_custom_nativeint_ops",
            };
            let ops_ptr = emit_const_block_global(fb, ops_sym);
            let payload = ensure_oml_value(fb, raw_v);
            let custom_tag = fb.arith_const_i64(i64::from(BlockTag::Custom.to_byte()));
            let blk = emit_alloc_and_init_block(fb, domain, custom_tag, &[ops_ptr, payload]);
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
            let out = emit_checked_div_or_rem(fb, domain, a, b, rem_flag)?;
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
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let domain = state.domain;
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "hloml.float_neg" => {
            let a = state.op_oml(fb, operands, 0);
            let uf = emit_unbox_float(fb, a);
            let nf = fb.emit_op1(
                "llvm.fneg",
                &[uf],
                Vec::new(),
                MlirType::Builtin(BuiltinScalarType::F64),
            );
            bind1(state, emit_box_float(fb, domain, nf));
        }
        "hloml.float_add" | "hloml.float_sub" | "hloml.float_mul" | "hloml.float_div" => {
            let a = state.op_oml(fb, operands, 0);
            let b = state.op_oml(fb, operands, 1);
            let fa = emit_unbox_float(fb, a);
            let fb_val = emit_unbox_float(fb, b);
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
            bind1(state, emit_box_float(fb, domain, fres));
        }
        "hloml.cmp" => {
            let a = state.op_oml(fb, operands, 0);
            let b = state.op_oml(fb, operands, 1);
            let aw = cast_type(fb, a, i64_ty);
            let bw = cast_type(fb, b, i64_ty);
            let pred = match find_attr(attrs, "predicate") {
                Some(MlirAttr::Str(s)) => s.as_str(),
                _ => "eq",
            };
            let flag_i1 = match pred {
                "ne" | "phys_ne" => emit_i64_ne(fb, aw, bw),
                "lt" => emit_i64_slt_or_sge(fb, aw, bw, AttrFlag::Disabled),
                "ge" => emit_i64_slt_or_sge(fb, aw, bw, AttrFlag::Enabled),
                "gt" => emit_i64_slt_or_sge(fb, bw, aw, AttrFlag::Disabled),
                "le" => emit_i64_slt_or_sge(fb, bw, aw, AttrFlag::Enabled),
                _ => emit_i64_eq(fb, aw, bw),
            };
            bind1(state, fb.oml().tag_int(flag_i1));
        }
        _ => lower_aggregate_generic_op(state, fb, op_name, operands, results, attrs)?,
    }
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
    let val_ty = MlirType::Oml(OmlType::Value);
    let domain = state.domain;
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "hloml.construct_tuple"
        | "hloml.construct_record"
        | "hloml.construct_iarray"
        | "hloml.pack_module"
        | "hloml.make_exn" => {
            let mut fields = Vec::with_capacity(operands.len());
            for &o in operands {
                fields.push(state.get_oml_val(fb, o));
            }
            let tag0 = fb.arith_const_i64(0);
            let blk = emit_alloc_and_init_block(fb, domain, tag0, &fields);
            bind1(state, blk);
        }
        "hloml.record_with_update" => {
            lower_record_with_update(state, fb, operands, results);
        }
        "hloml.construct_adt" => {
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
                let blk = emit_alloc_and_init_block(fb, domain, raw_tag, &fields);
                bind1(state, blk);
            }
        }
        "hloml.read_tag" => {
            let adt_v = state.op_oml(fb, operands, 0);
            let is_imm = fb.oml().is_immediate(adt_v);
            let (imm_blk, _) = fb.create_block(&[]);
            let (blk_blk, _) = fb.create_block(&[]);
            let (join_blk, join_args) = fb.create_block(&[val_ty]);
            fb.cf_cond_br(is_imm, imm_blk, &[], blk_blk, &[]);
            fb.switch_to_block(imm_blk)?;
            fb.cf_br(join_blk, &[adt_v]);
            fb.switch_to_block(blk_blk)?;
            let htag = emit_header_tag(fb, adt_v);
            let ttag = fb.oml().tag_int(htag);
            fb.cf_br(join_blk, &[ttag]);
            fb.switch_to_block(join_blk)?;
            bind1(state, join_args.first().copied().unwrap_or(adt_v));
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
            fb.oml().caml_modify(domain, agg, idx, val);
            bind1(state, emit_val_unit(fb));
        }
        _ => lower_polyvar_and_array_op(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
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
        "hloml.construct_float_array" => {
            let count_v = fb.arith_const_i64(i64::try_from(operands.len()).unwrap_or(0));
            let farr = fb.emit_op1(
                "oml.alloc_double_array",
                &[domain, count_v],
                Vec::new(),
                val_ty,
            );
            for (i, &op_s) in operands.iter().enumerate() {
                let idx_v = fb.arith_const_i64(i64::try_from(i).unwrap_or(0));
                let el = state.get_oml_val(fb, op_s);
                let uf = emit_unbox_float(fb, el);
                let bits = fb.emit_op1(
                    "llvm.bitcast",
                    &[uf],
                    Vec::new(),
                    MlirType::Builtin(BuiltinScalarType::I64),
                );
                let w = cast_type(fb, bits, val_ty);
                fb.oml().store_init(farr, idx_v, w);
            }
            bind1(state, farr);
        }
        "hloml.construct_array" => {
            let mut elems = Vec::with_capacity(operands.len());
            for &o in operands {
                elems.push(state.get_oml_val(fb, o));
            }
            let arr = emit_dynamic_construct_array(fb, domain, &elems)?;
            bind1(state, arr);
        }
        "hloml.array_len" => {
            let seq = state.op_oml(fb, operands, 0);
            let wo = emit_header_wosize(fb, seq);
            bind1(state, fb.oml().tag_int(wo));
        }
        "hloml.array_get" => {
            let seq = state.op_oml(fb, operands, 0);
            let idx_t = state.op_oml(fb, operands, 1);
            let got = emit_array_get(fb, domain, seq, idx_t)?;
            bind1(state, got);
        }
        "hloml.array_set" => {
            let seq = state.op_oml(fb, operands, 0);
            let idx_t = state.op_oml(fb, operands, 1);
            let val = state.op_oml(fb, operands, 2);
            let unit_v = emit_array_set(fb, domain, seq, idx_t, val)?;
            bind1(state, unit_v);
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
/// * `operands` - `[base, idx0, val0, idx1, val1, ...]`.
/// * `results` - Single `!hloml.record` result slice.
fn lower_record_with_update(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    let base = state.op_oml(fb, operands, 0);
    let wo = emit_header_wosize(fb, base);
    let tag = emit_header_tag(fb, base);
    let hdr = fb.oml().make_header(wo, tag);
    let copy_blk = fb.oml().alloc_small(state.domain, hdr);

    let mut max_const_idx: i64 = -1;
    let mut updates: BTreeMap<i64, SsaVal> = BTreeMap::new();
    let pairs = operands.get(1..).unwrap_or_default();
    let mut i = 0;
    while let (Some(&idx_s), Some(&val_s)) = (pairs.get(i), pairs.get(i.saturating_add(1))) {
        let v = state.get_oml_val(fb, val_s);
        if let Some(&k) = state.const_hloml_int.get(&idx_s.id) {
            updates.insert(k, v);
            if k > max_const_idx {
                max_const_idx = k;
            }
        } else {
            let idx_t = state.get_oml_val(fb, idx_s);
            let raw_i = fb.oml().untag_int(idx_t);
            fb.oml().store_init(copy_blk, raw_i, v);
        }
        i = i.saturating_add(2);
    }

    let copy_slots = max_const_idx.saturating_add(1).max(2);
    for slot in 0..copy_slots {
        let slot_v = fb.arith_const_i64(slot);
        let field_v = if let Some(&up) = updates.get(&slot) {
            up
        } else {
            fb.oml().load_field(base, slot_v)
        };
        fb.oml().store_init(copy_blk, slot_v, field_v);
    }

    state.bind_res(results, copy_blk);
}

/// Lowers closures, modules, objects, lazy, exceptions, algebraic effects, atomics, domains, and FFI ops.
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
    let val_ty = MlirType::Oml(OmlType::Value);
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
            let wosize_words = i64::try_from(num_fns)
                .unwrap_or(1)
                .saturating_mul(3)
                .saturating_add(i64::try_from(env.len()).unwrap_or(0));
            let wosize = fb.arith_const_i64(wosize_words);
            let cl_tag = fb.arith_const_i64(i64::from(BlockTag::Closure.to_byte()));
            let hdr = fb.oml().make_header(wosize, cl_tag);
            let code_ptr = emit_symbol_c_ptr(fb, first_sym);
            let arity_v = fb.arith_const_i64(1);
            let base_cl = fb.oml().alloc_closure(domain, hdr, code_ptr, arity_v, &env);
            for (idx, res_s) in results.iter().enumerate() {
                let val_out = if idx == 0 {
                    base_cl
                } else {
                    let word_off =
                        fb.arith_const_i64(i64::try_from(idx).unwrap_or(1).saturating_mul(3));
                    fb.emit_op1("oml.infix_offset", &[base_cl, word_off], Vec::new(), val_ty)
                };
                state.val_map.insert(res_s.id, val_out);
            }
        }
        "hloml.apply" | "hloml.apply_functor" => {
            let cl = state.op_oml(fb, operands, 0);
            let mut args = Vec::new();
            for &o in operands.get(1..).unwrap_or_default() {
                args.push(state.get_oml_val(fb, o));
            }
            let app = fb.oml().apply_closure(domain, cl, &args);
            state.bind_res_typed(fb, results, app);
        }
        "hloml.make_lazy" => {
            let thunk = state.op_oml(fb, operands, 0);
            let lazy_tag = fb.arith_const_i64(i64::from(BlockTag::Lazy.to_byte()));
            let blk = emit_alloc_and_init_block(fb, domain, lazy_tag, &[thunk]);
            bind1(state, blk);
        }
        "hloml.force_lazy" => {
            let lz = state.op_oml(fb, operands, 0);
            let forced = emit_force_lazy(fb, domain, lz)?;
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
            let mut slots = Vec::with_capacity(operands.len());
            for &o in operands {
                slots.push(state.get_oml_val(fb, o));
            }
            let obj_tag = fb.arith_const_i64(i64::from(BlockTag::Object.to_byte()));
            let obj = emit_alloc_and_init_block(fb, domain, obj_tag, &slots);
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
            let c0 = fb.arith_const_i64(0);
            let mtable = fb.oml().load_field(src_obj, c0);
            fb.oml().store_init(cloned, c0, mtable);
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
            let obj_tag = fb.arith_const_i64(i64::from(BlockTag::Object.to_byte()));
            let eff = emit_alloc_and_init_block(fb, domain, obj_tag, &payload);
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

/// Emits OCaml 5 `Lazy.force` checking `is_immediate` / `Forward_tag = 250` before forcing the thunk.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - `!oml.domain_state`.
/// * `lz` - `!oml.value` lazy block or already-evaluated value.
///
/// # Returns
/// Forced `!oml.value`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid block switching.
fn emit_force_lazy(fb: &mut FunctionBuilder, domain: SsaVal, lz: SsaVal) -> OlangResult<SsaVal> {
    let val_ty = MlirType::Oml(OmlType::Value);
    let is_imm = fb.oml().is_immediate(lz);
    let (blk_check, _) = fb.create_block(&[]);
    let (fwd_blk, _) = fb.create_block(&[]);
    let (run_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[val_ty]);

    fb.cf_cond_br(is_imm, join_blk, &[lz], blk_check, &[]);

    fb.switch_to_block(blk_check)?;
    let htag = emit_header_tag(fb, lz);
    let c_fwd = fb.arith_const_i64(i64::from(BlockTag::Forward.to_byte()));
    let is_fwd = emit_i64_eq(fb, htag, c_fwd);
    fb.cf_cond_br(is_fwd, fwd_blk, &[], run_blk, &[]);

    fb.switch_to_block(fwd_blk)?;
    let c0 = fb.arith_const_i64(0);
    let fv = fb.oml().load_field(lz, c0);
    fb.cf_br(join_blk, &[fv]);

    fb.switch_to_block(run_blk)?;
    let z0 = fb.arith_const_i64(0);
    let thunk = fb.oml().load_field(lz, z0);
    let u = emit_val_unit(fb);
    let evaluated = fb.oml().apply_closure(domain, thunk, &[u]);
    fb.oml().caml_modify(domain, lz, z0, evaluated);
    fb.cf_br(join_blk, &[evaluated]);

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(lz))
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
            let init = state.op_oml(fb, operands, 0);
            let tag0 = fb.arith_const_i64(0);
            let cell = emit_alloc_and_init_block(fb, domain, tag0, &[init]);
            bind1(state, cell);
        }
        "hloml.atomic_get" => {
            let cell = state.op_oml(fb, operands, 0);
            let loaded = fb.emit_op1("oml.atomic_load_acq", &[cell], Vec::new(), val_ty);
            bind1(state, loaded);
        }
        "hloml.atomic_set" => {
            let cell = state.op_oml(fb, operands, 0);
            let des = state.op_oml(fb, operands, 1);
            fb.emit_op0("oml.atomic_store_rel", &[domain, cell, des], Vec::new());
            bind1(state, emit_val_unit(fb));
        }
        "hloml.atomic_exchange" => {
            let cell = state.op_oml(fb, operands, 0);
            let des = state.op_oml(fb, operands, 1);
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
            let exp = state.op_oml(fb, operands, 1);
            let des = state.op_oml(fb, operands, 2);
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
            let rec = state.op_oml(fb, operands, 0);
            let idx_t = state.op_oml(fb, operands, 1);
            let idx = fb.oml().untag_int(idx_t);
            let tag0 = fb.arith_const_i64(0);
            let loc_blk = emit_alloc_and_init_block(fb, domain, tag0, &[rec, idx_t]);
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
            let des = state.op_oml(fb, operands, 1);
            let (rec, idx) = resolve_atomic_loc(state, fb, src_loc);
            fb.oml().atomic_field_store_rel(domain, rec, idx, des);
            bind1(state, emit_val_unit(fb));
        }
        "hloml.atomic_loc_exchange" => {
            let src_loc = operands
                .first()
                .copied()
                .unwrap_or(SsaVal { id: 0, ty: val_ty });
            let des = state.op_oml(fb, operands, 1);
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
            let exp = state.op_oml(fb, operands, 1);
            let des = state.op_oml(fb, operands, 2);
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
            bind1(state, res_v);
        }
        "hloml.dls_get" => {
            let key = state.op_oml(fb, operands, 0);
            let c0 = fb.arith_const_i64(0);
            bind1(state, fb.oml().load_field(key, c0));
        }
        "hloml.dls_set" => {
            let key = state.op_oml(fb, operands, 0);
            let val = state.op_oml(fb, operands, 1);
            let c0 = fb.arith_const_i64(0);
            fb.oml().caml_modify(domain, key, c0, val);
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
            let u = emit_val_unit(fb);
            let out = fb.oml().apply_closure(domain, body, &[u]);
            fb.oml().pop_exn_trap(domain, tok);
            state.bind_res_typed(fb, results, out);
        }
        "hloml.external_call" => {
            let prim = match find_attr(attrs, "primitive") {
                Some(MlirAttr::Str(s)) => s.as_str(),
                _ => "caml_c_primitive",
            };
            let is_noalloc = matches!(
                find_attr(attrs, "noalloc"),
                Some(MlirAttr::Flag(AttrFlag::Enabled))
            );
            let c_ptr = emit_symbol_c_ptr(fb, prim);
            if is_noalloc {
                let mut ops = Vec::with_capacity(operands.len().saturating_add(1));
                ops.push(c_ptr);
                for &o in operands {
                    ops.push(state.get_oml_val(fb, o));
                }
                let res_ty = results.first().map_or(val_ty, |r| lower_type_to_oml(r.ty));
                let out = fb.emit_op1("oml.c_call_noalloc", &ops, Vec::new(), res_ty);
                bind1(state, out);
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
        _ => lower_switch_and_passthrough_op(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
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
            let scrut = state.op_oml(fb, operands, 0);
            let res_ty = results
                .first()
                .map_or(MlirType::Builtin(BuiltinScalarType::I64), |r| {
                    lower_type_to_oml(r.ty)
                });
            if res_ty == i1_ty {
                let raw = fb.oml().untag_int(scrut);
                let z0 = fb.arith_const_i64(0);
                let flag = emit_i64_ne(fb, raw, z0);
                bind1(state, flag);
            } else {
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
///
/// # Returns
/// Lowered `oml` [`FunctionSpec`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block construction.
fn lower_function_to_oml(
    fn_spec: &FunctionSpec,
    threaded_callees: &BTreeSet<String>,
) -> OlangResult<FunctionSpec> {
    let has_leading_domain = fn_spec
        .arg_types
        .first()
        .is_some_and(|&t| t == MlirType::Oml(OmlType::DomainState));

    let mut lowered_arg_types = Vec::with_capacity(fn_spec.arg_types.len().saturating_add(1));
    if !has_leading_domain {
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
    let domain = entry_args.first().copied().unwrap_or(SsaVal {
        id: 0,
        ty: MlirType::Oml(OmlType::DomainState),
    });

    let mut val_map = BTreeMap::new();
    let param_offset: usize = usize::from(!has_leading_domain);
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

    let needs_prologue_poll = function_needs_prologue_safepoint(fn_spec);
    let mut state = FnLowerState {
        domain,
        val_map,
        block_map,
        const_i64: BTreeMap::new(),
        const_hloml_int: BTreeMap::new(),
        atomic_locs: BTreeMap::new(),
        inline_slot_counter: 0,
        threaded_callees: threaded_callees.clone(),
    };

    for (b_idx, src_blk) in fn_spec.blocks.iter().enumerate() {
        let src_bid_u32 = u32::try_from(b_idx).unwrap_or(0);
        let dst_bid = state
            .block_map
            .get(&src_bid_u32)
            .copied()
            .unwrap_or(BlockId::ENTRY);
        fb.switch_to_block(dst_bid)?;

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
    for f in &module.functions {
        let already_has_domain = f
            .arg_types
            .first()
            .is_some_and(|&t| t == MlirType::Oml(OmlType::DomainState));
        if !already_has_domain {
            threaded_callees.insert(f.sym_name.clone());
        }
    }

    let mut mb = MlirModuleBuilder::new();
    for f in &module.functions {
        mb.add_function(lower_function_to_oml(f, &threaded_callees)?);
    }
    Ok(mb.finish())
}
