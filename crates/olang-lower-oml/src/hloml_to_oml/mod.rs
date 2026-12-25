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

/// Generic & flat `floatarray` allocation/access loops, stack blocks, scalar/cmp ops, and record updates.
mod arrays_and_floats;
/// Block allocation, string/immutable globals, exception/effect packets, and checked integer div/rem.
mod blocks_and_globals;
/// Mutually recursive closures, direct calls, OOP method lookup, fibers/effects, lazy, and atomics.
mod closures_and_calls;
/// Inline builtin primitives, WebAssembly host imports, `[@@noalloc]`/`[@@unboxed]` C FFI, and Murmur3 hash.
mod effects_exns_wasm;
/// Switch/passthrough lowering, RPO block ordering, entry domain binding, and `convert_hloml_to_oml` driver.
///
pub mod scalars_and_cf;

use crate::hloml_passes::find_attr;
use olang_mlir::builder::BlockId;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::LlvmIntBinOp;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OmlType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_types::BoundsCheckMode;
use olang_types::ScalarEqHint;
use olang_types::ocaml_abi::BlockTag;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

use self::blocks_and_globals::emit_alloc_and_init_block;
pub use self::scalars_and_cf::convert_hloml_to_oml;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use self::scalars_and_cf::fn_wasm_export_name;

/// Standard OCaml `Object_tag` (`248`) used for extensible exception and effect constructor slots `[name_str, oo_id]`.
const OBJECT_SLOT_TAG: i64 = 248;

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

/// Returns `true` when `ty` is a heap-boxed `hloml` scalar unboxed across `@*$unboxed` worker ABIs.
///
/// # Arguments
/// * `ty` - Inspected [`MlirType`].
///
/// # Returns
/// `true` for `!hloml.float`, `!hloml.int32`, `!hloml.int64`, and `!hloml.nativeint`.
const fn is_unboxed_worker_scalar_hloml_ty(ty: MlirType) -> bool {
    matches!(
        ty,
        MlirType::Hloml(
            HlomlType::Float | HlomlType::Int32 | HlomlType::Int64 | HlomlType::Nativeint
        )
    )
}

/// Maps an [`MlirType`] on a `@*$unboxed` scalar worker boundary into its unboxed `oml`/builtin scalar type.
///
/// # Arguments
/// * `ty` - Source `hloml` parameter or return [`MlirType`].
///
/// # Returns
/// `f64` for `!hloml.float`, `i32` for `!hloml.int32`, `i64` for `!hloml.int64`/`!hloml.nativeint`,
/// or [`lower_type_to_oml`] otherwise.
const fn lower_unboxed_worker_type_to_oml(ty: MlirType) -> MlirType {
    match ty {
        MlirType::Hloml(HlomlType::Float) => MlirType::Builtin(BuiltinScalarType::F64),
        MlirType::Hloml(HlomlType::Int32) => MlirType::Builtin(BuiltinScalarType::I32),
        MlirType::Hloml(HlomlType::Int64 | HlomlType::Nativeint) => {
            MlirType::Builtin(BuiltinScalarType::I64)
        }
        MlirType::Hloml(_) | MlirType::Oml(_) | MlirType::Builtin(_) => lower_type_to_oml(ty),
    }
}

/// Maps an `.ocmx` `unboxed_abi` token (`"f64"`, `"i32"`, `"i64"`, `"nat"`, `"val"`) to its lowered `oml` [`MlirType`].
///
/// # Arguments
/// * `tok` - Short scalar ABI tag from `unboxed_abi`.
///
/// # Returns
/// Corresponding lowered [`MlirType`].
fn parse_unboxed_abi_token_oml_ty(tok: &str) -> MlirType {
    match tok {
        "f64" => MlirType::Builtin(BuiltinScalarType::F64),
        "i32" => MlirType::Builtin(BuiltinScalarType::I32),
        "i64" | "nat" => MlirType::Builtin(BuiltinScalarType::I64),
        _ => MlirType::Oml(OmlType::Value),
    }
}

/// Discriminates `Custom_tag` (`255`) boxed integer widths tracked in [`FnLowerState::raw_custom_int_map`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CustomIntKind {
    /// 32-bit signed `int32` (`olang_custom_int32_ops`, stored sign-extended in `i64`).
    Int32,
    /// 64-bit signed `int64` (`olang_custom_int64_ops`).
    Int64,
    /// Word-sized signed `nativeint` (`olang_custom_nativeint_ops`).
    Nativeint,
}

impl CustomIntKind {
    /// Classifies `ty` into a [`CustomIntKind`] when `ty` is `!hloml.int32`, `!hloml.int64`, or `!hloml.nativeint`.
    ///
    /// # Arguments
    /// * `ty` - Inspected [`MlirType`].
    ///
    /// # Returns
    /// `Some(CustomIntKind)` for boxed integer types, else `None`.
    const fn from_hloml_ty(ty: MlirType) -> Option<Self> {
        match ty {
            MlirType::Hloml(HlomlType::Int32) => Some(Self::Int32),
            MlirType::Hloml(HlomlType::Int64) => Some(Self::Int64),
            MlirType::Hloml(HlomlType::Nativeint) => Some(Self::Nativeint),
            MlirType::Hloml(_) | MlirType::Oml(_) | MlirType::Builtin(_) => None,
        }
    }

    /// Returns the runtime custom-operations table symbol for this integer width.
    ///
    /// # Returns
    /// `"olang_custom_int32_ops"`, `"olang_custom_int64_ops"`, or `"olang_custom_nativeint_ops"`.
    const fn ops_symbol(self) -> &'static str {
        match self {
            Self::Int32 => "olang_custom_int32_ops",
            Self::Int64 => "olang_custom_int64_ops",
            Self::Nativeint => "olang_custom_nativeint_ops",
        }
    }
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
    let is_unboxed_fn = fn_spec.sym_name.ends_with("$unboxed");
    let mut boxed = BTreeSet::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            match op {
                OpKind::FuncCall { callee, args, .. } => {
                    let callee_unboxed = callee.ends_with("$unboxed");
                    for a in args {
                        if !(callee_unboxed && is_unboxed_worker_scalar_hloml_ty(a.ty)) {
                            boxed.insert(a.id);
                        }
                    }
                }
                OpKind::CfBr { args, .. } => {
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
                OpKind::CfSwitch {
                    flag,
                    default_args,
                    cases,
                    ..
                } => {
                    boxed.insert(flag.id);
                    for a in default_args {
                        boxed.insert(a.id);
                    }
                    for (_, _, c_args) in cases {
                        for a in c_args {
                            boxed.insert(a.id);
                        }
                    }
                }
                OpKind::FuncReturn { operands } => {
                    for (idx, a) in operands.iter().enumerate() {
                        let ret_unboxed = is_unboxed_fn
                            && fn_spec
                                .ret_types
                                .get(idx)
                                .copied()
                                .is_some_and(is_unboxed_worker_scalar_hloml_ty);
                        if !ret_unboxed {
                            boxed.insert(a.id);
                        }
                    }
                }
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    attrs,
                } => record_generic_boxed_val_uses(op_name, operands, results, attrs, &mut boxed),
            }
        }
    }
    boxed
}

/// Records source SSA IDs from a `Generic` `hloml` operation that require a boxed `!oml.value` representation.
///
/// # Arguments
/// * `op_name` - Generic operation name.
/// * `operands` - Operation operands.
/// * `results` - Operation results.
/// * `attrs` - Operation attributes.
/// * `boxed` - Mutable set of boxed SSA IDs.
fn record_generic_boxed_val_uses(
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
    boxed: &mut BTreeSet<u32>,
) {
    match op_name {
        "hloml.float_neg"
        | "hloml.construct_float_array"
        | "hloml.float_add"
        | "hloml.float_sub"
        | "hloml.float_mul"
        | "hloml.float_div"
        | "hloml.box_int32"
        | "hloml.box_int64"
        | "hloml.box_nativeint" => {}
        "hloml.direct_call" if find_attr(attrs, "unboxed_abi").is_some() => {
            for a in operands {
                if !is_unboxed_worker_scalar_hloml_ty(a.ty) {
                    boxed.insert(a.id);
                }
            }
        }
        "hloml.external_call" if is_unboxed_custom_int_prim_in_use_scan(attrs, operands, boxed) => {
        }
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
            if operands.first().map(|v| v.ty) == Some(MlirType::Hloml(HlomlType::FloatArray)) =>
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
    }
}

/// Checks whether an `hloml.external_call` is an inline `%int32_*`/`%int64_*`/`%nativeint_*` scalar op,
/// recording only any tagged `int` operand (`lsl`/`lsr`/`asr` shift count or `of_int` input) in `boxed`.
///
/// # Arguments
/// * `attrs` - `hloml.external_call` attributes.
/// * `operands` - `hloml.external_call` operands.
/// * `boxed` - Mutable boxed SSA ID set.
///
/// # Returns
/// `true` if handled as an inline unboxed custom-integer primitive.
fn is_unboxed_custom_int_prim_in_use_scan(
    attrs: &[(String, MlirAttr)],
    operands: &[SsaVal],
    boxed: &mut BTreeSet<u32>,
) -> bool {
    let Some(MlirAttr::Str(prim)) = find_attr(attrs, "primitive") else {
        return false;
    };
    let Some(suffix) = prim
        .strip_prefix("%int32_")
        .or_else(|| prim.strip_prefix("%int64_"))
        .or_else(|| prim.strip_prefix("%nativeint_"))
    else {
        return false;
    };
    match suffix {
        "neg" | "add" | "sub" | "mul" | "and" | "or" | "xor" | "div" | "mod" | "to_int" => true,
        "lsl" | "lsr" | "asr" => {
            if let Some(sh) = operands.get(1) {
                boxed.insert(sh.id);
            }
            true
        }
        "of_int" => {
            if let Some(src) = operands.first() {
                boxed.insert(src.id);
            }
            true
        }
        _ => false,
    }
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
                    | "hloml.read_exn_tag"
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
                    "hloml.const_float"
                    | "hloml.float_neg"
                    | "hloml.float_add"
                    | "hloml.float_sub"
                    | "hloml.float_mul"
                    | "hloml.float_div"
                    | "hloml.box_int32"
                    | "hloml.box_int64"
                    | "hloml.box_nativeint" => {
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
                OpKind::CfBr { .. }
                | OpKind::CfCondBr { .. }
                | OpKind::CfSwitch { .. }
                | OpKind::FuncReturn { .. } => {}
            }
        }
    }
    false
}

/// Map of synthesized external `func.func private` declarations `(arg_tys, ret_tys)` keyed by symbol name.
type ExtraExternDeclMap = BTreeMap<String, (Vec<MlirType>, Vec<MlirType>)>;

/// Deferred entry-block boxing action for an `@*$unboxed` worker parameter when `boxed_uses` demands a boxed copy.
enum PendingEntryBox {
    /// Entry `f64` parameter `(src_arg_id, raw_f64_ssa)`.
    Float(u32, SsaVal),
    /// Entry `i32`/`i64` custom integer parameter `(src_arg_id, kind, raw_scalar_ssa)`.
    CustomInt(u32, CustomIntKind, SsaVal),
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
    /// Mapping from source `hloml` `!hloml.{int32,int64,nativeint}` SSA IDs to `(CustomIntKind, sign_ext_i64)`.
    raw_custom_int_map: BTreeMap<u32, (CustomIntKind, SsaVal)>,
    /// Mapping from source `hloml` `!hloml.bool` SSA IDs to unboxed `i1` [`SsaVal`]s.
    raw_i1_map: BTreeMap<u32, SsaVal>,
    /// Synthesized external `func.func private` declarations for cross-module `@*$unboxed` workers.
    extra_extern_decls: ExtraExternDeclMap,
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

    /// Allocates a `Custom_tag` (`255`) block `[ops_ptr, raw_i64]` for `kind`.
    ///
    /// # Arguments
    /// * `fb` - Active [`FunctionBuilder`].
    /// * `kind` - [`CustomIntKind`] width selector.
    /// * `raw_i64` - Sign-extended `i64` payload [`SsaVal`].
    ///
    /// # Returns
    /// Allocated `!oml.value` `Custom_tag` block.
    fn alloc_custom_int_block(
        &self,
        fb: &mut FunctionBuilder,
        kind: CustomIntKind,
        raw_i64: SsaVal,
    ) -> SsaVal {
        let val_ty = MlirType::Oml(OmlType::Value);
        let sym_addr = emit_symbol_c_ptr(fb, kind.ops_symbol());
        let ops_val = cast_type(fb, sym_addr, val_ty);
        let ctag = fb.arith_const_i64(i64::from(BlockTag::Custom.to_byte()));
        let payload = cast_type(fb, raw_i64, val_ty);
        emit_alloc_and_init_block(fb, self.domain, ctag, &[ops_val, payload])
    }

    /// Records sign-extended `raw_i64` for `results[0]`, allocating a `Custom_tag` block only when `boxed_uses` requires it.
    ///
    /// # Arguments
    /// * `fb` - Active [`FunctionBuilder`].
    /// * `results` - Single-result slice.
    /// * `kind` - [`CustomIntKind`] width selector.
    /// * `raw_i64` - Sign-extended `i64` [`SsaVal`].
    fn bind_custom_int_res(
        &mut self,
        fb: &mut FunctionBuilder,
        results: &[SsaVal],
        kind: CustomIntKind,
        raw_i64: SsaVal,
    ) {
        if let Some(r0) = results.first() {
            self.raw_custom_int_map.insert(r0.id, (kind, raw_i64));
            if self.boxed_uses.contains(&r0.id) {
                let blk = self.alloc_custom_int_block(fb, kind, raw_i64);
                self.val_map.insert(r0.id, blk);
            }
        }
    }

    /// Resolves a `!hloml.{int32,int64,nativeint}` [`SsaVal`] directly as a sign-extended `i64` [`SsaVal`].
    ///
    /// # Arguments
    /// * `fb` - Active [`FunctionBuilder`].
    /// * `src` - Source `hloml` [`SsaVal`].
    /// * `sext_i32` - Whether to sign-extend bits `0..31` when loading from a boxed `Custom_tag` block.
    ///
    /// # Returns
    /// Sign-extended `i64` [`SsaVal`].
    fn get_custom_int_i64(&self, fb: &mut FunctionBuilder, src: SsaVal, sext_i32: bool) -> SsaVal {
        if let Some(&(_, raw_i64)) = self.raw_custom_int_map.get(&src.id) {
            return raw_i64;
        }
        let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
        let blk = self.get_oml_val(fb, src);
        let c1 = fb.arith_const_i64(1);
        let fld = fb.oml().load_field(blk, c1);
        let w = cast_type(fb, fld, i64_ty);
        if sext_i32 {
            let c32 = fb.arith_const_i64(32);
            let sh = emit_llvm_i64_binop(fb, LlvmIntBinOp::Shl, w, c32);
            emit_llvm_i64_binop(fb, LlvmIntBinOp::Ashr, sh, c32)
        } else {
            w
        }
    }

    /// Resolves `src` into the exact lowered argument/return [`SsaVal`] expected by `target_oml_ty`
    /// on a `@*$unboxed` scalar worker boundary.
    ///
    /// # Arguments
    /// * `fb` - Active [`FunctionBuilder`].
    /// * `src` - Source `hloml` [`SsaVal`].
    /// * `target_oml_ty` - Target `oml`/builtin scalar [`MlirType`].
    ///
    /// # Returns
    /// Lowered [`SsaVal`] of type `target_oml_ty`.
    fn get_unboxed_boundary_val(
        &self,
        fb: &mut FunctionBuilder,
        src: SsaVal,
        target_oml_ty: MlirType,
    ) -> SsaVal {
        match target_oml_ty {
            MlirType::Builtin(BuiltinScalarType::F64) => self.get_f64_val(fb, src),
            MlirType::Builtin(BuiltinScalarType::I32) => {
                let w = self.get_custom_int_i64(fb, src, true);
                fb.emit_op1(
                    "llvm.trunc",
                    &[w],
                    Vec::new(),
                    MlirType::Builtin(BuiltinScalarType::I32),
                )
            }
            MlirType::Builtin(BuiltinScalarType::I64)
                if CustomIntKind::from_hloml_ty(src.ty).is_some() =>
            {
                self.get_custom_int_i64(fb, src, false)
            }
            MlirType::Oml(OmlType::Value) => self.get_oml_val(fb, src),
            MlirType::Hloml(_) | MlirType::Oml(_) | MlirType::Builtin(_) => {
                let v = self.get_val(fb, src);
                cast_type(fb, v, target_oml_ty)
            }
        }
    }

    /// Binds the result `out` of a `@*$unboxed` scalar worker call according to `results[0].ty`.
    ///
    /// # Arguments
    /// * `fb` - Active [`FunctionBuilder`].
    /// * `results` - Call result slice.
    /// * `out` - Raw call result [`SsaVal`].
    fn bind_unboxed_worker_call_res(
        &mut self,
        fb: &mut FunctionBuilder,
        results: &[SsaVal],
        out: SsaVal,
    ) {
        let Some(&r0) = results.first() else {
            return;
        };
        if r0.ty == MlirType::Hloml(HlomlType::Float)
            && out.ty == MlirType::Builtin(BuiltinScalarType::F64)
        {
            self.bind_float_res(fb, results, out);
        } else if let Some(kind) = CustomIntKind::from_hloml_ty(r0.ty) {
            let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
            let raw_i64 = if out.ty == MlirType::Builtin(BuiltinScalarType::I32) {
                fb.emit_op1("llvm.sext", &[out], Vec::new(), i64_ty)
            } else {
                cast_type(fb, out, i64_ty)
            };
            self.bind_custom_int_res(fb, results, kind, raw_i64);
        } else {
            self.bind_res_typed(fb, results, out);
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
