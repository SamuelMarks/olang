// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `oml -> llvm` MLIR dialect conversion, inline bump allocation, GC frametables, and tail calls.
//!
//! Lowers `!oml.value` -> `i64`, `!oml.header` -> `i64`, and `!oml.domain_state` / `!oml.fiber` /
//! `!oml.c_ptr` -> `!llvm.ptr`, expands inline minor-heap bump checks (`young_ptr - byte_size >= young_limit`)
//! with cold `@olang_rt_call_gc` slow-paths, computes exact backward-dataflow GC pointer bitmaps across
//! every safepoint, `oml.c_call_gc`, and fiber switch, spills live roots to stack frame slots, emits
//! `@olang_frametable_<unit>` global descriptor tables, and preserves `tail` / `musttail` markers.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use melior::ir::{BlockLike as _, RegionLike as _, ValueLike as _};
use olang_error::{OlangError, OlangResult};
use olang_mlir::{
    DialectsRegistered, LlvmDialectBuilder, MlirEngine, PersistentMlirSession, VerifiedMlirText,
    builder::{
        AttrFlag, BuiltinScalarType, FunctionDebugInfo, FunctionSpec,
        LlvmIntBinOp as BuilderIntBinOp, MlirAttr, MlirDebugVar, MlirDebugVarKind, MlirModuleSpec,
        MlirOpLocation, MlirType, OmlType, OpKind, SsaVal, SymbolVisibility,
    },
    llvm_builder::{
        FastMathMode, LlvmColdness, LlvmFloatBinOp, LlvmFramePointer, LlvmFuncConfig,
        LlvmFuncGcStrategy, LlvmGepBounds, LlvmGlobalConfig, LlvmGlobalMutability, LlvmIcmpPred,
        LlvmLinkage, LlvmTailKind, LlvmUwTableMode,
    },
};
use olang_types::{
    BoundsCheckMode, GcLeafStatus,
    compiler::{GcRootLoweringMode, LlvmCallingConv},
    ocaml_abi::{ArbitraryRootBitmap, BlockTag},
    paths::MlirSourcePath,
};

use crate::{
    hloml_passes::find_attr,
    hloml_to_oml::fn_wasm_export_name,
    oml_passes::{collect_provable_immediates, compute_gc_leaf_set, oml_op_at},
};

/// Word offset `0` (`0` bytes) of `young_ptr` inside `#[repr(C)] CamlDomainState`.
pub const DOMAIN_YOUNG_PTR_WORD: i64 = 0;

/// Word offset `1` (`8` bytes) of `young_limit` inside `#[repr(C)] CamlDomainState`.
pub const DOMAIN_YOUNG_LIMIT_WORD: i64 = 1;

/// Word offset `2` (`16` bytes) of `young_start` inside `#[repr(C)] CamlDomainState`.
pub const DOMAIN_YOUNG_START_WORD: i64 = 2;

/// Word offset `3` (`24` bytes) of `young_end` inside `#[repr(C)] CamlDomainState`.
pub const DOMAIN_YOUNG_END_WORD: i64 = 3;

/// Word offset `6` (`48` bytes) of `exn_handler` inside `#[repr(C)] CamlDomainState`.
pub const DOMAIN_EXN_HANDLER_WORD: i64 = 6;

/// Maps an `oml` or builtin [`MlirType`] to its MLIR `llvm` dialect type string (`i64`, `!llvm.ptr`, etc.)
/// under [`GcRootLoweringMode::ShadowStackFallback`].
///
/// # Arguments
/// * `ty` - Input [`MlirType`].
///
/// # Returns
/// Canonical MLIR `llvm` dialect type string.
#[must_use]
pub const fn lower_oml_type_to_llvm_str(ty: MlirType) -> &'static str {
    match ty {
        MlirType::Oml(OmlType::DomainState | OmlType::Fiber | OmlType::CPtr)
        | MlirType::Builtin(BuiltinScalarType::LlvmPtr) => "!llvm.ptr",
        MlirType::Builtin(BuiltinScalarType::I1) => "i1",
        MlirType::Builtin(BuiltinScalarType::I8) => "i8",
        MlirType::Builtin(BuiltinScalarType::I32) => "i32",
        MlirType::Builtin(BuiltinScalarType::F64) => "f64",
        MlirType::Oml(OmlType::Value | OmlType::Header)
        | MlirType::Builtin(BuiltinScalarType::I64)
        | MlirType::Hloml(_) => "i64",
    }
}

/// Maps an `oml` or builtin [`MlirType`] to its MLIR `llvm` dialect type string under `gc_mode`
/// (`!llvm.ptr<1>` for `!oml.value` under [`GcRootLoweringMode::StatepointStackmaps`]).
///
/// # Arguments
/// * `ty` - Input [`MlirType`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
///
/// # Returns
/// Canonical MLIR `llvm` dialect type string.
#[must_use]
pub const fn lower_oml_type_to_llvm_str_with_mode(
    ty: MlirType,
    gc_mode: GcRootLoweringMode,
) -> &'static str {
    match (gc_mode, ty) {
        (
            GcRootLoweringMode::StatepointStackmaps,
            MlirType::Oml(OmlType::Value) | MlirType::Hloml(_),
        ) => "!llvm.ptr<1>",
        (
            GcRootLoweringMode::StatepointStackmaps,
            MlirType::Oml(OmlType::DomainState | OmlType::Fiber | OmlType::CPtr | OmlType::Header)
            | MlirType::Builtin(_),
        )
        | (
            GcRootLoweringMode::ShadowStackFallback | GcRootLoweringMode::WasmLinearShadowStack,
            _,
        ) => lower_oml_type_to_llvm_str(ty),
    }
}

/// Sanitizes an arbitrary unit/artifact name into a valid LLVM identifier suffix for `@olang_frametable_<unit>`.
///
/// # Arguments
/// * `raw` - Raw unit or filename string.
///
/// # Returns
/// Non-empty ASCII alphanumeric/`_` identifier suffix.
#[must_use]
pub fn sanitize_frametable_unit(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        String::from("unit")
    } else {
        trimmed.to_owned()
    }
}

/// Checks whether `sym` is a cross-module `.ocmx` direct uncurried entrypoint (`<UpperUnit>__<fn>`).
///
/// Excludes module startup and signature entrypoints (`<Unit>__entry`, `<Unit>__init`,
/// `<Unit>__interface`) which are invoked by the C/runtime startup harness via `ccc`.
///
/// # Arguments
/// * `sym` - Candidate function symbol name without leading `'@'`.
///
/// # Returns
/// `true` iff `sym` uses [`LlvmCallingConv::TailCc`] as an `.ocmx` direct entrypoint.
#[must_use]
pub fn is_ocmx_direct_tailcc_symbol(sym: &str) -> bool {
    let Some((unit_prefix, fn_suffix)) = sym.rsplit_once("__") else {
        return false;
    };
    let starts_upper = unit_prefix
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_uppercase);
    starts_upper && !fn_suffix.is_empty() && !matches!(fn_suffix, "entry" | "init" | "interface")
}

/// Whether an `oml` function symbol has an inline basic-block definition in the current module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OmlFnBodyPresence {
    /// External declaration (`blocks.is_empty()`).
    ExternalDeclaration,
    /// Defined function with at least one basic block in the current module.
    DefinedWithBody,
}

impl OmlFnBodyPresence {
    /// Classifies an `oml` function from whether its basic-block list is non-empty.
    ///
    /// # Arguments
    /// * `has_blocks` - `true` when `!f.blocks.is_empty()`.
    ///
    /// # Returns
    /// [`Self::DefinedWithBody`] if `has_blocks`, otherwise [`Self::ExternalDeclaration`].
    #[must_use]
    pub const fn from_bool(has_blocks: bool) -> Self {
        if has_blocks {
            Self::DefinedWithBody
        } else {
            Self::ExternalDeclaration
        }
    }
}

/// Selects the [`LlvmCallingConv`] for an `oml` function definition or declaration.
///
/// Intra-module defined [`SymbolVisibility::Private`] functions and exported `.ocmx`
/// `<UpperUnit>__<fn>` direct entrypoints use [`LlvmCallingConv::TailCc`]; runtime, FFI, and
/// startup entrypoints use [`LlvmCallingConv::Ccc`].
///
/// # Arguments
/// * `sym` - Function symbol name without leading `'@'`.
/// * `visibility` - [`SymbolVisibility`] of the function.
/// * `body_presence` - [`OmlFnBodyPresence`] indicating whether the function has a body in this module.
///
/// # Returns
/// Assigned [`LlvmCallingConv`].
#[must_use]
pub fn classify_oml_fn_calling_conv(
    sym: &str,
    visibility: SymbolVisibility,
    body_presence: OmlFnBodyPresence,
) -> LlvmCallingConv {
    if sym.starts_with("__olang_wtry_") {
        return LlvmCallingConv::Ccc;
    }
    if (body_presence == OmlFnBodyPresence::DefinedWithBody
        && visibility == SymbolVisibility::Private)
        || is_ocmx_direct_tailcc_symbol(sym)
    {
        LlvmCallingConv::TailCc
    } else {
        LlvmCallingConv::Ccc
    }
}

/// Resolves the [`LlvmCallingConv`] of `callee` against intra-module `fn_cconvs`.
///
/// # Arguments
/// * `callee` - Callee symbol name without leading `'@'`.
/// * `fn_cconvs` - Precomputed calling conventions for symbols in the current module.
///
/// # Returns
/// Matching [`LlvmCallingConv`].
fn resolve_callee_cconv(
    callee: &str,
    fn_cconvs: &BTreeMap<String, LlvmCallingConv>,
) -> LlvmCallingConv {
    fn_cconvs.get(callee).copied().unwrap_or_else(|| {
        if is_ocmx_direct_tailcc_symbol(callee) {
            LlvmCallingConv::TailCc
        } else {
            LlvmCallingConv::Ccc
        }
    })
}

/// Formats the MLIR `llvm.func` calling-convention prefix (`"tailcc "`, etc., or `""` for `Ccc`).
///
/// # Arguments
/// * `cconv` - [`LlvmCallingConv`] to format.
///
/// # Returns
/// Trailing-space prefix token for `llvm.func` headers.
#[must_use]
pub const fn format_func_cconv_prefix(cconv: LlvmCallingConv) -> &'static str {
    match cconv {
        LlvmCallingConv::Ccc => "",
        LlvmCallingConv::TailCc => "tailcc ",
        LlvmCallingConv::FastCc => "fastcc ",
        LlvmCallingConv::Win64Cc => "win64cc ",
    }
}

/// Formats the MLIR `llvm.call` calling-convention prefix (`" tailcc"`, etc., or `""` for `Ccc`).
///
/// # Arguments
/// * `cconv` - [`LlvmCallingConv`] to format.
///
/// # Returns
/// Leading-space prefix token placed between `llvm.call` and `tail` / `musttail` / `@callee`.
#[must_use]
pub const fn format_call_cconv_prefix(cconv: LlvmCallingConv) -> &'static str {
    match cconv {
        LlvmCallingConv::Ccc => "",
        LlvmCallingConv::TailCc => " tailcc",
        LlvmCallingConv::FastCc => " fastcc",
        LlvmCallingConv::Win64Cc => " win64cc",
    }
}

/// Exact GC frametable descriptor entry recorded at a safepoint, GC slow-path, `c_call_gc`, or fiber switch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrametableSiteEntry {
    /// 0-based function index within the lowered compilation unit.
    pub fn_index: u32,
    /// 0-based safepoint/call site index within `fn_index`.
    pub site_index: u32,
    /// Total GC stack root slots allocated in `fn_index`'s frame.
    pub num_frame_slots: u32,
    /// Arbitrary-width bitmask where bit `k` is `1` iff frame slot `k` holds a live GC-traced `!oml.value` at this site.
    pub live_root_bitmap: ArbitraryRootBitmap,
}

/// Checks whether an `oml` / `func` operation is a GC safepoint, allocating slow-path, `c_call_gc`, or fiber switch.
///
/// Calls targeting proven [`GcLeafStatus::GcLeaf`] intra-module functions (`gc_leaf_fns`) and
/// stack-frame `oml.alloc_stack_block` operations are non-safepoints.
///
/// # Arguments
/// * `op` - Candidate [`OpKind`].
/// * `static_closures` - Map of 0-capture static `oml.alloc_closure` result IDs that emit global constants.
/// * `gc_leaf_fns` - Intra-module functions proven `GcLeaf`.
/// * `immediates` - Provably `LSB == 1` immediate SSA IDs (`oml.caml_modify` storing an immediate uses leaf SATB).
///
/// # Returns
/// `true` if `op` may inspect stack roots via the garbage collector or switch continuation stacks.
fn is_gc_safepoint_op(
    op: &OpKind,
    static_closures: &BTreeMap<u32, (String, i64)>,
    gc_leaf_fns: &BTreeSet<String>,
    immediates: &BTreeSet<u32>,
) -> bool {
    match op {
        OpKind::FuncCall { callee, .. } => !gc_leaf_fns.contains(callee),
        OpKind::Generic {
            op_name,
            operands,
            results,
            attrs,
        } => match op_name.as_str() {
            "oml.alloc_closure" => !static_closures.contains_key(&oml_op_at(results, 0).id),
            "oml.caml_modify" => !immediates.contains(&oml_op_at(operands, 3).id),
            "oml.direct_call" => {
                !matches!(find_attr(attrs, "callee"), Some(MlirAttr::SymRef(c)) if gc_leaf_fns.contains(c))
            }
            "oml.c_call_noalloc" => matches!(
                find_attr(attrs, "wasm_may_gc"),
                Some(MlirAttr::Flag(AttrFlag::Enabled))
            ),
            "oml.push_exn_trap" => crate::inline_try::is_inline_cfg_trap_attrs(attrs),
            "oml.wasm_try_call"
            | "oml.poll_safepoint"
            | "oml.alloc_small"
            | "oml.alloc_shr"
            | "oml.alloc_double_array"
            | "oml.box_float"
            | "oml.alloc_fiber"
            | "oml.apply_closure"
            | "oml.c_call_gc"
            | "oml.runstack"
            | "oml.perform_switch"
            | "oml.resume_fiber"
            | "oml.discontinue_fiber"
            | "oml.reperform_unhandled" => true,
            _ => false,
        },
        OpKind::CfBr { .. }
        | OpKind::CfCondBr { .. }
        | OpKind::CfSwitch { .. }
        | OpKind::FuncReturn { .. } => false,
    }
}

/// Collects 0-capture `oml.alloc_closure` result SSA IDs whose code symbol and arity are compile-time constants.
///
/// # Arguments
/// * `fn_spec` - `oml` [`FunctionSpec`] to scan.
///
/// # Returns
/// Map from `alloc_closure` result SSA ID to `(code_symbol_name, arity)`.
fn collect_static_zero_cap_closures(fn_spec: &FunctionSpec) -> BTreeMap<u32, (String, i64)> {
    let mut const_i64: BTreeMap<u32, i64> = BTreeMap::new();
    let mut sym_casts: BTreeMap<u32, String> = BTreeMap::new();
    let mut static_closures: BTreeMap<u32, (String, i64)> = BTreeMap::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = op
            {
                let res = oml_op_at(results, 0);
                match op_name.as_str() {
                    "arith.constant" => {
                        if let Some(MlirAttr::I64(v)) = find_attr(attrs, "value") {
                            const_i64.insert(res.id, *v);
                        }
                    }
                    "builtin.unrealized_conversion_cast" => {
                        if let Some(MlirAttr::Str(sym)) = find_attr(attrs, "sym_name") {
                            sym_casts.insert(res.id, sym.clone());
                        }
                    }
                    "oml.alloc_closure" if operands.len() == 4 => {
                        let code_s = oml_op_at(operands, 2);
                        let ar_s = oml_op_at(operands, 3);
                        if let (Some(sym), Some(&arity)) =
                            (sym_casts.get(&code_s.id), const_i64.get(&ar_s.id))
                        {
                            static_closures.insert(res.id, (sym.clone(), arity));
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    static_closures
}

/// Appends candidate GC-traced `!oml.value` non-branch-argument operand IDs read by `op` into `out`.
///
/// Outgoing branch arguments on [`OpKind::CfBr`] and [`OpKind::CfCondBr`] are filtered separately
/// against successor parameter liveness via [`collect_terminator_live_branch_args`].
///
/// # Arguments
/// * `op` - Inspected [`OpKind`].
/// * `immediates` - Provably `LSB == 1` immediate SSA IDs excluded from pointer tracing.
/// * `out` - Destination set of `!oml.value` SSA IDs.
fn collect_op_traced_uses(op: &OpKind, immediates: &BTreeSet<u32>, out: &mut BTreeSet<u32>) {
    let mut record = |v: SsaVal| {
        if v.ty == MlirType::Oml(OmlType::Value) && !immediates.contains(&v.id) {
            out.insert(v.id);
        }
    };
    match op {
        OpKind::Generic { operands, .. }
        | OpKind::FuncReturn { operands }
        | OpKind::FuncCall { args: operands, .. } => {
            for &v in operands {
                record(v);
            }
        }
        OpKind::CfCondBr { cond, .. } => {
            record(*cond);
        }
        OpKind::CfSwitch { flag, .. } => {
            record(*flag);
        }
        OpKind::CfBr { .. } => {}
    }
}

/// Appends `!oml.value` branch arguments on `op` whose destination block parameter is live in
/// `live_after_args` into `out`.
///
/// # Arguments
/// * `op` - Terminator [`OpKind`] to inspect.
/// * `fn_spec` - Enclosing `oml` [`FunctionSpec`].
/// * `non_roots` - Immediate and stack-block SSA IDs excluded from pointer tracing.
/// * `live_after_args` - Per-block live sets immediately after block entry parameters are bound.
/// * `out` - Destination set of live `!oml.value` SSA IDs.
fn collect_terminator_live_branch_args(
    op: &OpKind,
    fn_spec: &FunctionSpec,
    non_roots: &BTreeSet<u32>,
    live_after_args: &BTreeMap<usize, BTreeSet<u32>>,
    out: &mut BTreeSet<u32>,
) {
    let empty = BTreeSet::new();
    let mut record_edge = |dest_idx: usize, args: &[SsaVal]| {
        let dest_params = fn_spec
            .blocks
            .get(dest_idx)
            .map_or(&[][..], |b| b.args.as_slice());
        let dest_live = live_after_args.get(&dest_idx).unwrap_or(&empty);
        for (idx, &v) in args.iter().enumerate() {
            let param_live = dest_params
                .get(idx)
                .is_none_or(|p| dest_live.contains(&p.id));
            if v.ty == MlirType::Oml(OmlType::Value) && !non_roots.contains(&v.id) && param_live {
                out.insert(v.id);
            }
        }
    };
    match op {
        OpKind::CfBr { dest, args } => {
            record_edge(usize::try_from(dest.raw()).unwrap_or(0), args);
        }
        OpKind::CfCondBr {
            true_dest,
            true_args,
            false_dest,
            false_args,
            ..
        } => {
            record_edge(usize::try_from(true_dest.raw()).unwrap_or(0), true_args);
            record_edge(usize::try_from(false_dest.raw()).unwrap_or(0), false_args);
        }
        OpKind::CfSwitch {
            default_dest,
            default_args,
            cases,
            ..
        } => {
            record_edge(
                usize::try_from(default_dest.raw()).unwrap_or(0),
                default_args,
            );
            for (_, c_dest, c_args) in cases {
                record_edge(usize::try_from(c_dest.raw()).unwrap_or(0), c_args);
            }
        }
        OpKind::Generic { .. } | OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
    }
}

/// Appends `!oml.value` result IDs defined by `op` into `out`.
///
/// # Arguments
/// * `op` - Inspected [`OpKind`].
/// * `out` - Destination set of defined SSA IDs.
fn collect_op_defs(op: &OpKind, out: &mut BTreeSet<u32>) {
    match op {
        OpKind::Generic { results, .. } | OpKind::FuncCall { results, .. } => {
            for r in results {
                out.insert(r.id);
            }
        }
        OpKind::CfBr { .. }
        | OpKind::CfCondBr { .. }
        | OpKind::CfSwitch { .. }
        | OpKind::FuncReturn { .. } => {}
    }
}

/// Map from `oml.alloc_stack_block` SSA ID to optional static `(wosize, tag)` header constants.
type StackBlockHdrMap = BTreeMap<u32, (Option<i64>, Option<i64>)>;

/// Collects stack-frame `oml.alloc_stack_block` result IDs and optional static `(opt_wosize, opt_tag)` headers,
/// along with distinct `oml.alloc_double_array` SSA IDs for LLVM alias-scope metadata.
///
/// # Arguments
/// * `fn_spec` - `oml` [`FunctionSpec`] to inspect.
///
/// # Returns
/// Pair `(stack_blocks, distinct_double_allocs)`.
fn collect_stack_blocks_and_double_allocs(fn_spec: &FunctionSpec) -> (StackBlockHdrMap, Vec<u32>) {
    let mut const_i64: BTreeMap<u32, i64> = BTreeMap::new();
    let mut static_hdrs: StackBlockHdrMap = BTreeMap::new();
    let mut stack_blocks = BTreeMap::new();
    let mut double_allocs = Vec::new();

    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = op
            {
                let res_id = oml_op_at(results, 0).id;
                match op_name.as_str() {
                    "arith.constant" => {
                        if let Some(MlirAttr::I64(v)) = find_attr(attrs, "value") {
                            const_i64.insert(res_id, *v);
                        }
                    }
                    "builtin.unrealized_conversion_cast" => {
                        let s0 = oml_op_at(operands, 0).id;
                        if let Some(&c) = const_i64.get(&s0) {
                            const_i64.insert(res_id, c);
                        }
                    }
                    "oml.tag_int" => {
                        let s0 = oml_op_at(operands, 0).id;
                        if let Some(&c) = const_i64.get(&s0) {
                            const_i64.insert(res_id, (c.wrapping_shl(1)) | 1);
                        }
                    }
                    "oml.untag_int" => {
                        let s0 = oml_op_at(operands, 0).id;
                        if let Some(&c) = const_i64.get(&s0) {
                            const_i64.insert(res_id, c >> 1);
                        }
                    }
                    "llvm.or" => {
                        let s0 = oml_op_at(operands, 0).id;
                        let s1 = oml_op_at(operands, 1).id;
                        if let (Some(&a), Some(&b)) = (const_i64.get(&s0), const_i64.get(&s1)) {
                            const_i64.insert(res_id, a | b);
                        }
                    }
                    "oml.make_header" => {
                        let wo_id = oml_op_at(operands, 0).id;
                        let tag_id = oml_op_at(operands, 1).id;
                        static_hdrs.insert(
                            res_id,
                            (
                                const_i64.get(&wo_id).copied(),
                                const_i64.get(&tag_id).copied(),
                            ),
                        );
                    }
                    "oml.alloc_stack_block" => {
                        let hdr_id = oml_op_at(operands, 0).id;
                        stack_blocks.insert(
                            res_id,
                            static_hdrs.get(&hdr_id).copied().unwrap_or((None, None)),
                        );
                    }
                    "oml.alloc_double_array" => {
                        double_allocs.push(res_id);
                    }
                    _ => {}
                }
            }
        }
    }
    (stack_blocks, double_allocs)
}

/// Per-function backward-dataflow GC root liveness and immediate-representation plan.
struct GcLivenessPlan {
    /// Provably `LSB == 1` immediate SSA IDs (`ValueRepKind::ImmediateInt63`).
    immediates: BTreeSet<u32>,
    /// Stack-allocated `oml.alloc_stack_block` SSA IDs mapped to `(opt_wosize, opt_tag)`.
    stack_blocks: BTreeMap<u32, (Option<i64>, Option<i64>)>,
    /// Distinct `oml.alloc_double_array` SSA IDs in declaration order for LLVM `noalias` metadata.
    distinct_double_allocs: Vec<u32>,
    /// Static 0-capture `oml.alloc_closure` result SSA IDs mapped to `(code_sym, arity)`.
    static_closures: BTreeMap<u32, (String, i64)>,
    /// Assigned 0-based `%gc_frame` slot (`0..64`) for each safepoint-crossing `!oml.value` SSA ID.
    root_slots: BTreeMap<u32, u32>,
    /// Live `!oml.value` SSA IDs at entry of each basic block (`block_idx -> set`).
    live_in: BTreeMap<usize, BTreeSet<u32>>,
    /// Exact live `!oml.value` root IDs across `(block_idx, op_idx)` safepoint sites.
    live_across_op: BTreeMap<(usize, usize), BTreeSet<u32>>,
}

/// Block-level `(body_uses, op_defs, arg_defs, cfg_successors)` extracted prior to backward liveness.
type BlockUseDefSucc = (
    BTreeMap<usize, BTreeSet<u32>>,
    BTreeMap<usize, BTreeSet<u32>>,
    BTreeMap<usize, BTreeSet<u32>>,
    BTreeMap<usize, Vec<usize>>,
);

/// Extracts per-block upward-exposed body uses, op definitions, block-parameter definitions, and CFG successors.
///
/// # Arguments
/// * `fn_spec` - `oml` [`FunctionSpec`].
/// * `immediates` - Provably `LSB == 1` immediate SSA IDs.
/// * `unwind_succs` - Per-block implicit inline-`try` exception-unwind `catch_blk` edges.
///
/// # Returns
/// [`BlockUseDefSucc`] tuple.
fn compute_block_use_def(
    fn_spec: &FunctionSpec,
    immediates: &BTreeSet<u32>,
    unwind_succs: &BTreeMap<usize, Vec<usize>>,
) -> BlockUseDefSucc {
    let mut block_use = BTreeMap::new();
    let mut block_op_def = BTreeMap::new();
    let mut block_arg_def = BTreeMap::new();
    let mut succs: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

    for (b_idx, blk) in fn_spec.blocks.iter().enumerate() {
        let mut arg_defs = BTreeSet::new();
        for a in &blk.args {
            arg_defs.insert(a.id);
        }
        let mut op_defs = BTreeSet::new();
        let mut uses = BTreeSet::new();
        let mut s_vec = unwind_succs.get(&b_idx).cloned().unwrap_or_default();
        for op in &blk.ops {
            let mut op_uses = BTreeSet::new();
            collect_op_traced_uses(op, immediates, &mut op_uses);
            for u in op_uses {
                if !op_defs.contains(&u) {
                    uses.insert(u);
                }
            }
            collect_op_defs(op, &mut op_defs);
            match op {
                OpKind::CfBr { dest, .. } => {
                    s_vec.push(usize::try_from(dest.raw()).unwrap_or(0));
                }
                OpKind::CfCondBr {
                    true_dest,
                    false_dest,
                    ..
                } => {
                    s_vec.push(usize::try_from(true_dest.raw()).unwrap_or(0));
                    s_vec.push(usize::try_from(false_dest.raw()).unwrap_or(0));
                }
                OpKind::CfSwitch {
                    default_dest,
                    cases,
                    ..
                } => {
                    s_vec.push(usize::try_from(default_dest.raw()).unwrap_or(0));
                    for (_, c_dest, _) in cases {
                        s_vec.push(usize::try_from(c_dest.raw()).unwrap_or(0));
                    }
                }
                OpKind::Generic { .. } | OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
            }
        }
        block_use.insert(b_idx, uses);
        block_op_def.insert(b_idx, op_defs);
        block_arg_def.insert(b_idx, arg_defs);
        succs.insert(b_idx, s_vec);
    }
    (block_use, block_op_def, block_arg_def, succs)
}

/// Computes exact backward-dataflow liveness of GC-traced `!oml.value` roots across all safepoints in `fn_spec`.
///
/// Under [`GcRootLoweringMode::StatepointStackmaps`], `root_slots` is empty because LLVM 23's
/// `RewriteStatepointsForGC` pass materializes stackmap spills directly from `ptr addrspace(1)` SSA liveness.
///
/// # Arguments
/// * `fn_spec` - `oml` [`FunctionSpec`] to analyze.
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `gc_leaf_fns` - Intra-module functions proven `GcLeaf`.
///
/// # Returns
/// [`GcLivenessPlan`] with immediate set, stack blocks, root slot assignments, and per-safepoint live sets.
fn analyze_gc_liveness(
    fn_spec: &FunctionSpec,
    gc_mode: GcRootLoweringMode,
    gc_leaf_fns: &BTreeSet<String>,
) -> GcLivenessPlan {
    let immediates = collect_provable_immediates(fn_spec);
    let (stack_blocks, distinct_double_allocs) = collect_stack_blocks_and_double_allocs(fn_spec);
    let static_closures = collect_static_zero_cap_closures(fn_spec);
    let has_inline_trap = crate::inline_try::fn_has_inline_cfg_trap(fn_spec);
    if (gc_mode == GcRootLoweringMode::StatepointStackmaps && !has_inline_trap)
        || (gc_mode == GcRootLoweringMode::WasmLinearShadowStack
            && gc_leaf_fns.contains(&fn_spec.sym_name))
    {
        return GcLivenessPlan {
            immediates,
            stack_blocks,
            distinct_double_allocs,
            static_closures,
            root_slots: BTreeMap::new(),
            live_in: BTreeMap::new(),
            live_across_op: BTreeMap::new(),
        };
    }
    let trap_cfg = crate::inline_try::compute_inline_trap_cfg_info(fn_spec);
    let mut non_roots = immediates.clone();
    non_roots.extend(stack_blocks.keys().copied());
    let num_blocks = fn_spec.blocks.len();
    let (block_use, block_op_def, block_arg_def, succs) =
        compute_block_use_def(fn_spec, &non_roots, &trap_cfg.unwind_succs);

    let mut live_after_args: BTreeMap<usize, BTreeSet<u32>> = BTreeMap::new();
    let mut live_in: BTreeMap<usize, BTreeSet<u32>> = BTreeMap::new();
    let mut live_out: BTreeMap<usize, BTreeSet<u32>> = BTreeMap::new();
    for b_idx in 0..num_blocks {
        live_after_args.insert(b_idx, BTreeSet::new());
        live_in.insert(b_idx, BTreeSet::new());
        live_out.insert(b_idx, BTreeSet::new());
    }
    loop {
        let mut changed = false;
        for (b_idx, blk) in fn_spec.blocks.iter().enumerate().rev() {
            let mut new_out = BTreeSet::new();
            for &s_idx in succs.get(&b_idx).into_iter().flatten() {
                for &v in live_in.get(&s_idx).into_iter().flatten() {
                    new_out.insert(v);
                }
            }
            for op in &blk.ops {
                collect_terminator_live_branch_args(
                    op,
                    fn_spec,
                    &non_roots,
                    &live_after_args,
                    &mut new_out,
                );
            }
            let mut new_after = block_use.get(&b_idx).cloned().unwrap_or_default();
            let op_defs = block_op_def.get(&b_idx);
            for v in &new_out {
                if op_defs.is_none_or(|d| !d.contains(v)) {
                    new_after.insert(*v);
                }
            }
            let arg_defs = block_arg_def.get(&b_idx);
            let new_in: BTreeSet<u32> = new_after
                .iter()
                .copied()
                .filter(|v| arg_defs.is_none_or(|d| !d.contains(v)))
                .collect();
            if live_out.get(&b_idx) != Some(&new_out)
                || live_after_args.get(&b_idx) != Some(&new_after)
            {
                live_out.insert(b_idx, new_out);
                live_after_args.insert(b_idx, new_after);
                live_in.insert(b_idx, new_in);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let (root_slots, live_across_op) = collect_safepoint_root_spills(
        fn_spec,
        &live_out,
        &non_roots,
        &static_closures,
        gc_leaf_fns,
    );

    GcLivenessPlan {
        immediates,
        stack_blocks,
        distinct_double_allocs,
        static_closures,
        root_slots,
        live_in,
        live_across_op,
    }
}

/// Pair `(root_slots, live_across_op)` produced by [`collect_safepoint_root_spills`].
type SafepointRootSpills = (BTreeMap<u32, u32>, BTreeMap<(usize, usize), BTreeSet<u32>>);

/// Checks whether `op` at `op_idx` in `ops` is a retired tail-position call (`trap_depth == 0`)
/// that unlinks `CamlDomainState::local_roots` before transferring control to the callee.
///
/// # Arguments
/// * `ops` - Block [`OpKind`] slice.
/// * `op_idx` - 0-based index of `op` in `ops`.
/// * `op` - Candidate [`OpKind`].
/// * `fn_has_exn_trap` - Whether the enclosing function pushes any `oml.push_exn_trap` frames.
///
/// # Returns
/// `true` when the caller frame's `local_roots` entry is already popped prior to `op`.
fn is_retired_tail_call_op(
    ops: &[OpKind],
    op_idx: usize,
    op: &OpKind,
    fn_has_exn_trap: bool,
) -> bool {
    if fn_has_exn_trap {
        return false;
    }
    match op {
        OpKind::FuncCall { results, .. } => {
            check_tail_position(ops, op_idx, results.first().copied(), 0) == AttrFlag::Enabled
        }
        OpKind::Generic {
            op_name,
            operands,
            results,
            ..
        } => {
            let is_eligible_call = op_name == "oml.direct_call"
                || (op_name == "oml.apply_closure"
                    && (1..=4).contains(&operands.len().saturating_sub(2)));
            is_eligible_call
                && check_tail_position(ops, op_idx, results.first().copied(), 0)
                    == AttrFlag::Enabled
        }
        OpKind::CfBr { .. }
        | OpKind::CfCondBr { .. }
        | OpKind::CfSwitch { .. }
        | OpKind::FuncReturn { .. } => false,
    }
}

/// Assigns compact `%gc_frame` slots and computes exact live-across-safepoint root sets.
///
/// # Arguments
/// * `fn_spec` - Canonicalized [`FunctionSpec`].
/// * `live_out` - Per-block live-out root sets.
/// * `non_roots` - Immediate and stack-block SSA IDs excluded from GC root spilling.
/// * `static_closures` - Static 0-capture closure map.
/// * `gc_leaf_fns` - Intra-module `GcLeaf` function symbols.
///
/// # Returns
/// [`SafepointRootSpills`] pair.
fn collect_safepoint_root_spills(
    fn_spec: &FunctionSpec,
    live_out: &BTreeMap<usize, BTreeSet<u32>>,
    non_roots: &BTreeSet<u32>,
    static_closures: &BTreeMap<u32, (String, i64)>,
    gc_leaf_fns: &BTreeSet<String>,
) -> SafepointRootSpills {
    let mut live_across_op: BTreeMap<(usize, usize), BTreeSet<u32>> = BTreeMap::new();
    let mut all_spilled_ids: BTreeSet<u32> = BTreeSet::new();
    let fn_has_exn_trap = fn_spec.blocks.iter().any(|b| {
        b.ops.iter().any(|o| {
            matches!(
                o,
                OpKind::Generic { op_name, .. } if op_name == "oml.push_exn_trap"
            )
        })
    });

    for (b_idx, blk) in fn_spec.blocks.iter().enumerate() {
        let mut cur_live = live_out.get(&b_idx).cloned().unwrap_or_default();
        let mut pending_anchor: BTreeSet<u32> = BTreeSet::new();

        for (op_idx, op) in blk.ops.iter().enumerate().rev() {
            let mut op_defs = BTreeSet::new();
            collect_op_defs(op, &mut op_defs);
            for d in &op_defs {
                cur_live.remove(d);
            }
            if let OpKind::Generic {
                op_name, operands, ..
            } = op
                && op_name == "oml.frametable_anchor"
            {
                for v in operands {
                    if v.ty == MlirType::Oml(OmlType::Value) && !non_roots.contains(&v.id) {
                        pending_anchor.insert(v.id);
                    }
                }
            }
            if is_retired_tail_call_op(&blk.ops, op_idx, op, fn_has_exn_trap) {
                pending_anchor.clear();
            } else if is_gc_safepoint_op(op, static_closures, gc_leaf_fns, non_roots) {
                let mut site_roots = cur_live.clone();
                site_roots.extend(pending_anchor.iter().copied());
                pending_anchor.clear();
                if matches!(
                    op,
                    OpKind::Generic { op_name, .. } if op_name == "oml.alloc_closure"
                ) {
                    collect_op_traced_uses(op, non_roots, &mut site_roots);
                }
                for &rid in &site_roots {
                    all_spilled_ids.insert(rid);
                }
                live_across_op.insert((b_idx, op_idx), site_roots);
            }
            collect_op_traced_uses(op, non_roots, &mut cur_live);
        }
    }

    let mut root_slots = BTreeMap::new();
    for (slot_idx, ssa_id) in all_spilled_ids.into_iter().enumerate() {
        root_slots.insert(ssa_id, u32::try_from(slot_idx).unwrap_or(0));
    }
    (root_slots, live_across_op)
}

/// Whether an external C/runtime declaration can trigger a GC collection or fiber switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GcLeafAttr {
    /// Call may trigger minor/major GC or fiber context switch (requires `gc.statepoint`).
    MayCollect,
    /// Leaf runtime helper guaranteed never to allocate, collect, or relocate pointers (`"gc-leaf-function"`).
    LeafNoGc,
}

/// Signature of an external runtime, `.ocmx`, or C/Wasm helper declared via `llvm.func @name(...)`.
struct ExternFnSig {
    /// Parameter LLVM type strings.
    params: Vec<&'static str>,
    /// Optional return LLVM type string (`None` for `void`).
    ret: Option<&'static str>,
    /// GC safepoint classification for LLVM `"statepoint-example"`.
    leaf: GcLeafAttr,
    /// Calling convention of the external symbol.
    cconv: LlvmCallingConv,
    /// Optional `(wasm_import_module, wasm_import_name)` passthrough pair for `[@@wasm_import]`.
    wasm_import: Option<(String, String)>,
}

/// Bit 62 of `closinfo` (`Field(clos, 1)`) certifying the uniform `(ds, clos_ptr, arg_0..arg_{N-1})` closure ABI.
const UNIFORM_CLOS_ABI_TAG_I64: i64 = 1_i64 << 62;

/// Mask over `closinfo` selecting [`UNIFORM_CLOS_ABI_TAG_I64`], exact 32-bit `arity` (`bits 1..=32`),
/// and immediate tag bit `0`, while ignoring `Infix_tag` `env_start` (`bits 33..=61`).
const UNIFORM_CLOS_ARITY_MASK_I64: i64 = UNIFORM_CLOS_ABI_TAG_I64 | (0xFFFF_FFFF_i64 << 1) | 1;

/// Pinned intra-basic-block SSA nursery cursor `(young_ptr, young_limit)` avoiding redundant `ds[0..1]`
/// loads and stores across consecutive inline bump-allocation clusters.
#[derive(Clone, Debug)]
struct NurseryCursorCache {
    /// Textual SSA name of the `%domain` (`!llvm.ptr`) supplying this nursery cursor.
    ds_name: String,
    /// Current bump cursor `young_ptr` (`i64`) SSA name.
    young_ptr: String,
    /// Current `young_limit` (`i64`) SSA name.
    young_limit: String,
}

/// Generated `@__olang_cshim_<target>` / `@__olang_ushim_<target>` closure or function-pointer shim descriptor.
struct ClosureShimSpec {
    /// Generated `@__olang_cshim_<target>` symbol name.
    shim_sym: String,
    /// Target function symbol name.
    target_sym: String,
    /// Lowered parameter LLVM types of `target_sym`.
    params: Vec<&'static str>,
    /// Optional lowered return LLVM type of `target_sym`.
    ret: Option<&'static str>,
    /// Interprocedural [`GcLeafStatus`] of `target_sym`.
    leaf_status: GcLeafStatus,
    /// Optional uniform closure layout `(arity, num_caps, rel_env_start)` loading `num_caps` fields from `clos_ptr`.
    uniform_layout: Option<(usize, usize, i64)>,
    /// Calling convention of `target_sym`.
    target_cconv: LlvmCallingConv,
}

/// Module-wide accumulator for external `llvm.mlir.global`, `llvm.func`, and frametable entries.
struct ModuleEmitCtx {
    /// Functions defined or pre-declared in the input `MlirModuleSpec` (`sym -> (param_tys, ret_ty)`).
    module_fns: BTreeMap<String, (Vec<&'static str>, Option<&'static str>)>,
    /// Assigned [`LlvmCallingConv`] for each symbol in `module_fns`.
    fn_cconvs: BTreeMap<String, LlvmCallingConv>,
    /// Referenced external runtime/FFI/`.ocmx` functions (`sym -> ExternFnSig`).
    extern_fns: BTreeMap<String, ExternFnSig>,
    /// First-use insertion order of `extern_fns` keys.
    extern_fn_order: Vec<String>,
    /// Referenced external constant block globals (`@sym` not in `module_fns`).
    extern_globals: BTreeSet<String>,
    /// Internal static OCaml `String_tag` (`252`) constant blocks (`sym -> utf8_text`).
    string_globals: BTreeMap<String, String>,
    /// Internal static read-only per-class method dispatch tables (`vtable_sym -> [(static_clos_sym, tag_hash)]`).
    vtable_globals: BTreeMap<String, Vec<(String, i64)>>,
    /// Module-private 2-word `{ i64 last_vtable, i64 cached_closure }` inline method cache globals.
    method_cache_globals: Vec<String>,
    /// Module-private static 0-capture `Closure_tag` globals `(global_sym, code_sym, arity)`.
    static_closures: Vec<(String, String, i64)>,
    /// Deduplicated `ccc`-to-`tailcc` closure entry shims keyed by `target_sym`.
    closure_shims: BTreeMap<String, ClosureShimSpec>,
    /// Collected GC frametable descriptor entries across all functions in the unit.
    frametable_sites: Vec<FrametableSiteEntry>,
}

impl ModuleEmitCtx {
    /// Registers an external GC-capable runtime helper (`Ccc`) if not already defined in `module_fns`.
    ///
    /// # Arguments
    /// * `sym` - Runtime symbol name.
    /// * `params` - Parameter LLVM dialect type slice.
    /// * `ret` - Optional return LLVM dialect type.
    fn require_rt_fn(&mut self, sym: &str, params: &[&'static str], ret: Option<&'static str>) {
        self.register_extern_fn(
            sym,
            params,
            ret,
            GcLeafAttr::MayCollect,
            LlvmCallingConv::Ccc,
        );
    }

    /// Registers a non-allocating leaf runtime/FFI helper (`Ccc`, `"gc-leaf-function"` under statepoints).
    ///
    /// # Arguments
    /// * `sym` - External symbol name.
    /// * `params` - Parameter LLVM dialect type slice.
    /// * `ret` - Optional return LLVM dialect type.
    fn require_leaf_rt_fn(
        &mut self,
        sym: &str,
        params: &[&'static str],
        ret: Option<&'static str>,
    ) {
        self.register_extern_fn(sym, params, ret, GcLeafAttr::LeafNoGc, LlvmCallingConv::Ccc);
    }

    /// Inserts `sym` into `extern_fns` with explicit `cconv` when absent from `module_fns`.
    ///
    /// # Arguments
    /// * `sym` - External symbol name.
    /// * `params` - Parameter LLVM dialect type slice.
    /// * `ret` - Optional return LLVM dialect type.
    /// * `leaf` - [`GcLeafAttr`] classification.
    /// * `cconv` - [`LlvmCallingConv`] of `sym`.
    fn register_extern_fn(
        &mut self,
        sym: &str,
        params: &[&'static str],
        ret: Option<&'static str>,
        leaf: GcLeafAttr,
        cconv: LlvmCallingConv,
    ) {
        self.register_extern_fn_full(sym, params, ret, leaf, cconv, None);
    }

    /// Inserts `sym` into `extern_fns` with optional `(wasm_import_module, wasm_import_name)` passthrough.
    ///
    /// # Arguments
    /// * `sym` - External symbol name.
    /// * `params` - Parameter LLVM dialect type slice.
    /// * `ret` - Optional return LLVM dialect type.
    /// * `leaf` - [`GcLeafAttr`] classification.
    /// * `cconv` - [`LlvmCallingConv`] of `sym`.
    /// * `wasm_import` - Optional `(module, name)` pair from `[@@wasm_import]`.
    fn register_extern_fn_full(
        &mut self,
        sym: &str,
        params: &[&'static str],
        ret: Option<&'static str>,
        leaf: GcLeafAttr,
        cconv: LlvmCallingConv,
        wasm_import: Option<(String, String)>,
    ) {
        if !self.module_fns.contains_key(sym) {
            if !self.extern_fns.contains_key(sym) {
                self.extern_fn_order.push(sym.to_owned());
            }
            self.extern_fns
                .entry(sym.to_owned())
                .and_modify(|existing| {
                    if leaf == GcLeafAttr::MayCollect {
                        existing.leaf = GcLeafAttr::MayCollect;
                    }
                    if existing.wasm_import.is_none() {
                        existing.wasm_import.clone_from(&wasm_import);
                    }
                })
                .or_insert_with(|| ExternFnSig {
                    params: params.to_vec(),
                    ret,
                    leaf,
                    cconv,
                    wasm_import,
                });
        }
    }

    /// Synthesizes or reuses an `internal` `ccc` entry shim `@__olang_cshim_<sym>` forwarding 1-to-1 to
    /// an intra-module `tailcc` function `sym` for raw function-pointer addresses (`const_block_global`).
    ///
    /// # Arguments
    /// * `sym` - Intra-module `tailcc` function symbol in `self.module_fns`.
    /// * `gc_leaf_fns` - Intra-module `GcLeaf` function set.
    ///
    /// # Returns
    /// Synthesized `@__olang_cshim_<sym>` (or `@__olang_fpshim_<sym>`) symbol name.
    fn ensure_ccc_shim_for_module_fn(
        &mut self,
        sym: &str,
        gc_leaf_fns: &BTreeSet<String>,
    ) -> String {
        let key = format!("fp:{sym}");
        if let Some(existing) = self.closure_shims.get(&key) {
            return existing.shim_sym.clone();
        }
        let default_sym = format!("__olang_cshim_{sym}");
        let name_taken = self
            .closure_shims
            .values()
            .any(|s| s.shim_sym == default_sym);
        let shim_sym = if name_taken {
            format!("__olang_fpshim_{sym}")
        } else {
            default_sym
        };
        let (params, ret) = self.module_fns.get(sym).cloned().unwrap_or_default();
        let leaf_status = if gc_leaf_fns.contains(sym) {
            GcLeafStatus::GcLeaf
        } else {
            GcLeafStatus::MayTriggerGc
        };
        let target_cconv = resolve_callee_cconv(sym, &self.fn_cconvs);
        self.closure_shims.insert(
            key,
            ClosureShimSpec {
                shim_sym: shim_sym.clone(),
                target_sym: sym.to_owned(),
                params,
                ret,
                leaf_status,
                uniform_layout: None,
                target_cconv,
            },
        );
        shim_sym
    }

    /// Synthesizes or reuses an `internal` `ccc` uniform closure `code_ptr` shim
    /// `(%ds: !llvm.ptr, %clos: val_ty, %arg_0: val_ty, ..., %arg_{arity-1}: val_ty) -> val_ty`
    /// loading `num_caps` environment fields from `%clos[rel_env_start..]` inside the callee.
    ///
    /// # Arguments
    /// * `sym` - Target intra-module or external `.ocmx` function symbol.
    /// * `layout` - `(arity, num_caps, rel_env_start)` closure layout descriptor.
    /// * `val_ty` - Active boxed value LLVM type (`"!llvm.ptr<1>"` or `"i64"`).
    /// * `gc_leaf_fns` - Intra-module `GcLeaf` function set.
    ///
    /// # Returns
    /// `Some(shim_sym)` when `sym` is a valid OCaml closure target matching `layout`, else `None`.
    fn try_ensure_uniform_closure_shim(
        &mut self,
        sym: &str,
        layout: (i64, usize, i64),
        val_ty: &'static str,
        gc_leaf_fns: &BTreeSet<String>,
    ) -> Option<String> {
        let (arity, num_caps, rel_env_start) = layout;
        let arity_usz = usize::try_from(arity.max(1)).unwrap_or(1);
        let total_params = 1_usize.saturating_add(num_caps).saturating_add(arity_usz);
        let key = format!("u:{sym}:{arity_usz}:{num_caps}:{rel_env_start}");
        if let Some(existing) = self.closure_shims.get(&key) {
            return Some(existing.shim_sym.clone());
        }
        let (params, ret, leaf_status, target_cconv) =
            if let Some((m_params, m_ret)) = self.module_fns.get(sym).cloned() {
                if m_params.len() != total_params
                    || m_params.first() != Some(&"!llvm.ptr")
                    || m_ret.is_none()
                {
                    return None;
                }
                let leaf = if gc_leaf_fns.contains(sym) {
                    GcLeafStatus::GcLeaf
                } else {
                    GcLeafStatus::MayTriggerGc
                };
                let cc = resolve_callee_cconv(sym, &self.fn_cconvs);
                (m_params, m_ret, leaf, cc)
            } else if is_ocmx_direct_tailcc_symbol(sym) {
                let mut ext_params = Vec::with_capacity(total_params);
                ext_params.push("!llvm.ptr");
                ext_params.resize(total_params, val_ty);
                self.register_extern_fn(
                    sym,
                    &ext_params,
                    Some(val_ty),
                    GcLeafAttr::MayCollect,
                    LlvmCallingConv::TailCc,
                );
                (
                    ext_params,
                    Some(val_ty),
                    GcLeafStatus::MayTriggerGc,
                    LlvmCallingConv::TailCc,
                )
            } else {
                return None;
            };

        let default_sym = format!("__olang_cshim_{sym}");
        let name_taken = self
            .closure_shims
            .values()
            .any(|s| s.shim_sym == default_sym);
        let shim_sym = if name_taken {
            format!("__olang_ushim_{sym}_a{arity_usz}_c{num_caps}_e{rel_env_start}")
        } else {
            default_sym
        };
        self.closure_shims.insert(
            key,
            ClosureShimSpec {
                shim_sym: shim_sym.clone(),
                target_sym: sym.to_owned(),
                params,
                ret,
                leaf_status,
                uniform_layout: Some((arity_usz, num_caps, rel_env_start)),
                target_cconv,
            },
        );
        Some(shim_sym)
    }
    /// Allocates a fresh module-private 2-word inline method cache global symbol.
    ///
    /// # Returns
    /// Fresh `@__olang_method_cache_<idx>` symbol identifier.
    fn alloc_method_cache_global(&mut self) -> String {
        let idx = self.method_cache_globals.len();
        let sym = format!("__olang_method_cache_{idx}");
        self.method_cache_globals.push(sym.clone());
        sym
    }

    /// Allocates or reuses a module-private static 0-capture `Closure_tag` constant global symbol.
    ///
    /// # Arguments
    /// * `code_sym` - Target compiled code function symbol.
    /// * `arity` - Closure parameter arity (including optional uniform ABI tag bit).
    ///
    /// # Returns
    /// `@__olang_static_clos_<idx>` symbol identifier.
    fn alloc_static_closure_global(&mut self, code_sym: String, arity: i64) -> String {
        if let Some((existing, _, _)) = self
            .static_closures
            .iter()
            .find(|(_, c, a)| c == &code_sym && *a == arity)
        {
            return existing.clone();
        }
        let idx = self.static_closures.len();
        let sym = format!("__olang_static_clos_{idx}");
        self.static_closures.push((sym.clone(), code_sym, arity));
        sym
    }
}

/// Per-function textual `llvm` dialect emitter state.
struct FnEmitState {
    /// Enclosing function symbol name (for self-tail-call loop detection).
    fn_sym: String,
    /// Calling convention of the enclosing function (`Ccc` vs `TailCc`).
    fn_cconv: LlvmCallingConv,
    /// Active GC root lowering strategy.
    gc_mode: GcRootLoweringMode,
    /// 0-based function index in the compilation unit.
    fn_index: u32,
    /// Lowered LLVM return type of the enclosing function (`None` for void).
    fn_ret_ty: Option<&'static str>,
    /// Lowered LLVM parameter types of the enclosing function.
    fn_param_tys: Vec<&'static str>,
    /// Monotonic counter for minting fresh `%vN` SSA names.
    next_tmp: u32,
    /// Monotonic counter for minting fresh `^spN` inline fast/slow blocks.
    next_aux_blk: u32,
    /// Monotonic safepoint site counter within this function.
    next_site_idx: u32,
    /// Mapping from `oml` `SsaVal.id` to its original dominating textual `%name` definition.
    ssa_names: BTreeMap<u32, String>,
    /// Intra-block reloaded `%name` overrides populated after a GC safepoint in the active block.
    block_reloaded_names: BTreeMap<u32, String>,
    /// Actual lowered MLIR `llvm` dialect type of each defined `SsaVal.id` (`"i64"` vs `"!llvm.ptr<1>"`, etc.).
    ssa_actual_tys: BTreeMap<u32, &'static str>,
    /// Known static `(sym_name)` origin of `!oml.c_ptr` values (`ssa_id -> sym_name`).
    known_c_syms: BTreeMap<u32, String>,
    /// Unwrapped original target function symbol (`ssa_id -> orig_sym`) before any shim wrapping.
    orig_fn_syms: BTreeMap<u32, String>,
    /// `!oml.c_ptr` SSA IDs consumed exclusively as `operands[2]` of `oml.alloc_closure`.
    closure_only_c_ptrs: BTreeSet<u32>,
    /// Active intra-block nursery bump-allocation cursor `(young_ptr, young_limit)`.
    nursery_cache: Option<NurseryCursorCache>,
    /// Optional `(ds_ssa_id, alloca_slot_ptr)` refreshing `%ds` from TLS after fiber switches.
    domain_reload_slot: Option<(u32, String)>,
    /// Cached reloaded `%ds` `!llvm.ptr` within the active basic block when `domain_reload_slot` is set.
    active_block_ds: Option<String>,
    /// Known static `i64` constants (`ssa_id -> i64`).
    const_i64: BTreeMap<u32, i64>,
    /// Known static `(wosize, tag)` headers (`hdr_ssa_id -> (wosize, tag)`).
    static_headers: BTreeMap<u32, (i64, i64)>,
    /// Hoisted entry-block stack `alloca` pointers (`stack_blk_id -> (base_ptr, payload_ptr)`).
    stack_block_ptrs: BTreeMap<u32, (String, String)>,
    /// Distinct local `alloc_double_array` alias-scope index map (`ssa_id -> scope_idx`).
    alloc_alias_scopes: BTreeMap<u32, usize>,
    /// Total number of distinct local `alloc_double_array` alias scopes in this function.
    total_alias_scopes: usize,
    /// Intra-module functions proven `GcLeaf`.
    gc_leaf_fns: BTreeSet<String>,
    /// Precomputed `%gc_frame` element pointer `%tN` per rooted `oml` SSA ID (`ssa_id -> slot_ptr`).
    root_slot_ptrs: BTreeMap<u32, String>,
    /// Optional `(lr_field_ptr, prev_lr_val)` restoring `CamlDomainState::local_roots` on exit.
    local_roots_restore: Option<(String, String)>,
    /// Deferred `WasmLinearShadowStack` `CamlRootsBlock` header link sunk past a safepoint-free exit path.
    deferred_wasm_link: Option<DeferredWasmRootsLink>,
    /// Dominating work-subgraph `(work_sub_blocks, lr_field_ptr, prev_lr_val)` gating sunk Wasm `local_roots` restore.
    wasm_sunk_restore: Option<(BTreeSet<usize>, String, String)>,
    /// Optional `%ds` `!llvm.ptr` already fetched via `@caml_domain_state_ptr` during frame setup.
    cached_domain_state_ptr: Option<String>,
    /// Optional hoisted entry-block `!llvm.ptr` scratch buffer for `apply_n` and `c_call_gc`.
    scratch_arg_buf: Option<String>,
    /// Optional parameter types of `^tail_loop_header` (excluding leading `%arg0` domain pointer).
    tail_loop_param_tys: Option<Vec<&'static str>>,
    /// Set when a self-recursive `musttail` call has already emitted `llvm.br ^tail_loop_header(...)`.
    emitted_self_tail_br: bool,
    /// Whether `clear_all_active_roots` has already emitted exit cleanup in the current block.
    roots_popped_in_block: bool,
    /// Rooted `oml` SSA IDs whose `%gc_frame` slot may currently hold a non-zero pointer.
    active_root_ids: BTreeSet<u32>,
    /// Rooted `oml` SSA IDs needing lazy reload from `%gc_frame` after a safepoint or block entry.
    dirty_roots: BTreeSet<u32>,
    /// Active `push_exn_trap` depth (`> 0` disables tail-call marking while trap frame is live).
    active_trap_depth: u32,
    /// Per-block entry inline trap depths from [`crate::inline_try::InlineTrapCfgInfo`].
    entry_trap_depths: BTreeMap<usize, u32>,
    /// Whether this function uses `%gc_frame` + `ds->local_roots` under `StatepointStackmaps` for inline `setjmp` safety.
    uses_local_roots_shadow: bool,
    /// Hoisted entry-block `[env_words x i64]` `llvm.alloca` buffers for outlined `WebAssembly` `try` calls (`call_id -> ptr`).
    wasm_try_env_ptrs: BTreeMap<i64, String>,
    /// Active `^bb0` branch target redirected to `^wasm_roots_prehdr` when `work_block_idx` is a loop header.
    wasm_preheader_target: Option<usize>,
    /// Accumulated emitted lines for the current function body.
    lines: Vec<String>,
}

impl FnEmitState {
    /// Returns the lowered MLIR `llvm` dialect type for boxed `!oml.value` slots (`"!llvm.ptr<1>"` or `"i64"`).
    ///
    /// # Returns
    /// `"!llvm.ptr<1>"` under [`GcRootLoweringMode::StatepointStackmaps`], or `"i64"` under `ShadowStackFallback`.
    const fn val_ty(&self) -> &'static str {
        match self.gc_mode {
            GcRootLoweringMode::StatepointStackmaps => "!llvm.ptr<1>",
            GcRootLoweringMode::ShadowStackFallback | GcRootLoweringMode::WasmLinearShadowStack => {
                "i64"
            }
        }
    }

    /// Returns `" volatile"` when `%gc_frame` shadow-stack spilling is active, or `""` otherwise.
    ///
    /// # Returns
    /// Memory load/store volatility modifier slice.
    const fn volatile_kw(&self) -> &'static str {
        if self.uses_local_roots_shadow {
            return " volatile";
        }
        match self.gc_mode {
            GcRootLoweringMode::ShadowStackFallback => " volatile",
            GcRootLoweringMode::StatepointStackmaps | GcRootLoweringMode::WasmLinearShadowStack => {
                ""
            }
        }
    }

    /// Formats `{alignment = 8 : i64}` (plus LLVM `alias_scopes` / `noalias_scopes` when `>= 2`
    /// distinct local `alloc_double_array` buffers exist in this function) for `f64` loads/stores.
    ///
    /// # Arguments
    /// * `arr_id` - Base float array SSA ID.
    ///
    /// # Returns
    /// MLIR `llvm` attribute dictionary text.
    fn format_float_mem_attrs(&self, arr_id: u32) -> String {
        if self.total_alias_scopes >= 2
            && let Some(&my_scope) = self.alloc_alias_scopes.get(&arr_id)
        {
            let dom = format!(
                "#llvm.alias_scope_domain<id = \"olang_dom_{}\">",
                self.fn_index
            );
            let mine = format!("#llvm.alias_scope<id = \"olang_s{my_scope}\", domain = {dom}>");
            let mut others = Vec::with_capacity(self.total_alias_scopes.saturating_sub(1));
            for idx in 0..self.total_alias_scopes {
                if idx != my_scope {
                    others.push(format!(
                        "#llvm.alias_scope<id = \"olang_s{idx}\", domain = {dom}>"
                    ));
                }
            }
            format!(
                "{{alias_scopes = [{mine}], alignment = 8 : i64, noalias_scopes = [{}]}}",
                others.join(", ")
            )
        } else {
            String::from("{alignment = 8 : i64}")
        }
    }

    /// Returns the preferred MLIR `llvm` dialect type for `ba` on CFG block headers and casts,
    /// keeping provable `ImmediateInt63` `!oml.value` SSA values unboxed in `"i64"` registers
    /// and stack `alloca` blocks in address space `0` (`"!llvm.ptr"`).
    ///
    /// # Arguments
    /// * `ba` - Inspected [`SsaVal`].
    /// * `plan` - Function [`GcLivenessPlan`].
    ///
    /// # Returns
    /// `"!llvm.ptr"` for stack blocks, `"i64"` for proven immediates, or mode-default lowered type.
    fn preferred_ssa_ty(&self, ba: SsaVal, plan: &GcLivenessPlan) -> &'static str {
        if plan.stack_blocks.contains_key(&ba.id) {
            "!llvm.ptr"
        } else if self.gc_mode == GcRootLoweringMode::StatepointStackmaps
            && matches!(ba.ty, MlirType::Oml(OmlType::Value) | MlirType::Hloml(_))
            && plan.immediates.contains(&ba.id)
        {
            "i64"
        } else {
            lower_oml_type_to_llvm_str_with_mode(ba.ty, self.gc_mode)
        }
    }

    /// Returns the recorded actual MLIR `llvm` dialect type of `val`.
    ///
    /// # Arguments
    /// * `val` - Source [`SsaVal`].
    ///
    /// # Returns
    /// Recorded type string or mode-default lowered type.
    fn actual_ty(&self, val: SsaVal) -> &'static str {
        let fallback = lower_oml_type_to_llvm_str_with_mode(val.ty, self.gc_mode);
        self.ssa_actual_tys
            .get(&val.id)
            .copied()
            .unwrap_or(fallback)
    }

    /// Coerces an emitted SSA value `name` from `from_ty` to `to_ty` without emitting `addrspacecast`
    /// (which LLVM 23's `RewriteStatepointsForGC` forbids between `addrspace(0)` and `addrspace(1)`).
    ///
    /// # Arguments
    /// * `name` - Source textual `%name`.
    /// * `from_ty` - Current MLIR `llvm` dialect type of `name`.
    /// * `to_ty` - Target MLIR `llvm` dialect type.
    ///
    /// # Returns
    /// Coerced textual `%name` of type `to_ty`.
    fn coerce_ssa(&mut self, name: String, from_ty: &'static str, to_ty: &'static str) -> String {
        coerce_llvm_dialect_val(&mut self.lines, &mut self.next_tmp, name, from_ty, to_ty)
    }

    /// Resolves `val` and coerces it to `target_ty`.
    ///
    /// # Arguments
    /// * `val` - Source [`SsaVal`].
    /// * `target_ty` - Desired MLIR `llvm` dialect type.
    ///
    /// # Returns
    /// Textual `%name` of type `target_ty`.
    fn use_as_ty(&mut self, val: SsaVal, target_ty: &'static str) -> String {
        let raw = self.use_val(val);
        let actual = self.actual_ty(val);
        self.coerce_ssa(raw, actual, target_ty)
    }

    /// Resolves `val` as `"i64"` (emitting `ptrtoint` or `zext` only if needed).
    ///
    /// # Arguments
    /// * `val` - Source [`SsaVal`].
    ///
    /// # Returns
    /// Textual `%name` of type `"i64"`.
    fn use_as_i64(&mut self, val: SsaVal) -> String {
        self.use_as_ty(val, "i64")
    }

    /// Resolves `val` as `self.val_ty()` (`"!llvm.ptr<1>"` or `"i64"`).
    ///
    /// # Arguments
    /// * `val` - Source [`SsaVal`].
    ///
    /// # Returns
    /// Textual `%name` of type `self.val_ty()`.
    fn use_as_val_ty(&mut self, val: SsaVal) -> String {
        let vt = self.val_ty();
        self.use_as_ty(val, vt)
    }

    /// Records `actual_ty` for `ssa_id` and binds/spills `name` according to `plan`.
    ///
    /// # Arguments
    /// * `ssa_id` - Defined `oml` SSA ID.
    /// * `name` - Textual `%name`.
    /// * `actual_ty` - Actual MLIR `llvm` dialect type of `name`.
    /// * `plan` - Function [`GcLivenessPlan`].
    fn define_typed(
        &mut self,
        ssa_id: u32,
        name: String,
        actual_ty: &'static str,
        plan: &GcLivenessPlan,
    ) {
        self.ssa_actual_tys.insert(ssa_id, actual_ty);
        self.define_and_spill_if_rooted(ssa_id, name, plan);
    }
    /// Mints a fresh unique `%tN` SSA identifier.
    ///
    /// # Returns
    /// Fresh `%tN` string.
    fn fresh_val(&mut self) -> String {
        let id = self.next_tmp;
        self.next_tmp = self.next_tmp.saturating_add(1);
        format!("%t{id}")
    }

    /// Mints a fresh unique `^auxN` basic-block label.
    ///
    /// # Returns
    /// Fresh `^auxN` string.
    fn fresh_block(&mut self) -> String {
        let id = self.next_aux_blk;
        self.next_aux_blk = self.next_aux_blk.saturating_add(1);
        format!("^aux{id}")
    }

    /// Resolves `val` to its current `%name` in the active block, lazily reloading from `%gc_frame` when dirty.
    ///
    /// # Arguments
    /// * `val` - Source [`SsaVal`].
    ///
    /// # Returns
    /// Textual `%name` string.
    fn use_val(&mut self, val: SsaVal) -> String {
        if let Some((ds_id, ref slot_ptr)) = self.domain_reload_slot
            && val.id == ds_id
        {
            if let Some(ref cur) = self.active_block_ds {
                return cur.clone();
            }
            let sp = slot_ptr.clone();
            let reloaded = self.fresh_val();
            self.lines.push(format!(
                "    {reloaded} = llvm.load {sp} : !llvm.ptr -> !llvm.ptr"
            ));
            self.active_block_ds = Some(reloaded.clone());
            return reloaded;
        }
        if self.dirty_roots.remove(&val.id) {
            let sp = self
                .root_slot_ptrs
                .get(&val.id)
                .cloned()
                .unwrap_or_default();
            let vkw = self.volatile_kw();
            let reloaded_i64 = self.fresh_val();
            self.lines.push(format!(
                "    {reloaded_i64} = llvm.load{vkw} {sp} : !llvm.ptr -> i64"
            ));
            let actual = self.actual_ty(val);
            let reloaded = self.coerce_ssa(reloaded_i64, "i64", actual);
            self.block_reloaded_names.insert(val.id, reloaded.clone());
            return reloaded;
        }
        self.block_reloaded_names
            .get(&val.id)
            .or_else(|| self.ssa_names.get(&val.id))
            .cloned()
            .unwrap_or_default()
    }

    /// Binds `ssa_id` to `name`, and if `ssa_id` has an assigned `%gc_frame` root slot, spills `name` immediately.
    ///
    /// # Arguments
    /// * `ssa_id` - Defined `oml` SSA ID.
    /// * `name` - Textual `%name` of the definition.
    /// * `plan` - Function [`GcLivenessPlan`].
    fn define_and_spill_if_rooted(&mut self, ssa_id: u32, name: String, plan: &GcLivenessPlan) {
        let _ = plan;
        if let Some(sp) = self.root_slot_ptrs.get(&ssa_id).cloned() {
            let actual = self.ssa_actual_tys.get(&ssa_id).copied().unwrap_or("i64");
            let spill_i64 = self.coerce_ssa(name.clone(), actual, "i64");
            let vkw = self.volatile_kw();
            self.lines.push(format!(
                "    llvm.store{vkw} {spill_i64}, {sp} : i64, !llvm.ptr"
            ));
            self.active_root_ids.insert(ssa_id);
        }
        self.dirty_roots.remove(&ssa_id);
        self.block_reloaded_names.remove(&ssa_id);
        self.ssa_names.insert(ssa_id, name);
    }

    /// Unlinks `CamlDomainState::local_roots` and zeroes active `%gc_frame` slots prior to return or tail call.
    fn clear_all_active_roots(&mut self) {
        if self.roots_popped_in_block {
            return;
        }
        self.roots_popped_in_block = true;
        if self.gc_mode == GcRootLoweringMode::WasmLinearShadowStack {
            if let Some((lr_slot, prev_lr)) = &self.local_roots_restore {
                self.lines.push(format!(
                    "    llvm.store {prev_lr}, {lr_slot} : i64, !llvm.ptr"
                ));
            }
            self.active_root_ids.clear();
            return;
        }
        if let Some((lr_slot, prev_lr)) = &self.local_roots_restore {
            self.lines.push(format!(
                "    llvm.store {prev_lr}, {lr_slot} : !llvm.ptr, !llvm.ptr"
            ));
        }
        if self.active_root_ids.is_empty() {
            return;
        }
        let ids: Vec<u32> = self.active_root_ids.iter().copied().collect();
        self.active_root_ids.clear();
        let z = self.fresh_val();
        self.lines
            .push(format!("    {z} = llvm.mlir.constant(0 : i64) : i64"));
        for id in ids {
            let sp = self.root_slot_ptrs.get(&id).cloned().unwrap_or_default();
            self.lines.push(format!(
                "    llvm.store volatile {z}, {sp} : i64, !llvm.ptr"
            ));
        }
    }

    /// Records a frametable entry for `(b_idx, op_idx)` prior to an unconditional GC/safepoint call
    /// and zeroes any `%gc_frame` slots whose SSA values are no longer live across `site_key`.
    ///
    /// # Arguments
    /// * `mctx` - Module [`ModuleEmitCtx`].
    /// * `plan` - Function [`GcLivenessPlan`].
    /// * `site_key` - `(block_idx, op_idx)` key.
    fn pre_safepoint(
        &mut self,
        mctx: &mut ModuleEmitCtx,
        plan: &GcLivenessPlan,
        site_key: (usize, usize),
    ) {
        self.pre_safepoint_scoped(mctx, plan, site_key, SafepointBranchScope::Unconditional);
    }

    /// Zeroes dead `%gc_frame` slots inside a conditional cold `@olang_rt_call_gc` branch without
    /// marking them cleared on the non-collecting fast-path continuation.
    ///
    /// # Arguments
    /// * `mctx` - Module [`ModuleEmitCtx`].
    /// * `plan` - Function [`GcLivenessPlan`].
    /// * `site_key` - `(block_idx, op_idx)` key.
    fn pre_safepoint_cold(
        &mut self,
        mctx: &mut ModuleEmitCtx,
        plan: &GcLivenessPlan,
        site_key: (usize, usize),
    ) {
        self.pre_safepoint_scoped(
            mctx,
            plan,
            site_key,
            SafepointBranchScope::ConditionalColdPath,
        );
    }

    /// Implementation of [`Self::pre_safepoint`] and [`Self::pre_safepoint_cold`] parameterized by `scope`.
    ///
    /// # Arguments
    /// * `mctx` - Module [`ModuleEmitCtx`].
    /// * `plan` - Function [`GcLivenessPlan`].
    /// * `site_key` - `(block_idx, op_idx)` key.
    /// * `scope` - [`SafepointBranchScope`] governing `active_root_ids` pruning.
    fn pre_safepoint_scoped(
        &mut self,
        mctx: &mut ModuleEmitCtx,
        plan: &GcLivenessPlan,
        site_key: (usize, usize),
        scope: SafepointBranchScope,
    ) {
        if self.gc_mode == GcRootLoweringMode::StatepointStackmaps && !self.uses_local_roots_shadow
        {
            return;
        }
        let live_here = plan.live_across_op.get(&site_key);
        let dead_ids: Vec<u32> = self
            .active_root_ids
            .iter()
            .copied()
            .filter(|id| !live_here.is_some_and(|set| set.contains(id)))
            .collect();
        if !dead_ids.is_empty() {
            let vkw = self.volatile_kw();
            let z = self.fresh_val();
            self.lines
                .push(format!("    {z} = llvm.mlir.constant(0 : i64) : i64"));
            for dead_id in dead_ids {
                if scope == SafepointBranchScope::Unconditional {
                    self.active_root_ids.remove(&dead_id);
                }
                let sp = self
                    .root_slot_ptrs
                    .get(&dead_id)
                    .cloned()
                    .unwrap_or_default();
                self.lines
                    .push(format!("    llvm.store{vkw} {z}, {sp} : i64, !llvm.ptr"));
            }
        }
        if self.gc_mode != GcRootLoweringMode::ShadowStackFallback {
            return;
        }
        let mut bitmap = ArbitraryRootBitmap::new();
        for ssa_id in live_here.into_iter().flatten() {
            let slot =
                usize::try_from(plan.root_slots.get(ssa_id).copied().unwrap_or(0)).unwrap_or(0);
            bitmap.set_slot(slot);
        }
        let site_index = self.next_site_idx;
        self.next_site_idx = self.next_site_idx.saturating_add(1);
        mctx.frametable_sites.push(FrametableSiteEntry {
            fn_index: self.fn_index,
            site_index,
            num_frame_slots: u32::try_from(plan.root_slots.len()).unwrap_or(0),
            live_root_bitmap: bitmap,
        });
    }

    /// Commits any dirty SSA-cached `young_ptr` back to `ds[0]` and clears [`Self::nursery_cache`].
    fn flush_nursery_cursor(&mut self) {
        if let Some(cache) = self.nursery_cache.take() {
            self.lines.push(format!(
                "    llvm.store {}, {} : i64, !llvm.ptr",
                cache.young_ptr, cache.ds_name
            ));
        }
    }

    /// Refreshes `%ds` from `@caml_domain_state_ptr()` after a fiber/continuation switch operation.
    ///
    /// # Arguments
    /// * `mctx` - Module [`ModuleEmitCtx`].
    fn refresh_domain_state_after_fiber_switch(&mut self, mctx: &mut ModuleEmitCtx) {
        self.nursery_cache = None;
        let Some((_, ref slot_ptr)) = self.domain_reload_slot else {
            return;
        };
        let sp = slot_ptr.clone();
        mctx.require_leaf_rt_fn("caml_domain_state_ptr", &[], Some("!llvm.ptr"));
        let fresh_ds = self.fresh_val();
        self.lines.push(format!(
            "    {fresh_ds} = llvm.call @caml_domain_state_ptr() : () -> !llvm.ptr"
        ));
        self.lines.push(format!(
            "    llvm.store {fresh_ds}, {sp} : !llvm.ptr, !llvm.ptr"
        ));
        self.active_block_ds = Some(fresh_ds);
    }

    /// Marks all GC roots live across `site_key` as dirty so subsequent uses reload from `%gc_frame`.
    ///
    /// # Arguments
    /// * `plan` - Function [`GcLivenessPlan`].
    /// * `site_key` - `(block_idx, op_idx)` key.
    fn post_safepoint(&mut self, plan: &GcLivenessPlan, site_key: (usize, usize)) {
        if self.gc_mode == GcRootLoweringMode::StatepointStackmaps && !self.uses_local_roots_shadow
        {
            return;
        }
        for &ssa_id in plan.live_across_op.get(&site_key).into_iter().flatten() {
            self.block_reloaded_names.remove(&ssa_id);
            self.dirty_roots.insert(ssa_id);
        }
    }
}

/// Checks whether operation `op_idx` in `ops` is in exact OCaml tail-call position (`return %res` follows).
///
/// # Arguments
/// * `ops` - Basic block operation slice.
/// * `op_idx` - Candidate call operation index.
/// * `call_res` - Optional single result [`SsaVal`] of the call.
/// * `trap_depth` - Active exception trap depth (`0` required for tail call).
///
/// # Returns
/// [`AttrFlag::Enabled`] if the call result is returned directly without intervening side effects.
fn check_tail_position(
    ops: &[OpKind],
    op_idx: usize,
    call_res: Option<SsaVal>,
    trap_depth: u32,
) -> AttrFlag {
    if trap_depth > 0 {
        return AttrFlag::Disabled;
    }
    match (call_res, ops.get(op_idx.saturating_add(1))) {
        (Some(r), Some(OpKind::FuncReturn { operands })) if matches!(operands.as_slice(), [o] if o.id == r.id) => {
            AttrFlag::Enabled
        }
        (None, Some(OpKind::FuncReturn { operands })) if operands.is_empty() => AttrFlag::Enabled,
        _ => AttrFlag::Disabled,
    }
}

/// Formats the ` musttail` / ` tail` prefix modifier for an `llvm.call` instruction.
///
/// Selects `musttail` when `is_tail == AttrFlag::Enabled`, caller/callee calling conventions,
/// parameter types, and return types match identically, and LLVM's `musttail` invariants hold
/// (always under `ShadowStackFallback`, or for `GcLeaf`-to-`GcLeaf` calls without local stack
/// `alloca`s under `StatepointStackmaps`), falling back to `tail` otherwise.
///
/// # Arguments
/// * `st` - Enclosing [`FnEmitState`].
/// * `callee_cc` - Callee [`LlvmCallingConv`].
/// * `callee_leaf` - Callee [`GcLeafStatus`].
/// * `arg_tys` - Call argument LLVM type strings.
/// * `ret_ty` - Call return LLVM type string (`None` for void).
/// * `is_tail` - Whether the call is in tail position.
///
/// # Returns
/// Tail-call modifier string (`" musttail"`, `" tail"`, or `""` for non-tail calls).
fn format_tail_attr(
    st: &FnEmitState,
    callee_cc: LlvmCallingConv,
    callee_leaf: GcLeafStatus,
    arg_tys: &[&str],
    ret_ty: Option<&str>,
    is_tail: AttrFlag,
) -> &'static str {
    if is_tail == AttrFlag::Disabled {
        return "";
    }
    let can_musttail = st.fn_cconv == callee_cc
        && match st.gc_mode {
            GcRootLoweringMode::ShadowStackFallback => true,
            GcRootLoweringMode::WasmLinearShadowStack => st.stack_block_ptrs.is_empty(),
            GcRootLoweringMode::StatepointStackmaps => {
                callee_leaf == GcLeafStatus::GcLeaf
                    && st.gc_leaf_fns.contains(&st.fn_sym)
                    && st.stack_block_ptrs.is_empty()
            }
        };
    if can_musttail && st.fn_param_tys.as_slice() == arg_tys && st.fn_ret_ty == ret_ty {
        " musttail"
    } else {
        " tail"
    }
}

/// Resolves `(young_ptr, young_limit, had_dirty_prev)` from [`FnEmitState::nursery_cache`] or loads `ds[0..1]`.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `ds_name` - `%domain` `!llvm.ptr` SSA name.
///
/// # Returns
/// Triple `(young_ptr_ssa, young_limit_ssa, had_dirty_prev)`.
fn load_or_reuse_nursery_cursor(st: &mut FnEmitState, ds_name: &str) -> (String, String, bool) {
    match st.nursery_cache.take() {
        Some(c) if c.ds_name == ds_name => return (c.young_ptr, c.young_limit, true),
        Some(other) => {
            st.lines.push(format!(
                "    llvm.store {}, {} : i64, !llvm.ptr",
                other.young_ptr, other.ds_name
            ));
        }
        None => {}
    }
    let loaded_yp = st.fresh_val();
    let c1 = st.fresh_val();
    let lim_gep = st.fresh_val();
    let loaded_ylim = st.fresh_val();
    st.lines.push(format!(
        "    {loaded_yp} = llvm.load {ds_name} : !llvm.ptr -> i64"
    ));
    st.lines.push(format!(
        "    {c1} = llvm.mlir.constant({DOMAIN_YOUNG_LIMIT_WORD} : i64) : i64"
    ));
    st.lines.push(format!(
        "    {lim_gep} = llvm.getelementptr {ds_name}[{c1}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines.push(format!(
        "    {loaded_ylim} = llvm.load {lim_gep} : !llvm.ptr -> i64"
    ));
    (loaded_yp, loaded_ylim, false)
}

/// Expands inline minor-heap bump allocation (`young_ptr - byte_size >= young_limit`) with cold
/// `@olang_rt_call_gc` slow-path and frametable spill/reload.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Function [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` key.
/// * `ds_name` - `%domain` `!llvm.ptr` SSA name.
/// * `byte_size_name` - Allocation byte count `i64` SSA name.
/// * `first_hdr_name` - 64-bit header word `i64` written at `[new_young_ptr]`.
///
/// # Returns
/// Allocated `!oml.value` (`i64` field-0 address `new_young_ptr + 8`).
fn emit_inline_bump_alloc(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    ds_name: &str,
    byte_size_name: &str,
    first_hdr_name: &str,
) -> String {
    mctx.require_rt_fn("olang_rt_call_gc", &["!llvm.ptr", "i64"], None);
    let (yp, ylim, had_dirty_prev) = load_or_reuse_nursery_cursor(st, ds_name);

    let cand = st.fresh_val();
    let fits = st.fresh_val();
    let slow_lbl = st.fresh_block();
    let fast_lbl = st.fresh_block();
    let fast_yp = st.fresh_val();
    let fast_ylim = st.fresh_val();

    st.lines.push(format!(
        "    {cand} = llvm.sub {yp}, {byte_size_name} : i64"
    ));
    st.lines.push(format!(
        r#"    {fits} = llvm.icmp "uge" {cand}, {ylim} : i64"#
    ));
    st.lines.push(format!(
        "    llvm.cond_br {fits} weights([2000, 1]), {fast_lbl}({cand}, {ylim} : i64, i64), {slow_lbl}"
    ));

    // Cold minor-GC slow-path: commit any prior cluster updates to `ds[0]` before calling `@olang_rt_call_gc`!
    st.lines.push(format!("  {slow_lbl}:"));
    if had_dirty_prev {
        st.lines
            .push(format!("    llvm.store {yp}, {ds_name} : i64, !llvm.ptr"));
    }
    st.pre_safepoint_cold(mctx, plan, site_key);
    st.lines.push(format!(
        "    llvm.call @olang_rt_call_gc({ds_name}, {byte_size_name}) : (!llvm.ptr, i64) -> ()"
    ));
    let retry_yp = st.fresh_val();
    let retry_c1 = st.fresh_val();
    let retry_lim_gep = st.fresh_val();
    let retry_ylim = st.fresh_val();
    let retry_cand = st.fresh_val();
    st.lines.push(format!(
        "    {retry_yp} = llvm.load {ds_name} : !llvm.ptr -> i64"
    ));
    st.lines.push(format!(
        "    {retry_c1} = llvm.mlir.constant({DOMAIN_YOUNG_LIMIT_WORD} : i64) : i64"
    ));
    st.lines.push(format!(
        "    {retry_lim_gep} = llvm.getelementptr {ds_name}[{retry_c1}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines.push(format!(
        "    {retry_ylim} = llvm.load {retry_lim_gep} : !llvm.ptr -> i64"
    ));
    st.lines.push(format!(
        "    {retry_cand} = llvm.sub {retry_yp}, {byte_size_name} : i64"
    ));
    st.lines.push(format!(
        "    llvm.br {fast_lbl}({retry_cand}, {retry_ylim} : i64, i64)"
    ));

    // Fast-path merge: keep `(fast_yp, fast_ylim)` pinned in SSA registers across consecutive allocations,
    // store header at `[fast_yp]`, reload GC roots if needed, and return `fast_yp + 8`.
    st.lines
        .push(format!("  {fast_lbl}({fast_yp}: i64, {fast_ylim}: i64):"));
    st.nursery_cache = Some(NurseryCursorCache {
        ds_name: ds_name.to_owned(),
        young_ptr: fast_yp.clone(),
        young_limit: fast_ylim,
    });
    let hdr_ptr = st.fresh_val();
    st.lines.push(format!(
        "    {hdr_ptr} = llvm.inttoptr {fast_yp} : i64 to !llvm.ptr"
    ));
    st.lines.push(format!(
        "    llvm.store {first_hdr_name}, {hdr_ptr} : i64, !llvm.ptr"
    ));
    st.post_safepoint(plan, site_key);

    let c8 = st.fresh_val();
    let blk_val = st.fresh_val();
    st.lines
        .push(format!("    {c8} = llvm.mlir.constant(8 : i64) : i64"));
    st.lines
        .push(format!("    {blk_val} = llvm.add {fast_yp}, {c8} : i64"));
    let vt = st.val_ty();
    st.coerce_ssa(blk_val, "i64", vt)
}

/// Borrowed view `(op_name, operands, results, attrs)` of a generic operation being lowered.
type GenericOpView<'a> = (
    &'a str,
    &'a [SsaVal],
    &'a [SsaVal],
    &'a [(String, MlirAttr)],
);

/// Returns `true` if `op_name` is a pure/local/bump-allocation operation that safely keeps
/// [`FnEmitState::nursery_cache`] pinned in SSA registers without flushing `young_ptr` to `ds[0]`.
///
/// # Arguments
/// * `op_name` - Generic operation name.
///
/// # Returns
/// `true` when `op_name` cannot trigger non-bump GC, calls, exceptions, or `caml_modify` checks.
fn preserves_pinned_nursery_cursor(op_name: &str) -> bool {
    matches!(
        op_name,
        "arith.constant"
            | "builtin.unrealized_conversion_cast"
            | "oml.tag_int"
            | "oml.untag_int"
            | "oml.make_header"
            | "oml.is_immediate"
            | "oml.is_block"
            | "oml.header_tag"
            | "oml.header_wosize"
            | "oml.load_field"
            | "oml.store_init"
            | "oml.box_float"
            | "oml.unbox_float"
            | "oml.alloc_small"
            | "oml.alloc_closure"
            | "oml.alloc_stack_block"
            | "oml.frametable_anchor"
            | "llvm.add"
            | "llvm.sub"
            | "llvm.mul"
            | "llvm.and"
            | "llvm.or"
            | "llvm.xor"
            | "llvm.shl"
            | "llvm.lshr"
            | "llvm.ashr"
            | "llvm.icmp"
            | "llvm.fcmp"
            | "llvm.fadd"
            | "llvm.fsub"
            | "llvm.fmul"
            | "llvm.fdiv"
            | "llvm.fneg"
            | "llvm.bitcast"
            | "llvm.sitofp"
            | "llvm.fptosi"
            | "llvm.zext"
            | "llvm.sext"
            | "llvm.trunc"
    )
}

/// Lowers constants, casts, immediate bit tagging, and GC header inspection ops to `llvm` dialect.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Function [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `block_ops` - Enclosing basic block's operation slice (for tail-position detection).
/// * `op` - [`GenericOpView`] tuple.
fn emit_generic_llvm_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    block_ops: &[OpKind],
    op: GenericOpView<'_>,
) {
    let (op_name, operands, results, attrs) = op;
    if !preserves_pinned_nursery_cursor(op_name) {
        st.flush_nursery_cursor();
    }

    match op_name {
        "arith.constant" => emit_arith_const_llvm(st, results, attrs),
        "builtin.unrealized_conversion_cast" => {
            emit_conversion_cast_llvm(mctx, st, plan, operands, results, attrs);
        }
        "oml.tag_int" => {
            let src = oml_op_at(operands, 0);
            let res = oml_op_at(results, 0);
            let wide = st.use_as_i64(src);
            let c1 = st.fresh_val();
            let shl = st.fresh_val();
            let tagged = st.fresh_val();
            st.lines
                .push(format!("    {c1} = llvm.mlir.constant(1 : i64) : i64"));
            st.lines
                .push(format!("    {shl} = llvm.shl {wide}, {c1} : i64"));
            st.lines
                .push(format!("    {tagged} = llvm.or {shl}, {c1} : i64"));
            st.define_typed(res.id, tagged, "i64", plan);
        }
        "oml.untag_int" => {
            let src = oml_op_at(operands, 0);
            let res = oml_op_at(results, 0);
            let sv = st.use_as_i64(src);
            let c1 = st.fresh_val();
            let ashr = st.fresh_val();
            st.lines
                .push(format!("    {c1} = llvm.mlir.constant(1 : i64) : i64"));
            st.lines
                .push(format!("    {ashr} = llvm.ashr {sv}, {c1} : i64"));
            let dst_ty = lower_oml_type_to_llvm_str_with_mode(res.ty, st.gc_mode);
            let out_v = st.coerce_ssa(ashr, "i64", dst_ty);
            st.define_typed(res.id, out_v, dst_ty, plan);
        }
        "oml.is_immediate" | "oml.is_block" => {
            let src = oml_op_at(operands, 0);
            let res = oml_op_at(results, 0);
            let cmp = if st.stack_block_ptrs.contains_key(&src.id) {
                let c_bool = st.fresh_val();
                let lit = if op_name == "oml.is_block" {
                    "true"
                } else {
                    "false"
                };
                st.lines
                    .push(format!("    {c_bool} = llvm.mlir.constant({lit}) : i1"));
                c_bool
            } else {
                let sv = st.use_as_i64(src);
                let c1 = st.fresh_val();
                let c0 = st.fresh_val();
                let bit = st.fresh_val();
                let cmp = st.fresh_val();
                let pred = if op_name == "oml.is_immediate" {
                    "ne"
                } else {
                    "eq"
                };
                st.lines
                    .push(format!("    {c1} = llvm.mlir.constant(1 : i64) : i64"));
                st.lines
                    .push(format!("    {c0} = llvm.mlir.constant(0 : i64) : i64"));
                st.lines
                    .push(format!("    {bit} = llvm.and {sv}, {c1} : i64"));
                st.lines.push(format!(
                    r#"    {cmp} = llvm.icmp "{pred}" {bit}, {c0} : i64"#
                ));
                cmp
            };
            let dst_ty = st.preferred_ssa_ty(res, plan);
            let out_v = st.coerce_ssa(cmp, "i1", dst_ty);
            st.define_typed(res.id, out_v, dst_ty, plan);
        }
        _ => emit_heap_and_barrier_llvm_op(mctx, st, plan, site_key, block_ops, op),
    }
}

/// Emits `llvm.mlir.constant` for `arith.constant`.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `results` - Single result slice.
/// * `attrs` - Constant attribute slice.
fn emit_arith_const_llvm(st: &mut FnEmitState, results: &[SsaVal], attrs: &[(String, MlirAttr)]) {
    let res = oml_op_at(results, 0);
    let tmp = st.fresh_val();
    let actual_ty = match find_attr(attrs, "value") {
        Some(MlirAttr::Flag(AttrFlag::Enabled)) => {
            st.lines
                .push(format!("    {tmp} = llvm.mlir.constant(true) : i1"));
            "i1"
        }
        Some(MlirAttr::Flag(AttrFlag::Disabled)) => {
            st.lines
                .push(format!("    {tmp} = llvm.mlir.constant(false) : i1"));
            "i1"
        }
        Some(MlirAttr::I8(v)) => {
            st.lines
                .push(format!("    {tmp} = llvm.mlir.constant({v} : i8) : i8"));
            "i8"
        }
        Some(MlirAttr::I32(v)) => {
            st.lines
                .push(format!("    {tmp} = llvm.mlir.constant({v} : i32) : i32"));
            "i32"
        }
        Some(MlirAttr::I64(v)) => {
            st.const_i64.insert(res.id, *v);
            st.lines
                .push(format!("    {tmp} = llvm.mlir.constant({v} : i64) : i64"));
            "i64"
        }
        Some(MlirAttr::F64Bits(bits)) => {
            st.lines.push(format!(
                "    {tmp} = llvm.mlir.constant(0x{bits:016X} : f64) : f64"
            ));
            "f64"
        }
        _ => {
            st.lines
                .push(format!("    {tmp} = llvm.mlir.constant(0 : i64) : i64"));
            "i64"
        }
    };
    st.ssa_actual_tys.insert(res.id, actual_ty);
    st.ssa_names.insert(res.id, tmp);
}

/// Lowers `builtin.unrealized_conversion_cast` (including `{sym_name = "..."}` symbol address casts).
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `operands` - Single source operand slice.
/// * `results` - Single result slice.
/// * `attrs` - Optional `sym_name` attribute slice.
fn emit_conversion_cast_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) {
    let src = oml_op_at(operands, 0);
    let res = oml_op_at(results, 0);
    if let Some(MlirAttr::Str(sym)) = find_attr(attrs, "sym_name") {
        st.orig_fn_syms.insert(res.id, sym.clone());
        let vt = st.val_ty();
        if let (Some(MlirAttr::I64(u_ar)), Some(MlirAttr::I64(u_caps)), Some(MlirAttr::I64(u_rel))) = (
            find_attr(attrs, "uniform_clos_arity"),
            find_attr(attrs, "uniform_clos_caps"),
            find_attr(attrs, "uniform_clos_rel_env"),
        ) && let Some(ushim) = mctx.try_ensure_uniform_closure_shim(
            sym,
            (*u_ar, usize::try_from(*u_caps).unwrap_or(0), *u_rel),
            vt,
            &st.gc_leaf_fns,
        ) {
            st.known_c_syms.insert(res.id, ushim.clone());
            let ptr_v = st.fresh_val();
            st.lines.push(format!(
                "    {ptr_v} = llvm.mlir.addressof @{ushim} : !llvm.ptr"
            ));
            let dst_ty = st.preferred_ssa_ty(res, plan);
            let coerced = st.coerce_ssa(ptr_v, "!llvm.ptr", dst_ty);
            st.define_typed(res.id, coerced, dst_ty, plan);
            return;
        }
        if st.closure_only_c_ptrs.contains(&res.id) {
            return;
        }
        let addr_sym = if mctx.module_fns.contains_key(sym)
            && mctx.fn_cconvs.get(sym) == Some(&LlvmCallingConv::TailCc)
        {
            mctx.ensure_ccc_shim_for_module_fn(sym, &st.gc_leaf_fns)
        } else {
            if !mctx.module_fns.contains_key(sym) && !mctx.extern_fns.contains_key(sym) {
                mctx.extern_globals.insert(sym.clone());
            }
            sym.clone()
        };
        st.known_c_syms.insert(res.id, addr_sym.clone());
        let ptr_v = st.fresh_val();
        st.lines.push(format!(
            "    {ptr_v} = llvm.mlir.addressof @{addr_sym} : !llvm.ptr"
        ));
        let dst_ty = st.preferred_ssa_ty(res, plan);
        let coerced = st.coerce_ssa(ptr_v, "!llvm.ptr", dst_ty);
        st.define_typed(res.id, coerced, dst_ty, plan);
        return;
    }
    if let Some(&scope_idx) = st.alloc_alias_scopes.get(&src.id) {
        st.alloc_alias_scopes.insert(res.id, scope_idx);
    }
    let dst_ty = st.preferred_ssa_ty(res, plan);
    let out_v = st.use_as_ty(src, dst_ty);
    st.define_typed(res.id, out_v, dst_ty, plan);
}

/// Computes `(elem_ptr_ssa, ptr_ty)` for unboxed `f64` element `idx_v` of flat float array `arr_s`.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `arr_s` - `!oml.value` flat float array [`SsaVal`].
/// * `idx_v` - Untagged `i64` element index SSA name.
///
/// # Returns
/// Pair `(elem_ptr_name, ptr_type_str)`.
fn emit_float_elem_gep(st: &mut FnEmitState, arr_s: SsaVal, idx_v: &str) -> (String, &'static str) {
    if st.val_ty() == "!llvm.ptr<1>" && st.actual_ty(arr_s) != "!llvm.ptr" {
        let av = st.use_as_val_ty(arr_s);
        let ep = st.fresh_val();
        st.lines.push(format!(
            "    {ep} = llvm.getelementptr inbounds {av}[{idx_v}] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64"
        ));
        (ep, "!llvm.ptr<1>")
    } else {
        let aptr = st.use_as_ty(arr_s, "!llvm.ptr");
        let ep = st.fresh_val();
        st.lines.push(format!(
            "    {ep} = llvm.getelementptr inbounds {aptr}[{idx_v}] : (!llvm.ptr, i64) -> !llvm.ptr, f64"
        ));
        (ep, "!llvm.ptr")
    }
}

/// Emits a single unsigned `llvm.icmp "ult" %idx, %wosize` bounds check with `weights([2000, 1])`
/// branching to an out-of-line cold `@caml_array_bound_error` trap block.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `arr_s` - `!oml.value` float array [`SsaVal`].
/// * `idx_v` - Untagged `i64` index SSA name.
fn emit_single_ult_bounds_guard(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    arr_s: SsaVal,
    idx_v: &str,
) {
    mctx.require_leaf_rt_fn("caml_array_bound_error", &[], None);
    let hword = emit_load_block_header_word(st, arr_s);
    let c10 = st.fresh_val();
    let wosize = st.fresh_val();
    let in_b = st.fresh_val();
    let inb_lbl = st.fresh_block();
    let oob_lbl = st.fresh_block();

    st.lines
        .push(format!("    {c10} = llvm.mlir.constant(10 : i64) : i64"));
    st.lines
        .push(format!("    {wosize} = llvm.lshr {hword}, {c10} : i64"));
    st.lines.push(format!(
        r#"    {in_b} = llvm.icmp "ult" {idx_v}, {wosize} : i64"#
    ));
    st.lines.push(format!(
        "    llvm.cond_br {in_b} weights([2000, 1]), {inb_lbl}, {oob_lbl}"
    ));

    st.lines.push(format!("  {oob_lbl}:"));
    st.lines.push(String::from(
        "    llvm.call @caml_array_bound_error() : () -> ()",
    ));
    st.lines.push(String::from("    llvm.unreachable"));

    st.lines.push(format!("  {inb_lbl}:"));
}

/// Parses `bounds_mode` on `oml.float_array_get` / `oml.float_array_set`.
///
/// # Arguments
/// * `attrs` - Operation attribute slice.
///
/// # Returns
/// [`BoundsCheckMode`] (defaulting to [`BoundsCheckMode::Checked`]).
fn parse_oml_bounds_mode(attrs: &[(String, MlirAttr)]) -> BoundsCheckMode {
    match find_attr(attrs, "bounds_mode") {
        Some(MlirAttr::Str(s)) => {
            BoundsCheckMode::from_attr_str(s).unwrap_or(BoundsCheckMode::Checked)
        }
        _ => BoundsCheckMode::Checked,
    }
}

/// Lowers `oml.alloc_stack_block`, `oml.float_array_get`, and `oml.float_array_set` into `st`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Function [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `op` - [`GenericOpView`] tuple.
///
/// # Returns
/// `true` if `op` was lowered as a stack-block or static float-array operation.
fn emit_stack_and_float_array_llvm_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    op: GenericOpView<'_>,
) -> bool {
    let (op_name, operands, results, attrs) = op;
    match op_name {
        "oml.alloc_stack_block" => {
            let hdr_s = oml_op_at(operands, 0);
            let res = oml_op_at(results, 0);
            let (base_ptr, payload_ptr) = st
                .stack_block_ptrs
                .get(&res.id)
                .cloned()
                .unwrap_or_default();
            let static_pair = st.static_headers.get(&hdr_s.id).copied().or_else(|| {
                plan.stack_blocks
                    .get(&res.id)
                    .and_then(|&(wo_opt, tag_opt)| Some((wo_opt?, tag_opt?)))
            });
            let black_hdr = if let Some((wo_k, tag_k)) = static_pair {
                let packed = (wo_k << 10) | (3_i64 << 8) | (tag_k & 0xFF);
                let bh = st.fresh_val();
                st.lines.push(format!(
                    "    {bh} = llvm.mlir.constant({packed} : i64) : i64"
                ));
                bh
            } else {
                let hv = st.use_as_i64(hdr_s);
                let c_blk_color = st.fresh_val();
                let bh = st.fresh_val();
                st.lines.push(format!(
                    "    {c_blk_color} = llvm.mlir.constant(768 : i64) : i64"
                ));
                st.lines
                    .push(format!("    {bh} = llvm.or {hv}, {c_blk_color} : i64"));
                bh
            };
            st.lines.push(format!(
                "    llvm.store {black_hdr}, {base_ptr} {{alignment = 8 : i64}} : i64, !llvm.ptr"
            ));
            st.define_typed(res.id, payload_ptr, "!llvm.ptr", plan);
            true
        }
        "oml.float_array_get" => {
            let arr_s = oml_op_at(operands, 0);
            let idx_s = oml_op_at(operands, 1);
            let res = oml_op_at(results, 0);
            let idx_v = st.use_as_i64(idx_s);
            match parse_oml_bounds_mode(attrs) {
                BoundsCheckMode::ProvablyInBounds | BoundsCheckMode::ExplicitUnsafe => {}
                BoundsCheckMode::Checked => {
                    emit_single_ult_bounds_guard(mctx, st, arr_s, &idx_v);
                }
            }
            let (ep, ptr_ty) = emit_float_elem_gep(st, arr_s, &idx_v);
            let mem_attrs = st.format_float_mem_attrs(arr_s.id);
            let fv = st.fresh_val();
            st.lines.push(format!(
                "    {fv} = llvm.load {ep} {mem_attrs} : {ptr_ty} -> f64"
            ));
            st.define_typed(res.id, fv, "f64", plan);
            true
        }
        "oml.float_array_set" => {
            let arr_s = oml_op_at(operands, 0);
            let idx_s = oml_op_at(operands, 1);
            let val_s = oml_op_at(operands, 2);
            let idx_v = st.use_as_i64(idx_s);
            let val_v = st.use_as_ty(val_s, "f64");
            match parse_oml_bounds_mode(attrs) {
                BoundsCheckMode::ProvablyInBounds | BoundsCheckMode::ExplicitUnsafe => {}
                BoundsCheckMode::Checked => {
                    emit_single_ult_bounds_guard(mctx, st, arr_s, &idx_v);
                }
            }
            let (ep, ptr_ty) = emit_float_elem_gep(st, arr_s, &idx_v);
            let mem_attrs = st.format_float_mem_attrs(arr_s.id);
            st.lines.push(format!(
                "    llvm.store {val_v}, {ep} {mem_attrs} : f64, {ptr_ty}"
            ));
            true
        }
        _ => false,
    }
}

/// Lowers `oml.box_float` and `oml.unbox_float` into `st`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Function [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `op_name` - `"oml.box_float"` or `"oml.unbox_float"`.
/// * `operands` - Operation operands.
/// * `results` - Operation results.
fn emit_box_and_unbox_float_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    if op_name == "oml.box_float" {
        let ds_s = oml_op_at(operands, 0);
        let f_s = oml_op_at(operands, 1);
        let res = oml_op_at(results, 0);
        let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
        let fv = st.use_as_ty(f_s, "f64");
        let dbl_hdr_word = (1_i64 << 10) | i64::from(BlockTag::Double.to_byte());
        let bsz = st.fresh_val();
        let fhdr = st.fresh_val();
        st.lines
            .push(format!("    {bsz} = llvm.mlir.constant(16 : i64) : i64"));
        st.lines.push(format!(
            "    {fhdr} = llvm.mlir.constant({dbl_hdr_word} : i64) : i64"
        ));
        let blk_v = emit_inline_bump_alloc(mctx, st, plan, site_key, &ds_v, &bsz, &fhdr);
        let vt = st.val_ty();
        if vt == "!llvm.ptr<1>" {
            st.lines
                .push(format!("    llvm.store {fv}, {blk_v} : f64, !llvm.ptr<1>"));
        } else {
            let fptr = st.fresh_val();
            st.lines.push(format!(
                "    {fptr} = llvm.inttoptr {blk_v} : i64 to !llvm.ptr"
            ));
            st.lines
                .push(format!("    llvm.store {fv}, {fptr} : f64, !llvm.ptr"));
        }
        st.define_typed(res.id, blk_v, vt, plan);
    } else {
        let b_s = oml_op_at(operands, 0);
        let res = oml_op_at(results, 0);
        let vt = st.val_ty();
        let fv = st.fresh_val();
        if vt == "!llvm.ptr<1>" {
            let bv = st.use_as_val_ty(b_s);
            st.lines
                .push(format!("    {fv} = llvm.load {bv} : !llvm.ptr<1> -> f64"));
        } else {
            let bv = st.use_as_i64(b_s);
            let fptr = st.fresh_val();
            st.lines.push(format!(
                "    {fptr} = llvm.inttoptr {bv} : i64 to !llvm.ptr"
            ));
            st.lines
                .push(format!("    {fv} = llvm.load {fptr} : !llvm.ptr -> f64"));
        }
        st.define_typed(res.id, fv, "f64", plan);
    }
}

/// Lowers header construction/extraction, minor-heap bump allocs, field loads/stores, write barriers, and safepoints.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Function [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `block_ops` - Enclosing basic block's operation slice.
/// * `op` - [`GenericOpView`] tuple.
fn emit_heap_and_barrier_llvm_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    block_ops: &[OpKind],
    op: GenericOpView<'_>,
) {
    if emit_stack_and_float_array_llvm_op(mctx, st, plan, op) {
        return;
    }
    let (op_name, operands, results, attrs) = op;
    match op_name {
        "oml.make_header" | "oml.header_tag" | "oml.header_wosize" => {
            emit_header_llvm_op(st, op_name, operands, results);
        }
        "oml.alloc_small" => {
            emit_alloc_small_llvm(mctx, st, plan, site_key, operands, results, attrs);
        }
        "oml.box_float" | "oml.unbox_float" => {
            emit_box_and_unbox_float_llvm(mctx, st, plan, site_key, op_name, operands, results);
        }
        "oml.load_field" => {
            let b_s = oml_op_at(operands, 0);
            let i_s = oml_op_at(operands, 1);
            let res = oml_op_at(results, 0);
            let (fptr, ptr_ty) = emit_field_gep(st, b_s, i_s);
            let vt = st.preferred_ssa_ty(res, plan);
            let loaded = st.fresh_val();
            st.lines.push(format!(
                "    {loaded} = llvm.load {fptr} : {ptr_ty} -> {vt}"
            ));
            st.define_typed(res.id, loaded, vt, plan);
        }
        "oml.store_init" => {
            let b_s = oml_op_at(operands, 0);
            let i_s = oml_op_at(operands, 1);
            let v_s = oml_op_at(operands, 2);
            let (fptr, ptr_ty) = emit_field_gep(st, b_s, i_s);
            let vt = if plan.immediates.contains(&v_s.id)
                || (ptr_ty == "!llvm.ptr" && st.stack_block_ptrs.contains_key(&b_s.id))
            {
                st.preferred_ssa_ty(v_s, plan)
            } else {
                st.val_ty()
            };
            let vv = st.use_as_ty(v_s, vt);
            st.lines
                .push(format!("    llvm.store {vv}, {fptr} : {vt}, {ptr_ty}"));
        }
        "oml.caml_modify" => {
            if plan.immediates.contains(&oml_op_at(operands, 3).id) {
                emit_caml_modify_imm_llvm(mctx, st, operands);
            } else {
                emit_caml_modify_llvm(mctx, st, plan, site_key, operands);
            }
        }
        "oml.poll_safepoint" => {
            emit_poll_safepoint_llvm(mctx, st, plan, site_key, operands);
        }
        _ => emit_runtime_and_atomic_llvm_op(mctx, st, plan, site_key, block_ops, op),
    }
}

/// Expands `oml.caml_modify(%ds, %blk, %idx, %val)` into an inline nursery / double-immediate
/// fast-path store, calling `@caml_modify` whenever `fptr` is outside the young nursery and either
/// `old_val` (for Yuasa SATB deletion shading) or `new_val` (for `DomainRefTable`) is a heap block.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `operands` - `[domain, blk, idx, val]`.
fn emit_caml_modify_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    operands: &[SsaVal],
) {
    let ds_s = oml_op_at(operands, 0);
    let b_s = oml_op_at(operands, 1);
    let i_s = oml_op_at(operands, 2);
    let v_s = oml_op_at(operands, 3);
    let (fptr, ptr_ty) = emit_field_gep(st, b_s, i_s);
    let vt = st.val_ty();
    mctx.require_rt_fn("caml_modify", &[ptr_ty, vt], None);
    let ds_v = st.use_val(ds_s);
    let vv = st.use_as_val_ty(v_s);
    let new_i = st.coerce_ssa(vv.clone(), vt, "i64");
    let check_imm_b = st.fresh_block();
    let fast_b = st.fresh_block();
    let slow_b = st.fresh_block();
    let cont_b = st.fresh_block();

    let dst_y = emit_caml_modify_nursery_check_llvm(st, &ds_v, (&fptr, ptr_ty));
    st.lines.push(format!(
        "    llvm.cond_br {dst_y} weights([2000, 1]), {fast_b}, {check_imm_b}"
    ));

    st.lines.push(format!("  {check_imm_b}:"));
    let old_v = st.fresh_val();
    st.lines
        .push(format!("    {old_v} = llvm.load {fptr} : {ptr_ty} -> {vt}"));
    let old_i = st.coerce_ssa(old_v, vt, "i64");
    let both_and = st.fresh_val();
    let both_imm = st.fresh_val();
    st.lines
        .push(format!("    {both_and} = llvm.and {old_i}, {new_i} : i64"));
    st.lines.push(format!(
        "    {both_imm} = llvm.trunc {both_and} : i64 to i1"
    ));
    st.lines.push(format!(
        "    llvm.cond_br {both_imm} weights([2000, 1]), {fast_b}, {slow_b}"
    ));

    st.lines.push(format!("  {fast_b}:"));
    st.lines
        .push(format!("    llvm.store {vv}, {fptr} : {vt}, {ptr_ty}"));
    st.lines.push(format!("    llvm.br {cont_b}"));

    st.lines.push(format!("  {slow_b}:"));
    st.pre_safepoint_cold(mctx, plan, site_key);
    st.lines.push(format!(
        "    llvm.call @caml_modify({fptr}, {vv}) : ({ptr_ty}, {vt}) -> ()"
    ));
    st.lines.push(format!("    llvm.br {cont_b}"));

    st.lines.push(format!("  {cont_b}:"));
    st.post_safepoint(plan, site_key);
}

/// Expands `oml.caml_modify_imm(%ds, %blk, %idx, %imm_val)` for provably immediate `new_val`:
/// shades `old_val` via leaf `@olang_rt_shade_old_if_marking` when overwriting a major-heap pointer
/// slot during concurrent SATB marking, then performs a direct `llvm.store`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `operands` - `[domain, blk, idx, imm_val]`.
fn emit_caml_modify_imm_llvm(mctx: &mut ModuleEmitCtx, st: &mut FnEmitState, operands: &[SsaVal]) {
    let ds_s = oml_op_at(operands, 0);
    let b_s = oml_op_at(operands, 1);
    let i_s = oml_op_at(operands, 2);
    let v_s = oml_op_at(operands, 3);
    let (fptr, ptr_ty) = emit_field_gep(st, b_s, i_s);
    let vt = st.val_ty();
    mctx.require_rt_fn("olang_rt_shade_old_if_marking", &[vt], None);
    let ds_v = st.use_val(ds_s);
    let vv = st.use_as_val_ty(v_s);
    let old_v = st.fresh_val();
    st.lines
        .push(format!("    {old_v} = llvm.load {fptr} : {ptr_ty} -> {vt}"));
    let old_i = st.coerce_ssa(old_v.clone(), vt, "i64");
    let old_imm = st.fresh_val();
    let nursery_b = st.fresh_block();
    let shade_b = st.fresh_block();
    let store_b = st.fresh_block();
    st.lines
        .push(format!("    {old_imm} = llvm.trunc {old_i} : i64 to i1"));
    st.lines.push(format!(
        "    llvm.cond_br {old_imm} weights([2000, 1]), {store_b}, {nursery_b}"
    ));

    st.lines.push(format!("  {nursery_b}:"));
    let dst_y = emit_caml_modify_nursery_check_llvm(st, &ds_v, (&fptr, ptr_ty));
    st.lines.push(format!(
        "    llvm.cond_br {dst_y} weights([2000, 1]), {store_b}, {shade_b}"
    ));

    st.lines.push(format!("  {shade_b}:"));
    st.lines.push(format!(
        "    llvm.call @olang_rt_shade_old_if_marking({old_v}) : ({vt}) -> ()"
    ));
    st.lines.push(format!("    llvm.br {store_b}"));

    st.lines.push(format!("  {store_b}:"));
    st.lines
        .push(format!("    llvm.store {vv}, {fptr} : {vt}, {ptr_ty}"));
}

/// Emits `[young_start, young_end)` residency check on `fptr` inside `young_b`.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `ds_v` - `!llvm.ptr` domain state SSA name.
/// * `slot` - `(fptr, ptr_ty)` field address SSA name and type.
///
/// # Returns
/// `i1` SSA name that is `true` when `fptr` lies inside `[young_start, young_end)`.
fn emit_caml_modify_nursery_check_llvm(
    st: &mut FnEmitState,
    ds_v: &str,
    slot: (&str, &str),
) -> String {
    let (fptr, ptr_ty) = slot;
    let fptr_i = st.fresh_val();
    let start_idx = st.fresh_val();
    let start_gep = st.fresh_val();
    let ystart = st.fresh_val();
    let end_idx = st.fresh_val();
    let end_gep = st.fresh_val();
    let yend = st.fresh_val();
    let ysz = st.fresh_val();
    let dst_off = st.fresh_val();
    let dst_y = st.fresh_val();

    st.lines.push(format!(
        "    {fptr_i} = llvm.ptrtoint {fptr} : {ptr_ty} to i64"
    ));
    st.lines.push(format!(
        "    {start_idx} = llvm.mlir.constant({DOMAIN_YOUNG_START_WORD} : i64) : i64"
    ));
    st.lines.push(format!(
        "    {start_gep} = llvm.getelementptr {ds_v}[{start_idx}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines.push(format!(
        "    {ystart} = llvm.load {start_gep} : !llvm.ptr -> i64"
    ));
    st.lines.push(format!(
        "    {end_idx} = llvm.mlir.constant({DOMAIN_YOUNG_END_WORD} : i64) : i64"
    ));
    st.lines.push(format!(
        "    {end_gep} = llvm.getelementptr {ds_v}[{end_idx}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines.push(format!(
        "    {yend} = llvm.load {end_gep} : !llvm.ptr -> i64"
    ));
    st.lines
        .push(format!("    {ysz} = llvm.sub {yend}, {ystart} : i64"));
    st.lines
        .push(format!("    {dst_off} = llvm.sub {fptr_i}, {ystart} : i64"));
    st.lines.push(format!(
        "    {dst_y} = llvm.icmp \"ult\" {dst_off}, {ysz} : i64"
    ));
    dst_y
}

/// Expands `oml.poll_safepoint(%ds)` into inline `young_ptr >= young_limit` check + cold `@olang_rt_call_gc`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `operands` - `[domain]`.
fn emit_poll_safepoint_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    operands: &[SsaVal],
) {
    let ds_s = oml_op_at(operands, 0);
    mctx.require_rt_fn("olang_rt_call_gc", &["!llvm.ptr", "i64"], None);
    let ds_v = st.use_val(ds_s);
    let yp = st.fresh_val();
    let c1 = st.fresh_val();
    let lgep = st.fresh_val();
    let ylim = st.fresh_val();
    let ok = st.fresh_val();
    let slow_b = st.fresh_block();
    let cont_b = st.fresh_block();
    st.lines
        .push(format!("    {yp} = llvm.load {ds_v} : !llvm.ptr -> i64"));
    st.lines.push(format!(
        "    {c1} = llvm.mlir.constant({DOMAIN_YOUNG_LIMIT_WORD} : i64) : i64"
    ));
    st.lines.push(format!(
        "    {lgep} = llvm.getelementptr {ds_v}[{c1}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines
        .push(format!("    {ylim} = llvm.load {lgep} : !llvm.ptr -> i64"));
    st.lines
        .push(format!(r#"    {ok} = llvm.icmp "uge" {yp}, {ylim} : i64"#));
    st.lines.push(format!(
        "    llvm.cond_br {ok} weights([2000, 1]), {cont_b}, {slow_b}"
    ));

    st.lines.push(format!("  {slow_b}:"));
    st.pre_safepoint_cold(mctx, plan, site_key);
    let z0 = st.fresh_val();
    st.lines
        .push(format!("    {z0} = llvm.mlir.constant(0 : i64) : i64"));
    st.lines.push(format!(
        "    llvm.call @olang_rt_call_gc({ds_v}, {z0}) : (!llvm.ptr, i64) -> ()"
    ));
    st.lines.push(format!("    llvm.br {cont_b}"));

    st.lines.push(format!("  {cont_b}:"));
    st.post_safepoint(plan, site_key);
}

/// Loads the 64-bit GC header word `ptr[-1]` of `blk_s` (reading `alloca_base[0]` directly for stack blocks).
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `blk_s` - `!oml.value` block [`SsaVal`].
///
/// # Returns
/// Loaded `i64` header word SSA name.
fn emit_load_block_header_word(st: &mut FnEmitState, blk_s: SsaVal) -> String {
    let hword = st.fresh_val();
    if let Some((base_ptr, _)) = st.stack_block_ptrs.get(&blk_s.id).cloned() {
        st.lines.push(format!(
            "    {hword} = llvm.load {base_ptr} : !llvm.ptr -> i64"
        ));
    } else if st.val_ty() == "!llvm.ptr<1>" && st.actual_ty(blk_s) != "!llvm.ptr" {
        let bv = st.use_as_val_ty(blk_s);
        let cm1 = st.fresh_val();
        let hptr = st.fresh_val();
        st.lines
            .push(format!("    {cm1} = llvm.mlir.constant(-1 : i64) : i64"));
        st.lines.push(format!(
            "    {hptr} = llvm.getelementptr {bv}[{cm1}] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, i64"
        ));
        st.lines.push(format!(
            "    {hword} = llvm.load {hptr} : !llvm.ptr<1> -> i64"
        ));
    } else {
        let bptr = st.use_as_ty(blk_s, "!llvm.ptr");
        let cm1 = st.fresh_val();
        let hptr = st.fresh_val();
        st.lines
            .push(format!("    {cm1} = llvm.mlir.constant(-1 : i64) : i64"));
        st.lines.push(format!(
            "    {hptr} = llvm.getelementptr {bptr}[{cm1}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
        ));
        st.lines
            .push(format!("    {hword} = llvm.load {hptr} : !llvm.ptr -> i64"));
    }
    hword
}

/// Lowers `oml.make_header`, `oml.header_tag`, and `oml.header_wosize` to `llvm` bit/memory ops.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `op_name` - Header operation name.
/// * `operands` - Operation operands.
/// * `results` - Single result slice.
fn emit_header_llvm_op(
    st: &mut FnEmitState,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    if op_name == "oml.make_header" {
        let wo_s = oml_op_at(operands, 0);
        let tag_s = oml_op_at(operands, 1);
        let res = oml_op_at(results, 0);
        if let (Some(&wo_k), Some(&tag_k)) =
            (st.const_i64.get(&wo_s.id), st.const_i64.get(&tag_s.id))
        {
            st.static_headers.insert(res.id, (wo_k, tag_k));
        }
        let wo_v = st.use_as_i64(wo_s);
        let tag_v = st.use_as_i64(tag_s);
        let c10 = st.fresh_val();
        let cff = st.fresh_val();
        let hi = st.fresh_val();
        let lo = st.fresh_val();
        let hdr = st.fresh_val();
        st.lines
            .push(format!("    {c10} = llvm.mlir.constant(10 : i64) : i64"));
        st.lines
            .push(format!("    {cff} = llvm.mlir.constant(255 : i64) : i64"));
        st.lines
            .push(format!("    {hi} = llvm.shl {wo_v}, {c10} : i64"));
        st.lines
            .push(format!("    {lo} = llvm.and {tag_v}, {cff} : i64"));
        st.lines
            .push(format!("    {hdr} = llvm.or {hi}, {lo} : i64"));
        st.ssa_actual_tys.insert(res.id, "i64");
        st.ssa_names.insert(res.id, hdr);
        return;
    }
    let blk_s = oml_op_at(operands, 0);
    let res = oml_op_at(results, 0);
    let hword = emit_load_block_header_word(st, blk_s);
    let extracted = if op_name == "oml.header_tag" {
        let cff = st.fresh_val();
        let t = st.fresh_val();
        st.lines
            .push(format!("    {cff} = llvm.mlir.constant(255 : i64) : i64"));
        st.lines
            .push(format!("    {t} = llvm.and {hword}, {cff} : i64"));
        t
    } else {
        let c10 = st.fresh_val();
        let w = st.fresh_val();
        st.lines
            .push(format!("    {c10} = llvm.mlir.constant(10 : i64) : i64"));
        st.lines
            .push(format!("    {w} = llvm.lshr {hword}, {c10} : i64"));
        w
    };
    let dst_ty = lower_oml_type_to_llvm_str_with_mode(res.ty, st.gc_mode);
    let out_v = st.coerce_ssa(extracted, "i64", dst_ty);
    st.ssa_actual_tys.insert(res.id, dst_ty);
    st.ssa_names.insert(res.id, out_v);
}

/// Lowers `oml.alloc_small` (including coalesced multi-block bump allocations) to inline bump check + slow-path.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `operands` - `[domain, header]`.
/// * `results` - `[block_val]`.
/// * `attrs` - Optional `coalesced_headers` metadata.
fn emit_alloc_small_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) {
    let ds_s = oml_op_at(operands, 0);
    let hdr_s = oml_op_at(operands, 1);
    let res = oml_op_at(results, 0);
    let ds_v = st.use_val(ds_s);
    let hdr_v = st.use_val(hdr_s);
    let (byte_sz_v, first_hdr_v) =
        if let Some(MlirAttr::DenseI64Array(pairs)) = find_attr(attrs, "coalesced_headers") {
            let w0 = pairs.first().copied().unwrap_or(0);
            let t0 = pairs.get(1).copied().unwrap_or(0);
            let mut total_words: i64 = 0;
            let mut idx = 0;
            while let Some(&wi) = pairs.get(idx) {
                total_words = total_words.saturating_add(wi).saturating_add(1);
                idx = idx.saturating_add(2);
            }
            let total_bytes = total_words.saturating_mul(8);
            let first_packed = (w0 << 10) | (t0 & 0xFF);
            let bsz = st.fresh_val();
            let fhdr = st.fresh_val();
            st.lines.push(format!(
                "    {bsz} = llvm.mlir.constant({total_bytes} : i64) : i64"
            ));
            st.lines.push(format!(
                "    {fhdr} = llvm.mlir.constant({first_packed} : i64) : i64"
            ));
            (bsz, fhdr)
        } else if let Some(&(wo_k, _tag_k)) = st.static_headers.get(&hdr_s.id) {
            let bytes = wo_k.saturating_add(1).saturating_mul(8);
            let bsz = st.fresh_val();
            st.lines.push(format!(
                "    {bsz} = llvm.mlir.constant({bytes} : i64) : i64"
            ));
            (bsz, hdr_v)
        } else {
            let c10 = st.fresh_val();
            let c1 = st.fresh_val();
            let c3 = st.fresh_val();
            let wo = st.fresh_val();
            let words = st.fresh_val();
            let bsz = st.fresh_val();
            st.lines
                .push(format!("    {c10} = llvm.mlir.constant(10 : i64) : i64"));
            st.lines
                .push(format!("    {c1} = llvm.mlir.constant(1 : i64) : i64"));
            st.lines
                .push(format!("    {c3} = llvm.mlir.constant(3 : i64) : i64"));
            st.lines
                .push(format!("    {wo} = llvm.lshr {hdr_v}, {c10} : i64"));
            st.lines
                .push(format!("    {words} = llvm.add {wo}, {c1} : i64"));
            st.lines
                .push(format!("    {bsz} = llvm.shl {words}, {c3} : i64"));
            (bsz, hdr_v)
        };
    let blk_v = emit_inline_bump_alloc(mctx, st, plan, site_key, &ds_v, &byte_sz_v, &first_hdr_v);
    let vt = st.val_ty();
    st.define_typed(res.id, blk_v, vt, plan);
}

/// Computes `(field_ptr_ssa, ptr_ty)` for 64-bit word field `idx_s` of block `blk_s`.
///
/// Under [`GcRootLoweringMode::StatepointStackmaps`], indexes directly in `addrspace(1)` (`!llvm.ptr<1>`)
/// so LLVM's `RewriteStatepointsForGC` tracks derived pointers without `ptrtoint`.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `blk_s` - `!oml.value` block [`SsaVal`].
/// * `idx_s` - Integer word index [`SsaVal`].
///
/// # Returns
/// Pair `(field_ptr_name, ptr_type_str)`.
fn emit_field_gep(st: &mut FnEmitState, blk_s: SsaVal, idx_s: SsaVal) -> (String, &'static str) {
    let iv_raw = st.use_val(idx_s);
    let idx_ty = st.actual_ty(idx_s);
    let iv = if idx_ty == "i64" {
        iv_raw
    } else if matches!(idx_ty, "i1" | "i8" | "i32") {
        let ext = st.fresh_val();
        st.lines
            .push(format!("    {ext} = llvm.sext {iv_raw} : {idx_ty} to i64"));
        ext
    } else {
        st.coerce_ssa(iv_raw, idx_ty, "i64")
    };
    if st.actual_ty(blk_s) == "!llvm.ptr" {
        let bv = st.use_val(blk_s);
        let fptr = st.fresh_val();
        st.lines.push(format!(
            "    {fptr} = llvm.getelementptr inbounds {bv}[{iv}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
        ));
        (fptr, "!llvm.ptr")
    } else if st.val_ty() == "!llvm.ptr<1>" {
        let bv = st.use_as_val_ty(blk_s);
        let fptr = st.fresh_val();
        st.lines.push(format!(
            "    {fptr} = llvm.getelementptr {bv}[{iv}] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, i64"
        ));
        (fptr, "!llvm.ptr<1>")
    } else {
        let bv = st.use_as_i64(blk_s);
        let bptr = st.fresh_val();
        let fptr = st.fresh_val();
        st.lines.push(format!(
            "    {bptr} = llvm.inttoptr {bv} : i64 to !llvm.ptr"
        ));
        st.lines.push(format!(
            "    {fptr} = llvm.getelementptr {bptr}[{iv}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
        ));
        (fptr, "!llvm.ptr")
    }
}

/// Lowers major allocations, closures, and method lookups into `st.lines`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Function [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `block_ops` - Enclosing basic block's operation slice.
/// * `op` - [`GenericOpView`] tuple.
fn emit_runtime_and_atomic_llvm_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    block_ops: &[OpKind],
    op: GenericOpView<'_>,
) {
    let (op_name, operands, results, _attrs) = op;

    match op_name {
        "oml.alloc_shr" | "oml.alloc_double_array" => {
            let ds_s = oml_op_at(operands, 0);
            let arg_s = oml_op_at(operands, 1);
            let res = oml_op_at(results, 0);
            let rt_sym = if op_name == "oml.alloc_shr" {
                "olang_rt_alloc_shr"
            } else {
                "olang_rt_alloc_double_array"
            };
            let vt = st.val_ty();
            mctx.require_rt_fn(rt_sym, &["!llvm.ptr", "i64"], Some(vt));
            let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
            let arg_v = st.use_as_i64(arg_s);
            st.pre_safepoint(mctx, plan, site_key);
            let out = st.fresh_val();
            st.lines.push(format!(
                "    {out} = llvm.call @{rt_sym}({ds_v}, {arg_v}) : (!llvm.ptr, i64) -> {vt}"
            ));
            st.post_safepoint(plan, site_key);
            st.define_typed(res.id, out, vt, plan);
        }
        "oml.alloc_closure" => {
            emit_alloc_closure_llvm(mctx, st, plan, site_key, operands, results);
        }
        "oml.infix_offset" => {
            let base_s = oml_op_at(operands, 0);
            let off_s = oml_op_at(operands, 1);
            let res = oml_op_at(results, 0);
            let off_i64 = st.use_as_i64(off_s);
            let vt = st.val_ty();
            let base_i64 = st.use_as_i64(base_s);
            let c3 = st.fresh_val();
            let byte_off = st.fresh_val();
            let addr_i64 = st.fresh_val();
            st.lines
                .push(format!("    {c3} = llvm.mlir.constant(3 : i64) : i64"));
            st.lines
                .push(format!("    {byte_off} = llvm.shl {off_i64}, {c3} : i64"));
            st.lines.push(format!(
                "    {addr_i64} = llvm.add {base_i64}, {byte_off} : i64"
            ));
            let out = st.coerce_ssa(addr_i64, "i64", vt);
            st.define_typed(res.id, out, vt, plan);
        }
        "oml.apply_closure" => {
            emit_apply_closure_llvm(mctx, st, plan, site_key, block_ops, operands, results);
        }
        "oml.direct_call" => {
            emit_direct_call_llvm(mctx, st, plan, site_key, block_ops, op);
        }
        "oml.lookup_method_cached" => {
            emit_lookup_method_cached_llvm(mctx, st, plan, operands, results);
        }
        _ => emit_fibers_and_atomics_llvm_op(mctx, st, plan, site_key, op),
    }
}

/// Lowers `oml.lookup_method_cached` to a lock-free per-call-site 2-word `{ last_vtable, cached_closure }`
/// inline method cache, falling back to `@olang_rt_lookup_method` on miss.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `operands` - `[recv, tag_hash, cache_slot]`.
/// * `results` - `[method_closure]`.
fn emit_lookup_method_cached_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    let r_s = oml_op_at(operands, 0);
    let h_s = oml_op_at(operands, 1);
    let c_s = oml_op_at(operands, 2);
    let res = oml_op_at(results, 0);
    let vt = st.val_ty();
    mctx.require_leaf_rt_fn("olang_rt_lookup_method", &[vt, "i64", "i64"], Some(vt));
    mctx.require_leaf_rt_fn("olang_rt_note_inline_method_cache", &["!llvm.ptr"], None);
    let cache_sym = mctx.alloc_method_cache_global();
    let rv = st.use_as_val_ty(r_s);
    let rv_i64 = st.use_as_i64(r_s);
    let hv = st.use_as_i64(h_s);
    let cv = st.use_as_i64(c_s);

    let (c0, c1, cache_ptr, cl_slot_ptr) = (
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
    );
    let (tag_bit, is_even, is_nz, is_ptr) = (
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
    );
    let (probe_lbl, hit_lbl, miss_lbl, done_lbl) = (
        st.fresh_block(),
        st.fresh_block(),
        st.fresh_block(),
        st.fresh_block(),
    );

    st.lines
        .push(format!("    {c0} = llvm.mlir.constant(0 : i64) : i64"));
    st.lines
        .push(format!("    {c1} = llvm.mlir.constant(1 : i64) : i64"));
    st.lines.push(format!(
        "    {cache_ptr} = llvm.mlir.addressof @{cache_sym} : !llvm.ptr"
    ));
    st.lines.push(format!(
        "    {cl_slot_ptr} = llvm.getelementptr {cache_ptr}[{c1}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines
        .push(format!("    {tag_bit} = llvm.and {rv_i64}, {c1} : i64"));
    st.lines.push(format!(
        r#"    {is_even} = llvm.icmp "eq" {tag_bit}, {c0} : i64"#
    ));
    st.lines.push(format!(
        r#"    {is_nz} = llvm.icmp "ne" {rv_i64}, {c0} : i64"#
    ));
    st.lines
        .push(format!("    {is_ptr} = llvm.and {is_even}, {is_nz} : i1"));
    st.lines.push(format!(
        "    llvm.cond_br {is_ptr}, {probe_lbl}, {miss_lbl}"
    ));

    st.lines.push(format!("  {probe_lbl}:"));
    let obj_vt = emit_receiver_vtable_load(st, &rv, &rv_i64);
    let (last_vt, vt_eq, vt_nz, is_hit) = (
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
    );
    st.lines.push(format!(
        "    {last_vt} = llvm.load {cache_ptr} : !llvm.ptr -> i64"
    ));
    st.lines.push(format!(
        r#"    {vt_eq} = llvm.icmp "eq" {obj_vt}, {last_vt} : i64"#
    ));
    st.lines.push(format!(
        r#"    {vt_nz} = llvm.icmp "ne" {last_vt}, {c0} : i64"#
    ));
    st.lines
        .push(format!("    {is_hit} = llvm.and {vt_eq}, {vt_nz} : i1"));
    st.lines
        .push(format!("    llvm.cond_br {is_hit}, {hit_lbl}, {miss_lbl}"));

    st.lines.push(format!("  {hit_lbl}:"));
    let cached_cl = st.fresh_val();
    st.lines.push(format!(
        "    {cached_cl} = llvm.load {cl_slot_ptr} : !llvm.ptr -> {vt}"
    ));
    st.lines
        .push(format!("    llvm.br {done_lbl}({cached_cl} : {vt})"));

    emit_lookup_method_cache_miss_blocks(
        st,
        (&miss_lbl, &done_lbl),
        (&rv, &rv_i64, &hv, &cv),
        (&c0, &is_even, &is_nz),
        (&cache_ptr, &cl_slot_ptr),
    );

    let merged_cl = st.fresh_val();
    st.lines.push(format!("  {done_lbl}({merged_cl} : {vt}):"));
    st.define_typed(res.id, merged_cl, vt, plan);
}

/// Emits the cold `^miss_lbl` runtime lookup and `^upd_lbl` 2-word slot update blocks for
/// [`emit_lookup_method_cached_llvm`].
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `labels` - Pair `(miss_lbl, done_lbl)` block labels.
/// * `call_vals` - Tuple `(rv, rv_i64, hv, cv)` receiver, hash, and slot SSA names.
/// * `guards` - Tuple `(c0, is_even, is_nz)` SSA names for pointer guard reuse.
/// * `slot_ptrs` - Pair `(cache_ptr, cl_slot_ptr)` global cache pointers.
fn emit_lookup_method_cache_miss_blocks(
    st: &mut FnEmitState,
    labels: (&str, &str),
    call_vals: (&str, &str, &str, &str),
    guards: (&str, &str, &str),
    slot_ptrs: (&str, &str),
) {
    let vt = st.val_ty();
    let (miss_lbl, done_lbl) = labels;
    let (rv, rv_i64, hv, cv) = call_vals;
    let (c0, is_even, is_nz) = guards;
    let (cache_ptr, cl_slot_ptr) = slot_ptrs;

    st.lines.push(format!("  {miss_lbl}:"));
    let (resolved, is_ptr_miss, upd_lbl) = (st.fresh_val(), st.fresh_val(), st.fresh_block());
    st.lines.push(format!(
        "    {resolved} = llvm.call @olang_rt_lookup_method({rv}, {hv}, {cv}) : ({vt}, i64, i64) -> {vt}"
    ));
    st.lines.push(format!(
        "    {is_ptr_miss} = llvm.and {is_even}, {is_nz} : i1"
    ));
    st.lines.push(format!(
        "    llvm.cond_br {is_ptr_miss}, {upd_lbl}, {done_lbl}({resolved} : {vt})"
    ));

    st.lines.push(format!("  {upd_lbl}:"));
    let upd_vt = emit_receiver_vtable_load(st, rv, rv_i64);
    st.lines
        .push(format!("    llvm.store {c0}, {cache_ptr} : i64, !llvm.ptr"));
    st.lines.push(format!(
        "    llvm.store {resolved}, {cl_slot_ptr} : {vt}, !llvm.ptr"
    ));
    st.lines.push(format!(
        "    llvm.store {upd_vt}, {cache_ptr} : i64, !llvm.ptr"
    ));
    st.lines.push(format!(
        "    llvm.call @olang_rt_note_inline_method_cache({cache_ptr}) : (!llvm.ptr) -> ()"
    ));
    st.lines
        .push(format!("    llvm.br {done_lbl}({resolved} : {vt})"));
}

/// Emits a field-0 vtable word `i64` load from object receiver `rv` (`!llvm.ptr<1>` or `i64`).
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `rv` - Receiver SSA name in `st.val_ty()`.
/// * `rv_i64` - Receiver SSA name coerced to `i64`.
///
/// # Returns
/// Loaded vtable `i64` SSA name.
fn emit_receiver_vtable_load(st: &mut FnEmitState, rv: &str, rv_i64: &str) -> String {
    let out = st.fresh_val();
    if st.val_ty() == "!llvm.ptr<1>" {
        st.lines
            .push(format!("    {out} = llvm.load {rv} : !llvm.ptr<1> -> i64"));
    } else {
        let obj_ptr = st.fresh_val();
        st.lines.push(format!(
            "    {obj_ptr} = llvm.inttoptr {rv_i64} : i64 to !llvm.ptr"
        ));
        st.lines.push(format!(
            "    {out} = llvm.load {obj_ptr} : !llvm.ptr -> i64"
        ));
    }
    out
}

/// Emits `oml.direct_call`, lowering self-recursive `musttail` calls to `llvm.br ^tail_loop_header`
/// when a separated prologue/loop header is active.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `block_ops` - Enclosing block's operations.
/// * `op` - [`GenericOpView`] tuple carrying operands, result, and `callee` attribute.
fn emit_direct_call_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    block_ops: &[OpKind],
    op: GenericOpView<'_>,
) {
    let (_op_name, operands, results, attrs) = op;
    let res = oml_op_at(results, 0);
    let callee = match find_attr(attrs, "callee") {
        Some(MlirAttr::SymRef(s)) => s.clone(),
        _ => String::from("olang_direct_callee"),
    };
    let arg_tys: Vec<&'static str> = operands
        .iter()
        .map(|&op_s| lower_oml_type_to_llvm_str_with_mode(op_s.ty, st.gc_mode))
        .collect();
    let ret_ty = lower_oml_type_to_llvm_str_with_mode(res.ty, st.gc_mode);
    let is_tail = check_tail_position(block_ops, site_key.1, Some(res), st.active_trap_depth);
    let sig_matches = st.fn_param_tys.as_slice() == arg_tys && st.fn_ret_ty == Some(ret_ty);
    if callee == st.fn_sym
        && is_tail == AttrFlag::Enabled
        && sig_matches
        && try_emit_self_tail_loop_br(st, operands)
    {
        return;
    }
    let callee_cc = resolve_callee_cconv(&callee, &mctx.fn_cconvs);
    let callee_is_leaf = st.gc_leaf_fns.contains(&callee);
    let callee_leaf = if callee_is_leaf {
        GcLeafStatus::GcLeaf
    } else {
        GcLeafStatus::MayTriggerGc
    };
    let cc_s = format_call_cconv_prefix(callee_cc);
    let tail_s = format_tail_attr(st, callee_cc, callee_leaf, &arg_tys, Some(ret_ty), is_tail);
    let mut arg_names = Vec::with_capacity(operands.len());
    for (&op_s, &aty) in operands.iter().zip(arg_tys.iter()) {
        arg_names.push(st.use_as_ty(op_s, aty));
    }
    let ext_leaf = if callee_is_leaf {
        GcLeafAttr::LeafNoGc
    } else {
        GcLeafAttr::MayCollect
    };
    mctx.register_extern_fn(&callee, &arg_tys, Some(ret_ty), ext_leaf, callee_cc);
    if is_tail == AttrFlag::Enabled {
        st.clear_all_active_roots();
    } else if !callee_is_leaf {
        st.pre_safepoint(mctx, plan, site_key);
    }
    let out = st.fresh_val();
    st.lines.push(format!(
        "    {out} = llvm.call{cc_s}{tail_s} @{callee}({}) : ({}) -> {ret_ty}",
        arg_names.join(", "),
        arg_tys.join(", ")
    ));
    if is_tail == AttrFlag::Disabled {
        if !callee_is_leaf {
            st.post_safepoint(plan, site_key);
        }
        st.define_typed(res.id, out, ret_ty, plan);
    } else {
        st.ssa_actual_tys.insert(res.id, ret_ty);
        st.ssa_names.insert(res.id, out);
    }
}

/// Emits `llvm.br ^tail_loop_header(...)` for a self-recursive `musttail` call when `st.tail_loop_param_tys` is active.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `call_operands` - Full call operand slice (including leading `%arg0` domain pointer when present).
///
/// # Returns
/// `true` if `llvm.br ^tail_loop_header` was emitted.
fn try_emit_self_tail_loop_br(st: &mut FnEmitState, call_operands: &[SsaVal]) -> bool {
    let Some(loop_tys) = st.tail_loop_param_tys.clone() else {
        return false;
    };
    let skip_cnt = call_operands.len().saturating_sub(loop_tys.len());
    let forwarded = call_operands.get(skip_cnt..).unwrap_or_default();
    let mut names = Vec::with_capacity(loop_tys.len());
    for (&arg_s, &lty) in forwarded.iter().zip(loop_tys.iter()) {
        names.push(st.use_as_ty(arg_s, lty));
    }
    if loop_tys.is_empty() {
        st.lines.push(String::from("    llvm.br ^tail_loop_header"));
    } else {
        st.lines.push(format!(
            "    llvm.br ^tail_loop_header({} : {})",
            names.join(", "),
            loop_tys.join(", ")
        ));
    }
    st.emitted_self_tail_br = true;
    true
}

/// Resolves a 0-capture `code_sym` + `arity` into its deduplicated `@__olang_static_clos_<idx>` global symbol.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `code_sym` - Target code symbol name.
/// * `arity` - Uncurried closure parameter arity.
///
/// # Returns
/// Static closure global symbol name.
fn resolve_static_closure_global_sym(
    mctx: &mut ModuleEmitCtx,
    st: &FnEmitState,
    code_sym: &str,
    arity: i64,
) -> String {
    let vt = st.val_ty();
    let (effective_code_sym, is_uniform) = if let Some(ushim) =
        mctx.try_ensure_uniform_closure_shim(code_sym, (arity, 0, 2), vt, &st.gc_leaf_fns)
    {
        (ushim, true)
    } else if resolve_callee_cconv(code_sym, &mctx.fn_cconvs) == LlvmCallingConv::TailCc {
        (
            mctx.ensure_ccc_shim_for_module_fn(code_sym, &st.gc_leaf_fns),
            false,
        )
    } else {
        (code_sym.to_owned(), false)
    };
    let tagged_arity = if is_uniform {
        arity | (1_i64 << 61)
    } else {
        arity
    };
    mctx.alloc_static_closure_global(effective_code_sym, tagged_arity)
}

/// Emits a static read-only `@__olang_static_clos_<idx>` field-0 pointer reference.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `res_id` - Destination `oml.alloc_closure` SSA ID.
/// * `code_sym` - Target code symbol name.
/// * `arity` - Closure parameter arity.
fn emit_static_closure_ref_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    res_id: u32,
    code_sym: &str,
    arity: i64,
) {
    let clos_sym = resolve_static_closure_global_sym(mctx, st, code_sym, arity);
    emit_global_block_field0_ref(st, plan, res_id, &clos_sym);
}

/// Emits `addressof @<sym> + 8` (`Field 0` of a static constant block) into `res_id`.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `res_id` - Destination SSA ID.
/// * `sym` - Static global block symbol name.
fn emit_global_block_field0_ref(
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    res_id: u32,
    sym: &str,
) {
    let vt = st.val_ty();
    let p = st.fresh_val();
    let base_i = st.fresh_val();
    let c8 = st.fresh_val();
    let fld0 = st.fresh_val();
    st.lines
        .push(format!("    {p} = llvm.mlir.addressof @{sym} : !llvm.ptr"));
    st.lines.push(format!(
        "    {base_i} = llvm.ptrtoint {p} : !llvm.ptr to i64"
    ));
    st.lines
        .push(format!("    {c8} = llvm.mlir.constant(8 : i64) : i64"));
    st.lines
        .push(format!("    {fld0} = llvm.add {base_i}, {c8} : i64"));
    let coerced = st.coerce_ssa(fld0, "i64", vt);
    st.define_typed(res_id, coerced, vt, plan);
}

/// Resolves the `(code_ptr_ssa, is_uniform_clos)` pair for [`emit_alloc_closure_llvm`].
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `code_s` - Closure code-pointer [`SsaVal`].
/// * `ar_s` - Closure arity/packed-info [`SsaVal`].
/// * `env_len` - Number of trailing environment words passed to `oml.alloc_closure`.
///
/// # Returns
/// Pair `(code_ptr_ssa_name, uses_uniform_abi)`.
fn resolve_closure_code_ptr_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    code_s: SsaVal,
    ar_s: SsaVal,
    env_len: usize,
) -> (String, bool) {
    let vt = st.val_ty();
    let orig_sym_opt = st
        .orig_fn_syms
        .get(&code_s.id)
        .or_else(|| st.known_c_syms.get(&code_s.id))
        .cloned();
    if let Some(ref orig_sym) = orig_sym_opt
        && let Some(&ar_packed) = st.const_i64.get(&ar_s.id)
        && ar_packed > 0
    {
        let packed_env_start = ar_packed >> 32;
        let (arity_k, num_caps, rel_env_start) = if packed_env_start >= 2 {
            let infix_pad = usize::try_from(packed_env_start.saturating_sub(2)).unwrap_or(0);
            (
                ar_packed & 0xFFFF_FFFF,
                env_len.saturating_sub(infix_pad),
                packed_env_start,
            )
        } else {
            (ar_packed, env_len, 2)
        };
        if let Some(shim_sym) = mctx.try_ensure_uniform_closure_shim(
            orig_sym,
            (arity_k, num_caps, rel_env_start),
            vt,
            &st.gc_leaf_fns,
        ) {
            let pv = st.fresh_val();
            st.lines.push(format!(
                "    {pv} = llvm.mlir.addressof @{shim_sym} : !llvm.ptr"
            ));
            return (pv, true);
        }
    }
    if let Some(orig_sym) = orig_sym_opt
        && st.closure_only_c_ptrs.contains(&code_s.id)
    {
        let addr_sym = if mctx.module_fns.contains_key(&orig_sym)
            && mctx.fn_cconvs.get(&orig_sym) == Some(&LlvmCallingConv::TailCc)
        {
            mctx.ensure_ccc_shim_for_module_fn(&orig_sym, &st.gc_leaf_fns)
        } else {
            if !mctx.module_fns.contains_key(&orig_sym) && !mctx.extern_fns.contains_key(&orig_sym)
            {
                mctx.extern_globals.insert(orig_sym.clone());
            }
            orig_sym
        };
        let pv = st.fresh_val();
        st.lines.push(format!(
            "    {pv} = llvm.mlir.addressof @{addr_sym} : !llvm.ptr"
        ));
        return (pv, false);
    }
    (st.use_as_ty(code_s, "!llvm.ptr"), false)
}

/// Lowers `oml.alloc_closure` inline bump allocation and code/arity/environment initialization.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `operands` - `[domain, header, code_ptr, arity, env...]`.
/// * `results` - `[closure_val]`.
fn emit_alloc_closure_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    let ds_s = oml_op_at(operands, 0);
    let hdr_s = oml_op_at(operands, 1);
    let code_s = oml_op_at(operands, 2);
    let ar_s = oml_op_at(operands, 3);
    let res = oml_op_at(results, 0);
    if let Some((code_sym, arity)) = plan.static_closures.get(&res.id) {
        emit_static_closure_ref_llvm(mctx, st, plan, res.id, code_sym, *arity);
        return;
    }
    let env_ops = operands.get(4..).unwrap_or_default();
    let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
    let hdr_v = st.use_as_i64(hdr_s);
    let vt = st.val_ty();
    let (code_v, is_uniform_clos) =
        resolve_closure_code_ptr_llvm(mctx, st, code_s, ar_s, env_ops.len());
    let ar_v = st.use_as_i64(ar_s);
    let total_words = i64::try_from(env_ops.len()).unwrap_or(0).saturating_add(3);
    let byte_sz = total_words.saturating_mul(8);
    let bsz_v = st.fresh_val();
    st.lines.push(format!(
        "    {bsz_v} = llvm.mlir.constant({byte_sz} : i64) : i64"
    ));
    let cl_blk = emit_inline_bump_alloc(mctx, st, plan, site_key, &ds_v, &bsz_v, &hdr_v);
    let code_int = st.fresh_val();
    st.lines.push(format!(
        "    {code_int} = llvm.ptrtoint {code_v} : !llvm.ptr to i64"
    ));
    let (bptr, ptr_ty) = if vt == "!llvm.ptr<1>" {
        (cl_blk.clone(), "!llvm.ptr<1>")
    } else {
        let bp = st.fresh_val();
        st.lines.push(format!(
            "    {bp} = llvm.inttoptr {cl_blk} : i64 to !llvm.ptr"
        ));
        (bp, "!llvm.ptr")
    };
    st.lines
        .push(format!("    llvm.store {code_int}, {bptr} : i64, {ptr_ty}"));
    let idx1 = st.fresh_val();
    let ar_shl = st.fresh_val();
    let ar_imm_base = st.fresh_val();
    let p1 = st.fresh_val();
    st.lines
        .push(format!("    {idx1} = llvm.mlir.constant(1 : i64) : i64"));
    st.lines
        .push(format!("    {ar_shl} = llvm.shl {ar_v}, {idx1} : i64"));
    st.lines.push(format!(
        "    {ar_imm_base} = llvm.or {ar_shl}, {idx1} : i64"
    ));
    let ar_imm = if is_uniform_clos {
        let ubit = st.fresh_val();
        let tagged = st.fresh_val();
        st.lines.push(format!(
            "    {ubit} = llvm.mlir.constant({UNIFORM_CLOS_ABI_TAG_I64} : i64) : i64"
        ));
        st.lines.push(format!(
            "    {tagged} = llvm.or {ar_imm_base}, {ubit} : i64"
        ));
        tagged
    } else {
        ar_imm_base
    };
    st.lines.push(format!(
        "    {p1} = llvm.getelementptr {bptr}[{idx1}] : ({ptr_ty}, i64) -> {ptr_ty}, i64"
    ));
    st.lines
        .push(format!("    llvm.store {ar_imm}, {p1} : i64, {ptr_ty}"));
    for (e_idx, &env_s) in env_ops.iter().enumerate() {
        let env_ty = if plan.immediates.contains(&env_s.id) {
            "i64"
        } else {
            vt
        };
        let ev = st.use_as_ty(env_s, env_ty);
        let slot = i64::try_from(e_idx).unwrap_or(0).saturating_add(2);
        let sc = st.fresh_val();
        let sp = st.fresh_val();
        st.lines
            .push(format!("    {sc} = llvm.mlir.constant({slot} : i64) : i64"));
        st.lines.push(format!(
            "    {sp} = llvm.getelementptr {bptr}[{sc}] : ({ptr_ty}, i64) -> {ptr_ty}, i64"
        ));
        st.lines
            .push(format!("    llvm.store {ev}, {sp} : {env_ty}, {ptr_ty}"));
    }
    st.define_typed(res.id, cl_blk, vt, plan);
}

/// Loads `(h_raw, cl_ptr, ptr_ty)` from closure block `(cl_val, cl_i64)` under active pointer representation.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `cl_val` - Closure SSA name in `st.val_ty()`.
/// * `cl_i64` - Closure SSA name in `i64`.
///
/// # Returns
/// Triple `(h_raw_ssa, cl_ptr_ssa, ptr_ty_str)`.
fn load_closure_header_and_ptr(
    st: &mut FnEmitState,
    cl_val: &str,
    cl_i64: &str,
) -> (String, String, &'static str) {
    let h_ptr = st.fresh_val();
    let h_raw = st.fresh_val();
    if st.val_ty() == "!llvm.ptr<1>" {
        let neg1 = st.fresh_val();
        st.lines
            .push(format!("    {neg1} = llvm.mlir.constant(-1 : i64) : i64"));
        st.lines.push(format!(
            "    {h_ptr} = llvm.getelementptr {cl_val}[{neg1}] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, i64"
        ));
        st.lines.push(format!(
            "    {h_raw} = llvm.load {h_ptr} : !llvm.ptr<1> -> i64"
        ));
        (h_raw, cl_val.to_owned(), "!llvm.ptr<1>")
    } else {
        let c8 = st.fresh_val();
        let h_addr = st.fresh_val();
        let bp = st.fresh_val();
        st.lines
            .push(format!("    {c8} = llvm.mlir.constant(8 : i64) : i64"));
        st.lines
            .push(format!("    {h_addr} = llvm.sub {cl_i64}, {c8} : i64"));
        st.lines.push(format!(
            "    {h_ptr} = llvm.inttoptr {h_addr} : i64 to !llvm.ptr"
        ));
        st.lines.push(format!(
            "    {h_raw} = llvm.load {h_ptr} : !llvm.ptr -> i64"
        ));
        st.lines.push(format!(
            "    {bp} = llvm.inttoptr {cl_i64} : i64 to !llvm.ptr"
        ));
        (h_raw, bp, "!llvm.ptr")
    }
}

/// Emits the header (`Closure_tag` / `Infix_tag`), uniform `closinfo` arity, and non-null `code_ptr`
/// guard block for [`emit_inline_apply_fast_path`].
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `cl_pair` - Pair `(cl_val, cl_i64)` holding the closure as `val_ty()` and `i64`.
/// * `consts` - Pair `(c0, c1)` of `0 : i64` and `1 : i64` SSA names.
/// * `expected_closinfo` - Expected uniform `closinfo` word `UNIFORM_CLOS_ABI_TAG_I64 | ((arity << 1) | 1)`.
/// * `labels` - Pair `(dispatch_lbl, slow_lbl)` block labels.
///
/// # Returns
/// Loaded `code_w` (`i64`) SSA name for single-branch uniform indirect dispatch.
fn emit_apply_hdr_check_block(
    st: &mut FnEmitState,
    cl_pair: (&str, &str),
    consts: (&str, &str),
    expected_closinfo: i64,
    labels: (&str, &str),
) -> String {
    let (cl_val, cl_i64) = cl_pair;
    let (c0, c1) = consts;
    let (dispatch_lbl, slow_lbl) = labels;
    let (c255, c247, c_not2, c_ar, c_ar_mask) = (
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
    );
    let (tag_b, tag_diff, tag_masked, tag_ok) = (
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
    );
    let (info_ptr, info_w, info_masked, ar_ok, code_w) = (
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
    );
    let (code_nz, tag_and_ar, fast_ok) = (st.fresh_val(), st.fresh_val(), st.fresh_val());
    st.lines
        .push(format!("    {c255} = llvm.mlir.constant(255 : i64) : i64"));
    st.lines
        .push(format!("    {c247} = llvm.mlir.constant(247 : i64) : i64"));
    st.lines
        .push(format!("    {c_not2} = llvm.mlir.constant(-3 : i64) : i64"));
    st.lines.push(format!(
        "    {c_ar} = llvm.mlir.constant({expected_closinfo} : i64) : i64"
    ));
    st.lines.push(format!(
        "    {c_ar_mask} = llvm.mlir.constant({UNIFORM_CLOS_ARITY_MASK_I64} : i64) : i64"
    ));
    let (h_raw, cl_ptr, ptr_ty) = load_closure_header_and_ptr(st, cl_val, cl_i64);
    st.lines
        .push(format!("    {tag_b} = llvm.and {h_raw}, {c255} : i64"));
    st.lines
        .push(format!("    {tag_diff} = llvm.sub {tag_b}, {c247} : i64"));
    st.lines.push(format!(
        "    {tag_masked} = llvm.and {tag_diff}, {c_not2} : i64"
    ));
    st.lines.push(format!(
        r#"    {tag_ok} = llvm.icmp "eq" {tag_masked}, {c0} : i64"#
    ));
    st.lines.push(format!(
        "    {info_ptr} = llvm.getelementptr {cl_ptr}[{c1}] : ({ptr_ty}, i64) -> {ptr_ty}, i64"
    ));
    st.lines.push(format!(
        "    {info_w} = llvm.load {info_ptr} : {ptr_ty} -> i64"
    ));
    st.lines.push(format!(
        "    {info_masked} = llvm.and {info_w}, {c_ar_mask} : i64"
    ));
    st.lines.push(format!(
        r#"    {ar_ok} = llvm.icmp "eq" {info_masked}, {c_ar} : i64"#
    ));
    st.lines.push(format!(
        "    {code_w} = llvm.load {cl_ptr} : {ptr_ty} -> i64"
    ));
    st.lines.push(format!(
        r#"    {code_nz} = llvm.icmp "ne" {code_w}, {c0} : i64"#
    ));
    st.lines.push(format!(
        "    {tag_and_ar} = llvm.and {tag_ok}, {ar_ok} : i1"
    ));
    st.lines.push(format!(
        "    {fast_ok} = llvm.and {tag_and_ar}, {code_nz} : i1"
    ));
    st.lines.push(format!(
        "    llvm.cond_br {fast_ok}, {dispatch_lbl}, {slow_lbl}"
    ));
    code_w
}

/// Emits the single-branch uniform `(ds, clos_ptr, arg_0, ..., arg_{N-1})` indirect call block
/// for [`emit_inline_apply_fast_path`] (`1` `call_indirect` signature per arity on WebAssembly).
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `labels` - Pair `(dispatch_lbl, done_lbl)` of fast and merge block labels.
/// * `code_w` - Loaded `code_ptr` (`i64`) SSA name from [`emit_apply_hdr_check_block`].
/// * `ds_and_cl` - Pair `(ds_v, cl_val)` of `!llvm.ptr` domain state and `val_ty()` closure pointer.
/// * `arg_vals` - Supplied argument `val_ty()` SSA names (`1..=4`).
/// * `is_tail` - Whether the call site is in tail position.
fn emit_inline_uniform_apply_call(
    st: &mut FnEmitState,
    labels: (&str, &str),
    code_w: &str,
    ds_and_cl: (&str, &str),
    arg_vals: &[String],
    is_tail: AttrFlag,
) {
    let vt = st.val_ty();
    let (dispatch_lbl, done_lbl) = labels;
    let (ds_v, cl_val) = ds_and_cl;
    st.lines.push(format!("  {dispatch_lbl}:"));
    let code_fn = st.fresh_val();
    st.lines.push(format!(
        "    {code_fn} = llvm.inttoptr {code_w} : i64 to !llvm.ptr"
    ));
    let mut all_call_args = Vec::with_capacity(arg_vals.len().saturating_add(2));
    all_call_args.push(ds_v.to_owned());
    all_call_args.push(cl_val.to_owned());
    all_call_args.extend(arg_vals.iter().cloned());
    let mut param_tys = Vec::with_capacity(all_call_args.len());
    param_tys.push("!llvm.ptr");
    param_tys.resize(all_call_args.len(), vt);
    let arm_tail = format_tail_attr(
        st,
        LlvmCallingConv::Ccc,
        GcLeafStatus::MayTriggerGc,
        &param_tys,
        Some(vt),
        is_tail,
    );
    let fast_out = st.fresh_val();
    st.lines.push(format!(
        "    {fast_out} = llvm.call{arm_tail} {code_fn}({}) : !llvm.ptr, ({}) -> {vt}",
        all_call_args.join(", "),
        param_tys.join(", ")
    ));
    if arm_tail == " musttail" {
        st.lines.push(format!("    llvm.return {fast_out} : {vt}"));
    } else {
        st.lines
            .push(format!("    llvm.br {done_lbl}({fast_out} : {vt})"));
    }
}

/// Emits the single-branch uniform exact-arity (`1..=4`) closure fast path falling back to `@olang_rt_apply1..4`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `rt_sym` - Fallback runtime symbol (`"olang_rt_apply1"`..`"olang_rt_apply4"`).
/// * `call_names` - Tuple `(ds_v, cl_val, cl_i64, arg_vals, res_id)`.
/// * `is_tail` - Whether the call site is in tail position.
fn emit_inline_apply_fast_path(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    rt_sym: &'static str,
    call_names: (&str, &str, &str, &[String], u32),
    is_tail: AttrFlag,
) {
    let vt = st.val_ty();
    let (ds_v, cl_val, cl_i64, arg_vals, res_id) = call_names;
    let mut sig = Vec::with_capacity(arg_vals.len().saturating_add(2));
    sig.push("!llvm.ptr");
    sig.resize(arg_vals.len().saturating_add(2), vt);
    mctx.require_rt_fn(rt_sym, &sig, Some(vt));
    if is_tail == AttrFlag::Enabled {
        st.clear_all_active_roots();
    } else {
        st.pre_safepoint(mctx, plan, site_key);
    }

    let (c0, c1, tag_bit, is_even, is_nz, is_ptr) = (
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
    );
    let (chk_lbl, dispatch_lbl, slow_lbl, done_lbl) = (
        st.fresh_block(),
        st.fresh_block(),
        st.fresh_block(),
        st.fresh_block(),
    );

    st.lines
        .push(format!("    {c0} = llvm.mlir.constant(0 : i64) : i64"));
    st.lines
        .push(format!("    {c1} = llvm.mlir.constant(1 : i64) : i64"));
    st.lines
        .push(format!("    {tag_bit} = llvm.and {cl_i64}, {c1} : i64"));
    st.lines.push(format!(
        r#"    {is_even} = llvm.icmp "eq" {tag_bit}, {c0} : i64"#
    ));
    st.lines.push(format!(
        r#"    {is_nz} = llvm.icmp "ne" {cl_i64}, {c0} : i64"#
    ));
    st.lines
        .push(format!("    {is_ptr} = llvm.and {is_even}, {is_nz} : i1"));
    st.lines
        .push(format!("    llvm.cond_br {is_ptr}, {chk_lbl}, {slow_lbl}"));

    st.lines.push(format!("  {chk_lbl}:"));
    let expected_closinfo =
        UNIFORM_CLOS_ABI_TAG_I64 | ((i64::try_from(arg_vals.len()).unwrap_or(1) << 1) | 1);
    let code_w = emit_apply_hdr_check_block(
        st,
        (cl_val, cl_i64),
        (&c0, &c1),
        expected_closinfo,
        (&dispatch_lbl, &slow_lbl),
    );

    emit_inline_uniform_apply_call(
        st,
        (&dispatch_lbl, &done_lbl),
        &code_w,
        (ds_v, cl_val),
        arg_vals,
        is_tail,
    );

    st.lines.push(format!("  {slow_lbl}:"));
    let slow_tail = format_tail_attr(
        st,
        LlvmCallingConv::Ccc,
        GcLeafStatus::MayTriggerGc,
        &sig,
        Some(vt),
        is_tail,
    );
    let slow_out = st.fresh_val();
    let args_str = arg_vals.join(", ");
    let sig_str = sig.join(", ");
    st.lines.push(format!(
        "    {slow_out} = llvm.call{slow_tail} @{rt_sym}({ds_v}, {cl_val}, {args_str}) : ({sig_str}) -> {vt}"
    ));
    if slow_tail == " musttail" {
        st.lines.push(format!("    llvm.return {slow_out} : {vt}"));
    } else {
        st.lines
            .push(format!("    llvm.br {done_lbl}({slow_out} : {vt})"));
    }

    let merged_out = st.fresh_val();
    st.lines.push(format!("  {done_lbl}({merged_out} : {vt}):"));
    if is_tail == AttrFlag::Enabled {
        st.ssa_actual_tys.insert(res_id, vt);
        st.ssa_names.insert(res_id, merged_out);
    } else {
        st.post_safepoint(plan, site_key);
        st.define_typed(res_id, merged_out, vt, plan);
    }
}

/// Lowers `oml.apply_closure` to inline exact-arity fast paths, `@olang_rt_apply1..4`, or `@olang_rt_apply_n`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `block_ops` - Enclosing basic block's operation slice.
/// * `operands` - `[domain, closure, args...]`.
/// * `results` - `[result_val]`.
fn emit_apply_closure_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    block_ops: &[OpKind],
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    let ds_s = oml_op_at(operands, 0);
    let cl_s = oml_op_at(operands, 1);
    let res = oml_op_at(results, 0);
    let call_args = operands.get(2..).unwrap_or_default();
    let is_tail = check_tail_position(block_ops, site_key.1, Some(res), st.active_trap_depth);
    let vt = st.val_ty();
    let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
    let cl_val = st.use_as_val_ty(cl_s);
    if (1..=4).contains(&call_args.len()) {
        let cl_i64 = if vt == "i64" {
            cl_val.clone()
        } else {
            st.coerce_ssa(cl_val.clone(), vt, "i64")
        };
        let arg_vals: Vec<String> = call_args.iter().map(|&a| st.use_as_val_ty(a)).collect();
        let rt_sym = match call_args.len() {
            1 => "olang_rt_apply1",
            2 => "olang_rt_apply2",
            3 => "olang_rt_apply3",
            _ => "olang_rt_apply4",
        };
        emit_inline_apply_fast_path(
            mctx,
            st,
            plan,
            site_key,
            rt_sym,
            (&ds_v, &cl_val, &cl_i64, &arg_vals, res.id),
            is_tail,
        );
        return;
    }
    mctx.require_rt_fn(
        "olang_rt_apply_n",
        &["!llvm.ptr", vt, "i64", "!llvm.ptr"],
        Some(vt),
    );
    let param_cnt = i64::try_from(call_args.len()).unwrap_or(0);
    let cnt_v = st.fresh_val();
    st.lines.push(format!(
        "    {cnt_v} = llvm.mlir.constant({param_cnt} : i64) : i64"
    ));
    let buf_ptr = st.scratch_arg_buf.clone().unwrap_or_default();
    for (idx, &a_s) in call_args.iter().enumerate() {
        let ic = st.fresh_val();
        let ep = st.fresh_val();
        st.lines
            .push(format!("    {ic} = llvm.mlir.constant({idx} : i64) : i64"));
        st.lines.push(format!(
            "    {ep} = llvm.getelementptr {buf_ptr}[{ic}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
        ));
        if st.actual_ty(a_s) == "!llvm.ptr<1>" {
            let av = st.use_val(a_s);
            st.lines.push(format!(
                "    llvm.store {av}, {ep} : !llvm.ptr<1>, !llvm.ptr"
            ));
        } else {
            let av = st.use_as_i64(a_s);
            st.lines
                .push(format!("    llvm.store {av}, {ep} : i64, !llvm.ptr"));
        }
    }
    st.pre_safepoint(mctx, plan, site_key);
    let out = st.fresh_val();
    st.lines.push(format!(
        "    {out} = llvm.call @olang_rt_apply_n({ds_v}, {cl_val}, {cnt_v}, {buf_ptr}) : (!llvm.ptr, {vt}, i64, !llvm.ptr) -> {vt}"
    ));
    st.post_safepoint(plan, site_key);
    st.define_typed(res.id, out, vt, plan);
}

/// Lowers OCaml 5 fiber stack-switching ops and `[@atomic]` / `Atomic.t` ops into `st.lines`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Function [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `op` - [`GenericOpView`] tuple.
fn emit_fibers_and_atomics_llvm_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    op: GenericOpView<'_>,
) {
    let (op_name, operands, results, _attrs) = op;
    let vt = st.val_ty();
    match op_name {
        "oml.alloc_fiber" => {
            let retc_op = oml_op_at(operands, 0);
            let exnc_op = oml_op_at(operands, 1);
            let effc_op = oml_op_at(operands, 2);
            let res = oml_op_at(results, 0);
            mctx.require_rt_fn("olang_rt_alloc_stack", &[vt, vt, vt], Some("!llvm.ptr"));
            let ret_handler = st.use_as_val_ty(retc_op);
            let exn_handler = st.use_as_val_ty(exnc_op);
            let eff_handler = st.use_as_val_ty(effc_op);
            st.pre_safepoint(mctx, plan, site_key);
            let fib = st.fresh_val();
            st.lines.push(format!(
                "    {fib} = llvm.call @olang_rt_alloc_stack({ret_handler}, {exn_handler}, {eff_handler}) : ({vt}, {vt}, {vt}) -> !llvm.ptr"
            ));
            st.post_safepoint(plan, site_key);
            st.ssa_actual_tys.insert(res.id, "!llvm.ptr");
            st.ssa_names.insert(res.id, fib);
        }
        "oml.runstack" | "oml.resume_fiber" => {
            let fiber_op = oml_op_at(operands, 0);
            let callee_op = oml_op_at(operands, 1);
            let arg_op = oml_op_at(operands, 2);
            let res = oml_op_at(results, 0);
            let rt_sym = if op_name == "oml.runstack" {
                "olang_rt_runstack"
            } else {
                "olang_rt_resume"
            };
            mctx.require_rt_fn(rt_sym, &["!llvm.ptr", vt, vt], Some(vt));
            let fv = st.use_as_ty(fiber_op, "!llvm.ptr");
            let fnv = st.use_as_val_ty(callee_op);
            let av = st.use_as_val_ty(arg_op);
            st.pre_safepoint(mctx, plan, site_key);
            let out = st.fresh_val();
            st.lines.push(format!(
                "    {out} = llvm.call @{rt_sym}({fv}, {fnv}, {av}) : (!llvm.ptr, {vt}, {vt}) -> {vt}"
            ));
            st.post_safepoint(plan, site_key);
            st.refresh_domain_state_after_fiber_switch(mctx);
            st.define_typed(res.id, out, vt, plan);
        }
        "oml.perform_switch" | "oml.discontinue_fiber" | "oml.reperform_unhandled" => {
            let p0_s = oml_op_at(operands, 0);
            let p1_s = oml_op_at(operands, 1);
            let res = oml_op_at(results, 0);
            let rt_sym = match op_name {
                "oml.perform_switch" => "olang_rt_perform",
                "oml.discontinue_fiber" => "olang_rt_discontinue",
                _ => "olang_rt_reperform",
            };
            mctx.require_rt_fn(rt_sym, &["!llvm.ptr", vt], Some(vt));
            let p0v = st.use_as_ty(p0_s, "!llvm.ptr");
            let p1v = st.use_as_val_ty(p1_s);
            st.pre_safepoint(mctx, plan, site_key);
            let out = st.fresh_val();
            st.lines.push(format!(
                "    {out} = llvm.call @{rt_sym}({p0v}, {p1v}) : (!llvm.ptr, {vt}) -> {vt}"
            ));
            st.post_safepoint(plan, site_key);
            st.refresh_domain_state_after_fiber_switch(mctx);
            st.define_typed(res.id, out, vt, plan);
        }
        _ => emit_atomics_llvm_op(mctx, st, plan, site_key, op),
    }
}

/// Resolves a standalone `Atomic.t` cell (`word 0` pointer) as `(ptr_ssa, ptr_ty)`.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `cell_s` - `Atomic.t` `!oml.value` [`SsaVal`].
///
/// # Returns
/// Pair `(ptr_name, ptr_ty_str)`.
fn emit_atomic_cell_ptr(st: &mut FnEmitState, cell_s: SsaVal) -> (String, &'static str) {
    if st.val_ty() == "!llvm.ptr<1>" {
        (st.use_as_val_ty(cell_s), "!llvm.ptr<1>")
    } else {
        let cv = st.use_as_i64(cell_s);
        let p = st.fresh_val();
        st.lines
            .push(format!("    {p} = llvm.inttoptr {cv} : i64 to !llvm.ptr"));
        (p, "!llvm.ptr")
    }
}

/// Lowers `Atomic.t` and OCaml 5.4/5.5.2 `[@atomic]` interior field ops into `llvm` atomic instructions.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Function [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `op` - [`GenericOpView`] tuple.
fn emit_atomics_llvm_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    op: GenericOpView<'_>,
) {
    let (op_name, operands, results, _attrs) = op;
    let vt = st.val_ty();
    match op_name {
        // Standalone `Atomic.t` + OCaml 5.4/5.5.2 `[@atomic]` interior field ops (Bugfix #1 acquire load!).
        "oml.atomic_load_acq" => {
            let cell_s = oml_op_at(operands, 0);
            let res = oml_op_at(results, 0);
            let (ptr, ptr_ty) = emit_atomic_cell_ptr(st, cell_s);
            let loaded = st.fresh_val();
            st.lines.push(format!(
                "    {loaded} = llvm.load {ptr} atomic acquire {{alignment = 8 : i64}} : {ptr_ty} -> {vt}"
            ));
            st.define_typed(res.id, loaded, vt, plan);
        }
        "oml.atomic_field_load_acq" => {
            let b_s = oml_op_at(operands, 0);
            let i_s = oml_op_at(operands, 1);
            let res = oml_op_at(results, 0);
            let (fptr, ptr_ty) = emit_field_gep(st, b_s, i_s);
            let loaded = st.fresh_val();
            st.lines.push(format!(
                "    {loaded} = llvm.load {fptr} atomic acquire {{alignment = 8 : i64}} : {ptr_ty} -> {vt}"
            ));
            st.define_typed(res.id, loaded, vt, plan);
        }
        "oml.atomic_store_rel" => {
            let cell_s = oml_op_at(operands, 1);
            let des_s = oml_op_at(operands, 2);
            let (ptr, ptr_ty) = emit_atomic_cell_ptr(st, cell_s);
            let dv = st.use_as_val_ty(des_s);
            let prev = st.fresh_val();
            st.lines.push(format!(
                "    {prev} = llvm.atomicrmw xchg {ptr}, {dv} acq_rel : {ptr_ty}, {vt}"
            ));
            emit_post_atomic_write_barrier_llvm(mctx, st, (&ptr, ptr_ty), &prev, &dv);
        }
        "oml.atomic_field_store_rel" => {
            let b_s = oml_op_at(operands, 1);
            let i_s = oml_op_at(operands, 2);
            let des_s = oml_op_at(operands, 3);
            let (fptr, ptr_ty) = emit_field_gep(st, b_s, i_s);
            let dv = st.use_as_val_ty(des_s);
            let prev = st.fresh_val();
            st.lines.push(format!(
                "    {prev} = llvm.atomicrmw xchg {fptr}, {dv} acq_rel : {ptr_ty}, {vt}"
            ));
            emit_post_atomic_write_barrier_llvm(mctx, st, (&fptr, ptr_ty), &prev, &dv);
        }
        "oml.atomic_field_xchg_seqcst" => {
            let b_s = oml_op_at(operands, 1);
            let i_s = oml_op_at(operands, 2);
            let des_s = oml_op_at(operands, 3);
            let res = oml_op_at(results, 0);
            let (fptr, ptr_ty) = emit_field_gep(st, b_s, i_s);
            let dv = st.use_as_val_ty(des_s);
            let prev = st.fresh_val();
            st.lines.push(format!(
                "    {prev} = llvm.atomicrmw xchg {fptr}, {dv} seq_cst : {ptr_ty}, {vt}"
            ));
            emit_post_atomic_write_barrier_llvm(mctx, st, (&fptr, ptr_ty), &prev, &dv);
            st.define_typed(res.id, prev, vt, plan);
        }
        "oml.atomic_cas_seqcst" | "oml.atomic_field_cas_seqcst" => {
            emit_atomic_cas_llvm(mctx, st, op_name, operands, results);
        }
        "oml.atomic_faa_seqcst" | "oml.atomic_field_faa_seqcst" => {
            emit_atomic_faa_llvm(st, plan, op_name, operands, results);
        }
        _ => emit_ffi_exn_and_scalar_llvm_op(mctx, st, plan, site_key, op),
    }
}

/// Emits an inline double-immediate check (`((old_val & new_val) & 1) != 0`) after an atomic RMW,
/// calling leaf `@olang_rt_atomic_write_barrier(slot_ptr, old_val, new_val)` only when at least one
/// of `old_val` or `new_val` is a heap block pointer.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `slot` - `(slot_ptr_ssa, ptr_ty)` pair.
/// * `old_v` - Replaced value SSA name (of `st.val_ty()`).
/// * `new_v` - Stored value SSA name (of `st.val_ty()`).
fn emit_post_atomic_write_barrier_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    slot: (&str, &'static str),
    old_v: &str,
    new_v: &str,
) {
    let (ptr_v, ptr_ty) = slot;
    let vt = st.val_ty();
    mctx.require_rt_fn("olang_rt_atomic_write_barrier", &[ptr_ty, vt, vt], None);
    let old_i = st.coerce_ssa(old_v.to_owned(), vt, "i64");
    let new_i = st.coerce_ssa(new_v.to_owned(), vt, "i64");
    let both_and = st.fresh_val();
    let both_imm = st.fresh_val();
    let bar_b = st.fresh_block();
    let cont_b = st.fresh_block();
    st.lines
        .push(format!("    {both_and} = llvm.and {old_i}, {new_i} : i64"));
    st.lines.push(format!(
        "    {both_imm} = llvm.trunc {both_and} : i64 to i1"
    ));
    st.lines.push(format!(
        "    llvm.cond_br {both_imm} weights([2000, 1]), {cont_b}, {bar_b}"
    ));
    st.lines.push(format!("  {bar_b}:"));
    st.lines.push(format!(
        "    llvm.call @olang_rt_atomic_write_barrier({ptr_v}, {old_v}, {new_v}) : ({ptr_ty}, {vt}, {vt}) -> ()"
    ));
    st.lines.push(format!("    llvm.br {cont_b}"));
    st.lines.push(format!("  {cont_b}:"));
}

/// Emits `llvm.cmpxchg ... seq_cst seq_cst` + post-success `@olang_rt_atomic_write_barrier` for
/// `oml.atomic_cas_seqcst` and `oml.atomic_field_cas_seqcst`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `op_name` - Atomic CAS operation name.
/// * `operands` - Operation operands.
/// * `results` - Single boolean result slice.
fn emit_atomic_cas_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    let res = oml_op_at(results, 0);
    let ((ptr_v, ptr_ty), exp_s, des_s) = if op_name == "oml.atomic_cas_seqcst" {
        let c_s = oml_op_at(operands, 1);
        let e_s = oml_op_at(operands, 2);
        let d_s = oml_op_at(operands, 3);
        (emit_atomic_cell_ptr(st, c_s), e_s, d_s)
    } else {
        let b_s = oml_op_at(operands, 1);
        let i_s = oml_op_at(operands, 2);
        let e_s = oml_op_at(operands, 3);
        let d_s = oml_op_at(operands, 4);
        (emit_field_gep(st, b_s, i_s), e_s, d_s)
    };
    let vt = st.val_ty();
    let ev = st.use_as_val_ty(exp_s);
    let dv = st.use_as_val_ty(des_s);
    let pair = st.fresh_val();
    let ok = st.fresh_val();
    let chk_b = st.fresh_block();
    let after_b = st.fresh_block();
    st.lines.push(format!(
        "    {pair} = llvm.cmpxchg {ptr_v}, {ev}, {dv} seq_cst seq_cst : {ptr_ty}, {vt}"
    ));
    st.lines.push(format!(
        "    {ok} = llvm.extractvalue {pair}[1] : !llvm.struct<({vt}, i1)>"
    ));
    st.lines
        .push(format!("    llvm.cond_br {ok}, {chk_b}, {after_b}"));
    st.lines.push(format!("  {chk_b}:"));
    emit_post_atomic_write_barrier_llvm(mctx, st, (&ptr_v, ptr_ty), &ev, &dv);
    st.lines.push(format!("    llvm.br {after_b}"));
    st.lines.push(format!("  {after_b}:"));
    let dst_ty = lower_oml_type_to_llvm_str_with_mode(res.ty, st.gc_mode);
    let out_v = st.coerce_ssa(ok, "i1", dst_ty);
    st.ssa_actual_tys.insert(res.id, dst_ty);
    st.ssa_names.insert(res.id, out_v);
}

/// Emits single-instruction tagged `llvm.atomicrmw add ptr, (tagged_delta - 1) seq_cst` for atomic fetch-and-add.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `op_name` - Atomic FAA operation name.
/// * `operands` - Operation operands.
/// * `results` - Single `!oml.value` result slice.
fn emit_atomic_faa_llvm(
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    let res = oml_op_at(results, 0);
    let ((ptr_v, ptr_ty), delta_s) = if op_name == "oml.atomic_faa_seqcst" {
        let c_s = oml_op_at(operands, 0);
        let d_s = oml_op_at(operands, 1);
        (emit_atomic_cell_ptr(st, c_s), d_s)
    } else {
        let b_s = oml_op_at(operands, 0);
        let i_s = oml_op_at(operands, 1);
        let d_s = oml_op_at(operands, 2);
        (emit_field_gep(st, b_s, i_s), d_s)
    };
    let dv = st.use_as_i64(delta_s);
    let c1 = st.fresh_val();
    let scaled_delta = st.fresh_val();
    let prev = st.fresh_val();
    st.lines
        .push(format!("    {c1} = llvm.mlir.constant(1 : i64) : i64"));
    st.lines
        .push(format!("    {scaled_delta} = llvm.sub {dv}, {c1} : i64"));
    st.lines.push(format!(
        "    {prev} = llvm.atomicrmw add {ptr_v}, {scaled_delta} seq_cst : {ptr_ty}, i64"
    ));
    st.define_typed(res.id, prev, "i64", plan);
}

/// Resolves formal LLVM C-ABI argument types and coerced SSA names for `oml.c_call_noalloc`,
/// unpacking `c_arg_tys` when heterogeneous arguments were packed into `i64` for IRDL verification.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `args` - Variadic `oml.c_call_noalloc` argument [`SsaVal`] slice (excluding `callee_ptr`).
/// * `attrs` - Operation attribute slice.
///
/// # Returns
/// Pair `(arg_llvm_types, coerced_arg_ssa_names)`.
fn resolve_c_call_noalloc_args(
    st: &mut FnEmitState,
    args: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> (Vec<&'static str>, Vec<String>) {
    let packed_tys: Vec<&str> = match find_attr(attrs, "c_arg_tys") {
        Some(MlirAttr::Str(s)) => s.split(',').collect(),
        _ => Vec::new(),
    };
    let mut arg_tys = Vec::with_capacity(args.len());
    let mut arg_names = Vec::with_capacity(args.len());
    for (idx, &a_s) in args.iter().enumerate() {
        let aty = match packed_tys.get(idx).copied() {
            Some("f64") => "f64",
            Some("i32") => "i32",
            _ => lower_oml_type_to_llvm_str_with_mode(
                a_s.ty,
                GcRootLoweringMode::ShadowStackFallback,
            ),
        };
        arg_tys.push(aty);
        arg_names.push(st.use_as_ty(a_s, aty));
    }
    (arg_tys, arg_names)
}

/// Lowers `oml.c_call_noalloc` (including `c_ret_void`, `wasm_may_gc`, and `[@@wasm_import]` passthroughs).
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `operands` - `[callee_ptr, args...]`.
/// * `results` - `[res]`.
/// * `attrs` - Operation attributes (`c_ret_void`, `wasm_may_gc`, `wasm_import_module`, `wasm_import_name`).
fn emit_c_call_noalloc_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) {
    let c_s = oml_op_at(operands, 0);
    let res = oml_op_at(results, 0);
    let args = operands.get(1..).unwrap_or_default();
    if args.is_empty()
        && st.known_c_syms.get(&c_s.id).map(String::as_str) == Some("caml_domain_state_ptr")
        && let Some(cached_ds) = st.cached_domain_state_ptr.clone()
    {
        st.define_typed(res.id, cached_ds, "!llvm.ptr", plan);
        return;
    }
    let (arg_tys, arg_names) = resolve_c_call_noalloc_args(st, args, attrs);
    let is_void = matches!(
        find_attr(attrs, "c_ret_void"),
        Some(MlirAttr::Flag(AttrFlag::Enabled))
    );
    let may_gc = matches!(
        find_attr(attrs, "wasm_may_gc"),
        Some(MlirAttr::Flag(AttrFlag::Enabled))
    );
    let wasm_imp = match (
        find_attr(attrs, "wasm_import_module"),
        find_attr(attrs, "wasm_import_name"),
    ) {
        (Some(MlirAttr::Str(m)), Some(MlirAttr::Str(n))) => Some((m.clone(), n.clone())),
        _ => None,
    };
    let leaf = if may_gc {
        GcLeafAttr::MayCollect
    } else {
        GcLeafAttr::LeafNoGc
    };
    if may_gc {
        st.pre_safepoint(mctx, plan, site_key);
    }
    let join_args = arg_names.join(", ");
    let join_tys = arg_tys.join(", ");
    if is_void {
        if let Some(sym) = st.known_c_syms.get(&c_s.id).cloned() {
            mctx.register_extern_fn_full(
                &sym,
                &arg_tys,
                None,
                leaf,
                LlvmCallingConv::Ccc,
                wasm_imp,
            );
            st.lines.push(format!(
                "    llvm.call @{sym}({join_args}) : ({join_tys}) -> ()"
            ));
        } else {
            let fn_ptr = st.use_as_ty(c_s, "!llvm.ptr");
            st.lines.push(format!(
                "    llvm.call {fn_ptr}({join_args}) : !llvm.ptr, ({join_tys}) -> ()"
            ));
        }
        if may_gc {
            st.post_safepoint(plan, site_key);
        }
        let unit_v = st.fresh_val();
        st.lines
            .push(format!("    {unit_v} = llvm.mlir.constant(1 : i64) : i64"));
        let dst_ty = st.preferred_ssa_ty(res, plan);
        let coerced = st.coerce_ssa(unit_v, "i64", dst_ty);
        st.define_typed(res.id, coerced, dst_ty, plan);
        return;
    }
    let ret_ty =
        lower_oml_type_to_llvm_str_with_mode(res.ty, GcRootLoweringMode::ShadowStackFallback);
    let out = st.fresh_val();
    if let Some(sym) = st.known_c_syms.get(&c_s.id).cloned() {
        mctx.register_extern_fn_full(
            &sym,
            &arg_tys,
            Some(ret_ty),
            leaf,
            LlvmCallingConv::Ccc,
            wasm_imp,
        );
        st.lines.push(format!(
            "    {out} = llvm.call @{sym}({join_args}) : ({join_tys}) -> {ret_ty}"
        ));
    } else {
        let fn_ptr = st.use_as_ty(c_s, "!llvm.ptr");
        st.lines.push(format!(
            "    {out} = llvm.call {fn_ptr}({join_args}) : !llvm.ptr, ({join_tys}) -> {ret_ty}"
        ));
    }
    if may_gc {
        st.post_safepoint(plan, site_key);
    }
    let dst_ty = st.preferred_ssa_ty(res, plan);
    let coerced = st.coerce_ssa(out, ret_ty, dst_ty);
    st.define_typed(res.id, coerced, dst_ty, plan);
}

/// Lowers `c_call_noalloc`, `c_call_gc`, exception traps, `const_block_global`, `frametable_anchor`,
/// and embedded `llvm.*` scalar/float ops.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Function [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `op` - Generic operation components `(op_name, operands, results, attrs)`.
fn emit_ffi_exn_and_scalar_llvm_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    op: GenericOpView<'_>,
) {
    let (op_name, operands, results, attrs) = op;

    match op_name {
        "oml.c_call_noalloc" => {
            emit_c_call_noalloc_llvm(mctx, st, plan, site_key, operands, results, attrs);
        }
        "oml.c_call_gc" => {
            emit_c_call_gc_llvm(mctx, st, plan, site_key, operands, results);
        }
        _ => emit_exn_and_scalar_llvm_op(
            mctx,
            st,
            (plan, site_key),
            op_name,
            operands,
            results,
            attrs,
        ),
    }
}

/// Lowers `oml.c_call_gc`, emitting direct `llvm.call @olang_global_*()` / `llvm.call @olang_prim_*(i64)`
/// calls on the active OCaml fiber stack for cross-unit slot accessors and routing true C FFI functions
/// through `@olang_rt_c_call_gc`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Function [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `operands` - Operation operands `[domain_state, callee_ptr, args...]`.
/// * `results` - Single `!oml.value` result slice.
fn emit_c_call_gc_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    let ds_s = oml_op_at(operands, 0);
    let c_s = oml_op_at(operands, 1);
    let res = oml_op_at(results, 0);
    let vt = st.val_ty();
    let ffi_operands = operands.get(2..).unwrap_or_default();
    if let Some(sym) = st.known_c_syms.get(&c_s.id).cloned()
        && ((sym.starts_with("olang_global_") && ffi_operands.is_empty())
            || (sym.starts_with("olang_prim_") && ffi_operands.len() == 1))
    {
        mctx.extern_globals.remove(&sym);
        let out_i64 = st.fresh_val();
        if ffi_operands.is_empty() {
            mctx.register_extern_fn_full(
                &sym,
                &[],
                Some("i64"),
                GcLeafAttr::MayCollect,
                LlvmCallingConv::Ccc,
                None,
            );
            st.pre_safepoint(mctx, plan, site_key);
            st.lines
                .push(format!("    {out_i64} = llvm.call @{sym}() : () -> i64"));
        } else {
            let arg0 = st.use_as_i64(oml_op_at(ffi_operands, 0));
            mctx.register_extern_fn_full(
                &sym,
                &["i64"],
                Some("i64"),
                GcLeafAttr::MayCollect,
                LlvmCallingConv::Ccc,
                None,
            );
            st.pre_safepoint(mctx, plan, site_key);
            st.lines.push(format!(
                "    {out_i64} = llvm.call @{sym}({arg0}) : (i64) -> i64"
            ));
        }
        st.post_safepoint(plan, site_key);
        let out = st.coerce_ssa(out_i64, "i64", vt);
        st.define_typed(res.id, out, vt, plan);
        return;
    }
    mctx.require_rt_fn(
        "olang_rt_c_call_gc",
        &["!llvm.ptr", "!llvm.ptr", "i64", "!llvm.ptr"],
        Some(vt),
    );
    let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
    let fn_ptr = st.use_as_ty(c_s, "!llvm.ptr");
    let param_count = i64::try_from(ffi_operands.len()).unwrap_or(0);
    let count_ssa = st.fresh_val();
    st.lines.push(format!(
        "    {count_ssa} = llvm.mlir.constant({param_count} : i64) : i64"
    ));
    let stack_buf = st.scratch_arg_buf.clone().unwrap_or_default();
    for (i, &a_s) in ffi_operands.iter().enumerate() {
        let ic = st.fresh_val();
        let ep = st.fresh_val();
        st.lines
            .push(format!("    {ic} = llvm.mlir.constant({i} : i64) : i64"));
        st.lines.push(format!(
            "    {ep} = llvm.getelementptr {stack_buf}[{ic}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
        ));
        if st.actual_ty(a_s) == "!llvm.ptr<1>" {
            let av = st.use_val(a_s);
            st.lines.push(format!(
                "    llvm.store {av}, {ep} : !llvm.ptr<1>, !llvm.ptr"
            ));
        } else {
            let av = st.use_as_i64(a_s);
            st.lines
                .push(format!("    llvm.store {av}, {ep} : i64, !llvm.ptr"));
        }
    }
    st.pre_safepoint(mctx, plan, site_key);
    let out = st.fresh_val();
    st.lines.push(format!(
        "    {out} = llvm.call @olang_rt_c_call_gc({ds_v}, {fn_ptr}, {count_ssa}, {stack_buf}) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> {vt}"
    ));
    st.post_safepoint(plan, site_key);
    st.define_typed(res.id, out, vt, plan);
}

/// Emits zero-allocation inline CFG `oml.push_exn_trap {inline_cfg = true}` (`@olang_rt_push_inline_exn_trap` + `@olang_rt_arch_setjmp`).
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan_site` - `(plan, site_key)` pair.
/// * `ds_s` - `!oml.domain_state` [`SsaVal`].
/// * `res` - Trap-token `i64` result [`SsaVal`].
fn emit_inline_cfg_push_trap_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan_site: (&GcLivenessPlan, (usize, usize)),
    ds_s: SsaVal,
    res: SsaVal,
) {
    let (plan, site_key) = plan_site;
    st.flush_nursery_cursor();
    st.pre_safepoint(mctx, plan, site_key);
    mctx.require_leaf_rt_fn(
        "olang_rt_push_inline_exn_trap",
        &["!llvm.ptr"],
        Some("!llvm.ptr"),
    );
    mctx.require_leaf_rt_fn("olang_rt_arch_setjmp", &["!llvm.ptr"], Some("i64"));
    let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
    let (jmp_ptr, sj_rc, trap_i64, z0, is_unwind, one_v, tok) = (
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
    );
    st.lines.push(format!(
        "    {jmp_ptr} = llvm.call @olang_rt_push_inline_exn_trap({ds_v}) : (!llvm.ptr) -> !llvm.ptr"
    ));
    st.lines.push(format!(
        "    {sj_rc} = llvm.call @olang_rt_arch_setjmp({jmp_ptr}) : (!llvm.ptr) -> i64"
    ));
    st.lines.push(format!(
        "    {trap_i64} = llvm.ptrtoint {jmp_ptr} : !llvm.ptr to i64"
    ));
    st.lines
        .push(format!("    {z0} = llvm.mlir.constant(0 : i64) : i64"));
    st.lines.push(format!(
        "    {is_unwind} = llvm.icmp \"ne\" {sj_rc}, {z0} : i64"
    ));
    st.lines
        .push(format!("    {one_v} = llvm.mlir.constant(1 : i64) : i64"));
    st.lines.push(format!(
        "    {tok} = llvm.select {is_unwind}, {one_v}, {trap_i64} : i1, i64"
    ));
    st.active_trap_depth = st.active_trap_depth.saturating_add(1);
    st.ssa_actual_tys.insert(res.id, "i64");
    st.ssa_names.insert(res.id, tok);
}

/// Emits outlined `WebAssembly` `oml.wasm_{try_call,try_res,env_load,env_store}` operations.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan_site` - `(plan, site_key)` pair.
/// * `op_name` - `"oml.wasm_*"` operation name.
/// * `operands` - Operation operands.
/// * `results` - Operation results.
/// * `attrs` - Operation attributes.
fn emit_wasm_inline_try_llvm_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan_site: (&GcLivenessPlan, (usize, usize)),
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) {
    let (plan, site_key) = plan_site;
    let slot_i64 = match find_attr(attrs, "slot") {
        Some(MlirAttr::I64(s)) => *s,
        _ => 0,
    };
    let call_id = match find_attr(attrs, "call_id") {
        Some(MlirAttr::I64(c)) => *c,
        _ => 0,
    };
    match op_name {
        "oml.wasm_try_call" => {
            st.flush_nursery_cursor();
            let ds_s = oml_op_at(operands, 0);
            let res = oml_op_at(results, 0);
            let callee = match find_attr(attrs, "callee") {
                Some(MlirAttr::SymRef(s)) => s.clone(),
                _ => String::new(),
            };
            let env_ptr = st
                .wasm_try_env_ptrs
                .get(&call_id)
                .cloned()
                .unwrap_or_default();
            for (idx, &op_s) in operands.iter().enumerate() {
                let word = st.use_as_i64(op_s);
                let (ic, ep) = (st.fresh_val(), st.fresh_val());
                st.lines
                    .push(format!("    {ic} = llvm.mlir.constant({idx} : i64) : i64"));
                st.lines.push(format!(
                    "    {ep} = llvm.getelementptr inbounds {env_ptr}[{ic}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
                ));
                st.lines
                    .push(format!("    llvm.store {word}, {ep} : i64, !llvm.ptr"));
            }
            mctx.require_rt_fn(
                "olang_rt_wasm_try_inline",
                &["!llvm.ptr", "!llvm.ptr", "!llvm.ptr", "!llvm.ptr"],
                Some("i64"),
            );
            let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
            let fn_ptr = st.fresh_val();
            let null_p = st.fresh_val();
            st.lines.push(format!(
                "    {fn_ptr} = llvm.mlir.addressof @{callee} : !llvm.ptr"
            ));
            st.lines
                .push(format!("    {null_p} = llvm.mlir.zero : !llvm.ptr"));
            st.pre_safepoint(mctx, plan, site_key);
            let (rc, z0, caught) = (st.fresh_val(), st.fresh_val(), st.fresh_val());
            st.lines.push(format!(
                "    {rc} = llvm.call @olang_rt_wasm_try_inline({ds_v}, {fn_ptr}, {env_ptr}, {null_p}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64"
            ));
            st.post_safepoint(plan, site_key);
            st.lines
                .push(format!("    {z0} = llvm.mlir.constant(0 : i64) : i64"));
            st.lines
                .push(format!("    {caught} = llvm.icmp \"ne\" {rc}, {z0} : i64"));
            st.define_typed(res.id, caught, "i1", plan);
        }
        "oml.wasm_try_res" | "oml.wasm_env_load" => {
            let res = oml_op_at(results, 0);
            let base_ptr = if op_name == "oml.wasm_try_res" {
                st.wasm_try_env_ptrs
                    .get(&call_id)
                    .cloned()
                    .unwrap_or_default()
            } else {
                st.use_as_ty(oml_op_at(operands, 0), "!llvm.ptr")
            };
            let (ic, ep, raw_w) = (st.fresh_val(), st.fresh_val(), st.fresh_val());
            st.lines.push(format!(
                "    {ic} = llvm.mlir.constant({slot_i64} : i64) : i64"
            ));
            st.lines.push(format!(
                "    {ep} = llvm.getelementptr inbounds {base_ptr}[{ic}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
            ));
            st.lines
                .push(format!("    {raw_w} = llvm.load {ep} : !llvm.ptr -> i64"));
            let dst_ty = lower_oml_type_to_llvm_str_with_mode(res.ty, st.gc_mode);
            let out = st.coerce_ssa(raw_w, "i64", dst_ty);
            st.define_typed(res.id, out, dst_ty, plan);
        }
        _ => {
            let base_ptr = st.use_as_ty(oml_op_at(operands, 0), "!llvm.ptr");
            let val_w = st.use_as_i64(oml_op_at(operands, 1));
            let (ic, ep) = (st.fresh_val(), st.fresh_val());
            st.lines.push(format!(
                "    {ic} = llvm.mlir.constant({slot_i64} : i64) : i64"
            ));
            st.lines.push(format!(
                "    {ep} = llvm.getelementptr inbounds {base_ptr}[{ic}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
            ));
            st.lines
                .push(format!("    llvm.store {val_w}, {ep} : i64, !llvm.ptr"));
        }
    }
}

/// Lowers exception traps/raises, static block globals, and embedded `llvm.*` scalar/float ops.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan_site` - Function `(&GcLivenessPlan, (block_idx, op_idx))` pair.
/// * `op_name` - Operation name string.
/// * `operands` - Operation operands.
/// * `results` - Operation results.
/// * `attrs` - Operation attributes.
fn emit_exn_and_scalar_llvm_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan_site: (&GcLivenessPlan, (usize, usize)),
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) {
    let (plan, _) = plan_site;
    let vt = st.val_ty();
    match op_name {
        "oml.push_exn_trap" => {
            let ds_s = oml_op_at(operands, 0);
            let res = oml_op_at(results, 0);
            if crate::inline_try::is_inline_cfg_trap_attrs(attrs) {
                emit_inline_cfg_push_trap_llvm(mctx, st, plan_site, ds_s, res);
            } else {
                mctx.require_leaf_rt_fn("olang_rt_push_exn_trap", &["!llvm.ptr"], Some("i64"));
                let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
                let tok = st.fresh_val();
                st.lines.push(format!(
                    "    {tok} = llvm.call @olang_rt_push_exn_trap({ds_v}) : (!llvm.ptr) -> i64"
                ));
                st.active_trap_depth = st.active_trap_depth.saturating_add(1);
                st.ssa_actual_tys.insert(res.id, "i64");
                st.ssa_names.insert(res.id, tok);
            }
        }
        "oml.pop_exn_trap" => {
            let ds_s = oml_op_at(operands, 0);
            let tok_s = oml_op_at(operands, 1);
            let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
            let tok_v = st.use_as_i64(tok_s);
            if crate::inline_try::is_inline_cfg_trap_attrs(attrs) {
                mctx.require_leaf_rt_fn(
                    "olang_rt_release_inline_exn_trap",
                    &["!llvm.ptr", "i64"],
                    None,
                );
                st.lines.push(format!(
                    "    llvm.call @olang_rt_release_inline_exn_trap({ds_v}, {tok_v}) : (!llvm.ptr, i64) -> ()"
                ));
            } else {
                mctx.require_leaf_rt_fn("olang_rt_pop_exn_trap", &["!llvm.ptr", "i64"], None);
                st.lines.push(format!(
                    "    llvm.call @olang_rt_pop_exn_trap({ds_v}, {tok_v}) : (!llvm.ptr, i64) -> ()"
                ));
            }
            st.active_trap_depth = st.active_trap_depth.saturating_sub(1);
        }
        "oml.caught_exn" => {
            let ds_s = oml_op_at(operands, 0);
            let res = oml_op_at(results, 0);
            mctx.require_leaf_rt_fn("olang_rt_take_caught_exn", &["!llvm.ptr"], Some(vt));
            let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
            let out = st.fresh_val();
            st.lines.push(format!(
                "    {out} = llvm.call @olang_rt_take_caught_exn({ds_v}) : (!llvm.ptr) -> {vt}"
            ));
            st.define_typed(res.id, out, vt, plan);
        }
        "oml.wasm_try_call" | "oml.wasm_try_res" | "oml.wasm_env_load" | "oml.wasm_env_store" => {
            emit_wasm_inline_try_llvm_op(mctx, st, plan_site, op_name, operands, results, attrs);
        }
        "oml.raise_value" => {
            let ds_s = oml_op_at(operands, 0);
            let exn_s = oml_op_at(operands, 1);
            let res = oml_op_at(results, 0);
            mctx.require_rt_fn("olang_rt_raise", &["!llvm.ptr", vt], None);
            let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
            let exn_v = st.use_as_val_ty(exn_s);
            st.lines.push(format!(
                "    llvm.call @olang_rt_raise({ds_v}, {exn_v}) : (!llvm.ptr, {vt}) -> ()"
            ));
            let unit_i64 = st.fresh_val();
            st.lines.push(format!(
                "    {unit_i64} = llvm.mlir.constant(1 : i64) : i64"
            ));
            let out = st.coerce_ssa(unit_i64, "i64", vt);
            st.define_typed(res.id, out, vt, plan);
        }
        "oml.const_block_global" => {
            emit_const_block_global_llvm(mctx, st, plan, oml_op_at(results, 0), attrs);
        }
        _ => emit_scalar_llvm_passthrough(st, op_name, operands, results, attrs),
    }
}

/// Lowers `oml.const_block_global` for static strings, shared per-class `@__olang_vtable_*` globals,
/// and raw symbol/function address blocks.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `res` - Result [`SsaVal`].
/// * `attrs` - Operation attributes.
fn emit_const_block_global_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    res: SsaVal,
    attrs: &[(String, MlirAttr)],
) {
    let vt = st.val_ty();
    let sym = match find_attr(attrs, "sym_name") {
        Some(MlirAttr::Str(s)) => s.clone(),
        _ => String::from("olang_const_global"),
    };
    if let Some(MlirAttr::Str(text)) = find_attr(attrs, "string_value") {
        mctx.string_globals.insert(sym.clone(), text.clone());
        emit_global_block_field0_ref(st, plan, res.id, &sym);
        return;
    }
    if let Some(MlirAttr::DenseI64Array(hashes)) = find_attr(attrs, "vtable_hashes") {
        if !mctx.vtable_globals.contains_key(&sym) {
            let syms_csv = match find_attr(attrs, "callees") {
                Some(MlirAttr::Str(s)) => s.as_str(),
                _ => "",
            };
            let arities: &[i64] = match find_attr(attrs, "vtable_arities") {
                Some(MlirAttr::DenseI64Array(a)) => a.as_slice(),
                _ => &[],
            };
            let code_syms: Vec<&str> = syms_csv.split(',').filter(|s| !s.is_empty()).collect();
            let mut entries = Vec::with_capacity(hashes.len());
            for (idx, &tag_hash) in hashes.iter().enumerate() {
                if let Some(&csym) = code_syms.get(idx) {
                    let ar = arities.get(idx).copied().unwrap_or(1);
                    let clos_sym = resolve_static_closure_global_sym(mctx, st, csym, ar);
                    entries.push((clos_sym, tag_hash));
                }
            }
            mctx.vtable_globals.insert(sym.clone(), entries);
        }
        emit_global_block_field0_ref(st, plan, res.id, &sym);
        return;
    }
    st.orig_fn_syms.insert(res.id, sym.clone());
    let addr_sym = if mctx.fn_cconvs.get(&sym) == Some(&LlvmCallingConv::TailCc) {
        mctx.ensure_ccc_shim_for_module_fn(&sym, &st.gc_leaf_fns)
    } else {
        if !mctx.module_fns.contains_key(&sym) && !mctx.extern_fns.contains_key(&sym) {
            mctx.extern_globals.insert(sym.clone());
        }
        sym
    };
    let p = st.fresh_val();
    let iv = st.fresh_val();
    st.lines.push(format!(
        "    {p} = llvm.mlir.addressof @{addr_sym} : !llvm.ptr"
    ));
    st.lines
        .push(format!("    {iv} = llvm.ptrtoint {p} : !llvm.ptr to i64"));
    let coerced = st.coerce_ssa(iv, "i64", vt);
    st.define_typed(res.id, coerced, vt, plan);
}

/// Maps an `llvm.icmp` integer predicate code (`0..=9`) to its MLIR 23 mnemonic string.
///
/// # Arguments
/// * `attrs` - Operation attribute slice carrying `predicate`.
///
/// # Returns
/// Canonical `llvm.icmp` predicate string (`"eq"`, `"ne"`, `"slt"`, `"sle"`, etc.).
fn llvm_icmp_pred_mnemonic(attrs: &[(String, MlirAttr)]) -> &'static str {
    match find_attr(attrs, "predicate") {
        Some(MlirAttr::I64(1)) => "ne",
        Some(MlirAttr::I64(2)) => "slt",
        Some(MlirAttr::I64(3)) => "sle",
        Some(MlirAttr::I64(4)) => "sgt",
        Some(MlirAttr::I64(5)) => "sge",
        Some(MlirAttr::I64(6)) => "ult",
        Some(MlirAttr::I64(7)) => "ule",
        Some(MlirAttr::I64(8)) => "ugt",
        Some(MlirAttr::I64(9)) => "uge",
        _ => "eq",
    }
}

/// Emits embedded `llvm.*` unary/binary scalar, float, comparison, and cast instructions.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `op_name` - `llvm.*` operation name.
/// * `operands` - Operation operands.
/// * `results` - Operation results.
/// * `attrs` - Operation attributes.
fn emit_scalar_llvm_passthrough(
    st: &mut FnEmitState,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) {
    let src = oml_op_at(operands, 0);
    let res = oml_op_at(results, 0);
    match op_name {
        "llvm.bitcast" | "llvm.trunc" | "llvm.sext" | "llvm.zext" | "llvm.sitofp"
        | "llvm.fptosi" => {
            let sty = lower_oml_type_to_llvm_str_with_mode(
                src.ty,
                GcRootLoweringMode::ShadowStackFallback,
            );
            let dty = lower_oml_type_to_llvm_str_with_mode(
                res.ty,
                GcRootLoweringMode::ShadowStackFallback,
            );
            let sv = st.use_as_ty(src, sty);
            let out = st.fresh_val();
            st.lines
                .push(format!("    {out} = {op_name} {sv} : {sty} to {dty}"));
            st.ssa_actual_tys.insert(res.id, dty);
            st.ssa_names.insert(res.id, out);
        }
        "llvm.inttoptr" => {
            let sv = st.use_as_i64(src);
            let out = st.fresh_val();
            st.lines
                .push(format!("    {out} = llvm.inttoptr {sv} : i64 to !llvm.ptr"));
            st.ssa_actual_tys.insert(res.id, "!llvm.ptr");
            st.ssa_names.insert(res.id, out);
        }
        "llvm.ptrtoint" => {
            let sv = st.use_as_ty(src, "!llvm.ptr");
            let out = st.fresh_val();
            st.lines
                .push(format!("    {out} = llvm.ptrtoint {sv} : !llvm.ptr to i64"));
            st.ssa_actual_tys.insert(res.id, "i64");
            st.ssa_names.insert(res.id, out);
        }
        "llvm.fneg" => {
            let sv = st.use_as_ty(src, "f64");
            let out = st.fresh_val();
            st.lines.push(format!("    {out} = llvm.fneg {sv} : f64"));
            st.ssa_actual_tys.insert(res.id, "f64");
            st.ssa_names.insert(res.id, out);
        }
        "llvm.fadd" | "llvm.fsub" | "llvm.fmul" => {
            let r_s = oml_op_at(operands, 1);
            let lv = st.use_as_ty(src, "f64");
            let rv = st.use_as_ty(r_s, "f64");
            let out = st.fresh_val();
            st.lines.push(format!(
                "    {out} = {op_name} {lv}, {rv} {{fastmathFlags = #llvm.fastmath<contract>}} : f64"
            ));
            st.ssa_actual_tys.insert(res.id, "f64");
            st.ssa_names.insert(res.id, out);
        }
        "llvm.add" | "llvm.sub" | "llvm.mul" | "llvm.sdiv" | "llvm.srem" | "llvm.and"
        | "llvm.or" | "llvm.xor" | "llvm.shl" | "llvm.lshr" | "llvm.ashr" | "llvm.fdiv" => {
            let r_s = oml_op_at(operands, 1);
            let ty = lower_oml_type_to_llvm_str_with_mode(
                res.ty,
                GcRootLoweringMode::ShadowStackFallback,
            );
            let lv = st.use_as_ty(src, ty);
            let rv = st.use_as_ty(r_s, ty);
            let out = st.fresh_val();
            st.lines
                .push(format!("    {out} = {op_name} {lv}, {rv} : {ty}"));
            st.ssa_actual_tys.insert(res.id, ty);
            st.ssa_names.insert(res.id, out);
        }
        "llvm.icmp" if operands.len() >= 2 => {
            let r_s = oml_op_at(operands, 1);
            let lv = st.use_as_i64(src);
            let rv = st.use_as_i64(r_s);
            let pred_s = llvm_icmp_pred_mnemonic(attrs);
            let out = st.fresh_val();
            st.lines.push(format!(
                r#"    {out} = llvm.icmp "{pred_s}" {lv}, {rv} : i64"#
            ));
            st.ssa_actual_tys.insert(res.id, "i1");
            st.ssa_names.insert(res.id, out);
        }
        _ => {}
    }
}

/// Formats branch arguments `(%v0, %v1 : t0, t1)` for `llvm.br` / `llvm.cond_br`, coercing
/// forwarded values to match the target block's preferred parameter types.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `args` - Forwarded [`SsaVal`] slice.
/// * `dest_params` - Target block's formal parameter [`SsaVal`] slice.
///
/// # Returns
/// Formatted suffix string (`""` when `args` is empty).
fn format_br_args(
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    args: &[SsaVal],
    dest_params: &[SsaVal],
) -> String {
    if args.is_empty() {
        return String::new();
    }
    let mut names = Vec::with_capacity(args.len());
    let mut tys = Vec::with_capacity(args.len());
    for (idx, &a) in args.iter().enumerate() {
        let target_param = dest_params.get(idx).copied().unwrap_or(a);
        let target_ty = st.preferred_ssa_ty(target_param, plan);
        names.push(st.use_as_ty(a, target_ty));
        tys.push(target_ty);
    }
    format!("({} : {})", names.join(", "), tys.join(", "))
}

/// Indicates whether formal parameter `%arg0` of an `oml` function is `*mut CamlDomainState`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DomainArgPresence {
    /// `%arg0` carries `*mut CamlDomainState`.
    Present,
    /// Function does not take a leading `*mut CamlDomainState` argument.
    Absent,
}

/// Collects root SSA IDs in `plan.root_slots` guaranteed to be defined and spilled in `^entry`
/// prior to the first GC safepoint or CFG branch terminator.
///
/// # Arguments
/// * `fn_spec` - Canonicalized [`FunctionSpec`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `gc_leaf_fns` - Intra-module `GcLeaf` function symbols.
///
/// # Returns
/// Set of root SSA IDs needing no upfront zero-initialization store in `^entry`.
fn collect_pre_safepoint_initialized_roots(
    fn_spec: &FunctionSpec,
    plan: &GcLivenessPlan,
    gc_leaf_fns: &BTreeSet<String>,
) -> BTreeSet<u32> {
    let mut pre_init = BTreeSet::new();
    for entry_blk in fn_spec.blocks.iter().take(1) {
        for arg in &entry_blk.args {
            if plan.root_slots.contains_key(&arg.id) {
                pre_init.insert(arg.id);
            }
        }
        for op in &entry_blk.ops {
            if is_gc_safepoint_op(op, &plan.static_closures, gc_leaf_fns, &plan.immediates)
                || matches!(
                    op,
                    OpKind::CfBr { .. }
                        | OpKind::CfCondBr { .. }
                        | OpKind::CfSwitch { .. }
                        | OpKind::FuncReturn { .. }
                )
            {
                break;
            }
            let mut defs = BTreeSet::new();
            collect_op_defs(op, &mut defs);
            for d in defs {
                if plan.root_slots.contains_key(&d) {
                    pre_init.insert(d);
                }
            }
        }
    }
    pre_init
}

/// Placement policy for deferred `WasmLinearShadowStack` `CamlRootsBlock` linking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WasmPreheaderPolicy {
    /// `work_block_idx` has zero incoming loop backedges; link directly at the top of `^bb{work_block_idx}`.
    InlineAtWorkBlock,
    /// `work_block_idx` is an inner loop header; synthesize `^wasm_roots_prehdr` on the `^bb0 -> ^bb{work_block_idx}` edge.
    SynthesizeLoopPreheader,
}

/// Deferred `CamlRootsBlock` header initialization sunk to a dominating non-leaf block under `WasmLinearShadowStack`.
struct DeferredWasmRootsLink {
    /// Dominating work-entry basic block index where `CamlRootsBlock` must be linked into `local_roots`.
    work_block_idx: usize,
    /// Complete set of basic block indices reachable from `work_block_idx` (all strictly dominated by `work_block_idx`).
    work_sub_blocks: BTreeSet<usize>,
    /// Whether `work_block_idx` requires a dedicated loop preheader to hoist linking outside loop backedges.
    preheader_policy: WasmPreheaderPolicy,
    /// Deferred root-slot GEP pointers whose `0 : i64` initialization stores were sunk out of `^bb0`.
    uninit_slot_ptrs: Vec<String>,
    /// Whether `%arg0` is `*mut CamlDomainState`.
    domain_arg: DomainArgPresence,
    /// Entry-allocated coalesced `[CamlRootsBlock | root_slots]` `!llvm.ptr` SSA name.
    rb_v: String,
    /// Root slot count `K >= 1`.
    count: usize,
    /// Zero `i64` constant SSA name defined in `^entry`.
    zero_v: String,
}

/// Checks whether block `b_idx` of `fn_spec` contains zero safepoints with live `%gc_frame` roots in `plan`.
///
/// # Arguments
/// * `fn_spec` - Canonicalized [`FunctionSpec`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `b_idx` - 0-based basic block index.
///
/// # Returns
/// `true` when `b_idx` has zero safepoints carrying live `%gc_frame` roots.
fn block_has_zero_rooted_safepoints(
    fn_spec: &FunctionSpec,
    plan: &GcLivenessPlan,
    b_idx: usize,
) -> bool {
    let op_cnt = fn_spec.blocks.get(b_idx).map_or(0, |b| b.ops.len());
    !(0..op_cnt).any(|op_idx| {
        plan.live_across_op
            .get(&(b_idx, op_idx))
            .is_some_and(|live| !live.is_empty())
    })
}

/// Collects all basic block indices transitively reachable from `start_idx` in `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - Canonicalized [`FunctionSpec`].
/// * `start_idx` - Starting basic block index.
///
/// # Returns
/// Reachable block index set including `start_idx`.
fn collect_reachable_blocks(fn_spec: &FunctionSpec, start_idx: usize) -> BTreeSet<usize> {
    let mut visited = BTreeSet::new();
    let mut stack = vec![start_idx];
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        for op in fn_spec
            .blocks
            .get(cur)
            .map_or(&[][..], |b| b.ops.as_slice())
        {
            match op {
                OpKind::CfBr { dest, .. } => {
                    stack.push(usize::try_from(dest.raw()).unwrap_or(0));
                }
                OpKind::CfCondBr {
                    true_dest,
                    false_dest,
                    ..
                } => {
                    stack.push(usize::try_from(true_dest.raw()).unwrap_or(0));
                    stack.push(usize::try_from(false_dest.raw()).unwrap_or(0));
                }
                OpKind::CfSwitch {
                    default_dest,
                    cases,
                    ..
                } => {
                    stack.push(usize::try_from(default_dest.raw()).unwrap_or(0));
                    for (_, c_dest, _) in cases {
                        stack.push(usize::try_from(c_dest.raw()).unwrap_or(0));
                    }
                }
                OpKind::Generic { .. } | OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
            }
        }
    }
    visited
}

/// Checks whether block `src_idx` of `fn_spec` terminates with a branch edge targeting `dst_idx`.
///
/// # Arguments
/// * `fn_spec` - Canonicalized [`FunctionSpec`].
/// * `src_idx` - Source basic block index.
/// * `dst_idx` - Target basic block index.
///
/// # Returns
/// `true` if `src_idx`'s terminator branches to `dst_idx`.
fn block_branches_to(fn_spec: &FunctionSpec, src_idx: usize, dst_idx: usize) -> bool {
    let dst_raw = u32::try_from(dst_idx).unwrap_or(u32::MAX);
    match fn_spec.blocks.get(src_idx).and_then(|b| b.ops.last()) {
        Some(OpKind::CfBr { dest, .. }) => dest.raw() == dst_raw,
        Some(OpKind::CfCondBr {
            true_dest,
            false_dest,
            ..
        }) => true_dest.raw() == dst_raw || false_dest.raw() == dst_raw,
        Some(OpKind::CfSwitch {
            default_dest,
            cases,
            ..
        }) => default_dest.raw() == dst_raw || cases.iter().any(|(_, cd, _)| cd.raw() == dst_raw),
        _ => false,
    }
}

/// Discovers a dominating `(work_block_idx, work_sub_blocks, preheader_policy)` subgraph under `WasmLinearShadowStack`
/// when `^bb0` has zero rooted safepoints and branches between disjoint fast-exit subgraphs and `work_block_idx`.
///
/// # Arguments
/// * `fn_spec` - Canonicalized [`FunctionSpec`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `use_tail_loop` - Whether `^tail_loop_header` prologue splitting is active.
///
/// # Returns
/// `Some((work_block_idx, work_sub_blocks, preheader_policy))` when `CamlRootsBlock` linking can be sunk and hoisted.
fn discover_wasm_deferred_link_block(
    fn_spec: &FunctionSpec,
    plan: &GcLivenessPlan,
    use_tail_loop: bool,
) -> Option<(usize, BTreeSet<usize>, WasmPreheaderPolicy)> {
    if use_tail_loop
        || fn_spec.blocks.len() < 3
        || !block_has_zero_rooted_safepoints(fn_spec, plan, 0)
    {
        return None;
    }
    let mut b0_succs = BTreeSet::new();
    match fn_spec.blocks.first().and_then(|b0| b0.ops.last()) {
        Some(OpKind::CfCondBr {
            true_dest,
            false_dest,
            ..
        }) => {
            b0_succs.insert(usize::try_from(true_dest.raw()).unwrap_or(0));
            b0_succs.insert(usize::try_from(false_dest.raw()).unwrap_or(0));
        }
        Some(OpKind::CfSwitch {
            default_dest,
            cases,
            ..
        }) => {
            b0_succs.insert(usize::try_from(default_dest.raw()).unwrap_or(0));
            for (_, cd, _) in cases {
                b0_succs.insert(usize::try_from(cd.raw()).unwrap_or(0));
            }
        }
        _ => return None,
    }
    if b0_succs.contains(&0) || b0_succs.len() < 2 {
        return None;
    }
    let mut fast_sub = BTreeSet::new();
    let mut work_candidates = Vec::new();
    for succ in b0_succs {
        let reach = collect_reachable_blocks(fn_spec, succ);
        if !reach.contains(&0)
            && reach
                .iter()
                .all(|&b| block_has_zero_rooted_safepoints(fn_spec, plan, b))
        {
            fast_sub.extend(reach);
        } else {
            work_candidates.push((succ, reach));
        }
    }
    if fast_sub.is_empty() || work_candidates.len() != 1 {
        return None;
    }
    let (work_idx, work_sub) = work_candidates.pop()?;
    if work_sub.contains(&0)
        || !work_sub.is_disjoint(&fast_sub)
        || work_sub.first() != Some(&work_idx)
        || (1..fn_spec.blocks.len()).any(|b| !fast_sub.contains(&b) && !work_sub.contains(&b))
    {
        return None;
    }
    let has_backedge = work_sub
        .iter()
        .any(|&src| block_branches_to(fn_spec, src, work_idx));
    let policy = if has_backedge {
        WasmPreheaderPolicy::SynthesizeLoopPreheader
    } else {
        WasmPreheaderPolicy::InlineAtWorkBlock
    };
    Some((work_idx, work_sub, policy))
}

/// Resolves the `*mut CamlDomainState` `!llvm.ptr` SSA name (`"%arg0"` or `@caml_domain_state_ptr()`).
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `domain_arg` - [`DomainArgPresence`].
///
/// # Returns
/// `!llvm.ptr` SSA name for `CamlDomainState`.
fn resolve_wasm_domain_ptr(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    domain_arg: DomainArgPresence,
) -> String {
    match domain_arg {
        DomainArgPresence::Present => String::from("%arg0"),
        DomainArgPresence::Absent => {
            mctx.require_leaf_rt_fn("caml_domain_state_ptr", &[], Some("!llvm.ptr"));
            let ds = st.fresh_val();
            st.lines.push(format!(
                "    {ds} = llvm.call @caml_domain_state_ptr() : () -> !llvm.ptr"
            ));
            st.cached_domain_state_ptr = Some(ds.clone());
            ds
        }
    }
}

/// Emits `link_wasm_coalesced_roots_header` for `deferred` at its dominating work block or preheader.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `deferred` - [`DeferredWasmRootsLink`] captured in `^entry`.
fn emit_deferred_wasm_roots_link(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    deferred: &DeferredWasmRootsLink,
) {
    for sp in &deferred.uninit_slot_ptrs {
        st.lines.push(format!(
            "    llvm.store {}, {sp} : i64, !llvm.ptr",
            deferred.zero_v
        ));
    }
    let ds_ptr = resolve_wasm_domain_ptr(mctx, st, deferred.domain_arg);
    let (lr_slot, prev_lr) = link_wasm_coalesced_roots_header(
        st,
        &ds_ptr,
        &deferred.rb_v,
        deferred.count,
        &deferred.zero_v,
    );
    st.wasm_sunk_restore = Some((deferred.work_sub_blocks.clone(), lr_slot, prev_lr));
}

/// Emits a dedicated `^wasm_roots_prehdr` loop preheader block that links `deferred` once outside
/// an inner loop header `^bb{b_idx}` and forwards incoming arguments unconditionally to `^bb{b_idx}`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `b_idx` - Target loop header block index.
/// * `args` - Formal block arguments of `^bb{b_idx}`.
/// * `deferred` - [`DeferredWasmRootsLink`] to emit inside `^wasm_roots_prehdr`.
fn emit_wasm_loop_preheader_block(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    b_idx: usize,
    args: &[SsaVal],
    deferred: &DeferredWasmRootsLink,
) {
    let mut ph_decls = Vec::with_capacity(args.len());
    let mut ph_names = Vec::with_capacity(args.len());
    let mut ph_tys = Vec::with_capacity(args.len());
    for &ba in args {
        let p_name = st.fresh_val();
        let p_ty = st.preferred_ssa_ty(ba, plan);
        ph_decls.push(format!("{p_name}: {p_ty}"));
        ph_names.push(p_name);
        ph_tys.push(p_ty);
    }
    if ph_decls.is_empty() {
        st.lines.push(String::from("  ^wasm_roots_prehdr:"));
    } else {
        st.lines
            .push(format!("  ^wasm_roots_prehdr({}):", ph_decls.join(", ")));
    }
    emit_deferred_wasm_roots_link(mctx, st, deferred);
    if ph_names.is_empty() {
        st.lines.push(format!("    llvm.br ^bb{b_idx}"));
    } else {
        st.lines.push(format!(
            "    llvm.br ^bb{b_idx}({} : {})",
            ph_names.join(", "),
            ph_tys.join(", ")
        ));
    }
}

/// Allocates a single coalesced `[CamlRootsBlock (8 x i64) | root_slots (K x i64)]` stack frame
/// under `WasmLinearShadowStack`, sinking `local_roots` linking when `deferred_work_blk` is `Some`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `fn_spec` - Canonicalized [`FunctionSpec`].
/// * `plan` - Function [`GcLivenessPlan`] with `K = plan.root_slots.len() >= 1`.
/// * `domain_arg` - [`DomainArgPresence`] indicating whether `%arg0` is `*mut CamlDomainState`.
/// * `deferred_work_blk` - Optional dominating `(work_block_idx, work_sub_blocks, preheader_policy)` to sink `local_roots` linking into.
fn init_wasm_coalesced_shadow_frame(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    fn_spec: &FunctionSpec,
    plan: &GcLivenessPlan,
    domain_arg: DomainArgPresence,
    deferred_work_blk: Option<(usize, BTreeSet<usize>, WasmPreheaderPolicy)>,
) {
    let pre_init = collect_pre_safepoint_initialized_roots(fn_spec, plan, &st.gc_leaf_fns);
    let count = plan.root_slots.len();
    let total_words = 8_usize.saturating_add(count);
    let (tot_v, rb_v, zero_v) = (st.fresh_val(), st.fresh_val(), st.fresh_val());
    st.lines.push(format!(
        "    {tot_v} = llvm.mlir.constant({total_words} : i64) : i64"
    ));
    st.lines.push(format!(
        "    {rb_v} = llvm.alloca {tot_v} x i64 {{alignment = 8 : i64}} : (i64) -> !llvm.ptr"
    ));
    st.lines
        .push(format!("    {zero_v} = llvm.mlir.constant(0 : i64) : i64"));
    let mut uninit_slot_ptrs = Vec::new();
    for (&ssa_id, &slot) in &plan.root_slots {
        let word_idx = 8_usize.saturating_add(usize::try_from(slot).unwrap_or(0));
        let (sc, sp) = (st.fresh_val(), st.fresh_val());
        st.lines.push(format!(
            "    {sc} = llvm.mlir.constant({word_idx} : i64) : i64"
        ));
        st.lines.push(format!(
            "    {sp} = llvm.getelementptr inbounds {rb_v}[{sc}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
        ));
        if !pre_init.contains(&ssa_id) {
            if deferred_work_blk.is_some() {
                uninit_slot_ptrs.push(sp.clone());
            } else {
                st.lines
                    .push(format!("    llvm.store {zero_v}, {sp} : i64, !llvm.ptr"));
            }
        }
        st.root_slot_ptrs.insert(ssa_id, sp);
    }
    if let Some((work_block_idx, work_sub_blocks, preheader_policy)) = deferred_work_blk {
        if preheader_policy == WasmPreheaderPolicy::SynthesizeLoopPreheader {
            st.wasm_preheader_target = Some(work_block_idx);
        }
        st.deferred_wasm_link = Some(DeferredWasmRootsLink {
            work_block_idx,
            work_sub_blocks,
            preheader_policy,
            uninit_slot_ptrs,
            domain_arg,
            rb_v,
            count,
            zero_v,
        });
    } else {
        let ds_ptr = resolve_wasm_domain_ptr(mctx, st, domain_arg);
        let _ = link_wasm_coalesced_roots_header(st, &ds_ptr, &rb_v, count, &zero_v);
    }
}

/// Initializes the 8-word `CamlRootsBlock` prefix of `rb_v` and links it into `ds_ptr[9]` (`AbiPtr64`).
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `ds_ptr` - `*mut CamlDomainState` `!llvm.ptr` SSA name.
/// * `rb_v` - Coalesced `[CamlRootsBlock | root_slots]` `!llvm.ptr` SSA name.
/// * `count` - Root slot count `K >= 1`.
/// * `zero_v` - Zero `i64` constant SSA name.
///
/// # Returns
/// Pair `(lr_slot_ptr_ssa, prev_local_roots_i64_ssa)`.
fn link_wasm_coalesced_roots_header(
    st: &mut FnEmitState,
    ds_ptr: &str,
    rb_v: &str,
    count: usize,
    zero_v: &str,
) -> (String, String) {
    for z_idx in 4..8 {
        let (zi_c, zi_p) = (st.fresh_val(), st.fresh_val());
        st.lines.push(format!(
            "    {zi_c} = llvm.mlir.constant({z_idx} : i64) : i64"
        ));
        st.lines.push(format!(
            "    {zi_p} = llvm.getelementptr inbounds {rb_v}[{zi_c}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
        ));
        st.lines
            .push(format!("    llvm.store {zero_v}, {zi_p} : i64, !llvm.ptr"));
    }
    let (nine_v, lr_slot, prev_lr, one_v, ntables_p) = (
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
    );
    let (two_v, cnt_v, nitems_p, three_v, rb_t0) = (
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
    );
    let (eight_v, slots_p, slots_i64, rb_i64) = (
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
    );
    st.lines
        .push(format!("    {nine_v} = llvm.mlir.constant(9 : i64) : i64"));
    st.lines.push(format!(
        "    {lr_slot} = llvm.getelementptr inbounds {ds_ptr}[{nine_v}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines.push(format!(
        "    {prev_lr} = llvm.load {lr_slot} : !llvm.ptr -> i64"
    ));
    st.lines
        .push(format!("    llvm.store {prev_lr}, {rb_v} : i64, !llvm.ptr"));
    st.lines
        .push(format!("    {one_v} = llvm.mlir.constant(1 : i64) : i64"));
    st.lines.push(format!(
        "    {ntables_p} = llvm.getelementptr inbounds {rb_v}[{one_v}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines.push(format!(
        "    llvm.store {one_v}, {ntables_p} : i64, !llvm.ptr"
    ));
    st.lines
        .push(format!("    {two_v} = llvm.mlir.constant(2 : i64) : i64"));
    st.lines.push(format!(
        "    {cnt_v} = llvm.mlir.constant({count} : i64) : i64"
    ));
    st.lines.push(format!(
        "    {nitems_p} = llvm.getelementptr inbounds {rb_v}[{two_v}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines.push(format!(
        "    llvm.store {cnt_v}, {nitems_p} : i64, !llvm.ptr"
    ));
    st.lines
        .push(format!("    {three_v} = llvm.mlir.constant(3 : i64) : i64"));
    st.lines.push(format!(
        "    {rb_t0} = llvm.getelementptr inbounds {rb_v}[{three_v}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines
        .push(format!("    {eight_v} = llvm.mlir.constant(8 : i64) : i64"));
    st.lines.push(format!(
        "    {slots_p} = llvm.getelementptr inbounds {rb_v}[{eight_v}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines.push(format!(
        "    {slots_i64} = llvm.ptrtoint {slots_p} : !llvm.ptr to i64"
    ));
    st.lines.push(format!(
        "    llvm.store {slots_i64}, {rb_t0} : i64, !llvm.ptr"
    ));
    st.lines.push(format!(
        "    {rb_i64} = llvm.ptrtoint {rb_v} : !llvm.ptr to i64"
    ));
    st.lines.push(format!(
        "    llvm.store {rb_i64}, {lr_slot} : i64, !llvm.ptr"
    ));
    st.local_roots_restore = Some((lr_slot.clone(), prev_lr.clone()));
    (lr_slot, prev_lr)
}

/// Allocates and zero-initializes `%gc_frame` stack root slots in the entry block when `plan.root_slots` is non-empty,
/// linking a `CamlRootsBlock` onto `CamlDomainState::local_roots`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `fn_spec` - Canonicalized [`FunctionSpec`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `domain_arg` - [`DomainArgPresence`] indicating whether `%arg0` is `*mut CamlDomainState`.
/// * `use_tail_loop` - Whether `^tail_loop_header` prologue splitting is active.
fn init_gc_frame_alloca(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    fn_spec: &FunctionSpec,
    plan: &GcLivenessPlan,
    domain_arg: DomainArgPresence,
    use_tail_loop: bool,
) {
    let root_slots = &plan.root_slots;
    if root_slots.is_empty() {
        return;
    }
    if st.gc_mode == GcRootLoweringMode::WasmLinearShadowStack {
        let deferred = discover_wasm_deferred_link_block(fn_spec, plan, use_tail_loop);
        init_wasm_coalesced_shadow_frame(mctx, st, fn_spec, plan, domain_arg, deferred);
        return;
    }
    let count = root_slots.len();
    let cnt_v = st.fresh_val();
    let frame_v = st.fresh_val();
    let zero_v = st.fresh_val();
    st.lines.push(format!(
        "    {cnt_v} = llvm.mlir.constant({count} : i64) : i64"
    ));
    st.lines.push(format!(
        "    {frame_v} = llvm.alloca {cnt_v} x i64 : (i64) -> !llvm.ptr"
    ));
    st.lines
        .push(format!("    {zero_v} = llvm.mlir.constant(0 : i64) : i64"));
    let mut by_slot = vec![String::new(); count];
    for (slot, dst) in by_slot.iter_mut().enumerate() {
        let sc = st.fresh_val();
        let sp = st.fresh_val();
        st.lines
            .push(format!("    {sc} = llvm.mlir.constant({slot} : i64) : i64"));
        st.lines.push(format!(
            "    {sp} = llvm.getelementptr {frame_v}[{sc}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
        ));
        st.lines.push(format!(
            "    llvm.store volatile {zero_v}, {sp} : i64, !llvm.ptr"
        ));
        *dst = sp;
    }
    for (&ssa_id, &slot) in root_slots {
        let sp = by_slot
            .get(usize::try_from(slot).unwrap_or(0))
            .cloned()
            .unwrap_or_default();
        st.root_slot_ptrs.insert(ssa_id, sp);
    }
    let ds_ptr = resolve_wasm_domain_ptr(mctx, st, domain_arg);
    link_local_roots_frame(st, &ds_ptr, &frame_v, &cnt_v, &zero_v);
}

/// Allocates and pushes a stack `CamlRootsBlock` onto `ds_ptr`'s `local_roots` list (`offset 9`).
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `ds_ptr` - `*mut CamlDomainState` `!llvm.ptr` SSA identifier.
/// * `frame_v` - `%gc_frame` `alloca` SSA identifier.
/// * `cnt_v` - Slot-count constant SSA identifier.
/// * `zero_v` - Zero `i64` constant SSA identifier.
fn link_local_roots_frame(
    st: &mut FnEmitState,
    ds_ptr: &str,
    frame_v: &str,
    cnt_v: &str,
    zero_v: &str,
) {
    let eight_v = st.fresh_val();
    let rb_v = st.fresh_val();
    let nine_v = st.fresh_val();
    let lr_slot = st.fresh_val();
    let prev_lr = st.fresh_val();
    let one_v = st.fresh_val();
    let ntables_ptr = st.fresh_val();
    let two_v = st.fresh_val();
    let nitems_ptr = st.fresh_val();
    let three_v = st.fresh_val();
    let rb_t0 = st.fresh_val();
    st.lines
        .push(format!("    {eight_v} = llvm.mlir.constant(8 : i64) : i64"));
    st.lines.push(format!(
        "    {rb_v} = llvm.alloca {eight_v} x i64 : (i64) -> !llvm.ptr"
    ));
    for z_idx in 4..8 {
        let zi_c = st.fresh_val();
        let zi_p = st.fresh_val();
        st.lines.push(format!(
            "    {zi_c} = llvm.mlir.constant({z_idx} : i64) : i64"
        ));
        st.lines.push(format!(
            "    {zi_p} = llvm.getelementptr {rb_v}[{zi_c}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
        ));
        st.lines
            .push(format!("    llvm.store {zero_v}, {zi_p} : i64, !llvm.ptr"));
    }
    st.lines
        .push(format!("    {nine_v} = llvm.mlir.constant(9 : i64) : i64"));
    st.lines.push(format!(
        "    {lr_slot} = llvm.getelementptr {ds_ptr}[{nine_v}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines.push(format!(
        "    {prev_lr} = llvm.load {lr_slot} : !llvm.ptr -> !llvm.ptr"
    ));
    st.lines.push(format!(
        "    llvm.store {prev_lr}, {rb_v} : !llvm.ptr, !llvm.ptr"
    ));
    st.lines
        .push(format!("    {one_v} = llvm.mlir.constant(1 : i64) : i64"));
    st.lines.push(format!(
        "    {ntables_ptr} = llvm.getelementptr {rb_v}[{one_v}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines.push(format!(
        "    llvm.store {one_v}, {ntables_ptr} : i64, !llvm.ptr"
    ));
    st.lines
        .push(format!("    {two_v} = llvm.mlir.constant(2 : i64) : i64"));
    st.lines.push(format!(
        "    {nitems_ptr} = llvm.getelementptr {rb_v}[{two_v}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines.push(format!(
        "    llvm.store {cnt_v}, {nitems_ptr} : i64, !llvm.ptr"
    ));
    st.lines
        .push(format!("    {three_v} = llvm.mlir.constant(3 : i64) : i64"));
    st.lines.push(format!(
        "    {rb_t0} = llvm.getelementptr {rb_v}[{three_v}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines.push(format!(
        "    llvm.store {frame_v}, {rb_t0} : !llvm.ptr, !llvm.ptr"
    ));
    st.lines.push(format!(
        "    llvm.store {rb_v}, {lr_slot} : !llvm.ptr, !llvm.ptr"
    ));
    st.local_roots_restore = Some((lr_slot, prev_lr));
}

/// Rewrites `cf.br ^bbK(%v)` terminators targeting single-parameter identity-return blocks
/// (`^bbK(%p): return %p`) directly into `return %v`, exposing tail-call positions inside `if`/`match`.
///
/// # Arguments
/// * `fn_spec` - Source `oml` [`FunctionSpec`].
///
/// # Returns
/// Canonicalized [`FunctionSpec`].
fn inline_trivial_return_branches(fn_spec: &FunctionSpec) -> FunctionSpec {
    let mut out = fn_spec.clone();
    loop {
        let mut identity_ret_blocks = BTreeSet::new();
        for (idx, blk) in out.blocks.iter().enumerate().skip(1) {
            if let ([param], [OpKind::FuncReturn { operands }]) =
                (blk.args.as_slice(), blk.ops.as_slice())
                && operands.iter().any(|rv| rv.id == param.id)
            {
                let _ = identity_ret_blocks.insert(idx);
            }
        }
        let mut changed = false;
        for blk in &mut out.blocks {
            if let Some(OpKind::CfBr { dest, args }) = blk.ops.last()
                && identity_ret_blocks.contains(&usize::try_from(dest.raw()).unwrap_or(0))
            {
                let forwarded = args.clone();
                let _ = blk.ops.pop();
                blk.ops.push(OpKind::FuncReturn {
                    operands: forwarded,
                });
                changed = true;
            }
        }
        if !changed {
            return out;
        }
    }
}

/// Computes the maximum `i64` scratch buffer capacity needed by `apply_n` or `c_call_gc` in `fn_spec`
/// so a single static `alloca` can be hoisted into `^entry` (`0` when unneeded).
///
/// # Arguments
/// * `fn_spec` - Inspected [`FunctionSpec`].
///
/// # Returns
/// Maximum word count (`0` if neither `apply_n` nor `c_call_gc` appears).
fn compute_max_scratch_arg_words(fn_spec: &FunctionSpec) -> usize {
    let mut max_words: usize = 0;
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name, operands, ..
            } = op
            {
                match op_name.as_str() {
                    "oml.apply_closure" => {
                        let argc = operands.len().saturating_sub(2);
                        if !(1..=4).contains(&argc) {
                            max_words = max_words.max(argc.max(1));
                        }
                    }
                    "oml.c_call_gc" => {
                        let argc = operands.len().saturating_sub(2);
                        max_words = max_words.max(argc.max(1));
                    }
                    _ => {}
                }
            }
        }
    }
    max_words
}

/// Checks whether `fn_spec` contains at least one tail-position self-recursive `musttail` call.
///
/// # Arguments
/// * `fn_spec` - Canonicalized [`FunctionSpec`].
/// * `param_tys` - Lowered parameter LLVM type strings of `fn_spec`.
/// * `ret_ty` - Lowered return LLVM type string of `fn_spec`.
/// * `gc_mode` - Active [`GcRootLoweringMode`].
///
/// # Returns
/// `true` when at least one self-tail call with matching signature exists outside `push_exn_trap`.
fn function_has_self_musttail(
    fn_spec: &FunctionSpec,
    param_tys: &[&'static str],
    ret_ty: Option<&'static str>,
    gc_mode: GcRootLoweringMode,
) -> bool {
    let trap_cfg = crate::inline_try::compute_inline_trap_cfg_info(fn_spec);
    let mut trap_depth: u32 = 0;
    for (b_idx, blk) in fn_spec.blocks.iter().enumerate() {
        if !trap_cfg.entry_trap_depth.is_empty() {
            trap_depth = trap_cfg.entry_trap_depth.get(&b_idx).copied().unwrap_or(0);
        }
        for (op_idx, op) in blk.ops.iter().enumerate() {
            match op {
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    attrs,
                } => match op_name.as_str() {
                    "oml.push_exn_trap" => trap_depth = trap_depth.saturating_add(1),
                    "oml.pop_exn_trap" => trap_depth = trap_depth.saturating_sub(1),
                    "oml.direct_call" => {
                        let is_self = matches!(
                            find_attr(attrs, "callee"),
                            Some(MlirAttr::SymRef(s)) if s == &fn_spec.sym_name
                        );
                        let res = results.first().copied();
                        if is_self
                            && check_tail_position(&blk.ops, op_idx, res, trap_depth)
                                == AttrFlag::Enabled
                        {
                            let c_args: Vec<&'static str> = operands
                                .iter()
                                .map(|&o| lower_oml_type_to_llvm_str_with_mode(o.ty, gc_mode))
                                .collect();
                            let c_ret =
                                res.map(|r| lower_oml_type_to_llvm_str_with_mode(r.ty, gc_mode));
                            if c_args == param_tys && c_ret == ret_ty {
                                return true;
                            }
                        }
                    }
                    _ => {}
                },
                OpKind::FuncCall {
                    callee,
                    args,
                    results,
                } if callee == &fn_spec.sym_name => {
                    let res = results.first().copied();
                    if check_tail_position(&blk.ops, op_idx, res, trap_depth) == AttrFlag::Enabled {
                        let c_args: Vec<&'static str> = args
                            .iter()
                            .map(|&o| lower_oml_type_to_llvm_str_with_mode(o.ty, gc_mode))
                            .collect();
                        let c_ret =
                            res.map(|r| lower_oml_type_to_llvm_str_with_mode(r.ty, gc_mode));
                        if c_args == param_tys && c_ret == ret_ty {
                            return true;
                        }
                    }
                }
                OpKind::CfBr { .. }
                | OpKind::CfCondBr { .. }
                | OpKind::CfSwitch { .. }
                | OpKind::FuncCall { .. }
                | OpKind::FuncReturn { .. } => {}
            }
        }
    }
    false
}

/// Emits the separated `^entry` -> `^tail_loop_header(...)` prologue jump and binds loop header parameters.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `b0_args` - Entry block formal [`SsaVal`] arguments.
/// * `param_tys` - Lowered formal parameter LLVM types.
/// * `domain_arg` - [`DomainArgPresence`] indicating whether `%arg0` is `*mut CamlDomainState`.
fn emit_tail_loop_prologue_header(
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    b0_args: &[SsaVal],
    param_tys: &[&'static str],
    domain_arg: DomainArgPresence,
) {
    let has_ds = domain_arg == DomainArgPresence::Present;
    if has_ds && let Some(&ds_arg) = b0_args.first() {
        st.define_typed(ds_arg.id, String::from("%arg0"), "!llvm.ptr", plan);
    }
    let loop_src_args = if has_ds {
        b0_args.get(1..).unwrap_or_default()
    } else {
        b0_args
    };
    let loop_tys: Vec<&'static str> = loop_src_args
        .iter()
        .map(|&sa| st.preferred_ssa_ty(sa, plan))
        .collect();
    let mut entry_br_args = Vec::with_capacity(loop_tys.len());
    for (idx, &lty) in loop_tys.iter().enumerate() {
        let p_idx = if has_ds { idx.saturating_add(1) } else { idx };
        let raw_arg = format!("%arg{p_idx}");
        let p_ty = param_tys.get(p_idx).copied().unwrap_or(lty);
        entry_br_args.push(st.coerce_ssa(raw_arg, p_ty, lty));
    }
    st.active_root_ids = st.root_slot_ptrs.keys().copied().collect();
    if loop_tys.is_empty() {
        st.lines.push(String::from("    llvm.br ^tail_loop_header"));
        st.lines.push(String::from("  ^tail_loop_header:"));
    } else {
        st.lines.push(format!(
            "    llvm.br ^tail_loop_header({} : {})",
            entry_br_args.join(", "),
            loop_tys.join(", ")
        ));
        let mut hdr_decls = Vec::with_capacity(loop_tys.len());
        let mut bound = Vec::with_capacity(loop_tys.len());
        for (&sa, &lty) in loop_src_args.iter().zip(loop_tys.iter()) {
            let lp_name = st.fresh_val();
            hdr_decls.push(format!("{lp_name}: {lty}"));
            bound.push((sa.id, lp_name, lty));
        }
        st.lines
            .push(format!("  ^tail_loop_header({}):", hdr_decls.join(", ")));
        for (ssa_id, lp_name, lty) in bound {
            st.define_typed(ssa_id, lp_name, lty, plan);
        }
    }
    st.tail_loop_param_tys = Some(loop_tys);
}

/// Hoists fixed `[(wosize + 1) x i64]` 8-byte-aligned `llvm.alloca` slots into the `^entry`
/// prologue block for every `oml.alloc_stack_block` in `fn_spec` (`O(1)` stack depth across loops).
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `stack_blocks` - Map from `alloc_stack_block` SSA ID to optional static `(wosize, tag)`.
fn init_stack_block_allocas(
    st: &mut FnEmitState,
    stack_blocks: &BTreeMap<u32, (Option<i64>, Option<i64>)>,
) {
    for (&res_id, &(wo_opt, _)) in stack_blocks {
        let total_words = wo_opt.map_or(257_i64, |wo| wo.max(0).saturating_add(1));
        let cnt_v = st.fresh_val();
        let base_v = st.fresh_val();
        let c1_v = st.fresh_val();
        let payload_v = st.fresh_val();
        st.lines.push(format!(
            "    {cnt_v} = llvm.mlir.constant({total_words} : i64) : i64"
        ));
        st.lines.push(format!(
            "    {base_v} = llvm.alloca {cnt_v} x i64 {{alignment = 8 : i64}} : (i64) -> !llvm.ptr"
        ));
        st.lines
            .push(format!("    {c1_v} = llvm.mlir.constant(1 : i64) : i64"));
        st.lines.push(format!(
            "    {payload_v} = llvm.getelementptr inbounds {base_v}[{c1_v}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
        ));
        st.stack_block_ptrs.insert(res_id, (base_v, payload_v));
    }
}

/// Checks whether `fn_spec` contains any effect-continuation fiber switch operation after which
/// `%domain` must be refreshed from thread-local `@caml_domain_state_ptr()`.
///
/// # Arguments
/// * `fn_spec` - Inspected [`FunctionSpec`].
///
/// # Returns
/// `true` if `fn_spec` executes `runstack`, `resume_fiber`, `perform_switch`, `discontinue_fiber`, or `reperform_unhandled`.
fn function_has_fiber_switch(fn_spec: &FunctionSpec) -> bool {
    fn_spec.blocks.iter().any(|blk| {
        blk.ops.iter().any(|op| {
            matches!(
                op,
                OpKind::Generic { op_name, .. }
                    if matches!(
                        op_name.as_str(),
                        "oml.runstack"
                            | "oml.resume_fiber"
                            | "oml.perform_switch"
                            | "oml.discontinue_fiber"
                            | "oml.reperform_unhandled"
                    )
            )
        })
    })
}

/// Collects `!oml.c_ptr` SSA IDs defined by `builtin.unrealized_conversion_cast {sym_name}` that are
/// consumed exclusively as `operands[2]` of `oml.alloc_closure` (avoiding unused 1-to-1 shims).
///
/// # Arguments
/// * `fn_spec` - Inspected [`FunctionSpec`].
///
/// # Returns
/// Set of closure-only `!oml.c_ptr` SSA IDs.
fn collect_closure_only_c_ptrs(fn_spec: &FunctionSpec) -> BTreeSet<u32> {
    let mut cast_syms = BTreeSet::new();
    let mut non_clos_uses = BTreeSet::new();
    let mut clos_code_uses = BTreeSet::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            match op {
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    attrs,
                } => {
                    if op_name == "builtin.unrealized_conversion_cast"
                        && find_attr(attrs, "sym_name").is_some()
                        && find_attr(attrs, "uniform_clos_arity").is_none()
                        && let Some(r0) = results.first()
                    {
                        cast_syms.insert(r0.id);
                    }
                    if op_name == "oml.alloc_closure" {
                        for (idx, o) in operands.iter().enumerate() {
                            if idx == 2 {
                                clos_code_uses.insert(o.id);
                            } else {
                                non_clos_uses.insert(o.id);
                            }
                        }
                    } else {
                        for o in operands {
                            non_clos_uses.insert(o.id);
                        }
                    }
                }
                OpKind::FuncCall { args, .. } | OpKind::CfBr { args, .. } => {
                    for a in args {
                        non_clos_uses.insert(a.id);
                    }
                }
                OpKind::CfCondBr {
                    cond,
                    true_args,
                    false_args,
                    ..
                } => {
                    non_clos_uses.insert(cond.id);
                    for a in true_args.iter().chain(false_args.iter()) {
                        non_clos_uses.insert(a.id);
                    }
                }
                OpKind::CfSwitch {
                    flag,
                    default_args,
                    cases,
                    ..
                } => {
                    non_clos_uses.insert(flag.id);
                    for a in default_args {
                        non_clos_uses.insert(a.id);
                    }
                    for (_, _, c_args) in cases {
                        for a in c_args {
                            non_clos_uses.insert(a.id);
                        }
                    }
                }
                OpKind::FuncReturn { operands } => {
                    for o in operands {
                        non_clos_uses.insert(o.id);
                    }
                }
            }
        }
    }
    cast_syms
        .into_iter()
        .filter(|id| clos_code_uses.contains(id) && !non_clos_uses.contains(id))
        .collect()
}

/// Hoists a 1-pointer `%ds_cell` `alloca` in `^entry` for functions containing fiber switches so
/// `%domain` refreshes cleanly from TLS across arbitrary post-switch CFG blocks.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `fn_spec` - Canonicalized [`FunctionSpec`].
/// * `domain_arg` - [`DomainArgPresence`] of `fn_spec`.
fn init_domain_reload_alloca(
    st: &mut FnEmitState,
    fn_spec: &FunctionSpec,
    domain_arg: DomainArgPresence,
) {
    if domain_arg == DomainArgPresence::Present
        && function_has_fiber_switch(fn_spec)
        && let Some(&ds_arg) = fn_spec.blocks.first().and_then(|b| b.args.first())
    {
        let c1 = st.fresh_val();
        let slot = st.fresh_val();
        st.lines
            .push(format!("    {c1} = llvm.mlir.constant(1 : i64) : i64"));
        st.lines.push(format!(
            "    {slot} = llvm.alloca {c1} x !llvm.ptr : (i64) -> !llvm.ptr"
        ));
        st.lines.push(format!(
            "    llvm.store %arg0, {slot} : !llvm.ptr, !llvm.ptr"
        ));
        st.domain_reload_slot = Some((ds_arg.id, slot));
        st.active_block_ds = Some(String::from("%arg0"));
    }
}

/// Hoists an entry-block `[max_scratch_words x i64]` scratch argument `alloca` when needed.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `max_scratch_words` - Maximum multi-arg `apply_n` / `c_call_gc` word count (`0` if unused).
fn init_scratch_arg_alloca(st: &mut FnEmitState, max_scratch_words: usize) {
    if max_scratch_words > 0 {
        let scratch_sz = st.fresh_val();
        let scratch_ptr = st.fresh_val();
        st.lines.push(format!(
            "    {scratch_sz} = llvm.mlir.constant({max_scratch_words} : i64) : i64"
        ));
        st.lines.push(format!(
            "    {scratch_ptr} = llvm.alloca {scratch_sz} x i64 : (i64) -> !llvm.ptr"
        ));
        st.scratch_arg_buf = Some(scratch_ptr);
    }
}

/// Hoists entry-block `[env_words x i64]` `llvm.alloca` buffers for each `oml.wasm_try_call` in `fn_spec`.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `fn_spec` - Canonicalized [`FunctionSpec`].
fn init_wasm_try_env_allocas(st: &mut FnEmitState, fn_spec: &FunctionSpec) {
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic { op_name, attrs, .. } = op
                && op_name == "oml.wasm_try_call"
            {
                let call_id = match find_attr(attrs, "call_id") {
                    Some(MlirAttr::I64(c)) => *c,
                    _ => 0,
                };
                let words = match find_attr(attrs, "env_words") {
                    Some(MlirAttr::I64(w)) => (*w).max(1),
                    _ => 1,
                };
                let (cnt_v, env_p) = (st.fresh_val(), st.fresh_val());
                st.lines.push(format!(
                    "    {cnt_v} = llvm.mlir.constant({words} : i64) : i64"
                ));
                st.lines.push(format!(
                    "    {env_p} = llvm.alloca {cnt_v} x i64 {{alignment = 8 : i64}} : (i64) -> !llvm.ptr"
                ));
                st.wasm_try_env_ptrs.insert(call_id, env_p);
            }
        }
    }
}

/// Initializes a fresh [`FnEmitState`] for `fn_spec`.
///
/// # Arguments
/// * `fn_id` - `(fn_index, fn_cconv)` pair within the compilation unit.
/// * `fn_spec` - Source `oml` [`FunctionSpec`].
/// * `param_tys` - Lowered formal parameter LLVM types.
/// * `ret_ty` - Lowered return LLVM type (`None` for void).
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `gc_leaf_fns` - Intra-module functions proven `GcLeaf`.
///
/// # Returns
/// Fresh [`FnEmitState`].
fn new_fn_emit_state(
    fn_id: (u32, LlvmCallingConv),
    fn_spec: &FunctionSpec,
    param_tys: Vec<&'static str>,
    ret_ty: Option<&'static str>,
    gc_mode: GcRootLoweringMode,
    plan: &GcLivenessPlan,
    gc_leaf_fns: &BTreeSet<String>,
) -> FnEmitState {
    let (fn_index, fn_cconv) = fn_id;
    let mut alloc_alias_scopes = BTreeMap::new();
    for (idx, &aid) in plan.distinct_double_allocs.iter().enumerate() {
        alloc_alias_scopes.insert(aid, idx);
    }
    FnEmitState {
        fn_sym: fn_spec.sym_name.clone(),
        fn_cconv,
        gc_mode,
        fn_index,
        fn_ret_ty: ret_ty,
        fn_param_tys: param_tys,
        next_tmp: 0,
        next_aux_blk: 0,
        next_site_idx: 0,
        ssa_names: BTreeMap::new(),
        block_reloaded_names: BTreeMap::new(),
        ssa_actual_tys: BTreeMap::new(),
        known_c_syms: BTreeMap::new(),
        orig_fn_syms: BTreeMap::new(),
        closure_only_c_ptrs: collect_closure_only_c_ptrs(fn_spec),
        nursery_cache: None,
        domain_reload_slot: None,
        active_block_ds: None,
        const_i64: BTreeMap::new(),
        static_headers: BTreeMap::new(),
        stack_block_ptrs: BTreeMap::new(),
        alloc_alias_scopes,
        total_alias_scopes: plan.distinct_double_allocs.len(),
        gc_leaf_fns: gc_leaf_fns.clone(),
        root_slot_ptrs: BTreeMap::new(),
        local_roots_restore: None,
        deferred_wasm_link: None,
        wasm_sunk_restore: None,
        cached_domain_state_ptr: None,
        scratch_arg_buf: None,
        tail_loop_param_tys: None,
        emitted_self_tail_br: false,
        roots_popped_in_block: false,
        active_root_ids: BTreeSet::new(),
        dirty_roots: BTreeSet::new(),
        active_trap_depth: 0,
        entry_trap_depths: crate::inline_try::compute_inline_trap_cfg_info(fn_spec)
            .entry_trap_depth,
        uses_local_roots_shadow: gc_mode == GcRootLoweringMode::StatepointStackmaps
            && crate::inline_try::fn_has_inline_cfg_trap(fn_spec),
        wasm_try_env_ptrs: BTreeMap::new(),
        wasm_preheader_target: None,
        lines: Vec::new(),
    }
}

/// Formats an [`MlirOpLocation`] (including recursive `inlined_at` `callsite(...)` chains) as a bare MLIR location token.
///
/// # Arguments
/// * `loc` - Source [`MlirOpLocation`].
///
/// # Returns
/// Bare MLIR location string (`"\"file.ml\":line:col"` or `"callsite(... at ...)"`).
fn format_mlir_bare_loc(loc: &MlirOpLocation) -> String {
    let esc_file = escape_mlir_str_literal(&loc.file);
    let leaf = format!("\"{esc_file}\":{}:{}", loc.line.max(1), loc.col.max(1));
    match loc.inlined_at.as_deref() {
        Some(caller) => format!("callsite({leaf} at {})", format_mlir_bare_loc(caller)),
        None => leaf,
    }
}

/// Formats a trailing `" loc(...)"` MLIR operation location suffix.
///
/// # Arguments
/// * `loc` - Source [`MlirOpLocation`].
///
/// # Returns
/// Trailing `" loc(...)"` string.
fn format_mlir_trailing_loc(loc: &MlirOpLocation) -> String {
    format!(" loc({})", format_mlir_bare_loc(loc))
}

/// Resolves the best-matching [`MlirOpLocation`] for `(b_idx, op_idx, op)` from `dbg`.
///
/// # Arguments
/// * `dbg` - Function [`FunctionDebugInfo`].
/// * `b_idx` - Basic block index.
/// * `op_idx` - Operation index within `b_idx`.
/// * `op` - Lowered `oml` [`OpKind`].
///
/// # Returns
/// `Some(&MlirOpLocation)` when `dbg` carries location attribution, else `None`.
fn resolve_oml_op_location<'a>(
    dbg: &'a FunctionDebugInfo,
    b_idx: usize,
    op_idx: usize,
    op: &OpKind,
) -> Option<&'a MlirOpLocation> {
    if dbg.fn_loc.is_none() && dbg.op_locs.is_empty() && dbg.ssa_locs.is_empty() {
        return None;
    }
    let result_loc = match op {
        OpKind::Generic { results, .. } | OpKind::FuncCall { results, .. } => {
            results.iter().find_map(|r| dbg.ssa_locs.get(&r.id))
        }
        OpKind::CfBr { .. }
        | OpKind::CfCondBr { .. }
        | OpKind::CfSwitch { .. }
        | OpKind::FuncReturn { .. } => None,
    };
    if result_loc.is_some() {
        return result_loc;
    }
    let op_key = (
        u32::try_from(b_idx).unwrap_or(u32::MAX),
        u32::try_from(op_idx).unwrap_or(u32::MAX),
    );
    if let Some(loc) = dbg.op_locs.get(&op_key) {
        return Some(loc);
    }
    let operand_loc = match op {
        OpKind::Generic { operands, .. } | OpKind::FuncReturn { operands } => {
            operands.iter().find_map(|o| dbg.ssa_locs.get(&o.id))
        }
        OpKind::FuncCall { args, .. } | OpKind::CfBr { args, .. } => {
            args.iter().find_map(|o| dbg.ssa_locs.get(&o.id))
        }
        OpKind::CfCondBr { cond, .. } => dbg.ssa_locs.get(&cond.id),
        OpKind::CfSwitch { flag, .. } => dbg.ssa_locs.get(&flag.id),
    };
    operand_loc.or(dbg.fn_loc.as_ref())
}

/// Scans emitted `st.lines` (excluding header line `0`) and maps defined `%name` SSA identifiers to
/// `(llvm_bb_idx, non_const_inst_idx)` coordinates matching LLVM IR post-translation instruction layout.
///
/// # Arguments
/// * `body_lines` - Emitted `llvm.func` body lines (`&st.lines[1..]`).
///
/// # Returns
/// Map from `"%name"` to `(bb_idx, non_const_inst_idx)`.
fn index_emitted_non_const_defs(body_lines: &[String]) -> BTreeMap<String, (usize, usize)> {
    let mut map = BTreeMap::new();
    let mut bb_idx: usize = 0;
    let mut non_const_idx: usize = 0;
    for line in body_lines {
        if line.starts_with("  ^") {
            bb_idx = bb_idx.saturating_add(1);
            non_const_idx = 0;
            continue;
        }
        let trimmed = line.trim_start();
        let (lhs_opt, rhs) = trimmed
            .split_once(" = ")
            .map_or((None, trimmed), |(l, r)| (Some(l.trim()), r.trim()));
        if rhs.starts_with("llvm.mlir.") {
            continue;
        }
        if let Some(lhs) = lhs_opt
            && lhs.starts_with('%')
        {
            map.insert(lhs.to_owned(), (bb_idx, non_const_idx));
        }
        non_const_idx = non_const_idx.saturating_add(1);
    }
    map
}

/// Resolves the encoded `"p<idx>"` / `"c<imm>"` / `"i<bb>.<inst>"` / `"u"` binding token for `ssa_id`.
///
/// # Arguments
/// * `ssa_id` - Source `oml` SSA identifier of a debug variable.
/// * `b0_args` - Entry block formal [`SsaVal`] slice.
/// * `st` - Completed [`FnEmitState`].
/// * `def_coords` - Emitted non-constant `(bb_idx, inst_idx)` lookup map.
///
/// # Returns
/// Compact binding descriptor token.
fn resolve_debug_var_binding(
    ssa_id: u32,
    b0_args: &[SsaVal],
    st: &FnEmitState,
    def_coords: &BTreeMap<String, (usize, usize)>,
) -> String {
    if let Some(p_idx) = b0_args.iter().position(|a| a.id == ssa_id) {
        return format!("p{p_idx}");
    }
    if let Some(&imm) = st.const_i64.get(&ssa_id) {
        return format!("c{imm}");
    }
    let Some(nm) = st.ssa_names.get(&ssa_id) else {
        return String::from("u");
    };
    if let Some(&(bb_i, inst_i)) = def_coords.get(nm.as_str()) {
        return format!("i{bb_i}.{inst_i}");
    }
    if let Some(p_str) = nm.strip_prefix("%arg") {
        return format!("p{p_str}");
    }
    String::from("u")
}

/// Encodes `variables` into a compact `"-g"` passthrough payload (`"<kind>,<hex_name>,<line>,<col>,<binding>;..."`).
///
/// # Arguments
/// * `variables` - OCaml formal parameters and `let` bindings recorded on `FunctionDebugInfo`.
/// * `b0_args` - Entry block formal [`SsaVal`] slice.
/// * `st` - Completed [`FnEmitState`].
///
/// # Returns
/// `Some(encoded)` when `variables` is non-empty, else `None`.
fn encode_debug_variables_passthrough(
    variables: &[MlirDebugVar],
    b0_args: &[SsaVal],
    st: &FnEmitState,
) -> Option<String> {
    if variables.is_empty() {
        return None;
    }
    let body_slice = st.lines.get(1..).unwrap_or_default();
    let def_coords = index_emitted_non_const_defs(body_slice);
    let mut entries = Vec::with_capacity(variables.len());
    for var in variables {
        let kind_tok = match var.kind {
            MlirDebugVarKind::Parameter { arg_no } => format!("P{}", arg_no.max(1)),
            MlirDebugVarKind::Local => String::from("L"),
        };
        let mut hex_name = String::with_capacity(var.name.len().saturating_mul(2));
        for &byte in var.name.as_bytes() {
            let _ = write!(hex_name, "{byte:02x}");
        }
        let binding = resolve_debug_var_binding(var.ssa_id, b0_args, st, &def_coords);
        entries.push(format!(
            "{kind_tok},{hex_name},{},{},{binding}",
            var.line.max(1),
            var.col.max(1)
        ));
    }
    Some(entries.join(";"))
}

/// Escapes `\` and `"` inside an MLIR string attribute literal body.
///
/// # Arguments
/// * `raw` - Unescaped string slice.
///
/// # Returns
/// Escaped string safe for embedding inside `"..."` in textual MLIR.
fn escape_mlir_str_literal(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            other => out.push(other),
        }
    }
    out
}

/// Selects the `llvm.func` GC, `gc-leaf-function`, `noinline`, `wasm-export-name`, `olang.dbg.vars`, and `uwtable_kind` attribute suffix.
///
/// # Arguments
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `status` - Function [`GcLeafStatus`].
/// * `wasm_export` - Optional `[@@wasm_export]` symbol name.
/// * `dbg_vars` - Optional encoded `"olang.dbg.vars"` DWARF variable table.
/// * `inline_policy` - Function [`olang_mlir::builder::FunctionInlinePolicy`].
///
/// # Returns
/// Formatted ` attributes {...}` suffix (empty under `WasmLinearShadowStack` without passthrough attributes).
fn format_llvm_func_gc_attr_with_debug(
    gc_mode: GcRootLoweringMode,
    status: GcLeafStatus,
    wasm_export: Option<&str>,
    dbg_vars: Option<&str>,
    inline_policy: olang_mlir::builder::FunctionInlinePolicy,
) -> String {
    let mut passthrough = Vec::new();
    if gc_mode == GcRootLoweringMode::StatepointStackmaps && status == GcLeafStatus::GcLeaf {
        passthrough.push(String::from("\"gc-leaf-function\""));
    }
    if inline_policy == olang_mlir::builder::FunctionInlinePolicy::Never {
        passthrough.push(String::from("\"noinline\""));
    }
    if let Some(exp) = wasm_export {
        let esc = escape_mlir_str_literal(exp);
        passthrough.push(format!("[\"wasm-export-name\", \"{esc}\"]"));
    }
    if let Some(dv) = dbg_vars {
        passthrough.push(format!("[\"olang.dbg.vars\", \"{dv}\"]"));
    }
    let mut top_attrs = Vec::new();
    if gc_mode == GcRootLoweringMode::StatepointStackmaps && status == GcLeafStatus::MayTriggerGc {
        top_attrs.push(String::from("garbageCollector = \"statepoint-example\""));
    }
    if !passthrough.is_empty() {
        top_attrs.push(format!("passthrough = [{}]", passthrough.join(", ")));
    }
    if gc_mode != GcRootLoweringMode::WasmLinearShadowStack {
        top_attrs.push(String::from("uwtable_kind = #llvm.uwtableKind<sync>"));
    }
    if top_attrs.is_empty() {
        String::new()
    } else {
        format!(" attributes {{{}}}", top_attrs.join(", "))
    }
}

/// Selects the `llvm.func` GC, `gc-leaf-function`, `wasm-export-name`, and `uwtable_kind` attribute suffix.
///
/// # Arguments
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `status` - Function [`GcLeafStatus`].
/// * `wasm_export` - Optional `[@@wasm_export]` symbol name.
///
/// # Returns
/// Formatted ` attributes {...}` suffix (empty under `WasmLinearShadowStack` without `wasm_export`).
fn format_llvm_func_gc_attr(
    gc_mode: GcRootLoweringMode,
    status: GcLeafStatus,
    wasm_export: Option<&str>,
) -> String {
    format_llvm_func_gc_attr_with_debug(
        gc_mode,
        status,
        wasm_export,
        None,
        olang_mlir::builder::FunctionInlinePolicy::Default,
    )
}

/// Emits a single `llvm.func` declaration or definition for `fn_spec`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `fn_index` - 0-based function index within the compilation unit.
/// * `fn_spec` - Source `oml` [`FunctionSpec`].
/// * `gc_mode` - Selected [`GcRootLoweringMode`].
/// * `gc_leaf_fns` - Intra-module functions proven `GcLeaf`.
///
/// # Returns
/// Formatted `llvm.func` MLIR block string.
fn emit_llvm_function(
    mctx: &mut ModuleEmitCtx,
    fn_index: u32,
    fn_spec: &FunctionSpec,
    gc_mode: GcRootLoweringMode,
    gc_leaf_fns: &BTreeSet<String>,
) -> String {
    let param_tys: Vec<&'static str> = fn_spec
        .arg_types
        .iter()
        .map(|&t| lower_oml_type_to_llvm_str_with_mode(t, gc_mode))
        .collect();
    let ret_ty: Option<&'static str> = fn_spec
        .ret_types
        .first()
        .map(|&t| lower_oml_type_to_llvm_str_with_mode(t, gc_mode));

    let linkage = match fn_spec.visibility {
        SymbolVisibility::Public => "",
        SymbolVisibility::Private => "internal ",
    };

    let fn_cconv = resolve_callee_cconv(&fn_spec.sym_name, &mctx.fn_cconvs);
    let cc_str = format_func_cconv_prefix(fn_cconv);
    let lf = char::from_u32(10).unwrap_or(' ');
    if fn_spec.blocks.is_empty() {
        let ret_sig = ret_ty.map_or_else(String::new, |rt| format!(" -> {rt}"));
        return format!(
            "  llvm.func {cc_str}@{}({}){ret_sig}{lf}",
            fn_spec.sym_name,
            param_tys.join(", ")
        );
    }

    let canonical_spec = inline_trivial_return_branches(fn_spec);
    let fn_spec = &canonical_spec;
    let plan = analyze_gc_liveness(fn_spec, gc_mode, gc_leaf_fns);
    let max_scratch_words = compute_max_scratch_arg_words(fn_spec);
    let has_self_musttail = function_has_self_musttail(fn_spec, &param_tys, ret_ty, gc_mode);
    let use_tail_loop = has_self_musttail
        && (gc_mode == GcRootLoweringMode::StatepointStackmaps
            || !plan.root_slots.is_empty()
            || max_scratch_words > 0
            || !plan.stack_blocks.is_empty());

    let mut st = new_fn_emit_state(
        (fn_index, fn_cconv),
        fn_spec,
        param_tys.clone(),
        ret_ty,
        gc_mode,
        &plan,
        gc_leaf_fns,
    );
    let header_params: Vec<String> = param_tys
        .iter()
        .enumerate()
        .map(|(p_idx, &pty)| format!("%arg{p_idx}: {pty}"))
        .collect();
    let ret_sig = ret_ty.map_or_else(String::new, |rt| format!(" -> {rt}"));
    let leaf_status = if gc_leaf_fns.contains(&fn_spec.sym_name) {
        GcLeafStatus::GcLeaf
    } else {
        GcLeafStatus::MayTriggerGc
    };
    let wasm_export_opt = fn_wasm_export_name(fn_spec);
    let header_gc_mode = if st.uses_local_roots_shadow {
        GcRootLoweringMode::ShadowStackFallback
    } else {
        gc_mode
    };
    let gc_attr = format_llvm_func_gc_attr_with_debug(
        header_gc_mode,
        leaf_status,
        wasm_export_opt.as_deref(),
        None,
        fn_spec.debug.inline_policy,
    );
    st.lines.push(format!(
        "  llvm.func {linkage}{cc_str}@{}({}){ret_sig}{gc_attr} {{",
        fn_spec.sym_name,
        header_params.join(", ")
    ));
    let b0_args = init_function_entry_allocas_and_params(
        mctx,
        &mut st,
        fn_spec,
        &plan,
        &param_tys,
        (gc_mode, max_scratch_words, use_tail_loop),
    );
    emit_llvm_function_blocks(mctx, &mut st, &plan, fn_spec, ret_ty);
    finalize_llvm_function_debug_and_footer(
        &mut st,
        fn_spec,
        b0_args,
        (linkage, cc_str, &header_params, &ret_sig),
        (header_gc_mode, leaf_status, wasm_export_opt.as_deref()),
    );
    let mut joined = st.lines.join(&String::from(lf));
    joined.push(lf);
    joined
}

/// Emits entry-block stack allocas (GC frame, stack blocks, scratch args, Wasm `try` envs, domain reload)
/// and binds `%arg0..%argN` (or tail-loop header slots) into `st`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `fn_spec` - Canonicalized [`FunctionSpec`].
/// * `plan` - [`GcLivenessPlan`].
/// * `param_tys` - Lowered LLVM parameter type strings.
/// * `flags` - Triple `(gc_mode, max_scratch_words, use_tail_loop)`.
///
/// # Returns
/// Entry-block [`SsaVal`] argument slice (`b0_args`).
fn init_function_entry_allocas_and_params<'a>(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    fn_spec: &'a FunctionSpec,
    plan: &GcLivenessPlan,
    param_tys: &[&'static str],
    flags: (GcRootLoweringMode, usize, bool),
) -> &'a [SsaVal] {
    let (gc_mode, max_scratch_words, use_tail_loop) = flags;
    let domain_arg = if fn_spec.arg_types.first() == Some(&MlirType::Oml(OmlType::DomainState)) {
        DomainArgPresence::Present
    } else {
        DomainArgPresence::Absent
    };
    init_gc_frame_alloca(mctx, st, fn_spec, plan, domain_arg, use_tail_loop);
    init_stack_block_allocas(st, &plan.stack_blocks);
    init_scratch_arg_alloca(st, max_scratch_words);
    init_wasm_try_env_allocas(st, fn_spec);
    init_domain_reload_alloca(st, fn_spec, domain_arg);
    let b0_args = fn_spec
        .blocks
        .first()
        .map_or(&[][..], |b| b.args.as_slice());
    if use_tail_loop {
        emit_tail_loop_prologue_header(st, plan, b0_args, param_tys, domain_arg);
    } else {
        for (p_idx, &src_arg) in b0_args.iter().enumerate() {
            let fallback_ty = lower_oml_type_to_llvm_str_with_mode(src_arg.ty, gc_mode);
            let p_ty = param_tys.get(p_idx).copied().unwrap_or(fallback_ty);
            st.define_typed(src_arg.id, format!("%arg{p_idx}"), p_ty, plan);
        }
    }
    b0_args
}

/// Attaches any `"olang.dbg.vars"` header attribute and trailing function `loc(...)` closing brace onto `st.lines`.
///
/// # Arguments
/// * `st` - Completed [`FnEmitState`].
/// * `fn_spec` - Source `oml` [`FunctionSpec`].
/// * `b0_args` - Entry block formal [`SsaVal`] slice.
/// * `sig_parts` - `(linkage, cc_str, header_params, ret_sig)` signature components.
/// * `gc_parts` - `(header_gc_mode, leaf_status, wasm_export_opt)` GC attribute inputs.
fn finalize_llvm_function_debug_and_footer(
    st: &mut FnEmitState,
    fn_spec: &FunctionSpec,
    b0_args: &[SsaVal],
    sig_parts: (&str, &str, &[String], &str),
    gc_parts: (GcRootLoweringMode, GcLeafStatus, Option<&str>),
) {
    let (linkage, cc_str, header_params, ret_sig) = sig_parts;
    let (header_gc_mode, leaf_status, wasm_export_opt) = gc_parts;
    if let Some(dbg_vars) =
        encode_debug_variables_passthrough(&fn_spec.debug.variables, b0_args, st)
    {
        let _ = st.lines.first_mut().map(|hdr_line| {
            let full_attr = format_llvm_func_gc_attr_with_debug(
                header_gc_mode,
                leaf_status,
                wasm_export_opt,
                Some(&dbg_vars),
                fn_spec.debug.inline_policy,
            );
            *hdr_line = format!(
                "  llvm.func {linkage}{cc_str}@{}({}){ret_sig}{full_attr} {{",
                fn_spec.sym_name,
                header_params.join(", ")
            );
        });
    }
    let fn_header_loc = fn_spec
        .debug
        .fn_loc
        .as_ref()
        .or_else(|| fn_spec.debug.op_locs.values().next())
        .or_else(|| fn_spec.debug.ssa_locs.values().next());
    if let Some(fl) = fn_header_loc {
        st.lines
            .push(format!("  }}{}", format_mlir_trailing_loc(fl)));
    } else {
        st.lines.push(String::from("  }"));
    }
}

/// Emits all basic blocks and operations of `fn_spec` into `st`.
///
/// # Arguments
/// * `mctx` - Mutable [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Computed [`GcLivenessPlan`].
/// * `fn_spec` - Canonical `oml` [`FunctionSpec`].
/// * `ret_ty` - Optional LLVM return type string.
fn emit_llvm_function_blocks(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    fn_spec: &FunctionSpec,
    ret_ty: Option<&'static str>,
) {
    for (b_idx, blk) in fn_spec.blocks.iter().enumerate() {
        if b_idx > 0 {
            st.wasm_preheader_target = None;
            let def_opt = st.deferred_wasm_link.take_if(|d| d.work_block_idx == b_idx);
            if let Some(ref def) = def_opt
                && def.preheader_policy == WasmPreheaderPolicy::SynthesizeLoopPreheader
            {
                emit_wasm_loop_preheader_block(mctx, st, plan, b_idx, &blk.args, def);
            }
            emit_non_entry_block_header(st, plan, b_idx, &blk.args);
            if let Some(ref def) = def_opt
                && def.preheader_policy == WasmPreheaderPolicy::InlineAtWorkBlock
            {
                emit_deferred_wasm_roots_link(mctx, st, def);
            }
            if let Some((sub_blks, lr_slot, prev_lr)) = &st.wasm_sunk_restore {
                st.local_roots_restore = sub_blks
                    .contains(&b_idx)
                    .then(|| (lr_slot.clone(), prev_lr.clone()));
            }
        }
        for (op_idx, op) in blk.ops.iter().enumerate() {
            let start_len = st.lines.len();
            emit_llvm_block_op(mctx, st, plan, (b_idx, op_idx), fn_spec, ret_ty, op);
            if let Some(op_loc) = resolve_oml_op_location(&fn_spec.debug, b_idx, op_idx, op) {
                let loc_suffix = format_mlir_trailing_loc(op_loc);
                for line in st.lines.iter_mut().skip(start_len) {
                    if line.starts_with("    ") {
                        line.push_str(&loc_suffix);
                    }
                }
            }
        }
    }
}

/// Emits `^bb{b_idx}(...)` header, spills incoming block arguments, and reloads live-in GC roots.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `b_idx` - Non-zero basic block index.
/// * `args` - Block parameter [`SsaVal`] slice.
fn emit_non_entry_block_header(
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    b_idx: usize,
    args: &[SsaVal],
) {
    let mut b_params = Vec::with_capacity(args.len());
    let mut bound_pairs = Vec::with_capacity(args.len());
    for &ba in args {
        let p_name = st.fresh_val();
        let p_ty = st.preferred_ssa_ty(ba, plan);
        b_params.push(format!("{p_name}: {p_ty}"));
        bound_pairs.push((ba.id, p_name, p_ty));
    }
    if b_params.is_empty() {
        st.lines.push(format!("  ^bb{b_idx}:"));
    } else {
        st.lines
            .push(format!("  ^bb{b_idx}({}):", b_params.join(", ")));
    }
    st.dirty_roots.clear();
    st.block_reloaded_names.clear();
    st.nursery_cache = None;
    st.active_block_ds = None;
    st.emitted_self_tail_br = false;
    st.roots_popped_in_block = false;
    if !st.entry_trap_depths.is_empty() {
        st.active_trap_depth = st.entry_trap_depths.get(&b_idx).copied().unwrap_or(0);
    }
    st.active_root_ids = st.root_slot_ptrs.keys().copied().collect();
    for (ssa_id, p_name, p_ty) in bound_pairs {
        st.define_typed(ssa_id, p_name, p_ty, plan);
    }
    for &ssa_id in plan.live_in.get(&b_idx).into_iter().flatten() {
        if st.root_slot_ptrs.contains_key(&ssa_id) {
            st.dirty_roots.insert(ssa_id);
        }
    }
}

/// Emits `OpKind::FuncCall` inside a lowered `llvm.func` basic block.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `block_ops` - Enclosing block's operation slice.
/// * `call` - Tuple `(callee, args, results)` from `OpKind::FuncCall`.
fn emit_func_call_block_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    block_ops: &[OpKind],
    call: (&str, &[SsaVal], &[SsaVal]),
) {
    let (callee, args, results) = call;
    let arg_tys: Vec<&'static str> = args
        .iter()
        .map(|&a| lower_oml_type_to_llvm_str_with_mode(a.ty, st.gc_mode))
        .collect();
    let call_res = results.first().copied();
    let call_ret_ty = call_res.map(|r| lower_oml_type_to_llvm_str_with_mode(r.ty, st.gc_mode));
    let is_tail = check_tail_position(block_ops, site_key.1, call_res, st.active_trap_depth);
    let sig_matches = st.fn_param_tys.as_slice() == arg_tys && st.fn_ret_ty == call_ret_ty;
    if callee == st.fn_sym
        && is_tail == AttrFlag::Enabled
        && sig_matches
        && try_emit_self_tail_loop_br(st, args)
    {
        return;
    }
    let callee_cc = resolve_callee_cconv(callee, &mctx.fn_cconvs);
    let callee_is_leaf = st.gc_leaf_fns.contains(callee);
    let callee_leaf = if callee_is_leaf {
        GcLeafStatus::GcLeaf
    } else {
        GcLeafStatus::MayTriggerGc
    };
    let cc_s = format_call_cconv_prefix(callee_cc);
    let tail_s = format_tail_attr(st, callee_cc, callee_leaf, &arg_tys, call_ret_ty, is_tail);
    let mut arg_names = Vec::with_capacity(args.len());
    for (&a, &aty) in args.iter().zip(arg_tys.iter()) {
        arg_names.push(st.use_as_ty(a, aty));
    }
    let ext_leaf = if callee_is_leaf {
        GcLeafAttr::LeafNoGc
    } else {
        GcLeafAttr::MayCollect
    };
    mctx.register_extern_fn(callee, &arg_tys, call_ret_ty, ext_leaf, callee_cc);
    if is_tail == AttrFlag::Enabled {
        st.clear_all_active_roots();
    } else if !callee_is_leaf {
        st.pre_safepoint(mctx, plan, site_key);
    }
    if let (Some(res), Some(rt)) = (call_res, call_ret_ty) {
        let out = st.fresh_val();
        st.lines.push(format!(
            "    {out} = llvm.call{cc_s}{tail_s} @{callee}({}) : ({}) -> {rt}",
            arg_names.join(", "),
            arg_tys.join(", ")
        ));
        if is_tail == AttrFlag::Disabled {
            if !callee_is_leaf {
                st.post_safepoint(plan, site_key);
            }
            st.define_typed(res.id, out, rt, plan);
        } else {
            st.ssa_actual_tys.insert(res.id, rt);
            st.ssa_names.insert(res.id, out);
        }
    } else {
        st.lines.push(format!(
            "    llvm.call{cc_s}{tail_s} @{callee}({}) : ({}) -> ()",
            arg_names.join(", "),
            arg_tys.join(", ")
        ));
        if is_tail == AttrFlag::Disabled && !callee_is_leaf {
            st.post_safepoint(plan, site_key);
        }
    }
}

/// Emits one [`OpKind`] inside a lowered `llvm.func` basic block.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `fn_spec` - Enclosing [`FunctionSpec`].
/// * `ret_ty` - Enclosing function return type (`None` for void).
/// * `op` - [`OpKind`] to emit.
fn emit_llvm_block_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    fn_spec: &FunctionSpec,
    ret_ty: Option<&'static str>,
    op: &OpKind,
) {
    let block_ops = fn_spec
        .blocks
        .get(site_key.0)
        .map_or(&[][..], |b| b.ops.as_slice());
    match op {
        OpKind::Generic {
            op_name,
            operands,
            results,
            attrs,
        } => {
            emit_generic_llvm_op(
                mctx,
                st,
                plan,
                site_key,
                block_ops,
                (op_name, operands, results, attrs),
            );
        }
        OpKind::FuncCall {
            callee,
            args,
            results,
        } => {
            st.flush_nursery_cursor();
            emit_func_call_block_op(mctx, st, plan, site_key, block_ops, (callee, args, results));
        }
        OpKind::CfBr { dest, args } => {
            st.flush_nursery_cursor();
            let dest_idx = usize::try_from(dest.raw()).unwrap_or(0);
            let dest_params = fn_spec
                .blocks
                .get(dest_idx)
                .map_or(&[][..], |b| b.args.as_slice());
            let suffix = format_br_args(st, plan, args, dest_params);
            let lbl = format_wasm_preheader_or_bb_label(st, dest.raw());
            st.lines.push(format!("    llvm.br {lbl}{suffix}"));
        }
        OpKind::CfCondBr {
            cond,
            true_dest,
            true_args,
            false_dest,
            false_args,
        } => {
            st.flush_nursery_cursor();
            let cv = st.use_as_ty(*cond, "i1");
            let t_idx = usize::try_from(true_dest.raw()).unwrap_or(0);
            let f_idx = usize::try_from(false_dest.raw()).unwrap_or(0);
            let t_params = fn_spec
                .blocks
                .get(t_idx)
                .map_or(&[][..], |b| b.args.as_slice());
            let f_params = fn_spec
                .blocks
                .get(f_idx)
                .map_or(&[][..], |b| b.args.as_slice());
            let t_suf = format_br_args(st, plan, true_args, t_params);
            let f_suf = format_br_args(st, plan, false_args, f_params);
            let t_lbl = format_wasm_preheader_or_bb_label(st, true_dest.raw());
            let f_lbl = format_wasm_preheader_or_bb_label(st, false_dest.raw());
            st.lines.push(format!(
                "    llvm.cond_br {cv}, {t_lbl}{t_suf}, {f_lbl}{f_suf}"
            ));
        }
        OpKind::CfSwitch {
            flag,
            default_dest,
            default_args,
            cases,
        } => {
            emit_llvm_cf_switch_op(
                st,
                plan,
                fn_spec,
                (*flag, *default_dest, default_args),
                cases,
            );
        }
        OpKind::FuncReturn { operands } => {
            st.flush_nursery_cursor();
            if st.emitted_self_tail_br {
                st.emitted_self_tail_br = false;
                return;
            }
            if let (Some(&op0), Some(rt)) = (operands.first(), ret_ty) {
                let rv = st.use_as_ty(op0, rt);
                st.clear_all_active_roots();
                st.lines.push(format!("    llvm.return {rv} : {rt}"));
            } else {
                st.clear_all_active_roots();
                st.lines.push(String::from("    llvm.return"));
            }
        }
    }
}

/// Formats `^wasm_roots_prehdr` when `st.wasm_preheader_target` redirects `dest_raw` from `^bb0`,
/// or `^bb{dest_raw}` otherwise.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `dest_raw` - Target raw block index.
///
/// # Returns
/// Formatted MLIR block label token.
fn format_wasm_preheader_or_bb_label(st: &FnEmitState, dest_raw: u32) -> String {
    if st.wasm_preheader_target == usize::try_from(dest_raw).ok() {
        String::from("^wasm_roots_prehdr")
    } else {
        format!("^bb{dest_raw}")
    }
}

/// Emits a textual `llvm.switch` terminator for `OpKind::CfSwitch`.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `fn_spec` - Enclosing [`FunctionSpec`].
/// * `head` - Tuple `(flag, default_dest, default_args)`.
/// * `cases` - Slice of `(case_val, case_dest, case_args)` arms.
fn emit_llvm_cf_switch_op(
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    fn_spec: &FunctionSpec,
    head: (SsaVal, olang_mlir::builder::BlockId, &[SsaVal]),
    cases: &[(i64, olang_mlir::builder::BlockId, Vec<SsaVal>)],
) {
    let (flag, default_dest, default_args) = head;
    st.flush_nursery_cursor();
    let fv = st.use_as_ty(flag, "i64");
    let d_idx = usize::try_from(default_dest.raw()).unwrap_or(0);
    let d_params = fn_spec
        .blocks
        .get(d_idx)
        .map_or(&[][..], |b| b.args.as_slice());
    let d_suf = format_br_args(st, plan, default_args, d_params);
    let d_lbl = format_wasm_preheader_or_bb_label(st, default_dest.raw());
    let mut case_lines = Vec::with_capacity(cases.len());
    for (cv, c_dest, c_args) in cases {
        let c_idx = usize::try_from(c_dest.raw()).unwrap_or(0);
        let c_params = fn_spec
            .blocks
            .get(c_idx)
            .map_or(&[][..], |b| b.args.as_slice());
        let c_suf = format_br_args(st, plan, c_args, c_params);
        let c_lbl = format_wasm_preheader_or_bb_label(st, c_dest.raw());
        case_lines.push(format!("      {cv}: {c_lbl}{c_suf}"));
    }
    if case_lines.is_empty() {
        st.lines.push(format!(
            "    llvm.switch {fv} : i64, {d_lbl}{d_suf} [\n    ]"
        ));
    } else {
        st.lines.push(format!(
            "    llvm.switch {fv} : i64, {d_lbl}{d_suf} [\n{}\n    ]",
            case_lines.join(",\n")
        ));
    }
}

/// Encodes a static OCaml `String_tag` (`252`, `GcColor::Three = 3`) block `[header, w0, w1, ...]`.
///
/// # Arguments
/// * `bytes` - Raw string byte slice.
///
/// # Returns
/// Vector of `1 + wosize` signed 64-bit words for `llvm.mlir.global`.
#[must_use]
pub fn encode_static_ocaml_string_words(bytes: &[u8]) -> Vec<i64> {
    let len = bytes.len();
    let wosize = len.saturating_add(8) / 8;
    let total_payload_bytes = wosize.saturating_mul(8);
    let pad = u8::try_from(total_payload_bytes.saturating_sub(1).saturating_sub(len)).unwrap_or(0);
    let mut raw = Vec::with_capacity(total_payload_bytes);
    raw.extend_from_slice(bytes);
    raw.resize(total_payload_bytes.saturating_sub(1), 0);
    raw.push(pad);
    let wo_i64 = i64::try_from(wosize).unwrap_or(1);
    let hdr_word = (wo_i64 << 10) | (3_i64 << 8) | i64::from(BlockTag::String.to_byte());
    let mut words = Vec::with_capacity(wosize.saturating_add(1));
    words.push(hdr_word);
    for &chunk in raw.as_chunks::<8>().0 {
        words.push(i64::from_le_bytes(chunk));
    }
    words
}

/// Converts an `oml` [`MlirModuleSpec`] into textual MLIR `llvm` dialect source under [`GcRootLoweringMode::ShadowStackFallback`].
///
/// Emits `@olang_frametable_<unit>` encoding `[site_count, (fn_idx << 32 | site_idx), slot_count, bitmap, ...]`.
///
/// # Arguments
/// * `unit_name` - Compilation unit identifier used to name `@olang_frametable_<unit>`.
/// * `module` - Input `oml` [`MlirModuleSpec`].
///
/// # Returns
/// Pair `(llvm_dialect_mlir_text, frametable_entries)`.
#[must_use]
pub fn convert_oml_to_llvm_text(
    unit_name: &str,
    module: &MlirModuleSpec,
) -> (String, Vec<FrametableSiteEntry>) {
    convert_oml_to_llvm_text_with_mode(unit_name, module, GcRootLoweringMode::ShadowStackFallback)
}

/// Converts an `oml` [`MlirModuleSpec`] into textual MLIR `llvm` dialect source using `gc_mode`.
///
/// # Arguments
/// * `unit_name` - Compilation unit identifier used to name `@olang_frametable_<unit>`.
/// * `module` - Input `oml` [`MlirModuleSpec`].
/// * `gc_mode` - Selected [`GcRootLoweringMode`] (`StatepointStackmaps` vs `ShadowStackFallback`).
///
/// # Returns
/// Pair `(llvm_dialect_mlir_text, frametable_entries)`.
#[must_use]
pub fn convert_oml_to_llvm_text_with_mode(
    unit_name: &str,
    module: &MlirModuleSpec,
    gc_mode: GcRootLoweringMode,
) -> (String, Vec<FrametableSiteEntry>) {
    let outlined;
    let module = if gc_mode == GcRootLoweringMode::WasmLinearShadowStack {
        outlined = crate::inline_try::outline_wasm_inline_try_regions(module);
        &outlined
    } else {
        module
    };
    let mut module_fns = BTreeMap::new();
    let mut fn_cconvs = BTreeMap::new();
    for f in &module.functions {
        let ptys: Vec<&'static str> = f
            .arg_types
            .iter()
            .map(|&t| lower_oml_type_to_llvm_str_with_mode(t, gc_mode))
            .collect();
        let rty = f
            .ret_types
            .first()
            .map(|&t| lower_oml_type_to_llvm_str_with_mode(t, gc_mode));
        module_fns.insert(f.sym_name.clone(), (ptys, rty));
        let cconv = if fn_wasm_export_name(f).is_some() {
            LlvmCallingConv::Ccc
        } else {
            classify_oml_fn_calling_conv(
                &f.sym_name,
                f.visibility,
                OmlFnBodyPresence::from_bool(!f.blocks.is_empty()),
            )
        };
        fn_cconvs.insert(f.sym_name.clone(), cconv);
    }

    let mut mctx = ModuleEmitCtx {
        module_fns,
        fn_cconvs,
        extern_fns: BTreeMap::new(),
        extern_fn_order: Vec::new(),
        extern_globals: BTreeSet::new(),
        string_globals: BTreeMap::new(),
        vtable_globals: BTreeMap::new(),
        method_cache_globals: Vec::new(),
        static_closures: Vec::new(),
        closure_shims: BTreeMap::new(),
        frametable_sites: Vec::new(),
    };

    let gc_leaf_fns = compute_gc_leaf_set(module);
    let mut fn_chunks = Vec::with_capacity(module.functions.len());
    for (idx, f) in module.functions.iter().enumerate() {
        let fn_idx = u32::try_from(idx).unwrap_or(0);
        fn_chunks.push(emit_llvm_function(
            &mut mctx,
            fn_idx,
            f,
            gc_mode,
            &gc_leaf_fns,
        ));
    }

    let sanitized_unit = sanitize_frametable_unit(unit_name);
    let ft_sym = format!("olang_frametable_{sanitized_unit}");
    mctx.extern_globals.remove(&ft_sym);

    let lf = char::from_u32(10).unwrap_or(' ');
    let mut out = format!("module {{{lf}");
    if gc_mode != GcRootLoweringMode::WasmLinearShadowStack {
        let mut ft_words: Vec<i64> = Vec::with_capacity(
            mctx.frametable_sites
                .len()
                .saturating_mul(3)
                .saturating_add(1),
        );
        ft_words.push(i64::try_from(mctx.frametable_sites.len()).unwrap_or(0));
        for entry in &mctx.frametable_sites {
            let packed_loc = (i64::from(entry.fn_index) << 32) | i64::from(entry.site_index);
            ft_words.push(packed_loc);
            ft_words.push(i64::from(entry.num_frame_slots));
            let bitmap_word_cnt = (usize::try_from(entry.num_frame_slots)
                .unwrap_or(0)
                .saturating_add(63)
                / 64)
                .max(1);
            let mut bwords = entry.live_root_bitmap.to_words_le();
            bwords.resize(bitmap_word_cnt, 0);
            for word in bwords {
                ft_words.push(i64::from_ne_bytes(word.to_ne_bytes()));
            }
        }
        let ft_len = ft_words.len();
        let ft_csv: Vec<String> = ft_words.iter().map(ToString::to_string).collect();
        let _ = write!(
            out,
            "  llvm.mlir.global external constant @{ft_sym}(dense<[{}]> : tensor<{ft_len}xi64>) {{addr_space = 0 : i32}} : !llvm.array<{ft_len} x i64>{lf}",
            ft_csv.join(", ")
        );
    }

    emit_module_globals_and_externs(&mut out, &mut mctx, gc_mode, lf);

    for chunk in fn_chunks {
        out.push_str(&chunk);
    }
    emit_closure_ccc_shims(&mut out, &mctx, gc_mode, lf);
    let _ = write!(out, "}}{lf}");

    (out, mctx.frametable_sites)
}

/// Distinguishes unconditional safepoints from conditional cold `@olang_rt_call_gc` branches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SafepointBranchScope {
    /// Safepoint dominates continuation within the block (`active_root_ids` may drop zeroed dead slots).
    Unconditional,
    /// Safepoint sits inside a conditional cold GC slow-path (`active_root_ids` must retain dead slots).
    ConditionalColdPath,
}

/// Coerces an MLIR `llvm` dialect SSA `name` from `from_ty` to `to_ty`, appending conversion ops into `lines`.
///
/// # Arguments
/// * `lines` - Destination MLIR instruction line buffer.
/// * `next_tmp` - Monotonic `%tN` temporary counter.
/// * `name` - Source SSA value `%name`.
/// * `from_ty` - Source MLIR `llvm` dialect type.
/// * `to_ty` - Target MLIR `llvm` dialect type.
///
/// # Returns
/// Textual SSA `%name` of type `to_ty`.
fn coerce_llvm_dialect_val(
    lines: &mut Vec<String>,
    next_tmp: &mut u32,
    name: String,
    from_ty: &'static str,
    to_ty: &'static str,
) -> String {
    if from_ty == to_ty {
        return name;
    }
    let mut mint = || {
        let id = *next_tmp;
        *next_tmp = next_tmp.saturating_add(1);
        format!("%t{id}")
    };
    match (from_ty, to_ty) {
        ("!llvm.ptr" | "!llvm.ptr<1>", "i64") => {
            let out = mint();
            lines.push(format!(
                "    {out} = llvm.ptrtoint {name} : {from_ty} to i64"
            ));
            out
        }
        ("i64", "!llvm.ptr" | "!llvm.ptr<1>") => {
            let out = mint();
            lines.push(format!("    {out} = llvm.inttoptr {name} : i64 to {to_ty}"));
            out
        }
        ("!llvm.ptr", "!llvm.ptr<1>") | ("!llvm.ptr<1>", "!llvm.ptr") => {
            let mid = mint();
            let out = mint();
            lines.push(format!(
                "    {mid} = llvm.ptrtoint {name} : {from_ty} to i64"
            ));
            lines.push(format!("    {out} = llvm.inttoptr {mid} : i64 to {to_ty}"));
            out
        }
        ("i1" | "i8" | "i32", "i64") => {
            let out = mint();
            lines.push(format!("    {out} = llvm.zext {name} : {from_ty} to i64"));
            out
        }
        ("i1" | "i8" | "i32", "!llvm.ptr" | "!llvm.ptr<1>") => {
            let wide = mint();
            let out = mint();
            lines.push(format!("    {wide} = llvm.zext {name} : {from_ty} to i64"));
            lines.push(format!("    {out} = llvm.inttoptr {wide} : i64 to {to_ty}"));
            out
        }
        ("i64", "i1" | "i8" | "i32") => {
            let out = mint();
            lines.push(format!("    {out} = llvm.trunc {name} : i64 to {to_ty}"));
            out
        }
        ("!llvm.ptr" | "!llvm.ptr<1>", "i1" | "i8" | "i32") => {
            let mid = mint();
            let out = mint();
            lines.push(format!(
                "    {mid} = llvm.ptrtoint {name} : {from_ty} to i64"
            ));
            lines.push(format!("    {out} = llvm.trunc {mid} : i64 to {to_ty}"));
            out
        }
        _ => {
            let out = mint();
            lines.push(format!(
                "    {out} = llvm.bitcast {name} : {from_ty} to {to_ty}"
            ));
            out
        }
    }
}

/// Appends closure capture GEP/load/coercion instructions into `body_lines` and `call_args`.
///
/// # Arguments
/// * `shim` - [`ClosureShimSpec`] descriptor.
/// * `cap_layout` - `(num_caps, rel_env_start)` capture layout pair.
/// * `val_ty` - Boxed value LLVM type string.
/// * `body_lines` - Instruction accumulator.
/// * `next_tmp` - Monotonic SSA temporary counter.
/// * `call_args` - Target call argument accumulator.
fn emit_closure_shim_capture_loads(
    shim: &ClosureShimSpec,
    cap_layout: (usize, i64),
    val_ty: &'static str,
    body_lines: &mut Vec<String>,
    next_tmp: &mut u32,
    call_args: &mut Vec<String>,
) {
    let (num_caps, rel_env_start) = cap_layout;
    if num_caps == 0 {
        return;
    }
    let (clos_ptr, ptr_ty) = if val_ty == "!llvm.ptr<1>" {
        (String::from("%arg1"), "!llvm.ptr<1>")
    } else {
        let cp = format!("%t{}", *next_tmp);
        *next_tmp = next_tmp.saturating_add(1);
        body_lines.push(format!("    {cp} = llvm.inttoptr %arg1 : i64 to !llvm.ptr"));
        (cp, "!llvm.ptr")
    };
    for cap_idx in 0..num_caps {
        let ofs = rel_env_start.saturating_add(i64::try_from(cap_idx).unwrap_or(0));
        let (c_ofs, cap_gep, cap_raw) = (
            format!("%t{}", *next_tmp),
            format!("%t{}", next_tmp.saturating_add(1)),
            format!("%t{}", next_tmp.saturating_add(2)),
        );
        *next_tmp = next_tmp.saturating_add(3);
        body_lines.push(format!(
            "    {c_ofs} = llvm.mlir.constant({ofs} : i64) : i64"
        ));
        body_lines.push(format!(
            "    {cap_gep} = llvm.getelementptr {clos_ptr}[{c_ofs}] : ({ptr_ty}, i64) -> {ptr_ty}, i64"
        ));
        body_lines.push(format!(
            "    {cap_raw} = llvm.load {cap_gep} : {ptr_ty} -> {val_ty}"
        ));
        let pty = shim
            .params
            .get(cap_idx.saturating_add(1))
            .copied()
            .unwrap_or(val_ty);
        call_args.push(coerce_llvm_dialect_val(
            body_lines, next_tmp, cap_raw, val_ty, pty,
        ));
    }
}

/// Emits a uniform `(domain_state, closure_val, arg_0..arg_{N-1}) -> val_ty` `ccc` closure shim.
///
/// # Arguments
/// * `out` - Output MLIR buffer.
/// * `shim` - [`ClosureShimSpec`] descriptor.
/// * `layout` - `(arity, num_caps, rel_env_start)` tuple.
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `val_ty` - Boxed value LLVM type string.
/// * `lf` - Newline character.
fn emit_uniform_closure_ccc_shim(
    out: &mut String,
    shim: &ClosureShimSpec,
    layout: (usize, usize, i64),
    gc_mode: GcRootLoweringMode,
    val_ty: &'static str,
    lf: char,
) {
    let (arity, num_caps, rel_env_start) = layout;
    let cc_prefix = format_call_cconv_prefix(shim.target_cconv);
    let mut body_lines = Vec::new();
    let mut next_tmp = 0_u32;
    let mut header_params = Vec::with_capacity(arity.saturating_add(2));
    header_params.push(String::from("%arg0: !llvm.ptr"));
    header_params.push(format!("%arg1: {val_ty}"));
    for a_idx in 0..arity {
        header_params.push(format!("%arg{}: {val_ty}", a_idx.saturating_add(2)));
    }
    let mut call_args = Vec::with_capacity(shim.params.len());
    let ds_pty = shim.params.first().copied().unwrap_or("!llvm.ptr");
    call_args.push(coerce_llvm_dialect_val(
        &mut body_lines,
        &mut next_tmp,
        String::from("%arg0"),
        "!llvm.ptr",
        ds_pty,
    ));
    emit_closure_shim_capture_loads(
        shim,
        (num_caps, rel_env_start),
        val_ty,
        &mut body_lines,
        &mut next_tmp,
        &mut call_args,
    );
    for a_idx in 0..arity {
        let arg_name = format!("%arg{}", a_idx.saturating_add(2));
        let pty = shim
            .params
            .get(1_usize.saturating_add(num_caps).saturating_add(a_idx))
            .copied()
            .unwrap_or(val_ty);
        call_args.push(coerce_llvm_dialect_val(
            &mut body_lines,
            &mut next_tmp,
            arg_name,
            val_ty,
            pty,
        ));
    }
    let rt = shim.ret.unwrap_or(val_ty);
    let gc_attr = format_llvm_func_gc_attr(gc_mode, shim.leaf_status, None);
    let _ = write!(
        out,
        "  llvm.func internal @{}({}) -> {val_ty}{gc_attr} {{{lf}",
        shim.shim_sym,
        header_params.join(", ")
    );
    for line in &body_lines {
        let _ = write!(out, "{line}{lf}");
    }
    let tail_kw = if rt == val_ty { " tail" } else { "" };
    let _ = write!(
        out,
        "    %0 = llvm.call{cc_prefix}{tail_kw} @{}({}) : ({}) -> {rt}{lf}",
        shim.target_sym,
        call_args.join(", "),
        shim.params.join(", ")
    );
    let mut ret_lines = Vec::new();
    let ret_val = coerce_llvm_dialect_val(
        &mut ret_lines,
        &mut next_tmp,
        String::from("%0"),
        rt,
        val_ty,
    );
    for line in &ret_lines {
        let _ = write!(out, "{line}{lf}");
    }
    let _ = write!(out, "    llvm.return {ret_val} : {val_ty}{lf}  }}{lf}");
}

/// Emits synthesized `internal` `ccc`-to-`tailcc` closure and function-pointer shims into `out`.
///
/// # Arguments
/// * `out` - Output MLIR buffer.
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `lf` - Newline character.
fn emit_closure_ccc_shims(
    out: &mut String,
    mctx: &ModuleEmitCtx,
    gc_mode: GcRootLoweringMode,
    lf: char,
) {
    let val_ty = lower_oml_type_to_llvm_str_with_mode(MlirType::Oml(OmlType::Value), gc_mode);
    for shim in mctx.closure_shims.values() {
        if let Some(layout) = shim.uniform_layout {
            emit_uniform_closure_ccc_shim(out, shim, layout, gc_mode, val_ty, lf);
            continue;
        }
        let cc_prefix = format_call_cconv_prefix(shim.target_cconv);
        let is_ocaml_clos = shim.ret.is_some();
        let mut body_lines = Vec::new();
        let mut next_tmp = 0_u32;
        let mut header_params = Vec::with_capacity(shim.params.len());
        let mut call_args = Vec::with_capacity(shim.params.len());
        for (i, &pty) in shim.params.iter().enumerate() {
            let ext_ty = if is_ocaml_clos && i > 0 { val_ty } else { pty };
            let arg_name = format!("%arg{i}");
            header_params.push(format!("{arg_name}: {ext_ty}"));
            call_args.push(coerce_llvm_dialect_val(
                &mut body_lines,
                &mut next_tmp,
                arg_name,
                ext_ty,
                pty,
            ));
        }
        let shim_ret = if is_ocaml_clos {
            Some(val_ty)
        } else {
            shim.ret
        };
        let ret_sig = shim_ret.map_or_else(String::new, |rt| format!(" -> {rt}"));
        let gc_attr = format_llvm_func_gc_attr(gc_mode, shim.leaf_status, None);
        let _ = write!(
            out,
            "  llvm.func internal @{}({}){ret_sig}{gc_attr} {{{lf}",
            shim.shim_sym,
            header_params.join(", ")
        );
        for line in &body_lines {
            let _ = write!(out, "{line}{lf}");
        }
        if let (Some(rt), Some(ext_rt)) = (shim.ret, shim_ret) {
            let tail_kw = if rt == ext_rt { " tail" } else { "" };
            let _ = write!(
                out,
                "    %0 = llvm.call{cc_prefix}{tail_kw} @{}({}) : ({}) -> {rt}{lf}",
                shim.target_sym,
                call_args.join(", "),
                shim.params.join(", ")
            );
            let mut ret_lines = Vec::new();
            let ret_val = coerce_llvm_dialect_val(
                &mut ret_lines,
                &mut next_tmp,
                String::from("%0"),
                rt,
                ext_rt,
            );
            for line in &ret_lines {
                let _ = write!(out, "{line}{lf}");
            }
            let _ = write!(out, "    llvm.return {ret_val} : {ext_rt}{lf}");
        } else {
            let _ = write!(
                out,
                "    llvm.call{cc_prefix} tail @{}({}) : ({}) -> (){lf}    llvm.return{lf}",
                shim.target_sym,
                call_args.join(", "),
                shim.params.join(", ")
            );
        }
        let _ = write!(out, "  }}{lf}");
    }
}

/// Emits module-level static strings, inline method cache globals, external globals, and extern declarations.
///
/// # Arguments
/// * `out` - Output MLIR buffer.
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `lf` - Newline character.
fn emit_module_globals_and_externs(
    out: &mut String,
    mctx: &mut ModuleEmitCtx,
    gc_mode: GcRootLoweringMode,
    lf: char,
) {
    for (ssym, stext) in &mctx.string_globals {
        let swords = encode_static_ocaml_string_words(stext.as_bytes());
        let slen = swords.len();
        let scsv: Vec<String> = swords.iter().map(ToString::to_string).collect();
        let _ = write!(
            out,
            "  llvm.mlir.global internal constant @{ssym}(dense<[{}]> : tensor<{slen}xi64>) {{addr_space = 0 : i32}} : !llvm.array<{slen} x i64>{lf}",
            scsv.join(", ")
        );
    }

    for mcsym in &mctx.method_cache_globals {
        let _ = write!(
            out,
            "  llvm.mlir.global internal @{mcsym}(dense<[0, 0]> : tensor<2xi64>) {{addr_space = 0 : i32}} : !llvm.array<2 x i64>{lf}"
        );
    }

    let clos_hdr_word = (2_i64 << 10) | (3_i64 << 8) | i64::from(BlockTag::Closure.to_byte());
    for (csym, code_sym, arity) in &mctx.static_closures {
        let closinfo = (*arity << 1) | 1;
        let _ = write!(
            out,
            "  llvm.mlir.global internal constant @{csym}() {{addr_space = 0 : i32, alignment = 8 : i64}} : !llvm.struct<(i64, !llvm.ptr, i64)> {{{lf}    %0 = llvm.mlir.constant({clos_hdr_word} : i64) : i64{lf}    %1 = llvm.mlir.addressof @{code_sym} : !llvm.ptr{lf}    %2 = llvm.mlir.constant({closinfo} : i64) : i64{lf}    %3 = llvm.mlir.zero : !llvm.struct<(i64, !llvm.ptr, i64)>{lf}    %4 = llvm.insertvalue %0, %3[0] : !llvm.struct<(i64, !llvm.ptr, i64)>{lf}    %5 = llvm.insertvalue %1, %4[1] : !llvm.struct<(i64, !llvm.ptr, i64)>{lf}    %6 = llvm.insertvalue %2, %5[2] : !llvm.struct<(i64, !llvm.ptr, i64)>{lf}    llvm.return %6 : !llvm.struct<(i64, !llvm.ptr, i64)>{lf}  }}{lf}"
        );
    }
    emit_static_vtable_globals(out, &mctx.vtable_globals, lf);

    if mctx.extern_globals.remove("__olang_oo_id_block") {
        let _ = write!(
            out,
            "  llvm.mlir.global linkonce @__olang_oo_id_block(dense<[1024, 3000000003]> : tensor<2xi64>) {{addr_space = 0 : i32}} : !llvm.array<2 x i64>{lf}"
        );
    }

    for gsym in &mctx.extern_globals {
        if mctx.extern_fns.contains_key(gsym) {
            continue;
        }
        let _ = write!(
            out,
            "  llvm.mlir.global external @{gsym}() {{addr_space = 0 : i32}} : i64{lf}"
        );
    }

    for (esym, sig) in mctx
        .extern_fn_order
        .iter()
        .filter_map(|s| mctx.extern_fns.get(s).map(|sig| (s, sig)))
    {
        let ret_s = sig.ret.map_or_else(String::new, |rt| format!(" -> {rt}"));
        let mut passthrough_items: Vec<String> = Vec::new();
        if gc_mode == GcRootLoweringMode::StatepointStackmaps && sig.leaf == GcLeafAttr::LeafNoGc {
            passthrough_items.push(String::from("\"gc-leaf-function\""));
        }
        if esym == "olang_rt_arch_setjmp" {
            passthrough_items.push(String::from("\"returns_twice\""));
        }
        if let Some((imp_mod, imp_name)) = &sig.wasm_import {
            let em = escape_mlir_str_literal(imp_mod);
            let en = escape_mlir_str_literal(imp_name);
            passthrough_items.push(format!("[\"wasm-import-module\", \"{em}\"]"));
            passthrough_items.push(format!("[\"wasm-import-name\", \"{en}\"]"));
        }
        let ext_attr = if passthrough_items.is_empty() {
            String::new()
        } else {
            format!(
                " attributes {{passthrough = [{}]}}",
                passthrough_items.join(", ")
            )
        };
        let cc_str = format_func_cconv_prefix(sig.cconv);
        let _ = write!(
            out,
            "  llvm.func {cc_str}@{esym}({}){ret_s}{ext_attr}{lf}",
            sig.params.join(", ")
        );
    }
}

/// Emits static read-only `llvm.mlir.global internal constant @__olang_vtable_*` dispatch tables.
///
/// # Arguments
/// * `out` - Destination MLIR `llvm`-dialect text buffer.
/// * `vtable_globals` - Map `vtable_sym -> [(static_clos_sym, tag_hash)]` sorted by `tag_hash`.
/// * `lf` - Newline character.
fn emit_static_vtable_globals(
    out: &mut String,
    vtable_globals: &BTreeMap<String, Vec<(String, i64)>>,
    lf: char,
) {
    for (vsym, entries) in vtable_globals {
        let m_cnt = i64::try_from(entries.len()).unwrap_or(0);
        let wosize = 2_i64.saturating_add(m_cnt.saturating_mul(2));
        let hdr_word = (wosize << 10) | (3_i64 << 8);
        let tagged_mc = (m_cnt << 1) | 1;
        let mut field_tys = vec!["i64", "i64", "i64"];
        for _ in entries {
            field_tys.push("!llvm.ptr");
            field_tys.push("i64");
        }
        let struct_ty = format!("!llvm.struct<({})>", field_tys.join(", "));
        let _ = write!(
            out,
            "  llvm.mlir.global internal constant @{vsym}() {{addr_space = 0 : i32, alignment = 8 : i64}} : {struct_ty} {{{lf}"
        );
        let _ = write!(
            out,
            "    %h = llvm.mlir.constant({hdr_word} : i64) : i64{lf}    %mc = llvm.mlir.constant({tagged_mc} : i64) : i64{lf}    %r0 = llvm.mlir.constant(1 : i64) : i64{lf}    %c8 = llvm.mlir.constant(8 : i64) : i64{lf}    %s0 = llvm.mlir.zero : {struct_ty}{lf}    %s1 = llvm.insertvalue %h, %s0[0] : {struct_ty}{lf}    %s2 = llvm.insertvalue %mc, %s1[1] : {struct_ty}{lf}    %s3 = llvm.insertvalue %r0, %s2[2] : {struct_ty}{lf}"
        );
        let mut prev_s = String::from("%s3");
        for (idx, (clos_sym, tag_hash)) in entries.iter().enumerate() {
            let slot_cl = 3_usize.saturating_add(idx.saturating_mul(2));
            let slot_tg = slot_cl.saturating_add(1);
            let tagged_hash = (*tag_hash << 1) | 1;
            let s_cl = format!("%sa{idx}");
            let s_tg = format!("%sb{idx}");
            let _ = write!(
                out,
                "    %b{idx} = llvm.mlir.addressof @{clos_sym} : !llvm.ptr{lf}    %p{idx} = llvm.getelementptr %b{idx}[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8{lf}    %t{idx} = llvm.mlir.constant({tagged_hash} : i64) : i64{lf}    {s_cl} = llvm.insertvalue %p{idx}, {prev_s}[{slot_cl}] : {struct_ty}{lf}    {s_tg} = llvm.insertvalue %t{idx}, {s_cl}[{slot_tg}] : {struct_ty}{lf}"
            );
            prev_s = s_tg;
        }
        let _ = write!(out, "    llvm.return {prev_s} : {struct_ty}{lf}  }}{lf}");
    }
}

/// Converts an `oml` [`MlirModuleSpec`] into MLIR 23-verified `llvm` dialect [`VerifiedMlirText`]
/// under [`GcRootLoweringMode::ShadowStackFallback`].
///
/// # Arguments
/// * `unit_name` - Compilation unit name for `@olang_frametable_<unit>` and verification diagnostics.
/// * `module` - Input `oml` [`MlirModuleSpec`].
/// * `engine` - Typestate-verified [`MlirEngine`] verifying the emitted MLIR `llvm` dialect module.
///
/// # Returns
/// Verified [`VerifiedMlirText`] in the MLIR `llvm` dialect.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if MLIR `llvm` dialect verification fails.
pub fn convert_oml_to_llvm_verified(
    unit_name: &str,
    module: &MlirModuleSpec,
    engine: &MlirEngine<'_, DialectsRegistered>,
) -> OlangResult<VerifiedMlirText> {
    convert_oml_to_llvm_verified_with_mode(
        unit_name,
        module,
        GcRootLoweringMode::ShadowStackFallback,
        engine,
    )
}

/// Converts an `oml` [`MlirModuleSpec`] into MLIR 23-verified `llvm` dialect [`VerifiedMlirText`] using `gc_mode`.
///
/// # Arguments
/// * `unit_name` - Compilation unit name for `@olang_frametable_<unit>` and verification diagnostics.
/// * `module` - Input `oml` [`MlirModuleSpec`].
/// * `gc_mode` - Selected [`GcRootLoweringMode`].
/// * `engine` - Typestate-verified [`MlirEngine`] verifying the emitted MLIR `llvm` dialect module.
///
/// # Returns
/// Verified [`VerifiedMlirText`] in the MLIR `llvm` dialect.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if MLIR `llvm` dialect verification fails.
pub fn convert_oml_to_llvm_verified_with_mode(
    unit_name: &str,
    module: &MlirModuleSpec,
    gc_mode: GcRootLoweringMode,
    engine: &MlirEngine<'_, DialectsRegistered>,
) -> OlangResult<VerifiedMlirText> {
    let (llvm_text, _sites) = convert_oml_to_llvm_text_with_mode(unit_name, module, gc_mode);
    let label_str = format!("{}.mlir", sanitize_frametable_unit(unit_name));
    let label_path = MlirSourcePath::new(&label_str)?;
    let verified = engine.parse_and_verify_module(&label_path, &llvm_text)?;
    let normalized = verified.as_str().replace(
        "(dense<0> : tensor<2xi64>)",
        "(dense<[0, 0]> : tensor<2xi64>)",
    );
    Ok(VerifiedMlirText::new(normalized))
}

/// Checks whether every operation in `module` is supported by the zero-text [`LlvmDialectBuilder`]
/// fast path (scalar/int63, unboxed `f64` SIMD, stack `alloca` blocks, `GcLeaf` functions, CFG, and calls).
///
/// # Arguments
/// * `module` - Input `oml` [`MlirModuleSpec`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
///
/// # Returns
/// `true` when `module` can be constructed directly via [`LlvmDialectBuilder`] without text emission.
fn is_direct_llvm_builder_module(module: &MlirModuleSpec, gc_mode: GcRootLoweringMode) -> bool {
    if !matches!(
        gc_mode,
        GcRootLoweringMode::StatepointStackmaps | GcRootLoweringMode::WasmLinearShadowStack
    ) {
        return false;
    }
    let wasm_leaf_set =
        (gc_mode == GcRootLoweringMode::WasmLinearShadowStack).then(|| compute_gc_leaf_set(module));
    for f in &module.functions {
        if f.blocks.is_empty() {
            continue;
        }
        if f.debug.fn_loc.is_some()
            || !f.debug.op_locs.is_empty()
            || !f.debug.ssa_locs.is_empty()
            || !f.debug.variables.is_empty()
        {
            return false;
        }
        if let Some(leaf_fns) = &wasm_leaf_set
            && !leaf_fns.contains(&f.sym_name)
            && !analyze_gc_liveness(f, gc_mode, leaf_fns)
                .root_slots
                .is_empty()
        {
            return false;
        }
        let param_tys: Vec<&'static str> = f
            .arg_types
            .iter()
            .map(|&t| lower_oml_type_to_llvm_str_with_mode(t, gc_mode))
            .collect();
        let ret_ty = f
            .ret_types
            .first()
            .map(|&t| lower_oml_type_to_llvm_str_with_mode(t, gc_mode));
        if function_has_self_musttail(f, &param_tys, ret_ty, gc_mode) {
            return false;
        }
        for blk in &f.blocks {
            for op in &blk.ops {
                if let OpKind::Generic {
                    op_name,
                    operands,
                    attrs,
                    ..
                } = op
                {
                    let supported = match op_name.as_str() {
                        "arith.constant"
                        | "oml.tag_int"
                        | "oml.untag_int"
                        | "oml.make_header"
                        | "oml.header_tag"
                        | "oml.header_wosize"
                        | "oml.alloc_stack_block"
                        | "oml.load_field"
                        | "oml.store_init"
                        | "oml.direct_call"
                        | "llvm.fneg"
                        | "llvm.fadd"
                        | "llvm.fsub"
                        | "llvm.fmul"
                        | "llvm.fdiv"
                        | "llvm.add"
                        | "llvm.sub"
                        | "llvm.mul"
                        | "llvm.and"
                        | "llvm.or"
                        | "llvm.xor"
                        | "llvm.shl"
                        | "llvm.lshr"
                        | "llvm.ashr" => true,
                        "oml.float_array_get" | "oml.float_array_set" => {
                            parse_oml_bounds_mode(attrs) != BoundsCheckMode::Checked
                        }
                        "llvm.icmp" => operands.len() >= 2,
                        _ => false,
                    };
                    if !supported {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Map of hoisted entry-block stack `alloca` `(base_ptr, payload_ptr)` SSA values.
type BuilderStackPtrMap<'c, 'r> =
    BTreeMap<u32, (melior::ir::Value<'c, 'r>, melior::ir::Value<'c, 'r>)>;

/// Map of defined in-memory SSA values (`ssa_id -> Value`).
type BuilderValMap<'c, 'r> = BTreeMap<u32, melior::ir::Value<'c, 'r>>;

/// Returns the heap-block address pointer type (`!llvm.ptr<1>` under statepoints, `!llvm.ptr` otherwise).
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
///
/// # Returns
/// Address-space-1 or address-space-0 pointer [`melior::ir::Type`].
const fn builder_heap_ptr_type<'c>(
    b: &LlvmDialectBuilder<'c>,
    gc_mode: GcRootLoweringMode,
) -> melior::ir::Type<'c> {
    match gc_mode {
        GcRootLoweringMode::StatepointStackmaps => b.gc_ptr_type(),
        GcRootLoweringMode::ShadowStackFallback | GcRootLoweringMode::WasmLinearShadowStack => {
            b.ptr_type()
        }
    }
}

/// Maps an [`MlirType`] directly to a `melior::ir::Type<'c>` on `b` under `gc_mode`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `ty` - Source [`MlirType`].
/// * `is_stack_or_imm` - `(is_stack_blk, is_imm)` overrides for `!oml.value` SSA slots.
///
/// # Returns
/// Corresponding LLVM dialect [`melior::ir::Type`].
const fn builder_llvm_type<'c>(
    b: &LlvmDialectBuilder<'c>,
    gc_mode: GcRootLoweringMode,
    ty: MlirType,
    is_stack_or_imm: (bool, bool),
) -> melior::ir::Type<'c> {
    let (is_stack, is_imm) = is_stack_or_imm;
    if is_stack {
        return b.ptr_type();
    }
    if is_imm && matches!(ty, MlirType::Oml(OmlType::Value) | MlirType::Hloml(_)) {
        return b.i64_type();
    }
    match ty {
        MlirType::Builtin(BuiltinScalarType::I1) => b.i1_type(),
        MlirType::Builtin(BuiltinScalarType::I8) => b.i8_type(),
        MlirType::Builtin(BuiltinScalarType::I32) => b.i32_type(),
        MlirType::Builtin(BuiltinScalarType::I64) | MlirType::Oml(OmlType::Header) => b.i64_type(),
        MlirType::Builtin(BuiltinScalarType::F64) => b.f64_type(),
        MlirType::Builtin(BuiltinScalarType::LlvmPtr)
        | MlirType::Oml(OmlType::DomainState | OmlType::Fiber | OmlType::CPtr) => b.ptr_type(),
        MlirType::Oml(OmlType::Value) | MlirType::Hloml(_) => match gc_mode {
            GcRootLoweringMode::StatepointStackmaps => b.gc_ptr_type(),
            GcRootLoweringMode::ShadowStackFallback | GcRootLoweringMode::WasmLinearShadowStack => {
                b.i64_type()
            }
        },
    }
}

/// Coerces an in-memory `melior::ir::Value<'c, 'b>` from `val.r#type()` to `dst_ty` without `addrspacecast`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `block` - Current [`melior::ir::Block`].
/// * `val` - Source SSA [`melior::ir::Value`].
/// * `dst_ty` - Target [`melior::ir::Type`].
///
/// # Returns
/// Coerced [`melior::ir::Value`].
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if conversion instruction emission fails.
fn coerce_builder_val<'c, 'b>(
    b: &LlvmDialectBuilder<'c>,
    block: &'b melior::ir::Block<'c>,
    val: melior::ir::Value<'c, 'b>,
    dst_ty: melior::ir::Type<'c>,
) -> OlangResult<melior::ir::Value<'c, 'b>> {
    let src_ty = val.r#type();
    if src_ty == dst_ty {
        return Ok(val);
    }
    let i1_t = b.i1_type();
    let i8_t = b.i8_type();
    let i32_t = b.i32_type();
    let i64_t = b.i64_type();
    let f64_t = b.f64_type();
    if src_ty != i64_t {
        let as_i64 = if src_ty == i1_t || src_ty == i8_t || src_ty == i32_t {
            b.zext(block, val, i64_t)
        } else if src_ty == f64_t {
            b.bitcast(block, val, i64_t)
        } else {
            b.ptrtoint(block, val, i64_t)
        };
        return as_i64.and_then(|v64| coerce_builder_val(b, block, v64, dst_ty));
    }
    if dst_ty == i1_t || dst_ty == i8_t || dst_ty == i32_t {
        b.trunc(block, val, dst_ty)
    } else if dst_ty == f64_t {
        b.bitcast(block, val, f64_t)
    } else {
        b.inttoptr(block, val, dst_ty)
    }
}

/// Looks up `s` in `vals` (falling back to tagged `Val_unit = 1 : i64`) and coerces to `dst_ty`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `block` - Current [`melior::ir::Block`].
/// * `vals` - Active [`BuilderValMap`].
/// * `s` - Requested [`SsaVal`].
/// * `dst_ty` - Target [`melior::ir::Type`].
///
/// # Returns
/// Coerced [`melior::ir::Value`].
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if instruction emission fails.
fn lookup_coerced_builder_val<'c, 'r>(
    b: &LlvmDialectBuilder<'c>,
    block: &'r melior::ir::Block<'c>,
    vals: &BuilderValMap<'c, 'r>,
    s: SsaVal,
    dst_ty: melior::ir::Type<'c>,
) -> OlangResult<melior::ir::Value<'c, 'r>> {
    vals.get(&s.id)
        .copied()
        .ok_or(())
        .or_else(|()| b.const_i64(block, 1))
        .and_then(|v| coerce_builder_val(b, block, v, dst_ty))
}

/// Emits constant, immediate-tagging, and `oml.make_header` ops on `b`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `block` - Current [`melior::ir::Block`].
/// * `vals` - Mutable [`BuilderValMap`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `op` - [`GenericOpView`] tuple.
///
/// # Returns
/// `Ok(true)` if handled, `Ok(false)` to delegate to header-extract / memory / ALU builder helpers.
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
fn emit_builder_const_and_tag_op<'c, 'r>(
    b: &LlvmDialectBuilder<'c>,
    gc_mode: GcRootLoweringMode,
    block: &'r melior::ir::Block<'c>,
    vals: &mut BuilderValMap<'c, 'r>,
    plan: &GcLivenessPlan,
    op: GenericOpView<'_>,
) -> OlangResult<bool> {
    let (op_name, operands, results, attrs) = op;
    let res = oml_op_at(results, 0);
    let i64_t = b.i64_type();
    match op_name {
        "arith.constant" => {
            let v_res = match find_attr(attrs, "value") {
                Some(MlirAttr::Flag(fl)) => b.const_i1(block, *fl),
                Some(MlirAttr::I8(n)) => {
                    b.const_i64(block, i64::from(u8::from_ne_bytes(n.to_ne_bytes())))
                }
                Some(MlirAttr::I32(n)) => b.const_i32(block, *n),
                Some(MlirAttr::F64Bits(bits)) => b.const_f64(block, f64::from_bits(*bits)),
                Some(MlirAttr::I64(n)) => b.const_i64(block, *n),
                _ => b.const_i64(block, 0),
            };
            v_res.map(|v| {
                vals.insert(res.id, v);
                true
            })
        }
        "oml.tag_int" => {
            let src = oml_op_at(operands, 0);
            lookup_coerced_builder_val(b, block, vals, src, i64_t)
                .and_then(|sv| {
                    b.const_i64(block, 1).and_then(|c1| {
                        b.int_binop(block, BuilderIntBinOp::Shl, sv, c1)
                            .and_then(|sh| b.int_binop(block, BuilderIntBinOp::Or, sh, c1))
                    })
                })
                .and_then(|tagged| {
                    let dst_t = builder_llvm_type(
                        b,
                        gc_mode,
                        res.ty,
                        (false, plan.immediates.contains(&res.id)),
                    );
                    coerce_builder_val(b, block, tagged, dst_t)
                })
                .map(|v| {
                    vals.insert(res.id, v);
                    true
                })
        }
        "oml.untag_int" => {
            let src = oml_op_at(operands, 0);
            lookup_coerced_builder_val(b, block, vals, src, i64_t)
                .and_then(|sv| {
                    b.const_i64(block, 1)
                        .and_then(|c1| b.int_binop(block, BuilderIntBinOp::Ashr, sv, c1))
                })
                .and_then(|u| {
                    coerce_builder_val(
                        b,
                        block,
                        u,
                        builder_llvm_type(b, gc_mode, res.ty, (false, false)),
                    )
                })
                .map(|v| {
                    vals.insert(res.id, v);
                    true
                })
        }
        "oml.make_header" => {
            let wo = oml_op_at(operands, 0);
            let tg = oml_op_at(operands, 1);
            lookup_coerced_builder_val(b, block, vals, wo, i64_t)
                .and_then(|wv| {
                    lookup_coerced_builder_val(b, block, vals, tg, i64_t).and_then(|tv| {
                        b.const_i64(block, 10).and_then(|c10| {
                            b.const_i64(block, 255).and_then(|cff| {
                                b.int_binop(block, BuilderIntBinOp::Shl, wv, c10)
                                    .and_then(|hi| {
                                        b.int_binop(block, BuilderIntBinOp::And, tv, cff).and_then(
                                            |lo| b.int_binop(block, BuilderIntBinOp::Or, hi, lo),
                                        )
                                    })
                            })
                        })
                    })
                })
                .map(|v| {
                    vals.insert(res.id, v);
                    true
                })
        }
        _ => Ok(false),
    }
}

/// Emits `oml.header_tag`, `oml.header_wosize`, and `oml.alloc_stack_block` ops on `b`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `block` - Current [`melior::ir::Block`].
/// * `vals` - Mutable [`BuilderValMap`].
/// * `stack_ptrs` - Hoisted [`BuilderStackPtrMap`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `op` - [`GenericOpView`] tuple.
///
/// # Returns
/// `Ok(true)` if handled, `Ok(false)` otherwise.
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
fn emit_builder_mem_and_hdr_op<'c, 'r>(
    b: &LlvmDialectBuilder<'c>,
    gc_mode: GcRootLoweringMode,
    block: &'r melior::ir::Block<'c>,
    vals: &mut BuilderValMap<'c, 'r>,
    stack_ptrs: &BuilderStackPtrMap<'c, 'r>,
    plan: &GcLivenessPlan,
    op: GenericOpView<'_>,
) -> OlangResult<bool> {
    emit_builder_const_and_tag_op(b, gc_mode, block, vals, plan, op).and_then(|handled| {
        if handled {
            return Ok(true);
        }
        let (op_name, operands, results, _attrs) = op;
        let res = oml_op_at(results, 0);
        let i64_t = b.i64_type();
        let heap_p = builder_heap_ptr_type(b, gc_mode);
        match op_name {
            "oml.header_tag" | "oml.header_wosize" => {
                let blk_s = oml_op_at(operands, 0);
                let load_hdr = if let Some(&(base_p, _)) = stack_ptrs.get(&blk_s.id) {
                    b.load_typed(block, base_p, i64_t, 8)
                } else {
                    lookup_coerced_builder_val(b, block, vals, blk_s, heap_p).and_then(|gp| {
                        b.const_i64(block, -1).and_then(|cm1| {
                            b.gep_i64(block, gp, &[cm1], LlvmGepBounds::Unchecked)
                                .and_then(|hp| b.load_typed(block, hp, i64_t, 8))
                        })
                    })
                };
                load_hdr
                    .and_then(|hw| {
                        if op_name == "oml.header_tag" {
                            b.const_i64(block, 255)
                                .and_then(|cff| b.int_binop(block, BuilderIntBinOp::And, hw, cff))
                        } else {
                            b.const_i64(block, 10)
                                .and_then(|c10| b.int_binop(block, BuilderIntBinOp::Lshr, hw, c10))
                        }
                    })
                    .map(|v| {
                        vals.insert(res.id, v);
                        true
                    })
            }
            "oml.alloc_stack_block" => {
                let hdr_s = oml_op_at(operands, 0);
                stack_ptrs
                    .get(&res.id)
                    .copied()
                    .map_or(Ok(true), |(base_p, payload_p)| {
                        let static_pair = plan
                            .stack_blocks
                            .get(&res.id)
                            .and_then(|&(wo_opt, tag_opt)| Some((wo_opt?, tag_opt?)));
                        let hdr_val = if let Some((wo_k, tag_k)) = static_pair {
                            let packed = (wo_k << 10) | (3_i64 << 8) | (tag_k & 0xFF);
                            b.const_i64(block, packed)
                        } else {
                            lookup_coerced_builder_val(b, block, vals, hdr_s, i64_t).and_then(
                                |hv| {
                                    b.const_i64(block, 768).and_then(|c768| {
                                        b.int_binop(block, BuilderIntBinOp::Or, hv, c768)
                                    })
                                },
                            )
                        };
                        hdr_val
                            .and_then(|bh| b.store_typed(block, bh, base_p, 8))
                            .map(|()| {
                                vals.insert(res.id, payload_p);
                                true
                            })
                    })
            }
            _ => Ok(false),
        }
    })
}

/// Selects [`LlvmTailKind`] (`None`, `Tail`, or `MustTail`) for a direct [`LlvmDialectBuilder`] call.
///
/// # Arguments
/// * `fctx` - Enclosing [`BuilderFnCtx`].
/// * `callee` - Callee symbol name.
/// * `callee_cc` - Callee [`LlvmCallingConv`].
/// * `arg_tys` - Lowered call argument types.
/// * `call_rt` - Lowered call return type.
/// * `is_tail` - Whether the call is immediately followed by `FuncReturn` of its result.
///
/// # Returns
/// [`LlvmTailKind`] for `call_direct_with_cconv`.
fn select_builder_tail_kind<'c>(
    fctx: &BuilderFnCtx<'_, 'c, '_>,
    callee: &str,
    callee_cc: LlvmCallingConv,
    arg_tys: &[melior::ir::Type<'c>],
    call_rt: Option<melior::ir::Type<'c>>,
    is_tail: AttrFlag,
) -> LlvmTailKind {
    if is_tail == AttrFlag::Disabled {
        return LlvmTailKind::None;
    }
    let can_musttail = fctx.fn_cconv == callee_cc
        && fctx.stack_ptrs.is_empty()
        && fctx.param_tys == arg_tys
        && fctx.ret_ty == call_rt
        && (fctx.gc_mode == GcRootLoweringMode::WasmLinearShadowStack
            || (fctx.gc_leaf_fns.contains(callee) && fctx.is_leaf));
    if can_musttail {
        LlvmTailKind::MustTail
    } else {
        LlvmTailKind::Tail
    }
}

/// Emits field/float-array load/store, direct call, float, comparison, and integer ALU ops on `b`.
///
/// # Arguments
/// * `fctx` - Mutable [`BuilderFnCtx`].
/// * `block` - Current [`melior::ir::Block`].
/// * `site` - `(block_ops, op_idx)` for tail-position detection.
/// * `op` - [`GenericOpView`] tuple.
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
fn emit_builder_generic_op<'c, 'r>(
    fctx: &mut BuilderFnCtx<'_, 'c, 'r>,
    block: &'r melior::ir::Block<'c>,
    site: (&[OpKind], usize),
    op: GenericOpView<'_>,
) -> OlangResult<()> {
    let b = fctx.b;
    let gc_mode = fctx.gc_mode;
    let plan = fctx.plan;
    emit_builder_mem_and_hdr_op(
        b,
        gc_mode,
        block,
        &mut fctx.vals,
        &fctx.stack_ptrs,
        plan,
        op,
    )
    .and_then(|done| {
        if done {
            return Ok(());
        }
        let (op_name, operands, results, _attrs) = op;
        let res = oml_op_at(results, 0);
        let i64_t = b.i64_type();
        let heap_p = builder_heap_ptr_type(b, gc_mode);
        let val_w = builder_llvm_type(b, gc_mode, MlirType::Oml(OmlType::Value), (false, false));
        match op_name {
            "oml.load_field" => {
                let blk_s = oml_op_at(operands, 0);
                let idx_s = oml_op_at(operands, 1);
                let dst_t = builder_llvm_type(
                    b,
                    gc_mode,
                    res.ty,
                    (
                        plan.stack_blocks.contains_key(&res.id),
                        plan.immediates.contains(&res.id),
                    ),
                );
                lookup_coerced_builder_val(b, block, &fctx.vals, idx_s, i64_t)
                    .and_then(|iv| {
                        if let Some(&(_, payload_p)) = fctx.stack_ptrs.get(&blk_s.id) {
                            b.gep_i64(block, payload_p, &[iv], LlvmGepBounds::InBounds)
                        } else {
                            lookup_coerced_builder_val(b, block, &fctx.vals, blk_s, heap_p)
                                .and_then(|gp| {
                                    b.gep_i64(block, gp, &[iv], LlvmGepBounds::Unchecked)
                                })
                        }
                    })
                    .and_then(|fp| b.load_typed(block, fp, dst_t, 8))
                    .map(|v| {
                        fctx.vals.insert(res.id, v);
                    })
            }
            "oml.store_init" => {
                let blk_s = oml_op_at(operands, 0);
                let idx_s = oml_op_at(operands, 1);
                let elem_s = oml_op_at(operands, 2);
                lookup_coerced_builder_val(b, block, &fctx.vals, idx_s, i64_t).and_then(|iv| {
                    if let Some(&(_, payload_p)) = fctx.stack_ptrs.get(&blk_s.id) {
                        let vt = builder_llvm_type(
                            b,
                            gc_mode,
                            elem_s.ty,
                            (
                                plan.stack_blocks.contains_key(&elem_s.id),
                                plan.immediates.contains(&elem_s.id),
                            ),
                        );
                        lookup_coerced_builder_val(b, block, &fctx.vals, elem_s, vt).and_then(
                            |vv| {
                                b.gep_i64(block, payload_p, &[iv], LlvmGepBounds::InBounds)
                                    .and_then(|fp| b.store_typed(block, vv, fp, 8))
                            },
                        )
                    } else {
                        lookup_coerced_builder_val(b, block, &fctx.vals, elem_s, val_w).and_then(
                            |vv| {
                                lookup_coerced_builder_val(b, block, &fctx.vals, blk_s, heap_p)
                                    .and_then(|gp| {
                                        b.gep_i64(block, gp, &[iv], LlvmGepBounds::Unchecked)
                                    })
                                    .and_then(|fp| b.store_typed(block, vv, fp, 8))
                            },
                        )
                    }
                })
            }
            "oml.float_array_get" | "oml.float_array_set" => {
                emit_builder_float_array_op(fctx, block, op_name, operands, results)
            }
            _ => emit_builder_call_and_alu_op(fctx, block, site, op),
        }
    })
}

/// Emits unboxed `oml.float_array_get` and `oml.float_array_set` ops on `b`.
///
/// # Arguments
/// * `fctx` - Mutable [`BuilderFnCtx`].
/// * `block` - Current [`melior::ir::Block`].
/// * `op_name` - `"oml.float_array_get"` or `"oml.float_array_set"`.
/// * `operands` - Operation operands.
/// * `results` - Operation results.
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
fn emit_builder_float_array_op<'c, 'r>(
    fctx: &mut BuilderFnCtx<'_, 'c, 'r>,
    block: &'r melior::ir::Block<'c>,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
) -> OlangResult<()> {
    let b = fctx.b;
    let arr_s = oml_op_at(operands, 0);
    let idx_s = oml_op_at(operands, 1);
    let i64_t = b.i64_type();
    let f64_t = b.f64_type();
    let gc_p = builder_heap_ptr_type(b, fctx.gc_mode);
    if op_name == "oml.float_array_get" {
        let res = oml_op_at(results, 0);
        lookup_coerced_builder_val(b, block, &fctx.vals, idx_s, i64_t)
            .and_then(|iv| {
                lookup_coerced_builder_val(b, block, &fctx.vals, arr_s, gc_p)
                    .and_then(|gp| b.gep_f64(block, gp, &[iv], LlvmGepBounds::InBounds))
            })
            .and_then(|ep| b.load_typed(block, ep, f64_t, 8))
            .map(|fv| {
                fctx.vals.insert(res.id, fv);
            })
    } else {
        let elem_s = oml_op_at(operands, 2);
        lookup_coerced_builder_val(b, block, &fctx.vals, idx_s, i64_t).and_then(|iv| {
            lookup_coerced_builder_val(b, block, &fctx.vals, elem_s, f64_t).and_then(|fv| {
                lookup_coerced_builder_val(b, block, &fctx.vals, arr_s, gc_p)
                    .and_then(|gp| b.gep_f64(block, gp, &[iv], LlvmGepBounds::InBounds))
                    .and_then(|ep| b.store_typed(block, fv, ep, 8))
            })
        })
    }
}

/// Emits `oml.direct_call` and floating-point (`contract`) ops on `b`, delegating integer ALU/icmp.
///
/// # Arguments
/// * `fctx` - Mutable [`BuilderFnCtx`].
/// * `block` - Current [`melior::ir::Block`].
/// * `site` - `(block_ops, op_idx)` for tail-position detection.
/// * `op` - [`GenericOpView`] tuple.
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
fn emit_builder_call_and_alu_op<'c, 'r>(
    fctx: &mut BuilderFnCtx<'_, 'c, 'r>,
    block: &'r melior::ir::Block<'c>,
    site: (&[OpKind], usize),
    op: GenericOpView<'_>,
) -> OlangResult<()> {
    let b = fctx.b;
    let gc_mode = fctx.gc_mode;
    let plan = fctx.plan;
    let (op_name, operands, results, attrs) = op;
    let res = oml_op_at(results, 0);
    let f64_t = b.f64_type();
    match op_name {
        "oml.direct_call" => {
            let callee = match find_attr(attrs, "callee") {
                Some(MlirAttr::SymRef(s)) => s.as_str(),
                _ => "olang_direct_callee",
            };
            let call_res = results.first().copied();
            let call_rt = call_res.map(|r| builder_llvm_type(b, gc_mode, r.ty, (false, false)));
            let arg_tys: Vec<melior::ir::Type<'c>> = operands
                .iter()
                .map(|&op_s| builder_llvm_type(b, gc_mode, op_s.ty, (false, false)))
                .collect();
            let callee_cc = resolve_callee_cconv(callee, fctx.fn_cconvs);
            let is_tail = check_tail_position(site.0, site.1, call_res, 0);
            let tail_kind =
                select_builder_tail_kind(fctx, callee, callee_cc, &arg_tys, call_rt, is_tail);
            operands
                .iter()
                .zip(arg_tys.iter())
                .map(|(&op_s, &aty)| lookup_coerced_builder_val(b, block, &fctx.vals, op_s, aty))
                .collect::<OlangResult<Vec<_>>>()
                .and_then(|call_args| {
                    b.call_direct_with_cconv(
                        block, callee, &call_args, call_rt, tail_kind, callee_cc,
                    )
                })
                .and_then(|opt_v| {
                    if let (Some(r0), Some(v)) = (results.first(), opt_v) {
                        let dst_t = builder_llvm_type(
                            b,
                            gc_mode,
                            r0.ty,
                            (false, plan.immediates.contains(&r0.id)),
                        );
                        coerce_builder_val(b, block, v, dst_t).map(|cv| {
                            fctx.vals.insert(r0.id, cv);
                        })
                    } else {
                        Ok(())
                    }
                })
        }
        "llvm.fneg" => {
            let s0 = oml_op_at(operands, 0);
            lookup_coerced_builder_val(b, block, &fctx.vals, s0, f64_t)
                .and_then(|fv| b.fneg(block, fv, FastMathMode::Contract))
                .map(|v| {
                    fctx.vals.insert(res.id, v);
                })
        }
        "llvm.fadd" | "llvm.fsub" | "llvm.fmul" | "llvm.fdiv" => {
            let s0 = oml_op_at(operands, 0);
            let s1 = oml_op_at(operands, 1);
            let (fop, fm) = match op_name {
                "llvm.fadd" => (LlvmFloatBinOp::Add, FastMathMode::Contract),
                "llvm.fsub" => (LlvmFloatBinOp::Sub, FastMathMode::Contract),
                "llvm.fmul" => (LlvmFloatBinOp::Mul, FastMathMode::Contract),
                _ => (LlvmFloatBinOp::Div, FastMathMode::Strict),
            };
            lookup_coerced_builder_val(b, block, &fctx.vals, s0, f64_t)
                .and_then(|lv| {
                    lookup_coerced_builder_val(b, block, &fctx.vals, s1, f64_t)
                        .and_then(|rv| b.float_binop(block, fop, lv, rv, fm))
                })
                .map(|v| {
                    fctx.vals.insert(res.id, v);
                })
        }
        _ => emit_builder_icmp_and_int_binop(b, block, &mut fctx.vals, op),
    }
}

/// Emits `llvm.icmp` and 64-bit integer binary ALU ops on `b`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `block` - Current [`melior::ir::Block`].
/// * `vals` - Mutable [`BuilderValMap`].
/// * `op` - [`GenericOpView`] tuple.
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
fn emit_builder_icmp_and_int_binop<'c, 'r>(
    b: &LlvmDialectBuilder<'c>,
    block: &'r melior::ir::Block<'c>,
    vals: &mut BuilderValMap<'c, 'r>,
    op: GenericOpView<'_>,
) -> OlangResult<()> {
    let (op_name, operands, results, attrs) = op;
    let res = oml_op_at(results, 0);
    let i64_t = b.i64_type();
    let s0 = oml_op_at(operands, 0);
    let s1 = oml_op_at(operands, 1);
    if op_name == "llvm.icmp" {
        let pred = match find_attr(attrs, "predicate") {
            Some(MlirAttr::I64(1)) => LlvmIcmpPred::Ne,
            Some(MlirAttr::I64(2)) => LlvmIcmpPred::Slt,
            Some(MlirAttr::I64(3)) => LlvmIcmpPred::Sle,
            Some(MlirAttr::I64(4)) => LlvmIcmpPred::Sgt,
            Some(MlirAttr::I64(5)) => LlvmIcmpPred::Sge,
            Some(MlirAttr::I64(6)) => LlvmIcmpPred::Ult,
            Some(MlirAttr::I64(7)) => LlvmIcmpPred::Ule,
            Some(MlirAttr::I64(8)) => LlvmIcmpPred::Ugt,
            Some(MlirAttr::I64(9)) => LlvmIcmpPred::Uge,
            _ => LlvmIcmpPred::Eq,
        };
        lookup_coerced_builder_val(b, block, vals, s0, i64_t)
            .and_then(|lv| {
                lookup_coerced_builder_val(b, block, vals, s1, i64_t)
                    .and_then(|rv| b.icmp(block, pred, lv, rv))
            })
            .map(|v| {
                vals.insert(res.id, v);
            })
    } else {
        let ibop = match op_name {
            "llvm.sub" => BuilderIntBinOp::Sub,
            "llvm.mul" => BuilderIntBinOp::Mul,
            "llvm.and" => BuilderIntBinOp::And,
            "llvm.or" => BuilderIntBinOp::Or,
            "llvm.xor" => BuilderIntBinOp::Xor,
            "llvm.shl" => BuilderIntBinOp::Shl,
            "llvm.lshr" => BuilderIntBinOp::Lshr,
            "llvm.ashr" => BuilderIntBinOp::Ashr,
            _ => BuilderIntBinOp::Add,
        };
        lookup_coerced_builder_val(b, block, vals, s0, i64_t)
            .and_then(|lv| {
                lookup_coerced_builder_val(b, block, vals, s1, i64_t)
                    .and_then(|rv| b.int_binop(block, ibop, lv, rv))
            })
            .map(|v| {
                vals.insert(res.id, v);
            })
    }
}

/// Coerces branch arguments `args` against `dest_params` on `b`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `block` - Current [`melior::ir::Block`].
/// * `vals` - Active [`BuilderValMap`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `args` - Forwarded [`SsaVal`] slice.
/// * `dest_params` - Target block formal [`SsaVal`] slice.
///
/// # Returns
/// Coerced branch operand [`melior::ir::Value`] vector.
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if coercion fails.
fn collect_builder_br_args<'c, 'r>(
    b: &LlvmDialectBuilder<'c>,
    gc_mode: GcRootLoweringMode,
    block: &'r melior::ir::Block<'c>,
    vals: &BuilderValMap<'c, 'r>,
    plan: &GcLivenessPlan,
    args: &[SsaVal],
    dest_params: &[SsaVal],
) -> OlangResult<Vec<melior::ir::Value<'c, 'r>>> {
    args.iter()
        .enumerate()
        .map(|(i, &a)| {
            let tp = dest_params.get(i).copied().unwrap_or(a);
            let exp = builder_llvm_type(
                b,
                gc_mode,
                tp.ty,
                (
                    plan.stack_blocks.contains_key(&tp.id),
                    plan.immediates.contains(&tp.id),
                ),
            );
            lookup_coerced_builder_val(b, block, vals, a, exp)
        })
        .collect()
}

/// Mutable per-function state shared across [`emit_builder_block_op`] calls.
struct BuilderFnCtx<'a, 'c, 'r> {
    /// Active [`LlvmDialectBuilder`].
    b: &'a LlvmDialectBuilder<'c>,
    /// Active [`GcRootLoweringMode`].
    gc_mode: GcRootLoweringMode,
    /// Ordered [`melior::ir::BlockRef`] slice of the current function.
    block_refs: &'r [melior::ir::BlockRef<'c, 'r>],
    /// Canonicalized source [`FunctionSpec`].
    canonical: &'a FunctionSpec,
    /// Calling convention of the enclosing function.
    fn_cconv: LlvmCallingConv,
    /// Whether the enclosing function is in `gc_leaf_fns`.
    is_leaf: bool,
    /// Lowered formal parameter [`melior::ir::Type`] slice.
    param_tys: &'a [melior::ir::Type<'c>],
    /// Optional function return [`melior::ir::Type`].
    ret_ty: Option<melior::ir::Type<'c>>,
    /// Intra-module calling-convention table.
    fn_cconvs: &'a BTreeMap<String, LlvmCallingConv>,
    /// Intra-module `GcLeaf` symbol set.
    gc_leaf_fns: &'a BTreeSet<String>,
    /// Defined SSA value map.
    vals: BuilderValMap<'c, 'r>,
    /// Hoisted entry-block stack `alloca` pointer pairs.
    stack_ptrs: BuilderStackPtrMap<'c, 'r>,
    /// Function [`GcLivenessPlan`].
    plan: &'a GcLivenessPlan,
}

/// Emits a single [`OpKind`] inside `blk_ref` during direct [`LlvmDialectBuilder`] lowering.
///
/// # Arguments
/// * `fctx` - Mutable [`BuilderFnCtx`].
/// * `blk_ref` - Current [`melior::ir::Block`].
/// * `site` - `(block_ops, op_idx)` for tail-position detection.
/// * `op` - [`OpKind`] to emit.
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if instruction emission fails.
fn emit_builder_block_op<'c, 'r>(
    fctx: &mut BuilderFnCtx<'_, 'c, 'r>,
    blk_ref: &'r melior::ir::Block<'c>,
    site: (&[OpKind], usize),
    op: &OpKind,
) -> OlangResult<()> {
    let b = fctx.b;
    let gc_mode = fctx.gc_mode;
    let plan = fctx.plan;
    match op {
        OpKind::Generic {
            op_name,
            operands,
            results,
            attrs,
        } => emit_builder_generic_op(
            fctx,
            blk_ref,
            site,
            (
                op_name.as_str(),
                operands.as_slice(),
                results.as_slice(),
                attrs.as_slice(),
            ),
        ),
        OpKind::FuncCall {
            callee,
            args,
            results,
        } => emit_builder_func_call_op(fctx, blk_ref, site, (callee.as_str(), args, results)),
        OpKind::CfBr { dest, args } => {
            let d_idx = usize::try_from(dest.raw()).unwrap_or(0);
            let d_params = fctx
                .canonical
                .blocks
                .get(d_idx)
                .map_or(&[][..], |db| db.args.as_slice());
            collect_builder_br_args(b, gc_mode, blk_ref, &fctx.vals, plan, args, d_params).and_then(
                |bargs| {
                    fctx.block_refs
                        .get(d_idx)
                        .map_or(Ok(()), |target_ref| b.br(blk_ref, target_ref, &bargs))
                },
            )
        }
        OpKind::CfCondBr {
            cond,
            true_dest,
            true_args,
            false_dest,
            false_args,
        } => emit_builder_cond_br(
            fctx,
            blk_ref,
            *cond,
            (true_dest.raw(), true_args.as_slice()),
            (false_dest.raw(), false_args.as_slice()),
        ),
        OpKind::CfSwitch {
            flag,
            default_dest,
            default_args,
            cases,
        } => emit_builder_switch(
            fctx,
            blk_ref,
            *flag,
            (default_dest.raw(), default_args.as_slice()),
            cases,
        ),
        OpKind::FuncReturn { operands } => {
            if let (Some(&r0), Some(rt)) = (operands.first(), fctx.ret_ty) {
                lookup_coerced_builder_val(b, blk_ref, &fctx.vals, r0, rt)
                    .and_then(|rv| b.return_val(blk_ref, rv))
            } else {
                b.return_void(blk_ref)
            }
        }
    }
}

/// Emits `OpKind::FuncCall` on `blk_ref` during direct [`LlvmDialectBuilder`] lowering.
///
/// # Arguments
/// * `fctx` - Mutable [`BuilderFnCtx`].
/// * `blk_ref` - Current [`melior::ir::Block`].
/// * `site` - `(block_ops, op_idx)` for tail-position detection.
/// * `call` - Tuple `(callee, args, results)`.
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if instruction emission fails.
fn emit_builder_func_call_op<'c, 'r>(
    fctx: &mut BuilderFnCtx<'_, 'c, 'r>,
    blk_ref: &'r melior::ir::Block<'c>,
    site: (&[OpKind], usize),
    call: (&str, &[SsaVal], &[SsaVal]),
) -> OlangResult<()> {
    let (callee, args, results) = call;
    let b = fctx.b;
    let gc_mode = fctx.gc_mode;
    let plan = fctx.plan;
    let call_res = results.first().copied();
    let call_rt = call_res.map(|r| builder_llvm_type(b, gc_mode, r.ty, (false, false)));
    let arg_tys: Vec<melior::ir::Type<'c>> = args
        .iter()
        .map(|&a| builder_llvm_type(b, gc_mode, a.ty, (false, false)))
        .collect();
    let callee_cc = resolve_callee_cconv(callee, fctx.fn_cconvs);
    let is_tail = check_tail_position(site.0, site.1, call_res, 0);
    let tail_kind = select_builder_tail_kind(fctx, callee, callee_cc, &arg_tys, call_rt, is_tail);
    args.iter()
        .zip(arg_tys.iter())
        .map(|(&a, &aty)| lookup_coerced_builder_val(b, blk_ref, &fctx.vals, a, aty))
        .collect::<OlangResult<Vec<_>>>()
        .and_then(|cargs| {
            b.call_direct_with_cconv(blk_ref, callee, &cargs, call_rt, tail_kind, callee_cc)
        })
        .and_then(|opt_v| {
            if let (Some(r0), Some(v)) = (results.first(), opt_v) {
                let pref =
                    builder_llvm_type(b, gc_mode, r0.ty, (false, plan.immediates.contains(&r0.id)));
                coerce_builder_val(b, blk_ref, v, pref).map(|cv| {
                    fctx.vals.insert(r0.id, cv);
                })
            } else {
                Ok(())
            }
        })
}

/// Emits `OpKind::CfCondBr` on `blk_ref` during direct [`LlvmDialectBuilder`] lowering.
///
/// # Arguments
/// * `fctx` - Shared [`BuilderFnCtx`].
/// * `blk_ref` - Current [`melior::ir::Block`].
/// * `cond` - `i1` condition [`SsaVal`].
/// * `true_edge` - `(true_dest_raw, true_args)`.
/// * `false_edge` - `(false_dest_raw, false_args)`.
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if instruction emission fails.
fn emit_builder_cond_br<'c, 'r>(
    fctx: &BuilderFnCtx<'_, 'c, 'r>,
    blk_ref: &'r melior::ir::Block<'c>,
    cond: SsaVal,
    true_edge: (u32, &[SsaVal]),
    false_edge: (u32, &[SsaVal]),
) -> OlangResult<()> {
    let b = fctx.b;
    let plan = fctx.plan;
    let t_idx = usize::try_from(true_edge.0).unwrap_or(0);
    let f_idx = usize::try_from(false_edge.0).unwrap_or(0);
    let t_params = fctx
        .canonical
        .blocks
        .get(t_idx)
        .map_or(&[][..], |db| db.args.as_slice());
    let f_params = fctx
        .canonical
        .blocks
        .get(f_idx)
        .map_or(&[][..], |db| db.args.as_slice());
    collect_builder_br_args(
        b,
        fctx.gc_mode,
        blk_ref,
        &fctx.vals,
        plan,
        true_edge.1,
        t_params,
    )
    .and_then(|targs| {
        collect_builder_br_args(
            b,
            fctx.gc_mode,
            blk_ref,
            &fctx.vals,
            plan,
            false_edge.1,
            f_params,
        )
        .and_then(|fargs| {
            fctx.block_refs
                .get(t_idx)
                .zip(fctx.block_refs.get(f_idx))
                .map_or(Ok(()), |(t_ref, f_ref)| {
                    lookup_coerced_builder_val(b, blk_ref, &fctx.vals, cond, b.i1_type()).and_then(
                        |cv| b.cond_br(blk_ref, cv, (t_ref, f_ref), (&targs, &fargs), None),
                    )
                })
        })
    })
}

/// Emits `OpKind::CfSwitch` on `blk_ref` during direct [`LlvmDialectBuilder`] lowering.
///
/// # Arguments
/// * `fctx` - Shared [`BuilderFnCtx`].
/// * `blk_ref` - Current [`melior::ir::Block`].
/// * `flag` - Integer selector [`SsaVal`].
/// * `default_edge` - `(default_dest_raw, default_args)`.
/// * `cases` - Slice of `(case_val, case_dest, case_args)` jump-table arms.
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if instruction emission fails.
fn emit_builder_switch<'c, 'r>(
    fctx: &BuilderFnCtx<'_, 'c, 'r>,
    blk_ref: &'r melior::ir::Block<'c>,
    flag: SsaVal,
    default_edge: (u32, &[SsaVal]),
    cases: &[(i64, olang_mlir::builder::BlockId, Vec<SsaVal>)],
) -> OlangResult<()> {
    let b = fctx.b;
    let plan = fctx.plan;
    let d_idx = usize::try_from(default_edge.0).unwrap_or(0);
    let d_params = fctx
        .canonical
        .blocks
        .get(d_idx)
        .map_or(&[][..], |db| db.args.as_slice());
    let d_res = collect_builder_br_args(
        b,
        fctx.gc_mode,
        blk_ref,
        &fctx.vals,
        plan,
        default_edge.1,
        d_params,
    );
    let d_args = d_res?;
    fctx.block_refs.get(d_idx).map_or(Ok(()), |d_ref| {
        let mut built_case_args: Vec<(
            i64,
            &melior::ir::Block<'c>,
            Vec<melior::ir::Value<'c, 'r>>,
        )> = Vec::with_capacity(cases.len());
        for (cv, c_dest, c_args) in cases {
            let c_idx = usize::try_from(c_dest.raw()).unwrap_or(0);
            let c_params = fctx
                .canonical
                .blocks
                .get(c_idx)
                .map_or(&[][..], |cb| cb.args.as_slice());
            let ca_res = collect_builder_br_args(
                b,
                fctx.gc_mode,
                blk_ref,
                &fctx.vals,
                plan,
                c_args,
                c_params,
            );
            let ca = ca_res?;
            let _ = fctx
                .block_refs
                .get(c_idx)
                .map(|c_ref| built_case_args.push((*cv, c_ref, ca)));
        }
        let fv = lookup_coerced_builder_val(b, blk_ref, &fctx.vals, flag, b.i64_type())?;
        let case_refs: Vec<(i64, &melior::ir::Block<'c>, &[melior::ir::Value<'c, 'r>])> =
            built_case_args
                .iter()
                .map(|(cv, c_ref, ca)| (*cv, *c_ref, ca.as_slice()))
                .collect();
        b.switch(blk_ref, fv, (d_ref, &d_args), &case_refs)
    })
}

/// Declares external callees referenced across `module` on `b` prior to defining function bodies.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `module` - Input `oml` [`MlirModuleSpec`].
/// * `defined_syms` - Intra-module defined symbol set.
/// * `fn_cconvs` - Intra-module calling-convention table.
/// * `declared_externs` - Mutable set of already-declared external symbols.
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if external declaration fails.
fn declare_builder_extern_callees<'c>(
    b: &LlvmDialectBuilder<'c>,
    gc_mode: GcRootLoweringMode,
    module: &MlirModuleSpec,
    defined_syms: &BTreeSet<String>,
    fn_cconvs: &BTreeMap<String, LlvmCallingConv>,
    declared_externs: &mut BTreeSet<String>,
) -> OlangResult<()> {
    module.functions.iter().try_for_each(|f| {
        f.blocks.iter().try_for_each(|blk| {
            blk.ops.iter().try_for_each(|op| match op {
                OpKind::FuncCall {
                    callee,
                    args,
                    results,
                } if !defined_syms.contains(callee) && declared_externs.insert(callee.clone()) => {
                    let ptys: Vec<melior::ir::Type<'c>> = args
                        .iter()
                        .map(|a| builder_llvm_type(b, gc_mode, a.ty, (false, false)))
                        .collect();
                    let rty = results
                        .first()
                        .map(|r| builder_llvm_type(b, gc_mode, r.ty, (false, false)));
                    b.declare_external_func_with_cconv(
                        callee,
                        &ptys,
                        rty,
                        GcLeafStatus::MayTriggerGc,
                        resolve_callee_cconv(callee, fn_cconvs),
                    )
                }
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    attrs,
                } if op_name == "oml.direct_call" => {
                    let callee = match find_attr(attrs, "callee") {
                        Some(MlirAttr::SymRef(s)) => s.as_str(),
                        _ => "olang_direct_callee",
                    };
                    if !defined_syms.contains(callee) && declared_externs.insert(callee.to_owned())
                    {
                        let ptys: Vec<melior::ir::Type<'c>> = operands
                            .iter()
                            .map(|a| builder_llvm_type(b, gc_mode, a.ty, (false, false)))
                            .collect();
                        let rty = results
                            .first()
                            .map(|r| builder_llvm_type(b, gc_mode, r.ty, (false, false)));
                        b.declare_external_func_with_cconv(
                            callee,
                            &ptys,
                            rty,
                            GcLeafStatus::MayTriggerGc,
                            resolve_callee_cconv(callee, fn_cconvs),
                        )
                    } else {
                        Ok(())
                    }
                }
                OpKind::FuncCall { .. }
                | OpKind::Generic { .. }
                | OpKind::CfBr { .. }
                | OpKind::CfCondBr { .. }
                | OpKind::CfSwitch { .. }
                | OpKind::FuncReturn { .. } => Ok(()),
            })
        })
    })
}

/// Signature and module-level tables forwarded into [`populate_builder_function_blocks`].
type BuilderFnSigCtx<'a, 'c> = (
    GcRootLoweringMode,
    LlvmCallingConv,
    bool,
    &'a [melior::ir::Type<'c>],
    Option<melior::ir::Type<'c>>,
    &'a BTreeMap<String, LlvmCallingConv>,
    &'a BTreeSet<String>,
);

/// Populates all basic blocks of `canonical` inside `block_refs` using [`BuilderFnCtx`].
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `canonical` - Canonicalized [`FunctionSpec`].
/// * `sig_ctx` - [`BuilderFnSigCtx`] tuple `(gc_mode, fn_cconv, is_leaf, param_tys, ret_ty, fn_cconvs, gc_leaf_fns)`.
/// * `plan` - Function [`GcLivenessPlan`].
/// * `block_refs` - Appended [`melior::ir::BlockRef`] slice.
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if instruction emission fails.
fn populate_builder_function_blocks<'c, 'r>(
    b: &LlvmDialectBuilder<'c>,
    canonical: &FunctionSpec,
    sig_ctx: BuilderFnSigCtx<'_, 'c>,
    plan: &GcLivenessPlan,
    block_refs: &'r [melior::ir::BlockRef<'c, 'r>],
) -> OlangResult<()> {
    let (gc_mode, fn_cconv, is_leaf, param_tys, ret_ty, fn_cconvs, gc_leaf_fns) = sig_ctx;
    let mut stack_ptrs: BuilderStackPtrMap<'c, 'r> = BTreeMap::new();
    let init_allocas = block_refs.first().map_or(Ok(()), |entry_ref| {
        plan.stack_blocks
            .iter()
            .try_for_each(|(&res_id, &(wo_opt, _))| {
                let words = wo_opt.map_or(257_i64, |wo| wo.max(0).saturating_add(1));
                b.const_i64(entry_ref, words)
                    .and_then(|cnt| b.alloca_array(entry_ref, b.i64_type(), cnt, 8))
                    .and_then(|base_p| {
                        b.const_i64(entry_ref, 1).and_then(|c1| {
                            b.gep_i64(entry_ref, base_p, &[c1], LlvmGepBounds::InBounds)
                                .map(|pay_p| {
                                    stack_ptrs.insert(res_id, (base_p, pay_p));
                                })
                        })
                    })
            })
    });
    init_allocas.and_then(|()| {
        let mut fctx = BuilderFnCtx {
            b,
            gc_mode,
            block_refs,
            canonical,
            fn_cconv,
            is_leaf,
            param_tys,
            ret_ty,
            fn_cconvs,
            gc_leaf_fns,
            vals: BTreeMap::new(),
            stack_ptrs,
            plan,
        };
        canonical
            .blocks
            .iter()
            .zip(block_refs.iter())
            .try_for_each(|(src_blk, blk_ref)| {
                let blk: &'r melior::ir::Block<'c> = blk_ref;
                src_blk
                    .args
                    .iter()
                    .enumerate()
                    .try_for_each(|(a_idx, &ba)| {
                        blk.argument(a_idx).ok().map_or(Ok(()), |arg_v| {
                            let raw_v: melior::ir::Value<'c, '_> = arg_v.into();
                            let pref_t = builder_llvm_type(
                                b,
                                gc_mode,
                                ba.ty,
                                (
                                    fctx.plan.stack_blocks.contains_key(&ba.id),
                                    fctx.plan.immediates.contains(&ba.id),
                                ),
                            );
                            coerce_builder_val(b, blk, raw_v, pref_t).map(|cv| {
                                fctx.vals.insert(ba.id, cv);
                            })
                        })
                    })
                    .and_then(|()| {
                        src_blk.ops.iter().enumerate().try_for_each(|(op_idx, op)| {
                            emit_builder_block_op(
                                &mut fctx,
                                blk,
                                (src_blk.ops.as_slice(), op_idx),
                                op,
                            )
                        })
                    })
            })
    })
}

/// Constructs an [`LlvmFuncConfig`] for [`emit_builder_function`] under `gc_mode`.
///
/// # Arguments
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `visibility` - Function [`SymbolVisibility`].
/// * `fn_cconv` - Function [`LlvmCallingConv`].
/// * `is_leaf` - Whether the function is proven `GcLeaf`.
///
/// # Returns
/// Configured [`LlvmFuncConfig`].
const fn build_llvm_func_config_for_mode(
    gc_mode: GcRootLoweringMode,
    visibility: SymbolVisibility,
    fn_cconv: LlvmCallingConv,
    is_leaf: bool,
) -> LlvmFuncConfig {
    let (uwtable, gc_strategy, gc_leaf) = match gc_mode {
        GcRootLoweringMode::StatepointStackmaps => (
            LlvmUwTableMode::SyncUwTable,
            LlvmFuncGcStrategy::StatepointExample,
            if is_leaf {
                GcLeafStatus::GcLeaf
            } else {
                GcLeafStatus::MayTriggerGc
            },
        ),
        GcRootLoweringMode::ShadowStackFallback | GcRootLoweringMode::WasmLinearShadowStack => (
            LlvmUwTableMode::None,
            LlvmFuncGcStrategy::None,
            GcLeafStatus::MayTriggerGc,
        ),
    };
    LlvmFuncConfig {
        linkage: match visibility {
            SymbolVisibility::Public => LlvmLinkage::External,
            SymbolVisibility::Private => LlvmLinkage::Internal,
        },
        call_conv: fn_cconv,
        uwtable,
        gc_strategy,
        gc_leaf,
        coldness: LlvmColdness::Default,
        frame_pointer: LlvmFramePointer::None,
    }
}

/// Defines or declares a single `oml` [`FunctionSpec`] on `b` under `gc_mode`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `f` - Source [`FunctionSpec`].
/// * `fn_cconvs` - Intra-module calling-convention table.
/// * `gc_leaf_fns` - Intra-module `GcLeaf` symbol set.
/// * `declared_externs` - Mutable set of already-declared external symbols.
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if function emission fails.
fn emit_builder_function<'c>(
    b: &LlvmDialectBuilder<'c>,
    gc_mode: GcRootLoweringMode,
    f: &FunctionSpec,
    fn_cconvs: &BTreeMap<String, LlvmCallingConv>,
    gc_leaf_fns: &BTreeSet<String>,
    declared_externs: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let loc = melior::ir::Location::unknown(b.context());
    let param_tys: Vec<melior::ir::Type<'c>> = f
        .arg_types
        .iter()
        .map(|&t| builder_llvm_type(b, gc_mode, t, (false, false)))
        .collect();
    let ret_ty = f
        .ret_types
        .first()
        .map(|&t| builder_llvm_type(b, gc_mode, t, (false, false)));
    let fn_cconv = resolve_callee_cconv(&f.sym_name, fn_cconvs);
    if f.blocks.is_empty() {
        return if declared_externs.insert(f.sym_name.clone()) {
            b.declare_external_func_with_cconv(
                &f.sym_name,
                &param_tys,
                ret_ty,
                GcLeafStatus::MayTriggerGc,
                fn_cconv,
            )
        } else {
            Ok(())
        };
    }
    let canonical = inline_trivial_return_branches(f);
    let plan = analyze_gc_liveness(&canonical, gc_mode, gc_leaf_fns);
    let is_leaf = gc_leaf_fns.contains(&canonical.sym_name);
    let cfg = build_llvm_func_config_for_mode(gc_mode, canonical.visibility, fn_cconv, is_leaf);
    let region = melior::ir::Region::new();
    let block_refs: Vec<melior::ir::BlockRef<'c, '_>> = canonical
        .blocks
        .iter()
        .enumerate()
        .map(|(b_idx, src_blk)| {
            let arg_pairs: Vec<(melior::ir::Type<'c>, melior::ir::Location<'c>)> = if b_idx == 0 {
                param_tys.iter().map(|&pt| (pt, loc)).collect()
            } else {
                src_blk
                    .args
                    .iter()
                    .map(|&ba| {
                        (
                            builder_llvm_type(
                                b,
                                gc_mode,
                                ba.ty,
                                (
                                    plan.stack_blocks.contains_key(&ba.id),
                                    plan.immediates.contains(&ba.id),
                                ),
                            ),
                            loc,
                        )
                    })
                    .collect()
            };
            region.append_block(melior::ir::Block::new(&arg_pairs))
        })
        .collect();

    populate_builder_function_blocks(
        b,
        &canonical,
        (
            gc_mode,
            fn_cconv,
            is_leaf,
            &param_tys,
            ret_ty,
            fn_cconvs,
            gc_leaf_fns,
        ),
        &plan,
        &block_refs,
    )
    .and_then(|()| b.define_func(&canonical.sym_name, &param_tys, ret_ty, cfg, region))
}

/// Builds a pure-builder-eligible `oml` [`MlirModuleSpec`] directly into `b` without string formatting.
///
/// # Arguments
/// * `unit_name` - Compilation unit identifier for `@olang_frametable_<unit>`.
/// * `module` - Input `oml` [`MlirModuleSpec`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `b` - Owned [`LlvmDialectBuilder`] bound to a [`PersistentMlirSession`].
///
/// # Returns
/// Verified in-memory [`melior::ir::Module`].
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] on operation construction or verification failure.
fn build_direct_llvm_module<'c>(
    unit_name: &str,
    module: &MlirModuleSpec,
    gc_mode: GcRootLoweringMode,
    b: LlvmDialectBuilder<'c>,
) -> OlangResult<melior::ir::Module<'c>> {
    let gc_leaf_fns = compute_gc_leaf_set(module);
    let sanitized = sanitize_frametable_unit(unit_name);
    let ft_sym = format!("olang_frametable_{sanitized}");
    let defined_syms: BTreeSet<String> = module
        .functions
        .iter()
        .filter(|f| !f.blocks.is_empty())
        .map(|f| f.sym_name.clone())
        .collect();
    let fn_cconvs: BTreeMap<String, LlvmCallingConv> = module
        .functions
        .iter()
        .map(|f| {
            (
                f.sym_name.clone(),
                classify_oml_fn_calling_conv(
                    &f.sym_name,
                    f.visibility,
                    OmlFnBodyPresence::from_bool(!f.blocks.is_empty()),
                ),
            )
        })
        .collect();
    let mut declared_externs: BTreeSet<String> = BTreeSet::new();

    let emit_ft = if gc_mode == GcRootLoweringMode::WasmLinearShadowStack {
        Ok(())
    } else {
        b.emit_global_i64_array(
            &ft_sym,
            &[0],
            LlvmGlobalConfig {
                linkage: LlvmLinkage::External,
                mutability: LlvmGlobalMutability::Constant,
                alignment: 8,
            },
        )
    };
    emit_ft
        .and_then(|()| {
            declare_builder_extern_callees(
                &b,
                gc_mode,
                module,
                &defined_syms,
                &fn_cconvs,
                &mut declared_externs,
            )
        })
        .and_then(|()| {
            module.functions.iter().try_for_each(|f| {
                emit_builder_function(
                    &b,
                    gc_mode,
                    f,
                    &fn_cconvs,
                    &gc_leaf_fns,
                    &mut declared_externs,
                )
            })
        })
        .and_then(|()| b.finish_verified_module())
}

/// Lowers an `oml` [`MlirModuleSpec`] into an in-memory verified `melior::ir::Module<'c>`.
///
/// Uses `builder` directly on builder-eligible units and constructs in-context verified modules
/// on general units without loading IRDL.
///
/// # Arguments
/// * `unit_name` - Compilation unit identifier used to name `@olang_frametable_<unit>`.
/// * `module` - Input `oml` [`MlirModuleSpec`].
/// * `gc_mode` - Selected [`GcRootLoweringMode`].
/// * `session` - Shared [`PersistentMlirSession`] owning the persistent MLIR 23 context.
/// * `builder` - Fresh [`LlvmDialectBuilder`] created from `session`.
///
/// # Returns
/// Verified in-memory [`melior::ir::Module`] bound to `session.context()`.
///
/// # Errors
/// Returns [`OlangError`] if MLIR `llvm` dialect construction or verification fails.
pub fn convert_oml_to_llvm_with_builder<'c>(
    unit_name: &str,
    module: &MlirModuleSpec,
    gc_mode: GcRootLoweringMode,
    session: &'c PersistentMlirSession,
    builder: LlvmDialectBuilder<'c>,
) -> OlangResult<melior::ir::Module<'c>> {
    if is_direct_llvm_builder_module(module, gc_mode) {
        return build_direct_llvm_module(unit_name, module, gc_mode, builder);
    }
    let (llvm_text, _sites) = convert_oml_to_llvm_text_with_mode(unit_name, module, gc_mode);
    parse_in_memory_llvm_text(unit_name, &llvm_text, session)
}

/// Parses and verifies pure `llvm`-dialect text directly inside `session.context()` without loading IRDL.
///
/// # Arguments
/// * `unit_name` - Diagnostic artifact label.
/// * `llvm_text` - Pure `llvm`-dialect MLIR module source.
/// * `session` - Active [`PersistentMlirSession`].
///
/// # Returns
/// Verified [`melior::ir::Module`] bound to `session.context()`.
///
/// # Errors
/// Returns [`OlangError::MlirVerification`] if parsing or verification fails.
pub fn parse_in_memory_llvm_text<'c>(
    unit_name: &str,
    llvm_text: &str,
    session: &'c PersistentMlirSession,
) -> OlangResult<melior::ir::Module<'c>> {
    melior::ir::Module::parse(session.context(), llvm_text).ok_or_else(|| {
        OlangError::MlirVerification {
            artifact: unit_name.to_owned(),
            diagnostic: String::from("in-session LLVM dialect parser or verifier rejected module"),
        }
    })
}

/// Lowers an `oml` [`MlirModuleSpec`] directly into an in-memory verified `melior::ir::Module<'c>`
/// bound to `session` without textual MLIR serialization round-trips between lowering and codegen.
///
/// # Arguments
/// * `unit_name` - Compilation unit identifier used to name `@olang_frametable_<unit>`.
/// * `module` - Input `oml` [`MlirModuleSpec`].
/// * `gc_mode` - Selected [`GcRootLoweringMode`].
/// * `session` - Shared [`PersistentMlirSession`] owning the persistent MLIR 23 context.
///
/// # Returns
/// Verified in-memory [`melior::ir::Module`] ready for direct LLVM IR translation.
///
/// # Errors
/// Returns [`OlangError`] if MLIR `llvm` dialect construction or verification fails.
pub fn convert_oml_to_llvm_in_memory<'c>(
    unit_name: &str,
    module: &MlirModuleSpec,
    gc_mode: GcRootLoweringMode,
    session: &'c PersistentMlirSession,
) -> OlangResult<melior::ir::Module<'c>> {
    session.new_llvm_builder().and_then(|builder| {
        convert_oml_to_llvm_with_builder(unit_name, module, gc_mode, session, builder)
    })
}
