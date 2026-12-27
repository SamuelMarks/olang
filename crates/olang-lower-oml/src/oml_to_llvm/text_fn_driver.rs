// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Textual MLIR `llvm` per-function/per-block emission driver, debug passthroughs, and verified entrypoints.

use super::gc_liveness::{
    FrametableSiteEntry, GcLivenessPlan, analyze_gc_liveness, emit_closure_ccc_shims,
    emit_module_globals_and_externs,
};
use super::text_alloc_and_tags::{check_tail_position, emit_generic_llvm_op, format_tail_attr};
use super::text_calls_and_atomics::format_br_args;
use super::text_data_and_floats::try_emit_self_tail_loop_br;
use super::wasm_shadow_roots::{
    DomainArgPresence, WasmPreheaderPolicy, collect_closure_only_c_ptrs,
    compute_max_scratch_arg_words, emit_deferred_wasm_roots_link, emit_tail_loop_prologue_header,
    emit_wasm_loop_preheader_block, function_has_self_musttail, init_domain_reload_alloca,
    init_gc_frame_alloca, init_scratch_arg_alloca, init_stack_block_allocas,
    init_wasm_try_env_allocas, inline_trivial_return_branches,
};
use super::{
    FnEmitState, GcLeafAttr, ModuleEmitCtx, OmlFnBodyPresence, classify_oml_fn_calling_conv,
    format_call_cconv_prefix, format_func_cconv_prefix, lower_oml_type_to_llvm_str_with_mode,
    resolve_callee_cconv, sanitize_frametable_unit,
};
use crate::hloml_to_oml::fn_wasm_export_name;
use crate::oml_passes::compute_gc_leaf_set;
use olang_error::OlangResult;
use olang_mlir::DialectsRegistered;
use olang_mlir::MlirEngine;
use olang_mlir::VerifiedMlirText;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::FunctionDebugInfo;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::MlirDebugVar;
use olang_mlir::builder::MlirDebugVarKind;
use olang_mlir::builder::MlirModuleSpec;
use olang_mlir::builder::MlirOpLocation;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OmlType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_types::GcLeafStatus;
use olang_types::compiler::GcRootLoweringMode;
use olang_types::compiler::LlvmCallingConv;
use olang_types::ocaml_abi::BlockTag;
use olang_types::paths::MlirSourcePath;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::fmt::Write as _;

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
pub(super) fn new_fn_emit_state(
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
    let has_domain_arg0 = if fn_spec.arg_types.first() == Some(&MlirType::Oml(OmlType::DomainState))
    {
        DomainArgPresence::Present
    } else {
        DomainArgPresence::Absent
    };
    FnEmitState {
        fn_sym: fn_spec.sym_name.clone(),
        fn_cconv,
        gc_mode,
        fn_index,
        fn_ret_ty: ret_ty,
        fn_param_tys: param_tys,
        has_domain_arg0,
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
pub(super) fn format_mlir_bare_loc(loc: &MlirOpLocation) -> String {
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
pub(super) fn format_mlir_trailing_loc(loc: &MlirOpLocation) -> String {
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
pub(super) fn resolve_oml_op_location<'a>(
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
pub(super) fn index_emitted_non_const_defs(
    body_lines: &[String],
) -> BTreeMap<String, (usize, usize)> {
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
pub(super) fn resolve_debug_var_binding(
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
pub(super) fn encode_debug_variables_passthrough(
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
pub(super) fn escape_mlir_str_literal(raw: &str) -> String {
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
pub(super) fn format_llvm_func_gc_attr_with_debug(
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
pub(super) fn format_llvm_func_gc_attr(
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
pub(super) fn emit_llvm_function(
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
pub(super) fn init_function_entry_allocas_and_params<'a>(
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
pub(super) fn finalize_llvm_function_debug_and_footer(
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
pub(super) fn emit_llvm_function_blocks(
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
pub(super) fn emit_non_entry_block_header(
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
pub(super) fn emit_func_call_block_op(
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
    let prev_elig = (is_tail == AttrFlag::Disabled && !callee_is_leaf)
        .then(|| st.enter_non_tail_fiber_elig(mctx));
    if let (Some(res), Some(rt)) = (call_res, call_ret_ty) {
        let out = st.fresh_val();
        st.lines.push(format!(
            "    {out} = llvm.call{cc_s}{tail_s} @{callee}({}) : ({}) -> {rt}",
            arg_names.join(", "),
            arg_tys.join(", ")
        ));
        if let Some(ref saved_elig) = prev_elig {
            st.exit_non_tail_fiber_elig(mctx, saved_elig);
        }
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
        if let Some(ref saved_elig) = prev_elig {
            st.exit_non_tail_fiber_elig(mctx, saved_elig);
        }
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
pub(super) fn emit_llvm_block_op(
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
pub(super) fn format_wasm_preheader_or_bb_label(st: &FnEmitState, dest_raw: u32) -> String {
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
pub(super) fn emit_llvm_cf_switch_op(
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
