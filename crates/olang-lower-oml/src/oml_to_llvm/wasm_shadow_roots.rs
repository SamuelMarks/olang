// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! WebAssembly coalesced linear-memory shadow-stack root framing, tail-loop prologues, and Asyncify checks.

use super::gc_liveness::{GcLivenessPlan, collect_op_defs, is_gc_safepoint_op};
use super::text_alloc_and_tags::check_tail_position;
use super::{FnEmitState, ModuleEmitCtx, lower_oml_type_to_llvm_str_with_mode};
use crate::hloml_passes::find_attr;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_types::compiler::GcRootLoweringMode;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Indicates whether formal parameter `%arg0` of an `oml` function is `*mut CamlDomainState`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DomainArgPresence {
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
pub(super) fn collect_pre_safepoint_initialized_roots(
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
pub(super) enum WasmPreheaderPolicy {
    /// `work_block_idx` has zero incoming loop backedges; link directly at the top of `^bb{work_block_idx}`.
    InlineAtWorkBlock,
    /// `work_block_idx` is an inner loop header; synthesize `^wasm_roots_prehdr` on the `^bb0 -> ^bb{work_block_idx}` edge.
    SynthesizeLoopPreheader,
}

/// Deferred `CamlRootsBlock` header initialization sunk to a dominating non-leaf block under `WasmLinearShadowStack`.
pub(super) struct DeferredWasmRootsLink {
    /// Dominating work-entry basic block index where `CamlRootsBlock` must be linked into `local_roots`.
    pub(super) work_block_idx: usize,
    /// Complete set of basic block indices reachable from `work_block_idx` (all strictly dominated by `work_block_idx`).
    pub(super) work_sub_blocks: BTreeSet<usize>,
    /// Whether `work_block_idx` requires a dedicated loop preheader to hoist linking outside loop backedges.
    pub(super) preheader_policy: WasmPreheaderPolicy,
    /// Deferred root-slot GEP pointers whose `0 : i64` initialization stores were sunk out of `^bb0`.
    pub(super) uninit_slot_ptrs: Vec<String>,
    /// Whether `%arg0` is `*mut CamlDomainState`.
    pub(super) domain_arg: DomainArgPresence,
    /// Entry-allocated coalesced `[CamlRootsBlock | root_slots]` `!llvm.ptr` SSA name.
    pub(super) rb_v: String,
    /// Root slot count `K >= 1`.
    pub(super) count: usize,
    /// Zero `i64` constant SSA name defined in `^entry`.
    pub(super) zero_v: String,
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
pub(super) fn block_has_zero_rooted_safepoints(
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
pub(super) fn collect_reachable_blocks(
    fn_spec: &FunctionSpec,
    start_idx: usize,
) -> BTreeSet<usize> {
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
pub(super) fn block_branches_to(fn_spec: &FunctionSpec, src_idx: usize, dst_idx: usize) -> bool {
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
pub(super) fn discover_wasm_deferred_link_block(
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
pub(super) fn resolve_wasm_domain_ptr(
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
pub(super) fn emit_deferred_wasm_roots_link(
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
pub(super) fn emit_wasm_loop_preheader_block(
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
pub(super) fn init_wasm_coalesced_shadow_frame(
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
pub(super) fn link_wasm_coalesced_roots_header(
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
pub(super) fn init_gc_frame_alloca(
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
pub(super) fn link_local_roots_frame(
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
pub(super) fn inline_trivial_return_branches(fn_spec: &FunctionSpec) -> FunctionSpec {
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
pub(super) fn compute_max_scratch_arg_words(fn_spec: &FunctionSpec) -> usize {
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
pub(super) fn function_has_self_musttail(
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
pub(super) fn emit_tail_loop_prologue_header(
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
pub(super) fn init_stack_block_allocas(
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
pub(super) fn function_has_fiber_switch(fn_spec: &FunctionSpec) -> bool {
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
pub(super) fn collect_closure_only_c_ptrs(fn_spec: &FunctionSpec) -> BTreeSet<u32> {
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
pub(super) fn init_domain_reload_alloca(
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
pub(super) fn init_scratch_arg_alloca(st: &mut FnEmitState, max_scratch_words: usize) {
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
pub(super) fn init_wasm_try_env_allocas(st: &mut FnEmitState, fn_spec: &FunctionSpec) {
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
