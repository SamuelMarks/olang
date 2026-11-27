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

use olang_error::OlangResult;
use olang_mlir::{
    DialectsRegistered, MlirEngine, VerifiedMlirText,
    builder::{
        AttrFlag, BuiltinScalarType, FunctionSpec, MlirAttr, MlirModuleSpec, MlirType, OmlType,
        OpKind, SsaVal, SymbolVisibility,
    },
};
use olang_types::{ocaml_abi::BlockTag, paths::MlirSourcePath};

use crate::{hloml_passes::find_attr, oml_passes::collect_provable_immediates};

/// Word offset `0` (`0` bytes) of `young_ptr` inside `#[repr(C)] CamlDomainState`.
pub const DOMAIN_YOUNG_PTR_WORD: i64 = 0;

/// Word offset `1` (`8` bytes) of `young_limit` inside `#[repr(C)] CamlDomainState`.
pub const DOMAIN_YOUNG_LIMIT_WORD: i64 = 1;

/// Word offset `6` (`48` bytes) of `exn_handler` inside `#[repr(C)] CamlDomainState`.
pub const DOMAIN_EXN_HANDLER_WORD: i64 = 6;

/// Maps an `oml` or builtin [`MlirType`] to its MLIR `llvm` dialect type string (`i64`, `!llvm.ptr`, etc.).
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

/// Exact GC frametable descriptor entry recorded at a safepoint, GC slow-path, `c_call_gc`, or fiber switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrametableSiteEntry {
    /// 0-based function index within the lowered compilation unit.
    pub fn_index: u32,
    /// 0-based safepoint/call site index within `fn_index`.
    pub site_index: u32,
    /// Total GC stack root slots allocated in `fn_index`'s frame.
    pub num_frame_slots: u32,
    /// Bitmask where bit `k` is `1` iff frame slot `k` holds a live GC-traced `!oml.value` at this site.
    pub live_root_bitmap: u64,
}

/// Checks whether an `oml` / `func` operation is a GC safepoint, allocating slow-path, `c_call_gc`, or fiber switch.
///
/// # Arguments
/// * `op` - Candidate [`OpKind`].
///
/// # Returns
/// `true` if `op` may inspect stack roots via the garbage collector or switch continuation stacks.
fn is_gc_safepoint_op(op: &OpKind) -> bool {
    match op {
        OpKind::FuncCall { .. } => true,
        OpKind::Generic { op_name, .. } => matches!(
            op_name.as_str(),
            "oml.poll_safepoint"
                | "oml.alloc_small"
                | "oml.alloc_shr"
                | "oml.alloc_double_array"
                | "oml.box_float"
                | "oml.alloc_closure"
                | "oml.alloc_fiber"
                | "oml.apply_closure"
                | "oml.direct_call"
                | "oml.c_call_gc"
                | "oml.runstack"
                | "oml.perform_switch"
                | "oml.resume_fiber"
                | "oml.discontinue_fiber"
                | "oml.reperform_unhandled"
        ),
        OpKind::CfBr { .. } | OpKind::CfCondBr { .. } | OpKind::FuncReturn { .. } => false,
    }
}

/// Appends candidate GC-traced `!oml.value` operand IDs read by `op` into `out`.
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
        OpKind::Generic { operands, .. } | OpKind::FuncReturn { operands } => {
            for &v in operands {
                record(v);
            }
        }
        OpKind::FuncCall { args, .. } | OpKind::CfBr { args, .. } => {
            for &v in args {
                record(v);
            }
        }
        OpKind::CfCondBr {
            cond,
            true_args,
            false_args,
            ..
        } => {
            record(*cond);
            for &v in true_args {
                record(v);
            }
            for &v in false_args {
                record(v);
            }
        }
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
        OpKind::CfBr { .. } | OpKind::CfCondBr { .. } | OpKind::FuncReturn { .. } => {}
    }
}

/// Per-function backward-dataflow GC root liveness analysis result.
struct GcLivenessPlan {
    /// Assigned 0-based `%gc_frame` slot (`0..64`) for each safepoint-crossing `!oml.value` SSA ID.
    root_slots: BTreeMap<u32, u32>,
    /// Live `!oml.value` SSA IDs at entry of each basic block (`block_idx -> set`).
    live_in: Vec<BTreeSet<u32>>,
    /// Exact live `!oml.value` root IDs across `(block_idx, op_idx)` safepoint sites.
    live_across_op: BTreeMap<(usize, usize), BTreeSet<u32>>,
}

/// Block-level `(use_sets, def_sets, cfg_successors)` extracted prior to backward liveness iteration.
type BlockUseDefSucc = (Vec<BTreeSet<u32>>, Vec<BTreeSet<u32>>, Vec<Vec<usize>>);

/// Extracts per-block upward-exposed uses, definitions, and CFG successor indices for `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - `oml` [`FunctionSpec`].
/// * `immediates` - Provably `LSB == 1` immediate SSA IDs.
///
/// # Returns
/// [`BlockUseDefSucc`] tuple.
fn compute_block_use_def(fn_spec: &FunctionSpec, immediates: &BTreeSet<u32>) -> BlockUseDefSucc {
    let num_blocks = fn_spec.blocks.len();
    let mut block_use = vec![BTreeSet::new(); num_blocks];
    let mut block_def = vec![BTreeSet::new(); num_blocks];
    let mut succs = vec![Vec::new(); num_blocks];

    for (b_idx, blk) in fn_spec.blocks.iter().enumerate() {
        let mut defs = BTreeSet::new();
        for a in &blk.args {
            defs.insert(a.id);
        }
        let mut uses = BTreeSet::new();
        for op in &blk.ops {
            let mut op_uses = BTreeSet::new();
            collect_op_traced_uses(op, immediates, &mut op_uses);
            for u in op_uses {
                if !defs.contains(&u) {
                    uses.insert(u);
                }
            }
            collect_op_defs(op, &mut defs);
            match op {
                OpKind::CfBr { dest, .. } => {
                    if let Ok(d) = usize::try_from(dest.raw())
                        && let Some(s_vec) = succs.get_mut(b_idx)
                    {
                        s_vec.push(d);
                    }
                }
                OpKind::CfCondBr {
                    true_dest,
                    false_dest,
                    ..
                } => {
                    if let Some(s_vec) = succs.get_mut(b_idx) {
                        if let Ok(td) = usize::try_from(true_dest.raw()) {
                            s_vec.push(td);
                        }
                        if let Ok(fd) = usize::try_from(false_dest.raw()) {
                            s_vec.push(fd);
                        }
                    }
                }
                OpKind::Generic { .. } | OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
            }
        }
        if let Some(u_slot) = block_use.get_mut(b_idx) {
            *u_slot = uses;
        }
        if let Some(d_slot) = block_def.get_mut(b_idx) {
            *d_slot = defs;
        }
    }
    (block_use, block_def, succs)
}

/// Computes exact backward-dataflow liveness of GC-traced `!oml.value` roots across all safepoints in `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - `oml` [`FunctionSpec`] to analyze.
///
/// # Returns
/// [`GcLivenessPlan`] with root slot assignments and per-safepoint live sets.
fn analyze_gc_liveness(fn_spec: &FunctionSpec) -> GcLivenessPlan {
    let immediates = collect_provable_immediates(fn_spec);
    let num_blocks = fn_spec.blocks.len();
    let (block_use, block_def, succs) = compute_block_use_def(fn_spec, &immediates);

    let mut live_in = vec![BTreeSet::new(); num_blocks];
    let mut live_out = vec![BTreeSet::new(); num_blocks];
    loop {
        let mut changed = false;
        for b_idx in (0..num_blocks).rev() {
            let mut new_out = BTreeSet::new();
            if let Some(s_list) = succs.get(b_idx) {
                for &s_idx in s_list {
                    if let Some(s_in) = live_in.get(s_idx) {
                        new_out.extend(s_in.iter().copied());
                    }
                }
            }
            let mut new_in = block_use.get(b_idx).cloned().unwrap_or_default();
            let defs = block_def.get(b_idx);
            for v in &new_out {
                if defs.is_none_or(|d| !d.contains(v)) {
                    new_in.insert(*v);
                }
            }
            if live_out.get(b_idx) != Some(&new_out) || live_in.get(b_idx) != Some(&new_in) {
                if let Some(lo) = live_out.get_mut(b_idx) {
                    *lo = new_out;
                }
                if let Some(li) = live_in.get_mut(b_idx) {
                    *li = new_in;
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut live_across_op: BTreeMap<(usize, usize), BTreeSet<u32>> = BTreeMap::new();
    let mut all_spilled_ids: BTreeSet<u32> = BTreeSet::new();

    for (b_idx, blk) in fn_spec.blocks.iter().enumerate() {
        let mut cur_live = live_out.get(b_idx).cloned().unwrap_or_default();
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
                    if v.ty == MlirType::Oml(OmlType::Value) && !immediates.contains(&v.id) {
                        pending_anchor.insert(v.id);
                    }
                }
            }

            if is_gc_safepoint_op(op) {
                let mut site_roots = cur_live.clone();
                site_roots.extend(pending_anchor.iter().copied());
                pending_anchor.clear();
                for &rid in &site_roots {
                    all_spilled_ids.insert(rid);
                }
                live_across_op.insert((b_idx, op_idx), site_roots);
            }

            collect_op_traced_uses(op, &immediates, &mut cur_live);
        }
    }

    let mut root_slots = BTreeMap::new();
    for (slot_idx, ssa_id) in all_spilled_ids.into_iter().take(64).enumerate() {
        root_slots.insert(ssa_id, u32::try_from(slot_idx).unwrap_or(0));
    }

    GcLivenessPlan {
        root_slots,
        live_in,
        live_across_op,
    }
}

/// Signature of an external runtime or C helper declared via `llvm.func @name(...)`.
struct ExternFnSig {
    /// Parameter LLVM type strings.
    params: Vec<&'static str>,
    /// Optional return LLVM type string (`None` for `void`).
    ret: Option<&'static str>,
}

/// Module-wide accumulator for external `llvm.mlir.global`, `llvm.func`, and frametable entries.
struct ModuleEmitCtx {
    /// Functions defined or pre-declared in the input `MlirModuleSpec` (`sym -> (param_tys, ret_ty)`).
    module_fns: BTreeMap<String, (Vec<&'static str>, Option<&'static str>)>,
    /// Referenced external runtime/FFI functions (`sym -> ExternFnSig`).
    extern_fns: BTreeMap<String, ExternFnSig>,
    /// Referenced external constant block globals (`@sym` not in `module_fns`).
    extern_globals: BTreeSet<String>,
    /// Collected GC frametable descriptor entries across all functions in the unit.
    frametable_sites: Vec<FrametableSiteEntry>,
}

impl ModuleEmitCtx {
    /// Registers an external runtime helper if not already defined in `module_fns`.
    ///
    /// # Arguments
    /// * `sym` - Runtime symbol name.
    /// * `params` - Parameter LLVM dialect type slice.
    /// * `ret` - Optional return LLVM dialect type.
    fn require_rt_fn(&mut self, sym: &str, params: &[&'static str], ret: Option<&'static str>) {
        if !self.module_fns.contains_key(sym) {
            self.extern_fns
                .entry(sym.to_owned())
                .or_insert_with(|| ExternFnSig {
                    params: params.to_vec(),
                    ret,
                });
        }
    }
}

/// Per-function textual `llvm` dialect emitter state.
struct FnEmitState {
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
    /// Mapping from `oml` `SsaVal.id` to current active textual `%name` in the current block.
    ssa_names: BTreeMap<u32, String>,
    /// Known static `(sym_name)` origin of `!oml.c_ptr` values (`ssa_id -> sym_name`).
    known_c_syms: BTreeMap<u32, String>,
    /// Known static `i64` constants (`ssa_id -> i64`).
    const_i64: BTreeMap<u32, i64>,
    /// Known static `(wosize, tag)` headers (`hdr_ssa_id -> (wosize, tag)`).
    static_headers: BTreeMap<u32, (i64, i64)>,
    /// Optional `%gc_frame` `!llvm.ptr` stack slot array base pointer.
    gc_frame_ptr: Option<String>,
    /// Active `push_exn_trap` depth (`> 0` disables tail-call marking while trap frame is live).
    active_trap_depth: u32,
    /// Accumulated emitted lines for the current function body.
    lines: Vec<String>,
}

impl FnEmitState {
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

    /// Resolves `val` to its current `%name` in the active block, materializing a zero fallback if absent.
    ///
    /// # Arguments
    /// * `val` - Source [`SsaVal`].
    ///
    /// # Returns
    /// Textual `%name` string.
    fn use_val(&mut self, val: SsaVal) -> String {
        if let Some(existing) = self.ssa_names.get(&val.id) {
            return existing.clone();
        }
        let ty = lower_oml_type_to_llvm_str(val.ty);
        let tmp = self.fresh_val();
        let line = if ty == "!llvm.ptr" {
            format!("    {tmp} = llvm.mlir.zero : !llvm.ptr")
        } else if ty == "f64" {
            format!("    {tmp} = llvm.mlir.constant(0.000000e+00 : f64) : f64")
        } else if ty == "i1" {
            format!("    {tmp} = llvm.mlir.constant(false) : i1")
        } else {
            format!("    {tmp} = llvm.mlir.constant(0 : {ty}) : {ty}")
        };
        self.lines.push(line);
        tmp
    }

    /// Binds `ssa_id` to `name`, and if `ssa_id` has an assigned `%gc_frame` root slot, spills `name` immediately.
    ///
    /// # Arguments
    /// * `ssa_id` - Defined `oml` SSA ID.
    /// * `name` - Textual `%name` of the `i64` definition.
    /// * `plan` - Function [`GcLivenessPlan`].
    fn define_and_spill_if_rooted(&mut self, ssa_id: u32, name: String, plan: &GcLivenessPlan) {
        if let (Some(frame_ptr), Some(&slot)) = (&self.gc_frame_ptr, plan.root_slots.get(&ssa_id)) {
            let fp = frame_ptr.clone();
            let slot_c = self.fresh_val();
            let slot_ptr = self.fresh_val();
            self.lines.push(format!(
                "    {slot_c} = llvm.mlir.constant({slot} : i64) : i64"
            ));
            self.lines.push(format!(
                "    {slot_ptr} = llvm.getelementptr {fp}[{slot_c}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
            ));
            self.lines.push(format!(
                "    llvm.store {name}, {slot_ptr} : i64, !llvm.ptr"
            ));
        }
        self.ssa_names.insert(ssa_id, name);
    }

    /// Records a frametable entry for `(b_idx, op_idx)` and spills active roots prior to a GC/safepoint call.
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
        let mut bitmap: u64 = 0;
        if let Some(live_ids) = plan.live_across_op.get(&site_key) {
            for ssa_id in live_ids {
                if let Some(&slot) = plan.root_slots.get(ssa_id)
                    && slot < 64
                {
                    bitmap |= 1_u64 << slot;
                    if let (Some(fp_ref), Some(cur_v)) = (
                        self.gc_frame_ptr.clone(),
                        self.ssa_names.get(ssa_id).cloned(),
                    ) {
                        let sc = self.fresh_val();
                        let sp = self.fresh_val();
                        self.lines
                            .push(format!("    {sc} = llvm.mlir.constant({slot} : i64) : i64"));
                        self.lines.push(format!(
                            "    {sp} = llvm.getelementptr {fp_ref}[{sc}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
                        ));
                        self.lines
                            .push(format!("    llvm.store {cur_v}, {sp} : i64, !llvm.ptr"));
                    }
                }
            }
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

    /// Reloads all GC roots live across `site_key` from `%gc_frame` after a safepoint/call returns.
    ///
    /// # Arguments
    /// * `plan` - Function [`GcLivenessPlan`].
    /// * `site_key` - `(block_idx, op_idx)` key.
    fn post_safepoint(&mut self, plan: &GcLivenessPlan, site_key: (usize, usize)) {
        let Some(fp) = self.gc_frame_ptr.clone() else {
            return;
        };
        let Some(live_ids) = plan.live_across_op.get(&site_key) else {
            return;
        };
        for &ssa_id in live_ids {
            if let Some(&slot) = plan.root_slots.get(&ssa_id) {
                let sc = self.fresh_val();
                let sp = self.fresh_val();
                let reloaded = self.fresh_val();
                self.lines
                    .push(format!("    {sc} = llvm.mlir.constant({slot} : i64) : i64"));
                self.lines.push(format!(
                    "    {sp} = llvm.getelementptr {fp}[{sc}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
                ));
                self.lines.push(format!(
                    "    {reloaded} = llvm.load {sp} : !llvm.ptr -> i64"
                ));
                self.ssa_names.insert(ssa_id, reloaded);
            }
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
    let Some(next_op) = ops.get(op_idx.saturating_add(1)) else {
        return AttrFlag::Disabled;
    };
    match (call_res, next_op) {
        (Some(r), OpKind::FuncReturn { operands })
            if operands.len() == 1 && operands.first().is_some_and(|o| o.id == r.id) =>
        {
            AttrFlag::Enabled
        }
        (None, OpKind::FuncReturn { operands }) if operands.is_empty() => AttrFlag::Enabled,
        _ => AttrFlag::Disabled,
    }
}

/// Formats the ` {tail_kind = #llvm.tail_kind<...>}` attribute suffix for a `llvm.call` instruction.
///
/// Selects `musttail` when `is_tail == AttrFlag::Enabled` and caller/callee parameter & return types
/// match identically (guaranteeing `O(1)` stack mutual tail recursion), or `tail` otherwise.
///
/// # Arguments
/// * `st` - Enclosing [`FnEmitState`].
/// * `arg_tys` - Call argument LLVM type strings.
/// * `ret_ty` - Call return LLVM type string (`None` for void).
/// * `is_tail` - Whether the call is in tail position.
///
/// # Returns
/// Tail-kind attribute suffix string (empty for non-tail calls).
fn format_tail_attr(
    st: &FnEmitState,
    arg_tys: &[&str],
    ret_ty: Option<&str>,
    is_tail: AttrFlag,
) -> &'static str {
    if is_tail == AttrFlag::Disabled {
        return "";
    }
    if st.fn_param_tys.as_slice() == arg_tys && st.fn_ret_ty == ret_ty {
        " {tail_kind = #llvm.tail_kind<musttail>}"
    } else {
        " {tail_kind = #llvm.tail_kind<tail>}"
    }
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

    let yp = st.fresh_val();
    let c1 = st.fresh_val();
    let lim_gep = st.fresh_val();
    let ylim = st.fresh_val();
    let cand = st.fresh_val();
    let fits = st.fresh_val();
    let slow_lbl = st.fresh_block();
    let fast_lbl = st.fresh_block();
    let fast_yp = st.fresh_val();

    st.lines
        .push(format!("    {yp} = llvm.load {ds_name} : !llvm.ptr -> i64"));
    st.lines.push(format!(
        "    {c1} = llvm.mlir.constant({DOMAIN_YOUNG_LIMIT_WORD} : i64) : i64"
    ));
    st.lines.push(format!(
        "    {lim_gep} = llvm.getelementptr {ds_name}[{c1}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines.push(format!(
        "    {ylim} = llvm.load {lim_gep} : !llvm.ptr -> i64"
    ));
    st.lines.push(format!(
        "    {cand} = llvm.sub {yp}, {byte_size_name} : i64"
    ));
    st.lines.push(format!(
        r#"    {fits} = llvm.icmp "uge" {cand}, {ylim} : i64"#
    ));
    st.lines.push(format!(
        "    llvm.cond_br {fits}, {fast_lbl}({cand} : i64), {slow_lbl}"
    ));

    // Cold minor-GC slow-path:
    st.lines.push(format!("  {slow_lbl}:"));
    st.pre_safepoint(mctx, plan, site_key);
    st.lines.push(format!(
        "    llvm.call @olang_rt_call_gc({ds_name}, {byte_size_name}) : (!llvm.ptr, i64) -> ()"
    ));
    let retry_yp = st.fresh_val();
    let retry_cand = st.fresh_val();
    st.lines.push(format!(
        "    {retry_yp} = llvm.load {ds_name} : !llvm.ptr -> i64"
    ));
    st.lines.push(format!(
        "    {retry_cand} = llvm.sub {retry_yp}, {byte_size_name} : i64"
    ));
    st.lines
        .push(format!("    llvm.br {fast_lbl}({retry_cand} : i64)"));

    // Fast-path merge: commit `young_ptr`, store header at `[fast_yp]`, reload GC roots if needed, return `fast_yp + 8`.
    st.lines.push(format!("  {fast_lbl}({fast_yp}: i64):"));
    st.lines.push(format!(
        "    llvm.store {fast_yp}, {ds_name} : i64, !llvm.ptr"
    ));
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
    blk_val
}

/// Borrowed view `(op_name, operands, results, attrs)` of a generic operation being lowered.
type GenericOpView<'a> = (
    &'a str,
    &'a [SsaVal],
    &'a [SsaVal],
    &'a [(String, MlirAttr)],
);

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

    match op_name {
        "arith.constant" => emit_arith_const_llvm(st, results, attrs),
        "builtin.unrealized_conversion_cast" => {
            emit_conversion_cast_llvm(mctx, st, plan, operands, results, attrs);
        }
        "oml.tag_int" => {
            if let (Some(&src), Some(&res)) = (operands.first(), results.first()) {
                let sv = st.use_val(src);
                let src_ty = lower_oml_type_to_llvm_str(src.ty);
                let wide = if src_ty == "i64" {
                    sv
                } else {
                    let ext = st.fresh_val();
                    st.lines
                        .push(format!("    {ext} = llvm.zext {sv} : {src_ty} to i64"));
                    ext
                };
                let c1 = st.fresh_val();
                let shl = st.fresh_val();
                let tagged = st.fresh_val();
                st.lines
                    .push(format!("    {c1} = llvm.mlir.constant(1 : i64) : i64"));
                st.lines
                    .push(format!("    {shl} = llvm.shl {wide}, {c1} : i64"));
                st.lines
                    .push(format!("    {tagged} = llvm.or {shl}, {c1} : i64"));
                st.define_and_spill_if_rooted(res.id, tagged, plan);
            }
        }
        "oml.untag_int" => {
            if let (Some(&src), Some(&res)) = (operands.first(), results.first()) {
                let sv = st.use_val(src);
                let c1 = st.fresh_val();
                let ashr = st.fresh_val();
                st.lines
                    .push(format!("    {c1} = llvm.mlir.constant(1 : i64) : i64"));
                st.lines
                    .push(format!("    {ashr} = llvm.ashr {sv}, {c1} : i64"));
                let dst_ty = lower_oml_type_to_llvm_str(res.ty);
                let out_v = if dst_ty == "i64" {
                    ashr
                } else {
                    let tr = st.fresh_val();
                    st.lines
                        .push(format!("    {tr} = llvm.trunc {ashr} : i64 to {dst_ty}"));
                    tr
                };
                st.ssa_names.insert(res.id, out_v);
            }
        }
        "oml.is_immediate" | "oml.is_block" => {
            if let (Some(&src), Some(&res)) = (operands.first(), results.first()) {
                let sv = st.use_val(src);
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
                let dst_ty = lower_oml_type_to_llvm_str(res.ty);
                let out_v = if dst_ty == "i1" {
                    cmp
                } else {
                    let ext = st.fresh_val();
                    st.lines
                        .push(format!("    {ext} = llvm.zext {cmp} : i1 to {dst_ty}"));
                    ext
                };
                st.ssa_names.insert(res.id, out_v);
            }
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
    let Some(&res) = results.first() else { return };
    let tmp = st.fresh_val();
    match find_attr(attrs, "value") {
        Some(MlirAttr::Flag(AttrFlag::Enabled)) => {
            st.lines
                .push(format!("    {tmp} = llvm.mlir.constant(true) : i1"));
        }
        Some(MlirAttr::Flag(AttrFlag::Disabled)) => {
            st.lines
                .push(format!("    {tmp} = llvm.mlir.constant(false) : i1"));
        }
        Some(MlirAttr::I8(v)) => {
            st.lines
                .push(format!("    {tmp} = llvm.mlir.constant({v} : i8) : i8"));
        }
        Some(MlirAttr::I32(v)) => {
            st.lines
                .push(format!("    {tmp} = llvm.mlir.constant({v} : i32) : i32"));
        }
        Some(MlirAttr::I64(v)) => {
            st.const_i64.insert(res.id, *v);
            st.lines
                .push(format!("    {tmp} = llvm.mlir.constant({v} : i64) : i64"));
        }
        Some(MlirAttr::F64Bits(bits)) => {
            st.lines.push(format!(
                "    {tmp} = llvm.mlir.constant(0x{bits:016X} : f64) : f64"
            ));
        }
        _ => {
            st.lines
                .push(format!("    {tmp} = llvm.mlir.constant(0 : i64) : i64"));
        }
    }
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
    let (Some(&src), Some(&res)) = (operands.first(), results.first()) else {
        return;
    };
    if let Some(MlirAttr::Str(sym)) = find_attr(attrs, "sym_name") {
        st.known_c_syms.insert(res.id, sym.clone());
        let ptr_v = st.fresh_val();
        if !mctx.module_fns.contains_key(sym) && !mctx.extern_fns.contains_key(sym) {
            mctx.extern_globals.insert(sym.clone());
        }
        st.lines.push(format!(
            "    {ptr_v} = llvm.mlir.addressof @{sym} : !llvm.ptr"
        ));
        if lower_oml_type_to_llvm_str(res.ty) == "!llvm.ptr" {
            st.ssa_names.insert(res.id, ptr_v);
        } else {
            let iv = st.fresh_val();
            st.lines.push(format!(
                "    {iv} = llvm.ptrtoint {ptr_v} : !llvm.ptr to i64"
            ));
            st.define_and_spill_if_rooted(res.id, iv, plan);
        }
        return;
    }
    let sv = st.use_val(src);
    let src_ty = lower_oml_type_to_llvm_str(src.ty);
    let dst_ty = lower_oml_type_to_llvm_str(res.ty);
    let out_v = if src_ty == dst_ty {
        sv
    } else if src_ty == "i64" && dst_ty == "!llvm.ptr" {
        let p = st.fresh_val();
        st.lines
            .push(format!("    {p} = llvm.inttoptr {sv} : i64 to !llvm.ptr"));
        p
    } else if src_ty == "!llvm.ptr" && dst_ty == "i64" {
        let i = st.fresh_val();
        st.lines
            .push(format!("    {i} = llvm.ptrtoint {sv} : !llvm.ptr to i64"));
        i
    } else {
        let b = st.fresh_val();
        st.lines.push(format!(
            "    {b} = llvm.bitcast {sv} : {src_ty} to {dst_ty}"
        ));
        b
    };
    st.define_and_spill_if_rooted(res.id, out_v, plan);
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
    let (op_name, operands, results, attrs) = op;
    match op_name {
        "oml.make_header" | "oml.header_tag" | "oml.header_wosize" => {
            emit_header_llvm_op(st, op_name, operands, results);
        }
        "oml.alloc_small" => {
            emit_alloc_small_llvm(mctx, st, plan, site_key, operands, results, attrs);
        }
        "oml.box_float" => {
            if let (Some(&ds_s), Some(&f_s), Some(&res)) =
                (operands.first(), operands.get(1), results.first())
            {
                let ds_v = st.use_val(ds_s);
                let fv = st.use_val(f_s);
                let dbl_hdr_word = (1_i64 << 10) | i64::from(BlockTag::Double.to_byte());
                let bsz = st.fresh_val();
                let fhdr = st.fresh_val();
                st.lines
                    .push(format!("    {bsz} = llvm.mlir.constant(16 : i64) : i64"));
                st.lines.push(format!(
                    "    {fhdr} = llvm.mlir.constant({dbl_hdr_word} : i64) : i64"
                ));
                let blk_v = emit_inline_bump_alloc(mctx, st, plan, site_key, &ds_v, &bsz, &fhdr);
                let fptr = st.fresh_val();
                st.lines.push(format!(
                    "    {fptr} = llvm.inttoptr {blk_v} : i64 to !llvm.ptr"
                ));
                st.lines
                    .push(format!("    llvm.store {fv}, {fptr} : f64, !llvm.ptr"));
                st.define_and_spill_if_rooted(res.id, blk_v, plan);
            }
        }
        "oml.unbox_float" => {
            if let (Some(&b_s), Some(&res)) = (operands.first(), results.first()) {
                let bv = st.use_val(b_s);
                let fptr = st.fresh_val();
                let fv = st.fresh_val();
                st.lines.push(format!(
                    "    {fptr} = llvm.inttoptr {bv} : i64 to !llvm.ptr"
                ));
                st.lines
                    .push(format!("    {fv} = llvm.load {fptr} : !llvm.ptr -> f64"));
                st.ssa_names.insert(res.id, fv);
            }
        }
        "oml.load_field" => {
            if let (Some(&b_s), Some(&i_s), Some(&res)) =
                (operands.first(), operands.get(1), results.first())
            {
                let fptr = emit_field_gep(st, b_s, i_s);
                let loaded = st.fresh_val();
                st.lines.push(format!(
                    "    {loaded} = llvm.load {fptr} : !llvm.ptr -> i64"
                ));
                st.define_and_spill_if_rooted(res.id, loaded, plan);
            }
        }
        "oml.store_init" => {
            if let (Some(&b_s), Some(&i_s), Some(&v_s)) =
                (operands.first(), operands.get(1), operands.get(2))
            {
                let fptr = emit_field_gep(st, b_s, i_s);
                let vv = st.use_val(v_s);
                st.lines
                    .push(format!("    llvm.store {vv}, {fptr} : i64, !llvm.ptr"));
            }
        }
        "oml.caml_modify" => {
            if let (Some(&b_s), Some(&i_s), Some(&v_s)) =
                (operands.get(1), operands.get(2), operands.get(3))
            {
                mctx.require_rt_fn("caml_modify", &["!llvm.ptr", "i64"], None);
                let fptr = emit_field_gep(st, b_s, i_s);
                let vv = st.use_val(v_s);
                st.lines.push(format!(
                    "    llvm.call @caml_modify({fptr}, {vv}) : (!llvm.ptr, i64) -> ()"
                ));
            }
        }
        "oml.poll_safepoint" => {
            emit_poll_safepoint_llvm(mctx, st, plan, site_key, operands);
        }
        _ => emit_runtime_and_atomic_llvm_op(mctx, st, plan, site_key, block_ops, op),
    }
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
    let Some(&ds_s) = operands.first() else {
        return;
    };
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
    st.lines
        .push(format!("    llvm.cond_br {ok}, {cont_b}, {slow_b}"));

    st.lines.push(format!("  {slow_b}:"));
    st.pre_safepoint(mctx, plan, site_key);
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
        if let (Some(&wo_s), Some(&tag_s), Some(&res)) =
            (operands.first(), operands.get(1), results.first())
        {
            if let (Some(&wo_k), Some(&tag_k)) =
                (st.const_i64.get(&wo_s.id), st.const_i64.get(&tag_s.id))
            {
                st.static_headers.insert(res.id, (wo_k, tag_k));
            }
            let wo_v = st.use_val(wo_s);
            let tag_v = st.use_val(tag_s);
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
            st.ssa_names.insert(res.id, hdr);
        }
        return;
    }
    let (Some(&blk_s), Some(&res)) = (operands.first(), results.first()) else {
        return;
    };
    let bv = st.use_val(blk_s);
    let c8 = st.fresh_val();
    let haddr = st.fresh_val();
    let hptr = st.fresh_val();
    let hword = st.fresh_val();
    st.lines
        .push(format!("    {c8} = llvm.mlir.constant(8 : i64) : i64"));
    st.lines
        .push(format!("    {haddr} = llvm.sub {bv}, {c8} : i64"));
    st.lines.push(format!(
        "    {hptr} = llvm.inttoptr {haddr} : i64 to !llvm.ptr"
    ));
    st.lines
        .push(format!("    {hword} = llvm.load {hptr} : !llvm.ptr -> i64"));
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
    let dst_ty = lower_oml_type_to_llvm_str(res.ty);
    let out_v = if dst_ty == "i64" {
        extracted
    } else {
        let tr = st.fresh_val();
        st.lines.push(format!(
            "    {tr} = llvm.trunc {extracted} : i64 to {dst_ty}"
        ));
        tr
    };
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
    let (Some(&ds_s), Some(&hdr_s), Some(&res)) =
        (operands.first(), operands.get(1), results.first())
    else {
        return;
    };
    let ds_v = st.use_val(ds_s);
    let hdr_v = st.use_val(hdr_s);
    let (byte_sz_v, first_hdr_v) = if let Some(MlirAttr::DenseI64Array(pairs)) =
        find_attr(attrs, "coalesced_headers")
        && let (Some(&w0), Some(&t0)) = (pairs.first(), pairs.get(1))
    {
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
    st.define_and_spill_if_rooted(res.id, blk_v, plan);
}

/// Computes `llvm.inttoptr` + `llvm.getelementptr` for 64-bit word field `idx_s` of block `blk_s`.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `blk_s` - `!oml.value` block [`SsaVal`].
/// * `idx_s` - Integer word index [`SsaVal`].
///
/// # Returns
/// `!llvm.ptr` field address `%name`.
fn emit_field_gep(st: &mut FnEmitState, blk_s: SsaVal, idx_s: SsaVal) -> String {
    let bv = st.use_val(blk_s);
    let iv_raw = st.use_val(idx_s);
    let idx_ty = lower_oml_type_to_llvm_str(idx_s.ty);
    let iv = if idx_ty == "i64" {
        iv_raw
    } else {
        let ext = st.fresh_val();
        st.lines
            .push(format!("    {ext} = llvm.sext {iv_raw} : {idx_ty} to i64"));
        ext
    };
    let bptr = st.fresh_val();
    let fptr = st.fresh_val();
    st.lines.push(format!(
        "    {bptr} = llvm.inttoptr {bv} : i64 to !llvm.ptr"
    ));
    st.lines.push(format!(
        "    {fptr} = llvm.getelementptr {bptr}[{iv}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    fptr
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
    let (op_name, operands, results, attrs) = op;

    match op_name {
        "oml.alloc_shr" | "oml.alloc_double_array" => {
            if let (Some(&ds_s), Some(&arg_s), Some(&res)) =
                (operands.first(), operands.get(1), results.first())
            {
                let rt_sym = if op_name == "oml.alloc_shr" {
                    "olang_rt_alloc_shr"
                } else {
                    "olang_rt_alloc_double_array"
                };
                mctx.require_rt_fn(rt_sym, &["!llvm.ptr", "i64"], Some("i64"));
                let ds_v = st.use_val(ds_s);
                let arg_v = st.use_val(arg_s);
                st.pre_safepoint(mctx, plan, site_key);
                let out = st.fresh_val();
                st.lines.push(format!(
                    "    {out} = llvm.call @{rt_sym}({ds_v}, {arg_v}) : (!llvm.ptr, i64) -> i64"
                ));
                st.post_safepoint(plan, site_key);
                st.define_and_spill_if_rooted(res.id, out, plan);
            }
        }
        "oml.alloc_closure" => {
            emit_alloc_closure_llvm(mctx, st, plan, site_key, operands, results);
        }
        "oml.infix_offset" => {
            if let (Some(&base_s), Some(&off_s), Some(&res)) =
                (operands.first(), operands.get(1), results.first())
            {
                let fptr = emit_field_gep(st, base_s, off_s);
                let out = st.fresh_val();
                st.lines.push(format!(
                    "    {out} = llvm.ptrtoint {fptr} : !llvm.ptr to i64"
                ));
                st.define_and_spill_if_rooted(res.id, out, plan);
            }
        }
        "oml.apply_closure" => {
            emit_apply_closure_llvm(mctx, st, plan, site_key, block_ops, operands, results);
        }
        "oml.direct_call" => {
            if let Some(&res) = results.first() {
                let callee = match find_attr(attrs, "callee") {
                    Some(MlirAttr::SymRef(s)) => s.clone(),
                    _ => String::from("olang_direct_callee"),
                };
                let mut arg_tys = Vec::with_capacity(operands.len());
                let mut arg_names = Vec::with_capacity(operands.len());
                for &op_s in operands {
                    arg_tys.push(lower_oml_type_to_llvm_str(op_s.ty));
                    arg_names.push(st.use_val(op_s));
                }
                let ret_ty = lower_oml_type_to_llvm_str(res.ty);
                mctx.require_rt_fn(&callee, &arg_tys, Some(ret_ty));
                let is_tail =
                    check_tail_position(block_ops, site_key.1, Some(res), st.active_trap_depth);
                if is_tail == AttrFlag::Disabled {
                    st.pre_safepoint(mctx, plan, site_key);
                }
                let tail_s = format_tail_attr(st, &arg_tys, Some(ret_ty), is_tail);
                let out = st.fresh_val();
                st.lines.push(format!(
                    "    {out} = llvm.call @{callee}({}){tail_s} : ({}) -> {ret_ty}",
                    arg_names.join(", "),
                    arg_tys.join(", ")
                ));
                if is_tail == AttrFlag::Disabled {
                    st.post_safepoint(plan, site_key);
                    st.define_and_spill_if_rooted(res.id, out, plan);
                } else {
                    st.ssa_names.insert(res.id, out);
                }
            }
        }
        "oml.lookup_method_cached" => {
            if let (Some(&r_s), Some(&h_s), Some(&c_s), Some(&res)) = (
                operands.first(),
                operands.get(1),
                operands.get(2),
                results.first(),
            ) {
                mctx.require_rt_fn(
                    "olang_rt_lookup_method",
                    &["i64", "i64", "i64"],
                    Some("i64"),
                );
                let rv = st.use_val(r_s);
                let hv = st.use_val(h_s);
                let cv = st.use_val(c_s);
                let out = st.fresh_val();
                st.lines.push(format!(
                    "    {out} = llvm.call @olang_rt_lookup_method({rv}, {hv}, {cv}) : (i64, i64, i64) -> i64"
                ));
                st.define_and_spill_if_rooted(res.id, out, plan);
            }
        }
        _ => emit_fibers_and_atomics_llvm_op(mctx, st, plan, site_key, op),
    }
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
    let (Some(&ds_s), Some(&hdr_s), Some(&code_s), Some(&ar_s), Some(&res)) = (
        operands.first(),
        operands.get(1),
        operands.get(2),
        operands.get(3),
        results.first(),
    ) else {
        return;
    };
    let env_ops = operands.get(4..).unwrap_or_default();
    let ds_v = st.use_val(ds_s);
    let hdr_v = st.use_val(hdr_s);
    let code_v = st.use_val(code_s);
    let ar_v = st.use_val(ar_s);
    let total_words = i64::try_from(env_ops.len()).unwrap_or(0).saturating_add(3);
    let byte_sz = total_words.saturating_mul(8);
    let bsz_v = st.fresh_val();
    st.lines.push(format!(
        "    {bsz_v} = llvm.mlir.constant({byte_sz} : i64) : i64"
    ));
    let cl_blk = emit_inline_bump_alloc(mctx, st, plan, site_key, &ds_v, &bsz_v, &hdr_v);
    let code_int = st.fresh_val();
    let bptr = st.fresh_val();
    st.lines.push(format!(
        "    {code_int} = llvm.ptrtoint {code_v} : !llvm.ptr to i64"
    ));
    st.lines.push(format!(
        "    {bptr} = llvm.inttoptr {cl_blk} : i64 to !llvm.ptr"
    ));
    st.lines.push(format!(
        "    llvm.store {code_int}, {bptr} : i64, !llvm.ptr"
    ));
    let idx1 = st.fresh_val();
    let p1 = st.fresh_val();
    st.lines
        .push(format!("    {idx1} = llvm.mlir.constant(1 : i64) : i64"));
    st.lines.push(format!(
        "    {p1} = llvm.getelementptr {bptr}[{idx1}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines
        .push(format!("    llvm.store {ar_v}, {p1} : i64, !llvm.ptr"));
    for (e_idx, &env_s) in env_ops.iter().enumerate() {
        let ev = st.use_val(env_s);
        let slot = i64::try_from(e_idx).unwrap_or(0).saturating_add(2);
        let sc = st.fresh_val();
        let sp = st.fresh_val();
        st.lines
            .push(format!("    {sc} = llvm.mlir.constant({slot} : i64) : i64"));
        st.lines.push(format!(
            "    {sp} = llvm.getelementptr {bptr}[{sc}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
        ));
        st.lines
            .push(format!("    llvm.store {ev}, {sp} : i64, !llvm.ptr"));
    }
    st.define_and_spill_if_rooted(res.id, cl_blk, plan);
}

/// Lowers `oml.apply_closure` to `@olang_rt_apply1` (preserving tail markers) or `@olang_rt_apply_n`.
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
    let (Some(&ds_s), Some(&cl_s), Some(&res)) =
        (operands.first(), operands.get(1), results.first())
    else {
        return;
    };
    let call_args = operands.get(2..).unwrap_or_default();
    let is_tail = check_tail_position(block_ops, site_key.1, Some(res), st.active_trap_depth);
    let ds_v = st.use_val(ds_s);
    let cl_v = st.use_val(cl_s);
    if call_args.len() == 1
        && let Some(&a0) = call_args.first()
    {
        mctx.require_rt_fn("olang_rt_apply1", &["!llvm.ptr", "i64", "i64"], Some("i64"));
        let a0_v = st.use_val(a0);
        if is_tail == AttrFlag::Disabled {
            st.pre_safepoint(mctx, plan, site_key);
        }
        let tail_s = format_tail_attr(st, &["!llvm.ptr", "i64", "i64"], Some("i64"), is_tail);
        let out = st.fresh_val();
        st.lines.push(format!(
            "    {out} = llvm.call @olang_rt_apply1({ds_v}, {cl_v}, {a0_v}){tail_s} : (!llvm.ptr, i64, i64) -> i64"
        ));
        if is_tail == AttrFlag::Disabled {
            st.post_safepoint(plan, site_key);
            st.define_and_spill_if_rooted(res.id, out, plan);
        } else {
            st.ssa_names.insert(res.id, out);
        }
        return;
    }
    mctx.require_rt_fn(
        "olang_rt_apply_n",
        &["!llvm.ptr", "i64", "i64", "!llvm.ptr"],
        Some("i64"),
    );
    let param_cnt = i64::try_from(call_args.len()).unwrap_or(0);
    let cnt_v = st.fresh_val();
    let buf_sz = st.fresh_val();
    let buf_ptr = st.fresh_val();
    st.lines.push(format!(
        "    {cnt_v} = llvm.mlir.constant({param_cnt} : i64) : i64"
    ));
    st.lines.push(format!(
        "    {buf_sz} = llvm.mlir.constant({} : i64) : i64",
        param_cnt.max(1)
    ));
    st.lines.push(format!(
        "    {buf_ptr} = llvm.alloca {buf_sz} x i64 : (i64) -> !llvm.ptr"
    ));
    for (idx, &a_s) in call_args.iter().enumerate() {
        let av = st.use_val(a_s);
        let ic = st.fresh_val();
        let ep = st.fresh_val();
        st.lines
            .push(format!("    {ic} = llvm.mlir.constant({idx} : i64) : i64"));
        st.lines.push(format!(
            "    {ep} = llvm.getelementptr {buf_ptr}[{ic}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
        ));
        st.lines
            .push(format!("    llvm.store {av}, {ep} : i64, !llvm.ptr"));
    }
    st.pre_safepoint(mctx, plan, site_key);
    let out = st.fresh_val();
    st.lines.push(format!(
        "    {out} = llvm.call @olang_rt_apply_n({ds_v}, {cl_v}, {cnt_v}, {buf_ptr}) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64"
    ));
    st.post_safepoint(plan, site_key);
    st.define_and_spill_if_rooted(res.id, out, plan);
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
    match op_name {
        "oml.alloc_fiber" => {
            if let (Some(&rc_s), Some(&ec_s), Some(&efc_s), Some(&res)) = (
                operands.first(),
                operands.get(1),
                operands.get(2),
                results.first(),
            ) {
                mctx.require_rt_fn(
                    "olang_rt_alloc_stack",
                    &["i64", "i64", "i64"],
                    Some("!llvm.ptr"),
                );
                let ret_handler = st.use_val(rc_s);
                let exn_handler = st.use_val(ec_s);
                let eff_handler = st.use_val(efc_s);
                st.pre_safepoint(mctx, plan, site_key);
                let fib = st.fresh_val();
                st.lines.push(format!(
                    "    {fib} = llvm.call @olang_rt_alloc_stack({ret_handler}, {exn_handler}, {eff_handler}) : (i64, i64, i64) -> !llvm.ptr"
                ));
                st.post_safepoint(plan, site_key);
                st.ssa_names.insert(res.id, fib);
            }
        }
        "oml.runstack" | "oml.resume_fiber" => {
            if let (Some(&f_s), Some(&fn_s), Some(&a_s), Some(&res)) = (
                operands.first(),
                operands.get(1),
                operands.get(2),
                results.first(),
            ) {
                let rt_sym = if op_name == "oml.runstack" {
                    "olang_rt_runstack"
                } else {
                    "olang_rt_resume"
                };
                mctx.require_rt_fn(rt_sym, &["!llvm.ptr", "i64", "i64"], Some("i64"));
                let fv = st.use_val(f_s);
                let fnv = st.use_val(fn_s);
                let av = st.use_val(a_s);
                st.pre_safepoint(mctx, plan, site_key);
                let out = st.fresh_val();
                st.lines.push(format!(
                    "    {out} = llvm.call @{rt_sym}({fv}, {fnv}, {av}) : (!llvm.ptr, i64, i64) -> i64"
                ));
                st.post_safepoint(plan, site_key);
                st.define_and_spill_if_rooted(res.id, out, plan);
            }
        }
        "oml.perform_switch" | "oml.discontinue_fiber" | "oml.reperform_unhandled" => {
            if let (Some(&p0_s), Some(&p1_s), Some(&res)) =
                (operands.first(), operands.get(1), results.first())
            {
                let rt_sym = match op_name {
                    "oml.perform_switch" => "olang_rt_perform",
                    "oml.discontinue_fiber" => "olang_rt_discontinue",
                    _ => "olang_rt_reperform",
                };
                mctx.require_rt_fn(rt_sym, &["!llvm.ptr", "i64"], Some("i64"));
                let p0v = st.use_val(p0_s);
                let p1v = st.use_val(p1_s);
                st.pre_safepoint(mctx, plan, site_key);
                let out = st.fresh_val();
                st.lines.push(format!(
                    "    {out} = llvm.call @{rt_sym}({p0v}, {p1v}) : (!llvm.ptr, i64) -> i64"
                ));
                st.post_safepoint(plan, site_key);
                st.define_and_spill_if_rooted(res.id, out, plan);
            }
        }
        _ => emit_atomics_llvm_op(mctx, st, plan, site_key, op),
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
    match op_name {
        // Standalone `Atomic.t` + OCaml 5.4/5.5.2 `[@atomic]` interior field ops (Bugfix #1 acquire load!).
        "oml.atomic_load_acq" => {
            if let (Some(&cell_s), Some(&res)) = (operands.first(), results.first()) {
                let cv = st.use_val(cell_s);
                let ptr = st.fresh_val();
                let loaded = st.fresh_val();
                st.lines
                    .push(format!("    {ptr} = llvm.inttoptr {cv} : i64 to !llvm.ptr"));
                st.lines.push(format!(
                    "    {loaded} = llvm.load {ptr} atomic acquire {{alignment = 8 : i64}} : !llvm.ptr -> i64"
                ));
                st.define_and_spill_if_rooted(res.id, loaded, plan);
            }
        }
        "oml.atomic_field_load_acq" => {
            if let (Some(&b_s), Some(&i_s), Some(&res)) =
                (operands.first(), operands.get(1), results.first())
            {
                let fptr = emit_field_gep(st, b_s, i_s);
                let loaded = st.fresh_val();
                st.lines.push(format!(
                    "    {loaded} = llvm.load {fptr} atomic acquire {{alignment = 8 : i64}} : !llvm.ptr -> i64"
                ));
                st.define_and_spill_if_rooted(res.id, loaded, plan);
            }
        }
        "oml.atomic_store_rel" => {
            if let (Some(&cell_s), Some(&des_s)) = (operands.get(1), operands.get(2)) {
                mctx.require_rt_fn("caml_modify", &["!llvm.ptr", "i64"], None);
                let cv = st.use_val(cell_s);
                let dv = st.use_val(des_s);
                let ptr = st.fresh_val();
                st.lines
                    .push(format!("    {ptr} = llvm.inttoptr {cv} : i64 to !llvm.ptr"));
                st.lines.push(format!(
                    "    llvm.call @caml_modify({ptr}, {dv}) : (!llvm.ptr, i64) -> ()"
                ));
                st.lines.push(format!(
                    "    llvm.store {dv}, {ptr} atomic release {{alignment = 8 : i64}} : i64, !llvm.ptr"
                ));
            }
        }
        "oml.atomic_field_store_rel" => {
            if let (Some(&b_s), Some(&i_s), Some(&des_s)) =
                (operands.get(1), operands.get(2), operands.get(3))
            {
                mctx.require_rt_fn("caml_modify", &["!llvm.ptr", "i64"], None);
                let fptr = emit_field_gep(st, b_s, i_s);
                let dv = st.use_val(des_s);
                st.lines.push(format!(
                    "    llvm.call @caml_modify({fptr}, {dv}) : (!llvm.ptr, i64) -> ()"
                ));
                st.lines.push(format!(
                    "    llvm.store {dv}, {fptr} atomic release {{alignment = 8 : i64}} : i64, !llvm.ptr"
                ));
            }
        }
        "oml.atomic_field_xchg_seqcst" => {
            if let (Some(&b_s), Some(&i_s), Some(&des_s), Some(&res)) = (
                operands.get(1),
                operands.get(2),
                operands.get(3),
                results.first(),
            ) {
                let fptr = emit_field_gep(st, b_s, i_s);
                let dv = st.use_val(des_s);
                let prev = st.fresh_val();
                st.lines.push(format!(
                    "    {prev} = llvm.atomicrmw xchg {fptr}, {dv} seq_cst : !llvm.ptr, i64"
                ));
                st.define_and_spill_if_rooted(res.id, prev, plan);
            }
        }
        "oml.atomic_cas_seqcst" | "oml.atomic_field_cas_seqcst" => {
            emit_atomic_cas_llvm(st, op_name, operands, results);
        }
        "oml.atomic_faa_seqcst" | "oml.atomic_field_faa_seqcst" => {
            emit_atomic_faa_llvm(st, plan, op_name, operands, results);
        }
        _ => emit_ffi_exn_and_scalar_llvm_op(mctx, st, plan, site_key, op),
    }
}

/// Emits `llvm.cmpxchg ... seq_cst seq_cst` for `oml.atomic_cas_seqcst` and `oml.atomic_field_cas_seqcst`.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `op_name` - Atomic CAS operation name.
/// * `operands` - Operation operands.
/// * `results` - Single boolean result slice.
fn emit_atomic_cas_llvm(
    st: &mut FnEmitState,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    let Some(&res) = results.first() else {
        return;
    };
    let (ptr_v, exp_s, des_s) = if op_name == "oml.atomic_cas_seqcst" {
        let Some(&c_s) = operands.get(1) else { return };
        let Some(&e_s) = operands.get(2) else { return };
        let Some(&d_s) = operands.get(3) else { return };
        let cv = st.use_val(c_s);
        let p = st.fresh_val();
        st.lines
            .push(format!("    {p} = llvm.inttoptr {cv} : i64 to !llvm.ptr"));
        (p, e_s, d_s)
    } else {
        let Some(&b_s) = operands.get(1) else { return };
        let Some(&i_s) = operands.get(2) else { return };
        let Some(&e_s) = operands.get(3) else { return };
        let Some(&d_s) = operands.get(4) else { return };
        (emit_field_gep(st, b_s, i_s), e_s, d_s)
    };
    let ev = st.use_val(exp_s);
    let dv = st.use_val(des_s);
    let pair = st.fresh_val();
    let ok = st.fresh_val();
    st.lines.push(format!(
        "    {pair} = llvm.cmpxchg {ptr_v}, {ev}, {dv} seq_cst seq_cst : !llvm.ptr, i64"
    ));
    st.lines.push(format!(
        "    {ok} = llvm.extractvalue {pair}[1] : !llvm.struct<(i64, i1)>"
    ));
    let dst_ty = lower_oml_type_to_llvm_str(res.ty);
    let out_v = if dst_ty == "i1" {
        ok
    } else {
        let ext = st.fresh_val();
        st.lines
            .push(format!("    {ext} = llvm.zext {ok} : i1 to {dst_ty}"));
        ext
    };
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
    let Some(&res) = results.first() else {
        return;
    };
    let (ptr_v, delta_s) = if op_name == "oml.atomic_faa_seqcst" {
        let Some(&c_s) = operands.first() else { return };
        let Some(&d_s) = operands.get(1) else { return };
        let cv = st.use_val(c_s);
        let p = st.fresh_val();
        st.lines
            .push(format!("    {p} = llvm.inttoptr {cv} : i64 to !llvm.ptr"));
        (p, d_s)
    } else {
        let Some(&b_s) = operands.first() else { return };
        let Some(&i_s) = operands.get(1) else { return };
        let Some(&d_s) = operands.get(2) else { return };
        (emit_field_gep(st, b_s, i_s), d_s)
    };
    let dv = st.use_val(delta_s);
    let c1 = st.fresh_val();
    let scaled_delta = st.fresh_val();
    let prev = st.fresh_val();
    st.lines
        .push(format!("    {c1} = llvm.mlir.constant(1 : i64) : i64"));
    st.lines
        .push(format!("    {scaled_delta} = llvm.sub {dv}, {c1} : i64"));
    st.lines.push(format!(
        "    {prev} = llvm.atomicrmw add {ptr_v}, {scaled_delta} seq_cst : !llvm.ptr, i64"
    ));
    st.define_and_spill_if_rooted(res.id, prev, plan);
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
            if let (Some(&c_s), Some(&res)) = (operands.first(), results.first()) {
                let args = operands.get(1..).unwrap_or_default();
                let mut arg_tys = Vec::with_capacity(args.len());
                let mut arg_names = Vec::with_capacity(args.len());
                for &a_s in args {
                    arg_tys.push(lower_oml_type_to_llvm_str(a_s.ty));
                    arg_names.push(st.use_val(a_s));
                }
                let ret_ty = lower_oml_type_to_llvm_str(res.ty);
                let out = st.fresh_val();
                if let Some(sym) = st.known_c_syms.get(&c_s.id).cloned() {
                    mctx.require_rt_fn(&sym, &arg_tys, Some(ret_ty));
                    st.lines.push(format!(
                        "    {out} = llvm.call @{sym}({}) : ({}) -> {ret_ty}",
                        arg_names.join(", "),
                        arg_tys.join(", ")
                    ));
                } else {
                    let fn_ptr = st.use_val(c_s);
                    st.lines.push(format!(
                        "    {out} = llvm.call {fn_ptr}({}) : !llvm.ptr, ({}) -> {ret_ty}",
                        arg_names.join(", "),
                        arg_tys.join(", ")
                    ));
                }
                st.define_and_spill_if_rooted(res.id, out, plan);
            }
        }
        "oml.c_call_gc" => {
            if let (Some(&ds_s), Some(&c_s), Some(&res)) =
                (operands.first(), operands.get(1), results.first())
            {
                mctx.require_rt_fn(
                    "olang_rt_c_call_gc",
                    &["!llvm.ptr", "!llvm.ptr", "i64", "!llvm.ptr"],
                    Some("i64"),
                );
                let ds_v = st.use_val(ds_s);
                let fn_ptr = st.use_val(c_s);
                let ffi_operands = operands.get(2..).unwrap_or_default();
                let param_count = i64::try_from(ffi_operands.len()).unwrap_or(0);
                let count_ssa = st.fresh_val();
                let sz_v = st.fresh_val();
                let stack_buf = st.fresh_val();
                st.lines.push(format!(
                    "    {count_ssa} = llvm.mlir.constant({param_count} : i64) : i64"
                ));
                st.lines.push(format!(
                    "    {sz_v} = llvm.mlir.constant({} : i64) : i64",
                    param_count.max(1)
                ));
                st.lines.push(format!(
                    "    {stack_buf} = llvm.alloca {sz_v} x i64 : (i64) -> !llvm.ptr"
                ));
                for (i, &a_s) in ffi_operands.iter().enumerate() {
                    let av = st.use_val(a_s);
                    let ic = st.fresh_val();
                    let ep = st.fresh_val();
                    st.lines
                        .push(format!("    {ic} = llvm.mlir.constant({i} : i64) : i64"));
                    st.lines.push(format!(
                        "    {ep} = llvm.getelementptr {stack_buf}[{ic}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
                    ));
                    st.lines
                        .push(format!("    llvm.store {av}, {ep} : i64, !llvm.ptr"));
                }
                st.pre_safepoint(mctx, plan, site_key);
                let out = st.fresh_val();
                st.lines.push(format!(
                    "    {out} = llvm.call @olang_rt_c_call_gc({ds_v}, {fn_ptr}, {count_ssa}, {stack_buf}) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64"
                ));
                st.post_safepoint(plan, site_key);
                st.define_and_spill_if_rooted(res.id, out, plan);
            }
        }
        _ => emit_exn_and_scalar_llvm_op(mctx, st, plan, op_name, operands, results, attrs),
    }
}

/// Lowers exception traps/raises, static block globals, and embedded `llvm.*` scalar/float ops.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `op_name` - Operation name string.
/// * `operands` - Operation operands.
/// * `results` - Operation results.
/// * `attrs` - Operation attributes.
fn emit_exn_and_scalar_llvm_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) {
    match op_name {
        "oml.push_exn_trap" => {
            if let (Some(&ds_s), Some(&res)) = (operands.first(), results.first()) {
                mctx.require_rt_fn("olang_rt_push_exn_trap", &["!llvm.ptr"], Some("i64"));
                let ds_v = st.use_val(ds_s);
                let tok = st.fresh_val();
                st.lines.push(format!(
                    "    {tok} = llvm.call @olang_rt_push_exn_trap({ds_v}) : (!llvm.ptr) -> i64"
                ));
                st.active_trap_depth = st.active_trap_depth.saturating_add(1);
                st.ssa_names.insert(res.id, tok);
            }
        }
        "oml.pop_exn_trap" => {
            if let (Some(&ds_s), Some(&tok_s)) = (operands.first(), operands.get(1)) {
                mctx.require_rt_fn("olang_rt_pop_exn_trap", &["!llvm.ptr", "i64"], None);
                let ds_v = st.use_val(ds_s);
                let tok_v = st.use_val(tok_s);
                st.lines.push(format!(
                    "    llvm.call @olang_rt_pop_exn_trap({ds_v}, {tok_v}) : (!llvm.ptr, i64) -> ()"
                ));
                st.active_trap_depth = st.active_trap_depth.saturating_sub(1);
            }
        }
        "oml.raise_value" => {
            if let (Some(&ds_s), Some(&exn_s), Some(&res)) =
                (operands.first(), operands.get(1), results.first())
            {
                mctx.require_rt_fn("olang_rt_raise", &["!llvm.ptr", "i64"], Some("i64"));
                let ds_v = st.use_val(ds_s);
                let exn_v = st.use_val(exn_s);
                let out = st.fresh_val();
                st.lines.push(format!(
                    "    {out} = llvm.call @olang_rt_raise({ds_v}, {exn_v}) : (!llvm.ptr, i64) -> i64"
                ));
                st.define_and_spill_if_rooted(res.id, out, plan);
            }
        }
        "oml.const_block_global" => {
            if let Some(&res) = results.first() {
                let sym = match find_attr(attrs, "sym_name") {
                    Some(MlirAttr::Str(s)) => s.clone(),
                    _ => String::from("olang_const_global"),
                };
                if !mctx.module_fns.contains_key(&sym) && !mctx.extern_fns.contains_key(&sym) {
                    mctx.extern_globals.insert(sym.clone());
                }
                let p = st.fresh_val();
                let iv = st.fresh_val();
                st.lines
                    .push(format!("    {p} = llvm.mlir.addressof @{sym} : !llvm.ptr"));
                st.lines
                    .push(format!("    {iv} = llvm.ptrtoint {p} : !llvm.ptr to i64"));
                st.ssa_names.insert(res.id, iv);
            }
        }
        _ => emit_scalar_llvm_passthrough(st, op_name, operands, results),
    }
}

/// Emits embedded `llvm.*` unary/binary scalar, float, and cast instructions.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `op_name` - `llvm.*` operation name.
/// * `operands` - Operation operands.
/// * `results` - Operation results.
fn emit_scalar_llvm_passthrough(
    st: &mut FnEmitState,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    match op_name {
        "llvm.bitcast" => {
            if let (Some(&src), Some(&res)) = (operands.first(), results.first()) {
                let sv = st.use_val(src);
                let sty = lower_oml_type_to_llvm_str(src.ty);
                let dty = lower_oml_type_to_llvm_str(res.ty);
                let out = st.fresh_val();
                st.lines
                    .push(format!("    {out} = llvm.bitcast {sv} : {sty} to {dty}"));
                st.ssa_names.insert(res.id, out);
            }
        }
        "llvm.inttoptr" => {
            if let (Some(&src), Some(&res)) = (operands.first(), results.first()) {
                let sv = st.use_val(src);
                let out = st.fresh_val();
                st.lines
                    .push(format!("    {out} = llvm.inttoptr {sv} : i64 to !llvm.ptr"));
                st.ssa_names.insert(res.id, out);
            }
        }
        "llvm.ptrtoint" => {
            if let (Some(&src), Some(&res)) = (operands.first(), results.first()) {
                let sv = st.use_val(src);
                let out = st.fresh_val();
                st.lines
                    .push(format!("    {out} = llvm.ptrtoint {sv} : !llvm.ptr to i64"));
                st.ssa_names.insert(res.id, out);
            }
        }
        "llvm.fneg" => {
            if let (Some(&src), Some(&res)) = (operands.first(), results.first()) {
                let sv = st.use_val(src);
                let out = st.fresh_val();
                st.lines.push(format!("    {out} = llvm.fneg {sv} : f64"));
                st.ssa_names.insert(res.id, out);
            }
        }
        "llvm.add" | "llvm.sub" | "llvm.mul" | "llvm.sdiv" | "llvm.srem" | "llvm.and"
        | "llvm.or" | "llvm.xor" | "llvm.shl" | "llvm.lshr" | "llvm.ashr" | "llvm.fadd"
        | "llvm.fsub" | "llvm.fmul" | "llvm.fdiv" => {
            if let (Some(&l_s), Some(&r_s), Some(&res)) =
                (operands.first(), operands.get(1), results.first())
            {
                let lv = st.use_val(l_s);
                let rv = st.use_val(r_s);
                let ty = lower_oml_type_to_llvm_str(res.ty);
                let out = st.fresh_val();
                st.lines
                    .push(format!("    {out} = {op_name} {lv}, {rv} : {ty}"));
                st.ssa_names.insert(res.id, out);
            }
        }
        _ => {}
    }
}

/// Formats branch arguments `(%v0, %v1 : t0, t1)` for `llvm.br` / `llvm.cond_br`.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `args` - Forwarded [`SsaVal`] slice.
///
/// # Returns
/// Formatted suffix string (`""` when `args` is empty).
fn format_br_args(st: &mut FnEmitState, args: &[SsaVal]) -> String {
    if args.is_empty() {
        return String::new();
    }
    let mut names = Vec::with_capacity(args.len());
    let mut tys = Vec::with_capacity(args.len());
    for &a in args {
        names.push(st.use_val(a));
        tys.push(lower_oml_type_to_llvm_str(a.ty));
    }
    format!("({} : {})", names.join(", "), tys.join(", "))
}

/// Allocates and zero-initializes `%gc_frame` stack root slots in the entry block when `count > 0`.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `count` - Number of GC root slots required by `plan.root_slots`.
fn init_gc_frame_alloca(st: &mut FnEmitState, count: usize) {
    if count == 0 {
        return;
    }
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
    for slot in 0..count {
        let sc = st.fresh_val();
        let sp = st.fresh_val();
        st.lines
            .push(format!("    {sc} = llvm.mlir.constant({slot} : i64) : i64"));
        st.lines.push(format!(
            "    {sp} = llvm.getelementptr {frame_v}[{sc}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
        ));
        st.lines
            .push(format!("    llvm.store {zero_v}, {sp} : i64, !llvm.ptr"));
    }
    st.gc_frame_ptr = Some(frame_v);
}

/// Emits a single `llvm.func` declaration or definition for `fn_spec`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `fn_index` - 0-based function index within the compilation unit.
/// * `fn_spec` - Source `oml` [`FunctionSpec`].
///
/// # Returns
/// Formatted `llvm.func` MLIR block string.
fn emit_llvm_function(mctx: &mut ModuleEmitCtx, fn_index: u32, fn_spec: &FunctionSpec) -> String {
    let param_tys: Vec<&'static str> = fn_spec
        .arg_types
        .iter()
        .map(|&t| lower_oml_type_to_llvm_str(t))
        .collect();
    let ret_ty: Option<&'static str> = fn_spec
        .ret_types
        .first()
        .map(|&t| lower_oml_type_to_llvm_str(t));

    let linkage = match fn_spec.visibility {
        SymbolVisibility::Public => "",
        SymbolVisibility::Private => "internal ",
    };

    let lf = char::from_u32(10).unwrap_or(' ');
    if fn_spec.blocks.is_empty() {
        let ret_sig = ret_ty.map_or_else(String::new, |rt| format!(" -> {rt}"));
        return format!(
            "  llvm.func @{}({}){ret_sig}{lf}",
            fn_spec.sym_name,
            param_tys.join(", ")
        );
    }

    let plan = analyze_gc_liveness(fn_spec);
    let mut st = FnEmitState {
        fn_index,
        fn_ret_ty: ret_ty,
        fn_param_tys: param_tys.clone(),
        next_tmp: 0,
        next_aux_blk: 0,
        next_site_idx: 0,
        ssa_names: BTreeMap::new(),
        known_c_syms: BTreeMap::new(),
        const_i64: BTreeMap::new(),
        static_headers: BTreeMap::new(),
        gc_frame_ptr: None,
        active_trap_depth: 0,
        lines: Vec::new(),
    };

    let mut header_params = Vec::with_capacity(param_tys.len());
    for (p_idx, &pty) in param_tys.iter().enumerate() {
        header_params.push(format!("%arg{p_idx}: {pty}"));
    }
    let ret_sig = ret_ty.map_or_else(String::new, |rt| format!(" -> {rt}"));
    st.lines.push(format!(
        "  llvm.func {linkage}@{}({}){ret_sig} {{",
        fn_spec.sym_name,
        header_params.join(", ")
    ));

    init_gc_frame_alloca(&mut st, plan.root_slots.len());

    if let Some(entry_blk) = fn_spec.blocks.first() {
        for (p_idx, &src_arg) in entry_blk.args.iter().enumerate() {
            let arg_name = format!("%arg{p_idx}");
            st.define_and_spill_if_rooted(src_arg.id, arg_name, &plan);
        }
    }

    for (b_idx, blk) in fn_spec.blocks.iter().enumerate() {
        if b_idx > 0 {
            emit_non_entry_block_header(&mut st, &plan, b_idx, &blk.args);
        }

        for (op_idx, op) in blk.ops.iter().enumerate() {
            emit_llvm_block_op(mctx, &mut st, &plan, (b_idx, op_idx), &blk.ops, ret_ty, op);
        }
    }

    st.lines.push(String::from("  }"));
    let lf_sep = String::from(lf);
    let mut joined = st.lines.join(&lf_sep);
    joined.push(lf);
    joined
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
        let p_ty = lower_oml_type_to_llvm_str(ba.ty);
        b_params.push(format!("{p_name}: {p_ty}"));
        bound_pairs.push((ba.id, p_name));
    }
    if b_params.is_empty() {
        st.lines.push(format!("  ^bb{b_idx}:"));
    } else {
        st.lines
            .push(format!("  ^bb{b_idx}({}):", b_params.join(", ")));
    }
    for (ssa_id, p_name) in bound_pairs {
        st.define_and_spill_if_rooted(ssa_id, p_name, plan);
    }
    if let (Some(fp), Some(li_set)) = (st.gc_frame_ptr.clone(), plan.live_in.get(b_idx)) {
        for &ssa_id in li_set {
            if let Some(&slot) = plan.root_slots.get(&ssa_id) {
                let sc = st.fresh_val();
                let sp = st.fresh_val();
                let rel = st.fresh_val();
                st.lines
                    .push(format!("    {sc} = llvm.mlir.constant({slot} : i64) : i64"));
                st.lines.push(format!(
                    "    {sp} = llvm.getelementptr {fp}[{sc}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
                ));
                st.lines
                    .push(format!("    {rel} = llvm.load {sp} : !llvm.ptr -> i64"));
                st.ssa_names.insert(ssa_id, rel);
            }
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
/// * `block_ops` - Enclosing block's operations.
/// * `ret_ty` - Enclosing function return type (`None` for void).
/// * `op` - [`OpKind`] to emit.
fn emit_llvm_block_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    block_ops: &[OpKind],
    ret_ty: Option<&'static str>,
    op: &OpKind,
) {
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
            let mut arg_tys = Vec::with_capacity(args.len());
            let mut arg_names = Vec::with_capacity(args.len());
            for &a in args {
                arg_tys.push(lower_oml_type_to_llvm_str(a.ty));
                arg_names.push(st.use_val(a));
            }
            let call_res = results.first().copied();
            let call_ret_ty = call_res.map(|r| lower_oml_type_to_llvm_str(r.ty));
            mctx.require_rt_fn(callee, &arg_tys, call_ret_ty);

            let is_tail =
                check_tail_position(block_ops, site_key.1, call_res, st.active_trap_depth);
            if is_tail == AttrFlag::Disabled {
                st.pre_safepoint(mctx, plan, site_key);
            }
            let tail_s = format_tail_attr(st, &arg_tys, call_ret_ty, is_tail);
            if let (Some(res), Some(rt)) = (call_res, call_ret_ty) {
                let out = st.fresh_val();
                st.lines.push(format!(
                    "    {out} = llvm.call @{callee}({}){tail_s} : ({}) -> {rt}",
                    arg_names.join(", "),
                    arg_tys.join(", ")
                ));
                if is_tail == AttrFlag::Disabled {
                    st.post_safepoint(plan, site_key);
                    st.define_and_spill_if_rooted(res.id, out, plan);
                } else {
                    st.ssa_names.insert(res.id, out);
                }
            } else {
                st.lines.push(format!(
                    "    llvm.call @{callee}({}){tail_s} : ({}) -> ()",
                    arg_names.join(", "),
                    arg_tys.join(", ")
                ));
                if is_tail == AttrFlag::Disabled {
                    st.post_safepoint(plan, site_key);
                }
            }
        }
        OpKind::CfBr { dest, args } => {
            let suffix = format_br_args(st, args);
            st.lines
                .push(format!("    llvm.br ^bb{}{suffix}", dest.raw()));
        }
        OpKind::CfCondBr {
            cond,
            true_dest,
            true_args,
            false_dest,
            false_args,
        } => {
            let cv = st.use_val(*cond);
            let t_suf = format_br_args(st, true_args);
            let f_suf = format_br_args(st, false_args);
            st.lines.push(format!(
                "    llvm.cond_br {cv}, ^bb{}{t_suf}, ^bb{}{f_suf}",
                true_dest.raw(),
                false_dest.raw()
            ));
        }
        OpKind::FuncReturn { operands } => {
            if let (Some(&op0), Some(rt)) = (operands.first(), ret_ty) {
                let rv = st.use_val(op0);
                st.lines.push(format!("    llvm.return {rv} : {rt}"));
            } else {
                st.lines.push(String::from("    llvm.return"));
            }
        }
    }
}

/// Converts an `oml` [`MlirModuleSpec`] into textual MLIR `llvm` dialect source and its [`FrametableSiteEntry`] table.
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
    let mut module_fns = BTreeMap::new();
    for f in &module.functions {
        let ptys: Vec<&'static str> = f
            .arg_types
            .iter()
            .map(|&t| lower_oml_type_to_llvm_str(t))
            .collect();
        let rty = f.ret_types.first().map(|&t| lower_oml_type_to_llvm_str(t));
        module_fns.insert(f.sym_name.clone(), (ptys, rty));
    }

    let mut mctx = ModuleEmitCtx {
        module_fns,
        extern_fns: BTreeMap::new(),
        extern_globals: BTreeSet::new(),
        frametable_sites: Vec::new(),
    };

    let mut fn_chunks = Vec::with_capacity(module.functions.len());
    for (idx, f) in module.functions.iter().enumerate() {
        let fn_idx = u32::try_from(idx).unwrap_or(0);
        fn_chunks.push(emit_llvm_function(&mut mctx, fn_idx, f));
    }

    let sanitized_unit = sanitize_frametable_unit(unit_name);
    let ft_sym = format!("olang_frametable_{sanitized_unit}");
    mctx.extern_globals.remove(&ft_sym);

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
        ft_words.push(i64::from_ne_bytes(entry.live_root_bitmap.to_ne_bytes()));
    }
    let ft_len = ft_words.len();
    let ft_csv: Vec<String> = ft_words.iter().map(ToString::to_string).collect();

    let lf = char::from_u32(10).unwrap_or(' ');
    let mut out = format!("module {{{lf}");
    let _ = write!(
        out,
        "  llvm.mlir.global external constant @{ft_sym}(dense<[{}]> : tensor<{ft_len}xi64>) {{addr_space = 0 : i32}} : !llvm.array<{ft_len} x i64>{lf}",
        ft_csv.join(", ")
    );

    for gsym in &mctx.extern_globals {
        let _ = write!(
            out,
            "  llvm.mlir.global external @{gsym}() {{addr_space = 0 : i32}} : i64{lf}"
        );
    }

    for (esym, sig) in &mctx.extern_fns {
        let ret_s = sig.ret.map_or_else(String::new, |rt| format!(" -> {rt}"));
        let _ = write!(
            out,
            "  llvm.func @{esym}({}){ret_s}{lf}",
            sig.params.join(", ")
        );
    }

    for chunk in fn_chunks {
        out.push_str(&chunk);
    }
    let _ = write!(out, "}}{lf}");

    (out, mctx.frametable_sites)
}

/// Converts an `oml` [`MlirModuleSpec`] into MLIR 23-verified `llvm` dialect [`VerifiedMlirText`].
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
    let (llvm_text, _sites) = convert_oml_to_llvm_text(unit_name, module);
    let label_str = format!("{}.mlir", sanitize_frametable_unit(unit_name));
    let label_path = MlirSourcePath::new(&label_str)?;
    engine.parse_and_verify_module(&label_path, &llvm_text)
}
