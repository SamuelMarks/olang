// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Per-unit dynamic export wrappers and `@olang_program_entry` startup MLIR generator.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use olang_codegen::RtOptionalSubsystem;
use olang_error::OlangResult;
use olang_lower_hloml::sanitize_symbol;
use olang_lower_oml::oml_to_llvm::sanitize_frametable_unit;
use olang_mlir::{
    InMemoryModule, LlvmDialectBuilder, MlirBlock, MlirBlockLike as _, MlirLocation, MlirRegion,
    MlirRegionLike as _, MlirValue, PersistentMlirSession,
    builder::{MlirAttr, MlirModuleSpec, OpKind},
    llvm_builder::{
        LlvmFuncConfig, LlvmFuncGcStrategy, LlvmGepBounds, LlvmGlobalConfig, LlvmGlobalMutability,
        LlvmIcmpPred, LlvmLinkage, LlvmTailKind,
    },
};
use olang_sema::types::{DynamicSlot, ModuleSigBody, SemSig, TypeArena};
use olang_types::{
    GcLeafStatus,
    compiler::{GcRootLoweringMode, ObjectContainerFormat, TargetTriple},
};

use crate::cli::StdlibLinkMode;

/// Selects the MLIR `llvm`-dialect symbol name that mangles to the target's `.llvm_stackmaps` start label.
///
/// Mach-O prepends `_` to symbol names (`"_LLVM_StackMaps"`); ELF targets emit `"__LLVM_StackMaps"`
/// verbatim; COFF/PE omits per-unit `StackMap` externs (`""`) because `olang-rt` discovers the
/// merged `.llvm_stackmaps` PE section directly via `__ImageBase` + `OLANG_COFF_STACKMAP_SENTINEL`.
///
/// # Arguments
/// * `triple` - Target [`TargetTriple`].
///
/// # Returns
/// `"_LLVM_StackMaps"` on Mach-O, `""` on COFF/PE and `WebAssembly`, or `"__LLVM_StackMaps"` on ELF.
#[must_use]
pub fn stackmap_symbol_for_triple(triple: &TargetTriple) -> &'static str {
    if !GcRootLoweringMode::default_for_target(triple).uses_statepoints() {
        return "";
    }
    match triple.object_format() {
        ObjectContainerFormat::MachO => "_LLVM_StackMaps",
        ObjectContainerFormat::CoffPe | ObjectContainerFormat::Wasm => "",
        ObjectContainerFormat::Elf => "__LLVM_StackMaps",
    }
}

/// Extracts ordered runtime slot name strings from semantic [`DynamicSlot`] descriptors.
///
/// # Arguments
/// * `slots` - Exported [`DynamicSlot`] slice from `TypedModule::sig_body`.
///
/// # Returns
/// Ordered slot identifier strings.
#[must_use]
pub fn dynamic_slot_names(slots: &[DynamicSlot]) -> Vec<String> {
    slots
        .iter()
        .map(|slot| match slot {
            DynamicSlot::Value(n)
            | DynamicSlot::Exception(n)
            | DynamicSlot::Module(n)
            | DynamicSlot::Class(n) => n.clone(),
        })
        .collect()
}

/// Recursively collects `(sanitized_relative_key, field_index_chain)` for all top-level and nested
/// submodule dynamic slots inside `body`.
///
/// # Arguments
/// * `body` - Unit or submodule [`ModuleSigBody`].
/// * `arena` - [`TypeArena`] holding submodule [`SemSig`] definitions.
///
/// # Returns
/// Ordered `(sanitized_key, field_path)` pairs.
#[must_use]
pub fn collect_nested_slot_paths(
    body: &ModuleSigBody,
    arena: &TypeArena,
) -> Vec<(String, Vec<usize>)> {
    let mut out = Vec::new();
    let mut prefix_indices = Vec::new();
    collect_slot_paths_rec(body, arena, "", &mut prefix_indices, &mut out);
    out
}

/// Recursive helper traversing `body.dynamic_slots` and descending into nested structure modules.
///
/// # Arguments
/// * `body` - Inspected [`ModuleSigBody`].
/// * `arena` - Enclosing [`TypeArena`].
/// * `san_prefix` - Sanitized outer module prefix.
/// * `idx_chain` - Active slot index chain.
/// * `out` - Output `(sanitized_key, field_path)` accumulator.
fn collect_slot_paths_rec(
    body: &ModuleSigBody,
    arena: &TypeArena,
    san_prefix: &str,
    idx_chain: &mut Vec<usize>,
    out: &mut Vec<(String, Vec<usize>)>,
) {
    for (idx, slot) in body.dynamic_slots.iter().enumerate() {
        let raw_name = match slot {
            DynamicSlot::Value(n)
            | DynamicSlot::Exception(n)
            | DynamicSlot::Module(n)
            | DynamicSlot::Class(n) => n.as_str(),
        };
        let san = sanitize_symbol(raw_name);
        let full_san = if san_prefix.is_empty() {
            san
        } else {
            format!("{san_prefix}_{san}")
        };
        idx_chain.push(idx);
        out.push((full_san.clone(), idx_chain.clone()));
        if let DynamicSlot::Module(mname) = slot
            && let Some(mentry) = body.modules.get(mname)
            && let Ok(SemSig::Structure(sub_body)) = arena.get_sig(mentry.sig_id)
        {
            let cloned_sub = sub_body.clone();
            collect_slot_paths_rec(&cloned_sub, arena, &full_san, idx_chain, out);
        }
        let _ = idx_chain.pop();
    }
}

/// Controls per-unit frametable registration in `@main` vs LLVM `gc.statepoint` stackmaps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrametableRegistrationMode {
    /// Declare `@olang_frametable_<unit>` and invoke `olang_rt_register_unit_frametable` in `@main`.
    ShadowStackTable,
    /// Omit per-unit `@olang_frametable_<unit>` externs when roots live in `__LLVM_StackMaps`.
    OmitUnderStatepoints,
}

/// Metadata for a single linked OCaml compilation unit in topological startup order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkedUnitSpec {
    /// Capitalized OCaml unit name (e.g. `"Stdlib"` or `"Counter"`).
    pub unit_name: String,
    /// Sanitized symbol prefix matching `@<unit_sym>__init` (from `sanitize_symbol`).
    pub unit_sym: String,
    /// Sanitized frametable suffix matching `@olang_frametable_<frametable_sym>`.
    pub frametable_sym: String,
    /// Whether `@main` registers `@olang_frametable_<frametable_sym>` or relies on LLVM `StackMaps`.
    pub frametable_mode: FrametableRegistrationMode,
}

impl LinkedUnitSpec {
    /// Creates a [`LinkedUnitSpec`] from a canonical OCaml `unit_name`, defaulting to
    /// [`FrametableRegistrationMode::OmitUnderStatepoints`].
    ///
    /// # Arguments
    /// * `unit_name` - Capitalized OCaml unit name.
    ///
    /// # Returns
    /// Populated [`LinkedUnitSpec`].
    #[must_use]
    pub fn from_unit_name(unit_name: &str) -> Self {
        Self::from_unit_name_with_frametable_mode(
            unit_name,
            FrametableRegistrationMode::OmitUnderStatepoints,
        )
    }

    /// Creates a [`LinkedUnitSpec`] from `unit_name` with target-appropriate frametable registration.
    ///
    /// Selects [`FrametableRegistrationMode::ShadowStackTable`] when `triple` uses
    /// [`GcRootLoweringMode::ShadowStackFallback`] (`s390x`, `ppc64le`) and
    /// [`FrametableRegistrationMode::OmitUnderStatepoints`] otherwise.
    ///
    /// # Arguments
    /// * `unit_name` - Capitalized OCaml unit name.
    /// * `triple` - Target [`TargetTriple`].
    ///
    /// # Returns
    /// Populated [`LinkedUnitSpec`].
    #[must_use]
    pub fn from_unit_name_for_target(unit_name: &str, triple: &TargetTriple) -> Self {
        let mode = match GcRootLoweringMode::default_for_target(triple) {
            GcRootLoweringMode::ShadowStackFallback => FrametableRegistrationMode::ShadowStackTable,
            GcRootLoweringMode::StatepointStackmaps | GcRootLoweringMode::WasmLinearShadowStack => {
                FrametableRegistrationMode::OmitUnderStatepoints
            }
        };
        Self::from_unit_name_with_frametable_mode(unit_name, mode)
    }

    /// Creates a [`LinkedUnitSpec`] from `unit_name` with an explicit [`FrametableRegistrationMode`].
    ///
    /// # Arguments
    /// * `unit_name` - Capitalized OCaml unit name.
    /// * `frametable_mode` - Explicit [`FrametableRegistrationMode`].
    ///
    /// # Returns
    /// Populated [`LinkedUnitSpec`].
    #[must_use]
    pub fn from_unit_name_with_frametable_mode(
        unit_name: &str,
        frametable_mode: FrametableRegistrationMode,
    ) -> Self {
        Self {
            unit_name: unit_name.to_owned(),
            unit_sym: sanitize_symbol(unit_name),
            frametable_sym: sanitize_frametable_unit(unit_name),
            frametable_mode,
        }
    }

    /// Returns an updated [`LinkedUnitSpec`] carrying `frametable_mode`.
    ///
    /// # Arguments
    /// * `frametable_mode` - Desired [`FrametableRegistrationMode`].
    ///
    /// # Returns
    /// Updated [`LinkedUnitSpec`].
    #[must_use]
    pub const fn with_frametable_mode(
        mut self,
        frametable_mode: FrametableRegistrationMode,
    ) -> Self {
        self.frametable_mode = frametable_mode;
        self
    }
}

/// Appends `@olang_unit_mod_<U>`, `@<U>__init`, and exported slot accessors (`@olang_global_*` /
/// `@olang_prim_*`) onto a unit's MLIR `llvm`-dialect module text before its closing `}`.
///
/// # Arguments
/// * `llvm_mlir` - Lowered MLIR `llvm`-dialect text for `unit_name`.
/// * `unit_name` - Capitalized OCaml unit name.
/// * `dynamic_slots` - Ordered exported runtime value/module slot names from `TypedModule`.
///
/// # Returns
/// Augmented MLIR `llvm`-dialect text defining `@<U>__init` and cross-unit slot wrappers.
#[must_use]
pub fn append_unit_export_wrappers(
    llvm_mlir: &str,
    unit_name: &str,
    dynamic_slots: &[String],
) -> String {
    let pairs: Vec<(String, Vec<usize>)> = dynamic_slots
        .iter()
        .enumerate()
        .map(|(idx, s)| (sanitize_symbol(s), vec![idx]))
        .collect();
    append_unit_export_wrappers_nested(llvm_mlir, unit_name, &pairs)
}

/// Appends `@olang_unit_mod_<U>`, `@<U>__init`, and nested slot wrappers (`ShadowStackFallback`).
///
/// # Arguments
/// * `llvm_mlir` - Lowered MLIR `llvm`-dialect text for `unit_name`.
/// * `unit_name` - Capitalized OCaml unit name.
/// * `slot_paths` - `(sanitized_relative_key, field_index_chain)` descriptors.
///
/// # Returns
/// Augmented MLIR `llvm`-dialect text.
#[must_use]
pub fn append_unit_export_wrappers_nested(
    llvm_mlir: &str,
    unit_name: &str,
    slot_paths: &[(String, Vec<usize>)],
) -> String {
    append_unit_export_wrappers_with_mode(
        llvm_mlir,
        unit_name,
        slot_paths,
        GcRootLoweringMode::ShadowStackFallback,
        "_LLVM_StackMaps",
    )
}

/// Emits `@<U>__init(%ds)` into `extra` for `(init_fn, entry_fn, mod_cell)` under `gc_mode`.
///
/// # Arguments
/// * `extra` - Output MLIR text buffer.
/// * `names` - Tuple `(init_fn, entry_fn, mod_cell, stackmap_sym)`.
/// * `gc_mode` - Active [`GcRootLoweringMode`].
fn emit_unit_init_fn(
    extra: &mut String,
    names: (&str, &str, &str, &str),
    gc_mode: GcRootLoweringMode,
) {
    let (init_fn, entry_fn, mod_cell, stackmap_sym) = names;
    let _ = writeln!(extra, "  llvm.func @{init_fn}(%ds: !llvm.ptr) -> i64 {{");
    if gc_mode == GcRootLoweringMode::StatepointStackmaps && !stackmap_sym.is_empty() {
        let _ = writeln!(
            extra,
            "    %sm = llvm.mlir.addressof @{stackmap_sym} : !llvm.ptr"
        );
        let _ = writeln!(
            extra,
            "    llvm.call @olang_rt_register_llvm_stackmaps(%sm) : (!llvm.ptr) -> ()"
        );
    }
    let _ = writeln!(
        extra,
        "    %cell = llvm.mlir.addressof @{mod_cell} : !llvm.ptr"
    );
    let _ = writeln!(
        extra,
        "    llvm.call @caml_register_global_root(%cell) : (!llvm.ptr) -> ()"
    );
    if gc_mode == GcRootLoweringMode::StatepointStackmaps {
        let _ = writeln!(
            extra,
            "    %mp = llvm.call @{entry_fn}(%ds) : (!llvm.ptr) -> !llvm.ptr<1>"
        );
        let _ = writeln!(extra, "    %m = llvm.ptrtoint %mp : !llvm.ptr<1> to i64");
    } else {
        let _ = writeln!(
            extra,
            "    %m = llvm.call @{entry_fn}(%ds) : (!llvm.ptr) -> i64"
        );
    }
    let _ = writeln!(extra, "    llvm.store %m, %cell : i64, !llvm.ptr");
    let _ = writeln!(extra, "    llvm.return %m : i64");
    let _ = writeln!(extra, "  }}");
}

/// Appends `@olang_unit_mod_<U>`, `@<U>__init`, and exported slot accessors onto `llvm_mlir`.
///
/// # Arguments
/// * `llvm_mlir` - Lowered MLIR `llvm`-dialect text for `unit_name`.
/// * `unit_name` - Capitalized OCaml unit name.
/// * `slot_paths` - `(sanitized_relative_key, field_index_chain)` descriptors.
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `stackmap_sym` - Platform `StackMap` start symbol (`"_LLVM_StackMaps"` or `"__LLVM_StackMaps"`).
///
/// # Returns
/// Augmented MLIR `llvm`-dialect text.
#[must_use]
pub fn append_unit_export_wrappers_with_mode(
    llvm_mlir: &str,
    unit_name: &str,
    slot_paths: &[(String, Vec<usize>)],
    gc_mode: GcRootLoweringMode,
    stackmap_sym: &str,
) -> String {
    let lf = char::from(0x0A_u8);
    let unit_sym = sanitize_symbol(unit_name);
    let mod_cell = format!("olang_unit_mod_{unit_sym}");
    let init_fn = format!("{unit_sym}__init");
    let entry_fn = format!("{unit_sym}__entry");
    let val_ty = match gc_mode {
        GcRootLoweringMode::StatepointStackmaps => "!llvm.ptr<1>",
        GcRootLoweringMode::ShadowStackFallback | GcRootLoweringMode::WasmLinearShadowStack => {
            "i64"
        }
    };

    let trimmed = llvm_mlir.trim_end();
    let mut prefix = trimmed.strip_suffix('}').unwrap_or(trimmed).to_owned();
    if gc_mode == GcRootLoweringMode::WasmLinearShadowStack {
        prefix = rewrite_wasm_extern_fn_stubs_textual(&prefix);
    }

    let mut extra = String::new();
    let _ = writeln!(
        extra,
        "  llvm.mlir.global external @{mod_cell}(1 : i64) {{addr_space = 0 : i32}} : i64"
    );
    if gc_mode == GcRootLoweringMode::StatepointStackmaps && !stackmap_sym.is_empty() {
        if !prefix.contains(&format!("@{stackmap_sym}")) {
            let _ = writeln!(
                extra,
                "  llvm.mlir.global external constant @{stackmap_sym}() {{addr_space = 0 : i32}} : i8"
            );
        }
        if !prefix.contains("@olang_rt_register_llvm_stackmaps(") {
            let _ = writeln!(
                extra,
                "  llvm.func @olang_rt_register_llvm_stackmaps(!llvm.ptr)"
            );
        }
    }
    if !prefix.contains("@caml_register_global_root(") {
        let _ = writeln!(extra, "  llvm.func @caml_register_global_root(!llvm.ptr)");
    }
    if !slot_paths.is_empty() {
        if !prefix.contains("@caml_domain_state_ptr(") {
            let _ = writeln!(extra, "  llvm.func @caml_domain_state_ptr() -> !llvm.ptr");
        }
        if !prefix.contains("@olang_rt_apply1(") {
            let _ = writeln!(
                extra,
                "  llvm.func @olang_rt_apply1(!llvm.ptr, {val_ty}, {val_ty}) -> {val_ty}"
            );
        }
    }

    emit_unit_init_fn(
        &mut extra,
        (&init_fn, &entry_fn, &mod_cell, stackmap_sym),
        gc_mode,
    );

    let mut last_path_by_san: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (san_key, path) in slot_paths {
        last_path_by_san.insert(san_key.clone(), path.clone());
    }

    for (san_slot, path) in last_path_by_san {
        let qual_key = format!("{unit_sym}_{san_slot}");
        emit_slot_wrapper_pair(
            &mut extra,
            &mut prefix,
            &mod_cell,
            &qual_key,
            &path,
            gc_mode,
        );
        if unit_name == "Stdlib" && path.len() == 1 {
            emit_slot_wrapper_pair(
                &mut extra,
                &mut prefix,
                &mod_cell,
                &san_slot,
                &path,
                gc_mode,
            );
        }
    }

    format!("{prefix}{extra}}}{lf}")
}

/// Emits chained `getelementptr` + `load` instructions traversing `slot_path` from `@<mod_cell>`,
/// binding the final loaded `i64` to `out_ssa`.
///
/// # Arguments
/// * `extra` - Output MLIR text buffer.
/// * `mod_cell` - Root `@olang_unit_mod_<U>` global symbol name.
/// * `slot_path` - Sequence of 0-based module word indices.
/// * `out_ssa` - SSA identifier assigned to the final loaded word.
fn emit_chained_slot_loads(extra: &mut String, mod_cell: &str, slot_path: &[usize], out_ssa: &str) {
    let _ = writeln!(
        extra,
        "    %cp = llvm.mlir.addressof @{mod_cell} : !llvm.ptr"
    );
    let _ = writeln!(extra, "    %mv0 = llvm.load %cp : !llvm.ptr -> i64");
    let mut cur_val = String::from("%mv0");
    for (hop, &slot_idx) in slot_path.iter().enumerate() {
        let mp = format!("%mp{hop}");
        let idx = format!("%idx{hop}");
        let fp = format!("%fp{hop}");
        let next_v = if hop.saturating_add(1) == slot_path.len() {
            out_ssa.to_owned()
        } else {
            format!("%mv{}", hop.saturating_add(1))
        };
        let _ = writeln!(
            extra,
            "    {mp} = llvm.inttoptr {cur_val} : i64 to !llvm.ptr"
        );
        let _ = writeln!(
            extra,
            "    {idx} = llvm.mlir.constant({slot_idx} : i64) : i64"
        );
        let _ = writeln!(
            extra,
            "    {fp} = llvm.getelementptr {mp}[{idx}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
        );
        let _ = writeln!(extra, "    {next_v} = llvm.load {fp} : !llvm.ptr -> i64");
        cur_val = next_v;
    }
}

/// Emits `@olang_global_<key>()` and `@olang_prim_<key>(%a0)` reading `slot_path` of `@<mod_cell>`.
///
/// # Arguments
/// * `extra` - Output MLIR text buffer receiving emitted wrapper functions.
/// * `existing_prefix` - Module prefix text from which external global stubs are stripped.
/// * `mod_cell` - Root `@olang_unit_mod_<U>` global symbol name.
/// * `key` - Sanitized exported wrapper symbol suffix.
/// * `slot_path` - Sequence of 0-based module word indices.
/// * `gc_mode` - Active [`GcRootLoweringMode`] governing `@olang_rt_apply1` operand types.
fn emit_slot_wrapper_pair(
    extra: &mut String,
    existing_prefix: &mut String,
    mod_cell: &str,
    key: &str,
    slot_path: &[usize],
    gc_mode: GcRootLoweringMode,
) {
    let lf = char::from(0x0A_u8);
    let g_sym = format!("olang_global_{key}");
    let g_ext =
        format!("  llvm.mlir.global external @{g_sym}() {{addr_space = 0 : i32}} : i64{lf}");
    let g_fn_ext = format!("  llvm.func @{g_sym}() -> i64{lf}");
    *existing_prefix = existing_prefix.replace(&g_ext, "").replace(&g_fn_ext, "");
    if !existing_prefix.contains(&format!("@{g_sym}(")) {
        let _ = writeln!(
            extra,
            "  llvm.func weak_odr unnamed_addr @{g_sym}() -> i64 {{"
        );
        emit_chained_slot_loads(extra, mod_cell, slot_path, "%rv");
        let _ = writeln!(extra, "    llvm.return %rv : i64");
        let _ = writeln!(extra, "  }}");
    }

    let p_sym = format!("olang_prim_{key}");
    let p_ext =
        format!("  llvm.mlir.global external @{p_sym}() {{addr_space = 0 : i32}} : i64{lf}");
    let p_fn_ext = format!("  llvm.func @{p_sym}(i64) -> i64{lf}");
    *existing_prefix = existing_prefix.replace(&p_ext, "").replace(&p_fn_ext, "");
    if !existing_prefix.contains(&format!("@{p_sym}(")) {
        let gc_attr = match gc_mode {
            GcRootLoweringMode::StatepointStackmaps => {
                " attributes {garbageCollector = \"statepoint-example\"}"
            }
            GcRootLoweringMode::ShadowStackFallback | GcRootLoweringMode::WasmLinearShadowStack => {
                ""
            }
        };
        let _ = writeln!(
            extra,
            "  llvm.func weak_odr unnamed_addr @{p_sym}(%a0: i64) -> i64{gc_attr} {{"
        );
        emit_chained_slot_loads(extra, mod_cell, slot_path, "%cl");
        let _ = writeln!(
            extra,
            "    %ds = llvm.call @caml_domain_state_ptr() : () -> !llvm.ptr"
        );
        match gc_mode {
            GcRootLoweringMode::StatepointStackmaps => {
                let _ = writeln!(extra, "    %clp = llvm.inttoptr %cl : i64 to !llvm.ptr<1>");
                let _ = writeln!(extra, "    %a0p = llvm.inttoptr %a0 : i64 to !llvm.ptr<1>");
                let _ = writeln!(
                    extra,
                    "    %rvp = llvm.call @olang_rt_apply1(%ds, %clp, %a0p) : (!llvm.ptr, !llvm.ptr<1>, !llvm.ptr<1>) -> !llvm.ptr<1>"
                );
                let _ = writeln!(extra, "    %rv = llvm.ptrtoint %rvp : !llvm.ptr<1> to i64");
            }
            GcRootLoweringMode::ShadowStackFallback | GcRootLoweringMode::WasmLinearShadowStack => {
                let _ = writeln!(
                    extra,
                    "    %rv = llvm.call @olang_rt_apply1(%ds, %cl, %a0) : (!llvm.ptr, i64, i64) -> i64"
                );
            }
        }
        let _ = writeln!(extra, "    llvm.return %rv : i64");
        let _ = writeln!(extra, "  }}");
    }
}

/// `WebAssembly` Harvard-architecture external function signature shape for address-taken symbols.
enum WasmExternFnShape {
    /// `() -> !llvm.ptr` (`@caml_domain_state_ptr`).
    ZeroToPtr,
    /// `(i32) -> i64` (`@caml_copy_int32`).
    I32ToI64,
    /// `(i64, ..N) -> i64` (`@olang_global_*`, `@olang_prim_*`, runtime helpers, and `N`-arg C externals).
    UniformI64ToI64(usize),
    /// `(i64, i64, !llvm.ptr) -> i64` (`@olang_rt_stdlib_prim`).
    StdlibPrim,
}

/// Extracts `(c_symbol -> arity)` from `oml.c_call_gc` operations inside `oml_spec`.
///
/// # Arguments
/// * `oml_spec` - Lowered `oml` [`MlirModuleSpec`].
///
/// # Returns
/// Map from external C function symbol name to its `i64` parameter count.
#[must_use]
pub fn extract_oml_c_call_arities(oml_spec: &MlirModuleSpec) -> BTreeMap<String, usize> {
    let mut arities = BTreeMap::new();
    for func in &oml_spec.functions {
        let mut sym_by_ssa: BTreeMap<u32, String> = BTreeMap::new();
        for blk in &func.blocks {
            for op in &blk.ops {
                if let OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    attrs,
                } = op
                {
                    if op_name == "builtin.unrealized_conversion_cast"
                        && let Some(res) = results.first()
                        && let Some((_, MlirAttr::Str(sym))) =
                            attrs.iter().find(|(k, _)| k == "sym_name")
                    {
                        sym_by_ssa.insert(res.id, sym.clone());
                    } else if op_name == "oml.c_call_gc"
                        && let Some(fn_val) = operands.get(1)
                        && let Some(sym) = sym_by_ssa.get(&fn_val.id)
                    {
                        arities.insert(sym.clone(), operands.len().saturating_sub(2));
                    }
                }
            }
        }
    }
    arities
}

/// Classifies whether an uninitialized external global stub `@sym` is actually a `WebAssembly` function symbol.
///
/// # Arguments
/// * `sym` - Top-level symbol name without `@`.
/// * `c_call_arities` - Optional `oml.c_call_gc` `(symbol -> arity)` map for user C externals.
///
/// # Returns
/// `Some(WasmExternFnShape)` for function symbols, or `None` for real data globals (`*_ops`, etc.).
fn classify_wasm_extern_fn_shape(
    sym: &str,
    c_call_arities: &BTreeMap<String, usize>,
) -> Option<WasmExternFnShape> {
    if sym.starts_with("olang_global_") {
        Some(WasmExternFnShape::UniformI64ToI64(0))
    } else if sym.starts_with("olang_prim_")
        || matches!(
            sym,
            "olang_rt_promote_shared"
                | "olang_rt_make_lazy"
                | "olang_rt_force_lazy"
                | "olang_rt_domain_spawn"
                | "olang_rt_domain_join"
                | "olang_rt_dls_get"
                | "caml_copy_int64"
                | "caml_copy_nativeint"
        )
    {
        Some(WasmExternFnShape::UniformI64ToI64(1))
    } else if sym == "olang_rt_stdlib_prim" {
        Some(WasmExternFnShape::StdlibPrim)
    } else if matches!(sym, "olang_rt_try_region" | "olang_rt_dls_set") {
        Some(WasmExternFnShape::UniformI64ToI64(2))
    } else if sym == "caml_hash" {
        Some(WasmExternFnShape::UniformI64ToI64(4))
    } else if sym == "caml_copy_int32" {
        Some(WasmExternFnShape::I32ToI64)
    } else if sym == "caml_domain_state_ptr" {
        Some(WasmExternFnShape::ZeroToPtr)
    } else {
        c_call_arities
            .get(sym)
            .copied()
            .map(WasmExternFnShape::UniformI64ToI64)
    }
}

/// Rewrites `llvm.mlir.global external @<fn>() ... : i64` stubs into `llvm.func` declarations in textual MLIR.
///
/// # Arguments
/// * `prefix` - Textual MLIR `llvm`-dialect module body prefix.
///
/// # Returns
/// Rewritten textual MLIR prefix with `WASM_SYMBOL_TYPE_FUNCTION`-compatible declarations.
fn rewrite_wasm_extern_fn_stubs_textual(prefix: &str) -> String {
    let empty_arities = BTreeMap::new();
    let lf = char::from(0x0A_u8);
    let mut out = String::with_capacity(prefix.len());
    for line in prefix.lines() {
        let trimmed = line.trim();
        let replaced = trimmed
            .strip_prefix("llvm.mlir.global external @")
            .and_then(|rest| rest.strip_suffix("() {addr_space = 0 : i32} : i64"))
            .and_then(|sym| {
                classify_wasm_extern_fn_shape(sym, &empty_arities).map(|shape| match shape {
                    WasmExternFnShape::ZeroToPtr => {
                        format!("  llvm.func @{sym}() -> !llvm.ptr")
                    }
                    WasmExternFnShape::I32ToI64 => {
                        format!("  llvm.func @{sym}(i32) -> i64")
                    }
                    WasmExternFnShape::StdlibPrim => {
                        format!("  llvm.func @{sym}(i64, i64, !llvm.ptr) -> i64")
                    }
                    WasmExternFnShape::UniformI64ToI64(n) => {
                        let params = vec!["i64"; n].join(", ");
                        format!("  llvm.func @{sym}({params}) -> i64")
                    }
                })
            });
        out.push_str(replaced.as_deref().unwrap_or(line));
        out.push(lf);
    }
    out
}

/// Converts uninitialized external `llvm.mlir.global` function placeholders into `llvm.func` declarations on Wasm.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `c_call_arities` - `(symbol -> arity)` map extracted from `oml.c_call_gc`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if external function declaration fails.
fn rewrite_wasm_extern_fn_stubs_in_memory(
    b: &LlvmDialectBuilder<'_>,
    gc_mode: GcRootLoweringMode,
    c_call_arities: &BTreeMap<String, usize>,
) -> OlangResult<()> {
    if gc_mode != GcRootLoweringMode::WasmLinearShadowStack {
        return Ok(());
    }
    let pre_syms = b.top_level_symbol_names();
    let mut candidates = Vec::new();
    for sym in pre_syms {
        if let Some(shape) = classify_wasm_extern_fn_shape(&sym, c_call_arities) {
            b.remove_external_global_stub(&sym);
            candidates.push((sym, shape));
        }
    }
    let post_syms = b.top_level_symbol_names();
    for (sym, shape) in candidates {
        if !post_syms.contains(&sym) {
            match shape {
                WasmExternFnShape::ZeroToPtr => b.declare_external_func(
                    &sym,
                    &[],
                    Some(b.ptr_type()),
                    GcLeafStatus::MayTriggerGc,
                )?,
                WasmExternFnShape::I32ToI64 => b.declare_external_func(
                    &sym,
                    &[b.i32_type()],
                    Some(b.i64_type()),
                    GcLeafStatus::MayTriggerGc,
                )?,
                WasmExternFnShape::StdlibPrim => b.declare_external_func(
                    &sym,
                    &[b.i64_type(), b.i64_type(), b.ptr_type()],
                    Some(b.i64_type()),
                    GcLeafStatus::MayTriggerGc,
                )?,
                WasmExternFnShape::UniformI64ToI64(n) => {
                    let params = vec![b.i64_type(); n];
                    b.declare_external_func(
                        &sym,
                        &params,
                        Some(b.i64_type()),
                        GcLeafStatus::MayTriggerGc,
                    )?;
                }
            }
        }
    }
    Ok(())
}

/// Appends `@olang_unit_mod_<U>`, `@<U>__init`, and `@olang_global_*` / `@olang_prim_*` `weak_odr`
/// dynamic slot wrappers directly onto an in-memory [`InMemoryModule`] without textual MLIR formatting.
///
/// # Arguments
/// * `session` - Shared [`PersistentMlirSession`] owning `module`.
/// * `module` - Base lowered [`InMemoryModule`] defining `@<U>__entry`.
/// * `unit_name` - Capitalized OCaml unit name (e.g. `"Stdlib"` or `"Counter"`).
/// * `slot_paths` - Ordered `(sanitized_key, field_index_chain)` pairs.
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `stackmap_sym` - Target-mangled `StackMap` section start symbol name.
///
/// # Returns
/// Re-verified [`InMemoryModule`] ready for direct LLVM IR translation.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if MLIR `llvm` dialect construction or verification fails.
pub fn append_unit_export_wrappers_in_memory<'c>(
    session: &'c PersistentMlirSession,
    module: InMemoryModule<'c>,
    unit_name: &str,
    slot_paths: &[(String, Vec<usize>)],
    gc_mode: GcRootLoweringMode,
    stackmap_sym: &str,
) -> OlangResult<InMemoryModule<'c>> {
    append_unit_export_wrappers_in_memory_with_c_calls(
        session,
        module,
        unit_name,
        (slot_paths, &BTreeMap::new()),
        gc_mode,
        stackmap_sym,
    )
}

/// Borrowed `(slot_paths, c_call_arities)` pair passed to [`append_unit_export_wrappers_in_memory_with_c_calls`].
pub type UnitWrapperExportsAndCCalls<'a> =
    (&'a [(String, Vec<usize>)], &'a BTreeMap<String, usize>);

/// Appends in-memory unit export wrappers while normalizing `WebAssembly` `oml.c_call_gc` function stubs.
///
/// # Arguments
/// * `session` - Shared [`PersistentMlirSession`] owning `module`.
/// * `module` - Base lowered [`InMemoryModule`] defining `@<U>__entry`.
/// * `unit_name` - Capitalized OCaml unit name.
/// * `slots_and_c_calls` - [`UnitWrapperExportsAndCCalls`] `(slot_paths, c_call_arities)` pair.
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `stackmap_sym` - Target-mangled `StackMap` section start symbol name.
///
/// # Returns
/// Re-verified [`InMemoryModule`] ready for direct LLVM IR translation.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if MLIR `llvm` dialect construction or verification fails.
pub fn append_unit_export_wrappers_in_memory_with_c_calls<'c>(
    session: &'c PersistentMlirSession,
    module: InMemoryModule<'c>,
    unit_name: &str,
    slots_and_c_calls: UnitWrapperExportsAndCCalls<'_>,
    gc_mode: GcRootLoweringMode,
    stackmap_sym: &str,
) -> OlangResult<InMemoryModule<'c>> {
    let (slot_paths, c_call_arities) = slots_and_c_calls;
    let unit_sym = sanitize_symbol(unit_name);
    let mod_cell = format!("olang_unit_mod_{unit_sym}");
    let entry_fn = format!("{unit_sym}__entry");
    let init_fn = format!("{unit_sym}__init");

    let mut last_path_by_san: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (san_key, path) in slot_paths {
        last_path_by_san.insert(san_key.clone(), path.clone());
    }
    let mut wrapper_specs: Vec<(String, Vec<usize>)> = Vec::new();
    for (san_slot, path) in last_path_by_san {
        wrapper_specs.push((format!("{unit_sym}_{san_slot}"), path.clone()));
        if unit_name == "Stdlib" && path.len() == 1 {
            wrapper_specs.push((san_slot, path));
        }
    }

    LlvmDialectBuilder::from_existing_module(session.context(), module).and_then(|b| {
        for (key, _) in &wrapper_specs {
            b.remove_external_global_stub(&format!("olang_global_{key}"));
            b.remove_external_global_stub(&format!("olang_prim_{key}"));
        }
        rewrite_wasm_extern_fn_stubs_in_memory(&b, gc_mode, c_call_arities)?;
        let existing = b.top_level_symbol_names();
        b.define_global_i64(
            &mod_cell,
            1,
            LlvmGlobalConfig {
                linkage: LlvmLinkage::External,
                mutability: LlvmGlobalMutability::Mutable,
                alignment: 0,
            },
        )
        .and_then(|()| {
            declare_unit_wrapper_externs(&b, &existing, stackmap_sym, &wrapper_specs, gc_mode)
        })
        .and_then(|()| {
            build_unit_init_fn_in_memory(
                &b,
                (&init_fn, &entry_fn, &mod_cell, stackmap_sym),
                gc_mode,
            )
        })
        .and_then(|()| {
            wrapper_specs.iter().try_for_each(|(key, path)| {
                build_slot_wrapper_pair_in_memory(
                    &b,
                    &existing,
                    (&mod_cell, &init_fn),
                    key,
                    path,
                    gc_mode,
                )
            })
        })
        .and_then(|()| b.finish_verified_module())
    })
}

/// Declares external runtime globals and helpers required by `@<U>__init` and slot wrappers when not already present.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `existing` - Top-level symbols already present in the module.
/// * `stackmap_sym` - Target-mangled `StackMap` symbol name.
/// * `wrapper_specs` - Exported `(wrapper_key, slot_path)` slice.
/// * `gc_mode` - Active [`GcRootLoweringMode`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if external declaration construction fails.
fn declare_unit_wrapper_externs(
    b: &LlvmDialectBuilder<'_>,
    existing: &BTreeSet<String>,
    stackmap_sym: &str,
    wrapper_specs: &[(String, Vec<usize>)],
    gc_mode: GcRootLoweringMode,
) -> OlangResult<()> {
    let step_sm = match gc_mode {
        GcRootLoweringMode::StatepointStackmaps
            if !stackmap_sym.is_empty() && stackmap_sym != "_LLVM_StackMaps" =>
        {
            let s1 = if existing.contains(stackmap_sym) {
                Ok(())
            } else {
                b.declare_external_global(stackmap_sym, b.i8_type(), LlvmGlobalMutability::Constant)
            };
            s1.and_then(|()| {
                if existing.contains("olang_rt_register_llvm_stackmaps") {
                    Ok(())
                } else {
                    b.declare_external_func(
                        "olang_rt_register_llvm_stackmaps",
                        &[b.ptr_type()],
                        None,
                        GcLeafStatus::MayTriggerGc,
                    )
                }
            })
        }
        GcRootLoweringMode::StatepointStackmaps
        | GcRootLoweringMode::ShadowStackFallback
        | GcRootLoweringMode::WasmLinearShadowStack => Ok(()),
    };
    step_sm
        .and_then(|()| {
            if existing.contains("caml_register_global_root") {
                Ok(())
            } else {
                b.declare_external_func(
                    "caml_register_global_root",
                    &[b.ptr_type()],
                    None,
                    GcLeafStatus::MayTriggerGc,
                )
            }
        })
        .and_then(|()| {
            if wrapper_specs.is_empty() {
                return Ok(());
            }
            let s_ds = if existing.contains("caml_domain_state_ptr") {
                Ok(())
            } else {
                b.declare_external_func(
                    "caml_domain_state_ptr",
                    &[],
                    Some(b.ptr_type()),
                    GcLeafStatus::MayTriggerGc,
                )
            };
            s_ds.and_then(|()| {
                if existing.contains("olang_rt_apply1") {
                    Ok(())
                } else {
                    let val_ty = match gc_mode {
                        GcRootLoweringMode::StatepointStackmaps => b.gc_ptr_type(),
                        GcRootLoweringMode::ShadowStackFallback
                        | GcRootLoweringMode::WasmLinearShadowStack => b.i64_type(),
                    };
                    b.declare_external_func(
                        "olang_rt_apply1",
                        &[b.ptr_type(), val_ty, val_ty],
                        Some(val_ty),
                        GcLeafStatus::MayTriggerGc,
                    )
                }
            })
        })
}

/// Emits the cold first-time initialization block (`run_blk`) inside `@<U>__init`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `run_blk` - Cold initialization [`MlirBlock`].
/// * `syms` - `(entry_fn, stackmap_sym)` symbol names.
/// * `ptrs` - `(ds, cell)` runtime domain-state and `@olang_unit_mod_<U>` pointer values.
/// * `gc_mode` - Active [`GcRootLoweringMode`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if instruction construction fails.
fn populate_unit_init_run_block<'c, 'b>(
    b: &LlvmDialectBuilder<'c>,
    run_blk: &'b MlirBlock<'c>,
    syms: (&str, &str),
    ptrs: (MlirValue<'c, 'b>, MlirValue<'c, 'b>),
    gc_mode: GcRootLoweringMode,
) -> OlangResult<()> {
    let (entry_fn, stackmap_sym) = syms;
    let (ds, cell) = ptrs;
    let reg_sm = match gc_mode {
        GcRootLoweringMode::StatepointStackmaps
            if !stackmap_sym.is_empty() && stackmap_sym != "_LLVM_StackMaps" =>
        {
            b.addressof_global(run_blk, stackmap_sym, b.ptr_type())
                .and_then(|sm| {
                    b.call_direct(
                        run_blk,
                        "olang_rt_register_llvm_stackmaps",
                        &[sm],
                        None,
                        LlvmTailKind::None,
                    )
                    .map(|_| ())
                })
        }
        GcRootLoweringMode::StatepointStackmaps
        | GcRootLoweringMode::ShadowStackFallback
        | GcRootLoweringMode::WasmLinearShadowStack => Ok(()),
    };
    reg_sm
        .and_then(|()| {
            b.call_direct(
                run_blk,
                "caml_register_global_root",
                &[cell],
                None,
                LlvmTailKind::None,
            )
        })
        .and_then(|_| match gc_mode {
            GcRootLoweringMode::StatepointStackmaps => b
                .call_direct(
                    run_blk,
                    entry_fn,
                    &[ds],
                    Some(b.gc_ptr_type()),
                    LlvmTailKind::None,
                )
                .and_then(|mp_opt| b.ptrtoint(run_blk, mp_opt.unwrap_or(ds), b.i64_type())),
            GcRootLoweringMode::ShadowStackFallback | GcRootLoweringMode::WasmLinearShadowStack => {
                b.call_direct(
                    run_blk,
                    entry_fn,
                    &[ds],
                    Some(b.i64_type()),
                    LlvmTailKind::None,
                )
                .and_then(|m_opt| b.const_i64(run_blk, 1).map(|fb| m_opt.unwrap_or(fb)))
            }
        })
        .and_then(|mod_val| {
            b.store_typed(run_blk, mod_val, cell, 0)
                .and_then(|()| b.return_val(run_blk, mod_val))
        })
}

/// Emits `@<U>__init(%ds: !llvm.ptr) -> i64` directly into `b`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `syms` - `(init_fn, entry_fn, mod_cell, stackmap_sym)` symbol tuple.
/// * `gc_mode` - Active [`GcRootLoweringMode`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if function body construction fails.
fn build_unit_init_fn_in_memory(
    b: &LlvmDialectBuilder<'_>,
    syms: (&str, &str, &str, &str),
    gc_mode: GcRootLoweringMode,
) -> OlangResult<()> {
    let (init_fn, entry_fn, mod_cell, stackmap_sym) = syms;
    let loc = MlirLocation::unknown(b.context());
    let region = MlirRegion::new();
    let entry_blk = region.append_block(MlirBlock::new(&[(b.ptr_type(), loc)]));
    let done_blk = region.append_block(MlirBlock::new(&[]));
    let run_blk = region.append_block(MlirBlock::new(&[]));
    extract_first_block_arg(&entry_blk)
        .and_then(|ds| {
            b.addressof_global(&entry_blk, mod_cell, b.ptr_type())
                .and_then(|cell| {
                    b.load_typed(&entry_blk, cell, b.i64_type(), 0)
                        .and_then(|cur| {
                            b.const_i64(&entry_blk, 1)
                                .and_then(|one| {
                                    b.icmp(&entry_blk, LlvmIcmpPred::Eq, cur, one).and_then(
                                        |uninit| {
                                            b.cond_br(
                                                &entry_blk,
                                                uninit,
                                                (&run_blk, &done_blk),
                                                (&[], &[]),
                                                None,
                                            )
                                        },
                                    )
                                })
                                .and_then(|()| b.return_val(&done_blk, cur))
                        })
                        .and_then(|()| {
                            populate_unit_init_run_block(
                                b,
                                &run_blk,
                                (entry_fn, stackmap_sym),
                                (ds, cell),
                                gc_mode,
                            )
                        })
                })
        })
        .and_then(|()| {
            let init_cfg = LlvmFuncConfig {
                gc_strategy: func_gc_strategy(gc_mode),
                ..LlvmFuncConfig::default()
            };
            b.define_func(
                init_fn,
                &[b.ptr_type()],
                Some(b.i64_type()),
                init_cfg,
                region,
            )
        })
}

/// Maps [`GcRootLoweringMode`] to [`LlvmFuncGcStrategy`] for generated unit wrapper functions.
///
/// # Arguments
/// * `gc_mode` - Active [`GcRootLoweringMode`].
///
/// # Returns
/// [`LlvmFuncGcStrategy::StatepointExample`] under statepoints, or [`LlvmFuncGcStrategy::None`] otherwise.
const fn func_gc_strategy(gc_mode: GcRootLoweringMode) -> LlvmFuncGcStrategy {
    match gc_mode {
        GcRootLoweringMode::StatepointStackmaps => LlvmFuncGcStrategy::StatepointExample,
        GcRootLoweringMode::ShadowStackFallback | GcRootLoweringMode::WasmLinearShadowStack => {
            LlvmFuncGcStrategy::None
        }
    }
}

/// Emits lazy unit-initialization check plus chained `getelementptr` + `load` instructions
/// reading `slot_path` from `@<mod_cell>` inside `cont_blk`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `blks` - `(entry_blk, lazy_init_blk, cont_blk)` blocks inside the wrapper function region.
/// * `unit_syms` - `(mod_cell, init_fn)` symbol names.
/// * `slot_path` - Sequence of 0-based module word indices.
///
/// # Returns
/// Loaded slot `i64` [`MlirValue`] inside `cont_blk`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if instruction construction fails.
fn build_chained_slot_loads_in_memory<'c, 'b>(
    b: &LlvmDialectBuilder<'c>,
    blks: (&'b MlirBlock<'c>, &'b MlirBlock<'c>, &'b MlirBlock<'c>),
    unit_syms: (&str, &str),
    slot_path: &[usize],
) -> OlangResult<MlirValue<'c, 'b>> {
    let (entry_blk, init_blk, cont_blk) = blks;
    let (mod_cell, init_fn) = unit_syms;
    b.addressof_global(entry_blk, mod_cell, b.ptr_type())
        .and_then(|cp| {
            b.load_typed(entry_blk, cp, b.i64_type(), 0).and_then(|mv| {
                b.const_i64(entry_blk, 1).and_then(|one| {
                    b.icmp(entry_blk, LlvmIcmpPred::Eq, mv, one)
                        .and_then(|need_init| {
                            b.cond_br(
                                entry_blk,
                                need_init,
                                (init_blk, cont_blk),
                                (&[], &[mv]),
                                Some((1, 2000)),
                            )
                        })
                        .and_then(|()| {
                            b.call_direct(
                                init_blk,
                                "caml_domain_state_ptr",
                                &[],
                                Some(b.ptr_type()),
                                LlvmTailKind::None,
                            )
                            .and_then(|ds_opt| {
                                b.call_direct(
                                    init_blk,
                                    init_fn,
                                    &[ds_opt.unwrap_or(cp)],
                                    Some(b.i64_type()),
                                    LlvmTailKind::None,
                                )
                            })
                            .and_then(|inited_opt| {
                                b.br(init_blk, cont_blk, &[inited_opt.unwrap_or(one)])
                            })
                        })
                })
            })
        })
        .and_then(|()| extract_first_block_arg(cont_blk))
        .and_then(|mv0| {
            slot_path.iter().try_fold(mv0, |cur_val, &slot_idx| {
                let idx_i64 = i64::try_from(slot_idx).unwrap_or(0);
                b.inttoptr(cont_blk, cur_val, b.ptr_type()).and_then(|mp| {
                    b.const_i64(cont_blk, idx_i64)
                        .and_then(|idx_v| {
                            b.gep_i64(cont_blk, mp, &[idx_v], LlvmGepBounds::Unchecked)
                        })
                        .and_then(|fp| b.load_typed(cont_blk, fp, b.i64_type(), 0))
                })
            })
        })
}

/// Links a 1-slot `CamlRootsBlock` (`rb`, whose slot `rb[8]` already holds `%a0`) onto
/// `ds[9]` (`CamlDomainState::local_roots`) across `@<U>__init(%ds)` inside `init_blk`, then unlinks it.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `init_blk` - Cold lazy-initialization [`MlirBlock`].
/// * `cont_blk` - Continuation [`MlirBlock`] receiving the initialized module word.
/// * `init_fn` - Target `@<U>__init` symbol name.
/// * `ptrs` - `(rb, slot0_ptr, fallback_ptr)` pointers from `entry_blk`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if instruction construction fails.
fn populate_shadow_rooted_init_block_in_memory<'c, 'b>(
    b: &LlvmDialectBuilder<'c>,
    init_blk: &'b MlirBlock<'c>,
    cont_blk: &'b MlirBlock<'c>,
    init_fn: &str,
    ptrs: (MlirValue<'c, 'b>, MlirValue<'c, 'b>, MlirValue<'c, 'b>),
) -> OlangResult<()> {
    let (rb, slot0_ptr, fallback_ptr) = ptrs;
    b.call_direct(
        init_blk,
        "caml_domain_state_ptr",
        &[],
        Some(b.ptr_type()),
        LlvmTailKind::None,
    )
    .and_then(|ds_opt| {
        let ds = ds_opt.unwrap_or(fallback_ptr);
        b.const_i64(init_blk, 9).and_then(|nine| {
            b.gep_i64(init_blk, ds, &[nine], LlvmGepBounds::InBounds)
                .and_then(|lr_slot| {
                    b.load_typed(init_blk, lr_slot, b.i64_type(), 0)
                        .and_then(|prev_lr| {
                            b.store_typed(init_blk, prev_lr, rb, 8)
                                .and_then(|()| b.const_i64(init_blk, 1))
                                .and_then(|one| {
                                    b.const_i64(init_blk, 0).and_then(|zero| {
                                        [
                                            (1_i64, one),
                                            (2, one),
                                            (4, zero),
                                            (5, zero),
                                            (6, zero),
                                            (7, zero),
                                        ]
                                        .into_iter()
                                        .try_fold((), |(), (idx, wv)| {
                                            b.const_i64(init_blk, idx)
                                                .and_then(|iv| {
                                                    b.gep_i64(
                                                        init_blk,
                                                        rb,
                                                        &[iv],
                                                        LlvmGepBounds::InBounds,
                                                    )
                                                })
                                                .and_then(|wp| b.store_typed(init_blk, wv, wp, 8))
                                        })
                                        .and_then(|()| {
                                            b.ptrtoint(init_blk, slot0_ptr, b.i64_type())
                                        })
                                        .and_then(|s0_i64| {
                                            b.const_i64(init_blk, 3)
                                                .and_then(|three| {
                                                    b.gep_i64(
                                                        init_blk,
                                                        rb,
                                                        &[three],
                                                        LlvmGepBounds::InBounds,
                                                    )
                                                })
                                                .and_then(|t0_p| {
                                                    b.store_typed(init_blk, s0_i64, t0_p, 8)
                                                })
                                        })
                                        .and_then(|()| b.ptrtoint(init_blk, rb, b.i64_type()))
                                        .and_then(|rb_i64| {
                                            b.store_typed(init_blk, rb_i64, lr_slot, 0)
                                        })
                                        .and_then(|()| {
                                            b.call_direct(
                                                init_blk,
                                                init_fn,
                                                &[ds],
                                                Some(b.i64_type()),
                                                LlvmTailKind::None,
                                            )
                                        })
                                        .and_then(
                                            |inited_opt| {
                                                b.store_typed(init_blk, prev_lr, lr_slot, 0)
                                                    .and_then(|()| {
                                                        b.br(
                                                            init_blk,
                                                            cont_blk,
                                                            &[inited_opt.unwrap_or(one)],
                                                        )
                                                    })
                                            },
                                        )
                                    })
                                })
                        })
                })
        })
    })
}

/// Emits lazy unit initialization and chained `slot_path` loads for `@olang_prim_<key>` under
/// `ShadowStackFallback` / `WasmLinearShadowStack`, rooting `%a0` in a 1-slot `CamlRootsBlock` across `@<U>__init`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `blks` - `(p_entry, p_init, p_cont)` basic blocks of `@olang_prim_<key>`.
/// * `unit_syms` - `(mod_cell, init_fn)` symbol names.
/// * `slot_path` - Sequence of 0-based module word indices.
/// * `a0` - Incoming `i64` argument to `@olang_prim_<key>`.
///
/// # Returns
/// Pair `(closure_word, relocated_a0_word)` inside `p_cont`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if instruction construction fails.
fn build_shadow_rooted_prim_loads_in_memory<'c, 'b>(
    b: &LlvmDialectBuilder<'c>,
    blks: (&'b MlirBlock<'c>, &'b MlirBlock<'c>, &'b MlirBlock<'c>),
    unit_syms: (&str, &str),
    slot_path: &[usize],
    a0: MlirValue<'c, 'b>,
) -> OlangResult<(MlirValue<'c, 'b>, MlirValue<'c, 'b>)> {
    let (entry_blk, init_blk, cont_blk) = blks;
    let (mod_cell, init_fn) = unit_syms;
    b.const_i64(entry_blk, 9)
        .and_then(|nine| b.alloca_array(entry_blk, b.i64_type(), nine, 8))
        .and_then(|rb| {
            b.const_i64(entry_blk, 8)
                .and_then(|eight| b.gep_i64(entry_blk, rb, &[eight], LlvmGepBounds::InBounds))
                .and_then(|slot0_ptr| {
                    b.store_typed(entry_blk, a0, slot0_ptr, 8)
                        .and_then(|()| b.addressof_global(entry_blk, mod_cell, b.ptr_type()))
                        .and_then(|cp| {
                            b.load_typed(entry_blk, cp, b.i64_type(), 0).and_then(|mv| {
                                b.const_i64(entry_blk, 1).and_then(|one| {
                                    b.icmp(entry_blk, LlvmIcmpPred::Eq, mv, one)
                                        .and_then(|need_init| {
                                            b.cond_br(
                                                entry_blk,
                                                need_init,
                                                (init_blk, cont_blk),
                                                (&[], &[mv]),
                                                Some((1, 2000)),
                                            )
                                        })
                                        .and_then(|()| {
                                            populate_shadow_rooted_init_block_in_memory(
                                                b,
                                                init_blk,
                                                cont_blk,
                                                init_fn,
                                                (rb, slot0_ptr, cp),
                                            )
                                        })
                                })
                            })
                        })
                        .and_then(|()| extract_first_block_arg(cont_blk))
                        .and_then(|mv0| {
                            slot_path.iter().try_fold(mv0, |cur_val, &slot_idx| {
                                let idx_i64 = i64::try_from(slot_idx).unwrap_or(0);
                                b.inttoptr(cont_blk, cur_val, b.ptr_type()).and_then(|mp| {
                                    b.const_i64(cont_blk, idx_i64)
                                        .and_then(|idx_v| {
                                            b.gep_i64(
                                                cont_blk,
                                                mp,
                                                &[idx_v],
                                                LlvmGepBounds::Unchecked,
                                            )
                                        })
                                        .and_then(|fp| b.load_typed(cont_blk, fp, b.i64_type(), 0))
                                })
                            })
                        })
                        .and_then(|cl| {
                            b.load_typed(cont_blk, slot0_ptr, b.i64_type(), 8)
                                .map(|live_a0| (cl, live_a0))
                        })
                })
        })
}

/// Populates the body of `@olang_prim_<key>(%a0: i64) -> i64`, rooting `%a0` across lazy `@<U>__init`
/// under both `StatepointStackmaps` (`!llvm.ptr<1>`) and `ShadowStackFallback` / `WasmLinearShadowStack`
/// (`CamlRootsBlock`) so first-time module initialization minor GCs relocate `%a0`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `blks` - `(p_entry, p_init, p_cont)` basic blocks of `@olang_prim_<key>`.
/// * `unit_syms` - `(mod_cell, init_fn)` symbol names.
/// * `slot_path` - Sequence of 0-based module word indices.
/// * `gc_mode` - Active [`GcRootLoweringMode`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if instruction construction fails.
fn populate_prim_slot_wrapper_in_memory<'c, 'b>(
    b: &LlvmDialectBuilder<'c>,
    blks: (&'b MlirBlock<'c>, &'b MlirBlock<'c>, &'b MlirBlock<'c>),
    unit_syms: (&str, &str),
    slot_path: &[usize],
    gc_mode: GcRootLoweringMode,
) -> OlangResult<()> {
    let (p_entry, p_init, p_cont) = blks;
    extract_first_block_arg(p_entry).and_then(|a0| match gc_mode {
        GcRootLoweringMode::StatepointStackmaps => b
            .inttoptr(p_entry, a0, b.gc_ptr_type())
            .and_then(|arg_val| {
                build_chained_slot_loads_in_memory(
                    b,
                    (p_entry, p_init, p_cont),
                    unit_syms,
                    slot_path,
                )
                .and_then(|cl| {
                    b.call_direct(
                        p_cont,
                        "caml_domain_state_ptr",
                        &[],
                        Some(b.ptr_type()),
                        LlvmTailKind::None,
                    )
                    .and_then(|ds_opt| {
                        b.inttoptr(p_cont, cl, b.ptr_type())
                            .map(|fb_ptr| ds_opt.unwrap_or(fb_ptr))
                    })
                    .and_then(|ds| {
                        b.inttoptr(p_cont, cl, b.gc_ptr_type()).and_then(|clp| {
                            b.call_direct(
                                p_cont,
                                "olang_rt_apply1",
                                &[ds, clp, arg_val],
                                Some(b.gc_ptr_type()),
                                LlvmTailKind::None,
                            )
                            .and_then(|rvp_opt| {
                                b.ptrtoint(p_cont, rvp_opt.unwrap_or(clp), b.i64_type())
                            })
                        })
                    })
                    .and_then(|rv| b.return_val(p_cont, rv))
                })
            }),
        GcRootLoweringMode::ShadowStackFallback | GcRootLoweringMode::WasmLinearShadowStack => {
            build_shadow_rooted_prim_loads_in_memory(
                b,
                (p_entry, p_init, p_cont),
                unit_syms,
                slot_path,
                a0,
            )
            .and_then(|(cl, arg_val)| {
                b.call_direct(
                    p_cont,
                    "caml_domain_state_ptr",
                    &[],
                    Some(b.ptr_type()),
                    LlvmTailKind::None,
                )
                .and_then(|ds_opt| {
                    b.inttoptr(p_cont, cl, b.ptr_type())
                        .map(|fb_ptr| ds_opt.unwrap_or(fb_ptr))
                })
                .and_then(|ds| {
                    b.call_direct(
                        p_cont,
                        "olang_rt_apply1",
                        &[ds, cl, arg_val],
                        Some(b.i64_type()),
                        LlvmTailKind::None,
                    )
                    .map(|rv_opt| rv_opt.unwrap_or(cl))
                })
                .and_then(|rv| b.return_val(p_cont, rv))
            })
        }
    })
}

/// Emits `weak_odr unnamed_addr` `@olang_global_<key>()` and `@olang_prim_<key>(%a0)` into `b`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `existing` - Pre-existing top-level symbols in the module.
/// * `unit_syms` - `(mod_cell, init_fn)` symbol names.
/// * `key` - Sanitized exported wrapper symbol suffix.
/// * `slot_path` - Sequence of 0-based module word indices.
/// * `gc_mode` - Active [`GcRootLoweringMode`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if wrapper function construction fails.
fn build_slot_wrapper_pair_in_memory(
    b: &LlvmDialectBuilder<'_>,
    existing: &BTreeSet<String>,
    unit_syms: (&str, &str),
    key: &str,
    slot_path: &[usize],
    gc_mode: GcRootLoweringMode,
) -> OlangResult<()> {
    let loc = MlirLocation::unknown(b.context());
    let weak_cfg = LlvmFuncConfig {
        linkage: LlvmLinkage::WeakOdr,
        gc_strategy: func_gc_strategy(gc_mode),
        ..LlvmFuncConfig::default()
    };
    let g_sym = format!("olang_global_{key}");
    let step_g = if existing.contains(&g_sym) {
        Ok(())
    } else {
        let g_reg = MlirRegion::new();
        let g_entry = g_reg.append_block(MlirBlock::new(&[]));
        let g_init = g_reg.append_block(MlirBlock::new(&[]));
        let g_cont = g_reg.append_block(MlirBlock::new(&[(b.i64_type(), loc)]));
        build_chained_slot_loads_in_memory(b, (&g_entry, &g_init, &g_cont), unit_syms, slot_path)
            .and_then(|rv| b.return_val(&g_cont, rv))
            .and_then(|()| b.define_func(&g_sym, &[], Some(b.i64_type()), weak_cfg, g_reg))
    };

    let p_sym = format!("olang_prim_{key}");
    step_g.and_then(|()| {
        if existing.contains(&p_sym) {
            return Ok(());
        }
        let p_reg = MlirRegion::new();
        let p_entry = p_reg.append_block(MlirBlock::new(&[(b.i64_type(), loc)]));
        let p_init = p_reg.append_block(MlirBlock::new(&[]));
        let p_cont = p_reg.append_block(MlirBlock::new(&[(b.i64_type(), loc)]));
        populate_prim_slot_wrapper_in_memory(
            b,
            (&p_entry, &p_init, &p_cont),
            unit_syms,
            slot_path,
            gc_mode,
        )
        .and_then(|()| b.define_func(&p_sym, &[b.i64_type()], Some(b.i64_type()), weak_cfg, p_reg))
    })
}

/// Extracts argument `0` of `blk` as an [`MlirValue`], returning [`olang_error::OlangError::LlvmDialectBuild`] when absent.
///
/// # Arguments
/// * `blk` - Target [`MlirBlock`].
///
/// # Returns
/// First block argument [`MlirValue`].
///
/// # Errors
/// Returns [`olang_error::OlangError::LlvmDialectBuild`] if `blk` has zero arguments.
pub fn extract_first_block_arg<'c, 'b>(blk: &'b MlirBlock<'c>) -> OlangResult<MlirValue<'c, 'b>> {
    match blk.argument(0) {
        Ok(arg) => Ok(MlirValue::from(arg)),
        Err(err) => Err(olang_error::OlangError::LlvmDialectBuild {
            operation: String::from("Block::argument"),
            reason: err.to_string(),
        }),
    }
}

/// Synthesizes the standalone MLIR `llvm`-dialect startup module defining `@olang_program_entry` and `@main`
/// using the Mach-O `StackMap` symbol convention (`_LLVM_StackMaps`).
///
/// # Arguments
/// * `linked_units` - Ordered `stdlib` and user units to initialize.
/// * `stdlib_mode` - Whether `Stdlib.do_at_exit ()` should be invoked upon normal termination.
///
/// # Returns
/// Textual MLIR `llvm`-dialect module source.
#[must_use]
pub fn synthesize_startup_llvm_mlir(
    linked_units: &[LinkedUnitSpec],
    stdlib_mode: StdlibLinkMode,
) -> String {
    synthesize_startup_llvm_mlir_with_stackmap_sym(linked_units, stdlib_mode, "_LLVM_StackMaps")
}

/// Synthesizes the standalone MLIR `llvm`-dialect startup module for `triple`, emitting a weak
/// 16-byte empty `StackMap` v3 fallback symbol and registering it inside `@olang_program_entry`.
///
/// # Arguments
/// * `linked_units` - Ordered `stdlib` and user units to initialize.
/// * `stdlib_mode` - Whether `Stdlib.do_at_exit ()` should be invoked upon normal termination.
/// * `triple` - Target [`TargetTriple`] selecting `_LLVM_StackMaps` vs `__LLVM_StackMaps`.
///
/// # Returns
/// Textual MLIR `llvm`-dialect module source.
#[must_use]
pub fn synthesize_startup_llvm_mlir_for_target(
    linked_units: &[LinkedUnitSpec],
    stdlib_mode: StdlibLinkMode,
    triple: &TargetTriple,
) -> String {
    synthesize_startup_llvm_mlir_for_target_with_subsystems(
        linked_units,
        stdlib_mode,
        triple,
        &RtOptionalSubsystem::ALL,
    )
}

/// Synthesizes the standalone MLIR `llvm`-dialect startup module for `triple` enabling only
/// `enabled_subsystems` so unused `olang-rt` optional subsystems dead-strip cleanly at link time.
///
/// # Arguments
/// * `linked_units` - Ordered `stdlib` and user units to initialize.
/// * `stdlib_mode` - Whether `Stdlib.do_at_exit ()` should be invoked upon normal termination.
/// * `triple` - Target [`TargetTriple`] selecting `_LLVM_StackMaps`, `__LLVM_StackMaps`, or `""`.
/// * `enabled_subsystems` - Optional `olang-rt` FFI subsystems enabled before unit initialization.
///
/// # Returns
/// Textual MLIR `llvm`-dialect module source.
#[must_use]
pub fn synthesize_startup_llvm_mlir_for_target_with_subsystems(
    linked_units: &[LinkedUnitSpec],
    stdlib_mode: StdlibLinkMode,
    triple: &TargetTriple,
    enabled_subsystems: &[RtOptionalSubsystem],
) -> String {
    synthesize_startup_llvm_mlir_with_subsystems(
        linked_units,
        stdlib_mode,
        stackmap_symbol_for_triple(triple),
        enabled_subsystems,
    )
}

/// Emits per-unit `@olang_frametable_<sym>` (when [`FrametableRegistrationMode::ShadowStackTable`])
/// and `@<unit_sym>__init` external declarations into `out`.
///
/// # Arguments
/// * `out` - Output MLIR text buffer.
/// * `linked_units` - Ordered linked units.
fn emit_startup_unit_decls(out: &mut String, linked_units: &[LinkedUnitSpec]) {
    for u in linked_units {
        match u.frametable_mode {
            FrametableRegistrationMode::ShadowStackTable => {
                let _ = writeln!(
                    out,
                    "  llvm.mlir.global external constant @olang_frametable_{}() {{addr_space = 0 : i32}} : i64",
                    u.frametable_sym
                );
            }
            FrametableRegistrationMode::OmitUnderStatepoints => {}
        }
        let _ = writeln!(out, "  llvm.func @{}__init(!llvm.ptr) -> i64", u.unit_sym);
    }
}

/// Emits legacy `@olang_rt_register_unit_frametable` calls inside `@main` for units using
/// [`FrametableRegistrationMode::ShadowStackTable`].
///
/// # Arguments
/// * `out` - Output MLIR text buffer.
/// * `linked_units` - Ordered linked units.
fn emit_main_frametable_registrations(out: &mut String, linked_units: &[LinkedUnitSpec]) {
    for (idx, u) in linked_units.iter().enumerate() {
        match u.frametable_mode {
            FrametableRegistrationMode::ShadowStackTable => {
                let uid = idx.saturating_add(1);
                let _ = writeln!(out, "    %uid{idx} = llvm.mlir.constant({uid} : i64) : i64");
                let _ = writeln!(
                    out,
                    "    %ft{idx} = llvm.mlir.addressof @olang_frametable_{} : !llvm.ptr",
                    u.frametable_sym
                );
                let _ = writeln!(
                    out,
                    "    llvm.call @olang_rt_register_unit_frametable(%uid{idx}, %ft{idx}) : (i64, !llvm.ptr) -> ()"
                );
            }
            FrametableRegistrationMode::OmitUnderStatepoints => {}
        }
    }
}

/// Synthesizes `@olang_program_entry` and `@main` parameterized by `stackmap_sym`.
///
/// # Arguments
/// * `linked_units` - Ordered `stdlib` and user units to initialize.
/// * `stdlib_mode` - Whether `Stdlib.do_at_exit ()` should be invoked upon normal termination.
/// * `stackmap_sym` - Target-mangled `StackMap` start symbol (`"_LLVM_StackMaps"` or `"__LLVM_StackMaps"`).
///
/// # Returns
/// Textual MLIR `llvm`-dialect module source.
fn synthesize_startup_llvm_mlir_with_stackmap_sym(
    linked_units: &[LinkedUnitSpec],
    stdlib_mode: StdlibLinkMode,
    stackmap_sym: &str,
) -> String {
    synthesize_startup_llvm_mlir_with_subsystems(
        linked_units,
        stdlib_mode,
        stackmap_sym,
        &RtOptionalSubsystem::ALL,
    )
}

/// Emits external `llvm.mlir.global` and `llvm.func` runtime declarations into `out`.
///
/// # Arguments
/// * `out` - Mutable textual MLIR buffer.
/// * `stackmap_sym` - Target-mangled `StackMap` start symbol.
/// * `has_shadow_stack` - Whether exact shadow-stack GC registration is active.
/// * `has_stdlib` - Whether `Stdlib.do_at_exit` should be declared.
/// * `enabled_subsystems` - Enabled `olang-rt` optional FFI subsystems.
fn emit_startup_runtime_decls(
    out: &mut String,
    stackmap_sym: &str,
    has_shadow_stack: bool,
    has_stdlib: bool,
    enabled_subsystems: &[RtOptionalSubsystem],
) {
    if stackmap_sym == "__LLVM_StackMaps" {
        let _ = writeln!(
            out,
            "  llvm.mlir.global external constant @__olang_stackmaps_start(dense<[3, 0]> : tensor<2xi64>) {{addr_space = 0 : i32, alignment = 8 : i64, section = \".llvm_stackmaps\"}} : !llvm.array<2 x i64>"
        );
    }
    if !stackmap_sym.is_empty() {
        let _ = writeln!(
            out,
            "  llvm.mlir.global external constant @{stackmap_sym}() {{addr_space = 0 : i32}} : i8"
        );
    }
    let _ = writeln!(out, "  llvm.func @olang_rt_init_argv(i32, !llvm.ptr)");
    if !stackmap_sym.is_empty() {
        let _ = writeln!(
            out,
            "  llvm.func @olang_rt_register_llvm_stackmaps(!llvm.ptr)"
        );
    }
    if has_shadow_stack {
        let _ = writeln!(out, "  llvm.func @olang_rt_enable_exact_shadow_stack_gc()");
        let _ = writeln!(
            out,
            "  llvm.func @olang_rt_register_unit_frametable(i64, !llvm.ptr)"
        );
    }
    for subsys in enabled_subsystems {
        let _ = writeln!(out, "  llvm.func @{}()", subsys.enable_symbol_name());
    }
    let _ = writeln!(out, "  llvm.func @olang_rt_run_main(!llvm.ptr) -> i32");
    if has_stdlib {
        let _ = writeln!(out, "  llvm.func @olang_prim_Stdlib_do_at_exit(i64) -> i64");
    }
}

/// Synthesizes `@olang_program_entry` and `@main` startup MLIR with explicit optional subsystems.
///
/// # Arguments
/// * `linked_units` - Ordered linked compilation units.
/// * `stdlib_mode` - [`StdlibLinkMode`].
/// * `stackmap_sym` - Target-mangled `StackMap` start symbol (`"_LLVM_StackMaps"`, `"__LLVM_StackMaps"`, or `""`).
/// * `enabled_subsystems` - Optional `olang-rt` FFI subsystems enabled inside `@olang_program_entry`.
///
/// # Returns
/// Textual MLIR `llvm`-dialect module source.
fn synthesize_startup_llvm_mlir_with_subsystems(
    linked_units: &[LinkedUnitSpec],
    stdlib_mode: StdlibLinkMode,
    stackmap_sym: &str,
    enabled_subsystems: &[RtOptionalSubsystem],
) -> String {
    let mut out = String::from("module {\n");
    let has_shadow_stack = linked_units
        .iter()
        .any(|u| u.frametable_mode == FrametableRegistrationMode::ShadowStackTable);
    let has_stdlib = stdlib_mode == StdlibLinkMode::LinkStdlib
        && linked_units.iter().any(|u| u.unit_name == "Stdlib");
    emit_startup_runtime_decls(
        &mut out,
        stackmap_sym,
        has_shadow_stack,
        has_stdlib,
        enabled_subsystems,
    );

    emit_startup_unit_decls(&mut out, linked_units);

    let _ = writeln!(
        out,
        "  llvm.func @olang_program_entry(%ds: !llvm.ptr) -> i64 {{"
    );
    if !stackmap_sym.is_empty() {
        let _ = writeln!(
            out,
            "    %sm_base = llvm.mlir.addressof @{stackmap_sym} : !llvm.ptr"
        );
        let _ = writeln!(
            out,
            "    llvm.call @olang_rt_register_llvm_stackmaps(%sm_base) : (!llvm.ptr) -> ()"
        );
    }
    if has_shadow_stack {
        let _ = writeln!(
            out,
            "    llvm.call @olang_rt_enable_exact_shadow_stack_gc() : () -> ()"
        );
    }
    for subsys in enabled_subsystems {
        let _ = writeln!(
            out,
            "    llvm.call @{}() : () -> ()",
            subsys.enable_symbol_name()
        );
    }
    for (idx, u) in linked_units.iter().enumerate() {
        let _ = writeln!(
            out,
            "    %u{idx} = llvm.call @{}__init(%ds) : (!llvm.ptr) -> i64",
            u.unit_sym
        );
    }
    let _ = writeln!(out, "    %unit_val = llvm.mlir.constant(1 : i64) : i64");
    if has_stdlib {
        let _ = writeln!(
            out,
            "    %flushed = llvm.call @olang_prim_Stdlib_do_at_exit(%unit_val) : (i64) -> i64"
        );
    }
    let _ = writeln!(out, "    llvm.return %unit_val : i64");
    let _ = writeln!(out, "  }}");

    let _ = writeln!(
        out,
        "  llvm.func @main(%argc: i32, %argv: !llvm.ptr) -> i32 {{"
    );
    let _ = writeln!(
        out,
        "    llvm.call @olang_rt_init_argv(%argc, %argv) : (i32, !llvm.ptr) -> ()"
    );
    emit_main_frametable_registrations(&mut out, linked_units);
    let _ = writeln!(
        out,
        "    %entry_ptr = llvm.mlir.addressof @olang_program_entry : !llvm.ptr"
    );
    let _ = writeln!(
        out,
        "    %code = llvm.call @olang_rt_run_main(%entry_ptr) : (!llvm.ptr) -> i32"
    );
    let _ = writeln!(out, "    llvm.return %code : i32");
    let _ = writeln!(out, "  }}");
    out.push_str("}\n");
    out
}

/// Synthesizes an MLIR `llvm`-dialect startup module for a WASI `Reactor` linked with `crt1-reactor.o`.
///
/// Registers `@__olang_wasi_reactor_ctor` in `llvm.mlir.global_ctors` so `crt1-reactor.o`'s
/// `_initialize` (`__wasm_call_ctors`) initializes `olang-rt` and all linked OCaml units without
/// colliding with `crt1-reactor.o`'s strong `_initialize` definition.
///
/// # Arguments
/// * `linked_units` - Ordered `stdlib` and user units to initialize.
///
/// # Returns
/// Textual MLIR `llvm`-dialect module source.
#[must_use]
pub fn synthesize_wasi_crt_reactor_startup_llvm_mlir(linked_units: &[LinkedUnitSpec]) -> String {
    synthesize_wasi_crt_reactor_startup_llvm_mlir_with_subsystems(
        linked_units,
        &RtOptionalSubsystem::ALL,
    )
}

/// Synthesizes an MLIR `llvm`-dialect startup module for a WASI `Reactor` linked with `crt1-reactor.o`,
/// enabling only `enabled_subsystems`.
///
/// # Arguments
/// * `linked_units` - Ordered `stdlib` and user units to initialize.
/// * `enabled_subsystems` - Optional `olang-rt` FFI subsystems enabled inside `@olang_program_entry`.
///
/// # Returns
/// Textual MLIR `llvm`-dialect module source.
#[must_use]
pub fn synthesize_wasi_crt_reactor_startup_llvm_mlir_with_subsystems(
    linked_units: &[LinkedUnitSpec],
    enabled_subsystems: &[RtOptionalSubsystem],
) -> String {
    let mut out = String::from("module {\n");
    let _ = writeln!(out, "  llvm.func @olang_rt_enable_exact_shadow_stack_gc()");
    for subsys in enabled_subsystems {
        let _ = writeln!(out, "  llvm.func @{}()", subsys.enable_symbol_name());
    }
    let _ = writeln!(out, "  llvm.func @olang_rt_run_main(!llvm.ptr) -> i32");
    for u in linked_units {
        let _ = writeln!(out, "  llvm.func @{}__init(!llvm.ptr) -> i64", u.unit_sym);
    }
    let _ = writeln!(
        out,
        "  llvm.func @olang_program_entry(%ds: !llvm.ptr) -> i64 {{"
    );
    let _ = writeln!(
        out,
        "    llvm.call @olang_rt_enable_exact_shadow_stack_gc() : () -> ()"
    );
    for subsys in enabled_subsystems {
        let _ = writeln!(
            out,
            "    llvm.call @{}() : () -> ()",
            subsys.enable_symbol_name()
        );
    }
    for (idx, u) in linked_units.iter().enumerate() {
        let _ = writeln!(
            out,
            "    %u{idx} = llvm.call @{}__init(%ds) : (!llvm.ptr) -> i64",
            u.unit_sym
        );
    }
    let _ = writeln!(out, "    %unit_val = llvm.mlir.constant(1 : i64) : i64");
    let _ = writeln!(out, "    llvm.return %unit_val : i64");
    let _ = writeln!(out, "  }}");
    let _ = writeln!(out, "  llvm.func @__olang_wasi_reactor_ctor() {{");
    let _ = writeln!(
        out,
        "    %entry_ptr = llvm.mlir.addressof @olang_program_entry : !llvm.ptr"
    );
    let _ = writeln!(
        out,
        "    %code = llvm.call @olang_rt_run_main(%entry_ptr) : (!llvm.ptr) -> i32"
    );
    let _ = writeln!(out, "    llvm.return");
    let _ = writeln!(out, "  }}");
    let _ = writeln!(
        out,
        "  llvm.mlir.global_ctors ctors = [@__olang_wasi_reactor_ctor], priorities = [65535 : i32], data = [#llvm.zero]"
    );
    out.push_str("}\n");
    out
}

/// Extracts the Rust v0 crate disambiguator hash for `wasm_asyncify_leaf` from `rt_archive_bytes` and synthesizes weak no-op MLIR stubs.
///
/// Used when linking a `WebAssembly` artifact that does not require `Binaryen` `--asyncify` so
/// `wasm-ld` and `wasm-component-ld` resolve `libolang_rt.a`'s `wasm_asyncify_leaf` references
/// without emitting external `"asyncify"` imports.
///
/// # Arguments
/// * `rt_archive_bytes` - Raw bytes of `libolang_rt.a`.
///
/// # Returns
/// `Some(llvm_mlir)` defining the 5 weak `wasm_asyncify_leaf` functions when found, or `None`.
#[must_use]
pub fn synthesize_wasm_noop_asyncify_stubs_mlir(rt_archive_bytes: &[u8]) -> Option<String> {
    const PREFIX: &[u8] = b"_RNvNtNtNtCs";
    const MID: &[u8] = b"_8olang_rt4arch10wasm_fiber18wasm_asyncify_leaf";
    let mid_pos = rt_archive_bytes.windows(MID.len()).position(|w| w == MID)?;
    let search_start = mid_pos.saturating_sub(PREFIX.len().saturating_add(24));
    let before_mid = rt_archive_bytes.get(search_start..mid_pos)?;
    let rel_pref = before_mid
        .windows(PREFIX.len())
        .rposition(|w| w == PREFIX)?;
    let hash_bytes = before_mid.get(rel_pref.saturating_add(PREFIX.len())..)?;
    if hash_bytes.is_empty() || !hash_bytes.iter().all(u8::is_ascii_alphanumeric) {
        return None;
    }
    let hash_str = std::str::from_utf8(hash_bytes).ok()?;
    let stem = format!("_RNvNtNtNtCs{hash_str}_8olang_rt4arch10wasm_fiber18wasm_asyncify_leaf");
    let mut out = String::from("module {\n");
    for suffix in ["21asyncify_start_unwind", "21asyncify_start_rewind"] {
        let _ = writeln!(out, "  llvm.func weak @{stem}{suffix}(%p: !llvm.ptr) {{");
        let _ = writeln!(out, "    llvm.return");
        let _ = writeln!(out, "  }}");
    }
    for suffix in ["20asyncify_stop_unwind", "20asyncify_stop_rewind"] {
        let _ = writeln!(out, "  llvm.func weak @{stem}{suffix}() {{");
        let _ = writeln!(out, "    llvm.return");
        let _ = writeln!(out, "  }}");
    }
    let _ = writeln!(
        out,
        "  llvm.func weak @{stem}18asyncify_get_state() -> i32 {{"
    );
    let _ = writeln!(out, "    %z = llvm.mlir.constant(0 : i32) : i32");
    let _ = writeln!(out, "    llvm.return %z : i32");
    let _ = writeln!(out, "  }}");
    out.push_str("}\n");
    Some(out)
}
