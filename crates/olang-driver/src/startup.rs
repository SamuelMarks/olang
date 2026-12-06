// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Per-unit dynamic export wrappers and `@olang_program_entry` startup MLIR generator.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use olang_error::OlangResult;
use olang_lower_hloml::sanitize_symbol;
use olang_lower_oml::oml_to_llvm::sanitize_frametable_unit;
use olang_mlir::{
    InMemoryModule, LlvmDialectBuilder, MlirBlock, MlirBlockLike as _, MlirLocation, MlirRegion,
    MlirRegionLike as _, MlirValue, PersistentMlirSession,
    llvm_builder::{
        LlvmColdness, LlvmFramePointer, LlvmFuncConfig, LlvmFuncGcStrategy, LlvmGepBounds,
        LlvmGlobalConfig, LlvmGlobalMutability, LlvmIcmpPred, LlvmLinkage, LlvmTailKind,
    },
};
use olang_sema::types::{DynamicSlot, ModuleSigBody, SemSig, TypeArena};
use olang_types::{
    GcLeafStatus,
    compiler::{GcRootLoweringMode, TargetTriple},
};

use crate::cli::StdlibLinkMode;

/// Selects the MLIR `llvm`-dialect symbol name that mangles to the target's `.llvm_stackmaps` start label.
///
/// Mach-O prepends `_` to symbol names, so `_LLVM_StackMaps` mangles to `__LLVM_StackMaps`;
/// ELF/COFF targets emit symbol names verbatim, so `__LLVM_StackMaps` mangles to `__LLVM_StackMaps`.
///
/// # Arguments
/// * `triple` - Target [`TargetTriple`].
///
/// # Returns
/// `"_LLVM_StackMaps"` for Darwin/macOS Mach-O triples, or `"__LLVM_StackMaps"` otherwise.
#[must_use]
pub fn stackmap_symbol_for_triple(triple: &TargetTriple) -> &'static str {
    let raw = triple.as_str();
    if raw.contains("darwin") || raw.contains("macos") {
        "_LLVM_StackMaps"
    } else {
        "__LLVM_StackMaps"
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
    if gc_mode == GcRootLoweringMode::StatepointStackmaps {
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
        GcRootLoweringMode::ShadowStackFallback => "i64",
    };

    let trimmed = llvm_mlir.trim_end();
    let mut prefix = trimmed.strip_suffix('}').unwrap_or(trimmed).to_owned();

    let mut extra = String::new();
    let _ = writeln!(
        extra,
        "  llvm.mlir.global external @{mod_cell}(1 : i64) {{addr_space = 0 : i32}} : i64"
    );
    if gc_mode == GcRootLoweringMode::StatepointStackmaps {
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
    *existing_prefix = existing_prefix.replace(&g_ext, "");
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
    *existing_prefix = existing_prefix.replace(&p_ext, "");
    if !existing_prefix.contains(&format!("@{p_sym}(")) {
        let _ = writeln!(
            extra,
            "  llvm.func weak_odr unnamed_addr @{p_sym}(%a0: i64) -> i64 {{"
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
            GcRootLoweringMode::ShadowStackFallback => {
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
        GcRootLoweringMode::StatepointStackmaps if stackmap_sym != "_LLVM_StackMaps" => {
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
        GcRootLoweringMode::StatepointStackmaps | GcRootLoweringMode::ShadowStackFallback => Ok(()),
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
                        GcRootLoweringMode::ShadowStackFallback => b.i64_type(),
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
    entry_blk
        .argument(0)
        .map(MlirValue::from)
        .into_llvm_build_res()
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
                            let reg_sm = match gc_mode {
                                GcRootLoweringMode::StatepointStackmaps
                                    if stackmap_sym != "_LLVM_StackMaps" =>
                                {
                                    b.addressof_global(&run_blk, stackmap_sym, b.ptr_type())
                                        .and_then(|sm| {
                                            b.call_direct(
                                                &run_blk,
                                                "olang_rt_register_llvm_stackmaps",
                                                &[sm],
                                                None,
                                                LlvmTailKind::None,
                                            )
                                            .map(|_| ())
                                        })
                                }
                                GcRootLoweringMode::StatepointStackmaps
                                | GcRootLoweringMode::ShadowStackFallback => Ok(()),
                            };
                            reg_sm
                                .and_then(|()| {
                                    b.call_direct(
                                        &run_blk,
                                        "caml_register_global_root",
                                        &[cell],
                                        None,
                                        LlvmTailKind::None,
                                    )
                                })
                                .and_then(|_| match gc_mode {
                                    GcRootLoweringMode::StatepointStackmaps => b
                                        .call_direct(
                                            &run_blk,
                                            entry_fn,
                                            &[ds],
                                            Some(b.gc_ptr_type()),
                                            LlvmTailKind::None,
                                        )
                                        .and_then(|mp_opt| {
                                            b.ptrtoint(&run_blk, mp_opt.unwrap_or(ds), b.i64_type())
                                        }),
                                    GcRootLoweringMode::ShadowStackFallback => b
                                        .call_direct(
                                            &run_blk,
                                            entry_fn,
                                            &[ds],
                                            Some(b.i64_type()),
                                            LlvmTailKind::None,
                                        )
                                        .and_then(|m_opt| {
                                            b.const_i64(&run_blk, 1)
                                                .map(|fallback| m_opt.unwrap_or(fallback))
                                        }),
                                })
                                .and_then(|mod_val| {
                                    b.store_typed(&run_blk, mod_val, cell, 0)
                                        .and_then(|()| b.return_val(&run_blk, mod_val))
                                })
                        })
                })
        })
        .and_then(|()| {
            b.define_func(
                init_fn,
                &[b.ptr_type()],
                Some(b.i64_type()),
                LlvmFuncConfig::default(),
                region,
            )
        })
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
        .and_then(|()| {
            cont_blk
                .argument(0)
                .map(MlirValue::from)
                .into_llvm_build_res()
        })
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
        gc_strategy: LlvmFuncGcStrategy::None,
        gc_leaf: GcLeafStatus::MayTriggerGc,
        coldness: LlvmColdness::Default,
        frame_pointer: LlvmFramePointer::None,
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
        p_entry
            .argument(0)
            .map(MlirValue::from)
            .into_llvm_build_res()
            .and_then(|a0| {
                build_chained_slot_loads_in_memory(
                    b,
                    (&p_entry, &p_init, &p_cont),
                    unit_syms,
                    slot_path,
                )
                .and_then(|cl| {
                    b.call_direct(
                        &p_cont,
                        "caml_domain_state_ptr",
                        &[],
                        Some(b.ptr_type()),
                        LlvmTailKind::None,
                    )
                    .and_then(|ds_opt| {
                        b.inttoptr(&p_cont, a0, b.ptr_type())
                            .map(|fb_ptr| ds_opt.unwrap_or(fb_ptr))
                    })
                    .and_then(|ds| match gc_mode {
                        GcRootLoweringMode::StatepointStackmaps => b
                            .inttoptr(&p_cont, cl, b.gc_ptr_type())
                            .and_then(|clp| {
                                b.inttoptr(&p_cont, a0, b.gc_ptr_type())
                                    .map(|a0p| (clp, a0p))
                            })
                            .and_then(|(clp, a0p)| {
                                b.call_direct(
                                    &p_cont,
                                    "olang_rt_apply1",
                                    &[ds, clp, a0p],
                                    Some(b.gc_ptr_type()),
                                    LlvmTailKind::None,
                                )
                                .and_then(|rvp_opt| {
                                    b.ptrtoint(&p_cont, rvp_opt.unwrap_or(clp), b.i64_type())
                                })
                            }),
                        GcRootLoweringMode::ShadowStackFallback => b
                            .call_direct(
                                &p_cont,
                                "olang_rt_apply1",
                                &[ds, cl, a0],
                                Some(b.i64_type()),
                                LlvmTailKind::None,
                            )
                            .map(|rv_opt| rv_opt.unwrap_or(cl)),
                    })
                    .and_then(|rv| b.return_val(&p_cont, rv))
                })
            })
            .and_then(|()| {
                b.define_func(&p_sym, &[b.i64_type()], Some(b.i64_type()), weak_cfg, p_reg)
            })
    })
}

/// Extension helper mapping infallible single-argument `Block::argument(0)` extraction to [`OlangResult`].
trait BlockArgResultExt<T> {
    /// Converts a `Result<T, melior::Error>` into `OlangResult<T>`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if argument extraction fails.
    fn into_llvm_build_res(self) -> OlangResult<T>;
}

impl<T, E: std::fmt::Display> BlockArgResultExt<T> for Result<T, E> {
    fn into_llvm_build_res(self) -> OlangResult<T> {
        self.map_err(|err| olang_error::OlangError::LlvmDialectBuild {
            operation: String::from("Block::argument"),
            reason: err.to_string(),
        })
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
    synthesize_startup_llvm_mlir_with_stackmap_sym(
        linked_units,
        stdlib_mode,
        stackmap_symbol_for_triple(triple),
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
    let mut out = String::from("module {\n");
    if stackmap_sym == "__LLVM_StackMaps" {
        let _ = writeln!(
            out,
            "  llvm.mlir.global external constant @__olang_stackmaps_start(dense<[3, 0]> : tensor<2xi64>) {{addr_space = 0 : i32, alignment = 8 : i64, section = \".llvm_stackmaps\"}} : !llvm.array<2 x i64>"
        );
    }
    let _ = writeln!(
        out,
        "  llvm.mlir.global external constant @{stackmap_sym}() {{addr_space = 0 : i32}} : i8"
    );
    let _ = writeln!(out, "  llvm.func @olang_rt_init_argv(i32, !llvm.ptr)");
    let _ = writeln!(
        out,
        "  llvm.func @olang_rt_register_llvm_stackmaps(!llvm.ptr)"
    );
    if linked_units
        .iter()
        .any(|u| u.frametable_mode == FrametableRegistrationMode::ShadowStackTable)
    {
        let _ = writeln!(
            out,
            "  llvm.func @olang_rt_register_unit_frametable(i64, !llvm.ptr)"
        );
    }
    let _ = writeln!(out, "  llvm.func @olang_rt_run_main(!llvm.ptr) -> i32");

    let has_stdlib = stdlib_mode == StdlibLinkMode::LinkStdlib
        && linked_units.iter().any(|u| u.unit_name == "Stdlib");
    if has_stdlib {
        let _ = writeln!(out, "  llvm.func @olang_prim_Stdlib_do_at_exit(i64) -> i64");
    }

    emit_startup_unit_decls(&mut out, linked_units);

    let _ = writeln!(
        out,
        "  llvm.func @olang_program_entry(%ds: !llvm.ptr) -> i64 {{"
    );
    let _ = writeln!(
        out,
        "    %sm_base = llvm.mlir.addressof @{stackmap_sym} : !llvm.ptr"
    );
    let _ = writeln!(
        out,
        "    llvm.call @olang_rt_register_llvm_stackmaps(%sm_base) : (!llvm.ptr) -> ()"
    );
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
