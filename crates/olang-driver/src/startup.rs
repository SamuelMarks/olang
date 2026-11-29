// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Per-unit dynamic export wrappers and `@olang_program_entry` startup MLIR generator.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use olang_lower_hloml::sanitize_symbol;
use olang_lower_oml::oml_to_llvm::sanitize_frametable_unit;
use olang_sema::types::{DynamicSlot, ModuleSigBody, SemSig, TypeArena};

use crate::cli::StdlibLinkMode;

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

/// Metadata for a single linked OCaml compilation unit in topological startup order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkedUnitSpec {
    /// Capitalized OCaml unit name (e.g. `"Stdlib"` or `"Counter"`).
    pub unit_name: String,
    /// Sanitized symbol prefix matching `@<unit_sym>__init` (from `sanitize_symbol`).
    pub unit_sym: String,
    /// Sanitized frametable suffix matching `@olang_frametable_<frametable_sym>`.
    pub frametable_sym: String,
}

impl LinkedUnitSpec {
    /// Creates a [`LinkedUnitSpec`] from a canonical OCaml `unit_name`.
    ///
    /// # Arguments
    /// * `unit_name` - Capitalized OCaml unit name.
    ///
    /// # Returns
    /// Populated [`LinkedUnitSpec`].
    #[must_use]
    pub fn from_unit_name(unit_name: &str) -> Self {
        Self {
            unit_name: unit_name.to_owned(),
            unit_sym: sanitize_symbol(unit_name),
            frametable_sym: sanitize_frametable_unit(unit_name),
        }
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

/// Appends `@olang_unit_mod_<U>`, `@<U>__init`, and multi-depth exported slot accessors
/// (`@olang_global_*` / `@olang_prim_*`) onto a unit's MLIR `llvm`-dialect module text.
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
    let lf = char::from(0x0A_u8);
    let unit_sym = sanitize_symbol(unit_name);
    let mod_cell = format!("olang_unit_mod_{unit_sym}");
    let init_fn = format!("{unit_sym}__init");
    let entry_fn = format!("{unit_sym}__entry");

    let trimmed = llvm_mlir.trim_end();
    let mut prefix = trimmed.strip_suffix('}').unwrap_or(trimmed).to_owned();

    let mut extra = String::new();
    let _ = writeln!(
        extra,
        "  llvm.mlir.global external @{mod_cell}(1 : i64) {{addr_space = 0 : i32}} : i64"
    );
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
                "  llvm.func @olang_rt_apply1(!llvm.ptr, i64, i64) -> i64"
            );
        }
    }

    let _ = writeln!(extra, "  llvm.func @{init_fn}(%ds: !llvm.ptr) -> i64 {{");
    let _ = writeln!(
        extra,
        "    %cell = llvm.mlir.addressof @{mod_cell} : !llvm.ptr"
    );
    let _ = writeln!(
        extra,
        "    llvm.call @caml_register_global_root(%cell) : (!llvm.ptr) -> ()"
    );
    let _ = writeln!(
        extra,
        "    %m = llvm.call @{entry_fn}(%ds) : (!llvm.ptr) -> i64"
    );
    let _ = writeln!(extra, "    llvm.store %m, %cell : i64, !llvm.ptr");
    let _ = writeln!(extra, "    llvm.return %m : i64");
    let _ = writeln!(extra, "  }}");

    let mut last_path_by_san: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (san_key, path) in slot_paths {
        last_path_by_san.insert(san_key.clone(), path.clone());
    }

    for (san_slot, path) in last_path_by_san {
        let qual_key = format!("{unit_sym}_{san_slot}");
        emit_slot_wrapper_pair(&mut extra, &mut prefix, &mod_cell, &qual_key, &path);
        if unit_name == "Stdlib" && path.len() == 1 {
            emit_slot_wrapper_pair(&mut extra, &mut prefix, &mod_cell, &san_slot, &path);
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
fn emit_slot_wrapper_pair(
    extra: &mut String,
    existing_prefix: &mut String,
    mod_cell: &str,
    key: &str,
    slot_path: &[usize],
) {
    let lf = char::from(0x0A_u8);
    let g_sym = format!("olang_global_{key}");
    let g_ext =
        format!("  llvm.mlir.global external @{g_sym}() {{addr_space = 0 : i32}} : i64{lf}");
    *existing_prefix = existing_prefix.replace(&g_ext, "");
    if !existing_prefix.contains(&format!("llvm.func @{g_sym}")) {
        let _ = writeln!(extra, "  llvm.func @{g_sym}() -> i64 {{");
        emit_chained_slot_loads(extra, mod_cell, slot_path, "%rv");
        let _ = writeln!(extra, "    llvm.return %rv : i64");
        let _ = writeln!(extra, "  }}");
    }

    let p_sym = format!("olang_prim_{key}");
    let p_ext =
        format!("  llvm.mlir.global external @{p_sym}() {{addr_space = 0 : i32}} : i64{lf}");
    *existing_prefix = existing_prefix.replace(&p_ext, "");
    if !existing_prefix.contains(&format!("llvm.func @{p_sym}")) {
        let _ = writeln!(extra, "  llvm.func @{p_sym}(%a0: i64) -> i64 {{");
        emit_chained_slot_loads(extra, mod_cell, slot_path, "%cl");
        let _ = writeln!(
            extra,
            "    %ds = llvm.call @caml_domain_state_ptr() : () -> !llvm.ptr"
        );
        let _ = writeln!(
            extra,
            "    %rv = llvm.call @olang_rt_apply1(%ds, %cl, %a0) : (!llvm.ptr, i64, i64) -> i64"
        );
        let _ = writeln!(extra, "    llvm.return %rv : i64");
        let _ = writeln!(extra, "  }}");
    }
}

/// Synthesizes the standalone MLIR `llvm`-dialect startup module defining `@olang_program_entry` and `@main`.
///
/// Registers every linked unit's `@olang_frametable_<unit>`, initializes `Sys.argv`, executes
/// `@<Unit>__init` in exact topological link order inside `olang_rt_run_main` (which formats
/// uncaught exceptions as `Fatal error: exception ...` on `stderr` and returns exit code `2`),
/// and flushes `Stdlib.do_at_exit ()` on normal completion.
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
    let mut out = String::from("module {\n");
    let _ = writeln!(out, "  llvm.func @olang_rt_init_argv(i32, !llvm.ptr)");
    let _ = writeln!(
        out,
        "  llvm.func @olang_rt_register_unit_frametable(i64, !llvm.ptr)"
    );
    let _ = writeln!(out, "  llvm.func @olang_rt_run_main(!llvm.ptr) -> i32");

    let has_stdlib = stdlib_mode == StdlibLinkMode::LinkStdlib
        && linked_units.iter().any(|u| u.unit_name == "Stdlib");
    if has_stdlib {
        let _ = writeln!(out, "  llvm.func @olang_prim_Stdlib_do_at_exit(i64) -> i64");
    }

    for u in linked_units {
        let _ = writeln!(
            out,
            "  llvm.mlir.global external constant @olang_frametable_{}() {{addr_space = 0 : i32}} : i64",
            u.frametable_sym
        );
        let _ = writeln!(out, "  llvm.func @{}__init(!llvm.ptr) -> i64", u.unit_sym);
    }

    let _ = writeln!(
        out,
        "  llvm.func @olang_program_entry(%ds: !llvm.ptr) -> i64 {{"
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
    for (idx, u) in linked_units.iter().enumerate() {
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
