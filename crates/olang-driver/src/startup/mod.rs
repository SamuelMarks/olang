// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Per-unit dynamic export wrappers and `@olang_program_entry` startup MLIR generator.

/// Direct in-memory MLIR `llvm`-dialect unit export wrappers and shadow-stack root init blocks.
mod in_memory_startup;

use std::collections::BTreeMap;
use std::fmt::Write as _;

use olang_codegen::RtOptionalSubsystem;
use olang_lower_hloml::sanitize_symbol;
use olang_lower_oml::oml_to_llvm::sanitize_frametable_unit;
use olang_mlir::builder::{MlirAttr, MlirModuleSpec, OpKind};
use olang_types::compiler::{GcRootLoweringMode, ObjectContainerFormat, TargetTriple};

use crate::cli::StdlibLinkMode;

pub use in_memory_startup::{
    UnitWrapperExportsAndCCalls, append_unit_export_wrappers_in_memory,
    append_unit_export_wrappers_in_memory_with_c_calls, collect_nested_slot_paths,
    dynamic_slot_names, extract_first_block_arg,
};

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
pub(super) enum WasmExternFnShape {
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
pub(super) fn classify_wasm_extern_fn_shape(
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
