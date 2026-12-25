// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Direct in-memory `LlvmDialectBuilder` unit export wrappers and shadow-stack root init blocks.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::OlangResult;
use olang_lower_hloml::sanitize_symbol;
use olang_mlir::{
    InMemoryModule, LlvmDialectBuilder, MlirBlock, MlirBlockLike as _, MlirLocation, MlirRegion,
    MlirRegionLike as _, MlirValue, PersistentMlirSession,
    llvm_builder::{
        LlvmFuncConfig, LlvmFuncGcStrategy, LlvmGepBounds, LlvmGlobalConfig, LlvmGlobalMutability,
        LlvmIcmpPred, LlvmLinkage, LlvmTailKind,
    },
};
use olang_sema::types::{DynamicSlot, ModuleSigBody, SemSig, TypeArena};
use olang_types::{GcLeafStatus, compiler::GcRootLoweringMode};

use super::{WasmExternFnShape, classify_wasm_extern_fn_shape};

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
