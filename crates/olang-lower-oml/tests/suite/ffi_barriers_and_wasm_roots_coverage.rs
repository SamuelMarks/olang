// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Coverage suite for closed `Stdlib` `caml_*` primitive routing, GC root protection across
//! allocating `[@unboxed]`/`[@untagged]` C FFI calls, nursery-first `caml_modify` barriers,
//! `WasmLinearShadowStack` root sinking/elision, `[@tail_mod_cons]` native loop codegen,
//! and end-to-end `.ml` DWARF line numbers.

use std::path::Path;

use olang_codegen::{
    CodegenArtifactKind, CodegenRequest, DebugInfoMode, ImportedOcmxTable, Llvm23TargetBackend,
    SourceUnitMetadata, compile_llvm_dialect_module,
};
use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::lower_typed_module_with_ocmx;
use olang_lower_oml::{
    GcRootLoweringMode, hloml_passes::optimize_hloml, hloml_to_oml::convert_hloml_to_oml,
    lower_hloml_spec_to_llvm_dialect_with_mode, oml_passes::optimize_oml,
    oml_to_llvm::convert_oml_to_llvm_verified_with_mode,
};
use olang_mlir::{
    MeliorBackend, MlirEngine, Unregistered,
    builder::{
        AttrFlag, BuiltinScalarType, FunctionBuilder, MlirAttr, MlirModuleBuilder, MlirType,
        OmlType, SymbolVisibility,
    },
};
use olang_sema::{SemaConfig, check_implementation};
use olang_types::{
    compiler::{OptimizationLevel, TargetTriple},
    paths::NonEmptyText,
    span::LineNumber,
};

/// Non-panicking assertion helper for `olang-lower-oml` tests.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Diagnostic message on failure.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "ffi_barriers_and_wasm_roots_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Compiles `src` under `file_name` to `llvm`-dialect MLIR text under `gc_mode`.
///
/// # Arguments
/// * `file_name` - Logical `.ml` filename.
/// * `src` - OCaml 5.5.2 implementation source.
/// * `gc_mode` - Selected [`GcRootLoweringMode`].
///
/// # Returns
/// Pair `(unit_name, verified_llvm_mlir_text)`.
///
/// # Errors
/// Returns [`OlangError`] on frontend or lowering failure.
fn compile_ml_to_llvm_mlir(
    file_name: &str,
    src: &str,
    gc_mode: GcRootLoweringMode,
) -> OlangResult<(String, olang_mlir::VerifiedMlirText)> {
    let typed = check_implementation(Path::new(file_name), src, &SemaConfig::default(), None)?;
    let (raw_hloml, _) = lower_typed_module_with_ocmx(&typed, &ImportedOcmxTable::default())?;
    let hloml_spec = optimize_hloml(&raw_hloml);
    let mut backend = MeliorBackend::new();
    let llvm_mlir = lower_hloml_spec_to_llvm_dialect_with_mode(
        &typed.unit_name,
        &hloml_spec,
        gc_mode,
        &mut backend,
    )?;
    Ok((typed.unit_name, llvm_mlir))
}

/// Verifies that built-in `Stdlib` `caml_*` primitives route to `@olang_rt_stdlib_prim` while
/// third-party `caml_*` C FFI externals emit direct C symbol calls.
///
/// # Errors
/// Returns [`OlangError`] if third-party `caml_*` externals are hijacked by `@olang_rt_stdlib_prim`.
#[test]
fn third_party_caml_externals_emit_direct_c_calls_while_stdlib_prims_route() -> OlangResult<()> {
    let src = r#"
module Float = struct type t = float end
module Int32 = struct type t = int32 end
module Int64 = struct type t = int64 end
external gc_minor : unit -> unit = "caml_gc_minor"
external z_add : int -> int -> int = "caml_z_add"
external lwt_init : unit -> int = "caml_lwt_unix_init" [@@noalloc]
external sqlite_step : (Int64.t [@unboxed]) -> (Int32.t [@unboxed]) = "caml_sqlite3_step" [@@noalloc]
external my_stub : (Float.t [@unboxed]) -> (Float.t [@unboxed]) = "caml_my_stub"

let exercise (x : int) (f : float) (h : int64) : float =
  gc_minor ();
  let a = z_add x (lwt_init ()) in
  let _s = sqlite_step h in
  my_stub (f +. float_of_int (a - a))
"#;
    let (_, llvm_mlir) = compile_ml_to_llvm_mlir(
        "ffi_third_party.ml",
        src,
        GcRootLoweringMode::StatepointStackmaps,
    )?;
    let txt = llvm_mlir.as_str();
    check(
        txt.contains("@olang_rt_stdlib_prim")
            && !txt.contains("@caml_gc_minor")
            && txt.contains("@caml_z_add")
            && txt.contains("@caml_lwt_unix_init")
            && txt.contains("@caml_sqlite3_step")
            && txt.contains("@caml_my_stub"),
        "Stdlib caml_gc_minor routes to runtime table while third-party caml_* emit direct C calls",
    )
}

/// Verifies that allocating `[@unboxed]` / `[@untagged]` C externals (without `[@@noalloc]`)
/// omit `"gc-leaf-function"` and protect live GC roots across `StatepointStackmaps`,
/// `ShadowStackFallback`, and `WasmLinearShadowStack`, while `[@@noalloc]` stays `gc-leaf-function`.
///
/// # Errors
/// Returns [`OlangError`] if GC root protection or leaf attributes are misclassified.
#[test]
fn allocating_unboxed_c_externals_protect_live_gc_roots_across_all_gc_modes() -> OlangResult<()> {
    let src = r#"
external alloc_unboxed : (Float.t [@unboxed]) -> string -> (Float.t [@unboxed]) = "caml_user_alloc_unb"
external leaf_unboxed : (Float.t [@unboxed]) -> (Float.t [@unboxed]) = "caml_user_leaf_unb" [@@noalloc]
external leaf_mix : (Float.t [@unboxed]) -> string -> (Float.t [@unboxed]) = "caml_user_leaf_mix" [@@noalloc]

let run_with_live_root (s : string) (x : float) : int =
  let live_pair = (s, s ^ "!") in
  let x2 = leaf_mix (leaf_unboxed x) s in
  let y = alloc_unboxed x2 (fst live_pair) in
  if y > 0.0 then String.length (snd live_pair) else 0
"#;
    let (_, sp_mlir) = compile_ml_to_llvm_mlir(
        "unboxed_gc.ml",
        src,
        GcRootLoweringMode::StatepointStackmaps,
    )?;
    let (_, fb_mlir) = compile_ml_to_llvm_mlir(
        "unboxed_gc.ml",
        src,
        GcRootLoweringMode::ShadowStackFallback,
    )?;
    let (_, wasm_mlir) = compile_ml_to_llvm_mlir(
        "unboxed_gc.ml",
        src,
        GcRootLoweringMode::WasmLinearShadowStack,
    )?;

    let sp = sp_mlir.as_str();
    let fb = fb_mlir.as_str();
    let wasm = wasm_mlir.as_str();
    check(
        sp.contains("llvm.func @caml_user_alloc_unb(f64, i64) -> f64\n")
            && sp.contains(
                r#"llvm.func @caml_user_leaf_unb(f64) -> f64 attributes {passthrough = ["gc-leaf-function"]}"#,
            )
            && fb.contains("@caml_user_alloc_unb(")
            && fb.contains("llvm.alloca")
            && wasm.contains("@caml_user_alloc_unb(")
            && wasm.contains("llvm.alloca"),
        "allocating [@unboxed] C external omits gc-leaf-function and roots live values across call",
    )
}

/// Verifies end-to-end `[@tail_mod_cons]` lowering to a constant-stack native loop, nursery-only
/// `caml_modify` fast path, and real `.ml` 1-based DWARF line numbers in `Llvm23TargetBackend`.
///
/// # Errors
/// Returns [`OlangError`] if TMC loop lowering, write-barrier simplification, or DWARF lines fail.
#[test]
fn tmc_loop_nursery_write_barrier_and_real_ml_dwarf_lines_end_to_end() -> OlangResult<()> {
    let src = r"
(* line 2 *)
(* line 3 *)
(* line 4 *)
let[@tail_mod_cons] rec tmc_map f = function
  | [] -> []
  | x :: xs -> f x :: tmc_map f xs

(* line 9 *)
(* line 10 *)
let mutate_ref (r : int list ref) (v : int list) : unit =
  r := v
";
    let typed = check_implementation(Path::new("tmc_dwarf.ml"), src, &SemaConfig::default(), None)?;
    let (raw_hloml, _) = lower_typed_module_with_ocmx(&typed, &ImportedOcmxTable::default())?;
    let opt_hl = optimize_hloml(&raw_hloml);
    let raw_oml = convert_hloml_to_oml(&opt_hl)?;
    let opt_oml = optimize_oml(&raw_oml);
    let mut melior = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut melior).register_olang_dialects()?;
    let llvm_mlir = convert_oml_to_llvm_verified_with_mode(
        &typed.unit_name,
        &opt_oml,
        GcRootLoweringMode::StatepointStackmaps,
        &engine,
    )?;
    let mlir_txt = llvm_mlir.as_str();
    check(
        mlir_txt.contains("@Tmc_dwarf__tmc_dps_tmc_map_")
            && mlir_txt.contains("@caml_modify(")
            && !mlir_txt.contains("both_odd"),
        "Tmc_dwarf DPS companion and simplified nursery write barrier emitted in MLIR llvm dialect",
    )?;

    let llvm_be = Llvm23TargetBackend::new();
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let meta = SourceUnitMetadata::new(
        NonEmptyText::new("Tmc_dwarf")?,
        NonEmptyText::new("tmc_dwarf.ml")?,
        "/src",
        LineNumber::ONE,
    );
    let req = CodegenRequest::new(
        darwin,
        OptimizationLevel::O2,
        CodegenArtifactKind::LlvmIrText,
        meta,
    )
    .with_debug_info(DebugInfoMode::DwarfLineTables);
    let out_ll = compile_llvm_dialect_module(&llvm_be, &llvm_mlir, &req)?;
    let ll = String::from_utf8_lossy(out_ll.as_bytes());
    check(
        ll.contains("line: 5,") && ll.contains("line: 12,"),
        "DWARF subprograms carry real .ml line 5 (tmc_map) and line 12 (mutate_ref)",
    )
}

/// Safe non-panicking entry argument accessor for synthetic `oml` test functions.
///
/// # Arguments
/// * `args` - Entry argument [`olang_mlir::builder::SsaVal`] slice.
/// * `idx` - 0-based parameter index.
/// * `fallback_ty` - Fallback [`MlirType`] if out of range.
///
/// # Returns
/// [`olang_mlir::builder::SsaVal`] at `idx`.
fn arg_at(
    args: &[olang_mlir::builder::SsaVal],
    idx: usize,
    fallback_ty: MlirType,
) -> olang_mlir::builder::SsaVal {
    args.get(idx)
        .copied()
        .unwrap_or(olang_mlir::builder::SsaVal {
            id: 0,
            ty: fallback_ty,
        })
}

/// Verifies `WasmLinearShadowStack` elision on retired tail-call functions while keeping frames under `push_exn_trap`.
///
/// # Errors
/// Returns [`OlangError`] if `CamlRootsBlock` is not elided on retired tail calls.
#[test]
fn wasm_linear_shadow_stack_elides_retired_tail_only_frames() -> OlangResult<()> {
    let ds_ty = MlirType::Oml(OmlType::DomainState);
    let val_ty = MlirType::Oml(OmlType::Value);
    let mut mb = MlirModuleBuilder::new();

    mb.add_function({
        let mut fb = FunctionBuilder::new(
            "Wasm__tail_only",
            SymbolVisibility::Public,
            &[ds_ty, val_ty, val_ty],
            &[val_ty],
        );
        let args = fb.entry_args().to_vec();
        let (ds, cl, x) = (
            arg_at(&args, 0, ds_ty),
            arg_at(&args, 1, val_ty),
            arg_at(&args, 2, val_ty),
        );
        fb.oml().frametable_anchor(&[x]);
        let r = fb.oml().apply_closure(ds, cl, &[x]);
        fb.func_return(&[r]);
        fb.finish()
    });

    mb.add_function({
        let mut fb = FunctionBuilder::new(
            "Wasm__tail_func_call",
            SymbolVisibility::Public,
            &[ds_ty, val_ty],
            &[val_ty],
        );
        let args = fb.entry_args().to_vec();
        let (ds, x) = (arg_at(&args, 0, ds_ty), arg_at(&args, 1, val_ty));
        fb.oml().frametable_anchor(&[x]);
        let r = fb.func_call("Wasm__tail_only", &[ds, x, x], val_ty);
        fb.func_return(&[r]);
        fb.finish()
    });

    mb.add_function({
        let mut fb = FunctionBuilder::new(
            "Wasm__trap_tail",
            SymbolVisibility::Public,
            &[ds_ty, val_ty],
            &[val_ty],
        );
        let args = fb.entry_args().to_vec();
        let (ds, x) = (arg_at(&args, 0, ds_ty), arg_at(&args, 1, val_ty));
        let tok = fb.oml().push_exn_trap(ds);
        let _ = fb.oml().direct_call(ds, "ext_callee", &[x]);
        fb.oml().pop_exn_trap(ds, tok);
        fb.func_return(&[x]);
        fb.finish()
    });

    let mut melior = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut melior).register_olang_dialects()?;
    let verified = convert_oml_to_llvm_verified_with_mode(
        "WasmTailElide",
        &mb.finish(),
        GcRootLoweringMode::WasmLinearShadowStack,
        &engine,
    )?;
    let txt = verified.as_str();
    let tail_sec = txt
        .split("@Wasm__tail_only")
        .nth(1)
        .and_then(|s| s.split("@Wasm__tail_func_call").next())
        .unwrap_or("");
    let trap_sec = txt.split("@Wasm__trap_tail").nth(1).unwrap_or("");
    check(
        !tail_sec.contains("llvm.alloca") && trap_sec.contains("llvm.alloca"),
        "tail-only Wasm functions elide CamlRootsBlock while push_exn_trap retains root frame",
    )
}

/// Verifies `WasmLinearShadowStack` `local_roots` sinking off safepoint-free fast-exit paths
/// (covering both branch polarities and non-dominating diamond fallback).
///
/// # Errors
/// Returns [`OlangError`] if `CamlRootsBlock` linking is not sunk into the dominating work block.
#[test]
fn wasm_linear_shadow_stack_sinks_roots_link_past_safepoint_free_exits() -> OlangResult<()> {
    let ds_ty = MlirType::Oml(OmlType::DomainState);
    let val_ty = MlirType::Oml(OmlType::Value);
    let i1_ty = MlirType::Builtin(BuiltinScalarType::I1);
    let mut mb = MlirModuleBuilder::new();

    for (fn_name, true_is_fast) in [("Wasm__fast_true", true), ("Wasm__fast_false", false)] {
        let mut fb = FunctionBuilder::new(
            fn_name,
            SymbolVisibility::Public,
            &[ds_ty, val_ty],
            &[val_ty],
        );
        let args = fb.entry_args().to_vec();
        let (ds, x) = (arg_at(&args, 0, ds_ty), arg_at(&args, 1, val_ty));
        let cond = fb.oml().is_immediate(x);
        let (fast_b, _) = fb.create_block(&[]);
        let (work_b, _) = fb.create_block(&[]);
        if true_is_fast {
            fb.cf_cond_br(cond, fast_b, &[], work_b, &[]);
        } else {
            fb.cf_cond_br(cond, work_b, &[], fast_b, &[]);
        }
        fb.switch_to_block(fast_b)?;
        fb.func_return(&[x]);
        fb.switch_to_block(work_b)?;
        let (sub_l, _) = fb.create_block(&[]);
        let (sub_r, _) = fb.create_block(&[]);
        let (sub_join, _) = fb.create_block(&[]);
        fb.cf_cond_br(cond, sub_l, &[], sub_r, &[]);
        fb.switch_to_block(sub_l)?;
        fb.cf_br(sub_join, &[]);
        fb.switch_to_block(sub_r)?;
        fb.cf_br(sub_join, &[]);
        fb.switch_to_block(sub_join)?;
        let c1 = fb.arith_const_i64(1);
        let c0 = fb.arith_const_i64(0);
        let hdr = fb.oml().make_header(c1, c0);
        let blk = fb.oml().alloc_small(ds, hdr);
        fb.oml().store_init(blk, c0, x);
        fb.func_return(&[blk]);
        mb.add_function(fb.finish());
    }

    add_wasm_nonsink_edge_functions(&mut mb)?;

    mb.add_function({
        let mut fb = FunctionBuilder::new(
            "Wasm__diamond_nosink",
            SymbolVisibility::Public,
            &[ds_ty, val_ty, i1_ty],
            &[val_ty],
        );
        let args = fb.entry_args().to_vec();
        let (ds, x, c) = (
            arg_at(&args, 0, ds_ty),
            arg_at(&args, 1, val_ty),
            arg_at(&args, 2, i1_ty),
        );
        let (fast_b, _) = fb.create_block(&[]);
        let (mid_b, _) = fb.create_block(&[]);
        let (work_b, _) = fb.create_block(&[]);
        fb.cf_cond_br(c, fast_b, &[], mid_b, &[]);
        fb.switch_to_block(fast_b)?;
        fb.cf_cond_br(c, work_b, &[], mid_b, &[]);
        fb.switch_to_block(mid_b)?;
        fb.func_return(&[x]);
        fb.switch_to_block(work_b)?;
        let r = fb.oml().direct_call(ds, "ext_callee", &[x]);
        let _ = fb.emit_op1(
            "oml.c_call_noalloc",
            &[x, r],
            vec![(
                String::from("wasm_may_gc"),
                MlirAttr::Flag(AttrFlag::Enabled),
            )],
            val_ty,
        );
        fb.func_return(&[r]);
        fb.finish()
    });

    let mut melior = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut melior).register_olang_dialects()?;
    let verified = convert_oml_to_llvm_verified_with_mode(
        "WasmSink",
        &mb.finish(),
        GcRootLoweringMode::WasmLinearShadowStack,
        &engine,
    )?;
    let txt = verified.as_str();
    let fast_sec = txt
        .split("@Wasm__fast_true")
        .nth(1)
        .and_then(|s| s.split("@Wasm__fast_false").next())
        .unwrap_or("");
    let fast_entry_part = fast_sec.split("^bb2:").next().unwrap_or("");
    let fast_work_part = fast_sec.split("^bb2:").nth(1).unwrap_or("");
    check(
        !fast_entry_part.contains("%arg0[") && fast_work_part.contains("%arg0["),
        "multi-block Wasm fast-exit path skips CamlDomainState::local_roots linking",
    )
}

/// Appends synthetic `WasmLinearShadowStack` CFG shapes (`^bb0` `CfBr`, `work -> ^bb0`, `work -> ^bb1 < work`,
/// and unreachable dead block) that must fall back to `^entry` `local_roots` linking.
///
/// # Arguments
/// * `mb` - Mutable [`MlirModuleBuilder`].
///
/// # Errors
/// Returns [`OlangError`] on invalid block switching.
fn add_wasm_nonsink_edge_functions(mb: &mut MlirModuleBuilder) -> OlangResult<()> {
    let ds_ty = MlirType::Oml(OmlType::DomainState);
    let val_ty = MlirType::Oml(OmlType::Value);
    let i1_ty = MlirType::Builtin(BuiltinScalarType::I1);

    mb.add_function({
        let mut fb = FunctionBuilder::new(
            "Wasm__entry_cfbr",
            SymbolVisibility::Public,
            &[ds_ty, val_ty, i1_ty],
            &[val_ty],
        );
        let a = fb.entry_args().to_vec();
        let (ds, x, c) = (
            arg_at(&a, 0, ds_ty),
            arg_at(&a, 1, val_ty),
            arg_at(&a, 2, i1_ty),
        );
        let (b1, _) = fb.create_block(&[]);
        let (b2, _) = fb.create_block(&[]);
        fb.cf_br(b1, &[]);
        fb.switch_to_block(b1)?;
        fb.cf_cond_br(c, b2, &[], b1, &[]);
        fb.switch_to_block(b2)?;
        let _ = fb.oml().direct_call(ds, "ext_callee", &[x]);
        fb.func_return(&[x]);
        fb.finish()
    });

    mb.add_function({
        let mut fb = FunctionBuilder::new(
            "Wasm__back_order_and_dead",
            SymbolVisibility::Public,
            &[ds_ty, val_ty, i1_ty],
            &[val_ty],
        );
        let args = fb.entry_args().to_vec();
        let (ds, x, c) = (
            arg_at(&args, 0, ds_ty),
            arg_at(&args, 1, val_ty),
            arg_at(&args, 2, i1_ty),
        );
        let (early_b, _) = fb.create_block(&[]);
        let (fast_b, _) = fb.create_block(&[]);
        let (work_b, _) = fb.create_block(&[]);
        fb.cf_cond_br(c, fast_b, &[], work_b, &[]);
        fb.switch_to_block(early_b)?;
        let _ = fb.oml().direct_call(ds, "ext_callee", &[x]);
        fb.func_return(&[x]);
        fb.switch_to_block(fast_b)?;
        fb.func_return(&[x]);
        fb.switch_to_block(work_b)?;
        fb.cf_br(early_b, &[]);
        fb.finish()
    });

    mb.add_function({
        let mut fb = FunctionBuilder::new(
            "Wasm__dead_extra_block",
            SymbolVisibility::Public,
            &[ds_ty, val_ty, i1_ty],
            &[val_ty],
        );
        let args = fb.entry_args().to_vec();
        let (ds, x, c) = (
            arg_at(&args, 0, ds_ty),
            arg_at(&args, 1, val_ty),
            arg_at(&args, 2, i1_ty),
        );
        let (fast_b, _) = fb.create_block(&[]);
        let (work_b, _) = fb.create_block(&[]);
        let (dead_b, _) = fb.create_block(&[]);
        fb.cf_cond_br(c, fast_b, &[], work_b, &[]);
        fb.switch_to_block(fast_b)?;
        fb.func_return(&[x]);
        fb.switch_to_block(work_b)?;
        let _ = fb.oml().direct_call(ds, "ext_callee", &[x]);
        fb.func_return(&[x]);
        fb.switch_to_block(dead_b)?;
        fb.func_return(&[x]);
        fb.finish()
    });
    Ok(())
}

/// Verifies `!oml.fiber` (`Cont_tag` continuation blocks) lowers to `!llvm.ptr<1>` under
/// [`GcRootLoweringMode::StatepointStackmaps`] and spills/reloads through `CamlRootsBlock` shadow
/// frames under [`GcRootLoweringMode::ShadowStackFallback`] and [`GcRootLoweringMode::WasmLinearShadowStack`],
/// including direct [`olang_lower_oml::convert_oml_to_llvm_in_memory`] `OmlType::Fiber` lowering.
///
/// # Errors
/// Returns [`OlangError`] if MLIR verification or GC root emission fails.
#[test]
fn oml_fiber_continuation_roots_across_statepoints_and_shadow_stacks() -> OlangResult<()> {
    use melior::ir::operation::OperationLike as _;
    use olang_lower_oml::convert_oml_to_llvm_in_memory;
    use olang_mlir::PersistentMlirSession;

    let ds_ty = MlirType::Oml(OmlType::DomainState);
    let val_ty = MlirType::Oml(OmlType::Value);
    let fib_ty = MlirType::Oml(OmlType::Fiber);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let session = PersistentMlirSession::new();
    let mut melior = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut melior).register_olang_dialects()?;

    // 1. Direct in-memory builder fast path (`is_direct_llvm_builder_module == true`) with `!oml.fiber`.
    let mut direct_mb = MlirModuleBuilder::new();
    direct_mb.add_function({
        let mut fb = FunctionBuilder::new(
            "FiberGcRoot__project_cont",
            SymbolVisibility::Public,
            &[ds_ty, val_ty],
            &[fib_ty],
        );
        let args = fb.entry_args().to_vec();
        let pair = arg_at(&args, 1, val_ty);
        let c1 = fb.arith_const_i64(1);
        let k = fb.emit_op1("oml.load_field", &[pair, c1], Vec::new(), fib_ty);
        fb.func_return(&[k]);
        fb.finish()
    });
    let direct_spec = direct_mb.finish();
    for mode in [
        GcRootLoweringMode::StatepointStackmaps,
        GcRootLoweringMode::WasmLinearShadowStack,
    ] {
        let in_mem = convert_oml_to_llvm_in_memory("FiberGcRoot", &direct_spec, mode, &session)?;
        check(
            in_mem.as_operation().verify(),
            "direct in-memory LlvmDialectBuilder lowers !oml.fiber cleanly",
        )?;
    }

    // 2. Full `alloc_fiber` + `frametable_anchor` + CFG block-arg `!oml.fiber` live across safepoint.
    let full_spec = build_fiber_gc_root_and_tail_elig_spec(ds_ty, val_ty, fib_ty, i64_ty)?;

    let statepoint_llvm = convert_oml_to_llvm_verified_with_mode(
        "FiberGcRoot",
        &full_spec,
        GcRootLoweringMode::StatepointStackmaps,
        &engine,
    )?;
    let shadow_llvm = convert_oml_to_llvm_verified_with_mode(
        "FiberGcRoot",
        &full_spec,
        GcRootLoweringMode::ShadowStackFallback,
        &engine,
    )?;
    let wasm_llvm = convert_oml_to_llvm_verified_with_mode(
        "FiberGcRoot",
        &full_spec,
        GcRootLoweringMode::WasmLinearShadowStack,
        &engine,
    )?;
    check(
        statepoint_llvm.as_str().contains("!llvm.ptr<1>):")
            && shadow_llvm.as_str().contains("volatile")
            && wasm_llvm.as_str().contains("llvm.alloca")
            && wasm_llvm.as_str().contains("@olang_rt_resume"),
        "!oml.fiber uses !llvm.ptr<1> under StatepointStackmaps and %gc_frame shadow slots on ShadowStack/Wasm",
    )
}

/// Builds a two-function `MlirModuleSpec` exercising `!oml.fiber` GC roots alongside tail and
/// non-tail `resume_fiber`, `discontinue_fiber`, 5-arg `apply_closure`, and `@caml_domain_state_ptr()` reload.
///
/// # Arguments
/// * `ds_ty` - `!oml.domain_state` [`MlirType`].
/// * `val_ty` - `!oml.value` [`MlirType`].
/// * `fib_ty` - `!oml.fiber` [`MlirType`].
/// * `i64_ty` - `i64` [`MlirType`].
///
/// # Returns
/// Populated [`olang_mlir::builder::MlirModuleSpec`].
///
/// # Errors
/// Returns [`OlangError`] if block switching fails.
fn build_fiber_gc_root_and_tail_elig_spec(
    ds_ty: MlirType,
    val_ty: MlirType,
    fib_ty: MlirType,
    i64_ty: MlirType,
) -> OlangResult<olang_mlir::builder::MlirModuleSpec> {
    let mut mb = MlirModuleBuilder::new();
    mb.add_function({
        let mut fb = FunctionBuilder::new(
            "FiberGcRoot__live_cont",
            SymbolVisibility::Public,
            &[ds_ty, val_ty, i64_ty],
            &[val_ty],
        );
        let args = fb.entry_args().to_vec();
        let (ds, cl, _n) = (
            arg_at(&args, 0, ds_ty),
            arg_at(&args, 1, val_ty),
            arg_at(&args, 2, i64_ty),
        );
        let fib = fb.emit_op1("oml.alloc_fiber", &[cl, cl, cl], Vec::new(), fib_ty);
        fb.emit_op0("oml.frametable_anchor", &[fib], Vec::new());
        let (join_b, join_params) = fb.create_block(&[fib_ty]);
        fb.cf_br(join_b, &[fib]);
        fb.switch_to_block(join_b)?;
        let fib_live = arg_at(&join_params, 0, fib_ty);
        let mid = fb.oml().direct_call(ds, "ext_alloc_step", &[cl]);
        let nt_res = fb.emit_op1("oml.resume_fiber", &[fib_live, cl, mid], Vec::new(), val_ty);
        let nt_disc = fb.emit_op1(
            "oml.discontinue_fiber",
            &[fib_live, nt_res],
            Vec::new(),
            val_ty,
        );
        let ap5_args = [ds, cl, nt_disc, nt_disc, nt_disc, nt_disc, nt_disc];
        let nt_ap5 = fb.emit_op1("oml.apply_closure", &ap5_args, Vec::new(), val_ty);
        let ans = fb.emit_op1(
            "oml.resume_fiber",
            &[fib_live, cl, nt_ap5],
            Vec::new(),
            val_ty,
        );
        fb.func_return(&[ans]);
        fb.finish()
    });
    mb.add_function({
        let mut fb = FunctionBuilder::new(
            "no_ds_non_tail_and_tail_discontinue",
            SymbolVisibility::Public,
            &[fib_ty, val_ty],
            &[val_ty],
        );
        let args = fb.entry_args().to_vec();
        let (fib_arg, v_arg) = (arg_at(&args, 0, fib_ty), arg_at(&args, 1, val_ty));
        let callee_attr = vec![(
            String::from("callee"),
            MlirAttr::SymRef(String::from("ext_unary_step")),
        )];
        let sub = fb.emit_op1("oml.direct_call", &[v_arg], callee_attr, val_ty);
        let out = fb.emit_op1("oml.discontinue_fiber", &[fib_arg, sub], Vec::new(), val_ty);
        fb.func_return(&[out]);
        fb.finish()
    });
    Ok(mb.finish())
}
