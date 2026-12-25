// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! End-to-end `WebAssembly` (`wasm32-wasip1`) lowering, shadow-stack, FFI, and `Llvm23TargetBackend` tests.

use std::path::Path;

use olang_codegen::{
    CodegenArtifactKind, CodegenRequest, ImportedOcmxTable, Llvm23TargetBackend,
    SourceUnitMetadata, compile_llvm_dialect_module,
};
use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::lower_typed_module_with_ocmx;
use olang_lower_oml::{
    GcRootLoweringMode, convert_oml_to_llvm_in_memory, lower_hloml_spec_to_llvm_dialect_with_mode,
    lower_hloml_spec_to_llvm_in_memory_with_mode,
    oml_to_llvm::convert_oml_to_llvm_verified_with_mode,
};
use olang_mlir::{
    MeliorBackend, MlirEngine, PersistentMlirSession, Unregistered, VerifiedMlirText,
    builder::{
        AttrFlag, BuiltinScalarType, FunctionBuilder, FunctionSpec, MlirAttr, MlirModuleBuilder,
        MlirType, OmlType, SymbolVisibility,
    },
};
use olang_sema::{SemaConfig, check_implementation};
use olang_types::{
    BoundsCheckMode,
    compiler::{OptimizationLevel, TargetTriple},
    paths::NonEmptyText,
    span::LineNumber,
};

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Diagnostic message on failure.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "wasm_lowering_and_codegen",
            message: msg.to_owned(),
        })
    }
}

/// Compiles OCaml 5.5.2 `[@@wasm_export]`, `[@@wasm_import]`, tail recursion, and heap allocation to `wasm32-wasip1` `\0asm`.
///
/// # Errors
/// Returns [`OlangError`] on frontend, MLIR lowering, or `wasm32-wasip1` codegen failure.
#[test]
fn end_to_end_ocaml_wasm_ffi_shadow_stack_and_tailcalls_compile_to_wasm32_object() -> OlangResult<()>
{
    let src = r#"
external host_log : string -> unit = "c_host_log" [@@wasm_import "env" "host_log"]
external host_scale : float -> int -> float = "c_host_scale" [@@noalloc] [@@wasm_import "math" "scale"]
external host_mix : float -> int32 -> int -> string -> float = "c_host_mix" [@@wasm_import "env" "host_mix"]
external host_pred : bool -> bool = "c_host_pred" [@@wasm_import "env" "host_pred"]
external host_i32 : int32 -> int32 = "c_host_i32" [@@wasm_import "env" "host_i32"]
external host_i64 : int64 -> int64 = "c_host_i64" [@@wasm_import "env" "host_i64"]
external host_nat : nativeint -> nativeint = "c_host_nat" [@@wasm_import "env" "host_nat"]
external host_unb_nat : (nativeint [@unboxed]) -> (nativeint [@unboxed]) = "c_unb_nat" [@@wasm_import "env" "host_unb_nat"]

let rec is_even (n : int) : bool =
  if n <= 0 then true else is_odd (n - 1)
and is_odd (n : int) : bool =
  if n <= 0 then false else is_even (n - 1)

let rec collatz_even (n : int) : int =
  if n <= 1 then 0
  else if (n lsr 1) land 1 = 0 then collatz_even (n lsr 1)
  else 1 + collatz_odd (n lsr 1)
and collatz_odd (n : int) : int =
  let m = 3 * n + 1 in
  if m <= 1 then 0
  else if m land 1 = 0 then collatz_even m
  else 1 + collatz_odd m

let run_collatz (n : int) : int =
  if n land 1 = 0 then collatz_even n else collatz_odd n
  [@@wasm_export "run_collatz"]

let rec sum_pairs (n : int) (acc : int * int) : int =
  if n <= 0 then
    let (a, b) = acc in a + b
  else
    let (a, b) = acc in
    sum_pairs (n - 1) (a + n, b + 1)

let run_kernel (n : int) (f : float) : float =
  host_log "tick";
  let s = sum_pairs n (1, 2) in
  let ok = host_pred (is_even s) in
  if ok then host_scale f s else host_mix f 1l s "fb"
  [@@wasm_export "run_kernel"]

let hypot_boxed (a : int32) (b : int32) (c : int64) (d : nativeint) : int32 =
  let _ = (host_i64 c, host_nat (host_unb_nat d), b) in
  host_i32 a
  [@@wasm_export "hypot_boxed"]

let leaf_add (x : int) (y : int) : int = x + y [@@wasm_export "leaf_add"]
let echo_bool (b : bool) : bool = host_pred b [@@wasm_export "echo_bool"]
let echo_i64 (v : int64) : int64 = host_i64 v [@@wasm_export "echo_i64"]
let echo_str (s : string) : string = host_log s; s [@@wasm_export "echo_str"]
let echo_unit () : unit = host_log "u" [@@wasm_export "echo_unit"]
"#;
    let typed = check_implementation(Path::new("wasm_e2e.ml"), src, &SemaConfig::default(), None)?;
    let (hloml_spec, _) = lower_typed_module_with_ocmx(&typed, &ImportedOcmxTable::default())?;
    let mut mlir_be = MeliorBackend::new();
    let llvm_mlir = lower_hloml_spec_to_llvm_dialect_with_mode(
        &typed.unit_name,
        &hloml_spec,
        GcRootLoweringMode::WasmLinearShadowStack,
        &mut mlir_be,
    )?;
    check(
        !llvm_mlir.as_str().contains("@olang_frametable_")
            && !llvm_mlir.as_str().contains("statepoint-example")
            && !llvm_mlir.as_str().contains("!llvm.ptr<1>")
            && !llvm_mlir.as_str().contains("volatile")
            && llvm_mlir.as_str().contains("wasm-export-name")
            && llvm_mlir.as_str().contains("wasm-import-module")
            && llvm_mlir.as_str().contains("wasm-import-name"),
        "WasmLinearShadowStack LLVM MLIR invariants hold",
    )?;
    verify_wasm32_codegen_object_and_asm(&llvm_mlir)
}

/// Compiles `llvm_mlir` through [`Llvm23TargetBackend`] for `wasm32-wasip1` and checks `\0asm` + `return_call`.
///
/// # Arguments
/// * `llvm_mlir` - Verified MLIR `llvm` dialect module.
///
/// # Errors
/// Returns [`OlangError`] if `wasm32-wasip1` object or assembly emission fails.
fn verify_wasm32_codegen_object_and_asm(llvm_mlir: &VerifiedMlirText) -> OlangResult<()> {
    let backend = Llvm23TargetBackend::new();
    let triple = TargetTriple::new("wasm32-wasip1")?;
    let src_meta = SourceUnitMetadata::new(
        NonEmptyText::new("Wasm_e2e")?,
        NonEmptyText::new("wasm_e2e.ml")?,
        ".",
        LineNumber::ONE,
    );
    let obj_req = CodegenRequest::new(
        triple.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        src_meta.clone(),
    )
    .with_gc_mode(GcRootLoweringMode::WasmLinearShadowStack);
    let obj_out = compile_llvm_dialect_module(&backend, llvm_mlir, &obj_req)?;
    check(
        obj_out.as_bytes().get(..8) == Some(&[0x00, b'a', b's', b'm', 0x01, 0x00, 0x00, 0x00]),
        "wasm32-wasip1 object begins with valid \\0asm\\x01\\0\\0\\0 header",
    )?;

    let asm_req = CodegenRequest::new(
        triple.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::TargetAssembly,
        src_meta.clone(),
    )
    .with_gc_mode(GcRootLoweringMode::WasmLinearShadowStack);
    let asm_out = compile_llvm_dialect_module(&backend, llvm_mlir, &asm_req)?;
    let asm_text = String::from_utf8_lossy(asm_out.as_bytes());
    check(
        asm_text.contains(".import_module")
            && asm_text.contains(".import_name")
            && asm_text.contains(".export_name")
            && asm_text.contains("run_kernel"),
        "wasm32-wasip1 -O2 assembly contains .import_module, .import_name, and .export_name directives",
    )?;

    let o0_asm_req = CodegenRequest::new(
        triple,
        OptimizationLevel::O0,
        CodegenArtifactKind::TargetAssembly,
        src_meta,
    )
    .with_gc_mode(GcRootLoweringMode::WasmLinearShadowStack);
    let o0_asm_out = compile_llvm_dialect_module(&backend, llvm_mlir, &o0_asm_req)?;
    let o0_asm_text = String::from_utf8_lossy(o0_asm_out.as_bytes());
    check(
        o0_asm_text.contains("return_call"),
        "wasm32-wasip1 assembly emits WebAssembly return_call for mutual tail recursion",
    )
}

/// Covers zero-text [`olang_mlir::LlvmDialectBuilder`] in-memory fast path under `WasmLinearShadowStack`.
///
/// # Errors
/// Returns [`OlangError`] on MLIR construction, verification, or `wasm32-wasip1` translation failure.
#[test]
fn wasm_linear_shadow_stack_direct_llvm_builder_fast_path_covered() -> OlangResult<()> {
    let mut mb = MlirModuleBuilder::new();
    let ds_ty = MlirType::Oml(OmlType::DomainState);
    let val_ty = MlirType::Oml(OmlType::Value);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let f64_ty = MlirType::Builtin(BuiltinScalarType::F64);

    mb.add_function(FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("Ext__peer"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![ds_ty, val_ty],
        ret_types: vec![val_ty],
        blocks: Vec::new(),
        num_ssa_vals: 0,
    });

    let mut fb = FunctionBuilder::new(
        "Simd__kernel",
        SymbolVisibility::Public,
        &[ds_ty, val_ty, i64_ty, f64_ty],
        &[val_ty],
    );
    let args = fb.entry_args().to_vec();
    let ds = args
        .first()
        .copied()
        .unwrap_or_else(|| fb.arith_const_i64(0));
    let arr = args.get(1).copied().unwrap_or(ds);
    let idx = args.get(2).copied().unwrap_or(ds);
    let delta = args.get(3).copied().unwrap_or(ds);

    let ht = fb.emit_op1("oml.header_tag", &[arr], Vec::new(), i64_ty);
    let hw = fb.emit_op1("oml.header_wosize", &[arr], Vec::new(), i64_ty);
    let cur_f = fb
        .oml()
        .float_array_get(arr, idx, BoundsCheckMode::ProvablyInBounds);
    let sum_f = fb.emit_op1("llvm.fadd", &[cur_f, delta], Vec::new(), f64_ty);
    fb.oml()
        .float_array_set(arr, idx, sum_f, BoundsCheckMode::ProvablyInBounds);
    let c0 = fb.arith_const_i64(0);
    let c2 = fb.arith_const_i64(2);
    let shdr = fb.oml().make_header(c2, c0);
    let sblk = fb.oml().alloc_stack_block(shdr);
    let tagged_tag = fb.oml().tag_int(ht);
    let tagged_wo = fb.oml().tag_int(hw);
    fb.oml().store_init(sblk, c0, tagged_tag);
    let loaded_s = fb.oml().load_field(sblk, c0);
    fb.oml().store_init(arr, c0, tagged_wo);
    let loaded_h = fb.oml().load_field(arr, c0);
    let u_a = fb.oml().untag_int(loaded_s);
    let u_b = fb.oml().untag_int(loaded_h);
    let tot = fb.emit_op1("llvm.add", &[u_a, u_b], Vec::new(), i64_ty);
    let tagged_tot = fb.oml().tag_int(tot);
    let out = fb.oml().direct_call(ds, "Ext__peer", &[tagged_tot]);
    fb.func_return(&[out]);
    mb.add_function(fb.finish());

    let mut fb_tail = FunctionBuilder::new(
        "Simd__tail_fwd",
        SymbolVisibility::Public,
        &[ds_ty, val_ty],
        &[val_ty],
    );
    let targs = fb_tail.entry_args().to_vec();
    let tds = targs.first().copied().unwrap_or(ds);
    let tv = targs.get(1).copied().unwrap_or(arr);
    let tres = fb_tail.oml().direct_call(tds, "Ext__peer", &[tv]);
    fb_tail.func_return(&[tres]);
    mb.add_function(fb_tail.finish());

    let oml_mod = mb.finish();
    let session = PersistentMlirSession::new();
    let in_mem = convert_oml_to_llvm_in_memory(
        "Simd",
        &oml_mod,
        GcRootLoweringMode::WasmLinearShadowStack,
        &session,
    )?;
    let printed = in_mem.as_operation().to_string();
    check(
        printed.contains("@Simd__kernel")
            && printed.contains("musttail")
            && !printed.contains("@olang_frametable_")
            && !printed.contains("!llvm.ptr<1>"),
        "direct LlvmDialectBuilder WasmLinearShadowStack module verified",
    )?;
    verify_in_memory_hloml_and_non_leaf_fallback(&session)
}

/// Covers `lower_hloml_spec_to_llvm_in_memory_with_mode` and non-builder fallback when roots cross an extern call.
///
/// # Arguments
/// * `session` - Shared [`PersistentMlirSession`].
///
/// # Errors
/// Returns [`OlangError`] on lowering or verification failure.
fn verify_in_memory_hloml_and_non_leaf_fallback(
    session: &PersistentMlirSession,
) -> OlangResult<()> {
    let typed = check_implementation(
        Path::new("in_mem_w.ml"),
        "let sq (x : int) : int = x * x\n",
        &SemaConfig::default(),
        None,
    )?;
    let (hloml_spec, _) = lower_typed_module_with_ocmx(&typed, &ImportedOcmxTable::default())?;
    let mod_ir = lower_hloml_spec_to_llvm_in_memory_with_mode(
        &typed.unit_name,
        &hloml_spec,
        GcRootLoweringMode::WasmLinearShadowStack,
        session,
    )?;
    check(
        !mod_ir
            .as_operation()
            .to_string()
            .contains("@olang_frametable_"),
        "lower_hloml_spec_to_llvm_in_memory_with_mode omits frametable on Wasm",
    )?;

    let mut mb = MlirModuleBuilder::new();
    let ds_ty = MlirType::Oml(OmlType::DomainState);
    let val_ty = MlirType::Oml(OmlType::Value);
    let mut fb = FunctionBuilder::new(
        "NonLeaf__caller",
        SymbolVisibility::Public,
        &[ds_ty, val_ty],
        &[val_ty],
    );
    let args = fb.entry_args().to_vec();
    let ds = args
        .first()
        .copied()
        .unwrap_or_else(|| fb.arith_const_i64(0));
    let live = args.get(1).copied().unwrap_or(ds);
    let _ = fb.oml().direct_call(ds, "Ext__may_gc", &[live]);
    let c0 = fb.arith_const_i64(0);
    let loaded = fb.oml().load_field(live, c0);
    fb.func_return(&[loaded]);
    mb.add_function(fb.finish());
    let fallback_mod = convert_oml_to_llvm_in_memory(
        "NonLeaf",
        &mb.finish(),
        GcRootLoweringMode::WasmLinearShadowStack,
        session,
    )?;
    check(
        fallback_mod
            .as_operation()
            .to_string()
            .contains("llvm.alloca"),
        "non-empty root_slots falls back to coalesced WasmLinearShadowStack emitter",
    )
}

/// Builds an `oml` fixture exercising indirect `c_ret_void`, escaped passthrough strings, and extern upgrades.
///
/// # Returns
/// Constructed [`olang_mlir::builder::MlirModuleSpec`].
fn build_wasm_edge_oml_fixture() -> olang_mlir::builder::MlirModuleSpec {
    let mut mb = MlirModuleBuilder::new();
    let ds_ty = MlirType::Oml(OmlType::DomainState);
    let val_ty = MlirType::Oml(OmlType::Value);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let cptr_ty = MlirType::Oml(OmlType::CPtr);

    let mut fb_leaf = FunctionBuilder::new(
        "Wedge__quote_exp",
        SymbolVisibility::Public,
        &[cptr_ty, i64_ty],
        &[i64_ty],
    );
    let largs = fb_leaf.entry_args().to_vec();
    let fn_ptr = largs
        .first()
        .copied()
        .unwrap_or_else(|| fb_leaf.arith_const_i64(0));
    let x = largs.get(1).copied().unwrap_or(fn_ptr);
    let c0 = fb_leaf.arith_const_i64(0);
    let ds_sym = fb_leaf.emit_op1(
        "builtin.unrealized_conversion_cast",
        &[c0],
        vec![(
            String::from("sym_name"),
            MlirAttr::Str(String::from("caml_domain_state_ptr")),
        )],
        cptr_ty,
    );
    let _ds = fb_leaf.emit_op1(
        "oml.c_call_noalloc",
        &[ds_sym],
        vec![(
            String::from("wasm_export_name"),
            MlirAttr::Str(String::from("exp_\"q\\s")),
        )],
        ds_ty,
    );
    let _void_ind = fb_leaf.emit_op1(
        "oml.c_call_noalloc",
        &[fn_ptr, x],
        vec![(
            String::from("c_ret_void"),
            MlirAttr::Flag(AttrFlag::Enabled),
        )],
        val_ty,
    );
    fb_leaf.func_return(&[x]);
    mb.add_function(fb_leaf.finish());
    append_wasm_alloc_exp_fn(&mut mb);
    mb.finish()
}

/// Appends `@alloc_exp` exercising duplicate `extern_fn` upgrade (`LeafNoGc` -> `MayCollect` + `wasm_import`).
///
/// # Arguments
/// * `mb` - Target [`MlirModuleBuilder`].
fn append_wasm_alloc_exp_fn(mb: &mut MlirModuleBuilder) {
    let ds_ty = MlirType::Oml(OmlType::DomainState);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let cptr_ty = MlirType::Oml(OmlType::CPtr);
    let mut fb_may =
        FunctionBuilder::new("alloc_exp", SymbolVisibility::Public, &[i64_ty], &[i64_ty]);
    let margs = fb_may.entry_args().to_vec();
    let mx = margs
        .first()
        .copied()
        .unwrap_or_else(|| fb_may.arith_const_i64(0));
    let mc0 = fb_may.arith_const_i64(0);
    let mc1 = fb_may.arith_const_i64(1);
    let mds_sym = fb_may.emit_op1(
        "builtin.unrealized_conversion_cast",
        &[mc0],
        vec![(
            String::from("sym_name"),
            MlirAttr::Str(String::from("caml_domain_state_ptr")),
        )],
        cptr_ty,
    );
    let mds = fb_may.emit_op1(
        "oml.c_call_noalloc",
        &[mds_sym],
        vec![(
            String::from("wasm_export_name"),
            MlirAttr::Str(String::from("alloc_exp")),
        )],
        ds_ty,
    );
    let imp_sym = fb_may.emit_op1(
        "builtin.unrealized_conversion_cast",
        &[mc0],
        vec![(
            String::from("sym_name"),
            MlirAttr::Str(String::from("host_dup")),
        )],
        cptr_ty,
    );
    let _r1 = fb_may.emit_op1("oml.c_call_noalloc", &[imp_sym, mx], Vec::new(), i64_ty);
    let hdr = fb_may.oml().make_header(mc1, mc0);
    let blk1 = fb_may.oml().alloc_small(mds, hdr);
    let _r2 = fb_may.emit_op1(
        "oml.c_call_noalloc",
        &[imp_sym, mx],
        vec![
            (
                String::from("wasm_import_module"),
                MlirAttr::Str(String::from("m\"1")),
            ),
            (
                String::from("wasm_import_name"),
                MlirAttr::Str(String::from("n\\1")),
            ),
            (
                String::from("wasm_may_gc"),
                MlirAttr::Flag(AttrFlag::Enabled),
            ),
            (
                String::from("c_ret_void"),
                MlirAttr::Flag(AttrFlag::Disabled),
            ),
        ],
        i64_ty,
    );
    let _loaded = fb_may.oml().load_field(blk1, mc0);
    let _blk2 = fb_may.oml().alloc_small(mds, hdr);
    let _partial = fb_may.emit_op1(
        "oml.c_call_noalloc",
        &[imp_sym, mx],
        vec![(
            String::from("wasm_import_module"),
            MlirAttr::Str(String::from("partial_only")),
        )],
        i64_ty,
    );
    fb_may.func_return(&[mx]);
    mb.add_function(fb_may.finish());
}

/// Covers remaining `oml_to_llvm` and `hloml_to_oml` branches (escaping, indirect void FFI, non-`abi_sig` imports, modes).
///
/// # Errors
/// Returns [`OlangError`] on MLIR verification failure.
#[test]
fn wasm_export_import_edge_branches_across_gc_modes_covered() -> OlangResult<()> {
    let mut be = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut be).register_olang_dialects()?;
    let oml_spec = build_wasm_edge_oml_fixture();
    for mode in [
        GcRootLoweringMode::WasmLinearShadowStack,
        GcRootLoweringMode::ShadowStackFallback,
        GcRootLoweringMode::StatepointStackmaps,
    ] {
        let ver = convert_oml_to_llvm_verified_with_mode("Wedge", &oml_spec, mode, &engine)?;
        check(
            ver.as_str().contains("wasm-export-name")
                && ver.as_str().contains("wasm-import-module"),
            "all 3 GC modes verify wasm-export-name and wasm-import-module passthroughs",
        )?;
    }
    verify_raw_hloml_wasm_import_without_abi_sig(&engine)?;
    verify_closure_shim_coercions_and_dead_block_args(&engine)
}

/// Covers `emit_closure_ccc_shims` parameter/result coercions (`!oml.fiber` + `f64`) and dead block args.
///
/// # Arguments
/// * `engine` - Dialect-registered [`MlirEngine`].
///
/// # Errors
/// Returns [`OlangError`] on conversion or verification failure.
fn verify_closure_shim_coercions_and_dead_block_args(
    engine: &MlirEngine<'_, olang_mlir::DialectsRegistered>,
) -> OlangResult<()> {
    let raw_oml = r#"
module {
  func.func @Shim__fib_f64(%ds: !oml.domain_state, %k: !oml.fiber, %v: !oml.value) -> f64 {
    %f = arith.constant 3.5 : f64
    return %f : f64
  }
  func.func @Shim__entry(%ds: !oml.domain_state) -> !oml.value {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c247 = arith.constant 247 : i64
    %h1 = "oml.make_header"(%c1, %c0) : (i64, i64) -> !oml.header
    %b0 = "oml.alloc_small"(%ds, %h1) : (!oml.domain_state, !oml.header) -> !oml.value
    %b_dead = "oml.alloc_small"(%ds, %h1) : (!oml.domain_state, !oml.header) -> !oml.value
    %fib = "oml.alloc_fiber"(%b0, %b0, %b0) : (!oml.value, !oml.value, !oml.value) -> !oml.fiber
    %fib_v = builtin.unrealized_conversion_cast %fib : !oml.fiber to !oml.value
    %hc = "oml.make_header"(%c3, %c247) : (i64, i64) -> !oml.header
    %g = "oml.const_block_global"() {sym_name = "Shim__fib_f64"} : () -> !oml.value
    %cp = builtin.unrealized_conversion_cast %g : !oml.value to !oml.c_ptr {sym_name = "Shim__fib_f64"}
    %cl = "oml.alloc_closure"(%ds, %hc, %cp, %c1, %fib_v) : (!oml.domain_state, !oml.header, !oml.c_ptr, i64, !oml.value) -> !oml.value
    %cmp = arith.constant true
    cf.cond_br %cmp, ^bb1(%cl, %b_dead : !oml.value, !oml.value), ^bb1(%b0, %b_dead : !oml.value, !oml.value)
  ^bb1(%live_p: !oml.value, %dead_p: !oml.value):
    return %live_p : !oml.value
  }
}
"#;
    let llvm = olang_lower_oml::run_opt_pipeline(
        olang_types::compiler::OptPassPipeline::ConvertOmlToLlvmWasm,
        "shim_coerce.mlir",
        raw_oml,
        engine,
    )?;
    check(
        llvm.as_str().contains("@__olang_cshim_Shim__fib_f64")
            && llvm.as_str().contains("llvm.inttoptr")
            && llvm.as_str().contains("llvm.bitcast"),
        "closure ccc shim coerces !oml.fiber param and f64 return cleanly",
    )
}

/// Covers `hloml.external_call` carrying `wasm_import_module`/`wasm_import_name` without `abi_sig`.
///
/// # Arguments
/// * `engine` - Dialect-registered [`MlirEngine`].
///
/// # Errors
/// Returns [`OlangError`] on conversion or verification failure.
fn verify_raw_hloml_wasm_import_without_abi_sig(
    engine: &MlirEngine<'_, olang_mlir::DialectsRegistered>,
) -> OlangResult<()> {
    let raw_hloml = r#"
module {
  func.func @raw_imp(%x: !hloml.val) -> !hloml.val {
    %0 = "hloml.external_call"(%x) {noalloc = false, primitive = "raw_host_fn", wasm_import_module = "raw_m", wasm_import_name = "raw_n"} : (!hloml.val) -> !hloml.val
    %1 = "hloml.external_call"(%0) {noalloc = true, primitive = "raw_leaf_fn", wasm_import_module = "raw_m", wasm_import_name = "raw_leaf"} : (!hloml.val) -> !hloml.val
    %2 = "hloml.external_call"(%1) {noalloc = true, primitive = "raw_partial_fn", wasm_import_module = "raw_m"} : (!hloml.val) -> !hloml.val
    return %2 : !hloml.val
  }
}
"#;
    let oml = olang_lower_oml::run_opt_pipeline(
        olang_types::compiler::OptPassPipeline::ConvertHlomlToOml,
        "raw_imp.mlir",
        raw_hloml,
        engine,
    )?;
    let llvm = olang_lower_oml::run_opt_pipeline(
        olang_types::compiler::OptPassPipeline::ConvertOmlToLlvmWasm,
        "raw_imp.mlir",
        oml.as_str(),
        engine,
    )?;
    check(
        llvm.as_str().contains("raw_host_fn") && llvm.as_str().contains("raw_leaf_fn"),
        "non-abi_sig wasm_import external_call lowers cleanly to Wasm LLVM IR",
    )
}
