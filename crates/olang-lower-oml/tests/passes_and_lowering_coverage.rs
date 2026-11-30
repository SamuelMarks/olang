// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! End-to-end OCaml 5.5.2 and targeted MLIR tests covering `hloml_passes`, `hloml_to_oml`, `oml_passes`, and `oml_to_llvm`.

use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::lower_typed_module_to_spec;
use olang_lower_oml::{
    hloml_passes::{
        canonicalize_hloml, devirtualize_closures, fuse_local_effects, optimize_hloml,
        specialize_modules, unbox_scalars_and_fold,
    },
    hloml_to_oml::convert_hloml_to_oml,
    lower_hloml_spec_to_llvm_dialect, lower_hloml_spec_to_oml,
    mlir_parser::parse_verified_mlir_to_spec,
    oml_passes::{coalesce_young_allocs, elim_write_barriers, optimize_oml, prune_leaf_safepoints},
    oml_to_llvm::convert_oml_to_llvm_verified,
    run_opt_pipeline,
};
use olang_mlir::{MeliorBackend, MlirEngine, Unregistered, VerifiedMlirText};
use olang_sema::{SemaConfig, check_implementation};
use olang_types::compiler::OptPassPipeline;

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure diagnostic string.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "passes_and_lowering_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Lowers an OCaml 5.5.2 implementation string all the way through `hloml -> oml -> llvm`.
///
/// # Arguments
/// * `unit` - Compilation unit stem.
/// * `src` - OCaml 5.5.2 implementation source.
///
/// # Returns
/// Pair of verified `(oml_mlir, llvm_mlir)` textual modules.
///
/// # Errors
/// Returns [`OlangError`] on frontend, lowering, or MLIR verification errors.
fn lower_ocaml_full_pipeline(unit: &str, src: &str) -> OlangResult<(String, String)> {
    let filename = format!("{unit}.ml");
    let typed = check_implementation(Path::new(&filename), src, &SemaConfig::default(), None)?;
    let hloml_spec = lower_typed_module_to_spec(&typed)?;
    let _ = canonicalize_hloml(&hloml_spec);
    let mut b2 = MeliorBackend::new();
    let oml_v = lower_hloml_spec_to_oml(unit, &hloml_spec, &mut b2)?;
    let mut b3 = MeliorBackend::new();
    let llvm_v = lower_hloml_spec_to_llvm_dialect(unit, &hloml_spec, &mut b3)?;
    Ok((oml_v.as_str().to_owned(), llvm_v.as_str().to_owned()))
}

/// Exercises full OCaml 5.5.2 surface features through `hloml -> oml -> llvm` lowering.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn end_to_end_ocaml55_surface_programs_lower_to_llvm() -> OlangResult<()> {
    let prog_scalars_and_adts = r#"
type color = Red | Green | Blue | Rgb of int * int * int
type rec_box = { mutable plain : int; mutable atom : int [@atomic] }
external c_fast : int -> int = "c_fast_stub" [@@noalloc]
external c_gc : int -> int = "c_gc_stub"

let arith_ops x y =
  let a = (x + y) - (x * y) in
  let b = (x / y) + (x mod y) in
  let c = (x land y) lor (x lxor (lnot y)) in
  let d = (x lsl 1) + (x lsr 1) + (x asr 1) in
  let cmp = if x = y && x <> y || x < y && x <= y || x > y && x >= y || x == y || x != y then 1 else 0 in
  a + b + c + d + cmp + (-x)

let float_and_boxed (fx : float) (fy : float) (i32a : int32) (i64a : int64) (na : nativeint) =
  let fs = (fx +. fy) -. (fx *. fy) /. fy in
  let fn_neg = -. fs in
  let fc = if fx = fy || fx < fy || fx <= fy || fx > fy || fx >= fy then fn_neg else fs in
  let _ = (i32a, i64a, na, fc, 'z', "hello", [| 1; 2 |], [| 1.5; 2.5 |], [|: 3; 4 :|]) in
  c_fast 1 + c_gc 2

let adt_and_atomic (c : color) (r : rec_box) (pv : [ `TagA | `TagB of int ]) =
  r.plain <- 7;
  Atomic.Loc.set [%atomic.loc r.atom] 10;
  let old = Atomic.Loc.exchange [%atomic.loc r.atom] 11 in
  let ok = Atomic.Loc.compare_and_set [%atomic.loc r.atom] 11 12 in
  let prev = Atomic.Loc.fetch_and_add [%atomic.loc r.atom] 3 in
  let cur = Atomic.Loc.get [%atomic.loc r.atom] in
  let m1 = match c with Red -> 0 | Green -> 1 | Blue -> 2 | Rgb (x, y, z) -> x + y + z in
  let m2 = match pv with `TagA -> 0 | `TagB v -> v in
  let _ = ok in
  r.plain + old + prev + cur + m1 + m2
"#;
    let (oml1, llvm1) = lower_ocaml_full_pipeline("scalars_adts", prog_scalars_and_adts)?;
    check(oml1.contains("oml.atomic_field_xchg_seqcst"), "atomic xchg")?;
    check(
        llvm1.contains("@olang_frametable_scalars_adts"),
        "frametable 1",
    )?;

    let prog_closures_modules_objects_exns = r"
exception Boom of int

module type S = sig
  val base : int
  val bump : int -> int
end

module Make (M : S) = struct
  let run z = M.bump (z + M.base)
end

module BaseImpl = struct
  let base = 5
  let bump k = k + 1
end

module Inst = Make (BaseImpl)

let use_mod_dep (module M : S) x = M.bump (x + M.base)

let rec even n = if n = 0 then true else odd (n - 1)
and odd n = if n = 0 then false else even (n - 1)

let curried a b c = a + b + c

let obj_and_loops n =
  let o = object
    val mutable cnt = 0
    method inc d = cnt <- cnt + d; cnt
    method dup = {< cnt = 1 >}
  end in
  let o2 = o#dup in
  let s = ref 0 in
  for i = 0 to n do
    s := !s + i
  done;
  while !s < 10 do
    s := !s + 1
  done;
  let partial = curried 1 in
  let full = partial 2 3 in
  let tried = try if n > 100 then raise (Boom 9) else full with Boom v -> v in
  let _ = (even 4, Inst.run 3, use_mod_dep (module BaseImpl : S) 2) in
  (o#inc 1) + (o2#inc 2) + !s + tried
";
    let (oml2, llvm2) =
        lower_ocaml_full_pipeline("closures_mods", prog_closures_modules_objects_exns)?;
    check(oml2.contains("oml.push_exn_trap"), "trap lowered")?;
    check(llvm2.contains("llvm.func"), "llvm2 funcs")?;
    Ok(())
}

/// Multi-block HLOML scalar constant-folding and loop-carried scalar unboxing fixture.
const FOLD_AND_LOOP_IR: &str = r#"
module {
  func.func @fold_all(%x_rt: !hloml.int, %f0: f64, %i32_0: i32, %i64_0: i64) -> (!hloml.int, !hloml.float, !hloml.int32, !hloml.int64, !hloml.nativeint) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %cm1 = arith.constant -1 : i64
    %cmin = arith.constant -4611686018427387904 : i64
    %cf1 = arith.constant 2.5 : f64
    %cf2 = arith.constant 0.5 : f64
    %i0 = "hloml.const_int"(%c0) : (i64) -> !hloml.int
    %i1 = "hloml.const_int"(%c1) : (i64) -> !hloml.int
    %i3 = "hloml.const_int"(%c3) : (i64) -> !hloml.int
    %i10 = "hloml.const_int"(%c10) : (i64) -> !hloml.int
    %i100 = "hloml.const_int"(%c100) : (i64) -> !hloml.int
    %im1 = "hloml.const_int"(%cm1) : (i64) -> !hloml.int
    %imin = "hloml.const_int"(%cmin) : (i64) -> !hloml.int

    %id_a = "hloml.int_add"(%x_rt, %i0) : (!hloml.int, !hloml.int) -> !hloml.int
    %id_b = "hloml.int_add"(%i0, %id_a) : (!hloml.int, !hloml.int) -> !hloml.int
    %id_c = "hloml.int_sub"(%id_b, %i0) : (!hloml.int, !hloml.int) -> !hloml.int
    %id_d = "hloml.int_mul"(%id_c, %i1) : (!hloml.int, !hloml.int) -> !hloml.int
    %id_e = "hloml.int_mul"(%i1, %id_d) : (!hloml.int, !hloml.int) -> !hloml.int

    %a1 = "hloml.int_add"(%i10, %i3) : (!hloml.int, !hloml.int) -> !hloml.int
    %a2 = "hloml.int_sub"(%a1, %i1) : (!hloml.int, !hloml.int) -> !hloml.int
    %a3 = "hloml.int_mul"(%a2, %i3) : (!hloml.int, !hloml.int) -> !hloml.int
    %a4 = "hloml.int_div"(%a3, %i3) : (!hloml.int, !hloml.int) -> !hloml.int
    %a5 = "hloml.int_rem"(%a4, %i10) : (!hloml.int, !hloml.int) -> !hloml.int
    %ov_d = "hloml.int_div"(%imin, %im1) : (!hloml.int, !hloml.int) -> !hloml.int
    %ov_r = "hloml.int_rem"(%imin, %im1) : (!hloml.int, !hloml.int) -> !hloml.int
    %dz = "hloml.int_div"(%i10, %i0) : (!hloml.int, !hloml.int) -> !hloml.int
    %rz = "hloml.int_rem"(%i10, %i0) : (!hloml.int, !hloml.int) -> !hloml.int
    %b_and = "hloml.int_and"(%a5, %ov_d) : (!hloml.int, !hloml.int) -> !hloml.int
    %b_or = "hloml.int_or"(%b_and, %ov_r) : (!hloml.int, !hloml.int) -> !hloml.int
    %b_xor = "hloml.int_xor"(%b_or, %i3) : (!hloml.int, !hloml.int) -> !hloml.int
    %s_shl = "hloml.int_shl"(%b_xor, %i1) : (!hloml.int, !hloml.int) -> !hloml.int
    %s_lshr = "hloml.int_lshr"(%s_shl, %i1) : (!hloml.int, !hloml.int) -> !hloml.int
    %s_ashr = "hloml.int_ashr"(%s_lshr, %i1) : (!hloml.int, !hloml.int) -> !hloml.int
    %bad_sh = "hloml.int_shl"(%s_ashr, %i100) : (!hloml.int, !hloml.int) -> !hloml.int
    %neg = "hloml.int_neg"(%i3) : (!hloml.int) -> !hloml.int

    %p_eq = "hloml.cmp"(%i3, %i3) {predicate = "eq"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %p_ne = "hloml.cmp"(%i3, %i10) {predicate = "ne"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %p_lt = "hloml.cmp"(%i3, %i10) {predicate = "lt"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %p_le = "hloml.cmp"(%i3, %i3) {predicate = "le"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %p_gt = "hloml.cmp"(%i10, %i3) {predicate = "gt"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %p_ge = "hloml.cmp"(%i3, %i10) {predicate = "ge"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %p_peq = "hloml.cmp"(%i3, %i10) {predicate = "phys_eq"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %p_pne = "hloml.cmp"(%i3, %i10) {predicate = "phys_ne"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %p_unk = "hloml.cmp"(%i3, %i10) {predicate = "custom_unknown"} : (!hloml.int, !hloml.int) -> !hloml.bool

    %kcf1 = "hloml.const_float"(%cf1) : (f64) -> !hloml.float
    %kcf2 = "hloml.const_float"(%cf2) : (f64) -> !hloml.float
    %kfa = "hloml.float_add"(%kcf1, %kcf2) : (!hloml.float, !hloml.float) -> !hloml.float
    %kfs = "hloml.float_sub"(%kfa, %kcf2) : (!hloml.float, !hloml.float) -> !hloml.float
    %kfm = "hloml.float_mul"(%kfs, %kcf2) : (!hloml.float, !hloml.float) -> !hloml.float
    %kfd = "hloml.float_div"(%kfm, %kcf2) : (!hloml.float, !hloml.float) -> !hloml.float
    %kfn = "hloml.float_neg"(%kfd) : (!hloml.float) -> !hloml.float

    %bf = "hloml.const_float"(%f0) : (f64) -> !hloml.float
    %bi32 = "hloml.box_int32"(%i32_0) : (i32) -> !hloml.int32
    %bi32_dup = "hloml.box_int32"(%i32_0) : (i32) -> !hloml.int32
    %bi64 = "hloml.box_int64"(%i64_0) : (i64) -> !hloml.int64
    %bi64_dup = "hloml.box_int64"(%i64_0) : (i64) -> !hloml.int64
    %bni = "hloml.box_nativeint"(%i64_0) : (i64) -> !hloml.nativeint
    %bni_dup = "hloml.box_nativeint"(%i64_0) : (i64) -> !hloml.nativeint

    %f_sub = "hloml.float_sub"(%bf, %kfn) : (!hloml.float, !hloml.float) -> !hloml.float
    %f_mul = "hloml.float_mul"(%f_sub, %bf) : (!hloml.float, !hloml.float) -> !hloml.float
    %f_div = "hloml.float_div"(%f_mul, %bf) : (!hloml.float, !hloml.float) -> !hloml.float
    %f_neg = "hloml.float_neg"(%f_div) : (!hloml.float) -> !hloml.float

    %raw_t = "hloml.switch_int"(%p_eq) {cases = array<i64: 0, 1>} : (!hloml.bool) -> i1
    cf.cond_br %raw_t, ^bb1(%f_neg, %bi32_dup, %bi64_dup, %bni_dup : !hloml.float, !hloml.int32, !hloml.int64, !hloml.nativeint), ^bb2(%bf, %bi32, %bi64, %bni : !hloml.float, !hloml.int32, !hloml.int64, !hloml.nativeint)
  ^bb1(%lf: !hloml.float, %li32: !hloml.int32, %li64: !hloml.int64, %lni: !hloml.nativeint):
    %lf2 = "hloml.float_add"(%lf, %bf) : (!hloml.float, !hloml.float) -> !hloml.float
    %raw_f = "hloml.switch_int"(%p_ge) {cases = array<i64: 0, 1>} : (!hloml.bool) -> i1
    cf.cond_br %raw_f, ^bb1(%lf2, %li32, %li64, %lni : !hloml.float, !hloml.int32, !hloml.int64, !hloml.nativeint), ^bb2(%lf2, %li32, %li64, %lni : !hloml.float, !hloml.int32, !hloml.int64, !hloml.nativeint)
  ^bb2(%rf: !hloml.float, %ri32: !hloml.int32, %ri64: !hloml.int64, %rni: !hloml.nativeint):
    %sum1 = "hloml.int_add"(%neg, %bad_sh) : (!hloml.int, !hloml.int) -> !hloml.int
    %sum2 = "hloml.int_add"(%dz, %rz) : (!hloml.int, !hloml.int) -> !hloml.int
    %sum3 = "hloml.int_add"(%sum1, %sum2) : (!hloml.int, !hloml.int) -> !hloml.int
    %sum4 = "hloml.int_add"(%sum3, %id_e) : (!hloml.int, !hloml.int) -> !hloml.int
    return %sum4, %rf, %ri32, %ri64, %rni : !hloml.int, !hloml.float, !hloml.int32, !hloml.int64, !hloml.nativeint
  }
}
"#;

/// Exercises `hloml-unbox-scalars-and-fold` across 63-bit constants, floats, boxed ints, and loop parameters.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn hloml_optimization_passes_comprehensive() -> OlangResult<()> {
    let mut be = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut be).register_olang_dialects()?;
    let spec = parse_verified_mlir_to_spec(
        "fold.mlir",
        &VerifiedMlirText::new(FOLD_AND_LOOP_IR.to_owned()),
    )?;
    let opt_spec = unbox_scalars_and_fold(&spec);
    let _ = engine.build_and_verify_module("fold_hloml", &opt_spec)?;
    let oml_fold = convert_hloml_to_oml(&opt_spec)?;
    let _ = engine.build_and_verify_module("fold_oml", &oml_fold)?;
    Ok(())
}

/// Exercises functor specialization, recursive closures, and over-application devirtualization.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn functor_and_rec_closure_passes_covered() -> OlangResult<()> {
    let mut be = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut be).register_olang_dialects()?;
    let mod_rec_over = r#"
module {
  func.func private @func_body(%m: !hloml.module) -> !hloml.module {
    %c0 = arith.constant 0 : i64
    %i0 = "hloml.const_int"(%c0) : (i64) -> !hloml.int
    %v = "hloml.unpack_module"(%m, %i0) : (!hloml.module, !hloml.int) -> !hloml.val
    %out = "hloml.pack_module"(%v) : (!hloml.val) -> !hloml.module
    return %out : !hloml.module
  }

  func.func private @mk_adder(%a: !hloml.int) -> !hloml.closure {
    %cl = "hloml.make_closure"(%a) {arity = 1 : i64, callee = @inner_add} : (!hloml.int) -> !hloml.closure
    return %cl : !hloml.closure
  }

  func.func private @inner_add(%env: !hloml.int, %b: !hloml.int) -> !hloml.int {
    %s = "hloml.int_add"(%env, %b) : (!hloml.int, !hloml.int) -> !hloml.int
    return %s : !hloml.int
  }

  func.func private @rec_f(%self: !hloml.closure, %x: !hloml.int) -> !hloml.int {
    return %x : !hloml.int
  }

  func.func @test_entry(%f_mod: !hloml.module, %x: !hloml.int, %y: !hloml.int) -> !hloml.int {
    %bx = "hloml.box_val"(%x) : (!hloml.int) -> !hloml.val
    %m = "hloml.pack_module"(%bx) : (!hloml.val) -> !hloml.module
    %app_m = "hloml.apply_functor"(%f_mod, %m) {callee = @func_body} : (!hloml.module, !hloml.module) -> !hloml.module
    %c0 = arith.constant 0 : i64
    %i0 = "hloml.const_int"(%c0) : (i64) -> !hloml.int
    %unp = "hloml.unpack_module"(%app_m, %i0) : (!hloml.module, !hloml.int) -> !hloml.val
    %unb = "hloml.unbox_val"(%unp) : (!hloml.val) -> !hloml.int

    %over_cl = "hloml.make_closure"() {arity = 1 : i64, callee = @mk_adder} : () -> !hloml.closure
    %over_res = "hloml.apply"(%over_cl, %unb, %y) : (!hloml.closure, !hloml.int, !hloml.int) -> !hloml.int

    %rcl = "hloml.make_rec_closures"() {arities = array<i64: 1>, callees = "rec_f"} : () -> !hloml.closure
    %rres = "hloml.apply"(%rcl, %over_res) : (!hloml.closure, !hloml.int) -> !hloml.int
    return %rres : !hloml.int
  }
}
"#;
    let sp2 = parse_verified_mlir_to_spec(
        "mod_rec_over.mlir",
        &VerifiedMlirText::new(mod_rec_over.to_owned()),
    )?;
    let _ = specialize_modules(&sp2);
    let _ = devirtualize_closures(&sp2);
    let _ = fuse_local_effects(&sp2);
    let opt2 = optimize_hloml(&sp2);
    let oml2 = convert_hloml_to_oml(&opt2)?;
    let oml2_opt = optimize_oml(&oml2);
    let _ = elim_write_barriers(&oml2);
    let _ = coalesce_young_allocs(&oml2);
    let _ = prune_leaf_safepoints(&oml2);
    let _ = convert_oml_to_llvm_verified("mod_rec_over", &oml2_opt, &engine)?;
    let _ = run_opt_pipeline(
        OptPassPipeline::RoundtripOnly,
        "<stdin>",
        "module {}",
        &engine,
    )?;
    Ok(())
}
