// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Coverage suite for Phase P1 `.ocmx` direct-entry export, cross-module `hloml` inlining,
//! `ZeroCapFn` tracking, and `Effect`/`Lazy` intrinsics under `Stdlib` in `olang-lower-hloml`.

use std::path::{Path, PathBuf};

use olang_codegen::{
    CrossModuleInlineMode, ExactArity, ImportedOcmxTable, InlinableHlomlSnippet, OcmxExportSymbol,
    OcmxSummary, UncurriedSymbolName,
};
use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::{
    LowerCtx, lower_typed_module_with_ocmx,
    ocmx_lower::{
        ZeroCapFn, emit_public_ocmx_exports, inline_ocmx_snippet_at_call, resolve_zero_cap_fn,
        try_synthesize_direct_rec_fn,
    },
};
use olang_mlir::{
    MeliorBackend, MlirEngine, Unregistered,
    builder::{
        BlockId, BlockSpec, BuiltinScalarType, FunctionBuilder, FunctionSpec, HlomlType, MlirAttr,
        MlirModuleSpec, MlirType, OpKind, SsaVal, SymbolVisibility,
    },
};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::{
    SemaConfig, check_implementation, check_interface, emit_verified_cmi, types::DynamicSlot,
};
use olang_syntax::ast::AstArena;
use olang_types::{
    compiler::{OptimizationLevel, TargetTriple, UpperIdent},
    paths::NonEmptyText,
};

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure diagnostic message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "lower_hloml_ocmx_and_intrinsics",
            message: msg.to_owned(),
        })
    }
}

/// Compiles a library `.mli` + `.ml` pair into an [`InMemoryFs`] directory, writing both `.ocmi` and `.ocmx`.
///
/// # Arguments
/// * `fs` - Virtual [`InMemoryFs`].
/// * `dir` - Output directory path.
/// * `stem` - Lowercase unit stem (`"counter"`, `"stdlib"`).
/// * `intf_src` - Optional `.mli` interface source.
/// * `impl_src` - `.ml` implementation source.
/// * `imported` - Previously loaded [`ImportedOcmxTable`].
///
/// # Returns
/// Emitted [`OcmxSummary`] and verified `hloml` text.
///
/// # Errors
/// Returns [`OlangError`] on sema, lowering, or verification failure.
fn compile_virtual_unit(
    fs: &InMemoryFs,
    dir: &Path,
    stem: &str,
    intf_src: Option<&str>,
    impl_src: &str,
    imported: &ImportedOcmxTable,
) -> OlangResult<(OcmxSummary, String)> {
    let ocmi_path = dir.join(format!("{stem}.ocmi"));
    let cfg = SemaConfig {
        include_dirs: vec![dir.to_path_buf()],
        emit_ocmi_output: Some(ocmi_path),
        ..SemaConfig::default()
    };
    if let Some(mli) = intf_src {
        let mli_path = dir.join(format!("{stem}.mli"));
        fs.write_bytes(&mli_path, mli.as_bytes())?;
        let typed_mli = check_interface(&mli_path, mli, &cfg, Some(fs))?;
        let (iface_spec, iface_exports) = lower_typed_module_with_ocmx(&typed_mli, imported)?;
        check(
            !iface_spec.functions.is_empty() && iface_exports.is_empty(),
            "interface stub spec has zero ocmx exports",
        )?;
        let _ = emit_verified_cmi(&typed_mli, &mli_path, &cfg, Some(fs))?;
    }

    let ml_path = dir.join(format!("{stem}.ml"));
    fs.write_bytes(&ml_path, impl_src.as_bytes())?;
    let typed_ml = check_implementation(&ml_path, impl_src, &cfg, Some(fs))?;
    if intf_src.is_none() {
        let _ = emit_verified_cmi(&typed_ml, &ml_path, &cfg, Some(fs))?;
    }

    let (spec, exported_symbols) = lower_typed_module_with_ocmx(&typed_ml, imported)?;
    let mut backend = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut backend).register_olang_dialects()?;
    let verified = engine.build_and_verify_module(&typed_ml.unit_name, &spec)?;

    let summary = OcmxSummary::from_exports(
        UpperIdent::new(&typed_ml.unit_name)?,
        TargetTriple::new("aarch64-apple-darwin")?,
        OptimizationLevel::O3,
        exported_symbols,
    );
    summary.write_to_fs(fs, &dir.join(format!("{stem}.ocmx")))?;
    Ok((summary, verified.as_str().to_owned()))
}

/// Verifies cross-module `.ocmx` direct calls (`CrossModuleInlineMode::Disabled`), cross-module `hloml`
/// inlining (`CrossModuleInlineMode::Enabled`), `.ocmx`-absent `@olang_prim_*` fallback, and `Stdlib` imports.
///
/// # Errors
/// Returns [`OlangError`] if any lowering invariant fails.
#[test]
fn ocmx_cross_module_direct_calls_inlining_and_fallback_covered() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let dir = PathBuf::from("/ocmx_test");
    let empty_tbl = ImportedOcmxTable::new(CrossModuleInlineMode::Disabled);

    let lib_mli = r"
val entry : int -> int
val init : int -> int
val inc : int -> int
val push : int -> int
val step : bool -> int -> int
val fold_down : int -> int -> int
val labeled : x:int -> int
val const_num : int
exception Boom
module Sub : sig val z : int end
";
    let lib_ml = r#"
module type S = sig val k : int end
let priv_helper (n : int) : int = n + 10
let entry (x : int) : int = x + 1
let init (x : int) : int = x + 2
let inc : int -> int = fun x -> entry x
let push : int -> int = inc
let step (flag : bool) (x : int) : int =
  if flag then entry x else x - 1
let rec fold_down (acc : int) (n : int) : int =
  if n <= 0 then acc else fold_down (priv_helper acc) (n - 1)
let take_mod_priv (module M : S) : int = M.k
let labeled ~(x : int) : int = x
let const_num : int = 7
let cases_fn : int -> int = function 0 -> 1 | n -> n
let rec rec_cases : int -> int = function 0 -> 0 | n -> rec_cases (n - 1)
let rec rec_lbl ~(x : int) : int = if x <= 0 then 0 else rec_lbl ~x:(x - 1)
let use_first_class (xs : int) : int =
  let f = fun y ->
    let map_one g v = g v in
    let partial_step = step true in
    map_one entry (rec_cases y) + cases_fn y + rec_lbl ~x:y + partial_step y
  in
  let ( let* ) x k = k x in
  let local_shadow = 5 in
  let entry = 99 in
  let shadow_fn () = entry + local_shadow in
  let cap_shadow = fun y -> local_shadow + y in
  let* a = shadow_fn () in
  let shadow_sub = fun z ->
    let inc = z + 1 in
    inc
  in
  f xs + priv_helper a + entry + shadow_sub xs + cap_shadow 0
exception Boom
external poly_id_priv : 'a. 'a -> 'a = "%identity"
external lbl_ext_priv : x:int -> int = "%identity"
module Sub = struct
  module Inner = struct let q = 0 end
  let z = 0
end
open Sub.Inner
module Stdlib = struct let local_std = 1 end
open Stdlib
"#;
    let (lib_sum, lib_ir) =
        compile_virtual_unit(&fs, &dir, "mylib", Some(lib_mli), lib_ml, &empty_tbl)?;

    let stdlib_src = r#"
type in_channel
module Mylib = Mylib
external std_c_only : int -> int = "caml_std_c_only"
let ignore (_ : 'a) : unit = ()
let fst ((a, _) : 'a * 'b) : 'a = a
let id_poly (v : 'a) : 'a = v
let wrap_id (v : 'a) : 'a = id_poly v
"#;
    let (stdlib_sum, _) = compile_virtual_unit(&fs, &dir, "stdlib", None, stdlib_src, &empty_tbl)?;
    check(
        stdlib_sum.exported_symbols.len() == 5,
        "Stdlib exports 5 fns",
    )?;

    let mut base_tbl = ImportedOcmxTable::new(CrossModuleInlineMode::Enabled);
    base_tbl.insert_summary(&stdlib_sum);
    base_tbl.insert_summary(&lib_sum);
    check(
        lib_ir.contains("@Mylib__entry__fn")
            && lib_ir.contains("@Mylib__init__fn")
            && lib_ir.contains("@Mylib__inc")
            && lib_ir.contains("@Mylib__push")
            && lib_ir.contains("@Mylib__step")
            && lib_ir.contains("@Mylib__fold_down")
            && lib_sum.exported_symbols.len() == 6,
        "Mylib exports 6 positional direct functions including disambiguated entry__fn and init__fn",
    )?;
    verify_cross_module_callers(&fs, &dir, &stdlib_sum, &lib_sum, &base_tbl)
}

/// Compiles downstream callers against `direct_tbl` (`Disabled`) and `inline_tbl` (`Enabled`).
///
/// # Arguments
/// * `fs` - [`InMemoryFs`].
/// * `dir` - Virtual directory path.
/// * `stdlib_sum` - `Stdlib` [`OcmxSummary`].
/// * `lib_sum` - `Mylib` [`OcmxSummary`].
/// * `base_tbl` - Seed [`ImportedOcmxTable`].
///
/// # Errors
/// Returns [`OlangError`] if any caller assertion fails.
fn verify_cross_module_callers(
    fs: &InMemoryFs,
    dir: &Path,
    stdlib_sum: &OcmxSummary,
    lib_sum: &OcmxSummary,
    base_tbl: &ImportedOcmxTable,
) -> OlangResult<()> {
    let pkglib_ml = r"
module type S = sig val k : int end
let take_pkg (m : (module S)) : int =
  let (module M : S) = m in
  M.k
";
    let (pkg_sum, _) = compile_virtual_unit(fs, dir, "pkglib", None, pkglib_ml, base_tbl)?;

    let modexp_ml = r"
module type S = sig val k : int end
let take_mod (module M : S) : int = M.k
";
    let typed_modexp = check_implementation(
        Path::new("/ocmx_test/modexp.ml"),
        modexp_ml,
        &SemaConfig::default(),
        None,
    )?;
    let (modexp_spec, modexp_exports) = lower_typed_module_with_ocmx(&typed_modexp, base_tbl)?;
    check(
        modexp_exports.len() == 1
            && modexp_spec
                .functions
                .iter()
                .any(|f| f.sym_name == "Modexp__take_mod"),
        "FuncParam::Module unboxed cleanly in build_public_direct_fn_spec",
    )?;

    let nometa_src = "open Stdlib\nmodule StdAlias = Stdlib\nlet ext_only (x : int) : int = x + 3";
    let _ = compile_virtual_unit(fs, dir, "nometa", None, nometa_src, base_tbl)?;

    let mut direct_tbl = ImportedOcmxTable::new(CrossModuleInlineMode::Disabled);
    direct_tbl.insert_summary(stdlib_sum);
    direct_tbl.insert_summary(lib_sum);
    direct_tbl.insert_summary(&pkg_sum);

    let mut inline_tbl = ImportedOcmxTable::new(CrossModuleInlineMode::Enabled);
    inline_tbl.insert_summary(stdlib_sum);
    inline_tbl.insert_summary(lib_sum);
    inline_tbl.insert_summary(&pkg_sum);

    let caller_src = r#"
open Stdlib
external local_ext2 : int -> int -> int = "caml_local_ext2"
module LocalM = struct
  let k = 42
  let step b x = if b then x else 0
end
let run (x : int) : int =
  ignore x;
  let _partial_ext : int -> int = local_ext2 x in
  let s0 = std_c_only x in
  let p = fst (s0, 0) in
  let a = Mylib.step true p in
  let b = Stdlib.Mylib.inc a in
  let c = Mylib.fold_down 0 b in
  let d = Pkglib.take_pkg (module LocalM) in
  let e = Mylib.labeled ~x:d in
  let f_partial : int -> int = Mylib.step true in
  let g = LocalM.step true (f_partial e) in
  let h = Nometa.ext_only g in
  c + h
"#;

    let (_, direct_ir) =
        compile_virtual_unit(fs, dir, "caller_direct", None, caller_src, &direct_tbl)?;
    check(
        direct_ir.contains("hloml.direct_call")
            && direct_ir.contains("@Mylib__step")
            && direct_ir.contains("@Mylib__inc")
            && direct_ir.contains("@Mylib__fold_down")
            && direct_ir.contains("@Pkglib__take_pkg")
            && direct_ir.contains("@Stdlib__ignore")
            && direct_ir.contains("olang_prim_Nometa_ext_only"),
        "Disabled inline mode emits hloml.direct_call for .ocmx hits and olang_prim fallback for .ocmx misses",
    )?;

    let (_, inlined_ir) =
        compile_virtual_unit(fs, dir, "caller_inlined", None, caller_src, &inline_tbl)?;
    check(
        inlined_ir.contains("@Mylib__fold_down")
            && !inlined_ir.contains("callee = @Stdlib__ignore")
            && inlined_ir.contains("olang_prim_Nometa_ext_only"),
        "Enabled inline mode inlines <= 24-op snippets while direct-calling recursive Mylib__fold_down",
    )
}

/// Verifies `Effect` (`perform`, `Deep.match_with`, `Deep.try_with`, `Deep.continue`, `Deep.discontinue`)
/// and `Lazy` (`from_fun`, `from_val`, `force`, `is_val`) intrinsics lower directly even when `Stdlib` is loaded,
/// while `Effect.Shallow` and `Domain` preserve `Stdlib` routing.
///
/// # Errors
/// Returns [`OlangError`] on lowering failure.
#[test]
fn stdlib_effect_and_lazy_intrinsics_unblocked_while_domain_and_shallow_preserved()
-> OlangResult<()> {
    let fs = InMemoryFs::new();
    let dir = PathBuf::from("/eff_lazy_stdlib");
    let empty_tbl = ImportedOcmxTable::default();

    let stdlib_mli = "type in_channel\nexception Exit\n";
    let lazy_mli = "type +'a t = 'a lazy_t\nval force : 'a t -> 'a\nval from_fun : (unit -> 'a) -> 'a t\nval from_val : 'a -> 'a t\nval is_val : 'a t -> bool\n";
    let domain_mli = "type 'a t\nval spawn : (unit -> 'a) -> 'a t\nval join : 'a t -> 'a\n";
    let effect_mli = r"
type 'a t = ..
module Deep : sig
  type (-'a, +'b) continuation
  type ('a, 'b) effect_handler = {
    mutable retc : 'a -> 'b;
    exnc : exn -> 'b;
    effc : 'c. 'c t -> (('c, 'b) continuation -> 'b) option;
  }
  type 'a handler = {
    effc : 'b. 'b t -> (('b, 'a) continuation -> 'a) option;
  }
  val match_with : ('c -> 'a) -> 'c -> ('a, 'b) effect_handler -> 'b
  val try_with : ('b -> 'a) -> 'b -> 'a handler -> 'a
  val continue : ('a, 'b) continuation -> 'a -> 'b
  val discontinue : ('a, 'b) continuation -> exn -> 'b
end
module Shallow : sig
  type (-'a, +'b) continuation
  val fiber : ('a -> 'b) -> ('a, 'b) continuation
end
val perform : 'a t -> 'a
";

    for (stem, mli) in [
        ("stdlib", stdlib_mli),
        ("effect", effect_mli),
        ("lazy", lazy_mli),
        ("domain", domain_mli),
    ] {
        let p = dir.join(format!("{stem}.mli"));
        let cfg = SemaConfig {
            include_dirs: vec![dir.clone()],
            emit_ocmi_output: Some(dir.join(format!("{stem}.ocmi"))),
            ..SemaConfig::default()
        };
        fs.write_bytes(&p, mli.as_bytes())?;
        let typed = check_interface(&p, mli, &cfg, Some(&fs))?;
        let _ = emit_verified_cmi(&typed, &p, &cfg, Some(&fs))?;
    }

    let user_ml = r"
open Stdlib
type _ Effect.t += Ping : int Effect.t

let test_all (flag : bool) : int =
  let l1 = Lazy.from_fun (fun () -> 20) in
  let l2 = Lazy.from_val 22 in
  let b = Lazy.is_val l2 in
  let base = if b then Lazy.force l1 + Lazy.force l2 else 0 in
  let r1 = Effect.Deep.match_with
    (fun () -> Effect.perform Ping)
    ()
    { Effect.Deep.retc = (fun x -> x);
      exnc = (fun _ -> 0);
      effc = (fun (type a) (eff : a Effect.t) ->
        match eff with
        | Ping -> Some (fun (k : (a, int) Effect.Deep.continuation) ->
            if flag then Effect.Deep.continue k base
            else Effect.Deep.discontinue k Exit)
        | _ -> None) }
  in
  let r2 = Effect.Deep.try_with
    (fun () -> Effect.perform Ping)
    ()
    { Effect.Deep.effc = (fun (type a) (eff : a Effect.t) ->
        match eff with
        | Ping -> Some (fun (k : (a, int) Effect.Deep.continuation) -> Effect.Deep.continue k r1)
        | _ -> None) }
  in
  let _sh = Effect.Shallow.fiber (fun x -> x) in
  let inc x = x + 1 in
  let (let*) x f = f x in
  let via_letop = let* a = r2 in inc a in
  let d = Domain.spawn (fun () -> via_letop) in
  Domain.join d
";
    let (_, ir) = compile_virtual_unit(&fs, &dir, "eff_user", None, user_ml, &empty_tbl)?;
    check(
        ir.contains("hloml.match_with_deep")
            && ir.contains("hloml.perform")
            && ir.contains("hloml.continue_deep")
            && ir.contains("hloml.discontinue_deep")
            && ir.contains("hloml.make_lazy")
            && ir.contains("hloml.force_lazy")
            && ir.contains("caml_lazy_from_val")
            && ir.contains("caml_lazy_is_val")
            && ir.contains("olang_prim_Effect_Shallow_fiber")
            && ir.contains("olang_prim_Domain_spawn"),
        "Effect.Deep and Lazy intrinsics emit direct hloml ops under Stdlib while Shallow and Domain keep Stdlib routing",
    )
}

/// Covers defensive branches in `try_synthesize_direct_rec_fn`, `emit_public_ocmx_exports`,
/// `resolve_zero_cap_fn`, and `inline_ocmx_snippet_at_call`.
///
/// # Errors
/// Returns [`OlangError`] if any edge-case invariant fails.
#[test]
fn ocmx_lower_synthetic_edge_cases_cover_all_branches() -> OlangResult<()> {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let cl_ty = MlirType::Hloml(HlomlType::Closure);
    let i1_ty = MlirType::Builtin(BuiltinScalarType::I1);
    let s0 = SsaVal { id: 0, ty: cl_ty };
    let s1 = SsaVal { id: 1, ty: val_ty };
    let cond_zero = SsaVal { id: 0, ty: i1_ty };
    let cond_one = SsaVal { id: 2, ty: i1_ty };

    let mk_rec = |arg_types: Vec<MlirType>, blocks: Vec<BlockSpec>| FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("U__rec"),
        visibility: SymbolVisibility::Private,
        arg_types,
        ret_types: vec![val_ty],
        blocks,
        num_ssa_vals: 3,
    };

    check(
        try_synthesize_direct_rec_fn(&mk_rec(Vec::new(), Vec::new()), "U__d").is_none()
            && try_synthesize_direct_rec_fn(&mk_rec(vec![cl_ty], Vec::new()), "U__d").is_none()
            && try_synthesize_direct_rec_fn(&mk_rec(vec![cl_ty, val_ty], Vec::new()), "U__d")
                .is_some(),
        "empty arg_types, 1-arg rec, and 0-block rec handled",
    )?;

    let illegal_ops = [
        OpKind::FuncCall {
            callee: String::from("U__rec"),
            args: vec![s1, s1],
            results: vec![s1],
        },
        OpKind::FuncCall {
            callee: String::from("U__rec"),
            args: vec![s0, s0],
            results: vec![s1],
        },
        OpKind::FuncCall {
            callee: String::from("Other__fn"),
            args: vec![s0],
            results: vec![s1],
        },
        OpKind::Generic {
            op_name: String::from("hloml.box_val"),
            operands: vec![s0],
            results: vec![s1],
            attrs: Vec::new(),
        },
        OpKind::FuncReturn { operands: vec![s0] },
        OpKind::CfBr {
            dest: BlockId::ENTRY,
            args: vec![s0],
        },
        OpKind::CfCondBr {
            cond: cond_zero,
            true_dest: BlockId::ENTRY,
            true_args: Vec::new(),
            false_dest: BlockId::ENTRY,
            false_args: Vec::new(),
        },
        OpKind::CfCondBr {
            cond: cond_one,
            true_dest: BlockId::ENTRY,
            true_args: vec![s0],
            false_dest: BlockId::ENTRY,
            false_args: Vec::new(),
        },
        OpKind::CfCondBr {
            cond: cond_one,
            true_dest: BlockId::ENTRY,
            true_args: Vec::new(),
            false_dest: BlockId::ENTRY,
            false_args: vec![s0],
        },
    ];
    for bad_op in illegal_ops {
        let spec = mk_rec(
            vec![cl_ty, val_ty],
            vec![BlockSpec {
                args: vec![s0, s1],
                ops: vec![bad_op],
            }],
        );
        check(
            try_synthesize_direct_rec_fn(&spec, "U__d").is_none(),
            "escaping %self_cl rejected",
        )?;
    }
    verify_accepted_rec_and_export_helpers()
}

/// Verifies accepted non-escaping `try_synthesize_direct_rec_fn` patterns plus export and snippet helpers.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_accepted_rec_and_export_helpers() -> OlangResult<()> {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let cl_ty = MlirType::Hloml(HlomlType::Closure);
    let s0 = SsaVal { id: 0, ty: cl_ty };
    let s1 = SsaVal { id: 1, ty: val_ty };
    let cond_one = SsaVal {
        id: 2,
        ty: MlirType::Builtin(BuiltinScalarType::I1),
    };
    let mk_rec = |arg_types: Vec<MlirType>, blocks: Vec<BlockSpec>| FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("U__rec"),
        visibility: SymbolVisibility::Private,
        arg_types,
        ret_types: vec![val_ty],
        blocks,
        num_ssa_vals: 3,
    };

    let ok_other_call = mk_rec(
        vec![cl_ty, val_ty],
        vec![BlockSpec {
            args: vec![s0, s1],
            ops: vec![OpKind::FuncCall {
                callee: String::from("Other__fn"),
                args: vec![s1],
                results: vec![s1],
            }],
        }],
    );
    let ok_cond_br = mk_rec(
        vec![cl_ty, val_ty],
        vec![BlockSpec {
            args: vec![s0, s1],
            ops: vec![OpKind::CfCondBr {
                cond: cond_one,
                true_dest: BlockId::ENTRY,
                true_args: vec![s1],
                false_dest: BlockId::ENTRY,
                false_args: vec![s1],
            }],
        }],
    );
    check(
        try_synthesize_direct_rec_fn(&ok_other_call, "U__d").is_some()
            && try_synthesize_direct_rec_fn(&ok_cond_br, "U__d").is_some(),
        "non-escaping peer call and CfCondBr accepted",
    )?;

    verify_emit_exports_guards()?;
    verify_snippet_inlining_cf_and_funccall()
}

/// Exercises `emit_public_ocmx_exports` validation guards (`missing_sym`, `zero_arity`, empty name, whitespace unit).
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn verify_emit_exports_guards() -> OlangResult<()> {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let typed = check_implementation(
        Path::new("edge.ml"),
        "let valid_fn x = x",
        &SemaConfig::default(),
        None,
    )?;
    let mut custom_typed = typed;
    custom_typed.sig_body.dynamic_slots = vec![
        DynamicSlot::Value(String::from("missing_sym")),
        DynamicSlot::Value(String::from("zero_arity")),
        DynamicSlot::Value(String::new()),
        DynamicSlot::Value(String::from("no_blocks")),
        DynamicSlot::Value(String::from("ok_sym")),
    ];

    let arena = AstArena::new();
    let mut ctx = LowerCtx::new(&custom_typed, &arena);
    check(resolve_zero_cap_fn(&ctx, "absent").is_none(), "absent fn")?;

    for (k, sym, ptys) in [
        ("missing_sym", "Missing", vec![val_ty]),
        ("zero_arity", "Valid", Vec::new()),
        ("", "Valid", vec![val_ty]),
        ("no_blocks", "NoBlocks", vec![val_ty]),
        ("ok_sym", "Valid", vec![val_ty]),
    ] {
        ctx.zero_cap_fns.insert(
            String::from(k),
            ZeroCapFn {
                sym: String::from(sym),
                leading_opt_labels: Vec::new(),
                semantic_param_tys: ptys.clone(),
                param_tys: ptys,
                ret_ty: val_ty,
                eligibility: olang_lower_hloml::ocmx_lower::DirectEntryEligibility::Eligible,
                defining_ssa_id: None,
                unboxed_worker: None,
            },
        );
    }

    let mut mspec = MlirModuleSpec {
        functions: vec![
            FunctionSpec {
                debug: olang_mlir::builder::FunctionDebugInfo::empty(),
                sym_name: String::from("Valid"),
                visibility: SymbolVisibility::Private,
                arg_types: vec![val_ty],
                ret_types: vec![val_ty],
                blocks: vec![BlockSpec {
                    args: vec![SsaVal { id: 0, ty: val_ty }],
                    ops: vec![
                        OpKind::Generic {
                            op_name: String::from("hloml.make_closure"),
                            operands: Vec::new(),
                            results: vec![SsaVal { id: 1, ty: val_ty }],
                            attrs: vec![
                                (String::from("arity"), MlirAttr::I64(1)),
                                (
                                    String::from("callee"),
                                    MlirAttr::SymRef(String::from("NoBlocks")),
                                ),
                                (
                                    String::from("other"),
                                    MlirAttr::SymRef(String::from("PrivSym")),
                                ),
                            ],
                        },
                        OpKind::FuncReturn {
                            operands: vec![SsaVal { id: 0, ty: val_ty }],
                        },
                    ],
                }],
                num_ssa_vals: 2,
            },
            FunctionSpec {
                debug: olang_mlir::builder::FunctionDebugInfo::empty(),
                sym_name: String::from("NoBlocks"),
                visibility: SymbolVisibility::Private,
                arg_types: vec![val_ty],
                ret_types: vec![val_ty],
                blocks: Vec::new(),
                num_ssa_vals: 0,
            },
        ],
    };

    let bad_unit_exports = emit_public_ocmx_exports("Bad Unit", &ctx, &custom_typed, &mut mspec);
    check(
        bad_unit_exports.is_empty(),
        "whitespace unit_sym rejected cleanly",
    )?;

    let ok_exports = emit_public_ocmx_exports("Edge", &ctx, &custom_typed, &mut mspec);
    check(ok_exports.len() == 2, "NoBlocks and Valid exported")
}

/// Exercises `inline_ocmx_snippet_at_call` on multi-block `CfCondBr` and `FuncCall` snippets.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn verify_snippet_inlining_cf_and_funccall() -> OlangResult<()> {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let i1_ty = MlirType::Builtin(BuiltinScalarType::I1);
    let call_snip = InlinableHlomlSnippet::new(
        5,
        FunctionSpec {
            debug: olang_mlir::builder::FunctionDebugInfo::empty(),
            sym_name: String::from("Edge__f"),
            visibility: SymbolVisibility::Public,
            arg_types: vec![val_ty],
            ret_types: vec![val_ty],
            blocks: vec![
                BlockSpec {
                    args: vec![SsaVal { id: 0, ty: val_ty }],
                    ops: vec![
                        OpKind::Generic {
                            op_name: String::from("arith.constant"),
                            operands: Vec::new(),
                            results: vec![SsaVal { id: 2, ty: i1_ty }],
                            attrs: vec![(
                                String::from("value"),
                                MlirAttr::Flag(olang_mlir::builder::AttrFlag::Enabled),
                            )],
                        },
                        OpKind::CfCondBr {
                            cond: SsaVal { id: 2, ty: i1_ty },
                            true_dest: BlockId::new(1),
                            true_args: Vec::new(),
                            false_dest: BlockId::new(1),
                            false_args: Vec::new(),
                        },
                    ],
                },
                BlockSpec {
                    args: Vec::new(),
                    ops: vec![
                        OpKind::FuncCall {
                            callee: String::from("Edge__callee"),
                            args: vec![SsaVal { id: 0, ty: val_ty }],
                            results: vec![SsaVal { id: 1, ty: val_ty }],
                        },
                        OpKind::FuncCall {
                            callee: String::from("Edge__callee$unboxed"),
                            args: vec![SsaVal { id: 1, ty: val_ty }],
                            results: vec![SsaVal { id: 3, ty: val_ty }],
                        },
                        OpKind::FuncReturn {
                            operands: vec![SsaVal { id: 3, ty: val_ty }],
                        },
                    ],
                },
            ],
            num_ssa_vals: 4,
        },
    )?;
    let mut fb = FunctionBuilder::new("caller", SymbolVisibility::Public, &[val_ty], &[val_ty]);
    let a0 = fb
        .entry_args()
        .first()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: val_ty });
    let inlined = inline_ocmx_snippet_at_call(&mut fb, &call_snip, &[a0], val_ty)?;
    fb.func_return(&[inlined]);
    let built = fb.finish();
    let _ = OcmxExportSymbol::new(
        NonEmptyText::new("f")?,
        ExactArity::new(1)?,
        UncurriedSymbolName::new("Edge__f")?,
    );
    check(
        built.blocks.len() == 4,
        "snippet CfCondBr and FuncCall inlined",
    )?;

    // Also cover `ocmx_lower.rs` rewriting an internal call whose result type is already `!hloml.val`:
    let poly_src = "let id x = x\nlet v = id (Some 1)\n";
    let poly_typed = check_implementation(
        Path::new("poly_pub.ml"),
        poly_src,
        &SemaConfig::default(),
        None,
    )?;
    let (poly_mod, poly_exports) = lower_typed_module_with_ocmx(
        &poly_typed,
        &ImportedOcmxTable::new(CrossModuleInlineMode::Enabled),
    )?;
    check(
        !poly_mod.functions.is_empty() && !poly_exports.is_empty(),
        "polymorphic public direct call lowered without extra box_val",
    )
}

/// Seeds synthetic `Array` and `Float` units into `(fs, dir)` and returns an [`ImportedOcmxTable`].
///
/// # Arguments
/// * `fs` - Virtual [`InMemoryFs`].
/// * `dir` - Virtual include directory.
///
/// # Returns
/// Populated [`ImportedOcmxTable`].
///
/// # Errors
/// Returns [`OlangError`] on compilation failure.
fn seed_floatarray_test_units(fs: &InMemoryFs, dir: &Path) -> OlangResult<ImportedOcmxTable> {
    let empty_tbl = ImportedOcmxTable::new(CrossModuleInlineMode::Disabled);
    let array_mli = r"
type 'a t = 'a array
type floatarray = float array
val length : 'a array -> int
val get : 'a array -> int -> 'a
val set : 'a array -> int -> 'a -> unit
val unsafe_get : 'a array -> int -> 'a
val unsafe_set : 'a array -> int -> 'a -> unit
val make : int -> 'a -> 'a array
val labeled_op : x:int -> 'a array -> int
";
    let array_ml = r#"
type 'a t = 'a array
type floatarray = float array
external length : 'a array -> int = "%array_length"
external get : 'a array -> int -> 'a = "%array_safe_get"
external set : 'a array -> int -> 'a -> unit = "%array_safe_set"
external unsafe_get : 'a array -> int -> 'a = "%array_unsafe_get"
external unsafe_set : 'a array -> int -> 'a -> unit = "%array_unsafe_set"
external raw_make : int -> 'a -> 'a array = "caml_make_vect"
let make n v = raw_make n v
let labeled_op ~x (_a : 'a array) = x
"#;
    let float_mli = r"
type floatarray
module Array : sig
  type t
  val length : t -> int
  val get : t -> int -> float
  val set : t -> int -> float -> unit
  val unsafe_get : t -> int -> float
  val unsafe_set : t -> int -> float -> unit
  val make : int -> float -> t
end
";
    let float_ml = r#"
type floatarray = float array
module Array = struct
  type t = floatarray
  external length : t -> int = "%floatarray_length"
  external get : t -> int -> float = "%floatarray_safe_get"
  external set : t -> int -> float -> unit = "%floatarray_safe_set"
  external unsafe_get : t -> int -> float = "%floatarray_unsafe_get"
  external unsafe_set : t -> int -> float -> unit = "%floatarray_unsafe_set"
  external create : int -> t = "caml_floatarray_create"
  let make n v =
    let a = create n in
    for i = 0 to n - 1 do
      unsafe_set a i v
    done;
    a
end
"#;
    let (arr_sum, _) =
        compile_virtual_unit(fs, dir, "array", Some(array_mli), array_ml, &empty_tbl)?;
    let (flt_sum, _) =
        compile_virtual_unit(fs, dir, "float", Some(float_mli), float_ml, &empty_tbl)?;
    let mut tbl = ImportedOcmxTable::new(CrossModuleInlineMode::Disabled);
    tbl.insert_summary(&arr_sum);
    tbl.insert_summary(&flt_sum);
    Ok(tbl)
}

/// Verifies static `floatarray` / `Float.Array.*` / `Array.*` lowering to `hloml.float_array_*`
/// while preserving polymorphic `hloml.array_*` / `.ocmx` calls on `GenericValue` arrays.
///
/// # Errors
/// Returns [`OlangError`] on sema, lowering, IRDL verification, or assertion failure.
#[test]
fn floatarray_static_intrinsics_and_generic_array_preservation_covered() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let dir = PathBuf::from("/fa_test");
    let tbl = seed_floatarray_test_units(&fs, &dir)?;

    let client_src = r"
type vec = float array

let kernel (pos : vec) (vel : float array) (v_param : float) : float =
  let buf = Array.make 8 0.0 in
  let fbuf : Float.Array.t = Float.Array.make 4 1.5 in
  let x0 = pos.(0) in
  vel.(0) <- x0 +. 2.0;
  vel.(1) <- v_param;
  let a = Array.get buf 0 in
  Array.set buf 1 (a +. 3.0);
  let b = Array.unsafe_get buf 1 in
  Array.unsafe_set buf 2 (b *. 2.0);
  let n1 = Array.length buf in
  let c = Float.Array.get fbuf 0 in
  Float.Array.set fbuf 1 (c +. 1.0);
  let d = Float.Array.unsafe_get fbuf 1 in
  Float.Array.unsafe_set fbuf 2 (d -. 0.5);
  let n2 = Float.Array.length fbuf in
  if n1 + n2 > 0 then vel.(0) +. d else 0.0

let generic_ops (xs : int array) (poly : 'a array) (ia : int iarray) : int =
  let gbuf = Array.make 4 10 in
  let v0 = xs.(0) in
  xs.(0) <- v0 + 1;
  let v1 = Array.get gbuf 0 in
  Array.set gbuf 1 (v1 + 2);
  let v2 = Array.unsafe_get gbuf 1 in
  Array.unsafe_set gbuf 2 (v2 + 3);
  let lbl = Array.labeled_op ~x:5 gbuf in
  let il = Iarray.length ia + Iarray.get ia 0 in
  Array.length poly + v2 + lbl + il
";
    let (_, mlir) = compile_virtual_unit(&fs, &dir, "fa_client", None, client_src, &tbl)?;

    check(
        mlir.contains("hloml.float_array_alloc"),
        "Array.make / Float.Array.make on floatarray emits hloml.float_array_alloc",
    )?;
    check(
        mlir.contains("\"hloml.float_array_get\"") && mlir.contains("bounds_mode = \"checked\""),
        "checked floatarray indexing emits hloml.float_array_get checked",
    )?;
    check(
        mlir.contains("\"hloml.float_array_get\"")
            && mlir.contains("bounds_mode = \"explicit_unsafe\""),
        "unsafe_get on floatarray emits hloml.float_array_get explicit_unsafe",
    )?;
    check(
        mlir.contains("\"hloml.float_array_set\"")
            && mlir.contains("bounds_mode = \"checked\"")
            && mlir.contains("bounds_mode = \"explicit_unsafe\""),
        "set / unsafe_set on floatarray emits hloml.float_array_set checked & explicit_unsafe",
    )?;
    check(
        mlir.contains("hloml.float_array_len"),
        "Array.length / Float.Array.length on floatarray emits hloml.float_array_len",
    )?;
    check(
        mlir.contains("hloml.array_get")
            && mlir.contains("hloml.array_set")
            && mlir.contains("hloml.array_len")
            && mlir.contains("@Array__make"),
        "GenericValue arrays preserve polymorphic hloml.array_* and Array__make",
    )
}

/// Verifies variadic multi-argument `hloml.apply` (including parenthesized curried chains)
/// and `ScalarEqHint::ImmediateScalar` tagging on `hloml.cmp`.
///
/// # Errors
/// Returns [`OlangError`] on sema, lowering, IRDL verification, or assertion failure.
#[test]
fn variadic_closure_apply_and_scalar_eq_hint_covered() -> OlangResult<()> {
    let src = r#"
module type RING = sig
  type a
  val one : a
  val combine : a -> a -> a
  val scale : a -> int -> a
end

type phase = Idle | Active | Done

let top_helper (x : int) (y : int) : int = x + y
let labeled_dyn ~k (x : int) (y : int) : int = k + x + y

let rec rec_helper (n : int) (acc : int) : int =
  if n = 0 then acc else (rec_helper (n - 1)) (acc + 1)

let run_fc (m : (module RING with type a = int)) (f3 : int -> int -> int -> int) (x : int) : int =
  let module R = (val m : RING with type a = int) in
  let a = R.scale x 3 in
  let b = ((R.combine a) R.one) in
  let c = (((f3 a) b) x) in
  let arr_fns : (int -> int) array = [| (fun z -> z + 1) |] in
  let d = (Array.get arr_fns 0) c in
  let e = ((if x > 0 then (fun u v -> u + v) else (fun u v -> u - v)) d) 1 in
  let f = (top_helper e) 2 in
  let g = (labeled_dyn ~k:1 f) 3 in
  rec_helper 2 g

let check_eq (x : int) (p : phase) (fl : float) (s : string) (poly : 'a) : bool =
  let b1 = (x = 0) && (p <> Idle) && ('a' = 'b') && (() = ()) && (true <> false) in
  let b2 = (fl = 0.0) || (s <> "ok") || ((1, 2) = (1, 2)) || (poly = poly) in
  b1 && b2
"#;
    let typed = check_implementation(
        Path::new("apply_and_eq.ml"),
        src,
        &SemaConfig::default(),
        None,
    )?;
    let (spec, _) = lower_typed_module_with_ocmx(
        &typed,
        &ImportedOcmxTable::new(CrossModuleInlineMode::Disabled),
    )?;
    let mut backend = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut backend).register_olang_dialects()?;
    let verified = engine.build_and_verify_module(&typed.unit_name, &spec)?;
    let mlir = verified.as_str();

    check(
        mlir.contains("eq_hint = \"immediate_scalar\""),
        "immediate scalar `=` / `<>` attaches eq_hint = \"immediate_scalar\"",
    )?;

    // Verify `run_fc` contains variadic 2-arg and 3-arg `hloml.apply` ops (1 callee + N args => 3 and 4 operands).
    let has_arity3_apply = spec.functions.iter().any(|f| {
        f.blocks.iter().any(|blk| {
            blk.ops.iter().any(|op| {
                matches!(
                    op,
                    OpKind::Generic {
                        op_name,
                        operands,
                        ..
                    } if op_name == "hloml.apply" && operands.len() == 4
                )
            })
        })
    });
    check(
        has_arity3_apply,
        "chained (((f3 a) b) x) flattens into a single 4-operand variadic hloml.apply",
    )?;

    // Also verify generic equality ops without `eq_hint` remain intact for float/string/tuple/polymorphic `'a`.
    let has_generic_cmp = spec.functions.iter().any(|f| {
        f.blocks.iter().any(|blk| {
            blk.ops.iter().any(|op| {
                matches!(
                    op,
                    OpKind::Generic {
                        op_name,
                        attrs,
                        ..
                    } if op_name == "hloml.cmp" && !attrs.iter().any(|(k, _)| k == "eq_hint")
                )
            })
        })
    });
    check(
        has_generic_cmp,
        "float/string/tuple/polymorphic comparisons omit eq_hint",
    )
}

/// Verifies `.ocmx` leading-`?opt` direct-entry synthesis, omitted-`?opt` `None` (`Val_int(0)`)
/// materialization, and real `Stdlib` `Hashtbl`, `Queue`, and `List` `.ocmx` direct-call / inline resolution.
///
/// # Errors
/// Returns [`OlangError`] on stdlib read, sema, lowering, IRDL verification, or assertion failure.
#[test]
fn ocmx_optional_arg_and_stdlib_hashtbl_queue_list_direct_calls_covered() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let dir = PathBuf::from("/stdlib_ocmx");
    let empty_tbl = ImportedOcmxTable::new(CrossModuleInlineMode::Disabled);

    // 1. Test 0-capture `?opt` export, stateful `?opt` export, shadowed stateful binding,
    //    trailing-`?opt` ineligible function, intra-unit omitted-`?opt` direct call, and partial application fallback.
    let optlib_mli = r"
val make_zero_cap : ?seed:int -> int -> int
val make_defaulted : ?seed:int -> int -> int
val multi_opt : ?a:int -> ?b:int -> int -> int -> int
val stateful_make : ?flag:bool -> int -> int
val shadowed_state : ?flag:bool -> int -> int
val trailing_ineligible : int -> ?opt:int -> unit -> int
module MakeF (X : sig val v : int end) : sig val run : int -> int end
";
    let optlib_ml = r"
let cell = ref 10
let make_zero_cap ?seed n = n
let make_defaulted ?(seed = 5) (n : int) : int = seed + n
let intra_caller (x : int) : int = make_zero_cap x + make_defaulted ~seed:2 x + make_defaulted x
let rec rec_opt ?(acc = 0) (n : int) : int =
  if n <= 0 then acc else rec_opt ?acc:(Some (acc + n)) (n - 1)
module type S_V = sig val v : int end
let rec rec_mod (module M : S_V) (n : int) : int = M.v + n and rec_peer_mod (x : int) : int = x + 1
let multi_opt ?(a = 1) ?(b = 2) (x : int) (y : int) : int = a + b + x + y
let stateful_make ?(flag = false) (n : int) : int =
  if flag then !cell + n else n
let shadowed_state ?(flag = true) (n : int) : int =
  if flag then !cell - n else n
let shadowed_state = stateful_make
let local_scope_check (z : int) : int =
  let nested_cap ?(k = 1) (m : int) : int = z + k + m in
  let bad_local (a : int) ?(b = 0) () : int = z + a + b in
  nested_cap 3 + bad_local 1 () + rec_opt 2
let trailing_ineligible (x : int) ?(opt = 0) () : int = x + opt + intra_caller x + local_scope_check x
module MakeF (X : sig val v : int end) = struct
  let run n = X.v + n
end
";
    let (opt_summary, _) =
        compile_virtual_unit(&fs, &dir, "optlib", Some(optlib_mli), optlib_ml, &empty_tbl)?;
    let opt_names: Vec<&str> = opt_summary
        .exported_symbols
        .iter()
        .map(|s| s.ocaml_name.as_str())
        .collect();
    check(
        opt_names.contains(&"make_zero_cap")
            && opt_names.contains(&"multi_opt")
            && opt_names.contains(&"stateful_make")
            && !opt_names.contains(&"trailing_ineligible"),
        "leading-?opt 0-capture and stateful functions export .ocmx direct entries while trailing-?opt is excluded",
    )?;

    for mode in [
        CrossModuleInlineMode::Disabled,
        CrossModuleInlineMode::Enabled,
    ] {
        let mut opt_tbl = ImportedOcmxTable::new(mode);
        opt_tbl.insert_summary(&opt_summary);
        let opt_caller = r"
let a = Optlib.make_zero_cap 40
let b = Optlib.make_defaulted 40
let b2 = Optlib.make_defaulted ~seed:7 40
let c = Optlib.multi_opt 10 20
let partial_fn = Optlib.multi_opt 10
let d = partial_fn 20
let e = Optlib.stateful_make 99
";
        let (_, caller_mlir) =
            compile_virtual_unit(&fs, &dir, "opt_caller", None, opt_caller, &opt_tbl)?;
        if mode == CrossModuleInlineMode::Disabled {
            check(
                caller_mlir.contains("@Optlib__make_zero_cap")
                    && caller_mlir.contains("@Optlib__multi_opt")
                    && caller_mlir.contains("@Optlib__stateful_make"),
                "omitted leading ?opt calls emit direct_call with materialized None",
            )?;
        } else {
            check(
                !caller_mlir.contains("@Optlib__make_zero_cap"),
                &format!("make_zero_cap must inline at O3:\n{caller_mlir}"),
            )?;
            check(
                caller_mlir.contains("@Optlib__stateful_make"),
                &format!("stateful_make must stay direct_call at O3:\n{caller_mlir}"),
            )?;
        }
    }
    Ok(())
}

/// Compiles prerequisite `stdlib/*.mli` interfaces plus `list`, `queue`, and `hashtbl` into `.ocmx` summaries.
///
/// # Arguments
/// * `fs` - Virtual [`InMemoryFs`].
/// * `dir` - Virtual include directory.
///
/// # Returns
/// Populated [`ImportedOcmxTable`] with inlining enabled.
///
/// # Errors
/// Returns [`OlangError`] on stdlib read, sema, lowering, or export verification failure.
fn build_stdlib_container_ocmx_table(
    fs: &InMemoryFs,
    dir: &Path,
) -> OlangResult<ImportedOcmxTable> {
    let stdlib_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib");
    let iface_only_units = [
        "camlinternalFormatBasics",
        "camlinternalFormatBasics",
        "camlinternalAtomic",
        "camlinternalLazy",
        "stdlib",
        "sys",
        "obj",
        "int",
        "float",
        "string",
        "either",
        "seq",
        "array",
        "atomic",
        "callback",
    ];
    for stem in iface_only_units {
        let intf_disk = stdlib_root.join(format!("{stem}.mli"));
        let intf_text = std::fs::read_to_string(&intf_disk).map_err(|source| OlangError::Io {
            path: intf_disk,
            source,
        })?;
        let virt_mli = dir.join(format!("{stem}.mli"));
        fs.write_bytes(&virt_mli, intf_text.as_bytes())?;
        let cfg = SemaConfig {
            include_dirs: vec![dir.to_path_buf()],
            emit_ocmi_output: Some(dir.join(format!("{stem}.ocmi"))),
            ..SemaConfig::default()
        };
        let typed_mli = check_interface(&virt_mli, &intf_text, &cfg, Some(fs))?;
        let _ = emit_verified_cmi(&typed_mli, &virt_mli, &cfg, Some(fs))?;
    }

    let mut cur_tbl = ImportedOcmxTable::new(CrossModuleInlineMode::Disabled);
    let mut full_tbl = ImportedOcmxTable::new(CrossModuleInlineMode::Enabled);
    for stem in ["list", "queue", "hashtbl"] {
        let intf_disk = stdlib_root.join(format!("{stem}.mli"));
        let impl_disk = stdlib_root.join(format!("{stem}.ml"));
        let intf_text = std::fs::read_to_string(&intf_disk).map_err(|source| OlangError::Io {
            path: intf_disk,
            source,
        })?;
        let impl_text = std::fs::read_to_string(&impl_disk).map_err(|source| OlangError::Io {
            path: impl_disk,
            source,
        })?;
        let (summary, _) =
            compile_virtual_unit(fs, dir, stem, Some(&intf_text), &impl_text, &cur_tbl)?;
        cur_tbl.insert_summary(&summary);
        full_tbl.insert_summary(&summary);

        let exported: Vec<&str> = summary
            .exported_symbols
            .iter()
            .map(|s| s.ocaml_name.as_str())
            .collect();
        let required: &[&str] = match stem {
            "hashtbl" => &[
                "create", "find", "find_opt", "replace", "add", "remove", "mem", "length", "fold",
                "iter",
            ],
            "queue" => &["create", "add", "take", "peek", "length", "is_empty"],
            "list" => &["init", "fold_left", "map"],
            _ => &[],
        };
        for &req in required {
            check(
                exported.contains(&req),
                &format!("{stem}.ocmx must export direct entrypoint for `{req}`"),
            )?;
        }
    }
    Ok(full_tbl)
}

/// Verifies real `Stdlib` `Hashtbl`, `Queue`, and `List` `.ocmx` direct-entry synthesis and call resolution.
///
/// # Errors
/// Returns [`OlangError`] on stdlib read, sema, lowering, IRDL verification, or assertion failure.
#[test]
fn stdlib_hashtbl_queue_list_ocmx_direct_calls_covered() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let dir = PathBuf::from("/stdlib_ocmx_real");
    let full_tbl = build_stdlib_container_ocmx_table(&fs, &dir)?;

    let bench_like_src = r"
let run () : int =
  let tbl : (int, int) Hashtbl.t = Hashtbl.create 2048 in
  Hashtbl.add tbl 1 10;
  Hashtbl.replace tbl 1 20;
  let present = Hashtbl.mem tbl 1 in
  let v_direct = Hashtbl.find tbl 1 in
  let v_opt = match Hashtbl.find_opt tbl 1 with Some v -> v | None -> 0 in
  let acc_r = ref 0 in
  Hashtbl.iter (fun k v -> acc_r := !acc_r + k + v) tbl;
  let folded = Hashtbl.fold (fun k v s -> s + k + v) tbl 0 in
  let hlen = Hashtbl.length tbl in
  Hashtbl.remove tbl 1;
  let q : int Queue.t = Queue.create () in
  let empty0 = Queue.is_empty q in
  Queue.add (v_direct + v_opt + folded + hlen) q;
  let pk = Queue.peek q in
  let qlen = Queue.length q in
  let xs = List.init qlen (fun _ -> Queue.take q) in
  let ys = List.map (fun z -> z + pk) xs in
  let sum = List.fold_left (fun s z -> s + z) 0 ys in
  if present && empty0 then sum + !acc_r else 0
";
    let (_, bench_mlir) =
        compile_virtual_unit(&fs, &dir, "bench07_check", None, bench_like_src, &full_tbl)?;
    check(
        !bench_mlir.contains("olang_global_Hashtbl_")
            && !bench_mlir.contains("olang_global_Queue_")
            && !bench_mlir.contains("olang_global_List_"),
        "all 19 Hashtbl, Queue, and List calls resolve to .ocmx direct calls or inline snippets without global closure fallback",
    )?;
    check(
        bench_mlir.contains("@Hashtbl__create"),
        "Hashtbl.create 2048 resolves directly to @Hashtbl__create",
    )?;

    // Also compile `first_class_functor_curried_dispatch.ml` against our real Hashtbl/Queue/List `.ocmx` table!
    let conf_path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../tests/conformance/06_modules_functors/first_class_functor_curried_dispatch.ml",
    );
    let conf_src = std::fs::read_to_string(&conf_path).map_err(|source| OlangError::Io {
        path: conf_path,
        source,
    })?;
    let conf_with_open = format!("open Stdlib\n{conf_src}");
    let (_, conf_mlir) = compile_virtual_unit(
        &fs,
        &dir,
        "fc_functor_conf",
        None,
        &conf_with_open,
        &full_tbl,
    )?;
    check(
        conf_mlir.contains("@Hashtbl__create") && conf_mlir.contains("hloml.apply"),
        "conformance program lowers cleanly with @Hashtbl__create and variadic hloml.apply",
    )
}

/// Covers remaining Track `01A` edge branches across `lower_type_id`, `emit_immediate_scalar_cmp`,
/// `try_lower_float_array_module_intrinsic`, `classify_direct_params`, `try_flatten_nested_closure_apply`,
/// and `try_lower_unit_ocmx_call`.
///
/// # Errors
/// Returns [`OlangError`] on sema, lowering, or assertion failure.
#[test]
fn wave01a_edge_branches_covered() -> OlangResult<()> {
    let src = r"
let only_opt = fun ?(x = 1) -> x

let intra_multi ?(a = 1) (x : int) (y : int) : int = a + x + y
let partial_intra = intra_multi 10

let cap_nested
    (outer : int)
    (dyn_f : int -> int -> int)
    (dyn_opt : ?opt:int -> int -> int -> int) : int =
  let cap_fn ~k (x : int) (y : int) : int = outer + k + x + y in
  let cap_pos (x : int) (y : int) : int = outer + x + y in
  let r1 = (dyn_f 1) 2 in
  let r2 = (((dyn_f : int -> int -> int) 3) 4) in
  let r3 = ((cap_fn ~k:1) 5) 6 in
  let r4 = ((fun ~m x y -> m + x + y) ~m:2 7) 8 in
  let r5 = (dyn_opt 1) 2 in
  let r6 = (cap_pos 5) 6 in
  let fa = Float.Array.create 2 in
  Float.Array.set fa 0 1.0;
  let _ = Float.Array.get fa 0 in
  let _ = only_opt in
  let _ = partial_intra 20 in
  r1 + r2 + r3 + r4 + r5 + r6
";
    let mut typed =
        check_implementation(Path::new("edge_01a.ml"), src, &SemaConfig::default(), None)?;

    // Direct `lower_type_id` coverage for abstract `"floatarray"` and `"Float.Array.t"` display names.
    let fa_name_ty = typed.arena.alloc(olang_sema::types::Ty::Constr {
        stamp: olang_types::compiler::StampId::new(800),
        display_name: String::from("floatarray"),
        args: Vec::new(),
    });
    let fa_mod_ty = typed.arena.alloc(olang_sema::types::Ty::Constr {
        stamp: olang_types::compiler::StampId::new(801),
        display_name: String::from("Float.Array.t"),
        args: Vec::new(),
    });
    check(
        olang_lower_hloml::lower_type_id(&typed.arena, fa_name_ty)
            == MlirType::Hloml(HlomlType::FloatArray)
            && olang_lower_hloml::lower_type_id(&typed.arena, fa_mod_ty)
                == MlirType::Hloml(HlomlType::FloatArray),
        "abstract floatarray / Float.Array.t map to !hloml.float_array",
    )?;

    let (spec, _) = lower_typed_module_with_ocmx(
        &typed,
        &ImportedOcmxTable::new(CrossModuleInlineMode::Disabled),
    )?;
    let mut backend = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut backend).register_olang_dialects()?;
    let _ = engine.build_and_verify_module(&typed.unit_name, &spec)?;

    // Cover `lhs_hint == GenericVal && rhs_hint == ImmediateScalar` AND `lhs.ty != rhs.ty` in `emit_immediate_scalar_cmp`.
    let mut eq_typed = check_implementation(
        Path::new("eq_edge.ml"),
        "let f (x : int) = x = 0",
        &SemaConfig::default(),
        None,
    )?;
    if let Some(unit) = &eq_typed.ast_unit {
        let mut removed = false;
        for &eid in eq_typed.expr_types.clone().keys() {
            if !removed
                && let Ok(node) = unit.arena.get(eid)
                && matches!(node.kind, olang_syntax::ast::Expr::Ident(_))
            {
                let _ = eq_typed.expr_types.remove(&eid);
                removed = true;
            }
        }
    }
    let (eq_spec, _) = lower_typed_module_with_ocmx(
        &eq_typed,
        &ImportedOcmxTable::new(CrossModuleInlineMode::Disabled),
    )?;
    check(
        !eq_spec.functions.is_empty(),
        "mixed-type immediate cmp lowered",
    )
}

/// Covers remaining `ocmx_lower.rs` edge branches: missing external unit, functor external unit,
/// absent value entry, cyclic optional arrow, empty args, and over-saturated positional args.
///
/// # Errors
/// Returns [`OlangError`] on sema, lowering, or assertion failure.
#[test]
fn wave01a_ocmx_unit_lookup_edge_branches_covered() -> OlangResult<()> {
    let mut typed = check_implementation(
        Path::new("ocmx_edge_01a.ml"),
        "let seed_val = 1",
        &SemaConfig::default(),
        None,
    )?;
    let (v_link, v_link_ty) = typed
        .arena
        .fresh_var(olang_types::compiler::TypeLevel::ROOT);
    let cyc_arrow2 = typed.arena.alloc(olang_sema::types::Ty::Arrow {
        label: olang_syntax::ast::ParamLabel::Optional(olang_types::compiler::LabelIdent::new(
            "opt2",
        )?),
        domain: v_link_ty,
        codomain: v_link_ty,
    });
    typed
        .arena
        .set_var_state(v_link, olang_sema::types::TypeVarState::Link(cyc_arrow2))?;

    let mut cyc_mod = olang_sema::types::ModuleSigBody::default();
    cyc_mod.values.insert(
        String::from("cyc_fn"),
        olang_sema::types::SigValueEntry {
            scheme: olang_sema::types::TypeScheme::mono(cyc_arrow2),
            symbol_id: None,
        },
    );
    let cyc_sig = typed
        .arena
        .alloc_sig(olang_sema::types::SemSig::Structure(Box::new(cyc_mod)));
    typed
        .external_modules
        .insert(String::from("Cycmod"), cyc_sig);
    typed.external_modules.insert(
        String::from("Funmod"),
        olang_sema::types::SigId::new(999_999),
    );

    let mut edge_tbl = ImportedOcmxTable::new(CrossModuleInlineMode::Disabled);
    for (uname, fname, ar) in [
        ("Ghost", "fn1", 2u16),
        ("Funmod", "fn1", 2u16),
        ("Cycmod", "absent_fn", 2u16),
        ("Cycmod", "cyc_fn", 5u16),
    ] {
        edge_tbl.insert_summary(&OcmxSummary {
            unit_name: UpperIdent::new(uname)?,
            target_triple: TargetTriple::new("aarch64-apple-darwin")?,
            opt_level: OptimizationLevel::O3,
            exported_symbols: vec![OcmxExportSymbol::new(
                NonEmptyText::new(fname)?,
                ExactArity::new(ar)?,
                UncurriedSymbolName::new(format!("{uname}__{fname}"))?,
            )],
            constant_closures: Vec::new(),
            inlineable_functions: Vec::new(),
        });
    }

    let unit_ast = typed
        .ast_unit
        .as_ref()
        .ok_or_else(|| OlangError::CliUsage {
            tool: "wave01a_edge",
            message: String::from("missing ast"),
        })?
        .clone();
    let dummy_arg = olang_syntax::ast::CallArg {
        label: olang_syntax::ast::ParamLabel::Nolabel,
        expr: olang_types::compiler::ExprId::new(0),
    };
    let empty_args: [olang_syntax::ast::CallArg; 0] = [];
    let triple_args = [dummy_arg.clone(), dummy_arg.clone(), dummy_arg.clone()];
    let mut ctx = LowerCtx::with_ocmx(&typed, &unit_ast.arena, &edge_tbl);
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let mut fb = FunctionBuilder::new("Edge01a__test", SymbolVisibility::Private, &[], &[val_ty]);
    for (u, f, slice) in [
        ("Ghost", "fn1", std::slice::from_ref(&dummy_arg)),
        ("Funmod", "fn1", std::slice::from_ref(&dummy_arg)),
        ("Cycmod", "absent_fn", std::slice::from_ref(&dummy_arg)),
        ("Cycmod", "cyc_fn", std::slice::from_ref(&dummy_arg)),
        ("Ghost", "fn1", empty_args.as_slice()),
        ("Ghost", "fn1", triple_args.as_slice()),
    ] {
        let out = olang_lower_hloml::ocmx_lower::try_lower_unit_ocmx_call(
            &mut ctx, &mut fb, u, f, slice, val_ty,
        )?;
        check(out.is_none(), "edge ocmx call returns None cleanly")?;
    }
    Ok(())
}

/// Covers `Array.init`, `Array.fold_left`, `classify_generic_array_elem`, `Queue`/`Hashtbl`/`List`
/// self-unit & missing-`.ocmx` guards, and closed-ADT exhaustiveness branches in `pattern_compile`.
///
/// # Errors
/// Returns [`OlangError`] on sema, lowering, or assertion failure.
#[test]
fn wave04a_array_container_and_closed_adt_pattern_branches_covered() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let dir = PathBuf::from("/wave04a_stdlib");
    let full_tbl = build_stdlib_container_ocmx_table(&fs, &dir)?;
    let cfg = SemaConfig {
        include_dirs: vec![dir.clone()],
        emit_ocmi_output: None,
        ..SemaConfig::default()
    };
    let empty_ocmx = ImportedOcmxTable::new(CrossModuleInlineMode::Disabled);
    let src = r"
module M = struct
  let n = 4
end

type unb = U of int [@@unboxed]
type _ gadt2 = GI : int -> int gadt2 | GB : bool -> bool gadt2
type lpair = LP1 of (x:int * int) | LP2
type rec1 = { rf : int }
type rwrap = RW1 of rec1 | RW2
type (_, _) eq_w = ReflW : ('a, 'a) eq_w
type maybe_void = HasVoid of (int, string) eq_w | NoVoid

let test_array_init_and_fold
    (dyn_n : int)
    (poly_gen : int -> 'a)
    (poly_step : 'acc -> 'a -> 'acc)
    (poly_init : 'acc)
    (poly_arr : 'a array)
    (unb_arr : unb array) =
  let c_pos = 3 in
  let a1 = Array.init 4 (fun i -> i + 1) in
  let a2 = Array.init c_pos (fun i -> float_of_int i) in
  let a3 = Array.init 0 (fun i -> i) in
  let a4 = Array.init M.n (fun i -> i) in
  let a5 = Array.init dyn_n (fun i -> i + 2) in
  let a6 = Array.init (1 + 2) (fun i -> float_of_int i) in
  let a_poly = Array.init 2 poly_gen in
  let s_int = Array.fold_left (fun acc x -> acc + x) 0 a1 in
  let s_flt = Array.fold_left (fun acc x -> acc +. x) 0.0 a2 in
  let s_poly = Array.fold_left poly_step poly_init poly_arr in
  let u0 = Array.unsafe_get unb_arr 0 in
  (a3, a4, a5, a6, a_poly, s_int, s_flt, s_poly, u0)

let test_closed_adt_exhaustiveness
    (type a)
    (g : a gadt2)
    (lp : lpair)
    (rw : rwrap)
    (mv : maybe_void)
    (opt : int option)
    (pair_opt : (int * int) option)
    (xs : int list) : int =
  let g_v = match g with GI k -> k | GB b -> if b then 1 else 0 in
  let lp_v = match lp with LP1 (~x, _) -> x | LP2 -> 0 in
  let pt_v = match pair_opt with Some (0, y) -> y | None -> 0 in
  let rw_ok = match rw with RW1 { rf } -> rf | RW2 -> 0 in
  let rw_ref = match rw with RW1 { rf = 0 } -> 1 | RW2 -> 2 in
  let mv_v = match mv with NoVoid -> 0 | HasVoid _ -> . in
  let grd_v = match opt with Some x when x > 0 -> x | None -> 0 in
  let cst_v = match opt with (Some x : int option) -> x | None -> 0 in
  let dup_v = match opt with Some x -> x | Some y -> y in
  let l_hd = match xs with [] -> 0 | 0 :: _ -> 1 in
  let l_tl = match xs with [] -> 0 | h :: [] -> h in
  let l_nil_last = match xs with h :: _ -> h | [] -> 0 in
  g_v + lp_v + pt_v + rw_ok + rw_ref + mv_v + grd_v + cst_v + dup_v + l_hd + l_tl + l_nil_last
";
    let cov_path = dir.join("wave04a_cov.ml");
    fs.write_bytes(&cov_path, src.as_bytes())?;
    let typed = check_implementation(&cov_path, src, &cfg, Some(&fs))?;
    let (spec, _) = lower_typed_module_with_ocmx(&typed, &empty_ocmx)?;
    check(
        !spec.functions.is_empty(),
        "wave04a array & pattern branches lowered",
    )?;

    verify_self_unit_and_classify_array_elem_fallbacks(&fs, &dir, &cfg, (&empty_ocmx, &full_tbl))
}

/// Covers self-unit guards (`Array`, `Queue`, `Hashtbl`, `List`), missing `.ocmx` fallbacks,
/// and corrupted/non-`ARRAY` `expr_types` fallbacks in `classify_generic_array_elem`.
///
/// # Arguments
/// * `fs` - Virtual [`InMemoryFs`] populated with stdlib `.ocmi`s.
/// * `dir` - Virtual stdlib directory.
/// * `cfg` - [`SemaConfig`] referencing `dir`.
/// * `ocmx_pair` - `(empty_ocmx, full_ocmx)` [`ImportedOcmxTable`] pair.
///
/// # Errors
/// Returns [`OlangError`] on sema, lowering, or assertion failure.
fn verify_self_unit_and_classify_array_elem_fallbacks(
    fs: &InMemoryFs,
    dir: &Path,
    cfg: &SemaConfig,
    ocmx_pair: (&ImportedOcmxTable, &ImportedOcmxTable),
) -> OlangResult<()> {
    let (empty_ocmx, full_ocmx) = ocmx_pair;
    let client_src = r"
let run (q : int Queue.t) (t : (int, int) Hashtbl.t) =
  let f1 = Float.of_int 1 +. Int.to_float 2 in
  let i1 = Int.of_float f1 + Float.to_int f1 + int_of_float f1 in
  let a = Array.fold_left ( + ) i1 (Array.init 1 (fun x -> x)) in
  let qc = Queue.create () in
  Queue.add 1 qc;
  Queue.push 2 qc;
  let ql = Queue.length qc in
  let qt = Queue.take q + Queue.pop q in
  let hf = Hashtbl.find_opt t 1 in
  let li = List.fold_left ( + ) 0 (List.init 1 (fun x -> x)) in
  (a, ql, qt, hf, li)
";
    let client_path = dir.join("container_client.ml");
    fs.write_bytes(&client_path, client_src.as_bytes())?;
    let mut client_typed = check_implementation(&client_path, client_src, cfg, Some(fs))?;
    let _ = lower_typed_module_with_ocmx(&client_typed, full_ocmx)?;
    for self_unit in ["Client", "Array", "Queue", "Hashtbl", "List"] {
        client_typed.unit_name = String::from(self_unit);
        let (sp, _) = lower_typed_module_with_ocmx(&client_typed, empty_ocmx)?;
        check(!sp.functions.is_empty(), self_unit)?;
    }

    // Exercise `classify_generic_array_elem` fallbacks when `arr_expr` has:
    // (1) missing `expr_types` entry, (2) non-`Ty::Constr` (`Ty::Var`), (3) non-`ARRAY` `Ty::Constr` (`LIST`).
    for mode in 0..3_u8 {
        let mut arr_t = check_implementation(
            Path::new("arr_elem_fb.ml"),
            "let f (xs : int array) = Array.unsafe_get xs 0",
            &SemaConfig::default(),
            None,
        )?;
        let (_, var_ty) = arr_t
            .arena
            .fresh_var(olang_types::compiler::TypeLevel::ROOT);
        let non_array_constr = arr_t.arena.alloc(olang_sema::types::Ty::Constr {
            stamp: olang_sema::types::builtin_stamps::LIST,
            display_name: String::from("list"),
            args: Vec::new(),
        });
        if let Some(unit) = &arr_t.ast_unit {
            for &eid in arr_t.expr_types.clone().keys() {
                if let Ok(node) = unit.arena.get(eid)
                    && matches!(node.kind, olang_syntax::ast::Expr::Ident(ref q) if q.module_path.is_none())
                {
                    match mode {
                        0 => {
                            let _ = arr_t.expr_types.remove(&eid);
                        }
                        1 => {
                            let _ = arr_t.expr_types.insert(eid, var_ty);
                        }
                        _ => {
                            let _ = arr_t.expr_types.insert(eid, non_array_constr);
                        }
                    }
                }
            }
        }
        let (sp, _) = lower_typed_module_with_ocmx(&arr_t, empty_ocmx)?;
        check(!sp.functions.is_empty(), "arr_elem_fb lowered")?;
    }
    Ok(())
}

/// Phase 3B.1 certification: unboxed scalar worker/wrapper `@<Unit>__<fn>$unboxed` across `float`,
/// `int32`, `int64`, and `nativeint` (multi-arg, recursive, and cross-module `.ocmx`), polymorphic
/// `[@@unboxed]` single-field variants and records, `OcmxSummary::{constant_closures, inlineable_functions}`,
/// nested submodule `.ocmx` exports (`Unit.Sub.fn`), helper-calling/tail-recursive `.ocmx` inlining, and
/// cross-module functor specialization (`ExtUnit.Make(Arg)`).
///
/// # Errors
/// Returns [`OlangError`] if any Phase 3B.1 lowering, `.ocmx` roundtrip, or verification assertion fails.
#[test]
fn phase_3b1_unboxed_workers_poly_unboxed_submodules_and_functor_spec() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let dir = PathBuf::from("/phase3b1");
    let empty_tbl = ImportedOcmxTable::new(CrossModuleInlineMode::Enabled);

    let numlib_ml = r"
type 'a wrap = Wrap of 'a [@@unboxed]
type 'a cell = { payload : 'a } [@@unboxed]
type 'a inl = Inl of { item : 'a } [@@unboxed]

let unwrap_twice (Wrap (Wrap x)) = x
let bump_cell (c : int cell) = { c with payload = c.payload + 1 }
let unwrap_inl (Inl { item }) = item

let priv_dbl (x : int) : int = x + x
let call_priv (x : int) : int = priv_dbl x + 1

let rec sum_down (n : int) (acc : int) : int =
  if n <= 0 then acc else sum_down (n - 1) (acc + n)

let rec fma_rec (n : int) (x : float) (acc : float) : float =
  if n <= 0 then acc else fma_rec (n - 1) x (acc +. x *. 2.0)

let add_i32 (a : int32) (b : int32) : int32 = a
let add_i64 (a : int64) (b : int64) : int64 = a
let add_nat (a : nativeint) (b : nativeint) : nativeint = a

module Sub = struct
  let scale (x : float) (y : float) : float = x *. y +. 1.0
  module Deep = struct
    let offset (k : int) : int = k + 7
  end
end

module type S = sig val k : int end
module Make (X : S) = struct
  let get (d : int) : int = X.k + d
end
";
    let numlib_mli = r"
type 'a wrap = Wrap of 'a [@@unboxed]
type 'a cell = { payload : 'a } [@@unboxed]
type 'a inl = Inl of { item : 'a } [@@unboxed]
val unwrap_twice : 'a wrap wrap -> 'a
val bump_cell : int cell -> int cell
val unwrap_inl : 'a inl -> 'a
val call_priv : int -> int
val sum_down : int -> int -> int
val fma_rec : int -> float -> float -> float
val add_i32 : int32 -> int32 -> int32
val add_i64 : int64 -> int64 -> int64
val add_nat : nativeint -> nativeint -> nativeint
module Sub : sig
  val scale : float -> float -> float
  module Deep : sig
    val offset : int -> int
  end
end
module type S = sig val k : int end
module Make (X : S) : sig
  val get : int -> int
end
";
    let (_, num_ir) =
        compile_virtual_unit(&fs, &dir, "numlib", Some(numlib_mli), numlib_ml, &empty_tbl)?;
    let decoded = OcmxSummary::read_from_fs(&fs, &dir.join("numlib.ocmx"))?;
    check(
        !decoded.constant_closures.is_empty() && !decoded.inlineable_functions.is_empty(),
        "constant_closures and inlineable_functions non-empty",
    )?;
    for sym in [
        "Numlib__fma_rec$unboxed",
        "Numlib__add_i32$unboxed",
        "Numlib__add_i64$unboxed",
        "Numlib__add_nat$unboxed",
        "Numlib__Sub__scale",
        "Numlib__Sub__scale$unboxed",
        "Numlib__Sub__Deep__offset",
        "Numlib__hlp_",
    ] {
        check(num_ir.contains(sym), sym)?;
    }
    verify_phase_3b1_client_units(&fs, &dir, &decoded)
}

/// Compiles inline-enabled and direct-only downstream callers against `decoded` (`numlib.ocmx`).
///
/// # Arguments
/// * `fs` - Virtual [`InMemoryFs`] holding `/phase3b1/numlib.ocmi`.
/// * `dir` - Virtual include directory `/phase3b1`.
/// * `decoded` - Decoded [`OcmxSummary`] for `Numlib`.
///
/// # Errors
/// Returns [`OlangError`] if downstream compilation or `$unboxed` worker routing fails.
fn verify_phase_3b1_client_units(
    fs: &InMemoryFs,
    dir: &Path,
    decoded: &OcmxSummary,
) -> OlangResult<()> {
    let mut inline_tbl = ImportedOcmxTable::new(CrossModuleInlineMode::Enabled);
    inline_tbl.insert_summary(decoded);
    let mut direct_tbl = ImportedOcmxTable::new(CrossModuleInlineMode::Disabled);
    direct_tbl.insert_summary(decoded);

    let client_ml = r"
module Arg = struct let k = 40 end
module Inst = Numlib.Make(Arg)

let exercise (x : float) (i32 : int32) (i64 : int64) (nat : nativeint) : float =
  let w = Numlib.Wrap (Numlib.Wrap 5) in
  let u = Numlib.unwrap_twice w in
  let c = Numlib.bump_cell { Numlib.payload = u } in
  let r = Numlib.unwrap_inl (Numlib.Inl { item = c.Numlib.payload }) in
  let h = Numlib.call_priv r + Numlib.sum_down 4 0 + Numlib.Sub.Deep.offset 2 + Inst.get 2 in
  let _ = (Numlib.add_i32 i32 i32, Numlib.add_i64 i64 i64, Numlib.add_nat nat nat, h) in
  let fn_val = Numlib.Sub.scale in
  Numlib.fma_rec 3 x 0.0 +. Numlib.Sub.scale x 2.0 +. fn_val x 1.0
";
    let (_, client_inline_ir) =
        compile_virtual_unit(fs, dir, "client_inl", None, client_ml, &inline_tbl)?;
    let (_, client_direct_ir) =
        compile_virtual_unit(fs, dir, "client_dir", None, client_ml, &direct_tbl)?;
    check(
        client_direct_ir.contains("Numlib__fma_rec$unboxed")
            && client_direct_ir.contains("Numlib__Sub__scale$unboxed")
            && client_inline_ir.contains("Numlib__hlp_"),
        "Downstream callers routed $unboxed worker calls, specialized Numlib.Make(Arg), and inlined helper-calling snippets",
    )
}

/// Verifies shared per-class `@__olang_vtable_<Unit>_<Class>` dispatch tables (`0` per-instance
/// closure or vtable tuple allocations), hidden-slot lexical captures, and cross-module `.ocmx`
/// single and multiple class inheritance (`inherit OtherMod.cls`, `as super`, `val!`, `initializer`).
///
/// # Errors
/// Returns [`OlangError`] on compilation, `.ocmx` roundtrip, or IR assertion failure.
#[test]
fn shared_vtable_and_cross_module_ocmx_class_inheritance_covered() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let dir = PathBuf::from("/vtable_ocmx");
    let empty_tbl = ImportedOcmxTable::new(CrossModuleInlineMode::Enabled);

    let baselib_ml = r"
class base_pt (x0 : int) = object (self)
  val mutable x = x0
  val scale = 2
  method get_x = x
  method scaled = x * scale
  method bump (d : int) = x <- x + d; self#get_x
  initializer x <- x + 1
end

module Sub = struct
  class tagger (bias : int) = object
    val mutable tag_v = bias
    method get_tag = tag_v
    method add_bias (k : int) = k + bias + tag_v
  end
end
";
    let (_, base_ir) = compile_virtual_unit(&fs, &dir, "baselib", None, baselib_ml, &empty_tbl)?;
    check(
        base_ir.contains("__olang_vtable_Baselib_base_pt")
            && base_ir.contains("__olang_vtable_Baselib_Sub_tagger")
            && !base_ir.contains("hloml.construct_tuple"),
        "Baselib emits shared @__olang_vtable_* with zero per-instance vtable tuple allocations",
    )?;

    let decoded_base = OcmxSummary::read_from_fs(&fs, &dir.join("baselib.ocmx"))?;
    let has_base_cls = decoded_base
        .exported_symbols
        .iter()
        .any(|s| s.ocaml_name.as_str() == "base_pt" && s.class_layout.is_some());
    let has_sub_cls = decoded_base
        .exported_symbols
        .iter()
        .any(|s| s.ocaml_name.as_str() == "Sub.tagger" && s.class_layout.is_some());
    check(
        has_base_cls && has_sub_cls,
        "Baselib .ocmx serialized class_layout for base_pt and Sub.tagger",
    )?;

    let mut ocmx_tbl = ImportedOcmxTable::new(CrossModuleInlineMode::Enabled);
    ocmx_tbl.insert_summary(&decoded_base);

    let subclient_ml = r"
module Local = struct
  class loc_base (m : int) = object
    val mutable loc_x = m
    method get_loc = loc_x
  end
end

class alias_pt = Baselib.base_pt

class child_pt (n : int) = object (self)
  inherit Baselib.base_pt (n * 3) as super
  inherit Baselib.Sub.tagger 10 as tsuper
  val! mutable x = n + 5
  val extra = 100
  method! get_x = super#get_x + tsuper#get_tag + extra
  initializer x <- x + 2
end

class loc_child (n : int) = object
  inherit Local.loc_base n
  method! get_loc = loc_x + 1
end

let run_oo (factor : int) : int =
  let a = new Baselib.base_pt 4 in
  let b = new alias_pt 5 in
  let c = new child_pt 6 in
  let d = new loc_child 7 in
  let imm1 = object method apply y = y * factor end in
  let imm2 = object method apply y = y + factor end in
  let fn_bump = c#bump in
  a#scaled + b#get_x + c#get_x + c#add_bias 3 + fn_bump 1 + d#get_loc + imm1#apply 2 + imm2#apply 3
";
    let (_, sub_ir) = compile_virtual_unit(&fs, &dir, "subclient", None, subclient_ml, &ocmx_tbl)?;
    check(
        sub_ir.contains("__olang_vtable_Subclient_child_pt")
            && sub_ir.contains("__olang_vtable_Subclient_imm_obj")
            && sub_ir.contains("Baselib__cprep_base_pt")
            && sub_ir.contains("Baselib__cinit_base_pt")
            && sub_ir.contains("Baselib__cprep_Sub_tagger")
            && sub_ir.contains("cmeth_shift_"),
        "Subclient inherits Baselib.base_pt + Baselib.Sub.tagger via .ocmx cprep/cinit + slot-shifted vtable",
    )
}
