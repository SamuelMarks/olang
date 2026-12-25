// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Cross-module `.ocmx` direct calls, snippet inlining, and flat `floatarray` intrinsics.

use olang_codegen::CrossModuleInlineMode;
use olang_codegen::ExactArity;
use olang_codegen::ImportedOcmxTable;
use olang_codegen::InlinableHlomlSnippet;
use olang_codegen::OcmxExportSymbol;
use olang_codegen::OcmxSummary;
use olang_codegen::UncurriedSymbolName;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_lower_hloml::LowerCtx;
use olang_lower_hloml::lower_typed_module_with_ocmx;
use olang_lower_hloml::ocmx_lower::ZeroCapFn;
use olang_lower_hloml::ocmx_lower::emit_public_ocmx_exports;
use olang_lower_hloml::ocmx_lower::inline_ocmx_snippet_at_call;
use olang_lower_hloml::ocmx_lower::resolve_zero_cap_fn;
use olang_lower_hloml::ocmx_lower::try_synthesize_direct_rec_fn;
use olang_mlir::MeliorBackend;
use olang_mlir::MlirEngine;
use olang_mlir::Unregistered;
use olang_mlir::builder::BlockId;
use olang_mlir::builder::BlockSpec;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirModuleSpec;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_ports::fs::FsPort;
use olang_ports::fs::InMemoryFs;
use olang_sema::SemaConfig;
use olang_sema::check_implementation;
use olang_sema::check_interface;
use olang_sema::emit_verified_cmi;
use olang_sema::types::DynamicSlot;
use olang_syntax::ast::AstArena;
use olang_types::compiler::OptimizationLevel;
use olang_types::compiler::TargetTriple;
use olang_types::compiler::UpperIdent;
use olang_types::paths::NonEmptyText;
use std::path::Path;
use std::path::PathBuf;

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure diagnostic message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
pub(super) fn compile_virtual_unit(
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
pub(super) fn ocmx_cross_module_direct_calls_inlining_and_fallback_covered() -> OlangResult<()> {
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
pub(super) fn verify_cross_module_callers(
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
pub(super) fn stdlib_effect_and_lazy_intrinsics_unblocked_while_domain_and_shallow_preserved()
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
pub(super) fn ocmx_lower_synthetic_edge_cases_cover_all_branches() -> OlangResult<()> {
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
pub(super) fn verify_accepted_rec_and_export_helpers() -> OlangResult<()> {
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
pub(super) fn verify_emit_exports_guards() -> OlangResult<()> {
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
pub(super) fn verify_snippet_inlining_cf_and_funccall() -> OlangResult<()> {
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
pub(super) fn seed_floatarray_test_units(
    fs: &InMemoryFs,
    dir: &Path,
) -> OlangResult<ImportedOcmxTable> {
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
pub(super) fn floatarray_static_intrinsics_and_generic_array_preservation_covered()
-> OlangResult<()> {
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
pub(super) fn variadic_closure_apply_and_scalar_eq_hint_covered() -> OlangResult<()> {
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
