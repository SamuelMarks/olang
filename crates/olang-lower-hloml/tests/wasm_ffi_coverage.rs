// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration and unit tests covering `WebAssembly` `[@@wasm_export]` / `[@@wasm_import]` FFI lowering.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;

use olang_codegen::ImportedOcmxTable;
use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::{
    WasmAbiValueKind, WasmExportSpec, WasmImportSpec, WasmModuleBindingsSpec, WasmParamSpec,
    extract_wasm_module_bindings, lower_typed_module_with_ocmx,
    wasm_ffi::{
        classify_sem_type_wasm_kind, classify_surface_type_wasm_kind,
        decompose_sem_arrow_wasm_kinds, decompose_surface_arrow_wasm_kinds,
        extract_attr_string_const, extract_external_wasm_import, extract_let_var_name,
        extract_param_ident_name, parse_wasm_export_attr, parse_wasm_import_attr,
        peel_constraint_pat, peel_transparent_expr,
    },
};
use olang_mlir::{MeliorBackend, MlirEngine, Unregistered};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::{
    SemaConfig, check_implementation, check_interface, emit_verified_cmi,
    types::{PrimTy, Ty, TypeId, TypeScheme, UnboxedFlag},
};
use olang_syntax::ast::{AstArena, AttrPayload};
use olang_types::compiler::{ExprId, PatId, StampId, StructItemId, TypeExprId};

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Condition expected to be `true`.
/// * `msg` - Failure diagnostic message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "wasm_ffi_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Computes a 64-bit hash for derived `Hash` trait verification.
///
/// # Arguments
/// * `val` - Value implementing [`Hash`].
///
/// # Returns
/// Computed `u64` hash digest.
fn hash_one<T: Hash>(val: &T) -> u64 {
    let mut h = DefaultHasher::new();
    val.hash(&mut h);
    h.finish()
}

/// Generic `Clone` helper avoiding `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Value to clone.
///
/// # Returns
/// Cloned value.
fn clone_of<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Verifies all [`WasmAbiValueKind`] methods and derived traits across host-binding structs.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn wasm_abi_value_kind_and_binding_spec_traits_covered() -> OlangResult<()> {
    let all_kinds = [
        WasmAbiValueKind::Int63,
        WasmAbiValueKind::Int32,
        WasmAbiValueKind::Int64,
        WasmAbiValueKind::Float64,
        WasmAbiValueKind::Bool,
        WasmAbiValueKind::String,
        WasmAbiValueKind::Bytes,
        WasmAbiValueKind::Unit,
        WasmAbiValueKind::TaggedValue,
    ];
    check(
        WasmAbiValueKind::default() == WasmAbiValueKind::TaggedValue,
        "default WasmAbiValueKind is TaggedValue",
    )?;
    for kind in all_kinds {
        let copied = kind;
        let cloned = clone_of(&kind);
        check(
            copied == cloned
                && hash_one(&copied) == hash_one(&cloned)
                && !format!("{kind:?}").is_empty()
                && !kind.external_abi_tag().is_empty()
                && !kind.ts_param_type().is_empty()
                && !kind.ts_return_type().is_empty(),
            "WasmAbiValueKind methods and traits",
        )?;
        let _ = kind.c_abi_param_mlir_type();
        if kind == WasmAbiValueKind::Unit {
            check(
                kind.c_abi_mlir_type().is_none() && kind.wit_type().is_none(),
                "Unit maps to void/None",
            )?;
        } else {
            check(
                kind.c_abi_mlir_type().is_some() && kind.wit_type().is_some(),
                "Non-unit maps to concrete MLIR and WIT types",
            )?;
        }
    }

    let p = WasmParamSpec {
        name: String::from("x"),
        kind: WasmAbiValueKind::Int63,
    };
    let exp = WasmExportSpec {
        ocaml_name: String::from("f"),
        export_name: String::from("js_f"),
        params: vec![clone_of(&p)],
        return_kind: WasmAbiValueKind::Float64,
    };
    let imp = WasmImportSpec {
        ocaml_name: String::from("h"),
        c_symbol: String::from("c_h"),
        import_module: String::from("env"),
        import_name: String::from("h"),
        params: vec![clone_of(&p)],
        return_kind: WasmAbiValueKind::Unit,
    };
    let empty_spec = WasmModuleBindingsSpec::default();
    let mod_spec = WasmModuleBindingsSpec {
        unit_name: String::from("Demo"),
        exports: vec![clone_of(&exp)],
        imports: vec![clone_of(&imp)],
    };
    check(
        empty_spec.unit_name.is_empty()
            && p == clone_of(&p)
            && exp == clone_of(&exp)
            && imp == clone_of(&imp)
            && mod_spec == clone_of(&mod_spec)
            && hash_one(&mod_spec) == hash_one(&clone_of(&mod_spec))
            && !format!("{p:?}{exp:?}{imp:?}{mod_spec:?}").is_empty(),
        "binding spec derived traits",
    )?;
    Ok(())
}

/// Verifies `[@@wasm_export]` and `[@@wasm_import]` attribute parsing, `[@@unboxed]` unwrapping, and wrappers.
///
/// # Errors
/// Returns [`OlangError`] on lowering or verification failure.
#[test]
fn wasm_exports_imports_and_wrappers_verify_in_hloml() -> OlangResult<()> {
    let src = r#"
module type S = sig val k : int end
type u_f = { vf : float } [@@unboxed]
type u_i = Ui of int [@@unboxed]
type u_null = Unull
type u_inl = Uinl of { a : int }
type abs_t

external host_add : int -> int -> int = "c_host_add" [@@wasm_import "env" "host_add"]
external host_log : string -> unit = "c_host_log" [@@noalloc] [@@wasm_import ("wasi:cli/out", "log")]
external host_hypot : u_f -> float -> float = "c_hypot" [@@wasm_import "math.hypot"]
external host_tick : unit -> bool = "c_tick" [@@wasm_import "./host.mjs"]
external host_raw : int32 -> int64 -> bytes = "c_raw" [@@wasm_import {|raw_env|} {|raw_fn|}]
external host_mod_only : char -> nativeint = "c_mod_only" [@@wasm_import "env_only"]
external host_attr_wrap : exn -> u_i = "c_wrap" [@@wasm_import ("m" : string) ("n" : string)]

let add_ints (x : int) (y : int) : int = host_add x y [@@wasm_export "add_ints"]
let tick () : unit = host_log "ok" [@@wasm_export]
let mix (b : bool) (a32 : int32) (a64 : int64) (f : float) (s : string) (bs : bytes) (u : unit) : float =
  let _ = (b, a32, a64, s, bs, u) in
  f +. 1.0
  [@@wasm_export "mix"]
let unbox_rets (x : int32) (y : int64) (s : string) : int32 =
  let _ = (y, s) in x [@@wasm_export "unbox_rets"]
let unbox_i64 (y : int64) : int64 = y [@@wasm_export "unbox_i64"]
let unbox_bool (b : bool) : bool = b [@@wasm_export "unbox_bool"]
let unbox_str (s : string) : string = s [@@wasm_export "unbox_str"]
let answer : int = 42 [@@wasm_export "answer"]
let captured =
  let base = 7 in
  fun (z : int) -> z + base
  [@@wasm_export "captured"]
let cases_fn = function 0 -> 1 | n -> n [@@wasm_export "cases_fn"]
let pat_fn ((a, _) as _pair) _ : int = a [@@wasm_export "pat_fn"]
let mod_fn (module M : S) (type a) (v : a) : int = let _ = v in M.k [@@wasm_export "mod_fn"]
let mod_anon (module _ : S) : int = 0 [@@wasm_export "mod_anon"]
let collide (x : int) : int = x [@@wasm_export "Wdemo__entry"]
let tag_vals (a : u_null) (b : u_inl) (c : abs_t) : u_null =
  let _ = (b, c) in a [@@wasm_export "tag_vals"]
"#;
    let typed = check_implementation(Path::new("wdemo.ml"), src, &SemaConfig::default(), None)?;
    let bindings = extract_wasm_module_bindings(&typed)?;
    check(
        bindings.unit_name == "Wdemo"
            && bindings.imports.len() == 7
            && bindings.exports.len() == 15,
        "expected 7 imports and 15 exports",
    )?;
    let (hloml_spec, _) = lower_typed_module_with_ocmx(&typed, &ImportedOcmxTable::default())?;
    let mut be = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut be).register_olang_dialects()?;
    let verified = engine.build_and_verify_module("Wdemo", &hloml_spec)?;
    check(
        verified.as_str().contains("wasm_export_name")
            && verified.as_str().contains("wasm_import_module")
            && verified.as_str().contains("Wdemo__entry__wasm_export"),
        "hloml module verifies with export collision rename and import attrs",
    )?;
    Ok(())
}

/// Covers `.mli` interface lowering (`ast_unit == None`), `.mli`-hidden bindings, and rejected attributes.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn wasm_hidden_mli_fallbacks_and_edge_cases_covered() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let iface_text = "val pub_fn : int -> int\n";
    fs.write_bytes(Path::new("/m/hid.mli"), iface_text.as_bytes())?;
    let typed_mli = check_interface(
        Path::new("/m/hid.mli"),
        iface_text,
        &SemaConfig::default(),
        Some(&fs),
    )?;
    let cmi_cfg = SemaConfig {
        include_dirs: vec![Path::new("/m").to_path_buf()],
        emit_ocmi_output: Some(Path::new("/m/hid.ocmi").to_path_buf()),
        ..SemaConfig::default()
    };
    let _ = emit_verified_cmi(&typed_mli, Path::new("/m/hid.mli"), &cmi_cfg, Some(&fs))?;
    let mli_bindings = extract_wasm_module_bindings(&typed_mli)?;
    check(
        mli_bindings.exports.is_empty() && mli_bindings.imports.is_empty(),
        "mli interface has empty ast_unit wasm bindings",
    )?;

    let ml_src = r#"
type 'a u_poly = Up of 'a [@@unboxed]
type u_n = Un
type abs_h
let pub_fn x = x + 1
let poly_id x = x
let hid_lam = (fun (x : int) -> x + 2) [@@wasm_export "hid_lam"]
let hid_simple (x : int) : float = 1.0 [@@wasm_export "hid_simple"]
let hid_poly : 'a. 'a -> 'a = fun x -> x [@@wasm_export "hid_poly"]
let hid_loc : type a. a -> int = fun _ -> 3 [@@wasm_export "hid_loc"]
let hid_opt ?(d = 1) (x : int) : int = x + d [@@wasm_export "hid_opt"]
let hid_inel ?(d = 1) ~k () : int = d + k [@@wasm_export "hid_inel"]
let hid_inst : (int -> int) -> int -> int = poly_id [@@wasm_export "hid_inst"]
let hid_up (v : int u_poly) (n : u_n) (a : abs_h) : int u_poly =
  let _ = (n, a) in v [@@wasm_export "hid_up"]
let hid_cap =
  let c = 9 in
  fun (x : int) -> x + c
  [@@wasm_export "hid_cap"]
let (tup_a, tup_b) = (1, 2) [@@wasm_export "ignored_tup"]
let bad_exp_ty x = x [@@wasm_export: int]
let bad_exp_empty x = x [@@wasm_export ""]
let bad_exp_int x = x [@@wasm_export 99]
external good_con_tup : int -> int = "c_con" [@@wasm_import (("env", "fn") : string * string)]
external good_abs_path : int -> int = "c_abs" [@@wasm_import "/abs/host.mjs"]
external good_wit_ns : int -> int = "c_wit" [@@wasm_import "wasi:io/poll"]
external bad_imp0 : int -> int = "c0" [@@wasm_import]
external bad_imp1 : int -> int = "c1" [@@wasm_import: int]
external bad_imp2 : int -> int = "c2" [@@wasm_import 42]
external bad_imp3 : int -> int = "c3" [@@wasm_import ""]
external bad_imp4 : int -> int = "c4" [@@wasm_import "" "fn"]
external bad_imp5 : int -> int = "c5" [@@wasm_import "mod" ""]
external bad_imp6 : int -> int = "c6" [@@wasm_import ("", "fn")]
external bad_imp7 : int -> int = "c7" [@@wasm_import ("mod", "")]
external bad_imp8 : int -> int = "c8" [@@wasm_import ("a", "b", "c")]
external bad_imp9 : int -> int = "c9" [@@wasm_import "env" "a" "b"]
external bad_imp10 : int -> int = "c10" [@@wasm_import "env."]
"#;
    let sema_cfg = SemaConfig {
        include_dirs: vec![Path::new("/m").to_path_buf()],
        emit_ocmi_output: None,
        ..SemaConfig::default()
    };
    let typed_ml = check_implementation(Path::new("/m/hid.ml"), ml_src, &sema_cfg, Some(&fs))?;
    let spec = extract_wasm_module_bindings(&typed_ml)?;
    check(
        spec.exports.len() == 9 && spec.imports.len() == 4,
        "hidden bindings extracted and valid/invalid attrs classified",
    )?;
    let (hloml_hid, _) = lower_typed_module_with_ocmx(&typed_ml, &ImportedOcmxTable::default())?;
    let mut be = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut be).register_olang_dialects()?;
    let _ = engine.build_and_verify_module("Hid", &hloml_hid)?;

    let mut stripped = typed_ml.clone();
    stripped.sig_body.values.clear();
    stripped.expr_types.clear();
    let stripped_spec = extract_wasm_module_bindings(&stripped)?;
    check(
        stripped_spec.exports.len() == 9,
        "fallback_let_wasm_kinds handles empty expr_types",
    )?;
    check_surface_and_oob_fallbacks(&typed_ml)?;
    check_synthetic_arena_and_attr_edges(&typed_ml)
}

/// Covers surface type decomposition, `[@@wasm_import]` without `.mli` `sig_body`, and out-of-bounds handles.
///
/// # Arguments
/// * `typed_ml` - Elaborated [`olang_sema::TypedModule`] fixture.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn check_surface_and_oob_fallbacks(typed_ml: &olang_sema::TypedModule) -> OlangResult<()> {
    let surf_src = r#"
module type MS = sig type t end
module M = struct type 'a t = 'a type u = int end
external e_all : 'a. (module X : MS) -> (unit as 'u) -> bool -> int -> char -> int32 -> int64 -> nativeint -> float -> string -> bytes -> int list -> int M.t -> M.u -> (module MS) -> (int * int) = "c_all" [@@wasm_import "m.f"]
"#;
    let mut typed_s =
        check_implementation(Path::new("surf.ml"), surf_src, &SemaConfig::default(), None)?;
    typed_s.sig_body.values.clear();
    let s_bindings = extract_wasm_module_bindings(&typed_s)?;
    check(
        s_bindings.imports.len() == 1,
        "surface arrow fallback extracts all primitive, qualified, parameterized, and functor types",
    )?;
    if let Some(unit) = &typed_s.ast_unit {
        for &item_id in &unit.items {
            if let Ok(node) = unit.arena.get(item_id)
                && let olang_syntax::ast::StructItem::External(ext) = &node.kind
            {
                let (doms, ret) = decompose_surface_arrow_wasm_kinds(&unit.arena, ext.ty);
                check(
                    doms.len() == 15 && ret == WasmAbiValueKind::TaggedValue,
                    "decompose_surface_arrow_wasm_kinds covers all surface kinds",
                )?;
                let _ = extract_external_wasm_import(&typed_s, &unit.arena, ext, &node.attrs);
            }
        }
    }

    let empty_ast = AstArena::new();
    check(
        peel_transparent_expr(&empty_ast, ExprId::new(999)) == ExprId::new(999)
            && peel_constraint_pat(&empty_ast, PatId::new(999)) == PatId::new(999)
            && extract_param_ident_name(&empty_ast, PatId::new(999), 4) == "arg4"
            && extract_let_var_name(&empty_ast, PatId::new(999)).is_none()
            && extract_attr_string_const(&empty_ast, ExprId::new(999)).is_none()
            && classify_surface_type_wasm_kind(&empty_ast, TypeExprId::new(999))
                == WasmAbiValueKind::TaggedValue
            && decompose_surface_arrow_wasm_kinds(&empty_ast, TypeExprId::new(999))
                .0
                .is_empty()
            && parse_wasm_export_attr(&empty_ast, &[], "").is_none()
            && parse_wasm_import_attr(&empty_ast, &[], "").is_none()
            && classify_sem_type_wasm_kind(&typed_ml.arena, TypeId::new(999_999))
                == WasmAbiValueKind::TaggedValue
            && decompose_sem_arrow_wasm_kinds(&typed_ml.arena, TypeId::new(999_999), None)
                .0
                .is_empty(),
        "out-of-bounds arena queries fall back without panicking",
    )?;

    let mut broken = typed_ml.clone();
    if let Some(u) = &mut broken.ast_unit {
        u.items.push(StructItemId::new(999_999));
    }
    check(
        extract_wasm_module_bindings(&broken).is_err()
            && lower_typed_module_with_ocmx(&broken, &ImportedOcmxTable::default()).is_err(),
        "broken StructItemId propagates error from both bindings extractor and wrapper emitter",
    )?;
    let empty_iface = check_interface(Path::new("e.mli"), "", &SemaConfig::default(), None)?;
    let _ = lower_typed_module_with_ocmx(&empty_iface, &ImportedOcmxTable::default())?;
    Ok(())
}

/// Covers synthetic [`olang_sema::types::TypeArena`] `Ty::Poly` / `[@@unboxed]` edge stamps and invalid attribute payloads.
///
/// # Arguments
/// * `typed_ml` - Base [`olang_sema::TypedModule`] providing cloned declarations and attributes.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn check_synthetic_arena_and_attr_edges(typed_ml: &olang_sema::TypedModule) -> OlangResult<()> {
    let mut arena = typed_ml.arena.clone();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let poly_ty = arena.alloc(Ty::Poly(TypeScheme::mono(int_ty)));
    let unknown_constr = arena.alloc(Ty::Constr {
        stamp: StampId::new(888_888),
        display_name: String::from("unk"),
        args: Vec::new(),
    });
    check(
        classify_sem_type_wasm_kind(&arena, poly_ty) == WasmAbiValueKind::Int63
            && decompose_sem_arrow_wasm_kinds(&arena, poly_ty, None).1 == WasmAbiValueKind::Int63
            && classify_sem_type_wasm_kind(&arena, unknown_constr) == WasmAbiValueKind::TaggedValue,
        "Ty::Poly peeling and unknown StampId fallback covered",
    )?;

    let cloned_decls: Vec<_> = arena.type_decls_iter().map(|(_, d)| d.clone()).collect();
    for (idx, mut d) in cloned_decls.into_iter().enumerate() {
        let syn_stamp = StampId::new(u32::try_from(900_000_usize.saturating_add(idx)).unwrap_or(0));
        d.stamp = syn_stamp;
        d.unboxed = UnboxedFlag::Unboxed;
        arena.register_type_decl(d);
        let cty = arena.alloc(Ty::Constr {
            stamp: syn_stamp,
            display_name: String::from("syn"),
            args: Vec::new(),
        });
        let _ = classify_sem_type_wasm_kind(&arena, cty);
    }

    if let Some(unit) = &typed_ml.ast_unit {
        for &item_id in &unit.items {
            if let Ok(node) = unit.arena.get(item_id)
                && let olang_syntax::ast::StructItem::External(ext) = &node.kind
                && let Some(mut imp_attr) = ext
                    .attrs
                    .iter()
                    .find(|a| a.name.as_str() == "wasm_import")
                    .cloned()
            {
                let _ = parse_wasm_import_attr(&unit.arena, std::slice::from_ref(&imp_attr), "");
                imp_attr.payload = AttrPayload::Expr(ExprId::new(999_999));
                let bad_eid = parse_wasm_import_attr(&unit.arena, &[imp_attr], "fb");
                check(bad_eid.is_none(), "bad ExprId in wasm_import returns None")?;
            }
        }
    }
    Ok(())
}
