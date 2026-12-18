// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Positive lit-suite and OCaml 5.3-5.5.2 lowering verification tests for `olang-lower-hloml`.

use std::fs;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::{lower_implementation_to_hloml, lower_interface_to_hloml};
use olang_mlir::MeliorBackend;
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::{SemaConfig, check_interface, emit_verified_cmi};

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure diagnostic label.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "lower_hloml_conformance",
            message: msg.to_owned(),
        })
    }
}

/// Lowers `src` as a `.ml` implementation unit through `MeliorBackend` and returns verified MLIR text.
///
/// # Arguments
/// * `src` - OCaml 5.5.2 implementation source.
///
/// # Returns
/// Verified canonical `hloml` MLIR module string.
///
/// # Errors
/// Returns [`OlangError`] on frontend, semantic, lowering, or MLIR verification failure.
fn lower_ok(src: &str) -> OlangResult<String> {
    let mut backend = MeliorBackend::new();
    let (verified, _) = lower_implementation_to_hloml(
        Path::new("unit.ml"),
        src,
        &SemaConfig::default(),
        None,
        &mut backend,
    )?;
    Ok(verified.as_str().to_owned())
}

/// Collects all `.ml` files (excluding `Inputs/` subdirectories) under `dir`.
///
/// # Arguments
/// * `dir` - Root directory to traverse.
/// * `out` - Output list of `.ml` paths.
///
/// # Errors
/// Returns [`OlangError`] on filesystem read failure.
fn collect_ml_files(dir: &Path, out: &mut Vec<PathBuf>) -> OlangResult<()> {
    let entries = fs::read_dir(dir).map_err(|e| OlangError::io(dir, e))?;
    let mut paths: Vec<PathBuf> = Vec::new();
    for entry in entries {
        let ent = entry.map_err(|e| OlangError::io(dir, e))?;
        paths.push(ent.path());
    }
    paths.sort();
    for path in paths {
        if path.is_dir() {
            if path.file_name().and_then(|n| n.to_str()) != Some("Inputs") {
                collect_ml_files(&path, out)?;
            }
        } else if path.extension().and_then(|e| e.to_str()) == Some("ml") {
            out.push(path);
        }
    }
    Ok(())
}

/// Verifies that all positive `tests/lit/{Parser,Semantics,Evaluate}/` `.ml` programs lower and verify in `hloml`.
///
/// # Errors
/// Returns [`OlangError`] if any positive standalone lit program fails `hloml` verification.
#[test]
fn all_positive_lit_ml_programs_lower_and_verify_in_hloml() -> OlangResult<()> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut ml_files = Vec::new();
    for sub in [
        "../../tests/lit/Parser",
        "../../tests/lit/Semantics",
        "../../tests/lit/Evaluate",
    ] {
        collect_ml_files(&manifest_dir.join(sub), &mut ml_files)?;
    }

    let mut lowered_count: usize = 0;
    let mut backend = MeliorBackend::new();
    for ml_path in &ml_files {
        let src = fs::read_to_string(ml_path).map_err(|e| OlangError::io(ml_path, e))?;
        if src.contains("check-errors")
            || src.contains("%not")
            || src.contains("not %olang_fc1")
            || src.contains("-I ")
        {
            continue;
        }
        let (verified, _) = lower_implementation_to_hloml(
            ml_path,
            &src,
            &SemaConfig::default(),
            None,
            &mut backend,
        )?;
        check(
            verified.as_str().contains("hloml.pack_module"),
            &format!("missing pack_module in {}", ml_path.display()),
        )?;
        lowered_count = lowered_count.saturating_add(1);
    }
    check(lowered_count > 0, "expected positive lit .ml files")
}

/// Exercises OCaml 5.3, 5.4, and 5.5.2 language features through `lower_implementation_to_hloml`.
///
/// # Errors
/// Returns [`OlangError`] on lowering or verification failure.
#[test]
fn ocaml_53_54_55_features_lower_cleanly() -> OlangResult<()> {
    let eff_53 = lower_ok(
        r"
type _ Effect.t += Ask : int Effect.t | Tell : int -> unit Effect.t
exception Boom of int

let run_53 () =
  match Effect.perform Ask + 1 with
  | v when v > 0 -> v
  | v -> v
  | exception Boom n when n > 0 -> n
  | exception Not_found -> 0
  | effect Ask, k when true -> Effect.Deep.continue k 41
  | effect Tell _, k -> Effect.Deep.discontinue k Exit
",
    )?;
    check(
        eff_53.contains("hloml.match_with_deep")
            && eff_53.contains("hloml.continue_deep")
            && eff_53.contains("hloml.discontinue_deep"),
        "OCaml 5.3 deep effect syntax",
    )?;

    let tup_54 = lower_ok(
        r"
type counter = { mutable v : int [@atomic]; tag : int }
type unboxed_rec = { inner_f : float } [@@unboxed]
type unboxed_adt = WrapInt of int [@@unboxed]

let run_54 () =
  let x = 10 in
  let y = 20 in
  let lt = (~x, ~y, 30) in
  let (~y:py, ~x:px, _) = lt in
  let (~y:oy, ..) = lt in
  let ia : int iarray = [| px; py; oy |] in
  let ia2 = [|: 1; 2 :|] in
  let m_ia = match ia with | [| a; b; c |] -> a + b + c | _ -> 0 in
  let m_ia2 = match ia2 with | [|: a; b :|] -> a + b | _ -> 0 in
  let c = { v = 0; tag = 1 } in
  c.v <- 5;
  let cur = c.v in
  let loc = [%atomic.loc c.v] in
  Atomic.Loc.set loc 7;
  let old = Atomic.Loc.exchange loc 8 in
  let ok = Atomic.Loc.compare_and_set loc 8 9 in
  let prev = Atomic.Loc.fetch_and_add loc 1 in
  let got = Atomic.Loc.get loc in
  let ur = { inner_f = 3.5 } in
  let uf = ur.inner_f in
  let { inner_f = uf2 } = ur in
  let wi = WrapInt 99 in
  let uwi = match wi with WrapInt k -> k in
  if ok then m_ia + m_ia2 + cur + old + prev + got + uwi + (if uf = uf2 then 1 else 0) else 0
",
    )?;
    check(
        tup_54.contains("hloml.construct_iarray")
            && tup_54.contains("hloml.atomic_field_loc")
            && tup_54.contains("hloml.atomic_loc_cas")
            && tup_54.contains("hloml.atomic_loc_faa"),
        "OCaml 5.4 labeled tuples, iarray, atomic fields, unboxed",
    )?;

    lower_ocaml_55_and_cmi_coercion()
}

/// Exercises OCaml 5.5 modular explicits, polymorphic params, external types, local items, and `.ocmi` coercion.
///
/// # Errors
/// Returns [`OlangError`] on lowering or verification failure.
fn lower_ocaml_55_and_cmi_coercion() -> OlangResult<()> {
    let o55 = lower_ok(
        r#"
module type S = sig
  type t
  val zero : t
  val succ : t -> t
end

module IntS = struct
  type t = int
  let zero = 0
  let succ n = n + 1
end

type ext_a = external "ext_a"
type ext_b = external "ext_b"
type (_, _) eq = Refl : ('a, 'a) eq

let impossible (w : (ext_a, ext_b) eq) : int =
  match w with
  | _ -> .

let poly_apply (f : 'a. 'a -> 'a) = (f 1, f true)

let bump (module M : S) : M.t = M.succ M.zero
let bumped = bump (module IntS)

let local_items () =
  let type local_t = LOne | LTwo of int in
  let module LM = struct let k = 12 end in
  let module type LMT = sig val k : int end in
  let class lc = object method get = LM.k end in
  let class type lct = object method get : int end in
  let exception LocalExn of int in
  let open LM in
  let o = new lc in
  let m = match LTwo k with LOne -> 0 | LTwo n -> n in
  try
    if m < 0 then raise (LocalExn m) else o#get + m
  with LocalExn z -> z

let range_552 (n : int) (c : char) =
  let a = match n with -4611686018427387904 .. 0 -> 1 | 1 .. 4611686018427387903 -> 2 | _ -> 3 in
  let b = match c with 'a' .. 'z' -> 10 | _ -> 20 in
  a + b
"#,
    )?;
    check(
        o55.contains("hloml.unpack_module") && o55.contains("hloml.make_object"),
        "OCaml 5.5 features lowered",
    )?;

    let fs = InMemoryFs::new();
    let mli_src = "val exported : int\n";
    fs.write_bytes(Path::new("m.mli"), mli_src.as_bytes())?;
    let typed_mli = check_interface(
        Path::new("m.mli"),
        mli_src,
        &SemaConfig::default(),
        Some(&fs),
    )?;
    let mut cfg = SemaConfig {
        include_dirs: vec![PathBuf::from(".")],
        emit_ocmi_output: Some(PathBuf::from("m.ocmi")),
        ..SemaConfig::default()
    };
    let _ = emit_verified_cmi(&typed_mli, Path::new("m.mli"), &cfg, Some(&fs))?;
    cfg.emit_ocmi_output = None;

    let mut backend = MeliorBackend::new();
    let (impl_out, _) = lower_implementation_to_hloml(
        Path::new("m.ml"),
        "let hidden = 10\nlet exported = hidden + 5\n",
        &cfg,
        Some(&fs),
        &mut backend,
    )?;
    let (iface_out, _) =
        lower_interface_to_hloml(Path::new("m.mli"), mli_src, &cfg, Some(&fs), &mut backend)?;
    check(
        impl_out.as_str().contains("hloml.unpack_module")
            && iface_out.as_str().contains("M__interface"),
        "mli_coercion and interface stub lowered",
    )
}
