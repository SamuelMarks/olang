// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Positive and negative semantic tests across all 6 [`OcamlStandard`] target eras (`V5_0`..`V5_5`).

use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::{
    SemaAliasDepsMode, SemaConfig, check_implementation, check_interface, checker::SemaDiagnostic,
    emit_verified_cmi,
};
use olang_types::{OcamlStandard, modes::DiagnosticKind};

/// Non-panicking boolean check helper for `sema_ocaml_standards_coverage`.
///
/// # Arguments
/// * `cond` - Expected `true` predicate.
/// * `msg` - Diagnostic message when `cond` is `false`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `!cond`.
fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "sema_ocaml_standards_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Builds a virtual [`InMemoryFs`] staging minimal `.ocmi` interfaces for era-gated `Stdlib` units
/// (`Type`, `Dynarray`, `Iarray`, `Pair`, `Pqueue`, `Repr`, and `Stdlib`) plus a `-H` hidden helper.
///
/// # Returns
/// Populated [`InMemoryFs`] with `/inc` and `/hid` directories.
///
/// # Errors
/// Returns [`OlangError`] if compiling any virtual `.mli` fails.
fn build_era_stdlib_fs() -> OlangResult<InMemoryFs> {
    let fs = InMemoryFs::new();
    let hid_mli = Path::new("/hid/hidden_dep.mli");
    let hid_src = "type hidden_t = int\n";
    fs.write_bytes(hid_mli, hid_src.as_bytes())?;
    let hid_cfg = SemaConfig {
        include_dirs: vec![PathBuf::from("/hid")],
        emit_ocmi_output: Some(PathBuf::from("/hid/hidden_dep.ocmi")),
        ..SemaConfig::default()
    };
    let hid_typed = check_interface(hid_mli, hid_src, &hid_cfg, Some(&fs))?;
    let _ = emit_verified_cmi(&hid_typed, hid_mli, &hid_cfg, Some(&fs))?;

    let units = [
        (
            "type",
            "type ('a, 'b) eq = Equal : ('a, 'a) eq\nval magic_id : int\n",
        ),
        ("dynarray", "type 'a t\nval create : unit -> 'a t\n"),
        (
            "iarray",
            "type +'a t = 'a iarray\nval length : 'a t -> int\n",
        ),
        (
            "pair",
            "type ('a, 'b) t = 'a * 'b\nval make : 'a -> 'b -> ('a, 'b) t\n",
        ),
        ("pqueue", "type t\nval empty : t\n"),
        ("repr", "val phys_equal : 'a -> 'a -> bool\n"),
        (
            "stdlib",
            concat!(
                "module Type = Type\n",
                "module Dynarray = Dynarray\n",
                "module Iarray = Iarray\n",
                "module Pair = Pair\n",
                "module Pqueue = Pqueue\n",
                "module Repr = Repr\n",
                "module Sub : sig val k : int end\n",
            ),
        ),
    ];
    for (stem, src) in units {
        let p = PathBuf::from(format!("/inc/{stem}.mli"));
        fs.write_bytes(&p, src.as_bytes())?;
        let cfg = SemaConfig {
            include_dirs: vec![PathBuf::from("/inc")],
            hidden_include_dirs: vec![PathBuf::from("/hid")],
            emit_ocmi_output: Some(PathBuf::from(format!("/inc/{stem}.ocmi"))),
            alias_deps: if stem == "stdlib" {
                SemaAliasDepsMode::NoAliasDeps
            } else {
                SemaAliasDepsMode::TrackAliasDeps
            },
            standard: OcamlStandard::V5_5,
            ..SemaConfig::default()
        };
        let typed = check_interface(&p, src, &cfg, Some(&fs))?;
        let _ = emit_verified_cmi(&typed, &p, &cfg, Some(&fs))?;
    }
    Ok(fs)
}

/// Constructs a [`SemaConfig`] targeting `standard` with `/inc` and `/hid` `.ocmi` directories.
///
/// # Arguments
/// * `standard` - Target [`OcamlStandard`].
///
/// # Returns
/// Configured [`SemaConfig`].
fn cfg_for(standard: OcamlStandard) -> SemaConfig {
    let mut cfg = SemaConfig {
        include_dirs: vec![PathBuf::from("/inc")],
        hidden_include_dirs: vec![PathBuf::from("/hid")],
        standard,
        ..SemaConfig::default()
    };
    let _ = cfg.warning_filters.apply_warning_spec("-70");
    cfg
}

/// Verifies that checking `source` under `standard` fails with [`OlangError::UnsupportedOcamlStandard`]
/// requiring `expected_min`.
///
/// # Arguments
/// * `fs` - Virtual [`InMemoryFs`] with staged `.ocmi` files (`None` to test pure-prelude mode).
/// * `standard` - Active [`OcamlStandard`].
/// * `expected_min` - Expected `required_standard` [`OcamlStandard`].
/// * `source` - `.ml` source snippet expected to fail.
///
/// # Errors
/// Returns [`OlangError`] if `source` succeeds or fails with a different error variant.
fn expect_era_err(
    fs: Option<&dyn FsPort>,
    standard: OcamlStandard,
    expected_min: OcamlStandard,
    source: &str,
) -> OlangResult<()> {
    let cfg = if fs.is_some() {
        cfg_for(standard)
    } else {
        SemaConfig {
            standard,
            ..SemaConfig::default()
        }
    };
    let res = check_implementation(Path::new("/work/test.ml"), source, &cfg, fs);
    match res {
        Err(err @ OlangError::UnsupportedOcamlStandard { .. }) => {
            if let OlangError::UnsupportedOcamlStandard {
                required_standard,
                active_standard,
                ..
            } = &err
            {
                ensure(
                    *required_standard == expected_min.as_token()
                        && *active_standard == standard.as_token(),
                    "unexpected required/active standard tokens on UnsupportedOcamlStandard",
                )?;
            }
            let diag = SemaDiagnostic::from_olang_error(&err, Path::new("/work/fallback.ml"));
            ensure(
                diag.kind == DiagnosticKind::Error
                    && diag.message.contains(expected_min.as_token()),
                "SemaDiagnostic::from_olang_error must preserve UnsupportedOcamlStandard details",
            )
        }
        Ok(_) => ensure(
            false,
            &format!("expected era error for `{source}` under {standard}"),
        ),
        Err(other) => ensure(
            false,
            &format!("expected UnsupportedOcamlStandard for `{source}`, got {other}"),
        ),
    }
}

/// Tests `OcamlStandard::V5_0` and `V5_1` positive baseline and negative `5.1`–`5.5` era rejections.
///
/// # Errors
/// Returns [`OlangError`] on any unexpected acceptance or rejection.
#[test]
fn ocaml_5_0_and_5_1_enforce_language_and_stdlib_era_gates() -> OlangResult<()> {
    ensure(
        ensure(false, "probe").is_err(),
        "ensure(false) must return Err",
    )?;
    let other_diag = SemaDiagnostic::from_olang_error(
        &OlangError::CliUsage {
            tool: "test",
            message: String::from("usage"),
        },
        Path::new("fallback.ml"),
    );
    ensure(
        other_diag.kind == DiagnosticKind::Error && other_diag.file == Path::new("fallback.ml"),
        "fallback SemaDiagnostic conversion must use fallback_file",
    )?;

    let fs = build_era_stdlib_fs()?;

    // OCaml 5.0 baseline constructs: algebraic effects via Effect.Deep, classic first-class modules,
    // polymorphic record fields, local modules/opens/exceptions, and user shadowing of newer module names.
    let baseline_5_0 = concat!(
        "module type S = sig type t val x : t end\n",
        "module type S_adt = sig type t = A end\n",
        "type poly_rec = { id : 'a. 'a -> 'a }\n",
        "module Dynarray = struct let custom = 7 end\n",
        "let use_classic (module M : S with type t = int) = M.x + Dynarray.custom\n",
        "let use_classic_ret (module M : S with type t = int) : M.t = M.x\n",
        "let use_adt (module M : S_adt) = M.A\n",
        "class c = object\n",
        "  method m (module M : S with type t = int) = M.x\n",
        "end\n",
        "let local_ok =\n",
        "  let module L = struct let v = 1 end in\n",
        "  let exception LocalExn in\n",
        "  let open L in\n",
        "  try v + Stdlib.Sub.k with LocalExn -> 0\n",
    );
    let _ = check_implementation(
        Path::new("/work/base50.ml"),
        baseline_5_0,
        &cfg_for(OcamlStandard::V5_0),
        Some(&fs),
    )?;

    // V5_0 rejects 5.1 `Type` (both loaded `.ocmi` and pure prelude without `fs`).
    expect_era_err(
        Some(&fs),
        OcamlStandard::V5_0,
        OcamlStandard::V5_1,
        "let x = Type.magic_id\n",
    )?;
    expect_era_err(
        None,
        OcamlStandard::V5_0,
        OcamlStandard::V5_1,
        "let x = Type.magic_id\n",
    )?;

    // V5_1 accepts 5.1 `Type`, but rejects 5.2..5.5 additions.
    let _ = check_implementation(
        Path::new("/work/ok51.ml"),
        "let x = Type.magic_id\n",
        &cfg_for(OcamlStandard::V5_1),
        Some(&fs),
    )?;

    for std in [OcamlStandard::V5_0, OcamlStandard::V5_1] {
        // 5.2 gates: `Dynarray`, `Stdlib.Dynarray`, and local open patterns `M.(...)`.
        expect_era_err(
            Some(&fs),
            std,
            OcamlStandard::V5_2,
            "let d = Dynarray.create ()\n",
        )?;
        expect_era_err(
            Some(&fs),
            std,
            OcamlStandard::V5_2,
            "let d = Stdlib.Dynarray.create ()\n",
        )?;
        expect_era_err(
            None,
            std,
            OcamlStandard::V5_2,
            "module M = struct type t = A of int end\nlet f = function M.(A n) -> n\n",
        )?;
    }
    Ok(())
}

/// Tests `OcamlStandard::V5_2` and `V5_3` positive features and negative `5.3`–`5.5` rejections.
///
/// # Errors
/// Returns [`OlangError`] on any unexpected acceptance or rejection.
#[test]
fn ocaml_5_2_and_5_3_enforce_effect_utf8_and_5_4_gates() -> OlangResult<()> {
    let fs = build_era_stdlib_fs()?;

    // V5_2 allows `Dynarray` and local open patterns `M.(...)`.
    let ok_5_2 = concat!(
        "module M = struct type t = A of int end\n",
        "let d = Dynarray.create ()\n",
        "let f = function M.(A n) -> n\n",
    );
    let _ = check_implementation(
        Path::new("/work/ok52.ml"),
        ok_5_2,
        &cfg_for(OcamlStandard::V5_2),
        Some(&fs),
    )?;

    // V5_2 rejects 5.3 `match ... with effect` / `try ... with effect` arms and UTF-8 identifiers (in `.ml` and sibling `.mli`).
    expect_era_err(
        Some(&fs),
        OcamlStandard::V5_2,
        OcamlStandard::V5_3,
        "type _ Effect.t += Ping : int Effect.t\nlet h f = match f () with x -> x | effect Ping, k -> Effect.Deep.continue k 1\n",
    )?;
    expect_era_err(
        Some(&fs),
        OcamlStandard::V5_2,
        OcamlStandard::V5_3,
        "type _ Effect.t += Ping : int Effect.t\nlet h f = try f () with effect Ping, k -> Effect.Deep.continue k 1\n",
    )?;
    expect_era_err(
        Some(&fs),
        OcamlStandard::V5_2,
        OcamlStandard::V5_3,
        "let café = 1\n",
    )?;
    fs.write_bytes(Path::new("/work/sib.mli"), "val café : int\n".as_bytes())?;
    let sib_res = check_implementation(
        Path::new("/work/sib.ml"),
        "let x = 1\n",
        &cfg_for(OcamlStandard::V5_2),
        Some(&fs),
    );
    ensure(
        matches!(sib_res, Err(OlangError::UnsupportedOcamlStandard { .. })),
        "sibling .mli with UTF-8 identifier must fail under OCaml 5.2",
    )?;
    let mli_res = check_interface(
        Path::new("/work/intf52.mli"),
        "val café : int\n",
        &cfg_for(OcamlStandard::V5_2),
        Some(&fs),
    );
    ensure(
        matches!(mli_res, Err(OlangError::UnsupportedOcamlStandard { .. })),
        "check_interface with UTF-8 identifier must fail under OCaml 5.2",
    )?;

    // V5_3 allows `match ... with effect` arms and UTF-8 identifiers!
    let ok_5_3 = concat!(
        "type _ Effect.t += Ping : int Effect.t\n",
        "let café f =\n",
        "  match f () with\n",
        "  | x -> x\n",
        "  | effect Ping, k -> Effect.Deep.continue k 42\n",
    );
    let _ = check_implementation(
        Path::new("/work/ok53.ml"),
        ok_5_3,
        &cfg_for(OcamlStandard::V5_3),
        Some(&fs),
    )?;
    let _ = check_interface(
        Path::new("/work/ok53.mli"),
        "val café : (unit -> int) -> int\n",
        &cfg_for(OcamlStandard::V5_3),
        Some(&fs),
    )?;

    // V5_3 rejects all 5.4 additions: labeled tuples, open tuple patterns, iarray, Pair, Pqueue, [@atomic], [%atomic.loc].
    for snippet_5_4 in [
        "let p = (~x:1, ~y:2)\n",
        "type t = x:int * y:int\n",
        "let f (~x, ~y) = x + y\n",
        "let f (p : int * int) = match p with (x, ..) -> x\n",
        "let a = [: 1; 2 :]\n",
        "let a = [|: 1; 2 :|]\n",
        "let f x = match x with [: a :] -> a | _ -> 0\n",
        "type t = int iarray\n",
        "let n = Iarray.length\n",
        "let p = Pair.make 1 2\n",
        "let q = Pqueue.empty\n",
        "type counter = { mutable c : int [@atomic] }\n",
        "type box = { mutable c : int }\nlet loc (b : box) = [%atomic.loc b.c]\n",
    ] {
        expect_era_err(
            Some(&fs),
            OcamlStandard::V5_3,
            OcamlStandard::V5_4,
            snippet_5_4,
        )?;
    }
    Ok(())
}

/// Tests `OcamlStandard::V5_4` and `V5_5` positive features and negative `5.5` rejections under `V5_4`.
///
/// # Errors
/// Returns [`OlangError`] on any unexpected acceptance or rejection.
#[test]
fn ocaml_5_4_and_5_5_enforce_poly_params_modular_explicits_local_types_and_repr() -> OlangResult<()>
{
    let fs = build_era_stdlib_fs()?;

    // V5_4 allows labeled tuples, open tuple patterns, iarray, Pair, Pqueue, and [@atomic] + [%atomic.loc].
    let ok_5_4 = concat!(
        "type pt = x:int * y:int\n",
        "type counter = { mutable c : int [@atomic] }\n",
        "let mk () : pt = (~x:10, ~y:32)\n",
        "let proj (p : pt) = match p with (~x, ..) -> x\n",
        "let ia : int iarray = [: 10; 20 :]\n",
        "let ia_sum = match ia with [: a; b :] -> a + b | _ -> Iarray.length ia\n",
        "let pr = Pair.make 1 Pqueue.empty\n",
        "let get_loc (r : counter) = [%atomic.loc r.c]\n",
    );
    let _ = check_implementation(
        Path::new("/work/ok54.ml"),
        ok_5_4,
        &cfg_for(OcamlStandard::V5_4),
        Some(&fs),
    )?;

    // V5_4 rejects all 5.5 additions: polymorphic parameters, modular explicits, generalized local items, and `Repr`.
    for snippet_5_5 in [
        "let use_poly (f : 'a. 'a -> 'a) = (f 1, f \"ok\")\n",
        "module type S = sig val apply : ('a. 'a -> 'a) -> int end\n",
        "module type S = sig type t val x : t end\nmodule type U = sig val f : (module M : S) -> M.t -> M.t end\n",
        "module type S = sig type t val id : t -> t end\nlet app (module M : S) (v : M.t) = M.id v\n",
        "let inline_mod (module M : sig val x : int end) = M.x\n",
        "module type S = sig val x : int end\nmodule type F = functor (X : S) -> S\nlet use_f (module M : F) = 0\n",
        "class c = object method m (module M : sig val x : int end) = M.x end\n",
        "class c = object\n  method m =\n    let module type S = sig val x : int end in\n    let module type F = functor (X : S) -> S in\n    object method g (module M : F) = 0 end\nend\n",
        "let f () = let type local_t = Box of int in match Box 7 with Box n -> n\n",
        "let f () = let module type LS = sig val x : int end in 0\n",
        "let f () = let class lc = object method v = 1 end in (new lc)#v\n",
        "let f () = let class type lct = object method v : int end in 0\n",
        "let same = Repr.phys_equal 1 1\n",
    ] {
        expect_era_err(
            Some(&fs),
            OcamlStandard::V5_4,
            OcamlStandard::V5_5,
            snippet_5_5,
        )?;
    }

    // V5_5 enables the full OCaml 5.5 language and 80-unit Stdlib surface!
    let ok_5_5 = concat!(
        "module type Show = sig type t val show : t -> string end\n",
        "let show_val (module M : Show) (x : M.t) : string = M.show x\n",
        "module type PolySig = sig\n",
        "  val apply_both : ('a. 'a -> 'a) -> int * string\n",
        "  val show_dep : (module M : Show) -> M.t -> string\n",
        "end\n",
        "let apply_both (f : 'a. 'a -> 'a) = (f 42, f \"ocaml5.5\")\n",
        "let inline_mod (module M : sig val k : int end) = M.k\n",
        "let local_features () =\n",
        "  let type box = Box of int in\n",
        "  let module type Empty = sig end in\n",
        "  let class counter = object method get = 55 end in\n",
        "  let class type counter_t = object method get : int end in\n",
        "  let Box n = Box ((new counter :> counter_t)#get) in\n",
        "  if Repr.phys_equal n n then n else 0\n",
    );
    let _ = check_implementation(
        Path::new("/work/ok55.ml"),
        ok_5_5,
        &cfg_for(OcamlStandard::V5_5),
        Some(&fs),
    )?;
    Ok(())
}

/// Verifies OCaml 5.3+ `try ... with | effect ...` acceptance and `MatchArmContext` pattern-position rejections.
///
/// # Errors
/// Returns [`OlangError`] on unexpected semantic accept/reject mismatches.
#[test]
fn try_with_effect_and_match_arm_context_rules_enforced() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let ok_try_eff = concat!(
        "type _ Effect.t += Ping : int Effect.t\n",
        "let try_café f =\n",
        "  try f () with\n",
        "  | Not_found -> -1\n",
        "  | effect Ping, k -> Effect.Deep.continue k 42\n",
    );
    let _ = check_implementation(
        Path::new("/work/ok_try53.ml"),
        ok_try_eff,
        &cfg_for(OcamlStandard::V5_3),
        Some(&fs),
    )?;
    let bad_try_exn = check_implementation(
        Path::new("/work/bad_try_exn.ml"),
        "let f () = try 1 with | exception Not_found -> 0\n",
        &cfg_for(OcamlStandard::V5_5),
        Some(&fs),
    );
    ensure(
        matches!(bad_try_exn, Err(OlangError::PatternCheck { .. })),
        "`exception p` pattern inside `try ... with` must be rejected",
    )?;
    let bad_fn_eff = check_implementation(
        Path::new("/work/bad_fn_eff.ml"),
        "type _ Effect.t += Ping : int Effect.t\nlet f = function | 0 -> 0 | effect Ping, k -> Effect.Deep.continue k 1\n",
        &cfg_for(OcamlStandard::V5_5),
        Some(&fs),
    );
    ensure(
        matches!(bad_fn_eff, Err(OlangError::PatternCheck { .. })),
        "`effect p, k` pattern inside `function` cases must be rejected",
    )
}
