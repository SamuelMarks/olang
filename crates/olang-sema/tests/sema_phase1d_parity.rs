// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Phase 1D semantic parity integration tests (`olang-sema`).
//!
//! SPEC: specs/02-language-spec.md#type-inference-and-checking
//! SPEC: specs/02-language-spec.md#pattern-matching-exhaustiveness
//! SPEC: specs/03-architecture.md#separate-compilation-and-cmi

use std::path::{Path, PathBuf};

use olang_error::{
    OlangError, OlangResult,
    warnings::{OcamlWarningNumber, WarningFilterSet},
};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::{
    BinarySemSigGraph, CompiledInterface, CompiledTypedArtifact, OCMI_V2_MAGIC, OCMT_V2_MAGIC,
    PersistentSigLoader, SemaConfig, check_implementation, check_interface,
    cmi::{CmiVisibility, RawCmiEnvelope},
    emit_verified_cmi, load_ocmi_module_on_demand,
    resolve::{LexicalEnv, bootstrap_prelude},
    types::{SemFunctorParam, SemSig, TypeArena},
};

/// Asserts `cond`, returning [`OlangError::PatternCheck`] with `msg` on failure.
///
/// # Arguments
/// * `cond` - Boolean assertion condition.
/// * `msg` - Diagnostic explanation on failure.
///
/// # Errors
/// Returns [`OlangError::PatternCheck`] when `cond` is `false`.
fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::PatternCheck {
            file: PathBuf::from("sema_phase1d_parity.ml"),
            line: 1,
            column: 1,
            reason: msg.to_owned(),
        })
    }
}

/// Builds a [`SemaConfig`] with `-w <spec>` applied onto default warning filters.
///
/// # Arguments
/// * `spec` - OCaml `-w` selector string (`"+A-70"`, `"+7+13"`).
///
/// # Returns
/// Configured [`SemaConfig`].
///
/// # Errors
/// Returns [`OlangError`] if `spec` is invalid.
fn config_with_warnings(spec: &str) -> OlangResult<SemaConfig> {
    let mut filters = WarningFilterSet::default();
    filters.apply_warning_spec(spec)?;
    Ok(SemaConfig {
        warning_filters: filters,
        ..SemaConfig::default()
    })
}

/// Verifies correlated multi-column GADT exhaustiveness, equation pruning, and `.` refutation clauses.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn correlated_gadt_columns_and_refutations() -> OlangResult<()> {
    let correlated = check_implementation(
        Path::new("gadt_corr.ml"),
        r"
        type (_, _) eq = Refl : ('a, 'a) eq
        type _ ty = Int : int ty | Bool : bool ty
        let check : type a b. (a, b) eq * a ty * b ty -> int = function
          | (Refl, Int, Int) -> 1
          | (Refl, Bool, Bool) -> 2
        let check_rev : type a b. a ty * b ty * (a, b) eq -> int = function
          | (Int, Int, Refl) -> 1
          | (Bool, Bool, Refl) -> 2
        let refute_opt (x : string ty option) =
          match x with
          | None -> 0
          | Some _ -> .
        let refute_nested (x : int ty option) =
          match x with
          | Some Int -> 1
          | None -> 2
          | Some Bool -> .
        let refute_pair (a : int ty) (b : int ty) =
          match (a, b) with
          | (Int, Int) -> 1
          | (Int, Bool) -> .
        type _ holder = Hold : { proof : ('a, int) eq } -> 'a holder
        let refute_inline (h : string holder) =
          match h with
          | Hold { proof = _ } -> .
        ",
        &SemaConfig::default(),
        None,
    )?;
    ensure(
        correlated.warnings.is_empty(),
        "expected zero warnings on exhaustive correlated GADT matches and valid refutations",
    )?;

    let invalid_refute = check_implementation(
        Path::new("bad_refute.ml"),
        r"
        type _ ty = Int : int ty | Bool : bool ty
        let bad (x : int ty option) =
          match x with
          | None -> 0
          | Some _ -> .
        ",
        &SemaConfig::default(),
        None,
    );
    ensure(
        matches!(invalid_refute, Err(OlangError::PatternCheck { .. })),
        "expected reachable refutation '.' to fail with PatternCheck",
    )
}

/// Verifies integer literal normalization and character/integer interval splitting.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn numeric_normalization_and_interval_splitting() -> OlangResult<()> {
    let normalized = check_implementation(
        Path::new("int_norm.ml"),
        r"
        let f = function
          | 42 -> 1
          | 0x2a -> 2
          | 0X2A -> 3
          | 0o52 -> 4
          | 0b101010 -> 5
          | 42_ -> 6
          | _ -> 7
        let f32 = function 0xffffffffl -> 1 | -1l -> 2 | _ -> 3
        let f64 = function 0xffffffff_ffffffffL -> 1 | -1L -> 2 | _ -> 3
        let fnat = function 42n -> 1 | 0x2an -> 2 | _ -> 3
        ",
        &SemaConfig::default(),
        None,
    )?;
    let norm_w11 = normalized
        .warnings
        .iter()
        .filter(|w| w.warning_number() == Some(OcamlWarningNumber::REDUNDANT_CASE))
        .count();
    ensure(
        norm_w11 == 8,
        "all equivalent decimal/hex/octal/binary/unsigned-wrap literals must be redundant",
    )?;

    let char_full = check_implementation(
        Path::new("char_ex.ml"),
        r"
        let classify = function
          | 'a'..'z' -> 1
          | '\000'..'`' -> 2
          | '{'..'\255' -> 3
        ",
        &SemaConfig::default(),
        None,
    )?;
    ensure(
        char_full.warnings.is_empty(),
        "full 0..255 char interval partition must be exhaustive",
    )?;

    let char_partial = check_implementation(
        Path::new("char_part.ml"),
        r"
        let partial = function
          | '0'..'9' -> 1
        ",
        &SemaConfig::default(),
        None,
    )?;
    ensure(
        char_partial.warnings.iter().any(|w| {
            w.warning_number() == Some(OcamlWarningNumber::PARTIAL_MATCH)
                && w.message.contains("'a'")
        }),
        "partial char match must synthesize uncovered character witness 'a'",
    )?;

    let int_intervals = check_implementation(
        Path::new("int_iv.ml"),
        r"
        let split_test = function
          | 0..5 -> 1
          | 3..8 -> 2
          | 0x05 -> 3
          | _ -> 4
        ",
        &SemaConfig::default(),
        None,
    )?;
    let w11_count = int_intervals
        .warnings
        .iter()
        .filter(|w| w.warning_number() == Some(OcamlWarningNumber::REDUNDANT_CASE))
        .count();
    ensure(
        w11_count == 1,
        "3..8 must be useful (6..8 uncovered) while 0x05 is redundant",
    )
}

/// Verifies OCaml 5.4 reordered & open (`..`) labeled-tuple projection, Warning 12, and Warning 52.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn labeled_tuples_and_w12_w52() -> OlangResult<()> {
    let ltup = check_implementation(
        Path::new("ltup.ml"),
        r"
        let reorder (p : x:int * y:int) =
          match p with
          | (~y:2, ~x:1) -> 10
          | (~x:1, ~y:2) -> 20
          | (~y:b, ~x:a) -> a + b
        let open_bool (q : x:int * y:bool) =
          match q with
          | (~y:true, ..) -> 1
          | (~y:false, ..) -> 2
        ",
        &SemaConfig::default(),
        None,
    )?;
    let ltup_w8 = ltup
        .warnings
        .iter()
        .filter(|w| w.warning_number() == Some(OcamlWarningNumber::PARTIAL_MATCH))
        .count();
    let ltup_w11 = ltup
        .warnings
        .iter()
        .filter(|w| w.warning_number() == Some(OcamlWarningNumber::REDUNDANT_CASE))
        .count();
    ensure(
        ltup_w8 == 0 && ltup_w11 == 1,
        "reordered/open labeled tuple exhaustiveness and W11 duplicate detection",
    )?;

    let w12_w52 = check_implementation(
        Path::new("w12_w52.ml"),
        r#"
        let or_sub x =
          match x with
          | 1 | 1 -> 10
          | _ -> 20
        let exn_fragile (e : exn) =
          match e with
          | Invalid_argument "foo" -> 1
          | Failure "bar" -> 2
          | _ -> 3
        "#,
        &SemaConfig::default(),
        None,
    )?;
    ensure(
        w12_w52
            .warnings
            .iter()
            .any(|w| w.warning_number() == Some(OcamlWarningNumber::REDUNDANT_SUBPATTERN)),
        "expected W12 REDUNDANT_SUBPATTERN on '1 | 1'",
    )?;
    let w52_count = w12_w52
        .warnings
        .iter()
        .filter(|w| w.warning_number() == Some(OcamlWarningNumber::FRAGILE_LITERAL_PATTERN))
        .count();
    ensure(
        w52_count == 2,
        "expected W52 FRAGILE_LITERAL_PATTERN on Invalid_argument and Failure string payloads",
    )
}

/// Verifies candidate-set constructor & record disambiguation (qualified, unqualified, multi-field
/// record intersection) and `W40`/`W41`/`W42` disambiguation warnings.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn candidate_set_disambiguation_and_w40_w41_w42() -> OlangResult<()> {
    let cfg = config_with_warnings("+40+41+42")?;
    let typed = check_implementation(
        Path::new("disambig.ml"),
        r#"
        module M = struct
          type r1 = { x : int; y : string }
          type r2 = { x : float; z : bool }
          type v1 = Tag of int | Other1
          type v2 = Tag of string | Other2
        end
        type p1 = { a : int; b : string }
        type p2 = { a : int; c : bool }

        let qual_ctor : M.v1 = M.Tag 42
        let qual_pat (v : M.v1) = match v with M.Tag n -> n | M.Other1 -> 0
        let qual_rec : M.r1 = { M.x = 7; M.y = "ok" }
        let qual_proj (r : M.r1) = r.M.x
        let inter_expr = { a = 10; b = "hi" }
        let inter_pat = match inter_expr with { a; b } -> a + String.length b
        let out_of_scope (r : M.r1) = r.x
        let ambig_no_ctx = { a = 1; c = true }
        "#,
        &cfg,
        None,
    )?;
    ensure(
        typed
            .warnings
            .iter()
            .any(|w| w.warning_number() == Some(OcamlWarningNumber::NAME_OUT_OF_SCOPE)),
        "expected W40 NAME_OUT_OF_SCOPE on r.x without open M",
    )?;
    ensure(
        typed
            .warnings
            .iter()
            .any(|w| w.warning_number() == Some(OcamlWarningNumber::DISAMBIGUATED_NAME)),
        "expected W42 DISAMBIGUATED_NAME on shadowed candidate disambiguation",
    )?;

    let w41 = check_implementation(
        Path::new("w41.ml"),
        r"
        type r1 = { k : int }
        type r2 = { k : int }
        let v = { k = 1 }
        ",
        &cfg,
        None,
    )?;
    ensure(
        w41.warnings
            .iter()
            .any(|w| w.warning_number() == Some(OcamlWarningNumber::AMBIGUOUS_NAME)),
        "expected W41 AMBIGUOUS_NAME when { k = 1 } has no expected type",
    )
}

/// Verifies two-pass `class ... and ...` & `class type ... and ...`, `[+'a, -'b]` class variances,
/// `object ('self)` in `class type`, `!` override enforcement, and unknown-var object coercion.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn mutual_classes_variances_overrides_and_unknown_coercion() -> OlangResult<()> {
    let cfg = config_with_warnings("+7+13+27+36")?;
    let ok = check_implementation(
        Path::new("oop_parity.ml"),
        r"
        class even (n : int) = object (_self)
          method is_even = if n = 0 then true else (new odd (n - 1))#is_odd
        end
        and odd (n : int) = object (_self)
          method is_odd = if n = 0 then false else (new even (n - 1))#is_even
        end

        class type ['a] node_ct = object ('self)
          method value : 'a
          method clone_self : 'self
          method peer : 'a peer_ct
        end
        and ['a] peer_ct = object
          method back : 'a node_ct
        end

        class [+'a, -'b] transformer (seed : 'a) (consume : 'b -> int) = object
          method produce : 'a = seed
          method accept (x : 'b) : int = consume x
        end

        class base_cls = object
          val mutable count = 0
          method bump = count <- count + 1; count
        end
        class child_bang = object
          inherit base_cls as super
          val! mutable count = 10
          method! bump = super#bump + 1
        end
        class child_warn = object (unused_self)
          inherit base_cls as unused_super
          val mutable count = 20
          method bump = count
        end

        let coerce_unknown x = (x :> < bump : int >)#bump
        let _ = coerce_unknown (new child_bang)
        ",
        &cfg,
        None,
    )?;
    for expected in [
        OcamlWarningNumber::METHOD_OVERRIDE,
        OcamlWarningNumber::INSTANCE_VARIABLE_OVERRIDE,
        OcamlWarningNumber::UNUSED_ANCESTOR,
        OcamlWarningNumber::UNUSED_VAR_STRICT,
    ] {
        ensure(
            ok.warnings
                .iter()
                .any(|w| w.warning_number() == Some(expected)),
            &format!("expected OOP warning W{}", expected.code()),
        )?;
    }

    for bad_src in [
        "class [+'a] bad_cov = object method take (x : 'a) = () end",
        "class fresh_bang = object method! nope = 1 end",
        "class fresh_val_bang = object val! x = 1 end",
        "class base = object method a = 1 end\nclass other = object method b = 2 end\nclass bad = object inherit! base end",
        "class b1 = object val x = 1 end\nclass b2 = object inherit b1 val! x = \"bad\" end",
    ] {
        ensure(
            check_implementation(
                Path::new("bad_oop.ml"),
                bad_src,
                &SemaConfig::default(),
                None,
            )
            .is_err(),
            bad_src,
        )?;
    }
    Ok(())
}

/// Verifies semantic warning & alert emission across `W3`, `W5`, `W6`, `W9`, `W10`, `W16`, `W20`,
/// `W21`, `W23`, `W26`, `W27`, `W30`, `W33`, `W35`, `W39`, `W43..W45`, `W48`, `W51`, `W53`, `W54`,
/// `W57`, `W62`, `W65..W67`, `W71`, and `W73`.
///
/// # Errors
/// Returns [`OlangError`] if any expected warning code fails to fire.
#[test]
fn full_warning_and_alert_suite_emission() -> OlangResult<()> {
    let cfg = config_with_warnings("+A-4-70")?;
    let typed = check_implementation(
        Path::new("warn_suite.ml"),
        r#"
        let old_fn x = x + 1 [@@deprecated "use new_fn"]
        let risky_fn x = x [@@alert unsafe "raw handle"]
        let _use_alerts = old_fn (risky_fn 1)

        let add2 x y = x + y
        let lab_fn ~a ~b = a + b
        let unerasable ?(opt = 1) = opt
        let elim_opt x ?(opt = 1) = opt + x
        let take_plain (f : int -> int) = f 10

        type rec3 = { f1 : int; f2 : int }
        type m1 = DupC | OtherM1
        and m2 = DupC | OtherM2

        module ShadowM = struct
          type shadow_r = { f1 : int }
          let add2 = 99
        end
        module UnusedM = struct let k = 1 end
        module UnusedBangM = struct let q = 1 end
        module UnusedFunc (UnusedArg : sig type t end) = struct let v = 1 end
        module GenF () = struct let g = 1 end
        module GenApplied = GenF (struct end)

        type _ gadt_c = GC : int -> 'a gadt_c constraint 'a = int
        type fake_unit = | ()

        let exercise_warnings (r : rec3) =
          add2 1;
          42;
          (raise Not_found; ());
          let _ = lab_fn 3 4 in
          let _ = match r with { f1 } -> f1 in
          let _ = raise Not_found 999 in
          let _ = { r with f1 = r.f1; f2 = r.f2 } in
          let unused_local = 123 in
          let non_rec_fn x = x + 1 in
          let rec not_actually_rec y = non_rec_fn y in
          for unused_idx = 0 to 1 do () done;
          let _ = take_plain (fun n -> elim_opt n) in
          let _ = lab_fn ?a:1 ~b:2 in
          let _ = ((add2 1 2) [@tailcall]) + 1 in
          let _ = (1 [@tailcall]) in
          let _ = ((fun z -> z) [@inline] [@inline]) 1 in
          let _ = match (1, 2) with (x, _) | (_, x) when x > 0 -> x | _ -> 0 in
          let[@tail_mod_cons] unused_tmc x = x in
          let open UnusedM in
          let open! UnusedBangM in
          let shadow_target = 1 in
          let _ = shadow_target in
          let open ShadowM in
          not_actually_rec (unused_tmc 5)
        "#,
        &cfg,
        None,
    )?;

    let expected_codes = [
        OcamlWarningNumber::DEPRECATED,
        OcamlWarningNumber::IGNORED_PARTIAL_APPLICATION,
        OcamlWarningNumber::LABELS_OMITTED,
        OcamlWarningNumber::MISSING_RECORD_FIELD_PATTERN,
        OcamlWarningNumber::NON_UNIT_STATEMENT,
        OcamlWarningNumber::UNERASABLE_OPTIONAL_ARGUMENT,
        OcamlWarningNumber::IGNORED_EXTRA_ARGUMENT,
        OcamlWarningNumber::NONRETURNING_STATEMENT,
        OcamlWarningNumber::USELESS_RECORD_WITH,
        OcamlWarningNumber::UNUSED_VAR,
        OcamlWarningNumber::DUPLICATE_DEFINITIONS,
        OcamlWarningNumber::UNUSED_OPEN,
        OcamlWarningNumber::UNUSED_FOR_INDEX,
        OcamlWarningNumber::UNUSED_REC_FLAG,
        OcamlWarningNumber::NONOPTIONAL_LABEL,
        OcamlWarningNumber::OPEN_SHADOW_LABEL_CONSTRUCTOR,
        OcamlWarningNumber::ELIMINATED_OPTIONAL_ARGUMENTS,
        OcamlWarningNumber::WRONG_TAILCALL_EXPECTATION,
        OcamlWarningNumber::MISPLACED_ATTRIBUTE,
        OcamlWarningNumber::DUPLICATED_ATTRIBUTE,
        OcamlWarningNumber::AMBIGUOUS_VAR_IN_PATTERN_GUARD,
        OcamlWarningNumber::CONSTRAINT_ON_GADT,
        OcamlWarningNumber::REDEFINING_UNIT,
        OcamlWarningNumber::UNUSED_OPEN_BANG,
        OcamlWarningNumber::UNUSED_FUNCTOR_PARAMETER,
        OcamlWarningNumber::UNUSED_TMC_ATTRIBUTE,
        OcamlWarningNumber::GENERATIVE_APPLICATION_EXPECTS_UNIT,
    ];
    for code in expected_codes {
        ensure(
            typed
                .warnings
                .iter()
                .any(|w| w.warning_number() == Some(code)),
            &format!("expected warning W{} ({})", code.code(), code.mnemonic()),
        )?;
    }
    ensure(
        typed.warnings.iter().any(|w| w.message.contains("unsafe")),
        "expected custom [@@alert unsafe] diagnostic",
    )
}

/// Verifies `W32`, `W34`, `W37`, `W38`, `W60`, `W69` on sibling-`.mli`-sealed units & local items,
/// plus `W70` (`missing-mli`) when no sibling `.mli` exists on `FsPort`.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn sealed_unused_declarations_and_w70_missing_mli() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let ml_path = Path::new("/proj/sealed.ml");
    let mli_path = Path::new("/proj/sealed.mli");
    let ml_src = r"
        type hidden_t = UnusedCtor | UsedCtor
        type hidden_rec = { used_f : int; unused_f : int }
        exception UnusedExn
        module UnusedSub = struct let z = 1 end
        let unused_helper x = x + 1
        let exported_val =
          let local_res =
            let module LocalUnusedMod = struct end in
            let exception LocalUnusedExn in
            let type local_t = LocalUnusedCtor in
            1
          in
          let r = { used_f = 10; unused_f = 20 } in
          match UsedCtor with
          | UsedCtor -> r.used_f + local_res
          | _ -> 0
    ";
    fs.write_bytes(ml_path, ml_src.as_bytes())?;
    fs.write_bytes(mli_path, b"val exported_val : int\n")?;

    let cfg = config_with_warnings("+32+34+37+38+60+69+70")?;
    let sealed = check_implementation(ml_path, ml_src, &cfg, Some(&fs))?;
    for code in [
        OcamlWarningNumber::UNUSED_VALUE_DECLARATION,
        OcamlWarningNumber::UNUSED_TYPE_DECLARATION,
        OcamlWarningNumber::UNUSED_CONSTRUCTOR,
        OcamlWarningNumber::UNUSED_EXTENSION,
        OcamlWarningNumber::UNUSED_MODULE,
        OcamlWarningNumber::UNUSED_FIELD,
    ] {
        ensure(
            sealed
                .warnings
                .iter()
                .any(|w| w.warning_number() == Some(code)),
            &format!("expected sealed unused warning W{}", code.code()),
        )?;
    }

    let no_mli_path = Path::new("/proj/orphan.ml");
    fs.write_bytes(no_mli_path, b"let x = 1\n")?;
    let orphan = check_implementation(no_mli_path, "let x = 1\n", &cfg, Some(&fs))?;
    ensure(
        orphan
            .warnings
            .iter()
            .any(|w| w.warning_number() == Some(OcamlWarningNumber::MISSING_MLI)),
        "expected W70 MISSING_MLI when sibling .mli is absent",
    )
}

/// Verifies `OLANGCMI\x02` binary subgraph diamond separate compilation, `> 26` type parameters,
/// typestate transitions (`RawCmiEnvelope -> ... -> HydratedSemSig`), and `PersistentSigLoader`.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn binary_cmi_v2_diamond_hydration_and_persistent_loader() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let inc = PathBuf::from("/inc");
    let hid = PathBuf::from("/hid");

    let base_src = r#"
        (** Base module doc *)
        type ('a01, 'a02, 'a03, 'a04, 'a05, 'a06, 'a07, 'a08, 'a09, 'a10,
              'a11, 'a12, 'a13, 'a14, 'a15, 'a16, 'a17, 'a18, 'a19, 'a20,
              'a21, 'a22, 'a23, 'a24, 'a25, 'a26, 'a27, 'a28) mega = 'a01 * 'a28
        type 'a box = Box of 'a [@@immediate]
        type open_t = ..
        type open_t += private PrivTag of int
        type atom_r = { mutable cell : int [@atomic] }
        class [+'a] holder : 'a -> object method get : 'a end
        external fast_id : int -> int = "caml_fast_id" [@@noalloc]
        val old_v : int [@@deprecated "legacy"]
    "#;
    let base_cfg = SemaConfig {
        emit_ocmi_output: Some(hid.join("base.ocmi")),
        ..SemaConfig::default()
    };
    let base_typed = check_interface(Path::new("/hid/base.mli"), base_src, &base_cfg, Some(&fs))?;
    let _ = emit_verified_cmi(
        &base_typed,
        Path::new("/hid/base.mli"),
        &base_cfg,
        Some(&fs),
    )?;
    let base_bytes = fs.read_bytes(&hid.join("base.ocmi"))?;
    ensure(
        base_bytes.starts_with(OCMI_V2_MAGIC),
        "emit_verified_cmi must produce OLANGCMI\\x02 binary subgraph bytes",
    )?;

    for (stem, src) in [
        ("left", "val mk : int -> int Base.box\n"),
        ("right", "val unbox : int Base.box -> int\n"),
    ] {
        let out = inc.join(format!("{stem}.cmi"));
        let cfg = SemaConfig {
            include_dirs: vec![inc.clone(), hid.clone()],
            emit_ocmi_output: Some(out),
            ..SemaConfig::default()
        };
        let p = inc.join(format!("{stem}.mli"));
        let t = check_interface(&p, src, &cfg, Some(&fs))?;
        let _ = emit_verified_cmi(&t, &p, &cfg, Some(&fs))?;
    }

    let app_cfg = SemaConfig {
        include_dirs: vec![inc.clone()],
        hidden_include_dirs: vec![hid.clone()],
        ..SemaConfig::default()
    };
    let app = check_implementation(
        Path::new("/app/main.ml"),
        "let ans : int = Right.unbox (Left.mk 42)\n",
        &app_cfg,
        Some(&fs),
    )?;
    ensure(
        app.warnings.is_empty(),
        "diamond nominal Base.box stamp equality",
    )?;

    verify_typestate_and_loader(&fs, &inc, &hid, &base_bytes)
}

/// Exercises [`RawCmiEnvelope`] typestate transitions, functor `from_arena_sig`, and [`PersistentSigLoader`].
///
/// # Arguments
/// * `fs` - Populated [`InMemoryFs`].
/// * `inc` - Visible `-I` directory.
/// * `hid` - Hidden `-H` directory.
/// * `base_bytes` - Encoded `base.ocmi` v2 bytes.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
fn verify_typestate_and_loader(
    fs: &InMemoryFs,
    inc: &Path,
    hid: &Path,
    base_bytes: &[u8],
) -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);

    let stage2 = RawCmiEnvelope::new(Path::new("/hid/base.ocmi"), base_bytes).verify_checksum()?;
    ensure(
        stage2.interface().module_name == "Base"
            && stage2.assumptions().is_empty()
            && stage2
                .binary_graph()
                .is_some_and(|g| g.reachable_counts().0 >= 1),
        "ChecksumVerifiedCmi accessors and non-empty binary graph",
    )?;
    let hydrated = stage2
        .verify_assumptions(&mut arena)?
        .hydrate(&mut arena, &mut env)?;
    ensure(hydrated.module_name == "Base", "HydratedSemSig module_name")?;

    let empty_sig = arena.alloc_sig(SemSig::Structure(Box::default()));
    let func_sig = arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Unit,
        result: empty_sig,
    });
    let (fcmi, fgraph) = CompiledInterface::from_arena_sig("FuncUnit", &arena, func_sig)?;
    let fbytes = fcmi.encode_v2_with_assumptions(&fgraph, &[]);
    let _ = BinarySemSigGraph::from_arena_sig("FuncUnit", &arena, func_sig)?.hydrate_into_arena(
        Path::new("func_unit.ocmi"),
        &mut arena,
        &mut env,
    )?;
    let _ = CompiledInterface::decode_bytes(Path::new("func_unit.ocmi"), &fbytes)?;

    let mut loader = PersistentSigLoader::new(&[inc.to_path_buf()], &[hid.to_path_buf()], fs)?;
    ensure(loader.indexed_count() >= 3, "indexed Left, Right, Base")?;
    ensure(
        loader
            .find_artifact("Base", fs)
            .is_some_and(|a| a.visibility == CmiVisibility::Hidden),
        "Base resolved as Hidden artifact",
    )?;
    let mut fresh_arena = TypeArena::new();
    let mut fresh_env = LexicalEnv::new();
    bootstrap_prelude(&mut fresh_arena, &mut fresh_env);
    let left_sig = loader.load_module("Left", fs, &mut fresh_arena, &mut fresh_env)?;
    ensure(left_sig.is_some(), "PersistentSigLoader::load_module(Left)")?;
    let on_demand = load_ocmi_module_on_demand(
        "Right",
        &[inc.to_path_buf(), hid.to_path_buf()],
        fs,
        &mut fresh_arena,
        &mut fresh_env,
    )?;
    ensure(on_demand.is_some(), "load_ocmi_module_on_demand(Right)")
}

/// Verifies `.cmt` / `.ocmt` v2 (`OLANGCMT\x02`) roundtrip serialization and span cursor queries.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn ocmt_v2_typed_artifact_roundtrip_and_cursor_queries() -> OlangResult<()> {
    let src = "(** Adder doc *)\nmodule Inner = struct\n  let add x y = x + y\nend\nlet res = Inner.add 20 22\n";
    let src_path = Path::new("/proj/demo.ml");
    let typed = check_implementation(src_path, src, &SemaConfig::default(), None)?;
    let ocmt = CompiledTypedArtifact::from_typed_module(&typed, src_path);
    let bytes = ocmt.encode_bytes();
    ensure(
        bytes.starts_with(OCMT_V2_MAGIC),
        "OLANGCMT\\x02 magic header",
    )?;

    let decoded = CompiledTypedArtifact::decode_bytes(Path::new("/proj/demo.ocmt"), &bytes)?;
    ensure(decoded == ocmt, "CompiledTypedArtifact lossless roundtrip")?;

    let call_offset = u64::try_from(src.find("20").unwrap_or(0)).unwrap_or(0);
    ensure(
        decoded
            .innermost_expr_type_at(call_offset)
            .is_some_and(|e| e.formatted_ocaml_type == "int"),
        "innermost_expr_type_at('20') == int",
    )?;
    let pat_offset = u64::try_from(src.find("res").unwrap_or(0)).unwrap_or(0);
    ensure(
        decoded
            .innermost_pat_type_at(pat_offset)
            .is_some_and(|p| p.formatted_ocaml_type == "int"),
        "innermost_pat_type_at('res') == int",
    )?;
    let inner_offset = u64::try_from(src.find("x + y").unwrap_or(0)).unwrap_or(0);
    ensure(
        decoded.innermost_scope_at(inner_offset).is_some_and(|sc| {
            let snap = sc.to_snapshot();
            snap.values.contains_key("add")
        }),
        "innermost_scope_at('x + y') contains Inner scope",
    )?;
    ensure(
        decoded.docstrings.iter().any(|d| {
            let ex = d.to_extracted();
            ex.body.contains("Adder doc")
        }),
        "ocmt docstring extraction and to_extracted roundtrip",
    )?;
    ensure(
        decoded
            .symbols
            .iter()
            .any(|s| s.name == "add" && !s.ref_sites.is_empty()),
        "ocmt DEF/REF symbol occurrence tracking",
    )?;
    ensure(
        CompiledTypedArtifact::decode_bytes(Path::new("bad.ocmt"), b"short").is_err()
            && CompiledTypedArtifact::decode_bytes(Path::new("bad.ocmt"), b"WRONGMAGI12345")
                .is_err(),
        "ocmt negative magic/truncation checks",
    )
}
