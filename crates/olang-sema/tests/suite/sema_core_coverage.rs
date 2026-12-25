// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Core type-system, arena, unification, pattern-matrix, GADT, row, and OCaml 5.3-5.5 coverage tests for `olang-sema`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;
use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_sema::{
    SemaConfig, check_implementation,
    types::{
        AtomicFieldFlag, CtorPayload, DynamicSlot, Expansiveness, GadtFlag, ModuleCoercion,
        ObjMethodEntry, ObjRowId, ObjRowState, Polarity, PolyRowId, PolyRowState, PolyTagSpec,
        PrimTy, SemTypeKind, SigId, SigOrderedItem, SkolemOrigin, Ty, TypeArena, TypeDeclInfo,
        TypeId, TypeScheme, TypeVarState, UnboxedFlag, WeakFlag, builtin_stamps,
    },
    unify::{UnifyMode, UnifySite, constructor_param_variance, is_unifiable_speculative, unify},
};
use olang_syntax::ast::{
    ClosedFlag, InjectivityFlag, PolyVariantKind, PresenceFlag, PrivateFlag, Variance,
};
use olang_types::compiler::{LabelIdent, StampId, TypeLevel, TypeVarId};

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` predicate.
/// * `msg` - Diagnostic failure message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "sema_core_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Clones any [`Clone`] value without triggering `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Value to clone.
///
/// # Returns
/// Cloned value.
fn clone_val<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Exercises `Clone`, `Debug`, and `PartialEq` (`==` and `!=`) on a pair of distinct values.
///
/// # Arguments
/// * `a` - First value.
/// * `b` - Second value distinct from `a`.
/// * `label` - Assertion label.
///
/// # Errors
/// Returns [`OlangError`] on trait invariant failure.
fn check_traits<T: Clone + Debug + PartialEq + Eq>(a: &T, b: &T, label: &str) -> OlangResult<()> {
    let ac = clone_val(a);
    check(
        *a == ac && a != b && !format!("{a:?}{b:?}").is_empty(),
        label,
    )
}

/// Type-checks `src` as a `.ml` implementation unit and asserts clean success with zero warnings.
///
/// # Arguments
/// * `src` - OCaml 5.5.2 implementation source.
///
/// # Errors
/// Returns [`OlangError`] on semantic errors or unexpected warnings.
fn ok_ml(src: &str) -> OlangResult<()> {
    let typed = check_implementation(Path::new("t.ml"), src, &SemaConfig::default(), None)?;
    check(
        typed.warnings.is_empty(),
        &format!("unexpected warning in: {src}"),
    )
}

/// Type-checks `src` and asserts that at least one warning containing `substr` is emitted.
///
/// # Arguments
/// * `src` - OCaml 5.5.2 implementation source.
/// * `substr` - Expected warning substring.
///
/// # Errors
/// Returns [`OlangError`] on semantic errors or missing warning.
fn warn_ml(src: &str, substr: &str) -> OlangResult<()> {
    let typed = check_implementation(Path::new("w.ml"), src, &SemaConfig::default(), None)?;
    check(
        typed
            .warnings
            .iter()
            .any(|w| w.format_line().contains(substr)),
        &format!("expected warning '{substr}' in: {src}"),
    )
}

/// Type-checks `src` and asserts that it fails with an error whose diagnostic contains `substr`.
///
/// # Arguments
/// * `src` - Ill-typed OCaml 5.5.2 source.
/// * `substr` - Substring expected in the formatted error.
///
/// # Errors
/// Returns [`OlangError`] if `src` unexpectedly succeeds or misses `substr`.
fn err_ml(src: &str, substr: &str) -> OlangResult<()> {
    let Err(err) = check_implementation(Path::new("e.ml"), src, &SemaConfig::default(), None)
    else {
        return check(false, &format!("expected error '{substr}' in: {src}"));
    };
    let rendered = err
        .format_compiler_diagnostic()
        .unwrap_or_else(|| err.to_string());
    check(
        rendered.contains(substr),
        &format!("expected '{substr}', got '{rendered}'"),
    )
}

/// Exercises `types.rs` handles, enums, `Polarity`, `PrimTy`, out-of-bounds guards, and rollback trails.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn type_arena_primitives_rollbacks_and_bounds_covered() -> OlangResult<()> {
    check_traits(&TypeId::new(0), &TypeId::new(1), "TypeId")?;
    check_traits(&PolyRowId::new(0), &PolyRowId::new(1), "PolyRowId")?;
    check_traits(&ObjRowId::new(0), &ObjRowId::new(1), "ObjRowId")?;
    check_traits(&SigId::new(0), &SigId::new(1), "SigId")?;
    check(
        TypeId::new(2).raw() == 2
            && PolyRowId::new(3).raw() == 3
            && ObjRowId::new(4).raw() == 4
            && SigId::new(5).raw() == 5,
        "raw accessors",
    )?;
    check_traits(
        &Expansiveness::NonExpansive,
        &Expansiveness::Expansive,
        "Expansiveness",
    )?;
    check_traits(
        &WeakFlag::Generalizable,
        &WeakFlag::WeakMonomorphic,
        "WeakFlag",
    )?;
    check_traits(
        &SkolemOrigin::LocallyAbstract,
        &SkolemOrigin::Existential,
        "SkolemOrigin",
    )?;
    check_traits(
        &SkolemOrigin::PolyCheck,
        &SkolemOrigin::Existential,
        "SkolemOrigin2",
    )?;
    check_traits(
        &GadtFlag::StandardAdt,
        &GadtFlag::GeneralizedGadt,
        "GadtFlag",
    )?;
    check_traits(&UnboxedFlag::Boxed, &UnboxedFlag::Unboxed, "UnboxedFlag")?;
    check_traits(
        &AtomicFieldFlag::Standard,
        &AtomicFieldFlag::Atomic,
        "AtomicFieldFlag",
    )?;
    check_traits(
        &DynamicSlot::Value(String::from("x")),
        &DynamicSlot::Exception(String::from("E")),
        "DynamicSlot",
    )?;
    check_traits(
        &DynamicSlot::Module(String::from("M")),
        &DynamicSlot::Class(String::from("c")),
        "DynamicSlot2",
    )?;
    check_traits(
        &ModuleCoercion {
            exported_to_source_slots: vec![0],
            sub_coercions: BTreeMap::new(),
        },
        &ModuleCoercion {
            exported_to_source_slots: vec![1],
            sub_coercions: BTreeMap::new(),
        },
        "ModuleCoercion",
    )?;

    for p in [
        PrimTy::Int,
        PrimTy::Int32,
        PrimTy::Int64,
        PrimTy::Nativeint,
        PrimTy::Float,
        PrimTy::Bool,
        PrimTy::Char,
        PrimTy::String,
        PrimTy::Bytes,
        PrimTy::Unit,
        PrimTy::Exn,
    ] {
        check(
            !p.as_str().is_empty() && p.builtin_stamp().raw() < 100,
            "PrimTy",
        )?;
    }
    check(
        Polarity::Covariant.flip() == Polarity::Contravariant
            && Polarity::Contravariant.flip() == Polarity::Covariant
            && Polarity::Invariant.flip() == Polarity::Invariant
            && Polarity::Covariant.join(Polarity::Covariant) == Polarity::Covariant
            && Polarity::Contravariant.join(Polarity::Contravariant) == Polarity::Contravariant
            && Polarity::Covariant.join(Polarity::Contravariant) == Polarity::Invariant,
        "Polarity algebra",
    )?;

    check_arena_oob_and_formatting()
}

/// Exercises `TypeArena` out-of-bounds checks, cyclic row formatting, and alpha variable naming (`'a`..`'aa`).
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn check_arena_oob_and_formatting() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let snap = arena.snapshot();
    check(!format!("{snap:?}").is_empty(), "SnapshotId debug")?;
    check(arena.get(TypeId::new(9999)).is_err(), "TypeId oob")?;
    check(arena.var_state(TypeVarId::new(9999)).is_err(), "Var oob")?;
    check(
        arena
            .set_var_state(
                TypeVarId::new(9999),
                TypeVarState::Unbound {
                    level: TypeLevel::ROOT,
                    weak: WeakFlag::Generalizable,
                },
            )
            .is_err(),
        "set_var_state oob",
    )?;
    check(
        arena.repr_poly_row(PolyRowId::new(9999)).is_err()
            && arena
                .set_poly_row(
                    PolyRowId::new(9999),
                    PolyRowState {
                        kind: PolyVariantKind::Open,
                        tags: BTreeMap::new(),
                        gt_tags: BTreeSet::new(),
                        row_tail: None,
                        link: None,
                        level: TypeLevel::ROOT,
                    },
                )
                .is_err(),
        "PolyRowId oob",
    )?;
    check(
        arena.repr_obj_row(ObjRowId::new(9999)).is_err()
            && arena
                .set_obj_row(
                    ObjRowId::new(9999),
                    ObjRowState {
                        methods: BTreeMap::new(),
                        open_flag: ClosedFlag::Closed,
                        row_tail: None,
                        link: None,
                        level: TypeLevel::ROOT,
                    },
                )
                .is_err(),
        "ObjRowId oob",
    )?;
    check(
        arena.get_sig(SigId::new(9999)).is_err()
            && arena
                .replace_sig(
                    SigId::new(9999),
                    olang_sema::types::SemSig::Structure(Box::default()),
                )
                .is_err(),
        "SigId oob",
    )?;

    // 28 unbound variables + weak variable to cover `'a`..`'z`, `'aa`, and `'_a`!
    let mut tup_elems = Vec::new();
    for i in 0..28_u32 {
        let (v, ty) = arena.fresh_var(TypeLevel::ROOT);
        if i == 0 {
            arena.set_var_state(
                v,
                TypeVarState::Unbound {
                    level: TypeLevel::ROOT,
                    weak: WeakFlag::WeakMonomorphic,
                },
            )?;
        }
        let lbl = if i == 1 {
            Some(LabelIdent::new("lbl")?)
        } else {
            None
        };
        tup_elems.push((lbl, ty));
    }
    let big_tup = arena.alloc(Ty::Tuple(tup_elems));
    let formatted = arena.format_type(big_tup);
    check(
        formatted.contains("'_weak1") && formatted.contains("lbl:") && formatted.contains("'b1"),
        "alpha var names and labeled tuple format",
    )?;
    check_cyclic_row_and_type_formats(&mut arena)
}

/// Exercises cyclic polymorphic-variant/object row formatting, `expand_manifest`, and variance helpers.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn check_cyclic_row_and_type_formats(arena: &mut TypeArena) -> OlangResult<()> {
    let (pr_id, pr_ty) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Closed,
        tags: BTreeMap::new(),
        gt_tags: BTreeSet::from([String::from("Node")]),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let mut ptags = BTreeMap::new();
    ptags.insert(String::from("Node"), PolyTagSpec::Single(pr_ty));
    ptags.insert(
        String::from("Conj"),
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Present,
            payloads: vec![arena.alloc(Ty::Prim(PrimTy::Int))],
        },
    );
    arena.set_poly_row(
        pr_id,
        PolyRowState {
            kind: PolyVariantKind::Closed,
            tags: ptags,
            gt_tags: BTreeSet::from([String::from("Node")]),
            row_tail: None,
            link: None,
            level: TypeLevel::ROOT,
        },
    )?;

    let (or_id, or_ty) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::new(),
        open_flag: ClosedFlag::Closed,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let empty_obj_s = arena.format_type(or_ty);
    let mut omethods = BTreeMap::new();
    omethods.insert(
        String::from("self_m"),
        ObjMethodEntry {
            ty: or_ty,
            visibility: PrivateFlag::Public,
        },
    );
    arena.set_obj_row(
        or_id,
        ObjRowState {
            methods: omethods,
            open_flag: ClosedFlag::Open,
            row_tail: None,
            link: None,
            level: TypeLevel::ROOT,
        },
    )?;

    let p_str = arena.format_type(pr_ty);
    let o_str = arena.format_type(or_ty);
    check(
        empty_obj_s == "< >" && p_str.contains("'cycle") && o_str.contains(".."),
        "cyclic poly/obj row formatting",
    )?;
    check_manifest_and_direct_unify_helpers(arena)
}

/// Exercises `expand_manifest`, `constructor_param_variance`, and direct `unify` helpers.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn check_manifest_and_direct_unify_helpers(arena: &mut TypeArena) -> OlangResult<()> {
    check(
        arena.expand_manifest(StampId::new(8888), &[])?.is_none(),
        "missing decl expand_manifest",
    )?;
    let abs_st = arena.fresh_stamp();
    let (pv, pty) = arena.fresh_var(TypeLevel::ROOT);
    arena.register_type_decl(TypeDeclInfo {
        stamp: abs_st,
        display_name: String::from("pair_alias"),
        param_vars: vec![pv],
        variances: vec![Variance::Contravariant],
        injectivities: vec![InjectivityFlag::NonInjective],
        manifest: Some(pty),
        kind: SemTypeKind::Alias(pty),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    check(
        arena.expand_manifest(abs_st, &[])?.is_none()
            && constructor_param_variance(arena, abs_st, 0) == Variance::Contravariant
            && constructor_param_variance(arena, builtin_stamps::OPTION, 0) == Variance::Covariant
            && constructor_param_variance(arena, builtin_stamps::REF, 0) == Variance::Invariant,
        "expand_manifest arity mismatch and constructor_param_variance",
    )?;

    let dummy_site = UnifySite {
        file: std::path::PathBuf::from("u.ml"),
        line: 1,
        column: 1,
    };
    let t_int = arena.alloc(Ty::Prim(PrimTy::Int));
    let t_str = arena.alloc(Ty::Prim(PrimTy::String));
    let _ = (
        CtorPayload::Nullary,
        SigOrderedItem::Value(String::from("v")),
        TypeScheme::mono(t_int),
    );
    check(
        !is_unifiable_speculative(arena, t_int, t_str, UnifyMode::Standard)
            && unify(arena, t_int, t_str, UnifyMode::Standard, &dummy_site).is_err(),
        "direct unify helpers",
    )
}

/// Exercises core expressions, literals, operators, loops, arrays, records, and surface types.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn core_expressions_types_and_declarations_typecheck() -> OlangResult<()> {
    ok_ml(
        r#"
        type abstract_t
        type 'a id_alias = 'a
        type +'a cov_box = Cov of 'a [@@unboxed]
        type -'a contra_fn = Contra of ('a -> unit)
        type !'a inj_t = Inj of 'a
        type ('a, 'b) pair_rec = {
          fst_f : 'a;
          mutable snd_f : 'b;
          mutable atom_f : int [@atomic];
          poly_f : 'x. 'x -> 'x;
        }
        type unboxed_rec = { inner_v : float } [@@unboxed]
        type open_ext = ..
        type open_ext += ExtA | ExtB of int * string
        type ext_tok_a = external "tok_a"
        type ext_tok_b = external "tok_b"
        type priv_alias = private int
        type 'a constrained_t = 'a list constraint 'a = int
        exception MyExn of int
        exception MyExnAlias = MyExn
        external c_id : int -> int = "caml_id"

        let literals_and_loops () =
          let _a = (42, 10l, 20L, 30n, 3.5, -2.5, -4l, 'z', "hi", {|raw|}, true, ()) in
          let arr = [| 1; 2; 3 |] in
          let iarr : int iarray = [| 4; 5 |] in
          let iarr2 = [|: 6; 7 :|] in
          arr.(0) <- iarr.(1) + iarr2.(0);
          let ch = "abc".[1] in
          let _ = ch in
          let r = { fst_f = 1; snd_f = "ok"; atom_f = 0; poly_f = (fun x -> x) } in
          r.snd_f <- "updated";
          let loc = [%atomic.loc r.atom_f] in
          let _old = Atomic.Loc.fetch_and_add loc 1 in
          let r2 = { r with fst_f = 99 } in
          let fst_f = 7 in
          let _r3 = { r2 with fst_f } in
          let i = ref 0 in
          while !i < 3 do incr i done;
          for k = 0 to 2 do i := !i + k done;
          for _ = 2 downto 0 do decr i done;
          if !i > 0 then () ;
          assert (!i >= -10);
          let diverge () : int = assert false in
          let _ = diverge in
          let lz = lazy (1 + 2) in
          match lz with lazy v -> (v : int)
        "#,
    )?;

    ok_ml(
        r"
        let ( let* ) o f = match o with None -> None | Some x -> f x
        let ( and+ ) a b = match a, b with Some x, Some y -> Some (x, y) | _ -> None

        let monadic_demo =
          let* x = Some 10 and+ y = Some 32 in
          Some (x + y)

        let labeled_and_optional ~a ?(b = 10) ?c x =
          let c_val = match c with None -> 0 | Some n -> n in
          a + b + c_val + x

        let call_variants () =
          let p1 = labeled_and_optional 5 ~a:1 in
          let p2 = labeled_and_optional ~b:2 ~c:3 ~a:4 5 in
          let p3 = labeled_and_optional ?c:(Some 9) ~a:1 2 in
          let partial = labeled_and_optional ~a:1 in
          p1 + p2 + p3 + partial 7

        let rec ones = 1 :: ones
        let relaxed_cov = (fun x -> x) []
        let poly_rec_demo =
          let rec length_nested : 'a. 'a list -> int = function
            | [] -> 0
            | _ :: tl -> 1 + length_nested [tl]
          in
          length_nested [1; 2]
        ",
    )
}

/// Exercises OCaml 5.3 effect arms, 5.4 labeled/open tuples, and 5.5 higher-rank params & `let <item>`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn ocaml_53_54_55_features_and_poly_rows_covered() -> OlangResult<()> {
    ok_ml(
        r#"
        type _ Effect.t += Ping : int Effect.t

        let handle_53 () =
          match Effect.perform Ping + 1 with
          | v -> v
          | exception Not_found -> -1
          | effect Ping, k -> Effect.Deep.continue k 41

        let labeled_tuples_54 () =
          let t = (~x:10, ~y:"hi", 99) in
          let (~y, ~x, z) = t in
          let (~x:x2, ..) = t in
          (x + x2 + z, y)

        let higher_rank_55 (f : 'a. 'a -> 'a) = (f 1, f "two")
        let id_poly : 'a. 'a -> 'a = fun x -> x
        let use_55 () =
          let a = higher_rank_55 (fun z -> z) in
          let b = higher_rank_55 id_poly in
          (a, b)

        let local_items_55 () =
          let type local_t = Tag of int in
          let module LM = struct let v = 10 end in
          let module type LMT = sig val v : int end in
          let class lc = object method m = LM.v end in
          let class type lct = object method m : int end in
          let exception LocalExn of int in
          let open LM in
          let o : lct = (new lc :> lct) in
          try raise (LocalExn (v + o#m)) with LocalExn n -> match Tag n with Tag k -> k
        "#,
    )?;

    ok_ml(
        r"
        type 'a equirec_list = [ `Nil | `Cons of 'a * 'b ] as 'b
        type base_pv = [ `A | `B of int ]
        type ext_pv = [ base_pv | `C ]

        let dispatch_pv (x : ext_pv) =
          match x with
          | #base_pv as b -> (match b with `A -> 0 | `B n -> n)
          | `C -> 99

        let conj_pv (x : [< `Empty of & int | `Only of int & int ]) =
          match x with
          | `Empty -> 0
          | `Only n -> n
        ",
    )
}

/// Exercises Maranget exhaustiveness witnesses and redundancy warnings across all pattern shapes.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn maranget_exhaustiveness_and_redundancy_warnings_covered() -> OlangResult<()> {
    for (src, expected_warn) in [
        ("let f = function true -> 1", "false"),
        ("let f (x : int option) = match x with Some n -> n", "None"),
        ("let f (xs : int list) = match xs with [] -> 0", "_ :: _"),
        ("let f (xs : int list) = match xs with _ :: _ -> 1", "[]"),
        ("let f = function 0 -> 'a' | 1 -> 'b'", "not exhaustive"),
        ("let f = function \"a\" -> 1", "not exhaustive"),
        ("let f = function 'a' -> 1", "not exhaustive"),
        ("let f = function 1.0 -> 1", "not exhaustive"),
        ("let f = function [| 1 |] -> 1", "not exhaustive"),
        (
            "let f (v : [ `A | `B of int ]) = match v with `A -> 0",
            "`B",
        ),
        ("let f = function `A -> 0", "not exhaustive"),
        ("let f = function x when x > 0 -> 1", "not exhaustive"),
        ("let f = function (true | false) -> 1 | true -> 2", "unused"),
        ("let f () = match () with () -> 1 | () -> 2", "unused"),
    ] {
        warn_ml(src, expected_warn)?;
    }

    // GADT + OCaml 5.5 external nominal inequality refutation!
    ok_ml(
        r#"
        type (_, _) eq = Refl : ('a, 'a) eq
        type tok1 = external "one"
        type tok2 = external "two"
        type witness = Hold of (tok1, tok2) eq

        let refute_ext (w : witness) : int =
          match w with
          | Hold _ -> .

        let refute_explicit (x : (int, string) eq) : int =
          match x with
          | Refl -> .
        "#,
    )
}

/// Exercises negative semantic error paths across unification, patterns, rows, GADTs, and OCaml 5.5.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn negative_core_semantic_diagnostics_covered() -> OlangResult<()> {
    for (src, expected_err) in [
        ("let x = unknown_ident", "unbound value"),
        ("type t = unknown_type", "unbound type"),
        ("let x = UnknownCtor", "unbound constructor"),
        ("let f r = r.unknown_field", "unbound"),
        ("let rec bad = bad", "unsafe recursive"),
        ("let f x = x x", "occurs check"),
        (
            "type r = { x : int [@atomic] }",
            "[@atomic] attribute requires a mutable",
        ),
        (
            "type r = { mutable x : int }\nlet f (v : r) = [%atomic.loc v.x]",
            "requires a record field marked [@atomic]",
        ),
        (
            "type r = { x : int }\nlet f (v : r) = v.x <- 1",
            "not mutable",
        ),
        ("type t = A\ntype t += B", "open extensible type"),
        (
            "let f = function (Some x | None) -> 0",
            "exact same variables",
        ),
        (
            "let f (t : int * string) = let (~x, ..) = t in x",
            "does not match expected tuple labels",
        ),
        (
            "let f (t : x:int * y:int) = let (~x) = t in x",
            "omits tuple components",
        ),
        (
            "let f x = let (~a, ..) = x in a",
            "statically known tuple type",
        ),
        (
            "let f = function (module M) -> 0",
            "requires a package signature",
        ),
        (
            "type t = A\nlet f = function #t -> 0",
            "polymorphic variant",
        ),
        ("type t = A of int\nlet x = A", "arity mismatch"),
        (
            "type t = A of int\nlet f = function A -> 0",
            "arity mismatch",
        ),
        (
            "type t = R of { a : int }\nlet x = R 42",
            "inline record constructor requires",
        ),
        (
            "type t = R of { a : int }\nlet f = function R { b } -> b",
            "unknown inline record field",
        ),
        (
            "let f ~req x = req + x\nlet y = f 1 2",
            "expected labeled argument ~req",
        ),
        (
            "let f (g : 'a. 'a -> 'a) = g 1\nlet y = f (fun (x : int) -> x + 1)",
            "not compatible",
        ),
        (
            "let escape () = let type local = L in L",
            "escape its scope",
        ),
        (
            "let bad_refute (x : int) = match x with _ -> .",
            "refutation clause",
        ),
        (
            "type t = A | B\nlet bad_refute = function A -> 1 | _ -> .",
            "cannot discharge inhabitable",
        ),
        (
            "type t = A\nlet bad_refute = function A -> .",
            "is inhabitable",
        ),
        (
            "type t = A | B\nlet bad_tup (p : t * t) = match p with A, A -> 1 | _, _ -> .",
            "cannot discharge inhabitable tuple",
        ),
    ] {
        err_ml(src, expected_err)?;
    }
    Ok(())
}
