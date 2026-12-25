// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Deep branch coverage for `TypeArena`, unification, skolem escape, Maranget GADTs, modules, and OOP.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use olang_error::OlangResult;
use olang_sema::{
    checker::SemaDiagnostic,
    gadts::{check_no_scope_escape, is_type_provably_empty},
    types::{
        ObjMethodEntry, ObjRowId, ObjRowState, PolyRowId, PolyRowState, PolyTagSpec, PrimTy,
        SemSig, SemTypeKind, SigId, SkolemOrigin, Ty, TypeArena, TypeDeclInfo, TypeId, TypeScheme,
        TypeVarState, UnboxedFlag, WeakFlag, builtin_stamps,
    },
    unify::{UnifyMode, UnifySite, labels_equal, skolem_occurs_in, unify},
};
use olang_syntax::{
    ast::{ClosedFlag, ParamLabel, PolyVariantKind, PresenceFlag, PrivateFlag},
    source_map::SourceMap,
};
use olang_types::{
    compiler::{LabelIdent, StampId, TypeLevel, UpperIdent},
    modes::DiagnosticKind,
    span::{ByteOffset, SourceSpan},
};

use super::sema_deep_cmi_rows_and_resolve::{check, err_ml, ok_ml, ok_mli, warn_ml};

/// Covers `types.rs`, `unify.rs`, and `gadts.rs` arena/unification/escape/empty-type branches.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on test failure.
#[test]
fn types_unify_and_gadts_deep_arena_branches_covered() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let site = UnifySite {
        file: PathBuf::from("u.ml"),
        line: 1,
        column: 1,
    };
    let t_int = arena.alloc(Ty::Prim(PrimTy::Int));
    let t_bool = arena.alloc(Ty::Prim(PrimTy::Bool));

    // `unbound_info` on linked variable + `rollback` on poly_rows, obj_rows, and skolem overwrite/remove!
    let snap0 = arena.snapshot();
    let (v1, tv1) = arena.fresh_var(TypeLevel::ROOT.next_nested());
    arena.set_var_state(v1, TypeVarState::Link(t_int))?;
    check(
        arena.unbound_info(v1).is_err(),
        "linked var unbound_info err",
    )?;
    let (pr, _) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: BTreeMap::new(),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    arena.set_poly_row(
        pr,
        PolyRowState {
            kind: PolyVariantKind::Exact,
            tags: BTreeMap::new(),
            gt_tags: BTreeSet::new(),
            row_tail: None,
            link: None,
            level: TypeLevel::ROOT,
        },
    )?;
    let (orow, _) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::new(),
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    arena.set_obj_row(
        orow,
        ObjRowState {
            methods: BTreeMap::new(),
            open_flag: ClosedFlag::Closed,
            row_tail: None,
            link: None,
            level: TypeLevel::ROOT,
        },
    )?;
    let (sk, sk_ty) = arena.fresh_skolem("a", 2, SkolemOrigin::LocallyAbstract);
    arena.bind_skolem_equation(sk.id, t_int);
    let snap_mid = arena.snapshot();
    arena.bind_skolem_equation(sk.id, t_bool);
    check(arena.repr(sk_ty)? == t_bool, "skolem eq bound")?;
    arena.rollback_skolems_only(snap_mid);
    check(arena.repr(sk_ty)? == t_int, "skolem eq restored to prev")?;
    arena.rollback(snap0);
    check(
        arena.repr(sk_ty)? == sk_ty && arena.repr(tv1)? == tv1,
        "full rollback",
    )?;

    // Cyclic alias `repr` fuel bound (`fuel == 0`)
    let cyc_st = arena.fresh_stamp();
    let cyc_ty = arena.alloc(Ty::Constr {
        stamp: cyc_st,
        display_name: String::from("cyc"),
        args: Vec::new(),
    });
    arena.register_type_decl(TypeDeclInfo {
        stamp: cyc_st,
        display_name: String::from("cyc"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(cyc_ty),
        kind: SemTypeKind::Alias(cyc_ty),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let _ = arena.repr(cyc_ty)?;

    check_formatting_substitution_and_escape(&mut arena, &site, t_int, t_bool)
}

/// Exercises `format_type`, `substitute_vars`, `unskolemize_locally_abstract`, `skolem_occurs_in`,
/// `check_no_scope_escape`, and `labels_equal` across every `Ty` variant.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `site` - [`UnifySite`].
/// * `t_int` - `int` [`TypeId`].
/// * `t_bool` - `bool` [`TypeId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on test failure.
fn check_formatting_substitution_and_escape(
    arena: &mut TypeArena,
    site: &UnifySite,
    t_int: TypeId,
    t_bool: TypeId,
) -> OlangResult<()> {
    // OOB formatting guards
    let oob_poly_ty = arena.alloc(Ty::PolyVariant(PolyRowId::new(9999)));
    let oob_obj_ty = arena.alloc(Ty::Object(ObjRowId::new(9999)));
    check(
        arena.format_type(TypeId::new(9999)) == "_"
            && arena.format_type(oob_poly_ty) == "[> ]"
            && arena.format_type(oob_obj_ty) == "< .. >",
        "OOB format_type fallbacks",
    )?;

    // Build composite type containing `Skolem(LocallyAbstract)` + `Skolem(Existential)` across ALL `Ty` nodes!
    let (sk_la, ty_la) = arena.fresh_skolem("la", 3, SkolemOrigin::LocallyAbstract);
    let (sk_ex, ty_ex) = arena.fresh_skolem("ex", 3, SkolemOrigin::Existential);
    let (qv, qv_ty) = arena.fresh_var(TypeLevel::new(2));
    let lbl_x = LabelIdent::new("x")?;
    let opt_y = ParamLabel::Optional(LabelIdent::new("y")?);
    let lbl_x_p = ParamLabel::Labeled(lbl_x.clone());
    check(
        labels_equal(&ParamLabel::Nolabel, &ParamLabel::Nolabel)
            && labels_equal(&lbl_x_p, &lbl_x_p)
            && labels_equal(&opt_y, &opt_y)
            && !labels_equal(&ParamLabel::Nolabel, &lbl_x_p)
            && !labels_equal(&lbl_x_p, &opt_y)
            && !labels_equal(&opt_y, &ParamLabel::Nolabel),
        "labels_equal matrix",
    )?;

    let empty_sig = arena.alloc_sig(SemSig::Structure(Box::default()));
    let tup = arena.alloc(Ty::Tuple(vec![(Some(lbl_x), ty_la), (None, qv_ty)]));
    let arr_t = arena.alloc(Ty::Arrow {
        label: opt_y,
        domain: tup,
        codomain: ty_la,
    });
    let mod_st = arena.fresh_stamp();
    let mod_arr = arena.alloc(Ty::ModArrow {
        param_name: Some(UpperIdent::new("M")?),
        param_stamp: mod_st,
        sig_id: empty_sig,
        codomain: arr_t,
    });
    let poly_empty = arena.alloc(Ty::Poly(TypeScheme {
        vars: Vec::new(),
        body: mod_arr,
    }));
    let poly_nonempty = arena.alloc(Ty::Poly(TypeScheme {
        vars: vec![qv],
        body: poly_empty,
    }));
    let pkg_empty = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: empty_sig,
        constraints: Vec::new(),
    });
    let pkg_cs = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: empty_sig,
        constraints: vec![
            (String::from("t"), poly_nonempty),
            (String::from("u"), pkg_empty),
        ],
    });
    let mod_arr_list = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![mod_arr],
    });
    let wrapped_list = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::RESULT,
        display_name: String::from("result"),
        args: vec![mod_arr_list, pkg_cs],
    });
    let fmt_s = arena.format_type(wrapped_list);
    check(
        fmt_s.contains("((module M) ->") && fmt_s.contains("(module S with type t ="),
        "wrapped arrows/tuples/modarrows/packages formatted",
    )?;

    // `unskolemize_locally_abstract` + `substitute_vars` across the entire composite tree!
    let unsk = arena.unskolemize_locally_abstract(wrapped_list, 3, TypeLevel::ROOT)?;
    let mut subst = BTreeMap::from([(qv, t_int)]);
    let _ = arena.substitute_vars(unsk, &subst, &mut BTreeMap::new(), &mut BTreeMap::new())?;
    subst.clear();

    check_skolem_occurs_and_escape_matrix(
        arena,
        site,
        empty_sig,
        wrapped_list,
        sk_la.id,
        (sk_ex.id, ty_ex),
        (t_int, t_bool),
    )
}

/// Exercises `skolem_occurs_in` and `check_no_scope_escape` across every `Ty` node shape.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `site` - [`UnifySite`].
/// * `empty_sig` - Empty [`SigId`].
/// * `wrapped_list` - Composite `Ty::Constr` tree.
/// * `sk_la_id` - Locally abstract [`olang_types::compiler::SkolemId`].
/// * `ex_pair` - `(existential_skolem_id, existential_ty)`.
/// * `prims` - `(t_int, t_bool)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on test failure.
fn check_skolem_occurs_and_escape_matrix(
    arena: &mut TypeArena,
    site: &UnifySite,
    empty_sig: SigId,
    wrapped_list: TypeId,
    sk_la_id: olang_types::compiler::SkolemId,
    ex_pair: (olang_types::compiler::SkolemId, TypeId),
    prims: (TypeId, TypeId),
) -> OlangResult<()> {
    let (sk_ex_id, ty_ex) = ex_pair;
    let (t_int, t_bool) = prims;
    let (_, pv_ex) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: BTreeMap::from([
            (String::from("N"), PolyTagSpec::Nullary),
            (String::from("S"), PolyTagSpec::Single(t_int)),
            (
                String::from("C"),
                PolyTagSpec::Conjunctive {
                    empty_present: PresenceFlag::Absent,
                    payloads: vec![t_bool, ty_ex],
                },
            ),
        ]),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::new(u32::MAX),
    });
    let (_, obj_ex) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::from([(
            String::from("m"),
            ObjMethodEntry {
                ty: ty_ex,
                visibility: PrivateFlag::Public,
            },
        )]),
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: TypeLevel::new(u32::MAX),
    });
    let smap = SourceMap::new(Path::new("esc.ml"), "x");
    let span = SourceSpan::from_ordered(ByteOffset::new(0), 1);
    check(
        skolem_occurs_in(arena, sk_la_id, wrapped_list)?
            && skolem_occurs_in(arena, sk_ex_id, pv_ex)?
            && skolem_occurs_in(arena, sk_ex_id, obj_ex)?
            && !skolem_occurs_in(arena, sk_ex_id, wrapped_list)?,
        "skolem_occurs_in across all Ty arms",
    )?;
    let esc_st = arena.fresh_stamp();
    let esc_candidates = [
        ty_ex,
        pv_ex,
        obj_ex,
        arena.alloc(Ty::Arrow {
            label: ParamLabel::Nolabel,
            domain: ty_ex,
            codomain: t_int,
        }),
        arena.alloc(Ty::Arrow {
            label: ParamLabel::Nolabel,
            domain: t_int,
            codomain: ty_ex,
        }),
        arena.alloc(Ty::ModArrow {
            param_name: None,
            param_stamp: esc_st,
            sig_id: empty_sig,
            codomain: ty_ex,
        }),
        arena.alloc(Ty::Poly(TypeScheme::mono(ty_ex))),
        arena.alloc(Ty::Tuple(vec![(None, t_int), (None, ty_ex)])),
        arena.alloc(Ty::Constr {
            stamp: builtin_stamps::LIST,
            display_name: String::from("list"),
            args: vec![ty_ex],
        }),
        arena.alloc(Ty::Package {
            sig_name: String::from("S"),
            sig_id: empty_sig,
            constraints: vec![(String::from("t"), ty_ex)],
        }),
    ];
    for escaping in esc_candidates {
        check(
            check_no_scope_escape(arena, escaping, 3, &smap, span).is_err(),
            "existential escape rejected",
        )?;
        check(
            check_no_scope_escape(arena, escaping, 5, &smap, span).is_ok(),
            "outer existential allowed at deeper scope",
        )?;
    }

    check_unify_structural_and_empty_types(arena, site, empty_sig, t_int, t_bool)
}

/// Covers remaining `unify_structural`, `occurs_and_adjust_levels`, and `is_type_provably_empty` branches.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `site` - [`UnifySite`].
/// * `empty_sig` - Empty [`SigId`].
/// * `t_int` - `int` [`TypeId`].
/// * `t_bool` - `bool` [`TypeId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on test failure.
fn check_unify_structural_and_empty_types(
    arena: &mut TypeArena,
    site: &UnifySite,
    empty_sig: SigId,
    t_int: TypeId,
    t_bool: TypeId,
) -> OlangResult<()> {
    // Prim <-> Constr(builtin_stamp) in both directions + ModArrow + Package + PolyScheme!
    let c_int = arena.alloc(Ty::Constr {
        stamp: PrimTy::Int.builtin_stamp(),
        display_name: String::from("int"),
        args: Vec::new(),
    });
    unify(arena, c_int, t_int, UnifyMode::Standard, site)?;
    unify(arena, t_int, c_int, UnifyMode::Standard, site)?;

    let ma1 = arena.alloc(Ty::ModArrow {
        param_name: None,
        param_stamp: StampId::new(1),
        sig_id: empty_sig,
        codomain: t_int,
    });
    let ma2 = arena.alloc(Ty::ModArrow {
        param_name: None,
        param_stamp: StampId::new(2),
        sig_id: empty_sig,
        codomain: t_int,
    });
    unify(arena, ma1, ma2, UnifyMode::Standard, site)?;

    let (va, tva) = arena.fresh_var(TypeLevel::ROOT);
    let ps1 = arena.alloc(Ty::Poly(TypeScheme {
        vars: vec![va],
        body: tva,
    }));
    let ps2 = arena.alloc(Ty::Poly(TypeScheme {
        vars: Vec::new(),
        body: t_int,
    }));
    check(
        unify(arena, ps1, ps2, UnifyMode::Standard, site).is_err(),
        "poly quantifier arity mismatch",
    )?;
    let (vb, tvb) = arena.fresh_var(TypeLevel::ROOT);
    let ps3 = arena.alloc(Ty::Poly(TypeScheme {
        vars: vec![vb],
        body: tvb,
    }));
    unify(arena, ps1, ps3, UnifyMode::Standard, site)?;

    let pk1 = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: empty_sig,
        constraints: vec![(String::from("a"), t_int)],
    });
    let pk2 = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: empty_sig,
        constraints: vec![(String::from("b"), t_int)],
    });
    check(
        unify(arena, pk1, pk2, UnifyMode::Standard, site).is_err(),
        "package constraint name mismatch",
    )?;

    // Tuple arity & label mismatch + Arrow label mismatch
    let tup1 = arena.alloc(Ty::Tuple(vec![(None, t_int)]));
    let tup2 = arena.alloc(Ty::Tuple(vec![(None, t_int), (None, t_bool)]));
    let tup_lbl = arena.alloc(Ty::Tuple(vec![(Some(LabelIdent::new("k")?), t_int)]));
    check(
        unify(arena, tup1, tup2, UnifyMode::Standard, site).is_err()
            && unify(arena, tup1, tup_lbl, UnifyMode::Standard, site).is_err(),
        "tuple arity & label mismatch",
    )?;
    let arr_nolbl = arena.alloc(Ty::Arrow {
        label: ParamLabel::Nolabel,
        domain: t_int,
        codomain: t_int,
    });
    let arr_lbl = arena.alloc(Ty::Arrow {
        label: ParamLabel::Labeled(LabelIdent::new("k")?),
        domain: t_int,
        codomain: t_int,
    });
    check(
        unify(arena, arr_nolbl, arr_lbl, UnifyMode::Standard, site).is_err(),
        "arrow label mismatch",
    )?;

    check_weak_propagation_and_empty_depth(arena, site, empty_sig, t_int)
}

/// Exercises `WeakMonomorphic` level clamping and `is_type_provably_empty` depth bounds.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `site` - [`UnifySite`].
/// * `empty_sig` - Empty [`SigId`].
/// * `t_int` - `int` [`TypeId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on test failure.
fn check_weak_propagation_and_empty_depth(
    arena: &mut TypeArena,
    site: &UnifySite,
    empty_sig: SigId,
    t_int: TypeId,
) -> OlangResult<()> {
    let (vw, tvw) = arena.fresh_var(TypeLevel::ROOT);
    arena.set_var_state(
        vw,
        TypeVarState::Unbound {
            level: TypeLevel::ROOT,
            weak: WeakFlag::WeakMonomorphic,
        },
    )?;
    let (_, inner_v) = arena.fresh_var(TypeLevel::new(5));
    let inner_poly = arena.alloc(Ty::Poly(TypeScheme::mono(inner_v)));
    let inner_mod_arr = arena.alloc(Ty::ModArrow {
        param_name: None,
        param_stamp: StampId::new(3),
        sig_id: empty_sig,
        codomain: inner_poly,
    });
    let nested_pkg = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: empty_sig,
        constraints: vec![(String::from("t"), inner_mod_arr)],
    });
    unify(arena, tvw, nested_pkg, UnifyMode::Standard, site)?;

    check(
        !is_type_provably_empty(arena, t_int, 0)? && !is_type_provably_empty(arena, t_int, 4)?,
        "is_type_provably_empty base and depth bound",
    )
}

/// Covers GADT `(type a)` equations, existential `(type e)` binders, multi-column GADT Maranget
/// specialization, OCaml 5.5 higher-rank `(type a b)` arguments, and local item error rollbacks!
///
/// # Errors
/// Returns [`olang_error::OlangError`] on test failure.
#[test]
fn gadts_patterns_and_ocaml55_deep_branches_covered() -> OlangResult<()> {
    ok_ml(
        r"
        type _ term =
          | LitInt : int -> int term
          | LitBool : bool -> bool term
          | Pair : 'a term * 'b term -> ('a * 'b) term

        let rec eval : type a. a term -> a = function
          | LitInt n -> n + 1
          | LitBool b -> not b
          | Pair (x, y) -> (eval x, eval y)

        type dyn = Pack : 'e * ('e -> string) -> dyn

        let show_dyn1 = function
          | Pack (v, f) -> f v

        let show_dyn2 = function
          | Pack (type e) (v, f) -> (f : e -> string) v

        type _ only_int = OnlyInt : int only_int
        let absurd_empty (x : bool only_int) : int =
          match x with
          | exception Not_found -> 0

        type _ shape =
          | STup : (int * int) shape
          | SList : int list shape
          | SArr : int array shape
          | SPv : [ `Tag of int ] shape
          | SOpt : int option shape

        let multi_col_gadt (type a) (s : a shape) (v : a) =
          match s, v with
          | STup, (1, 2) -> 1
          | SList, 1 :: _ -> 2
          | SArr, [| 1 |] -> 3
          | SPv, `Tag 1 -> 4
          | SOpt, Some 1 -> 5
          | _, _ -> 0
        ",
    )?;

    ok_ml(
        r"
        type 'a ia_alias = 'a iarray
        let aliased_ia : int ia_alias = [| 10; 20 |]
        let match_ia (xs : int ia_alias) =
          match xs with
          | [| a; b |] -> a + b
          | _ -> 0

        type ocaml_atom_rec = {
          mutable f1 : int [@ocaml.atomic];
        }
        let use_atom (r : ocaml_atom_rec) = [%atomic.loc r.f1]

        let apply_poly (f : 'a. 'a -> 'a) = (f 1, f true)
        let relay_poly (g : 'a. 'a -> 'a) = apply_poly g
        let explicit_nt () =
          let a = apply_poly (fun (type a) (x : a) -> x) in
          let b = apply_poly (fun (type a b) (x : a) : a -> x) in
          (a, b)

        module IdFunc (X : sig end) = struct end
        let local_abs_and_func_open () =
          let module type AbsLocalMT in
          let open IdFunc in
          42
        ",
    )?;
    check_maranget_and_gadt_diagnostics()
}

/// Exercises Maranget multi-column specialization, inline-record/open patterns, and GADT errors.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on test failure.
fn check_maranget_and_gadt_diagnostics() -> OlangResult<()> {
    ok_ml(
        r"
        type inline_v = Inline of { k : int } | Plain
        let match_inline = function
          | Inline ({ k } as r) -> k + r.k
          | Plain -> 0

        type open_v = ..
        type open_v += OTag of int
        let match_open = function
          | OTag n -> n
          | _ -> 0

        type _ Effect.t += ETag : int -> int Effect.t
        let match_eff_val (e : int Effect.t) =
          match e with
          | ETag n -> n
          | _ -> 0

        let match_open_tup (t : x:int * y:int * z:int) =
          match t with
          | (~x:1, ..) -> 1
          | _ -> 0

        let complete_2col (a : bool) (b : bool) =
          match a, b with
          | (true | false), true -> 1
          | true, false -> 2
          | false, false -> 3

        let char_range = function
          | 'a' .. 'z' -> 1
          | _ -> 0
        ",
    )?;

    for (src, w) in [
        (
            "type rgb = Rgb of int * int * int | Black\nlet f = function Black -> 0",
            "Rgb _",
        ),
        ("let f (p : int * int) = match p with (1, 2) -> 1", "(_, _)"),
        (
            "let f (a : bool) (b : bool) = match a, b with true, true -> 1 | false, true -> 2 | true, false -> 3 | false, false -> 4 | _, _ -> 5",
            "unused",
        ),
        (
            "let f = function 1 -> 'a' | (1 | 2) -> 'b' | _ -> 'c'",
            "this sub-pattern is unused",
        ),
    ] {
        warn_ml(src, w)?;
    }

    for (src, expected_err) in [
        (
            "let apply_poly (f : 'a. 'a -> 'a) = f 1\nlet bad = apply_poly (fun (type a) (x : a) -> x + 1)",
            "not compatible",
        ),
        (
            "let apply_poly (f : 'a. 'a -> 'a) = f 1\nlet bad = apply_poly 42",
            "not compatible",
        ),
        ("let bad = let type t = missing_type in 1", "unbound type"),
        (
            "type bad_gadt = Bad : int -> option",
            "must apply the declared type",
        ),
        (
            "let bad (xs : int list) = match xs with _ -> .",
            "refutation clause",
        ),
        (
            "type r = { a : int }\nlet bad (x : r) = match x with _ -> .",
            "refutation clause",
        ),
        (
            "type t = A\nlet bad (p : t * int) = match p with _ -> .",
            "refutation clause",
        ),
    ] {
        err_ml(src, expected_err)?;
    }
    Ok(())
}

/// Covers remaining `modules.rs`, `classes.rs`, and `checker.rs` branches!
///
/// # Errors
/// Returns [`olang_error::OlangError`] on test failure.
#[test]
fn modules_classes_and_checker_remaining_branches_covered() -> OlangResult<()> {
    let diag_err = SemaDiagnostic {
        file: PathBuf::from("x.ml"),
        line: 2,
        column: 3,
        kind: DiagnosticKind::Error,
        message: String::from("boom"),
    };
    check(
        diag_err.format_line().contains("error: boom"),
        "SemaDiagnostic error format",
    )?;

    // Rich `.mli` items (`external`, `type +=`, `open`, `include`, `module type s`, `[%%ext]`)
    let _ = ok_mli(
        r#"
        external ext_fn : int -> int = "c_ext"
        type open_s = ..
        type open_s += TagS of int
        module Base : sig type u = int val k : u end
        open Base
        module type s_low = sig val z : u end
        include s_low
        module _ : sig end
        "#,
    )?;
    check(ok_mli("[%%custom.sig_ext]").is_err(), "sig_ext rejected")?;

    ok_ml(
        r"
        1 + 2;;
        module _ = struct let v = 1 end
        module type AbsMT
        module type low_mt = sig type t end

        module MOpen = struct
          type r1 = { shared_f : int }
          type r2 = { shared_f : string }
          type opt_alias = int option
        end

        let disambiguate_and_open_pat (a : MOpen.r1) (o : int option) =
          let v1 = a.shared_f in
          let v2 = match o with MOpen.(Some n) -> n | None -> 0 in
          v1 + v2

        module FParam = functor (X : sig type t end) -> struct
          type 'a wrap = (X.t * 'a) list
        end
        module FGenApplied = FParam (struct type t = int end)

        module type WithParameterized = sig
          type 'a box
          type 'a drop_t
        end
        with type 'a box = 'a list
        and type 'a drop_t := 'a option
        ",
    )?;

    // `with module M := Target` + Functor signature subsumption + `module rec` rich AST traversal!
    ok_ml(
        r"
        module TargetSub = struct type st = int end
        module type WithModSubst = sig
          module Sub : sig type st end
          val x : Sub.st
        end with module Sub := TargetSub

        module FImpl (X : sig val a : int val b : int end) : sig val r : int end = struct
          let r = X.a
        end
        module FAscribed : functor (X : sig val a : int val b : int end) -> sig val r : int end = FImpl

        module GImpl () = struct let r = 1 end
        module GAscribed : functor () -> sig val r : int end = GImpl

        module rec R1 : sig
          val f : int -> int
        end = (struct
          let () = ()
          module Inner (X : sig end) = struct let k = R2.g 0 end
          include struct let helper x = R2.g x end
          open struct let z = 1 end
          let f = function
            | 0 -> 0
            | n ->
              let step y = R2.g y in
              let (a, b) = (1, 2) in
              ignore (a + b);
              step (n - 1)
        end : sig val f : int -> int end)
        and R2 : sig
          val g : int -> int
        end = struct
          let g n = (lazy (R1.f n) |> fun _ -> R1.f n)
        end
        ",
    )?;

    check_oop_and_checker_branches()
}

/// Covers remaining OOP inheritance/subtyping and `checker.rs` expression/declaration branches.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on test failure.
fn check_oop_and_checker_branches() -> OlangResult<()> {
    ok_ml(
        r#"
        class virtual ['a] rich_base = object (self : 's)
          val untyped_iv = 10
          val virtual virt_iv : int
          method private priv_m = untyped_iv
          method virtual virt_m : 'a
          method poly_m : 'x. 'x -> 'x = fun z -> z
        end

        class ['a] rich_child (init_a : 'a) = object
          inherit ['a] rich_base
          val virt_iv = 20
          method priv_m = 30
          method virt_m = init_a
        end

        class ['a] alias_child = ['a] rich_child
        class nt_fun_cls = fun (type a) -> fun (x : int) -> object method m = x end

        class type base_ct = object ('s)
          val virtual vx : int
          method private pm : int
          method virtual vm : int
          constraint int = int
        end
        class type derived_ct = object
          inherit base_ct
          val vx : int
          method vm : int
        end
        class type alias_ct = derived_ct

        type sub_obj = < a : int; b : int >
        type sup_obj = < a : int >
        type cyc_node = CNode of (int * cyc_node)
        type -'a contra_box = CBox of ('a -> unit)

        let subtyping_and_misc (bytes_v : bytes) (ba : (int, 'k, 'l) Bigarray.Array1.t) =
          let c = new alias_child "ok" in
          let _ = (c#poly_m 1, c#poly_m true, c#priv_m, c#virt_m) in
          let s_obj : sub_obj = object method a = 1 method b = 2 end in
          let _ : sup_obj = (s_obj : sub_obj :> sup_obj) in
          let _ : sup_obj list = ([s_obj] :> sup_obj list) in
          let _ : sub_obj contra_box = (CBox (fun (_ : sup_obj) -> ()) :> sub_obj contra_box) in
          let _ : sup_obj array = ([| (s_obj :> sup_obj) |] :> sup_obj array) in
          let _ : x:sup_obj * [> `Tag of sup_obj ] =
            ((~x:s_obj, `Tag s_obj) :> x:sup_obj * [> `Tag of sup_obj ])
          in
          let coerced_let :> sup_obj = s_obj in
          let _ = coerced_let in
          bytes_v.[0] <- 'x';
          let _ = ba.{0} in
          ba.{0} <- 99;
          let annotated_fn (x : _) : int = (x + 1) [@attr] in
          let nonrec_demo =
            let type t1 = int in
            annotated_fn 4
          in
          let rec tup_cycle = CNode (1, tup_cycle) in
          let _ = tup_cycle in
          nonrec_demo
        "#,
    )?;
    err_ml("[%%custom.struct_ext]", "custom.struct_ext")?;
    err_ml(
        "let standalone_clone () = {< ghost_iv = 1 >}",
        "inside a class or object body",
    )?;

    ok_ml(
        r"
        type nonrec nr_t = int
        type pv_bounds = [< `A | `B of int & string > `A ]
        module type ST = sig type t val x : t end
        let dep_arrow_ty : (module S : ST) -> S.t =
          fun (module S : ST) -> S.x
        let let_coerce : < a : int; b : int > :> < a : int > =
          object method a = 1 method b = 2 end
        let let_coerce_no_ground :> < a : int > =
          object method a = 1 method b = 2 end
        let let_locally_abs : type a. a -> a = fun x -> x
        let let_fn_annot (x : int) : int = x
        let bad_in_let_rec () =
          let rec r_node = { contents = 1 } in
          !r_node
        ",
    )?;
    check_negative_module_and_oop_errors()
}

/// Exercises remaining negative module, functor, coercion, `iarray`, and `let rec` diagnostics.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on test failure.
fn check_negative_module_and_oop_errors() -> OlangResult<()> {
    for (src, expected_err) in [
        (
            "module F (X : sig end) = struct end\nmodule Bad = struct include F end",
            "cannot 'include' a functor",
        ),
        (
            "module type F = functor () -> sig end\nmodule type Bad = F with type t = int",
            "cannot apply 'with' constraints to a functor",
        ),
        (
            "module M : functor () -> sig end = functor (X : sig end) -> struct end",
            "generativity mismatch",
        ),
        (
            "module M : functor () -> sig end = struct end",
            "structure vs functor",
        ),
        (
            "module M : sig type 'a t end = struct type t = int end",
            "arity mismatch",
        ),
        (
            "module M : sig type t = string end = struct type t = int end",
            "manifest type equation mismatch",
        ),
        (
            "module M : sig module Sub : sig end end = struct end",
            "missing required submodule",
        ),
        (
            "let bad = ((~a:1, 2) :> (b:int * int))",
            "tuple label mismatch in coercion",
        ),
        (
            "let bad = ((object method a = 1 end) :> < a : int; b : int >)",
            "subtype object has no method b",
        ),
        (
            "let bad = ((`B : [ `A | `B ]) :> [ `A ])",
            "does not allow tag(s) `B",
        ),
        (
            "let bad (ia : int iarray) = ia.(0) <- 1",
            "cannot mutate immutable iarray",
        ),
        (
            "type inl = I of { a : int }\nlet bad = I { b = 1 }",
            "unknown inline record field",
        ),
        (
            "let f x = x + 1\nlet rec bad = f bad",
            "unguarded recursive value",
        ),
    ] {
        err_ml(src, expected_err)?;
    }
    Ok(())
}
