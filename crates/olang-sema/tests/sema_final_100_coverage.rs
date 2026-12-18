// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: specs/02-static-semantics.md
//! Final 100% function, line, and branch coverage suite for `olang-sema`.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::{
    SemaAliasDepsMode, SemaConfig, auto_open_pervasive_stdlib, check_implementation,
    check_interface,
    checker::{TypeChecker, peel_arrow_codomain},
    classes::check_subtype,
    cmi::format_sig_body_canonical,
    gadts::{is_type_provably_empty, verify_refutation_clause},
    modules::{
        check_sig_subsumption, check_struct_items, map_mod_arrow_sig_types,
        refine_unpacked_package_sig, remap_reexported_functor_param_types, terminal_mod_name,
    },
    patterns::analyze_match_arms,
    resolve::{LexicalEnv, SymbolTable, bootstrap_prelude},
    types::{
        ClassInfo, CtorInfo, CtorPayload, Expansiveness, GadtFlag, ModuleSigBody, ObjMethodEntry,
        ObjRowId, ObjRowState, PolyRowId, PolyRowState, PolyTagSpec, PrimTy, SemFunctorParam,
        SemSig, SemTypeKind, SigModuleEntry, SigOrderedItem, SkolemOrigin, Ty, TypeArena,
        TypeDeclInfo, TypeId, TypeScheme, TypeVarState, UnboxedFlag, WeakFlag, builtin_stamps,
    },
    unify::{
        UnifyMode, UnifySite, constructor_param_variance, generalize, skolem_occurs_in, unify,
    },
};
use olang_syntax::{
    ast::{
        ClosedFlag, Expr, InjectivityFlag, ModPath, ParamLabel, PolyVariantKind, PresenceFlag,
        PrivateFlag, QualIdent, StructItem, Variance, VirtualFlag,
    },
    parser::parse_implementation_with_source_map,
    source_map::SourceMap,
};
use olang_types::{
    compiler::{LabelIdent, LowerIdent, SkolemId, StampId, TypeLevel, UpperIdent},
    span::{ByteOffset, SourceSpan},
};

/// Non-panicking assertion helper for coverage tests.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "sema_final_100_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Parses and typechecks an OCaml 5.5 implementation snippet.
///
/// # Arguments
/// * `src` - OCaml source text.
///
/// # Errors
/// Propagates lexer, parser, or semantic errors.
fn run_impl(src: &str) -> OlangResult<()> {
    let _ = check_implementation(Path::new("final_cov.ml"), src, &SemaConfig::default(), None)?;
    Ok(())
}

/// Builds a synthetic [`UnifySite`] for direct arena/unifier tests.
///
/// # Returns
/// Synthetic [`UnifySite`].
fn dummy_site() -> UnifySite {
    UnifySite {
        file: PathBuf::from("final_cov.ml"),
        line: 1,
        column: 1,
    }
}

/// Verifies `.ocmi` class fallback, `InMemoryFs` implementation check, and `TypeArena` formatting.
///
/// # Errors
/// Propagates unexpected semantic errors.
#[test]
fn cmi_and_types_format_branches() -> OlangResult<()> {
    let mem_fs = InMemoryFs::new();
    let _ = check_implementation(
        Path::new("in_mem.ml"),
        "let x = 1",
        &SemaConfig::default(),
        Some(&mem_fs),
    )?;
    let mut arena = TypeArena::new();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));

    // `cmi.rs:406 [F]`: invalid `constructor_ty` handle terminates `while let Ok(root) = arena.repr(cur)`.
    let cls_stamp = arena.fresh_stamp();
    let mut body = ModuleSigBody::default();
    body.classes.insert(
        String::from("bad_cls"),
        ClassInfo {
            name: String::from("bad_cls"),
            stamp: cls_stamp,
            virtual_flag: VirtualFlag::Concrete,
            type_params: Vec::new(),
            constructor_ty: TypeId::new(999_999),
            public_methods: BTreeMap::new(),
            private_methods: BTreeMap::new(),
            virtual_members: BTreeSet::new(),
            inst_vars: BTreeMap::new(),
        },
    );
    body.ordered_items
        .push(SigOrderedItem::Class(String::from("bad_cls")));
    let formatted_sig = format_sig_body_canonical(&arena, &body);
    check(
        formatted_sig.contains("class bad_cls"),
        "expected bad_cls in cmi",
    )?;

    // `types.rs`: `(int -> int) list` wraps arrow in parens (`wrap_arrow_or_tuple = true`).
    let arr_ty = arena.alloc(Ty::Arrow {
        label: ParamLabel::Nolabel,
        domain: int_ty,
        codomain: int_ty,
    });
    let list_of_arr = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![arr_ty],
    });
    check(
        arena.format_type(list_of_arr) == "(int -> int) list",
        "expected wrapped arrow list",
    )?;

    // `types.rs`: `Ty::Poly` formatting with unseen quantified variable.
    let (unseen_v, unseen_ty) = arena.fresh_var(TypeLevel::new(u32::MAX));
    let poly_ty = arena.alloc(Ty::Poly(TypeScheme {
        vars: vec![unseen_v],
        body: unseen_ty,
    }));
    check(arena.format_type(poly_ty) == "'a. 'a", "expected 'a. 'a")
}

/// Verifies `TypeArena::substitute_vars` over `ROOT`, `MAX`, and cyclic `PolyVariant` rows.
///
/// # Errors
/// Propagates unexpected arena errors.
#[test]
fn types_substitute_poly_row_branches() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let str_ty = arena.alloc(Ty::Prim(PrimTy::String));

    let (v_sub, v_sub_ty) = arena.fresh_var(TypeLevel::ROOT);
    let (_, root_pv) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Exact,
        tags: BTreeMap::new(),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let _ = arena.substitute_vars(
        root_pv,
        &BTreeMap::new(),
        &mut BTreeMap::new(),
        &mut BTreeMap::new(),
    )?;

    let (_, max_pv) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Exact,
        tags: BTreeMap::new(),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::new(u32::MAX),
    });
    let _ = arena.substitute_vars(
        max_pv,
        &BTreeMap::new(),
        &mut BTreeMap::new(),
        &mut BTreeMap::new(),
    )?;

    let (cyc_rid, cyc_pv) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: BTreeMap::new(),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let mut cyc_tags = BTreeMap::new();
    cyc_tags.insert(String::from("N"), PolyTagSpec::Nullary);
    cyc_tags.insert(String::from("S"), PolyTagSpec::Single(cyc_pv));
    cyc_tags.insert(
        String::from("C"),
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Absent,
            payloads: vec![v_sub_ty, str_ty],
        },
    );
    arena.set_poly_row(
        cyc_rid,
        PolyRowState {
            kind: PolyVariantKind::Open,
            tags: cyc_tags,
            gt_tags: BTreeSet::new(),
            row_tail: None,
            link: None,
            level: TypeLevel::ROOT,
        },
    )?;
    let mut subst = BTreeMap::new();
    subst.insert(v_sub, int_ty);
    let _ = arena.substitute_vars(cyc_pv, &subst, &mut BTreeMap::new(), &mut BTreeMap::new())?;
    Ok(())
}

/// Verifies Maranget pattern matrix edge cases and qualified class/field resolution branches.
///
/// # Errors
/// Propagates unexpected semantic errors.
#[test]
fn patterns_and_resolve_edge_branches() -> OlangResult<()> {
    let valid_src = r"
let raw_m s = match s with {|hello|} -> 1 | _ -> 0
let pair_sum (a, b) = a + b
let deep_or n =
  match n with
  | (((((((((((((1 | 2) | 3) | 4) | 5) | 6) | 7) | 8) | 9) | 10) | 11) | 12) | 13) | 14) -> 1
  | _ -> 0
let conj_m (x : [< `A | `C of int & string ]) =
  match x with
  | `C _ -> 1
  | `A -> 0
type _ g = GI : int g | GB : bool g
let g_ref (x : int g) = match x with GI -> 1 | _ -> .
module MCls = struct
  class my_cls = object method m = 1 end
  class type my_ct = object method m : int end
end
class type alias_ct1 = MCls.my_cls
class type alias_ct2 = MCls.my_ct
open MCls
let inst_opened = new my_cls
";
    run_impl(valid_src)?;

    let non_exh_warns = [
        "let _ = match (), true with (), false -> 1",
        "let f (x : [ `A | `B ]) = match x with `A -> 1",
        "type r = { a : int } let _ = match { a = 1 } with { a = 1 } when false -> 1",
    ];
    for w in non_exh_warns {
        let typed = check_implementation(Path::new("w.ml"), w, &SemaConfig::default(), None)?;
        check(!typed.warnings.is_empty(), w)?;
    }
    let pat_errs = [
        "let _ = match (1, 2) with (a, b, c) -> a",
        "type r1 = { f1 : int } type r2 = { f2 : int } let g (x : r1) = x.f2",
        "type v1 = A of int type r1 = { f1 : int } let g (x : v1) = x.f1",
    ];
    for c in pat_errs {
        check(run_impl(c).is_err(), c)?;
    }

    check_ghost_pattern_and_field_helpers()
}

/// Calls `analyze_match_arms` and `resolve_field` with unregistered stamps and ill-kinded aliases.
///
/// # Errors
/// Propagates unexpected errors.
fn check_ghost_pattern_and_field_helpers() -> OlangResult<()> {
    let src =
        "let f x = match x with Some y -> y | None -> 0 let g z = match z with `C w -> w | _ -> 0";
    let (parsed, sm) = parse_implementation_with_source_map(Path::new("ghost_pat.ml"), src)?;
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    let mut syms = SymbolTable::new();
    bootstrap_prelude(&mut arena, &mut env);

    let ghost_ty = arena.alloc(Ty::Constr {
        stamp: StampId::new(9999),
        display_name: String::from("ghost"),
        args: Vec::new(),
    });
    let ill_stamp = arena.fresh_stamp();
    let (pv, _) = arena.fresh_var(TypeLevel::ROOT);
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    arena.register_type_decl(TypeDeclInfo {
        stamp: ill_stamp,
        display_name: String::from("ill_alias"),
        param_vars: vec![pv],
        variances: vec![Variance::Invariant],
        injectivities: vec![InjectivityFlag::NonInjective],
        manifest: Some(int_ty),
        kind: SemTypeKind::Alias(int_ty),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let ill_ty = arena.alloc(Ty::Constr {
        stamp: ill_stamp,
        display_name: String::from("ill_alias"),
        args: Vec::new(),
    });
    let (_, empty_pv_ty) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: BTreeMap::new(),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });

    if let [first_item, second_item] = parsed.items.as_slice() {
        if let StructItem::Value { bindings, .. } = &parsed.arena.get(*first_item)?.kind
            && let Some(b) = bindings.first()
            && let Expr::Match { arms, .. } = &parsed.arena.get(b.expr)?.kind
        {
            let mut tc = TypeChecker::new(&parsed.arena, &sm, &mut arena, &mut env, &mut syms);
            let _ = analyze_match_arms(&mut tc, ghost_ty, arms, b.span);
            let _ = analyze_match_arms(&mut tc, ill_ty, arms, b.span);
        }
        if let StructItem::Value { bindings, .. } = &parsed.arena.get(*second_item)?.kind
            && let Some(b) = bindings.first()
            && let Expr::Match { arms, .. } = &parsed.arena.get(b.expr)?.kind
        {
            let mut tc = TypeChecker::new(&parsed.arena, &sm, &mut arena, &mut env, &mut syms);
            let _ = analyze_match_arms(&mut tc, empty_pv_ty, arms, b.span);
        }
    }

    let qf = QualIdent {
        module_path: None,
        name: LowerIdent::new("missing_f")?,
    };
    let zspan = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    check(
        env.resolve_field(
            &mut arena,
            &qf,
            Some(StampId::new(9999)),
            &sm,
            zspan,
            &mut syms,
        )
        .is_err(),
        "expected missing_f resolution failure",
    )
}

/// Verifies GADT refutation clauses, tuple refutations, and nested local type scope checks.
///
/// # Errors
/// Propagates unexpected semantic errors.
#[test]
fn gadts_refutation_and_escape_branches() -> OlangResult<()> {
    let valid_gadt = r"
let nested_local =
  let type outer_t = OA in
  let _ = (let type inner_t = IB in OA) in
  0

type (_, _) eq = Refl : ('a, 'a) eq
let eq_refute (w : (int, string) eq) = match w with _ -> .

type empty_holder = HoldUninhabited of int * (int, string) eq
let holder_refute (h : empty_holder) = match h with _ -> .

type zero = Z
type succ = S
type _ vlen = VNil : zero vlen | VCons : succ vlen
let tup_refute (a : zero vlen) (b : zero vlen) =
  match a, b with
  | VNil, VNil -> 1
  | _, _ -> .
";
    run_impl(valid_gadt)?;

    let gadt_errs = [
        "let _ = (let type loc_t = LA in `Wrap LA)",
        "type (_, _) eq = Refl : ('a, 'a) eq type bh = BH of (int, int) eq let f (x : bh) = match x with _ -> .",
        "type r = { a : int } let f (x : r) (y : r) = match x, y with _, _ -> .",
    ];
    for c in gadt_errs {
        check(run_impl(c).is_err(), c)?;
    }

    let mut arena = TypeArena::new();
    let sm = SourceMap::new(Path::new("gadt.ml"), "");
    let zspan = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    let ghost_ty = arena.alloc(Ty::Constr {
        stamp: StampId::new(9999),
        display_name: String::from("ghost"),
        args: Vec::new(),
    });
    check(
        verify_refutation_clause(&mut arena, ghost_ty, &BTreeSet::new(), None, &sm, zspan).is_err(),
        "expected ghost refutation failure",
    )?;
    let ghost_tup = arena.alloc(Ty::Tuple(vec![(None, ghost_ty), (None, ghost_ty)]));
    check(
        verify_refutation_clause(&mut arena, ghost_tup, &BTreeSet::new(), None, &sm, zspan)
            .is_err(),
        "expected ghost tuple refutation failure",
    )?;
    check(
        !is_type_provably_empty(&mut arena, ghost_ty, 0)?,
        "ghost is not provably empty",
    )?;

    let rec_stamp = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp: rec_stamp,
        display_name: String::from("rec_t"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Record(Vec::new()),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let rec_ty = arena.alloc(Ty::Constr {
        stamp: rec_stamp,
        display_name: String::from("rec_t"),
        args: Vec::new(),
    });
    check(
        !is_type_provably_empty(&mut arena, rec_ty, 0)?,
        "record is not provably empty",
    )
}

/// Verifies polymorphic variant and structural object row unification combinations.
///
/// # Errors
/// Propagates unexpected unification errors.
#[test]
fn poly_and_obj_row_unification_branches() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let site = dummy_site();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let str_ty = arena.alloc(Ty::Prim(PrimTy::String));

    let mut ta = BTreeMap::new();
    ta.insert(String::from("A"), PolyTagSpec::Nullary);
    let (_, open_a) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: ta.clone(),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let mut tb = BTreeMap::new();
    tb.insert(String::from("B"), PolyTagSpec::Nullary);
    let (_, open_b) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: tb,
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    unify(&mut arena, open_a, open_b, UnifyMode::Standard, &site)?;

    let mut tab = ta.clone();
    tab.insert(String::from("B"), PolyTagSpec::Nullary);
    let (_, closed_both) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Closed,
        tags: tab.clone(),
        gt_tags: BTreeSet::from([String::from("A")]),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, closed_only_a) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Closed,
        tags: ta.clone(),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    unify(
        &mut arena,
        closed_both,
        closed_only_a,
        UnifyMode::Standard,
        &site,
    )?;

    let (_, left_single) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Closed,
        tags: ta.clone(),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, right_pair) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Closed,
        tags: tab,
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    unify(
        &mut arena,
        left_single,
        right_pair,
        UnifyMode::Standard,
        &site,
    )?;

    check_poly_row_errors_and_conjunctive(&mut arena, ta, int_ty, str_ty, &site)?;
    check_obj_row_variants(&mut arena, int_ty, &site)
}

/// Exercises missing `gt_tags`, disallowed tags, and `Conjunctive` row unification.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ta` - Singleton `{ A -> Nullary }` map.
/// * `int_ty` - `int` [`TypeId`].
/// * `str_ty` - `string` [`TypeId`].
/// * `site` - Diagnostic [`UnifySite`].
///
/// # Errors
/// Propagates unexpected unification errors.
fn check_poly_row_errors_and_conjunctive(
    arena: &mut TypeArena,
    ta: BTreeMap<String, PolyTagSpec>,
    int_ty: TypeId,
    str_ty: TypeId,
    site: &UnifySite,
) -> OlangResult<()> {
    let (_, missing_gt_closed) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Closed,
        tags: BTreeMap::new(),
        gt_tags: BTreeSet::from([String::from("Req")]),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, empty_open) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: BTreeMap::new(),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    check(
        unify(
            arena,
            missing_gt_closed,
            empty_open,
            UnifyMode::Standard,
            site,
        )
        .is_err(),
        "expected missing gt_tag error",
    )?;

    let mut tz = BTreeMap::new();
    tz.insert(String::from("Z"), PolyTagSpec::Nullary);
    let (_, open_z) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: tz,
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, exact_a) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Exact,
        tags: ta,
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    check(
        unify(arena, open_z, exact_a, UnifyMode::Standard, site).is_err(),
        "expected disallowed tag error",
    )?;

    let mut ca1 = BTreeMap::new();
    ca1.insert(
        String::from("K"),
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Absent,
            payloads: vec![int_ty],
        },
    );
    let mut ca2 = BTreeMap::new();
    ca2.insert(
        String::from("K"),
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Present,
            payloads: vec![str_ty],
        },
    );
    let (_, cj1) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Closed,
        tags: ca1,
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, cj2) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Closed,
        tags: ca2,
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    unify(arena, cj1, cj2, UnifyMode::Standard, site)
}

/// Exercises closed/open public/private object row unification combinations.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `int_ty` - `int` [`TypeId`].
/// * `site` - Diagnostic [`UnifySite`].
///
/// # Errors
/// Propagates unexpected unification errors.
fn check_obj_row_variants(
    arena: &mut TypeArena,
    int_ty: TypeId,
    site: &UnifySite,
) -> OlangResult<()> {
    let mut pm1 = BTreeMap::new();
    pm1.insert(
        String::from("priv_m"),
        ObjMethodEntry {
            ty: int_ty,
            visibility: PrivateFlag::Private,
        },
    );
    let (_, priv_obj1) = arena.alloc_obj_row(ObjRowState {
        methods: pm1.clone(),
        open_flag: ClosedFlag::Closed,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, priv_obj2) = arena.alloc_obj_row(ObjRowState {
        methods: pm1,
        open_flag: ClosedFlag::Closed,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    unify(arena, priv_obj1, priv_obj2, UnifyMode::Standard, site)?;

    let mut pub_m = BTreeMap::new();
    pub_m.insert(
        String::from("pub_a"),
        ObjMethodEntry {
            ty: int_ty,
            visibility: PrivateFlag::Public,
        },
    );
    let (_, closed_pub) = arena.alloc_obj_row(ObjRowState {
        methods: pub_m.clone(),
        open_flag: ClosedFlag::Closed,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, closed_empty) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::new(),
        open_flag: ClosedFlag::Closed,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    check(
        unify(arena, closed_pub, closed_empty, UnifyMode::Standard, site).is_err(),
        "expected missing method error",
    )?;

    let mut pub_other = BTreeMap::new();
    pub_other.insert(
        String::from("pub_b"),
        ObjMethodEntry {
            ty: int_ty,
            visibility: PrivateFlag::Public,
        },
    );
    let (_, open_o1) = arena.alloc_obj_row(ObjRowState {
        methods: pub_m.clone(),
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, open_o2) = arena.alloc_obj_row(ObjRowState {
        methods: pub_other,
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    unify(arena, open_o1, open_o2, UnifyMode::Standard, site)?;
    check_obj_row_mixed_visibility(arena, pub_m, int_ty, site)
}

/// Exercises `Public`/`Private` and `Open`/`Closed` object row merging.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `pub_m` - Singleton `{ pub_a: Public }` method map.
/// * `int_ty` - `int` [`TypeId`].
/// * `site` - Diagnostic [`UnifySite`].
///
/// # Errors
/// Propagates unexpected unification errors.
fn check_obj_row_mixed_visibility(
    arena: &mut TypeArena,
    pub_m: BTreeMap<String, ObjMethodEntry>,
    int_ty: TypeId,
    site: &UnifySite,
) -> OlangResult<()> {
    let mut mixed_priv = BTreeMap::new();
    mixed_priv.insert(
        String::from("pub_a"),
        ObjMethodEntry {
            ty: int_ty,
            visibility: PrivateFlag::Private,
        },
    );
    let (_, open_pub_left) = arena.alloc_obj_row(ObjRowState {
        methods: pub_m.clone(),
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, open_priv_right) = arena.alloc_obj_row(ObjRowState {
        methods: mixed_priv,
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    unify(
        arena,
        open_pub_left,
        open_priv_right,
        UnifyMode::Standard,
        site,
    )?;

    let (_, open_pub_again) = arena.alloc_obj_row(ObjRowState {
        methods: pub_m.clone(),
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, closed_pub_right) = arena.alloc_obj_row(ObjRowState {
        methods: pub_m,
        open_flag: ClosedFlag::Closed,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    unify(
        arena,
        open_pub_again,
        closed_pub_right,
        UnifyMode::Standard,
        site,
    )
}

/// Verifies skolem unification equations, cyclic row occurs checks, and Rémy generalization.
///
/// # Errors
/// Propagates unexpected unification errors.
#[test]
fn unify_skolem_occurs_and_generalize_branches() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let site = dummy_site();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));

    let (cr1, cpv1) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: BTreeMap::new(),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (cr2, cpv2) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: BTreeMap::new(),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let mut t1 = BTreeMap::new();
    t1.insert(String::from("Loop"), PolyTagSpec::Single(cpv1));
    let mut t2 = BTreeMap::new();
    t2.insert(String::from("Loop"), PolyTagSpec::Single(cpv2));
    arena.set_poly_row(
        cr1,
        PolyRowState {
            kind: PolyVariantKind::Open,
            tags: t1,
            gt_tags: BTreeSet::new(),
            row_tail: None,
            link: None,
            level: TypeLevel::ROOT,
        },
    )?;
    arena.set_poly_row(
        cr2,
        PolyRowState {
            kind: PolyVariantKind::Open,
            tags: t2,
            gt_tags: BTreeSet::new(),
            row_tail: None,
            link: None,
            level: TypeLevel::ROOT,
        },
    )?;
    unify(&mut arena, cpv1, cpv2, UnifyMode::Standard, &site)?;
    let (_, fv) = arena.fresh_var(TypeLevel::ROOT);
    unify(&mut arena, fv, cpv1, UnifyMode::Standard, &site)?;

    let (_, sk_loc_ty) = arena.fresh_skolem("loc", 1, SkolemOrigin::LocallyAbstract);
    let (_, sk_exist_root) = arena.fresh_skolem("ex", 1, SkolemOrigin::Existential);
    let (_, sk_exist_lhs) = arena.fresh_skolem("ex2", 2, SkolemOrigin::Existential);
    let (_, sk_poly_ty) = arena.fresh_skolem("poly", 1, SkolemOrigin::PolyCheck);
    let list_sk = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![sk_loc_ty],
    });
    let mode_eq = UnifyMode::GadtEquation;
    check(
        unify(&mut arena, sk_poly_ty, int_ty, mode_eq, &site).is_err(),
        "poly left",
    )?;
    check(
        unify(&mut arena, int_ty, sk_poly_ty, mode_eq, &site).is_err(),
        "poly right",
    )?;
    check(
        unify(&mut arena, sk_loc_ty, list_sk, mode_eq, &site).is_err(),
        "occ l",
    )?;
    check(
        unify(&mut arena, list_sk, sk_loc_ty, mode_eq, &site).is_err(),
        "occ r",
    )?;
    unify(&mut arena, sk_exist_lhs, sk_loc_ty, mode_eq, &site)?;
    let (_, sk_exist_rhs) = arena.fresh_skolem("ex3", 2, SkolemOrigin::Existential);
    unify(&mut arena, sk_loc_ty, sk_exist_rhs, mode_eq, &site)?;
    unify(&mut arena, sk_loc_ty, int_ty, mode_eq, &site)?;

    let (sk_std, sk_std_ty1) = arena.fresh_skolem("s", 1, SkolemOrigin::PolyCheck);
    let sk_id = sk_std.id;
    let sk_std_ty2 = arena.alloc(Ty::Skolem(sk_std));
    unify(
        &mut arena,
        sk_std_ty1,
        sk_std_ty2,
        UnifyMode::Standard,
        &site,
    )?;
    check(
        unify(
            &mut arena,
            sk_std_ty1,
            sk_exist_root,
            UnifyMode::Standard,
            &site,
        )
        .is_err(),
        "distinct skolems",
    )?;

    check_unify_structural_mismatches(&mut arena, int_ty, sk_id, sk_std_ty1, &site)
}

/// Exercises structural mismatch arms, `skolem_occurs_in`, `generalize`, and builtin variances.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `int_ty` - `int` [`TypeId`].
/// * `sk_id` - Test [`SkolemId`].
/// * `sk_ty` - Corresponding skolem [`TypeId`].
/// * `site` - Diagnostic [`UnifySite`].
///
/// # Errors
/// Propagates unexpected arena errors.
fn check_unify_structural_mismatches(
    arena: &mut TypeArena,
    int_ty: TypeId,
    sk_id: SkolemId,
    sk_ty: TypeId,
    site: &UnifySite,
) -> OlangResult<()> {
    let alias_stamp = arena.fresh_stamp();
    let (param_var, param_ty) = arena.fresh_var(TypeLevel::ROOT);
    arena.register_type_decl(TypeDeclInfo {
        stamp: alias_stamp,
        display_name: String::from("id_al"),
        param_vars: vec![param_var],
        variances: vec![Variance::Covariant],
        injectivities: vec![InjectivityFlag::Injective],
        manifest: Some(param_ty),
        kind: SemTypeKind::Alias(param_ty),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let applied_alias_ty = arena.alloc(Ty::Constr {
        stamp: alias_stamp,
        display_name: String::from("id_al"),
        args: vec![int_ty],
    });
    unify(arena, applied_alias_ty, int_ty, UnifyMode::Standard, site)?;

    let mut s1_body = ModuleSigBody::default();
    let s1_t_stamp = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp: s1_t_stamp,
        display_name: String::from("t"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    s1_body.types.insert(String::from("t"), s1_t_stamp);
    let s1 = arena.alloc_sig(SemSig::Structure(Box::new(s1_body)));
    let s2 = arena.alloc_sig(SemSig::Structure(Box::default()));
    let s2_dup = arena.alloc_sig(SemSig::Structure(Box::default()));
    let p_st1 = arena.fresh_stamp();
    let p_st2 = arena.fresh_stamp();
    let ma1 = arena.alloc(Ty::ModArrow {
        param_name: None,
        param_stamp: p_st1,
        sig_id: s1,
        codomain: int_ty,
    });
    let ma2 = arena.alloc(Ty::ModArrow {
        param_name: None,
        param_stamp: p_st2,
        sig_id: s2,
        codomain: int_ty,
    });
    let ma2_eq = arena.alloc(Ty::ModArrow {
        param_name: None,
        param_stamp: p_st1,
        sig_id: s2_dup,
        codomain: int_ty,
    });
    unify(arena, ma2, ma2_eq, UnifyMode::Standard, site)?;
    check(
        unify(arena, ma1, ma2, UnifyMode::Standard, site).is_err(),
        "mod arrow",
    )?;
    check_unify_constr_and_package_mismatches(arena, int_ty, (s1, s2), (sk_id, sk_ty), site)
}

/// Exercises `Ty::Constr` and `Ty::Package` structural unification mismatch branches.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `int_ty` - `int` [`TypeId`].
/// * `sigs` - `(s1, s2)` [`olang_sema::types::SigId`] pair.
/// * `sk` - `(sk_id, sk_ty)` skolem pair.
/// * `site` - [`UnifySite`].
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn check_unify_constr_and_package_mismatches(
    arena: &mut TypeArena,
    int_ty: TypeId,
    sigs: (olang_sema::types::SigId, olang_sema::types::SigId),
    sk: (SkolemId, TypeId),
    site: &UnifySite,
) -> OlangResult<()> {
    let (s1, s2) = sigs;
    let (sk_id, sk_ty) = sk;

    let c1 = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![int_ty],
    });
    let c2 = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![int_ty, int_ty],
    });
    check(
        unify(arena, c1, c2, UnifyMode::Standard, site).is_err(),
        "constr arity",
    )?;
    check(
        unify(arena, c1, int_ty, UnifyMode::Standard, site).is_err(),
        "constr vs prim",
    )?;
    check(
        unify(arena, int_ty, c1, UnifyMode::Standard, site).is_err(),
        "prim vs constr",
    )?;

    let pk1 = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: s1,
        constraints: Vec::new(),
    });
    let pk2 = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: s2,
        constraints: Vec::new(),
    });
    let pk3 = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: s1,
        constraints: vec![(String::from("t"), sk_ty)],
    });
    check(
        unify(arena, pk1, pk2, UnifyMode::Standard, site).is_err(),
        "pkg sig",
    )?;
    check(
        unify(arena, pk1, pk3, UnifyMode::Standard, site).is_err(),
        "pkg len",
    )?;

    check_weak_clamping_and_skolem_walks(arena, int_ty, sk_id, sk_ty, pk3, site)?;
    check_generalize_and_variances(arena, int_ty)
}

/// Covers `WeakMonomorphic` clamping and `skolem_occurs_in` over rows and packages.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `int_ty` - `int` [`TypeId`].
/// * `sk_id` - Target [`SkolemId`].
/// * `sk_ty` - Skolem [`TypeId`].
/// * `pkg_ty` - Package [`TypeId`] containing `sk_ty`.
/// * `site` - Diagnostic [`UnifySite`].
///
/// # Errors
/// Propagates unexpected errors.
fn check_weak_clamping_and_skolem_walks(
    arena: &mut TypeArena,
    int_ty: TypeId,
    sk_id: SkolemId,
    sk_ty: TypeId,
    pkg_ty: TypeId,
    site: &UnifySite,
) -> OlangResult<()> {
    let (weak_var, weak_var_ty) = arena.fresh_var(TypeLevel::ROOT);
    arena.set_var_state(
        weak_var,
        TypeVarState::Unbound {
            level: TypeLevel::ROOT,
            weak: WeakFlag::WeakMonomorphic,
        },
    )?;
    let (_, gen_elem_ty) = arena.fresh_var(TypeLevel::ROOT);
    let list_gen = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![gen_elem_ty],
    });
    unify(arena, weak_var_ty, list_gen, UnifyMode::Standard, site)?;

    let mut pv_tags = BTreeMap::new();
    pv_tags.insert(String::from("N"), PolyTagSpec::Nullary);
    pv_tags.insert(String::from("S"), PolyTagSpec::Single(sk_ty));
    let (_, pv_sk) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: pv_tags,
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    check(skolem_occurs_in(arena, sk_id, pv_sk)?, "skolem in poly row")?;

    let mut om = BTreeMap::new();
    om.insert(
        String::from("m"),
        ObjMethodEntry {
            ty: int_ty,
            visibility: PrivateFlag::Public,
        },
    );
    let (_, obj_no_sk) = arena.alloc_obj_row(ObjRowState {
        methods: om,
        open_flag: ClosedFlag::Closed,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    check(
        !skolem_occurs_in(arena, sk_id, obj_no_sk)?,
        "no skolem in obj",
    )?;
    check(skolem_occurs_in(arena, sk_id, pkg_ty)?, "skolem in pkg")
}

/// Covers remaining `generalize`, `constructor_param_variance`, and `classify_expansiveness` branches.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `int_ty` - `int` [`TypeId`].
///
/// # Errors
/// Propagates unexpected errors.
fn check_generalize_and_variances(arena: &mut TypeArena, int_ty: TypeId) -> OlangResult<()> {
    let nested = TypeLevel::ROOT.next_nested();
    let (wv, wv_ty) = arena.fresh_var(nested);
    arena.set_var_state(
        wv,
        TypeVarState::Unbound {
            level: nested,
            weak: WeakFlag::WeakMonomorphic,
        },
    )?;
    let _ = generalize(arena, wv_ty, TypeLevel::ROOT, Expansiveness::NonExpansive)?;

    let (_, conj_elem_ty) = arena.fresh_var(nested);
    let mut ctags = BTreeMap::new();
    ctags.insert(
        String::from("C"),
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Absent,
            payloads: vec![conj_elem_ty, int_ty],
        },
    );
    let (_, pv_root) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: ctags,
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let _ = generalize(arena, pv_root, TypeLevel::ROOT, Expansiveness::Expansive)?;

    let contra_stamp = arena.fresh_stamp();
    let (cpv, _) = arena.fresh_var(TypeLevel::ROOT);
    arena.register_type_decl(TypeDeclInfo {
        stamp: contra_stamp,
        display_name: String::from("contra"),
        param_vars: vec![cpv],
        variances: vec![Variance::Contravariant],
        injectivities: vec![InjectivityFlag::NonInjective],
        manifest: None,
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let (_, contra_arg_ty) = arena.fresh_var(nested);
    let contra_ty = arena.alloc(Ty::Constr {
        stamp: contra_stamp,
        display_name: String::from("contra"),
        args: vec![contra_arg_ty],
    });
    let _ = generalize(arena, contra_ty, TypeLevel::ROOT, Expansiveness::Expansive)?;

    for st in [
        builtin_stamps::RESULT,
        builtin_stamps::SEQ_T,
        builtin_stamps::EITHER_T,
        builtin_stamps::ATOMIC_T,
        builtin_stamps::DYNARRAY_T,
    ] {
        let _ = constructor_param_variance(arena, st, 0);
    }

    run_impl(
        r"
let r_empty = ref []
let xs_exp = (ref 0) :: []
let ys_exp = 1 :: (let r = ref [] in !r)
let ia_exp = [|: ref 0 :|]
let let_exp = let r = ref 0 in 1
",
    )
}

/// Verifies class declarations, method inheritance visibility, and `:>` subtyping branches.
///
/// # Errors
/// Propagates unexpected semantic errors.
#[test]
fn classes_and_subtyping_branches() -> OlangResult<()> {
    let src = r"
class [_] anon_cls = object method m = 1 end
class type [_] anon_ct = object method m : int end
class c_nt (type a) (x : int) = object
  inherit anon_cls
  method private m = x
  method n (type b) (y : int) : int = x + y
  method f_loc : type c. c -> c = fun z -> z
end
class virtual vc_coerce = object
  method virtual g_coerce : < a : int; b : int > :> < a : int >
end
type 'a sub_al = < a : 'a; b : int >
type 'a sup_al = < a : 'a >
let c_left (x : int sub_al) = (x :> < a : int >)
let c_right = (object method a = 1 method b = 2 end :> int sup_al)
type nom = NomA
let c_same_nom = (NomA :> nom)
type -'a contra_box = CB
let c_contra = (CB : < a : int > contra_box :> < a : int; b : int > contra_box)
let c_inv = (ref 1 :> int ref)
let c_open_pv = ((`A : [ `A | `B ]) :> [> `A ])
";
    run_impl(src)?;

    let cls_errs = [
        "class virtual vc = object method m = 1 end let _ = new vc",
        "type a = A type b = B let _ = (A :> b)",
        "let _ = ((1, 2) :> int * int * int)",
        "let _ = ((~x:1, 2) :> y:int * int)",
        "let _ = ((fun ~x:a -> a) :> int -> int)",
        "let _ = ([1] :> int option)",
    ];
    for c in cls_errs {
        check(run_impl(c).is_err(), c)?;
    }

    let mut arena = TypeArena::new();
    let site = dummy_site();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    check_subtype(&mut arena, int_ty, int_ty, &site)?;

    let mut priv_sup_m = BTreeMap::new();
    priv_sup_m.insert(
        String::from("secret"),
        ObjMethodEntry {
            ty: int_ty,
            visibility: PrivateFlag::Private,
        },
    );
    let (_, obj_empty) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::new(),
        open_flag: ClosedFlag::Closed,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, obj_priv_sup) = arena.alloc_obj_row(ObjRowState {
        methods: priv_sup_m,
        open_flag: ClosedFlag::Closed,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    check_subtype(&mut arena, obj_empty, obj_priv_sup, &site)?;

    let l1 = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![int_ty],
    });
    let l2 = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![int_ty, int_ty],
    });
    check(
        check_subtype(&mut arena, l1, l2, &site).is_err(),
        "list arity",
    )
}

/// Verifies module signatures, functors, `with` constraints, and `module rec` Tarjan SCC paths.
///
/// # Errors
/// Propagates unexpected semantic errors.
#[test]
fn modules_signatures_and_tarjan_branches() -> OlangResult<()> {
    let src = r"
module IdF (X : sig end) = struct end
open IdF
module type S_OPEN = sig open IdF end
module type F_SIG = functor () -> sig end
module type S_INC = sig include F_SIG end
module AnonArg (_ : sig type t end) = struct end

module type S_WITH = sig
  type 'a t
  type _ u
  type _ w
  module Other : sig end
  module Sub : sig type t type only_old end
  module FSub : functor () -> sig end
end
module Target = struct type t = int type extra = bool end
module TargetF () = struct end
module type S_W1 = S_WITH with type 'a t = 'a list
module type S_W2 = S_WITH with type _ u = int and type _ w := bool
module type S_W3 = S_WITH with module Sub := Target and module FSub := TargetF

module PolySig : sig val id : 'a -> 'a end = struct let id x = x end
module MultiAbs : sig type a type b end = struct type a = int type b = bool end
module ParamSealed : sig type 'a t end = struct type 'a t = 'a list end
module GenMulti () = struct type a = int type b = bool end
module GM = GenMulti ()
module GenParam () = struct type 'a box = 'a list end
module GP = GenParam ()

module Curried (A : sig type t end) (B : sig type u end) = struct type r = A.t * B.u end
module CA = Curried (struct type t = int end)

module ApplyHO (F : F_SIG) = struct type t = int end
module RHO = ApplyHO (functor () -> struct end)

module ParamHolder = struct type 'a p = 'a list end
module MakeP (X : sig type p end) = struct type out = X.p end
module RP = MakeP (struct type p = int end)

module type S_UNIT = sig end
module type RICH = sig
  type t
  val f : (module S : S_UNIT) -> t
  val p : ('a. 'a -> t) list
  val pv : [ `N | `S of t | `C of t & int ]
  val lst : t list
end
module SealedRich : RICH = struct
  type t = int
  let f (module S : S_UNIT) = 0
  let p = []
  let pv = (`N : [ `N | `S of int | `C of int & int ])
  let lst = [1]
end
";
    run_impl(src)?;

    check(
        run_impl("module BadMan : sig type t = int end = struct type t end").is_err(),
        "expected manifest mismatch",
    )?;
    let mp_apply = ModPath::Apply(
        Box::new(ModPath::Ident(UpperIdent::new("F")?)),
        Box::new(ModPath::Ident(UpperIdent::new("Arg")?)),
    );
    check(terminal_mod_name(&mp_apply) == "F", "expected terminal F")?;

    check_rec_modules_and_ghost_stamps()
}

/// Covers `module rec` dependency walker arms and unregistered `StampId` module helpers.
///
/// # Errors
/// Propagates unexpected errors.
fn check_rec_modules_and_ghost_stamps() -> OlangResult<()> {
    let rec_src = r"
module Ext = struct
  let v = 1
  module Sub = struct let w = 2 end
end
module IdExt (X : sig val v : int end) = struct let z = X.v end
module GenUnit () = struct let u = 0 end
module type PKG_S = sig val k : int end
let pkg_val = (module struct let k = 1 end : PKG_S)
type _ g_unit = GUnit : unit g_unit | GInt : int g_unit

module rec RF : functor () -> sig end = functor () -> struct end
and A : sig val f : unit g_unit -> int end = struct
  module UseRF = RF ()
  module InnerF (X : sig end) = struct
    module NestedInFunctor = struct end
    let y = B.g 1
  end
  module InnerM = GenUnit ()
  module InnerApp = IdExt (Ext)
  module Unp = (val pkg_val : PKG_S)
  include struct let inc_v = Ext.v end
  open Ext
  ;; B.g 0
  let () =
    let helper x = B.g x in
    let plain = Ext.Sub.w in
    let _ = (helper 1, plain) in
    ()
  let f : unit g_unit -> int = function
    | GUnit -> B.g 0
    | _ -> .
end
and B : sig val g : int -> int end = (struct
  let g x = if x <= 0 then 0 else A.f GUnit
end : sig val g : int -> int end)
";
    run_impl(rec_src)?;

    let sub_src = r"
module M : GHOST_SIG = struct type ghost = int end
module F (X : GHOST_SIG) = struct end
module MakeG () : GHOST_SIG = struct type ghost = int end
module RG = MakeG ()
type use_qual_ghost = GMod.ghost
module TakeGhost (X : sig type ghost end) = struct type res = X.ghost end
module RTake = TakeGhost (GMod)
type ghost_t += GhostCtor
let use_ghost (v : ghost_t) = v.missing
";
    let (parsed, sm) = parse_implementation_with_source_map(Path::new("ghost_mod.ml"), sub_src)?;
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    let mut syms = SymbolTable::new();
    bootstrap_prelude(&mut arena, &mut env);

    let mut gbody = ModuleSigBody::default();
    gbody
        .types
        .insert(String::from("ghost"), StampId::new(9999));
    let gsig = arena.alloc_sig(SemSig::Structure(Box::new(gbody)));
    let gmod_st = arena.fresh_stamp();
    env.insert_mod_type("GHOST_SIG", gsig, None);
    env.insert_module("GMod", gmod_st, gsig, None);
    env.insert_type("ghost_t", StampId::new(9999), None);

    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let fn_sig = arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Unit,
        result: gsig,
    });
    let _ = refine_unpacked_package_sig(&mut arena, fn_sig, &[(String::from("x"), int_ty)])?;
    let _ = refine_unpacked_package_sig(&mut arena, gsig, &[(String::from("unknown"), int_ty)])?;

    let mut tc = TypeChecker::new(&parsed.arena, &sm, &mut arena, &mut env, &mut syms);
    let zspan = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    let _ = check_sig_subsumption(&mut tc, gsig, gsig, zspan)?;
    for &item in &parsed.items {
        let _ = check_struct_items(&mut tc, &[item]);
    }
    Ok(())
}

/// Verifies expression, pattern, GADT declaration, and `let rec` safety branches in `checker.rs`.
///
/// # Errors
/// Propagates unexpected semantic errors.
#[test]
fn checker_expressions_patterns_and_let_rec_branches() -> OlangResult<()> {
    let valid = r#"
type opt_arrow = ?x:int -> int -> int
class ['a] pcls (x : 'a) = object method get = x end
type use_pcls = int #pcls
type base_obj = < a : int >
type ext_obj = < base_obj ; b : bool >
type non_obj_inh = < int ; b : bool >
type non_pv_inh = [ int | `A ]
type 'a shadow_poly = { pf : 'a. 'a -> 'a; keep : 'a }
let use_pf (r : int shadow_poly) = (r.pf 1, r.pf "ok")

module type S_PACK = sig val x : int end
module type S_TWO = sig type a type b end
type pkg_two = (module S_TWO with type b = bool and type a = int)
let obj_mod_params = object
  method m1 (module M : S_PACK) = M.x
  method m2 (module _ : S_PACK) = 0
  method m3 : int = 42
end

type 'a r_base = { rx : 'a; ry : int }
type 'a r_alias = 'a r_base
let proj_alias (v : int r_alias) = v.rx
let destruct_rec { rx; ry = y_val } = rx + y_val

let iarr_pat (a : int iarray) = match a with [|: x :|] -> x | _ -> 0
module IdF_Pat (X : sig end) = struct end
let open_functor_pat x = match x with IdF_Pat.(y) -> y
let unp1 p = match p with (module M : S_PACK) -> M.x
let unp2 p = match p with (module _ : S_PACK) -> 0
type ir_t = IR of { a : int }
let ir_alias = function IR ({ a } as _whole) -> a
let ir_val = IR { a = 42 }

let rec _ = fun x -> x
let anon_mod_fn (module _ : S_PACK) = 42
let annot_fun = fun (x : int) : int -> x
let neg_ident = let n = 5 in - n
let opt_f ?(a = 1) ~b c = a + b + c
let partial_opt = opt_f ~b:2
let trail_opt x ?(y = 0) = x + y
let erased_trail = trail_opt 10

type rgb = Rgb of int * int * int
let color = Rgb (1, 2, 3)

type _ exp_g = Explicit : 'a. 'a -> 'a exp_g
type 'a open_t = ..
type 'a open_t += BoxOpen of 'a
type _ open_t += WildOpen
type _ alias_g = AG : (int as 'a) -> 'a alias_g
type _ wild_g = WG : _ wild_g
module type S_EMPTY = sig type t end
type _ rich_g =
  RG : (('a -> 'a) * ((module M : S_EMPTY) -> 'b) * < m : 'c; pm : 'h. 'h -> 'i > * [ `N | `S of 'd | `C of 'e & 'f ] * (module S_EMPTY with type t = 'g)) rich_g

let ext_seed = 7
let id_fn z = z
module QualSeed = struct let q = 7 end
let rec rec_with_param x = if x <= 0 then 0 else rec_with_param (x - 1)
let rec (ra, rb) = (1, 2)
let rec r_ext = ext_seed
let rec r_qual_id = QualSeed.q
let rec r_cons = 1 :: r_cons
let rec r_clean = id_fn 42
let rec r_qual_app = id_fn QualSeed.q
type r_pun_t = { self_f : int; other_f : int }
let self_f = 10
let rec r_pun = { self_f; other_f = 20 }
"#;
    run_impl(valid)?;

    check_checker_error_and_helper_branches()
}

/// Covers remaining error diagnostics and helper edge branches in `checker.rs`.
///
/// # Errors
/// Propagates unexpected errors.
fn check_checker_error_and_helper_branches() -> OlangResult<()> {
    let err_cases = [
        "let _ = match (1, \"hi\") with (x, _) | (_, x) -> x",
        "type ex = Ex : 'a -> ex let _ = fun (Ex x) -> x",
        "type ex = Ex : 'a -> ex let bad_ex (Ex x) = x",
        "type ex = Ex : 'a -> ex let bad_loc (Ex x) : type a. _ = x",
        "type abs_t type r = { rx : int } let f (v : abs_t) = v.rx",
        "let bad p = match p with (module M) -> 0",
        "let _ = (fun x -> x : int)",
        "let _ = (fun ~a:x -> x : b:int -> int)",
        "let _ = ((module struct end) : int)",
        "let _ = ((function 0 -> 1 | _ -> 2) : int)",
        "let req_f ~a ~b = a + b let _ = req_f 10",
        "let req_f ~a = a + 1 let _ = req_f ~wrong:10",
        "let _ = ((1, 2) : int * int * int)",
        "type _ bad_g = BadG : int",
        "let rec bad = bad",
        "let id z = z let rec bad_cons = (id bad_cons) :: []",
        "let id z = z let rec bad_tup = (1, id bad_tup)",
        "type r = { a : r } let id z = z let rec bad_r = { a = id bad_r }",
        "let rec bad_app = bad_app 1",
        "[%%custom_item]",
        "let ext_expr = [%my_ext]",
    ];
    for c in err_cases {
        check(run_impl(c).is_err(), c)?;
    }

    let src = "let a = weird_opt ~x:1 let b = list_opt ~x:[1] let _ = new semi_vc";
    let (parsed, sm) = parse_implementation_with_source_map(Path::new("weird_opt.ml"), src)?;
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    let mut syms = SymbolTable::new();
    bootstrap_prelude(&mut arena, &mut env);

    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    check(
        peel_arrow_codomain(&arena, int_ty, 2)? == int_ty,
        "peel int",
    )?;

    let lbl_x = LabelIdent::new("x")?;
    let weird_arr = arena.alloc(Ty::Arrow {
        label: ParamLabel::Optional(lbl_x.clone()),
        domain: int_ty,
        codomain: int_ty,
    });
    let int_list = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![int_ty],
    });
    let list_arr = arena.alloc(Ty::Arrow {
        label: ParamLabel::Optional(lbl_x),
        domain: int_list,
        codomain: int_ty,
    });
    env.insert_value("weird_opt", TypeScheme::mono(weird_arr), None);
    env.insert_value("list_opt", TypeScheme::mono(list_arr), None);

    let cls_st = arena.fresh_stamp();
    let (_, obj_ty) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::new(),
        open_flag: ClosedFlag::Closed,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    env.insert_class(
        ClassInfo {
            name: String::from("semi_vc"),
            stamp: cls_st,
            virtual_flag: VirtualFlag::Concrete,
            type_params: Vec::new(),
            constructor_ty: obj_ty,
            public_methods: BTreeMap::new(),
            private_methods: BTreeMap::new(),
            virtual_members: BTreeSet::from([String::from("vm")]),
            inst_vars: BTreeMap::new(),
        },
        None,
    );

    let mut tc = TypeChecker::new(&parsed.arena, &sm, &mut arena, &mut env, &mut syms);
    if let [it0, it1, it2] = parsed.items.as_slice() {
        let _ = check_struct_items(&mut tc, &[*it0, *it1])?;
        check(
            check_struct_items(&mut tc, &[*it2]).is_err(),
            "expected semi_vc virtual error",
        )?;
    }
    Ok(())
}

/// Covers 100% of branches in `apply_package_constraints_to_sig`, `check_pack_module_expr`,
/// and `unify_package_types` (including `$anon` left/right, functor sigs, missing members, and manifest checks).
///
/// # Errors
/// Propagates unexpected semantic or arena failures.
#[test]
fn package_constraints_and_anon_unification_all_branches_covered() -> OlangResult<()> {
    let ok_src = r"
module type S = sig
  type a
  type other
  val x : a
end
module M : S with type a = int = struct
  type a = int
  type other = string
  let x = 42
end
let p1 = (module M : S with type a = int)
let p2 : (module S with type a = int) = (module M)
let use_both () =
  let raw1 = (module M) in
  let raw2 = (module M) in
  let k1 : (module S with type a = int) = raw1 in
  let eq_left = fun (q : (module S with type a = int)) -> if true then q else raw2 in
  let (module U : S with type a = int) = eq_left k1 in
  U.x
";
    let typed = check_implementation(Path::new("pkg_ok.ml"), ok_src, &SemaConfig::default(), None)?;
    let cmi_txt = olang_sema::emit_verified_cmi(
        &typed,
        Path::new("pkg_ok.ml"),
        &SemaConfig::default(),
        None,
    )?;
    check(
        cmi_txt.contains("type a = int"),
        "with type a = int preserved in canonical .ocmi signature",
    )?;

    let bad_pack_explicit = r#"
module type S = sig type a val x : a end
module M = struct type a = string let x = "no" end
let bad = (module M : S with type a = int)
"#;
    let bad_pack_expected = r#"
module type S = sig type a val x : a end
module M = struct type a = string let x = "no" end
let bad : (module S with type a = int) = (module M)
"#;
    for bad_src in [bad_pack_explicit, bad_pack_expected] {
        check(
            check_implementation(
                Path::new("pkg_bad.ml"),
                bad_src,
                &SemaConfig::default(),
                None,
            )
            .is_err(),
            "incompatible with type constraint on packed module rejected",
        )?;
    }

    verify_synthetic_package_unify_branches()
}

/// Exercises synthetic `TypeArena` branches of `apply_package_constraints_to_sig` and `unify_package_types`.
///
/// # Errors
/// Returns [`OlangError`] if any expected error branch unexpectedly succeeds.
fn verify_synthetic_package_unify_branches() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let str_ty = arena.alloc(Ty::Prim(PrimTy::String));

    let empty_sig = arena.alloc_sig(SemSig::Structure(Box::default()));
    let func_sig = arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Unit,
        result: empty_sig,
    });
    let unchanged = olang_sema::modules::apply_package_constraints_to_sig(
        &mut arena,
        func_sig,
        &[(String::from("a"), int_ty)],
    )?;
    check(unchanged == func_sig, "functor sig returned unchanged")?;

    let st_a = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp: st_a,
        display_name: String::from("a"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let mut targ_body = ModuleSigBody::default();
    targ_body.types.insert(String::from("a"), st_a);
    targ_body
        .ordered_items
        .push(SigOrderedItem::Type(String::from("a"), st_a));
    targ_body
        .ordered_items
        .push(SigOrderedItem::Type(String::from("b"), st_a));
    targ_body
        .ordered_items
        .push(SigOrderedItem::Value(String::from("v")));
    targ_body.values.insert(
        String::from("v"),
        olang_sema::types::SigValueEntry {
            scheme: TypeScheme::mono(int_ty),
            symbol_id: None,
        },
    );
    let targ_sig = arena.alloc_sig(SemSig::Structure(Box::new(targ_body)));
    let _ = olang_sema::modules::apply_package_constraints_to_sig(
        &mut arena,
        targ_sig,
        &[(String::from("missing"), int_ty)],
    )?;

    let pkg_s = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: targ_sig,
        constraints: vec![(String::from("a"), int_ty)],
    });
    let pkg_t = arena.alloc(Ty::Package {
        sig_name: String::from("T"),
        sig_id: empty_sig,
        constraints: Vec::new(),
    });
    let pkg_anon_func = arena.alloc(Ty::Package {
        sig_name: String::from("$anon"),
        sig_id: func_sig,
        constraints: Vec::new(),
    });
    let pkg_anon_missing_ty = arena.alloc(Ty::Package {
        sig_name: String::from("$anon"),
        sig_id: empty_sig,
        constraints: Vec::new(),
    });

    verify_synthetic_package_unify_rejections(
        &mut arena,
        (pkg_s, pkg_t, pkg_anon_func, pkg_anon_missing_ty, empty_sig),
        int_ty,
        str_ty,
    )
}

/// Checks rejection cases across `$anon` and constrained package types in `unify_package_types`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `candidates` - Tuple `(pkg_s, pkg_t, pkg_anon_func, pkg_anon_missing_ty, empty_sig)`.
/// * `int_ty` - `int` [`TypeId`].
/// * `str_ty` - `string` [`TypeId`].
///
/// # Errors
/// Returns [`OlangError`] if any expected error branch fails to trigger.
fn verify_synthetic_package_unify_rejections(
    arena: &mut TypeArena,
    candidates: (TypeId, TypeId, TypeId, TypeId, olang_sema::types::SigId),
    int_ty: TypeId,
    str_ty: TypeId,
) -> OlangResult<()> {
    let (pkg_s, pkg_t, pkg_anon_func, pkg_anon_missing_ty, _empty_sig) = candidates;
    let site = dummy_site();
    let st_abs = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp: st_abs,
        display_name: String::from("M.a"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let mut body_abs = ModuleSigBody::default();
    body_abs.types.insert(String::from("a"), st_abs);
    let sig_abs = arena.alloc_sig(SemSig::Structure(Box::new(body_abs)));
    let pkg_anon_abs = arena.alloc(Ty::Package {
        sig_name: String::from("$anon"),
        sig_id: sig_abs,
        constraints: Vec::new(),
    });
    let st_man_int = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp: st_man_int,
        display_name: String::from("M.a"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(int_ty),
        kind: SemTypeKind::Alias(int_ty),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let mut body_missing_val = ModuleSigBody::default();
    body_missing_val.types.insert(String::from("a"), st_man_int);
    let sig_missing_val = arena.alloc_sig(SemSig::Structure(Box::new(body_missing_val.clone())));
    let pkg_anon_missing_val = arena.alloc(Ty::Package {
        sig_name: String::from("$anon"),
        sig_id: sig_missing_val,
        constraints: Vec::new(),
    });

    body_missing_val.values.insert(
        String::from("v"),
        olang_sema::types::SigValueEntry {
            scheme: TypeScheme::mono(str_ty),
            symbol_id: None,
        },
    );
    let sig_bad_val = arena.alloc_sig(SemSig::Structure(Box::new(body_missing_val)));
    let pkg_anon_bad_val = arena.alloc(Ty::Package {
        sig_name: String::from("$anon"),
        sig_id: sig_bad_val,
        constraints: Vec::new(),
    });

    for bad_cand in [
        pkg_t,
        pkg_anon_func,
        pkg_anon_missing_ty,
        pkg_anon_abs,
        pkg_anon_missing_val,
        pkg_anon_bad_val,
    ] {
        check(
            unify(arena, bad_cand, pkg_s, UnifyMode::Standard, &site).is_err(),
            "invalid package unification rejected",
        )?;
    }
    check(
        unify(arena, pkg_s, pkg_anon_bad_val, UnifyMode::Standard, &site).is_err()
            && unify(
                arena,
                pkg_anon_abs,
                pkg_anon_missing_val,
                UnifyMode::Standard,
                &site,
            )
            .is_err(),
        "rhs $anon and dual $anon mismatch rejected",
    )?;
    Ok(())
}

/// Registers a simple [`TypeDeclInfo`] on `arena` and appends it to `body` for signature-formatting tests.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `body` - Target [`ModuleSigBody`].
/// * `name` - Type declaration identifier.
/// * `manifest` - Optional manifest [`TypeId`].
/// * `kind` - [`SemTypeKind`].
///
/// # Returns
/// Freshly registered [`StampId`].
fn register_sig_type_item(
    arena: &mut TypeArena,
    body: &mut ModuleSigBody,
    name: &str,
    manifest: Option<TypeId>,
    kind: SemTypeKind,
) -> StampId {
    let st = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp: st,
        display_name: name.to_owned(),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest,
        kind,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    body.types.insert(name.to_owned(), st);
    body.ordered_items
        .push(SigOrderedItem::Type(name.to_owned(), st));
    st
}

/// Covers remaining branches in `lib.rs`, `types.rs`, `unify.rs`, and `format_gadt.rs`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected semantic failures.
#[test]
fn lib_types_unify_and_format_gadt_remaining_branches() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    let empty_sig = arena.alloc_sig(SemSig::Structure(Box::default()));
    let fn_sig = arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Unit,
        result: empty_sig,
    });
    env.insert_module("Stdlib", arena.fresh_stamp(), fn_sig, None);
    auto_open_pervasive_stdlib("Other", &arena, &mut env);

    let float_ty = arena.alloc(Ty::Prim(PrimTy::Float));
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let (tv_a, _) = arena.fresh_var(TypeLevel::new(1));
    let st_param = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp: st_param,
        display_name: String::from("param_float"),
        param_vars: vec![tv_a],
        variances: vec![Variance::Invariant],
        injectivities: vec![InjectivityFlag::NonInjective],
        manifest: Some(float_ty),
        kind: SemTypeKind::Alias(float_ty),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let st_zero = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp: st_zero,
        display_name: String::from("zero_float"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(float_ty),
        kind: SemTypeKind::Alias(float_ty),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let ty_param = arena.alloc(Ty::Constr {
        stamp: st_param,
        display_name: String::from("param_float"),
        args: Vec::new(),
    });
    let ty_extra_args = arena.alloc(Ty::Constr {
        stamp: st_zero,
        display_name: String::from("zero_float"),
        args: vec![int_ty],
    });
    check(
        !arena.is_concrete_float(ty_param)? && !arena.is_concrete_float(ty_extra_args)?,
        "parameterized or over-applied manifest-float aliases are not concrete float",
    )?;

    let (_, sk_poly) =
        arena.fresh_skolem_at_level("p", 1, TypeLevel::new(1), SkolemOrigin::PolyCheck);
    let (_, sk_exist) =
        arena.fresh_skolem_at_level("e", 1, TypeLevel::new(1), SkolemOrigin::Existential);
    unify(
        &mut arena,
        sk_poly,
        sk_exist,
        UnifyMode::GadtEquation,
        &dummy_site(),
    )?;

    run_impl(
        r#"
        module CamlinternalFormatBasics = struct
          type ('a, 'b, 'c, 'd, 'e, 'f) format6
        end
        type ('a, 'b, 'c, 'd) format4 =
          ('a, 'b, 'c, 'c, 'c, 'd) CamlinternalFormatBasics.format6
        type ('a, 'b, 'c) format = ('a, 'b, 'c, 'c) format4
        external sprintf : ('a, unit, string) format -> 'a = "caml_sprintf"
        let meta_s : string = sprintf "%(%d%)" "%d" 7
        "#,
    )
}

/// Builds a composite tuple [`TypeId`] containing `ModArrow`, conjunctive/shared/OOB `PolyVariant`,
/// closed/open/shared/OOB `Object`, and constrained `Package` members referencing `target_ty`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `int_ty` - Built-in `int` [`TypeId`].
/// * `target_ty` - Forward-referenced [`TypeId`].
///
/// # Returns
/// Composite [`TypeId`] exercising every arm of `collect_ty_referenced_stamps`.
///
/// # Errors
/// Returns [`OlangError`] if identifier construction fails.
fn build_cmi_stamp_collector_tuple(
    arena: &mut TypeArena,
    int_ty: TypeId,
    target_ty: TypeId,
) -> OlangResult<TypeId> {
    let empty_sig = arena.alloc_sig(SemSig::Structure(Box::default()));
    let param_stamp = arena.fresh_stamp();
    let mod_arrow_ty = arena.alloc(Ty::ModArrow {
        param_name: Some(UpperIdent::new("M")?),
        param_stamp,
        sig_id: empty_sig,
        codomain: target_ty,
    });
    let mut pv_tags = BTreeMap::new();
    pv_tags.insert(
        String::from("Conj"),
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Absent,
            payloads: vec![int_ty, target_ty],
        },
    );
    let (pr_id, pv1) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Closed,
        tags: pv_tags,
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::new(0),
    });
    let pv2 = arena.alloc(Ty::PolyVariant(pr_id));
    let pv_oob = arena.alloc(Ty::PolyVariant(PolyRowId::new(999_999)));

    let mut obj_methods = BTreeMap::new();
    obj_methods.insert(
        String::from("m"),
        ObjMethodEntry {
            ty: int_ty,
            visibility: PrivateFlag::Public,
        },
    );
    let (or_closed, obj1) = arena.alloc_obj_row(ObjRowState {
        open_flag: ClosedFlag::Closed,
        methods: obj_methods.clone(),
        row_tail: None,
        link: None,
        level: TypeLevel::new(0),
    });
    let (_, obj3) = arena.alloc_obj_row(ObjRowState {
        open_flag: ClosedFlag::Open,
        methods: obj_methods,
        row_tail: Some(target_ty),
        link: None,
        level: TypeLevel::new(0),
    });
    let obj2 = arena.alloc(Ty::Object(or_closed));
    let obj_oob = arena.alloc(Ty::Object(ObjRowId::new(999_999)));
    let pkg_ty = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: empty_sig,
        constraints: vec![(String::from("t"), target_ty)],
    });
    Ok(arena.alloc(Ty::Tuple(vec![
        (None, mod_arrow_ty),
        (None, pv1),
        (None, pv2),
        (None, pv_oob),
        (None, obj1),
        (None, obj2),
        (None, obj3),
        (None, obj_oob),
        (None, pkg_ty),
    ])))
}

/// Covers `collect_ty_referenced_stamps` (`ModArrow`, conjunctive/shared/OOB rows, `Object`, `Package`)
/// and `strip_prefix_occurrences_in_line` post-manifest guard in `cmi.rs`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failures.
#[test]
fn cmi_canonical_stamps_and_prefix_guard_branches() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let mut body = ModuleSigBody::default();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let target_st = arena.fresh_stamp();
    let target_ty = arena.alloc(Ty::Constr {
        stamp: target_st,
        display_name: String::from("late_t"),
        args: Vec::new(),
    });

    let _ = register_sig_type_item(
        &mut arena,
        &mut body,
        "oob_t",
        Some(TypeId::new(999_999)),
        SemTypeKind::Alias(TypeId::new(999_999)),
    );
    let all_tup = build_cmi_stamp_collector_tuple(&mut arena, int_ty, target_ty)?;
    let _ = register_sig_type_item(
        &mut arena,
        &mut body,
        "combo_t",
        Some(all_tup),
        SemTypeKind::Alias(all_tup),
    );
    arena.register_type_decl(TypeDeclInfo {
        stamp: target_st,
        display_name: String::from("late_t"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    body.types.insert(String::from("late_t"), target_st);
    body.ordered_items
        .push(SigOrderedItem::Type(String::from("late_t"), target_st));

    append_sub_manifest_reexport_mod(&mut arena, &mut body);
    let rendered = format_sig_body_canonical(&arena, &body);
    check(
        rendered.contains("and late_t") && rendered.contains("module Sub"),
        &format!("unexpected canonical sig: {rendered}"),
    )
}

/// Appends `module Sub : sig type t = Outer.t = A of Sub.other end` to `body` for `cmi.rs` prefix-guard testing.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `body` - Enclosing [`ModuleSigBody`].
fn append_sub_manifest_reexport_mod(arena: &mut TypeArena, body: &mut ModuleSigBody) {
    let outer_st = arena.fresh_stamp();
    let outer_ty = arena.alloc(Ty::Constr {
        stamp: outer_st,
        display_name: String::from("Outer.t"),
        args: Vec::new(),
    });
    let other_st = arena.fresh_stamp();
    let other_ty = arena.alloc(Ty::Constr {
        stamp: other_st,
        display_name: String::from("Sub.other"),
        args: Vec::new(),
    });
    let mut sub_body = ModuleSigBody::default();
    let sub_t_st = arena.fresh_stamp();
    let ctor_a = CtorInfo {
        name: String::from("A"),
        owner_stamp: sub_t_st,
        owner_name: String::from("t"),
        universal_vars: Vec::new(),
        existential_vars: Vec::new(),
        payload: CtorPayload::Tuple(vec![other_ty]),
        ret_args: Vec::new(),
        gadt_flag: GadtFlag::StandardAdt,
        runtime_tag: 0,
    };
    arena.register_type_decl(TypeDeclInfo {
        stamp: sub_t_st,
        display_name: String::from("t"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(outer_ty),
        kind: SemTypeKind::Variant(vec![ctor_a]),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    sub_body.types.insert(String::from("t"), sub_t_st);
    sub_body
        .ordered_items
        .push(SigOrderedItem::Type(String::from("t"), sub_t_st));
    let sub_sig = arena.alloc_sig(SemSig::Structure(Box::new(sub_body)));
    body.modules.insert(
        String::from("Sub"),
        SigModuleEntry {
            stamp: arena.fresh_stamp(),
            sig_id: sub_sig,
        },
    );
    body.ordered_items
        .push(SigOrderedItem::Module(String::from("Sub")));
}

/// Covers `-no-alias-deps` in `modules.rs` and `resolve.rs`, plus submodule alias/type alignment in `check_sig_subsumption`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected semantic outcomes.
#[test]
fn modules_and_resolve_no_alias_deps_and_subsumption_branches() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let ext_cfg = SemaConfig {
        emit_ocmi_output: Some(PathBuf::from("/inc/ext_target.ocmi")),
        ..SemaConfig::default()
    };
    let ext_typed = check_implementation(
        Path::new("/inc/ext_target.ml"),
        "let v = 42",
        &ext_cfg,
        Some(&fs),
    )?;
    let _ = olang_sema::emit_verified_cmi(
        &ext_typed,
        Path::new("/inc/ext_target.ml"),
        &ext_cfg,
        Some(&fs),
    )?;

    let no_alias_cfg = SemaConfig {
        include_dirs: vec![PathBuf::from("/inc")],
        alias_deps: SemaAliasDepsMode::NoAliasDeps,
        ..SemaConfig::default()
    };
    let _ = check_interface(
        Path::new("/src/alias_sig.mli"),
        r"
        module F (X : sig end) : sig end
        module _ : sig end
        module Local : sig end
        module AliasLocal = Local
        module DiffAlias = Ext_target
        ",
        &no_alias_cfg,
        Some(&fs),
    )?;
    let _ = check_implementation(
        Path::new("/src/alias_impl.ml"),
        r#"
        module Local = struct let x = 1 end
        module F (X : sig end) = struct end
        module Constrained : sig end = struct end
        module _ = Local
        module AliasToLocal = Local
        module DepAlias = Ext_target [@@deprecated "legacy alias"]
        let a1 = DepAlias.v
        module Wrap = struct
          module SubAlias = Ext_target
        end
        let a2 = Wrap.SubAlias.v
        open Wrap
        let a3 = SubAlias.v
        "#,
        &no_alias_cfg,
        Some(&fs),
    )?;

    fs.write_bytes(
        Path::new("/src/pair_ok.mli"),
        b"module A = Ext_target\nval r : int\n",
    )?;
    let _ = check_implementation(
        Path::new("/src/pair_ok.ml"),
        "module A = struct let v = 42 end\nlet r = A.v\n",
        &no_alias_cfg,
        Some(&fs),
    )?;
    fs.write_bytes(Path::new("/src/pair_bad.mli"), b"module A = Ext_target\n")?;
    let missing_alias = check_implementation(
        Path::new("/src/pair_bad.ml"),
        "let unrelated = 1\n",
        &no_alias_cfg,
        Some(&fs),
    );
    check(
        missing_alias.is_err(),
        "missing required module alias rejected",
    )?;

    verify_ghost_submodule_type_alignment()
}

/// Exercises `collect_nested_submodule_type_alignments` when a submodule omits or maps a type to an unregistered stamp.
///
/// # Errors
/// Returns [`OlangError`] on parse failure or if subsumption unexpectedly succeeds.
fn verify_ghost_submodule_type_alignment() -> OlangResult<()> {
    let (parsed, sm) =
        parse_implementation_with_source_map(Path::new("ghost_sub.ml"), "let x = 1")?;
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    let mut syms = SymbolTable::new();
    bootstrap_prelude(&mut arena, &mut env);

    let mut impl_sub_body = ModuleSigBody::default();
    impl_sub_body
        .types
        .insert(String::from("ghost_t"), StampId::new(888_888));
    let mut target_sub_body = ModuleSigBody::default();
    target_sub_body
        .types
        .insert(String::from("missing_t"), arena.fresh_stamp());
    target_sub_body
        .types
        .insert(String::from("ghost_t"), arena.fresh_stamp());

    let mut impl_root = ModuleSigBody::default();
    impl_root.modules.insert(
        String::from("Sub"),
        SigModuleEntry {
            stamp: arena.fresh_stamp(),
            sig_id: arena.alloc_sig(SemSig::Structure(Box::new(impl_sub_body))),
        },
    );
    let mut targ_root = ModuleSigBody::default();
    targ_root.modules.insert(
        String::from("Sub"),
        SigModuleEntry {
            stamp: arena.fresh_stamp(),
            sig_id: arena.alloc_sig(SemSig::Structure(Box::new(target_sub_body))),
        },
    );
    let impl_sig = arena.alloc_sig(SemSig::Structure(Box::new(impl_root)));
    let targ_sig = arena.alloc_sig(SemSig::Structure(Box::new(targ_root)));
    let mut tc = TypeChecker::new(&parsed.arena, &sm, &mut arena, &mut env, &mut syms);
    let zspan = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    check(
        check_sig_subsumption(&mut tc, impl_sig, targ_sig, zspan).is_err(),
        "missing submodule type rejected after alignment scan",
    )
}

/// Covers remaining `patterns.rs` custom-list exhaustiveness branches and `checker.rs` custom `[]`/`::`,
/// shadowed GADT or-patterns, diverging callees, and `[@@tail_mod_cons]` AST walkers.
///
/// # Errors
/// Returns [`OlangError`] on unexpected semantic failures.
#[test]
fn patterns_and_checker_custom_lists_or_gadt_diverge_and_tmc_branches() -> OlangResult<()> {
    verify_patterns_custom_list_edge_cases()?;
    let all_w = SemaConfig::default();
    let _ = check_implementation(
        Path::new("checker_rem.ml"),
        r"
        type dup = A1
        type 'a g_lhs = Lhs : dup g_lhs
        type dup = A2
        type 'a g_rhs = Rhs : dup g_rhs
        let test_or (type a) (p : a g_lhs * a g_rhs) =
          match p with
          | (Lhs, _) | (_, Rhs) -> 0

        let div_call () : int = (assert false) 42

        type 'a clist = [] | ( :: ) of 'a * 'a clist
        let c_nil_u = []
        let c_nil_t : int clist = []
        let c_cons_u = 1 :: []
        let c_cons_t : int clist = 1 :: []

        type rec2 = { a : int; b : int }
        type _ gadt_t = GInt : int gadt_t | GBool : bool gadt_t
        let id x = x
        let tmc_tup_yes x = (1, id x) [@@tail_mod_cons]
        let tmc_tup_no x = (1, x) [@@tail_mod_cons]
        let tmc_rec_yes a = { a; b = id a } [@@tail_mod_cons]
        let tmc_rec_no () = { a = 1; b = 2 } [@@tail_mod_cons]
        let tmc_c1 () = Some (1 :: []) [@@tail_mod_cons]
        let tmc_c2 x = Some (id x :: []) [@@tail_mod_cons]
        let tmc_c3 x = Some (1 :: (id x :: [])) [@@tail_mod_cons]
        let tmc_c4 x = Some (Some (id x)) [@@tail_mod_cons]
        let tmc_if1 c x = Some (if c then id x else 0) [@@tail_mod_cons]
        let tmc_if2 c x = Some (if c then 0 else id x) [@@tail_mod_cons]
        let tmc_if3 c = Some (if c then ()) [@@tail_mod_cons]
        let tmc_m1 (g : int gadt_t option) =
          Some (match g with | Some GBool -> . | Some GInt -> 0 | None -> id 1)
        [@@tail_mod_cons]
        let tmc_m2 (g : int gadt_t option) =
          Some (match g with | Some GInt -> 1 | None -> 0 | Some GBool -> .)
        [@@tail_mod_cons]
        ",
        &all_w,
        None,
    )?;

    for bad_src in [
        "type bad_cn = ( :: )\nlet f (x : bad_cn) = match x with a :: b -> 0\n",
        "type bad_cu = ( :: ) of int\nlet f (x : bad_cu) = match x with a :: b -> 0\n",
        "type bad_cn = ( :: )\nlet v : bad_cn = 1 :: 2\n",
        "type bad_cu = ( :: ) of int\nlet v : bad_cu = 1 :: 2\n",
    ] {
        check(
            run_impl(bad_src).is_err(),
            "malformed custom ( :: ) arity rejected in pattern and expression",
        )?;
    }
    Ok(())
}

/// Exercises `is_custom_list_variant_ty` and `lower_construct_norm_pat` fallback arms in `patterns.rs`.
///
/// # Errors
/// Returns [`OlangError`] on parse failure.
fn verify_patterns_custom_list_edge_cases() -> OlangResult<()> {
    let (parsed, sm) = parse_implementation_with_source_map(
        Path::new("pat_clist.ml"),
        "let f x = match x with | [] -> 1 | a :: b -> 2 | _ -> 3",
    )?;
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    let mut syms = SymbolTable::new();
    bootstrap_prelude(&mut arena, &mut env);
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let triple_ty = arena.alloc(Ty::Tuple(vec![
        (None, int_ty),
        (None, int_ty),
        (None, int_ty),
    ]));

    let unreg_ty = arena.alloc(Ty::Constr {
        stamp: StampId::new(777_777),
        display_name: String::from("unreg"),
        args: Vec::new(),
    });
    let mut body = ModuleSigBody::default();
    let abs_st =
        register_sig_type_item(&mut arena, &mut body, "abs_l", None, SemTypeKind::Abstract);
    let abs_ty = arena.alloc(Ty::Constr {
        stamp: abs_st,
        display_name: String::from("abs_l"),
        args: Vec::new(),
    });
    let mk_var_ty = |arena: &mut TypeArena,
                     body: &mut ModuleSigBody,
                     nm: &str,
                     cname: &str,
                     pay: CtorPayload| {
        let st = arena.fresh_stamp();
        let ci = CtorInfo {
            name: cname.to_owned(),
            owner_stamp: st,
            owner_name: nm.to_owned(),
            universal_vars: Vec::new(),
            existential_vars: Vec::new(),
            payload: pay,
            ret_args: Vec::new(),
            gadt_flag: GadtFlag::StandardAdt,
            runtime_tag: 0,
        };
        let reg_st = register_sig_type_item(arena, body, nm, None, SemTypeKind::Variant(vec![ci]));
        arena.alloc(Ty::Constr {
            stamp: reg_st,
            display_name: nm.to_owned(),
            args: Vec::new(),
        })
    };
    let nonlist_ty = mk_var_ty(
        &mut arena,
        &mut body,
        "nonlist_v",
        "OnlyFoo",
        CtorPayload::Nullary,
    );
    let unary_cons_ty = mk_var_ty(
        &mut arena,
        &mut body,
        "ucons_v",
        "( :: )",
        CtorPayload::Tuple(vec![int_ty]),
    );
    let triple_cons_ty = mk_var_ty(
        &mut arena,
        &mut body,
        "tcons_v",
        "( :: )",
        CtorPayload::Tuple(vec![triple_ty]),
    );

    let ran = if let Some(&first_item) = parsed.items.first()
        && let StructItem::Value { bindings, .. } = &parsed.arena.get(first_item)?.kind
        && let Some(b) = bindings.first()
        && let Expr::Match { arms, .. } = &parsed.arena.get(b.expr)?.kind
    {
        let mut tc = TypeChecker::new(&parsed.arena, &sm, &mut arena, &mut env, &mut syms);
        for scr_ty in [unreg_ty, abs_ty, nonlist_ty, unary_cons_ty, triple_cons_ty] {
            let _ = analyze_match_arms(&mut tc, scr_ty, arms, b.span);
        }
        true
    } else {
        false
    };
    check(
        ran,
        "verify_patterns_custom_list_edge_cases executed analyze_match_arms",
    )
}

/// Covers Phase 5 corpus fixes: optional erasure across parameterized aliases, `include M` functor
/// stamp remapping, `ModArrow` <-> `(module S with ...) -> ...` unification, and `Ty::Poly` schemes.
///
/// # Errors
/// Returns [`OlangError`] on unexpected semantic failure.
#[test]
fn optional_erasure_functor_include_and_mod_arrow_corpus_fixes_covered() -> OlangResult<()> {
    let src = r#"
type 'a shr = 'a -> 'a
type _ fun_repr =
  | Fun_int : int -> (int -> int) fun_repr
let rec gadt_via_alias : type f. f fun_repr shr = function
  | Fun_int n -> Fun_int (n + 1)
let rec gadt_fun_via_alias : type f. f fun_repr shr = fun r ->
  match r with
  | Fun_int n -> Fun_int (n + 2)
let bytes ?shrink ?(step = 1) (x : string) =
  let _ = (shrink, step) in
  x
let make ?(shrink : 'a shr option) (x : 'a) =
  match shrink with Some s -> s x | None -> x
let partial_keep (f : ?step:int -> string -> string) = f "hi"
let r1 = make ~shrink:bytes "ok"
let r2 = partial_keep bytes
let r3 = make ~shrink:(fun s -> s) "fn"
type poly_handler = { handler : 'a. 'a -> 'a }
let mk_poly_pun1 () =
  let handler x = x in
  { handler }
let mk_poly_pun2 () =
  let handler : 'a. 'a -> 'a = fun x -> x in
  { handler }

module type S_MON = sig
  type 'a t
  val return : 'a -> 'a t
end
module type EXT_MON = sig
  type 'a t
  val return : 'a -> 'a t
  val map_id : 'a t -> 'a t
end
module Wrap : sig
  module Extend (M : S_MON) : EXT_MON with type 'a t = 'a M.t
  module Curried (M : S_MON) (N : S_MON) : sig type 'a u = 'a M.t end
end = struct
  module Extend (M : S_MON) = struct
    include M
    let map_id x = x
  end
  module Curried (M : S_MON) (N : S_MON) = struct
    let _ = N.return
    type 'a u = 'a M.t
  end
end

module type NUMBER = sig
  type t
  val zero : t
end
let num_towards (type a) (module Num : NUMBER with type t = a) (x : a) =
  let _ = Num.zero in
  x
let only_in_mod (type a) (module Num : NUMBER with type t = a) =
  let _ = Num.zero in
  0
let as_pkg_left : ((module NUMBER with type t = int) -> int -> int) = num_towards
let use_pkg_right (f : (module NUMBER with type t = int) -> int -> int) =
  let same = if true then num_towards else f in
  same

module Comp : sig
  val ( << ) : 'a 'b 'c. ('b -> 'c) -> ('a -> 'b) -> 'a -> 'c
end = struct
  let ( << ) f g x = f (g x)
end
"#;
    run_impl(src)?;

    let bad_opt_src = "let one_opt ?(a = 1) = a\nlet bad : int -> int = one_opt\n";
    check(
        run_impl(bad_opt_src).is_err(),
        "single-parameter ?a:int -> int must not erase its final parameter",
    )?;

    exercise_arena_optional_erasure_and_poly_skolem_edges()?;
    exercise_mod_arrow_sig_map_remap_and_cross_unify_edges()
}

/// Directly exercises [`TypeArena::erase_unmatched_leading_optionals`], [`TypeArena::skolemize_poly_check`],
/// and `check_scheme_instance` on overlapping/disjoint `Ty::Poly` schemes and out-of-bounds handles.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_arena_optional_erasure_and_poly_skolem_edges() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let oob = TypeId::new(999_999);
    let lbl_a = LabelIdent::new("a")?;
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let int_to_int = arena.alloc(Ty::Arrow {
        label: ParamLabel::Nolabel,
        domain: int_ty,
        codomain: int_ty,
    });
    check(
        arena.expand_all_top_aliases(oob) == oob
            && !arena.arrow_spine_has_optional_label(oob, &lbl_a)
            && arena.erase_unmatched_leading_optionals(int_to_int, oob) == (int_to_int, 0)
            && arena.erase_unmatched_leading_optionals(oob, int_to_int) == (oob, 0),
        "OOB TypeId fallbacks in optional erasure helpers",
    )?;

    let empty_sig = arena.alloc_sig(SemSig::Structure(Box::default()));
    let mod_cod = arena.alloc(Ty::ModArrow {
        param_name: None,
        param_stamp: StampId::new(901),
        sig_id: empty_sig,
        codomain: int_ty,
    });
    let opt_then_mod = arena.alloc(Ty::Arrow {
        label: ParamLabel::Optional(lbl_a),
        domain: int_ty,
        codomain: mod_cod,
    });
    let alias_st = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp: alias_st,
        display_name: String::from("opt_mod_alias"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(opt_then_mod),
        kind: SemTypeKind::Alias(opt_then_mod),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let alias_con = arena.alloc(Ty::Constr {
        stamp: alias_st,
        display_name: String::from("opt_mod_alias"),
        args: Vec::new(),
    });
    check(
        arena.erase_unmatched_leading_optionals(alias_con, int_to_int) == (mod_cod, 1),
        "optional arrow with ModArrow codomain behind manifest alias erases cleanly",
    )?;

    let (v1, v1_ty) = arena.fresh_var(TypeLevel::ROOT);
    let (v2, v2_ty) = arena.fresh_var(TypeLevel::ROOT);
    let pair_ty = arena.alloc(Ty::Tuple(vec![(None, v1_ty), (None, v2_ty)]));
    let inner_poly = arena.alloc(Ty::Poly(TypeScheme {
        vars: vec![v1, v2],
        body: pair_ty,
    }));
    let overlap_scheme = TypeScheme {
        vars: vec![v1],
        body: inner_poly,
    };
    let mono_poly = TypeScheme::mono(arena.alloc(Ty::Poly(TypeScheme::mono(int_ty))));
    let _ = arena.skolemize_poly_check(&overlap_scheme)?;
    check(
        arena.skolemize_poly_check(&mono_poly)? == int_ty,
        "mono Ty::Poly skolemizes to underlying body",
    )?;

    let (parsed, sm) = parse_implementation_with_source_map(Path::new("p.ml"), "let x = 1")?;
    let mut env = LexicalEnv::new();
    let mut syms = SymbolTable::new();
    let mut b_impl = ModuleSigBody::default();
    b_impl.values.insert(
        String::from("v"),
        olang_sema::types::SigValueEntry {
            scheme: overlap_scheme,
            symbol_id: None,
        },
    );
    let s_impl = arena.alloc_sig(SemSig::Structure(Box::new(b_impl)));
    let mut tc = TypeChecker::new(&parsed.arena, &sm, &mut arena, &mut env, &mut syms);
    let _ = check_sig_subsumption(
        &mut tc,
        s_impl,
        s_impl,
        SourceSpan::from_ordered(ByteOffset::new(0), 0),
    )?;
    Ok(())
}

/// Builds a synthetic structure [`olang_sema::types::SigId`] and stamp substitution map exercising
/// all guard and rewrite arms of [`remap_reexported_functor_param_types`] and [`map_mod_arrow_sig_types`].
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `int_ty` - `int` [`TypeId`].
///
/// # Returns
/// Pair `(s_body, subst)`.
fn build_mod_arrow_remap_fixture_sig(
    arena: &mut TypeArena,
    int_ty: TypeId,
) -> (olang_sema::types::SigId, BTreeMap<StampId, TypeId>) {
    let st_abs_keep = register_sig_type_item(
        arena,
        &mut ModuleSigBody::default(),
        "keep",
        None,
        SemTypeKind::Abstract,
    );
    let st_abs_src = arena.fresh_stamp();
    let st_abs_dst = arena.fresh_stamp();
    let st_arity_bad = arena.fresh_stamp();
    let st_man_alias = arena.fresh_stamp();
    let st_man_abs = arena.fresh_stamp();
    for (st, params, man, kind) in [
        (st_abs_src, vec![], None, SemTypeKind::Abstract),
        (st_abs_dst, vec![], None, SemTypeKind::Abstract),
        (
            st_arity_bad,
            vec![TypeArena::new().fresh_var(TypeLevel::ROOT).0],
            None,
            SemTypeKind::Abstract,
        ),
        (
            st_man_alias,
            vec![],
            Some(int_ty),
            SemTypeKind::Alias(int_ty),
        ),
        (st_man_abs, vec![], Some(int_ty), SemTypeKind::Abstract),
    ] {
        arena.register_type_decl(TypeDeclInfo {
            stamp: st,
            display_name: String::from("t"),
            param_vars: params,
            variances: Vec::new(),
            injectivities: Vec::new(),
            manifest: man,
            kind,
            private_flag: PrivateFlag::Public,
            unboxed: UnboxedFlag::Boxed,
            local_scope_depth: None,
        });
    }
    let mut body = ModuleSigBody::default();
    for (nm, st) in [
        ("unreg", StampId::new(888_888)),
        ("keep", st_abs_keep),
        ("prim_sub", st_abs_keep),
        ("args_sub", st_abs_src),
        ("arity_sub", st_arity_bad),
        ("ok_sub", st_abs_dst),
        ("man_alias", st_man_alias),
        ("man_abs", st_man_abs),
    ] {
        body.types.insert(String::from(nm), st);
        body.ordered_items
            .push(SigOrderedItem::Type(String::from(nm), st));
    }
    body.values.insert(
        String::from("v"),
        olang_sema::types::SigValueEntry {
            scheme: TypeScheme::mono(int_ty),
            symbol_id: None,
        },
    );
    body.ordered_items
        .push(SigOrderedItem::Value(String::from("v")));
    let s_body = arena.alloc_sig(SemSig::Structure(Box::new(body)));
    let dst_con = arena.alloc(Ty::Constr {
        stamp: st_abs_dst,
        display_name: String::from("t"),
        args: Vec::new(),
    });
    let args_con = arena.alloc(Ty::Constr {
        stamp: st_abs_dst,
        display_name: String::from("t"),
        args: vec![int_ty],
    });
    let subst = BTreeMap::from([
        (st_abs_keep, int_ty),
        (st_abs_src, args_con),
        (st_arity_bad, dst_con),
        (st_abs_dst, dst_con),
    ]);
    (s_body, subst)
}

/// Directly exercises [`remap_reexported_functor_param_types`], [`map_mod_arrow_sig_types`],
/// `substitute_mod_arrow`, `collect_mod_arrow_polarities`, and `unify_cross_arrow_or_mismatch` edge branches.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_mod_arrow_sig_map_remap_and_cross_unify_edges() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let oob_ty = TypeId::new(999_999);
    let oob_sig = olang_sema::types::SigId::new(999_999);
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let bool_ty = arena.alloc(Ty::Prim(PrimTy::Bool));
    let (_, tv1) = arena.fresh_var(TypeLevel::new(2));
    let empty_sig = arena.alloc_sig(SemSig::Structure(Box::default()));
    let func_sig = arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Unit,
        result: empty_sig,
    });
    let (s_body, subst) = build_mod_arrow_remap_fixture_sig(&mut arena, int_ty);
    check(
        remap_reexported_functor_param_types(&mut arena, oob_sig, &subst) == oob_sig
            && remap_reexported_functor_param_types(&mut arena, func_sig, &subst) == func_sig
            && remap_reexported_functor_param_types(&mut arena, s_body, &subst) != s_body,
        "remap_reexported_functor_param_types covered all guard and remap arms",
    )?;
    check(
        map_mod_arrow_sig_types(&mut arena, oob_sig, &mut |_, t| Ok(t)).is_err()
            && map_mod_arrow_sig_types(&mut arena, func_sig, &mut |_, t| Ok(t))? == func_sig
            && map_mod_arrow_sig_types(&mut arena, s_body, &mut |_, t| Ok(t))? == s_body
            && map_mod_arrow_sig_types(&mut arena, s_body, &mut |_, _| {
                Err(OlangError::InvalidDomainValue {
                    type_name: "test",
                    rejected_value: String::from("e"),
                    constraint: "test",
                })
            })
            .is_err()
            && map_mod_arrow_sig_types(&mut arena, s_body, &mut |_, _| Ok(bool_ty))? != s_body,
        "map_mod_arrow_sig_types covered OOB, Functor, unchanged, callback Err, and changed Alias/Abstract arms",
    )?;
    exercise_mod_arrow_subst_and_polarity_errors(
        &mut arena,
        (s_body, empty_sig, oob_sig),
        (int_ty, tv1, oob_ty),
    )
}

/// Covers remaining error and fallback paths in `map_mod_arrow_sig_types`, `substitute_mod_arrow`,
/// `unskolemize_mod_arrow`, and `collect_mod_arrow_polarities`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `sigs` - Triple `(s_body, empty_sig, oob_sig)`.
/// * `tys` - Triple `(int_ty, tv1, oob_ty)`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_mod_arrow_subst_and_polarity_errors(
    arena: &mut TypeArena,
    sigs: (
        olang_sema::types::SigId,
        olang_sema::types::SigId,
        olang_sema::types::SigId,
    ),
    tys: (TypeId, TypeId, TypeId),
) -> OlangResult<()> {
    let (s_body, empty_sig, oob_sig) = sigs;
    let (int_ty, tv1, oob_ty) = tys;
    let bool_ty = arena.alloc(Ty::Prim(PrimTy::Bool));
    let SemSig::Structure(mut bad_val_body) = arena.get_sig(s_body)?.clone() else {
        return Ok(());
    };
    bad_val_body.values.insert(
        String::from("bad_v"),
        olang_sema::types::SigValueEntry {
            scheme: TypeScheme::mono(oob_ty),
            symbol_id: None,
        },
    );
    let bad_val_sig = arena.alloc_sig(SemSig::Structure(bad_val_body));
    check(
        map_mod_arrow_sig_types(arena, bad_val_sig, &mut |_, t| {
            if t == oob_ty {
                Err(OlangError::InvalidDomainValue {
                    type_name: "t",
                    rejected_value: String::from("oob"),
                    constraint: "t",
                })
            } else {
                Ok(t)
            }
        })
        .is_err()
            && map_mod_arrow_sig_types(arena, bad_val_sig, &mut |_, t| {
                Ok(if t == oob_ty { oob_ty } else { bool_ty })
            })
            .is_err(),
        "map_mod_arrow_sig_types propagates value callback Err and rewrite_body_stamps Err",
    )?;
    let ma_bad_val = arena.alloc(Ty::ModArrow {
        param_name: None,
        param_stamp: StampId::new(906),
        sig_id: bad_val_sig,
        codomain: int_ty,
    });
    check(
        generalize(
            arena,
            ma_bad_val,
            TypeLevel::ROOT,
            Expansiveness::NonExpansive,
        )
        .is_err(),
        "collect_mod_arrow_polarities propagates OOB value scheme Err",
    )?;

    let mk_ma = |ar: &mut TypeArena, ps: u32, sid: olang_sema::types::SigId, cod: TypeId| {
        ar.alloc(Ty::ModArrow {
            param_name: None,
            param_stamp: StampId::new(ps),
            sig_id: sid,
            codomain: cod,
        })
    };
    let ma_ok = mk_ma(arena, 902, empty_sig, int_ty);
    let ma_oob_sig = mk_ma(arena, 903, oob_sig, tv1);
    let ma_oob_cod = mk_ma(arena, 904, empty_sig, oob_ty);
    let mut oob_man_body = ModuleSigBody::default();
    let st_oob_man = register_sig_type_item(
        arena,
        &mut oob_man_body,
        "t",
        Some(oob_ty),
        SemTypeKind::Abstract,
    );
    let _ = st_oob_man;
    let sig_oob_man = arena.alloc_sig(SemSig::Structure(Box::new(oob_man_body)));
    let ma_oob_man = mk_ma(arena, 905, sig_oob_man, int_ty);
    exercise_mod_arrow_cross_unify_errors(
        arena,
        (ma_ok, ma_oob_sig, ma_oob_cod, ma_oob_man),
        int_ty,
        oob_sig,
    )
}

/// Covers `substitute_mod_arrow`, `unskolemize_mod_arrow`, `collect_mod_arrow_polarities`, and
/// `unify_cross_arrow_or_mismatch` error/mismatch paths.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `mas` - Quadruple `(ma_ok, ma_oob_sig, ma_oob_cod, ma_oob_man)`.
/// * `int_ty` - `int` [`TypeId`].
/// * `oob_sig` - Out-of-bounds [`olang_sema::types::SigId`].
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_mod_arrow_cross_unify_errors(
    arena: &mut TypeArena,
    mas: (TypeId, TypeId, TypeId, TypeId),
    int_ty: TypeId,
    oob_sig: olang_sema::types::SigId,
) -> OlangResult<()> {
    let (ma_ok, ma_oob_sig, ma_oob_cod, ma_oob_man) = mas;
    let (pv, _) = arena.fresh_var(TypeLevel::ROOT);
    let st_zero_alias = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp: st_zero_alias,
        display_name: String::from("ma0"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(ma_ok),
        kind: SemTypeKind::Alias(ma_ok),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    check(
        arena.expand_manifest(st_zero_alias, &[])?.is_some()
            && arena
                .skolemize_poly_check(&TypeScheme {
                    vars: vec![pv],
                    body: ma_oob_sig,
                })
                .is_err()
            && arena
                .skolemize_poly_check(&TypeScheme {
                    vars: vec![pv],
                    body: ma_oob_cod,
                })
                .is_err()
            && arena
                .unskolemize_locally_abstract(ma_oob_sig, 0, TypeLevel::ROOT)
                .is_err()
            && arena
                .unskolemize_locally_abstract(ma_oob_cod, 0, TypeLevel::ROOT)
                .is_err()
            && generalize(
                arena,
                ma_oob_sig,
                TypeLevel::ROOT,
                Expansiveness::NonExpansive,
            )
            .is_ok()
            && generalize(
                arena,
                ma_oob_man,
                TypeLevel::ROOT,
                Expansiveness::NonExpansive,
            )
            .is_err(),
        "substitute_mod_arrow, unskolemize_mod_arrow, and collect_mod_arrow_polarities error branches",
    )?;

    let int_arr = arena.alloc(Ty::Arrow {
        label: ParamLabel::Nolabel,
        domain: int_ty,
        codomain: int_ty,
    });
    let lbl_arr = arena.alloc(Ty::Arrow {
        label: ParamLabel::Labeled(LabelIdent::new("x")?),
        domain: int_ty,
        codomain: int_ty,
    });
    let bad_pkg = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: oob_sig,
        constraints: vec![(String::from("t"), int_ty)],
    });
    let bad_pkg_arr = arena.alloc(Ty::Arrow {
        label: ParamLabel::Nolabel,
        domain: bad_pkg,
        codomain: int_ty,
    });
    let site = dummy_site();
    for (lhs, rhs) in [
        (ma_ok, int_arr),
        (int_arr, ma_ok),
        (ma_ok, lbl_arr),
        (ma_ok, bad_pkg_arr),
        (bad_pkg_arr, ma_ok),
    ] {
        check(
            unify(arena, lhs, rhs, UnifyMode::Standard, &site).is_err(),
            "unify_cross_arrow_or_mismatch error/mismatch arms",
        )?;
    }
    Ok(())
}

/// Covers [`TypeArena::expand_all_top_aliases`] on abstract nominal constructors and
/// OCaml 5.5 higher-rank polymorphic record-field punning (`{ poly_id }`).
///
/// # Errors
/// Returns [`OlangError`] if nominal alias stopping or polymorphic record punning fails.
#[test]
fn expand_top_aliases_abstract_stop_and_poly_record_punning() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let abstract_constr = arena.alloc(Ty::Constr {
        stamp: StampId::new(77_777),
        display_name: String::from("abstract_t"),
        args: Vec::new(),
    });
    let alias_stamp = StampId::new(77_778);
    arena.register_type_decl(TypeDeclInfo {
        stamp: alias_stamp,
        display_name: String::from("alias_to_abstract"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(abstract_constr),
        kind: SemTypeKind::Alias(abstract_constr),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let top_alias = arena.alloc(Ty::Constr {
        stamp: alias_stamp,
        display_name: String::from("alias_to_abstract"),
        args: Vec::new(),
    });
    check(
        arena.expand_all_top_aliases(top_alias) == abstract_constr,
        "expand_all_top_aliases unfolds manifest alias and stops cleanly at abstract Ty::Constr",
    )?;

    let src = concat!(
        "type mono_box = { poly_id : int -> int }\n",
        "type poly_box = { keep_id : 'a. 'a -> 'a }\n",
        "let mk_mono (poly_id : 'a. 'a -> 'a) : mono_box = { poly_id }\n",
        "let mk_poly (keep_id : 'a. 'a -> 'a) : poly_box = { keep_id }\n",
    );
    let typed = check_implementation(Path::new("poly_pun.ml"), src, &SemaConfig::default(), None)?;
    check(
        typed.sig_body.values.contains_key("mk_mono")
            && typed.sig_body.values.contains_key("mk_poly"),
        "OCaml 5.5 higher-rank polymorphic parameter punning in record literals type-checked",
    )
}
