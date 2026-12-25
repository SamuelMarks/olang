// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Row unification, GADT refutation, occurs-check, and generalization branch coverage.

use olang_error::OlangError;
use olang_error::OlangResult;
use olang_ports::fs::InMemoryFs;
use olang_sema::SemaConfig;
use olang_sema::check_implementation;
use olang_sema::checker::TypeChecker;
use olang_sema::cmi::format_sig_body_canonical;
use olang_sema::gadts::is_type_provably_empty;
use olang_sema::gadts::verify_refutation_clause;
use olang_sema::patterns::analyze_match_arms;
use olang_sema::resolve::LexicalEnv;
use olang_sema::resolve::SymbolTable;
use olang_sema::resolve::bootstrap_prelude;
use olang_sema::types::ClassInfo;
use olang_sema::types::Expansiveness;
use olang_sema::types::ModuleSigBody;
use olang_sema::types::ObjMethodEntry;
use olang_sema::types::ObjRowState;
use olang_sema::types::PolyRowState;
use olang_sema::types::PolyTagSpec;
use olang_sema::types::PrimTy;
use olang_sema::types::SemSig;
use olang_sema::types::SemTypeKind;
use olang_sema::types::SigOrderedItem;
use olang_sema::types::SkolemOrigin;
use olang_sema::types::Ty;
use olang_sema::types::TypeArena;
use olang_sema::types::TypeDeclInfo;
use olang_sema::types::TypeId;
use olang_sema::types::TypeScheme;
use olang_sema::types::TypeVarState;
use olang_sema::types::UnboxedFlag;
use olang_sema::types::WeakFlag;
use olang_sema::types::builtin_stamps;
use olang_sema::unify::UnifyMode;
use olang_sema::unify::UnifySite;
use olang_sema::unify::constructor_param_variance;
use olang_sema::unify::generalize;
use olang_sema::unify::skolem_occurs_in;
use olang_sema::unify::unify;
use olang_syntax::ast::ClosedFlag;
use olang_syntax::ast::Expr;
use olang_syntax::ast::InjectivityFlag;
use olang_syntax::ast::ParamLabel;
use olang_syntax::ast::PolyVariantKind;
use olang_syntax::ast::PresenceFlag;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::QualIdent;
use olang_syntax::ast::StructItem;
use olang_syntax::ast::Variance;
use olang_syntax::ast::VirtualFlag;
use olang_syntax::parser::parse_implementation_with_source_map;
use olang_syntax::source_map::SourceMap;
use olang_types::compiler::LowerIdent;
use olang_types::compiler::SkolemId;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeLevel;
use olang_types::span::ByteOffset;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::path::Path;
use std::path::PathBuf;

/// Non-panicking assertion helper for coverage tests.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
pub(super) fn run_impl(src: &str) -> OlangResult<()> {
    let _ = check_implementation(Path::new("final_cov.ml"), src, &SemaConfig::default(), None)?;
    Ok(())
}

/// Builds a synthetic [`UnifySite`] for direct arena/unifier tests.
///
/// # Returns
/// Synthetic [`UnifySite`].
pub(super) fn dummy_site() -> UnifySite {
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
pub(super) fn cmi_and_types_format_branches() -> OlangResult<()> {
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
pub(super) fn types_substitute_poly_row_branches() -> OlangResult<()> {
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
pub(super) fn patterns_and_resolve_edge_branches() -> OlangResult<()> {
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
pub(super) fn check_ghost_pattern_and_field_helpers() -> OlangResult<()> {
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
pub(super) fn gadts_refutation_and_escape_branches() -> OlangResult<()> {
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
pub(super) fn poly_and_obj_row_unification_branches() -> OlangResult<()> {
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
pub(super) fn check_poly_row_errors_and_conjunctive(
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
pub(super) fn check_obj_row_variants(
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
pub(super) fn check_obj_row_mixed_visibility(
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
pub(super) fn unify_skolem_occurs_and_generalize_branches() -> OlangResult<()> {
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
pub(super) fn check_unify_structural_mismatches(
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
pub(super) fn check_unify_constr_and_package_mismatches(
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
pub(super) fn check_weak_clamping_and_skolem_walks(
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
pub(super) fn check_generalize_and_variances(
    arena: &mut TypeArena,
    int_ty: TypeId,
) -> OlangResult<()> {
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
