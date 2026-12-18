// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Targeted 100% function, line, and branch coverage suite for `rows`, `types`, `unify`, `gadts`, and `ocaml55_typing`.
//!
//! SPEC: specs/02-language-spec.md#type-inference-and-checking
//! SPEC: specs/02-language-spec.md#pattern-matching-exhaustiveness

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_sema::{
    SemaConfig, check_implementation,
    gadts::{is_type_provably_empty, resolve_non_private_aliases, verify_refutation_clause},
    types::{
        AtomicFieldFlag, CtorInfo, CtorPayload, Expansiveness, FieldInfo, GadtFlag, ModuleSigBody,
        ObjRowState, PolyRowState, PolyTagSpec, PrimTy, SemSig, SemTypeKind, SigValueEntry,
        SkolemOrigin, Ty, TypeArena, TypeDeclInfo, TypeId, TypeScheme, TypeVarState, UnboxedFlag,
    },
    unify::{UnifyMode, UnifySite, classify_value_expansiveness, unify},
};
use olang_syntax::{
    ast::{
        AstArena, ClosedFlag, Constant, ConstructorHead, Expr, InjectivityFlag, MutableFlag,
        PolyVariantKind, PresenceFlag, PrivateFlag, QualIdent, RecordExprField, Variance,
    },
    source_map::SourceMap,
};
use olang_types::{
    compiler::{ExternalTypeTag, LowerIdent, StampId, TypeLevel, UpperIdent},
    span::{ByteOffset, SourceSpan},
};

/// Non-panicking boolean assertion helper for coverage tests.
///
/// # Arguments
/// * `cond` - Condition expected to hold.
/// * `msg` - Failure diagnostic message.
///
/// # Errors
/// Returns [`OlangError::PatternCheck`] when `cond` is `false`.
fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::PatternCheck {
            file: PathBuf::from("sema_cov_core_kernel.ml"),
            line: 1,
            column: 1,
            reason: msg.to_owned(),
        })
    }
}

/// Default [`UnifySite`] for direct [`TypeArena`] unification tests.
///
/// # Returns
/// [`UnifySite`] at line 1, column 1.
fn test_site() -> UnifySite {
    UnifySite {
        file: PathBuf::from("sema_cov_core_kernel.ml"),
        line: 1,
        column: 1,
    }
}

/// Covers 31-bit polymorphic-variant tag hash collisions, empty synthetic tags, and `reconcile_row_tails` errors in `rows.rs`.
///
/// # Errors
/// Returns [`OlangError`] if any expected row unification outcome mismatches.
#[test]
fn rows_tag_hash_collision_and_tail_reconcile_edges() -> OlangResult<()> {
    let cfg = SemaConfig::default();
    let collision_res = check_implementation(
        Path::new("pv_collision.ml"),
        "let collide b = if b then `TamAgE else `ThalAa\n",
        &cfg,
        None,
    );
    ensure(
        collision_res.is_err(),
        "31-bit hash collision (`TamAgE vs `ThalAa) must be rejected",
    )?;

    let mut arena = TypeArena::new();
    let site = test_site();
    let mut tags_empty = BTreeMap::new();
    tags_empty.insert(String::new(), PolyTagSpec::Nullary);
    let (_, row_a) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: tags_empty.clone(),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, row_b) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: tags_empty,
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    unify(&mut arena, row_a, row_b, UnifyMode::Standard, &site)?;

    let (_, bad_tail_a) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: BTreeMap::new(),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (bad_id_b, bad_tail_b) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: BTreeMap::new(),
        gt_tags: BTreeSet::new(),
        row_tail: Some(TypeId::new(999_999)),
        link: None,
        level: TypeLevel::ROOT,
    });
    arena.set_poly_row(
        bad_id_b,
        PolyRowState {
            kind: PolyVariantKind::Open,
            tags: BTreeMap::new(),
            gt_tags: BTreeSet::new(),
            row_tail: Some(TypeId::new(999_999)),
            link: None,
            level: TypeLevel::ROOT,
        },
    )?;
    ensure(
        unify(
            &mut arena,
            bad_tail_a,
            bad_tail_b,
            UnifyMode::Standard,
            &site,
        )
        .is_err(),
        "out-of-bounds merged row_tail must propagate error",
    )
}

/// Covers `ModuleSigBody` candidate lookups in `types.rs`.
///
/// # Errors
/// Returns [`OlangError`] if candidate lookup invariants fail.
#[test]
fn types_sig_body_candidate_lookups() -> OlangResult<()> {
    let mut body = ModuleSigBody::default();
    body.ctor_candidates.insert(String::from("C"), Vec::new());
    ensure(
        body.lookup_ctor_candidates("C").is_empty(),
        "empty ctor stack",
    )?;
    body.ctor_candidates.insert(
        String::from("C"),
        vec![CtorInfo {
            name: String::from("C"),
            owner_stamp: StampId::new(10),
            owner_name: String::from("t"),
            universal_vars: Vec::new(),
            existential_vars: Vec::new(),
            payload: CtorPayload::Nullary,
            ret_args: Vec::new(),
            gadt_flag: GadtFlag::StandardAdt,
            runtime_tag: 0,
        }],
    );
    ensure(
        body.lookup_ctor_candidates("C").len() == 1,
        "ctor stack without ctors map entry",
    )?;

    body.field_candidates.insert(String::from("f"), Vec::new());
    ensure(
        body.lookup_field_candidates("f").is_empty(),
        "empty field stack",
    )?;
    let mut arena = TypeArena::new();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    body.record_field(FieldInfo {
        name: String::from("f"),
        owner_stamp: StampId::new(11),
        owner_name: String::from("r"),
        type_params: Vec::new(),
        owner_args: Vec::new(),
        field_ty: int_ty,
        mutability: MutableFlag::Immutable,
        atomic: AtomicFieldFlag::Standard,
        slot_index: 0,
    });
    let _ = body.fields.remove("f");
    ensure(
        body.lookup_field_candidates("f").len() == 1,
        "field stack without fields map entry",
    )
}

/// Covers linked row allocation, `type_decls_map`, and `substitute_poly_row`/`substitute_obj_row` tail branches in `types.rs`.
///
/// # Errors
/// Returns [`OlangError`] if row substitution fails unexpectedly.
#[test]
fn types_linked_row_allocation_and_row_tail_substitution() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let (r0, poly_ty) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: BTreeMap::new(),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, linked_poly) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: BTreeMap::new(),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: Some(r0),
        level: TypeLevel::ROOT,
    });
    let (o0, obj_ty) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::new(),
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, linked_obj) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::new(),
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: Some(o0),
        level: TypeLevel::ROOT,
    });
    let (v, _) = arena.fresh_var(TypeLevel::ROOT);
    let _ = arena.instantiate(
        &TypeScheme {
            vars: vec![v],
            body: poly_ty,
        },
        TypeLevel::ROOT,
    )?;
    arena.set_poly_row(
        r0,
        PolyRowState {
            kind: PolyVariantKind::Open,
            tags: BTreeMap::new(),
            gt_tags: BTreeSet::new(),
            row_tail: Some(TypeId::new(999_999)),
            link: None,
            level: TypeLevel::ROOT,
        },
    )?;
    ensure(
        arena
            .instantiate(
                &TypeScheme {
                    vars: vec![v],
                    body: poly_ty,
                },
                TypeLevel::ROOT,
            )
            .is_err(),
        "OOB poly row_tail substitution must error",
    )?;
    arena.set_obj_row(
        o0,
        ObjRowState {
            methods: BTreeMap::new(),
            open_flag: ClosedFlag::Open,
            row_tail: None,
            link: None,
            level: TypeLevel::ROOT,
        },
    )?;
    let _ = arena.instantiate(
        &TypeScheme {
            vars: vec![v],
            body: obj_ty,
        },
        TypeLevel::ROOT,
    )?;
    ensure(
        linked_poly != linked_obj && arena.type_decls_map().is_empty(),
        "linked rows and type_decls_map",
    )
}

/// Covers `TypeArena::peel_head_type` OOB, skolem, poly, self-mapped var, and cyclic/wrong-arity constr arms.
///
/// # Errors
/// Returns [`OlangError`] if any `peel_head_type` result mismatches.
#[test]
fn types_peel_head_type_all_branches() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let oob = TypeId::new(888_888);
    ensure(arena.peel_head_type(oob) == oob, "peel OOB")?;

    let (sk1_id, sk1_ty) = arena.fresh_skolem("a", 1, SkolemOrigin::LocallyAbstract);
    ensure(
        arena.peel_head_type(sk1_ty) == sk1_ty,
        "peel unbound skolem",
    )?;
    arena.bind_skolem_equation(sk1_id.id, int_ty);
    ensure(arena.peel_head_type(sk1_ty) == int_ty, "peel bound skolem")?;
    let (sk2_id, sk2_ty) = arena.fresh_skolem("cyc", 1, SkolemOrigin::LocallyAbstract);
    arena.bind_skolem_equation(sk2_id.id, sk2_ty);
    ensure(arena.peel_head_type(sk2_ty) == sk2_ty, "peel cyclic skolem")?;

    let poly1 = arena.alloc(Ty::Poly(TypeScheme::mono(int_ty)));
    ensure(arena.peel_head_type(poly1) == int_ty, "peel poly")?;
    let (pv, pv_ty) = arena.fresh_var(TypeLevel::ROOT);
    let poly_cyc = arena.alloc(Ty::Poly(TypeScheme::mono(pv_ty)));
    arena.set_var_state(pv, TypeVarState::Link(poly_cyc))?;
    let _ = arena.peel_head_type(poly_cyc);

    let (id_pv, id_pv_ty) = arena.fresh_var(TypeLevel::ROOT);
    let id_stamp = StampId::new(500);
    arena.register_type_decl(TypeDeclInfo {
        stamp: id_stamp,
        display_name: String::from("id_a"),
        param_vars: vec![id_pv],
        variances: vec![Variance::Covariant],
        injectivities: vec![InjectivityFlag::NonInjective],
        manifest: Some(id_pv_ty),
        kind: SemTypeKind::Alias(id_pv_ty),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let self_app = arena.alloc(Ty::Constr {
        stamp: id_stamp,
        display_name: String::from("id_a"),
        args: vec![id_pv_ty],
    });
    ensure(
        arena.peel_head_type(self_app) == id_pv_ty,
        "peel self-mapped param",
    )?;

    let cyc_stamp = StampId::new(501);
    let cyc_con = arena.alloc(Ty::Constr {
        stamp: cyc_stamp,
        display_name: String::from("cyc_t"),
        args: Vec::new(),
    });
    arena.register_type_decl(TypeDeclInfo {
        stamp: cyc_stamp,
        display_name: String::from("cyc_t"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(cyc_con),
        kind: SemTypeKind::Alias(cyc_con),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let unk_con = arena.alloc(Ty::Constr {
        stamp: StampId::new(999),
        display_name: String::from("unk"),
        args: Vec::new(),
    });
    let bad_arity = arena.alloc(Ty::Constr {
        stamp: cyc_stamp,
        display_name: String::from("cyc_t"),
        args: vec![int_ty],
    });
    ensure(
        arena.peel_head_type(cyc_con) == cyc_con
            && arena.peel_head_type(unk_con) == unk_con
            && arena.peel_head_type(bad_arity) == bad_arity,
        "peel cyclic, unknown, and arity-mismatched constr",
    )
}

/// Covers `TypeArena::is_concrete_float` and `TypeArena::unskolemize_locally_abstract` OOB error propagation.
///
/// # Errors
/// Returns [`OlangError`] if any `is_concrete_float` or `unskolemize_locally_abstract` check fails.
#[test]
fn types_concrete_float_and_unskolemize_oob() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let float_ty = arena.alloc(Ty::Prim(PrimTy::Float));
    let oob = TypeId::new(888_888);

    let cyc_stamp = StampId::new(501);
    let cyc_con = arena.alloc(Ty::Constr {
        stamp: cyc_stamp,
        display_name: String::from("cyc_t"),
        args: Vec::new(),
    });
    arena.register_type_decl(TypeDeclInfo {
        stamp: cyc_stamp,
        display_name: String::from("cyc_t"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(cyc_con),
        kind: SemTypeKind::Alias(cyc_con),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let unk_con = arena.alloc(Ty::Constr {
        stamp: StampId::new(999),
        display_name: String::from("unk"),
        args: Vec::new(),
    });
    let builtin_float = arena.alloc(Ty::Constr {
        stamp: PrimTy::Float.builtin_stamp(),
        display_name: String::from("float"),
        args: Vec::new(),
    });
    let fa_stamp = StampId::new(502);
    arena.register_type_decl(TypeDeclInfo {
        stamp: fa_stamp,
        display_name: String::from("fa"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(float_ty),
        kind: SemTypeKind::Alias(float_ty),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let fa_good = arena.alloc(Ty::Constr {
        stamp: fa_stamp,
        display_name: String::from("fa"),
        args: Vec::new(),
    });
    let fa_extra = arena.alloc(Ty::Constr {
        stamp: fa_stamp,
        display_name: String::from("fa"),
        args: vec![int_ty],
    });
    ensure(
        arena.is_concrete_float(builtin_float)?
            && arena.is_concrete_float(fa_good)?
            && !arena.is_concrete_float(unk_con)?
            && !arena.is_concrete_float(cyc_con)?
            && !arena.is_concrete_float(fa_extra)?,
        "is_concrete_float branches",
    )?;

    let bad_tup = arena.alloc(Ty::Tuple(vec![(None, oob)]));
    let bad_con = arena.alloc(Ty::Constr {
        stamp: fa_stamp,
        display_name: String::from("fa"),
        args: vec![oob],
    });
    let empty_sig = arena.alloc_sig(SemSig::Structure(Box::default()));
    let bad_pkg = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: empty_sig,
        constraints: vec![(String::from("t"), oob)],
    });
    ensure(
        arena
            .unskolemize_locally_abstract(bad_tup, 1, TypeLevel::ROOT)
            .is_err()
            && arena
                .unskolemize_locally_abstract(bad_con, 1, TypeLevel::ROOT)
                .is_err()
            && arena
                .unskolemize_locally_abstract(bad_pkg, 1, TypeLevel::ROOT)
                .is_err(),
        "unskolemize OOB propagation",
    )
}

/// Covers `ModArrow` invariant parameter unification and `$anon` parameterized `Package` unification in `unify.rs`.
///
/// # Errors
/// Returns [`OlangError`] if unification expectations mismatch.
#[test]
fn unify_mod_arrow_and_parameterized_anon_package() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let site = test_site();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let mut narrow_body = ModuleSigBody::default();
    narrow_body.values.insert(
        String::from("x"),
        SigValueEntry {
            scheme: TypeScheme::mono(int_ty),
            symbol_id: None,
        },
    );
    let mut wide_body = narrow_body.clone();
    wide_body.values.insert(
        String::from("y"),
        SigValueEntry {
            scheme: TypeScheme::mono(int_ty),
            symbol_id: None,
        },
    );
    let narrow_sig = arena.alloc_sig(SemSig::Structure(Box::new(narrow_body)));
    let wide_sig = arena.alloc_sig(SemSig::Structure(Box::new(wide_body)));
    let ma1 = arena.alloc(Ty::ModArrow {
        param_name: None,
        param_stamp: StampId::new(600),
        sig_id: narrow_sig,
        codomain: int_ty,
    });
    let ma2 = arena.alloc(Ty::ModArrow {
        param_name: None,
        param_stamp: StampId::new(600),
        sig_id: narrow_sig,
        codomain: int_ty,
    });
    let ma_diff_p = arena.alloc(Ty::ModArrow {
        param_name: None,
        param_stamp: StampId::new(601),
        sig_id: narrow_sig,
        codomain: int_ty,
    });
    let ma_wide = arena.alloc(Ty::ModArrow {
        param_name: None,
        param_stamp: StampId::new(602),
        sig_id: wide_sig,
        codomain: int_ty,
    });
    unify(&mut arena, ma1, ma2, UnifyMode::Standard, &site)?;
    unify(&mut arena, ma1, ma_diff_p, UnifyMode::Standard, &site)?;
    ensure(
        unify(&mut arena, ma1, ma_wide, UnifyMode::Standard, &site).is_err(),
        "ModArrow invariant mismatch",
    )?;

    let (pv, _) = arena.fresh_var(TypeLevel::ROOT);
    let param_t = StampId::new(610);
    arena.register_type_decl(TypeDeclInfo {
        stamp: param_t,
        display_name: String::from("t"),
        param_vars: vec![pv],
        variances: vec![Variance::Invariant],
        injectivities: vec![InjectivityFlag::NonInjective],
        manifest: None,
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let mut impl_body = ModuleSigBody::default();
    impl_body.types.insert(String::from("t"), param_t);
    let impl_sig = arena.alloc_sig(SemSig::Structure(Box::new(impl_body)));
    let targ_sig = arena.alloc_sig(SemSig::Structure(Box::default()));
    let anon_pkg = arena.alloc(Ty::Package {
        sig_name: String::from("$anon"),
        sig_id: impl_sig,
        constraints: Vec::new(),
    });
    let targ_pkg = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: targ_sig,
        constraints: vec![(String::from("t"), int_ty)],
    });
    let _ = unify(&mut arena, anon_pkg, targ_pkg, UnifyMode::Standard, &site);
    Ok(())
}

/// Covers `classify_value_expansiveness` defensive fallback branches on synthetic `AstArena` record/constructor nodes.
///
/// # Errors
/// Returns [`OlangError`] if any defensive expansiveness classification mismatches.
#[test]
fn unify_classify_value_expansiveness_defensive_fallbacks() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let mut ast = AstArena::new();
    let sp = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    let one = ast.alloc(Expr::Constant(Constant::Unit), sp);
    let rec_e = ast.alloc(
        Expr::Record {
            base: None,
            fields: vec![RecordExprField {
                field: QualIdent {
                    module_path: None,
                    name: LowerIdent::new("f")?,
                },
                value: Some(one),
            }],
        },
        sp,
    );
    let nil_rec_ctor = ast.alloc(
        Expr::Construct {
            ctor: ConstructorHead::Nil,
            arg: Some(rec_e),
        },
        sp,
    );
    let named_rec_ctor = ast.alloc(
        Expr::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("Box")?,
            }),
            arg: Some(rec_e),
        },
        sp,
    );
    let open_stamp = StampId::new(620);
    arena.register_type_decl(TypeDeclInfo {
        stamp: open_stamp,
        display_name: String::from("open_t"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Open,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let ghost_con = arena.alloc(Ty::Constr {
        stamp: StampId::new(621),
        display_name: String::from("ghost"),
        args: Vec::new(),
    });
    let open_con = arena.alloc(Ty::Constr {
        stamp: open_stamp,
        display_name: String::from("open_t"),
        args: Vec::new(),
    });
    for mapped_ty in [None, Some(int_ty), Some(ghost_con), Some(open_con)] {
        let mut et = BTreeMap::new();
        if let Some(t) = mapped_ty {
            et.insert(rec_e, t);
            et.insert(named_rec_ctor, t);
        }
        ensure(
            classify_value_expansiveness(&ast, &arena, &et, rec_e)? == Expansiveness::Expansive
                && classify_value_expansiveness(&ast, &arena, &et, nil_rec_ctor)?
                    == Expansiveness::Expansive
                && classify_value_expansiveness(&ast, &arena, &et, named_rec_ctor)?
                    == Expansiveness::Expansive,
            "defensive record/inline-record expansiveness fallbacks",
        )?;
    }
    Ok(())
}

/// Covers OCaml surface value-restriction (`let open struct ...`, `let class`, `{ base () with ... }`) and `let <local> in` warnings.
///
/// # Errors
/// Returns [`OlangError`] if typechecking or expected warning diagnostics fail.
#[test]
fn surface_value_restriction_and_local_item_warnings() -> OlangResult<()> {
    let src = r"
module type S = sig end
module M : S = struct end
module F (X : S) = struct end
let mk_pkg () : (module S) = (module M : S)
type imm_r = { imm_f : int }
type 'a mut_r = { mutable mut_x : 'a list }
type 'a box_m = BoxM of 'a mut_r
type 'a box_i = BoxI of imm_r

let mk_imm () = { imm_f = 0 }
let v_rec_base = { (mk_imm ()) with imm_f = 1 }
let v_box_mut = BoxM { mut_x = [] }
let v_box_imm = BoxI { imm_f = 2 }
let v_cls = let class c = object end in []
let v_open_val_exp = let open struct let r = ref 0 end in []
let v_open_val_ok = let open struct let y = 1 let id z = z end in []
let v_open_eval_exp = let open struct ;; ignore (ref 0) end in []
let v_open_eval_ok = let open struct ;; () end in []
let v_open_sub_exp = let open struct module F2 (X : S) = struct end module Sub = struct let r = ref 0 end end in []
let v_open_inc_exp = let open struct open struct end include struct let r = ref 0 end end in []
let v_open_cls_exp = let open struct class c = object end end in []
let v_open_unpack_ok = let p = (module M : S) in let open (val p : S) in []
let v_open_unpack_exp = let open (val (mk_pkg ()) : S) in []
let v_open_app_exp = let open F(M) in []

let local_warn_cases =
  let module _ = struct end in
  let module UsedM = struct let k = 1 end in
  let module UnusedM = struct end in
  let exception UsedExn in
  let exception UnusedExn in
  let _ = UsedExn in
  let type _quiet_t = int in
  let type used_alias = int in
  let type unused_alias = int in
  let type loc_rec = { used_rf : int; unused_rf : int; _ok_rf : int } in
  let get_rf (r : loc_rec) = r.used_rf in
  let _ = get_rf { used_rf = UsedM.k; unused_rf = 2; _ok_rf = (3 : used_alias) } in
  0
";
    let mut warn_cfg = SemaConfig::default();
    warn_cfg.warning_filters.apply_warning_spec("+A")?;
    let res = check_implementation(
        Path::new("surface_vr_and_local_warns.ml"),
        src,
        &warn_cfg,
        None,
    )?;
    let joined: String = res
        .warnings
        .iter()
        .map(|d| d.message.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    for expected in [
        "[W60] unused module UnusedM.",
        "[W38] unused exception UnusedExn.",
        "[W34] unused type unused_alias.",
        "[W69] unused record field unused_rf.",
    ] {
        ensure(
            joined.contains(expected),
            &format!("missing expected local-item warning {expected} in:\n{joined}"),
        )?;
    }
    Ok(())
}

/// Covers surface OCaml GADT refutation arms across records, tuples, polymorphic variants, `external` types, and nested empty variants.
///
/// # Errors
/// Returns [`OlangError`] if surface GADT refutation checking fails.
#[test]
fn gadts_surface_refutation_records_tuples_and_poly_variants() -> OlangResult<()> {
    let ml_src = r#"
type (_, _) eq = Refl : ('a, 'a) eq
type empty_v = (int, bool) eq
type _ g = GInt : int g | GBool : bool g
type ext_t = external "ext_gadt_test"

type r_gadt = { fg : int g }
let ref_rec (r : r_gadt) = match r with { fg = GInt } -> 1 | { fg = GBool } -> .

type r_tup = { t_plain : int * int; t_gadt : int * int g }
let ref_tup (r : r_tup) = match r with
  | { t_plain = _; t_gadt = (_, GInt) } -> 1
  | { t_plain = _; t_gadt = (_, GBool) } -> .

type r_pv = {
  pv_plain : [ `N | `S of int ];
  pv_empty : [ `Ok | `Dead of empty_v ];
}
let ref_pv1 (r : r_pv) = match r with
  | { pv_plain = _; pv_empty = `Ok } -> 1
  | { pv_plain = _; pv_empty = `Dead _ } -> .

type r_pv_g = { pvg : [ `N | `S of int g ] }
let ref_pv2 (r : r_pv_g) = match r with
  | { pvg = `N } -> 0
  | { pvg = `S GInt } -> 1
  | { pvg = `S GBool } -> .

type r_nested = { ext_f : ext_t; opt_e : empty_v option }
let ref_nested1 (r : r_nested) = match r with
  | { ext_f = _; opt_e = None } -> 0
  | { ext_f = _; opt_e = Some _ } -> .

type r_opt_g = { opt_g : int g option }
let ref_nested2 (r : r_opt_g) = match r with
  | { opt_g = None } -> 0
  | { opt_g = Some GInt } -> 1
  | { opt_g = Some GBool } -> .
"#;
    let _ = check_implementation(
        Path::new("gadt_refute_edges.ml"),
        ml_src,
        &SemaConfig::default(),
        None,
    )?;
    Ok(())
}

/// Covers direct GADT alias fuel bound and depth-25 tuple refutation in `gadts.rs`.
///
/// # Errors
/// Returns [`OlangError`] if direct GADT alias fuel or deep tuple refutation checks fail.
#[test]
fn gadts_direct_alias_fuel_and_deep_tuple_refutation() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let sm = SourceMap::new(Path::new("gadt_direct.ml"), "");
    let sp = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));

    let cyc_stamp = StampId::new(700);
    let cyc_ty = arena.alloc(Ty::Constr {
        stamp: cyc_stamp,
        display_name: String::from("cyc_a"),
        args: Vec::new(),
    });
    arena.register_type_decl(TypeDeclInfo {
        stamp: cyc_stamp,
        display_name: String::from("cyc_a"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(cyc_ty),
        kind: SemTypeKind::Alias(cyc_ty),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let resolved_cyc = resolve_non_private_aliases(&mut arena, cyc_ty)?;
    ensure(
        matches!(arena.get(resolved_cyc)?, Ty::Constr { stamp, .. } if *stamp == cyc_stamp)
            && !is_type_provably_empty(&mut arena, int_ty, 25)?,
        "alias fuel and depth > MAX_INHABIT_DEPTH",
    )?;

    let empty_stamp = StampId::new(701);
    arena.register_type_decl(TypeDeclInfo {
        stamp: empty_stamp,
        display_name: String::from("empty_v"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Variant(Vec::new()),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let empty_ty = arena.alloc(Ty::Constr {
        stamp: empty_stamp,
        display_name: String::from("empty_v"),
        args: Vec::new(),
    });
    let mut deep_tup = empty_ty;
    for _ in 0..25 {
        deep_tup = arena.alloc(Ty::Tuple(vec![(None, int_ty), (None, deep_tup)]));
    }
    verify_refutation_clause(&mut arena, deep_tup, &BTreeSet::new(), None, &sm, sp)
}

/// Registers empty variant `empty_v` and `type _ g = GInt : int g | GBool : bool g` in `arena`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `int_ty` - `int` [`TypeId`].
/// * `bool_ty` - `bool` [`TypeId`].
///
/// # Returns
/// Pair `(empty_v_ty, int_g_ty)`.
fn register_empty_and_int_bool_gadt(
    arena: &mut TypeArena,
    int_ty: TypeId,
    bool_ty: TypeId,
) -> (TypeId, TypeId) {
    let empty_stamp = StampId::new(701);
    arena.register_type_decl(TypeDeclInfo {
        stamp: empty_stamp,
        display_name: String::from("empty_v"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Variant(Vec::new()),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let empty_ty = arena.alloc(Ty::Constr {
        stamp: empty_stamp,
        display_name: String::from("empty_v"),
        args: Vec::new(),
    });
    let g_stamp = StampId::new(702);
    let (gpv, _) = arena.fresh_var(TypeLevel::ROOT);
    arena.register_type_decl(TypeDeclInfo {
        stamp: g_stamp,
        display_name: String::from("g"),
        param_vars: vec![gpv],
        variances: vec![Variance::Invariant],
        injectivities: vec![InjectivityFlag::Injective],
        manifest: None,
        kind: SemTypeKind::Variant(vec![
            CtorInfo {
                name: String::from("GInt"),
                owner_stamp: g_stamp,
                owner_name: String::from("g"),
                universal_vars: Vec::new(),
                existential_vars: Vec::new(),
                payload: CtorPayload::Nullary,
                ret_args: vec![int_ty],
                gadt_flag: GadtFlag::GeneralizedGadt,
                runtime_tag: 0,
            },
            CtorInfo {
                name: String::from("GBool"),
                owner_stamp: g_stamp,
                owner_name: String::from("g"),
                universal_vars: Vec::new(),
                existential_vars: Vec::new(),
                payload: CtorPayload::Nullary,
                ret_args: vec![bool_ty],
                gadt_flag: GadtFlag::GeneralizedGadt,
                runtime_tag: 1,
            },
        ]),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let int_g_ty = arena.alloc(Ty::Constr {
        stamp: g_stamp,
        display_name: String::from("g"),
        args: vec![int_ty],
    });
    (empty_ty, int_g_ty)
}

/// Covers `$inline_record` refutation and tuple constructor product rollback in `gadts.rs`.
///
/// # Errors
/// Returns [`OlangError`] if `$inline_record` or tuple product refutation fails.
#[test]
fn gadts_direct_inline_record_and_tuple_product() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let sm = SourceMap::new(Path::new("gadt_inl.ml"), "");
    let sp = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let bool_ty = arena.alloc(Ty::Prim(PrimTy::Bool));
    let (empty_ty, int_g_ty) = register_empty_and_int_bool_gadt(&mut arena, int_ty, bool_ty);
    let hold_stamp = StampId::new(703);
    arena.register_type_decl(TypeDeclInfo {
        stamp: hold_stamp,
        display_name: String::from("hold"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Variant(vec![
            CtorInfo {
                name: String::from("HEmpty"),
                owner_stamp: hold_stamp,
                owner_name: String::from("hold"),
                universal_vars: Vec::new(),
                existential_vars: Vec::new(),
                payload: CtorPayload::Tuple(vec![empty_ty]),
                ret_args: Vec::new(),
                gadt_flag: GadtFlag::StandardAdt,
                runtime_tag: 0,
            },
            CtorInfo {
                name: String::from("HGadt"),
                owner_stamp: hold_stamp,
                owner_name: String::from("hold"),
                universal_vars: Vec::new(),
                existential_vars: Vec::new(),
                payload: CtorPayload::Tuple(vec![int_g_ty]),
                ret_args: Vec::new(),
                gadt_flag: GadtFlag::StandardAdt,
                runtime_tag: 1,
            },
        ]),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let hold_ty = arena.alloc(Ty::Constr {
        stamp: hold_stamp,
        display_name: String::from("hold"),
        args: Vec::new(),
    });
    let prod_tup = arena.alloc(Ty::Tuple(vec![(None, hold_ty), (None, hold_ty)]));
    verify_refutation_clause(&mut arena, prod_tup, &BTreeSet::new(), None, &sm, sp)?;

    let inl_plain = arena.alloc(Ty::Constr {
        stamp: StampId::new(704),
        display_name: String::from("$inline_record"),
        args: vec![int_ty],
    });
    let inl_gadt = arena.alloc(Ty::Constr {
        stamp: StampId::new(705),
        display_name: String::from("$inline_record"),
        args: vec![int_g_ty],
    });
    let mut pv_empty_tags = BTreeMap::new();
    pv_empty_tags.insert(String::from("ADead"), PolyTagSpec::Single(empty_ty));
    pv_empty_tags.insert(String::from("Ok"), PolyTagSpec::Nullary);
    let mut pv_conj_tags = BTreeMap::new();
    pv_conj_tags.insert(String::from("Ok"), PolyTagSpec::Nullary);
    pv_conj_tags.insert(
        String::from("Conj"),
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Absent,
            payloads: vec![int_ty, int_g_ty],
        },
    );
    let (_, pv_with_empty) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Exact,
        tags: pv_empty_tags,
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, pv_with_conj) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Exact,
        tags: pv_conj_tags,
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let inl_tup = arena.alloc(Ty::Tuple(vec![(None, inl_plain), (None, pv_with_empty)]));
    verify_refutation_clause(&mut arena, inl_tup, &BTreeSet::new(), None, &sm, sp)?;
    let conj_tup = arena.alloc(Ty::Tuple(vec![(None, pv_with_conj), (None, int_ty)]));
    verify_refutation_clause(&mut arena, conj_tup, &BTreeSet::new(), None, &sm, sp)?;
    let inl_gadt_tup = arena.alloc(Ty::Tuple(vec![(None, inl_plain), (None, inl_gadt)]));
    verify_refutation_clause(&mut arena, inl_gadt_tup, &BTreeSet::new(), None, &sm, sp)
}

/// Covers closed/exact `PolyVariant` emptiness branches (empty row, conjunctive `Present`, conjunctive `Absent` dead/live) in `gadts.rs`.
///
/// # Errors
/// Returns [`OlangError`] if any closed `PolyVariant` emptiness check mismatches.
#[test]
fn gadts_closed_poly_variant_inhabitability_branches() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let empty_stamp = StampId::new(710);
    arena.register_type_decl(TypeDeclInfo {
        stamp: empty_stamp,
        display_name: String::from("empty_v"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Variant(Vec::new()),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let empty_ty = arena.alloc(Ty::Constr {
        stamp: empty_stamp,
        display_name: String::from("empty_v"),
        args: Vec::new(),
    });
    let _ = ExternalTypeTag::new("tag")?;

    let (_, pv_empty) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Exact,
        tags: BTreeMap::new(),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let mut tags_present = BTreeMap::new();
    tags_present.insert(
        String::from("A"),
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Present,
            payloads: vec![empty_ty],
        },
    );
    let (_, pv_present) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Exact,
        tags: tags_present,
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let mut tags_dead = BTreeMap::new();
    tags_dead.insert(String::from("S"), PolyTagSpec::Single(empty_ty));
    tags_dead.insert(
        String::from("C"),
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Absent,
            payloads: vec![empty_ty],
        },
    );
    let (_, pv_dead) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Exact,
        tags: tags_dead,
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let mut tags_live = BTreeMap::new();
    tags_live.insert(
        String::from("C"),
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Absent,
            payloads: vec![int_ty],
        },
    );
    let (_, pv_live) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Exact,
        tags: tags_live,
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    ensure(
        is_type_provably_empty(&mut arena, pv_empty, 0)?
            && !is_type_provably_empty(&mut arena, pv_present, 0)?
            && is_type_provably_empty(&mut arena, pv_dead, 0)?
            && !is_type_provably_empty(&mut arena, pv_live, 0)?,
        "closed PolyVariant emptiness variants",
    )
}
