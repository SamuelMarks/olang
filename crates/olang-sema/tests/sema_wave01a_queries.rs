// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Track `01A` unit tests for `TypeArena::peel_aliases_and_links`,
//! `TypedModule::expr_array_storage_kind`, and `TypedModule::expr_scalar_eq_hint`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_sema::{
    SemaConfig, TypedModule, check_implementation,
    types::{
        ObjRowState, PolyRowState, PrimTy, SemSig, SemTypeKind, SkolemInfo, SkolemOrigin, Ty,
        TypeArena, TypeDeclInfo, TypeId, TypeScheme, TypeVarState, UnboxedFlag, builtin_stamps,
    },
};
use olang_syntax::ast::{
    ClosedFlag, Expr, InjectivityFlag, ParamLabel, Pattern, PolyVariantKind, PrivateFlag,
    StructItem, ValueName, Variance,
};
use olang_types::compiler::{
    ArrayStorageKind, ExprId, ExternalTypeTag, ScalarEqHint, SkolemId, StampId, TypeLevel,
};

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
            tool: "sema_wave01a_queries",
            message: msg.to_owned(),
        })
    }
}

/// Locates the top-level `let <name> = <rhs>` right-hand-side [`ExprId`] inside `typed`.
///
/// # Arguments
/// * `typed` - Elaborated [`TypedModule`].
/// * `target_name` - Top-level value binding identifier.
///
/// # Returns
/// Bound right-hand-side [`ExprId`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `target_name` is absent.
fn find_top_let_rhs(typed: &TypedModule, target_name: &str) -> OlangResult<ExprId> {
    let Some(unit) = &typed.ast_unit else {
        return Err(OlangError::CliUsage {
            tool: "sema_wave01a_queries",
            message: String::from("expected implementation AST"),
        });
    };
    for &item_id in &unit.items {
        let item = unit.arena.get(item_id)?;
        if let StructItem::Value { bindings, .. } = &item.kind {
            for b in bindings {
                let mut pat_id = b.pat;
                while let Pattern::Constraint { pat, .. } = &unit.arena.get(pat_id)?.kind {
                    pat_id = *pat;
                }
                if let Pattern::Var(ValueName::Ident(ident)) = &unit.arena.get(pat_id)?.kind
                    && ident.as_str() == target_name
                {
                    let mut expr_id = b.expr;
                    while let Expr::Constraint { expr, .. } = &unit.arena.get(expr_id)?.kind {
                        expr_id = *expr;
                    }
                    return Ok(expr_id);
                }
            }
        }
    }
    Err(OlangError::CliUsage {
        tool: "sema_wave01a_queries",
        message: format!("missing top-level binding `{target_name}`"),
    })
}

/// Exercises every branch of `TypeArena::peel_aliases_and_links` including cycle termination,
/// unification links, GADT skolem equations, universal schemes, 0-arg and 1-arg aliases,
/// manifest abstract types, and invalid arena handles.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure or unexpected arena error.
#[test]
fn peel_aliases_and_links_handles_cycles_links_skolems_and_manifests() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let flt_ty = arena.alloc(Ty::Prim(PrimTy::Float));

    // Invalid out-of-bounds TypeId returns unchanged.
    let invalid_ty = TypeId::new(999_999);
    check(
        arena.peel_aliases_and_links(invalid_ty) == invalid_ty,
        "invalid TypeId returns unchanged",
    )?;

    // Unbound vs linked TypeVarId.
    let (_v_unbound, ty_unbound) = arena.fresh_var(TypeLevel::ROOT);
    check(
        arena.peel_aliases_and_links(ty_unbound) == ty_unbound,
        "unbound var stays unchanged",
    )?;
    let (v_linked, ty_linked) = arena.fresh_var(TypeLevel::ROOT);
    arena.set_var_state(v_linked, TypeVarState::Link(flt_ty))?;

    // Skolem with and without GADT equation.
    let sk_unrefined = SkolemId::new(1);
    let ty_sk_unrefined = arena.alloc(Ty::Skolem(SkolemInfo {
        id: sk_unrefined,
        name: String::from("a"),
        scope_depth: 0,
        origin: SkolemOrigin::LocallyAbstract,
    }));
    check(
        arena.peel_aliases_and_links(ty_sk_unrefined) == ty_sk_unrefined,
        "unrefined skolem stays unchanged",
    )?;

    let sk_refined = SkolemId::new(2);
    let ty_sk_refined = arena.alloc(Ty::Skolem(SkolemInfo {
        id: sk_refined,
        name: String::from("b"),
        scope_depth: 0,
        origin: SkolemOrigin::LocallyAbstract,
    }));
    arena.bind_skolem_equation(sk_refined, ty_linked);

    // Universal polytype wrapping the refined skolem.
    let ty_poly = arena.alloc(Ty::Poly(TypeScheme::mono(ty_sk_refined)));
    check(
        arena.peel_aliases_and_links(ty_poly) == flt_ty,
        "Poly -> refined Skolem -> linked Var peels to PrimTy::Float",
    )?;

    // Manifest abstract type and unregistered stamp.
    let unreg_ty = arena.alloc(Ty::Constr {
        stamp: StampId::new(500),
        display_name: String::from("unreg"),
        args: Vec::new(),
    });
    check(
        arena.peel_aliases_and_links(unreg_ty) == unreg_ty,
        "unregistered constructor stays unchanged",
    )?;

    let abs_no_man_stamp = StampId::new(501);
    arena.register_type_decl(TypeDeclInfo {
        stamp: abs_no_man_stamp,
        display_name: String::from("opaque"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let abs_no_man_ty = arena.alloc(Ty::Constr {
        stamp: abs_no_man_stamp,
        display_name: String::from("opaque"),
        args: Vec::new(),
    });
    check(
        arena.peel_aliases_and_links(abs_no_man_ty) == abs_no_man_ty,
        "opaque abstract constructor stays unchanged",
    )?;

    let abs_man_stamp = StampId::new(502);
    arena.register_type_decl(TypeDeclInfo {
        stamp: abs_man_stamp,
        display_name: String::from("manifest_int"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(int_ty),
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let abs_man_ty = arena.alloc(Ty::Constr {
        stamp: abs_man_stamp,
        display_name: String::from("manifest_int"),
        args: Vec::new(),
    });
    check(
        arena.peel_aliases_and_links(abs_man_ty) == int_ty,
        "manifest abstract constructor peels to manifest target",
    )
}

/// Exercises parameterized identity aliases, foreign-var / arity-mismatch / non-identity aliases,
/// and cyclic alias termination in `TypeArena::peel_aliases_and_links`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn peel_aliases_and_links_handles_parameterized_aliases_and_cycles() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let flt_ty = arena.alloc(Ty::Prim(PrimTy::Float));

    let (v_param, ty_param) = arena.fresh_var(TypeLevel::ROOT);
    let id_stamp = StampId::new(503);
    arena.register_type_decl(TypeDeclInfo {
        stamp: id_stamp,
        display_name: String::from("id"),
        param_vars: vec![v_param],
        variances: vec![Variance::Covariant],
        injectivities: vec![InjectivityFlag::Injective],
        manifest: Some(ty_param),
        kind: SemTypeKind::Alias(ty_param),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let applied_id = arena.alloc(Ty::Constr {
        stamp: id_stamp,
        display_name: String::from("id"),
        args: vec![flt_ty],
    });
    check(
        arena.peel_aliases_and_links(applied_id) == flt_ty,
        "parameterized identity alias peels to applied argument",
    )?;
    let zero_arity_id = arena.alloc(Ty::Constr {
        stamp: id_stamp,
        display_name: String::from("id"),
        args: Vec::new(),
    });
    check(
        arena.peel_aliases_and_links(zero_arity_id) == zero_arity_id,
        "0-arg application of parameterized alias stays unchanged",
    )?;
    let bad_arity_id = arena.alloc(Ty::Constr {
        stamp: id_stamp,
        display_name: String::from("id"),
        args: vec![flt_ty, int_ty],
    });
    check(
        arena.peel_aliases_and_links(bad_arity_id) == bad_arity_id,
        "mismatched-arity alias application stays unchanged",
    )?;

    let (_v_other, ty_other) = arena.fresh_var(TypeLevel::ROOT);
    let foreign_var_stamp = StampId::new(504);
    arena.register_type_decl(TypeDeclInfo {
        stamp: foreign_var_stamp,
        display_name: String::from("foreign_var"),
        param_vars: vec![v_param],
        variances: vec![Variance::Covariant],
        injectivities: vec![InjectivityFlag::Injective],
        manifest: Some(ty_other),
        kind: SemTypeKind::Alias(ty_other),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let foreign_var_ty = arena.alloc(Ty::Constr {
        stamp: foreign_var_stamp,
        display_name: String::from("foreign_var"),
        args: vec![flt_ty],
    });
    check(
        arena.peel_aliases_and_links(foreign_var_ty) == foreign_var_ty,
        "alias whose target var is outside param_vars stays unchanged",
    )?;

    let non_var_param_stamp = StampId::new(505);
    arena.register_type_decl(TypeDeclInfo {
        stamp: non_var_param_stamp,
        display_name: String::from("const_int"),
        param_vars: vec![v_param],
        variances: vec![Variance::Invariant],
        injectivities: vec![InjectivityFlag::NonInjective],
        manifest: Some(int_ty),
        kind: SemTypeKind::Alias(int_ty),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let non_var_param_ty = arena.alloc(Ty::Constr {
        stamp: non_var_param_stamp,
        display_name: String::from("const_int"),
        args: vec![flt_ty],
    });
    check(
        arena.peel_aliases_and_links(non_var_param_ty) == non_var_param_ty,
        "parameterized non-identity alias stays unchanged",
    )
}

/// Verifies cyclic alias chains terminate cleanly via the `visited` set in `TypeArena::peel_aliases_and_links`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn peel_aliases_and_links_terminates_on_cyclic_aliases() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let cyc1_stamp = StampId::new(506);
    let cyc2_stamp = StampId::new(507);
    let cyc1_ty = arena.alloc(Ty::Constr {
        stamp: cyc1_stamp,
        display_name: String::from("cyc1"),
        args: Vec::new(),
    });
    let cyc2_ty = arena.alloc(Ty::Constr {
        stamp: cyc2_stamp,
        display_name: String::from("cyc2"),
        args: Vec::new(),
    });
    arena.register_type_decl(TypeDeclInfo {
        stamp: cyc1_stamp,
        display_name: String::from("cyc1"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(cyc2_ty),
        kind: SemTypeKind::Alias(cyc2_ty),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    arena.register_type_decl(TypeDeclInfo {
        stamp: cyc2_stamp,
        display_name: String::from("cyc2"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(cyc1_ty),
        kind: SemTypeKind::Alias(cyc1_ty),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let cyc_res = arena.peel_aliases_and_links(cyc1_ty);
    check(
        cyc_res == cyc1_ty || cyc_res == cyc2_ty,
        "cyclic alias chain terminates cleanly via visited set",
    )
}

/// Exercises every branch of `TypedModule::expr_array_storage_kind` and `TypeArena::resolve_array_storage_kind`.
///
/// # Errors
/// Returns [`OlangError`] on semantic or assertion failure.
#[test]
fn expr_array_storage_kind_covers_uniform_float64_and_generic_value_branches() -> OlangResult<()> {
    let src = r"
type vec = float array
type 'a id = 'a
type rec_pt = { x : float; y : float }

let fa_lit : float array = [| 1.0; 2.0 |]
let fa_alias : vec = [| 3.0 |]
let fa_stdlib : floatarray = Float.Array.make 4 0.0
let fa_mod : Float.Array.t = Float.Array.create 2
let fa_id : float array id = [| 5.0 |]
let ga_int : int array = [| 1; 2 |]
let ga_tup : (float * float) array = [| (1.0, 2.0) |]
let ga_rec : rec_pt array = [| { x = 1.0; y = 2.0 } |]
let ga_poly : 'a array = [||]
let non_arr : int = 42
";
    let typed = check_implementation(
        Path::new("storage_kind.ml"),
        src,
        &SemaConfig::default(),
        None,
    )?;

    for name in ["fa_lit", "fa_alias", "fa_stdlib", "fa_mod", "fa_id"] {
        let eid = find_top_let_rhs(&typed, name)?;
        check(
            typed.expr_array_storage_kind(eid) == ArrayStorageKind::UniformFloat64,
            &format!("{name} must classify as UniformFloat64"),
        )?;
    }

    for name in ["ga_int", "ga_tup", "ga_rec", "ga_poly", "non_arr"] {
        let eid = find_top_let_rhs(&typed, name)?;
        check(
            typed.expr_array_storage_kind(eid) == ArrayStorageKind::GenericValue,
            &format!("{name} must classify as GenericValue"),
        )?;
    }

    // Missing ExprId fallback -> GenericValue.
    check(
        typed.expr_array_storage_kind(ExprId::new(999_999)) == ArrayStorageKind::GenericValue,
        "missing ExprId falls back to GenericValue",
    )?;

    // Abstract FLOATARRAY stamp, abstract `floatarray` display name, abstract `Float.Array.t` display name,
    // malformed 0-arg ARRAY constructor, and non-array nominal constructor.
    let mut arena = TypeArena::new();
    let abs_fa_stamp_ty = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::FLOATARRAY,
        display_name: String::from("opaque_fa"),
        args: Vec::new(),
    });
    let abs_fa_name_ty = arena.alloc(Ty::Constr {
        stamp: StampId::new(600),
        display_name: String::from("floatarray"),
        args: Vec::new(),
    });
    let abs_fa_mod_ty = arena.alloc(Ty::Constr {
        stamp: StampId::new(601),
        display_name: String::from("Float.Array.t"),
        args: Vec::new(),
    });
    let empty_arr_ty = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::ARRAY,
        display_name: String::from("array"),
        args: Vec::new(),
    });
    let other_constr_ty = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: Vec::new(),
    });

    check(
        arena.resolve_array_storage_kind(abs_fa_stamp_ty) == ArrayStorageKind::UniformFloat64,
        "FLOATARRAY stamp classifies as UniformFloat64",
    )?;
    check(
        arena.resolve_array_storage_kind(abs_fa_name_ty) == ArrayStorageKind::UniformFloat64,
        "abstract floatarray display_name classifies as UniformFloat64",
    )?;
    check(
        arena.resolve_array_storage_kind(abs_fa_mod_ty) == ArrayStorageKind::UniformFloat64,
        "abstract Float.Array.t display_name classifies as UniformFloat64",
    )?;
    check(
        arena.resolve_array_storage_kind(empty_arr_ty) == ArrayStorageKind::GenericValue,
        "0-arg ARRAY constructor classifies as GenericValue",
    )?;
    check(
        arena.resolve_array_storage_kind(other_constr_ty) == ArrayStorageKind::GenericValue,
        "non-array constructor classifies as GenericValue",
    )
}

/// Exercises every branch of `TypedModule::expr_scalar_eq_hint` and `TypeArena::resolve_scalar_eq_hint`.
///
/// # Errors
/// Returns [`OlangError`] on semantic or assertion failure.
#[test]
fn expr_scalar_eq_hint_covers_immediate_scalars_nullary_enums_and_generic_values() -> OlangResult<()>
{
    let src = r#"
type color = Red | Green | Blue
type color_alias = color
type boxed_adt = TagOnly | WithInt of int
type rec_box = { v : int }

let imm_int : int = 7
let imm_bool : bool = true
let imm_char : char = 'x'
let imm_unit : unit = ()
let imm_enum : color = Green
let imm_alias : color_alias = Blue

let gen_flt : float = 1.5
let gen_i32 : int32 = 1l
let gen_i64 : int64 = 1L
let gen_nat : nativeint = 1n
let gen_str : string = "hi"
let gen_tup : int * int = (1, 2)
let gen_rec : rec_box = { v = 3 }
let gen_adt : boxed_adt = WithInt 4
let gen_exn : exn = Not_found
let gen_fun : int -> int = fun x -> x + 1
let gen_poly_var = `Alpha
let gen_obj = object method m = 1 end
"#;
    let typed = check_implementation(Path::new("eq_hint.ml"), src, &SemaConfig::default(), None)?;

    for name in [
        "imm_int",
        "imm_bool",
        "imm_char",
        "imm_unit",
        "imm_enum",
        "imm_alias",
    ] {
        let eid = find_top_let_rhs(&typed, name)?;
        check(
            typed.expr_scalar_eq_hint(eid) == ScalarEqHint::ImmediateScalar,
            &format!("{name} must classify as ImmediateScalar"),
        )?;
    }

    for name in [
        "gen_flt",
        "gen_i32",
        "gen_i64",
        "gen_nat",
        "gen_str",
        "gen_tup",
        "gen_rec",
        "gen_adt",
        "gen_exn",
        "gen_fun",
        "gen_poly_var",
        "gen_obj",
    ] {
        let eid = find_top_let_rhs(&typed, name)?;
        check(
            typed.expr_scalar_eq_hint(eid) == ScalarEqHint::GenericVal,
            &format!("{name} must classify as GenericVal"),
        )?;
    }

    // Missing ExprId -> GenericVal.
    check(
        typed.expr_scalar_eq_hint(ExprId::new(999_999)) == ScalarEqHint::GenericVal,
        "missing ExprId falls back to GenericVal",
    )
}

/// Exercises direct `TypeArena::resolve_scalar_eq_hint` edge cases (invalid `TypeId`, `Bytes`, `Var`,
/// `ModArrow`, `Skolem`, `Poly`, `PolyVariant`, `Object`, `Package`, `External`, and empty `Variant`).
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn resolve_scalar_eq_hint_arena_edge_cases() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    check(
        arena.resolve_scalar_eq_hint(TypeId::new(999_999)) == ScalarEqHint::GenericVal,
        "invalid TypeId resolves to GenericVal",
    )?;
    let bytes_ty = arena.alloc(Ty::Prim(PrimTy::Bytes));
    let (_v, var_ty) = arena.fresh_var(TypeLevel::ROOT);
    let empty_sig = arena.alloc_sig(SemSig::Structure(Box::default()));
    let mod_arr_ty = arena.alloc(Ty::ModArrow {
        param_name: None,
        param_stamp: StampId::new(700),
        sig_id: empty_sig,
        codomain: bytes_ty,
    });
    let sk_ty = arena.alloc(Ty::Skolem(SkolemInfo {
        id: SkolemId::new(99),
        name: String::from("s"),
        scope_depth: 0,
        origin: SkolemOrigin::LocallyAbstract,
    }));
    let (_, poly_var_ty) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Exact,
        tags: BTreeMap::new(),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, obj_ty) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::new(),
        open_flag: ClosedFlag::Closed,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let pkg_ty = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: empty_sig,
        constraints: Vec::new(),
    });
    let arrow_ty = arena.alloc(Ty::Arrow {
        label: ParamLabel::Nolabel,
        domain: bytes_ty,
        codomain: bytes_ty,
    });
    let poly_arrow_ty = arena.alloc(Ty::Poly(TypeScheme::mono(arrow_ty)));
    let unreg_constr = arena.alloc(Ty::Constr {
        stamp: StampId::new(701),
        display_name: String::from("unreg"),
        args: Vec::new(),
    });

    for ty in [
        bytes_ty,
        var_ty,
        mod_arr_ty,
        sk_ty,
        poly_var_ty,
        obj_ty,
        pkg_ty,
        poly_arrow_ty,
        unreg_constr,
    ] {
        check(
            arena.resolve_scalar_eq_hint(ty) == ScalarEqHint::GenericVal,
            "non-immediate type resolves to GenericVal",
        )?;
    }
    Ok(())
}

/// Exercises `SemTypeKind::External` and empty `SemTypeKind::Variant` in `TypeArena::resolve_scalar_eq_hint`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn resolve_scalar_eq_hint_external_and_empty_variant_cases() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let ext_stamp = StampId::new(702);
    let ext_tag = ExternalTypeTag::new("ext_t")?;
    arena.register_type_decl(TypeDeclInfo {
        stamp: ext_stamp,
        display_name: String::from("ext_t"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::External(ext_tag),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let ext_constr = arena.alloc(Ty::Constr {
        stamp: ext_stamp,
        display_name: String::from("ext_t"),
        args: Vec::new(),
    });

    let empty_variant_stamp = StampId::new(703);
    arena.register_type_decl(TypeDeclInfo {
        stamp: empty_variant_stamp,
        display_name: String::from("empty_adt"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Variant(Vec::new()),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let empty_variant_ty = arena.alloc(Ty::Constr {
        stamp: empty_variant_stamp,
        display_name: String::from("empty_adt"),
        args: Vec::new(),
    });

    for ty in [ext_constr, empty_variant_ty] {
        check(
            arena.resolve_scalar_eq_hint(ty) == ScalarEqHint::GenericVal,
            "external and empty variant types resolve to GenericVal",
        )?;
    }

    Ok(())
}
