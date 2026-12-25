// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! OCaml 5.5.2 standard prelude core types, scalar/polymorphic operators, and Effect handlers.

use super::LexicalEnv;
use super::prelude_stdlib::{
    register_atomic_and_domain_modules, register_container_stdlib_modules,
};
use crate::types::AtomicFieldFlag;
use crate::types::CtorInfo;
use crate::types::CtorPayload;
use crate::types::FieldInfo;
use crate::types::GadtFlag;
use crate::types::ModuleSigBody;
use crate::types::PrimTy;
use crate::types::SemSig;
use crate::types::SemTypeKind;
use crate::types::SigModuleEntry;
use crate::types::SigValueEntry;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeDeclInfo;
use crate::types::TypeId;
use crate::types::TypeScheme;
use crate::types::UnboxedFlag;
use crate::types::builtin_stamps;
use olang_syntax::ast::InjectivityFlag;
use olang_syntax::ast::MutableFlag;
use olang_syntax::ast::ParamLabel;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::Variance;
use olang_syntax::lexer::Keyword;
use olang_types::compiler::TypeLevel;

/// Cached primitive [`TypeId`] handles used while seeding the standard prelude.
#[derive(Clone, Copy)]
pub(super) struct PreludePrims {
    /// `unit` [`TypeId`].
    pub(super) unit: TypeId,
    /// `bool` [`TypeId`].
    pub(super) boolean: TypeId,
    /// `int` [`TypeId`].
    pub(super) int: TypeId,
    /// `float` [`TypeId`].
    pub(super) float: TypeId,
    /// `string` [`TypeId`].
    pub(super) string: TypeId,
    /// `exn` [`TypeId`].
    pub(super) exn: TypeId,
}

/// Helper building an unlabeled `a -> b` [`TypeId`].
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `domain` - Domain [`TypeId`].
/// * `codomain` - Codomain [`TypeId`].
///
/// # Returns
/// Arrow [`TypeId`].
pub(crate) fn arr(arena: &mut TypeArena, domain: TypeId, codomain: TypeId) -> TypeId {
    arena.alloc(Ty::Arrow {
        label: ParamLabel::Nolabel,
        domain,
        codomain,
    })
}

/// Helper building a 2-argument `a -> b -> c` [`TypeId`].
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `a` - First argument [`TypeId`].
/// * `b` - Second argument [`TypeId`].
/// * `c` - Return [`TypeId`].
///
/// # Returns
/// Curried arrow [`TypeId`].
pub(crate) fn arr2(arena: &mut TypeArena, a: TypeId, b: TypeId, c: TypeId) -> TypeId {
    let tail = arr(arena, b, c);
    arr(arena, a, tail)
}

/// Populates `env` and `arena` with the clean-room OCaml 5.5.2 standard prelude.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
pub fn bootstrap_prelude(arena: &mut TypeArena, env: &mut LexicalEnv) {
    let prims = PreludePrims {
        unit: arena.alloc(Ty::Prim(PrimTy::Unit)),
        boolean: arena.alloc(Ty::Prim(PrimTy::Bool)),
        int: arena.alloc(Ty::Prim(PrimTy::Int)),
        float: arena.alloc(Ty::Prim(PrimTy::Float)),
        string: arena.alloc(Ty::Prim(PrimTy::String)),
        exn: arena.alloc(Ty::Prim(PrimTy::Exn)),
    };

    for p in [
        PrimTy::Unit,
        PrimTy::Bool,
        PrimTy::Char,
        PrimTy::Int,
        PrimTy::Int32,
        PrimTy::Int64,
        PrimTy::Nativeint,
        PrimTy::Float,
        PrimTy::String,
        PrimTy::Bytes,
        PrimTy::Exn,
    ] {
        let kind = if p == PrimTy::Exn {
            SemTypeKind::Open
        } else {
            SemTypeKind::Abstract
        };
        arena.register_type_decl(TypeDeclInfo {
            stamp: p.builtin_stamp(),
            display_name: p.as_str().to_owned(),
            param_vars: Vec::new(),
            variances: Vec::new(),
            injectivities: Vec::new(),
            manifest: None,
            kind,
            private_flag: PrivateFlag::Public,
            unboxed: UnboxedFlag::Boxed,
            local_scope_depth: None,
        });
        env.insert_type(p.as_str(), p.builtin_stamp(), None);
    }

    register_core_containers(arena, env);
    register_scalar_operators(arena, env, prims);
    register_polymorphic_operators(arena, env, prims);
    register_effect_module(arena, env, prims.exn);
    register_atomic_and_domain_modules(arena, env, prims);
    register_container_stdlib_modules(arena, env, prims);
    env.snapshot_preloaded_stdlib_stamps();
}

/// Registers built-in parameterized types (`option`, `result`, `list`, `array`, `iarray`, `ref`, `lazy_t`).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
pub(super) fn register_core_containers(arena: &mut TypeArena, env: &mut LexicalEnv) {
    let (v_opt, ty_opt_a) = arena.fresh_var(TypeLevel::ROOT);
    let none_ctor = CtorInfo {
        name: String::from("None"),
        owner_stamp: builtin_stamps::OPTION,
        owner_name: String::from("option"),
        universal_vars: vec![v_opt],
        existential_vars: Vec::new(),
        payload: CtorPayload::Nullary,
        ret_args: vec![ty_opt_a],
        gadt_flag: GadtFlag::StandardAdt,
        runtime_tag: 0,
    };
    let some_ctor = CtorInfo {
        name: String::from("Some"),
        owner_stamp: builtin_stamps::OPTION,
        owner_name: String::from("option"),
        universal_vars: vec![v_opt],
        existential_vars: Vec::new(),
        payload: CtorPayload::Tuple(vec![ty_opt_a]),
        ret_args: vec![ty_opt_a],
        gadt_flag: GadtFlag::StandardAdt,
        runtime_tag: 0,
    };
    env.insert_ctor(none_ctor.clone(), None);
    env.insert_ctor(some_ctor.clone(), None);
    arena.register_type_decl(TypeDeclInfo {
        stamp: builtin_stamps::OPTION,
        display_name: String::from("option"),
        param_vars: vec![v_opt],
        variances: vec![Variance::Covariant],
        injectivities: vec![InjectivityFlag::Injective],
        manifest: None,
        kind: SemTypeKind::Variant(vec![none_ctor, some_ctor]),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    env.insert_type("option", builtin_stamps::OPTION, None);

    register_result_and_ref_types(arena, env);

    for (name, stamp, var) in [
        ("list", builtin_stamps::LIST, Variance::Covariant),
        ("array", builtin_stamps::ARRAY, Variance::Invariant),
        ("iarray", builtin_stamps::IARRAY, Variance::Covariant),
        ("lazy_t", builtin_stamps::LAZY_T, Variance::Covariant),
    ] {
        let (pv, _) = arena.fresh_var(TypeLevel::ROOT);
        arena.register_type_decl(TypeDeclInfo {
            stamp,
            display_name: name.to_owned(),
            param_vars: vec![pv],
            variances: vec![var],
            injectivities: vec![InjectivityFlag::Injective],
            manifest: None,
            kind: SemTypeKind::Abstract,
            private_flag: PrivateFlag::Public,
            unboxed: UnboxedFlag::Boxed,
            local_scope_depth: None,
        });
        env.insert_type(name, stamp, None);
    }
}

/// Registers `('a, 'e) result` and `'a ref` in `arena` and `env`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
pub(super) fn register_result_and_ref_types(arena: &mut TypeArena, env: &mut LexicalEnv) {
    let (v_ok, ty_ok) = arena.fresh_var(TypeLevel::ROOT);
    let (v_er, ty_er) = arena.fresh_var(TypeLevel::ROOT);
    let ok_ctor = CtorInfo {
        name: String::from("Ok"),
        owner_stamp: builtin_stamps::RESULT,
        owner_name: String::from("result"),
        universal_vars: vec![v_ok, v_er],
        existential_vars: Vec::new(),
        payload: CtorPayload::Tuple(vec![ty_ok]),
        ret_args: vec![ty_ok, ty_er],
        gadt_flag: GadtFlag::StandardAdt,
        runtime_tag: 0,
    };
    let err_ctor = CtorInfo {
        name: String::from("Error"),
        owner_stamp: builtin_stamps::RESULT,
        owner_name: String::from("result"),
        universal_vars: vec![v_ok, v_er],
        existential_vars: Vec::new(),
        payload: CtorPayload::Tuple(vec![ty_er]),
        ret_args: vec![ty_ok, ty_er],
        gadt_flag: GadtFlag::StandardAdt,
        runtime_tag: 1,
    };
    env.insert_ctor(ok_ctor.clone(), None);
    env.insert_ctor(err_ctor.clone(), None);
    arena.register_type_decl(TypeDeclInfo {
        stamp: builtin_stamps::RESULT,
        display_name: String::from("result"),
        param_vars: vec![v_ok, v_er],
        variances: vec![Variance::Covariant, Variance::Covariant],
        injectivities: vec![InjectivityFlag::Injective, InjectivityFlag::Injective],
        manifest: None,
        kind: SemTypeKind::Variant(vec![ok_ctor, err_ctor]),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    env.insert_type("result", builtin_stamps::RESULT, None);

    let (v_ref, ty_ref_a) = arena.fresh_var(TypeLevel::ROOT);
    let contents_field = FieldInfo {
        name: String::from("contents"),
        owner_stamp: builtin_stamps::REF,
        owner_name: String::from("ref"),
        type_params: vec![v_ref],
        owner_args: vec![ty_ref_a],
        field_ty: ty_ref_a,
        mutability: MutableFlag::Mutable,
        atomic: AtomicFieldFlag::Standard,
        slot_index: 0,
    };
    env.insert_field(contents_field.clone());
    arena.register_type_decl(TypeDeclInfo {
        stamp: builtin_stamps::REF,
        display_name: String::from("ref"),
        param_vars: vec![v_ref],
        variances: vec![Variance::Invariant],
        injectivities: vec![InjectivityFlag::Injective],
        manifest: None,
        kind: SemTypeKind::Record(vec![contents_field]),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    env.insert_type("ref", builtin_stamps::REF, None);
}

/// Registers monomorphic scalar operators and predefined exceptions.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
pub(super) fn register_scalar_operators(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    p: PreludePrims,
) {
    let int_bin = arr2(arena, p.int, p.int, p.int);
    for op in [
        "+", "-", "*", "/", "mod", "land", "lor", "lxor", "lsl", "lsr", "asr",
    ] {
        env.insert_value(op, TypeScheme::mono(int_bin), None);
    }
    let int_un = arr(arena, p.int, p.int);
    for op in ["~-", "~+", "lnot", "succ", "pred", "abs"] {
        env.insert_value(op, TypeScheme::mono(int_un), None);
    }
    let flt_bin = arr2(arena, p.float, p.float, p.float);
    for op in ["+.", "-.", "*.", "/.", "**"] {
        env.insert_value(op, TypeScheme::mono(flt_bin), None);
    }
    let flt_un = arr(arena, p.float, p.float);
    for op in ["~-.", "~+.", "sqrt", "sin", "cos", "exp", "log"] {
        env.insert_value(op, TypeScheme::mono(flt_un), None);
    }
    let bool_bin = arr2(arena, p.boolean, p.boolean, p.boolean);
    for op in ["&&", "&", "||", Keyword::Or.as_str()] {
        env.insert_value(op, TypeScheme::mono(bool_bin), None);
    }
    env.insert_value(
        "not",
        TypeScheme::mono(arr(arena, p.boolean, p.boolean)),
        None,
    );
    env.insert_value(
        "^",
        TypeScheme::mono(arr2(arena, p.string, p.string, p.string)),
        None,
    );
    env.insert_value(
        "float_of_int",
        TypeScheme::mono(arr(arena, p.int, p.float)),
        None,
    );
    env.insert_value(
        "int_of_float",
        TypeScheme::mono(arr(arena, p.float, p.int)),
        None,
    );
    env.insert_value(
        "string_of_int",
        TypeScheme::mono(arr(arena, p.int, p.string)),
        None,
    );
    env.insert_value(
        "print_endline",
        TypeScheme::mono(arr(arena, p.string, p.unit)),
        None,
    );
    env.insert_value(
        "print_int",
        TypeScheme::mono(arr(arena, p.int, p.unit)),
        None,
    );
    register_prelude_exceptions(env, p.string);
}

/// Registers standard nullary and string-carrying OCaml prelude exceptions into `env`.
///
/// # Arguments
/// * `env` - Mutable [`LexicalEnv`].
/// * `string_ty` - Builtin `string` [`TypeId`].
pub(super) fn register_prelude_exceptions(env: &mut LexicalEnv, string_ty: TypeId) {
    for nullary_exn in [
        "Not_found",
        "Division_by_zero",
        "Exit",
        "Out_of_memory",
        "End_of_file",
    ] {
        env.insert_ctor(
            CtorInfo {
                name: nullary_exn.to_owned(),
                owner_stamp: PrimTy::Exn.builtin_stamp(),
                owner_name: String::from("exn"),
                universal_vars: Vec::new(),
                existential_vars: Vec::new(),
                payload: CtorPayload::Nullary,
                ret_args: Vec::new(),
                gadt_flag: GadtFlag::StandardAdt,
                runtime_tag: 0,
            },
            None,
        );
    }
    for str_exn in ["Failure", "Invalid_argument", "Sys_error"] {
        env.insert_ctor(
            CtorInfo {
                name: str_exn.to_owned(),
                owner_stamp: PrimTy::Exn.builtin_stamp(),
                owner_name: String::from("exn"),
                universal_vars: Vec::new(),
                existential_vars: Vec::new(),
                payload: CtorPayload::Tuple(vec![string_ty]),
                ret_args: Vec::new(),
                gadt_flag: GadtFlag::StandardAdt,
                runtime_tag: 0,
            },
            None,
        );
    }
}

/// Registers polymorphic comparisons, `ref`/`!`/`(:=)`, `(@)`, `(|>)`, `(@@)`, `raise`, `fst`, `snd`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
pub(super) fn register_polymorphic_operators(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    p: PreludePrims,
) {
    for cmp_op in ["=", "<>", "<", "<=", ">", ">=", "==", "!="] {
        let (v, tv) = arena.fresh_var(TypeLevel::ROOT);
        let body = arr2(arena, tv, tv, p.boolean);
        env.insert_value(
            cmp_op,
            TypeScheme {
                vars: vec![v],
                body,
            },
            None,
        );
    }
    let (vc, tvc) = arena.fresh_var(TypeLevel::ROOT);
    let cmp_body = arr2(arena, tvc, tvc, p.int);
    env.insert_value(
        "compare",
        TypeScheme {
            vars: vec![vc],
            body: cmp_body,
        },
        None,
    );

    let (vr, tvr) = arena.fresh_var(TypeLevel::ROOT);
    let r_ty = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::REF,
        display_name: String::from("ref"),
        args: vec![tvr],
    });
    let r_make = arr(arena, tvr, r_ty);
    let r_deref = arr(arena, r_ty, tvr);
    let r_set = arr2(arena, r_ty, tvr, p.unit);
    env.insert_value(
        "ref",
        TypeScheme {
            vars: vec![vr],
            body: r_make,
        },
        None,
    );
    env.insert_value(
        "!",
        TypeScheme {
            vars: vec![vr],
            body: r_deref,
        },
        None,
    );
    env.insert_value(
        ":=",
        TypeScheme {
            vars: vec![vr],
            body: r_set,
        },
        None,
    );

    let int_ref = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::REF,
        display_name: String::from("ref"),
        args: vec![p.int],
    });
    let int_ref_unit = arr(arena, int_ref, p.unit);
    env.insert_value("incr", TypeScheme::mono(int_ref_unit), None);
    env.insert_value("decr", TypeScheme::mono(int_ref_unit), None);
    register_pipe_tuple_and_exn_operators(arena, env, p);
}

/// Registers `(@)`, `(|>)`, `(@@)`, `fst`, `snd`, `raise`, `failwith`, `invalid_arg`, and `ignore`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
pub(super) fn register_pipe_tuple_and_exn_operators(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    p: PreludePrims,
) {
    let (vl, tvl) = arena.fresh_var(TypeLevel::ROOT);
    let l_ty = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![tvl],
    });
    let append_ty = arr2(arena, l_ty, l_ty, l_ty);
    env.insert_value(
        "@",
        TypeScheme {
            vars: vec![vl],
            body: append_ty,
        },
        None,
    );

    let (va, ta) = arena.fresh_var(TypeLevel::ROOT);
    let (vb, tb) = arena.fresh_var(TypeLevel::ROOT);
    let fn_ty = arr(arena, ta, tb);
    let pipe_ty = arr2(arena, ta, fn_ty, tb);
    let app_ty = arr2(arena, fn_ty, ta, tb);
    env.insert_value(
        "|>",
        TypeScheme {
            vars: vec![va, vb],
            body: pipe_ty,
        },
        None,
    );
    env.insert_value(
        "@@",
        TypeScheme {
            vars: vec![va, vb],
            body: app_ty,
        },
        None,
    );

    let pair = arena.alloc(Ty::Tuple(vec![(None, ta), (None, tb)]));
    let fst_ty = arr(arena, pair, ta);
    let snd_ty = arr(arena, pair, tb);
    env.insert_value(
        "fst",
        TypeScheme {
            vars: vec![va, vb],
            body: fst_ty,
        },
        None,
    );
    env.insert_value(
        "snd",
        TypeScheme {
            vars: vec![va, vb],
            body: snd_ty,
        },
        None,
    );

    let (vex, tvex) = arena.fresh_var(TypeLevel::ROOT);
    let raise_ty = arr(arena, p.exn, tvex);
    let fail_ty = arr(arena, p.string, tvex);
    let ign_ty = arr(arena, tvex, p.unit);
    env.insert_value(
        "raise",
        TypeScheme {
            vars: vec![vex],
            body: raise_ty,
        },
        None,
    );
    env.insert_value(
        "failwith",
        TypeScheme {
            vars: vec![vex],
            body: fail_ty,
        },
        None,
    );
    env.insert_value(
        "invalid_arg",
        TypeScheme {
            vars: vec![vex],
            body: fail_ty,
        },
        None,
    );
    env.insert_value(
        "ignore",
        TypeScheme {
            vars: vec![vex],
            body: ign_ty,
        },
        None,
    );
}

/// Registers the OCaml 5 `Effect` and `Effect.Deep` standard module hierarchy.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `t_exn` - `exn` [`TypeId`].
pub(super) fn register_effect_module(arena: &mut TypeArena, env: &mut LexicalEnv, t_exn: TypeId) {
    let (v_eff_t, _) = arena.fresh_var(TypeLevel::ROOT);
    arena.register_type_decl(TypeDeclInfo {
        stamp: builtin_stamps::EFFECT_T,
        display_name: String::from("Effect.t"),
        param_vars: vec![v_eff_t],
        variances: vec![Variance::Invariant],
        injectivities: vec![InjectivityFlag::NonInjective],
        manifest: None,
        kind: SemTypeKind::Open,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });

    let (vc1, _) = arena.fresh_var(TypeLevel::ROOT);
    let (vc2, _) = arena.fresh_var(TypeLevel::ROOT);
    arena.register_type_decl(TypeDeclInfo {
        stamp: builtin_stamps::DEEP_CONT,
        display_name: String::from("Effect.Deep.continuation"),
        param_vars: vec![vc1, vc2],
        variances: vec![Variance::Contravariant, Variance::Covariant],
        injectivities: vec![InjectivityFlag::NonInjective, InjectivityFlag::NonInjective],
        manifest: None,
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });

    let (vs1, _) = arena.fresh_var(TypeLevel::ROOT);
    let (vs2, _) = arena.fresh_var(TypeLevel::ROOT);
    arena.register_type_decl(TypeDeclInfo {
        stamp: builtin_stamps::SHALLOW_CONT,
        display_name: String::from("Effect.Shallow.continuation"),
        param_vars: vec![vs1, vs2],
        variances: vec![Variance::Contravariant, Variance::Covariant],
        injectivities: vec![InjectivityFlag::NonInjective, InjectivityFlag::NonInjective],
        manifest: None,
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });

    let deep_mod = build_effect_deep_sig(arena, env, t_exn);
    let deep_sig = arena.alloc_sig(SemSig::Structure(Box::new(deep_mod)));
    let deep_stamp = arena.fresh_stamp();
    env.register_module_stamp(deep_stamp, deep_sig);

    let shallow_mod = build_effect_shallow_sig(arena, t_exn);
    let shallow_sig = arena.alloc_sig(SemSig::Structure(Box::new(shallow_mod)));
    let shallow_stamp = arena.fresh_stamp();
    env.register_module_stamp(shallow_stamp, shallow_sig);

    let mut eff_mod = ModuleSigBody::default();
    eff_mod
        .types
        .insert(String::from("t"), builtin_stamps::EFFECT_T);
    eff_mod.modules.insert(
        String::from("Deep"),
        SigModuleEntry {
            stamp: deep_stamp,
            sig_id: deep_sig,
        },
    );
    eff_mod.modules.insert(
        String::from("Shallow"),
        SigModuleEntry {
            stamp: shallow_stamp,
            sig_id: shallow_sig,
        },
    );
    let (va, ta) = arena.fresh_var(TypeLevel::ROOT);
    let eff_a = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::EFFECT_T,
        display_name: String::from("Effect.t"),
        args: vec![ta],
    });
    let perf_fn = arr(arena, eff_a, ta);
    eff_mod.values.insert(
        String::from("perform"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![va],
                body: perf_fn,
            },
            symbol_id: None,
        },
    );
    let eff_sig = arena.alloc_sig(SemSig::Structure(Box::new(eff_mod)));
    let eff_stamp = arena.fresh_stamp();
    env.insert_module("Effect", eff_stamp, eff_sig, None);
}

/// Registers the `Effect.Deep.effect_handler` record type and returns its [`FieldInfo`] list.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `t_exn` - `exn` [`TypeId`].
///
/// # Returns
/// Vector of `retc`, `exnc`, and higher-rank `effc` [`FieldInfo`] descriptors.
pub(super) fn register_deep_handler_type(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    t_exn: TypeId,
) -> Vec<FieldInfo> {
    let (vh_a, th_a) = arena.fresh_var(TypeLevel::ROOT);
    let (vh_b, th_b) = arena.fresh_var(TypeLevel::ROOT);
    let (vh_c, th_c) = arena.fresh_var(TypeLevel::ROOT);
    let c_eff = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::EFFECT_T,
        display_name: String::from("Effect.t"),
        args: vec![th_c],
    });
    let cb_cont = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::DEEP_CONT,
        display_name: String::from("Effect.Deep.continuation"),
        args: vec![th_c, th_b],
    });
    let cont_to_b = arr(arena, cb_cont, th_b);
    let opt_cont_to_b = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::OPTION,
        display_name: String::from("option"),
        args: vec![cont_to_b],
    });
    let effc_body = arr(arena, c_eff, opt_cont_to_b);
    let effc_poly = arena.alloc(Ty::Poly(TypeScheme {
        vars: vec![vh_c],
        body: effc_body,
    }));
    let retc_ty = arr(arena, th_a, th_b);
    let exnc_ty = arr(arena, t_exn, th_b);
    let handler_fields = vec![
        FieldInfo {
            name: String::from("retc"),
            owner_stamp: builtin_stamps::DEEP_HANDLER,
            owner_name: String::from("Effect.Deep.effect_handler"),
            type_params: vec![vh_a, vh_b],
            owner_args: vec![th_a, th_b],
            field_ty: retc_ty,
            mutability: MutableFlag::Immutable,
            atomic: AtomicFieldFlag::Standard,
            slot_index: 0,
        },
        FieldInfo {
            name: String::from("exnc"),
            owner_stamp: builtin_stamps::DEEP_HANDLER,
            owner_name: String::from("Effect.Deep.effect_handler"),
            type_params: vec![vh_a, vh_b],
            owner_args: vec![th_a, th_b],
            field_ty: exnc_ty,
            mutability: MutableFlag::Immutable,
            atomic: AtomicFieldFlag::Standard,
            slot_index: 1,
        },
        FieldInfo {
            name: String::from("effc"),
            owner_stamp: builtin_stamps::DEEP_HANDLER,
            owner_name: String::from("Effect.Deep.effect_handler"),
            type_params: vec![vh_a, vh_b],
            owner_args: vec![th_a, th_b],
            field_ty: effc_poly,
            mutability: MutableFlag::Immutable,
            atomic: AtomicFieldFlag::Standard,
            slot_index: 2,
        },
    ];
    for f in &handler_fields {
        env.insert_field(f.clone());
    }
    arena.register_type_decl(TypeDeclInfo {
        stamp: builtin_stamps::DEEP_HANDLER,
        display_name: String::from("Effect.Deep.effect_handler"),
        param_vars: vec![vh_a, vh_b],
        variances: vec![Variance::Contravariant, Variance::Invariant],
        injectivities: vec![InjectivityFlag::NonInjective, InjectivityFlag::NonInjective],
        manifest: None,
        kind: SemTypeKind::Record(handler_fields.clone()),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    handler_fields
}

/// Builds `Effect.Deep` signature body including higher-rank `effect_handler`, `match_with`, and `continue`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `t_exn` - `exn` [`TypeId`].
///
/// # Returns
/// Populated [`ModuleSigBody`] for `Effect.Deep`.
pub(super) fn build_effect_deep_sig(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    t_exn: TypeId,
) -> ModuleSigBody {
    let handler_fields = register_deep_handler_type(arena, env, t_exn);
    let mut deep_mod = ModuleSigBody::default();
    deep_mod
        .types
        .insert(String::from("continuation"), builtin_stamps::DEEP_CONT);
    deep_mod
        .types
        .insert(String::from("effect_handler"), builtin_stamps::DEEP_HANDLER);
    for f in handler_fields {
        deep_mod.fields.insert(f.name.clone(), f);
    }

    let (va, ta) = arena.fresh_var(TypeLevel::ROOT);
    let (vb, tb) = arena.fresh_var(TypeLevel::ROOT);
    let (vc, tc) = arena.fresh_var(TypeLevel::ROOT);
    let f_ab = arr(arena, ta, tb);
    let h_bc = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::DEEP_HANDLER,
        display_name: String::from("Effect.Deep.effect_handler"),
        args: vec![tb, tc],
    });
    let step1 = arr(arena, h_bc, tc);
    let mw = arr2(arena, f_ab, ta, step1);
    deep_mod.values.insert(
        String::from("match_with"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![va, vb, vc],
                body: mw,
            },
            symbol_id: None,
        },
    );

    let k_ty = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::DEEP_CONT,
        display_name: String::from("Effect.Deep.continuation"),
        args: vec![ta, tb],
    });
    let cont_fn = arr2(arena, k_ty, ta, tb);
    let disc_fn = arr2(arena, k_ty, t_exn, tb);
    deep_mod.values.insert(
        String::from("continue"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![va, vb],
                body: cont_fn,
            },
            symbol_id: None,
        },
    );
    deep_mod.values.insert(
        String::from("discontinue"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![va, vb],
                body: disc_fn,
            },
            symbol_id: None,
        },
    );
    deep_mod
}

/// Registers the `Effect.Shallow.handler` record type and returns its [`FieldInfo`] list.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `t_exn` - `exn` [`TypeId`].
///
/// # Returns
/// Vector of `retc`, `exnc`, and higher-rank `effc` [`FieldInfo`] descriptors.
pub(super) fn register_shallow_handler_type(
    arena: &mut TypeArena,
    t_exn: TypeId,
) -> Vec<FieldInfo> {
    let (vh_a, th_a) = arena.fresh_var(TypeLevel::ROOT);
    let (vh_b, th_b) = arena.fresh_var(TypeLevel::ROOT);
    let (vh_c, th_c) = arena.fresh_var(TypeLevel::ROOT);
    let c_eff = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::EFFECT_T,
        display_name: String::from("Effect.t"),
        args: vec![th_c],
    });
    let ca_cont = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::SHALLOW_CONT,
        display_name: String::from("Effect.Shallow.continuation"),
        args: vec![th_c, th_a],
    });
    let cont_to_b = arr(arena, ca_cont, th_b);
    let opt_cont_to_b = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::OPTION,
        display_name: String::from("option"),
        args: vec![cont_to_b],
    });
    let effc_body = arr(arena, c_eff, opt_cont_to_b);
    let effc_poly = arena.alloc(Ty::Poly(TypeScheme {
        vars: vec![vh_c],
        body: effc_body,
    }));
    let retc_ty = arr(arena, th_a, th_b);
    let exnc_ty = arr(arena, t_exn, th_b);
    let handler_fields = vec![
        FieldInfo {
            name: String::from("retc"),
            owner_stamp: builtin_stamps::SHALLOW_HANDLER,
            owner_name: String::from("Effect.Shallow.handler"),
            type_params: vec![vh_a, vh_b],
            owner_args: vec![th_a, th_b],
            field_ty: retc_ty,
            mutability: MutableFlag::Immutable,
            atomic: AtomicFieldFlag::Standard,
            slot_index: 0,
        },
        FieldInfo {
            name: String::from("exnc"),
            owner_stamp: builtin_stamps::SHALLOW_HANDLER,
            owner_name: String::from("Effect.Shallow.handler"),
            type_params: vec![vh_a, vh_b],
            owner_args: vec![th_a, th_b],
            field_ty: exnc_ty,
            mutability: MutableFlag::Immutable,
            atomic: AtomicFieldFlag::Standard,
            slot_index: 1,
        },
        FieldInfo {
            name: String::from("effc"),
            owner_stamp: builtin_stamps::SHALLOW_HANDLER,
            owner_name: String::from("Effect.Shallow.handler"),
            type_params: vec![vh_a, vh_b],
            owner_args: vec![th_a, th_b],
            field_ty: effc_poly,
            mutability: MutableFlag::Immutable,
            atomic: AtomicFieldFlag::Standard,
            slot_index: 2,
        },
    ];
    arena.register_type_decl(TypeDeclInfo {
        stamp: builtin_stamps::SHALLOW_HANDLER,
        display_name: String::from("Effect.Shallow.handler"),
        param_vars: vec![vh_a, vh_b],
        variances: vec![Variance::Contravariant, Variance::Invariant],
        injectivities: vec![InjectivityFlag::NonInjective, InjectivityFlag::NonInjective],
        manifest: None,
        kind: SemTypeKind::Record(handler_fields.clone()),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    handler_fields
}

/// Builds `Effect.Shallow` signature body including `handler`, `fiber`, `continue_with`, and `discontinue_with`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `t_exn` - `exn` [`TypeId`].
///
/// # Returns
/// Populated [`ModuleSigBody`] for `Effect.Shallow`.
pub(super) fn build_effect_shallow_sig(arena: &mut TypeArena, t_exn: TypeId) -> ModuleSigBody {
    let handler_fields = register_shallow_handler_type(arena, t_exn);
    let mut shallow_mod = ModuleSigBody::default();
    shallow_mod
        .types
        .insert(String::from("continuation"), builtin_stamps::SHALLOW_CONT);
    shallow_mod
        .types
        .insert(String::from("handler"), builtin_stamps::SHALLOW_HANDLER);
    shallow_mod.types.insert(
        String::from("effect_handler"),
        builtin_stamps::SHALLOW_HANDLER,
    );
    for f in handler_fields {
        shallow_mod.fields.insert(f.name.clone(), f);
    }

    let (vf_a, tf_a) = arena.fresh_var(TypeLevel::ROOT);
    let (vf_b, tf_b) = arena.fresh_var(TypeLevel::ROOT);
    let f_ab = arr(arena, tf_a, tf_b);
    let cont_ab = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::SHALLOW_CONT,
        display_name: String::from("Effect.Shallow.continuation"),
        args: vec![tf_a, tf_b],
    });
    let fiber_fn = arr(arena, f_ab, cont_ab);
    shallow_mod.values.insert(
        String::from("fiber"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![vf_a, vf_b],
                body: fiber_fn,
            },
            symbol_id: None,
        },
    );

    let (va, ta) = arena.fresh_var(TypeLevel::ROOT);
    let (vb, tb) = arena.fresh_var(TypeLevel::ROOT);
    let (vc, tc) = arena.fresh_var(TypeLevel::ROOT);
    let k_ab = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::SHALLOW_CONT,
        display_name: String::from("Effect.Shallow.continuation"),
        args: vec![ta, tb],
    });
    let h_bc = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::SHALLOW_HANDLER,
        display_name: String::from("Effect.Shallow.handler"),
        args: vec![tb, tc],
    });
    let h_to_c = arr(arena, h_bc, tc);
    let cw_fn = arr2(arena, k_ab, ta, h_to_c);
    let dw_fn = arr2(arena, k_ab, t_exn, h_to_c);
    shallow_mod.values.insert(
        String::from("continue_with"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![va, vb, vc],
                body: cw_fn,
            },
            symbol_id: None,
        },
    );
    shallow_mod.values.insert(
        String::from("discontinue_with"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![va, vb, vc],
                body: dw_fn,
            },
            symbol_id: None,
        },
    );
    shallow_mod
}
