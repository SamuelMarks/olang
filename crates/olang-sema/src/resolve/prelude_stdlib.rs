// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Pre-registered Atomic, Domain, Array/Iarray/Seq/List/Lazy, OO, and Bigarray prelude signatures.

use super::LexicalEnv;
use super::prelude_core::{PreludePrims, arr, arr2};
use crate::types::ModuleSigBody;
use crate::types::ObjRowState;
use crate::types::PrimTy;
use crate::types::SemSig;
use crate::types::SemTypeKind;
use crate::types::SigId;
use crate::types::SigModuleEntry;
use crate::types::SigValueEntry;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeDeclInfo;
use crate::types::TypeId;
use crate::types::TypeScheme;
use crate::types::UnboxedFlag;
use crate::types::builtin_stamps;
use olang_syntax::ast::ClosedFlag;
use olang_syntax::ast::InjectivityFlag;
use olang_syntax::ast::ParamLabel;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::Variance;
use olang_types::compiler::LabelIdent;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeLevel;
use std::collections::BTreeMap;

/// Registers `Atomic` (with OCaml 5.4 `Atomic.Loc`) and `Domain` (with `Domain.DLS`).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
pub(super) fn register_atomic_and_domain_modules(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    p: PreludePrims,
) {
    for (stamp, disp) in [
        (builtin_stamps::ATOMIC_T, "Atomic.t"),
        (builtin_stamps::ATOMIC_LOC, "Atomic.Loc.t"),
        (builtin_stamps::DOMAIN_T, "Domain.t"),
        (builtin_stamps::DLS_KEY, "Domain.DLS.key"),
    ] {
        let (pv, _) = arena.fresh_var(TypeLevel::ROOT);
        arena.register_type_decl(TypeDeclInfo {
            stamp,
            display_name: disp.to_owned(),
            param_vars: vec![pv],
            variances: vec![Variance::Invariant],
            injectivities: vec![InjectivityFlag::Injective],
            manifest: None,
            kind: SemTypeKind::Abstract,
            private_flag: PrivateFlag::Public,
            unboxed: UnboxedFlag::Boxed,
            local_scope_depth: None,
        });
    }

    let loc_mod = build_atomic_ops_sig(arena, builtin_stamps::ATOMIC_LOC, "Atomic.Loc.t", false, p);
    let loc_sig = arena.alloc_sig(SemSig::Structure(Box::new(loc_mod)));
    let loc_stamp = arena.fresh_stamp();
    env.register_module_stamp(loc_stamp, loc_sig);

    let mut atom_mod = build_atomic_ops_sig(arena, builtin_stamps::ATOMIC_T, "Atomic.t", true, p);
    atom_mod.modules.insert(
        String::from("Loc"),
        SigModuleEntry {
            stamp: loc_stamp,
            sig_id: loc_sig,
        },
    );
    let atom_sig = arena.alloc_sig(SemSig::Structure(Box::new(atom_mod)));
    let atom_stamp = arena.fresh_stamp();
    env.insert_module("Atomic", atom_stamp, atom_sig, None);

    let dls_mod = build_domain_dls_sig(arena, p);
    let dls_sig = arena.alloc_sig(SemSig::Structure(Box::new(dls_mod)));
    let dls_stamp = arena.fresh_stamp();
    env.register_module_stamp(dls_stamp, dls_sig);

    let mut dom_mod = ModuleSigBody::default();
    dom_mod
        .types
        .insert(String::from("t"), builtin_stamps::DOMAIN_T);
    dom_mod.modules.insert(
        String::from("DLS"),
        SigModuleEntry {
            stamp: dls_stamp,
            sig_id: dls_sig,
        },
    );
    let (v, tv) = arena.fresh_var(TypeLevel::ROOT);
    let dom_a = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::DOMAIN_T,
        display_name: String::from("Domain.t"),
        args: vec![tv],
    });
    let thunk = arr(arena, p.unit, tv);
    let spawn_fn = arr(arena, thunk, dom_a);
    let join_fn = arr(arena, dom_a, tv);
    dom_mod.values.insert(
        String::from("spawn"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![v],
                body: spawn_fn,
            },
            symbol_id: None,
        },
    );
    dom_mod.values.insert(
        String::from("join"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![v],
                body: join_fn,
            },
            symbol_id: None,
        },
    );
    let dom_sig = arena.alloc_sig(SemSig::Structure(Box::new(dom_mod)));
    let dom_stamp = arena.fresh_stamp();
    env.insert_module("Domain", dom_stamp, dom_sig, None);
}

/// Builds `Domain.DLS` signature body (`key`, `new_key`, `get`, `set`).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `p` - Cached [`PreludePrims`].
///
/// # Returns
/// Populated [`ModuleSigBody`] for `Domain.DLS`.
pub(super) fn build_domain_dls_sig(arena: &mut TypeArena, p: PreludePrims) -> ModuleSigBody {
    let mut dls_mod = ModuleSigBody::default();
    dls_mod
        .types
        .insert(String::from("key"), builtin_stamps::DLS_KEY);
    let (v, tv) = arena.fresh_var(TypeLevel::ROOT);
    let key_a = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::DLS_KEY,
        display_name: String::from("Domain.DLS.key"),
        args: vec![tv],
    });
    let split_fn = arr(arena, tv, tv);
    let opt_split = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::OPTION,
        display_name: String::from("option"),
        args: vec![split_fn],
    });
    let init_thunk = arr(arena, p.unit, tv);
    let init_to_key = arr(arena, init_thunk, key_a);
    let split_lbl =
        LabelIdent::new("split_from_parent").map_or(ParamLabel::Nolabel, ParamLabel::Optional);
    let new_key_fn = arena.alloc(Ty::Arrow {
        label: split_lbl,
        domain: opt_split,
        codomain: init_to_key,
    });
    let get_fn = arr(arena, key_a, tv);
    let set_fn = arr2(arena, key_a, tv, p.unit);
    dls_mod.values.insert(
        String::from("new_key"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![v],
                body: new_key_fn,
            },
            symbol_id: None,
        },
    );
    dls_mod.values.insert(
        String::from("get"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![v],
                body: get_fn,
            },
            symbol_id: None,
        },
    );
    dls_mod.values.insert(
        String::from("set"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![v],
                body: set_fn,
            },
            symbol_id: None,
        },
    );
    dls_mod
}

/// Builds operations (`get`, `set`, `exchange`, `compare_and_set`, `fetch_and_add`, optional `make`) for `Atomic` / `Atomic.Loc`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `stamp` - `ATOMIC_T` or `ATOMIC_LOC`.
/// * `disp` - Display name.
/// * `with_make` - Whether to include `make : 'a -> 'a t`.
/// * `p` - Cached [`PreludePrims`].
///
/// # Returns
/// Populated [`ModuleSigBody`].
pub(super) fn build_atomic_ops_sig(
    arena: &mut TypeArena,
    stamp: StampId,
    disp: &str,
    with_make: bool,
    p: PreludePrims,
) -> ModuleSigBody {
    let mut m = ModuleSigBody::default();
    m.types.insert(String::from("t"), stamp);
    let (v, tv) = arena.fresh_var(TypeLevel::ROOT);
    let cell = arena.alloc(Ty::Constr {
        stamp,
        display_name: disp.to_owned(),
        args: vec![tv],
    });
    if with_make {
        let make_fn = arr(arena, tv, cell);
        for mname in ["make", "make_contended"] {
            m.values.insert(
                String::from(mname),
                SigValueEntry {
                    scheme: TypeScheme {
                        vars: vec![v],
                        body: make_fn,
                    },
                    symbol_id: None,
                },
            );
        }
    }
    let get_fn = arr(arena, cell, tv);
    let set_fn = arr2(arena, cell, tv, p.unit);
    let xchg_fn = arr2(arena, cell, tv, tv);
    let cas_tail = arr2(arena, tv, tv, p.boolean);
    let cas_fn = arr(arena, cell, cas_tail);
    m.values.insert(
        String::from("get"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![v],
                body: get_fn,
            },
            symbol_id: None,
        },
    );
    m.values.insert(
        String::from("set"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![v],
                body: set_fn,
            },
            symbol_id: None,
        },
    );
    m.values.insert(
        String::from("exchange"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![v],
                body: xchg_fn,
            },
            symbol_id: None,
        },
    );
    m.values.insert(
        String::from("compare_and_set"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![v],
                body: cas_fn,
            },
            symbol_id: None,
        },
    );
    let cell_int = arena.alloc(Ty::Constr {
        stamp,
        display_name: disp.to_owned(),
        args: vec![p.int],
    });
    let faa_fn = arr2(arena, cell_int, p.int, p.int);
    m.values.insert(
        String::from("fetch_and_add"),
        SigValueEntry {
            scheme: TypeScheme::mono(faa_fn),
            symbol_id: None,
        },
    );
    let step_fn = arr(arena, cell_int, p.unit);
    for sname in ["incr", "decr"] {
        m.values.insert(
            String::from(sname),
            SigValueEntry {
                scheme: TypeScheme::mono(step_fn),
                symbol_id: None,
            },
        );
    }
    m
}

/// Registers `String`, `Int`, `Float`, `Array`, `Iarray`, `List`, `Fun`, and `Lazy` prelude modules.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
pub(super) fn register_container_stdlib_modules(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    p: PreludePrims,
) {
    let mut str_mod = ModuleSigBody::default();
    str_mod
        .types
        .insert(String::from("t"), PrimTy::String.builtin_stamp());
    str_mod.values.insert(
        String::from("length"),
        SigValueEntry {
            scheme: TypeScheme::mono(arr(arena, p.string, p.int)),
            symbol_id: None,
        },
    );
    let str_sig = arena.alloc_sig(SemSig::Structure(Box::new(str_mod)));
    let str_stamp = arena.fresh_stamp();
    env.insert_module("String", str_stamp, str_sig, None);

    let mut int_mod = ModuleSigBody::default();
    int_mod
        .types
        .insert(String::from("t"), PrimTy::Int.builtin_stamp());
    for k in ["zero", "one", "minus_one", "max_int", "min_int"] {
        int_mod.values.insert(
            k.to_owned(),
            SigValueEntry {
                scheme: TypeScheme::mono(p.int),
                symbol_id: None,
            },
        );
    }
    let int_sig = arena.alloc_sig(SemSig::Structure(Box::new(int_mod)));
    let int_stamp = arena.fresh_stamp();
    env.insert_module("Int", int_stamp, int_sig, None);

    register_float_and_floatarray_prelude(arena, env, p);
    register_seq_modules(arena, env, p);
    register_list_fun_lazy_modules(arena, env, p);
}

/// Registers built-in `floatarray` plus the `Float` and `Float.Array` prelude modules.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
pub(super) fn register_float_and_floatarray_prelude(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    p: PreludePrims,
) {
    let flt_arr_ty = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::ARRAY,
        display_name: String::from("array"),
        args: vec![p.float],
    });
    arena.register_type_decl(TypeDeclInfo {
        stamp: builtin_stamps::FLOATARRAY,
        display_name: String::from("floatarray"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(flt_arr_ty),
        kind: SemTypeKind::Alias(flt_arr_ty),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    env.insert_type("floatarray", builtin_stamps::FLOATARRAY, None);

    let mut flt_arr_mod = ModuleSigBody::default();
    flt_arr_mod
        .types
        .insert(String::from("t"), builtin_stamps::FLOATARRAY);
    let fa_ty = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::FLOATARRAY,
        display_name: String::from("Float.Array.t"),
        args: Vec::new(),
    });
    let fa_len_ty = arr(arena, fa_ty, p.int);
    let fa_read_ty = arr2(arena, fa_ty, p.int, p.float);
    let fa_write_tail = arr(arena, p.float, p.unit);
    let fa_write_ty = arr2(arena, fa_ty, p.int, fa_write_tail);
    let fa_make_ty = arr2(arena, p.int, p.float, fa_ty);
    let fa_create_ty = arr(arena, p.int, fa_ty);
    for (fname, fty) in [
        ("length", fa_len_ty),
        ("get", fa_read_ty),
        ("unsafe_get", fa_read_ty),
        ("set", fa_write_ty),
        ("unsafe_set", fa_write_ty),
        ("make", fa_make_ty),
        ("create", fa_create_ty),
    ] {
        flt_arr_mod.values.insert(
            fname.to_owned(),
            SigValueEntry {
                scheme: TypeScheme::mono(fty),
                symbol_id: None,
            },
        );
    }
    let flt_arr_sig = arena.alloc_sig(SemSig::Structure(Box::new(flt_arr_mod)));
    let flt_arr_stamp = arena.fresh_stamp();
    env.register_module_stamp(flt_arr_stamp, flt_arr_sig);

    let mut flt_mod = ModuleSigBody::default();
    flt_mod
        .types
        .insert(String::from("t"), PrimTy::Float.builtin_stamp());
    flt_mod
        .types
        .insert(String::from("floatarray"), builtin_stamps::FLOATARRAY);
    flt_mod.modules.insert(
        String::from("Array"),
        SigModuleEntry {
            stamp: flt_arr_stamp,
            sig_id: flt_arr_sig,
        },
    );
    flt_mod.values.insert(
        String::from("compare"),
        SigValueEntry {
            scheme: TypeScheme::mono(arr2(arena, p.float, p.float, p.int)),
            symbol_id: None,
        },
    );
    let flt_sig = arena.alloc_sig(SemSig::Structure(Box::new(flt_mod)));
    let flt_stamp = arena.fresh_stamp();
    env.insert_module("Float", flt_stamp, flt_sig, None);
}

/// Registers `Array` and `Iarray` prelude modules.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
pub(super) fn register_seq_modules(arena: &mut TypeArena, env: &mut LexicalEnv, p: PreludePrims) {
    for (mod_name, stamp, ty_name, mutable_set) in [
        ("Array", builtin_stamps::ARRAY, "array", true),
        ("Iarray", builtin_stamps::IARRAY, "iarray", false),
    ] {
        let mut m = ModuleSigBody::default();
        m.types.insert(String::from("t"), stamp);
        let (v, tv) = arena.fresh_var(TypeLevel::ROOT);
        let cty = arena.alloc(Ty::Constr {
            stamp,
            display_name: ty_name.to_owned(),
            args: vec![tv],
        });
        let len_fn = arr(arena, cty, p.int);
        let get_fn = arr2(arena, cty, p.int, tv);
        m.values.insert(
            String::from("length"),
            SigValueEntry {
                scheme: TypeScheme {
                    vars: vec![v],
                    body: len_fn,
                },
                symbol_id: None,
            },
        );
        for gname in ["get", "unsafe_get"] {
            m.values.insert(
                gname.to_owned(),
                SigValueEntry {
                    scheme: TypeScheme {
                        vars: vec![v],
                        body: get_fn,
                    },
                    symbol_id: None,
                },
            );
        }
        if mutable_set {
            m.types
                .insert(String::from("floatarray"), builtin_stamps::FLOATARRAY);
            let set_tail = arr(arena, tv, p.unit);
            let set_fn = arr2(arena, cty, p.int, set_tail);
            for sname in ["set", "unsafe_set"] {
                m.values.insert(
                    sname.to_owned(),
                    SigValueEntry {
                        scheme: TypeScheme {
                            vars: vec![v],
                            body: set_fn,
                        },
                        symbol_id: None,
                    },
                );
            }
            let make_fn = arr2(arena, p.int, tv, cty);
            m.values.insert(
                String::from("make"),
                SigValueEntry {
                    scheme: TypeScheme {
                        vars: vec![v],
                        body: make_fn,
                    },
                    symbol_id: None,
                },
            );
        }
        let msig = arena.alloc_sig(SemSig::Structure(Box::new(m)));
        let mstamp = arena.fresh_stamp();
        env.insert_module(mod_name, mstamp, msig, None);
    }
}

/// Registers `List`, `Fun`, and `Lazy` prelude modules.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
pub(super) fn register_list_fun_lazy_modules(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    p: PreludePrims,
) {
    let mut list_mod = ModuleSigBody::default();
    list_mod
        .types
        .insert(String::from("t"), builtin_stamps::LIST);
    let (va, ta) = arena.fresh_var(TypeLevel::ROOT);
    let (vb, tb) = arena.fresh_var(TypeLevel::ROOT);
    let la = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![ta],
    });
    let lb = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![tb],
    });
    let f_ab = arr(arena, ta, tb);
    let map_fn = arr2(arena, f_ab, la, lb);
    let len_fn = arr(arena, la, p.int);
    list_mod.values.insert(
        String::from("map"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![va, vb],
                body: map_fn,
            },
            symbol_id: None,
        },
    );
    list_mod.values.insert(
        String::from("length"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![va],
                body: len_fn,
            },
            symbol_id: None,
        },
    );
    let list_sig = arena.alloc_sig(SemSig::Structure(Box::new(list_mod)));
    let list_stamp = arena.fresh_stamp();
    env.insert_module("List", list_stamp, list_sig, None);

    let mut fun_mod = ModuleSigBody::default();
    let (vf, tvf) = arena.fresh_var(TypeLevel::ROOT);
    let id_fn = arr(arena, tvf, tvf);
    fun_mod.values.insert(
        String::from("id"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![vf],
                body: id_fn,
            },
            symbol_id: None,
        },
    );
    let fun_sig = arena.alloc_sig(SemSig::Structure(Box::new(fun_mod)));
    let fun_stamp = arena.fresh_stamp();
    env.insert_module("Fun", fun_stamp, fun_sig, None);

    let mut lazy_mod = ModuleSigBody::default();
    lazy_mod
        .types
        .insert(String::from("t"), builtin_stamps::LAZY_T);
    let (vlz, tvlz) = arena.fresh_var(TypeLevel::ROOT);
    let lty = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LAZY_T,
        display_name: String::from("lazy_t"),
        args: vec![tvlz],
    });
    let force_fn = arr(arena, lty, tvlz);
    lazy_mod.values.insert(
        String::from("force"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![vlz],
                body: force_fn,
            },
            symbol_id: None,
        },
    );
    let lazy_sig = arena.alloc_sig(SemSig::Structure(Box::new(lazy_mod)));
    let lazy_stamp = arena.fresh_stamp();
    env.insert_module("Lazy", lazy_stamp, lazy_sig, None);

    register_oo_and_location_prelude(arena, env, p);
}

/// Registers the `Oo` (`id`, `copy`) prelude module and built-in `__LINE__` / `__FILE__` / `__MODULE__` / `__LOC__` / `__FUNCTION__` / `__POS__` location values.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
pub(super) fn register_oo_and_location_prelude(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    p: PreludePrims,
) {
    let mut oo_mod = ModuleSigBody::default();
    let (_, id_obj_ty) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::new(),
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: TypeLevel::new(u32::MAX),
    });
    let (_, copy_obj_ty) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::new(),
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: TypeLevel::new(u32::MAX),
    });
    let id_fn = arr(arena, id_obj_ty, p.int);
    let copy_fn = arr(arena, copy_obj_ty, copy_obj_ty);
    oo_mod.values.insert(
        String::from("id"),
        SigValueEntry {
            scheme: TypeScheme::mono(id_fn),
            symbol_id: None,
        },
    );
    oo_mod.values.insert(
        String::from("copy"),
        SigValueEntry {
            scheme: TypeScheme::mono(copy_fn),
            symbol_id: None,
        },
    );
    let oo_sig = arena.alloc_sig(SemSig::Structure(Box::new(oo_mod)));
    let oo_stamp = arena.fresh_stamp();
    env.insert_module("Oo", oo_stamp, oo_sig, None);

    env.insert_value("__LINE__", TypeScheme::mono(p.int), None);
    for loc_str in ["__FILE__", "__MODULE__", "__LOC__", "__FUNCTION__"] {
        env.insert_value(loc_str, TypeScheme::mono(p.string), None);
    }
    let pos_ty = arena.alloc(Ty::Tuple(vec![
        (None, p.string),
        (None, p.int),
        (None, p.int),
        (None, p.int),
    ]));
    env.insert_value("__POS__", TypeScheme::mono(pos_ty), None);
    register_bigarray_prelude(arena, env, p);
}

/// Registers the built-in `Bigarray` (`kind`, `layout`, `Array0..Array3`, `Genarray`) prelude module
/// so `base.{i1, ..., iN}` indexing resolves `Bigarray.<Sub>.{get,set}` even without `-I stdlib`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
pub(super) fn register_bigarray_prelude(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    p: PreludePrims,
) {
    for (stamp, disp, arity) in [
        (builtin_stamps::BA_C_LAYOUT, "Bigarray.c_layout", 0_usize),
        (
            builtin_stamps::BA_FORTRAN_LAYOUT,
            "Bigarray.fortran_layout",
            0,
        ),
        (builtin_stamps::BA_LAYOUT, "Bigarray.layout", 1),
        (builtin_stamps::BA_KIND, "Bigarray.kind", 2),
        (builtin_stamps::BA_GENARRAY, "Bigarray.Genarray.t", 3),
        (builtin_stamps::BA_ARRAY0, "Bigarray.Array0.t", 3),
        (builtin_stamps::BA_ARRAY1, "Bigarray.Array1.t", 3),
        (builtin_stamps::BA_ARRAY2, "Bigarray.Array2.t", 3),
        (builtin_stamps::BA_ARRAY3, "Bigarray.Array3.t", 3),
    ] {
        let mut pvars = Vec::with_capacity(arity);
        for _ in 0..arity {
            pvars.push(arena.fresh_var(TypeLevel::ROOT).0);
        }
        arena.register_type_decl(TypeDeclInfo {
            stamp,
            display_name: disp.to_owned(),
            param_vars: pvars,
            variances: vec![Variance::Invariant; arity],
            injectivities: vec![InjectivityFlag::Injective; arity],
            manifest: None,
            kind: SemTypeKind::Abstract,
            private_flag: PrivateFlag::Public,
            unboxed: UnboxedFlag::Boxed,
            local_scope_depth: None,
        });
    }
    let mut ba_mod = ModuleSigBody::default();
    for (tname, st) in [
        ("kind", builtin_stamps::BA_KIND),
        ("layout", builtin_stamps::BA_LAYOUT),
        ("c_layout", builtin_stamps::BA_C_LAYOUT),
        ("fortran_layout", builtin_stamps::BA_FORTRAN_LAYOUT),
    ] {
        ba_mod.types.insert(tname.to_owned(), st);
    }
    register_bigarray_submodules(arena, env, p, &mut ba_mod);
    let ba_sig = arena.alloc_sig(SemSig::Structure(Box::new(ba_mod)));
    let ba_stamp = arena.fresh_stamp();
    env.insert_module("Bigarray", ba_stamp, ba_sig, None);
}

/// Populates `Array0`, `Array1`, `Array2`, `Array3`, and `Genarray` inside `ba_mod`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
/// * `ba_mod` - Parent `Bigarray` [`ModuleSigBody`].
pub(super) fn register_bigarray_submodules(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    p: PreludePrims,
    ba_mod: &mut ModuleSigBody,
) {
    let int_arr = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::ARRAY,
        display_name: String::from("array"),
        args: vec![p.int],
    });
    for (sub_name, stamp, disp, rank_opt) in [
        (
            "Array0",
            builtin_stamps::BA_ARRAY0,
            "Bigarray.Array0.t",
            Some(0_usize),
        ),
        (
            "Array1",
            builtin_stamps::BA_ARRAY1,
            "Bigarray.Array1.t",
            Some(1),
        ),
        (
            "Array2",
            builtin_stamps::BA_ARRAY2,
            "Bigarray.Array2.t",
            Some(2),
        ),
        (
            "Array3",
            builtin_stamps::BA_ARRAY3,
            "Bigarray.Array3.t",
            Some(3),
        ),
        (
            "Genarray",
            builtin_stamps::BA_GENARRAY,
            "Bigarray.Genarray.t",
            None,
        ),
    ] {
        let sub_sig = build_bigarray_submodule_sig(arena, p, int_arr, (stamp, disp, rank_opt));
        let sub_st = arena.fresh_stamp();
        env.register_module_stamp(sub_st, sub_sig);
        ba_mod.modules.insert(
            sub_name.to_owned(),
            SigModuleEntry {
                stamp: sub_st,
                sig_id: sub_sig,
            },
        );
    }
}

/// Synthesizes the signature of one `Bigarray` submodule (`Array0..Array3` or `Genarray`).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `p` - Cached [`PreludePrims`].
/// * `int_arr` - Pre-allocated `int array` [`TypeId`].
/// * `spec` - Triple `(type_stamp, display_name, fixed_rank)` for the submodule's `t`.
///
/// # Returns
/// Allocated [`SigId`] exporting `t`, `get`, `unsafe_get`, `set`, and `unsafe_set`.
pub(super) fn build_bigarray_submodule_sig(
    arena: &mut TypeArena,
    p: PreludePrims,
    int_arr: TypeId,
    spec: (StampId, &str, Option<usize>),
) -> SigId {
    let (stamp, disp, rank_opt) = spec;
    let mut sub = ModuleSigBody::default();
    sub.types.insert(String::from("t"), stamp);
    let (va, ta) = arena.fresh_var(TypeLevel::ROOT);
    let (vb, tb) = arena.fresh_var(TypeLevel::ROOT);
    let (vc, tc) = arena.fresh_var(TypeLevel::ROOT);
    let ba_ty = arena.alloc(Ty::Constr {
        stamp,
        display_name: disp.to_owned(),
        args: vec![ta, tb, tc],
    });
    let (get_body, set_body) = if let Some(rank) = rank_opt {
        let mut g_tail = ta;
        let mut s_tail = arr(arena, ta, p.unit);
        for _ in 0..rank {
            g_tail = arr(arena, p.int, g_tail);
            s_tail = arr(arena, p.int, s_tail);
        }
        (arr(arena, ba_ty, g_tail), arr(arena, ba_ty, s_tail))
    } else {
        let set_tail = arr(arena, ta, p.unit);
        (
            arr2(arena, ba_ty, int_arr, ta),
            arr2(arena, ba_ty, int_arr, set_tail),
        )
    };
    for gname in ["get", "unsafe_get"] {
        sub.values.insert(
            gname.to_owned(),
            SigValueEntry {
                scheme: TypeScheme {
                    vars: vec![va, vb, vc],
                    body: get_body,
                },
                symbol_id: None,
            },
        );
    }
    for sname in ["set", "unsafe_set"] {
        sub.values.insert(
            sname.to_owned(),
            SigValueEntry {
                scheme: TypeScheme {
                    vars: vec![va, vb, vc],
                    body: set_body,
                },
                symbol_id: None,
            },
        );
    }
    arena.alloc_sig(SemSig::Structure(Box::new(sub)))
}
