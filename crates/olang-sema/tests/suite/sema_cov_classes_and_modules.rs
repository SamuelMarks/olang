// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Coverage integration tests for `classes.rs` variance/subtyping and `modules.rs` functors/`module rec`.
//!
//! SPEC: specs/02-language-spec.md#module-system
//! SPEC: specs/02-language-spec.md#classes-and-objects

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use olang_error::{OlangResult, warnings::OcamlWarningNumber};
use olang_sema::{
    SemaConfig, TypedModule, check_implementation, check_interface,
    checker::TypeChecker,
    classes::check_subtype,
    modules::{
        check_mod_expr, check_rec_modules, check_sig_items, emit_unexported_struct_unused_warnings,
        substitute_mod_arrow_sig_in_ty, substitute_stamp_in_ty,
    },
    resolve::{LexicalEnv, Namespace, SymbolTable, bootstrap_prelude},
    types::{
        ClassInfo, ModuleSigBody, ObjMethodEntry, ObjRowState, PolyRowState, PolyTagSpec, PrimTy,
        SemFunctorParam, SemSig, SemTypeKind, SigModuleEntry, SigOrderedItem, Ty, TypeArena,
    },
    unify::UnifySite,
};
use olang_syntax::{
    ast::{
        AstArena, ClosedFlag, ConstructorHead, Expr, ModExpr, ModPath, ModType, PolyVariantKind,
        PresenceFlag, PrivateFlag, QualIdent, RecModuleBinding, StructItem, VirtualFlag,
    },
    parser::parse_interface_with_source_map,
    source_map::SourceMap,
};
use olang_types::compiler::{StampId, TypeLevel};

use super::sema_cov_resolve_disambig::{ensure, mk_ctor, mk_field, mk_type_decl, upper, zero_span};

/// Checks an OCaml `.ml` snippet with default settings and returns the [`TypedModule`].
///
/// # Arguments
/// * `src` - OCaml 5.5 implementation source text.
///
/// # Returns
/// Elaborated [`TypedModule`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if semantic checking fails.
pub(super) fn check_ml(src: &str) -> OlangResult<TypedModule> {
    check_implementation(Path::new("cov_test.ml"), src, &SemaConfig::default(), None)
}

/// Checks an OCaml `.mli` snippet with default settings and returns the [`TypedModule`].
///
/// # Arguments
/// * `src` - OCaml 5.5 interface source text.
///
/// # Returns
/// Elaborated [`TypedModule`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if interface checking fails.
fn check_mli(src: &str) -> OlangResult<TypedModule> {
    check_interface(Path::new("cov_test.mli"), src, &SemaConfig::default(), None)
}

/// Asserts that checking `src` as `.ml` fails with an error containing `needle`.
///
/// # Arguments
/// * `src` - Ill-typed OCaml 5.5 implementation source.
/// * `needle` - Expected diagnostic substring.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if `src` succeeds or the rendered error omits `needle`.
fn expect_err_ml(src: &str, needle: &str) -> OlangResult<()> {
    let Err(err) = check_ml(src) else {
        return ensure(false, &format!("expected error '{needle}' for: {src}"));
    };
    let text = err
        .format_compiler_diagnostic()
        .unwrap_or_else(|| err.to_string());
    ensure(
        text.contains(needle),
        &format!("expected '{needle}', got '{text}'"),
    )
}

/// Builds a minimal [`ClassInfo`] for lexical environment and signature tests.
///
/// # Arguments
/// * `name` - Class or class-type identifier.
/// * `stamp` - Class [`StampId`].
/// * `ctor_ty` - Constructor/object [`olang_sema::types::TypeId`].
///
/// # Returns
/// Populated [`ClassInfo`].
pub(super) fn mk_class_info(
    name: &str,
    stamp: StampId,
    ctor_ty: olang_sema::types::TypeId,
) -> ClassInfo {
    ClassInfo {
        stamp,
        name: name.to_owned(),
        type_params: Vec::new(),
        virtual_flag: VirtualFlag::Concrete,
        constructor_ty: ctor_ty,
        public_methods: BTreeMap::new(),
        private_methods: BTreeMap::new(),
        virtual_members: BTreeSet::new(),
        inst_vars: BTreeMap::new(),
    }
}

/// Exercises contravariant `[-'a]` and bivariant `[+-'a]` class variance checks, polarity walks,
/// `class type` / `class` attributed & floating fields, and extension error branches.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
#[test]
fn classes_variance_polarities_and_extensions_covered() -> OlangResult<()> {
    let valid_src = r#"
        module type S = sig end
        module type BoxS = sig type t end
        type +-'a biv_phantom = int
        type -'a contra_sink = 'a -> unit

        class [-'a] valid_contra = object
          method consume (_ : 'a) = ()
          method via_contra : 'a contra_sink = fun _ -> ()
        end

        class [+-'a] valid_biv = object
          method ghost : 'a biv_phantom = 0
        end

        class ['a] constrained_param = object
          constraint 'a = int
          method m : 'a = 42 [@@inline]
        end

        class ['a] rich_polarities (x : 'a) = object
          method mod_fn (module M : S) : 'a = x
          method pvar : [< `Empty | `One of 'a | `Conj of 'a & int ] -> 'a = fun _ -> x
        end

        class ['a] pkg_polarities (p : (module BoxS with type t = 'a)) = object
          method pkg = p
        end

        class type ['a] mod_arrow_ct = object
          method mod_fn : (module M : S) -> 'a
        end

        class type fancy_ct = object
          [@@@ocaml.doc "floating in class sig"]
          method m : int [@@deprecated "attr on class sig field"]
        end
    "#;
    let _ = check_ml(valid_src)?;

    for (bad_src, expected) in [
        (
            "class [-'a] bad_contra (x : 'a) = object method get = x end",
            "contravariant '-' class parameter",
        ),
        (
            "class [+-'a] bad_biv_pos (x : 'a) = object method get = x end",
            "bivariant '+-' class parameter",
        ),
        (
            "class [+-'a] bad_biv_neg = object method put (_ : 'a) = () end",
            "bivariant '+-' class parameter",
        ),
        ("class bad_ce = [%unknown_ce]", "unknown_ce"),
        ("class type bad_ct = [%unknown_ct]", "unknown_ct"),
        (
            "class type bad_csf = object [%%unknown_csf] end",
            "unknown_csf",
        ),
        ("class bad_cf = object [%%unknown_cf] end", "unknown_cf"),
    ] {
        expect_err_ml(bad_src, expected)?;
    }
    Ok(())
}

/// Exercises `inherit` / `inherit!` (`W7`, `W13`), `subtype_mod_arrows`, and row/conjunctive subtyping.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
#[test]
fn classes_inheritance_overrides_and_subtyping_covered() -> OlangResult<()> {
    let mut cfg = SemaConfig::default();
    cfg.warning_filters.apply_warning_spec("+7+13")?;
    let oop_src = r"
        class val_base = object val x = 1 end
        class meth_base = object method m = 1 end
        class virtual virt_base = object
          val virtual x : int
          method virtual m : int
        end

        class warn_overrides = object
          val x = 2
          method m = 2
          inherit val_base as _unused_anc
          inherit meth_base
        end

        class bang_val_only = object
          val x = 3
          inherit! val_base
        end

        class concrete_before_virt_parent = object
          val x = 4
          method m = 4
          inherit virt_base
        end

        class virtual virt_redecl = object
          val x = 5
          val virtual x : int
          method m = 5
          method virtual m : int
          inherit val_base
        end

        module type S1 = sig type t val a : int end
        module type S2 = sig type t val a : int val b : int end
        let f_sub : (module M : S1) -> < x : int; y : int > =
          fun (module M : S1) -> object method x = M.a method y = 0 end
        let f_sup : (module M : S2) -> < x : int > =
          (f_sub :> (module M : S2) -> < x : int >)
    ";
    let typed = check_implementation(Path::new("oop_overrides.ml"), oop_src, &cfg, None)?;
    ensure(
        typed
            .warnings
            .iter()
            .any(|w| w.warning_number() == Some(OcamlWarningNumber::METHOD_OVERRIDE))
            && typed.warnings.iter().any(|w| {
                w.warning_number() == Some(OcamlWarningNumber::INSTANCE_VARIABLE_OVERRIDE)
            }),
        "W7 and W13 emitted on unflagged inherit concrete overrides",
    )?;

    expect_err_ml(
        r"
        module type S1 = sig val a : int end
        module type S2 = sig val a : int val b : int end
        let f2 : (module M : S2) -> int = fun (module M : S2) -> M.b
        let bad = (f2 :> (module M : S1) -> int)
        ",
        "module-dependent parameter signature mismatch",
    )?;
    expect_err_ml(
        "let bad (x : [> `A ]) = (x :> [ `A ])",
        "cannot coerce an open",
    )?;

    check_direct_subtyping_rows_and_conjunctive_tags()
}

/// Exercises `check_subtype` on open-var-to-object with private methods excluded and conjunctive poly tags.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
fn check_direct_subtyping_rows_and_conjunctive_tags() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let site = UnifySite {
        file: PathBuf::from("sub.ml"),
        line: 1,
        column: 1,
    };
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let str_ty = arena.alloc(Ty::Prim(PrimTy::String));
    let (_, var_ty) = arena.fresh_var(TypeLevel::ROOT);

    let mut methods = BTreeMap::new();
    methods.insert(
        String::from("pub_m"),
        ObjMethodEntry {
            ty: int_ty,
            visibility: PrivateFlag::Public,
        },
    );
    methods.insert(
        String::from("priv_m"),
        ObjMethodEntry {
            ty: str_ty,
            visibility: PrivateFlag::Private,
        },
    );
    let (_, target_obj) = arena.alloc_obj_row(ObjRowState {
        methods,
        open_flag: ClosedFlag::Closed,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    check_subtype(&mut arena, var_ty, target_obj, &site)?;
    let var_root = arena.repr(var_ty)?;
    if let Ty::Object(oid) = *arena.get(var_root)? {
        let (_, row) = arena.repr_obj_row(oid)?;
        ensure(
            row.methods.contains_key("pub_m") && !row.methods.contains_key("priv_m"),
            "private methods excluded from coerced open object row",
        )?;
    } else {
        return ensure(false, "expected Ty::Object after var coercion");
    }

    check_conjunctive_poly_tag_subtyping(&mut arena, int_ty, &site)
}

/// Exercises `subtype_poly_tag_specs` across single and conjunctive polymorphic variant tag specs.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `int_ty` - Primitive `int` [`olang_sema::types::TypeId`].
/// * `site` - Diagnostic [`UnifySite`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
fn check_conjunctive_poly_tag_subtyping(
    arena: &mut TypeArena,
    int_ty: olang_sema::types::TypeId,
    site: &UnifySite,
) -> OlangResult<()> {
    let mk_closed_poly = |arena: &mut TypeArena, spec: PolyTagSpec| -> olang_sema::types::TypeId {
        let mut tags = BTreeMap::new();
        tags.insert(String::from("T"), spec);
        arena
            .alloc_poly_row(PolyRowState {
                kind: PolyVariantKind::Closed,
                tags,
                gt_tags: BTreeSet::new(),
                row_tail: None,
                link: None,
                level: TypeLevel::ROOT,
            })
            .1
    };

    let s_int = mk_closed_poly(arena, PolyTagSpec::Single(int_ty));
    let c1_abs = mk_closed_poly(
        arena,
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Absent,
            payloads: vec![int_ty],
        },
    );
    let c1_abs_dup = mk_closed_poly(
        arena,
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Absent,
            payloads: vec![int_ty],
        },
    );
    let c2_abs = mk_closed_poly(
        arena,
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Absent,
            payloads: vec![int_ty, int_ty],
        },
    );
    let c1_pres = mk_closed_poly(
        arena,
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Present,
            payloads: vec![int_ty],
        },
    );
    let c1_pres_dup = mk_closed_poly(
        arena,
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Present,
            payloads: vec![int_ty],
        },
    );

    check_subtype(arena, s_int, c2_abs, site)?;
    check_subtype(arena, c1_abs, s_int, site)?;
    check_subtype(arena, c1_abs, c1_abs_dup, site)?;
    check_subtype(arena, c1_pres, c1_pres_dup, site)?;
    ensure(
        check_subtype(arena, c2_abs, s_int, site).is_err()
            && check_subtype(arena, c1_abs, c2_abs, site).is_err()
            && check_subtype(arena, c1_pres, c1_abs, site).is_err(),
        "conjunctive poly tag arity and empty_present mismatches rejected",
    )
}

/// Exercises `with module type =` / `:=`, alerts, floating attrs, `W67`, `W73`, nested functor submodules,
/// and `substitute_mod_arrow_sig_in_ty` / `substitute_stamp_in_ty`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
#[test]
fn modules_with_modtype_alerts_floating_attrs_and_functors_covered() -> OlangResult<()> {
    let mut cfg = SemaConfig::default();
    cfg.warning_filters.apply_warning_spec("+67+73")?;

    let src = r#"
        [@@@alert "-deprecated"]
        [@@@alert]
        [@@@ocaml.text]
        [@@@warnerror "-67"]

        module ConcreteT = struct type t = A | B end
        module type Base = sig
          type t = ConcreteT.t = A | B
          type iv_t
          val v : int
          module type TargetMT
          module type KeepMT = sig end
          module Sub : sig module type InnerMT end
          class iv_cls : object val iv : iv_t method m : iv_t end
        end

        module type Refined = Base
          with type t = ConcreteT.t = A | B
          and type iv_t = int
          and module type TargetMT = sig val z : int end
          and module type Sub.InnerMT = sig val w : int end

        module type Erased = Base
          with module type TargetMT := sig end
          and module type Sub.InnerMT := sig end

        type ext_base = ..
        type ext_base += OldExt [@@deprecated "old ext"]
        module[@deprecated "old mod"] DepMod = struct let x = 1 end
        module type DepMT = sig end [@@deprecated "old mt"]

        (** rec doc *)
        module rec DocA : sig val f : int -> int end = struct let f x = x end
        (** cls doc *)
        class doc_cls = object method m = 1 end
        (** ct doc *)
        class type doc_ct = object method m : int end

        module BivSat : sig type +'a t end = struct type 'a t = int end
    "#;
    let _ = check_ml(src)?;
    let _ = check_mli(
        r#"
        module DepSigMod : sig end [@@deprecated "dep sig mod"]
        module type DepSigMT = sig end [@@deprecated "dep sig mt"]
        "#,
    )?;
    check_functors_nested_submodules_and_warnings(&cfg)?;
    check_module_negative_and_stamp_subst_cases()
}

/// Exercises `W67`, `W73`, nested functor submodules, contravariant functor alignment, and dependent submodules.
///
/// # Arguments
/// * `cfg` - [`SemaConfig`] with `+67+73` warning filters enabled.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
fn check_functors_nested_submodules_and_warnings(cfg: &SemaConfig) -> OlangResult<()> {
    let functor_src = r"
        module UnusedParam (X : sig end) = struct end
        module IgnoredParam (_ : sig end) = struct end
        module AppNested (X : sig type t end) = struct
          let x = 7
          module Sub = struct
            module Deep = struct type dt = X.t end
            type st = int
          end
          module SubFn (Y : sig end) = struct end
        end
        module ArgM = struct type t = int end
        let app_sub_ty : AppNested(ArgM).Sub.st = 1
        let app_deep_ty : AppNested(ArgM).Sub.Deep.dt = 2

        module GenNested () = struct
          module Sub = struct type gt = int end
        end
        module G1 = GenNested ()
        module G2 = GenNested (struct end)

        module ContraFunctor :
          functor (X : sig module Sub : sig type t end module Extra : sig end end) ->
            sig type out = X.Sub.t end =
          functor (X : sig module Sub : sig type t end end) ->
            struct type out = X.Sub.t end

        module type NestedDepS = sig module Sub : sig type t val v : t end end
        module ConcreteNestedDep = struct module Sub = struct type t = int let v = 9 end end
        let use_nested_dep (module M : NestedDepS) (x : M.Sub.t) : M.Sub.t = x
        let nested_dep_val : int = use_nested_dep (module ConcreteNestedDep) 5
    ";
    let typed = check_implementation(Path::new("mods_cov.ml"), functor_src, cfg, None)?;
    ensure(
        typed
            .warnings
            .iter()
            .any(|w| w.warning_number() == Some(OcamlWarningNumber::UNUSED_FUNCTOR_PARAMETER))
            && typed.warnings.iter().any(|w| {
                w.warning_number() == Some(OcamlWarningNumber::GENERATIVE_APPLICATION_EXPECTS_UNIT)
            }),
        "W67 and W73 emitted",
    )
}

/// Exercises negative `with module type`, floating filter spec errors, fatal `W73`, and `substitute_stamp_in_ty`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
fn check_module_negative_and_stamp_subst_cases() -> OlangResult<()> {
    for (bad_src, needle) in [
        (
            "module type S = sig end with module type Missing.T = sig end",
            "unbound submodule in 'with module type' path",
        ),
        (
            "module type S = sig module F (X : sig end) : sig end end with module type F.T = sig end",
            "cannot project 'with module type' through functor submodule",
        ),
        (
            "module type S = sig end with module type MissingT = sig end",
            "unbound module type in 'with module type'",
        ),
        ("[@@@alert \"???invalid???\"]", "alert"),
        ("[@@@warnerror \"???invalid???\"]", "warning"),
        (
            "[@@@warnerror \"+73\"]\nmodule F () = struct end\nmodule Bad = F (struct end)",
            "deprecated",
        ),
        (
            "module F () = struct end\nmodule Bad = F (struct let x = 1 end)",
            "functor argument mismatch",
        ),
        ("module Bad = [%unknown_mod_expr]", "unknown_mod_expr"),
        ("module type Bad = [%unknown_mod_type]", "unknown_mod_type"),
    ] {
        expect_err_ml(bad_src, needle)?;
    }

    check_nested_submodule_stamp_substitution()
}

/// Exercises `substitute_mod_arrow_sig_in_ty` and `substitute_stamp_in_ty` across nested structure/functor submodules.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
fn check_nested_submodule_stamp_substitution() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let cand_st = arena.fresh_stamp();
    arena.register_type_decl(mk_type_decl(
        cand_st,
        "Formal.Sub.Deep.t",
        SemTypeKind::Abstract,
    ));
    let actual_st = arena.fresh_stamp();
    arena.register_type_decl(mk_type_decl(
        actual_st,
        "Actual.Sub.Deep.t",
        SemTypeKind::Abstract,
    ));

    let mut deep_body = ModuleSigBody::default();
    deep_body.types.insert(String::from("t"), actual_st);
    let deep_sig = arena.alloc_sig(SemSig::Structure(Box::new(deep_body)));

    let mut sub_body = ModuleSigBody::default();
    sub_body.modules.insert(
        String::from("Deep"),
        SigModuleEntry {
            stamp: arena.fresh_stamp(),
            sig_id: deep_sig,
        },
    );
    let sub_sig = arena.alloc_sig(SemSig::Structure(Box::new(sub_body)));

    let fn_sig = arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Unit,
        result: deep_sig,
    });

    let mut arg_body = ModuleSigBody::default();
    arg_body.modules.insert(
        String::from("Sub"),
        SigModuleEntry {
            stamp: arena.fresh_stamp(),
            sig_id: sub_sig,
        },
    );
    arg_body.modules.insert(
        String::from("FnSub"),
        SigModuleEntry {
            stamp: arena.fresh_stamp(),
            sig_id: fn_sig,
        },
    );
    let arg_sig = arena.alloc_sig(SemSig::Structure(Box::new(arg_body)));

    let mut formal_only = ModuleSigBody::default();
    formal_only.modules.insert(
        String::from("MissingInArg"),
        SigModuleEntry {
            stamp: arena.fresh_stamp(),
            sig_id: deep_sig,
        },
    );
    let formal_sig = arena.alloc_sig(SemSig::Structure(Box::new(formal_only)));

    let dep_ty = arena.alloc(Ty::Constr {
        stamp: cand_st,
        display_name: String::from("Formal.Sub.Deep.t"),
        args: Vec::new(),
    });
    let p_st1 = arena.fresh_stamp();
    let p_st2 = arena.fresh_stamp();
    let a_st2 = arena.fresh_stamp();
    let _ = substitute_mod_arrow_sig_in_ty(&mut arena, dep_ty, Some(formal_sig), p_st1, arg_sig)?;
    let subst_ty = substitute_stamp_in_ty(&mut arena, dep_ty, p_st2, arg_sig, a_st2, "Actual")?;
    ensure(subst_ty != dep_ty, "nested submodule stamp substituted")
}

/// Exercises `module rec` signature skeleton rebinding, Tarjan SCC class/lazy/open/pattern walks,
/// `emit_unexported_struct_unused_warnings`, and `splice_sig_body`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
#[test]
fn modules_rec_check_and_unexported_unused_warnings_covered() -> OlangResult<()> {
    let rec_src = r"
        module type BaseInc = sig
          type base_t = int
          module BaseSub : sig end
        end
        module type NestedRecS = sig
          module rec PeerA : sig
            include BaseInc
            type t = int
            module Sub : sig type u = int end
            module F (X : sig end) : sig end
            module rec Inner1 : sig type i1 = int end
            and Inner2 : sig type i2 = Inner1.i1 end
          end
        end

        module ExtM = struct
          type r = { a : int; b : int }
          type v = VA of int | VB of int
          let ( .%() ) (arr : int array) (i : int) = Array.get arr i
        end
        module IdFn (X : sig val f : int -> int end) = struct let run = X.f end

        module rec FnPeer : functor (X : sig end) -> sig end = functor (_ : sig end) -> struct end
        and HelperPeer : sig
          type adt = PureC
          exception PeerExn
          val f : int -> int
          module Sub : sig exception SubExn val k : int -> int end
        end = struct
          type adt = PureC
          exception PeerExn
          let rec f n =
            let rec local_id x = x in
            let fn_opt ?(opt = 1) y = local_id y + opt in
            let pat_check lst opt_v rec_v arr_v var_v =
              match (lst, opt_v, rec_v, arr_v, var_v) with
              | (hd :: (tl as _alias_tl), Some pv, { ExtM.a = ra; b }, [| av |], (ExtM.VA ov | ExtM.VB ov)) ->
                let ExtM.( _ ) = 0 in
                hd + List.length tl + pv + ra + b + av + ov
              | _ -> 0
            in
            for _ = 0 to 1 do () done;
            let a = 1 in
            let b = 2 in
            let _ = ({ ExtM.a; ExtM.b }, [| 1 |].ExtM.%(0)) in
            let class lc = object method m = 1 end in
            let _ = new lc in
            fn_opt n + pat_check [1] (Some 2) { ExtM.a = 1; b = 2 } [| 3 |] (ExtM.VA 4)
          module Sub = struct exception SubExn let k x = x end
        end
        and ConsumerPeer : sig
          val g : int -> int
          module SafeSub : sig val h : int -> int end
          val lz : int lazy_t
        end = struct
          open FnPeer
          open HelperPeer
          module NestedRec = struct
            module rec N1 : sig val z : int -> int end = struct let z x = x end
          end
          class c0 = object (_self) method m = 1 [@@inline] end
          class c_inh = object inherit c0 end
          class c1 (p : int) = object method m = p end
          class c_path = c0
          class c_fun = fun (_y : int) -> object method m = 0 end
          class c_app = c1 5
          class c_let = let v = 1 and fn z = z in object method m = fn v end
          class c_con = (c0 : object method m : int end)
          type loc_pun_r = { pun_a : int }
          let g n =
            let lam = fun ?(opt = 1) (type a) (y : int) -> y + opt in
            let pun_a = 1 in
            let _ = ({ pun_a }, List.length [], HelperPeer.PureC, Some 1, HelperPeer.Sub.SubExn, PeerExn, Sub.k) in
            lam (f n)
          module SafeSub = struct let h x = x end
          let lz = lazy (g 1)
        end
    ";
    let _ = check_ml(rec_src)?;
    check_synthetic_modpath_apply_in_mod_expr_and_rec()?;
    check_rec_negative_and_unused_struct_warnings()
}

/// Exercises `ModPath::Apply` inside `ModExpr::Path` and `RecDepWalker` via constructed [`AstArena`] nodes.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
fn check_synthetic_modpath_apply_in_mod_expr_and_rec() -> OlangResult<()> {
    let sp = zero_span();
    let sm = SourceMap::new(Path::new("synth_apply.ml"), "");
    let mut ast = AstArena::new();
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);
    let mut symbols = SymbolTable::new();

    let empty_sig = arena.alloc_sig(SemSig::Structure(Box::default()));
    let fn_param_st = arena.fresh_stamp();
    let fn_sig = arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Named {
            name: None,
            param_stamp: fn_param_st,
            sig_id: empty_sig,
        },
        result: empty_sig,
    });
    let fna_st = arena.fresh_stamp();
    let arga_st = arena.fresh_stamp();
    env.insert_module("FnA", fna_st, fn_sig, None);
    env.insert_module("ArgA", arga_st, empty_sig, None);

    let mp_apply = ModPath::Apply(
        Box::new(ModPath::Ident(upper("FnA")?)),
        Box::new(ModPath::Ident(upper("ArgA")?)),
    );
    let mod_expr_app = ast.alloc(ModExpr::Path(mp_apply.clone()), sp);
    let mut tc = TypeChecker::new(&ast, &sm, &mut arena, &mut env, &mut symbols);
    let _ = check_mod_expr(&mut tc, mod_expr_app)?;

    let ctor_expr = tc.ast;
    let _ = ctor_expr;
    let mut ast2 = AstArena::new();
    let e_ctor = ast2.alloc(
        Expr::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: Some(mp_apply.clone()),
                name: upper("Some")?,
            }),
            arg: None,
        },
        sp,
    );
    let it_eval = ast2.alloc(StructItem::Eval(e_ctor), sp);
    let inc_me = ast2.alloc(ModExpr::Path(mp_apply), sp);
    let it_inc = ast2.alloc(StructItem::Include(inc_me), sp);
    let me_struct = ast2.alloc(ModExpr::Struct(vec![it_eval, it_inc]), sp);
    let mt_empty = ast2.alloc(ModType::Sig(Vec::new()), sp);
    let rec_b = RecModuleBinding {
        name: upper("RecP")?,
        sig_ty: mt_empty,
        expr: me_struct,
        attrs: Vec::new(),
        span: sp,
    };
    let mut tc2 = TypeChecker::new(&ast2, &sm, &mut arena, &mut env, &mut symbols);
    let _ = check_rec_modules(&mut tc2, &[rec_b]);
    Ok(())
}

/// Exercises unsafe `module rec` class/extension edges, `emit_unexported_struct_unused_warnings`, and `splice_sig_body`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
fn check_rec_negative_and_unused_struct_warnings() -> OlangResult<()> {
    for (bad_src, needle) in [
        (
            r"
            module rec SafeP : sig val f : unit -> int end = struct
              let f = let _ = new ClsP.c in fun () -> 0
            end
            and ClsP : sig class c : object method m : int end end = struct
              open ClsP
              class d = c
              class c = object method m = SafeP.f () end
            end
            ",
            "unguarded eager dereference cycle",
        ),
        ("module rec A : sig end = [%bad_rec_me]", "bad_rec_me"),
        (
            "module rec A : sig end = struct class c = [%bad_rec_ce] end",
            "bad_rec_ce",
        ),
        (
            "[@@@warning \"+38\"]\n[@@@warnerror \"+38\"]\nmodule M : sig end = struct type t = .. type t += UnExt end",
            "unused extension constructor UnExt",
        ),
        (
            "[@@@warning \"+38\"]\n[@@@warnerror \"+38\"]\nmodule M : sig end = struct exception UnExn end",
            "unused exception UnExn",
        ),
        (
            "[@@@warning \"+34\"]\n[@@@warnerror \"+34\"]\nmodule M : sig end = struct type un_alias = int end",
            "unused type un_alias",
        ),
        (
            "[@@@warning \"+37\"]\n[@@@warnerror \"+37\"]\nmodule M : sig end = struct type v = UnCtor end",
            "unused constructor UnCtor",
        ),
        (
            "[@@@warning \"+69\"]\n[@@@warnerror \"+69\"]\nmodule M : sig end = struct type r = { un_f : int } end",
            "unused record field un_f",
        ),
    ] {
        expect_err_ml(bad_src, needle)?;
    }

    let mut cfg = SemaConfig::default();
    cfg.warning_filters
        .apply_warning_spec("+32+34+37+38+60+69")?;
    let unused_ok = r"
        module FunctorAscribed : functor (X : sig end) -> sig end = functor (_ : sig end) -> struct end
        module Sealed : sig
          type t = ..
          type t += ExpExt
        end = struct
          let _ok_val = 1
          type _ok_ty = int
          type used_ty = int
          let _ : used_ty = 0
          type t = ..
          type t += ExpExt | UsedExt | UnusedExt
          let _ = UsedExt
          exception UsedExn
          let _ = UsedExn
          type r = { _ok_f : int; used_f : int }
          let _ = fun (x : r) -> x.used_f
          include Effect.Shallow
        end
    ";
    let typed = check_implementation(Path::new("unused_struct.ml"), unused_ok, &cfg, None)?;
    ensure(
        typed
            .warnings
            .iter()
            .any(|w| w.warning_number() == Some(OcamlWarningNumber::UNUSED_EXTENSION)),
        "unused extension constructor warning emitted",
    )?;

    check_synthetic_unused_and_splice_branches()
}

/// Exercises synthetic [`ModuleSigBody`] branches in `emit_unexported_struct_unused_warnings` and `splice_sig_body`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
fn check_synthetic_unused_and_splice_branches() -> OlangResult<()> {
    let (unit, sm) = parse_interface_with_source_map(Path::new("inc.mli"), "include CustomInc\n")?;
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);
    let mut symbols = SymbolTable::new();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));

    let st1 = arena.fresh_stamp();
    let st2 = arena.fresh_stamp();
    let mut custom_inc = ModuleSigBody::default();
    custom_inc
        .ctor_candidates
        .insert(String::from("CandC"), vec![mk_ctor("CandC", st1, "t1")]);
    custom_inc
        .ctors
        .insert(String::from("TopC"), mk_ctor("TopC", st2, "t2"));
    custom_inc.field_candidates.insert(
        String::from("cand_f"),
        vec![mk_field("cand_f", st1, "r1", int_ty)],
    );
    custom_inc
        .fields
        .insert(String::from("top_f"), mk_field("top_f", st2, "r2", int_ty));
    custom_inc.record_field(mk_field("both_f", st1, "r1", int_ty));
    let inc_sig = arena.alloc_sig(SemSig::Structure(Box::new(custom_inc)));
    env.insert_mod_type("CustomInc", inc_sig, None);

    let mut tc = TypeChecker::new(&unit.arena, &sm, &mut arena, &mut env, &mut symbols);
    let spliced = check_sig_items(&mut tc, &unit.items)?;
    ensure(
        spliced.ctors.contains_key("CandC")
            && spliced.ctors.contains_key("TopC")
            && spliced.fields.contains_key("cand_f")
            && spliced.fields.contains_key("top_f"),
        "splice_sig_body handles asymmetric ctor/field maps",
    )?;

    let empty_ast = AstArena::new();
    let mut tc2 = TypeChecker::new(&empty_ast, &sm, &mut arena, &mut env, &mut symbols);
    let no_decl_st = tc2.arena.fresh_stamp();
    let var_st = tc2.arena.fresh_stamp();
    let rec_st = tc2.arena.fresh_stamp();
    tc2.arena.register_type_decl(mk_type_decl(
        var_st,
        "vt",
        SemTypeKind::Variant(vec![
            mk_ctor("_PrivC", var_st, "vt"),
            mk_ctor("NoSymC", var_st, "vt"),
        ]),
    ));
    let sym_priv_c = tc2
        .symbols
        .record_def(Namespace::Constructor, "_PrivC", None, None);
    let _ = sym_priv_c;
    tc2.arena.register_type_decl(mk_type_decl(
        rec_st,
        "rt",
        SemTypeKind::Record(vec![mk_field("no_sym_f", rec_st, "rt", int_ty)]),
    ));

    let mut impl_b = ModuleSigBody::default();
    impl_b.modules.insert(
        String::from("_HiddenSub"),
        SigModuleEntry {
            stamp: no_decl_st,
            sig_id: inc_sig,
        },
    );
    impl_b
        .ext_ctors
        .push(mk_ctor("_HiddenExt", no_decl_st, "ex"));
    impl_b.ext_ctors.push(mk_ctor("NoSymExt", no_decl_st, "ex"));
    impl_b
        .ordered_items
        .push(SigOrderedItem::Exception(String::from("_HiddenExn")));
    impl_b.types.insert(String::from("_no_decl"), no_decl_st);
    impl_b.types.insert(String::from("vt"), var_st);
    impl_b.types.insert(String::from("rt"), rec_st);

    let impl_sig = tc2.arena.alloc_sig(SemSig::Structure(Box::new(impl_b)));
    let targ_sig = tc2.arena.alloc_sig(SemSig::Structure(Box::default()));
    emit_unexported_struct_unused_warnings(&mut tc2, impl_sig, targ_sig, zero_span())
}
