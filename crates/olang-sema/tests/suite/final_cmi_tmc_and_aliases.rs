// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Canonical `.ocmi` stamp/prefix, `-no-alias-deps`, TMC, and modular-arrow branch coverage.

use super::final_checker_and_packages::{build_cmi_stamp_collector_tuple, register_sig_type_item};
use super::final_rows_and_unify::{check, dummy_site, run_impl};
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_ports::fs::FsPort;
use olang_ports::fs::InMemoryFs;
use olang_sema::SemaAliasDepsMode;
use olang_sema::SemaConfig;
use olang_sema::check_implementation;
use olang_sema::check_interface;
use olang_sema::checker::TypeChecker;
use olang_sema::cmi::format_sig_body_canonical;
use olang_sema::modules::check_sig_subsumption;
use olang_sema::modules::map_mod_arrow_sig_types;
use olang_sema::modules::remap_reexported_functor_param_types;
use olang_sema::patterns::analyze_match_arms;
use olang_sema::resolve::LexicalEnv;
use olang_sema::resolve::SymbolTable;
use olang_sema::resolve::bootstrap_prelude;
use olang_sema::types::CtorInfo;
use olang_sema::types::CtorPayload;
use olang_sema::types::Expansiveness;
use olang_sema::types::GadtFlag;
use olang_sema::types::ModuleSigBody;
use olang_sema::types::PrimTy;
use olang_sema::types::SemFunctorParam;
use olang_sema::types::SemSig;
use olang_sema::types::SemTypeKind;
use olang_sema::types::SigModuleEntry;
use olang_sema::types::SigOrderedItem;
use olang_sema::types::Ty;
use olang_sema::types::TypeArena;
use olang_sema::types::TypeDeclInfo;
use olang_sema::types::TypeId;
use olang_sema::types::TypeScheme;
use olang_sema::types::UnboxedFlag;
use olang_sema::unify::UnifyMode;
use olang_sema::unify::generalize;
use olang_sema::unify::unify;
use olang_syntax::ast::Expr;
use olang_syntax::ast::ParamLabel;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::StructItem;
use olang_syntax::parser::parse_implementation_with_source_map;
use olang_types::compiler::LabelIdent;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeLevel;
use olang_types::span::ByteOffset;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::path::Path;
use std::path::PathBuf;

/// Covers `collect_ty_referenced_stamps` (`ModArrow`, conjunctive/shared/OOB rows, `Object`, `Package`)
/// and `strip_prefix_occurrences_in_line` post-manifest guard in `cmi.rs`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failures.
#[test]
pub(super) fn cmi_canonical_stamps_and_prefix_guard_branches() -> OlangResult<()> {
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
    )?;

    // Also roundtrip an exact polymorphic variant (`PolyVariantKind::Exact`, `row_tail: None`,
    // `PolyTagSpec::Nullary`, `PolyTagSpec::Single`) through `.ocmi` v2 + canonical text.
    let exact_src = "type t = [ `NullTag | `OneTag of u ]\nand 'a open_pv = [> `NullTag | `OneTag of u ] as 'a\nand u = int\nmodule SubOf : sig type x = int type w = SingleCtor of x end\n";
    let exact_fs = InMemoryFs::new();
    let exact_typed = check_interface(
        Path::new("/src/exact_pv.mli"),
        exact_src,
        &SemaConfig::default(),
        Some(&exact_fs),
    )?;
    let (_, exact_cmi_bytes) = olang_sema::CompiledInterface::encode_v2_from_typed(&exact_typed)?;
    let (_, _, exact_graph_opt) =
        olang_sema::cmi::decode_binary_cmi_v2(Path::new("/src/exact_pv.ocmi"), &exact_cmi_bytes)?;
    check(exact_graph_opt.is_some(), "expected v2 graph for exact_pv")?;
    if let Some(exact_graph) = exact_graph_opt {
        let mut hyd_arena = TypeArena::new();
        let mut hyd_env = LexicalEnv::new();
        bootstrap_prelude(&mut hyd_arena, &mut hyd_env);
        let _ = exact_graph.hydrate_into_arena(
            Path::new("/src/exact_pv.ocmi"),
            &mut hyd_arena,
            &mut hyd_env,
        )?;
    }
    Ok(())
}

/// Appends `module Sub : sig type t = Outer.t = A of Sub.other end` to `body` for `cmi.rs` prefix-guard testing.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `body` - Enclosing [`ModuleSigBody`].
pub(super) fn append_sub_manifest_reexport_mod(arena: &mut TypeArena, body: &mut ModuleSigBody) {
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
pub(super) fn modules_and_resolve_no_alias_deps_and_subsumption_branches() -> OlangResult<()> {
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
pub(super) fn verify_ghost_submodule_type_alignment() -> OlangResult<()> {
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
pub(super) fn patterns_and_checker_custom_lists_or_gadt_diverge_and_tmc_branches() -> OlangResult<()>
{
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
pub(super) fn verify_patterns_custom_list_edge_cases() -> OlangResult<()> {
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
pub(super) fn optional_erasure_functor_include_and_mod_arrow_corpus_fixes_covered()
-> OlangResult<()> {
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
pub(super) fn exercise_arena_optional_erasure_and_poly_skolem_edges() -> OlangResult<()> {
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
pub(super) fn build_mod_arrow_remap_fixture_sig(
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
pub(super) fn exercise_mod_arrow_sig_map_remap_and_cross_unify_edges() -> OlangResult<()> {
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
pub(super) fn exercise_mod_arrow_subst_and_polarity_errors(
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
pub(super) fn exercise_mod_arrow_cross_unify_errors(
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
pub(super) fn expand_top_aliases_abstract_stop_and_poly_record_punning() -> OlangResult<()> {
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
