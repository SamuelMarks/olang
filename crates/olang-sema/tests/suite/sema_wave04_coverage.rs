// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Wave 04 coverage tests for `olang-sema`: `format6` / `Printf` specifiers, `.ocmi` deferred
//! loading and self-prefix stripping, functor stamp alignment, `ModPath` formatting, and optional arrows.

use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::{
    SemaConfig, check_implementation, check_interface,
    cmi::{CompiledInterface, load_include_ocmi_dirs, register_decoded_cmi},
    emit_verified_cmi,
    modules::{substitute_mod_arrow_sig_in_ty, substitute_stamp_in_ty},
    resolve::{LexicalEnv, bootstrap_prelude, format_mod_path},
    types::{
        ModuleSigBody, PrimTy, SemFunctorParam, SemSig, SemTypeKind, Ty, TypeArena, TypeDeclInfo,
        TypeId, UnboxedFlag, builtin_stamps,
    },
};
use olang_syntax::ast::{ModPath, ParamLabel, PrivateFlag};
use olang_types::compiler::{LabelIdent, StampId, UpperIdent};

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
            tool: "sema_wave04_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Type-checks `src` as a `.ml` implementation unit and asserts zero warnings.
///
/// # Arguments
/// * `src` - OCaml 5.5.2 implementation source.
///
/// # Errors
/// Returns [`OlangError`] on semantic errors or unexpected warnings.
fn ok_ml(src: &str) -> OlangResult<()> {
    let typed = check_implementation(Path::new("wave04.ml"), src, &SemaConfig::default(), None)?;
    check(
        typed.warnings.is_empty(),
        &format!("unexpected warning in: {src}"),
    )
}

/// Asserts that `src` fails semantic analysis as expected.
///
/// # Arguments
/// * `src` - Ill-typed OCaml 5.5.2 source.
///
/// # Errors
/// Returns [`OlangError`] if `src` unexpectedly succeeds.
fn err_ml(src: &str) -> OlangResult<()> {
    check(
        check_implementation(
            Path::new("wave04_err.ml"),
            src,
            &SemaConfig::default(),
            None,
        )
        .is_err(),
        &format!("expected type error in: {src}"),
    )
}

/// Registers an abstract nullary [`TypeDeclInfo`] in `arena` and returns `(stamp, constr_ty)`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `display_name` - Qualified display name (`"Formal.t"`).
///
/// # Returns
/// Pair `(stamp, constr_ty)`.
fn register_abs_type(arena: &mut TypeArena, display_name: &str) -> (StampId, TypeId) {
    let stamp = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp,
        display_name: display_name.to_owned(),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let ty = arena.alloc(Ty::Constr {
        stamp,
        display_name: display_name.to_owned(),
        args: Vec::new(),
    });
    (stamp, ty)
}

/// Exercises `format6` / `format4` / `format` alias peeling, `Printf` conversion specifiers,
/// flags/widths/precisions, `@` escapes, raw strings, and non-`format6` shape rejection branches.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn format6_literals_and_printf_specifiers_covered() -> OlangResult<()> {
    ok_ml(
        r#"
        type ('a, 'b, 'c, 'd, 'e, 'f) format6 =
          (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) * string
        type ('a, 'b, 'c, 'd) format4 = ('a, 'b, 'c, 'c, 'c, 'd) format6
        type ('a, 'b, 'c) format = ('a, 'b, 'c, 'c) format4
        external sprintf : ('a, unit, string) format -> 'a = "caml_sprintf"

        let s_flags : string = sprintf "%-+ 0#*.*f %12.34f %.f" 8 2 3.14 2.5 1.0
        let s_nums : string =
          sprintf "%d%i%u%x%X%o %s%S %c%C %e%E%g%G%h%H%F %b%B"
            1 2 3 4 5 6 "a" "b" 'x' 'y' 1.0 2.0 3.0 4.0 5.0 6.0 7.0 true false
        let s_words : string =
          sprintf "%ld %Ld %nd %% %a %t" 1l 2L 3n (fun () (_n : int) -> "p") 99 (fun () -> "t")
        let s_at : string = sprintf "box@,sep and trailing@"
        let s_raw : string = sprintf {|raw %s|} "ok"
        "#,
    )?;
    err_ml(
        r#"
        type ('a, 'b, 'c, 'd, 'e, 'f) format6 =
          (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) * string
        type ('a, 'b, 'c, 'd) format4 = ('a, 'b, 'c, 'c, 'c, 'd) format6
        type ('a, 'b, 'c) format = ('a, 'b, 'c, 'c) format4
        external sprintf : ('a, unit, string) format -> 'a = "caml_sprintf"
        let s_trail_pct : string = sprintf "dangling%"
        "#,
    )?;

    for non_fmt_case in [
        r#"let _ : int * int * int = "a""#,
        r#"let _ : int * int = "a""#,
        r#"let _ : int * string = "a""#,
        r#"let _ : (int * int * int) * string = "a""#,
        r#"let _ : (int * string list) * string = "a""#,
        r#"let _ : (int list * string list) * string = "a""#,
        r#"let _ : (int option * string list) * string = "a""#,
        r#"let _ : ((x:int -> unit) option * string list) * string = "a""#,
        r#"let _ : ((int -> int -> int -> int -> int -> int -> int) option * string list) * string = "a""#,
    ] {
        err_ml(non_fmt_case)?;
    }
    Ok(())
}

/// Exercises `strip_unqualified_self_mod_prefix`, deferred multi-pass `load_include_ocmi_dirs`,
/// unresolvable `.ocmi` error reporting, and `register_decoded_cmi`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn cmi_self_prefix_deferred_loading_and_register_covered() -> OlangResult<()> {
    let self_pref_mli = r"
        module Outer : sig
          module Sub : sig
            type t
          end
        end
        module MySub : sig
          type k
        end
        module Sub : sig
          type u
          val combine : Outer.Sub.t -> MySub.k -> u -> u
        end
    ";
    let typed = check_interface(
        Path::new("/cmi/self_pref.mli"),
        self_pref_mli,
        &SemaConfig::default(),
        None,
    )?;
    let canonical = emit_verified_cmi(
        &typed,
        Path::new("/cmi/self_pref.mli"),
        &SemaConfig::default(),
        None,
    )?;
    check(
        canonical.contains("Outer.Sub.t")
            && canonical.contains("MySub.k")
            && canonical.contains("-> u -> u"),
        "self-module prefix stripped while preserving Outer.Sub.t and MySub.k",
    )?;

    check_deferred_and_broken_ocmi_dirs()
}

/// Exercises out-of-order `.ocmi` multi-pass resolution, `register_decoded_cmi`, and unresolvable `.ocmi` failure.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn check_deferred_and_broken_ocmi_dirs() -> OlangResult<()> {
    let mem = InMemoryFs::new();
    mem.create_dir_all(Path::new("/deferred"))?;
    let cfg_beta = SemaConfig {
        include_dirs: vec![PathBuf::from("/deferred")],
        emit_ocmi_output: Some(PathBuf::from("/deferred/beta.ocmi")),
        ..SemaConfig::default()
    };
    let beta_typed = check_interface(
        Path::new("/deferred/beta.mli"),
        "type t\nval v : t\n",
        &cfg_beta,
        Some(&mem),
    )?;
    let _ = emit_verified_cmi(
        &beta_typed,
        Path::new("/deferred/beta.mli"),
        &cfg_beta,
        Some(&mem),
    )?;

    let cfg_alpha = SemaConfig {
        include_dirs: vec![PathBuf::from("/deferred")],
        emit_ocmi_output: Some(PathBuf::from("/deferred/alpha.ocmi")),
        ..SemaConfig::default()
    };
    let alpha_typed = check_interface(
        Path::new("/deferred/alpha.mli"),
        "val wrap : Beta.t -> Beta.t\n",
        &cfg_alpha,
        Some(&mem),
    )?;
    let _ = emit_verified_cmi(
        &alpha_typed,
        Path::new("/deferred/alpha.mli"),
        &cfg_alpha,
        Some(&mem),
    )?;

    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);
    let count = load_include_ocmi_dirs(&[PathBuf::from("/deferred")], &mem, &mut arena, &mut env)?;
    check(count == 2, "deferred two-pass .ocmi loading succeeded")?;

    let beta_bytes = mem.read_bytes(Path::new("/deferred/beta.ocmi"))?;
    let beta_decoded =
        CompiledInterface::decode_bytes(Path::new("/deferred/beta.ocmi"), &beta_bytes)?;
    let mut reg_arena = TypeArena::new();
    let mut reg_env = LexicalEnv::new();
    bootstrap_prelude(&mut reg_arena, &mut reg_env);
    register_decoded_cmi(
        Path::new("/deferred/beta.ocmi"),
        &beta_decoded,
        &mut reg_arena,
        &mut reg_env,
    )?;

    mem.create_dir_all(Path::new("/broken"))?;
    for (fname, mname, sig_s) in [
        ("/broken/bad_a.ocmi", "Bad_a", "val x : MissingOne.t\n"),
        ("/broken/bad_b.ocmi", "Bad_b", "val y : MissingTwo.t\n"),
    ] {
        let raw = CompiledInterface {
            module_name: mname.to_owned(),
            canonical_signature: sig_s.to_owned(),
        }
        .encode_bytes();
        mem.write_bytes(Path::new(fname), &raw)?;
    }
    check(
        load_include_ocmi_dirs(
            &[PathBuf::from("/broken")],
            &mem,
            &mut reg_arena,
            &mut reg_env,
        )
        .is_err(),
        "unresolvable .ocmi directory fails cleanly",
    )
}

/// Exercises functor subsumption alignment, functor submodules, higher-order functors,
/// parameterized stamp replacement, and `substitute_stamp_in_ty` / `substitute_mod_arrow_sig_in_ty`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn functor_alignment_parameterized_stamps_and_subst_covered() -> OlangResult<()> {
    ok_ml(
        r"
        module AnonTarget : (sig type t end -> sig val k : int end) = functor (X : sig type t end) -> struct
          let k = 7
        end

        module HasSubFunctor : sig
          module SubF (X : sig type t end) : sig type u = X.t end
        end = struct
          module SubF (X : sig type t end) = struct type u = X.t end
        end

        module Higher (F : functor (X : sig end) -> sig end) : sig end = struct end
        module HigherAscribed : (functor (F : functor (X : sig end) -> sig end) -> sig end) = Higher

        module type BaseParam = sig
          type t
          type same = int
        end
        module MakeAligned (X : BaseParam) = struct
          type out = X.t list
          let id (v : X.t) : X.t = v
        end
        module AlignedView : functor (X : sig
          include BaseParam
          type extra
        end) -> sig
          type out = X.t list
          val id : X.t -> X.t
        end = MakeAligned

        module type WithExistingPrefix = sig
          module Base : sig type t end
          module Alias : module type of Base
        end

        module MakePoly (X : sig type 'a box end) = struct
          type wrapped = int X.box
        end
        module ListBox = struct
          type 'a box = 'a list
        end
        module PolyApp = MakePoly (ListBox)

        module NullarySeed (X : sig type t end) = struct
          type out = X.t option
        end
        module LeafArg = struct
          type t = Leaf
        end
        module LeafApp = NullarySeed (LeafArg)

        module type PolyDestruct = sig
          type 'a box
          val v : int box
        end with type 'a box := int

        module ExBacking = struct
          type backing = TagA
        end
        module type ReexportWithSubst = sig
          type t
          type u = t = TagA
        end with type t := ExBacking.backing
        ",
    )?;

    err_ml(
        "module BadSub : sig module SubF () : sig end end = struct module SubF = struct end end",
    )?;

    check_direct_stamp_subst_apis()
}

/// Exercises `substitute_stamp_in_ty` and `substitute_mod_arrow_sig_in_ty` edge cases directly.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn check_direct_stamp_subst_apis() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let (formal_t, formal_t_ty) = register_abs_type(&mut arena, "Formal.t");
    let (extra_st, _) = register_abs_type(&mut arena, "Formal.extra");
    let _ = register_abs_type(&mut arena, "Other.u");
    let (actual_t, _) = register_abs_type(&mut arena, "Actual.t");

    let mut arg_body = ModuleSigBody::default();
    arg_body.types.insert(String::from("t"), actual_t);
    let arg_sig = arena.alloc_sig(SemSig::Structure(Box::new(arg_body)));

    let mut formal_body = ModuleSigBody::default();
    formal_body.types.insert(String::from("t"), formal_t);
    formal_body.types.insert(String::from("extra"), extra_st);
    let formal_sig = arena.alloc_sig(SemSig::Structure(Box::new(formal_body)));
    let functor_sig = arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Unit,
        result: arg_sig,
    });
    let p_stamp = arena.fresh_stamp();

    let r1 = substitute_mod_arrow_sig_in_ty(
        &mut arena,
        formal_t_ty,
        Some(formal_sig),
        p_stamp,
        arg_sig,
    )?;
    let r2 = substitute_mod_arrow_sig_in_ty(
        &mut arena,
        formal_t_ty,
        Some(functor_sig),
        p_stamp,
        arg_sig,
    )?;
    let r3 = substitute_stamp_in_ty(
        &mut arena,
        formal_t_ty,
        p_stamp,
        arg_sig,
        actual_t,
        "Actual",
    )?;
    check(
        arena.format_type(r1) == "Actual.t"
            && arena.format_type(r2) == "Actual.t"
            && arena.format_type(r3) == "Actual.t",
        "module-dependent stamp substitution APIs",
    )
}

/// Exercises `format_mod_path` (`Ident`, `Dot`, `Apply`) and optional-parameter `Ty::Arrow` formatting.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn mod_path_formatting_and_optional_arrow_display_covered() -> OlangResult<()> {
    let mp_a = ModPath::Ident(UpperIdent::new("A")?);
    let mp_dot = ModPath::Dot(Box::new(mp_a.clone()), UpperIdent::new("F")?);
    let mp_app = ModPath::Apply(Box::new(mp_dot.clone()), Box::new(mp_a));
    check(
        format_mod_path(&mp_dot) == "A.F" && format_mod_path(&mp_app) == "A.F(A)",
        "format_mod_path Dot and Apply",
    )?;

    ok_ml(
        r"
        module Outer = struct
          module Inner = struct
            type custom = Mark
          end
        end
        let keep (v : Outer.Inner.custom) : Outer.Inner.custom = v
        ",
    )?;

    let opt_mli = check_interface(
        Path::new("opt_sig.mli"),
        "val step_fn : ?step:int -> unit -> int\n",
        &SemaConfig::default(),
        None,
    )?;
    let opt_canon = emit_verified_cmi(
        &opt_mli,
        Path::new("opt_sig.mli"),
        &SemaConfig::default(),
        None,
    )?;
    check(
        opt_canon.contains("?step:int -> unit -> int"),
        "optional parameter unwraps option in format_type",
    )?;

    let mut arena = TypeArena::new();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let list_ty = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![int_ty],
    });
    let non_opt_constr_arrow = arena.alloc(Ty::Arrow {
        label: ParamLabel::Optional(LabelIdent::new("step")?),
        domain: list_ty,
        codomain: int_ty,
    });
    check(
        arena.format_type(non_opt_constr_arrow) == "?step:int list -> int",
        "optional parameter with non-option Constr domain formats cleanly",
    )
}
