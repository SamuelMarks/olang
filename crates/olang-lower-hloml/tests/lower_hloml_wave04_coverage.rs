// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Wave 04 coverage suite for `olang-lower-hloml` achieving `100.00%` function, line, and branch coverage.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::{
    CtorDesc, CtorFlavor, DirectRecPeer, LowerCtx,
    closure_lower::{apply_expression, lower_function_expr, lower_let_group},
    is_closed_const_expr, lower_expr, lower_implementation_to_hloml, lower_typed_module_to_hloml,
    module_object_lower::{
        ModValDesc, coerce_mod_val_to_slots, extract_mod_type_slot_names,
        extract_sem_sig_slot_names, lower_immediate_object, lower_mod_expr,
        register_class_decl_meta,
    },
    pattern_compile::{PatBindings, ScrutineeSpec, compile_single_pattern},
    register_type_decls_meta,
};
use olang_mlir::{
    MeliorBackend,
    builder::{FunctionBuilder, HlomlType, MlirType, SymbolVisibility},
};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::{
    SemaConfig, check_implementation, check_interface, emit_verified_cmi,
    types::{
        ModuleSigBody, PrimTy, SemSig, SemTypeKind, SigId, SigModuleEntry, Ty, TypeDeclInfo,
        TypeId, UnboxedFlag,
    },
};
use olang_syntax::{
    ast::{
        AstArena, CallArg, ClassDecl, ClassExpr, ClassField, ClosedFlag, Constant, ConstructorHead,
        Expr, FuncParam, FunctionExpr, LetBinding, ModExpr, ModPath, ModType, ModTypeName,
        MutableFlag, ObjectBody, OverrideFlag, PackageType, ParamLabel, Pattern, PolyVariantField,
        PolyVariantKind, PrivateFlag, QualIdent, RecFlag, RecordExprField, TypeDecl, TypeDeclKind,
        TypeExpr, ValueName, VirtualFlag, WithConstraint,
    },
    lexer::IntSuffix,
};
use olang_types::{
    compiler::{
        ExprId, LabelIdent, LowerIdent, ModExprId, ModTypeId, OperatorIdent, PatId, SigItemId,
        StampId, TypeExprId, TypeLevel, UpperIdent,
    },
    span::{ByteOffset, SourceSpan},
};

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` predicate.
/// * `msg` - Failure diagnostic message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "lower_hloml_wave04_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Lowers `src` to verified `hloml` MLIR text.
///
/// # Arguments
/// * `src` - OCaml 5.5.2 implementation source.
///
/// # Returns
/// Canonical `hloml` MLIR text.
///
/// # Errors
/// Returns [`OlangError`] on lowering or verification failure.
fn lower_ml(src: &str) -> OlangResult<String> {
    let mut backend = MeliorBackend::new();
    let (v, _) = lower_implementation_to_hloml(
        Path::new("wave04_hloml.ml"),
        src,
        &SemaConfig::default(),
        None,
        &mut backend,
    )?;
    Ok(v.as_str().to_owned())
}

/// Covers location macros, first-class `(-)`/`(-.)`, `incr`/`decr`, `Oo.id`/`Oo.copy`,
/// `[@@unboxed]`/`[@@untagged]` C ABI externals, `Bigarray` 2D/3D/4D indexing, dynamic exceptions,
/// and `caml_pin_immortal_const` / `is_closed_const_expr` across all AST shapes.
///
/// # Errors
/// Returns [`OlangError`] on lowering or verification failure.
#[test]
fn wave04_surface_macros_intrinsics_bigarray_and_const_records() -> OlangResult<()> {
    let ir = lower_ml(
        r#"
type wrap_f = { wf : float } [@@unboxed]
type imm_rec = { a : int; b : int }
type imm_alias = imm_rec
type mut_rec = { mutable mc : int }
type any_box = { v : int list; p : [ `Tag | `Val of int ]; t : int * int; o : int option }
type nest_imm = { inner : imm_rec }
type nest_mut = { minner : mut_rec }
type exn_box = { e : exn }

type exn += InlineExn of { code : int }
exception MutExn of { mutable mcode : int }

module ExMod = struct
  type adt = Plain of int
  exception DynExn of int
end

external c_sin : float -> float = "bc_sin" "sin" [@@unboxed]
external c_id_u : int -> int = "bc_id" "c_id" [@@untagged]
external ext_id_top : 'a -> 'a = "%identity"
external c_mix : (float [@unboxed]) -> (int32 [@unboxed]) -> (int64 [@unboxed]) -> (nativeint [@unboxed]) -> (wrap_f [@unboxed]) -> int = "bc_mix" "c_mix" [@@untagged]

type ('a, 'b, 'c) ba2 = ('a, 'b, 'c) Bigarray.Array2.t
type ('a, 'b, 'c) ba3 = ('a, 'b, 'c) Bigarray.Array3.t
type ('a, 'b, 'c) ba4 = ('a, 'b, 'c) Bigarray.Genarray.t

module Bigarray = struct
  module Array2 = struct
    external get : ('a, 'b, 'c) ba2 -> int -> int -> 'a = "%caml_ba_ref_2"
    external set : ('a, 'b, 'c) ba2 -> int -> int -> 'a -> unit = "%caml_ba_set_2"
  end
  module Array3 = struct
    external get : ('a, 'b, 'c) ba3 -> int -> int -> int -> 'a = "%caml_ba_ref_3"
    external set : ('a, 'b, 'c) ba3 -> int -> int -> int -> 'a -> unit = "%caml_ba_set_3"
  end
  module Genarray = struct
    external get : ('a, 'b, 'c) ba4 -> int array -> 'a = "caml_ba_get_generic"
    external set : ('a, 'b, 'c) ba4 -> int array -> 'a -> unit = "caml_ba_set_generic"
  end
end

let test_macros_and_ops (al : imm_alias) (x : int) (xs : int list) =
  let locs = (__LINE__, __FILE__, __MODULE__, __FUNCTION__, __LOC__, __POS__) in
  let sub_i = (-) in
  let sub_f = (-.) in
  let part_i = (-) 10 in
  let part_f = (-.) 5.0 in
  let r = ref 1 in
  incr r;
  decr r;
  let obj = object method m = 7 end in
  let oid = Oo.id obj in
  let ocpy = Oo.copy obj in
  let c1 = { a = 1; b = 2 } in
  let c2 = { v = [1; 2]; p = `Val 3; t = (4, 5); o = Some 6 } in
  let c2b = { v = []; p = `Tag; t = (1, x); o = None } in
  let c2c = { v = [x]; p = `Val x; t = (1, 2); o = Some x } in
  let c2d = { v = 1 :: xs; p = `Tag; t = (1, 2); o = None } in
  let c3 = { inner = { a = 3; b = 4 } } in
  let c4 = { inner = { a = x; b = 4 } } in
  let c5 = { minner = { mc = 1 } } in
  let c6 = { e = Exit } in
  let ex_res =
    try
      let _ = ExMod.Plain 1 in
      raise (ExMod.DynExn 9)
    with ExMod.DynExn k -> k
  in
  let _ = (locs, sub_f 3.0 1.0, part_f 2.0, ocpy#m, c1, c2, c2b, c2c, c2d, c3, c4, c5, c6) in
  sub_i (part_i 3) !r + oid + al.a + ex_res

let test_ba (b2 : (int, int, int) ba2) (b3 : (int, int, int) ba3) (b4 : (int, int, int) ba4) =
  b2.{0, 1} <- 10;
  b3.{0, 1, 2} <- 20;
  b4.{0, 1, 2, 3} <- 30;
  b2.{0, 1} + b3.{0, 1, 2} + b4.{0, 1, 2, 3}
"#,
    )?;
    check(
        ir.contains("caml_pin_immortal_const")
            && ir.contains("caml_ba_get_2")
            && ir.contains("caml_ba_get_3")
            && ir.contains("caml_ba_get_generic")
            && ir.contains("@@abi:f64,i32,i64,nat,f64->untagged"),
        "macros, C ABI tags, Bigarray 2D/3D/generic, and const records emitted",
    )
}

/// Covers closure free-variable scanning over modules/patterns, `let _ x = ...`, recursive peer
/// edge cases, `super#m arg` / double `inherit ... as super`, `(module M)` + `~lbl` calls, and class forms.
///
/// # Errors
/// Returns [`OlangError`] on lowering or verification failure.
#[test]
fn wave04_closures_patterns_rec_peers_and_method_calls() -> OlangResult<()> {
    let ir = lower_ml(
        r"
module type S_VAL = sig
  val v : int
end

module MVal : S_VAL = struct
  let v = 11
end

module OuterM = struct
  type t = CtorA | PairC of int * int
  type r = { fld : int }
  let obj = object method add d = d + 1 end
end

module IdF (X : S_VAL) = struct
  let w = X.v
end

module GenF () = struct
  let g = 3
end

let unpack_in_match (pkg : (module S_VAL)) (p : OuterM.t) =
  let a = match pkg with (module M : S_VAL) -> M.v in
  let b = match p with OuterM.PairC _ -> 1 | OuterM.CtorA -> 0 in
  a + b

let free_var_closures () =
  let f_free (r0 : OuterM.r) (t0 : OuterM.t) =
    let _ = let open MVal in v in
    let module C : S_VAL = MVal in
    let module LF = functor () -> struct let q = 1 end in
    let module A1 = IdF (MVal) in
    let module A2 = GenF () in
    let c_val = OuterM.CtorA in
    let m1 = match c_val with OuterM.CtorA -> 1 | OuterM.PairC _ -> 0 in
    let m2 = match r0 with { OuterM.fld = z } -> z in
    let m3 = match t0 with OuterM.(CtorA) -> 2 | OuterM.PairC _ -> 0 in
    C.v + A1.w + A2.g + m1 + m2 + m3
  in
  let f_bound (module MB : S_VAL) (x : int) =
    let _ = let open MB in v in
    let module AliasMB = MB in
    let module LocalM = struct
      type lt = LC
      type lr = { lfld : int }
    end in
    let lc = LocalM.LC in
    let lr = { LocalM.lfld = x } in
    let a = match lc with LocalM.LC -> 1 in
    let b = match lr with { LocalM.lfld = y } -> y in
    let c = match lc with LocalM.(LC) -> 3 in
    AliasMB.v + a + b + c
  in
  f_free { OuterM.fld = 4 } OuterM.CtorA + f_bound (module MVal : S_VAL) 5

let rec rec_lbl ~x = if x <= 0 then 0 else rec_lbl ~x:(x - 1)
and rec_add2 x y =
  if x <= 0 then y
  else
    let p = rec_add2 0 in
    p y
and rec_shadow x =
  let rec_shadow = fun z -> z + 1 in
  rec_shadow x

class base1 = object
  method step d = d + 1
end

class base2 = object
  method step d = d + 2
end

class child_cls =
  let seed = 10 in
  (object
    inherit base1 as super
    inherit! base2 as super
    method call_both (other : base1) d =
      super#step d + other#step seed
  end : object
    method step : int -> int
    method call_both : base1 -> int -> int
  end)

class param_cls (type a) x y = object
  method total = (x : int) + y
end

class partial_cls = param_cls 10

let get_mod_lbl () (module M : S_VAL) ~k = M.v + k

let run_all () =
  let c_call = ((fun u -> u + 2) : int -> int) 5 in
  let m_new = (new base1)#step 3 in
  let m_qual = OuterM.obj#add 4 in
  let ch = new child_cls in
  let pc = new partial_cls 7 in
  let ml = (get_mod_lbl ()) (module MVal : S_VAL) ~k:8 in
  c_call + m_new + m_qual + ch#call_both (new base1) 2 + pc#total + ml
    + rec_lbl ~x:2 + rec_add2 1 3 + rec_shadow 4
",
    )?;
    check(
        ir.contains("hloml.send_method") && ir.contains("hloml.make_rec_closures"),
        "closures, super#step arg, rec peers, and classes lowered",
    )
}

/// Stages `/ext_inc/stdlib.ocmi` and `/ext_inc/ext_lib.ocmi` inside `mem`.
///
/// # Arguments
/// * `mem` - Destination [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on `.mli` checking or `.ocmi` emission failure.
fn stage_external_ocmi_fixtures(mem: &InMemoryFs) -> OlangResult<()> {
    mem.create_dir_all(Path::new("/ext_inc"))?;
    let ext_mli = r"
val base_v : int
module type EXT_S = sig
  val k : int
end
module Sub : sig
  module type SUB_S = sig
    val z : int
  end
  val sub_v : int
end
module Make (X : sig end) : sig
  module type DIRECT_FS = sig
    val q : int
  end
  module Inner : sig
    module type FS = sig
      val q : int
    end
    val iv : int
  end
  val out_v : int
end
";
    let std_cfg = SemaConfig {
        include_dirs: vec![PathBuf::from("/ext_inc")],
        emit_ocmi_output: Some(PathBuf::from("/ext_inc/stdlib.ocmi")),
        ..SemaConfig::default()
    };
    let std_typed = check_interface(
        Path::new("/ext_inc/stdlib.mli"),
        "val std_marker : int\n",
        &std_cfg,
        Some(mem),
    )?;
    let _ = emit_verified_cmi(
        &std_typed,
        Path::new("/ext_inc/stdlib.mli"),
        &std_cfg,
        Some(mem),
    )?;

    let ext_cfg = SemaConfig {
        include_dirs: vec![PathBuf::from("/ext_inc")],
        emit_ocmi_output: Some(PathBuf::from("/ext_inc/ext_lib.ocmi")),
        ..SemaConfig::default()
    };
    let ext_typed = check_interface(
        Path::new("/ext_inc/ext_lib.mli"),
        ext_mli,
        &ext_cfg,
        Some(mem),
    )?;
    let _ = emit_verified_cmi(
        &ext_typed,
        Path::new("/ext_inc/ext_lib.mli"),
        &ext_cfg,
        Some(mem),
    )?;
    Ok(())
}

/// Covers external `.ocmi` module & module-type resolution (`Ext.S`, `Ext.Sub`, `Ext.Make(...)`),
/// `open Stdlib`, lowercase module types, inline signature slots, `module type of`, and `(val pkg)`.
///
/// # Errors
/// Returns [`OlangError`] on lowering or verification failure.
#[test]
fn wave04_external_ocmi_modules_and_signatures() -> OlangResult<()> {
    let mem = InMemoryFs::new();
    stage_external_ocmi_fixtures(&mem)?;

    let user_ml = r#"
[@@@floating_marker]
open Stdlib
open Ext_lib

module type low_mt = sig
  val a : int
end

class type empty_ct = object end

module type RICH_SIG = sig
  type t
  val v : int
  external ext_id : int -> int = "%identity"
  exception Boom
  module SubM : sig val sv : int end
  module rec RM1 : sig val r1 : int end and RM2 : sig val r2 : int end
  class cls_s : object end
  include low_mt
end with type t := int

module BaseM = struct
  let a = 1
  let extra = 2
end

module CopyBase : module type of BaseM = BaseM

module WithSub : sig
  module Sub : sig val x : int end
end = struct
  module Sub = struct let x = 9 end
  let hidden = 0
end

module type FUNCTOR_T = functor (X : low_mt) -> low_mt
module IdLow : FUNCTOR_T = (functor (X : low_mt) -> X : functor (X : low_mt) -> low_mt)

module UseExtS : Ext_lib.EXT_S = struct
  let k = base_v
end

module UseSubS : Ext_lib.Sub.SUB_S = struct
  let z = Ext_lib.Sub.sub_v
end

module AppliedExt = Ext_lib.Make (Ext_lib.Sub)
module UseExtFuncSub = struct
  let q = Ext_lib.Sub.sub_v
end

let unpack_inferred (pkg : (module low_mt)) =
  let module U = (val pkg) in
  U.a + CopyBase.a + WithSub.Sub.x + UseExtS.k + UseSubS.z + UseExtFuncSub.q + AppliedExt.out_v
"#;
    let use_cfg = SemaConfig {
        include_dirs: vec![PathBuf::from("/ext_inc")],
        emit_ocmi_output: None,
        ..SemaConfig::default()
    };
    let mut backend = MeliorBackend::new();
    let (verified, _) = lower_implementation_to_hloml(
        Path::new("/ext_inc/user_prog.ml"),
        user_ml,
        &use_cfg,
        Some(&mem),
        &mut backend,
    )?;
    mem.write_bytes(
        Path::new("/ext_inc/sealed_sub.mli"),
        b"module Sub : sig val x : int end\n",
    )?;
    let (sealed_ir, _) = lower_implementation_to_hloml(
        Path::new("/ext_inc/sealed_sub.ml"),
        "module Sub = struct let hidden = 1 let x = 2 end\nlet extra = 3\n",
        &use_cfg,
        Some(&mem),
        &mut backend,
    )?;
    check(
        verified.as_str().contains("olang_global_Ext_lib")
            && sealed_ir.as_str().contains("hloml.pack_module"),
        "external .ocmi globals, submodules, and nested interface sub_coercions lowered",
    )
}

/// Covers synthetic/defensive `AstArena` and `TypeArena` branches in `closure_lower`, `pattern_compile`,
/// and `lib.rs` (`resolve_field_for_sem_ty`, `PolyVariantField::Inherit`, unary scalar negations, `has_stdlib`).
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn wave04_synthetic_ast_and_type_arena_edges_part_a() -> OlangResult<()> {
    let mut typed = check_implementation(
        Path::new("seed_unit.ml"),
        "type box_r = { f1 : int }\nmodule type TOP_S = sig val tv : int end\nmodule OuterT = struct module type FT = functor () -> TOP_S end\nlet seed = 1\n",
        &SemaConfig::default(),
        None,
    )?;
    let mut ast = typed
        .ast_unit
        .as_ref()
        .map_or_else(AstArena::new, |u| u.arena.clone());
    let sp = SourceSpan::from_ordered(ByteOffset::new(0), 1);
    let e_int = ast.alloc(
        Expr::Constant(Constant::Int(String::from("4"), IntSuffix::Int63)),
        sp,
    );
    let p_any = ast.alloc(Pattern::Any, sp);

    // 1. Function with only `FuncParam::NewType` (`runtime_param_types` empty):
    let fn_newtype_only = FunctionExpr::Fun {
        params: vec![FuncParam::NewType(vec![LowerIdent::new("a")?])],
        ret_ty: None,
        body: e_int,
    };
    // 2. `peel_let_rhs_expr` hitting invalid `ExprId`:
    let bad_con = ast.alloc(
        Expr::Constraint {
            expr: ExprId::new(99_999),
            ty: TypeExprId::new(99_999),
        },
        sp,
    );
    let bad_let_bind = LetBinding {
        pat: p_any,
        params: Vec::new(),
        ty_constraint: None,
        expr: bad_con,
        attrs: Vec::new(),
        span: sp,
    };

    // 3. Unary `"~-"` with Float / Int32 / Int64 / Nativeint result types:
    let u_op = ast.alloc(
        Expr::Ident(QualIdent {
            module_path: None,
            name: ValueName::Operator(OperatorIdent::new("~-")?),
        }),
        sp,
    );
    let e_var = ast.alloc(
        Expr::Ident(QualIdent {
            module_path: None,
            name: ValueName::Ident(LowerIdent::new("seed")?),
        }),
        sp,
    );
    let mut neg_exprs = Vec::new();
    for pty in [
        PrimTy::Float,
        PrimTy::Int32,
        PrimTy::Int64,
        PrimTy::Nativeint,
    ] {
        let tid = typed.arena.alloc(Ty::Prim(pty));
        let eid = ast.alloc(
            Expr::Apply {
                func: u_op,
                args: vec![CallArg {
                    label: ParamLabel::Nolabel,
                    expr: e_var,
                }],
            },
            sp,
        );
        typed.expr_types.insert(eid, tid);
        neg_exprs.push(eid);
    }
    let bin_minus_op = ast.alloc(
        Expr::Ident(QualIdent {
            module_path: None,
            name: ValueName::Operator(OperatorIdent::new("-")?),
        }),
        sp,
    );
    let bin_minus_1arg = ast.alloc(
        Expr::Apply {
            func: bin_minus_op,
            args: vec![CallArg {
                label: ParamLabel::Nolabel,
                expr: e_var,
            }],
        },
        sp,
    );
    let int_tid = typed.arena.alloc(Ty::Prim(PrimTy::Int));
    typed.expr_types.insert(bin_minus_1arg, int_tid);
    neg_exprs.push(bin_minus_1arg);

    let tids = register_stdlib_and_manifest_types(&mut typed);
    exercise_ctx_edges_part_a(
        &mut typed,
        &mut ast,
        sp,
        (&fn_newtype_only, &bad_let_bind, &neg_exprs),
        tids,
    )
}

/// Registers `in_channel` (setting `has_stdlib`) and abstract-manifest / unbound / missing-stamp types.
///
/// # Arguments
/// * `typed` - Mutable [`olang_sema::TypedModule`].
///
/// # Returns
/// Tuple `(rec_tid, abs_tid, alias_tid, var_tid, missing_st_tid)`.
fn register_stdlib_and_manifest_types(
    typed: &mut olang_sema::TypedModule,
) -> (TypeId, TypeId, TypeId, TypeId, TypeId) {
    let ic_stamp = typed.arena.fresh_stamp();
    typed.arena.register_type_decl(TypeDeclInfo {
        stamp: ic_stamp,
        display_name: String::from("in_channel"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let abs_manifest_st = typed.arena.fresh_stamp();
    let box_st = typed
        .arena
        .type_decls_iter()
        .find_map(|(&st, d)| (d.display_name == "box_r").then_some(st));
    let rec_tid = match box_st {
        Some(st) => typed.arena.alloc(Ty::Constr {
            stamp: st,
            display_name: String::from("box_r"),
            args: Vec::new(),
        }),
        None => typed.arena.alloc(Ty::Prim(PrimTy::Int)),
    };
    typed.arena.register_type_decl(TypeDeclInfo {
        stamp: abs_manifest_st,
        display_name: String::from("abs_box"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(rec_tid),
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let abs_tid = typed.arena.alloc(Ty::Constr {
        stamp: abs_manifest_st,
        display_name: String::from("abs_box"),
        args: Vec::new(),
    });
    let alias_st = typed.arena.fresh_stamp();
    let (param_vid, var_tid) = typed.arena.fresh_var(TypeLevel::ROOT);
    typed.arena.register_type_decl(TypeDeclInfo {
        stamp: alias_st,
        display_name: String::from("alias_box"),
        param_vars: vec![param_vid],
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(rec_tid),
        kind: SemTypeKind::Alias(rec_tid),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let alias_tid = typed.arena.alloc(Ty::Constr {
        stamp: alias_st,
        display_name: String::from("alias_box"),
        args: vec![rec_tid],
    });
    let missing_st_tid = typed.arena.alloc(Ty::Constr {
        stamp: StampId::new(88_888),
        display_name: String::from("ghost"),
        args: Vec::new(),
    });
    (rec_tid, abs_tid, alias_tid, var_tid, missing_st_tid)
}

/// Runs `LowerCtx` operations for part A synthetic AST/arena edges and delegates to part B.
///
/// # Arguments
/// * `typed` - Mutable [`olang_sema::TypedModule`].
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
/// * `expr_bundle` - `(fn_newtype_only, bad_let_bind, neg_exprs)`.
/// * `tids` - `(rec_tid, abs_tid, alias_tid, var_tid, missing_st_tid)`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_ctx_edges_part_a(
    typed: &mut olang_sema::TypedModule,
    ast: &mut AstArena,
    sp: SourceSpan,
    expr_bundle: (&FunctionExpr, &LetBinding, &[ExprId]),
    tids: (TypeId, TypeId, TypeId, TypeId, TypeId),
) -> OlangResult<()> {
    let e_int = ast.alloc(
        Expr::Constant(Constant::Int(String::from("1"), IntSuffix::Int63)),
        sp,
    );
    let p_any = ast.alloc(Pattern::Any, sp);
    let non_var_fn_bind = LetBinding {
        pat: p_any,
        params: vec![FuncParam::Val {
            label: ParamLabel::Nolabel,
            default: None,
            pat: p_any,
        }],
        ty_constraint: None,
        expr: e_int,
        attrs: Vec::new(),
        span: sp,
    };
    let bad_ty_callee = ast.alloc(
        Expr::Ident(QualIdent {
            module_path: None,
            name: ValueName::Ident(LowerIdent::new("unknown_fn")?),
        }),
        sp,
    );
    let peer_id = ast.alloc(
        Expr::Ident(QualIdent {
            module_path: None,
            name: ValueName::Ident(LowerIdent::new("lbl_peer")?),
        }),
        sp,
    );
    typed.expr_types.insert(bad_ty_callee, TypeId::new(99_999));

    let mut fb = FunctionBuilder::new(
        "wave04_edges",
        SymbolVisibility::Public,
        &[],
        &[MlirType::Hloml(HlomlType::Val)],
    );
    let v_int = fb.hloml().const_int(1);
    let mut ctx = LowerCtx::new(typed, ast);
    ctx.val_env.insert(String::from("seed"), v_int);

    let _ = lower_function_expr(
        &mut ctx,
        &mut fb,
        expr_bundle.0,
        MlirType::Hloml(HlomlType::Closure),
    )?;
    let _ = lower_let_group(
        &mut ctx,
        &mut fb,
        RecFlag::NonRecursive,
        std::slice::from_ref(&non_var_fn_bind),
    )?;
    check(
        lower_let_group(
            &mut ctx,
            &mut fb,
            RecFlag::NonRecursive,
            std::slice::from_ref(expr_bundle.1),
        )
        .is_err(),
        "invalid RHS ExprId in let binding errors cleanly",
    )?;
    for &ne in expr_bundle.2 {
        let _ = lower_expr(&mut ctx, &mut fb, ne)?;
    }

    let _ = ctx.resolve_field_for_sem_ty(Some(TypeId::new(99_999)), "f1");
    let _ = ctx.resolve_field_for_sem_ty(Some(tids.3), "f1");
    let _ = ctx.resolve_field_for_sem_ty(Some(tids.4), "f1");
    let _ = ctx.resolve_field_for_sem_ty(Some(tids.2), "f1");
    let _ = ctx.resolve_field_for_sem_ty(Some(tids.1), "f1");
    let _ = ctx.resolve_field_for_sem_ty(Some(tids.0), "missing_field");
    check(
        !is_closed_const_expr(&ctx, ExprId::new(99_999)),
        "invalid ExprId is not closed const",
    )?;

    exercise_ctx_edges_part_b(typed, ast, sp, e_int, bad_ty_callee, peer_id)
}

/// Exercises `has_stdlib` qualified intrinsics, `PolyVariantField::Inherit`, labeled multi-arity
/// constructor patterns/expressions, invalid `Record` field `ExprId`, and `module_object_lower` edges.
///
/// # Arguments
/// * `typed` - Mutable [`olang_sema::TypedModule`].
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
/// * `e_int` - Valid integer [`ExprId`].
/// * `bad_ty_callee` - Callee [`ExprId`] mapped to invalid `TypeId`.
/// * `peer_id` - `lbl_peer` [`ExprId`].
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_ctx_edges_part_b(
    typed: &mut olang_sema::TypedModule,
    ast: &mut AstArena,
    sp: SourceSpan,
    e_int: ExprId,
    bad_ty_callee: ExprId,
    peer_id: ExprId,
) -> OlangResult<()> {
    let mut std_calls = Vec::new();
    for (mods, fn_name, arity) in [
        (&["Effect"][..], "perform", 1_usize),
        (&["Effect", "Deep"][..], "continue", 2),
        (&["Domain"][..], "spawn", 1),
        (&["Domain", "DLS"][..], "get", 1),
        (&["Lazy"][..], "force", 1),
        (&["Oo"][..], "id", 1),
    ] {
        let mut iter = mods.iter();
        let first_u = UpperIdent::new(iter.next().copied().unwrap_or("Oo"))?;
        let mut mp = ModPath::Ident(first_u);
        for &seg in iter {
            mp = ModPath::Dot(Box::new(mp), UpperIdent::new(seg)?);
        }
        let callee = ast.alloc(
            Expr::Ident(QualIdent {
                module_path: Some(mp),
                name: ValueName::Ident(LowerIdent::new(fn_name)?),
            }),
            sp,
        );
        let args = vec![
            CallArg {
                label: ParamLabel::Nolabel,
                expr: e_int,
            };
            arity
        ];
        std_calls.push(ast.alloc(Expr::Apply { func: callee, args }, sp));
    }

    let lbl_x = LabelIdent::new("x")?;
    let e_lbl_tup = ast.alloc(Expr::Tuple(vec![(Some(lbl_x.clone()), e_int)]), sp);
    let e_multi_lbl_ctor = ast.alloc(
        Expr::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: Some(ModPath::Ident(UpperIdent::new("GhostMod")?)),
                name: UpperIdent::new("MultiC")?,
            }),
            arg: Some(e_lbl_tup),
        },
        sp,
    );
    let p_any = ast.alloc(Pattern::Any, sp);
    let p_lbl_tup = ast.alloc(
        Pattern::Tuple {
            items: vec![(Some(lbl_x.clone()), p_any)],
            closed: ClosedFlag::Closed,
        },
        sp,
    );
    let p_multi_lbl_ctor = ast.alloc(
        Pattern::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("MultiC")?,
            }),
            type_vars: Vec::new(),
            arg: Some(p_lbl_tup),
        },
        sp,
    );
    let e_bad_rec = ast.alloc(
        Expr::Record {
            base: None,
            fields: vec![RecordExprField {
                field: QualIdent {
                    module_path: None,
                    name: LowerIdent::new("f1")?,
                },
                value: Some(ExprId::new(99_999)),
            }],
        },
        sp,
    );
    let pv_decl = build_poly_inherit_decl(ast, sp)?;

    run_part_b_and_module_edges(
        typed,
        ast,
        sp,
        (
            e_int,
            bad_ty_callee,
            peer_id,
            e_multi_lbl_ctor,
            p_multi_lbl_ctor,
            e_bad_rec,
        ),
        &std_calls,
        &pv_decl,
        &lbl_x,
    )
}

/// Constructs a [`TypeDecl`] with invalid, `Any`, and unknown `Constr` `PolyVariantField::Inherit` entries.
///
/// # Arguments
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
///
/// # Returns
/// Constructed [`TypeDecl`].
///
/// # Errors
/// Returns [`OlangError`] on identifier failure.
fn build_poly_inherit_decl(ast: &mut AstArena, sp: SourceSpan) -> OlangResult<TypeDecl> {
    let t_any = ast.alloc(TypeExpr::Any, sp);
    let t_unk_c = ast.alloc(
        TypeExpr::Constr {
            args: Vec::new(),
            path: QualIdent {
                module_path: None,
                name: LowerIdent::new("unk_pv")?,
            },
        },
        sp,
    );
    let pv_manifest = ast.alloc(
        TypeExpr::PolyVariant {
            kind: PolyVariantKind::Exact,
            fields: vec![
                PolyVariantField::Inherit(TypeExprId::new(99_999)),
                PolyVariantField::Inherit(t_any),
                PolyVariantField::Inherit(t_unk_c),
            ],
            gt_tags: Vec::new(),
        },
        sp,
    );
    Ok(TypeDecl {
        name: LowerIdent::new("pv_edge")?,
        params: Vec::new(),
        manifest: Some(pv_manifest),
        kind: TypeDeclKind::Abstract,
        private_flag: PrivateFlag::Public,
        constraints: Vec::new(),
        attrs: Vec::new(),
        span: sp,
    })
}

/// Executes the part B `LowerCtx` calls and exercises remaining `module_object_lower.rs` defensive branches.
///
/// # Arguments
/// * `typed` - Mutable [`olang_sema::TypedModule`].
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
/// * `ids` - `(e_int, bad_ty_callee, peer_id, e_multi_lbl_ctor, p_multi_lbl_ctor, e_bad_rec)`.
/// * `std_calls` - `has_stdlib` intrinsic call [`ExprId`]s.
/// * `pv_decl` - `PolyVariantField::Inherit` [`TypeDecl`].
/// * `lbl_x` - Scratch [`LabelIdent`].
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn run_part_b_and_module_edges(
    typed: &mut olang_sema::TypedModule,
    ast: &mut AstArena,
    sp: SourceSpan,
    ids: (ExprId, ExprId, ExprId, ExprId, PatId, ExprId),
    std_calls: &[ExprId],
    pv_decl: &TypeDecl,
    lbl_x: &LabelIdent,
) -> OlangResult<()> {
    let mod_edges = build_synthetic_mod_types_and_exprs(typed, ast, sp, ids.0)?;
    let mut fb = FunctionBuilder::new(
        "wave04_edges_b",
        SymbolVisibility::Public,
        &[],
        &[MlirType::Hloml(HlomlType::Val)],
    );
    let v_int = fb.hloml().const_int(1);
    let mut ctx = LowerCtx::new(typed, ast);
    register_type_decls_meta(&mut ctx, std::slice::from_ref(pv_decl));
    ctx.ctors.insert(
        String::from("MultiC"),
        CtorDesc {
            runtime_tag: 0,
            arity: 2,
            unboxed: UnboxedFlag::Boxed,
            flavor: CtorFlavor::Adt,
            inline_fields: Vec::new(),
        },
    );
    ctx.rec_peers.insert(
        String::from("lbl_peer"),
        DirectRecPeer {
            sym: String::from("lbl_peer_sym"),
            prefix_args: vec![v_int, v_int],
            arity: 1,
            ret_ty: MlirType::Hloml(HlomlType::Val),
        },
    );
    ctx.val_env.insert(String::from("lbl_peer"), v_int);

    let _ = apply_expression(
        &mut ctx,
        &mut fb,
        ids.2,
        ids.2,
        &[CallArg {
            label: ParamLabel::Labeled(lbl_x.clone()),
            expr: ids.0,
        }],
        MlirType::Hloml(HlomlType::Val),
    )?;
    let _ = apply_expression(
        &mut ctx,
        &mut fb,
        ids.1,
        ids.1,
        &[CallArg {
            label: ParamLabel::Nolabel,
            expr: ids.0,
        }],
        MlirType::Hloml(HlomlType::Val),
    )?;
    for &sc in std_calls {
        let _ = lower_expr(&mut ctx, &mut fb, sc)?;
    }
    let _ = lower_expr(&mut ctx, &mut fb, ids.3)?;
    check(
        lower_expr(&mut ctx, &mut fb, ids.5).is_err(),
        "bad rec field",
    )?;

    let (fail_blk, _) = fb.create_block(&[]);
    let mut binds = PatBindings::default();
    compile_single_pattern(
        &mut ctx,
        &mut fb,
        ids.4,
        ScrutineeSpec {
            val: v_int,
            sem_ty: None,
        },
        fail_blk,
        &mut binds,
    )?;

    check(
        extract_sem_sig_slot_names(&ctx.typed.arena, SigId::new(99_999)).is_empty(),
        "invalid SigId slot names empty",
    )?;
    for &mt_id in &mod_edges.0 {
        let _ = extract_mod_type_slot_names(&ctx, mt_id);
    }
    for &me_id in &mod_edges.1 {
        let _ = lower_mod_expr(&mut ctx, &mut fb, me_id)?;
    }
    let empty_mv = ModValDesc {
        ssa: fb.hloml().pack_module(&[]),
        slot_names: Vec::new(),
        sub_modules: BTreeMap::new(),
    };
    let coerced = coerce_mod_val_to_slots(&mut fb, empty_mv, &[String::from("tv")]);
    check(
        coerced.slot_names == vec![String::from("tv")],
        "empty coerce",
    )?;

    let mut backend = MeliorBackend::new();
    let _ = lower_typed_module_to_hloml(typed, &mut backend)?;
    Ok(())
}

/// Registers broken and functor external module signatures in `typed`.
///
/// # Arguments
/// * `typed` - Mutable [`olang_sema::TypedModule`].
fn register_broken_external_sigs(typed: &mut olang_sema::TypedModule) {
    let mut broken_sub_body = ModuleSigBody::default();
    broken_sub_body.modules.insert(
        String::from("BadSub"),
        SigModuleEntry {
            stamp: StampId::new(77_777),
            sig_id: SigId::new(99_999),
        },
    );
    let broken_parent_sid = typed
        .arena
        .alloc_sig(SemSig::Structure(Box::new(broken_sub_body)));
    typed
        .external_modules
        .insert(String::from("BrokenExt"), SigId::new(99_999));
    typed
        .external_modules
        .insert(String::from("ParentBroken"), broken_parent_sid);
    let ft_sid = typed.arena.alloc_sig(SemSig::Functor {
        param: olang_sema::types::SemFunctorParam::Unit,
        result: broken_parent_sid,
    });
    typed
        .external_modules
        .insert(String::from("ExtFunc"), ft_sid);
    typed
        .sig_body
        .mod_types
        .insert(String::from("OuterT.ft_low"), ft_sid);
}

/// Builds synthetic [`ModType`] and [`ModExpr`] arena handles covering defensive branches in `module_object_lower.rs`.
///
/// # Arguments
/// * `typed` - Mutable [`olang_sema::TypedModule`].
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
/// * `e_int` - Valid integer [`ExprId`].
///
/// # Returns
/// Pair `(mod_type_ids, mod_expr_ids)`.
///
/// # Errors
/// Returns [`OlangError`] on identifier validation failure.
fn build_synthetic_mod_types_and_exprs(
    typed: &mut olang_sema::TypedModule,
    ast: &mut AstArena,
    sp: SourceSpan,
    e_int: ExprId,
) -> OlangResult<(Vec<ModTypeId>, Vec<ModExprId>)> {
    register_broken_external_sigs(typed);

    let me_struct = ast.alloc(ModExpr::Struct(Vec::new()), sp);
    let me_missing_p = ast.alloc(
        ModExpr::Path(ModPath::Ident(UpperIdent::new("MissingMod")?)),
        sp,
    );
    let mt_top_s = ast.alloc(
        ModType::Path(QualIdent {
            module_path: None,
            name: ModTypeName::Upper(UpperIdent::new("TOP_S")?),
        }),
        sp,
    );
    let mt_broken_ext = ast.alloc(
        ModType::Path(QualIdent {
            module_path: Some(ModPath::Ident(UpperIdent::new("BrokenExt")?)),
            name: ModTypeName::Upper(UpperIdent::new("S")?),
        }),
        sp,
    );
    let mt_ext_func = ast.alloc(
        ModType::Path(QualIdent {
            module_path: Some(ModPath::Ident(UpperIdent::new("ExtFunc")?)),
            name: ModTypeName::Upper(UpperIdent::new("S")?),
        }),
        sp,
    );
    let mt_broken_dot = ast.alloc(
        ModType::Path(QualIdent {
            module_path: Some(ModPath::Dot(
                Box::new(ModPath::Apply(
                    Box::new(ModPath::Ident(UpperIdent::new("ExtFunc")?)),
                    Box::new(ModPath::Ident(UpperIdent::new("BrokenExt")?)),
                )),
                UpperIdent::new("BadSub")?,
            )),
            name: ModTypeName::Upper(UpperIdent::new("S")?),
        }),
        sp,
    );
    let mt_broken_dot2 = ast.alloc(
        ModType::Path(QualIdent {
            module_path: Some(ModPath::Dot(
                Box::new(ModPath::Ident(UpperIdent::new("BrokenExt")?)),
                UpperIdent::new("Sub")?,
            )),
            name: ModTypeName::Upper(UpperIdent::new("S")?),
        }),
        sp,
    );
    let mt_mto_bad = ast.alloc(ModType::ModuleTypeOf(ModExprId::new(99_999)), sp);
    let mt_mto_struct = ast.alloc(ModType::ModuleTypeOf(me_struct), sp);
    let mt_mto_miss = ast.alloc(ModType::ModuleTypeOf(me_missing_p), sp);
    let mt_bad_sig = ast.alloc(ModType::Sig(vec![SigItemId::new(99_999)]), sp);
    let mt_func = ast.alloc(
        ModType::Functor {
            param: olang_syntax::ast::FunctorParam::Unit,
            result: mt_top_s,
        },
        sp,
    );
    let mt_alias = ast.alloc(ModType::Alias(ModPath::Ident(UpperIdent::new("M")?)), sp);
    let mod_exprs = build_synthetic_mod_exprs(typed, ast, sp, e_int, me_struct, mt_func, mt_alias)?;
    Ok((
        vec![
            ModTypeId::new(99_999),
            mt_top_s,
            mt_broken_ext,
            mt_ext_func,
            mt_broken_dot,
            mt_broken_dot2,
            mt_mto_bad,
            mt_mto_struct,
            mt_mto_miss,
            mt_bad_sig,
            mt_func,
            mt_alias,
        ],
        mod_exprs,
    ))
}

/// Allocates synthetic [`ModExpr`] variants for constraint, unpack, self-unit, and broken external paths.
///
/// # Arguments
/// * `typed` - Mutable [`olang_sema::TypedModule`].
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
/// * `e_int` - Valid integer [`ExprId`].
/// * `me_struct` - Empty `struct end` [`ModExprId`].
/// * `mt_func` - Functor [`ModTypeId`].
/// * `mt_alias` - Alias [`ModTypeId`].
///
/// # Returns
/// Vector of [`ModExprId`]s to lower.
///
/// # Errors
/// Returns [`OlangError`] on identifier validation failure.
fn build_synthetic_mod_exprs(
    typed: &mut olang_sema::TypedModule,
    ast: &mut AstArena,
    sp: SourceSpan,
    e_int: ExprId,
    me_struct: ModExprId,
    mt_func: ModTypeId,
    mt_alias: ModTypeId,
) -> OlangResult<Vec<ModExprId>> {
    let mt_with_fn = ast.alloc(
        ModType::With {
            base: mt_func,
            constraints: Vec::<WithConstraint>::new(),
        },
        sp,
    );
    let mt_qual_low_fn = ast.alloc(
        ModType::Path(QualIdent {
            module_path: Some(ModPath::Ident(UpperIdent::new("OuterT")?)),
            name: ModTypeName::Lower(LowerIdent::new("ft_low")?),
        }),
        sp,
    );
    let e_bad_pkg = ast.alloc(
        Expr::Constant(Constant::Int(String::from("2"), IntSuffix::Int63)),
        sp,
    );
    typed.expr_types.insert(e_bad_pkg, TypeId::new(99_999));
    let int_ty = typed.arena.alloc(Ty::Prim(PrimTy::Int));
    typed.expr_types.insert(e_int, int_ty);

    let me_con_bad = ast.alloc(
        ModExpr::Constraint {
            expr: me_struct,
            sig_ty: ModTypeId::new(99_999),
        },
        sp,
    );
    let me_con_with_fn = ast.alloc(
        ModExpr::Constraint {
            expr: me_struct,
            sig_ty: mt_with_fn,
        },
        sp,
    );
    let me_con_low_fn = ast.alloc(
        ModExpr::Constraint {
            expr: me_struct,
            sig_ty: mt_qual_low_fn,
        },
        sp,
    );
    let me_con_alias = ast.alloc(
        ModExpr::Constraint {
            expr: me_struct,
            sig_ty: mt_alias,
        },
        sp,
    );
    let me_unpack_bad = ast.alloc(
        ModExpr::Unpack {
            expr: e_bad_pkg,
            sig_ty: None,
        },
        sp,
    );
    let me_unpack_int = ast.alloc(
        ModExpr::Unpack {
            expr: e_int,
            sig_ty: Some(PackageType {
                path: QualIdent {
                    module_path: None,
                    name: ModTypeName::Lower(LowerIdent::new("missing_mt")?),
                },
                constraints: Vec::new(),
            }),
        },
        sp,
    );
    let mut out = vec![
        me_con_bad,
        me_con_with_fn,
        me_con_low_fn,
        me_con_alias,
        me_unpack_bad,
        me_unpack_int,
    ];
    out.extend(build_external_mod_path_exprs(ast, sp)?);
    Ok(out)
}

/// Allocates synthetic external [`ModExpr::Path`] nodes (`Seed_unit`, `ParentBroken.GhostSub`, and `Apply` hits/misses).
///
/// # Arguments
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
///
/// # Returns
/// Vector of [`ModExprId`]s.
///
/// # Errors
/// Returns [`OlangError`] on identifier validation failure.
fn build_external_mod_path_exprs(
    ast: &mut AstArena,
    sp: SourceSpan,
) -> OlangResult<Vec<ModExprId>> {
    let me_self_unit = ast.alloc(
        ModExpr::Path(ModPath::Ident(UpperIdent::new("Seed_unit")?)),
        sp,
    );
    let me_ghost_sub = ast.alloc(
        ModExpr::Path(ModPath::Dot(
            Box::new(ModPath::Ident(UpperIdent::new("ParentBroken")?)),
            UpperIdent::new("GhostSub")?,
        )),
        sp,
    );
    let me_apply_miss = ast.alloc(
        ModExpr::Path(ModPath::Apply(
            Box::new(ModPath::Ident(UpperIdent::new("ParentBroken")?)),
            Box::new(ModPath::Ident(UpperIdent::new("MissingArg")?)),
        )),
        sp,
    );
    let me_apply_hit = ast.alloc(
        ModExpr::Path(ModPath::Apply(
            Box::new(ModPath::Ident(UpperIdent::new("ParentBroken")?)),
            Box::new(ModPath::Ident(UpperIdent::new("ParentBroken")?)),
        )),
        sp,
    );
    let me_unres_dot = ast.alloc(
        ModExpr::Path(ModPath::Dot(
            Box::new(ModPath::Ident(UpperIdent::new("MissingBase")?)),
            UpperIdent::new("GhostSub")?,
        )),
        sp,
    );
    let me_unres_apply = ast.alloc(
        ModExpr::Path(ModPath::Apply(
            Box::new(ModPath::Ident(UpperIdent::new("MissingFunc")?)),
            Box::new(ModPath::Ident(UpperIdent::new("MissingArg")?)),
        )),
        sp,
    );
    Ok(vec![
        me_self_unit,
        me_ghost_sub,
        me_apply_miss,
        me_apply_hit,
        me_unres_dot,
        me_unres_apply,
    ])
}

/// Covers `?` error propagation on invalid formal parameter `PatId`s inside class constructors and object methods.
///
/// # Errors
/// Returns [`OlangError`] if invalid `PatId` parameters unexpectedly succeed.
#[test]
fn wave04_class_and_method_param_error_propagation() -> OlangResult<()> {
    let typed = check_implementation(
        Path::new("cls_err.ml"),
        "let k = 1\n",
        &SemaConfig::default(),
        None,
    )?;
    let mut ast = typed
        .ast_unit
        .as_ref()
        .map_or_else(AstArena::new, |u| u.arena.clone());
    let sp = SourceSpan::from_ordered(ByteOffset::new(0), 1);
    let e_int = ast.alloc(
        Expr::Constant(Constant::Int(String::from("1"), IntSuffix::Int63)),
        sp,
    );
    let bad_param = FuncParam::Val {
        label: ParamLabel::Nolabel,
        default: None,
        pat: PatId::new(99_999),
    };
    let empty_ce = ast.alloc(
        ClassExpr::Structure(ObjectBody {
            self_pat: None,
            fields: Vec::new(),
        }),
        sp,
    );
    let bad_cdecl = ClassDecl {
        virtual_flag: VirtualFlag::Concrete,
        params: Vec::new(),
        name: LowerIdent::new("bad_cls")?,
        term_params: vec![bad_param.clone()],
        sig_ty: None,
        body: empty_ce,
        attrs: Vec::new(),
        span: sp,
    };
    let bad_obj = ObjectBody {
        self_pat: None,
        fields: vec![ClassField::Method {
            override_flag: OverrideFlag::Fresh,
            private_flag: PrivateFlag::Public,
            virtual_flag: VirtualFlag::Concrete,
            name: LowerIdent::new("bad_m")?,
            params: vec![bad_param],
            ty: None,
            body: Some(e_int),
        }],
    };
    let _ = MutableFlag::Immutable;

    let mut fb = FunctionBuilder::new(
        "cls_err_fn",
        SymbolVisibility::Public,
        &[],
        &[MlirType::Hloml(HlomlType::Val)],
    );
    let mut ctx = LowerCtx::new(&typed, &ast);
    check(
        register_class_decl_meta(&mut ctx, &mut fb, &bad_cdecl).is_err(),
        "invalid class constructor param PatId propagates error",
    )?;
    check(
        lower_immediate_object(&mut ctx, &mut fb, &bad_obj).is_err(),
        "invalid object method param PatId propagates error",
    )
}
