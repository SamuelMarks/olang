// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Complete remaining line and branch coverage tests for `olang-lower-hloml` (`100.00%` target).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::{
    LowerCtx,
    closure_lower::collect_free_vars_expr,
    lower_expr, lower_implementation_to_hloml, lower_type_id,
    module_object_lower::{
        ActiveObjectSelf, lower_mod_expr, lower_new_instance, lower_struct_items_into_slots,
        resolve_mod_path_val,
    },
    pattern_compile::{
        PatBindings, ScrutineeSpec, collect_pattern_vars, compile_single_pattern, lower_match_expr,
        lower_try_expr,
    },
    register_external_meta, register_type_decls_meta,
};
use olang_mlir::{
    MeliorBackend,
    builder::{FunctionBuilder, HlomlType, MlirType, SsaVal, SymbolVisibility},
};
use olang_sema::{
    SemaConfig, TypedModule, check_implementation,
    types::{
        CtorInfo, CtorPayload, GadtFlag, PrimTy, SemTypeKind, Ty, TypeArena, TypeDeclInfo,
        UnboxedFlag,
    },
};
use olang_syntax::{
    ast::{
        AstArena, AttrPayload, AttrStyle, Attribute, CallArg, ClassDecl, ClassExpr, ClassField,
        Constant, ConstructorHead, Expr, ExternalDecl, FuncParam, FunctionExpr, IndexBracket,
        LetOpBinding, MatchArm, MatchRhs, ModExpr, ModPath, MutableFlag, ObjectBody, OverrideFlag,
        ParamLabel, Pattern, PrivateFlag, QualIdent, RecFlag, RecordExprField, RecordFieldDecl,
        StructItem, TypeDecl, TypeDeclKind, TypeExpr, ValueName, VirtualFlag,
    },
    lexer::IntSuffix,
};
use olang_types::{
    compiler::{
        AttrName, ExprId, LabelIdent, LowerIdent, ModExprId, ModTypeId, OperatorIdent, PatId,
        StampId, StructItemId, TypeExprId, UpperIdent,
    },
    span::{ByteOffset, SourceSpan},
};

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` predicate.
/// * `msg` - Failure label.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "lower_hloml_complete_100",
            message: msg.to_owned(),
        })
    }
}

/// Lowers `src` via `MeliorBackend` and returns verified MLIR text.
///
/// # Arguments
/// * `src` - OCaml 5.5.2 implementation source.
///
/// # Returns
/// Verified canonical `hloml` MLIR text.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn lower_ml(src: &str) -> OlangResult<String> {
    let mut backend = MeliorBackend::new();
    let (v, _) = lower_implementation_to_hloml(
        Path::new("cov100.ml"),
        src,
        &SemaConfig::default(),
        None,
        &mut backend,
    )?;
    Ok(v.as_str().to_owned())
}

/// Covers remaining surface OCaml constructs across patterns, closures, effects, records, and classes.
///
/// # Errors
/// Returns [`OlangError`] on lowering or verification failure.
#[test]
fn surface_patterns_closures_effects_and_classes_100() -> OlangResult<()> {
    let ir_a = lower_ml(
        r#"
type my_alias = int
type inl_v =
  | EmptyV
  | TupV of int * int
  | LblTupV of (x:int * y:int)
  | InlV of { mutable ia : int; ib : int }
type cyc_adt = CNode of cyc_adt
type box_rec = { f1 : int; f2 : int }
external ext_two : int -> int -> int = "c_ext_two"

let rec only_cases = function
  | 0 -> 1
  | n -> only_cases (n - 1)

let rec fun_rhs = fun x -> if x <= 0 then 0 else fun_rhs (x - 1)
let rec cyc_node = CNode cyc_node

let standalone_cases = function
  | (0 as z) -> z
  | n -> n + 1

let unparam_lbl = fun ~a ?(b = 1) x -> a + b + x
let (constrained_fn : a:int -> int) = fun ~a -> a + 1
let make_adder ~a = fun z -> a + z

let pattern_and_record_paths (v : inl_v) (r : box_rec) (pv : [ `Alpha | `Beta of int ]) =
  let f1 = 10 in
  let r2 = { r with f1; f2 = 20 } in
  let { f1; f2 = pf2 } = r2 in
  let m_v = match v with
    | EmptyV -> 0
    | TupV (u, w) -> u + w
    | LblTupV (~x, ~y) -> x + y
    | InlV { ia = pa; ib } -> pa + ib
  in
  let m_pv = match pv with `Alpha -> 0 | `Beta k -> k in
  let m_or = match Some 3 with (Some q | Some q) -> q | None -> 0 in
  let m_exn = match m_v + 1 with
    | ok -> ok
    | exception Exit -> 0
  in
  let b_or = true or false in
  let partial_ext = ext_two 1 in
  let full_ext = ext_two 1 2 in
  let over_lbl = make_adder ~a:3 4 in
  let part_opt = unparam_lbl ?b:(Some 2) ~a:5 in
  let mk_inl = InlV { ia = 1; ib = 2 } in
  let mk_tup = TupV (3, 4) in
  let mk_ltup = LblTupV (~x:5, ~y:6) in
  let nil_lst : int list = [] in
  let _ = (b_or, partial_ext, mk_inl, mk_tup, mk_ltup, nil_lst, cyc_node) in
  f1 + pf2 + m_pv + m_or + m_exn + full_ext + over_lbl + part_opt 7 + standalone_cases 2 + fun_rhs 1 + constrained_fn ~a:3
"#,
    )?;
    check(
        ir_a.contains("hloml.record_with_update") && ir_a.contains("hloml.push_try_trap"),
        "surface_patterns_closures_effects_and_classes_100 part A",
    )?;

    lower_effects_modules_and_classes_part_b()
}

/// Covers deep/shallow handler intrinsics, `Domain.DLS`, free-var scanner branches, modules, and classes.
///
/// # Errors
/// Returns [`OlangError`] on lowering or verification failure.
fn lower_effects_modules_and_classes_part_b() -> OlangResult<()> {
    let ir_b = lower_ml(
        r"
type _ Effect.t += E1 : int Effect.t
module type SIG = sig val v : int end
module M0 : SIG = struct let v = 9 end
module _ = struct let hidden = 1 end
module ExplF = functor (X : SIG) -> struct
  let w = X.v + 1
end
module ShadowInt = struct
  let abs x = x
end

let () = ignore (1 + 2)

class ['a] poly_cls = fun (init_v : int) -> object
  constraint 'a = int
  val mutable a = init_v
  val mutable b = 2
  method m1 = a + b
  method m2 (type t) (x : t) = x
  initializer a <- a + 1
end

class ['a] child_cls (n : int) = object (self)
  inherit ['a] poly_cls n
  val! mutable a = n + 5
  method! m1 = a
  method inner_clos =
    let k = 3 in
    (fun y -> y + k + a)
end

let test_free_vars_in_closure outer_v (r : int ref) =
  let cls_local = new poly_cls in
  let ( let* ) x f = f x in
  let ( and* ) x y = (x, y) in
  fun arg ->
    let lst = [outer_v; arg] in
    let pv1 = `TagA in
    let pv2 = `TagB outer_v in
    let r_upd = { r with contents = outer_v } in
    let contents = outer_v in
    let r_pun_bound = { contents } in
    let pk : (module SIG) = (module M0) in
    let (module _ : SIG) = pk in
    let attributed = (outer_v [@my_attr]) in
    let module _ = struct let z = 1 end in
    let rec local_rec n = if n <= 0 then 0 else local_rec (n - 1) + outer_v in
    let fn_cases = function 0 -> outer_v | k -> k in
    let zero_ty = fun (type u) (module _ : SIG) -> outer_v in
    let o_inst = cls_local 1 in
    let inline_m = (new poly_cls 2)#m1 in
    let res_letop =
      let* u = outer_v and* w = arg in
      u + w
    in
    let _ = (lst, pv1, pv2, r_upd, r_pun_bound, attributed, o_inst) in
    local_rec 1 + fn_cases 1 + zero_ty (module M0) + inline_m + res_letop + ShadowInt.abs 3 + Fun.id 4
",
    )?;
    check(
        ir_b.contains("function_cases") && ir_b.contains("poly_var_make"),
        "lower_effects_modules_and_classes_part_b",
    )?;

    lower_shallow_dls_and_ast_arena_edges()
}

/// Covers `Effect.Deep.match_with`, `Effect.Shallow.*`, `Domain.DLS.*`, and direct `AstArena` edge branches.
///
/// # Errors
/// Returns [`OlangError`] on lowering or verification failure.
fn lower_shallow_dls_and_ast_arena_edges() -> OlangResult<()> {
    let ir_c = lower_ml(
        r"
type _ Effect.t += Ping : int Effect.t
type plain_mut = { mutable pf : int }
type inl_t = InlC of { ix : int } | InlOther
type _ gadt_r = GInt : int gadt_r | GBool : bool gadt_r

module ObjHolder = struct
  let inst = object method ping = 4 end
end

class shadow_c = object method v = 1 end
class virtual vparent = object val virtual mutable shared_v : int end
class cparent1 = object val mutable shared_v = 1 method shared_m = 10 end
class cparent2 = object val mutable shared_v = 2 method shared_m = 20 end
class virtual multi_inh = object (self)
  inherit cparent1
  inherit vparent
  inherit cparent2
  method get_v = shared_v + ObjHolder.inst#ping
end

let only_newtype (type a) : a list = []
let fn_refut_first : int gadt_r -> int = function | GBool -> . | GInt -> 9
let lazy_cap x = lazy (x + 1)
let bound_new shadow_c = shadow_c + (new shadow_c)#v
let match_inl (v : inl_t) = match v with InlC _ -> 1 | InlOther -> 0

let run_handlers (dls_k : int Domain.DLS.key) =
  let _ = fun ~lx -> lx in
  let lbl_opt = Some (~lx:1, ~ly:2) in
  let pr = { pf = 3 } in
  pr.pf <- pr.pf + 1;
  let opt3 ~a ?(b = 5) c = a + b + c in
  let part_opt = opt3 ~a:2 in
  Domain.DLS.set dls_k 10;
  let cur = Domain.DLS.get dls_k in
  let fib = Effect.Shallow.fiber (fun () -> cur + 1) in
  let sh =
    Effect.Shallow.continue_with fib ()
      { Effect.Shallow.retc = (fun x -> x);
        exnc = raise;
        effc = (fun (type a) (_ : a Effect.t) -> None) }
  in
  let dp =
    Effect.Deep.match_with (fun () -> sh) ()
      { Effect.Deep.retc = (fun x -> x);
        exnc = raise;
        effc = (fun (type a) (_ : a Effect.t) -> None) }
  in
  let o_no_self = object
    val mutable z = 1
    method z = z
    initializer z <- 2
  end in
  let _ = (lbl_opt, only_newtype, lazy_cap 3, new cparent2) in
  dp + o_no_self#z + pr.pf + part_opt 3 + fn_refut_first GInt + bound_new 5 + match_inl InlOther
",
    )?;
    check(
        ir_c.contains("hloml.fiber_shallow")
            && ir_c.contains("hloml.continue_with_shallow")
            && ir_c.contains("hloml.dls_get")
            && ir_c.contains("hloml.dls_set"),
        "shallow effects and DLS intrinsics",
    )?;

    exercise_ast_arena_structural_branches()
}

/// Constructs targeted `TypeArena` trees for `[@@unboxed]` edge variants and `Alias` lowering.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_ast_arena_structural_branches() -> OlangResult<()> {
    let mut ty_arena = TypeArena::new();
    let i_ty = ty_arena.alloc(Ty::Prim(PrimTy::Int));
    for kind in [
        SemTypeKind::Record(Vec::new()),
        SemTypeKind::Variant(vec![CtorInfo {
            name: String::from("NullU"),
            owner_stamp: StampId::new(700),
            owner_name: String::from("nu"),
            universal_vars: Vec::new(),
            existential_vars: Vec::new(),
            payload: CtorPayload::Nullary,
            ret_args: Vec::new(),
            gadt_flag: GadtFlag::StandardAdt,
            runtime_tag: 0,
        }]),
        SemTypeKind::Abstract,
    ] {
        let st = ty_arena.fresh_stamp();
        ty_arena.register_type_decl(TypeDeclInfo {
            stamp: st,
            display_name: String::from("u_edge"),
            param_vars: Vec::new(),
            variances: Vec::new(),
            injectivities: Vec::new(),
            manifest: None,
            kind,
            private_flag: PrivateFlag::Public,
            unboxed: UnboxedFlag::Unboxed,
            local_scope_depth: None,
        });
        let c = ty_arena.alloc(Ty::Constr {
            stamp: st,
            display_name: String::from("u_edge"),
            args: Vec::new(),
        });
        let _ = lower_type_id(&ty_arena, c);
    }
    let st_alias = ty_arena.fresh_stamp();
    ty_arena.register_type_decl(TypeDeclInfo {
        stamp: st_alias,
        display_name: String::from("my_a"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Alias(i_ty),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let c_alias = ty_arena.alloc(Ty::Constr {
        stamp: st_alias,
        display_name: String::from("my_a"),
        args: Vec::new(),
    });
    check(
        lower_type_id(&ty_arena, c_alias) == MlirType::Hloml(HlomlType::Int),
        "SemTypeKind::Alias lowered",
    )?;

    exercise_ast_expr_and_pattern_edges()
}

/// Builds AST nodes directly for `[%ext]`, unknown record/ctor fallbacks, and `let+` builtin operator synthesis.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_ast_expr_and_pattern_edges() -> OlangResult<()> {
    let typed = check_implementation(
        Path::new("edge.ml"),
        "let seed = 1\n",
        &SemaConfig::default(),
        None,
    )?;
    let mut ast = AstArena::new();
    let sp = SourceSpan::from_ordered(ByteOffset::new(0), 1);
    let e_int = ast.alloc(
        Expr::Constant(Constant::Int(String::from("0"), IntSuffix::Int63)),
        sp,
    );
    let e_ext_expr = ast.alloc(
        Expr::Extension {
            name: AttrName::new("my_ext")?,
            payload: AttrPayload::Expr(e_int),
        },
        sp,
    );
    let e_ext_empty = ast.alloc(
        Expr::Extension {
            name: AttrName::new("empty_ext")?,
            payload: AttrPayload::Empty,
        },
        sp,
    );
    let e_clone = ast.alloc(Expr::CloneObject(vec![(LowerIdent::new("iv")?, e_int)]), sp);
    let e_rec_pun_free = ast.alloc(
        Expr::Record {
            base: None,
            fields: vec![RecordExprField {
                field: QualIdent {
                    module_path: None,
                    name: LowerIdent::new("unk_field")?,
                },
                value: None,
            }],
        },
        sp,
    );
    let e_unk_proj = ast.alloc(
        Expr::Field {
            base: e_rec_pun_free,
            field: QualIdent {
                module_path: None,
                name: LowerIdent::new("unk_field")?,
            },
        },
        sp,
    );
    let e_unk_ctor = ast.alloc(
        Expr::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("UnkCtor")?,
            }),
            arg: Some(e_int),
        },
        sp,
    );
    let p_var = ast.alloc(Pattern::Var(ValueName::Ident(LowerIdent::new("v")?)), sp);
    let e_free_var = ast.alloc(
        Expr::Ident(QualIdent {
            module_path: None,
            name: ValueName::Ident(LowerIdent::new("captured_v")?),
        }),
        sp,
    );
    let e_letop_builtin = ast.alloc(
        Expr::LetOp {
            let_op: String::from("let+"),
            first: LetOpBinding {
                pat: p_var,
                params: Vec::new(),
                ty: None,
                expr: e_int,
            },
            ands: Vec::new(),
            body: e_free_var,
        },
        sp,
    );

    for eid in [e_ext_expr, e_ext_empty, e_clone, e_rec_pun_free] {
        let _ = collect_free_vars_expr(&ast, eid, &BTreeSet::new())?;
    }

    let mut exprs = vec![
        e_ext_expr,
        e_ext_empty,
        e_rec_pun_free,
        e_unk_proj,
        e_unk_ctor,
        e_letop_builtin,
    ];
    exprs.extend(build_index_and_apply_edges(&mut ast, e_int, sp)?);
    run_ast_lowering_edges(&typed, &mut ast, sp, &exprs)
}

/// Allocates `.[]`, `.{}`, multi-index `.()`, and non-intrinsic unary/binary `Apply` expressions.
///
/// # Arguments
/// * `ast` - Mutable [`AstArena`].
/// * `e_int` - Seed integer [`ExprId`].
/// * `sp` - Scratch [`SourceSpan`].
///
/// # Returns
/// Vector of constructed [`ExprId`]s.
///
/// # Errors
/// Returns [`OlangError`] on identifier validation failure.
fn build_index_and_apply_edges(
    ast: &mut AstArena,
    e_int: ExprId,
    sp: SourceSpan,
) -> OlangResult<Vec<ExprId>> {
    let e_unit = ast.alloc(Expr::Constant(Constant::Unit), sp);
    let mut out = Vec::new();
    for (bracket, indices, assign) in [
        (IndexBracket::Bracket, vec![e_int], None),
        (IndexBracket::Bracket, vec![e_int], Some(e_int)),
        (IndexBracket::Brace, vec![e_int], None),
        (IndexBracket::Brace, vec![e_int], Some(e_int)),
        (IndexBracket::Paren, vec![e_int, e_int], None),
        (IndexBracket::Paren, vec![e_int, e_int], Some(e_int)),
    ] {
        out.push(ast.alloc(
            Expr::Index {
                bracket,
                op_module_path: None,
                custom_op: None,
                base: e_unit,
                indices,
                assign,
            },
            sp,
        ));
    }
    let arg_i = CallArg {
        label: ParamLabel::Nolabel,
        expr: e_int,
    };
    let bin_fn = ast.alloc(
        Expr::Ident(QualIdent {
            module_path: None,
            name: ValueName::Operator(OperatorIdent::new("|+|")?),
        }),
        sp,
    );
    let un_fn = ast.alloc(
        Expr::Ident(QualIdent {
            module_path: None,
            name: ValueName::Ident(LowerIdent::new("custom_un")?),
        }),
        sp,
    );
    append_record_and_let_edges(ast, e_int, &arg_i, sp, &mut out)?;
    out.push(ast.alloc(
        Expr::Apply {
            func: bin_fn,
            args: vec![arg_i.clone(), arg_i.clone()],
        },
        sp,
    ));
    out.push(ast.alloc(
        Expr::Apply {
            func: un_fn,
            args: vec![arg_i],
        },
        sp,
    ));
    Ok(out)
}

/// Appends empty-record, nullary-unboxed, wildcard-param `let`, and `ValOnlyMod` apply edges to `out`.
///
/// # Arguments
/// * `ast` - Mutable [`AstArena`].
/// * `e_int` - Seed integer [`ExprId`].
/// * `arg_i` - Reusable [`CallArg`].
/// * `sp` - Scratch [`SourceSpan`].
/// * `out` - Output [`ExprId`] vector.
///
/// # Errors
/// Returns [`OlangError`] on identifier validation failure.
fn append_record_and_let_edges(
    ast: &mut AstArena,
    e_int: ExprId,
    arg_i: &CallArg,
    sp: SourceSpan,
    out: &mut Vec<ExprId>,
) -> OlangResult<()> {
    let val_mod_fn = ast.alloc(
        Expr::Ident(QualIdent {
            module_path: Some(ModPath::Ident(UpperIdent::new("ValOnlyMod")?)),
            name: ValueName::Ident(LowerIdent::new("sub_fn")?),
        }),
        sp,
    );
    let p_any = ast.alloc(Pattern::Any, sp);
    out.push(ast.alloc(
        Expr::Record {
            base: None,
            fields: Vec::new(),
        },
        sp,
    ));
    out.push(ast.alloc(
        Expr::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("UnboxedUnit")?,
            }),
            arg: None,
        },
        sp,
    ));
    out.push(ast.alloc(
        Expr::Let {
            rec_flag: RecFlag::NonRecursive,
            bindings: vec![olang_syntax::ast::LetBinding {
                pat: p_any,
                params: vec![FuncParam::NewType(vec![LowerIdent::new("t")?])],
                ty_constraint: None,
                expr: e_int,
                attrs: Vec::new(),
                span: sp,
            }],
            body: e_int,
        },
        sp,
    ));
    out.push(ast.alloc(
        Expr::Apply {
            func: val_mod_fn,
            args: vec![arg_i.clone()],
        },
        sp,
    ));
    Ok(())
}

/// Allocates pattern/refutation edge AST nodes (`Interval`, `TypeDispatch`, `UnboxedUnit`, `Or` module, `.` arms).
///
/// # Arguments
/// * `ast` - Mutable [`AstArena`].
/// * `e_int` - Seed integer [`ExprId`].
/// * `sp` - Scratch [`SourceSpan`].
///
/// # Returns
/// Tuple `(edge_pats, refut_arm, eff_refut_arm, e_refut_rec)`.
///
/// # Errors
/// Returns [`OlangError`] on identifier validation failure.
fn build_pattern_and_refut_edges(
    ast: &mut AstArena,
    e_int: ExprId,
    sp: SourceSpan,
) -> OlangResult<(Vec<PatId>, MatchArm, MatchArm, ExprId)> {
    let p_any = ast.alloc(Pattern::Any, sp);
    let p_unit_intv = ast.alloc(
        Pattern::Interval {
            lo: Constant::Unit,
            hi: Constant::Unit,
        },
        sp,
    );
    let p_unk_disp = ast.alloc(
        Pattern::TypeDispatch(QualIdent {
            module_path: None,
            name: LowerIdent::new("no_such_pv")?,
        }),
        sp,
    );
    let p_unboxed_none = ast.alloc(
        Pattern::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("UnboxedUnit")?,
            }),
            type_vars: Vec::new(),
            arg: None,
        },
        sp,
    );
    let p_unp_m = ast.alloc(
        Pattern::UnpackModule {
            name: Some(UpperIdent::new("OrMod")?),
            sig_ty: None,
        },
        sp,
    );
    let p_or_mod = ast.alloc(
        Pattern::Or {
            left: p_unp_m,
            right: p_unp_m,
        },
        sp,
    );
    let p_eff_arm = ast.alloc(
        Pattern::Effect {
            eff_pat: p_any,
            cont_pat: p_any,
        },
        sp,
    );
    let refut_arm = MatchArm {
        pat: p_any,
        guard: None,
        rhs: MatchRhs::RefutationDot,
        span: sp,
    };
    let eff_refut_arm = MatchArm {
        pat: p_eff_arm,
        guard: None,
        rhs: MatchRhs::RefutationDot,
        span: sp,
    };
    let p_open = ast.alloc(
        Pattern::Open {
            module_path: ModPath::Ident(UpperIdent::new("M")?),
            pat: p_any,
        },
        sp,
    );
    let e_cases = ast.alloc(
        Expr::Function(FunctionExpr::Cases(vec![refut_arm.clone()])),
        sp,
    );
    let e_refut_rec = ast.alloc(
        Expr::Let {
            rec_flag: RecFlag::Recursive,
            bindings: vec![olang_syntax::ast::LetBinding {
                pat: p_open,
                params: Vec::new(),
                ty_constraint: None,
                expr: e_cases,
                attrs: Vec::new(),
                span: sp,
            }],
            body: e_int,
        },
        sp,
    );
    Ok((
        vec![p_unit_intv, p_unk_disp, p_unboxed_none, p_or_mod],
        refut_arm,
        eff_refut_arm,
        e_refut_rec,
    ))
}

/// Allocates structure extension items, virtual class items, and constrained module expressions.
///
/// # Arguments
/// * `ast` - Mutable [`AstArena`].
/// * `e_int` - Seed integer [`ExprId`].
/// * `sp` - Scratch [`SourceSpan`].
///
/// # Returns
/// Pair `(struct_items, constrained_mod_expr)`.
///
/// # Errors
/// Returns [`OlangError`] on identifier validation failure.
fn build_module_and_class_edges(
    ast: &mut AstArena,
    e_int: ExprId,
    sp: SourceSpan,
) -> OlangResult<(Vec<StructItemId>, ModExprId)> {
    let s_ext1 = ast.alloc(
        StructItem::Extension {
            name: AttrName::new("sext")?,
            payload: AttrPayload::Expr(e_int),
        },
        sp,
    );
    let s_ext2 = ast.alloc(
        StructItem::Extension {
            name: AttrName::new("sext0")?,
            payload: AttrPayload::Empty,
        },
        sp,
    );
    let ce_unk_path = ast.alloc(
        ClassExpr::Path {
            path: QualIdent {
                module_path: None,
                name: LowerIdent::new("missing_parent")?,
            },
            args: Vec::new(),
        },
        sp,
    );
    let vname = LowerIdent::new("virt_iv")?;
    let ce_virt = ast.alloc(
        ClassExpr::Structure(ObjectBody {
            self_pat: None,
            fields: vec![
                ClassField::Inherit {
                    override_flag: OverrideFlag::Fresh,
                    class_expr: ce_unk_path,
                    alias: None,
                },
                ClassField::Val {
                    override_flag: OverrideFlag::Fresh,
                    mutable_flag: MutableFlag::Immutable,
                    virtual_flag: VirtualFlag::Virtual,
                    name: vname.clone(),
                    ty: None,
                    init: None,
                },
                ClassField::Val {
                    override_flag: OverrideFlag::Override,
                    mutable_flag: MutableFlag::Immutable,
                    virtual_flag: VirtualFlag::Virtual,
                    name: vname,
                    ty: None,
                    init: None,
                },
                ClassField::Method {
                    override_flag: OverrideFlag::Fresh,
                    private_flag: PrivateFlag::Public,
                    virtual_flag: VirtualFlag::Virtual,
                    name: LowerIdent::new("virt_m")?,
                    params: Vec::new(),
                    ty: None,
                    body: None,
                },
            ],
        }),
        sp,
    );
    let s_cls = ast.alloc(
        StructItem::Class(vec![ClassDecl {
            virtual_flag: VirtualFlag::Virtual,
            params: Vec::new(),
            name: LowerIdent::new("virt_cls")?,
            term_params: Vec::new(),
            sig_ty: None,
            body: ce_virt,
            attrs: Vec::new(),
            span: sp,
        }]),
        sp,
    );
    let items = vec![s_ext1, s_ext2, s_cls];
    let m_struct = ast.alloc(ModExpr::Struct(items.clone()), sp);
    let m_con = ast.alloc(
        ModExpr::Constraint {
            expr: m_struct,
            sig_ty: ModTypeId::new(0),
        },
        sp,
    );
    Ok((items, m_con))
}

/// Executes lowering on constructed AST nodes plus pattern/module/class edge cases.
///
/// # Arguments
/// * `typed` - Seed [`TypedModule`].
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
/// * `exprs` - Constructed [`ExprId`] slice.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn run_ast_lowering_edges(
    typed: &TypedModule,
    ast: &mut AstArena,
    sp: SourceSpan,
    exprs: &[ExprId],
) -> OlangResult<()> {
    let e_int = ast.alloc(
        Expr::Constant(Constant::Int(String::from("1"), IntSuffix::Int63)),
        sp,
    );
    let (edge_pats, refut_arm, eff_refut_arm, e_refut_rec) =
        build_pattern_and_refut_edges(ast, e_int, sp)?;
    let (s_items, m_constrained) = build_module_and_class_edges(ast, e_int, sp)?;
    let ty_atomic = ast.alloc(TypeExpr::Any, sp);
    let tdecl_atomic = TypeDecl {
        name: LowerIdent::new("arec")?,
        params: Vec::new(),
        manifest: Some(TypeExprId::new(99_999)),
        kind: TypeDeclKind::Record(vec![RecordFieldDecl {
            mutable_flag: MutableFlag::Mutable,
            name: LowerIdent::new("af")?,
            ty: ty_atomic,
            attrs: vec![Attribute {
                style: AttrStyle::ItemAt,
                name: AttrName::new("atomic")?,
                payload: AttrPayload::Empty,
                span: sp,
            }],
        }]),
        private_flag: PrivateFlag::Public,
        constraints: Vec::new(),
        attrs: Vec::new(),
        span: sp,
    };
    let ext_bad_ty = ExternalDecl {
        name: ValueName::Ident(LowerIdent::new("ext_bad")?),
        ty: TypeExprId::new(99_999),
        primitives: Vec::new(),
        attrs: Vec::new(),
        span: sp,
    };

    let mut fb = FunctionBuilder::new(
        "ast_edges",
        SymbolVisibility::Public,
        &[],
        &[MlirType::Hloml(HlomlType::Val)],
    );
    let mut ctx = LowerCtx::new(typed, ast);
    register_type_decls_meta(&mut ctx, &[tdecl_atomic]);
    let _ = register_external_meta(&mut ctx, &mut fb, &ext_bad_ty);

    let dummy = fb.hloml().const_int(0);
    ctx.val_env.insert(String::from("captured_v"), dummy);
    ctx.val_env.insert(String::from("ValOnlyMod"), dummy);
    ctx.val_env.insert(String::from("val_only_cls"), dummy);
    ctx.ctors.insert(
        String::from("UnboxedUnit"),
        olang_lower_hloml::CtorDesc {
            runtime_tag: 0,
            arity: 0,
            unboxed: UnboxedFlag::Unboxed,
            flavor: olang_lower_hloml::CtorFlavor::Adt,
            inline_fields: Vec::new(),
        },
    );
    ctx.active_self = Some(ActiveObjectSelf {
        self_obj: dummy,
        ivar_slots: BTreeMap::new(),
        slot_delta: None,
    });

    for &eid in exprs {
        let _ = lower_expr(&mut ctx, &mut fb, eid)?;
    }
    let _ = lower_expr(&mut ctx, &mut fb, e_refut_rec)?;
    let _ = lower_try_expr(
        &mut ctx,
        &mut fb,
        e_int,
        &[refut_arm],
        MlirType::Hloml(HlomlType::Int),
        sp,
    )?;
    let _ = lower_match_expr(
        &mut ctx,
        &mut fb,
        e_int,
        &[eff_refut_arm],
        MlirType::Hloml(HlomlType::Int),
        sp,
    )?;

    exercise_mod_path_and_new_edges(
        &mut ctx,
        &mut fb,
        dummy,
        &edge_pats,
        &s_items,
        m_constrained,
    )
}

/// Exercises pattern edge cases, `resolve_mod_path_val` `Apply`/`Dot`, and `lower_new_instance` branches.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `dummy` - Scratch [`SsaVal`].
/// * `edge_pats` - Constructed [`PatId`] slice.
/// * `s_items` - Constructed [`StructItemId`] slice.
/// * `m_constrained` - Constrained [`ModExprId`].
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_mod_path_and_new_edges(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    dummy: SsaVal,
    edge_pats: &[PatId],
    s_items: &[StructItemId],
    m_constrained: ModExprId,
) -> OlangResult<()> {
    let (fblk, _) = fb.create_block(&[]);
    let mut pb = PatBindings::default();
    let mut vset = BTreeSet::new();
    for &pid in edge_pats {
        collect_pattern_vars(ctx.ast, pid, &mut vset)?;
        compile_single_pattern(
            ctx,
            fb,
            pid,
            ScrutineeSpec {
                val: dummy,
                sem_ty: None,
            },
            fblk,
            &mut pb,
        )?;
    }

    let mv = lower_mod_expr(ctx, fb, m_constrained)?;
    ctx.mod_env.insert(String::from("MCon"), mv);
    let _ = lower_struct_items_into_slots(ctx, fb, s_items)?;

    for mp in [
        ModPath::Dot(
            Box::new(ModPath::Ident(UpperIdent::new("ValOnlyMod")?)),
            UpperIdent::new("Sub")?,
        ),
        ModPath::Apply(
            Box::new(ModPath::Ident(UpperIdent::new("MCon")?)),
            Box::new(ModPath::Ident(UpperIdent::new("ValOnlyMod")?)),
        ),
        ModPath::Apply(
            Box::new(ModPath::Ident(UpperIdent::new("MCon")?)),
            Box::new(ModPath::Ident(UpperIdent::new("ExternalStd")?)),
        ),
    ] {
        let _ = resolve_mod_path_val(ctx, fb, &mp);
    }

    let _ = lower_new_instance(
        ctx,
        fb,
        &QualIdent {
            module_path: Some(ModPath::Ident(UpperIdent::new("MCon")?)),
            name: LowerIdent::new("virt_cls")?,
        },
        MlirType::Hloml(HlomlType::Closure),
    )?;
    let _ = lower_new_instance(
        ctx,
        fb,
        &QualIdent {
            module_path: None,
            name: LowerIdent::new("val_only_cls")?,
        },
        MlirType::Hloml(HlomlType::Object),
    )?;
    let _ = lower_new_instance(
        ctx,
        fb,
        &QualIdent {
            module_path: Some(ModPath::Ident(UpperIdent::new("UnboundMod")?)),
            name: LowerIdent::new("missing_cls")?,
        },
        MlirType::Hloml(HlomlType::Object),
    )?;
    exercise_error_and_tuple_sem_edges(ctx, fb, dummy, fblk)
}

/// Covers non-tuple `sem_ty` in `compile_tuple_pattern` and error propagation through lifted match/try/eval closures.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `dummy` - Scratch [`SsaVal`].
/// * `fblk` - Failure [`olang_mlir::builder::BlockId`].
///
/// # Errors
/// Returns [`OlangError`] if expected errors fail to propagate.
fn exercise_error_and_tuple_sem_edges(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    dummy: SsaVal,
    fblk: olang_mlir::builder::BlockId,
) -> OlangResult<()> {
    let sp = SourceSpan::from_ordered(ByteOffset::new(0), 1);
    let mut err_ast = AstArena::new();
    let p_any = err_ast.alloc(Pattern::Any, sp);
    let p_tup = err_ast.alloc(
        Pattern::Tuple {
            items: vec![(Some(LabelIdent::new("a")?), p_any)],
            closed: olang_syntax::ast::ClosedFlag::Closed,
        },
        sp,
    );
    let bad_expr = ExprId::new(999_999);
    let ok_expr = err_ast.alloc(Expr::Constant(Constant::Unit), sp);
    let inl_non_rec_ctor = err_ast.alloc(
        Expr::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("InlineEdge")?,
            }),
            arg: Some(ok_expr),
        },
        sp,
    );
    let bad_eval_item = err_ast.alloc(StructItem::Eval(bad_expr), sp);
    let p_exn = err_ast.alloc(Pattern::Exception(p_any), sp);
    let p_eff = err_ast.alloc(
        Pattern::Effect {
            eff_pat: p_any,
            cont_pat: p_any,
        },
        sp,
    );
    let mut sub_ctx = LowerCtx::new(ctx.typed, &err_ast);
    sub_ctx.ctors.insert(
        String::from("InlineEdge"),
        olang_lower_hloml::CtorDesc {
            runtime_tag: 0,
            arity: 1,
            unboxed: UnboxedFlag::Boxed,
            flavor: olang_lower_hloml::CtorFlavor::Adt,
            inline_fields: vec![String::from("ix")],
        },
    );
    let _ = lower_expr(&mut sub_ctx, fb, inl_non_rec_ctor)?;

    let sem_non_tuple = sub_ctx.typed.expr_types.values().next().copied();
    let mut pb = PatBindings::default();
    compile_single_pattern(
        &mut sub_ctx,
        fb,
        p_tup,
        ScrutineeSpec {
            val: dummy,
            sem_ty: sem_non_tuple,
        },
        fblk,
        &mut pb,
    )?;

    check(
        lower_struct_items_into_slots(&mut sub_ctx, fb, &[bad_eval_item]).is_err(),
        "StructItem::Eval invalid ExprId propagates Err",
    )?;
    exercise_lifted_closure_errors(
        &mut sub_ctx,
        fb,
        (p_any, p_exn, p_eff),
        (ok_expr, bad_expr),
        sp,
    )
}

/// Verifies error propagation through lifted `try` and `match` (`exception` and `effect`) closures.
///
/// # Arguments
/// * `sub_ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `pats` - Tuple `(p_any, p_exn, p_eff)`.
/// * `exprs` - Tuple `(ok_expr, bad_expr)`.
/// * `sp` - Scratch [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError`] if expected errors fail to propagate.
fn exercise_lifted_closure_errors(
    sub_ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    pats: (PatId, PatId, PatId),
    exprs: (ExprId, ExprId),
    sp: SourceSpan,
) -> OlangResult<()> {
    let (p_any, p_exn, p_eff) = pats;
    let (ok_expr, bad_expr) = exprs;
    let ok_val_arm = MatchArm {
        pat: p_any,
        guard: None,
        rhs: MatchRhs::Expr(ok_expr),
        span: sp,
    };
    let bad_val_arm = MatchArm {
        pat: p_any,
        guard: None,
        rhs: MatchRhs::Expr(bad_expr),
        span: sp,
    };
    let ok_exn_arm = MatchArm {
        pat: p_exn,
        guard: None,
        rhs: MatchRhs::Expr(ok_expr),
        span: sp,
    };
    let bad_exn_arm = MatchArm {
        pat: p_exn,
        guard: None,
        rhs: MatchRhs::Expr(bad_expr),
        span: sp,
    };
    let ok_eff_arm = MatchArm {
        pat: p_eff,
        guard: None,
        rhs: MatchRhs::Expr(ok_expr),
        span: sp,
    };
    let bad_eff_arm = MatchArm {
        pat: p_eff,
        guard: None,
        rhs: MatchRhs::Expr(bad_expr),
        span: sp,
    };
    let rty = MlirType::Hloml(HlomlType::Unit);
    check(
        lower_try_expr(
            sub_ctx,
            fb,
            bad_expr,
            std::slice::from_ref(&ok_val_arm),
            rty,
            sp,
        )
        .is_err()
            && lower_match_expr(sub_ctx, fb, bad_expr, &[ok_exn_arm], rty, sp).is_err()
            && lower_match_expr(sub_ctx, fb, ok_expr, &[bad_exn_arm], rty, sp).is_err()
            && lower_match_expr(
                sub_ctx,
                fb,
                bad_expr,
                std::slice::from_ref(&ok_eff_arm),
                rty,
                sp,
            )
            .is_err()
            && lower_match_expr(sub_ctx, fb, ok_expr, &[bad_val_arm, ok_eff_arm], rty, sp).is_err()
            && lower_match_expr(sub_ctx, fb, ok_expr, &[ok_val_arm, bad_eff_arm], rty, sp).is_err(),
        "lifted closure error propagation in try/match",
    )
}
