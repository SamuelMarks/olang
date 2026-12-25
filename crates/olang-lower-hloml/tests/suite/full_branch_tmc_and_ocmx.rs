// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Tail-modulo-cons (TMC) AST shapes, cross-module functors, and class vtable `.ocmx` coverage.

use super::full_branch_unboxed_and_intrinsics::{check, compile_unit, lower_ml, mk_fatal_w71_expr};
use olang_codegen::CrossModuleInlineMode;
use olang_codegen::ExactArity;
use olang_codegen::ImportedOcmxTable;
use olang_codegen::OcmxClassLayout;
use olang_codegen::OcmxClassMethod;
use olang_codegen::OcmxExportSymbol;
use olang_codegen::OcmxSummary;
use olang_codegen::UncurriedSymbolName;
use olang_error::OlangResult;
use olang_error::warnings::OcamlWarningNumber;
use olang_lower_hloml::CtorDesc;
use olang_lower_hloml::CtorFlavor;
use olang_lower_hloml::FieldDesc;
use olang_lower_hloml::LowerCtx;
use olang_lower_hloml::lower_expr;
use olang_lower_hloml::lower_implementation_to_hloml;
use olang_lower_hloml::module_object_lower::lower_mod_expr;
use olang_lower_hloml::module_object_lower::lower_struct_items_into_slots;
use olang_lower_hloml::module_object_lower::register_class_decl_meta;
use olang_lower_hloml::tmc_lower::try_lower_tmc_rec_group;
use olang_mlir::MeliorBackend;
use olang_mlir::builder::BlockSpec;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_ports::fs::InMemoryFs;
use olang_sema::SemaConfig;
use olang_sema::TypedModule;
use olang_sema::check_implementation;
use olang_sema::types::AtomicFieldFlag;
use olang_sema::types::SemFunctorParam;
use olang_sema::types::SemSig;
use olang_sema::types::SigModuleEntry;
use olang_sema::types::UnboxedFlag;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::AttrPayload;
use olang_syntax::ast::AttrStyle;
use olang_syntax::ast::Attribute;
use olang_syntax::ast::BoolLit;
use olang_syntax::ast::CallArg;
use olang_syntax::ast::ClassDecl;
use olang_syntax::ast::ClassExpr;
use olang_syntax::ast::ClassField;
use olang_syntax::ast::Constant;
use olang_syntax::ast::ConstructorHead;
use olang_syntax::ast::Expr;
use olang_syntax::ast::FuncParam;
use olang_syntax::ast::FunctionExpr;
use olang_syntax::ast::LetBinding;
use olang_syntax::ast::MatchArm;
use olang_syntax::ast::MatchRhs;
use olang_syntax::ast::ModExpr;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::ObjectBody;
use olang_syntax::ast::OverrideFlag;
use olang_syntax::ast::ParamLabel;
use olang_syntax::ast::Pattern;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::QualIdent;
use olang_syntax::ast::RecordExprField;
use olang_syntax::ast::StructItem;
use olang_syntax::ast::ValueName;
use olang_syntax::ast::VirtualFlag;
use olang_syntax::lexer::IntSuffix;
use olang_types::compiler::AttrName;
use olang_types::compiler::ClassExprId;
use olang_types::compiler::ExprId;
use olang_types::compiler::LabelIdent;
use olang_types::compiler::LowerIdent;
use olang_types::compiler::OptimizationLevel;
use olang_types::compiler::PatId;
use olang_types::compiler::TargetTriple;
use olang_types::compiler::UpperIdent;
use olang_types::paths::NonEmptyText;
use olang_types::span::ByteOffset;
use olang_types::span::SourceSpan;
use std::path::Path;
use std::path::PathBuf;

/// Covers `tmc_lower.rs` surface OCaml branches (peer shadowing, wrapper constraints, `[@@unboxed]` records,
/// `[@ocaml.tailcall]`, active ambiguous W72, unsaturated labeled/optional peer calls, and capturing mixed peers).
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lowering or assertion failure.
#[test]
pub(super) fn tmc_lower_surface_and_ast_branches_covered() -> OlangResult<()> {
    let ir = lower_ml(
        r"
type u_int_tmc = { ui : int } [@@unboxed]
type tmc_tree = TLeaf | TNode of tmc_tree * tmc_tree

let [@tail_mod_cons] rec shadow_tmc n =
  if n <= 0 then
    let shadow_tmc = [] in shadow_tmc
  else
    (n :: (shadow_tmc (n - 1) : int list) : int list)

let [@tail_mod_cons] rec unboxed_non_prod (n : int) : u_int_tmc =
  if n <= 0 then { ui = 0 } else { ui = (unboxed_non_prod (n - 1)).ui + 1 }

let [@tail_mod_cons] rec ambig_active n =
  if n <= 0 then TLeaf
  else if n = 1 then
    TNode (((ambig_active 0)[@ocaml.tailcall true]), ((ambig_active 0)[@ocaml.tailcall false]))
  else
    TNode (TLeaf, ambig_active (n - 1))

let [@tail_mod_cons] rec lbl_tmc : 'w. a:int -> b:int -> ?c:int -> ?d:int -> int -> int list =
  fun ~a ~b ?(c = 0) ?(d = 0) x ->
    if x <= 0 then []
    else (x + a + b + c + d) :: lbl_tmc ~b ~a ?d:(Some 1) ?c:(Some 2) (x - 1)

let [@tail_mod_cons] rec opt_omit_tmc : 'w. ?c:int -> a:int -> int -> int list =
  fun ?(c = 0) ~a x ->
    if x <= 0 then []
    else (x + a + c) :: opt_omit_tmc ~a (x - 1)

let [@tail_mod_cons] rec unsat_pos (x : int) (y : int) : int = x + y
and [@tail_mod_cons] unsat_pos_caller () : int -> int = unsat_pos 1

let [@tail_mod_cons] rec unsat_lbl ~a ~b : int = a + b
and [@tail_mod_cons] unsat_lbl_caller () : a:int -> int = unsat_lbl ~b:2

let [@tail_mod_cons] rec unsat_opt ?(c = 0) ~a (x : int) : int = a + c + x
and [@tail_mod_cons] unsat_opt_caller () : ?c:int -> int -> int = unsat_opt ~a:3

let mixed_capturing_tmc outer_bias xs =
  let [@tail_mod_cons] rec map_p l =
    match l with
    | [] -> []
    | h :: t -> (h + helper_p outer_bias) :: map_p t
  and helper_p y =
    if y <= 0 then List.length (map_p []) else y + 1
  in
  map_p xs

let local_zero_cap_tmc xs =
  let [@tail_mod_cons] rec zmap l =
    match l with
    | [] -> []
    | h :: t -> (h + 1) :: zmap t
  in
  zmap xs

let [@tail_mod_cons] rec pos_then_lbl n ~a =
  if n <= 0 then [] else (n + a) :: pos_then_lbl (n - 1) ~a:(a + 1)

let tc_id_h z = z
let [@tail_mod_cons] rec ocaml_tc_attr_tmc n =
  if n <= 0 then [] else ((tc_id_h n)[@ocaml.tailcall]) :: ocaml_tc_attr_tmc (n - 1)
",
    )?;
    check(
        ir.contains("tmc_dps_shadow_tmc") && ir.contains("tmc_dps_lbl_tmc"),
        "TMC surface branches lowered and verified",
    )?;
    let mut fatal_cfg = SemaConfig::default();
    fatal_cfg.warning_filters.apply_warning_spec("+71+72")?;
    fatal_cfg.warning_filters.apply_warn_error_spec("+71+72")?;
    for fatal_src in [
        "let h x = x\nlet [@tail_mod_cons] rec f n = if n <= 0 then [] else ((h n)[@tailcall]) :: f (n - 1)\n",
        "type t = L | N of t * t\nlet [@tail_mod_cons] rec f n = if n <= 0 then L else if n = 1 then N (((f 0)[@tailcall]), ((f 0)[@tailcall])) else N (L, f (n - 1))\n",
        "let g x = [x]\nlet [@tail_mod_cons] rec f n = if n <= 0 then g 0 else n :: f (n - 1)\n",
        "type t = L | N of t * t\nlet [@tail_mod_cons] rec f n = N (((f n)[@tailcall]), ((f n)[@tailcall]))\n",
        "let [@tail_mod_cons] rec f n = n\n",
        "type c = C of c\nlet [@tail_mod_cons] rec x = C x\n",
    ] {
        let mut backend = MeliorBackend::new();
        let res = lower_implementation_to_hloml(
            Path::new("fatal_tmc.ml"),
            fatal_src,
            &fatal_cfg,
            None,
            &mut backend,
        );
        check(res.is_err(), "promoted W71/W72 fatal error")?;
    }
    exercise_tmc_ast_edge_cases()
}

/// Exercises `tmc_lower.rs` AST-level structure payloads, malformed constructor shapes, and error propagation.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
pub(super) fn exercise_tmc_ast_edge_cases() -> OlangResult<()> {
    let mut typed = check_implementation(
        Path::new("tmc_ast.ml"),
        "let seed = 1\n",
        &SemaConfig::default(),
        None,
    )?;
    typed
        .warnings
        .push(olang_sema::checker::SemaDiagnostic::warning_with_code(
            PathBuf::from("tmc_ast.ml"),
            1,
            1,
            OcamlWarningNumber::FRAGILE_MATCH,
            "seed",
        ));
    let mut ast = AstArena::new();
    let sp = SourceSpan::from_ordered(ByteOffset::new(0), 1);
    let tmc_attr = Attribute {
        style: AttrStyle::ItemAt,
        name: AttrName::new("tail_mod_cons")?,
        payload: AttrPayload::Empty,
        span: sp,
    };
    let e_false = ast.alloc(Expr::Constant(Constant::Bool(BoolLit::False)), sp);
    let s_eval_false = ast.alloc(StructItem::Eval(e_false), sp);
    let s_non_eval = ast.alloc(
        StructItem::Extension {
            name: AttrName::new("noop")?,
            payload: AttrPayload::Empty,
        },
        sp,
    );
    let p_f = ast.alloc(Pattern::Var(ValueName::Ident(LowerIdent::new("f")?)), sp);
    let p_x = ast.alloc(Pattern::Var(ValueName::Ident(LowerIdent::new("x")?)), sp);
    let e_f = ast.alloc(
        Expr::Ident(QualIdent {
            module_path: None,
            name: ValueName::Ident(LowerIdent::new("f")?),
        }),
        sp,
    );
    let e_zero = ast.alloc(
        Expr::Constant(Constant::Int(String::from("0"), IntSuffix::Int63)),
        sp,
    );
    let e_rec_call = ast.alloc(
        Expr::Apply {
            func: e_f,
            args: vec![CallArg {
                label: ParamLabel::Nolabel,
                expr: e_zero,
            }],
        },
        sp,
    );
    let call_struct_false = ast.alloc(
        Expr::Attributed {
            expr: e_rec_call,
            attr: Attribute {
                style: AttrStyle::ItemAt,
                name: AttrName::new("tailcall")?,
                payload: AttrPayload::Structure(vec![s_eval_false]),
                span: sp,
            },
        },
        sp,
    );
    let call_struct_other = ast.alloc(
        Expr::Attributed {
            expr: e_rec_call,
            attr: Attribute {
                style: AttrStyle::ItemAt,
                name: AttrName::new("tailcall")?,
                payload: AttrPayload::Structure(vec![s_non_eval]),
                span: sp,
            },
        },
        sp,
    );
    let ambig_cons = ast.alloc(
        Expr::Construct {
            ctor: ConstructorHead::Cons(call_struct_false, call_struct_other),
            arg: None,
        },
        sp,
    );
    run_tmc_ast_shapes_and_errors(
        &typed,
        &mut ast,
        sp,
        &tmc_attr,
        (p_f, p_x, e_zero, e_rec_call, ambig_cons),
    )
}

/// Runs `try_lower_tmc_rec_group` over constructor shape edge cases and invalid-handle error paths.
///
/// # Arguments
/// * `typed` - Seed [`TypedModule`].
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
/// * `tmc_attr` - `[@tail_mod_cons]` [`Attribute`].
/// * `seeds` - Tuple `(p_f, p_x, e_zero, e_rec_call, ambig_cons)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
pub(super) fn run_tmc_ast_shapes_and_errors(
    typed: &TypedModule,
    ast: &mut AstArena,
    sp: SourceSpan,
    tmc_attr: &Attribute,
    seeds: (PatId, PatId, ExprId, ExprId, ExprId),
) -> OlangResult<()> {
    let (p_f, p_x, e_zero, e_rec_call, ambig_cons) = seeds;
    let ty_any = ast.alloc(olang_syntax::ast::TypeExpr::Any, sp);
    let bad_e = ExprId::new(666_666);
    let fatal_e = mk_fatal_w71_expr(ast, sp)?;

    let mut all_tails = vec![ambig_cons];
    all_tails.extend(build_tmc_shape_tail_exprs(
        ast, sp, ty_any, e_zero, e_rec_call,
    )?);
    all_tails.extend(build_tmc_err_tail_exprs(
        ast, sp, ty_any, e_zero, e_rec_call, bad_e,
    )?);

    let valid_cons = ast.alloc(
        Expr::Construct {
            ctor: ConstructorHead::Cons(e_zero, e_rec_call),
            arg: None,
        },
        sp,
    );
    let bad_guard_cases = ast.alloc(
        Expr::Function(FunctionExpr::Cases(vec![MatchArm {
            pat: p_x,
            guard: Some(fatal_e),
            rhs: MatchRhs::Expr(valid_cons),
            span: sp,
        }])),
        sp,
    );

    let mut fb = FunctionBuilder::new(
        "tmc_edges",
        SymbolVisibility::Public,
        &[],
        &[MlirType::Hloml(HlomlType::Val)],
    );
    let mut ctx = LowerCtx::new(typed, ast);
    register_tmc_test_ctors_and_fields(&mut ctx);

    let val_param = FuncParam::Val {
        label: ParamLabel::Nolabel,
        default: None,
        pat: p_x,
    };
    for tail_e in all_tails {
        let lb = LetBinding {
            pat: p_f,
            params: vec![val_param.clone()],
            ty_constraint: None,
            expr: tail_e,
            attrs: vec![tmc_attr.clone()],
            span: sp,
        };
        let _ = try_lower_tmc_rec_group(&mut ctx, &mut fb, &[lb]);
    }

    let bad_opt_lb = LetBinding {
        pat: p_f,
        params: vec![
            FuncParam::Val {
                label: ParamLabel::Optional(LabelIdent::new("o")?),
                default: Some(fatal_e),
                pat: p_x,
            },
            val_param,
        ],
        ty_constraint: None,
        expr: valid_cons,
        attrs: vec![tmc_attr.clone()],
        span: sp,
    };
    let bad_cases_lb = LetBinding {
        pat: p_f,
        params: Vec::new(),
        ty_constraint: None,
        expr: bad_guard_cases,
        attrs: vec![tmc_attr.clone()],
        span: sp,
    };
    check(
        try_lower_tmc_rec_group(&mut ctx, &mut fb, &[bad_opt_lb]).is_err()
            && try_lower_tmc_rec_group(&mut ctx, &mut fb, &[bad_cases_lb]).is_err(),
        "TMC DPS param and Cases guard errors propagate",
    )
}

/// Allocates constructor/record/tuple shape tail expressions exercising `extract_raw_block_slots` and `peel_wrappers`.
///
/// # Arguments
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
/// * `ty_any` - Dummy [`olang_types::compiler::TypeExprId`].
/// * `e_zero` - Seed `0` [`ExprId`].
/// * `e_rec_call` - Seed recursive call [`ExprId`].
///
/// # Returns
/// Vector of shape tail [`ExprId`]s.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on identifier validation failure.
pub(super) fn build_tmc_shape_tail_exprs(
    ast: &mut AstArena,
    sp: SourceSpan,
    ty_any: olang_types::compiler::TypeExprId,
    e_zero: ExprId,
    e_rec_call: ExprId,
) -> OlangResult<Vec<ExprId>> {
    let e_empty_tup = ast.alloc(Expr::Tuple(Vec::new()), sp);
    let e_empty_rec = ast.alloc(
        Expr::Record {
            base: None,
            fields: Vec::new(),
        },
        sp,
    );
    let e_nocanon_rec = ast.alloc(
        Expr::Record {
            base: None,
            fields: vec![RecordExprField {
                field: QualIdent {
                    module_path: None,
                    name: LowerIdent::new("nocanon_f")?,
                },
                value: Some(e_rec_call),
            }],
        },
        sp,
    );
    let e_wrapped_rec = ast.alloc(
        Expr::Constraint {
            expr: e_nocanon_rec,
            ty: ty_any,
        },
        sp,
    );
    let e_inl_non_rec = ast.alloc(
        Expr::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("TmcInl")?,
            }),
            arg: Some(e_rec_call),
        },
        sp,
    );
    let e_wrapped_ctor = ast.alloc(
        Expr::Constraint {
            expr: e_inl_non_rec,
            ty: ty_any,
        },
        sp,
    );
    let e_multi_non_tup = ast.alloc(
        Expr::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("TmcPair")?,
            }),
            arg: Some(e_rec_call),
        },
        sp,
    );
    let lbl_tup = ast.alloc(
        Expr::Tuple(vec![
            (Some(LabelIdent::new("lx")?), e_zero),
            (None, e_rec_call),
        ]),
        sp,
    );
    let e_multi_lbl_tup = ast.alloc(
        Expr::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("TmcPair")?,
            }),
            arg: Some(lbl_tup),
        },
        sp,
    );
    let e_unknown_rec = ast.alloc(
        Expr::Record {
            base: None,
            fields: vec![RecordExprField {
                field: QualIdent {
                    module_path: None,
                    name: LowerIdent::new("unreg_tmc_f")?,
                },
                value: Some(e_rec_call),
            }],
        },
        sp,
    );
    let e_ctor_wrapped_arg = build_wrapped_tup_ctor_expr(ast, sp, ty_any, e_zero, e_rec_call)?;
    Ok(vec![
        e_empty_tup,
        e_empty_rec,
        e_unknown_rec,
        e_wrapped_rec,
        e_wrapped_ctor,
        e_ctor_wrapped_arg,
        e_multi_non_tup,
        e_multi_lbl_tup,
    ])
}

/// Allocates `TmcPair ((0, f 0) : _)` exercising `peel_wrappers` on constructor payload arguments.
///
/// # Arguments
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
/// * `ty_any` - Dummy [`olang_types::compiler::TypeExprId`].
/// * `e_zero` - Seed `0` [`ExprId`].
/// * `e_rec_call` - Seed recursive call [`ExprId`].
///
/// # Returns
/// Constructed [`ExprId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on identifier validation failure.
pub(super) fn build_wrapped_tup_ctor_expr(
    ast: &mut AstArena,
    sp: SourceSpan,
    ty_any: olang_types::compiler::TypeExprId,
    e_zero: ExprId,
    e_rec_call: ExprId,
) -> OlangResult<ExprId> {
    let valid_tup = ast.alloc(Expr::Tuple(vec![(None, e_zero), (None, e_rec_call)]), sp);
    let wrapped_tup = ast.alloc(
        Expr::Constraint {
            expr: valid_tup,
            ty: ty_any,
        },
        sp,
    );
    Ok(ast.alloc(
        Expr::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("TmcPair")?,
            }),
            arg: Some(wrapped_tup),
        },
        sp,
    ))
}

/// Allocates invalid-handle tail expressions exercising `flatten_apply_chain`, `peel_wrappers`, and `classify_slot_expr`.
///
/// # Arguments
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
/// * `ty_any` - Dummy [`olang_types::compiler::TypeExprId`].
/// * `e_zero` - Seed `0` [`ExprId`].
/// * `e_rec_call` - Seed recursive call [`ExprId`].
/// * `bad_e` - Out-of-bounds [`ExprId`].
///
/// # Returns
/// Vector of error-exercising tail [`ExprId`]s.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on identifier validation failure.
pub(super) fn build_tmc_err_tail_exprs(
    ast: &mut AstArena,
    sp: SourceSpan,
    ty_any: olang_types::compiler::TypeExprId,
    e_zero: ExprId,
    e_rec_call: ExprId,
    bad_e: ExprId,
) -> OlangResult<Vec<ExprId>> {
    let e_bad_apply = ast.alloc(
        Expr::Apply {
            func: bad_e,
            args: vec![CallArg {
                label: ParamLabel::Nolabel,
                expr: e_zero,
            }],
        },
        sp,
    );
    let e_bad_wrap = ast.alloc(
        Expr::Constraint {
            expr: bad_e,
            ty: ty_any,
        },
        sp,
    );
    let call_tc = ast.alloc(
        Expr::Attributed {
            expr: e_rec_call,
            attr: Attribute {
                style: AttrStyle::ItemAt,
                name: AttrName::new("tailcall")?,
                payload: AttrPayload::Empty,
                span: sp,
            },
        },
        sp,
    );
    let e_bad_slot_ambig = ast.alloc(
        Expr::Tuple(vec![(None, call_tc), (None, call_tc), (None, bad_e)]),
        sp,
    );
    let ambig_tail = ast.alloc(
        Expr::Construct {
            ctor: ConstructorHead::Cons(call_tc, call_tc),
            arg: None,
        },
        sp,
    );
    let bad_head = ast.alloc(Expr::Tuple(vec![(None, bad_e)]), sp);
    let e_ambig_with_bad = ast.alloc(
        Expr::Construct {
            ctor: ConstructorHead::Cons(bad_head, ambig_tail),
            arg: None,
        },
        sp,
    );
    let e_ctor_bad_arg = ast.alloc(
        Expr::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("TmcPair")?,
            }),
            arg: Some(bad_e),
        },
        sp,
    );
    let bad_if_slot = ast.alloc(
        Expr::IfThenElse {
            cond: e_zero,
            then_br: bad_e,
            else_br: Some(e_zero),
        },
        sp,
    );
    let e_cons_bad_slot0 = ast.alloc(
        Expr::Construct {
            ctor: ConstructorHead::Cons(bad_if_slot, e_rec_call),
            arg: None,
        },
        sp,
    );
    Ok(vec![
        e_bad_apply,
        e_bad_wrap,
        e_bad_slot_ambig,
        e_ambig_with_bad,
        e_ctor_bad_arg,
        e_cons_bad_slot0,
    ])
}

/// Inserts `TmcInl`, `TmcPair`, and `nocanon_f` descriptors into `ctx` for TMC AST tests.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
pub(super) fn register_tmc_test_ctors_and_fields(ctx: &mut LowerCtx<'_>) {
    ctx.ctors.insert(
        String::from("TmcInl"),
        CtorDesc {
            runtime_tag: 0,
            arity: 1,
            unboxed: UnboxedFlag::Boxed,
            flavor: CtorFlavor::Adt,
            inline_fields: vec![String::from("if1")],
        },
    );
    ctx.ctors.insert(
        String::from("TmcPair"),
        CtorDesc {
            runtime_tag: 1,
            arity: 2,
            unboxed: UnboxedFlag::Boxed,
            flavor: CtorFlavor::Adt,
            inline_fields: Vec::new(),
        },
    );
    ctx.fields.insert(
        String::from("nocanon_f"),
        FieldDesc {
            slot_index: 0,
            atomic: AtomicFieldFlag::Standard,
            unboxed: UnboxedFlag::Boxed,
            has_mutable_field: false,
            is_flat_float: false,
            all_fields: Vec::new(),
        },
    );
}

/// Covers `module_object_lower.rs` and `ocmx_lower.rs` cross-module functor specialization,
/// external `.ocmx` class multiple-inheritance slot shifting, 0-arg/2-arg/capturing external classes,
/// and repeated external `$unboxed` worker calls.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on compilation, lowering, or verification failure.
#[test]
pub(super) fn cross_module_functor_classes_and_ocmx_workers_covered() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let dir = PathBuf::from("/full_ocmx_cov");
    let empty_tbl = ImportedOcmxTable::new(CrossModuleInlineMode::Disabled);

    let ext_lib_src = r"
module type S = sig val k : int end
module Make (X : S) = struct
  module SubM = struct let z = 1 end
  let add_k y = X.k + y
end
module GenMake () = struct
  let g = 7
end
module SubOpt = struct
  let opt_add ?(bias = 5) x = x + bias
end

let helper_i n = n + 1
let float_use_peer (x : float) : float =
  let h = helper_i in
  x +. float_of_int (h 2)

let switch3 (n : int) : int =
  match n with
  | 0 -> 10
  | 1 -> 20
  | _ -> 30

let secret_bias = 100

class cap_parent = object
  val mutable cp = 1
  method get_cp = cp + secret_bias
end

class zero_parent = object
  val mutable zp = 2
  method get_zp = zp
end

class two_arg_parent (a0 : int) (b0 : int) = object
  val mutable tp = a0 + b0
  method set_tp (v : int) = tp <- v
  method get_tp (p : int * int) =
    let (u, _) = p in
    let _ = 1.5 in
    tp + u
end

class aliased_mid = object
  inherit zero_parent as zsup
  method mid_m = zsup#get_zp
end
";
    let (ext_sum, _) = compile_unit(&fs, &dir, "extlib", ext_lib_src, &empty_tbl)?;

    let mut inline_tbl = ImportedOcmxTable::new(CrossModuleInlineMode::Enabled);
    inline_tbl.insert_summary(&ext_sum);
    let mut direct_tbl = ImportedOcmxTable::new(CrossModuleInlineMode::Disabled);
    direct_tbl.insert_summary(&ext_sum);

    exercise_cross_module_clients(&fs, &dir, &inline_tbl, &direct_tbl)?;
    exercise_module_and_class_ast_edges(&ext_sum)
}

/// Compiles virtual downstream clients against `Extlib` in both inline and direct `.ocmx` modes.
///
/// # Arguments
/// * `fs` - Virtual [`InMemoryFs`].
/// * `dir` - Virtual directory path.
/// * `inline_tbl` - [`ImportedOcmxTable`] with [`CrossModuleInlineMode::Enabled`].
/// * `direct_tbl` - [`ImportedOcmxTable`] with [`CrossModuleInlineMode::Disabled`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on compilation or verification failure.
pub(super) fn exercise_cross_module_clients(
    fs: &InMemoryFs,
    dir: &Path,
    inline_tbl: &ImportedOcmxTable,
    direct_tbl: &ImportedOcmxTable,
) -> OlangResult<()> {
    let client_inline_src = r"
module Arg = struct let k = 11 end
module Inst = Extlib.Make(Arg)
module GenInst = Extlib.GenMake()

class local_mid = object
  inherit Extlib.cap_parent as sup1
end

class partial_child = Extlib.two_arg_parent 3

class multi_child (b0 : int) = object (self)
  inherit local_mid as sup2
  inherit Extlib.aliased_mid
  inherit Extlib.two_arg_parent 3 b0
  val virtual cp : int
  method check_all =
    self#set_tp 9;
    self#get_cp + self#mid_m + self#get_tp (4, 5)
end

let run_inline x =
  Inst.add_k x + GenInst.g + Extlib.switch3 x + Extlib.SubOpt.opt_add x
";
    let (_, inl_ir) = compile_unit(fs, dir, "client_inl", client_inline_src, inline_tbl)?;
    check(
        inl_ir.contains("cmeth_shift_") && inl_ir.contains("Extlib__cprep_aliased_mid"),
        "functor specialization and multi-inheritance slot shift verified",
    )?;

    let client_direct_src = r"
let run_direct (a : float) (b : float) : float =
  let s = float_of_int (Extlib.SubOpt.opt_add 9) in
  Extlib.float_use_peer a +. Extlib.float_use_peer b +. s
";
    let (_, dir_ir) = compile_unit(fs, dir, "client_dir", client_direct_src, direct_tbl)?;
    check(
        dir_ir.contains("Extlib__float_use_peer$unboxed"),
        "repeated $unboxed external call deduplicates declaration",
    )
}

/// Exercises `module_object_lower.rs` AST edge cases (`open Stdlib` without Stdlib, `ModExpr::Extension`,
/// `ClassExpr::Extension`, `ClassField::Attributed`, ghost `active_mod_prefix`, unknown external parents,
/// synthetic `remap_method_ir_self_slots` ops, unapplied immediate-object external inherit, and class errors).
///
/// # Arguments
/// * `ext_sum` - Compiled `Extlib` [`OcmxSummary`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
pub(super) fn exercise_module_and_class_ast_edges(ext_sum: &OcmxSummary) -> OlangResult<()> {
    let mut typed = check_implementation(
        Path::new("mod_obj_edges.ml"),
        "let base_v = 1\n",
        &SemaConfig::default(),
        None,
    )?;
    typed.external_modules.remove("Stdlib");

    let mut ocmx_tbl = ImportedOcmxTable::new(CrossModuleInlineMode::Disabled);
    ocmx_tbl.insert_summary(&build_synthetic_class_ocmx_summary()?);
    ocmx_tbl.insert_summary(ext_sum);
    let synth_sid = typed.arena.alloc_sig(SemSig::Structure(Box::default()));
    typed
        .external_modules
        .insert(String::from("Synthcls"), synth_sid);
    typed
        .external_modules
        .insert(String::from("Extlib"), synth_sid);
    let func_pref_sid = typed.arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Unit,
        result: synth_sid,
    });
    let fpref_stamp = typed.arena.fresh_stamp();
    typed.sig_body.modules.insert(
        String::from("FunctorPrefix"),
        SigModuleEntry {
            stamp: fpref_stamp,
            sig_id: func_pref_sid,
        },
    );

    let mut ast = AstArena::new();
    let sp = SourceSpan::from_ordered(ByteOffset::new(0), 1);
    let m_stdlib = ast.alloc(
        ModExpr::Path(ModPath::Ident(UpperIdent::new("Stdlib")?)),
        sp,
    );
    let s_open_std = ast.alloc(
        StructItem::Open {
            override_flag: OverrideFlag::Fresh,
            expr: m_stdlib,
        },
        sp,
    );
    let m_ext = ast.alloc(
        ModExpr::Extension {
            name: AttrName::new("mext")?,
            payload: AttrPayload::Empty,
        },
        sp,
    );
    let e_cap_ref = ast.alloc(
        Expr::Ident(QualIdent {
            module_path: None,
            name: ValueName::Ident(LowerIdent::new("ghost_cap")?),
        }),
        sp,
    );
    let mut fb = FunctionBuilder::new(
        "mod_obj_fn",
        SymbolVisibility::Public,
        &[],
        &[MlirType::Hloml(HlomlType::Val)],
    );
    let mut ctx = LowerCtx::with_ocmx(&typed, &ast, &ocmx_tbl);
    let dummy = fb.hloml().const_int(1);
    ctx.val_env.insert(String::from("ghost_cap"), dummy);
    let _ = lower_struct_items_into_slots(&mut ctx, &mut fb, &[s_open_std])?;
    let _ = lower_mod_expr(&mut ctx, &mut fb, m_ext)?;

    run_class_ast_and_error_edges(&typed, &ocmx_tbl, e_cap_ref, sp)
}

/// Builds a synthetic `method_ir` [`FunctionSpec`] exercising every branch of `remap_method_ir_self_slots`.
///
/// # Returns
/// Edge-case method [`FunctionSpec`].
pub(super) fn build_synthetic_edge_method_ir() -> FunctionSpec {
    let obj_ty = MlirType::Hloml(HlomlType::Object);
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let i_ty = MlirType::Hloml(HlomlType::Int);
    let self_v = SsaVal { id: 0, ty: obj_ty };
    let r_i64_0 = SsaVal {
        id: 1,
        ty: MlirType::Builtin(BuiltinScalarType::I64),
    };
    let c_int_0 = SsaVal { id: 2, ty: i_ty };
    let c_orphan = SsaVal { id: 3, ty: i_ty };
    let ret_v = SsaVal { id: 4, ty: val_ty };
    let r_no_attr = SsaVal {
        id: 5,
        ty: MlirType::Builtin(BuiltinScalarType::I64),
    };
    let mut edge_ir = FunctionBuilder::new(
        "Synthcls__m_edge",
        SymbolVisibility::Public,
        &[obj_ty],
        &[val_ty],
    )
    .finish();
    edge_ir.num_ssa_vals = 6;
    edge_ir.blocks = vec![BlockSpec {
        args: vec![self_v],
        ops: vec![
            OpKind::Generic {
                op_name: String::from("arith.constant"),
                operands: Vec::new(),
                results: Vec::new(),
                attrs: Vec::new(),
            },
            OpKind::Generic {
                op_name: String::from("arith.constant"),
                operands: Vec::new(),
                results: vec![r_no_attr],
                attrs: Vec::new(),
            },
            OpKind::Generic {
                op_name: String::from("arith.constant"),
                operands: Vec::new(),
                results: vec![r_i64_0],
                attrs: vec![(String::from("value"), MlirAttr::I64(0))],
            },
            OpKind::Generic {
                op_name: String::from("hloml.const_int"),
                operands: Vec::new(),
                results: Vec::new(),
                attrs: Vec::new(),
            },
            OpKind::Generic {
                op_name: String::from("hloml.const_int"),
                operands: vec![r_i64_0],
                results: Vec::new(),
                attrs: Vec::new(),
            },
            OpKind::Generic {
                op_name: String::from("hloml.const_int"),
                operands: vec![SsaVal { id: 99, ty: i_ty }],
                results: vec![c_orphan],
                attrs: Vec::new(),
            },
            OpKind::Generic {
                op_name: String::from("hloml.const_int"),
                operands: vec![r_i64_0],
                results: vec![c_int_0],
                attrs: Vec::new(),
            },
            OpKind::Generic {
                op_name: String::from("hloml.project_field"),
                operands: Vec::new(),
                results: Vec::new(),
                attrs: Vec::new(),
            },
            OpKind::Generic {
                op_name: String::from("hloml.project_field"),
                operands: vec![self_v, c_orphan],
                results: vec![ret_v],
                attrs: Vec::new(),
            },
            OpKind::Generic {
                op_name: String::from("hloml.project_field"),
                operands: vec![self_v, c_int_0],
                results: vec![ret_v],
                attrs: Vec::new(),
            },
            OpKind::FuncReturn {
                operands: vec![ret_v],
            },
        ],
    }];
    edge_ir
}

/// Builds a synthetic [`OcmxSummary`] for `"Synthcls"` with empty-block and edge-op `method_ir` specs.
///
/// # Returns
/// Synthetic [`OcmxSummary`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on domain validation failure.
pub(super) fn build_synthetic_class_ocmx_summary() -> OlangResult<OcmxSummary> {
    let empty_ir = FunctionSpec {
        blocks: Vec::new(),
        ..FunctionBuilder::new("Synthcls__m_empty", SymbolVisibility::Public, &[], &[]).finish()
    };
    let edge_ir = build_synthetic_edge_method_ir();
    let layout = OcmxClassLayout {
        runtime_param_count: 0,
        ivar_names: vec![String::from("sv")],
        hidden_capture_count: 1,
        prep_symbol: UncurriedSymbolName::new("Synthcls__cprep_s")?,
        init_symbol: None,
        methods: vec![
            OcmxClassMethod {
                method_name: NonEmptyText::new("m_empty")?,
                arity: ExactArity::new(1)?,
                method_symbol: UncurriedSymbolName::new("Synthcls__m_empty")?,
                method_ir: empty_ir,
            },
            OcmxClassMethod {
                method_name: NonEmptyText::new("m_edge")?,
                arity: ExactArity::new(1)?,
                method_symbol: UncurriedSymbolName::new("Synthcls__m_edge")?,
                method_ir: edge_ir,
            },
        ],
    };
    let sym = OcmxExportSymbol::new(
        NonEmptyText::new("scls")?,
        ExactArity::new(1)?,
        UncurriedSymbolName::new("Synthcls__scls")?,
    )
    .with_class_layout(Some(layout));
    Ok(OcmxSummary::from_exports(
        UpperIdent::new("Synthcls")?,
        TargetTriple::new("aarch64-apple-darwin")?,
        OptimizationLevel::O2,
        vec![sym],
    ))
}

/// Executes AST class registration across ghost prefixes, unknown inherits, synthetic slot shifts, and error paths.
///
/// # Arguments
/// * `typed` - Configured [`TypedModule`].
/// * `ocmx_tbl` - Imported `.ocmx` table containing `"Synthcls"` and `"Extlib"`.
/// * `e_cap_ref` - Expression referencing `"ghost_cap"`.
/// * `sp` - Scratch [`SourceSpan`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
pub(super) fn run_class_ast_and_error_edges(
    typed: &TypedModule,
    ocmx_tbl: &ImportedOcmxTable,
    e_cap_ref: ExprId,
    sp: SourceSpan,
) -> OlangResult<()> {
    let mut ast = AstArena::new();
    let e_cap = ast.alloc(
        Expr::Ident(QualIdent {
            module_path: None,
            name: ValueName::Ident(LowerIdent::new("ghost_cap")?),
        }),
        sp,
    );
    let _ = e_cap_ref;
    let ce_ext = ast.alloc(
        ClassExpr::Extension {
            name: AttrName::new("ce")?,
            payload: AttrPayload::Empty,
        },
        sp,
    );
    let ce_unk1 = ast.alloc(
        ClassExpr::Path {
            args: Vec::new(),
            path: QualIdent {
                module_path: Some(ModPath::Ident(UpperIdent::new("UnkExt")?)),
                name: LowerIdent::new("c")?,
            },
        },
        sp,
    );
    let ce_unk2 = ast.alloc(
        ClassExpr::Path {
            args: Vec::new(),
            path: QualIdent {
                module_path: Some(ModPath::Dot(
                    Box::new(ModPath::Ident(UpperIdent::new("UnkExt")?)),
                    UpperIdent::new("Sub")?,
                )),
                name: LowerIdent::new("c")?,
            },
        },
        sp,
    );
    let ce_zero = ast.alloc(
        ClassExpr::Path {
            args: Vec::new(),
            path: QualIdent {
                module_path: Some(ModPath::Ident(UpperIdent::new("Extlib")?)),
                name: LowerIdent::new("zero_parent")?,
            },
        },
        sp,
    );
    let ce_synth = ast.alloc(
        ClassExpr::Path {
            args: Vec::new(),
            path: QualIdent {
                module_path: Some(ModPath::Ident(UpperIdent::new("Synthcls")?)),
                name: LowerIdent::new("scls")?,
            },
        },
        sp,
    );
    let ce_two = ast.alloc(
        ClassExpr::Path {
            args: Vec::new(),
            path: QualIdent {
                module_path: Some(ModPath::Ident(UpperIdent::new("Extlib")?)),
                name: LowerIdent::new("two_arg_parent")?,
            },
        },
        sp,
    );
    let ce_body = build_combined_edge_class_body(
        &mut ast,
        sp,
        e_cap,
        (ce_ext, ce_unk1, ce_unk2, ce_zero, ce_synth),
    )?;
    let imm_unapplied = ast.alloc(
        Expr::ImmediateObject(ObjectBody {
            self_pat: None,
            fields: vec![
                ClassField::Inherit {
                    override_flag: OverrideFlag::Fresh,
                    class_expr: ce_synth,
                    alias: None,
                },
                ClassField::Inherit {
                    override_flag: OverrideFlag::Fresh,
                    class_expr: ce_two,
                    alias: None,
                },
            ],
        }),
        sp,
    );
    verify_class_decls_and_errors(
        typed,
        ocmx_tbl,
        &mut ast,
        sp,
        (ce_body, ce_two, imm_unapplied),
    )
}

/// Builds a `ClassExpr::Structure` combining unknown inherits, synthetic `.ocmx` parent at `delta > 0`, and attributed method.
///
/// # Arguments
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
/// * `e_cap` - Captured variable [`ExprId`].
/// * `parents` - Tuple `(ce_ext, ce_unk1, ce_unk2, ce_zero, ce_synth)`.
///
/// # Returns
/// Constructed [`ClassExprId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on identifier validation failure.
pub(super) fn build_combined_edge_class_body(
    ast: &mut AstArena,
    sp: SourceSpan,
    e_cap: ExprId,
    parents: (
        ClassExprId,
        ClassExprId,
        ClassExprId,
        ClassExprId,
        ClassExprId,
    ),
) -> OlangResult<ClassExprId> {
    let (ce_ext, ce_unk1, ce_unk2, ce_zero, ce_synth) = parents;
    let ce_unk3 = ast.alloc(
        ClassExpr::Path {
            args: Vec::new(),
            path: QualIdent {
                module_path: Some(ModPath::Dot(
                    Box::new(ModPath::Ident(UpperIdent::new("Extlib")?)),
                    UpperIdent::new("MissingSub")?,
                )),
                name: LowerIdent::new("c")?,
            },
        },
        sp,
    );
    Ok(ast.alloc(
        ClassExpr::Structure(ObjectBody {
            self_pat: None,
            fields: vec![
                ClassField::Inherit {
                    override_flag: OverrideFlag::Fresh,
                    class_expr: ce_ext,
                    alias: None,
                },
                ClassField::Inherit {
                    override_flag: OverrideFlag::Fresh,
                    class_expr: ce_unk1,
                    alias: None,
                },
                ClassField::Inherit {
                    override_flag: OverrideFlag::Fresh,
                    class_expr: ce_unk2,
                    alias: None,
                },
                ClassField::Inherit {
                    override_flag: OverrideFlag::Fresh,
                    class_expr: ce_unk3,
                    alias: None,
                },
                ClassField::Inherit {
                    override_flag: OverrideFlag::Fresh,
                    class_expr: ce_zero,
                    alias: None,
                },
                ClassField::Inherit {
                    override_flag: OverrideFlag::Fresh,
                    class_expr: ce_synth,
                    alias: None,
                },
                ClassField::Attributed {
                    field: Box::new(ClassField::Method {
                        override_flag: OverrideFlag::Fresh,
                        private_flag: PrivateFlag::Public,
                        virtual_flag: VirtualFlag::Concrete,
                        name: LowerIdent::new("m_cap")?,
                        params: Vec::new(),
                        ty: None,
                        body: Some(e_cap),
                    }),
                    attrs: Vec::new(),
                },
            ],
        }),
        sp,
    ))
}

/// Lowers `ce_body`, `imm_unapplied`, and error-propagating class declarations.
///
/// # Arguments
/// * `typed` - Configured [`TypedModule`].
/// * `ocmx_tbl` - Imported `.ocmx` table.
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
/// * `targets` - Tuple `(ce_body, ce_two, imm_unapplied)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
pub(super) fn verify_class_decls_and_errors(
    typed: &TypedModule,
    ocmx_tbl: &ImportedOcmxTable,
    ast: &mut AstArena,
    sp: SourceSpan,
    targets: (ClassExprId, ClassExprId, ExprId),
) -> OlangResult<()> {
    let (ce_body, ce_two, imm_unapplied) = targets;
    let fatal_e = mk_fatal_w71_expr(ast, sp)?;
    let ce_bad_ext_arg = ast.alloc(
        ClassExpr::Apply {
            class_expr: ce_two,
            args: vec![CallArg {
                label: ParamLabel::Nolabel,
                expr: fatal_e,
            }],
        },
        sp,
    );
    let ce_bad_cprep = ast.alloc(
        ClassExpr::Structure(ObjectBody {
            self_pat: None,
            fields: vec![ClassField::Inherit {
                override_flag: OverrideFlag::Fresh,
                class_expr: ce_bad_ext_arg,
                alias: None,
            }],
        }),
        sp,
    );
    let ce_bad_init = ast.alloc(
        ClassExpr::Structure(ObjectBody {
            self_pat: None,
            fields: vec![ClassField::Initializer(fatal_e)],
        }),
        sp,
    );
    let ce_bad_meth = ast.alloc(
        ClassExpr::Structure(ObjectBody {
            self_pat: None,
            fields: vec![ClassField::Method {
                override_flag: OverrideFlag::Fresh,
                private_flag: PrivateFlag::Public,
                virtual_flag: VirtualFlag::Concrete,
                name: LowerIdent::new("bad_m")?,
                params: Vec::new(),
                ty: None,
                body: Some(fatal_e),
            }],
        }),
        sp,
    );
    let imm_bad_init = ast.alloc(
        Expr::ImmediateObject(ObjectBody {
            self_pat: None,
            fields: vec![ClassField::Initializer(fatal_e)],
        }),
        sp,
    );

    let mut fb = FunctionBuilder::new(
        "cls_edges_fn",
        SymbolVisibility::Public,
        &[],
        &[MlirType::Hloml(HlomlType::Val)],
    );
    let mut ctx = LowerCtx::with_ocmx(typed, ast, ocmx_tbl);
    let dummy = fb.hloml().const_int(7);
    ctx.val_env.insert(String::from("ghost_cap"), dummy);
    ctx.active_mod_prefix = vec![String::from("GhostPrefix")];

    let ok_decl = ClassDecl {
        virtual_flag: VirtualFlag::Concrete,
        params: Vec::new(),
        name: LowerIdent::new("edge_cls")?,
        term_params: Vec::new(),
        sig_ty: None,
        body: ce_body,
        attrs: Vec::new(),
        span: sp,
    };
    let _ = register_class_decl_meta(&mut ctx, &mut fb, &ok_decl)?;
    ctx.active_mod_prefix = vec![String::from("FunctorPrefix"), String::from("Inner")];
    let _ = register_class_decl_meta(&mut ctx, &mut fb, &ok_decl)?;
    ctx.active_mod_prefix.clear();
    let _ = lower_expr(&mut ctx, &mut fb, imm_unapplied)?;
    check(
        lower_expr(&mut ctx, &mut fb, imm_bad_init).is_err(),
        "lower_immediate_object propagates initializer Err",
    )?;

    for bad_body in [ce_bad_cprep, ce_bad_init, ce_bad_meth] {
        let mut bad_decl = ok_decl.clone();
        bad_decl.body = bad_body;
        check(
            register_class_decl_meta(&mut ctx, &mut fb, &bad_decl).is_err(),
            "class cprep/init/method fatal lowering ExprId propagates Err",
        )?;
    }
    Ok(())
}
