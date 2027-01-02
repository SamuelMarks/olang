// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Maranget pattern-matrix edge shapes, single-pattern compilers, and optional-erasure coverage.

use super::full_branch_unboxed_and_intrinsics::{check, mk_ctor_info};
use super::full_branch_worker_rewrites::v_ty_ssa;
use olang_codegen::CrossModuleInlineMode;
use olang_codegen::ImportedOcmxTable;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_lower_hloml::CtorDesc;
use olang_lower_hloml::CtorFlavor;
use olang_lower_hloml::FieldDesc;
use olang_lower_hloml::LowerCtx;
use olang_lower_hloml::closure_lower::collect_free_vars_expr;
use olang_lower_hloml::lower_implementation_to_hloml;
use olang_lower_hloml::lower_typed_module_with_ocmx;
use olang_lower_hloml::module_object_lower::lower_struct_items_into_slots;
use olang_lower_hloml::pattern_compile::PatBindings;
use olang_lower_hloml::pattern_compile::ScrutineeSpec;
use olang_lower_hloml::pattern_compile::compile_single_pattern;
use olang_lower_hloml::pattern_compile::compile_value_arms;
use olang_lower_hloml::pattern_compile::lower_match_expr;
use olang_lower_hloml::pattern_compile::lower_try_expr;
use olang_mlir::MeliorBackend;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::SymbolVisibility;
use olang_ports::fs::FsPort;
use olang_ports::fs::InMemoryFs;
use olang_sema::SemaConfig;
use olang_sema::TypedModule;
use olang_sema::check_implementation;
use olang_sema::emit_verified_cmi;
use olang_sema::types::AtomicFieldFlag;
use olang_sema::types::CtorPayload;
use olang_sema::types::PrimTy;
use olang_sema::types::SemTypeKind;
use olang_sema::types::Ty;
use olang_sema::types::TypeDeclInfo;
use olang_sema::types::TypeId;
use olang_sema::types::UnboxedFlag;
use olang_syntax::ast::ArrayKind;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::AttrPayload;
use olang_syntax::ast::AttrStyle;
use olang_syntax::ast::Attribute;
use olang_syntax::ast::BoolLit;
use olang_syntax::ast::ClosedFlag;
use olang_syntax::ast::Constant;
use olang_syntax::ast::ConstructorHead;
use olang_syntax::ast::Expr;
use olang_syntax::ast::MatchArm;
use olang_syntax::ast::MatchRhs;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::OverrideFlag;
use olang_syntax::ast::Pattern;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::QualIdent;
use olang_syntax::ast::RecordPatField;
use olang_syntax::ast::ValueName;
use olang_syntax::lexer::IntSuffix;
use olang_types::compiler::AttrName;
use olang_types::compiler::ExprId;
use olang_types::compiler::LabelIdent;
use olang_types::compiler::LowerIdent;
use olang_types::compiler::PatId;
use olang_types::compiler::PolyVarName;
use olang_types::compiler::TypeLevel;
use olang_types::compiler::UpperIdent;
use olang_types::span::ByteOffset;
use olang_types::span::SourceSpan;
use std::collections::BTreeSet;
use std::path::Path;

/// Exercises remaining AST-only Maranget matrix paths, `compile_single_pattern` helpers, and error propagation.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
pub(super) fn exercise_maranget_and_single_pattern_ast_edges() -> OlangResult<()> {
    let mut typed = check_implementation(
        Path::new("pat_ast.ml"),
        "let seed = 1\n",
        &SemaConfig::default(),
        None,
    )?;
    let (_, var_ty) = typed.arena.fresh_var(TypeLevel::ROOT);
    let i_ty = typed.arena.alloc(Ty::Prim(PrimTy::Int));
    let st_unb = typed.arena.fresh_stamp();
    typed.arena.register_type_decl(TypeDeclInfo {
        stamp: st_unb,
        display_name: String::from("unb_v"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Variant(vec![
            mk_ctor_info("UA", st_unb, CtorPayload::Nullary, 0),
            mk_ctor_info("UB", st_unb, CtorPayload::Nullary, 1),
        ]),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Unboxed,
        local_scope_depth: None,
    });
    let ty_unb = typed.arena.alloc(Ty::Constr {
        stamp: st_unb,
        display_name: String::from("unb_v"),
        args: Vec::new(),
    });
    let st_emp = typed.arena.fresh_stamp();
    typed.arena.register_type_decl(TypeDeclInfo {
        stamp: st_emp,
        display_name: String::from("emp_v"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Variant(Vec::new()),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let ty_emp = typed.arena.alloc(Ty::Constr {
        stamp: st_emp,
        display_name: String::from("emp_v"),
        args: Vec::new(),
    });

    run_maranget_ast_matrices(&typed, (var_ty, i_ty, ty_unb, ty_emp))?;
    run_extra_maranget_alias_and_record_edges(&mut typed)?;
    run_single_pattern_and_match_errors(&typed)
}

/// Covers `SemTypeKind::Alias` constructor resolution (`lib.rs:710`), `SemTypeKind::Abstract`
/// `closed_adt_counts` (`pattern_compile.rs:790`), `Constant::Unit` (`1127`), unprojected punned
/// record fields (`1776`), and guarded 0-payload polymorphic variants (`2656, 2677`).
///
/// # Arguments
/// * `typed` - Mutable [`TypedModule`] arena carrier.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn run_extra_maranget_alias_and_record_edges(
    typed: &mut TypedModule,
) -> OlangResult<()> {
    let st_abs = typed.arena.fresh_stamp();
    typed.arena.register_type_decl(TypeDeclInfo {
        stamp: st_abs,
        display_name: String::from("abs_t"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let ty_abs = typed.arena.alloc(Ty::Constr {
        stamp: st_abs,
        display_name: String::from("abs_t"),
        args: Vec::new(),
    });
    let st_real = typed.arena.fresh_stamp();
    typed.arena.register_type_decl(TypeDeclInfo {
        stamp: st_real,
        display_name: String::from("real_v"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Variant(vec![mk_ctor_info(
            "AliasedC",
            st_real,
            CtorPayload::Nullary,
            0,
        )]),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let ty_real = typed.arena.alloc(Ty::Constr {
        stamp: st_real,
        display_name: String::from("real_v"),
        args: Vec::new(),
    });
    let st_alias = typed.arena.fresh_stamp();
    typed.arena.register_type_decl(TypeDeclInfo {
        stamp: st_alias,
        display_name: String::from("alias_v"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Alias(ty_real),
        private_flag: PrivateFlag::Private,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let ty_alias = typed.arena.alloc(Ty::Constr {
        stamp: st_alias,
        display_name: String::from("alias_v"),
        args: Vec::new(),
    });
    execute_extra_maranget_cases(typed, ty_abs, ty_alias)
}

/// Allocates the `(known_rf, unproj_pun)` record patterns used by [`execute_extra_maranget_cases`].
///
/// # Arguments
/// * `ast` - Mutable [`AstArena`].
/// * `p_any` - Wildcard [`PatId`].
/// * `sp` - Dummy [`SourceSpan`].
///
/// # Returns
/// Pair `(p_rec_known, p_rec_unproj)` of record [`PatId`]s.
///
/// # Errors
/// Returns [`OlangError`] if identifier construction fails.
pub(super) fn alloc_extra_maranget_record_pats(
    ast: &mut AstArena,
    p_any: PatId,
    sp: SourceSpan,
) -> OlangResult<(PatId, PatId)> {
    let p_rec_known = ast.alloc(
        Pattern::Record {
            fields: vec![RecordPatField {
                field: QualIdent {
                    module_path: None,
                    name: LowerIdent::new("known_rf")?,
                },
                pat: Some(p_any),
            }],
            closed: ClosedFlag::Open,
        },
        sp,
    );
    let p_rec_unproj = ast.alloc(
        Pattern::Record {
            fields: vec![RecordPatField {
                field: QualIdent {
                    module_path: None,
                    name: LowerIdent::new("unproj_pun")?,
                },
                pat: None,
            }],
            closed: ClosedFlag::Open,
        },
        sp,
    );
    Ok((p_rec_known, p_rec_unproj))
}

/// Executes AST matrices for `ty_abs`, `ty_alias`, `Constant::Unit`, punned missing fields, and 0-payload `PolyVar`.
///
/// # Arguments
/// * `typed` - Configured [`TypedModule`].
/// * `ty_abs` - Abstract [`TypeId`].
/// * `ty_alias` - Alias [`TypeId`] pointing to `AliasedC`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn execute_extra_maranget_cases(
    typed: &TypedModule,
    ty_abs: TypeId,
    ty_alias: TypeId,
) -> OlangResult<()> {
    let mut ast = AstArena::new();
    let sp = SourceSpan::from_ordered(ByteOffset::new(0), 1);
    let e0 = ast.alloc(
        Expr::Constant(Constant::Int(String::from("0"), IntSuffix::Int63)),
        sp,
    );
    let e_true = ast.alloc(Expr::Constant(Constant::Bool(BoolLit::True)), sp);
    let p_any = ast.alloc(Pattern::Any, sp);
    let p_unit_c = ast.alloc(Pattern::Constant(Constant::Unit), sp);
    let p_flt = ast.alloc(Pattern::Constant(Constant::Float(String::from("2.0"))), sp);
    let p_char_a = ast.alloc(Pattern::Constant(Constant::Char(b'a')), sp);
    let p_int_1 = ast.alloc(
        Pattern::Constant(Constant::Int(String::from("1"), IntSuffix::Int63)),
        sp,
    );
    let p_alias_c = ast.alloc(
        Pattern::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("AliasedC")?,
            }),
            type_vars: Vec::new(),
            arg: None,
        },
        sp,
    );
    let p_pv0 = ast.alloc(
        Pattern::PolyVariant {
            tag: PolyVarName::new("ZeroPv")?,
            arg: None,
        },
        sp,
    );
    let (p_rec_known, p_rec_unproj) = alloc_extra_maranget_record_pats(&mut ast, p_any, sp)?;
    let v_ty = MlirType::Hloml(HlomlType::Val);
    let mut fb = FunctionBuilder::new("m_extra", SymbolVisibility::Public, &[v_ty], &[v_ty]);
    let sv = fb.entry_args().first().copied().unwrap_or(v_ty_ssa(0));
    let mut ctx = LowerCtx::new(typed, &ast);
    ctx.fields.insert(
        String::from("known_rf"),
        FieldDesc {
            slot_index: 0,
            atomic: AtomicFieldFlag::Standard,
            unboxed: UnboxedFlag::Boxed,
            has_mutable_field: false,
            is_flat_float: false,
            all_fields: vec![String::from("known_rf")],
        },
    );
    let mk = |pat: PatId, guard: Option<ExprId>| MatchArm {
        pat,
        guard,
        rhs: MatchRhs::Expr(e0),
        span: sp,
    };
    for (sty, arms) in [
        (Some(ty_abs), vec![mk(p_alias_c, None), mk(p_any, None)]),
        (Some(ty_alias), vec![mk(p_alias_c, None), mk(p_any, None)]),
        (None, vec![mk(p_unit_c, None)]),
        (
            None,
            vec![mk(p_rec_known, Some(e_true)), mk(p_rec_unproj, None)],
        ),
        (
            None,
            vec![mk(p_pv0, Some(e_true)), mk(p_flt, None), mk(p_any, None)],
        ),
        (
            None,
            vec![
                mk(p_char_a, Some(e_true)),
                mk(p_int_1, None),
                mk(p_any, None),
            ],
        ),
        (
            None,
            vec![
                mk(p_int_1, Some(e_true)),
                mk(p_char_a, None),
                mk(p_any, None),
            ],
        ),
    ] {
        let _ = compile_value_arms(
            &mut ctx,
            &mut fb,
            ScrutineeSpec {
                val: sv,
                sem_ty: sty,
            },
            &arms,
            v_ty,
            sp,
        )?;
    }
    Ok(())
}

/// Runs `compile_value_arms` across mixed/untyped AST pattern matrices.
///
/// # Arguments
/// * `typed` - Configured [`TypedModule`].
/// * `sem_tys` - Tuple `(var_ty, i_ty, ty_unb, ty_emp)`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
pub(super) fn run_maranget_ast_matrices(
    typed: &TypedModule,
    sem_tys: (TypeId, TypeId, TypeId, TypeId),
) -> OlangResult<()> {
    let mut ast = AstArena::new();
    let sp = SourceSpan::from_ordered(ByteOffset::new(0), 1);
    let e0 = ast.alloc(
        Expr::Constant(Constant::Int(String::from("0"), IntSuffix::Int63)),
        sp,
    );
    let p_any = ast.alloc(Pattern::Any, sp);
    let p_none = ast.alloc(
        Pattern::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("None")?,
            }),
            type_vars: Vec::new(),
            arg: None,
        },
        sp,
    );
    let p_lbl_pair = ast.alloc(
        Pattern::Tuple {
            items: vec![(Some(LabelIdent::new("lx")?), p_any), (None, p_any)],
            closed: ClosedFlag::Closed,
        },
        sp,
    );
    let p_char = ast.alloc(Pattern::Constant(Constant::Char(b'a')), sp);
    let p_int = ast.alloc(
        Pattern::Constant(Constant::Int(String::from("1"), IntSuffix::Int63)),
        sp,
    );
    let p_flt = ast.alloc(Pattern::Constant(Constant::Float(String::from("1.0"))), sp);
    let p_pv = ast.alloc(
        Pattern::PolyVariant {
            tag: PolyVarName::new("TagP")?,
            arg: Some(p_any),
        },
        sp,
    );
    let (edge_row, p_asym_or) = alloc_maranget_edge_patterns(&mut ast, sp, p_lbl_pair, p_none)?;

    let mut matrix_batches = vec![
        vec![p_none, p_flt],
        vec![p_char, p_int, p_flt],
        vec![p_int, p_char, p_flt],
        vec![p_pv, p_flt, p_any],
        vec![p_lbl_pair, p_any],
        vec![p_asym_or],
    ];
    for single_edge in edge_row {
        matrix_batches.push(vec![single_edge]);
    }
    execute_maranget_matrix_batches(typed, &ast, sp, e0, sem_tys, &matrix_batches)
}

/// Allocates constructor/record/dispatch/interval/asymmetric-`Or` patterns for `run_maranget_ast_matrices`.
///
/// # Arguments
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
/// * `p_lbl_pair` - Labeled pair [`PatId`].
/// * `p_none` - `None` [`PatId`].
///
/// # Returns
/// Pair `(edge_row_patterns, asymmetric_or_pat_id)`.
///
/// # Errors
/// Returns [`OlangError`] on identifier validation failure.
pub(super) fn alloc_maranget_edge_patterns(
    ast: &mut AstArena,
    sp: SourceSpan,
    p_lbl_pair: PatId,
    p_none: PatId,
) -> OlangResult<(Vec<PatId>, PatId)> {
    let p_unb_unit = ast.alloc(
        Pattern::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("UnbUnit")?,
            }),
            type_vars: Vec::new(),
            arg: None,
        },
        sp,
    );
    let p_dyn_e = ast.alloc(
        Pattern::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("DynE")?,
            }),
            type_vars: Vec::new(),
            arg: None,
        },
        sp,
    );
    let p_multi_lbl_ctor = ast.alloc(
        Pattern::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("PairC")?,
            }),
            type_vars: Vec::new(),
            arg: Some(p_lbl_pair),
        },
        sp,
    );
    let p_emp_rec = ast.alloc(
        Pattern::Record {
            fields: Vec::new(),
            closed: ClosedFlag::Open,
        },
        sp,
    );
    let p_unk_disp = ast.alloc(
        Pattern::TypeDispatch(QualIdent {
            module_path: None,
            name: LowerIdent::new("unk_pv")?,
        }),
        sp,
    );
    let p_unit_intv = ast.alloc(
        Pattern::Interval {
            lo: Constant::Unit,
            hi: Constant::Unit,
        },
        sp,
    );
    let p_x = ast.alloc(Pattern::Var(ValueName::Ident(LowerIdent::new("x")?)), sp);
    let p_mod = ast.alloc(
        Pattern::UnpackModule {
            name: Some(UpperIdent::new("M")?),
            sig_ty: None,
        },
        sp,
    );
    let tup_xm = ast.alloc(
        Pattern::Tuple {
            items: vec![(None, p_x), (None, p_mod)],
            closed: ClosedFlag::Closed,
        },
        sp,
    );
    let p_some_xm = ast.alloc(
        Pattern::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("PairC")?,
            }),
            type_vars: Vec::new(),
            arg: Some(tup_xm),
        },
        sp,
    );
    let p_asym_or = ast.alloc(
        Pattern::Or {
            left: p_some_xm,
            right: p_none,
        },
        sp,
    );
    Ok((
        vec![
            p_unb_unit,
            p_dyn_e,
            p_multi_lbl_ctor,
            p_emp_rec,
            p_unk_disp,
            p_unit_intv,
        ],
        p_asym_or,
    ))
}

/// Compiles batches of AST pattern matrices against `sem_tys` in `compile_value_arms`.
///
/// # Arguments
/// * `typed` - Configured [`TypedModule`].
/// * `ast` - Constructed [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
/// * `e0` - Arm RHS [`ExprId`].
/// * `sem_tys` - Tuple `(var_ty, i_ty, ty_unb, ty_emp)`.
/// * `batches` - Pattern rows per matrix test.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
pub(super) fn execute_maranget_matrix_batches(
    typed: &TypedModule,
    ast: &AstArena,
    sp: SourceSpan,
    e0: ExprId,
    sem_tys: (TypeId, TypeId, TypeId, TypeId),
    batches: &[Vec<PatId>],
) -> OlangResult<()> {
    let (var_ty, i_ty, ty_unb, ty_emp) = sem_tys;
    let v_ty = MlirType::Hloml(HlomlType::Val);
    let mut fb = FunctionBuilder::new("m_batches", SymbolVisibility::Public, &[v_ty], &[v_ty]);
    let scrut_v = fb.entry_args().first().copied().unwrap_or(v_ty_ssa(0));
    let mut ctx = LowerCtx::new(typed, ast);
    ctx.val_env.insert(String::from("$exn_stamp$DynE"), scrut_v);
    ctx.ctors.insert(
        String::from("UnbUnit"),
        CtorDesc {
            runtime_tag: 0,
            arity: 0,
            unboxed: UnboxedFlag::Unboxed,
            flavor: CtorFlavor::Adt,
            inline_fields: Vec::new(),
        },
    );
    ctx.ctors.insert(
        String::from("PairC"),
        CtorDesc {
            runtime_tag: 0,
            arity: 2,
            unboxed: UnboxedFlag::Boxed,
            flavor: CtorFlavor::Adt,
            inline_fields: Vec::new(),
        },
    );

    for (idx, pats) in batches.iter().enumerate() {
        let arms: Vec<MatchArm> = pats
            .iter()
            .map(|&pat| MatchArm {
                pat,
                guard: None,
                rhs: MatchRhs::Expr(e0),
                span: sp,
            })
            .collect();
        let chosen_sem = match idx {
            0 => Some(var_ty),
            4 => Some(i_ty),
            _ => None,
        };
        let _ = compile_value_arms(
            &mut ctx,
            &mut fb,
            ScrutineeSpec {
                val: scrut_v,
                sem_ty: chosen_sem,
            },
            &arms,
            v_ty,
            sp,
        )?;
    }
    if let Some(adt_arms) = batches.first() {
        let arms: Vec<MatchArm> = adt_arms
            .iter()
            .map(|&pat| MatchArm {
                pat,
                guard: None,
                rhs: MatchRhs::Expr(e0),
                span: sp,
            })
            .collect();
        for sty in [ty_unb, ty_emp] {
            let _ = compile_value_arms(
                &mut ctx,
                &mut fb,
                ScrutineeSpec {
                    val: scrut_v,
                    sem_ty: Some(sty),
                },
                &arms,
                v_ty,
                sp,
            )?;
        }
    }
    Ok(())
}

/// Covers all remaining `compile_single_pattern` sub-helpers (`compile_poly_var_pattern`,
/// `emit_imm_ctor_tag_check`, `Nil`/`Cons`, `TypeDispatch`, flat-float `compile_record_pattern`,
/// `compile_shared_or_pattern` with bound vars) and pattern/match `Err` propagation.
///
/// # Arguments
/// * `typed` - Seed [`TypedModule`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
pub(super) fn run_single_pattern_and_match_errors(typed: &TypedModule) -> OlangResult<()> {
    let mut ast = AstArena::new();
    let sp = SourceSpan::from_ordered(ByteOffset::new(0), 1);
    let ok_pats = build_single_pattern_ok_cases(&mut ast, sp)?;
    let bad_pats = build_single_pattern_err_cases(&mut ast, sp)?;
    let ok_e = ast.alloc(Expr::Constant(Constant::Unit), sp);
    let bad_e = ExprId::new(444_444);
    let bad_p = PatId::new(444_444);
    let p_any = ast.alloc(Pattern::Any, sp);
    let p_exn_ok = ast.alloc(Pattern::Exception(p_any), sp);
    let p_exn_bad = ast.alloc(Pattern::Exception(bad_p), sp);
    let p_eff_bad1 = ast.alloc(
        Pattern::Effect {
            eff_pat: bad_p,
            cont_pat: p_any,
        },
        sp,
    );
    let p_eff_bad2 = ast.alloc(
        Pattern::Effect {
            eff_pat: p_any,
            cont_pat: bad_p,
        },
        sp,
    );

    let v_ty = MlirType::Hloml(HlomlType::Val);
    let mut fb = FunctionBuilder::new("single_p_fn", SymbolVisibility::Public, &[v_ty], &[v_ty]);
    let scrut_v = fb.entry_args().first().copied().unwrap_or(v_ty_ssa(0));
    let (fail_blk, _) = fb.create_block(&[]);
    let mut ctx = LowerCtx::new(typed, &ast);
    register_single_pattern_descriptors(&mut ctx);

    for pid in ok_pats {
        let mut pb = PatBindings::default();
        compile_single_pattern(
            &mut ctx,
            &mut fb,
            pid,
            ScrutineeSpec {
                val: scrut_v,
                sem_ty: None,
            },
            fail_blk,
            &mut pb,
        )?;
    }
    for bad_pid in bad_pats {
        let mut pb = PatBindings::default();
        check(
            compile_single_pattern(
                &mut ctx,
                &mut fb,
                bad_pid,
                ScrutineeSpec {
                    val: scrut_v,
                    sem_ty: None,
                },
                fail_blk,
                &mut pb,
            )
            .is_err(),
            "compile_single_pattern invalid sub-pattern propagates Err",
        )?;
    }

    verify_match_error_arms(
        &mut ctx,
        &mut fb,
        sp,
        (ok_e, bad_e),
        (p_any, bad_p, p_exn_ok, p_exn_bad, p_eff_bad1, p_eff_bad2),
    )
}

/// Allocates valid [`PatId`]s covering every sub-helper of `compile_single_pattern`.
///
/// # Arguments
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
///
/// # Returns
/// Vector of valid [`PatId`]s.
///
/// # Errors
/// Returns [`OlangError`] on identifier validation failure.
pub(super) fn build_single_pattern_ok_cases(
    ast: &mut AstArena,
    sp: SourceSpan,
) -> OlangResult<Vec<PatId>> {
    let p_x = ast.alloc(Pattern::Var(ValueName::Ident(LowerIdent::new("x")?)), sp);
    let p_c = ast.alloc(
        Pattern::Constant(Constant::Int(String::from("7"), IntSuffix::Int63)),
        sp,
    );
    let p_pv0 = ast.alloc(
        Pattern::PolyVariant {
            tag: PolyVarName::new("Alpha")?,
            arg: None,
        },
        sp,
    );
    let p_pv1 = ast.alloc(
        Pattern::PolyVariant {
            tag: PolyVarName::new("Beta")?,
            arg: Some(p_x),
        },
        sp,
    );
    let p_lz = ast.alloc(Pattern::Lazy(p_x), sp);
    let p_ch_intv = ast.alloc(
        Pattern::Interval {
            lo: Constant::Char(b'a'),
            hi: Constant::Char(b'z'),
        },
        sp,
    );
    let p_nil = ast.alloc(
        Pattern::Construct {
            ctor: ConstructorHead::Nil,
            type_vars: Vec::new(),
            arg: None,
        },
        sp,
    );
    let p_cons = ast.alloc(
        Pattern::Construct {
            ctor: ConstructorHead::Cons(p_x, p_nil),
            type_vars: Vec::new(),
            arg: None,
        },
        sp,
    );
    let mut out = vec![p_c, p_pv0, p_pv1, p_lz, p_ch_intv, p_nil, p_cons];
    out.extend(build_single_pattern_adt_and_rec_ok(ast, sp, p_x)?);
    Ok(out)
}

/// Allocates named ADT, inline-record, `#known_pv`, flat-float record, and `Or` [`PatId`]s for `compile_single_pattern`.
///
/// # Arguments
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
/// * `p_x` - Variable `x` [`PatId`].
///
/// # Returns
/// Vector of valid [`PatId`]s.
///
/// # Errors
/// Returns [`OlangError`] on identifier validation failure.
pub(super) fn build_single_pattern_adt_and_rec_ok(
    ast: &mut AstArena,
    sp: SourceSpan,
    p_x: PatId,
) -> OlangResult<Vec<PatId>> {
    let p_y = ast.alloc(Pattern::Var(ValueName::Ident(LowerIdent::new("y")?)), sp);
    let p_none = ast.alloc(
        Pattern::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("None")?,
            }),
            type_vars: Vec::new(),
            arg: None,
        },
        sp,
    );
    let p_some_x = ast.alloc(
        Pattern::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("Some")?,
            }),
            type_vars: Vec::new(),
            arg: Some(p_x),
        },
        sp,
    );
    let inl_rec_pat = ast.alloc(
        Pattern::Record {
            fields: vec![
                RecordPatField {
                    field: QualIdent {
                        module_path: None,
                        name: LowerIdent::new("ia")?,
                    },
                    pat: Some(p_x),
                },
                RecordPatField {
                    field: QualIdent {
                        module_path: None,
                        name: LowerIdent::new("ib")?,
                    },
                    pat: None,
                },
            ],
            closed: ClosedFlag::Closed,
        },
        sp,
    );
    let p_inl = ast.alloc(
        Pattern::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("InlSingle")?,
            }),
            type_vars: Vec::new(),
            arg: Some(inl_rec_pat),
        },
        sp,
    );
    let pair_tup = ast.alloc(
        Pattern::Tuple {
            items: vec![(None, p_x), (None, p_y)],
            closed: ClosedFlag::Closed,
        },
        sp,
    );
    let p_pair_ctor = ast.alloc(
        Pattern::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("PairSingle")?,
            }),
            type_vars: Vec::new(),
            arg: Some(pair_tup),
        },
        sp,
    );
    let mut out = vec![p_none, p_inl, p_pair_ctor];
    out.extend(build_single_pattern_disp_rec_or_ok(
        ast, sp, p_x, p_some_x, p_none,
    )?);
    Ok(out)
}

/// Allocates `#known_pv`, flat-float record, and shared `Or` [`PatId`]s for `compile_single_pattern`.
///
/// # Arguments
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
/// * `p_x` - Variable `x` [`PatId`].
/// * `p_some_x` - `Some x` [`PatId`].
/// * `p_none` - `None` [`PatId`].
///
/// # Returns
/// Vector of valid [`PatId`]s.
///
/// # Errors
/// Returns [`OlangError`] on identifier validation failure.
pub(super) fn build_single_pattern_disp_rec_or_ok(
    ast: &mut AstArena,
    sp: SourceSpan,
    p_x: PatId,
    p_some_x: PatId,
    p_none: PatId,
) -> OlangResult<Vec<PatId>> {
    let p_disp = ast.alloc(
        Pattern::TypeDispatch(QualIdent {
            module_path: None,
            name: LowerIdent::new("known_pv")?,
        }),
        sp,
    );
    let p_flat_rec = ast.alloc(
        Pattern::Record {
            fields: vec![RecordPatField {
                field: QualIdent {
                    module_path: None,
                    name: LowerIdent::new("ff_x")?,
                },
                pat: Some(p_x),
            }],
            closed: ClosedFlag::Closed,
        },
        sp,
    );
    let p_or_vars = ast.alloc(
        Pattern::Or {
            left: p_some_x,
            right: p_none,
        },
        sp,
    );
    Ok(vec![p_disp, p_flat_rec, p_or_vars])
}

/// Allocates invalid-child [`PatId`]s exercising every `?` propagation site in `compile_single_pattern`.
///
/// # Arguments
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
///
/// # Returns
/// Vector of error-triggering [`PatId`]s.
///
/// # Errors
/// Returns [`OlangError`] on identifier validation failure.
pub(super) fn build_single_pattern_err_cases(
    ast: &mut AstArena,
    sp: SourceSpan,
) -> OlangResult<Vec<PatId>> {
    let bad_p = PatId::new(333_333);
    let p_any = ast.alloc(Pattern::Any, sp);
    let e_exn = ast.alloc(Pattern::Exception(bad_p), sp);
    let e_arr = ast.alloc(
        Pattern::Array {
            kind: ArrayKind::MutableOrInferred,
            elems: vec![bad_p],
        },
        sp,
    );
    let e_tup = ast.alloc(
        Pattern::Tuple {
            items: vec![(None, bad_p)],
            closed: ClosedFlag::Closed,
        },
        sp,
    );
    let e_rec = ast.alloc(
        Pattern::Record {
            fields: vec![RecordPatField {
                field: QualIdent {
                    module_path: None,
                    name: LowerIdent::new("ff_x")?,
                },
                pat: Some(bad_p),
            }],
            closed: ClosedFlag::Closed,
        },
        sp,
    );
    let e_pv = ast.alloc(
        Pattern::PolyVariant {
            tag: PolyVarName::new("Beta")?,
            arg: Some(bad_p),
        },
        sp,
    );
    let e_lz = ast.alloc(Pattern::Lazy(bad_p), sp);
    let mut out = vec![e_exn, e_arr, e_tup, e_rec, e_pv, e_lz];
    out.extend(build_single_ctor_err_cases(ast, sp, bad_p, p_any)?);
    Ok(out)
}

/// Allocates constructor invalid-child [`PatId`]s (`UnbWrap`, `InlSingle`, `PairSingle`, `Cons`).
///
/// # Arguments
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
/// * `bad_p` - Out-of-bounds [`PatId`].
/// * `p_any` - Wildcard [`PatId`].
///
/// # Returns
/// Vector of error-triggering constructor [`PatId`]s.
///
/// # Errors
/// Returns [`OlangError`] on identifier validation failure.
pub(super) fn build_single_ctor_err_cases(
    ast: &mut AstArena,
    sp: SourceSpan,
    bad_p: PatId,
    p_any: PatId,
) -> OlangResult<Vec<PatId>> {
    let e_unb = ast.alloc(
        Pattern::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("UnbWrap")?,
            }),
            type_vars: Vec::new(),
            arg: Some(bad_p),
        },
        sp,
    );
    let bad_inl_rec = ast.alloc(
        Pattern::Record {
            fields: vec![RecordPatField {
                field: QualIdent {
                    module_path: None,
                    name: LowerIdent::new("ia")?,
                },
                pat: Some(bad_p),
            }],
            closed: ClosedFlag::Closed,
        },
        sp,
    );
    let e_inl = ast.alloc(
        Pattern::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("InlSingle")?,
            }),
            type_vars: Vec::new(),
            arg: Some(bad_inl_rec),
        },
        sp,
    );
    let bad_pair_tup = ast.alloc(
        Pattern::Tuple {
            items: vec![(None, bad_p), (None, p_any)],
            closed: ClosedFlag::Closed,
        },
        sp,
    );
    let e_pair = ast.alloc(
        Pattern::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: None,
                name: UpperIdent::new("PairSingle")?,
            }),
            type_vars: Vec::new(),
            arg: Some(bad_pair_tup),
        },
        sp,
    );
    let e_cons = ast.alloc(
        Pattern::Construct {
            ctor: ConstructorHead::Cons(bad_p, p_any),
            type_vars: Vec::new(),
            arg: None,
        },
        sp,
    );
    Ok(vec![e_unb, e_inl, e_pair, e_cons])
}

/// Registers constructor, flat-float record field, and `#known_pv` descriptors on `ctx`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
pub(super) fn register_single_pattern_descriptors(ctx: &mut LowerCtx<'_>) {
    ctx.poly_type_tags.insert(
        String::from("known_pv"),
        vec![String::from("Alpha"), String::from("Beta")],
    );
    ctx.ctors.insert(
        String::from("InlSingle"),
        CtorDesc {
            runtime_tag: 0,
            arity: 2,
            unboxed: UnboxedFlag::Boxed,
            flavor: CtorFlavor::Adt,
            inline_fields: vec![String::from("ia"), String::from("ib")],
        },
    );
    ctx.ctors.insert(
        String::from("PairSingle"),
        CtorDesc {
            runtime_tag: 1,
            arity: 2,
            unboxed: UnboxedFlag::Boxed,
            flavor: CtorFlavor::Adt,
            inline_fields: Vec::new(),
        },
    );
    ctx.ctors.insert(
        String::from("UnbWrap"),
        CtorDesc {
            runtime_tag: 0,
            arity: 1,
            unboxed: UnboxedFlag::Unboxed,
            flavor: CtorFlavor::Adt,
            inline_fields: Vec::new(),
        },
    );
    ctx.fields.insert(
        String::from("ff_x"),
        FieldDesc {
            slot_index: 0,
            atomic: AtomicFieldFlag::Standard,
            unboxed: UnboxedFlag::Boxed,
            has_mutable_field: false,
            is_flat_float: true,
            all_fields: vec![String::from("ff_x")],
        },
    );
}

/// Verifies `lower_match_expr` error propagation across `exception`, `effect`, and invalid value arms.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `sp` - Scratch [`SourceSpan`].
/// * `exprs` - Pair `(ok_e, bad_e)`.
/// * `pats` - Tuple `(p_any, bad_p, p_exn_ok, p_exn_bad, p_eff_bad1, p_eff_bad2)`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
pub(super) fn verify_match_error_arms(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    sp: SourceSpan,
    exprs: (ExprId, ExprId),
    pats: (PatId, PatId, PatId, PatId, PatId, PatId),
) -> OlangResult<()> {
    let (ok_e, bad_e) = exprs;
    let (p_any, bad_p, p_exn_ok, p_exn_bad, p_eff_bad1, p_eff_bad2) = pats;
    let mk_arm = |pat: PatId, rhs: ExprId| MatchArm {
        pat,
        guard: None,
        rhs: MatchRhs::Expr(rhs),
        span: sp,
    };
    let u_ty = MlirType::Hloml(HlomlType::Unit);
    for arms in [
        vec![mk_arm(p_any, bad_e), mk_arm(p_exn_ok, ok_e)],
        vec![mk_arm(p_exn_bad, ok_e)],
        vec![mk_arm(p_eff_bad1, ok_e)],
        vec![mk_arm(p_eff_bad2, ok_e)],
    ] {
        check(
            lower_match_expr(ctx, fb, ok_e, &arms, u_ty, sp).is_err(),
            "lower_match_expr propagates arm pattern/RHS Err",
        )?;
    }
    for try_arms in [
        vec![mk_arm(bad_p, ok_e)],
        vec![mk_arm(p_any, bad_e)],
        vec![mk_arm(p_eff_bad1, ok_e)],
    ] {
        check(
            lower_try_expr(ctx, fb, ok_e, &try_arms, u_ty, sp).is_err(),
            "lower_try_expr propagates arm pattern/RHS Err",
        )?;
    }
    check(
        compile_value_arms(
            ctx,
            fb,
            ScrutineeSpec {
                val: v_ty_ssa(0),
                sem_ty: None,
            },
            &[mk_arm(bad_p, ok_e)],
            u_ty,
            sp,
        )
        .is_err(),
        "compile_value_arms propagates bad PatId Err",
    )
}

/// Verifies `hloml` lowering of higher-order optional-parameter erasure (`TypedModule::erased_optional_args`).
///
/// # Errors
/// Returns [`OlangError`] if semantic checking or `hloml` lowering fails.
#[test]
pub(super) fn lower_hloml_higher_order_optional_erasure_emits_none_application() -> OlangResult<()>
{
    let src = concat!(
        "type 'a shr = 'a -> int\n",
        "let f ?(k = 1) x = x + k\n",
        "let use_shr (h : int shr) = h 41\n",
        "module Sub = struct let nil_v = 10 end\n",
        "let use_open x = let open Sub in (fun y -> x + y + Sub.(nil_v)) nil_v\n",
        "let ans = use_shr f + use_open 1\n",
    );
    let mut backend = MeliorBackend::new();
    let (verified, _) = lower_implementation_to_hloml(
        Path::new("opt_erasure_hloml.ml"),
        src,
        &SemaConfig::default(),
        None,
        &mut backend,
    )?;
    check(
        verified.as_str().contains("hloml.apply")
            && !verified.as_str().contains("olang_global_nil_v"),
        "lower_implementation_to_hloml lowered higher-order optional erasure and local open capture cleanly",
    )?;

    let mut ast = AstArena::new();
    let sp = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    let e_zero = ast.alloc(
        Expr::Constant(Constant::Int(String::from("0"), IntSuffix::Int63)),
        sp,
    );
    let bad_open = ast.alloc(
        Expr::LetLocalItem {
            item: Box::new(olang_syntax::ast::LocalDeclItem::Open {
                override_flag: OverrideFlag::Fresh,
                expr: olang_types::compiler::ModExprId::new(999_999),
            }),
            body: e_zero,
        },
        sp,
    );
    check(
        collect_free_vars_expr(&ast, bad_open, &BTreeSet::new()).is_err(),
        "scan_local_item_free_vars propagates invalid ModExprId on LocalDeclItem::Open",
    )
}

/// Verifies every name, payload, arena, module-path, and identifier branch of [`olang_lower_hloml::attrs_have_inline_never`].
///
/// # Errors
/// Returns [`OlangError`] on identifier validation or assertion failure.
pub(super) fn verify_attrs_have_inline_never_cases() -> OlangResult<()> {
    let mut ast = AstArena::new();
    let sp = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    let e_num = ast.alloc(
        Expr::Constant(Constant::Int(String::from("1"), IntSuffix::Int63)),
        sp,
    );
    let e_qual = ast.alloc(
        Expr::Ident(QualIdent {
            module_path: Some(ModPath::Ident(UpperIdent::new("M")?)),
            name: ValueName::Ident(LowerIdent::new("never")?),
        }),
        sp,
    );
    let e_always = ast.alloc(
        Expr::Ident(QualIdent {
            module_path: None,
            name: ValueName::Ident(LowerIdent::new("always")?),
        }),
        sp,
    );
    let e_never = ast.alloc(
        Expr::Ident(QualIdent {
            module_path: None,
            name: ValueName::Ident(LowerIdent::new("never")?),
        }),
        sp,
    );
    let mk_attr = |name: &str, payload: AttrPayload| -> OlangResult<Attribute> {
        Ok(Attribute {
            style: AttrStyle::ItemAt,
            name: AttrName::new(name)?,
            payload,
            span: sp,
        })
    };
    let non_matching = vec![
        mk_attr("unboxed", AttrPayload::Empty)?,
        mk_attr("inline", AttrPayload::Empty)?,
        mk_attr("inline", AttrPayload::Expr(ExprId::new(999_999)))?,
        mk_attr("inline", AttrPayload::Expr(e_num))?,
        mk_attr("inline", AttrPayload::Expr(e_qual))?,
        mk_attr("inline", AttrPayload::Expr(e_always))?,
    ];
    let yes_inline = vec![mk_attr("inline", AttrPayload::Expr(e_never))?];
    let yes_ocaml_inline = vec![mk_attr("ocaml.inline", AttrPayload::Expr(e_never))?];
    check(
        !olang_lower_hloml::attrs_have_inline_never(&ast, &non_matching)
            && olang_lower_hloml::attrs_have_inline_never(&ast, &yes_inline)
            && olang_lower_hloml::attrs_have_inline_never(&ast, &yes_ocaml_inline),
        "attrs_have_inline_never evaluated every name, payload, arena, path, and value branch",
    )
}

/// Covers [`olang_lower_hloml::attrs_have_inline_never`], `let[@inline never]` / `let[@ocaml.inline never] rec`,
/// all first-class binary arithmetic operators, and nested functor `.mli` lookup inside a functor body.
///
/// # Errors
/// Returns [`OlangError`] on semantic checking or `hloml` lowering failure.
#[test]
pub(super) fn inline_never_first_class_arith_ops_and_nested_functor_mli_prefix_covered()
-> OlangResult<()> {
    verify_attrs_have_inline_never_cases()?;

    let vfs = InMemoryFs::new();
    let dir = Path::new("/nested_f");
    vfs.create_dir_all(dir)?;
    let intf_path = dir.join("nested_func_mli.mli");
    let impl_path = dir.join("nested_func_mli.ml");
    let intf_source = "module Outer (X : sig val k : int end) : sig val ans : int end\n";
    let impl_source = concat!(
        "let[@inline never] step_nonrec x = x + 1\n",
        "let[@ocaml.inline never] rec step_rec n = if n <= 0 then 0 else step_rec (n - 1)\n",
        "let apply_int f = f 12 3\n",
        "let apply_flt g = g 6.0 2.0\n",
        "let int_ops_sum =\n",
        "  apply_int ( + ) + apply_int ( - ) + apply_int ( * ) + apply_int ( / ) +\n",
        "  apply_int ( mod ) + apply_int ( land ) + apply_int ( lor ) + apply_int ( lxor ) +\n",
        "  apply_int ( lsl ) + apply_int ( lsr ) + apply_int ( asr )\n",
        "let flt_ops_sum =\n",
        "  apply_flt ( +. ) +. apply_flt ( -. ) +. apply_flt ( *. ) +. apply_flt ( /. )\n",
        "module Outer (X : sig val k : int end) = struct\n",
        "  module Inner (Y : sig val m : int end) = struct let v = X.k + Y.m end\n",
        "  module Inst = Inner(struct let m = int_ops_sum end)\n",
        "  let ans = step_nonrec (step_rec 2) + Inst.v + int_of_float flt_ops_sum\n",
        "end\n",
    );
    vfs.write_bytes(&intf_path, intf_source.as_bytes())?;
    vfs.write_bytes(&impl_path, impl_source.as_bytes())?;
    let cfg = SemaConfig {
        include_dirs: vec![dir.to_path_buf()],
        emit_ocmi_output: Some(dir.join("nested_func_mli.ocmi")),
        ..SemaConfig::default()
    };
    let intf_typed = olang_sema::check_interface(&intf_path, intf_source, &cfg, Some(&vfs))?;
    let _ = emit_verified_cmi(&intf_typed, &intf_path, &cfg, Some(&vfs))?;
    let typed = check_implementation(&impl_path, impl_source, &cfg, Some(&vfs))?;
    let ocmx_empty = ImportedOcmxTable::new(CrossModuleInlineMode::Enabled);
    let (spec, _) = lower_typed_module_with_ocmx(&typed, &ocmx_empty)?;
    let ast_unit = typed
        .ast_unit
        .as_ref()
        .ok_or_else(|| OlangError::CliUsage {
            tool: "lower_hloml_full_branch_coverage",
            message: String::from("expected Some(ast_unit)"),
        })?;
    let mut pfb = FunctionBuilder::new(
        "probe_functor_prefix",
        SymbolVisibility::Public,
        &[],
        &[MlirType::Hloml(HlomlType::Val)],
    );
    let mut pctx = LowerCtx::with_ocmx(&typed, &ast_unit.arena, &ocmx_empty);
    pctx.active_mod_prefix.push(String::from("Outer"));
    let _ = lower_struct_items_into_slots(&mut pctx, &mut pfb, &ast_unit.items)?;
    let never_count = spec
        .functions
        .iter()
        .filter(|f| f.debug.inline_policy == olang_mlir::builder::FunctionInlinePolicy::Never)
        .count();
    check(
        typed.mli_coercion.is_some() && never_count >= 2,
        "non-rec and rec [@inline never] stamped FunctionInlinePolicy::Never and nested functor lowered",
    )
}

/// Verifies OCaml 5.3+ `try ... with | [exn -> ...] | effect eff_pat, k -> ...` lowers to verified
/// `hloml.match_with_deep` with identity value-passthrough and local continuation `k` binding.
///
/// # Errors
/// Returns [`OlangError`] if semantic checking, `hloml` lowering, or MLIR verification fails.
#[test]
pub(super) fn lower_try_with_effect_and_exception_arms_binds_continuation() -> OlangResult<()> {
    let src = concat!(
        "exception Boom of int\n",
        "type _ Effect.t += Ping : int -> int Effect.t\n",
        "let compute_pure (x : int) : int =\n",
        "  try Effect.perform (Ping x) with\n",
        "  | effect (Ping v), k -> Effect.Deep.continue k (v + 8)\n",
        "let compute_mixed (x : int) : int =\n",
        "  try\n",
        "    if x < 0 then raise (Boom (-x))\n",
        "    else Effect.perform (Ping x)\n",
        "  with\n",
        "  | Boom n -> n + 100\n",
        "  | effect (Ping v), k -> Effect.Deep.continue k (v + 8)\n",
    );
    let mut backend = MeliorBackend::new();
    let (verified, _) = lower_implementation_to_hloml(
        Path::new("try_eff.ml"),
        src,
        &SemaConfig::default(),
        None,
        &mut backend,
    )?;
    let mlir = verified.as_str();
    check(
        mlir.contains("hloml.match_with_deep")
            && mlir.contains("hloml.continue_deep")
            && !mlir.contains("olang_global_k"),
        "try ... with | effect binds continuation k locally and emits hloml.match_with_deep",
    )
}
