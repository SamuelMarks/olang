// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Direct recursive `cf.switch`, unboxed worker IR rewrites, and `.ocmx` export planner coverage.

use super::full_branch_maranget_edges::exercise_maranget_and_single_pattern_ast_edges;
use super::full_branch_unboxed_and_intrinsics::{check, lower_ml};
use olang_codegen::CrossModuleInlineMode;
use olang_codegen::ExactArity;
use olang_codegen::ImportedOcmxTable;
use olang_codegen::InlinableHlomlSnippet;
use olang_codegen::OcmxExportSymbol;
use olang_codegen::OcmxScalarAbi;
use olang_codegen::OcmxSummary;
use olang_codegen::OcmxUnboxedWorkerSig;
use olang_codegen::UncurriedSymbolName;
use olang_error::OlangResult;
use olang_lower_hloml::LowerCtx;
use olang_lower_hloml::lower_typed_module_with_ocmx;
use olang_lower_hloml::module_object_lower::ModValDesc;
use olang_lower_hloml::ocmx_lower::DirectEntryEligibility;
use olang_lower_hloml::ocmx_lower::ZeroCapFn;
use olang_lower_hloml::ocmx_lower::emit_public_ocmx_exports;
use olang_lower_hloml::ocmx_lower::inline_ocmx_snippet_at_call;
use olang_lower_hloml::ocmx_lower::try_build_unboxed_worker_spec;
use olang_lower_hloml::ocmx_lower::try_lower_cross_module_functor_apply;
use olang_lower_hloml::ocmx_lower::try_lower_cross_module_ocmx_call;
use olang_lower_hloml::ocmx_lower::try_lower_unit_ocmx_call;
use olang_lower_hloml::ocmx_lower::try_synthesize_direct_rec_fn;
use olang_lower_hloml::pattern_compile::has_dynamic_exn_stamp;
use olang_mlir::builder::BlockId;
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
use olang_sema::SemaConfig;
use olang_sema::TypedModule;
use olang_sema::check_implementation;
use olang_sema::types::DynamicSlot;
use olang_sema::types::ModuleSigBody;
use olang_sema::types::PrimTy;
use olang_sema::types::SemFunctorParam;
use olang_sema::types::SemSig;
use olang_sema::types::SigId;
use olang_sema::types::SigModuleEntry;
use olang_sema::types::SigValueEntry;
use olang_sema::types::Ty;
use olang_sema::types::TypeScheme;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::CallArg;
use olang_syntax::ast::Constant;
use olang_syntax::ast::Expr;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::ParamLabel;
use olang_types::compiler::OptimizationLevel;
use olang_types::compiler::TargetTriple;
use olang_types::compiler::UpperIdent;
use olang_types::paths::NonEmptyText;
use olang_types::span::ByteOffset;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::path::Path;

/// Covers `ocmx_lower.rs` direct `FunctionSpec` passes (`try_synthesize_direct_rec_fn`,
/// `try_build_unboxed_worker_spec`, `emit_public_ocmx_exports`, `try_lower_cross_module_functor_apply`,
/// `try_lower_cross_module_ocmx_call`, `try_lower_unit_ocmx_call`, and `inline_ocmx_snippet_at_call`).
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
#[test]
pub(super) fn ocmx_lower_direct_ir_and_functor_edge_branches_covered() -> OlangResult<()> {
    exercise_direct_rec_cf_switch_checks()?;
    exercise_unboxed_worker_ir_rewrites()?;
    exercise_ocmx_export_planner_edges()?;
    exercise_ocmx_call_and_functor_apply_edges()
}

/// Exercises `OpKind::CfSwitch` self-closure escape detection in `try_synthesize_direct_rec_fn`
/// and `OpKind::CfSwitch` snippet inlining in `inline_ocmx_snippet_at_call`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
pub(super) fn exercise_direct_rec_cf_switch_checks() -> OlangResult<()> {
    let cl_ty = MlirType::Hloml(HlomlType::Closure);
    let i_ty = MlirType::Hloml(HlomlType::Int);
    let v_ty = MlirType::Hloml(HlomlType::Val);
    let s0 = SsaVal { id: 0, ty: cl_ty };
    let s1 = SsaVal { id: 1, ty: v_ty };
    let s2 = SsaVal {
        id: 2,
        ty: MlirType::Builtin(BuiltinScalarType::I64),
    };

    for (flag, def_args, case_args, expect_some) in [
        (s0, Vec::new(), Vec::new(), false),
        (s2, vec![s0], Vec::new(), false),
        (s2, vec![s1], vec![s0], false),
        (s2, vec![s1], vec![s1], true),
    ] {
        let mut spec =
            FunctionBuilder::new("rec_sw", SymbolVisibility::Private, &[cl_ty, v_ty], &[v_ty])
                .finish();
        spec.num_ssa_vals = 4;
        spec.blocks = vec![
            BlockSpec {
                args: vec![s0, s1],
                ops: vec![OpKind::CfSwitch {
                    flag,
                    default_dest: BlockId::new(1),
                    default_args: def_args,
                    cases: vec![(0, BlockId::new(1), case_args)],
                }],
            },
            BlockSpec {
                args: vec![SsaVal { id: 3, ty: v_ty }],
                ops: vec![OpKind::FuncReturn {
                    operands: vec![SsaVal { id: 3, ty: v_ty }],
                }],
            },
        ];
        check(
            try_synthesize_direct_rec_fn(&spec, "rec_sw_direct").is_some() == expect_some,
            "CfSwitch self-closure escape check",
        )?;
        if expect_some {
            let mut snip_spec = spec;
            snip_spec.visibility = SymbolVisibility::Public;
            snip_spec.arg_types = vec![v_ty];
            if let Some(b0) = snip_spec.blocks.first_mut() {
                b0.args = vec![s1];
                b0.ops.insert(
                    0,
                    OpKind::Generic {
                        op_name: String::from("hloml.switch_int"),
                        operands: vec![SsaVal { id: 1, ty: i_ty }],
                        results: vec![s2],
                        attrs: Vec::new(),
                    },
                );
            }
            let snip = InlinableHlomlSnippet::new(3, snip_spec)?;
            let mut caller =
                FunctionBuilder::new("inl_sw_caller", SymbolVisibility::Public, &[v_ty], &[v_ty]);
            let a0 = caller.entry_args().first().copied().unwrap_or(s1);
            let res = inline_ocmx_snippet_at_call(&mut caller, &snip, &[a0], v_ty)?;
            caller.func_return(&[res]);
        }
    }
    Ok(())
}

/// Exercises all branches of `try_build_unboxed_worker_spec`, `rewrite_single_worker_op`,
/// `emit_rewritten_worker_return`, `emit_rewritten_worker_self_call`, and `prune_dead_worker_box_ops`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
pub(super) fn exercise_unboxed_worker_ir_rewrites() -> OlangResult<()> {
    let f_ty = MlirType::Hloml(HlomlType::Float);
    let v_ty = MlirType::Hloml(HlomlType::Val);

    let mut empty_blk_spec =
        FunctionBuilder::new("eb", SymbolVisibility::Private, &[v_ty], &[f_ty]).finish();
    empty_blk_spec.blocks.clear();
    let zero_arg_spec =
        FunctionBuilder::new("za", SymbolVisibility::Private, &[], &[f_ty]).finish();
    let mismatch_spec =
        FunctionBuilder::new("mm", SymbolVisibility::Private, &[v_ty], &[f_ty]).finish();
    check(
        try_build_unboxed_worker_spec(&empty_blk_spec, "w", &[f_ty], SymbolVisibility::Private)
            .is_none()
            && try_build_unboxed_worker_spec(&zero_arg_spec, "w", &[], SymbolVisibility::Private)
                .is_none()
            && try_build_unboxed_worker_spec(
                &mismatch_spec,
                "w",
                &[f_ty, f_ty],
                SymbolVisibility::Private,
            )
            .is_none(),
        "try_build_unboxed_worker_spec rejects empty/mismatched specs",
    )?;

    let rich = build_rich_unboxed_worker_input_spec();
    check(
        try_build_unboxed_worker_spec(&rich, "wf$unboxed", &[f_ty], SymbolVisibility::Public)
            .is_some(),
        "try_build_unboxed_worker_spec rewrites CfCondBr/CfSwitch/returns/self-calls",
    )
}

/// Builds a multi-block [`FunctionSpec`] with `hloml.box_val`, `hloml.unbox_val`, self `func.call`,
/// `CfCondBr`, `CfSwitch`, and mixed `FuncReturn` ops for `try_build_unboxed_worker_spec`.
///
/// # Returns
/// Multi-block [`FunctionSpec`].
pub(super) fn build_rich_unboxed_worker_input_spec() -> FunctionSpec {
    let f_ty = MlirType::Hloml(HlomlType::Float);
    let v_ty = MlirType::Hloml(HlomlType::Val);
    let i1_ty = MlirType::Builtin(BuiltinScalarType::I1);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let mut rich = FunctionBuilder::new("wf", SymbolVisibility::Private, &[v_ty], &[f_ty]).finish();
    let a0 = SsaVal { id: 0, ty: v_ty };
    let raw_f = SsaVal { id: 1, ty: f_ty };
    let boxed_f = SsaVal { id: 2, ty: v_ty };
    let call_val_res = SsaVal { id: 3, ty: v_ty };
    let cond_i1 = SsaVal { id: 4, ty: i1_ty };
    let sw_i64 = SsaVal { id: 5, ty: i64_ty };
    rich.num_ssa_vals = 8;
    rich.blocks = vec![
        BlockSpec {
            args: vec![a0],
            ops: vec![
                OpKind::Generic {
                    op_name: String::from("hloml.box_val"),
                    operands: Vec::new(),
                    results: Vec::new(),
                    attrs: Vec::new(),
                },
                OpKind::Generic {
                    op_name: String::from("hloml.unbox_val"),
                    operands: Vec::new(),
                    results: Vec::new(),
                    attrs: Vec::new(),
                },
                OpKind::Generic {
                    op_name: String::from("hloml.unbox_val"),
                    operands: vec![a0],
                    results: vec![raw_f],
                    attrs: Vec::new(),
                },
                OpKind::Generic {
                    op_name: String::from("hloml.box_val"),
                    operands: vec![raw_f],
                    results: vec![boxed_f],
                    attrs: Vec::new(),
                },
                OpKind::FuncCall {
                    callee: String::from("wf"),
                    args: Vec::new(),
                    results: vec![call_val_res],
                },
                OpKind::FuncCall {
                    callee: String::from("wf"),
                    args: vec![call_val_res],
                    results: vec![call_val_res],
                },
                OpKind::CfCondBr {
                    cond: cond_i1,
                    true_dest: BlockId::new(1),
                    true_args: vec![raw_f],
                    false_dest: BlockId::new(2),
                    false_args: vec![call_val_res],
                },
            ],
        },
        BlockSpec {
            args: vec![SsaVal { id: 6, ty: f_ty }],
            ops: vec![OpKind::CfSwitch {
                flag: sw_i64,
                default_dest: BlockId::new(3),
                default_args: vec![boxed_f],
                cases: vec![(0, BlockId::new(2), vec![call_val_res])],
            }],
        },
        BlockSpec {
            args: vec![SsaVal { id: 7, ty: v_ty }],
            ops: vec![OpKind::FuncReturn {
                operands: vec![SsaVal { id: 7, ty: v_ty }],
            }],
        },
        BlockSpec {
            args: vec![v_ty_ssa(2)],
            ops: vec![
                OpKind::FuncReturn {
                    operands: vec![boxed_f],
                },
                OpKind::FuncReturn {
                    operands: Vec::new(),
                },
            ],
        },
    ];
    rich
}

/// Helper constructing a `!hloml.val` [`SsaVal`] with `id`.
///
/// # Arguments
/// * `id` - SSA value identifier.
///
/// # Returns
/// `!hloml.val` [`SsaVal`].
pub(super) const fn v_ty_ssa(id: u32) -> SsaVal {
    SsaVal {
        id,
        ty: MlirType::Hloml(HlomlType::Val),
    }
}

/// Exercises `emit_public_ocmx_exports` planner edge branches (missing modules, invalid `SigId`,
/// `$unboxed` `SymRef`, colliding helper symbol `_h`, external functor `SymRef`, and fallback public worker).
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
pub(super) fn exercise_ocmx_export_planner_edges() -> OlangResult<()> {
    let mut typed = check_implementation(
        Path::new("plan_edge.ml"),
        "let f (x : float) : float = x\n",
        &SemaConfig::default(),
        None,
    )?;
    let (mut mod_spec, _) = lower_typed_module_with_ocmx(&typed, &ImportedOcmxTable::default())?;

    let mut sub_body = ModuleSigBody::default();
    sub_body
        .dynamic_slots
        .push(DynamicSlot::Value(String::from("inelig")));
    sub_body
        .dynamic_slots
        .push(DynamicSlot::Module(String::from("GhostInner")));
    let sub_sid = typed.arena.alloc_sig(SemSig::Structure(Box::new(sub_body)));
    let func_sid = typed.arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Unit,
        result: sub_sid,
    });
    for (mname, sid) in [
        ("SubOk", sub_sid),
        ("BadSigMod", SigId::new(99_999)),
        ("GhostFunc", func_sid),
        ("RealFunc", func_sid),
    ] {
        let st = typed.arena.fresh_stamp();
        typed.sig_body.modules.insert(
            String::from(mname),
            SigModuleEntry {
                stamp: st,
                sig_id: sid,
            },
        );
        typed
            .sig_body
            .dynamic_slots
            .push(DynamicSlot::Module(String::from(mname)));
    }
    typed
        .sig_body
        .dynamic_slots
        .push(DynamicSlot::Module(String::from("UnregisteredMod")));
    typed
        .sig_body
        .dynamic_slots
        .push(DynamicSlot::Value(String::from("f_no_src_w")));

    populate_and_run_planner_ctx(&typed, &mut mod_spec)
}

/// Populates `LowerCtx` and `MlirModuleSpec` fixtures and runs `emit_public_ocmx_exports`.
///
/// # Arguments
/// * `typed` - Configured [`TypedModule`].
/// * `mod_spec` - Mutable [`olang_mlir::builder::MlirModuleSpec`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
pub(super) fn populate_and_run_planner_ctx(
    typed: &TypedModule,
    mod_spec: &mut olang_mlir::builder::MlirModuleSpec,
) -> OlangResult<()> {
    let ast = AstArena::new();
    let mut ctx = LowerCtx::new(typed, &ast);
    let v_ty = MlirType::Hloml(HlomlType::Val);
    let f_ty = MlirType::Hloml(HlomlType::Float);
    let m_ty = MlirType::Hloml(HlomlType::Module);

    let mut priv_hlp = FunctionBuilder::new("my_priv", SymbolVisibility::Private, &[v_ty], &[v_ty]);
    let h_arg = priv_hlp
        .entry_args()
        .first()
        .copied()
        .unwrap_or(v_ty_ssa(0));
    priv_hlp.func_return(&[h_arg]);
    mod_spec.functions.push(priv_hlp.finish());
    mod_spec.functions.push(
        FunctionBuilder::new("Plan_edge__hlp_my_priv", SymbolVisibility::Public, &[], &[]).finish(),
    );

    let mut fn_fb =
        FunctionBuilder::new("f_no_src_sym", SymbolVisibility::Private, &[v_ty], &[f_ty]);
    let f_arg = fn_fb.entry_args().first().copied().unwrap_or(v_ty_ssa(0));
    let _ = fn_fb.emit_op1(
        "hloml.make_closure",
        &[],
        vec![
            (
                String::from("sym"),
                MlirAttr::SymRef(String::from("my_priv")),
            ),
            (
                String::from("ub"),
                MlirAttr::SymRef(String::from("skip$unboxed")),
            ),
        ],
        MlirType::Hloml(HlomlType::Closure),
    );
    let unb = fn_fb.hloml().coerce_to(f_arg, f_ty);
    fn_fb.func_return(&[unb]);
    mod_spec.functions.push(fn_fb.finish());

    let mut func_fb =
        FunctionBuilder::new("real_func_sym", SymbolVisibility::Private, &[m_ty], &[m_ty]);
    let m_arg = func_fb
        .entry_args()
        .first()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: m_ty });
    let _ = func_fb.emit_op1(
        "hloml.direct_call",
        &[],
        vec![(
            String::from("callee"),
            MlirAttr::SymRef(String::from("ext_unmapped")),
        )],
        v_ty,
    );
    func_fb.func_return(&[m_arg]);
    mod_spec.functions.push(func_fb.finish());

    ctx.zero_cap_fns.insert(
        String::from("f_no_src_w"),
        ZeroCapFn {
            sym: String::from("f_no_src_sym"),
            leading_opt_labels: Vec::new(),
            semantic_param_tys: vec![f_ty],
            param_tys: vec![v_ty],
            ret_ty: f_ty,
            eligibility: DirectEntryEligibility::Eligible,
            defining_ssa_id: None,
            unboxed_worker: None,
        },
    );
    ctx.nested_zero_cap_fns.insert(
        String::from("SubOk.inelig"),
        ZeroCapFn {
            sym: String::from("f_no_src_sym"),
            leading_opt_labels: Vec::new(),
            semantic_param_tys: vec![v_ty],
            param_tys: vec![v_ty],
            ret_ty: v_ty,
            eligibility: DirectEntryEligibility::Ineligible,
            defining_ssa_id: None,
            unboxed_worker: None,
        },
    );
    ctx.functor_zero_cap_fns
        .insert(String::from("GhostFunc"), String::from("missing_func_sym"));
    ctx.functor_zero_cap_fns
        .insert(String::from("RealFunc"), String::from("real_func_sym"));

    let exports = emit_public_ocmx_exports("Plan_edge", &ctx, typed, mod_spec);
    check(
        exports
            .iter()
            .any(|e| e.ocaml_name.as_str() == "f_no_src_w" && e.unboxed_worker.is_some()),
        "fallback public unboxed worker synthesized when unboxed_source_spec is None",
    )
}

/// Exercises remaining `try_lower_cross_module_functor_apply`, `try_lower_cross_module_ocmx_call`,
/// `count_external_unit_leading_opts`, and `try_lower_unit_ocmx_call` edge branches.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
pub(super) fn exercise_ocmx_call_and_functor_apply_edges() -> OlangResult<()> {
    let mut typed = check_implementation(
        Path::new("ocmx_call_edges.ml"),
        "let seed = 1\n",
        &SemaConfig::default(),
        None,
    )?;
    let (ocmx_tbl, ext_unit_sid, ext_func_unit_sid) = build_functor_and_opt_edge_ocmx(&mut typed)?;
    typed
        .external_modules
        .insert(String::from("Fedge"), ext_unit_sid);
    typed
        .external_modules
        .insert(String::from("Funit"), ext_func_unit_sid);

    let ast = AstArena::new();
    let mut fb = FunctionBuilder::new(
        "ocmx_edges_fn",
        SymbolVisibility::Public,
        &[],
        &[MlirType::Hloml(HlomlType::Val)],
    );
    let mut ctx = LowerCtx::with_ocmx(&typed, &ast, &ocmx_tbl);
    let dummy = fb.hloml().const_int(0);
    ctx.val_env.insert(String::from("ValShadow"), dummy);

    for fpath in [
        ModPath::Dot(
            Box::new(ModPath::Ident(UpperIdent::new("ValShadow")?)),
            UpperIdent::new("Make")?,
        ),
        ModPath::Ident(UpperIdent::new("BareIdent")?),
        ModPath::Dot(
            Box::new(ModPath::Ident(UpperIdent::new("NoSuchExt")?)),
            UpperIdent::new("Make")?,
        ),
        ModPath::Dot(
            Box::new(ModPath::Ident(UpperIdent::new("Fedge")?)),
            UpperIdent::new("NoSnip")?,
        ),
        ModPath::Dot(
            Box::new(ModPath::Ident(UpperIdent::new("Fedge")?)),
            UpperIdent::new("BadArgTy")?,
        ),
        ModPath::Dot(
            Box::new(ModPath::Ident(UpperIdent::new("Fedge")?)),
            UpperIdent::new("BadRetTy")?,
        ),
        ModPath::Dot(
            Box::new(ModPath::Ident(UpperIdent::new("Fedge")?)),
            UpperIdent::new("NotFunctorSig")?,
        ),
        ModPath::Dot(
            Box::new(ModPath::Ident(UpperIdent::new("Funit")?)),
            UpperIdent::new("OkMake")?,
        ),
    ] {
        let _ = try_lower_cross_module_functor_apply(&mut ctx, &mut fb, &fpath, None)?;
    }

    run_ocmx_call_lookup_fallbacks(&ctx, &mut fb)
}

/// Builds minimal single-op [`InlinableHlomlSnippet`] mapping `in_t` to `out_t`.
///
/// # Arguments
/// * `in_t` - Snippet parameter [`MlirType`].
/// * `out_t` - Snippet return [`MlirType`].
///
/// # Returns
/// Constructed [`InlinableHlomlSnippet`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on snippet validation failure.
pub(super) fn mk_edge_ocmx_snippet(
    in_t: MlirType,
    out_t: MlirType,
) -> OlangResult<InlinableHlomlSnippet> {
    let mut sfb = FunctionBuilder::new("s", SymbolVisibility::Public, &[in_t], &[out_t]);
    let a = sfb
        .entry_args()
        .first()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: in_t });
    let r = sfb.hloml().coerce_to(a, out_t);
    sfb.func_return(&[r]);
    InlinableHlomlSnippet::new(2, sfb.finish())
}

/// Builds the exported [`OcmxExportSymbol`] list for the synthetic `"Fedge"` summary.
///
/// # Returns
/// Vector of [`OcmxExportSymbol`]s.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on domain validation failure.
pub(super) fn build_fedge_export_symbols() -> OlangResult<Vec<OcmxExportSymbol>> {
    let v_ty = MlirType::Hloml(HlomlType::Val);
    let m_ty = MlirType::Hloml(HlomlType::Module);
    let no_snip = OcmxExportSymbol::new(
        NonEmptyText::new("NoSnip")?,
        ExactArity::new(1)?,
        UncurriedSymbolName::new("Fedge__NoSnip")?,
    );
    let bad_arg = OcmxExportSymbol::new(
        NonEmptyText::new("BadArgTy")?,
        ExactArity::new(1)?,
        UncurriedSymbolName::new("Fedge__BadArgTy")?,
    )
    .with_inline_snippet(Some(mk_edge_ocmx_snippet(v_ty, m_ty)?));
    let bad_ret = OcmxExportSymbol::new(
        NonEmptyText::new("BadRetTy")?,
        ExactArity::new(1)?,
        UncurriedSymbolName::new("Fedge__BadRetTy")?,
    )
    .with_inline_snippet(Some(mk_edge_ocmx_snippet(m_ty, v_ty)?));
    let not_func = OcmxExportSymbol::new(
        NonEmptyText::new("NotFunctorSig")?,
        ExactArity::new(1)?,
        UncurriedSymbolName::new("Fedge__NotFunctorSig")?,
    )
    .with_inline_snippet(Some(mk_edge_ocmx_snippet(m_ty, m_ty)?));
    let bad_uw = OcmxExportSymbol::new(
        NonEmptyText::new("bad_uw")?,
        ExactArity::new(1)?,
        UncurriedSymbolName::new("Fedge__bad_uw")?,
    )
    .with_unboxed_worker(Some(OcmxUnboxedWorkerSig {
        worker_symbol: UncurriedSymbolName::new("Fedge__bad_uw$unboxed")?,
        param_abis: vec![OcmxScalarAbi::Float64, OcmxScalarAbi::Float64],
        ret_abi: OcmxScalarAbi::Float64,
    }));
    let mut fedge_exports = vec![no_snip, bad_arg, bad_ret, not_func, bad_uw];
    for n in [
        "MissingSub.f",
        "FuncSub.f",
        "FuncSub.Deep.f",
        "EmptySub.f",
        "no_such_val",
        "unk_unit_fn",
    ] {
        fedge_exports.push(OcmxExportSymbol::new(
            NonEmptyText::new(n)?,
            ExactArity::new(2)?,
            UncurriedSymbolName::new("Fedge__opt2")?,
        ));
    }
    Ok(fedge_exports)
}

/// Builds an [`ImportedOcmxTable`] and external [`SigId`]s covering functor snippet and optional-param edge cases.
///
/// # Arguments
/// * `typed` - Mutable [`TypedModule`].
///
/// # Returns
/// Triple `(ImportedOcmxTable, structure_unit_sig_id, functor_unit_sig_id)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on domain validation failure.
pub(super) fn build_functor_and_opt_edge_ocmx(
    typed: &mut TypedModule,
) -> OlangResult<(ImportedOcmxTable, SigId, SigId)> {
    let m_ty = MlirType::Hloml(HlomlType::Module);
    let sum1 = OcmxSummary::from_exports(
        UpperIdent::new("Fedge")?,
        TargetTriple::new("aarch64-apple-darwin")?,
        OptimizationLevel::O3,
        build_fedge_export_symbols()?,
    );
    let ok_make = OcmxExportSymbol::new(
        NonEmptyText::new("OkMake")?,
        ExactArity::new(1)?,
        UncurriedSymbolName::new("Funit__OkMake")?,
    )
    .with_inline_snippet(Some(mk_edge_ocmx_snippet(m_ty, m_ty)?));
    let sum2 = OcmxSummary::from_exports(
        UpperIdent::new("Funit")?,
        TargetTriple::new("aarch64-apple-darwin")?,
        OptimizationLevel::O3,
        vec![ok_make],
    );

    let mut tbl = ImportedOcmxTable::new(CrossModuleInlineMode::Enabled);
    tbl.insert_summary(&sum1);
    tbl.insert_summary(&sum2);

    let empty_sid = typed.arena.alloc_sig(SemSig::Structure(Box::default()));
    let func_sid = typed.arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Unit,
        result: empty_sid,
    });
    let mut unit_body = ModuleSigBody::default();
    let i_ty = typed.arena.alloc(Ty::Prim(PrimTy::Int));
    unit_body.values.insert(
        String::from("plain"),
        SigValueEntry {
            scheme: TypeScheme::mono(i_ty),
            symbol_id: None,
        },
    );
    for (mn, sid) in [
        ("NotFunctorSig", empty_sid),
        ("EmptySub", empty_sid),
        ("FuncSub", func_sid),
    ] {
        let st = typed.arena.fresh_stamp();
        unit_body.modules.insert(
            String::from(mn),
            SigModuleEntry {
                stamp: st,
                sig_id: sid,
            },
        );
    }
    let unit_sid = typed
        .arena
        .alloc_sig(SemSig::Structure(Box::new(unit_body)));
    Ok((tbl, unit_sid, func_sid))
}

/// Calls `try_lower_cross_module_ocmx_call` and `try_lower_unit_ocmx_call` on unknown/edge entries.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on unexpected failure.
pub(super) fn run_ocmx_call_lookup_fallbacks(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
) -> OlangResult<()> {
    let mut ast_local = AstArena::new();
    let sp = SourceSpan::from_ordered(ByteOffset::new(0), 1);
    let e0 = ast_local.alloc(Expr::Constant(Constant::Unit), sp);
    let one_arg = [CallArg {
        label: ParamLabel::Nolabel,
        expr: e0,
    }];
    let v_ty = MlirType::Hloml(HlomlType::Val);

    let mut sub_ctx = LowerCtx::with_ocmx(ctx.typed, &ast_local, ctx.imported_ocmx);
    for mp in [
        ModPath::Ident(UpperIdent::new("UnknownUnit")?),
        ModPath::Dot(
            Box::new(ModPath::Ident(UpperIdent::new("UnknownUnit")?)),
            UpperIdent::new("Sub")?,
        ),
    ] {
        check(
            try_lower_cross_module_ocmx_call(&mut sub_ctx, fb, &mp, "f", &one_arg, v_ty)?.is_none(),
            "unknown external module returns None",
        )?;
    }
    let _ = try_lower_unit_ocmx_call(&mut sub_ctx, fb, "Fedge", "bad_uw", &one_arg, v_ty)?;
    let _ = try_lower_unit_ocmx_call(&mut sub_ctx, fb, "NoUnit", "unk_unit_fn", &one_arg, v_ty)?;
    for name in [
        "MissingSub.f",
        "FuncSub.f",
        "FuncSub.Deep.f",
        "EmptySub.f",
        "no_such_val",
    ] {
        let _ = try_lower_unit_ocmx_call(&mut sub_ctx, fb, "Fedge", name, &one_arg, v_ty)?;
    }
    Ok(())
}

/// Covers `pattern_compile.rs` Maranget matrix branches, `pattern_contains_lazy`, `closed_adt_counts`,
/// `has_dynamic_exn_stamp`, multi-hit `Or` joins, and `compile_single_pattern` sub-helpers.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lowering or assertion failure.
#[test]
pub(super) fn pattern_compile_maranget_and_single_pattern_branches_covered() -> OlangResult<()> {
    let ir = lower_ml(
        r#"
type open_t = ..
type open_t += OA | OB of int
type tri = TA | TB | TC
type ab_pay = PA of int | PB of int | PC of float
type urec_pat = { up : int } [@@unboxed]
type flat_f = { fa : float; fb : float }
type box_r3 = { r1 : int; r2 : int; r3 : int }
type lz_adt = LzBox of int lazy_t | LzPlain of int
module type MSIG = sig val v : int end

let tup_cases = function
  | (0, y) -> y
  | (x, y) -> x + y

let match_surface_edges
    (ot : open_t)
    (tr : tri)
    (ab : ab_pay)
    (ur : urec_pat)
    (ff : flat_f)
    (br : box_r3)
    (lz : int lazy_t)
    (la : lz_adt)
    (b : bool)
    (c : char)
    (n : int)
    (s : string)
    (pv : [ `A | `B | `C of int ])
    (pkg : (module MSIG)) =
  let m_open = match ot with OA -> 1 | OB k -> k | _ -> 0 in
  let m_tri1 = match tr with TA | TB -> 10 | TC -> 20 in
  let m_tri2 = match tr with TA -> 10 | TB | _ -> 20 in
  let m_ab = match ab with (PA q | PB q) -> q + 1 | PC _ -> 0 in
  let m_mixed = match (ff, Some 1.0) with ({ fa = x; _ }, None) | (_, Some x) -> x | _ -> 0.0 in
  let m_ur = match ur with { up = 0 } -> 1 | { up } -> up in
  let m_rec = match br with
    | { r1 = 0; r2 = 1; _ } -> 1
    | { r1 = 2; r3 = k; _ } -> k
    | _ -> 0
  in
  let m_lz = match lz with lazy 0 -> 0 | _ -> 1 in
  let m_b1 = match b with true -> 1 | false -> 0 in
  let m_b2 = match b with false -> 1 | _ -> 0 in
  let m_b3 = match b with true -> 1 | _ -> 0 in
  let m_c = match c with 'z'..'a' -> -1 | 'x' -> 1 | 'a'..'c' -> 2 | _ -> 0 in
  let m_n = match n with
    | 10..0 -> -1
    | 1..4 -> 1
    | (8 | 9) when n > 0 -> 2
    | 0 -> 100
    | 5 | _ -> 200
  in
  let m_n_guard = match n with 1 -> 10 | x when x > 0 -> 20 | _ -> 30 in
  let m_s = match s with "hi" when b -> 1 | _ -> 0 in
  let m_u = match () with () -> 1 in
  let m_pv1 = match pv with `A | `B -> 1 | `C k when k > 0 -> k | x when b -> 2 | _ -> 3 in
  let m_pv2 = match pv with `A -> 1 | `B | _ -> 2 in
  let m_pkg = match (pkg, n) with ((module M : MSIG), (0 | 1)) -> M.v | ((module _ : MSIG), _) -> 0 in
  let m_cols1 = match (n, m_u) with (1, 10) -> 1 | (2, 10) -> 2 | (3, 20) -> 3 | _ -> 0 in
  let m_cols2 = match (n, m_u) with (1, 10) -> 1 | (_, _) when b -> 2 | (1, 20) -> 3 | (1, 30) -> 4 | _ -> 0 in
  let m_wild_col0 = match (n, m_u) with (_, 10) -> 1 | (2, 20) -> 2 | _ -> 0 in
  let m_some_con = match Some 3 with Some (q : int) -> q | _ when b -> 1 | None -> 0 in
  let m_or_lz = match la with (LzBox (lazy 1) | LzPlain 1) -> 1 | (LzPlain 2 | LzBox (lazy 2)) -> 2 | _ -> 0 in
  let _ = m_mixed in
  tup_cases (m_open, m_tri1 + m_tri2 + m_ab + m_ur + m_rec + m_lz + m_b1 + m_b2 + m_b3 + m_c + m_n + m_n_guard + m_s + m_pv1 + m_pv2 + m_pkg + m_cols1 + m_cols2 + m_wild_col0 + m_some_con + m_or_lz)
"#,
    )?;
    check(
        ir.contains("hloml.switch_int") && ir.contains("hloml.force_lazy"),
        "Maranget surface switches, bool/char/interval/or-joins lowered",
    )?;
    exercise_lazy_detector_and_exn_stamp_edges()?;
    exercise_maranget_and_single_pattern_ast_edges()
}

/// Covers every arm of `pattern_contains_lazy` and `has_dynamic_exn_stamp` (`Apply` and `Dot`).
///
/// # Errors
/// Returns [`olang_error::OlangError`] on assertion failure.
pub(super) fn exercise_lazy_detector_and_exn_stamp_edges() -> OlangResult<()> {
    let ir = lower_ml(
        r"
type r_lz = { rl1 : int; rl2 : int lazy_t }
let check_lazy_or_trees
    (t : int * int lazy_t)
    (lst : int lazy_t list)
    (pv : [ `NoArg | `WithLz of int lazy_t ])
    (rc : r_lz)
    (arr : int lazy_t array) =
  let a = match t with ((0, lazy 1) | (1, _)) -> 1 | _ -> 0 in
  let b1 = match lst with ((_ :: []) | (_ :: lazy 1 :: [])) -> 1 | _ -> 0 in
  let b2 = match lst with (((lazy 0 :: _) | (_ :: [])) | _) -> 1 in
  let c = match pv with (`NoArg | `WithLz (lazy 0)) -> 1 | _ -> 0 in
  let d = match rc with ({ rl1; rl2 = lazy 0 } | { rl1; rl2 = _ }) -> rl1 | _ -> 0 in
  let e = match arr with ([| _ |] | [| _; lazy 0 |]) -> 1 | _ -> 0 in
  let f = match 1 with (((0 : int) | 1) | 2) -> 1 | _ -> 0 in
  a + b1 + b2 + c + d + e + f
",
    )?;
    check(ir.contains("check_lazy_or_trees"), "lazy Or trees lowered")?;

    let typed = check_implementation(
        Path::new("dyn_exn.ml"),
        "let x = 1\n",
        &SemaConfig::default(),
        None,
    )?;
    let ast = AstArena::new();
    let mut ctx = LowerCtx::new(&typed, &ast);
    let dummy = SsaVal {
        id: 0,
        ty: MlirType::Hloml(HlomlType::Module),
    };
    let mut sub_map = BTreeMap::new();
    sub_map.insert(
        String::from("SubMod"),
        ModValDesc {
            ssa: dummy,
            slot_names: vec![String::from("DynE")],
            sub_modules: BTreeMap::new(),
        },
    );
    ctx.mod_env.insert(
        String::from("RootM"),
        ModValDesc {
            ssa: dummy,
            slot_names: vec![String::from("SlotSub")],
            sub_modules: sub_map,
        },
    );
    let mp_apply = ModPath::Apply(
        Box::new(ModPath::Ident(UpperIdent::new("F")?)),
        Box::new(ModPath::Ident(UpperIdent::new("A")?)),
    );
    let mp_sub_hit = ModPath::Dot(
        Box::new(ModPath::Ident(UpperIdent::new("RootM")?)),
        UpperIdent::new("SubMod")?,
    );
    let mp_slot_hit = ModPath::Dot(
        Box::new(ModPath::Ident(UpperIdent::new("RootM")?)),
        UpperIdent::new("SlotSub")?,
    );
    check(
        has_dynamic_exn_stamp(&ctx, Some(&mp_apply), "E")
            && has_dynamic_exn_stamp(&ctx, Some(&mp_sub_hit), "DynE")
            && has_dynamic_exn_stamp(&ctx, Some(&mp_slot_hit), "E"),
        "has_dynamic_exn_stamp Apply, sub_modules, and slot_names paths",
    )
}
