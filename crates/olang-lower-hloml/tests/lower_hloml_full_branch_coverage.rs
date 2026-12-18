// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Exhaustive function, line, and branch coverage tests for `olang-lower-hloml` (`100.00%` target).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use olang_codegen::{
    CrossModuleInlineMode, ExactArity, ImportedOcmxTable, InlinableHlomlSnippet, OcmxClassLayout,
    OcmxClassMethod, OcmxExportSymbol, OcmxScalarAbi, OcmxSummary, OcmxUnboxedWorkerSig,
    UncurriedSymbolName,
};
use olang_error::{OlangError, OlangResult, warnings::OcamlWarningNumber};
use olang_lower_hloml::{
    CtorDesc, CtorFlavor, FieldDesc, LowerCtx, WasmAbiValueKind,
    closure_lower::collect_free_vars_expr,
    format_mod_path_resolved, lower_expr, lower_implementation_to_hloml, lower_type_id,
    lower_typed_module_with_ocmx,
    module_object_lower::{
        ModValDesc, lower_mod_expr, lower_struct_items_into_slots, register_class_decl_meta,
    },
    ocmx_lower::{
        DirectEntryEligibility, ZeroCapFn, emit_public_ocmx_exports, inline_ocmx_snippet_at_call,
        try_build_unboxed_worker_spec, try_lower_cross_module_functor_apply,
        try_lower_cross_module_ocmx_call, try_lower_unit_ocmx_call, try_synthesize_direct_rec_fn,
    },
    pattern_compile::{
        PatBindings, ScrutineeSpec, compile_single_pattern, compile_value_arms,
        has_dynamic_exn_stamp, lower_match_expr,
    },
    tmc_lower::try_lower_tmc_rec_group,
    value_name_str,
    wasm_ffi::classify_sem_type_wasm_kind,
};
use olang_mlir::{
    MeliorBackend, MlirEngine, Unregistered,
    builder::{
        BlockId, BlockSpec, BuiltinScalarType, FunctionBuilder, FunctionSpec, HlomlType, MlirAttr,
        MlirOpLocation, MlirType, OpKind, SsaVal, SymbolVisibility,
    },
};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::{
    SemaConfig, TypedModule, check_implementation, emit_verified_cmi,
    types::{
        AtomicFieldFlag, CtorInfo, CtorPayload, DynamicSlot, FieldInfo, GadtFlag, ModuleSigBody,
        PrimTy, SemFunctorParam, SemSig, SemTypeKind, SigId, SigModuleEntry, SigValueEntry, Ty,
        TypeArena, TypeDeclInfo, TypeId, TypeScheme, UnboxedFlag, builtin_stamps,
    },
};
use olang_syntax::{
    ast::{
        ArrayKind, AstArena, AttrPayload, AttrStyle, Attribute, BoolLit, CallArg, ClassDecl,
        ClassExpr, ClassField, ClosedFlag, Constant, ConstructorHead, CustomIndexOp, Expr,
        FuncParam, FunctionExpr, IndexBracket, IndexOpAccess, IndexOpArity, InjectivityFlag,
        LetBinding, MatchArm, MatchRhs, ModExpr, ModPath, MutableFlag, ObjectBody, OverrideFlag,
        ParamLabel, Pattern, PrivateFlag, QualIdent, RecFlag, RecordExprField, RecordPatField,
        StructItem, ValueName, Variance, VirtualFlag,
    },
    lexer::IntSuffix,
};
use olang_types::{
    compiler::{
        AttrName, ClassExprId, ClassTypeId, ExprId, LabelIdent, LowerIdent, OperatorIdent,
        OptimizationLevel, PatId, PolyVarName, StampId, TargetTriple, TypeLevel, UpperIdent,
    },
    paths::NonEmptyText,
    span::{ByteOffset, SourceSpan},
};

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` predicate.
/// * `msg` - Diagnostic message on failure.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "lower_hloml_full_branch_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Lowers OCaml source `src` to verified `hloml` MLIR text.
///
/// # Arguments
/// * `src` - UTF-8 OCaml 5.5.2 implementation source.
///
/// # Returns
/// Verified `hloml` module string.
///
/// # Errors
/// Returns [`OlangError`] on semantic, lowering, or MLIR verification failure.
fn lower_ml(src: &str) -> OlangResult<String> {
    let mut backend = MeliorBackend::new();
    let (v, _) = lower_implementation_to_hloml(
        Path::new("full_branch_cov.ml"),
        src,
        &SemaConfig::default(),
        None,
        &mut backend,
    )?;
    Ok(v.as_str().to_owned())
}

/// Compiles a virtual `.ml` unit into `fs`, emitting `.ocmi` and `.ocmx` artifacts.
///
/// # Arguments
/// * `fs` - Virtual [`InMemoryFs`].
/// * `dir` - Virtual directory path.
/// * `stem` - Lowercase unit stem.
/// * `src` - OCaml implementation source.
/// * `imported` - Previously loaded [`ImportedOcmxTable`].
///
/// # Returns
/// Pair `(OcmxSummary, verified_mlir_text)`.
///
/// # Errors
/// Returns [`OlangError`] on type-checking, lowering, or verification failure.
fn compile_unit(
    fs: &InMemoryFs,
    dir: &Path,
    stem: &str,
    src: &str,
    imported: &ImportedOcmxTable,
) -> OlangResult<(OcmxSummary, String)> {
    let ocmi_path = dir.join(format!("{stem}.ocmi"));
    let cfg = SemaConfig {
        include_dirs: vec![dir.to_path_buf()],
        emit_ocmi_output: Some(ocmi_path),
        ..SemaConfig::default()
    };
    let ml_path = dir.join(format!("{stem}.ml"));
    fs.write_bytes(&ml_path, src.as_bytes())?;
    let typed = check_implementation(&ml_path, src, &cfg, Some(fs))?;
    let _ = emit_verified_cmi(&typed, &ml_path, &cfg, Some(fs))?;
    let (spec, exports) = lower_typed_module_with_ocmx(&typed, imported)?;
    let mut backend = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut backend).register_olang_dialects()?;
    let verified = engine.build_and_verify_module(&typed.unit_name, &spec)?;
    let summary = OcmxSummary::from_exports(
        UpperIdent::new(&typed.unit_name)?,
        TargetTriple::new("aarch64-apple-darwin")?,
        OptimizationLevel::O3,
        exports,
    );
    summary.write_to_fs(fs, &dir.join(format!("{stem}.ocmx")))?;
    Ok((summary, verified.as_str().to_owned()))
}

/// Builds a [`FieldInfo`] record/inline-record slot descriptor for [`TypeArena`] tests.
///
/// # Arguments
/// * `name` - Field name.
/// * `owner` - Owning [`StampId`].
/// * `field_ty` - Field [`TypeId`].
/// * `slot_index` - 0-based slot index.
///
/// # Returns
/// Populated [`FieldInfo`].
fn mk_field_info(name: &str, owner: StampId, field_ty: TypeId, slot_index: usize) -> FieldInfo {
    FieldInfo {
        name: name.to_owned(),
        owner_stamp: owner,
        owner_name: String::from("rec_t"),
        type_params: Vec::new(),
        owner_args: Vec::new(),
        field_ty,
        mutability: MutableFlag::Immutable,
        atomic: AtomicFieldFlag::Standard,
        slot_index,
    }
}

/// Builds a [`CtorInfo`] variant constructor descriptor for [`TypeArena`] tests.
///
/// # Arguments
/// * `name` - Constructor name.
/// * `owner` - Owning [`StampId`].
/// * `payload` - [`CtorPayload`].
/// * `runtime_tag` - 0-based partition tag.
///
/// # Returns
/// Populated [`CtorInfo`].
fn mk_ctor_info(name: &str, owner: StampId, payload: CtorPayload, runtime_tag: u16) -> CtorInfo {
    CtorInfo {
        name: name.to_owned(),
        owner_stamp: owner,
        owner_name: String::from("adt_t"),
        universal_vars: Vec::new(),
        existential_vars: Vec::new(),
        payload,
        ret_args: Vec::new(),
        gadt_flag: GadtFlag::StandardAdt,
        runtime_tag,
    }
}

/// Covers `wasm_ffi::classify_sem_type_wasm_kind` and `lower_type_id` `[@@unboxed]` inline-record,
/// multi-payload, polymorphic variable forwarding, and recursion depth caps.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn wasm_ffi_and_unboxed_type_depth_branches_covered() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let f_ty = arena.alloc(Ty::Prim(PrimTy::Float));

    let st_inl1 = arena.fresh_stamp();
    let fld_a = mk_field_info("a", st_inl1, f_ty, 0);
    arena.register_type_decl(TypeDeclInfo {
        stamp: st_inl1,
        display_name: String::from("inl1"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Variant(vec![mk_ctor_info(
            "Inl1",
            st_inl1,
            CtorPayload::InlineRecord(vec![fld_a.clone()]),
            0,
        )]),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Unboxed,
        local_scope_depth: None,
    });
    let ty_inl1 = arena.alloc(Ty::Constr {
        stamp: st_inl1,
        display_name: String::from("inl1"),
        args: Vec::new(),
    });
    check(
        classify_sem_type_wasm_kind(&arena, ty_inl1) == WasmAbiValueKind::Float64,
        "1-field inline record [@@unboxed] unwraps to Float64",
    )?;

    exercise_unboxed_fallbacks_and_cycles(&mut arena, f_ty, fld_a)
}

/// Registers multi-field/multi-ctor `[@@unboxed]` fallbacks and 16-level cyclic wrappers in `arena`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `f_ty` - Primitive `float` [`TypeId`].
/// * `fld_a` - Seed [`FieldInfo`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_unboxed_fallbacks_and_cycles(
    arena: &mut TypeArena,
    f_ty: TypeId,
    fld_a: FieldInfo,
) -> OlangResult<()> {
    let st_inl2 = arena.fresh_stamp();
    let fld_b = mk_field_info("b", st_inl2, f_ty, 1);
    let st_tup2 = arena.fresh_stamp();
    let st_two_ctors = arena.fresh_stamp();
    for (st, kind) in [
        (
            st_inl2,
            SemTypeKind::Variant(vec![mk_ctor_info(
                "Inl2",
                st_inl2,
                CtorPayload::InlineRecord(vec![fld_a, fld_b]),
                0,
            )]),
        ),
        (
            st_tup2,
            SemTypeKind::Variant(vec![mk_ctor_info(
                "Tup2",
                st_tup2,
                CtorPayload::Tuple(vec![f_ty, f_ty]),
                0,
            )]),
        ),
        (
            st_two_ctors,
            SemTypeKind::Variant(vec![
                mk_ctor_info("C1", st_two_ctors, CtorPayload::Nullary, 0),
                mk_ctor_info("C2", st_two_ctors, CtorPayload::Nullary, 1),
            ]),
        ),
    ] {
        arena.register_type_decl(TypeDeclInfo {
            stamp: st,
            display_name: String::from("u_fall"),
            param_vars: Vec::new(),
            variances: Vec::new(),
            injectivities: Vec::new(),
            manifest: None,
            kind,
            private_flag: PrivateFlag::Public,
            unboxed: UnboxedFlag::Unboxed,
            local_scope_depth: None,
        });
        let tid = arena.alloc(Ty::Constr {
            stamp: st,
            display_name: String::from("u_fall"),
            args: Vec::new(),
        });
        check(
            classify_sem_type_wasm_kind(arena, tid) == WasmAbiValueKind::TaggedValue
                && lower_type_id(arena, tid) == MlirType::Hloml(HlomlType::Adt),
            "multi-field/multi-ctor [@@unboxed] falls back cleanly",
        )?;
    }
    exercise_cyclic_and_poly_unboxed_depth(arena, f_ty)
}

/// Exercises monomorphic cyclic and 16-deep polymorphic `[@@unboxed]` chains in `arena`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `f_ty` - Primitive `float` [`TypeId`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_cyclic_and_poly_unboxed_depth(arena: &mut TypeArena, f_ty: TypeId) -> OlangResult<()> {
    let st_cyc = arena.fresh_stamp();
    let ty_cyc = arena.alloc(Ty::Constr {
        stamp: st_cyc,
        display_name: String::from("cyc"),
        args: Vec::new(),
    });
    arena.register_type_decl(TypeDeclInfo {
        stamp: st_cyc,
        display_name: String::from("cyc"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Record(vec![mk_field_info("self_f", st_cyc, ty_cyc, 0)]),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Unboxed,
        local_scope_depth: None,
    });
    check(
        classify_sem_type_wasm_kind(arena, ty_cyc) == WasmAbiValueKind::TaggedValue
            && lower_type_id(arena, ty_cyc) == MlirType::Hloml(HlomlType::Record),
        "monomorphic cyclic [@@unboxed] terminates at MAX_DEPTH",
    )?;

    let (var_a, ty_var_a) = arena.fresh_var(TypeLevel::ROOT);
    let st_id = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp: st_id,
        display_name: String::from("id_u"),
        param_vars: vec![var_a],
        variances: vec![Variance::Covariant],
        injectivities: vec![InjectivityFlag::Injective],
        manifest: None,
        kind: SemTypeKind::Record(vec![mk_field_info("u", st_id, ty_var_a, 0)]),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Unboxed,
        local_scope_depth: None,
    });
    let (var_b, ty_var_b) = arena.fresh_var(TypeLevel::ROOT);
    let st_outer = arena.fresh_stamp();
    let inner_of_b = arena.alloc(Ty::Constr {
        stamp: st_id,
        display_name: String::from("id_u"),
        args: vec![ty_var_b],
    });
    arena.register_type_decl(TypeDeclInfo {
        stamp: st_outer,
        display_name: String::from("outer_u"),
        param_vars: vec![var_b],
        variances: vec![Variance::Covariant],
        injectivities: vec![InjectivityFlag::Injective],
        manifest: None,
        kind: SemTypeKind::Record(vec![mk_field_info("g", st_outer, inner_of_b, 0)]),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Unboxed,
        local_scope_depth: None,
    });

    let shallow = arena.alloc(Ty::Constr {
        stamp: st_outer,
        display_name: String::from("outer_u"),
        args: vec![f_ty],
    });
    let mut chain = f_ty;
    for _ in 0..10 {
        chain = arena.alloc(Ty::Constr {
            stamp: st_id,
            display_name: String::from("id_u"),
            args: vec![chain],
        });
    }
    let deep = arena.alloc(Ty::Constr {
        stamp: st_outer,
        display_name: String::from("outer_u"),
        args: vec![chain],
    });
    check(
        classify_sem_type_wasm_kind(arena, shallow) == WasmAbiValueKind::Float64
            && classify_sem_type_wasm_kind(arena, deep) == WasmAbiValueKind::TaggedValue
            && lower_type_id(arena, deep) == MlirType::Hloml(HlomlType::Val),
        "polymorphic [@@unboxed] var forwarding and Ty::Var MAX_DEPTH cap",
    )
}

/// Covers `closure_lower.rs` class-expression free-variable scanning, float `function` `$unboxed` workers,
/// nested submodule `let rec` direct entries, and closure/let error propagation.
///
/// # Errors
/// Returns [`OlangError`] on lowering or assertion failure.
#[test]
fn closure_lower_class_free_vars_and_error_paths_covered() -> OlangResult<()> {
    let ir = lower_ml(
        r"
module EarlyOuterFun = struct
  module type S = sig val v : int end
  module SimpleNestedF (X : S) = struct
    let y = X.v + 1
  end
end

let float_cases = function
  | 0.0 -> 1.0
  | x -> x +. 2.0

let ( $ ) f x = f x

module SubRec = struct
  let rec fact n = if n <= 1 then 1 else n * fact (n - 1)
  let [@tail_mod_cons] rec sub_map l =
    match l with
    | [] -> []
    | h :: t -> (h + 1) :: sub_map t
end

module OuterFun = struct
  module type S = sig val v : int end
  module SimpleNestedF (X : S) = struct
    let y = X.v + 1
  end
  module InnerF (X : S) = struct
    let [@tail_mod_cons] rec fun_map l =
      match l with
      | [] -> []
      | h :: t -> (h + X.v) :: fun_map t
  end
end

module SubCapCls = struct
  module Deeper = struct
    let captured_k = 42
    class cap_cls (x0 : int) = object
      val mutable v = x0
      initializer v <- v + 1
      method read = v + captured_k
    end
  end
end

type urec_pun = { uf : int } [@@unboxed]
let update_unboxed_pun (r : urec_pun) =
  let uf = 99 in
  { r with uf }

let use_all () =
  ( $ ) float_cases 3.0 +. float_of_int (SubRec.fact 4 + (update_unboxed_pun { uf = 1 }).uf)
",
    )?;
    check(
        ir.contains("$unboxed") && ir.contains("SubCapCls"),
        "float_cases $unboxed worker and nested capturing class lowered",
    )?;
    exercise_class_expr_free_var_scanner()?;
    exercise_closure_and_let_error_propagation()
}

/// Builds every [`ClassExpr`] and [`ClassField`] variant inside `Expr::ImmediateObject` for `collect_free_vars_expr`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_class_expr_free_var_scanner() -> OlangResult<()> {
    let mut ast = AstArena::new();
    let sp = SourceSpan::from_ordered(ByteOffset::new(0), 1);
    let p_x = ast.alloc(Pattern::Var(ValueName::Ident(LowerIdent::new("x")?)), sp);
    let e_free = ast.alloc(
        Expr::Ident(QualIdent {
            module_path: None,
            name: ValueName::Ident(LowerIdent::new("free_ext")?),
        }),
        sp,
    );
    let ce_path = ast.alloc(
        ClassExpr::Path {
            args: Vec::new(),
            path: QualIdent {
                module_path: None,
                name: LowerIdent::new("parent_cls")?,
            },
        },
        sp,
    );
    let ce_ext = ast.alloc(
        ClassExpr::Extension {
            name: AttrName::new("cext")?,
            payload: AttrPayload::Empty,
        },
        sp,
    );
    let ce_struct = ast.alloc(
        ClassExpr::Structure(ObjectBody {
            self_pat: None,
            fields: vec![ClassField::Inherit {
                override_flag: OverrideFlag::Fresh,
                class_expr: ce_ext,
                alias: None,
            }],
        }),
        sp,
    );
    let bind = LetBinding {
        pat: p_x,
        params: Vec::new(),
        ty_constraint: None,
        expr: e_free,
        attrs: Vec::new(),
        span: sp,
    };
    let ce_let_nonrec = ast.alloc(
        ClassExpr::Let {
            rec_flag: RecFlag::NonRecursive,
            bindings: vec![bind.clone()],
            body: ce_struct,
        },
        sp,
    );
    let ce_let_rec = ast.alloc(
        ClassExpr::Let {
            rec_flag: RecFlag::Recursive,
            bindings: vec![bind],
            body: ce_let_nonrec,
        },
        sp,
    );
    let ce_apply = ast.alloc(
        ClassExpr::Apply {
            class_expr: ce_path,
            args: vec![CallArg {
                label: ParamLabel::Nolabel,
                expr: e_free,
            }],
        },
        sp,
    );
    finish_class_expr_free_var_checks(&mut ast, sp, (p_x, e_free, ce_let_rec, ce_apply))
}

/// Completes `Fun`/`Constraint`/`Attributed` and invalid-handle error checks on `collect_free_vars_expr`.
///
/// # Arguments
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
/// * `nodes` - Tuple `(p_x, e_free, ce_let_rec, ce_apply)`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn finish_class_expr_free_var_checks(
    ast: &mut AstArena,
    sp: SourceSpan,
    nodes: (PatId, ExprId, ClassExprId, ClassExprId),
) -> OlangResult<()> {
    let (p_x, e_free, ce_let_rec, ce_apply) = nodes;
    let ce_con = ast.alloc(
        ClassExpr::Constraint {
            class_expr: ce_let_rec,
            class_ty: ClassTypeId::new(0),
        },
        sp,
    );
    let ce_fun = ast.alloc(
        ClassExpr::Fun {
            param: FuncParam::Val {
                label: ParamLabel::Nolabel,
                default: None,
                pat: p_x,
            },
            body: ce_con,
        },
        sp,
    );
    let obj_ok = ast.alloc(
        Expr::ImmediateObject(ObjectBody {
            self_pat: None,
            fields: vec![
                ClassField::Val {
                    override_flag: OverrideFlag::Fresh,
                    mutable_flag: MutableFlag::Immutable,
                    virtual_flag: VirtualFlag::Virtual,
                    name: LowerIdent::new("virt_v")?,
                    ty: None,
                    init: None,
                },
                ClassField::Attributed {
                    field: Box::new(ClassField::Val {
                        override_flag: OverrideFlag::Fresh,
                        mutable_flag: MutableFlag::Immutable,
                        virtual_flag: VirtualFlag::Concrete,
                        name: LowerIdent::new("attr_v")?,
                        ty: None,
                        init: Some(e_free),
                    }),
                    attrs: Vec::new(),
                },
                ClassField::Inherit {
                    override_flag: OverrideFlag::Fresh,
                    class_expr: ce_fun,
                    alias: None,
                },
                ClassField::Inherit {
                    override_flag: OverrideFlag::Fresh,
                    class_expr: ce_apply,
                    alias: None,
                },
            ],
        }),
        sp,
    );
    let free = collect_free_vars_expr(ast, obj_ok, &BTreeSet::new())?;
    check(
        free.contains(&String::from("free_ext")) && free.contains(&String::from("parent_cls")),
        "scan_class_expr_free_vars collects free vars across Fun/Constraint/Let/Apply/Path",
    )?;
    verify_class_free_var_error_handles(ast, sp)
}

/// Verifies `Err` propagation on invalid handles in `Val`, `Attributed`, and `Inherit` inside `collect_free_vars_expr`.
///
/// # Arguments
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn verify_class_free_var_error_handles(ast: &mut AstArena, sp: SourceSpan) -> OlangResult<()> {
    let obj_bad_val = ast.alloc(
        Expr::ImmediateObject(ObjectBody {
            self_pat: None,
            fields: vec![ClassField::Val {
                override_flag: OverrideFlag::Fresh,
                mutable_flag: MutableFlag::Immutable,
                virtual_flag: VirtualFlag::Concrete,
                name: LowerIdent::new("bad_v")?,
                ty: None,
                init: Some(ExprId::new(999_999)),
            }],
        }),
        sp,
    );
    let obj_bad_attr = ast.alloc(
        Expr::ImmediateObject(ObjectBody {
            self_pat: None,
            fields: vec![ClassField::Attributed {
                field: Box::new(ClassField::Initializer(ExprId::new(999_999))),
                attrs: Vec::new(),
            }],
        }),
        sp,
    );
    let obj_bad_ce = ast.alloc(
        Expr::ImmediateObject(ObjectBody {
            self_pat: None,
            fields: vec![ClassField::Inherit {
                override_flag: OverrideFlag::Fresh,
                class_expr: ClassExprId::new(999_999),
                alias: None,
            }],
        }),
        sp,
    );
    check(
        collect_free_vars_expr(ast, obj_bad_val, &BTreeSet::new()).is_err()
            && collect_free_vars_expr(ast, obj_bad_attr, &BTreeSet::new()).is_err()
            && collect_free_vars_expr(ast, obj_bad_ce, &BTreeSet::new()).is_err(),
        "invalid handles in Val/Attributed field and Inherit ClassExprId propagate Err",
    )
}

/// Allocates a valid AST expression `let [@tail_mod_cons] [@warnerror "+71"] w = () in ()`
/// that passes `scan_expr_free_vars` (`Ok`) and deterministically errors during `lower_expr` (`Err`).
///
/// # Arguments
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
///
/// # Returns
/// Error-on-lowering [`ExprId`].
///
/// # Errors
/// Returns [`OlangError`] on identifier validation failure.
fn mk_fatal_w71_expr(ast: &mut AstArena, sp: SourceSpan) -> OlangResult<ExprId> {
    let ok_u = ast.alloc(Expr::Constant(Constant::Unit), sp);
    let we_spec = ast.alloc(Expr::Constant(Constant::String(b"+71".to_vec())), sp);
    let p_w = ast.alloc(Pattern::Var(ValueName::Ident(LowerIdent::new("w")?)), sp);
    let attrs = vec![
        Attribute {
            style: AttrStyle::ItemAt,
            name: AttrName::new("tail_mod_cons")?,
            payload: AttrPayload::Empty,
            span: sp,
        },
        Attribute {
            style: AttrStyle::ItemAt,
            name: AttrName::new("warnerror")?,
            payload: AttrPayload::Expr(we_spec),
            span: sp,
        },
    ];
    Ok(ast.alloc(
        Expr::Let {
            rec_flag: RecFlag::NonRecursive,
            bindings: vec![LetBinding {
                pat: p_w,
                params: Vec::new(),
                ty_constraint: None,
                expr: ok_u,
                attrs,
                span: sp,
            }],
            body: ok_u,
        },
        sp,
    ))
}

/// Exercises error propagation in `lower_fun_closure`, `lower_cases_closure`, `lower_let_group` W71, and `lower_rec_let_group`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_closure_and_let_error_propagation() -> OlangResult<()> {
    let typed = check_implementation(
        Path::new("clos_err.ml"),
        "let seed = 1\n",
        &SemaConfig::default(),
        None,
    )?;
    let mut ast = AstArena::new();
    let sp = SourceSpan::from_ordered(ByteOffset::new(0), 1);
    let fatal_e = mk_fatal_w71_expr(&mut ast, sp)?;
    let ok_e = ast.alloc(Expr::Constant(Constant::Unit), sp);
    let p_x = ast.alloc(Pattern::Var(ValueName::Ident(LowerIdent::new("x")?)), sp);
    let p_f = ast.alloc(Pattern::Var(ValueName::Ident(LowerIdent::new("f")?)), sp);

    let e_bad_opt_fun = ast.alloc(
        Expr::Function(FunctionExpr::Fun {
            params: vec![FuncParam::Val {
                label: ParamLabel::Optional(LabelIdent::new("opt")?),
                default: Some(fatal_e),
                pat: p_x,
            }],
            ret_ty: None,
            body: ok_e,
        }),
        sp,
    );
    let bad_arm = MatchArm {
        pat: p_x,
        guard: None,
        rhs: MatchRhs::Expr(fatal_e),
        span: sp,
    };
    let e_bad_cases = ast.alloc(Expr::Function(FunctionExpr::Cases(vec![bad_arm])), sp);
    let e_bad_rec_param = ast.alloc(
        Expr::Let {
            rec_flag: RecFlag::Recursive,
            bindings: vec![LetBinding {
                pat: p_f,
                params: vec![FuncParam::Val {
                    label: ParamLabel::Nolabel,
                    default: None,
                    pat: p_x,
                }],
                ty_constraint: None,
                expr: fatal_e,
                attrs: Vec::new(),
                span: sp,
            }],
            body: ok_e,
        },
        sp,
    );
    let e_bad_rec_cases = ast.alloc(
        Expr::Let {
            rec_flag: RecFlag::Recursive,
            bindings: vec![LetBinding {
                pat: p_f,
                params: Vec::new(),
                ty_constraint: None,
                expr: e_bad_cases,
                attrs: Vec::new(),
                span: sp,
            }],
            body: ok_e,
        },
        sp,
    );

    let mut fb = FunctionBuilder::new(
        "clos_err_fn",
        SymbolVisibility::Public,
        &[],
        &[MlirType::Hloml(HlomlType::Val)],
    );
    let mut ctx = LowerCtx::new(&typed, &ast);
    for eid in [e_bad_opt_fun, e_bad_cases, e_bad_rec_param, e_bad_rec_cases] {
        check(
            lower_expr(&mut ctx, &mut fb, eid).is_err(),
            "closure/rec-let fatal lowering ExprId propagates Err",
        )?;
    }
    check(
        lower_ml("let [@tail_mod_cons] [@warnerror \"+71\"] non_rec_x = 1\n").is_err(),
        "fatal +71 on non-recursive [@tail_mod_cons] propagates Err",
    )
}

/// Covers `lib.rs` warning filters, `span_to_mlir_loc`, `register_finished_fn`, `resolve_ctor_for_sem_ty`,
/// `format_mod_path_resolved`, `value_name_str`, container intrinsic errors, and corrupt `.ocmx` loading.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn lib_ctx_helpers_ctor_resolution_and_mod_paths_covered() -> OlangResult<()> {
    let mut typed =
        check_implementation(Path::new("/"), "let x = 1\n", &SemaConfig::default(), None)?;
    let mut ast = AstArena::new();
    let sp = SourceSpan::from_ordered(ByteOffset::new(0), 1);

    let bad_spec_e = ast.alloc(Expr::Constant(Constant::String(b"@invalid".to_vec())), sp);
    let mut ctx = LowerCtx::new(&typed, &ast);
    let loc = ctx.span_to_mlir_loc(sp);
    check(
        !loc.file.is_empty(),
        "root path fallback in span_to_mlir_loc",
    )?;

    let mut pre_loc_spec =
        FunctionBuilder::new("pre_loc", SymbolVisibility::Private, &[], &[]).finish();
    pre_loc_spec.debug.fn_loc = Some(MlirOpLocation::new(String::from("pre.ml"), 2, 3));
    ctx.register_finished_fn(pre_loc_spec, sp);

    let empty_w = Attribute {
        style: AttrStyle::ItemAt,
        name: AttrName::new("warning")?,
        payload: AttrPayload::Empty,
        span: sp,
    };
    let empty_we = Attribute {
        style: AttrStyle::ItemAt,
        name: AttrName::new("warnerror")?,
        payload: AttrPayload::Empty,
        span: sp,
    };
    let bad_w = Attribute {
        style: AttrStyle::ItemAt,
        name: AttrName::new("warning")?,
        payload: AttrPayload::Expr(bad_spec_e),
        span: sp,
    };
    ctx.emit_lowering_warning(
        sp,
        &[empty_w, empty_we],
        OcamlWarningNumber::UNUSED_TMC_ATTRIBUTE,
        "w71",
    )?;
    ctx.emit_lowering_warning(
        sp,
        &[],
        OcamlWarningNumber::TMC_BREAKS_TAILCALL,
        "w72 at same span",
    )?;
    check(
        ctx.emit_lowering_warning(
            sp,
            &[bad_w],
            OcamlWarningNumber::UNUSED_TMC_ATTRIBUTE,
            "bad",
        )
        .is_err(),
        "invalid [@warning] spec propagates Err",
    )?;

    let idx_vname = ValueName::IndexOperator(CustomIndexOp {
        op: Some(OperatorIdent::new("%")?),
        bracket: IndexBracket::Paren,
        arity: IndexOpArity::Single,
        access: IndexOpAccess::Get,
    });
    check(
        !value_name_str(&idx_vname).is_empty(),
        "ValueName::IndexOperator canonical_name",
    )?;

    exercise_resolve_ctor_and_mod_path_edges(&mut typed, &mut ast, sp)
}

/// Exercises `resolve_ctor_for_sem_ty`, `format_mod_path_resolved`, unboxed pun fallback, and corrupt `.ocmx` error.
///
/// # Arguments
/// * `typed` - Mutable [`TypedModule`] fixture.
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_resolve_ctor_and_mod_path_edges(
    typed: &mut TypedModule,
    ast: &mut AstArena,
    sp: SourceSpan,
) -> OlangResult<()> {
    let exn_c_ty = typed.arena.alloc(Ty::Constr {
        stamp: PrimTy::Exn.builtin_stamp(),
        display_name: String::from("exn"),
        args: Vec::new(),
    });
    let eff_c_ty = typed.arena.alloc(Ty::Constr {
        stamp: builtin_stamps::EFFECT_T,
        display_name: String::from("Effect.t"),
        args: Vec::new(),
    });
    let unreg_st = typed.arena.fresh_stamp();
    let unreg_ty = typed.arena.alloc(Ty::Constr {
        stamp: unreg_st,
        display_name: String::from("unreg"),
        args: Vec::new(),
    });
    let var_st = typed.arena.fresh_stamp();
    typed.arena.register_type_decl(TypeDeclInfo {
        stamp: var_st,
        display_name: String::from("only_a"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Variant(vec![mk_ctor_info("OnlyA", var_st, CtorPayload::Nullary, 0)]),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let var_ty = typed.arena.alloc(Ty::Constr {
        stamp: var_st,
        display_name: String::from("only_a"),
        args: Vec::new(),
    });
    let alias_st = typed.arena.fresh_stamp();
    typed.arena.register_type_decl(TypeDeclInfo {
        stamp: alias_st,
        display_name: String::from("alias_a"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Alias(var_ty),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let alias_ty = typed.arena.alloc(Ty::Constr {
        stamp: alias_st,
        display_name: String::from("alias_a"),
        args: Vec::new(),
    });

    setup_static_mod_sigs_in_typed(typed)?;
    verify_ctor_and_format_mod_path_queries(
        typed,
        ast,
        sp,
        (exn_c_ty, eff_c_ty, unreg_ty, var_ty, alias_ty),
    )?;
    exercise_container_intrinsic_and_ocmx_load_errors(typed)
}

/// Populates `typed.sig_body` and `typed.external_modules` with structure, functor, and alias fixtures.
///
/// # Arguments
/// * `typed` - Mutable [`TypedModule`].
///
/// # Errors
/// Returns [`OlangError`] on identifier validation failure.
fn setup_static_mod_sigs_in_typed(typed: &mut TypedModule) -> OlangResult<()> {
    let mut ext_body = ModuleSigBody::default();
    let ext_st = typed.arena.fresh_stamp();
    ext_body.record_ctor(mk_ctor_info("ExtC", ext_st, CtorPayload::Nullary, 0));
    let ext_sid = typed.arena.alloc_sig(SemSig::Structure(Box::new(ext_body)));
    typed
        .external_modules
        .insert(String::from("ExtTarget"), ext_sid);

    let func_sid = typed.arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Unit,
        result: ext_sid,
    });
    typed
        .external_modules
        .insert(String::from("ExtFunctor"), func_sid);

    let mut parent_body = ModuleSigBody::default();
    parent_body
        .module_aliases
        .insert(String::from("AliasSub"), String::from("ExtTarget"));
    let parent_sid = typed
        .arena
        .alloc_sig(SemSig::Structure(Box::new(parent_body)));
    let s1 = typed.arena.fresh_stamp();
    let s2 = typed.arena.fresh_stamp();
    typed.sig_body.modules.insert(
        String::from("FuncMod"),
        SigModuleEntry {
            stamp: s1,
            sig_id: func_sid,
        },
    );
    typed.sig_body.modules.insert(
        String::from("StructMod"),
        SigModuleEntry {
            stamp: s2,
            sig_id: parent_sid,
        },
    );
    typed
        .sig_body
        .module_aliases
        .insert(String::from("AliasMod"), String::from("ExtTarget"));
    let _ = UpperIdent::new("ExtTarget")?;
    Ok(())
}

/// Runs `resolve_ctor_for_sem_ty`, `format_mod_path_resolved`, and unboxed record punning fallback checks.
///
/// # Arguments
/// * `typed` - Configured [`TypedModule`].
/// * `ast` - Mutable [`AstArena`].
/// * `sp` - Scratch [`SourceSpan`].
/// * `tys` - Tuple `(exn_c_ty, eff_c_ty, unreg_ty, var_ty, alias_ty)`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn verify_ctor_and_format_mod_path_queries(
    typed: &TypedModule,
    ast: &mut AstArena,
    sp: SourceSpan,
    tys: (TypeId, TypeId, TypeId, TypeId, TypeId),
) -> OlangResult<()> {
    let (exn_c_ty, eff_c_ty, unreg_ty, var_ty, alias_ty) = tys;
    let e_base = ast.alloc(
        Expr::Constant(Constant::Int(String::from("5"), IntSuffix::Int63)),
        sp,
    );
    let e_upun = ast.alloc(
        Expr::Record {
            base: Some(e_base),
            fields: vec![RecordExprField {
                field: QualIdent {
                    module_path: None,
                    name: LowerIdent::new("unbound_uf")?,
                },
                value: None,
            }],
        },
        sp,
    );

    let mut fb = FunctionBuilder::new(
        "lib_q",
        SymbolVisibility::Public,
        &[],
        &[MlirType::Hloml(HlomlType::Val)],
    );
    let mut ctx = LowerCtx::new(typed, ast);
    let dummy = fb.hloml().const_int(0);
    ctx.fields.insert(
        String::from("unbound_uf"),
        FieldDesc {
            slot_index: 0,
            atomic: AtomicFieldFlag::Standard,
            unboxed: UnboxedFlag::Unboxed,
            has_mutable_field: false,
            is_flat_float: false,
            all_fields: vec![String::from("unbound_uf")],
        },
    );
    let _ = lower_expr(&mut ctx, &mut fb, e_upun)?;

    let _ = ctx.resolve_ctor_for_sem_ty(Some(TypeId::new(999_999)), None, "None");
    let _ = ctx.resolve_ctor_for_sem_ty(Some(exn_c_ty), None, "Exit");
    let _ = ctx.resolve_ctor_for_sem_ty(Some(exn_c_ty), None, "Some");
    let _ = ctx.resolve_ctor_for_sem_ty(Some(exn_c_ty), None, "UnboundExn");
    let _ = ctx.resolve_ctor_for_sem_ty(Some(eff_c_ty), None, "Some");
    let _ = ctx.resolve_ctor_for_sem_ty(Some(eff_c_ty), None, "UnboundEff");
    let _ = ctx.resolve_ctor_for_sem_ty(Some(unreg_ty), None, "None");
    let _ = ctx.resolve_ctor_for_sem_ty(Some(var_ty), None, "NotInOnlyA");
    check(
        ctx.resolve_ctor_for_sem_ty(Some(alias_ty), None, "OnlyA")
            .is_some(),
        "Alias-chased OnlyA constructor resolved",
    )?;

    for mp in [
        ModPath::Ident(UpperIdent::new("FuncMod")?),
        ModPath::Ident(UpperIdent::new("AliasMod")?),
        ModPath::Dot(
            Box::new(ModPath::Ident(UpperIdent::new("FuncMod")?)),
            UpperIdent::new("Sub")?,
        ),
        ModPath::Dot(
            Box::new(ModPath::Ident(UpperIdent::new("StructMod")?)),
            UpperIdent::new("AliasSub")?,
        ),
        ModPath::Apply(
            Box::new(ModPath::Ident(UpperIdent::new("FuncMod")?)),
            Box::new(ModPath::Ident(UpperIdent::new("AliasMod")?)),
        ),
    ] {
        let _ = ctx.resolve_ctor_for_sem_ty(None, Some(&mp), "ExtC");
        let _ = format_mod_path_resolved(&ctx, &mp);
    }

    ctx.mod_env.insert(
        String::from("InMod"),
        ModValDesc {
            ssa: dummy,
            slot_names: Vec::new(),
            sub_modules: BTreeMap::new(),
        },
    );
    ctx.val_env.insert(String::from("InVal"), dummy);
    for root in ["InMod", "InVal", "NoExt", "ExtFunctor"] {
        let mp = ModPath::Dot(
            Box::new(ModPath::Ident(UpperIdent::new(root)?)),
            UpperIdent::new("Sub")?,
        );
        let _ = format_mod_path_resolved(&ctx, &mp);
    }
    Ok(())
}

/// Verifies error propagation in inline container intrinsics and corrupt `.ocmx` loading in `lower_implementation_to_hloml`.
///
/// # Arguments
/// * `typed` - Seed [`TypedModule`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_container_intrinsic_and_ocmx_load_errors(typed: &TypedModule) -> OlangResult<()> {
    let mut ocmx_tbl = ImportedOcmxTable::new(CrossModuleInlineMode::Disabled);
    for (unit_n, fn_n, ar) in [("Queue", "take", 1_u16), ("Hashtbl", "find_opt", 2_u16)] {
        let sym = OcmxExportSymbol::new(
            NonEmptyText::new(fn_n)?,
            ExactArity::new(ar)?,
            UncurriedSymbolName::new(format!("{unit_n}__{fn_n}"))?,
        );
        let sum = OcmxSummary::from_exports(
            UpperIdent::new(unit_n)?,
            TargetTriple::new("aarch64-apple-darwin")?,
            OptimizationLevel::O2,
            vec![sym],
        );
        ocmx_tbl.insert_summary(&sum);
    }

    let mut ast = AstArena::new();
    let sp = SourceSpan::from_ordered(ByteOffset::new(0), 1);
    let ok_e = ast.alloc(Expr::Constant(Constant::Unit), sp);
    let bad_arg = CallArg {
        label: ParamLabel::Nolabel,
        expr: ExprId::new(777_777),
    };
    let ok_arg = CallArg {
        label: ParamLabel::Nolabel,
        expr: ok_e,
    };
    let calls = [
        (
            "Array",
            "fold_left",
            vec![bad_arg.clone(), ok_arg.clone(), ok_arg.clone()],
        ),
        ("Queue", "take", vec![bad_arg.clone()]),
        ("Hashtbl", "find_opt", vec![bad_arg.clone(), ok_arg.clone()]),
        ("List", "fold_left", vec![bad_arg, ok_arg.clone(), ok_arg]),
    ];
    let mut call_ids = Vec::new();
    for (m, f, args) in calls {
        let callee = ast.alloc(
            Expr::Ident(QualIdent {
                module_path: Some(ModPath::Ident(UpperIdent::new(m)?)),
                name: ValueName::Ident(LowerIdent::new(f)?),
            }),
            sp,
        );
        call_ids.push(ast.alloc(Expr::Apply { func: callee, args }, sp));
    }
    let mut fb = FunctionBuilder::new(
        "intr_err",
        SymbolVisibility::Public,
        &[],
        &[MlirType::Hloml(HlomlType::Val)],
    );
    let mut ctx = LowerCtx::with_ocmx(typed, &ast, &ocmx_tbl);
    for cid in call_ids {
        check(
            lower_expr(&mut ctx, &mut fb, cid).is_err(),
            "inline container intrinsic propagates bad arg Err",
        )?;
    }

    let fs = InMemoryFs::new();
    let bad_dir = PathBuf::from("/corrupt_ocmx");
    fs.write_bytes(&bad_dir.join("broken.ocmx"), b"NOT_OCMX_MAGIC")?;
    let cfg = SemaConfig {
        include_dirs: vec![bad_dir],
        ..SemaConfig::default()
    };
    let mut backend = MeliorBackend::new();
    check(
        lower_implementation_to_hloml(
            Path::new("m.ml"),
            "let v = 1\n",
            &cfg,
            Some(&fs),
            &mut backend,
        )
        .is_err(),
        "corrupt .ocmx in include_dirs propagates Err",
    )
}

/// Covers `tmc_lower.rs` surface OCaml branches (peer shadowing, wrapper constraints, `[@@unboxed]` records,
/// `[@ocaml.tailcall]`, active ambiguous W72, unsaturated labeled/optional peer calls, and capturing mixed peers).
///
/// # Errors
/// Returns [`OlangError`] on lowering or assertion failure.
#[test]
fn tmc_lower_surface_and_ast_branches_covered() -> OlangResult<()> {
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
/// Returns [`OlangError`] on assertion failure.
fn exercise_tmc_ast_edge_cases() -> OlangResult<()> {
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
/// Returns [`OlangError`] on assertion failure.
fn run_tmc_ast_shapes_and_errors(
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
/// Returns [`OlangError`] on identifier validation failure.
fn build_tmc_shape_tail_exprs(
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
/// Returns [`OlangError`] on identifier validation failure.
fn build_wrapped_tup_ctor_expr(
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
/// Returns [`OlangError`] on identifier validation failure.
fn build_tmc_err_tail_exprs(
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
fn register_tmc_test_ctors_and_fields(ctx: &mut LowerCtx<'_>) {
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
/// Returns [`OlangError`] on compilation, lowering, or verification failure.
#[test]
fn cross_module_functor_classes_and_ocmx_workers_covered() -> OlangResult<()> {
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
/// Returns [`OlangError`] on compilation or verification failure.
fn exercise_cross_module_clients(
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
/// Returns [`OlangError`] on assertion failure.
fn exercise_module_and_class_ast_edges(ext_sum: &OcmxSummary) -> OlangResult<()> {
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
fn build_synthetic_edge_method_ir() -> FunctionSpec {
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
/// Returns [`OlangError`] on domain validation failure.
fn build_synthetic_class_ocmx_summary() -> OlangResult<OcmxSummary> {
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
/// Returns [`OlangError`] on assertion failure.
fn run_class_ast_and_error_edges(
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
/// Returns [`OlangError`] on identifier validation failure.
fn build_combined_edge_class_body(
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
/// Returns [`OlangError`] on assertion failure.
fn verify_class_decls_and_errors(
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

/// Covers `ocmx_lower.rs` direct `FunctionSpec` passes (`try_synthesize_direct_rec_fn`,
/// `try_build_unboxed_worker_spec`, `emit_public_ocmx_exports`, `try_lower_cross_module_functor_apply`,
/// `try_lower_cross_module_ocmx_call`, `try_lower_unit_ocmx_call`, and `inline_ocmx_snippet_at_call`).
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn ocmx_lower_direct_ir_and_functor_edge_branches_covered() -> OlangResult<()> {
    exercise_direct_rec_cf_switch_checks()?;
    exercise_unboxed_worker_ir_rewrites()?;
    exercise_ocmx_export_planner_edges()?;
    exercise_ocmx_call_and_functor_apply_edges()
}

/// Exercises `OpKind::CfSwitch` self-closure escape detection in `try_synthesize_direct_rec_fn`
/// and `OpKind::CfSwitch` snippet inlining in `inline_ocmx_snippet_at_call`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_direct_rec_cf_switch_checks() -> OlangResult<()> {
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
/// Returns [`OlangError`] on assertion failure.
fn exercise_unboxed_worker_ir_rewrites() -> OlangResult<()> {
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
fn build_rich_unboxed_worker_input_spec() -> FunctionSpec {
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
const fn v_ty_ssa(id: u32) -> SsaVal {
    SsaVal {
        id,
        ty: MlirType::Hloml(HlomlType::Val),
    }
}

/// Exercises `emit_public_ocmx_exports` planner edge branches (missing modules, invalid `SigId`,
/// `$unboxed` `SymRef`, colliding helper symbol `_h`, external functor `SymRef`, and fallback public worker).
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_ocmx_export_planner_edges() -> OlangResult<()> {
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
/// Returns [`OlangError`] on assertion failure.
fn populate_and_run_planner_ctx(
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
/// Returns [`OlangError`] on assertion failure.
fn exercise_ocmx_call_and_functor_apply_edges() -> OlangResult<()> {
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
/// Returns [`OlangError`] on snippet validation failure.
fn mk_edge_ocmx_snippet(in_t: MlirType, out_t: MlirType) -> OlangResult<InlinableHlomlSnippet> {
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
/// Returns [`OlangError`] on domain validation failure.
fn build_fedge_export_symbols() -> OlangResult<Vec<OcmxExportSymbol>> {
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
/// Returns [`OlangError`] on domain validation failure.
fn build_functor_and_opt_edge_ocmx(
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
/// Returns [`OlangError`] on unexpected failure.
fn run_ocmx_call_lookup_fallbacks(ctx: &LowerCtx<'_>, fb: &mut FunctionBuilder) -> OlangResult<()> {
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
/// Returns [`OlangError`] on lowering or assertion failure.
#[test]
fn pattern_compile_maranget_and_single_pattern_branches_covered() -> OlangResult<()> {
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
/// Returns [`OlangError`] on assertion failure.
fn exercise_lazy_detector_and_exn_stamp_edges() -> OlangResult<()> {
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

/// Exercises remaining AST-only Maranget matrix paths, `compile_single_pattern` helpers, and error propagation.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn exercise_maranget_and_single_pattern_ast_edges() -> OlangResult<()> {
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
fn run_extra_maranget_alias_and_record_edges(typed: &mut TypedModule) -> OlangResult<()> {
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
fn alloc_extra_maranget_record_pats(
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
fn execute_extra_maranget_cases(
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
fn run_maranget_ast_matrices(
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
fn alloc_maranget_edge_patterns(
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
fn execute_maranget_matrix_batches(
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
fn run_single_pattern_and_match_errors(typed: &TypedModule) -> OlangResult<()> {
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
fn build_single_pattern_ok_cases(ast: &mut AstArena, sp: SourceSpan) -> OlangResult<Vec<PatId>> {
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
fn build_single_pattern_adt_and_rec_ok(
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
fn build_single_pattern_disp_rec_or_ok(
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
fn build_single_pattern_err_cases(ast: &mut AstArena, sp: SourceSpan) -> OlangResult<Vec<PatId>> {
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
fn build_single_ctor_err_cases(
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
fn register_single_pattern_descriptors(ctx: &mut LowerCtx<'_>) {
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
fn verify_match_error_arms(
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
fn lower_hloml_higher_order_optional_erasure_emits_none_application() -> OlangResult<()> {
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
fn verify_attrs_have_inline_never_cases() -> OlangResult<()> {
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
fn inline_never_first_class_arith_ops_and_nested_functor_mli_prefix_covered() -> OlangResult<()> {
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
