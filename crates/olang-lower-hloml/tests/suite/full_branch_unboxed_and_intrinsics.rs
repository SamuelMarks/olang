// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! WASM FFI, unboxed type depth, class free-var scanner, and LowerCtx helper branch coverage.

use olang_codegen::CrossModuleInlineMode;
use olang_codegen::ExactArity;
use olang_codegen::ImportedOcmxTable;
use olang_codegen::OcmxExportSymbol;
use olang_codegen::OcmxSummary;
use olang_codegen::UncurriedSymbolName;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_error::warnings::OcamlWarningNumber;
use olang_lower_hloml::FieldDesc;
use olang_lower_hloml::LowerCtx;
use olang_lower_hloml::WasmAbiValueKind;
use olang_lower_hloml::closure_lower::collect_free_vars_expr;
use olang_lower_hloml::format_mod_path_resolved;
use olang_lower_hloml::lower_expr;
use olang_lower_hloml::lower_implementation_to_hloml;
use olang_lower_hloml::lower_type_id;
use olang_lower_hloml::lower_typed_module_with_ocmx;
use olang_lower_hloml::module_object_lower::ModValDesc;
use olang_lower_hloml::value_name_str;
use olang_lower_hloml::wasm_ffi::classify_sem_type_wasm_kind;
use olang_mlir::MeliorBackend;
use olang_mlir::MlirEngine;
use olang_mlir::Unregistered;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirOpLocation;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::SymbolVisibility;
use olang_ports::fs::FsPort;
use olang_ports::fs::InMemoryFs;
use olang_sema::SemaConfig;
use olang_sema::TypedModule;
use olang_sema::check_implementation;
use olang_sema::emit_verified_cmi;
use olang_sema::types::AtomicFieldFlag;
use olang_sema::types::CtorInfo;
use olang_sema::types::CtorPayload;
use olang_sema::types::FieldInfo;
use olang_sema::types::GadtFlag;
use olang_sema::types::ModuleSigBody;
use olang_sema::types::PrimTy;
use olang_sema::types::SemFunctorParam;
use olang_sema::types::SemSig;
use olang_sema::types::SemTypeKind;
use olang_sema::types::SigModuleEntry;
use olang_sema::types::Ty;
use olang_sema::types::TypeArena;
use olang_sema::types::TypeDeclInfo;
use olang_sema::types::TypeId;
use olang_sema::types::UnboxedFlag;
use olang_sema::types::builtin_stamps;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::AttrPayload;
use olang_syntax::ast::AttrStyle;
use olang_syntax::ast::Attribute;
use olang_syntax::ast::CallArg;
use olang_syntax::ast::ClassExpr;
use olang_syntax::ast::ClassField;
use olang_syntax::ast::Constant;
use olang_syntax::ast::CustomIndexOp;
use olang_syntax::ast::Expr;
use olang_syntax::ast::FuncParam;
use olang_syntax::ast::FunctionExpr;
use olang_syntax::ast::IndexBracket;
use olang_syntax::ast::IndexOpAccess;
use olang_syntax::ast::IndexOpArity;
use olang_syntax::ast::InjectivityFlag;
use olang_syntax::ast::LetBinding;
use olang_syntax::ast::MatchArm;
use olang_syntax::ast::MatchRhs;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::MutableFlag;
use olang_syntax::ast::ObjectBody;
use olang_syntax::ast::OverrideFlag;
use olang_syntax::ast::ParamLabel;
use olang_syntax::ast::Pattern;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::QualIdent;
use olang_syntax::ast::RecFlag;
use olang_syntax::ast::RecordExprField;
use olang_syntax::ast::ValueName;
use olang_syntax::ast::Variance;
use olang_syntax::ast::VirtualFlag;
use olang_syntax::lexer::IntSuffix;
use olang_types::compiler::AttrName;
use olang_types::compiler::ClassExprId;
use olang_types::compiler::ClassTypeId;
use olang_types::compiler::ExprId;
use olang_types::compiler::LabelIdent;
use olang_types::compiler::LowerIdent;
use olang_types::compiler::OperatorIdent;
use olang_types::compiler::OptimizationLevel;
use olang_types::compiler::PatId;
use olang_types::compiler::StampId;
use olang_types::compiler::TargetTriple;
use olang_types::compiler::TypeLevel;
use olang_types::compiler::UpperIdent;
use olang_types::paths::NonEmptyText;
use olang_types::span::ByteOffset;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::path::Path;
use std::path::PathBuf;

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` predicate.
/// * `msg` - Diagnostic message on failure.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
pub(super) fn lower_ml(src: &str) -> OlangResult<String> {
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
pub(super) fn compile_unit(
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
pub(super) fn mk_field_info(
    name: &str,
    owner: StampId,
    field_ty: TypeId,
    slot_index: usize,
) -> FieldInfo {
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
pub(super) fn mk_ctor_info(
    name: &str,
    owner: StampId,
    payload: CtorPayload,
    runtime_tag: u16,
) -> CtorInfo {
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
pub(super) fn wasm_ffi_and_unboxed_type_depth_branches_covered() -> OlangResult<()> {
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
pub(super) fn exercise_unboxed_fallbacks_and_cycles(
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
pub(super) fn exercise_cyclic_and_poly_unboxed_depth(
    arena: &mut TypeArena,
    f_ty: TypeId,
) -> OlangResult<()> {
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
pub(super) fn closure_lower_class_free_vars_and_error_paths_covered() -> OlangResult<()> {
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
pub(super) fn exercise_class_expr_free_var_scanner() -> OlangResult<()> {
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
pub(super) fn finish_class_expr_free_var_checks(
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
pub(super) fn verify_class_free_var_error_handles(
    ast: &mut AstArena,
    sp: SourceSpan,
) -> OlangResult<()> {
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
pub(super) fn mk_fatal_w71_expr(ast: &mut AstArena, sp: SourceSpan) -> OlangResult<ExprId> {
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
pub(super) fn exercise_closure_and_let_error_propagation() -> OlangResult<()> {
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
pub(super) fn lib_ctx_helpers_ctor_resolution_and_mod_paths_covered() -> OlangResult<()> {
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
pub(super) fn exercise_resolve_ctor_and_mod_path_edges(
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
pub(super) fn setup_static_mod_sigs_in_typed(typed: &mut TypedModule) -> OlangResult<()> {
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
pub(super) fn verify_ctor_and_format_mod_path_queries(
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
pub(super) fn exercise_container_intrinsic_and_ocmx_load_errors(
    typed: &TypedModule,
) -> OlangResult<()> {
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
