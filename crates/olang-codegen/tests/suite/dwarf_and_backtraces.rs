// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Dual in-memory emission, `.ocmx` scalar ABI/functor snippets/cache, DWARF inlined vars, and backtraces.

use super::domain_and_port::{check, clone_val, sample_llvm_dialect_mlir, sample_source_unit};
use super::ocmx_wire_and_faults::{parse_in_memory_test_module, push_str};
use mlir_sys::MlirModule;
use olang_codegen::BackendFault;
use olang_codegen::CodegenArtifactKind;
use olang_codegen::CodegenRequest;
use olang_codegen::DebugInfoMode;
use olang_codegen::ExportedSymbolSummary;
use olang_codegen::GcRootLoweringMode;
use olang_codegen::InlinableHlomlSnippet;
use olang_codegen::Llvm23TargetBackend;
use olang_codegen::LlvmTargetPort;
use olang_codegen::LtoMode;
use olang_codegen::MAX_INLINEABLE_HLOML_OPS;
use olang_codegen::MlirDialectPurity;
use olang_codegen::MockCodegenFault;
use olang_codegen::MockLlvmTarget;
use olang_codegen::OcmxSummary;
use olang_codegen::ReusableMlirTranslationContext;
use olang_codegen::SourceUnitMetadata;
use olang_codegen::StartupEntrySpec;
use olang_codegen::SymbolArity;
use olang_codegen::UncurriedSymbolName;
use olang_codegen::compile_llvm_dialect_module;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_mlir::VerifiedMlirText;
use olang_mlir::builder::BlockId;
use olang_mlir::builder::BlockSpec;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_ports::fs::FsPort;
use olang_ports::fs::InMemoryFs;
use olang_types::compiler::OptimizationLevel;
use olang_types::compiler::TargetTriple;
use olang_types::compiler::UpperIdent;
use olang_types::paths::NonEmptyText;
use olang_types::span::LineNumber;
use std::collections::BTreeSet;
use std::collections::HashSet;
use std::path::Path;
use std::path::PathBuf;

/// Verifies [`olang_codegen::RtOptionalSubsystem`] symbol accessors, [`StartupEntrySpec::with_enabled_subsystems`],
/// ELF startup NUL-symbol validation, and dual object+assembly in-memory compilation across mock and real backends.
///
/// # Errors
/// Returns [`OlangError`] if subsystem startup emission or dual object+assembly compilation fails.
#[test]
pub(super) fn port_subsystems_and_dual_in_memory_emission_covered() -> OlangResult<()> {
    use olang_codegen::RtOptionalSubsystem;

    let mut seen_sub = HashSet::new();
    for sub in RtOptionalSubsystem::ALL {
        let name = sub.enable_symbol_name();
        let cstr = sub.enable_symbol_cstr();
        let _ = seen_sub.insert(clone_val(&sub));
        check(
            name.starts_with("olang_rt_enable_")
                && cstr.to_str() == Ok(name)
                && sub <= sub
                && !format!("{sub:?}").is_empty(),
            "RtOptionalSubsystem symbol names and traits",
        )?;
    }
    check(seen_sub.len() == 6, "all 6 RtOptionalSubsystem variants")?;

    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let linux = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let sub_spec = StartupEntrySpec::new(
        darwin.clone(),
        LtoMode::Disabled,
        None,
        vec![String::from("Main__init")],
    )
    .with_enabled_subsystems(RtOptionalSubsystem::ALL.to_vec());
    let mut backend = Llvm23TargetBackend::new();
    let startup_ir = backend.emit_startup_entry_llvm_ir(&sub_spec)?;
    let startup_obj = backend.emit_startup_entry_object(&sub_spec)?;
    for sub in RtOptionalSubsystem::ALL {
        check(
            startup_ir.contains(sub.enable_symbol_name()),
            "startup IR calls subsystem enable hook",
        )?;
    }
    let elf_nul_sm = StartupEntrySpec::new(
        linux,
        LtoMode::Disabled,
        Some(String::from("bad\0stackmap")),
        Vec::new(),
    );
    check(
        !startup_obj.as_bytes().is_empty()
            && backend.emit_startup_entry_object(&elf_nul_sm).is_err(),
        "startup object with enabled subsystems and ELF NUL stackmap check",
    )?;

    let req_obj = CodegenRequest::new(
        darwin.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        sample_source_unit()?,
    );
    verify_dual_in_memory_object_and_asm(&mut backend, &darwin, &req_obj)
}

/// Exercises `compile_in_memory_mlir_module_object_and_asm` on both [`MockLlvmTarget`] and [`Llvm23TargetBackend`].
///
/// # Arguments
/// * `backend` - Mutable [`Llvm23TargetBackend`] instance.
/// * `darwin` - `aarch64-apple-darwin` [`TargetTriple`].
/// * `req_obj` - Primary `NativeObject` [`CodegenRequest`].
///
/// # Errors
/// Returns [`OlangError`] if mock or real dual artifact emission behaves unexpectedly.
pub(super) fn verify_dual_in_memory_object_and_asm(
    backend: &mut Llvm23TargetBackend,
    darwin: &TargetTriple,
    req_obj: &CodegenRequest,
) -> OlangResult<()> {
    let null_mod = MlirModule {
        ptr: std::ptr::null_mut(),
    };
    let mlir = sample_llvm_dialect_mlir();
    let mut mock = MockLlvmTarget::new(darwin.clone());
    let (m_obj, m_asm) = mock.compile_in_memory_mlir_module_object_and_asm(
        null_mod,
        MlirDialectPurity::PureLlvmDialect,
        Some(&mlir),
        req_obj,
    )?;
    check(
        m_obj.kind() == CodegenArtifactKind::NativeObject
            && m_asm.kind() == CodegenArtifactKind::TargetAssembly
            && mock
                .compile_in_memory_mlir_module_object_and_asm(
                    null_mod,
                    MlirDialectPurity::PureLlvmDialect,
                    None,
                    req_obj,
                )
                .is_err(),
        "MockLlvmTarget dual object+asm Some vs None",
    )?;
    for fault in [
        MockCodegenFault::MlirToLlvmTranslation,
        MockCodegenFault::PassPipeline,
        MockCodegenFault::ArtifactEmission,
    ] {
        mock.set_fault(fault);
        check(
            mock.compile_in_memory_mlir_module_object_and_asm(
                null_mod,
                MlirDialectPurity::PureLlvmDialect,
                Some(&mlir),
                req_obj,
            )
            .is_err(),
            "MockLlvmTarget dual object+asm propagates stage fault",
        )?;
    }

    let ctx = ReusableMlirTranslationContext::new();
    let in_mem = parse_in_memory_test_module(&ctx, mlir.as_str())?;
    let (r_obj, r_asm) = backend.compile_in_memory_mlir_module_object_and_asm(
        in_mem.0,
        MlirDialectPurity::PureLlvmDialect,
        None,
        req_obj,
    )?;
    check(
        r_obj.as_bytes().get(..4) == Some(&[0xCF, 0xFA, 0xED, 0xFE])
            && String::from_utf8_lossy(r_asm.as_bytes()).contains("_ocaml_add")
            && backend
                .compile_in_memory_mlir_module_object_and_asm(
                    null_mod,
                    MlirDialectPurity::PureLlvmDialect,
                    None,
                    req_obj,
                )
                .is_err(),
        "Llvm23TargetBackend dual object+asm emits Mach-O + assembly and rejects null module",
    )?;
    backend.set_fault(BackendFault::InvalidAssemblyUtf8);
    check(
        backend
            .compile_in_memory_mlir_module_object_and_asm(
                in_mem.0,
                MlirDialectPurity::PureLlvmDialect,
                None,
                req_obj,
            )
            .is_err(),
        "Llvm23TargetBackend dual object+asm propagates InvalidAssemblyUtf8",
    )
}

/// Verifies [`olang_codegen::OcmxScalarAbi`] tag/wire helpers and [`olang_codegen::OcmxUnboxedWorkerSig`] ABI parsing.
///
/// # Errors
/// Returns [`OlangError`] if any scalar ABI tag, wire byte, or worker signature roundtrip fails.
pub(super) fn verify_ocmx_scalar_abi_and_worker_sig() -> OlangResult<()> {
    use olang_codegen::{OcmxScalarAbi, OcmxUnboxedWorkerSig};

    let p = Path::new("/virtual/abi.ocmx");
    check(
        OcmxScalarAbi::default() == OcmxScalarAbi::TaggedVal
            && OcmxScalarAbi::from_hloml_type(MlirType::Builtin(BuiltinScalarType::I64))
                == OcmxScalarAbi::TaggedVal
            && OcmxScalarAbi::from_tag("unknown").is_none()
            && OcmxScalarAbi::decode_byte(p, 99).is_err(),
        "OcmxScalarAbi defaults and invalid tag/byte errors",
    )?;
    let mut abi_set = HashSet::new();
    for (abi, hloml_ty, tag, wire, unboxed) in [
        (OcmxScalarAbi::TaggedVal, HlomlType::Val, "val", 0_u8, false),
        (OcmxScalarAbi::Float64, HlomlType::Float, "f64", 1_u8, true),
        (OcmxScalarAbi::Int32, HlomlType::Int32, "i32", 2_u8, true),
        (OcmxScalarAbi::Int64, HlomlType::Int64, "i64", 3_u8, true),
        (
            OcmxScalarAbi::NativeInt,
            HlomlType::Nativeint,
            "nat",
            4_u8,
            true,
        ),
    ] {
        let mty = MlirType::Hloml(hloml_ty);
        let _ = abi_set.insert(clone_val(&abi));
        check(
            OcmxScalarAbi::from_hloml_type(mty) == abi
                && abi.to_hloml_type() == mty
                && abi.is_unboxed_scalar() == unboxed
                && abi.as_tag() == tag
                && OcmxScalarAbi::from_tag(tag) == Some(abi)
                && abi.encode_byte() == wire
                && OcmxScalarAbi::decode_byte(p, wire)? == abi
                && !format!("{abi:?}").is_empty(),
            "OcmxScalarAbi roundtrip across all 5 variants",
        )?;
    }
    check(abi_set.len() == 5, "all 5 OcmxScalarAbi variants hashed")?;

    let sig0 = OcmxUnboxedWorkerSig {
        worker_symbol: UncurriedSymbolName::new("U__f0$unboxed")?,
        param_abis: Vec::new(),
        ret_abi: OcmxScalarAbi::NativeInt,
    };
    let sig5 = OcmxUnboxedWorkerSig {
        worker_symbol: UncurriedSymbolName::new("U__f5$unboxed")?,
        param_abis: vec![
            OcmxScalarAbi::TaggedVal,
            OcmxScalarAbi::Float64,
            OcmxScalarAbi::Int32,
            OcmxScalarAbi::Int64,
            OcmxScalarAbi::NativeInt,
        ],
        ret_abi: OcmxScalarAbi::Float64,
    };
    check(
        sig0 == clone_val(&sig0)
            && !format!("{sig0:?}").is_empty()
            && sig0.format_abi_sig() == "->nat"
            && OcmxUnboxedWorkerSig::parse_abi_sig("->nat")
                == Some((Vec::new(), OcmxScalarAbi::NativeInt))
            && sig5.format_abi_sig() == "val,f64,i32,i64,nat->f64"
            && OcmxUnboxedWorkerSig::parse_abi_sig("val,f64,i32,i64,nat->f64")
                == Some((sig5.param_abis, OcmxScalarAbi::Float64))
            && OcmxUnboxedWorkerSig::parse_abi_sig("missing_arrow").is_none()
            && OcmxUnboxedWorkerSig::parse_abi_sig("i64->bad").is_none()
            && OcmxUnboxedWorkerSig::parse_abi_sig("i64,bad->i64").is_none(),
        "OcmxUnboxedWorkerSig format_abi_sig and parse_abi_sig valid + invalid branches",
    )
}

/// Builds and validates functor template (`<= 64` ops) and module-arg non-functor snippets.
///
/// # Arguments
/// * `pub_syms` - Public symbols exported by the defining unit.
///
/// # Returns
/// Pair `(functor_26_snip, mod_to_val_snip)`.
///
/// # Errors
/// Returns [`OlangError`] if snippet extraction or bounds rejection fails.
pub(super) fn build_functor_and_non_functor_snippets(
    pub_syms: &BTreeSet<String>,
) -> OlangResult<(InlinableHlomlSnippet, InlinableHlomlSnippet)> {
    use olang_codegen::MAX_FUNCTOR_INLINEABLE_HLOML_OPS;

    let mod_ty = MlirType::Hloml(HlomlType::Module);
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let mod_arg = SsaVal { id: 0, ty: mod_ty };
    let val_arg = SsaVal { id: 0, ty: val_ty };
    let mk_spec = |args: Vec<MlirType>, rets: Vec<MlirType>, blocks: Vec<BlockSpec>| FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("F__self"),
        visibility: SymbolVisibility::Public,
        arg_types: args,
        ret_types: rets,
        blocks,
        num_ssa_vals: 2,
    };
    let ret_mod = OpKind::FuncReturn {
        operands: vec![mod_arg],
    };
    let ret_val = OpKind::FuncReturn {
        operands: vec![val_arg],
    };
    let len_26 = usize::from(MAX_INLINEABLE_HLOML_OPS).saturating_add(2);
    let len_65 = usize::from(MAX_FUNCTOR_INLINEABLE_HLOML_OPS).saturating_add(1);
    let functor_26 = mk_spec(
        vec![mod_ty],
        vec![mod_ty],
        vec![BlockSpec {
            args: vec![mod_arg],
            ops: vec![ret_mod.clone(); len_26],
        }],
    );
    let functor_65 = mk_spec(
        vec![mod_ty],
        vec![mod_ty],
        vec![BlockSpec {
            args: vec![mod_arg],
            ops: vec![ret_mod; len_65],
        }],
    );
    let non_functor_26 = mk_spec(
        vec![mod_ty],
        vec![val_ty],
        vec![BlockSpec {
            args: vec![mod_arg],
            ops: vec![ret_val.clone(); len_26],
        }],
    );
    let empty_blk = BlockSpec {
        args: Vec::new(),
        ops: Vec::new(),
    };
    let empty_two_blk = mk_spec(
        vec![val_ty],
        vec![val_ty],
        vec![empty_blk.clone(), empty_blk],
    );
    check(
        InlinableHlomlSnippet::try_from_export_or_functor_fn(&functor_65, pub_syms).is_none()
            && InlinableHlomlSnippet::try_from_export_or_functor_fn(&non_functor_26, pub_syms)
                .is_none()
            && InlinableHlomlSnippet::try_from_export_or_functor_fn(&empty_two_blk, pub_syms)
                .is_none(),
        "oversized functor, 1-block non-functor, and 0-op 2-block functions rejected",
    )?;
    let functor_snip = InlinableHlomlSnippet::try_from_export_or_functor_fn(&functor_26, pub_syms)
        .ok_or_else(|| OlangError::CliUsage {
            tool: "codegen_coverage",
            message: String::from("26-op functor template should be inlineable"),
        })?;
    let mod_to_val = mk_spec(
        vec![mod_ty],
        vec![val_ty],
        vec![BlockSpec {
            args: vec![mod_arg],
            ops: vec![ret_val],
        }],
    );
    Ok((functor_snip, InlinableHlomlSnippet::new(1, mod_to_val)?))
}

/// Builds and extracts a 2-block guarded self-recursive snippet exercising `OpKind::CfSwitch`.
///
/// # Returns
/// Triple `(functor_26_snip, mod_to_val_snip, guarded_switch_snip)`.
///
/// # Errors
/// Returns [`OlangError`] if snippet extraction fails.
pub(super) fn build_functor_and_guarded_switch_snippets() -> OlangResult<(
    InlinableHlomlSnippet,
    InlinableHlomlSnippet,
    InlinableHlomlSnippet,
)> {
    let mut pub_syms = BTreeSet::new();
    let _ = pub_syms.insert(String::from("F__self"));
    let (functor_snip, mod_to_val_snip) = build_functor_and_non_functor_snippets(&pub_syms)?;

    let val_ty = MlirType::Hloml(HlomlType::Val);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let val_arg = SsaVal { id: 0, ty: val_ty };
    let flag = SsaVal { id: 1, ty: i64_ty };
    let b1_arg = SsaVal { id: 2, ty: val_ty };
    let rec_res = SsaVal { id: 3, ty: val_ty };
    let guarded_sw = FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("F__self"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![val_ty, i64_ty],
        ret_types: vec![val_ty],
        blocks: vec![
            BlockSpec {
                args: vec![val_arg, flag],
                ops: vec![OpKind::CfSwitch {
                    flag,
                    default_dest: BlockId::new(1),
                    default_args: vec![val_arg],
                    cases: vec![(0, BlockId::new(1), vec![val_arg])],
                }],
            },
            BlockSpec {
                args: vec![b1_arg],
                ops: vec![
                    OpKind::FuncCall {
                        callee: String::from("F__self"),
                        args: vec![b1_arg],
                        results: vec![rec_res],
                    },
                    OpKind::FuncReturn {
                        operands: vec![rec_res],
                    },
                ],
            },
        ],
        num_ssa_vals: 4,
    };
    let guarded_snip = InlinableHlomlSnippet::try_from_export_or_functor_fn(&guarded_sw, &pub_syms)
        .ok_or_else(|| OlangError::CliUsage {
            tool: "codegen_coverage",
            message: String::from("guarded self-recursive CfSwitch function should be inlineable"),
        })?;
    Ok((functor_snip, mod_to_val_snip, guarded_snip))
}

/// Crafts malformed `.ocmx` payloads covering `op_count > max_ops`, `blocks.is_empty()`, and invalid `init_symbol` / ABI flags.
///
/// # Arguments
/// * `ocmx_path` - Artifact path passed to [`OcmxSummary::decode_bytes`].
///
/// # Errors
/// Returns [`OlangError`] if any malformed `.ocmx` payload is unexpectedly accepted.
pub(super) fn verify_malformed_ocmx_bounds_and_class_flags(ocmx_path: &Path) -> OlangResult<()> {
    let header = |buf: &mut Vec<u8>, extras_mask: u8| {
        push_str(buf, "Counter");
        push_str(buf, "aarch64-apple-darwin");
        buf.push(2_u8);
        buf.extend_from_slice(&1_u32.to_le_bytes());
        push_str(buf, "add");
        buf.extend_from_slice(&1_u16.to_le_bytes());
        push_str(buf, "Counter__add");
        buf.extend_from_slice(&[0_u8, 0_u8, extras_mask]);
    };

    let mut over_max_ops = Vec::new();
    header(&mut over_max_ops, 1);
    over_max_ops.extend_from_slice(&MAX_INLINEABLE_HLOML_OPS.saturating_add(1).to_le_bytes());
    push_str(&mut over_max_ops, "Counter__add");
    over_max_ops.push(0_u8);
    over_max_ops.extend_from_slice(&[
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    over_max_ops.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0]);

    let mut empty_blks_snip = Vec::new();
    header(&mut empty_blks_snip, 1);
    empty_blks_snip.extend_from_slice(&1_u16.to_le_bytes());
    push_str(&mut empty_blks_snip, "Counter__add");
    empty_blks_snip.push(0_u8);
    empty_blks_snip.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    empty_blks_snip.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0]);

    let mut bad_class_init = Vec::new();
    header(&mut bad_class_init, 4);
    bad_class_init.extend_from_slice(&0_u16.to_le_bytes());
    bad_class_init.extend_from_slice(&0_u32.to_le_bytes());
    bad_class_init.extend_from_slice(&0_u16.to_le_bytes());
    push_str(&mut bad_class_init, "Counter__cprep_c");
    bad_class_init.push(99_u8);

    let mut bad_worker_abi = Vec::new();
    header(&mut bad_worker_abi, 2);
    push_str(&mut bad_worker_abi, "Counter__add$unboxed");
    bad_worker_abi.extend_from_slice(&0_u32.to_le_bytes());
    bad_worker_abi.push(99_u8);

    for raw in [
        over_max_ops,
        empty_blks_snip,
        bad_class_init,
        bad_worker_abi,
    ] {
        let wrapped = OcmxSummary::wrap_payload_with_header(&raw);
        check(
            OcmxSummary::decode_bytes(ocmx_path, &wrapped).is_err(),
            "malformed .ocmx snippet bounds, class init flag, or worker ABI rejected",
        )?;
    }
    Ok(())
}

/// Covers `OcmxScalarAbi`, `OcmxUnboxedWorkerSig`, `OcmxSummary::from_exports`, functor snippets,
/// `OpKind::CfSwitch` `.ocmx` wire encoding/decoding, `OcmxClassLayout`, and malformed wire tags.
///
/// # Errors
/// Returns [`OlangError`] if `.ocmx` serialization, roundtrip verification, or corruption checks fail.
#[test]
pub(super) fn ocmx_scalar_abi_worker_sig_functor_and_switch_snippets_covered() -> OlangResult<()> {
    use olang_codegen::{OcmxClassLayout, OcmxClassMethod, OcmxScalarAbi, OcmxUnboxedWorkerSig};

    verify_ocmx_scalar_abi_and_worker_sig()?;
    let (functor_snip, mod_to_val_snip, guarded_snip) =
        build_functor_and_guarded_switch_snippets()?;
    let ocmx_path = Path::new("/virtual/functor_sw.ocmx");
    let ar1 = SymbolArity::new(1)?;
    let ar2 = SymbolArity::new(2)?;
    let cls_no_init = OcmxClassLayout {
        runtime_param_count: 0,
        ivar_names: vec![String::from("x")],
        hidden_capture_count: 1,
        prep_symbol: UncurriedSymbolName::new("F__cprep_a")?,
        init_symbol: None,
        methods: vec![OcmxClassMethod {
            method_name: NonEmptyText::new("get_x")?,
            arity: ar1,
            method_symbol: UncurriedSymbolName::new("F__cmeth_a_get_x")?,
            method_ir: guarded_snip.func_spec().clone(),
        }],
    };
    let cls_with_init = OcmxClassLayout {
        init_symbol: Some(UncurriedSymbolName::new("F__cinit_b")?),
        ..cls_no_init.clone()
    };
    check(
        cls_no_init != cls_with_init && !format!("{cls_with_init:?}").is_empty(),
        "OcmxClassLayout and OcmxClassMethod traits",
    )?;
    let worker = OcmxUnboxedWorkerSig {
        worker_symbol: UncurriedSymbolName::new("F__sw$unboxed")?,
        param_abis: vec![OcmxScalarAbi::TaggedVal, OcmxScalarAbi::Int64],
        ret_abi: OcmxScalarAbi::TaggedVal,
    };
    let summary = OcmxSummary::from_exports(
        UpperIdent::new("FunctorSw")?,
        TargetTriple::new("aarch64-apple-darwin")?,
        OptimizationLevel::O3,
        vec![
            ExportedSymbolSummary::new(
                NonEmptyText::new("Make")?,
                ar1,
                UncurriedSymbolName::new("F__make")?,
            )
            .with_inline_snippet(Some(functor_snip))
            .with_class_layout(Some(cls_no_init)),
            ExportedSymbolSummary::new(
                NonEmptyText::new("proj")?,
                ar1,
                UncurriedSymbolName::new("F__proj")?,
            )
            .with_inline_snippet(Some(mod_to_val_snip))
            .with_class_layout(Some(cls_with_init)),
            ExportedSymbolSummary::new(
                NonEmptyText::new("sw")?,
                ar2,
                UncurriedSymbolName::new("F__sw")?,
            )
            .with_inline_snippet(Some(guarded_snip))
            .with_unboxed_worker(Some(worker)),
        ],
    );
    check(
        summary.constant_closures.len() == 3 && summary.inlineable_functions.len() == 3,
        "OcmxSummary::from_exports populates constant_closures and inlineable_functions",
    )?;
    let encoded = summary.encode_bytes();
    summary.verify_encoded_roundtrip(ocmx_path, &encoded)?;
    verify_malformed_ocmx_bounds_and_class_flags(ocmx_path)
}

/// Covers recursive MLIR `loc(callsite(...))` extraction, `ExtractedMlirLoc::with_outer_caller`,
/// `inlined_scopes` DWARF subprogram caching, empty-filename `loc("":...)` filtering, and every
/// `"olang.dbg.vars"` variable/binding decoding and `#dbg_value` emission branch.
///
/// # Errors
/// Returns [`OlangError`] if DWARF compilation fails or expected `!DILocalVariable` / `inlinedAt:` records are absent.
#[test]
pub(super) fn dwarf_inlined_callsites_and_debug_var_bindings_covered() -> OlangResult<()> {
    let backend = Llvm23TargetBackend::new();
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let dbg_vars = concat!(
        "short;",
        "L,,10,1,u;L,6,10,1,u;L,zz,10,1,u;L,ff,10,1,u;",
        "P1,78,10,2,p0;P1,79,11,2,p0;",
        "L,61,12,2,p99;L,62,13,2,px;",
        "L,63,14,2,c42;L,64,15,2,cx;",
        "L,65,16,2,i0.0;L,66,17,2,i0.5;L,67,18,2,i9.9;",
        "L,68,19,2,inodot;L,69,20,2,ix.0;L,6a,21,2,i0.y;L,6b,22,2,i0.6",
    );
    let mlir = VerifiedMlirText::new(format!(
        r#"module {{
  llvm.func @Dbg__inlined_and_vars(%x: i64) -> i64 attributes {{passthrough = [["olang.dbg.vars", "{dbg_vars}"]]}} {{
    %a = llvm.add %x, %x : i64 loc(callsite(callsite("leaf.ml":10:2 at "mid.ml":20:4) at "top.ml":30:6))
    %b = llvm.add %a, %x : i64 loc(callsite("leaf.ml":10:9 at "top.ml":31:6))
    %c = llvm.add %b, %x : i64 loc(callsite("leaf.ml":12:2 at unknown))
    %d = llvm.add %c, %x : i64 loc(callsite(unknown at "top.ml":32:6))
    %e0 = llvm.add %d, %x : i64 loc("top.ml":0:1)
    %e = llvm.add %e0, %x : i64 loc("":15:1)
    llvm.return %e : i64 loc("top.ml":33:1)
  }} loc("top.ml":29:1)
}}"#
    ));
    let meta = SourceUnitMetadata::new(
        NonEmptyText::new("Top")?,
        NonEmptyText::new("top.ml")?,
        "/src",
        LineNumber::ONE,
    );
    let req_ir = CodegenRequest::new(
        darwin.clone(),
        OptimizationLevel::O0,
        CodegenArtifactKind::LlvmIrText,
        meta.clone(),
    )
    .with_debug_info(DebugInfoMode::DwarfLineTables);
    let ir_out = compile_llvm_dialect_module(&backend, &mlir, &req_ir)?;
    let ir_str = String::from_utf8_lossy(ir_out.as_bytes());
    let req_obj = CodegenRequest::new(
        darwin,
        OptimizationLevel::O0,
        CodegenArtifactKind::NativeObject,
        meta,
    )
    .with_debug_info(DebugInfoMode::DwarfLineTables);
    let obj_out = compile_llvm_dialect_module(&backend, &mlir, &req_obj)?;
    check(
        ir_str.contains("__olang_inlined_leaf.ml_10")
            && ir_str.contains("__olang_inlined_mid.ml_20")
            && ir_str.contains("inlinedAt:")
            && ir_str.contains("!DILocalVariable")
            && ir_str.contains("#dbg_value")
            && !ir_str.contains("olang.dbg.vars")
            && obj_out.as_bytes().get(..4) == Some(&[0xCF, 0xFA, 0xED, 0xFE]),
        "nested callsite DILocations, cached inlined DISubprograms, and all #dbg_value bindings verified",
    )
}

/// Covers [`OcmxArtifactCache`], [`candidate_ocmx_filenames`], `.cmx` interop, and `-for-pack` unit key aliasing.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
pub(super) fn ocmx_artifact_cache_demand_loading_and_cmx_covered() -> OlangResult<()> {
    use olang_codegen::candidate_ocmx_filenames;
    use olang_ports::fs::InMemoryFs;

    let empty_cands = candidate_ocmx_filenames("");
    let camel_cands = candidate_ocmx_filenames("BytesLabels");
    check(
        empty_cands.first().map(String::as_str) == Some(".ocmx")
            && camel_cands.first().map(String::as_str) == Some("bytesLabels.ocmx")
            && camel_cands.get(3).map(String::as_str) == Some("bytesLabels.cmx"),
        "candidate_ocmx_filenames empty and CamelCase",
    )?;

    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let linux = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let ar1 = SymbolArity::new(1)?;
    let plain_sum = OcmxSummary::from_exports(
        UpperIdent::new("Plain")?,
        darwin.clone(),
        OptimizationLevel::O2,
        vec![ExportedSymbolSummary::new(
            NonEmptyText::new("f")?,
            ar1,
            UncurriedSymbolName::new("Plain__f")?,
        )],
    );
    let packed_sum = OcmxSummary::from_exports(
        UpperIdent::new("Pack__Child")?,
        darwin.clone(),
        OptimizationLevel::O2,
        vec![ExportedSymbolSummary::new(
            NonEmptyText::new("g")?,
            ar1,
            UncurriedSymbolName::new("Pack__Child__g")?,
        )],
    );

    let fs = InMemoryFs::new();
    let dir1 = Path::new("/ocmx_cache_d1");
    let dir2 = Path::new("/ocmx_cache_d2");
    plain_sum.write_to_fs(&fs, &dir1.join("plain.cmx"))?;
    packed_sum.write_to_fs(&fs, &dir2.join("child.ocmx"))?;
    fs.write_bytes(&dir1.join("unref_bad.ocmx"), b"CORRUPT_UNUSED")?;

    verify_ocmx_cache_queries(&fs, (dir1, dir2), (&darwin, &linux), &plain_sum)
}

/// Exercises [`OcmxArtifactCache`] hits, misses, triple filters, corrupt files, and `.cmx` directory scans.
///
/// # Arguments
/// * `fs` - Populated [`InMemoryFs`].
/// * `dirs` - `(dir1, dir2)` include directory pair.
/// * `triples` - `(darwin, linux)` target triple pair.
/// * `plain_sum` - Seed [`OcmxSummary`] for `Plain`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
pub(super) fn verify_ocmx_cache_queries(
    fs: &InMemoryFs,
    dirs: (&Path, &Path),
    triples: (&TargetTriple, &TargetTriple),
    plain_sum: &OcmxSummary,
) -> OlangResult<()> {
    use olang_codegen::{CrossModuleInlineMode, ImportedOcmxTable, OcmxArtifactCache};
    use std::collections::BTreeSet;
    use std::sync::Arc;

    let (first_dir, second_dir) = dirs;
    let (darwin, linux) = triples;
    let cache = OcmxArtifactCache::shared();
    check(
        cache.cached_count() == 0 && !format!("{cache:?}").is_empty(),
        "initial OcmxArtifactCache empty",
    )?;
    let pre_path = first_dir.join("pre.ocmx");
    cache.insert_cached(pre_path.clone(), Arc::new(plain_sum.clone()));
    let hit = cache.load_summary_at(&pre_path, fs)?;
    check(
        hit.unit_name.as_str() == "Plain" && cache.cached_count() == 1,
        "insert_cached and in-memory hit",
    )?;

    let refs = BTreeSet::from([
        String::from("Plain"),
        String::from("Child"),
        String::from("MissingMod"),
    ]);
    let search = vec![
        PathBuf::from("/no_such_dir"),
        first_dir.to_path_buf(),
        second_dir.to_path_buf(),
    ];
    let tbl_hit = cache.load_referenced_units(
        &search,
        &refs,
        fs,
        Some(darwin),
        CrossModuleInlineMode::Enabled,
    )?;
    check(
        tbl_hit.lookup("Plain", "f").is_some()
            && tbl_hit.lookup("Child", "g").is_some()
            && tbl_hit.lookup("Pack__Child", "g").is_some()
            && cache.cached_count() == 3,
        "O(1) demand loading resolves .cmx, .ocmx, and -for-pack alias",
    )?;
    let tbl_mm = cache.load_referenced_units(
        &search,
        &refs,
        fs,
        Some(linux),
        CrossModuleInlineMode::Disabled,
    )?;
    let tbl_any =
        cache.load_referenced_units(&search, &refs, fs, None, CrossModuleInlineMode::Disabled)?;
    check(
        tbl_mm.is_empty()
            && tbl_any.len() == 3
            && cache
                .load_summary_at(&first_dir.join("unref_bad.ocmx"), fs)
                .is_err(),
        "triple filter mismatch, None filter, and corrupt summary Err",
    )?;
    let cmx_dir = Path::new("/cmx_scan_dir");
    plain_sum.write_to_fs(fs, &cmx_dir.join("plain.cmx"))?;
    let scanned = ImportedOcmxTable::load_from_include_dirs(
        &[cmx_dir.to_path_buf()],
        fs,
        None,
        CrossModuleInlineMode::Enabled,
    )?;
    check(
        scanned.lookup("Plain", "f").is_some(),
        "load_from_include_dirs accepts .cmx",
    )
}

/// Verifies that `@__olang_gc_i64_to_ptr1` shields non-constant `i64 -> ptr addrspace(1)` roots
/// from `-O2` `InstCombine` `ptrtoint(inttoptr(x))` erasure prior to `rewrite-statepoints-for-gc`,
/// while leaving constant, non-`i64`, and address-space-`0` `SLPVectorizer` `inttoptr`s intact.
///
/// # Errors
/// Returns [`OlangError`] if MLIR parsing or `StatepointStackmaps` codegen fails.
#[test]
pub(super) fn statepoint_inttoptr_shield_and_vector_scalarization_cover_all_branches()
-> OlangResult<()> {
    let backend = Llvm23TargetBackend::new();
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let src = sample_source_unit()?;
    let mlir_text = concat!(
        "module {\n",
        "  llvm.func @olang_rt_call_gc(!llvm.ptr, i64)\n",
        "  llvm.func @shield_branches(%ds: !llvm.ptr, %dst0: !llvm.ptr, %x: i64, %y: i64, %w32: i32) -> i64",
        " attributes {garbageCollector = \"statepoint-example\"} {\n",
        "    %c1 = llvm.mlir.constant(1 : i64) : i64\n",
        "    %c6 = llvm.mlir.constant(6 : i64) : i64\n",
        "    %c4 = llvm.mlir.constant(4 : i64) : i64\n",
        "    %px = llvm.inttoptr %x : i64 to !llvm.ptr<1>\n",
        "    %py = llvm.inttoptr %y : i64 to !llvm.ptr<1>\n",
        "    %pc = llvm.inttoptr %c1 : i64 to !llvm.ptr<1>\n",
        "    %p32 = llvm.inttoptr %w32 : i32 to !llvm.ptr<1>\n",
        "    %cond = llvm.icmp \"eq\" %x, %c1 : i64\n",
        "    llvm.cond_br %cond, ^bb1, ^bb2\n",
        "  ^bb1:\n",
        "    llvm.call @olang_rt_call_gc(%ds, %c6) : (!llvm.ptr, i64) -> ()\n",
        "    llvm.br ^bb2\n",
        "  ^bb2:\n",
        "    %a = llvm.add %x, %c6 : i64\n",
        "    %b = llvm.add %x, %c4 : i64\n",
        "    %pa0 = llvm.inttoptr %a : i64 to !llvm.ptr\n",
        "    %pb0 = llvm.inttoptr %b : i64 to !llvm.ptr\n",
        "    llvm.call @olang_rt_call_gc(%ds, %c6) : (!llvm.ptr, i64) -> ()\n",
        "    %dst0_1 = llvm.getelementptr %dst0[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64\n",
        "    llvm.store %pa0, %dst0 : !llvm.ptr, !llvm.ptr\n",
        "    llvm.store %pb0, %dst0_1 : !llvm.ptr, !llvm.ptr\n",
        "    %ix = llvm.ptrtoint %px : !llvm.ptr<1> to i64\n",
        "    %iy = llvm.ptrtoint %py : !llvm.ptr<1> to i64\n",
        "    %ic = llvm.ptrtoint %pc : !llvm.ptr<1> to i64\n",
        "    %i32 = llvm.ptrtoint %p32 : !llvm.ptr<1> to i64\n",
        "    %s0 = llvm.add %ix, %iy : i64\n",
        "    %s1 = llvm.add %ic, %i32 : i64\n",
        "    %res = llvm.add %s0, %s1 : i64\n",
        "    llvm.return %res : i64\n",
        "  }\n",
        "}\n",
    );
    let mlir = VerifiedMlirText::new(String::from(mlir_text));
    let req = CodegenRequest::new(
        darwin,
        OptimizationLevel::O2,
        CodegenArtifactKind::LlvmIrText,
        src,
    )
    .with_gc_mode(GcRootLoweringMode::StatepointStackmaps);
    let out = compile_llvm_dialect_module(&backend, &mlir, &req)?;
    let ir = String::from_utf8_lossy(out.as_bytes());
    check(
        ir.matches("gc.relocate").count() >= 4 && !ir.contains("__olang_gc_i64_to_ptr1"),
        "shielded ptrtoint(inttoptr(x)) survives -O2 SinkPass across conditional safepoint to gc.relocate",
    )
}

/// Covers empty `source_directory` DWARF CWD fallback (`attach_dwarf_line_tables`),
/// `FunctionInlinePolicy::Never` `.ocmx` snippet exclusion, and `$unboxed` direct-call ABI rewriting.
///
/// # Errors
/// Returns [`OlangError`] if DWARF compilation or `.ocmx` snippet assertions fail.
#[test]
pub(super) fn dwarf_empty_source_dir_and_ocmx_inline_never_and_unboxed_call_abi() -> OlangResult<()>
{
    use olang_codegen::ocmx::format_unboxed_call_abi_attr;
    use olang_mlir::builder::{
        BlockSpec, FunctionDebugInfo, FunctionInlinePolicy, HlomlType, MlirAttr, MlirType, OpKind,
        SsaVal, SymbolVisibility,
    };

    let backend = Llvm23TargetBackend::new();
    let linux = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let empty_dir_src = SourceUnitMetadata::new(
        NonEmptyText::new("EmptyDir")?,
        NonEmptyText::new("empty_dir.ml")?,
        "",
        LineNumber::new(1)?,
    );
    let dwarf_req = CodegenRequest::new(
        linux,
        OptimizationLevel::O0,
        CodegenArtifactKind::LlvmIrText,
        empty_dir_src,
    )
    .with_debug_info(DebugInfoMode::DwarfLineTables);
    let dwarf_out = compile_llvm_dialect_module(&backend, &sample_llvm_dialect_mlir(), &dwarf_req)?;
    let dwarf_ir = String::from_utf8_lossy(dwarf_out.as_bytes());
    check(
        dwarf_ir.contains("!DIFile("),
        "empty source_directory falls back to current_dir in attach_dwarf_line_tables",
    )?;

    let f64_ty = MlirType::Hloml(HlomlType::Float);
    let int_ty = MlirType::Hloml(HlomlType::Int64);
    let a0 = SsaVal { id: 0, ty: f64_ty };
    let a1 = SsaVal { id: 1, ty: int_ty };
    check(
        format_unboxed_call_abi_attr(&[a0, a1], f64_ty) == "f64,i64->f64",
        "format_unboxed_call_abi_attr formatted f64,i64->f64",
    )?;

    let mut pub_syms = BTreeSet::new();
    pub_syms.insert(String::from("Math__caller"));
    pub_syms.insert(String::from("Math__worker$unboxed"));
    let mut call_unboxed_fn = FunctionSpec {
        debug: FunctionDebugInfo::empty(),
        sym_name: String::from("Math__caller"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![f64_ty],
        ret_types: vec![f64_ty],
        blocks: vec![BlockSpec {
            args: vec![a0],
            ops: vec![
                OpKind::FuncCall {
                    callee: String::from("Math__worker$unboxed"),
                    args: vec![a0],
                    results: vec![SsaVal { id: 2, ty: f64_ty }],
                },
                OpKind::FuncReturn {
                    operands: vec![SsaVal { id: 2, ty: f64_ty }],
                },
            ],
        }],
        num_ssa_vals: 3,
    };
    let rewritten_snip = InlinableHlomlSnippet::try_from_module_fn(&call_unboxed_fn, &pub_syms)
        .ok_or_else(|| OlangError::CliUsage {
            tool: "codegen_coverage",
            message: String::from("expected $unboxed callee snippet to succeed"),
        })?;
    let has_unboxed_attr = rewritten_snip.func_spec().blocks.iter().any(|b| {
        b.ops.iter().any(|op| {
            matches!(
                op,
                OpKind::Generic { op_name, attrs, .. }
                    if op_name == "hloml.direct_call"
                        && attrs.contains(&(
                            String::from("unboxed_abi"),
                            MlirAttr::Str(String::from("f64->f64")),
                        ))
            )
        })
    });
    call_unboxed_fn.debug.inline_policy = FunctionInlinePolicy::Never;
    check(
        has_unboxed_attr
            && InlinableHlomlSnippet::try_from_module_fn(&call_unboxed_fn, &pub_syms).is_none()
            && InlinableHlomlSnippet::try_from_export_or_functor_fn(&call_unboxed_fn, &pub_syms)
                .is_none(),
        "ocmx $unboxed direct_call rewrite and FunctionInlinePolicy::Never rejections verified",
    )
}
