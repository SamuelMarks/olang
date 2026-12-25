// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `.ocmx` SHA-256 wire roundtrip, malformed tag faults, snippet purity, and context pool caching.

use super::domain_and_port::{
    check, clone_val, sample_llvm_dialect_mlir, sample_ocmx_summary, sample_rich_snippet_spec,
    sample_source_unit,
};
use mlir_sys::MlirModule;
use mlir_sys::MlirStringRef;
use mlir_sys::mlirModuleCreateParse;
use mlir_sys::mlirModuleDestroy;
use olang_codegen::BackendFault;
use olang_codegen::CodegenArtifactKind;
use olang_codegen::CodegenRequest;
use olang_codegen::CrossModuleInlineMode;
use olang_codegen::DirectCallAbi;
use olang_codegen::ImportedOcmxTable;
use olang_codegen::InlinableHlomlSnippet;
use olang_codegen::Llvm23TargetBackend;
use olang_codegen::LlvmTargetPort;
use olang_codegen::MAX_INLINEABLE_HLOML_OPS;
use olang_codegen::MlirDialectPurity;
use olang_codegen::MockCodegenFault;
use olang_codegen::MockLlvmTarget;
use olang_codegen::OCMX_MAGIC;
use olang_codegen::OcmxSummary;
use olang_codegen::PurityFlag;
use olang_codegen::ReusableMlirTranslationContext;
use olang_codegen::SymbolArity;
use olang_codegen::UncurriedSymbolName;
use olang_codegen::classify_hloml_fn_purity;
use olang_codegen::compile_llvm_dialect_module;
use olang_codegen::sha256_payload;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_mlir::VerifiedMlirText;
use olang_mlir::builder::BlockId;
use olang_mlir::builder::BlockSpec;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_ports::fs::FsPort;
use olang_ports::fs::InMemoryFs;
use olang_types::compiler::OptimizationLevel;
use olang_types::compiler::TargetTriple;
use olang_types::compiler::UpperIdent;
use std::collections::BTreeSet;
use std::collections::HashSet;
use std::ffi::c_char;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Barrier;

/// Verifies `.ocmx` SHA-256 test vectors, `O0..O3` roundtrips, `FsPort` I/O, and wire-corruption paths.
///
/// # Errors
/// Returns [`OlangError`] if SHA-256 vectors, roundtrips, or corruption rejections fail.
#[test]
pub(super) fn ocmx_codec_sha256_roundtrip_fs_and_corruption_branches() -> OlangResult<()> {
    check(
        sha256_payload(b"").to_hex_string()
            == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
            && sha256_payload(b"abc").to_hex_string()
                == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
            && sha256_payload(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")
                .to_hex_string()
                == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        "NIST FIPS 180-4 SHA-256 vectors (empty, single-block, two-block >56B)",
    )?;

    check(SymbolArity::new(0).is_err(), "zero arity rejected")?;
    let ar2 = SymbolArity::new(2)?;
    let mut ar_set = HashSet::new();
    let _ = ar_set.insert(clone_val(&ar2));
    check(
        ar2.get() == 2 && ar2 <= ar2 && ar_set.len() == 1 && !format!("{ar2:?}").is_empty(),
        "SymbolArity traits",
    )?;

    let ocmx_path = Path::new("/virtual/counter.ocmx");
    for opt in [
        OptimizationLevel::O0,
        OptimizationLevel::O1,
        OptimizationLevel::O2,
        OptimizationLevel::O3,
    ] {
        let summary = sample_ocmx_summary(opt)?;
        let cloned = clone_val(&summary);
        let encoded = cloned.encode_bytes();
        check(
            encoded.get(..9) == Some(OCMX_MAGIC.as_slice()) && !format!("{cloned:?}").is_empty(),
            "OCMX_MAGIC prefix and Debug",
        )?;
        summary.verify_encoded_roundtrip(ocmx_path, &encoded)?;
    }

    let summary_o2 = sample_ocmx_summary(OptimizationLevel::O2)?;
    let summary_o3 = sample_ocmx_summary(OptimizationLevel::O3)?;
    check(
        summary_o2
            .verify_encoded_roundtrip(ocmx_path, b"corrupt")
            .is_err()
            && summary_o2
                .verify_encoded_roundtrip(ocmx_path, &summary_o3.encode_bytes())
                .is_err(),
        "verify_encoded_roundtrip rejects both wire corruption and mismatched summary",
    )?;

    let fs = InMemoryFs::new();
    summary_o2.write_to_fs(&fs, ocmx_path)?;
    let from_fs = OcmxSummary::read_from_fs(&fs, ocmx_path)?;
    check(from_fs == summary_o2, "FsPort write/read roundtrip")?;

    let fail_path = Path::new("/virtual/fail.ocmx");
    fs.inject_io_failure(fail_path);
    check(
        summary_o2.write_to_fs(&fs, fail_path).is_err()
            && OcmxSummary::read_from_fs(&fs, fail_path).is_err(),
        "FsPort I/O failures propagate cleanly",
    )?;

    verify_ocmx_malformed_envelopes(ocmx_path, &summary_o2)
}

/// Exercises every malformed header, truncated payload offset, and invalid domain field in `.ocmx` decoding.
///
/// # Arguments
/// * `ocmx_path` - Artifact path passed to [`OcmxSummary::decode_bytes`].
/// * `summary` - Baseline valid [`OcmxSummary`].
///
/// # Errors
/// Returns [`OlangError`] if any malformed input is accepted.
pub(super) fn verify_ocmx_malformed_envelopes(
    ocmx_path: &Path,
    summary: &OcmxSummary,
) -> OlangResult<()> {
    let valid_full = summary.encode_bytes();
    check(
        OcmxSummary::decode_bytes(ocmx_path, b"short").is_err()
            && OcmxSummary::decode_bytes(ocmx_path, b"BADMAGIC!\x00").is_err()
            && OcmxSummary::decode_bytes(ocmx_path, valid_full.get(..20).unwrap_or(&[])).is_err(),
        "header magic and truncated digest rejected",
    )?;

    let mut bad_sha = valid_full;
    if let Some(byte) = bad_sha.get_mut(10) {
        *byte ^= 0xFF;
    }
    check(
        OcmxSummary::decode_bytes(ocmx_path, &bad_sha).is_err(),
        "corrupted SHA-256 rejected",
    )?;

    let valid_payload = summary.encode_payload_bytes();
    for trunc_len in 0..valid_payload.len() {
        let prefix = valid_payload.get(..trunc_len).unwrap_or(&[]);
        let wrapped = OcmxSummary::wrap_payload_with_header(prefix);
        check(
            OcmxSummary::decode_bytes(ocmx_path, &wrapped).is_err(),
            "every truncated .ocmx payload offset must be rejected",
        )?;
    }

    let mut trailing = valid_payload;
    trailing.push(0xAA);
    let wrapped_trailing = OcmxSummary::wrap_payload_with_header(&trailing);
    check(
        OcmxSummary::decode_bytes(ocmx_path, &wrapped_trailing).is_err(),
        "trailing garbage byte rejected",
    )?;

    let bad_utf8_payload = [2_u8, 0, 0, 0, 0xFF, 0xFE];
    let base = CustomOcmxFields {
        unit: "Counter",
        triple: "aarch64-apple-darwin",
        opt_tag: 2,
        sym_name: "add",
        arity: 1,
        entry_sym: "C__a",
        abi_tag: 0,
        purity_tag: 0,
        has_snip_tag: 0,
    };
    let bad_unit_payload = build_custom_ocmx_payload(&CustomOcmxFields {
        unit: "lowercase",
        ..base
    });
    let bad_triple_payload = build_custom_ocmx_payload(&CustomOcmxFields {
        triple: "notatriple",
        ..base
    });
    let bad_opt_payload = build_custom_ocmx_payload(&CustomOcmxFields {
        opt_tag: 99,
        ..base
    });
    let blank_sym_payload = build_custom_ocmx_payload(&CustomOcmxFields {
        sym_name: "   ",
        ..base
    });
    let zero_arity_payload = build_custom_ocmx_payload(&CustomOcmxFields { arity: 0, ..base });
    let bad_entry_payload = build_custom_ocmx_payload(&CustomOcmxFields {
        entry_sym: "a b",
        ..base
    });
    let bad_abi_payload = build_custom_ocmx_payload(&CustomOcmxFields { abi_tag: 9, ..base });
    let bad_purity_payload = build_custom_ocmx_payload(&CustomOcmxFields {
        purity_tag: 9,
        ..base
    });
    let bad_has_snip_payload = build_custom_ocmx_payload(&CustomOcmxFields {
        has_snip_tag: 9,
        ..base
    });

    let mut huge_count_payload = Vec::new();
    push_str(&mut huge_count_payload, "Counter");
    push_str(&mut huge_count_payload, "aarch64-apple-darwin");
    huge_count_payload.push(2_u8);
    huge_count_payload.extend_from_slice(&u32::MAX.to_le_bytes());

    for raw_payload in [
        bad_utf8_payload.as_slice(),
        bad_unit_payload.as_slice(),
        bad_triple_payload.as_slice(),
        bad_opt_payload.as_slice(),
        blank_sym_payload.as_slice(),
        zero_arity_payload.as_slice(),
        bad_entry_payload.as_slice(),
        bad_abi_payload.as_slice(),
        bad_purity_payload.as_slice(),
        bad_has_snip_payload.as_slice(),
        huge_count_payload.as_slice(),
    ] {
        let env = OcmxSummary::wrap_payload_with_header(raw_payload);
        check(
            OcmxSummary::decode_bytes(ocmx_path, &env).is_err(),
            "malformed .ocmx semantic payload must be rejected",
        )?;
    }
    verify_malformed_snippet_wire_tags(ocmx_path)
}

/// Crafts malformed snippet wire tags (`vis_raw`, `MlirType`, `OpKind`, `MlirAttr`, `AttrFlag`, `op_count = 0`).
///
/// # Arguments
/// * `ocmx_path` - Logical `.ocmx` path for error reporting.
///
/// # Errors
/// Returns [`OlangError`] if any malformed snippet wire tag is accepted.
pub(super) fn verify_malformed_snippet_wire_tags(ocmx_path: &Path) -> OlangResult<()> {
    let prefix = |buf: &mut Vec<u8>, op_count: u16, vis: u8| {
        push_str(buf, "Counter");
        push_str(buf, "aarch64-apple-darwin");
        buf.push(2_u8);
        buf.extend_from_slice(&1_u32.to_le_bytes());
        push_str(buf, "add");
        buf.extend_from_slice(&1_u16.to_le_bytes());
        push_str(buf, "Counter__add");
        buf.extend_from_slice(&[0_u8, 0_u8, 1_u8]);
        buf.extend_from_slice(&op_count.to_le_bytes());
        push_str(buf, "Counter__add");
        buf.push(vis);
    };

    let mut bad_vis = Vec::new();
    prefix(&mut bad_vis, 1, 99);

    let mut bad_ty = Vec::new();
    prefix(&mut bad_ty, 1, 0);
    bad_ty.extend_from_slice(&1_u32.to_le_bytes());
    push_str(&mut bad_ty, "!unknown.ty");

    let mut zero_snip_ops = Vec::new();
    prefix(&mut zero_snip_ops, 0, 0);
    zero_snip_ops.extend_from_slice(&[
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    zero_snip_ops.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0]);

    let mut bad_op_tag = Vec::new();
    prefix(&mut bad_op_tag, 1, 0);
    bad_op_tag.extend_from_slice(&[
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 99,
    ]);

    let mut bad_attr_tag = Vec::new();
    prefix(&mut bad_attr_tag, 1, 0);
    bad_attr_tag.extend_from_slice(&[
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
    ]);
    push_str(&mut bad_attr_tag, "hloml.const_unit");
    bad_attr_tag.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]);
    push_str(&mut bad_attr_tag, "k");
    bad_attr_tag.push(99);

    let mut bad_flag_byte = Vec::new();
    prefix(&mut bad_flag_byte, 1, 0);
    bad_flag_byte.extend_from_slice(&[
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
    ]);
    push_str(&mut bad_flag_byte, "hloml.const_unit");
    bad_flag_byte.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]);
    push_str(&mut bad_flag_byte, "k");
    bad_flag_byte.extend_from_slice(&[0, 99]);

    for raw in [
        bad_vis,
        bad_ty,
        zero_snip_ops,
        bad_op_tag,
        bad_attr_tag,
        bad_flag_byte,
    ] {
        let wrapped = OcmxSummary::wrap_payload_with_header(&raw);
        check(
            OcmxSummary::decode_bytes(ocmx_path, &wrapped).is_err(),
            "malformed snippet wire tag rejected",
        )?;
    }
    Ok(())
}

/// Appends a `u32`-prefixed string to `buf` for crafting targeted malformed `.ocmx` payloads.
///
/// # Arguments
/// * `buf` - Destination payload buffer.
/// * `text` - UTF-8 string to append.
pub(super) fn push_str(buf: &mut Vec<u8>, text: &str) {
    let len = u32::try_from(text.len()).unwrap_or(u32::MAX);
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(text.as_bytes());
}

/// Wire-format overrides for crafting targeted malformed `.ocmx` envelopes.
#[derive(Clone, Copy)]
pub(super) struct CustomOcmxFields<'a> {
    /// Unit name candidate.
    pub(super) unit: &'a str,
    /// Target triple candidate.
    pub(super) triple: &'a str,
    /// Raw optimization level byte tag.
    pub(super) opt_tag: u8,
    /// Exported symbol name candidate.
    pub(super) sym_name: &'a str,
    /// Raw `u16` arity candidate.
    pub(super) arity: u16,
    /// Direct entry symbol candidate.
    pub(super) entry_sym: &'a str,
    /// Raw ABI wire tag.
    pub(super) abi_tag: u8,
    /// Raw purity wire tag.
    pub(super) purity_tag: u8,
    /// Raw snippet presence wire tag.
    pub(super) has_snip_tag: u8,
}

/// Builds a minimal raw `.ocmx` payload from `fields`.
///
/// # Arguments
/// * `fields` - Wire-format field values.
///
/// # Returns
/// Raw `.ocmx` inner payload bytes.
pub(super) fn build_custom_ocmx_payload(fields: &CustomOcmxFields<'_>) -> Vec<u8> {
    let mut buf = Vec::new();
    push_str(&mut buf, fields.unit);
    push_str(&mut buf, fields.triple);
    buf.push(fields.opt_tag);
    buf.extend_from_slice(&1_u32.to_le_bytes());
    push_str(&mut buf, fields.sym_name);
    buf.extend_from_slice(&fields.arity.to_le_bytes());
    push_str(&mut buf, fields.entry_sym);
    buf.push(fields.abi_tag);
    buf.push(fields.purity_tag);
    buf.push(fields.has_snip_tag);
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf.extend_from_slice(&0_u32.to_le_bytes());
    buf
}

/// Covers [`UncurriedSymbolName`], [`InlinableHlomlSnippet`], [`classify_hloml_fn_purity`],
/// [`CrossModuleInlineMode`], and [`ImportedOcmxTable`] at 100% branch coverage.
///
/// # Errors
/// Returns [`OlangError`] if any invariant fails.
#[test]
pub(super) fn ocmx_snippet_purity_and_imported_table_cover_all_branches() -> OlangResult<()> {
    check(
        UncurriedSymbolName::new("").is_err()
            && UncurriedSymbolName::new("@").is_err()
            && UncurriedSymbolName::new("Foo bar").is_err(),
        "UncurriedSymbolName rejects empty and whitespace",
    )?;
    let s1 = UncurriedSymbolName::new("@Foo__bar")?;
    let s2 = UncurriedSymbolName::new("Foo__baz")?;
    let mut sym_set = HashSet::new();
    let _ = sym_set.insert(clone_val(&s1));
    check(
        s1.as_str() == "Foo__bar" && s1 < s2 && sym_set.len() == 1 && !format!("{s1:?}").is_empty(),
        "UncurriedSymbolName traits",
    )?;

    let mut abi_set = HashSet::new();
    let _ = abi_set.insert(clone_val(&DirectCallAbi::default()));
    let mut pur_set = HashSet::new();
    let _ = pur_set.insert(clone_val(&PurityFlag::default()));
    let _ = pur_set.insert(PurityFlag::PureNoEffects);
    let mut inl_set = HashSet::new();
    let _ = inl_set.insert(clone_val(&CrossModuleInlineMode::default()));
    let _ = inl_set.insert(CrossModuleInlineMode::Enabled);
    check(
        abi_set.len() == 1
            && pur_set.len() == 2
            && inl_set.len() == 2
            && CrossModuleInlineMode::from_opt_level(OptimizationLevel::O0)
                == CrossModuleInlineMode::Disabled
            && CrossModuleInlineMode::from_opt_level(OptimizationLevel::O1)
                == CrossModuleInlineMode::Disabled
            && CrossModuleInlineMode::from_opt_level(OptimizationLevel::O2)
                == CrossModuleInlineMode::Enabled
            && CrossModuleInlineMode::from_opt_level(OptimizationLevel::O3)
                == CrossModuleInlineMode::Enabled
            && !format!(
                "{:?}{:?}{:?}",
                DirectCallAbi::PassesDomainStateFirst,
                PurityFlag::PureNoEffects,
                CrossModuleInlineMode::Enabled
            )
            .is_empty(),
        "ABI, PurityFlag, and CrossModuleInlineMode traits",
    )?;

    verify_snippet_and_purity_extraction()?;
    verify_imported_ocmx_table_loading()
}

/// Covers [`InlinableHlomlSnippet::try_from_module_fn`] and [`classify_hloml_fn_purity`] edge cases.
///
/// # Errors
/// Returns [`OlangError`] on unexpected classification or snippet outcome.
pub(super) fn verify_snippet_and_purity_extraction() -> OlangResult<()> {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let arg0 = SsaVal { id: 0, ty: val_ty };
    let res1 = SsaVal { id: 1, ty: val_ty };
    let mut pub_syms = BTreeSet::new();
    pub_syms.insert(String::from("Foo__self"));
    pub_syms.insert(String::from("Foo__pub"));

    let empty_fn = FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("Foo__self"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![val_ty],
        ret_types: vec![val_ty],
        blocks: Vec::new(),
        num_ssa_vals: 1,
    };
    check(
        InlinableHlomlSnippet::new(0, sample_rich_snippet_spec()).is_err()
            && InlinableHlomlSnippet::new(MAX_INLINEABLE_HLOML_OPS + 1, sample_rich_snippet_spec())
                .is_err()
            && InlinableHlomlSnippet::new(1, empty_fn.clone()).is_err()
            && InlinableHlomlSnippet::try_from_module_fn(&empty_fn, &pub_syms).is_none()
            && classify_hloml_fn_purity(&empty_fn) == PurityFlag::MayPerformEffects,
        "empty and out-of-range snippets rejected",
    )?;

    let mk_fn = |ops: Vec<OpKind>| FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("Foo__self"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![val_ty],
        ret_types: vec![val_ty],
        blocks: vec![BlockSpec {
            args: vec![arg0],
            ops,
        }],
        num_ssa_vals: 2,
    };

    let zero_ops_fn = mk_fn(Vec::new());
    let too_many_ops_fn = mk_fn(vec![
        OpKind::FuncReturn {
            operands: vec![arg0],
        };
        usize::from(MAX_INLINEABLE_HLOML_OPS) + 1
    ]);
    let self_call_fn = mk_fn(vec![OpKind::FuncCall {
        callee: String::from("Foo__self"),
        args: vec![arg0],
        results: vec![res1],
    }]);
    let priv_call_fn = mk_fn(vec![OpKind::FuncCall {
        callee: String::from("Foo__priv"),
        args: vec![arg0],
        results: vec![res1],
    }]);
    let void_call_fn = mk_fn(vec![OpKind::FuncCall {
        callee: String::from("Foo__pub"),
        args: vec![arg0],
        results: Vec::new(),
    }]);
    let make_rec_fn = mk_fn(vec![OpKind::Generic {
        op_name: String::from("hloml.make_rec_closures"),
        operands: Vec::new(),
        results: vec![res1],
        attrs: Vec::new(),
    }]);
    let self_symref_fn = mk_fn(vec![OpKind::Generic {
        op_name: String::from("hloml.make_closure"),
        operands: Vec::new(),
        results: vec![res1],
        attrs: vec![(
            String::from("callee"),
            MlirAttr::SymRef(String::from("Foo__self")),
        )],
    }]);
    let priv_symref_fn = mk_fn(vec![OpKind::Generic {
        op_name: String::from("hloml.make_closure"),
        operands: Vec::new(),
        results: vec![res1],
        attrs: vec![(
            String::from("callee"),
            MlirAttr::SymRef(String::from("Foo__priv")),
        )],
    }]);

    for rejected in [
        &zero_ops_fn,
        &too_many_ops_fn,
        &self_call_fn,
        &priv_call_fn,
        &void_call_fn,
        &make_rec_fn,
        &self_symref_fn,
        &priv_symref_fn,
    ] {
        check(
            InlinableHlomlSnippet::try_from_module_fn(rejected, &pub_syms).is_none(),
            "ineligible snippet candidate rejected",
        )?;
    }
    verify_eligible_snippet_and_purity_cases(&pub_syms, &self_call_fn)
}

/// Verifies eligible [`InlinableHlomlSnippet`] rewriting and [`classify_hloml_fn_purity`] cases.
///
/// # Arguments
/// * `pub_syms` - Set of public symbols in the defining unit.
/// * `self_call_fn` - Sample function containing a `FuncCall` op.
///
/// # Errors
/// Returns [`OlangError`] on unexpected classification or snippet outcome.
pub(super) fn verify_eligible_snippet_and_purity_cases(
    pub_syms: &BTreeSet<String>,
    self_call_fn: &FunctionSpec,
) -> OlangResult<()> {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let arg0 = SsaVal { id: 0, ty: val_ty };
    let res1 = SsaVal { id: 1, ty: val_ty };
    let mk_fn = |ops: Vec<OpKind>| FunctionSpec {
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        sym_name: String::from("Foo__self"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![val_ty],
        ret_types: vec![val_ty],
        blocks: vec![BlockSpec {
            args: vec![arg0],
            ops,
        }],
        num_ssa_vals: 2,
    };

    let ok_call_fn = mk_fn(vec![
        OpKind::FuncCall {
            callee: String::from("Foo__pub"),
            args: vec![arg0],
            results: vec![res1],
        },
        OpKind::Generic {
            op_name: String::from("hloml.make_closure"),
            operands: Vec::new(),
            results: vec![res1],
            attrs: vec![
                (String::from("arity"), MlirAttr::I64(1)),
                (
                    String::from("callee"),
                    MlirAttr::SymRef(String::from("Foo__pub")),
                ),
            ],
        },
        OpKind::FuncReturn {
            operands: vec![res1],
        },
    ]);
    let snip =
        InlinableHlomlSnippet::try_from_module_fn(&ok_call_fn, pub_syms).ok_or_else(|| {
            OlangError::CliUsage {
                tool: "codegen_coverage",
                message: String::from("expected eligible snippet"),
            }
        })?;
    check(
        snip.op_count() == 3
            && snip == clone_val(&snip)
            && !snip.func_spec().blocks.is_empty()
            && !format!("{snip:?}").is_empty(),
        "rewritten snippet traits and accessors",
    )?;

    let pure_fn = mk_fn(vec![
        OpKind::Generic {
            op_name: String::from("hloml.int_add"),
            operands: vec![arg0, arg0],
            results: vec![res1],
            attrs: Vec::new(),
        },
        OpKind::CfBr {
            dest: BlockId::ENTRY,
            args: vec![res1],
        },
        OpKind::CfCondBr {
            cond: SsaVal {
                id: 0,
                ty: MlirType::Builtin(BuiltinScalarType::I1),
            },
            true_dest: BlockId::ENTRY,
            true_args: Vec::new(),
            false_dest: BlockId::ENTRY,
            false_args: Vec::new(),
        },
        OpKind::FuncReturn {
            operands: vec![res1],
        },
    ]);
    let impure_op_fn = mk_fn(vec![OpKind::Generic {
        op_name: String::from("hloml.perform"),
        operands: vec![arg0],
        results: vec![res1],
        attrs: Vec::new(),
    }]);
    check(
        classify_hloml_fn_purity(&pure_fn) == PurityFlag::PureNoEffects
            && classify_hloml_fn_purity(self_call_fn) == PurityFlag::MayPerformEffects
            && classify_hloml_fn_purity(&impure_op_fn) == PurityFlag::MayPerformEffects,
        "classify_hloml_fn_purity covers pure, FuncCall, and impure Generic ops",
    )
}

/// Covers [`ImportedOcmxTable`] directory scanning, triple filtering, and error propagation.
///
/// # Errors
/// Returns [`OlangError`] if any table lookup or error branch fails.
pub(super) fn verify_imported_ocmx_table_loading() -> OlangResult<()> {
    let empty_tbl = ImportedOcmxTable::default();
    check(
        empty_tbl.is_empty()
            && empty_tbl.inline_mode() == CrossModuleInlineMode::Disabled
            && empty_tbl == clone_val(&empty_tbl)
            && !format!("{empty_tbl:?}").is_empty(),
        "empty ImportedOcmxTable default",
    )?;

    let fs = InMemoryFs::new();
    let dir_a = PathBuf::from("/inc_a");
    let dir_missing = PathBuf::from("/inc_missing");
    let darwin_sum = sample_ocmx_summary(OptimizationLevel::O3)?;
    let mut linux_sum = sample_ocmx_summary(OptimizationLevel::O2)?;
    linux_sum.unit_name = UpperIdent::new("LinuxOnly")?;
    linux_sum.target_triple = TargetTriple::new("x86_64-unknown-linux-gnu")?;

    darwin_sum.write_to_fs(&fs, &dir_a.join("counter.ocmx"))?;
    linux_sum.write_to_fs(&fs, &dir_a.join("linux_only.ocmx"))?;
    fs.write_bytes(&dir_a.join("counter.ocmi"), b"ocmi")?;
    fs.write_bytes(&dir_a.join("README"), b"readme")?;

    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let filtered = ImportedOcmxTable::load_from_include_dirs(
        &[dir_missing, dir_a.clone()],
        &fs,
        Some(&darwin),
        CrossModuleInlineMode::Enabled,
    )?;
    check(
        !filtered.is_empty()
            && filtered.len() == 3
            && filtered.inline_mode() == CrossModuleInlineMode::Enabled
            && filtered.lookup("Counter", "add").is_some()
            && filtered.lookup("LinuxOnly", "add").is_none(),
        "filtered ImportedOcmxTable loads matching triple only",
    )?;

    let unfiltered = ImportedOcmxTable::load_from_include_dirs(
        std::slice::from_ref(&dir_a),
        &fs,
        None,
        CrossModuleInlineMode::Disabled,
    )?;
    check(
        unfiltered.lookup("LinuxOnly", "add").is_some(),
        "unfiltered ImportedOcmxTable loads all triples",
    )?;

    let bad_dir = PathBuf::from("/bad_dir");
    fs.write_bytes(&bad_dir.join("corrupt.ocmx"), b"corrupt")?;
    check(
        ImportedOcmxTable::load_from_include_dirs(
            &[bad_dir],
            &fs,
            None,
            CrossModuleInlineMode::Disabled,
        )
        .is_err(),
        "corrupt .ocmx in include dir returns Err",
    )?;

    let io_fail_dir = PathBuf::from("/io_fail_dir");
    fs.write_bytes(&io_fail_dir.join("a.ocmx"), b"x")?;
    fs.inject_io_failure(&io_fail_dir);
    check(
        ImportedOcmxTable::load_from_include_dirs(
            &[io_fail_dir],
            &fs,
            None,
            CrossModuleInlineMode::Disabled,
        )
        .is_err(),
        "list_files_recursive I/O failure propagates",
    )?;

    let worker = std::thread::spawn(|| -> OlangResult<()> {
        let tb = Llvm23TargetBackend::new();
        let src = sample_source_unit()?;
        let mlir = sample_llvm_dialect_mlir();
        let req = CodegenRequest::new(
            TargetTriple::new("aarch64-apple-darwin")?,
            OptimizationLevel::O1,
            CodegenArtifactKind::LlvmIrText,
            src,
        );
        let _ = tb.translate_mlir_to_llvm(&mlir, &req)?;
        Ok(())
    });
    worker.join().map_err(|_| OlangError::CliUsage {
        tool: "codegen_coverage",
        message: String::from("worker thread panicked"),
    })??;
    Ok(())
}

/// RAII wrapper destroying a parsed test `MlirModule` on drop.
pub(super) struct TestOwnedMlirModule(pub(super) MlirModule);

impl Drop for TestOwnedMlirModule {
    fn drop(&mut self) {
        // SAFETY: Constructed exclusively from non-null `mlirModuleCreateParse` results.
        unsafe {
            mlirModuleDestroy(self.0);
        }
    }
}

/// Parses `mlir_src` into a live `MlirModule` owned by `ctx`.
///
/// # Arguments
/// * `ctx` - Initialized [`ReusableMlirTranslationContext`] owning the returned module.
/// * `mlir_src` - Textual MLIR module source.
///
/// # Returns
/// RAII [`TestOwnedMlirModule`] wrapping the non-null `MlirModule`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `mlirModuleCreateParse` returns a null module.
pub(super) fn parse_in_memory_test_module(
    ctx: &ReusableMlirTranslationContext,
    mlir_src: &str,
) -> OlangResult<TestOwnedMlirModule> {
    let str_ref = MlirStringRef {
        data: mlir_src.as_ptr().cast::<c_char>(),
        length: mlir_src.len(),
    };
    // SAFETY: `ctx.raw_context()` is a live initialized `MlirContext` and `str_ref` borrows `mlir_src`.
    let raw = unsafe { mlirModuleCreateParse(ctx.raw_context(), str_ref) };
    check(!raw.ptr.is_null(), "expected valid test MlirModule")?;
    Ok(TestOwnedMlirModule(raw))
}

/// Verifies cold/warm [`ReusableMlirTranslationContext`] pooling, host/layout caching, and multi-thread checkouts.
///
/// # Errors
/// Returns [`OlangError`] if pool counts, cached layouts, or concurrent compilations fail.
#[test]
pub(super) fn reusable_mlir_context_pool_and_layout_cache_are_covered() -> OlangResult<()> {
    let ctx_a = ReusableMlirTranslationContext::new();
    let ctx_b = ReusableMlirTranslationContext::default();
    check(
        !ctx_a.raw_context().ptr.is_null()
            && !ctx_b.raw_context().ptr.is_null()
            && !format!("{ctx_a:?}").is_empty(),
        "ReusableMlirTranslationContext new/default/raw_context/Debug",
    )?;
    drop(ctx_a);
    drop(ctx_b);

    let backend = Llvm23TargetBackend::new();
    check(
        backend.pooled_mlir_context_count() == 0 && backend.cached_data_layout_count() == 0,
        "fresh backend starts with empty context pool and layout cache",
    )?;

    let host_cold = backend.host_target_triple()?;
    let host_warm = backend.host_target_triple()?;
    check(
        host_cold == host_warm,
        "cached host_target_triple returns identical triple on warm lookup",
    )?;

    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let linux = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let unknown = TargetTriple::new("unknownarch99-unknown-elf")?;
    let dl_darwin_cold = backend.target_data_layout(&darwin)?;
    let dl_darwin_warm = backend.target_data_layout(&darwin)?;
    let dl_linux = backend.target_data_layout(&linux)?;
    check(
        dl_darwin_cold == dl_darwin_warm
            && !dl_darwin_cold.is_empty()
            && !dl_linux.is_empty()
            && backend.cached_data_layout_count() == 2
            && backend.target_data_layout(&unknown).is_err(),
        "target_data_layout caches per TargetTriple and rejects unknown triples",
    )?;

    let src = sample_source_unit()?;
    let mlir = sample_llvm_dialect_mlir();
    let req = CodegenRequest::new(
        darwin.clone(),
        OptimizationLevel::O1,
        CodegenArtifactKind::LlvmIrText,
        src.clone(),
    );
    let _first = backend.translate_mlir_to_llvm(&mlir, &req)?;
    check(
        backend.pooled_mlir_context_count() == 1,
        "cold compilation parks 1 initialized MlirContext in pool",
    )?;
    let _second = backend.translate_mlir_to_llvm(&mlir, &req)?;
    check(
        backend.pooled_mlir_context_count() == 1,
        "warm sequential compilation reuses pooled MlirContext in O(1)",
    )?;

    let untranslatable_tensor_mlir = VerifiedMlirText::new(String::from(
        "module { llvm.func @bad_tensor() { %0 = arith.constant dense<[1, 2]> : tensor<2xi32> llvm.return } }",
    ));
    check(
        backend
            .translate_mlir_to_llvm(&untranslatable_tensor_mlir, &req)
            .is_err(),
        "registered arith tensor op rejected by mlirTranslateModuleToLLVMIR",
    )?;

    let shared_backend = Arc::new(Llvm23TargetBackend::new());
    let barrier = Arc::new(Barrier::new(4));
    let mut handles = Vec::new();
    for _ in 0..4 {
        let tb = Arc::clone(&shared_backend);
        let bar = Arc::clone(&barrier);
        let unit_src = src.clone();
        let unit_mlir = mlir.clone();
        let unit_triple = darwin.clone();
        handles.push(std::thread::spawn(move || -> OlangResult<()> {
            let thread_req = CodegenRequest::new(
                unit_triple,
                OptimizationLevel::O1,
                CodegenArtifactKind::LlvmIrText,
                unit_src,
            );
            let _ = bar.wait();
            for _ in 0..4 {
                let _ = compile_llvm_dialect_module(&*tb, &unit_mlir, &thread_req)?;
            }
            Ok(())
        }));
    }
    for handle in handles {
        handle.join().map_err(|_| OlangError::CliUsage {
            tool: "codegen_coverage",
            message: String::from("concurrent pool worker panicked"),
        })??;
    }
    check(
        shared_backend.pooled_mlir_context_count() >= 1,
        "concurrent multi-thread checkouts return all leased contexts to pool",
    )
}

/// Verifies [`MlirDialectPurity`] traits and [`MockLlvmTarget`] fallback behavior for in-memory compilation.
///
/// # Errors
/// Returns [`OlangError`] if mock fallback or stage fault propagation behaves unexpectedly.
#[test]
pub(super) fn in_memory_mlir_module_mock_and_purity_traits_are_covered() -> OlangResult<()> {
    let mut purities = HashSet::new();
    let _ = purities.insert(MlirDialectPurity::default());
    let _ = purities.insert(clone_val(&MlirDialectPurity::RequiresStandardConversion));
    check(
        MlirDialectPurity::default() == MlirDialectPurity::PureLlvmDialect
            && purities.len() == 2
            && !format!("{purities:?}").is_empty(),
        "MlirDialectPurity derived traits",
    )?;

    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let src = sample_source_unit()?;
    let mlir_text = sample_llvm_dialect_mlir();
    let req_ll = CodegenRequest::new(
        darwin.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::LlvmIrText,
        src,
    );

    let null_mod = MlirModule {
        ptr: std::ptr::null_mut(),
    };
    let mut mock = MockLlvmTarget::new(darwin);
    let mock_ok = mock.compile_in_memory_mlir_module(
        null_mod,
        MlirDialectPurity::PureLlvmDialect,
        Some(&mlir_text),
        &req_ll,
    )?;
    check(
        mock_ok.kind() == CodegenArtifactKind::LlvmIrText
            && mock
                .compile_in_memory_mlir_module(
                    null_mod,
                    MlirDialectPurity::PureLlvmDialect,
                    None,
                    &req_ll,
                )
                .is_err(),
        "MockLlvmTarget fallback_text Some vs None handling",
    )?;
    for fault in [
        MockCodegenFault::MlirToLlvmTranslation,
        MockCodegenFault::PassPipeline,
        MockCodegenFault::ArtifactEmission,
    ] {
        mock.set_fault(fault);
        check(
            mock.compile_in_memory_mlir_module(
                null_mod,
                MlirDialectPurity::PureLlvmDialect,
                Some(&mlir_text),
                &req_ll,
            )
            .is_err(),
            "MockLlvmTarget compile_in_memory_mlir_module propagates stage faults",
        )?;
    }
    Ok(())
}

/// Verifies [`Llvm23TargetBackend::compile_in_memory_mlir_module`] across pure, conversion, and error paths.
///
/// # Errors
/// Returns [`OlangError`] if any real in-memory compilation or fault path behaves unexpectedly.
#[test]
pub(super) fn in_memory_mlir_module_real_backend_paths_are_covered() -> OlangResult<()> {
    let darwin = TargetTriple::new("aarch64-apple-darwin")?;
    let src = sample_source_unit()?;
    let mlir_text = sample_llvm_dialect_mlir();
    let req_ll = CodegenRequest::new(
        darwin.clone(),
        OptimizationLevel::O2,
        CodegenArtifactKind::LlvmIrText,
        src.clone(),
    );
    let req_obj = CodegenRequest::new(
        darwin,
        OptimizationLevel::O2,
        CodegenArtifactKind::NativeObject,
        src,
    );
    let null_mod = MlirModule {
        ptr: std::ptr::null_mut(),
    };

    let mut backend = Llvm23TargetBackend::new();
    check(
        backend
            .compile_in_memory_mlir_module(
                null_mod,
                MlirDialectPurity::PureLlvmDialect,
                None,
                &req_ll,
            )
            .is_err(),
        "null MlirModule rejected by Llvm23TargetBackend",
    )?;

    let ctx = ReusableMlirTranslationContext::new();
    let pure_mod = parse_in_memory_test_module(&ctx, mlir_text.as_str())?;
    let pure_out = backend.compile_in_memory_mlir_module(
        pure_mod.0,
        MlirDialectPurity::PureLlvmDialect,
        None,
        &req_obj,
    )?;
    check(
        pure_out.kind() == CodegenArtifactKind::NativeObject && pure_out.as_bytes().len() > 16,
        "PureLlvmDialect compiles in-memory MlirModule directly to native Mach-O .o",
    )?;

    let unlowered_func_src = "module { func.func @add1(%x: i64) -> i64 { %c1 = arith.constant 1 : i64 %r = arith.addi %x, %c1 : i64 return %r : i64 } }";
    let unlowered_for_pure = parse_in_memory_test_module(&ctx, unlowered_func_src)?;
    check(
        backend
            .compile_in_memory_mlir_module(
                unlowered_for_pure.0,
                MlirDialectPurity::PureLlvmDialect,
                None,
                &req_ll,
            )
            .is_err(),
        "PureLlvmDialect skips conversion passes and rejects unlowered func.func",
    )?;

    let conv_mod = parse_in_memory_test_module(&ctx, unlowered_func_src)?;
    let conv_out = backend.compile_in_memory_mlir_module(
        conv_mod.0,
        MlirDialectPurity::RequiresStandardConversion,
        None,
        &req_ll,
    )?;
    check(
        String::from_utf8_lossy(conv_out.as_bytes()).contains("@add1"),
        "RequiresStandardConversion lowers func+arith in-place without textual roundtrip",
    )?;

    let conv_fail_mod = parse_in_memory_test_module(&ctx, unlowered_func_src)?;
    backend.set_fault(BackendFault::MlirConversionPassFailure);
    check(
        backend
            .compile_in_memory_mlir_module(
                conv_fail_mod.0,
                MlirDialectPurity::RequiresStandardConversion,
                None,
                &req_ll,
            )
            .is_err(),
        "RequiresStandardConversion propagates conversion pass failure",
    )?;

    for fault in [
        BackendFault::NullTargetMachine,
        BackendFault::InvalidPassPipeline,
    ] {
        backend.set_fault(fault);
        check(
            backend
                .compile_in_memory_mlir_module(
                    pure_mod.0,
                    MlirDialectPurity::PureLlvmDialect,
                    None,
                    &req_ll,
                )
                .is_err(),
            "compile_in_memory_mlir_module propagates backend faults",
        )?;
    }
    Ok(())
}
