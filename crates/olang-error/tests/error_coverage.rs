// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration tests achieving 100% function, line, and branch coverage for `olang-error`.

use std::error::Error;
use std::path::PathBuf;

use olang_error::{OlangError, OlangResult, Utf8SourceError};

/// Verifies a boolean invariant without panicking, returning [`OlangError::CliUsage`] on failure.
///
/// # Arguments
/// * `condition` - Boolean predicate expected to evaluate to `true`.
/// * `message` - Diagnostic description if `condition` is `false`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `condition` is `false`.
fn check(condition: bool, message: &str) -> OlangResult<()> {
    if condition {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "error_coverage_test",
            message: message.to_owned(),
        })
    }
}

/// Tests [`OlangError`] variants that carry an underlying `Error::source`.
///
/// # Errors
/// Returns an [`OlangError`] if formatting or error source chaining fails.
#[test]
fn sourced_error_variants_format_and_chain_sources() -> OlangResult<()> {
    let invalid_bytes = vec![0xFF_u8, 0xFE_u8];
    let Err(slice_utf8_err) = std::str::from_utf8(&invalid_bytes) else {
        return Err(OlangError::CliUsage {
            tool: "test",
            message: String::from("expected invalid utf8 slice"),
        });
    };
    let Err(owned_utf8_err) = String::from_utf8(invalid_bytes) else {
        return Err(OlangError::CliUsage {
            tool: "test",
            message: String::from("expected invalid utf8 vec"),
        });
    };

    let io_err = OlangError::io("foo.ml", std::io::Error::other("disk full"));
    check(
        io_err.to_string().contains("foo.ml") && io_err.to_string().contains("disk full"),
        "io display",
    )?;
    check(io_err.source().is_some(), "io source must be Some")?;

    let utf8_slice = OlangError::utf8_slice("stdout", slice_utf8_err);
    check(
        utf8_slice.to_string().contains("stdout") && utf8_slice.source().is_some(),
        "utf8_slice display/source",
    )?;

    let utf8_owned = OlangError::utf8_owned("stderr", owned_utf8_err.clone());
    check(
        utf8_owned.to_string().contains("stderr") && utf8_owned.source().is_some(),
        "utf8_owned display/source",
    )?;

    let direct_slice = Utf8SourceError::Slice(slice_utf8_err);
    check(
        direct_slice.source().is_some() && !format!("{direct_slice:?}").is_empty(),
        "Utf8SourceError::Slice source/debug",
    )?;
    let direct_owned = Utf8SourceError::Owned(owned_utf8_err);
    check(
        direct_owned.source().is_some() && !direct_owned.to_string().is_empty(),
        "Utf8SourceError::Owned source/display",
    )?;
    let converted_utf8: OlangError = direct_slice.into();
    check(
        converted_utf8.to_string().contains("<utf8>"),
        "From<Utf8SourceError> display",
    )?;

    let spawn_err = OlangError::ProcessSpawn {
        binary: PathBuf::from("/bin/missing"),
        args_summary: String::from("-v"),
        source: std::io::Error::other("enoent"),
    };
    check(
        spawn_err.to_string().contains("/bin/missing") && spawn_err.source().is_some(),
        "ProcessSpawn display and source",
    )?;
    check(
        !format!("{io_err:?}{utf8_slice:?}{utf8_owned:?}{spawn_err:?}").is_empty()
            && io_err.format_compiler_diagnostic().is_none()
            && utf8_slice.format_compiler_diagnostic().is_none()
            && utf8_owned.format_compiler_diagnostic().is_none()
            && spawn_err.format_compiler_diagnostic().is_none(),
        "debug",
    )?;
    Ok(())
}

/// Tests domain, process, MLIR, and LIT directive [`OlangError`] variants without `source()`.
///
/// # Errors
/// Returns an [`OlangError`] if any variant fails formatting or unexpectedly reports a `source()`.
#[test]
fn compiler_and_lit_variants_format_cleanly() -> OlangResult<()> {
    let variants = [
        OlangError::InvalidDomainValue {
            type_name: "LineNumber",
            rejected_value: String::from("0"),
            constraint: "must be >= 1",
        },
        OlangError::IntegerOutOfRange {
            value_repr: String::from("9223372036854775807"),
            bounds: "[-2^62, 2^62 - 1]",
        },
        OlangError::ProcessTimeout {
            binary: PathBuf::from("ocamlopt.opt"),
            elapsed_ms: 5001,
            limit_ms: 5000,
        },
        OlangError::ProcessNonZeroExit {
            binary: PathBuf::from("ocamlc.opt"),
            exit_code: 2,
            stderr: String::from("Syntax error"),
        },
        OlangError::MlirParse {
            artifact: String::from("test.mlir"),
            diagnostic: String::from("expected operation"),
        },
        OlangError::MlirIrdlRegistration {
            dialect: String::from("hloml"),
            reason: String::from("status 0"),
        },
        OlangError::MlirVerification {
            artifact: String::from("mod.mlir"),
            diagnostic: String::from("invalid operand"),
        },
        OlangError::DirectiveSyntax {
            file: PathBuf::from("bad.ml"),
            line: 4,
            raw_text: String::from("ERROR@abc"),
        },
        OlangError::DirectiveMismatch {
            file: PathBuf::from("sem.ml"),
            line: 9,
            expected: String::from("type mismatch"),
            observed: String::from("unbound value"),
        },
        OlangError::SymbolDumpMismatch {
            file: PathBuf::from("sym.ml"),
            symbol: String::from("x"),
            expected: String::from("int"),
            actual: String::from("float"),
        },
        OlangError::CmiRoundtripMismatch {
            file: PathBuf::from("m.mli"),
            expected: String::from("val x : int"),
            actual: String::from("val x : float"),
        },
    ];
    for variant in &variants {
        check(!variant.to_string().is_empty(), "display")?;
        check(!format!("{variant:?}").is_empty(), "debug")?;
        check(variant.source().is_none(), "sourceless")?;
        check(
            variant.format_compiler_diagnostic().is_none(),
            "non-compiler-diag",
        )?;
    }
    Ok(())
}

/// Tests oracle, provenance, corpus, quality-audit, fuzzer, and CLI [`OlangError`] variants.
///
/// # Errors
/// Returns an [`OlangError`] if any variant fails formatting or unexpectedly reports a `source()`.
#[test]
fn oracle_corpus_and_audit_variants_format_cleanly() -> OlangResult<()> {
    let variants = [
        OlangError::OracleCalibrationFailure {
            test_path: PathBuf::from("t.ml"),
            details: String::from("stdout mismatch"),
        },
        OlangError::OracleComparisonMismatch {
            test_path: PathBuf::from("t2.ml"),
            details: String::from("exit code mismatch"),
        },
        OlangError::ProvenanceViolation {
            path: PathBuf::from("unlicensed.ml"),
            reason: String::from("missing SPDX"),
        },
        OlangError::CorpusChecksumMismatch {
            suite: String::from("sandmark"),
            expected_hex: String::from("aa"),
            actual_hex: String::from("bb"),
        },
        OlangError::CorpusDisallowedLicense {
            suite: String::from("bad"),
            detected: String::from("LGPL-2.1"),
            allowed_summary: String::from("MIT, Apache-2.0"),
        },
        OlangError::ManifestParse {
            path: PathBuf::from("manifest.toml"),
            message: String::from("expected ="),
        },
        OlangError::JsonParse {
            context: String::from("summary.json"),
            message: String::from("trailing comma"),
        },
        OlangError::DocCoverageViolation {
            file: PathBuf::from("lib.rs"),
            item_kind: "argument",
            item_name: String::from("foo::bar"),
            missing_element: String::from("missing `bar` in # Arguments"),
        },
        OlangError::TestCoverageViolation {
            metric: "branches",
            percent_bps: 9950,
            uncovered_count: 1,
        },
        OlangError::CodeHygieneViolation {
            file: PathBuf::from("bad.rs"),
            line: 12,
            construct: String::from("unwrap()"),
        },
        OlangError::FuzzGeneration {
            seed: 42,
            reason: String::from("fuel exhausted"),
        },
        OlangError::PhaseNotImplemented {
            phase_name: "dump-tokens",
            cli_flag: "-dump-tokens",
        },
        OlangError::CliUsage {
            tool: "olang-opt",
            message: String::from("unknown flag"),
        },
    ];
    for variant in &variants {
        check(!variant.to_string().is_empty(), "display")?;
        check(!format!("{variant:?}").is_empty(), "debug")?;
        check(variant.source().is_none(), "sourceless")?;
        check(
            variant.format_compiler_diagnostic().is_none(),
            "non-compiler-diag",
        )?;
    }
    Ok(())
}

/// Tests frontend syntax, typechecker, MLIR pass, LLVM codegen, linker, and runtime [`OlangError`] variants.
///
/// # Errors
/// Returns an [`OlangError`] if any variant fails formatting or unexpectedly reports a `source()`.
#[test]
fn frontend_lowering_codegen_and_runtime_variants_format_cleanly() -> OlangResult<()> {
    let variants = [
        OlangError::Preprocess {
            file: PathBuf::from("p.ml"),
            line: 1,
            message: String::from("bad #line directive"),
        },
        OlangError::Lexical {
            file: PathBuf::from("lex.ml"),
            line: 2,
            column: 5,
            message: String::from("unterminated comment"),
        },
        OlangError::Syntax {
            file: PathBuf::from("syn.ml"),
            line: 3,
            column: 10,
            expected: String::from("expression"),
            found: String::from(";;"),
        },
        OlangError::NameResolution {
            file: PathBuf::from("res.ml"),
            line: 4,
            column: 2,
            symbol: String::from("foo"),
            namespace: "value",
            reason: String::from("unbound value"),
        },
        OlangError::TypeMismatch {
            file: PathBuf::from("ty.ml"),
            line: 5,
            column: 8,
            expected_ty: String::from("int"),
            actual_ty: String::from("string"),
            detail: String::from("incompatible types"),
        },
        OlangError::GadtScopeEscape {
            file: PathBuf::from("gadt.ml"),
            line: 6,
            column: 4,
            skolem_name: String::from("$a"),
        },
        OlangError::ModuleSignatureMismatch {
            file: PathBuf::from("mod.ml"),
            line: 7,
            column: 1,
            component: String::from("t"),
            reason: String::from("missing type declaration"),
        },
        OlangError::RecursiveModuleUnsafe {
            file: PathBuf::from("rec.ml"),
            line: 8,
            cycle_summary: String::from("A -> B -> A"),
        },
        OlangError::PatternCheck {
            file: PathBuf::from("pat.ml"),
            line: 9,
            column: 3,
            reason: String::from("refutation clause is inhabited"),
        },
        OlangError::CmiSerialization {
            path: PathBuf::from("unit.ocmi"),
            reason: String::from("invalid magic header"),
        },
        OlangError::AstLowering {
            phase: "pattern-matrix",
            file: PathBuf::from("low.ml"),
            line: 10,
            reason: String::from("unsupported node"),
        },
        OlangError::MlirPassFailure {
            pass_name: "convert-hloml-to-oml",
            artifact: String::from("unit.mlir"),
            diagnostic: String::from("unconverted op"),
        },
        OlangError::LlvmCodegen {
            target_triple: String::from("aarch64-apple-darwin"),
            artifact: String::from("unit.o"),
            reason: String::from("target machine failure"),
        },
        OlangError::NativeLink {
            executable: PathBuf::from("a.out"),
            reason: String::from("undefined symbol"),
        },
        OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from("OSEC-2026-23 bounds violation"),
        },
    ];
    for (idx, variant) in variants.iter().enumerate() {
        check(!variant.to_string().is_empty(), "display")?;
        check(!format!("{variant:?}").is_empty(), "debug")?;
        check(variant.source().is_none(), "sourceless")?;
        let expects_diag = idx <= 8 || idx == 10;
        let _ = variant.format_sema_diagnostic();
        check(
            variant.format_compiler_diagnostic().is_some() == expects_diag,
            "compiler-diag",
        )?;
    }
    Ok(())
}

/// Verifies `OlangError::LlvmDialectBuild` construction, `Display`, `Debug`, `source()`, and diagnostic formatting.
///
/// # Errors
/// Returns an [`OlangError`] if formatting, `source()`, or `format_compiler_diagnostic()` behaves unexpectedly.
#[test]
fn llvm_dialect_build_error_formats_and_has_no_source() -> OlangResult<()> {
    let llvm_build_err = OlangError::LlvmDialectBuild {
        operation: String::from("llvm.func"),
        reason: String::from("verifier rejected block terminator"),
    };
    check(
        llvm_build_err.to_string()
            == "LLVM dialect build error in 'llvm.func': verifier rejected block terminator",
        "LlvmDialectBuild display",
    )?;
    check(
        !format!("{llvm_build_err:?}").is_empty(),
        "LlvmDialectBuild debug",
    )?;
    check(
        llvm_build_err.source().is_none(),
        "LlvmDialectBuild sourceless",
    )?;
    check(
        llvm_build_err.format_sema_diagnostic().is_none()
            && llvm_build_err.format_compiler_diagnostic().is_none(),
        "LlvmDialectBuild compiler_diagnostic is None",
    )?;

    let msvc_err = OlangError::MsvcToolchainDiscovery {
        component: "lld-link.exe",
        searched_locations: String::from("MLIR_SYS_230_PREFIX; PATH"),
        reason: String::from("executable not found"),
    };
    let pe_err = OlangError::PeImageParse {
        artifact: String::from("a.exe"),
        offset: 64,
        reason: String::from("invalid PE\\0\\0 signature"),
    };
    let pgo_err = OlangError::PgoProfile {
        profile_path: PathBuf::from("olang.profdata"),
        stage: "profile-use",
        reason: String::from("profile file does not exist"),
    };
    check(
        msvc_err.to_string().contains("lld-link.exe")
            && pe_err.to_string().contains("offset 64")
            && pgo_err.to_string().contains("olang.profdata"),
        "MSVC/PE/PGO error display",
    )?;
    for err in [&msvc_err, &pe_err, &pgo_err] {
        check(!format!("{err:?}").is_empty(), "MSVC/PE/PGO debug")?;
        check(err.source().is_none(), "MSVC/PE/PGO sourceless")?;
        check(
            err.format_sema_diagnostic().is_none() && err.format_compiler_diagnostic().is_none(),
            "MSVC/PE/PGO compiler_diagnostic is None",
        )?;
    }

    let wasm_tc_err = OlangError::WasmToolchainDiscovery {
        component: "wasm-ld",
        target_triple: String::from("wasm32-wasip1"),
        searched_locations: String::from("OLANG_WASM_LD; MLIR_SYS_230_PREFIX/bin; PATH"),
        reason: String::from("wasm-ld binary not found"),
    };
    let wasm_bin_err = OlangError::WasmBinaryValidation {
        artifact: PathBuf::from("app.wasm"),
        offset: 8,
        reason: String::from("truncated LEB128 section payload"),
    };
    let wasm_glue_err = OlangError::WasmBindingsGeneration {
        artifact: PathBuf::from("app.mjs"),
        target_profile: "wasm32-unknown-unknown",
        reason: String::from("duplicate wasm_export symbol 'run'"),
    };
    let wasm_opt_err = OlangError::WasmOptimization {
        binary_path: PathBuf::from("app.wasm"),
        stage: "asyncify",
        reason: String::from("unresolved asyncify import after pass"),
    };
    check(
        wasm_tc_err.to_string().contains("wasm-ld")
            && wasm_tc_err.to_string().contains("wasm32-wasip1")
            && wasm_bin_err.to_string().contains("offset 8")
            && wasm_glue_err.to_string().contains("app.mjs")
            && wasm_opt_err.to_string().contains("asyncify"),
        "WASM error variants display",
    )?;
    for err in [&wasm_tc_err, &wasm_bin_err, &wasm_glue_err, &wasm_opt_err] {
        check(!format!("{err:?}").is_empty(), "WASM error debug")?;
        check(err.source().is_none(), "WASM error sourceless")?;
        check(
            err.format_sema_diagnostic().is_none() && err.format_compiler_diagnostic().is_none(),
            "WASM error compiler_diagnostic is None",
        )?;
    }
    Ok(())
}

/// Verifies all OCaml 5.5 soundness, archive, bytecode, tooling, and LSP `OlangError` variants.
///
/// # Errors
/// Returns an [`OlangError`] if any variant display or diagnostic formatting branch fails.
#[test]
fn soundness_archive_and_tooling_variants_format_cleanly() -> OlangResult<()> {
    let diag_variants = [
        OlangError::UninterpretedExtension {
            file: PathBuf::from("ext.ml"),
            line: 2,
            column: 5,
            ext_name: String::from("lwt"),
        },
        OlangError::PrivateTypeViolation {
            file: PathBuf::from("priv.ml"),
            line: 3,
            column: 7,
            type_name: String::from("t"),
            reason: String::from("cannot construct private type directly"),
        },
        OlangError::InvalidVarianceOrInjectivity {
            file: PathBuf::from("var.ml"),
            line: 4,
            column: 1,
            type_name: String::from("cell"),
            reason: String::from("covariant parameter appears in mutable position"),
        },
        OlangError::UnboxedAttributeInvalid {
            file: PathBuf::from("unb.ml"),
            line: 5,
            column: 1,
            type_name: String::from("bad"),
            reason: String::from("unboxed type must have a single field"),
        },
        OlangError::CyclicTypeAbbreviation {
            file: PathBuf::from("cyc.ml"),
            line: 6,
            column: 1,
            cycle_path: String::from("t -> t"),
        },
        OlangError::FormatStringInvalid {
            file: PathBuf::from("fmt.ml"),
            line: 7,
            column: 12,
            reason: String::from("unknown specifier '%z'"),
        },
    ];
    for err in &diag_variants {
        check(!err.to_string().is_empty(), "soundness display")?;
        check(!format!("{err:?}").is_empty(), "soundness debug")?;
        check(err.source().is_none(), "soundness sourceless")?;
        check(
            err.format_sema_diagnostic().is_some() && err.format_compiler_diagnostic().is_some(),
            "soundness compiler diagnostic",
        )?;
    }

    let infra_variants = [
        OlangError::InconsistentAssumptions {
            importing_unit: String::from("Main"),
            interface_name: String::from("Helper"),
            digest_mismatch: String::from("expected aaaa, found bbbb"),
            artifact_path: PathBuf::from("helper.ocmi"),
        },
        OlangError::ArchivePackaging {
            archive_path: PathBuf::from("lib.cmxa"),
            format: "cmxa",
            reason: String::from("duplicate unit"),
        },
        OlangError::BytecodeExecution {
            artifact: String::from("app.bc"),
            reason: String::from("stack underflow"),
        },
        OlangError::ToolGeneration {
            tool: "olang-lex",
            path: PathBuf::from("lexer.mll"),
            line: 10,
            column: 4,
            reason: String::from("unterminated character class"),
        },
        OlangError::LspProtocol {
            method: String::from("textDocument/hover"),
            reason: String::from("missing Content-Length"),
        },
    ];
    for err in &infra_variants {
        check(!err.to_string().is_empty(), "infra display")?;
        check(!format!("{err:?}").is_empty(), "infra debug")?;
        check(err.source().is_none(), "infra sourceless")?;
        check(
            err.format_sema_diagnostic().is_none() && err.format_compiler_diagnostic().is_none(),
            "infra compiler diagnostic None",
        )?;
    }
    Ok(())
}

/// Exercises `Clone::clone` polymorphically without triggering `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Reference to any [`Clone`] value.
///
/// # Returns
/// Cloned `T` value.
fn clone_via_trait<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Verifies `OcamlWarningNumber` and `WarningFilterSet` `-w` / `-warn-error` specification branches.
///
/// # Errors
/// Returns an [`OlangError`] if any warning number or filter transition behaves unexpectedly.
#[test]
fn warning_numbers_and_filter_specs_cover_all_branches() -> OlangResult<()> {
    use olang_error::warnings::{OcamlWarningNumber, WarningDisposition, WarningFilterSet};
    use std::collections::HashSet;

    check(OcamlWarningNumber::new(0).is_err(), "code 0 rejected")?;
    check(OcamlWarningNumber::new(75).is_err(), "code 75 rejected")?;
    let w8 = OcamlWarningNumber::new(8)?;
    let w11 = OcamlWarningNumber::new(11)?;
    let mut set = HashSet::new();
    let _ = set.insert(w8);
    check(
        w8 == clone_via_trait(&w8)
            && w8.partial_cmp(&w11).is_some()
            && w8.cmp(&w11).is_lt()
            && w8.code() == 8
            && !format!("{w8:?}").is_empty(),
        "OcamlWarningNumber traits",
    )?;
    for mnem in [
        "ignored-partial-application",
        "partial-match",
        "missing-record-field-pattern",
        "non-unit-statement",
        "redundant-case",
        "unused-case",
        "not-principal",
        "unused-argument",
        "nonreturning-statement",
        "useless-record-with",
        "unused-var",
        "unused-var-strict",
    ] {
        check(OcamlWarningNumber::from_mnemonic(mnem).is_some(), mnem)?;
    }
    check(
        OcamlWarningNumber::from_mnemonic("unknown-warn").is_none(),
        "unknown mnemonic",
    )?;

    let mut filter = WarningFilterSet::default();
    let disp_copy = clone_via_trait(&WarningDisposition::EmitWarning);
    check(
        filter == clone_via_trait(&filter)
            && disp_copy == WarningDisposition::EmitWarning
            && !format!("{filter:?}").is_empty(),
        "WarningFilterSet traits",
    )?;
    check(
        filter.disposition(OcamlWarningNumber::PARTIAL_MATCH) == WarningDisposition::EmitWarning
            && !format!("{:?}", WarningDisposition::EmitWarning).is_empty(),
        "default W8 enabled",
    )?;
    filter.apply_warning_spec("")?;
    filter.apply_warning_spec(" , +a -40..42-partial-match@11+A,-8 ")?;
    check(
        filter.disposition(OcamlWarningNumber::PARTIAL_MATCH) == WarningDisposition::Suppressed,
        "W8 suppressed",
    )?;
    check(
        filter.disposition(OcamlWarningNumber::REDUNDANT_CASE) == WarningDisposition::FatalError,
        "W11 fatal via @11",
    )?;
    filter.apply_warn_error_spec("-a+26@10-10")?;
    check(
        filter.disposition(OcamlWarningNumber::UNUSED_VAR) == WarningDisposition::FatalError
            && filter.disposition(OcamlWarningNumber::NON_UNIT_STATEMENT)
                == WarningDisposition::EmitWarning,
        "warn-error transitions",
    )?;
    for bad in [
        "8",
        "++8",
        "+42..40",
        "+abc",
        "+ab-1",
        "+ab-",
        "+unknown-warn",
        "+eol-in-stringxyz",
        "+partial-matchxyz",
        "+999",
        "+0",
        "+",
        "+1..bad",
        "+bad..5",
        "+b",
        "+8+999",
        "+8 999",
        "+8@999",
        "+8,999",
    ] {
        check(filter.apply_warning_spec(bad).is_err(), bad)?;
    }
    Ok(())
}

/// Verifies all 74 warning mnemonics and all 16 official single-letter groups (`a..z`).
///
/// # Errors
/// Returns an [`OlangError`] if any mnemonic or group mask fails.
#[test]
fn full_74_warning_catalog_and_groups_cover_all_branches() -> OlangResult<()> {
    use olang_error::warnings::{
        OcamlWarningNumber, WarningDisposition, WarningFilterSet, WarningGroupLetter,
    };
    use std::collections::HashSet;

    check(
        OcamlWarningNumber::ALL_CATALOG.len() == 74,
        "74 warning entries",
    )?;
    for code in OcamlWarningNumber::MIN_CODE..=OcamlWarningNumber::MAX_CODE {
        let num = OcamlWarningNumber::new(code)?;
        let mnem = num.mnemonic();
        check(
            OcamlWarningNumber::from_mnemonic(mnem) == Some(num) && num.bit_mask() != 0,
            "bijective 1..=74 mnemonic roundtrip",
        )?;
    }
    for (alias, target) in [
        ("unused-case", OcamlWarningNumber::REDUNDANT_CASE),
        (
            "unused-argument",
            OcamlWarningNumber::IGNORED_EXTRA_ARGUMENT,
        ),
        (
            "wildcard-arg-to-constant-constr",
            OcamlWarningNumber::WILDCARDS_IN_TO_CLAUSE,
        ),
        ("eol-in-string", OcamlWarningNumber::UNNESTED_STR_LINE_END),
    ] {
        check(
            OcamlWarningNumber::from_mnemonic(alias) == Some(target),
            alias,
        )?;
    }

    let mut group_set = HashSet::new();
    for (lo, hi, expected_group, sample_code) in [
        ('a', 'A', WarningGroupLetter::All, 74_u8),
        ('c', 'C', WarningGroupLetter::Comment, 2),
        ('d', 'D', WarningGroupLetter::Deprecated, 3),
        ('e', 'E', WarningGroupLetter::FragileMatch, 4),
        ('f', 'F', WarningGroupLetter::PartiallyApplied, 5),
        ('k', 'K', WarningGroupLetter::UnusedDeclaration, 32),
        ('l', 'L', WarningGroupLetter::LabelsOmitted, 6),
        ('m', 'M', WarningGroupLetter::MethodOverride, 7),
        ('p', 'P', WarningGroupLetter::PartialMatch, 8),
        ('r', 'R', WarningGroupLetter::MissingRecordField, 9),
        ('s', 'S', WarningGroupLetter::NonUnitStatement, 10),
        ('u', 'U', WarningGroupLetter::RedundantMatch, 12),
        ('v', 'V', WarningGroupLetter::InstanceVarOverride, 13),
        ('x', 'X', WarningGroupLetter::Miscellaneous, 30),
        ('y', 'Y', WarningGroupLetter::UnusedVar, 26),
        ('z', 'Z', WarningGroupLetter::UnusedVarStrict, 27),
    ] {
        let sample = OcamlWarningNumber::new(sample_code)?;
        let _ = group_set.insert(expected_group);
        check(
            WarningGroupLetter::from_char(lo) == Some(expected_group)
                && WarningGroupLetter::from_char(hi) == Some(expected_group)
                && clone_via_trait(&expected_group) == expected_group
                && (expected_group.mask() & sample.bit_mask()) != 0
                && !format!("{expected_group:?}").is_empty(),
            "warning group letter",
        )?;
    }
    check(
        WarningGroupLetter::from_char('b').is_none()
            && WarningGroupLetter::All != WarningGroupLetter::Comment,
        "unassigned group letter",
    )?;

    let mut dune_filter = WarningFilterSet::default();
    dune_filter.apply_warning_spec("@a-4-29-40-41-42-44-45-48-58-59-60-66-70")?;
    dune_filter
        .apply_warning_spec("+A-k-z+unused-var-unused-var-strict+eol-in-string-unused-case")?;
    check(
        dune_filter.disposition(OcamlWarningNumber::UNUSED_OPEN) == WarningDisposition::Suppressed
            && dune_filter.disposition(OcamlWarningNumber::UNUSED_VAR_STRICT)
                == WarningDisposition::Suppressed
            && dune_filter.disposition(OcamlWarningNumber::UNUSED_VAR)
                == WarningDisposition::FatalError
            && dune_filter.disposition(OcamlWarningNumber::UNNESTED_STR_LINE_END)
                == WarningDisposition::EmitWarning,
        "dune and +A-k-z concatenated specs",
    )
}

/// Verifies `AlertName`, `AlertDisposition`, and `AlertFilterSet` `-alert` transitions.
///
/// # Errors
/// Returns an [`OlangError`] if any alert parsing or disposition transition fails.
#[test]
fn alert_names_and_filter_specs_cover_all_branches() -> OlangResult<()> {
    use olang_error::warnings::{AlertDisposition, AlertFilterSet, AlertName};
    use std::collections::HashSet;

    for bad_name in ["", "all", "BadUpper", "bad-dash"] {
        check(AlertName::new(bad_name).is_err(), bad_name)?;
    }
    let dep = AlertName::new("deprecated")?;
    let uns = AlertName::new("_unsafe_1'")?;
    let unstab = AlertName::new("unstable")?;
    let mut alert_hash = HashSet::new();
    let _ = alert_hash.insert(clone_via_trait(&dep));
    check(
        dep.as_str() == "deprecated"
            && dep != uns
            && uns < dep
            && uns.partial_cmp(&dep).is_some()
            && !format!("{dep:?}").is_empty(),
        "AlertName traits",
    )?;

    let mut alerts = AlertFilterSet::default();
    check(
        alerts == clone_via_trait(&alerts)
            && clone_via_trait(&AlertDisposition::EmitAlert) == AlertDisposition::EmitAlert
            && alerts.disposition(&dep) == AlertDisposition::EmitAlert
            && !format!("{alerts:?}{:?}", AlertDisposition::Suppressed).is_empty(),
        "AlertFilterSet default",
    )?;
    alerts.apply_alert_spec("")?;
    alerts.apply_alert_spec(" , -all +deprecated @_unsafe_1'")?;
    alerts.apply_alert_spec("++deprecated ++unstable --_unsafe_1' --unstable")?;
    check(
        alerts.disposition(&dep) == AlertDisposition::FatalError
            && alerts.disposition(&uns) == AlertDisposition::EmitAlert
            && alerts.disposition(&unstab) == AlertDisposition::Suppressed,
        "alert ++/-- per-name transitions",
    )?;
    alerts.apply_alert_spec("++all")?;
    alerts.apply_alert_spec("+all -unstable ++all --all @all --all")?;
    let mut alerts_other = AlertFilterSet::default();
    alerts_other.apply_alert_spec("-all ++all --all +deprecated --deprecated ++deprecated")?;
    check(
        alerts.disposition(&dep) == AlertDisposition::EmitAlert
            && alerts != alerts_other
            && alerts_other.disposition(&dep) == AlertDisposition::FatalError,
        "alert all-wildcard transitions",
    )?;
    for bad_alert in ["deprecated", "+Bad", "+", "@123"] {
        check(alerts.apply_alert_spec(bad_alert).is_err(), bad_alert)?;
    }
    Ok(())
}

/// Verifies `DiagnosticErrorStyle` and `DiagnosticColorMode` CLI parsing and ANSI predicates.
///
/// # Errors
/// Returns an [`OlangError`] if CLI parsing or ANSI capability selection fails.
#[test]
fn diagnostic_style_and_color_modes_cover_all_branches() -> OlangResult<()> {
    use olang_error::{DiagnosticColorMode, DiagnosticErrorStyle, TerminalAnsiSupport};
    use std::collections::HashSet;

    let style_ctx = DiagnosticErrorStyle::default();
    let style_short = DiagnosticErrorStyle::from_cli_value("short")?;
    let mut style_set = HashSet::new();
    let _ = style_set.insert(style_ctx);
    let mut ansi_set = HashSet::new();
    let _ = ansi_set.insert(TerminalAnsiSupport::Supported);

    let col_auto = DiagnosticColorMode::default();
    let col_always = DiagnosticColorMode::from_cli_value("always")?;
    let col_never = DiagnosticColorMode::from_cli_value("never")?;
    let mut col_set = HashSet::new();
    let _ = col_set.insert(col_auto);
    check(
        DiagnosticErrorStyle::from_cli_value("contextual")? == style_ctx
            && style_ctx.as_cli_value() == "contextual"
            && style_short.as_cli_value() == "short"
            && clone_via_trait(&style_ctx) != style_short
            && DiagnosticErrorStyle::from_cli_value("bad").is_err()
            && DiagnosticColorMode::from_cli_value("auto")? == col_auto
            && col_auto.as_cli_value() == "auto"
            && col_always.as_cli_value() == "always"
            && col_never.as_cli_value() == "never"
            && col_auto.uses_ansi(TerminalAnsiSupport::Supported)
            && !col_auto.uses_ansi(TerminalAnsiSupport::Unsupported)
            && col_always.uses_ansi(TerminalAnsiSupport::Unsupported)
            && !col_never.uses_ansi(TerminalAnsiSupport::Supported)
            && clone_via_trait(&col_always) != col_never
            && clone_via_trait(&TerminalAnsiSupport::Supported) != TerminalAnsiSupport::Unsupported
            && DiagnosticColorMode::from_cli_value("rainbow").is_err()
            && !format!(
                "{style_ctx:?}{col_auto:?}{:?}",
                TerminalAnsiSupport::Supported
            )
            .is_empty(),
        "DiagnosticErrorStyle & DiagnosticColorMode",
    )
}

/// Verifies `TypeDiffStep`, `SecondaryDiagnosticSpan`, and `format_styled_diagnostic` output.
///
/// # Errors
/// Returns an [`OlangError`] if multi-span errortrace rendering fails.
#[test]
fn styled_errortraces_cover_all_branches() -> OlangResult<()> {
    use olang_error::{
        DiagnosticColorMode, DiagnosticErrorStyle, SecondaryDiagnosticSpan, TerminalAnsiSupport,
        TypeDiffStep,
    };

    let sec = SecondaryDiagnosticSpan {
        file: PathBuf::from("lib.mli"),
        line: 12,
        column: 5,
        label: String::from("expected signature declared here"),
    };
    let step_full = TypeDiffStep {
        expected_head: String::from("int list"),
        actual_head: String::from("float list"),
        secondary_span: Some(clone_via_trait(&sec)),
        suggestion: Some(String::from("convert elements via Int.of_float")),
    };
    let step_minimal = TypeDiffStep {
        expected_head: String::from("int"),
        actual_head: String::from("float"),
        secondary_span: None,
        suggestion: None,
    };
    check(
        clone_via_trait(&step_full) != step_minimal && !format!("{sec:?}{step_full:?}").is_empty(),
        "TypeDiffStep traits",
    )?;

    let ty_err = OlangError::TypeMismatch {
        file: PathBuf::from("main.ml"),
        line: 3,
        column: 9,
        expected_ty: String::from("int list"),
        actual_ty: String::from("float list"),
        detail: String::from("head mismatch"),
    };
    let trace = [step_full, step_minimal];
    let rendered_plain = ty_err
        .format_styled_diagnostic(
            DiagnosticErrorStyle::Contextual,
            DiagnosticColorMode::Never,
            TerminalAnsiSupport::Supported,
            &trace,
        )
        .unwrap_or_default();
    let rendered_ansi = ty_err
        .format_styled_diagnostic(
            DiagnosticErrorStyle::Contextual,
            DiagnosticColorMode::Always,
            TerminalAnsiSupport::Unsupported,
            &trace,
        )
        .unwrap_or_default();
    let rendered_short = ty_err
        .format_styled_diagnostic(
            DiagnosticErrorStyle::Short,
            DiagnosticColorMode::Auto,
            TerminalAnsiSupport::Unsupported,
            &trace,
        )
        .unwrap_or_default();
    let rendered_empty = ty_err
        .format_styled_diagnostic(
            DiagnosticErrorStyle::Contextual,
            DiagnosticColorMode::Never,
            TerminalAnsiSupport::Unsupported,
            &[],
        )
        .unwrap_or_default();
    check(
        rendered_plain.contains("trace:")
            && rendered_plain.contains("lib.mli:12:5: note:")
            && rendered_plain.contains("help: convert elements")
            && rendered_ansi.contains("\x1b[1;31merror:\x1b[0m")
            && rendered_ansi.contains("\x1b[1;36mtrace:\x1b[0m")
            && !rendered_short.contains("trace:")
            && rendered_empty == rendered_short,
        "format_styled_diagnostic contextual/short/ansi",
    )
}

/// Verifies `DynlinkErrorKind` (all 11 constructors), `inconsistent_assumptions`, and Phase 1A `OlangError` variants.
///
/// # Errors
/// Returns an [`OlangError`] if variant formatting or source chaining fails.
#[test]
fn dynlink_error_kinds_and_phase1a_variants_cover_all_branches() -> OlangResult<()> {
    use olang_error::{
        DiagnosticColorMode, DiagnosticErrorStyle, DynlinkErrorKind, TerminalAnsiSupport,
    };

    let inc = OlangError::inconsistent_assumptions("App", "Util", "aaaa", "bbbb", "util.cmi");
    check(
        inc.to_string()
            .contains("expected SHA-256 aaaa, observed bbbb")
            && inc
                .format_styled_diagnostic(
                    DiagnosticErrorStyle::Contextual,
                    DiagnosticColorMode::Never,
                    TerminalAnsiSupport::Unsupported,
                    &[],
                )
                .is_none(),
        "inconsistent_assumptions helper",
    )?;

    let dynlink_kinds = [
        DynlinkErrorKind::NotABytecodeFile(String::from("bad.cmxs")),
        DynlinkErrorKind::InconsistentImport(String::from("Stdlib__List")),
        DynlinkErrorKind::UnavailableUnit(String::from("Secret")),
        DynlinkErrorKind::UnsafeFile,
        DynlinkErrorKind::LinkingError {
            file: String::from("p.cmxs"),
            detail: String::from("undef sym"),
        },
        DynlinkErrorKind::CorruptedInterface(String::from("Foo")),
        DynlinkErrorKind::CannotOpenDynamicLibrary(String::from("dlopen failed")),
        DynlinkErrorKind::LibraryModuleInitializersFailed(String::from("Failure(\"boom\")")),
        DynlinkErrorKind::InconsistentImplementation(String::from("Bar")),
        DynlinkErrorKind::ModuleAlreadyLoaded(String::from("Plugin")),
        DynlinkErrorKind::PrivateLibraryCannotImplementInterface(String::from("Api")),
    ];
    for kind in &dynlink_kinds {
        let err = OlangError::DynlinkError {
            plugin_path: PathBuf::from("plugin.cmxs"),
            kind: clone_via_trait(kind),
        };
        check(
            kind == &clone_via_trait(kind)
                && !kind.to_string().is_empty()
                && !format!("{kind:?}").is_empty()
                && !err.to_string().is_empty()
                && err.source().is_none()
                && err.format_compiler_diagnostic().is_none(),
            "DynlinkErrorKind & OlangError::DynlinkError",
        )?;
    }
    check(
        DynlinkErrorKind::UnsafeFile != DynlinkErrorKind::UnavailableUnit(String::from("X")),
        "DynlinkErrorKind ne",
    )?;

    for err in [
        OlangError::BinaryArtifactCodec {
            path: PathBuf::from("m.cmi"),
            format: "cmi",
            expected_version: 2,
            observed_version: 1,
            reason: String::from("legacy text envelope"),
        },
        OlangError::PpxBridgeProtocol {
            rewriter: String::from("ppx_deriving"),
            stage: "decode-ast",
            reason: String::from("magic mismatch"),
        },
        OlangError::StackOverflowRecovered {
            domain_id: 0,
            fault_addr: 0x7fff_0000,
            context: String::from("fiber-guard-page"),
        },
    ] {
        check(
            !err.to_string().is_empty()
                && !format!("{err:?}").is_empty()
                && err.source().is_none()
                && err.format_compiler_diagnostic().is_none(),
            "Phase 1A infra OlangError variants",
        )?;
    }

    let alert_err = OlangError::FatalAlert {
        file: PathBuf::from("use.ml"),
        line: 14,
        column: 3,
        alert_name: String::from("deprecated"),
        message: String::from("use New_api.run"),
    };
    check(
        !alert_err.to_string().is_empty()
            && !format!("{alert_err:?}").is_empty()
            && alert_err.source().is_none()
            && alert_err
                .format_compiler_diagnostic()
                .unwrap_or_default()
                .contains("alert deprecated: use New_api.run"),
        "OlangError::FatalAlert compiler diagnostic",
    )
}

/// Verifies `OlangError::UnsupportedOcamlStandard` display, debug, and compiler diagnostic formatting.
///
/// # Errors
/// Returns [`OlangError`] if formatting assertions fail.
#[test]
fn unsupported_ocaml_standard_variant_formats_cleanly() -> OlangResult<()> {
    let std_err = OlangError::UnsupportedOcamlStandard {
        file: PathBuf::from("era.ml"),
        line: 4,
        column: 9,
        feature: String::from("labeled tuple"),
        required_standard: "ocaml5.4",
        active_standard: "ocaml5.2",
    };
    check(
        !std_err.to_string().is_empty()
            && !format!("{std_err:?}").is_empty()
            && std_err.source().is_none()
            && std_err
                .format_compiler_diagnostic()
                .unwrap_or_default()
                .contains("labeled tuple requires ocaml5.4 (active target standard: ocaml5.2)"),
        "OlangError::UnsupportedOcamlStandard compiler diagnostic",
    )
}

/// Verifies multi-language hygiene, line-limit, script coverage, dynlib, and VM compare `OlangError` variants.
///
/// # Errors
/// Returns [`OlangError`] if any variant display, debug, `source()`, or diagnostic formatting fails.
#[test]
fn multi_language_quality_and_unified_runtime_variants_format_cleanly() -> OlangResult<()> {
    use olang_error::{BackendFault, BuilderFault, LlvmBuilderFault, MockCodegenFault};
    use std::collections::HashSet;

    let variants = [
        OlangError::FileLineLimitExceeded {
            file: PathBuf::from("big.rs"),
            line_count: 2001,
            max_lines: 2000,
        },
        OlangError::PythonHygieneViolation {
            file: PathBuf::from("tests/lit.cfg.py"),
            line: 18,
            construct: String::from("missing return type annotation"),
        },
        OlangError::ShellHygieneViolation {
            file: PathBuf::from("benchmarks/run_benchmarks.sh"),
            line: 24,
            construct: String::from("unquoted variable expansion"),
        },
        OlangError::ScriptCoverageViolation {
            language: "Python",
            file: PathBuf::from("tests/olang_lit_support.py"),
            metric: "branches",
            percent_bps: 9800,
            uncovered_count: 1,
        },
        OlangError::dynamic_library_op("plugin.cmxs", "open", "dlopen returned NULL"),
        OlangError::vm_filesystem_op("virtual.ml", "read", "file not found"),
        OlangError::VmFunctionalCompare {
            detail: "Invalid_argument(\"compare: functional value\")",
        },
        OlangError::FiberContinuationAlreadyResumed,
    ];
    for err in &variants {
        check(
            !err.to_string().is_empty()
                && !format!("{err:?}").is_empty()
                && err.source().is_none()
                && err.format_sema_diagnostic().is_none()
                && err.format_compiler_diagnostic().is_none(),
            "Wave 00 OlangError variants display/debug/source/diagnostic",
        )?;
    }

    let mut bf_set = HashSet::new();
    let _ = bf_set.insert(clone_via_trait(&BuilderFault::default()));
    let _ = bf_set.insert(BuilderFault::FailModuleVerify);

    let mut lbf_set = HashSet::new();
    let _ = lbf_set.insert(clone_via_trait(&LlvmBuilderFault::default()));
    let _ = lbf_set.insert(LlvmBuilderFault::FailResultExtract);

    let mut cbf_set = HashSet::new();
    let _ = cbf_set.insert(clone_via_trait(&BackendFault::default()));
    let _ = cbf_set.insert(BackendFault::InvalidAssemblyUtf8);

    let mut mcf_set = HashSet::new();
    let _ = mcf_set.insert(clone_via_trait(&MockCodegenFault::default()));
    let _ = mcf_set.insert(MockCodegenFault::ArtifactEmission);

    check(
        bf_set.len() == 2
            && lbf_set.len() == 2
            && cbf_set.len() == 2
            && mcf_set.len() == 2
            && !format!(
                "{:?}{:?}{:?}{:?}",
                BuilderFault::FailOpBuild,
                LlvmBuilderFault::FailOpBuild,
                BackendFault::NullTargetMachine,
                MockCodegenFault::PassPipeline
            )
            .is_empty(),
        "centralized fault mode enums exercise Clone/Debug/Default/Eq/Hash",
    )
}
