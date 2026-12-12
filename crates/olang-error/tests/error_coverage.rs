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
