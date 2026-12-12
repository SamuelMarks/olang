// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration and CLI binary tests achieving 100% function, line, region, and branch coverage for `olang-fc1`.

use std::path::{Path, PathBuf};
use std::process::Command;

use olang_error::{OlangError, OlangResult};
use olang_fc1::{
    Fc1Command, Fc1Execution, Fc1SourceInput, execute_fc1, execute_fc1_full,
    execute_fc1_with_backend, format_fc1_error,
};
use olang_mlir::{MlirBackendPort, VerifiedMlirText};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_types::modes::FrontendPhase;

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure label.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "fc1_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Generic `Clone` helper avoiding `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Value to clone.
///
/// # Returns
/// Cloned value.
fn clone_val<T: Clone>(val: &T) -> T {
    val.clone()
}

/// [`MlirBackendPort`] test double simulating dialect registration failure for `-emit-hloml`/`-emit-oml`/`-emit-llvm-dialect`.
#[derive(Debug)]
struct FailingMlirBackend;

impl MlirBackendPort for FailingMlirBackend {
    fn register_irdl_dialect(&mut self, dialect_name: &str, _irdl_source: &str) -> OlangResult<()> {
        Err(OlangError::MlirIrdlRegistration {
            dialect: dialect_name.to_owned(),
            reason: String::from("simulated registration error"),
        })
    }

    fn parse_and_verify(
        &self,
        artifact_name: &str,
        _mlir_source: &str,
    ) -> OlangResult<VerifiedMlirText> {
        Err(OlangError::MlirVerification {
            artifact: artifact_name.to_owned(),
            diagnostic: String::from("simulated parse error"),
        })
    }

    fn build_and_verify_module(
        &self,
        artifact_name: &str,
        _module_spec: &olang_mlir::builder::MlirModuleSpec,
    ) -> OlangResult<VerifiedMlirText> {
        Err(OlangError::MlirVerification {
            artifact: artifact_name.to_owned(),
            diagnostic: String::from("simulated build error"),
        })
    }

    fn registered_dialects(&self) -> &[String] {
        &[]
    }
}

/// Exercises `Fc1SourceInput`, `Fc1Command::parse`, `execute_fc1_full`, and `format_fc1_error`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn fc1_driver_covers_all_phases_branches_and_binary() -> OlangResult<()> {
    let ml_in = Fc1SourceInput::parse("demo.ml")?;
    let iface_input = Fc1SourceInput::parse("demo.mli")?;
    check(
        ml_in.as_path() == Path::new("demo.ml")
            && iface_input.as_path() == Path::new("demo.mli")
            && ml_in == clone_val(&ml_in)
            && ml_in != iface_input
            && !format!("{ml_in:?}{iface_input:?}").is_empty(),
        "Fc1SourceInput",
    )?;
    check(
        Fc1SourceInput::parse("demo.txt").is_err(),
        "bad ext rejected",
    )?;

    let ver_cmd = Fc1Command::parse(&[String::from("--version")])?;
    let default_cmd = Fc1Command::parse(&[String::from("demo.ml")])?;
    let explicit_cmd = Fc1Command::parse(&[
        String::from("-I"),
        String::from("inc"),
        String::from("-o"),
        String::from("demo.ocmi"),
        String::from("-emit-oml"),
        String::from("demo.mli"),
    ])?;
    check(
        ver_cmd == Fc1Command::ShowVersion
            && ver_cmd == clone_val(&ver_cmd)
            && ver_cmd != default_cmd
            && explicit_cmd
                == Fc1Command::RunPhase {
                    phase: FrontendPhase::EmitOml,
                    input: iface_input,
                    include_dirs: vec![PathBuf::from("inc")],
                    output_path: Some(PathBuf::from("demo.ocmi")),
                }
            && !format!("{ver_cmd:?}{explicit_cmd:?}").is_empty(),
        "Fc1Command parse/eq/debug",
    )?;

    for bad_args in [
        vec![],
        vec![String::from("-dump-tokens")],
        vec![String::from("-I")],
        vec![String::from("-o")],
        vec![String::from("-bad-flag"), String::from("a.ml")],
        vec![String::from("a.txt")],
        vec![String::from("a.ml"), String::from("b.ml")],
    ] {
        check(
            Fc1Command::parse(&bad_args).is_err(),
            "bad fc1 args rejected",
        )?;
    }

    check_fc1_live_phases(&ver_cmd, &default_cmd, &explicit_cmd)
}

/// Exercises `execute_fc1_full` across all 9 frontend, semantic, `hloml`, `oml`, and `llvm` phases.
///
/// # Arguments
/// * `ver_cmd` - `--version` [`Fc1Command`].
/// * `default_cmd` - Default `-fsyntax-only` [`Fc1Command`].
/// * `explicit_cmd` - `-emit-oml demo.mli` [`Fc1Command`].
///
/// # Errors
/// Returns [`OlangError`] on unexpected phase execution results.
fn check_fc1_live_phases(
    ver_cmd: &Fc1Command,
    default_cmd: &Fc1Command,
    explicit_cmd: &Fc1Command,
) -> OlangResult<()> {
    let mem = InMemoryFs::new();
    let empty_exec = Fc1Execution::default();
    check(
        empty_exec == clone_val(&empty_exec) && !format!("{empty_exec:?}").is_empty(),
        "Fc1Execution traits",
    )?;
    check(
        execute_fc1(ver_cmd, &mem)?.contains("olang-fc1 0.0.2"),
        "execute_fc1 --version",
    )?;
    let missing_err = execute_fc1(default_cmd, &mem);
    let Err(io_err) = missing_err else {
        return check(false, "missing source file err");
    };
    check(
        format_fc1_error(&io_err).starts_with("olang-fc1 error:"),
        "non-source diagnostic formatted",
    )?;

    mem.write_bytes(
        Path::new("demo.ml"),
        b"let x = 42
",
    )?;
    mem.write_bytes(
        Path::new("demo.mli"),
        b"val x : int
",
    )?;
    mem.write_bytes(Path::new("empty.mli"), b"")?;
    mem.write_bytes(
        Path::new("warn.ml"),
        b"let f = function true -> 1
",
    )?;

    let prep_cmd = Fc1Command::parse(&[String::from("-E"), String::from("demo.ml")])?;
    let tok_cmd = Fc1Command::parse(&[String::from("-dump-tokens"), String::from("demo.ml")])?;
    let unparse_ml =
        Fc1Command::parse(&[String::from("-fdebug-unparse"), String::from("demo.ml")])?;
    let unparse_mli =
        Fc1Command::parse(&[String::from("-fdebug-unparse"), String::from("demo.mli")])?;
    let sema_ml = Fc1Command::parse(&[String::from("-fsyntax-only"), String::from("warn.ml")])?;
    let sema_mli = Fc1Command::parse(&[String::from("-fsyntax-only"), String::from("demo.mli")])?;
    let sym_ml = Fc1Command::parse(&[
        String::from("-fdebug-dump-symbols"),
        String::from("demo.ml"),
    ])?;
    let sym_mli = Fc1Command::parse(&[
        String::from("-fdebug-dump-symbols"),
        String::from("demo.mli"),
    ])?;
    let cmi_ml = Fc1Command::parse(&[
        String::from("-emit-cmi"),
        String::from("-o"),
        String::from("out.ocmi"),
        String::from("demo.ml"),
    ])?;
    let cmi_mli = Fc1Command::parse(&[String::from("-emit-cmi"), String::from("demo.mli")])?;
    let cmi_empty = Fc1Command::parse(&[String::from("-emit-cmi"), String::from("empty.mli")])?;
    let hloml_ml = Fc1Command::parse(&[String::from("-emit-hloml"), String::from("demo.ml")])?;
    let hloml_mli = Fc1Command::parse(&[String::from("-emit-hloml"), String::from("demo.mli")])?;
    let oml_ml = Fc1Command::parse(&[String::from("-emit-oml"), String::from("demo.ml")])?;
    let llvm_ml =
        Fc1Command::parse(&[String::from("-emit-llvm-dialect"), String::from("demo.ml")])?;
    let llvm_mli =
        Fc1Command::parse(&[String::from("-emit-llvm-dialect"), String::from("demo.mli")])?;

    let warn_res = execute_fc1_full(&sema_ml, &mem)?;
    check(
        execute_fc1(&prep_cmd, &mem)?.contains("let x = 42")
            && execute_fc1(&tok_cmd, &mem)?.contains("INT(42)")
            && execute_fc1(&unparse_ml, &mem)?.contains("let x = 42")
            && execute_fc1(&unparse_mli, &mem)?.contains("val x : int")
            && warn_res.stdout.is_empty()
            && warn_res.stderr.contains("not exhaustive")
            && execute_fc1_full(&sema_mli, &mem)?.stderr.is_empty()
            && execute_fc1(&sym_ml, &mem)?.contains("x : val int")
            && execute_fc1(&sym_mli, &mem)?.contains("x : val int")
            && execute_fc1(&cmi_ml, &mem)?.contains("val x : int")
            && mem.exists(Path::new("out.ocmi"))
            && execute_fc1(&cmi_mli, &mem)?.contains("val x : int")
            && execute_fc1(&cmi_empty, &mem)?.is_empty(),
        "live frontend and semantic phases",
    )?;
    check_fc1_mlir_phases(
        &mem,
        explicit_cmd,
        &hloml_ml,
        &hloml_mli,
        &oml_ml,
        &llvm_ml,
        &llvm_mli,
    )?;
    check_fc1_error_propagation(&mem)
}

/// Exercises `-emit-hloml`, `-emit-oml`, and `-emit-llvm-dialect` phases plus backend failures.
///
/// # Arguments
/// * `mem` - Populated [`InMemoryFs`].
/// * `explicit_cmd` - `-emit-oml demo.mli` [`Fc1Command`].
/// * `hloml_ml` - `-emit-hloml demo.ml` [`Fc1Command`].
/// * `hloml_mli` - `-emit-hloml demo.mli` [`Fc1Command`].
/// * `oml_ml` - `-emit-oml demo.ml` [`Fc1Command`].
/// * `llvm_ml` - `-emit-llvm-dialect demo.ml` [`Fc1Command`].
/// * `llvm_mli` - `-emit-llvm-dialect demo.mli` [`Fc1Command`].
///
/// # Errors
/// Returns [`OlangError`] on unexpected MLIR emission or failure-propagation results.
fn check_fc1_mlir_phases(
    mem: &InMemoryFs,
    explicit_cmd: &Fc1Command,
    hloml_ml: &Fc1Command,
    hloml_mli: &Fc1Command,
    oml_ml: &Fc1Command,
    llvm_ml: &Fc1Command,
    llvm_mli: &Fc1Command,
) -> OlangResult<()> {
    check(
        execute_fc1(hloml_ml, mem)?.contains("hloml.const_int")
            && execute_fc1(hloml_mli, mem)?.contains("hloml.const_unit")
            && execute_fc1(oml_ml, mem)?.contains("oml.tag_int")
            && execute_fc1(explicit_cmd, mem)?.contains("!oml.domain_state")
            && execute_fc1(llvm_ml, mem)?.contains("@olang_frametable_")
            && execute_fc1(llvm_mli, mem)?.contains("llvm.func"),
        "hloml, oml, and llvm-dialect phases",
    )?;
    let mut fail_be = FailingMlirBackend;
    check(
        !format!("{fail_be:?}").is_empty()
            && fail_be.parse_and_verify("x", "").is_err()
            && fail_be
                .build_and_verify_module("x", &olang_mlir::builder::MlirModuleSpec::default())
                .is_err()
            && fail_be.registered_dialects().is_empty(),
        "FailingMlirBackend methods covered",
    )?;
    for mlir_cmd in [hloml_ml, hloml_mli, oml_ml, llvm_ml] {
        check(
            execute_fc1_with_backend(mlir_cmd, mem, &mut fail_be).is_err(),
            "MLIR backend failure propagated",
        )?;
    }

    // Verify imported `.ocmx` direct-call lowering in `-emit-hloml` and `-emit-oml`:
    mem.write_bytes(Path::new("/ocmx_inc/extm.mli"), b"val inc : int -> int\n")?;
    let cmi_ext = Fc1Command::parse(&[
        String::from("-emit-cmi"),
        String::from("-o"),
        String::from("/ocmx_inc/extm.ocmi"),
        String::from("/ocmx_inc/extm.mli"),
    ])?;
    let _ = execute_fc1(&cmi_ext, mem)?;
    let ocmx = olang_codegen::OcmxSummary {
        unit_name: olang_types::compiler::UpperIdent::new("Extm")?,
        target_triple: olang_types::compiler::TargetTriple::new("aarch64-apple-darwin")?,
        opt_level: olang_types::compiler::OptimizationLevel::O2,
        exported_symbols: vec![olang_codegen::OcmxExportSymbol::new(
            olang_types::paths::NonEmptyText::new("inc")?,
            olang_codegen::ExactArity::new(1)?,
            olang_codegen::UncurriedSymbolName::new("Extm__inc")?,
        )],
        constant_closures: Vec::new(),
        inlineable_functions: Vec::new(),
    };
    ocmx.write_to_fs(mem, Path::new("/ocmx_inc/extm.ocmx"))?;
    mem.write_bytes(Path::new("use_extm.ml"), b"let y = Extm.inc 41\n")?;
    let fc1_hloml_ocmx = Fc1Command::parse(&[
        String::from("-emit-hloml"),
        String::from("-I"),
        String::from("/ocmx_inc"),
        String::from("use_extm.ml"),
    ])?;
    let fc1_oml_ocmx = Fc1Command::parse(&[
        String::from("-emit-oml"),
        String::from("-I"),
        String::from("/ocmx_inc"),
        String::from("use_extm.ml"),
    ])?;
    check(
        execute_fc1(&fc1_hloml_ocmx, mem)?.contains("Extm__inc")
            && execute_fc1(&fc1_oml_ocmx, mem)?.contains("oml.direct_call"),
        "fc1 ocmx direct_call lowering",
    )?;
    Ok(())
}

/// Covers `--hloml-stack-alloc` CLI parsing, lowering, and error paths in `olang-fc1`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn fc1_stack_alloc_flag_covered() -> OlangResult<()> {
    let mem = InMemoryFs::new();
    mem.write_bytes(
        Path::new("sa_fc1.ml"),
        b"let f x y = let p = (x, y) in let a, b = p in a + b\n",
    )?;
    mem.write_bytes(Path::new("/empty_inc/readme.txt"), b"ok")?;
    let sa_cmd = Fc1Command::parse(&[
        String::from("--hloml-stack-alloc"),
        String::from("-I"),
        String::from("/empty_inc"),
        String::from("sa_fc1.ml"),
    ])?;
    check(
        sa_cmd == clone_val(&sa_cmd)
            && !format!("{sa_cmd:?}").is_empty()
            && execute_fc1(&sa_cmd, &mem)?.contains("func.func"),
        "fc1 --hloml-stack-alloc ok",
    )?;
    let mut fail_be = FailingMlirBackend;
    check(
        execute_fc1_with_backend(&sa_cmd, &mem, &mut fail_be).is_err(),
        "fc1 --hloml-stack-alloc backend error",
    )?;
    let sa_missing = Fc1Command::parse(&[
        String::from("--hloml-stack-alloc"),
        String::from("missing_sa.ml"),
    ])?;
    check(
        execute_fc1(&sa_missing, &mem).is_err(),
        "fc1 --hloml-stack-alloc missing file error",
    )?;
    let sa_bad_ty = Fc1Command::parse(&[
        String::from("--hloml-stack-alloc"),
        String::from("bad_ty.ml"),
    ])?;
    mem.write_bytes(Path::new("bad_ty.ml"), br#"let z : int = "bad""#)?;
    check(
        execute_fc1(&sa_bad_ty, &mem).is_err(),
        "fc1 --hloml-stack-alloc sema error",
    )?;
    let sa_bad_ocmx = Fc1Command::parse(&[
        String::from("--hloml-stack-alloc"),
        String::from("-I"),
        String::from("/bad_ocmx_dir"),
        String::from("sa_fc1.ml"),
    ])?;
    mem.write_bytes(Path::new("/bad_ocmx_dir/corrupt.ocmx"), b"bad")?;
    check(
        execute_fc1(&sa_bad_ocmx, &mem).is_err(),
        "fc1 --hloml-stack-alloc ocmx error",
    )?;
    Ok(())
}

/// Exercises error propagation and `format_fc1_error` branches across `olang-fc1` phases.
///
/// # Arguments
/// * `mem` - Populated [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] if any expected error fails to propagate.
fn check_fc1_error_propagation(mem: &InMemoryFs) -> OlangResult<()> {
    mem.write_bytes(
        Path::new("bad_syn.ml"),
        b"let = 1
",
    )?;
    mem.write_bytes(
        Path::new("bad_syn.mli"),
        b"val : int
",
    )?;
    mem.write_bytes(Path::new("bad_ty.ml"), br#"let x : int = "s""#)?;
    mem.write_bytes(Path::new("bad_ty.mli"), b"val x : missing_ty")?;
    mem.write_bytes(Path::new("bad_dir.ml"), br#"# 0 "bad.ml""#)?;
    mem.write_bytes(Path::new("bad_lex.ml"), b"(* unclosed")?;

    for raw in [
        vec![String::from("-fdebug-unparse"), String::from("bad_syn.ml")],
        vec![String::from("-fdebug-unparse"), String::from("bad_syn.mli")],
        vec![String::from("-fsyntax-only"), String::from("bad_ty.ml")],
        vec![String::from("-fsyntax-only"), String::from("bad_ty.mli")],
        vec![
            String::from("-fdebug-dump-symbols"),
            String::from("bad_ty.ml"),
        ],
        vec![
            String::from("-fdebug-dump-symbols"),
            String::from("bad_ty.mli"),
        ],
        vec![String::from("-emit-cmi"), String::from("bad_ty.ml")],
        vec![String::from("-emit-cmi"), String::from("bad_ty.mli")],
        vec![String::from("-emit-hloml"), String::from("bad_ty.ml")],
        vec![String::from("-emit-hloml"), String::from("bad_ty.mli")],
        vec![String::from("-emit-oml"), String::from("bad_ty.ml")],
        vec![
            String::from("-emit-llvm-dialect"),
            String::from("bad_ty.ml"),
        ],
        vec![String::from("-E"), String::from("bad_dir.ml")],
        vec![String::from("-dump-tokens"), String::from("bad_lex.ml")],
    ] {
        let cmd = Fc1Command::parse(&raw)?;
        let Err(err) = execute_fc1(&cmd, mem) else {
            return check(false, "expected phase error");
        };
        check(
            format_fc1_error(&err).contains(": error:"),
            "source diagnostic formatted",
        )?;
    }
    Ok(())
}

/// Exercises the compiled `olang-fc1` CLI binary exit codes on `--version` and invalid inputs.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn fc1_binary_cli_exit_codes_covered() -> OlangResult<()> {
    let bin = env!("CARGO_BIN_EXE_olang-fc1");
    let ok_out = Command::new(bin)
        .arg("--version")
        .output()
        .map_err(|err| OlangError::io(bin, err))?;
    check(ok_out.status.success(), "binary --version exit 0")?;

    let err_out = Command::new(bin)
        .args(["-dump-tokens", "/nonexistent_fc1_input.ml"])
        .output()
        .map_err(|err| OlangError::io(bin, err))?;
    check(
        !err_out.status.success(),
        "binary unimplemented/missing exit 1",
    )?;
    Ok(())
}

/// Covers `--target` and `--gc-mode` CLI flags and [`Fc1Command::EmitLlvmDialectWithGc`] execution.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn fc1_target_and_gc_mode_flags_covered() -> OlangResult<()> {
    let mem = InMemoryFs::new();
    mem.write_bytes(
        Path::new("wasm_demo.ml"),
        b"let add (x : int) (y : int) : int = x + y [@@wasm_export \"add\"]\n",
    )?;
    mem.write_bytes(Path::new("wasm_warn.ml"), b"let f = function true -> 1\n")?;

    let cmd_target_space = Fc1Command::parse(&[
        String::from("--target"),
        String::from("wasm32-wasip1"),
        String::from("-emit-llvm-dialect"),
        String::from("-I"),
        String::from("inc_w"),
        String::from("wasm_demo.ml"),
    ])?;
    let cmd_target_eq = Fc1Command::parse(&[
        String::from("--target=wasm32-unknown-unknown"),
        String::from("-emit-llvm-dialect"),
        String::from("wasm_warn.ml"),
    ])?;
    let cmd_target_oml = Fc1Command::parse(&[
        String::from("--target=wasm32-wasip1"),
        String::from("-emit-oml"),
        String::from("wasm_demo.ml"),
    ])?;
    let cmd_gc_wasm = Fc1Command::parse(&[
        String::from("--gc-mode=wasm-shadow-stack"),
        String::from("wasm_demo.ml"),
    ])?;
    let cmd_gc_shadow = Fc1Command::parse(&[
        String::from("--gc-mode"),
        String::from("shadow-stack"),
        String::from("wasm_demo.ml"),
    ])?;
    let cmd_gc_sp = Fc1Command::parse(&[
        String::from("--target=wasm32-wasip1"),
        String::from("--gc-mode=statepoints"),
        String::from("wasm_demo.ml"),
    ])?;

    let wasm_ir = execute_fc1(&cmd_target_space, &mem)?;
    let warn_exec = execute_fc1_full(&cmd_target_eq, &mem)?;
    let shadow_ir = execute_fc1(&cmd_gc_shadow, &mem)?;
    let sp_ir = execute_fc1(&cmd_gc_sp, &mem)?;
    check(
        wasm_ir.contains("wasm-export-name")
            && !wasm_ir.contains("@olang_frametable_")
            && warn_exec.stderr.contains("not exhaustive")
            && execute_fc1(&cmd_target_oml, &mem)?.contains("oml.c_call_noalloc")
            && execute_fc1(&cmd_gc_wasm, &mem)?.contains("wasm-export-name")
            && shadow_ir.contains("@olang_frametable_")
            && sp_ir.contains("statepoint-example"),
        "target and gc-mode lowering modes verified",
    )?;

    let mut fail_be = FailingMlirBackend;
    check(
        execute_fc1_with_backend(&cmd_gc_wasm, &mem, &mut fail_be).is_err(),
        "EmitLlvmDialectWithGc propagates backend failure",
    )?;
    let missing_cmd = Fc1Command::parse(&[
        String::from("--gc-mode=wasm-shadow-stack"),
        String::from("missing_wasm.ml"),
    ])?;
    check(
        execute_fc1(&missing_cmd, &mem).is_err(),
        "EmitLlvmDialectWithGc propagates missing input file error",
    )?;
    for bad in [
        vec![String::from("--target")],
        vec![String::from("--gc-mode")],
        vec![String::from("--target=invalid"), String::from("a.ml")],
        vec![String::from("--gc-mode=invalid"), String::from("a.ml")],
    ] {
        check(
            Fc1Command::parse(&bad).is_err(),
            "bad target/gc-mode rejected",
        )?;
    }
    Ok(())
}
