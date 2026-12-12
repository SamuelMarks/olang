// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration and CLI binary tests achieving 100% function, line, region, and branch coverage for `olang-opt`.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use olang_error::{OlangError, OlangResult};
use olang_mlir::{MeliorBackend, MlirBackendPort, VerifiedMlirText};
use olang_opt::{OlangOptArgs, OptAction, OptInputSource, execute_olang_opt};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_types::{compiler::OptPassPipeline, paths::MlirSourcePath};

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
            tool: "opt_coverage",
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

/// Safe [`MlirBackendPort`] stub simulating IRDL registration failure.
#[derive(Debug)]
struct FailingBackend;

impl MlirBackendPort for FailingBackend {
    fn register_irdl_dialect(&mut self, dialect_name: &str, _irdl_source: &str) -> OlangResult<()> {
        Err(OlangError::MlirIrdlRegistration {
            dialect: dialect_name.to_owned(),
            reason: String::from("simulated failure"),
        })
    }

    fn parse_and_verify(
        &self,
        _artifact_name: &str,
        mlir_source: &str,
    ) -> OlangResult<VerifiedMlirText> {
        Ok(VerifiedMlirText::new(mlir_source.to_owned()))
    }

    fn build_and_verify_module(
        &self,
        artifact_name: &str,
        _module_spec: &olang_mlir::builder::MlirModuleSpec,
    ) -> OlangResult<VerifiedMlirText> {
        Err(OlangError::MlirVerification {
            artifact: artifact_name.to_owned(),
            diagnostic: String::from("simulated build failure"),
        })
    }

    fn registered_dialects(&self) -> &[String] {
        &[]
    }
}

/// Covers `OlangOptArgs::parse` and roundtrip `execute_olang_opt` paths.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn olang_opt_library_covers_all_branches_and_regions() -> OlangResult<()> {
    let args_default = OlangOptArgs::parse(&[])?;
    let args_dash = OlangOptArgs::parse(&[String::from("--roundtrip"), String::from("-")])?;
    let args_file =
        OlangOptArgs::parse(&[String::from("--verify-diagnostics"), String::from("a.mlir")])?;
    let args_dump = OlangOptArgs::parse(&[String::from("--dump-dialects")])?;

    check(
        args_default == args_dash
            && args_default == clone_val(&args_default)
            && args_default != args_file
            && OptAction::RoundtripPrint == clone_val(&OptAction::RoundtripPrint)
            && OptAction::RoundtripPrint != OptAction::VerifyDiagnostics
            && OptInputSource::Stdin == clone_val(&OptInputSource::Stdin)
            && OptInputSource::Stdin != OptInputSource::File(MlirSourcePath::new("a.mlir")?)
            && !format!("{args_default:?}{args_file:?}").is_empty(),
        "OlangOptArgs eq/debug",
    )?;

    for bad_cli in [
        vec![String::from("--bad")],
        vec![String::from("a.mlir"), String::from("-")],
        vec![String::from("a.mlir"), String::from("b.mlir")],
        vec![String::from("bad.txt")],
    ] {
        check(OlangOptArgs::parse(&bad_cli).is_err(), "bad cli rejected")?;
    }

    let mem = InMemoryFs::new();
    let mut failing = FailingBackend;
    check(
        failing
            .build_and_verify_module("x", &olang_mlir::builder::MlirModuleSpec::default())
            .is_err(),
        "failing build_and_verify_module covered",
    )?;
    check(
        execute_olang_opt(&args_dump, &mem, "", &mut failing).is_err(),
        "registration failure propagated",
    )?;

    let mut b0 = MeliorBackend::new();
    let dumped = execute_olang_opt(&args_dump, &mem, "", &mut b0)?;
    check(
        dumped.lines().collect::<Vec<_>>() == ["hloml", "oml"],
        "dump dialects",
    )?;

    let valid_mod = r#"module {
  func.func @u() -> !hloml.unit {
    %0 = "hloml.const_unit"() : () -> !hloml.unit
    return %0 : !hloml.unit
  }
}
"#;
    let mut b1 = MeliorBackend::new();
    let rt_stdin = execute_olang_opt(&args_default, &mem, valid_mod, &mut b1)?;
    check(rt_stdin.contains("hloml.const_unit"), "roundtrip stdin ok")?;
    let mut b2 = MeliorBackend::new();
    check(
        execute_olang_opt(&args_default, &mem, "bad mlir", &mut b2).is_err(),
        "roundtrip stdin parse err",
    )?;

    let args_rt_file = OlangOptArgs::parse(&[String::from("/v/ok.mlir")])?;
    let mut b3 = MeliorBackend::new();
    check(
        execute_olang_opt(&args_rt_file, &mem, "", &mut b3).is_err(),
        "roundtrip missing file err",
    )?;
    mem.write_bytes(Path::new("/v/ok.mlir"), valid_mod.as_bytes())?;
    let mut b4 = MeliorBackend::new();
    let rt_file = execute_olang_opt(&args_rt_file, &mem, "", &mut b4)?;
    check(rt_file.contains("hloml.const_unit"), "roundtrip file ok")?;
    mem.write_bytes(Path::new("/v/bad.mlir"), b"bad mlir")?;
    let args_rt_bad = OlangOptArgs::parse(&[String::from("/v/bad.mlir")])?;
    let mut b5 = MeliorBackend::new();
    check(
        execute_olang_opt(&args_rt_bad, &mem, "", &mut b5).is_err(),
        "roundtrip file parse err",
    )?;
    Ok(())
}

/// Covers all `OptPassPipeline` CLI flags (`--hloml-canonicalize`, `--hloml-opt`,
/// `--convert-hloml-to-oml`, `--oml-opt`, `--convert-oml-to-llvm`, `--O2`) over stdin and files.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn olang_opt_pass_pipelines_cover_all_flags_and_inputs() -> OlangResult<()> {
    let mem = InMemoryFs::new();
    let hloml_src = r#"module {
  func.func @sq(%n: !hloml.int) -> !hloml.int {
    %p = "hloml.int_mul"(%n, %n) : (!hloml.int, !hloml.int) -> !hloml.int
    return %p : !hloml.int
  }
}
"#;
    mem.write_bytes(Path::new("/p/sq.mlir"), hloml_src.as_bytes())?;

    for flag in [
        "--hloml-canonicalize",
        "--hloml-opt",
        "--convert-hloml-to-oml",
        "--O2",
    ] {
        let stdin_args = OlangOptArgs::parse(&[String::from(flag)])?;
        let mut b_in = MeliorBackend::new();
        let out_in = execute_olang_opt(&stdin_args, &mem, hloml_src, &mut b_in)?;
        check(!out_in.is_empty(), flag)?;

        let file_args = OlangOptArgs::parse(&[String::from(flag), String::from("/p/sq.mlir")])?;
        let mut b_f = MeliorBackend::new();
        let out_f = execute_olang_opt(&file_args, &mem, "", &mut b_f)?;
        check(!out_f.is_empty(), flag)?;
    }

    let roundtrip_pipe = OlangOptArgs {
        action: OptAction::RunPipeline(OptPassPipeline::RoundtripOnly),
        input: OptInputSource::Stdin,
    };
    let mut b_rt = MeliorBackend::new();
    check(
        execute_olang_opt(&roundtrip_pipe, &mem, hloml_src, &mut b_rt)?.contains("hloml.int_mul"),
        "RunPipeline(RoundtripOnly)",
    )?;

    let oml_src = r#"module {
  func.func @leaf(%ds: !oml.domain_state, %x: i64) -> !oml.value {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    %t = "oml.tag_int"(%x) : (i64) -> !oml.value
    return %t : !oml.value
  }
}
"#;
    let oml_opt_args = OlangOptArgs::parse(&[String::from("--oml-opt")])?;
    let mut b_oml = MeliorBackend::new();
    let oml_opt_out = execute_olang_opt(&oml_opt_args, &mem, oml_src, &mut b_oml)?;
    check(
        !oml_opt_out.contains("oml.poll_safepoint"),
        "--oml-opt prunes leaf safepoint",
    )?;

    let oml_llvm_args = OlangOptArgs::parse(&[String::from("--convert-oml-to-llvm")])?;
    let mut b_llvm = MeliorBackend::new();
    let llvm_out = execute_olang_opt(&oml_llvm_args, &mem, &oml_opt_out, &mut b_llvm)?;
    check(
        llvm_out.contains("llvm.func @leaf") && llvm_out.contains("@olang_frametable_"),
        "--convert-oml-to-llvm emits llvm.func + frametable",
    )?;

    let oml_sp_args = OlangOptArgs::parse(&[String::from("--convert-oml-to-llvm-statepoints")])?;
    let mut b_sp = MeliorBackend::new();
    let sp_out = execute_olang_opt(&oml_sp_args, &mem, oml_src, &mut b_sp)?;
    check(
        sp_out.contains("statepoint-example"),
        "--convert-oml-to-llvm-statepoints emits statepoint GC attribute",
    )?;

    let oml_wasm_args = OlangOptArgs::parse(&[String::from("--convert-oml-to-llvm-wasm")])?;
    let mut b_wasm = MeliorBackend::new();
    let wasm_out = execute_olang_opt(&oml_wasm_args, &mem, &oml_opt_out, &mut b_wasm)?;
    check(
        wasm_out.contains("llvm.func @leaf") && !wasm_out.contains("@olang_frametable_"),
        "--convert-oml-to-llvm-wasm omits frametable and statepoint attributes",
    )?;

    let missing_pipe =
        OlangOptArgs::parse(&[String::from("--O2"), String::from("/p/missing.mlir")])?;
    let mut b_miss = MeliorBackend::new();
    check(
        execute_olang_opt(&missing_pipe, &mem, "", &mut b_miss).is_err(),
        "RunPipeline missing file err",
    )?;
    let bad_pipe = OlangOptArgs::parse(&[String::from("--O2")])?;
    let mut b_bad = MeliorBackend::new();
    check(
        execute_olang_opt(&bad_pipe, &mem, "bad mlir", &mut b_bad).is_err(),
        "RunPipeline parse err",
    )?;
    Ok(())
}

/// Covers `--hloml-stack-alloc` over stdin, files, and error branches in `olang-opt`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn olang_opt_stack_alloc_flag_covered() -> OlangResult<()> {
    let mem = InMemoryFs::new();
    let stack_stdin = OlangOptArgs::parse(&[String::from("--hloml-stack-alloc")])?;
    check(
        stack_stdin.action == OptAction::RunHlomlStackAlloc
            && stack_stdin == clone_val(&stack_stdin)
            && !format!("{:?}", stack_stdin.action).is_empty(),
        "RunHlomlStackAlloc parsed and derived traits",
    )?;
    let stack_ir = r#"module {
  func.func @sa(%a: !hloml.int, %idx: !hloml.int) -> !hloml.int {
    %t = "hloml.construct_tuple"(%a, %a) : (!hloml.int, !hloml.int) -> !hloml.tuple
    %v = "hloml.project_field"(%t, %idx) : (!hloml.tuple, !hloml.int) -> !hloml.int
    return %v : !hloml.int
  }
}
"#;
    let mut b_stdin = MeliorBackend::new();
    let promoted_stdin = execute_olang_opt(&stack_stdin, &mem, stack_ir, &mut b_stdin)?;
    check(
        promoted_stdin.contains("hloml.stack_construct_tuple"),
        "RunHlomlStackAlloc stdin promotes non-escaping tuple",
    )?;

    let mut b_bad_stdin = MeliorBackend::new();
    check(
        execute_olang_opt(&stack_stdin, &mem, "bad mlir", &mut b_bad_stdin).is_err(),
        "RunHlomlStackAlloc stdin parse err",
    )?;

    let stack_file = OlangOptArgs::parse(&[
        String::from("--hloml-stack-alloc"),
        String::from("sa_unit.mlir"),
    ])?;
    let mut b_missing = MeliorBackend::new();
    check(
        execute_olang_opt(&stack_file, &mem, "", &mut b_missing).is_err(),
        "RunHlomlStackAlloc missing file err",
    )?;
    mem.write_bytes(Path::new("sa_unit.mlir"), stack_ir.as_bytes())?;
    let mut b_file = MeliorBackend::new();
    let promoted_file = execute_olang_opt(&stack_file, &mem, "", &mut b_file)?;
    check(
        promoted_file.contains("hloml.stack_construct_tuple"),
        "RunHlomlStackAlloc file ok",
    )?;
    Ok(())
}

/// Covers `--verify-diagnostics` split-chunk positive and negative cases in `olang-opt`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn olang_opt_verify_diagnostics_covers_all_branches() -> OlangResult<()> {
    let mem = InMemoryFs::new();
    let args_file =
        OlangOptArgs::parse(&[String::from("--verify-diagnostics"), String::from("a.mlir")])?;
    let valid_mod = r#"module {
  func.func @u() -> !hloml.unit {
    %0 = "hloml.const_unit"() : () -> !hloml.unit
    return %0 : !hloml.unit
  }
}
"#;
    let diag_ok_src = format!(
        "// -----
{valid_mod}
// -----
// expected-error
module {{ invalid_op }}
// -----
   
"
    );
    let args_diag_stdin = OlangOptArgs::parse(&[String::from("--verify-diagnostics")])?;
    let mut b1 = MeliorBackend::new();
    let diag_out = execute_olang_opt(&args_diag_stdin, &mem, &diag_ok_src, &mut b1)?;
    check(
        diag_out.contains("verified 2 diagnostic"),
        "verify diagnostics stdin ok",
    )?;

    let diag_false_pass = format!(
        "// expected-error
{valid_mod}"
    );
    let mut b2 = MeliorBackend::new();
    check(
        execute_olang_opt(&args_diag_stdin, &mem, &diag_false_pass, &mut b2).is_err(),
        "expected-error passing rejected",
    )?;
    let mut b3 = MeliorBackend::new();
    check(
        execute_olang_opt(&args_diag_stdin, &mem, "module { bad_op }", &mut b3).is_err(),
        "unexpected error in verify-diagnostics rejected",
    )?;

    let mut b4 = MeliorBackend::new();
    check(
        execute_olang_opt(&args_file, &mem, "", &mut b4).is_err(),
        "verify-diagnostics missing file err",
    )?;
    mem.write_bytes(Path::new("a.mlir"), diag_ok_src.as_bytes())?;
    let mut b5 = MeliorBackend::new();
    check(
        execute_olang_opt(&args_file, &mem, "", &mut b5)?.contains("verified 2"),
        "verify-diagnostics file ok",
    )?;
    Ok(())
}

/// Spawns the `olang-opt` binary to cover `src/main.rs` across exit 0, file input, stdin read, and exit 1 paths.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected subprocess behavior.
#[test]
fn olang_opt_cli_binary_covers_main_branches() -> OlangResult<()> {
    let bin = env!("CARGO_BIN_EXE_olang-opt");

    let dump_out = Command::new(bin)
        .arg("--dump-dialects")
        .output()
        .map_err(|err| OlangError::io(bin, err))?;
    let dump_str = String::from_utf8_lossy(&dump_out.stdout);
    check(
        dump_out.status.success() && dump_str.lines().collect::<Vec<_>>() == ["hloml", "oml"],
        "binary --dump-dialects",
    )?;

    let file_arg_out = Command::new(bin)
        .arg("/nonexistent_olang_test.mlir")
        .output()
        .map_err(|err| OlangError::io(bin, err))?;
    check(!file_arg_out.status.success(), "binary file input branch")?;

    let mut child_ok = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| OlangError::io(bin, err))?;
    if let Some(mut stdin) = child_ok.stdin.take() {
        stdin
            .write_all(b"module {}")
            .map_err(|err| OlangError::io("<stdin>", err))?;
    }
    let ok_res = child_ok
        .wait_with_output()
        .map_err(|err| OlangError::io(bin, err))?;
    check(ok_res.status.success(), "binary stdin roundtrip ok")?;

    let mut child_bad_utf8 = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| OlangError::io(bin, err))?;
    if let Some(mut stdin) = child_bad_utf8.stdin.take() {
        stdin
            .write_all(&[0xFF_u8, 0xFE_u8])
            .map_err(|err| OlangError::io("<stdin>", err))?;
    }
    let bad_utf8_res = child_bad_utf8
        .wait_with_output()
        .map_err(|err| OlangError::io(bin, err))?;
    check(
        !bad_utf8_res.status.success(),
        "binary invalid utf8 stdin fails",
    )?;

    let bad_flag = Command::new(bin)
        .arg("--unknown")
        .output()
        .map_err(|err| OlangError::io(bin, err))?;
    check(!bad_flag.status.success(), "binary bad flag fails")?;
    Ok(())
}
