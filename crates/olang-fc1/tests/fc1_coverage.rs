// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration and CLI binary tests achieving 100% function, line, region, and branch coverage for `olang-fc1`.

use std::path::{Path, PathBuf};
use std::process::Command;

use olang_error::{OlangError, OlangResult};
use olang_fc1::{
    Fc1Command, Fc1Execution, Fc1SourceInput, execute_fc1, execute_fc1_full, format_fc1_error,
};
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

/// Exercises `execute_fc1_full` across live frontend and semantic phases.
///
/// # Arguments
/// * `ver_cmd` - `--version` [`Fc1Command`].
/// * `default_cmd` - Default `-fsyntax-only` [`Fc1Command`].
/// * `explicit_cmd` - Unimplemented `-emit-hloml` [`Fc1Command`].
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
        execute_fc1(ver_cmd, &mem)?.contains("olang-fc1 0.1.0"),
        "execute_fc1 --version",
    )?;
    check(
        execute_fc1(default_cmd, &mem).is_err(),
        "missing source file err",
    )?;

    mem.write_bytes(Path::new("demo.ml"), b"let x = 42\n")?;
    mem.write_bytes(Path::new("demo.mli"), b"val x : int\n")?;
    mem.write_bytes(Path::new("empty.mli"), b"")?;
    mem.write_bytes(Path::new("warn.ml"), b"let f = function true -> 1\n")?;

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
            && execute_fc1(&cmi_empty, &mem)?.is_empty()
            && execute_fc1(&hloml_ml, &mem)?.contains("hloml.const_int")
            && execute_fc1(&hloml_mli, &mem)?.contains("hloml.const_unit"),
        "live frontend and semantic phases",
    )?;

    check_fc1_error_propagation(&mem, explicit_cmd)
}

/// Exercises error propagation and `format_fc1_error` branches across `olang-fc1` phases.
///
/// # Arguments
/// * `mem` - Populated [`InMemoryFs`].
/// * `unimpl_cmd` - Unimplemented `-emit-hloml` [`Fc1Command`].
///
/// # Errors
/// Returns [`OlangError`] if any expected error fails to propagate.
fn check_fc1_error_propagation(mem: &InMemoryFs, unimpl_cmd: &Fc1Command) -> OlangResult<()> {
    mem.write_bytes(Path::new("bad_syn.ml"), b"let = 1\n")?;
    mem.write_bytes(Path::new("bad_syn.mli"), b"val : int\n")?;
    mem.write_bytes(Path::new("bad_ty.ml"), b"let x : int = \"s\"\n")?;
    mem.write_bytes(Path::new("bad_ty.mli"), b"val x : missing_ty\n")?;
    mem.write_bytes(Path::new("bad_dir.ml"), b"# 0 \"bad.ml\"\n")?;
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

    let phase_err = execute_fc1(unimpl_cmd, mem);
    let Err(unimpl_e) = phase_err else {
        return check(false, "expected PhaseNotImplemented");
    };
    check(
        matches!(unimpl_e, OlangError::PhaseNotImplemented { .. })
            && format_fc1_error(&unimpl_e).starts_with("olang-fc1 error:"),
        "PhaseNotImplemented formatted",
    )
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
