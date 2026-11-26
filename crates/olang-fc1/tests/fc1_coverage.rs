// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration and CLI binary tests achieving 100% function, line, region, and branch coverage for `olang-fc1`.

use std::path::Path;
use std::process::Command;

use olang_error::{OlangError, OlangResult};
use olang_fc1::{Fc1Command, Fc1SourceInput, execute_fc1};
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

/// Exercises `Fc1SourceInput`, `Fc1Command::parse`, `execute_fc1`, and the `olang-fc1` CLI binary.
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
    check(Fc1SourceInput::parse("demo.txt").is_err(), "bad ext rejected")?;

    let ver_cmd = Fc1Command::parse(&[String::from("--version")])?;
    let default_cmd = Fc1Command::parse(&[String::from("demo.ml")])?;
    let explicit_cmd = Fc1Command::parse(&[String::from("-emit-hloml"), String::from("demo.mli")])?;
    check(
        ver_cmd == Fc1Command::ShowVersion
            && ver_cmd == clone_val(&ver_cmd)
            && ver_cmd != default_cmd
            && explicit_cmd
                == Fc1Command::RunPhase {
                    phase: FrontendPhase::EmitHloml,
                    input: iface_input,
                }
            && !format!("{ver_cmd:?}{explicit_cmd:?}").is_empty(),
        "Fc1Command parse/eq/debug",
    )?;

    for bad_args in [
        vec![],
        vec![String::from("-dump-tokens")],
        vec![String::from("-bad-flag"), String::from("a.ml")],
        vec![String::from("a.txt")],
        vec![String::from("a.ml"), String::from("b.ml")],
    ] {
        check(Fc1Command::parse(&bad_args).is_err(), "bad fc1 args rejected")?;
    }

    let mem = InMemoryFs::new();
    check(
        execute_fc1(&ver_cmd, &mem)?.contains("olang-fc1 0.1.0"),
        "execute_fc1 --version",
    )?;
    check(
        execute_fc1(&default_cmd, &mem).is_err(),
        "missing source file err",
    )?;
    mem.write_bytes(Path::new("demo.ml"), b"let x = 42")?;
    let phase_err = execute_fc1(&default_cmd, &mem);
    check(
        matches!(phase_err, Err(OlangError::PhaseNotImplemented { .. })),
        "PhaseNotImplemented returned",
    )?;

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
    check(!err_out.status.success(), "binary unimplemented/missing exit 1")?;
    Ok(())
}
