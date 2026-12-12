// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration tests achieving 100% function, line, region, and branch coverage for `olang-oracle`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_oracle::{
    NormalizedExecution, OracleTargetMode, OracleToolchain, TestHeaderDirectives,
    absolutize_binary_with_cwd, absolutize_dir_with_cwd, build_toolchain_subprocess_env,
    build_wasm_olang_compile_args, build_wasmtime_run_args, discover_wasmtime_binary,
    executions_equivalent, merge_toolchain_env_from, normalize_stream, parse_test_directives,
    run_diff_oracle,
};
use olang_ports::{
    fs::{FsPort, InMemoryFs, StdFs},
    process::{CommandOutput, OSProcessRunner, RecordedProcessRunner},
};
use olang_types::{
    compiler::TargetTriple,
    modes::{ConcurrencyOutputPolicy, OracleRunMode, ProcessExitCode},
    paths::{OcamlSourcePath, SandboxDirPath},
};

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
            tool: "oracle_coverage",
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

/// Helper building a successful [`CommandOutput`] with given stdout.
///
/// # Arguments
/// * `stdout` - UTF-8 stdout payload.
///
/// # Returns
/// Exit-0 [`CommandOutput`].
fn ok_out(stdout: &str) -> CommandOutput {
    CommandOutput {
        exit_code: ProcessExitCode::new(0),
        raw_stdout: stdout.as_bytes().to_vec(),
        raw_stderr: Vec::new(),
        duration_ms: 1,
    }
}

/// Searches `PATH` and standard Unix/Homebrew prefixes for an optional host OCaml 5 toolchain.
///
/// # Returns
/// `Some(OracleToolchain)` if both `ocamlc.opt` and `ocamlopt.opt` exist on disk, else `None`.
fn discover_optional_oracle_toolchain() -> Option<OracleToolchain> {
    if std::env::var_os("OLANG_SKIP_LIVE_OCAML").is_some() {
        return None;
    }
    let find_bin = |bin_name: &str| -> Option<PathBuf> {
        let mut dirs: Vec<PathBuf> =
            std::env::var_os("PATH").map_or_default(|val| std::env::split_paths(&val).collect());
        dirs.push(PathBuf::from("/opt/homebrew/bin"));
        dirs.push(PathBuf::from("/usr/local/bin"));
        dirs.push(PathBuf::from("/usr/bin"));
        let exe_name = format!("{bin_name}.exe");
        for dir in dirs {
            for cand_name in [bin_name, exe_name.as_str()] {
                let candidate = dir.join(cand_name);
                if StdFs.exists(&candidate) {
                    return Some(candidate);
                }
            }
        }
        None
    };
    Some(OracleToolchain::new(
        find_bin("ocamlc.opt")?,
        find_bin("ocamlopt.opt")?,
        None,
    ))
}

/// Covers `OracleToolchain::verify_ocaml5` across live OCaml 5 and recorded success/failure cases.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn toolchain_version_verification_covers_all_branches() -> OlangResult<()> {
    let tc = OracleToolchain::new(
        PathBuf::from("ocamlc.opt"),
        PathBuf::from("ocamlopt.opt"),
        None,
    );
    let tc_other = OracleToolchain {
        olang_bin: Some(PathBuf::from("olang")),
        ..tc.clone()
    };
    check(
        tc == clone_val(&tc) && tc != tc_other && !format!("{tc:?}").is_empty(),
        "OracleToolchain eq/debug",
    )?;
    if let Some(live_tc) = discover_optional_oracle_toolchain()
        && let Ok(ver) = live_tc.verify_ocaml5(&OSProcessRunner)
    {
        check(ver.starts_with("5."), "live OCaml 5.x")?;
    }

    let runner = RecordedProcessRunner::new();
    runner.push_response(Ok(ok_out("5.5.2\n")));
    runner.push_response(Ok(ok_out("5.5.2\n")));
    check(
        tc.verify_ocaml5(&runner)? == "5.5.2",
        "recorded OCaml 5.5.2 ok",
    )?;
    check(
        tc.verify_ocaml5(&runner).is_err(),
        "byte -version spawn err",
    )?;
    runner.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(1),
        raw_stdout: Vec::new(),
        raw_stderr: Vec::new(),
        duration_ms: 1,
    }));
    check(tc.verify_ocaml5(&runner).is_err(), "byte -version exit 1")?;
    runner.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(0),
        raw_stdout: vec![0xFF_u8],
        raw_stderr: Vec::new(),
        duration_ms: 1,
    }));
    check(tc.verify_ocaml5(&runner).is_err(), "byte -version utf8 err")?;
    runner.push_response(Ok(ok_out("5.5.2")));
    check(tc.verify_ocaml5(&runner).is_err(), "nat -version spawn err")?;
    runner.push_response(Ok(ok_out("5.5.2")));
    runner.push_response(Ok(ok_out("5.4.0")));
    check(tc.verify_ocaml5(&runner).is_err(), "mismatched versions")?;
    runner.push_response(Ok(ok_out("4.14.2")));
    runner.push_response(Ok(ok_out("4.14.2")));
    check(tc.verify_ocaml5(&runner).is_err(), "ocaml 4.x rejected")?;
    Ok(())
}

/// Covers `merge_toolchain_env_from` and `build_toolchain_subprocess_env` across OS, MSVC, and LLVM keys.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected environment merge results.
#[test]
fn toolchain_env_passthrough_covers_all_branches() -> OlangResult<()> {
    let mut env_target = BTreeMap::new();
    env_target.insert(String::from("INCLUDE"), String::from("C:\\Preset\\Include"));
    let host_pairs = vec![
        (String::from("SystemRoot"), String::from("C:\\Windows")),
        (
            String::from("include"),
            String::from("C:\\IgnoredDuplicate"),
        ),
        (String::from("LIB"), String::from("C:\\MSVC\\lib\\x64")),
        (String::from("VCToolsInstallDir"), String::from("C:\\MSVC")),
        (
            String::from("MLIR_SYS_230_PREFIX"),
            String::from("C:/llvm23/Library"),
        ),
        (
            String::from("UNTRUSTED_CUSTOM_VAR"),
            String::from("drop_me"),
        ),
    ];
    merge_toolchain_env_from(&mut env_target, &host_pairs);
    let live_env = build_toolchain_subprocess_env();
    check(
        env_target.get("SystemRoot").map(String::as_str) == Some("C:\\Windows")
            && env_target.get("INCLUDE").map(String::as_str) == Some("C:\\Preset\\Include")
            && !env_target.contains_key("include")
            && env_target.get("LIB").map(String::as_str) == Some("C:\\MSVC\\lib\\x64")
            && env_target.get("VCToolsInstallDir").map(String::as_str) == Some("C:\\MSVC")
            && env_target.get("MLIR_SYS_230_PREFIX").map(String::as_str)
                == Some("C:/llvm23/Library")
            && !env_target.contains_key("UNTRUSTED_CUSTOM_VAR")
            && live_env.get("OCAMLRUNPARAM").map(String::as_str) == Some("b=0"),
        "merge_toolchain_env_from forwards MSVC/LLVM/OS vars case-insensitively",
    )
}

/// Covers `normalize_stream`, `executions_equivalent`, and `parse_test_directives`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn stream_normalizer_and_directives_cover_all_branches() -> OlangResult<()> {
    let sb = SandboxDirPath::new("/tmp/sb_xyz")?;
    let mut crlf_in = String::from(r"at /tmp/sb_xyz/t.ml and \tmp\sb_xyz\t.ml");
    crlf_in.push(char::from(0x0D));
    crlf_in.push(char::from(0x0A));
    let mut expected_norm = String::from(r"at <sandbox>/t.ml and <sandbox>\t.ml");
    expected_norm.push(char::from(0x0A));
    check(
        normalize_stream(&crlf_in, &sb) == expected_norm,
        "normalize CRLF & POSIX/backslash sandbox",
    )?;

    let win_sb = SandboxDirPath::new(r"C:\Users\runner\sb_xyz")?;
    let win_stream = "fwd=C:/Users/runner/sb_xyz/t.ml back=C:\\Users\\runner\\sb_xyz\\t.ml\n";
    check(
        normalize_stream(win_stream, &win_sb) == "fwd=<sandbox>/t.ml back=<sandbox>\\t.ml\n",
        "normalize Windows sandbox across forward and back slashes",
    )?;
    let host_tmp = std::env::temp_dir();
    let host_tmp_bin = host_tmp.join("olang");
    check(
        absolutize_dir_with_cwd(&host_tmp, Path::new("/cwd")) == host_tmp
            && absolutize_dir_with_cwd(Path::new("/abs/sb"), Path::new("/cwd"))
                == Path::new("/abs/sb")
            && absolutize_dir_with_cwd(Path::new("rel/sb"), Path::new("/cwd"))
                == Path::new("/cwd/rel/sb")
            && absolutize_binary_with_cwd(&host_tmp_bin, Path::new("/cwd")) == host_tmp_bin
            && absolutize_binary_with_cwd(Path::new("/abs/olang"), Path::new("/cwd"))
                == Path::new("/abs/olang")
            && absolutize_binary_with_cwd(Path::new("ocamlopt.opt"), Path::new("/cwd"))
                == Path::new("ocamlopt.opt")
            && absolutize_binary_with_cwd(Path::new("./target/release/olang"), Path::new("/cwd"))
                == Path::new("/cwd/./target/release/olang"),
        "absolutize_dir_with_cwd and absolutize_binary_with_cwd cover all branches",
    )
}

/// Covers `executions_equivalent` and `parse_test_directives` across all policies and directive forms.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn executions_equivalent_and_directives_cover_all_branches() -> OlangResult<()> {
    let ex_ab = NormalizedExecution {
        exit_code: ProcessExitCode::new(0),
        stdout: String::from("a\nb"),
        stderr: String::new(),
    };
    let ex_ba = NormalizedExecution {
        exit_code: ProcessExitCode::new(0),
        stdout: String::from("b\na"),
        stderr: String::new(),
    };
    let ex_stderr = NormalizedExecution {
        stderr: String::from("warn"),
        ..ex_ab.clone()
    };
    let ex_diff_lines = NormalizedExecution {
        stdout: String::from("a\nc"),
        ..ex_ab.clone()
    };
    let ex_code1 = NormalizedExecution {
        exit_code: ProcessExitCode::new(1),
        ..ex_ab.clone()
    };
    check(
        ex_ab == clone_val(&ex_ab)
            && ex_ab != ex_ba
            && !format!("{ex_ab:?}").is_empty()
            && !executions_equivalent(ConcurrencyOutputPolicy::ExitStatusOnly, &ex_ab, &ex_code1)
            && executions_equivalent(ConcurrencyOutputPolicy::ExitStatusOnly, &ex_ab, &ex_ba)
            && executions_equivalent(ConcurrencyOutputPolicy::DeterministicExact, &ex_ab, &ex_ab)
            && !executions_equivalent(ConcurrencyOutputPolicy::DeterministicExact, &ex_ab, &ex_ba)
            && !executions_equivalent(
                ConcurrencyOutputPolicy::DeterministicExact,
                &ex_ab,
                &ex_stderr,
            )
            && executions_equivalent(
                ConcurrencyOutputPolicy::UnorderedLineMultiset,
                &ex_ab,
                &ex_ba,
            )
            && !executions_equivalent(
                ConcurrencyOutputPolicy::UnorderedLineMultiset,
                &ex_ab,
                &ex_diff_lines,
            )
            && !executions_equivalent(
                ConcurrencyOutputPolicy::UnorderedLineMultiset,
                &ex_ab,
                &ex_stderr,
            ),
        "executions_equivalent matrix",
    )?;

    let dirs: TestHeaderDirectives = parse_test_directives(
        Path::new("t.ml"),
        r"(* note *)
(* C-STUBS: Inputs/a.c Inputs/b.c *)
(* EXPECT-EXIT: 2 *)
(* EXPECT-STDOUT: hello *)
(* RUN-ARGS: --alpha beta *)
",
    )?;
    let dirs_default = parse_test_directives(Path::new("t.ml"), "let () = ()")?;
    check(
        dirs.c_stubs.len() == 2
            && dirs.expected_exit == ProcessExitCode::new(2)
            && dirs.expected_stdout_substrings == [String::from("hello")]
            && dirs.run_args == [String::from("--alpha"), String::from("beta")]
            && dirs == clone_val(&dirs)
            && dirs != dirs_default
            && !format!("{dirs:?}").is_empty(),
        "parse_test_directives",
    )?;
    check(
        parse_test_directives(Path::new("t.ml"), "(* unclosed").is_err(),
        "comment err",
    )?;
    check(
        parse_test_directives(Path::new("t.ml"), "(* EXPECT-EXIT: nope *)").is_err(),
        "bad EXPECT-EXIT int",
    )?;
    Ok(())
}

/// Covers `run_diff_oracle` staging I/O fault propagation paths.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn diff_oracle_staging_faults_cover_all_regions() -> OlangResult<()> {
    let sb = SandboxDirPath::new("/sb")?;
    let tc = OracleToolchain::new(PathBuf::from("ocamlc"), PathBuf::from("ocamlopt"), None);
    let ml_path = OcamlSourcePath::new("/suite/t.ml")?;
    let mem = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();

    check(
        run_diff_oracle(
            &ml_path,
            OracleRunMode::CalibrateBytecodeVsNative,
            ConcurrencyOutputPolicy::DeterministicExact,
            &tc,
            &sb,
            &mem,
            &runner,
        )
        .is_err(),
        "missing test file",
    )?;
    mem.write_bytes(ml_path.as_path(), b"(* EXPECT-EXIT: bad *)")?;
    check(
        run_diff_oracle(
            &ml_path,
            OracleRunMode::CalibrateBytecodeVsNative,
            ConcurrencyOutputPolicy::DeterministicExact,
            &tc,
            &sb,
            &mem,
            &runner,
        )
        .is_err(),
        "directive parse err",
    )?;
    mem.write_bytes(ml_path.as_path(), b"(* C-STUBS: Inputs/s.c *)")?;
    check(
        run_diff_oracle(
            &ml_path,
            OracleRunMode::CalibrateBytecodeVsNative,
            ConcurrencyOutputPolicy::DeterministicExact,
            &tc,
            &sb,
            &mem,
            &runner,
        )
        .is_err(),
        "missing C stub err",
    )?;

    mem.write_bytes(Path::new("/suite/Inputs/s.c"), b"int x;")?;
    mem.inject_io_failure("/sb_mkdir_fail");
    check(
        run_diff_oracle(
            &ml_path,
            OracleRunMode::CalibrateBytecodeVsNative,
            ConcurrencyOutputPolicy::DeterministicExact,
            &tc,
            &SandboxDirPath::new("/sb_mkdir_fail")?,
            &mem,
            &runner,
        )
        .is_err(),
        "sandbox mkdir fault",
    )?;
    mem.inject_io_failure("/sb/s.c");
    check(
        run_diff_oracle(
            &ml_path,
            OracleRunMode::CalibrateBytecodeVsNative,
            ConcurrencyOutputPolicy::DeterministicExact,
            &tc,
            &sb,
            &mem,
            &runner,
        )
        .is_err(),
        "stub write fault",
    )?;

    let vfs = InMemoryFs::new();
    vfs.write_bytes(ml_path.as_path(), b"let () = ()")?;
    vfs.inject_io_failure("/sb/t.ml");
    check(
        run_diff_oracle(
            &ml_path,
            OracleRunMode::CalibrateBytecodeVsNative,
            ConcurrencyOutputPolicy::DeterministicExact,
            &tc,
            &sb,
            &vfs,
            &runner,
        )
        .is_err(),
        "ml write fault",
    )?;
    Ok(())
}

/// Covers `compile_and_execute` subprocess failure and UTF-8 decode error paths.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn diff_oracle_subprocess_and_utf8_errors_cover_all_regions() -> OlangResult<()> {
    let sb = SandboxDirPath::new("/sb")?;
    let tc = OracleToolchain::new(PathBuf::from("ocamlc"), PathBuf::from("ocamlopt"), None);
    let ml_path = OcamlSourcePath::new("/suite/t.ml")?;
    let cfs = InMemoryFs::new();
    cfs.write_bytes(
        ml_path.as_path(),
        b"(* EXPECT-STDOUT: ok *)
let () = ()",
    )?;
    let runner = RecordedProcessRunner::new();

    check(
        run_diff_oracle(
            &ml_path,
            OracleRunMode::CalibrateBytecodeVsNative,
            ConcurrencyOutputPolicy::DeterministicExact,
            &tc,
            &sb,
            &cfs,
            &runner,
        )
        .is_err(),
        "byte compile spawn err",
    )?;

    for (c_code, c_err, run_out) in [
        (2, vec![0xFF_u8], None),
        (2, b"Error".to_vec(), None),
        (0, Vec::new(), None),
        (
            0,
            Vec::new(),
            Some(CommandOutput {
                exit_code: ProcessExitCode::new(0),
                raw_stdout: vec![0xFF_u8],
                raw_stderr: Vec::new(),
                duration_ms: 1,
            }),
        ),
        (
            0,
            Vec::new(),
            Some(CommandOutput {
                exit_code: ProcessExitCode::new(0),
                raw_stdout: Vec::new(),
                raw_stderr: vec![0xFF_u8],
                duration_ms: 1,
            }),
        ),
    ] {
        runner.push_response(Ok(CommandOutput {
            exit_code: ProcessExitCode::new(c_code),
            raw_stdout: Vec::new(),
            raw_stderr: c_err,
            duration_ms: 1,
        }));
        if let Some(ro) = run_out {
            runner.push_response(Ok(ro));
        }
        check(
            run_diff_oracle(
                &ml_path,
                OracleRunMode::CalibrateBytecodeVsNative,
                ConcurrencyOutputPolicy::DeterministicExact,
                &tc,
                &sb,
                &cfs,
                &runner,
            )
            .is_err(),
            "compile/execute error path",
        )?;
    }
    Ok(())
}

/// Covers calibration mismatches and `--mode compare` (`CompareOlangVsNative`).
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn diff_oracle_calibration_mismatches_and_compare_mode() -> OlangResult<()> {
    let sb = SandboxDirPath::new("/sb")?;
    let ml_path = OcamlSourcePath::new("/suite/t.ml")?;
    let cfs = InMemoryFs::new();
    cfs.write_bytes(
        ml_path.as_path(),
        b"(* EXPECT-STDOUT: ok *)
let () = ()",
    )?;
    let runner = RecordedProcessRunner::new();
    let tc_no_olang =
        OracleToolchain::new(PathBuf::from("ocamlc"), PathBuf::from("ocamlopt"), None);

    runner.push_response(Ok(ok_out("")));
    runner.push_response(Ok(ok_out("ok")));
    check(
        run_diff_oracle(
            &ml_path,
            OracleRunMode::CalibrateBytecodeVsNative,
            ConcurrencyOutputPolicy::DeterministicExact,
            &tc_no_olang,
            &sb,
            &cfs,
            &runner,
        )
        .is_err(),
        "nat compile err in calibrate",
    )?;

    for (b_out, b_code, n_out, n_code) in [
        ("byte", 0, "nat", 0),
        ("ok", 1, "ok", 1),
        ("wrong", 0, "wrong", 0),
    ] {
        runner.push_response(Ok(ok_out("")));
        runner.push_response(Ok(CommandOutput {
            exit_code: ProcessExitCode::new(b_code),
            raw_stdout: b_out.as_bytes().to_vec(),
            raw_stderr: Vec::new(),
            duration_ms: 1,
        }));
        runner.push_response(Ok(ok_out("")));
        runner.push_response(Ok(CommandOutput {
            exit_code: ProcessExitCode::new(n_code),
            raw_stdout: n_out.as_bytes().to_vec(),
            raw_stderr: Vec::new(),
            duration_ms: 1,
        }));
        check(
            run_diff_oracle(
                &ml_path,
                OracleRunMode::CalibrateBytecodeVsNative,
                ConcurrencyOutputPolicy::DeterministicExact,
                &tc_no_olang,
                &sb,
                &cfs,
                &runner,
            )
            .is_err(),
            "calibration mismatch rejected",
        )?;
    }
    Ok(())
}

/// Covers `--mode compare` (`CompareOlangVsNative`) missing binary, compile error, and parity checks.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn diff_oracle_compare_mode_covers_all_branches() -> OlangResult<()> {
    let sb = SandboxDirPath::new("/sb")?;
    let ml_path = OcamlSourcePath::new("/suite/t.ml")?;
    let cfs = InMemoryFs::new();
    cfs.write_bytes(ml_path.as_path(), b"let () = ()")?;
    let runner = RecordedProcessRunner::new();
    let tc_no_olang =
        OracleToolchain::new(PathBuf::from("ocamlc"), PathBuf::from("ocamlopt"), None);

    check(
        run_diff_oracle(
            &ml_path,
            OracleRunMode::CompareOlangVsNative,
            ConcurrencyOutputPolicy::DeterministicExact,
            &tc_no_olang,
            &sb,
            &cfs,
            &runner,
        )
        .is_err(),
        "compare without olang_bin rejected",
    )?;

    let tc_cmp = OracleToolchain {
        olang_bin: Some(PathBuf::from("olang")),
        ..tc_no_olang
    };
    check(
        run_diff_oracle(
            &ml_path,
            OracleRunMode::CompareOlangVsNative,
            ConcurrencyOutputPolicy::DeterministicExact,
            &tc_cmp,
            &sb,
            &cfs,
            &runner,
        )
        .is_err(),
        "compare nat err",
    )?;
    runner.push_response(Ok(ok_out("")));
    runner.push_response(Ok(ok_out("ok")));
    check(
        run_diff_oracle(
            &ml_path,
            OracleRunMode::CompareOlangVsNative,
            ConcurrencyOutputPolicy::DeterministicExact,
            &tc_cmp,
            &sb,
            &cfs,
            &runner,
        )
        .is_err(),
        "compare olang compile err",
    )?;

    for (o_out, should_pass) in [("bad", false), ("ok", true)] {
        runner.push_response(Ok(ok_out("")));
        runner.push_response(Ok(ok_out("ok")));
        runner.push_response(Ok(ok_out("")));
        runner.push_response(Ok(ok_out(o_out)));
        check(
            run_diff_oracle(
                &ml_path,
                OracleRunMode::CompareOlangVsNative,
                ConcurrencyOutputPolicy::DeterministicExact,
                &tc_cmp,
                &sb,
                &cfs,
                &runner,
            )
            .is_ok()
                == should_pass,
            "compare parity check",
        )?;
    }
    Ok(())
}

/// Covers successful `CalibrateBytecodeVsNative` runs (with and without C stubs) via recorded and optional live OCaml 5.
///
/// # Errors
/// Returns an [`OlangError`] if recorded or live calibration fails.
#[test]
fn live_ocaml5_effect_and_c_ffi_calibration_passes() -> OlangResult<()> {
    let stub_src = br"#include <caml/mlvalues.h>
CAMLprim value olang_c_add_ten(value v) { return Val_long(Long_val(v) + 10); }
";
    let eff_ml_src = br#"(* C-STUBS: Inputs/add_stub.c *)
(* EXPECT-STDOUT: 42 *)
external add_ten : int -> int = "olang_c_add_ten" [@@noalloc]
type _ Effect.t += Ping : int Effect.t
let () =
  let res = Effect.Deep.try_with (fun () -> add_ten (Effect.perform Ping)) ()
    { effc = (fun (type a) (e : a Effect.t) ->
        match e with Ping -> Some (fun (k : (a, _) Effect.Deep.continuation) -> Effect.Deep.continue k 32) | _ -> None) }
  in
  print_endline (string_of_int res)
"#;
    let plain_ml_src = b"let () = print_endline {|plain_ok|}\n";

    let vfs = InMemoryFs::new();
    vfs.write_bytes(Path::new("/cal/Inputs/add_stub.c"), stub_src)?;
    vfs.write_bytes(Path::new("/cal/eff.ml"), eff_ml_src)?;
    vfs.write_bytes(Path::new("/cal/plain.ml"), plain_ml_src)?;
    let rec_tc = OracleToolchain::new(
        PathBuf::from("ocamlc.opt"),
        PathBuf::from("ocamlopt.opt"),
        None,
    );
    let rec_runner = RecordedProcessRunner::new();
    for expected_out in ["42\n", "plain_ok\n"] {
        rec_runner.push_response(Ok(ok_out("")));
        rec_runner.push_response(Ok(ok_out(expected_out)));
        rec_runner.push_response(Ok(ok_out("")));
        rec_runner.push_response(Ok(ok_out(expected_out)));
    }
    let rec_eff = run_diff_oracle(
        &OcamlSourcePath::new("/cal/eff.ml")?,
        OracleRunMode::CalibrateBytecodeVsNative,
        ConcurrencyOutputPolicy::DeterministicExact,
        &rec_tc,
        &SandboxDirPath::new("/cal/sb_eff")?,
        &vfs,
        &rec_runner,
    )?;
    let rec_plain = run_diff_oracle(
        &OcamlSourcePath::new("/cal/plain.ml")?,
        OracleRunMode::CalibrateBytecodeVsNative,
        ConcurrencyOutputPolicy::DeterministicExact,
        &rec_tc,
        &SandboxDirPath::new("/cal/sb_plain")?,
        &vfs,
        &rec_runner,
    )?;
    let calls = rec_runner.calls();
    check(
        rec_eff.stdout.trim() == "42"
            && rec_plain.stdout.trim() == "plain_ok"
            && calls
                .get(1)
                .is_some_and(|spec| spec.binary == Path::new("/cal/sb_eff/byte.exe"))
            && calls
                .get(3)
                .is_some_and(|spec| spec.binary == Path::new("/cal/sb_eff/nat.exe")),
        "recorded calibration with and without C-STUBS uses sandbox-explicit binary paths",
    )?;

    if let Some(live_tc) = discover_optional_oracle_toolchain()
        && live_tc
            .verify_ocaml5(&OSProcessRunner)
            .is_ok_and(|v| v.starts_with("5."))
    {
        let tmp_root =
            std::env::temp_dir().join(format!("olang_oracle_live_{}", std::process::id()));
        StdFs.create_dir_all(&tmp_root.join("Inputs"))?;
        StdFs.write_bytes(&tmp_root.join("Inputs").join("add_stub.c"), stub_src)?;
        let live_ml = tmp_root.join("live_eff_ffi.ml");
        StdFs.write_bytes(&live_ml, eff_ml_src)?;
        let live_res = run_diff_oracle(
            &OcamlSourcePath::new(&live_ml)?,
            OracleRunMode::CalibrateBytecodeVsNative,
            ConcurrencyOutputPolicy::DeterministicExact,
            &live_tc,
            &SandboxDirPath::new(tmp_root.join("sb"))?,
            &StdFs,
            &OSProcessRunner,
        )?;
        check(
            live_res.stdout.trim() == "42",
            "live OCaml 5 effect + C FFI == 42",
        )?;
        let _ = StdFs.remove_dir_all(&tmp_root);
    }
    Ok(())
}

/// Covers [`OracleTargetMode`] traits/builders, [`discover_wasmtime_binary`], and WASM CLI arg builders.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn wasm_target_mode_and_wasmtime_discovery_cover_all_branches() -> OlangResult<()> {
    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let wasip1_threads = TargetTriple::new("wasm32-wasip1-threads")?;
    let host_mode = OracleTargetMode::default();
    let host_flagged = clone_val(&host_mode).with_extra_driver_flags(vec![String::from("-O2")]);
    let wasm_mode = OracleTargetMode::wasm_wasi(
        wasip1.clone(),
        PathBuf::from("/wt/bin/wasmtime"),
        Some(PathBuf::from("/wasi-sysroot")),
    )
    .with_extra_driver_flags(vec![String::from("-O2"), String::from("-flto=thin")]);

    check(
        host_mode == OracleTargetMode::HostNative
            && host_flagged == OracleTargetMode::HostNative
            && !host_mode.is_wasm()
            && wasm_mode.is_wasm()
            && wasm_mode == clone_val(&wasm_mode)
            && wasm_mode != host_mode
            && !format!("{wasm_mode:?}").is_empty(),
        "OracleTargetMode default/clone/eq/debug/builders",
    )?;

    let fs = InMemoryFs::new();
    let empty_env = BTreeMap::new();
    check(
        discover_wasmtime_binary(&fs, &empty_env)
            .err()
            .is_some_and(|e| e.to_string().contains("<none>")),
        "discover_wasmtime_binary empty env reports <none>",
    )?;

    let joined_path = std::env::join_paths([Path::new(""), Path::new("/path_dir")])
        .map_err(|err| OlangError::CliUsage {
            tool: "oracle_coverage",
            message: err.to_string(),
        })?
        .to_string_lossy()
        .into_owned();
    let mut env = BTreeMap::new();
    env.insert(String::from("WASMTIME_HOME"), String::new());
    env.insert(String::from("HOME"), String::from("/home_dir"));
    env.insert(String::from("USERPROFILE"), String::from("/user_dir"));
    env.insert(String::from("PATH"), joined_path);
    check(
        discover_wasmtime_binary(&fs, &env)
            .err()
            .is_some_and(|e| e.to_string().contains("/home_dir/.wasmtime/bin")),
        "discover_wasmtime_binary reports searched dirs",
    )?;

    fs.write_bytes(Path::new("/path_dir/wasmtime"), b"wt")?;
    check(
        discover_wasmtime_binary(&fs, &env)? == Path::new("/path_dir/wasmtime"),
        "PATH fallback",
    )?;
    fs.write_bytes(Path::new("/user_dir/.wasmtime/bin/wasmtime.exe"), b"wt")?;
    check(
        discover_wasmtime_binary(&fs, &env)? == Path::new("/user_dir/.wasmtime/bin/wasmtime.exe"),
        "USERPROFILE precedes PATH",
    )?;
    fs.write_bytes(Path::new("/home_dir/.wasmtime/bin/wasmtime"), b"wt")?;
    check(
        discover_wasmtime_binary(&fs, &env)? == Path::new("/home_dir/.wasmtime/bin/wasmtime"),
        "HOME precedes USERPROFILE",
    )?;
    env.insert(String::from("WASMTIME_HOME"), String::from("/wt_home"));
    fs.write_bytes(Path::new("/wt_home/bin/wasmtime"), b"wt")?;
    check(
        discover_wasmtime_binary(&fs, &env)? == Path::new("/wt_home/bin/wasmtime"),
        "WASMTIME_HOME precedes HOME",
    )?;

    assert_wasm_compile_and_wasmtime_arg_builders(&wasip1, &wasip1_threads)
}

/// Verifies [`build_wasm_olang_compile_args`] and [`build_wasmtime_run_args`] for `wasip1` and `wasip1-threads`.
///
/// # Arguments
/// * `wasip1` - Validated `wasm32-wasip1` [`TargetTriple`].
/// * `wasip1_threads` - Validated `wasm32-wasip1-threads` [`TargetTriple`].
///
/// # Errors
/// Returns an [`OlangError`] on unexpected CLI argument vectors.
fn assert_wasm_compile_and_wasmtime_arg_builders(
    wasip1: &TargetTriple,
    wasip1_threads: &TargetTriple,
) -> OlangResult<()> {
    let inputs = vec![std::ffi::OsString::from("t.ml")];
    let out_wasm = Path::new("/sb/olang_out.wasm");
    let plain_compile = build_wasm_olang_compile_args(wasip1, None, &[], &inputs, out_wasm);
    let full_compile = build_wasm_olang_compile_args(
        wasip1_threads,
        Some(Path::new("/sysroot")),
        &[String::from("-O2")],
        &inputs,
        out_wasm,
    );
    let plain_run = build_wasmtime_run_args(wasip1, Path::new("/sb"), out_wasm, &[]);
    let threaded_run = build_wasmtime_run_args(
        wasip1_threads,
        Path::new("/sb"),
        out_wasm,
        &[String::from("--n"), String::from("4")],
    );

    check(
        plain_compile.len() == 6
            && plain_compile
                .iter()
                .any(|a| a.to_string_lossy() == "--wasm-stack-size=16777216")
            && full_compile
                .iter()
                .any(|a| a.to_string_lossy() == "--wasi-sysroot=/sysroot")
            && plain_run
                == [
                    "run",
                    "-W",
                    "tail-call=y",
                    "-W",
                    "exceptions=y",
                    "-W",
                    "max-wasm-stack=33554432",
                    "--dir",
                    "/sb::.",
                    "/sb/olang_out.wasm",
                ]
            && threaded_run
                == [
                    "run",
                    "-W",
                    "tail-call=y",
                    "-W",
                    "exceptions=y",
                    "-W",
                    "max-wasm-stack=33554432",
                    "-S",
                    "threads=y",
                    "-W",
                    "threads=y",
                    "-W",
                    "shared-memory=y",
                    "--dir",
                    "/sb::.",
                    "/sb/olang_out.wasm",
                    "--",
                    "--n",
                    "4",
                ],
        "WASM olang & wasmtime CLI builders match WASI Preview 1 and threads flags",
    )
}

/// Covers [`run_diff_oracle`] in `CompareOlangVsNative` under [`OracleTargetMode::WasmWasi`].
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn diff_oracle_wasm_wasi_compare_covers_all_branches() -> OlangResult<()> {
    let sb = SandboxDirPath::new("/sb_wasm")?;
    let ml_path = OcamlSourcePath::new("/suite/w.ml")?;
    let vfs = InMemoryFs::new();
    vfs.write_bytes(Path::new("/suite/Inputs/stub.c"), b"int s;")?;
    vfs.write_bytes(
        ml_path.as_path(),
        b"(* C-STUBS: Inputs/stub.c *)\n(* RUN-ARGS: --flag *)\nlet () = ()\n",
    )?;
    let runner = RecordedProcessRunner::new();

    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let tc_wasip1 = OracleToolchain::new(
        PathBuf::from("ocamlc.opt"),
        PathBuf::from("ocamlopt.opt"),
        Some(PathBuf::from("/bin/olang")),
    )
    .with_target_mode(OracleTargetMode::wasm_wasi(
        wasip1,
        PathBuf::from("/bin/wasmtime"),
        None,
    ));

    runner.push_response(Ok(ok_out("")));
    runner.push_response(Ok(ok_out("42\n")));
    runner.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(1),
        raw_stdout: Vec::new(),
        raw_stderr: b"wasm-ld failed".to_vec(),
        duration_ms: 1,
    }));
    check(
        run_diff_oracle(
            &ml_path,
            OracleRunMode::CompareOlangVsNative,
            ConcurrencyOutputPolicy::DeterministicExact,
            &tc_wasip1,
            &sb,
            &vfs,
            &runner,
        )
        .is_err(),
        "WasmWasi olang compile failure propagated",
    )?;

    runner.push_response(Ok(ok_out("")));
    runner.push_response(Ok(ok_out("42\n")));
    runner.push_response(Ok(ok_out("")));
    check(
        run_diff_oracle(
            &ml_path,
            OracleRunMode::CompareOlangVsNative,
            ConcurrencyOutputPolicy::DeterministicExact,
            &tc_wasip1,
            &sb,
            &vfs,
            &runner,
        )
        .is_err(),
        "WasmWasi wasmtime spawn error propagated",
    )?;

    assert_wasm_wasi_parity_and_threads(&ml_path, &sb, &vfs, &tc_wasip1)
}

/// Verifies `WasmWasi` output mismatch detection and `wasm32-wasip1-threads` parity execution.
///
/// # Arguments
/// * `ml_path` - Validated `.ml` test path.
/// * `sb` - Sandbox directory path.
/// * `vfs` - Populated [`InMemoryFs`].
/// * `tc_wasip1` - `wasm32-wasip1` [`OracleToolchain`].
///
/// # Errors
/// Returns an [`OlangError`] on unexpected oracle results.
fn assert_wasm_wasi_parity_and_threads(
    ml_path: &OcamlSourcePath,
    sb: &SandboxDirPath,
    vfs: &InMemoryFs,
    tc_wasip1: &OracleToolchain,
) -> OlangResult<()> {
    let runner = RecordedProcessRunner::new();
    runner.push_response(Ok(ok_out("")));
    runner.push_response(Ok(ok_out("42\n")));
    runner.push_response(Ok(ok_out("")));
    runner.push_response(Ok(ok_out("99\n")));
    check(
        matches!(
            run_diff_oracle(
                ml_path,
                OracleRunMode::CompareOlangVsNative,
                ConcurrencyOutputPolicy::DeterministicExact,
                tc_wasip1,
                sb,
                vfs,
                &runner,
            ),
            Err(OlangError::OracleComparisonMismatch { .. })
        ),
        "WasmWasi stdout mismatch rejected",
    )?;

    let threads_triple = TargetTriple::new("wasm32-wasip1-threads")?;
    let tc_threads = tc_wasip1.clone().with_target_mode(
        OracleTargetMode::wasm_wasi(
            threads_triple,
            PathBuf::from("/bin/wasmtime"),
            Some(PathBuf::from("/sdk/wasi-sysroot")),
        )
        .with_extra_driver_flags(vec![String::from("-O2")]),
    );
    for _ in 0..2 {
        runner.push_response(Ok(ok_out("")));
        runner.push_response(Ok(ok_out("42\n")));
    }
    let verified = run_diff_oracle(
        ml_path,
        OracleRunMode::CompareOlangVsNative,
        ConcurrencyOutputPolicy::DeterministicExact,
        &tc_threads,
        sb,
        vfs,
        &runner,
    )?;
    let calls = runner.calls();
    check(
        verified.stdout == "42\n"
            && calls.get(6).is_some_and(|c| {
                c.binary == Path::new("/bin/olang")
                    && c.args
                        .iter()
                        .any(|a| a.to_string_lossy() == "wasm32-wasip1-threads")
                    && c.args
                        .iter()
                        .any(|a| a.to_string_lossy() == "--wasi-sysroot=/sdk/wasi-sysroot")
            })
            && calls.get(7).is_some_and(|c| {
                c.binary == Path::new("/bin/wasmtime")
                    && c.args.iter().any(|a| a.to_string_lossy() == "threads=y")
                    && c.args.iter().any(|a| a.to_string_lossy() == "--flag")
            }),
        "wasm32-wasip1-threads invokes olang --target and wasmtime -S/-W threads=y",
    )
}
