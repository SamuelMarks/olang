// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: specs/CLEAN_ROOM_PROTOCOL.md#black-box-oracle-probing
//! Integration tests achieving 100% function, line, region, and branch coverage for `olang-oracle`.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_oracle::{
    BacktraceFrame, BacktraceParityMode, FourWayExecutionReport, FourWayToolchain,
    NormalizedExecution, OracleTargetMode, OracleToolchain, TestHeaderDirectives,
    absolutize_binary_with_cwd, absolutize_dir_with_cwd, build_olangc_compile_args,
    build_olangrun_exec_args, build_toolchain_subprocess_env,
    build_toolchain_subprocess_env_with_backtrace, build_wasm_olang_compile_args,
    build_wasmtime_run_args, discover_wasmtime_binary, executions_equivalent,
    executions_equivalent_with_backtrace, extract_backtrace_file_line_frames, filename_or_default,
    filter_user_backtrace_frames, is_backtrace_frame_line, merge_toolchain_env_from,
    normalize_stream, parent_dir_or_dot, parse_test_directives, resolve_companion_path,
    run_diff_oracle, run_diff_oracle_multi, run_four_way_diff_oracle,
    run_four_way_diff_oracle_multi, strip_backtrace_lines,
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
    let inputs = vec![OsString::from("t.ml")];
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

/// Helper building a [`CommandOutput`] with exit code, stdout, and stderr.
///
/// # Arguments
/// * `code` - Raw process exit code.
/// * `stdout` - UTF-8 stdout payload.
/// * `stderr` - UTF-8 stderr payload.
///
/// # Returns
/// Configured [`CommandOutput`].
fn full_out(code: i32, stdout: &str, stderr: &str) -> CommandOutput {
    CommandOutput {
        exit_code: ProcessExitCode::new(code),
        raw_stdout: stdout.as_bytes().to_vec(),
        raw_stderr: stderr.as_bytes().to_vec(),
        duration_ms: 1,
    }
}

/// Covers [`BacktraceParityMode`], [`BacktraceFrame`], frame extraction, stripping, filtering, and equivalence.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected backtrace parsing or comparison behavior.
#[test]
fn backtrace_frame_parser_and_parity_mode_cover_all_branches() -> OlangResult<()> {
    let sup = BacktraceParityMode::default();
    let ena = BacktraceParityMode::Enabled;
    let env_bt = build_toolchain_subprocess_env_with_backtrace(ena);
    check(
        sup == BacktraceParityMode::Suppressed
            && sup == clone_val(&sup)
            && sup != ena
            && !format!("{ena:?}").is_empty()
            && sup.ocamlrunparam_value() == "b=0"
            && ena.ocamlrunparam_value() == "b=1"
            && !sup.is_enabled()
            && ena.is_enabled()
            && env_bt.get("OCAMLRUNPARAM").map(String::as_str) == Some("b=1"),
        "BacktraceParityMode methods and subprocess env",
    )?;

    check(
        is_backtrace_frame_line("Raised at Throw.boom in file \"throw.ml\", line 4")
            && is_backtrace_frame_line("Re-raised at Wrap.f in file \"wrap.ml\", line 9")
            && is_backtrace_frame_line(
                "Raised by primitive operation at Stdlib.fail in file \"stdlib.ml\", line 2",
            )
            && is_backtrace_frame_line("Called from Main in file \"main.ml\", line 12")
            && is_backtrace_frame_line("  (Program not linked with -g, cannot print backtrace)")
            && !is_backtrace_frame_line("Fatal error: exception Failure(\"boom\")"),
        "is_backtrace_frame_line covers all 5 prefixes and non-backtrace lines",
    )?;

    check(
        strip_backtrace_lines("Raised at M.f in file \"a.ml\", line 1\n").is_empty()
            && strip_backtrace_lines(
                "Fatal error: exception Not_found\nRaised at M.f in file \"a.ml\", line 3\n",
            ) == "Fatal error: exception Not_found\n"
            && strip_backtrace_lines(
                "Fatal error: exception Not_found\nCalled from M.g in file \"a.ml\", line 8",
            ) == "Fatal error: exception Not_found",
        "strip_backtrace_lines covers empty, trailing-newline, and non-newline streams",
    )?;

    assert_backtrace_extraction()?;
    assert_backtrace_equivalence()
}

/// Exercises every branch of [`extract_backtrace_file_line_frames`] and [`filter_user_backtrace_frames`].
///
/// # Errors
/// Returns an [`OlangError`] on unexpected extraction or filtering results.
fn assert_backtrace_extraction() -> OlangResult<()> {
    let sample_stderr = concat!(
        "Fatal error: exception Failure(\"boom\")\n",
        "Raised at unknown location\n",
        "Raised at M.f in file \"unterminated\n",
        "Raised at Bare.f in file \"bare.ml\" (inlined), line 7, characters 2-10\n",
        "Re-raised at Bare.f in file \"bare.ml\", line 7, characters 2-10 (inlined)\n",
        "Called from Win.g in file \"C:\\sb\\\\sub/helper.ml\", line 14, characters 4-20\n",
        "Called from Stub in file \"/sb/stub.c\", line 3\n",
        "Called from NoLine in file \"noline.ml\", characters 1-5\n",
        "Called from BadDigits in file \"baddig.ml\", line abc\n",
        "Called from ZeroLine in file \"zero.ml\", line 0\n",
        "Called from Stdlib.Fun in file \"stdlib.ml\", line 33\n",
    );
    let raw_frames = extract_backtrace_file_line_frames(sample_stderr);
    let f_bare = BacktraceFrame {
        file_name: String::from("bare.ml"),
        line: 7,
    };
    let f_helper = BacktraceFrame {
        file_name: String::from("helper.ml"),
        line: 14,
    };
    let f_stdlib = BacktraceFrame {
        file_name: String::from("stdlib.ml"),
        line: 33,
    };
    check(
        f_bare == clone_val(&f_bare)
            && f_bare != f_helper
            && !format!("{f_bare:?}").is_empty()
            && raw_frames
                == [
                    f_bare.clone(),
                    f_bare.clone(),
                    f_helper.clone(),
                    f_stdlib.clone(),
                ]
            && filter_user_backtrace_frames(&raw_frames, &[])
                == [f_bare.clone(), f_helper.clone(), f_stdlib]
            && filter_user_backtrace_frames(
                &raw_frames,
                &[String::from("BARE.ML"), String::from("helper.ml")],
            ) == [f_bare, f_helper],
        "extract_backtrace_file_line_frames and filter_user_backtrace_frames",
    )
}

/// Exercises every branch of [`executions_equivalent_with_backtrace`].
///
/// # Errors
/// Returns an [`OlangError`] on unexpected equivalence comparison results.
fn assert_backtrace_equivalence() -> OlangResult<()> {
    let units = vec![String::from("t.ml")];
    let ref_throw = NormalizedExecution {
        exit_code: ProcessExitCode::new(2),
        stdout: String::new(),
        stderr: String::from(
            "Fatal error: exception Exit\nRaised at T.f in file \"/sb/t.ml\" (inlined), line 5\nCalled from Stdlib in file \"stdlib.ml\", line 9\n",
        ),
    };
    let cand_match = NormalizedExecution {
        exit_code: ProcessExitCode::new(2),
        stdout: String::new(),
        stderr: String::from(
            "Fatal error: exception Exit\nRaised at T.f in file \"t.ml\", line 5, characters 2-8 (inlined)\n",
        ),
    };
    let cand_empty_bt = NormalizedExecution {
        stderr: String::from("Fatal error: exception Exit\n"),
        ..cand_match.clone()
    };
    let cand_wrong_line = NormalizedExecution {
        stderr: String::from(
            "Fatal error: exception Exit\nRaised at T.f in file \"t.ml\", line 6\n",
        ),
        ..cand_match.clone()
    };
    let cand_wrong_exn = NormalizedExecution {
        stderr: String::from(
            "Fatal error: exception Not_found\nRaised at T.f in file \"t.ml\", line 5\n",
        ),
        ..cand_match.clone()
    };
    let ok_exec = NormalizedExecution {
        exit_code: ProcessExitCode::new(0),
        stdout: String::from("ok\n"),
        stderr: String::new(),
    };
    let nonzero_non_exn = NormalizedExecution {
        exit_code: ProcessExitCode::new(3),
        stdout: String::new(),
        stderr: String::from("user exit 3\n"),
    };

    check(
        executions_equivalent_with_backtrace(
            ConcurrencyOutputPolicy::DeterministicExact,
            BacktraceParityMode::Suppressed,
            &units,
            &ok_exec,
            &ok_exec,
        ) && executions_equivalent_with_backtrace(
            ConcurrencyOutputPolicy::DeterministicExact,
            BacktraceParityMode::Enabled,
            &units,
            &ok_exec,
            &ok_exec,
        ) && executions_equivalent_with_backtrace(
            ConcurrencyOutputPolicy::DeterministicExact,
            BacktraceParityMode::Enabled,
            &units,
            &nonzero_non_exn,
            &nonzero_non_exn,
        ) && executions_equivalent_with_backtrace(
            ConcurrencyOutputPolicy::DeterministicExact,
            BacktraceParityMode::Enabled,
            &units,
            &cand_match,
            &ref_throw,
        ) && !executions_equivalent_with_backtrace(
            ConcurrencyOutputPolicy::DeterministicExact,
            BacktraceParityMode::Enabled,
            &units,
            &cand_empty_bt,
            &ref_throw,
        ) && !executions_equivalent_with_backtrace(
            ConcurrencyOutputPolicy::DeterministicExact,
            BacktraceParityMode::Enabled,
            &units,
            &cand_wrong_line,
            &ref_throw,
        ) && !executions_equivalent_with_backtrace(
            ConcurrencyOutputPolicy::DeterministicExact,
            BacktraceParityMode::Enabled,
            &units,
            &cand_wrong_exn,
            &ref_throw,
        ),
        "executions_equivalent_with_backtrace covers all branches",
    )
}

/// Covers `EXTRA-UNITS:`, `BACKTRACE-PARITY:`, path helpers, and `run_diff_oracle_multi` (recorded & live).
///
/// # Errors
/// Returns an [`OlangError`] on unexpected multi-unit or backtrace oracle behavior.
#[test]
fn multi_unit_directives_and_backtrace_oracle_cover_all_branches() -> OlangResult<()> {
    let d_en = parse_test_directives(
        Path::new("m.ml"),
        "(* EXTRA-UNITS: Inputs/a.mli Inputs/a.ml *)\n(* BACKTRACE-PARITY: enabled *)\n",
    )?;
    let d_sup = parse_test_directives(Path::new("m.ml"), "(* BACKTRACE-PARITY: suppressed *)")?;
    check(
        d_en.extra_units == [PathBuf::from("Inputs/a.mli"), PathBuf::from("Inputs/a.ml")]
            && d_en.backtrace_override == Some(BacktraceParityMode::Enabled)
            && d_sup.backtrace_override == Some(BacktraceParityMode::Suppressed)
            && parse_test_directives(Path::new("m.ml"), "(* BACKTRACE-PARITY: maybe *)").is_err(),
        "EXTRA-UNITS and BACKTRACE-PARITY directive parsing",
    )?;

    check(
        filename_or_default(Path::new("/dir/mod.ml"), "fallback.ml") == "mod.ml"
            && filename_or_default(Path::new(""), "fallback.ml") == "fallback.ml"
            && parent_dir_or_dot(Path::new("/suite/t.ml")) == Path::new("/suite")
            && parent_dir_or_dot(Path::new("t.ml")) == Path::new(".")
            && parent_dir_or_dot(Path::new("/")) == Path::new(".")
            && resolve_companion_path(Path::new("/suite"), Path::new("Inputs/h.ml"))
                == Path::new("/suite/Inputs/h.ml")
            && resolve_companion_path(Path::new("/suite"), Path::new("/abs/h.mli"))
                == Path::new("/abs/h.mli"),
        "filename_or_default, parent_dir_or_dot, and resolve_companion_path",
    )?;

    let sb = SandboxDirPath::new("/sb_multi")?;
    let bare_ml = OcamlSourcePath::new("main.ml")?;
    let tc = OracleToolchain::new(
        PathBuf::from("ocamlc.opt"),
        PathBuf::from("ocamlopt.opt"),
        Some(PathBuf::from("/bin/olang")),
    )
    .with_backtrace_mode(BacktraceParityMode::Enabled);

    let vfs = InMemoryFs::new();
    vfs.write_bytes(
        bare_ml.as_path(),
        b"(* EXTRA-UNITS: Inputs/h.ml *)\n(* EXPECT-EXIT: 2 *)\nlet () = H.boom ()\n",
    )?;
    let runner = RecordedProcessRunner::new();
    check(
        run_diff_oracle_multi(
            &[PathBuf::from("/abs/h.mli")],
            &bare_ml,
            OracleRunMode::CompareOlangVsNative,
            ConcurrencyOutputPolicy::DeterministicExact,
            &tc,
            &sb,
            (&vfs, &runner),
        )
        .is_err(),
        "missing extra unit read error",
    )?;

    vfs.write_bytes(Path::new("/abs/h.mli"), b"val boom : unit -> unit\n")?;
    vfs.write_bytes(Path::new("./Inputs/h.ml"), b"let boom () = raise Exit\n")?;
    vfs.inject_io_failure("/sb_multi/h.mli");
    check(
        run_diff_oracle_multi(
            &[PathBuf::from("/abs/h.mli")],
            &bare_ml,
            OracleRunMode::CompareOlangVsNative,
            ConcurrencyOutputPolicy::DeterministicExact,
            &tc,
            &sb,
            (&vfs, &runner),
        )
        .is_err(),
        "extra unit write fault",
    )?;

    assert_multi_unit_backtrace_compare_and_live(&bare_ml, &sb, &tc)
}

/// Exercises `run_diff_oracle_multi` under `BacktraceParityMode::Enabled` for `HostNative`, `WasmWasi`, and live OCaml 5.
///
/// # Arguments
/// * `bare_ml` - Primary `.ml` path (`"main.ml"`).
/// * `sb` - Sandbox directory path.
/// * `tc` - Backtrace-enabled [`OracleToolchain`].
///
/// # Errors
/// Returns an [`OlangError`] on unexpected comparison or live calibration results.
fn assert_multi_unit_backtrace_compare_and_live(
    bare_ml: &OcamlSourcePath,
    sb: &SandboxDirPath,
    tc: &OracleToolchain,
) -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    vfs.write_bytes(Path::new("/abs/h.mli"), b"val boom : unit -> unit\n")?;
    vfs.write_bytes(Path::new("./Inputs/h.ml"), b"let boom () = raise Exit\n")?;
    vfs.write_bytes(
        bare_ml.as_path(),
        b"(* EXTRA-UNITS: Inputs/h.ml *)\n(* EXPECT-EXIT: 2 *)\nlet () = H.boom ()\n",
    )?;

    let bt_err = "Fatal error: exception Stdlib.Exit\nRaised at H.boom in file \"h.ml\", line 1\nCalled from Main in file \"main.ml\", line 3\n";
    let runner = RecordedProcessRunner::new();
    for _ in 0..2 {
        runner.push_response(Ok(ok_out("")));
        runner.push_response(Ok(full_out(2, "", bt_err)));
    }
    let nat_res = run_diff_oracle_multi(
        &[PathBuf::from("/abs/h.mli")],
        bare_ml,
        OracleRunMode::CompareOlangVsNative,
        ConcurrencyOutputPolicy::DeterministicExact,
        tc,
        sb,
        (&vfs, &runner),
    )?;

    let wasm_tc = tc.clone().with_target_mode(OracleTargetMode::wasm_wasi(
        TargetTriple::new("wasm32-wasip1")?,
        PathBuf::from("/bin/wasmtime"),
        None,
    ));
    for _ in 0..2 {
        runner.push_response(Ok(ok_out("")));
        runner.push_response(Ok(full_out(2, "", bt_err)));
    }
    let wasm_res = run_diff_oracle_multi(
        &[PathBuf::from("/abs/h.mli")],
        bare_ml,
        OracleRunMode::CompareOlangVsNative,
        ConcurrencyOutputPolicy::DeterministicExact,
        &wasm_tc,
        sb,
        (&vfs, &runner),
    )?;
    let calls = runner.calls();
    check(
        nat_res.exit_code == ProcessExitCode::new(2)
            && wasm_res.exit_code == ProcessExitCode::new(2)
            && calls
                .first()
                .is_some_and(|c| c.args.iter().any(|a| a.to_string_lossy() == "-g"))
            && calls
                .get(6)
                .is_some_and(|c| c.args.iter().any(|a| a.to_string_lossy() == "-g")),
        "HostNative and WasmWasi pass -g and match symbolized backtraces",
    )?;

    if let Some(live_tc) = discover_optional_oracle_toolchain()
        && live_tc
            .verify_ocaml5(&OSProcessRunner)
            .is_ok_and(|v| v.starts_with("5."))
    {
        let tmp = std::env::temp_dir().join(format!("olang_bt_live_{}", std::process::id()));
        StdFs.create_dir_all(&tmp.join("Inputs"))?;
        StdFs.write_bytes(&tmp.join("Inputs/h.mli"), b"val boom : int -> int\n")?;
        StdFs.write_bytes(
            &tmp.join("Inputs/h.ml"),
            b"let[@inline never] boom x =\n  if x > 0 then invalid_arg \"pos\" else x\n",
        )?;
        let main_p = tmp.join("bt_main.ml");
        StdFs.write_bytes(
            &main_p,
            b"(* EXTRA-UNITS: Inputs/h.mli Inputs/h.ml *)\n(* BACKTRACE-PARITY: enabled *)\n(* EXPECT-EXIT: 2 *)\nlet () = ignore (H.boom 7)\n",
        )?;
        let live_bt = run_diff_oracle(
            &OcamlSourcePath::new(&main_p)?,
            OracleRunMode::CalibrateBytecodeVsNative,
            ConcurrencyOutputPolicy::DeterministicExact,
            &live_tc,
            &SandboxDirPath::new(tmp.join("sb"))?,
            &StdFs,
            &OSProcessRunner,
        )?;
        let _ = StdFs.remove_dir_all(&tmp);
        check(
            live_bt.exit_code == ProcessExitCode::new(2),
            "live OCaml 5.x bytecode vs native backtrace parity passes on .mli+.ml",
        )?;
    }
    Ok(())
}

/// Covers [`FourWayToolchain`], [`FourWayExecutionReport`], `olang-bc` CLI builders, and 4-way single-unit runs.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected 4-way oracle behavior.
#[test]
fn four_way_toolchain_and_single_unit_oracle_cover_all_branches() -> OlangResult<()> {
    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let fw = FourWayToolchain::new(
        PathBuf::from("ocamlopt.opt"),
        PathBuf::from("/bin/olang"),
        wasip1,
        PathBuf::from("/bin/wasmtime"),
        PathBuf::from("/bin/olang-bc"),
        PathBuf::from("/bin/olang-bc"),
    )
    .with_wasi_sysroot(Some(PathBuf::from("/wasi")))
    .with_wasm_extra_flags(vec![String::from("-O2")])
    .with_backtrace_mode(BacktraceParityMode::Suppressed);
    let fw_alias = FourWayToolchain {
        olangc_bin: PathBuf::from("olangc"),
        olangrun_bin: PathBuf::from("olangrun"),
        ..fw.clone()
    };

    let bc_out = Path::new("/sb/olang_out.bc");
    let c_unified = build_olangc_compile_args(
        Path::new("/bin/olang-bc"),
        &["-I", "."],
        &[OsString::from("t.ml")],
        bc_out,
    );
    let c_alias = build_olangc_compile_args(
        Path::new("olangc"),
        &["-I", "."],
        &[OsString::from("t.ml")],
        bc_out,
    );
    let c_empty = build_olangc_compile_args(Path::new(""), &[], &[], bc_out);
    let r_unified = build_olangrun_exec_args(Path::new("/bin/olang-bc"), bc_out);
    let r_alias = build_olangrun_exec_args(Path::new("olangrun"), bc_out);
    check(
        fw == clone_val(&fw)
            && fw != fw_alias
            && !format!("{fw:?}").is_empty()
            && c_unified.first().is_some_and(|a| a == "compile")
            && c_alias.first().is_some_and(|a| a == "-I")
            && c_empty.first().is_some_and(|a| a == "-o")
            && r_unified.first().is_some_and(|a| a == "run")
            && r_alias.first().is_some_and(|a| a == "-I"),
        "FourWayToolchain builders and olang-bc/olangc/olangrun arg dispatch",
    )?;

    assert_four_way_single_unit_errors_and_success(&fw, &fw_alias)
}

/// Exercises all error and success paths of [`run_four_way_diff_oracle`] on a single `.ml` unit.
///
/// # Arguments
/// * `fw` - Unified `olang-bc` [`FourWayToolchain`].
/// * `fw_alias` - `olangc`/`olangrun` alias [`FourWayToolchain`].
///
/// # Errors
/// Returns an [`OlangError`] on unexpected 4-way oracle outcomes.
fn assert_four_way_single_unit_errors_and_success(
    fw: &FourWayToolchain,
    fw_alias: &FourWayToolchain,
) -> OlangResult<()> {
    let sb = SandboxDirPath::new("/sb_4w")?;
    let ml = OcamlSourcePath::new("/suite/p.ml")?;
    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();

    check(
        run_four_way_diff_oracle(
            &ml,
            ConcurrencyOutputPolicy::DeterministicExact,
            fw,
            &sb,
            &vfs,
            &runner,
        )
        .is_err(),
        "4-way missing test file",
    )?;
    vfs.write_bytes(ml.as_path(), b"(* EXPECT-EXIT: nope *)")?;
    check(
        run_four_way_diff_oracle(
            &ml,
            ConcurrencyOutputPolicy::DeterministicExact,
            fw,
            &sb,
            &vfs,
            &runner,
        )
        .is_err(),
        "4-way directive syntax error",
    )?;
    vfs.write_bytes(ml.as_path(), b"(* EXPECT-STDOUT: 77 *)\nlet () = ()\n")?;
    vfs.inject_io_failure("/sb_4w_fail");
    check(
        run_four_way_diff_oracle(
            &ml,
            ConcurrencyOutputPolicy::DeterministicExact,
            fw,
            &SandboxDirPath::new("/sb_4w_fail")?,
            &vfs,
            &runner,
        )
        .is_err(),
        "4-way stage mkdir failure",
    )?;

    check(
        run_four_way_diff_oracle(
            &ml,
            ConcurrencyOutputPolicy::DeterministicExact,
            fw,
            &sb,
            &vfs,
            &runner,
        )
        .is_err(),
        "4-way ocamlopt spawn error",
    )?;
    runner.push_response(Ok(ok_out("")));
    runner.push_response(Ok(ok_out("wrong\n")));
    check(
        run_four_way_diff_oracle(
            &ml,
            ConcurrencyOutputPolicy::DeterministicExact,
            fw,
            &sb,
            &vfs,
            &runner,
        )
        .is_err(),
        "4-way reference EXPECT-STDOUT failure",
    )?;

    assert_four_way_native_and_wasm_mismatches(&ml, &sb, &vfs, fw_alias)?;
    assert_four_way_bc_errors_and_report(&ml, &sb, &vfs, fw_alias)
}

/// Exercises `olang` native and `olang` Wasm compile/mismatch branches in [`run_four_way_diff_oracle`].
///
/// # Arguments
/// * `ml` - Validated `.ml` test path.
/// * `sb` - Sandbox directory path.
/// * `vfs` - Populated [`InMemoryFs`].
/// * `fw` - [`FourWayToolchain`] under test.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected 4-way oracle outcomes.
fn assert_four_way_native_and_wasm_mismatches(
    ml: &OcamlSourcePath,
    sb: &SandboxDirPath,
    vfs: &InMemoryFs,
    fw: &FourWayToolchain,
) -> OlangResult<()> {
    let runner = RecordedProcessRunner::new();
    runner.push_response(Ok(ok_out("")));
    runner.push_response(Ok(ok_out("77\n")));
    check(
        run_four_way_diff_oracle(
            ml,
            ConcurrencyOutputPolicy::DeterministicExact,
            fw,
            sb,
            vfs,
            &runner,
        )
        .is_err(),
        "4-way olang native compile error",
    )?;
    for out in ["", "77\n", "", "88\n"] {
        runner.push_response(Ok(ok_out(out)));
    }
    check(
        matches!(
            run_four_way_diff_oracle(
                ml,
                ConcurrencyOutputPolicy::DeterministicExact,
                fw,
                sb,
                vfs,
                &runner,
            ),
            Err(OlangError::OracleComparisonMismatch { .. })
        ),
        "4-way olang native mismatch",
    )?;
    for out in ["", "77\n", "", "77\n"] {
        runner.push_response(Ok(ok_out(out)));
    }
    check(
        run_four_way_diff_oracle(
            ml,
            ConcurrencyOutputPolicy::DeterministicExact,
            fw,
            sb,
            vfs,
            &runner,
        )
        .is_err(),
        "4-way olang wasm compile error",
    )?;
    for out in ["", "77\n", "", "77\n", "", "99\n"] {
        runner.push_response(Ok(ok_out(out)));
    }
    check(
        matches!(
            run_four_way_diff_oracle(
                ml,
                ConcurrencyOutputPolicy::DeterministicExact,
                fw,
                sb,
                vfs,
                &runner,
            ),
            Err(OlangError::OracleComparisonMismatch { .. })
        ),
        "4-way olang wasm mismatch",
    )
}

/// Exercises `olang-bc` single-unit compile/run/UTF-8/mismatch branches and full 4-way success.
///
/// # Arguments
/// * `ml` - Validated `.ml` test path.
/// * `sb` - Sandbox directory path.
/// * `vfs` - Populated [`InMemoryFs`].
/// * `fw` - [`FourWayToolchain`] under test.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected 4-way oracle outcomes.
fn assert_four_way_bc_errors_and_report(
    ml: &OcamlSourcePath,
    sb: &SandboxDirPath,
    vfs: &InMemoryFs,
    fw: &FourWayToolchain,
) -> OlangResult<()> {
    let runner = RecordedProcessRunner::new();
    for leg in 0..4_u8 {
        for out in ["", "77\n", "", "77\n", "", "77\n"] {
            runner.push_response(Ok(ok_out(out)));
        }
        if leg == 1 {
            runner.push_response(Ok(ok_out("")));
        } else if leg == 2 {
            runner.push_response(Ok(ok_out("")));
            runner.push_response(Ok(CommandOutput {
                exit_code: ProcessExitCode::new(0),
                raw_stdout: vec![0xFF_u8],
                raw_stderr: Vec::new(),
                duration_ms: 1,
            }));
        } else if leg == 3 {
            runner.push_response(Ok(ok_out("")));
            runner.push_response(Ok(ok_out("00\n")));
        }
        check(
            run_four_way_diff_oracle(
                ml,
                ConcurrencyOutputPolicy::DeterministicExact,
                fw,
                sb,
                vfs,
                &runner,
            )
            .is_err(),
            "4-way olang-bc error/mismatch branch",
        )?;
    }

    for out in ["", "77\n", "", "77\n", "", "77\n", "", "77\n"] {
        runner.push_response(Ok(ok_out(out)));
    }
    let rep: FourWayExecutionReport = run_four_way_diff_oracle(
        ml,
        ConcurrencyOutputPolicy::DeterministicExact,
        fw,
        sb,
        vfs,
        &runner,
    )?;
    let rep_diff = FourWayExecutionReport {
        olang_bytecode: NormalizedExecution {
            exit_code: ProcessExitCode::new(0),
            stdout: String::from("other"),
            stderr: String::new(),
        },
        ..rep.clone()
    };
    check(
        rep == clone_val(&rep)
            && rep != rep_diff
            && !format!("{rep:?}").is_empty()
            && rep.olang_bytecode.stdout == "77\n",
        "4-way single-unit report verified",
    )
}

/// Covers [`run_four_way_diff_oracle_multi`] multi-unit `.mli` + `.ml` bytecode `-c` compile & link branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected 4-way multi-unit outcomes.
#[test]
fn four_way_multi_unit_mli_and_ml_oracle_covers_all_branches() -> OlangResult<()> {
    let fw = FourWayToolchain::new(
        PathBuf::from("ocamlopt.opt"),
        PathBuf::from("/bin/olang"),
        TargetTriple::new("wasm32-wasip1")?,
        PathBuf::from("/bin/wasmtime"),
        PathBuf::from("/bin/olang-bc"),
        PathBuf::from("/bin/olang-bc"),
    );
    let sb = SandboxDirPath::new("/sb_4w_m")?;
    let ml = OcamlSourcePath::new("/suite/app.ml")?;
    let vfs = InMemoryFs::new();
    vfs.write_bytes(Path::new("/suite/Inputs/lib.mli"), b"val v : int\n")?;
    vfs.write_bytes(Path::new("/suite/Inputs/lib.ml"), b"let v = 55\n")?;
    vfs.write_bytes(
        ml.as_path(),
        b"(* EXTRA-UNITS: Inputs/lib.ml *)\nlet () = print_int Lib.v\n",
    )?;
    let extra = [PathBuf::from("Inputs/lib.mli")];
    let runner = RecordedProcessRunner::new();

    // 1) Multi-unit olang-bc `-c` unit compile failure
    for out in ["", "55", "", "55", "", "55"] {
        runner.push_response(Ok(ok_out(out)));
    }
    runner.push_response(Ok(full_out(1, "", "ocmi err")));
    check(
        run_four_way_diff_oracle_multi(
            &extra,
            &ml,
            ConcurrencyOutputPolicy::DeterministicExact,
            &fw,
            &sb,
            &vfs,
            &runner,
        )
        .is_err(),
        "4-way multi-unit -c compile failure",
    )?;

    // 2) Multi-unit olang-bc link failure (lib.mli ok, lib.ml ok, app.ml ok, link fails)
    for out in ["", "55", "", "55", "", "55", "", "", ""] {
        runner.push_response(Ok(ok_out(out)));
    }
    runner.push_response(Ok(full_out(1, "", "link err")));
    check(
        run_four_way_diff_oracle_multi(
            &extra,
            &ml,
            ConcurrencyOutputPolicy::DeterministicExact,
            &fw,
            &sb,
            &vfs,
            &runner,
        )
        .is_err(),
        "4-way multi-unit link failure",
    )?;

    // 3) Multi-unit full 4-way success (lib.mli -> .ocmi, lib.ml -> .ocmo, app.ml -> .ocmo, link -> .bc, run -> "55")
    for out in ["", "55", "", "55", "", "55", "", "", "", "", "55"] {
        runner.push_response(Ok(ok_out(out)));
    }
    let rep = run_four_way_diff_oracle_multi(
        &extra,
        &ml,
        ConcurrencyOutputPolicy::DeterministicExact,
        &fw,
        &sb,
        &vfs,
        &runner,
    )?;
    check(
        rep.ocamlopt_native.stdout == "55" && rep.olang_bytecode.stdout == "55",
        "4-way multi-unit .mli + .ml full parity passes",
    )
}
