// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration tests achieving 100% function, line, region, and branch coverage for `olang-lit-tools`.

use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_lit_tools::{
    check_cmi::{extract_expected_cmi, run_check_cmi},
    check_errors::{
        ErrorDirectiveSuite, OracleExpectation, extract_diagnostic_line_number,
        parse_error_directives, run_check_errors,
    },
    check_symbols::{parse_symbol_expectations, run_check_symbols},
    comment_lexer::{ExtractedComment, extract_top_level_comments},
    lit_config::{
        LIT_PASSTHROUGH_ENV_KEYS, LIT_WASM_RT_FEATURES, LitSitePaths, LitWasmDiscovery,
        discover_lit_wasm_tools, write_lit_site_cfg, write_lit_site_cfg_with_env,
    },
};
use olang_ports::{
    fs::{FsPort, InMemoryFs, StdFs},
    process::{CommandOutput, OSProcessRunner, RecordedProcessRunner},
};
use olang_types::{
    modes::{ErrorCheckDriverMode, ProcessExitCode},
    paths::SandboxDirPath,
    span::LineNumber,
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
            tool: "lit_tools_coverage",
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

/// Covers `comment_lexer.rs` across nested comments, strings, char quotes, raw strings, and syntax errors.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn comment_lexer_covers_all_branches_and_errors() -> OlangResult<()> {
    let mut complex_src = String::from(
        r#"(* c1 (* nested "*) inside comment string"
still nested *) done *)
let ch1 = '"' and ch2 = 'a'
let r = { x = 1 }
let raw = {my_delim| (* fake_in_raw *)
|my_delim}
let lparen = (1 + 2)
let star = 2 * 3
(* c2 *)"#,
    );
    complex_src.push(char::from(0x0A));
    complex_src.push('"');
    complex_src.push(char::from(0x5C));
    complex_src.push('"');
    complex_src.push(char::from(0x5C));
    complex_src.push(char::from(0x0A));
    complex_src.push(char::from(0x0A));
    complex_src.push('"');
    complex_src.push('{');

    let extracted = extract_top_level_comments(Path::new("lex.ml"), &complex_src)?;
    check(extracted.len() == 2, "2 top-level comments")?;
    let c_first = ExtractedComment {
        start_line: LineNumber::new(1)?,
        body: String::from("x"),
    };
    check(
        extracted.first().is_some_and(|c| c.start_line.get() == 1)
            && extracted.get(1).is_some_and(|c| c.body.trim() == "c2")
            && c_first == clone_val(&c_first)
            && extracted.first() != Some(&c_first)
            && !format!("{c_first:?}").is_empty(),
        "ExtractedComment eq/debug",
    )?;

    for bad_src in [
        r#"let s = "unterminated"#,
        "let r = {id|unterminated",
        "(* unclosed outer (* inner *)",
        r#"(* unclosed string "inside comment"#,
    ] {
        check(
            extract_top_level_comments(Path::new("bad.ml"), bad_src).is_err(),
            "unterminated construct rejected",
        )?;
    }
    Ok(())
}

/// Covers `parse_error_directives` across clean, warning, error, and syntax-error comments.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn check_errors_directive_parser_covers_all_branches() -> OlangResult<()> {
    let clean: ErrorDirectiveSuite =
        parse_error_directives(Path::new("a.ml"), "(* note *) let x = 1")?;
    check(
        clean.oracle_expectation == OracleExpectation::CleanAccept
            && clean.diagnostics.is_empty()
            && clean == clone_val(&clean)
            && OracleExpectation::CleanAccept == clone_val(&OracleExpectation::CleanAccept)
            && !format!("{clean:?}").is_empty(),
        "clean suite",
    )?;

    let warn_only = parse_error_directives(
        Path::new("w.ml"),
        r"(* ORACLE-WARN *)
(* WARNING@+1: unused *)
let x = 1
",
    )?;
    check(
        warn_only.oracle_expectation == OracleExpectation::AcceptWithWarning
            && warn_only != clean
            && warn_only.diagnostics.len() == 1,
        "warn suite",
    )?;

    let warn_then_err = parse_error_directives(
        Path::new("we.ml"),
        r"(* WARNING: w1 *)
(* ERROR@-1: boom *)
(* WARNING: w2 *)
(* ORACLE-WARN *)
(* ORACLE-REJECT *)
",
    )?;
    check(
        warn_then_err.oracle_expectation == OracleExpectation::RejectWithError
            && warn_then_err.diagnostics.len() == 3,
        "error overrides warning",
    )?;
    let d0 = warn_then_err.diagnostics.first().cloned();
    let d1 = warn_then_err.diagnostics.get(1).cloned();
    check(
        d0 == clone_val(&d0) && d0 != d1 && !format!("{d0:?}").is_empty(),
        "ExpectedDiagnostic eq",
    )?;

    for bad_dir in [
        "(* unclosed",
        "(* ERROR no colon *)",
        "(* ERROR foo: missing_at *)",
        "(* ERROR@xyz: bad_int *)",
        "(* ERROR@-5: line_underflow *)",
        "(* ERROR:    *)",
    ] {
        check(
            parse_error_directives(Path::new("bad.ml"), bad_dir).is_err(),
            "bad directive rejected",
        )?;
    }
    Ok(())
}

/// Covers `run_check_errors` I/O faults and `OracleOcamlc` matrix (including live `ocamlc.opt` 5.x).
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn check_errors_oracle_mode_covers_all_branches() -> OlangResult<()> {
    let sb = SandboxDirPath::new("/sb")?;
    let mem = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();

    check(
        run_check_errors(
            Path::new("/missing.ml"),
            ErrorCheckDriverMode::OracleOcamlc,
            Path::new("ocamlc"),
            &sb,
            &mem,
            &runner,
        )
        .is_err(),
        "missing source err",
    )?;
    mem.write_bytes(Path::new("/bad_dir.ml"), b"(* ERROR bad *)")?;
    check(
        run_check_errors(
            Path::new("/bad_dir.ml"),
            ErrorCheckDriverMode::OracleOcamlc,
            Path::new("ocamlc"),
            &sb,
            &mem,
            &runner,
        )
        .is_err(),
        "directive parse err",
    )?;
    mem.write_bytes(Path::new("/clean.ml"), b"let x = 1")?;
    mem.inject_io_failure("/sb_fail");
    check(
        run_check_errors(
            Path::new("/clean.ml"),
            ErrorCheckDriverMode::OracleOcamlc,
            Path::new("ocamlc"),
            &SandboxDirPath::new("/sb_fail")?,
            &mem,
            &runner,
        )
        .is_err(),
        "sandbox mkdir fault",
    )?;
    mem.inject_io_failure("/sb/clean.ml");
    check(
        run_check_errors(
            Path::new("/clean.ml"),
            ErrorCheckDriverMode::OracleOcamlc,
            Path::new("ocamlc"),
            &sb,
            &mem,
            &runner,
        )
        .is_err(),
        "sandbox write fault",
    )?;
    Ok(())
}

/// Covers `OracleOcamlc` outcome matrix and live `ocamlc.opt` 5.x execution.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn check_errors_oracle_outcomes_and_live_ocamlc() -> OlangResult<()> {
    let sb = SandboxDirPath::new("/sb")?;
    let runner = RecordedProcessRunner::new();
    let vfs = InMemoryFs::new();
    vfs.write_bytes(Path::new("/c.ml"), b"let x = 1")?;
    vfs.write_bytes(Path::new("/w.ml"), br"(* WARNING: unused *) let x = 1")?;
    vfs.write_bytes(Path::new("/e.ml"), br"(* ERROR: type mismatch *) let x = 1")?;

    check(
        run_check_errors(
            Path::new("/c.ml"),
            ErrorCheckDriverMode::OracleOcamlc,
            Path::new("ocamlc"),
            &sb,
            &vfs,
            &runner,
        )
        .is_err(),
        "runner err propagated",
    )?;
    runner.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(0),
        raw_stdout: Vec::new(),
        raw_stderr: vec![0xFF_u8],
        duration_ms: 1,
    }));
    check(
        run_check_errors(
            Path::new("/c.ml"),
            ErrorCheckDriverMode::OracleOcamlc,
            Path::new("ocamlc"),
            &sb,
            &vfs,
            &runner,
        )
        .is_err(),
        "stderr utf8 err",
    )?;

    for (path_s, code, stderr_s, should_pass) in [
        ("/c.ml", 0, "", true),
        ("/c.ml", 0, "Warning 26: unused", false),
        ("/c.ml", 2, "Error: syntax", false),
        ("/w.ml", 0, "Warning 26: unused", true),
        ("/w.ml", 0, "", false),
        ("/w.ml", 2, "Warning 26", false),
        ("/e.ml", 2, "Error: type mismatch", true),
        ("/e.ml", 0, "", false),
    ] {
        runner.push_response(Ok(CommandOutput {
            exit_code: ProcessExitCode::new(code),
            raw_stdout: Vec::new(),
            raw_stderr: stderr_s.as_bytes().to_vec(),
            duration_ms: 1,
        }));
        let res = run_check_errors(
            Path::new(path_s),
            ErrorCheckDriverMode::OracleOcamlc,
            Path::new("ocamlc"),
            &sb,
            &vfs,
            &runner,
        );
        check(res.is_ok() == should_pass, "oracle outcome matrix")?;
    }

    let real_tmp = std::env::temp_dir().join(format!("olang_lit_live_{}", std::process::id()));
    StdFs.create_dir_all(&real_tmp)?;
    let live_ml = real_tmp.join("live_err.ml");
    StdFs.write_bytes(
        &live_ml,
        br#"(* ORACLE-REJECT *)
let bad : int = "not_int"
"#,
    )?;
    let mock_ocamlc = write_mock_ocamlc_script(&real_tmp)?;
    run_check_errors(
        &live_ml,
        ErrorCheckDriverMode::OracleOcamlc,
        &mock_ocamlc,
        &SandboxDirPath::new(real_tmp.join("sb_mock"))?,
        &StdFs,
        &OSProcessRunner,
    )?;
    if let Some(live_ocamlc) = discover_optional_host_bin("ocamlc.opt") {
        run_check_errors(
            &live_ml,
            ErrorCheckDriverMode::OracleOcamlc,
            &live_ocamlc,
            &SandboxDirPath::new(real_tmp.join("sb"))?,
            &StdFs,
            &OSProcessRunner,
        )?;
    }
    let _ = StdFs.remove_dir_all(&real_tmp);
    Ok(())
}

/// Writes a cross-platform mock `ocamlc` script (`mock_ocamlc.cmd` on Windows, `mock_ocamlc.sh` on Unix).
///
/// # Arguments
/// * `dir` - Temporary directory where the mock compiler script is written.
///
/// # Returns
/// Executable [`PathBuf`] to the mock `ocamlc` script.
///
/// # Errors
/// Returns [`OlangError::Io`] if writing or marking the script executable fails.
fn write_mock_ocamlc_script(dir: &Path) -> OlangResult<PathBuf> {
    if cfg!(windows) {
        let script = dir.join("mock_ocamlc.cmd");
        StdFs.write_bytes(
            &script,
            b"@echo Error: type mismatch 1>&2\r\n@exit /b 2\r\n",
        )?;
        StdFs.set_executable(&script)?;
        Ok(script)
    } else {
        let script = dir.join("mock_ocamlc.sh");
        StdFs.write_bytes(
            &script,
            b"#!/bin/sh\nprintf '%s\\n' 'Error: type mismatch' >&2\nexit 2\n",
        )?;
        StdFs.set_executable(&script)?;
        Ok(script)
    }
}

/// Searches `PATH` and standard Unix/Homebrew prefixes for an optional host executable.
///
/// # Arguments
/// * `bin_name` - Executable filename to probe (e.g. `"ocamlc.opt"`).
///
/// # Returns
/// `Some(path)` if `bin_name` exists on the host, or `None` when absent (such as clean-room CI).
fn discover_optional_host_bin(bin_name: &str) -> Option<PathBuf> {
    if std::env::var_os("OLANG_SKIP_LIVE_OCAML").is_some() {
        return None;
    }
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
}

/// Covers `run_check_errors` in `OlangFc1` mode across stub, matching, and mismatching diagnostics.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn check_errors_olang_fc1_mode_covers_all_branches() -> OlangResult<()> {
    let sb = SandboxDirPath::new("/sb")?;
    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();

    vfs.write_bytes(Path::new("/c.ml"), b"let x = 1")?;
    vfs.write_bytes(Path::new("/w.ml"), b"(* WARNING: unused *)")?;
    vfs.write_bytes(Path::new("/e.ml"), b"(* ERROR: type mismatch *)")?;
    vfs.write_bytes(
        Path::new("/e2.ml"),
        br"(* ERROR@+1: type mismatch *)
let x = 1",
    )?;

    for (line_sample, sev, expected_num) in [
        ("e.ml:1:1: warning: msg", "error:", None),
        ("fatal error: boom", "error:", None),
        ("nocolon: error: boom", "error:", None),
        ("e.ml:14:badcol: error: boom", "error:", None),
        ("noline:9: error: boom", "error:", None),
        (":14:9: error: boom", "error:", None),
        (r"C:\dir\e.ml:badline:9: error: boom", "error:", None),
        (
            "/a/b/test.ml:14:9: error: type mismatch",
            "error:",
            Some(14),
        ),
        (
            r"C:\Users\runner\work\test.ml:14:9: error: type mismatch",
            "error:",
            Some(14),
        ),
        (
            r"\\?\D:\work\dir\test.ml:14:9: warning: unused",
            "warning:",
            Some(14),
        ),
    ] {
        check(
            extract_diagnostic_line_number(line_sample, sev) == expected_num,
            &format!("extract_diagnostic_line_number({line_sample:?}, {sev:?})"),
        )?;
    }

    for (path_s, code, stderr_s, should_pass) in [
        (
            "/e.ml",
            1,
            "frontend phase 'syntax-only' is not yet implemented",
            false,
        ),
        ("/e.ml", 1, "e.ml:1:1: warning: type mismatch", false),
        ("/e.ml", 1, "e.ml:99:1: error: type mismatch", false),
        ("/e.ml", 1, "e.ml:1:1: error: wrong msg", false),
        ("/c.ml", 1, "unexpected internal failure", false),
        ("/w.ml", 0, "w.ml:1:1: warning: unused", true),
        (
            "/w.ml",
            0,
            r"\\?\D:\work\sb\w.ml:1:1: warning: unused",
            true,
        ),
        ("/e2.ml", 1, "e2.ml:2:5: error: type mismatch", true),
        (
            "/e2.ml",
            1,
            r"C:\Users\runner\work\sb\e2.ml:2:5: error: type mismatch",
            true,
        ),
        (
            "/e2.ml",
            1,
            r"C:\Users\runner\work\sb\e2.ml:99:5: error: type mismatch",
            false,
        ),
    ] {
        runner.push_response(Ok(CommandOutput {
            exit_code: ProcessExitCode::new(code),
            raw_stdout: Vec::new(),
            raw_stderr: stderr_s.as_bytes().to_vec(),
            duration_ms: 1,
        }));
        let res = run_check_errors(
            Path::new(path_s),
            ErrorCheckDriverMode::OlangFc1,
            Path::new("olang-fc1"),
            &sb,
            &vfs,
            &runner,
        );
        check(
            res.is_ok() == should_pass,
            &format!("olang-fc1 matrix {path_s} / {stderr_s}: {res:?}"),
        )?;
    }
    Ok(())
}

/// Covers `check_symbols.rs` across directive parsing and runner outcomes.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn check_symbols_covers_all_branches() -> OlangResult<()> {
    let sym_src = r"(* note *)
(* DEF: x : int *)
(* REF: 3:5 -> 2:5 *)
let x = 1
";
    let syms = parse_symbol_expectations(Path::new("s.ml"), sym_src)?;
    check(syms.len() == 2, "parsed DEF and REF")?;
    let s0 = syms.first().cloned();
    let s1 = syms.get(1).cloned();
    check(
        s0 == clone_val(&s0) && s0 != s1 && !format!("{s0:?}").is_empty(),
        "SymbolExpectation eq/debug",
    )?;
    for bad in ["(* unclosed", "(* DEF:   *)", "(* DEF: : missing_key *)"] {
        check(
            parse_symbol_expectations(Path::new("s.ml"), bad).is_err(),
            "bad sym directive",
        )?;
    }

    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    check(
        run_check_symbols(Path::new("/missing.ml"), Path::new("fc1"), &vfs, &runner).is_err(),
        "sym missing file",
    )?;
    vfs.write_bytes(Path::new("/bad_sym.ml"), b"(* DEF:   *)")?;
    check(
        run_check_symbols(Path::new("/bad_sym.ml"), Path::new("fc1"), &vfs, &runner).is_err(),
        "sym parse err",
    )?;
    vfs.write_bytes(Path::new("/s.ml"), sym_src.as_bytes())?;
    check(
        run_check_symbols(Path::new("/s.ml"), Path::new("fc1"), &vfs, &runner).is_err(),
        "sym runner err",
    )?;

    let ok_dump = "x : int
3:5 -> 2:5
";
    let utf8_err = [0xFF_u8];
    for (code, out_b, err_b, ok) in [
        (1, b"".as_slice(), utf8_err.as_slice(), false),
        (1, b"".as_slice(), b"stub".as_slice(), false),
        (0, utf8_err.as_slice(), b"".as_slice(), false),
        (0, b"x : float".as_slice(), b"".as_slice(), false),
        (0, ok_dump.as_bytes(), b"".as_slice(), true),
    ] {
        runner.push_response(Ok(CommandOutput {
            exit_code: ProcessExitCode::new(code),
            raw_stdout: out_b.to_vec(),
            raw_stderr: err_b.to_vec(),
            duration_ms: 1,
        }));
        check(
            run_check_symbols(Path::new("/s.ml"), Path::new("fc1"), &vfs, &runner).is_ok() == ok,
            "run_check_symbols matrix",
        )?;
    }
    Ok(())
}

/// Covers `check_cmi.rs` and `lit_config.rs` across all success and error branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn check_cmi_and_lit_config_cover_all_branches() -> OlangResult<()> {
    let cmi_src = r"(* other *)
(* CMI-BEGIN
  val x : int
CMI-END *)
val x : int
";
    check(
        extract_expected_cmi(Path::new("m.mli"), cmi_src)? == "val x : int",
        "extract cmi",
    )?;
    for bad_cmi in [
        "(* unclosed",
        "val x : int",
        "(* CMI-BEGIN no end *)",
        "(* CMI-BEGIN   CMI-END *)",
    ] {
        check(
            extract_expected_cmi(Path::new("m.mli"), bad_cmi).is_err(),
            "bad cmi rejected",
        )?;
    }

    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    check(
        run_check_cmi(Path::new("/missing.mli"), Path::new("fc1"), &vfs, &runner).is_err(),
        "cmi missing file",
    )?;
    vfs.write_bytes(Path::new("/bad.mli"), b"val x : int")?;
    check(
        run_check_cmi(Path::new("/bad.mli"), Path::new("fc1"), &vfs, &runner).is_err(),
        "cmi missing block",
    )?;
    vfs.write_bytes(Path::new("/m.mli"), cmi_src.as_bytes())?;
    check(
        run_check_cmi(Path::new("/m.mli"), Path::new("fc1"), &vfs, &runner).is_err(),
        "cmi runner err",
    )?;

    let utf8_err = [0xFF_u8];
    for (code, out_b, err_b, ok) in [
        (1, b"".as_slice(), utf8_err.as_slice(), false),
        (1, b"".as_slice(), b"stub".as_slice(), false),
        (0, utf8_err.as_slice(), b"".as_slice(), false),
        (0, b"val x : float".as_slice(), b"".as_slice(), false),
        (0, b"  val x : int  ".as_slice(), b"".as_slice(), true),
    ] {
        runner.push_response(Ok(CommandOutput {
            exit_code: ProcessExitCode::new(code),
            raw_stdout: out_b.to_vec(),
            raw_stderr: err_b.to_vec(),
            duration_ms: 1,
        }));
        check(
            run_check_cmi(Path::new("/m.mli"), Path::new("fc1"), &vfs, &runner).is_ok() == ok,
            "run_check_cmi matrix",
        )?;
    }

    let paths = LitSitePaths {
        repo_root: PathBuf::from("/repo"),
        lit_exec_root: PathBuf::from("/repo/target/lit"),
        olang_bin: PathBuf::from("/bin/olang"),
        olang_fc1_bin: PathBuf::from("/bin/fc1"),
        olang_opt_bin: PathBuf::from("/bin/opt"),
        olang_test_bin: PathBuf::from("/bin/test"),
        filecheck_bin: PathBuf::from("/bin/FileCheck"),
    };
    let paths_other = LitSitePaths {
        repo_root: PathBuf::from("/other"),
        ..paths.clone()
    };
    check(
        paths == clone_val(&paths) && paths != paths_other && !format!("{paths:?}").is_empty(),
        "LitSitePaths eq/debug",
    )?;

    let cfg_fs = InMemoryFs::new();
    check(
        write_lit_site_cfg(Path::new("/repo/tests/lit.site.cfg.py"), &paths, &cfg_fs).is_err(),
        "missing binaries rejected",
    )?;
    for bin in [
        "/bin/olang",
        "/bin/fc1",
        "/bin/opt",
        "/bin/test",
        "/bin/FileCheck",
    ] {
        cfg_fs.write_bytes(Path::new(bin), b"bin")?;
    }
    write_lit_site_cfg(Path::new("/repo/tests/lit.site.cfg.py"), &paths, &cfg_fs)?;
    let site_txt = cfg_fs.read_to_string(Path::new("/repo/tests/lit.site.cfg.py"))?;
    check(
        site_txt.contains("config.filecheck_bin") && site_txt.contains("config.olang_bin"),
        "lit.site.cfg.py written",
    )?;
    Ok(())
}

/// Covers `discover_lit_wasm_tools` and `write_lit_site_cfg_with_env` across empty and populated layouts.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn lit_wasm_discovery_and_site_cfg_cover_all_branches() -> OlangResult<()> {
    check(
        LIT_PASSTHROUGH_ENV_KEYS.len() == 6 && LIT_WASM_RT_FEATURES.len() == 4,
        "LIT WASM constants",
    )?;
    let def_disc = LitWasmDiscovery::default();
    check(
        def_disc == clone_val(&def_disc) && !format!("{def_disc:?}").is_empty(),
        "LitWasmDiscovery default/clone/eq/debug",
    )?;

    let vfs = InMemoryFs::new();
    let empty_bin_paths = LitSitePaths {
        repo_root: PathBuf::from("/repo"),
        lit_exec_root: PathBuf::from("/repo/target/lit"),
        olang_bin: PathBuf::new(),
        olang_fc1_bin: PathBuf::from("olang-fc1"),
        olang_opt_bin: PathBuf::from("olang-opt"),
        olang_test_bin: PathBuf::from("olang-test"),
        filecheck_bin: PathBuf::from("FileCheck"),
    };
    let empty_env = std::collections::BTreeMap::new();
    let none_disc = discover_lit_wasm_tools(&empty_bin_paths, &empty_env, &vfs);
    check(
        none_disc.wasmtime_bin.is_none()
            && none_disc.wasm_opt_bin.is_none()
            && none_disc.node_bin.is_none()
            && none_disc.olang_frontend_wasm.is_none()
            && none_disc.olang_check_wasm.is_none()
            && none_disc.available_features.is_empty()
            && none_disc.forwarded_env.is_empty()
            && none_disc != def_disc,
        "empty discovery produces no WASM features",
    )?;

    let bare_paths = LitSitePaths {
        olang_bin: PathBuf::from("olang"),
        ..empty_bin_paths.clone()
    };
    let mut blank_env = std::collections::BTreeMap::new();
    blank_env.insert(String::from("wasmtime_home"), String::new());
    blank_env.insert(String::from("UNRELATED_KEY"), String::from("val"));
    let bare_disc = discover_lit_wasm_tools(&bare_paths, &blank_env, &vfs);
    check(
        bare_disc.available_features.is_empty() && bare_disc.forwarded_env.is_empty(),
        "blank env values ignored",
    )?;

    assert_lit_wasm_fallbacks_and_full_site_cfg(&empty_bin_paths)
}

/// Exercises fallback SDK/PATH/debug locations and full `write_lit_site_cfg_with_env` emission.
///
/// # Arguments
/// * `base_paths` - Template [`LitSitePaths`] fixture.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected discovery or config generation results.
fn assert_lit_wasm_fallbacks_and_full_site_cfg(base_paths: &LitSitePaths) -> OlangResult<()> {
    let sdk_fs = InMemoryFs::new();
    sdk_fs.write_bytes(Path::new("/home/dev/.wasmtime/bin/wasmtime.exe"), b"wt")?;
    sdk_fs.write_bytes(Path::new("/usr/bin/wasm-opt.exe"), b"wo")?;
    sdk_fs.write_bytes(Path::new("/usr/bin/node.exe"), b"nd")?;
    sdk_fs.create_dir_all(Path::new("/opt/wasi-sdk/share/wasi-sysroot"))?;
    sdk_fs.write_bytes(
        Path::new("/repo/share/olang/wasm/olang_frontend_wasm.wasm"),
        b"\0asm",
    )?;
    sdk_fs.write_bytes(
        Path::new("/repo/share/olang/wasm/olang-check.wasm"),
        b"\0asm",
    )?;
    let joined_path = std::env::join_paths([Path::new(""), Path::new("/usr/bin")])
        .map_err(|err| OlangError::CliUsage {
            tool: "lit_tools_coverage",
            message: err.to_string(),
        })?
        .to_string_lossy()
        .into_owned();
    let mut fallback_env = std::collections::BTreeMap::new();
    fallback_env.insert(String::from("HOME"), String::from("/home/dev"));
    fallback_env.insert(String::from("USERPROFILE"), String::from("/users/dev"));
    fallback_env.insert(String::from("PATH"), joined_path.clone());
    let sdk_disc = discover_lit_wasm_tools(base_paths, &fallback_env, &sdk_fs);
    check(
        sdk_disc.wasmtime_bin == Some(PathBuf::from("/home/dev/.wasmtime/bin/wasmtime.exe"))
            && sdk_disc.wasm_opt_bin == Some(PathBuf::from("/usr/bin/wasm-opt.exe"))
            && sdk_disc.node_bin == Some(PathBuf::from("/usr/bin/node.exe"))
            && sdk_disc.available_features.contains("wasi-sdk")
            && sdk_disc.available_features.contains("olang-frontend-wasm")
            && sdk_disc.available_features.contains("olang-check-wasm"),
        "fallback HOME/PATH/SDK discovery",
    )?;

    assert_full_lit_site_cfg_generation(&joined_path)
}

/// Verifies full 10-feature `write_lit_site_cfg_with_env` emission and `tests/lit.cfg.py` invariants.
///
/// # Arguments
/// * `joined_path` - Platform-joined `PATH` string containing `/usr/bin`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected config contents.
fn assert_full_lit_site_cfg_generation(joined_path: &str) -> OlangResult<()> {
    let full_fs = InMemoryFs::new();
    let paths = LitSitePaths {
        repo_root: PathBuf::from("/repo"),
        lit_exec_root: PathBuf::from("/custom_target/lit"),
        olang_bin: PathBuf::from("/sdk/bin/olang"),
        olang_fc1_bin: PathBuf::from("/sdk/bin/olang-fc1"),
        olang_opt_bin: PathBuf::from("/sdk/bin/olang-opt"),
        olang_test_bin: PathBuf::from("/sdk/bin/olang-test"),
        filecheck_bin: PathBuf::from("/llvm/bin/FileCheck"),
    };
    for req in [
        "/sdk/bin/olang",
        "/sdk/bin/olang-fc1",
        "/sdk/bin/olang-opt",
        "/sdk/bin/olang-test",
        "/llvm/bin/FileCheck",
        "/wt/bin/wasmtime",
        "/binaryen/bin/wasm-opt",
        "/usr/bin/node",
        "/repo/lib/wasm32-wasip1/libolang_rt.a",
        "/sdk/bin/lib/wasm32-wasip1-threads/libolang_rt.a",
        "/sdk/lib/wasm32-wasip2/libolang_rt.a",
        "/custom_target/wasm32-unknown-unknown/debug/libolang_rt.a",
        "/custom_target/wasm32-unknown-unknown/release/olang_frontend_wasm.wasm",
        "/custom_target/wasm32-wasip1/debug/olang-check.wasm",
    ] {
        full_fs.write_bytes(Path::new(req), b"bin")?;
    }
    full_fs.create_dir_all(Path::new("/wasi-sdk/share/wasi-sysroot"))?;
    let mut env = std::collections::BTreeMap::new();
    env.insert(String::from("WASMTIME_HOME"), String::from("/wt"));
    env.insert(String::from("BINARYEN_ROOT"), String::from("/binaryen"));
    env.insert(String::from("WASI_SDK_PATH"), String::from("/wasi-sdk"));
    env.insert(
        String::from("WASI_SYSROOT"),
        String::from("/missing-sysroot"),
    );
    env.insert(
        String::from("OLANG_WASM_LD"),
        String::from("/llvm/bin/wasm-ld"),
    );
    env.insert(
        String::from("CARGO_TARGET_DIR"),
        String::from("/custom_target"),
    );
    env.insert(String::from("PATH"), joined_path.to_owned());

    let dest = Path::new("/repo/tests/lit.site.cfg.py");
    write_lit_site_cfg_with_env(dest, &paths, &env, &full_fs)?;
    let rendered = full_fs.read_to_string(dest)?;
    for expected in [
        "wasmtime",
        "wasm-opt",
        "wasi-sdk",
        "node",
        "wasm-rt-wasip1",
        "wasm-rt-wasip1-threads",
        "wasm-rt-wasip2",
        "wasm-rt-unknown",
        "olang-frontend-wasm",
        "olang-check-wasm",
        "config.wasmtime_bin",
        "config.wasm_opt_bin",
        "config.node_bin",
        "config.olang_frontend_wasm",
        "config.olang_frontend_mjs",
        "config.olang_check_wasm",
        r#"config.environment["CARGO_TARGET_DIR"]"#,
    ] {
        check(
            rendered.contains(expected),
            &format!("missing '{expected}'"),
        )?;
    }

    assert_repo_lit_cfg_py_doc_and_substitutions()
}

/// Audits the repository `tests/lit.cfg.py` for docstrings, `.wat` suffix, env keys, and substitution order.
///
/// # Errors
/// Returns an [`OlangError`] if `tests/lit.cfg.py` violates doc or substitution invariants.
fn assert_repo_lit_cfg_py_doc_and_substitutions() -> OlangResult<()> {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| OlangError::CliUsage {
            tool: "lit_tools_coverage",
            message: String::from("missing workspace root"),
        })?;
    let lit_cfg_path = repo_root.join("tests").join("lit.cfg.py");
    let py_src = StdFs.read_to_string(&lit_cfg_path)?;
    let lines: Vec<&str> = py_src.lines().collect();
    for (idx, &raw) in lines.iter().enumerate() {
        let trimmed = raw.trim();
        if trimmed.starts_with("def ") || trimmed.starts_with("class ") {
            let has_doc = lines
                .get(idx.saturating_add(1))
                .is_some_and(|next| next.trim().starts_with(r#""""#));
            check(
                has_doc,
                &format!("Python docstring required after '{trimmed}'"),
            )?;
        }
    }
    let idx_fe = py_src.find("%olang_frontend_wasm").unwrap_or(usize::MAX);
    let idx_mjs = py_src.find("%olang_frontend_mjs").unwrap_or(usize::MAX);
    let idx_chk = py_src.find("%olang_check_wasm").unwrap_or(usize::MAX);
    let idx_olang = py_src.find(r#"("%olang","#).unwrap_or(0);
    check(
        py_src.contains(r#"".wat""#)
            && py_src.contains("%wasmtime")
            && py_src.contains("%wasm_opt")
            && py_src.contains("%node")
            && idx_fe < idx_olang
            && idx_mjs < idx_olang
            && idx_chk < idx_olang,
        "tests/lit.cfg.py suffixes and prefix-safe substitution order",
    )
}
