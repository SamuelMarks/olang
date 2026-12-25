// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `check-*` LIT runners, differential oracle, external corpus, `fuzz-gen`, and CLI binary tests.

use std::path::{Path, PathBuf};
use std::process::Command;

use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::{FsPort, InMemoryFs},
    http::{ArchiveUrl, StubArchiveFetcher},
    process::RecordedProcessRunner,
};
use olang_test::{
    ToolDiscoveryEnv,
    cli::{CorpusSubcommand, FuzzEngineScope, OlangTestCommand},
    execute_olang_test,
};
use olang_types::{
    modes::{ConcurrencyOutputPolicy, DeterministicSeed, ErrorCheckDriverMode, OracleRunMode},
    paths::{OcamlSourcePath, SandboxDirPath},
};
use sha2::{Digest, Sha256};

use crate::common::{clone_val, from_bool_check as check, push_ok};

/// Exercises `CheckErrors`, `CheckSymbols`, `CheckCmi`, `DiffOracle`, `Corpus`, `FuzzGen`, and CLI binary.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn execute_runners_corpus_fuzz_and_binary_cover_all_branches() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    let http = StubArchiveFetcher::new();
    let env = ToolDiscoveryEnv {
        scratch_root: SandboxDirPath::new("/sb")?,
        current_exe: PathBuf::from("/cargo/bin/olang-test"),
        search_dirs: vec![PathBuf::from("/search")],
    };
    vfs.write_bytes(
        Path::new("/t.ml"),
        b"(* DEF: x : val *)\n(* CMI-BEGIN val x : int CMI-END *)\nlet x = 1\n",
    )?;

    exercise_check_runners(&env, &vfs, &runner, &http)?;
    exercise_oracle_and_fuzz(&env, &vfs, &runner, &http)?;
    exercise_corpus_negative(&env, &vfs, &runner, &http)?;
    exercise_corpus_positive_and_binary(&env, &vfs, &runner, &http)
}

/// Covers `CheckErrors`, `CheckSymbols`, and `CheckCmi` execution and binary lookup errors.
///
/// # Arguments
/// * `env` - Shared [`ToolDiscoveryEnv`].
/// * `vfs` - [`InMemoryFs`] fixture.
/// * `runner` - [`RecordedProcessRunner`] fixture.
/// * `http` - [`StubArchiveFetcher`] fixture.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
fn exercise_check_runners(
    env: &ToolDiscoveryEnv,
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    http: &StubArchiveFetcher,
) -> OlangResult<()> {
    for missing_bin_cmd in [
        OlangTestCommand::CheckErrors {
            mode: ErrorCheckDriverMode::OracleOcamlc,
            source_path: PathBuf::from("/t.ml"),
            compiler_bin: None,
        },
        OlangTestCommand::CheckSymbols {
            source_path: PathBuf::from("/t.ml"),
            fc1_bin: None,
        },
        OlangTestCommand::CheckCmi {
            source_path: PathBuf::from("/t.ml"),
            fc1_bin: None,
        },
        OlangTestCommand::DiffOracle {
            mode: OracleRunMode::CalibrateBytecodeVsNative,
            policy: ConcurrencyOutputPolicy::DeterministicExact,
            source_path: OcamlSourcePath::new("/t.ml")?,
            olang_bin: None,
            target_triple: None,
            wasmtime_bin: None,
            wasi_sysroot: None,
        },
    ] {
        check(
            execute_olang_test(&missing_bin_cmd, env, vfs, runner, http).is_err(),
            "missing bin",
        )?;
    }

    vfs.write_bytes(Path::new("/cargo/bin/olang-fc1"), b"")?;
    vfs.write_bytes(Path::new("/search/ocamlc.opt"), b"")?;
    check(
        env.resolve_oracle_toolchain("t", None, vfs, runner)
            .is_err(),
        "missing ocamlopt",
    )?;
    vfs.write_bytes(Path::new("/search/ocamlopt.opt"), b"")?;
    push_ok(runner, b"4.14.0\n");
    push_ok(runner, b"4.14.0\n");
    check(
        env.resolve_oracle_toolchain("t", None, vfs, runner)
            .is_err(),
        "non-5.x rejected",
    )?;

    for missing_src in [
        OlangTestCommand::CheckErrors {
            mode: ErrorCheckDriverMode::OlangFc1,
            source_path: PathBuf::from("/missing.ml"),
            compiler_bin: None,
        },
        OlangTestCommand::CheckSymbols {
            source_path: PathBuf::from("/missing.ml"),
            fc1_bin: None,
        },
        OlangTestCommand::CheckCmi {
            source_path: PathBuf::from("/missing.ml"),
            fc1_bin: None,
        },
    ] {
        check(
            execute_olang_test(&missing_src, env, vfs, runner, http).is_err(),
            "missing source file",
        )?;
    }

    for out in [b"".as_slice(), b"", b"x : val\n", b"val x : int\n"] {
        push_ok(runner, out);
    }
    for ok_cmd in [
        OlangTestCommand::CheckErrors {
            mode: ErrorCheckDriverMode::OracleOcamlc,
            source_path: PathBuf::from("/t.ml"),
            compiler_bin: None,
        },
        OlangTestCommand::CheckErrors {
            mode: ErrorCheckDriverMode::OlangFc1,
            source_path: PathBuf::from("/t.ml"),
            compiler_bin: None,
        },
        OlangTestCommand::CheckSymbols {
            source_path: PathBuf::from("/t.ml"),
            fc1_bin: None,
        },
        OlangTestCommand::CheckCmi {
            source_path: PathBuf::from("/t.ml"),
            fc1_bin: None,
        },
    ] {
        check(
            execute_olang_test(&ok_cmd, env, vfs, runner, http).is_ok(),
            "check-* runner ok",
        )?;
    }
    Ok(())
}

/// Covers `DiffOracle` and `FuzzGen` execution paths across calibration, comparison, and errors.
///
/// # Arguments
/// * `env` - Shared [`ToolDiscoveryEnv`].
/// * `vfs` - [`InMemoryFs`] fixture.
/// * `runner` - [`RecordedProcessRunner`] fixture.
/// * `http` - [`StubArchiveFetcher`] fixture.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
fn exercise_oracle_and_fuzz(
    env: &ToolDiscoveryEnv,
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    http: &StubArchiveFetcher,
) -> OlangResult<()> {
    for _ in 0..2 {
        push_ok(runner, b"5.5.2\n");
    }
    let cmp_missing_bin = OlangTestCommand::DiffOracle {
        mode: OracleRunMode::CompareOlangVsNative,
        policy: ConcurrencyOutputPolicy::DeterministicExact,
        source_path: OcamlSourcePath::new("/t.ml")?,
        olang_bin: None,
        target_triple: None,
        wasmtime_bin: None,
        wasi_sysroot: None,
    };
    check(
        execute_olang_test(&cmp_missing_bin, env, vfs, runner, http).is_err(),
        "diff-oracle compare without olang_bin",
    )?;

    for out in [
        b"5.5.2\n".as_slice(),
        b"5.5.2\n",
        b"",
        b"ok\n",
        b"",
        b"ok\n",
    ] {
        push_ok(runner, out);
    }
    let cal_ok = OlangTestCommand::DiffOracle {
        mode: OracleRunMode::CalibrateBytecodeVsNative,
        policy: ConcurrencyOutputPolicy::DeterministicExact,
        source_path: OcamlSourcePath::new("/t.ml")?,
        olang_bin: None,
        target_triple: None,
        wasmtime_bin: None,
        wasi_sysroot: None,
    };
    check(
        execute_olang_test(&cal_ok, env, vfs, runner, http).is_ok(),
        "diff-oracle calibrate ok",
    )?;

    let fuzz_one = OlangTestCommand::FuzzGen {
        seed: DeterministicSeed::new(1),
        count: 1,
        out_dir: SandboxDirPath::new("/f")?,
        mode: OracleRunMode::CalibrateBytecodeVsNative,
        scope: FuzzEngineScope::TwoWay,
        olang_bin: None,
        target_triple: None,
        wasmtime_bin: None,
        wasi_sysroot: None,
    };
    check(
        execute_olang_test(&fuzz_one, env, vfs, runner, http).is_err(),
        "fuzz toolchain err",
    )?;

    for _ in 0..2 {
        push_ok(runner, b"5.5.2\n");
    }
    let fuzz_zero = OlangTestCommand::FuzzGen {
        seed: DeterministicSeed::new(1),
        count: 0,
        out_dir: SandboxDirPath::new("/f")?,
        mode: OracleRunMode::CalibrateBytecodeVsNative,
        scope: FuzzEngineScope::TwoWay,
        olang_bin: None,
        target_triple: None,
        wasmtime_bin: None,
        wasi_sysroot: None,
    };
    check(
        execute_olang_test(&fuzz_zero, env, vfs, runner, http).is_err(),
        "fuzz count 0 err",
    )?;

    for out in [b"5.5.2\n".as_slice(), b"5.5.2\n", b"", b"1\n", b"", b"1\n"] {
        push_ok(runner, out);
    }
    check(
        execute_olang_test(&fuzz_one, env, vfs, runner, http).is_ok(),
        "fuzz ok",
    )
}

/// Builds the two-suite corpus manifest TOML fixture and registers `/m.toml` after negative checks.
///
/// # Arguments
/// * `env` - Shared [`ToolDiscoveryEnv`].
/// * `vfs` - [`InMemoryFs`] fixture.
/// * `runner` - [`RecordedProcessRunner`] fixture.
/// * `http` - [`StubArchiveFetcher`] fixture.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
fn exercise_corpus_negative(
    env: &ToolDiscoveryEnv,
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    http: &StubArchiveFetcher,
) -> OlangResult<()> {
    let payload = b"tar_bytes";
    let sha_arr: [u8; 32] = Sha256::digest(payload).into();
    let hex = olang_types::provenance::Sha256Digest::from_bytes(sha_arr).to_hex_string();
    let rev = "0123456789abcdef0123456789abcdef01234567";
    let manifest_src = format!(
        "allowed_spdx = [\"MIT\"]\n[[suite]]\nname = \"s1\"\nrepo = \"https://github.com/org/s1\"\nrev = \"{rev}\"\nsha256 = \"{hex}\"\nexpected_spdx = \"MIT\"\ninclude_globs = [\"*.ml\"]\ntags = []\n[[suite]]\nname = \"s2\"\nrepo = \"https://github.com/org/s2\"\nrev = \"{rev}\"\nsha256 = \"{hex}\"\nexpected_spdx = \"MIT\"\ninclude_globs = [\"*.ml\"]\ntags = []\n"
    );

    vfs.write_bytes(Path::new("/bad.toml"), b"not = valid")?;
    for bad_path in ["/no.toml", "/bad.toml"] {
        for sub in [
            CorpusSubcommand::Fetch {
                manifest_path: PathBuf::from(bad_path),
                corpus_root: PathBuf::from("/c"),
                suite_filter: None,
            },
            CorpusSubcommand::Verify {
                manifest_path: PathBuf::from(bad_path),
                corpus_root: PathBuf::from("/c"),
                suite_filter: None,
            },
        ] {
            check(
                execute_olang_test(&OlangTestCommand::Corpus(sub), env, vfs, runner, http).is_err(),
                "missing or malformed manifest rejected",
            )?;
        }
    }

    vfs.write_bytes(Path::new("/m.toml"), manifest_src.as_bytes())?;
    for bad_filter in [Some(String::from("none")), Some(String::from("s2"))] {
        let cmd = OlangTestCommand::Corpus(CorpusSubcommand::Fetch {
            manifest_path: PathBuf::from("/m.toml"),
            corpus_root: PathBuf::from("/c"),
            suite_filter: bad_filter,
        });
        check(
            execute_olang_test(&cmd, env, vfs, runner, http).is_err(),
            "filter miss or http miss",
        )?;
    }

    let s2_url = ArchiveUrl::parse(&format!("https://github.com/org/s2/archive/{rev}.tar.gz"))?;
    let fetch_s2 = OlangTestCommand::Corpus(CorpusSubcommand::Fetch {
        manifest_path: PathBuf::from("/m.toml"),
        corpus_root: PathBuf::from("/c"),
        suite_filter: Some(String::from("s2")),
    });
    http.register_archive(clone_val(&s2_url), b"wrong".to_vec());
    check(
        execute_olang_test(&fetch_s2, env, vfs, runner, http).is_err(),
        "fetch sha mismatch",
    )?;
    http.register_archive(s2_url, payload.to_vec());
    check(
        execute_olang_test(&fetch_s2, env, vfs, runner, http).is_err(),
        "fetch extract fail",
    )?;

    let stage_fail_fs = InMemoryFs::new();
    stage_fail_fs.write_bytes(Path::new("/m.toml"), manifest_src.as_bytes())?;
    stage_fail_fs.write_bytes(
        Path::new("/c/s2/upstream/LICENSE"),
        b"Permission is hereby granted, free of charge",
    )?;
    stage_fail_fs.inject_io_failure("/c/s2/PROVENANCE.txt");
    push_ok(runner, b"");
    check(
        execute_olang_test(&fetch_s2, env, &stage_fail_fs, runner, http).is_err(),
        "stage_lit_suite fail",
    )
}

/// Covers positive `corpus` (`fetch`, `verify`, `clean`) flows and spawns the `olang-test` binary.
///
/// # Arguments
/// * `env` - Shared [`ToolDiscoveryEnv`].
/// * `vfs` - [`InMemoryFs`] fixture containing `/m.toml` and `s2` archive.
/// * `runner` - [`RecordedProcessRunner`] fixture.
/// * `http` - [`StubArchiveFetcher`] fixture.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
fn exercise_corpus_positive_and_binary(
    env: &ToolDiscoveryEnv,
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    http: &StubArchiveFetcher,
) -> OlangResult<()> {
    let rev = "0123456789abcdef0123456789abcdef01234567";
    let s1_url = ArchiveUrl::parse(&format!("https://github.com/org/s1/archive/{rev}.tar.gz"))?;
    http.register_archive(s1_url, b"tar_bytes".to_vec());
    for lic in ["/c/s1/upstream/LICENSE", "/c/s2/upstream/LICENSE"] {
        vfs.write_bytes(
            Path::new(lic),
            b"Permission is hereby granted, free of charge",
        )?;
    }
    push_ok(runner, b"");
    push_ok(runner, b"");
    let fetch_all = OlangTestCommand::Corpus(CorpusSubcommand::Fetch {
        manifest_path: PathBuf::from("/m.toml"),
        corpus_root: PathBuf::from("/c"),
        suite_filter: None,
    });
    let fetch_s2 = OlangTestCommand::Corpus(CorpusSubcommand::Fetch {
        manifest_path: PathBuf::from("/m.toml"),
        corpus_root: PathBuf::from("/c"),
        suite_filter: Some(String::from("s2")),
    });
    check(
        execute_olang_test(&fetch_all, env, vfs, runner, http).is_ok()
            && execute_olang_test(&fetch_s2, env, vfs, runner, http).is_err(),
        "fetch all ok + s2 without tar response fails",
    )?;
    push_ok(runner, b"");
    check(
        execute_olang_test(&fetch_s2, env, vfs, runner, http).is_ok(),
        "fetch s2 ok",
    )?;

    let ver_s2 = OlangTestCommand::Corpus(CorpusSubcommand::Verify {
        manifest_path: PathBuf::from("/m.toml"),
        corpus_root: PathBuf::from("/c"),
        suite_filter: Some(String::from("s2")),
    });
    let ver_none = OlangTestCommand::Corpus(CorpusSubcommand::Verify {
        manifest_path: PathBuf::from("/m.toml"),
        corpus_root: PathBuf::from("/c"),
        suite_filter: Some(String::from("none")),
    });
    let clean_absent = OlangTestCommand::Corpus(CorpusSubcommand::Clean {
        corpus_root: PathBuf::from("/absent"),
    });
    let clean_c = OlangTestCommand::Corpus(CorpusSubcommand::Clean {
        corpus_root: PathBuf::from("/c"),
    });
    let clean_fail_fs = InMemoryFs::new();
    clean_fail_fs.create_dir_all(Path::new("/c"))?;
    clean_fail_fs.inject_io_failure("/c");
    check(
        execute_olang_test(&ver_s2, env, vfs, runner, http).is_ok()
            && execute_olang_test(&ver_none, env, vfs, runner, http).is_err()
            && execute_olang_test(&clean_absent, env, vfs, runner, http).is_ok()
            && execute_olang_test(&clean_c, env, &clean_fail_fs, runner, http).is_err()
            && execute_olang_test(&clean_c, env, vfs, runner, http).is_ok(),
        "verify and clean cases",
    )?;

    let bin = env!("CARGO_BIN_EXE_olang-test");
    let ok_path = Command::new(bin)
        .arg("--version")
        .output()
        .map_err(|e| OlangError::io(bin, e))?;
    let dll_only_path = std::env::var_os("MLIR_SYS_230_PREFIX")
        .map_or_default(|prefix| PathBuf::from(prefix).join("bin"));
    let ok_minimal_path = Command::new(bin)
        .arg("--version")
        .env("PATH", dll_only_path)
        .output()
        .map_err(|e| OlangError::io(bin, e))?;
    let bad_run = Command::new(bin)
        .arg("bad")
        .output()
        .map_err(|e| OlangError::io(bin, e))?;
    check(
        ok_path.status.success() && ok_minimal_path.status.success() && !bad_run.status.success(),
        "olang-test main binary",
    )
}
