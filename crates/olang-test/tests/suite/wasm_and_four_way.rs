// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `WebAssembly` oracle, benchmark, and 4-way differential fuzzing tests.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use olang_error::OlangResult;
use olang_ports::{
    fs::{FsPort, InMemoryFs},
    http::StubArchiveFetcher,
    process::RecordedProcessRunner,
};
use olang_test::{
    OracleWasmTargetSpec, ToolDiscoveryEnv, append_wasmtime_search_dirs,
    benchmark::{
        BENCHMARK_TABLE_END, BENCHMARK_TABLE_START, BenchmarkSuiteMode, WASM_BENCHMARK_TABLE_END,
        WASM_BENCHMARK_TABLE_START, render_benchmark_table_for_mode,
        upsert_benchmark_table_for_mode, wasm_benchmark_triple_for_stem,
    },
    cli::{FuzzEngineScope, OlangTestCommand},
    execute_olang_test,
};
use olang_types::{
    compiler::TargetTriple,
    modes::{ConcurrencyOutputPolicy, DeterministicSeed, OracleRunMode},
    paths::{OcamlSourcePath, SandboxDirPath},
};

use crate::common::{args, clone_val, from_bool_check as check, push_ok, sample_bench_args};

/// Exercises `WebAssembly` CLI flags for `oracle`, `diff-oracle`, `fuzz-gen`, and `benchmark --wasm`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected parser results.
#[test]
fn wasm_cli_flags_and_discovery_helpers_cover_all_branches() -> OlangResult<()> {
    let root = Path::new("/repo");
    for ok_args in [
        &[
            "oracle",
            "--mode",
            "compare",
            "--target",
            "wasm32-wasip1",
            "--wasmtime-bin",
            "/wt",
            "--wasi-sysroot",
            "/sr",
            "a.ml",
        ][..],
        &[
            "diff-oracle",
            "--target=wasm32-wasip1-threads",
            "--wasmtime-bin=/wt2",
            "--wasi-sysroot=/sr2",
            "a.ml",
        ],
        &[
            "fuzz-gen",
            "--seed",
            "1",
            "--count",
            "2",
            "--out-dir",
            "/o",
            "--target",
            "wasm32-wasip1",
            "--wasmtime-bin",
            "/wt",
            "--wasi-sysroot",
            "/sr",
        ],
        &[
            "fuzz-gen",
            "--seed",
            "1",
            "--count",
            "2",
            "--out-dir",
            "/o",
            "--target=wasm32-wasip1-threads",
            "--wasmtime-bin=/wt2",
            "--wasi-sysroot=/sr2",
        ],
        &["benchmark", "--wasm", "--wasmtime-bin", "/wt"],
    ] {
        let _ = OlangTestCommand::parse(&args(ok_args), root)?;
    }

    for bad_args in [
        &["oracle", "--target"][..],
        &["oracle", "--target", "bad", "a.ml"],
        &["oracle", "--target=bad", "a.ml"],
        &["oracle", "--wasmtime-bin"],
        &["oracle", "--wasi-sysroot"],
        &["fuzz-gen", "--target"],
        &["fuzz-gen", "--target", "bad"],
        &["fuzz-gen", "--target=bad"],
        &["fuzz-gen", "--wasmtime-bin"],
        &["fuzz-gen", "--wasi-sysroot"],
        &["benchmark", "--wasmtime-bin"],
    ] {
        check(
            OlangTestCommand::parse(&args(bad_args), root).is_err(),
            "invalid wasm CLI rejected",
        )?;
    }

    let mut dirs = Vec::new();
    append_wasmtime_search_dirs(&mut dirs, None, None, None);
    append_wasmtime_search_dirs(
        &mut dirs,
        Some(OsStr::new("")),
        Some(OsStr::new("")),
        Some(OsStr::new("")),
    );
    check(dirs.is_empty(), "empty env vars skipped")?;
    append_wasmtime_search_dirs(
        &mut dirs,
        Some(OsStr::new("/opt/wt")),
        Some(OsStr::new("/Users/u")),
        Some(OsStr::new("C:/Users/u")),
    );
    check(dirs.len() == 3, "non-empty wasmtime search dirs appended")
}

/// Exercises `OracleWasmTargetSpec`, `configure_oracle_wasm_target`, and WASM `DiffOracle`/`FuzzGen` execution.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected execution results.
#[test]
fn wasm_oracle_and_fuzz_execution_cover_all_branches() -> OlangResult<()> {
    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let host_triple = TargetTriple::new("aarch64-apple-darwin")?;
    let spec_def = OracleWasmTargetSpec::default();
    let spec_wasm = OracleWasmTargetSpec {
        target_triple: Some(&wasip1),
        wasmtime_bin: Some(Path::new("/bin/wasmtime")),
        wasi_sysroot: Some(Path::new("/wasi-sysroot")),
    };
    check(
        spec_def == clone_val(&spec_def)
            && spec_def != spec_wasm
            && !format!("{spec_wasm:?}").is_empty(),
        "OracleWasmTargetSpec traits",
    )?;

    let vfs = InMemoryFs::new();
    for p in ["/bin/ocamlc.opt", "/bin/ocamlopt.opt", "/bin/olang"] {
        vfs.write_bytes(Path::new(p), b"BIN")?;
    }
    vfs.write_bytes(Path::new("/t.ml"), b"let () = print_endline \"ok\"\n")?;
    let env = ToolDiscoveryEnv {
        scratch_root: SandboxDirPath::new("/sb")?,
        current_exe: PathBuf::from("/bin/olang-test"),
        search_dirs: vec![PathBuf::from("/bin")],
    };
    let runner = RecordedProcessRunner::new();
    let http = StubArchiveFetcher::new();

    // Explicit olang_bin + host non-WASM triple keeps HostNative mode
    push_ok(&runner, b"5.5.2\n");
    push_ok(&runner, b"5.5.2\n");
    let base_tc =
        env.resolve_oracle_toolchain("t", Some(PathBuf::from("/bin/olang")), &vfs, &runner)?;
    let host_tc = env.configure_oracle_wasm_target(
        "t",
        base_tc,
        OracleWasmTargetSpec {
            target_triple: Some(&host_triple),
            wasmtime_bin: None,
            wasi_sysroot: None,
        },
        &vfs,
    )?;
    check(!host_tc.target_mode.is_wasm(), "non-wasm triple stays host")?;

    exercise_wasm_oracle_and_fuzz_commands(&env, &vfs, &runner, &http, &wasip1)
}

/// Exercises missing-`wasmtime` errors and green WASM runs for `DiffOracle` and `FuzzGen`.
///
/// # Arguments
/// * `env` - Shared [`ToolDiscoveryEnv`].
/// * `vfs` - [`InMemoryFs`] fixture containing OCaml and `olang` binaries.
/// * `runner` - [`RecordedProcessRunner`] fixture.
/// * `http` - [`StubArchiveFetcher`] fixture.
/// * `wasip1` - `wasm32-wasip1` [`TargetTriple`].
///
/// # Errors
/// Returns an [`OlangError`] on unexpected execution results.
fn exercise_wasm_oracle_and_fuzz_commands(
    env: &ToolDiscoveryEnv,
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    http: &StubArchiveFetcher,
    wasip1: &TargetTriple,
) -> OlangResult<()> {
    let diff_wasm = OlangTestCommand::DiffOracle {
        mode: OracleRunMode::CompareOlangVsNative,
        policy: ConcurrencyOutputPolicy::DeterministicExact,
        source_path: OcamlSourcePath::new("/t.ml")?,
        olang_bin: None,
        target_triple: Some(wasip1.clone()),
        wasmtime_bin: None,
        wasi_sysroot: Some(PathBuf::from("/wasi-sysroot")),
    };
    let fuzz_wasm = OlangTestCommand::FuzzGen {
        seed: DeterministicSeed::new(7),
        count: 1,
        out_dir: SandboxDirPath::new("/wfuzz")?,
        mode: OracleRunMode::CompareOlangVsNative,
        scope: FuzzEngineScope::TwoWay,
        olang_bin: None,
        target_triple: Some(wasip1.clone()),
        wasmtime_bin: None,
        wasi_sysroot: None,
    };

    for cmd in [&diff_wasm, &fuzz_wasm] {
        push_ok(runner, b"5.5.2\n");
        push_ok(runner, b"5.5.2\n");
        check(
            execute_olang_test(cmd, env, vfs, runner, http).is_err(),
            "missing wasmtime fails wasm oracle/fuzz",
        )?;
    }

    vfs.write_bytes(Path::new("/bin/wasmtime"), b"WT")?;
    for cmd in [&diff_wasm, &fuzz_wasm] {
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
        check(
            execute_olang_test(cmd, env, vfs, runner, http).is_ok(),
            "wasm diff-oracle and fuzz-gen succeed with auto-discovered olang and wasmtime",
        )?;
    }
    Ok(())
}

/// Exercises `BenchmarkSuiteMode::WasmWasi` traits, table splicing, and full `Wasmtime` execution + faults.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected benchmark results.
#[test]
fn wasm_benchmark_suite_mode_covers_all_branches() -> OlangResult<()> {
    let host_m = BenchmarkSuiteMode::default();
    let wasm_m = BenchmarkSuiteMode::WasmWasi;
    check(
        host_m == BenchmarkSuiteMode::HostNative
            && host_m == clone_val(&host_m)
            && host_m != wasm_m
            && !format!("{wasm_m:?}").is_empty()
            && host_m.table_markers() == (BENCHMARK_TABLE_START, BENCHMARK_TABLE_END)
            && wasm_m.table_markers() == (WASM_BENCHMARK_TABLE_START, WASM_BENCHMARK_TABLE_END)
            && wasm_benchmark_triple_for_stem("bench_08_multicore_domains_atomics")
                == "wasm32-wasip1-threads"
            && wasm_benchmark_triple_for_stem("bench_domains_only") == "wasm32-wasip1-threads"
            && wasm_benchmark_triple_for_stem("bench_01_int63") == "wasm32-wasip1",
        "BenchmarkSuiteMode traits and stem triple selector",
    )?;

    let dual_md = format!(
        "# Native\n{BENCHMARK_TABLE_START}\nnative_keep\n{BENCHMARK_TABLE_END}\n# Wasm\n{WASM_BENCHMARK_TABLE_START}\nwasm_old\n{WASM_BENCHMARK_TABLE_END}\n"
    );
    let wasm_tbl = render_benchmark_table_for_mode(&[], "5.5.2", wasm_m);
    let spliced = upsert_benchmark_table_for_mode(&dual_md, &wasm_tbl, wasm_m)?;
    check(
        spliced.contains("native_keep")
            && !spliced.contains("wasm_old")
            && spliced.contains("`wasmtime` Run")
            && upsert_benchmark_table_for_mode("no wasm markers", "| x |", wasm_m).is_err()
            && upsert_benchmark_table_for_mode(WASM_BENCHMARK_TABLE_START, "| x |", wasm_m)
                .is_err(),
        "surgical WASM benchmark table replacement preserves native table",
    )?;

    exercise_wasm_benchmark_pipeline_and_faults(&dual_md)
}

/// Seeds a virtual filesystem and exercises `BenchmarkSuiteMode::WasmWasi` faults and multi-triple success.
///
/// # Arguments
/// * `dual_md` - Initial `BENCHMARKS.md` text containing both native and WASM table markers.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected benchmark results.
fn exercise_wasm_benchmark_pipeline_and_faults(dual_md: &str) -> OlangResult<()> {
    let env = ToolDiscoveryEnv {
        scratch_root: SandboxDirPath::new("/sb")?,
        current_exe: PathBuf::from("/bin/olang-test"),
        search_dirs: vec![PathBuf::from("/bin")],
    };
    let http = StubArchiveFetcher::new();
    let mut wasm_args = sample_bench_args()?;
    wasm_args.mode = BenchmarkSuiteMode::WasmWasi;
    wasm_args.suite_filter = None;
    let cmd = OlangTestCommand::Benchmark(wasm_args);

    let vfs = InMemoryFs::new();
    for bin in ["/bin/ocamlopt.opt", "/bin/olang", "/bin/hyperfine"] {
        vfs.write_bytes(Path::new(bin), b"BIN")?;
    }
    vfs.write_bytes(Path::new("/repo/BENCHMARKS.md"), dual_md.as_bytes())?;
    vfs.write_bytes(Path::new("/repo/suite/bench_01_int63.ml"), b"let () = ()\n")?;
    vfs.write_bytes(
        Path::new("/repo/suite/bench_08_multicore.ml"),
        b"let () = ()\n",
    )?;
    let runner = RecordedProcessRunner::new();
    check(
        execute_olang_test(&cmd, &env, &vfs, &runner, &http).is_err(),
        "missing wasmtime in --wasm mode fails",
    )?;

    vfs.write_bytes(Path::new("/bin/wasmtime"), b"WT")?;
    // Missing compiled olang_o2_bin.wasm fault
    for out in [b"5.5.2\n".as_slice(), b"", b"42\n", b""] {
        push_ok(&runner, out);
    }
    vfs.write_bytes(
        Path::new("/work/bench_01_int63_0000/ocamlopt_bin.exe"),
        &[0_u8; 1024],
    )?;
    check(
        execute_olang_test(&cmd, &env, &vfs, &runner, &http).is_err(),
        "missing olang_o2_bin.wasm fails",
    )?;

    exercise_wasm_benchmark_subprocess_faults_and_green(&cmd, &env, &vfs, &runner, &http)
}

/// Covers remaining WASM compile/run subprocess faults and full 2-workload (`wasip1` + `wasip1-threads`) pass.
///
/// # Arguments
/// * `cmd` - `Benchmark` command in `WasmWasi` mode.
/// * `env` - Shared [`ToolDiscoveryEnv`].
/// * `vfs` - Seeded [`InMemoryFs`].
/// * `runner` - [`RecordedProcessRunner`] fixture.
/// * `http` - [`StubArchiveFetcher`] fixture.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected benchmark results.
fn exercise_wasm_benchmark_subprocess_faults_and_green(
    cmd: &OlangTestCommand,
    env: &ToolDiscoveryEnv,
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    http: &StubArchiveFetcher,
) -> OlangResult<()> {
    let hf_json = br#"{"results":[{"median":0.010,"stddev":0.001,"memory_bytes":1048576},{"median":0.012,"stddev":0.001,"memory_bytes":2097152},{"median":0.011,"stddev":0.001,"memory_bytes":2097152}]}"#;
    for dir in ["/work/bench_01_int63_0000", "/work/bench_08_multicore_0000"] {
        for bin in ["ocamlopt_bin.exe", "olang_o2_bin.wasm", "olang_o3_bin.wasm"] {
            vfs.write_bytes(&Path::new(dir).join(bin), &[0_u8; 2048])?;
        }
        for jf in ["compile_all.json", "run_all.json"] {
            vfs.write_bytes(&Path::new(dir).join(jf), hf_json)?;
        }
    }

    // Queue exhaustion at o2 compile (3), o2 wasmtime run (4), o3 compile (5), o3 wasmtime run (6)
    for ok_count in [3_usize, 4, 5, 6] {
        push_ok(runner, b"5.5.2\n");
        for _ in 1..ok_count {
            push_ok(runner, b"42\n");
        }
        check(
            execute_olang_test(cmd, env, vfs, runner, http).is_err(),
            "wasm compile/run subprocess failure",
        )?;
    }

    // Full green 2-workload WASM run (`bench_01_int63` + `bench_08_multicore`)
    push_ok(runner, b"5.5.2\n");
    for _ in 0..2 {
        for out in [
            b"".as_slice(),
            b"42\n",
            b"",
            b"42\n",
            b"",
            b"42\n",
            b"",
            b"",
        ] {
            push_ok(runner, out);
        }
    }
    let summary = execute_olang_test(cmd, env, vfs, runner, http)?;
    let updated = vfs.read_to_string(Path::new("/repo/BENCHMARKS.md"))?;
    check(
        summary.contains("2 workloads vs ocamlopt 5.5.2")
            && updated.contains("native_keep")
            && updated.contains("`01_int63`")
            && updated.contains("`08_multicore`"),
        "full 2-workload wasm benchmark suite succeeds",
    )
}

/// Exercises `FuzzEngineScope::FourWay` (`--four-way`) CLI parsing and derived traits.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected CLI parse outcomes.
#[test]
fn four_way_fuzz_gen_cli_parsing_and_traits_cover_all_branches() -> OlangResult<()> {
    let root = Path::new("/repo");
    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let s2 = FuzzEngineScope::TwoWay;
    let s4 = FuzzEngineScope::FourWay {
        wasm_triple: wasip1,
    };
    check(
        s2 == clone_val(&s2) && s4 == clone_val(&s4) && s2 != s4 && !format!("{s4:?}").is_empty(),
        "FuzzEngineScope derived traits",
    )?;

    for bad_cli in [
        &[
            "fuzz-gen",
            "--four-way",
            "--seed",
            "1",
            "--count",
            "1",
            "--out-dir",
            "/o",
        ][..],
        &[
            "fuzz-gen",
            "--four-way",
            "--target",
            "x86_64-unknown-linux-gnu",
            "--seed",
            "1",
            "--count",
            "1",
            "--out-dir",
            "/o",
        ],
    ] {
        check(
            OlangTestCommand::parse(&args(bad_cli), root).is_err(),
            "--four-way rejects missing or non-wasm --target",
        )?;
    }
    Ok(())
}

/// Exercises `FuzzEngineScope::FourWay` toolchain resolution errors, zero-count rejection, and green 4-way execution.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected 4-way `fuzz-gen` outcomes.
#[test]
fn four_way_fuzz_gen_execution_covers_all_branches() -> OlangResult<()> {
    let root = Path::new("/repo");
    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let s4 = FuzzEngineScope::FourWay {
        wasm_triple: wasip1.clone(),
    };
    let parsed = OlangTestCommand::parse(
        &args(&[
            "fuzz-gen",
            "--four-way",
            "--target",
            "wasm32-wasip1",
            "--seed",
            "1",
            "--count",
            "1",
            "--out-dir",
            "/fuzz4",
            "--wasi-sysroot",
            "/sr",
        ]),
        root,
    )?;

    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    let http = StubArchiveFetcher::new();
    let env = ToolDiscoveryEnv {
        scratch_root: SandboxDirPath::new("/tmp")?,
        current_exe: PathBuf::from("/bin/olang-test"),
        search_dirs: vec![PathBuf::from("/bin")],
    };

    check(
        execute_olang_test(&parsed, &env, &vfs, &runner, &http).is_err(),
        "4-way missing ocaml toolchain fails",
    )?;
    vfs.write_bytes(Path::new("/bin/ocamlc.opt"), b"OC")?;
    vfs.write_bytes(Path::new("/bin/ocamlopt.opt"), b"OO")?;

    for (bin_to_add, msg) in [
        ("/bin/olang", "4-way missing olang fails"),
        ("/bin/wasmtime", "4-way missing wasmtime fails"),
        ("/bin/olang-bc", "4-way missing olang-bc fails"),
    ] {
        push_ok(&runner, b"5.5.2\n");
        push_ok(&runner, b"5.5.2\n");
        check(
            execute_olang_test(&parsed, &env, &vfs, &runner, &http).is_err(),
            msg,
        )?;
        vfs.write_bytes(Path::new(bin_to_add), b"BIN")?;
    }

    let zero_cmd = OlangTestCommand::FuzzGen {
        seed: DeterministicSeed::new(1),
        count: 0,
        out_dir: SandboxDirPath::new("/fuzz4")?,
        mode: OracleRunMode::CompareOlangVsNative,
        scope: s4,
        olang_bin: None,
        target_triple: Some(wasip1),
        wasmtime_bin: None,
        wasi_sysroot: None,
    };
    push_ok(&runner, b"5.5.2\n");
    push_ok(&runner, b"5.5.2\n");
    check(
        execute_olang_test(&zero_cmd, &env, &vfs, &runner, &http).is_err(),
        "4-way count == 0 fails",
    )?;

    push_ok(&runner, b"5.5.2\n");
    push_ok(&runner, b"5.5.2\n");
    for _ in 0..11 {
        push_ok(&runner, b"12\n");
    }
    let out = execute_olang_test(&parsed, &env, &vfs, &runner, &http)?;
    check(
        out.contains("fuzz-gen: 1/1 synthesized OCaml 5 programs verified"),
        "4-way fuzz-gen succeeds",
    )
}
