// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration tests achieving 100% function, line, region, and branch coverage for `olang-fuzz-gen`.

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_fuzz_gen::{
    DeterministicRng, FuzzConstructKind, SynthContext, SynthProgram, SynthStep,
    normalize_batch_toolchain, normalize_target_mode, run_fuzz_batch, shrink_failing_program,
};
use olang_oracle::{OracleTargetMode, OracleToolchain, run_diff_oracle};
use olang_ports::{
    fs::{FsPort, InMemoryFs, StdFs},
    process::{CommandOutput, OSProcessRunner, RecordedProcessRunner},
};
use olang_types::{
    compiler::TargetTriple,
    modes::{ConcurrencyOutputPolicy, DeterministicSeed, OracleRunMode, ProcessExitCode},
    paths::SandboxDirPath,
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
            tool: "fuzz_gen_coverage",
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

/// Builds a canonical 12-variant [`SynthStep`] vector covering every [`FuzzConstructKind`].
///
/// # Returns
/// Vector containing one instance of each of the 12 [`SynthStep`] variants.
fn build_all_twelve_steps() -> Vec<SynthStep> {
    vec![
        SynthStep::AdtPatternMatch { a: 10, b: 3 },
        SynthStep::ClosureAndFunctor {
            capture: -4,
            functor_seed: 9,
        },
        SynthStep::DeepEffectHandler {
            performed: 7,
            multiplier: 2,
        },
        SynthStep::ShallowEffectHandler { base: 11 },
        SynthStep::AtomicSequence {
            initial: 5,
            delta: 4,
        },
        SynthStep::EffectMatchSyntax {
            performed: 13,
            offset: -3,
        },
        SynthStep::LabeledTupleIarrayAtomicLoc {
            x: 8,
            y: 15,
            delta: 6,
        },
        SynthStep::PolyParamAndModularExplicit {
            poly_arg: 21,
            module_seed: 12,
        },
        SynthStep::StackEscapeTupleOptionLoop {
            base: 6,
            stride: -2,
            iters: 4,
        },
        SynthStep::StaticFloatArrayReductionLoop {
            seed_val: 5,
            delta: 3,
            len: 6,
        },
        SynthStep::MultiArmEffectFusion {
            first_arg: 9,
            second_delta: 4,
            gain: 2,
        },
        SynthStep::MutableInlineRecordLoop {
            head_init: 7,
            tail_init: 11,
            step_delta: 3,
            rounds: 4,
        },
    ]
}

/// Exercises [`DeterministicRng`], [`FuzzConstructKind`], [`SynthContext`], [`SynthStep`], [`SynthProgram`], and `render_ocaml_source`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn synthesizer_rng_and_rendering_cover_all_variants_and_traits() -> OlangResult<()> {
    let mut rng_a = DeterministicRng::new(DeterministicSeed::new(42));
    let mut rng_b = clone_val(&rng_a);
    let rng_c = DeterministicRng::new(DeterministicSeed::new(99));
    check(
        rng_a == rng_b && rng_a != rng_c && !format!("{rng_a:?}").is_empty(),
        "DeterministicRng traits",
    )?;

    let bound = NonZeroUsize::MIN.saturating_add(6);
    let idx_a = rng_a.next_index(bound);
    let idx_b = rng_b.next_index(bound);
    check(idx_a == idx_b && idx_a < 7, "next_index deterministic")?;
    let small = rng_a.next_small_i32();
    check((-50..=50).contains(&small), "next_small_i32 bounds")?;
    let cnt = rng_a.next_bounded_u8(2, 6);
    let degenerate_cnt = rng_a.next_bounded_u8(5, 3);
    check(
        (2..=6).contains(&cnt) && degenerate_cnt == 5,
        "next_bounded_u8 bounds and inverted min/max clamp",
    )?;

    for (slot, expected_kind) in FuzzConstructKind::ALL.iter().copied().enumerate() {
        let mapped = FuzzConstructKind::from_slot(slot);
        let cloned = clone_val(&mapped);
        let sampled_step = SynthStep::sample_for_kind(mapped, &mut rng_a);
        check(
            mapped == expected_kind
                && mapped == cloned
                && sampled_step.construct_kind() == expected_kind
                && !format!("{mapped:?}").is_empty(),
            "FuzzConstructKind slot/sample/traits",
        )?;
    }
    check(
        FuzzConstructKind::from_slot(99) == FuzzConstructKind::MutableInlineRecordLoop
            && FuzzConstructKind::AdtPatternMatch != FuzzConstructKind::MutableInlineRecordLoop,
        "FuzzConstructKind overflow slot and ne",
    )?;

    let ctx_default = SynthContext::default();
    let ctx_clone = clone_val(&ctx_default);
    check(
        ctx_default == ctx_clone && !format!("{ctx_default:?}").is_empty(),
        "SynthContext default/clone/eq/debug",
    )?;

    let all_steps = build_all_twelve_steps();
    for (idx, step) in all_steps.iter().enumerate() {
        check(
            step == &clone_val(step)
                && step.construct_kind() == FuzzConstructKind::from_slot(idx)
                && !format!("{step:?}").is_empty(),
            "SynthStep traits and construct_kind",
        )?;
    }
    check(all_steps.first() != all_steps.last(), "SynthStep ne")?;

    check(
        SynthProgram::generate(DeterministicSeed::new(1), 0).is_err(),
        "step_count 0 rejected",
    )?;

    let generated = SynthProgram::generate(DeterministicSeed::new(12345), 256)?;
    let generated_clone = clone_val(&generated);
    let manual = SynthProgram {
        seed: DeterministicSeed::new(7),
        context: ctx_default,
        steps: all_steps,
    };
    check(
        generated == generated_clone && generated != manual && !format!("{generated:?}").is_empty(),
        "SynthProgram traits",
    )?;

    for required_kind in FuzzConstructKind::ALL {
        check(
            generated
                .steps
                .iter()
                .any(|s| s.construct_kind() == required_kind),
            "256-step seeded synthesis covers every FuzzConstructKind variant",
        )?;
    }

    assert_rendered_ocaml_invariants(&manual.render_ocaml_source())?;
    assert_rendered_ocaml_invariants(&generated.render_ocaml_source())
}

/// Verifies that a rendered OCaml `.ml` program contains SPDX, `(** ... *)` doc comments, and all 12 construct families.
///
/// # Arguments
/// * `rendered` - Rendered OCaml source string produced by [`SynthProgram::render_ocaml_source`].
///
/// # Errors
/// Returns an [`OlangError`] if any required header or construct marker is absent.
fn assert_rendered_ocaml_invariants(rendered: &str) -> OlangResult<()> {
    let required_markers = [
        "SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception",
        "(** Deterministic clean-room synthesized OCaml 5",
        "Cons of { mutable v : int; next : t }",
        "Effect.Deep.match_with",
        "Effect.Shallow.fiber",
        "Atomic.fetch_and_add",
        "Bump",
        "effect (StepMatch",
        "(~x, ~y)",
        ": int iarray",
        "[%atomic.loc",
        "(f : 'a. 'a -> 'a)",
        "(module M : SEED)",
        "esc_tup_",
        "local_opt_",
        ": float array = Array.make",
        "effect (StepFuseRead",
        "effect (StepFuseAcc",
        "cell.v <- cell.v +",
    ];
    for marker in required_markers {
        check(
            rendered.contains(marker),
            "rendered OCaml source contains SPDX, doc comments, and all 12 construct families",
        )?;
    }
    Ok(())
}

/// Exercises [`shrink_failing_program`] across single-step, partial-shrink, and full-shrink paths.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn shrink_failing_program_covers_all_loop_and_predicate_branches() -> OlangResult<()> {
    let single = SynthProgram::generate(DeterministicSeed::new(10), 1)?;
    let shrunk_single = shrink_failing_program(&single, &mut |_cand| true);
    check(shrunk_single.steps.len() == 1, "single-step base case")?;

    let multi = SynthProgram {
        seed: DeterministicSeed::new(20),
        context: SynthContext::default(),
        steps: vec![
            SynthStep::ShallowEffectHandler { base: 1 },
            SynthStep::StackEscapeTupleOptionLoop {
                base: 2,
                stride: 3,
                iters: 2,
            },
            SynthStep::MultiArmEffectFusion {
                first_arg: 4,
                second_delta: 5,
                gain: 1,
            },
            SynthStep::StaticFloatArrayReductionLoop {
                seed_val: 3,
                delta: 2,
                len: 4,
            },
            SynthStep::MutableInlineRecordLoop {
                head_init: 6,
                tail_init: 8,
                step_delta: 1,
                rounds: 3,
            },
        ],
    };

    let target_a = SynthStep::MultiArmEffectFusion {
        first_arg: 4,
        second_delta: 5,
        gain: 1,
    };
    let target_b = SynthStep::MutableInlineRecordLoop {
        head_init: 6,
        tail_init: 8,
        step_delta: 1,
        rounds: 3,
    };
    let shrunk_to_two = shrink_failing_program(&multi, &mut |cand| {
        cand.steps.contains(&target_a) && cand.steps.contains(&target_b)
    });
    check(
        shrunk_to_two.steps == vec![target_a, target_b],
        "shrunk preserving required multi-arm effect and mutable inline-record steps",
    )?;

    let shrunk_to_one = shrink_failing_program(&multi, &mut |_cand| true);
    check(
        shrunk_to_one.steps.len() == 1,
        "shrunk all the way to 1 step",
    )?;
    Ok(())
}

/// Exercises [`run_fuzz_batch`] across zero-count, I/O faults, oracle failures, and mocked success.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn run_fuzz_batch_covers_faults_and_mocked_success() -> OlangResult<()> {
    let dummy_tc = OracleToolchain::new(
        PathBuf::from("/bin/ocamlc.opt"),
        PathBuf::from("/bin/ocamlopt.opt"),
        None,
    );
    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    let fuzz_dir = SandboxDirPath::new("/fuzz")?;
    let fuzz_ok_dir = SandboxDirPath::new("/fuzz_ok")?;

    check(
        run_fuzz_batch(
            DeterministicSeed::new(1),
            0,
            &fuzz_dir,
            OracleRunMode::CalibrateBytecodeVsNative,
            &dummy_tc,
            &vfs,
            &runner,
        )
        .is_err(),
        "program_count 0 rejected",
    )?;

    for fault_target in ["/fuzz", "/fuzz/fuzz_0000.ml"] {
        let fault_fs = InMemoryFs::new();
        fault_fs.inject_io_failure(fault_target);
        check(
            run_fuzz_batch(
                DeterministicSeed::new(1),
                1,
                &fuzz_dir,
                OracleRunMode::CalibrateBytecodeVsNative,
                &dummy_tc,
                &fault_fs,
                &runner,
            )
            .is_err(),
            "fs fault propagated",
        )?;
    }

    check(
        run_fuzz_batch(
            DeterministicSeed::new(1),
            1,
            &fuzz_dir,
            OracleRunMode::CompareOlangVsNative,
            &dummy_tc,
            &vfs,
            &runner,
        )
        .is_err(),
        "oracle failure propagated",
    )?;

    for _ in 0..4 {
        runner.push_response(Ok(CommandOutput {
            exit_code: ProcessExitCode::new(0),
            raw_stdout: vec![b'4', b'2', 0x0A],
            raw_stderr: Vec::new(),
            duration_ms: 1,
        }));
    }
    let count = run_fuzz_batch(
        DeterministicSeed::new(77),
        1,
        &fuzz_ok_dir,
        OracleRunMode::CalibrateBytecodeVsNative,
        &dummy_tc,
        &vfs,
        &runner,
    )?;
    check(count == 1, "mocked fuzz batch succeeded")?;

    for _ in 0..(14 * 4) {
        runner.push_response(Ok(CommandOutput {
            exit_code: ProcessExitCode::new(0),
            raw_stdout: vec![b'4', b'2', 0x0A],
            raw_stderr: Vec::new(),
            duration_ms: 1,
        }));
    }
    let multi_count = run_fuzz_batch(
        DeterministicSeed::new(101),
        14,
        &fuzz_ok_dir,
        OracleRunMode::CalibrateBytecodeVsNative,
        &dummy_tc,
        &vfs,
        &runner,
    )?;
    check(multi_count == 14, "mocked strided multi-worker fuzz batch")?;

    assert_toolchain_normalization_and_retries(&dummy_tc, &fuzz_ok_dir)
}

/// Covers [`normalize_batch_toolchain`], seed-0 `ProcessTimeout` retry, and worker error propagation.
///
/// # Arguments
/// * `dummy_tc` - Base [`OracleToolchain`] fixture.
/// * `fuzz_ok_dir` - Validated [`SandboxDirPath`] fixture.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
fn assert_toolchain_normalization_and_retries(
    dummy_tc: &OracleToolchain,
    fuzz_ok_dir: &SandboxDirPath,
) -> OlangResult<()> {
    let tfs = InMemoryFs::new();
    let cwd = Path::new("/repo");
    let sib = Path::new("/shared/debug");

    let none_tc = normalize_batch_toolchain(dummy_tc, cwd, Some(sib), &tfs);
    check(none_tc.olang_bin.is_none(), "none olang_bin preserved")?;

    let host_abs_bin = std::env::temp_dir().join("olang");
    let host_abs_tc = OracleToolchain {
        olang_bin: Some(host_abs_bin.clone()),
        ..dummy_tc.clone()
    };
    let abs_tc = OracleToolchain {
        olang_bin: Some(PathBuf::from("/abs/olang")),
        ..dummy_tc.clone()
    };
    check(
        normalize_batch_toolchain(&host_abs_tc, cwd, Some(sib), &tfs).olang_bin
            == Some(host_abs_bin)
            && normalize_batch_toolchain(&abs_tc, cwd, Some(sib), &tfs).olang_bin
                == Some(PathBuf::from("/abs/olang")),
        "absolute olang_bin preserved",
    )?;

    let rel_tc = OracleToolchain {
        olang_bin: Some(PathBuf::from("target/debug/olang")),
        ..dummy_tc.clone()
    };
    check(
        normalize_batch_toolchain(&rel_tc, cwd, None, &tfs).olang_bin
            == Some(PathBuf::from("/repo/target/debug/olang")),
        "relative olang_bin without sibling_dir",
    )?;
    check(
        normalize_batch_toolchain(&rel_tc, cwd, Some(sib), &tfs).olang_bin
            == Some(PathBuf::from("/repo/target/debug/olang")),
        "relative olang_bin missing sibling binary",
    )?;

    let empty_rel_tc = OracleToolchain {
        olang_bin: Some(PathBuf::new()),
        ..dummy_tc.clone()
    };
    check(
        normalize_batch_toolchain(&empty_rel_tc, cwd, Some(sib), &tfs).olang_bin
            == Some(PathBuf::from("/repo")),
        "empty relative path without file_name",
    )?;

    tfs.write_bytes(Path::new("/shared/debug/olang"), b"bin")?;
    check(
        normalize_batch_toolchain(&rel_tc, cwd, Some(sib), &tfs).olang_bin
            == Some(PathBuf::from("/shared/debug/olang")),
        "relative olang_bin falls back to sibling Cargo target dir",
    )?;

    tfs.write_bytes(Path::new("/repo/target/debug/olang"), b"bin")?;
    check(
        normalize_batch_toolchain(&rel_tc, cwd, Some(sib), &tfs).olang_bin
            == Some(PathBuf::from("/repo/target/debug/olang")),
        "relative olang_bin prefers cwd-anchored path when present",
    )?;

    assert_fuzz_batch_timeout_retries(dummy_tc, fuzz_ok_dir, &tfs)
}

/// Covers seed-0 [`OlangError::ProcessTimeout`] single-retry and worker error propagation.
///
/// # Arguments
/// * `dummy_tc` - Base [`OracleToolchain`] fixture.
/// * `fuzz_ok_dir` - Validated [`SandboxDirPath`] fixture.
/// * `tfs` - Shared [`InMemoryFs`] fixture.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
fn assert_fuzz_batch_timeout_retries(
    dummy_tc: &OracleToolchain,
    fuzz_ok_dir: &SandboxDirPath,
    tfs: &InMemoryFs,
) -> OlangResult<()> {
    let runner = RecordedProcessRunner::new();
    runner.push_response(Err(OlangError::ProcessTimeout {
        binary: PathBuf::from("/bin/ocamlc.opt"),
        elapsed_ms: 30_000,
        limit_ms: 30_000,
    }));
    runner.push_response(Err(OlangError::ProcessTimeout {
        binary: PathBuf::from("/bin/ocamlc.opt"),
        elapsed_ms: 30_000,
        limit_ms: 30_000,
    }));
    check(
        run_fuzz_batch(
            DeterministicSeed::new(88),
            1,
            fuzz_ok_dir,
            OracleRunMode::CalibrateBytecodeVsNative,
            dummy_tc,
            tfs,
            &runner,
        )
        .is_err(),
        "double timeout on seed 0 fails",
    )?;

    runner.push_response(Err(OlangError::ProcessTimeout {
        binary: PathBuf::from("/bin/ocamlc.opt"),
        elapsed_ms: 30_000,
        limit_ms: 30_000,
    }));
    for _ in 0..4 {
        runner.push_response(Ok(CommandOutput {
            exit_code: ProcessExitCode::new(0),
            raw_stdout: vec![b'7', 0x0A],
            raw_stderr: Vec::new(),
            duration_ms: 1,
        }));
    }
    check(
        run_fuzz_batch(
            DeterministicSeed::new(89),
            2,
            fuzz_ok_dir,
            OracleRunMode::CalibrateBytecodeVsNative,
            dummy_tc,
            tfs,
            &runner,
        )
        .is_err(),
        "seed 0 timeout retry succeeds then worker seed 1 error propagates",
    )
}

/// Exercises [`run_fuzz_batch`] and all 12 [`SynthStep`] variants end-to-end against installed OCaml 5.x.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected calibration failures.
#[test]
fn run_fuzz_batch_calibrates_against_live_ocaml5() -> OlangResult<()> {
    if std::env::var_os("OLANG_SKIP_LIVE_OCAML").is_some() {
        return Ok(());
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
    if let Some(ocamlc_bin) = find_bin("ocamlc.opt")
        && let Some(ocamlopt_bin) = find_bin("ocamlopt.opt")
    {
        let live_tc = OracleToolchain::new(ocamlc_bin, ocamlopt_bin, None);
        if !live_tc
            .verify_ocaml5(&OSProcessRunner)
            .is_ok_and(|v| v.starts_with("5."))
        {
            return Ok(());
        }
        let live_dir = SandboxDirPath::new(
            std::env::temp_dir().join(format!("olang_fuzz_cov_{}", std::process::id())),
        )?;
        StdFs.create_dir_all(live_dir.as_path())?;
        let all_variants_prog = SynthProgram {
            seed: DeterministicSeed::new(99),
            context: SynthContext::default(),
            steps: build_all_twelve_steps(),
        };
        let all_ml = live_dir.join_indexed_ml("all_variants", 0);
        StdFs.write_bytes(
            all_ml.as_path(),
            all_variants_prog.render_ocaml_source().as_bytes(),
        )?;
        let all_sb = live_dir.join_indexed_subdir("sb_all", 0);
        let all_res = run_diff_oracle(
            &all_ml,
            OracleRunMode::CalibrateBytecodeVsNative,
            ConcurrencyOutputPolicy::DeterministicExact,
            &live_tc,
            &all_sb,
            &StdFs,
            &OSProcessRunner,
        );
        let live_res = run_fuzz_batch(
            DeterministicSeed::new(42),
            8,
            &live_dir,
            OracleRunMode::CalibrateBytecodeVsNative,
            &live_tc,
            &StdFs,
            &OSProcessRunner,
        );
        let _ = StdFs.remove_dir_all(live_dir.as_path());
        let _ = all_res?;
        check(
            live_res? == 8,
            "live OCaml 5.5.2 calibrated 8 synthesized 12-step programs",
        )?;
    }
    Ok(())
}

/// Covers [`normalize_target_mode`] and [`run_fuzz_batch`] with [`OracleTargetMode::WasmWasi`].
///
/// # Errors
/// Returns an [`OlangError`] on unexpected normalization or fuzz batch results.
#[test]
fn wasm_wasi_fuzz_batch_and_target_normalization_cover_all_branches() -> OlangResult<()> {
    let cwd = Path::new("/repo");
    check(
        normalize_target_mode(&OracleTargetMode::HostNative, cwd) == OracleTargetMode::HostNative,
        "HostNative target mode unchanged",
    )?;

    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let rel_mode = OracleTargetMode::wasm_wasi(
        wasip1.clone(),
        PathBuf::from("./tools/wasmtime"),
        Some(PathBuf::from("sdk/wasi-sysroot")),
    );
    let expected_rel = OracleTargetMode::wasm_wasi(
        wasip1.clone(),
        PathBuf::from("/repo/./tools/wasmtime"),
        Some(PathBuf::from("/repo/sdk/wasi-sysroot")),
    );
    check(
        normalize_target_mode(&rel_mode, cwd) == expected_rel,
        "relative wasmtime_bin and wasi_sysroot anchored to cwd",
    )?;

    let bare_mode = OracleTargetMode::wasm_wasi(wasip1, PathBuf::from("wasmtime"), None)
        .with_extra_driver_flags(vec![String::from("-O2")]);
    check(
        normalize_target_mode(&bare_mode, cwd) == bare_mode,
        "bare PATH wasmtime and None sysroot preserved",
    )?;

    let threads_triple = TargetTriple::new("wasm32-wasip1-threads")?;
    let wasm_tc = OracleToolchain::new(
        PathBuf::from("/bin/ocamlc.opt"),
        PathBuf::from("/bin/ocamlopt.opt"),
        Some(PathBuf::from("/bin/olang")),
    )
    .with_target_mode(
        OracleTargetMode::wasm_wasi(
            threads_triple,
            PathBuf::from("/bin/wasmtime"),
            Some(PathBuf::from("/sdk/wasi-sysroot")),
        )
        .with_extra_driver_flags(vec![String::from("-O2")]),
    );

    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    for _ in 0..(3 * 4) {
        runner.push_response(Ok(CommandOutput {
            exit_code: ProcessExitCode::new(0),
            raw_stdout: b"108\n".to_vec(),
            raw_stderr: Vec::new(),
            duration_ms: 1,
        }));
    }
    let wasm_fuzz_dir = SandboxDirPath::new("/fuzz_wasm")?;
    let verified = run_fuzz_batch(
        DeterministicSeed::new(500),
        3,
        &wasm_fuzz_dir,
        OracleRunMode::CompareOlangVsNative,
        &wasm_tc,
        &vfs,
        &runner,
    )?;
    let calls = runner.calls();
    check(
        verified == 3
            && calls.iter().any(|c| {
                c.binary == Path::new("/bin/olang")
                    && c.args
                        .iter()
                        .any(|a| a.to_string_lossy() == "wasm32-wasip1-threads")
            })
            && calls.iter().any(|c| {
                c.binary == Path::new("/bin/wasmtime")
                    && c.args.iter().any(|a| a.to_string_lossy() == "threads=y")
            }),
        "run_fuzz_batch executes WasmWasi compare batch via olang --target and wasmtime",
    )
}
