// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration tests achieving 100% function, line, region, and branch coverage for `olang-fuzz-gen`.

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_fuzz_gen::{
    DeterministicRng, SynthContext, SynthProgram, SynthStep, normalize_batch_toolchain,
    run_fuzz_batch, shrink_failing_program,
};
use olang_oracle::{OracleToolchain, run_diff_oracle};
use olang_ports::{
    fs::{FsPort, InMemoryFs, StdFs},
    process::{CommandOutput, OSProcessRunner, RecordedProcessRunner},
};
use olang_types::{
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

/// Exercises [`DeterministicRng`], [`SynthContext`], [`SynthStep`], [`SynthProgram`], and `render_ocaml_source`.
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

    let ctx_default = SynthContext::default();
    let ctx_clone = clone_val(&ctx_default);
    check(
        ctx_default == ctx_clone && !format!("{ctx_default:?}").is_empty(),
        "SynthContext default/clone/eq/debug",
    )?;

    let all_steps = vec![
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
    ];
    for step in &all_steps {
        check(
            step == &clone_val(step) && !format!("{step:?}").is_empty(),
            "SynthStep traits",
        )?;
    }
    check(all_steps.first() != all_steps.last(), "SynthStep ne")?;

    check(
        SynthProgram::generate(DeterministicSeed::new(1), 0).is_err(),
        "step_count 0 rejected",
    )?;

    let generated = SynthProgram::generate(DeterministicSeed::new(12345), 128)?;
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

    let manual_src = manual.render_ocaml_source();
    let ocaml_src = generated.render_ocaml_source();
    for rendered in [&manual_src, &ocaml_src] {
        check(
            rendered.contains("SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception")
                && rendered.contains("Effect.Deep.match_with")
                && rendered.contains("Effect.Shallow.fiber")
                && rendered.contains("Atomic.fetch_and_add")
                && rendered.contains("Bump")
                && rendered.contains("effect (StepMatch")
                && rendered.contains("(~x, ~y)")
                && rendered.contains(": int iarray")
                && rendered.contains("[%atomic.loc")
                && rendered.contains("(f : 'a. 'a -> 'a)")
                && rendered.contains("(module M : SEED)"),
            "rendered OCaml source contains all 8 OCaml 5.0-5.5 construct families",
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
            SynthStep::EffectMatchSyntax {
                performed: 2,
                offset: 5,
            },
            SynthStep::LabeledTupleIarrayAtomicLoc {
                x: 3,
                y: 4,
                delta: 1,
            },
            SynthStep::PolyParamAndModularExplicit {
                poly_arg: 9,
                module_seed: 6,
            },
        ],
    };

    let target_a = SynthStep::EffectMatchSyntax {
        performed: 2,
        offset: 5,
    };
    let target_b = SynthStep::PolyParamAndModularExplicit {
        poly_arg: 9,
        module_seed: 6,
    };
    let shrunk_to_two = shrink_failing_program(&multi, &mut |cand| {
        cand.steps.contains(&target_a) && cand.steps.contains(&target_b)
    });
    check(
        shrunk_to_two.steps == vec![target_a, target_b],
        "shrunk preserving required OCaml 5.3 and 5.5 steps",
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
    let dummy_tc = OracleToolchain {
        ocamlc_bin: PathBuf::from("/bin/ocamlc.opt"),
        ocamlopt_bin: PathBuf::from("/bin/ocamlopt.opt"),
        olang_bin: None,
    };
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

    let abs_tc = OracleToolchain {
        olang_bin: Some(PathBuf::from("/abs/olang")),
        ..dummy_tc.clone()
    };
    check(
        normalize_batch_toolchain(&abs_tc, cwd, Some(sib), &tfs).olang_bin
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
            &tfs,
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
            &tfs,
            &runner,
        )
        .is_err(),
        "seed 0 timeout retry succeeds then worker seed 1 error propagates",
    )
}

/// Exercises [`run_fuzz_batch`] end-to-end against installed OCaml 5.x `ocamlc.opt` and `ocamlopt.opt`.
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
        dirs.into_iter()
            .map(|dir| dir.join(bin_name))
            .find(|candidate| StdFs.exists(candidate))
    };
    if let Some(ocamlc_bin) = find_bin("ocamlc.opt")
        && let Some(ocamlopt_bin) = find_bin("ocamlopt.opt")
    {
        let live_tc = OracleToolchain {
            ocamlc_bin,
            ocamlopt_bin,
            olang_bin: None,
        };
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
            steps: vec![
                SynthStep::AdtPatternMatch { a: 8, b: 3 },
                SynthStep::ClosureAndFunctor {
                    capture: 4,
                    functor_seed: 7,
                },
                SynthStep::DeepEffectHandler {
                    performed: 5,
                    multiplier: 3,
                },
                SynthStep::ShallowEffectHandler { base: 9 },
                SynthStep::AtomicSequence {
                    initial: 2,
                    delta: 6,
                },
                SynthStep::EffectMatchSyntax {
                    performed: 11,
                    offset: 4,
                },
                SynthStep::LabeledTupleIarrayAtomicLoc {
                    x: 12,
                    y: 7,
                    delta: 5,
                },
                SynthStep::PolyParamAndModularExplicit {
                    poly_arg: 19,
                    module_seed: 14,
                },
            ],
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
            4,
            &live_dir,
            OracleRunMode::CalibrateBytecodeVsNative,
            &live_tc,
            &StdFs,
            &OSProcessRunner,
        );
        let _ = StdFs.remove_dir_all(live_dir.as_path());
        let _ = all_res?;
        check(
            live_res? == 4,
            "live OCaml 5.5.2 calibrated 4 synthesized programs",
        )?;
    }
    Ok(())
}
