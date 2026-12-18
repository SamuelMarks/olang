// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: specs/CLEAN_ROOM_PROTOCOL.md#black-box-oracle-probing
//! Integration tests achieving 100% function, line, region, and branch coverage for `olang-fuzz-gen`.

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_fuzz_gen::{
    AstSynthEnv, DeterministicRng, FuzzActiveEffect, FuzzConstructKind, FuzzDecl, FuzzExpr,
    FuzzModulePair, FuzzPat, FuzzTy, GadtShape, PolyVarPayload, SynthContext, SynthProgram,
    SynthStep, normalize_batch_toolchain, normalize_four_way_toolchain, normalize_target_mode,
    resolve_relative_tool_binary, run_fuzz_batch, run_fuzz_batch_4way, shrink_ast_expr,
    shrink_failing_program, shrink_fuzz_module, synthesize_expr, synthesize_int_expr,
    synthesize_int_expr_for_slot,
};
use olang_oracle::{FourWayToolchain, OracleTargetMode, OracleToolchain, run_diff_oracle};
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

/// Returns a complete list of all 15 [`FuzzTy`] variants (plus `Bool` and `String` arrows).
///
/// # Returns
/// Vector of representative [`FuzzTy`] instances.
fn build_all_fuzz_types() -> Vec<FuzzTy> {
    vec![
        FuzzTy::Int,
        FuzzTy::Float,
        FuzzTy::Bool,
        FuzzTy::String,
        FuzzTy::Tuple(Box::new(FuzzTy::Int), Box::new(FuzzTy::Bool)),
        FuzzTy::LabeledTuple(Box::new(FuzzTy::Int), Box::new(FuzzTy::Bool)),
        FuzzTy::Option(Box::new(FuzzTy::Int)),
        FuzzTy::List(Box::new(FuzzTy::Int)),
        FuzzTy::Iarray(Box::new(FuzzTy::Int)),
        FuzzTy::Adt,
        FuzzTy::Gadt,
        FuzzTy::Record,
        FuzzTy::PolyVariant,
        FuzzTy::Arrow(Box::new(FuzzTy::Int), Box::new(FuzzTy::Int)),
        FuzzTy::Arrow(Box::new(FuzzTy::Bool), Box::new(FuzzTy::Int)),
        FuzzTy::Arrow(Box::new(FuzzTy::String), Box::new(FuzzTy::Int)),
        FuzzTy::Object,
    ]
}

/// Covers [`FuzzTy`], [`FuzzPat`], [`FuzzActiveEffect`], [`AstSynthEnv`], and leaf/recursive [`synthesize_expr`].
///
/// # Errors
/// Returns an [`OlangError`] on unexpected AST type, pattern, or synthesis invariants.
#[test]
fn recursive_ast_types_patterns_and_synthesis_cover_all_branches() -> OlangResult<()> {
    let empty_env = AstSynthEnv::new(String::from("Fuzz_sig_0000"));
    let mut rich_env = empty_env.clone();
    rich_env.int_vars.push(String::from("iv_0"));
    rich_env.bool_vars.push(String::from("bv_0"));
    rich_env.active_effects.push(FuzzActiveEffect::EffOuter);
    rich_env.active_effects.push(FuzzActiveEffect::EffInner);
    let cleared = rich_env.without_effects();
    check(
        empty_env == clone_val(&empty_env)
            && empty_env != rich_env
            && !format!("{rich_env:?}").is_empty()
            && cleared.active_effects.is_empty()
            && FuzzActiveEffect::EffOuter == clone_val(&FuzzActiveEffect::EffOuter)
            && FuzzActiveEffect::EffOuter != FuzzActiveEffect::EffInner
            && !format!("{:?}", FuzzActiveEffect::EffOuter).is_empty()
            && FuzzActiveEffect::EffOuter.constructor_name() == "EffOuter"
            && FuzzActiveEffect::EffInner.constructor_name() == "EffInner",
        "AstSynthEnv and FuzzActiveEffect invariants",
    )?;

    let pats = [
        FuzzPat::Wildcard,
        FuzzPat::Var(String::from("x")),
        FuzzPat::Tuple(
            Box::new(FuzzPat::Var(String::from("a"))),
            Box::new(FuzzPat::Var(String::from("b"))),
        ),
        FuzzPat::LabeledTuple {
            x_bind: String::from("lx"),
            y_bind: String::from("ly"),
        },
        FuzzPat::OptionNone,
        FuzzPat::OptionSome(String::from("sv")),
        FuzzPat::ListNil,
        FuzzPat::ListCons {
            head: String::from("h"),
            tail: String::from("t"),
        },
        FuzzPat::AdtLeafA(String::from("va")),
        FuzzPat::AdtNodeA {
            val_bind: String::from("va"),
            sub_bind: String::from("sb"),
        },
        FuzzPat::PolyAlpha(String::from("pa")),
        FuzzPat::PolyBeta(String::from("pb")),
    ];
    for pat in &pats {
        check(
            pat == &clone_val(pat) && !pat.render().is_empty() && !format!("{pat:?}").is_empty(),
            "FuzzPat traits and render",
        )?;
    }
    check(pats.first() != pats.last(), "FuzzPat ne")?;

    let mut rng = DeterministicRng::new(DeterministicSeed::new(31337));
    let all_tys = build_all_fuzz_types();
    for ty in &all_tys {
        let zero = ty.zero_leaf_expr();
        check(
            ty == &clone_val(ty)
                && !ty.render_ocaml_type().is_empty()
                && !format!("{ty:?}").is_empty()
                && zero.ty() == *ty
                && zero.is_minimal_leaf()
                && !zero.render().is_empty(),
            "FuzzTy zero_leaf_expr and render_ocaml_type",
        )?;
        for draw in 0..8_u8 {
            let env_ref = if (draw & 1) == 0 {
                &empty_env
            } else {
                &rich_env
            };
            let leaf = ty.sample_leaf_expr(env_ref, &mut rng);
            let rec = synthesize_expr(ty, 2, env_ref, &mut rng);
            check(
                leaf.ty() == *ty
                    && rec.ty() == *ty
                    && synthesize_expr(ty, 0, env_ref, &mut rng).ty() == *ty,
                "synthesize_expr preserves static FuzzTy at fuel 0 and fuel 2",
            )?;
        }
    }
    check(all_tys.first() != all_tys.last(), "FuzzTy ne")?;

    assert_all_expr_variants_children_and_rebuild(&rich_env, &mut rng)
}

/// Exercises every [`FuzzExpr`] variant across `direct_children`, `replace_direct_children`, `render`, and `is_closed_for_hoist`.
///
/// # Arguments
/// * `rich_env` - Environment with active variables and effects.
/// * `rng` - Mutable [`DeterministicRng`].
///
/// # Errors
/// Returns an [`OlangError`] on unexpected AST node properties.
fn assert_all_expr_variants_children_and_rebuild(
    rich_env: &AstSynthEnv,
    rng: &mut DeterministicRng,
) -> OlangResult<()> {
    let clean_env = AstSynthEnv::new(String::from("Fuzz_sig_0000"));
    let mut exprs: Vec<FuzzExpr> = Vec::new();
    for slot in 0..=20_usize {
        exprs.push(synthesize_int_expr_for_slot(slot, 2, &clean_env, rng));
        exprs.push(synthesize_int_expr_for_slot(slot, 2, &clean_env, rng));
    }
    for _ in 0..24_u8 {
        exprs.push(synthesize_int_expr(1, rich_env, rng));
    }
    exprs.push(FuzzExpr::FloatLit(0));
    exprs.push(FuzzExpr::FloatLit(5));
    exprs.push(FuzzExpr::BoolLit(true));
    exprs.push(FuzzExpr::BoolLit(false));
    exprs.push(FuzzExpr::OptionLit {
        elem_ty: FuzzTy::Int,
        value: None,
    });
    exprs.push(FuzzExpr::OptionLit {
        elem_ty: FuzzTy::Int,
        value: Some(Box::new(FuzzExpr::IntLit(3))),
    });
    exprs.push(FuzzExpr::AdtConstruct {
        head: Box::new(FuzzExpr::IntLit(1)),
        child: None,
    });
    exprs.push(FuzzExpr::AdtConstruct {
        head: Box::new(FuzzExpr::IntLit(1)),
        child: Some(Box::new(FuzzExpr::AdtConstruct {
            head: Box::new(FuzzExpr::IntLit(2)),
            child: None,
        })),
    });
    exprs.push(FuzzExpr::GadtConstruct(GadtShape::Const(Box::new(
        FuzzExpr::IntLit(4),
    ))));
    exprs.push(FuzzExpr::GadtConstruct(GadtShape::CondAdd {
        cond: Box::new(FuzzExpr::BoolLit(true)),
        left: Box::new(FuzzExpr::IntLit(2)),
        right: Box::new(FuzzExpr::IntLit(3)),
    }));
    exprs.push(FuzzExpr::PolyVarConstruct(PolyVarPayload::AlphaInt(
        Box::new(FuzzExpr::IntLit(7)),
    )));
    exprs.push(FuzzExpr::PolyVarConstruct(PolyVarPayload::BetaBool(
        Box::new(FuzzExpr::BoolLit(true)),
    )));
    exprs.push(FuzzExpr::CompanionSealedCall {
        companion_mod: String::from("Fuzz_sig_0000"),
        init: Box::new(FuzzExpr::IntLit(1)),
        delta: Box::new(FuzzExpr::IntLit(2)),
        opt_scale: None,
    });
    exprs.push(FuzzExpr::CompanionSealedCall {
        companion_mod: String::from("Fuzz_sig_0000"),
        init: Box::new(FuzzExpr::IntLit(1)),
        delta: Box::new(FuzzExpr::IntLit(2)),
        opt_scale: Some(Box::new(FuzzExpr::IntLit(3))),
    });

    for expr in &exprs {
        let kids = expr.direct_children();
        let rebuilt = expr.replace_direct_children(&kids);
        let multi_rebuilt = expr.rebuild_multi_child(&kids);
        let rec_rebuilt = expr.rebuild_record_or_container(&kids);
        let fallback_rebuilt = expr.replace_direct_children(&[]);
        check(
            expr == &clone_val(expr)
                && rebuilt == *expr
                && multi_rebuilt == *expr
                && rec_rebuilt == *expr
                && fallback_rebuilt.ty() == expr.ty()
                && !expr.render().is_empty()
                && !expr.render_nominal_or_runtime().is_empty()
                && !expr.render_module_effect_or_domain().is_empty()
                && !format!("{expr:?}").is_empty(),
            "FuzzExpr direct_children, replace_direct_children, render, and traits",
        )?;
    }
    let g_const = GadtShape::Const(Box::new(FuzzExpr::IntLit(1)));
    let p_alpha = PolyVarPayload::AlphaInt(Box::new(FuzzExpr::IntLit(1)));
    check(
        g_const == clone_val(&g_const)
            && !format!("{g_const:?}").is_empty()
            && p_alpha == clone_val(&p_alpha)
            && !format!("{p_alpha:?}").is_empty(),
        "GadtShape and PolyVarPayload traits",
    )
}

/// Covers [`shrink_ast_expr`], [`FuzzModulePair`], and [`shrink_fuzz_module`] across all branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected shrinking or multi-module rendering behavior.
#[test]
fn hierarchical_ast_and_module_shrinking_cover_all_branches() -> OlangResult<()> {
    let zero_int = FuzzExpr::IntLit(0);
    check(
        shrink_ast_expr(&zero_int, &mut |_| true) == zero_int,
        "minimal leaf short-circuits shrink_ast_expr",
    )?;

    let sum_expr = FuzzExpr::IntAdd(
        Box::new(FuzzExpr::IntLit(12)),
        Box::new(FuzzExpr::IntLit(34)),
    );
    check(
        shrink_ast_expr(&sum_expr, &mut |_| true) == zero_int,
        "compound expression shrinks to zero_leaf_expr when predicate allows",
    )?;

    // Closed child hoisting + shielded effect preservation
    let nested_eff = FuzzExpr::NestedEffectHandler {
        inner_body: Box::new(FuzzExpr::EffectPerform {
            effect: FuzzActiveEffect::EffInner,
            payload: Box::new(FuzzExpr::IntLit(99)),
        }),
        inner_scale: 2,
        outer_bias: 5,
    };
    let wrapped = FuzzExpr::IntAdd(Box::new(FuzzExpr::IntLit(77)), Box::new(nested_eff));
    let shrunk_hoisted = shrink_ast_expr(&wrapped, &mut |cand| {
        cand.render().contains("Effect.perform")
    });
    check(
        matches!(shrunk_hoisted, FuzzExpr::NestedEffectHandler { .. })
            && shrunk_hoisted
                .render()
                .contains("(Effect.perform (EffInner (0)))"),
        "closed NestedEffectHandler hoisted out of IntAdd and inner payload shrunk to 0 without unshielding EffectPerform",
    )?;

    // Open variable expression prevents unsound hoisting of body out of LetPatIn
    let open_let = FuzzExpr::LetPatIn {
        pat: FuzzPat::Var(String::from("v_loc")),
        bound: Box::new(FuzzExpr::IntLit(44)),
        used_vars_guard: String::from("v_loc"),
        body: Box::new(FuzzExpr::IntAdd(
            Box::new(FuzzExpr::Var {
                name: String::from("v_loc"),
                ty: FuzzTy::Int,
            }),
            Box::new(FuzzExpr::IntLit(19)),
        )),
        result_ty: FuzzTy::Int,
    };
    let shrunk_let = shrink_ast_expr(&open_let, &mut |cand| cand.render().contains("(v_loc +"));
    check(
        shrunk_let.render().contains("let v_loc = (0)")
            && shrunk_let.render().contains("(v_loc + (0))"),
        "open LetPatIn retains binder and shrinks bound & sibling literals to 0",
    )?;

    assert_module_pair_generation_and_shrinking()
}

/// Covers [`FuzzModulePair::generate`], rendering (including empty-decl fallback), and [`shrink_fuzz_module`].
///
/// # Errors
/// Returns an [`OlangError`] on unexpected module generation or shrinking behavior.
fn assert_module_pair_generation_and_shrinking() -> OlangResult<()> {
    check(
        FuzzModulePair::generate(DeterministicSeed::new(5), 2, 0, 0).is_err(),
        "decl_count == 0 rejected",
    )?;

    let generated = FuzzModulePair::generate(DeterministicSeed::new(77), 3, 4, 0)?;
    let empty_decls_mod = FuzzModulePair {
        decls: Vec::new(),
        ..generated.clone()
    };
    check(
        generated == clone_val(&generated)
            && generated != empty_decls_mod
            && !format!("{generated:?}").is_empty()
            && generated
                .render_companion_mli()
                .contains("type hidden_counter")
            && generated.render_companion_ml().contains("private_tag")
            && generated
                .render_main_ml()
                .contains("EXTRA-UNITS: fuzz_sig_0000.mli fuzz_sig_0000.ml")
            && empty_decls_mod
                .render_main_ml()
                .contains("string_of_int (0)"),
        "FuzzModulePair generation, traits, and .mli/.ml rendering",
    )?;

    let custom = FuzzModulePair {
        decls: vec![
            FuzzDecl {
                binding_name: String::from("d0"),
                expr: FuzzExpr::IntLit(10),
            },
            FuzzDecl {
                binding_name: String::from("d1"),
                expr: FuzzExpr::ShallowEffectBlock {
                    payload: Box::new(FuzzExpr::IntLit(45)),
                    resume_add: 3,
                },
            },
            FuzzDecl {
                binding_name: String::from("d2"),
                expr: FuzzExpr::StringLen(Box::new(FuzzExpr::FormatSprintf {
                    int_expr: Box::new(FuzzExpr::IntLit(18)),
                    bool_expr: Box::new(FuzzExpr::BoolLit(true)),
                })),
            },
        ],
        ..generated
    };
    check(
        custom.decls.first() == custom.decls.first().map(clone_val).as_ref()
            && !format!("{:?}", custom.decls).is_empty(),
        "FuzzDecl traits",
    )?;

    let shrunk_mod = shrink_fuzz_module(&custom, &mut |cand| {
        cand.render_main_ml().contains("(run_shallow_once ")
            && cand.render_main_ml().contains("Printf.sprintf")
    });
    check(
        shrunk_mod.decls.len() == 2
            && shrunk_mod
                .render_main_ml()
                .contains("(run_shallow_once (0) (3))")
            && shrunk_mod
                .render_main_ml()
                .contains("Printf.sprintf \"%d:%s\" (0) (Format.asprintf \"%B\" false)"),
        "shrink_fuzz_module removes redundant declarations and delta-shrinks surviving AST expressions",
    )
}

/// Covers [`normalize_four_way_toolchain`], [`run_fuzz_batch_4way`], and live OCaml 5.5.2 multi-module AST calibration.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected 4-way batch or live calibration failures.
#[test]
fn four_way_fuzz_batch_and_live_ast_module_calibration_cover_all_branches() -> OlangResult<()> {
    let tfs = InMemoryFs::new();
    tfs.write_bytes(Path::new("/sib/olangc"), b"bc")?;
    let cwd = Path::new("/repo");
    let sib = Path::new("/sib");
    check(
        resolve_relative_tool_binary(Path::new("target/debug/olangc"), cwd, Some(sib), &tfs)
            == Path::new("/sib/olangc"),
        "resolve_relative_tool_binary sibling fallback",
    )?;

    let fw = FourWayToolchain::new(
        PathBuf::from("/bin/ocamlopt.opt"),
        PathBuf::from("target/debug/olang"),
        TargetTriple::new("wasm32-wasip1")?,
        PathBuf::from("./tools/wasmtime"),
        PathBuf::from("target/debug/olangc"),
        PathBuf::from("/bin/olangrun"),
    )
    .with_wasi_sysroot(Some(PathBuf::from("sdk/sysroot")));
    let norm_fw = normalize_four_way_toolchain(&fw, cwd, Some(sib), &tfs);
    let fw_no_sr = fw.with_wasi_sysroot(None);
    let norm_no_sr = normalize_four_way_toolchain(&fw_no_sr, cwd, None, &tfs);
    check(
        norm_fw.olangc_bin == Path::new("/sib/olangc")
            && norm_fw.wasi_sysroot == Some(PathBuf::from("/repo/sdk/sysroot"))
            && norm_no_sr.wasi_sysroot.is_none(),
        "normalize_four_way_toolchain anchors binaries and optional sysroot",
    )?;

    assert_four_way_batch_faults_and_workers(&fw_no_sr)?;
    assert_live_ocaml5_calibrates_recursive_ast_modules()
}

/// Exercises all error, timeout-retry, and strided multi-worker paths of [`run_fuzz_batch_4way`].
///
/// # Arguments
/// * `fw` - [`FourWayToolchain`] fixture.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected 4-way fuzz batch behavior.
fn assert_four_way_batch_faults_and_workers(fw: &FourWayToolchain) -> OlangResult<()> {
    let out_dir = SandboxDirPath::new("/fuzz4")?;
    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();

    check(
        run_fuzz_batch_4way(DeterministicSeed::new(1), 0, &out_dir, fw, &vfs, &runner).is_err(),
        "4-way program_count 0 rejected",
    )?;

    for fault_path in [
        "/fuzz4",
        "/fuzz4/fuzz_sig_0000.mli",
        "/fuzz4/fuzz_sig_0000.ml",
        "/fuzz4/fuzz_ast_0000.ml",
    ] {
        let ffs = InMemoryFs::new();
        ffs.inject_io_failure(fault_path);
        check(
            run_fuzz_batch_4way(DeterministicSeed::new(1), 1, &out_dir, fw, &ffs, &runner).is_err(),
            "4-way fs write fault propagated",
        )?;
    }

    // Non-timeout error on seed 0
    check(
        run_fuzz_batch_4way(DeterministicSeed::new(2), 1, &out_dir, fw, &vfs, &runner).is_err(),
        "4-way non-timeout error on seed 0",
    )?;

    // Double timeout on seed 0
    for _ in 0..2 {
        runner.push_response(Err(OlangError::ProcessTimeout {
            binary: PathBuf::from("/bin/ocamlopt.opt"),
            elapsed_ms: 30_000,
            limit_ms: 30_000,
        }));
    }
    check(
        run_fuzz_batch_4way(DeterministicSeed::new(3), 1, &out_dir, fw, &vfs, &runner).is_err(),
        "4-way double timeout on seed 0 fails",
    )?;

    // Single timeout on seed 0 succeeds on retry, then worker seed 1 fails
    runner.push_response(Err(OlangError::ProcessTimeout {
        binary: PathBuf::from("/bin/ocamlopt.opt"),
        elapsed_ms: 30_000,
        limit_ms: 30_000,
    }));
    for out in ["", "12\n", "", "12\n", "", "12\n", "", "", "", "", "12\n"] {
        runner.push_response(Ok(CommandOutput {
            exit_code: ProcessExitCode::new(0),
            raw_stdout: out.as_bytes().to_vec(),
            raw_stderr: Vec::new(),
            duration_ms: 1,
        }));
    }
    check(
        run_fuzz_batch_4way(DeterministicSeed::new(4), 2, &out_dir, fw, &vfs, &runner).is_err(),
        "4-way seed 0 retry succeeds then worker seed 1 error propagates",
    )?;

    // Full 3-program multi-worker 4-way batch success (11 subprocess calls per multi-unit program)
    for _ in 0..33 {
        runner.push_response(Ok(CommandOutput {
            exit_code: ProcessExitCode::new(0),
            raw_stdout: b"12\n".to_vec(),
            raw_stderr: Vec::new(),
            duration_ms: 1,
        }));
    }
    let ok_count = run_fuzz_batch_4way(
        DeterministicSeed::new(50),
        3,
        &SandboxDirPath::new("/fuzz4_ok")?,
        fw,
        &vfs,
        &runner,
    )?;
    check(
        ok_count == 3,
        "4-way multi-worker fuzz batch verified 3 multi-module programs",
    )
}

/// Verifies synthesized multi-module `.mli` + `.ml` [`FuzzModulePair`] programs against live OCaml 5.x.
///
/// # Errors
/// Returns an [`OlangError`] if live OCaml 5 bytecode vs native calibration fails.
fn assert_live_ocaml5_calibrates_recursive_ast_modules() -> OlangResult<()> {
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
    let (Some(ocamlc_bin), Some(ocamlopt_bin)) = (find_bin("ocamlc.opt"), find_bin("ocamlopt.opt"))
    else {
        return Ok(());
    };
    let live_tc = OracleToolchain::new(ocamlc_bin, ocamlopt_bin, None);
    if !live_tc
        .verify_ocaml5(&OSProcessRunner)
        .is_ok_and(|v| v.starts_with("5."))
    {
        return Ok(());
    }

    let tmp_dir = SandboxDirPath::new(
        std::env::temp_dir().join(format!("olang_ast_live_{}", std::process::id())),
    )?;
    StdFs.create_dir_all(tmp_dir.as_path())?;

    let mut rng = DeterministicRng::new(DeterministicSeed::new(2026));
    let env = AstSynthEnv::new(String::from("Fuzz_sig_0000"));
    let mut all_slot_decls = Vec::new();
    for slot in 0..=20_usize {
        all_slot_decls.push(FuzzDecl {
            binding_name: format!("slot_decl_{slot}"),
            expr: synthesize_int_expr_for_slot(slot, 2, &env, &mut rng),
        });
    }
    let full_pair = FuzzModulePair {
        seed: DeterministicSeed::new(2026),
        unit_index: 0,
        companion_stem: String::from("fuzz_sig_0000"),
        companion_module_name: String::from("Fuzz_sig_0000"),
        app_offset: 11,
        gen_offset: 23,
        decls: all_slot_decls,
    };
    StdFs.write_bytes(
        &tmp_dir.as_path().join("fuzz_sig_0000.mli"),
        full_pair.render_companion_mli().as_bytes(),
    )?;
    StdFs.write_bytes(
        &tmp_dir.as_path().join("fuzz_sig_0000.ml"),
        full_pair.render_companion_ml().as_bytes(),
    )?;
    let main_ml = tmp_dir.join_indexed_ml("fuzz_ast", 0);
    StdFs.write_bytes(main_ml.as_path(), full_pair.render_main_ml().as_bytes())?;
    let sb = tmp_dir.join_indexed_subdir("sb_ast", 0);
    let res = run_diff_oracle(
        &main_ml,
        OracleRunMode::CalibrateBytecodeVsNative,
        ConcurrencyOutputPolicy::DeterministicExact,
        &live_tc,
        &sb,
        &StdFs,
        &OSProcessRunner,
    );
    let _ = StdFs.remove_dir_all(tmp_dir.as_path());
    let verified = res?;
    check(
        !verified.stdout.trim().is_empty(),
        "live OCaml 5.5.2 calibrated all 21 recursive AST slots + .mli/.ml companion module",
    )
}

/// Exercises `direct_children`, `replace_direct_children`, and single-decl `shrink_fuzz_module` branches.
///
/// # Errors
/// Returns an [`OlangError`] if child replacement or module shrinking fails invariants.
#[test]
fn fuzz_expr_child_rebuilders_and_single_decl_module_shrink_covered() -> OlangResult<()> {
    let cases = [
        FuzzExpr::BoolNot(Box::new(FuzzExpr::BoolLit(true))),
        FuzzExpr::ObjectLit(Box::new(FuzzExpr::IntLit(3))),
        FuzzExpr::Lambda {
            param: String::from("p"),
            param_ty: FuzzTy::Int,
            body: Box::new(FuzzExpr::IntLit(7)),
            ret_ty: FuzzTy::Int,
        },
        FuzzExpr::FloatAdd(
            Box::new(FuzzExpr::FloatLit(1)),
            Box::new(FuzzExpr::FloatLit(2)),
        ),
        FuzzExpr::TuplePair(Box::new(FuzzExpr::IntLit(4)), Box::new(FuzzExpr::IntLit(5))),
        FuzzExpr::LabeledTuplePair(Box::new(FuzzExpr::IntLit(6)), Box::new(FuzzExpr::IntLit(8))),
        FuzzExpr::RecordLit {
            tag: Box::new(FuzzExpr::IntLit(1)),
            mut_init: Box::new(FuzzExpr::IntLit(2)),
            atom_init: Box::new(FuzzExpr::IntLit(3)),
        },
        FuzzExpr::ListLit {
            elem_ty: FuzzTy::Int,
            elems: vec![FuzzExpr::IntLit(9), FuzzExpr::IntLit(10)],
        },
        FuzzExpr::IarrayLit {
            elem_ty: FuzzTy::Int,
            elems: vec![FuzzExpr::IntLit(11)],
        },
    ];
    for expr in &cases {
        let kids = expr.direct_children();
        let rebuilt = expr.replace_direct_children(&kids);
        check(
            &rebuilt == expr,
            "direct_children -> replace_direct_children roundtrip must preserve FuzzExpr",
        )?;
    }

    let two_decl_pair = FuzzModulePair {
        seed: DeterministicSeed::new(99),
        unit_index: 0,
        companion_stem: String::from("fuzz_sig_0099"),
        companion_module_name: String::from("Fuzz_sig_0099"),
        app_offset: 3,
        gen_offset: 5,
        decls: vec![
            FuzzDecl {
                binding_name: String::from("d0"),
                expr: FuzzExpr::IntLit(1),
            },
            FuzzDecl {
                binding_name: String::from("d1"),
                expr: FuzzExpr::IntLit(2),
            },
        ],
    };
    let shrunk = shrink_fuzz_module(&two_decl_pair, &mut |cand| cand.decls.len() == 1);
    check(
        shrunk.decls.len() == 1,
        "shrink_fuzz_module must stop declaration removal once decls.len() == 1",
    )
}
