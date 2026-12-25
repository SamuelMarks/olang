// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed command-line argument parser for the `olang-test` unified harness.

use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_types::{
    compiler::TargetTriple,
    modes::{ConcurrencyOutputPolicy, DeterministicSeed, ErrorCheckDriverMode, OracleRunMode},
    paths::{OcamlSourcePath, SandboxDirPath},
};

use crate::benchmark::{BenchmarkCliArgs, BenchmarkSuiteMode};
use crate::matrix::MatrixOutputFormat;

/// Differential execution engine breadth for `olang-test fuzz-gen`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FuzzEngineScope {
    /// Two-way single-unit differential fuzzing (`ocamlopt.opt` vs `ocamlc.opt`, `olang` native, or `wasmtime`).
    TwoWay,
    /// Four-way multi-module `.mli` + `.ml` differential fuzzing across `ocamlopt.opt`, `olang` native, `wasmtime`, and `olang-bc`.
    FourWay {
        /// Validated `WebAssembly` target triple (`wasm32-wasip1` or `wasm32-wasip1-threads`) for the WASI leg.
        wasm_triple: TargetTriple,
    },
}

/// Internal parser marker recording whether `--four-way` was requested on `fuzz-gen`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FuzzScopeFlag {
    /// Default two-way `fuzz-gen` execution.
    TwoWay,
    /// Four-way `--four-way` execution requiring a `WebAssembly` `--target`.
    FourWay,
}

/// Corpus management action selected under `olang-test corpus <action>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CorpusSubcommand {
    /// Downloads, verifies SHA-256 + SPDX, and stages permissive suites into `corpus_root`.
    Fetch {
        /// Path to `corpus/manifest.toml`.
        manifest_path: PathBuf,
        /// Out-of-tree staging directory (`target/corpus`).
        corpus_root: PathBuf,
        /// Optional single suite filter (`--suite <name>`).
        suite_filter: Option<String>,
    },
    /// Verifies `PROVENANCE.txt` lockfile alignment for already-staged suites.
    Verify {
        /// Path to `corpus/manifest.toml`.
        manifest_path: PathBuf,
        /// Out-of-tree staging directory (`target/corpus`).
        corpus_root: PathBuf,
        /// Optional single suite filter (`--suite <name>`).
        suite_filter: Option<String>,
    },
    /// Deletes the out-of-tree `corpus_root` staging directory if present.
    Clean {
        /// Out-of-tree staging directory (`target/corpus`).
        corpus_root: PathBuf,
    },
}

/// Top-level strongly typed subcommand parsed from `olang-test` CLI arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OlangTestCommand {
    /// Prints the `olang-test` version banner.
    Version,
    /// Runs the workspace-wide SPDX license and `SPEC:` anchor provenance auditor.
    SpdxAudit {
        /// Repository root directory.
        repo_root: PathBuf,
    },
    /// Runs the workspace-wide Rust token hygiene and `Cargo.lock` ban auditor.
    HygieneAudit {
        /// Repository root directory.
        repo_root: PathBuf,
    },
    /// Runs the workspace-wide 100% Rust, Python, and IRDL documentation auditor.
    DocAudit {
        /// Repository root directory.
        repo_root: PathBuf,
    },
    /// Audits an `llvm-cov --json --summary-only` file for 100.00% function/line/branch coverage.
    CoverageAudit {
        /// Path to the `llvm-cov` summary JSON file.
        summary_json: PathBuf,
    },
    /// Computes workspace doc coverage and adds or updates the `% doc coverage` shield in `README.md`.
    DocShield {
        /// Repository root directory containing `README.md`.
        repo_root: PathBuf,
    },
    /// Reads `llvm-cov` summary JSON and adds or updates the `% test coverage` shield in `README.md`.
    TestShield {
        /// Repository root directory containing `README.md`.
        repo_root: PathBuf,
        /// Path to the exported `llvm-cov` summary JSON file.
        summary_json: PathBuf,
    },
    /// Runs `cargo clippy`, `cargo doc`, `spdx-audit`, `doc-audit`, and `hygiene-audit` shell-free.
    PreCommitLint {
        /// Repository root directory.
        repo_root: PathBuf,
    },
    /// Runs `cargo test`, `llvm-cov` export, 100% coverage audit, and `test-shield` shell-free.
    PreCommitCoverage {
        /// Repository root directory.
        repo_root: PathBuf,
        /// Optional explicit target directory override (`--target-dir`).
        target_dir: Option<PathBuf>,
    },
    /// Ensures `<target>/llvm-cov-summary.json` exists and updates the `% test coverage` shield shell-free.
    PreCommitTestShield {
        /// Repository root directory.
        repo_root: PathBuf,
        /// Optional explicit target directory override (`--target-dir`).
        target_dir: Option<PathBuf>,
    },
    /// Runs unified parallel pre-commit static verification, 100% branch coverage, and atomic `README.md` shield updates.
    PreCommitAll {
        /// Repository root directory.
        repo_root: PathBuf,
        /// Optional explicit target directory override (`--target-dir`).
        target_dir: Option<PathBuf>,
    },
    /// Generates `tests/lit.site.cfg.py` with validated `olang` and LLVM 23 `FileCheck` paths.
    ConfigureLit {
        /// Repository root directory.
        repo_root: PathBuf,
        /// Optional explicit override for LLVM `FileCheck`.
        filecheck_bin: Option<PathBuf>,
    },
    /// Executes Flang-style inline `ERROR:` / `WARNING:` / `ORACLE-REJECT` checks.
    CheckErrors {
        /// Oracle (`ocamlc.opt`) or `olang-fc1` diagnostic driver mode.
        mode: ErrorCheckDriverMode,
        /// Path to the `.ml` or `.mli` semantic test file.
        source_path: PathBuf,
        /// Optional explicit compiler executable override.
        compiler_bin: Option<PathBuf>,
    },
    /// Executes Flang-style `DEF:` / `REF:` symbol table dump verification.
    CheckSymbols {
        /// Path to the `.ml` or `.mli` test file.
        source_path: PathBuf,
        /// Optional explicit `olang-fc1` executable override.
        fc1_bin: Option<PathBuf>,
    },
    /// Executes Flang-style `.ocmi` canonical signature roundtrip verification.
    CheckCmi {
        /// Path to the `.mli` or `.ml` test file.
        source_path: PathBuf,
        /// Optional explicit `olang-fc1` executable override.
        fc1_bin: Option<PathBuf>,
    },
    /// Executes black-box differential execution (`calibrate` or `compare`).
    DiffOracle {
        /// Calibration (`ocamlc.opt` vs `ocamlopt.opt`) or comparison (`olang` vs `ocamlopt.opt`).
        mode: OracleRunMode,
        /// Output comparison policy for deterministic vs multiset concurrent tests.
        policy: ConcurrencyOutputPolicy,
        /// Validated `.ml` test file path.
        source_path: OcamlSourcePath,
        /// Optional path to `olang` compiler driver (`--olang-bin`).
        olang_bin: Option<PathBuf>,
        /// Optional cross-compilation target triple (`--target <triple>` / `--target=<triple>`).
        target_triple: Option<TargetTriple>,
        /// Optional explicit `Wasmtime` CLI binary path (`--wasmtime-bin <path>`).
        wasmtime_bin: Option<PathBuf>,
        /// Optional explicit `wasi-sdk` sysroot directory (`--wasi-sysroot <dir>` / `--wasi-sysroot=<dir>`).
        wasi_sysroot: Option<PathBuf>,
    },
    /// Manages out-of-tree permissive external test corpora under `target/corpus/`.
    Corpus(CorpusSubcommand),
    /// Synthesizes and oracle-tests a deterministic batch of well-typed OCaml 5 programs.
    FuzzGen {
        /// Deterministic PRNG starting seed.
        seed: DeterministicSeed,
        /// Number of OCaml 5 programs to synthesize.
        count: usize,
        /// Validated output directory for synthesized `.ml` programs.
        out_dir: SandboxDirPath,
        /// Differential oracle run mode (`calibrate` or `compare`).
        mode: OracleRunMode,
        /// Differential execution engine breadth (`TwoWay` default or `FourWay` via `--four-way`).
        scope: FuzzEngineScope,
        /// Optional path to `olang` compiler driver (`--olang-bin`).
        olang_bin: Option<PathBuf>,
        /// Optional cross-compilation target triple (`--target <triple>` / `--target=<triple>`).
        target_triple: Option<TargetTriple>,
        /// Optional explicit `Wasmtime` CLI binary path (`--wasmtime-bin <path>`).
        wasmtime_bin: Option<PathBuf>,
        /// Optional explicit `wasi-sdk` sysroot directory (`--wasi-sysroot <dir>` / `--wasi-sysroot=<dir>`).
        wasi_sysroot: Option<PathBuf>,
    },
    /// Computes and renders the per-suite compiler bring-up readiness matrix.
    Matrix {
        /// Repository root directory.
        repo_root: PathBuf,
        /// Requested output serialization format (`markdown` or `json`).
        format: MatrixOutputFormat,
    },
    /// Executes the clean-room benchmark suite against `ocamlopt.opt` and updates `BENCHMARKS.md`.
    Benchmark(BenchmarkCliArgs),
}

/// Consumes the next argument token as the value of `flag`.
///
/// # Arguments
/// * `tool` - Subcommand name for error context.
/// * `flag` - Flag string whose value is expected next.
/// * `iter` - Mutable iterator over remaining CLI tokens.
///
/// # Returns
/// Borrowed value token string slice.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `iter` is exhausted.
fn take_flag_value<'a>(
    tool: &'static str,
    flag: &str,
    iter: &mut impl Iterator<Item = &'a String>,
) -> OlangResult<&'a str> {
    iter.next()
        .map(String::as_str)
        .ok_or_else(|| OlangError::CliUsage {
            tool,
            message: format!("missing value after '{flag}'"),
        })
}

/// Parses an optional `--repo-root <dir>` argument list.
///
/// # Arguments
/// * `tool` - Subcommand name for diagnostics.
/// * `rest` - Remaining CLI tokens after the subcommand keyword.
/// * `default_root` - Fallback repository root path.
///
/// # Returns
/// Resolved repository root [`PathBuf`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on unknown flags or missing `--repo-root` value.
fn parse_repo_root_only(
    tool: &'static str,
    rest: &[String],
    default_root: &Path,
) -> OlangResult<PathBuf> {
    let mut root = default_root.to_path_buf();
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if arg == "--repo-root" {
            root = PathBuf::from(take_flag_value(tool, "--repo-root", &mut iter)?);
        } else {
            return Err(OlangError::CliUsage {
                tool,
                message: format!("unexpected argument '{arg}'"),
            });
        }
    }
    Ok(root)
}

/// Parses optional `--repo-root <dir>` and `--target-dir <dir>` flags for `pre-commit-*` subcommands.
///
/// # Arguments
/// * `tool` - Subcommand name for diagnostics.
/// * `rest` - Remaining CLI tokens after the subcommand keyword.
/// * `default_root` - Fallback repository root path.
///
/// # Returns
/// Pair `(repo_root, optional_target_dir)`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on unknown flags or missing flag values.
fn parse_repo_and_target_dir(
    tool: &'static str,
    rest: &[String],
    default_root: &Path,
) -> OlangResult<(PathBuf, Option<PathBuf>)> {
    let mut repo_root = default_root.to_path_buf();
    let mut target_dir: Option<PathBuf> = None;
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if arg == "--repo-root" {
            repo_root = PathBuf::from(take_flag_value(tool, "--repo-root", &mut iter)?);
        } else if arg == "--target-dir" {
            target_dir = Some(PathBuf::from(take_flag_value(
                tool,
                "--target-dir",
                &mut iter,
            )?));
        } else {
            return Err(OlangError::CliUsage {
                tool,
                message: format!("unexpected argument '{arg}'"),
            });
        }
    }
    Ok((repo_root, target_dir))
}

/// Parses `"calibrate"` or `"compare"` into [`OracleRunMode`].
///
/// # Arguments
/// * `tool` - Subcommand name for diagnostics.
/// * `raw` - Mode string slice.
///
/// # Returns
/// Parsed [`OracleRunMode`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] for unrecognized mode names.
fn parse_oracle_mode(tool: &'static str, raw: &str) -> OlangResult<OracleRunMode> {
    match raw {
        "calibrate" => Ok(OracleRunMode::CalibrateBytecodeVsNative),
        "compare" => Ok(OracleRunMode::CompareOlangVsNative),
        other => Err(OlangError::CliUsage {
            tool,
            message: format!("expected --mode calibrate|compare, got '{other}'"),
        }),
    }
}

/// Parses `"oracle"` or `"fc1"` into [`ErrorCheckDriverMode`].
///
/// # Arguments
/// * `raw` - Mode string slice.
///
/// # Returns
/// Parsed [`ErrorCheckDriverMode`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] for unrecognized mode names.
fn parse_error_mode(raw: &str) -> OlangResult<ErrorCheckDriverMode> {
    match raw {
        "oracle" => Ok(ErrorCheckDriverMode::OracleOcamlc),
        "fc1" | "olang" => Ok(ErrorCheckDriverMode::OlangFc1),
        other => Err(OlangError::CliUsage {
            tool: "check-errors",
            message: format!("expected --mode oracle|fc1|olang, got '{other}'"),
        }),
    }
}

/// Parses `"exact"`, `"deterministic"`, `"unordered-lines"`, or `"exit-only"` into [`ConcurrencyOutputPolicy`].
///
/// # Arguments
/// * `raw` - Policy string slice.
///
/// # Returns
/// Parsed [`ConcurrencyOutputPolicy`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] for unrecognized policy names.
fn parse_output_policy(raw: &str) -> OlangResult<ConcurrencyOutputPolicy> {
    match raw {
        "exact" | "deterministic" => Ok(ConcurrencyOutputPolicy::DeterministicExact),
        "unordered-lines" => Ok(ConcurrencyOutputPolicy::UnorderedLineMultiset),
        "exit-only" => Ok(ConcurrencyOutputPolicy::ExitStatusOnly),
        other => Err(OlangError::CliUsage {
            tool: "diff-oracle",
            message: format!("expected --policy exact|unordered-lines|exit-only, got '{other}'"),
        }),
    }
}

/// Parses `"markdown"` or `"json"` into [`MatrixOutputFormat`].
///
/// # Arguments
/// * `raw` - Format string slice.
///
/// # Returns
/// Parsed [`MatrixOutputFormat`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] for unrecognized format names.
fn parse_matrix_format(raw: &str) -> OlangResult<MatrixOutputFormat> {
    match raw {
        "markdown" => Ok(MatrixOutputFormat::Markdown),
        "json" => Ok(MatrixOutputFormat::Json),
        other => Err(OlangError::CliUsage {
            tool: "matrix",
            message: format!("expected --format markdown|json, got '{other}'"),
        }),
    }
}

/// Parses `check-errors` flags (`--mode <oracle|fc1> [--compiler-bin <bin>] <file>`).
///
/// # Arguments
/// * `rest` - Tokens following `check-errors`.
///
/// # Returns
/// [`OlangTestCommand::CheckErrors`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `--mode` or `<file>` is missing or unknown flags appear.
fn parse_check_errors(rest: &[String]) -> OlangResult<OlangTestCommand> {
    let mut mode: Option<ErrorCheckDriverMode> = None;
    let mut compiler_bin: Option<PathBuf> = None;
    let mut source_path: Option<PathBuf> = None;
    let mut iter = rest.iter();

    while let Some(arg) = iter.next() {
        if arg == "--mode" {
            mode = Some(parse_error_mode(take_flag_value(
                "check-errors",
                "--mode",
                &mut iter,
            )?)?);
        } else if arg == "--compiler-bin" {
            compiler_bin = Some(PathBuf::from(take_flag_value(
                "check-errors",
                "--compiler-bin",
                &mut iter,
            )?));
        } else if !arg.starts_with('-') && source_path.is_none() {
            source_path = Some(PathBuf::from(arg));
        } else {
            return Err(OlangError::CliUsage {
                tool: "check-errors",
                message: format!("unexpected argument '{arg}'"),
            });
        }
    }

    let resolved_mode = mode.ok_or_else(|| OlangError::CliUsage {
        tool: "check-errors",
        message: String::from("missing required --mode oracle|fc1"),
    })?;
    let resolved_src = source_path.ok_or_else(|| OlangError::CliUsage {
        tool: "check-errors",
        message: String::from("missing input source path"),
    })?;
    Ok(OlangTestCommand::CheckErrors {
        mode: resolved_mode,
        source_path: resolved_src,
        compiler_bin,
    })
}

/// Parses `<source>` and optional `--fc1-bin <path>` for `check-symbols` or `check-cmi`.
///
/// # Arguments
/// * `tool` - `"check-symbols"` or `"check-cmi"`.
/// * `rest` - Tokens following the subcommand keyword.
///
/// # Returns
/// Pair `(source_path, optional_fc1_bin)`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `<source>` is missing or unknown flags appear.
fn parse_fc1_single_file(
    tool: &'static str,
    rest: &[String],
) -> OlangResult<(PathBuf, Option<PathBuf>)> {
    let mut fc1_bin: Option<PathBuf> = None;
    let mut source_path: Option<PathBuf> = None;
    let mut iter = rest.iter();

    while let Some(arg) = iter.next() {
        if arg == "--fc1-bin" {
            fc1_bin = Some(PathBuf::from(take_flag_value(
                tool,
                "--fc1-bin",
                &mut iter,
            )?));
        } else if !arg.starts_with('-') && source_path.is_none() {
            source_path = Some(PathBuf::from(arg));
        } else {
            return Err(OlangError::CliUsage {
                tool,
                message: format!("unexpected argument '{arg}'"),
            });
        }
    }

    let resolved_src = source_path.ok_or_else(|| OlangError::CliUsage {
        tool,
        message: String::from("missing input source path"),
    })?;
    Ok((resolved_src, fc1_bin))
}

/// Optional `WebAssembly` target and runtime overrides shared by `diff-oracle` and `fuzz-gen`.
#[derive(Default)]
struct WasmOracleCliFlags {
    /// Optional cross-compilation target triple (`--target`).
    target_triple: Option<TargetTriple>,
    /// Optional explicit `Wasmtime` CLI binary path (`--wasmtime-bin`).
    wasmtime_bin: Option<PathBuf>,
    /// Optional explicit `wasi-sdk` sysroot directory (`--wasi-sysroot`).
    wasi_sysroot: Option<PathBuf>,
}

/// Applies `--target`, `--wasmtime-bin`, and `--wasi-sysroot` flags onto `wasm_flags`.
///
/// # Arguments
/// * `tool` - Subcommand name (`"diff-oracle"` or `"fuzz-gen"`) for error reporting.
/// * `arg` - Current CLI argument token.
/// * `iter` - Remaining CLI argument iterator.
/// * `wasm_flags` - Mutable [`WasmOracleCliFlags`] accumulator.
///
/// # Returns
/// `Ok(true)` if `arg` was consumed, `Ok(false)` if not a `WebAssembly` target flag.
///
/// # Errors
/// Returns [`OlangError`] on missing flag values or invalid [`TargetTriple`] strings.
fn apply_wasm_oracle_flag<'a>(
    tool: &'static str,
    arg: &str,
    iter: &mut impl Iterator<Item = &'a String>,
    wasm_flags: &mut WasmOracleCliFlags,
) -> OlangResult<bool> {
    if arg == "--target" {
        let raw = take_flag_value(tool, "--target", iter)?;
        wasm_flags.target_triple = Some(TargetTriple::new(raw)?);
    } else if let Some(raw) = arg.strip_prefix("--target=") {
        wasm_flags.target_triple = Some(TargetTriple::new(raw)?);
    } else if arg == "--wasmtime-bin" {
        let raw = take_flag_value(tool, "--wasmtime-bin", iter)?;
        wasm_flags.wasmtime_bin = Some(PathBuf::from(raw));
    } else if let Some(raw) = arg.strip_prefix("--wasmtime-bin=") {
        wasm_flags.wasmtime_bin = Some(PathBuf::from(raw));
    } else if arg == "--wasi-sysroot" {
        let raw = take_flag_value(tool, "--wasi-sysroot", iter)?;
        wasm_flags.wasi_sysroot = Some(PathBuf::from(raw));
    } else if let Some(raw) = arg.strip_prefix("--wasi-sysroot=") {
        wasm_flags.wasi_sysroot = Some(PathBuf::from(raw));
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// Parses `diff-oracle` (`oracle`) flags (`--mode`, `--policy`, `--olang-bin`, `--target`, `<file.ml>`).
///
/// # Arguments
/// * `rest` - Tokens following `diff-oracle` or `oracle`.
///
/// # Returns
/// [`OlangTestCommand::DiffOracle`].
///
/// # Errors
/// Returns [`OlangError`] if required flags are missing, target triple is invalid, or `<file.ml>` is not `.ml`.
fn parse_diff_oracle(rest: &[String]) -> OlangResult<OlangTestCommand> {
    let mut mode = OracleRunMode::CalibrateBytecodeVsNative;
    let mut policy = ConcurrencyOutputPolicy::DeterministicExact;
    let mut olang_bin: Option<PathBuf> = None;
    let mut wasm_flags = WasmOracleCliFlags::default();
    let mut raw_src: Option<&str> = None;
    let mut iter = rest.iter();

    while let Some(arg) = iter.next() {
        if arg == "--mode" {
            mode = parse_oracle_mode(
                "diff-oracle",
                take_flag_value("diff-oracle", "--mode", &mut iter)?,
            )?;
        } else if arg == "--policy" {
            policy = parse_output_policy(take_flag_value("diff-oracle", "--policy", &mut iter)?)?;
        } else if arg == "--olang-bin" {
            olang_bin = Some(PathBuf::from(take_flag_value(
                "diff-oracle",
                "--olang-bin",
                &mut iter,
            )?));
        } else if apply_wasm_oracle_flag("diff-oracle", arg, &mut iter, &mut wasm_flags)? {
            // WebAssembly target flag applied.
        } else if !arg.starts_with('-') && raw_src.is_none() {
            raw_src = Some(arg.as_str());
        } else {
            return Err(OlangError::CliUsage {
                tool: "diff-oracle",
                message: format!("unexpected argument '{arg}'"),
            });
        }
    }

    let src_str = raw_src.ok_or_else(|| OlangError::CliUsage {
        tool: "diff-oracle",
        message: String::from("missing .ml input path"),
    })?;
    Ok(OlangTestCommand::DiffOracle {
        mode,
        policy,
        source_path: OcamlSourcePath::new(src_str)?,
        olang_bin,
        target_triple: wasm_flags.target_triple,
        wasmtime_bin: wasm_flags.wasmtime_bin,
        wasi_sysroot: wasm_flags.wasi_sysroot,
    })
}

/// Parses `corpus <fetch|verify|clean>` subcommands.
///
/// # Arguments
/// * `rest` - Tokens following `corpus`.
/// * `default_root` - Default repository root path.
///
/// # Returns
/// [`OlangTestCommand::Corpus`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on invalid action or flags.
fn parse_corpus(rest: &[String], default_root: &Path) -> OlangResult<OlangTestCommand> {
    let mut iter = rest.iter();
    let action = iter
        .next()
        .map(String::as_str)
        .ok_or_else(|| OlangError::CliUsage {
            tool: "corpus",
            message: String::from("expected subcommand 'fetch', 'verify', or 'clean'"),
        })?;

    let mut manifest_path = default_root.join("corpus").join("manifest.toml");
    let mut corpus_root = default_root.join("target").join("corpus");
    let mut suite_filter: Option<String> = None;

    while let Some(arg) = iter.next() {
        if arg == "--manifest" {
            manifest_path = PathBuf::from(take_flag_value("corpus", "--manifest", &mut iter)?);
        } else if arg == "--corpus-root" {
            corpus_root = PathBuf::from(take_flag_value("corpus", "--corpus-root", &mut iter)?);
        } else if arg == "--suite" {
            suite_filter = Some(take_flag_value("corpus", "--suite", &mut iter)?.to_owned());
        } else {
            return Err(OlangError::CliUsage {
                tool: "corpus",
                message: format!("unexpected argument '{arg}'"),
            });
        }
    }

    let sub = match action {
        "fetch" => CorpusSubcommand::Fetch {
            manifest_path,
            corpus_root,
            suite_filter,
        },
        "verify" => CorpusSubcommand::Verify {
            manifest_path,
            corpus_root,
            suite_filter,
        },
        "clean" => CorpusSubcommand::Clean { corpus_root },
        other => {
            return Err(OlangError::CliUsage {
                tool: "corpus",
                message: format!("expected 'fetch', 'verify', or 'clean', got '{other}'"),
            });
        }
    };
    Ok(OlangTestCommand::Corpus(sub))
}

/// Parses `fuzz-gen` flags (`--seed`, `--count`, `--out-dir`, `--mode`, `--four-way`, `--olang-bin`, `--target`).
///
/// # Arguments
/// * `rest` - Tokens following `fuzz-gen`.
///
/// # Returns
/// [`OlangTestCommand::FuzzGen`].
///
/// # Errors
/// Returns [`OlangError`] if required flags are missing, target triple is invalid, or numeric parsing fails.
fn parse_fuzz_gen(rest: &[String]) -> OlangResult<OlangTestCommand> {
    let mut seed: Option<DeterministicSeed> = None;
    let mut count: Option<usize> = None;
    let mut out_dir: Option<SandboxDirPath> = None;
    let mut mode = OracleRunMode::CalibrateBytecodeVsNative;
    let mut scope_flag = FuzzScopeFlag::TwoWay;
    let mut olang_bin: Option<PathBuf> = None;
    let mut wasm_flags = WasmOracleCliFlags::default();
    let mut iter = rest.iter();

    while let Some(arg) = iter.next() {
        if arg == "--seed" {
            let raw = take_flag_value("fuzz-gen", "--seed", &mut iter)?;
            let val = raw.parse::<u64>().map_err(|_| OlangError::CliUsage {
                tool: "fuzz-gen",
                message: format!("invalid --seed u64 '{raw}'"),
            })?;
            seed = Some(DeterministicSeed::new(val));
        } else if arg == "--count" {
            let raw = take_flag_value("fuzz-gen", "--count", &mut iter)?;
            let val = raw.parse::<usize>().map_err(|_| OlangError::CliUsage {
                tool: "fuzz-gen",
                message: format!("invalid --count usize '{raw}'"),
            })?;
            count = Some(val);
        } else if arg == "--out-dir" {
            let raw = take_flag_value("fuzz-gen", "--out-dir", &mut iter)?;
            out_dir = Some(SandboxDirPath::new(raw)?);
        } else if arg == "--mode" {
            mode = parse_oracle_mode(
                "fuzz-gen",
                take_flag_value("fuzz-gen", "--mode", &mut iter)?,
            )?;
        } else if arg == "--four-way" {
            scope_flag = FuzzScopeFlag::FourWay;
        } else if arg == "--olang-bin" {
            olang_bin = Some(PathBuf::from(take_flag_value(
                "fuzz-gen",
                "--olang-bin",
                &mut iter,
            )?));
        } else if apply_wasm_oracle_flag("fuzz-gen", arg, &mut iter, &mut wasm_flags)? {
            // WebAssembly target flag applied.
        } else {
            return Err(OlangError::CliUsage {
                tool: "fuzz-gen",
                message: format!("unexpected argument '{arg}'"),
            });
        }
    }

    let scope = match scope_flag {
        FuzzScopeFlag::TwoWay => FuzzEngineScope::TwoWay,
        FuzzScopeFlag::FourWay => {
            let wasm_triple = wasm_flags
                .target_triple
                .clone()
                .filter(TargetTriple::is_wasm)
                .ok_or_else(|| OlangError::CliUsage {
                    tool: "fuzz-gen",
                    message: String::from(
                        "--four-way requires a WebAssembly --target (e.g. wasm32-wasip1)",
                    ),
                })?;
            FuzzEngineScope::FourWay { wasm_triple }
        }
    };

    Ok(OlangTestCommand::FuzzGen {
        seed: seed.ok_or_else(|| OlangError::CliUsage {
            tool: "fuzz-gen",
            message: String::from("missing required --seed <u64>"),
        })?,
        count: count.ok_or_else(|| OlangError::CliUsage {
            tool: "fuzz-gen",
            message: String::from("missing required --count <usize>"),
        })?,
        out_dir: out_dir.ok_or_else(|| OlangError::CliUsage {
            tool: "fuzz-gen",
            message: String::from("missing required --out-dir <path>"),
        })?,
        mode,
        scope,
        olang_bin,
        target_triple: wasm_flags.target_triple,
        wasmtime_bin: wasm_flags.wasmtime_bin,
        wasi_sysroot: wasm_flags.wasi_sysroot,
    })
}

/// Parses `configure-lit`, `coverage-audit`, and `matrix` subcommand options.
///
/// # Arguments
/// * `head` - Subcommand identifier (`"configure-lit"`, `"coverage-audit"`, or `"matrix"`).
/// * `rest` - Remaining CLI tokens.
/// * `default_root` - Default repository root path.
///
/// # Returns
/// Parsed [`OlangTestCommand`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on invalid or missing flags.
fn parse_aux_subcommand(
    head: &str,
    rest: &[String],
    default_root: &Path,
) -> OlangResult<OlangTestCommand> {
    if head == "coverage-audit" {
        let mut summary: Option<PathBuf> = None;
        let mut iter = rest.iter();
        while let Some(arg) = iter.next() {
            if arg == "--summary-json" {
                summary = Some(PathBuf::from(take_flag_value(
                    "coverage-audit",
                    "--summary-json",
                    &mut iter,
                )?));
            } else {
                return Err(OlangError::CliUsage {
                    tool: "coverage-audit",
                    message: format!("unexpected argument '{arg}'"),
                });
            }
        }
        return Ok(OlangTestCommand::CoverageAudit {
            summary_json: summary.ok_or_else(|| OlangError::CliUsage {
                tool: "coverage-audit",
                message: String::from("missing required --summary-json <path>"),
            })?,
        });
    }

    if head == "configure-lit" {
        let mut repo_root = default_root.to_path_buf();
        let mut filecheck_bin: Option<PathBuf> = None;
        let mut iter = rest.iter();
        while let Some(arg) = iter.next() {
            if arg == "--repo-root" {
                repo_root =
                    PathBuf::from(take_flag_value("configure-lit", "--repo-root", &mut iter)?);
            } else if arg == "--filecheck-bin" {
                filecheck_bin = Some(PathBuf::from(take_flag_value(
                    "configure-lit",
                    "--filecheck-bin",
                    &mut iter,
                )?));
            } else {
                return Err(OlangError::CliUsage {
                    tool: "configure-lit",
                    message: format!("unexpected argument '{arg}'"),
                });
            }
        }
        return Ok(OlangTestCommand::ConfigureLit {
            repo_root,
            filecheck_bin,
        });
    }

    let mut repo_root = default_root.to_path_buf();
    let mut format = MatrixOutputFormat::Markdown;
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if arg == "--repo-root" {
            repo_root = PathBuf::from(take_flag_value("matrix", "--repo-root", &mut iter)?);
        } else if arg == "--format" {
            format = parse_matrix_format(take_flag_value("matrix", "--format", &mut iter)?)?;
        } else {
            return Err(OlangError::CliUsage {
                tool: "matrix",
                message: format!("unexpected argument '{arg}'"),
            });
        }
    }
    Ok(OlangTestCommand::Matrix { repo_root, format })
}

/// Parses `test-shield` flags (`[--repo-root <dir>] [--summary-json <path>]`).
///
/// # Arguments
/// * `rest` - Tokens following `test-shield`.
/// * `default_root` - Default repository root path when `--repo-root` is omitted.
///
/// # Returns
/// [`OlangTestCommand::TestShield`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on invalid or incomplete flags.
fn parse_test_shield(rest: &[String], default_root: &Path) -> OlangResult<OlangTestCommand> {
    let mut repo_root = default_root.to_path_buf();
    let mut summary_override: Option<PathBuf> = None;
    let mut iter = rest.iter();

    while let Some(arg) = iter.next() {
        if arg == "--repo-root" {
            repo_root = PathBuf::from(take_flag_value("test-shield", "--repo-root", &mut iter)?);
        } else if arg == "--summary-json" {
            summary_override = Some(PathBuf::from(take_flag_value(
                "test-shield",
                "--summary-json",
                &mut iter,
            )?));
        } else {
            return Err(OlangError::CliUsage {
                tool: "test-shield",
                message: format!("unexpected argument '{arg}'"),
            });
        }
    }

    let summary_json =
        summary_override.unwrap_or_else(|| repo_root.join("target").join("llvm-cov-summary.json"));
    Ok(OlangTestCommand::TestShield {
        repo_root,
        summary_json,
    })
}

/// Parses a non-negative `u32` flag value for `benchmark`.
///
/// # Arguments
/// * `flag` - Flag name (`"--warmup"` or `"--runs"`).
/// * `raw` - Raw string token.
///
/// # Returns
/// Parsed `u32` integer.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `raw` is not a valid `u32`.
fn parse_benchmark_u32(flag: &str, raw: &str) -> OlangResult<u32> {
    raw.parse::<u32>().map_err(|_| OlangError::CliUsage {
        tool: "benchmark",
        message: format!("invalid {flag} u32 '{raw}'"),
    })
}

/// Consumes a benchmark path flag value and wraps it as `Some(PathBuf)`.
///
/// # Arguments
/// * `flag` - Benchmark CLI flag name.
/// * `iter` - Remaining CLI argument iterator.
///
/// # Returns
/// `Some(PathBuf)` parsed from the next CLI token.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `iter` is exhausted.
fn take_benchmark_opt_path<'a>(
    flag: &str,
    iter: &mut impl Iterator<Item = &'a String>,
) -> OlangResult<Option<PathBuf>> {
    Ok(Some(PathBuf::from(take_flag_value(
        "benchmark",
        flag,
        iter,
    )?)))
}

/// Parses `benchmark` CLI flags into [`OlangTestCommand::Benchmark`].
///
/// # Arguments
/// * `rest` - CLI tokens following `benchmark`.
/// * `default_root` - Default repository root path.
///
/// # Returns
/// Validated [`OlangTestCommand::Benchmark`].
///
/// # Errors
/// Returns [`OlangError`] on unknown flags, missing flag values, invalid integers, or `--runs 0`.
fn parse_benchmark(rest: &[String], default_root: &Path) -> OlangResult<OlangTestCommand> {
    let mut suite_dir = default_root.join("benchmarks").join("suite");
    let mut markdown_out = default_root.join("BENCHMARKS.md");
    let mut work_dir_raw: Option<PathBuf> = None;
    let mut warmup_runs: u32 = 2;
    let mut measured_runs: u32 = 7;
    let mut suite_filter: Option<String> = None;
    let mut mode = BenchmarkSuiteMode::HostNative;
    let mut olang_bin: Option<PathBuf> = None;
    let mut ocamlopt_bin: Option<PathBuf> = None;
    let mut hyperfine_bin: Option<PathBuf> = None;
    let mut wasmtime_bin: Option<PathBuf> = None;
    let mut iter = rest.iter();

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--suite-dir" => {
                suite_dir = PathBuf::from(take_flag_value("benchmark", "--suite-dir", &mut iter)?);
            }
            "--markdown-out" => {
                markdown_out =
                    PathBuf::from(take_flag_value("benchmark", "--markdown-out", &mut iter)?);
            }
            "--work-dir" => work_dir_raw = take_benchmark_opt_path("--work-dir", &mut iter)?,
            "--warmup" => {
                let raw = take_flag_value("benchmark", "--warmup", &mut iter)?;
                warmup_runs = parse_benchmark_u32("--warmup", raw)?;
            }
            "--runs" => {
                let raw = take_flag_value("benchmark", "--runs", &mut iter)?;
                measured_runs = parse_benchmark_u32("--runs", raw)?;
            }
            "--filter" => {
                suite_filter =
                    Some(take_flag_value("benchmark", "--filter", &mut iter)?.to_owned());
            }
            "--wasm" => mode = BenchmarkSuiteMode::WasmWasi,
            "--olang-bin" => olang_bin = take_benchmark_opt_path("--olang-bin", &mut iter)?,
            "--ocamlopt-bin" => {
                ocamlopt_bin = take_benchmark_opt_path("--ocamlopt-bin", &mut iter)?;
            }
            "--hyperfine-bin" => {
                hyperfine_bin = take_benchmark_opt_path("--hyperfine-bin", &mut iter)?;
            }
            "--wasmtime-bin" => {
                wasmtime_bin = take_benchmark_opt_path("--wasmtime-bin", &mut iter)?;
            }
            other => {
                return Err(OlangError::CliUsage {
                    tool: "benchmark",
                    message: format!("unexpected argument '{other}'"),
                });
            }
        }
    }

    let work_dir = SandboxDirPath::new(
        work_dir_raw.unwrap_or_else(|| default_root.join("target").join("benchmarks-work")),
    )?;
    if measured_runs == 0 {
        return Err(OlangError::CliUsage {
            tool: "benchmark",
            message: String::from("--runs must be >= 1"),
        });
    }

    Ok(OlangTestCommand::Benchmark(BenchmarkCliArgs {
        suite_dir,
        markdown_out,
        work_dir,
        warmup_runs,
        measured_runs,
        suite_filter,
        mode,
        olang_bin,
        ocamlopt_bin,
        hyperfine_bin,
        wasmtime_bin,
    }))
}

impl OlangTestCommand {
    /// Parses CLI arguments (excluding `argv[0]`) into a strongly typed [`OlangTestCommand`].
    ///
    /// # Arguments
    /// * `raw_args` - Slice of argument strings after the executable name.
    /// * `default_repo_root` - Default repository root path used when `--repo-root` is omitted.
    ///
    /// # Returns
    /// Validated [`OlangTestCommand`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if arguments are empty, malformed, or contain unknown flags.
    pub fn parse(raw_args: &[String], default_repo_root: &Path) -> OlangResult<Self> {
        let Some((head, rest)) = raw_args.split_first() else {
            return Err(OlangError::CliUsage {
                tool: "olang-test",
                message: String::from("missing subcommand"),
            });
        };

        match head.as_str() {
            "--version" => Ok(Self::Version),
            "spdx-audit" => Ok(Self::SpdxAudit {
                repo_root: parse_repo_root_only("spdx-audit", rest, default_repo_root)?,
            }),
            "hygiene-audit" | "code-hygiene-audit" => Ok(Self::HygieneAudit {
                repo_root: parse_repo_root_only("hygiene-audit", rest, default_repo_root)?,
            }),
            "doc-audit" => Ok(Self::DocAudit {
                repo_root: parse_repo_root_only("doc-audit", rest, default_repo_root)?,
            }),
            "doc-shield" => Ok(Self::DocShield {
                repo_root: parse_repo_root_only("doc-shield", rest, default_repo_root)?,
            }),
            "test-shield" => parse_test_shield(rest, default_repo_root),
            "pre-commit-lint" => Ok(Self::PreCommitLint {
                repo_root: parse_repo_root_only("pre-commit-lint", rest, default_repo_root)?,
            }),
            "pre-commit-coverage" => {
                let (repo_root, target_dir) =
                    parse_repo_and_target_dir("pre-commit-coverage", rest, default_repo_root)?;
                Ok(Self::PreCommitCoverage {
                    repo_root,
                    target_dir,
                })
            }
            "pre-commit-test-shield" => {
                let (repo_root, target_dir) =
                    parse_repo_and_target_dir("pre-commit-test-shield", rest, default_repo_root)?;
                Ok(Self::PreCommitTestShield {
                    repo_root,
                    target_dir,
                })
            }
            "pre-commit-all" => {
                let (repo_root, target_dir) =
                    parse_repo_and_target_dir("pre-commit-all", rest, default_repo_root)?;
                Ok(Self::PreCommitAll {
                    repo_root,
                    target_dir,
                })
            }
            "coverage-audit" | "configure-lit" | "matrix" => {
                parse_aux_subcommand(head.as_str(), rest, default_repo_root)
            }
            "check-errors" => parse_check_errors(rest),
            "check-symbols" => {
                let (source_path, fc1_bin) = parse_fc1_single_file("check-symbols", rest)?;
                Ok(Self::CheckSymbols {
                    source_path,
                    fc1_bin,
                })
            }
            "check-cmi" => {
                let (source_path, fc1_bin) = parse_fc1_single_file("check-cmi", rest)?;
                Ok(Self::CheckCmi {
                    source_path,
                    fc1_bin,
                })
            }
            "diff-oracle" | "oracle" => parse_diff_oracle(rest),
            "corpus" => parse_corpus(rest, default_repo_root),
            "fuzz-gen" => parse_fuzz_gen(rest),
            "benchmark" => parse_benchmark(rest, default_repo_root),
            other => Err(OlangError::CliUsage {
                tool: "olang-test",
                message: format!("unknown subcommand '{other}'"),
            }),
        }
    }
}
