// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Black-box OCaml 5.x differential oracle (`ocamlc.opt` / `ocamlopt.opt` vs `olang`).
//!
//! Invokes reference OCaml 5 compilers exclusively as external subprocesses inside
//! isolated temporary sandboxes, normalizing paths/CRLF and enforcing behavioral parity.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_lit_tools::comment_lexer::extract_top_level_comments;
use olang_ports::{
    fs::FsPort,
    process::{CommandSpec, ProcessPort, merge_essential_host_env_from},
};
use olang_types::{
    modes::{ConcurrencyOutputPolicy, OracleRunMode, ProcessExitCode, TimeoutMillis},
    paths::{OcamlSourcePath, SandboxDirPath},
};

/// Paths to the black-box OCaml 5 reference compilers and optional `olang` native compiler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OracleToolchain {
    /// Path to `ocamlc.opt` 5.x bytecode compiler.
    pub ocamlc_bin: PathBuf,
    /// Path to `ocamlopt.opt` 5.x native compiler.
    pub ocamlopt_bin: PathBuf,
    /// Optional path to `olang` native compiler (required in `CompareOlangVsNative` mode).
    pub olang_bin: Option<PathBuf>,
}

impl OracleToolchain {
    /// Probes `-version` on both `ocamlc.opt` and `ocamlopt.opt`, requiring matching OCaml `5.x`.
    ///
    /// # Arguments
    /// * `runner` - [`ProcessPort`] used to execute `<compiler> -version`.
    ///
    /// # Returns
    /// Verified OCaml `5.x` version string (e.g. `"5.5.2"`).
    ///
    /// # Errors
    /// Returns [`OlangError::OracleCalibrationFailure`] if either binary fails, mismatches, or is not `5.x`.
    pub fn verify_ocaml5(&self, runner: &dyn ProcessPort) -> OlangResult<String> {
        let byte_ver = query_compiler_version(&self.ocamlc_bin, runner)?;
        let nat_ver = query_compiler_version(&self.ocamlopt_bin, runner)?;
        if byte_ver != nat_ver || !nat_ver.starts_with("5.") {
            return Err(OlangError::OracleCalibrationFailure {
                test_path: self.ocamlopt_bin.clone(),
                details: format!(
                    "expected matching OCaml 5.x compilers, got ocamlc='{byte_ver}' vs ocamlopt='{nat_ver}'"
                ),
            });
        }
        Ok(nat_ver)
    }
}

/// Additional macOS SDK, Windows MSVC, opam switch, and LLVM/MLIR 23 environment keys forwarded to compilers.
pub const TOOLCHAIN_PASSTHROUGH_ENV_KEYS: [&str; 26] = [
    "HOME",
    "TMPDIR",
    "SDKROOT",
    "DEVELOPER_DIR",
    "USERPROFILE",
    "LOCALAPPDATA",
    "APPDATA",
    "INCLUDE",
    "LIB",
    "LIBPATH",
    "VCINSTALLDIR",
    "VCToolsInstallDir",
    "WindowsSdkDir",
    "WindowsSDKVersion",
    "UniversalCRTSdkDir",
    "UCRTVersion",
    "ProgramFiles",
    "ProgramFiles(x86)",
    "PROCESSOR_ARCHITECTURE",
    "FLEXDIR",
    "FLEXLINKFLAGS",
    "OCAMLLIB",
    "CAML_LD_LIBRARY_PATH",
    "MLIR_SYS_230_PREFIX",
    "TABLEGEN_230_PREFIX",
    "LIBCLANG_PATH",
];

/// Merges essential OS, macOS SDK, Windows MSVC, and LLVM/MLIR toolchain variables from `host_vars`.
///
/// Matches keys case-insensitively and preserves any entry already populated in `target`.
///
/// # Arguments
/// * `target` - Subprocess environment map being prepared.
/// * `host_vars` - Slice of `(key, value)` environment pairs to backfill from.
pub fn merge_toolchain_env_from(
    target: &mut BTreeMap<String, String>,
    host_vars: &[(String, String)],
) {
    merge_essential_host_env_from(target, host_vars);
    for (key, val) in host_vars {
        let is_toolchain = TOOLCHAIN_PASSTHROUGH_ENV_KEYS
            .iter()
            .any(|cand| cand.eq_ignore_ascii_case(key));
        let already_present = target
            .keys()
            .any(|existing| existing.eq_ignore_ascii_case(key));
        if is_toolchain && !already_present {
            target.insert(key.clone(), val.clone());
        }
    }
}

/// Builds a sanitized subprocess environment forwarding OS, SDK, LLVM/MLIR, and MSVC toolchain variables.
///
/// Sets `OCAMLRUNPARAM=b=0` for deterministic backtrace suppression while preserving `PATH`,
/// Windows `SystemRoot` / `TEMP` / `INCLUDE` / `LIB`, and macOS `SDKROOT` / `DEVELOPER_DIR`.
///
/// # Returns
/// Sanitized environment variable map for compiler, oracle, and benchmark subprocesses.
#[must_use]
pub fn build_toolchain_subprocess_env() -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    env.insert(String::from("OCAMLRUNPARAM"), String::from("b=0"));
    let host_vars: Vec<(String, String)> = std::env::vars().collect();
    merge_toolchain_env_from(&mut env, &host_vars);
    env
}

/// Runs `<compiler> -version` and returns the trimmed stdout version string.
///
/// # Arguments
/// * `binary` - Compiler binary path.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Trimmed version string.
///
/// # Errors
/// Returns [`OlangError::OracleCalibrationFailure`] on non-zero exit or UTF-8 failure.
fn query_compiler_version(binary: &Path, runner: &dyn ProcessPort) -> OlangResult<String> {
    let spec = CommandSpec {
        binary: binary.to_path_buf(),
        args: vec![OsString::from("-version")],
        working_dir: None,
        env: build_toolchain_subprocess_env(),
        timeout: TimeoutMillis::TEN_SECONDS,
    };
    let out = runner.run_command(&spec)?;
    if !out.exit_code.is_success() {
        return Err(OlangError::OracleCalibrationFailure {
            test_path: binary.to_path_buf(),
            details: format!("-version exited with code {}", out.exit_code.raw_code()),
        });
    }
    Ok(out.stdout_utf8()?.trim().to_owned())
}

/// Normalized execution outcome of a compiled OCaml test program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NormalizedExecution {
    /// Process exit status code.
    pub exit_code: ProcessExitCode,
    /// Sandbox-stripped, LF-normalized standard output.
    pub stdout: String,
    /// Sandbox-stripped, LF-normalized standard error.
    pub stderr: String,
}

/// Replaces exact, forward-slash, and backslash forms of `path` in `text` with `<sandbox>`.
///
/// # Arguments
/// * `text` - Input text to scrub.
/// * `path` - Sandbox directory path to redact.
///
/// # Returns
/// Scrubbed string.
fn scrub_path_variants(text: &str, path: &Path) -> String {
    let sb_str = path.display().to_string();
    let sb_fwd = sb_str.replace('\\', "/");
    let sb_back = sb_str.replace('/', "\\");
    text.replace(&sb_str, "<sandbox>")
        .replace(&sb_fwd, "<sandbox>")
        .replace(&sb_back, "<sandbox>")
}

/// Normalizes CRLF line endings to LF and replaces forward-slash and backslash `sandbox` paths with `<sandbox>`.
///
/// # Arguments
/// * `raw` - Raw captured text stream.
/// * `sandbox` - Sandbox directory whose ephemeral path prefix is scrubbed.
///
/// # Returns
/// Deterministic normalized text string.
#[must_use]
pub fn normalize_stream(raw: &str, sandbox: &SandboxDirPath) -> String {
    let crlf = String::from_utf8_lossy(&[0x0D_u8, 0x0A_u8]);
    let lf = String::from_utf8_lossy(&[0x0A_u8]);
    let lf_norm = raw.replace(crlf.as_ref(), lf.as_ref());
    scrub_path_variants(&lf_norm, sandbox.as_path())
}

/// Resolves `dir` against `cwd` when `dir` is unrooted so child `current_dir` execution paths stay valid.
///
/// Treats both OS-native absolute paths (`C:\...`, `/...`) and rooted virtual filesystem paths (`/cal/...`)
/// as already anchored via [`Path::has_root`].
///
/// # Arguments
/// * `dir` - Directory path (rooted/absolute or relative).
/// * `cwd` - Host working directory used as base for relative paths.
///
/// # Returns
/// Anchored [`PathBuf`].
#[must_use]
pub fn absolutize_dir_with_cwd(dir: &Path, cwd: &Path) -> PathBuf {
    if dir.has_root() {
        dir.to_path_buf()
    } else {
        cwd.join(dir)
    }
}

/// Resolves multi-component unrooted executable paths against `cwd` while preserving bare `PATH` tool names.
///
/// # Arguments
/// * `binary` - Executable path or bare command name (such as `"ocamlopt.opt"` or `"./target/release/olang"`).
/// * `cwd` - Host working directory used as base for multi-component relative paths.
///
/// # Returns
/// Resolved executable [`PathBuf`].
#[must_use]
pub fn absolutize_binary_with_cwd(binary: &Path, cwd: &Path) -> PathBuf {
    if !binary.has_root() && binary.components().count() > 1 {
        cwd.join(binary)
    } else {
        binary.to_path_buf()
    }
}

/// Compares two [`NormalizedExecution`] records according to `policy`.
///
/// # Arguments
/// * `policy` - [`ConcurrencyOutputPolicy`] governing stdout comparison.
/// * `left` - First execution outcome.
/// * `right` - Second execution outcome.
///
/// # Returns
/// `true` if `left` and `right` are equivalent under `policy`.
#[must_use]
pub fn executions_equivalent(
    policy: ConcurrencyOutputPolicy,
    left: &NormalizedExecution,
    right: &NormalizedExecution,
) -> bool {
    if left.exit_code != right.exit_code {
        return false;
    }
    match policy {
        ConcurrencyOutputPolicy::ExitStatusOnly => true,
        ConcurrencyOutputPolicy::DeterministicExact => {
            left.stdout == right.stdout && left.stderr == right.stderr
        }
        ConcurrencyOutputPolicy::UnorderedLineMultiset => {
            let mut l_lines: Vec<&str> = left.stdout.lines().collect();
            let mut r_lines: Vec<&str> = right.stdout.lines().collect();
            l_lines.sort_unstable();
            r_lines.sort_unstable();
            l_lines == r_lines && left.stderr == right.stderr
        }
    }
}

/// Inline test metadata extracted from `(* C-STUBS: ... *)`, `(* EXPECT-EXIT: ... *)`, etc.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TestHeaderDirectives {
    /// Relative paths (from test parent dir) to C FFI `.c` source files to compile & link.
    pub c_stubs: Vec<PathBuf>,
    /// Expected process exit status code (defaults to `0`).
    pub expected_exit: ProcessExitCode,
    /// Required substrings that must appear in normalized stdout.
    pub expected_stdout_substrings: Vec<String>,
}

/// Extracts `C-STUBS:`, `EXPECT-EXIT:`, and `EXPECT-STDOUT:` directives from top-level comments.
///
/// # Arguments
/// * `file` - Test `.ml` path.
/// * `source` - UTF-8 OCaml source text.
///
/// # Returns
/// Parsed [`TestHeaderDirectives`].
///
/// # Errors
/// Returns [`OlangError::DirectiveSyntax`] on malformed comments or invalid `EXPECT-EXIT` integers.
pub fn parse_test_directives(file: &Path, source: &str) -> OlangResult<TestHeaderDirectives> {
    let comments = extract_top_level_comments(file, source)?;
    let mut c_stubs = Vec::new();
    let mut expected_exit = ProcessExitCode::new(0);
    let mut expected_stdout_substrings = Vec::new();

    for comment in comments {
        let trimmed = comment.body.trim();
        if let Some(stubs_raw) = trimmed.strip_prefix("C-STUBS:") {
            for entry in stubs_raw.split_whitespace() {
                c_stubs.push(PathBuf::from(entry));
            }
        } else if let Some(exit_raw) = trimmed.strip_prefix("EXPECT-EXIT:") {
            let code: i32 = exit_raw
                .trim()
                .parse()
                .map_err(|_| OlangError::DirectiveSyntax {
                    file: file.to_path_buf(),
                    line: comment.start_line.get(),
                    raw_text: trimmed.to_owned(),
                })?;
            expected_exit = ProcessExitCode::new(code);
        } else if let Some(out_raw) = trimmed.strip_prefix("EXPECT-STDOUT:") {
            expected_stdout_substrings.push(out_raw.trim().to_owned());
        }
    }

    Ok(TestHeaderDirectives {
        c_stubs,
        expected_exit,
        expected_stdout_substrings,
    })
}

/// Compiles staged OCaml/C inputs into `exe_name` inside `sandbox` and executes the resulting binary.
///
/// # Arguments
/// * `compiler_bin` - Compiler executable (`ocamlc.opt`, `ocamlopt.opt`, or `olang`).
/// * `extra_flags` - Extra compiler flags (e.g. `["-custom"]` for bytecode C FFI).
/// * `staged_inputs` - Staged `.c` and `.ml` filenames relative to `sandbox`.
/// * `exe_name` - Output executable filename inside `sandbox`.
/// * `sandbox` - Isolated sandbox directory.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// [`NormalizedExecution`] of the compiled binary.
///
/// # Errors
/// Returns [`OlangError::ProcessNonZeroExit`] if compilation fails or [`OlangError`] on run failure.
fn compile_and_execute(
    compiler_bin: &Path,
    extra_flags: &[&str],
    staged_inputs: &[OsString],
    exe_name: &str,
    sandbox: &SandboxDirPath,
    runner: &dyn ProcessPort,
) -> OlangResult<NormalizedExecution> {
    let mut compile_args: Vec<OsString> = extra_flags.iter().map(OsString::from).collect();
    compile_args.extend(staged_inputs.iter().cloned());
    compile_args.push(OsString::from("-o"));
    compile_args.push(OsString::from(exe_name));

    let host_cwd = std::env::current_dir().unwrap_or_default();
    let abs_compiler = absolutize_binary_with_cwd(compiler_bin, &host_cwd);
    let abs_sandbox = absolutize_dir_with_cwd(sandbox.as_path(), &host_cwd);
    let env = build_toolchain_subprocess_env();
    let compile_spec = CommandSpec {
        binary: abs_compiler,
        args: compile_args,
        working_dir: Some(sandbox.clone()),
        env: env.clone(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    let compile_out = runner.run_command(&compile_spec)?;
    if !compile_out.exit_code.is_success() {
        return Err(OlangError::ProcessNonZeroExit {
            binary: compiler_bin.to_path_buf(),
            exit_code: compile_out.exit_code.raw_code(),
            stderr: compile_out.stderr_utf8()?,
        });
    }

    let run_spec = CommandSpec {
        binary: abs_sandbox.join(exe_name),
        args: Vec::new(),
        working_dir: Some(sandbox.clone()),
        env,
        timeout: TimeoutMillis::THIRTY_SECONDS,
    };
    let run_out = runner.run_command(&run_spec)?;
    let stdout_scrubbed = scrub_path_variants(
        &normalize_stream(&run_out.stdout_utf8()?, sandbox),
        &abs_sandbox,
    );
    let stderr_scrubbed = scrub_path_variants(
        &normalize_stream(&run_out.stderr_utf8()?, sandbox),
        &abs_sandbox,
    );
    Ok(NormalizedExecution {
        exit_code: run_out.exit_code,
        stdout: stdout_scrubbed,
        stderr: stderr_scrubbed,
    })
}

/// Stages `<test.ml>` and any referenced `C-STUBS` files into `sandbox`.
///
/// # Arguments
/// * `test_path` - Source `.ml` test file path.
/// * `source` - Already-read `.ml` source text.
/// * `c_stubs` - Relative `.c` stub paths declared in `C-STUBS:`.
/// * `sandbox` - Destination isolated sandbox directory.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Ordered list of staged filenames (`.c` stubs followed by `<test.ml>`) inside `sandbox`.
///
/// # Errors
/// Returns [`OlangError::Io`] if directory creation or file copying fails.
fn stage_test_inputs(
    test_path: &Path,
    source: &str,
    c_stubs: &[PathBuf],
    sandbox: &SandboxDirPath,
    fs: &dyn FsPort,
) -> OlangResult<Vec<OsString>> {
    fs.create_dir_all(sandbox.as_path())?;
    let default_parent = Path::new(".");
    let parent = test_path.parent().unwrap_or(default_parent);
    let mut staged = Vec::new();

    for stub_rel in c_stubs {
        let src_stub = parent.join(stub_rel);
        let bytes = fs.read_bytes(&src_stub)?;
        let stub_name = stub_rel
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("stub.c");
        fs.write_bytes(&sandbox.as_path().join(stub_name), &bytes)?;
        staged.push(OsString::from(stub_name));
    }

    let ml_name = test_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("test.ml");
    fs.write_bytes(&sandbox.as_path().join(ml_name), source.as_bytes())?;
    staged.push(OsString::from(ml_name));
    Ok(staged)
}

/// Runs the black-box differential oracle in either `CalibrateBytecodeVsNative` or `CompareOlangVsNative` mode.
///
/// # Arguments
/// * `test_path` - Validated `.ml` conformance test path.
/// * `mode` - [`OracleRunMode`] (`CalibrateBytecodeVsNative` or `CompareOlangVsNative`).
/// * `policy` - [`ConcurrencyOutputPolicy`] governing stdout comparison.
/// * `toolchain` - Reference OCaml 5 and optional `olang` binary paths.
/// * `sandbox` - Isolated temporary sandbox directory.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Verified [`NormalizedExecution`] from the native reference execution.
///
/// # Errors
/// Returns [`OlangError::OracleCalibrationFailure`], [`OlangError::OracleComparisonMismatch`], or I/O/process errors.
pub fn run_diff_oracle(
    test_path: &OcamlSourcePath,
    mode: OracleRunMode,
    policy: ConcurrencyOutputPolicy,
    toolchain: &OracleToolchain,
    sandbox: &SandboxDirPath,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<NormalizedExecution> {
    let raw_path = test_path.as_path();
    let source = fs.read_to_string(raw_path)?;
    let directives = parse_test_directives(raw_path, &source)?;
    let staged = stage_test_inputs(raw_path, &source, &directives.c_stubs, sandbox, fs)?;

    let result = match mode {
        OracleRunMode::CalibrateBytecodeVsNative => {
            let byte_flags: &[&str] = if directives.c_stubs.is_empty() {
                &[]
            } else {
                &["-custom"]
            };
            let byte_exec = compile_and_execute(
                &toolchain.ocamlc_bin,
                byte_flags,
                &staged,
                "byte.exe",
                sandbox,
                runner,
            )?;
            let nat_exec = compile_and_execute(
                &toolchain.ocamlopt_bin,
                &[],
                &staged,
                "nat.exe",
                sandbox,
                runner,
            )?;
            verify_calibration(raw_path, policy, &directives, &byte_exec, nat_exec)
        }
        OracleRunMode::CompareOlangVsNative => {
            let Some(olang_bin) = &toolchain.olang_bin else {
                let _ = fs.remove_dir_all(sandbox.as_path());
                return Err(OlangError::CliUsage {
                    tool: "diff-oracle",
                    message: String::from("--olang-bin is required in --mode compare"),
                });
            };
            let nat_exec = compile_and_execute(
                &toolchain.ocamlopt_bin,
                &[],
                &staged,
                "nat.exe",
                sandbox,
                runner,
            )?;
            let olang_exec =
                compile_and_execute(olang_bin, &[], &staged, "olang.exe", sandbox, runner)?;
            if !executions_equivalent(policy, &olang_exec, &nat_exec) {
                let _ = fs.remove_dir_all(sandbox.as_path());
                return Err(OlangError::OracleComparisonMismatch {
                    test_path: raw_path.to_path_buf(),
                    details: format!("olang={olang_exec:?} vs ocamlopt={nat_exec:?}"),
                });
            }
            Ok(nat_exec)
        }
    };

    let _ = fs.remove_dir_all(sandbox.as_path());
    result
}

/// Checks bytecode-vs-native equivalence plus `EXPECT-EXIT` and `EXPECT-STDOUT` assertions.
///
/// # Arguments
/// * `test_path` - Path to the `.ml` test for error reporting.
/// * `policy` - [`ConcurrencyOutputPolicy`].
/// * `directives` - Parsed [`TestHeaderDirectives`].
/// * `byte_exec` - Bytecode execution outcome.
/// * `nat_exec` - Native execution outcome.
///
/// # Returns
/// Verified `nat_exec` on full parity.
///
/// # Errors
/// Returns [`OlangError::OracleCalibrationFailure`] on any divergence or unmet expectation.
fn verify_calibration(
    test_path: &Path,
    policy: ConcurrencyOutputPolicy,
    directives: &TestHeaderDirectives,
    byte_exec: &NormalizedExecution,
    nat_exec: NormalizedExecution,
) -> OlangResult<NormalizedExecution> {
    if !executions_equivalent(policy, byte_exec, &nat_exec) {
        return Err(OlangError::OracleCalibrationFailure {
            test_path: test_path.to_path_buf(),
            details: format!("bytecode={byte_exec:?} vs native={nat_exec:?}"),
        });
    }
    if nat_exec.exit_code != directives.expected_exit {
        return Err(OlangError::OracleCalibrationFailure {
            test_path: test_path.to_path_buf(),
            details: format!(
                "expected exit code {}, observed {}",
                directives.expected_exit.raw_code(),
                nat_exec.exit_code.raw_code()
            ),
        });
    }
    for needle in &directives.expected_stdout_substrings {
        if !nat_exec.stdout.contains(needle) {
            return Err(OlangError::OracleCalibrationFailure {
                test_path: test_path.to_path_buf(),
                details: format!(
                    "expected stdout to contain '{needle}', observed '{}'",
                    nat_exec.stdout
                ),
            });
        }
    }
    Ok(nat_exec)
}
