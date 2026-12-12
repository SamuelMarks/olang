// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Black-box OCaml 5.x differential oracle (`ocamlc.opt` / `ocamlopt.opt` vs `olang` native & `Wasmtime`).
//!
//! Invokes reference OCaml 5 compilers and `olang` (either directly on the host OS or cross-compiled
//! to `WebAssembly` and executed under `Wasmtime`) inside isolated temporary sandboxes, normalizing
//! paths/CRLF and enforcing byte-for-byte behavioral parity.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_lit_tools::comment_lexer::extract_top_level_comments;
use olang_ports::{
    fs::FsPort,
    process::{CommandOutput, CommandSpec, ProcessPort, merge_essential_host_env_from},
};
use olang_types::{
    compiler::{TargetAbiEnv, TargetTriple},
    modes::{ConcurrencyOutputPolicy, OracleRunMode, ProcessExitCode, TimeoutMillis},
    paths::{OcamlSourcePath, SandboxDirPath},
};

/// Candidate execution target mode for `olang` in `CompareOlangVsNative` differential oracle runs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum OracleTargetMode {
    /// Compile and execute native host binaries directly (`olang.exe`).
    #[default]
    HostNative,
    /// Cross-compile to a WASI `WebAssembly` module (`olang_out.wasm`) and execute under `Wasmtime`.
    WasmWasi {
        /// Validated `WebAssembly` target triple (e.g. `wasm32-wasip1` or `wasm32-wasip1-threads`).
        triple: TargetTriple,
        /// Path to the `wasmtime` CLI executable.
        wasmtime_bin: PathBuf,
        /// Optional explicit `wasi-sdk` sysroot directory passed as `--wasi-sysroot=<dir>`.
        wasi_sysroot: Option<PathBuf>,
        /// Additional `olang` compiler driver flags (e.g. `["-O2"]` or `["-O3", "-flto=thin"]`).
        extra_driver_flags: Vec<String>,
    },
}

impl OracleTargetMode {
    /// Constructs a [`Self::WasmWasi`] target mode with empty `extra_driver_flags`.
    ///
    /// # Arguments
    /// * `triple` - Validated WASI [`TargetTriple`] (such as `wasm32-wasip1`).
    /// * `wasmtime_bin` - Path to the `wasmtime` CLI executable.
    /// * `wasi_sysroot` - Optional `wasi-sdk` sysroot directory for C FFI stubs.
    ///
    /// # Returns
    /// Configured [`Self::WasmWasi`] variant.
    #[must_use]
    pub const fn wasm_wasi(
        triple: TargetTriple,
        wasmtime_bin: PathBuf,
        wasi_sysroot: Option<PathBuf>,
    ) -> Self {
        Self::WasmWasi {
            triple,
            wasmtime_bin,
            wasi_sysroot,
            extra_driver_flags: Vec::new(),
        }
    }

    /// Replaces `extra_driver_flags` when `self` is [`Self::WasmWasi`], leaving [`Self::HostNative`] unchanged.
    ///
    /// # Arguments
    /// * `flags` - Additional `olang` CLI flags (e.g. `vec![String::from("-O2")]`).
    ///
    /// # Returns
    /// Updated [`OracleTargetMode`].
    #[must_use]
    pub fn with_extra_driver_flags(self, flags: Vec<String>) -> Self {
        match self {
            Self::HostNative => Self::HostNative,
            Self::WasmWasi {
                triple,
                wasmtime_bin,
                wasi_sysroot,
                ..
            } => Self::WasmWasi {
                triple,
                wasmtime_bin,
                wasi_sysroot,
                extra_driver_flags: flags,
            },
        }
    }

    /// Reports whether this mode compiles and executes `WebAssembly` via `Wasmtime`.
    ///
    /// # Returns
    /// `true` iff `self` is [`Self::WasmWasi`].
    #[must_use]
    pub const fn is_wasm(&self) -> bool {
        matches!(self, Self::WasmWasi { .. })
    }
}

/// Performs a case-insensitive lookup of `key` in `env`, ignoring empty values.
///
/// # Arguments
/// * `env` - Environment variable map to query.
/// * `key` - Environment variable name to match case-insensitively.
///
/// # Returns
/// `Some(value)` when `key` is present and non-empty, or `None`.
fn lookup_env_non_empty<'a>(env: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    for (cand_key, val) in env {
        if cand_key.eq_ignore_ascii_case(key) {
            return (!val.is_empty()).then_some(val.as_str());
        }
    }
    None
}

/// Discovers the `wasmtime` CLI executable across `WASMTIME_HOME`, `HOME`, `USERPROFILE`, and `PATH`.
///
/// Probes `<WASMTIME_HOME>/bin/wasmtime[.exe]`, `<HOME>/.wasmtime/bin/wasmtime[.exe]`,
/// `<USERPROFILE>/.wasmtime/bin/wasmtime[.exe]`, and every directory in `PATH`.
///
/// # Arguments
/// * `fs` - [`FsPort`] used to verify candidate executable existence.
/// * `env` - Environment variable map queried case-insensitively.
///
/// # Returns
/// Resolved `wasmtime` executable [`PathBuf`].
///
/// # Errors
/// Returns [`OlangError::WasmToolchainDiscovery`] if no `wasmtime` binary is found.
pub fn discover_wasmtime_binary(
    fs: &dyn FsPort,
    env: &BTreeMap<String, String>,
) -> OlangResult<PathBuf> {
    let mut search_dirs = Vec::new();
    if let Some(wt_home) = lookup_env_non_empty(env, "WASMTIME_HOME") {
        search_dirs.push(Path::new(wt_home).join("bin"));
    }
    if let Some(home) = lookup_env_non_empty(env, "HOME") {
        search_dirs.push(Path::new(home).join(".wasmtime").join("bin"));
    }
    if let Some(user_profile) = lookup_env_non_empty(env, "USERPROFILE") {
        search_dirs.push(Path::new(user_profile).join(".wasmtime").join("bin"));
    }
    if let Some(raw_path) = lookup_env_non_empty(env, "PATH") {
        for dir in std::env::split_paths(raw_path) {
            if !dir.as_os_str().is_empty() {
                search_dirs.push(dir);
            }
        }
    }

    for dir in &search_dirs {
        for bin_name in ["wasmtime", "wasmtime.exe"] {
            let candidate = dir.join(bin_name);
            if fs.exists(&candidate) {
                return Ok(candidate);
            }
        }
    }

    let searched = if search_dirs.is_empty() {
        String::from("<none>")
    } else {
        search_dirs
            .iter()
            .map(|d| d.display().to_string())
            .collect::<Vec<String>>()
            .join(", ")
    };
    Err(OlangError::WasmToolchainDiscovery {
        component: "wasmtime",
        target_triple: String::from("wasm32-wasip1"),
        searched_locations: searched,
        reason: String::from(
            "wasmtime executable not found in WASMTIME_HOME, ~/.wasmtime/bin, or PATH",
        ),
    })
}

/// Paths to the black-box OCaml 5 reference compilers and optional `olang` compiler driver.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OracleToolchain {
    /// Path to `ocamlc.opt` 5.x bytecode compiler.
    pub ocamlc_bin: PathBuf,
    /// Path to `ocamlopt.opt` 5.x native compiler.
    pub ocamlopt_bin: PathBuf,
    /// Optional path to `olang` compiler driver (required in `CompareOlangVsNative` mode).
    pub olang_bin: Option<PathBuf>,
    /// Candidate execution target mode (`HostNative` by default, or `WasmWasi` via `Wasmtime`).
    pub target_mode: OracleTargetMode,
}

impl OracleToolchain {
    /// Constructs an [`OracleToolchain`] defaulting to [`OracleTargetMode::HostNative`].
    ///
    /// # Arguments
    /// * `ocamlc_bin` - Path to `ocamlc.opt` 5.x bytecode compiler.
    /// * `ocamlopt_bin` - Path to `ocamlopt.opt` 5.x native compiler.
    /// * `olang_bin` - Optional path to `olang` compiler driver.
    ///
    /// # Returns
    /// Newly initialized [`OracleToolchain`].
    #[must_use]
    pub const fn new(
        ocamlc_bin: PathBuf,
        ocamlopt_bin: PathBuf,
        olang_bin: Option<PathBuf>,
    ) -> Self {
        Self {
            ocamlc_bin,
            ocamlopt_bin,
            olang_bin,
            target_mode: OracleTargetMode::HostNative,
        }
    }

    /// Configures the [`OracleTargetMode`] (`HostNative` or `WasmWasi`) for `CompareOlangVsNative` runs.
    ///
    /// # Arguments
    /// * `mode` - Target execution mode to activate.
    ///
    /// # Returns
    /// Updated [`OracleToolchain`].
    #[must_use]
    pub fn with_target_mode(mut self, mode: OracleTargetMode) -> Self {
        self.target_mode = mode;
        self
    }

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

/// Additional macOS SDK, Windows MSVC, opam switch, Cargo, and LLVM/MLIR 23 environment keys forwarded to compilers.
pub const TOOLCHAIN_PASSTHROUGH_ENV_KEYS: [&str; 27] = [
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
    "CARGO_TARGET_DIR",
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
    /// Optional command-line arguments passed to the compiled test binary (`(* RUN-ARGS: ... *)`).
    pub run_args: Vec<String>,
}

/// Extracts `C-STUBS:`, `EXPECT-EXIT:`, `EXPECT-STDOUT:`, and `RUN-ARGS:` directives from comments.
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
    let mut run_args = Vec::new();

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
        } else if let Some(args_raw) = trimmed.strip_prefix("RUN-ARGS:") {
            for arg in args_raw.split_whitespace() {
                run_args.push(arg.to_owned());
            }
        }
    }

    Ok(TestHeaderDirectives {
        c_stubs,
        expected_exit,
        expected_stdout_substrings,
        run_args,
    })
}

/// Builds the `olang` CLI argument vector for cross-compiling staged inputs to a WASI `.wasm` binary.
///
/// # Arguments
/// * `triple` - Target `WebAssembly` [`TargetTriple`].
/// * `wasi_sysroot` - Optional anchored `wasi-sdk` sysroot path passed as `--wasi-sysroot=<dir>`.
/// * `extra_driver_flags` - Extra `olang` flags (such as `["-O2"]`).
/// * `staged_inputs` - Staged `.c` and `.ml` filenames inside `sandbox`.
/// * `wasm_out` - Destination `<sandbox>/olang_out.wasm` path.
///
/// # Returns
/// Ordered [`OsString`] CLI arguments for `olang`.
#[must_use]
pub fn build_wasm_olang_compile_args(
    triple: &TargetTriple,
    wasi_sysroot: Option<&Path>,
    extra_driver_flags: &[String],
    staged_inputs: &[OsString],
    wasm_out: &Path,
) -> Vec<OsString> {
    let mut compile_args = vec![
        OsString::from("--target"),
        OsString::from(triple.as_str()),
        OsString::from("--wasm-stack-size=16777216"),
    ];
    if let Some(sysroot) = wasi_sysroot {
        compile_args.push(OsString::from(format!(
            "--wasi-sysroot={}",
            sysroot.display()
        )));
    }
    for flag in extra_driver_flags {
        compile_args.push(OsString::from(flag));
    }
    compile_args.extend(staged_inputs.iter().cloned());
    compile_args.push(OsString::from("-o"));
    compile_args.push(wasm_out.as_os_str().to_owned());
    compile_args
}

/// Builds the `wasmtime` CLI argument vector executing `wasm_out` inside `abs_sandbox`.
///
/// Enables tail calls (`-W tail-call=y`), native `WebAssembly` exceptions (`-W exceptions=y`),
/// and WASI threads (`-S threads=y -W threads=y`) when `triple` is `wasm32-wasip1-threads`.
///
/// # Arguments
/// * `triple` - Target `WebAssembly` [`TargetTriple`].
/// * `abs_sandbox` - Anchored sandbox directory preopened as `--dir <sandbox>::.`.
/// * `wasm_out` - Compiled `<sandbox>/olang_out.wasm` module path.
/// * `run_args` - Optional guest program CLI arguments appended after `"--"`.
///
/// # Returns
/// Ordered [`OsString`] CLI arguments for `wasmtime`.
#[must_use]
pub fn build_wasmtime_run_args(
    triple: &TargetTriple,
    abs_sandbox: &Path,
    wasm_out: &Path,
    run_args: &[String],
) -> Vec<OsString> {
    let mut args = vec![
        OsString::from("run"),
        OsString::from("-W"),
        OsString::from("tail-call=y"),
        OsString::from("-W"),
        OsString::from("exceptions=y"),
        OsString::from("-W"),
        OsString::from("max-wasm-stack=33554432"),
    ];
    if triple.abi_env() == TargetAbiEnv::WasiPreview1Threads {
        args.push(OsString::from("-S"));
        args.push(OsString::from("threads=y"));
        args.push(OsString::from("-W"));
        args.push(OsString::from("threads=y"));
        args.push(OsString::from("-W"));
        args.push(OsString::from("shared-memory=y"));
    }
    args.push(OsString::from("--dir"));
    args.push(OsString::from(format!("{}::.", abs_sandbox.display())));
    args.push(wasm_out.as_os_str().to_owned());
    if !run_args.is_empty() {
        args.push(OsString::from("--"));
        args.extend(run_args.iter().map(OsString::from));
    }
    args
}

/// Executes `compile_spec` via `runner` and fails with [`OlangError::ProcessNonZeroExit`] on non-zero exit.
///
/// # Arguments
/// * `compile_spec` - Compiler [`CommandSpec`].
/// * `reported_binary` - Unresolved compiler path reported in [`OlangError::ProcessNonZeroExit`].
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Errors
/// Returns [`OlangError::ProcessNonZeroExit`] if compilation exits non-zero, or process/UTF-8 errors.
fn run_checked_compile(
    compile_spec: &CommandSpec,
    reported_binary: &Path,
    runner: &dyn ProcessPort,
) -> OlangResult<()> {
    let compile_out = runner.run_command(compile_spec)?;
    if !compile_out.exit_code.is_success() {
        return Err(OlangError::ProcessNonZeroExit {
            binary: reported_binary.to_path_buf(),
            exit_code: compile_out.exit_code.raw_code(),
            stderr: compile_out.stderr_utf8()?,
        });
    }
    Ok(())
}

/// Decodes and scrubs `run_out` stdout/stderr streams against both `sandbox` and `abs_sandbox`.
///
/// # Arguments
/// * `run_out` - Completed guest execution [`CommandOutput`].
/// * `sandbox` - Logical [`SandboxDirPath`].
/// * `abs_sandbox` - Anchored sandbox [`Path`].
///
/// # Returns
/// Scrubbed [`NormalizedExecution`].
///
/// # Errors
/// Returns [`OlangError::Utf8`] if stdout or stderr contains invalid UTF-8 bytes.
fn normalize_execution_output(
    run_out: &CommandOutput,
    sandbox: &SandboxDirPath,
    abs_sandbox: &Path,
) -> OlangResult<NormalizedExecution> {
    let stdout_scrubbed = scrub_path_variants(
        &normalize_stream(&run_out.stdout_utf8()?, sandbox),
        abs_sandbox,
    );
    let stderr_scrubbed = scrub_path_variants(
        &normalize_stream(&run_out.stderr_utf8()?, sandbox),
        abs_sandbox,
    );
    Ok(NormalizedExecution {
        exit_code: run_out.exit_code,
        stdout: stdout_scrubbed,
        stderr: stderr_scrubbed,
    })
}

/// Compiles staged OCaml/C inputs into a native `exe_name` inside `sandbox` and executes it.
///
/// # Arguments
/// * `compiler_bin` - Compiler executable (`ocamlc.opt`, `ocamlopt.opt`, or `olang`).
/// * `extra_flags` - Extra compiler flags (e.g. `["-custom"]` for bytecode C FFI).
/// * `staged_inputs` - Staged `.c` and `.ml` filenames relative to `sandbox`.
/// * `run_args` - Guest CLI arguments passed to the compiled executable.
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
    run_args: &[String],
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
    run_checked_compile(&compile_spec, compiler_bin, runner)?;

    let run_spec = CommandSpec {
        binary: abs_sandbox.join(exe_name),
        args: run_args.iter().map(OsString::from).collect(),
        working_dir: Some(sandbox.clone()),
        env,
        timeout: TimeoutMillis::THIRTY_SECONDS,
    };
    let run_out = runner.run_command(&run_spec)?;
    normalize_execution_output(&run_out, sandbox, &abs_sandbox)
}

/// Bundled `WasmWasi` toolchain parameters for [`compile_and_execute_wasm_wasi`].
struct WasmWasiExecConfig<'a> {
    /// Path to `olang` compiler driver.
    olang_bin: &'a Path,
    /// Target `WebAssembly` triple.
    triple: &'a TargetTriple,
    /// Path to `wasmtime` CLI binary.
    wasmtime_bin: &'a Path,
    /// Optional `wasi-sdk` sysroot path.
    wasi_sysroot: Option<&'a Path>,
    /// Extra `olang` CLI flags.
    extra_driver_flags: &'a [String],
}

/// Cross-compiles staged OCaml/C inputs to `<sandbox>/olang_out.wasm` and executes via `wasmtime`.
///
/// # Arguments
/// * `cfg` - [`WasmWasiExecConfig`] describing `olang`, target triple, `wasmtime`, and flags.
/// * `staged_inputs` - Staged `.c` and `.ml` filenames relative to `sandbox`.
/// * `run_args` - Optional guest CLI arguments appended after `"--"`.
/// * `sandbox` - Isolated sandbox directory.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// [`NormalizedExecution`] captured from `wasmtime`.
///
/// # Errors
/// Returns [`OlangError::ProcessNonZeroExit`] if `olang` fails or [`OlangError`] on `wasmtime` failure.
fn compile_and_execute_wasm_wasi(
    cfg: &WasmWasiExecConfig<'_>,
    staged_inputs: &[OsString],
    run_args: &[String],
    sandbox: &SandboxDirPath,
    runner: &dyn ProcessPort,
) -> OlangResult<NormalizedExecution> {
    let host_cwd = std::env::current_dir().unwrap_or_default();
    let abs_compiler = absolutize_binary_with_cwd(cfg.olang_bin, &host_cwd);
    let abs_wasmtime = absolutize_binary_with_cwd(cfg.wasmtime_bin, &host_cwd);
    let abs_sandbox = absolutize_dir_with_cwd(sandbox.as_path(), &host_cwd);
    let abs_sysroot = cfg
        .wasi_sysroot
        .map(|sr| absolutize_dir_with_cwd(sr, &host_cwd));
    let wasm_out = abs_sandbox.join("olang_out.wasm");

    let compile_args = build_wasm_olang_compile_args(
        cfg.triple,
        abs_sysroot.as_deref(),
        cfg.extra_driver_flags,
        staged_inputs,
        &wasm_out,
    );
    let env = build_toolchain_subprocess_env();
    let compile_spec = CommandSpec {
        binary: abs_compiler,
        args: compile_args,
        working_dir: Some(sandbox.clone()),
        env: env.clone(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    run_checked_compile(&compile_spec, cfg.olang_bin, runner)?;

    let run_spec = CommandSpec {
        binary: abs_wasmtime,
        args: build_wasmtime_run_args(cfg.triple, &abs_sandbox, &wasm_out, run_args),
        working_dir: Some(sandbox.clone()),
        env,
        timeout: TimeoutMillis::THIRTY_SECONDS,
    };
    let run_out = runner.run_command(&run_spec)?;
    normalize_execution_output(&run_out, sandbox, &abs_sandbox)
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
/// * `toolchain` - Reference OCaml 5 and optional `olang` binary paths and [`OracleTargetMode`].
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
                &directives.run_args,
                "byte.exe",
                sandbox,
                runner,
            )?;
            let nat_exec = compile_and_execute(
                &toolchain.ocamlopt_bin,
                &[],
                &staged,
                &directives.run_args,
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
                &directives.run_args,
                "nat.exe",
                sandbox,
                runner,
            )?;
            let olang_exec = match &toolchain.target_mode {
                OracleTargetMode::HostNative => compile_and_execute(
                    olang_bin,
                    &[],
                    &staged,
                    &directives.run_args,
                    "olang.exe",
                    sandbox,
                    runner,
                )?,
                OracleTargetMode::WasmWasi {
                    triple,
                    wasmtime_bin,
                    wasi_sysroot,
                    extra_driver_flags,
                } => {
                    let cfg = WasmWasiExecConfig {
                        olang_bin,
                        triple,
                        wasmtime_bin,
                        wasi_sysroot: wasi_sysroot.as_deref(),
                        extra_driver_flags,
                    };
                    compile_and_execute_wasm_wasi(
                        &cfg,
                        &staged,
                        &directives.run_args,
                        sandbox,
                        runner,
                    )?
                }
            };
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
