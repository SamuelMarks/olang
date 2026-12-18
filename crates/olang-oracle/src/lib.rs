// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Black-box OCaml 5.x differential oracle (`ocamlc.opt` / `ocamlopt.opt` vs `olang` native, `Wasmtime`, and `olang-bc`).
//!
//! Invokes reference OCaml 5 compilers, `olang` (host native and WASI `WebAssembly` under `Wasmtime`),
//! and clean-room `olang-bc` (`olangc` + `olangrun`) inside isolated temporary sandboxes, normalizing
//! paths/CRLF, supporting multi-unit `.mli` + `.ml` builds, and verifying `OCAMLRUNPARAM=b=1`
//! symbolized `.ml` exception backtrace file/line parity.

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

/// Exception backtrace recording and verification mode (`OCAMLRUNPARAM=b=0` vs `OCAMLRUNPARAM=b=1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BacktraceParityMode {
    /// Suppress runtime exception backtraces (`OCAMLRUNPARAM=b=0`, default).
    #[default]
    Suppressed,
    /// Compile with `-g`, run with `OCAMLRUNPARAM=b=1`, and verify symbolized `.ml` file/line backtrace parity.
    Enabled,
}

impl BacktraceParityMode {
    /// Returns the `OCAMLRUNPARAM` environment value (`"b=0"` or `"b=1"`) for this mode.
    ///
    /// # Returns
    /// Static `OCAMLRUNPARAM` configuration string.
    #[must_use]
    pub const fn ocamlrunparam_value(self) -> &'static str {
        match self {
            Self::Suppressed => "b=0",
            Self::Enabled => "b=1",
        }
    }

    /// Reports whether symbolized exception backtrace parity checking is active.
    ///
    /// # Returns
    /// `true` iff `self` is [`Self::Enabled`].
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }
}

/// Symbolized `(file_name, line)` slot extracted from an `OCAMLRUNPARAM=b=1` exception backtrace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BacktraceFrame {
    /// Normalized `.ml` source filename basename (e.g. `"throw_demo.ml"`).
    pub file_name: String,
    /// 1-based logical source line number (`line <L>`).
    pub line: usize,
}

/// Reports whether a `stderr` line is an OCaml `Printexc` backtrace frame or debug-hint line.
///
/// # Arguments
/// * `line` - Single line from normalized `stderr`.
///
/// # Returns
/// `true` if `line` starts with a recognized `Printexc` backtrace action prefix.
#[must_use]
pub fn is_backtrace_frame_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    trimmed.starts_with("Raised at ")
        || trimmed.starts_with("Re-raised at ")
        || trimmed.starts_with("Raised by primitive operation at ")
        || trimmed.starts_with("Called from ")
        || trimmed.starts_with("(Program not linked with -g")
}

/// Removes `Printexc` backtrace lines from `stderr`, retaining `Fatal error: exception ...` and user `stderr`.
///
/// # Arguments
/// * `stderr` - Normalized `stderr` text stream.
///
/// # Returns
/// Filtered `stderr` containing only non-backtrace lines.
#[must_use]
pub fn strip_backtrace_lines(stderr: &str) -> String {
    let mut kept: Vec<&str> = Vec::new();
    for line in stderr.lines() {
        if !is_backtrace_frame_line(line) {
            kept.push(line);
        }
    }
    if kept.is_empty() {
        String::new()
    } else if stderr.ends_with('\n') {
        let mut out = kept.join("\n");
        out.push('\n');
        out
    } else {
        kept.join("\n")
    }
}

/// Parses all symbolized `.ml` `(file_basename, line)` frames from an `OCAMLRUNPARAM=b=1` `stderr` stream.
///
/// Recognizes `Raised at ...`, `Re-raised at ...`, `Raised by primitive operation at ...`, and
/// `Called from ...` lines (with `(inlined)` appearing either before or after `, line <L>`),
/// normalizing quoted file paths across POSIX `/` and Windows `\` / `\\` separators to basenames.
///
/// # Arguments
/// * `stderr` - Captured `stderr` text from an execution with `OCAMLRUNPARAM=b=1`.
///
/// # Returns
/// Ordered vector of [`BacktraceFrame`] entries referencing `.ml` source files.
#[must_use]
pub fn extract_backtrace_file_line_frames(stderr: &str) -> Vec<BacktraceFrame> {
    let mut frames = Vec::new();
    for line in stderr.lines() {
        if !is_backtrace_frame_line(line) {
            continue;
        }
        let Some((_, after_file_kw)) = line.split_once("file \"") else {
            continue;
        };
        let Some((raw_file, after_quote)) = after_file_kw.split_once('"') else {
            continue;
        };
        let normalized_sep = raw_file.replace("\\\\", "/").replace('\\', "/");
        let base_name = match normalized_sep.rsplit_once('/') {
            Some((_, tail)) => tail,
            None => normalized_sep.as_str(),
        };
        if !Path::new(base_name)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("ml"))
        {
            continue;
        }
        let Some((_, after_line_kw)) = after_quote.split_once("line ") else {
            continue;
        };
        let digits: String = after_line_kw
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        if let Ok(line_num) = digits.parse::<usize>()
            && line_num > 0
        {
            frames.push(BacktraceFrame {
                file_name: base_name.to_owned(),
                line: line_num,
            });
        }
    }
    frames
}

/// Filters `frames` to staged user `.ml` unit basenames (when non-empty) and collapses adjacent duplicates.
///
/// # Arguments
/// * `frames` - Raw extracted [`BacktraceFrame`] sequence.
/// * `user_ml_units` - Staged user `.ml` filenames (empty retains all `.ml` frames).
///
/// # Returns
/// Deduplicated user-unit [`BacktraceFrame`] sequence.
#[must_use]
pub fn filter_user_backtrace_frames(
    frames: &[BacktraceFrame],
    user_ml_units: &[String],
) -> Vec<BacktraceFrame> {
    let mut filtered: Vec<BacktraceFrame> = Vec::new();
    for frame in frames {
        let keep = user_ml_units.is_empty()
            || user_ml_units
                .iter()
                .any(|u| u.eq_ignore_ascii_case(&frame.file_name));
        if keep && filtered.last() != Some(frame) {
            filtered.push(frame.clone());
        }
    }
    filtered
}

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
    /// Exception backtrace recording and verification mode (`Suppressed` by default).
    pub backtrace_mode: BacktraceParityMode,
}

impl OracleToolchain {
    /// Constructs an [`OracleToolchain`] defaulting to [`OracleTargetMode::HostNative`] and [`BacktraceParityMode::Suppressed`].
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
            backtrace_mode: BacktraceParityMode::Suppressed,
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

    /// Configures the [`BacktraceParityMode`] (`OCAMLRUNPARAM=b=0` vs `OCAMLRUNPARAM=b=1`).
    ///
    /// # Arguments
    /// * `mode` - Backtrace parity mode to activate.
    ///
    /// # Returns
    /// Updated [`OracleToolchain`].
    #[must_use]
    pub const fn with_backtrace_mode(mut self, mode: BacktraceParityMode) -> Self {
        self.backtrace_mode = mode;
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

/// Complete 4-engine differential toolchain comparing reference `ocamlopt.opt 5.5.x`,
/// `olang` host native, `olang --target wasm32-wasip1*` on `wasmtime`, and `olang-bc` (`olangc` + `olangrun`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FourWayToolchain {
    /// Path to reference `ocamlopt.opt` 5.x native compiler.
    pub ocamlopt_bin: PathBuf,
    /// Path to `olang` native and `WebAssembly` compiler driver.
    pub olang_bin: PathBuf,
    /// Validated `WebAssembly` target triple (`wasm32-wasip1` or `wasm32-wasip1-threads`).
    pub wasm_triple: TargetTriple,
    /// Path to `wasmtime` CLI executable.
    pub wasmtime_bin: PathBuf,
    /// Optional explicit `wasi-sdk` sysroot directory passed as `--wasi-sysroot=<dir>`.
    pub wasi_sysroot: Option<PathBuf>,
    /// Additional `olang` Wasm driver flags (e.g. `["-O2"]`).
    pub wasm_extra_flags: Vec<String>,
    /// Path to `olangc` or `olang-bc` clean-room bytecode compiler executable.
    pub olangc_bin: PathBuf,
    /// Path to `olangrun` or `olang-bc` clean-room bytecode VM executable.
    pub olangrun_bin: PathBuf,
    /// Exception backtrace recording and verification mode (`Suppressed` by default).
    pub backtrace_mode: BacktraceParityMode,
}

impl FourWayToolchain {
    /// Constructs a [`FourWayToolchain`] with default Wasm flags and [`BacktraceParityMode::Suppressed`].
    ///
    /// # Arguments
    /// * `ocamlopt_bin` - Path to reference `ocamlopt.opt` 5.x native compiler.
    /// * `olang_bin` - Path to `olang` compiler driver.
    /// * `wasm_triple` - Validated `WebAssembly` [`TargetTriple`].
    /// * `wasmtime_bin` - Path to `wasmtime` CLI binary.
    /// * `bc_compiler_bin` - Path to `olangc` or `olang-bc` bytecode compiler binary.
    /// * `olangrun_bin` - Path to `olangrun` or `olang-bc` bytecode VM binary.
    ///
    /// # Returns
    /// Newly initialized [`FourWayToolchain`].
    #[must_use]
    pub const fn new(
        ocamlopt_bin: PathBuf,
        olang_bin: PathBuf,
        wasm_triple: TargetTriple,
        wasmtime_bin: PathBuf,
        bc_compiler_bin: PathBuf,
        olangrun_bin: PathBuf,
    ) -> Self {
        Self {
            ocamlopt_bin,
            olang_bin,
            wasm_triple,
            wasmtime_bin,
            wasi_sysroot: None,
            wasm_extra_flags: Vec::new(),
            olangc_bin: bc_compiler_bin,
            olangrun_bin,
            backtrace_mode: BacktraceParityMode::Suppressed,
        }
    }

    /// Configures an optional `wasi-sdk` sysroot directory for Wasm C FFI linking.
    ///
    /// # Arguments
    /// * `wasi_sysroot` - Optional `wasi-sdk` sysroot path.
    ///
    /// # Returns
    /// Updated [`FourWayToolchain`].
    #[must_use]
    pub fn with_wasi_sysroot(mut self, wasi_sysroot: Option<PathBuf>) -> Self {
        self.wasi_sysroot = wasi_sysroot;
        self
    }

    /// Configures additional `olang` driver flags for the `WebAssembly` leg.
    ///
    /// # Arguments
    /// * `flags` - Extra CLI flags (such as `vec![String::from("-O2")]`).
    ///
    /// # Returns
    /// Updated [`FourWayToolchain`].
    #[must_use]
    pub fn with_wasm_extra_flags(mut self, flags: Vec<String>) -> Self {
        self.wasm_extra_flags = flags;
        self
    }

    /// Configures the [`BacktraceParityMode`] across all four execution engines.
    ///
    /// # Arguments
    /// * `mode` - Backtrace parity mode (`Suppressed` or `Enabled`).
    ///
    /// # Returns
    /// Updated [`FourWayToolchain`].
    #[must_use]
    pub const fn with_backtrace_mode(mut self, mode: BacktraceParityMode) -> Self {
        self.backtrace_mode = mode;
        self
    }
}

/// Verified [`NormalizedExecution`] outcomes captured across all four differential execution engines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FourWayExecutionReport {
    /// Reference `ocamlopt.opt 5.5.x` native execution outcome.
    pub ocamlopt_native: NormalizedExecution,
    /// `olang` host-native execution outcome.
    pub olang_native: NormalizedExecution,
    /// `olang --target wasm32-wasip1*` execution outcome under `wasmtime`.
    pub olang_wasm: NormalizedExecution,
    /// `olang-bc` (`olangc` + `olangrun`) clean-room bytecode VM execution outcome.
    pub olang_bytecode: NormalizedExecution,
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

/// Builds a sanitized subprocess environment configured for `backtrace_mode` (`OCAMLRUNPARAM=b=0` or `b=1`).
///
/// # Arguments
/// * `backtrace_mode` - [`BacktraceParityMode`] selecting `b=0` vs `b=1`.
///
/// # Returns
/// Sanitized environment variable map for compiler and guest subprocesses.
#[must_use]
pub fn build_toolchain_subprocess_env_with_backtrace(
    backtrace_mode: BacktraceParityMode,
) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    env.insert(
        String::from("OCAMLRUNPARAM"),
        String::from(backtrace_mode.ocamlrunparam_value()),
    );
    let host_vars: Vec<(String, String)> = std::env::vars().collect();
    merge_toolchain_env_from(&mut env, &host_vars);
    env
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
    build_toolchain_subprocess_env_with_backtrace(BacktraceParityMode::Suppressed)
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

/// Clones `exec` with `Printexc` backtrace frame lines stripped from `stderr`.
///
/// # Arguments
/// * `exec` - Source [`NormalizedExecution`].
///
/// # Returns
/// [`NormalizedExecution`] retaining `exit_code`, `stdout`, and non-backtrace `stderr`.
#[must_use]
pub fn strip_execution_backtraces(exec: &NormalizedExecution) -> NormalizedExecution {
    NormalizedExecution {
        exit_code: exec.exit_code,
        stdout: exec.stdout.clone(),
        stderr: strip_backtrace_lines(&exec.stderr),
    }
}

/// Compares two [`NormalizedExecution`] records honoring `policy` and `backtrace_mode`.
///
/// Under [`BacktraceParityMode::Enabled`], compares non-backtrace `stderr` lines (`Fatal error: exception ...`)
/// via `policy` and verifies that extracted user-unit `.ml` `(file_name, line)` frames match (requiring
/// non-empty frames whenever an uncaught exception was reported).
///
/// # Arguments
/// * `policy` - [`ConcurrencyOutputPolicy`] governing `stdout` comparison.
/// * `backtrace_mode` - [`BacktraceParityMode`] (`Suppressed` or `Enabled`).
/// * `user_ml_units` - Staged user `.ml` unit basenames used to filter stdlib internal frames.
/// * `candidate` - Candidate (`olang` or `ocamlc.opt`) execution outcome.
/// * `reference` - Reference (`ocamlopt.opt`) execution outcome.
///
/// # Returns
/// `true` if `candidate` and `reference` match on exit status, `stdout`, non-backtrace `stderr`, and `.ml` frames.
#[must_use]
pub fn executions_equivalent_with_backtrace(
    policy: ConcurrencyOutputPolicy,
    backtrace_mode: BacktraceParityMode,
    user_ml_units: &[String],
    candidate: &NormalizedExecution,
    reference: &NormalizedExecution,
) -> bool {
    match backtrace_mode {
        BacktraceParityMode::Suppressed => executions_equivalent(policy, candidate, reference),
        BacktraceParityMode::Enabled => {
            let cand_stripped = strip_execution_backtraces(candidate);
            let ref_stripped = strip_execution_backtraces(reference);
            if !executions_equivalent(policy, &cand_stripped, &ref_stripped) {
                return false;
            }
            let cand_frames = filter_user_backtrace_frames(
                &extract_backtrace_file_line_frames(&candidate.stderr),
                user_ml_units,
            );
            let ref_frames = filter_user_backtrace_frames(
                &extract_backtrace_file_line_frames(&reference.stderr),
                user_ml_units,
            );
            let is_throwing = !reference.exit_code.is_success()
                && reference.stderr.contains("Fatal error: exception");
            if is_throwing && cand_frames.is_empty() {
                return false;
            }
            cand_frames == ref_frames
        }
    }
}

/// Inline test metadata extracted from `(* C-STUBS: ... *)`, `(* EXTRA-UNITS: ... *)`, `(* EXPECT-EXIT: ... *)`, etc.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TestHeaderDirectives {
    /// Relative paths (from test parent dir) to C FFI `.c` source files to compile & link.
    pub c_stubs: Vec<PathBuf>,
    /// Relative paths (from test parent dir) to preceding `.mli` / `.ml` compilation units (`(* EXTRA-UNITS: ... *)`).
    pub extra_units: Vec<PathBuf>,
    /// Optional inline `(* BACKTRACE-PARITY: enabled|suppressed *)` mode override.
    pub backtrace_override: Option<BacktraceParityMode>,
    /// Expected process exit status code (defaults to `0`).
    pub expected_exit: ProcessExitCode,
    /// Required substrings that must appear in normalized stdout.
    pub expected_stdout_substrings: Vec<String>,
    /// Optional command-line arguments passed to the compiled test binary (`(* RUN-ARGS: ... *)`).
    pub run_args: Vec<String>,
}

/// Extracts `C-STUBS:`, `EXTRA-UNITS:`, `BACKTRACE-PARITY:`, `EXPECT-EXIT:`, `EXPECT-STDOUT:`, and `RUN-ARGS:` directives.
///
/// # Arguments
/// * `file` - Test `.ml` path.
/// * `source` - UTF-8 OCaml source text.
///
/// # Returns
/// Parsed [`TestHeaderDirectives`].
///
/// # Errors
/// Returns [`OlangError::DirectiveSyntax`] on malformed comments, invalid `EXPECT-EXIT`, or unknown `BACKTRACE-PARITY`.
pub fn parse_test_directives(file: &Path, source: &str) -> OlangResult<TestHeaderDirectives> {
    let comments = extract_top_level_comments(file, source)?;
    let mut c_stubs = Vec::new();
    let mut extra_units = Vec::new();
    let mut backtrace_override = None;
    let mut expected_exit = ProcessExitCode::new(0);
    let mut expected_stdout_substrings = Vec::new();
    let mut run_args = Vec::new();

    for comment in comments {
        let trimmed = comment.body.trim();
        if let Some(stubs_raw) = trimmed.strip_prefix("C-STUBS:") {
            for entry in stubs_raw.split_whitespace() {
                c_stubs.push(PathBuf::from(entry));
            }
        } else if let Some(units_raw) = trimmed.strip_prefix("EXTRA-UNITS:") {
            for entry in units_raw.split_whitespace() {
                extra_units.push(PathBuf::from(entry));
            }
        } else if let Some(bt_raw) = trimmed.strip_prefix("BACKTRACE-PARITY:") {
            backtrace_override = match bt_raw.trim() {
                "enabled" => Some(BacktraceParityMode::Enabled),
                "suppressed" => Some(BacktraceParityMode::Suppressed),
                _ => {
                    return Err(OlangError::DirectiveSyntax {
                        file: file.to_path_buf(),
                        line: comment.start_line.get(),
                        raw_text: trimmed.to_owned(),
                    });
                }
            };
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
        extra_units,
        backtrace_override,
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
/// * `extra_driver_flags` - Extra `olang` flags (such as `["-O2"]` or `["-g"]`).
/// * `staged_inputs` - Staged `.c`, `.mli`, and `.ml` filenames inside `sandbox`.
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

/// Checks whether `binary` invokes the unified `olang-bc` dispatcher (`olang-bc` or `olang-bc.exe`).
///
/// # Arguments
/// * `binary` - Path to `olang-bc`, `olangc`, or `olangrun`.
///
/// # Returns
/// `true` when `binary`'s stem matches `"olang-bc"` case-insensitively.
fn is_unified_olang_bc_binary(binary: &Path) -> bool {
    binary
        .file_stem()
        .is_some_and(|stem| stem.to_string_lossy().eq_ignore_ascii_case("olang-bc"))
}

/// Builds the CLI argument vector for compiling or linking bytecode via `olangc` or `olang-bc compile`.
///
/// # Arguments
/// * `olangc_bin` - Path to `olangc` or `olang-bc`.
/// * `extra_flags` - Compiler flags (e.g. `&["-I", "."]` or `&["-c", "-I", "."]`).
/// * `inputs` - Input `.mli`, `.ml`, or `.ocmo` filenames.
/// * `out_path` - Output `.ocmi`, `.ocmo`, or `.bc` path.
///
/// # Returns
/// Ordered [`OsString`] argument vector.
#[must_use]
pub fn build_olangc_compile_args(
    olangc_bin: &Path,
    extra_flags: &[&str],
    inputs: &[OsString],
    out_path: &Path,
) -> Vec<OsString> {
    let mut args = Vec::new();
    if is_unified_olang_bc_binary(olangc_bin) {
        args.push(OsString::from("compile"));
    }
    args.extend(extra_flags.iter().map(OsString::from));
    args.extend(inputs.iter().cloned());
    args.push(OsString::from("-o"));
    args.push(out_path.as_os_str().to_owned());
    args
}

/// Builds the CLI argument vector for running a compiled bytecode artifact via `olangrun` or `olang-bc run`.
///
/// # Arguments
/// * `olangrun_bin` - Path to `olangrun` or `olang-bc`.
/// * `bc_path` - Path to the linked `.bc` bytecode executable inside `sandbox`.
///
/// # Returns
/// Ordered [`OsString`] argument vector.
#[must_use]
pub fn build_olangrun_exec_args(olangrun_bin: &Path, bc_path: &Path) -> Vec<OsString> {
    let mut args = Vec::new();
    if is_unified_olang_bc_binary(olangrun_bin) {
        args.push(OsString::from("run"));
    }
    args.push(OsString::from("-I"));
    args.push(OsString::from("."));
    args.push(bc_path.as_os_str().to_owned());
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

/// Bundled host-native compiler parameters for [`compile_and_execute`].
struct NativeExecConfig<'a> {
    /// Compiler executable (`ocamlc.opt`, `ocamlopt.opt`, or `olang`).
    compiler_bin: &'a Path,
    /// Extra compiler flags (e.g. `["-custom"]` for bytecode C FFI).
    extra_flags: &'a [&'a str],
    /// Backtrace recording mode (adds `"-g"` and `OCAMLRUNPARAM=b=1` when `Enabled`).
    backtrace_mode: BacktraceParityMode,
    /// Output executable filename inside `sandbox`.
    exe_name: &'a str,
}

/// Compiles staged OCaml/C inputs into a native `cfg.exe_name` inside `sandbox` and executes it.
///
/// # Arguments
/// * `cfg` - [`NativeExecConfig`] specifying compiler binary, flags, backtrace mode, and output name.
/// * `staged_inputs` - Staged `.c`, `.mli`, and `.ml` filenames relative to `sandbox`.
/// * `run_args` - Guest CLI arguments passed to the compiled executable.
/// * `sandbox` - Isolated sandbox directory.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// [`NormalizedExecution`] of the compiled binary.
///
/// # Errors
/// Returns [`OlangError::ProcessNonZeroExit`] if compilation fails or [`OlangError`] on run failure.
fn compile_and_execute(
    cfg: &NativeExecConfig<'_>,
    staged_inputs: &[OsString],
    run_args: &[String],
    sandbox: &SandboxDirPath,
    runner: &dyn ProcessPort,
) -> OlangResult<NormalizedExecution> {
    let mut compile_args: Vec<OsString> = cfg.extra_flags.iter().map(OsString::from).collect();
    if cfg.backtrace_mode.is_enabled() {
        compile_args.push(OsString::from("-g"));
    }
    compile_args.extend(staged_inputs.iter().cloned());
    compile_args.push(OsString::from("-o"));
    compile_args.push(OsString::from(cfg.exe_name));

    let host_cwd = std::env::current_dir().unwrap_or_default();
    let abs_compiler = absolutize_binary_with_cwd(cfg.compiler_bin, &host_cwd);
    let abs_sandbox = absolutize_dir_with_cwd(sandbox.as_path(), &host_cwd);
    let env = build_toolchain_subprocess_env_with_backtrace(cfg.backtrace_mode);
    let compile_spec = CommandSpec {
        binary: abs_compiler,
        args: compile_args,
        working_dir: Some(sandbox.clone()),
        env: env.clone(),
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    run_checked_compile(&compile_spec, cfg.compiler_bin, runner)?;

    let run_spec = CommandSpec {
        binary: abs_sandbox.join(cfg.exe_name),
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
    /// Backtrace recording mode (`OCAMLRUNPARAM=b=0` vs `b=1`).
    backtrace_mode: BacktraceParityMode,
}

/// Cross-compiles staged OCaml/C inputs to `<sandbox>/olang_out.wasm` and executes via `wasmtime`.
///
/// # Arguments
/// * `cfg` - [`WasmWasiExecConfig`] describing `olang`, target triple, `wasmtime`, and flags.
/// * `staged_inputs` - Staged `.c`, `.mli`, and `.ml` filenames relative to `sandbox`.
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

    let mut flags = cfg.extra_driver_flags.to_vec();
    if cfg.backtrace_mode.is_enabled() {
        flags.push(String::from("-g"));
    }
    let compile_args = build_wasm_olang_compile_args(
        cfg.triple,
        abs_sysroot.as_deref(),
        &flags,
        staged_inputs,
        &wasm_out,
    );
    let env = build_toolchain_subprocess_env_with_backtrace(cfg.backtrace_mode);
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

/// Compiles staged `.mli`/`.ml` units via `olangc` (`olang-bc compile`) and executes under `olangrun` (`olang-bc run`).
///
/// # Arguments
/// * `olangc_bin` - Path to `olangc` or `olang-bc`.
/// * `olangrun_bin` - Path to `olangrun` or `olang-bc`.
/// * `backtrace_mode` - [`BacktraceParityMode`] governing `OCAMLRUNPARAM`.
/// * `ocaml_units` - Ordered staged `.mli` and `.ml` filenames inside `sandbox`.
/// * `sandbox` - Isolated sandbox directory.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// [`NormalizedExecution`] captured from `olangrun`.
///
/// # Errors
/// Returns [`OlangError::ProcessNonZeroExit`] on bytecode compilation failure or [`OlangError`] on VM error.
fn compile_and_execute_bytecode_vm(
    olangc_bin: &Path,
    olangrun_bin: &Path,
    backtrace_mode: BacktraceParityMode,
    ocaml_units: &[String],
    sandbox: &SandboxDirPath,
    runner: &dyn ProcessPort,
) -> OlangResult<NormalizedExecution> {
    let host_cwd = std::env::current_dir().unwrap_or_default();
    let abs_olangc = absolutize_binary_with_cwd(olangc_bin, &host_cwd);
    let abs_olangrun = absolutize_binary_with_cwd(olangrun_bin, &host_cwd);
    let abs_sandbox = absolutize_dir_with_cwd(sandbox.as_path(), &host_cwd);
    let bc_out = abs_sandbox.join("olang_out.bc");
    let env = build_toolchain_subprocess_env_with_backtrace(backtrace_mode);

    if ocaml_units.len() > 1 {
        let mut ocmo_files: Vec<OsString> = Vec::new();
        for unit_name in ocaml_units {
            let is_mli = Path::new(unit_name)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("mli"));
            let ext = if is_mli { "ocmi" } else { "ocmo" };
            let out_unit = abs_sandbox.join(unit_name).with_extension(ext);
            let unit_args = build_olangc_compile_args(
                olangc_bin,
                &["-c", "-I", "."],
                &[OsString::from(unit_name)],
                &out_unit,
            );
            let unit_spec = CommandSpec {
                binary: abs_olangc.clone(),
                args: unit_args,
                working_dir: Some(sandbox.clone()),
                env: env.clone(),
                timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
            };
            run_checked_compile(&unit_spec, olangc_bin, runner)?;
            if !is_mli {
                let stem = unit_name.trim_end_matches(".ml");
                ocmo_files.push(OsString::from(format!("{stem}.ocmo")));
            }
        }
        let link_args = build_olangc_compile_args(olangc_bin, &["-I", "."], &ocmo_files, &bc_out);
        let link_spec = CommandSpec {
            binary: abs_olangc,
            args: link_args,
            working_dir: Some(sandbox.clone()),
            env: env.clone(),
            timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
        };
        run_checked_compile(&link_spec, olangc_bin, runner)?;
    } else {
        let single_inputs: Vec<OsString> = ocaml_units.iter().map(OsString::from).collect();
        let compile_args =
            build_olangc_compile_args(olangc_bin, &["-I", "."], &single_inputs, &bc_out);
        let compile_spec = CommandSpec {
            binary: abs_olangc,
            args: compile_args,
            working_dir: Some(sandbox.clone()),
            env: env.clone(),
            timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
        };
        run_checked_compile(&compile_spec, olangc_bin, runner)?;
    }

    let run_spec = CommandSpec {
        binary: abs_olangrun,
        args: build_olangrun_exec_args(olangrun_bin, &bc_out),
        working_dir: Some(sandbox.clone()),
        env,
        timeout: TimeoutMillis::THIRTY_SECONDS,
    };
    let run_out = runner.run_command(&run_spec)?;
    normalize_execution_output(&run_out, sandbox, &abs_sandbox)
}

/// Summary of staged C stubs, `.mli`/`.ml` units, and user `.ml` basenames inside `sandbox`.
struct StagedSandboxInputs {
    /// Ordered `.c`, `.mli`, and `.ml` filenames passed to native/Wasm compilers.
    all_inputs: Vec<OsString>,
    /// Ordered `.mli` and `.ml` filenames passed to `olangc`.
    ocaml_units: Vec<String>,
    /// Basenames of staged `.ml` units used to filter user exception backtrace frames.
    user_ml_basenames: Vec<String>,
}

/// Extracts a filename string from `path`, falling back to `default_name` when `path` lacks a filename.
///
/// # Arguments
/// * `path` - Candidate file path.
/// * `default_name` - Fallback filename string.
///
/// # Returns
/// Trailing filename [`String`].
#[must_use]
pub fn filename_or_default(path: &Path, default_name: &str) -> String {
    path.file_name().map_or_else(
        || default_name.to_owned(),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// Returns `path.parent()` when non-empty, or `Path::new(".")` for bare filenames and root paths.
///
/// # Arguments
/// * `path` - File path whose parent directory is requested.
///
/// # Returns
/// Non-empty parent [`Path`].
#[must_use]
pub fn parent_dir_or_dot(path: &Path) -> &Path {
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        Some(_) | None => Path::new("."),
    }
}

/// Resolves `rel_or_abs` directly if rooted, or relative to `parent` otherwise.
///
/// # Arguments
/// * `parent` - Parent directory of the primary `.ml` test file.
/// * `rel_or_abs` - Relative or rooted companion `.c`, `.mli`, or `.ml` path.
///
/// # Returns
/// Resolved source [`PathBuf`].
#[must_use]
pub fn resolve_companion_path(parent: &Path, rel_or_abs: &Path) -> PathBuf {
    if rel_or_abs.has_root() {
        rel_or_abs.to_path_buf()
    } else {
        parent.join(rel_or_abs)
    }
}

/// Stages `C-STUBS`, `EXTRA-UNITS` + explicit `extra_unit_paths`, and `<test.ml>` into `sandbox`.
///
/// # Arguments
/// * `test_path` - Primary `.ml` test file path.
/// * `source` - Already-read primary `.ml` source text.
/// * `c_stubs` - Relative or rooted `.c` stub paths declared in `C-STUBS:`.
/// * `extra_units` - Preceding `.mli` / `.ml` unit paths in link order.
/// * `sandbox` - Destination isolated sandbox directory.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Populated [`StagedSandboxInputs`].
///
/// # Errors
/// Returns [`OlangError::Io`] if directory creation or file copying fails.
fn stage_test_inputs(
    test_path: &Path,
    source: &str,
    c_stubs: &[PathBuf],
    extra_units: &[PathBuf],
    sandbox: &SandboxDirPath,
    fs: &dyn FsPort,
) -> OlangResult<StagedSandboxInputs> {
    fs.create_dir_all(sandbox.as_path())?;
    let parent = parent_dir_or_dot(test_path);
    let mut all_inputs = Vec::new();
    let mut ocaml_units = Vec::new();
    let mut user_ml_basenames = Vec::new();

    for stub_rel in c_stubs {
        let src_stub = resolve_companion_path(parent, stub_rel);
        let bytes = fs.read_bytes(&src_stub)?;
        let stub_name = filename_or_default(stub_rel, "stub.c");
        fs.write_bytes(&sandbox.as_path().join(&stub_name), &bytes)?;
        all_inputs.push(OsString::from(stub_name));
    }

    for unit_rel in extra_units {
        let src_unit = resolve_companion_path(parent, unit_rel);
        let bytes = fs.read_bytes(&src_unit)?;
        let unit_name = filename_or_default(unit_rel, "unit.ml");
        fs.write_bytes(&sandbox.as_path().join(&unit_name), &bytes)?;
        all_inputs.push(OsString::from(&unit_name));
        if Path::new(&unit_name)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("ml"))
        {
            user_ml_basenames.push(unit_name.clone());
        }
        ocaml_units.push(unit_name);
    }

    let ml_name = filename_or_default(test_path, "test.ml");
    fs.write_bytes(&sandbox.as_path().join(&ml_name), source.as_bytes())?;
    all_inputs.push(OsString::from(&ml_name));
    user_ml_basenames.push(ml_name.clone());
    ocaml_units.push(ml_name);

    Ok(StagedSandboxInputs {
        all_inputs,
        ocaml_units,
        user_ml_basenames,
    })
}

/// Validates that `nat_exec` satisfies `EXPECT-EXIT:` and all `EXPECT-STDOUT:` substrings in `directives`.
///
/// # Arguments
/// * `test_path` - Path to the `.ml` test under evaluation.
/// * `directives` - Parsed [`TestHeaderDirectives`].
/// * `nat_exec` - Reference `ocamlopt.opt` [`NormalizedExecution`].
///
/// # Errors
/// Returns [`OlangError::OracleCalibrationFailure`] if exit code or expected stdout substrings do not match.
fn verify_reference_expectations(
    test_path: &Path,
    directives: &TestHeaderDirectives,
    nat_exec: &NormalizedExecution,
) -> OlangResult<()> {
    if nat_exec.exit_code != directives.expected_exit {
        return Err(OlangError::OracleCalibrationFailure {
            test_path: test_path.to_path_buf(),
            details: format!(
                "expected exit {}, observed {}",
                directives.expected_exit.raw_code(),
                nat_exec.exit_code.raw_code()
            ),
        });
    }
    for expected_sub in &directives.expected_stdout_substrings {
        if !nat_exec.stdout.contains(expected_sub) {
            return Err(OlangError::OracleCalibrationFailure {
                test_path: test_path.to_path_buf(),
                details: format!(
                    "expected stdout substring '{expected_sub}' missing from '{}'",
                    nat_exec.stdout
                ),
            });
        }
    }
    Ok(())
}

/// Bundled execution context for [`execute_compare_mode`] and [`execute_calibrate_mode`].
struct TwoWayExecContext<'a> {
    /// Primary `.ml` test path for diagnostics.
    raw_path: &'a Path,
    /// Output comparison policy (`DeterministicExact`, `UnorderedLineMultiset`, `ExitStatusOnly`).
    policy: ConcurrencyOutputPolicy,
    /// Active [`BacktraceParityMode`] (`Suppressed` or `Enabled`).
    backtrace_mode: BacktraceParityMode,
    /// Parsed inline [`TestHeaderDirectives`].
    directives: &'a TestHeaderDirectives,
    /// Staged sandbox input filenames.
    staged: &'a StagedSandboxInputs,
    /// Two-way [`OracleToolchain`].
    toolchain: &'a OracleToolchain,
    /// Sandbox directory path.
    sandbox: &'a SandboxDirPath,
}

/// Executes [`OracleRunMode::CalibrateBytecodeVsNative`] inside `ctx.sandbox`.
///
/// # Arguments
/// * `ctx` - [`TwoWayExecContext`] holding directives, staged inputs, and toolchain paths.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Verified reference [`NormalizedExecution`].
///
/// # Errors
/// Returns [`OlangError::OracleCalibrationFailure`] or process errors.
fn execute_calibrate_mode(
    ctx: &TwoWayExecContext<'_>,
    runner: &dyn ProcessPort,
) -> OlangResult<NormalizedExecution> {
    let byte_flags: &[&str] = if ctx.directives.c_stubs.is_empty() {
        &[]
    } else {
        &["-custom"]
    };
    let byte_exec = compile_and_execute(
        &NativeExecConfig {
            compiler_bin: &ctx.toolchain.ocamlc_bin,
            extra_flags: byte_flags,
            backtrace_mode: ctx.backtrace_mode,
            exe_name: "byte.exe",
        },
        &ctx.staged.all_inputs,
        &ctx.directives.run_args,
        ctx.sandbox,
        runner,
    )?;
    let nat_exec = compile_and_execute(
        &NativeExecConfig {
            compiler_bin: &ctx.toolchain.ocamlopt_bin,
            extra_flags: &[],
            backtrace_mode: ctx.backtrace_mode,
            exe_name: "nat.exe",
        },
        &ctx.staged.all_inputs,
        &ctx.directives.run_args,
        ctx.sandbox,
        runner,
    )?;
    if !executions_equivalent_with_backtrace(
        ctx.policy,
        ctx.backtrace_mode,
        &ctx.staged.user_ml_basenames,
        &byte_exec,
        &nat_exec,
    ) {
        return Err(OlangError::OracleCalibrationFailure {
            test_path: ctx.raw_path.to_path_buf(),
            details: format!(
                "ocamlc.opt ({byte_exec:?}) diverged from ocamlopt.opt ({nat_exec:?})"
            ),
        });
    }
    verify_reference_expectations(ctx.raw_path, ctx.directives, &nat_exec)?;
    Ok(nat_exec)
}

/// Verifies `candidate` matches `reference` under `policy` and `backtrace_mode`, returning [`OlangError::OracleComparisonMismatch`] otherwise.
///
/// # Arguments
/// * `raw_path` - Primary `.ml` test path for diagnostics.
/// * `engine_label` - Human-readable candidate engine name (`"olang"`, `"olang native"`, `"olang wasm"`, `"olang-bc"`).
/// * `policy` - [`ConcurrencyOutputPolicy`] governing `stdout` comparison.
/// * `backtrace_mode` - Active [`BacktraceParityMode`].
/// * `user_ml_basenames` - Staged user `.ml` filenames for backtrace filtering.
/// * `candidate` - Candidate engine [`NormalizedExecution`].
/// * `reference` - Reference `ocamlopt.opt` [`NormalizedExecution`].
///
/// # Errors
/// Returns [`OlangError::OracleComparisonMismatch`] if `candidate` diverges from `reference`.
fn verify_candidate_parity(
    raw_path: &Path,
    engine_label: &str,
    policy: ConcurrencyOutputPolicy,
    backtrace_mode: BacktraceParityMode,
    user_ml_basenames: &[String],
    candidate: &NormalizedExecution,
    reference: &NormalizedExecution,
) -> OlangResult<()> {
    if !executions_equivalent_with_backtrace(
        policy,
        backtrace_mode,
        user_ml_basenames,
        candidate,
        reference,
    ) {
        return Err(OlangError::OracleComparisonMismatch {
            test_path: raw_path.to_path_buf(),
            details: format!(
                "{engine_label} ({candidate:?}) diverged from ocamlopt.opt ({reference:?})"
            ),
        });
    }
    Ok(())
}

/// Verifies parity for `WebAssembly` / bytecode VM engines whose call stacks do not expose native DWARF PCs.
///
/// # Arguments
/// * `raw_path` - Primary `.ml` test path for diagnostics.
/// * `engine_label` - Candidate engine name (`"olang wasm"` or `"olang-bc"`).
/// * `policy` - [`ConcurrencyOutputPolicy`] governing `stdout` comparison.
/// * `backtrace_mode` - Active [`BacktraceParityMode`].
/// * `candidate` - Candidate engine [`NormalizedExecution`].
/// * `reference` - Reference `ocamlopt.opt` [`NormalizedExecution`].
///
/// # Errors
/// Returns [`OlangError::OracleComparisonMismatch`] if `candidate` diverges on exit status, `stdout`, or `stderr`.
fn verify_portable_candidate_parity(
    raw_path: &Path,
    engine_label: &str,
    policy: ConcurrencyOutputPolicy,
    backtrace_mode: BacktraceParityMode,
    candidate: &NormalizedExecution,
    reference: &NormalizedExecution,
) -> OlangResult<()> {
    let matches_ref = match backtrace_mode {
        BacktraceParityMode::Suppressed => executions_equivalent(policy, candidate, reference),
        BacktraceParityMode::Enabled => executions_equivalent(
            policy,
            &strip_execution_backtraces(candidate),
            &strip_execution_backtraces(reference),
        ),
    };
    if !matches_ref {
        return Err(OlangError::OracleComparisonMismatch {
            test_path: raw_path.to_path_buf(),
            details: format!(
                "{engine_label} ({candidate:?}) diverged from ocamlopt.opt ({reference:?})"
            ),
        });
    }
    Ok(())
}

/// Removes intermediate `.cmi`, `.ocmi`, `.cmx`, `.ocmx`, `.cmo`, `.ocmo`, `.o`, and `.obj` files
/// for `ocaml_units` inside `sandbox_dir` between multi-engine runs so `ocamlopt.opt`'s upstream
/// `.cmi`/`.cmx` artifacts never collide with `olang` or `olang-bc`.
///
/// # Arguments
/// * `fs` - [`FsPort`] implementation.
/// * `sandbox_dir` - Sandbox directory path.
/// * `ocaml_units` - Staged `.mli` and `.ml` filenames relative to `sandbox_dir`.
fn purge_ocaml_unit_intermediates(fs: &dyn FsPort, sandbox_dir: &Path, ocaml_units: &[String]) {
    let host_cwd = std::env::current_dir().unwrap_or_default();
    let abs_sandbox = absolutize_dir_with_cwd(sandbox_dir, &host_cwd);
    for unit_name in ocaml_units {
        let base_rel = sandbox_dir.join(unit_name);
        let base_abs = abs_sandbox.join(unit_name);
        for ext in ["cmi", "ocmi", "cmx", "ocmx", "cmo", "ocmo", "o", "obj"] {
            let _ = fs.remove_file(&base_rel.with_extension(ext));
            let _ = fs.remove_file(&base_abs.with_extension(ext));
        }
    }
}

/// Executes [`OracleRunMode::CompareOlangVsNative`] inside `ctx.sandbox`.
///
/// # Arguments
/// * `ctx` - [`TwoWayExecContext`] holding directives, staged inputs, and toolchain paths.
/// * `fs` - [`FsPort`] implementation used to purge intermediate `.cmi`/`.cmx` artifacts between legs.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Verified reference [`NormalizedExecution`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`], [`OlangError::OracleCalibrationFailure`], [`OlangError::OracleComparisonMismatch`], or process errors.
fn execute_compare_mode(
    ctx: &TwoWayExecContext<'_>,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<NormalizedExecution> {
    let Some(olang_bin) = ctx.toolchain.olang_bin.as_deref() else {
        return Err(OlangError::CliUsage {
            tool: "olang-oracle",
            message: String::from("CompareOlangVsNative requires --olang-bin"),
        });
    };
    let nat_exec = compile_and_execute(
        &NativeExecConfig {
            compiler_bin: &ctx.toolchain.ocamlopt_bin,
            extra_flags: &[],
            backtrace_mode: ctx.backtrace_mode,
            exe_name: "nat.exe",
        },
        &ctx.staged.all_inputs,
        &ctx.directives.run_args,
        ctx.sandbox,
        runner,
    )?;
    verify_reference_expectations(ctx.raw_path, ctx.directives, &nat_exec)?;
    purge_ocaml_unit_intermediates(fs, ctx.sandbox.as_path(), &ctx.staged.ocaml_units);
    match &ctx.toolchain.target_mode {
        OracleTargetMode::HostNative => {
            let olang_exec = compile_and_execute(
                &NativeExecConfig {
                    compiler_bin: olang_bin,
                    extra_flags: &[],
                    backtrace_mode: ctx.backtrace_mode,
                    exe_name: "olang.exe",
                },
                &ctx.staged.all_inputs,
                &ctx.directives.run_args,
                ctx.sandbox,
                runner,
            )?;
            verify_candidate_parity(
                ctx.raw_path,
                "olang",
                ctx.policy,
                ctx.backtrace_mode,
                &ctx.staged.user_ml_basenames,
                &olang_exec,
                &nat_exec,
            )?;
        }
        OracleTargetMode::WasmWasi {
            triple,
            wasmtime_bin,
            wasi_sysroot,
            extra_driver_flags,
        } => {
            let olang_exec = compile_and_execute_wasm_wasi(
                &WasmWasiExecConfig {
                    olang_bin,
                    triple,
                    wasmtime_bin,
                    wasi_sysroot: wasi_sysroot.as_deref(),
                    extra_driver_flags,
                    backtrace_mode: ctx.backtrace_mode,
                },
                &ctx.staged.all_inputs,
                &ctx.directives.run_args,
                ctx.sandbox,
                runner,
            )?;
            verify_portable_candidate_parity(
                ctx.raw_path,
                "olang wasm",
                ctx.policy,
                ctx.backtrace_mode,
                &olang_exec,
                &nat_exec,
            )?;
        }
    }
    Ok(nat_exec)
}

/// Runs the black-box differential oracle over a single `.ml` file (plus any inline `EXTRA-UNITS:`).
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
    run_diff_oracle_multi(
        &[],
        test_path,
        mode,
        policy,
        toolchain,
        sandbox,
        (fs, runner),
    )
}

/// Runs the black-box differential oracle with explicit preceding `.mli` / `.ml` compilation units.
///
/// Merges `extra_unit_paths` ahead of any inline `(* EXTRA-UNITS: ... *)` directives declared in
/// `test_path`, and honors [`OracleToolchain::backtrace_mode`] (or `(* BACKTRACE-PARITY: ... *)`).
///
/// # Arguments
/// * `extra_unit_paths` - Preceding `.mli` / `.ml` unit paths staged and compiled before `test_path`.
/// * `test_path` - Validated primary `.ml` conformance test path.
/// * `mode` - [`OracleRunMode`] (`CalibrateBytecodeVsNative` or `CompareOlangVsNative`).
/// * `policy` - [`ConcurrencyOutputPolicy`] governing stdout comparison.
/// * `toolchain` - Reference OCaml 5 and optional `olang` toolchain configuration.
/// * `sandbox` - Isolated temporary sandbox directory.
/// * `ports` - `(fs, runner)` filesystem and process boundary ports.
///
/// # Returns
/// Verified [`NormalizedExecution`] from `ocamlopt.opt`.
///
/// # Errors
/// Returns [`OlangError::OracleCalibrationFailure`], [`OlangError::OracleComparisonMismatch`], or I/O/process errors.
pub fn run_diff_oracle_multi(
    extra_unit_paths: &[PathBuf],
    test_path: &OcamlSourcePath,
    mode: OracleRunMode,
    policy: ConcurrencyOutputPolicy,
    toolchain: &OracleToolchain,
    sandbox: &SandboxDirPath,
    ports: (&dyn FsPort, &dyn ProcessPort),
) -> OlangResult<NormalizedExecution> {
    let (fs, runner) = ports;
    let raw_path = test_path.as_path();
    let source = fs.read_to_string(raw_path)?;
    let directives = parse_test_directives(raw_path, &source)?;
    let mut combined_units = Vec::with_capacity(
        extra_unit_paths
            .len()
            .saturating_add(directives.extra_units.len()),
    );
    combined_units.extend_from_slice(extra_unit_paths);
    combined_units.extend(directives.extra_units.iter().cloned());
    let effective_bt = directives
        .backtrace_override
        .unwrap_or(toolchain.backtrace_mode);
    let staged = stage_test_inputs(
        raw_path,
        &source,
        &directives.c_stubs,
        &combined_units,
        sandbox,
        fs,
    )?;

    let ctx = TwoWayExecContext {
        raw_path,
        policy,
        backtrace_mode: effective_bt,
        directives: &directives,
        staged: &staged,
        toolchain,
        sandbox,
    };
    let result = match mode {
        OracleRunMode::CalibrateBytecodeVsNative => execute_calibrate_mode(&ctx, runner),
        OracleRunMode::CompareOlangVsNative => execute_compare_mode(&ctx, fs, runner),
    };
    let _ = fs.remove_dir_all(sandbox.as_path());
    result
}

/// Bundled execution context for [`execute_four_way_legs`].
struct FourWayExecContext<'a> {
    /// Primary `.ml` test path for diagnostics.
    raw_path: &'a Path,
    /// Output comparison policy (`DeterministicExact`, `UnorderedLineMultiset`, `ExitStatusOnly`).
    policy: ConcurrencyOutputPolicy,
    /// Active [`BacktraceParityMode`] (`Suppressed` or `Enabled`).
    backtrace_mode: BacktraceParityMode,
    /// Parsed inline [`TestHeaderDirectives`].
    directives: &'a TestHeaderDirectives,
    /// Staged sandbox input filenames.
    staged: &'a StagedSandboxInputs,
    /// Four-way [`FourWayToolchain`].
    toolchain: &'a FourWayToolchain,
    /// Sandbox directory path.
    sandbox: &'a SandboxDirPath,
}

/// Executes all 4 engines (`ocamlopt.opt`, `olang` native, `olang` Wasm/`wasmtime`, `olang-bc` VM) and checks parity.
///
/// # Arguments
/// * `ctx` - [`FourWayExecContext`] holding directives, staged inputs, and 4-engine toolchain paths.
/// * `fs` - [`FsPort`] implementation used to purge intermediate `.cmi`/`.cmx` artifacts between legs.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Verified [`FourWayExecutionReport`].
///
/// # Errors
/// Returns [`OlangError::OracleCalibrationFailure`], [`OlangError::OracleComparisonMismatch`], or process errors.
fn execute_four_way_legs(
    ctx: &FourWayExecContext<'_>,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<FourWayExecutionReport> {
    let ocamlopt_native = compile_and_execute(
        &NativeExecConfig {
            compiler_bin: &ctx.toolchain.ocamlopt_bin,
            extra_flags: &[],
            backtrace_mode: ctx.backtrace_mode,
            exe_name: "nat.exe",
        },
        &ctx.staged.all_inputs,
        &ctx.directives.run_args,
        ctx.sandbox,
        runner,
    )?;
    verify_reference_expectations(ctx.raw_path, ctx.directives, &ocamlopt_native)?;
    purge_ocaml_unit_intermediates(fs, ctx.sandbox.as_path(), &ctx.staged.ocaml_units);

    let olang_native = compile_and_execute(
        &NativeExecConfig {
            compiler_bin: &ctx.toolchain.olang_bin,
            extra_flags: &[],
            backtrace_mode: ctx.backtrace_mode,
            exe_name: "olang.exe",
        },
        &ctx.staged.all_inputs,
        &ctx.directives.run_args,
        ctx.sandbox,
        runner,
    )?;
    verify_candidate_parity(
        ctx.raw_path,
        "olang native",
        ctx.policy,
        ctx.backtrace_mode,
        &ctx.staged.user_ml_basenames,
        &olang_native,
        &ocamlopt_native,
    )?;
    purge_ocaml_unit_intermediates(fs, ctx.sandbox.as_path(), &ctx.staged.ocaml_units);

    let olang_wasm = compile_and_execute_wasm_wasi(
        &WasmWasiExecConfig {
            olang_bin: &ctx.toolchain.olang_bin,
            triple: &ctx.toolchain.wasm_triple,
            wasmtime_bin: &ctx.toolchain.wasmtime_bin,
            wasi_sysroot: ctx.toolchain.wasi_sysroot.as_deref(),
            extra_driver_flags: &ctx.toolchain.wasm_extra_flags,
            backtrace_mode: ctx.backtrace_mode,
        },
        &ctx.staged.all_inputs,
        &ctx.directives.run_args,
        ctx.sandbox,
        runner,
    )?;
    verify_portable_candidate_parity(
        ctx.raw_path,
        "olang wasm",
        ctx.policy,
        ctx.backtrace_mode,
        &olang_wasm,
        &ocamlopt_native,
    )?;
    purge_ocaml_unit_intermediates(fs, ctx.sandbox.as_path(), &ctx.staged.ocaml_units);

    let olang_bytecode = compile_and_execute_bytecode_vm(
        &ctx.toolchain.olangc_bin,
        &ctx.toolchain.olangrun_bin,
        ctx.backtrace_mode,
        &ctx.staged.ocaml_units,
        ctx.sandbox,
        runner,
    )?;
    verify_portable_candidate_parity(
        ctx.raw_path,
        "olang-bc",
        ctx.policy,
        ctx.backtrace_mode,
        &olang_bytecode,
        &ocamlopt_native,
    )?;

    Ok(FourWayExecutionReport {
        ocamlopt_native,
        olang_native,
        olang_wasm,
        olang_bytecode,
    })
}

/// Runs the 4-way differential oracle (`ocamlopt.opt`, `olang` native, `olang` Wasm/`wasmtime`, `olang-bc` VM).
///
/// # Arguments
/// * `test_path` - Validated primary `.ml` conformance test path.
/// * `policy` - [`ConcurrencyOutputPolicy`] governing `stdout` comparison.
/// * `toolchain` - [`FourWayToolchain`] describing all 4 engines.
/// * `sandbox` - Isolated temporary sandbox directory.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Verified [`FourWayExecutionReport`] across all 4 engines.
///
/// # Errors
/// Returns [`OlangError::OracleCalibrationFailure`], [`OlangError::OracleComparisonMismatch`], or I/O/process errors.
pub fn run_four_way_diff_oracle(
    test_path: &OcamlSourcePath,
    policy: ConcurrencyOutputPolicy,
    toolchain: &FourWayToolchain,
    sandbox: &SandboxDirPath,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<FourWayExecutionReport> {
    run_four_way_diff_oracle_multi(&[], test_path, policy, toolchain, sandbox, fs, runner)
}

/// Runs the 4-way differential oracle with explicit preceding `.mli` / `.ml` compilation units.
///
/// # Arguments
/// * `extra_unit_paths` - Preceding `.mli` / `.ml` unit paths staged and compiled before `test_path`.
/// * `test_path` - Validated primary `.ml` conformance test path.
/// * `policy` - [`ConcurrencyOutputPolicy`] governing `stdout` comparison.
/// * `toolchain` - [`FourWayToolchain`] describing all 4 engines.
/// * `sandbox` - Isolated temporary sandbox directory.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Verified [`FourWayExecutionReport`] across all 4 engines.
///
/// # Errors
/// Returns [`OlangError::OracleCalibrationFailure`], [`OlangError::OracleComparisonMismatch`], or I/O/process errors.
pub fn run_four_way_diff_oracle_multi(
    extra_unit_paths: &[PathBuf],
    test_path: &OcamlSourcePath,
    policy: ConcurrencyOutputPolicy,
    toolchain: &FourWayToolchain,
    sandbox: &SandboxDirPath,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<FourWayExecutionReport> {
    let raw_path = test_path.as_path();
    let source = fs.read_to_string(raw_path)?;
    let directives = parse_test_directives(raw_path, &source)?;
    let mut combined_units = Vec::with_capacity(
        extra_unit_paths
            .len()
            .saturating_add(directives.extra_units.len()),
    );
    combined_units.extend_from_slice(extra_unit_paths);
    combined_units.extend(directives.extra_units.iter().cloned());
    let effective_bt = directives
        .backtrace_override
        .unwrap_or(toolchain.backtrace_mode);
    let staged = stage_test_inputs(
        raw_path,
        &source,
        &directives.c_stubs,
        &combined_units,
        sandbox,
        fs,
    )?;

    let ctx = FourWayExecContext {
        raw_path,
        policy,
        backtrace_mode: effective_bt,
        directives: &directives,
        staged: &staged,
        toolchain,
        sandbox,
    };
    let report = execute_four_way_legs(&ctx, fs, runner);
    let _ = fs.remove_dir_all(sandbox.as_path());
    report
}
