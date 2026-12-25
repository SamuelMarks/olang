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

/// Backtrace parity modes, sandbox stream scrubbing, and inline test header directive parsing.
pub mod normalize;
/// Two-way and four-way differential sandbox compilation and execution engines.
pub mod runner;

pub use normalize::{
    BacktraceFrame, BacktraceParityMode, NormalizedExecution, TestHeaderDirectives,
    absolutize_binary_with_cwd, absolutize_dir_with_cwd, executions_equivalent,
    executions_equivalent_with_backtrace, extract_backtrace_file_line_frames,
    filter_user_backtrace_frames, is_backtrace_frame_line, normalize_stream, parse_test_directives,
    strip_backtrace_lines, strip_execution_backtraces,
};
pub use runner::{
    build_olangc_compile_args, build_olangrun_exec_args, build_wasm_olang_compile_args,
    build_wasmtime_run_args, filename_or_default, parent_dir_or_dot, resolve_companion_path,
    run_diff_oracle, run_diff_oracle_multi, run_four_way_diff_oracle,
    run_four_way_diff_oracle_multi,
};

use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::FsPort,
    process::{CommandSpec, ProcessPort, merge_essential_host_env_from},
};
use olang_types::{compiler::TargetTriple, modes::TimeoutMillis};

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
