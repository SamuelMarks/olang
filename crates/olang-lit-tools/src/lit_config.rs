// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `tests/lit.site.cfg.py` generator validating LLVM 23 `FileCheck`, `olang`, and `WebAssembly` tools.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;

/// `WebAssembly` SDK, `Binaryen`, `Wasmtime`, and Cargo target environment keys forwarded into `llvm-lit`.
pub const LIT_PASSTHROUGH_ENV_KEYS: [&str; 6] = [
    "WASI_SDK_PATH",
    "WASI_SYSROOT",
    "BINARYEN_ROOT",
    "WASMTIME_HOME",
    "OLANG_WASM_LD",
    "CARGO_TARGET_DIR",
];

/// Cross-compiled `libolang_rt.a` target triples paired with their `llvm-lit` `REQUIRES:` feature names.
pub const LIT_WASM_RT_FEATURES: [(&str, &str); 4] = [
    ("wasm32-wasip1", "wasm-rt-wasip1"),
    ("wasm32-wasip1-threads", "wasm-rt-wasip1-threads"),
    ("wasm32-wasip2", "wasm-rt-wasip2"),
    ("wasm32-unknown-unknown", "wasm-rt-unknown"),
];

/// Validated toolchain paths written into `tests/lit.site.cfg.py` for `llvm-lit`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LitSitePaths {
    /// Root directory of the `olang` repository.
    pub repo_root: PathBuf,
    /// Scratch execution directory (`target/lit`).
    pub lit_exec_root: PathBuf,
    /// Compiled top-level `olang` compiler driver executable path.
    pub olang_bin: PathBuf,
    /// Compiled `olang-fc1` executable path.
    pub olang_fc1_bin: PathBuf,
    /// Compiled `olang-opt` executable path.
    pub olang_opt_bin: PathBuf,
    /// Compiled `olang-test` executable path.
    pub olang_test_bin: PathBuf,
    /// LLVM 23 `FileCheck` executable path.
    pub filecheck_bin: PathBuf,
}

/// Optional `WebAssembly` tools, cross-built frontend artifacts, and `llvm-lit` features discovered on disk.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LitWasmDiscovery {
    /// Discovered `wasmtime` CLI executable path (`%wasmtime`).
    pub wasmtime_bin: Option<PathBuf>,
    /// Discovered `Binaryen` `wasm-opt` CLI executable path (`%wasm_opt`).
    pub wasm_opt_bin: Option<PathBuf>,
    /// Discovered `Node.js` `node` CLI executable path (`%node`).
    pub node_bin: Option<PathBuf>,
    /// Cross-built `wasm32-unknown-unknown` `olang_frontend_wasm.wasm` artifact (`%olang_frontend_wasm`).
    pub olang_frontend_wasm: Option<PathBuf>,
    /// Repository `olang-frontend.mjs` ES module wrapper path (`%olang_frontend_mjs`).
    pub olang_frontend_mjs: PathBuf,
    /// Cross-built `wasm32-wasip1` `olang-check.wasm` CLI artifact (`%olang_check_wasm`).
    pub olang_check_wasm: Option<PathBuf>,
    /// Sanitized `WebAssembly` and Cargo environment variables forwarded into `config.environment`.
    pub forwarded_env: BTreeMap<String, String>,
    /// Feature tokens (`"wasmtime"`, `"wasm-opt"`, `"wasi-sdk"`, `"wasm-rt-*"`, etc.) enabled for `llvm-lit`.
    pub available_features: BTreeSet<String>,
}

/// Performs a case-insensitive lookup of `key` in `env_vars`, ignoring empty values.
///
/// # Arguments
/// * `env_vars` - Environment key/value map to query.
/// * `key` - Environment variable name to match case-insensitively.
///
/// # Returns
/// `Some(value)` when `key` is present and non-empty, or `None` otherwise.
fn lookup_non_empty_env<'a>(env_vars: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    for (cand_key, val) in env_vars {
        if cand_key.eq_ignore_ascii_case(key) {
            return (!val.is_empty()).then_some(val.as_str());
        }
    }
    None
}

/// Appends non-empty directories from `PATH` in `env_vars` to `out`.
///
/// # Arguments
/// * `out` - Destination search-directory buffer.
/// * `env_vars` - Environment map queried for `PATH`.
fn append_split_path_dirs(out: &mut Vec<PathBuf>, env_vars: &BTreeMap<String, String>) {
    if let Some(raw_path) = lookup_non_empty_env(env_vars, "PATH") {
        for entry in std::env::split_paths(raw_path) {
            if !entry.as_os_str().is_empty() {
                out.push(entry);
            }
        }
    }
}

/// Probes `dirs` in order for `<stem>` or `<stem>.exe` on `fs`.
///
/// # Arguments
/// * `dirs` - Ordered candidate bin directories.
/// * `stem` - Executable stem without platform suffix (e.g. `"wasmtime"`).
/// * `fs` - [`FsPort`] used to test file existence.
///
/// # Returns
/// First existing executable [`PathBuf`], or `None` if absent from all directories.
fn probe_executable_in_dirs(dirs: &[PathBuf], stem: &str, fs: &dyn FsPort) -> Option<PathBuf> {
    let exe_name = format!("{stem}.exe");
    for dir in dirs {
        for file_name in [stem, exe_name.as_str()] {
            let candidate = dir.join(file_name);
            if fs.exists(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

/// Checks whether a `wasi-sdk` sysroot is installed via environment variables or standard SDK prefixes.
///
/// # Arguments
/// * `repo_root` - Workspace or SDK root directory.
/// * `env_vars` - Environment map inspected for `WASI_SYSROOT` and `WASI_SDK_PATH`.
/// * `fs` - [`FsPort`] used to check directory existence.
///
/// # Returns
/// `true` if any candidate `wasi-sysroot` directory exists on `fs`.
fn has_wasi_sdk(repo_root: &Path, env_vars: &BTreeMap<String, String>, fs: &dyn FsPort) -> bool {
    let mut sysroots = Vec::new();
    if let Some(explicit) = lookup_non_empty_env(env_vars, "WASI_SYSROOT") {
        sysroots.push(PathBuf::from(explicit));
    }
    if let Some(sdk_root) = lookup_non_empty_env(env_vars, "WASI_SDK_PATH") {
        sysroots.push(Path::new(sdk_root).join("share").join("wasi-sysroot"));
    }
    sysroots.push(repo_root.join("share").join("olang").join("wasi-sysroot"));
    sysroots.push(PathBuf::from("/opt/wasi-sdk/share/wasi-sysroot"));
    sysroots.iter().any(|cand| fs.exists(cand))
}

/// Collects candidate Cargo target directories in priority order for cross-built `WebAssembly` artifacts.
///
/// # Arguments
/// * `paths` - Validated [`LitSitePaths`].
/// * `env_vars` - Environment map inspected for `CARGO_TARGET_DIR`.
///
/// # Returns
/// Ordered list of candidate Cargo `target` root directories.
fn collect_target_dirs(paths: &LitSitePaths, env_vars: &BTreeMap<String, String>) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(cargo_target) = lookup_non_empty_env(env_vars, "CARGO_TARGET_DIR") {
        dirs.push(PathBuf::from(cargo_target));
    }
    if let Some(bin_target) = paths.olang_bin.parent().and_then(Path::parent) {
        dirs.push(bin_target.to_path_buf());
    }
    dirs.push(paths.repo_root.join("target"));
    dirs
}

/// Checks whether `libolang_rt.a` has been cross-compiled or staged for `triple`.
///
/// # Arguments
/// * `paths` - Validated [`LitSitePaths`].
/// * `target_dirs` - Candidate Cargo target directories.
/// * `triple` - Target `WebAssembly` triple string.
/// * `fs` - [`FsPort`] used to check archive existence.
///
/// # Returns
/// `true` if `libolang_rt.a` exists for `triple` in SDK `lib/` or Cargo `target/` directories.
fn has_wasm_rt_for_triple(
    paths: &LitSitePaths,
    target_dirs: &[PathBuf],
    triple: &str,
    fs: &dyn FsPort,
) -> bool {
    let mut candidates = vec![
        paths
            .repo_root
            .join("lib")
            .join(triple)
            .join("libolang_rt.a"),
    ];
    if let Some(exe_dir) = paths.olang_bin.parent() {
        candidates.push(exe_dir.join("lib").join(triple).join("libolang_rt.a"));
        if let Some(exe_parent) = exe_dir.parent() {
            candidates.push(exe_parent.join("lib").join(triple).join("libolang_rt.a"));
        }
    }
    for tdir in target_dirs {
        candidates.push(tdir.join(triple).join("release").join("libolang_rt.a"));
        candidates.push(tdir.join(triple).join("debug").join("libolang_rt.a"));
    }
    candidates.iter().any(|cand| fs.exists(cand))
}

/// Searches `target_dirs` (`release` then `debug`) and `share/olang/wasm/` for a cross-built `.wasm` artifact.
///
/// # Arguments
/// * `repo_root` - Workspace or SDK root directory.
/// * `target_dirs` - Candidate Cargo target directories.
/// * `triple` - Target `WebAssembly` triple directory name.
/// * `filename` - Expected `.wasm` filename.
/// * `fs` - [`FsPort`] used to test file existence.
///
/// # Returns
/// Discovered `.wasm` [`PathBuf`] when present, or `None`.
fn discover_wasm_artifact(
    repo_root: &Path,
    target_dirs: &[PathBuf],
    triple: &str,
    filename: &str,
    fs: &dyn FsPort,
) -> Option<PathBuf> {
    for tdir in target_dirs {
        for profile in ["release", "debug"] {
            let candidate = tdir.join(triple).join(profile).join(filename);
            if fs.exists(&candidate) {
                return Some(candidate);
            }
        }
    }
    let sdk_candidate = repo_root
        .join("share")
        .join("olang")
        .join("wasm")
        .join(filename);
    fs.exists(&sdk_candidate).then_some(sdk_candidate)
}

/// Discovers `Wasmtime`, `Binaryen` `wasm-opt`, `Node.js`, `wasi-sdk`, and cross-built `.wasm`/`libolang_rt.a` artifacts.
///
/// # Arguments
/// * `paths` - Validated [`LitSitePaths`] providing `repo_root` and `olang_bin`.
/// * `env_vars` - Host or test environment map.
/// * `fs` - [`FsPort`] used to probe tool and artifact paths.
///
/// # Returns
/// Populated [`LitWasmDiscovery`] describing available tools, forwarded env vars, and `llvm-lit` features.
#[must_use]
pub fn discover_lit_wasm_tools(
    paths: &LitSitePaths,
    env_vars: &BTreeMap<String, String>,
    fs: &dyn FsPort,
) -> LitWasmDiscovery {
    let mut wasmtime_dirs = Vec::new();
    if let Some(wt_home) = lookup_non_empty_env(env_vars, "WASMTIME_HOME") {
        wasmtime_dirs.push(Path::new(wt_home).join("bin"));
    }
    if let Some(home) = lookup_non_empty_env(env_vars, "HOME") {
        wasmtime_dirs.push(Path::new(home).join(".wasmtime").join("bin"));
    }
    if let Some(user_profile) = lookup_non_empty_env(env_vars, "USERPROFILE") {
        wasmtime_dirs.push(Path::new(user_profile).join(".wasmtime").join("bin"));
    }
    append_split_path_dirs(&mut wasmtime_dirs, env_vars);
    let wasmtime_bin = probe_executable_in_dirs(&wasmtime_dirs, "wasmtime", fs);

    let mut wasm_opt_dirs = Vec::new();
    if let Some(bin_root) = lookup_non_empty_env(env_vars, "BINARYEN_ROOT") {
        wasm_opt_dirs.push(Path::new(bin_root).join("bin"));
    }
    append_split_path_dirs(&mut wasm_opt_dirs, env_vars);
    let wasm_opt_bin = probe_executable_in_dirs(&wasm_opt_dirs, "wasm-opt", fs);

    let mut node_dirs = Vec::new();
    append_split_path_dirs(&mut node_dirs, env_vars);
    let node_bin = probe_executable_in_dirs(&node_dirs, "node", fs);

    let mut available_features = BTreeSet::new();
    if wasmtime_bin.is_some() {
        let _ = available_features.insert(String::from("wasmtime"));
    }
    if wasm_opt_bin.is_some() {
        let _ = available_features.insert(String::from("wasm-opt"));
    }
    if has_wasi_sdk(&paths.repo_root, env_vars, fs) {
        let _ = available_features.insert(String::from("wasi-sdk"));
    }
    if node_bin.is_some() {
        let _ = available_features.insert(String::from("node"));
    }

    let target_dirs = collect_target_dirs(paths, env_vars);
    for (triple, feature_name) in LIT_WASM_RT_FEATURES {
        if has_wasm_rt_for_triple(paths, &target_dirs, triple, fs) {
            let _ = available_features.insert(String::from(feature_name));
        }
    }

    let olang_frontend_wasm = discover_wasm_artifact(
        &paths.repo_root,
        &target_dirs,
        "wasm32-unknown-unknown",
        "olang_frontend_wasm.wasm",
        fs,
    );
    if olang_frontend_wasm.is_some() {
        let _ = available_features.insert(String::from("olang-frontend-wasm"));
    }

    let olang_check_wasm = discover_wasm_artifact(
        &paths.repo_root,
        &target_dirs,
        "wasm32-wasip1",
        "olang-check.wasm",
        fs,
    );
    if olang_check_wasm.is_some() {
        let _ = available_features.insert(String::from("olang-check-wasm"));
    }

    let mut forwarded_env = BTreeMap::new();
    for key in LIT_PASSTHROUGH_ENV_KEYS {
        if let Some(val) = lookup_non_empty_env(env_vars, key) {
            forwarded_env.insert(String::from(key), val.to_owned());
        }
    }

    let olang_frontend_mjs = paths
        .repo_root
        .join("crates")
        .join("olang-frontend-wasm")
        .join("js")
        .join("olang-frontend.mjs");

    LitWasmDiscovery {
        wasmtime_bin,
        wasm_opt_bin,
        node_bin,
        olang_frontend_wasm,
        olang_frontend_mjs,
        olang_check_wasm,
        forwarded_env,
        available_features,
    }
}

/// Escapes `\` and `"` inside `raw` for safe embedding in a double-quoted Python string literal.
///
/// Avoids Python raw-string `r"..."` `SyntaxError` when Windows directory environment variables carry
/// a trailing backslash (e.g. `D:\a\olang\target\`).
///
/// # Arguments
/// * `raw` - Unescaped filesystem path or environment variable value.
///
/// # Returns
/// Escaped content suitable for `"..."` in `lit.site.cfg.py`.
fn escape_python_str_literal(raw: &str) -> String {
    raw.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Appends optional `WebAssembly` tool attributes, forwarded env vars, and features to `py`.
///
/// # Arguments
/// * `py` - Mutable Python `lit.site.cfg.py` buffer.
/// * `wasm` - Discovered [`LitWasmDiscovery`] settings.
fn append_wasm_site_cfg_lines(py: &mut String, wasm: &LitWasmDiscovery) {
    let _ = writeln!(
        py,
        r#"config.olang_frontend_mjs = "{}""#,
        escape_python_str_literal(&wasm.olang_frontend_mjs.display().to_string())
    );
    for (attr, opt_path) in [
        ("wasmtime_bin", &wasm.wasmtime_bin),
        ("wasm_opt_bin", &wasm.wasm_opt_bin),
        ("node_bin", &wasm.node_bin),
        ("olang_frontend_wasm", &wasm.olang_frontend_wasm),
        ("olang_check_wasm", &wasm.olang_check_wasm),
    ] {
        if let Some(resolved) = opt_path {
            let _ = writeln!(
                py,
                r#"config.{attr} = "{}""#,
                escape_python_str_literal(&resolved.display().to_string())
            );
        }
    }
    for (env_key, env_val) in &wasm.forwarded_env {
        let _ = writeln!(
            py,
            r#"config.environment["{}"] = "{}""#,
            escape_python_str_literal(env_key),
            escape_python_str_literal(env_val)
        );
    }
    for feat in &wasm.available_features {
        let _ = writeln!(py, r#"config.available_features.add("{feat}")"#);
    }
}

/// Generates `tests/lit.site.cfg.py` using an explicit `env_vars` map for `WebAssembly` discovery.
///
/// # Arguments
/// * `site_cfg_path` - Destination path (`<repo>/tests/lit.site.cfg.py`).
/// * `paths` - Toolchain paths to embed.
/// * `env_vars` - Environment variable map used to probe `Wasmtime`, `Binaryen`, `Node.js`, and `wasi-sdk`.
/// * `fs` - [`FsPort`] used to verify binary existence and write the config file.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if any required binary path does not exist, or [`OlangError::Io`] on write error.
pub fn write_lit_site_cfg_with_env(
    site_cfg_path: &Path,
    paths: &LitSitePaths,
    env_vars: &BTreeMap<String, String>,
    fs: &dyn FsPort,
) -> OlangResult<()> {
    for (label, bin_path) in [
        ("olang", &paths.olang_bin),
        ("olang-fc1", &paths.olang_fc1_bin),
        ("olang-opt", &paths.olang_opt_bin),
        ("olang-test", &paths.olang_test_bin),
        ("FileCheck", &paths.filecheck_bin),
    ] {
        if !fs.exists(bin_path) {
            return Err(OlangError::CliUsage {
                tool: "configure-lit",
                message: format!(
                    "required binary '{label}' not found at '{}'",
                    bin_path.display()
                ),
            });
        }
    }

    let wasm = discover_lit_wasm_tools(paths, env_vars, fs);
    let main_cfg = paths.repo_root.join("tests").join("lit.cfg.py");
    let mut py = String::new();
    let _ = writeln!(
        py,
        "# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception"
    );
    let _ = writeln!(py, r#""""Generated lit site configuration for olang.""""#);
    let _ = writeln!(py, "from __future__ import annotations");
    for (attr, val_path) in [
        ("olang_src_root", &paths.repo_root),
        ("olang_obj_root", &paths.lit_exec_root),
        ("olang_bin", &paths.olang_bin),
        ("olang_fc1_bin", &paths.olang_fc1_bin),
        ("olang_opt_bin", &paths.olang_opt_bin),
        ("olang_test_bin", &paths.olang_test_bin),
        ("filecheck_bin", &paths.filecheck_bin),
    ] {
        let _ = writeln!(
            py,
            r#"config.{attr} = "{}""#,
            escape_python_str_literal(&val_path.display().to_string())
        );
    }
    append_wasm_site_cfg_lines(&mut py, &wasm);
    let _ = writeln!(
        py,
        r#"lit_config.load_config(config, "{}")"#,
        escape_python_str_literal(&main_cfg.display().to_string())
    );

    fs.write_bytes(site_cfg_path, py.as_bytes())
}

/// Generates `tests/lit.site.cfg.py` after verifying that all required binaries exist on disk.
///
/// # Arguments
/// * `site_cfg_path` - Destination path (`<repo>/tests/lit.site.cfg.py`).
/// * `paths` - Toolchain paths to embed.
/// * `fs` - [`FsPort`] used to verify binary existence and write the config file.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if any binary path does not exist, or [`OlangError::Io`] on write error.
pub fn write_lit_site_cfg(
    site_cfg_path: &Path,
    paths: &LitSitePaths,
    fs: &dyn FsPort,
) -> OlangResult<()> {
    let host_env: BTreeMap<String, String> = std::env::vars().collect();
    write_lit_site_cfg_with_env(site_cfg_path, paths, &host_env, fs)
}
