# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Primary llvm-lit configuration for the olang clean-room OCaml 5.x test suite.

Configures test suffixes (.mlir, .ml, .mli, .wat), scratch execution directory,
host and WebAssembly SDK environment propagation, tool discovery (Wasmtime,
Binaryen wasm-opt, Node.js), available feature tokens, and Flang-style tool
substitutions (%olang_opt, %olang_fc1, %olang_test, %olang_frontend_wasm,
%olang_frontend_mjs, %olang_check_wasm, %olang, %FileCheck, %wasmtime,
%wasm_opt, %node).
"""

import os
import shutil
import lit.discovery
import lit.formats


class OlangShTest(lit.formats.ShTest):
    """ShTest extension supporting both directory (`tests/`) and site-config (`tests/lit.site.cfg.py`) inputs."""

    def __reduce__(self):
        """Serialize as standard `lit.formats.ShTest` across macOS `spawn` worker processes."""
        return (lit.formats.ShTest, (self.execute_external,))

    def getTestsInDirectory(self, testSuite, path_in_suite, litConfig, localConfig):
        """Scan a suite directory without re-expanding `lit.site.cfg.py` or `lit.cfg.py`."""
        prev = getattr(self, "_in_dir_scan", False)
        self._in_dir_scan = True
        try:
            yield from super().getTestsInDirectory(
                testSuite, path_in_suite, litConfig, localConfig
            )
        finally:
            self._in_dir_scan = prev

    def getTestsForPath(self, testSuite, path_in_suite, litConfig, localConfig):
        """Expand a direct `lit.site.cfg.py` or `lit.cfg.py` CLI input to full suite discovery."""
        if not getattr(self, "_in_dir_scan", False) and path_in_suite in (
            ("lit.site.cfg.py",),
            ("lit.cfg.py",),
        ):
            yield from lit.discovery.getTestsInSuite(
                testSuite, (), litConfig, {}, {(testSuite, ()): localConfig}
            )
            return
        yield from super().getTestsForPath(
            testSuite, path_in_suite, litConfig, localConfig
        )


def format_tool_substitution(raw_path):
    """Normalize tool path separators and quote paths containing whitespace for lit ShTest.

    Args:
        raw_path: Raw executable path or fallback command name string.

    Returns:
        Forward-slash normalized path string, double-quoted when whitespace is present.
    """
    normalized = str(raw_path).replace("\\", "/")
    if any(ch.isspace() for ch in normalized) and not (
        normalized.startswith('"') and normalized.endswith('"')
    ):
        return f'"{normalized}"'
    return normalized


def lookup_env_value(key):
    """Fetch a non-empty environment variable from `config.environment` or `os.environ`."""
    val = config.environment.get(key) or os.environ.get(key)
    return val if val else None


def discover_external_tool(config_attr, stem, extra_dirs):
    """Locate an external CLI binary via site-config override, extra bin directories, or `PATH`."""
    configured = getattr(config, config_attr, None)
    if configured and os.path.isfile(configured):
        return configured
    for directory in extra_dirs:
        if directory:
            for candidate_name in (stem, f"{stem}.exe"):
                candidate = os.path.join(directory, candidate_name)
                if os.path.isfile(candidate):
                    return candidate
    search_path = lookup_env_value("PATH")
    return shutil.which(stem, path=search_path) or shutil.which(stem)


def resolve_sibling_tool(config_attr, stem):
    """Locate a workspace binary via site-config attribute, `%olang` sibling directory, or `PATH`."""
    configured = getattr(config, config_attr, None)
    if configured and os.path.isfile(configured):
        return configured
    olang_bin = getattr(config, "olang_bin", None)
    extra_dirs = [os.path.dirname(os.path.abspath(olang_bin))] if olang_bin else []
    return discover_external_tool(config_attr, stem, extra_dirs) or stem


def collect_cargo_target_dirs(repo_root):
    """Collect candidate Cargo `target/` directories for cross-built WebAssembly artifacts."""
    dirs = []
    cargo_target = lookup_env_value("CARGO_TARGET_DIR")
    if cargo_target:
        dirs.append(os.path.abspath(cargo_target))
    olang_bin = getattr(config, "olang_bin", None)
    if olang_bin and os.path.sep in str(olang_bin):
        dirs.append(os.path.dirname(os.path.dirname(os.path.abspath(olang_bin))))
    dirs.append(os.path.dirname(os.path.abspath(config.test_exec_root)))
    dirs.append(os.path.join(repo_root, "target"))
    unique_dirs = []
    for entry in dirs:
        if entry and entry not in unique_dirs:
            unique_dirs.append(entry)
    return unique_dirs


def has_wasi_sdk_installed(repo_root):
    """Check whether a `wasi-sdk` sysroot directory is available in env vars or standard SDK locations."""
    candidates = []
    explicit_sysroot = lookup_env_value("WASI_SYSROOT")
    if explicit_sysroot:
        candidates.append(explicit_sysroot)
    wasi_sdk_path = lookup_env_value("WASI_SDK_PATH")
    if wasi_sdk_path:
        candidates.append(os.path.join(wasi_sdk_path, "share", "wasi-sysroot"))
    candidates.append(os.path.join(repo_root, "share", "olang", "wasi-sysroot"))
    candidates.append("/opt/wasi-sdk/share/wasi-sysroot")
    return any(os.path.isdir(cand) for cand in candidates)


def has_wasm_runtime_archive(repo_root, target_dirs, triple):
    """Check whether cross-compiled `libolang_rt.a` exists for `triple`."""
    candidates = [os.path.join(repo_root, "lib", triple, "libolang_rt.a")]
    olang_bin = getattr(config, "olang_bin", None)
    if olang_bin:
        exe_dir = os.path.dirname(os.path.abspath(olang_bin))
        candidates.append(os.path.join(exe_dir, "lib", triple, "libolang_rt.a"))
        candidates.append(
            os.path.join(os.path.dirname(exe_dir), "lib", triple, "libolang_rt.a")
        )
    for tdir in target_dirs:
        candidates.append(os.path.join(tdir, triple, "release", "libolang_rt.a"))
        candidates.append(os.path.join(tdir, triple, "debug", "libolang_rt.a"))
    return any(os.path.isfile(cand) for cand in candidates)


def resolve_wasm_artifact(config_attr, repo_root, target_dirs, triple, filename):
    """Locate a cross-built `.wasm` artifact and report `(resolved_or_default_path, exists)`."""
    configured = getattr(config, config_attr, None)
    if configured and os.path.isfile(configured):
        return (configured, True)
    for tdir in target_dirs:
        for profile in ("release", "debug"):
            candidate = os.path.join(tdir, triple, profile, filename)
            if os.path.isfile(candidate):
                return (candidate, True)
    sdk_candidate = os.path.join(repo_root, "share", "olang", "wasm", filename)
    if os.path.isfile(sdk_candidate):
        return (sdk_candidate, True)
    default_tdir = target_dirs[0] if target_dirs else os.path.join(repo_root, "target")
    return (os.path.join(default_tdir, triple, "release", filename), False)


config.name = "olang"
config.test_format = OlangShTest(False)
config.suffixes = [".mlir", ".ml", ".mli", ".wat"]
config.excludes = [
    "Inputs",
    "CMakeLists.txt",
    "lit.cfg.py",
    "lit.site.cfg.py",
    "lit.site.cfg.py.in",
]

config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = getattr(
    config,
    "olang_obj_root",
    os.path.abspath(os.path.join(config.test_source_root, "..", "target", "lit")),
)

for env_key in (
    "PATH",
    "HOME",
    "TMPDIR",
    "SDKROOT",
    "DEVELOPER_DIR",
    "SystemRoot",
    "WINDIR",
    "SystemDrive",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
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
    "WASI_SDK_PATH",
    "WASI_SYSROOT",
    "BINARYEN_ROOT",
    "WASMTIME_HOME",
    "OLANG_WASM_LD",
    "CARGO_TARGET_DIR",
):
    env_val = os.environ.get(env_key)
    if env_val is not None:
        config.environment[env_key] = env_val

_repo_root = getattr(
    config,
    "olang_src_root",
    os.path.abspath(os.path.join(config.test_source_root, "..")),
)
_target_dirs = collect_cargo_target_dirs(_repo_root)

_wasmtime_extra_dirs = []
_wt_home = lookup_env_value("WASMTIME_HOME")
if _wt_home:
    _wasmtime_extra_dirs.append(os.path.join(_wt_home, "bin"))
for _home_var in ("HOME", "USERPROFILE"):
    _home_dir = lookup_env_value(_home_var)
    if _home_dir:
        _wasmtime_extra_dirs.append(os.path.join(_home_dir, ".wasmtime", "bin"))

_binaryen_extra_dirs = []
_binaryen_root = lookup_env_value("BINARYEN_ROOT")
if _binaryen_root:
    _binaryen_extra_dirs.append(os.path.join(_binaryen_root, "bin"))

_wasmtime_bin = discover_external_tool("wasmtime_bin", "wasmtime", _wasmtime_extra_dirs)
if _wasmtime_bin:
    config.available_features.add("wasmtime")

_wasm_opt_bin = discover_external_tool("wasm_opt_bin", "wasm-opt", _binaryen_extra_dirs)
if _wasm_opt_bin:
    config.available_features.add("wasm-opt")

_node_bin = discover_external_tool("node_bin", "node", ())
if _node_bin:
    config.available_features.add("node")

if has_wasi_sdk_installed(_repo_root):
    config.available_features.add("wasi-sdk")

for _wasm_triple, _wasm_feat in (
    ("wasm32-wasip1", "wasm-rt-wasip1"),
    ("wasm32-wasip1-threads", "wasm-rt-wasip1-threads"),
    ("wasm32-wasip2", "wasm-rt-wasip2"),
    ("wasm32-unknown-unknown", "wasm-rt-unknown"),
):
    if has_wasm_runtime_archive(_repo_root, _target_dirs, _wasm_triple):
        config.available_features.add(_wasm_feat)

_frontend_wasm_path, _has_frontend_wasm = resolve_wasm_artifact(
    "olang_frontend_wasm",
    _repo_root,
    _target_dirs,
    "wasm32-unknown-unknown",
    "olang_frontend_wasm.wasm",
)
if _has_frontend_wasm:
    config.available_features.add("olang-frontend-wasm")

_check_wasm_path, _has_check_wasm = resolve_wasm_artifact(
    "olang_check_wasm",
    _repo_root,
    _target_dirs,
    "wasm32-wasip1",
    "olang-check.wasm",
)
if _has_check_wasm:
    config.available_features.add("olang-check-wasm")

_frontend_mjs_path = getattr(
    config,
    "olang_frontend_mjs",
    os.path.join(
        _repo_root,
        "crates",
        "olang-frontend-wasm",
        "js",
        "olang-frontend.mjs",
    ),
)

config.substitutions.append(
    (
        "%olang_opt",
        format_tool_substitution(getattr(config, "olang_opt_bin", "olang-opt")),
    )
)
config.substitutions.append(
    (
        "%olang_fc1",
        format_tool_substitution(getattr(config, "olang_fc1_bin", "olang-fc1")),
    )
)
config.substitutions.append(
    (
        "%olang_test",
        format_tool_substitution(getattr(config, "olang_test_bin", "olang-test")),
    )
)
config.substitutions.append(
    ("%olang_frontend_wasm", format_tool_substitution(_frontend_wasm_path))
)
config.substitutions.append(
    ("%olang_frontend_mjs", format_tool_substitution(_frontend_mjs_path))
)
config.substitutions.append(
    ("%olang_check_wasm", format_tool_substitution(_check_wasm_path))
)
config.substitutions.append(
    (
        "%olang_bc",
        format_tool_substitution(resolve_sibling_tool("olang_bc_bin", "olang-bc")),
    )
)
config.substitutions.append(
    (
        "%olang_tools",
        format_tool_substitution(
            resolve_sibling_tool("olang_tools_bin", "olang-tools")
        ),
    )
)
config.substitutions.append(
    ("%olang", format_tool_substitution(getattr(config, "olang_bin", "olang")))
)
config.substitutions.append(
    (
        "%FileCheck",
        format_tool_substitution(getattr(config, "filecheck_bin", "FileCheck")),
    )
)
config.substitutions.append(
    ("%wasmtime", format_tool_substitution(_wasmtime_bin or "wasmtime"))
)
config.substitutions.append(
    ("%wasm_opt", format_tool_substitution(_wasm_opt_bin or "wasm-opt"))
)
config.substitutions.append(("%node", format_tool_substitution(_node_bin or "node")))
