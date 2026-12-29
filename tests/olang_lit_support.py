# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Strongly typed, dependency-injected llvm-lit configuration engine for olang.

Provides the unified ``OlangLitError`` exception type, ``Protocol`` ports for
filesystem probing and ``llvm-lit`` configuration objects, domain dataclasses
for WebAssembly target/runtime discovery, and pure configuration helpers so
100% of ``tests/lit.cfg.py`` logic is statically typed and unit-tested at
100.00% function, line, and branch coverage.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Final, NewType, Protocol, runtime_checkable

TargetTripleName = NewType("TargetTripleName", str)
FeatureToken = NewType("FeatureToken", str)


class OlangLitErrorKind(Enum):
    """Exhaustive discriminant enum for all Python lit-configuration errors."""

    INVALID_CONFIG_ROOT = "invalid-config-root"
    INVALID_TOOL_PATH = "invalid-tool-path"
    UNSUPPORTED_TARGET_TRIPLE = "unsupported-target-triple"
    SITE_CONFIG_LOAD_FAILURE = "site-config-load-failure"


class OlangLitError(Exception):
    """Single unified strongly typed exception for all olang Python tooling.

    Attributes:
        kind: Exhaustive ``OlangLitErrorKind`` category tag.
        context: Configuration attribute, tool name, or path being processed.
        detail: Actionable diagnostic explanation.
    """

    kind: OlangLitErrorKind
    context: str
    detail: str

    def __init__(self, kind: OlangLitErrorKind, context: str, detail: str) -> None:
        """Initialize an ``OlangLitError`` with structured kind, context, and detail.

        Args:
            kind: Exhaustive ``OlangLitErrorKind`` discriminant.
            context: Subject identifier (e.g. ``"config"`` or tool stem).
            detail: Human-readable failure description.
        """
        self.kind = kind
        self.context = context
        self.detail = detail
        super().__init__(self._render())

    def _render(self) -> str:
        """Format the canonical diagnostic message string.

        Returns:
            Formatted ``olang-lit-error[<kind>] (<context>): <detail>`` string.
        """
        return f"olang-lit-error[{self.kind.value}] ({self.context}): {self.detail}"

    def __str__(self) -> str:
        """Return the canonical formatted diagnostic message.

        Returns:
            Formatted diagnostic string.
        """
        return self._render()


@dataclass(frozen=True)
class WasmArtifactResolution:
    """Resolution outcome for a cross-compiled WebAssembly binary artifact.

    Attributes:
        path: Resolved existing path or deterministic default target fallback path.
        exists: Whether the artifact file currently exists on the probed filesystem.
    """

    path: str
    exists: bool


@dataclass(frozen=True)
class WasmRuntimeFeatureSpec:
    """Pairing of a WebAssembly target triple with its llvm-lit feature token.

    Attributes:
        triple: Target WebAssembly triple (e.g. ``wasm32-wasip1``).
        feature: Feature token added to ``config.available_features``.
    """

    triple: TargetTripleName
    feature: FeatureToken


PASSTHROUGH_HOST_ENV_KEYS: Final[tuple[str, ...]] = (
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
    "OLANG_WASM_COMPONENT_LD",
    "OLANG_RUSTC_SYSROOT",
    "CARGO_TARGET_DIR",
    "CARGO_HOME",
    "RUSTUP_HOME",
    "RUSTUP_TOOLCHAIN",
    "RUSTC",
)

WASM_RUNTIME_FEATURE_SPECS: Final[tuple[WasmRuntimeFeatureSpec, ...]] = (
    WasmRuntimeFeatureSpec(
        triple=TargetTripleName("wasm32-wasip1"),
        feature=FeatureToken("wasm-rt-wasip1"),
    ),
    WasmRuntimeFeatureSpec(
        triple=TargetTripleName("wasm32-wasip1-threads"),
        feature=FeatureToken("wasm-rt-wasip1-threads"),
    ),
    WasmRuntimeFeatureSpec(
        triple=TargetTripleName("wasm32-wasip2"),
        feature=FeatureToken("wasm-rt-wasip2"),
    ),
    WasmRuntimeFeatureSpec(
        triple=TargetTripleName("wasm32-unknown-unknown"),
        feature=FeatureToken("wasm-rt-unknown"),
    ),
)

SUPPORTED_WASM_TRIPLES: Final[frozenset[str]] = frozenset(
    spec.triple for spec in WASM_RUNTIME_FEATURE_SPECS
)


@runtime_checkable
class FsProbePort(Protocol):
    """Hexagonal filesystem and PATH-lookup port for deterministic lit configuration."""

    def is_file(self, path: str) -> bool:
        """Report whether ``path`` exists as a regular file.

        Args:
            path: Candidate filesystem path string.

        Returns:
            ``True`` if ``path`` is an existing regular file.
        """

    def is_dir(self, path: str) -> bool:
        """Report whether ``path`` exists as a directory.

        Args:
            path: Candidate directory path string.

        Returns:
            ``True`` if ``path`` is an existing directory.
        """

    def which(self, stem: str, search_path: str | None) -> str | None:
        """Search ``search_path`` (or default host PATH) for executable ``stem``.

        Args:
            stem: Executable command stem without directory prefix.
            search_path: Optional PATH-delimited search string.

        Returns:
            Resolved executable path string when found, or ``None``.
        """

    def abspath(self, path: str) -> str:
        """Normalize ``path`` to an absolute filesystem path string.

        Args:
            path: Relative or absolute filesystem path.

        Returns:
            Normalized absolute path string.
        """


@runtime_checkable
class TestingConfigPort(Protocol):
    """Structural protocol matching ``lit.TestingConfig.TestingConfig`` instances.

    Attributes:
        name: Suite display name.
        test_format: Configured ``ShTest`` test format object.
        suffixes: File extensions recognized as LIT test cases.
        excludes: File and directory basenames excluded from discovery.
        test_source_root: Root directory containing ``lit.cfg.py``.
        test_exec_root: Scratch output directory for LIT test execution.
        environment: Mutable environment variable dictionary for test subprocesses.
        available_features: Mutable set of enabled ``REQUIRES:`` feature tokens.
        substitutions: Mutable list of ``(pattern, replacement)`` pairs.
    """

    name: str
    test_format: object
    suffixes: list[str]
    excludes: list[str]
    test_source_root: str
    test_exec_root: str
    environment: MutableMapping[str, str]
    available_features: set[str]
    substitutions: list[tuple[str, str]]


class ShTestBaseClass:
    """Typed structural base class representing ``lit.formats.ShTest`` for subclass synthesis.

    Attributes:
        execute_external: Whether shell commands run in an external ``/bin/sh`` process.
    """

    execute_external: bool

    def __init__(self, execute_external: bool = False) -> None:
        """Initialize the base ``ShTest`` format state.

        Args:
            execute_external: External shell execution mode flag from ``llvm-lit``.
        """
        self.execute_external = execute_external

    def getTestsInDirectory(
        self,
        testSuite: object,
        path_in_suite: tuple[str, ...],
        litConfig: object,
        localConfig: object,
    ) -> Iterator[object]:
        """Yield discovered tests within ``path_in_suite``.

        Args:
            testSuite: Upstream ``lit.Test.TestSuite`` object.
            path_in_suite: Relative path components inside the suite.
            litConfig: Global ``lit.LitConfig.LitConfig`` instance.
            localConfig: Directory-scoped ``TestingConfig`` instance.

        Yields:
            Discovered ``lit.Test.Test`` objects.
        """
        yield (testSuite, path_in_suite, litConfig, localConfig)

    def getTestsForPath(
        self,
        testSuite: object,
        path_in_suite: tuple[str, ...],
        litConfig: object,
        localConfig: object,
    ) -> Iterator[object]:
        """Yield test items matching an explicit ``path_in_suite`` CLI target.

        Args:
            testSuite: Upstream ``lit.Test.TestSuite`` object.
            path_in_suite: Relative path components inside the suite.
            litConfig: Global ``lit.LitConfig.LitConfig`` instance.
            localConfig: Directory-scoped ``TestingConfig`` instance.

        Yields:
            Discovered ``lit.Test.Test`` objects for ``path_in_suite``.
        """
        yield (testSuite, path_in_suite, litConfig, localConfig)


SuiteDiscoveryFn = Callable[
    [
        object,
        tuple[str, ...],
        object,
        dict[object, object],
        dict[tuple[object, tuple[str, ...]], object],
    ],
    Iterator[object],
]


class HostFsProbe:
    """Production ``FsProbePort`` backed by ``pathlib.Path`` and ``shutil.which``."""

    def is_file(self, path: str) -> bool:
        """Report whether ``path`` is an existing regular file on the host OS.

        Args:
            path: Candidate file path.

        Returns:
            ``True`` when ``Path(path).is_file()`` holds.
        """
        return Path(path).is_file()

    def is_dir(self, path: str) -> bool:
        """Report whether ``path`` is an existing directory on the host OS.

        Args:
            path: Candidate directory path.

        Returns:
            ``True`` when ``Path(path).is_dir()`` holds.
        """
        return Path(path).is_dir()

    def which(self, stem: str, search_path: str | None) -> str | None:
        """Locate ``stem`` on ``search_path`` via ``shutil.which``.

        Args:
            stem: Executable command stem.
            search_path: Optional explicit ``PATH`` string.

        Returns:
            Resolved executable path or ``None``.
        """
        return shutil.which(stem, path=search_path)

    def abspath(self, path: str) -> str:
        """Convert ``path`` into an absolute normalized host path without resolving symlinks.

        Args:
            path: Input path string.

        Returns:
            Normalized absolute path string.
        """
        raw = Path(path)
        combined = raw if raw.is_absolute() else Path.cwd() / raw
        return os.path.normpath(str(combined))


def build_olang_sh_test_format(
    sh_test_cls: type,
    get_tests_in_suite_fn: SuiteDiscoveryFn,
    *,
    execute_external: bool = False,
) -> object:
    """Construct an ``OlangShTest`` instance subclassing ``sh_test_cls``.

    Supports passing either ``tests/`` or ``tests/lit.site.cfg.py`` on the ``lit`` CLI
    and serializes cleanly as ``sh_test_cls`` across macOS ``multiprocessing`` ``spawn``.

    Args:
        sh_test_cls: ``lit.formats.ShTest`` class (or ``ShTestBaseClass`` test double).
        get_tests_in_suite_fn: ``lit.discovery.getTestsInSuite`` callback.
        execute_external: Whether ``ShTest`` executes commands in external ``/bin/sh``.

    Returns:
        Instantiated ``OlangShTest`` format object.
    """

    def _reduce_sh_test(
        self: ShTestBaseClass,
    ) -> tuple[type, tuple[bool]]:
        """Serialize as ``sh_test_cls`` across ``spawn`` worker processes.

        Args:
            self: Active ``OlangShTest`` instance.

        Returns:
            Pickle reconstruction tuple ``(sh_test_cls, (self.execute_external,))``.
        """
        return (sh_test_cls, (bool(self.execute_external),))

    def _get_tests_in_directory(
        self: ShTestBaseClass,
        testSuite: object,
        path_in_suite: tuple[str, ...],
        litConfig: object,
        localConfig: object,
    ) -> Iterator[object]:
        """Scan a suite directory while guarding against recursive config re-expansion.

        Args:
            self: Active ``OlangShTest`` instance.
            testSuite: Active ``TestSuite`` object.
            path_in_suite: Relative directory tuple inside the suite.
            litConfig: Active ``LitConfig`` object.
            localConfig: Active ``TestingConfig`` object.

        Yields:
            Discovered test objects from ``sh_test_cls.getTestsInDirectory(...)``.
        """
        prev = bool(getattr(self, "_in_dir_scan", False))
        object.__setattr__(self, "_in_dir_scan", True)
        try:
            dir_method = "getTestsInDirectory"
            parent_fn = getattr(sh_test_cls, dir_method)
            yield from parent_fn(self, testSuite, path_in_suite, litConfig, localConfig)
        finally:
            object.__setattr__(self, "_in_dir_scan", prev)

    def _get_tests_for_path(
        self: ShTestBaseClass,
        testSuite: object,
        path_in_suite: tuple[str, ...],
        litConfig: object,
        localConfig: object,
    ) -> Iterator[object]:
        """Expand direct ``lit.site.cfg.py`` / ``lit.cfg.py`` CLI targets to full suite discovery.

        Args:
            self: Active ``OlangShTest`` instance.
            testSuite: Active ``TestSuite`` object.
            path_in_suite: Relative file path tuple inside the suite.
            litConfig: Active ``LitConfig`` object.
            localConfig: Active ``TestingConfig`` object.

        Yields:
            Discovered test objects for the full suite or the single file path.
        """
        in_scan = bool(getattr(self, "_in_dir_scan", False))
        if not in_scan and path_in_suite in (("lit.site.cfg.py",), ("lit.cfg.py",)):
            yield from get_tests_in_suite_fn(
                testSuite, (), litConfig, {}, {(testSuite, ()): localConfig}
            )
            return
        path_method = "getTestsForPath"
        parent_fn = getattr(sh_test_cls, path_method)
        yield from parent_fn(self, testSuite, path_in_suite, litConfig, localConfig)

    olang_sh_cls = type(
        "OlangShTest",
        (sh_test_cls,),
        {
            "__doc__": "ShTest subclass expanding direct lit.site.cfg.py CLI invocations.",
            "__reduce__": _reduce_sh_test,
            "getTestsInDirectory": _get_tests_in_directory,
            "getTestsForPath": _get_tests_for_path,
        },
    )
    return olang_sh_cls(execute_external)


def validate_non_empty_token(context: str, raw_value: str, kind: OlangLitErrorKind) -> str:
    """Validate that ``raw_value`` is non-empty and contains no NUL byte.

    Args:
        context: Configuration field or parameter label for diagnostics.
        raw_value: Candidate path or tool token string.
        kind: ``OlangLitErrorKind`` raised when validation fails.

    Returns:
        Validated ``raw_value`` string.

    Raises:
        OlangLitError: If ``raw_value`` is empty/whitespace or contains a NUL byte.
    """
    if not raw_value.strip() or "\x00" in raw_value:
        detail = "path or tool token must be non-empty and contain no NUL byte"
        raise OlangLitError(kind=kind, context=context, detail=detail)
    return raw_value


def validate_wasm_triple(triple: TargetTripleName) -> TargetTripleName:
    """Validate that ``triple`` is one of olang's supported WebAssembly triples.

    Args:
        triple: Candidate ``TargetTripleName``.

    Returns:
        Validated ``TargetTripleName``.

    Raises:
        OlangLitError: If ``triple`` is not in ``SUPPORTED_WASM_TRIPLES``.
    """
    if triple not in SUPPORTED_WASM_TRIPLES:
        detail = f"unsupported WebAssembly target triple '{triple}'"
        raise OlangLitError(
            kind=OlangLitErrorKind.UNSUPPORTED_TARGET_TRIPLE,
            context="wasm_triple",
            detail=detail,
        )
    return triple


def format_tool_substitution(raw_path: str) -> str:
    """Normalize tool path separators to forward slashes and quote paths with whitespace.

    Args:
        raw_path: Raw executable path or fallback command stem.

    Returns:
        Forward-slash normalized path string, double-quoted when whitespace is present.

    Raises:
        OlangLitError: If ``raw_path`` is blank or contains a NUL byte.
    """
    validated = validate_non_empty_token(
        "tool_substitution", raw_path, OlangLitErrorKind.INVALID_TOOL_PATH
    )
    normalized = validated.replace("\\", "/")
    has_space = any(ch.isspace() for ch in normalized)
    already_quoted = normalized.startswith('"') and normalized.endswith('"')
    if has_space and not already_quoted:
        return f'"{normalized}"'
    return normalized


def read_optional_str_attr(obj: object, attr_name: str) -> str | None:
    """Read an optional non-empty string attribute from ``obj``.

    Args:
        obj: Target configuration object.
        attr_name: Attribute identifier to query.

    Returns:
        Non-empty string value if ``getattr(obj, attr_name, None)`` is a non-empty ``str``,
        otherwise ``None``.
    """
    raw = getattr(obj, attr_name, None)
    if isinstance(raw, str) and raw:
        return raw
    return None


def lookup_env_value(
    config: TestingConfigPort,
    host_env: Mapping[str, str],
    key: str,
) -> str | None:
    """Fetch a non-empty environment variable from ``config.environment`` or ``host_env``.

    Args:
        config: Active ``TestingConfigPort`` instance.
        host_env: Host environment variable mapping.
        key: Environment variable name to look up.

    Returns:
        Non-empty environment variable value, or ``None`` if unset/empty.
    """
    cfg_val = config.environment.get(key)
    if cfg_val:
        return cfg_val
    host_val = host_env.get(key)
    if host_val:
        return host_val
    return None


def discover_external_tool(
    config: TestingConfigPort,
    host_env: Mapping[str, str],
    probe: FsProbePort,
    config_attr: str,
    stem: str,
    extra_dirs: Sequence[str],
) -> str | None:
    """Locate an external CLI binary via site-config override, ``extra_dirs``, or ``PATH``.

    Args:
        config: Active ``TestingConfigPort`` instance.
        host_env: Host environment variable mapping.
        probe: Filesystem and ``which`` probe port.
        config_attr: Optional site-config attribute name (e.g. ``"wasmtime_bin"``).
        stem: Executable filename stem (e.g. ``"wasmtime"``).
        extra_dirs: Ordered candidate binary directories probed before ``PATH``.

    Returns:
        Resolved executable path string when discovered, or ``None``.
    """
    configured = read_optional_str_attr(config, config_attr)
    if configured is not None and probe.is_file(configured):
        return configured
    for directory in extra_dirs:
        if directory:
            for candidate_name in (stem, f"{stem}.exe"):
                candidate = str(Path(directory, candidate_name))
                if probe.is_file(candidate):
                    return candidate
    search_path = lookup_env_value(config, host_env, "PATH")
    found_in_env = probe.which(stem, search_path)
    if found_in_env is not None:
        return found_in_env
    return probe.which(stem, None)


def resolve_sibling_tool(
    config: TestingConfigPort,
    host_env: Mapping[str, str],
    probe: FsProbePort,
    config_attr: str,
    stem: str,
) -> str:
    """Locate a workspace binary via site-config override, ``%olang`` sibling dir, or ``PATH``.

    Args:
        config: Active ``TestingConfigPort`` instance.
        host_env: Host environment variable mapping.
        probe: Filesystem and ``which`` probe port.
        config_attr: Site-config attribute name (e.g. ``"olang_bc_bin"``).
        stem: Executable stem fallback (e.g. ``"olang-bc"``).

    Returns:
        Discovered executable path, or ``stem`` if not found on disk.
    """
    configured = read_optional_str_attr(config, config_attr)
    if configured is not None and probe.is_file(configured):
        return configured
    olang_bin = read_optional_str_attr(config, "olang_bin")
    extra_dirs: list[str] = (
        [str(Path(probe.abspath(olang_bin)).parent)] if olang_bin is not None else []
    )
    discovered = discover_external_tool(config, host_env, probe, config_attr, stem, extra_dirs)
    return discovered if discovered is not None else stem


def collect_cargo_target_dirs(
    config: TestingConfigPort,
    host_env: Mapping[str, str],
    probe: FsProbePort,
    repo_root: str,
) -> list[str]:
    """Collect deduplicated candidate Cargo ``target/`` directories in priority order.

    Args:
        config: Active ``TestingConfigPort`` instance.
        host_env: Host environment variable mapping.
        probe: Filesystem probe port providing ``abspath``.
        repo_root: Validated repository root path string.

    Returns:
        Ordered list of unique candidate Cargo target directory paths.
    """
    candidates: list[str] = []
    cargo_target = lookup_env_value(config, host_env, "CARGO_TARGET_DIR")
    if cargo_target is not None:
        candidates.append(probe.abspath(cargo_target))
    olang_bin = read_optional_str_attr(config, "olang_bin")
    if olang_bin is not None and ("/" in olang_bin or "\\" in olang_bin):
        candidates.append(probe.abspath(str(Path(probe.abspath(olang_bin)).parent.parent)))
    candidates.append(probe.abspath(str(Path(probe.abspath(config.test_exec_root)).parent)))
    candidates.append(probe.abspath(str(Path(repo_root, "target"))))
    unique_dirs: list[str] = []
    for entry in candidates:
        if entry not in unique_dirs:
            unique_dirs.append(entry)
    return unique_dirs


def has_wasi_sdk_installed(
    config: TestingConfigPort,
    host_env: Mapping[str, str],
    probe: FsProbePort,
    repo_root: str,
) -> bool:
    """Report whether a ``wasi-sdk`` sysroot directory exists in env vars or SDK prefixes.

    Args:
        config: Active ``TestingConfigPort`` instance.
        host_env: Host environment variable mapping.
        probe: Filesystem probe port.
        repo_root: Repository root directory path.

    Returns:
        ``True`` if any candidate ``wasi-sysroot`` directory exists.
    """
    candidates: list[str] = []
    explicit_sysroot = lookup_env_value(config, host_env, "WASI_SYSROOT")
    if explicit_sysroot is not None:
        candidates.append(explicit_sysroot)
    wasi_sdk_path = lookup_env_value(config, host_env, "WASI_SDK_PATH")
    if wasi_sdk_path is not None:
        candidates.append(str(Path(wasi_sdk_path, "share", "wasi-sysroot")))
    candidates.append(str(Path(repo_root, "share", "olang", "wasi-sysroot")))
    candidates.append("/opt/wasi-sdk/share/wasi-sysroot")
    return any(probe.is_dir(cand) for cand in candidates)


def has_wasm_runtime_archive(
    config: TestingConfigPort,
    probe: FsProbePort,
    repo_root: str,
    target_dirs: Sequence[str],
    triple: TargetTripleName,
) -> bool:
    """Check whether cross-compiled ``libolang_rt.a`` exists for ``triple``.

    Args:
        config: Active ``TestingConfigPort`` instance.
        probe: Filesystem probe port.
        repo_root: Repository root directory path.
        target_dirs: Candidate Cargo ``target/`` directories.
        triple: Validated WebAssembly ``TargetTripleName``.

    Returns:
        ``True`` if ``libolang_rt.a`` exists in SDK ``lib/`` or Cargo ``target/`` directories.

    Raises:
        OlangLitError: If ``triple`` is not a supported WebAssembly target triple.
    """
    checked_triple = validate_wasm_triple(triple)
    candidates: list[str] = [str(Path(repo_root, "lib", checked_triple, "libolang_rt.a"))]
    olang_bin = read_optional_str_attr(config, "olang_bin")
    if olang_bin is not None:
        exe_dir = Path(probe.abspath(olang_bin)).parent
        candidates.append(str(exe_dir / "lib" / checked_triple / "libolang_rt.a"))
        candidates.append(str(exe_dir.parent / "lib" / checked_triple / "libolang_rt.a"))
    for tdir in target_dirs:
        candidates.append(str(Path(tdir, checked_triple, "release", "libolang_rt.a")))
        candidates.append(str(Path(tdir, checked_triple, "debug", "libolang_rt.a")))
    return any(probe.is_file(cand) for cand in candidates)


def resolve_wasm_artifact(
    config: TestingConfigPort,
    probe: FsProbePort,
    config_attr: str,
    repo_root: str,
    target_dirs: Sequence[str],
    triple: TargetTripleName,
    filename: str,
) -> WasmArtifactResolution:
    """Locate a cross-built ``.wasm`` artifact across site overrides, ``target/``, and SDK dirs.

    Args:
        config: Active ``TestingConfigPort`` instance.
        probe: Filesystem probe port.
        config_attr: Optional site-config override attribute name.
        repo_root: Repository root directory path.
        target_dirs: Candidate Cargo ``target/`` directories.
        triple: Validated WebAssembly ``TargetTripleName``.
        filename: Expected ``.wasm`` filename.

    Returns:
        ``WasmArtifactResolution`` recording the resolved or fallback path and existence flag.

    Raises:
        OlangLitError: If ``triple`` is unsupported or ``filename`` is invalid.
    """
    checked_triple = validate_wasm_triple(triple)
    checked_name = validate_non_empty_token(
        "wasm_filename", filename, OlangLitErrorKind.INVALID_TOOL_PATH
    )
    configured = read_optional_str_attr(config, config_attr)
    if configured is not None and probe.is_file(configured):
        return WasmArtifactResolution(path=configured, exists=True)
    for tdir in target_dirs:
        for profile in ("release", "debug"):
            candidate = str(Path(tdir, checked_triple, profile, checked_name))
            if probe.is_file(candidate):
                return WasmArtifactResolution(path=candidate, exists=True)
    sdk_candidate = str(Path(repo_root, "share", "olang", "wasm", checked_name))
    if probe.is_file(sdk_candidate):
        return WasmArtifactResolution(path=sdk_candidate, exists=True)
    default_tdir = target_dirs[0] if target_dirs else str(Path(repo_root, "target"))
    fallback = str(Path(default_tdir, checked_triple, "release", checked_name))
    return WasmArtifactResolution(path=fallback, exists=False)


def _configure_wasm_features_and_paths(
    config: TestingConfigPort,
    host_env: Mapping[str, str],
    probe: FsProbePort,
    repo_root: str,
    target_dirs: Sequence[str],
) -> tuple[str, str, str, str, str, str]:
    """Discover WebAssembly tools/artifacts, populate ``available_features``, and return tool paths.

    Args:
        config: Active ``TestingConfigPort`` instance.
        host_env: Host environment variable mapping.
        probe: Filesystem and ``which`` probe port.
        repo_root: Validated repository root path.
        target_dirs: Candidate Cargo ``target/`` directories.

    Returns:
        Six-tuple ``(frontend_wasm, frontend_mjs, check_wasm, wasmtime, wasm_opt, node)``.
    """
    wasmtime_dirs: list[str] = []
    wt_home = lookup_env_value(config, host_env, "WASMTIME_HOME")
    if wt_home is not None:
        wasmtime_dirs.append(str(Path(wt_home, "bin")))
    for home_var in ("HOME", "USERPROFILE"):
        home_dir = lookup_env_value(config, host_env, home_var)
        if home_dir is not None:
            wasmtime_dirs.append(str(Path(home_dir, ".wasmtime", "bin")))

    binaryen_dirs: list[str] = []
    binaryen_root = lookup_env_value(config, host_env, "BINARYEN_ROOT")
    if binaryen_root is not None:
        binaryen_dirs.append(str(Path(binaryen_root, "bin")))

    wasmtime_bin = discover_external_tool(
        config, host_env, probe, "wasmtime_bin", "wasmtime", wasmtime_dirs
    )
    if wasmtime_bin is not None:
        config.available_features.add("wasmtime")

    wasm_opt_bin = discover_external_tool(
        config, host_env, probe, "wasm_opt_bin", "wasm-opt", binaryen_dirs
    )
    if wasm_opt_bin is not None:
        config.available_features.add("wasm-opt")

    node_bin = discover_external_tool(config, host_env, probe, "node_bin", "node", ())
    if node_bin is not None:
        config.available_features.add("node")

    if has_wasi_sdk_installed(config, host_env, probe, repo_root):
        config.available_features.add("wasi-sdk")

    for spec in WASM_RUNTIME_FEATURE_SPECS:
        if has_wasm_runtime_archive(config, probe, repo_root, target_dirs, spec.triple):
            config.available_features.add(spec.feature)

    frontend_wasm = resolve_wasm_artifact(
        config,
        probe,
        "olang_frontend_wasm",
        repo_root,
        target_dirs,
        TargetTripleName("wasm32-unknown-unknown"),
        "olang_frontend_wasm.wasm",
    )
    if frontend_wasm.exists:
        config.available_features.add("olang-frontend-wasm")

    check_wasm = resolve_wasm_artifact(
        config,
        probe,
        "olang_check_wasm",
        repo_root,
        target_dirs,
        TargetTripleName("wasm32-wasip1"),
        "olang-check.wasm",
    )
    if check_wasm.exists:
        config.available_features.add("olang-check-wasm")

    configured_mjs = read_optional_str_attr(config, "olang_frontend_mjs")
    frontend_mjs = (
        configured_mjs
        if configured_mjs is not None
        else str(
            Path(
                repo_root,
                "crates",
                "olang-frontend-wasm",
                "js",
                "olang-frontend.mjs",
            )
        )
    )
    return (
        frontend_wasm.path,
        frontend_mjs,
        check_wasm.path,
        wasmtime_bin if wasmtime_bin is not None else "wasmtime",
        wasm_opt_bin if wasm_opt_bin is not None else "wasm-opt",
        node_bin if node_bin is not None else "node",
    )


def apply_olang_lit_config(
    config: TestingConfigPort,
    lit_cfg_file: str,
    test_format: object,
    host_env: Mapping[str, str],
    probe: FsProbePort,
) -> None:
    """Populate ``config`` with all olang suffixes, environment vars, features, and substitutions.

    Args:
        config: Target ``TestingConfigPort`` instance supplied by ``llvm-lit``.
        lit_cfg_file: Path to ``tests/lit.cfg.py`` (``__file__``).
        test_format: Instantiated ``OlangShTest`` format handler.
        host_env: Host environment variable mapping (e.g. ``os.environ``).
        probe: Filesystem and executable lookup port.

    Raises:
        OlangLitError: If ``lit_cfg_file`` or any configured tool path is invalid.
    """
    validated_cfg_file = validate_non_empty_token(
        "lit_cfg_file", lit_cfg_file, OlangLitErrorKind.INVALID_CONFIG_ROOT
    )
    source_root = str(Path(probe.abspath(validated_cfg_file)).parent)
    configured_obj_root = read_optional_str_attr(config, "olang_obj_root")
    exec_root = (
        configured_obj_root
        if configured_obj_root is not None
        else probe.abspath(str(Path(source_root, "..", "target", "lit")))
    )

    config.name = "olang"
    config.test_format = test_format
    config.suffixes = [".mlir", ".ml", ".mli", ".wat"]
    config.excludes = [
        "Inputs",
        "CMakeLists.txt",
        "lit.cfg.py",
        "lit.site.cfg.py",
        "lit.site.cfg.py.in",
        "olang_lit_support.py",
        "test_olang_lit_support.py",
    ]
    config.test_source_root = source_root
    config.test_exec_root = exec_root

    for env_key in PASSTHROUGH_HOST_ENV_KEYS:
        env_val = host_env.get(env_key)
        if env_val is not None:
            config.environment[env_key] = env_val

    configured_src_root = read_optional_str_attr(config, "olang_src_root")
    repo_root = (
        configured_src_root
        if configured_src_root is not None
        else probe.abspath(str(Path(source_root, "..")))
    )
    target_dirs = collect_cargo_target_dirs(config, host_env, probe, repo_root)

    (
        frontend_wasm_path,
        frontend_mjs_path,
        check_wasm_path,
        wasmtime_cmd,
        wasm_opt_cmd,
        node_cmd,
    ) = _configure_wasm_features_and_paths(config, host_env, probe, repo_root, target_dirs)

    olang_opt_cmd = read_optional_str_attr(config, "olang_opt_bin") or "olang-opt"
    olang_fc1_cmd = read_optional_str_attr(config, "olang_fc1_bin") or "olang-fc1"
    olang_test_cmd = read_optional_str_attr(config, "olang_test_bin") or "olang-test"
    olang_cmd = read_optional_str_attr(config, "olang_bin") or "olang"
    filecheck_cmd = read_optional_str_attr(config, "filecheck_bin") or "FileCheck"
    olang_bc_cmd = resolve_sibling_tool(config, host_env, probe, "olang_bc_bin", "olang-bc")
    olang_tools_cmd = resolve_sibling_tool(
        config, host_env, probe, "olang_tools_bin", "olang-tools"
    )

    for token, raw_target in (
        ("%olang_opt", olang_opt_cmd),
        ("%olang_fc1", olang_fc1_cmd),
        ("%olang_test", olang_test_cmd),
        ("%olang_frontend_wasm", frontend_wasm_path),
        ("%olang_frontend_mjs", frontend_mjs_path),
        ("%olang_check_wasm", check_wasm_path),
        ("%olang_bc", olang_bc_cmd),
        ("%olang_tools", olang_tools_cmd),
        ("%olang", olang_cmd),
        ("%FileCheck", filecheck_cmd),
        ("%wasmtime", wasmtime_cmd),
        ("%wasm_opt", wasm_opt_cmd),
        ("%node", node_cmd),
    ):
        config.substitutions.append((token, format_tool_substitution(raw_target)))
