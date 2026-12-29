# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Exhaustive 100.00% function, line, and branch test suite for olang Python lit support.

Covers ``tests/olang_lit_support.py`` and ``tests/lit.cfg.py`` across all error
discriminants, ``OlangShTest`` discovery and multiprocessing reduction hooks,
path quoting, sibling/external tool discovery, WebAssembly SDK/runtime archive
detection, and ``lit.cfg.py`` entrypoint execution.
"""

from __future__ import annotations

import os
import runpy
import sys
from collections.abc import Callable, Iterator, Mapping, MutableMapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import ModuleType, SimpleNamespace
from typing import cast

import pytest
from olang_lit_support import (
    HostFsProbe,
    OlangLitError,
    OlangLitErrorKind,
    ShTestBaseClass,
    TargetTripleName,
    WasmArtifactResolution,
    apply_olang_lit_config,
    build_olang_sh_test_format,
    collect_cargo_target_dirs,
    discover_external_tool,
    format_tool_substitution,
    has_wasi_sdk_installed,
    has_wasm_runtime_archive,
    lookup_env_value,
    read_optional_str_attr,
    resolve_sibling_tool,
    resolve_wasm_artifact,
    validate_non_empty_token,
    validate_wasm_triple,
)


@dataclass
class FakeFsProbe:
    """In-memory ``FsProbePort`` double for deterministic unit and branch testing.

    Attributes:
        files: Set of simulated regular file paths.
        dirs: Set of simulated directory paths.
        which_map: Mapping of ``(stem, search_path)`` to resolved executable path.
        fallback_which: Mapping of ``stem`` to fallback path when ``search_path`` is ``None``.
    """

    files: set[str] = field(default_factory=set)
    dirs: set[str] = field(default_factory=set)
    which_map: dict[tuple[str, str | None], str] = field(default_factory=dict)
    fallback_which: dict[str, str] = field(default_factory=dict)

    def is_file(self, path: str) -> bool:
        """Check whether ``path`` is registered in ``self.files``.

        Args:
            path: Candidate file path.

        Returns:
            ``True`` when ``path`` is in ``self.files``.
        """
        return path.replace("\\", "/") in self.files

    def is_dir(self, path: str) -> bool:
        """Check whether ``path`` is registered in ``self.dirs``.

        Args:
            path: Candidate directory path.

        Returns:
            ``True`` when ``path`` is in ``self.dirs``.
        """
        return path.replace("\\", "/") in self.dirs

    def which(self, stem: str, search_path: str | None) -> str | None:
        """Resolve ``(stem, search_path)`` against ``which_map`` and ``fallback_which``.

        Args:
            stem: Executable stem.
            search_path: Optional explicit ``PATH`` string.

        Returns:
            Simulated executable path or ``None``.
        """
        direct = self.which_map.get((stem, search_path))
        if direct is not None:
            return direct
        if search_path is None:
            return self.fallback_which.get(stem)
        return None

    def abspath(self, path: str) -> str:
        """Normalize ``path`` relative to ``/virtual`` when not already rooted.

        Args:
            path: Input path string.

        Returns:
            Normalized POSIX-style absolute path string.
        """
        norm = path.replace("\\", "/")
        combined = norm if norm.startswith("/") else f"/virtual/{norm}"
        return PurePosixPath(combined).as_posix()


@dataclass
class FakeTestingConfig:
    """In-memory ``TestingConfigPort`` implementation with optional site-config attributes.

    Attributes:
        name: Suite name.
        test_format: Assigned test format handler.
        suffixes: Recognized test file suffixes.
        excludes: Excluded file/directory names.
        test_source_root: Suite source root directory.
        test_exec_root: Suite execution scratch directory.
        environment: Subprocess environment mapping.
        available_features: Enabled LIT feature set.
        substitutions: Ordered ``(pattern, replacement)`` list.
    """

    name: str = ""
    test_format: object = None
    suffixes: list[str] = field(default_factory=list)
    excludes: list[str] = field(default_factory=list)
    test_source_root: str = "/repo/tests"
    test_exec_root: str = "/repo/target/lit"
    environment: MutableMapping[str, str] = field(default_factory=dict)
    available_features: set[str] = field(default_factory=set)
    substitutions: list[tuple[str, str]] = field(default_factory=list)
    olang_src_root: str | None = None
    olang_obj_root: str | None = None
    olang_bin: str | None = None
    olang_fc1_bin: str | None = None
    olang_opt_bin: str | None = None
    olang_test_bin: str | None = None
    olang_bc_bin: str | None = None
    olang_tools_bin: str | None = None
    filecheck_bin: str | None = None
    wasmtime_bin: str | None = None
    wasm_opt_bin: str | None = None
    node_bin: str | None = None
    olang_frontend_wasm: str | None = None
    olang_frontend_mjs: str | None = None
    olang_check_wasm: str | None = None


RunEntryFn = Callable[
    [
        MutableMapping[str, object],
        str,
        Mapping[str, str],
        object,
        Callable[[str], object],
    ],
    None,
]


def _load_lit_cfg_namespace() -> dict[str, object]:
    """Execute ``tests/lit.cfg.py`` without ``config`` and return its module dictionary.

    Returns:
        Executed module globals dictionary for ``tests/lit.cfg.py``.
    """
    cfg_path = Path(__file__).resolve().parent / "lit.cfg.py"
    return runpy.run_path(str(cfg_path))


def test_olang_lit_error_and_validators() -> None:
    """Verify ``OlangLitError``, ``validate_non_empty_token``, and ``validate_wasm_triple``."""
    err = OlangLitError(
        kind=OlangLitErrorKind.INVALID_TOOL_PATH,
        context="olang",
        detail="empty token",
    )
    assert err.kind is OlangLitErrorKind.INVALID_TOOL_PATH
    assert err.context == "olang"
    assert err.detail == "empty token"
    assert str(err) == "olang-lit-error[invalid-tool-path] (olang): empty token"

    assert validate_non_empty_token("ctx", "ok", OlangLitErrorKind.INVALID_TOOL_PATH) == "ok"
    with pytest.raises(OlangLitError) as exc_blank:
        validate_non_empty_token("ctx", "   ", OlangLitErrorKind.INVALID_TOOL_PATH)
    assert exc_blank.value.kind is OlangLitErrorKind.INVALID_TOOL_PATH

    with pytest.raises(OlangLitError) as exc_nul:
        validate_non_empty_token("ctx", "a\x00b", OlangLitErrorKind.INVALID_CONFIG_ROOT)
    assert exc_nul.value.kind is OlangLitErrorKind.INVALID_CONFIG_ROOT

    valid_triple = TargetTripleName("wasm32-wasip1")
    assert validate_wasm_triple(valid_triple) == valid_triple
    with pytest.raises(OlangLitError) as exc_triple:
        validate_wasm_triple(TargetTripleName("x86_64-unknown-linux-gnu"))
    assert exc_triple.value.kind is OlangLitErrorKind.UNSUPPORTED_TARGET_TRIPLE


def test_host_fs_probe_and_sh_test_base_class(tmp_path: Path) -> None:
    """Exercise ``HostFsProbe`` against real temporary paths and ``ShTestBaseClass`` defaults.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    sample_file = tmp_path / "sample.txt"
    sample_file.write_text("ok", encoding="utf-8")

    host_probe = HostFsProbe()
    assert host_probe.is_file(str(sample_file))
    assert not host_probe.is_file(str(tmp_path))
    assert host_probe.is_dir(str(tmp_path))
    assert not host_probe.is_dir(str(sample_file))
    assert host_probe.abspath(str(sample_file)) == os.path.normpath(str(sample_file))
    rel_abs = host_probe.abspath("relative_probe_entry")
    assert Path(rel_abs).is_absolute()
    assert host_probe.which("definitely_nonexistent_olang_binary_xyz", "") is None

    base = ShTestBaseClass(execute_external=True)
    assert base.execute_external is True
    dir_items = list(base.getTestsInDirectory("suite", ("sub",), "lcfg", "cfg"))
    path_items = list(base.getTestsForPath("suite", ("a.ml",), "lcfg", "cfg"))
    assert len(dir_items) == 1
    assert len(path_items) == 1


def test_olang_sh_test_format_discovery_and_reduce() -> None:
    """Verify ``OlangShTest`` pickle reduction, re-entrancy guard, and site-config expansion."""
    suite_calls: list[tuple[str, ...]] = []

    def fake_get_tests_in_suite(
        test_suite: object,
        path_in_suite: tuple[str, ...],
        lit_config: object,
        test_suite_cache: dict[object, object],
        local_config_cache: dict[tuple[object, tuple[str, ...]], object],
    ) -> Iterator[object]:
        """Record full-suite expansion calls and yield a synthetic suite marker.

        Args:
            test_suite: Suite token.
            path_in_suite: Path tuple inside suite.
            lit_config: Lit config token.
            test_suite_cache: Suite cache dictionary.
            local_config_cache: Local config cache dictionary.

        Yields:
            Tuple marker identifying full-suite expansion.
        """
        suite_calls.append(path_in_suite)
        yield ("expanded", test_suite, lit_config, len(test_suite_cache), len(local_config_cache))

    class NestedDirScanBase(ShTestBaseClass):
        """Custom ``ShTestBaseClass`` invoking ``getTestsForPath`` during directory scan."""

        def getTestsInDirectory(
            self,
            testSuite: object,
            path_in_suite: tuple[str, ...],
            litConfig: object,
            localConfig: object,
        ) -> Iterator[object]:
            """Delegate to ``getTestsForPath(('lit.cfg.py',))`` while ``_in_dir_scan`` is True.

            Args:
                testSuite: Suite token.
                path_in_suite: Directory path tuple.
                litConfig: Lit config token.
                localConfig: Local config token.

            Yields:
                Items from ``self.getTestsForPath`` plus base directory items.
            """
            yield from self.getTestsForPath(testSuite, ("lit.cfg.py",), litConfig, localConfig)
            yield from super().getTestsInDirectory(testSuite, path_in_suite, litConfig, localConfig)

    fmt = build_olang_sh_test_format(
        NestedDirScanBase, fake_get_tests_in_suite, execute_external=True
    )
    assert isinstance(fmt, ShTestBaseClass)
    assert fmt.__reduce__() == (NestedDirScanBase, (True,))

    direct_site = list(fmt.getTestsForPath("S", ("lit.site.cfg.py",), "L", "C"))
    assert len(direct_site) == 1
    assert suite_calls == [()]

    normal_file = list(fmt.getTestsForPath("S", ("Lexer", "tok.ml"), "L", "C"))
    assert len(normal_file) == 1
    assert suite_calls == [()]

    nested_dir = list(fmt.getTestsInDirectory("S", ("Lexer",), "L", "C"))
    assert len(nested_dir) == 2
    assert suite_calls == [()]


def test_substitutions_env_and_tool_discovery_branches() -> None:
    """Verify ``format_tool_substitution``, ``lookup_env_value``, and tool discovery branches."""
    assert format_tool_substitution(r"C:\llvm23\bin\FileCheck.exe") == (
        "C:/llvm23/bin/FileCheck.exe"
    )
    assert format_tool_substitution(r"C:\Program Files\LLVM\bin\FileCheck.exe") == (
        '"C:/Program Files/LLVM/bin/FileCheck.exe"'
    )
    assert format_tool_substitution('"/already quoted/tool"') == '"/already quoted/tool"'
    assert read_optional_str_attr(SimpleNamespace(val="ok"), "val") == "ok"
    assert read_optional_str_attr(SimpleNamespace(val=""), "val") is None
    assert read_optional_str_attr(SimpleNamespace(val=123), "val") is None

    cfg = FakeTestingConfig(environment={"PATH": "/cfg/bin", "EMPTY": ""})
    host_env = {"PATH": "/host/bin", "EMPTY": "from_host", "ONLY_HOST": "yes"}
    assert lookup_env_value(cfg, host_env, "PATH") == "/cfg/bin"
    assert lookup_env_value(cfg, host_env, "EMPTY") == "from_host"
    assert lookup_env_value(cfg, host_env, "ONLY_HOST") == "yes"
    assert lookup_env_value(cfg, host_env, "MISSING") is None

    probe = FakeFsProbe(
        files={"/opt/custom/wasmtime", "/extra/bin/wasm-opt.exe", "/sib/bin/olang"},
        which_map={("node", "/cfg/bin"): "/cfg/bin/node"},
        fallback_which={"fallback-tool": "/usr/bin/fallback-tool"},
    )
    cfg.wasmtime_bin = "/opt/custom/wasmtime"
    assert (
        discover_external_tool(cfg, host_env, probe, "wasmtime_bin", "wasmtime", ())
        == "/opt/custom/wasmtime"
    )
    cfg.wasmtime_bin = "/missing/wasmtime"
    found_opt = discover_external_tool(
        cfg, host_env, probe, "wasm_opt_bin", "wasm-opt", ("", "/extra/bin")
    )
    assert found_opt is not None
    assert found_opt.replace("\\", "/") == "/extra/bin/wasm-opt.exe"
    assert discover_external_tool(cfg, host_env, probe, "node_bin", "node", ()) == "/cfg/bin/node"
    assert (
        discover_external_tool(cfg, host_env, probe, "none_attr", "fallback-tool", ("/nope",))
        == "/usr/bin/fallback-tool"
    )
    assert discover_external_tool(cfg, host_env, probe, "none_attr", "absent", ()) is None

    cfg.olang_bc_bin = "/opt/custom/wasmtime"
    assert (
        resolve_sibling_tool(cfg, host_env, probe, "olang_bc_bin", "olang-bc")
        == "/opt/custom/wasmtime"
    )
    cfg.olang_bc_bin = None
    cfg.olang_bin = "/sib/bin/olang"
    probe.files.add("/sib/bin/olang-bc")
    assert (
        resolve_sibling_tool(cfg, host_env, probe, "olang_bc_bin", "olang-bc").replace("\\", "/")
        == "/sib/bin/olang-bc"
    )
    cfg.olang_bin = None
    assert (
        resolve_sibling_tool(cfg, host_env, probe, "olang_tools_bin", "olang-tools")
        == "olang-tools"
    )


def test_target_dirs_wasi_sdk_runtime_archives_and_wasm_artifacts() -> None:
    """Verify Cargo target dir deduplication, WASI SDK detection, and WASM artifact lookup."""
    probe = FakeFsProbe()
    cfg = FakeTestingConfig(
        test_exec_root="/repo/target/lit",
        olang_bin="/repo/target/debug/olang",
    )
    dirs = collect_cargo_target_dirs(cfg, {"CARGO_TARGET_DIR": "/repo/target"}, probe, "/repo")
    assert [d.replace("\\", "/") for d in dirs] == ["/repo/target"]

    cfg_win = FakeTestingConfig(
        test_exec_root=r"\repo\target\lit",
        olang_bin=r"\repo\target\debug\olang.exe",
    )
    dirs_win = collect_cargo_target_dirs(
        cfg_win, {"CARGO_TARGET_DIR": r"\repo\target"}, probe, r"\repo"
    )
    assert [d.replace("\\", "/") for d in dirs_win] == ["/repo/target"]

    cfg_bare_bin = FakeTestingConfig(test_exec_root="/custom_build/lit", olang_bin="olang")
    dirs_bare = collect_cargo_target_dirs(cfg_bare_bin, {}, probe, "/repo")
    assert [d.replace("\\", "/") for d in dirs_bare] == ["/custom_build", "/repo/target"]

    assert not has_wasi_sdk_installed(cfg, {}, probe, "/repo")
    probe.dirs.add("/sdk/share/wasi-sysroot")
    assert has_wasi_sdk_installed(
        cfg, {"WASI_SYSROOT": "/missing", "WASI_SDK_PATH": "/sdk"}, probe, "/repo"
    )

    wasip1 = TargetTripleName("wasm32-wasip1")
    assert not has_wasm_runtime_archive(cfg, probe, "/repo", dirs, wasip1)
    probe.files.add("/repo/target/wasm32-wasip1/debug/libolang_rt.a")
    assert has_wasm_runtime_archive(cfg, probe, "/repo", dirs, wasip1)
    assert not has_wasm_runtime_archive(cfg_bare_bin, FakeFsProbe(), "/repo", (), wasip1)

    cfg.olang_frontend_wasm = "/configured/fe.wasm"
    probe.files.add("/configured/fe.wasm")
    res_cfg = resolve_wasm_artifact(
        cfg,
        probe,
        "olang_frontend_wasm",
        "/repo",
        dirs,
        TargetTripleName("wasm32-unknown-unknown"),
        "olang_frontend_wasm.wasm",
    )
    assert res_cfg == WasmArtifactResolution(path="/configured/fe.wasm", exists=True)

    cfg.olang_frontend_wasm = None
    probe.files.add("/repo/target/wasm32-unknown-unknown/debug/olang_frontend_wasm.wasm")
    res_tdir = resolve_wasm_artifact(
        cfg,
        probe,
        "olang_frontend_wasm",
        "/repo",
        dirs,
        TargetTripleName("wasm32-unknown-unknown"),
        "olang_frontend_wasm.wasm",
    )
    assert res_tdir.exists is True
    assert (
        res_tdir.path.replace("\\", "/")
        == "/repo/target/wasm32-unknown-unknown/debug/olang_frontend_wasm.wasm"
    )

    sdk_probe = FakeFsProbe(files={"/repo/share/olang/wasm/olang-check.wasm"})
    res_sdk = resolve_wasm_artifact(
        cfg,
        sdk_probe,
        "olang_check_wasm",
        "/repo",
        dirs,
        wasip1,
        "olang-check.wasm",
    )
    assert res_sdk.exists is True
    assert res_sdk.path.replace("\\", "/") == "/repo/share/olang/wasm/olang-check.wasm"

    res_fallback = resolve_wasm_artifact(
        cfg,
        FakeFsProbe(),
        "olang_check_wasm",
        "/repo",
        (),
        wasip1,
        "olang-check.wasm",
    )
    assert res_fallback.exists is False
    assert (
        res_fallback.path.replace("\\", "/")
        == "/repo/target/wasm32-wasip1/release/olang-check.wasm"
    )


def test_apply_olang_lit_config_full_feature_and_default_matrix() -> None:
    """Exercise ``apply_olang_lit_config`` across full-feature and minimal matrices."""
    full_probe = FakeFsProbe(
        files={
            "/wt/bin/wasmtime",
            "/binroot/bin/wasm-opt",
            "/usr/local/bin/node",
            "/repo/lib/wasm32-wasip1/libolang_rt.a",
            "/repo/lib/wasm32-wasip1-threads/libolang_rt.a",
            "/repo/lib/wasm32-wasip2/libolang_rt.a",
            "/repo/lib/wasm32-unknown-unknown/libolang_rt.a",
            "/repo/share/olang/wasm/olang_frontend_wasm.wasm",
            "/repo/share/olang/wasm/olang-check.wasm",
        },
        dirs={"/opt/wasi-sdk/share/wasi-sysroot"},
        which_map={("node", "/usr/local/bin"): "/usr/local/bin/node"},
    )
    full_cfg = FakeTestingConfig(
        olang_src_root="/repo",
        olang_obj_root="/repo/target/lit_custom",
        olang_frontend_mjs="/repo/custom/fe.mjs",
    )
    full_env = {
        "PATH": "/usr/local/bin",
        "HOME": "/Users/tester",
        "USERPROFILE": "/Users/tester",
        "WASMTIME_HOME": "/wt",
        "BINARYEN_ROOT": "/binroot",
    }
    apply_olang_lit_config(full_cfg, "/repo/tests/lit.cfg.py", "fmt_marker", full_env, full_probe)
    assert full_cfg.name == "olang"
    assert full_cfg.test_exec_root == "/repo/target/lit_custom"
    assert full_cfg.environment["PATH"] == "/usr/local/bin"
    assert full_cfg.available_features == {
        "wasmtime",
        "wasm-opt",
        "node",
        "wasi-sdk",
        "wasm-rt-wasip1",
        "wasm-rt-wasip1-threads",
        "wasm-rt-wasip2",
        "wasm-rt-unknown",
        "olang-frontend-wasm",
        "olang-check-wasm",
    }
    sub_dict = dict(full_cfg.substitutions)
    assert sub_dict["%olang_frontend_mjs"] == "/repo/custom/fe.mjs"
    assert sub_dict["%wasmtime"] == "/wt/bin/wasmtime"
    assert sub_dict["%wasm_opt"] == "/binroot/bin/wasm-opt"
    assert sub_dict["%node"] == "/usr/local/bin/node"

    min_cfg = FakeTestingConfig()
    apply_olang_lit_config(min_cfg, "/repo/tests/lit.cfg.py", "fmt_min", {}, FakeFsProbe())
    assert min_cfg.available_features == set()
    min_subs = dict(min_cfg.substitutions)
    assert min_subs["%wasmtime"] == "wasmtime"
    assert min_subs["%wasm_opt"] == "wasm-opt"
    assert min_subs["%node"] == "node"


def test_lit_cfg_entrypoint_module_and_direct_execution() -> None:
    """Exercise ``tests/lit.cfg.py`` import without ``config``, valid ``config``, and errors."""
    lit_cfg_ns = _load_lit_cfg_namespace()
    run_entry = cast("RunEntryFn", lit_cfg_ns["run_lit_cfg_entrypoint"])
    resolve_hooks = cast(
        "Callable[[Callable[[str], object]], tuple[type, object]]",
        lit_cfg_ns["resolve_lit_runtime_hooks"],
    )
    ensure_sys_path = cast(
        "Callable[[str, list[str]], str]",
        lit_cfg_ns["ensure_tests_dir_on_sys_path"],
    )

    def fake_import_ok(mod_name: str) -> object:
        """Return synthetic ``lit.formats`` and ``lit.discovery`` module objects.

        Args:
            mod_name: Requested dotted module name.

        Returns:
            Namespace exposing ``ShTest`` or ``getTestsInSuite``.
        """
        if mod_name == "lit.formats":
            return SimpleNamespace(ShTest=ShTestBaseClass)
        return SimpleNamespace(getTestsInSuite=lambda *_args: iter(()))

    def fake_import_bad(_mod_name: str) -> object:
        """Return an incomplete namespace lacking ``ShTest`` and ``getTestsInSuite``.

        Args:
            _mod_name: Ignored module name.

        Returns:
            Empty ``SimpleNamespace``.
        """
        return SimpleNamespace()

    sh_cls, _suite_fn = resolve_hooks(fake_import_ok)
    assert sh_cls is ShTestBaseClass

    with pytest.raises(OlangLitError) as exc_hooks:
        resolve_hooks(fake_import_bad)
    assert exc_hooks.value.kind is OlangLitErrorKind.SITE_CONFIG_LOAD_FAILURE

    empty_ns: dict[str, object] = {}
    run_entry(empty_ns, "/repo/tests/lit.cfg.py", {}, FakeFsProbe(), fake_import_ok)
    assert empty_ns == {}

    bad_ns: dict[str, object] = {"config": object()}
    with pytest.raises(OlangLitError) as exc_cfg:
        run_entry(bad_ns, "/repo/tests/lit.cfg.py", {}, FakeFsProbe(), fake_import_ok)
    assert exc_cfg.value.kind is OlangLitErrorKind.INVALID_CONFIG_ROOT

    valid_cfg = FakeTestingConfig()
    ok_ns: dict[str, object] = {"config": valid_cfg}
    run_entry(ok_ns, "/repo/tests/lit.cfg.py", {}, FakeFsProbe(), fake_import_ok)
    assert valid_cfg.name == "olang"

    with pytest.raises(OlangLitError) as exc_probe:
        run_entry(ok_ns, "/repo/tests/lit.cfg.py", {}, "bad_probe", fake_import_ok)
    assert exc_probe.value.kind is OlangLitErrorKind.INVALID_CONFIG_ROOT

    sample_entries: list[str] = []
    added_dir = ensure_sys_path(__file__, sample_entries)
    assert sample_entries == [added_dir]
    assert ensure_sys_path(__file__, sample_entries) == added_dir
    assert sample_entries == [added_dir]

    class FakeFormatsModule(ModuleType):
        """Typed ``lit.formats`` test double module.

        Attributes:
            ShTest: Base ``ShTest`` format class.
        """

        ShTest: type[ShTestBaseClass]

    class FakeDiscoveryModule(ModuleType):
        """Typed ``lit.discovery`` test double module.

        Attributes:
            getTestsInSuite: Suite discovery callback.
        """

        getTestsInSuite: object

    fake_formats_mod = FakeFormatsModule("lit.formats")
    fake_formats_mod.ShTest = ShTestBaseClass
    fake_discovery_mod = FakeDiscoveryModule("lit.discovery")
    fake_discovery_mod.getTestsInSuite = lambda *_a: iter(())
    fake_lit_pkg = ModuleType("lit")
    prior_sentinel = ModuleType("lit")
    sys.modules["lit"] = prior_sentinel
    try:
        saved_lit = sys.modules.get("lit")
        saved_formats = sys.modules.get("lit.formats")
        saved_discovery = sys.modules.get("lit.discovery")
        sys.modules["lit"] = fake_lit_pkg
        sys.modules["lit.formats"] = fake_formats_mod
        sys.modules["lit.discovery"] = fake_discovery_mod
        try:
            exec_cfg = FakeTestingConfig()
            cfg_file = str(Path(__file__).resolve().parent / "lit.cfg.py")
            runpy.run_path(cfg_file, init_globals={"config": exec_cfg})
            assert exec_cfg.name == "olang"
        finally:
            for key, prev in (
                ("lit", saved_lit),
                ("lit.formats", saved_formats),
                ("lit.discovery", saved_discovery),
            ):
                if prev is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = prev
        assert sys.modules["lit"] is prior_sentinel
    finally:
        sys.modules.pop("lit", None)
