# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Primary llvm-lit entrypoint for the olang clean-room OCaml 5.5 test suite.

Delegates all environment propagation, WebAssembly SDK/runtime feature probing,
and ``%olang*`` tool substitution formatting to ``olang_lit_support`` so both
this entrypoint and the support engine remain 100% statically typed and tested.
"""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Callable, Iterator, Mapping, MutableMapping
from pathlib import Path

SuiteHookFn = Callable[
    [
        object,
        tuple[str, ...],
        object,
        dict[object, object],
        dict[tuple[object, tuple[str, ...]], object],
    ],
    Iterator[object],
]


def ensure_tests_dir_on_sys_path(lit_cfg_file: str, path_entries: list[str]) -> str:
    """Ensure the directory containing ``lit_cfg_file`` is present on ``path_entries``.

    Args:
        lit_cfg_file: Path to ``tests/lit.cfg.py``.
        path_entries: Mutable ``sys.path`` list.

    Returns:
        Resolved directory path string containing ``lit_cfg_file``.
    """
    tests_dir = str(Path(lit_cfg_file).resolve().parent)
    if tests_dir not in path_entries:
        path_entries.insert(0, tests_dir)
    return tests_dir


def resolve_lit_runtime_hooks(
    import_module_fn: Callable[[str], object],
) -> tuple[type, SuiteHookFn]:
    """Load ``lit.formats.ShTest`` and ``lit.discovery.getTestsInSuite`` dynamically.

    Args:
        import_module_fn: Module loader callback (``importlib.import_module`` in production).

    Returns:
        Tuple ``(sh_test_class, get_tests_in_suite_fn)``.

    Raises:
        OlangLitError: If ``lit.formats.ShTest`` or ``lit.discovery.getTestsInSuite`` is invalid.
    """
    from olang_lit_support import OlangLitError, OlangLitErrorKind

    formats_mod = import_module_fn("lit.formats")
    discovery_mod = import_module_fn("lit.discovery")
    sh_test_obj = getattr(formats_mod, "ShTest", None)
    suite_fn_obj = getattr(discovery_mod, "getTestsInSuite", None)
    if not isinstance(sh_test_obj, type) or not callable(suite_fn_obj):
        detail = "lit.formats.ShTest or lit.discovery.getTestsInSuite is unavailable"
        raise OlangLitError(
            kind=OlangLitErrorKind.SITE_CONFIG_LOAD_FAILURE,
            context="lit",
            detail=detail,
        )
    return (sh_test_obj, suite_fn_obj)


def run_lit_cfg_entrypoint(
    global_ns: MutableMapping[str, object],
    lit_cfg_file: str,
    host_env: Mapping[str, str],
    probe: object = None,
    import_module_fn: Callable[[str], object] = importlib.import_module,
) -> None:
    """Execute ``lit.cfg.py`` configuration when ``config`` is present in ``global_ns``.

    Args:
        global_ns: Module global dictionary (``globals()``).
        lit_cfg_file: Path to ``tests/lit.cfg.py`` (``__file__``).
        host_env: Host environment variable mapping.
        probe: Optional ``FsProbePort`` instance (defaults to ``HostFsProbe()`` when ``None``).
        import_module_fn: Dynamic importer loading ``lit.formats`` and ``lit.discovery``.

    Raises:
        OlangLitError: If ``"config"`` or ``probe`` fails structural port validation.
    """
    ensure_tests_dir_on_sys_path(lit_cfg_file, sys.path)
    from olang_lit_support import (
        FsProbePort,
        HostFsProbe,
        OlangLitError,
        OlangLitErrorKind,
        TestingConfigPort,
        apply_olang_lit_config,
        build_olang_sh_test_format,
    )

    if "config" not in global_ns:
        return
    raw_config = global_ns["config"]
    if not isinstance(raw_config, TestingConfigPort):
        detail = "globals()['config'] does not satisfy TestingConfigPort"
        raise OlangLitError(
            kind=OlangLitErrorKind.INVALID_CONFIG_ROOT,
            context="config",
            detail=detail,
        )
    active_probe: FsProbePort
    if probe is None:
        active_probe = HostFsProbe()
    elif isinstance(probe, FsProbePort):
        active_probe = probe
    else:
        detail = "supplied probe does not satisfy FsProbePort"
        raise OlangLitError(
            kind=OlangLitErrorKind.INVALID_CONFIG_ROOT,
            context="probe",
            detail=detail,
        )
    sh_test_cls, suite_fn = resolve_lit_runtime_hooks(import_module_fn)
    sh_format = build_olang_sh_test_format(sh_test_cls, suite_fn, execute_external=False)
    apply_olang_lit_config(raw_config, lit_cfg_file, sh_format, host_env, active_probe)


run_lit_cfg_entrypoint(globals(), __file__, os.environ)
