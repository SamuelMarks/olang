# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Primary llvm-lit configuration for the olang clean-room OCaml 5.x test suite.

Configures test suffixes, scratch execution directory, environment propagation,
and Flang-style tool substitutions (%olang_opt, %olang_fc1, %olang_test, %olang, %FileCheck).
"""

import os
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


config.name = "olang"
config.test_format = OlangShTest(False)
config.suffixes = [".mlir", ".ml", ".mli"]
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
):
    env_val = os.environ.get(env_key)
    if env_val is not None:
        config.environment[env_key] = env_val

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
    ("%olang", format_tool_substitution(getattr(config, "olang_bin", "olang")))
)
config.substitutions.append(
    (
        "%FileCheck",
        format_tool_substitution(getattr(config, "filecheck_bin", "FileCheck")),
    )
)
