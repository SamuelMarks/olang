# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Primary llvm-lit configuration for the olang clean-room OCaml 5.x test suite.

Configures test suffixes, scratch execution directory, environment propagation,
and Flang-style tool substitutions (%olang_opt, %olang_fc1, %olang_test, %olang, %FileCheck).
"""

import os
import lit.formats

config.name = "olang"
config.test_format = lit.formats.ShTest(False)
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

for env_key in ("PATH", "HOME", "TMPDIR", "SDKROOT", "DEVELOPER_DIR"):
    env_val = os.environ.get(env_key)
    if env_val is not None:
        config.environment[env_key] = env_val

config.substitutions.append(
    ("%olang_opt", getattr(config, "olang_opt_bin", "olang-opt"))
)
config.substitutions.append(
    ("%olang_fc1", getattr(config, "olang_fc1_bin", "olang-fc1"))
)
config.substitutions.append(
    ("%olang_test", getattr(config, "olang_test_bin", "olang-test"))
)
config.substitutions.append(("%olang", getattr(config, "olang_bin", "olang")))
config.substitutions.append(
    ("%FileCheck", getattr(config, "filecheck_bin", "FileCheck"))
)
