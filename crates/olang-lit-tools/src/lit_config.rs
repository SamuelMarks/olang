// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `tests/lit.site.cfg.py` generator validating LLVM 23 `FileCheck` and `olang` tool paths.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;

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

    let main_cfg = paths.repo_root.join("tests").join("lit.cfg.py");
    let mut py = String::new();
    let _ = writeln!(
        py,
        "# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception"
    );
    let _ = writeln!(py, r#""""Generated lit site configuration for olang.""""#);
    let _ = writeln!(
        py,
        r#"config.olang_obj_root = r"{}""#,
        paths.lit_exec_root.display()
    );
    let _ = writeln!(py, r#"config.olang_bin = r"{}""#, paths.olang_bin.display());
    let _ = writeln!(
        py,
        r#"config.olang_fc1_bin = r"{}""#,
        paths.olang_fc1_bin.display()
    );
    let _ = writeln!(
        py,
        r#"config.olang_opt_bin = r"{}""#,
        paths.olang_opt_bin.display()
    );
    let _ = writeln!(
        py,
        r#"config.olang_test_bin = r"{}""#,
        paths.olang_test_bin.display()
    );
    let _ = writeln!(
        py,
        r#"config.filecheck_bin = r"{}""#,
        paths.filecheck_bin.display()
    );
    let _ = writeln!(
        py,
        r#"lit_config.load_config(config, r"{}")"#,
        main_cfg.display()
    );

    fs.write_bytes(site_cfg_path, py.as_bytes())
}
