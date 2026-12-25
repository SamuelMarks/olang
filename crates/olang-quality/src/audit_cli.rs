// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed CLI parser and command dispatcher for the fast zero-LLVM `olang-audit` binary.

use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;

use crate::{
    coverage_audit::{audit_llvm_cov_summary_json, audit_python_cov_json, audit_shell_cov_json},
    doc_audit::audit_workspace_docs,
    hygiene::{STAGED_WORKSPACE_MAX_RUST_LINES, audit_workspace_hygiene},
    shields::{format_basis_points, update_readme_doc_shield, update_readme_test_shield},
    spdx::audit_workspace_spdx,
    workspace_scan::{
        AuditCacheMode, DocShieldUpdatePolicy, FusedAuditConfig, run_workspace_fused_audit,
    },
};

/// Subcommands supported by the lightweight `olang-audit` pre-commit binary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OlangAuditCommand {
    /// Prints `olang-audit <version>`.
    Version,
    /// Runs the fused multithreaded cached workspace audit (`spdx` + `docs` + `hygiene` + `line-limits` + optional `doc-shield`).
    FusedAll {
        /// Workspace root directory.
        repo_root: PathBuf,
        /// Configuration for caching, line cap, and `README.md` shield updates.
        config: FusedAuditConfig,
    },
    /// Runs standalone SPDX + `SPEC:` audit.
    Spdx {
        /// Workspace root directory.
        repo_root: PathBuf,
    },
    /// Runs standalone multi-language 100% doc coverage audit.
    Docs {
        /// Workspace root directory.
        repo_root: PathBuf,
    },
    /// Runs standalone multi-language hygiene + line-limit + `Cargo.lock` audit.
    Hygiene {
        /// Workspace root directory.
        repo_root: PathBuf,
    },
    /// Runs `README.md` `% doc coverage` shield measurement and update.
    DocShield {
        /// Workspace root directory.
        repo_root: PathBuf,
    },
    /// Audits an `llvm-cov` JSON summary for `100.00%` Rust coverage.
    RustCoverage {
        /// Path to `llvm-cov-summary.json`.
        summary_json: PathBuf,
    },
    /// Audits a `coverage.py` JSON summary for `100.00%` Python coverage.
    PythonCoverage {
        /// Path to `python-cov.json`.
        summary_json: PathBuf,
    },
    /// Audits a `shell_cov` JSON summary for `100.00%` Shell coverage.
    ShellCoverage {
        /// Path to `shell-cov.json`.
        summary_json: PathBuf,
    },
    /// Updates `README.md` `% test coverage` shield from `llvm-cov-summary.json`.
    TestShield {
        /// Workspace root directory.
        repo_root: PathBuf,
        /// Path to `llvm-cov-summary.json`.
        summary_json: PathBuf,
    },
}

/// Consumes the next CLI argument following `flag`.
///
/// # Arguments
/// * `flag` - Option flag name.
/// * `iter` - Remaining CLI argument iterator.
///
/// # Returns
/// Borrowed value string slice.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `iter` is exhausted.
fn next_flag_val<'a>(
    flag: &str,
    iter: &mut impl Iterator<Item = &'a String>,
) -> OlangResult<&'a str> {
    iter.next()
        .map(String::as_str)
        .ok_or_else(|| OlangError::CliUsage {
            tool: "olang-audit",
            message: format!("missing value after '{flag}'"),
        })
}

/// Parses `--repo-root <dir>` for single-directory subcommands.
///
/// # Arguments
/// * `rest` - Remaining CLI tokens.
/// * `default_root` - Default workspace root directory.
///
/// # Returns
/// Resolved repository root [`PathBuf`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on unknown flags or missing `--repo-root` value.
fn parse_only_repo_root(rest: &[String], default_root: &Path) -> OlangResult<PathBuf> {
    let mut root = default_root.to_path_buf();
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if arg == "--repo-root" {
            root = PathBuf::from(next_flag_val("--repo-root", &mut iter)?);
        } else {
            return Err(OlangError::CliUsage {
                tool: "olang-audit",
                message: format!("unexpected argument '{arg}'"),
            });
        }
    }
    Ok(root)
}

/// Parses `--summary-json <path>` for coverage-audit subcommands.
///
/// # Arguments
/// * `rest` - Remaining CLI tokens.
///
/// # Returns
/// Required summary JSON [`PathBuf`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `--summary-json` is omitted or unknown flags appear.
fn parse_required_summary_json(rest: &[String]) -> OlangResult<PathBuf> {
    let mut summary: Option<PathBuf> = None;
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if arg == "--summary-json" {
            summary = Some(PathBuf::from(next_flag_val("--summary-json", &mut iter)?));
        } else {
            return Err(OlangError::CliUsage {
                tool: "olang-audit",
                message: format!("unexpected argument '{arg}'"),
            });
        }
    }
    summary.ok_or_else(|| OlangError::CliUsage {
        tool: "olang-audit",
        message: String::from("missing required --summary-json <path>"),
    })
}

/// Parses `all` (`--repo-root`, `--cache-file`, `--no-cache`, `--max-rust-lines`, `--update-doc-shield`).
///
/// # Arguments
/// * `rest` - Remaining CLI tokens after `all`.
/// * `default_root` - Fallback repository root path.
///
/// # Returns
/// [`OlangAuditCommand::FusedAll`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] on invalid flags or non-numeric `--max-rust-lines`.
fn parse_fused_all(rest: &[String], default_root: &Path) -> OlangResult<OlangAuditCommand> {
    let mut repo_root = default_root.to_path_buf();
    let mut cache_mode = AuditCacheMode::Enabled;
    let mut cache_override: Option<PathBuf> = None;
    let mut max_rust_lines = STAGED_WORKSPACE_MAX_RUST_LINES;
    let mut doc_shield_policy = DocShieldUpdatePolicy::ReadOnly;
    let mut iter = rest.iter();

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--repo-root" => {
                repo_root = PathBuf::from(next_flag_val("--repo-root", &mut iter)?);
            }
            "--cache-file" => {
                cache_override = Some(PathBuf::from(next_flag_val("--cache-file", &mut iter)?));
            }
            "--no-cache" => cache_mode = AuditCacheMode::BypassNoCache,
            "--update-doc-shield" => {
                doc_shield_policy = DocShieldUpdatePolicy::UpdateReadmeBadge;
            }
            "--max-rust-lines" => {
                let raw = next_flag_val("--max-rust-lines", &mut iter)?;
                max_rust_lines = raw.parse::<usize>().map_err(|_| OlangError::CliUsage {
                    tool: "olang-audit",
                    message: format!("invalid --max-rust-lines usize '{raw}'"),
                })?;
            }
            other => {
                return Err(OlangError::CliUsage {
                    tool: "olang-audit",
                    message: format!("unexpected argument '{other}'"),
                });
            }
        }
    }

    let cache_path = Some(cache_override.unwrap_or_else(|| {
        repo_root
            .join("target")
            .join("olang-quality-audit-cache.json")
    }));
    Ok(OlangAuditCommand::FusedAll {
        repo_root,
        config: FusedAuditConfig {
            cache_mode,
            cache_path,
            max_rust_lines,
            doc_shield_policy,
        },
    })
}

impl OlangAuditCommand {
    /// Parses CLI arguments (excluding `argv[0]`) into a validated [`OlangAuditCommand`].
    ///
    /// # Arguments
    /// * `raw_args` - Argument tokens after the executable name.
    /// * `default_root` - Default repository root path when `--repo-root` is omitted.
    ///
    /// # Returns
    /// Parsed [`OlangAuditCommand`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] on empty or invalid arguments.
    pub fn parse(raw_args: &[String], default_root: &Path) -> OlangResult<Self> {
        let Some((head, rest)) = raw_args.split_first() else {
            return Err(OlangError::CliUsage {
                tool: "olang-audit",
                message: String::from("missing subcommand"),
            });
        };
        match head.as_str() {
            "--version" => Ok(Self::Version),
            "all" => parse_fused_all(rest, default_root),
            "spdx" => Ok(Self::Spdx {
                repo_root: parse_only_repo_root(rest, default_root)?,
            }),
            "docs" => Ok(Self::Docs {
                repo_root: parse_only_repo_root(rest, default_root)?,
            }),
            "hygiene" => Ok(Self::Hygiene {
                repo_root: parse_only_repo_root(rest, default_root)?,
            }),
            "doc-shield" => Ok(Self::DocShield {
                repo_root: parse_only_repo_root(rest, default_root)?,
            }),
            "coverage-audit" => Ok(Self::RustCoverage {
                summary_json: parse_required_summary_json(rest)?,
            }),
            "python-coverage-audit" => Ok(Self::PythonCoverage {
                summary_json: parse_required_summary_json(rest)?,
            }),
            "shell-coverage-audit" => Ok(Self::ShellCoverage {
                summary_json: parse_required_summary_json(rest)?,
            }),
            "test-shield" => {
                let mut repo_root = default_root.to_path_buf();
                let mut summary_opt: Option<PathBuf> = None;
                let mut iter = rest.iter();
                while let Some(arg) = iter.next() {
                    if arg == "--repo-root" {
                        repo_root = PathBuf::from(next_flag_val("--repo-root", &mut iter)?);
                    } else if arg == "--summary-json" {
                        summary_opt =
                            Some(PathBuf::from(next_flag_val("--summary-json", &mut iter)?));
                    } else {
                        return Err(OlangError::CliUsage {
                            tool: "olang-audit",
                            message: format!("unexpected argument '{arg}'"),
                        });
                    }
                }
                let summary_json = summary_opt
                    .unwrap_or_else(|| repo_root.join("target").join("llvm-cov-summary.json"));
                Ok(Self::TestShield {
                    repo_root,
                    summary_json,
                })
            }
            other => Err(OlangError::CliUsage {
                tool: "olang-audit",
                message: format!("unknown subcommand '{other}'"),
            }),
        }
    }
}

/// Executes any validated [`OlangAuditCommand`] over an injected [`FsPort`].
///
/// # Arguments
/// * `cmd` - Parsed [`OlangAuditCommand`].
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Formatted status line ready for stdout.
///
/// # Errors
/// Returns [`OlangError`] on any audit or I/O failure.
pub fn execute_olang_audit(cmd: &OlangAuditCommand, fs: &dyn FsPort) -> OlangResult<String> {
    match cmd {
        OlangAuditCommand::Version => Ok(format!("olang-audit {}\n", env!("CARGO_PKG_VERSION"))),
        OlangAuditCommand::FusedAll { repo_root, config } => {
            let rep = run_workspace_fused_audit(repo_root, config, fs)?;
            let pct = format_basis_points(rep.doc_metrics.percent_bps);
            Ok(format!(
                "olang-audit all: spdx={}, docs={} ({pct}), hygiene={}, cache_hits={}\n",
                rep.spdx_verified_files,
                rep.doc_verified_files,
                rep.hygiene_verified_files,
                rep.cache_hits
            ))
        }
        OlangAuditCommand::Spdx { repo_root } => {
            let n = audit_workspace_spdx(repo_root, fs)?;
            Ok(format!("olang-audit spdx: {n} files verified\n"))
        }
        OlangAuditCommand::Docs { repo_root } => {
            let n = audit_workspace_docs(repo_root, fs)?;
            Ok(format!("olang-audit docs: {n} files verified\n"))
        }
        OlangAuditCommand::Hygiene { repo_root } => {
            let n = audit_workspace_hygiene(repo_root, fs)?;
            Ok(format!("olang-audit hygiene: {n} files verified\n"))
        }
        OlangAuditCommand::DocShield { repo_root } => {
            let m = update_readme_doc_shield(repo_root, fs)?;
            Ok(format!(
                "olang-audit doc-shield: {}\n",
                format_basis_points(m.percent_bps)
            ))
        }
        OlangAuditCommand::RustCoverage { summary_json } => {
            let r = audit_llvm_cov_summary_json(summary_json, fs)?;
            Ok(format!(
                "olang-audit coverage-audit: 100.00% (functions={}, lines={}, branches={})\n",
                r.covered_functions, r.covered_lines, r.covered_branches
            ))
        }
        OlangAuditCommand::PythonCoverage { summary_json } => {
            let r = audit_python_cov_json(summary_json, fs)?;
            Ok(format!(
                "olang-audit python-coverage-audit: 100.00% (functions={}, lines={}, branches={})\n",
                r.covered_functions, r.covered_lines, r.covered_branches
            ))
        }
        OlangAuditCommand::ShellCoverage { summary_json } => {
            let r = audit_shell_cov_json(summary_json, fs)?;
            Ok(format!(
                "olang-audit shell-coverage-audit: 100.00% (functions={}, lines={}, branches={})\n",
                r.covered_functions, r.covered_lines, r.covered_branches
            ))
        }
        OlangAuditCommand::TestShield {
            repo_root,
            summary_json,
        } => {
            let m = update_readme_test_shield(repo_root, summary_json, fs)?;
            Ok(format!(
                "olang-audit test-shield: {}\n",
                format_basis_points(m.overall_bps)
            ))
        }
    }
}
