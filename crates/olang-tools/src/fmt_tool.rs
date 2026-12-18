// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Comment-preserving canonical OCaml 5.5 formatter tool (`olang-fmt`).
//!
//! Wraps [`olang_syntax::format::format_ocaml_source_with_config`] behind `--check`,
//! `--write` / `--inplace` / `-i`, `--margin`, `--name`, `--impl`, `--intf`, `--profile`,
//! `--enable-outside-detected-project`, and standard-output formatting modes over hexagonal
//! [`olang_ports::fs::FsPort`] filesystems.

use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;
use olang_syntax::{
    doc_ir::{DEFAULT_FORMAT_MARGIN, FormatProfile, FormatStyleConfig},
    format::{format_ocaml_source_preserving_comments, format_ocaml_source_with_config},
};

/// Minimum column width accepted by `--margin` (`20` columns).
pub const MIN_FMT_MARGIN: usize = 20;

/// Default column width of the `janestreet` layout profile (`90` columns).
pub const JANESTREET_FMT_MARGIN: usize = 90;

/// Execution mode of `olang-fmt`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FmtMode {
    /// Emit canonically formatted OCaml source to `stdout`.
    #[default]
    EmitStdout,
    /// Rewrite input files in place on `fs` whenever formatting changes them (`--write` / `--inplace` / `-i`).
    WriteInPlace,
    /// Verify that all input files are already canonically formatted (`--check`).
    CheckFormatted,
}

/// Surface grammar selection policy for `olang-fmt` (`--impl`, `--intf`, or path extension).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FmtGrammarKind {
    /// Infer `.mli` interface vs `.ml` implementation from `--name` or input file extension.
    #[default]
    AutoFromPath,
    /// Force `.ml` implementation grammar (`--impl`).
    ForceImplementation,
    /// Force `.mli` interface grammar (`--intf`).
    ForceInterface,
}

/// Named layout preset accepted by `olang-fmt --profile <name>`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FmtProfile {
    /// Default idiomatic OCaml 5 layout (`margin = 80`).
    #[default]
    Default,
    /// Standard `ocamlformat` preset (`margin = 80`).
    Ocamlformat,
    /// `janestreet` preset (`margin = 90`).
    Janestreet,
    /// `conventional` preset (`margin = 80`).
    Conventional,
}

impl FmtProfile {
    /// Parses a CLI `--profile <name>` identifier into a validated [`FmtProfile`].
    ///
    /// # Arguments
    /// * `raw` - Profile name (`"default"`, `"ocamlformat"`, `"janestreet"`, or `"conventional"`).
    ///
    /// # Returns
    /// Parsed [`FmtProfile`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] on unrecognized profile names.
    pub fn parse_name(raw: &str) -> OlangResult<Self> {
        match raw {
            "default" => Ok(Self::Default),
            "ocamlformat" => Ok(Self::Ocamlformat),
            "janestreet" => Ok(Self::Janestreet),
            "conventional" => Ok(Self::Conventional),
            _ => Err(OlangError::CliUsage {
                tool: "olang-fmt",
                message: format!(
                    "unknown --profile '{raw}' (expected default, ocamlformat, janestreet, or conventional)"
                ),
            }),
        }
    }

    /// Maps this [`FmtProfile`] to its [`olang_syntax::doc_ir::FormatProfile`] counterpart.
    ///
    /// # Returns
    /// Corresponding [`FormatProfile`].
    #[must_use]
    pub const fn to_syntax_profile(self) -> FormatProfile {
        match self {
            Self::Default => FormatProfile::Default,
            Self::Ocamlformat => FormatProfile::Ocamlformat,
            Self::Janestreet => FormatProfile::Janestreet,
            Self::Conventional => FormatProfile::Conventional,
        }
    }

    /// Returns the default line-width margin associated with this [`FmtProfile`].
    ///
    /// # Returns
    /// `90` for [`Self::Janestreet`], or `80` ([`DEFAULT_FORMAT_MARGIN`]) for other profiles.
    #[must_use]
    pub const fn default_margin(self) -> usize {
        match self {
            Self::Janestreet => JANESTREET_FMT_MARGIN,
            Self::Default | Self::Ocamlformat | Self::Conventional => DEFAULT_FORMAT_MARGIN,
        }
    }
}

/// Project-root detection policy for `olang-fmt` (`--enable-outside-detected-project`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FmtOutsideProjectPolicy {
    /// Standard project-aware formatting behavior.
    #[default]
    StandardProjectDetection,
    /// Explicitly permit formatting outside a detected `.ocamlformat` project root.
    EnabledOutsideProject,
}

/// Strongly typed configuration bundle for `olang-fmt`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FmtOptions {
    /// Output / check / in-place write execution mode.
    pub mode: FmtMode,
    /// Optional explicit `--margin <N>` / `-m <N>` target column width (`>= 20`).
    pub margin: Option<usize>,
    /// Optional `--name <path>` logical filename (selects `.ml` vs `.mli` grammar on `stdin`).
    pub logical_name: Option<PathBuf>,
    /// Explicit `--impl` or `--intf` grammar override.
    pub grammar: FmtGrammarKind,
    /// Layout style preset (`--profile`).
    pub profile: FmtProfile,
    /// Outside-project execution flag (`--enable-outside-detected-project`).
    pub outside_project: FmtOutsideProjectPolicy,
}

impl FmtOptions {
    /// Converts these [`FmtOptions`] into a validated [`FormatStyleConfig`].
    ///
    /// # Returns
    /// Validated [`FormatStyleConfig`] honoring `profile` and explicit `margin`.
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if an explicit `margin` is smaller than [`MIN_FMT_MARGIN`].
    pub fn to_style_config(&self) -> OlangResult<FormatStyleConfig> {
        let resolved_margin = match self.margin {
            Some(m) if m < MIN_FMT_MARGIN => {
                return Err(OlangError::CliUsage {
                    tool: "olang-fmt",
                    message: format!("--margin must be >= {MIN_FMT_MARGIN}, got {m}"),
                });
            }
            Some(m) => m,
            None => self.profile.default_margin(),
        };
        Ok(FormatStyleConfig {
            margin: resolved_margin,
            profile: self.profile.to_syntax_profile(),
            ..FormatStyleConfig::default()
        })
    }

    /// Resolves the effective logical path governing `.ml` vs `.mli` grammar selection.
    ///
    /// Applies `self.logical_name` (`--name <path>`) over `fallback_path`, then applies
    /// `--impl` or `--intf` extension overrides when active.
    ///
    /// # Arguments
    /// * `fallback_path` - Physical input path (or `<stdin>.ml` in standard-input mode).
    ///
    /// # Returns
    /// Effective [`PathBuf`] passed to the syntax formatter.
    #[must_use]
    pub fn resolve_grammar_path(&self, fallback_path: &Path) -> PathBuf {
        let base = self.logical_name.as_deref().unwrap_or(fallback_path);
        match self.grammar {
            FmtGrammarKind::AutoFromPath => base.to_path_buf(),
            FmtGrammarKind::ForceImplementation => base.with_extension("ml"),
            FmtGrammarKind::ForceInterface => base.with_extension("mli"),
        }
    }
}

/// Formats an in-memory OCaml `.ml` or `.mli` buffer using default layout settings.
///
/// # Arguments
/// * `path` - Logical file path (`.mli` selects interface grammar, otherwise `.ml`).
/// * `source` - Raw UTF-8 OCaml source text.
///
/// # Returns
/// Canonically formatted OCaml text.
///
/// # Errors
/// Returns [`OlangError`] on lexical or syntax errors.
pub fn format_ocaml_buffer(path: &Path, source: &str) -> OlangResult<String> {
    format_ocaml_source_preserving_comments(path, source)
}

/// Formats an in-memory OCaml `.ml` or `.mli` buffer under explicit [`FmtOptions`].
///
/// # Arguments
/// * `path` - Fallback file path when `options.logical_name` is `None`.
/// * `source` - Raw UTF-8 OCaml source text.
/// * `options` - [`FmtOptions`] controlling margin, profile, `--name`, and `--impl`/`--intf`.
///
/// # Returns
/// Canonically formatted OCaml text.
///
/// # Errors
/// Returns [`OlangError`] on invalid margin, lexical errors, or syntax errors.
pub fn format_ocaml_buffer_with_options(
    path: &Path,
    source: &str,
    options: &FmtOptions,
) -> OlangResult<String> {
    let style = options.to_style_config()?;
    let grammar_path = options.resolve_grammar_path(path);
    format_ocaml_source_with_config(&grammar_path, source, &style)
}

/// Runs `olang-fmt` over `files` (or `stdin_fallback` when `files` is empty in `EmitStdout` mode).
///
/// # Arguments
/// * `mode` - [`FmtMode`] (`EmitStdout`, `WriteInPlace`, or `CheckFormatted`).
/// * `files` - Input `.ml` / `.mli` paths.
/// * `stdin_fallback` - Fallback buffer formatted when `files.is_empty()`.
/// * `fs` - Hexagonal [`FsPort`].
///
/// # Returns
/// Formatted `stdout` text (empty for `WriteInPlace` and passing `CheckFormatted`).
///
/// # Errors
/// Returns [`OlangError::ToolGeneration`] if `--check` detects unformatted files,
/// [`OlangError::CliUsage`] if `--write`/`--check` has zero files, or [`OlangError`] on I/O or syntax errors.
pub fn execute_fmt(
    mode: FmtMode,
    files: &[PathBuf],
    stdin_fallback: &str,
    fs: &dyn FsPort,
) -> OlangResult<String> {
    let options = FmtOptions {
        mode,
        ..FmtOptions::default()
    };
    execute_fmt_with_options(&options, files, stdin_fallback, fs)
}

/// Runs `olang-fmt` over `files` (or `stdin_fallback`) using full [`FmtOptions`].
///
/// # Arguments
/// * `options` - [`FmtOptions`] controlling mode, margin, profile, `--name`, and `--impl`/`--intf`.
/// * `files` - Input `.ml` / `.mli` paths.
/// * `stdin_fallback` - Standard-input buffer formatted when `files.is_empty()` in `EmitStdout` mode.
/// * `fs` - Hexagonal [`FsPort`].
///
/// # Returns
/// Formatted `stdout` text (empty for `WriteInPlace` and passing `CheckFormatted`).
///
/// # Errors
/// Returns [`OlangError::ToolGeneration`] if `--check` detects unformatted files,
/// [`OlangError::CliUsage`] on invalid margin or missing files for `--check`/`--write`,
/// or [`OlangError`] on I/O or syntax errors.
pub fn execute_fmt_with_options(
    options: &FmtOptions,
    files: &[PathBuf],
    stdin_fallback: &str,
    fs: &dyn FsPort,
) -> OlangResult<String> {
    let style = options.to_style_config()?;
    if files.is_empty() {
        if options.mode != FmtMode::EmitStdout {
            return Err(OlangError::CliUsage {
                tool: "olang-fmt",
                message: String::from(
                    "--check and --write/--inplace require at least one input file",
                ),
            });
        }
        let stdin_path = options.resolve_grammar_path(Path::new("<stdin>.ml"));
        return format_ocaml_source_with_config(&stdin_path, stdin_fallback, &style);
    }

    let mut stdout = String::new();
    for path in files {
        let raw = fs.read_to_string(path)?;
        let grammar_path = options.resolve_grammar_path(path);
        let formatted = format_ocaml_source_with_config(&grammar_path, &raw, &style)?;
        match options.mode {
            FmtMode::EmitStdout => {
                stdout.push_str(&formatted);
            }
            FmtMode::WriteInPlace => {
                if formatted != raw {
                    fs.write_bytes(path, formatted.as_bytes())?;
                }
            }
            FmtMode::CheckFormatted => {
                if formatted != raw {
                    return Err(OlangError::ToolGeneration {
                        tool: "olang-fmt",
                        path: path.clone(),
                        line: 1,
                        column: 1,
                        reason: String::from("file is not canonically formatted (--check)"),
                    });
                }
            }
        }
    }
    Ok(stdout)
}
