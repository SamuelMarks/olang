// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room Wadler/Oppen `DocIR` pretty-printing layout engine and `.ocamlformat` style configuration.
//!
//! Provides width-aware document combinators ([`crate::doc_ir::DocIR`]) and `.ocamlformat` key-value configuration
//! ([`crate::doc_ir::FormatStyleConfig`]) powering `olang-fmt` and `olang-lsp` source formatting.

use olang_error::{OlangError, OlangResult};

/// Default target line width (`80` columns) matching standard `.ocamlformat` defaults.
pub const DEFAULT_FORMAT_MARGIN: usize = 80;

/// Default indentation step (`2` spaces) matching idiomatic OCaml 5 style.
pub const DEFAULT_INDENT_WIDTH: usize = 2;

/// Named style preset recognized in `.ocamlformat` `profile = <name>`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FormatProfile {
    /// Default idiomatic OCaml 5 layout (`margin = 80`, `indent_width = 2`).
    #[default]
    Default,
    /// `profile = conventional` preset.
    Conventional,
    /// `profile = ocamlformat` preset.
    Ocamlformat,
    /// `profile = janestreet` preset (`margin = 90`).
    Janestreet,
}

/// Docstring whitespace normalization policy controlled by `.ocamlformat` `parse-docstrings`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DocstringFormatPolicy {
    /// Normalize trailing spaces inside `(** ... *)` docstrings (`parse-docstrings = true`).
    #[default]
    NormalizeWhitespace,
    /// Preserve raw `(** ... *)` bytes verbatim (`parse-docstrings = false`).
    PreserveRaw,
}

/// Configurable layout parameters for the `DocIR` Wadler/Oppen formatter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormatStyleConfig {
    /// Target maximum column width before breaking `Group` nodes (`>= 20`, default `80`).
    pub margin: usize,
    /// Spaces per indentation level (`1..=8`, default `2`).
    pub indent_width: usize,
    /// Active `.ocamlformat` preset profile.
    pub profile: FormatProfile,
    /// Whether `(** ... *)` docstrings normalize trailing horizontal whitespace.
    pub parse_docstrings: DocstringFormatPolicy,
}

impl Default for FormatStyleConfig {
    fn default() -> Self {
        Self {
            margin: DEFAULT_FORMAT_MARGIN,
            indent_width: DEFAULT_INDENT_WIDTH,
            profile: FormatProfile::Default,
            parse_docstrings: DocstringFormatPolicy::NormalizeWhitespace,
        }
    }
}

impl FormatStyleConfig {
    /// Parses `.ocamlformat` `key = value` configuration text into a validated [`FormatStyleConfig`].
    ///
    /// Supports `profile`, `margin`, `indent-after-in` / `indent-width`, and `parse-docstrings`,
    /// ignoring `#` comments, blank lines, and unknown future `.ocamlformat` keys.
    ///
    /// # Arguments
    /// * `raw` - UTF-8 `.ocamlformat` file contents.
    ///
    /// # Returns
    /// Parsed [`FormatStyleConfig`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] on malformed `key = value` lines or out-of-range values.
    pub fn from_ocamlformat_str(raw: &str) -> OlangResult<Self> {
        let mut cfg = Self::default();
        for raw_line in raw.lines() {
            let without_comment = raw_line.split('#').next().unwrap_or("").trim();
            if without_comment.is_empty() {
                continue;
            }
            let Some((raw_key, raw_val)) = without_comment.split_once('=') else {
                return Err(OlangError::InvalidDomainValue {
                    type_name: "FormatStyleConfig",
                    rejected_value: without_comment.to_owned(),
                    constraint: "expected 'key = value' entry in .ocamlformat",
                });
            };
            cfg.apply_ocamlformat_pair(raw_key.trim(), raw_val.trim())?;
        }
        Ok(cfg)
    }

    /// Applies a single trimmed `(key, value)` pair from `.ocamlformat`.
    ///
    /// # Arguments
    /// * `key` - Option name (`margin`, `profile`, `indent-width`, `indent-after-in`, `parse-docstrings`).
    /// * `val` - Option value text.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `val` is invalid for `key`.
    fn apply_ocamlformat_pair(&mut self, key: &str, val: &str) -> OlangResult<()> {
        match key {
            "profile" => match val {
                "default" => self.profile = FormatProfile::Default,
                "conventional" => self.profile = FormatProfile::Conventional,
                "ocamlformat" => self.profile = FormatProfile::Ocamlformat,
                "janestreet" => {
                    self.profile = FormatProfile::Janestreet;
                    if self.margin == DEFAULT_FORMAT_MARGIN {
                        self.margin = 90;
                    }
                }
                _ => {
                    return Err(OlangError::InvalidDomainValue {
                        type_name: "FormatProfile",
                        rejected_value: val.to_owned(),
                        constraint: "expected 'default', 'conventional', 'ocamlformat', or 'janestreet'",
                    });
                }
            },
            "margin" => {
                let parsed: usize = val.parse().map_err(|_| OlangError::InvalidDomainValue {
                    type_name: "FormatStyleConfig::margin",
                    rejected_value: val.to_owned(),
                    constraint: "margin must be an integer >= 20",
                })?;
                if parsed < 20 {
                    return Err(OlangError::InvalidDomainValue {
                        type_name: "FormatStyleConfig::margin",
                        rejected_value: val.to_owned(),
                        constraint: "margin must be >= 20",
                    });
                }
                self.margin = parsed;
            }
            "indent-width" | "indent-after-in" => {
                let parsed: usize = val.parse().map_err(|_| OlangError::InvalidDomainValue {
                    type_name: "FormatStyleConfig::indent_width",
                    rejected_value: val.to_owned(),
                    constraint: "indent width must be an integer in 1..=8",
                })?;
                if !(1..=8).contains(&parsed) {
                    return Err(OlangError::InvalidDomainValue {
                        type_name: "FormatStyleConfig::indent_width",
                        rejected_value: val.to_owned(),
                        constraint: "indent width must be in 1..=8",
                    });
                }
                self.indent_width = parsed;
            }
            "parse-docstrings" => match val {
                "true" => self.parse_docstrings = DocstringFormatPolicy::NormalizeWhitespace,
                "false" => self.parse_docstrings = DocstringFormatPolicy::PreserveRaw,
                _ => {
                    return Err(OlangError::InvalidDomainValue {
                        type_name: "DocstringFormatPolicy",
                        rejected_value: val.to_owned(),
                        constraint: "parse-docstrings must be 'true' or 'false'",
                    });
                }
            },
            _ => {}
        }
        Ok(())
    }
}

/// Wadler/Oppen algebraic pretty-printing document IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DocIR {
    /// Zero-width empty document.
    Empty,
    /// Verbatim single-line text fragment (or pre-formatted multi-line comment/raw string).
    Text(String),
    /// Emits `""` in flat mode or a newline + active indentation in broken mode.
    SoftLine,
    /// Emits `" "` in flat mode or a newline + active indentation in broken mode.
    SpaceOrLine,
    /// Unconditional newline + active indentation (forces enclosing `Group`s to break).
    HardLine,
    /// Increases indentation by `delta` columns for the inner document.
    Indent(usize, Box<Self>),
    /// Attempts to render the inner document flat on one line if it fits within `margin`.
    Group(Box<Self>),
    /// Selects `broken` when the enclosing `Group` breaks, or `flat` when rendered flat.
    IfBreak {
        /// Document rendered when the enclosing group breaks across lines.
        broken: Box<Self>,
        /// Document rendered when the enclosing group stays on one line.
        flat: Box<Self>,
    },
    /// Same-line trailing comment (`" (* ... *)"`) flushed before the next newline and forcing line break after.
    LineSuffixComment(String),
    /// Sequential concatenation of child documents.
    Concat(Vec<Self>),
}

impl DocIR {
    /// Constructs a [`DocIR::Text`] node from `s`.
    ///
    /// # Arguments
    /// * `s` - Text content.
    ///
    /// # Returns
    /// [`DocIR::Text`] node (or [`DocIR::Empty`] when `s` is empty).
    #[must_use]
    pub fn text(s: impl Into<String>) -> Self {
        let owned = s.into();
        if owned.is_empty() {
            Self::Empty
        } else {
            Self::Text(owned)
        }
    }

    /// Wraps `inner` in [`DocIR::Group`].
    ///
    /// # Arguments
    /// * `inner` - Inner [`DocIR`].
    ///
    /// # Returns
    /// Grouped [`DocIR`].
    #[must_use]
    pub fn group(inner: Self) -> Self {
        Self::Group(Box::new(inner))
    }

    /// Wraps `inner` in [`DocIR::Indent`] with `indent` extra spaces.
    ///
    /// # Arguments
    /// * `indent` - Additional indentation spaces.
    /// * `inner` - Inner [`DocIR`].
    ///
    /// # Returns
    /// Indented [`DocIR`].
    #[must_use]
    pub fn indent(indent: usize, inner: Self) -> Self {
        Self::Indent(indent, Box::new(inner))
    }

    /// Concatenates `parts`, dropping [`DocIR::Empty`] elements.
    ///
    /// # Arguments
    /// * `parts` - Ordered [`DocIR`] vector.
    ///
    /// # Returns
    /// Compacted [`DocIR`].
    #[must_use]
    pub fn concat(parts: Vec<Self>) -> Self {
        let mut flat = Vec::with_capacity(parts.len());
        for part in parts {
            match part {
                Self::Empty => {}
                Self::Concat(nested) => flat.extend(nested),
                other @ (Self::Text(_)
                | Self::SoftLine
                | Self::SpaceOrLine
                | Self::HardLine
                | Self::Indent(..)
                | Self::Group(_)
                | Self::IfBreak { .. }
                | Self::LineSuffixComment(_)) => flat.push(other),
            }
        }
        if flat.is_empty() {
            Self::Empty
        } else if flat.len() == 1 {
            flat.into_iter().next().unwrap_or(Self::Empty)
        } else {
            Self::Concat(flat)
        }
    }
}

/// Group layout mode on the Wadler/Oppen evaluation worklist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LayoutMode {
    /// Render `SpaceOrLine` as `" "` and `SoftLine` as `""`.
    Flat,
    /// Render `SpaceOrLine` and `SoftLine` as newline + indentation.
    Break,
}

/// Checks whether `work` fits on the current line within `budget` remaining columns.
///
/// # Arguments
/// * `budget` - Remaining column count (`margin - col`) as signed `isize`.
/// * `work` - LIFO stack of `(indent, mode, doc_ref)` triples.
///
/// # Returns
/// `true` if `work` renders without exceeding `budget` or hitting a `HardLine` / `LineSuffixComment`.
fn fits_on_line(mut budget: isize, mut work: Vec<(usize, LayoutMode, &DocIR)>) -> bool {
    while budget >= 0 {
        let Some((ind, mode, doc)) = work.pop() else {
            return true;
        };
        match doc {
            DocIR::Empty => {}
            DocIR::Text(s) => {
                if s.contains('\n') {
                    return false;
                }
                let width = isize::try_from(s.chars().count()).unwrap_or(isize::MAX);
                budget = budget.saturating_sub(width);
            }
            DocIR::SoftLine => {
                if mode == LayoutMode::Break {
                    return true;
                }
            }
            DocIR::SpaceOrLine => {
                if mode == LayoutMode::Break {
                    return true;
                }
                budget = budget.saturating_sub(1);
            }
            DocIR::HardLine | DocIR::LineSuffixComment(_) => return mode == LayoutMode::Break,
            DocIR::Indent(delta, inner) => {
                work.push((ind.saturating_add(*delta), mode, inner));
            }
            DocIR::Group(inner) => {
                work.push((ind, LayoutMode::Flat, inner));
            }
            DocIR::IfBreak { broken, flat } => {
                let chosen = match mode {
                    LayoutMode::Break => broken,
                    LayoutMode::Flat => flat,
                };
                work.push((ind, mode, chosen));
            }
            DocIR::Concat(items) => {
                for item in items.iter().rev() {
                    work.push((ind, mode, item));
                }
            }
        }
    }
    false
}

/// Flushes buffered same-line `line_suffixes` and emits a newline + `indent` spaces (trimming blank lines).
///
/// # Arguments
/// * `out` - Output buffer.
/// * `line_suffixes` - Pending same-line trailing comment strings.
/// * `indent` - Target indentation column of the next line.
/// * `col` - Mutable current column tracker.
fn emit_newline_with_suffixes(
    out: &mut String,
    line_suffixes: &mut Vec<String>,
    indent: usize,
    col: &mut usize,
) {
    for suffix in std::mem::take(line_suffixes) {
        if !out.is_empty() && !out.ends_with('\n') {
            out.push(' ');
        }
        out.push_str(&suffix);
    }
    while out.ends_with(' ') {
        let _ = out.pop();
    }
    out.push('\n');
    for _ in 0..indent {
        out.push(' ');
    }
    *col = indent;
}

/// Renders a [`DocIR`] tree into a formatted string under `config` using Wadler/Oppen `Group` fitting.
///
/// # Arguments
/// * `doc` - Root [`DocIR`] document.
/// * `config` - [`FormatStyleConfig`] controlling `margin` and `indent_width`.
///
/// # Returns
/// Deterministically laid-out string (without trailing horizontal whitespace on any line).
#[must_use]
pub fn render_doc_ir(doc: &DocIR, config: &FormatStyleConfig) -> String {
    let mut out = String::new();
    let mut col: usize = 0;
    let mut line_suffixes: Vec<String> = Vec::new();
    let mut stack: Vec<(usize, LayoutMode, &DocIR)> = vec![(0, LayoutMode::Break, doc)];

    while let Some((ind, mode, cur)) = stack.pop() {
        match cur {
            DocIR::Empty => {}
            DocIR::Text(s) => {
                out.push_str(s);
                if let Some((_, after_nl)) = s.rsplit_once('\n') {
                    col = after_nl.chars().count();
                } else {
                    col = col.saturating_add(s.chars().count());
                }
            }
            DocIR::SoftLine => {
                if mode == LayoutMode::Break {
                    emit_newline_with_suffixes(&mut out, &mut line_suffixes, ind, &mut col);
                }
            }
            DocIR::SpaceOrLine => {
                if mode == LayoutMode::Break {
                    emit_newline_with_suffixes(&mut out, &mut line_suffixes, ind, &mut col);
                } else {
                    out.push(' ');
                    col = col.saturating_add(1);
                }
            }
            DocIR::HardLine => {
                emit_newline_with_suffixes(&mut out, &mut line_suffixes, ind, &mut col);
            }
            DocIR::Indent(delta, inner) => {
                stack.push((ind.saturating_add(*delta), mode, inner));
            }
            DocIR::Group(inner) => {
                let remaining = isize::try_from(config.margin.saturating_sub(col)).unwrap_or(0);
                let mut probe = stack.clone();
                probe.push((ind, LayoutMode::Flat, inner));
                let chosen_mode = if line_suffixes.is_empty() && fits_on_line(remaining, probe) {
                    LayoutMode::Flat
                } else {
                    LayoutMode::Break
                };
                stack.push((ind, chosen_mode, inner));
            }
            DocIR::IfBreak { broken, flat } => {
                let chosen = match mode {
                    LayoutMode::Break => broken,
                    LayoutMode::Flat => flat,
                };
                stack.push((ind, mode, chosen));
            }
            DocIR::LineSuffixComment(text) => {
                line_suffixes.push(text.clone());
            }
            DocIR::Concat(items) => {
                for item in items.iter().rev() {
                    stack.push((ind, mode, item));
                }
            }
        }
    }

    for suffix in line_suffixes {
        if !out.is_empty() && !out.ends_with('\n') {
            out.push(' ');
        }
        out.push_str(&suffix);
    }
    while out.ends_with(' ') {
        let _ = out.pop();
    }
    out
}
