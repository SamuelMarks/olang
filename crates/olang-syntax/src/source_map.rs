// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Source map resolving byte offsets to logical `(file, line, column)` coordinates across `#line` directives.

use std::path::{Path, PathBuf};

use olang_types::span::{ByteOffset, ColumnNumber, LineNumber};

/// Resolved 1-based logical source location accounting for `# <line> "<file>"` directives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogicalLocation {
    /// Active logical filename (initial source path or `#line`-overridden path).
    pub file: PathBuf,
    /// 1-based logical line number.
    pub line: LineNumber,
    /// 1-based UTF-8 scalar column number within the physical line.
    pub column: ColumnNumber,
}

/// Active `# <digits> "<filename>"` line-directive remapping anchored at a 0-based physical line index.
#[derive(Clone, Debug)]
struct LineDirectiveAnchor {
    /// 0-based physical line index immediately following the `#line` directive line.
    target_phys_line_idx: usize,
    /// Overridden logical source path.
    logical_file: PathBuf,
    /// 1-based logical line number assigned to `target_phys_line_idx`.
    logical_start_line: LineNumber,
}

/// Binary-searchable line-start table and `#line` directive map for a single UTF-8 source buffer.
#[derive(Clone, Debug)]
pub struct SourceMap {
    /// Default source file path prior to any `#line` directive.
    default_file: PathBuf,
    /// Owned copy of the normalized UTF-8 source text for UTF-8 column counting.
    source: String,
    /// Monotonically increasing byte offsets of every physical line start (always starting with `0`).
    line_starts: Vec<usize>,
    /// Ordered `#line` directive anchors sorted by `target_phys_line_idx`.
    directives: Vec<LineDirectiveAnchor>,
}

impl SourceMap {
    /// Builds a [`SourceMap`] indexing physical line starts in `source`.
    ///
    /// # Arguments
    /// * `default_file` - Initial source file path reported before any `#line` directive.
    /// * `source` - Normalized UTF-8 source text.
    ///
    /// # Returns
    /// Populated [`SourceMap`] with zero `#line` overrides registered yet.
    #[must_use]
    pub fn new(default_file: &Path, source: &str) -> Self {
        let mut line_starts = vec![0_usize];
        for (idx, b) in source.bytes().enumerate() {
            if b == 0x0A {
                line_starts.push(idx.saturating_add(1));
            }
        }
        Self {
            default_file: default_file.to_path_buf(),
            source: source.to_owned(),
            line_starts,
            directives: Vec::new(),
        }
    }

    /// Registers a `# <logical_start_line> "<logical_file>"` directive appearing on 1-based `directive_phys_line`.
    ///
    /// The directive takes effect starting on the physical line immediately following `directive_phys_line`
    /// (`target_phys_line_idx == directive_phys_line.get()`).
    ///
    /// # Arguments
    /// * `directive_phys_line` - 1-based physical line number where the `#` directive appeared.
    /// * `logical_start_line` - 1-based logical line number assigned to the next line.
    /// * `logical_file` - Logical filename extracted from the directive string literal.
    pub fn register_line_directive(
        &mut self,
        directive_phys_line: LineNumber,
        logical_start_line: LineNumber,
        logical_file: PathBuf,
    ) {
        self.directives.push(LineDirectiveAnchor {
            target_phys_line_idx: directive_phys_line.get(),
            logical_file,
            logical_start_line,
        });
    }

    /// Returns the number of registered `#line` directives in this [`SourceMap`].
    ///
    /// # Returns
    /// Count of `#line` directive anchors.
    #[must_use]
    pub const fn directive_count(&self) -> usize {
        self.directives.len()
    }

    /// Resolves a [`ByteOffset`] to its 1-based physical line number in the normalized buffer (ignoring `#line` directives).
    ///
    /// # Arguments
    /// * `offset` - Byte offset into the normalized source buffer (clamped to `source.len()`).
    ///
    /// # Returns
    /// 1-based physical line number.
    #[must_use]
    pub fn physical_line(&self, offset: ByteOffset) -> usize {
        let clamped = offset.get().min(self.source.len());
        self.physical_line_index(clamped).saturating_add(1)
    }

    /// Returns the 0-based physical line index containing `clamped_byte`.
    ///
    /// # Arguments
    /// * `clamped_byte` - Clamped byte offset (`<= self.source.len()`).
    ///
    /// # Returns
    /// 0-based index into `self.line_starts`.
    fn physical_line_index(&self, clamped_byte: usize) -> usize {
        match self.line_starts.binary_search(&clamped_byte) {
            Ok(exact_idx) => exact_idx,
            Err(insert_idx) => insert_idx.saturating_sub(1),
        }
    }

    /// Resolves a [`ByteOffset`] in the source buffer to its 1-based [`LogicalLocation`].
    ///
    /// # Arguments
    /// * `offset` - Byte offset into the normalized source buffer (clamped to `source.len()`).
    ///
    /// # Returns
    /// [`LogicalLocation`] reflecting any preceding `#line` directive.
    #[must_use]
    pub fn resolve_offset(&self, offset: ByteOffset) -> LogicalLocation {
        let clamped = offset.get().min(self.source.len());
        let phys_line_idx = self.physical_line_index(clamped);
        let line_start_byte = self.line_starts.get(phys_line_idx).copied().unwrap_or(0);
        let prefix_str = self
            .source
            .get(line_start_byte..clamped)
            .unwrap_or_default();
        let col_1based = prefix_str.chars().count().saturating_add(1);
        let column = ColumnNumber::new(col_1based).unwrap_or(ColumnNumber::ONE);

        let active_directive = self
            .directives
            .iter()
            .rfind(|anchor| anchor.target_phys_line_idx <= phys_line_idx);

        active_directive.map_or_else(
            || {
                let phys_1based = phys_line_idx.saturating_add(1);
                let line = LineNumber::new(phys_1based).unwrap_or(LineNumber::ONE);
                LogicalLocation {
                    file: self.default_file.clone(),
                    line,
                    column,
                }
            },
            |anchor| {
                let delta = phys_line_idx.saturating_sub(anchor.target_phys_line_idx);
                let logical_num = anchor.logical_start_line.get().saturating_add(delta);
                let line = LineNumber::new(logical_num).unwrap_or(LineNumber::ONE);
                LogicalLocation {
                    file: anchor.logical_file.clone(),
                    line,
                    column,
                }
            },
        )
    }
}
