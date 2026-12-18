// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! 1-based source line/column coordinates and checked byte-offset spans.

use std::num::NonZeroUsize;

use olang_error::{OlangError, OlangResult};

/// 1-based source line number (`>= 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineNumber(NonZeroUsize);

impl LineNumber {
    /// Compile-time constant for line `1`.
    pub const ONE: Self = Self(NonZeroUsize::MIN);

    /// Constructs a 1-based [`LineNumber`], rejecting `0`.
    ///
    /// # Arguments
    /// * `raw` - 1-based line index.
    ///
    /// # Returns
    /// Validated [`LineNumber`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw == 0`.
    pub fn new(raw: usize) -> OlangResult<Self> {
        NonZeroUsize::new(raw)
            .map(Self)
            .ok_or_else(|| OlangError::InvalidDomainValue {
                type_name: "LineNumber",
                rejected_value: raw.to_string(),
                constraint: "line numbers are 1-based and must be >= 1",
            })
    }

    /// Advances to the next 1-based line number (`self + 1`, saturating at `usize::MAX`).
    ///
    /// # Returns
    /// Incremented [`LineNumber`].
    #[must_use]
    pub const fn increment(self) -> Self {
        Self(self.0.saturating_add(1))
    }

    /// Returns the 1-based `usize` line number.
    ///
    /// # Returns
    /// Guaranteed positive line number.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0.get()
    }

    /// Applies a signed relative line offset (e.g. `@+1` or `@-2` in LIT `ERROR` directives).
    ///
    /// # Arguments
    /// * `delta` - Signed relative line offset to add to this line number.
    ///
    /// # Returns
    /// Adjusted 1-based [`LineNumber`].
    ///
    /// # Errors
    /// Returns [`OlangError::IntegerOutOfRange`] if the resulting line is `< 1` or overflows.
    pub fn apply_relative_offset(self, delta: isize) -> OlangResult<Self> {
        let adjusted = self
            .get()
            .checked_add_signed(delta)
            .and_then(NonZeroUsize::new)
            .ok_or_else(|| OlangError::IntegerOutOfRange {
                value_repr: format!("line {} + ({delta})", self.get()),
                bounds: "[1, usize::MAX]",
            })?;
        Ok(Self(adjusted))
    }
}

/// 1-based source column number (`>= 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColumnNumber(NonZeroUsize);

impl ColumnNumber {
    /// Compile-time constant for column `1`.
    pub const ONE: Self = Self(NonZeroUsize::MIN);

    /// Constructs a 1-based [`ColumnNumber`], rejecting `0`.
    ///
    /// # Arguments
    /// * `raw` - 1-based column index.
    ///
    /// # Returns
    /// Validated [`ColumnNumber`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw == 0`.
    pub fn new(raw: usize) -> OlangResult<Self> {
        NonZeroUsize::new(raw)
            .map(Self)
            .ok_or_else(|| OlangError::InvalidDomainValue {
                type_name: "ColumnNumber",
                rejected_value: raw.to_string(),
                constraint: "column numbers are 1-based and must be >= 1",
            })
    }

    /// Returns the 1-based `usize` column number.
    ///
    /// # Returns
    /// Guaranteed positive column number.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0.get()
    }
}

/// 0-based byte offset into a UTF-8 source buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteOffset(usize);

impl ByteOffset {
    /// Wraps a 0-based byte offset.
    ///
    /// # Arguments
    /// * `offset` - 0-based byte index.
    ///
    /// # Returns
    /// [`ByteOffset`] wrapper.
    #[must_use]
    pub const fn new(offset: usize) -> Self {
        Self(offset)
    }

    /// Extracts the underlying byte index.
    ///
    /// # Returns
    /// 0-based `usize` byte offset.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Validated half-open byte range `[start, end)` within a source buffer (`start <= end`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceSpan {
    /// Inclusive starting byte offset.
    start: ByteOffset,
    /// Exclusive ending byte offset (`>= start`).
    end: ByteOffset,
}

impl SourceSpan {
    /// Constructs a validated [`SourceSpan`] ensuring `start <= end`.
    ///
    /// # Arguments
    /// * `start` - Inclusive starting [`ByteOffset`].
    /// * `end` - Exclusive ending [`ByteOffset`].
    ///
    /// # Returns
    /// Validated [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `start.get() > end.get()`.
    pub fn new(start: ByteOffset, end: ByteOffset) -> OlangResult<Self> {
        if start.get() > end.get() {
            return Err(OlangError::InvalidDomainValue {
                type_name: "SourceSpan",
                rejected_value: format!("{}..{}", start.get(), end.get()),
                constraint: "start offset must be <= end offset",
            });
        }
        Ok(Self { start, end })
    }

    /// Constructs a [`SourceSpan`] from `start` and a non-negative `byte_len` (`end = start + byte_len`).
    ///
    /// # Arguments
    /// * `start` - Inclusive starting [`ByteOffset`].
    /// * `byte_len` - Span length in bytes (`saturating_add` onto `start`).
    ///
    /// # Returns
    /// Guaranteed-valid [`SourceSpan`].
    #[must_use]
    pub const fn from_ordered(start: ByteOffset, byte_len: usize) -> Self {
        Self {
            start,
            end: ByteOffset::new(start.get().saturating_add(byte_len)),
        }
    }

    /// Returns the inclusive start offset.
    ///
    /// # Returns
    /// Starting [`ByteOffset`].
    #[must_use]
    pub const fn start(self) -> ByteOffset {
        self.start
    }

    /// Returns the exclusive end offset.
    ///
    /// # Returns
    /// Ending [`ByteOffset`].
    #[must_use]
    pub const fn end(self) -> ByteOffset {
        self.end
    }

    /// Computes the byte length of the span (`end - start`).
    ///
    /// # Returns
    /// Span length in bytes.
    #[must_use]
    pub const fn len(self) -> usize {
        self.end.get().saturating_sub(self.start.get())
    }

    /// Reports whether the span covers zero bytes.
    ///
    /// # Returns
    /// `true` iff `start == end`.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }
}

/// 0-based UTF-16 `(line, character)` coordinate required by the Language Server Protocol (LSP 3.17).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Utf16LineCol {
    /// 0-based line index.
    line: u32,
    /// 0-based UTF-16 code-unit offset within `line`.
    character_utf16: u32,
}

impl Utf16LineCol {
    /// Constructs a 0-based LSP [`Utf16LineCol`] position.
    ///
    /// # Arguments
    /// * `line` - 0-based line index.
    /// * `character_utf16` - 0-based UTF-16 code-unit column offset.
    ///
    /// # Returns
    /// [`Utf16LineCol`] coordinate.
    #[must_use]
    pub const fn new(line: u32, character_utf16: u32) -> Self {
        Self {
            line,
            character_utf16,
        }
    }

    /// Returns the 0-based line index.
    ///
    /// # Returns
    /// 0-based `u32` line number.
    #[must_use]
    pub const fn line(self) -> u32 {
        self.line
    }

    /// Returns the 0-based UTF-16 code-unit column offset.
    ///
    /// # Returns
    /// 0-based `u32` UTF-16 column offset.
    #[must_use]
    pub const fn character_utf16(self) -> u32 {
        self.character_utf16
    }

    /// Converts a validated UTF-8 [`ByteOffset`] in `source` to its 0-based [`Utf16LineCol`].
    ///
    /// Counts supplementary-plane Unicode characters (4-byte UTF-8, e.g. emoji) as 2 UTF-16 code units
    /// and BMP characters (1..=3-byte UTF-8) as 1 UTF-16 code unit, ignoring `\r` before `\n`.
    ///
    /// # Arguments
    /// * `source` - Full UTF-8 document text.
    /// * `offset` - 0-based UTF-8 [`ByteOffset`] on a valid character boundary (`<= source.len()`).
    ///
    /// # Returns
    /// Corresponding 0-based [`Utf16LineCol`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `offset` exceeds `source.len()` or splits a multi-byte UTF-8 scalar.
    pub fn from_utf8_offset(source: &str, offset: ByteOffset) -> OlangResult<Self> {
        let Some(prefix) = source.get(..offset.get()) else {
            return Err(OlangError::InvalidDomainValue {
                type_name: "Utf16LineCol",
                rejected_value: offset.get().to_string(),
                constraint: "byte offset must lie on a valid UTF-8 character boundary within source",
            });
        };
        let mut line: u32 = 0;
        let mut col_utf16: u32 = 0;
        for ch in prefix.chars() {
            if ch == '\n' {
                line = line.saturating_add(1);
                col_utf16 = 0;
            } else if ch != '\r' {
                let units: u32 = if ch.len_utf16() == 2 { 2 } else { 1 };
                col_utf16 = col_utf16.saturating_add(units);
            }
        }
        Ok(Self {
            line,
            character_utf16: col_utf16,
        })
    }

    /// Resolves this 0-based [`Utf16LineCol`] against `source` back into an exact UTF-8 [`ByteOffset`].
    ///
    /// # Arguments
    /// * `source` - Full UTF-8 document text.
    ///
    /// # Returns
    /// Exact 0-based UTF-8 [`ByteOffset`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `self` references a line or UTF-16 column outside `source`
    /// or lands inside a UTF-16 surrogate pair.
    pub fn to_utf8_offset(self, source: &str) -> OlangResult<ByteOffset> {
        let mut cur_line: u32 = 0;
        let mut cur_col_utf16: u32 = 0;
        for (byte_idx, ch) in source.char_indices() {
            if cur_line == self.line && cur_col_utf16 == self.character_utf16 {
                return Ok(ByteOffset::new(byte_idx));
            }
            if ch == '\n' {
                if cur_line == self.line {
                    return Err(self.out_of_bounds_err());
                }
                cur_line = cur_line.saturating_add(1);
                cur_col_utf16 = 0;
            } else if ch != '\r' {
                let units: u32 = if ch.len_utf16() == 2 { 2 } else { 1 };
                cur_col_utf16 = cur_col_utf16.saturating_add(units);
                if cur_line == self.line && cur_col_utf16 > self.character_utf16 {
                    return Err(self.out_of_bounds_err());
                }
            }
        }
        if cur_line == self.line && cur_col_utf16 == self.character_utf16 {
            Ok(ByteOffset::new(source.len()))
        } else {
            Err(self.out_of_bounds_err())
        }
    }

    /// Formats an [`OlangError::InvalidDomainValue`] when a UTF-16 coordinate cannot resolve in `source`.
    ///
    /// # Returns
    /// Populated [`OlangError::InvalidDomainValue`].
    fn out_of_bounds_err(self) -> OlangError {
        OlangError::InvalidDomainValue {
            type_name: "Utf16LineCol",
            rejected_value: format!("{}:{}", self.line, self.character_utf16),
            constraint: "UTF-16 line/column must lie on a valid Unicode scalar boundary within source",
        }
    }
}

/// Validated half-open LSP UTF-16 range `[start, end)` (`start <= end`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Utf16Span {
    /// Inclusive start UTF-16 coordinate.
    start: Utf16LineCol,
    /// Exclusive end UTF-16 coordinate (`>= start`).
    end: Utf16LineCol,
}

impl Utf16Span {
    /// Validates and constructs an ordered [`Utf16Span`] (`start <= end`).
    ///
    /// # Arguments
    /// * `start` - Inclusive starting [`Utf16LineCol`].
    /// * `end` - Exclusive ending [`Utf16LineCol`].
    ///
    /// # Returns
    /// Validated [`Utf16Span`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `start > end`.
    pub fn new(start: Utf16LineCol, end: Utf16LineCol) -> OlangResult<Self> {
        if start > end {
            return Err(OlangError::InvalidDomainValue {
                type_name: "Utf16Span",
                rejected_value: format!(
                    "{}:{}..{}:{}",
                    start.line(),
                    start.character_utf16(),
                    end.line(),
                    end.character_utf16()
                ),
                constraint: "UTF-16 start position must be <= end position",
            });
        }
        Ok(Self { start, end })
    }

    /// Converts a UTF-8 byte [`SourceSpan`] within `source` into an LSP [`Utf16Span`].
    ///
    /// # Arguments
    /// * `source` - Full UTF-8 document text.
    /// * `span` - Validated UTF-8 [`SourceSpan`].
    ///
    /// # Returns
    /// Corresponding [`Utf16Span`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if either endpoint of `span` is invalid in `source`.
    pub fn from_utf8_span(source: &str, span: SourceSpan) -> OlangResult<Self> {
        let start = Utf16LineCol::from_utf8_offset(source, span.start())?;
        let end = Utf16LineCol::from_utf8_offset(source, span.end())?;
        Ok(Self { start, end })
    }

    /// Converts this [`Utf16Span`] back into a UTF-8 byte [`SourceSpan`] within `source`.
    ///
    /// # Arguments
    /// * `source` - Full UTF-8 document text.
    ///
    /// # Returns
    /// Corresponding UTF-8 [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if either UTF-16 endpoint is invalid in `source`.
    pub fn to_utf8_span(self, source: &str) -> OlangResult<SourceSpan> {
        let start = self.start.to_utf8_offset(source)?;
        let end = self.end.to_utf8_offset(source)?;
        Ok(SourceSpan { start, end })
    }

    /// Returns the inclusive start coordinate.
    ///
    /// # Returns
    /// Starting [`Utf16LineCol`].
    #[must_use]
    pub const fn start(self) -> Utf16LineCol {
        self.start
    }

    /// Returns the exclusive end coordinate.
    ///
    /// # Returns
    /// Ending [`Utf16LineCol`].
    #[must_use]
    pub const fn end(self) -> Utf16LineCol {
        self.end
    }

    /// Reports whether `start == end`.
    ///
    /// # Returns
    /// `true` iff the UTF-16 range is zero-width.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.start.line == self.end.line && self.start.character_utf16 == self.end.character_utf16
    }
}
