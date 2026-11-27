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
