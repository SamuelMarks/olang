// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Nested OCaml comment extractor skipping double-quoted strings and `{id|...|id}` raw strings.

use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_types::span::LineNumber;

/// Single top-level `(* ... *)` comment extracted from an OCaml source file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtractedComment {
    /// 1-based line number where the opening `(*` occurred.
    pub start_line: LineNumber,
    /// Raw text inside the outermost `(*` and `*)` delimiters.
    pub body: String,
}

/// Advances past a double-quoted OCaml string literal starting at `quote_idx`.
///
/// # Arguments
/// * `file` - Source file path for error reporting.
/// * `bytes` - Full UTF-8 byte slice of the source file.
/// * `quote_idx` - Index of the opening `"` byte.
/// * `line` - Mutable 1-based line counter updated on `0x0A` bytes.
///
/// # Returns
/// Byte index immediately following the closing `"`.
///
/// # Errors
/// Returns [`OlangError::DirectiveSyntax`] if the string literal is unterminated at EOF.
fn skip_quoted_string(
    file: &Path,
    bytes: &[u8],
    quote_idx: usize,
    line: &mut LineNumber,
) -> OlangResult<usize> {
    let start_line = *line;
    let mut idx = quote_idx.saturating_add(1);
    while let Some(&b) = bytes.get(idx) {
        if b == 0x0A {
            *line = line.increment();
        }
        if b == 0x5C {
            if bytes.get(idx.saturating_add(1)) == Some(&0x0A) {
                *line = line.increment();
            }
            idx = idx.saturating_add(2);
            continue;
        }
        if b == b'"' {
            return Ok(idx.saturating_add(1));
        }
        idx = idx.saturating_add(1);
    }
    Err(OlangError::DirectiveSyntax {
        file: file.to_path_buf(),
        line: start_line.get(),
        raw_text: String::from("unterminated double-quoted string literal"),
    })
}

/// Checks whether `brace_idx` opens an OCaml `{delim|...|delim}` raw string, and skips it if so.
///
/// # Arguments
/// * `file` - Source file path for error reporting.
/// * `bytes` - Full UTF-8 byte slice of the source file.
/// * `brace_idx` - Index of the `{` byte.
/// * `line` - Mutable 1-based [`LineNumber`] updated on `0x0A` bytes.
///
/// # Returns
/// `Ok(Some(next_idx))` if a raw string was consumed, or `Ok(None)` if `{` is a normal record/brace token.
///
/// # Errors
/// Returns [`OlangError::DirectiveSyntax`] if a matched `{delim|` raw string is unterminated at EOF.
fn try_skip_raw_string(
    file: &Path,
    bytes: &[u8],
    brace_idx: usize,
    line: &mut LineNumber,
) -> OlangResult<Option<usize>> {
    let mut cursor = brace_idx.saturating_add(1);
    let mut delim = Vec::new();
    while let Some(&b) = bytes.get(cursor) {
        if b.is_ascii_lowercase() || b == b'_' {
            delim.push(b);
            cursor = cursor.saturating_add(1);
        } else {
            break;
        }
    }
    if bytes.get(cursor) != Some(&b'|') {
        return Ok(None);
    }

    let start_line = *line;
    let mut closing = Vec::with_capacity(delim.len().saturating_add(2));
    closing.push(b'|');
    closing.extend_from_slice(&delim);
    closing.push(b'}');

    cursor = cursor.saturating_add(1);
    while let Some(&b) = bytes.get(cursor) {
        if b == 0x0A {
            *line = line.increment();
        }
        if bytes
            .get(cursor..cursor.saturating_add(closing.len()))
            .is_some_and(|tail| tail == closing.as_slice())
        {
            return Ok(Some(cursor.saturating_add(closing.len())));
        }
        cursor = cursor.saturating_add(1);
    }
    Err(OlangError::DirectiveSyntax {
        file: file.to_path_buf(),
        line: start_line.get(),
        raw_text: String::from("unterminated delimited raw string literal"),
    })
}

/// Consumes a nested `(* ... *)` OCaml comment starting at `open_idx`.
///
/// # Arguments
/// * `file` - Source file path for error reporting.
/// * `source` - Full UTF-8 source string.
/// * `open_idx` - Byte index of the outermost opening `(`.
/// * `line` - Mutable 1-based [`LineNumber`] updated on `0x0A` bytes.
///
/// # Returns
/// Pair of [`ExtractedComment`] and the byte index immediately following the matching `*)`.
///
/// # Errors
/// Returns [`OlangError::DirectiveSyntax`] on unclosed comments or embedded strings.
fn consume_comment(
    file: &Path,
    source: &str,
    open_idx: usize,
    line: &mut LineNumber,
) -> OlangResult<(ExtractedComment, usize)> {
    let bytes = source.as_bytes();
    let start_line = *line;
    let body_start = open_idx.saturating_add(2);
    let mut idx = body_start;
    let mut depth: usize = 1;

    while let Some(&b) = bytes.get(idx) {
        if b == 0x0A {
            *line = line.increment();
            idx = idx.saturating_add(1);
        } else if b == b'"' {
            idx = skip_quoted_string(file, bytes, idx, line)?;
        } else if bytes.get(idx..idx.saturating_add(2)) == Some(b"(*") {
            depth = depth.saturating_add(1);
            idx = idx.saturating_add(2);
        } else if bytes.get(idx..idx.saturating_add(2)) == Some(b"*)") {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                let body_bytes = bytes.get(body_start..idx).unwrap_or_default();
                let body = String::from_utf8_lossy(body_bytes).into_owned();
                return Ok((ExtractedComment { start_line, body }, idx.saturating_add(2)));
            }
            idx = idx.saturating_add(2);
        } else {
            idx = idx.saturating_add(1);
        }
    }

    Err(OlangError::DirectiveSyntax {
        file: file.to_path_buf(),
        line: start_line.get(),
        raw_text: String::from("unterminated (* ... *) block comment"),
    })
}

/// Extracts all outermost `(* ... *)` comments from `source` in source order.
///
/// # Arguments
/// * `file` - Source file path for syntax diagnostics.
/// * `source` - UTF-8 OCaml `.ml` or `.mli` source text.
///
/// # Returns
/// Ordered vector of [`ExtractedComment`] records.
///
/// # Errors
/// Returns [`OlangError::DirectiveSyntax`] if any comment, quoted string, or raw string is unclosed.
pub fn extract_top_level_comments(file: &Path, source: &str) -> OlangResult<Vec<ExtractedComment>> {
    let bytes = source.as_bytes();
    let mut comments = Vec::new();
    let mut idx: usize = 0;
    let mut line = LineNumber::ONE;

    while let Some(&b) = bytes.get(idx) {
        if b == 0x0A {
            line = line.increment();
            idx = idx.saturating_add(1);
        } else if bytes.get(idx..idx.saturating_add(3)) == Some(&[0x27, b'"', 0x27]) {
            idx = idx.saturating_add(3);
        } else if b == b'"' {
            idx = skip_quoted_string(file, bytes, idx, &mut line)?;
        } else if b == b'{' {
            if let Some(next_idx) = try_skip_raw_string(file, bytes, idx, &mut line)? {
                idx = next_idx;
            } else {
                idx = idx.saturating_add(1);
            }
        } else if bytes.get(idx..idx.saturating_add(2)) == Some(b"(*") {
            let (comment, next_idx) = consume_comment(file, source, idx, &mut line)?;
            comments.push(comment);
            idx = next_idx;
        } else {
            idx = idx.saturating_add(1);
        }
    }

    Ok(comments)
}
