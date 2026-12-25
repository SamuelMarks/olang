// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! UTF-8 identifiers, labels (`~lbl`, `?opt`), polymorphic variant tags, and symbolic operators.

use super::literals_and_comments::{
    lex_double_quoted_string, lex_number, lex_single_quote, try_lex_raw_string,
};
use super::{Keyword, Token, TokenKind, is_letop_lead, is_operator_char, lex_err, tok};
use crate::source_map::SourceMap;
use olang_error::OlangResult;
use olang_types::compiler::{
    LabelIdent, LowerIdent, OperatorIdent, PolyVarName, UpperIdent, is_ocaml_ident_continue,
    is_ocaml_lower_start,
};

/// Scans an identifier continuation run starting at `start` (where `first` was already decoded).
///
/// # Arguments
/// * `source` - Preprocessed UTF-8 source text.
/// * `start` - Start byte index of `first`.
/// * `first_len` - UTF-8 byte length of `first`.
///
/// # Returns
/// Exclusive end byte index of the identifier run.
pub(super) fn scan_ident_end(source: &str, start: usize, first_len: usize) -> usize {
    let mut end = start.saturating_add(first_len);
    let rest = source.get(end..).unwrap_or_default();
    for ch in rest.chars() {
        if is_ocaml_ident_continue(ch) {
            end = end.saturating_add(ch.len_utf8());
        } else {
            break;
        }
    }
    end
}

/// Attempts to lex a `~label:` / `~label` or `?label:` / `?label` prefix, returning `None` for operators/punctuation.
///
/// # Arguments
/// * `source` - Preprocessed UTF-8 source text.
/// * `start` - Byte index of `'~'` or `'?'`.
/// * `is_optional` - `true` for `'?'`, `false` for `'~'`.
///
/// # Returns
/// `Some((Token, next_idx))` when a valid label identifier follows `'~'`/`'?'`, or `None` otherwise.
pub(super) fn try_lex_label(
    source: &str,
    start: usize,
    is_optional: bool,
) -> Option<(Token, usize)> {
    let bytes = source.as_bytes();
    let ident_start = start.saturating_add(1);
    let tail = source.get(ident_start..).unwrap_or_default();
    let first = tail.chars().next()?;
    if !is_ocaml_lower_start(first) {
        return None;
    }
    let ident_end = scan_ident_end(source, ident_start, first.len_utf8());
    let ident_str = source.get(ident_start..ident_end).unwrap_or_default();
    let lbl = LabelIdent::new(ident_str).ok()?;
    let has_colon = bytes.get(ident_end) == Some(&b':')
        && !matches!(
            bytes.get(ident_end.saturating_add(1)),
            Some(b':' | b'=' | b'>')
        );
    if has_colon {
        let end = ident_end.saturating_add(1);
        let kind = if is_optional {
            TokenKind::OptLabel(lbl)
        } else {
            TokenKind::TildeLabel(lbl)
        };
        Some((tok(kind, start, end), end))
    } else {
        let kind = if is_optional {
            TokenKind::OptPun(lbl)
        } else {
            TokenKind::TildePun(lbl)
        };
        Some((tok(kind, start, ident_end), ident_end))
    }
}

/// Scans maximal symbolic operator continuation characters starting at `start`.
///
/// # Arguments
/// * `source` - Preprocessed UTF-8 source text.
/// * `start` - Starting byte offset.
///
/// # Returns
/// Exclusive ending byte offset.
pub(super) fn scan_operator_end(source: &str, start: usize) -> usize {
    let mut end = start;
    let tail = source.get(start..).unwrap_or_default();
    for ch in tail.chars() {
        if is_operator_char(ch) {
            end = end.saturating_add(ch.len_utf8());
        } else {
            break;
        }
    }
    end
}

/// Lexes a `[` bracket or multi-character bracket-prefixed token (`[|`, `[@`, `[@@`, `[@@@`, `[%`, `[%%`, `[>`, `[<`).
///
/// # Arguments
/// * `bytes` - Preprocessed UTF-8 byte slice.
/// * `idx` - Byte index of `'['`.
///
/// # Returns
/// Pair `(Token, next_byte_idx)`.
pub(super) fn lex_left_bracket(bytes: &[u8], idx: usize) -> (Token, usize) {
    if bytes.get(idx..idx.saturating_add(4)) == Some(b"[@@@") {
        let end = idx.saturating_add(4);
        (tok(TokenKind::LBracketAtAtAt, idx, end), end)
    } else if bytes.get(idx..idx.saturating_add(3)) == Some(b"[@@") {
        let end = idx.saturating_add(3);
        (tok(TokenKind::LBracketAtAt, idx, end), end)
    } else if bytes.get(idx..idx.saturating_add(2)) == Some(b"[@") {
        let end = idx.saturating_add(2);
        (tok(TokenKind::LBracketAt, idx, end), end)
    } else if bytes.get(idx..idx.saturating_add(3)) == Some(b"[%%") {
        let end = idx.saturating_add(3);
        (tok(TokenKind::LBracketPercentPercent, idx, end), end)
    } else if bytes.get(idx..idx.saturating_add(2)) == Some(b"[%") {
        let end = idx.saturating_add(2);
        (tok(TokenKind::LBracketPercent, idx, end), end)
    } else if bytes.get(idx..idx.saturating_add(2)) == Some(b"[|") {
        let end = idx.saturating_add(2);
        (tok(TokenKind::LArray, idx, end), end)
    } else if bytes.get(idx..idx.saturating_add(2)) == Some(b"[>") {
        let end = idx.saturating_add(2);
        (tok(TokenKind::LBracketGt, idx, end), end)
    } else if bytes.get(idx..idx.saturating_add(2)) == Some(b"[<") {
        let end = idx.saturating_add(2);
        (tok(TokenKind::LBracketLt, idx, end), end)
    } else {
        let end = idx.saturating_add(1);
        (tok(TokenKind::LBracket, idx, end), end)
    }
}

/// Lexes an identifier, keyword, wildcard `_`, or `let*`/`and+` binding operator starting at `idx`.
///
/// # Arguments
/// * `source` - Preprocessed UTF-8 source text.
/// * `idx` - Byte index of `first`.
/// * `first` - Decoded initial character (`is_ascii_uppercase` or `is_ocaml_lower_start`).
///
/// # Returns
/// Pair `(Token, next_byte_idx)`.
pub(super) fn lex_ident_or_keyword(source: &str, idx: usize, first: char) -> (Token, usize) {
    let end = scan_ident_end(source, idx, first.len_utf8());
    let word = source.get(idx..end).unwrap_or_default();

    if let Ok(up) = UpperIdent::new(word) {
        return (tok(TokenKind::Upper(up), idx, end), end);
    }
    if (word == "let" || word == "and")
        && let Some(op_first) = source.get(end..).unwrap_or_default().chars().next()
        && is_letop_lead(op_first)
    {
        let op_end = scan_operator_end(source, end);
        let full_letop = source.get(idx..op_end).unwrap_or_default().to_owned();
        return (tok(TokenKind::LetOp(full_letop), idx, op_end), op_end);
    }
    if let Some(kw) = Keyword::from_ident(word) {
        return (tok(TokenKind::Keyword(kw), idx, end), end);
    }
    let kind = LowerIdent::new(word).map_or(TokenKind::Underscore, TokenKind::Lower);
    (tok(kind, idx, end), end)
}

/// Lexes a symbolic operator sequence starting at `idx`, or rejects non-operator characters.
///
/// # Arguments
/// * `source` - Preprocessed UTF-8 source text.
/// * `idx` - Byte index of `first`.
/// * `first` - Decoded initial character at `idx`.
/// * `source_map` - [`SourceMap`] for error reporting.
///
/// # Returns
/// Pair `(Token, next_byte_idx)`.
///
/// # Errors
/// Returns [`olang_error::OlangError::Lexical`] if `first` is not a valid OCaml operator symbol.
pub(super) fn lex_symbolic_operator(
    source: &str,
    idx: usize,
    first: char,
    source_map: &SourceMap,
) -> OlangResult<(Token, usize)> {
    let end = scan_operator_end(source, idx).max(idx.saturating_add(first.len_utf8()));
    let op_str = source.get(idx..end).unwrap_or_default();
    let op = OperatorIdent::new(op_str).map_err(|_| {
        lex_err(
            source_map,
            idx,
            format!(
                "unexpected character '{first}' (U+{:04X})",
                u32::from(first)
            ),
        )
    })?;
    let kind = match op.as_str() {
        "=" => TokenKind::Equal,
        "+=" => TokenKind::PlusEqual,
        "->" => TokenKind::Arrow,
        "<-" => TokenKind::LeftArrow,
        "!=" => TokenKind::InfixOp(op),
        _ if matches!(first, '!' | '~' | '?') => TokenKind::PrefixOp(op),
        _ => TokenKind::InfixOp(op),
    };
    Ok((tok(kind, idx, end), end))
}

/// Lexes a colon-prefixed token (`::`, `:=`, `:>`, or `:`) at `idx`.
///
/// # Arguments
/// * `bytes` - Preprocessed UTF-8 byte slice.
/// * `idx` - Byte index of `':'`.
///
/// # Returns
/// Pair `(Token, next_byte_idx)`.
pub(super) fn lex_colon_token(bytes: &[u8], idx: usize) -> (Token, usize) {
    if bytes.get(idx..idx.saturating_add(2)) == Some(b"::") {
        let end = idx.saturating_add(2);
        (tok(TokenKind::ColonColon, idx, end), end)
    } else if bytes.get(idx..idx.saturating_add(2)) == Some(b":=") {
        let end = idx.saturating_add(2);
        (tok(TokenKind::ColonEqual, idx, end), end)
    } else if bytes.get(idx..idx.saturating_add(2)) == Some(b":>") {
        let end = idx.saturating_add(2);
        (tok(TokenKind::Coerce, idx, end), end)
    } else {
        let end = idx.saturating_add(1);
        (tok(TokenKind::Colon, idx, end), end)
    }
}

/// Dispatches a single non-whitespace, non-comment token starting at `idx`.
///
/// # Arguments
/// * `source` - Preprocessed UTF-8 source text.
/// * `idx` - Starting byte offset (`< source.len()`).
/// * `source_map` - [`SourceMap`] for error reporting.
///
/// # Returns
/// Pair `(Token, next_byte_idx)`.
///
/// # Errors
/// Returns [`olang_error::OlangError::Lexical`] on malformed literals, tags, or unrecognized characters.
pub(super) fn lex_next_token(
    source: &str,
    idx: usize,
    source_map: &SourceMap,
) -> OlangResult<(Token, usize)> {
    let bytes = source.as_bytes();
    let b = bytes.get(idx).copied().unwrap_or(0);
    match b {
        b'"' => lex_double_quoted_string(source, idx, source_map),
        b'\'' => lex_single_quote(source, idx, source_map),
        b'0'..=b'9' => lex_number(source, idx, source_map),
        b'{' => Ok(
            try_lex_raw_string(source, idx, source_map)?.unwrap_or_else(|| {
                if bytes.get(idx..idx.saturating_add(2)) == Some(b"{<") {
                    let end = idx.saturating_add(2);
                    (tok(TokenKind::LObjCopy, idx, end), end)
                } else {
                    let end = idx.saturating_add(1);
                    (tok(TokenKind::LBrace, idx, end), end)
                }
            }),
        ),
        b'[' => Ok(lex_left_bracket(bytes, idx)),
        b'|' if bytes.get(idx..idx.saturating_add(2)) == Some(b"|]") => {
            let end = idx.saturating_add(2);
            Ok((tok(TokenKind::RArray, idx, end), end))
        }
        b'|' if scan_operator_end(source, idx) == idx.saturating_add(1) => {
            let end = idx.saturating_add(1);
            Ok((tok(TokenKind::Pipe, idx, end), end))
        }
        b'>' if bytes.get(idx..idx.saturating_add(2)) == Some(b">}") => {
            let end = idx.saturating_add(2);
            Ok((tok(TokenKind::RObjCopy, idx, end), end))
        }
        b'(' => Ok((
            tok(TokenKind::LParen, idx, idx.saturating_add(1)),
            idx.saturating_add(1),
        )),
        b')' => Ok((
            tok(TokenKind::RParen, idx, idx.saturating_add(1)),
            idx.saturating_add(1),
        )),
        b']' => Ok((
            tok(TokenKind::RBracket, idx, idx.saturating_add(1)),
            idx.saturating_add(1),
        )),
        b'}' => Ok((
            tok(TokenKind::RBrace, idx, idx.saturating_add(1)),
            idx.saturating_add(1),
        )),
        b',' => Ok((
            tok(TokenKind::Comma, idx, idx.saturating_add(1)),
            idx.saturating_add(1),
        )),
        b';' => {
            let (kind, len) = if bytes.get(idx..idx.saturating_add(2)) == Some(b";;") {
                (TokenKind::SemiSemi, 2)
            } else {
                (TokenKind::Semi, 1)
            };
            let end = idx.saturating_add(len);
            Ok((tok(kind, idx, end), end))
        }
        b':' => Ok(lex_colon_token(bytes, idx)),
        b'.' => {
            let (kind, len) = if bytes.get(idx..idx.saturating_add(2)) == Some(b"..") {
                (TokenKind::DotDot, 2)
            } else {
                (TokenKind::Dot, 1)
            };
            let end = idx.saturating_add(len);
            Ok((tok(kind, idx, end), end))
        }
        b'#' if scan_operator_end(source, idx) == idx.saturating_add(1) => {
            let end = idx.saturating_add(1);
            Ok((tok(TokenKind::Hash, idx, end), end))
        }
        b'~' | b'?' => lex_tilde_or_question(source, idx, b, source_map),
        b'`' => lex_backtick_tag(source, idx, source_map),
        _ => {
            let tail = source.get(idx..).unwrap_or_default();
            let ch = tail.chars().next().unwrap_or('\0');
            if ch.is_ascii_uppercase() || is_ocaml_lower_start(ch) {
                Ok(lex_ident_or_keyword(source, idx, ch))
            } else {
                lex_symbolic_operator(source, idx, ch, source_map)
            }
        }
    }
}

/// Lexes a `'~'` or `'?'` token as a label, punned label, standalone punctuation, or prefix operator.
///
/// # Arguments
/// * `source` - Preprocessed UTF-8 source text.
/// * `idx` - Byte index of `'~'` or `'?'`.
/// * `lead_byte` - Either `b'~'` or `b'?'`.
/// * `source_map` - [`SourceMap`] for error reporting.
///
/// # Returns
/// Pair `(Token, next_byte_idx)`.
///
/// # Errors
/// Returns [`olang_error::OlangError::Lexical`] only if operator construction fails.
pub(super) fn lex_tilde_or_question(
    source: &str,
    idx: usize,
    lead_byte: u8,
    source_map: &SourceMap,
) -> OlangResult<(Token, usize)> {
    let is_opt = lead_byte == b'?';
    try_lex_label(source, idx, is_opt).map_or_else(
        || {
            if scan_operator_end(source, idx.saturating_add(1)) == idx.saturating_add(1) {
                let end = idx.saturating_add(1);
                let kind = if is_opt {
                    TokenKind::Question
                } else {
                    TokenKind::Tilde
                };
                Ok((tok(kind, idx, end), end))
            } else {
                lex_symbolic_operator(source, idx, char::from(lead_byte), source_map)
            }
        },
        Ok,
    )
}

/// Lexes a polymorphic variant backtick constructor tag `` `Tag `` starting at `idx`.
///
/// # Arguments
/// * `source` - Preprocessed UTF-8 source text.
/// * `idx` - Byte index of `` ` ``.
/// * `source_map` - [`SourceMap`] for error reporting.
///
/// # Returns
/// Pair `(Token, next_byte_idx)`.
///
/// # Errors
/// Returns [`olang_error::OlangError::Lexical`] if no valid tag identifier follows `` ` ``.
pub(super) fn lex_backtick_tag(
    source: &str,
    idx: usize,
    source_map: &SourceMap,
) -> OlangResult<(Token, usize)> {
    let tag_start = idx.saturating_add(1);
    let tail = source.get(tag_start..).unwrap_or_default();
    let Some(first) = tail.chars().next() else {
        return Err(lex_err(
            source_map,
            idx,
            "expected tag identifier after '`'",
        ));
    };
    let end = scan_ident_end(source, tag_start, first.len_utf8());
    let raw_tag = source.get(tag_start..end).unwrap_or_default();
    let pv = PolyVarName::new(raw_tag).map_err(|_| {
        lex_err(
            source_map,
            idx,
            format!("invalid polymorphic variant tag '`{raw_tag}'"),
        )
    })?;
    Ok((tok(TokenKind::BacktickTag(pv), idx, end), end))
}
