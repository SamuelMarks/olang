// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Nested `(* ... *)` comments, string/character escapes, raw strings, and numeric literals.

use super::idents_and_ops::scan_ident_end;
use super::{IntSuffix, Keyword, Token, TokenKind, lex_err, tok};
use crate::source_map::SourceMap;
use olang_error::OlangResult;
use olang_types::compiler::{LowerIdent, UpperIdent, is_ocaml_lower_start};

/// Scans a raw-string delimiter tag (`[a-z_]` and UTF-8 lowercase identifier start chars) starting at `delim_start`.
///
/// # Arguments
/// * `source` - Preprocessed UTF-8 source text.
/// * `delim_start` - Starting byte index of the delimiter tag.
///
/// # Returns
/// Exclusive end byte index of the delimiter tag.
pub(super) fn scan_raw_string_delim(source: &str, delim_start: usize) -> usize {
    let mut cursor = delim_start;
    let tail = source.get(delim_start..).unwrap_or_default();
    for ch in tail.chars() {
        if is_ocaml_lower_start(ch) {
            cursor = cursor.saturating_add(ch.len_utf8());
        } else {
            break;
        }
    }
    cursor
}

/// Scans for the matching closing `|{delim}}` of a raw string starting after `|` at `pipe_idx`.
///
/// # Arguments
/// * `source` - Preprocessed UTF-8 source text.
/// * `pipe_idx` - Byte index of the opening `|`.
/// * `delim` - Opening delimiter tag string.
///
/// # Returns
/// `Some((body_string, next_byte_idx))` when `|{delim}}` is found, or `None` at EOF.
pub(super) fn find_raw_string_end(
    source: &str,
    pipe_idx: usize,
    delim: &str,
) -> Option<(String, usize)> {
    let bytes = source.as_bytes();
    let closing = format!("|{delim}}}");
    let closing_bytes = closing.as_bytes();
    let body_start = pipe_idx.saturating_add(1);
    let mut cursor = body_start;
    while cursor < bytes.len() {
        if bytes
            .get(cursor..cursor.saturating_add(closing_bytes.len()))
            .is_some_and(|tail| tail == closing_bytes)
        {
            let body = source
                .get(body_start..cursor)
                .unwrap_or_default()
                .to_owned();
            return Some((body, cursor.saturating_add(closing_bytes.len())));
        }
        cursor = cursor.saturating_add(1);
    }
    None
}

/// Skips over a double-quoted `"..."` string literal inside a `(* ... *)` comment (handling `\\` and `\"`).
///
/// # Arguments
/// * `bytes` - Preprocessed UTF-8 byte buffer.
/// * `quote_idx` - Byte index of the opening `"`.
///
/// # Returns
/// Byte index immediately after the closing `"`, or `bytes.len()` if EOF is reached first.
pub(super) fn skip_string_in_comment(bytes: &[u8], quote_idx: usize) -> usize {
    let mut cursor = quote_idx.saturating_add(1);
    while let Some(&b) = bytes.get(cursor) {
        if b == b'"' {
            return cursor.saturating_add(1);
        }
        if b == b'\\' {
            cursor = cursor.saturating_add(2);
        } else {
            cursor = cursor.saturating_add(1);
        }
    }
    bytes.len()
}

/// Skips over a `{delim|...|delim}` raw string inside a `(* ... *)` comment, or advances 1 byte for an ordinary `{`.
///
/// # Arguments
/// * `source` - Preprocessed UTF-8 source text.
/// * `brace_idx` - Byte index of `{`.
///
/// # Returns
/// `Some(next_idx)` after `|delim}` (or `brace_idx + 1` if not `{delim|`), or `None` if `{delim|` is unclosed at EOF.
pub(super) fn skip_brace_in_comment(source: &str, brace_idx: usize) -> Option<usize> {
    let delim_start = brace_idx.saturating_add(1);
    let pipe_idx = scan_raw_string_delim(source, delim_start);
    if source.as_bytes().get(pipe_idx) != Some(&b'|') {
        return Some(brace_idx.saturating_add(1));
    }
    let delim = source.get(delim_start..pipe_idx).unwrap_or_default();
    find_raw_string_end(source, pipe_idx, delim).map(|(_, end)| end)
}

/// Skips a `'c'` or `'\c'` character literal inside a comment (so `'"'` never opens a string), or advances 1 byte for apostrophes.
///
/// # Arguments
/// * `bytes` - Preprocessed UTF-8 byte buffer.
/// * `quote_idx` - Byte index of `'`.
///
/// # Returns
/// Next byte index after the character literal or single apostrophe.
pub(super) fn skip_quote_in_comment(bytes: &[u8], quote_idx: usize) -> usize {
    if bytes.get(quote_idx.saturating_add(1)) == Some(&b'\\')
        && bytes.get(quote_idx.saturating_add(3)) == Some(&b'\'')
    {
        quote_idx.saturating_add(4)
    } else if !matches!(
        bytes.get(quote_idx.saturating_add(1)),
        Some(b'\'' | 0x0A) | None
    ) && bytes.get(quote_idx.saturating_add(2)) == Some(&b'\'')
    {
        quote_idx.saturating_add(3)
    } else {
        quote_idx.saturating_add(1)
    }
}

/// Scans a nested `(* ... *)` comment while skipping `"..."`, `'c'`, and `{delim|...|delim}` literals.
///
/// # Arguments
/// * `source` - Preprocessed UTF-8 source text.
/// * `open_idx` - Byte index of the outermost `(`.
///
/// # Returns
/// `Some(end_idx)` after the matching outermost `*)`, or `None` if EOF is reached first.
pub(super) fn try_skip_comment_lexical(source: &str, open_idx: usize) -> Option<usize> {
    let bytes = source.as_bytes();
    let mut cursor = open_idx.saturating_add(2);
    let mut depth: usize = 1;
    while cursor < bytes.len() {
        if bytes.get(cursor..cursor.saturating_add(2)) == Some(b"(*") {
            depth = depth.saturating_add(1);
            cursor = cursor.saturating_add(2);
        } else if bytes.get(cursor..cursor.saturating_add(2)) == Some(b"*)") {
            depth = depth.saturating_sub(1);
            cursor = cursor.saturating_add(2);
            if depth == 0 {
                return Some(cursor);
            }
        } else if bytes.get(cursor) == Some(&b'"') {
            cursor = skip_string_in_comment(bytes, cursor);
        } else if bytes.get(cursor) == Some(&b'{') {
            cursor = skip_brace_in_comment(source, cursor)?;
        } else if bytes.get(cursor) == Some(&b'\'') {
            cursor = skip_quote_in_comment(bytes, cursor);
        } else {
            cursor = cursor.saturating_add(1);
        }
    }
    None
}

/// Skips an arbitrarily nested `(* ... *)` OCaml block comment starting at `open_idx`.
///
/// Respects nested `(* ... *)`, double-quoted strings `"..."`, character literals `'"'`, and raw
/// strings `{id|...|id}`, rejecting unterminated string or raw-string literals inside comments
/// just as upstream OCaml `lexer.mll` does.
///
/// # Arguments
/// * `source` - Preprocessed UTF-8 source text.
/// * `open_idx` - Byte index of the outermost `(`.
/// * `source_map` - [`SourceMap`] for error reporting.
///
/// # Returns
/// Byte index immediately after the matching outermost `*)`.
///
/// # Errors
/// Returns [`olang_error::OlangError::Lexical`] if EOF is reached before the comment or an interior string literal closes.
pub(super) fn skip_nested_comment(
    source: &str,
    open_idx: usize,
    source_map: &SourceMap,
) -> OlangResult<usize> {
    try_skip_comment_lexical(source, open_idx).ok_or_else(|| {
        lex_err(
            source_map,
            open_idx,
            "unterminated (* ... *) block comment or string literal inside comment",
        )
    })
}

/// Decodes a single-byte OCaml escape sequence (`\n`, `\xHH`, `\065`, `\o101`, etc.) starting after `\`.
///
/// # Arguments
/// * `source` - Full preprocessed UTF-8 source text.
/// * `esc_idx` - Byte index immediately following the `\` character.
/// * `source_map` - [`SourceMap`] for error reporting.
///
/// # Returns
/// Pair `(decoded_byte, next_byte_idx)`.
///
/// # Errors
/// Returns [`olang_error::OlangError::Lexical`] if the escape sequence is unknown, truncated, or out of `0..=255`.
pub(super) fn decode_byte_escape(
    source: &str,
    esc_idx: usize,
    source_map: &SourceMap,
) -> OlangResult<(u8, usize)> {
    let bytes = source.as_bytes();
    let Some(&lead) = bytes.get(esc_idx) else {
        return Err(lex_err(
            source_map,
            esc_idx.saturating_sub(1),
            "truncated backslash escape at end of input",
        ));
    };
    match lead {
        b'\\' => Ok((b'\\', esc_idx.saturating_add(1))),
        b'"' => Ok((b'"', esc_idx.saturating_add(1))),
        b'\'' => Ok((b'\'', esc_idx.saturating_add(1))),
        b'n' => Ok((0x0A, esc_idx.saturating_add(1))),
        b'r' => Ok((0x0D, esc_idx.saturating_add(1))),
        b't' => Ok((0x09, esc_idx.saturating_add(1))),
        b'b' => Ok((0x08, esc_idx.saturating_add(1))),
        b' ' => Ok((b' ', esc_idx.saturating_add(1))),
        b'x' => {
            let end = esc_idx.saturating_add(3);
            let hex = source
                .get(esc_idx.saturating_add(1)..end)
                .filter(|s| s.bytes().all(|b| b.is_ascii_hexdigit()))
                .ok_or_else(|| {
                    lex_err(source_map, esc_idx, "expected two hex digits after '\\x'")
                })?;
            let val = u8::from_str_radix(hex, 16).unwrap_or(0);
            Ok((val, end))
        }
        b'o' => {
            let end = esc_idx.saturating_add(4);
            let oct = source
                .get(esc_idx.saturating_add(1)..end)
                .filter(|s| s.bytes().all(|b| matches!(b, b'0'..=b'7')))
                .ok_or_else(|| {
                    lex_err(
                        source_map,
                        esc_idx,
                        "expected three octal digits after '\\o'",
                    )
                })?;
            let val_u16 = u16::from_str_radix(oct, 8).unwrap_or(0);
            let byte = u8::try_from(val_u16)
                .map_err(|_| lex_err(source_map, esc_idx, "octal escape exceeds 0o377"))?;
            Ok((byte, end))
        }
        b'0'..=b'9' => {
            let end = esc_idx.saturating_add(3);
            let dec = source
                .get(esc_idx..end)
                .filter(|s| s.bytes().all(|b| b.is_ascii_digit()))
                .ok_or_else(|| {
                    lex_err(
                        source_map,
                        esc_idx,
                        "expected three decimal digits in escape",
                    )
                })?;
            let val_u16: u16 = dec.parse().unwrap_or(256);
            let byte = u8::try_from(val_u16)
                .map_err(|_| lex_err(source_map, esc_idx, "decimal escape exceeds 255"))?;
            Ok((byte, end))
        }
        _ => Err(lex_err(
            source_map,
            esc_idx,
            format!("unknown character escape '\\{}'", char::from(lead)),
        )),
    }
}

/// Decodes a `\u{HEX}` Unicode scalar escape inside a double-quoted string starting at `u_idx` (`b'u'`).
///
/// # Arguments
/// * `source` - Full preprocessed UTF-8 source text.
/// * `u_idx` - Byte index of the `'u'` byte after `\`.
/// * `out` - Output byte buffer receiving the encoded UTF-8 bytes.
/// * `source_map` - [`SourceMap`] for error reporting.
///
/// # Returns
/// Byte index immediately after the closing `}`.
///
/// # Errors
/// Returns [`olang_error::OlangError::Lexical`] on missing braces, invalid hex digits, or surrogate/out-of-range codepoints.
pub(super) fn decode_unicode_string_escape(
    source: &str,
    u_idx: usize,
    out: &mut Vec<u8>,
    source_map: &SourceMap,
) -> OlangResult<usize> {
    let bytes = source.as_bytes();
    if bytes.get(u_idx.saturating_add(1)) != Some(&b'{') {
        return Err(lex_err(source_map, u_idx, "expected '{' after '\\u'"));
    }
    let hex_start = u_idx.saturating_add(2);
    let mut cursor = hex_start;
    while let Some(&b) = bytes.get(cursor) {
        if b == b'}' {
            break;
        }
        cursor = cursor.saturating_add(1);
    }
    if bytes.get(cursor) != Some(&b'}') {
        return Err(lex_err(source_map, u_idx, "unclosed '\\u{...}' escape"));
    }
    let hex_slice = source.get(hex_start..cursor).unwrap_or_default();
    let valid_hex =
        (1..=6).contains(&hex_slice.len()) && hex_slice.bytes().all(|b| b.is_ascii_hexdigit());
    if !valid_hex {
        return Err(lex_err(
            source_map,
            u_idx,
            "expected 1..=6 hex digits inside '\\u{...}'",
        ));
    }
    let codepoint = u32::from_str_radix(hex_slice, 16).unwrap_or(0x11_0000);
    let scalar = char::from_u32(codepoint).ok_or_else(|| {
        lex_err(
            source_map,
            u_idx,
            format!("invalid Unicode scalar value U+{codepoint:04X}"),
        )
    })?;
    let mut utf8_buf = [0_u8; 4];
    let encoded = scalar.encode_utf8(&mut utf8_buf);
    out.extend_from_slice(encoded.as_bytes());
    Ok(cursor.saturating_add(1))
}

/// Lexes a double-quoted OCaml string literal starting at `quote_idx`.
///
/// # Arguments
/// * `source` - Full preprocessed UTF-8 source text.
/// * `quote_idx` - Byte index of opening `"`.
/// * `source_map` - [`SourceMap`] for error reporting.
///
/// # Returns
/// Pair `(Token, next_byte_idx)`.
///
/// # Errors
/// Returns [`olang_error::OlangError::Lexical`] on unterminated strings or invalid escape sequences.
pub(super) fn lex_double_quoted_string(
    source: &str,
    quote_idx: usize,
    source_map: &SourceMap,
) -> OlangResult<(Token, usize)> {
    let bytes = source.as_bytes();
    let mut out = Vec::new();
    let mut cursor = quote_idx.saturating_add(1);

    while let Some(&b) = bytes.get(cursor) {
        if b == b'"' {
            let end = cursor.saturating_add(1);
            return Ok((tok(TokenKind::StringLit(out), quote_idx, end), end));
        }
        if b == b'\\' {
            let esc_idx = cursor.saturating_add(1);
            if bytes.get(esc_idx) == Some(&0x0A) {
                cursor = esc_idx.saturating_add(1);
                while matches!(bytes.get(cursor), Some(b' ' | b'\t')) {
                    cursor = cursor.saturating_add(1);
                }
                continue;
            }
            if bytes.get(esc_idx) == Some(&b'u') {
                cursor = decode_unicode_string_escape(source, esc_idx, &mut out, source_map)?;
                continue;
            }
            let (decoded, next_idx) = decode_byte_escape(source, esc_idx, source_map)?;
            out.push(decoded);
            cursor = next_idx;
            continue;
        }
        out.push(b);
        cursor = cursor.saturating_add(1);
    }

    Err(lex_err(
        source_map,
        quote_idx,
        "unterminated double-quoted string literal",
    ))
}

/// Checks if `{` at `brace_idx` begins an OCaml `{delim|...|delim}` raw string and lexes it if so.
///
/// # Arguments
/// * `source` - Full preprocessed UTF-8 source text.
/// * `brace_idx` - Byte index of `{`.
/// * `source_map` - [`SourceMap`] for error reporting.
///
/// # Returns
/// `Ok(Some((Token, next_idx)))` for raw strings, or `Ok(None)` when `{` is a record/object brace.
///
/// # Errors
/// Returns [`olang_error::OlangError::Lexical`] if a matched `{delim|` raw string reaches EOF without `|delim}`.
pub(super) fn try_lex_raw_string(
    source: &str,
    brace_idx: usize,
    source_map: &SourceMap,
) -> OlangResult<Option<(Token, usize)>> {
    let bytes = source.as_bytes();
    let delim_start = brace_idx.saturating_add(1);
    let cursor = scan_raw_string_delim(source, delim_start);
    if bytes.get(cursor) != Some(&b'|') {
        return Ok(None);
    }

    let delim = source
        .get(delim_start..cursor)
        .unwrap_or_default()
        .to_owned();
    if let Some((body, end)) = find_raw_string_end(source, cursor, &delim) {
        return Ok(Some((
            tok(TokenKind::RawStringLit(delim, body), brace_idx, end),
            end,
        )));
    }

    Err(lex_err(
        source_map,
        brace_idx,
        format!("unterminated raw string literal '{{{delim}|'"),
    ))
}

/// Lexes a quoted-string extension `{%ext [delim]|...| [delim]}` or `{%%ext [delim]|...| [delim]}`
/// into its canonical `[%ext {delim|...|delim}]` / `[%%ext {delim|...|delim}]` token sequence.
///
/// # Arguments
/// * `source` - Preprocessed UTF-8 source text.
/// * `brace_idx` - Byte index of `{` in `{%`.
/// * `out_tokens` - Output token vector receiving the desugared extension tokens.
/// * `source_map` - [`SourceMap`] for error reporting.
///
/// # Returns
/// Byte index immediately after the closing `}`.
///
/// # Errors
/// Returns [`olang_error::OlangError::Lexical`] on missing extension name, missing `|`, or unterminated body.
pub(super) fn lex_quoted_extension(
    source: &str,
    brace_idx: usize,
    out_tokens: &mut Vec<Token>,
    source_map: &SourceMap,
) -> OlangResult<usize> {
    let bytes = source.as_bytes();
    let (open_kind, mut cursor) = if bytes.get(brace_idx.saturating_add(2)) == Some(&b'%') {
        (
            TokenKind::LBracketPercentPercent,
            brace_idx.saturating_add(3),
        )
    } else {
        (TokenKind::LBracketPercent, brace_idx.saturating_add(2))
    };
    let mut ext_tokens = vec![tok(open_kind, brace_idx, cursor)];

    loop {
        let seg_tail = source.get(cursor..).unwrap_or_default();
        let first = seg_tail.chars().next().unwrap_or('\0');
        if !(first.is_ascii_uppercase() || is_ocaml_lower_start(first)) {
            return Err(lex_err(
                source_map,
                brace_idx,
                "expected extension identifier after '{%'",
            ));
        }
        let seg_end = scan_ident_end(source, cursor, first.len_utf8());
        let word = source.get(cursor..seg_end).unwrap_or_default();
        let seg_kind = UpperIdent::new(word).map_or_else(
            |_| {
                Keyword::from_ident(word).map_or_else(
                    || LowerIdent::new(word).map_or(TokenKind::Underscore, TokenKind::Lower),
                    TokenKind::Keyword,
                )
            },
            TokenKind::Upper,
        );
        ext_tokens.push(tok(seg_kind, cursor, seg_end));
        cursor = seg_end;
        if bytes.get(cursor) == Some(&b'.') {
            let dot_end = cursor.saturating_add(1);
            ext_tokens.push(tok(TokenKind::Dot, cursor, dot_end));
            cursor = dot_end;
        } else {
            break;
        }
    }

    let delim = if bytes.get(cursor) == Some(&b'|') {
        String::new()
    } else if matches!(bytes.get(cursor), Some(b' ' | b'\t' | 0x0A)) {
        while matches!(bytes.get(cursor), Some(b' ' | b'\t' | 0x0A)) {
            cursor = cursor.saturating_add(1);
        }
        let delim_start = cursor;
        cursor = scan_raw_string_delim(source, delim_start);
        if bytes.get(cursor) != Some(&b'|') {
            return Err(lex_err(
                source_map,
                brace_idx,
                "expected '|' after delimiter in quoted string extension",
            ));
        }
        source
            .get(delim_start..cursor)
            .unwrap_or_default()
            .to_owned()
    } else {
        return Err(lex_err(
            source_map,
            brace_idx,
            "expected '|' or whitespace in quoted string extension",
        ));
    };

    let (body, end) = find_raw_string_end(source, cursor, &delim).ok_or_else(|| {
        lex_err(
            source_map,
            brace_idx,
            format!("unterminated quoted string extension '{{{delim}|'"),
        )
    })?;

    let raw_end = end.saturating_sub(1);
    out_tokens.extend(ext_tokens);
    out_tokens.push(tok(TokenKind::RawStringLit(delim, body), cursor, raw_end));
    out_tokens.push(tok(TokenKind::RBracket, raw_end, end));
    Ok(end)
}

/// Checks whether `'c'` is immediately continued by identifier characters (forming `'c'rest`, e.g. `'a''` or `'a'1`).
///
/// # Arguments
/// * `first` - Byte immediately after the opening `'`.
/// * `after_second_quote` - Optional byte immediately after the second `'`.
///
/// # Returns
/// `true` if `'first'` is the prefix of a longer primed type variable rather than a 1-byte `char` literal.
pub(super) const fn is_continued_primed_tyvar(first: u8, after_second_quote: Option<u8>) -> bool {
    let valid_start = first.is_ascii_alphabetic() || first == b'_';
    let valid_cont = matches!(
        after_second_quote,
        Some(b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'\'')
    );
    valid_start && valid_cont
}

/// Lexes `'...'` character literals, `'a` type variables, or standalone `'` starting at `quote_idx`.
///
/// # Arguments
/// * `source` - Full preprocessed UTF-8 source text.
/// * `quote_idx` - Byte index of opening `'`.
/// * `source_map` - [`SourceMap`] for error reporting.
///
/// # Returns
/// Pair `(Token, next_byte_idx)`.
///
/// # Errors
/// Returns [`olang_error::OlangError::Lexical`] on malformed character escapes or multi-byte character literals.
pub(super) fn lex_single_quote(
    source: &str,
    quote_idx: usize,
    source_map: &SourceMap,
) -> OlangResult<(Token, usize)> {
    let bytes = source.as_bytes();
    let next1 = quote_idx.saturating_add(1);

    if bytes.get(next1) == Some(&b'\\') {
        let (decoded, after_esc) =
            decode_byte_escape(source, quote_idx.saturating_add(2), source_map)?;
        if bytes.get(after_esc) != Some(&b'\'') {
            return Err(lex_err(
                source_map,
                quote_idx,
                "unterminated escaped character literal",
            ));
        }
        let end = after_esc.saturating_add(1);
        return Ok((tok(TokenKind::CharLit(decoded), quote_idx, end), end));
    }

    if let Some(&ch_byte) = bytes.get(next1)
        && ch_byte != b'\''
        && ch_byte != 0x0A
        && bytes.get(quote_idx.saturating_add(2)) == Some(&b'\'')
        && !is_continued_primed_tyvar(ch_byte, bytes.get(quote_idx.saturating_add(3)).copied())
    {
        let end = quote_idx.saturating_add(3);
        return Ok((tok(TokenKind::CharLit(ch_byte), quote_idx, end), end));
    }

    let tail = source.get(next1..).unwrap_or_default();
    let mut chars = tail.chars();
    if let Some(first) = chars.next()
        && (first.is_alphabetic() || first == '_')
    {
        let mut len = first.len_utf8();
        for ch in chars {
            if ch.is_alphanumeric() || ch == '_' || ch == '\'' {
                len = len.saturating_add(ch.len_utf8());
            } else {
                break;
            }
        }
        let end = next1.saturating_add(len);
        let tv_name = source.get(next1..end).unwrap_or_default().to_owned();
        return Ok((tok(TokenKind::TypeVar(tv_name), quote_idx, end), end));
    }

    Ok((tok(TokenKind::Quote, quote_idx, next1), next1))
}

/// Consumes an optional integer width suffix (`l`, `L`, `n`) at `cursor`.
///
/// # Arguments
/// * `bytes` - Source byte slice.
/// * `cursor` - Current byte index after integer digits.
///
/// # Returns
/// Pair `(IntSuffix, next_byte_idx)`.
pub(super) fn parse_int_suffix(bytes: &[u8], cursor: usize) -> (IntSuffix, usize) {
    match bytes.get(cursor) {
        Some(&b'l') => (IntSuffix::Int32, cursor.saturating_add(1)),
        Some(&b'L') => (IntSuffix::Int64, cursor.saturating_add(1)),
        Some(&b'n') => (IntSuffix::NativeInt, cursor.saturating_add(1)),
        _ => (IntSuffix::Int63, cursor),
    }
}

/// Lexes an integer or IEEE-754 floating-point literal (decimal, hex, octal, binary) starting at `start`.
///
/// # Arguments
/// * `source` - Full preprocessed UTF-8 source text.
/// * `start` - Byte index of the leading ASCII digit (`'0'..='9'`).
/// * `source_map` - [`SourceMap`] for error reporting.
///
/// # Returns
/// Pair `(Token, next_byte_idx)`.
///
/// # Errors
/// Returns [`olang_error::OlangError::Lexical`] on missing base digits or truncated float exponents.
pub(super) fn lex_number(
    source: &str,
    start: usize,
    source_map: &SourceMap,
) -> OlangResult<(Token, usize)> {
    let bytes = source.as_bytes();

    if bytes.get(start) == Some(&b'0') {
        match bytes.get(start.saturating_add(1)) {
            Some(b'x' | b'X') => return lex_hex_number(source, start, source_map),
            Some(b'o' | b'O') => {
                return lex_prefixed_int(
                    source,
                    start,
                    |b| matches!(b, b'0'..=b'7'),
                    "octal",
                    source_map,
                );
            }
            Some(b'b' | b'B') => {
                return lex_prefixed_int(
                    source,
                    start,
                    |b| matches!(b, b'0' | b'1'),
                    "binary",
                    source_map,
                );
            }
            _ => {}
        }
    }

    let mut cursor = start;
    while matches!(bytes.get(cursor), Some(b'0'..=b'9' | b'_')) {
        cursor = cursor.saturating_add(1);
    }

    let has_dot =
        bytes.get(cursor) == Some(&b'.') && bytes.get(cursor.saturating_add(1)) != Some(&b'.');
    let has_exp = matches!(bytes.get(cursor), Some(b'e' | b'E'));

    if !has_dot && !has_exp {
        let raw = source.get(start..cursor).unwrap_or_default().to_owned();
        let (suffix, end) = parse_int_suffix(bytes, cursor);
        return Ok((tok(TokenKind::IntLit(raw, suffix), start, end), end));
    }

    if has_dot {
        cursor = cursor.saturating_add(1);
        while matches!(bytes.get(cursor), Some(b'0'..=b'9' | b'_')) {
            cursor = cursor.saturating_add(1);
        }
    }
    if matches!(bytes.get(cursor), Some(b'e' | b'E')) {
        cursor = consume_float_exponent(bytes, start, cursor, source_map)?;
    }
    let raw = source.get(start..cursor).unwrap_or_default().to_owned();
    Ok((tok(TokenKind::FloatLit(raw), start, cursor), cursor))
}

/// Lexes a `0x`/`0X` integer or IEEE-754 hexadecimal float literal (`0x1.fp-3`).
///
/// # Arguments
/// * `source` - Preprocessed UTF-8 source text.
/// * `start` - Byte index of `'0'`.
/// * `source_map` - [`SourceMap`] for error reporting.
///
/// # Returns
/// Pair `(Token, next_byte_idx)`.
///
/// # Errors
/// Returns [`olang_error::OlangError::Lexical`] if no hex digits follow `0x` or `p`/`P` exponent is truncated.
pub(super) fn lex_hex_number(
    source: &str,
    start: usize,
    source_map: &SourceMap,
) -> OlangResult<(Token, usize)> {
    let bytes = source.as_bytes();
    let digits_start = start.saturating_add(2);
    let mut cursor = digits_start;
    let mut saw_hex = false;
    while let Some(&b) = bytes.get(cursor) {
        if b.is_ascii_hexdigit() {
            saw_hex = true;
            cursor = cursor.saturating_add(1);
        } else if b == b'_' {
            cursor = cursor.saturating_add(1);
        } else {
            break;
        }
    }
    let has_dot =
        bytes.get(cursor) == Some(&b'.') && bytes.get(cursor.saturating_add(1)) != Some(&b'.');
    let has_p = matches!(bytes.get(cursor), Some(b'p' | b'P'));

    if !has_dot && !has_p {
        if !saw_hex {
            return Err(lex_err(source_map, start, "expected hex digits after '0x'"));
        }
        let raw = source.get(start..cursor).unwrap_or_default().to_owned();
        let (suffix, end) = parse_int_suffix(bytes, cursor);
        return Ok((tok(TokenKind::IntLit(raw, suffix), start, end), end));
    }

    if has_dot {
        cursor = cursor.saturating_add(1);
        while let Some(&b) = bytes.get(cursor) {
            if b.is_ascii_hexdigit() {
                saw_hex = true;
                cursor = cursor.saturating_add(1);
            } else if b == b'_' {
                cursor = cursor.saturating_add(1);
            } else {
                break;
            }
        }
    }
    if !saw_hex {
        return Err(lex_err(
            source_map,
            start,
            "hexadecimal float literal requires at least one hex significand digit",
        ));
    }
    if matches!(bytes.get(cursor), Some(b'p' | b'P')) {
        cursor = consume_float_exponent(bytes, start, cursor, source_map)?;
    }
    let raw = source.get(start..cursor).unwrap_or_default().to_owned();
    Ok((tok(TokenKind::FloatLit(raw), start, cursor), cursor))
}

/// Consumes an `e`/`E` or `p`/`P` float exponent (`[eEpP][+-]?[0-9][0-9_]*`).
///
/// # Arguments
/// * `bytes` - Source byte buffer.
/// * `lit_start` - Start byte offset of the enclosing literal for diagnostics.
/// * `exp_idx` - Byte index of `e`/`E`/`p`/`P`.
/// * `source_map` - [`SourceMap`] for error reporting.
///
/// # Returns
/// Byte index immediately after the exponent digits.
///
/// # Errors
/// Returns [`olang_error::OlangError::Lexical`] if no decimal digit appears in the exponent.
pub(super) fn consume_float_exponent(
    bytes: &[u8],
    lit_start: usize,
    exp_idx: usize,
    source_map: &SourceMap,
) -> OlangResult<usize> {
    let mut cursor = exp_idx.saturating_add(1);
    if matches!(bytes.get(cursor), Some(b'+' | b'-')) {
        cursor = cursor.saturating_add(1);
    }
    let mut saw_digit = false;
    while let Some(&b) = bytes.get(cursor) {
        if b.is_ascii_digit() {
            saw_digit = true;
            cursor = cursor.saturating_add(1);
        } else if b == b'_' {
            cursor = cursor.saturating_add(1);
        } else {
            break;
        }
    }
    if !saw_digit {
        return Err(lex_err(
            source_map,
            lit_start,
            "floating-point exponent requires at least one decimal digit",
        ));
    }
    Ok(cursor)
}

/// Lexes a `0o`/`0O` octal or `0b`/`0B` binary integer literal.
///
/// # Arguments
/// * `source` - Preprocessed UTF-8 source text.
/// * `start` - Byte index of `'0'`.
/// * `is_digit` - Predicate testing valid base digits.
/// * `base_label` - Human-readable base label (`"octal"` or `"binary"`).
/// * `source_map` - [`SourceMap`] for error reporting.
///
/// # Returns
/// Pair `(Token, next_byte_idx)`.
///
/// # Errors
/// Returns [`olang_error::OlangError::Lexical`] if no valid digit follows the two-byte base prefix.
pub(super) fn lex_prefixed_int(
    source: &str,
    start: usize,
    is_digit: fn(u8) -> bool,
    base_label: &str,
    source_map: &SourceMap,
) -> OlangResult<(Token, usize)> {
    let bytes = source.as_bytes();
    let mut cursor = start.saturating_add(2);
    let mut saw_digit = false;
    while let Some(&b) = bytes.get(cursor) {
        if is_digit(b) {
            saw_digit = true;
            cursor = cursor.saturating_add(1);
        } else if b == b'_' {
            cursor = cursor.saturating_add(1);
        } else {
            break;
        }
    }
    if !saw_digit {
        return Err(lex_err(
            source_map,
            start,
            format!("expected {base_label} digits after base prefix"),
        ));
    }
    let raw = source.get(start..cursor).unwrap_or_default().to_owned();
    let (suffix, end) = parse_int_suffix(bytes, cursor);
    Ok((tok(TokenKind::IntLit(raw, suffix), start, end), end))
}
