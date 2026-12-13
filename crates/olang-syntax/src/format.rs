// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Comment- and `#!` shebang-preserving canonical OCaml 5.5.2 source formatter.
//!
//! Combines lossless lexical [`crate::lexer::Comment`] capture and `#!` shebang extraction with
//! deterministic canonical AST unparsing so `olang-fmt` and `olang-lsp` preserve every
//! user `(* ... *)` and `(** ... *)` comment idempotently.

use std::path::Path;

use olang_error::OlangResult;
use olang_types::span::SourceSpan;

use crate::{
    ast::{ImplementationUnit, InterfaceUnit},
    lexer::{Comment, tokenize_with_comments},
    parser::{parse_implementation_tokens, parse_interface_tokens},
    preprocess::extract_leading_shebang,
    source_map::SourceMap,
    unparse::{unparse_single_sig_item, unparse_single_struct_item},
};

/// Reports whether `path` designates an OCaml `.mli` interface unit.
///
/// # Arguments
/// * `path` - Source file path.
///
/// # Returns
/// `true` if `path` has extension `"mli"`, or `false` otherwise (defaulting to `.ml` implementation).
fn is_interface_path(path: &Path) -> bool {
    path.extension().and_then(|ext| ext.to_str()) == Some("mli")
}

/// Interleaves an optional `#!` shebang, captured [`Comment`]s, and canonically rendered AST items.
///
/// Leading and interior comments before an item's end offset are emitted on preceding lines,
/// same-line trailing comments preceding the next item remain attached to the item line, and
/// trailing end-of-file comments are emitted at the bottom.
///
/// # Arguments
/// * `shebang` - Optional `#!...` interpreter line (without trailing newline).
/// * `rendered_items` - Ordered `(item_span, canonical_item_text)` pairs.
/// * `comments` - Ordered [`Comment`]s captured from the preprocessed buffer.
/// * `source_map` - [`SourceMap`] resolving byte offsets to physical line numbers.
///
/// # Returns
/// Deterministically formatted OCaml source string.
fn interleave_comments_and_items(
    shebang: Option<&str>,
    rendered_items: &[(SourceSpan, String)],
    comments: &[Comment],
    source_map: &SourceMap,
) -> String {
    let mut out = String::new();
    if let Some(sb) = shebang {
        out.push_str(sb);
        out.push('\n');
    }

    let mut comment_idx: usize = 0;
    for (item_idx, (item_span, item_text)) in rendered_items.iter().enumerate() {
        while let Some(comment) = comments.get(comment_idx)
            && comment.span.start().get() < item_span.end().get()
        {
            out.push_str(&comment.text);
            out.push('\n');
            comment_idx = comment_idx.saturating_add(1);
        }

        out.push_str(item_text);

        let item_end_line = source_map.physical_line(item_span.end());
        let next_item_start = rendered_items
            .get(item_idx.saturating_add(1))
            .map_or(usize::MAX, |(next_span, _)| next_span.start().get());

        while let Some(comment) = comments.get(comment_idx)
            && comment.span.start().get() < next_item_start
            && source_map.physical_line(comment.span.start()) == item_end_line
        {
            out.push(' ');
            out.push_str(&comment.text);
            comment_idx = comment_idx.saturating_add(1);
        }
        out.push('\n');
    }

    while let Some(comment) = comments.get(comment_idx) {
        out.push_str(&comment.text);
        out.push('\n');
        comment_idx = comment_idx.saturating_add(1);
    }

    out
}

/// Formats a pre-parsed `.ml` [`ImplementationUnit`] while preserving an optional `#!` shebang and [`Comment`]s.
///
/// # Arguments
/// * `shebang` - Optional `#!...` shebang line.
/// * `unit` - Parsed `.ml` [`ImplementationUnit`].
/// * `comments` - Ordered [`Comment`]s captured from the preprocessed buffer.
/// * `source_map` - [`SourceMap`] for physical line alignment.
///
/// # Returns
/// Canonical comment-preserving OCaml `.ml` text.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] if `unit` contains an invalid arena handle.
pub fn format_implementation_with_comments(
    shebang: Option<&str>,
    unit: &ImplementationUnit,
    comments: &[Comment],
    source_map: &SourceMap,
) -> OlangResult<String> {
    let mut rendered_items = Vec::with_capacity(unit.items.len());
    for &id in &unit.items {
        rendered_items.push(unparse_single_struct_item(&unit.arena, id)?);
    }
    Ok(interleave_comments_and_items(
        shebang,
        &rendered_items,
        comments,
        source_map,
    ))
}

/// Formats a pre-parsed `.mli` [`InterfaceUnit`] while preserving an optional `#!` shebang and [`Comment`]s.
///
/// # Arguments
/// * `shebang` - Optional `#!...` shebang line.
/// * `unit` - Parsed `.mli` [`InterfaceUnit`].
/// * `comments` - Ordered [`Comment`]s captured from the preprocessed buffer.
/// * `source_map` - [`SourceMap`] for physical line alignment.
///
/// # Returns
/// Canonical comment-preserving OCaml `.mli` text.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] if `unit` contains an invalid arena handle.
pub fn format_interface_with_comments(
    shebang: Option<&str>,
    unit: &InterfaceUnit,
    comments: &[Comment],
    source_map: &SourceMap,
) -> OlangResult<String> {
    let mut rendered_items = Vec::with_capacity(unit.items.len());
    for &id in &unit.items {
        rendered_items.push(unparse_single_sig_item(&unit.arena, id)?);
    }
    Ok(interleave_comments_and_items(
        shebang,
        &rendered_items,
        comments,
        source_map,
    ))
}

/// Formats an OCaml 5.5.2 `.ml` or `.mli` source buffer canonically while preserving `#!` shebangs and `(* ... *)` / `(** ... *)` comments.
///
/// Dispatches `.mli` paths through [`crate::parser::parse_interface`] and all other paths through
/// [`crate::parser::parse_implementation`], guaranteeing idempotence:
/// `format_ocaml_source_preserving_comments(p, &formatted)? == formatted`.
///
/// # Arguments
/// * `path` - Source `.ml` or `.mli` file path.
/// * `source` - Raw UTF-8 OCaml source text.
///
/// # Returns
/// Canonically formatted OCaml text with all shebangs and comments preserved.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on preprocessing, lexical, or syntax errors.
pub fn format_ocaml_source_preserving_comments(path: &Path, source: &str) -> OlangResult<String> {
    let shebang = extract_leading_shebang(source);
    let (tokens, comments, source_map) = tokenize_with_comments(path, source)?;
    if is_interface_path(path) {
        let (unit, resolved_sm) = parse_interface_tokens(tokens, source_map)?;
        format_interface_with_comments(shebang, &unit, &comments, &resolved_sm)
    } else {
        let (unit, resolved_sm) = parse_implementation_tokens(tokens, source_map)?;
        format_implementation_with_comments(shebang, &unit, &comments, &resolved_sm)
    }
}
