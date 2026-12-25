// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room `odoc` `(** ... *)` block, inline, `@tag`, cross-reference, and code-block parser.

use olang_syntax::lexer::Comment;

/// `@inline` directive state on an `include` or declaration doc comment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OdocInlineMode {
    /// Standard rendering without `@inline`.
    #[default]
    Standard,
    /// `@inline` tag was specified on the comment.
    Inline,
}

/// List numbering style for `{ul ...}` and `{ol ...}` `odoc` blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OdocListKind {
    /// Unordered bulleted list (`{ul {- ...}}`).
    Unordered,
    /// Ordered numbered list (`{ol {- ...}}`).
    Ordered,
}

/// Reference target kind in an `@see` ocamldoc tag.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OdocSeeTarget {
    /// `@see <https://...>` angle-bracketed URL reference.
    Url(String),
    /// `@see 'filename'` single-quoted file reference.
    File(String),
    /// `@see "Document Title"` double-quoted document reference.
    Document(String),
}

/// Recursive inline `odoc` markup element.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OdocInline {
    /// Plain prose text.
    Text(String),
    /// Balanced `[nested.[0] code]` inline code span.
    Code(String),
    /// `{b bold}` inline span.
    Bold(Vec<Self>),
    /// `{i italic}` inline span.
    Italic(Vec<Self>),
    /// `{e emphasis}` inline span.
    Emphasis(Vec<Self>),
    /// `{{:https://...}label}` external hyperlink.
    ExternalLink {
        /// Target URL string.
        url: String,
        /// Recursive inline link label.
        label: Vec<Self>,
    },
    /// `{!Mod.Sub.sym}`, `{!val:Mod.sym}`, or `{{!Mod.sym}label}` semantic cross-reference.
    Xref {
        /// Raw reference text inside `{!...}`.
        raw: String,
        /// Optional custom inline label from `{{!target}label}`.
        label: Option<Vec<Self>>,
    },
}

/// Recursive block-level `odoc` markup node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OdocBlock {
    /// `{0 Title}` .. `{5 Title}` (or `{1:custom_id Title}`) section heading.
    Heading {
        /// Heading level (`0..=5`).
        level: u8,
        /// Deterministic HTML/Markdown `#anchor` identifier.
        anchor: String,
        /// Parsed inline heading title.
        title: Vec<OdocInline>,
    },
    /// `{[ code ]}` or `{@ocaml[ code ]}` fenced code block.
    CodeBlock {
        /// Language tag (defaults to `"ocaml"`).
        lang: String,
        /// Preserved raw code body.
        code: String,
    },
    /// `{v verbatim v}` preformatted text block.
    Verbatim(String),
    /// `{ul {- ...}}` or `{ol {- ...}}` nested list.
    List {
        /// Bullet vs numbered list style.
        kind: OdocListKind,
        /// Ordered list items, each containing nested [`OdocBlock`]s.
        items: Vec<Vec<Self>>,
    },
    /// `{!modules: ModA ModB}` module index table.
    ModulesIndex(Vec<String>),
    /// Prose paragraph of inline markup nodes.
    Paragraph(Vec<OdocInline>),
}

/// Structured `odoc` / `ocamldoc` comment parsed from `(** ... *)` or `.mld` prose.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParsedOcamlDoc {
    /// Raw descriptive prose text before `@` tags (trimmed).
    pub summary: String,
    /// Structured recursive `odoc` block AST parsed from `summary`.
    pub blocks: Vec<OdocBlock>,
    /// Multi-line `@param <name> <description>` tags.
    pub params: Vec<(String, String)>,
    /// Multi-line `@return` / `@returns <description>` tag.
    pub returns: Option<String>,
    /// Multi-line `@raise` / `@raises <Exn> <description>` tags.
    pub raises: Vec<(String, String)>,
    /// `@since <version>` tag.
    pub since: Option<String>,
    /// Multi-line `@deprecated <description>` tag.
    pub deprecated: Option<String>,
    /// `@canonical <Mod.Path>` tag.
    pub canonical: Option<String>,
    /// Whether `@inline` was present.
    pub inline_mode: OdocInlineMode,
    /// Ordered `@see <url|'file'|"doc"> <description>` tags.
    pub see: Vec<(OdocSeeTarget, String)>,
}

/// Parses a lexical [`Comment`] if it is a non-empty `(** ... *)` `odoc` comment.
///
/// # Arguments
/// * `comment` - Lexical [`Comment`].
///
/// # Returns
/// `Some(ParsedOcamlDoc)` for `(** ... *)` docstrings, `None` for standard `(* ... *)`, `(*** ... ***)`, or `(**/**)`.
pub(super) fn parse_doc_comment(comment: &Comment) -> Option<ParsedOcamlDoc> {
    let raw = comment.text.trim();
    let body = raw.strip_prefix("(**")?.strip_suffix("*)")?;
    if body.starts_with('*') || body.trim() == "/" {
        return None;
    }
    Some(parse_odoc_text(body))
}

/// Active multi-line `@` tag accumulator during [`parse_odoc_text`].
enum ActiveTag {
    /// `@param <name> <desc>`
    Param(String, String),
    /// `@return <desc>` / `@returns <desc>`
    Return(String),
    /// `@raise <Exn> <desc>` / `@raises <Exn> <desc>`
    Raise(String, String),
    /// `@since <ver>`
    Since(String),
    /// `@deprecated <desc>`
    Deprecated(String),
    /// `@canonical <path>`
    Canonical(String),
    /// `@see <target> <desc>`
    See(OdocSeeTarget, String),
}

/// Parses raw `odoc` / `ocamldoc` body text (without outer `(**` / `*)`) into a [`ParsedOcamlDoc`].
///
/// Supports `{0..5 Title}` headings, `{[ code ]}` and `{@ocaml[ code ]}` fenced code blocks,
/// `{v verbatim v}` preformatted blocks, `{ul ...}` / `{ol ...}` nested lists, `{b ...}` / `{i ...}` /
/// `{e ...}` emphasis, balanced `[nested.[0] code]` spans, `{{:url}label}` external links,
/// `{!modules: ...}` index tables, semantic `{!Mod.Sub.sym}` xrefs, and multi-line `@` tags.
///
/// # Arguments
/// * `raw_body` - Raw inner text of a `(** ... *)` comment or `.mld` file.
///
/// # Returns
/// Structured [`ParsedOcamlDoc`].
#[must_use]
pub fn parse_odoc_text(raw_body: &str) -> ParsedOcamlDoc {
    let mut doc = ParsedOcamlDoc::default();
    let mut prose_lines: Vec<String> = Vec::new();
    let mut active_tag: Option<ActiveTag> = None;
    let mut in_code_or_verb: u8 = 0;

    for raw_line in raw_body.lines() {
        let line_clean = if in_code_or_verb == 0 {
            strip_comment_margin(raw_line)
        } else {
            raw_line
        };
        update_raw_fence_state(line_clean, &mut in_code_or_verb);

        if in_code_or_verb == 0 {
            match try_parse_tag_header(line_clean.trim(), &mut doc) {
                TagLineOutcome::NotATag => {}
                TagLineOutcome::StandaloneFlag => {
                    flush_active_tag(active_tag.take(), &mut doc);
                    continue;
                }
                TagLineOutcome::Opened(next_tag) => {
                    flush_active_tag(active_tag.take(), &mut doc);
                    active_tag = Some(next_tag);
                    continue;
                }
            }
        }

        if let Some(tag) = &mut active_tag {
            let trimmed_cont = line_clean.trim();
            if !trimmed_cont.is_empty() {
                append_tag_continuation(tag, trimmed_cont);
            }
        } else {
            prose_lines.push(line_clean.to_owned());
        }
    }
    flush_active_tag(active_tag, &mut doc);

    prose_lines.join("\n").trim().clone_into(&mut doc.summary);
    doc.blocks = parse_odoc_blocks(&doc.summary);
    doc
}

/// Strips optional leading `* ` margin decoration on non-code lines while preserving text content.
///
/// # Arguments
/// * `raw_line` - Raw line from comment body.
///
/// # Returns
/// Margin-cleaned slice.
fn strip_comment_margin(raw_line: &str) -> &str {
    let trimmed_start = raw_line.trim_start();
    if let Some(after_star) = trimmed_start.strip_prefix('*')
        && (after_star.is_empty() || after_star.starts_with(char::is_whitespace))
    {
        return after_star
            .strip_prefix(' ')
            .unwrap_or(after_star)
            .trim_end();
    }
    trimmed_start.trim_end()
}

/// Tracks whether line-by-line `@`-tag scanning is currently inside `{[ ... ]}`, `{@...[ ... ]}`, or `{v ... v}`.
///
/// # Arguments
/// * `line` - Current line text.
/// * `state` - `0` = normal prose, `1` = inside `{[` / `{@...[`, `2` = inside `{v`.
fn update_raw_fence_state(line: &str, state: &mut u8) {
    let mut rest = line;
    while !rest.is_empty() {
        if *state == 0 {
            if let Some(tail) = rest.strip_prefix("{[") {
                *state = 1;
                rest = tail;
                continue;
            }
            if let Some(after_at) = rest.strip_prefix("{@")
                && let Some((_, tail)) = after_at.split_once('[')
            {
                *state = 1;
                rest = tail;
                continue;
            }
            if let Some(tail) = rest.strip_prefix("{v")
                && (tail.is_empty() || tail.starts_with(char::is_whitespace))
            {
                *state = 2;
                rest = tail;
                continue;
            }
        } else if *state == 1 {
            if let Some(tail) = rest.strip_prefix("]}") {
                *state = 0;
                rest = tail;
                continue;
            }
        } else if let Some(tail) = rest.strip_prefix("v}") {
            *state = 0;
            rest = tail;
            continue;
        }
        let step = rest.chars().next().map_or(1, char::len_utf8);
        rest = rest.get(step..).unwrap_or("");
    }
}

/// Outcome of inspecting a line for a leading `odoc` `@` tag header.
enum TagLineOutcome {
    /// Ordinary prose line that does not start a recognized `@` tag.
    NotATag,
    /// Standalone `@inline` flag applied directly to [`ParsedOcamlDoc`].
    StandaloneFlag,
    /// Opened a stateful multi-line [`ActiveTag`].
    Opened(ActiveTag),
}

/// Inspects `trimmed` for an `odoc` `@` tag header and classifies the transition.
///
/// # Arguments
/// * `trimmed` - Trimmed line slice.
/// * `doc` - Mutable [`ParsedOcamlDoc`] (updated immediately on `@inline`).
///
/// # Returns
/// [`TagLineOutcome`] classification for `trimmed`.
fn try_parse_tag_header(trimmed: &str, doc: &mut ParsedOcamlDoc) -> TagLineOutcome {
    if !trimmed.starts_with('@') {
        return TagLineOutcome::NotATag;
    }
    let (tag_kw, rest) = split_first_word(trimmed);
    match tag_kw {
        "@param" => {
            let (pname, pdesc) = split_first_word(rest);
            TagLineOutcome::Opened(ActiveTag::Param(pname.to_owned(), pdesc.to_owned()))
        }
        "@return" | "@returns" => TagLineOutcome::Opened(ActiveTag::Return(rest.to_owned())),
        "@raise" | "@raises" => {
            let (ename, edesc) = split_first_word(rest);
            TagLineOutcome::Opened(ActiveTag::Raise(ename.to_owned(), edesc.to_owned()))
        }
        "@since" => TagLineOutcome::Opened(ActiveTag::Since(rest.to_owned())),
        "@deprecated" => TagLineOutcome::Opened(ActiveTag::Deprecated(rest.to_owned())),
        "@canonical" => TagLineOutcome::Opened(ActiveTag::Canonical(rest.to_owned())),
        "@inline" => {
            doc.inline_mode = OdocInlineMode::Inline;
            TagLineOutcome::StandaloneFlag
        }
        "@see" => {
            let (target, desc) = parse_see_target(rest);
            TagLineOutcome::Opened(ActiveTag::See(target, desc))
        }
        _ => TagLineOutcome::NotATag,
    }
}

/// Parses `@see <url> desc`, `@see 'file' desc`, or `@see "doc" desc`.
///
/// # Arguments
/// * `rest` - Trimmed text following `@see`.
///
/// # Returns
/// Pair `(OdocSeeTarget, description)`.
fn parse_see_target(rest: &str) -> (OdocSeeTarget, String) {
    let trimmed = rest.trim();
    if let Some(after_lt) = trimmed.strip_prefix('<')
        && let Some((url, tail)) = after_lt.split_once('>')
    {
        return (
            OdocSeeTarget::Url(url.trim().to_owned()),
            tail.trim().to_owned(),
        );
    }
    if let Some(after_sq) = trimmed.strip_prefix('\'')
        && let Some((file, tail)) = after_sq.split_once('\'')
    {
        return (
            OdocSeeTarget::File(file.trim().to_owned()),
            tail.trim().to_owned(),
        );
    }
    if let Some(after_dq) = trimmed.strip_prefix('"')
        && let Some((title, tail)) = after_dq.split_once('"')
    {
        return (
            OdocSeeTarget::Document(title.trim().to_owned()),
            tail.trim().to_owned(),
        );
    }
    let (head, tail) = split_first_word(trimmed);
    (OdocSeeTarget::Document(head.to_owned()), tail.to_owned())
}

/// Appends a non-empty continuation line onto an in-progress [`ActiveTag`].
///
/// # Arguments
/// * `tag` - Active multi-line tag accumulator.
/// * `cont` - Trimmed continuation line.
fn append_tag_continuation(tag: &mut ActiveTag, cont: &str) {
    let buf = match tag {
        ActiveTag::Param(_, d)
        | ActiveTag::Return(d)
        | ActiveTag::Raise(_, d)
        | ActiveTag::Since(d)
        | ActiveTag::Deprecated(d)
        | ActiveTag::Canonical(d)
        | ActiveTag::See(_, d) => d,
    };
    if !buf.is_empty() {
        buf.push(' ');
    }
    buf.push_str(cont);
}

/// Commits a completed [`ActiveTag`] into `doc`.
///
/// # Arguments
/// * `tag_opt` - Completed [`ActiveTag`], if any.
/// * `doc` - Destination [`ParsedOcamlDoc`].
fn flush_active_tag(tag_opt: Option<ActiveTag>, doc: &mut ParsedOcamlDoc) {
    let Some(tag) = tag_opt else {
        return;
    };
    match tag {
        ActiveTag::Param(name, desc) => doc.params.push((name, desc)),
        ActiveTag::Return(desc) => doc.returns = Some(desc),
        ActiveTag::Raise(exn, desc) => doc.raises.push((exn, desc)),
        ActiveTag::Since(ver) => doc.since = Some(ver),
        ActiveTag::Deprecated(desc) => doc.deprecated = Some(desc),
        ActiveTag::Canonical(path) => doc.canonical = Some(path),
        ActiveTag::See(target, desc) => doc.see.push((target, desc)),
    }
}

/// Splits `s` into `(first_whitespace_delimited_word, trimmed_remainder)`.
///
/// # Arguments
/// * `s` - Input slice.
///
/// # Returns
/// `(head, tail)`.
fn split_first_word(s: &str) -> (&str, &str) {
    let trimmed = s.trim();
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let head = parts.next().unwrap_or("");
    let tail = parts.next().unwrap_or("").trim();
    (head, tail)
}

/// Recursively parses block-level `odoc` prose into [`OdocBlock`] nodes.
///
/// # Arguments
/// * `text` - Margin-cleaned `odoc` prose text.
///
/// # Returns
/// Ordered [`OdocBlock`] vector.
fn parse_odoc_blocks(text: &str) -> Vec<OdocBlock> {
    let mut blocks = Vec::new();
    let mut rest = text.trim();
    while !rest.is_empty() {
        if let Some((blk, tail)) = try_parse_special_block(rest) {
            blocks.push(blk);
            rest = tail.trim_start();
            continue;
        }
        let (para_raw, tail) = take_paragraph_slice(rest);
        blocks.push(OdocBlock::Paragraph(parse_odoc_inlines(para_raw.trim())));
        rest = tail.trim_start();
    }
    blocks
}

/// Attempts to parse a block-level `odoc` construct (`{0..5 ...}`, `{[...]}`, `{@...}`, `{v...v}`, `{ul...}`, `{ol...}`, `{!modules:...}`) at the start of `rest`.
///
/// # Arguments
/// * `rest` - Non-empty trimmed `odoc` slice.
///
/// # Returns
/// `Some((OdocBlock, remaining_tail))` when `rest` begins with a valid special block.
fn try_parse_special_block(rest: &str) -> Option<(OdocBlock, &str)> {
    if let Some(after_open) = rest.strip_prefix("{[")
        && let Some((code, tail)) = after_open.split_once("]}")
    {
        return Some((
            OdocBlock::CodeBlock {
                lang: String::from("ocaml"),
                code: trim_block_newlines(code),
            },
            tail,
        ));
    }
    if let Some(after_at) = rest.strip_prefix("{@")
        && let Some((lang_part, after_br)) = after_at.split_once('[')
        && !lang_part.is_empty()
        && lang_part
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        && let Some((code, tail)) = after_br.split_once("]}")
    {
        return Some((
            OdocBlock::CodeBlock {
                lang: lang_part.to_owned(),
                code: trim_block_newlines(code),
            },
            tail,
        ));
    }
    if let Some(after_v) = rest.strip_prefix("{v")
        && let Some(after_ws) = after_v.strip_prefix(char::is_whitespace)
        && let Some((verb, tail)) = split_verbatim_close(after_ws)
    {
        return Some((OdocBlock::Verbatim(trim_block_newlines(verb)), tail));
    }
    if let Some(after_mods) = rest.strip_prefix("{!modules:")
        && let Some((inner, tail)) = find_balanced_brace_close(after_mods)
    {
        let mods: Vec<String> = inner.split_whitespace().map(str::to_owned).collect();
        return Some((OdocBlock::ModulesIndex(mods), tail));
    }
    if let Some((list_kind, body_start)) = match_list_prefix(rest)
        && let Some((inner, tail)) = find_balanced_brace_close(body_start)
    {
        let items = parse_odoc_list_items(inner);
        return Some((
            OdocBlock::List {
                kind: list_kind,
                items,
            },
            tail,
        ));
    }
    try_parse_heading_block(rest)
}

/// Splits `{v ... v}` verbatim body at the closing `v}` delimiter.
///
/// # Arguments
/// * `after_open_ws` - Slice immediately following `{v` and its opening whitespace character.
///
/// # Returns
/// `Some((verbatim_body, remaining_tail))` when `v}` is found.
fn split_verbatim_close(after_open_ws: &str) -> Option<(&str, &str)> {
    let idx = after_open_ws.find("v}")?;
    let body = after_open_ws.get(..idx).unwrap_or("");
    let tail = after_open_ws.get(idx.saturating_add(2)..).unwrap_or("");
    Some((body, tail))
}

/// Checks if `rest` starts with `{ul` or `{ol` followed by whitespace or `{`.
///
/// # Arguments
/// * `rest` - Candidate `odoc` slice.
///
/// # Returns
/// `Some((OdocListKind, inner_slice))` when matched.
fn match_list_prefix(rest: &str) -> Option<(OdocListKind, &str)> {
    for (prefix, kind) in [
        ("{ul", OdocListKind::Unordered),
        ("{ol", OdocListKind::Ordered),
    ] {
        if let Some(after) = rest.strip_prefix(prefix)
            && after
                .chars()
                .next()
                .is_some_and(|c| c.is_whitespace() || c == '{')
        {
            return Some((kind, after));
        }
    }
    None
}

/// Parses `{- ...}` and `{li ...}` items inside a `{ul ...}` or `{ol ...}` list body.
///
/// # Arguments
/// * `inner` - Inner text of `{ul ...}` or `{ol ...}`.
///
/// # Returns
/// Vector of parsed item [`OdocBlock`] lists.
fn parse_odoc_list_items(inner: &str) -> Vec<Vec<OdocBlock>> {
    let mut items = Vec::new();
    let mut rest = inner.trim();
    while !rest.is_empty() {
        rest = rest.trim_start();
        let item_after = rest.strip_prefix("{-").or_else(|| {
            rest.strip_prefix("{li")
                .filter(|s| s.starts_with(|c: char| c.is_whitespace() || c == '}'))
        });
        if let Some((item_body, tail)) = item_after.and_then(find_balanced_brace_close) {
            items.push(parse_odoc_blocks(item_body.trim()));
            rest = tail;
        } else {
            let step = rest.chars().next().map_or(1, char::len_utf8);
            rest = rest.get(step..).unwrap_or("");
        }
    }
    items
}

/// Attempts to parse `{0 Title}` .. `{5 Title}` or `{1:custom_anchor Title}` at the start of `rest`.
///
/// # Arguments
/// * `rest` - Candidate `odoc` slice.
///
/// # Returns
/// `Some((OdocBlock::Heading, remaining_tail))` when matched.
fn try_parse_heading_block(rest: &str) -> Option<(OdocBlock, &str)> {
    let after_brace = rest.strip_prefix('{')?;
    let mut chars = after_brace.chars();
    let digit_ch = chars.next()?;
    let level: u8 = match digit_ch {
        '0' => 0,
        '1' => 1,
        '2' => 2,
        '3' => 3,
        '4' => 4,
        '5' => 5,
        _ => return None,
    };
    let next_ch = chars.next()?;
    if !next_ch.is_whitespace() && next_ch != ':' {
        return None;
    }
    let after_digit = after_brace.get(digit_ch.len_utf8()..)?;
    let (inner, tail) = find_balanced_brace_close(after_digit)?;
    let (custom_anchor, raw_title) = inner.strip_prefix(':').map_or_else(
        || (None, inner.trim()),
        |after_colon| {
            let (lbl, ttl) = split_first_word(after_colon);
            (Some(lbl.to_owned()), ttl)
        },
    );
    let title = parse_odoc_inlines(raw_title);
    let anchor = custom_anchor
        .filter(|a| !a.is_empty())
        .unwrap_or_else(|| slugify_anchor(&plain_text_of_inlines(&title)));
    Some((
        OdocBlock::Heading {
            level,
            anchor,
            title,
        },
        tail,
    ))
}

/// Consumes prose up to a blank line (`\n\s*\n`) or the start of a block-level `odoc` element.
///
/// # Arguments
/// * `rest` - Non-empty prose slice.
///
/// # Returns
/// `(paragraph_slice, remaining_tail)`.
fn take_paragraph_slice(rest: &str) -> (&str, &str) {
    let mut idx: usize = 0;
    let mut brace_depth: usize = 0;
    while let Some(sub) = rest.get(idx..).filter(|s| !s.is_empty()) {
        if brace_depth == 0 {
            if let Some(after_nl) = sub.strip_prefix('\n') {
                let next_line_trim = after_nl.trim_start_matches([' ', '\t', '\r']);
                if next_line_trim.starts_with('\n') {
                    return (rest.get(..idx).unwrap_or(""), next_line_trim);
                }
                let next_non_ws = after_nl.trim_start();
                if starts_special_block(next_non_ws) {
                    return (rest.get(..idx).unwrap_or(""), next_non_ws);
                }
            } else if idx > 0 && starts_special_block(sub) {
                return (rest.get(..idx).unwrap_or(""), sub);
            }
        }
        let ch = sub.chars().next().unwrap_or(' ');
        if ch == '\\' {
            let esc_step = sub
                .chars()
                .take(2)
                .map(char::len_utf8)
                .sum::<usize>()
                .max(1);
            idx = idx.saturating_add(esc_step);
            continue;
        }
        if let Some(after_open) = sub.strip_prefix('[')
            && let Some(span_len) = inline_bracket_span_len(after_open)
        {
            idx = idx.saturating_add(1_usize.saturating_add(span_len));
            continue;
        }
        match ch {
            '{' => brace_depth = brace_depth.saturating_add(1),
            '}' => brace_depth = brace_depth.saturating_sub(1),
            _ => {}
        }
        idx = idx.saturating_add(ch.len_utf8());
    }
    (rest, "")
}

/// Computes the byte length (including closing `]`) of a balanced inline `[...]` span that does not cross a blank line or block fence.
///
/// # Arguments
/// * `after_open` - Slice immediately following `[`.
///
/// # Returns
/// `Some(byte_len_through_close_bracket)` if closed within the current paragraph, else `None`.
fn inline_bracket_span_len(after_open: &str) -> Option<usize> {
    let mut idx: usize = 0;
    let mut depth: usize = 1;
    while let Some(sub) = after_open.get(idx..).filter(|s| !s.is_empty()) {
        if let Some(after_nl) = sub.strip_prefix('\n')
            && (after_nl
                .trim_start_matches([' ', '\t', '\r'])
                .starts_with('\n')
                || starts_special_block(after_nl.trim_start()))
        {
            return None;
        }
        let ch = sub.chars().next()?;
        if ch == '\\' {
            let esc = sub
                .chars()
                .take(2)
                .map(char::len_utf8)
                .sum::<usize>()
                .max(1);
            idx = idx.saturating_add(esc);
            continue;
        }
        if ch == '[' {
            depth = depth.saturating_add(1);
        } else if ch == ']' {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(idx.saturating_add(1));
            }
        }
        idx = idx.saturating_add(ch.len_utf8());
    }
    None
}

/// Reports whether `s` starts with a block-level `odoc` construct.
///
/// # Arguments
/// * `s` - Candidate slice.
///
/// # Returns
/// `true` if `s` opens a heading, code block, verbatim block, list, or `{!modules:...}` index.
fn starts_special_block(s: &str) -> bool {
    if s.starts_with("{[") || s.starts_with("{@") || s.starts_with("{!modules:") {
        return true;
    }
    if let Some(after_v) = s.strip_prefix("{v")
        && after_v.chars().next().is_some_and(char::is_whitespace)
    {
        return true;
    }
    if match_list_prefix(s).is_some() {
        return true;
    }
    if let Some(after_b) = s.strip_prefix('{') {
        let mut cs = after_b.chars();
        if let (Some('0'..='5'), Some(sep)) = (cs.next(), cs.next())
            && (sep.is_whitespace() || sep == ':')
        {
            return true;
        }
    }
    false
}

/// Finds the matching closing `}` for an already-opened `{`, honoring nested `{...}` and `[...]` code spans.
///
/// # Arguments
/// * `s` - Slice immediately after the opening `{` (or `{tag`).
///
/// # Returns
/// `Some((inside_before_close, remaining_after_close))` when balanced `}` is found.
fn find_balanced_brace_close(s: &str) -> Option<(&str, &str)> {
    let mut idx: usize = 0;
    let mut brace_depth: usize = 1;
    let mut bracket_depth: usize = 0;
    while let Some(sub) = s.get(idx..).filter(|r| !r.is_empty()) {
        let ch = sub.chars().next()?;
        if ch == '\\' {
            let esc = sub
                .chars()
                .take(2)
                .map(char::len_utf8)
                .sum::<usize>()
                .max(1);
            idx = idx.saturating_add(esc);
            continue;
        }
        if ch == '[' {
            bracket_depth = bracket_depth.saturating_add(1);
        } else if ch == ']' {
            bracket_depth = bracket_depth.saturating_sub(1);
        } else if bracket_depth == 0 && ch == '{' {
            brace_depth = brace_depth.saturating_add(1);
        } else if bracket_depth == 0 && ch == '}' {
            brace_depth = brace_depth.saturating_sub(1);
            if brace_depth == 0 {
                return Some((s.get(..idx)?, s.get(idx.saturating_add(1)..)?));
            }
        }
        idx = idx.saturating_add(ch.len_utf8());
    }
    None
}

/// Finds the matching closing `]` for an already-opened `[` inline code span (supporting nested `[a.[0]]`).
///
/// # Arguments
/// * `after_open_bracket` - Slice immediately after `[`.
///
/// # Returns
/// `Some((code_content, remaining_after_close_bracket))` when balanced `]` is found.
fn find_balanced_bracket_close(after_open_bracket: &str) -> Option<(String, &str)> {
    let mut idx: usize = 0;
    let mut depth: usize = 1;
    let mut out = String::new();
    while let Some(sub) = after_open_bracket.get(idx..).filter(|r| !r.is_empty()) {
        let mut cs = sub.chars();
        let ch = cs.next()?;
        if ch == '\\'
            && let Some(escaped) = cs.next()
            && matches!(escaped, '[' | ']' | '{' | '}')
        {
            out.push(escaped);
            idx = idx.saturating_add(1_usize.saturating_add(escaped.len_utf8()));
            continue;
        }
        if ch == '[' {
            depth = depth.saturating_add(1);
            out.push('[');
        } else if ch == ']' {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                let tail = after_open_bracket.get(idx.saturating_add(1)..)?;
                return Some((out, tail));
            }
            out.push(']');
        } else {
            out.push(ch);
        }
        idx = idx.saturating_add(ch.len_utf8());
    }
    None
}

/// Recursively parses inline `odoc` markup (`[code]`, `{b ...}`, `{i ...}`, `{e ...}`, `{{:url}label}`, `{!ref}`, `{{!ref}label}`).
///
/// # Arguments
/// * `text` - Raw inline `odoc` slice.
///
/// # Returns
/// Vector of [`OdocInline`] elements.
#[must_use]
pub fn parse_odoc_inlines(text: &str) -> Vec<OdocInline> {
    let mut nodes: Vec<OdocInline> = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(after_br) = rest.strip_prefix('[')
            && let Some((code, tail)) = find_balanced_bracket_close(after_br)
        {
            nodes.push(OdocInline::Code(code));
            rest = tail;
            continue;
        }
        if let Some((inl, tail)) = try_parse_brace_inline(rest) {
            nodes.push(inl);
            rest = tail;
            continue;
        }
        let ch = rest.chars().next().unwrap_or(' ');
        push_inline_char(&mut nodes, ch);
        rest = rest.get(ch.len_utf8()..).unwrap_or("");
    }
    nodes
}

/// Attempts to parse a `{...}` inline `odoc` element (`{{:url}label}`, `{{!ref}label}`, `{!ref}`, `{b ...}`, `{i ...}`, `{e ...}`).
///
/// # Arguments
/// * `rest` - Slice starting at `{`.
///
/// # Returns
/// `Some((OdocInline, remaining_tail))` when balanced inline markup matches.
fn try_parse_brace_inline(rest: &str) -> Option<(OdocInline, &str)> {
    if let Some(after_ext) = rest.strip_prefix("{{:")
        && let Some((url_raw, after_url)) = find_balanced_brace_close(after_ext)
        && let Some((lbl_raw, tail)) = find_balanced_brace_close(after_url)
    {
        let url = url_raw.trim().to_owned();
        let lbl_trim = lbl_raw.trim();
        let label = if lbl_trim.is_empty() {
            vec![OdocInline::Text(url.clone())]
        } else {
            parse_odoc_inlines(lbl_trim)
        };
        return Some((OdocInline::ExternalLink { url, label }, tail));
    }
    if let Some(after_lxref) = rest.strip_prefix("{{!")
        && let Some((target_raw, after_target)) = find_balanced_brace_close(after_lxref)
        && let Some((lbl_raw, tail)) = find_balanced_brace_close(after_target)
    {
        let lbl_trim = lbl_raw.trim();
        let label = (!lbl_trim.is_empty()).then(|| parse_odoc_inlines(lbl_trim));
        return Some((
            OdocInline::Xref {
                raw: target_raw.trim().to_owned(),
                label,
            },
            tail,
        ));
    }
    if let Some(after_xref) = rest.strip_prefix("{!")
        && !after_xref.starts_with("modules:")
        && let Some((target_raw, tail)) = find_balanced_brace_close(after_xref)
    {
        return Some((
            OdocInline::Xref {
                raw: target_raw.trim().to_owned(),
                label: None,
            },
            tail,
        ));
    }
    let after_b = rest.strip_prefix('{')?;
    let mut cs = after_b.chars();
    let style_ch = cs.next()?;
    let ws_ch = cs.next()?;
    if !ws_ch.is_whitespace() || !matches!(style_ch, 'b' | 'i' | 'e') {
        return None;
    }
    let body_slice = after_b.get(style_ch.len_utf8().saturating_add(ws_ch.len_utf8())..)?;
    let (inner, tail) = find_balanced_brace_close(body_slice)?;
    let parsed_inner = parse_odoc_inlines(inner.trim());
    let node = match style_ch {
        'b' => OdocInline::Bold(parsed_inner),
        'i' => OdocInline::Italic(parsed_inner),
        _ => OdocInline::Emphasis(parsed_inner),
    };
    Some((node, tail))
}

/// Appends `ch` onto the trailing [`OdocInline::Text`] element (or pushes a new `Text` node).
///
/// # Arguments
/// * `nodes` - Inline accumulator.
/// * `ch` - Character to append.
fn push_inline_char(nodes: &mut Vec<OdocInline>, ch: char) {
    if let Some(OdocInline::Text(existing)) = nodes.last_mut() {
        existing.push(ch);
    } else {
        nodes.push(OdocInline::Text(ch.to_string()));
    }
}

/// Strips leading and trailing blank lines (preserving internal indentation) from fenced code/verbatim blocks.
///
/// # Arguments
/// * `raw` - Raw inner block text.
///
/// # Returns
/// Trimmed multi-line block string.
fn trim_block_newlines(raw: &str) -> String {
    let no_lead = raw
        .strip_prefix("\r\n")
        .or_else(|| raw.strip_prefix('\n'))
        .unwrap_or(raw);
    no_lead.trim_end().to_owned()
}

/// Extracts concatenated plain text from a slice of [`OdocInline`] elements.
///
/// # Arguments
/// * `inlines` - Slice of [`OdocInline`] nodes.
///
/// # Returns
/// Plain unformatted text string.
pub(super) fn plain_text_of_inlines(inlines: &[OdocInline]) -> String {
    let mut out = String::new();
    for node in inlines {
        match node {
            OdocInline::Text(s) | OdocInline::Code(s) => out.push_str(s),
            OdocInline::Bold(inner) | OdocInline::Italic(inner) | OdocInline::Emphasis(inner) => {
                out.push_str(&plain_text_of_inlines(inner));
            }
            OdocInline::ExternalLink { label, .. } => {
                out.push_str(&plain_text_of_inlines(label));
            }
            OdocInline::Xref { raw, label } => {
                if let Some(lbl) = label {
                    out.push_str(&plain_text_of_inlines(lbl));
                } else {
                    out.push_str(strip_odoc_kind_prefix(raw));
                }
            }
        }
    }
    out.trim().to_owned()
}

/// Converts a heading title string into a URL-safe lowercase `#anchor` slug.
///
/// # Arguments
/// * `title` - Plain heading title.
///
/// # Returns
/// Lowercase hyphenated anchor string.
fn slugify_anchor(title: &str) -> String {
    let mut slug = String::with_capacity(title.len());
    let mut prev_dash = false;
    for ch in title.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
    }
    let trimmed = slug.trim_end_matches('-');
    if trimmed.is_empty() {
        String::from("section")
    } else {
        trimmed.to_owned()
    }
}

/// Strips optional `odoc` namespace prefixes (`val:`, `type:`, `module:`, `module-type:`, `class:`, `class-type:`, `exception:`, `field:`, `const:`, `section:`).
///
/// # Arguments
/// * `raw` - Raw `{!...}` target string.
///
/// # Returns
/// Unprefixed OCaml path slice.
pub(super) fn strip_odoc_kind_prefix(raw: &str) -> &str {
    let trimmed = raw.trim();
    for prefix in [
        "module-type:",
        "class-type:",
        "exception:",
        "section:",
        "module:",
        "class:",
        "field:",
        "const:",
        "type:",
        "val:",
    ] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            return rest.trim();
        }
    }
    trimmed
}
