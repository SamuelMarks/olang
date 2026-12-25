// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! OCaml 5.5 format-string lexer, @-box/break directives, and %-conversion header parser.

use super::ty_builder::{
    emit_bool_or_bin_conv, emit_boxed_int_or_counter, emit_callback_conv, emit_float_conv,
    emit_format_arg_spec, emit_meta_format_subst, emit_scan_charset, emit_std_int_conv,
    emit_text_conv, fmt_err,
};
use super::{
    FmttyRelNode, FormatBlockType, FormatFloatConv, FormatFmtNode, FormatGadtNode,
    FormatIgnoredNode, FormatIntConv, FormatPadTy, FormatPadding, FormatParseCtx, FormatPrecision,
    FormatSynthAcc, FormattingGen, FormattingLit, ScanCounterKind,
};
use crate::types::PrimTy;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeId;
use olang_error::OlangResult;
use olang_syntax::source_map::SourceMap;
use olang_types::compiler::TypeLevel;
use olang_types::span::SourceSpan;

/// Parses `bytes` into a recursive [`FormatFmtNode`] chain and matching [`FmttyRelNode`] witness.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `level` - Active [`TypeLevel`].
/// * `bytes` - Format string bytes.
/// * `bc_tys` - `(b_ty, c_ty)` [`TypeId`]s.
/// * `loc` - `(source_map, span)`.
/// * `acc` - Mutable [`FormatSynthAcc`].
///
/// # Returns
/// Pair `(FormatFmtNode, FmttyRelNode)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid or unclosed format directives.
pub(super) fn parse_fmt_sequence(
    arena: &mut TypeArena,
    level: TypeLevel,
    bytes: &[u8],
    bc_tys: (TypeId, TypeId),
    loc: (&SourceMap, SourceSpan),
    acc: &mut FormatSynthAcc,
) -> OlangResult<(FormatFmtNode, FmttyRelNode)> {
    let mut ctx = FormatParseCtx {
        arena,
        level,
        bc_tys,
        source_map: loc.0,
        span: loc.1,
        acc,
        items: Vec::new(),
    };
    let mut lit_buf: Vec<u8> = Vec::new();
    let mut i = 0_usize;
    while let Some(&ch) = bytes.get(i) {
        if ch == b'@' {
            flush_literal_chunk(&mut lit_buf, &mut ctx.items);
            i = parse_at_directive(bytes, i, (ctx.source_map, ctx.span), &mut ctx.items)?;
            continue;
        }
        if ch == b'%' {
            flush_literal_chunk(&mut lit_buf, &mut ctx.items);
            i = parse_percent_spec(&mut ctx, bytes, i)?;
            continue;
        }
        lit_buf.push(ch);
        i = i.saturating_add(1);
    }
    flush_literal_chunk(&mut lit_buf, &mut ctx.items);

    let mut fmt_tail = FormatFmtNode::EndOfFormat;
    let mut rel_tail = FmttyRelNode::EndOfFmtty;
    for elem in ctx.items.into_iter().rev() {
        let (nf, nr) = elem.prepend(fmt_tail, rel_tail);
        fmt_tail = nf;
        rel_tail = nr;
    }
    Ok((fmt_tail, rel_tail))
}

/// Integer width selector for first-order format GADT step construction.
#[derive(Clone, Copy, Debug)]
pub(super) enum PendingIntWidth {
    /// Standard unboxed `int`.
    Int,
    /// Boxed `int32` (`%ld`).
    Int32,
    /// Boxed `int64` (`%Ld`).
    Int64,
    /// Boxed `nativeint` (`%nd`).
    Nativeint,
}

/// Specialized value, meta-format, and callback elements paired with non-trivial [`FmttyRelNode`] steps.
pub(super) enum PendingSpecialElem {
    /// `%f`..`%H` float conversion.
    Float {
        /// Optional 1-based positional slot.
        pos: Option<usize>,
        /// Float sign/style specification.
        conv: FormatFloatConv,
        /// Padding specification.
        pad: FormatPadding,
        /// Precision specification.
        prec: FormatPrecision,
    },
    /// `%b` / `%B` boolean conversion.
    Bool {
        /// Optional 1-based positional slot.
        pos: Option<usize>,
        /// Padding specification.
        pad: FormatPadding,
    },
    /// `Scanf` `%l` / `%n` / `%N` / `%L` counter.
    ScanCounter {
        /// Optional 1-based positional slot.
        pos: Option<usize>,
        /// Counter kind.
        counter: ScanCounterKind,
    },
    /// `Scanf` `%[...]` character set.
    ScanCharSet {
        /// Optional 1-based positional slot.
        pos: Option<usize>,
        /// Optional maximum character count.
        width: Option<usize>,
        /// 256-bit ASCII character bitmap.
        char_set: [u8; 32],
    },
    /// `%(...%)` meta-format substitution.
    FormatSubst {
        /// Optional 1-based positional slot.
        pos: Option<usize>,
        /// Optional literal width.
        pad: Option<usize>,
        /// Relational witness of substituted sub-format.
        fmtty: Box<FmttyRelNode>,
    },
    /// `%{...%}` format-type printing conversion.
    FormatArg {
        /// Optional 1-based positional slot.
        pos: Option<usize>,
        /// Optional literal width.
        pad: Option<usize>,
        /// Relational witness of printed format argument.
        fmtty: Box<FmttyRelNode>,
    },
    /// `%a` custom printer conversion.
    Alpha(Option<usize>),
    /// `%t` custom thunk conversion.
    Theta(Option<usize>),
    /// `Scanf` `%r` custom reader conversion.
    Reader(Option<usize>),
    /// `Scanf` `%_r` ignored custom reader conversion.
    IgnoredReader,
}

/// First-order intermediate element collected left-to-right before folding right-to-left into [`FormatFmtNode`].
pub(super) enum PendingFmtElem {
    /// Single literal character.
    CharLit(u8),
    /// Multi-byte literal chunk.
    StrLit(String),
    /// `%!` flush directive.
    Flush,
    /// `@...` formatting literal.
    FormattingLit(FormattingLit),
    /// `@[...` or `@{...` formatting block/tag opener.
    FormattingGen(FormattingGen),
    /// `%_...` ignored conversion parameter.
    Ignored(FormatIgnoredNode),
    /// `%c` or `%C` character conversion.
    Char {
        /// Optional 1-based positional slot.
        pos: Option<usize>,
        /// Whether `%C` OCaml escaping is enabled.
        is_caml: bool,
    },
    /// `%s` or `%S` string conversion.
    String {
        /// Optional 1-based positional slot.
        pos: Option<usize>,
        /// Padding specification.
        pad: FormatPadding,
        /// Whether `%S` OCaml escaping is enabled.
        is_caml: bool,
    },
    /// `%d` / `%ld` / `%Ld` / `%nd` integer conversion.
    Int {
        /// Integer width family.
        width: PendingIntWidth,
        /// Optional 1-based positional slot.
        pos: Option<usize>,
        /// Conversion base/sign specification.
        conv: FormatIntConv,
        /// Padding specification.
        pad: FormatPadding,
        /// Precision specification.
        prec: FormatPrecision,
    },
    /// Float, boolean, `Scanf`, meta-format, or callback conversion.
    Special(PendingSpecialElem),
}

impl PendingFmtElem {
    /// Prepends `self` onto `(fmt_tail, rel_tail)`.
    ///
    /// # Arguments
    /// * `fmt_tail` - Continuation [`FormatFmtNode`].
    /// * `rel_tail` - Continuation [`FmttyRelNode`].
    ///
    /// # Returns
    /// Extended `(FormatFmtNode, FmttyRelNode)` pair.
    pub(super) fn prepend(
        self,
        fmt_tail: FormatFmtNode,
        rel_tail: FmttyRelNode,
    ) -> (FormatFmtNode, FmttyRelNode) {
        let rest = Box::new(fmt_tail);
        match self {
            Self::CharLit(ch) => (FormatFmtNode::CharLiteral { ch, rest }, rel_tail),
            Self::StrLit(lit) => (FormatFmtNode::StringLiteral { lit, rest }, rel_tail),
            Self::Flush => (FormatFmtNode::Flush(rest), rel_tail),
            Self::FormattingLit(lit) => (FormatFmtNode::FormattingLit { lit, rest }, rel_tail),
            Self::FormattingGen(directive) => {
                (FormatFmtNode::FormattingGen { directive, rest }, rel_tail)
            }
            Self::Ignored(spec) => (FormatFmtNode::IgnoredParam { spec, rest }, rel_tail),
            Self::Char { pos, is_caml } => (
                if is_caml {
                    FormatFmtNode::CamlChar { pos, rest }
                } else {
                    FormatFmtNode::Char { pos, rest }
                },
                FmttyRelNode::CharTy(Box::new(rel_tail)),
            ),
            Self::String { pos, pad, is_caml } => (
                if is_caml {
                    FormatFmtNode::CamlString { pos, pad, rest }
                } else {
                    FormatFmtNode::String { pos, pad, rest }
                },
                FmttyRelNode::StringTy(Box::new(rel_tail)),
            ),
            Self::Int {
                width,
                pos,
                conv,
                pad,
                prec,
            } => prepend_int_elem(width, pos, conv, pad, prec, rest, rel_tail),
            Self::Special(elem) => prepend_special_elem(elem, rest, rel_tail),
        }
    }
}

/// Prepends an integer [`PendingFmtElem::Int`] onto `(rest, rel_tail)`.
///
/// # Arguments
/// * `width` - [`PendingIntWidth`].
/// * `pos` - Optional 1-based positional slot.
/// * `conv` - [`FormatIntConv`].
/// * `pad` - [`FormatPadding`].
/// * `prec` - [`FormatPrecision`].
/// * `rest` - Boxed continuation [`FormatFmtNode`].
/// * `rel_tail` - Continuation [`FmttyRelNode`].
///
/// # Returns
/// Extended `(FormatFmtNode, FmttyRelNode)` pair.
pub(super) fn prepend_int_elem(
    width: PendingIntWidth,
    pos: Option<usize>,
    conv: FormatIntConv,
    pad: FormatPadding,
    prec: FormatPrecision,
    rest: Box<FormatFmtNode>,
    rel_tail: FmttyRelNode,
) -> (FormatFmtNode, FmttyRelNode) {
    let rel = Box::new(rel_tail);
    match width {
        PendingIntWidth::Int => (
            FormatFmtNode::Int {
                pos,
                conv,
                pad,
                prec,
                rest,
            },
            FmttyRelNode::IntTy(rel),
        ),
        PendingIntWidth::Int32 => (
            FormatFmtNode::Int32 {
                pos,
                conv,
                pad,
                prec,
                rest,
            },
            FmttyRelNode::Int32Ty(rel),
        ),
        PendingIntWidth::Int64 => (
            FormatFmtNode::Int64 {
                pos,
                conv,
                pad,
                prec,
                rest,
            },
            FmttyRelNode::Int64Ty(rel),
        ),
        PendingIntWidth::Nativeint => (
            FormatFmtNode::Nativeint {
                pos,
                conv,
                pad,
                prec,
                rest,
            },
            FmttyRelNode::NativeintTy(rel),
        ),
    }
}

/// Prepends a [`PendingSpecialElem`] variant onto `(rest, rel_tail)`.
///
/// # Arguments
/// * `elem` - [`PendingSpecialElem`] to prepend.
/// * `rest` - Boxed continuation [`FormatFmtNode`].
/// * `rel_tail` - Continuation [`FmttyRelNode`].
///
/// # Returns
/// Extended `(FormatFmtNode, FmttyRelNode)` pair.
pub(super) fn prepend_special_elem(
    elem: PendingSpecialElem,
    rest: Box<FormatFmtNode>,
    rel_tail: FmttyRelNode,
) -> (FormatFmtNode, FmttyRelNode) {
    let rel = Box::new(rel_tail);
    match elem {
        PendingSpecialElem::Float {
            pos,
            conv,
            pad,
            prec,
        } => (
            FormatFmtNode::Float {
                pos,
                conv,
                pad,
                prec,
                rest,
            },
            FmttyRelNode::FloatTy(rel),
        ),
        PendingSpecialElem::Bool { pos, pad } => (
            FormatFmtNode::Bool { pos, pad, rest },
            FmttyRelNode::BoolTy(rel),
        ),
        PendingSpecialElem::ScanCounter { pos, counter } => (
            FormatFmtNode::ScanGetCounter { pos, counter, rest },
            FmttyRelNode::IntTy(rel),
        ),
        PendingSpecialElem::ScanCharSet {
            pos,
            width,
            char_set,
        } => (
            FormatFmtNode::ScanCharSet {
                pos,
                width,
                char_set,
                rest,
            },
            FmttyRelNode::StringTy(rel),
        ),
        PendingSpecialElem::FormatSubst { pos, pad, fmtty } => {
            let sub_ty = fmtty.clone();
            (
                FormatFmtNode::FormatSubst {
                    pos,
                    pad,
                    fmtty,
                    rest,
                },
                FmttyRelNode::FormatSubstTy { sub_ty, rest: rel },
            )
        }
        PendingSpecialElem::FormatArg { pos, pad, fmtty } => {
            let sub_ty = fmtty.clone();
            (
                FormatFmtNode::FormatArg {
                    pos,
                    pad,
                    fmtty,
                    rest,
                },
                FmttyRelNode::FormatArgTy { sub_ty, rest: rel },
            )
        }
        PendingSpecialElem::Alpha(pos) => (
            FormatFmtNode::Alpha { pos, rest },
            FmttyRelNode::AlphaTy(rel),
        ),
        PendingSpecialElem::Theta(pos) => (
            FormatFmtNode::Theta { pos, rest },
            FmttyRelNode::ThetaTy(rel),
        ),
        PendingSpecialElem::Reader(pos) => (
            FormatFmtNode::Reader { pos, rest },
            FmttyRelNode::ReaderTy(rel),
        ),
        PendingSpecialElem::IgnoredReader => (
            FormatFmtNode::IgnoredParam {
                spec: FormatIgnoredNode::Reader,
                rest,
            },
            FmttyRelNode::IgnoredReaderTy(rel),
        ),
    }
}

/// Flushes accumulated verbatim bytes in `lit_buf` into `CharLit` or `StrLit`.
///
/// # Arguments
/// * `lit_buf` - Scratch byte accumulator.
/// * `items` - Destination [`PendingFmtElem`] vector.
pub(super) fn flush_literal_chunk(lit_buf: &mut Vec<u8>, items: &mut Vec<PendingFmtElem>) {
    if lit_buf.is_empty() {
        return;
    }
    if let [only] = lit_buf.as_slice() {
        items.push(PendingFmtElem::CharLit(*only));
    } else {
        let s = String::from_utf8_lossy(lit_buf).into_owned();
        items.push(PendingFmtElem::StrLit(s));
    }
    lit_buf.clear();
}

/// Parses an Oppen `@` directive starting at `at_idx`.
///
/// # Arguments
/// * `bytes` - Format string bytes.
/// * `at_idx` - Byte offset of `@`.
/// * `loc` - `(source_map, span)`.
/// * `items` - Destination [`PendingFmtElem`] list.
///
/// # Returns
/// Next byte cursor after the `@` directive.
///
/// # Errors
/// Returns [`olang_error::OlangError::FormatStringInvalid`] on malformed `@[<...>`, `@{<...>}`, `@;<...>`, or `@<n>`.
pub(super) fn parse_at_directive(
    bytes: &[u8],
    at_idx: usize,
    loc: (&SourceMap, SourceSpan),
    items: &mut Vec<PendingFmtElem>,
) -> OlangResult<usize> {
    let next_idx = at_idx.saturating_add(1);
    let Some(&next) = bytes.get(next_idx) else {
        items.push(PendingFmtElem::CharLit(b'@'));
        return Ok(next_idx);
    };
    match next {
        b'[' => parse_open_box_directive(bytes, next_idx.saturating_add(1), loc, items),
        b'{' => parse_open_tag_directive(bytes, next_idx.saturating_add(1), loc, items),
        b']' => {
            push_fmt_lit(FormattingLit::CloseBox, items);
            Ok(next_idx.saturating_add(1))
        }
        b'}' => {
            push_fmt_lit(FormattingLit::CloseTag, items);
            Ok(next_idx.saturating_add(1))
        }
        b' ' => {
            push_fmt_lit(
                FormattingLit::Break {
                    text: String::from("@ "),
                    width: 1,
                    offset: 0,
                },
                items,
            );
            Ok(next_idx.saturating_add(1))
        }
        b',' => {
            push_fmt_lit(
                FormattingLit::Break {
                    text: String::from("@,"),
                    width: 0,
                    offset: 0,
                },
                items,
            );
            Ok(next_idx.saturating_add(1))
        }
        b';' => parse_semi_break_directive(bytes, next_idx.saturating_add(1), loc, items),
        b'?' => {
            push_fmt_lit(FormattingLit::FFlush, items);
            Ok(next_idx.saturating_add(1))
        }
        b'\n' => {
            push_fmt_lit(FormattingLit::ForceNewline, items);
            Ok(next_idx.saturating_add(1))
        }
        b'.' => {
            push_fmt_lit(FormattingLit::FlushNewline, items);
            Ok(next_idx.saturating_add(1))
        }
        b'<' => parse_magic_size_directive(bytes, at_idx, next_idx.saturating_add(1), loc, items),
        b'@' => {
            push_fmt_lit(FormattingLit::EscapedAt, items);
            Ok(next_idx.saturating_add(1))
        }
        b'%' => {
            if bytes.get(next_idx.saturating_add(1)) == Some(&b'%') {
                push_fmt_lit(FormattingLit::EscapedPercent, items);
                Ok(next_idx.saturating_add(2))
            } else {
                items.push(PendingFmtElem::CharLit(b'@'));
                Ok(next_idx)
            }
        }
        other => {
            push_fmt_lit(FormattingLit::ScanIndic(char::from(other)), items);
            Ok(next_idx.saturating_add(1))
        }
    }
}

/// Appends a [`FormattingLit`] element to `items`.
///
/// # Arguments
/// * `lit` - [`FormattingLit`] value.
/// * `items` - Destination [`PendingFmtElem`] vector.
pub(super) fn push_fmt_lit(lit: FormattingLit, items: &mut Vec<PendingFmtElem>) {
    items.push(PendingFmtElem::FormattingLit(lit));
}

/// Parses `@[<box indent>` or bare `@[` into [`FormattingGen::OpenBox`].
///
/// # Arguments
/// * `bytes` - Format string bytes.
/// * `start` - Byte index right after `@[`.
/// * `loc` - `(source_map, span)`.
/// * `items` - Destination [`PendingFmtElem`] list.
///
/// # Returns
/// Next byte cursor after `@[` or `@[<...>`.
///
/// # Errors
/// Returns [`olang_error::OlangError::FormatStringInvalid`] if `<` is unclosed.
pub(super) fn parse_open_box_directive(
    bytes: &[u8],
    start: usize,
    loc: (&SourceMap, SourceSpan),
    items: &mut Vec<PendingFmtElem>,
) -> OlangResult<usize> {
    let (header_str, hdr_fmt, block_type, indent, end_idx) = if bytes.get(start) == Some(&b'<') {
        let close = find_angle_close(bytes, start.saturating_add(1), loc, "@[<...>")?;
        let inner = std::str::from_utf8(bytes.get(start.saturating_add(1)..close).unwrap_or(&[]))
            .unwrap_or_default()
            .trim();
        let (bt, ind) = parse_box_header_spec(inner);
        let raw_hdr = format!("<{inner}>");
        let fmt = FormatFmtNode::StringLiteral {
            lit: raw_hdr.clone(),
            rest: Box::new(FormatFmtNode::EndOfFormat),
        };
        (raw_hdr, fmt, bt, ind, close.saturating_add(1))
    } else {
        (
            String::new(),
            FormatFmtNode::EndOfFormat,
            FormatBlockType::PpBox,
            0,
            start,
        )
    };
    let directive = FormattingGen::OpenBox {
        block_type,
        indent,
        header: Box::new(FormatGadtNode {
            fmt: hdr_fmt,
            original_string: header_str,
        }),
    };
    items.push(PendingFmtElem::FormattingGen(directive));
    Ok(end_idx)
}

/// Parses box kind and optional signed indent inside `@[<...>`.
///
/// # Arguments
/// * `spec` - Trimmed content inside `<...>`.
///
/// # Returns
/// Pair `(FormatBlockType, indent)`.
pub(super) fn parse_box_header_spec(spec: &str) -> (FormatBlockType, isize) {
    let mut parts = spec.split_whitespace();
    let kind_tok = parts.next().unwrap_or("");
    let indent_opt = parts.next().and_then(|s| s.parse::<isize>().ok());
    match kind_tok {
        "h" => (FormatBlockType::PpHbox, indent_opt.unwrap_or(0)),
        "v" => (FormatBlockType::PpVbox, indent_opt.unwrap_or(0)),
        "hv" => (FormatBlockType::PpHvbox, indent_opt.unwrap_or(0)),
        "hov" => (FormatBlockType::PpHovbox, indent_opt.unwrap_or(0)),
        "b" => (FormatBlockType::PpBox, indent_opt.unwrap_or(0)),
        "fits" => (FormatBlockType::PpFits, indent_opt.unwrap_or(0)),
        num_or_empty => {
            let ind = num_or_empty.parse::<isize>().unwrap_or(0);
            (FormatBlockType::PpBox, ind)
        }
    }
}

/// Parses `@{<stag>` or bare `@{` into [`FormattingGen::OpenTag`].
///
/// # Arguments
/// * `bytes` - Format string bytes.
/// * `start` - Byte index right after `@{`.
/// * `loc` - `(source_map, span)`.
/// * `items` - Destination [`PendingFmtElem`] list.
///
/// # Returns
/// Next byte cursor after `@{` or `@{<...>`.
///
/// # Errors
/// Returns [`olang_error::OlangError::FormatStringInvalid`] if `<` is unclosed.
pub(super) fn parse_open_tag_directive(
    bytes: &[u8],
    start: usize,
    loc: (&SourceMap, SourceSpan),
    items: &mut Vec<PendingFmtElem>,
) -> OlangResult<usize> {
    let (raw_hdr, hdr_fmt, tag_name, end_idx) = if bytes.get(start) == Some(&b'<') {
        let close = find_angle_close(bytes, start.saturating_add(1), loc, "@{<...>}")?;
        let tag = String::from_utf8_lossy(bytes.get(start.saturating_add(1)..close).unwrap_or(&[]))
            .into_owned();
        let hdr = format!("<{tag}>");
        let fmt = FormatFmtNode::StringLiteral {
            lit: hdr.clone(),
            rest: Box::new(FormatFmtNode::EndOfFormat),
        };
        (hdr, fmt, tag, close.saturating_add(1))
    } else {
        (
            String::new(),
            FormatFmtNode::EndOfFormat,
            String::new(),
            start,
        )
    };
    let directive = FormattingGen::OpenTag {
        tag_name,
        header: Box::new(FormatGadtNode {
            fmt: hdr_fmt,
            original_string: raw_hdr,
        }),
    };
    items.push(PendingFmtElem::FormattingGen(directive));
    Ok(end_idx)
}

/// Parses `@;` or `@;<width offset>` break hints.
///
/// # Arguments
/// * `bytes` - Format string bytes.
/// * `start` - Byte index right after `@;`.
/// * `loc` - `(source_map, span)`.
/// * `items` - Destination [`PendingFmtElem`] list.
///
/// # Returns
/// Next byte cursor.
///
/// # Errors
/// Returns [`olang_error::OlangError::FormatStringInvalid`] on unclosed or non-numeric `@;<width offset>`.
pub(super) fn parse_semi_break_directive(
    bytes: &[u8],
    start: usize,
    loc: (&SourceMap, SourceSpan),
    items: &mut Vec<PendingFmtElem>,
) -> OlangResult<usize> {
    if bytes.get(start) != Some(&b'<') {
        push_fmt_lit(
            FormattingLit::Break {
                text: String::from("@;"),
                width: 1,
                offset: 0,
            },
            items,
        );
        return Ok(start);
    }
    let close = find_angle_close(bytes, start.saturating_add(1), loc, "@;<width offset>")?;
    let inner = std::str::from_utf8(bytes.get(start.saturating_add(1)..close).unwrap_or(&[]))
        .unwrap_or_default();
    let mut nums = inner.split_whitespace();
    let width = nums
        .next()
        .and_then(|s| s.parse::<usize>().ok())
        .ok_or_else(|| fmt_err(loc.0, loc.1, "invalid width in '@;<width offset>'"))?;
    let offset = nums.next().map_or(Ok(0_isize), |s| {
        s.parse::<isize>()
            .map_err(|_| fmt_err(loc.0, loc.1, "invalid offset in '@;<width offset>'"))
    })?;
    push_fmt_lit(
        FormattingLit::Break {
            text: format!("@;<{inner}>"),
            width,
            offset,
        },
        items,
    );
    Ok(close.saturating_add(1))
}

/// Parses `@<n>` magic-size directives into [`FormattingLit::MagicSize`].
///
/// # Arguments
/// * `bytes` - Format string bytes.
/// * `at_idx` - Byte offset of `@`.
/// * `start` - Byte offset right after `@<`.
/// * `loc` - `(source_map, span)`.
/// * `items` - Destination [`PendingFmtElem`] list.
///
/// # Returns
/// Next byte cursor after `>`.
///
/// # Errors
/// Returns [`olang_error::OlangError::FormatStringInvalid`] if unclosed or `n` is not an unsigned integer.
pub(super) fn parse_magic_size_directive(
    bytes: &[u8],
    at_idx: usize,
    start: usize,
    loc: (&SourceMap, SourceSpan),
    items: &mut Vec<PendingFmtElem>,
) -> OlangResult<usize> {
    let close = find_angle_close(bytes, start, loc, "@<n>")?;
    let digits = std::str::from_utf8(bytes.get(start..close).unwrap_or(&[]))
        .unwrap_or_default()
        .trim();
    let size = digits
        .parse::<usize>()
        .map_err(|_| fmt_err(loc.0, loc.1, format!("invalid '@<{digits}>' magic size")))?;
    let text = String::from_utf8_lossy(bytes.get(at_idx..=close).unwrap_or(&[])).into_owned();
    push_fmt_lit(FormattingLit::MagicSize { text, size }, items);
    Ok(close.saturating_add(1))
}

/// Finds the closing `>` starting at `start`.
///
/// # Arguments
/// * `bytes` - Format string bytes.
/// * `start` - Byte index after `<`.
/// * `loc` - `(source_map, span)`.
/// * `ctx_name` - Directive name for diagnostics.
///
/// # Returns
/// Byte index of `>`.
///
/// # Errors
/// Returns [`olang_error::OlangError::FormatStringInvalid`] if `>` is missing.
pub(super) fn find_angle_close(
    bytes: &[u8],
    start: usize,
    loc: (&SourceMap, SourceSpan),
    ctx_name: &str,
) -> OlangResult<usize> {
    let mut i = start;
    while let Some(&b) = bytes.get(i) {
        if b == b'>' {
            return Ok(i);
        }
        i = i.saturating_add(1);
    }
    Err(fmt_err(
        loc.0,
        loc.1,
        format!("unclosed '{ctx_name}' directive in format string"),
    ))
}

/// Bitmask of `+`, `' '`, and `#` format conversion modifiers.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ConvModFlags(pub(super) u8);

impl ConvModFlags {
    /// `+` explicit sign flag bit.
    const PLUS: u8 = 1 << 0;
    /// `' '` space sign flag bit.
    const SPACE: u8 = 1 << 1;
    /// `#` alternate prefix flag bit.
    const HASH: u8 = 1 << 2;

    /// Reports whether `+` was specified.
    ///
    /// # Returns
    /// `true` if `+` is set.
    pub(super) const fn has_plus(self) -> bool {
        (self.0 & Self::PLUS) != 0
    }

    /// Reports whether `' '` was specified.
    ///
    /// # Returns
    /// `true` if `' '` is set.
    pub(super) const fn has_space(self) -> bool {
        (self.0 & Self::SPACE) != 0
    }

    /// Reports whether `#` was specified.
    ///
    /// # Returns
    /// `true` if `#` is set.
    pub(super) const fn has_hash(self) -> bool {
        (self.0 & Self::HASH) != 0
    }
}

/// Parsed flags, optional positional slot, padding, and precision for one `%` specifier.
#[derive(Clone, Copy, Debug)]
pub(super) struct ParsedConvHeader {
    /// Byte index of the conversion character after flags/width/precision.
    pub(super) next_idx: usize,
    /// Optional 1-based `%N$` positional argument slot.
    pub(super) pos: Option<usize>,
    /// Whether `_` ignored conversion flag was set.
    pub(super) ignored: bool,
    /// Packed `+`, `' '`, and `#` modifier flags.
    pub(super) mods: ConvModFlags,
    /// Parsed field-width [`FormatPadding`].
    pub(super) padding: FormatPadding,
    /// Optional literal width (`Some(n)` for `LitPadding(_, n)`).
    pub(super) lit_width: Option<usize>,
    /// Parsed [`FormatPrecision`].
    pub(super) precision: FormatPrecision,
    /// Optional literal precision (`Some(n)` for `LitPrecision(n)`).
    pub(super) lit_prec: Option<usize>,
}

/// Parses optional `%N$`, flags (`-`, `0`, `+`, `' '`, `#`, `_`), width (`*` / `*M$` / digits), and `.precision`.
///
/// # Arguments
/// * `ctx` - Mutable [`FormatParseCtx`].
/// * `bytes` - Format string bytes.
/// * `start` - Byte index right after `%`.
///
/// # Returns
/// Populated [`ParsedConvHeader`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid `%0$` positional slots.
pub(super) fn parse_conv_header(
    ctx: &mut FormatParseCtx<'_>,
    bytes: &[u8],
    start: usize,
) -> OlangResult<ParsedConvHeader> {
    let mut i = start;
    let mut pos: Option<usize> = None;
    if let Some((n, after_dollar)) = try_scan_positional_dollar(bytes, i) {
        pos = Some(n);
        i = after_dollar;
    }
    let mut left_flag = false;
    let mut zero_flag = false;
    let mut mod_bits = 0_u8;
    let mut ignored = false;
    while let Some(&b) = bytes.get(i) {
        match b {
            b'-' => left_flag = true,
            b'0' => zero_flag = true,
            b'+' => mod_bits |= ConvModFlags::PLUS,
            b' ' => mod_bits |= ConvModFlags::SPACE,
            b'#' => mod_bits |= ConvModFlags::HASH,
            b'_' => ignored = true,
            _ => break,
        }
        i = i.saturating_add(1);
    }
    if pos.is_none()
        && let Some((n, after_dollar)) = try_scan_positional_dollar(bytes, i)
    {
        pos = Some(n);
        i = after_dollar;
    }
    let pad_ty = if left_flag {
        FormatPadTy::Left
    } else if zero_flag {
        FormatPadTy::Zeros
    } else {
        FormatPadTy::Right
    };
    let (padding, lit_width, after_w) = parse_width_field(ctx, bytes, i, pad_ty, ignored)?;
    i = after_w;
    let (precision, lit_prec, after_p) = parse_precision_field(ctx, bytes, i, ignored)?;
    Ok(ParsedConvHeader {
        next_idx: after_p,
        pos,
        ignored,
        mods: ConvModFlags(mod_bits),
        padding,
        lit_width,
        precision,
        lit_prec,
    })
}

/// Scans `<digits>$` starting at `idx` if present.
///
/// # Arguments
/// * `bytes` - Format string bytes.
/// * `idx` - Starting byte offset.
///
/// # Returns
/// `Some((parsed_index, next_idx))` if `<digits>$` starts at `idx`.
pub(super) fn try_scan_positional_dollar(bytes: &[u8], idx: usize) -> Option<(usize, usize)> {
    let mut cur = idx;
    while bytes.get(cur).is_some_and(u8::is_ascii_digit) {
        cur = cur.saturating_add(1);
    }
    if cur > idx && bytes.get(cur) == Some(&b'$') {
        let slice = bytes.get(idx..cur)?;
        let num = std::str::from_utf8(slice).ok()?.parse::<usize>().ok()?;
        return Some((num, cur.saturating_add(1)));
    }
    None
}

/// Parses optional `*` (`%*d`, `%*1$d`) or integer literal field width.
///
/// # Arguments
/// * `ctx` - Mutable [`FormatParseCtx`].
/// * `bytes` - Format string bytes.
/// * `i` - Current byte cursor.
/// * `pad_ty` - Active [`FormatPadTy`].
/// * `suppress_arg` - Whether `%_` suppresses width argument consumption.
///
/// # Returns
/// Triple `(FormatPadding, literal_width_opt, next_idx)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid `%*0$` positional width index.
pub(super) fn parse_width_field(
    ctx: &mut FormatParseCtx<'_>,
    bytes: &[u8],
    i: usize,
    pad_ty: FormatPadTy,
    suppress_arg: bool,
) -> OlangResult<(FormatPadding, Option<usize>, usize)> {
    if bytes.get(i) == Some(&b'*') {
        let after_star = i.saturating_add(1);
        let (w_pos, next_i) =
            if let Some((n, after_d)) = try_scan_positional_dollar(bytes, after_star) {
                (Some(n), after_d)
            } else {
                (None, after_star)
            };
        if !suppress_arg {
            let int_ty = ctx.arena.alloc(Ty::Prim(PrimTy::Int));
            ctx.acc
                .push_arg(ctx.arena, w_pos, int_ty, ctx.source_map, ctx.span)?;
        }
        return Ok((FormatPadding::ArgPadding(pad_ty, w_pos), None, next_i));
    }
    let mut cur = i;
    while bytes.get(cur).is_some_and(u8::is_ascii_digit) {
        cur = cur.saturating_add(1);
    }
    if cur > i {
        let w = std::str::from_utf8(bytes.get(i..cur).unwrap_or(&[]))
            .unwrap_or("0")
            .parse::<usize>()
            .unwrap_or(0);
        return Ok((FormatPadding::LitPadding(pad_ty, w), Some(w), cur));
    }
    Ok((FormatPadding::NoPadding, None, i))
}

/// Parses optional `.*` (`%.*f`, `%.*2$f`) or `.N` precision field.
///
/// # Arguments
/// * `ctx` - Mutable [`FormatParseCtx`].
/// * `bytes` - Format string bytes.
/// * `i` - Current byte cursor.
/// * `suppress_arg` - Whether `%_` suppresses precision argument consumption.
///
/// # Returns
/// Triple `(FormatPrecision, literal_prec_opt, next_idx)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid `%.*0$` positional precision index.
pub(super) fn parse_precision_field(
    ctx: &mut FormatParseCtx<'_>,
    bytes: &[u8],
    i: usize,
    suppress_arg: bool,
) -> OlangResult<(FormatPrecision, Option<usize>, usize)> {
    if bytes.get(i) != Some(&b'.') {
        return Ok((FormatPrecision::NoPrecision, None, i));
    }
    let after_dot = i.saturating_add(1);
    if bytes.get(after_dot) == Some(&b'*') {
        let after_star = after_dot.saturating_add(1);
        let (p_pos, next_i) =
            if let Some((n, after_d)) = try_scan_positional_dollar(bytes, after_star) {
                (Some(n), after_d)
            } else {
                (None, after_star)
            };
        if !suppress_arg {
            let int_ty = ctx.arena.alloc(Ty::Prim(PrimTy::Int));
            ctx.acc
                .push_arg(ctx.arena, p_pos, int_ty, ctx.source_map, ctx.span)?;
        }
        return Ok((FormatPrecision::ArgPrecision(p_pos), None, next_i));
    }
    let mut cur = after_dot;
    while bytes.get(cur).is_some_and(u8::is_ascii_digit) {
        cur = cur.saturating_add(1);
    }
    let p = std::str::from_utf8(bytes.get(after_dot..cur).unwrap_or(&[]))
        .unwrap_or("0")
        .parse::<usize>()
        .unwrap_or(0);
    Ok((FormatPrecision::LitPrecision(p), Some(p), cur))
}

/// Parses one `%` conversion specification starting at `pct_idx`.
///
/// # Arguments
/// * `ctx` - Mutable [`FormatParseCtx`].
/// * `bytes` - Format string bytes.
/// * `pct_idx` - Byte offset of `%`.
///
/// # Returns
/// Next byte cursor after the conversion specifier.
///
/// # Errors
/// Returns [`olang_error::OlangError::FormatStringInvalid`] on truncated, unclosed, or invalid conversions.
pub(super) fn parse_percent_spec(
    ctx: &mut FormatParseCtx<'_>,
    bytes: &[u8],
    pct_idx: usize,
) -> OlangResult<usize> {
    let hdr = parse_conv_header(ctx, bytes, pct_idx.saturating_add(1))?;
    let idx = hdr.next_idx;
    let Some(&conv) = bytes.get(idx) else {
        return Err(fmt_err(
            ctx.source_map,
            ctx.span,
            "truncated '%' format specifier at end of format string",
        ));
    };
    match conv {
        b'%' => {
            push_fmt_lit(FormattingLit::EscapedPercent, &mut ctx.items);
            Ok(idx.saturating_add(1))
        }
        b'@' => {
            push_fmt_lit(FormattingLit::EscapedAt, &mut ctx.items);
            Ok(idx.saturating_add(1))
        }
        b'!' => {
            ctx.items.push(PendingFmtElem::Flush);
            Ok(idx.saturating_add(1))
        }
        b',' => Ok(idx.saturating_add(1)),
        b'd' | b'i' | b'u' | b'x' | b'X' | b'o' => {
            emit_std_int_conv(ctx, conv, hdr)?;
            Ok(idx.saturating_add(1))
        }
        b'b' | b'B' => {
            emit_bool_or_bin_conv(ctx, conv, hdr)?;
            Ok(idx.saturating_add(1))
        }
        b's' | b'S' | b'c' | b'C' => {
            emit_text_conv(ctx, conv, hdr)?;
            Ok(idx.saturating_add(1))
        }
        b'f' | b'F' | b'e' | b'E' | b'g' | b'G' | b'h' | b'H' => {
            emit_float_conv(ctx, conv, hdr)?;
            Ok(idx.saturating_add(1))
        }
        b'l' | b'L' | b'n' | b'N' => emit_boxed_int_or_counter(ctx, bytes, idx, conv, hdr),
        b'[' => emit_scan_charset(ctx, bytes, idx.saturating_add(1), hdr),
        b'(' => emit_meta_format_subst(ctx, bytes, idx.saturating_add(1), hdr),
        b'{' => emit_format_arg_spec(ctx, bytes, idx.saturating_add(1), hdr),
        b'a' | b't' | b'r' => {
            emit_callback_conv(ctx, conv, hdr)?;
            Ok(idx.saturating_add(1))
        }
        other => Err(fmt_err(
            ctx.source_map,
            ctx.span,
            format!(
                "invalid format conversion specifier '%{}'",
                char::from(other)
            ),
        )),
    }
}
