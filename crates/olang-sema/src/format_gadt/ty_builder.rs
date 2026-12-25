// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! CamlinternalFormatBasics 6-parameter format6 GADT type and AST node builders.

use super::parser::{
    ParsedConvHeader, PendingFmtElem, PendingIntWidth, PendingSpecialElem, parse_fmt_sequence,
};
use super::{
    FormatFloatConv, FormatFloatFlag, FormatFloatKind, FormatIgnoredNode, FormatIntConv,
    FormatParseCtx, FormatSynthAcc, ScanCounterKind, wrap_tuple_format6_ty,
};
use crate::resolve::arr;
use crate::types::PrimTy;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeId;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_syntax::ast::ParamLabel;
use olang_syntax::source_map::SourceMap;
use olang_types::compiler::TypeLevel;
use olang_types::span::SourceSpan;

/// Maps `(conv_byte, plus_flag, space_flag, hash_flag)` to [`FormatIntConv`].
///
/// # Arguments
/// * `conv` - Integer conversion byte (`d`, `i`, `x`, `X`, `o`, `u`, `b`).
/// * `plus_flag` - Whether `+` was specified.
/// * `space_flag` - Whether `' '` was specified.
/// * `hash_flag` - Whether `#` was specified.
///
/// # Returns
/// Corresponding [`FormatIntConv`].
pub(super) const fn classify_int_conv(
    conv: u8,
    plus_flag: bool,
    space_flag: bool,
    hash_flag: bool,
) -> FormatIntConv {
    match conv {
        b'd' => {
            if plus_flag {
                FormatIntConv::IntPd
            } else if space_flag {
                FormatIntConv::IntSd
            } else {
                FormatIntConv::IntD
            }
        }
        b'i' => {
            if plus_flag {
                FormatIntConv::IntPi
            } else if space_flag {
                FormatIntConv::IntSi
            } else {
                FormatIntConv::IntI
            }
        }
        b'x' => {
            if hash_flag {
                FormatIntConv::IntCx
            } else {
                FormatIntConv::IntX
            }
        }
        b'X' => {
            if hash_flag {
                FormatIntConv::IntUpperCx
            } else {
                FormatIntConv::IntUpperX
            }
        }
        b'o' => {
            if hash_flag {
                FormatIntConv::IntCo
            } else {
                FormatIntConv::IntO
            }
        }
        b'b' => {
            if hash_flag {
                FormatIntConv::IntCb
            } else {
                FormatIntConv::IntB
            }
        }
        _ => FormatIntConv::IntU,
    }
}

/// Emits `%d`, `%i`, `%u`, `%x`, `%X`, `%o` into `ctx`.
///
/// # Arguments
/// * `ctx` - Mutable [`FormatParseCtx`].
/// * `conv` - Conversion byte.
/// * `hdr` - [`ParsedConvHeader`].
///
/// # Errors
/// Returns [`OlangError`] on positional slot errors.
pub(super) fn emit_std_int_conv(
    ctx: &mut FormatParseCtx<'_>,
    conv: u8,
    hdr: ParsedConvHeader,
) -> OlangResult<()> {
    let ic = classify_int_conv(
        conv,
        hdr.mods.has_plus(),
        hdr.mods.has_space(),
        hdr.mods.has_hash(),
    );
    if hdr.ignored {
        ctx.items
            .push(PendingFmtElem::Ignored(FormatIgnoredNode::Int(
                ic,
                hdr.lit_width,
            )));
        return Ok(());
    }
    let ty = ctx.arena.alloc(Ty::Prim(PrimTy::Int));
    ctx.acc
        .push_arg(ctx.arena, hdr.pos, ty, ctx.source_map, ctx.span)?;
    ctx.items.push(PendingFmtElem::Int {
        width: PendingIntWidth::Int,
        pos: hdr.pos,
        conv: ic,
        pad: hdr.padding,
        prec: hdr.precision,
    });
    Ok(())
}

/// Emits `%b`, `%#b`, or `%B` into `ctx`.
///
/// # Arguments
/// * `ctx` - Mutable [`FormatParseCtx`].
/// * `conv` - `b'b'` or `b'B'`.
/// * `hdr` - [`ParsedConvHeader`].
///
/// # Errors
/// Returns [`OlangError`] on positional slot errors.
pub(super) fn emit_bool_or_bin_conv(
    ctx: &mut FormatParseCtx<'_>,
    conv: u8,
    hdr: ParsedConvHeader,
) -> OlangResult<()> {
    if conv == b'b' && hdr.mods.has_hash() {
        return emit_std_int_conv(ctx, b'b', hdr);
    }
    if hdr.ignored {
        ctx.items
            .push(PendingFmtElem::Ignored(FormatIgnoredNode::Bool(
                hdr.lit_width,
            )));
        return Ok(());
    }
    let ty = ctx.arena.alloc(Ty::Prim(PrimTy::Bool));
    ctx.acc
        .push_arg(ctx.arena, hdr.pos, ty, ctx.source_map, ctx.span)?;
    ctx.items
        .push(PendingFmtElem::Special(PendingSpecialElem::Bool {
            pos: hdr.pos,
            pad: hdr.padding,
        }));
    Ok(())
}

/// Emits `%s`, `%S`, `%c`, or `%C` into `ctx`.
///
/// # Arguments
/// * `ctx` - Mutable [`FormatParseCtx`].
/// * `conv` - `s`, `S`, `c`, or `C`.
/// * `hdr` - [`ParsedConvHeader`].
///
/// # Errors
/// Returns [`OlangError`] on positional slot errors.
pub(super) fn emit_text_conv(
    ctx: &mut FormatParseCtx<'_>,
    conv: u8,
    hdr: ParsedConvHeader,
) -> OlangResult<()> {
    let is_char = matches!(conv, b'c' | b'C');
    let is_caml = matches!(conv, b'S' | b'C');
    if hdr.ignored {
        let spec = match (is_char, is_caml) {
            (true, false) => FormatIgnoredNode::Char,
            (true, true) => FormatIgnoredNode::CamlChar,
            (false, false) => FormatIgnoredNode::String(hdr.lit_width),
            (false, true) => FormatIgnoredNode::CamlString(hdr.lit_width),
        };
        ctx.items.push(PendingFmtElem::Ignored(spec));
        return Ok(());
    }
    let prim = if is_char {
        PrimTy::Char
    } else {
        PrimTy::String
    };
    let ty = ctx.arena.alloc(Ty::Prim(prim));
    ctx.acc
        .push_arg(ctx.arena, hdr.pos, ty, ctx.source_map, ctx.span)?;
    let pos = hdr.pos;
    let pad = hdr.padding;
    if is_char {
        ctx.items.push(PendingFmtElem::Char { pos, is_caml });
    } else {
        ctx.items.push(PendingFmtElem::String { pos, pad, is_caml });
    }
    Ok(())
}

/// Emits `%f`, `%F`, `%e`, `%E`, `%g`, `%G`, `%h`, `%H` into `ctx`.
///
/// # Arguments
/// * `ctx` - Mutable [`FormatParseCtx`].
/// * `conv` - Float conversion byte.
/// * `hdr` - [`ParsedConvHeader`].
///
/// # Errors
/// Returns [`OlangError`] on positional slot errors.
pub(super) fn emit_float_conv(
    ctx: &mut FormatParseCtx<'_>,
    conv: u8,
    hdr: ParsedConvHeader,
) -> OlangResult<()> {
    if hdr.ignored {
        ctx.items
            .push(PendingFmtElem::Ignored(FormatIgnoredNode::Float(
                hdr.lit_width,
                hdr.lit_prec,
            )));
        return Ok(());
    }
    let flag = if hdr.mods.has_plus() {
        FormatFloatFlag::Plus
    } else if hdr.mods.has_space() {
        FormatFloatFlag::Space
    } else {
        FormatFloatFlag::Plain
    };
    let kind = match conv {
        b'e' => FormatFloatKind::FloatE,
        b'E' => FormatFloatKind::FloatUpperE,
        b'g' => FormatFloatKind::FloatG,
        b'G' => FormatFloatKind::FloatUpperG,
        b'F' => FormatFloatKind::FloatUpperF,
        b'h' => FormatFloatKind::FloatH,
        b'H' => FormatFloatKind::FloatUpperH,
        _ => FormatFloatKind::FloatF,
    };
    let ty = ctx.arena.alloc(Ty::Prim(PrimTy::Float));
    ctx.acc
        .push_arg(ctx.arena, hdr.pos, ty, ctx.source_map, ctx.span)?;
    let fconv = FormatFloatConv { flag, kind };
    ctx.items
        .push(PendingFmtElem::Special(PendingSpecialElem::Float {
            pos: hdr.pos,
            conv: fconv,
            pad: hdr.padding,
            prec: hdr.precision,
        }));
    Ok(())
}

/// Emits `%ld`/`%nd`/`%Ld` boxed integer conversions OR `Scanf` `%l`/`%n`/`%N`/`%L` counters.
///
/// # Arguments
/// * `ctx` - Mutable [`FormatParseCtx`].
/// * `bytes` - Format string bytes.
/// * `idx` - Byte offset of `l`, `L`, `n`, or `N`.
/// * `conv` - Modifier byte.
/// * `hdr` - [`ParsedConvHeader`].
///
/// # Returns
/// Next byte cursor.
///
/// # Errors
/// Returns [`OlangError::FormatStringInvalid`] on invalid `%l<alpha>` conversions.
pub(super) fn emit_boxed_int_or_counter(
    ctx: &mut FormatParseCtx<'_>,
    bytes: &[u8],
    idx: usize,
    conv: u8,
    hdr: ParsedConvHeader,
) -> OlangResult<usize> {
    if conv == b'N' {
        emit_scan_counter(ctx, ScanCounterKind::TokenCounter, hdr)?;
        return Ok(idx.saturating_add(1));
    }
    if let Some(sub) = bytes.get(idx.saturating_add(1)).copied() {
        if matches!(sub, b'd' | b'i' | b'u' | b'x' | b'X' | b'o' | b'b') {
            emit_boxed_int_conv(ctx, conv, sub, hdr)?;
            return Ok(idx.saturating_add(2));
        }
        if sub.is_ascii_alphabetic() {
            return Err(fmt_err(
                ctx.source_map,
                ctx.span,
                format!(
                    "invalid integer conversion '%{}{}'",
                    char::from(conv),
                    char::from(sub)
                ),
            ));
        }
    }
    let counter = match conv {
        b'l' => ScanCounterKind::LineCounter,
        b'n' => ScanCounterKind::CharCounter,
        _ => ScanCounterKind::TokenCounter,
    };
    emit_scan_counter(ctx, counter, hdr)?;
    Ok(idx.saturating_add(1))
}

/// Emits a `Scanf` `%l` / `%n` / `%N` / `%L` counter node (`int` receiver argument).
///
/// # Arguments
/// * `ctx` - Mutable [`FormatParseCtx`].
/// * `counter` - [`ScanCounterKind`].
/// * `hdr` - [`ParsedConvHeader`].
///
/// # Errors
/// Returns [`OlangError`] on positional slot errors.
pub(super) fn emit_scan_counter(
    ctx: &mut FormatParseCtx<'_>,
    counter: ScanCounterKind,
    hdr: ParsedConvHeader,
) -> OlangResult<()> {
    if hdr.ignored {
        ctx.items
            .push(PendingFmtElem::Ignored(FormatIgnoredNode::ScanGetCounter(
                counter,
            )));
        return Ok(());
    }
    let ty = ctx.arena.alloc(Ty::Prim(PrimTy::Int));
    ctx.acc
        .push_arg(ctx.arena, hdr.pos, ty, ctx.source_map, ctx.span)?;
    ctx.items
        .push(PendingFmtElem::Special(PendingSpecialElem::ScanCounter {
            pos: hdr.pos,
            counter,
        }));
    Ok(())
}

/// Emits `%l<sub_conv>`, `%n<sub_conv>`, or `%L<sub_conv>` boxed-int GADT nodes.
///
/// # Arguments
/// * `ctx` - Mutable [`FormatParseCtx`].
/// * `width_ch` - `l`, `n`, or `L`.
/// * `sub_conv` - Integer base byte (`d`, `i`, `u`, `x`, `X`, `o`, `b`).
/// * `hdr` - [`ParsedConvHeader`].
///
/// # Errors
/// Returns [`OlangError`] on positional slot errors.
pub(super) fn emit_boxed_int_conv(
    ctx: &mut FormatParseCtx<'_>,
    width_ch: u8,
    sub_conv: u8,
    hdr: ParsedConvHeader,
) -> OlangResult<()> {
    let ic = classify_int_conv(
        sub_conv,
        hdr.mods.has_plus(),
        hdr.mods.has_space(),
        hdr.mods.has_hash(),
    );
    if hdr.ignored {
        let spec = match width_ch {
            b'l' => FormatIgnoredNode::Int32(ic, hdr.lit_width),
            b'L' => FormatIgnoredNode::Int64(ic, hdr.lit_width),
            _ => FormatIgnoredNode::Nativeint(ic, hdr.lit_width),
        };
        ctx.items.push(PendingFmtElem::Ignored(spec));
        return Ok(());
    }
    let (prim, width) = match width_ch {
        b'l' => (PrimTy::Int32, PendingIntWidth::Int32),
        b'L' => (PrimTy::Int64, PendingIntWidth::Int64),
        _ => (PrimTy::Nativeint, PendingIntWidth::Nativeint),
    };
    let ty = ctx.arena.alloc(Ty::Prim(prim));
    ctx.acc
        .push_arg(ctx.arena, hdr.pos, ty, ctx.source_map, ctx.span)?;
    ctx.items.push(PendingFmtElem::Int {
        width,
        pos: hdr.pos,
        conv: ic,
        pad: hdr.padding,
        prec: hdr.precision,
    });
    Ok(())
}

/// Parses `%[...]` `Scanf` character sets into a 32-byte 256-bit bitmap and emits `ScanCharSet`.
///
/// # Arguments
/// * `ctx` - Mutable [`FormatParseCtx`].
/// * `bytes` - Format string bytes.
/// * `start` - Byte offset right after `%[`.
/// * `hdr` - [`ParsedConvHeader`].
///
/// # Returns
/// Next byte cursor after `]`.
///
/// # Errors
/// Returns [`OlangError::FormatStringInvalid`] if `[` is unclosed.
pub(super) fn emit_scan_charset(
    ctx: &mut FormatParseCtx<'_>,
    bytes: &[u8],
    start: usize,
    hdr: ParsedConvHeader,
) -> OlangResult<usize> {
    let (bitmap, after_close) = parse_charset_bitmap(bytes, start, (ctx.source_map, ctx.span))?;
    if hdr.ignored {
        ctx.items
            .push(PendingFmtElem::Ignored(FormatIgnoredNode::ScanCharSet {
                width: hdr.lit_width,
                char_set: bitmap,
            }));
        return Ok(after_close);
    }
    let ty = ctx.arena.alloc(Ty::Prim(PrimTy::String));
    ctx.acc
        .push_arg(ctx.arena, hdr.pos, ty, ctx.source_map, ctx.span)?;
    ctx.items
        .push(PendingFmtElem::Special(PendingSpecialElem::ScanCharSet {
            pos: hdr.pos,
            width: hdr.lit_width,
            char_set: bitmap,
        }));
    Ok(after_close)
}

/// Builds a 256-bit `[u8; 32]` character-class bitmap from `%[...]`.
///
/// # Arguments
/// * `bytes` - Format string bytes.
/// * `start` - Byte offset right after `%[`.
/// * `loc` - `(source_map, span)`.
///
/// # Returns
/// Pair `(bitmap_32_bytes, next_idx)`.
///
/// # Errors
/// Returns [`OlangError::FormatStringInvalid`] if `]` is missing.
pub(super) fn parse_charset_bitmap(
    bytes: &[u8],
    start: usize,
    loc: (&SourceMap, SourceSpan),
) -> OlangResult<([u8; 32], usize)> {
    let mut i = start;
    let negate = if bytes.get(i) == Some(&b'^') {
        i = i.saturating_add(1);
        true
    } else {
        false
    };
    let mut set = [0_u8; 32];
    let set_bit = |bits: &mut [u8; 32], c: u8| {
        let byte_idx = usize::from(c >> 3);
        let mask = 1_u8 << (c & 7);
        for (idx, slot) in bits.iter_mut().enumerate() {
            if idx == byte_idx {
                *slot |= mask;
            }
        }
    };
    if let Some(&first_special) = bytes.get(i).filter(|&&b| b == b']' || b == b'-') {
        set_bit(&mut set, first_special);
        i = i.saturating_add(1);
    }
    let mut prev: Option<u8> = None;
    while let Some(&ch) = bytes.get(i) {
        if ch == b']' {
            if negate {
                for slot in &mut set {
                    *slot = !*slot;
                }
            }
            return Ok((set, i.saturating_add(1)));
        }
        if ch == b'-'
            && let (Some(lo), Some(&hi)) = (prev, bytes.get(i.saturating_add(1)))
            && hi != b']'
        {
            for c in lo..=hi {
                set_bit(&mut set, c);
            }
            prev = None;
            i = i.saturating_add(2);
            continue;
        }
        set_bit(&mut set, ch);
        prev = Some(ch);
        i = i.saturating_add(1);
    }
    Err(fmt_err(
        loc.0,
        loc.1,
        "unclosed '%[...]' character set in format string",
    ))
}

/// Emits `%(...%)` dynamic format substitution (`FormatSubst`).
///
/// # Arguments
/// * `ctx` - Mutable [`FormatParseCtx`].
/// * `bytes` - Format string bytes.
/// * `start` - Byte offset right after `%(`.
/// * `hdr` - [`ParsedConvHeader`].
///
/// # Returns
/// Next byte cursor after `%)`.
///
/// # Errors
/// Returns [`OlangError`] if `%(...%)` is unclosed or contains invalid specifiers.
pub(super) fn emit_meta_format_subst(
    ctx: &mut FormatParseCtx<'_>,
    bytes: &[u8],
    start: usize,
    hdr: ParsedConvHeader,
) -> OlangResult<usize> {
    let loc = (ctx.source_map, ctx.span);
    let (close_pct, after_close) =
        find_delimited_format_close(bytes, start, (b'(', b')'), loc, "%(...%)")?;
    let sub_slice = bytes.get(start..close_pct).unwrap_or(&[]);
    let mut sub_acc = FormatSynthAcc::new();
    let (_, sub_rel) = parse_fmt_sequence(
        ctx.arena,
        ctx.level,
        sub_slice,
        ctx.bc_tys,
        loc,
        &mut sub_acc,
    )?;
    let sub_args = sub_acc.finalize_args(loc.0, loc.1)?;

    let (b_ty, c_ty) = ctx.bc_tys;
    let meta_fmt_ty = build_sub_format6_arg_ty(
        ctx.arena,
        ctx.level,
        (b_ty, c_ty),
        &sub_args,
        &sub_acc.reader_args,
    );
    ctx.acc
        .push_arg(ctx.arena, hdr.pos, meta_fmt_ty, loc.0, loc.1)?;
    if hdr.ignored {
        ctx.items
            .push(PendingFmtElem::Ignored(FormatIgnoredNode::FormatSubst(
                hdr.lit_width,
                Box::new(sub_rel),
            )));
    } else {
        for rdr in sub_acc.reader_args {
            ctx.acc.reader_args.push(rdr);
        }
        for arg in sub_args {
            ctx.acc.push_arg(ctx.arena, None, arg, loc.0, loc.1)?;
        }
        ctx.items
            .push(PendingFmtElem::Special(PendingSpecialElem::FormatSubst {
                pos: hdr.pos,
                pad: hdr.lit_width,
                fmtty: Box::new(sub_rel),
            }));
    }
    Ok(after_close)
}

/// Emits `%{...%}` format-type printing specification (`FormatArg`).
///
/// # Arguments
/// * `ctx` - Mutable [`FormatParseCtx`].
/// * `bytes` - Format string bytes.
/// * `start` - Byte offset right after `%{`.
/// * `hdr` - [`ParsedConvHeader`].
///
/// # Returns
/// Next byte cursor after `%}`.
///
/// # Errors
/// Returns [`OlangError`] if `%{...%}` is unclosed or contains invalid specifiers.
pub(super) fn emit_format_arg_spec(
    ctx: &mut FormatParseCtx<'_>,
    bytes: &[u8],
    start: usize,
    hdr: ParsedConvHeader,
) -> OlangResult<usize> {
    let loc = (ctx.source_map, ctx.span);
    let (close_pct, after_close) =
        find_delimited_format_close(bytes, start, (b'{', b'}'), loc, "%{...%}")?;
    let sub_slice = bytes.get(start..close_pct).unwrap_or(&[]);
    let (_, fresh_b) = ctx.arena.fresh_var(ctx.level);
    let (_, fresh_c) = ctx.arena.fresh_var(ctx.level);
    let mut sub_acc = FormatSynthAcc::new();
    let (_, sub_rel) = parse_fmt_sequence(
        ctx.arena,
        ctx.level,
        sub_slice,
        (fresh_b, fresh_c),
        loc,
        &mut sub_acc,
    )?;
    let sub_args = sub_acc.finalize_args(loc.0, loc.1)?;

    if hdr.ignored {
        ctx.items
            .push(PendingFmtElem::Ignored(FormatIgnoredNode::FormatArg(
                hdr.lit_width,
                Box::new(sub_rel),
            )));
    } else {
        let arg_fmt_ty = build_sub_format6_arg_ty(
            ctx.arena,
            ctx.level,
            (fresh_b, fresh_c),
            &sub_args,
            &sub_acc.reader_args,
        );
        ctx.acc
            .push_arg(ctx.arena, hdr.pos, arg_fmt_ty, loc.0, loc.1)?;
        ctx.items
            .push(PendingFmtElem::Special(PendingSpecialElem::FormatArg {
                pos: hdr.pos,
                pad: hdr.lit_width,
                fmtty: Box::new(sub_rel),
            }));
    }
    Ok(after_close)
}

/// Builds a `format6` argument [`TypeId`] for `%(...%)` or `%{...%}` sub-specifications.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `level` - Active [`TypeLevel`].
/// * `bc_tys` - `(b_ty, c_ty)` [`TypeId`]s.
/// * `sub_args` - Sub-format consumer arguments.
/// * `reader_args` - Sub-format `%r` reader arguments.
///
/// # Returns
/// Constructed `format6` [`TypeId`].
pub(super) fn build_sub_format6_arg_ty(
    arena: &mut TypeArena,
    level: TypeLevel,
    bc_tys: (TypeId, TypeId),
    sub_args: &[TypeId],
    reader_args: &[TypeId],
) -> TypeId {
    let (b_ty, c_ty) = bc_tys;
    let (_, sub_e) = arena.fresh_var(level);
    let (_, sub_f) = arena.fresh_var(level);
    let mut sub_d = sub_e;
    for &rdr_ty in reader_args.iter().rev() {
        sub_d = arena.alloc(Ty::Arrow {
            label: ParamLabel::Nolabel,
            domain: rdr_ty,
            codomain: sub_d,
        });
    }
    let mut sub_consumer = sub_f;
    for &dom in sub_args.iter().rev() {
        sub_consumer = arena.alloc(Ty::Arrow {
            label: ParamLabel::Nolabel,
            domain: dom,
            codomain: sub_consumer,
        });
    }
    let nominal_fmt6 = arena.type_decls_iter().find_map(|(st, d)| {
        ((d.display_name == "format6" || d.display_name.ends_with(".format6"))
            && d.manifest.is_none()
            && d.param_vars.len() == 6)
            .then(|| (*st, d.display_name.clone()))
    });
    if let Some((stamp, disp)) = nominal_fmt6 {
        return arena.alloc(Ty::Constr {
            stamp,
            display_name: disp,
            args: vec![sub_consumer, b_ty, c_ty, sub_d, sub_e, sub_f],
        });
    }
    wrap_tuple_format6_ty(arena, sub_consumer, [b_ty, c_ty, sub_d, sub_e, sub_f])
}

/// Emits `%a`, `%t`, or `Scanf` `%r` / `%_r` callback conversions.
///
/// # Arguments
/// * `ctx` - Mutable [`FormatParseCtx`].
/// * `conv` - `a`, `t`, or `r`.
/// * `hdr` - [`ParsedConvHeader`].
///
/// # Errors
/// Returns [`OlangError`] on positional slot errors.
pub(super) fn emit_callback_conv(
    ctx: &mut FormatParseCtx<'_>,
    conv: u8,
    hdr: ParsedConvHeader,
) -> OlangResult<()> {
    let (b_ty, c_ty) = ctx.bc_tys;
    match conv {
        b'a' => {
            if !hdr.ignored {
                let (_, x_ty) = ctx.arena.fresh_var(ctx.level);
                let step = arr(ctx.arena, x_ty, c_ty);
                let printer = arr(ctx.arena, b_ty, step);
                ctx.acc
                    .push_arg(ctx.arena, hdr.pos, printer, ctx.source_map, ctx.span)?;
                ctx.acc
                    .push_arg(ctx.arena, None, x_ty, ctx.source_map, ctx.span)?;
            }
            ctx.items
                .push(PendingFmtElem::Special(PendingSpecialElem::Alpha(hdr.pos)));
        }
        b't' => {
            if !hdr.ignored {
                let cb = arr(ctx.arena, b_ty, c_ty);
                ctx.acc
                    .push_arg(ctx.arena, hdr.pos, cb, ctx.source_map, ctx.span)?;
            }
            ctx.items
                .push(PendingFmtElem::Special(PendingSpecialElem::Theta(hdr.pos)));
        }
        _ => {
            let (_, x_ty) = ctx.arena.fresh_var(ctx.level);
            let rdr_ty = arr(ctx.arena, b_ty, x_ty);
            ctx.acc.reader_args.push(rdr_ty);
            if hdr.ignored {
                ctx.items
                    .push(PendingFmtElem::Special(PendingSpecialElem::IgnoredReader));
            } else {
                ctx.acc
                    .push_arg(ctx.arena, hdr.pos, x_ty, ctx.source_map, ctx.span)?;
                ctx.items
                    .push(PendingFmtElem::Special(PendingSpecialElem::Reader(hdr.pos)));
            }
        }
    }
    Ok(())
}

/// Finds matching `%<close_ch>` closing `%<open_ch> ... %<close_ch>`, respecting nesting.
///
/// # Arguments
/// * `bytes` - Format string bytes.
/// * `start` - Byte offset right after `%<open_ch>`.
/// * `delims` - `(open_ch, close_ch)` delimiter bytes.
/// * `loc` - `(source_map, span)`.
/// * `label` - Delimiter label for diagnostics.
///
/// # Returns
/// Pair `(close_pct_idx, after_close_idx)`.
///
/// # Errors
/// Returns [`OlangError::FormatStringInvalid`] if unclosed.
pub(super) fn find_delimited_format_close(
    bytes: &[u8],
    start: usize,
    delims: (u8, u8),
    loc: (&SourceMap, SourceSpan),
    label: &str,
) -> OlangResult<(usize, usize)> {
    let (open_ch, close_ch) = delims;
    let mut i = start;
    let mut depth: u32 = 1;
    while let Some(&ch) = bytes.get(i) {
        if ch == b'%' {
            let next = bytes.get(i.saturating_add(1)).copied();
            if next == Some(b'%') {
                i = i.saturating_add(2);
                continue;
            }
            if next == Some(open_ch) {
                depth = depth.saturating_add(1);
                i = i.saturating_add(2);
                continue;
            }
            if next == Some(close_ch) {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Ok((i, i.saturating_add(2)));
                }
                i = i.saturating_add(2);
                continue;
            }
        }
        i = i.saturating_add(1);
    }
    Err(fmt_err(
        loc.0,
        loc.1,
        format!("unclosed '{label}' specification in format string"),
    ))
}

/// Builds an [`OlangError::FormatStringInvalid`] at `span`.
///
/// # Arguments
/// * `source_map` - [`SourceMap`] for resolving line/column.
/// * `span` - Format string [`SourceSpan`].
/// * `reason` - Detailed error explanation.
///
/// # Returns
/// [`OlangError::FormatStringInvalid`].
pub(super) fn fmt_err(
    source_map: &SourceMap,
    span: SourceSpan,
    reason: impl Into<String>,
) -> OlangError {
    let loc = source_map.resolve_offset(span.start());
    OlangError::FormatStringInvalid {
        file: loc.file,
        line: loc.line.get(),
        column: loc.column.get(),
        reason: reason.into(),
    }
}
