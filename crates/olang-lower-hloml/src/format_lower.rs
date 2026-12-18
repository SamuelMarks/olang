// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Lowering of `CamlinternalFormatBasics` GADT trees into `hloml` ADT blocks.
//!
//! Materializes nominal `CamlinternalFormatBasics.format6` (`Format (fmt, original_string)`) values
//! matching the exact constructor ordinals of `stdlib/camlinternalFormatBasics.{mli,ml}`.

use olang_mlir::builder::{AttrFlag, FunctionBuilder, HlomlType, MlirType, SsaVal};
use olang_sema::{
    format_gadt::{
        FmttyRelNode, FormatFloatConv, FormatFloatFlag, FormatFloatKind, FormatFmtNode,
        FormatGadtNode, FormatIgnoredNode, FormatIntConv, FormatPadTy, FormatPadding,
        FormatPrecision, FormattingGen, FormattingLit, ScanCounterKind,
    },
    types::{Ty, TypeArena, TypeId},
};

/// Checks whether `ty_opt` resolves (after alias expansion) to a nominal `format6` GADT constructor.
///
/// # Arguments
/// * `arena` - Semantic [`TypeArena`].
/// * `ty_opt` - Optional decorated [`TypeId`] of the string literal expression.
///
/// # Returns
/// `true` when `ty_opt` is a nominal 6-parameter `format6` variant (rather than a raw `string` or legacy tuple).
#[must_use]
pub fn is_nominal_format6_type(arena: &TypeArena, ty_opt: Option<TypeId>) -> bool {
    let Some(mut cur) = ty_opt else {
        return false;
    };
    for _ in 0..8 {
        let Ok(root) = arena.repr(cur) else {
            return false;
        };
        let Ok(Ty::Constr {
            stamp,
            display_name,
            args,
        }) = arena.get(root)
        else {
            return false;
        };
        let is_std_format_name = (args.len() == 6
            && (display_name == "format6" || display_name.ends_with(".format6")))
            || (args.len() == 4
                && (display_name == "format4" || display_name.ends_with(".format4")))
            || (args.len() == 3 && (display_name == "format" || display_name.ends_with(".format")));
        let Some(decl) = arena.get_type_decl(*stamp) else {
            return is_std_format_name;
        };
        if let Some(m) = decl.manifest {
            cur = m;
        } else {
            return is_std_format_name;
        }
    }
    false
}

/// Lowers a compile-time [`FormatGadtNode`] into `Format (fmt_tree, original_string)`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `node` - Synthesized [`FormatGadtNode`] from `olang-sema`.
///
/// # Returns
/// `!hloml.adt` [`SsaVal`] representing `CamlinternalFormatBasics.Format (fmt, str)`.
pub fn lower_format_gadt_node(fb: &mut FunctionBuilder, node: &FormatGadtNode) -> SsaVal {
    let fmt_val = lower_fmt_node(fb, &node.fmt);
    let str_val = fb.hloml().const_string(&node.original_string);
    let tag0 = fb.hloml().const_int(0);
    fb.hloml().construct_adt(tag0, &[fmt_val, str_val])
}

/// Emits a nullary ADT constructor immediate with `const_tag`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `const_tag` - 0-based nullary constructor ordinal.
///
/// # Returns
/// `!hloml.adt` [`SsaVal`].
fn mk_nullary_ctor(fb: &mut FunctionBuilder, const_tag: i64) -> SsaVal {
    let t = fb.hloml().const_int(const_tag);
    fb.hloml().construct_adt(t, &[])
}

/// Emits a non-nullary ADT constructor block with `block_tag` and `fields`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `block_tag` - 0-based structured block constructor ordinal.
/// * `fields` - Payload [`SsaVal`] slice.
///
/// # Returns
/// `!hloml.adt` [`SsaVal`].
fn mk_block_ctor(fb: &mut FunctionBuilder, block_tag: i64, fields: &[SsaVal]) -> SsaVal {
    let t = fb.hloml().const_int(block_tag);
    fb.hloml().construct_adt(t, fields)
}

/// Lowers `Option<usize>` into OCaml `int option` (`None` = nullary `0`, `Some n` = block `0` `[n]`).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `opt` - Optional unsigned integer width/precision.
///
/// # Returns
/// `!hloml.adt` [`SsaVal`].
fn lower_usize_option(fb: &mut FunctionBuilder, opt: Option<usize>) -> SsaVal {
    if let Some(n) = opt {
        let nv = fb.hloml().const_int(i64::try_from(n).unwrap_or(0));
        mk_block_ctor(fb, 0, &[nv])
    } else {
        mk_nullary_ctor(fb, 0)
    }
}

/// Lowers [`FormatPadTy`] (`Left = 0`, `Right = 1`, `Zeros = 2`).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `padty` - [`FormatPadTy`].
///
/// # Returns
/// `!hloml.adt` [`SsaVal`].
fn lower_padty(fb: &mut FunctionBuilder, padty: FormatPadTy) -> SsaVal {
    let tag = match padty {
        FormatPadTy::Left => 0,
        FormatPadTy::Right => 1,
        FormatPadTy::Zeros => 2,
    };
    mk_nullary_ctor(fb, tag)
}

/// Lowers [`FormatPadding`] (`No_padding`, `Lit_padding`, `Arg_padding`).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `pad` - [`FormatPadding`].
///
/// # Returns
/// `!hloml.adt` [`SsaVal`].
fn lower_padding(fb: &mut FunctionBuilder, pad: FormatPadding) -> SsaVal {
    match pad {
        FormatPadding::NoPadding => mk_nullary_ctor(fb, 0),
        FormatPadding::LitPadding(pty, width) => {
            let pv = lower_padty(fb, pty);
            let wv = fb.hloml().const_int(i64::try_from(width).unwrap_or(0));
            mk_block_ctor(fb, 0, &[pv, wv])
        }
        FormatPadding::ArgPadding(pty, _) => {
            let pv = lower_padty(fb, pty);
            mk_block_ctor(fb, 1, &[pv])
        }
    }
}

/// Lowers [`FormatPrecision`] (`No_precision = const 0`, `Lit_precision n = block 0`, `Arg_precision = const 1`).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `prec` - [`FormatPrecision`].
///
/// # Returns
/// `!hloml.adt` [`SsaVal`].
fn lower_precision(fb: &mut FunctionBuilder, prec: FormatPrecision) -> SsaVal {
    match prec {
        FormatPrecision::NoPrecision => mk_nullary_ctor(fb, 0),
        FormatPrecision::LitPrecision(n) => {
            let nv = fb.hloml().const_int(i64::try_from(n).unwrap_or(0));
            mk_block_ctor(fb, 0, &[nv])
        }
        FormatPrecision::ArgPrecision(_) => mk_nullary_ctor(fb, 1),
    }
}

/// Lowers [`FormatIntConv`] (`Int_d = 0` .. `Int_Cb = 14`).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `conv` - [`FormatIntConv`].
///
/// # Returns
/// `!hloml.adt` [`SsaVal`].
fn lower_int_conv(fb: &mut FunctionBuilder, conv: FormatIntConv) -> SsaVal {
    let tag = match conv {
        FormatIntConv::IntD => 0,
        FormatIntConv::IntPd => 1,
        FormatIntConv::IntSd => 2,
        FormatIntConv::IntI => 3,
        FormatIntConv::IntPi => 4,
        FormatIntConv::IntSi => 5,
        FormatIntConv::IntX => 6,
        FormatIntConv::IntCx => 7,
        FormatIntConv::IntUpperX => 8,
        FormatIntConv::IntUpperCx => 9,
        FormatIntConv::IntO => 10,
        FormatIntConv::IntCo => 11,
        FormatIntConv::IntU => 12,
        FormatIntConv::IntB => 13,
        FormatIntConv::IntCb => 14,
    };
    mk_nullary_ctor(fb, tag)
}

/// Lowers [`FormatFloatConv`] into `{ fconv_flag; fconv_kind }`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `conv` - [`FormatFloatConv`].
///
/// # Returns
/// `!hloml.record` [`SsaVal`].
fn lower_float_conv(fb: &mut FunctionBuilder, conv: FormatFloatConv) -> SsaVal {
    let flag_tag = match conv.flag {
        FormatFloatFlag::Plain => 0,
        FormatFloatFlag::Plus => 1,
        FormatFloatFlag::Space => 2,
    };
    let kind_tag = match conv.kind {
        FormatFloatKind::FloatF => 0,
        FormatFloatKind::FloatE => 1,
        FormatFloatKind::FloatUpperE => 2,
        FormatFloatKind::FloatG => 3,
        FormatFloatKind::FloatUpperG => 4,
        FormatFloatKind::FloatUpperF => 5,
        FormatFloatKind::FloatH => 6,
        FormatFloatKind::FloatUpperH => 7,
    };
    let fv = mk_nullary_ctor(fb, flag_tag);
    let kv = mk_nullary_ctor(fb, kind_tag);
    fb.hloml().construct_record(&[fv, kv])
}

/// Lowers [`ScanCounterKind`] (`Line_counter = 0`, `Char_counter = 1`, `Token_counter = 2`).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `cnt` - [`ScanCounterKind`].
///
/// # Returns
/// `!hloml.adt` [`SsaVal`].
fn lower_counter(fb: &mut FunctionBuilder, cnt: ScanCounterKind) -> SsaVal {
    let tag = match cnt {
        ScanCounterKind::LineCounter => 0,
        ScanCounterKind::CharCounter => 1,
        ScanCounterKind::TokenCounter => 2,
    };
    mk_nullary_ctor(fb, tag)
}

/// Materializes an exact 32-byte binary `CamlinternalFormatBasics.char_set` OCaml `string`
/// without lossy UTF-8 substitution on high-bit (`0x80..=0xFF`) bitmap bytes.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `bitmap` - 256-bit (`32`-byte) character set bitmap.
///
/// # Returns
/// `!hloml.string` [`SsaVal`] of byte length `32`.
fn lower_char_set_bitmap(fb: &mut FunctionBuilder, bitmap: &[u8; 32]) -> SsaVal {
    let c32 = fb.hloml().const_int(32);
    let c0 = fb.hloml().const_int(0);
    let zch = fb.hloml().const_char(0);
    let buf = fb.hloml().external_call(
        "caml_create_bytes",
        AttrFlag::Disabled,
        &[c32],
        MlirType::Hloml(HlomlType::Bytes),
    );
    let _ = fb.hloml().external_call(
        "caml_fill_bytes",
        AttrFlag::Disabled,
        &[buf, c0, c32, zch],
        MlirType::Hloml(HlomlType::Unit),
    );
    for (idx, &byte) in (0_i64..).zip(bitmap.iter()) {
        if byte != 0 {
            let iv = fb.hloml().const_int(idx);
            let bv = fb.hloml().const_char(byte);
            let _ = fb.hloml().external_call(
                "caml_bytes_unsafe_set",
                AttrFlag::Disabled,
                &[buf, iv, bv],
                MlirType::Hloml(HlomlType::Unit),
            );
        }
    }
    fb.hloml().external_call(
        "caml_string_of_bytes",
        AttrFlag::Disabled,
        &[buf],
        MlirType::Hloml(HlomlType::String),
    )
}

/// Lowers [`FormattingLit`] (`Close_box` .. `Scan_indic`).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `lit` - [`FormattingLit`].
///
/// # Returns
/// `!hloml.adt` [`SsaVal`].
fn lower_formatting_lit(fb: &mut FunctionBuilder, lit: &FormattingLit) -> SsaVal {
    match lit {
        FormattingLit::CloseBox => mk_nullary_ctor(fb, 0),
        FormattingLit::CloseTag => mk_nullary_ctor(fb, 1),
        FormattingLit::FFlush => mk_nullary_ctor(fb, 2),
        FormattingLit::ForceNewline => mk_nullary_ctor(fb, 3),
        FormattingLit::FlushNewline => mk_nullary_ctor(fb, 4),
        FormattingLit::EscapedAt => mk_nullary_ctor(fb, 5),
        FormattingLit::EscapedPercent => mk_nullary_ctor(fb, 6),
        FormattingLit::Break {
            text,
            width,
            offset,
        } => {
            let sv = fb.hloml().const_string(text);
            let wv = fb.hloml().const_int(i64::try_from(*width).unwrap_or(0));
            let ov = fb.hloml().const_int(i64::try_from(*offset).unwrap_or(0));
            mk_block_ctor(fb, 0, &[sv, wv, ov])
        }
        FormattingLit::MagicSize { text, size } => {
            let sv = fb.hloml().const_string(text);
            let nv = fb.hloml().const_int(i64::try_from(*size).unwrap_or(0));
            mk_block_ctor(fb, 1, &[sv, nv])
        }
        FormattingLit::ScanIndic(ch) => {
            let b = u8::try_from(u32::from(*ch)).unwrap_or(b' ');
            let cv = fb.hloml().const_char(b);
            mk_block_ctor(fb, 2, &[cv])
        }
    }
}

/// Lowers [`FormattingGen`] (`Open_tag = block 0`, `Open_box = block 1`).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `fgen` - [`FormattingGen`].
///
/// # Returns
/// `!hloml.adt` [`SsaVal`].
fn lower_formatting_gen(fb: &mut FunctionBuilder, fgen: &FormattingGen) -> SsaVal {
    match fgen {
        FormattingGen::OpenTag { header, .. } => {
            let hv = lower_format_gadt_node(fb, header);
            mk_block_ctor(fb, 0, &[hv])
        }
        FormattingGen::OpenBox { header, .. } => {
            let hv = lower_format_gadt_node(fb, header);
            mk_block_ctor(fb, 1, &[hv])
        }
    }
}

/// Lowers [`FmttyRelNode`] (`End_of_fmtty = const 0`, `Char_ty..Ignored_reader_ty = block 0..=14`).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `rel` - [`FmttyRelNode`].
///
/// # Returns
/// `!hloml.adt` [`SsaVal`].
fn lower_fmtty_rel(fb: &mut FunctionBuilder, rel: &FmttyRelNode) -> SsaVal {
    match rel {
        FmttyRelNode::EndOfFmtty => mk_nullary_ctor(fb, 0),
        FmttyRelNode::CharTy(r) => {
            let rv = lower_fmtty_rel(fb, r);
            mk_block_ctor(fb, 0, &[rv])
        }
        FmttyRelNode::StringTy(r) => {
            let rv = lower_fmtty_rel(fb, r);
            mk_block_ctor(fb, 1, &[rv])
        }
        FmttyRelNode::IntTy(r) => {
            let rv = lower_fmtty_rel(fb, r);
            mk_block_ctor(fb, 2, &[rv])
        }
        FmttyRelNode::Int32Ty(r) => {
            let rv = lower_fmtty_rel(fb, r);
            mk_block_ctor(fb, 3, &[rv])
        }
        FmttyRelNode::NativeintTy(r) => {
            let rv = lower_fmtty_rel(fb, r);
            mk_block_ctor(fb, 4, &[rv])
        }
        FmttyRelNode::Int64Ty(r) => {
            let rv = lower_fmtty_rel(fb, r);
            mk_block_ctor(fb, 5, &[rv])
        }
        FmttyRelNode::FloatTy(r) => {
            let rv = lower_fmtty_rel(fb, r);
            mk_block_ctor(fb, 6, &[rv])
        }
        FmttyRelNode::BoolTy(r) => {
            let rv = lower_fmtty_rel(fb, r);
            mk_block_ctor(fb, 7, &[rv])
        }
        FmttyRelNode::FormatArgTy { sub_ty, rest } => {
            let sv = lower_fmtty_rel(fb, sub_ty);
            let rv = lower_fmtty_rel(fb, rest);
            mk_block_ctor(fb, 8, &[sv, rv])
        }
        FmttyRelNode::FormatSubstTy { sub_ty, rest } => {
            let sv = lower_fmtty_rel(fb, sub_ty);
            let rv = lower_fmtty_rel(fb, rest);
            mk_block_ctor(fb, 9, &[sv, sv, rv])
        }
        FmttyRelNode::AlphaTy(r) => {
            let rv = lower_fmtty_rel(fb, r);
            mk_block_ctor(fb, 10, &[rv])
        }
        FmttyRelNode::ThetaTy(r) => {
            let rv = lower_fmtty_rel(fb, r);
            mk_block_ctor(fb, 11, &[rv])
        }
        FmttyRelNode::ReaderTy(r) => {
            let rv = lower_fmtty_rel(fb, r);
            mk_block_ctor(fb, 13, &[rv])
        }
        FmttyRelNode::IgnoredReaderTy(r) => {
            let rv = lower_fmtty_rel(fb, r);
            mk_block_ctor(fb, 14, &[rv])
        }
    }
}

/// Lowers [`FormatIgnoredNode`] (`Ignored_char` .. `Ignored_scan_get_counter`).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `ign` - [`FormatIgnoredNode`].
///
/// # Returns
/// `!hloml.adt` [`SsaVal`].
fn lower_ignored_node(fb: &mut FunctionBuilder, ign: &FormatIgnoredNode) -> SsaVal {
    match ign {
        FormatIgnoredNode::Char => mk_nullary_ctor(fb, 0),
        FormatIgnoredNode::CamlChar => mk_nullary_ctor(fb, 1),
        FormatIgnoredNode::Reader => mk_nullary_ctor(fb, 2),
        FormatIgnoredNode::String(p) => {
            let pv = lower_usize_option(fb, *p);
            mk_block_ctor(fb, 0, &[pv])
        }
        FormatIgnoredNode::CamlString(p) => {
            let pv = lower_usize_option(fb, *p);
            mk_block_ctor(fb, 1, &[pv])
        }
        FormatIgnoredNode::Int(c, p) => {
            let cv = lower_int_conv(fb, *c);
            let pv = lower_usize_option(fb, *p);
            mk_block_ctor(fb, 2, &[cv, pv])
        }
        FormatIgnoredNode::Int32(c, p) => {
            let cv = lower_int_conv(fb, *c);
            let pv = lower_usize_option(fb, *p);
            mk_block_ctor(fb, 3, &[cv, pv])
        }
        FormatIgnoredNode::Nativeint(c, p) => {
            let cv = lower_int_conv(fb, *c);
            let pv = lower_usize_option(fb, *p);
            mk_block_ctor(fb, 4, &[cv, pv])
        }
        FormatIgnoredNode::Int64(c, p) => {
            let cv = lower_int_conv(fb, *c);
            let pv = lower_usize_option(fb, *p);
            mk_block_ctor(fb, 5, &[cv, pv])
        }
        FormatIgnoredNode::Float(pad, prec) => {
            let pv = lower_usize_option(fb, *pad);
            let qv = lower_usize_option(fb, *prec);
            mk_block_ctor(fb, 6, &[pv, qv])
        }
        FormatIgnoredNode::Bool(p) => {
            let pv = lower_usize_option(fb, *p);
            mk_block_ctor(fb, 7, &[pv])
        }
        FormatIgnoredNode::FormatArg(p, ty) => {
            let pv = lower_usize_option(fb, *p);
            let tv = lower_fmtty_rel(fb, ty);
            mk_block_ctor(fb, 8, &[pv, tv])
        }
        FormatIgnoredNode::FormatSubst(p, ty) => {
            let pv = lower_usize_option(fb, *p);
            let tv = lower_fmtty_rel(fb, ty);
            mk_block_ctor(fb, 9, &[pv, tv])
        }
        FormatIgnoredNode::ScanCharSet { width, char_set } => {
            let wv = lower_usize_option(fb, *width);
            let csv = lower_char_set_bitmap(fb, char_set);
            mk_block_ctor(fb, 10, &[wv, csv])
        }
        FormatIgnoredNode::ScanGetCounter(cnt) => {
            let cv = lower_counter(fb, *cnt);
            mk_block_ctor(fb, 11, &[cv])
        }
    }
}

/// Lowers a 4-field integer conversion GADT node (`Int = 4`, `Int32 = 5`, `Nativeint = 6`, `Int64 = 7`).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `block_tag` - Constructor ordinal (`4..=7`).
/// * `spec` - Tuple `(conv, pad, prec)` descriptors.
/// * `rest` - Continuation [`FormatFmtNode`].
///
/// # Returns
/// `!hloml.adt` [`SsaVal`].
fn lower_int_fmt_node(
    fb: &mut FunctionBuilder,
    block_tag: i64,
    spec: (FormatIntConv, FormatPadding, FormatPrecision),
    rest: &FormatFmtNode,
) -> SsaVal {
    let cv = lower_int_conv(fb, spec.0);
    let pv = lower_padding(fb, spec.1);
    let qv = lower_precision(fb, spec.2);
    let rv = lower_fmt_node(fb, rest);
    mk_block_ctor(fb, block_tag, &[cv, pv, qv, rv])
}

/// Emits a 1-field continuation ADT constructor block (`Char`, `Caml_char`, `Flush`, `Alpha`, `Theta`, `Reader`).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `block_tag` - 0-based structured block constructor ordinal.
/// * `rest` - Continuation [`FormatFmtNode`].
///
/// # Returns
/// `!hloml.adt` [`SsaVal`].
fn lower_unary_cont_fmt(fb: &mut FunctionBuilder, block_tag: i64, rest: &FormatFmtNode) -> SsaVal {
    let rv = lower_fmt_node(fb, rest);
    mk_block_ctor(fb, block_tag, &[rv])
}

/// Emits a padded 2-field continuation ADT constructor block (`String = 2`, `Caml_string = 3`, `Bool = 9`).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `block_tag` - 0-based structured block constructor ordinal.
/// * `pad` - [`FormatPadding`] descriptor.
/// * `rest` - Continuation [`FormatFmtNode`].
///
/// # Returns
/// `!hloml.adt` [`SsaVal`].
fn lower_padded_fmt_node(
    fb: &mut FunctionBuilder,
    block_tag: i64,
    pad: FormatPadding,
    rest: &FormatFmtNode,
) -> SsaVal {
    let pv = lower_padding(fb, pad);
    let rv = lower_fmt_node(fb, rest);
    mk_block_ctor(fb, block_tag, &[pv, rv])
}

/// Emits a 4-field `Float` GADT node (`block_tag = 8`).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `spec` - Tuple `(conv, pad, prec)` descriptors.
/// * `rest` - Continuation [`FormatFmtNode`].
///
/// # Returns
/// `!hloml.adt` [`SsaVal`].
fn lower_float_fmt_node(
    fb: &mut FunctionBuilder,
    spec: (FormatFloatConv, FormatPadding, FormatPrecision),
    rest: &FormatFmtNode,
) -> SsaVal {
    let cv = lower_float_conv(fb, spec.0);
    let pv = lower_padding(fb, spec.1);
    let qv = lower_precision(fb, spec.2);
    let rv = lower_fmt_node(fb, rest);
    mk_block_ctor(fb, 8, &[cv, pv, qv, rv])
}

/// Emits a 3-field `Format_arg` (`13`) or `Format_subst` (`14`) GADT node.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `block_tag` - `13` (`Format_arg`) or `14` (`Format_subst`).
/// * `pad` - Optional padding width.
/// * `fmtty` - [`FmttyRelNode`] relational witness.
/// * `rest` - Continuation [`FormatFmtNode`].
///
/// # Returns
/// `!hloml.adt` [`SsaVal`].
fn lower_subformat_fmt_node(
    fb: &mut FunctionBuilder,
    block_tag: i64,
    pad: Option<usize>,
    fmtty: &FmttyRelNode,
    rest: &FormatFmtNode,
) -> SsaVal {
    let pv = lower_usize_option(fb, pad);
    let tv = lower_fmtty_rel(fb, fmtty);
    let rv = lower_fmt_node(fb, rest);
    mk_block_ctor(fb, block_tag, &[pv, tv, rv])
}

/// Lowers [`FormatFmtNode`] (`End_of_format = const 0`, `Char..Ignored_param = block 0..=23`).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `fmt` - [`FormatFmtNode`].
///
/// # Returns
/// `!hloml.adt` [`SsaVal`].
fn lower_fmt_node(fb: &mut FunctionBuilder, fmt: &FormatFmtNode) -> SsaVal {
    match fmt {
        FormatFmtNode::EndOfFormat => mk_nullary_ctor(fb, 0),
        FormatFmtNode::Char { rest, .. } => lower_unary_cont_fmt(fb, 0, rest),
        FormatFmtNode::CamlChar { rest, .. } => lower_unary_cont_fmt(fb, 1, rest),
        FormatFmtNode::String { pad, rest, .. } => lower_padded_fmt_node(fb, 2, *pad, rest),
        FormatFmtNode::CamlString { pad, rest, .. } => lower_padded_fmt_node(fb, 3, *pad, rest),
        FormatFmtNode::Int {
            conv,
            pad,
            prec,
            rest,
            ..
        } => lower_int_fmt_node(fb, 4, (*conv, *pad, *prec), rest),
        FormatFmtNode::Int32 {
            conv,
            pad,
            prec,
            rest,
            ..
        } => lower_int_fmt_node(fb, 5, (*conv, *pad, *prec), rest),
        FormatFmtNode::Nativeint {
            conv,
            pad,
            prec,
            rest,
            ..
        } => lower_int_fmt_node(fb, 6, (*conv, *pad, *prec), rest),
        FormatFmtNode::Int64 {
            conv,
            pad,
            prec,
            rest,
            ..
        } => lower_int_fmt_node(fb, 7, (*conv, *pad, *prec), rest),
        FormatFmtNode::Float {
            conv,
            pad,
            prec,
            rest,
            ..
        } => lower_float_fmt_node(fb, (*conv, *pad, *prec), rest),
        FormatFmtNode::Bool { pad, rest, .. } => lower_padded_fmt_node(fb, 9, *pad, rest),
        FormatFmtNode::Flush(rest) => lower_unary_cont_fmt(fb, 10, rest),
        FormatFmtNode::StringLiteral { lit, rest } => {
            let sv = fb.hloml().const_string(lit);
            let rv = lower_fmt_node(fb, rest);
            mk_block_ctor(fb, 11, &[sv, rv])
        }
        FormatFmtNode::CharLiteral { ch, rest } => {
            let cv = fb.hloml().const_char(*ch);
            let rv = lower_fmt_node(fb, rest);
            mk_block_ctor(fb, 12, &[cv, rv])
        }
        FormatFmtNode::FormatArg {
            pad, fmtty, rest, ..
        } => lower_subformat_fmt_node(fb, 13, *pad, fmtty, rest),
        FormatFmtNode::FormatSubst {
            pad, fmtty, rest, ..
        } => lower_subformat_fmt_node(fb, 14, *pad, fmtty, rest),
        FormatFmtNode::Alpha { rest, .. } => lower_unary_cont_fmt(fb, 15, rest),
        FormatFmtNode::Theta { rest, .. } => lower_unary_cont_fmt(fb, 16, rest),
        FormatFmtNode::FormattingLit { lit, rest } => {
            let lv = lower_formatting_lit(fb, lit);
            let rv = lower_fmt_node(fb, rest);
            mk_block_ctor(fb, 17, &[lv, rv])
        }
        FormatFmtNode::FormattingGen { directive, rest } => {
            let dv = lower_formatting_gen(fb, directive);
            let rv = lower_fmt_node(fb, rest);
            mk_block_ctor(fb, 18, &[dv, rv])
        }
        FormatFmtNode::Reader { rest, .. } => lower_unary_cont_fmt(fb, 19, rest),
        FormatFmtNode::ScanCharSet {
            width,
            char_set,
            rest,
            ..
        } => {
            let wv = lower_usize_option(fb, *width);
            let csv = lower_char_set_bitmap(fb, char_set);
            let rv = lower_fmt_node(fb, rest);
            mk_block_ctor(fb, 20, &[wv, csv, rv])
        }
        FormatFmtNode::ScanGetCounter { counter, rest, .. } => {
            let cv = lower_counter(fb, *counter);
            let rv = lower_fmt_node(fb, rest);
            mk_block_ctor(fb, 21, &[cv, rv])
        }
        FormatFmtNode::IgnoredParam { spec, rest } => {
            let sv = lower_ignored_node(fb, spec);
            let rv = lower_fmt_node(fb, rest);
            mk_block_ctor(fb, 23, &[sv, rv])
        }
    }
}
