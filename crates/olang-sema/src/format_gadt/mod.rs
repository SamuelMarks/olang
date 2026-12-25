// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Compile-time `CamlinternalFormatBasics` GADT AST synthesis and `format6` typing.
//!
//! Synthesizes strongly-typed recursive [`FormatGadtNode`] constructor trees corresponding to
//! `CamlinternalFormatBasics.{Format, fmt, fmtty_rel, padty, padding, precision, int_conv,
//! float_conv, block_type, formatting_lit, formatting_gen}` for every `Printf`, `Format`, and
//! `Scanf` format-string literal, enforcing exact 6-parameter GADT equations (`'a`, `'b`, `'c`,
//! `'d`, `'e`, `'f`).

/// OCaml 5.5 format-string lexer, @-box/break directives, and %-conversion header parser.
mod parser;
/// CamlinternalFormatBasics 6-parameter format6 GADT type and AST node builders.
mod ty_builder;

use crate::types::PrimTy;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeId;
use crate::types::builtin_stamps;
use crate::unify::UnifyMode;
use crate::unify::span_to_site;
use crate::unify::unify;
use olang_error::OlangResult;
use olang_syntax::ast::ParamLabel;
use olang_syntax::source_map::SourceMap;
use olang_types::compiler::LabelIdent;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeLevel;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;

use self::parser::{PendingFmtElem, parse_fmt_sequence};
use self::ty_builder::fmt_err;

/// Alignment mode for padded format conversions (`CamlinternalFormatBasics.padty`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormatPadTy {
    /// Left-justified padding (`-` flag).
    Left,
    /// Default space-prefixed right-justified padding.
    Right,
    /// Zero-prefixed right-justified padding (`0` flag).
    Zeros,
}

/// Field-width padding specification (`CamlinternalFormatBasics.padding`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormatPadding {
    /// Omitted width (`No_padding`).
    NoPadding,
    /// Static literal width (`Lit_padding (padty, width)`).
    LitPadding(FormatPadTy, usize),
    /// Dynamic runtime `int` argument width (`Arg_padding padty`, `%*d` or `%*1$d`).
    ArgPadding(FormatPadTy, Option<usize>),
}

/// Floating-point or integer precision specification (`CamlinternalFormatBasics.precision`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormatPrecision {
    /// Omitted precision (`No_precision`).
    NoPrecision,
    /// Static literal `.N` precision (`Lit_precision n`).
    LitPrecision(usize),
    /// Dynamic runtime `int` argument `.*` precision (`Arg_precision`, `%.*f` or `%.*2$f`).
    ArgPrecision(Option<usize>),
}

/// Integer conversion variant (`CamlinternalFormatBasics.int_conv`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormatIntConv {
    /// `%d` signed decimal.
    IntD,
    /// `%+d` signed decimal with explicit `+`.
    IntPd,
    /// `% d` signed decimal with leading space.
    IntSd,
    /// `%i` signed integer.
    IntI,
    /// `%+i` signed integer with explicit `+`.
    IntPi,
    /// `% i` signed integer with leading space.
    IntSi,
    /// `%x` lowercase hexadecimal.
    IntX,
    /// `%#x` `0x`-prefixed lowercase hexadecimal.
    IntCx,
    /// `%X` uppercase hexadecimal.
    IntUpperX,
    /// `%#X` `0X`-prefixed uppercase hexadecimal.
    IntUpperCx,
    /// `%o` octal.
    IntO,
    /// `%#o` `0o`-prefixed octal.
    IntCo,
    /// `%u` unsigned decimal.
    IntU,
    /// `%b` binary integer format.
    IntB,
    /// `%#b` `0b`-prefixed binary (OCaml 5+).
    IntCb,
}

/// Sign-prefix flag on a floating-point conversion (`CamlinternalFormatBasics.float_flag_conv`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormatFloatFlag {
    /// No positive sign prefix (`Float_flag_plain`).
    Plain,
    /// Explicit `+` sign prefix (`Float_flag_plus`).
    Plus,
    /// Leading space prefix (`Float_flag_space`).
    Space,
}

/// Presentation style for floating-point conversions (`CamlinternalFormatBasics.float_kind_conv`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormatFloatKind {
    /// `%f` fixed-point decimal.
    FloatF,
    /// `%e` lowercase scientific notation.
    FloatE,
    /// `%E` uppercase scientific notation.
    FloatUpperE,
    /// `%g` compact general lowercase float.
    FloatG,
    /// `%G` compact general uppercase float.
    FloatUpperG,
    /// `%F` OCaml lexical float literal.
    FloatUpperF,
    /// `%h` lowercase IEEE-754 hexadecimal float.
    FloatH,
    /// `%H` uppercase IEEE-754 hexadecimal float.
    FloatUpperH,
}

/// Combined floating-point conversion descriptor (`CamlinternalFormatBasics.float_conv`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormatFloatConv {
    /// Sign-prefix flag.
    pub flag: FormatFloatFlag,
    /// Presentation kind.
    pub kind: FormatFloatKind,
}

/// Oppen pretty-printing box layout discipline (`CamlinternalFormatBasics.block_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormatBlockType {
    /// `@[<h>` horizontal box (`Pp_hbox`).
    PpHbox,
    /// `@[<v>` vertical box (`Pp_vbox`).
    PpVbox,
    /// `@[<hv>` horizontal-or-vertical box (`Pp_hvbox`).
    PpHvbox,
    /// `@[<hov>` packing horizontal/vertical box (`Pp_hovbox`).
    PpHovbox,
    /// `@[` / `@[<b>` structural box (`Pp_box`).
    PpBox,
    /// `@[<fits>` fits-on-line box (`Pp_fits`).
    PpFits,
}

/// `Scanf` input stream counter selector (`CamlinternalFormatBasics.counter`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanCounterKind {
    /// `%l` line counter (`Line_counter`).
    LineCounter,
    /// `%n` character counter (`Char_counter`).
    CharCounter,
    /// `%N` / `%L` token counter (`Token_counter`).
    TokenCounter,
}

/// Atomic pretty-printing and scan-indicator literals (`CamlinternalFormatBasics.formatting_lit`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FormattingLit {
    /// `@]` close box (`Close_box`).
    CloseBox,
    /// `@}` close semantic tag (`Close_tag`).
    CloseTag,
    /// `@ `, `@,`, `@;`, or `@;<w o>` break hint (`Break (str, width, offset)`).
    Break {
        /// Raw break representation (`"@ "`, `"@,"`, `"@;<1 2>"`).
        text: String,
        /// Space count when unbroken.
        width: usize,
        /// Additional indentation offset when broken.
        offset: isize,
    },
    /// `@?` flush without newline (`FFlush`).
    FFlush,
    /// `@\n` forced newline (`Force_newline`).
    ForceNewline,
    /// `@.` flush with newline (`Flush_newline`).
    FlushNewline,
    /// `@<n>` zero-width/custom-width magic size (`Magic_size (text, n)`).
    MagicSize {
        /// Raw `@<n>` token text.
        text: String,
        /// Declared character column width `n`.
        size: usize,
    },
    /// `@@` literal `@` (`Escaped_at`).
    EscapedAt,
    /// `@%` literal `%` (`Escaped_percent`).
    EscapedPercent,
    /// `@c` `Scanf` character indicator (`Scan_indic c`).
    ScanIndic(char),
}

/// Compound box/tag opening directives (`CamlinternalFormatBasics.formatting_gen`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FormattingGen {
    /// `@[<box indent>` opening box carrying its inner box-header [`FormatGadtNode`].
    OpenBox {
        /// Parsed Oppen [`FormatBlockType`].
        block_type: FormatBlockType,
        /// Box indentation offset.
        indent: isize,
        /// Inner synthesized `Format (fmt, header_str)` node (`Open_box (Format (eb, s))`).
        header: Box<FormatGadtNode>,
    },
    /// `@{<stag>` opening semantic tag carrying its tag-header [`FormatGadtNode`].
    OpenTag {
        /// Tag specification text (`"<tag>"` or `""`).
        tag_name: String,
        /// Inner synthesized `Format (fmt, header_str)` node (`Open_tag (Format (eb, s))`).
        header: Box<FormatGadtNode>,
    },
}

/// Relational format-type equality GADT chain (`CamlinternalFormatBasics.fmtty_rel`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FmttyRelNode {
    /// `Char_ty rest`.
    CharTy(Box<Self>),
    /// `String_ty rest`.
    StringTy(Box<Self>),
    /// `Int_ty rest`.
    IntTy(Box<Self>),
    /// `Int32_ty rest`.
    Int32Ty(Box<Self>),
    /// `Nativeint_ty rest`.
    NativeintTy(Box<Self>),
    /// `Int64_ty rest`.
    Int64Ty(Box<Self>),
    /// `Float_ty rest`.
    FloatTy(Box<Self>),
    /// `Bool_ty rest`.
    BoolTy(Box<Self>),
    /// `Alpha_ty rest` (`%a`).
    AlphaTy(Box<Self>),
    /// `Theta_ty rest` (`%t`).
    ThetaTy(Box<Self>),
    /// `Reader_ty rest` (`%r`).
    ReaderTy(Box<Self>),
    /// `Ignored_reader_ty rest` (`%_r`).
    IgnoredReaderTy(Box<Self>),
    /// `Format_arg_ty (ty, rest)` (`%{...%}`).
    FormatArgTy {
        /// Embedded format-type witness.
        sub_ty: Box<Self>,
        /// Tail relational witness.
        rest: Box<Self>,
    },
    /// `Format_subst_ty (ty1, ty2, rest)` (`%(...%)`).
    FormatSubstTy {
        /// Embedded substituted format-type witness.
        sub_ty: Box<Self>,
        /// Tail relational witness.
        rest: Box<Self>,
    },
    /// `End_of_fmtty`.
    EndOfFmtty,
}

/// Ignored `%_` conversion payload (`CamlinternalFormatBasics.ignored`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FormatIgnoredNode {
    /// `%_c` (`Ignored_char`).
    Char,
    /// `%_C` (`Ignored_caml_char`).
    CamlChar,
    /// `%_s` (`Ignored_string pad`).
    String(Option<usize>),
    /// `%_S` (`Ignored_caml_string pad`).
    CamlString(Option<usize>),
    /// `%_d` / `%_x` (`Ignored_int (conv, pad)`).
    Int(FormatIntConv, Option<usize>),
    /// `%_ld` (`Ignored_int32 (conv, pad)`).
    Int32(FormatIntConv, Option<usize>),
    /// `%_nd` (`Ignored_nativeint (conv, pad)`).
    Nativeint(FormatIntConv, Option<usize>),
    /// `%_Ld` (`Ignored_int64 (conv, pad)`).
    Int64(FormatIntConv, Option<usize>),
    /// `%_f` (`Ignored_float (pad, prec)`).
    Float(Option<usize>, Option<usize>),
    /// `%_B` / `%_b` (`Ignored_bool pad`).
    Bool(Option<usize>),
    /// `%_{...%}` (`Ignored_format_arg (pad, fmtty)`).
    FormatArg(Option<usize>, Box<FmttyRelNode>),
    /// `%_(...%)` (`Ignored_format_subst (pad, fmtty)`).
    FormatSubst(Option<usize>, Box<FmttyRelNode>),
    /// `%_r` (`Ignored_reader`).
    Reader,
    /// `%_[...]` (`Ignored_scan_char_set (width, char_set)`).
    ScanCharSet {
        /// Optional maximum scan width.
        width: Option<usize>,
        /// 256-bit ASCII character class bitmap (32 bytes).
        char_set: [u8; 32],
    },
    /// `%_l` / `%_n` / `%_N` (`Ignored_scan_get_counter counter`).
    ScanGetCounter(ScanCounterKind),
}

/// Recursive typed format GADT constructor tree (`CamlinternalFormatBasics.fmt`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FormatFmtNode {
    /// `Char rest` (`%c`).
    Char {
        /// Optional 1-based `%N$c` positional parameter index.
        pos: Option<usize>,
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `Caml_char rest` (`%C`).
    CamlChar {
        /// Optional 1-based positional index.
        pos: Option<usize>,
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `String (pad, rest)` (`%s`).
    String {
        /// Optional 1-based positional index.
        pos: Option<usize>,
        /// Padding descriptor.
        pad: FormatPadding,
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `Caml_string (pad, rest)` (`%S`).
    CamlString {
        /// Optional 1-based positional index.
        pos: Option<usize>,
        /// Padding descriptor.
        pad: FormatPadding,
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `Int (conv, pad, prec, rest)` (`%d`, `%i`, `%x`, `%X`, `%o`, `%u`, `%#b`).
    Int {
        /// Optional 1-based positional index.
        pos: Option<usize>,
        /// Integer conversion kind.
        conv: FormatIntConv,
        /// Padding descriptor.
        pad: FormatPadding,
        /// Precision descriptor.
        prec: FormatPrecision,
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `Int32 (conv, pad, prec, rest)` (`%ld`, ...).
    Int32 {
        /// Optional 1-based positional index.
        pos: Option<usize>,
        /// Integer conversion kind.
        conv: FormatIntConv,
        /// Padding descriptor.
        pad: FormatPadding,
        /// Precision descriptor.
        prec: FormatPrecision,
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `Nativeint (conv, pad, prec, rest)` (`%nd`, ...).
    Nativeint {
        /// Optional 1-based positional index.
        pos: Option<usize>,
        /// Integer conversion kind.
        conv: FormatIntConv,
        /// Padding descriptor.
        pad: FormatPadding,
        /// Precision descriptor.
        prec: FormatPrecision,
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `Int64 (conv, pad, prec, rest)` (`%Ld`, ...).
    Int64 {
        /// Optional 1-based positional index.
        pos: Option<usize>,
        /// Integer conversion kind.
        conv: FormatIntConv,
        /// Padding descriptor.
        pad: FormatPadding,
        /// Precision descriptor.
        prec: FormatPrecision,
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `Float (conv, pad, prec, rest)` (`%f`, `%F`, `%e`, `%E`, `%g`, `%G`, `%h`, `%H`).
    Float {
        /// Optional 1-based positional index.
        pos: Option<usize>,
        /// Float sign & style descriptor.
        conv: FormatFloatConv,
        /// Padding descriptor.
        pad: FormatPadding,
        /// Precision descriptor.
        prec: FormatPrecision,
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `Bool (pad, rest)` (`%B` / `%b`).
    Bool {
        /// Optional 1-based positional index.
        pos: Option<usize>,
        /// Padding descriptor.
        pad: FormatPadding,
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `Flush rest` (`%!`).
    Flush(Box<Self>),
    /// `String_literal (s, rest)`.
    StringLiteral {
        /// Verbatim string chunk (`len >= 2`).
        lit: String,
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `Char_literal (c, rest)`.
    CharLiteral {
        /// Single verbatim byte.
        ch: u8,
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `Format_arg (pad, fmtty, rest)` (`%{...%}`).
    FormatArg {
        /// Optional 1-based positional index.
        pos: Option<usize>,
        /// Optional literal width padding.
        pad: Option<usize>,
        /// Relational format-type witness of the printed format argument.
        fmtty: Box<FmttyRelNode>,
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `Format_subst (pad, fmtty, rest)` (`%(...%)`).
    FormatSubst {
        /// Optional 1-based positional index.
        pos: Option<usize>,
        /// Optional literal width padding.
        pad: Option<usize>,
        /// Relational format-type witness of the dynamically substituted format.
        fmtty: Box<FmttyRelNode>,
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `Alpha rest` (`%a`).
    Alpha {
        /// Optional 1-based positional index.
        pos: Option<usize>,
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `Theta rest` (`%t`).
    Theta {
        /// Optional 1-based positional index.
        pos: Option<usize>,
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `Formatting_lit (formatting_lit, rest)` (`@]`, `@ `, `@.`, `@<n>`, etc.).
    FormattingLit {
        /// Pretty-printing literal directive.
        lit: FormattingLit,
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `Formatting_gen (formatting_gen, rest)` (`@[...`, `@{...`).
    FormattingGen {
        /// Box or semantic-tag opening directive.
        directive: FormattingGen,
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `Reader rest` (`Scanf` `%r`).
    Reader {
        /// Optional 1-based positional index.
        pos: Option<usize>,
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `Scan_char_set (width_opt, char_set, rest)` (`Scanf` `%[...]`).
    ScanCharSet {
        /// Optional 1-based positional index.
        pos: Option<usize>,
        /// Optional maximum character count.
        width: Option<usize>,
        /// 256-bit ASCII character bitmap (32 bytes).
        char_set: [u8; 32],
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `Scan_get_counter (counter, rest)` (`Scanf` `%l`, `%n`, `%N`, `%L`).
    ScanGetCounter {
        /// Optional 1-based positional index.
        pos: Option<usize>,
        /// Line, character, or token counter kind.
        counter: ScanCounterKind,
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `Ignored_param (ign, rest)` (`%_...`).
    IgnoredParam {
        /// Ignored conversion descriptor.
        spec: FormatIgnoredNode,
        /// Continuation format AST.
        rest: Box<Self>,
    },
    /// `End_of_format : ('f, 'b, 'c, 'e, 'e, 'f) fmt`.
    EndOfFormat,
}

/// Top-level `CamlinternalFormatBasics.format6` GADT constructor (`Format (fmt, original_string)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FormatGadtNode {
    /// Recursive typed [`FormatFmtNode`] chain.
    pub fmt: FormatFmtNode,
    /// Original raw format-string text.
    pub original_string: String,
}

/// Representation shape of the expected `format6` type at a format-string call or annotation site.
#[derive(Clone, Debug)]
pub enum ExpectedFormat6Shape {
    /// Legacy 6-arrow phantom tuple `(('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) * string`.
    TupleWitness([TypeId; 6]),
    /// Nominal GADT constructor `('a, 'b, 'c, 'd, 'e, 'f) CamlinternalFormatBasics.format6`.
    NominalConstr {
        /// Nominal `format6` [`StampId`].
        stamp: StampId,
        /// Display name (`"CamlinternalFormatBasics.format6"` / `"format6"`).
        display_name: String,
        /// Extracted `[a, b, c, d, e, f]` type arguments.
        params: [TypeId; 6],
    },
}

impl ExpectedFormat6Shape {
    /// Returns the 6 type parameters `[a, b, c, d, e, f]` of this `format6` target.
    ///
    /// # Returns
    /// 6-element [`TypeId`] array.
    #[must_use]
    pub const fn params(&self) -> [TypeId; 6] {
        match self {
            Self::TupleWitness(p) | Self::NominalConstr { params: p, .. } => *p,
        }
    }
}

/// Extracts [`ExpectedFormat6Shape`] if `ty` resolves to a nominal or tuple-encoded `format6`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`] (used when expanding parameterized `format` / `format4` aliases).
/// * `ty` - Candidate expected [`TypeId`].
///
/// # Returns
/// `Ok(Some(shape))` when `ty` is `format6`, `Ok(None)` otherwise.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
pub fn extract_expected_format6(
    arena: &mut TypeArena,
    ty: TypeId,
) -> OlangResult<Option<ExpectedFormat6Shape>> {
    let mut cur = ty;
    let mut seen = std::collections::BTreeSet::new();
    loop {
        let root = deref_links(arena, cur)?;
        match arena.get(root)?.clone() {
            Ty::Constr {
                stamp,
                display_name,
                args,
            } => {
                if let [p0, p1, p2, p3, p4, p5] = args.as_slice()
                    && (display_name == "format6" || display_name.ends_with(".format6"))
                    && arena
                        .get_type_decl(stamp)
                        .is_none_or(|d| d.manifest.is_none())
                {
                    return Ok(Some(ExpectedFormat6Shape::NominalConstr {
                        stamp,
                        display_name,
                        params: [*p0, *p1, *p2, *p3, *p4, *p5],
                    }));
                }
                if let Some(exp) = arena.expand_manifest(stamp, &args)?
                    && seen.insert(stamp)
                {
                    cur = exp;
                    continue;
                }
                return Ok(None);
            }
            Ty::Tuple(outer) => {
                return Ok(extract_tuple_format6_params(arena, &outer)?
                    .map(ExpectedFormat6Shape::TupleWitness));
            }
            Ty::Var(_)
            | Ty::Prim(_)
            | Ty::Arrow { .. }
            | Ty::ModArrow { .. }
            | Ty::Skolem(_)
            | Ty::Poly(_)
            | Ty::PolyVariant(_)
            | Ty::Object(_)
            | Ty::Package { .. } => return Ok(None),
        }
    }
}

/// Dereferences [`crate::types::TypeVarState::Link`] chains without expanding nominal aliases.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty` - Starting [`TypeId`].
///
/// # Returns
/// Unlinked [`TypeId`].
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
fn deref_links(arena: &TypeArena, mut ty: TypeId) -> OlangResult<TypeId> {
    for _ in 0..128 {
        if let Ty::Var(v) = arena.get(ty)?
            && let crate::types::TypeVarState::Link(next) = arena.var_state(*v)?
        {
            ty = next;
            continue;
        }
        break;
    }
    Ok(ty)
}

/// Extracts `[a, b, c, d, e, f]` from the outer slots of a 6-arrow tuple `format6` witness type.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `outer` - Outer [`Ty::Tuple`] slot slice.
///
/// # Returns
/// `Ok(Some([a, b, c, d, e, f]))` if `outer` matches the 6-arrow witness layout.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
fn extract_tuple_format6_params(
    arena: &TypeArena,
    outer: &[(Option<LabelIdent>, TypeId)],
) -> OlangResult<Option<[TypeId; 6]>> {
    let [(_, left_id), (_, right_id)] = outer else {
        return Ok(None);
    };
    let right_repr = arena.repr(*right_id)?;
    if !matches!(arena.get(right_repr)?, Ty::Prim(PrimTy::String)) {
        return Ok(None);
    }
    let lroot = arena.repr(*left_id)?;
    let Ty::Tuple(inner) = arena.get(lroot)?.clone() else {
        return Ok(None);
    };
    let [(_, opt_id), _] = inner.as_slice() else {
        return Ok(None);
    };
    let oroot = arena.repr(*opt_id)?;
    let Ty::Constr { stamp, args, .. } = arena.get(oroot)?.clone() else {
        return Ok(None);
    };
    if stamp != builtin_stamps::OPTION {
        return Ok(None);
    }
    let &[mut cur] = args.as_slice() else {
        return Ok(None);
    };
    let mut out = [cur; 6];
    for slot in &mut out {
        let croot = arena.repr(cur)?;
        let Ty::Arrow {
            domain, codomain, ..
        } = arena.get(croot)?.clone()
        else {
            return Ok(None);
        };
        *slot = domain;
        cur = codomain;
    }
    Ok(Some(out))
}

/// Accumulator tracking positional/sequential value arguments and `%r` custom readers during format synthesis.
struct FormatSynthAcc {
    /// Sequential (non-`$`) value arguments consumed by `'a`.
    seq_args: Vec<TypeId>,
    /// 1-based positional (`%1$d`) value arguments `(1_based_idx -> TypeId)`.
    pos_args: BTreeMap<usize, TypeId>,
    /// Whether any conversion used `%N$` positional indexing.
    saw_positional: bool,
    /// Whether any conversion omitted `%N$` positional indexing.
    saw_sequential: bool,
    /// Custom `%r` / `%_r` reader argument types `('b -> 'x)` prepended onto `'d`.
    reader_args: Vec<TypeId>,
}

impl FormatSynthAcc {
    /// Creates an empty [`FormatSynthAcc`].
    ///
    /// # Returns
    /// Fresh [`FormatSynthAcc`].
    const fn new() -> Self {
        Self {
            seq_args: Vec::new(),
            pos_args: BTreeMap::new(),
            saw_positional: false,
            saw_sequential: false,
            reader_args: Vec::new(),
        }
    }

    /// Records a value argument at optional 1-based position `pos`, unifying duplicate positional references.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `pos` - Optional 1-based positional slot.
    /// * `ty` - Expected argument [`TypeId`].
    /// * `source_map` - [`SourceMap`].
    /// * `span` - Format string [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on `%0$` or conflicting positional types.
    fn push_arg(
        &mut self,
        arena: &mut TypeArena,
        pos: Option<usize>,
        ty: TypeId,
        source_map: &SourceMap,
        span: SourceSpan,
    ) -> OlangResult<()> {
        if let Some(p) = pos {
            if p == 0 {
                return Err(fmt_err(
                    source_map,
                    span,
                    "positional format specifier '%0$' must be >= 1",
                ));
            }
            self.saw_positional = true;
            if let Some(&existing) = self.pos_args.get(&p) {
                let site = span_to_site(source_map, span);
                unify(arena, existing, ty, UnifyMode::Standard, &site)?;
            } else {
                self.pos_args.insert(p, ty);
            }
        } else {
            self.saw_sequential = true;
            self.seq_args.push(ty);
        }
        Ok(())
    }

    /// Finalizes the ordered argument vector for `'a`, validating contiguous `1..=K` positional slots.
    ///
    /// # Arguments
    /// * `source_map` - [`SourceMap`].
    /// * `span` - Format string [`SourceSpan`].
    ///
    /// # Returns
    /// Ordered argument [`TypeId`] vector.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::FormatStringInvalid`] on mixed positional/non-positional or skipped `%N$` indices.
    fn finalize_args(&self, source_map: &SourceMap, span: SourceSpan) -> OlangResult<Vec<TypeId>> {
        if self.saw_positional && self.saw_sequential {
            return Err(fmt_err(
                source_map,
                span,
                "cannot mix positional '%n$' and non-positional '%' specifiers in the same format string",
            ));
        }
        if !self.saw_positional {
            return Ok(self.seq_args.clone());
        }
        let max_pos = self.pos_args.keys().next_back().copied().unwrap_or(0);
        let mut out = Vec::with_capacity(max_pos);
        for idx in 1..=max_pos {
            let Some(&ty) = self.pos_args.get(&idx) else {
                return Err(fmt_err(
                    source_map,
                    span,
                    format!("positional format specifier missing argument %{idx}$"),
                ));
            };
            out.push(ty);
        }
        Ok(out)
    }
}

/// Shared mutable state threaded through format-string parsing helpers.
struct FormatParseCtx<'a> {
    /// Mutable [`TypeArena`].
    arena: &'a mut TypeArena,
    /// Active [`TypeLevel`].
    level: TypeLevel,
    /// `(b_ty, c_ty)` channel and printer return [`TypeId`]s.
    bc_tys: (TypeId, TypeId),
    /// Source map for error locations.
    source_map: &'a SourceMap,
    /// Format literal [`SourceSpan`].
    span: SourceSpan,
    /// Argument and reader accumulator.
    acc: &'a mut FormatSynthAcc,
    /// Pending right-fold AST constructors.
    items: Vec<PendingFmtElem>,
}

/// Synthesizes a typed [`FormatGadtNode`] and its `format6` [`TypeId`] for `bytes` against `shape`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `level` - Active [`TypeLevel`].
/// * `bytes` - Raw format-string byte slice.
/// * `shape` - Target [`ExpectedFormat6Shape`].
/// * `source_map` - [`SourceMap`] for diagnostics.
/// * `span` - Format-string [`SourceSpan`].
///
/// # Returns
/// Pair `(synthesized_format6_ty, FormatGadtNode)`.
///
/// # Errors
/// Returns [`olang_error::OlangError::FormatStringInvalid`] on malformed format specifiers or [`olang_error::OlangError`] on GADT mismatch.
pub fn synthesize_format6_gadt(
    arena: &mut TypeArena,
    level: TypeLevel,
    bytes: &[u8],
    shape: &ExpectedFormat6Shape,
    source_map: &SourceMap,
    span: SourceSpan,
) -> OlangResult<(TypeId, FormatGadtNode)> {
    let [_a_ty, b_ty, c_ty, d_ty, e_ty, f_ty] = shape.params();
    let mut acc = FormatSynthAcc::new();
    let (fmt_tree, _) = parse_fmt_sequence(
        arena,
        level,
        bytes,
        (b_ty, c_ty),
        (source_map, span),
        &mut acc,
    )?;
    let arg_tys = acc.finalize_args(source_map, span)?;

    let mut d_chain = e_ty;
    for &rdr_ty in acc.reader_args.iter().rev() {
        d_chain = arena.alloc(Ty::Arrow {
            label: ParamLabel::Nolabel,
            domain: rdr_ty,
            codomain: d_chain,
        });
    }
    let site = span_to_site(source_map, span);
    unify(arena, d_ty, d_chain, UnifyMode::Standard, &site)?;

    let out_ty = build_format6_result_ty(arena, shape, arg_tys, [b_ty, c_ty, d_chain, e_ty, f_ty]);
    let gadt_node = FormatGadtNode {
        fmt: fmt_tree,
        original_string: String::from_utf8_lossy(bytes).into_owned(),
    };
    Ok((out_ty, gadt_node))
}

/// Builds the resulting `format6` [`TypeId`] matching `shape` (nominal constructor or 6-arrow tuple).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `shape` - Target [`ExpectedFormat6Shape`].
/// * `arg_tys` - Ordered conversion argument [`TypeId`]s.
/// * `tail` - `[b_ty, c_ty, d_ty, e_ty, f_ty]` parameters.
///
/// # Returns
/// Constructed `format6` [`TypeId`].
fn build_format6_result_ty(
    arena: &mut TypeArena,
    shape: &ExpectedFormat6Shape,
    arg_tys: Vec<TypeId>,
    tail: [TypeId; 5],
) -> TypeId {
    let [b_ty, c_ty, d_ty, e_ty, f_ty] = tail;
    let mut consumer_ty = f_ty;
    for dom in arg_tys.into_iter().rev() {
        consumer_ty = arena.alloc(Ty::Arrow {
            label: ParamLabel::Nolabel,
            domain: dom,
            codomain: consumer_ty,
        });
    }
    match shape {
        ExpectedFormat6Shape::NominalConstr {
            stamp,
            display_name,
            ..
        } => arena.alloc(Ty::Constr {
            stamp: *stamp,
            display_name: display_name.clone(),
            args: vec![consumer_ty, b_ty, c_ty, d_ty, e_ty, f_ty],
        }),
        ExpectedFormat6Shape::TupleWitness(_) => {
            wrap_tuple_format6_ty(arena, consumer_ty, [b_ty, c_ty, d_ty, e_ty, f_ty])
        }
    }
}

/// Wraps `(consumer_ty, b, c, d, e, f)` into the 6-arrow phantom-tuple `format6` representation.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `consumer_ty` - Curried `'a` consumer [`TypeId`].
/// * `tail` - `[b_ty, c_ty, d_ty, e_ty, f_ty]` [`TypeId`]s.
///
/// # Returns
/// Tuple-encoded `format6` [`TypeId`].
pub(crate) fn wrap_tuple_format6_ty(
    arena: &mut TypeArena,
    consumer_ty: TypeId,
    tail: [TypeId; 5],
) -> TypeId {
    let [b_ty, c_ty, d_ty, e_ty, f_ty] = tail;
    let t_unit = arena.alloc(Ty::Prim(PrimTy::Unit));
    let t_str = arena.alloc(Ty::Prim(PrimTy::String));
    let mut witness = t_unit;
    for step_dom in [f_ty, e_ty, d_ty, c_ty, b_ty, consumer_ty] {
        witness = arena.alloc(Ty::Arrow {
            label: ParamLabel::Nolabel,
            domain: step_dom,
            codomain: witness,
        });
    }
    let opt_witness = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::OPTION,
        display_name: String::from("option"),
        args: vec![witness],
    });
    let str_list = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![t_str],
    });
    let inner_pair = arena.alloc(Ty::Tuple(vec![(None, opt_witness), (None, str_list)]));
    arena.alloc(Ty::Tuple(vec![(None, inner_pair), (None, t_str)]))
}
