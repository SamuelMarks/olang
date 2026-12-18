// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Compile-time `CamlinternalFormatBasics` GADT AST synthesis and `format6` typing.
//!
//! Synthesizes strongly-typed recursive [`FormatGadtNode`] constructor trees corresponding to
//! `CamlinternalFormatBasics.{Format, fmt, fmtty_rel, padty, padding, precision, int_conv,
//! float_conv, block_type, formatting_lit, formatting_gen}` for every `Printf`, `Format`, and
//! `Scanf` format-string literal, enforcing exact 6-parameter GADT equations (`'a`, `'b`, `'c`,
//! `'d`, `'e`, `'f`).

use std::collections::BTreeMap;

use olang_error::{OlangError, OlangResult};
use olang_syntax::{ast::ParamLabel, source_map::SourceMap};
use olang_types::{
    compiler::{LabelIdent, StampId, TypeLevel},
    span::SourceSpan,
};

use crate::{
    resolve::arr,
    types::{PrimTy, Ty, TypeArena, TypeId, builtin_stamps},
    unify::{UnifyMode, span_to_site, unify},
};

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
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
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
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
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
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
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
    /// Returns [`OlangError`] on `%0$` or conflicting positional types.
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
    /// Returns [`OlangError::FormatStringInvalid`] on mixed positional/non-positional or skipped `%N$` indices.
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
/// Returns [`OlangError::FormatStringInvalid`] on malformed format specifiers or [`OlangError`] on GADT mismatch.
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
/// Returns [`OlangError`] on invalid or unclosed format directives.
fn parse_fmt_sequence(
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
enum PendingIntWidth {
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
enum PendingSpecialElem {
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
enum PendingFmtElem {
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
    fn prepend(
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
fn prepend_int_elem(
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
fn prepend_special_elem(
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
fn flush_literal_chunk(lit_buf: &mut Vec<u8>, items: &mut Vec<PendingFmtElem>) {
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
/// Returns [`OlangError::FormatStringInvalid`] on malformed `@[<...>`, `@{<...>}`, `@;<...>`, or `@<n>`.
fn parse_at_directive(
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
fn push_fmt_lit(lit: FormattingLit, items: &mut Vec<PendingFmtElem>) {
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
/// Returns [`OlangError::FormatStringInvalid`] if `<` is unclosed.
fn parse_open_box_directive(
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
fn parse_box_header_spec(spec: &str) -> (FormatBlockType, isize) {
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
/// Returns [`OlangError::FormatStringInvalid`] if `<` is unclosed.
fn parse_open_tag_directive(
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
/// Returns [`OlangError::FormatStringInvalid`] on unclosed or non-numeric `@;<width offset>`.
fn parse_semi_break_directive(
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
/// Returns [`OlangError::FormatStringInvalid`] if unclosed or `n` is not an unsigned integer.
fn parse_magic_size_directive(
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
/// Returns [`OlangError::FormatStringInvalid`] if `>` is missing.
fn find_angle_close(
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
struct ConvModFlags(u8);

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
    const fn has_plus(self) -> bool {
        (self.0 & Self::PLUS) != 0
    }

    /// Reports whether `' '` was specified.
    ///
    /// # Returns
    /// `true` if `' '` is set.
    const fn has_space(self) -> bool {
        (self.0 & Self::SPACE) != 0
    }

    /// Reports whether `#` was specified.
    ///
    /// # Returns
    /// `true` if `#` is set.
    const fn has_hash(self) -> bool {
        (self.0 & Self::HASH) != 0
    }
}

/// Parsed flags, optional positional slot, padding, and precision for one `%` specifier.
#[derive(Clone, Copy, Debug)]
struct ParsedConvHeader {
    /// Byte index of the conversion character after flags/width/precision.
    next_idx: usize,
    /// Optional 1-based `%N$` positional argument slot.
    pos: Option<usize>,
    /// Whether `_` ignored conversion flag was set.
    ignored: bool,
    /// Packed `+`, `' '`, and `#` modifier flags.
    mods: ConvModFlags,
    /// Parsed field-width [`FormatPadding`].
    padding: FormatPadding,
    /// Optional literal width (`Some(n)` for `LitPadding(_, n)`).
    lit_width: Option<usize>,
    /// Parsed [`FormatPrecision`].
    precision: FormatPrecision,
    /// Optional literal precision (`Some(n)` for `LitPrecision(n)`).
    lit_prec: Option<usize>,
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
/// Returns [`OlangError`] on invalid `%0$` positional slots.
fn parse_conv_header(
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
fn try_scan_positional_dollar(bytes: &[u8], idx: usize) -> Option<(usize, usize)> {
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
/// Returns [`OlangError`] on invalid `%*0$` positional width index.
fn parse_width_field(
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
/// Returns [`OlangError`] on invalid `%.*0$` positional precision index.
fn parse_precision_field(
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
/// Returns [`OlangError::FormatStringInvalid`] on truncated, unclosed, or invalid conversions.
fn parse_percent_spec(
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
const fn classify_int_conv(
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
fn emit_std_int_conv(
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
fn emit_bool_or_bin_conv(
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
fn emit_text_conv(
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
fn emit_float_conv(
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
fn emit_boxed_int_or_counter(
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
fn emit_scan_counter(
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
fn emit_boxed_int_conv(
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
fn emit_scan_charset(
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
fn parse_charset_bitmap(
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
fn emit_meta_format_subst(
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
fn emit_format_arg_spec(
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
fn build_sub_format6_arg_ty(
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
fn emit_callback_conv(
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
fn find_delimited_format_close(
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
fn fmt_err(source_map: &SourceMap, span: SourceSpan, reason: impl Into<String>) -> OlangError {
    let loc = source_map.resolve_offset(span.start());
    OlangError::FormatStringInvalid {
        file: loc.file,
        line: loc.line.get(),
        column: loc.column.get(),
        reason: reason.into(),
    }
}
