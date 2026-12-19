// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Complete UTF-8 OCaml 5.5.2 lexical analyzer and `-dump-tokens` formatter.

use std::fmt::Write as _;
use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_types::{
    OcamlStandard,
    compiler::{
        LabelIdent, LowerIdent, OperatorIdent, PolyVarName, UpperIdent, is_ocaml_ident_continue,
        is_ocaml_lower_start,
    },
    span::{ByteOffset, SourceSpan},
};

use crate::{
    preprocess::{PreprocessConfig, preprocess_source},
    source_map::SourceMap,
};

/// Reserved keywords in OCaml 5.5.2 (including OCaml 5.3 `effect`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keyword {
    /// `and`
    And,
    /// `as`
    As,
    /// `assert`
    Assert,
    /// `asr`
    Asr,
    /// `begin`
    Begin,
    /// `class`
    Class,
    /// `constraint`
    Constraint,
    /// `do`
    Do,
    /// `done`
    Done,
    /// `downto`
    Downto,
    /// `effect` (OCaml 5.3+)
    Effect,
    /// `else`
    Else,
    /// `end`
    End,
    /// `exception`
    Exception,
    /// `external`
    External,
    /// `false`
    False,
    /// `for`
    For,
    /// `fun`
    Fun,
    /// `function`
    Function,
    /// `functor`
    Functor,
    /// `if`
    If,
    /// `in`
    In,
    /// `include`
    Include,
    /// `inherit`
    Inherit,
    /// `initializer`
    Initializer,
    /// `land`
    Land,
    /// `lazy`
    Lazy,
    /// `let`
    Let,
    /// `lor`
    Lor,
    /// `lsl`
    Lsl,
    /// `lsr`
    Lsr,
    /// `lxor`
    Lxor,
    /// `match`
    Match,
    /// `method`
    Method,
    /// `mod`
    Mod,
    /// `module`
    Module,
    /// `mutable`
    Mutable,
    /// `new`
    New,
    /// `nonrec`
    Nonrec,
    /// `object`
    Object,
    /// `of`
    Of,
    /// `open`
    Open,
    /// `or`
    Or,
    /// `private`
    Private,
    /// `rec`
    Rec,
    /// `sig`
    Sig,
    /// `struct`
    Struct,
    /// `then`
    Then,
    /// `to`
    To,
    /// `true`
    True,
    /// `try`
    Try,
    /// `type`
    Type,
    /// `val`
    Val,
    /// `virtual`
    Virtual,
    /// `when`
    When,
    /// `while`
    While,
    /// `with`
    With,
}

impl Keyword {
    /// Classifies an identifier slice as a reserved OCaml 5.5.2 [`Keyword`], if applicable.
    ///
    /// # Arguments
    /// * `word` - Candidate identifier text.
    ///
    /// # Returns
    /// `Some(Keyword)` if `word` is reserved, or `None` for ordinary identifiers.
    #[must_use]
    pub fn from_ident(word: &str) -> Option<Self> {
        match word {
            "and" => Some(Self::And),
            "as" => Some(Self::As),
            "assert" => Some(Self::Assert),
            "asr" => Some(Self::Asr),
            "begin" => Some(Self::Begin),
            "class" => Some(Self::Class),
            "constraint" => Some(Self::Constraint),
            "do" => Some(Self::Do),
            "done" => Some(Self::Done),
            "downto" => Some(Self::Downto),
            "effect" => Some(Self::Effect),
            "else" => Some(Self::Else),
            "end" => Some(Self::End),
            "exception" => Some(Self::Exception),
            "external" => Some(Self::External),
            "false" => Some(Self::False),
            "for" => Some(Self::For),
            "fun" => Some(Self::Fun),
            "function" => Some(Self::Function),
            "functor" => Some(Self::Functor),
            "if" => Some(Self::If),
            "in" => Some(Self::In),
            "include" => Some(Self::Include),
            "inherit" => Some(Self::Inherit),
            "initializer" => Some(Self::Initializer),
            "land" => Some(Self::Land),
            "lazy" => Some(Self::Lazy),
            "let" => Some(Self::Let),
            "lor" => Some(Self::Lor),
            "lsl" => Some(Self::Lsl),
            "lsr" => Some(Self::Lsr),
            "lxor" => Some(Self::Lxor),
            "match" => Some(Self::Match),
            "method" => Some(Self::Method),
            "mod" => Some(Self::Mod),
            "module" => Some(Self::Module),
            "mutable" => Some(Self::Mutable),
            "new" => Some(Self::New),
            "nonrec" => Some(Self::Nonrec),
            "object" => Some(Self::Object),
            "of" => Some(Self::Of),
            "open" => Some(Self::Open),
            "or" => Some(Self::Or),
            "private" => Some(Self::Private),
            "rec" => Some(Self::Rec),
            "sig" => Some(Self::Sig),
            "struct" => Some(Self::Struct),
            "then" => Some(Self::Then),
            "to" => Some(Self::To),
            "true" => Some(Self::True),
            "try" => Some(Self::Try),
            "type" => Some(Self::Type),
            "val" => Some(Self::Val),
            "virtual" => Some(Self::Virtual),
            "when" => Some(Self::When),
            "while" => Some(Self::While),
            "with" => Some(Self::With),
            _ => None,
        }
    }

    /// Returns the exact lowercase OCaml surface keyword text.
    ///
    /// # Returns
    /// Static keyword `&str`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::And => "and",
            Self::As => "as",
            Self::Assert => "assert",
            Self::Asr => "asr",
            Self::Begin => "begin",
            Self::Class => "class",
            Self::Constraint => "constraint",
            Self::Do => "do",
            Self::Done => "done",
            Self::Downto => "downto",
            Self::Effect => "effect",
            Self::Else => "else",
            Self::End => "end",
            Self::Exception => "exception",
            Self::External => "external",
            Self::False => "false",
            Self::For => "for",
            Self::Fun => "fun",
            Self::Function => "function",
            Self::Functor => "functor",
            Self::If => "if",
            Self::In => "in",
            Self::Include => "include",
            Self::Inherit => "inherit",
            Self::Initializer => "initializer",
            Self::Land => "land",
            Self::Lazy => "lazy",
            Self::Let => "let",
            Self::Lor => "lor",
            Self::Lsl => "lsl",
            Self::Lsr => "lsr",
            Self::Lxor => "lxor",
            Self::Match => "match",
            Self::Method => "method",
            Self::Mod => "mod",
            Self::Module => "module",
            Self::Mutable => "mutable",
            Self::New => "new",
            Self::Nonrec => "nonrec",
            Self::Object => "object",
            Self::Of => "of",
            Self::Open => "open",
            Self::Or => "or",
            Self::Private => "private",
            Self::Rec => "rec",
            Self::Sig => "sig",
            Self::Struct => "struct",
            Self::Then => "then",
            Self::To => "to",
            Self::True => "true",
            Self::Try => "try",
            Self::Type => "type",
            Self::Val => "val",
            Self::Virtual => "virtual",
            Self::When => "when",
            Self::While => "while",
            Self::With => "with",
        }
    }
}

/// Width/boxing suffix on an OCaml integer literal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntSuffix {
    /// Unboxed 63-bit tagged `int` (no suffix).
    Int63,
    /// Boxed 32-bit `int32` (`l` suffix).
    Int32,
    /// Boxed 64-bit `int64` (`L` suffix).
    Int64,
    /// Boxed word-sized `nativeint` (`n` suffix).
    NativeInt,
}

/// Lexical token kinds emitted by the clean-room OCaml 5.5.2 tokenizer.
#[derive(Clone, Debug)]
pub enum TokenKind {
    /// Reserved OCaml 5.5.2 keyword.
    Keyword(Keyword),
    /// Lowercase value/type/method identifier (including UTF-8 5.3 identifiers).
    Lower(LowerIdent),
    /// Uppercase constructor/module/functor identifier.
    Upper(UpperIdent),
    /// Wildcard `_`.
    Underscore,
    /// Labeled argument prefix `~lbl:`.
    TildeLabel(LabelIdent),
    /// Punned labeled argument/tuple slot `~lbl`.
    TildePun(LabelIdent),
    /// Optional argument prefix `?lbl:`.
    OptLabel(LabelIdent),
    /// Punned optional argument `?lbl`.
    OptPun(LabelIdent),
    /// Polymorphic variant backtick tag `` `Tag ``.
    BacktickTag(PolyVarName),
    /// Type variable `'a` or `'_`.
    TypeVar(String),
    /// Integer literal digits (preserving base/separators before sign resolution) + suffix.
    IntLit(String, IntSuffix),
    /// Decimal or hexadecimal IEEE-754 floating-point literal text.
    FloatLit(String),
    /// 8-bit OCaml `char` byte literal (`0..=255`).
    CharLit(u8),
    /// Decoded OCaml `string` byte sequence (supporting raw `\xFF` bytes and UTF-8 `\u{...}`).
    StringLit(Vec<u8>),
    /// Delimited raw string `{delim|body|delim}` storing `(delim, body)`.
    RawStringLit(String, String),
    /// Monadic/applicative binding operator (`let*`, `let+`, `and*`, `and+`).
    LetOp(String),
    /// Prefix symbolic operator (`!x`, `~-`, `?+`).
    PrefixOp(OperatorIdent),
    /// Infix symbolic operator (`+`, `*.`, `!=`, `|+>`, `@@`, `|>`).
    InfixOp(OperatorIdent),
    /// `(`
    LParen,
    /// `)`
    RParen,
    /// `[`
    LBracket,
    /// `]`
    RBracket,
    /// `{`
    LBrace,
    /// `}`
    RBrace,
    /// `[|`
    LArray,
    /// `|]`
    RArray,
    /// `{<`
    LObjCopy,
    /// `>}`
    RObjCopy,
    /// `[>`
    LBracketGt,
    /// `[<`
    LBracketLt,
    /// `[@`
    LBracketAt,
    /// `[@@`
    LBracketAtAt,
    /// `[@@@`
    LBracketAtAtAt,
    /// `[%`
    LBracketPercent,
    /// `[%%`
    LBracketPercentPercent,
    /// `,`
    Comma,
    /// `;`
    Semi,
    /// `;;`
    SemiSemi,
    /// `:`
    Colon,
    /// `::`
    ColonColon,
    /// `:=`
    ColonEqual,
    /// `:>`
    Coerce,
    /// `+=`
    PlusEqual,
    /// `=`
    Equal,
    /// `|`
    Pipe,
    /// `->`
    Arrow,
    /// `<-`
    LeftArrow,
    /// `.`
    Dot,
    /// `..`
    DotDot,
    /// `#`
    Hash,
    /// `?`
    Question,
    /// `~`
    Tilde,
    /// `'` (standalone quote)
    Quote,
    /// End of source file.
    Eof,
}

impl TokenKind {
    /// Formats a canonical single-line summary of this [`TokenKind`] for `olang-fc1 -dump-tokens`.
    ///
    /// # Returns
    /// Deterministic textual representation of the token kind and payload.
    #[must_use]
    pub fn canonical_summary(&self) -> String {
        match self {
            Self::Keyword(kw) => format!("KW({})", kw.as_str()),
            Self::Lower(id) => format!("IDENT({})", id.as_str()),
            Self::Upper(id) => format!("UIDENT({})", id.as_str()),
            Self::Underscore => String::from("UNDERSCORE"),
            Self::TildeLabel(lbl) => format!("LABEL(~{}:)", lbl.as_str()),
            Self::TildePun(lbl) => format!("LABEL_PUN(~{})", lbl.as_str()),
            Self::OptLabel(lbl) => format!("OPTLABEL(?{}:)", lbl.as_str()),
            Self::OptPun(lbl) => format!("OPTLABEL_PUN(?{})", lbl.as_str()),
            Self::BacktickTag(tag) => format!("POLY_TAG(`{})", tag.as_str()),
            Self::TypeVar(tv) => format!("TYVAR('{tv})"),
            Self::IntLit(raw, suffix) => {
                let suf = match suffix {
                    IntSuffix::Int63 => "",
                    IntSuffix::Int32 => "l",
                    IntSuffix::Int64 => "L",
                    IntSuffix::NativeInt => "n",
                };
                format!("INT({raw}{suf})")
            }
            Self::FloatLit(raw) => format!("FLOAT({raw})"),
            Self::CharLit(byte) => format!("CHAR(0x{byte:02x})"),
            Self::StringLit(bytes) => format!("STRING(len={})", bytes.len()),
            Self::RawStringLit(delim, body) => {
                format!("RAW_STRING(delim={delim},len={})", body.len())
            }
            Self::LetOp(op) => format!("LETOP({op})"),
            Self::PrefixOp(op) => format!("PREFIX_OP({})", op.as_str()),
            Self::InfixOp(op) => format!("INFIX_OP({})", op.as_str()),
            Self::LParen => String::from("LPAREN"),
            Self::RParen => String::from("RPAREN"),
            Self::LBracket => String::from("LBRACKET"),
            Self::RBracket => String::from("RBRACKET"),
            Self::LBrace => String::from("LBRACE"),
            Self::RBrace => String::from("RBRACE"),
            Self::LArray => String::from("LARRAY"),
            Self::RArray => String::from("RARRAY"),
            Self::LObjCopy => String::from("LOBJCOPY"),
            Self::RObjCopy => String::from("ROBJCOPY"),
            Self::LBracketGt => String::from("LBRACKET_GT"),
            Self::LBracketLt => String::from("LBRACKET_LT"),
            Self::LBracketAt => String::from("ATTR_AT"),
            Self::LBracketAtAt => String::from("ATTR_ATAT"),
            Self::LBracketAtAtAt => String::from("ATTR_ATATAT"),
            Self::LBracketPercent => String::from("EXT_PCT"),
            Self::LBracketPercentPercent => String::from("EXT_PCTPCT"),
            Self::Comma => String::from("COMMA"),
            Self::Semi => String::from("SEMI"),
            Self::SemiSemi => String::from("SEMISEMI"),
            Self::Colon => String::from("COLON"),
            Self::ColonColon => String::from("COLONCOLON"),
            Self::ColonEqual => String::from("COLONEQUAL"),
            Self::Coerce => String::from("COERCE"),
            Self::PlusEqual => String::from("PLUSEQUAL"),
            Self::Equal => String::from("EQUAL"),
            Self::Pipe => String::from("PIPE"),
            Self::Arrow => String::from("ARROW"),
            Self::LeftArrow => String::from("LARROW"),
            Self::Dot => String::from("DOT"),
            Self::DotDot => String::from("DOTDOT"),
            Self::Hash => String::from("HASH"),
            Self::Question => String::from("QUESTION"),
            Self::Tilde => String::from("TILDE"),
            Self::Quote => String::from("QUOTE"),
            Self::Eof => String::from("EOF"),
        }
    }
}

/// Positioned OCaml 5.5.2 token pairing a [`TokenKind`] with its [`SourceSpan`].
#[derive(Clone, Debug)]
pub struct Token {
    /// Classified lexical kind and payload.
    pub kind: TokenKind,
    /// Half-open byte span `[start, end)` in the preprocessed source buffer.
    pub span: SourceSpan,
}

/// Positioned OCaml `(* ... *)` or `(** ... *)` block comment captured during tokenization.
#[derive(Clone, Debug)]
pub struct Comment {
    /// Exact comment text including outer `(*` and `*)` delimiters.
    pub text: String,
    /// Half-open byte span `[start, end)` in the preprocessed source buffer.
    pub span: SourceSpan,
}

/// Reports whether `ch` belongs to OCaml's symbolic operator character class.
///
/// # Arguments
/// * `ch` - Candidate character.
///
/// # Returns
/// `true` if `ch` is in `"!$&*+-./:<=>?@^|~%#"`.
fn is_operator_char(ch: char) -> bool {
    "!$&*+-./:<=>?@^|~%#".contains(ch)
}

/// Reports whether `ch` may immediately follow `let` or `and` to form a binding operator (`let*`, `and+`).
///
/// # Arguments
/// * `ch` - Candidate operator character.
///
/// # Returns
/// `true` if `ch` is a valid OCaml `letop` lead character.
fn is_letop_lead(ch: char) -> bool {
    "$&*+-/<=>@^|".contains(ch)
}

/// Constructs an [`OlangError::Lexical`] resolved at `byte_idx` via `source_map`.
///
/// # Arguments
/// * `source_map` - [`SourceMap`] resolving `byte_idx` to logical coordinates.
/// * `byte_idx` - 0-based byte offset where the error began.
/// * `message` - Diagnostic message.
///
/// # Returns
/// Populated [`OlangError::Lexical`].
fn lex_err(source_map: &SourceMap, byte_idx: usize, message: impl Into<String>) -> OlangError {
    let loc = source_map.resolve_offset(ByteOffset::new(byte_idx));
    OlangError::Lexical {
        file: loc.file,
        line: loc.line.get(),
        column: loc.column.get(),
        message: message.into(),
    }
}

/// Builds a [`Token`] spanning `[start, end)`.
///
/// # Arguments
/// * `kind` - [`TokenKind`] payload.
/// * `start` - Inclusive starting byte offset.
/// * `end` - Exclusive ending byte offset (`>= start`).
///
/// # Returns
/// Positioned [`Token`].
const fn tok(kind: TokenKind, start: usize, end: usize) -> Token {
    Token {
        kind,
        span: SourceSpan::from_ordered(ByteOffset::new(start), end.saturating_sub(start)),
    }
}

/// Scans a raw-string delimiter tag (`[a-z_]` and UTF-8 lowercase identifier start chars) starting at `delim_start`.
///
/// # Arguments
/// * `source` - Preprocessed UTF-8 source text.
/// * `delim_start` - Starting byte index of the delimiter tag.
///
/// # Returns
/// Exclusive end byte index of the delimiter tag.
fn scan_raw_string_delim(source: &str, delim_start: usize) -> usize {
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
fn find_raw_string_end(source: &str, pipe_idx: usize, delim: &str) -> Option<(String, usize)> {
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
fn skip_string_in_comment(bytes: &[u8], quote_idx: usize) -> usize {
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
fn skip_brace_in_comment(source: &str, brace_idx: usize) -> Option<usize> {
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
fn skip_quote_in_comment(bytes: &[u8], quote_idx: usize) -> usize {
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
fn try_skip_comment_lexical(source: &str, open_idx: usize) -> Option<usize> {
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
/// Returns [`OlangError::Lexical`] if EOF is reached before the comment or an interior string literal closes.
fn skip_nested_comment(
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
/// Returns [`OlangError::Lexical`] if the escape sequence is unknown, truncated, or out of `0..=255`.
fn decode_byte_escape(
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
/// Returns [`OlangError::Lexical`] on missing braces, invalid hex digits, or surrogate/out-of-range codepoints.
fn decode_unicode_string_escape(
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
/// Returns [`OlangError::Lexical`] on unterminated strings or invalid escape sequences.
fn lex_double_quoted_string(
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
/// Returns [`OlangError::Lexical`] if a matched `{delim|` raw string reaches EOF without `|delim}`.
fn try_lex_raw_string(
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
/// Returns [`OlangError::Lexical`] on missing extension name, missing `|`, or unterminated body.
fn lex_quoted_extension(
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
const fn is_continued_primed_tyvar(first: u8, after_second_quote: Option<u8>) -> bool {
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
/// Returns [`OlangError::Lexical`] on malformed character escapes or multi-byte character literals.
fn lex_single_quote(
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
fn parse_int_suffix(bytes: &[u8], cursor: usize) -> (IntSuffix, usize) {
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
/// Returns [`OlangError::Lexical`] on missing base digits or truncated float exponents.
fn lex_number(source: &str, start: usize, source_map: &SourceMap) -> OlangResult<(Token, usize)> {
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
/// Returns [`OlangError::Lexical`] if no hex digits follow `0x` or `p`/`P` exponent is truncated.
fn lex_hex_number(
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
/// Returns [`OlangError::Lexical`] if no decimal digit appears in the exponent.
fn consume_float_exponent(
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
/// Returns [`OlangError::Lexical`] if no valid digit follows the two-byte base prefix.
fn lex_prefixed_int(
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

/// Scans an identifier continuation run starting at `start` (where `first` was already decoded).
///
/// # Arguments
/// * `source` - Preprocessed UTF-8 source text.
/// * `start` - Start byte index of `first`.
/// * `first_len` - UTF-8 byte length of `first`.
///
/// # Returns
/// Exclusive end byte index of the identifier run.
fn scan_ident_end(source: &str, start: usize, first_len: usize) -> usize {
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
fn try_lex_label(source: &str, start: usize, is_optional: bool) -> Option<(Token, usize)> {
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
fn scan_operator_end(source: &str, start: usize) -> usize {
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
fn lex_left_bracket(bytes: &[u8], idx: usize) -> (Token, usize) {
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
fn lex_ident_or_keyword(source: &str, idx: usize, first: char) -> (Token, usize) {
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
/// Returns [`OlangError::Lexical`] if `first` is not a valid OCaml operator symbol.
fn lex_symbolic_operator(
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
fn lex_colon_token(bytes: &[u8], idx: usize) -> (Token, usize) {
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
/// Returns [`OlangError::Lexical`] on malformed literals, tags, or unrecognized characters.
fn lex_next_token(source: &str, idx: usize, source_map: &SourceMap) -> OlangResult<(Token, usize)> {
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
/// Returns [`OlangError::Lexical`] only if operator construction fails.
fn lex_tilde_or_question(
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
/// Returns [`OlangError::Lexical`] if no valid tag identifier follows `` ` ``.
fn lex_backtick_tag(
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

/// Tokenizes `raw_source` (running [`preprocess_source`] first) into an ordered [`Token`] stream,
/// captured [`Comment`] list, and [`SourceMap`].
///
/// # Arguments
/// * `file` - Source `.ml` or `.mli` path.
/// * `raw_source` - UTF-8 source contents.
///
/// # Returns
/// Triple `(tokens, comments, source_map)`.
///
/// # Errors
/// Returns [`OlangError::Preprocess`] or [`OlangError::Lexical`] on malformed `#line` directives or tokens.
pub fn tokenize_with_comments(
    file: &Path,
    raw_source: &str,
) -> OlangResult<(Vec<Token>, Vec<Comment>, SourceMap)> {
    let prep = preprocess_source(file, raw_source, &PreprocessConfig::default(), None)?;
    let source = prep.text.as_str();
    let bytes = source.as_bytes();
    let source_map = prep.source_map;

    let mut tokens = Vec::new();
    let mut comments = Vec::new();
    let mut idx: usize = 0;
    let mut at_line_start = true;

    while idx < bytes.len() {
        let b = bytes.get(idx).copied().unwrap_or(0);
        if b == 0x0A {
            at_line_start = true;
            idx = idx.saturating_add(1);
            continue;
        }
        if at_line_start
            && (bytes.get(idx..idx.saturating_add(2)) == Some(b"# ")
                || bytes.get(idx..idx.saturating_add(2)) == Some(b"#\t"))
        {
            while idx < bytes.len() && bytes.get(idx) != Some(&0x0A) {
                idx = idx.saturating_add(1);
            }
            continue;
        }
        at_line_start = false;

        if matches!(b, b' ' | b'\t' | 0x0C) {
            idx = idx.saturating_add(1);
            continue;
        }
        if bytes.get(idx..idx.saturating_add(2)) == Some(b"(*") {
            let end_idx = skip_nested_comment(source, idx, &source_map)?;
            let text = source.get(idx..end_idx).unwrap_or_default().to_owned();
            comments.push(Comment {
                text,
                span: SourceSpan::from_ordered(ByteOffset::new(idx), end_idx.saturating_sub(idx)),
            });
            idx = end_idx;
            continue;
        }
        if bytes.get(idx..idx.saturating_add(2)) == Some(b"{%") {
            idx = lex_quoted_extension(source, idx, &mut tokens, &source_map)?;
            continue;
        }

        let (token, next_idx) = lex_next_token(source, idx, &source_map)?;
        tokens.push(token);
        idx = next_idx;
    }

    tokens.push(tok(TokenKind::Eof, bytes.len(), bytes.len()));
    Ok((tokens, comments, source_map))
}

/// Tokenizes `raw_source` (running [`preprocess_source`] first) into an ordered [`Token`] stream ending with [`TokenKind::Eof`].
///
/// # Arguments
/// * `file` - Source `.ml` or `.mli` path.
/// * `raw_source` - UTF-8 source contents.
///
/// # Returns
/// Pair `(tokens, source_map)`.
///
/// # Errors
/// Returns [`OlangError::Preprocess`] or [`OlangError::Lexical`] on malformed `#line` directives or tokens.
pub fn tokenize(file: &Path, raw_source: &str) -> OlangResult<(Vec<Token>, SourceMap)> {
    tokenize_with_comments(file, raw_source).map(|(tokens, _, source_map)| (tokens, source_map))
}

/// Tokenizes `raw_source` and renders a canonical multi-line token stream for `olang-fc1 -dump-tokens`.
///
/// # Arguments
/// * `file` - Source `.ml` or `.mli` path.
/// * `raw_source` - UTF-8 source contents.
///
/// # Returns
/// Multi-line formatted token dump (`<file>:<line>:<col> <KIND>`).
///
/// # Errors
/// Returns [`OlangError::Preprocess`] or [`OlangError::Lexical`] on invalid `#line` directives or tokens.
pub fn tokenize_and_format(file: &Path, raw_source: &str) -> OlangResult<String> {
    let (tokens, source_map) = tokenize(file, raw_source)?;
    let mut out = String::new();
    for token in &tokens {
        let loc = source_map.resolve_offset(token.span.start());
        let _ = writeln!(
            out,
            "{}:{}:{} {}",
            loc.file.display(),
            loc.line.get(),
            loc.column.get(),
            token.kind.canonical_summary()
        );
    }
    Ok(out)
}

/// Extracts the identifier or label text from a [`TokenKind`], if `kind` carries a user-written identifier.
///
/// # Arguments
/// * `kind` - Inspected [`TokenKind`].
///
/// # Returns
/// `Some(ident_str)` for identifiers, labels, backtick tags, and type variables; `None` otherwise.
fn token_ident_text(kind: &TokenKind) -> Option<&str> {
    match kind {
        TokenKind::Lower(id) => Some(id.as_str()),
        TokenKind::Upper(id) => Some(id.as_str()),
        TokenKind::TildeLabel(lbl)
        | TokenKind::TildePun(lbl)
        | TokenKind::OptLabel(lbl)
        | TokenKind::OptPun(lbl) => Some(lbl.as_str()),
        TokenKind::BacktickTag(tag) => Some(tag.as_str()),
        TokenKind::TypeVar(tv) => Some(tv.as_str()),
        TokenKind::Keyword(_)
        | TokenKind::Underscore
        | TokenKind::IntLit(_, _)
        | TokenKind::FloatLit(_)
        | TokenKind::CharLit(_)
        | TokenKind::StringLit(_)
        | TokenKind::RawStringLit(_, _)
        | TokenKind::LetOp(_)
        | TokenKind::PrefixOp(_)
        | TokenKind::InfixOp(_)
        | TokenKind::LParen
        | TokenKind::RParen
        | TokenKind::LBracket
        | TokenKind::RBracket
        | TokenKind::LBrace
        | TokenKind::RBrace
        | TokenKind::LArray
        | TokenKind::RArray
        | TokenKind::LObjCopy
        | TokenKind::RObjCopy
        | TokenKind::LBracketGt
        | TokenKind::LBracketLt
        | TokenKind::LBracketAt
        | TokenKind::LBracketAtAt
        | TokenKind::LBracketAtAtAt
        | TokenKind::LBracketPercent
        | TokenKind::LBracketPercentPercent
        | TokenKind::Comma
        | TokenKind::Semi
        | TokenKind::SemiSemi
        | TokenKind::Colon
        | TokenKind::ColonColon
        | TokenKind::ColonEqual
        | TokenKind::Coerce
        | TokenKind::PlusEqual
        | TokenKind::Equal
        | TokenKind::Pipe
        | TokenKind::Arrow
        | TokenKind::LeftArrow
        | TokenKind::Dot
        | TokenKind::DotDot
        | TokenKind::Hash
        | TokenKind::Question
        | TokenKind::Tilde
        | TokenKind::Quote
        | TokenKind::Eof => None,
    }
}

/// Validates a tokenized [`Token`] stream against `standard`, rejecting OCaml 5.3 UTF-8 extended
/// identifiers when `standard < OcamlStandard::V5_3`.
///
/// # Arguments
/// * `tokens` - Lexical [`Token`] stream.
/// * `source_map` - [`SourceMap`] resolving byte spans to `(file, line, column)`.
/// * `standard` - Active target [`OcamlStandard`].
///
/// # Errors
/// Returns [`OlangError::UnsupportedOcamlStandard`] if a non-ASCII identifier token is encountered prior to `V5_3`.
pub fn validate_tokens_for_standard(
    tokens: &[Token],
    source_map: &SourceMap,
    standard: OcamlStandard,
) -> OlangResult<()> {
    if standard.supports(OcamlStandard::V5_3) {
        return Ok(());
    }
    for tok_item in tokens {
        if let Some(ident) = token_ident_text(&tok_item.kind)
            && !ident.is_ascii()
        {
            let loc = source_map.resolve_offset(tok_item.span.start());
            return Err(OlangError::UnsupportedOcamlStandard {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                feature: format!("UTF-8 extended identifier '{ident}'"),
                required_standard: OcamlStandard::V5_3.as_token(),
                active_standard: standard.as_token(),
            });
        }
    }
    Ok(())
}
