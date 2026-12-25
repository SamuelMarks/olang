// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Complete UTF-8 OCaml 5.5.2 lexical analyzer and `-dump-tokens` formatter.

use std::fmt::Write as _;
use std::path::Path;

/// UTF-8 identifier, label, operator, and punctuation token scanners.
mod idents_and_ops;
/// Nested comment, raw string, character/string escape, and numeric literal scanners.
mod literals_and_comments;

use crate::{
    preprocess::{PreprocessConfig, preprocess_source},
    source_map::SourceMap,
};
use idents_and_ops::lex_next_token;
use literals_and_comments::{lex_quoted_extension, skip_nested_comment};
use olang_error::{OlangError, OlangResult};
use olang_types::OcamlStandard;
use olang_types::compiler::{LabelIdent, LowerIdent, OperatorIdent, PolyVarName, UpperIdent};
use olang_types::span::{ByteOffset, SourceSpan};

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
pub(super) fn is_operator_char(ch: char) -> bool {
    "!$&*+-./:<=>?@^|~%#".contains(ch)
}

/// Reports whether `ch` may immediately follow `let` or `and` to form a binding operator (`let*`, `and+`).
///
/// # Arguments
/// * `ch` - Candidate operator character.
///
/// # Returns
/// `true` if `ch` is a valid OCaml `letop` lead character.
pub(super) fn is_letop_lead(ch: char) -> bool {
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
pub(super) fn lex_err(
    source_map: &SourceMap,
    byte_idx: usize,
    message: impl Into<String>,
) -> OlangError {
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
pub(super) const fn tok(kind: TokenKind, start: usize, end: usize) -> Token {
    Token {
        kind,
        span: SourceSpan::from_ordered(ByteOffset::new(start), end.saturating_sub(start)),
    }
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
