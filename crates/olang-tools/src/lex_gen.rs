// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room OCaml 5.5 lexer generator (`olang-lex`).
//!
//! Parses `.mll` lexer specifications (`{ header }`, `let name = regexp`, `rule entry args = parse`
//! / `shortest`, character classes, `+`, `*`, `?`, `|`, `"lit"`, `eof`, `as ident`, `{ trailer }`)
//! and compiles them via Thompson NFA and powerset DFA construction into deterministic OCaml source
//! operating over `Lexing.lexbuf` with `# <line> "<file.mll>"` line directives.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::path::Path;

use olang_error::{OlangError, OlangResult};

/// Alphabet symbol representing end-of-input (`eof`) in DFA transitions (`0..=255` are byte values).
const EOF_SYM: u16 = 256;

/// Matching strategy of an `.mll` `rule` entrypoint (`parse` vs `shortest`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LexRuleMode {
    /// Greedy longest-match tokenization (`parse`).
    Longest,
    /// Non-greedy shortest-match tokenization (`shortest`).
    Shortest,
}

/// Parsed regular expression inside an `.mll` specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LexRegex {
    /// Empty epsilon match (`""`).
    Empty,
    /// End-of-file sentinel (`eof`).
    Eof,
    /// Byte character class (`true` for each matched byte in `0..256`).
    CharSet(Vec<bool>),
    /// Sequential concatenation `r1 r2`.
    Seq(Box<Self>, Box<Self>),
    /// Disjunctive alternation `r1 | r2`.
    Alt(Box<Self>, Box<Self>),
    /// Kleene closure `r*`.
    Star(Box<Self>),
    /// Positive closure `r+`.
    Plus(Box<Self>),
    /// Optional match `r?`.
    Opt(Box<Self>),
    /// Sub-lexeme capture `(r as ident)`.
    Bind {
        /// Captured sub-expression.
        inner: Box<Self>,
        /// Bound OCaml variable name.
        ident: String,
        /// `true` when `inner` matches exactly one byte (`ident : char`), `false` for `string`.
        single_char: bool,
    },
}

/// Single `| pattern { action }` clause inside a [`LexRule`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LexClause {
    /// Expanded regular-expression pattern.
    pub pattern: LexRegex,
    /// 1-based line number of `{ action }` in the `.mll` file.
    pub action_line: usize,
    /// Raw OCaml semantic action text inside `{ ... }`.
    pub action_code: String,
}

/// Single `rule name args = parse|shortest ...` entrypoint in a [`LexSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LexRule {
    /// Entrypoint function identifier.
    pub name: String,
    /// Extra formal parameter identifiers preceding `lexbuf`.
    pub args: Vec<String>,
    /// Longest-match (`parse`) vs shortest-match (`shortest`) mode.
    pub mode: LexRuleMode,
    /// Ordered pattern/action clauses (tie-broken by earliest index).
    pub clauses: Vec<LexClause>,
}

/// Complete parsed `.mll` lexer specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LexSpec {
    /// Optional `(start_line, ocaml_code)` header block `{ ... }`.
    pub header: Option<(usize, String)>,
    /// Named `let ident = regexp` definitions in declaration order.
    pub definitions: Vec<(String, LexRegex)>,
    /// Mutually recursive `rule ... and ...` lexer entrypoints.
    pub rules: Vec<LexRule>,
    /// Optional `(start_line, ocaml_code)` trailer block `{ ... }`.
    pub trailer: Option<(usize, String)>,
}

/// Constructs an [`OlangError::ToolGeneration`] diagnostic for `olang-lex`.
///
/// # Arguments
/// * `path` - `.mll` source path.
/// * `line` - 1-based line number.
/// * `column` - 1-based column number.
/// * `reason` - Detailed error description.
///
/// # Returns
/// Populated [`OlangError::ToolGeneration`].
fn lex_err(path: &Path, line: usize, column: usize, reason: impl Into<String>) -> OlangError {
    OlangError::ToolGeneration {
        tool: "olang-lex",
        path: path.to_path_buf(),
        line,
        column,
        reason: reason.into(),
    }
}

/// Parses an `.mll` specification and generates deterministic OCaml 5.5 lexer source code.
///
/// # Arguments
/// * `mll_path` - Logical `.mll` path emitted in `# <line> "<file.mll>"` directives.
/// * `source` - UTF-8 `.mll` specification text.
///
/// # Returns
/// Valid OCaml `.ml` implementation source string.
///
/// # Errors
/// Returns [`OlangError::ToolGeneration`] on malformed `.mll` syntax or unbound regexp names.
pub fn compile_mll_to_ocaml(mll_path: &Path, source: &str) -> OlangResult<String> {
    let spec = parse_mll_spec(mll_path, source)?;
    Ok(generate_ocaml_lexer(mll_path, &spec))
}

/// Parses an `.mll` lexer specification into a [`LexSpec`].
///
/// # Arguments
/// * `mll_path` - Path for error diagnostics.
/// * `source` - Raw UTF-8 `.mll` text.
///
/// # Returns
/// Validated [`LexSpec`].
///
/// # Errors
/// Returns [`OlangError::ToolGeneration`] on syntax errors, unclosed blocks, or empty rules.
pub fn parse_mll_spec(mll_path: &Path, source: &str) -> OlangResult<LexSpec> {
    let mut p = MllParser::new(mll_path, source);
    p.skip_ws_and_comments()?;
    let header = if p.peek_byte() == Some(b'{') {
        Some(p.parse_braced_code()?)
    } else {
        None
    };

    let mut defs_map = BTreeMap::new();
    let mut definitions = Vec::new();
    loop {
        p.skip_ws_and_comments()?;
        if !p.consume_keyword("let") {
            break;
        }
        p.skip_ws_and_comments()?;
        let name = p.parse_ident()?;
        p.skip_ws_and_comments()?;
        p.expect_byte(b'=')?;
        let regex = p.parse_regex(&defs_map)?;
        defs_map.insert(name.clone(), regex.clone());
        definitions.push((name, regex));
    }

    p.skip_ws_and_comments()?;
    if !p.consume_keyword("rule") {
        return Err(p.err("expected 'rule' declaration in .mll specification"));
    }
    let mut rules = Vec::new();
    loop {
        rules.push(p.parse_single_rule(&defs_map)?);
        p.skip_ws_and_comments()?;
        if !p.consume_keyword("and") {
            break;
        }
    }

    p.skip_ws_and_comments()?;
    let trailer = if p.peek_byte() == Some(b'{') {
        Some(p.parse_braced_code()?)
    } else {
        None
    };
    p.skip_ws_and_comments()?;
    if !p.is_eof() {
        return Err(p.err("unexpected trailing tokens after lexer specification"));
    }
    Ok(LexSpec {
        header,
        definitions,
        rules,
        trailer,
    })
}

/// Byte cursor with 1-based `(line, col)` tracking for `.mll` parsing.
struct MllParser<'a> {
    /// Input `.mll` path.
    path: &'a Path,
    /// Raw UTF-8 source text.
    src: &'a str,
    /// Byte slice view of `src`.
    bytes: &'a [u8],
    /// Current byte index.
    pos: usize,
    /// Current 1-based line number.
    line: usize,
    /// Current 1-based column number.
    col: usize,
}

impl<'a> MllParser<'a> {
    /// Creates a new [`MllParser`] at line `1`, column `1`.
    ///
    /// # Arguments
    /// * `path` - `.mll` path.
    /// * `src` - Source text.
    ///
    /// # Returns
    /// Initialized [`MllParser`].
    const fn new(path: &'a Path, src: &'a str) -> Self {
        Self {
            path,
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    /// Reports whether the cursor reached end-of-input.
    ///
    /// # Returns
    /// `true` at EOF.
    const fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    /// Peeks the current byte without advancing.
    ///
    /// # Returns
    /// `Some(byte)` or `None` at EOF.
    fn peek_byte(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    /// Peeks the byte at `self.pos + offset`.
    ///
    /// # Arguments
    /// * `offset` - Lookahead byte offset.
    ///
    /// # Returns
    /// `Some(byte)` or `None`.
    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos.saturating_add(offset)).copied()
    }

    /// Advances by one byte, updating `line` and `col`.
    ///
    /// # Returns
    /// Consumed byte if not at EOF.
    fn bump(&mut self) -> Option<u8> {
        let b = self.peek_byte()?;
        self.pos = self.pos.saturating_add(1);
        if b == b'\n' {
            self.line = self.line.saturating_add(1);
            self.col = 1;
        } else {
            self.col = self.col.saturating_add(1);
        }
        Some(b)
    }

    /// Creates a [`lex_err`] at the current cursor coordinates.
    ///
    /// # Arguments
    /// * `msg` - Error reason.
    ///
    /// # Returns
    /// [`OlangError::ToolGeneration`].
    fn err(&self, msg: impl Into<String>) -> OlangError {
        lex_err(self.path, self.line, self.col, msg)
    }

    /// Skips ASCII whitespace and nested `(* ... *)` OCaml comments.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on an unterminated `(*` comment.
    fn skip_ws_and_comments(&mut self) -> OlangResult<()> {
        loop {
            while let Some(b) = self.peek_byte()
                && b.is_ascii_whitespace()
            {
                let _ = self.bump();
            }
            if self.peek_byte() == Some(b'(') && self.peek_at(1) == Some(b'*') {
                let start_line = self.line;
                let start_col = self.col;
                let _ = self.bump();
                let _ = self.bump();
                let mut depth: usize = 1;
                while depth > 0 {
                    let Some(b) = self.bump() else {
                        return Err(lex_err(
                            self.path,
                            start_line,
                            start_col,
                            "unterminated (* ... *) comment",
                        ));
                    };
                    if b == b'(' && self.peek_byte() == Some(b'*') {
                        let _ = self.bump();
                        depth = depth.saturating_add(1);
                    } else if b == b'*' && self.peek_byte() == Some(b')') {
                        let _ = self.bump();
                        depth = depth.saturating_sub(1);
                    }
                }
            } else {
                break;
            }
        }
        Ok(())
    }

    /// Consumes exact identifier keyword `kw` if present at a word boundary.
    ///
    /// # Arguments
    /// * `kw` - Expected keyword (`"let"`, `"rule"`, `"parse"`, `"shortest"`, `"and"`, `"eof"`, `"as"`).
    ///
    /// # Returns
    /// `true` if `kw` was matched and consumed.
    fn consume_keyword(&mut self, kw: &str) -> bool {
        let rest = self.src.get(self.pos..).unwrap_or("");
        let Some(after) = rest.strip_prefix(kw) else {
            return false;
        };
        if after
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'\'')
        {
            return false;
        }
        for _ in 0..kw.len() {
            let _ = self.bump();
        }
        true
    }

    /// Expects and consumes a single ASCII punctuation byte `expected`.
    ///
    /// # Arguments
    /// * `expected` - Expected byte.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] if the next byte differs.
    fn expect_byte(&mut self, expected: u8) -> OlangResult<()> {
        if self.peek_byte() == Some(expected) {
            let _ = self.bump();
            Ok(())
        } else {
            Err(self.err(format!("expected '{}'", char::from(expected))))
        }
    }

    /// Parses a lowercase/underscore identifier (`[a-z_][a-zA-Z0-9_']*`).
    ///
    /// # Returns
    /// Identifier string.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] if no identifier starts at `self.pos`.
    fn parse_ident(&mut self) -> OlangResult<String> {
        let start = self.pos;
        let Some(first) = self.peek_byte() else {
            return Err(self.err("expected identifier, found EOF"));
        };
        if !(first.is_ascii_alphabetic() || first == b'_') {
            return Err(self.err("expected identifier"));
        }
        let _ = self.bump();
        while let Some(b) = self.peek_byte()
            && (b.is_ascii_alphanumeric() || b == b'_' || b == b'\'')
        {
            let _ = self.bump();
        }
        Ok(self.src.get(start..self.pos).unwrap_or("").to_owned())
    }

    /// Parses a balanced `{ ... }` OCaml code block (ignoring braces inside strings, chars, and comments).
    ///
    /// # Returns
    /// `(start_line, trimmed_code_body)`.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on unclosed `{`.
    fn parse_braced_code(&mut self) -> OlangResult<(usize, String)> {
        let open_line = self.line;
        let open_col = self.col;
        self.expect_byte(b'{')?;
        let body_start = self.pos;
        let mut depth: usize = 1;
        while depth > 0 {
            let Some(b) = self.bump() else {
                return Err(lex_err(
                    self.path,
                    open_line,
                    open_col,
                    "unclosed '{' action/header block",
                ));
            };
            match b {
                b'{' => depth = depth.saturating_add(1),
                b'}' => depth = depth.saturating_sub(1),
                b'"' => self.skip_double_quoted_in_code(open_line, open_col)?,
                b'(' if self.peek_byte() == Some(b'*') => {
                    let _ = self.bump();
                    self.skip_comment_body_in_code(open_line, open_col)?;
                }
                b'\'' => self.skip_char_lit_if_valid(),
                _ => {}
            }
        }
        let body_end = self.pos.saturating_sub(1);
        let code = self
            .src
            .get(body_start..body_end)
            .unwrap_or("")
            .trim()
            .to_owned();
        Ok((open_line, code))
    }

    /// Skips the body of `"..."` inside an OCaml action block.
    ///
    /// # Arguments
    /// * `line` - Opening block line for diagnostics.
    /// * `col` - Opening block column for diagnostics.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on unterminated string literal.
    fn skip_double_quoted_in_code(&mut self, line: usize, col: usize) -> OlangResult<()> {
        loop {
            let Some(b) = self.bump() else {
                return Err(lex_err(
                    self.path,
                    line,
                    col,
                    "unterminated string in action",
                ));
            };
            if b == b'\\' {
                let _ = self.bump();
            } else if b == b'"' {
                return Ok(());
            }
        }
    }

    /// Skips the body of a nested `(* ... *)` comment inside an OCaml action block.
    ///
    /// # Arguments
    /// * `line` - Opening block line.
    /// * `col` - Opening block column.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on unterminated comment.
    fn skip_comment_body_in_code(&mut self, line: usize, col: usize) -> OlangResult<()> {
        let mut cdepth: usize = 1;
        while cdepth > 0 {
            let Some(b) = self.bump() else {
                return Err(lex_err(
                    self.path,
                    line,
                    col,
                    "unterminated comment in action",
                ));
            };
            if b == b'(' && self.peek_byte() == Some(b'*') {
                let _ = self.bump();
                cdepth = cdepth.saturating_add(1);
            } else if b == b'*' && self.peek_byte() == Some(b')') {
                let _ = self.bump();
                cdepth = cdepth.saturating_sub(1);
            }
        }
        Ok(())
    }

    /// Skips `'c'` or `'\x'` character literals inside OCaml code without misinterpreting `'a` type vars.
    fn skip_char_lit_if_valid(&mut self) {
        if self.peek_byte() == Some(b'\\') && self.peek_at(2) == Some(b'\'') {
            let _ = self.bump();
            let _ = self.bump();
            let _ = self.bump();
        } else if self.peek_at(1) == Some(b'\'') {
            let _ = self.bump();
            let _ = self.bump();
        }
    }

    /// Parses one `name arg1 ... = parse|shortest | pat { action } ...` rule definition.
    ///
    /// # Arguments
    /// * `defs` - Previously bound `let name = regexp` macros.
    ///
    /// # Returns
    /// Parsed [`LexRule`].
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on malformed rule header or empty clauses.
    fn parse_single_rule(&mut self, defs: &BTreeMap<String, LexRegex>) -> OlangResult<LexRule> {
        self.skip_ws_and_comments()?;
        let name = self.parse_ident()?;
        let mut args = Vec::new();
        loop {
            self.skip_ws_and_comments()?;
            if self.peek_byte() == Some(b'=') {
                let _ = self.bump();
                break;
            }
            args.push(self.parse_ident()?);
        }
        self.skip_ws_and_comments()?;
        let mode = if self.consume_keyword("parse") {
            LexRuleMode::Longest
        } else if self.consume_keyword("shortest") {
            LexRuleMode::Shortest
        } else {
            return Err(self.err("expected 'parse' or 'shortest' after '='"));
        };

        let mut clauses = Vec::new();
        self.skip_ws_and_comments()?;
        if self.peek_byte() == Some(b'|') {
            let _ = self.bump();
        }
        loop {
            self.skip_ws_and_comments()?;
            let pattern = self.parse_regex(defs)?;
            self.skip_ws_and_comments()?;
            let (action_line, action_code) = self.parse_braced_code()?;
            clauses.push(LexClause {
                pattern,
                action_line,
                action_code,
            });
            self.skip_ws_and_comments()?;
            if self.peek_byte() == Some(b'|') {
                let _ = self.bump();
            } else {
                break;
            }
        }
        Ok(LexRule {
            name,
            args,
            mode,
            clauses,
        })
    }

    /// Parses a top-level regular expression (`alt ('as' ident)?`).
    ///
    /// # Arguments
    /// * `defs` - Named regex macro map.
    ///
    /// # Returns
    /// Parsed [`LexRegex`].
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on invalid regex syntax.
    fn parse_regex(&mut self, defs: &BTreeMap<String, LexRegex>) -> OlangResult<LexRegex> {
        let mut lhs = self.parse_regex_alt(defs)?;
        self.skip_ws_and_comments()?;
        if self.consume_keyword("as") {
            self.skip_ws_and_comments()?;
            let ident = self.parse_ident()?;
            let single_char = matches!(lhs, LexRegex::CharSet(_));
            lhs = LexRegex::Bind {
                inner: Box::new(lhs),
                ident,
                single_char,
            };
        }
        Ok(lhs)
    }

    /// Parses `seq ('|' seq)*` alternation (stopping before a top-level clause separator `| pat {`).
    ///
    /// # Arguments
    /// * `defs` - Named regex macro map.
    ///
    /// # Returns
    /// Parsed [`LexRegex`].
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on invalid regex syntax.
    fn parse_regex_alt(&mut self, defs: &BTreeMap<String, LexRegex>) -> OlangResult<LexRegex> {
        let mut left = self.parse_regex_seq(defs)?;
        loop {
            self.skip_ws_and_comments()?;
            if self.peek_byte() == Some(b'|') {
                let _ = self.bump();
                let right = self.parse_regex_seq(defs)?;
                left = LexRegex::Alt(Box::new(left), Box::new(right));
            } else {
                break;
            }
        }
        Ok(left)
    }

    /// Parses sequential concatenation of postfix regex atoms until `{`, `|`, `)`, `as`, `let`, `rule`, or `and`.
    ///
    /// # Arguments
    /// * `defs` - Named regex macro map.
    ///
    /// # Returns
    /// Parsed [`LexRegex`].
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on empty or invalid atom.
    fn parse_regex_seq(&mut self, defs: &BTreeMap<String, LexRegex>) -> OlangResult<LexRegex> {
        let mut first = self.parse_regex_postfix(defs)?;
        loop {
            self.skip_ws_and_comments()?;
            if !self.can_start_regex_atom() {
                break;
            }
            let next = self.parse_regex_postfix(defs)?;
            first = LexRegex::Seq(Box::new(first), Box::new(next));
        }
        Ok(first)
    }

    /// Checks whether the next token begins another concatenated regex atom.
    ///
    /// # Returns
    /// `true` if another regex atom follows on the RHS of concatenation.
    fn can_start_regex_atom(&self) -> bool {
        let Some(b) = self.peek_byte() else {
            return false;
        };
        if matches!(b, b'\'' | b'"' | b'[' | b'(' | b'_') {
            return true;
        }
        if b.is_ascii_alphabetic() {
            let rest = self.src.get(self.pos..).unwrap_or("");
            for stop_kw in ["as", "let", "rule", "and"] {
                if let Some(after) = rest.strip_prefix(stop_kw)
                    && !after
                        .bytes()
                        .next()
                        .is_some_and(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'\'')
                {
                    return false;
                }
            }
            return true;
        }
        false
    }

    /// Parses an atomic regex followed by zero or more `*`, `+`, or `?` quantifiers.
    ///
    /// # Arguments
    /// * `defs` - Named regex macro map.
    ///
    /// # Returns
    /// Parsed [`LexRegex`].
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on invalid atom.
    fn parse_regex_postfix(&mut self, defs: &BTreeMap<String, LexRegex>) -> OlangResult<LexRegex> {
        let mut atom = self.parse_regex_atom(defs)?;
        loop {
            self.skip_ws_and_comments()?;
            match self.peek_byte() {
                Some(b'*') => {
                    let _ = self.bump();
                    atom = LexRegex::Star(Box::new(atom));
                }
                Some(b'+') => {
                    let _ = self.bump();
                    atom = LexRegex::Plus(Box::new(atom));
                }
                Some(b'?') => {
                    let _ = self.bump();
                    atom = LexRegex::Opt(Box::new(atom));
                }
                _ => break,
            }
        }
        Ok(atom)
    }

    /// Parses a single atomic regex (`'c'`, `"str"`, `[...]`, `_`, `eof`, `(re)`, or macro `ident`).
    ///
    /// # Arguments
    /// * `defs` - Named regex macro map.
    ///
    /// # Returns
    /// Parsed [`LexRegex`].
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on unknown identifier or malformed literal/class.
    fn parse_regex_atom(&mut self, defs: &BTreeMap<String, LexRegex>) -> OlangResult<LexRegex> {
        self.skip_ws_and_comments()?;
        match self.peek_byte() {
            Some(b'(') => {
                let _ = self.bump();
                let inner = self.parse_regex(defs)?;
                self.skip_ws_and_comments()?;
                self.expect_byte(b')')?;
                Ok(inner)
            }
            Some(b'_')
                if !self
                    .peek_at(1)
                    .is_some_and(|c| c.is_ascii_alphanumeric() || c == b'_') =>
            {
                let _ = self.bump();
                Ok(LexRegex::CharSet(vec![true; 256]))
            }
            Some(b'\'') => {
                let ch = self.parse_char_literal()?;
                Ok(single_byte_charset(ch))
            }
            Some(b'"') => self.parse_string_regex(),
            Some(b'[') => self.parse_char_class(),
            Some(b) if b.is_ascii_alphabetic() || b == b'_' => {
                if self.consume_keyword("eof") {
                    return Ok(LexRegex::Eof);
                }
                let ident = self.parse_ident()?;
                defs.get(&ident)
                    .cloned()
                    .ok_or_else(|| self.err(format!("unbound lexer regexp definition '{ident}'")))
            }
            _ => Err(self.err("expected regular expression atom")),
        }
    }

    /// Parses an OCaml `'c'` or `'\n'` / `'\000'` / `'\xHH'` character literal.
    ///
    /// # Returns
    /// Decoded byte value.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on malformed character literal.
    fn parse_char_literal(&mut self) -> OlangResult<u8> {
        self.expect_byte(b'\'')?;
        let ch = self.parse_escaped_or_raw_byte(b'\'')?;
        self.expect_byte(b'\'')?;
        Ok(ch)
    }

    /// Parses one raw or `\`-escaped byte inside `'...'` or `"..."`.
    ///
    /// # Arguments
    /// * `delim` - Closing delimiter byte.
    ///
    /// # Returns
    /// Decoded byte.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on unexpected EOF or unescaped delimiter.
    fn parse_escaped_or_raw_byte(&mut self, delim: u8) -> OlangResult<u8> {
        let Some(b) = self.bump() else {
            return Err(self.err("unexpected EOF in character/string literal"));
        };
        if b == delim {
            return Err(self.err("empty character literal"));
        }
        if b != b'\\' {
            return Ok(b);
        }
        let Some(esc) = self.bump() else {
            return Err(self.err("unexpected EOF after '\\'"));
        };
        match esc {
            b'n' => Ok(b'\n'),
            b'r' => Ok(b'\r'),
            b't' => Ok(b'\t'),
            b'b' => Ok(0x08),
            b'\\' | b'\'' | b'"' | b' ' => Ok(esc),
            b'x' => {
                let h1 = self.bump().unwrap_or(b'0');
                let h2 = self.bump().unwrap_or(b'0');
                let hex = [h1, h2];
                let s = std::str::from_utf8(&hex).unwrap_or("00");
                Ok(u8::from_str_radix(s, 16).unwrap_or(0))
            }
            d if d.is_ascii_digit() => {
                let d2 = self.bump().unwrap_or(b'0');
                let d3 = self.bump().unwrap_or(b'0');
                let dec = [d, d2, d3];
                let s = std::str::from_utf8(&dec).unwrap_or("000");
                Ok(s.parse::<u8>().unwrap_or(0))
            }
            other => Ok(other),
        }
    }

    /// Parses a `"literal"` string into a [`LexRegex::Seq`] chain (or [`LexRegex::Empty`] for `""`).
    ///
    /// # Returns
    /// Expanded [`LexRegex`].
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on unterminated string literal.
    fn parse_string_regex(&mut self) -> OlangResult<LexRegex> {
        self.expect_byte(b'"')?;
        let mut chars = Vec::new();
        while self.peek_byte() != Some(b'"') {
            if self.is_eof() {
                return Err(self.err("unterminated string literal in regexp"));
            }
            chars.push(self.parse_escaped_or_raw_byte(b'"')?);
        }
        let _ = self.bump();
        let mut iter = chars.into_iter();
        let Some(first) = iter.next() else {
            return Ok(LexRegex::Empty);
        };
        let mut acc = single_byte_charset(first);
        for b in iter {
            acc = LexRegex::Seq(Box::new(acc), Box::new(single_byte_charset(b)));
        }
        Ok(acc)
    }

    /// Parses `[...]` and negated `[^...]` character classes (supporting both `'a'-'z'` and `a-z` syntax).
    ///
    /// # Returns
    /// [`LexRegex::CharSet`].
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on unclosed `[`.
    fn parse_char_class(&mut self) -> OlangResult<LexRegex> {
        self.expect_byte(b'[')?;
        let negated = if self.peek_byte() == Some(b'^') {
            let _ = self.bump();
            true
        } else {
            false
        };
        let mut table = vec![false; 256];
        loop {
            while let Some(ws) = self.peek_byte()
                && ws.is_ascii_whitespace()
            {
                let _ = self.bump();
            }
            if self.peek_byte() == Some(b']') {
                let _ = self.bump();
                break;
            }
            if self.is_eof() {
                return Err(self.err("unterminated '[' character class"));
            }
            let lo = self.parse_class_endpoint()?;
            while self.peek_byte() == Some(b' ') {
                let _ = self.bump();
            }
            if self.peek_byte() == Some(b'-') && self.peek_at(1) != Some(b']') {
                let _ = self.bump();
                while self.peek_byte() == Some(b' ') {
                    let _ = self.bump();
                }
                let hi = self.parse_class_endpoint()?;
                for b in lo..=hi {
                    let _ = table.get_mut(usize::from(b)).map(|slot| *slot = true);
                }
            } else {
                let _ = table.get_mut(usize::from(lo)).map(|slot| *slot = true);
            }
        }
        if negated {
            for slot in &mut table {
                *slot = !*slot;
            }
        }
        Ok(LexRegex::CharSet(table))
    }

    /// Parses one character endpoint inside `[...]` (either `'c'` or a raw byte like `a` in `[a-z]`).
    ///
    /// # Returns
    /// Endpoint byte.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on malformed character literal.
    fn parse_class_endpoint(&mut self) -> OlangResult<u8> {
        if self.peek_byte() == Some(b'\'') {
            self.parse_char_literal()
        } else {
            self.parse_escaped_or_raw_byte(b']')
        }
    }
}

/// Builds a 256-entry [`LexRegex::CharSet`] matching only `byte`.
///
/// # Arguments
/// * `byte` - Single matched byte.
///
/// # Returns
/// [`LexRegex::CharSet`].
fn single_byte_charset(byte: u8) -> LexRegex {
    let mut set = vec![false; 256];
    let _ = set.get_mut(usize::from(byte)).map(|slot| *slot = true);
    LexRegex::CharSet(set)
}

/// Thompson NFA node used during subset DFA compilation.
#[derive(Clone, Debug, Default)]
struct NfaNode {
    /// Epsilon transitions to target NFA state indices.
    eps: Vec<usize>,
    /// Labeled transitions `(symbol 0..=256, target_nfa_state)`.
    trans: Vec<(u16, usize)>,
    /// Optional accepting clause index (`0..clauses.len()`).
    accept: Option<usize>,
}

/// Compiled deterministic DFA state.
#[derive(Clone, Debug)]
struct DfaState {
    /// Minimum-index accepting clause at this state, if any.
    accept: Option<usize>,
    /// Contiguous symbol range transitions `(lo_sym, hi_sym, next_dfa_state)`.
    ranges: Vec<(u16, u16, usize)>,
}

/// Compiles a [`LexRule`] into a deterministic [`DfaState`] table (`state 0` is start).
///
/// # Arguments
/// * `rule` - Parsed [`LexRule`].
///
/// # Returns
/// Deterministic DFA states.
fn compile_rule_dfa(rule: &LexRule) -> Vec<DfaState> {
    let mut nfa = vec![NfaNode::default()];
    for (clause_idx, clause) in rule.clauses.iter().enumerate() {
        let (s, e) = build_nfa_fragment(&mut nfa, &clause.pattern);
        let _ = nfa.get_mut(0).map(|root| root.eps.push(s));
        let _ = nfa
            .get_mut(e)
            .map(|end_node| end_node.accept = Some(clause_idx));
    }

    let start_set = epsilon_closure(&nfa, &BTreeSet::from([0_usize]));
    let mut dfa_states = Vec::new();
    let mut subset_to_id: BTreeMap<BTreeSet<usize>, usize> = BTreeMap::new();
    let mut queue = VecDeque::new();
    subset_to_id.insert(start_set.clone(), 0);
    queue.push_back(start_set);

    while let Some(cur_set) = queue.pop_front() {
        let accept = cur_set
            .iter()
            .filter_map(|&ns| nfa.get(ns).and_then(|n| n.accept))
            .min();

        let mut ranges = Vec::new();
        // In `Shortest` mode, accepting states stop immediately without consuming further input.
        let stop_here = rule.mode == LexRuleMode::Shortest && accept.is_some();
        if !stop_here {
            let mut next_by_sym: Vec<Option<usize>> = Vec::with_capacity(257);
            for sym in 0..=EOF_SYM {
                let mut moved = BTreeSet::new();
                for &ns in &cur_set {
                    let _ = nfa.get(ns).map(|node| {
                        for &(tsym, dst) in &node.trans {
                            if tsym == sym {
                                moved.insert(dst);
                            }
                        }
                    });
                }
                if moved.is_empty() {
                    next_by_sym.push(None);
                } else {
                    let closed = epsilon_closure(&nfa, &moved);
                    let target_id = if let Some(&id) = subset_to_id.get(&closed) {
                        id
                    } else {
                        let new_id = subset_to_id.len();
                        subset_to_id.insert(closed.clone(), new_id);
                        queue.push_back(closed);
                        new_id
                    };
                    next_by_sym.push(Some(target_id));
                }
            }
            ranges = coalesce_symbol_ranges(&next_by_sym);
        }
        dfa_states.push(DfaState { accept, ranges });
    }
    dfa_states
}

/// Recursively builds a `(start, end)` Thompson NFA fragment for `re`.
///
/// # Arguments
/// * `nfa` - Mutable NFA state arena.
/// * `re` - Regular expression subtree.
///
/// # Returns
/// `(start_state, end_state)` indices in `nfa`.
fn build_nfa_fragment(nfa: &mut Vec<NfaNode>, re: &LexRegex) -> (usize, usize) {
    let alloc = |arena: &mut Vec<NfaNode>| -> usize {
        let id = arena.len();
        arena.push(NfaNode::default());
        id
    };
    match re {
        LexRegex::Empty => {
            let s = alloc(nfa);
            let e = alloc(nfa);
            let _ = nfa.get_mut(s).map(|n| n.eps.push(e));
            (s, e)
        }
        LexRegex::Eof => {
            let s = alloc(nfa);
            let e = alloc(nfa);
            let _ = nfa.get_mut(s).map(|n| n.trans.push((EOF_SYM, e)));
            (s, e)
        }
        LexRegex::CharSet(table) => {
            let s = alloc(nfa);
            let e = alloc(nfa);
            let _ = nfa.get_mut(s).map(|n| {
                for (idx, &on) in table.iter().enumerate() {
                    if on {
                        let sym = u16::try_from(idx).unwrap_or(0);
                        n.trans.push((sym, e));
                    }
                }
            });
            (s, e)
        }
        LexRegex::Seq(a, b) => {
            let (sa, ea) = build_nfa_fragment(nfa, a);
            let (sb, eb) = build_nfa_fragment(nfa, b);
            let _ = nfa.get_mut(ea).map(|n| n.eps.push(sb));
            (sa, eb)
        }
        LexRegex::Alt(a, b) => {
            let s = alloc(nfa);
            let e = alloc(nfa);
            let (sa, ea) = build_nfa_fragment(nfa, a);
            let (sb, eb) = build_nfa_fragment(nfa, b);
            let _ = nfa.get_mut(s).map(|n| {
                n.eps.push(sa);
                n.eps.push(sb);
            });
            let _ = nfa.get_mut(ea).map(|n| n.eps.push(e));
            let _ = nfa.get_mut(eb).map(|n| n.eps.push(e));
            (s, e)
        }
        LexRegex::Star(inner) => {
            let s = alloc(nfa);
            let e = alloc(nfa);
            let (si, ei) = build_nfa_fragment(nfa, inner);
            let _ = nfa.get_mut(s).map(|n| {
                n.eps.push(si);
                n.eps.push(e);
            });
            let _ = nfa.get_mut(ei).map(|n| {
                n.eps.push(si);
                n.eps.push(e);
            });
            (s, e)
        }
        LexRegex::Plus(inner) => {
            let (si, ei) = build_nfa_fragment(nfa, inner);
            let e = alloc(nfa);
            let _ = nfa.get_mut(ei).map(|n| {
                n.eps.push(si);
                n.eps.push(e);
            });
            (si, e)
        }
        LexRegex::Opt(inner) => {
            let (si, ei) = build_nfa_fragment(nfa, inner);
            let _ = nfa.get_mut(si).map(|n| n.eps.push(ei));
            (si, ei)
        }
        LexRegex::Bind { inner, .. } => build_nfa_fragment(nfa, inner),
    }
}

/// Computes the epsilon-closure of `seeds` in `nfa`.
///
/// # Arguments
/// * `nfa` - NFA state slice.
/// * `seeds` - Initial NFA state indices.
///
/// # Returns
/// Epsilon-closed state set.
fn epsilon_closure(nfa: &[NfaNode], seeds: &BTreeSet<usize>) -> BTreeSet<usize> {
    let mut out = seeds.clone();
    let mut stack: Vec<usize> = seeds.iter().copied().collect();
    while let Some(s) = stack.pop() {
        let _ = nfa.get(s).map(|node| {
            for &dst in &node.eps {
                if out.insert(dst) {
                    stack.push(dst);
                }
            }
        });
    }
    out
}

/// Coalesces adjacent symbols `0..=256` sharing identical target DFA states into `(lo, hi, target)` intervals.
///
/// # Arguments
/// * `next_by_sym` - 257-entry transition vector.
///
/// # Returns
/// Compacted interval list.
fn coalesce_symbol_ranges(next_by_sym: &[Option<usize>]) -> Vec<(u16, u16, usize)> {
    let mut ranges: Vec<(u16, u16, usize)> = Vec::new();
    for (idx, entry) in next_by_sym.iter().enumerate() {
        let Some(dst) = *entry else {
            continue;
        };
        let sym = u16::try_from(idx).unwrap_or(0);
        if let Some(last) = ranges.last_mut()
            && last.2 == dst
            && last.1.saturating_add(1) == sym
        {
            last.1 = sym;
        } else {
            ranges.push((sym, sym, dst));
        }
    }
    ranges
}

/// Renders complete valid OCaml 5.5 lexer source code from a [`LexSpec`].
///
/// # Arguments
/// * `mll_path` - Originating `.mll` path for `# <line> "<file>"` directives.
/// * `spec` - Parsed [`LexSpec`].
///
/// # Returns
/// Deterministic OCaml `.ml` source string.
#[must_use]
pub fn generate_ocaml_lexer(mll_path: &Path, spec: &LexSpec) -> String {
    let file_str = escape_directive_filename(&mll_path.display().to_string());
    let mut out = String::from("(* Generated by olang-lex *)\n");
    if let Some((hline, hcode)) = &spec.header {
        let _ = writeln!(out, "# {hline} \"{file_str}\"\n{hcode}");
    }

    out.push_str(
        "let __olang_lex_next_sym (lexbuf : Lexing.lexbuf) : int =\n  \
         if lexbuf.Lexing.lex_curr_pos >= lexbuf.Lexing.lex_buffer_len \
         && not lexbuf.Lexing.lex_eof_reached then\n    \
         lexbuf.Lexing.refill_buff lexbuf;\n  \
         if lexbuf.Lexing.lex_curr_pos >= lexbuf.Lexing.lex_buffer_len then\n    \
         256\n  \
         else begin\n    \
         let p = lexbuf.Lexing.lex_curr_pos in\n    \
         lexbuf.Lexing.lex_curr_pos <- p + 1;\n    \
         Char.code (Bytes.get lexbuf.Lexing.lex_buffer p)\n  \
         end\n\n",
    );

    for (ridx, rule) in spec.rules.iter().enumerate() {
        let kw = if ridx == 0 { "let rec" } else { "and" };
        emit_rule_function(&mut out, kw, rule, &file_str);
    }

    if let Some((tline, tcode)) = &spec.trailer {
        let _ = writeln!(out, "# {tline} \"{file_str}\"\n{tcode}");
    }
    out
}

/// Emits one compiled DFA rule entrypoint function into `out`.
///
/// # Arguments
/// * `out` - Destination OCaml source buffer.
/// * `kw` - `"let rec"` or `"and"`.
/// * `rule` - Compiled [`LexRule`].
/// * `file_str` - Escaped `.mll` filename for `#line` directives.
fn emit_rule_function(out: &mut String, kw: &str, rule: &LexRule, file_str: &str) {
    let dfa = compile_rule_dfa(rule);
    let _ = write!(out, "{kw} {}", rule.name);
    for a in &rule.args {
        let _ = write!(out, " {a}");
    }
    let _ = writeln!(out, " (lexbuf : Lexing.lexbuf) =");
    out.push_str(
        "  lexbuf.Lexing.lex_start_pos <- lexbuf.Lexing.lex_curr_pos;\n  \
         lexbuf.Lexing.lex_start_p <- lexbuf.Lexing.lex_curr_p;\n  \
         let __last_act = ref (-1) in\n  \
         let __last_pos = ref (-1) in\n  \
         let rec __step (__st : int) : int =\n    \
         match __st with\n",
    );

    for (sid, st) in dfa.iter().enumerate() {
        let _ = writeln!(out, "    | {sid} ->");
        if let Some(act) = st.accept {
            if rule.mode == LexRuleMode::Shortest {
                let _ = writeln!(out, "      {act}");
                continue;
            }
            let _ = writeln!(
                out,
                "      __last_act := {act}; __last_pos := lexbuf.Lexing.lex_curr_pos;"
            );
        }
        if st.ranges.is_empty() {
            out.push_str("      !__last_act\n");
        } else {
            out.push_str("      let __c = __olang_lex_next_sym lexbuf in\n      ");
            for (i, &(lo, hi, dst)) in st.ranges.iter().enumerate() {
                let prefix = if i == 0 { "if" } else { "else if" };
                if lo == hi {
                    let _ = write!(out, "{prefix} __c = {lo} then __step {dst}\n      ");
                } else {
                    let _ = write!(
                        out,
                        "{prefix} __c >= {lo} && __c <= {hi} then __step {dst}\n      "
                    );
                }
            }
            out.push_str("else !__last_act\n");
        }
    }
    out.push_str(
        "    | _ -> !__last_act\n  \
         in\n  \
         let __act = __step 0 in\n  \
         if __act < 0 then failwith \"lexing: empty token\";\n",
    );
    if rule.mode == LexRuleMode::Longest {
        out.push_str("  lexbuf.Lexing.lex_curr_pos <- !__last_pos;\n");
    }
    out.push_str("  match __act with\n");
    for (cidx, clause) in rule.clauses.iter().enumerate() {
        let _ = writeln!(out, "  | {cidx} ->");
        emit_as_bindings(out, &clause.pattern);
        let _ = writeln!(out, "# {} \"{file_str}\"", clause.action_line);
        let _ = writeln!(out, "    ({})", clause.action_code);
    }
    out.push_str("  | _ -> failwith \"lexing: invalid action\"\n\n");
}

/// Emits `let <ident> = ... in` bindings for any `(r as ident)` captures in `pat`.
///
/// Supports both whole-lexeme captures and fixed-offset prefix/suffix sub-lexeme captures.
///
/// # Arguments
/// * `out` - Destination OCaml code buffer.
/// * `pat` - Clause [`LexRegex`].
fn emit_as_bindings(out: &mut String, pat: &LexRegex) {
    let mut captures = Vec::new();
    collect_captures_with_offsets(pat, Some(0), Some(0), &mut captures);
    for (ident, single_char, pre_ofs, suf_ofs) in captures {
        if single_char {
            let ofs = pre_ofs.unwrap_or(0);
            let _ = writeln!(out, "    let {ident} = Lexing.lexeme_char lexbuf {ofs} in");
        } else if let (Some(p), Some(s)) = (pre_ofs, suf_ofs) {
            if p == 0 && s == 0 {
                let _ = writeln!(out, "    let {ident} = Lexing.lexeme lexbuf in");
            } else {
                let _ = writeln!(
                    out,
                    "    let {ident} = Lexing.sub_lexeme lexbuf (lexbuf.Lexing.lex_start_pos + {p}) (lexbuf.Lexing.lex_curr_pos - {s}) in"
                );
            }
        } else {
            let _ = writeln!(out, "    let {ident} = Lexing.lexeme lexbuf in");
        }
    }
}

/// Computes the exact byte length of `re` if constant-width.
///
/// # Arguments
/// * `re` - Regular expression subtree.
///
/// # Returns
/// `Some(byte_len)` if `re` always matches a fixed number of bytes, else `None`.
fn fixed_regex_len(re: &LexRegex) -> Option<usize> {
    match re {
        LexRegex::Empty | LexRegex::Eof => Some(0),
        LexRegex::CharSet(_) => Some(1),
        LexRegex::Seq(a, b) => fixed_regex_len(a)?.checked_add(fixed_regex_len(b)?),
        LexRegex::Bind { inner, .. } => fixed_regex_len(inner),
        LexRegex::Alt(a, b) => {
            let la = fixed_regex_len(a)?;
            let lb = fixed_regex_len(b)?;
            if la == lb { Some(la) } else { None }
        }
        LexRegex::Star(_) | LexRegex::Plus(_) | LexRegex::Opt(_) => None,
    }
}

/// Collects `(ident, single_char, prefix_offset, suffix_offset)` capture descriptors in `re`.
///
/// # Arguments
/// * `re` - Regular expression subtree.
/// * `pre` - Known fixed prefix byte offset, if any.
/// * `suf` - Known fixed suffix byte offset, if any.
/// * `out` - Output capture list.
fn collect_captures_with_offsets(
    re: &LexRegex,
    pre: Option<usize>,
    suf: Option<usize>,
    out: &mut Vec<(String, bool, Option<usize>, Option<usize>)>,
) {
    match re {
        LexRegex::Bind {
            inner,
            ident,
            single_char,
        } => {
            out.push((ident.clone(), *single_char, pre, suf));
            collect_captures_with_offsets(inner, pre, suf, out);
        }
        LexRegex::Seq(a, b) => {
            let b_suf = match (suf, fixed_regex_len(b)) {
                (Some(s), Some(lb)) => s.checked_add(lb),
                _ => None,
            };
            let a_pre = match (pre, fixed_regex_len(a)) {
                (Some(p), Some(la)) => p.checked_add(la),
                _ => None,
            };
            collect_captures_with_offsets(a, pre, b_suf, out);
            collect_captures_with_offsets(b, a_pre, suf, out);
        }
        LexRegex::Alt(a, b) => {
            collect_captures_with_offsets(a, None, None, out);
            collect_captures_with_offsets(b, None, None, out);
        }
        LexRegex::Star(inner) | LexRegex::Plus(inner) | LexRegex::Opt(inner) => {
            collect_captures_with_offsets(inner, None, None, out);
        }
        LexRegex::Empty | LexRegex::Eof | LexRegex::CharSet(_) => {}
    }
}

/// Escapes `\` and `"` inside a `# <line> "<file>"` directive filename.
///
/// # Arguments
/// * `raw` - Raw filename string.
///
/// # Returns
/// Escaped filename string.
fn escape_directive_filename(raw: &str) -> String {
    raw.replace('\\', "\\\\").replace('"', "\\\"")
}
