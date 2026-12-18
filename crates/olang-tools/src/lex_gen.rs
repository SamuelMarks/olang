// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room OCaml 5.5 lexer generator (`olang-lex`).
//!
//! Parses `.mll` lexer specifications (`{ header }`, `let name = regexp`, optional
//! `refill { handler }`, `rule entry args = parse` / `shortest`, character classes,
//! character-set difference `e1 # e2`, `+`, `*`, `?`, `|`, `"lit"`, `eof`, `as ident`,
//! `{ trailer }`) and compiles them via Laurikari Tagged-NFA / Tagged-DFA (TDFA) submatch
//! register construction and Hopcroft partition-refinement minimization into compact
//! array-packed OCaml 5.5 source code operating over `Lexing.lexbuf`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::path::Path;

use olang_error::{OlangError, OlangResult};

/// Alphabet symbol representing end-of-input (`eof`) in DFA transitions (`0..=255` are byte values).
const EOF_SYM: u16 = 256;

/// Total alphabet cardinality (`256` byte values plus `EOF_SYM`).
const ALPHABET_LEN: usize = 257;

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
        /// `true` when `inner` matches a single character (`ident : char`), `false` for `string`.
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
    /// Optional `(start_line, ocaml_expr)` custom `refill { ... }` handler block.
    pub refill: Option<(usize, String)>,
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
    let mut refill = None;
    loop {
        p.skip_ws_and_comments()?;
        if p.consume_keyword("let") {
            p.skip_ws_and_comments()?;
            let name = p.parse_ident()?;
            p.skip_ws_and_comments()?;
            p.expect_byte(b'=')?;
            let regex = p.parse_regex(&defs_map)?;
            defs_map.insert(name.clone(), regex.clone());
            definitions.push((name, regex));
        } else if p.consume_keyword("refill") {
            if refill.is_some() {
                return Err(p.err("duplicate 'refill' handler in .mll specification"));
            }
            p.skip_ws_and_comments()?;
            refill = Some(p.parse_braced_code()?);
        } else {
            break;
        }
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
        refill,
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
    /// * `kw` - Expected keyword (`"let"`, `"refill"`, `"rule"`, `"parse"`, `"shortest"`, `"and"`, `"eof"`, `"as"`).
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

    /// Parses a lowercase/underscore identifier (`[a-zA-Z_][a-zA-Z0-9_']*`).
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

    /// Parses a balanced `{ ... }` OCaml code block (ignoring braces inside strings, raw strings, chars, and comments).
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
        let mut prev_ident_char = false;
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
                b'{' => {
                    if !self.try_skip_raw_string_in_code(open_line, open_col)? {
                        depth = depth.saturating_add(1);
                    }
                    prev_ident_char = false;
                }
                b'}' => {
                    depth = depth.saturating_sub(1);
                    prev_ident_char = false;
                }
                b'"' => {
                    self.skip_double_quoted_in_code(open_line, open_col)?;
                    prev_ident_char = false;
                }
                b'(' if self.peek_byte() == Some(b'*') => {
                    let _ = self.bump();
                    self.skip_comment_body_in_code(open_line, open_col)?;
                    prev_ident_char = false;
                }
                b'\'' if !prev_ident_char => {
                    self.skip_char_lit_if_valid();
                    prev_ident_char = false;
                }
                _ => {
                    prev_ident_char = b.is_ascii_alphanumeric() || b == b'_' || b == b'\'';
                }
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

    /// Checks if `{` starts an OCaml `{|...|}` / `{id|...|id}` raw string, consuming through `|id}` if so.
    ///
    /// # Arguments
    /// * `line` - Enclosing block start line for diagnostics.
    /// * `col` - Enclosing block start column for diagnostics.
    ///
    /// # Returns
    /// `Ok(true)` if a raw string was consumed, or `Ok(false)` if `{` is a normal brace.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on an unterminated raw string literal.
    fn try_skip_raw_string_in_code(&mut self, line: usize, col: usize) -> OlangResult<bool> {
        let mut k = 0_usize;
        while let Some(b) = self.peek_at(k)
            && (b.is_ascii_lowercase() || b == b'_')
        {
            k = k.saturating_add(1);
        }
        if self.peek_at(k) != Some(b'|') {
            return Ok(false);
        }
        let tag = self
            .src
            .get(self.pos..self.pos.saturating_add(k))
            .unwrap_or("")
            .to_owned();
        let closing = format!("|{tag}}}");
        for _ in 0..=k {
            let _ = self.bump();
        }
        loop {
            if self
                .src
                .get(self.pos..)
                .is_some_and(|rest| rest.starts_with(&closing))
            {
                for _ in 0..closing.len() {
                    let _ = self.bump();
                }
                return Ok(true);
            }
            if self.bump().is_none() {
                return Err(lex_err(
                    self.path,
                    line,
                    col,
                    "unterminated raw string in action",
                ));
            }
        }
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
            } else if b == b'"' {
                self.skip_double_quoted_in_code(line, col)?;
            }
        }
        Ok(())
    }

    /// Skips `'c'` or `'\...'` character literals inside OCaml code without misinterpreting `'a` type vars.
    fn skip_char_lit_if_valid(&mut self) {
        if self.peek_byte() == Some(b'\\') {
            for len in [2_usize, 4, 5] {
                if self.peek_at(len) == Some(b'\'') {
                    for _ in 0..=len {
                        let _ = self.bump();
                    }
                    return;
                }
            }
        } else if self.peek_byte() != Some(b'\'') && self.peek_at(1) == Some(b'\'') {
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
            let single_char = extract_charset_bits(&lhs).is_some();
            lhs = LexRegex::Bind {
                inner: Box::new(lhs),
                ident,
                single_char,
            };
        }
        Ok(lhs)
    }

    /// Parses `seq ('|' seq)*` alternation.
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

    /// Parses sequential concatenation of postfix regex atoms.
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
            for stop_kw in ["as", "let", "refill", "rule", "and"] {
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

    /// Parses a character-difference / atomic regex followed by zero or more `*`, `+`, or `?` quantifiers.
    ///
    /// # Arguments
    /// * `defs` - Named regex macro map.
    ///
    /// # Returns
    /// Parsed [`LexRegex`].
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on invalid atom or `#` difference operands.
    fn parse_regex_postfix(&mut self, defs: &BTreeMap<String, LexRegex>) -> OlangResult<LexRegex> {
        let mut atom = self.parse_regex_diff(defs)?;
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

    /// Parses character-set difference chains `c1 ('#' c2)*`.
    ///
    /// # Arguments
    /// * `defs` - Named regex macro map.
    ///
    /// # Returns
    /// Parsed [`LexRegex`] (collapsed to [`LexRegex::CharSet`] when `#` is applied).
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] if either operand of `#` is not a character set.
    fn parse_regex_diff(&mut self, defs: &BTreeMap<String, LexRegex>) -> OlangResult<LexRegex> {
        let mut lhs = self.parse_regex_atom(defs)?;
        loop {
            self.skip_ws_and_comments()?;
            if self.peek_byte() != Some(b'#') {
                break;
            }
            let _ = self.bump();
            let rhs = self.parse_regex_atom(defs)?;
            let Some(mut lbits) = extract_charset_bits(&lhs) else {
                return Err(self.err("left operand of '#' must be a character set"));
            };
            let Some(rbits) = extract_charset_bits(&rhs) else {
                return Err(self.err("right operand of '#' must be a character set"));
            };
            for (l, &r) in lbits.iter_mut().zip(rbits.iter()) {
                *l = *l && !r;
            }
            lhs = LexRegex::CharSet(lbits);
        }
        Ok(lhs)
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

/// Extracts a 256-entry boolean character-set table from `re` if `re` matches single characters.
///
/// # Arguments
/// * `re` - Candidate [`LexRegex`].
///
/// # Returns
/// `Some(bits)` if `re` is a character class or alternation of character classes, else `None`.
fn extract_charset_bits(re: &LexRegex) -> Option<Vec<bool>> {
    match re {
        LexRegex::CharSet(bits) => Some(bits.clone()),
        LexRegex::Alt(a, b) => {
            let mut ba = extract_charset_bits(a)?;
            let bb = extract_charset_bits(b)?;
            for (x, &y) in ba.iter_mut().zip(bb.iter()) {
                *x = *x || y;
            }
            Some(ba)
        }
        LexRegex::Bind { inner, .. } => extract_charset_bits(inner),
        LexRegex::Empty
        | LexRegex::Eof
        | LexRegex::Seq(_, _)
        | LexRegex::Star(_)
        | LexRegex::Plus(_)
        | LexRegex::Opt(_) => None,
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

/// Sub-lexeme capture variable descriptor for a single clause.
struct ClauseCapture {
    /// Bound OCaml variable name.
    ident: String,
    /// `true` when every occurrence binds a single character (`char` / `char option`).
    is_single_char: bool,
    /// `true` when guaranteed to be visited on every matching path (`T` vs `T option`).
    is_mandatory: bool,
    /// Tag ID recording the relative start offset of `ident`.
    start_tag: usize,
    /// Tag ID recording the relative end offset of `ident`.
    end_tag: usize,
}

/// Tagged-NFA node used during Laurikari TDFA construction.
#[derive(Default)]
struct NfaNode {
    /// Priority-ordered `(optional_tag_id, target_nfa_state)` epsilon transitions.
    eps: Vec<(Option<usize>, usize)>,
    /// Labeled transitions `(symbol 0..=256, target_nfa_state)`.
    trans: Vec<(u16, usize)>,
    /// Optional accepting clause index (`0..clauses.len()`).
    accept: Option<usize>,
}

/// Symbolic origin of a tag value during one TDFA epsilon-closure step.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TagSource {
    /// Tag has not been visited on this NFA thread.
    Unset,
    /// Tag inherits the value from `(tag_id, old_slot)` of the source TDFA state.
    OldSlot(usize),
    /// Tag was updated to the current relative byte position during this epsilon-closure.
    CurrPos,
}

/// Concrete source of a canonicalized TDFA transition register assignment.
#[derive(Clone, Copy)]
enum AssignSource {
    /// Copy from `(tag_id, old_slot)` of the source TDFA state.
    OldSlot(usize),
    /// Store the current relative byte position (`lex_curr_pos - lex_start_pos`).
    CurrPos,
}

/// Symbolic register assignment `(tag_id, dst_slot, source)` on a TDFA transition.
#[derive(Clone, Copy)]
struct SymbolicTagAssign {
    /// Target tag ID (`0..num_tags`).
    tag: usize,
    /// Canonical destination slot index for `tag` (`0..slots_for_tag`).
    dst_slot: usize,
    /// Value source (`OldSlot` or `CurrPos`).
    src: AssignSource,
}

/// Unminimized TDFA state produced by Laurikari subset construction.
struct RawTdfaState {
    /// Winning accepting clause index, if any.
    accept: Option<usize>,
    /// Symbolic `(tag_id, slot_opt)` snapshot for the winning accepting clause.
    accept_saves: Vec<(usize, Option<usize>)>,
    /// Per-symbol `(target_raw_state, symbolic_assignments)` over `0..ALPHABET_LEN`.
    trans: Vec<Option<(usize, Vec<SymbolicTagAssign>)>>,
}

/// Minimized, array-packed TDFA tables ready for OCaml code emission.
struct CompiledRuleAutomaton {
    /// Number of byte equivalence classes (`1..=257`).
    num_ec: usize,
    /// `257`-entry symbol-to-equivalence-class lookup table (`0..num_ec`).
    ec_of_sym: Vec<usize>,
    /// Per-state accepting clause index (`-1` when non-accepting).
    accept_tbl: Vec<i32>,
    /// Flat `num_states * num_ec` transition table (`next_state` or `-1`).
    trans_tbl: Vec<i32>,
    /// Total submatch tags (`2 * captures`).
    num_tags: usize,
    /// Total working `__mem` registers (including scratch register when needed).
    num_regs: usize,
    /// Initial command PC executed at start state `0` (`-1` when none).
    init_cmd_pc: i32,
    /// Per-state accept command PC (`-1` when none).
    accept_cmd_tbl: Vec<i32>,
    /// Flat `num_states * num_ec` transition command PC (`-1` when none).
    trans_cmd_tbl: Vec<i32>,
    /// Flat command bytecode `(dst, src_or_neg1)*, -1`.
    cmd_code: Vec<i32>,
    /// Per-clause capture descriptors.
    clause_captures: Vec<Vec<ClauseCapture>>,
}

/// Collects identifiers guaranteed to be bound on every matching path through `re`.
///
/// # Arguments
/// * `re` - Regular expression subtree.
///
/// # Returns
/// Set of mandatorily bound capture variable names.
fn must_bind_idents(re: &LexRegex) -> BTreeSet<String> {
    match re {
        LexRegex::Empty
        | LexRegex::Eof
        | LexRegex::CharSet(_)
        | LexRegex::Star(_)
        | LexRegex::Opt(_) => BTreeSet::new(),
        LexRegex::Plus(inner) => must_bind_idents(inner),
        LexRegex::Seq(a, b) => {
            let mut s = must_bind_idents(a);
            s.extend(must_bind_idents(b));
            s
        }
        LexRegex::Alt(a, b) => {
            let sa = must_bind_idents(a);
            let sb = must_bind_idents(b);
            sa.intersection(&sb).cloned().collect()
        }
        LexRegex::Bind { inner, ident, .. } => {
            let mut s = must_bind_idents(inner);
            s.insert(ident.clone());
            s
        }
    }
}

/// Collects ordered `(ident, all_single_char)` captures declared anywhere inside `re`.
///
/// # Arguments
/// * `re` - Regular expression subtree.
/// * `order` - Ordered unique identifier accumulator.
/// * `single_map` - Map tracking whether every occurrence of `ident` is single-character.
fn collect_clause_idents(
    re: &LexRegex,
    order: &mut Vec<String>,
    single_map: &mut BTreeMap<String, bool>,
) {
    match re {
        LexRegex::Bind {
            inner,
            ident,
            single_char,
        } => {
            if let Some(flag) = single_map.get_mut(ident) {
                *flag = *flag && *single_char;
            } else {
                order.push(ident.clone());
                single_map.insert(ident.clone(), *single_char);
            }
            collect_clause_idents(inner, order, single_map);
        }
        LexRegex::Seq(a, b) | LexRegex::Alt(a, b) => {
            collect_clause_idents(a, order, single_map);
            collect_clause_idents(b, order, single_map);
        }
        LexRegex::Star(inner) | LexRegex::Plus(inner) | LexRegex::Opt(inner) => {
            collect_clause_idents(inner, order, single_map);
        }
        LexRegex::Empty | LexRegex::Eof | LexRegex::CharSet(_) => {}
    }
}

/// Map from capture variable identifier to `(start_tag_id, end_tag_id)`.
type CaptureTagMap = BTreeMap<String, (usize, usize)>;

/// Allocated submatch tag count, per-clause capture lists, and per-clause tag lookup maps.
type RuleCapturesBundle = (usize, Vec<Vec<ClauseCapture>>, Vec<CaptureTagMap>);

/// Canonicalized TDFA thread state key `Vec<(nfa_state, per_tag_slot)>`.
type TdfaStateKey = Vec<(usize, Vec<Option<usize>>)>;

/// Lowered per-state `(target_state, cmd_pc)` transition table rows.
type LoweredTransTable = Vec<Vec<Option<(usize, i32)>>>;

/// Compressed alphabet equivalence-class count, symbol-to-class map, and per-state class transitions.
type AlphabetCompression = (usize, Vec<usize>, LoweredTransTable);

/// Allocates submatch tags `(t_start, t_end)` for all clauses in `rule`.
///
/// # Arguments
/// * `rule` - Parsed [`LexRule`].
///
/// # Returns
/// `(num_tags, clause_captures, per_clause_tag_lookup)`.
fn allocate_rule_captures(rule: &LexRule) -> RuleCapturesBundle {
    let mut next_tag = 0_usize;
    let mut all_captures = Vec::with_capacity(rule.clauses.len());
    let mut lookups = Vec::with_capacity(rule.clauses.len());
    for clause in &rule.clauses {
        let mandatory = must_bind_idents(&clause.pattern);
        let mut order = Vec::new();
        let mut single_map = BTreeMap::new();
        collect_clause_idents(&clause.pattern, &mut order, &mut single_map);
        let mut caps = Vec::with_capacity(order.len());
        let mut map = BTreeMap::new();
        for ident in order {
            let start_tag = next_tag;
            let end_tag = next_tag.saturating_add(1);
            next_tag = next_tag.saturating_add(2);
            let is_single_char = single_map.get(&ident).copied().unwrap_or(false);
            let is_mandatory = mandatory.contains(&ident);
            map.insert(ident.clone(), (start_tag, end_tag));
            caps.push(ClauseCapture {
                ident,
                is_single_char,
                is_mandatory,
                start_tag,
                end_tag,
            });
        }
        all_captures.push(caps);
        lookups.push(map);
    }
    (next_tag, all_captures, lookups)
}

/// Recursively builds a `(start, end)` Tagged-NFA fragment for `re`.
///
/// # Arguments
/// * `nfa` - Mutable NFA state arena.
/// * `re` - Regular expression subtree.
/// * `mode` - [`LexRuleMode`] controlling greedy vs non-greedy quantifier edge priority.
/// * `tags` - Clause capture `(start_tag, end_tag)` lookup map.
///
/// # Returns
/// `(start_state, end_state)` indices in `nfa`.
fn build_nfa_fragment(
    nfa: &mut Vec<NfaNode>,
    re: &LexRegex,
    mode: LexRuleMode,
    tags: &BTreeMap<String, (usize, usize)>,
) -> (usize, usize) {
    let alloc = |arena: &mut Vec<NfaNode>| -> usize {
        let id = arena.len();
        arena.push(NfaNode::default());
        id
    };
    match re {
        LexRegex::Empty => {
            let s = alloc(nfa);
            let e = alloc(nfa);
            let _ = nfa.get_mut(s).map(|n| n.eps.push((None, e)));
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
                for b in 0_u8..=255_u8 {
                    if table.get(usize::from(b)).copied().unwrap_or(false) {
                        n.trans.push((u16::from(b), e));
                    }
                }
            });
            (s, e)
        }
        LexRegex::Seq(a, b) => {
            let (sa, ea) = build_nfa_fragment(nfa, a, mode, tags);
            let (sb, eb) = build_nfa_fragment(nfa, b, mode, tags);
            let _ = nfa.get_mut(ea).map(|n| n.eps.push((None, sb)));
            (sa, eb)
        }
        LexRegex::Alt(a, b) => {
            let s = alloc(nfa);
            let e = alloc(nfa);
            let (sa, ea) = build_nfa_fragment(nfa, a, mode, tags);
            let (sb, eb) = build_nfa_fragment(nfa, b, mode, tags);
            let _ = nfa.get_mut(s).map(|n| {
                n.eps.push((None, sa));
                n.eps.push((None, sb));
            });
            let _ = nfa.get_mut(ea).map(|n| n.eps.push((None, e)));
            let _ = nfa.get_mut(eb).map(|n| n.eps.push((None, e)));
            (s, e)
        }
        LexRegex::Star(inner) | LexRegex::Plus(inner) | LexRegex::Opt(inner) => {
            build_quantifier_nfa(nfa, re, inner, mode, tags)
        }
        LexRegex::Bind { inner, ident, .. } => {
            let (t_start, t_end) = tags.get(ident).copied().unwrap_or((0, 0));
            let s = alloc(nfa);
            let e = alloc(nfa);
            let (si, ei) = build_nfa_fragment(nfa, inner, mode, tags);
            let _ = nfa.get_mut(s).map(|n| n.eps.push((Some(t_start), si)));
            let _ = nfa.get_mut(ei).map(|n| n.eps.push((Some(t_end), e)));
            (s, e)
        }
    }
}

/// Builds a Thompson NFA fragment for `*`, `+`, or `?` respecting greedy/shortest `mode`.
///
/// # Arguments
/// * `nfa` - Mutable NFA state arena.
/// * `outer` - Enclosing `Star`, `Plus`, or `Opt` node.
/// * `inner` - Inner sub-expression.
/// * `mode` - [`LexRuleMode`].
/// * `tags` - Tag lookup map.
///
/// # Returns
/// `(start_state, end_state)` indices.
fn build_quantifier_nfa(
    nfa: &mut Vec<NfaNode>,
    outer: &LexRegex,
    inner: &LexRegex,
    mode: LexRuleMode,
    tags: &BTreeMap<String, (usize, usize)>,
) -> (usize, usize) {
    let s = nfa.len();
    nfa.push(NfaNode::default());
    let e = nfa.len();
    nfa.push(NfaNode::default());
    let (si, ei) = build_nfa_fragment(nfa, inner, mode, tags);
    let push_pair = |edges: &mut Vec<(Option<usize>, usize)>, enter: usize, exit: usize| match mode
    {
        LexRuleMode::Longest => {
            edges.push((None, enter));
            edges.push((None, exit));
        }
        LexRuleMode::Shortest => {
            edges.push((None, exit));
            edges.push((None, enter));
        }
    };
    if matches!(outer, LexRegex::Plus(_)) {
        let _ = nfa.get_mut(s).map(|n| n.eps.push((None, si)));
    } else {
        let _ = nfa.get_mut(s).map(|n| push_pair(&mut n.eps, si, e));
    }
    if matches!(outer, LexRegex::Opt(_)) {
        let _ = nfa.get_mut(ei).map(|n| n.eps.push((None, e)));
    } else {
        let _ = nfa.get_mut(ei).map(|n| push_pair(&mut n.eps, si, e));
    }
    (s, e)
}

/// Computes the priority-ordered tagged epsilon-closure of `seeds`.
///
/// # Arguments
/// * `nfa` - Tagged-NFA arena.
/// * `seeds` - Priority-ordered `(nfa_state, tag_env)` seed threads.
/// * `num_tags` - Total tag count (`0` sorts output canonically by NFA state index).
///
/// # Returns
/// Deduplicated priority-ordered `(nfa_state, tag_env)` active threads.
fn tagged_epsilon_closure(
    nfa: &[NfaNode],
    seeds: Vec<(usize, Vec<TagSource>)>,
    num_tags: usize,
) -> Vec<(usize, Vec<TagSource>)> {
    let mut visited = vec![false; nfa.len()];
    let mut stack: Vec<(usize, Vec<TagSource>)> = seeds.into_iter().rev().collect();
    let mut out = Vec::new();
    while let Some((q, env)) = stack.pop() {
        if visited.get(q).copied().unwrap_or(true) {
            continue;
        }
        let _ = visited.get_mut(q).map(|v| *v = true);
        let _ = nfa.get(q).map(|node| {
            for &(opt_tag, dst) in node.eps.iter().rev() {
                if !visited.get(dst).copied().unwrap_or(true) {
                    let mut next_env = env.clone();
                    if let Some(tid) = opt_tag {
                        let _ = next_env.get_mut(tid).map(|slot| *slot = TagSource::CurrPos);
                    }
                    stack.push((dst, next_env));
                }
            }
        });
        out.push((q, env));
    }
    if num_tags == 0 {
        out.sort_by_key(|&(q, _)| q);
    }
    out
}

/// Canonicalizes per-tag live values across `threads` into dense slot indices `0..k`.
///
/// # Arguments
/// * `threads` - Active `(nfa_state, tag_sources)` threads.
/// * `num_tags` - Total tag count.
/// * `max_slots` - Mutable per-tag maximum slot count tracker.
///
/// # Returns
/// `(canonical_state_key, symbolic_assignments)`.
fn canonicalize_tdfa_state(
    threads: &[(usize, Vec<TagSource>)],
    num_tags: usize,
    max_slots: &mut [usize],
) -> (TdfaStateKey, Vec<SymbolicTagAssign>) {
    let mut key: TdfaStateKey = threads
        .iter()
        .map(|&(q, _)| (q, vec![None; num_tags]))
        .collect();
    let mut assigns = Vec::new();
    for tid in 0..num_tags {
        let mut seen: Vec<(TagSource, usize)> = Vec::new();
        for (t_idx, (_, env)) in threads.iter().enumerate() {
            let src = env.get(tid).copied().unwrap_or(TagSource::Unset);
            let assign_src = match src {
                TagSource::Unset => continue,
                TagSource::OldSlot(sl) => AssignSource::OldSlot(sl),
                TagSource::CurrPos => AssignSource::CurrPos,
            };
            let slot_id = if let Some(&(_, existing)) = seen.iter().find(|&&(s, _)| s == src) {
                existing
            } else {
                let fresh = seen.len();
                seen.push((src, fresh));
                assigns.push(SymbolicTagAssign {
                    tag: tid,
                    dst_slot: fresh,
                    src: assign_src,
                });
                fresh
            };
            let _ = key
                .get_mut(t_idx)
                .and_then(|(_, kenv)| kenv.get_mut(tid))
                .map(|cell| *cell = Some(slot_id));
        }
        let _ = max_slots.get_mut(tid).map(|m| *m = (*m).max(seen.len()));
    }
    (key, assigns)
}

/// Builds the complete minimized, array-packed [`CompiledRuleAutomaton`] for `rule`.
///
/// # Arguments
/// * `rule` - Parsed [`LexRule`].
///
/// # Returns
/// Minimized [`CompiledRuleAutomaton`].
fn compile_rule_automaton(rule: &LexRule) -> CompiledRuleAutomaton {
    let (num_tags, clause_captures, lookups) = allocate_rule_captures(rule);
    let mut nfa = vec![NfaNode::default()];
    for (cidx, (clause, tmap)) in rule.clauses.iter().zip(lookups.iter()).enumerate() {
        let (s, e) = build_nfa_fragment(&mut nfa, &clause.pattern, rule.mode, tmap);
        let _ = nfa.get_mut(0).map(|root| root.eps.push((None, s)));
        let _ = nfa.get_mut(e).map(|end| end.accept = Some(cidx));
    }

    let mut max_slots = vec![0_usize; num_tags];
    let init_threads = tagged_epsilon_closure(
        &nfa,
        vec![(0_usize, vec![TagSource::Unset; num_tags])],
        num_tags,
    );
    let (start_key, init_assigns) =
        canonicalize_tdfa_state(&init_threads, num_tags, &mut max_slots);
    let raw_states = build_raw_tdfa_states(
        &nfa,
        rule.mode,
        num_tags,
        &clause_captures,
        start_key,
        &mut max_slots,
    );
    lower_and_minimize_tdfa(&raw_states, &init_assigns, &max_slots, clause_captures)
}

/// Runs Laurikari TDFA subset exploration from `start_key`.
///
/// # Arguments
/// * `nfa` - Tagged-NFA arena.
/// * `mode` - [`LexRuleMode`].
/// * `num_tags` - Total submatch tags.
/// * `clause_captures` - Per-clause capture metadata.
/// * `start_key` - Canonicalized initial TDFA state key.
/// * `max_slots` - Mutable per-tag maximum register slot tracker.
///
/// # Returns
/// Unminimized [`RawTdfaState`] table (`state 0` is start).
fn build_raw_tdfa_states(
    nfa: &[NfaNode],
    mode: LexRuleMode,
    num_tags: usize,
    clause_captures: &[Vec<ClauseCapture>],
    start_key: TdfaStateKey,
    max_slots: &mut [usize],
) -> Vec<RawTdfaState> {
    let mut state_to_id: BTreeMap<TdfaStateKey, usize> = BTreeMap::new();
    let mut queue = VecDeque::new();
    state_to_id.insert(start_key.clone(), 0);
    queue.push_back(start_key);
    let mut raw_states = Vec::new();

    while let Some(cur_threads) = queue.pop_front() {
        let winning = cur_threads
            .iter()
            .filter_map(|(q, env)| nfa.get(*q).and_then(|n| n.accept).map(|c| (c, env)))
            .min_by_key(|&(c, _)| c);
        let accept = winning.map(|(c, _)| c);
        let mut accept_saves = Vec::new();
        if let Some((cidx, win_env)) = winning {
            for cap in clause_captures.get(cidx).map_or(&[][..], Vec::as_slice) {
                accept_saves.push((cap.start_tag, win_env.get(cap.start_tag).copied().flatten()));
                accept_saves.push((cap.end_tag, win_env.get(cap.end_tag).copied().flatten()));
            }
        }

        let mut trans = Vec::with_capacity(ALPHABET_LEN);
        let stop_here = mode == LexRuleMode::Shortest && accept.is_some();
        if stop_here {
            trans.resize_with(ALPHABET_LEN, || None);
        } else {
            for sym in 0..=EOF_SYM {
                let mut seeds = Vec::new();
                for (q, env) in &cur_threads {
                    let _ = nfa.get(*q).map(|node| {
                        for &(tsym, dst) in &node.trans {
                            if tsym == sym {
                                let mapped: Vec<TagSource> = env
                                    .iter()
                                    .map(|opt| opt.map_or(TagSource::Unset, TagSource::OldSlot))
                                    .collect();
                                seeds.push((dst, mapped));
                            }
                        }
                    });
                }
                if seeds.is_empty() {
                    trans.push(None);
                } else {
                    let closed = tagged_epsilon_closure(nfa, seeds, num_tags);
                    let (next_key, assigns) = canonicalize_tdfa_state(&closed, num_tags, max_slots);
                    let target_id = if let Some(&id) = state_to_id.get(&next_key) {
                        id
                    } else {
                        let new_id = state_to_id.len();
                        state_to_id.insert(next_key.clone(), new_id);
                        queue.push_back(next_key);
                        new_id
                    };
                    trans.push(Some((target_id, assigns)));
                }
            }
        }
        raw_states.push(RawTdfaState {
            accept,
            accept_saves,
            trans,
        });
    }
    raw_states
}

/// Lowers symbolic register commands, computes byte equivalence classes, and runs Hopcroft minimization.
///
/// # Arguments
/// * `raw_states` - Unminimized TDFA states.
/// * `init_assigns` - Symbolic initial tag assignments at start state `0`.
/// * `max_slots` - Per-tag maximum register count.
/// * `clause_captures` - Per-clause capture descriptors.
///
/// # Returns
/// Minimized, array-packed [`CompiledRuleAutomaton`].
fn lower_and_minimize_tdfa(
    raw_states: &[RawTdfaState],
    init_assigns: &[SymbolicTagAssign],
    max_slots: &[usize],
    clause_captures: Vec<Vec<ClauseCapture>>,
) -> CompiledRuleAutomaton {
    let num_tags = max_slots.len();
    let mut reg_base = Vec::with_capacity(num_tags);
    let mut base_acc = 0_usize;
    for &cnt in max_slots {
        reg_base.push(base_acc);
        base_acc = base_acc.saturating_add(cnt);
    }
    let scratch_reg = base_acc;
    let mut used_scratch = false;
    let mut cmd_pool: BTreeMap<Vec<(i32, i32)>, i32> = BTreeMap::new();
    let mut cmd_code: Vec<i32> = Vec::new();

    let init_ops = lower_parallel_assigns(init_assigns, &reg_base, scratch_reg, &mut used_scratch);
    let init_cmd_pc = intern_cmd_ops(&init_ops, &mut cmd_pool, &mut cmd_code);

    let mut lowered_accept_pc = Vec::with_capacity(raw_states.len());
    let mut lowered_trans: LoweredTransTable = Vec::with_capacity(raw_states.len());
    for st in raw_states {
        let mut acc_ops = Vec::with_capacity(st.accept_saves.len());
        for &(tid, slot_opt) in &st.accept_saves {
            let dst = i32::try_from(tid).unwrap_or(0);
            let src = slot_opt.map_or(-1_i32, |sl| {
                let r = reg_base.get(tid).copied().unwrap_or(0).saturating_add(sl);
                i32::try_from(r).unwrap_or(0)
            });
            acc_ops.push((dst, src));
        }
        lowered_accept_pc.push(intern_cmd_ops(&acc_ops, &mut cmd_pool, &mut cmd_code));
        let mut row = Vec::with_capacity(ALPHABET_LEN);
        for entry in &st.trans {
            if let Some((dst, assigns)) = entry {
                let ops =
                    lower_parallel_assigns(assigns, &reg_base, scratch_reg, &mut used_scratch);
                let pc = intern_cmd_ops(&ops, &mut cmd_pool, &mut cmd_code);
                row.push(Some((*dst, pc)));
            } else {
                row.push(None);
            }
        }
        lowered_trans.push(row);
    }

    let (num_ec, ec_of_sym, ec_trans) = compress_alphabet_classes(&lowered_trans);
    let raw_accepts: Vec<Option<usize>> = raw_states.iter().map(|s| s.accept).collect();
    let (min_accept, min_acc_pc, min_trans, min_trans_pc) =
        hopcroft_minimize_tdfa(&raw_accepts, &lowered_accept_pc, &ec_trans, num_ec);
    let num_regs = if used_scratch {
        base_acc.saturating_add(1)
    } else {
        base_acc
    };

    CompiledRuleAutomaton {
        num_ec,
        ec_of_sym,
        accept_tbl: min_accept,
        trans_tbl: min_trans,
        num_tags,
        num_regs,
        init_cmd_pc,
        accept_cmd_tbl: min_acc_pc,
        trans_cmd_tbl: min_trans_pc,
        cmd_code,
        clause_captures,
    }
}

/// Lowers symbolic per-tag register assignments into cycle-safe sequential `(dst_reg, src_or_neg1)` ops.
///
/// # Arguments
/// * `assigns` - Symbolic assignments on a transition.
/// * `reg_base` - Base register index per tag.
/// * `scratch_reg` - Dedicated cycle-breaking scratch register index.
/// * `used_scratch` - Set to `true` if a permutation cycle required `scratch_reg`.
///
/// # Returns
/// Ordered `(dst_reg, src_reg_or_neg1)` instruction list.
fn lower_parallel_assigns(
    assigns: &[SymbolicTagAssign],
    reg_base: &[usize],
    scratch_reg: usize,
    used_scratch: &mut bool,
) -> Vec<(i32, i32)> {
    let mut pending_copies: Vec<(usize, usize)> = Vec::new();
    let mut curr_pos_targets: Vec<usize> = Vec::new();
    for a in assigns {
        let base = reg_base.get(a.tag).copied().unwrap_or(0);
        let dst = base.saturating_add(a.dst_slot);
        match a.src {
            AssignSource::CurrPos => curr_pos_targets.push(dst),
            AssignSource::OldSlot(old_sl) => {
                let src = base.saturating_add(old_sl);
                if dst != src {
                    pending_copies.push((dst, src));
                }
            }
        }
    }

    let mut ops: Vec<(i32, i32)> = Vec::new();
    while !pending_copies.is_empty() {
        let ready_pos = pending_copies
            .iter()
            .position(|&(dst, _)| !pending_copies.iter().any(|&(_, src)| src == dst));
        if let Some(idx) = ready_pos {
            let (dst, src) = pending_copies.remove(idx);
            ops.push((
                i32::try_from(dst).unwrap_or(0),
                i32::try_from(src).unwrap_or(0),
            ));
        } else {
            let cycle_dst = pending_copies.first().map_or(0, |&(d, _)| d);
            *used_scratch = true;
            ops.push((
                i32::try_from(scratch_reg).unwrap_or(0),
                i32::try_from(cycle_dst).unwrap_or(0),
            ));
            for (_, src) in &mut pending_copies {
                if *src == cycle_dst {
                    *src = scratch_reg;
                }
            }
        }
    }
    for dst in curr_pos_targets {
        ops.push((i32::try_from(dst).unwrap_or(0), -1));
    }
    ops
}

/// Interns a non-empty `(dst, src)` command sequence into `cmd_code`, returning `-1` when `ops` is empty.
///
/// # Arguments
/// * `ops` - Sequential register operations.
/// * `pool` - Deduplication map `ops -> pc`.
/// * `cmd_code` - Flat integer bytecode buffer.
///
/// # Returns
/// Starting index `pc` in `cmd_code`, or `-1` when `ops.is_empty()`.
fn intern_cmd_ops(
    ops: &[(i32, i32)],
    pool: &mut BTreeMap<Vec<(i32, i32)>, i32>,
    cmd_code: &mut Vec<i32>,
) -> i32 {
    if ops.is_empty() {
        return -1;
    }
    if let Some(&pc) = pool.get(ops) {
        return pc;
    }
    let pc = i32::try_from(cmd_code.len()).unwrap_or(0);
    for &(dst, src) in ops {
        cmd_code.push(dst);
        cmd_code.push(src);
    }
    cmd_code.push(-1);
    pool.insert(ops.to_vec(), pc);
    pc
}

/// Partitions `0..ALPHABET_LEN` symbols into minimal byte equivalence classes across all states.
///
/// # Arguments
/// * `trans` - Per-state `257`-entry transition rows.
///
/// # Returns
/// `(num_ec, ec_of_sym, per_state_ec_transitions)`.
fn compress_alphabet_classes(trans: &[Vec<Option<(usize, i32)>>]) -> AlphabetCompression {
    let mut sig_to_ec: BTreeMap<Vec<Option<(usize, i32)>>, usize> = BTreeMap::new();
    let mut ec_of_sym = Vec::with_capacity(ALPHABET_LEN);
    let mut rep_syms = Vec::new();
    for sym in 0..ALPHABET_LEN {
        let col: Vec<Option<(usize, i32)>> = trans
            .iter()
            .map(|row| row.get(sym).copied().flatten())
            .collect();
        let ec = if let Some(&existing) = sig_to_ec.get(&col) {
            existing
        } else {
            let fresh = sig_to_ec.len();
            sig_to_ec.insert(col, fresh);
            rep_syms.push(sym);
            fresh
        };
        ec_of_sym.push(ec);
    }
    let num_ec = rep_syms.len();
    let mut ec_trans = Vec::with_capacity(trans.len());
    for row in trans {
        let crow: Vec<Option<(usize, i32)>> = rep_syms
            .iter()
            .map(|&sym| row.get(sym).copied().flatten())
            .collect();
        ec_trans.push(crow);
    }
    (num_ec, ec_of_sym, ec_trans)
}

/// Runs Hopcroft DFA state partition-refinement minimization and packs flat transition/accept arrays.
///
/// # Arguments
/// * `accepts` - Raw state accepting clause indices.
/// * `accept_pcs` - Raw state accept tag-command PCs.
/// * `ec_trans` - Raw state transitions over `0..num_ec`.
/// * `num_ec` - Number of byte equivalence classes.
///
/// # Returns
/// `(accept_tbl, accept_cmd_tbl, trans_tbl, trans_cmd_tbl)` for the minimized quotient TDFA.
fn hopcroft_minimize_tdfa(
    accepts: &[Option<usize>],
    accept_pcs: &[i32],
    ec_trans: &[Vec<Option<(usize, i32)>>],
    num_ec: usize,
) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) {
    let n = accepts.len();
    let mut init_groups: BTreeMap<(Option<usize>, i32), Vec<usize>> = BTreeMap::new();
    for sid in 0..n {
        let key = (
            accepts.get(sid).copied().flatten(),
            accept_pcs.get(sid).copied().unwrap_or(-1),
        );
        init_groups.entry(key).or_default().push(sid);
    }
    let mut blocks: Vec<Vec<usize>> = init_groups.into_values().collect();
    let mut block_of = vec![0_usize; n];
    for (bid, members) in blocks.iter().enumerate() {
        for &s in members {
            let _ = block_of.get_mut(s).map(|slot| *slot = bid);
        }
    }

    let mut worklist: Vec<usize> = (0..blocks.len()).collect();
    while let Some(splitter) = worklist.pop() {
        for ec in 0..num_ec {
            let cur_block_cnt = blocks.len();
            for bid in 0..cur_block_cnt {
                let touches_splitter = blocks.get(bid).is_some_and(|m| {
                    m.iter()
                        .any(|&s| targets_block(ec_trans, &block_of, s, ec, splitter))
                });
                if !touches_splitter {
                    continue;
                }
                split_block_on_ec(bid, ec, ec_trans, &mut blocks, &mut block_of, &mut worklist);
            }
        }
    }

    pack_minimized_tables(&blocks, &block_of, accepts, accept_pcs, ec_trans, num_ec)
}

/// Checks whether state `sid` transitions on `ec` into partition `target_block`.
///
/// # Arguments
/// * `ec_trans` - Equivalence-class transition rows.
/// * `block_of` - Current state-to-block map.
/// * `sid` - Source state index.
/// * `ec` - Equivalence class index.
/// * `target_block` - Candidate splitter block ID.
///
/// # Returns
/// `true` if `ec_trans[sid][ec]` targets a state in `target_block`.
fn targets_block(
    ec_trans: &[Vec<Option<(usize, i32)>>],
    block_of: &[usize],
    sid: usize,
    ec: usize,
    target_block: usize,
) -> bool {
    ec_trans
        .get(sid)
        .and_then(|r| r.get(ec).copied().flatten())
        .and_then(|(dst, _)| block_of.get(dst).copied())
        == Some(target_block)
}

/// Refines `blocks[bid]` by transition signature `(target_block, cmd_pc)` on equivalence class `ec`.
///
/// # Arguments
/// * `bid` - Block index to partition.
/// * `ec` - Equivalence class index.
/// * `ec_trans` - Equivalence-class transition rows.
/// * `blocks` - Mutable partition block vector.
/// * `block_of` - Mutable state-to-block lookup vector.
/// * `worklist` - Hopcroft splitter worklist.
fn split_block_on_ec(
    bid: usize,
    ec: usize,
    ec_trans: &[Vec<Option<(usize, i32)>>],
    blocks: &mut Vec<Vec<usize>>,
    block_of: &mut [usize],
    worklist: &mut Vec<usize>,
) {
    let members = blocks.get(bid).cloned().unwrap_or_default();
    if members.len() <= 1 {
        return;
    }
    let mut sub_map: BTreeMap<Option<(usize, i32)>, Vec<usize>> = BTreeMap::new();
    for s in members {
        let sig = ec_trans
            .get(s)
            .and_then(|r| r.get(ec).copied().flatten())
            .map(|(dst, pc)| (block_of.get(dst).copied().unwrap_or(0), pc));
        sub_map.entry(sig).or_default().push(s);
    }
    if sub_map.len() <= 1 {
        return;
    }
    let mut parts: Vec<Vec<usize>> = sub_map.into_values().collect();
    parts.sort_by_key(|p| std::cmp::Reverse(p.len()));
    let mut iter = parts.into_iter();
    let largest = iter.next().unwrap_or_default();
    let _ = blocks.get_mut(bid).map(|slot| *slot = largest);
    if !worklist.contains(&bid) {
        worklist.push(bid);
    }
    for sub in iter {
        let new_bid = blocks.len();
        for &s in &sub {
            let _ = block_of.get_mut(s).map(|slot| *slot = new_bid);
        }
        blocks.push(sub);
        worklist.push(new_bid);
    }
}

/// Renumbers minimized blocks so `block_of[0]` becomes state `0` and packs flat `[| ... |]` arrays.
///
/// # Arguments
/// * `blocks` - Final Hopcroft equivalence blocks.
/// * `block_of` - Raw-state-to-block index vector.
/// * `accepts` - Raw state accept indices.
/// * `accept_pcs` - Raw state accept command PCs.
/// * `ec_trans` - Raw state transitions over `0..num_ec`.
/// * `num_ec` - Byte equivalence class count.
///
/// # Returns
/// `(accept_tbl, accept_cmd_tbl, trans_tbl, trans_cmd_tbl)`.
fn pack_minimized_tables(
    blocks: &[Vec<usize>],
    block_of: &[usize],
    accepts: &[Option<usize>],
    accept_pcs: &[i32],
    ec_trans: &[Vec<Option<(usize, i32)>>],
    num_ec: usize,
) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) {
    let m = blocks.len();
    let start_bid = block_of.first().copied().unwrap_or(0);
    let mut old_to_new = vec![0_usize; m];
    let mut order = Vec::with_capacity(m);
    order.push(start_bid);
    for bid in 0..m {
        if bid != start_bid {
            let _ = old_to_new.get_mut(bid).map(|slot| *slot = order.len());
            order.push(bid);
        }
    }

    let mut accept_tbl = Vec::with_capacity(m);
    let mut accept_cmd_tbl = Vec::with_capacity(m);
    let mut trans_tbl = Vec::with_capacity(m.saturating_mul(num_ec));
    let mut trans_cmd_tbl = Vec::with_capacity(m.saturating_mul(num_ec));

    for &bid in &order {
        let rep = blocks
            .get(bid)
            .and_then(|v| v.first().copied())
            .unwrap_or(0);
        let acc = accepts
            .get(rep)
            .copied()
            .flatten()
            .map_or(-1_i32, |c| i32::try_from(c).unwrap_or(-1));
        accept_tbl.push(acc);
        accept_cmd_tbl.push(accept_pcs.get(rep).copied().unwrap_or(-1));
        for ec in 0..num_ec {
            let cell = ec_trans.get(rep).and_then(|r| r.get(ec).copied().flatten());
            if let Some((raw_dst, pc)) = cell {
                let dst_bid = block_of.get(raw_dst).copied().unwrap_or(0);
                let new_dst = old_to_new.get(dst_bid).copied().unwrap_or(0);
                trans_tbl.push(i32::try_from(new_dst).unwrap_or(-1));
                trans_cmd_tbl.push(pc);
            } else {
                trans_tbl.push(-1);
                trans_cmd_tbl.push(-1);
            }
        }
    }
    (accept_tbl, accept_cmd_tbl, trans_tbl, trans_cmd_tbl)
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

    let refill_call = if let Some((rline, rcode)) = &spec.refill {
        let _ = writeln!(
            out,
            "let __olang_lex_refill : Lexing.lexbuf -> unit =\n# {rline} \"{file_str}\"\n  ({rcode})\n"
        );
        "__olang_lex_refill lexbuf"
    } else {
        "lexbuf.Lexing.refill_buff lexbuf"
    };

    let _ = writeln!(
        out,
        "let __olang_lex_next_sym (lexbuf : Lexing.lexbuf) : int =\n  \
         if lexbuf.Lexing.lex_curr_pos >= lexbuf.Lexing.lex_buffer_len \
         && not lexbuf.Lexing.lex_eof_reached then\n    \
         {refill_call};\n  \
         if lexbuf.Lexing.lex_curr_pos >= lexbuf.Lexing.lex_buffer_len then\n    \
         256\n  \
         else begin\n    \
         let p = lexbuf.Lexing.lex_curr_pos in\n    \
         lexbuf.Lexing.lex_curr_pos <- p + 1;\n    \
         Char.code (Bytes.get lexbuf.Lexing.lex_buffer p)\n  \
         end\n"
    );

    out.push_str(
        "let __olang_lex_finish_pos (lexbuf : Lexing.lexbuf) (__auto_nl : bool) : unit =\n  \
         let __end_pos = lexbuf.Lexing.lex_curr_pos in\n  \
         if __auto_nl then begin\n    \
         let __i = ref lexbuf.Lexing.lex_start_pos in\n    \
         while !__i < __end_pos do\n      \
         if Bytes.get lexbuf.Lexing.lex_buffer !__i = '\\n' then begin\n        \
         lexbuf.Lexing.lex_curr_pos <- !__i + 1;\n        \
         Lexing.new_line lexbuf\n      \
         end;\n      \
         __i := !__i + 1\n    \
         done;\n    \
         lexbuf.Lexing.lex_curr_pos <- __end_pos\n  \
         end;\n  \
         let __lcp = lexbuf.Lexing.lex_curr_p in\n  \
         if __lcp.Lexing.pos_cnum >= 0 then\n    \
         lexbuf.Lexing.lex_curr_p <- { __lcp with Lexing.pos_cnum = lexbuf.Lexing.lex_abs_pos + __end_pos }\n\n\
         let __olang_lex_run_cmds (__code : int array) (__pc0 : int) (__dst_arr : int array) (__src_arr : int array) (__fill_val : int) : unit =\n  \
         if __pc0 >= 0 then begin\n    \
         let __p = ref __pc0 in\n    \
         let __go = ref true in\n    \
         while !__go do\n      \
         let __dst = Array.get __code !__p in\n      \
         if __dst < 0 then\n        \
         __go := false\n      \
         else begin\n        \
         let __src = Array.get __code (!__p + 1) in\n        \
         if __src < 0 then\n          \
         Array.set __dst_arr __dst __fill_val\n        \
         else\n          \
         Array.set __dst_arr __dst (Array.get __src_arr __src);\n        \
         __p := !__p + 2\n      \
         end\n    \
         done\n  \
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

/// Formats an OCaml `[| n0; n1; ... |]` integer array literal line.
///
/// # Arguments
/// * `out` - Destination OCaml code buffer.
/// * `name` - Local binding identifier.
/// * `vals` - Integer slice (`usize` or `i32` converted to `i64`).
fn emit_ocaml_int_array(out: &mut String, name: &str, vals: &[i32]) {
    let _ = write!(out, "  let {name} = [|");
    for (idx, &v) in vals.iter().enumerate() {
        if idx > 0 {
            out.push(';');
        }
        if v < 0 {
            let _ = write!(out, " ({v})");
        } else {
            let _ = write!(out, " {v}");
        }
    }
    out.push_str(" |] in\n");
}

/// Emits one compiled minimized TDFA rule entrypoint function into `out`.
///
/// # Arguments
/// * `out` - Destination OCaml source buffer.
/// * `kw` - `"let rec"` or `"and"`.
/// * `rule` - Compiled [`LexRule`].
/// * `file_str` - Escaped `.mll` filename for `#line` directives.
fn emit_rule_function(out: &mut String, kw: &str, rule: &LexRule, file_str: &str) {
    let auto = compile_rule_automaton(rule);
    let _ = write!(out, "{kw} {}", rule.name);
    for a in &rule.args {
        let _ = write!(out, " {a}");
    }
    let _ = writeln!(out, " (lexbuf : Lexing.lexbuf) =");
    out.push_str(
        "  let __lcp0 = lexbuf.Lexing.lex_curr_p in\n  \
         if __lcp0.Lexing.pos_cnum >= 0 then\n    \
         lexbuf.Lexing.lex_curr_p <- { __lcp0 with Lexing.pos_cnum = lexbuf.Lexing.lex_abs_pos + lexbuf.Lexing.lex_curr_pos };\n  \
         lexbuf.Lexing.lex_start_pos <- lexbuf.Lexing.lex_curr_pos;\n  \
         lexbuf.Lexing.lex_start_p <- lexbuf.Lexing.lex_curr_p;\n",
    );

    let ec_i32: Vec<i32> = auto
        .ec_of_sym
        .iter()
        .map(|&v| i32::try_from(v).unwrap_or(0))
        .collect();
    emit_ocaml_int_array(out, "__ec_tbl", &ec_i32);
    emit_ocaml_int_array(out, "__accept_tbl", &auto.accept_tbl);
    emit_ocaml_int_array(out, "__trans_tbl", &auto.trans_tbl);
    if auto.num_tags > 0 {
        emit_ocaml_int_array(out, "__accept_cmd_tbl", &auto.accept_cmd_tbl);
        emit_ocaml_int_array(out, "__trans_cmd_tbl", &auto.trans_cmd_tbl);
        emit_ocaml_int_array(out, "__cmd_code", &auto.cmd_code);
        let _ = writeln!(
            out,
            "  let __mem = Array.make {} (-1) in\n  \
             let __best_mem = Array.make {} (-1) in\n  \
             __olang_lex_run_cmds __cmd_code ({}) __mem __mem 0;",
            auto.num_regs, auto.num_tags, auto.init_cmd_pc
        );
    }

    emit_rule_driver_loop(out, rule, &auto, file_str);
}

/// Emits the array-driven `__step` loop and semantic action dispatch for `rule`.
///
/// # Arguments
/// * `out` - Destination OCaml buffer.
/// * `rule` - [`LexRule`].
/// * `auto` - [`CompiledRuleAutomaton`].
/// * `file_str` - Escaped `.mll` filename.
fn emit_rule_driver_loop(
    out: &mut String,
    rule: &LexRule,
    auto: &CompiledRuleAutomaton,
    file_str: &str,
) {
    out.push_str(
        "  let __last_act = ref (-1) in\n  \
         let __last_pos = ref (-1) in\n  \
         let rec __step (__st : int) : int =\n    \
         let __acc = Array.get __accept_tbl __st in\n",
    );
    let acc_cmd_stmt = if auto.num_tags > 0 {
        "      __olang_lex_run_cmds __cmd_code (Array.get __accept_cmd_tbl __st) __best_mem __mem (-1);\n"
    } else {
        ""
    };
    let trans_cmd_stmt = if auto.num_tags > 0 {
        "        __olang_lex_run_cmds __cmd_code (Array.get __trans_cmd_tbl __idx) __mem __mem (lexbuf.Lexing.lex_curr_pos - lexbuf.Lexing.lex_start_pos);\n"
    } else {
        ""
    };
    match rule.mode {
        LexRuleMode::Shortest => {
            let _ = write!(
                out,
                "    if __acc >= 0 then begin\n{acc_cmd_stmt}      __acc\n    end else begin\n"
            );
        }
        LexRuleMode::Longest => {
            let _ = write!(
                out,
                "    if __acc >= 0 then begin\n      __last_act := __acc;\n      __last_pos := lexbuf.Lexing.lex_curr_pos;\n{acc_cmd_stmt}      ()\n    end;\n    begin\n"
            );
        }
    }
    let _ = writeln!(
        out,
        "      let __c = __olang_lex_next_sym lexbuf in\n      \
         let __idx = __st * {} + Array.get __ec_tbl __c in\n      \
         let __nxt = Array.get __trans_tbl __idx in\n      \
         if __nxt < 0 then\n        \
         !__last_act\n      \
         else begin\n{trans_cmd_stmt}        __step __nxt\n      \
         end\n    \
         end\n  \
         in\n  \
         let __act = __step 0 in\n  \
         if __act < 0 then failwith \"lexing: empty token\";",
        auto.num_ec
    );
    if rule.mode == LexRuleMode::Longest {
        out.push_str("  lexbuf.Lexing.lex_curr_pos <- !__last_pos;\n");
    }
    if auto.num_tags > 0 {
        out.push_str("  lexbuf.Lexing.lex_mem <- __best_mem;\n");
    }
    out.push_str("  match __act with\n");
    for (cidx, clause) in rule.clauses.iter().enumerate() {
        let auto_nl = if clause.action_code.contains("new_line") {
            "false"
        } else {
            "true"
        };
        let _ = writeln!(
            out,
            "  | {cidx} ->\n    __olang_lex_finish_pos lexbuf {auto_nl};"
        );
        let caps = auto
            .clause_captures
            .get(cidx)
            .map_or(&[][..], Vec::as_slice);
        emit_clause_captures(out, caps);
        let _ = writeln!(out, "# {} \"{file_str}\"", clause.action_line);
        let _ = writeln!(out, "    ({})", clause.action_code);
    }
    out.push_str("  | _ -> failwith \"lexing: invalid action\"\n\n");
}

/// Emits `let <ident> = ... in` bindings reading finalized TDFA `__best_mem` submatch registers.
///
/// # Arguments
/// * `out` - Destination OCaml code buffer.
/// * `caps` - [`ClauseCapture`] slice for the matched clause.
fn emit_clause_captures(out: &mut String, caps: &[ClauseCapture]) {
    for cap in caps {
        let ident = &cap.ident;
        let st = cap.start_tag;
        let et = cap.end_tag;
        match (cap.is_mandatory, cap.is_single_char) {
            (true, true) => {
                let _ = writeln!(
                    out,
                    "    let {ident} = Lexing.sub_lexeme_char lexbuf (lexbuf.Lexing.lex_start_pos + Array.get __best_mem {st}) in"
                );
            }
            (true, false) => {
                let _ = writeln!(
                    out,
                    "    let {ident} = Lexing.sub_lexeme lexbuf (lexbuf.Lexing.lex_start_pos + Array.get __best_mem {st}) (lexbuf.Lexing.lex_start_pos + Array.get __best_mem {et}) in"
                );
            }
            (false, true) => {
                let _ = writeln!(
                    out,
                    "    let {ident} = let __p = Array.get __best_mem {st} in Lexing.sub_lexeme_char_opt lexbuf (if __p < 0 then (-1) else lexbuf.Lexing.lex_start_pos + __p) in"
                );
            }
            (false, false) => {
                let _ = writeln!(
                    out,
                    "    let {ident} = let __p1 = Array.get __best_mem {st} in let __p2 = Array.get __best_mem {et} in Lexing.sub_lexeme_opt lexbuf (if __p1 < 0 then (-1) else lexbuf.Lexing.lex_start_pos + __p1) (lexbuf.Lexing.lex_start_pos + __p2) in"
                );
            }
        }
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
