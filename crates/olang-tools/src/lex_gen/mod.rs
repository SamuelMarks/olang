// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room OCaml 5.5 `.mll` lexer specification AST and parser (`olang-lex`).

/// Laurikari Tagged-NFA/TDFA construction, Hopcroft minimization, and OCaml codegen.
mod tdfa_and_emit;

use olang_error::OlangError;
use olang_error::OlangResult;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::path::Path;

pub use self::tdfa_and_emit::generate_ocaml_lexer;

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
