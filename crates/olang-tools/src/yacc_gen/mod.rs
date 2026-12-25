// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room OCaml 5.5 `.mly` ocamlyacc and Menhir surface grammar parser (`olang-yacc`).

/// LALR(1) `FIRST`/item-set table construction, conflict resolution, and `.ml`/`.mli` parser codegen.
mod lalr_and_emit;
/// Menhir parameterized rule monomorphization, `%inline` expansion, and named-binding `$i` rewriting.
mod menhir_lower;

use self::lalr_and_emit::build_lalr_and_render;
use self::menhir_lower::lower_menhir_rules;
use olang_error::OlangError;
use olang_error::OlangResult;
use std::collections::BTreeMap;
use std::path::Path;

/// Maximum template instantiation recursion depth before reporting an unbounded cycle.
const MAX_TEMPLATE_DEPTH: usize = 24;

/// Reserved terminal ID for end-of-stream (`$end`).
const END_TERM_ID: usize = 0;

/// Reserved terminal ID for syntax-error recovery (`error`).
const ERROR_TERM_ID: usize = 1;

/// Operator associativity declared via `%left`, `%right`, or `%nonassoc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssocKind {
    /// Left-associative (`%left`: favors reduce on tie).
    Left,
    /// Right-associative (`%right`: favors shift on tie).
    Right,
    /// Non-associative (`%nonassoc`: removes both shift and reduce on tie).
    NonAssoc,
}

/// Terminal `%token [<ty>] NAME` declaration in a `.mly` specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenDecl {
    /// Capitalized constructor identifier (`PLUS`, `INT`).
    pub name: String,
    /// Optional OCaml payload type expression (`Some("int")`).
    pub payload_ty: Option<String>,
}

/// Single lowered grammar production rule `lhs : sym1 sym2 [%prec TOK] { action }`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProductionRule {
    /// Nonterminal left-hand-side identifier.
    pub lhs: String,
    /// Ordered right-hand-side terminal/nonterminal symbols (empty for epsilon rules).
    pub rhs: Vec<String>,
    /// Optional `%prec <TOKEN>` precedence override.
    pub prec_token: Option<String>,
    /// 1-based line number of `{ action }` in `.mly`.
    pub action_line: usize,
    /// OCaml semantic action text inside `{ ... }` with positional `$1..$n` and location markers.
    pub action_code: String,
}

/// Complete parsed and Menhir-lowered `.mly` parser specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct YaccSpec {
    /// Optional `(start_line, ocaml_code)` from `%{ ... %}`.
    pub header: Option<(usize, String)>,
    /// Ordered `%parameter<M : S>` functor parameter specifications.
    pub parameters: Vec<String>,
    /// Declared terminal tokens.
    pub tokens: Vec<TokenDecl>,
    /// Declared `%start` nonterminal entrypoints.
    pub starts: Vec<String>,
    /// Declared `%type <ty> symbol` annotations (including inferred parameterized types).
    pub symbol_types: BTreeMap<String, String>,
    /// Precedence levels in increasing binding strength `(assoc, tokens)`.
    pub precedences: Vec<(AssocKind, Vec<String>)>,
    /// Lowered concrete grammar production rules after `%%`.
    pub rules: Vec<ProductionRule>,
    /// Optional `(start_line, ocaml_code)` trailer after a second `%%`.
    pub trailer: Option<(usize, String)>,
}

/// Generated `.ml`, `.mli`, and `.output` artifacts produced by `olang-yacc`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct YaccGenerated {
    /// Generated OCaml implementation (`.ml`) source code.
    pub ml_source: String,
    /// Generated OCaml interface (`.mli`) signature code.
    pub mli_source: String,
    /// Detailed LALR(1) automaton state and conflict `.output` report.
    pub report_output: String,
    /// Count of unresolved shift/reduce conflicts defaulted to shift.
    pub shift_reduce_conflicts: usize,
    /// Count of unresolved reduce/reduce conflicts defaulted to earliest rule.
    pub reduce_reduce_conflicts: usize,
}

/// Whether a parsed nonterminal rule carries Menhir's `%inline` modifier.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RuleInlineMode {
    /// Ordinary LALR nonterminal rule.
    Standard,
    /// `%inline` rule expanded into all call sites prior to LALR table construction.
    Inline,
}

/// Raw Menhir symbol expression on a production RHS (`IDENT`, `foo(A, B)`, `X?`, `X*`, `X+`).
#[derive(Clone)]
enum SymExpr {
    /// Atomic terminal, nonterminal, or formal template parameter identifier.
    Sym(String),
    /// Parameterized rule application `head(arg1, arg2, ...)`.
    App(String, Vec<Self>),
}

/// Single RHS element `[x = | ~ =] sym_expr` in an unlowered production alternative.
#[derive(Clone)]
struct RawRhsItem {
    /// Optional semantic variable binder (`Some("x")`).
    binder: Option<String>,
    /// Symbol or parameterized application expression.
    expr: SymExpr,
}

/// Unlowered production alternative `item1 item2 [%prec TOK] { action }`.
#[derive(Clone)]
struct RawAlternative {
    /// Ordered RHS items with optional binders.
    items: Vec<RawRhsItem>,
    /// Optional `%prec <TOKEN>` override.
    prec_token: Option<String>,
    /// 1-based line number of `{ action }`.
    action_line: usize,
    /// Raw OCaml semantic action code.
    action_code: String,
}

/// Unlowered rule group `[%inline] [%public] lhs[(P1, P2)] : alt1 | alt2 [;|;;]`.
struct RawRuleGroup {
    /// Whether `%inline` was specified on this rule group.
    inline_mode: RuleInlineMode,
    /// Nonterminal or template identifier.
    lhs: String,
    /// Formal parameter names (empty for non-parameterized rules).
    params: Vec<String>,
    /// 1-based declaration line number.
    decl_line: usize,
    /// Production alternatives.
    alts: Vec<RawAlternative>,
}

/// Previous significant OCaml token category during semantic-action lexical rewriting.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PrevOcamlTok {
    /// Start of block or after general operator/delimiter.
    Other,
    /// Immediately after `.` (module path or record field projection).
    Dot,
    /// Immediately after `{`, `;`, or keyword `with` (record field label or punning position).
    RecordFieldStart,
    /// Immediately after an identifier or keyword other than `with`.
    Ident,
}

/// Constructs an [`OlangError::ToolGeneration`] diagnostic for `olang-yacc`.
///
/// # Arguments
/// * `path` - `.mly` path.
/// * `line` - 1-based line.
/// * `column` - 1-based column.
/// * `reason` - Error description.
///
/// # Returns
/// [`OlangError::ToolGeneration`].
fn yacc_err(path: &Path, line: usize, column: usize, reason: impl Into<String>) -> OlangError {
    OlangError::ToolGeneration {
        tool: "olang-yacc",
        path: path.to_path_buf(),
        line,
        column,
        reason: reason.into(),
    }
}

/// Parses a `.mly` grammar specification and compiles it into `.ml`, `.mli`, and `.output` texts.
///
/// # Arguments
/// * `mly_path` - Path to `.mly` input file.
/// * `source` - UTF-8 `.mly` grammar text.
///
/// # Returns
/// [`YaccGenerated`] containing `.ml`, `.mli`, `.output`, and conflict counts.
///
/// # Errors
/// Returns [`OlangError::ToolGeneration`] on malformed `.mly` syntax or invalid grammar symbols.
pub fn compile_mly_grammar(mly_path: &Path, source: &str) -> OlangResult<YaccGenerated> {
    let spec = parse_mly_spec(mly_path, source)?;
    build_lalr_and_render(mly_path, &spec)
}

/// Parses raw `.mly` text (including Menhir `%parameter`, `%inline`, named bindings, and templates) into [`YaccSpec`].
///
/// # Arguments
/// * `mly_path` - `.mly` path for diagnostics.
/// * `source` - Raw UTF-8 `.mly` text.
///
/// # Returns
/// Validated and Menhir-lowered [`YaccSpec`].
///
/// # Errors
/// Returns [`OlangError::ToolGeneration`] on syntax errors, missing `%%`, invalid templates/inlines, or missing `%start`/`%type`.
pub fn parse_mly_spec(mly_path: &Path, source: &str) -> OlangResult<YaccSpec> {
    let mut p = MlyParser::new(mly_path, source);
    let mut header: Option<(usize, String)> = None;
    let mut parameters = Vec::new();
    let mut tokens = Vec::new();
    let mut starts = Vec::new();
    let mut symbol_types = BTreeMap::new();
    let mut precedences = Vec::new();

    loop {
        p.skip_ws_and_comments()?;
        if p.is_eof() {
            return Err(p.err("missing '%%' grammar rules section"));
        }
        if p.consume_exact("%%") {
            break;
        }
        if p.peek_str("%{") {
            let (hline, hcode) = p.parse_percent_header()?;
            if let Some((_, existing)) = &mut header {
                existing.push('\n');
                existing.push_str(&hcode);
            } else {
                header = Some((hline, hcode));
            }
            continue;
        }
        p.parse_declaration_line(
            &mut parameters,
            &mut tokens,
            &mut starts,
            &mut symbol_types,
            &mut precedences,
        )?;
    }

    let raw_groups = p.parse_raw_rules_section()?;
    p.skip_ws_and_comments()?;
    let trailer = if p.consume_exact("%%") {
        let line = p.line;
        let rest = p.src.get(p.pos..).unwrap_or("").trim().to_owned();
        if rest.is_empty() {
            None
        } else {
            Some((line, rest))
        }
    } else {
        None
    };

    if starts.is_empty() {
        return Err(yacc_err(
            mly_path,
            1,
            1,
            "at least one '%start' symbol is required",
        ));
    }
    let rules = lower_menhir_rules(mly_path, raw_groups, &starts, &tokens, &mut symbol_types)?;
    for st in &starts {
        if !symbol_types.contains_key(st) {
            return Err(yacc_err(
                mly_path,
                1,
                1,
                format!("start symbol '{st}' requires a '%type <ty> {st}' declaration"),
            ));
        }
        if !rules.iter().any(|r| &r.lhs == st) {
            return Err(yacc_err(
                mly_path,
                1,
                1,
                format!("start symbol '{st}' has no defining grammar rules"),
            ));
        }
    }
    Ok(YaccSpec {
        header,
        parameters,
        tokens,
        starts,
        symbol_types,
        precedences,
        rules,
        trailer,
    })
}

/// Cursor with 1-based `(line, col)` tracking for `.mly` grammar parsing.
struct MlyParser<'a> {
    /// Input `.mly` path.
    path: &'a Path,
    /// Raw UTF-8 source text.
    src: &'a str,
    /// Byte slice view.
    bytes: &'a [u8],
    /// Current byte index.
    pos: usize,
    /// 1-based line number.
    line: usize,
    /// 1-based column number.
    col: usize,
}

impl<'a> MlyParser<'a> {
    /// Creates a new [`MlyParser`].
    ///
    /// # Arguments
    /// * `path` - `.mly` path.
    /// * `src` - Source text.
    ///
    /// # Returns
    /// Initialized [`MlyParser`].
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

    /// Reports whether cursor is at end-of-file.
    ///
    /// # Returns
    /// `true` at EOF.
    const fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    /// Peeks current byte.
    ///
    /// # Returns
    /// `Some(byte)` or `None`.
    fn peek_byte(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    /// Peeks byte at `self.pos + offset`.
    ///
    /// # Arguments
    /// * `offset` - Lookahead byte offset.
    ///
    /// # Returns
    /// `Some(byte)` or `None`.
    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos.saturating_add(offset)).copied()
    }

    /// Checks whether remaining source starts with `prefix`.
    ///
    /// # Arguments
    /// * `prefix` - Literal prefix to check.
    ///
    /// # Returns
    /// `true` if matched.
    fn peek_str(&self, prefix: &str) -> bool {
        self.src
            .get(self.pos..)
            .is_some_and(|s| s.starts_with(prefix))
    }

    /// Consumes exact `prefix` if present.
    ///
    /// # Arguments
    /// * `prefix` - Prefix string.
    ///
    /// # Returns
    /// `true` if consumed.
    fn consume_exact(&mut self, prefix: &str) -> bool {
        if self.peek_str(prefix) {
            for _ in 0..prefix.len() {
                let _ = self.bump();
            }
            true
        } else {
            false
        }
    }

    /// Consumes directive/keyword `kw` only when followed by a non-identifier boundary.
    ///
    /// # Arguments
    /// * `kw` - Keyword string (`"%inline"`, `"%public"`, `"%prec"`).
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

    /// Advances cursor by 1 byte, updating `line` and `col`.
    ///
    /// # Returns
    /// Consumed byte.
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

    /// Builds a [`yacc_err`] at current coordinates.
    ///
    /// # Arguments
    /// * `msg` - Error description.
    ///
    /// # Returns
    /// [`OlangError::ToolGeneration`].
    fn err(&self, msg: impl Into<String>) -> OlangError {
        yacc_err(self.path, self.line, self.col, msg)
    }

    /// Skips whitespace, C-style `/* ... */` comments, and nested OCaml `(* ... *)` comments.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on unterminated comments.
    fn skip_ws_and_comments(&mut self) -> OlangResult<()> {
        loop {
            while let Some(b) = self.peek_byte()
                && b.is_ascii_whitespace()
            {
                let _ = self.bump();
            }
            if self.consume_exact("/*") {
                let l = self.line;
                let c = self.col;
                while !self.consume_exact("*/") {
                    if self.bump().is_none() {
                        return Err(yacc_err(self.path, l, c, "unterminated /* ... */ comment"));
                    }
                }
            } else if self.consume_exact("(*") {
                let l = self.line;
                let c = self.col;
                self.skip_comment_body_in_code(l, c)?;
            } else {
                break;
            }
        }
        Ok(())
    }

    /// Parses `%{ ... %}` OCaml header block.
    ///
    /// # Returns
    /// `(start_line, trimmed_header_code)`.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on unclosed `%{`.
    fn parse_percent_header(&mut self) -> OlangResult<(usize, String)> {
        let start_line = self.line;
        let start_col = self.col;
        let _ = self.consume_exact("%{");
        let body_start = self.pos;
        while !self.peek_str("%}") {
            if self.bump().is_none() {
                return Err(yacc_err(
                    self.path,
                    start_line,
                    start_col,
                    "unclosed '%{' header block",
                ));
            }
        }
        let body_end = self.pos;
        let _ = self.consume_exact("%}");
        let code = self
            .src
            .get(body_start..body_end)
            .unwrap_or("")
            .trim()
            .to_owned();
        Ok((start_line, code))
    }

    /// Parses `<type_or_mod_spec>` enclosed in angle brackets (handling nested `<...>`, `->` arrows, strings, and comments).
    ///
    /// # Returns
    /// Trimmed OCaml type or functor parameter specification string.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on missing, empty, or unclosed `<...>`.
    fn parse_angle_type(&mut self) -> OlangResult<String> {
        let l = self.line;
        let c = self.col;
        if !self.consume_exact("<") {
            return Err(self.err("expected '<type>' annotation"));
        }
        let start = self.pos;
        let mut depth: usize = 1;
        while depth > 0 {
            let Some(b) = self.bump() else {
                return Err(yacc_err(self.path, l, c, "unclosed '<type>' annotation"));
            };
            if b == b'-' && self.peek_byte() == Some(b'>') {
                let _ = self.bump();
            } else if b == b'"' {
                self.skip_double_quoted_in_code(l, c)?;
            } else if b == b'(' && self.peek_byte() == Some(b'*') {
                let _ = self.bump();
                self.skip_comment_body_in_code(l, c)?;
            } else if b == b'<' {
                depth = depth.saturating_add(1);
            } else if b == b'>' {
                depth = depth.saturating_sub(1);
            }
        }
        let end = self.pos.saturating_sub(1);
        let text = self.src.get(start..end).unwrap_or("").trim().to_owned();
        if text.is_empty() {
            return Err(yacc_err(self.path, l, c, "empty '<>' annotation"));
        }
        Ok(text)
    }

    /// Parses a grammar identifier (`[A-Za-z_][A-Za-z0-9_']*`).
    ///
    /// # Returns
    /// Identifier string.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] if no identifier is present.
    fn parse_ident(&mut self) -> OlangResult<String> {
        let start = self.pos;
        let Some(first) = self.peek_byte() else {
            return Err(self.err("expected identifier, found EOF"));
        };
        if !(first.is_ascii_alphabetic() || first == b'_') {
            return Err(self.err("expected grammar identifier"));
        }
        let _ = self.bump();
        while let Some(b) = self.peek_byte()
            && (b.is_ascii_alphanumeric() || b == b'_' || b == b'\'')
        {
            let _ = self.bump();
        }
        Ok(self.src.get(start..self.pos).unwrap_or("").to_owned())
    }

    /// Collects one or more space-separated identifiers on a `%token` / `%start` / `%left` directive line.
    ///
    /// # Returns
    /// Non-empty vector of identifiers.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] if zero identifiers follow the directive.
    fn parse_ident_list_until_directive(&mut self) -> OlangResult<Vec<String>> {
        let mut list = Vec::new();
        loop {
            self.skip_ws_and_comments()?;
            let Some(b) = self.peek_byte() else {
                break;
            };
            if b == b'%' || !(b.is_ascii_alphabetic() || b == b'_') {
                break;
            }
            list.push(self.parse_ident()?);
        }
        if list.is_empty() {
            return Err(self.err("expected at least one symbol name after '%' directive"));
        }
        Ok(list)
    }

    /// Parses one `%parameter`, `%token`, `%start`, `%type`, `%left`, `%right`, or `%nonassoc` declaration.
    ///
    /// # Arguments
    /// * `parameters` - `%parameter<...>` accumulator.
    /// * `tokens` - Token accumulator.
    /// * `starts` - Start-symbol accumulator.
    /// * `symbol_types` - `%type` map accumulator.
    /// * `precedences` - Precedence-level accumulator.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on unknown or malformed `%` directive.
    fn parse_declaration_line(
        &mut self,
        parameters: &mut Vec<String>,
        tokens: &mut Vec<TokenDecl>,
        starts: &mut Vec<String>,
        symbol_types: &mut BTreeMap<String, String>,
        precedences: &mut Vec<(AssocKind, Vec<String>)>,
    ) -> OlangResult<()> {
        if !self.consume_exact("%") {
            return Err(self.err("expected '%' declaration or '%%' separator"));
        }
        let kw = self.parse_ident()?;
        self.skip_ws_and_comments()?;
        match kw.as_str() {
            "parameter" => {
                parameters.push(self.parse_angle_type()?);
            }
            "token" => {
                let payload_ty = if self.peek_byte() == Some(b'<') {
                    Some(self.parse_angle_type()?)
                } else {
                    None
                };
                for name in self.parse_ident_list_until_directive()? {
                    tokens.push(TokenDecl {
                        name,
                        payload_ty: payload_ty.clone(),
                    });
                }
            }
            "start" => {
                let start_ty = if self.peek_byte() == Some(b'<') {
                    Some(self.parse_angle_type()?)
                } else {
                    None
                };
                for sym in self.parse_ident_list_until_directive()? {
                    if let Some(ty) = &start_ty {
                        symbol_types.insert(sym.clone(), ty.clone());
                    }
                    starts.push(sym);
                }
            }
            "type" => {
                let ty = self.parse_angle_type()?;
                for sym in self.parse_ident_list_until_directive()? {
                    symbol_types.insert(sym, ty.clone());
                }
            }
            "left" => {
                precedences.push((AssocKind::Left, self.parse_ident_list_until_directive()?));
            }
            "right" => {
                precedences.push((AssocKind::Right, self.parse_ident_list_until_directive()?));
            }
            "nonassoc" => {
                precedences.push((
                    AssocKind::NonAssoc,
                    self.parse_ident_list_until_directive()?,
                ));
            }
            _ => return Err(self.err(format!("unknown yacc directive '%{kw}'"))),
        }
        Ok(())
    }

    /// Parses all `[%inline] [%public] lhs[(X, Y)] : alt1 | alt2 [;|;;]` rule groups after `%%`.
    ///
    /// # Returns
    /// Vector of [`RawRuleGroup`]s.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on malformed rule headers, parameters, or actions.
    fn parse_raw_rules_section(&mut self) -> OlangResult<Vec<RawRuleGroup>> {
        let mut groups = Vec::new();
        loop {
            self.skip_ws_and_comments()?;
            if self.is_eof() || self.peek_str("%%") {
                break;
            }
            let mut inline_mode = RuleInlineMode::Standard;
            loop {
                self.skip_ws_and_comments()?;
                if self.consume_keyword("%inline") {
                    inline_mode = RuleInlineMode::Inline;
                } else if self.consume_keyword("%public") {
                    // Accepted Menhir visibility modifier (cross-file merging is module-local here).
                } else {
                    break;
                }
            }
            self.skip_ws_and_comments()?;
            let decl_line = self.line;
            let lhs = self.parse_ident()?;
            self.skip_ws_and_comments()?;
            let params = if self.consume_exact("(") {
                self.parse_formal_param_list()?
            } else {
                Vec::new()
            };
            self.skip_ws_and_comments()?;
            if !self.consume_exact(":") {
                return Err(self.err("expected ':' after rule nonterminal"));
            }
            self.skip_ws_and_comments()?;
            let _ = self.consume_exact("|");
            let mut alts = Vec::new();
            loop {
                alts.push(self.parse_raw_alternative()?);
                self.skip_ws_and_comments()?;
                if self.consume_exact("|") {
                    continue;
                }
                while self.consume_exact(";") {
                    self.skip_ws_and_comments()?;
                }
                break;
            }
            groups.push(RawRuleGroup {
                inline_mode,
                lhs,
                params,
                decl_line,
                alts,
            });
        }
        Ok(groups)
    }

    /// Parses `P1, P2, ...)` formal parameter identifiers of a parameterized rule header.
    ///
    /// # Returns
    /// Non-empty parameter identifier list.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on empty parameters or missing `)`.
    fn parse_formal_param_list(&mut self) -> OlangResult<Vec<String>> {
        let mut params = Vec::new();
        loop {
            self.skip_ws_and_comments()?;
            params.push(self.parse_ident()?);
            self.skip_ws_and_comments()?;
            if self.consume_exact(",") {
                continue;
            }
            if self.consume_exact(")") {
                break;
            }
            return Err(self.err("expected ',' or ')' in rule parameter list"));
        }
        Ok(params)
    }

    /// Parses one alternative `[x = sym | ~ = sym | sym]* [%prec TOK] { action }`.
    ///
    /// # Returns
    /// Parsed [`RawAlternative`].
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on malformed RHS elements or missing `{ action }`.
    fn parse_raw_alternative(&mut self) -> OlangResult<RawAlternative> {
        let mut items = Vec::new();
        let mut prec_token = None;
        loop {
            self.skip_ws_and_comments()?;
            if self.peek_byte() == Some(b'{') {
                break;
            }
            if self.consume_keyword("%prec") {
                self.skip_ws_and_comments()?;
                prec_token = Some(self.parse_ident()?);
                continue;
            }
            items.push(self.parse_raw_rhs_item()?);
        }
        let (action_line, action_code) = self.parse_braced_action()?;
        Ok(RawAlternative {
            items,
            prec_token,
            action_line,
            action_code,
        })
    }

    /// Parses one RHS item (`~ = expr`, `x = expr`, `_ = expr`, or bare `expr`).
    ///
    /// # Returns
    /// [`RawRhsItem`].
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on invalid punning or symbol syntax.
    fn parse_raw_rhs_item(&mut self) -> OlangResult<RawRhsItem> {
        if self.consume_exact("~") {
            self.skip_ws_and_comments()?;
            if !self.consume_exact("=") {
                return Err(self.err("expected '=' after '~' punned binder"));
            }
            self.skip_ws_and_comments()?;
            let expr = self.parse_sym_expr()?;
            let binder = Some(pun_binder_name(&expr));
            return Ok(RawRhsItem { binder, expr });
        }
        let first = self.parse_sym_expr()?;
        self.skip_ws_and_comments()?;
        if let SymExpr::Sym(candidate) = &first
            && self.consume_exact("=")
        {
            self.skip_ws_and_comments()?;
            let expr = self.parse_sym_expr()?;
            let binder = if candidate == "_" {
                None
            } else {
                Some(candidate.clone())
            };
            return Ok(RawRhsItem { binder, expr });
        }
        Ok(RawRhsItem {
            binder: None,
            expr: first,
        })
    }

    /// Parses a symbol expression `ident[(arg1, arg2, ...)]` with optional `?`, `*`, `+` postfix modifiers.
    ///
    /// # Returns
    /// Parsed [`SymExpr`].
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on malformed argument lists.
    fn parse_sym_expr(&mut self) -> OlangResult<SymExpr> {
        let head = self.parse_ident()?;
        let mut expr = if self.consume_exact("(") {
            let mut args = Vec::new();
            loop {
                self.skip_ws_and_comments()?;
                args.push(self.parse_sym_expr()?);
                self.skip_ws_and_comments()?;
                if self.consume_exact(",") {
                    continue;
                }
                if self.consume_exact(")") {
                    break;
                }
                return Err(self.err("expected ',' or ')' in parameterized symbol application"));
            }
            SymExpr::App(head, args)
        } else {
            SymExpr::Sym(head)
        };
        loop {
            match self.peek_byte() {
                Some(b'?') => {
                    let _ = self.bump();
                    expr = SymExpr::App(String::from("option"), vec![expr]);
                }
                Some(b'*') => {
                    let _ = self.bump();
                    expr = SymExpr::App(String::from("list"), vec![expr]);
                }
                Some(b'+') => {
                    let _ = self.bump();
                    expr = SymExpr::App(String::from("nonempty_list"), vec![expr]);
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    /// Parses a balanced `{ ... }` semantic action block (aware of OCaml chars, strings, raw strings, and comments).
    ///
    /// # Returns
    /// `(start_line, trimmed_action_code)`.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on unclosed `{`, string, raw string, or comment.
    fn parse_braced_action(&mut self) -> OlangResult<(usize, String)> {
        let l = self.line;
        let c = self.col;
        let _ = self.consume_exact("{");
        let start = self.pos;
        let mut depth: usize = 1;
        let mut prev_ident_char = false;
        while depth > 0 {
            let Some(b) = self.bump() else {
                return Err(yacc_err(self.path, l, c, "unclosed '{' semantic action"));
            };
            match b {
                b'{' => {
                    if !self.try_skip_raw_string_in_code(l, c)? {
                        depth = depth.saturating_add(1);
                    }
                    prev_ident_char = false;
                }
                b'}' => {
                    depth = depth.saturating_sub(1);
                    prev_ident_char = false;
                }
                b'"' => {
                    self.skip_double_quoted_in_code(l, c)?;
                    prev_ident_char = false;
                }
                b'(' if self.peek_byte() == Some(b'*') => {
                    let _ = self.bump();
                    self.skip_comment_body_in_code(l, c)?;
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
        let end = self.pos.saturating_sub(1);
        Ok((l, self.src.get(start..end).unwrap_or("").trim().to_owned()))
    }

    /// Checks if `{` begins an OCaml `{|...|}` / `{id|...|id}` raw string, consuming through `|id}` if so.
    ///
    /// # Arguments
    /// * `line` - Enclosing block line for diagnostics.
    /// * `col` - Enclosing block column for diagnostics.
    ///
    /// # Returns
    /// `Ok(true)` if a raw string was consumed, `Ok(false)` if `{` is an ordinary brace.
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
            if self.consume_exact(&closing) {
                return Ok(true);
            }
            if self.bump().is_none() {
                return Err(yacc_err(
                    self.path,
                    line,
                    col,
                    "unterminated raw string in semantic action",
                ));
            }
        }
    }

    /// Skips the body of `"..."` inside OCaml code or comments.
    ///
    /// # Arguments
    /// * `line` - Opening block line.
    /// * `col` - Opening block column.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on unterminated string literal.
    fn skip_double_quoted_in_code(&mut self, line: usize, col: usize) -> OlangResult<()> {
        loop {
            let Some(b) = self.bump() else {
                return Err(yacc_err(
                    self.path,
                    line,
                    col,
                    "unterminated string literal in semantic action",
                ));
            };
            if b == b'\\' {
                let _ = self.bump();
            } else if b == b'"' {
                return Ok(());
            }
        }
    }

    /// Skips the body of a nested `(* ... *)` OCaml comment (respecting strings inside comments).
    ///
    /// # Arguments
    /// * `line` - Opening comment/action line.
    /// * `col` - Opening comment/action column.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on unterminated comment.
    fn skip_comment_body_in_code(&mut self, line: usize, col: usize) -> OlangResult<()> {
        let mut cdepth: usize = 1;
        while cdepth > 0 {
            let Some(b) = self.bump() else {
                return Err(yacc_err(
                    self.path,
                    line,
                    col,
                    "unterminated (* ... *) comment",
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

    /// Skips `'c'` or `'\...'` character literals without misinterpreting `'a` type variables.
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
        } else if self.peek_byte() != Some(b'\'')
            && self.peek_byte() != Some(b'\n')
            && self.peek_at(1) == Some(b'\'')
        {
            let _ = self.bump();
            let _ = self.bump();
        }
    }
}

/// Derives the lowercase OCaml variable name for Menhir `~ = sym` punning.
///
/// # Arguments
/// * `expr` - Punned [`SymExpr`].
///
/// # Returns
/// Lowercase binder identifier.
fn pun_binder_name(expr: &SymExpr) -> String {
    match expr {
        SymExpr::Sym(s) => s.to_ascii_lowercase(),
        SymExpr::App(head, args) => {
            if let Some(first) = args.first().filter(|_| {
                matches!(
                    head.as_str(),
                    "option" | "ioption" | "boption" | "list" | "nonempty_list"
                )
            }) {
                return pun_binder_name(first);
            }
            head.to_ascii_lowercase()
        }
    }
}
