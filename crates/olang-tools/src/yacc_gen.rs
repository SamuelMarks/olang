// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room OCaml 5.5 LALR(1) and Menhir-compatible parser generator (`olang-yacc`).
//!
//! Parses `.mly` grammar specifications (`%{ header %}`, `%parameter<M : S>`, `%token`,
//! `%token <ty>`, `%start [<ty>]`, `%type <ty>`, `%left` / `%right` / `%nonassoc`, `%%`,
//! `%inline` / `%public` rules, Menhir named bindings `x = sym` and `~ = sym` punning,
//! parameterized rules `option(X)` / `X?`, `list(X)` / `X*`, `nonempty_list(X)` / `X+`,
//! `separated_list`, `separated_nonempty_list`, `delimited`, `preceded`, `terminated`,
//! `pair`, `separated_pair`, and user-defined templates `foo(X, Y): ...`, `$startpos` /
//! `$endpos` / `$loc`, `Parsing` position tables, `exception Error`, and `error` recovery)
//! into valid `.ml` + `.mli` parser modules alongside an optional `.output` report.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use olang_error::{OlangError, OlangResult};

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

/// Stored user-defined parameterized rule template `name(P1, ...): ...`.
#[derive(Clone)]
struct TemplateDef {
    /// Whether the template was marked `%inline`.
    inline_mode: RuleInlineMode,
    /// Formal parameter identifiers.
    params: Vec<String>,
    /// Template alternatives.
    alts: Vec<RawAlternative>,
}

/// Concrete (monomorphized) rule prior to `%inline` expansion.
#[derive(Clone)]
struct ConcreteRule {
    /// Whether this concrete nonterminal should be inlined.
    inline_mode: RuleInlineMode,
    /// Concrete production rule with positional `$1..$n` markers.
    prod: ProductionRule,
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

/// LR(0) item `(augmented_rule_idx, dot_offset)`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Lr0Item {
    /// Index into `GrammarTables::aug_rules`.
    rule_idx: usize,
    /// Dot offset in `rhs`.
    dot: usize,
}

/// Closed LALR(1) state mapping each [`Lr0Item`] to its lookahead terminal IDs.
type LalrState = BTreeMap<Lr0Item, BTreeSet<usize>>;

/// State transition table `(from_state, symbol) -> to_state`.
type TransitionMap = BTreeMap<(usize, String), usize>;

/// Action table cell in the compiled LALR(1) automaton.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ParseAction {
    /// Shift lookahead terminal and push `next_state`.
    Shift(usize),
    /// Reduce by augmented rule `rule_idx`.
    Reduce(usize),
    /// Accept augmented start production.
    Accept,
}

/// Augmented rule representation used during LALR(1) table construction.
struct AugRule {
    /// LHS nonterminal name (`"__start_0"` for synthetic start rules).
    lhs: String,
    /// RHS symbol names.
    rhs: Vec<String>,
    /// `Some(user_rule_idx)` for user productions, `None` for synthetic `__start` rules.
    user_idx: Option<usize>,
}

/// Indexed grammar metadata and `FIRST` / `NULLABLE` tables for LALR(1) construction.
struct GrammarTables {
    /// Augmented rules (`0..starts.len()` are synthetic start rules).
    aug_rules: Vec<AugRule>,
    /// Terminal set including `"$end"` (`0`), `"error"` (`1`), and `%token`s (`2..`).
    term_ids: BTreeMap<String, usize>,
    /// Ordered terminal names indexed by terminal ID.
    term_names: Vec<String>,
    /// Nonterminal set.
    nonterms: BTreeSet<String>,
    /// Nullable nonterminal set.
    nullable: BTreeSet<String>,
    /// `FIRST` terminal ID sets per symbol.
    first: BTreeMap<String, BTreeSet<usize>>,
    /// Precedence lookup `token_name -> (level 1.., AssocKind)`.
    prec_map: BTreeMap<String, (usize, AssocKind)>,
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

/// Lowers Menhir parameterized templates, named bindings, and `%inline` rules into concrete [`ProductionRule`]s.
///
/// # Arguments
/// * `mly_path` - `.mly` path for diagnostics.
/// * `raw_groups` - Parsed [`RawRuleGroup`] list.
/// * `starts` - Declared `%start` symbols.
/// * `tokens` - Declared `%token` list.
/// * `symbol_types` - Mutable `%type` map (updated with inferred types of built-in parameterized instances).
///
/// # Returns
/// Flattened concrete [`ProductionRule`] vector.
///
/// # Errors
/// Returns [`OlangError::ToolGeneration`] on arity mismatch, `%start` `%inline`, or cyclic templates/inlines.
fn lower_menhir_rules(
    mly_path: &Path,
    raw_groups: Vec<RawRuleGroup>,
    starts: &[String],
    tokens: &[TokenDecl],
    symbol_types: &mut BTreeMap<String, String>,
) -> OlangResult<Vec<ProductionRule>> {
    let mut templates: BTreeMap<String, TemplateDef> = BTreeMap::new();
    let mut non_param_groups: Vec<RawRuleGroup> = Vec::new();

    for grp in raw_groups {
        if grp.params.is_empty() {
            if grp.inline_mode == RuleInlineMode::Inline && starts.contains(&grp.lhs) {
                return Err(yacc_err(
                    mly_path,
                    grp.decl_line,
                    1,
                    format!("start symbol '{}' cannot be declared '%inline'", grp.lhs),
                ));
            }
            non_param_groups.push(grp);
        } else {
            if starts.contains(&grp.lhs) {
                return Err(yacc_err(
                    mly_path,
                    grp.decl_line,
                    1,
                    format!("start symbol '{}' cannot be parameterized", grp.lhs),
                ));
            }
            templates.insert(
                grp.lhs,
                TemplateDef {
                    inline_mode: grp.inline_mode,
                    params: grp.params,
                    alts: grp.alts,
                },
            );
        }
    }

    let mut mono = Monomorphizer {
        mly_path,
        templates: &templates,
        tokens,
        symbol_types,
        instantiated: BTreeSet::new(),
        concrete: Vec::new(),
    };
    for grp in &non_param_groups {
        for alt in &grp.alts {
            let c_rule = mono.lower_alternative(&grp.lhs, grp.inline_mode, alt, 0)?;
            mono.concrete.push(c_rule);
        }
    }
    expand_inline_rules(mly_path, mono.concrete)
}

/// Stateful monomorphizer instantiating built-in and user-defined parameterized Menhir rules.
struct Monomorphizer<'a> {
    /// `.mly` path for error reporting.
    mly_path: &'a Path,
    /// User-defined parameterized templates.
    templates: &'a BTreeMap<String, TemplateDef>,
    /// Declared `%token`s for payload type lookup.
    tokens: &'a [TokenDecl],
    /// Mutable `%type` map.
    symbol_types: &'a mut BTreeMap<String, String>,
    /// Mangled nonterminal names already instantiated or in progress.
    instantiated: BTreeSet<String>,
    /// Lowered concrete rules accumulator.
    concrete: Vec<ConcreteRule>,
}

impl Monomorphizer<'_> {
    /// Lowers one [`RawAlternative`] into a [`ConcreteRule`] with monomorphized RHS symbols and `$1..$n` actions.
    ///
    /// # Arguments
    /// * `lhs` - Concrete LHS nonterminal name.
    /// * `inline_mode` - [`RuleInlineMode`].
    /// * `alt` - Raw alternative.
    /// * `depth` - Current template instantiation depth.
    ///
    /// # Returns
    /// Lowered [`ConcreteRule`].
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on template errors.
    fn lower_alternative(
        &mut self,
        lhs: &str,
        inline_mode: RuleInlineMode,
        alt: &RawAlternative,
        depth: usize,
    ) -> OlangResult<ConcreteRule> {
        let mut rhs = Vec::with_capacity(alt.items.len());
        let mut binders = BTreeMap::new();
        for (idx, item) in alt.items.iter().enumerate() {
            let sym = self.resolve_sym_expr(&item.expr, alt.action_line, depth)?;
            if let Some(bname) = &item.binder {
                binders.insert(bname.clone(), idx.saturating_add(1));
            }
            rhs.push(sym);
        }
        let rewritten = rewrite_named_bindings_in_action(&alt.action_code, &binders);
        Ok(ConcreteRule {
            inline_mode,
            prod: ProductionRule {
                lhs: lhs.to_owned(),
                rhs,
                prec_token: alt.prec_token.clone(),
                action_line: alt.action_line,
                action_code: rewritten,
            },
        })
    }

    /// Resolves a [`SymExpr`] to a concrete symbol name, instantiating parameterized rules on demand.
    ///
    /// # Arguments
    /// * `expr` - Symbol expression.
    /// * `line` - Source line for diagnostics.
    /// * `depth` - Recursion depth.
    ///
    /// # Returns
    /// Concrete terminal or nonterminal name.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on unknown template, arity mismatch, or unbounded recursion.
    fn resolve_sym_expr(
        &mut self,
        expr: &SymExpr,
        line: usize,
        depth: usize,
    ) -> OlangResult<String> {
        if depth > MAX_TEMPLATE_DEPTH {
            return Err(yacc_err(
                self.mly_path,
                line,
                1,
                "cyclic or unbounded parameterized rule instantiation",
            ));
        }
        match expr {
            SymExpr::Sym(name) => Ok(name.clone()),
            SymExpr::App(head, raw_args) => {
                let mut concrete_args = Vec::with_capacity(raw_args.len());
                for a in raw_args {
                    concrete_args.push(self.resolve_sym_expr(a, line, depth.saturating_add(1))?);
                }
                let mangled = mangle_template_instance(head, &concrete_args);
                if self.instantiated.insert(mangled.clone()) {
                    if let Some(user_tpl) = self.templates.get(head).cloned() {
                        self.instantiate_user_template(
                            head,
                            &mangled,
                            &user_tpl,
                            &concrete_args,
                            line,
                            depth.saturating_add(1),
                        )?;
                    } else {
                        self.instantiate_builtin_template(
                            head,
                            &mangled,
                            &concrete_args,
                            line,
                            depth.saturating_add(1),
                        )?;
                    }
                }
                Ok(mangled)
            }
        }
    }

    /// Instantiates a user-defined parameterized rule template `head(P1, ...)` for `concrete_args`.
    ///
    /// # Arguments
    /// * `head` - Template rule name.
    /// * `mangled` - Concrete mangled nonterminal name.
    /// * `tpl` - [`TemplateDef`].
    /// * `concrete_args` - Resolved concrete argument symbols.
    /// * `line` - Call-site line for diagnostics.
    /// * `depth` - Recursion depth.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on parameter arity mismatch.
    fn instantiate_user_template(
        &mut self,
        head: &str,
        mangled: &str,
        tpl: &TemplateDef,
        concrete_args: &[String],
        line: usize,
        depth: usize,
    ) -> OlangResult<()> {
        if tpl.params.len() != concrete_args.len() {
            return Err(yacc_err(
                self.mly_path,
                line,
                1,
                format!(
                    "parameterized rule '{head}' expects {} argument(s), found {}",
                    tpl.params.len(),
                    concrete_args.len()
                ),
            ));
        }
        let subst: BTreeMap<&str, &str> = tpl
            .params
            .iter()
            .zip(concrete_args.iter())
            .map(|(p, a)| (p.as_str(), a.as_str()))
            .collect();
        for alt in &tpl.alts {
            let sub_items: Vec<RawRhsItem> = alt
                .items
                .iter()
                .map(|it| RawRhsItem {
                    binder: it.binder.clone(),
                    expr: subst_sym_expr(&it.expr, &subst),
                })
                .collect();
            let sub_alt = RawAlternative {
                items: sub_items,
                prec_token: alt.prec_token.clone(),
                action_line: alt.action_line,
                action_code: alt.action_code.clone(),
            };
            let lowered = self.lower_alternative(mangled, tpl.inline_mode, &sub_alt, depth)?;
            self.concrete.push(lowered);
        }
        Ok(())
    }

    /// Instantiates a built-in Menhir standard-library parameterized rule (`option`, `list`, `separated_list`, ...).
    ///
    /// # Arguments
    /// * `head` - Built-in template name.
    /// * `mangled` - Mangled concrete nonterminal name.
    /// * `args` - Resolved concrete argument symbols.
    /// * `line` - Call-site line number.
    /// * `depth` - Recursion depth.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on unknown template name or wrong argument count.
    fn instantiate_builtin_template(
        &mut self,
        head: &str,
        mangled: &str,
        args: &[String],
        line: usize,
        depth: usize,
    ) -> OlangResult<()> {
        let req_arity = match head {
            "option" | "ioption" | "boption" | "list" | "nonempty_list" => 1_usize,
            "separated_list" | "separated_nonempty_list" | "preceded" | "terminated" | "pair" => 2,
            "delimited" | "separated_pair" => 3,
            _ => {
                return Err(yacc_err(
                    self.mly_path,
                    line,
                    1,
                    format!("unknown parameterized rule '{head}'"),
                ));
            }
        };
        if args.len() != req_arity {
            return Err(yacc_err(
                self.mly_path,
                line,
                1,
                format!(
                    "built-in rule '{head}' expects {req_arity} argument(s), found {}",
                    args.len()
                ),
            ));
        }
        let a0 = args.first().cloned().unwrap_or_default();
        let a1 = args.get(1).cloned().unwrap_or_default();
        let a2 = args.get(2).cloned().unwrap_or_default();
        self.record_builtin_type(head, mangled, &a0, &a1, &a2);
        self.emit_builtin_productions(head, mangled, (&a0, &a1, &a2), line, depth)
    }

    /// Appends the concrete grammar productions for validated built-in template `head`.
    ///
    /// # Arguments
    /// * `head` - Validated built-in rule name.
    /// * `mangled` - Concrete mangled nonterminal name.
    /// * `arg_triple` - Resolved `(arg0, arg1, arg2)` symbol tuple.
    /// * `line` - Call-site line number.
    /// * `depth` - Recursion depth.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] if recursive helper instantiation fails.
    fn emit_builtin_productions(
        &mut self,
        head: &str,
        mangled: &str,
        arg_triple: (&str, &str, &str),
        line: usize,
        depth: usize,
    ) -> OlangResult<()> {
        let (a0, a1, a2) = (
            arg_triple.0.to_owned(),
            arg_triple.1.to_owned(),
            arg_triple.2.to_owned(),
        );
        let mut push = |imode: RuleInlineMode, rhs: Vec<String>, code: &str| {
            self.concrete.push(ConcreteRule {
                inline_mode: imode,
                prod: ProductionRule {
                    lhs: mangled.to_owned(),
                    rhs,
                    prec_token: None,
                    action_line: line,
                    action_code: code.to_owned(),
                },
            });
        };
        match head {
            "option" => {
                push(RuleInlineMode::Standard, Vec::new(), "None");
                push(RuleInlineMode::Standard, vec![a0], "Some $1");
            }
            "ioption" => {
                push(RuleInlineMode::Inline, Vec::new(), "None");
                push(RuleInlineMode::Inline, vec![a0], "Some $1");
            }
            "boption" => {
                push(RuleInlineMode::Standard, Vec::new(), "false");
                push(RuleInlineMode::Standard, vec![a0], "true");
            }
            "list" => {
                push(RuleInlineMode::Standard, Vec::new(), "[]");
                push(
                    RuleInlineMode::Standard,
                    vec![a0, mangled.to_owned()],
                    "$1 :: $2",
                );
            }
            "nonempty_list" => {
                push(RuleInlineMode::Standard, vec![a0.clone()], "[$1]");
                push(
                    RuleInlineMode::Standard,
                    vec![a0, mangled.to_owned()],
                    "$1 :: $2",
                );
            }
            "separated_nonempty_list" => {
                push(RuleInlineMode::Standard, vec![a1.clone()], "[$1]");
                push(
                    RuleInlineMode::Standard,
                    vec![a1, a0, mangled.to_owned()],
                    "$1 :: $3",
                );
            }
            "separated_list" => {
                let inner_app = SymExpr::App(
                    String::from("separated_nonempty_list"),
                    vec![SymExpr::Sym(a0), SymExpr::Sym(a1)],
                );
                let snl = self.resolve_sym_expr(&inner_app, line, depth)?;
                let mut push_sl = |rhs: Vec<String>, code: &str| {
                    self.concrete.push(ConcreteRule {
                        inline_mode: RuleInlineMode::Standard,
                        prod: ProductionRule {
                            lhs: mangled.to_owned(),
                            rhs,
                            prec_token: None,
                            action_line: line,
                            action_code: code.to_owned(),
                        },
                    });
                };
                push_sl(Vec::new(), "[]");
                push_sl(vec![snl], "$1");
            }
            "preceded" => push(RuleInlineMode::Standard, vec![a0, a1], "$2"),
            "terminated" => push(RuleInlineMode::Standard, vec![a0, a1], "$1"),
            "delimited" => push(RuleInlineMode::Standard, vec![a0, a1, a2], "$2"),
            "pair" => push(RuleInlineMode::Standard, vec![a0, a1], "($1, $2)"),
            _ => push(RuleInlineMode::Standard, vec![a0, a1, a2], "($1, $3)"),
        }
        Ok(())
    }

    /// Propagates inferred OCaml `%type` onto a built-in parameterized nonterminal when argument types are known.
    ///
    /// # Arguments
    /// * `head` - Built-in rule name.
    /// * `mangled` - Concrete mangled nonterminal name.
    /// * `a0` - First argument symbol.
    /// * `a1` - Second argument symbol.
    /// * `a2` - Third argument symbol.
    fn record_builtin_type(&mut self, head: &str, mangled: &str, a0: &str, a1: &str, a2: &str) {
        let lookup = |sym: &str, toks: &[TokenDecl], types: &BTreeMap<String, String>| {
            toks.iter()
                .find(|t| t.name == sym)
                .and_then(|t| t.payload_ty.clone())
                .or_else(|| types.get(sym).cloned())
        };
        let t0 = lookup(a0, self.tokens, self.symbol_types);
        let t1 = lookup(a1, self.tokens, self.symbol_types);
        let t2 = lookup(a2, self.tokens, self.symbol_types);
        let inferred = match head {
            "option" | "ioption" => t0.map(|t| format!("({t}) option")),
            "boption" => Some(String::from("bool")),
            "list" | "nonempty_list" => t0.map(|t| format!("({t}) list")),
            "separated_list" | "separated_nonempty_list" => t1.map(|t| format!("({t}) list")),
            "preceded" | "delimited" => t1,
            "terminated" => t0,
            "pair" => t0.zip(t1).map(|(x, y)| format!("({x}) * ({y})")),
            _ => t0.zip(t2).map(|(x, y)| format!("({x}) * ({y})")),
        };
        if let Some(ty) = inferred {
            self.symbol_types.entry(mangled.to_owned()).or_insert(ty);
        }
    }
}

/// Substitutes formal parameter symbols in `expr` using `subst`.
///
/// # Arguments
/// * `expr` - Template body [`SymExpr`].
/// * `subst` - Map `formal_param -> concrete_symbol`.
///
/// # Returns
/// Substituted [`SymExpr`].
fn subst_sym_expr(expr: &SymExpr, subst: &BTreeMap<&str, &str>) -> SymExpr {
    match expr {
        SymExpr::Sym(s) => {
            let mapped = subst.get(s.as_str()).copied().unwrap_or(s.as_str());
            SymExpr::Sym(mapped.to_owned())
        }
        SymExpr::App(h, args) => {
            let mapped_h = subst.get(h.as_str()).copied().unwrap_or(h.as_str());
            let mapped_args = args.iter().map(|a| subst_sym_expr(a, subst)).collect();
            SymExpr::App(mapped_h.to_owned(), mapped_args)
        }
    }
}

/// Builds a deterministic mangled nonterminal identifier for `head(arg1, arg2, ...)`.
///
/// # Arguments
/// * `head` - Template identifier.
/// * `args` - Concrete symbol argument slice.
///
/// # Returns
/// Valid OCaml lowercase nonterminal identifier.
fn mangle_template_instance(head: &str, args: &[String]) -> String {
    let mut out = format!("__menhir_{head}");
    for a in args {
        out.push_str("__");
        out.push_str(a);
    }
    out
}

/// Validates acyclicity of `%inline` rules and expands them into all call sites.
///
/// # Arguments
/// * `mly_path` - `.mly` path for cycle diagnostics.
/// * `rules` - Lowered [`ConcreteRule`] list.
///
/// # Returns
/// Concrete [`ProductionRule`]s with all `%inline` nonterminals eliminated.
///
/// # Errors
/// Returns [`OlangError::ToolGeneration`] if `%inline` rules form a cycle.
fn expand_inline_rules(
    mly_path: &Path,
    rules: Vec<ConcreteRule>,
) -> OlangResult<Vec<ProductionRule>> {
    let mut inline_defs: BTreeMap<String, Vec<ProductionRule>> = BTreeMap::new();
    let mut standard_rules: Vec<ProductionRule> = Vec::new();
    for cr in rules {
        match cr.inline_mode {
            RuleInlineMode::Inline => {
                inline_defs
                    .entry(cr.prod.lhs.clone())
                    .or_default()
                    .push(cr.prod);
            }
            RuleInlineMode::Standard => standard_rules.push(cr.prod),
        }
    }
    if inline_defs.is_empty() {
        return Ok(standard_rules);
    }
    validate_no_inline_cycles(mly_path, &inline_defs)?;

    let mut uid_counter = 0_usize;
    let mut expanded_out = Vec::new();
    let mut worklist = standard_rules;
    while let Some(rule) = worklist.pop() {
        let inline_pos = rule.rhs.iter().position(|s| inline_defs.contains_key(s));
        if let Some(pos) = inline_pos {
            let inl_sym = rule.rhs.get(pos).cloned().unwrap_or_default();
            for sub in inline_defs.get(&inl_sym).map_or(&[][..], Vec::as_slice) {
                uid_counter = uid_counter.saturating_add(1);
                worklist.push(splice_inline_production(&rule, pos, sub, uid_counter));
            }
        } else {
            expanded_out.push(rule);
        }
    }
    expanded_out.reverse();
    Ok(expanded_out)
}

/// Checks that `%inline` nonterminals do not reference themselves directly or transitively.
///
/// # Arguments
/// * `mly_path` - `.mly` path for error diagnostics.
/// * `inline_defs` - Map of `%inline` nonterminal names to their productions.
///
/// # Errors
/// Returns [`OlangError::ToolGeneration`] if a cycle exists among `%inline` rules.
fn validate_no_inline_cycles(
    mly_path: &Path,
    inline_defs: &BTreeMap<String, Vec<ProductionRule>>,
) -> OlangResult<()> {
    // Kahn topological check over the %inline-to-%inline dependency subgraph.
    let mut in_deg: BTreeMap<&str, usize> = BTreeMap::new();
    let mut rev_adj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (lhs, prods) in inline_defs {
        let mut deps = BTreeSet::new();
        for p in prods {
            for sym in &p.rhs {
                if let Some((dep_k, _)) = inline_defs.get_key_value(sym.as_str()) {
                    deps.insert(dep_k.as_str());
                }
            }
        }
        in_deg.insert(lhs.as_str(), deps.len());
        for d in deps {
            rev_adj.entry(d).or_default().push(lhs.as_str());
        }
    }
    let mut ready: Vec<&str> = in_deg
        .iter()
        .filter_map(|(&k, &deg)| (deg == 0).then_some(k))
        .collect();
    let mut visited = 0_usize;
    while let Some(n) = ready.pop() {
        visited = visited.saturating_add(1);
        for &user in rev_adj.get(n).map_or(&[][..], Vec::as_slice) {
            let _ = in_deg.get_mut(user).map(|deg| {
                *deg = deg.saturating_sub(1);
                if *deg == 0 {
                    ready.push(user);
                }
            });
        }
    }
    if visited < inline_defs.len() {
        return Err(yacc_err(
            mly_path,
            1,
            1,
            "cyclic '%inline' rule definition detected",
        ));
    }
    Ok(())
}

/// Splices `%inline` production `sub` into `outer` at 0-based RHS index `pos`.
///
/// # Arguments
/// * `outer` - Host production rule containing an `%inline` call at `pos`.
/// * `pos` - 0-based index of the inlined nonterminal in `outer.rhs`.
/// * `sub` - Inlined production alternative.
/// * `uid` - Unique binder suffix avoiding identifier collisions.
///
/// # Returns
/// Spliced [`ProductionRule`].
fn splice_inline_production(
    outer: &ProductionRule,
    pos: usize,
    sub: &ProductionRule,
    uid: usize,
) -> ProductionRule {
    let k_len = sub.rhs.len();
    let mut new_rhs = Vec::with_capacity(outer.rhs.len().saturating_add(k_len));
    new_rhs.extend_from_slice(outer.rhs.get(..pos).unwrap_or(&[]));
    new_rhs.extend_from_slice(&sub.rhs);
    new_rhs.extend_from_slice(outer.rhs.get(pos.saturating_add(1)..).unwrap_or(&[]));

    let (start_pos_expr, end_pos_expr) = if k_len > 0 {
        let first_idx = pos.saturating_add(1);
        let last_idx = pos.saturating_add(k_len);
        (
            format!("$startpos(${first_idx})"),
            format!("$endpos(${last_idx})"),
        )
    } else if pos > 0 {
        (format!("$endpos(${pos})"), format!("$endpos(${pos})"))
    } else {
        (String::from("$startpos"), String::from("$startpos"))
    };

    let shifted_sub =
        shift_inline_callee_dollars(&sub.action_code, pos, &start_pos_expr, &end_pos_expr);
    let inl_var = format!("__yy_inl_{uid}");
    let shifted_outer = shift_inline_caller_dollars(
        &outer.action_code,
        pos.saturating_add(1),
        k_len,
        &inl_var,
        &start_pos_expr,
        &end_pos_expr,
    );
    let combined_action = format!("let {inl_var} = ({shifted_sub}) in ({shifted_outer})");

    ProductionRule {
        lhs: outer.lhs.clone(),
        rhs: new_rhs,
        prec_token: outer.prec_token.clone().or_else(|| sub.prec_token.clone()),
        action_line: outer.action_line,
        action_code: combined_action,
    }
}

/// Shifts positional `$j` and `$startpos`/`$endpos`/`$loc` inside an `%inline` callee action by `+offset`.
///
/// # Arguments
/// * `code` - Callee action code.
/// * `offset` - 0-based splice position in caller RHS.
/// * `whole_start` - Replacement for `$startpos` of the inlined rule.
/// * `whole_end` - Replacement for `$endpos` of the inlined rule.
///
/// # Returns
/// Shifted OCaml expression string.
fn shift_inline_callee_dollars(
    code: &str,
    offset: usize,
    whole_start: &str,
    whole_end: &str,
) -> String {
    transform_dollar_tokens(code, &mut |tok| match tok {
        DollarTok::Val(j) => format!("${}", j.saturating_add(offset)),
        DollarTok::StartPos(None) => whole_start.to_owned(),
        DollarTok::EndPos(None) => whole_end.to_owned(),
        DollarTok::Loc(None) => format!("({whole_start}, {whole_end})"),
        DollarTok::StartPos(Some(j)) => format!("$startpos(${})", j.saturating_add(offset)),
        DollarTok::EndPos(Some(j)) => format!("$endpos(${})", j.saturating_add(offset)),
        DollarTok::Loc(Some(j)) => format!("$loc(${})", j.saturating_add(offset)),
    })
}

/// Rewrites `$target_one` to `inl_var` and shifts `$d` (`d > target_one`) by `k_len - 1` in caller action `code`.
///
/// # Arguments
/// * `code` - Caller action code.
/// * `target_one` - 1-based index of the spliced `%inline` nonterminal.
/// * `k_len` - Number of RHS symbols in the spliced `%inline` production.
/// * `inl_var` - Temporary `let`-bound variable holding the inlined semantic value.
/// * `item_start` - Start-position marker for `target_one`.
/// * `item_end` - End-position marker for `target_one`.
///
/// # Returns
/// Rewritten caller action string.
fn shift_inline_caller_dollars(
    code: &str,
    target_one: usize,
    k_len: usize,
    inl_var: &str,
    item_start: &str,
    item_end: &str,
) -> String {
    let remap_idx = |idx: usize| -> usize {
        if idx < target_one {
            idx
        } else {
            idx.saturating_add(k_len).saturating_sub(1)
        }
    };
    transform_dollar_tokens(code, &mut |tok| match tok {
        DollarTok::Val(i) => {
            if i == target_one {
                inl_var.to_owned()
            } else {
                format!("${}", remap_idx(i))
            }
        }
        DollarTok::StartPos(None) => String::from("$startpos"),
        DollarTok::EndPos(None) => String::from("$endpos"),
        DollarTok::Loc(None) => String::from("$loc"),
        DollarTok::StartPos(Some(i)) => {
            if i == target_one {
                item_start.to_owned()
            } else {
                format!("$startpos(${})", remap_idx(i))
            }
        }
        DollarTok::EndPos(Some(i)) => {
            if i == target_one {
                item_end.to_owned()
            } else {
                format!("$endpos(${})", remap_idx(i))
            }
        }
        DollarTok::Loc(Some(i)) => {
            if i == target_one {
                format!("({item_start}, {item_end})")
            } else {
                format!("$loc(${})", remap_idx(i))
            }
        }
    })
}

/// Parsed `$1`, `$startpos`, `$endpos`, or `$loc` token inside a semantic action.
enum DollarTok {
    /// Positional semantic value `$i` (`i >= 1`).
    Val(usize),
    /// `$startpos` (`None`) or `$startpos($i)` (`Some(i)`).
    StartPos(Option<usize>),
    /// `$endpos` (`None`) or `$endpos($i)` (`Some(i)`).
    EndPos(Option<usize>),
    /// `$loc` (`None`) or `$loc($i)` (`Some(i)`).
    Loc(Option<usize>),
}

/// Rewrites Menhir named bindings (`x`, `~x`, `{ x }`, `$startpos(x)`, `$endpos(x)`, `$loc(x)`) into positional `$i` forms.
///
/// Preserves OCaml string literals, `{|...|}` raw strings, `'c'` char literals, `'x` type variables,
/// `` `x `` polymorphic variant tags, `(* ... *)` comments, `r.x` projections, and `{ x = ... }` record labels.
///
/// # Arguments
/// * `code` - Raw semantic action string.
/// * `binders` - Map `var_name -> 1_based_rhs_index`.
///
/// # Returns
/// Action string normalized to positional `$i` markers.
fn rewrite_named_bindings_in_action(code: &str, binders: &BTreeMap<String, usize>) -> String {
    if binders.is_empty() {
        return code.to_owned();
    }
    let bytes = code.as_bytes();
    let mut out = String::with_capacity(code.len().saturating_add(16));
    let mut i = 0_usize;
    let mut prev_tok = PrevOcamlTok::Other;

    while let Some(&b) = bytes.get(i) {
        if let Some(next_i) = copy_ocaml_non_code_atom(code, i, &mut out) {
            i = next_i;
            continue;
        }
        if b.is_ascii_whitespace() {
            out.push(char::from(b));
            i = i.saturating_add(1);
            continue;
        }
        if (b == b'~' || b == b'?')
            && let Some((id, after_id)) = scan_ident_at(code, i.saturating_add(1))
        {
            out.push(char::from(b));
            out.push_str(id);
            if bytes.get(after_id) == Some(&b':') {
                out.push(':');
                i = after_id.saturating_add(1);
            } else {
                if let Some(&pos_idx) = binders.get(id) {
                    let _ = write!(out, ":${pos_idx}");
                }
                i = after_id;
            }
            prev_tok = PrevOcamlTok::Other;
            continue;
        }
        if b == b'$'
            && let Some((kw, arg_name, after_call)) = scan_named_pos_macro(code, i)
            && let Some(&pos_idx) = binders.get(arg_name)
        {
            let _ = write!(out, "${kw}(${pos_idx})");
            i = after_call;
            prev_tok = PrevOcamlTok::Other;
            continue;
        }
        if let Some((id, after_id)) = scan_ident_at(code, i) {
            emit_rewritten_ident(code, id, after_id, prev_tok, binders, &mut out);
            prev_tok = if id == "with" {
                PrevOcamlTok::RecordFieldStart
            } else {
                PrevOcamlTok::Ident
            };
            i = after_id;
            continue;
        }
        out.push(char::from(b));
        prev_tok = match b {
            b'.' => PrevOcamlTok::Dot,
            b'{' | b';' => PrevOcamlTok::RecordFieldStart,
            _ => PrevOcamlTok::Other,
        };
        i = i.saturating_add(1);
    }
    out
}

/// Emits an identifier `id` either verbatim, expanded for `{ id }` record punning, or rewritten to `$i`.
///
/// # Arguments
/// * `code` - Full action string for lookahead after `after_id`.
/// * `id` - Scanned identifier.
/// * `after_id` - Byte offset immediately past `id`.
/// * `prev_tok` - Preceding significant token kind.
/// * `binders` - Map `var_name -> 1_based_index`.
/// * `out` - Destination buffer.
fn emit_rewritten_ident(
    code: &str,
    id: &str,
    after_id: usize,
    prev_tok: PrevOcamlTok,
    binders: &BTreeMap<String, usize>,
    out: &mut String,
) {
    let Some(&pos_idx) = binders.get(id) else {
        out.push_str(id);
        return;
    };
    if prev_tok == PrevOcamlTok::Dot {
        out.push_str(id);
        return;
    }
    if prev_tok == PrevOcamlTok::RecordFieldStart {
        let next_non_ws = skip_ws_and_ocaml_comments_idx(code, after_id);
        let next_b = code.as_bytes().get(next_non_ws).copied();
        let next_b2 = code.as_bytes().get(next_non_ws.saturating_add(1)).copied();
        let is_single_eq = next_b == Some(b'=')
            && !next_b2.is_some_and(|c| {
                matches!(
                    c,
                    b'=' | b'<' | b'>' | b'@' | b'^' | b'|' | b'&' | b'+' | b'-' | b'*' | b'/'
                )
            });
        if is_single_eq {
            out.push_str(id);
            return;
        }
        if matches!(next_b, Some(b';' | b'}')) {
            let _ = write!(out, "{id} = ${pos_idx}");
            return;
        }
    }
    let _ = write!(out, "${pos_idx}");
}

/// Scans `$startpos(name)`, `$endpos(name)`, or `$loc(name)` starting at `idx`.
///
/// # Arguments
/// * `code` - Action string.
/// * `idx` - Byte offset of `$`.
///
/// # Returns
/// `Some((macro_kw, arg_ident, byte_offset_after_rparen))` if matched.
fn scan_named_pos_macro(code: &str, idx: usize) -> Option<(&str, &str, usize)> {
    let rest = code.get(idx.saturating_add(1)..)?;
    let kw = ["startpos", "endpos", "loc"]
        .into_iter()
        .find(|k| rest.starts_with(k))?;
    let mut cur = idx.saturating_add(1).saturating_add(kw.len());
    cur = skip_ws_and_ocaml_comments_idx(code, cur);
    if code.as_bytes().get(cur) != Some(&b'(') {
        return None;
    }
    cur = skip_ws_and_ocaml_comments_idx(code, cur.saturating_add(1));
    let (arg_id, after_arg) = scan_ident_at(code, cur)?;
    let close_idx = skip_ws_and_ocaml_comments_idx(code, after_arg);
    if code.as_bytes().get(close_idx) != Some(&b')') {
        return None;
    }
    Some((kw, arg_id, close_idx.saturating_add(1)))
}

/// Scans an OCaml identifier `[A-Za-z_][A-Za-z0-9_']*` at byte offset `idx`.
///
/// # Arguments
/// * `code` - Source string.
/// * `idx` - Starting byte offset.
///
/// # Returns
/// `Some((ident_slice, end_offset))` or `None`.
fn scan_ident_at(code: &str, idx: usize) -> Option<(&str, usize)> {
    let bytes = code.as_bytes();
    let first = *bytes.get(idx)?;
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return None;
    }
    let mut end = idx.saturating_add(1);
    while let Some(&b) = bytes.get(end)
        && (b.is_ascii_alphanumeric() || b == b'_' || b == b'\'')
    {
        end = end.saturating_add(1);
    }
    code.get(idx..end).map(|s| (s, end))
}

/// Advances `idx` past ASCII whitespace and nested `(* ... *)` comments in `code`.
///
/// # Arguments
/// * `code` - Source string.
/// * `idx` - Starting byte index.
///
/// # Returns
/// Byte index of the next non-whitespace, non-comment byte.
fn skip_ws_and_ocaml_comments_idx(code: &str, mut idx: usize) -> usize {
    let bytes = code.as_bytes();
    loop {
        while bytes.get(idx).is_some_and(u8::is_ascii_whitespace) {
            idx = idx.saturating_add(1);
        }
        if bytes.get(idx) == Some(&b'(') && bytes.get(idx.saturating_add(1)) == Some(&b'*') {
            idx = advance_past_ocaml_comment(code, idx.saturating_add(2));
        } else {
            return idx;
        }
    }
}

/// Copies a non-code OCaml lexical atom (`(* ... *)`, `"..."`, `{|...|}`, `'c'`, `'tyvar`, `` `tag ``) at `idx` into `out`.
///
/// # Arguments
/// * `code` - OCaml source text.
/// * `idx` - Current byte offset.
/// * `out` - Destination buffer receiving the copied slice.
///
/// # Returns
/// `Some(new_idx)` if a non-code atom started at `idx`, else `None`.
fn copy_ocaml_non_code_atom(code: &str, idx: usize, out: &mut String) -> Option<usize> {
    let bytes = code.as_bytes();
    let b = *bytes.get(idx)?;
    let prev_ident_char = idx
        .checked_sub(1)
        .and_then(|p| bytes.get(p))
        .is_some_and(|&pb| pb.is_ascii_alphanumeric() || pb == b'_' || pb == b'\'');
    let end = if b == b'(' && bytes.get(idx.saturating_add(1)) == Some(&b'*') {
        advance_past_ocaml_comment(code, idx.saturating_add(2))
    } else if b == b'"' {
        advance_past_double_quoted(code, idx.saturating_add(1))
    } else if b == b'{'
        && let Some(raw_end) = try_advance_raw_string(code, idx.saturating_add(1))
    {
        raw_end
    } else if b == b'\'' && !prev_ident_char {
        if let Some(char_end) = try_advance_char_lit(code, idx.saturating_add(1)) {
            char_end
        } else if let Some((_, tv_end)) = scan_ident_at(code, idx.saturating_add(1)) {
            tv_end
        } else {
            return None;
        }
    } else if b == b'`' {
        if let Some((_, tag_end)) = scan_ident_at(code, idx.saturating_add(1)) {
            tag_end
        } else {
            idx.saturating_add(1)
        }
    } else {
        return None;
    };
    out.push_str(code.get(idx..end).unwrap_or(""));
    Some(end)
}

/// Advances past the closing `*)` of a nested OCaml comment starting right after `(*`.
///
/// # Arguments
/// * `code` - Source text.
/// * `idx` - Byte offset immediately after `(*`.
///
/// # Returns
/// Byte offset after the matching `*)` (or `code.len()`).
fn advance_past_ocaml_comment(code: &str, mut idx: usize) -> usize {
    let bytes = code.as_bytes();
    let mut depth = 1_usize;
    loop {
        match (depth, bytes.get(idx), bytes.get(idx.saturating_add(1))) {
            (_, None, _) | (1, Some(b'*'), Some(b')')) => {
                return idx.saturating_add(2).min(code.len());
            }
            (_, Some(b'('), Some(b'*')) => {
                depth = depth.saturating_add(1);
                idx = idx.saturating_add(2);
            }
            (_, Some(b'*'), Some(b')')) => {
                depth = depth.saturating_sub(1);
                idx = idx.saturating_add(2);
            }
            (_, Some(b'"'), _) => {
                idx = advance_past_double_quoted(code, idx.saturating_add(1));
            }
            (_, Some(_), _) => {
                idx = idx.saturating_add(1);
            }
        }
    }
}

/// Advances past the closing `"` of an OCaml string literal starting right after `"`.
///
/// # Arguments
/// * `code` - Source text.
/// * `idx` - Byte offset after opening `"`.
///
/// # Returns
/// Byte offset after closing `"`.
fn advance_past_double_quoted(code: &str, mut idx: usize) -> usize {
    let bytes = code.as_bytes();
    loop {
        match bytes.get(idx) {
            Some(b'\\') => idx = idx.saturating_add(2).min(code.len()),
            Some(b'"') | None => return idx.saturating_add(1).min(code.len()),
            Some(_) => idx = idx.saturating_add(1),
        }
    }
}

/// Checks if `after_lbrace` begins `id|...|id}` raw string body, returning offset past `|id}`.
///
/// # Arguments
/// * `code` - Source text.
/// * `after_lbrace` - Byte offset right after `{`.
///
/// # Returns
/// `Some(end_offset)` if a raw string was matched, else `None`.
fn try_advance_raw_string(code: &str, after_lbrace: usize) -> Option<usize> {
    let bytes = code.as_bytes();
    let tag_len = code
        .get(after_lbrace..)?
        .bytes()
        .take_while(|b| b.is_ascii_lowercase() || *b == b'_')
        .count();
    let k = after_lbrace.saturating_add(tag_len);
    if bytes.get(k) != Some(&b'|') {
        return None;
    }
    let tag = code.get(after_lbrace..k)?;
    let closing = format!("|{tag}}}");
    let body_start = k.saturating_add(1);
    let rel_end = code.get(body_start..)?.find(&closing)?;
    Some(
        body_start
            .saturating_add(rel_end)
            .saturating_add(closing.len()),
    )
}

/// Checks if `after_quote` begins a valid OCaml character literal `'c'` or `'\...'`.
///
/// # Arguments
/// * `code` - Source text.
/// * `after_quote` - Byte offset right after `'`.
///
/// # Returns
/// `Some(end_offset)` past closing `'`, or `None`.
fn try_advance_char_lit(code: &str, after_quote: usize) -> Option<usize> {
    let bytes = code.as_bytes();
    let first = *bytes.get(after_quote)?;
    if first == b'\\' {
        for len in [2_usize, 4, 5] {
            if bytes.get(after_quote.saturating_add(len)) == Some(&b'\'') {
                return Some(after_quote.saturating_add(len).saturating_add(1));
            }
        }
        None
    } else if first != b'\''
        && first != b'\n'
        && bytes.get(after_quote.saturating_add(1)) == Some(&b'\'')
    {
        Some(after_quote.saturating_add(2))
    } else {
        None
    }
}

/// Transforms `$i`, `$startpos`, `$endpos`, and `$loc` tokens outside OCaml strings/chars/comments via `mapper`.
///
/// # Arguments
/// * `code` - Action source text.
/// * `mapper` - Replacement callback for each [`DollarTok`].
///
/// # Returns
/// Transformed OCaml expression string.
fn transform_dollar_tokens(code: &str, mapper: &mut dyn FnMut(DollarTok) -> String) -> String {
    let bytes = code.as_bytes();
    let mut out = String::with_capacity(code.len().saturating_add(24));
    let mut i = 0_usize;
    while let Some(&b) = bytes.get(i) {
        if let Some(next_i) = copy_ocaml_non_code_atom(code, i, &mut out) {
            i = next_i;
            continue;
        }
        if b == b'$'
            && let Some((dtok, after_d)) = scan_positional_dollar_tok(code, i)
        {
            out.push_str(&mapper(dtok));
            i = after_d;
            continue;
        }
        out.push(char::from(b));
        i = i.saturating_add(1);
    }
    out
}

/// Parses `$startpos[($i)]`, `$endpos[($i)]`, `$loc[($i)]`, or `$i` (`i >= 1`) at byte index `idx`.
///
/// # Arguments
/// * `code` - Action string.
/// * `idx` - Byte offset of `$`.
///
/// # Returns
/// `Some((DollarTok, next_offset))` or `None` (for `$0` or bare `$`).
fn scan_positional_dollar_tok(code: &str, idx: usize) -> Option<(DollarTok, usize)> {
    let rest = code.get(idx.saturating_add(1)..)?;
    for (kw, kind_tag) in [
        ("symbolstartpos", 0_u8),
        ("startpos", 0),
        ("endpos", 1),
        ("sloc", 2),
        ("loc", 2),
    ] {
        if let Some(after_kw) = rest.strip_prefix(kw)
            && !after_kw
                .bytes()
                .next()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == b'_')
        {
            let kw_end = idx.saturating_add(1).saturating_add(kw.len());
            let (arg_opt, final_end) = scan_optional_dollar_arg(code, kw_end);
            let tok = match kind_tag {
                0 => DollarTok::StartPos(arg_opt),
                1 => DollarTok::EndPos(arg_opt),
                _ => DollarTok::Loc(arg_opt),
            };
            return Some((tok, final_end));
        }
    }
    let bytes = code.as_bytes();
    let mut end = idx.saturating_add(1);
    while bytes.get(end).is_some_and(u8::is_ascii_digit) {
        end = end.saturating_add(1);
    }
    let n = code
        .get(idx.saturating_add(1)..end)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    if n >= 1 {
        Some((DollarTok::Val(n), end))
    } else {
        None
    }
}

/// Scans an optional `($i)` or `(i)` positional argument immediately following `$startpos` / `$endpos` / `$loc`.
///
/// # Arguments
/// * `code` - Action string.
/// * `kw_end` - Offset right after the macro name.
///
/// # Returns
/// `(Some(index), after_rparen)` if a valid positive index argument follows, else `(None, kw_end)`.
fn scan_optional_dollar_arg(code: &str, kw_end: usize) -> (Option<usize>, usize) {
    let bytes = code.as_bytes();
    let open = skip_ws_and_ocaml_comments_idx(code, kw_end);
    if bytes.get(open) != Some(&b'(') {
        return (None, kw_end);
    }
    let mut cur = skip_ws_and_ocaml_comments_idx(code, open.saturating_add(1));
    if bytes.get(cur) == Some(&b'$') {
        cur = cur.saturating_add(1);
    }
    let num_start = cur;
    while bytes.get(cur).is_some_and(u8::is_ascii_digit) {
        cur = cur.saturating_add(1);
    }
    let Some(n) = code
        .get(num_start..cur)
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| v >= 1)
    else {
        return (None, kw_end);
    };
    let close = skip_ws_and_ocaml_comments_idx(code, cur);
    if bytes.get(close) != Some(&b')') {
        return (None, kw_end);
    }
    (Some(n), close.saturating_add(1))
}

/// Builds LALR(1) tables and renders `.ml`, `.mli`, and `.output` for `spec`.
///
/// # Arguments
/// * `mly_path` - Originating `.mly` path.
/// * `spec` - Validated [`YaccSpec`].
///
/// # Returns
/// [`YaccGenerated`] output bundle.
///
/// # Errors
/// Returns [`OlangError::ToolGeneration`] if a rule references an undeclared terminal.
fn build_lalr_and_render(mly_path: &Path, spec: &YaccSpec) -> OlangResult<YaccGenerated> {
    let g = build_grammar_tables(mly_path, spec)?;
    let (states_lr1, transitions) = build_merged_lalr_states(&g);
    let mut action_table: Vec<BTreeMap<usize, ParseAction>> =
        vec![BTreeMap::new(); states_lr1.len()];
    let mut goto_table: Vec<BTreeMap<String, usize>> = vec![BTreeMap::new(); states_lr1.len()];
    let mut sr_conflicts: usize = 0;
    let mut rr_conflicts: usize = 0;

    for (&(st, ref sym), &dst) in &transitions {
        if let Some(&tid) = g.term_ids.get(sym) {
            let _ = action_table
                .get_mut(st)
                .map(|row| row.insert(tid, ParseAction::Shift(dst)));
        } else {
            let _ = goto_table
                .get_mut(st)
                .map(|grow| grow.insert(sym.clone(), dst));
        }
    }

    for (sid, items) in states_lr1.iter().enumerate() {
        let _ = action_table.get_mut(sid).map(|arow| {
            for (item, lookaheads) in items {
                let _ = g.aug_rules.get(item.rule_idx).map(|arule| {
                    if item.dot >= arule.rhs.len() {
                        if arule.user_idx.is_none() {
                            for &la in lookaheads {
                                arow.entry(la).or_insert(ParseAction::Accept);
                            }
                        } else {
                            for &la in lookaheads {
                                resolve_action_cell(
                                    arow,
                                    la,
                                    item.rule_idx,
                                    spec,
                                    &g,
                                    &mut sr_conflicts,
                                    &mut rr_conflicts,
                                );
                            }
                        }
                    }
                });
            }
        });
    }

    let rendered_iface = render_yacc_mli(spec);
    let rendered_impl = render_yacc_ml(mly_path, spec, &g, &action_table, &goto_table);
    let report_output = render_yacc_report(
        spec,
        &g,
        &states_lr1,
        &action_table,
        &goto_table,
        sr_conflicts,
        rr_conflicts,
    );
    Ok(YaccGenerated {
        ml_source: rendered_impl,
        mli_source: rendered_iface,
        report_output,
        shift_reduce_conflicts: sr_conflicts,
        reduce_reduce_conflicts: rr_conflicts,
    })
}

/// Resolves a candidate `Reduce(rule_idx)` against any existing action in `arow[la]`.
///
/// # Arguments
/// * `arow` - State's action map `term_id -> ParseAction`.
/// * `la` - Lookahead terminal ID.
/// * `rule_idx` - Augmented rule index.
/// * `spec` - [`YaccSpec`].
/// * `g` - [`GrammarTables`].
/// * `sr_conflicts` - Shift/reduce conflict counter.
/// * `rr_conflicts` - Reduce/reduce conflict counter.
fn resolve_action_cell(
    arow: &mut BTreeMap<usize, ParseAction>,
    la: usize,
    rule_idx: usize,
    spec: &YaccSpec,
    g: &GrammarTables,
    sr_conflicts: &mut usize,
    rr_conflicts: &mut usize,
) {
    let Some(&existing) = arow.get(&la) else {
        arow.insert(la, ParseAction::Reduce(rule_idx));
        return;
    };
    match existing {
        ParseAction::Shift(shift_dst) => {
            let tok_name = g.term_names.get(la).map_or("", String::as_str);
            let tok_prec = g.prec_map.get(tok_name).copied();
            let r_prec = rule_precedence(rule_idx, spec, g);
            if let (Some((rl, _)), Some((tl, tassoc))) = (r_prec, tok_prec) {
                match rl.cmp(&tl) {
                    std::cmp::Ordering::Greater => {
                        arow.insert(la, ParseAction::Reduce(rule_idx));
                    }
                    std::cmp::Ordering::Less => {
                        arow.insert(la, ParseAction::Shift(shift_dst));
                    }
                    std::cmp::Ordering::Equal => match tassoc {
                        AssocKind::Left => {
                            arow.insert(la, ParseAction::Reduce(rule_idx));
                        }
                        AssocKind::Right => {
                            arow.insert(la, ParseAction::Shift(shift_dst));
                        }
                        AssocKind::NonAssoc => {
                            arow.remove(&la);
                        }
                    },
                }
            } else {
                *sr_conflicts = sr_conflicts.saturating_add(1);
            }
        }
        ParseAction::Reduce(prev_r) => {
            *rr_conflicts = rr_conflicts.saturating_add(1);
            arow.insert(la, ParseAction::Reduce(prev_r.min(rule_idx)));
        }
        ParseAction::Accept => {}
    }
}

/// Determines the precedence `(level, AssocKind)` of augmented rule `rule_idx` via `%prec` or its rightmost terminal.
///
/// # Arguments
/// * `rule_idx` - Augmented rule index.
/// * `spec` - [`YaccSpec`].
/// * `g` - [`GrammarTables`].
///
/// # Returns
/// `Some((level, assoc))` if defined.
fn rule_precedence(
    rule_idx: usize,
    spec: &YaccSpec,
    g: &GrammarTables,
) -> Option<(usize, AssocKind)> {
    let uidx = g.aug_rules.get(rule_idx)?.user_idx?;
    let urule = spec.rules.get(uidx)?;
    if let Some(ptok) = &urule.prec_token {
        return g.prec_map.get(ptok).copied();
    }
    urule
        .rhs
        .iter()
        .rev()
        .find(|s| g.term_ids.contains_key(*s))
        .and_then(|t| g.prec_map.get(t).copied())
}

/// Validates grammar symbols (registering reserved `"$end"` = `0` and `"error"` = `1`) and computes `NULLABLE` and `FIRST`.
///
/// # Arguments
/// * `mly_path` - `.mly` path for error diagnostics.
/// * `spec` - [`YaccSpec`].
///
/// # Returns
/// Populated [`GrammarTables`].
///
/// # Errors
/// Returns [`OlangError::ToolGeneration`] if any RHS symbol is neither a `%token`, `error`, nor a defined nonterminal.
fn build_grammar_tables(mly_path: &Path, spec: &YaccSpec) -> OlangResult<GrammarTables> {
    let mut term_ids = BTreeMap::new();
    let mut term_names = vec![String::from("$end"), String::from("error")];
    term_ids.insert(String::from("$end"), END_TERM_ID);
    term_ids.insert(String::from("error"), ERROR_TERM_ID);
    for t in &spec.tokens {
        if !term_ids.contains_key(&t.name) {
            let id = term_names.len();
            term_ids.insert(t.name.clone(), id);
            term_names.push(t.name.clone());
        }
    }

    let mut nonterms = BTreeSet::new();
    let mut aug_rules = Vec::new();
    for (sidx, st) in spec.starts.iter().enumerate() {
        let sname = format!("__start_{sidx}");
        nonterms.insert(sname.clone());
        aug_rules.push(AugRule {
            lhs: sname,
            rhs: vec![st.clone()],
            user_idx: None,
        });
    }
    for r in &spec.rules {
        nonterms.insert(r.lhs.clone());
    }
    for (uidx, r) in spec.rules.iter().enumerate() {
        for sym in &r.rhs {
            if !term_ids.contains_key(sym) && !nonterms.contains(sym) {
                return Err(yacc_err(
                    mly_path,
                    r.action_line,
                    1,
                    format!("undeclared symbol '{sym}' in production for '{}'", r.lhs),
                ));
            }
        }
        aug_rules.push(AugRule {
            lhs: r.lhs.clone(),
            rhs: r.rhs.clone(),
            user_idx: Some(uidx),
        });
    }

    let mut prec_map = BTreeMap::new();
    for (idx, (assoc, toks)) in spec.precedences.iter().enumerate() {
        let lvl = idx.saturating_add(1);
        for tk in toks {
            prec_map.insert(tk.clone(), (lvl, *assoc));
        }
    }

    let (nullable, first) = compute_nullable_and_first(&aug_rules, &term_ids, &nonterms);
    Ok(GrammarTables {
        aug_rules,
        term_ids,
        term_names,
        nonterms,
        nullable,
        first,
        prec_map,
    })
}

/// Fixed-point computation of `NULLABLE` nonterminals and `FIRST` terminal sets.
///
/// # Arguments
/// * `aug_rules` - Augmented rule slice.
/// * `term_ids` - Terminal symbol IDs.
/// * `nonterms` - Nonterminal names.
///
/// # Returns
/// `(nullable_set, first_map)`.
fn compute_nullable_and_first(
    aug_rules: &[AugRule],
    term_ids: &BTreeMap<String, usize>,
    nonterms: &BTreeSet<String>,
) -> (BTreeSet<String>, BTreeMap<String, BTreeSet<usize>>) {
    let mut nullable = BTreeSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for r in aug_rules {
            if r.rhs.iter().all(|s| nullable.contains(s)) && nullable.insert(r.lhs.clone()) {
                changed = true;
            }
        }
    }

    let mut first: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    for (tname, &tid) in term_ids {
        first.insert(tname.clone(), BTreeSet::from([tid]));
    }
    for nt in nonterms {
        first.entry(nt.clone()).or_default();
    }

    let mut fchanged = true;
    while fchanged {
        fchanged = false;
        for r in aug_rules {
            let mut add_set = BTreeSet::new();
            for sym in &r.rhs {
                let _ = first.get(sym).map(|sfirst| {
                    add_set.extend(sfirst.iter().copied());
                });
                if !nullable.contains(sym) {
                    break;
                }
            }
            let _ = first.get_mut(&r.lhs).map(|lhs_first| {
                let prev_len = lhs_first.len();
                lhs_first.extend(add_set);
                if lhs_first.len() > prev_len {
                    fchanged = true;
                }
            });
        }
    }
    (nullable, first)
}

/// Builds LALR(1) states (`0..starts.len()` are initial states seeded strictly with `{$end}`) by merging LR(0) cores.
///
/// # Arguments
/// * `g` - [`GrammarTables`].
///
/// # Returns
/// `(lalr_states, transitions)`.
fn build_merged_lalr_states(g: &GrammarTables) -> (Vec<LalrState>, TransitionMap) {
    let end_only_lookahead = BTreeSet::from([END_TERM_ID]);
    let mut states: Vec<LalrState> = Vec::new();
    let mut core_to_id: BTreeMap<BTreeSet<Lr0Item>, usize> = BTreeMap::new();
    let mut transitions: TransitionMap = BTreeMap::new();

    for (ridx, arule) in g.aug_rules.iter().enumerate() {
        if arule.user_idx.is_none() {
            let mut seed = LalrState::new();
            seed.insert(
                Lr0Item {
                    rule_idx: ridx,
                    dot: 0,
                },
                end_only_lookahead.clone(),
            );
            let closed = lr1_closure(&seed, g);
            let core: BTreeSet<Lr0Item> = closed.keys().copied().collect();
            let sid = states.len();
            core_to_id.insert(core, sid);
            states.push(closed);
        }
    }

    let mut worklist: Vec<usize> = (0..states.len()).collect();
    while let Some(sid) = worklist.pop() {
        let cur_state = states.get(sid).cloned().unwrap_or_default();
        let mut next_syms = BTreeSet::new();
        for item in cur_state.keys() {
            if let Some(sym) = g
                .aug_rules
                .get(item.rule_idx)
                .and_then(|r| r.rhs.get(item.dot))
            {
                next_syms.insert(sym.clone());
            }
        }
        for sym in next_syms {
            let goto_st = lr1_goto(&cur_state, &sym, g);
            let core: BTreeSet<Lr0Item> = goto_st.keys().copied().collect();
            let target_id = if let Some(&existing_id) = core_to_id.get(&core) {
                let mut grew = false;
                let _ = states.get_mut(existing_id).map(|target_st| {
                    for (it, las) in goto_st {
                        let entry = target_st.entry(it).or_default();
                        let before = entry.len();
                        entry.extend(las);
                        if entry.len() > before {
                            grew = true;
                        }
                    }
                });
                if grew && !worklist.contains(&existing_id) {
                    worklist.push(existing_id);
                }
                existing_id
            } else {
                let new_id = states.len();
                core_to_id.insert(core, new_id);
                states.push(goto_st);
                worklist.push(new_id);
                new_id
            };
            transitions.insert((sid, sym), target_id);
        }
    }
    (states, transitions)
}

/// Computes the LR(1) item-set closure of `seed`.
///
/// # Arguments
/// * `seed` - Kernel LR(1) items.
/// * `g` - [`GrammarTables`].
///
/// # Returns
/// Closed [`LalrState`].
fn lr1_closure(seed: &LalrState, g: &GrammarTables) -> LalrState {
    let mut closed = seed.clone();
    let mut changed = true;
    while changed {
        changed = false;
        let snapshot: Vec<(Lr0Item, BTreeSet<usize>)> =
            closed.iter().map(|(&k, v)| (k, v.clone())).collect();
        for (item, las) in snapshot {
            let Some((arule, next_sym)) = g
                .aug_rules
                .get(item.rule_idx)
                .and_then(|r| r.rhs.get(item.dot).map(|s| (r, s)))
            else {
                continue;
            };
            if !g.nonterms.contains(next_sym) {
                continue;
            }
            let tail = arule.rhs.get(item.dot.saturating_add(1)..).unwrap_or(&[]);
            let follow_las = first_of_sequence_with_lookahead(tail, &las, g);
            for (cand_idx, cand_rule) in g.aug_rules.iter().enumerate() {
                if &cand_rule.lhs == next_sym {
                    let entry = closed
                        .entry(Lr0Item {
                            rule_idx: cand_idx,
                            dot: 0,
                        })
                        .or_default();
                    let prev = entry.len();
                    entry.extend(follow_las.iter().copied());
                    if entry.len() > prev {
                        changed = true;
                    }
                }
            }
        }
    }
    closed
}

/// Computes `FIRST(beta ++ lookaheads)`.
///
/// # Arguments
/// * `beta` - Trailing symbol slice after a nonterminal.
/// * `lookaheads` - Inherited lookahead terminal IDs.
/// * `g` - [`GrammarTables`].
///
/// # Returns
/// Lookahead terminal ID set.
fn first_of_sequence_with_lookahead(
    beta: &[String],
    lookaheads: &BTreeSet<usize>,
    g: &GrammarTables,
) -> BTreeSet<usize> {
    let mut out = BTreeSet::new();
    for sym in beta {
        let _ = g.first.get(sym).map(|f| out.extend(f.iter().copied()));
        if !g.nullable.contains(sym) {
            return out;
        }
    }
    out.extend(lookaheads.iter().copied());
    out
}

/// Computes `GOTO(state, sym)` closed over LR(1) items.
///
/// # Arguments
/// * `state` - Source [`LalrState`].
/// * `sym` - Transition symbol.
/// * `g` - [`GrammarTables`].
///
/// # Returns
/// Target [`LalrState`].
fn lr1_goto(state: &LalrState, sym: &str, g: &GrammarTables) -> LalrState {
    let mut kernel = LalrState::new();
    for (item, las) in state {
        if g.aug_rules
            .get(item.rule_idx)
            .and_then(|r| r.rhs.get(item.dot))
            .is_some_and(|s| s == sym)
        {
            let advanced = Lr0Item {
                rule_idx: item.rule_idx,
                dot: item.dot.saturating_add(1),
            };
            kernel
                .entry(advanced)
                .or_default()
                .extend(las.iter().copied());
        }
    }
    lr1_closure(&kernel, g)
}

/// Renders the `.mli` interface signature for `spec` (wrapping in `module Make (...) : sig ... end` when parameterized).
///
/// # Arguments
/// * `spec` - [`YaccSpec`].
///
/// # Returns
/// Valid OCaml `.mli` text.
fn render_yacc_mli(spec: &YaccSpec) -> String {
    let mut out = String::from("(* Generated by olang-yacc *)\n");
    if !spec.parameters.is_empty() {
        out.push_str("module Make");
        for param in &spec.parameters {
            let _ = write!(out, " ({param})");
        }
        out.push_str(" : sig\n");
    }
    out.push_str("type token =\n");
    for t in &spec.tokens {
        if let Some(ty) = &t.payload_ty {
            let _ = writeln!(out, "  | {} of ({ty})", t.name);
        } else {
            let _ = writeln!(out, "  | {}", t.name);
        }
    }
    out.push_str("\nexception Error\nexception Parse_error\n\n");
    for st in &spec.starts {
        let ret_ty = spec.symbol_types.get(st).map_or("unit", String::as_str);
        let _ = writeln!(
            out,
            "val {st} : (Lexing.lexbuf -> token) -> Lexing.lexbuf -> {ret_ty}"
        );
    }
    if !spec.parameters.is_empty() {
        out.push_str("end\n");
    }
    out
}

/// Renders the complete `.ml` LALR(1) parser implementation for `spec`.
///
/// # Arguments
/// * `mly_path` - `.mly` path for `#line` directives.
/// * `spec` - [`YaccSpec`].
/// * `g` - [`GrammarTables`].
/// * `action_table` - Per-state action table.
/// * `goto_table` - Per-state nonterminal goto table.
///
/// # Returns
/// Valid OCaml `.ml` implementation source string.
fn render_yacc_ml(
    mly_path: &Path,
    spec: &YaccSpec,
    g: &GrammarTables,
    action_table: &[BTreeMap<usize, ParseAction>],
    goto_table: &[BTreeMap<String, usize>],
) -> String {
    let file_str = mly_path
        .display()
        .to_string()
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    let mut out = String::from("(* Generated by olang-yacc *)\n");
    if !spec.parameters.is_empty() {
        out.push_str("module Make");
        for param in &spec.parameters {
            let _ = write!(out, " ({param})");
        }
        out.push_str(" = struct\n");
    }
    emit_yacc_parsing_position_preamble(&mut out);
    if let Some((hline, hcode)) = &spec.header {
        let _ = writeln!(out, "# {hline} \"{file_str}\"\n{hcode}");
    }
    out.push_str("type token =\n");
    for t in &spec.tokens {
        if let Some(ty) = &t.payload_ty {
            let _ = writeln!(out, "  | {} of ({ty})", t.name);
        } else {
            let _ = writeln!(out, "  | {}", t.name);
        }
    }
    out.push_str(
        "\nexception Error = Parsing.Parse_error\n\
         exception Parse_error = Parsing.Parse_error\n\
         type __yy_obj\n\
         external __yy_box : 'a -> __yy_obj = \"%identity\"\n\
         external __yy_unbox : __yy_obj -> 'a = \"%identity\"\n\n\
         let __yy_token_info (__t : token) : int * __yy_obj =\n  \
         match __t with\n",
    );
    for t in &spec.tokens {
        let tid = g.term_ids.get(&t.name).copied().unwrap_or(2);
        if t.payload_ty.is_some() {
            let _ = writeln!(out, "  | {} __v -> ({tid}, __yy_box __v)", t.name);
        } else {
            let _ = writeln!(out, "  | {} -> ({tid}, __yy_box ())", t.name);
        }
    }
    emit_yacc_tables_and_driver(&mut out, &file_str, spec, g, action_table, goto_table);
    if let Some((tline, tcode)) = &spec.trailer {
        let _ = writeln!(out, "# {tline} \"{file_str}\"\n{tcode}");
    }
    if !spec.parameters.is_empty() {
        out.push_str("end\n");
    }
    out
}

/// Emits active reduction position registers and the local `Parsing` module shadow providing exact positions and `yyclearin`.
///
/// # Arguments
/// * `out` - Destination OCaml code buffer.
fn emit_yacc_parsing_position_preamble(out: &mut String) {
    out.push_str(
        "let __yy_cur_lhs_start : Lexing.position ref = ref Lexing.dummy_pos\n\
         let __yy_cur_lhs_end : Lexing.position ref = ref Lexing.dummy_pos\n\
         let __yy_cur_rhs_starts : Lexing.position array ref = ref [||]\n\
         let __yy_cur_rhs_ends : Lexing.position array ref = ref [||]\n\
         let __yy_clear_lookahead : bool ref = ref false\n\n\
         module Parsing = struct\n  \
         include Parsing\n  \
         let symbol_start_pos () : Lexing.position = !__yy_cur_lhs_start\n  \
         let symbol_end_pos () : Lexing.position = !__yy_cur_lhs_end\n  \
         let rhs_start_pos (n : int) : Lexing.position =\n    \
         let arr = !__yy_cur_rhs_starts in\n    \
         if n < 1 || n > Array.length arr then Lexing.dummy_pos else Array.get arr (n - 1)\n  \
         let rhs_end_pos (n : int) : Lexing.position =\n    \
         let arr = !__yy_cur_rhs_ends in\n    \
         if n < 1 || n > Array.length arr then Lexing.dummy_pos else Array.get arr (n - 1)\n  \
         let symbol_start () : int = (!__yy_cur_lhs_start).Lexing.pos_cnum\n  \
         let symbol_end () : int = (!__yy_cur_lhs_end).Lexing.pos_cnum\n  \
         let rhs_start (n : int) : int = (rhs_start_pos n).Lexing.pos_cnum\n  \
         let rhs_end (n : int) : int = (rhs_end_pos n).Lexing.pos_cnum\n  \
         let yyclearin () : unit = __yy_clear_lookahead := true\n\
         end\n\n",
    );
}

/// Appends the LALR(1) action/goto/reduction helpers and `%start` entrypoints to `out`.
///
/// # Arguments
/// * `out` - Destination OCaml buffer.
/// * `file_str` - Escaped `.mly` filename.
/// * `spec` - [`YaccSpec`].
/// * `g` - [`GrammarTables`].
/// * `action_table` - Action table.
/// * `goto_table` - Goto table.
fn emit_yacc_tables_and_driver(
    out: &mut String,
    file_str: &str,
    spec: &YaccSpec,
    g: &GrammarTables,
    action_table: &[BTreeMap<usize, ParseAction>],
    goto_table: &[BTreeMap<String, usize>],
) {
    let mut nt_ids = BTreeMap::new();
    for (idx, nt) in g.nonterms.iter().enumerate() {
        nt_ids.insert(nt.clone(), idx);
    }

    out.push_str("\nlet __yy_is_immediate_accept (__st : int) : bool =\n  match __st with\n");
    for (sid, row) in action_table.iter().enumerate() {
        let has_accept = row.values().any(|&a| a == ParseAction::Accept);
        let has_shift = row.values().any(|a| matches!(a, ParseAction::Shift(_)));
        if has_accept && !has_shift {
            let _ = writeln!(out, "  | {sid} -> true");
        }
    }
    out.push_str("  | _ -> false\n\n");

    // States whose sole valid action is an `$end` (`0`) reduction (reduces without reading past EOF).
    out.push_str("let __yy_default_end_reduce (__st : int) : int =\n  match __st with\n");
    for (sid, row) in action_table.iter().enumerate() {
        if row.len() == 1
            && let Some(&ParseAction::Reduce(ridx)) = row.get(&END_TERM_ID)
        {
            let _ = writeln!(out, "  | {sid} -> -{}", ridx.saturating_add(1));
        }
    }
    out.push_str("  | _ -> 0\n\n");

    // Action lookup: `0` = error, `1` = accept, `2 + dst` = shift, `-(rule_idx + 1)` = reduce.
    out.push_str(
        "let __yy_action (__st : int) (__tok : int) : int =\n  match (__st, __tok) with\n",
    );
    for (sid, row) in action_table.iter().enumerate() {
        for (&tid, &act) in row {
            let code = match act {
                ParseAction::Accept => String::from("1"),
                ParseAction::Shift(dst) => format!("{}", dst.saturating_add(2)),
                ParseAction::Reduce(ridx) => format!("-{}", ridx.saturating_add(1)),
            };
            let _ = writeln!(out, "  | ({sid}, {tid}) -> {code}");
        }
    }
    out.push_str("  | _ -> 0\n\n");

    out.push_str("let __yy_goto (__st : int) (__nt : int) : int =\n  match (__st, __nt) with\n");
    for (sid, grow) in goto_table.iter().enumerate() {
        for (nt_name, &dst) in grow {
            let nt_id = nt_ids.get(nt_name).copied().unwrap_or(0);
            let _ = writeln!(out, "  | ({sid}, {nt_id}) -> {dst}");
        }
    }
    out.push_str("  | _ -> 0\n\n");

    emit_yacc_reduce_fn(out, file_str, spec, g, &nt_ids);
    emit_yacc_driver_and_starts(out, spec);
}

/// Emits `__yy_prep_positions` and `__yy_reduce` evaluating semantic actions with `#line` directives.
///
/// # Arguments
/// * `out` - Destination OCaml buffer.
/// * `file_str` - Escaped `.mly` filename.
/// * `spec` - [`YaccSpec`].
/// * `g` - [`GrammarTables`].
/// * `nt_ids` - Nonterminal integer ID map.
fn emit_yacc_reduce_fn(
    out: &mut String,
    file_str: &str,
    spec: &YaccSpec,
    g: &GrammarTables,
    nt_ids: &BTreeMap<String, usize>,
) {
    out.push_str(
        "let rec __yy_drop (n : int) (xs : 'a list) : 'a list =\n  \
         if n <= 0 then xs else match xs with _ :: tl -> __yy_drop (n - 1) tl | [] -> []\n\n\
         let rec __yy_nth (xs : 'a list) (i : int) : 'a =\n  \
         match xs with h :: tl -> if i <= 0 then h else __yy_nth tl (i - 1) | [] -> raise Error\n\n\
         let __yy_prep_positions (__m : int) (__pstack : (Lexing.position * Lexing.position) list) (__cur_p : Lexing.position) : Lexing.position * Lexing.position =\n  \
         if __m <= 0 then begin\n    \
         let __ep = match __pstack with (_, ep) :: _ -> ep | [] -> __cur_p in\n    \
         __yy_cur_lhs_start := __ep;\n    \
         __yy_cur_lhs_end := __ep;\n    \
         __yy_cur_rhs_starts := [||];\n    \
         __yy_cur_rhs_ends := [||];\n    \
         (__ep, __ep)\n  \
         end else begin\n    \
         let __sp_arr = Array.make __m Lexing.dummy_pos in\n    \
         let __ep_arr = Array.make __m Lexing.dummy_pos in\n    \
         let rec __fill (__idx : int) (__ps : (Lexing.position * Lexing.position) list) : unit =\n      \
         if __idx >= 0 then\n        \
         match __ps with\n        \
         | (sp, ep) :: tl ->\n          \
         Array.set __sp_arr __idx sp;\n          \
         Array.set __ep_arr __idx ep;\n          \
         __fill (__idx - 1) tl\n        \
         | [] -> ()\n    \
         in\n    \
         __fill (__m - 1) __pstack;\n    \
         let __lhs_s = Array.get __sp_arr 0 in\n    \
         let __lhs_e = Array.get __ep_arr (__m - 1) in\n    \
         __yy_cur_lhs_start := __lhs_s;\n    \
         __yy_cur_lhs_end := __lhs_e;\n    \
         __yy_cur_rhs_starts := __sp_arr;\n    \
         __yy_cur_rhs_ends := __ep_arr;\n    \
         (__lhs_s, __lhs_e)\n  \
         end\n\n\
         let __yy_reduce (__rule : int) (__vstack : __yy_obj list) (__pstack : (Lexing.position * Lexing.position) list) (__cur_p : Lexing.position) : int * int * __yy_obj * (Lexing.position * Lexing.position) =\n  \
         match __rule with\n",
    );
    let token_types: BTreeMap<&str, Option<&str>> = spec
        .tokens
        .iter()
        .map(|t| (t.name.as_str(), t.payload_ty.as_deref()))
        .collect();

    for (ridx, arule) in g.aug_rules.iter().enumerate() {
        let Some(urule) = arule.user_idx.and_then(|u| spec.rules.get(u)) else {
            continue;
        };
        let nt_id = nt_ids.get(&urule.lhs).copied().unwrap_or(0);
        let m = urule.rhs.len();
        let (rewritten, used_indices) = rewrite_action_dollars(&urule.action_code, m);
        let _ = writeln!(out, "  | {ridx} ->");
        let _ = writeln!(
            out,
            "    let __lhs_loc = __yy_prep_positions {m} __pstack __cur_p in"
        );
        for (pos, sym) in urule.rhs.iter().enumerate() {
            let one_based = pos.saturating_add(1);
            if !used_indices.contains(&one_based) {
                continue;
            }
            let stack_depth = m.saturating_sub(one_based);
            let known_ty = token_types
                .get(sym.as_str())
                .copied()
                .flatten()
                .or_else(|| spec.symbol_types.get(sym).map(String::as_str));
            if let Some(ty_annot) = known_ty {
                let _ = writeln!(
                    out,
                    "    let __yy_{one_based} : ({ty_annot}) = __yy_unbox (__yy_nth __vstack {stack_depth}) in"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    let __yy_{one_based} = __yy_unbox (__yy_nth __vstack {stack_depth}) in"
                );
            }
        }
        let _ = writeln!(out, "# {} \"{file_str}\"", urule.action_line);
        if let Some(lhs_ty) = spec.symbol_types.get(&urule.lhs) {
            let _ = writeln!(out, "    let __res : ({lhs_ty}) = ({rewritten}) in");
        } else {
            let _ = writeln!(out, "    let __res = ({rewritten}) in");
        }
        let _ = writeln!(out, "    ({nt_id}, {m}, __yy_box __res, __lhs_loc)");
    }
    out.push_str("  | _ -> raise Error\n\n");
}

/// Emits the shift-reduce-recover stack loop `__yy_run` and public `%start` entrypoints.
///
/// # Arguments
/// * `out` - Destination OCaml buffer.
/// * `spec` - [`YaccSpec`].
fn emit_yacc_driver_and_starts(out: &mut String, spec: &YaccSpec) {
    out.push_str(
        "let __yy_run (__init_state : int) (lexfun : Lexing.lexbuf -> token) (lexbuf : Lexing.lexbuf) : __yy_obj =\n  \
         let __read_tok () : int * __yy_obj * Lexing.position * Lexing.position =\n    \
         let (__id, __v) = __yy_token_info (lexfun lexbuf) in\n    \
         (__id, __v, lexbuf.Lexing.lex_start_p, lexbuf.Lexing.lex_curr_p)\n  \
         in\n  \
         let rec __loop (__sstack : int list) (__vstack : __yy_obj list) (__pstack : (Lexing.position * Lexing.position) list) (__look : (int * __yy_obj * Lexing.position * Lexing.position) option) : __yy_obj =\n    \
         let __st = match __sstack with h :: _ -> h | [] -> raise Error in\n    \
         if __yy_is_immediate_accept __st then\n      \
         match __vstack with v :: _ -> v | [] -> __yy_box ()\n    \
         else\n      \
         let __def_red = match __look with None -> __yy_default_end_reduce __st | Some _ -> 0 in\n      \
         if __def_red < 0 then\n        \
         __apply_reduce ((-__def_red) - 1) __sstack __vstack __pstack None\n      \
         else begin\n        \
         let (__tok_id, __tok_val, __tok_sp, __tok_ep) = match __look with\n          \
         | Some quad -> quad\n          \
         | None -> __read_tok ()\n        \
         in\n        \
         let __act = __yy_action __st __tok_id in\n        \
         if __act = 1 then\n          \
         match __vstack with v :: _ -> v | [] -> __yy_box ()\n        \
         else if __act >= 2 then\n          \
         let __next_st = __act - 2 in\n          \
         __loop (__next_st :: __sstack) (__tok_val :: __vstack) ((__tok_sp, __tok_ep) :: __pstack) None\n        \
         else if __act < 0 then\n          \
         __apply_reduce ((-__act) - 1) __sstack __vstack __pstack (Some (__tok_id, __tok_val, __tok_sp, __tok_ep))\n        \
         else\n          \
         __recover __sstack __vstack __pstack (__tok_id, __tok_val, __tok_sp, __tok_ep)\n      \
         end\n  \
         and __apply_reduce (__rule : int) (__sstack : int list) (__vstack : __yy_obj list) (__pstack : (Lexing.position * Lexing.position) list) (__saved_look : (int * __yy_obj * Lexing.position * Lexing.position) option) : __yy_obj =\n    \
         __yy_clear_lookahead := false;\n    \
         let (__nt, __len, __sem, __lhs_loc) = __yy_reduce __rule __vstack __pstack lexbuf.Lexing.lex_curr_p in\n    \
         let __next_look = if !__yy_clear_lookahead then (__yy_clear_lookahead := false; None) else __saved_look in\n    \
         let __sstack' = __yy_drop __len __sstack in\n    \
         let __vstack' = __yy_drop __len __vstack in\n    \
         let __pstack' = __yy_drop __len __pstack in\n    \
         let __top_st = match __sstack' with h :: _ -> h | [] -> raise Error in\n    \
         let __goto_st = __yy_goto __top_st __nt in\n    \
         __loop (__goto_st :: __sstack') (__sem :: __vstack') (__lhs_loc :: __pstack') __next_look\n  \
         and __recover (__sstack : int list) (__vstack : __yy_obj list) (__pstack : (Lexing.position * Lexing.position) list) (__err_look : int * __yy_obj * Lexing.position * Lexing.position) : __yy_obj =\n    \
         let (_, _, __esp, __eep) = __err_look in\n    \
         match __sstack with\n    \
         | [] -> raise Error\n    \
         | __top :: __stl ->\n      \
         let __eact = __yy_action __top 1 in\n      \
         if __eact >= 2 then\n        \
         let __err_dst = __eact - 2 in\n        \
         __discard_until_valid __err_dst (__err_dst :: __sstack) ((__yy_box ()) :: __vstack) ((__esp, __eep) :: __pstack) __err_look\n      \
         else\n        \
         __recover __stl (__yy_drop 1 __vstack) (__yy_drop 1 __pstack) __err_look\n  \
         and __discard_until_valid (__err_dst : int) (__sstack : int list) (__vstack : __yy_obj list) (__pstack : (Lexing.position * Lexing.position) list) (__cand : int * __yy_obj * Lexing.position * Lexing.position) : __yy_obj =\n    \
         if __yy_is_immediate_accept __err_dst || __yy_default_end_reduce __err_dst < 0 then\n      \
         __loop __sstack __vstack __pstack None\n    \
         else\n      \
         let (__cid, _, _, _) = __cand in\n      \
         if __yy_action __err_dst __cid <> 0 then\n        \
         __loop __sstack __vstack __pstack (Some __cand)\n      \
         else begin\n        \
         let __prev_ofs = lexbuf.Lexing.lex_abs_pos + lexbuf.Lexing.lex_curr_pos in\n        \
         let __nxt = __read_tok () in\n        \
         let (__nid, _, _, _) = __nxt in\n        \
         let __new_ofs = lexbuf.Lexing.lex_abs_pos + lexbuf.Lexing.lex_curr_pos in\n        \
         if __yy_action __err_dst __nid <> 0 then\n          \
         __loop __sstack __vstack __pstack (Some __nxt)\n        \
         else if __new_ofs <= __prev_ofs && __nid = __cid then\n          \
         raise Error\n        \
         else\n          \
         __discard_until_valid __err_dst __sstack __vstack __pstack __nxt\n      \
         end\n  \
         in\n  \
         __loop [__init_state] [] [] None\n\n",
    );
    for (sidx, st) in spec.starts.iter().enumerate() {
        let ret_ty = spec.symbol_types.get(st).map_or("unit", String::as_str);
        let _ = writeln!(
            out,
            "let {st} (lexfun : Lexing.lexbuf -> token) (lexbuf : Lexing.lexbuf) : {ret_ty} =\n  \
             __yy_unbox (__yy_run {sidx} lexfun lexbuf)"
        );
    }
}

/// Rewrites `$1..$max_n`, `$startpos`, `$endpos`, and `$loc` markers into OCaml runtime expressions.
///
/// # Arguments
/// * `action_code` - Canonical semantic action string.
/// * `max_n` - RHS symbol count.
///
/// # Returns
/// `(rewritten_ocaml_expr, used_1_based_value_indices)`.
fn rewrite_action_dollars(action_code: &str, max_n: usize) -> (String, BTreeSet<usize>) {
    let mut used = BTreeSet::new();
    let rewritten = transform_dollar_tokens(action_code, &mut |tok| match tok {
        DollarTok::Val(n) => {
            if n <= max_n {
                used.insert(n);
                format!("__yy_{n}")
            } else {
                format!("${n}")
            }
        }
        DollarTok::StartPos(None) => String::from("(Parsing.symbol_start_pos ())"),
        DollarTok::EndPos(None) => String::from("(Parsing.symbol_end_pos ())"),
        DollarTok::Loc(None) => {
            String::from("(Parsing.symbol_start_pos (), Parsing.symbol_end_pos ())")
        }
        DollarTok::StartPos(Some(n)) => format!("(Parsing.rhs_start_pos {n})"),
        DollarTok::EndPos(Some(n)) => format!("(Parsing.rhs_end_pos {n})"),
        DollarTok::Loc(Some(n)) => {
            format!("(Parsing.rhs_start_pos {n}, Parsing.rhs_end_pos {n})")
        }
    });
    (rewritten, used)
}

/// Renders the human-readable `.output` LALR(1) automaton state and conflict report.
///
/// # Arguments
/// * `spec` - [`YaccSpec`].
/// * `g` - [`GrammarTables`].
/// * `states` - Closed [`LalrState`] table.
/// * `action_table` - Action table.
/// * `goto_table` - Goto table.
/// * `sr_conflicts` - Shift/reduce conflict count.
/// * `rr_conflicts` - Reduce/reduce conflict count.
///
/// # Returns
/// Formatted `.output` report string.
fn render_yacc_report(
    spec: &YaccSpec,
    g: &GrammarTables,
    states: &[LalrState],
    action_table: &[BTreeMap<usize, ParseAction>],
    goto_table: &[BTreeMap<String, usize>],
    sr_conflicts: usize,
    rr_conflicts: usize,
) -> String {
    let mut out = String::new();
    if sr_conflicts > 0 || rr_conflicts > 0 {
        let _ = writeln!(
            out,
            "Conflicts: {sr_conflicts} shift/reduce, {rr_conflicts} reduce/reduce\n"
        );
    }
    for (ridx, r) in g.aug_rules.iter().enumerate() {
        let rhs_s = if r.rhs.is_empty() {
            String::from("/* empty */")
        } else {
            r.rhs.join(" ")
        };
        let _ = writeln!(out, "Rule {ridx}: {} -> {rhs_s}", r.lhs);
    }
    let _ = writeln!(
        out,
        "\nTerminals ({}), Nonterminals ({}), States ({})\n",
        spec.tokens.len(),
        g.nonterms.len(),
        states.len()
    );
    for (sid, items) in states.iter().enumerate() {
        let _ = writeln!(out, "State {sid}:");
        for item in items.keys() {
            let _ = g.aug_rules.get(item.rule_idx).map(|r| {
                let pre = r.rhs.get(..item.dot).unwrap_or(&[]).join(" ");
                let post = r.rhs.get(item.dot..).unwrap_or(&[]).join(" ");
                let _ = writeln!(out, "  {} : {pre} . {post}", r.lhs);
            });
        }
        let _ = action_table.get(sid).map(|arow| {
            for (&tid, &act) in arow {
                let tname = g.term_names.get(tid).map_or("?", String::as_str);
                match act {
                    ParseAction::Shift(d) => {
                        let _ = writeln!(out, "    {tname}  shift, and enter state {d}");
                    }
                    ParseAction::Reduce(r) => {
                        let _ = writeln!(out, "    {tname}  reduce using rule {r}");
                    }
                    ParseAction::Accept => {
                        let _ = writeln!(out, "    {tname}  accept");
                    }
                }
            }
        });
        let _ = goto_table.get(sid).map(|grow| {
            for (nt, &d) in grow {
                let _ = writeln!(out, "    {nt}  goto state {d}");
            }
        });
        out.push('\n');
    }
    out
}
