// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room OCaml 5.5 LALR(1) parser generator (`olang-yacc`).
//!
//! Parses `.mly` grammar specifications (`%{ header %}`, `%token`, `%token <ty>`, `%start`,
//! `%type <ty>`, `%left` / `%right` / `%nonassoc`, `%%`, rules with `$1..$n` and `%prec`) and
//! generates valid `.ml` + `.mli` parser modules alongside an optional `.output` state/conflict report.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use olang_error::{OlangError, OlangResult};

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

/// Single grammar production rule `lhs : sym1 sym2 [%prec TOK] { action }`.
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
    /// Raw OCaml action text inside `{ ... }` containing `$1..$n` references.
    pub action_code: String,
}

/// Complete parsed `.mly` parser specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct YaccSpec {
    /// Optional `(start_line, ocaml_code)` from `%{ ... %}`.
    pub header: Option<(usize, String)>,
    /// Declared terminal tokens.
    pub tokens: Vec<TokenDecl>,
    /// Declared `%start` nonterminal entrypoints.
    pub starts: Vec<String>,
    /// Declared `%type <ty> symbol` annotations.
    pub symbol_types: BTreeMap<String, String>,
    /// Precedence levels in increasing binding strength `(assoc, tokens)`.
    pub precedences: Vec<(AssocKind, Vec<String>)>,
    /// Grammar production rules after `%%`.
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

/// LR(0) item `(augmented_rule_idx, dot_offset)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParseAction {
    /// Shift lookahead terminal and push `next_state`.
    Shift(usize),
    /// Reduce by augmented rule `rule_idx`.
    Reduce(usize),
    /// Accept augmented start production.
    Accept,
}

/// Augmented rule representation used during LALR(1) table construction.
#[derive(Clone, Debug)]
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
    /// Terminal set including `"$end"` (`id == 0`) and all `%token`s (`1..=tokens.len()`).
    term_ids: BTreeMap<String, usize>,
    /// Ordered terminal names indexed by terminal ID (`0` is `"$end"`).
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
/// Returns [`OlangError::ToolGeneration`] on malformed `.mly` syntax or missing `%start`/`%type` declarations.
pub fn compile_mly_grammar(mly_path: &Path, source: &str) -> OlangResult<YaccGenerated> {
    let spec = parse_mly_spec(mly_path, source)?;
    build_lalr_and_render(mly_path, &spec)
}

/// Parses raw `.mly` text into a validated [`YaccSpec`].
///
/// # Arguments
/// * `mly_path` - `.mly` path for diagnostics.
/// * `source` - Raw UTF-8 `.mly` text.
///
/// # Returns
/// Validated [`YaccSpec`].
///
/// # Errors
/// Returns [`OlangError::ToolGeneration`] on syntax errors, missing `%%`, or missing `%start`/`%type`.
pub fn parse_mly_spec(mly_path: &Path, source: &str) -> OlangResult<YaccSpec> {
    let mut p = MlyParser::new(mly_path, source);
    let mut header = None;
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
            header = Some(p.parse_percent_header()?);
            continue;
        }
        p.parse_declaration_line(
            &mut tokens,
            &mut starts,
            &mut symbol_types,
            &mut precedences,
        )?;
    }

    let rules = p.parse_rules_section()?;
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
                let mut depth: usize = 1;
                while depth > 0 {
                    if self.consume_exact("(*") {
                        depth = depth.saturating_add(1);
                    } else if self.consume_exact("*)") {
                        depth = depth.saturating_sub(1);
                    } else if self.bump().is_none() {
                        return Err(yacc_err(self.path, l, c, "unterminated (* ... *) comment"));
                    }
                }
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

    /// Parses `<type_expr>` enclosed in angle brackets (supporting nested `<...>`).
    ///
    /// # Returns
    /// Trimmed OCaml type string.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on missing or unclosed `<...>`.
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
            if b == b'<' {
                depth = depth.saturating_add(1);
            } else if b == b'>' {
                depth = depth.saturating_sub(1);
            }
        }
        let end = self.pos.saturating_sub(1);
        Ok(self.src.get(start..end).unwrap_or("").trim().to_owned())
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

    /// Parses one `%token`, `%start`, `%type`, `%left`, `%right`, or `%nonassoc` declaration.
    ///
    /// # Arguments
    /// * `tokens` - Token accumulator.
    /// * `starts` - Start-symbol accumulator.
    /// * `symbol_types` - `%type` map accumulator.
    /// * `precedences` - Precedence-level accumulator.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on unknown `%` directive.
    fn parse_declaration_line(
        &mut self,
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
                starts.extend(self.parse_ident_list_until_directive()?);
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

    /// Parses all `lhs : rhs1 { act1 } | rhs2 { act2 } ;` production groups after `%%`.
    ///
    /// # Returns
    /// Flattened [`ProductionRule`] vector.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on malformed productions or unclosed `{ action }`.
    fn parse_rules_section(&mut self) -> OlangResult<Vec<ProductionRule>> {
        let mut rules = Vec::new();
        loop {
            self.skip_ws_and_comments()?;
            if self.is_eof() || self.peek_str("%%") {
                break;
            }
            let lhs = self.parse_ident()?;
            self.skip_ws_and_comments()?;
            if !self.consume_exact(":") {
                return Err(self.err("expected ':' after rule nonterminal"));
            }
            self.skip_ws_and_comments()?;
            let _ = self.consume_exact("|");
            loop {
                let (rhs, prec_token, action_line, action_code) = self.parse_rule_alternative()?;
                rules.push(ProductionRule {
                    lhs: lhs.clone(),
                    rhs,
                    prec_token,
                    action_line,
                    action_code,
                });
                self.skip_ws_and_comments()?;
                if self.consume_exact("|") {
                    continue;
                }
                let _ = self.consume_exact(";");
                break;
            }
        }
        Ok(rules)
    }

    /// Parses one alternative `sym1 sym2 [%prec TOK] { action }`.
    ///
    /// # Returns
    /// `(rhs_symbols, prec_token, action_line, action_code)`.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on missing `{ action }`.
    fn parse_rule_alternative(
        &mut self,
    ) -> OlangResult<(Vec<String>, Option<String>, usize, String)> {
        let mut rhs = Vec::new();
        let mut prec_token = None;
        loop {
            self.skip_ws_and_comments()?;
            if self.peek_byte() == Some(b'{') {
                break;
            }
            if self.consume_exact("%prec") {
                self.skip_ws_and_comments()?;
                prec_token = Some(self.parse_ident()?);
                continue;
            }
            rhs.push(self.parse_ident()?);
        }
        let (action_line, action_code) = self.parse_braced_action()?;
        Ok((rhs, prec_token, action_line, action_code))
    }

    /// Parses a balanced `{ ... }` semantic action block.
    ///
    /// # Returns
    /// `(start_line, trimmed_action_code)`.
    ///
    /// # Errors
    /// Returns [`OlangError::ToolGeneration`] on unclosed `{`.
    fn parse_braced_action(&mut self) -> OlangResult<(usize, String)> {
        let l = self.line;
        let c = self.col;
        let _ = self.consume_exact("{");
        let start = self.pos;
        let mut depth: usize = 1;
        while depth > 0 {
            let Some(b) = self.bump() else {
                return Err(yacc_err(self.path, l, c, "unclosed '{' semantic action"));
            };
            match b {
                b'{' => depth = depth.saturating_add(1),
                b'}' => depth = depth.saturating_sub(1),
                b'"' => {
                    while let Some(sb) = self.bump() {
                        if sb == b'\\' {
                            let _ = self.bump();
                        } else if sb == b'"' {
                            break;
                        }
                    }
                }
                _ => {}
            }
        }
        let end = self.pos.saturating_sub(1);
        Ok((l, self.src.get(start..end).unwrap_or("").trim().to_owned()))
    }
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

/// Validates grammar symbols and computes `NULLABLE` and `FIRST` tables.
///
/// # Arguments
/// * `mly_path` - `.mly` path for error diagnostics.
/// * `spec` - [`YaccSpec`].
///
/// # Returns
/// Populated [`GrammarTables`].
///
/// # Errors
/// Returns [`OlangError::ToolGeneration`] if any RHS symbol is neither a `%token` nor a defined nonterminal.
fn build_grammar_tables(mly_path: &Path, spec: &YaccSpec) -> OlangResult<GrammarTables> {
    let mut term_ids = BTreeMap::new();
    let mut term_names = vec![String::from("$end")];
    term_ids.insert(String::from("$end"), 0);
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

/// Builds LALR(1) states (`0..starts.len()` are initial states per `%start` symbol) by merging LR(0) cores.
///
/// # Arguments
/// * `g` - [`GrammarTables`].
///
/// # Returns
/// `(lalr_states, transitions)`.
fn build_merged_lalr_states(g: &GrammarTables) -> (Vec<LalrState>, TransitionMap) {
    let all_terms: BTreeSet<usize> = (0..g.term_names.len()).collect();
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
                all_terms.clone(),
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

/// Renders the `.mli` interface signature for `spec`.
///
/// # Arguments
/// * `spec` - [`YaccSpec`].
///
/// # Returns
/// Valid OCaml `.mli` text.
fn render_yacc_mli(spec: &YaccSpec) -> String {
    let mut out = String::from("(* Generated by olang-yacc *)\ntype token =\n");
    for t in &spec.tokens {
        if let Some(ty) = &t.payload_ty {
            let _ = writeln!(out, "  | {} of ({ty})", t.name);
        } else {
            let _ = writeln!(out, "  | {}", t.name);
        }
    }
    out.push('\n');
    for st in &spec.starts {
        let ret_ty = spec.symbol_types.get(st).map_or("unit", String::as_str);
        let _ = writeln!(
            out,
            "val {st} : (Lexing.lexbuf -> token) -> Lexing.lexbuf -> {ret_ty}"
        );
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
        "\nexception Parse_error\n\
         type __yy_obj\n\
         external __yy_box : 'a -> __yy_obj = \"%identity\"\n\
         external __yy_unbox : __yy_obj -> 'a = \"%identity\"\n\n\
         let __yy_token_info (__t : token) : int * __yy_obj =\n  \
         match __t with\n",
    );
    for t in &spec.tokens {
        let tid = g.term_ids.get(&t.name).copied().unwrap_or(1);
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
    out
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

    // Immediate accept states (where an augmented start rule `__start_i -> S .` has zero shifts).
    out.push_str("\nlet __yy_is_immediate_accept (__st : int) : bool =\n  match __st with\n");
    for (sid, row) in action_table.iter().enumerate() {
        let has_accept = row.values().any(|&a| a == ParseAction::Accept);
        let has_shift = row.values().any(|a| matches!(a, ParseAction::Shift(_)));
        if has_accept && !has_shift {
            let _ = writeln!(out, "  | {sid} -> true");
        }
    }
    out.push_str("  | _ -> false\n\n");

    // Action lookup: returns `0` = error, `1` = accept, `2 + dst` = shift, `-(rule_idx + 1)` = reduce.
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

/// Emits `__yy_reduce` evaluating user semantic actions (`$1..$n`) with `#line` directives.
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
         match xs with h :: tl -> if i <= 0 then h else __yy_nth tl (i - 1) | [] -> raise Parse_error\n\n\
         let __yy_reduce (__rule : int) (__vstack : __yy_obj list) : int * int * __yy_obj =\n  \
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
        let _ = writeln!(out, "  | {ridx} ->");
        for (pos, sym) in urule.rhs.iter().enumerate() {
            let one_based = pos.saturating_add(1);
            if !action_mentions_dollar(&urule.action_code, one_based) {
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
        let rewritten = rewrite_dollar_vars(&urule.action_code, m);
        let _ = writeln!(out, "# {} \"{file_str}\"", urule.action_line);
        if let Some(lhs_ty) = spec.symbol_types.get(&urule.lhs) {
            let _ = writeln!(out, "    let __res : ({lhs_ty}) = ({rewritten}) in");
        } else {
            let _ = writeln!(out, "    let __res = ({rewritten}) in");
        }
        let _ = writeln!(out, "    ({nt_id}, {m}, __yy_box __res)");
    }
    out.push_str("  | _ -> raise Parse_error\n\n");
}

/// Emits the shift-reduce stack loop `__yy_run` and public `%start` entrypoints.
///
/// # Arguments
/// * `out` - Destination OCaml buffer.
/// * `spec` - [`YaccSpec`].
fn emit_yacc_driver_and_starts(out: &mut String, spec: &YaccSpec) {
    out.push_str(
        "let __yy_run (__init_state : int) (lexfun : Lexing.lexbuf -> token) (lexbuf : Lexing.lexbuf) : __yy_obj =\n  \
         let rec __loop (__sstack : int list) (__vstack : __yy_obj list) (__look : (int * __yy_obj) option) : __yy_obj =\n    \
         let __st = match __sstack with h :: _ -> h | [] -> raise Parse_error in\n    \
         if __yy_is_immediate_accept __st then\n      \
         match __vstack with v :: _ -> v | [] -> __yy_box ()\n    \
         else begin\n      \
         let (__tok_id, __tok_val) = match __look with\n        \
         | Some pair -> pair\n        \
         | None -> __yy_token_info (lexfun lexbuf)\n      \
         in\n      \
         let __act = __yy_action __st __tok_id in\n      \
         if __act = 1 then\n        \
         match __vstack with v :: _ -> v | [] -> __yy_box ()\n      \
         else if __act >= 2 then\n        \
         let __next_st = __act - 2 in\n        \
         __loop (__next_st :: __sstack) (__tok_val :: __vstack) None\n      \
         else if __act < 0 then\n        \
         let __rule = (-__act) - 1 in\n        \
         let (__nt, __len, __sem) = __yy_reduce __rule __vstack in\n        \
         let __sstack' = __yy_drop __len __sstack in\n        \
         let __vstack' = __yy_drop __len __vstack in\n        \
         let __top_st = match __sstack' with h :: _ -> h | [] -> raise Parse_error in\n        \
         let __goto_st = __yy_goto __top_st __nt in\n        \
         __loop (__goto_st :: __sstack') (__sem :: __vstack') (Some (__tok_id, __tok_val))\n      \
         else\n        \
         raise Parse_error\n    \
         end\n  \
         in\n  \
         __loop [__init_state] [] None\n\n",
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

/// Checks whether `action_code` contains `$index` (`$1`, `$2`, ...).
///
/// # Arguments
/// * `action_code` - Raw action string.
/// * `index` - 1-based positional index.
///
/// # Returns
/// `true` if `$index` appears in `action_code`.
fn action_mentions_dollar(action_code: &str, index: usize) -> bool {
    let needle = format!("${index}");
    let mut rest = action_code;
    while let Some(pos) = rest.find(&needle) {
        let after = rest.get(pos.saturating_add(needle.len())..).unwrap_or("");
        if !after.bytes().next().is_some_and(|b| b.is_ascii_digit()) {
            return true;
        }
        rest = after;
    }
    false
}

/// Rewrites `$1 .. $max_n` positional semantic references to `__yy_1 .. __yy_max_n` outside string literals.
///
/// # Arguments
/// * `action_code` - Raw semantic action string.
/// * `max_n` - RHS symbol count.
///
/// # Returns
/// Rewritten OCaml expression string.
fn rewrite_dollar_vars(action_code: &str, max_n: usize) -> String {
    let mut out = String::with_capacity(action_code.len().saturating_add(16));
    let bytes = action_code.as_bytes();
    let mut i: usize = 0;
    let mut in_str = false;
    while let Some(&b) = bytes.get(i) {
        if in_str {
            out.push(char::from(b));
            if b == b'\\' {
                let _ = bytes
                    .get(i.saturating_add(1))
                    .map(|&nb| out.push(char::from(nb)));
                i = i.saturating_add(2);
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i = i.saturating_add(1);
            continue;
        }
        if b == b'"' {
            in_str = true;
            out.push('"');
            i = i.saturating_add(1);
            continue;
        }
        if b == b'$' {
            let mut end = i.saturating_add(1);
            while bytes.get(end).is_some_and(u8::is_ascii_digit) {
                end = end.saturating_add(1);
            }
            let n = action_code
                .get(i.saturating_add(1)..end)
                .and_then(|num_s| num_s.parse::<usize>().ok())
                .unwrap_or(0);
            if n >= 1 && n <= max_n {
                let _ = write!(out, "__yy_{n}");
                i = end;
                continue;
            }
        }
        out.push(char::from(b));
        i = i.saturating_add(1);
    }
    out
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
