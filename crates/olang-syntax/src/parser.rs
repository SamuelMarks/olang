// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Recursive-descent and Pratt parser entrypoints and core cursor utilities for OCaml 5.5.2.
//!
//! Exposes `parse_implementation` for `.ml` units and `parse_interface` for `.mli` units.

use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_types::{
    OcamlStandard,
    compiler::{AttrName, LowerIdent, OperatorIdent, UpperIdent},
    span::{ByteOffset, SourceSpan},
};

use crate::{
    ast::{
        AstArena, AttrPayload, AttrStyle, Attribute, BoolLit, Constant, CustomIndexOp, Expr,
        ImplementationUnit, IndexBracket, IndexOpAccess, IndexOpArity, InterfaceUnit, ModExpr,
        ModPath, ModType, ModTypeName, QualIdent, SigItem, StructItem, ValueName,
    },
    lexer::{
        Comment, Keyword, Token, TokenKind, tokenize_with_comments, validate_tokens_for_standard,
    },
    source_map::SourceMap,
};

/// Associativity of an infix OCaml operator level.
#[derive(Clone, Copy)]
pub(crate) enum Assoc {
    /// Left-associative (`(a op b) op c`).
    Left,
    /// Right-associative (`a op (b op c)`).
    Right,
}

/// Resolved infix operator descriptor produced during Pratt expression parsing.
pub(crate) enum InfixDescriptor {
    /// Right-associative list `::` constructor (`prec = 60`).
    Cons,
    /// Symbolic infix operator (`+`, `=`, `!=`, `:=`, `|>`, `@@`, `&&`, `||`, etc.).
    Symbolic(OperatorIdent),
    /// Keyword infix operator (`mod`, `land`, `lor`, `lxor`, `lsl`, `lsr`, `asr`, `or`).
    Keyword(Keyword),
}

/// Stateful token-stream cursor and [`AstArena`] builder shared across all grammar submodules.
pub(crate) struct Parser {
    /// Complete token vector terminated by [`TokenKind::Eof`].
    pub(crate) tokens: Vec<Token>,
    /// Current 0-based cursor index into `tokens`.
    pub(crate) pos: usize,
    /// Logical location resolver for syntax error reporting.
    pub(crate) source_map: SourceMap,
    /// Arena accumulating parsed AST nodes.
    pub(crate) arena: AstArena,
    /// Fallback EOF span used when cursor reaches end-of-stream.
    pub(crate) eof_span: SourceSpan,
    /// `true` while parsing `: <ModType>` immediately before `= <ModExpr>` in `module` / `module rec`.
    pub(crate) in_mod_binding_sig: bool,
}

impl Parser {
    /// Constructs a [`Parser`] from a tokenized stream and [`SourceMap`].
    ///
    /// # Arguments
    /// * `tokens` - Lexical token stream ending with [`TokenKind::Eof`].
    /// * `source_map` - [`SourceMap`] resolving byte offsets to `(file, line, column)`.
    ///
    /// # Returns
    /// Initialized [`Parser`] positioned at token `0`.
    pub(crate) fn new(tokens: Vec<Token>, source_map: SourceMap) -> Self {
        let zero_span = SourceSpan::from_ordered(ByteOffset::new(0), 0);
        let eof_span = tokens.last().map_or(zero_span, |t| t.span);
        Self {
            tokens,
            pos: 0,
            source_map,
            arena: AstArena::new(),
            eof_span,
            in_mod_binding_sig: false,
        }
    }

    /// Peeks at the current [`TokenKind`] without advancing the cursor.
    ///
    /// # Returns
    /// Borrowed [`TokenKind`] at `self.pos` (or `&TokenKind::Eof`).
    pub(crate) fn peek(&self) -> &TokenKind {
        self.tokens
            .get(self.pos)
            .map_or(&TokenKind::Eof, |tok| &tok.kind)
    }

    /// Peeks at the [`TokenKind`] `offset` tokens ahead of `self.pos`.
    ///
    /// # Arguments
    /// * `offset` - Relative lookahead token offset.
    ///
    /// # Returns
    /// Borrowed [`TokenKind`] at `self.pos + offset` (or `&TokenKind::Eof`).
    pub(crate) fn peek_at(&self, offset: usize) -> &TokenKind {
        self.tokens
            .get(self.pos.saturating_add(offset))
            .map_or(&TokenKind::Eof, |tok| &tok.kind)
    }

    /// Returns the [`SourceSpan`] of the current token.
    ///
    /// # Returns
    /// Current token [`SourceSpan`].
    pub(crate) fn span(&self) -> SourceSpan {
        self.tokens
            .get(self.pos)
            .map_or(self.eof_span, |tok| tok.span)
    }

    /// Returns the [`SourceSpan`] of the most recently consumed token.
    ///
    /// # Returns
    /// Previous token [`SourceSpan`] (or `eof_span` at position `0`).
    pub(crate) fn prev_span(&self) -> SourceSpan {
        self.pos
            .checked_sub(1)
            .and_then(|idx| self.tokens.get(idx))
            .map_or(self.eof_span, |tok| tok.span)
    }

    /// Merges `start` with [`Self::prev_span`] into an enclosing [`SourceSpan`].
    ///
    /// # Arguments
    /// * `start` - Span of the construct's opening token.
    ///
    /// # Returns
    /// Combined [`SourceSpan`] from `start.start()` to `prev_span().end()`.
    pub(crate) fn join_span(&self, start: SourceSpan) -> SourceSpan {
        let len = self
            .prev_span()
            .end()
            .get()
            .saturating_sub(start.start().get())
            .max(start.len());
        SourceSpan::from_ordered(start.start(), len)
    }

    /// Consumes and returns the current [`Token`], advancing `self.pos`.
    ///
    /// # Returns
    /// Consumed [`Token`].
    pub(crate) fn bump(&mut self) -> Token {
        let tok = self.tokens.get(self.pos).cloned().unwrap_or(Token {
            kind: TokenKind::Eof,
            span: self.eof_span,
        });
        self.pos = self.pos.saturating_add(1);
        tok
    }

    /// Builds a structured [`OlangError::Syntax`] at the current token location (non-generic to avoid monomorphization bloat).
    ///
    /// # Arguments
    /// * `expected` - Human-readable description of expected grammar construct.
    ///
    /// # Returns
    /// Populated [`OlangError::Syntax`].
    pub(crate) fn syntax_err(&self, expected: &str) -> OlangError {
        let loc = self.source_map.resolve_offset(self.span().start());
        OlangError::Syntax {
            file: loc.file,
            line: loc.line.get(),
            column: loc.column.get(),
            expected: expected.to_owned(),
            found: self.peek().canonical_summary(),
        }
    }

    /// Reports whether the current token is the reserved keyword `kw`.
    ///
    /// # Arguments
    /// * `kw` - Target [`Keyword`].
    ///
    /// # Returns
    /// `true` iff `self.peek()` is `TokenKind::Keyword(kw)`.
    pub(crate) fn at_kw(&self, kw: Keyword) -> bool {
        matches!(self.peek(), TokenKind::Keyword(k) if *k == kw)
    }

    /// Consumes the current token if it equals `Keyword(kw)`.
    ///
    /// # Arguments
    /// * `kw` - Target [`Keyword`].
    ///
    /// # Returns
    /// `true` if `kw` was matched and consumed; `false` otherwise.
    pub(crate) fn eat_kw(&mut self, kw: Keyword) -> bool {
        if self.at_kw(kw) {
            let _ = self.bump();
            true
        } else {
            false
        }
    }

    /// Requires and consumes the reserved keyword `kw`.
    ///
    /// # Arguments
    /// * `kw` - Required [`Keyword`].
    ///
    /// # Returns
    /// [`SourceSpan`] of the consumed keyword token.
    ///
    /// # Errors
    /// Returns [`OlangError::Syntax`] if the current token is not `kw`.
    pub(crate) fn expect_kw(&mut self, kw: Keyword) -> OlangResult<SourceSpan> {
        if self.at_kw(kw) {
            Ok(self.bump().span)
        } else {
            Err(self.syntax_err(kw.as_str()))
        }
    }

    /// Consumes the current token if `pred(self.peek())` holds.
    ///
    /// # Arguments
    /// * `pred` - Token predicate function.
    ///
    /// # Returns
    /// `true` if matched and consumed.
    pub(crate) fn eat_if(&mut self, pred: fn(&TokenKind) -> bool) -> bool {
        if pred(self.peek()) {
            let _ = self.bump();
            true
        } else {
            false
        }
    }

    /// Requires and consumes a token satisfying `pred`.
    ///
    /// # Arguments
    /// * `pred` - Token predicate function.
    /// * `expected` - Expected token label for diagnostics.
    ///
    /// # Returns
    /// Consumed [`Token`].
    ///
    /// # Errors
    /// Returns [`OlangError::Syntax`] if `pred(self.peek())` is `false`.
    pub(crate) fn expect_if(
        &mut self,
        pred: fn(&TokenKind) -> bool,
        expected: &'static str,
    ) -> OlangResult<Token> {
        if pred(self.peek()) {
            Ok(self.bump())
        } else {
            Err(self.syntax_err(expected))
        }
    }

    /// Consumes a required lowercase identifier (`TokenKind::Lower`).
    ///
    /// # Returns
    /// Validated [`LowerIdent`].
    ///
    /// # Errors
    /// Returns [`OlangError::Syntax`] if the current token is not a lowercase identifier.
    pub(crate) fn expect_lower(&mut self) -> OlangResult<LowerIdent> {
        if let TokenKind::Lower(id) = self.peek().clone() {
            let _ = self.bump();
            Ok(id)
        } else {
            Err(self.syntax_err("lowercase identifier"))
        }
    }

    /// Consumes a required uppercase identifier (`TokenKind::Upper`).
    ///
    /// # Returns
    /// Validated [`UpperIdent`].
    ///
    /// # Errors
    /// Returns [`OlangError::Syntax`] if the current token is not an uppercase identifier.
    pub(crate) fn expect_upper(&mut self) -> OlangResult<UpperIdent> {
        if let TokenKind::Upper(id) = self.peek().clone() {
            let _ = self.bump();
            Ok(id)
        } else {
            Err(self.syntax_err("uppercase identifier"))
        }
    }

    /// Parses a dotted uppercase module path (`M` or `M.N`), optionally allowing `F(A)` applications.
    ///
    /// # Arguments
    /// * `allow_apply` - `true` in type/signature positions (`F(A).t`), `false` in value/pattern positions.
    ///
    /// # Returns
    /// Parsed [`ModPath`].
    ///
    /// # Errors
    /// Returns [`OlangError::Syntax`] if no leading uppercase module identifier is present.
    pub(crate) fn parse_mod_path(&mut self, allow_apply: bool) -> OlangResult<ModPath> {
        let first = self.expect_upper()?;
        let mut path = ModPath::Ident(first);
        loop {
            if allow_apply && matches!(self.peek(), TokenKind::LParen) {
                let _ = self.bump();
                let arg = self.parse_mod_path(true)?;
                let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
                path = ModPath::Apply(Box::new(path), Box::new(arg));
            } else if matches!(self.peek(), TokenKind::Dot)
                && matches!(self.peek_at(1), TokenKind::Upper(_))
            {
                let _ = self.bump();
                let sub = self.expect_upper()?;
                path = ModPath::Dot(Box::new(path), sub);
            } else {
                break;
            }
        }
        Ok(path)
    }

    /// Parses an optionally module-qualified lowercase identifier (`x`, `M.x`, or `F(A).t`).
    ///
    /// # Arguments
    /// * `allow_apply` - Whether functor applications (`F(A).t`) are permitted in the module prefix.
    ///
    /// # Returns
    /// Parsed `QualIdent<LowerIdent>`.
    ///
    /// # Errors
    /// Returns [`OlangError::Syntax`] if a lowercase terminal identifier is missing.
    pub(crate) fn parse_qual_lower(
        &mut self,
        allow_apply: bool,
    ) -> OlangResult<QualIdent<LowerIdent>> {
        if matches!(self.peek(), TokenKind::Upper(_)) {
            let mp = self.parse_mod_path(allow_apply)?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::Dot), "'.'")?;
            let name = self.expect_lower()?;
            Ok(QualIdent {
                module_path: Some(mp),
                name,
            })
        } else {
            let name = self.expect_lower()?;
            Ok(QualIdent {
                module_path: None,
                name,
            })
        }
    }

    /// Parses a module-type identifier (`UPPER` or `lower`).
    ///
    /// # Returns
    /// Parsed [`ModTypeName`].
    ///
    /// # Errors
    /// Returns [`OlangError::Syntax`] if neither an uppercase nor lowercase identifier is present.
    pub(crate) fn parse_mod_type_name(&mut self) -> OlangResult<ModTypeName> {
        if let TokenKind::Upper(u) = self.peek().clone() {
            let _ = self.bump();
            Ok(ModTypeName::Upper(u))
        } else if let TokenKind::Lower(l) = self.peek().clone() {
            let _ = self.bump();
            Ok(ModTypeName::Lower(l))
        } else {
            Err(self.syntax_err("module type name"))
        }
    }

    /// Parses an optionally module-qualified module-type path (`S` or `M.N.S`).
    ///
    /// # Returns
    /// Parsed `QualIdent<ModTypeName>`.
    ///
    /// # Errors
    /// Returns [`OlangError::Syntax`] on malformed module-type paths.
    pub(crate) fn parse_mod_type_path(&mut self) -> OlangResult<QualIdent<ModTypeName>> {
        if matches!(self.peek(), TokenKind::Upper(_)) && matches!(self.peek_at(1), TokenKind::Dot) {
            let first = self.expect_upper()?;
            let mut mp = ModPath::Ident(first);
            while matches!(self.peek(), TokenKind::Dot)
                && matches!(self.peek_at(1), TokenKind::Upper(_))
                && matches!(self.peek_at(2), TokenKind::Dot)
            {
                let _ = self.bump();
                let next_u = self.expect_upper()?;
                mp = ModPath::Dot(Box::new(mp), next_u);
            }
            let _ = self.expect_if(|k| matches!(k, TokenKind::Dot), "'.'")?;
            let name = self.parse_mod_type_name()?;
            Ok(QualIdent {
                module_path: Some(mp),
                name,
            })
        } else {
            let name = self.parse_mod_type_name()?;
            Ok(QualIdent {
                module_path: None,
                name,
            })
        }
    }

    /// Checks if the current token is `(` followed by a standard or custom indexing operator and `)`, returning `Some(ValueName)` if so.
    ///
    /// Supports `( + )`, `( mod )`, `( .%() )`, `( .%()<- )`, `( .%[] )`, `( .%[]<- )`,
    /// `( .%{} )`, `( .%{}<- )`, `( .%(;..) )`, `( .%[;..]<- )`, and `( .() )` / `( .[]<- )`.
    ///
    /// # Returns
    /// `Some(ValueName)` when a parenthesized operator was matched and consumed, or `None`.
    pub(crate) fn try_eat_paren_operator(&mut self) -> Option<ValueName> {
        if !matches!(self.peek(), TokenKind::LParen) {
            return None;
        }
        if matches!(self.peek_at(2), TokenKind::RParen)
            && let Some(op_val) = token_as_operator_value_name(self.peek_at(1))
        {
            self.pos = self.pos.saturating_add(3);
            return Some(op_val);
        }
        self.try_eat_custom_index_operator()
    }

    /// Checks for `( . [op] (() | [] | {} | (;..) | [;..] | {;..}) [<-] )` starting at `LParen`.
    ///
    /// # Returns
    /// `Some(ValueName::IndexOperator)` when matched and consumed, or `None`.
    fn try_eat_custom_index_operator(&mut self) -> Option<ValueName> {
        if !matches!(self.peek_at(1), TokenKind::Dot) {
            return None;
        }
        let (op, mut cur) = if let TokenKind::InfixOp(o) | TokenKind::PrefixOp(o) = self.peek_at(2)
        {
            (Some(o.clone()), 3_usize)
        } else {
            (None, 2_usize)
        };
        let bracket = if matches!(self.peek_at(cur), TokenKind::LParen) {
            IndexBracket::Paren
        } else if matches!(self.peek_at(cur), TokenKind::LBracket) {
            IndexBracket::Bracket
        } else if matches!(self.peek_at(cur), TokenKind::LBrace) {
            IndexBracket::Brace
        } else {
            return None;
        };
        cur = cur.saturating_add(1);
        let arity = if matches!(self.peek_at(cur), TokenKind::Semi)
            && matches!(self.peek_at(cur.saturating_add(1)), TokenKind::DotDot)
        {
            cur = cur.saturating_add(2);
            IndexOpArity::MultiIndex
        } else {
            IndexOpArity::Single
        };
        let closes_bracket = matches!(
            (bracket, self.peek_at(cur)),
            (IndexBracket::Paren, TokenKind::RParen)
                | (IndexBracket::Bracket, TokenKind::RBracket)
                | (IndexBracket::Brace, TokenKind::RBrace)
        );
        if !closes_bracket {
            return None;
        }
        cur = cur.saturating_add(1);
        let access = if matches!(self.peek_at(cur), TokenKind::LeftArrow) {
            cur = cur.saturating_add(1);
            IndexOpAccess::Set
        } else {
            IndexOpAccess::Get
        };
        if !matches!(self.peek_at(cur), TokenKind::RParen) {
            return None;
        }
        self.pos = self.pos.saturating_add(cur.saturating_add(1));
        Some(ValueName::IndexOperator(CustomIndexOp {
            op,
            bracket,
            arity,
            access,
        }))
    }

    /// Parses a [`ValueName`]: either `LowerIdent` or parenthesized operator `( + )`.
    ///
    /// # Returns
    /// Parsed [`ValueName`].
    ///
    /// # Errors
    /// Returns [`OlangError::Syntax`] if neither a value identifier nor `( op )` is present.
    pub(crate) fn parse_value_name(&mut self) -> OlangResult<ValueName> {
        if let Some(op_name) = self.try_eat_paren_operator() {
            Ok(op_name)
        } else {
            Ok(ValueName::Ident(self.expect_lower()?))
        }
    }

    /// Parses a dotted attribute or extension identifier (`unboxed`, `atomic.loc`, `ocaml.warning`).
    ///
    /// # Returns
    /// Validated [`AttrName`].
    ///
    /// # Errors
    /// Returns [`OlangError::Syntax`] if no valid identifier segments appear.
    pub(crate) fn parse_attr_name(&mut self) -> OlangResult<AttrName> {
        let mut raw = self.take_attr_segment_text();
        while self.eat_if(|k| matches!(k, TokenKind::Dot)) {
            raw.push('.');
            raw.push_str(&self.take_attr_segment_text());
        }
        AttrName::new(raw).map_err(|_| self.syntax_err("attribute identifier"))
    }

    /// Consumes one `Lower`, `Upper`, or `Keyword` segment if present, or returns `""` so [`AttrName::new`] rejects invalid attributes.
    ///
    /// # Returns
    /// Segment text (empty if current token is not an identifier/keyword).
    fn take_attr_segment_text(&mut self) -> String {
        if let TokenKind::Lower(id) = self.peek().clone() {
            let _ = self.bump();
            id.as_str().to_owned()
        } else if let TokenKind::Upper(id) = self.peek().clone() {
            let _ = self.bump();
            id.as_str().to_owned()
        } else if let TokenKind::Keyword(kw) = self.peek().clone() {
            let _ = self.bump();
            kw.as_str().to_owned()
        } else {
            String::new()
        }
    }

    /// Reports whether the token immediately after `:` in `[%ext: ...]` starts a signature (`PSig`) rather than a type (`PTyp`).
    ///
    /// # Returns
    /// `true` if `self.peek()` can only begin a signature item list (or empty `:` before `]`).
    fn is_attr_signature_payload_start(&self) -> bool {
        matches!(
            self.peek(),
            TokenKind::RBracket
                | TokenKind::SemiSemi
                | TokenKind::LBracketAtAtAt
                | TokenKind::LBracketPercentPercent
                | TokenKind::Keyword(
                    Keyword::Val
                        | Keyword::External
                        | Keyword::Type
                        | Keyword::Exception
                        | Keyword::Module
                        | Keyword::Open
                        | Keyword::Include
                        | Keyword::Class,
                )
        )
    }

    /// Parses an attribute or extension [`AttrPayload`] up to the closing `]`.
    ///
    /// Supports `Empty`, `Signature` (`: val ...`), `Type` (`: ty`), `Pattern` (`? pat [when g]`),
    /// single-expression `Expr`, and multi-item/declaration `Structure` (`PStr`).
    ///
    /// # Returns
    /// Parsed [`AttrPayload`].
    ///
    /// # Errors
    /// Returns [`OlangError::Syntax`] if the payload or closing `]` is malformed.
    pub(crate) fn parse_attr_payload_and_close(&mut self) -> OlangResult<AttrPayload> {
        let payload = if matches!(self.peek(), TokenKind::RBracket) {
            AttrPayload::Empty
        } else if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
            if self.is_attr_signature_payload_start() {
                let sig_items = self.parse_sig_items_until_rbracket()?;
                AttrPayload::Signature(sig_items)
            } else {
                let ty = self.parse_type_expr()?;
                AttrPayload::Type(ty)
            }
        } else if self.eat_if(|k| matches!(k, TokenKind::Question)) {
            let pat = self.parse_match_arm_pattern()?;
            let guard = if self.eat_kw(Keyword::When) {
                Some(self.parse_expr()?)
            } else {
                None
            };
            AttrPayload::Pattern { pat, guard }
        } else {
            let items = self.parse_struct_items_until_rbracket()?;
            if let [single_id] = items.as_slice() {
                let node = self.arena.get(*single_id)?;
                if node.attrs.is_empty()
                    && let StructItem::Eval(expr_id) = node.kind
                {
                    AttrPayload::Expr(expr_id)
                } else {
                    AttrPayload::Structure(items)
                }
            } else {
                AttrPayload::Structure(items)
            }
        };
        let _ = self.expect_if(|k| matches!(k, TokenKind::RBracket), "']'")?;
        Ok(payload)
    }

    /// Parses a single `[@...]`, `[@@...]`, or `[@@@...]` attribute when the opening token was already matched.
    ///
    /// # Arguments
    /// * `style` - [`AttrStyle`] corresponding to the opening bracket token.
    ///
    /// # Returns
    /// Parsed [`Attribute`].
    ///
    /// # Errors
    /// Returns [`OlangError::Syntax`] on malformed attribute syntax.
    pub(crate) fn parse_attribute(&mut self, style: AttrStyle) -> OlangResult<Attribute> {
        let start = self.bump().span;
        let name = self.parse_attr_name()?;
        let payload = self.parse_attr_payload_and_close()?;
        let span = self.join_span(start);
        Ok(Attribute {
            style,
            name,
            payload,
            span,
        })
    }

    /// Collects zero or more consecutive `[@...]` attributes.
    ///
    /// # Returns
    /// Vector of [`AttrStyle::ItemAt`] attributes.
    ///
    /// # Errors
    /// Returns [`OlangError::Syntax`] on malformed attributes.
    pub(crate) fn parse_item_at_attrs(&mut self) -> OlangResult<Vec<Attribute>> {
        let mut attrs = Vec::new();
        while matches!(self.peek(), TokenKind::LBracketAt) {
            attrs.push(self.parse_attribute(AttrStyle::ItemAt)?);
        }
        Ok(attrs)
    }

    /// Collects zero or more consecutive `[@@...]` declaration attributes.
    ///
    /// # Returns
    /// Vector of [`AttrStyle::DeclAtAt`] attributes.
    ///
    /// # Errors
    /// Returns [`OlangError::Syntax`] on malformed attributes.
    pub(crate) fn parse_decl_atat_attrs(&mut self) -> OlangResult<Vec<Attribute>> {
        let mut attrs = Vec::new();
        while matches!(self.peek(), TokenKind::LBracketAtAt) {
            attrs.push(self.parse_attribute(AttrStyle::DeclAtAt)?);
        }
        Ok(attrs)
    }

    /// Checks if the current token is `%` (`InfixOp("%")`) and consumes `%` followed by a dotted extension [`AttrName`].
    ///
    /// # Returns
    /// `Ok(Some(AttrName))` when `%ext` is present after a keyword, or `Ok(None)` otherwise.
    ///
    /// # Errors
    /// Returns [`OlangError::Syntax`] if `%` is not followed by a valid extension identifier.
    pub(crate) fn try_parse_percent_ext(&mut self) -> OlangResult<Option<AttrName>> {
        if self.eat_if(|k| matches!(k, TokenKind::InfixOp(op) if op.as_str() == "%")) {
            Ok(Some(self.parse_attr_name()?))
        } else {
            Ok(None)
        }
    }

    /// Parses an unsigned atomic literal constant (`IntLit`, `FloatLit`, `CharLit`, `StringLit`, `RawStringLit`, `true`, `false`).
    ///
    /// # Returns
    /// `Some((Constant, SourceSpan))` if the current token is an atomic literal, or `None`.
    pub(crate) fn try_eat_atomic_constant(&mut self) -> Option<(Constant, SourceSpan)> {
        let constant = if let TokenKind::IntLit(raw, suf) = self.peek() {
            Constant::Int(raw.clone(), *suf)
        } else if let TokenKind::FloatLit(raw) = self.peek() {
            Constant::Float(raw.clone())
        } else if let TokenKind::CharLit(ch) = self.peek() {
            Constant::Char(*ch)
        } else if let TokenKind::StringLit(bytes) = self.peek() {
            Constant::String(bytes.clone())
        } else if let TokenKind::RawStringLit(delim, body) = self.peek() {
            Constant::RawString {
                delim: delim.clone(),
                body: body.clone(),
            }
        } else if self.at_kw(Keyword::True) {
            Constant::Bool(BoolLit::True)
        } else if self.at_kw(Keyword::False) {
            Constant::Bool(BoolLit::False)
        } else {
            return None;
        };
        let span = self.bump().span;
        Some((constant, span))
    }
}

/// Converts a single operator token inside `( op )` into its [`ValueName`].
///
/// # Arguments
/// * `kind` - Candidate [`TokenKind`] between `(` and `)`.
///
/// # Returns
/// `Some(ValueName)` if `kind` is a valid parenthesized OCaml operator, or `None`.
pub(crate) fn token_as_operator_value_name(kind: &TokenKind) -> Option<ValueName> {
    if let TokenKind::PrefixOp(op) | TokenKind::InfixOp(op) = kind {
        Some(ValueName::Operator(op.clone()))
    } else if let TokenKind::LetOp(lop) = kind {
        OperatorIdent::new(lop.clone())
            .ok()
            .map(ValueName::Operator)
    } else if matches!(kind, TokenKind::Equal) {
        OperatorIdent::new("=").ok().map(ValueName::Operator)
    } else if matches!(kind, TokenKind::ColonEqual) {
        OperatorIdent::new(":=").ok().map(ValueName::Operator)
    } else if matches!(kind, TokenKind::PlusEqual) {
        OperatorIdent::new("+=").ok().map(ValueName::Operator)
    } else if let TokenKind::Keyword(
        kw @ (Keyword::Mod
        | Keyword::Land
        | Keyword::Lor
        | Keyword::Lxor
        | Keyword::Lsl
        | Keyword::Lsr
        | Keyword::Asr
        | Keyword::Or),
    ) = kind
    {
        Some(ValueName::KeywordOp(*kw))
    } else {
        None
    }
}

/// Classifies an infix [`TokenKind`] into its `(precedence, Assoc, InfixDescriptor)` triple per OCaml 5.5.2 rules.
///
/// # Arguments
/// * `kind` - Candidate infix token.
///
/// # Returns
/// `Some((prec, assoc, desc))` if `kind` is an infix operator, or `None`.
pub(crate) fn classify_infix_token(kind: &TokenKind) -> Option<(u8, Assoc, InfixDescriptor)> {
    if matches!(kind, TokenKind::ColonEqual) {
        OperatorIdent::new(":=")
            .ok()
            .map(|op| (15, Assoc::Right, InfixDescriptor::Symbolic(op)))
    } else if matches!(kind, TokenKind::Keyword(Keyword::Or)) {
        Some((25, Assoc::Right, InfixDescriptor::Keyword(Keyword::Or)))
    } else if matches!(kind, TokenKind::Equal) {
        OperatorIdent::new("=")
            .ok()
            .map(|op| (35, Assoc::Left, InfixDescriptor::Symbolic(op)))
    } else if matches!(kind, TokenKind::ColonColon) {
        Some((60, Assoc::Right, InfixDescriptor::Cons))
    } else if let TokenKind::Keyword(
        kw @ (Keyword::Mod | Keyword::Land | Keyword::Lor | Keyword::Lxor),
    ) = kind
    {
        Some((80, Assoc::Left, InfixDescriptor::Keyword(*kw)))
    } else if let TokenKind::Keyword(kw @ (Keyword::Lsl | Keyword::Lsr | Keyword::Asr)) = kind {
        Some((90, Assoc::Right, InfixDescriptor::Keyword(*kw)))
    } else if let TokenKind::InfixOp(op) = kind {
        let s = op.as_str();
        let (prec, assoc) = if s == "||" {
            (25, Assoc::Right)
        } else if s == "&&" || s == "&" {
            (30, Assoc::Right)
        } else if s.starts_with('#') {
            (95, Assoc::Left)
        } else if s.starts_with("**") {
            (90, Assoc::Right)
        } else if s.starts_with('*') || s.starts_with('/') || s.starts_with('%') {
            (80, Assoc::Left)
        } else if s.starts_with('+') || s.starts_with('-') {
            (70, Assoc::Left)
        } else if s.starts_with('@') || s.starts_with('^') {
            (50, Assoc::Right)
        } else {
            (35, Assoc::Left)
        };
        Some((prec, assoc, InfixDescriptor::Symbolic(op.clone())))
    } else {
        None
    }
}

/// Parses a pre-tokenized `.ml` token stream into an [`ImplementationUnit`] and [`SourceMap`].
///
/// # Arguments
/// * `tokens` - Lexical token stream ending with [`TokenKind::Eof`].
/// * `source_map` - [`SourceMap`] resolving byte offsets to logical coordinates.
///
/// # Returns
/// Pair of [`ImplementationUnit`] and [`SourceMap`].
///
/// # Errors
/// Returns [`OlangError::Syntax`] on malformed structure items.
pub(crate) fn parse_implementation_tokens(
    tokens: Vec<Token>,
    source_map: SourceMap,
) -> OlangResult<(ImplementationUnit, SourceMap)> {
    let mut parser = Parser::new(tokens, source_map);
    let items = parser.parse_struct_items_until(false)?;
    Ok((
        ImplementationUnit {
            arena: parser.arena,
            items,
        },
        parser.source_map,
    ))
}

/// Extracts the trimmed prose body of an ocamldoc `(** ... *)` comment, excluding plain `(* ... *)`, empty `(**)`, and `(*** ... *)`.
///
/// # Arguments
/// * `comment_text` - Raw comment slice including delimiters.
///
/// # Returns
/// `Some(trimmed_doc_body)` for valid ocamldoc comments, or `None` for non-doc comments.
fn extract_docstring_body(comment_text: &str) -> Option<&str> {
    let inner = comment_text.strip_prefix("(**")?.strip_suffix("*)")?;
    let trimmed = inner.trim();
    (!inner.starts_with('*') && !trimmed.is_empty()).then_some(trimmed)
}

/// Builds a `[@@ocaml.doc "..."]` or `[@@@ocaml.text "..."]` [`Attribute`] stored in `arena`.
///
/// # Arguments
/// * `arena` - Mutable [`AstArena`].
/// * `style` - [`AttrStyle::DeclAtAt`] (`ocaml.doc`) or [`AttrStyle::FloatingAtAtAt`] (`ocaml.text`).
/// * `attr_raw_name` - `"ocaml.doc"` or `"ocaml.text"`.
/// * `body` - Extracted docstring body text.
/// * `span` - Original comment [`SourceSpan`].
///
/// # Returns
/// Constructed [`Attribute`].
///
/// # Errors
/// Returns [`OlangError`] only if `attr_raw_name` fails [`AttrName::new`].
fn make_docstring_attr(
    arena: &mut AstArena,
    style: AttrStyle,
    attr_raw_name: &str,
    body: &str,
    span: SourceSpan,
) -> OlangResult<Attribute> {
    let name = AttrName::new(attr_raw_name)?;
    let str_expr = arena.alloc(
        Expr::Constant(Constant::String(body.as_bytes().to_vec())),
        span,
    );
    Ok(Attribute {
        style,
        name,
        payload: AttrPayload::Expr(str_expr),
        span,
    })
}

/// Attaches unconsumed `(** ... *)` docstrings within `range` onto `items` (recursing into nested `struct ... end` blocks first).
///
/// Adjacent docstrings (same-line trailing or immediately preceding with 0 blank lines) attach as
/// `[@@ocaml.doc "..."]`; standalone docstrings separated by blank lines become `[@@@ocaml.text "..."]`.
///
/// # Arguments
/// * `arena` - Mutable [`AstArena`].
/// * `items` - Structure item list for the current scope.
/// * `range` - Enclosing byte-offset range `(lo, hi)`.
/// * `docs` - Mutable `(span, body, consumed)` docstring table.
/// * `source_map` - [`SourceMap`] resolving physical line numbers.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn attach_docstrings_in_struct_items(
    arena: &mut AstArena,
    items: &mut Vec<olang_types::compiler::StructItemId>,
    range: (usize, usize),
    docs: &mut [(SourceSpan, &str, bool)],
    source_map: &SourceMap,
) -> OlangResult<()> {
    for slot in items.iter_mut() {
        let node = arena.get(*slot)?.clone();
        if let StructItem::Module(mut mb) = node.kind {
            let me_node = arena.get(mb.expr)?.clone();
            if let ModExpr::Struct(mut sub_items) = me_node.kind {
                let sub_range = (me_node.span.start().get(), me_node.span.end().get());
                attach_docstrings_in_struct_items(
                    arena,
                    &mut sub_items,
                    sub_range,
                    docs,
                    source_map,
                )?;
                mb.expr =
                    arena.alloc_with_attrs(ModExpr::Struct(sub_items), me_node.span, me_node.attrs);
                *slot = arena.alloc_with_attrs(StructItem::Module(mb), node.span, node.attrs);
            }
        }
    }

    for (doc_span, body, consumed) in docs.iter_mut() {
        if *consumed || doc_span.start().get() < range.0 || doc_span.end().get() > range.1 {
            continue;
        }
        *consumed = true;
        let doc_start_line = source_map.physical_line(doc_span.start());
        let doc_end_line = source_map.physical_line(doc_span.end());

        let mut attached = false;
        for slot in items.iter_mut() {
            let node = arena.get(*slot)?.clone();
            if node.span.end().get() <= doc_span.start().get()
                && source_map.physical_line(node.span.end()) == doc_start_line
            {
                let attr =
                    make_docstring_attr(arena, AttrStyle::DeclAtAt, "ocaml.doc", body, *doc_span)?;
                let mut attrs = node.attrs;
                attrs.push(attr);
                *slot = arena.alloc_with_attrs(node.kind, node.span, attrs);
                attached = true;
                break;
            }
        }
        if attached {
            continue;
        }

        let mut insert_pos = items.len();
        for (pos, slot) in items.iter_mut().enumerate() {
            let node = arena.get(*slot)?.clone();
            if node.span.start().get() >= doc_span.end().get() {
                let item_start_line = source_map.physical_line(node.span.start());
                if item_start_line <= doc_end_line.saturating_add(1) {
                    let attr = make_docstring_attr(
                        arena,
                        AttrStyle::DeclAtAt,
                        "ocaml.doc",
                        body,
                        *doc_span,
                    )?;
                    let mut attrs = node.attrs;
                    attrs.push(attr);
                    *slot = arena.alloc_with_attrs(node.kind, node.span, attrs);
                    attached = true;
                } else {
                    insert_pos = pos;
                }
                break;
            }
        }
        if !attached {
            let attr = make_docstring_attr(
                arena,
                AttrStyle::FloatingAtAtAt,
                "ocaml.text",
                body,
                *doc_span,
            )?;
            let float_id = arena.alloc(StructItem::FloatingAttr(attr), *doc_span);
            items.insert(insert_pos, float_id);
        }
    }
    Ok(())
}

/// Attaches unconsumed `(** ... *)` docstrings within `range` onto signature `items` (recursing into nested `sig ... end` blocks first).
///
/// Recursively attaches docstrings inside nested `module` and `module type` `sig ... end` items.
///
/// # Arguments
/// * `arena` - Mutable [`AstArena`].
/// * `items` - Signature item list for the current scope.
/// * `docs` - Mutable `(span, body, consumed)` docstring table.
/// * `source_map` - [`SourceMap`] resolving physical line numbers.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn recurse_docstrings_in_nested_sig_items(
    arena: &mut AstArena,
    items: &mut [olang_types::compiler::SigItemId],
    docs: &mut [(SourceSpan, &str, bool)],
    source_map: &SourceMap,
) -> OlangResult<()> {
    for slot in items.iter_mut() {
        let node = arena.get(*slot)?.clone();
        if let SigItem::Module {
            name,
            params,
            sig_ty,
        } = node.kind
        {
            let mt_node = arena.get(sig_ty)?.clone();
            if let ModType::Sig(mut sub_items) = mt_node.kind {
                let sub_range = (mt_node.span.start().get(), mt_node.span.end().get());
                attach_docstrings_in_sig_items(arena, &mut sub_items, sub_range, docs, source_map)?;
                let new_mt =
                    arena.alloc_with_attrs(ModType::Sig(sub_items), mt_node.span, mt_node.attrs);
                *slot = arena.alloc_with_attrs(
                    SigItem::Module {
                        name,
                        params,
                        sig_ty: new_mt,
                    },
                    node.span,
                    node.attrs,
                );
            }
        } else if let SigItem::ModuleType {
            name,
            sig_ty: Some(st),
        } = node.kind
        {
            let mt_node = arena.get(st)?.clone();
            if let ModType::Sig(mut sub_items) = mt_node.kind {
                let sub_range = (mt_node.span.start().get(), mt_node.span.end().get());
                attach_docstrings_in_sig_items(arena, &mut sub_items, sub_range, docs, source_map)?;
                let new_mt =
                    arena.alloc_with_attrs(ModType::Sig(sub_items), mt_node.span, mt_node.attrs);
                *slot = arena.alloc_with_attrs(
                    SigItem::ModuleType {
                        name,
                        sig_ty: Some(new_mt),
                    },
                    node.span,
                    node.attrs,
                );
            }
        }
    }
    Ok(())
}

/// Attaches `(** ... *)` docstrings within byte range `range` to `SigItem`s inside `items`.
///
/// # Arguments
/// * `arena` - Mutable [`AstArena`].
/// * `items` - Signature item list for the current scope.
/// * `range` - Enclosing byte-offset range `(lo, hi)`.
/// * `docs` - Mutable `(span, body, consumed)` docstring table.
/// * `source_map` - [`SourceMap`] resolving physical line numbers.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn attach_docstrings_in_sig_items(
    arena: &mut AstArena,
    items: &mut Vec<olang_types::compiler::SigItemId>,
    range: (usize, usize),
    docs: &mut [(SourceSpan, &str, bool)],
    source_map: &SourceMap,
) -> OlangResult<()> {
    recurse_docstrings_in_nested_sig_items(arena, items, docs, source_map)?;

    for (doc_span, body, consumed) in docs.iter_mut() {
        if *consumed || doc_span.start().get() < range.0 || doc_span.end().get() > range.1 {
            continue;
        }
        *consumed = true;
        let doc_start_line = source_map.physical_line(doc_span.start());
        let doc_end_line = source_map.physical_line(doc_span.end());

        let mut attached = false;
        for slot in items.iter_mut() {
            let node = arena.get(*slot)?.clone();
            if node.span.end().get() <= doc_span.start().get()
                && source_map.physical_line(node.span.end()) == doc_start_line
            {
                let attr =
                    make_docstring_attr(arena, AttrStyle::DeclAtAt, "ocaml.doc", body, *doc_span)?;
                let mut attrs = node.attrs;
                attrs.push(attr);
                *slot = arena.alloc_with_attrs(node.kind, node.span, attrs);
                attached = true;
                break;
            }
        }
        if attached {
            continue;
        }

        let mut insert_pos = items.len();
        for (pos, slot) in items.iter_mut().enumerate() {
            let node = arena.get(*slot)?.clone();
            if node.span.start().get() >= doc_span.end().get() {
                let item_start_line = source_map.physical_line(node.span.start());
                if item_start_line <= doc_end_line.saturating_add(1) {
                    let attr = make_docstring_attr(
                        arena,
                        AttrStyle::DeclAtAt,
                        "ocaml.doc",
                        body,
                        *doc_span,
                    )?;
                    let mut attrs = node.attrs;
                    attrs.push(attr);
                    *slot = arena.alloc_with_attrs(node.kind, node.span, attrs);
                    attached = true;
                } else {
                    insert_pos = pos;
                }
                break;
            }
        }
        if !attached {
            let attr = make_docstring_attr(
                arena,
                AttrStyle::FloatingAtAtAt,
                "ocaml.text",
                body,
                *doc_span,
            )?;
            let float_id = arena.alloc(SigItem::FloatingAttr(attr), *doc_span);
            items.insert(insert_pos, float_id);
        }
    }
    Ok(())
}

/// Converts captured `(** ... *)` [`Comment`]s into `[@@ocaml.doc]` / `[@@@ocaml.text]` attributes on `unit`.
///
/// # Arguments
/// * `unit` - Mutable parsed [`ImplementationUnit`].
/// * `comments` - Captured lexical [`Comment`] slice.
/// * `source_map` - [`SourceMap`] resolving physical lines.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn attach_impl_docstrings(
    unit: &mut ImplementationUnit,
    comments: &[Comment],
    source_map: &SourceMap,
) -> OlangResult<()> {
    let mut docs: Vec<(SourceSpan, &str, bool)> = comments
        .iter()
        .filter_map(|c| extract_docstring_body(&c.text).map(|b| (c.span, b, false)))
        .collect();
    if docs.is_empty() {
        return Ok(());
    }
    attach_docstrings_in_struct_items(
        &mut unit.arena,
        &mut unit.items,
        (0, usize::MAX),
        &mut docs,
        source_map,
    )
}

/// Converts captured `(** ... *)` [`Comment`]s into `[@@ocaml.doc]` / `[@@@ocaml.text]` attributes on `unit`.
///
/// # Arguments
/// * `unit` - Mutable parsed [`InterfaceUnit`].
/// * `comments` - Captured lexical [`Comment`] slice.
/// * `source_map` - [`SourceMap`] resolving physical lines.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn attach_intf_docstrings(
    unit: &mut InterfaceUnit,
    comments: &[Comment],
    source_map: &SourceMap,
) -> OlangResult<()> {
    let mut docs: Vec<(SourceSpan, &str, bool)> = comments
        .iter()
        .filter_map(|c| extract_docstring_body(&c.text).map(|b| (c.span, b, false)))
        .collect();
    if docs.is_empty() {
        return Ok(());
    }
    attach_docstrings_in_sig_items(
        &mut unit.arena,
        &mut unit.items,
        (0, usize::MAX),
        &mut docs,
        source_map,
    )
}

/// Parses an OCaml 5.5.2 `.ml` implementation source buffer into an [`ImplementationUnit`] and [`SourceMap`].
///
/// Attaches `(** ... *)` ocamldoc comments as `[@@ocaml.doc "..."]` and `[@@@ocaml.text "..."]` AST attributes.
///
/// # Arguments
/// * `file` - Source `.ml` file path for diagnostics and `#line` resolution.
/// * `raw_source` - UTF-8 OCaml implementation text.
///
/// # Returns
/// Pair of [`ImplementationUnit`] and `#line`-aware [`SourceMap`].
///
/// # Errors
/// Returns [`OlangError::Preprocess`], [`OlangError::Lexical`], or [`OlangError::Syntax`] on malformed input.
pub fn parse_implementation_with_source_map(
    file: &Path,
    raw_source: &str,
) -> OlangResult<(ImplementationUnit, SourceMap)> {
    parse_implementation_for_standard(file, raw_source, OcamlStandard::V5_5)
}

/// Parses an OCaml `.ml` implementation source buffer enforcing lexical rules for `standard`.
///
/// # Arguments
/// * `file` - Source `.ml` file path for diagnostics and `#line` resolution.
/// * `raw_source` - UTF-8 OCaml implementation text.
/// * `standard` - Target [`OcamlStandard`] (`V5_0`..`V5_5`).
///
/// # Returns
/// Pair of [`ImplementationUnit`] and `#line`-aware [`SourceMap`].
///
/// # Errors
/// Returns [`OlangError`] on preprocessing, lexical, standard-era, or syntax errors.
pub fn parse_implementation_for_standard(
    file: &Path,
    raw_source: &str,
    standard: OcamlStandard,
) -> OlangResult<(ImplementationUnit, SourceMap)> {
    let (tokens, comments, source_map) = tokenize_with_comments(file, raw_source)?;
    validate_tokens_for_standard(&tokens, &source_map, standard)?;
    let (mut unit, resolved_sm) = parse_implementation_tokens(tokens, source_map)?;
    attach_impl_docstrings(&mut unit, &comments, &resolved_sm)?;
    Ok((unit, resolved_sm))
}

/// Parses an OCaml 5.5.2 `.ml` implementation source buffer into an [`ImplementationUnit`].
///
/// # Arguments
/// * `file` - Source `.ml` file path for diagnostics and `#line` resolution.
/// * `raw_source` - UTF-8 OCaml implementation text.
///
/// # Returns
/// Populated [`ImplementationUnit`] containing the [`AstArena`] and top-level [`olang_types::compiler::StructItemId`]s.
///
/// # Errors
/// Returns [`OlangError::Preprocess`], [`OlangError::Lexical`], or [`OlangError::Syntax`] on malformed input.
pub fn parse_implementation(file: &Path, raw_source: &str) -> OlangResult<ImplementationUnit> {
    parse_implementation_with_source_map(file, raw_source).map(|(unit, _)| unit)
}

/// Parses a pre-tokenized `.mli` token stream into an [`InterfaceUnit`] and [`SourceMap`].
///
/// # Arguments
/// * `tokens` - Lexical token stream ending with [`TokenKind::Eof`].
/// * `source_map` - [`SourceMap`] resolving byte offsets to logical coordinates.
///
/// # Returns
/// Pair of [`InterfaceUnit`] and [`SourceMap`].
///
/// # Errors
/// Returns [`OlangError::Syntax`] on malformed signature items.
pub(crate) fn parse_interface_tokens(
    tokens: Vec<Token>,
    source_map: SourceMap,
) -> OlangResult<(InterfaceUnit, SourceMap)> {
    let mut parser = Parser::new(tokens, source_map);
    let items = parser.parse_sig_items_until(false)?;
    Ok((
        InterfaceUnit {
            arena: parser.arena,
            items,
        },
        parser.source_map,
    ))
}

/// Parses an OCaml 5.5.2 `.mli` interface source buffer into an [`InterfaceUnit`] and [`SourceMap`].
///
/// Attaches `(** ... *)` ocamldoc comments as `[@@ocaml.doc "..."]` and `[@@@ocaml.text "..."]` AST attributes.
///
/// # Arguments
/// * `file` - Source `.mli` file path for diagnostics and `#line` resolution.
/// * `raw_source` - UTF-8 OCaml module signature text.
///
/// # Returns
/// Pair of [`InterfaceUnit`] and `#line`-aware [`SourceMap`].
///
/// # Errors
/// Returns [`OlangError::Preprocess`], [`OlangError::Lexical`], or [`OlangError::Syntax`] on malformed input.
pub fn parse_interface_with_source_map(
    file: &Path,
    raw_source: &str,
) -> OlangResult<(InterfaceUnit, SourceMap)> {
    parse_interface_for_standard(file, raw_source, OcamlStandard::V5_5)
}

/// Parses an OCaml `.mli` interface source buffer enforcing lexical rules for `standard`.
///
/// # Arguments
/// * `file` - Source `.mli` file path for diagnostics and `#line` resolution.
/// * `raw_source` - UTF-8 OCaml module signature text.
/// * `standard` - Target [`OcamlStandard`] (`V5_0`..`V5_5`).
///
/// # Returns
/// Pair of [`InterfaceUnit`] and `#line`-aware [`SourceMap`].
///
/// # Errors
/// Returns [`OlangError`] on preprocessing, lexical, standard-era, or syntax errors.
pub fn parse_interface_for_standard(
    file: &Path,
    raw_source: &str,
    standard: OcamlStandard,
) -> OlangResult<(InterfaceUnit, SourceMap)> {
    let (tokens, comments, source_map) = tokenize_with_comments(file, raw_source)?;
    validate_tokens_for_standard(&tokens, &source_map, standard)?;
    let (mut unit, resolved_sm) = parse_interface_tokens(tokens, source_map)?;
    attach_intf_docstrings(&mut unit, &comments, &resolved_sm)?;
    Ok((unit, resolved_sm))
}

/// Parses an OCaml 5.5.2 `.mli` interface source buffer into an [`InterfaceUnit`].
///
/// # Arguments
/// * `file` - Source `.mli` file path for diagnostics and `#line` resolution.
/// * `raw_source` - UTF-8 OCaml module signature text.
///
/// # Returns
/// Populated [`InterfaceUnit`] containing the [`AstArena`] and top-level [`olang_types::compiler::SigItemId`]s.
///
/// # Errors
/// Returns [`OlangError::Preprocess`], [`OlangError::Lexical`], or [`OlangError::Syntax`] on malformed input.
pub fn parse_interface(file: &Path, raw_source: &str) -> OlangResult<InterfaceUnit> {
    parse_interface_with_source_map(file, raw_source).map(|(unit, _)| unit)
}
