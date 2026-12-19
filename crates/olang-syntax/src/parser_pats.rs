// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Surface pattern (`Pattern`), formal function parameter (`FuncParam`), and binding constraint parser methods.

use olang_error::OlangResult;
use olang_types::compiler::{LabelIdent, LowerIdent, PatId};

use crate::{
    ast::{
        ArrayKind, AttrPayload, ClosedFlag, Constant, ConstructorHead, FuncParam,
        LetTypeConstraint, ParamLabel, Pattern, RecordPatField, ValueName,
    },
    lexer::{Keyword, TokenKind},
    parser::Parser,
};

impl Parser {
    /// Parses a match-arm pattern supporting `exception p` and OCaml 5.3 `effect eff_pat, cont_pat` at top level.
    ///
    /// # Returns
    /// Arena-allocated [`PatId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed arm patterns.
    pub(crate) fn parse_match_arm_pattern(&mut self) -> OlangResult<PatId> {
        let start = self.span();
        if self.eat_kw(Keyword::Effect) {
            let eff_pat = self.parse_pat_cons()?;
            let _ = self.expect_if(
                |k| matches!(k, TokenKind::Comma),
                "',' after effect pattern",
            )?;
            let cont_pat = self.parse_pat_cons()?;
            let span = self.join_span(start);
            return Ok(self
                .arena
                .alloc(Pattern::Effect { eff_pat, cont_pat }, span));
        }
        if self.eat_kw(Keyword::Exception) {
            let inner = self.parse_pattern()?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(Pattern::Exception(inner), span));
        }
        self.parse_pattern()
    }

    /// Parses a general OCaml 5.5.2 [`Pattern`] (`as` lowest, then `|`, then `,` tuples, then `::`, then ctor app).
    ///
    /// Note: in OCaml, `Some _ | None as v` parses as `(Some _ | None) as v` (`as` binds looser than `|`).
    ///
    /// # Returns
    /// Arena-allocated [`PatId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed patterns.
    pub(crate) fn parse_pattern(&mut self) -> OlangResult<PatId> {
        let start = self.span();
        let mut pat = self.parse_pat_or()?;
        while self.eat_kw(Keyword::As) {
            let alias = self.expect_lower()?;
            let span = self.join_span(start);
            pat = self.arena.alloc(Pattern::Alias { pat, alias }, span);
        }
        Ok(pat)
    }

    /// Parses left-associative disjunctive or-patterns (`p1 | p2`).
    ///
    /// # Returns
    /// Arena-allocated [`PatId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed disjuncts.
    fn parse_pat_or(&mut self) -> OlangResult<PatId> {
        let start = self.span();
        let mut left = self.parse_pat_tuple()?;
        while self.eat_if(|k| matches!(k, TokenKind::Pipe)) {
            let right = self.parse_pat_tuple()?;
            let span = self.join_span(start);
            left = self.arena.alloc(Pattern::Or { left, right }, span);
        }
        Ok(left)
    }

    /// Parses unlabeled and OCaml 5.4 labeled/open tuple patterns (`p1, p2`, `~x:p1, ~y, ..`).
    ///
    /// # Returns
    /// Arena-allocated [`PatId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed tuple slots.
    fn parse_pat_tuple(&mut self) -> OlangResult<PatId> {
        let start = self.span();
        let first = self.parse_pat_tuple_slot()?;
        if !matches!(self.peek(), TokenKind::Comma) && first.0.is_none() {
            return Ok(first.1);
        }

        let mut items = vec![first];
        let mut closed = ClosedFlag::Closed;
        while self.eat_if(|k| matches!(k, TokenKind::Comma)) {
            if self.eat_if(|k| matches!(k, TokenKind::DotDot)) {
                closed = ClosedFlag::Open;
                break;
            }
            items.push(self.parse_pat_tuple_slot()?);
        }
        let span = self.join_span(start);
        Ok(self.arena.alloc(Pattern::Tuple { items, closed }, span))
    }

    /// Parses one `[~lbl:] pat` or `~lbl` punned slot inside a tuple pattern.
    ///
    /// # Returns
    /// `(Option<LabelIdent>, PatId)` pair.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed slot patterns.
    fn parse_pat_tuple_slot(&mut self) -> OlangResult<(Option<LabelIdent>, PatId)> {
        if let TokenKind::TildeLabel(lbl) = self.peek().clone() {
            let _ = self.bump();
            let sub = self.parse_pat_cons()?;
            Ok((Some(lbl), sub))
        } else if let TokenKind::TildePun(lbl) = self.peek().clone() {
            let span = self.bump().span;
            let ident = LowerIdent::from(lbl.clone());
            let sub = self
                .arena
                .alloc(Pattern::Var(ValueName::Ident(ident)), span);
            Ok((Some(lbl), sub))
        } else {
            Ok((None, self.parse_pat_cons()?))
        }
    }

    /// Parses right-associative list cons patterns (`h :: t`).
    ///
    /// # Returns
    /// Arena-allocated [`PatId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed cons operands.
    pub(crate) fn parse_pat_cons(&mut self) -> OlangResult<PatId> {
        let start = self.span();
        let mut head = self.parse_pat_app()?;
        if matches!(self.peek(), TokenKind::LBracketAt) {
            let attrs = self.parse_item_at_attrs()?;
            let span = self.join_span(start);
            head = self
                .arena
                .alloc(Pattern::Attributed { pat: head, attrs }, span);
        }
        if self.eat_if(|k| matches!(k, TokenKind::ColonColon)) {
            let tail = self.parse_pat_cons()?;
            let span = self.join_span(start);
            Ok(self.arena.alloc(
                Pattern::Construct {
                    ctor: ConstructorHead::Cons(head, tail),
                    type_vars: Vec::new(),
                    arg: None,
                },
                span,
            ))
        } else {
            Ok(head)
        }
    }

    /// Parses constructor application (`Some p`, `Pack (type a) (t, v)`), `` `Tag p ``, and `lazy [%ext] p` patterns.
    ///
    /// # Returns
    /// Arena-allocated [`PatId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed constructor patterns.
    fn parse_pat_app(&mut self) -> OlangResult<PatId> {
        let start = self.span();
        if self.eat_kw(Keyword::Lazy) {
            let ext = self.try_parse_percent_ext()?;
            let sub = self.parse_simple_pattern()?;
            let span = self.join_span(start);
            let lazy_pat = self.arena.alloc(Pattern::Lazy(sub), span);
            if let Some(name) = ext {
                return Ok(self.arena.alloc(
                    Pattern::Extension {
                        name,
                        payload: AttrPayload::Pattern {
                            pat: lazy_pat,
                            guard: None,
                        },
                    },
                    span,
                ));
            }
            return Ok(lazy_pat);
        }

        if let TokenKind::BacktickTag(tag) = self.peek().clone() {
            let _ = self.bump();
            let arg = if self.is_simple_pattern_start() {
                Some(self.parse_simple_pattern()?)
            } else {
                None
            };
            let span = self.join_span(start);
            return Ok(self.arena.alloc(Pattern::PolyVariant { tag, arg }, span));
        }

        if matches!(self.peek(), TokenKind::Upper(_)) && !self.is_local_open_pat_start() {
            let path = self.parse_qual_upper()?;
            let type_vars = if matches!(self.peek(), TokenKind::LParen)
                && matches!(self.peek_at(1), TokenKind::Keyword(Keyword::Type))
            {
                self.parse_paren_newtypes()?
            } else {
                Vec::new()
            };
            let arg = if self.is_simple_pattern_start() {
                Some(self.parse_simple_pattern()?)
            } else {
                None
            };
            let span = self.join_span(start);
            return Ok(self.arena.alloc(
                Pattern::Construct {
                    ctor: ConstructorHead::Named(path),
                    type_vars,
                    arg,
                },
                span,
            ));
        }

        self.parse_simple_pattern()
    }

    /// Checks whether `Upper` begins a local module-open pattern (`M.(p)`, `M.[p]`, `M.[|p|]`, `M.{x}`) rather than a constructor.
    ///
    /// # Returns
    /// `true` if a module path is followed by `.(`, `.[`, `.[|`, or `.{`.
    fn is_local_open_pat_start(&self) -> bool {
        let mut idx: usize = 0;
        while matches!(self.peek_at(idx), TokenKind::Upper(_))
            && matches!(self.peek_at(idx.saturating_add(1)), TokenKind::Dot)
        {
            if matches!(
                self.peek_at(idx.saturating_add(2)),
                TokenKind::LParen | TokenKind::LBracket | TokenKind::LArray | TokenKind::LBrace
            ) {
                return true;
            }
            idx = idx.saturating_add(2);
        }
        false
    }

    /// Reports whether the current token can begin a `simple_pattern` (for constructor payload lookahead).
    ///
    /// # Returns
    /// `true` if `self.peek()` starts an atomic pattern.
    pub(crate) fn is_simple_pattern_start(&self) -> bool {
        match self.peek() {
            TokenKind::Underscore
            | TokenKind::Lower(_)
            | TokenKind::Upper(_)
            | TokenKind::BacktickTag(_)
            | TokenKind::IntLit(_, _)
            | TokenKind::FloatLit(_)
            | TokenKind::CharLit(_)
            | TokenKind::StringLit(_)
            | TokenKind::RawStringLit(_, _)
            | TokenKind::LParen
            | TokenKind::LBracket
            | TokenKind::LArray
            | TokenKind::LBrace
            | TokenKind::LBracketPercent
            | TokenKind::Hash
            | TokenKind::Keyword(Keyword::True | Keyword::False) => true,
            TokenKind::InfixOp(op) if op.as_str() == "-" || op.as_str() == "+" => matches!(
                self.peek_at(1),
                TokenKind::IntLit(_, _) | TokenKind::FloatLit(_)
            ),
            TokenKind::Keyword(_)
            | TokenKind::TildeLabel(_)
            | TokenKind::TildePun(_)
            | TokenKind::OptLabel(_)
            | TokenKind::OptPun(_)
            | TokenKind::TypeVar(_)
            | TokenKind::LetOp(_)
            | TokenKind::PrefixOp(_)
            | TokenKind::InfixOp(_)
            | TokenKind::RParen
            | TokenKind::RBracket
            | TokenKind::RArray
            | TokenKind::RBrace
            | TokenKind::LObjCopy
            | TokenKind::RObjCopy
            | TokenKind::LBracketGt
            | TokenKind::LBracketLt
            | TokenKind::LBracketAt
            | TokenKind::LBracketAtAt
            | TokenKind::LBracketAtAtAt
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
            | TokenKind::Question
            | TokenKind::Tilde
            | TokenKind::Quote
            | TokenKind::Eof => false,
        }
    }

    /// Parses an atomic `simple_pattern` (`_`, `x`, literals, `'a'..'z'`, `(p [: ty])`, `[...]`, `[|...|]`, `{...}`, `#t`, `(module M)`).
    ///
    /// # Returns
    /// Arena-allocated [`PatId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on invalid atomic patterns.
    pub(crate) fn parse_simple_pattern(&mut self) -> OlangResult<PatId> {
        let start = self.span();
        let mut pat = self.parse_simple_pattern_base(start)?;
        if matches!(self.peek(), TokenKind::LBracketAt) {
            let attrs = self.parse_item_at_attrs()?;
            let span = self.join_span(start);
            pat = self.arena.alloc(Pattern::Attributed { pat, attrs }, span);
        }
        Ok(pat)
    }

    /// Parses an unattributed atomic `simple_pattern` (`_`, `x`, literals, `'a'..'z'`, `(p [: ty])`, `[...]`, `[|...|]`, `{...}`, `#t`, `[%ext ...]`).
    ///
    /// # Arguments
    /// * `start` - Opening token [`olang_types::span::SourceSpan`].
    ///
    /// # Returns
    /// Arena-allocated [`PatId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on invalid atomic patterns.
    fn parse_simple_pattern_base(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<PatId> {
        if self.eat_if(|k| matches!(k, TokenKind::Underscore)) {
            return Ok(self.arena.alloc(Pattern::Any, start));
        }
        if matches!(self.peek(), TokenKind::LBracketPercent) {
            let _ = self.bump();
            let name = self.parse_attr_name()?;
            let payload = self.parse_attr_payload_and_close()?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(Pattern::Extension { name, payload }, span));
        }
        if let Some(op_val) = self.try_eat_paren_operator() {
            let span = self.join_span(start);
            return Ok(self.arena.alloc(Pattern::Var(op_val), span));
        }
        if let TokenKind::Lower(id) = self.peek().clone() {
            let _ = self.bump();
            return Ok(self.arena.alloc(Pattern::Var(ValueName::Ident(id)), start));
        }
        if self.eat_if(|k| matches!(k, TokenKind::Hash)) {
            let path = self.parse_qual_lower(false)?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(Pattern::TypeDispatch(path), span));
        }
        if let TokenKind::BacktickTag(tag) = self.peek().clone() {
            let _ = self.bump();
            return Ok(self
                .arena
                .alloc(Pattern::PolyVariant { tag, arg: None }, start));
        }
        if matches!(self.peek(), TokenKind::Upper(_)) {
            return self.parse_upper_simple_pattern(start);
        }
        if let Some((lo, c_span)) = self.try_eat_signed_pat_constant()? {
            if self.eat_if(|k| matches!(k, TokenKind::DotDot)) {
                let Some((hi, _)) = self.try_eat_signed_pat_constant()? else {
                    return Err(self.syntax_err("upper bound constant after '..' in range pattern"));
                };
                let span = self.join_span(start);
                return Ok(self.arena.alloc(Pattern::Interval { lo, hi }, span));
            }
            return Ok(self.arena.alloc(Pattern::Constant(lo), c_span));
        }
        if matches!(self.peek(), TokenKind::LParen) {
            self.parse_paren_pattern(start)
        } else if matches!(self.peek(), TokenKind::LBracket) {
            self.parse_list_pattern(start)
        } else if matches!(self.peek(), TokenKind::LArray) {
            self.parse_array_pattern(start)
        } else if matches!(self.peek(), TokenKind::LBrace) {
            self.parse_record_pattern(start)
        } else {
            Err(self.syntax_err("pattern"))
        }
    }

    /// Parses an uppercase-led `simple_pattern`: either `M.(p)` / `M.[p]` / `M.[|p|]` / `M.{x}` local open or nullary `Ctor`.
    ///
    /// # Arguments
    /// * `start` - Span of leading uppercase identifier.
    ///
    /// # Returns
    /// Arena-allocated [`PatId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed local-open or constructor patterns.
    fn parse_upper_simple_pattern(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<PatId> {
        if self.is_local_open_pat_start() {
            let mp = self.parse_mod_path(false)?;
            let _ = self.bump();
            let sub_start = self.span();
            let inner = if matches!(self.peek(), TokenKind::LParen) {
                self.parse_paren_pattern(sub_start)?
            } else if matches!(self.peek(), TokenKind::LBracket) {
                self.parse_list_pattern(sub_start)?
            } else if matches!(self.peek(), TokenKind::LArray) {
                self.parse_array_pattern(sub_start)?
            } else {
                self.parse_record_pattern(sub_start)?
            };
            let span = self.join_span(start);
            return Ok(self.arena.alloc(
                Pattern::Open {
                    module_path: mp,
                    pat: inner,
                },
                span,
            ));
        }
        let path = self.parse_qual_upper()?;
        let span = self.join_span(start);
        Ok(self.arena.alloc(
            Pattern::Construct {
                ctor: ConstructorHead::Named(path),
                type_vars: Vec::new(),
                arg: None,
            },
            span,
        ))
    }

    /// Parses a literal or signed numeric constant in pattern position (`-7`, `+3`, `'a'`, `"s"`, `true`).
    ///
    /// # Returns
    /// `Ok(Some((Constant, SourceSpan)))` if present, or `Ok(None)`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] if a leading sign is not followed by a number.
    fn try_eat_signed_pat_constant(
        &mut self,
    ) -> OlangResult<Option<(Constant, olang_types::span::SourceSpan)>> {
        let start = self.span();
        if let TokenKind::InfixOp(op) = self.peek().clone()
            && (op.as_str() == "-" || op.as_str() == "+")
        {
            let is_neg = op.as_str() == "-";
            let _ = self.bump();
            match self.peek().clone() {
                TokenKind::IntLit(raw, suf) => {
                    let _ = self.bump();
                    let signed = if is_neg { format!("-{raw}") } else { raw };
                    return Ok(Some((Constant::Int(signed, suf), self.join_span(start))));
                }
                TokenKind::FloatLit(raw) => {
                    let _ = self.bump();
                    let signed = if is_neg { format!("-{raw}") } else { raw };
                    return Ok(Some((Constant::Float(signed), self.join_span(start))));
                }
                TokenKind::Keyword(_)
                | TokenKind::Lower(_)
                | TokenKind::Upper(_)
                | TokenKind::Underscore
                | TokenKind::TildeLabel(_)
                | TokenKind::TildePun(_)
                | TokenKind::OptLabel(_)
                | TokenKind::OptPun(_)
                | TokenKind::BacktickTag(_)
                | TokenKind::TypeVar(_)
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
                | TokenKind::Eof => {
                    return Err(self.syntax_err("numeric literal after sign in pattern"));
                }
            }
        }
        Ok(self.try_eat_atomic_constant())
    }

    /// Parses `()`, `(module M [: S])`, `(p : ty)` (including 5.5 `(f : 'a. 'a -> 'a)`), or `(p)`.
    ///
    /// # Arguments
    /// * `start` - Span of `(`.
    ///
    /// # Returns
    /// Arena-allocated [`PatId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed parenthesized patterns.
    fn parse_paren_pattern(&mut self, start: olang_types::span::SourceSpan) -> OlangResult<PatId> {
        let _ = self.bump();
        if self.eat_if(|k| matches!(k, TokenKind::RParen)) {
            let span = self.join_span(start);
            return Ok(self.arena.alloc(Pattern::Constant(Constant::Unit), span));
        }
        if self.eat_kw(Keyword::Module) {
            let name = if self.eat_if(|k| matches!(k, TokenKind::Underscore)) {
                None
            } else {
                Some(self.expect_upper()?)
            };
            let sig_ty = if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
                Some(self.parse_package_type()?)
            } else {
                None
            };
            let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
            let span = self.join_span(start);
            return Ok(self
                .arena
                .alloc(Pattern::UnpackModule { name, sig_ty }, span));
        }

        let inner = self.parse_pattern()?;
        let out = if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
            let ty = self.parse_poly_or_type_expr()?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
            let span = self.join_span(start);
            self.arena
                .alloc(Pattern::Constraint { pat: inner, ty }, span)
        } else {
            let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
            inner
        };
        Ok(out)
    }

    /// Parses `[p1; p2; ...]` into right-nested `::` and `[]` constructor patterns.
    ///
    /// # Arguments
    /// * `start` - Span of `[`.
    ///
    /// # Returns
    /// Arena-allocated [`PatId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on missing `]`.
    fn parse_list_pattern(&mut self, start: olang_types::span::SourceSpan) -> OlangResult<PatId> {
        let _ = self.bump();
        if self.eat_if(|k| matches!(k, TokenKind::ColonColon)) {
            let _ = self.expect_if(|k| matches!(k, TokenKind::RBracket), "']'")?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(
                Pattern::Array {
                    kind: ArrayKind::ImmutableIarray,
                    elems: Vec::new(),
                },
                span,
            ));
        }
        if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
            let mut elems = Vec::new();
            while !matches!(self.peek(), TokenKind::RBracket | TokenKind::Colon) {
                elems.push(self.parse_pattern()?);
                if !self.eat_if(|k| matches!(k, TokenKind::Semi)) {
                    break;
                }
            }
            let _ = self.expect_if(|k| matches!(k, TokenKind::Colon), "':' before ']'")?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::RBracket), "']'")?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(
                Pattern::Array {
                    kind: ArrayKind::ImmutableIarray,
                    elems,
                },
                span,
            ));
        }
        let mut elems = Vec::new();
        while !matches!(self.peek(), TokenKind::RBracket) {
            elems.push(self.parse_pattern()?);
            if !self.eat_if(|k| matches!(k, TokenKind::Semi)) {
                break;
            }
        }
        let end_tok = self.expect_if(|k| matches!(k, TokenKind::RBracket), "']'")?;
        let mut acc = self.arena.alloc(
            Pattern::Construct {
                ctor: ConstructorHead::Nil,
                type_vars: Vec::new(),
                arg: None,
            },
            end_tok.span,
        );
        let span = self.join_span(start);
        for item in elems.into_iter().rev() {
            acc = self.arena.alloc(
                Pattern::Construct {
                    ctor: ConstructorHead::Cons(item, acc),
                    type_vars: Vec::new(),
                    arg: None,
                },
                span,
            );
        }
        Ok(acc)
    }

    /// Parses `[| p1; p2 |]` or OCaml 5.4 `[|: p1; p2 :|]` array patterns.
    ///
    /// # Arguments
    /// * `start` - Span of `[|`.
    ///
    /// # Returns
    /// Arena-allocated [`PatId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed array pattern delimiters.
    fn parse_array_pattern(&mut self, start: olang_types::span::SourceSpan) -> OlangResult<PatId> {
        let _ = self.bump();
        if self.eat_if(|k| matches!(k, TokenKind::ColonColon)) {
            let _ = self.expect_if(|k| matches!(k, TokenKind::RArray), "'|]'")?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(
                Pattern::Array {
                    kind: ArrayKind::ImmutableIarray,
                    elems: Vec::new(),
                },
                span,
            ));
        }
        let is_iarray = self.eat_if(|k| matches!(k, TokenKind::Colon));
        let kind = if is_iarray {
            ArrayKind::ImmutableIarray
        } else {
            ArrayKind::MutableOrInferred
        };
        let mut elems = Vec::new();
        while !matches!(self.peek(), TokenKind::RArray | TokenKind::Colon) {
            elems.push(self.parse_pattern()?);
            if !self.eat_if(|k| matches!(k, TokenKind::Semi)) {
                break;
            }
        }
        if is_iarray {
            let _ = self.expect_if(|k| matches!(k, TokenKind::Colon), "':' before '|]'")?;
        }
        let _ = self.expect_if(|k| matches!(k, TokenKind::RArray), "'|]'")?;
        let span = self.join_span(start);
        Ok(self.arena.alloc(Pattern::Array { kind, elems }, span))
    }

    /// Parses `{ f1 = p1; f2; _ }` record patterns.
    ///
    /// # Arguments
    /// * `start` - Span of `{`.
    ///
    /// # Returns
    /// Arena-allocated [`PatId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on empty or malformed record patterns.
    fn parse_record_pattern(&mut self, start: olang_types::span::SourceSpan) -> OlangResult<PatId> {
        let _ = self.bump();
        let mut fields = Vec::new();
        let mut closed = ClosedFlag::Closed;
        while !matches!(self.peek(), TokenKind::RBrace) {
            if self.eat_if(|k| matches!(k, TokenKind::Underscore)) {
                closed = ClosedFlag::Open;
                let _ = self.eat_if(|k| matches!(k, TokenKind::Semi));
                break;
            }
            let field = self.parse_qual_lower(false)?;
            let mut pat = if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
                let ty = self.parse_poly_or_type_expr()?;
                let p_var = if self.eat_if(|k| matches!(k, TokenKind::Equal)) {
                    self.parse_pattern()?
                } else {
                    self.arena.alloc(
                        Pattern::Var(ValueName::Ident(field.name.clone())),
                        self.prev_span(),
                    )
                };
                Some(self.arena.alloc(
                    Pattern::Constraint { pat: p_var, ty },
                    self.join_span(start),
                ))
            } else if self.eat_if(|k| matches!(k, TokenKind::Equal)) {
                Some(self.parse_pattern()?)
            } else {
                None
            };
            if pat.is_none() && self.eat_kw(Keyword::As) {
                let alias = self.expect_lower()?;
                let base_var = self.arena.alloc(
                    Pattern::Var(ValueName::Ident(field.name.clone())),
                    self.prev_span(),
                );
                pat = Some(self.arena.alloc(
                    Pattern::Alias {
                        pat: base_var,
                        alias,
                    },
                    self.join_span(start),
                ));
            }
            fields.push(RecordPatField { field, pat });
            if !self.eat_if(|k| matches!(k, TokenKind::Semi)) {
                break;
            }
        }
        let _ = self.expect_if(|k| matches!(k, TokenKind::RBrace), "'}'")?;
        if fields.is_empty() && closed == ClosedFlag::Closed {
            return Err(self.syntax_err("non-empty record pattern"));
        }
        let span = self.join_span(start);
        Ok(self.arena.alloc(Pattern::Record { fields, closed }, span))
    }

    /// Parses `(type a b ...)` locally abstract type binders.
    ///
    /// # Returns
    /// Non-empty vector of [`LowerIdent`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] if empty or missing `)`.
    pub(crate) fn parse_paren_newtypes(&mut self) -> OlangResult<Vec<LowerIdent>> {
        let _ = self.expect_if(|k| matches!(k, TokenKind::LParen), "'('")?;
        let _ = self.expect_kw(Keyword::Type)?;
        let mut names = vec![self.expect_lower()?];
        while let TokenKind::Lower(id) = self.peek().clone() {
            let _ = self.bump();
            names.push(id);
        }
        let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
        Ok(names)
    }

    /// Reports whether the current token can begin a formal [`FuncParam`] in `fun` or `let f ...`.
    ///
    /// # Returns
    /// `true` if `self.peek()` starts a value, labeled, optional, `(type a)`, or `(module M : S)` parameter.
    pub(crate) fn is_func_param_start(&self) -> bool {
        if matches!(
            self.peek(),
            TokenKind::TildeLabel(_)
                | TokenKind::TildePun(_)
                | TokenKind::OptLabel(_)
                | TokenKind::OptPun(_)
        ) {
            true
        } else if matches!(self.peek(), TokenKind::Tilde | TokenKind::Question) {
            matches!(self.peek_at(1), TokenKind::LParen)
        } else {
            self.is_simple_pattern_start()
        }
    }

    /// Parses one formal [`FuncParam`] (`(type a)`, 5.5 `(module M : S)`, `~lbl`, `?(opt = d)`, `(f : 'a. 'a -> 'a)`, or `simple_pat`).
    ///
    /// # Returns
    /// Parsed [`FuncParam`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed parameter syntax.
    pub(crate) fn parse_func_param(&mut self) -> OlangResult<FuncParam> {
        if matches!(self.peek(), TokenKind::LParen)
            && matches!(self.peek_at(1), TokenKind::Keyword(Keyword::Type))
        {
            return Ok(FuncParam::NewType(self.parse_paren_newtypes()?));
        }

        if matches!(self.peek(), TokenKind::LParen)
            && matches!(self.peek_at(1), TokenKind::Keyword(Keyword::Module))
            && matches!(self.peek_at(2), TokenKind::Upper(_) | TokenKind::Underscore)
            && matches!(self.peek_at(3), TokenKind::Colon)
        {
            let _ = self.bump();
            let _ = self.bump();
            let name = if self.eat_if(|k| matches!(k, TokenKind::Underscore)) {
                None
            } else {
                Some(self.expect_upper()?)
            };
            let _ = self.bump();
            let sig_ty = self.parse_mod_type()?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
            return Ok(FuncParam::Module { name, sig_ty });
        }

        if let TokenKind::TildePun(lbl) = self.peek().clone() {
            let span = self.bump().span;
            let pat = self.alloc_label_var_pat(&lbl, span);
            return Ok(FuncParam::Val {
                label: ParamLabel::Labeled(lbl),
                default: None,
                pat,
            });
        }

        if let TokenKind::TildeLabel(lbl) = self.peek().clone() {
            let _ = self.bump();
            let pat = self.parse_simple_pattern()?;
            return Ok(FuncParam::Val {
                label: ParamLabel::Labeled(lbl),
                default: None,
                pat,
            });
        }

        if matches!(self.peek(), TokenKind::Tilde) && matches!(self.peek_at(1), TokenKind::LParen) {
            return self.parse_tilde_paren_param();
        }

        if matches!(
            self.peek(),
            TokenKind::OptPun(_) | TokenKind::OptLabel(_) | TokenKind::Question
        ) {
            return self.parse_optional_func_param();
        }

        let pat = self.parse_simple_pattern()?;
        Ok(FuncParam::Val {
            label: ParamLabel::Nolabel,
            default: None,
            pat,
        })
    }

    /// Parses `~(lbl [: ty])` labeled parameter syntax.
    ///
    /// # Returns
    /// Parsed [`FuncParam`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed `~(...)` parameters.
    fn parse_tilde_paren_param(&mut self) -> OlangResult<FuncParam> {
        let start = self.bump().span;
        let _ = self.bump();
        let id = self.expect_lower()?;
        let lbl = LabelIdent::from(id.clone());
        let var_pat = self.arena.alloc(Pattern::Var(ValueName::Ident(id)), start);
        let pat = if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
            let ty = self.parse_poly_or_type_expr()?;
            self.arena.alloc(
                Pattern::Constraint { pat: var_pat, ty },
                self.join_span(start),
            )
        } else {
            var_pat
        };
        let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
        Ok(FuncParam::Val {
            label: ParamLabel::Labeled(lbl),
            default: None,
            pat,
        })
    }

    /// Parses `?opt`, `?(opt [: ty] [= default])`, or `?opt:(pat [= default])` optional parameters.
    ///
    /// # Returns
    /// Parsed [`FuncParam`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed optional parameters.
    fn parse_optional_func_param(&mut self) -> OlangResult<FuncParam> {
        if let TokenKind::OptPun(lbl) = self.peek().clone() {
            let span = self.bump().span;
            let pat = self.alloc_label_var_pat(&lbl, span);
            return Ok(FuncParam::Val {
                label: ParamLabel::Optional(lbl),
                default: None,
                pat,
            });
        }

        if let TokenKind::OptLabel(lbl) = self.peek().clone() {
            let _ = self.bump();
            if matches!(self.peek(), TokenKind::LParen) {
                let p_start = self.bump().span;
                let inner_pat = self.parse_pattern()?;
                let constrained_pat = if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
                    let ty = self.parse_poly_or_type_expr()?;
                    self.arena.alloc(
                        Pattern::Constraint { pat: inner_pat, ty },
                        self.join_span(p_start),
                    )
                } else {
                    inner_pat
                };
                let default = if self.eat_if(|k| matches!(k, TokenKind::Equal)) {
                    Some(self.parse_expr()?)
                } else {
                    None
                };
                let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
                return Ok(FuncParam::Val {
                    label: ParamLabel::Optional(lbl),
                    default,
                    pat: constrained_pat,
                });
            }
            let pat = self.parse_simple_pattern()?;
            return Ok(FuncParam::Val {
                label: ParamLabel::Optional(lbl),
                default: None,
                pat,
            });
        }

        let start = self.bump().span;
        let _ = self.bump();
        let id = self.expect_lower()?;
        let lbl = LabelIdent::from(id.clone());
        let var_pat = self.arena.alloc(Pattern::Var(ValueName::Ident(id)), start);
        let pat = if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
            let ty = self.parse_poly_or_type_expr()?;
            self.arena.alloc(
                Pattern::Constraint { pat: var_pat, ty },
                self.join_span(start),
            )
        } else {
            var_pat
        };
        let default = if self.eat_if(|k| matches!(k, TokenKind::Equal)) {
            Some(self.parse_expr()?)
        } else {
            None
        };
        let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
        Ok(FuncParam::Val {
            label: ParamLabel::Optional(lbl),
            default,
            pat,
        })
    }

    /// Allocates a [`Pattern::Var`] from a validated [`LabelIdent`].
    ///
    /// # Arguments
    /// * `lbl` - Punned parameter label.
    /// * `span` - Token span.
    ///
    /// # Returns
    /// Allocated [`PatId`].
    fn alloc_label_var_pat(
        &mut self,
        lbl: &LabelIdent,
        span: olang_types::span::SourceSpan,
    ) -> PatId {
        let id = LowerIdent::from(lbl.clone());
        self.arena.alloc(Pattern::Var(ValueName::Ident(id)), span)
    }

    /// Parses an optional `: ...` or `:> ...` [`LetTypeConstraint`] on a `let` or `method` binding.
    ///
    /// # Returns
    /// `Ok(Some(LetTypeConstraint))` if `:` or `:>` is present, or `Ok(None)`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed constraint types.
    pub(crate) fn try_parse_let_constraint(&mut self) -> OlangResult<Option<LetTypeConstraint>> {
        if self.eat_if(|k| matches!(k, TokenKind::Coerce)) {
            let target = self.parse_type_expr()?;
            return Ok(Some(LetTypeConstraint::Coerce {
                ground: None,
                target,
            }));
        }
        if !self.eat_if(|k| matches!(k, TokenKind::Colon)) {
            return Ok(None);
        }
        if self.eat_kw(Keyword::Type) {
            let mut types = vec![self.expect_lower()?];
            while let TokenKind::Lower(id) = self.peek().clone() {
                let _ = self.bump();
                types.push(id);
            }
            let _ = self.expect_if(
                |k| matches!(k, TokenKind::Dot),
                "'.' after locally abstract types",
            )?;
            let ty = self.parse_type_expr()?;
            return Ok(Some(LetTypeConstraint::LocallyAbstract { types, ty }));
        }
        if let Some(vars) = self.try_eat_poly_vars_dot() {
            let ty = self.parse_type_expr()?;
            return Ok(Some(LetTypeConstraint::Poly { vars, ty }));
        }
        let first_ty = self.parse_type_expr()?;
        if self.eat_if(|k| matches!(k, TokenKind::Coerce)) {
            let target = self.parse_type_expr()?;
            Ok(Some(LetTypeConstraint::Coerce {
                ground: Some(first_ty),
                target,
            }))
        } else {
            Ok(Some(LetTypeConstraint::Simple(first_ty)))
        }
    }
}
