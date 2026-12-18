// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Type expression (`TypeExpr`), `type` declaration, `external`, `exception`, and `with` constraint parser methods.

use olang_error::OlangResult;
use olang_types::compiler::{ExternalTypeTag, LabelIdent, PolyVarName, TypeExprId};

use crate::{
    ast::{
        ClosedFlag, ConstructorArgs, ConstructorDecl, ExceptionDecl, ExceptionDeclKind,
        ExternalDecl, InjectivityFlag, MutableFlag, ObjectTypeField, PackageType, ParamLabel,
        PolyVariantField, PolyVariantKind, PresenceFlag, PrivateFlag, QualIdent, RecordFieldDecl,
        TypeDecl, TypeDeclKind, TypeExpr, TypeExtension, TypeParam, Variance, WithConstraint,
    },
    lexer::{Keyword, TokenKind},
    parser::Parser,
};

impl Parser {
    /// Parses a type expression that may begin with explicit `'a 'b.` universal quantifiers (`TypeExpr::Poly`).
    ///
    /// # Returns
    /// Arena-allocated [`TypeExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed type syntax.
    pub(crate) fn parse_poly_or_type_expr(&mut self) -> OlangResult<TypeExprId> {
        if let Some(vars) = self.try_eat_poly_vars_dot() {
            let start = self.prev_span();
            let body = self.parse_type_expr()?;
            let span = self.join_span(start);
            Ok(self.arena.alloc(TypeExpr::Poly { vars, body }, span))
        } else {
            self.parse_type_expr()
        }
    }

    /// Checks whether the token stream starts with `'v1 ... 'vn .` and consumes the prefix if so.
    ///
    /// # Returns
    /// `Some(vars)` when `'a ... .` is present, or `None` when `'a` is part of an ordinary type expression.
    pub(crate) fn try_eat_poly_vars_dot(&mut self) -> Option<Vec<String>> {
        let mut vars = Vec::new();
        while let TokenKind::TypeVar(tv) = self.peek_at(vars.len()) {
            vars.push(tv.clone());
        }
        if vars.is_empty() || !matches!(self.peek_at(vars.len()), TokenKind::Dot) {
            return None;
        }
        self.pos = self.pos.saturating_add(vars.len().saturating_add(1));
        Some(vars)
    }

    /// Parses a full OCaml 5.5.2 [`TypeExpr`] (including `as 'a` aliases, arrows, 5.5 `(module M : S) ->`, and 5.4 labeled tuples).
    ///
    /// # Returns
    /// Arena-allocated [`TypeExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed type expressions.
    pub(crate) fn parse_type_expr(&mut self) -> OlangResult<TypeExprId> {
        let start = self.span();
        let ty = self.parse_type_arrow()?;
        if self.eat_kw(Keyword::As) {
            if let TokenKind::TypeVar(alias) = self.peek().clone() {
                let _ = self.bump();
                let span = self.join_span(start);
                Ok(self.arena.alloc(TypeExpr::Alias { ty, alias }, span))
            } else {
                Err(self.syntax_err("type variable after 'as'"))
            }
        } else {
            Ok(ty)
        }
    }

    /// Parses right-associative arrow types (`->`), labeled/optional arrows, and OCaml 5.5 `(module M : S) ->` dependent arrows.
    ///
    /// # Returns
    /// Arena-allocated [`TypeExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed arrow or tuple types.
    pub(crate) fn parse_type_arrow(&mut self) -> OlangResult<TypeExprId> {
        let start = self.span();
        if self.is_mod_arrow_prefix() {
            let _ = self.bump();
            let _ = self.bump();
            let name = self.expect_upper()?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::Colon), "':'")?;
            let sig_ty = self.parse_mod_type()?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::Arrow), "'->'")?;
            let body = self.parse_type_arrow()?;
            let span = self.join_span(start);
            return Ok(self
                .arena
                .alloc(TypeExpr::ModArrow { name, sig_ty, body }, span));
        }

        if let Some(label) = self.try_eat_arrow_label_prefix() {
            let domain = self.parse_type_postfix()?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::Arrow), "'->'")?;
            let codomain = self.parse_type_arrow()?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(
                TypeExpr::Arrow {
                    label,
                    domain,
                    codomain,
                },
                span,
            ));
        }

        let first = self.parse_tuple_type_component()?;
        let mut slots = vec![first];
        while matches!(self.peek(), TokenKind::InfixOp(op) if op.as_str() == "*") {
            let _ = self.bump();
            slots.push(self.parse_tuple_type_component()?);
        }

        if let [(Some(lbl), domain)] = slots.as_slice() {
            let lbl_owned = lbl.clone();
            let dom_id = *domain;
            let _ = self.expect_if(
                |k| matches!(k, TokenKind::Arrow),
                "'->' or '*' after labeled type",
            )?;
            let codomain = self.parse_type_arrow()?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(
                TypeExpr::Arrow {
                    label: ParamLabel::Labeled(lbl_owned),
                    domain: dom_id,
                    codomain,
                },
                span,
            ));
        }

        let lhs = if let [(None, single_ty)] = slots.as_slice() {
            *single_ty
        } else {
            let tup_span = self.join_span(start);
            self.arena.alloc(TypeExpr::Tuple(slots), tup_span)
        };

        if self.eat_if(|k| matches!(k, TokenKind::Arrow)) {
            let codomain = self.parse_type_arrow()?;
            let span = self.join_span(start);
            Ok(self.arena.alloc(
                TypeExpr::Arrow {
                    label: ParamLabel::Nolabel,
                    domain: lhs,
                    codomain,
                },
                span,
            ))
        } else {
            Ok(lhs)
        }
    }

    /// Checks whether the cursor sits at `(module M : ...)` (OCaml 5.5 module-dependent arrow prefix).
    ///
    /// # Returns
    /// `true` iff `(`, `module`, `Upper`, `:` appear consecutively.
    fn is_mod_arrow_prefix(&self) -> bool {
        matches!(self.peek(), TokenKind::LParen)
            && matches!(self.peek_at(1), TokenKind::Keyword(Keyword::Module))
            && matches!(self.peek_at(2), TokenKind::Upper(_))
            && matches!(self.peek_at(3), TokenKind::Colon)
    }

    /// Consumes a `?lbl:`, `?lbl :`, `~lbl:`, or `~lbl :` arrow parameter prefix if present.
    ///
    /// # Returns
    /// `Some(ParamLabel)` when an optional or tilde-labeled arrow prefix was consumed, or `None`.
    pub(crate) fn try_eat_arrow_label_prefix(&mut self) -> Option<ParamLabel> {
        if let TokenKind::OptLabel(lbl) = self.peek().clone() {
            let _ = self.bump();
            Some(ParamLabel::Optional(lbl))
        } else if let TokenKind::OptPun(lbl) = self.peek().clone()
            && matches!(self.peek_at(1), TokenKind::Colon)
        {
            let _ = self.bump();
            let _ = self.bump();
            Some(ParamLabel::Optional(lbl))
        } else if let TokenKind::TildeLabel(lbl) = self.peek().clone() {
            let _ = self.bump();
            Some(ParamLabel::Labeled(lbl))
        } else if let TokenKind::TildePun(lbl) = self.peek().clone()
            && matches!(self.peek_at(1), TokenKind::Colon)
        {
            let _ = self.bump();
            let _ = self.bump();
            Some(ParamLabel::Labeled(lbl))
        } else {
            None
        }
    }

    /// Parses one `[label:] type_postfix` slot inside a tuple or labeled-arrow domain.
    ///
    /// # Returns
    /// `(Option<LabelIdent>, TypeExprId)` pair.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed component types.
    fn parse_tuple_type_component(&mut self) -> OlangResult<(Option<LabelIdent>, TypeExprId)> {
        if let TokenKind::Lower(id) = self.peek().clone()
            && matches!(self.peek_at(1), TokenKind::Colon)
        {
            let _ = self.bump();
            let _ = self.bump();
            let ty = self.parse_type_postfix()?;
            Ok((Some(LabelIdent::from(id)), ty))
        } else {
            let ty = self.parse_type_postfix()?;
            Ok((None, ty))
        }
    }

    /// Parses a product/tuple or postfix [`TypeExpr`] without consuming `->` (`t1 * t2` or `t`).
    ///
    /// # Returns
    /// Arena-allocated [`TypeExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed tuple or postfix types.
    pub(crate) fn parse_type_no_arrow(&mut self) -> OlangResult<TypeExprId> {
        let start = self.span();
        let first = self.parse_tuple_type_component()?;
        if !matches!(self.peek(), TokenKind::InfixOp(op) if op.as_str() == "*")
            && let (None, single_ty) = first
        {
            return Ok(single_ty);
        }
        let mut slots = vec![first];
        while matches!(self.peek(), TokenKind::InfixOp(op) if op.as_str() == "*") {
            let _ = self.bump();
            slots.push(self.parse_tuple_type_component()?);
        }
        let span = self.join_span(start);
        Ok(self.arena.alloc(TypeExpr::Tuple(slots), span))
    }

    /// Parses postfix type constructor and `#class` applications (`'a list`, `('a, 'b) eq`, `(float[@unboxed])`).
    ///
    /// # Returns
    /// Arena-allocated [`TypeExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed type atoms or constructor paths.
    pub(crate) fn parse_type_postfix(&mut self) -> OlangResult<TypeExprId> {
        let start = self.span();
        let mut ty = self.parse_type_atom_or_multi_ctor()?;
        loop {
            if matches!(self.peek(), TokenKind::LBracketAt) {
                let attrs = self.parse_item_at_attrs()?;
                let prev = self.arena.get(ty)?.clone();
                let mut merged = prev.attrs;
                merged.extend(attrs);
                let span = self.join_span(start);
                ty = self.arena.alloc_with_attrs(prev.kind, span, merged);
            } else if self.eat_if(|k| matches!(k, TokenKind::Hash)) {
                let path = self.parse_qual_lower(true)?;
                let span = self.join_span(start);
                ty = self.arena.alloc(
                    TypeExpr::ClassPath {
                        args: vec![ty],
                        path,
                    },
                    span,
                );
            } else if self.is_type_ctor_path_start() {
                let path = self.parse_qual_lower(true)?;
                let span = self.join_span(start);
                ty = self.arena.alloc(
                    TypeExpr::Constr {
                        args: vec![ty],
                        path,
                    },
                    span,
                );
            } else {
                break;
            }
        }
        Ok(ty)
    }

    /// Reports whether the upcoming token(s) start a nominal type constructor path (`int`, `M.t`, `F(A).t`).
    ///
    /// Note that `Lower` followed by `Colon` (e.g. in a labeled tuple) is NOT a postfix constructor.
    ///
    /// # Returns
    /// `true` if a type path starts at `self.pos`.
    fn is_type_ctor_path_start(&self) -> bool {
        if matches!(self.peek(), TokenKind::Lower(_)) {
            !matches!(self.peek_at(1), TokenKind::Colon)
        } else {
            matches!(self.peek(), TokenKind::Upper(_))
        }
    }

    /// Parses an atomic type expression or parenthesized `(t1, t2, ...) path` multi-argument constructor.
    ///
    /// # Returns
    /// Arena-allocated [`TypeExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed atomic types.
    fn parse_type_atom_or_multi_ctor(&mut self) -> OlangResult<TypeExprId> {
        let start = self.span();
        match self.peek().clone() {
            TokenKind::Underscore => {
                let _ = self.bump();
                Ok(self.arena.alloc(TypeExpr::Any, start))
            }
            TokenKind::TypeVar(tv) => {
                let _ = self.bump();
                Ok(self.arena.alloc(TypeExpr::Var(tv), start))
            }
            TokenKind::Hash => {
                let _ = self.bump();
                let path = self.parse_qual_lower(true)?;
                let span = self.join_span(start);
                Ok(self.arena.alloc(
                    TypeExpr::ClassPath {
                        args: Vec::new(),
                        path,
                    },
                    span,
                ))
            }
            TokenKind::Lower(_) | TokenKind::Upper(_) => {
                let path = self.parse_qual_lower(true)?;
                let span = self.join_span(start);
                Ok(self.arena.alloc(
                    TypeExpr::Constr {
                        args: Vec::new(),
                        path,
                    },
                    span,
                ))
            }
            TokenKind::LParen => self.parse_paren_type(start),
            TokenKind::InfixOp(ref op) if op.as_str() == "<" || op.as_str() == "<>" => {
                self.parse_object_type(start)
            }
            TokenKind::LBracket => self.parse_poly_variant_type(start, PolyVariantKind::Exact),
            TokenKind::LBracketGt => self.parse_poly_variant_type(start, PolyVariantKind::Open),
            TokenKind::LBracketLt => self.parse_poly_variant_type(start, PolyVariantKind::Closed),
            TokenKind::LBracketPercent => {
                let _ = self.bump();
                let name = self.parse_attr_name()?;
                let payload = self.parse_attr_payload_and_close()?;
                let span = self.join_span(start);
                Ok(self
                    .arena
                    .alloc(TypeExpr::Extension { name, payload }, span))
            }
            TokenKind::Keyword(_)
            | TokenKind::TildeLabel(_)
            | TokenKind::TildePun(_)
            | TokenKind::OptLabel(_)
            | TokenKind::OptPun(_)
            | TokenKind::BacktickTag(_)
            | TokenKind::IntLit(_, _)
            | TokenKind::FloatLit(_)
            | TokenKind::CharLit(_)
            | TokenKind::StringLit(_)
            | TokenKind::RawStringLit(_, _)
            | TokenKind::LetOp(_)
            | TokenKind::PrefixOp(_)
            | TokenKind::InfixOp(_)
            | TokenKind::RParen
            | TokenKind::RBracket
            | TokenKind::LBrace
            | TokenKind::RBrace
            | TokenKind::LArray
            | TokenKind::RArray
            | TokenKind::LObjCopy
            | TokenKind::RObjCopy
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
            | TokenKind::Eof => Err(self.syntax_err("type expression")),
        }
    }

    /// Parses `(module S ...)`, `('a. ty)` (5.5 higher-rank), `(ty)`, or `(t1, t2) path` / `(t1, t2) #cls`.
    ///
    /// # Arguments
    /// * `start` - Opening `(` span.
    ///
    /// # Returns
    /// Arena-allocated [`TypeExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on unclosed parens or missing constructor after `(t1, t2)`.
    fn parse_paren_type(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<TypeExprId> {
        let _ = self.bump();
        if self.eat_kw(Keyword::Module) {
            let pkg = self.parse_package_type()?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(TypeExpr::Package(pkg), span));
        }

        let first = self.parse_poly_or_type_expr()?;
        if !self.eat_if(|k| matches!(k, TokenKind::Comma)) {
            let attrs = self.parse_item_at_attrs()?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
            if attrs.is_empty() {
                return Ok(first);
            }
            let prev = self.arena.get(first)?.clone();
            let mut merged = prev.attrs;
            merged.extend(attrs);
            let span = self.join_span(start);
            return Ok(self.arena.alloc_with_attrs(prev.kind, span, merged));
        }

        let mut args = vec![first, self.parse_type_expr()?];
        while self.eat_if(|k| matches!(k, TokenKind::Comma)) {
            args.push(self.parse_type_expr()?);
        }
        let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
        if self.eat_if(|k| matches!(k, TokenKind::Hash)) {
            let path = self.parse_qual_lower(true)?;
            let span = self.join_span(start);
            Ok(self.arena.alloc(TypeExpr::ClassPath { args, path }, span))
        } else {
            let path = self.parse_qual_lower(true)?;
            let span = self.join_span(start);
            Ok(self.arena.alloc(TypeExpr::Constr { args, path }, span))
        }
    }

    /// Parses a first-class module [`PackageType`] (`S` or `S with type a = int and type b = string`).
    ///
    /// # Returns
    /// Parsed [`PackageType`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed package constraints.
    pub(crate) fn parse_package_type(&mut self) -> OlangResult<PackageType> {
        let path = self.parse_mod_type_path()?;
        let mut constraints = Vec::new();
        if self.eat_kw(Keyword::With) {
            loop {
                let _ = self.expect_kw(Keyword::Type)?;
                let ty_path = self.parse_qual_lower(false)?;
                let _ = self.expect_if(|k| matches!(k, TokenKind::Equal), "'='")?;
                let rhs = self.parse_type_expr()?;
                constraints.push((ty_path, rhs));
                if !self.eat_kw(Keyword::And) {
                    break;
                }
            }
        }
        Ok(PackageType { path, constraints })
    }

    /// Parses a structural object row type `< m1 : t1; .. >` or `< >` (`<>`).
    ///
    /// # Arguments
    /// * `start` - Span of `<` or `<>`.
    ///
    /// # Returns
    /// Arena-allocated [`TypeExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] if `>` is missing or method syntax is invalid.
    fn parse_object_type(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<TypeExprId> {
        let open_tok = self.bump();
        if matches!(open_tok.kind, TokenKind::InfixOp(ref op) if op.as_str() == "<>") {
            let span = self.join_span(start);
            return Ok(self.arena.alloc(
                TypeExpr::Object {
                    fields: Vec::new(),
                    open_row: ClosedFlag::Closed,
                },
                span,
            ));
        }

        let mut fields = Vec::new();
        let mut open_row = ClosedFlag::Closed;
        while !self.is_gt_close() {
            if self.eat_if(|k| matches!(k, TokenKind::DotDot)) {
                open_row = ClosedFlag::Open;
                let _ = self.eat_if(|k| matches!(k, TokenKind::Semi));
                break;
            }
            if matches!(self.peek(), TokenKind::Lower(_))
                && matches!(self.peek_at(1), TokenKind::Colon)
            {
                let name = self.expect_lower()?;
                let _ = self.bump();
                let ty = self.parse_poly_or_type_expr()?;
                fields.push(ObjectTypeField::Method { name, ty });
            } else {
                let inherited = self.parse_type_expr()?;
                fields.push(ObjectTypeField::Inherit(inherited));
            }
            if !self.eat_if(|k| matches!(k, TokenKind::Semi)) {
                break;
            }
        }
        let _ = self.expect_if(
            |k| matches!(k, TokenKind::InfixOp(op) if op.as_str() == ">"),
            "'>'",
        )?;
        let span = self.join_span(start);
        Ok(self
            .arena
            .alloc(TypeExpr::Object { fields, open_row }, span))
    }

    /// Reports whether the current token is `>`.
    ///
    /// # Returns
    /// `true` iff `self.peek()` is `InfixOp(">")`.
    fn is_gt_close(&self) -> bool {
        matches!(self.peek(), TokenKind::InfixOp(op) if op.as_str() == ">")
    }

    /// Parses `[ ... ]`, `[> ... ]`, or ``[< ... > `Tag ]`` polymorphic variant types.
    ///
    /// # Arguments
    /// * `start` - Span of opening `[`, `[>`, or `[<`.
    /// * `kind` - [`PolyVariantKind`].
    ///
    /// # Returns
    /// Arena-allocated [`TypeExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed row tags or missing `]`.
    fn parse_poly_variant_type(
        &mut self,
        start: olang_types::span::SourceSpan,
        kind: PolyVariantKind,
    ) -> OlangResult<TypeExprId> {
        let _ = self.bump();
        let _ = self.eat_if(|k| matches!(k, TokenKind::Pipe));
        let mut fields = Vec::new();
        if !matches!(self.peek(), TokenKind::RBracket) {
            loop {
                fields.push(self.parse_poly_variant_field()?);
                if !self.eat_if(|k| matches!(k, TokenKind::Pipe)) {
                    break;
                }
            }
        }
        let mut gt_tags: Vec<PolyVarName> = Vec::new();
        if kind == PolyVariantKind::Closed
            && self.eat_if(|k| matches!(k, TokenKind::InfixOp(op) if op.as_str() == ">"))
        {
            while let TokenKind::BacktickTag(tag) = self.peek().clone() {
                let _ = self.bump();
                gt_tags.push(tag);
            }
        }
        let _ = self.expect_if(|k| matches!(k, TokenKind::RBracket), "']'")?;
        let span = self.join_span(start);
        Ok(self.arena.alloc(
            TypeExpr::PolyVariant {
                kind,
                fields,
                gt_tags,
            },
            span,
        ))
    }

    /// Parses one tag or inherited type inside a polymorphic variant row.
    ///
    /// # Returns
    /// Parsed [`PolyVariantField`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed tag payloads.
    fn parse_poly_variant_field(&mut self) -> OlangResult<PolyVariantField> {
        if let TokenKind::BacktickTag(name) = self.peek().clone() {
            let _ = self.bump();
            let mut empty_conjunct = PresenceFlag::Absent;
            let mut payloads = Vec::new();
            if self.eat_kw(Keyword::Of) {
                if self.eat_if(|k| matches!(k, TokenKind::InfixOp(op) if op.as_str() == "&")) {
                    empty_conjunct = PresenceFlag::Present;
                }
                payloads.push(self.parse_type_expr()?);
                while self.eat_if(|k| matches!(k, TokenKind::InfixOp(op) if op.as_str() == "&")) {
                    payloads.push(self.parse_type_expr()?);
                }
            }
            Ok(PolyVariantField::Tag {
                name,
                empty_conjunct,
                payloads,
            })
        } else {
            Ok(PolyVariantField::Inherit(self.parse_type_expr()?))
        }
    }

    /// Parses optional type parameters before a `type` name (`'a`, `+'a`, `('a, -!'b)`, or empty).
    ///
    /// # Returns
    /// Ordered vector of [`TypeParam`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed variance/parameter lists.
    pub(crate) fn parse_type_params(&mut self) -> OlangResult<Vec<TypeParam>> {
        if matches!(self.peek(), TokenKind::LParen) && Self::is_type_param_token(self.peek_at(1)) {
            let _ = self.bump();
            let mut params = vec![self.parse_single_type_param()?];
            while self.eat_if(|k| matches!(k, TokenKind::Comma)) {
                params.push(self.parse_single_type_param()?);
            }
            let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
            Ok(params)
        } else if Self::is_type_param_token(self.peek()) {
            Ok(vec![self.parse_single_type_param()?])
        } else {
            Ok(Vec::new())
        }
    }

    /// Checks whether `tok` starts a formal [`TypeParam`] (`'a`, `_`, `+`, `-`, `+!`, `-!`, `!`, `!+`, `!-`).
    ///
    /// # Arguments
    /// * `tok` - Candidate [`TokenKind`].
    ///
    /// # Returns
    /// `true` if `tok` begins a [`TypeParam`].
    fn is_type_param_token(tok: &TokenKind) -> bool {
        matches!(tok, TokenKind::TypeVar(_) | TokenKind::Underscore)
            || matches!(
                tok,
                TokenKind::InfixOp(op)
                    if matches!(
                        op.as_str(),
                        "+" | "-" | "+!" | "-!" | "+-" | "-+" | "+-!" | "-+!" | "+!-" | "-!+"
                    )
            )
            || matches!(
                tok,
                TokenKind::PrefixOp(op) if matches!(op.as_str(), "!" | "!+" | "!-" | "!+-" | "!-+")
            )
    }

    /// Reports whether `tok` is the standalone prefix `!` operator (`TokenKind::PrefixOp("!")`).
    ///
    /// # Arguments
    /// * `tok` - Candidate [`TokenKind`].
    ///
    /// # Returns
    /// `true` iff `tok` is `PrefixOp("!")`.
    fn is_bang_prefix_tok(tok: &TokenKind) -> bool {
        matches!(tok, TokenKind::PrefixOp(p) if p.as_str() == "!")
    }

    /// Parses one [`TypeParam`] (`'a`, `_`, `+'a`, `-'a`, `!'a`, `+!'a`, `-!'a`, `!+'a`, `!-'a`).
    ///
    /// # Returns
    /// Parsed [`TypeParam`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] if neither `'a` nor `_` follows variance/injectivity markers.
    pub(crate) fn parse_single_type_param(&mut self) -> OlangResult<TypeParam> {
        let mut variance = Variance::Invariant;
        let mut injectivity = InjectivityFlag::NonInjective;

        if let TokenKind::InfixOp(op) = self.peek().clone() {
            match op.as_str() {
                "+" => {
                    let _ = self.bump();
                    variance = Variance::Covariant;
                    if self.eat_if(Self::is_bang_prefix_tok) {
                        injectivity = InjectivityFlag::Injective;
                    }
                }
                "-" => {
                    let _ = self.bump();
                    variance = Variance::Contravariant;
                    if self.eat_if(Self::is_bang_prefix_tok) {
                        injectivity = InjectivityFlag::Injective;
                    }
                }
                "+!" => {
                    let _ = self.bump();
                    variance = Variance::Covariant;
                    injectivity = InjectivityFlag::Injective;
                }
                "-!" => {
                    let _ = self.bump();
                    variance = Variance::Contravariant;
                    injectivity = InjectivityFlag::Injective;
                }
                "+-" | "-+" => {
                    let _ = self.bump();
                    variance = Variance::Bivariant;
                    if self.eat_if(Self::is_bang_prefix_tok) {
                        injectivity = InjectivityFlag::Injective;
                    }
                }
                "+-!" | "-+!" | "+!-" | "-!+" => {
                    let _ = self.bump();
                    variance = Variance::Bivariant;
                    injectivity = InjectivityFlag::Injective;
                }
                _ => {}
            }
        } else if let TokenKind::PrefixOp(op) = self.peek().clone() {
            match op.as_str() {
                "!" => {
                    let _ = self.bump();
                    injectivity = InjectivityFlag::Injective;
                    if let TokenKind::InfixOp(sign_op) = self.peek() {
                        if sign_op.as_str() == "+" {
                            let _ = self.bump();
                            variance = Variance::Covariant;
                        } else if sign_op.as_str() == "-" {
                            let _ = self.bump();
                            variance = Variance::Contravariant;
                        } else if matches!(sign_op.as_str(), "+-" | "-+") {
                            let _ = self.bump();
                            variance = Variance::Bivariant;
                        }
                    }
                }
                "!+" => {
                    let _ = self.bump();
                    variance = Variance::Covariant;
                    injectivity = InjectivityFlag::Injective;
                }
                "!-" => {
                    let _ = self.bump();
                    variance = Variance::Contravariant;
                    injectivity = InjectivityFlag::Injective;
                }
                "!+-" | "!-+" => {
                    let _ = self.bump();
                    variance = Variance::Bivariant;
                    injectivity = InjectivityFlag::Injective;
                }
                _ => {}
            }
        }

        if let TokenKind::TypeVar(tv) = self.peek().clone() {
            let _ = self.bump();
            Ok(TypeParam {
                name: Some(tv),
                variance,
                injectivity,
            })
        } else if self.eat_if(|k| matches!(k, TokenKind::Underscore)) {
            Ok(TypeParam {
                name: None,
                variance,
                injectivity,
            })
        } else {
            Err(self.syntax_err("type parameter ('a or _)"))
        }
    }

    /// Parses either a `type [nonrec] ...` declaration group (`Ok(Err(decls))`) or a `type path += ...` [`TypeExtension`] (`Ok(Ok(ext))`).
    ///
    /// Assumes the leading `type` keyword was already consumed by the caller.
    ///
    /// # Arguments
    /// * `start` - Span of the leading `type` keyword.
    ///
    /// # Returns
    /// `Ok(Ok(TypeExtension))` for `+=`, or `Ok(Err((RecFlag, Vec<TypeDecl>)))` for type declarations.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed `type` items.
    pub(crate) fn parse_type_or_extension(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<Result<TypeExtension, (crate::ast::RecFlag, Vec<TypeDecl>)>> {
        let mut lead_attrs = self.parse_post_kw_decl_attrs()?;
        let rec_flag = if self.eat_kw(Keyword::Nonrec) {
            lead_attrs.extend(self.parse_post_kw_decl_attrs()?);
            crate::ast::RecFlag::NonRecursive
        } else {
            crate::ast::RecFlag::Recursive
        };
        let params = self.parse_type_params()?;
        let path = self.parse_qual_lower(false)?;

        if self.eat_if(|k| matches!(k, TokenKind::PlusEqual)) {
            let private_flag = if self.eat_kw(Keyword::Private) {
                PrivateFlag::Private
            } else {
                PrivateFlag::Public
            };
            let _ = self.eat_if(|k| matches!(k, TokenKind::Pipe));
            let mut constructors = vec![self.parse_constructor_decl()?];
            while self.eat_if(|k| matches!(k, TokenKind::Pipe)) {
                constructors.push(self.parse_constructor_decl()?);
            }
            lead_attrs.extend(self.parse_decl_atat_attrs()?);
            let span = self.join_span(start);
            return Ok(Ok(TypeExtension {
                params,
                path,
                private_flag,
                constructors,
                attrs: lead_attrs,
                span,
            }));
        }

        if path.module_path.is_some() {
            return Err(self.syntax_err("'+=' after qualified extensible type path"));
        }
        let mut first_decl = self.finish_type_decl(start, params, path.name)?;
        lead_attrs.append(&mut first_decl.attrs);
        first_decl.attrs = lead_attrs;
        let mut decls = vec![first_decl];
        while self.eat_kw(Keyword::And) {
            let d_start = self.prev_span();
            let mut d_attrs = self.parse_post_kw_decl_attrs()?;
            let d_params = self.parse_type_params()?;
            let d_name = self.expect_lower()?;
            let mut decl = self.finish_type_decl(d_start, d_params, d_name)?;
            d_attrs.append(&mut decl.attrs);
            decl.attrs = d_attrs;
            decls.push(decl);
        }
        Ok(Err((rec_flag, decls)))
    }

    /// Parses the `= ... constraint ... [@@...]` body of a single [`TypeDecl`].
    ///
    /// # Arguments
    /// * `start` - Start span of the declaration.
    /// * `params` - Parsed type parameters.
    /// * `name` - Declared lowercase type name.
    ///
    /// # Returns
    /// Complete [`TypeDecl`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed type bodies.
    fn finish_type_decl(
        &mut self,
        start: olang_types::span::SourceSpan,
        params: Vec<TypeParam>,
        name: olang_types::compiler::LowerIdent,
    ) -> OlangResult<TypeDecl> {
        let mut manifest = None;
        let mut private_flag = PrivateFlag::Public;
        let mut kind = TypeDeclKind::Abstract;

        if self.eat_if(|k| matches!(k, TokenKind::Equal)) {
            if self.eat_kw(Keyword::External) {
                // OCaml 5.5 nominal external type: `type t = external "tag"`
                let tag_str = self.expect_utf8_string_lit()?;
                let ext_tag = ExternalTypeTag::new(tag_str)
                    .map_err(|_| self.syntax_err("non-empty external type tag"))?;
                kind = TypeDeclKind::External(ext_tag);
            } else if self.is_type_repr_start() {
                let (pf, repr) = self.parse_type_repr_kind()?;
                private_flag = pf;
                kind = repr;
            } else {
                if self.eat_kw(Keyword::Private) {
                    private_flag = PrivateFlag::Private;
                }
                let eq_ty = self.parse_type_expr()?;
                manifest = Some(eq_ty);
                if self.eat_if(|k| matches!(k, TokenKind::Equal)) {
                    let (pf2, repr) = self.parse_type_repr_kind()?;
                    if pf2 == PrivateFlag::Private {
                        private_flag = PrivateFlag::Private;
                    }
                    kind = repr;
                }
            }
        }

        let mut constraints = Vec::new();
        while self.eat_kw(Keyword::Constraint) {
            let lhs = self.parse_type_expr()?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::Equal), "'='")?;
            let rhs = self.parse_type_expr()?;
            constraints.push((lhs, rhs));
        }
        let attrs = self.parse_decl_atat_attrs()?;
        let span = self.join_span(start);
        Ok(TypeDecl {
            params,
            name,
            manifest,
            private_flag,
            kind,
            constraints,
            attrs,
            span,
        })
    }

    /// Reports whether the tokens immediately after `=` begin a record, variant, or `..` open representation.
    ///
    /// # Returns
    /// `true` if `{`, `|`, `..`, `Upper` (not followed by `.`), or `private` + repr follows.
    fn is_type_repr_start(&self) -> bool {
        let idx = usize::from(self.at_kw(Keyword::Private));
        match self.peek_at(idx) {
            TokenKind::LBrace | TokenKind::Pipe | TokenKind::DotDot => true,
            TokenKind::Upper(_) => !matches!(self.peek_at(idx.saturating_add(1)), TokenKind::Dot),
            TokenKind::LBracket => {
                matches!(self.peek_at(idx.saturating_add(1)), TokenKind::RBracket)
            }
            TokenKind::LParen => {
                matches!(self.peek_at(idx.saturating_add(1)), TokenKind::RParen)
                    || (matches!(self.peek_at(idx.saturating_add(1)), TokenKind::ColonColon)
                        && matches!(self.peek_at(idx.saturating_add(2)), TokenKind::RParen))
            }
            TokenKind::Keyword(_)
            | TokenKind::Lower(_)
            | TokenKind::Underscore
            | TokenKind::TildeLabel(_)
            | TokenKind::TildePun(_)
            | TokenKind::OptLabel(_)
            | TokenKind::OptPun(_)
            | TokenKind::BacktickTag(_)
            | TokenKind::TypeVar(_)
            | TokenKind::IntLit(_, _)
            | TokenKind::FloatLit(_)
            | TokenKind::CharLit(_)
            | TokenKind::StringLit(_)
            | TokenKind::RawStringLit(_, _)
            | TokenKind::LetOp(_)
            | TokenKind::PrefixOp(_)
            | TokenKind::InfixOp(_)
            | TokenKind::RParen
            | TokenKind::RBracket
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
            | TokenKind::Arrow
            | TokenKind::LeftArrow
            | TokenKind::Dot
            | TokenKind::Hash
            | TokenKind::Question
            | TokenKind::Tilde
            | TokenKind::Quote
            | TokenKind::Eof => false,
        }
    }

    /// Parses `[private] ({ fields } | .. | C1 | C2)` representation kind.
    ///
    /// # Returns
    /// `(PrivateFlag, TypeDeclKind)` pair.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on invalid record or constructor definitions.
    fn parse_type_repr_kind(&mut self) -> OlangResult<(PrivateFlag, TypeDeclKind)> {
        let pf = if self.eat_kw(Keyword::Private) {
            PrivateFlag::Private
        } else {
            PrivateFlag::Public
        };
        if self.eat_if(|k| matches!(k, TokenKind::DotDot)) {
            Ok((pf, TypeDeclKind::Open))
        } else if matches!(self.peek(), TokenKind::LBrace) {
            let fields = self.parse_record_field_decls()?;
            Ok((pf, TypeDeclKind::Record(fields)))
        } else {
            let _ = self.eat_if(|k| matches!(k, TokenKind::Pipe));
            let mut ctors = vec![self.parse_constructor_decl()?];
            while self.eat_if(|k| matches!(k, TokenKind::Pipe)) {
                ctors.push(self.parse_constructor_decl()?);
            }
            Ok((pf, TypeDeclKind::Variant(ctors)))
        }
    }

    /// Parses `{ [mutable] f : ty [@atomic]; ... }` record or inline-record field declarations.
    ///
    /// # Returns
    /// Non-empty vector of [`RecordFieldDecl`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] if `{ ... }` is empty or malformed.
    pub(crate) fn parse_record_field_decls(&mut self) -> OlangResult<Vec<RecordFieldDecl>> {
        let _ = self.expect_if(|k| matches!(k, TokenKind::LBrace), "'{'")?;
        let mut fields = Vec::new();
        while !matches!(self.peek(), TokenKind::RBrace) {
            let mutable_flag = if self.eat_kw(Keyword::Mutable) {
                MutableFlag::Mutable
            } else {
                MutableFlag::Immutable
            };
            let name = self.expect_lower()?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::Colon), "':'")?;
            let ty = self.parse_poly_or_type_expr()?;
            let mut attrs = self.parse_item_at_attrs()?;
            attrs.extend(self.parse_decl_atat_attrs()?);
            fields.push(RecordFieldDecl {
                mutable_flag,
                name,
                ty,
                attrs,
            });
            if !self.eat_if(|k| matches!(k, TokenKind::Semi)) {
                break;
            }
        }
        let _ = self.expect_if(|k| matches!(k, TokenKind::RBrace), "'}'")?;
        if fields.is_empty() {
            return Err(self.syntax_err("at least one record field"));
        }
        Ok(fields)
    }

    /// Parses a single ADT or GADT [`ConstructorDecl`] (`C`, `C of t1 * t2`, `C of { ... }`, `C : 'a. args -> ret`).
    ///
    /// # Returns
    /// Parsed [`ConstructorDecl`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed constructor syntax.
    pub(crate) fn parse_constructor_decl(&mut self) -> OlangResult<ConstructorDecl> {
        let start = self.span();
        let name = if matches!(self.peek(), TokenKind::LParen)
            && matches!(self.peek_at(1), TokenKind::RParen)
        {
            let _ = self.bump();
            let _ = self.bump();
            olang_types::compiler::UpperIdent::unit_ctor()
        } else if matches!(self.peek(), TokenKind::LBracket)
            && matches!(self.peek_at(1), TokenKind::RBracket)
        {
            let _ = self.bump();
            let _ = self.bump();
            olang_types::compiler::UpperIdent::nil_ctor()
        } else if matches!(self.peek(), TokenKind::LParen)
            && matches!(self.peek_at(1), TokenKind::ColonColon)
            && matches!(self.peek_at(2), TokenKind::RParen)
        {
            let _ = self.bump();
            let _ = self.bump();
            let _ = self.bump();
            olang_types::compiler::UpperIdent::cons_ctor()
        } else {
            self.expect_upper()?
        };
        let mut vars = Vec::new();
        let mut explicit_type_vars = Vec::new();
        let (args, gadt_ret) = if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
            if self.eat_kw(Keyword::Type) {
                explicit_type_vars.push(self.expect_lower()?);
                while let TokenKind::Lower(id) = self.peek().clone() {
                    let _ = self.bump();
                    explicit_type_vars.push(id);
                }
                let _ = self.expect_if(
                    |k| matches!(k, TokenKind::Dot),
                    "'.' after GADT 'type a ...' quantifiers",
                )?;
            } else if let Some(qvars) = self.try_eat_poly_vars_dot() {
                vars = qvars;
            }
            self.parse_gadt_constructor_sig()?
        } else if self.eat_kw(Keyword::Of) {
            (self.parse_constructor_args_after_of()?, None)
        } else {
            (ConstructorArgs::Tuple(Vec::new()), None)
        };
        let attrs = self.parse_item_at_attrs()?;
        let span = self.join_span(start);
        Ok(ConstructorDecl {
            name,
            vars,
            explicit_type_vars,
            args,
            gadt_ret,
            attrs,
            span,
        })
    }

    /// Parses constructor payload arguments immediately following `of` (`{ ... }` inline record or `t1 * t2` product).
    ///
    /// # Returns
    /// Parsed [`ConstructorArgs`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed payload types.
    fn parse_constructor_args_after_of(&mut self) -> OlangResult<ConstructorArgs> {
        if matches!(self.peek(), TokenKind::LBrace) {
            Ok(ConstructorArgs::InlineRecord(
                self.parse_record_field_decls()?,
            ))
        } else {
            Ok(ConstructorArgs::Tuple(self.parse_gadt_arg_segment()?))
        }
    }

    /// Parses a `*`-separated product of postfix types (`t1 * t2 * ...`).
    ///
    /// # Returns
    /// Non-empty vector of [`TypeExprId`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed postfix types.
    fn parse_gadt_arg_segment(&mut self) -> OlangResult<Vec<TypeExprId>> {
        let mut items = vec![self.parse_type_postfix()?];
        while matches!(self.peek(), TokenKind::InfixOp(op) if op.as_str() == "*") {
            let _ = self.bump();
            items.push(self.parse_type_postfix()?);
        }
        Ok(items)
    }

    /// Parses the right-hand side of `C : ...` in a GADT constructor (`{ ... } -> ret`, `t1 * t2 -> ret`, `t1 -> t2 -> ret`, or `ret`).
    ///
    /// # Returns
    /// `(ConstructorArgs, Some(ret_ty))` pair.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed GADT signatures.
    pub(crate) fn parse_gadt_constructor_sig(
        &mut self,
    ) -> OlangResult<(ConstructorArgs, Option<TypeExprId>)> {
        if matches!(self.peek(), TokenKind::LBrace) {
            let fields = self.parse_record_field_decls()?;
            let _ = self.expect_if(
                |k| matches!(k, TokenKind::Arrow),
                "'->' after GADT inline record",
            )?;
            let ret = self.parse_type_postfix()?;
            return Ok((ConstructorArgs::InlineRecord(fields), Some(ret)));
        }

        let first = self.parse_gadt_arg_segment()?;
        if !self.eat_if(|k| matches!(k, TokenKind::Arrow)) {
            if let [only] = first.as_slice() {
                return Ok((ConstructorArgs::Tuple(Vec::new()), Some(*only)));
            }
            return Err(self.syntax_err("'->' after GADT tuple arguments"));
        }

        let mut args = first;
        loop {
            let mut seg = self.parse_gadt_arg_segment()?;
            if self.eat_if(|k| matches!(k, TokenKind::Arrow)) {
                args.append(&mut seg);
            } else if let [ret] = seg.as_slice() {
                return Ok((ConstructorArgs::Tuple(args), Some(*ret)));
            } else {
                return Err(self.syntax_err("non-tuple GADT return type"));
            }
        }
    }

    /// Parses an `exception` declaration after the `exception` keyword was already consumed.
    ///
    /// # Arguments
    /// * `start` - Span of the `exception` keyword.
    ///
    /// # Returns
    /// Parsed [`ExceptionDecl`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed exception syntax.
    pub(crate) fn parse_exception_decl(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<ExceptionDecl> {
        let name = self.expect_upper()?;
        let kind = if self.eat_if(|k| matches!(k, TokenKind::Equal)) {
            let target = self.parse_qual_upper()?;
            ExceptionDeclKind::Rebind(target)
        } else if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
            let (args, gadt_ret) = self.parse_gadt_constructor_sig()?;
            ExceptionDeclKind::Constructor { args, gadt_ret }
        } else if self.eat_kw(Keyword::Of) {
            let args = self.parse_constructor_args_after_of()?;
            ExceptionDeclKind::Constructor {
                args,
                gadt_ret: None,
            }
        } else {
            ExceptionDeclKind::Constructor {
                args: ConstructorArgs::Tuple(Vec::new()),
                gadt_ret: None,
            }
        };
        let attrs = self.parse_decl_atat_attrs()?;
        let span = self.join_span(start);
        Ok(ExceptionDecl {
            name,
            kind,
            attrs,
            span,
        })
    }

    /// Parses an optionally module-qualified uppercase constructor/exception path (`E` or `M.N.E`).
    ///
    /// # Returns
    /// Parsed `QualIdent<UpperIdent>`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] if an uppercase identifier is missing.
    pub(crate) fn parse_qual_upper(
        &mut self,
    ) -> OlangResult<QualIdent<olang_types::compiler::UpperIdent>> {
        let first = self.expect_upper()?;
        if !matches!(self.peek(), TokenKind::Dot) || !matches!(self.peek_at(1), TokenKind::Upper(_))
        {
            return Ok(QualIdent {
                module_path: None,
                name: first,
            });
        }
        let mut mp = crate::ast::ModPath::Ident(first);
        while matches!(self.peek(), TokenKind::Dot)
            && matches!(self.peek_at(1), TokenKind::Upper(_))
            && matches!(self.peek_at(2), TokenKind::Dot)
            && matches!(self.peek_at(3), TokenKind::Upper(_))
        {
            let _ = self.bump();
            let seg = self.expect_upper()?;
            mp = crate::ast::ModPath::Dot(Box::new(mp), seg);
        }
        let _ = self.bump();
        let name = self.expect_upper()?;
        Ok(QualIdent {
            module_path: Some(mp),
            name,
        })
    }

    /// Parses an `external` C FFI primitive declaration after the `external` keyword was consumed.
    ///
    /// # Arguments
    /// * `start` - Span of the `external` keyword.
    ///
    /// # Returns
    /// Parsed [`ExternalDecl`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] if signature or C primitive string literals are missing.
    pub(crate) fn parse_external_decl(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<ExternalDecl> {
        let name = self.parse_value_name()?;
        let _ = self.expect_if(|k| matches!(k, TokenKind::Colon), "':'")?;
        let ty = self.parse_poly_or_type_expr()?;
        let _ = self.expect_if(|k| matches!(k, TokenKind::Equal), "'='")?;
        let mut primitives = vec![self.expect_utf8_string_lit()?];
        while matches!(
            self.peek(),
            TokenKind::StringLit(_) | TokenKind::RawStringLit(_, _)
        ) {
            primitives.push(self.expect_utf8_string_lit()?);
        }
        let attrs = self.parse_decl_atat_attrs()?;
        let span = self.join_span(start);
        Ok(ExternalDecl {
            name,
            ty,
            primitives,
            attrs,
            span,
        })
    }

    /// Consumes a required string literal and converts it to UTF-8 `String`.
    ///
    /// # Returns
    /// Decoded `String`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] or [`olang_error::OlangError::Utf8`] if missing or invalid UTF-8.
    pub(crate) fn expect_utf8_string_lit(&mut self) -> OlangResult<String> {
        match self.peek().clone() {
            TokenKind::StringLit(bytes) => {
                let _ = self.bump();
                String::from_utf8(bytes)
                    .map_err(|err| olang_error::OlangError::utf8_owned("string literal", err))
            }
            TokenKind::RawStringLit(_, body) => {
                let _ = self.bump();
                Ok(body)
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
            | TokenKind::IntLit(_, _)
            | TokenKind::FloatLit(_)
            | TokenKind::CharLit(_)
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
            | TokenKind::Eof => Err(self.syntax_err("string literal")),
        }
    }

    /// Parses one `with` signature constraint (`type ... =/:= ...`, `module ... =/:= ...`, or `module type ... =/:= ...`).
    ///
    /// # Returns
    /// Parsed [`WithConstraint`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed `with` constraints.
    pub(crate) fn parse_with_constraint(&mut self) -> OlangResult<WithConstraint> {
        if self.eat_kw(Keyword::Type) {
            let params = self.parse_type_params()?;
            let path = self.parse_qual_lower(false)?;
            if self.eat_if(|k| matches!(k, TokenKind::ColonEqual)) {
                let ty = self.parse_type_expr()?;
                Ok(WithConstraint::TypeSubst { params, path, ty })
            } else {
                let _ = self.expect_if(|k| matches!(k, TokenKind::Equal), "'=' or ':='")?;
                let private_flag = if self.eat_kw(Keyword::Private) {
                    PrivateFlag::Private
                } else {
                    PrivateFlag::Public
                };
                let ty = self.parse_type_expr()?;
                if private_flag == PrivateFlag::Public && self.is_with_type_rebind_at_eq() {
                    let _ = self.bump();
                    let (rebind_priv, kind) = self.parse_type_repr_kind()?;
                    return Ok(WithConstraint::TypeRebind {
                        params,
                        path,
                        manifest: ty,
                        private_flag: rebind_priv,
                        kind,
                    });
                }
                Ok(WithConstraint::TypeEq {
                    params,
                    path,
                    private_flag,
                    ty,
                })
            }
        } else if self.eat_kw(Keyword::Module) {
            if self.eat_kw(Keyword::Type) {
                let path = self.parse_mod_type_path()?;
                if self.eat_if(|k| matches!(k, TokenKind::ColonEqual)) {
                    let sig_ty = self.parse_mod_type()?;
                    return Ok(WithConstraint::ModuleTypeSubst { path, sig_ty });
                }
                let _ = self.expect_if(|k| matches!(k, TokenKind::Equal), "'=' or ':='")?;
                let sig_ty = self.parse_mod_type()?;
                return Ok(WithConstraint::ModuleTypeEq { path, sig_ty });
            }
            let path = self.parse_mod_path(false)?;
            if self.eat_if(|k| matches!(k, TokenKind::ColonEqual)) {
                let target = self.parse_mod_path(true)?;
                Ok(WithConstraint::ModuleSubst { path, target })
            } else {
                let _ = self.expect_if(|k| matches!(k, TokenKind::Equal), "'=' or ':='")?;
                let target = self.parse_mod_path(true)?;
                Ok(WithConstraint::ModuleEq { path, target })
            }
        } else {
            Err(self.syntax_err("'type' or 'module' after 'with'"))
        }
    }

    /// Reports whether a second `=` after `with type t = M.t` introduces a `[private] ({...} | .. | C1 | C2)`
    /// representation rebind rather than an enclosing `module M : S with type t = int = <ModExpr>` binding.
    ///
    /// # Returns
    /// `true` if `self.peek()` is `=` followed by a variant/record/open type representation.
    fn is_with_type_rebind_at_eq(&self) -> bool {
        if !matches!(self.peek(), TokenKind::Equal) {
            return false;
        }
        if matches!(self.peek_at(1), TokenKind::Keyword(Keyword::Private)) {
            return true;
        }
        if matches!(
            self.peek_at(1),
            TokenKind::LBrace | TokenKind::Pipe | TokenKind::DotDot
        ) {
            return true;
        }
        if matches!(self.peek_at(1), TokenKind::Upper(_)) {
            let after_upper = self.peek_at(2);
            if matches!(
                after_upper,
                TokenKind::Keyword(Keyword::Of)
                    | TokenKind::Pipe
                    | TokenKind::Colon
                    | TokenKind::LBracketAt
                    | TokenKind::Equal
            ) {
                return true;
            }
            return !self.in_mod_binding_sig
                && !matches!(after_upper, TokenKind::Dot | TokenKind::LParen);
        }
        false
    }
}
