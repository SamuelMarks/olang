// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Primary atoms, postfix projections/indexing, records, lists/arrays, and object body parsers.

use crate::ast::{
    ArrayKind, AttrPayload, AttrStyle, CallArg, ClassField, Constant, ConstructorHead, Expr,
    IndexBracket, LocalDeclItem, MutableFlag, ObjectBody, OverrideFlag, ParamLabel, PrivateFlag,
    QualIdent, RecordExprField, ValueName, VirtualFlag,
};
use crate::lexer::{Keyword, TokenKind};
use crate::parser::Parser;
use olang_error::OlangResult;
use olang_types::compiler::{ExprId, OperatorIdent};

impl Parser {
    /// Parses `!`/`?`/`~` prefix operators and postfix `.field`, `.(i)`, `.[i]`, `.{i, j}`, `.%(i)`, `#method`, and `[@attr]`.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed projections, indices, or atoms.
    pub(crate) fn parse_postfix_expr(&mut self) -> OlangResult<ExprId> {
        let start = self.span();
        if let TokenKind::PrefixOp(op) = self.peek().clone() {
            let op_span = self.bump().span;
            let sub = self.parse_postfix_expr()?;
            let func = self.arena.alloc(
                Expr::Ident(QualIdent {
                    module_path: None,
                    name: ValueName::Operator(op),
                }),
                op_span,
            );
            let span = self.join_span(start);
            return Ok(self.arena.alloc(
                Expr::Apply {
                    func,
                    args: vec![CallArg {
                        label: ParamLabel::Nolabel,
                        expr: sub,
                    }],
                },
                span,
            ));
        }

        let mut base = self.parse_atomic_expr()?;
        loop {
            if self.eat_if(|k| matches!(k, TokenKind::Hash)) {
                let method_name = self.expect_lower()?;
                let span = self.join_span(start);
                base = self.arena.alloc(
                    Expr::SendMethod {
                        recv: base,
                        method_name,
                    },
                    span,
                );
            } else if matches!(self.peek(), TokenKind::Dot) {
                let _ = self.bump();
                base = self.parse_after_dot_postfix(start, base)?;
            } else if matches!(self.peek(), TokenKind::LBracketAt) {
                let attr = self.parse_attribute(AttrStyle::ItemAt)?;
                let span = self.join_span(start);
                base = self
                    .arena
                    .alloc(Expr::Attributed { expr: base, attr }, span);
            } else {
                break;
            }
        }
        Ok(base)
    }

    /// Parses `.field`, `.M.field`, `.(i)`, `.[i]`, `.{i, j}`, `.%(i1; i2)`, or `.M.%(i1; i2)` immediately after `.`.
    ///
    /// # Arguments
    /// * `start` - Start span of `base`.
    /// * `base` - Receiver expression ID.
    ///
    /// # Returns
    /// Updated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed index or field projections.
    pub(super) fn parse_after_dot_postfix(
        &mut self,
        start: olang_types::span::SourceSpan,
        base: ExprId,
    ) -> OlangResult<ExprId> {
        let mod_path = if matches!(self.peek(), TokenKind::Upper(_)) {
            let mp = self.parse_mod_path(false)?;
            let _ = self.expect_if(
                |k| matches!(k, TokenKind::Dot),
                "'.' after module path in projection or indexing",
            )?;
            Some(mp)
        } else {
            None
        };

        if matches!(self.peek(), TokenKind::LParen) {
            return self.parse_index_suffix(start, base, IndexBracket::Paren, mod_path, None);
        }
        if matches!(self.peek(), TokenKind::LBracket) {
            return self.parse_index_suffix(start, base, IndexBracket::Bracket, mod_path, None);
        }
        if matches!(self.peek(), TokenKind::LBrace) {
            return self.parse_index_suffix(start, base, IndexBracket::Brace, mod_path, None);
        }
        if let TokenKind::InfixOp(op) | TokenKind::PrefixOp(op) = self.peek().clone() {
            let _ = self.bump();
            let bracket = if matches!(self.peek(), TokenKind::LParen) {
                IndexBracket::Paren
            } else if matches!(self.peek(), TokenKind::LBracket) {
                IndexBracket::Bracket
            } else if matches!(self.peek(), TokenKind::LBrace) {
                IndexBracket::Brace
            } else {
                return Err(self.syntax_err("'(', '[', or '{' after custom indexing operator"));
            };
            return self.parse_index_suffix(start, base, bracket, mod_path, Some(op));
        }

        let name = self.expect_lower()?;
        let span = self.join_span(start);
        Ok(self.arena.alloc(
            Expr::Field {
                base,
                field: QualIdent {
                    module_path: mod_path,
                    name,
                },
            },
            span,
        ))
    }

    /// Parses `(i)`, `[i]`, `{i1, i2, ...}`, or custom `(i1; i2)` index expression list and builds [`Expr::Index`].
    ///
    /// # Arguments
    /// * `start` - Start span of `base`.
    /// * `base` - Indexed container expression ID.
    /// * `bracket` - [`IndexBracket`] kind.
    /// * `op_module_path` - Optional module path qualifying `.M.%(...)`.
    /// * `custom_op` - Optional custom operator in `.%()`.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on missing closing bracket.
    pub(super) fn parse_index_suffix(
        &mut self,
        start: olang_types::span::SourceSpan,
        base: ExprId,
        bracket: IndexBracket,
        op_module_path: Option<crate::ast::ModPath>,
        custom_op: Option<OperatorIdent>,
    ) -> OlangResult<ExprId> {
        let _ = self.bump();
        let is_custom = custom_op.is_some() || op_module_path.is_some();
        let indices = match bracket {
            IndexBracket::Paren => {
                let dims = if is_custom {
                    let mut xs = vec![self.parse_no_seq_expr()?];
                    while self.eat_if(|k| matches!(k, TokenKind::Semi)) {
                        xs.push(self.parse_no_seq_expr()?);
                    }
                    xs
                } else {
                    vec![self.parse_expr()?]
                };
                let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
                dims
            }
            IndexBracket::Bracket => {
                let dims = if is_custom {
                    let mut xs = vec![self.parse_no_seq_expr()?];
                    while self.eat_if(|k| matches!(k, TokenKind::Semi)) {
                        xs.push(self.parse_no_seq_expr()?);
                    }
                    xs
                } else {
                    vec![self.parse_expr()?]
                };
                let _ = self.expect_if(|k| matches!(k, TokenKind::RBracket), "']'")?;
                dims
            }
            IndexBracket::Brace => {
                let dims = if is_custom {
                    let mut xs = vec![self.parse_no_seq_expr()?];
                    while self.eat_if(|k| matches!(k, TokenKind::Semi)) {
                        xs.push(self.parse_no_seq_expr()?);
                    }
                    xs
                } else {
                    let mut xs = vec![self.parse_pratt_expr(10)?];
                    while self.eat_if(|k| matches!(k, TokenKind::Comma)) {
                        xs.push(self.parse_pratt_expr(10)?);
                    }
                    xs
                };
                let _ = self.expect_if(|k| matches!(k, TokenKind::RBrace), "'}'")?;
                dims
            }
        };
        let span = self.join_span(start);
        Ok(self.arena.alloc(
            Expr::Index {
                bracket,
                op_module_path,
                custom_op,
                base,
                indices,
                assign: None,
            },
            span,
        ))
    }

    /// Parses an atomic expression (`ident`, `Ctor`, `` `Tag ``, constant, `( ... )`, `begin ... end`, `[...]`, `[|...|]`, `{...}`, `{<...>}`, `new`, `object`, `[%...]`).
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on unrecognized expression starts.
    pub(super) fn parse_atomic_expr(&mut self) -> OlangResult<ExprId> {
        let start = self.span();
        if let Some((c, c_span)) = self.try_eat_atomic_constant() {
            return Ok(self.arena.alloc(Expr::Constant(c), c_span));
        }

        if let Some(op_val) = self.try_eat_paren_operator() {
            let span = self.join_span(start);
            return Ok(self.arena.alloc(
                Expr::Ident(QualIdent {
                    module_path: None,
                    name: op_val,
                }),
                span,
            ));
        }

        if let TokenKind::Lower(id) = self.peek().clone() {
            let _ = self.bump();
            return Ok(self.arena.alloc(
                Expr::Ident(QualIdent {
                    module_path: None,
                    name: ValueName::Ident(id),
                }),
                start,
            ));
        }

        if let TokenKind::BacktickTag(tag) = self.peek().clone() {
            let _ = self.bump();
            return Ok(self
                .arena
                .alloc(Expr::PolyVariant { tag, arg: None }, start));
        }

        if matches!(self.peek(), TokenKind::Upper(_)) {
            return self.parse_upper_led_expr(start);
        }

        if matches!(self.peek(), TokenKind::LParen) {
            self.parse_paren_expr(start)
        } else if self.at_kw(Keyword::Begin) {
            self.parse_begin_expr(start)
        } else if matches!(self.peek(), TokenKind::LBracket) {
            self.parse_list_expr(start)
        } else if matches!(self.peek(), TokenKind::LArray) {
            self.parse_array_expr(start)
        } else if matches!(self.peek(), TokenKind::LBrace) {
            self.parse_record_expr(start)
        } else if matches!(self.peek(), TokenKind::LObjCopy) {
            self.parse_clone_object_expr(start)
        } else if self.eat_kw(Keyword::New) {
            let ext = self.try_parse_percent_ext()?;
            let attrs = self.parse_item_at_attrs()?;
            let path = self.parse_qual_lower(false)?;
            let span = self.join_span(start);
            let new_expr = self.arena.alloc(Expr::NewInstance(path), span);
            Ok(self.wrap_kw_ext_and_attrs(start, ext, attrs, new_expr))
        } else if self.eat_kw(Keyword::Object) {
            let ext = self.try_parse_percent_ext()?;
            let attrs = self.parse_item_at_attrs()?;
            let body = self.parse_object_body_until_end()?;
            let span = self.join_span(start);
            let obj_expr = self.arena.alloc(Expr::ImmediateObject(body), span);
            Ok(self.wrap_kw_ext_and_attrs(start, ext, attrs, obj_expr))
        } else if matches!(self.peek(), TokenKind::LBracketPercent) {
            self.parse_extension_or_atomic_loc_expr(start)
        } else {
            Err(self.syntax_err("expression"))
        }
    }

    /// Parses `begin [%ext] [@attr] [expr] end`.
    ///
    /// # Arguments
    /// * `start` - Span of `begin`.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed body or missing `end`.
    pub(super) fn parse_begin_expr(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<ExprId> {
        let _ = self.bump();
        let ext = self.try_parse_percent_ext()?;
        let attrs = self.parse_item_at_attrs()?;
        if self.eat_kw(Keyword::End) {
            let span = self.join_span(start);
            let empty_expr = if let Some(name) = ext {
                self.arena.alloc(
                    Expr::Extension {
                        name,
                        payload: AttrPayload::Empty,
                    },
                    span,
                )
            } else {
                self.arena.alloc(Expr::Constant(Constant::Unit), span)
            };
            Ok(self.wrap_kw_ext_and_attrs(start, None, attrs, empty_expr))
        } else {
            let inner = self.parse_expr()?;
            let _ = self.expect_kw(Keyword::End)?;
            Ok(self.wrap_kw_ext_and_attrs(start, ext, attrs, inner))
        }
    }

    /// Parses `(expr)`, `[...]`, `[|...|]`, `{...}`, `{<...>}`, or `begin ... end` immediately after `ModPath.` in a local open.
    ///
    /// # Arguments
    /// * `start` - Span of the leading uppercase module identifier.
    ///
    /// # Returns
    /// `Ok(Some(body_expr_id))` when a local-open delimiter matched, or `Ok(None)` otherwise.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed local-open body expressions.
    pub(super) fn try_parse_local_open_body(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<Option<ExprId>> {
        let sub_start = self.span();
        if matches!(self.peek(), TokenKind::LParen) {
            let _ = self.bump();
            let body = if self.eat_if(|k| matches!(k, TokenKind::RParen)) {
                self.arena
                    .alloc(Expr::Constant(Constant::Unit), self.join_span(start))
            } else {
                let e = self.parse_expr()?;
                let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
                e
            };
            Ok(Some(body))
        } else if matches!(self.peek(), TokenKind::LBracket) {
            Ok(Some(self.parse_list_expr(sub_start)?))
        } else if matches!(self.peek(), TokenKind::LArray) {
            Ok(Some(self.parse_array_expr(sub_start)?))
        } else if matches!(self.peek(), TokenKind::LBrace) {
            Ok(Some(self.parse_record_expr(sub_start)?))
        } else if matches!(self.peek(), TokenKind::LObjCopy) {
            Ok(Some(self.parse_clone_object_expr(sub_start)?))
        } else if self.at_kw(Keyword::Begin) {
            Ok(Some(self.parse_begin_expr(sub_start)?))
        } else {
            Ok(None)
        }
    }

    /// Parses an uppercase-led expression: `M.x`, `M.( + )`, `M.(..)`/`M.[..]`/`M.[|..|]`/`M.{..}`/`M.{<..>}`/`M.begin..end` local opens, `Ctor`, or `M.Ctor`.
    ///
    /// # Arguments
    /// * `start` - Span of leading uppercase identifier.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed module-qualified expressions.
    pub(super) fn parse_upper_led_expr(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<ExprId> {
        let first = self.expect_upper()?;
        if !matches!(self.peek(), TokenKind::Dot) {
            return Ok(self.arena.alloc(
                Expr::Construct {
                    ctor: ConstructorHead::Named(QualIdent {
                        module_path: None,
                        name: first,
                    }),
                    arg: None,
                },
                start,
            ));
        }

        let mut mp = crate::ast::ModPath::Ident(first);
        loop {
            let _ = self.bump();
            if let Some(op_val) = self.try_eat_paren_operator() {
                let span = self.join_span(start);
                return Ok(self.arena.alloc(
                    Expr::Ident(QualIdent {
                        module_path: Some(mp),
                        name: op_val,
                    }),
                    span,
                ));
            }
            if let Some(body) = self.try_parse_local_open_body(start)? {
                let span = self.join_span(start);
                let me = self.arena.alloc(crate::ast::ModExpr::Path(mp), start);
                return Ok(self.arena.alloc(
                    Expr::LetLocalItem {
                        item: Box::new(LocalDeclItem::Open {
                            override_flag: OverrideFlag::Fresh,
                            expr: me,
                        }),
                        body,
                    },
                    span,
                ));
            }
            if let TokenKind::Lower(val_id) = self.peek().clone() {
                let _ = self.bump();
                let span = self.join_span(start);
                return Ok(self.arena.alloc(
                    Expr::Ident(QualIdent {
                        module_path: Some(mp),
                        name: ValueName::Ident(val_id),
                    }),
                    span,
                ));
            }
            let sub_u = self.expect_upper()?;
            if matches!(self.peek(), TokenKind::Dot) {
                mp = crate::ast::ModPath::Dot(Box::new(mp), sub_u);
            } else {
                let span = self.join_span(start);
                return Ok(self.arena.alloc(
                    Expr::Construct {
                        ctor: ConstructorHead::Named(QualIdent {
                            module_path: Some(mp),
                            name: sub_u,
                        }),
                        arg: None,
                    },
                    span,
                ));
            }
        }
    }

    /// Parses `()`, `(module M [: S])`, `(e : ty)`, `(e :> ty)`, `(e : t1 :> t2)`, or `(e)`.
    ///
    /// # Arguments
    /// * `start` - Span of `(`.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on unclosed parens or invalid constraints.
    pub(super) fn parse_paren_expr(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<ExprId> {
        let _ = self.bump();
        if self.eat_if(|k| matches!(k, TokenKind::RParen)) {
            let span = self.join_span(start);
            return Ok(self.arena.alloc(Expr::Constant(Constant::Unit), span));
        }

        if self.eat_kw(Keyword::Module) {
            let expr = self.parse_mod_expr()?;
            let sig_ty = if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
                Some(self.parse_package_type()?)
            } else {
                None
            };
            let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(Expr::PackModule { expr, sig_ty }, span));
        }

        let inner = self.parse_expr()?;
        let out = if self.eat_if(|k| matches!(k, TokenKind::Coerce)) {
            let target = self.parse_type_expr()?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
            let span = self.join_span(start);
            self.arena.alloc(
                Expr::Coerce {
                    expr: inner,
                    ground: None,
                    target,
                },
                span,
            )
        } else if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
            let first_ty = self.parse_poly_or_type_expr()?;
            if self.eat_if(|k| matches!(k, TokenKind::Coerce)) {
                let target = self.parse_type_expr()?;
                let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
                let span = self.join_span(start);
                self.arena.alloc(
                    Expr::Coerce {
                        expr: inner,
                        ground: Some(first_ty),
                        target,
                    },
                    span,
                )
            } else {
                let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
                let span = self.join_span(start);
                self.arena.alloc(
                    Expr::Constraint {
                        expr: inner,
                        ty: first_ty,
                    },
                    span,
                )
            }
        } else {
            let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
            inner
        };
        Ok(out)
    }

    /// Parses `[e1; e2; ...]` into right-nested `::` and `[]` [`Expr::Construct`] nodes.
    ///
    /// # Arguments
    /// * `start` - Span of `[`.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on missing `]`.
    pub(super) fn parse_list_expr(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<ExprId> {
        let _ = self.bump();
        if self.eat_if(|k| matches!(k, TokenKind::ColonColon)) {
            let _ = self.expect_if(|k| matches!(k, TokenKind::RBracket), "']'")?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(
                Expr::Array {
                    kind: ArrayKind::ImmutableIarray,
                    elems: Vec::new(),
                },
                span,
            ));
        }
        if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
            let mut elems = Vec::new();
            while !matches!(self.peek(), TokenKind::RBracket | TokenKind::Colon) {
                elems.push(self.parse_no_seq_expr()?);
                if !self.eat_if(|k| matches!(k, TokenKind::Semi)) {
                    break;
                }
            }
            let _ = self.expect_if(|k| matches!(k, TokenKind::Colon), "':' before ']'")?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::RBracket), "']'")?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(
                Expr::Array {
                    kind: ArrayKind::ImmutableIarray,
                    elems,
                },
                span,
            ));
        }
        let mut elems = Vec::new();
        while !matches!(self.peek(), TokenKind::RBracket) {
            elems.push(self.parse_no_seq_expr()?);
            if !self.eat_if(|k| matches!(k, TokenKind::Semi)) {
                break;
            }
        }
        let end_tok = self.expect_if(|k| matches!(k, TokenKind::RBracket), "']'")?;
        let mut acc = self.arena.alloc(
            Expr::Construct {
                ctor: ConstructorHead::Nil,
                arg: None,
            },
            end_tok.span,
        );
        let span = self.join_span(start);
        for item in elems.into_iter().rev() {
            acc = self.arena.alloc(
                Expr::Construct {
                    ctor: ConstructorHead::Cons(item, acc),
                    arg: None,
                },
                span,
            );
        }
        Ok(acc)
    }

    /// Parses `[| e1; e2 |]` or OCaml 5.4 `[|: e1; e2 :|]` array expressions.
    ///
    /// # Arguments
    /// * `start` - Span of `[|`.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on missing closing `|]`.
    pub(super) fn parse_array_expr(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<ExprId> {
        let _ = self.bump();
        if self.eat_if(|k| matches!(k, TokenKind::ColonColon)) {
            let _ = self.expect_if(|k| matches!(k, TokenKind::RArray), "'|]'")?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(
                Expr::Array {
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
            elems.push(self.parse_no_seq_expr()?);
            if !self.eat_if(|k| matches!(k, TokenKind::Semi)) {
                break;
            }
        }
        if is_iarray {
            let _ = self.expect_if(|k| matches!(k, TokenKind::Colon), "':' before '|]'")?;
        }
        let _ = self.expect_if(|k| matches!(k, TokenKind::RArray), "'|]'")?;
        let span = self.join_span(start);
        Ok(self.arena.alloc(Expr::Array { kind, elems }, span))
    }

    /// Parses `{ f1 = e1; f2 }` record construction or `{ base with f1 = e1 }` functional update.
    ///
    /// Handles arbitrary `base` expressions such as `{ p0 with y = 20 }` and `{ (Gc.get ()) with stack_limit = 1 }`.
    ///
    /// # Arguments
    /// * `start` - Span of `{`.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on empty or malformed record literals.
    pub(super) fn parse_record_expr(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<ExprId> {
        let _ = self.bump();
        let base = if self.starts_with_record_field() {
            None
        } else {
            let b = self.parse_no_seq_expr()?;
            let _ = self.expect_kw(Keyword::With)?;
            Some(b)
        };

        let mut fields = Vec::new();
        while !matches!(self.peek(), TokenKind::RBrace) {
            let field = self.parse_qual_lower(false)?;
            let value = if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
                let ty = self.parse_poly_or_type_expr()?;
                let raw_val = if self.eat_if(|k| matches!(k, TokenKind::Equal)) {
                    self.parse_no_seq_expr()?
                } else {
                    self.arena.alloc(
                        Expr::Ident(QualIdent {
                            module_path: field.module_path.clone(),
                            name: ValueName::Ident(field.name.clone()),
                        }),
                        self.prev_span(),
                    )
                };
                Some(self.arena.alloc(
                    Expr::Constraint { expr: raw_val, ty },
                    self.join_span(start),
                ))
            } else if self.eat_if(|k| matches!(k, TokenKind::Equal)) {
                Some(self.parse_no_seq_expr()?)
            } else {
                None
            };
            fields.push(RecordExprField { field, value });
            if !self.eat_if(|k| matches!(k, TokenKind::Semi)) {
                break;
            }
        }
        let _ = self.expect_if(|k| matches!(k, TokenKind::RBrace), "'}'")?;
        if fields.is_empty() {
            return Err(self.syntax_err("non-empty record field initializer"));
        }
        let span = self.join_span(start);
        Ok(self.arena.alloc(Expr::Record { base, fields }, span))
    }

    /// Checks whether the tokens right after `{` start `[Upper '.']* Lower ('=' | ';' | '}' | ':')` rather than `<base> with`.
    ///
    /// # Returns
    /// `true` if the `{` block starts directly with a record field initializer or pun.
    pub(super) fn starts_with_record_field(&self) -> bool {
        let mut idx: usize = 0;
        while matches!(self.peek_at(idx), TokenKind::Upper(_))
            && matches!(self.peek_at(idx.saturating_add(1)), TokenKind::Dot)
        {
            idx = idx.saturating_add(2);
        }
        matches!(self.peek_at(idx), TokenKind::Lower(_))
            && matches!(
                self.peek_at(idx.saturating_add(1)),
                TokenKind::Equal | TokenKind::Semi | TokenKind::RBrace | TokenKind::Colon
            )
    }

    /// Parses `{< f1 = e1; f2 = e2 >}` functional object cloning.
    ///
    /// # Arguments
    /// * `start` - Span of `{<`.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on missing `>}`.
    pub(super) fn parse_clone_object_expr(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<ExprId> {
        let _ = self.bump();
        let mut updates = Vec::new();
        while !matches!(self.peek(), TokenKind::RObjCopy) {
            let name = self.expect_lower()?;
            let val = if self.eat_if(|k| matches!(k, TokenKind::Equal)) {
                self.parse_no_seq_expr()?
            } else {
                self.arena.alloc(
                    Expr::Ident(QualIdent {
                        module_path: None,
                        name: ValueName::Ident(name.clone()),
                    }),
                    self.prev_span(),
                )
            };
            updates.push((name, val));
            if !self.eat_if(|k| matches!(k, TokenKind::Semi)) {
                break;
            }
        }
        let _ = self.expect_if(|k| matches!(k, TokenKind::RObjCopy), "'>}'")?;
        let span = self.join_span(start);
        Ok(self.arena.alloc(Expr::CloneObject(updates), span))
    }

    /// Parses OCaml 5.4 `[%atomic.loc r.field]` (`Expr::AtomicLoc`) or general `[%name payload]` (`Expr::Extension`).
    ///
    /// # Arguments
    /// * `start` - Span of `[%`.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] if `[%atomic.loc ...]` does not wrap a record field projection.
    pub(super) fn parse_extension_or_atomic_loc_expr(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<ExprId> {
        let _ = self.bump();
        let name = self.parse_attr_name()?;
        if name.as_str() == "atomic.loc" {
            let target = self.parse_postfix_expr()?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::RBracket), "']'")?;
            let span = self.join_span(start);
            let target_kind = self.arena.get(target)?.kind.clone();
            if let Expr::Field { base, field } = target_kind {
                return Ok(self.arena.alloc(Expr::AtomicLoc { base, field }, span));
            }
            return Err(
                self.syntax_err("record field projection 'r.field' inside [%atomic.loc ...]")
            );
        }
        let payload = self.parse_attr_payload_and_close()?;
        let span = self.join_span(start);
        Ok(self.arena.alloc(Expr::Extension { name, payload }, span))
    }

    /// Parses the `(self_pat)? fields end` body of an `object ... end` immediate object or class structure.
    ///
    /// Assumes the `object` keyword was already consumed by the caller.
    ///
    /// # Returns
    /// Parsed [`ObjectBody`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed class fields or missing `end`.
    pub(crate) fn parse_object_body_until_end(&mut self) -> OlangResult<ObjectBody> {
        let self_pat = if matches!(self.peek(), TokenKind::LParen) {
            Some(self.parse_simple_pattern()?)
        } else {
            None
        };
        let mut fields = Vec::new();
        while !self.eat_kw(Keyword::End) {
            fields.push(self.parse_class_field()?);
        }
        Ok(ObjectBody { self_pat, fields })
    }

    /// Parses a single [`ClassField`] (`inherit`, `val`, `method`, `initializer`, `constraint`, `[@@@...]`, `[%%...]`) with optional `[@@...]`.
    ///
    /// # Returns
    /// Parsed [`ClassField`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on unrecognized object/class members.
    pub(super) fn parse_class_field(&mut self) -> OlangResult<ClassField> {
        if matches!(self.peek(), TokenKind::LBracketAtAtAt) {
            let attr = self.parse_attribute(AttrStyle::FloatingAtAtAt)?;
            return Ok(ClassField::FloatingAttr(attr));
        }
        let base_field = if matches!(self.peek(), TokenKind::LBracketPercentPercent) {
            let _ = self.bump();
            let name = self.parse_attr_name()?;
            let payload = self.parse_attr_payload_and_close()?;
            ClassField::Extension { name, payload }
        } else if self.eat_kw(Keyword::Inherit) {
            let override_flag = self.eat_bang_override();
            let class_expr = self.parse_class_expr()?;
            let alias = if self.eat_kw(Keyword::As) {
                Some(self.expect_lower()?)
            } else {
                None
            };
            ClassField::Inherit {
                override_flag,
                class_expr,
                alias,
            }
        } else if self.eat_kw(Keyword::Val) {
            let override_flag = self.eat_bang_override();
            let (mutable_flag, virtual_flag) = self.parse_mut_virt_flags();
            let name = self.expect_lower()?;
            let ty = if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
                Some(self.parse_type_expr()?)
            } else {
                None
            };
            let init = if self.eat_if(|k| matches!(k, TokenKind::Equal)) {
                Some(self.parse_expr()?)
            } else {
                None
            };
            ClassField::Val {
                override_flag,
                mutable_flag,
                virtual_flag,
                name,
                ty,
                init,
            }
        } else if self.eat_kw(Keyword::Method) {
            let override_flag = self.eat_bang_override();
            let (private_flag, virtual_flag) = self.parse_priv_virt_flags();
            let name = self.expect_lower()?;
            let mut params = Vec::new();
            while self.is_func_param_start() {
                params.push(self.parse_func_param()?);
            }
            let ty = self.try_parse_let_constraint()?;
            let body = if self.eat_if(|k| matches!(k, TokenKind::Equal)) {
                Some(self.parse_expr()?)
            } else {
                None
            };
            ClassField::Method {
                override_flag,
                private_flag,
                virtual_flag,
                name,
                params,
                ty,
                body,
            }
        } else if self.eat_kw(Keyword::Initializer) {
            ClassField::Initializer(self.parse_expr()?)
        } else if self.eat_kw(Keyword::Constraint) {
            let t1 = self.parse_type_expr()?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::Equal), "'='")?;
            let t2 = self.parse_type_expr()?;
            ClassField::Constraint(t1, t2)
        } else {
            return Err(self.syntax_err(
                "object/class field ('val', 'method', 'inherit', 'initializer', 'constraint', '[@@@...]', or '[%%...]')",
            ));
        };
        let attrs = self.parse_decl_atat_attrs()?;
        if attrs.is_empty() {
            Ok(base_field)
        } else {
            Ok(ClassField::Attributed {
                field: Box::new(base_field),
                attrs,
            })
        }
    }

    /// Consumes an optional `!` override marker (`inherit!`, `val!`, `method!`, `open!`).
    ///
    /// # Returns
    /// [`OverrideFlag::Override`] if `!` was present, else [`OverrideFlag::Fresh`].
    pub(crate) fn eat_bang_override(&mut self) -> OverrideFlag {
        if self.eat_if(|k| matches!(k, TokenKind::PrefixOp(op) if op.as_str() == "!")) {
            OverrideFlag::Override
        } else {
            OverrideFlag::Fresh
        }
    }

    /// Parses `[mutable] [virtual]` or `[virtual] [mutable]` flags in either order.
    ///
    /// # Returns
    /// `(MutableFlag, VirtualFlag)` pair.
    pub(crate) fn parse_mut_virt_flags(&mut self) -> (MutableFlag, VirtualFlag) {
        let mut m = MutableFlag::Immutable;
        let mut v = VirtualFlag::Concrete;
        for _ in 0..2 {
            if self.eat_kw(Keyword::Mutable) {
                m = MutableFlag::Mutable;
            } else if self.eat_kw(Keyword::Virtual) {
                v = VirtualFlag::Virtual;
            }
        }
        (m, v)
    }

    /// Parses `[private] [virtual]` or `[virtual] [private]` flags in either order.
    ///
    /// # Returns
    /// `(PrivateFlag, VirtualFlag)` pair.
    pub(crate) fn parse_priv_virt_flags(&mut self) -> (PrivateFlag, VirtualFlag) {
        let mut p = PrivateFlag::Public;
        let mut v = VirtualFlag::Concrete;
        for _ in 0..2 {
            if self.eat_kw(Keyword::Private) {
                p = PrivateFlag::Private;
            } else if self.eat_kw(Keyword::Virtual) {
                v = VirtualFlag::Virtual;
            }
        }
        (p, v)
    }
}
