// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Expression (`Expr`), Pratt operator-precedence loop, `let`/`match`/`try`, and `object` body parser methods.

use olang_error::OlangResult;
use olang_types::compiler::{AttrName, ExprId, LabelIdent, LowerIdent, OperatorIdent};

use crate::{
    ast::{
        ArrayKind, AttrPayload, AttrStyle, Attribute, CallArg, ClassField, Constant,
        ConstructorHead, DirectionFlag, Expr, FunctionExpr, IndexBracket, LetBinding, LetOpBinding,
        LocalDeclItem, MatchArm, MatchRhs, MutableFlag, ObjectBody, OverrideFlag, ParamLabel,
        Pattern, PrivateFlag, QualIdent, RecFlag, RecordExprField, ValueName, VirtualFlag,
    },
    lexer::{Keyword, TokenKind},
    parser::{Assoc, InfixDescriptor, Parser, classify_infix_token},
};

impl Parser {
    /// Parses a full OCaml 5.5.2 expression including `;` sequencing (`Expr::Sequence`).
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed expressions.
    pub(crate) fn parse_expr(&mut self) -> OlangResult<ExprId> {
        let start = self.span();
        let first = self.parse_no_seq_expr()?;
        if self.eat_if(|k| matches!(k, TokenKind::Semi)) {
            if self.is_seq_terminator() {
                return Ok(first);
            }
            let second = self.parse_expr()?;
            let span = self.join_span(start);
            Ok(self.arena.alloc(Expr::Sequence { first, second }, span))
        } else {
            Ok(first)
        }
    }

    /// Checks whether the token following a trailing `;` terminates an enclosing block rather than starting a second expression.
    ///
    /// # Returns
    /// `true` if `self.peek()` is `end`, `done`, `in`, `with`, `)`, `]`, `|]`, `}`, `>}`, `|`, or `EOF`.
    fn is_seq_terminator(&self) -> bool {
        matches!(
            self.peek(),
            TokenKind::Keyword(Keyword::End | Keyword::Done | Keyword::In | Keyword::With)
                | TokenKind::RParen
                | TokenKind::RBracket
                | TokenKind::RArray
                | TokenKind::RBrace
                | TokenKind::RObjCopy
                | TokenKind::Pipe
                | TokenKind::SemiSemi
                | TokenKind::Eof
        )
    }

    /// Parses any expression above `;` sequencing (`let`, `match`, `try`, `fun`, `function`, `if`, tuples, ops).
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed expressions.
    pub(crate) fn parse_no_seq_expr(&mut self) -> OlangResult<ExprId> {
        let start = self.span();
        if let TokenKind::LetOp(op) = self.peek().clone() {
            return self.parse_letop_expr(start, op);
        }
        if self.at_kw(Keyword::Let) {
            self.parse_let_or_local_expr(start)
        } else if self.at_kw(Keyword::Fun) {
            self.parse_fun_expr(start)
        } else if self.at_kw(Keyword::Function) {
            self.parse_function_cases_expr(start)
        } else if self.at_kw(Keyword::Match) {
            self.parse_match_expr(start)
        } else if self.at_kw(Keyword::Try) {
            self.parse_try_expr(start)
        } else if self.at_kw(Keyword::If) {
            self.parse_if_expr(start)
        } else if self.at_kw(Keyword::While) {
            self.parse_while_expr(start)
        } else if self.at_kw(Keyword::For) {
            self.parse_for_expr(start)
        } else {
            self.parse_assign_or_tuple_expr()
        }
    }

    /// Wraps `expr` in an optional `%ext` [`Expr::Extension`] and zero or more post-keyword `[@...]` [`Expr::Attributed`] nodes.
    ///
    /// # Arguments
    /// * `start` - Opening keyword span.
    /// * `ext` - Optional `%ext` extension identifier.
    /// * `attrs` - Post-keyword `[@...]` attributes.
    /// * `expr` - Inner expression ID.
    ///
    /// # Returns
    /// Wrapped [`ExprId`].
    pub(crate) fn wrap_kw_ext_and_attrs(
        &mut self,
        start: olang_types::span::SourceSpan,
        ext: Option<AttrName>,
        attrs: Vec<Attribute>,
        mut expr: ExprId,
    ) -> ExprId {
        let span = self.join_span(start);
        if let Some(name) = ext {
            expr = self.arena.alloc(
                Expr::Extension {
                    name,
                    payload: AttrPayload::Expr(expr),
                },
                span,
            );
        }
        for attr in attrs {
            expr = self.arena.alloc(Expr::Attributed { expr, attr }, span);
        }
        expr
    }

    /// Parses `let [%ext] [rec] ... in body` or OCaml 5.5 generalized `let type/module/module type/class/exception/open ... in body`.
    ///
    /// # Arguments
    /// * `start` - Span of `let`.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed local definitions or missing `in`.
    fn parse_let_or_local_expr(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<ExprId> {
        let _ = self.bump();
        let ext_name = self.try_parse_percent_ext()?;
        if let Some(item) = self.try_parse_local_decl_after_let(start)? {
            let _ = self.expect_kw(Keyword::In)?;
            let body = self.parse_expr()?;
            let span = self.join_span(start);
            let local_expr = self.arena.alloc(
                Expr::LetLocalItem {
                    item: Box::new(item),
                    body,
                },
                span,
            );
            return Ok(self.wrap_kw_ext_and_attrs(start, ext_name, Vec::new(), local_expr));
        }

        let mut post_kw_attrs = self.parse_post_kw_decl_attrs()?;
        let rec_flag = if self.eat_kw(Keyword::Rec) {
            post_kw_attrs.extend(self.parse_post_kw_decl_attrs()?);
            RecFlag::Recursive
        } else {
            RecFlag::NonRecursive
        };
        let mut first_b = self.parse_let_binding()?;
        post_kw_attrs.append(&mut first_b.attrs);
        first_b.attrs = post_kw_attrs;
        let mut bindings = vec![first_b];
        while self.eat_kw(Keyword::And) {
            let _ = self.try_parse_percent_ext()?;
            bindings.push(self.parse_let_binding()?);
        }
        let _ = self.expect_kw(Keyword::In)?;
        let body = self.parse_expr()?;
        let span = self.join_span(start);
        let let_expr = self.arena.alloc(
            Expr::Let {
                rec_flag,
                bindings,
                body,
            },
            span,
        );
        Ok(self.wrap_kw_ext_and_attrs(start, ext_name, Vec::new(), let_expr))
    }

    /// Parses zero or more post-keyword `[@...]` attributes (such as `let[@inline never]`) as binding-level [`AttrStyle::DeclAtAt`] attributes.
    ///
    /// # Returns
    /// Vector of normalized [`crate::ast::Attribute`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed attribute syntax.
    pub(crate) fn parse_post_kw_decl_attrs(&mut self) -> OlangResult<Vec<Attribute>> {
        let mut out = Vec::new();
        while matches!(self.peek(), TokenKind::LBracketAt) {
            out.push(self.parse_attribute(AttrStyle::DeclAtAt)?);
        }
        Ok(out)
    }

    /// Attempts to parse an OCaml 5.5 generalized local declaration immediately after `let`.
    ///
    /// Covers `let [nonrec] type`, `let module [type]`, `let class [type]`, `let exception`, and `let open [!]`.
    ///
    /// # Arguments
    /// * `start` - Span of the enclosing `let`.
    ///
    /// # Returns
    /// `Ok(Some(LocalDeclItem))` if a local item keyword matched, or `Ok(None)` for value `let`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] if the local declaration body is malformed.
    pub(crate) fn try_parse_local_decl_after_let(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<Option<LocalDeclItem>> {
        if self.at_kw(Keyword::Type)
            || (self.at_kw(Keyword::Nonrec)
                && matches!(self.peek_at(1), TokenKind::Keyword(Keyword::Type)))
        {
            let rec_flag = if self.eat_kw(Keyword::Nonrec) {
                RecFlag::NonRecursive
            } else {
                RecFlag::Recursive
            };
            let t_start = self.expect_kw(Keyword::Type)?;
            match self.parse_type_or_extension(t_start)? {
                Err((_, decls)) => return Ok(Some(LocalDeclItem::Type { rec_flag, decls })),
                Ok(_) => return Err(self.syntax_err("local type declaration (not '+=')")),
            }
        }

        if self.eat_kw(Keyword::Module) {
            if self.eat_kw(Keyword::Type) {
                let name = self.parse_mod_type_name()?;
                let sig_ty = if self.eat_if(|k| matches!(k, TokenKind::Equal)) {
                    Some(self.parse_mod_type()?)
                } else {
                    None
                };
                return Ok(Some(LocalDeclItem::ModuleType { name, sig_ty }));
            }
            let mb = self.parse_module_binding_after_kw(start)?;
            return Ok(Some(LocalDeclItem::Module(mb)));
        }

        if self.eat_kw(Keyword::Class) {
            if self.eat_kw(Keyword::Type) {
                let cts = self.parse_class_type_decls(true)?;
                return Ok(Some(LocalDeclItem::ClassType(cts)));
            }
            let cds = self.parse_class_decls()?;
            return Ok(Some(LocalDeclItem::Class(cds)));
        }

        if self.eat_kw(Keyword::Exception) {
            let exn = self.parse_exception_decl(start)?;
            return Ok(Some(LocalDeclItem::Exception(exn)));
        }

        if self.eat_kw(Keyword::Open) {
            let override_flag = self.eat_bang_override();
            let expr = self.parse_mod_expr()?;
            return Ok(Some(LocalDeclItem::Open {
                override_flag,
                expr,
            }));
        }

        Ok(None)
    }

    /// Parses one [`LetBinding`] (`pat = expr` or `fn_name params [: constraint] = expr [@@attrs]`).
    ///
    /// # Returns
    /// Parsed [`LetBinding`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed bindings.
    pub(crate) fn parse_let_binding(&mut self) -> OlangResult<LetBinding> {
        let start = self.span();
        let mut lead_attrs = self.parse_post_kw_decl_attrs()?;
        let mut params = Vec::new();

        let pat = if let Some(op_val) = self.try_eat_paren_operator() {
            let p = self
                .arena
                .alloc(Pattern::Var(op_val), self.join_span(start));
            while self.is_func_param_start() {
                params.push(self.parse_func_param()?);
            }
            p
        } else if matches!(self.peek(), TokenKind::Lower(_)) && !self.is_compound_pat_follow() {
            let id = self.expect_lower()?;
            let p = self.arena.alloc(Pattern::Var(ValueName::Ident(id)), start);
            while self.is_func_param_start() {
                params.push(self.parse_func_param()?);
            }
            p
        } else {
            self.parse_pattern()?
        };

        let ty_constraint = self.try_parse_let_constraint()?;
        let _ = self.expect_if(|k| matches!(k, TokenKind::Equal), "'=' in let binding")?;
        let expr = self.parse_expr()?;
        lead_attrs.extend(self.parse_decl_atat_attrs()?);
        let span = self.join_span(start);
        Ok(LetBinding {
            pat,
            params,
            ty_constraint,
            expr,
            attrs: lead_attrs,
            span,
        })
    }

    /// Checks whether the token immediately following `Lower(_)` continues a compound pattern (`,`, `|`, `::`, `as`).
    ///
    /// # Returns
    /// `true` if `peek_at(1)` is `,`, `|`, `::`, or `as`.
    fn is_compound_pat_follow(&self) -> bool {
        matches!(
            self.peek_at(1),
            TokenKind::Comma
                | TokenKind::Pipe
                | TokenKind::ColonColon
                | TokenKind::Keyword(Keyword::As)
        )
    }

    /// Parses `let* p = e1 and+ q = e2 in body` binding-operator expressions.
    ///
    /// # Arguments
    /// * `start` - Span of `let*`.
    /// * `let_op` - Leading operator name (`let*`, `let+`, etc.).
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed `let*` clauses.
    fn parse_letop_expr(
        &mut self,
        start: olang_types::span::SourceSpan,
        let_op: String,
    ) -> OlangResult<ExprId> {
        let _ = self.bump();
        let first = self.parse_letop_binding()?;
        let mut ands = Vec::new();
        while let TokenKind::LetOp(next_op) = self.peek().clone()
            && next_op.starts_with("and")
        {
            let _ = self.bump();
            ands.push((next_op, self.parse_letop_binding()?));
        }
        let _ = self.expect_kw(Keyword::In)?;
        let body = self.parse_expr()?;
        let span = self.join_span(start);
        Ok(self.arena.alloc(
            Expr::LetOp {
                let_op,
                first,
                ands,
                body,
            },
            span,
        ))
    }

    /// Parses one `pat params [: ty] = expr` clause inside `let*` / `and+`.
    ///
    /// # Returns
    /// Parsed [`LetOpBinding`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed binding operator clauses.
    fn parse_letop_binding(&mut self) -> OlangResult<LetOpBinding> {
        let mut params = Vec::new();
        let pat = if matches!(self.peek(), TokenKind::Lower(_)) && !self.is_compound_pat_follow() {
            let start = self.span();
            let id = self.expect_lower()?;
            let p = self.arena.alloc(Pattern::Var(ValueName::Ident(id)), start);
            while self.is_func_param_start() {
                params.push(self.parse_func_param()?);
            }
            p
        } else {
            self.parse_pattern()?
        };
        let ty = if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
            Some(self.parse_type_expr()?)
        } else {
            None
        };
        let _ = self.expect_if(|k| matches!(k, TokenKind::Equal), "'='")?;
        let expr = self.parse_expr()?;
        Ok(LetOpBinding {
            pat,
            params,
            ty,
            expr,
        })
    }

    /// Parses `fun [%ext] [@attr] p1 p2 [: ret_ty] -> body`.
    ///
    /// # Arguments
    /// * `start` - Span of `fun`.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] if parameters or `->` are missing.
    fn parse_fun_expr(&mut self, start: olang_types::span::SourceSpan) -> OlangResult<ExprId> {
        let _ = self.bump();
        let ext = self.try_parse_percent_ext()?;
        let attrs = self.parse_item_at_attrs()?;
        let mut params = vec![self.parse_func_param()?];
        while self.is_func_param_start() {
            params.push(self.parse_func_param()?);
        }
        let ret_ty = if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
            Some(self.parse_type_no_arrow()?)
        } else {
            None
        };
        let _ = self.expect_if(|k| matches!(k, TokenKind::Arrow), "'->' in fun")?;
        let body = self.parse_expr()?;
        let span = self.join_span(start);
        let fun_expr = self.arena.alloc(
            Expr::Function(FunctionExpr::Fun {
                params,
                ret_ty,
                body,
            }),
            span,
        );
        Ok(self.wrap_kw_ext_and_attrs(start, ext, attrs, fun_expr))
    }

    /// Parses `function [%ext] [@attr] | p1 [when g] -> e1 | ...`.
    ///
    /// # Arguments
    /// * `start` - Span of `function`.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed match arms.
    fn parse_function_cases_expr(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<ExprId> {
        let _ = self.bump();
        let ext = self.try_parse_percent_ext()?;
        let attrs = self.parse_item_at_attrs()?;
        let arms = self.parse_match_arms()?;
        let span = self.join_span(start);
        let fn_expr = self
            .arena
            .alloc(Expr::Function(FunctionExpr::Cases(arms)), span);
        Ok(self.wrap_kw_ext_and_attrs(start, ext, attrs, fn_expr))
    }

    /// Parses `match [%ext] [@attr] scrutinee with | ...` (including `exception`, OCaml 5.3 `effect`, and `.` refutation arms).
    ///
    /// # Arguments
    /// * `start` - Span of `match`.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on missing `with` or invalid arms.
    fn parse_match_expr(&mut self, start: olang_types::span::SourceSpan) -> OlangResult<ExprId> {
        let _ = self.bump();
        let ext = self.try_parse_percent_ext()?;
        let attrs = self.parse_item_at_attrs()?;
        let scrutinee = self.parse_expr()?;
        let _ = self.expect_kw(Keyword::With)?;
        let arms = self.parse_match_arms()?;
        let span = self.join_span(start);
        let match_expr = self.arena.alloc(Expr::Match { scrutinee, arms }, span);
        Ok(self.wrap_kw_ext_and_attrs(start, ext, attrs, match_expr))
    }

    /// Parses `try [%ext] [@attr] body with | ...`.
    ///
    /// # Arguments
    /// * `start` - Span of `try`.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on missing `with` or invalid arms.
    fn parse_try_expr(&mut self, start: olang_types::span::SourceSpan) -> OlangResult<ExprId> {
        let _ = self.bump();
        let ext = self.try_parse_percent_ext()?;
        let attrs = self.parse_item_at_attrs()?;
        let body = self.parse_expr()?;
        let _ = self.expect_kw(Keyword::With)?;
        let arms = self.parse_match_arms()?;
        let span = self.join_span(start);
        let try_expr = self.arena.alloc(Expr::Try { body, arms }, span);
        Ok(self.wrap_kw_ext_and_attrs(start, ext, attrs, try_expr))
    }

    /// Parses one or more `| pat [when guard] -> (expr | .)` arms.
    ///
    /// # Returns
    /// Non-empty vector of [`MatchArm`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed patterns, guards, or `->`.
    pub(crate) fn parse_match_arms(&mut self) -> OlangResult<Vec<MatchArm>> {
        let _ = self.eat_if(|k| matches!(k, TokenKind::Pipe));
        let mut arms = vec![self.parse_single_match_arm()?];
        while self.eat_if(|k| matches!(k, TokenKind::Pipe)) {
            arms.push(self.parse_single_match_arm()?);
        }
        Ok(arms)
    }

    /// Parses a single `pat [when guard] -> (expr | .)` match clause.
    ///
    /// # Returns
    /// Parsed [`MatchArm`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] if `->` or RHS is missing.
    fn parse_single_match_arm(&mut self) -> OlangResult<MatchArm> {
        let start = self.span();
        let pat = self.parse_match_arm_pattern()?;
        let guard = if self.eat_kw(Keyword::When) {
            Some(self.parse_expr()?)
        } else {
            None
        };
        let _ = self.expect_if(|k| matches!(k, TokenKind::Arrow), "'->' in match arm")?;
        let rhs = if self.eat_if(|k| matches!(k, TokenKind::Dot)) {
            MatchRhs::RefutationDot
        } else {
            MatchRhs::Expr(self.parse_expr()?)
        };
        let span = self.join_span(start);
        Ok(MatchArm {
            pat,
            guard,
            rhs,
            span,
        })
    }

    /// Parses `if [%ext] [@attr] cond then then_br [else else_br]` (binding tighter than `;` per OCaml rules).
    ///
    /// # Arguments
    /// * `start` - Span of `if`.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] if `then` is missing.
    fn parse_if_expr(&mut self, start: olang_types::span::SourceSpan) -> OlangResult<ExprId> {
        let _ = self.bump();
        let ext = self.try_parse_percent_ext()?;
        let attrs = self.parse_item_at_attrs()?;
        let cond = self.parse_expr()?;
        let _ = self.expect_kw(Keyword::Then)?;
        let then_br = self.parse_no_seq_expr()?;
        let else_br = if self.eat_kw(Keyword::Else) {
            Some(self.parse_no_seq_expr()?)
        } else {
            None
        };
        let span = self.join_span(start);
        let if_expr = self.arena.alloc(
            Expr::IfThenElse {
                cond,
                then_br,
                else_br,
            },
            span,
        );
        Ok(self.wrap_kw_ext_and_attrs(start, ext, attrs, if_expr))
    }

    /// Parses `while [%ext] [@attr] cond do body done`.
    ///
    /// # Arguments
    /// * `start` - Span of `while`.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on missing `do` or `done`.
    fn parse_while_expr(&mut self, start: olang_types::span::SourceSpan) -> OlangResult<ExprId> {
        let _ = self.bump();
        let ext = self.try_parse_percent_ext()?;
        let attrs = self.parse_item_at_attrs()?;
        let cond = self.parse_expr()?;
        let _ = self.expect_kw(Keyword::Do)?;
        let body = self.parse_expr()?;
        let _ = self.expect_kw(Keyword::Done)?;
        let span = self.join_span(start);
        let while_expr = self.arena.alloc(Expr::While { cond, body }, span);
        Ok(self.wrap_kw_ext_and_attrs(start, ext, attrs, while_expr))
    }

    /// Parses `for [%ext] [@attr] (var | _) = start (to | downto) finish do body done`.
    ///
    /// # Arguments
    /// * `start` - Span of `for`.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on missing `=`, `to`/`downto`, `do`, or `done`.
    fn parse_for_expr(&mut self, start: olang_types::span::SourceSpan) -> OlangResult<ExprId> {
        let _ = self.bump();
        let ext = self.try_parse_percent_ext()?;
        let attrs = self.parse_item_at_attrs()?;
        let var = if self.eat_if(|k| matches!(k, TokenKind::Underscore)) {
            None
        } else {
            Some(self.expect_lower()?)
        };
        let _ = self.expect_if(|k| matches!(k, TokenKind::Equal), "'=' in for loop")?;
        let lo = self.parse_expr()?;
        let dir = if self.eat_kw(Keyword::To) {
            DirectionFlag::Upto
        } else if self.eat_kw(Keyword::Downto) {
            DirectionFlag::Downto
        } else {
            return Err(self.syntax_err("'to' or 'downto' in for loop"));
        };
        let hi = self.parse_expr()?;
        let _ = self.expect_kw(Keyword::Do)?;
        let body = self.parse_expr()?;
        let _ = self.expect_kw(Keyword::Done)?;
        let span = self.join_span(start);
        let for_expr = self.arena.alloc(
            Expr::For {
                var,
                start: lo,
                dir,
                finish: hi,
                body,
            },
            span,
        );
        Ok(self.wrap_kw_ext_and_attrs(start, ext, attrs, for_expr))
    }

    /// Parses `<-` mutation (`SetField`, `SetInstVar`, `Index` assign) and n-ary labeled/unlabeled `,` tuples.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on invalid assignment LHS or malformed tuple slots.
    pub(crate) fn parse_assign_or_tuple_expr(&mut self) -> OlangResult<ExprId> {
        let start = self.span();
        let first = self.parse_tuple_expr_slot()?;
        if !matches!(self.peek(), TokenKind::Comma) && first.0.is_none() {
            let lhs = first.1;
            if self.eat_if(|k| matches!(k, TokenKind::LeftArrow)) {
                let rhs = self.parse_no_seq_expr()?;
                return self.build_left_arrow_assign(start, lhs, rhs);
            }
            return Ok(lhs);
        }

        let mut slots = vec![first];
        while self.eat_if(|k| matches!(k, TokenKind::Comma)) {
            slots.push(self.parse_tuple_expr_slot()?);
        }
        let span = self.join_span(start);
        Ok(self.arena.alloc(Expr::Tuple(slots), span))
    }

    /// Parses one `[~lbl:] pratt_expr` or `~lbl` punned slot inside a tuple expression (OCaml 5.4+).
    ///
    /// # Returns
    /// `(Option<LabelIdent>, ExprId)` pair.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed tuple slot expressions.
    fn parse_tuple_expr_slot(&mut self) -> OlangResult<(Option<LabelIdent>, ExprId)> {
        if let TokenKind::TildeLabel(lbl) = self.peek().clone() {
            let _ = self.bump();
            let val = if self.is_open_rhs_keyword() {
                self.parse_no_seq_expr()?
            } else {
                self.parse_pratt_expr(10)?
            };
            Ok((Some(lbl), val))
        } else if let TokenKind::TildePun(lbl) = self.peek().clone() {
            let span = self.bump().span;
            let expr = self.alloc_pun_ident_expr(&lbl, span);
            Ok((Some(lbl), expr))
        } else if self.is_open_rhs_keyword() {
            Ok((None, self.parse_no_seq_expr()?))
        } else {
            Ok((None, self.parse_pratt_expr(10)?))
        }
    }

    /// Rewrites `lhs <- rhs` into [`Expr::SetField`], [`Expr::Index`] (with `assign: Some`), or [`Expr::SetInstVar`].
    ///
    /// # Arguments
    /// * `start` - Start span of `lhs`.
    /// * `lhs` - Target lvalue expression ID.
    /// * `rhs` - Assigned value expression ID.
    ///
    /// # Returns
    /// Arena-allocated mutation [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] if `lhs` is not a mutable field, index, or instance variable.
    fn build_left_arrow_assign(
        &mut self,
        start: olang_types::span::SourceSpan,
        lhs: ExprId,
        rhs: ExprId,
    ) -> OlangResult<ExprId> {
        let span = self.join_span(start);
        let lhs_kind = self.arena.get(lhs)?.kind.clone();
        if let Expr::Field { base, field } = lhs_kind {
            Ok(self.arena.alloc(
                Expr::SetField {
                    base,
                    field,
                    value: rhs,
                },
                span,
            ))
        } else if let Expr::Index {
            bracket,
            op_module_path,
            custom_op,
            base,
            indices,
            assign: None,
        } = lhs_kind
        {
            Ok(self.arena.alloc(
                Expr::Index {
                    bracket,
                    op_module_path,
                    custom_op,
                    base,
                    indices,
                    assign: Some(rhs),
                },
                span,
            ))
        } else if let Expr::Ident(QualIdent {
            module_path: None,
            name: ValueName::Ident(ivar),
        }) = lhs_kind
        {
            Ok(self.arena.alloc(
                Expr::SetInstVar {
                    name: ivar,
                    value: rhs,
                },
                span,
            ))
        } else {
            Err(self.syntax_err(
                "assignable record field, array/bigarray element, or instance variable before '<-'",
            ))
        }
    }

    /// Parses binary infix operators with precedence `>= min_prec` via Pratt climbing.
    ///
    /// # Arguments
    /// * `min_prec` - Minimum binding power to consume.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed operands.
    pub(crate) fn parse_pratt_expr(&mut self, min_prec: u8) -> OlangResult<ExprId> {
        let start = self.span();
        let mut lhs = self.parse_unary_or_app_expr()?;

        while let Some((prec, assoc, desc)) = classify_infix_token(self.peek()) {
            if prec < min_prec {
                break;
            }
            let op_span = self.bump().span;
            let next_min = match assoc {
                Assoc::Left => prec.saturating_add(1),
                Assoc::Right => prec,
            };
            let rhs = if self.is_open_rhs_keyword() {
                self.parse_no_seq_expr()?
            } else {
                self.parse_pratt_expr(next_min)?
            };
            let span = self.join_span(start);
            lhs = match desc {
                InfixDescriptor::Cons => self.arena.alloc(
                    Expr::Construct {
                        ctor: ConstructorHead::Cons(lhs, rhs),
                        arg: None,
                    },
                    span,
                ),
                InfixDescriptor::Symbolic(op) => {
                    let func = self.arena.alloc(
                        Expr::Ident(QualIdent {
                            module_path: None,
                            name: ValueName::Operator(op),
                        }),
                        op_span,
                    );
                    self.arena.alloc(
                        Expr::Apply {
                            func,
                            args: vec![
                                CallArg {
                                    label: ParamLabel::Nolabel,
                                    expr: lhs,
                                },
                                CallArg {
                                    label: ParamLabel::Nolabel,
                                    expr: rhs,
                                },
                            ],
                        },
                        span,
                    )
                }
                InfixDescriptor::Keyword(kw) => {
                    let func = self.arena.alloc(
                        Expr::Ident(QualIdent {
                            module_path: None,
                            name: ValueName::KeywordOp(kw),
                        }),
                        op_span,
                    );
                    self.arena.alloc(
                        Expr::Apply {
                            func,
                            args: vec![
                                CallArg {
                                    label: ParamLabel::Nolabel,
                                    expr: lhs,
                                },
                                CallArg {
                                    label: ParamLabel::Nolabel,
                                    expr: rhs,
                                },
                            ],
                        },
                        span,
                    )
                }
            };
        }
        Ok(lhs)
    }

    /// Checks whether the right-hand side of an infix operator begins with `let`, `match`, `try`, `fun`, `function`, or `if`.
    ///
    /// # Returns
    /// `true` if `self.peek()` is a block-structured expression keyword.
    fn is_open_rhs_keyword(&self) -> bool {
        matches!(
            self.peek(),
            TokenKind::Keyword(
                Keyword::Let
                    | Keyword::Fun
                    | Keyword::Function
                    | Keyword::Match
                    | Keyword::Try
                    | Keyword::If
            ) | TokenKind::LetOp(_)
        )
    }

    /// Parses unary negation/plus (`-`, `-.`, `+`, `+.`, `~-`, `~-.`, `~+`, `~+.`), `assert`, `lazy`, and function/constructor applications.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed operands.
    fn parse_unary_or_app_expr(&mut self) -> OlangResult<ExprId> {
        let start = self.span();
        if let Some(op_id) = self.peek_unary_sign_op() {
            let op_span = self.bump().span;
            let operand = self.parse_unary_or_app_expr()?;
            let func = self.arena.alloc(
                Expr::Ident(QualIdent {
                    module_path: None,
                    name: ValueName::Operator(op_id),
                }),
                op_span,
            );
            let span = self.join_span(start);
            return Ok(self.arena.alloc(
                Expr::Apply {
                    func,
                    args: vec![CallArg {
                        label: ParamLabel::Nolabel,
                        expr: operand,
                    }],
                },
                span,
            ));
        }

        if self.eat_kw(Keyword::Assert) {
            let ext = self.try_parse_percent_ext()?;
            let attrs = self.parse_item_at_attrs()?;
            let sub = self.parse_postfix_expr()?;
            let span = self.join_span(start);
            let assert_expr = self.arena.alloc(Expr::Assert(sub), span);
            return Ok(self.wrap_kw_ext_and_attrs(start, ext, attrs, assert_expr));
        }

        if self.eat_kw(Keyword::Lazy) {
            let ext = self.try_parse_percent_ext()?;
            let attrs = self.parse_item_at_attrs()?;
            let sub = self.parse_postfix_expr()?;
            let span = self.join_span(start);
            let lazy_expr = self.arena.alloc(Expr::Lazy(sub), span);
            return Ok(self.wrap_kw_ext_and_attrs(start, ext, attrs, lazy_expr));
        }

        let head = self.parse_postfix_expr()?;
        let head_kind = self.arena.get(head)?.kind.clone();

        if let Expr::Construct {
            ctor: ConstructorHead::Named(path),
            arg: None,
        } = head_kind
        {
            if self.is_simple_expr_start() {
                let arg = self.parse_postfix_expr()?;
                let span = self.join_span(start);
                return Ok(self.arena.alloc(
                    Expr::Construct {
                        ctor: ConstructorHead::Named(path),
                        arg: Some(arg),
                    },
                    span,
                ));
            }
            return Ok(head);
        }

        if let Expr::PolyVariant { tag, arg: None } = head_kind {
            if self.is_simple_expr_start() {
                let arg = self.parse_postfix_expr()?;
                let span = self.join_span(start);
                return Ok(self.arena.alloc(
                    Expr::PolyVariant {
                        tag,
                        arg: Some(arg),
                    },
                    span,
                ));
            }
            return Ok(head);
        }

        let mut args = Vec::new();
        while self.is_call_arg_start() {
            args.push(self.parse_call_arg()?);
        }
        if args.is_empty() {
            Ok(head)
        } else {
            let span = self.join_span(start);
            let mut app = self.arena.alloc(Expr::Apply { func: head, args }, span);
            while matches!(self.peek(), TokenKind::LBracketAt) {
                let attr = self.parse_attribute(AttrStyle::ItemAt)?;
                let a_span = self.join_span(start);
                app = self
                    .arena
                    .alloc(Expr::Attributed { expr: app, attr }, a_span);
            }
            Ok(app)
        }
    }

    /// Checks whether the current token is a binary sign token (`-`, `-.`, `+`, `+.`) acting as unary minus/plus.
    ///
    /// Canonicalizes `-` -> `"~-"`, `-.` -> `"~-."`, `+` -> `"~+"`, `+.` -> `"~+."` so unparsed output never
    /// collides with binary infix `-`/`+`. Explicit `~-`, `~-.`, `~+`, `~+.` tokens are [`TokenKind::PrefixOp`]s
    /// with `simple_expr` precedence (e.g. `ref ~-1` == `ref (~- 1)`).
    ///
    /// # Returns
    /// `Some(canonical_op)` if matched, or `None`.
    fn peek_unary_sign_op(&self) -> Option<OperatorIdent> {
        let TokenKind::InfixOp(op) = self.peek() else {
            return None;
        };
        let s = match op.as_str() {
            "-" => "~-",
            "-." => "~-.",
            "+" => "~+",
            "+." => "~+.",
            _ => return None,
        };
        OperatorIdent::new(s).ok()
    }

    /// Reports whether the current token can begin a call-site [`CallArg`] (`~lbl:e`, `?opt:e`, `~pun`, `?pun`, or `simple_expr`).
    ///
    /// # Returns
    /// `true` if a call argument starts at `self.pos`.
    pub(crate) fn is_call_arg_start(&self) -> bool {
        matches!(
            self.peek(),
            TokenKind::TildeLabel(_)
                | TokenKind::TildePun(_)
                | TokenKind::OptLabel(_)
                | TokenKind::OptPun(_)
        ) || self.is_simple_expr_start()
    }

    /// Parses one call-site [`CallArg`].
    ///
    /// # Returns
    /// Parsed [`CallArg`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed argument expressions.
    pub(crate) fn parse_call_arg(&mut self) -> OlangResult<CallArg> {
        if let TokenKind::TildeLabel(lbl) = self.peek().clone() {
            let _ = self.bump();
            let expr = self.parse_postfix_expr()?;
            return Ok(CallArg {
                label: ParamLabel::Labeled(lbl),
                expr,
            });
        }
        if let TokenKind::TildePun(lbl) = self.peek().clone() {
            let span = self.bump().span;
            let expr = self.alloc_pun_ident_expr(&lbl, span);
            return Ok(CallArg {
                label: ParamLabel::Labeled(lbl),
                expr,
            });
        }
        if let TokenKind::OptLabel(lbl) = self.peek().clone() {
            let _ = self.bump();
            let expr = self.parse_postfix_expr()?;
            return Ok(CallArg {
                label: ParamLabel::Optional(lbl),
                expr,
            });
        }
        if let TokenKind::OptPun(lbl) = self.peek().clone() {
            let span = self.bump().span;
            let expr = self.alloc_pun_ident_expr(&lbl, span);
            return Ok(CallArg {
                label: ParamLabel::Optional(lbl),
                expr,
            });
        }
        Ok(CallArg {
            label: ParamLabel::Nolabel,
            expr: self.parse_postfix_expr()?,
        })
    }

    /// Allocates an [`Expr::Ident`] for a punned `~lbl` or `?lbl` expression.
    ///
    /// # Arguments
    /// * `lbl` - Punned label.
    /// * `span` - Token span.
    ///
    /// # Returns
    /// Arena-allocated [`ExprId`].
    fn alloc_pun_ident_expr(
        &mut self,
        lbl: &LabelIdent,
        span: olang_types::span::SourceSpan,
    ) -> ExprId {
        let id = LowerIdent::from(lbl.clone());
        self.arena.alloc(
            Expr::Ident(QualIdent {
                module_path: None,
                name: ValueName::Ident(id),
            }),
            span,
        )
    }

    /// Reports whether the current token can begin an atomic/prefix `simple_expr`.
    ///
    /// # Returns
    /// `true` if `self.peek()` starts a `simple_expr`.
    pub(crate) fn is_simple_expr_start(&self) -> bool {
        matches!(
            self.peek(),
            TokenKind::PrefixOp(_)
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
                | TokenKind::LObjCopy
                | TokenKind::LBracketPercent
                | TokenKind::Keyword(
                    Keyword::True
                        | Keyword::False
                        | Keyword::Begin
                        | Keyword::New
                        | Keyword::Object,
                )
        )
    }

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
    fn parse_after_dot_postfix(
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
    fn parse_index_suffix(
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
    fn parse_atomic_expr(&mut self) -> OlangResult<ExprId> {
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
    fn parse_begin_expr(&mut self, start: olang_types::span::SourceSpan) -> OlangResult<ExprId> {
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
    fn try_parse_local_open_body(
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
    fn parse_upper_led_expr(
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
    fn parse_paren_expr(&mut self, start: olang_types::span::SourceSpan) -> OlangResult<ExprId> {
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
    fn parse_list_expr(&mut self, start: olang_types::span::SourceSpan) -> OlangResult<ExprId> {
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
    fn parse_array_expr(&mut self, start: olang_types::span::SourceSpan) -> OlangResult<ExprId> {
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
    fn parse_record_expr(&mut self, start: olang_types::span::SourceSpan) -> OlangResult<ExprId> {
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
    fn starts_with_record_field(&self) -> bool {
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
    fn parse_clone_object_expr(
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
    fn parse_extension_or_atomic_loc_expr(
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
    fn parse_class_field(&mut self) -> OlangResult<ClassField> {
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
