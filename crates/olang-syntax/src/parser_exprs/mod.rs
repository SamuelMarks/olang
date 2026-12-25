// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Expression (`Expr`), Pratt operator-precedence loop, and `let`/`match`/`try` control-flow parsers.

/// Primary atoms, postfix projections/indexing, records, lists/arrays, and object bodies.
mod atoms_and_postfix;

use crate::ast::{
    AttrPayload, AttrStyle, Attribute, CallArg, ConstructorHead, DirectionFlag, Expr, FunctionExpr,
    LetBinding, LetOpBinding, LocalDeclItem, MatchArm, MatchRhs, ParamLabel, Pattern, QualIdent,
    RecFlag, ValueName,
};
use crate::lexer::{Keyword, TokenKind};
use crate::parser::{Assoc, InfixDescriptor, Parser, classify_infix_token};
use olang_error::OlangResult;
use olang_types::compiler::{AttrName, ExprId, LabelIdent, LowerIdent, OperatorIdent};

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
    pub(super) fn is_seq_terminator(&self) -> bool {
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
    pub(super) fn parse_let_or_local_expr(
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
    pub(super) fn is_compound_pat_follow(&self) -> bool {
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
    pub(super) fn parse_letop_expr(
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
    pub(super) fn parse_letop_binding(&mut self) -> OlangResult<LetOpBinding> {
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
    pub(super) fn parse_fun_expr(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<ExprId> {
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
    pub(super) fn parse_function_cases_expr(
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
    pub(super) fn parse_match_expr(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<ExprId> {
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
    pub(super) fn parse_try_expr(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<ExprId> {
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
    pub(super) fn parse_single_match_arm(&mut self) -> OlangResult<MatchArm> {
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
    pub(super) fn parse_if_expr(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<ExprId> {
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
    pub(super) fn parse_while_expr(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<ExprId> {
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
    pub(super) fn parse_for_expr(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<ExprId> {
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
    pub(super) fn parse_tuple_expr_slot(&mut self) -> OlangResult<(Option<LabelIdent>, ExprId)> {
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
    pub(super) fn build_left_arrow_assign(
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
    pub(super) fn is_open_rhs_keyword(&self) -> bool {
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
    pub(super) fn parse_unary_or_app_expr(&mut self) -> OlangResult<ExprId> {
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
    pub(super) fn peek_unary_sign_op(&self) -> Option<OperatorIdent> {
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
    pub(super) fn alloc_pun_ident_expr(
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
}
