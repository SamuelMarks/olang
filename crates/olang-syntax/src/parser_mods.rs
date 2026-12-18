// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Module, signature, class, structure-item, and signature-item parser methods.

use olang_error::OlangResult;
use olang_types::compiler::{
    AttrName, ClassExprId, ClassTypeId, LabelIdent, ModExprId, ModTypeId, SigItemId, StructItemId,
    TypeExprId,
};

use crate::{
    ast::{
        AttrPayload, AttrStyle, ClassDecl, ClassExpr, ClassSigField, ClassType, ClassTypeDecl,
        Constant, Expr, FunctorParam, LocalDeclItem, ModExpr, ModType, ModuleBinding, ParamLabel,
        RecFlag, RecModuleBinding, SigItem, StructItem, TypeExpr, TypeParam, VirtualFlag,
    },
    lexer::{Keyword, TokenKind},
    parser::Parser,
};

impl Parser {
    /// Parses a module expression (`ModExpr`: `struct`, `functor`, `(val e)`, `(me : mt)`, paths, and applications).
    ///
    /// # Returns
    /// Arena-allocated [`ModExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed module expressions.
    pub(crate) fn parse_mod_expr(&mut self) -> OlangResult<ModExprId> {
        let start = self.span();
        if self.eat_kw(Keyword::Functor) {
            let mut params = vec![self.parse_functor_param()?];
            while matches!(self.peek(), TokenKind::LParen) {
                params.push(self.parse_functor_param()?);
            }
            let _ = self.expect_if(|k| matches!(k, TokenKind::Arrow), "'->' in functor")?;
            let mut body = self.parse_mod_expr()?;
            let span = self.join_span(start);
            for param in params.into_iter().rev() {
                body = self.arena.alloc(ModExpr::Functor { param, body }, span);
            }
            return Ok(body);
        }

        let mut base = self.parse_mod_expr_atom()?;
        while matches!(self.peek(), TokenKind::LParen) {
            let _ = self.bump();
            let arg = if self.eat_if(|k| matches!(k, TokenKind::RParen)) {
                None
            } else {
                let a = self.parse_mod_expr()?;
                let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
                Some(a)
            };
            let span = self.join_span(start);
            base = self
                .arena
                .alloc(ModExpr::Apply { functor: base, arg }, span);
        }
        Ok(base)
    }

    /// Parses an atomic module expression (`struct ... end`, `(val ...)`, `(me [: mt])`, or `ModPath`).
    ///
    /// # Returns
    /// Arena-allocated [`ModExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on unrecognized module expression atoms.
    fn parse_mod_expr_atom(&mut self) -> OlangResult<ModExprId> {
        let start = self.span();
        if matches!(self.peek(), TokenKind::LBracketPercent) {
            let _ = self.bump();
            let name = self.parse_attr_name()?;
            let payload = self.parse_attr_payload_and_close()?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(ModExpr::Extension { name, payload }, span));
        }

        if self.eat_kw(Keyword::Struct) {
            let items = self.parse_struct_items_until(true)?;
            let _ = self.expect_kw(Keyword::End)?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(ModExpr::Struct(items), span));
        }

        if matches!(self.peek(), TokenKind::LParen) {
            let _ = self.bump();
            if self.eat_kw(Keyword::Val) {
                let expr = self.parse_expr()?;
                let sig_ty = if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
                    Some(self.parse_package_type()?)
                } else {
                    None
                };
                let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
                let span = self.join_span(start);
                return Ok(self.arena.alloc(ModExpr::Unpack { expr, sig_ty }, span));
            }
            let inner = self.parse_mod_expr()?;
            let out = if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
                let sig_ty = self.parse_mod_type()?;
                let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
                let span = self.join_span(start);
                self.arena.alloc(
                    ModExpr::Constraint {
                        expr: inner,
                        sig_ty,
                    },
                    span,
                )
            } else {
                let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
                inner
            };
            return Ok(out);
        }

        let path = self.parse_mod_path(false)?;
        let span = self.join_span(start);
        Ok(self.arena.alloc(ModExpr::Path(path), span))
    }

    /// Parses one [`FunctorParam`]: generative `()` or applicative `(X : S)` / `(_ : S)`.
    ///
    /// # Returns
    /// Parsed [`FunctorParam`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed functor parameters.
    pub(crate) fn parse_functor_param(&mut self) -> OlangResult<FunctorParam> {
        let _ = self.expect_if(|k| matches!(k, TokenKind::LParen), "'('")?;
        if self.eat_if(|k| matches!(k, TokenKind::RParen)) {
            return Ok(FunctorParam::Unit);
        }
        let name = if self.eat_if(|k| matches!(k, TokenKind::Underscore)) {
            None
        } else {
            Some(self.expect_upper()?)
        };
        let _ = self.expect_if(|k| matches!(k, TokenKind::Colon), "':'")?;
        let sig_ty = self.parse_mod_type()?;
        let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
        Ok(FunctorParam::Named { name, sig_ty })
    }

    /// Parses a module signature (`ModType`: `sig`, `functor`, `module type of`, `with`, `->`, and paths).
    ///
    /// # Returns
    /// Arena-allocated [`ModTypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed module types.
    pub(crate) fn parse_mod_type(&mut self) -> OlangResult<ModTypeId> {
        let start = self.span();
        if self.eat_kw(Keyword::Functor) {
            let mut params = vec![self.parse_functor_param()?];
            while matches!(self.peek(), TokenKind::LParen) {
                params.push(self.parse_functor_param()?);
            }
            let _ = self.expect_if(|k| matches!(k, TokenKind::Arrow), "'->' in functor type")?;
            let mut result = self.parse_mod_type()?;
            let span = self.join_span(start);
            for param in params.into_iter().rev() {
                result = self.arena.alloc(ModType::Functor { param, result }, span);
            }
            return Ok(result);
        }

        if matches!(self.peek(), TokenKind::LParen) && self.is_named_functor_sig_prefix() {
            let param = self.parse_functor_param()?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::Arrow), "'->'")?;
            let result = self.parse_mod_type()?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(ModType::Functor { param, result }, span));
        }

        let mut lhs = self.parse_mod_type_with()?;
        if self.eat_if(|k| matches!(k, TokenKind::Arrow)) {
            let result = self.parse_mod_type()?;
            let span = self.join_span(start);
            lhs = self.arena.alloc(
                ModType::Functor {
                    param: FunctorParam::Named {
                        name: None,
                        sig_ty: lhs,
                    },
                    result,
                },
                span,
            );
        }
        Ok(lhs)
    }

    /// Checks whether `(` starts an explicit `(X : S)` or `()` functor signature prefix.
    ///
    /// # Returns
    /// `true` if `peek_at(1)` is `)` or `(Upper | _) : ...`.
    fn is_named_functor_sig_prefix(&self) -> bool {
        matches!(self.peek_at(1), TokenKind::RParen)
            || (matches!(self.peek_at(1), TokenKind::Upper(_) | TokenKind::Underscore)
                && matches!(self.peek_at(2), TokenKind::Colon))
    }

    /// Parses `atom_mod_type [with c1 and c2 ...]`.
    ///
    /// # Returns
    /// Arena-allocated [`ModTypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed `with` constraints.
    fn parse_mod_type_with(&mut self) -> OlangResult<ModTypeId> {
        let start = self.span();
        let mut base = self.parse_mod_type_atom()?;
        while self.eat_kw(Keyword::With) {
            let mut constraints = vec![self.parse_with_constraint()?];
            while self.eat_kw(Keyword::And) {
                constraints.push(self.parse_with_constraint()?);
            }
            let span = self.join_span(start);
            base = self.arena.alloc(ModType::With { base, constraints }, span);
        }
        Ok(base)
    }

    /// Parses an atomic module signature (`sig ... end`, `module type of ...`, `(mt)`, or `ModTypePath`).
    ///
    /// # Returns
    /// Arena-allocated [`ModTypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on unrecognized module-type atoms.
    fn parse_mod_type_atom(&mut self) -> OlangResult<ModTypeId> {
        let start = self.span();
        if matches!(self.peek(), TokenKind::LBracketPercent) {
            let _ = self.bump();
            let name = self.parse_attr_name()?;
            let payload = self.parse_attr_payload_and_close()?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(ModType::Extension { name, payload }, span));
        }
        if self.eat_kw(Keyword::Sig) {
            let items = self.parse_sig_items_until(true)?;
            let _ = self.expect_kw(Keyword::End)?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(ModType::Sig(items), span));
        }
        if self.eat_kw(Keyword::Module) {
            let _ = self.expect_kw(Keyword::Type)?;
            let _ = self.expect_kw(Keyword::Of)?;
            let me = self.parse_mod_expr()?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(ModType::ModuleTypeOf(me), span));
        }
        if self.eat_if(|k| matches!(k, TokenKind::LParen)) {
            let prev = self.in_mod_binding_sig;
            self.in_mod_binding_sig = false;
            let inner = self.parse_mod_type();
            self.in_mod_binding_sig = prev;
            let inner = inner?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
            return Ok(inner);
        }
        let path = self.parse_mod_type_path()?;
        let span = self.join_span(start);
        Ok(self.arena.alloc(ModType::Path(path), span))
    }

    /// Parses a [`ClassExpr`] (`object ... end`, `fun ... ->`, `let ... in`, `[t1] c args`, `(ce : ct)`).
    ///
    /// # Returns
    /// Arena-allocated [`ClassExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed class expressions.
    pub(crate) fn parse_class_expr(&mut self) -> OlangResult<ClassExprId> {
        let start = self.span();
        if self.eat_kw(Keyword::Let) {
            let rec_flag = if self.eat_kw(Keyword::Rec) {
                RecFlag::Recursive
            } else {
                RecFlag::NonRecursive
            };
            let mut bindings = vec![self.parse_let_binding()?];
            while self.eat_kw(Keyword::And) {
                bindings.push(self.parse_let_binding()?);
            }
            let _ = self.expect_kw(Keyword::In)?;
            let body = self.parse_class_expr()?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(
                ClassExpr::Let {
                    rec_flag,
                    bindings,
                    body,
                },
                span,
            ));
        }
        if self.eat_kw(Keyword::Fun) {
            let param = self.parse_func_param()?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::Arrow), "'->'")?;
            let body = self.parse_class_expr()?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(ClassExpr::Fun { param, body }, span));
        }

        let base = self.parse_class_expr_atom()?;
        let mut args = Vec::new();
        while self.is_call_arg_start() {
            args.push(self.parse_call_arg()?);
        }
        if args.is_empty() {
            Ok(base)
        } else {
            let span = self.join_span(start);
            Ok(self.arena.alloc(
                ClassExpr::Apply {
                    class_expr: base,
                    args,
                },
                span,
            ))
        }
    }

    /// Parses an atomic [`ClassExpr`] (`object ... end`, `(ce [: ct])`, or `[t1, t2] class_path`).
    ///
    /// # Returns
    /// Arena-allocated [`ClassExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed atomic class expressions.
    fn parse_class_expr_atom(&mut self) -> OlangResult<ClassExprId> {
        let start = self.span();
        if matches!(self.peek(), TokenKind::LBracketPercent) {
            let _ = self.bump();
            let name = self.parse_attr_name()?;
            let payload = self.parse_attr_payload_and_close()?;
            let span = self.join_span(start);
            return Ok(self
                .arena
                .alloc(ClassExpr::Extension { name, payload }, span));
        }
        if self.eat_kw(Keyword::Object) {
            let body = self.parse_object_body_until_end()?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(ClassExpr::Structure(body), span));
        }
        if self.eat_if(|k| matches!(k, TokenKind::LParen)) {
            let inner = self.parse_class_expr()?;
            let out = if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
                let class_ty = self.parse_class_type()?;
                let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
                let span = self.join_span(start);
                self.arena.alloc(
                    ClassExpr::Constraint {
                        class_expr: inner,
                        class_ty,
                    },
                    span,
                )
            } else {
                let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
                inner
            };
            return Ok(out);
        }
        let args = self.parse_bracket_type_args()?;
        let path = self.parse_qual_lower(false)?;
        let span = self.join_span(start);
        Ok(self.arena.alloc(ClassExpr::Path { args, path }, span))
    }

    /// Parses optional `[t1, t2]` bracketed class type arguments.
    ///
    /// # Returns
    /// Vector of [`TypeExprId`]s (empty when `[` is absent).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on missing `]`.
    fn parse_bracket_type_args(&mut self) -> OlangResult<Vec<TypeExprId>> {
        if !self.eat_if(|k| matches!(k, TokenKind::LBracket)) {
            return Ok(Vec::new());
        }
        let mut args = vec![self.parse_type_expr()?];
        while self.eat_if(|k| matches!(k, TokenKind::Comma)) {
            args.push(self.parse_type_expr()?);
        }
        let _ = self.expect_if(|k| matches!(k, TokenKind::RBracket), "']'")?;
        Ok(args)
    }

    /// Parses optional `[ 'a, +'b ]` formal class type parameters.
    ///
    /// # Returns
    /// Vector of [`TypeParam`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed class type parameters.
    fn parse_bracket_type_params(&mut self) -> OlangResult<Vec<TypeParam>> {
        if !self.eat_if(|k| matches!(k, TokenKind::LBracket)) {
            return Ok(Vec::new());
        }
        let mut params = vec![self.parse_single_type_param()?];
        while self.eat_if(|k| matches!(k, TokenKind::Comma)) {
            params.push(self.parse_single_type_param()?);
        }
        let _ = self.expect_if(|k| matches!(k, TokenKind::RBracket), "']'")?;
        Ok(params)
    }

    /// Parses a [`ClassType`] (`object ... end`, `[lbl:]ty -> ct`, or `[t1] ct_path`).
    ///
    /// # Returns
    /// Arena-allocated [`ClassTypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed class signatures.
    pub(crate) fn parse_class_type(&mut self) -> OlangResult<ClassTypeId> {
        let start = self.span();
        if matches!(self.peek(), TokenKind::LBracketPercent) {
            let _ = self.bump();
            let name = self.parse_attr_name()?;
            let payload = self.parse_attr_payload_and_close()?;
            let ext_span = self.join_span(start);
            if self.eat_if(|k| matches!(k, TokenKind::Arrow)) {
                let domain = self
                    .arena
                    .alloc(TypeExpr::Extension { name, payload }, ext_span);
                let codomain = self.parse_class_type()?;
                let span = self.join_span(start);
                return Ok(self.arena.alloc(
                    ClassType::Arrow {
                        label: ParamLabel::Nolabel,
                        domain,
                        codomain,
                    },
                    span,
                ));
            }
            return Ok(self
                .arena
                .alloc(ClassType::Extension { name, payload }, ext_span));
        }
        if self.eat_kw(Keyword::Object) {
            let self_ty = if self.eat_if(|k| matches!(k, TokenKind::LParen)) {
                let ty = self.parse_type_expr()?;
                let _ = self.expect_if(|k| matches!(k, TokenKind::RParen), "')'")?;
                Some(ty)
            } else {
                None
            };
            let mut fields = Vec::new();
            while !self.eat_kw(Keyword::End) {
                fields.push(self.parse_class_sig_field()?);
            }
            let span = self.join_span(start);
            return Ok(self
                .arena
                .alloc(ClassType::Signature { self_ty, fields }, span));
        }

        if let Some(label) = self.try_eat_arrow_label_prefix() {
            let domain = self.parse_type_no_arrow()?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::Arrow), "'->'")?;
            let codomain = self.parse_class_type()?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(
                ClassType::Arrow {
                    label,
                    domain,
                    codomain,
                },
                span,
            ));
        }

        if let TokenKind::Lower(id) = self.peek().clone()
            && matches!(self.peek_at(1), TokenKind::Colon)
        {
            let lbl = LabelIdent::from(id);
            let _ = self.bump();
            let _ = self.bump();
            let domain = self.parse_type_no_arrow()?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::Arrow), "'->'")?;
            let codomain = self.parse_class_type()?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(
                ClassType::Arrow {
                    label: ParamLabel::Labeled(lbl),
                    domain,
                    codomain,
                },
                span,
            ));
        }

        if matches!(self.peek(), TokenKind::LBracket)
            || (matches!(self.peek(), TokenKind::Lower(_) | TokenKind::Upper(_))
                && !self.looks_like_class_arrow_domain())
        {
            let args = self.parse_bracket_type_args()?;
            let path = self.parse_qual_lower(false)?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc(ClassType::Path { args, path }, span));
        }

        let domain = self.parse_type_no_arrow()?;
        let _ = self.expect_if(|k| matches!(k, TokenKind::Arrow), "'->' in class type")?;
        let codomain = self.parse_class_type()?;
        let span = self.join_span(start);
        Ok(self.arena.alloc(
            ClassType::Arrow {
                label: ParamLabel::Nolabel,
                domain,
                codomain,
            },
            span,
        ))
    }

    /// Checks whether an unbracketed path at the start of `ClassType` is followed by `*` or `->` (making it a value domain type).
    ///
    /// # Returns
    /// `true` if a `->` or `*` type operator immediately follows the simple path.
    fn looks_like_class_arrow_domain(&self) -> bool {
        let mut idx: usize = 0;
        while matches!(self.peek_at(idx), TokenKind::Upper(_))
            && matches!(self.peek_at(idx.saturating_add(1)), TokenKind::Dot)
        {
            idx = idx.saturating_add(2);
        }
        if matches!(self.peek_at(idx), TokenKind::Lower(_)) {
            let after = self.peek_at(idx.saturating_add(1));
            matches!(after, TokenKind::Arrow | TokenKind::Lower(_))
                || matches!(after, TokenKind::InfixOp(op) if op.as_str() == "*")
        } else {
            false
        }
    }

    /// Parses one [`ClassSigField`] inside `class type ... = object ... end` (supporting `[@@@...]`, `[%%...]`, and `[@@...]`).
    ///
    /// # Returns
    /// Parsed [`ClassSigField`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed class signature items.
    fn parse_class_sig_field(&mut self) -> OlangResult<ClassSigField> {
        if matches!(self.peek(), TokenKind::LBracketAtAtAt) {
            let attr = self.parse_attribute(AttrStyle::FloatingAtAtAt)?;
            return Ok(ClassSigField::FloatingAttr(attr));
        }
        let base_field = if matches!(self.peek(), TokenKind::LBracketPercentPercent) {
            let _ = self.bump();
            let name = self.parse_attr_name()?;
            let payload = self.parse_attr_payload_and_close()?;
            ClassSigField::Extension { name, payload }
        } else if self.eat_kw(Keyword::Inherit) {
            ClassSigField::Inherit(self.parse_class_type()?)
        } else if self.eat_kw(Keyword::Val) {
            let (mutable_flag, virtual_flag) = self.parse_mut_virt_flags();
            let name = self.expect_lower()?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::Colon), "':'")?;
            let ty = self.parse_poly_or_type_expr()?;
            ClassSigField::Val {
                mutable_flag,
                virtual_flag,
                name,
                ty,
            }
        } else if self.eat_kw(Keyword::Method) {
            let (private_flag, virtual_flag) = self.parse_priv_virt_flags();
            let name = self.expect_lower()?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::Colon), "':'")?;
            let ty = self.parse_poly_or_type_expr()?;
            ClassSigField::Method {
                private_flag,
                virtual_flag,
                name,
                ty,
            }
        } else if self.eat_kw(Keyword::Constraint) {
            let t1 = self.parse_type_expr()?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::Equal), "'='")?;
            let t2 = self.parse_type_expr()?;
            ClassSigField::Constraint(t1, t2)
        } else {
            return Err(self.syntax_err(
                "class signature field ('inherit', 'val', 'method', 'constraint', '[@@@...]', or '[%%...]')",
            ));
        };
        let attrs = self.parse_decl_atat_attrs()?;
        if attrs.is_empty() {
            Ok(base_field)
        } else {
            Ok(ClassSigField::Attributed {
                field: Box::new(base_field),
                attrs,
            })
        }
    }

    /// Parses `class [virtual] ['a] name params [: ct] = ce [and ...]` declarations after `class`.
    ///
    /// # Returns
    /// Non-empty vector of [`ClassDecl`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed class declarations.
    pub(crate) fn parse_class_decls(&mut self) -> OlangResult<Vec<ClassDecl>> {
        let mut decls = vec![self.parse_single_class_decl()?];
        while self.eat_kw(Keyword::And) {
            decls.push(self.parse_single_class_decl()?);
        }
        Ok(decls)
    }

    /// Parses one [`ClassDecl`].
    ///
    /// # Returns
    /// Parsed [`ClassDecl`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on missing `=` or malformed body.
    fn parse_single_class_decl(&mut self) -> OlangResult<ClassDecl> {
        let start = self.span();
        let virtual_flag = if self.eat_kw(Keyword::Virtual) {
            VirtualFlag::Virtual
        } else {
            VirtualFlag::Concrete
        };
        let params = self.parse_bracket_type_params()?;
        let name = self.expect_lower()?;
        let mut term_params = Vec::new();
        while self.is_func_param_start() {
            term_params.push(self.parse_func_param()?);
        }
        let sig_ty = if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
            Some(self.parse_class_type()?)
        } else {
            None
        };
        let _ = self.expect_if(
            |k| matches!(k, TokenKind::Equal),
            "'=' in class declaration",
        )?;
        let body = self.parse_class_expr()?;
        let attrs = self.parse_decl_atat_attrs()?;
        let span = self.join_span(start);
        Ok(ClassDecl {
            virtual_flag,
            params,
            name,
            term_params,
            sig_ty,
            body,
            attrs,
            span,
        })
    }

    /// Parses `[virtual] ['a] name (= | :) class_type [and ...]` declarations.
    ///
    /// # Arguments
    /// * `expect_eq` - `true` for `=` (`class type`), `false` for `:` (`.mli` `class`).
    ///
    /// # Returns
    /// Non-empty vector of [`ClassTypeDecl`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed class-type declarations.
    pub(crate) fn parse_class_type_decls(
        &mut self,
        expect_eq: bool,
    ) -> OlangResult<Vec<ClassTypeDecl>> {
        let mut decls = vec![self.parse_single_class_type_decl(expect_eq)?];
        while self.eat_kw(Keyword::And) {
            decls.push(self.parse_single_class_type_decl(expect_eq)?);
        }
        Ok(decls)
    }

    /// Parses one [`ClassTypeDecl`].
    ///
    /// # Arguments
    /// * `expect_eq` - `true` for `=` (`class type`), `false` for `:` (`.mli` `class`).
    ///
    /// # Returns
    /// Parsed [`ClassTypeDecl`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on missing separator or invalid class type.
    fn parse_single_class_type_decl(&mut self, expect_eq: bool) -> OlangResult<ClassTypeDecl> {
        let start = self.span();
        let virtual_flag = if self.eat_kw(Keyword::Virtual) {
            VirtualFlag::Virtual
        } else {
            VirtualFlag::Concrete
        };
        let params = self.parse_bracket_type_params()?;
        let name = self.expect_lower()?;
        if expect_eq {
            let _ = self.expect_if(|k| matches!(k, TokenKind::Equal), "'='")?;
        } else {
            let _ = self.expect_if(|k| matches!(k, TokenKind::Colon), "':'")?;
        }
        let body = self.parse_class_type()?;
        let attrs = self.parse_decl_atat_attrs()?;
        let span = self.join_span(start);
        Ok(ClassTypeDecl {
            virtual_flag,
            params,
            name,
            body,
            attrs,
            span,
        })
    }

    /// Parses `(Name | _) (FunctorParam)* [: Sig] = ModExpr [@@attrs]` after `module`.
    ///
    /// # Arguments
    /// * `start` - Span of `module`.
    ///
    /// # Returns
    /// Parsed [`ModuleBinding`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed module bindings.
    pub(crate) fn parse_module_binding_after_kw(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<ModuleBinding> {
        let mut attrs = self.parse_post_kw_decl_attrs()?;
        let name = if self.eat_if(|k| matches!(k, TokenKind::Underscore)) {
            None
        } else {
            Some(self.expect_upper()?)
        };
        let mut params = Vec::new();
        while matches!(self.peek(), TokenKind::LParen) {
            params.push(self.parse_functor_param()?);
        }
        let sig_ty = if self.eat_if(|k| matches!(k, TokenKind::Colon)) {
            Some(self.parse_mod_type_before_binding_eq()?)
        } else {
            None
        };
        let _ = self.expect_if(|k| matches!(k, TokenKind::Equal), "'=' in module binding")?;
        let expr = self.parse_mod_expr()?;
        attrs.extend(self.parse_decl_atat_attrs()?);
        let span = self.join_span(start);
        Ok(ModuleBinding {
            name,
            params,
            sig_ty,
            expr,
            attrs,
            span,
        })
    }

    /// Parses structure items inside `[%ext ...]` / `[%%ext ...]` up to `]`.
    ///
    /// # Returns
    /// Ordered vector of [`StructItemId`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed structure items.
    pub(crate) fn parse_struct_items_until_rbracket(&mut self) -> OlangResult<Vec<StructItemId>> {
        let mut items = Vec::new();
        loop {
            while self.eat_if(|k| matches!(k, TokenKind::SemiSemi)) {}
            if matches!(self.peek(), TokenKind::Eof | TokenKind::RBracket) {
                break;
            }
            items.push(self.parse_struct_item()?);
        }
        Ok(items)
    }

    /// Parses signature items inside `[%ext: ...]` / `[%%ext: ...]` up to `]`.
    ///
    /// # Returns
    /// Ordered vector of [`SigItemId`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed signature items.
    pub(crate) fn parse_sig_items_until_rbracket(&mut self) -> OlangResult<Vec<SigItemId>> {
        let mut items = Vec::new();
        loop {
            while self.eat_if(|k| matches!(k, TokenKind::SemiSemi)) {}
            if matches!(self.peek(), TokenKind::Eof | TokenKind::RBracket) {
                break;
            }
            items.push(self.parse_sig_item()?);
        }
        Ok(items)
    }

    /// Wraps `item_id` in [`StructItem::Extension`] with [`AttrPayload::Structure`] when `ext_name` is `Some`.
    ///
    /// # Arguments
    /// * `span` - Full item span.
    /// * `ext_name` - Optional `%ext` extension identifier.
    /// * `item_id` - Inner [`StructItemId`].
    ///
    /// # Returns
    /// Wrapped or original [`StructItemId`].
    fn wrap_struct_item_ext(
        &mut self,
        span: olang_types::span::SourceSpan,
        ext_name: Option<AttrName>,
        item_id: StructItemId,
    ) -> StructItemId {
        if let Some(name) = ext_name {
            self.arena.alloc(
                StructItem::Extension {
                    name,
                    payload: AttrPayload::Structure(vec![item_id]),
                },
                span,
            )
        } else {
            item_id
        }
    }

    /// Wraps `item_id` in [`SigItem::Extension`] with [`AttrPayload::Signature`] when `ext_name` is `Some`.
    ///
    /// # Arguments
    /// * `span` - Full item span.
    /// * `ext_name` - Optional `%ext` extension identifier.
    /// * `item_id` - Inner [`SigItemId`].
    ///
    /// # Returns
    /// Wrapped or original [`SigItemId`].
    fn wrap_sig_item_ext(
        &mut self,
        span: olang_types::span::SourceSpan,
        ext_name: Option<AttrName>,
        item_id: SigItemId,
    ) -> SigItemId {
        if let Some(name) = ext_name {
            self.arena.alloc(
                SigItem::Extension {
                    name,
                    payload: AttrPayload::Signature(vec![item_id]),
                },
                span,
            )
        } else {
            item_id
        }
    }

    /// Parses a sequence of [`StructItem`]s until `Eof` (when `!stop_at_end`) or `end` (when `stop_at_end`).
    ///
    /// # Arguments
    /// * `stop_at_end` - `true` inside `struct ... end`, `false` at `.ml` file root.
    ///
    /// # Returns
    /// Ordered vector of [`StructItemId`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed structure items.
    pub(crate) fn parse_struct_items_until(
        &mut self,
        stop_at_end: bool,
    ) -> OlangResult<Vec<StructItemId>> {
        let mut items = Vec::new();
        loop {
            while self.eat_if(|k| matches!(k, TokenKind::SemiSemi)) {}
            if matches!(self.peek(), TokenKind::Eof) || (stop_at_end && self.at_kw(Keyword::End)) {
                break;
            }
            items.push(self.parse_struct_item()?);
        }
        Ok(items)
    }

    /// Parses a single [`StructItem`] and allocates it into `self.arena`.
    ///
    /// # Returns
    /// Arena-allocated [`StructItemId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed structure items.
    fn parse_struct_item(&mut self) -> OlangResult<StructItemId> {
        let start = self.span();
        if matches!(self.peek(), TokenKind::LBracketAtAtAt) {
            let attr = self.parse_attribute(AttrStyle::FloatingAtAtAt)?;
            let span = attr.span;
            return Ok(self.arena.alloc(StructItem::FloatingAttr(attr), span));
        }

        if matches!(self.peek(), TokenKind::LBracketPercentPercent) {
            let _ = self.bump();
            let name = self.parse_attr_name()?;
            let payload = self.parse_attr_payload_and_close()?;
            let attrs = self.parse_decl_atat_attrs()?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc_with_attrs(
                StructItem::Extension { name, payload },
                span,
                attrs,
            ));
        }

        if self.eat_kw(Keyword::Type) {
            let ext_name = self.try_parse_percent_ext()?;
            let res = self.parse_type_or_extension(start)?;
            let span = self.join_span(start);
            let item = match res {
                Ok(ext) => self.arena.alloc(StructItem::TypeExt(ext), span),
                Err((rec_flag, decls)) => {
                    self.arena.alloc(StructItem::Type { rec_flag, decls }, span)
                }
            };
            return Ok(self.wrap_struct_item_ext(span, ext_name, item));
        }

        if self.eat_kw(Keyword::Exception) {
            let ext_name = self.try_parse_percent_ext()?;
            let decl = self.parse_exception_decl(start)?;
            let span = decl.span;
            let item = self.arena.alloc(StructItem::Exception(decl), span);
            return Ok(self.wrap_struct_item_ext(span, ext_name, item));
        }

        if self.eat_kw(Keyword::External) {
            let ext_name = self.try_parse_percent_ext()?;
            let decl = self.parse_external_decl(start)?;
            let span = decl.span;
            let item = self.arena.alloc(StructItem::External(decl), span);
            return Ok(self.wrap_struct_item_ext(span, ext_name, item));
        }

        if self.eat_kw(Keyword::Open) {
            let ext_name = self.try_parse_percent_ext()?;
            let override_flag = self.eat_bang_override();
            let expr = self.parse_mod_expr()?;
            let attrs = self.parse_decl_atat_attrs()?;
            let span = self.join_span(start);
            let item = self.arena.alloc_with_attrs(
                StructItem::Open {
                    override_flag,
                    expr,
                },
                span,
                attrs,
            );
            return Ok(self.wrap_struct_item_ext(span, ext_name, item));
        }

        if self.eat_kw(Keyword::Include) {
            let ext_name = self.try_parse_percent_ext()?;
            let expr = self.parse_mod_expr()?;
            let attrs = self.parse_decl_atat_attrs()?;
            let span = self.join_span(start);
            let item = self
                .arena
                .alloc_with_attrs(StructItem::Include(expr), span, attrs);
            return Ok(self.wrap_struct_item_ext(span, ext_name, item));
        }

        if self.eat_kw(Keyword::Class) {
            let ext_name = self.try_parse_percent_ext()?;
            if self.eat_kw(Keyword::Type) {
                let cts = self.parse_class_type_decls(true)?;
                let span = self.join_span(start);
                let item = self.arena.alloc(StructItem::ClassType(cts), span);
                return Ok(self.wrap_struct_item_ext(span, ext_name, item));
            }
            let cds = self.parse_class_decls()?;
            let span = self.join_span(start);
            let item = self.arena.alloc(StructItem::Class(cds), span);
            return Ok(self.wrap_struct_item_ext(span, ext_name, item));
        }

        if self.eat_kw(Keyword::Module) {
            return self.parse_module_struct_item(start);
        }

        if self.eat_kw(Keyword::Let) {
            return self.parse_let_struct_item(start);
        }

        let expr = self.parse_expr()?;
        let attrs = self.parse_decl_atat_attrs()?;
        let span = self.join_span(start);
        Ok(self
            .arena
            .alloc_with_attrs(StructItem::Eval(expr), span, attrs))
    }

    /// Parses `module [%ext] [@attr] [type | rec] ...` as a [`StructItemId`].
    ///
    /// # Arguments
    /// * `start` - Span of `module`.
    ///
    /// # Returns
    /// Arena-allocated [`StructItemId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed module items.
    fn parse_module_struct_item(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<StructItemId> {
        let ext_name = self.try_parse_percent_ext()?;
        let mut lead_attrs = self.parse_post_kw_decl_attrs()?;
        if self.eat_kw(Keyword::Type) {
            lead_attrs.extend(self.parse_post_kw_decl_attrs()?);
            let name = self.parse_mod_type_name()?;
            let sig_ty = if self.eat_if(|k| matches!(k, TokenKind::Equal)) {
                Some(self.parse_mod_type()?)
            } else {
                None
            };
            lead_attrs.extend(self.parse_decl_atat_attrs()?);
            let span = self.join_span(start);
            if let Some(ext) = ext_name {
                let unit_body = self.arena.alloc(Expr::Constant(Constant::Unit), span);
                let inner = self.arena.alloc(
                    Expr::LetLocalItem {
                        item: Box::new(LocalDeclItem::ModuleType { name, sig_ty }),
                        body: unit_body,
                    },
                    span,
                );
                return Ok(self.arena.alloc_with_attrs(
                    StructItem::Extension {
                        name: ext,
                        payload: AttrPayload::Expr(inner),
                    },
                    span,
                    lead_attrs,
                ));
            }
            return Ok(self.arena.alloc_with_attrs(
                StructItem::ModuleType { name, sig_ty },
                span,
                lead_attrs,
            ));
        }
        if self.eat_kw(Keyword::Rec) {
            lead_attrs.extend(self.parse_post_kw_decl_attrs()?);
            let mut first_rec = self.parse_rec_module_binding()?;
            lead_attrs.append(&mut first_rec.attrs);
            first_rec.attrs = lead_attrs;
            let mut recs = vec![first_rec];
            while self.eat_kw(Keyword::And) {
                recs.push(self.parse_rec_module_binding()?);
            }
            let span = self.join_span(start);
            let rec_item = self.arena.alloc(StructItem::RecModule(recs), span);
            return Ok(self.wrap_struct_item_ext(span, ext_name, rec_item));
        }
        let mut mb = self.parse_module_binding_after_kw(start)?;
        lead_attrs.append(&mut mb.attrs);
        mb.attrs = lead_attrs;
        let span = mb.span;
        if let Some(ext) = ext_name {
            let unit_body = self.arena.alloc(Expr::Constant(Constant::Unit), span);
            let inner = self.arena.alloc(
                Expr::LetLocalItem {
                    item: Box::new(LocalDeclItem::Module(mb)),
                    body: unit_body,
                },
                span,
            );
            return Ok(self.arena.alloc(
                StructItem::Extension {
                    name: ext,
                    payload: AttrPayload::Expr(inner),
                },
                span,
            ));
        }
        Ok(self.arena.alloc(StructItem::Module(mb), span))
    }

    /// Parses `let [%ext] ...` at structure level into [`StructItem::Value`], [`StructItem::Extension`], or [`StructItem::Eval`] (when `in` follows).
    ///
    /// # Arguments
    /// * `start` - Span of `let`.
    ///
    /// # Returns
    /// Arena-allocated [`StructItemId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed bindings.
    fn parse_let_struct_item(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<StructItemId> {
        let ext_name = self.try_parse_percent_ext()?;
        if let Some(local_item) = self.try_parse_local_decl_after_let(start)? {
            let _ = self.expect_kw(Keyword::In)?;
            let body = self.parse_expr()?;
            let expr_span = self.join_span(start);
            let let_expr = self.arena.alloc(
                Expr::LetLocalItem {
                    item: Box::new(local_item),
                    body,
                },
                expr_span,
            );
            let wrapped = self.wrap_kw_ext_and_attrs(start, ext_name, Vec::new(), let_expr);
            let attrs = self.parse_decl_atat_attrs()?;
            let span = self.join_span(start);
            return Ok(self
                .arena
                .alloc_with_attrs(StructItem::Eval(wrapped), span, attrs));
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
        if self.eat_kw(Keyword::In) {
            let body = self.parse_expr()?;
            let expr_span = self.join_span(start);
            let let_expr = self.arena.alloc(
                Expr::Let {
                    rec_flag,
                    bindings,
                    body,
                },
                expr_span,
            );
            let wrapped = self.wrap_kw_ext_and_attrs(start, ext_name, Vec::new(), let_expr);
            let attrs = self.parse_decl_atat_attrs()?;
            let span = self.join_span(start);
            return Ok(self
                .arena
                .alloc_with_attrs(StructItem::Eval(wrapped), span, attrs));
        }
        let span = self.join_span(start);
        if let Some(name) = ext_name {
            let unit_body = self.arena.alloc(Expr::Constant(Constant::Unit), span);
            let inner = self.arena.alloc(
                Expr::Let {
                    rec_flag,
                    bindings,
                    body: unit_body,
                },
                span,
            );
            return Ok(self.arena.alloc(
                StructItem::Extension {
                    name,
                    payload: AttrPayload::Expr(inner),
                },
                span,
            ));
        }
        Ok(self
            .arena
            .alloc(StructItem::Value { rec_flag, bindings }, span))
    }

    /// Parses one `[@attr] Name : Sig = ModExpr [@@attrs]` clause inside `module rec`.
    ///
    /// # Returns
    /// Parsed [`RecModuleBinding`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] if `:` or `=` is missing.
    fn parse_rec_module_binding(&mut self) -> OlangResult<RecModuleBinding> {
        let start = self.span();
        let mut attrs = self.parse_post_kw_decl_attrs()?;
        let name = self.expect_upper()?;
        let _ = self.expect_if(|k| matches!(k, TokenKind::Colon), "':' in module rec")?;
        let sig_ty = self.parse_mod_type_before_binding_eq()?;
        let _ = self.expect_if(|k| matches!(k, TokenKind::Equal), "'=' in module rec")?;
        let expr = self.parse_mod_expr()?;
        attrs.extend(self.parse_decl_atat_attrs()?);
        let span = self.join_span(start);
        Ok(RecModuleBinding {
            name,
            sig_ty,
            expr,
            attrs,
            span,
        })
    }

    /// Parses `: <ModType>` immediately preceding `= <ModExpr>` in `module` or `module rec`.
    ///
    /// # Returns
    /// Parsed [`ModTypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed module types.
    fn parse_mod_type_before_binding_eq(&mut self) -> OlangResult<ModTypeId> {
        let prev = self.in_mod_binding_sig;
        self.in_mod_binding_sig = true;
        let res = self.parse_mod_type();
        self.in_mod_binding_sig = prev;
        res
    }

    /// Parses `.mli` or `sig ... end` signature items until `Eof` or `end`.
    ///
    /// # Arguments
    /// * `stop_at_end` - `true` inside `sig ... end`, `false` at `.mli` file root.
    ///
    /// # Returns
    /// Ordered vector of [`SigItemId`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed signature items.
    pub(crate) fn parse_sig_items_until(
        &mut self,
        stop_at_end: bool,
    ) -> OlangResult<Vec<SigItemId>> {
        let mut items = Vec::new();
        loop {
            while self.eat_if(|k| matches!(k, TokenKind::SemiSemi)) {}
            if matches!(self.peek(), TokenKind::Eof) || (stop_at_end && self.at_kw(Keyword::End)) {
                break;
            }
            items.push(self.parse_sig_item()?);
        }
        Ok(items)
    }

    /// Parses one [`SigItem`] (`val`, `external`, `type`, `exception`, `module`, `open`, `include`, `class`, `[@@@...]`, `[%%...]`).
    ///
    /// # Returns
    /// Arena-allocated [`SigItemId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on unrecognized signature items.
    fn parse_sig_item(&mut self) -> OlangResult<SigItemId> {
        let start = self.span();
        if matches!(self.peek(), TokenKind::LBracketAtAtAt) {
            let attr = self.parse_attribute(AttrStyle::FloatingAtAtAt)?;
            let span = attr.span;
            return Ok(self.arena.alloc(SigItem::FloatingAttr(attr), span));
        }

        if matches!(self.peek(), TokenKind::LBracketPercentPercent) {
            let _ = self.bump();
            let name = self.parse_attr_name()?;
            let payload = self.parse_attr_payload_and_close()?;
            let attrs = self.parse_decl_atat_attrs()?;
            let span = self.join_span(start);
            return Ok(self.arena.alloc_with_attrs(
                SigItem::Extension { name, payload },
                span,
                attrs,
            ));
        }

        if self.eat_kw(Keyword::Val) {
            let ext_name = self.try_parse_percent_ext()?;
            let mut attrs = self.parse_post_kw_decl_attrs()?;
            let name = self.parse_value_name()?;
            let _ = self.expect_if(|k| matches!(k, TokenKind::Colon), "':' after val name")?;
            let ty = self.parse_poly_or_type_expr()?;
            attrs.extend(self.parse_decl_atat_attrs()?);
            let span = self.join_span(start);
            let item = self
                .arena
                .alloc_with_attrs(SigItem::Value { name, ty }, span, attrs);
            return Ok(self.wrap_sig_item_ext(span, ext_name, item));
        }

        if self.eat_kw(Keyword::External) {
            let ext_name = self.try_parse_percent_ext()?;
            let decl = self.parse_external_decl(start)?;
            let span = decl.span;
            let item = self.arena.alloc(SigItem::External(decl), span);
            return Ok(self.wrap_sig_item_ext(span, ext_name, item));
        }

        if self.eat_kw(Keyword::Type) {
            let ext_name = self.try_parse_percent_ext()?;
            let res = self.parse_type_or_extension(start)?;
            let span = self.join_span(start);
            let item = match res {
                Ok(ext) => self.arena.alloc(SigItem::TypeExt(ext), span),
                Err((rec_flag, decls)) => self.arena.alloc(SigItem::Type { rec_flag, decls }, span),
            };
            return Ok(self.wrap_sig_item_ext(span, ext_name, item));
        }

        if self.eat_kw(Keyword::Exception) {
            let ext_name = self.try_parse_percent_ext()?;
            let decl = self.parse_exception_decl(start)?;
            let span = decl.span;
            let item = self.arena.alloc(SigItem::Exception(decl), span);
            return Ok(self.wrap_sig_item_ext(span, ext_name, item));
        }

        if self.eat_kw(Keyword::Module) {
            return self.parse_module_sig_item(start);
        }

        if self.eat_kw(Keyword::Open) {
            let ext_name = self.try_parse_percent_ext()?;
            let override_flag = self.eat_bang_override();
            let path = self.parse_mod_path(true)?;
            let attrs = self.parse_decl_atat_attrs()?;
            let span = self.join_span(start);
            let item = self.arena.alloc_with_attrs(
                SigItem::Open {
                    override_flag,
                    path,
                },
                span,
                attrs,
            );
            return Ok(self.wrap_sig_item_ext(span, ext_name, item));
        }

        if self.eat_kw(Keyword::Include) {
            let ext_name = self.try_parse_percent_ext()?;
            let sig_ty = self.parse_mod_type()?;
            let attrs = self.parse_decl_atat_attrs()?;
            let span = self.join_span(start);
            let item = self
                .arena
                .alloc_with_attrs(SigItem::Include(sig_ty), span, attrs);
            return Ok(self.wrap_sig_item_ext(span, ext_name, item));
        }

        if self.eat_kw(Keyword::Class) {
            let ext_name = self.try_parse_percent_ext()?;
            if self.eat_kw(Keyword::Type) {
                let cts = self.parse_class_type_decls(true)?;
                let span = self.join_span(start);
                let item = self.arena.alloc(SigItem::ClassType(cts), span);
                return Ok(self.wrap_sig_item_ext(span, ext_name, item));
            }
            let cs = self.parse_class_type_decls(false)?;
            let span = self.join_span(start);
            let item = self.arena.alloc(SigItem::Class(cs), span);
            return Ok(self.wrap_sig_item_ext(span, ext_name, item));
        }

        Err(self.syntax_err(
            "signature item ('val', 'type', 'module', 'external', 'exception', 'open', 'include', or 'class')",
        ))
    }

    /// Parses `module [@attr] [type | rec] ...` as a [`SigItemId`].
    ///
    /// # Arguments
    /// * `start` - Span of `module`.
    ///
    /// # Returns
    /// Arena-allocated [`SigItemId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] on malformed module specifications.
    fn parse_module_sig_item(
        &mut self,
        start: olang_types::span::SourceSpan,
    ) -> OlangResult<SigItemId> {
        let ext_name = self.try_parse_percent_ext()?;
        let mut attrs = self.parse_post_kw_decl_attrs()?;
        if self.eat_kw(Keyword::Type) {
            attrs.extend(self.parse_post_kw_decl_attrs()?);
            let name = self.parse_mod_type_name()?;
            let sig_ty = if self.eat_if(|k| matches!(k, TokenKind::Equal)) {
                Some(self.parse_mod_type()?)
            } else {
                None
            };
            attrs.extend(self.parse_decl_atat_attrs()?);
            let span = self.join_span(start);
            let item =
                self.arena
                    .alloc_with_attrs(SigItem::ModuleType { name, sig_ty }, span, attrs);
            return Ok(self.wrap_sig_item_ext(span, ext_name, item));
        }
        if self.eat_kw(Keyword::Rec) {
            attrs.extend(self.parse_post_kw_decl_attrs()?);
            let mut recs = vec![self.parse_rec_sig_module()?];
            while self.eat_kw(Keyword::And) {
                recs.push(self.parse_rec_sig_module()?);
            }
            attrs.extend(self.parse_decl_atat_attrs()?);
            let span = self.join_span(start);
            let item = self
                .arena
                .alloc_with_attrs(SigItem::RecModule(recs), span, attrs);
            return Ok(self.wrap_sig_item_ext(span, ext_name, item));
        }
        let name = if self.eat_if(|k| matches!(k, TokenKind::Underscore)) {
            None
        } else {
            Some(self.expect_upper()?)
        };
        let mut params = Vec::new();
        while matches!(self.peek(), TokenKind::LParen) {
            params.push(self.parse_functor_param()?);
        }
        let sig_ty = if self.eat_if(|k| matches!(k, TokenKind::Equal)) {
            let alias_path = self.parse_mod_path(true)?;
            let a_span = self.join_span(start);
            self.arena.alloc(ModType::Alias(alias_path), a_span)
        } else {
            let _ = self.expect_if(
                |k| matches!(k, TokenKind::Colon),
                "':' or '=' in module spec",
            )?;
            self.parse_mod_type()?
        };
        attrs.extend(self.parse_decl_atat_attrs()?);
        let span = self.join_span(start);
        let item = self.arena.alloc_with_attrs(
            SigItem::Module {
                name,
                params,
                sig_ty,
            },
            span,
            attrs,
        );
        Ok(self.wrap_sig_item_ext(span, ext_name, item))
    }

    /// Parses `Name : Sig` inside `module rec` in a signature.
    ///
    /// # Returns
    /// `(UpperIdent, ModTypeId)` pair.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::Syntax`] if `:` is missing.
    fn parse_rec_sig_module(
        &mut self,
    ) -> OlangResult<(olang_types::compiler::UpperIdent, ModTypeId)> {
        let name = self.expect_upper()?;
        let _ = self.expect_if(|k| matches!(k, TokenKind::Colon), "':'")?;
        let sig_ty = self.parse_mod_type()?;
        Ok((name, sig_ty))
    }
}
