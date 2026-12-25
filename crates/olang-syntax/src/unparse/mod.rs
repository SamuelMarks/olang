// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Canonical pretty-printer (`-fdebug-unparse`) for OCaml 5.5.2 `.ml` and `.mli` ASTs.

use std::fmt::Write as _;
use std::path::Path;

/// Expression, operator, control-flow, and object body unparsing.
mod exprs;
/// Type/exception/external declarations, modules, functors, classes, and structure/signature items.
mod mods_and_classes;
/// Core type expressions, patterns, function parameters, and `let` binding constraints.
mod pats_and_types;

use crate::ast::{
    AstArena, AttrPayload, AttrStyle, Attribute, BoolLit, ClassField, ClassSigField, Constant,
    ConstructorDecl, ConstructorHead, Expr, FuncParam, ImplementationUnit, InterfaceUnit,
    LetBinding, ModPath, ModTypeName, ModuleBinding, MutableFlag, Pattern, QualIdent,
    RecordFieldDecl, TypeDecl, ValueName,
};
use crate::lexer::IntSuffix;
use crate::parser::{parse_implementation, parse_interface};
use olang_error::OlangResult;
use olang_types::compiler::{ExprId, PatId, SigItemId, StructItemId, TypeExprId};

/// Unparses a parsed `.ml` [`ImplementationUnit`] into canonical OCaml 5.5.2 source text.
///
/// # Arguments
/// * `unit` - Parsed [`ImplementationUnit`].
///
/// # Returns
/// Canonical multi-line OCaml implementation string.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] only if `unit` contains an invalid arena ID.
pub fn unparse_implementation(unit: &ImplementationUnit) -> OlangResult<String> {
    let mut u = Unparser::new(&unit.arena);
    u.emit_struct_items(&unit.items, false)?;
    Ok(u.out)
}

/// Unparses a parsed `.mli` [`InterfaceUnit`] into canonical OCaml 5.5.2 signature text.
///
/// # Arguments
/// * `unit` - Parsed [`InterfaceUnit`].
///
/// # Returns
/// Canonical multi-line OCaml interface string.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] only if `unit` contains an invalid arena ID.
pub fn unparse_interface(unit: &InterfaceUnit) -> OlangResult<String> {
    let mut u = Unparser::new(&unit.arena);
    u.emit_sig_items(&unit.items, false)?;
    Ok(u.out)
}

/// Parses and canonically unparses an OCaml `.ml` implementation for `olang-fc1 -fdebug-unparse`.
///
/// # Arguments
/// * `file` - Source `.ml` path.
/// * `raw_source` - UTF-8 OCaml implementation text.
///
/// # Returns
/// Canonical unparsed `.ml` text.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on preprocessing, lexical, or syntax errors.
pub fn parse_and_unparse_implementation(file: &Path, raw_source: &str) -> OlangResult<String> {
    let unit = parse_implementation(file, raw_source)?;
    unparse_implementation(&unit)
}

/// Parses and canonically unparses an OCaml `.mli` interface for `olang-fc1 -fdebug-unparse`.
///
/// # Arguments
/// * `file` - Source `.mli` path.
/// * `raw_source` - UTF-8 OCaml interface text.
///
/// # Returns
/// Canonical unparsed `.mli` text.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on preprocessing, lexical, or syntax errors.
pub fn parse_and_unparse_interface(file: &Path, raw_source: &str) -> OlangResult<String> {
    let unit = parse_interface(file, raw_source)?;
    unparse_interface(&unit)
}

/// Unparses a single [`StructItemId`] without trailing `;;` or newline.
///
/// # Arguments
/// * `arena` - Shared [`AstArena`].
/// * `id` - Target [`StructItemId`].
///
/// # Returns
/// Canonical structure item text without `;;`.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] if `id` or any child ID is out of bounds.
pub(crate) fn unparse_struct_item_no_semi(
    arena: &AstArena,
    id: StructItemId,
) -> OlangResult<String> {
    let node = arena.get(id)?;
    let mut u = Unparser::new(arena);
    u.emit_struct_item_kind(&node.kind)?;
    u.emit_attrs(&node.attrs)?;
    Ok(u.out)
}

/// Unparses a single [`SigItemId`] without trailing `;;` or newline.
///
/// # Arguments
/// * `arena` - Shared [`AstArena`].
/// * `id` - Target [`SigItemId`].
///
/// # Returns
/// Canonical signature item text without `;;`.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] if `id` or any child ID is out of bounds.
pub(crate) fn unparse_sig_item_no_semi(arena: &AstArena, id: SigItemId) -> OlangResult<String> {
    let node = arena.get(id)?;
    let mut u = Unparser::new(arena);
    u.emit_sig_item_kind(&node.kind)?;
    u.emit_attrs(&node.attrs)?;
    Ok(u.out)
}

/// Unparses a single [`ExprId`] fragment.
///
/// # Arguments
/// * `arena` - Shared [`AstArena`].
/// * `id` - Target [`ExprId`].
/// * `need_parens` - Whether compound expressions must be parenthesized.
///
/// # Returns
/// Canonical expression fragment string.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena IDs.
pub(crate) fn unparse_expr_fragment(
    arena: &AstArena,
    id: ExprId,
    need_parens: bool,
) -> OlangResult<String> {
    let mut u = Unparser::new(arena);
    u.emit_expr(id, need_parens)?;
    Ok(u.out)
}

/// Unparses a single [`PatId`] fragment.
///
/// # Arguments
/// * `arena` - Shared [`AstArena`].
/// * `id` - Target [`PatId`].
/// * `need_parens` - Whether compound patterns must be parenthesized.
///
/// # Returns
/// Canonical pattern fragment string.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena IDs.
pub(crate) fn unparse_pat_fragment(
    arena: &AstArena,
    id: PatId,
    need_parens: bool,
) -> OlangResult<String> {
    let mut u = Unparser::new(arena);
    u.emit_pat(id, need_parens)?;
    Ok(u.out)
}

/// Unparses the left-hand side (`pat params [: constraint]`) of a [`LetBinding`].
///
/// # Arguments
/// * `arena` - Shared [`AstArena`].
/// * `lb` - [`LetBinding`] whose header is formatted.
///
/// # Returns
/// Canonical binding LHS string before `=`.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena IDs.
pub(crate) fn unparse_let_lhs_fragment(arena: &AstArena, lb: &LetBinding) -> OlangResult<String> {
    let mut u = Unparser::new(arena);
    u.emit_let_binding_lhs(lb)?;
    Ok(u.out)
}

/// Unparses trailing [`Attribute`]s (with leading space when non-empty).
///
/// # Arguments
/// * `arena` - Shared [`AstArena`].
/// * `attrs` - Slice of [`Attribute`]s.
///
/// # Returns
/// Formatted attributes string.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid payload IDs.
pub(crate) fn unparse_attrs_fragment(arena: &AstArena, attrs: &[Attribute]) -> OlangResult<String> {
    let mut u = Unparser::new(arena);
    u.emit_attrs(attrs)?;
    Ok(u.out)
}

/// Unparses `fun p1 p2 [: ret_ty]` header before `->`.
///
/// # Arguments
/// * `arena` - Shared [`AstArena`].
/// * `params` - Formal parameter slice.
/// * `ret_ty` - Optional return [`TypeExprId`].
///
/// # Returns
/// Formatted `fun ...` header string.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena IDs.
pub(crate) fn unparse_fun_header_fragment(
    arena: &AstArena,
    params: &[FuncParam],
    ret_ty: Option<TypeExprId>,
) -> OlangResult<String> {
    let mut u = Unparser::new(arena);
    u.out.push_str("fun");
    for p in params {
        u.out.push(' ');
        u.emit_func_param(p)?;
    }
    if let Some(rt) = ret_ty {
        u.out.push_str(" : ");
        u.emit_type(rt, true)?;
    }
    Ok(u.out)
}

/// Unparses a single [`ConstructorDecl`] without leading `| `.
///
/// # Arguments
/// * `arena` - Shared [`AstArena`].
/// * `ctor` - [`ConstructorDecl`] to format.
///
/// # Returns
/// Formatted constructor declaration string.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid type IDs.
pub(crate) fn unparse_ctor_decl_fragment(
    arena: &AstArena,
    ctor: &ConstructorDecl,
) -> OlangResult<String> {
    let mut u = Unparser::new(arena);
    u.emit_constructor_decl(ctor)?;
    Ok(u.out)
}

/// Unparses a single [`RecordFieldDecl`] without surrounding `{}` or `;`.
///
/// # Arguments
/// * `arena` - Shared [`AstArena`].
/// * `rf` - [`RecordFieldDecl`] to format.
///
/// # Returns
/// Formatted record field declaration string.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid type IDs.
pub(crate) fn unparse_record_field_decl_fragment(
    arena: &AstArena,
    rf: &RecordFieldDecl,
) -> OlangResult<String> {
    let mut u = Unparser::new(arena);
    if rf.mutable_flag == MutableFlag::Mutable {
        u.out.push_str("mutable ");
    }
    u.out.push_str(rf.name.as_str());
    u.out.push_str(" : ");
    u.emit_type(rf.ty, false)?;
    u.emit_attrs(&rf.attrs)?;
    Ok(u.out)
}

/// Unparses a single [`ClassField`].
///
/// # Arguments
/// * `arena` - Shared [`AstArena`].
/// * `cf` - [`ClassField`] to format.
///
/// # Returns
/// Formatted class field string.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena IDs.
pub(crate) fn unparse_class_field_fragment(
    arena: &AstArena,
    cf: &ClassField,
) -> OlangResult<String> {
    let mut u = Unparser::new(arena);
    u.emit_class_field(cf)?;
    Ok(u.out)
}

/// Unparses a single [`ClassSigField`].
///
/// # Arguments
/// * `arena` - Shared [`AstArena`].
/// * `csf` - [`ClassSigField`] to format.
///
/// # Returns
/// Formatted class signature field string.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena IDs.
pub(crate) fn unparse_class_sig_field_fragment(
    arena: &AstArena,
    csf: &ClassSigField,
) -> OlangResult<String> {
    let mut u = Unparser::new(arena);
    u.emit_class_sig_field(csf)?;
    Ok(u.out)
}

/// Unparses a [`ModuleBinding`] header (`Name (P1) ... [: Sig]`) before `=`.
///
/// # Arguments
/// * `arena` - Shared [`AstArena`].
/// * `mb` - [`ModuleBinding`] header.
///
/// # Returns
/// Formatted module binding header string.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena IDs.
pub(crate) fn unparse_mod_binding_header(
    arena: &AstArena,
    mb: &ModuleBinding,
) -> OlangResult<String> {
    let mut u = Unparser::new(arena);
    match &mb.name {
        Some(up) => u.out.push_str(up.as_str()),
        None => u.out.push('_'),
    }
    for fp in &mb.params {
        u.out.push(' ');
        u.emit_functor_param(fp)?;
    }
    if let Some(st) = mb.sig_ty {
        u.out.push_str(" : ");
        u.emit_mod_type(st)?;
    }
    Ok(u.out)
}

/// Unparses a [`TypeDecl`] header (`params name [= [private] manifest]`) before `kind`.
///
/// # Arguments
/// * `arena` - Shared [`AstArena`].
/// * `decl` - [`TypeDecl`] header.
///
/// # Returns
/// Formatted type declaration header string.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid type IDs.
pub(crate) fn unparse_type_decl_header(arena: &AstArena, decl: &TypeDecl) -> OlangResult<String> {
    let mut u = Unparser::new(arena);
    u.emit_type_params(&decl.params, false);
    u.out.push_str(decl.name.as_str());
    if let Some(m) = decl.manifest {
        u.out.push_str(" = ");
        u.emit_type(m, false)?;
    }
    Ok(u.out)
}

/// Stateful string builder traversing an [`AstArena`].
pub(super) struct Unparser<'a> {
    /// Borrowed syntax arena.
    pub(super) arena: &'a AstArena,
    /// Output buffer.
    pub(super) out: String,
}

impl<'a> Unparser<'a> {
    /// Creates an [`Unparser`] reading from `arena`.
    ///
    /// # Arguments
    /// * `arena` - Shared [`AstArena`].
    ///
    /// # Returns
    /// Initialized [`Unparser`].
    pub(super) const fn new(arena: &'a AstArena) -> Self {
        Self {
            arena,
            out: String::new(),
        }
    }

    /// Emits a [`ModPath`] (`M`, `M.N`, `F(A)`).
    ///
    /// # Arguments
    /// * `path` - [`ModPath`] to format.
    pub(super) fn emit_mod_path(&mut self, path: &ModPath) {
        match path {
            ModPath::Ident(u) => self.out.push_str(u.as_str()),
            ModPath::Dot(p, u) => {
                self.emit_mod_path(p);
                self.out.push('.');
                self.out.push_str(u.as_str());
            }
            ModPath::Apply(f, arg) => {
                self.emit_mod_path(f);
                self.out.push('(');
                self.emit_mod_path(arg);
                self.out.push(')');
            }
        }
    }

    /// Emits a [`ModTypeName`].
    ///
    /// # Arguments
    /// * `name` - [`ModTypeName`] to format.
    pub(super) fn emit_mod_type_name(&mut self, name: &ModTypeName) {
        match name {
            ModTypeName::Upper(u) => self.out.push_str(u.as_str()),
            ModTypeName::Lower(l) => self.out.push_str(l.as_str()),
        }
    }

    /// Emits a `QualIdent<LowerIdent>`.
    ///
    /// # Arguments
    /// * `qi` - Qualified lowercase identifier.
    pub(super) fn emit_qual_lower(&mut self, qi: &QualIdent<olang_types::compiler::LowerIdent>) {
        if let Some(mp) = &qi.module_path {
            self.emit_mod_path(mp);
            self.out.push('.');
        }
        self.out.push_str(qi.name.as_str());
    }

    /// Emits a `QualIdent<UpperIdent>`.
    ///
    /// # Arguments
    /// * `qi` - Qualified uppercase identifier.
    pub(super) fn emit_qual_upper(&mut self, qi: &QualIdent<olang_types::compiler::UpperIdent>) {
        if let Some(mp) = &qi.module_path {
            self.emit_mod_path(mp);
            self.out.push('.');
        }
        self.out.push_str(qi.name.as_str());
    }

    /// Emits a `QualIdent<ModTypeName>`.
    ///
    /// # Arguments
    /// * `qi` - Qualified module-type path.
    pub(super) fn emit_qual_mod_type(&mut self, qi: &QualIdent<ModTypeName>) {
        if let Some(mp) = &qi.module_path {
            self.emit_mod_path(mp);
            self.out.push('.');
        }
        self.emit_mod_type_name(&qi.name);
    }

    /// Emits a [`ValueName`], surrounding operators in `( op )` with spaces so `( * )` never opens a comment.
    ///
    /// # Arguments
    /// * `vn` - [`ValueName`] to format.
    pub(super) fn emit_value_name(&mut self, vn: &ValueName) {
        match vn {
            ValueName::Ident(id) => self.out.push_str(id.as_str()),
            ValueName::Operator(op) => {
                let _ = write!(self.out, "( {} )", op.as_str());
            }
            ValueName::KeywordOp(kw) => {
                let _ = write!(self.out, "( {} )", kw.as_str());
            }
            ValueName::IndexOperator(iop) => {
                let _ = write!(self.out, "( {} )", iop.canonical_name());
            }
        }
    }

    /// Emits a literal [`Constant`].
    ///
    /// # Arguments
    /// * `c` - [`Constant`] to emit.
    pub(super) fn emit_constant(&mut self, c: &Constant) {
        match c {
            Constant::Int(raw, suf) => {
                self.out.push_str(raw);
                match suf {
                    IntSuffix::Int63 => {}
                    IntSuffix::Int32 => self.out.push('l'),
                    IntSuffix::Int64 => self.out.push('L'),
                    IntSuffix::NativeInt => self.out.push('n'),
                }
            }
            Constant::Float(raw) => self.out.push_str(raw),
            Constant::Char(byte) => {
                self.out.push('\'');
                self.emit_escaped_byte(*byte, true);
                self.out.push('\'');
            }
            Constant::String(bytes) => {
                self.out.push('"');
                for &b in bytes {
                    self.emit_escaped_byte(b, false);
                }
                self.out.push('"');
            }
            Constant::RawString { delim, body } => {
                let _ = write!(self.out, "{{{delim}|{body}|{delim}}}");
            }
            Constant::Bool(BoolLit::True) => self.out.push_str("true"),
            Constant::Bool(BoolLit::False) => self.out.push_str("false"),
            Constant::Unit => self.out.push_str("()"),
        }
    }

    /// Escapes a single byte inside a `char` (`is_char == true`) or `string` literal losslessly.
    ///
    /// # Arguments
    /// * `b` - Raw byte (`0..=255`).
    /// * `is_char` - `true` for `'...'`, `false` for `"..."`.
    pub(super) fn emit_escaped_byte(&mut self, b: u8, is_char: bool) {
        match b {
            b'\\' => self.out.push_str("\\\\"),
            b'\'' if is_char => self.out.push_str("\\'"),
            b'"' if !is_char => self.out.push_str("\\\""),
            0x0A => self.out.push_str("\\n"),
            0x0D => self.out.push_str("\\r"),
            b'\t' => self.out.push_str("\\t"),
            0x08 => self.out.push_str("\\b"),
            0x20..=0x7E => self.out.push(char::from(b)),
            _ => {
                let _ = write!(self.out, "\\x{b:02x}");
            }
        }
    }

    /// Emits an [`Attribute`] (`[@...]`, `[@@...]`, or `[@@@...]`).
    ///
    /// # Arguments
    /// * `attr` - [`Attribute`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid payload IDs.
    pub(super) fn emit_attribute(&mut self, attr: &Attribute) -> OlangResult<()> {
        let open = match attr.style {
            AttrStyle::ItemAt => "[@",
            AttrStyle::DeclAtAt => "[@@",
            AttrStyle::FloatingAtAtAt => "[@@@",
        };
        self.out.push_str(open);
        self.out.push_str(attr.name.as_str());
        self.emit_attr_payload(&attr.payload)?;
        self.out.push(']');
        Ok(())
    }

    /// Emits an [`AttrPayload`].
    ///
    /// # Arguments
    /// * `payload` - [`AttrPayload`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn emit_attr_payload(&mut self, payload: &AttrPayload) -> OlangResult<()> {
        match payload {
            AttrPayload::Empty => {}
            AttrPayload::Expr(e) => {
                self.out.push(' ');
                self.emit_expr(*e, false)?;
            }
            AttrPayload::Structure(items) => {
                self.out.push(' ');
                for (idx, &id) in items.iter().enumerate() {
                    if idx > 0 {
                        self.out.push(' ');
                    }
                    let node = self.arena.get(id)?;
                    self.emit_struct_item_kind(&node.kind)?;
                    self.emit_attrs(&node.attrs)?;
                    self.out.push_str(";;");
                }
            }
            AttrPayload::Signature(items) => {
                self.out.push(':');
                for &id in items {
                    self.out.push(' ');
                    let node = self.arena.get(id)?;
                    self.emit_sig_item_kind(&node.kind)?;
                    self.emit_attrs(&node.attrs)?;
                    self.out.push_str(";;");
                }
            }
            AttrPayload::Type(t) => {
                self.out.push_str(": ");
                self.emit_type(*t, false)?;
            }
            AttrPayload::Pattern { pat, guard } => {
                self.out.push_str("? ");
                self.emit_pat(*pat, false)?;
                if let Some(g) = guard {
                    self.out.push_str(" when ");
                    self.emit_expr(*g, false)?;
                }
            }
        }
        Ok(())
    }

    /// Emits trailing attributes separated by spaces.
    ///
    /// # Arguments
    /// * `attrs` - Slice of [`Attribute`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid payload IDs.
    pub(super) fn emit_attrs(&mut self, attrs: &[Attribute]) -> OlangResult<()> {
        for attr in attrs {
            self.out.push(' ');
            self.emit_attribute(attr)?;
        }
        Ok(())
    }
}

/// Reports whether a [`Pattern`] requires outer parentheses in `simple_pattern` position.
///
/// # Arguments
/// * `kind` - [`Pattern`] variant to inspect.
///
/// # Returns
/// `true` if `kind` would otherwise re-associate when placed as a constructor or parameter argument.
pub(super) fn pat_needs_parens(kind: &Pattern) -> bool {
    match kind {
        Pattern::Alias { .. }
        | Pattern::Interval { .. }
        | Pattern::Tuple { .. }
        | Pattern::Or { .. }
        | Pattern::Lazy(_)
        | Pattern::Exception(_)
        | Pattern::Effect { .. } => true,
        Pattern::Construct {
            ctor,
            type_vars,
            arg,
        } => matches!(ctor, ConstructorHead::Cons(_, _)) || !type_vars.is_empty() || arg.is_some(),
        Pattern::PolyVariant { arg, .. } => arg.is_some(),
        Pattern::Constant(Constant::Int(s, _) | Constant::Float(s)) => s.starts_with('-'),
        Pattern::Any
        | Pattern::Var(_)
        | Pattern::Constant(_)
        | Pattern::Record { .. }
        | Pattern::Array { .. }
        | Pattern::Constraint { .. }
        | Pattern::TypeDispatch(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Open { .. }
        | Pattern::Attributed { .. }
        | Pattern::Extension { .. } => false,
    }
}

/// Reports whether an [`Expr`] requires outer parentheses in `simple_expr` or operand position.
///
/// # Arguments
/// * `kind` - [`Expr`] variant to inspect.
///
/// # Returns
/// `true` if `kind` requires `( ... )` when nested as an argument or operand.
pub(crate) const fn expr_needs_parens(kind: &Expr) -> bool {
    match kind {
        Expr::Ident(_)
        | Expr::Constant(_)
        | Expr::Record { .. }
        | Expr::Field { .. }
        | Expr::Index { assign: None, .. }
        | Expr::AtomicLoc { .. }
        | Expr::Array { .. }
        | Expr::While { .. }
        | Expr::For { .. }
        | Expr::Constraint { .. }
        | Expr::Coerce { .. }
        | Expr::SendMethod { .. }
        | Expr::CloneObject(_)
        | Expr::ImmediateObject(_)
        | Expr::PackModule { .. }
        | Expr::Extension { .. } => false,
        Expr::Construct { ctor, arg } => {
            matches!(ctor, ConstructorHead::Cons(_, _)) || arg.is_some()
        }
        Expr::PolyVariant { arg, .. } => arg.is_some(),
        Expr::Let { .. }
        | Expr::LetOp { .. }
        | Expr::LetLocalItem { .. }
        | Expr::Function(_)
        | Expr::Apply { .. }
        | Expr::Match { .. }
        | Expr::Try { .. }
        | Expr::Tuple(_)
        | Expr::SetField { .. }
        | Expr::Index {
            assign: Some(_), ..
        }
        | Expr::IfThenElse { .. }
        | Expr::Sequence { .. }
        | Expr::NewInstance(_)
        | Expr::SetInstVar { .. }
        | Expr::Assert(_)
        | Expr::Lazy(_)
        | Expr::Attributed { .. } => true,
    }
}
