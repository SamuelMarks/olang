// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Canonical pretty-printer (`-fdebug-unparse`) for OCaml 5.5.2 `.ml` and `.mli` ASTs.
//!
//! Renders parenthetically unambiguous OCaml 5.5.2 surface syntax guaranteeing strict
//! parse-unparse-parse idempotence:
//! `unparse(parse(unparse(parse(src)))) == unparse(parse(src))`.

use std::fmt::Write as _;
use std::path::Path;

use olang_error::OlangResult;
use olang_types::compiler::{
    ClassExprId, ClassTypeId, ExprId, ModExprId, ModTypeId, PatId, SigItemId, StructItemId,
    TypeExprId,
};

use crate::{
    ast::{
        ArrayKind, AstArena, AttrPayload, AttrStyle, Attribute, BoolLit, CallArg, ClassDecl,
        ClassExpr, ClassField, ClassSigField, ClassType, ClassTypeDecl, ClosedFlag, Constant,
        ConstructorArgs, ConstructorDecl, ConstructorHead, DirectionFlag, ExceptionDecl,
        ExceptionDeclKind, Expr, ExternalDecl, FuncParam, FunctionExpr, FunctorParam,
        ImplementationUnit, IndexBracket, InjectivityFlag, InterfaceUnit, LetBinding, LetOpBinding,
        LetTypeConstraint, LocalDeclItem, MatchArm, MatchRhs, ModExpr, ModPath, ModType,
        ModTypeName, ModuleBinding, MutableFlag, ObjectBody, ObjectTypeField, OverrideFlag,
        PackageType, ParamLabel, Pattern, PolyVariantField, PolyVariantKind, PresenceFlag,
        PrivateFlag, QualIdent, RecFlag, RecordExprField, RecordFieldDecl, RecordPatField, SigItem,
        StructItem, TypeDecl, TypeDeclKind, TypeExpr, TypeExtension, TypeParam, ValueName,
        Variance, VirtualFlag, WithConstraint,
    },
    lexer::IntSuffix,
    parser::{parse_implementation, parse_interface},
};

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
struct Unparser<'a> {
    /// Borrowed syntax arena.
    arena: &'a AstArena,
    /// Output buffer.
    out: String,
}

impl<'a> Unparser<'a> {
    /// Creates an [`Unparser`] reading from `arena`.
    ///
    /// # Arguments
    /// * `arena` - Shared [`AstArena`].
    ///
    /// # Returns
    /// Initialized [`Unparser`].
    const fn new(arena: &'a AstArena) -> Self {
        Self {
            arena,
            out: String::new(),
        }
    }

    /// Emits a [`ModPath`] (`M`, `M.N`, `F(A)`).
    ///
    /// # Arguments
    /// * `path` - [`ModPath`] to format.
    fn emit_mod_path(&mut self, path: &ModPath) {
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
    fn emit_mod_type_name(&mut self, name: &ModTypeName) {
        match name {
            ModTypeName::Upper(u) => self.out.push_str(u.as_str()),
            ModTypeName::Lower(l) => self.out.push_str(l.as_str()),
        }
    }

    /// Emits a `QualIdent<LowerIdent>`.
    ///
    /// # Arguments
    /// * `qi` - Qualified lowercase identifier.
    fn emit_qual_lower(&mut self, qi: &QualIdent<olang_types::compiler::LowerIdent>) {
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
    fn emit_qual_upper(&mut self, qi: &QualIdent<olang_types::compiler::UpperIdent>) {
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
    fn emit_qual_mod_type(&mut self, qi: &QualIdent<ModTypeName>) {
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
    fn emit_value_name(&mut self, vn: &ValueName) {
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
    fn emit_constant(&mut self, c: &Constant) {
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
    fn emit_escaped_byte(&mut self, b: u8, is_char: bool) {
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
    fn emit_attribute(&mut self, attr: &Attribute) -> OlangResult<()> {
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
    fn emit_attr_payload(&mut self, payload: &AttrPayload) -> OlangResult<()> {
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
    fn emit_attrs(&mut self, attrs: &[Attribute]) -> OlangResult<()> {
        for attr in attrs {
            self.out.push(' ');
            self.emit_attribute(attr)?;
        }
        Ok(())
    }

    /// Emits a [`PackageType`] (`S` or `S with type a = int and ...`).
    ///
    /// # Arguments
    /// * `pkg` - [`PackageType`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    fn emit_package_type(&mut self, pkg: &PackageType) -> OlangResult<()> {
        self.emit_qual_mod_type(&pkg.path);
        if !pkg.constraints.is_empty() {
            self.out.push_str(" with ");
            for (idx, (path, ty)) in pkg.constraints.iter().enumerate() {
                if idx > 0 {
                    self.out.push_str(" and ");
                }
                self.out.push_str("type ");
                self.emit_qual_lower(path);
                self.out.push_str(" = ");
                self.emit_type(*ty, false)?;
            }
        }
        Ok(())
    }

    /// Emits a [`TypeExprId`], wrapping non-atomic types in `(...)` when `wrap_compound` is `true`.
    ///
    /// # Arguments
    /// * `id` - [`TypeExprId`] handle.
    /// * `wrap_compound` - Whether arrows, tuples, aliases, and polytypes require outer parentheses.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `id` is out of bounds.
    fn emit_type(&mut self, id: TypeExprId, wrap_compound: bool) -> OlangResult<()> {
        let node = self.arena.get(id)?;
        let has_attrs = !node.attrs.is_empty();
        let needs_parens = has_attrs
            || matches!(node.kind, TypeExpr::Poly { .. })
            || (wrap_compound
                && matches!(
                    node.kind,
                    TypeExpr::Tuple(_)
                        | TypeExpr::Arrow { .. }
                        | TypeExpr::ModArrow { .. }
                        | TypeExpr::Alias { .. }
                ));
        if needs_parens {
            self.out.push('(');
        }
        self.emit_type_kind(&node.kind)?;
        self.emit_attrs(&node.attrs)?;
        if needs_parens {
            self.out.push(')');
        }
        Ok(())
    }

    /// Emits the inner surface syntax of a [`TypeExpr`].
    ///
    /// # Arguments
    /// * `kind` - [`TypeExpr`] variant to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_type_kind(&mut self, kind: &TypeExpr) -> OlangResult<()> {
        match kind {
            TypeExpr::Any => self.out.push('_'),
            TypeExpr::Var(tv) => {
                self.out.push('\'');
                self.out.push_str(tv);
            }
            TypeExpr::Tuple(slots) => {
                for (idx, (lbl, sub)) in slots.iter().enumerate() {
                    if idx > 0 {
                        self.out.push_str(" * ");
                    }
                    if let Some(l) = lbl {
                        self.out.push_str(l.as_str());
                        self.out.push(':');
                    }
                    self.emit_type(*sub, true)?;
                }
            }
            TypeExpr::Arrow {
                label,
                domain,
                codomain,
            } => {
                match label {
                    ParamLabel::Nolabel => {}
                    ParamLabel::Labeled(l) => {
                        self.out.push_str(l.as_str());
                        self.out.push(':');
                    }
                    ParamLabel::Optional(l) => {
                        self.out.push('?');
                        self.out.push_str(l.as_str());
                        self.out.push(':');
                    }
                }
                self.emit_type(*domain, true)?;
                self.out.push_str(" -> ");
                self.emit_type(*codomain, false)?;
            }
            TypeExpr::ModArrow { name, sig_ty, body } => {
                self.out.push_str("(module ");
                self.out.push_str(name.as_str());
                self.out.push_str(" : ");
                self.emit_mod_type(*sig_ty)?;
                self.out.push_str(") -> ");
                self.emit_type(*body, false)?;
            }
            TypeExpr::Constr { args, path } => {
                self.emit_type_arg_prefix(args)?;
                self.emit_qual_lower(path);
            }
            TypeExpr::ClassPath { args, path } => {
                self.emit_type_arg_prefix(args)?;
                self.out.push('#');
                self.emit_qual_lower(path);
            }
            TypeExpr::Object { fields, open_row } => self.emit_object_type(fields, *open_row)?,
            TypeExpr::Alias { ty, alias } => {
                self.emit_type(*ty, true)?;
                self.out.push_str(" as '");
                self.out.push_str(alias);
            }
            TypeExpr::Poly { vars, body } => {
                for (idx, v) in vars.iter().enumerate() {
                    if idx > 0 {
                        self.out.push(' ');
                    }
                    self.out.push('\'');
                    self.out.push_str(v);
                }
                self.out.push_str(". ");
                self.emit_type(*body, false)?;
            }
            TypeExpr::PolyVariant {
                kind: pv_kind,
                fields,
                gt_tags,
            } => self.emit_poly_variant_type(*pv_kind, fields, gt_tags)?,
            TypeExpr::Package(pkg) => {
                self.out.push_str("(module ");
                self.emit_package_type(pkg)?;
                self.out.push(')');
            }
            TypeExpr::Extension { name, payload } => {
                self.out.push_str("[%");
                self.out.push_str(name.as_str());
                self.emit_attr_payload(payload)?;
                self.out.push(']');
            }
        }
        Ok(())
    }

    /// Emits `< ... >` structural object types.
    ///
    /// # Arguments
    /// * `fields` - Object method and inherited fields.
    /// * `open_row` - Closed vs `..` open row flag.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    fn emit_object_type(
        &mut self,
        fields: &[ObjectTypeField],
        open_row: ClosedFlag,
    ) -> OlangResult<()> {
        self.out.push_str("< ");
        for (idx, f) in fields.iter().enumerate() {
            if idx > 0 {
                self.out.push_str("; ");
            }
            match f {
                ObjectTypeField::Method { name, ty } => {
                    self.out.push_str(name.as_str());
                    self.out.push_str(" : ");
                    self.emit_type(*ty, false)?;
                }
                ObjectTypeField::Inherit(ty) => self.emit_type(*ty, false)?,
            }
        }
        if open_row == ClosedFlag::Open {
            if !fields.is_empty() {
                self.out.push_str("; ");
            }
            self.out.push_str("..");
        }
        self.out.push_str(" >");
        Ok(())
    }

    /// Emits `[ ... ]`, `[> ... ]`, or ``[< ... > `Tag ]`` polymorphic variant types.
    ///
    /// # Arguments
    /// * `kind` - [`PolyVariantKind`].
    /// * `fields` - Row fields.
    /// * `gt_tags` - Required lower-bound tags after `>`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    fn emit_poly_variant_type(
        &mut self,
        kind: PolyVariantKind,
        fields: &[PolyVariantField],
        gt_tags: &[olang_types::compiler::PolyVarName],
    ) -> OlangResult<()> {
        self.out.push_str(match kind {
            PolyVariantKind::Exact => "[ ",
            PolyVariantKind::Open => "[> ",
            PolyVariantKind::Closed => "[< ",
        });
        for (idx, f) in fields.iter().enumerate() {
            if idx > 0 {
                self.out.push_str(" | ");
            }
            match f {
                PolyVariantField::Tag {
                    name,
                    empty_conjunct,
                    payloads,
                } => {
                    self.out.push('`');
                    self.out.push_str(name.as_str());
                    if !payloads.is_empty() {
                        self.out.push_str(" of ");
                        if *empty_conjunct == PresenceFlag::Present {
                            self.out.push_str("& ");
                        }
                        for (p_idx, &pty) in payloads.iter().enumerate() {
                            if p_idx > 0 {
                                self.out.push_str(" & ");
                            }
                            self.emit_type(pty, true)?;
                        }
                    }
                }
                PolyVariantField::Inherit(ty) => self.emit_type(*ty, false)?,
            }
        }
        if !gt_tags.is_empty() {
            self.out.push_str(" >");
            for tag in gt_tags {
                self.out.push_str(" `");
                self.out.push_str(tag.as_str());
            }
        }
        self.out.push_str(" ]");
        Ok(())
    }

    /// Emits `t ` or `(t1, t2) ` prefix arguments before a type or `#class` path.
    ///
    /// # Arguments
    /// * `args` - Prefix type arguments.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    fn emit_type_arg_prefix(&mut self, args: &[TypeExprId]) -> OlangResult<()> {
        if let [single] = args {
            self.emit_type(*single, true)?;
            self.out.push(' ');
        } else if !args.is_empty() {
            self.out.push('(');
            for (idx, &a) in args.iter().enumerate() {
                if idx > 0 {
                    self.out.push_str(", ");
                }
                self.emit_type(a, false)?;
            }
            self.out.push_str(") ");
        }
        Ok(())
    }

    /// Emits a [`PatId`], wrapping compound patterns in `(...)` when `wrap_compound` is `true`.
    ///
    /// # Arguments
    /// * `id` - [`PatId`] handle.
    /// * `wrap_compound` - `true` when emitting a `simple_pattern` (constructor arg or `let f p` param).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `id` is out of bounds.
    fn emit_pat(&mut self, id: PatId, wrap_compound: bool) -> OlangResult<()> {
        let node = self.arena.get(id)?;
        let needs_parens = wrap_compound && pat_needs_parens(&node.kind);
        if needs_parens {
            self.out.push('(');
        }
        self.emit_pat_kind(&node.kind)?;
        if needs_parens {
            self.out.push(')');
        }
        Ok(())
    }

    /// Emits the inner surface syntax of a [`Pattern`].
    ///
    /// # Arguments
    /// * `kind` - [`Pattern`] variant to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_pat_kind(&mut self, kind: &Pattern) -> OlangResult<()> {
        match kind {
            Pattern::Any => self.out.push('_'),
            Pattern::Var(vn) => self.emit_value_name(vn),
            Pattern::Alias { pat, alias } => {
                self.emit_pat(*pat, true)?;
                self.out.push_str(" as ");
                self.out.push_str(alias.as_str());
            }
            Pattern::Constant(c) => self.emit_constant(c),
            Pattern::Interval { lo, hi } => {
                self.emit_constant(lo);
                self.out.push_str(" .. ");
                self.emit_constant(hi);
            }
            Pattern::Tuple { items, closed } => self.emit_tuple_pat(items, *closed)?,
            Pattern::Construct {
                ctor,
                type_vars,
                arg,
            } => self.emit_construct_pat(ctor, type_vars, *arg)?,
            Pattern::PolyVariant { tag, arg } => {
                self.out.push('`');
                self.out.push_str(tag.as_str());
                if let Some(sub) = arg {
                    self.out.push(' ');
                    self.emit_pat(*sub, true)?;
                }
            }
            Pattern::Record { fields, closed } => self.emit_record_pat(fields, *closed)?,
            Pattern::Array { kind: arr_k, elems } => self.emit_array_pat(*arr_k, elems)?,
            Pattern::Or { left, right } => {
                self.emit_pat(*left, true)?;
                self.out.push_str(" | ");
                self.emit_pat(*right, true)?;
            }
            Pattern::Constraint { pat, ty } => {
                self.out.push('(');
                self.emit_pat(*pat, false)?;
                self.out.push_str(" : ");
                self.emit_type(*ty, false)?;
                self.out.push(')');
            }
            Pattern::TypeDispatch(path) => {
                self.out.push('#');
                self.emit_qual_lower(path);
            }
            Pattern::Lazy(sub) => {
                self.out.push_str("lazy ");
                self.emit_pat(*sub, true)?;
            }
            Pattern::UnpackModule { name, sig_ty } => {
                self.emit_unpack_pat(name.as_ref(), sig_ty.as_ref())?;
            }
            Pattern::Exception(sub) => {
                self.out.push_str("exception ");
                self.emit_pat(*sub, true)?;
            }
            Pattern::Effect { eff_pat, cont_pat } => {
                self.out.push_str("effect ");
                self.emit_pat(*eff_pat, true)?;
                self.out.push_str(", ");
                self.emit_pat(*cont_pat, true)?;
            }
            Pattern::Open { module_path, pat } => {
                self.emit_mod_path(module_path);
                self.out.push_str(".(");
                self.emit_pat(*pat, false)?;
                self.out.push(')');
            }
            Pattern::Attributed { pat, attrs } => {
                self.out.push('(');
                self.emit_pat(*pat, false)?;
                self.emit_attrs(attrs)?;
                self.out.push(')');
            }
            Pattern::Extension { name, payload } => {
                self.out.push_str("[%");
                self.out.push_str(name.as_str());
                self.emit_attr_payload(payload)?;
                self.out.push(']');
            }
        }
        Ok(())
    }

    /// Emits an unlabeled, labeled, or `..` open tuple pattern.
    ///
    /// # Arguments
    /// * `items` - Tuple pattern slots.
    /// * `closed` - Closed vs `..` open tuple flag.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_tuple_pat(
        &mut self,
        items: &[(Option<olang_types::compiler::LabelIdent>, PatId)],
        closed: ClosedFlag,
    ) -> OlangResult<()> {
        for (idx, (lbl, sub)) in items.iter().enumerate() {
            if idx > 0 {
                self.out.push_str(", ");
            }
            if let Some(l) = lbl {
                self.out.push('~');
                self.out.push_str(l.as_str());
                self.out.push(':');
            }
            self.emit_pat(*sub, true)?;
        }
        if closed == ClosedFlag::Open {
            self.out.push_str(", ..");
        }
        Ok(())
    }

    /// Emits `{ f1 = p1; _ }` record patterns.
    ///
    /// # Arguments
    /// * `fields` - Record pattern fields.
    /// * `closed` - Closed vs `_` open flag.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_record_pat(
        &mut self,
        fields: &[RecordPatField],
        closed: ClosedFlag,
    ) -> OlangResult<()> {
        self.out.push_str("{ ");
        for (idx, rf) in fields.iter().enumerate() {
            if idx > 0 {
                self.out.push_str("; ");
            }
            self.emit_record_pat_field(rf)?;
        }
        if closed == ClosedFlag::Open {
            if !fields.is_empty() {
                self.out.push_str("; ");
            }
            self.out.push('_');
        }
        self.out.push_str(" }");
        Ok(())
    }

    /// Emits `[| ... |]` or `[|: ... :|]` array patterns.
    ///
    /// # Arguments
    /// * `arr_k` - [`ArrayKind`].
    /// * `elems` - Element [`PatId`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_array_pat(&mut self, arr_k: ArrayKind, elems: &[PatId]) -> OlangResult<()> {
        self.emit_array_delim_open(arr_k, elems.is_empty());
        for (idx, &el) in elems.iter().enumerate() {
            if idx > 0 {
                self.out.push_str("; ");
            }
            self.emit_pat(el, false)?;
        }
        self.emit_array_delim_close(arr_k, elems.is_empty());
        Ok(())
    }

    /// Emits `(module M [: S])` unpack patterns.
    ///
    /// # Arguments
    /// * `name` - Optional module binder.
    /// * `sig_ty` - Optional [`PackageType`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_unpack_pat(
        &mut self,
        name: Option<&olang_types::compiler::UpperIdent>,
        sig_ty: Option<&PackageType>,
    ) -> OlangResult<()> {
        self.out.push_str("(module ");
        match name {
            Some(u) => self.out.push_str(u.as_str()),
            None => self.out.push('_'),
        }
        if let Some(pkg) = sig_ty {
            self.out.push_str(" : ");
            self.emit_package_type(pkg)?;
        }
        self.out.push(')');
        Ok(())
    }

    /// Emits `[]`, `h :: t`, or `Ctor (type a) arg` constructor patterns.
    ///
    /// # Arguments
    /// * `ctor` - [`ConstructorHead`].
    /// * `type_vars` - Existential GADT binders.
    /// * `arg` - Optional payload [`PatId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_construct_pat(
        &mut self,
        ctor: &ConstructorHead<PatId>,
        type_vars: &[olang_types::compiler::LowerIdent],
        arg: Option<PatId>,
    ) -> OlangResult<()> {
        match ctor {
            ConstructorHead::Nil => self.out.push_str("[]"),
            ConstructorHead::Cons(hd, tl) => {
                self.emit_pat(*hd, true)?;
                self.out.push_str(" :: ");
                self.emit_pat(*tl, true)?;
            }
            ConstructorHead::Named(path) => {
                self.emit_qual_upper(path);
                if !type_vars.is_empty() {
                    self.out.push_str(" (type");
                    for tv in type_vars {
                        self.out.push(' ');
                        self.out.push_str(tv.as_str());
                    }
                    self.out.push(')');
                }
                if let Some(sub) = arg {
                    self.out.push(' ');
                    self.emit_pat(sub, true)?;
                }
            }
        }
        Ok(())
    }

    /// Emits one [`RecordPatField`].
    ///
    /// # Arguments
    /// * `rf` - [`RecordPatField`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid pattern IDs.
    fn emit_record_pat_field(&mut self, rf: &RecordPatField) -> OlangResult<()> {
        self.emit_qual_lower(&rf.field);
        if let Some(sub) = rf.pat {
            self.out.push_str(" = ");
            self.emit_pat(sub, false)?;
        }
        Ok(())
    }

    /// Emits `[|` / `[|:` / `[||]` / `[|::|]` opening array delimiters.
    ///
    /// # Arguments
    /// * `kind` - [`ArrayKind`].
    /// * `is_empty` - Whether the array has 0 elements.
    fn emit_array_delim_open(&mut self, kind: ArrayKind, is_empty: bool) {
        match (kind, is_empty) {
            (ArrayKind::MutableOrInferred, true) => self.out.push_str("[||]"),
            (ArrayKind::MutableOrInferred, false) => self.out.push_str("[| "),
            (ArrayKind::ImmutableIarray, true) => self.out.push_str("[|::|]"),
            (ArrayKind::ImmutableIarray, false) => self.out.push_str("[|: "),
        }
    }

    /// Emits ` |]` or ` :|]` closing array delimiters when non-empty.
    ///
    /// # Arguments
    /// * `kind` - [`ArrayKind`].
    /// * `is_empty` - Whether the array has 0 elements (already closed by [`Self::emit_array_delim_open`]).
    fn emit_array_delim_close(&mut self, kind: ArrayKind, is_empty: bool) {
        if !is_empty {
            match kind {
                ArrayKind::MutableOrInferred => self.out.push_str(" |]"),
                ArrayKind::ImmutableIarray => self.out.push_str(" :|]"),
            }
        }
    }

    /// Emits a formal [`FuncParam`].
    ///
    /// # Arguments
    /// * `param` - [`FuncParam`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn emit_func_param(&mut self, param: &FuncParam) -> OlangResult<()> {
        match param {
            FuncParam::NewType(types) => {
                self.out.push_str("(type");
                for t in types {
                    self.out.push(' ');
                    self.out.push_str(t.as_str());
                }
                self.out.push(')');
            }
            FuncParam::Module { name, sig_ty } => {
                self.out.push_str("(module ");
                match name {
                    Some(u) => self.out.push_str(u.as_str()),
                    None => self.out.push('_'),
                }
                self.out.push_str(" : ");
                self.emit_mod_type(*sig_ty)?;
                self.out.push(')');
            }
            FuncParam::Val {
                label,
                default,
                pat,
            } => match label {
                ParamLabel::Nolabel => self.emit_pat(*pat, true)?,
                ParamLabel::Labeled(lbl) => {
                    self.out.push('~');
                    self.out.push_str(lbl.as_str());
                    self.out.push(':');
                    self.emit_pat(*pat, true)?;
                }
                ParamLabel::Optional(lbl) => {
                    self.out.push('?');
                    self.out.push_str(lbl.as_str());
                    self.out.push(':');
                    if let Some(def_e) = default {
                        self.out.push('(');
                        self.emit_pat(*pat, false)?;
                        self.out.push_str(" = ");
                        self.emit_expr(*def_e, false)?;
                        self.out.push(')');
                    } else {
                        self.emit_pat(*pat, true)?;
                    }
                }
            },
        }
        Ok(())
    }

    /// Emits an optional [`LetTypeConstraint`].
    ///
    /// # Arguments
    /// * `tc` - [`LetTypeConstraint`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    fn emit_let_constraint(&mut self, tc: &LetTypeConstraint) -> OlangResult<()> {
        match tc {
            LetTypeConstraint::Simple(ty) => {
                self.out.push_str(" : ");
                self.emit_type(*ty, false)?;
            }
            LetTypeConstraint::Poly { vars, ty } => {
                self.out.push_str(" : ");
                for (idx, v) in vars.iter().enumerate() {
                    if idx > 0 {
                        self.out.push(' ');
                    }
                    self.out.push('\'');
                    self.out.push_str(v);
                }
                self.out.push_str(". ");
                self.emit_type(*ty, false)?;
            }
            LetTypeConstraint::LocallyAbstract { types, ty } => {
                self.out.push_str(" : type");
                for t in types {
                    self.out.push(' ');
                    self.out.push_str(t.as_str());
                }
                self.out.push_str(". ");
                self.emit_type(*ty, false)?;
            }
            LetTypeConstraint::Coerce { ground, target } => {
                if let Some(g) = ground {
                    self.out.push_str(" : ");
                    self.emit_type(*g, false)?;
                }
                self.out.push_str(" :> ");
                self.emit_type(*target, false)?;
            }
        }
        Ok(())
    }

    /// Emits the left-hand side (`pat params [: constraint]`) of a [`LetBinding`].
    ///
    /// # Arguments
    /// * `lb` - [`LetBinding`] whose LHS is formatted.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn emit_let_binding_lhs(&mut self, lb: &LetBinding) -> OlangResult<()> {
        self.emit_pat(lb.pat, !lb.params.is_empty())?;
        for param in &lb.params {
            self.out.push(' ');
            self.emit_func_param(param)?;
        }
        if let Some(tc) = &lb.ty_constraint {
            self.emit_let_constraint(tc)?;
        }
        Ok(())
    }

    /// Emits a single [`LetBinding`].
    ///
    /// # Arguments
    /// * `lb` - [`LetBinding`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn emit_let_binding(&mut self, lb: &LetBinding) -> OlangResult<()> {
        self.emit_let_binding_lhs(lb)?;
        self.out.push_str(" = ");
        self.emit_expr(lb.expr, false)?;
        self.emit_attrs(&lb.attrs)?;
        Ok(())
    }

    /// Emits a single [`LetOpBinding`].
    ///
    /// # Arguments
    /// * `lob` - [`LetOpBinding`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn emit_letop_binding(&mut self, lob: &LetOpBinding) -> OlangResult<()> {
        self.emit_pat(lob.pat, !lob.params.is_empty())?;
        for param in &lob.params {
            self.out.push(' ');
            self.emit_func_param(param)?;
        }
        if let Some(ty) = lob.ty {
            self.out.push_str(" : ");
            self.emit_type(ty, false)?;
        }
        self.out.push_str(" = ");
        self.emit_expr(lob.expr, false)?;
        Ok(())
    }

    /// Emits an [`ExprId`], wrapping non-atomic expressions in `(...)` when `wrap_atom` is `true`.
    ///
    /// # Arguments
    /// * `id` - [`ExprId`] handle.
    /// * `wrap_atom` - `true` when rendering a `simple_expr` or operand requiring atomic precedence.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `id` is out of bounds.
    fn emit_expr(&mut self, id: ExprId, wrap_atom: bool) -> OlangResult<()> {
        let node = self.arena.get(id)?;
        let needs_parens = wrap_atom && expr_needs_parens(&node.kind);
        if needs_parens {
            self.out.push('(');
        }
        self.emit_expr_kind(&node.kind)?;
        if needs_parens {
            self.out.push(')');
        }
        Ok(())
    }

    /// Dispatches surface emission across [`Expr`] variants.
    ///
    /// # Arguments
    /// * `kind` - [`Expr`] variant to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_expr_kind(&mut self, kind: &Expr) -> OlangResult<()> {
        match kind {
            Expr::Ident(qi) => self.emit_ident_expr(qi),
            Expr::Constant(c) => self.emit_constant(c),
            Expr::Let {
                rec_flag,
                bindings,
                body,
            } => self.emit_let_expr(*rec_flag, bindings, *body)?,
            Expr::LetOp {
                let_op,
                first,
                ands,
                body,
            } => self.emit_letop_expr(let_op, first, ands, *body)?,
            Expr::LetLocalItem { item, body } => self.emit_let_local_expr(item, *body)?,
            Expr::Function(fn_e) => self.emit_function_expr(fn_e)?,
            Expr::Apply { func, args } => self.emit_apply(*func, args)?,
            Expr::Match { scrutinee, arms } => {
                self.emit_match_or_try("match ", *scrutinee, arms)?;
            }
            Expr::Try { body, arms } => self.emit_match_or_try("try ", *body, arms)?,
            Expr::IfThenElse {
                cond,
                then_br,
                else_br,
            } => self.emit_if_expr(*cond, *then_br, *else_br)?,
            Expr::Sequence { first, second } => self.emit_seq_expr(*first, *second)?,
            Expr::While { cond, body } => self.emit_while_expr(*cond, *body)?,
            Expr::For {
                var,
                start,
                dir,
                finish,
                body,
            } => {
                self.emit_for_expr(var.as_ref(), *start, *dir, *finish, *body)?;
            }
            Expr::Tuple(slots) => self.emit_tuple_expr(slots)?,
            Expr::Construct { ctor, arg } => self.emit_construct_expr(ctor, *arg)?,
            Expr::PolyVariant { tag, arg } => self.emit_poly_variant_expr(tag, *arg)?,
            Expr::Record { base, fields } => self.emit_record_expr(*base, fields)?,
            Expr::Field { base, field } => self.emit_field_expr(*base, field)?,
            Expr::SetField { base, field, value } => {
                self.emit_set_field_expr(*base, field, *value)?;
            }
            Expr::Index {
                bracket,
                op_module_path,
                custom_op,
                base,
                indices,
                assign,
            } => {
                self.emit_index_expr(
                    *bracket,
                    op_module_path.as_ref(),
                    custom_op.as_ref(),
                    *base,
                    indices,
                    *assign,
                )?;
            }
            Expr::AtomicLoc { base, field } => self.emit_atomic_loc_expr(*base, field)?,
            Expr::Array { kind: arr_k, elems } => self.emit_array_expr(*arr_k, elems)?,
            Expr::Constraint { expr, ty } => self.emit_constraint_expr(*expr, *ty)?,
            Expr::Coerce {
                expr,
                ground,
                target,
            } => self.emit_coerce_expr(*expr, *ground, *target)?,
            Expr::SendMethod { recv, method_name } => self.emit_send_expr(*recv, method_name)?,
            Expr::NewInstance(path) => self.emit_new_expr(path),
            Expr::SetInstVar { name, value } => self.emit_set_ivar_expr(name, *value)?,
            Expr::CloneObject(updates) => self.emit_clone_object_expr(updates)?,
            Expr::ImmediateObject(body) => self.emit_imm_object_expr(body)?,
            Expr::PackModule { expr, sig_ty } => {
                self.emit_pack_module_expr(*expr, sig_ty.as_ref())?;
            }
            Expr::Assert(sub) => self.emit_prefix_kw_expr("assert ", *sub)?,
            Expr::Lazy(sub) => self.emit_prefix_kw_expr("lazy ", *sub)?,
            Expr::Extension { name, payload } => self.emit_ext_expr(name, payload)?,
            Expr::Attributed { expr, attr } => self.emit_attr_expr(*expr, attr)?,
        }
        Ok(())
    }

    /// Emits `let <local_item> in body`.
    ///
    /// # Arguments
    /// * `item` - [`LocalDeclItem`].
    /// * `body` - Body [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_let_local_expr(&mut self, item: &LocalDeclItem, body: ExprId) -> OlangResult<()> {
        self.emit_local_decl_item(item)?;
        self.out.push_str(" in ");
        self.emit_expr(body, false)
    }

    /// Emits `first; second`.
    ///
    /// # Arguments
    /// * `first` - First [`ExprId`].
    /// * `second` - Second [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_seq_expr(&mut self, first: ExprId, second: ExprId) -> OlangResult<()> {
        self.emit_expr(first, true)?;
        self.out.push_str("; ");
        self.emit_expr(second, false)
    }

    /// Emits `base.field`.
    ///
    /// # Arguments
    /// * `base` - Receiver [`ExprId`].
    /// * `field` - Qualified field name.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_field_expr(
        &mut self,
        base: ExprId,
        field: &QualIdent<olang_types::compiler::LowerIdent>,
    ) -> OlangResult<()> {
        self.emit_expr(base, true)?;
        self.out.push('.');
        self.emit_qual_lower(field);
        Ok(())
    }

    /// Emits `base.field <- value`.
    ///
    /// # Arguments
    /// * `base` - Receiver [`ExprId`].
    /// * `field` - Qualified field name.
    /// * `value` - Assigned [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_set_field_expr(
        &mut self,
        base: ExprId,
        field: &QualIdent<olang_types::compiler::LowerIdent>,
        value: ExprId,
    ) -> OlangResult<()> {
        self.emit_expr(base, true)?;
        self.out.push('.');
        self.emit_qual_lower(field);
        self.out.push_str(" <- ");
        self.emit_expr(value, true)
    }

    /// Emits `[%atomic.loc base.field]`.
    ///
    /// # Arguments
    /// * `base` - Receiver [`ExprId`].
    /// * `field` - Qualified field name.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_atomic_loc_expr(
        &mut self,
        base: ExprId,
        field: &QualIdent<olang_types::compiler::LowerIdent>,
    ) -> OlangResult<()> {
        self.out.push_str("[%atomic.loc ");
        self.emit_expr(base, true)?;
        self.out.push('.');
        self.emit_qual_lower(field);
        self.out.push(']');
        Ok(())
    }

    /// Emits `recv#method_name`.
    ///
    /// # Arguments
    /// * `recv` - Receiver [`ExprId`].
    /// * `method_name` - Method identifier.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_send_expr(
        &mut self,
        recv: ExprId,
        method_name: &olang_types::compiler::LowerIdent,
    ) -> OlangResult<()> {
        self.emit_expr(recv, true)?;
        self.out.push('#');
        self.out.push_str(method_name.as_str());
        Ok(())
    }

    /// Emits `new class_path`.
    ///
    /// # Arguments
    /// * `path` - Qualified class path.
    fn emit_new_expr(&mut self, path: &QualIdent<olang_types::compiler::LowerIdent>) {
        self.out.push_str("new ");
        self.emit_qual_lower(path);
    }

    /// Emits `ivar <- value`.
    ///
    /// # Arguments
    /// * `name` - Instance variable identifier.
    /// * `value` - Assigned [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_set_ivar_expr(
        &mut self,
        name: &olang_types::compiler::LowerIdent,
        value: ExprId,
    ) -> OlangResult<()> {
        self.out.push_str(name.as_str());
        self.out.push_str(" <- ");
        self.emit_expr(value, true)
    }

    /// Emits `object ... end`.
    ///
    /// # Arguments
    /// * `body` - [`ObjectBody`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_imm_object_expr(&mut self, body: &ObjectBody) -> OlangResult<()> {
        self.out.push_str("object");
        self.emit_object_body(body)?;
        self.out.push_str(" end");
        Ok(())
    }

    /// Emits `assert e` or `lazy e`.
    ///
    /// # Arguments
    /// * `kw` - `"assert "` or `"lazy "`.
    /// * `sub` - Operand [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_prefix_kw_expr(&mut self, kw: &str, sub: ExprId) -> OlangResult<()> {
        self.out.push_str(kw);
        self.emit_expr(sub, true)
    }

    /// Emits `[%name payload]`.
    ///
    /// # Arguments
    /// * `name` - Extension name.
    /// * `payload` - [`AttrPayload`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_ext_expr(
        &mut self,
        name: &olang_types::compiler::AttrName,
        payload: &AttrPayload,
    ) -> OlangResult<()> {
        self.out.push_str("[%");
        self.out.push_str(name.as_str());
        self.emit_attr_payload(payload)?;
        self.out.push(']');
        Ok(())
    }

    /// Emits `expr [@attr]`.
    ///
    /// # Arguments
    /// * `expr` - Annotated [`ExprId`].
    /// * `attr` - [`Attribute`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_attr_expr(&mut self, expr: ExprId, attr: &Attribute) -> OlangResult<()> {
        self.emit_expr(expr, true)?;
        self.out.push(' ');
        self.emit_attribute(attr)
    }

    /// Emits a qualified value or operator identifier expression.
    ///
    /// # Arguments
    /// * `qi` - Qualified [`ValueName`].
    fn emit_ident_expr(&mut self, qi: &QualIdent<ValueName>) {
        if let Some(mp) = &qi.module_path {
            self.emit_mod_path(mp);
            self.out.push('.');
        }
        self.emit_value_name(&qi.name);
    }

    /// Emits `let [rec] b1 and b2 in body`.
    ///
    /// # Arguments
    /// * `rec_flag` - [`RecFlag`].
    /// * `bindings` - [`LetBinding`] slice.
    /// * `body` - Body [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_let_expr(
        &mut self,
        rec_flag: RecFlag,
        bindings: &[LetBinding],
        body: ExprId,
    ) -> OlangResult<()> {
        self.out.push_str(match rec_flag {
            RecFlag::NonRecursive => "let ",
            RecFlag::Recursive => "let rec ",
        });
        for (idx, lb) in bindings.iter().enumerate() {
            if idx > 0 {
                self.out.push_str(" and ");
            }
            self.emit_let_binding(lb)?;
        }
        self.out.push_str(" in ");
        self.emit_expr(body, false)
    }

    /// Emits `let* b1 and+ b2 in body`.
    ///
    /// # Arguments
    /// * `let_op` - Leading operator name.
    /// * `first` - First [`LetOpBinding`].
    /// * `ands` - Additional `(op, LetOpBinding)` pairs.
    /// * `body` - Body [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_letop_expr(
        &mut self,
        let_op: &str,
        first: &LetOpBinding,
        ands: &[(String, LetOpBinding)],
        body: ExprId,
    ) -> OlangResult<()> {
        self.out.push_str(let_op);
        self.out.push(' ');
        self.emit_letop_binding(first)?;
        for (and_op, clause) in ands {
            self.out.push(' ');
            self.out.push_str(and_op);
            self.out.push(' ');
            self.emit_letop_binding(clause)?;
        }
        self.out.push_str(" in ");
        self.emit_expr(body, false)
    }

    /// Emits `fun ... -> ...` or `function | ...`.
    ///
    /// # Arguments
    /// * `fn_e` - [`FunctionExpr`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_function_expr(&mut self, fn_e: &FunctionExpr) -> OlangResult<()> {
        match fn_e {
            FunctionExpr::Fun {
                params,
                ret_ty,
                body,
            } => {
                self.out.push_str("fun");
                for p in params {
                    self.out.push(' ');
                    self.emit_func_param(p)?;
                }
                if let Some(rt) = ret_ty {
                    self.out.push_str(" : ");
                    self.emit_type(*rt, true)?;
                }
                self.out.push_str(" -> ");
                self.emit_expr(*body, false)
            }
            FunctionExpr::Cases(arms) => {
                self.out.push_str("function");
                self.emit_match_arms(arms)
            }
        }
    }

    /// Emits `match e with ...` or `try e with ...`.
    ///
    /// # Arguments
    /// * `kw` - `"match "` or `"try "`.
    /// * `head` - Scrutinee or `try` body [`ExprId`].
    /// * `arms` - [`MatchArm`] slice.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_match_or_try(&mut self, kw: &str, head: ExprId, arms: &[MatchArm]) -> OlangResult<()> {
        self.out.push_str(kw);
        self.emit_expr(head, false)?;
        self.out.push_str(" with");
        self.emit_match_arms(arms)
    }

    /// Emits `if cond then t [else e]`.
    ///
    /// # Arguments
    /// * `cond` - Condition [`ExprId`].
    /// * `then_br` - Then-branch [`ExprId`].
    /// * `else_br` - Optional else-branch [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_if_expr(
        &mut self,
        cond: ExprId,
        then_br: ExprId,
        else_br: Option<ExprId>,
    ) -> OlangResult<()> {
        self.out.push_str("if ");
        self.emit_expr(cond, false)?;
        self.out.push_str(" then ");
        self.emit_expr(then_br, true)?;
        if let Some(eb) = else_br {
            self.out.push_str(" else ");
            self.emit_expr(eb, true)?;
        }
        Ok(())
    }

    /// Emits `while cond do body done`.
    ///
    /// # Arguments
    /// * `cond` - Loop condition [`ExprId`].
    /// * `body` - Loop body [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_while_expr(&mut self, cond: ExprId, body: ExprId) -> OlangResult<()> {
        self.out.push_str("while ");
        self.emit_expr(cond, false)?;
        self.out.push_str(" do ");
        self.emit_expr(body, false)?;
        self.out.push_str(" done");
        Ok(())
    }

    /// Emits `for var = start (to | downto) finish do body done`.
    ///
    /// # Arguments
    /// * `var` - Optional loop binder.
    /// * `start` - Lower/initial bound [`ExprId`].
    /// * `dir` - [`DirectionFlag`].
    /// * `finish` - Final bound [`ExprId`].
    /// * `body` - Loop body [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_for_expr(
        &mut self,
        var: Option<&olang_types::compiler::LowerIdent>,
        start: ExprId,
        dir: DirectionFlag,
        finish: ExprId,
        body: ExprId,
    ) -> OlangResult<()> {
        self.out.push_str("for ");
        match var {
            Some(v) => self.out.push_str(v.as_str()),
            None => self.out.push('_'),
        }
        self.out.push_str(" = ");
        self.emit_expr(start, false)?;
        self.out.push_str(match dir {
            DirectionFlag::Upto => " to ",
            DirectionFlag::Downto => " downto ",
        });
        self.emit_expr(finish, false)?;
        self.out.push_str(" do ");
        self.emit_expr(body, false)?;
        self.out.push_str(" done");
        Ok(())
    }

    /// Emits `(e1, ~lbl:e2, ...)` tuple expressions.
    ///
    /// # Arguments
    /// * `slots` - Tuple slot slice.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_tuple_expr(
        &mut self,
        slots: &[(Option<olang_types::compiler::LabelIdent>, ExprId)],
    ) -> OlangResult<()> {
        self.out.push('(');
        for (idx, (lbl, sub)) in slots.iter().enumerate() {
            if idx > 0 {
                self.out.push_str(", ");
            }
            if let Some(l) = lbl {
                self.out.push('~');
                self.out.push_str(l.as_str());
                self.out.push(':');
            }
            self.emit_expr(*sub, true)?;
        }
        self.out.push(')');
        Ok(())
    }

    /// Emits `` `Tag [arg] `` polymorphic variant expressions.
    ///
    /// # Arguments
    /// * `tag` - Variant tag name.
    /// * `arg` - Optional payload [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_poly_variant_expr(
        &mut self,
        tag: &olang_types::compiler::PolyVarName,
        arg: Option<ExprId>,
    ) -> OlangResult<()> {
        self.out.push('`');
        self.out.push_str(tag.as_str());
        if let Some(sub) = arg {
            self.out.push(' ');
            self.emit_expr(sub, true)?;
        }
        Ok(())
    }

    /// Emits `{ [base with] f1 = e1; ... }` record expressions.
    ///
    /// # Arguments
    /// * `base` - Optional functional-update base [`ExprId`].
    /// * `fields` - Record field initializers.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_record_expr(
        &mut self,
        base: Option<ExprId>,
        fields: &[RecordExprField],
    ) -> OlangResult<()> {
        self.out.push_str("{ ");
        if let Some(b) = base {
            self.emit_expr(b, true)?;
            self.out.push_str(" with ");
        }
        for (idx, rf) in fields.iter().enumerate() {
            if idx > 0 {
                self.out.push_str("; ");
            }
            self.emit_record_expr_field(rf)?;
        }
        self.out.push_str(" }");
        Ok(())
    }

    /// Emits `[| ... |]` or `[|: ... :|]` array expressions.
    ///
    /// # Arguments
    /// * `arr_k` - [`ArrayKind`].
    /// * `elems` - Element [`ExprId`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_array_expr(&mut self, arr_k: ArrayKind, elems: &[ExprId]) -> OlangResult<()> {
        self.emit_array_delim_open(arr_k, elems.is_empty());
        for (idx, &el) in elems.iter().enumerate() {
            if idx > 0 {
                self.out.push_str("; ");
            }
            self.emit_expr(el, true)?;
        }
        self.emit_array_delim_close(arr_k, elems.is_empty());
        Ok(())
    }

    /// Emits `[]`, `h :: t`, or `Ctor arg` constructor expressions.
    ///
    /// # Arguments
    /// * `ctor` - [`ConstructorHead`].
    /// * `arg` - Optional payload [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_construct_expr(
        &mut self,
        ctor: &ConstructorHead<ExprId>,
        arg: Option<ExprId>,
    ) -> OlangResult<()> {
        match ctor {
            ConstructorHead::Nil => self.out.push_str("[]"),
            ConstructorHead::Cons(hd, tl) => {
                self.emit_expr(*hd, true)?;
                self.out.push_str(" :: ");
                self.emit_expr(*tl, true)?;
            }
            ConstructorHead::Named(path) => {
                self.emit_qual_upper(path);
                if let Some(sub) = arg {
                    self.out.push(' ');
                    self.emit_expr(sub, true)?;
                }
            }
        }
        Ok(())
    }

    /// Emits `base.(i)` / `base.M.%(i1; i2) <- rhs` indexing expressions.
    ///
    /// # Arguments
    /// * `bracket` - [`IndexBracket`].
    /// * `op_module_path` - Optional module path qualifying the indexing operator.
    /// * `custom_op` - Optional custom indexing symbol.
    /// * `base` - Indexed container [`ExprId`].
    /// * `indices` - Index [`ExprId`]s.
    /// * `assign` - Optional assigned [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_index_expr(
        &mut self,
        bracket: IndexBracket,
        op_module_path: Option<&ModPath>,
        custom_op: Option<&olang_types::compiler::OperatorIdent>,
        base: ExprId,
        indices: &[ExprId],
        assign: Option<ExprId>,
    ) -> OlangResult<()> {
        self.emit_expr(base, true)?;
        self.out.push('.');
        if let Some(mp) = op_module_path {
            self.emit_mod_path(mp);
            self.out.push('.');
        }
        if let Some(op) = custom_op {
            self.out.push_str(op.as_str());
        }
        let (l_br, r_br) = match bracket {
            IndexBracket::Paren => ('(', ')'),
            IndexBracket::Bracket => ('[', ']'),
            IndexBracket::Brace => ('{', '}'),
        };
        let idx_sep = if custom_op.is_some() || op_module_path.is_some() {
            "; "
        } else {
            ", "
        };
        self.out.push(l_br);
        for (idx, &ix) in indices.iter().enumerate() {
            if idx > 0 {
                self.out.push_str(idx_sep);
            }
            self.emit_expr(ix, false)?;
        }
        self.out.push(r_br);
        if let Some(rhs) = assign {
            self.out.push_str(" <- ");
            self.emit_expr(rhs, true)?;
        }
        Ok(())
    }

    /// Emits `(expr : ty)` type-constraint expressions.
    ///
    /// # Arguments
    /// * `expr` - Constrained [`ExprId`].
    /// * `ty` - Target [`TypeExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_constraint_expr(&mut self, expr: ExprId, ty: TypeExprId) -> OlangResult<()> {
        self.out.push('(');
        self.emit_expr(expr, false)?;
        self.out.push_str(" : ");
        self.emit_type(ty, false)?;
        self.out.push(')');
        Ok(())
    }

    /// Emits `(expr [: ground] :> target)` coercion expressions.
    ///
    /// # Arguments
    /// * `expr` - Coerced [`ExprId`].
    /// * `ground` - Optional ground [`TypeExprId`].
    /// * `target` - Target supertype [`TypeExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_coerce_expr(
        &mut self,
        expr: ExprId,
        ground: Option<TypeExprId>,
        target: TypeExprId,
    ) -> OlangResult<()> {
        self.out.push('(');
        self.emit_expr(expr, false)?;
        if let Some(g) = ground {
            self.out.push_str(" : ");
            self.emit_type(g, false)?;
        }
        self.out.push_str(" :> ");
        self.emit_type(target, false)?;
        self.out.push(')');
        Ok(())
    }

    /// Emits `{< x = e1; ... >}` functional object-clone expressions.
    ///
    /// # Arguments
    /// * `updates` - Instance-variable update pairs.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_clone_object_expr(
        &mut self,
        updates: &[(olang_types::compiler::LowerIdent, ExprId)],
    ) -> OlangResult<()> {
        self.out.push_str("{< ");
        for (idx, (name, val)) in updates.iter().enumerate() {
            if idx > 0 {
                self.out.push_str("; ");
            }
            self.out.push_str(name.as_str());
            self.out.push_str(" = ");
            self.emit_expr(*val, true)?;
        }
        self.out.push_str(" >}");
        Ok(())
    }

    /// Emits `(module M [: S])` packed-module expressions.
    ///
    /// # Arguments
    /// * `expr` - Packed [`ModExprId`].
    /// * `sig_ty` - Optional [`PackageType`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid child IDs.
    fn emit_pack_module_expr(
        &mut self,
        expr: ModExprId,
        sig_ty: Option<&PackageType>,
    ) -> OlangResult<()> {
        self.out.push_str("(module ");
        self.emit_mod_expr(expr)?;
        if let Some(pkg) = sig_ty {
            self.out.push_str(" : ");
            self.emit_package_type(pkg)?;
        }
        self.out.push(')');
        Ok(())
    }

    /// Emits function or operator application (`func arg1 ...`).
    ///
    /// # Arguments
    /// * `func` - Callee [`ExprId`].
    /// * `args` - Applied [`CallArg`] slice.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid expression IDs.
    fn emit_apply(&mut self, func: ExprId, args: &[CallArg]) -> OlangResult<()> {
        self.emit_expr(func, true)?;
        for arg in args {
            self.out.push(' ');
            match &arg.label {
                ParamLabel::Nolabel => self.emit_expr(arg.expr, true)?,
                ParamLabel::Labeled(lbl) => {
                    self.out.push('~');
                    self.out.push_str(lbl.as_str());
                    self.out.push(':');
                    self.emit_expr(arg.expr, true)?;
                }
                ParamLabel::Optional(lbl) => {
                    self.out.push('?');
                    self.out.push_str(lbl.as_str());
                    self.out.push(':');
                    self.emit_expr(arg.expr, true)?;
                }
            }
        }
        Ok(())
    }

    /// Emits `| pat [when guard] -> rhs` match arms, parenthesizing nested `match`/`function`/`try` RHS arms so outer `|` never attaches inside.
    ///
    /// # Arguments
    /// * `arms` - Slice of [`MatchArm`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn emit_match_arms(&mut self, arms: &[MatchArm]) -> OlangResult<()> {
        for arm in arms {
            self.out.push_str(" | ");
            self.emit_pat(arm.pat, false)?;
            if let Some(g) = arm.guard {
                self.out.push_str(" when ");
                self.emit_expr(g, true)?;
            }
            self.out.push_str(" -> ");
            match arm.rhs {
                MatchRhs::RefutationDot => self.out.push('.'),
                MatchRhs::Expr(rhs_e) => self.emit_expr(rhs_e, true)?,
            }
        }
        Ok(())
    }

    /// Emits one [`RecordExprField`].
    ///
    /// # Arguments
    /// * `rf` - [`RecordExprField`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid expression IDs.
    fn emit_record_expr_field(&mut self, rf: &RecordExprField) -> OlangResult<()> {
        self.emit_qual_lower(&rf.field);
        if let Some(val) = rf.value {
            self.out.push_str(" = ");
            self.emit_expr(val, true)?;
        }
        Ok(())
    }

    /// Emits an OCaml 5.5 [`LocalDeclItem`] (`let type ...`, `let module ...`, `let open ...`, etc.) without trailing ` in `.
    ///
    /// # Arguments
    /// * `item` - [`LocalDeclItem`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn emit_local_decl_item(&mut self, item: &LocalDeclItem) -> OlangResult<()> {
        match item {
            LocalDeclItem::Type { rec_flag, decls } => {
                self.out.push_str(match rec_flag {
                    RecFlag::Recursive => "let type ",
                    RecFlag::NonRecursive => "let nonrec type ",
                });
                self.emit_type_decls_body(decls)?;
            }
            LocalDeclItem::Module(mb) => {
                self.out.push_str("let module ");
                self.emit_module_binding_body(mb)?;
            }
            LocalDeclItem::ModuleType { name, sig_ty } => {
                self.out.push_str("let module type ");
                self.emit_mod_type_name(name);
                if let Some(mt) = sig_ty {
                    self.out.push_str(" = ");
                    self.emit_mod_type(*mt)?;
                }
            }
            LocalDeclItem::Class(cds) => {
                self.out.push_str("let class ");
                self.emit_class_decls(cds)?;
            }
            LocalDeclItem::ClassType(cts) => {
                self.out.push_str("let class type ");
                self.emit_class_type_decls(cts, " = ")?;
            }
            LocalDeclItem::Exception(exn) => {
                self.out.push_str("let exception ");
                self.emit_exception_decl(exn)?;
            }
            LocalDeclItem::Open {
                override_flag,
                expr,
            } => {
                self.out.push_str(match override_flag {
                    OverrideFlag::Fresh => "let open ",
                    OverrideFlag::Override => "let open! ",
                });
                self.emit_mod_expr(*expr)?;
            }
        }
        Ok(())
    }

    /// Emits an [`ObjectBody`] (`(self) val ... method ...`).
    ///
    /// # Arguments
    /// * `body` - [`ObjectBody`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn emit_object_body(&mut self, body: &ObjectBody) -> OlangResult<()> {
        if let Some(sp) = body.self_pat {
            self.out.push(' ');
            let is_constraint = matches!(self.arena.get(sp)?.kind, Pattern::Constraint { .. });
            if !is_constraint {
                self.out.push('(');
            }
            self.emit_pat(sp, false)?;
            if !is_constraint {
                self.out.push(')');
            }
        }
        for f in &body.fields {
            self.out.push(' ');
            self.emit_class_field(f)?;
        }
        Ok(())
    }

    /// Emits a single [`ClassField`].
    ///
    /// # Arguments
    /// * `f` - [`ClassField`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn emit_class_field(&mut self, f: &ClassField) -> OlangResult<()> {
        match f {
            ClassField::Inherit {
                override_flag,
                class_expr,
                alias,
            } => {
                self.out.push_str(match override_flag {
                    OverrideFlag::Fresh => "inherit ",
                    OverrideFlag::Override => "inherit! ",
                });
                self.emit_class_expr(*class_expr)?;
                if let Some(a) = alias {
                    self.out.push_str(" as ");
                    self.out.push_str(a.as_str());
                }
            }
            ClassField::Val {
                override_flag,
                mutable_flag,
                virtual_flag,
                name,
                ty,
                init,
            } => {
                self.out.push_str(match override_flag {
                    OverrideFlag::Fresh => "val ",
                    OverrideFlag::Override => "val! ",
                });
                if *mutable_flag == MutableFlag::Mutable {
                    self.out.push_str("mutable ");
                }
                if *virtual_flag == VirtualFlag::Virtual {
                    self.out.push_str("virtual ");
                }
                self.out.push_str(name.as_str());
                if let Some(t) = ty {
                    self.out.push_str(" : ");
                    self.emit_type(*t, false)?;
                }
                if let Some(e) = init {
                    self.out.push_str(" = ");
                    self.emit_expr(*e, false)?;
                }
            }
            ClassField::Method {
                override_flag,
                private_flag,
                virtual_flag,
                name,
                params,
                ty,
                body: mbody,
            } => {
                self.out.push_str(match override_flag {
                    OverrideFlag::Fresh => "method ",
                    OverrideFlag::Override => "method! ",
                });
                if *private_flag == PrivateFlag::Private {
                    self.out.push_str("private ");
                }
                if *virtual_flag == VirtualFlag::Virtual {
                    self.out.push_str("virtual ");
                }
                self.out.push_str(name.as_str());
                for p in params {
                    self.out.push(' ');
                    self.emit_func_param(p)?;
                }
                if let Some(tc) = ty {
                    self.emit_let_constraint(tc)?;
                }
                if let Some(e) = mbody {
                    self.out.push_str(" = ");
                    self.emit_expr(*e, false)?;
                }
            }
            ClassField::Initializer(e) => {
                self.out.push_str("initializer ");
                self.emit_expr(*e, false)?;
            }
            ClassField::Constraint(t1, t2) => {
                self.out.push_str("constraint ");
                self.emit_type(*t1, false)?;
                self.out.push_str(" = ");
                self.emit_type(*t2, false)?;
            }
            ClassField::FloatingAttr(attr) => self.emit_attribute(attr)?,
            ClassField::Extension { name, payload } => {
                self.out.push_str("[%%");
                self.out.push_str(name.as_str());
                self.emit_attr_payload(payload)?;
                self.out.push(']');
            }
            ClassField::Attributed { field, attrs } => {
                self.emit_class_field(field)?;
                self.emit_attrs(attrs)?;
            }
        }
        Ok(())
    }

    /// Emits formal [`TypeParam`]s (`'a ` or `('a, +'b) `).
    ///
    /// # Arguments
    /// * `params` - Slice of [`TypeParam`]s.
    /// * `bracketed` - `true` for `[ 'a, 'b ] ` class parameters, `false` for `('a, 'b) ` type parameters.
    fn emit_type_params(&mut self, params: &[TypeParam], bracketed: bool) {
        if params.is_empty() {
            return;
        }
        if bracketed {
            self.out.push('[');
            for (idx, tp) in params.iter().enumerate() {
                if idx > 0 {
                    self.out.push_str(", ");
                }
                self.emit_single_type_param(tp);
            }
            self.out.push_str("] ");
        } else if let [only] = params {
            self.emit_single_type_param(only);
            self.out.push(' ');
        } else {
            self.out.push('(');
            for (idx, tp) in params.iter().enumerate() {
                if idx > 0 {
                    self.out.push_str(", ");
                }
                self.emit_single_type_param(tp);
            }
            self.out.push_str(") ");
        }
    }

    /// Emits one [`TypeParam`].
    ///
    /// # Arguments
    /// * `tp` - [`TypeParam`] to format.
    fn emit_single_type_param(&mut self, tp: &TypeParam) {
        match tp.variance {
            Variance::Invariant => {}
            Variance::Covariant => self.out.push('+'),
            Variance::Contravariant => self.out.push('-'),
            Variance::Bivariant => self.out.push_str("+-"),
        }
        if tp.injectivity == InjectivityFlag::Injective {
            self.out.push('!');
        }
        match &tp.name {
            Some(tv) => {
                self.out.push('\'');
                self.out.push_str(tv);
            }
            None => self.out.push('_'),
        }
    }

    /// Emits `and`-separated [`TypeDecl`]s after `type [nonrec] `.
    ///
    /// # Arguments
    /// * `decls` - Slice of [`TypeDecl`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    fn emit_type_decls_body(&mut self, decls: &[TypeDecl]) -> OlangResult<()> {
        for (idx, d) in decls.iter().enumerate() {
            if idx > 0 {
                self.out.push_str(" and ");
            }
            self.emit_type_params(&d.params, false);
            self.out.push_str(d.name.as_str());
            if let Some(m) = d.manifest {
                self.out.push_str(" = ");
                if d.private_flag == PrivateFlag::Private
                    && matches!(d.kind, TypeDeclKind::Abstract)
                {
                    self.out.push_str("private ");
                }
                self.emit_type(m, false)?;
            }
            self.emit_type_repr_suffix(d.private_flag, &d.kind)?;
            for &(lhs, rhs) in &d.constraints {
                self.out.push_str(" constraint ");
                self.emit_type(lhs, false)?;
                self.out.push_str(" = ");
                self.emit_type(rhs, false)?;
            }
            self.emit_attrs(&d.attrs)?;
        }
        Ok(())
    }

    /// Emits the `= [private] kind` representation suffix of a [`TypeDecl`] or [`WithConstraint::TypeRebind`].
    ///
    /// # Arguments
    /// * `private_flag` - [`PrivateFlag`] on the representation.
    /// * `kind` - [`TypeDeclKind`] body.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    fn emit_type_repr_suffix(
        &mut self,
        private_flag: PrivateFlag,
        kind: &TypeDeclKind,
    ) -> OlangResult<()> {
        match kind {
            TypeDeclKind::Abstract => {}
            TypeDeclKind::Open => {
                self.out.push_str(" = ");
                if private_flag == PrivateFlag::Private {
                    self.out.push_str("private ");
                }
                self.out.push_str("..");
            }
            TypeDeclKind::External(tag) => {
                self.out.push_str(" = external \"");
                for b in tag.as_str().bytes() {
                    self.emit_escaped_byte(b, false);
                }
                self.out.push('"');
            }
            TypeDeclKind::Record(fields) => {
                self.out.push_str(" = ");
                if private_flag == PrivateFlag::Private {
                    self.out.push_str("private ");
                }
                self.emit_record_field_decls(fields)?;
            }
            TypeDeclKind::Variant(ctors) => {
                self.out.push_str(" = ");
                if private_flag == PrivateFlag::Private {
                    self.out.push_str("private ");
                }
                for c in ctors {
                    self.out.push_str("| ");
                    self.emit_constructor_decl(c)?;
                    self.out.push(' ');
                }
            }
        }
        Ok(())
    }

    /// Emits `{ [mutable] f : ty [@atomic]; ... }` record field declarations.
    ///
    /// # Arguments
    /// * `fields` - Slice of [`RecordFieldDecl`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    fn emit_record_field_decls(&mut self, fields: &[RecordFieldDecl]) -> OlangResult<()> {
        self.out.push_str("{ ");
        for (idx, rf) in fields.iter().enumerate() {
            if idx > 0 {
                self.out.push_str("; ");
            }
            if rf.mutable_flag == MutableFlag::Mutable {
                self.out.push_str("mutable ");
            }
            self.out.push_str(rf.name.as_str());
            self.out.push_str(" : ");
            self.emit_type(rf.ty, false)?;
            self.emit_attrs(&rf.attrs)?;
        }
        self.out.push_str(" }");
        Ok(())
    }

    /// Emits a single [`ConstructorDecl`].
    ///
    /// # Arguments
    /// * `c` - [`ConstructorDecl`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    fn emit_constructor_decl(&mut self, c: &ConstructorDecl) -> OlangResult<()> {
        self.out.push_str(c.name.as_str());
        if let Some(ret) = c.gadt_ret {
            self.out.push_str(" : ");
            if !c.explicit_type_vars.is_empty() {
                self.out.push_str("type ");
                for (idx, tv) in c.explicit_type_vars.iter().enumerate() {
                    if idx > 0 {
                        self.out.push(' ');
                    }
                    self.out.push_str(tv.as_str());
                }
                self.out.push_str(". ");
            } else if !c.vars.is_empty() {
                for (idx, v) in c.vars.iter().enumerate() {
                    if idx > 0 {
                        self.out.push(' ');
                    }
                    self.out.push('\'');
                    self.out.push_str(v);
                }
                self.out.push_str(". ");
            }
            match &c.args {
                ConstructorArgs::Tuple(ts) if ts.is_empty() => {}
                ConstructorArgs::Tuple(ts) => {
                    for (idx, &t) in ts.iter().enumerate() {
                        if idx > 0 {
                            self.out.push_str(" * ");
                        }
                        self.emit_type(t, true)?;
                    }
                    self.out.push_str(" -> ");
                }
                ConstructorArgs::InlineRecord(fields) => {
                    self.emit_record_field_decls(fields)?;
                    self.out.push_str(" -> ");
                }
            }
            self.emit_type(ret, true)?;
        } else {
            match &c.args {
                ConstructorArgs::Tuple(ts) if ts.is_empty() => {}
                ConstructorArgs::Tuple(ts) => {
                    self.out.push_str(" of ");
                    for (idx, &t) in ts.iter().enumerate() {
                        if idx > 0 {
                            self.out.push_str(" * ");
                        }
                        self.emit_type(t, true)?;
                    }
                }
                ConstructorArgs::InlineRecord(fields) => {
                    self.out.push_str(" of ");
                    self.emit_record_field_decls(fields)?;
                }
            }
        }
        self.emit_attrs(&c.attrs)?;
        Ok(())
    }

    /// Emits a [`TypeExtension`] (`type _ Effect.t += ...`) after `type `.
    ///
    /// # Arguments
    /// * `ext` - [`TypeExtension`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    fn emit_type_extension(&mut self, ext: &TypeExtension) -> OlangResult<()> {
        self.emit_type_params(&ext.params, false);
        self.emit_qual_lower(&ext.path);
        self.out.push_str(" += ");
        if ext.private_flag == PrivateFlag::Private {
            self.out.push_str("private ");
        }
        for c in &ext.constructors {
            self.out.push_str("| ");
            self.emit_constructor_decl(c)?;
            self.out.push(' ');
        }
        self.emit_attrs(&ext.attrs)?;
        Ok(())
    }

    /// Emits an [`ExceptionDecl`] after `exception `.
    ///
    /// # Arguments
    /// * `exn` - [`ExceptionDecl`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    fn emit_exception_decl(&mut self, exn: &ExceptionDecl) -> OlangResult<()> {
        match &exn.kind {
            ExceptionDeclKind::Rebind(target) => {
                self.out.push_str(exn.name.as_str());
                self.out.push_str(" = ");
                self.emit_qual_upper(target);
            }
            ExceptionDeclKind::Constructor { args, gadt_ret } => {
                let synth = ConstructorDecl {
                    name: exn.name.clone(),
                    vars: Vec::new(),
                    explicit_type_vars: Vec::new(),
                    args: args.clone(),
                    gadt_ret: *gadt_ret,
                    attrs: Vec::new(),
                    span: exn.span,
                };
                self.emit_constructor_decl(&synth)?;
            }
        }
        self.emit_attrs(&exn.attrs)?;
        Ok(())
    }

    /// Emits an [`ExternalDecl`] after `external `.
    ///
    /// # Arguments
    /// * `ext` - [`ExternalDecl`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    fn emit_external_decl(&mut self, ext: &ExternalDecl) -> OlangResult<()> {
        self.emit_value_name(&ext.name);
        self.out.push_str(" : ");
        self.emit_type(ext.ty, false)?;
        self.out.push_str(" =");
        for sym in &ext.primitives {
            self.out.push_str(" \"");
            for b in sym.bytes() {
                self.emit_escaped_byte(b, false);
            }
            self.out.push('"');
        }
        self.emit_attrs(&ext.attrs)?;
        Ok(())
    }

    /// Emits a [`FunctorParam`].
    ///
    /// # Arguments
    /// * `fp` - [`FunctorParam`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid module-type IDs.
    fn emit_functor_param(&mut self, fp: &FunctorParam) -> OlangResult<()> {
        match fp {
            FunctorParam::Unit => self.out.push_str("()"),
            FunctorParam::Named { name, sig_ty } => {
                self.out.push('(');
                match name {
                    Some(u) => self.out.push_str(u.as_str()),
                    None => self.out.push('_'),
                }
                self.out.push_str(" : ");
                self.emit_mod_type(*sig_ty)?;
                self.out.push(')');
            }
        }
        Ok(())
    }

    /// Emits a [`ModExprId`].
    ///
    /// # Arguments
    /// * `id` - [`ModExprId`] handle.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn emit_mod_expr(&mut self, id: ModExprId) -> OlangResult<()> {
        let node = self.arena.get(id)?;
        match &node.kind {
            ModExpr::Path(mp) => self.emit_mod_path(mp),
            ModExpr::Struct(items) => {
                self.out.push_str("struct\n");
                self.emit_struct_items(items, true)?;
                self.out.push_str("end");
            }
            ModExpr::Functor { param, body } => {
                self.out.push_str("functor ");
                self.emit_functor_param(param)?;
                self.out.push_str(" -> ");
                self.emit_mod_expr(*body)?;
            }
            ModExpr::Apply { functor, arg } => {
                self.emit_mod_expr(*functor)?;
                self.out.push('(');
                if let Some(a) = arg {
                    self.emit_mod_expr(*a)?;
                }
                self.out.push(')');
            }
            ModExpr::Constraint { expr, sig_ty } => {
                self.out.push('(');
                self.emit_mod_expr(*expr)?;
                self.out.push_str(" : ");
                self.emit_mod_type(*sig_ty)?;
                self.out.push(')');
            }
            ModExpr::Unpack { expr, sig_ty } => {
                self.out.push_str("(val ");
                self.emit_expr(*expr, false)?;
                if let Some(pkg) = sig_ty {
                    self.out.push_str(" : ");
                    self.emit_package_type(pkg)?;
                }
                self.out.push(')');
            }
            ModExpr::Extension { name, payload } => {
                self.out.push_str("[%");
                self.out.push_str(name.as_str());
                self.emit_attr_payload(payload)?;
                self.out.push(']');
            }
        }
        Ok(())
    }

    /// Emits a [`ModTypeId`].
    ///
    /// # Arguments
    /// * `id` - [`ModTypeId`] handle.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn emit_mod_type(&mut self, id: ModTypeId) -> OlangResult<()> {
        let node = self.arena.get(id)?;
        match &node.kind {
            ModType::Path(p) => self.emit_qual_mod_type(p),
            ModType::Sig(items) => {
                self.out.push_str("sig\n");
                self.emit_sig_items(items, true)?;
                self.out.push_str("end");
            }
            ModType::Functor { param, result } => {
                self.out.push_str("functor ");
                self.emit_functor_param(param)?;
                self.out.push_str(" -> ");
                self.emit_mod_type(*result)?;
            }
            ModType::With { base, constraints } => {
                self.out.push('(');
                self.emit_mod_type(*base)?;
                self.out.push_str(" with ");
                for (idx, wc) in constraints.iter().enumerate() {
                    if idx > 0 {
                        self.out.push_str(" and ");
                    }
                    self.emit_with_constraint(wc)?;
                }
                self.out.push(')');
            }
            ModType::ModuleTypeOf(me) => {
                self.out.push_str("(module type of ");
                self.emit_mod_expr(*me)?;
                self.out.push(')');
            }
            ModType::Alias(mp) => self.emit_mod_path(mp),
            ModType::Extension { name, payload } => {
                self.out.push_str("[%");
                self.out.push_str(name.as_str());
                self.emit_attr_payload(payload)?;
                self.out.push(']');
            }
        }
        Ok(())
    }

    /// Emits one [`WithConstraint`].
    ///
    /// # Arguments
    /// * `wc` - [`WithConstraint`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    fn emit_with_constraint(&mut self, wc: &WithConstraint) -> OlangResult<()> {
        match wc {
            WithConstraint::TypeEq {
                params,
                path,
                private_flag,
                ty,
            } => {
                self.out.push_str("type ");
                self.emit_type_params(params, false);
                self.emit_qual_lower(path);
                self.out.push_str(" = ");
                if *private_flag == PrivateFlag::Private {
                    self.out.push_str("private ");
                }
                self.emit_type(*ty, false)?;
            }
            WithConstraint::TypeSubst { params, path, ty } => {
                self.out.push_str("type ");
                self.emit_type_params(params, false);
                self.emit_qual_lower(path);
                self.out.push_str(" := ");
                self.emit_type(*ty, false)?;
            }
            WithConstraint::ModuleEq { path, target } => {
                self.out.push_str("module ");
                self.emit_mod_path(path);
                self.out.push_str(" = ");
                self.emit_mod_path(target);
            }
            WithConstraint::ModuleSubst { path, target } => {
                self.out.push_str("module ");
                self.emit_mod_path(path);
                self.out.push_str(" := ");
                self.emit_mod_path(target);
            }
            WithConstraint::TypeRebind {
                params,
                path,
                manifest,
                private_flag,
                kind,
            } => {
                self.out.push_str("type ");
                self.emit_type_params(params, false);
                self.emit_qual_lower(path);
                self.out.push_str(" = ");
                self.emit_type(*manifest, false)?;
                self.emit_type_repr_suffix(*private_flag, kind)?;
            }
            WithConstraint::ModuleTypeEq { path, sig_ty } => {
                self.out.push_str("module type ");
                self.emit_qual_mod_type(path);
                self.out.push_str(" = ");
                self.emit_mod_type(*sig_ty)?;
            }
            WithConstraint::ModuleTypeSubst { path, sig_ty } => {
                self.out.push_str("module type ");
                self.emit_qual_mod_type(path);
                self.out.push_str(" := ");
                self.emit_mod_type(*sig_ty)?;
            }
        }
        Ok(())
    }

    /// Emits a [`ModuleBinding`] after `module `.
    ///
    /// # Arguments
    /// * `mb` - [`ModuleBinding`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn emit_module_binding_body(&mut self, mb: &ModuleBinding) -> OlangResult<()> {
        match &mb.name {
            Some(u) => self.out.push_str(u.as_str()),
            None => self.out.push('_'),
        }
        for fp in &mb.params {
            self.out.push(' ');
            self.emit_functor_param(fp)?;
        }
        if let Some(st) = mb.sig_ty {
            self.out.push_str(" : ");
            self.emit_mod_type(st)?;
        }
        self.out.push_str(" = ");
        self.emit_mod_expr(mb.expr)?;
        self.emit_attrs(&mb.attrs)?;
        Ok(())
    }

    /// Emits a [`ClassExprId`].
    ///
    /// # Arguments
    /// * `id` - [`ClassExprId`] handle.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn emit_class_expr(&mut self, id: ClassExprId) -> OlangResult<()> {
        let node = self.arena.get(id)?;
        match &node.kind {
            ClassExpr::Path { args, path } => {
                if !args.is_empty() {
                    self.out.push('[');
                    for (idx, &a) in args.iter().enumerate() {
                        if idx > 0 {
                            self.out.push_str(", ");
                        }
                        self.emit_type(a, false)?;
                    }
                    self.out.push_str("] ");
                }
                self.emit_qual_lower(path);
            }
            ClassExpr::Structure(body) => {
                self.out.push_str("object");
                self.emit_object_body(body)?;
                self.out.push_str(" end");
            }
            ClassExpr::Fun { param, body } => {
                self.out.push_str("fun ");
                self.emit_func_param(param)?;
                self.out.push_str(" -> ");
                self.emit_class_expr(*body)?;
            }
            ClassExpr::Apply { class_expr, args } => {
                self.emit_class_expr(*class_expr)?;
                for arg in args {
                    self.out.push(' ');
                    match &arg.label {
                        ParamLabel::Nolabel => self.emit_expr(arg.expr, true)?,
                        ParamLabel::Labeled(l) => {
                            self.out.push('~');
                            self.out.push_str(l.as_str());
                            self.out.push(':');
                            self.emit_expr(arg.expr, true)?;
                        }
                        ParamLabel::Optional(l) => {
                            self.out.push('?');
                            self.out.push_str(l.as_str());
                            self.out.push(':');
                            self.emit_expr(arg.expr, true)?;
                        }
                    }
                }
            }
            ClassExpr::Let {
                rec_flag,
                bindings,
                body,
            } => {
                self.out.push_str(match rec_flag {
                    RecFlag::NonRecursive => "let ",
                    RecFlag::Recursive => "let rec ",
                });
                for (idx, lb) in bindings.iter().enumerate() {
                    if idx > 0 {
                        self.out.push_str(" and ");
                    }
                    self.emit_let_binding(lb)?;
                }
                self.out.push_str(" in ");
                self.emit_class_expr(*body)?;
            }
            ClassExpr::Constraint {
                class_expr,
                class_ty,
            } => {
                self.out.push('(');
                self.emit_class_expr(*class_expr)?;
                self.out.push_str(" : ");
                self.emit_class_type(*class_ty)?;
                self.out.push(')');
            }
            ClassExpr::Extension { name, payload } => {
                self.out.push_str("[%");
                self.out.push_str(name.as_str());
                self.emit_attr_payload(payload)?;
                self.out.push(']');
            }
        }
        Ok(())
    }

    /// Emits a [`ClassTypeId`].
    ///
    /// # Arguments
    /// * `id` - [`ClassTypeId`] handle.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn emit_class_type(&mut self, id: ClassTypeId) -> OlangResult<()> {
        let node = self.arena.get(id)?;
        match &node.kind {
            ClassType::Path { args, path } => {
                if !args.is_empty() {
                    self.out.push('[');
                    for (idx, &a) in args.iter().enumerate() {
                        if idx > 0 {
                            self.out.push_str(", ");
                        }
                        self.emit_type(a, false)?;
                    }
                    self.out.push_str("] ");
                }
                self.emit_qual_lower(path);
            }
            ClassType::Signature { self_ty, fields } => {
                self.out.push_str("object");
                if let Some(st) = self_ty {
                    self.out.push_str(" (");
                    self.emit_type(*st, false)?;
                    self.out.push(')');
                }
                for f in fields {
                    self.out.push(' ');
                    self.emit_class_sig_field(f)?;
                }
                self.out.push_str(" end");
            }
            ClassType::Arrow {
                label,
                domain,
                codomain,
            } => {
                match label {
                    ParamLabel::Nolabel => {}
                    ParamLabel::Labeled(l) => {
                        self.out.push_str(l.as_str());
                        self.out.push(':');
                    }
                    ParamLabel::Optional(l) => {
                        self.out.push('?');
                        self.out.push_str(l.as_str());
                        self.out.push(':');
                    }
                }
                self.emit_type(*domain, true)?;
                self.out.push_str(" -> ");
                self.emit_class_type(*codomain)?;
            }
            ClassType::Extension { name, payload } => {
                self.out.push_str("[%");
                self.out.push_str(name.as_str());
                self.emit_attr_payload(payload)?;
                self.out.push(']');
            }
        }
        Ok(())
    }

    /// Emits a single [`ClassSigField`].
    ///
    /// # Arguments
    /// * `f` - [`ClassSigField`] to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn emit_class_sig_field(&mut self, f: &ClassSigField) -> OlangResult<()> {
        match f {
            ClassSigField::Inherit(ct) => {
                self.out.push_str("inherit ");
                self.emit_class_type(*ct)?;
            }
            ClassSigField::Val {
                mutable_flag,
                virtual_flag,
                name,
                ty,
            } => {
                self.out.push_str("val ");
                if *mutable_flag == MutableFlag::Mutable {
                    self.out.push_str("mutable ");
                }
                if *virtual_flag == VirtualFlag::Virtual {
                    self.out.push_str("virtual ");
                }
                self.out.push_str(name.as_str());
                self.out.push_str(" : ");
                self.emit_type(*ty, false)?;
            }
            ClassSigField::Method {
                private_flag,
                virtual_flag,
                name,
                ty,
            } => {
                self.out.push_str("method ");
                if *private_flag == PrivateFlag::Private {
                    self.out.push_str("private ");
                }
                if *virtual_flag == VirtualFlag::Virtual {
                    self.out.push_str("virtual ");
                }
                self.out.push_str(name.as_str());
                self.out.push_str(" : ");
                self.emit_type(*ty, false)?;
            }
            ClassSigField::Constraint(t1, t2) => {
                self.out.push_str("constraint ");
                self.emit_type(*t1, false)?;
                self.out.push_str(" = ");
                self.emit_type(*t2, false)?;
            }
            ClassSigField::FloatingAttr(attr) => self.emit_attribute(attr)?,
            ClassSigField::Extension { name, payload } => {
                self.out.push_str("[%%");
                self.out.push_str(name.as_str());
                self.emit_attr_payload(payload)?;
                self.out.push(']');
            }
            ClassSigField::Attributed { field, attrs } => {
                self.emit_class_sig_field(field)?;
                self.emit_attrs(attrs)?;
            }
        }
        Ok(())
    }

    /// Emits `and`-separated [`ClassDecl`]s after `class `.
    ///
    /// # Arguments
    /// * `cds` - Slice of [`ClassDecl`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn emit_class_decls(&mut self, cds: &[ClassDecl]) -> OlangResult<()> {
        for (idx, cd) in cds.iter().enumerate() {
            if idx > 0 {
                self.out.push_str(" and ");
            }
            if cd.virtual_flag == VirtualFlag::Virtual {
                self.out.push_str("virtual ");
            }
            self.emit_type_params(&cd.params, true);
            self.out.push_str(cd.name.as_str());
            for tp in &cd.term_params {
                self.out.push(' ');
                self.emit_func_param(tp)?;
            }
            if let Some(st) = cd.sig_ty {
                self.out.push_str(" : ");
                self.emit_class_type(st)?;
            }
            self.out.push_str(" = ");
            self.emit_class_expr(cd.body)?;
            self.emit_attrs(&cd.attrs)?;
        }
        Ok(())
    }

    /// Emits `and`-separated [`ClassTypeDecl`]s with `sep` (`" = "` or `" : "`).
    ///
    /// # Arguments
    /// * `cts` - Slice of [`ClassTypeDecl`]s.
    /// * `sep` - `" = "` for `class type`, `" : "` for `.mli` `class`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn emit_class_type_decls(&mut self, cts: &[ClassTypeDecl], sep: &str) -> OlangResult<()> {
        for (idx, ct) in cts.iter().enumerate() {
            if idx > 0 {
                self.out.push_str(" and ");
            }
            if ct.virtual_flag == VirtualFlag::Virtual {
                self.out.push_str("virtual ");
            }
            self.emit_type_params(&ct.params, true);
            self.out.push_str(ct.name.as_str());
            self.out.push_str(sep);
            self.emit_class_type(ct.body)?;
            self.emit_attrs(&ct.attrs)?;
        }
        Ok(())
    }

    /// Emits a list of [`StructItemId`]s terminated by `;;\n` so adjacent items never merge on re-parse.
    ///
    /// # Arguments
    /// * `items` - Slice of [`StructItemId`]s.
    /// * `indent` - Whether to indent lines inside `struct ... end`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn emit_struct_items(&mut self, items: &[StructItemId], indent: bool) -> OlangResult<()> {
        for &id in items {
            if indent {
                self.out.push_str("  ");
            }
            let node = self.arena.get(id)?;
            self.emit_struct_item_kind(&node.kind)?;
            self.emit_attrs(&node.attrs)?;
            self.out.push_str(";;\n");
        }
        Ok(())
    }

    /// Emits the body of a single [`StructItem`].
    ///
    /// # Arguments
    /// * `kind` - [`StructItem`] variant to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn emit_struct_item_kind(&mut self, kind: &StructItem) -> OlangResult<()> {
        match kind {
            StructItem::Eval(e) => self.emit_expr(*e, false)?,
            StructItem::Value { rec_flag, bindings } => {
                self.out.push_str(match rec_flag {
                    RecFlag::NonRecursive => "let ",
                    RecFlag::Recursive => "let rec ",
                });
                for (idx, lb) in bindings.iter().enumerate() {
                    if idx > 0 {
                        self.out.push_str(" and ");
                    }
                    self.emit_let_binding(lb)?;
                }
            }
            StructItem::External(ext) => {
                self.out.push_str("external ");
                self.emit_external_decl(ext)?;
            }
            StructItem::Type { rec_flag, decls } => {
                self.out.push_str(match rec_flag {
                    RecFlag::Recursive => "type ",
                    RecFlag::NonRecursive => "type nonrec ",
                });
                self.emit_type_decls_body(decls)?;
            }
            StructItem::TypeExt(ext) => {
                self.out.push_str("type ");
                self.emit_type_extension(ext)?;
            }
            StructItem::Exception(exn) => {
                self.out.push_str("exception ");
                self.emit_exception_decl(exn)?;
            }
            StructItem::Module(mb) => {
                self.out.push_str("module ");
                self.emit_module_binding_body(mb)?;
            }
            StructItem::RecModule(recs) => {
                self.out.push_str("module rec ");
                for (idx, rm) in recs.iter().enumerate() {
                    if idx > 0 {
                        self.out.push_str(" and ");
                    }
                    self.out.push_str(rm.name.as_str());
                    self.out.push_str(" : ");
                    self.emit_mod_type(rm.sig_ty)?;
                    self.out.push_str(" = ");
                    self.emit_mod_expr(rm.expr)?;
                    self.emit_attrs(&rm.attrs)?;
                }
            }
            StructItem::ModuleType { name, sig_ty } => {
                self.out.push_str("module type ");
                self.emit_mod_type_name(name);
                if let Some(mt) = sig_ty {
                    self.out.push_str(" = ");
                    self.emit_mod_type(*mt)?;
                }
            }
            StructItem::Open {
                override_flag,
                expr,
            } => {
                self.out.push_str(match override_flag {
                    OverrideFlag::Fresh => "open ",
                    OverrideFlag::Override => "open! ",
                });
                self.emit_mod_expr(*expr)?;
            }
            StructItem::Include(me) => {
                self.out.push_str("include ");
                self.emit_mod_expr(*me)?;
            }
            StructItem::Class(cds) => {
                self.out.push_str("class ");
                self.emit_class_decls(cds)?;
            }
            StructItem::ClassType(cts) => {
                self.out.push_str("class type ");
                self.emit_class_type_decls(cts, " = ")?;
            }
            StructItem::FloatingAttr(attr) => self.emit_attribute(attr)?,
            StructItem::Extension { name, payload } => {
                self.out.push_str("[%%");
                self.out.push_str(name.as_str());
                self.emit_attr_payload(payload)?;
                self.out.push(']');
            }
        }
        Ok(())
    }

    /// Emits a list of [`SigItemId`]s terminated by `;;\n`.
    ///
    /// # Arguments
    /// * `items` - Slice of [`SigItemId`]s.
    /// * `indent` - Whether to indent lines inside `sig ... end`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn emit_sig_items(&mut self, items: &[SigItemId], indent: bool) -> OlangResult<()> {
        for &id in items {
            if indent {
                self.out.push_str("  ");
            }
            let node = self.arena.get(id)?;
            self.emit_sig_item_kind(&node.kind)?;
            self.emit_attrs(&node.attrs)?;
            self.out.push_str(";;\n");
        }
        Ok(())
    }

    /// Emits the body of a single [`SigItem`].
    ///
    /// # Arguments
    /// * `kind` - [`SigItem`] variant to format.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn emit_sig_item_kind(&mut self, kind: &SigItem) -> OlangResult<()> {
        match kind {
            SigItem::Value { name, ty } => {
                self.out.push_str("val ");
                self.emit_value_name(name);
                self.out.push_str(" : ");
                self.emit_type(*ty, false)?;
            }
            SigItem::External(ext) => {
                self.out.push_str("external ");
                self.emit_external_decl(ext)?;
            }
            SigItem::Type { rec_flag, decls } => {
                self.out.push_str(match rec_flag {
                    RecFlag::Recursive => "type ",
                    RecFlag::NonRecursive => "type nonrec ",
                });
                self.emit_type_decls_body(decls)?;
            }
            SigItem::TypeExt(ext) => {
                self.out.push_str("type ");
                self.emit_type_extension(ext)?;
            }
            SigItem::Exception(exn) => {
                self.out.push_str("exception ");
                self.emit_exception_decl(exn)?;
            }
            SigItem::Module {
                name,
                params,
                sig_ty,
            } => {
                self.out.push_str("module ");
                match name {
                    Some(u) => self.out.push_str(u.as_str()),
                    None => self.out.push('_'),
                }
                for fp in params {
                    self.out.push(' ');
                    self.emit_functor_param(fp)?;
                }
                if matches!(self.arena.get(*sig_ty)?.kind, ModType::Alias(_)) {
                    self.out.push_str(" = ");
                } else {
                    self.out.push_str(" : ");
                }
                self.emit_mod_type(*sig_ty)?;
            }
            SigItem::RecModule(recs) => {
                self.out.push_str("module rec ");
                for (idx, (u, mt)) in recs.iter().enumerate() {
                    if idx > 0 {
                        self.out.push_str(" and ");
                    }
                    self.out.push_str(u.as_str());
                    self.out.push_str(" : ");
                    self.emit_mod_type(*mt)?;
                }
            }
            SigItem::ModuleType { name, sig_ty } => {
                self.out.push_str("module type ");
                self.emit_mod_type_name(name);
                if let Some(mt) = sig_ty {
                    self.out.push_str(" = ");
                    self.emit_mod_type(*mt)?;
                }
            }
            SigItem::Open {
                override_flag,
                path,
            } => {
                self.out.push_str(match override_flag {
                    OverrideFlag::Fresh => "open ",
                    OverrideFlag::Override => "open! ",
                });
                self.emit_mod_path(path);
            }
            SigItem::Include(mt) => {
                self.out.push_str("include ");
                self.emit_mod_type(*mt)?;
            }
            SigItem::Class(cs) => {
                self.out.push_str("class ");
                self.emit_class_type_decls(cs, " : ")?;
            }
            SigItem::ClassType(cts) => {
                self.out.push_str("class type ");
                self.emit_class_type_decls(cts, " = ")?;
            }
            SigItem::FloatingAttr(attr) => self.emit_attribute(attr)?,
            SigItem::Extension { name, payload } => {
                self.out.push_str("[%%");
                self.out.push_str(name.as_str());
                self.emit_attr_payload(payload)?;
                self.out.push(']');
            }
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
fn pat_needs_parens(kind: &Pattern) -> bool {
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
