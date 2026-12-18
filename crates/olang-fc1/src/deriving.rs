// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Zero-subprocess built-in `[@@deriving ...]` and `--cookie` AST expansion for `olang-fc1`.
//!
//! Expands `[@@deriving show, eq, equal, ord, compare, hash, make, sexp_of_lite, yojson_of_lite]`
//! (and `[@@ocaml.deriving ...]`, `sexp_of`, `yojson_of`) across `.ml` implementation units,
//! `.mli` interface units, nested `struct ... end` submodules, and `sig ... end` module types
//! using pure `Stdlib` code generation with zero external `opam` runtime or `ppx` subprocesses.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_syntax::{
    ast::{
        AstArena, AttrPayload, Attribute, ConstructorArgs, ConstructorDecl, Expr, FunctorParam,
        ImplementationUnit, InterfaceUnit, ModExpr, ModPath, ModType, PolyVariantField,
        PolyVariantKind, QualIdent, RecFlag, RecordFieldDecl, SigItem, StructItem, TypeDecl,
        TypeDeclKind, TypeExpr, ValueName,
    },
    parser::{
        parse_implementation, parse_implementation_with_source_map, parse_interface,
        parse_interface_with_source_map,
    },
    preprocess::{PreprocessConfig, preprocess_source},
    source_map::SourceMap,
};
use olang_types::{
    compiler::{ExprId, LowerIdent, ModExprId, ModTypeId, SigItemId, StructItemId, TypeExprId},
    span::SourceSpan,
};

use crate::PpxSyntaxKind;

/// Canonical built-in `[@@deriving ...]` plugin family supported in-process by `olang-fc1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DeriverKind {
    /// `[@@deriving show]`: generates `pp` / `pp_<name>` and `show` / `show_<name>`.
    Show,
    /// `[@@deriving eq]` or `[@@deriving equal]`: generates `equal` / `equal_<name>`.
    Equal,
    /// `[@@deriving ord]` or `[@@deriving compare]`: generates `compare` / `compare_<name>`.
    Compare,
    /// `[@@deriving hash]`: generates `hash` / `hash_<name>`.
    Hash,
    /// `[@@deriving make]`: generates `make` / `make_<name>` for record declarations.
    Make,
    /// `[@@deriving sexp_of_lite]` or `[@@deriving sexp_of]`: generates `sexp_of_<name>`.
    SexpOfLite,
    /// `[@@deriving yojson_of_lite]` or `[@@deriving yojson_of]`: generates `yojson_of_<name>`.
    YojsonOfLite,
}

impl DeriverKind {
    /// Resolves a surface `[@@deriving <ident>]` plugin name to its canonical [`DeriverKind`].
    ///
    /// # Arguments
    /// * `raw` - Unqualified deriver identifier string.
    ///
    /// # Returns
    /// `Some(DeriverKind)` for all 9 built-in derivers and aliases, or `None` for unknown plugins.
    #[must_use]
    pub fn from_ident(raw: &str) -> Option<Self> {
        match raw {
            "show" => Some(Self::Show),
            "eq" | "equal" => Some(Self::Equal),
            "ord" | "compare" => Some(Self::Compare),
            "hash" => Some(Self::Hash),
            "make" => Some(Self::Make),
            "sexp_of_lite" | "sexp_of" => Some(Self::SexpOfLite),
            "yojson_of_lite" | "yojson_of" => Some(Self::YojsonOfLite),
            _ => None,
        }
    }
}

/// Byte-offset replacement edit `[start, end)` over a preprocessed UTF-8 OCaml buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceTextEdit {
    /// Inclusive start byte offset in the preprocessed source buffer.
    pub start: usize,
    /// Exclusive end byte offset in the preprocessed source buffer (`>= start`).
    pub end: usize,
    /// Replacement OCaml text spliced in place of `source[start..end]`.
    pub replacement: String,
}

/// Applies non-overlapping [`SourceTextEdit`] slices to `source` in ascending offset order.
///
/// # Arguments
/// * `source` - Preprocessed UTF-8 OCaml source text.
/// * `edits` - Slice of byte-range deletions and insertions.
///
/// # Returns
/// Rewritten UTF-8 OCaml source string.
#[must_use]
pub fn apply_source_text_edits(source: &str, edits: &[SourceTextEdit]) -> String {
    if edits.is_empty() {
        return source.to_owned();
    }
    let mut ordered: Vec<(usize, &SourceTextEdit)> = edits.iter().enumerate().collect();
    ordered.sort_by_key(|&(idx, ed)| (ed.start, ed.end, idx));
    let mut out = String::with_capacity(source.len());
    let mut cursor = 0_usize;
    for (_, ed) in ordered {
        let lo = ed.start.max(cursor).min(source.len());
        let hi = ed.end.max(lo).min(source.len());
        out.push_str(source.get(cursor..lo).unwrap_or_default());
        out.push_str(&ed.replacement);
        cursor = hi;
    }
    out.push_str(source.get(cursor..).unwrap_or_default());
    out
}

/// Sanitizes a `--cookie <key=expr>` key into a valid OCaml identifier suffix.
///
/// # Arguments
/// * `key` - Raw PPX cookie key (such as `"library-name"`).
///
/// # Returns
/// Identifier-safe string with non-alphanumeric characters mapped to `'_'`.
#[must_use]
pub fn sanitize_cookie_ident(key: &str) -> String {
    key.chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
        .collect()
}

/// Emits top-level OCaml bindings or floating signature attributes exposing `--cookie` definitions.
///
/// # Arguments
/// * `kind` - [`PpxSyntaxKind`] selecting `.ml` value bindings vs `.mli` floating attributes.
/// * `cookies` - Ordered `(key, expr)` PPX cookie slice.
///
/// # Returns
/// Preamble OCaml source lines (empty when `cookies` is empty).
fn format_cookie_preamble(kind: PpxSyntaxKind, cookies: &[(String, String)]) -> String {
    let mut out = String::new();
    for (key, expr) in cookies {
        let ident = sanitize_cookie_ident(key);
        match kind {
            PpxSyntaxKind::Implementation => {
                let _ = writeln!(
                    out,
                    "let __olang_ppx_cookie_{ident} = ({expr}) [@@ocaml.warning \"-32\"]"
                );
            }
            PpxSyntaxKind::Interface => {
                let escaped_key = key.replace('\\', "\\\\").replace('"', "\\\"");
                let _ = writeln!(out, "[@@@olang.cookie (\"{escaped_key}\", ({expr}))]");
            }
        }
    }
    out
}

/// Openness mode of a polymorphic variant row type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PolyRowOpenness {
    /// Closed or exact polymorphic variant row (`[ ... ]` or `[< ... ]`).
    ClosedRow,
    /// Lower-bounded open polymorphic variant row (`[> ... ]`).
    OpenRow,
}

/// Simplified polymorphic variant row entry consumed by built-in derivers.
#[derive(Clone, Debug)]
enum DerivePolyField {
    /// Backtick tag `` `Tag `` (`None`) or `` `Tag of payload `` (`Some(ty)`).
    Tag {
        /// Backtick tag identifier without leading `` ` ``.
        name: String,
        /// Optional payload type expression.
        payload: Option<DeriveType>,
    },
    /// Inherited polymorphic variant type abbreviation (`#base`).
    Inherit {
        /// Applied type arguments.
        args: Vec<DeriveType>,
        /// Optional qualifying module path (`"M"` or `"M.N"`).
        module_prefix: Option<String>,
        /// Unqualified inherited type name.
        name: String,
    },
}

/// Simplified OCaml surface type expression consumed by all 9 built-in derivers.
#[derive(Clone, Debug)]
enum DeriveType {
    /// Type variable `'a` (without leading `'`).
    Var(String),
    /// Unlabeled (`int * string`) or OCaml 5.4+ labeled (`x:int * y:string`) tuple type.
    Tuple(Vec<(Option<String>, Self)>),
    /// Nominal or built-in type constructor application (`int`, `'a list`, `M.t`).
    Constr {
        /// Prefix type arguments.
        args: Vec<Self>,
        /// Optional qualifying module path (`"M"`, `"M.N"`, `"F(A)"`).
        module_prefix: Option<String>,
        /// Unqualified type constructor name.
        name: String,
    },
    /// Polymorphic variant row type (``[ `A | `B of int ]``).
    PolyVariant {
        /// Closed vs `[>` open row indicator.
        openness: PolyRowOpenness,
        /// Ordered tag and inherited-type entries.
        fields: Vec<DerivePolyField>,
    },
    /// Opaque function, object, package, wildcard, or extension type.
    Opaque,
}

/// Lowered record field metadata for built-in derivers (including `[@@deriving make]`).
#[derive(Clone, Debug)]
struct DeriveRecordField {
    /// Record field identifier.
    name: String,
    /// Lowered field [`DeriveType`].
    ty: DeriveType,
    /// Clean surface OCaml type text with `[@default ...]` stripped.
    clean_ty_src: String,
    /// Clean inner `'a` surface type text when this field is `'a option` without `[@default]`.
    option_inner_src: Option<String>,
    /// Extracted expression text from `[@default <expr>]` / `[@ocaml.default <expr>]`.
    default_expr: Option<String>,
}

/// Lowered constructor payload shape for algebraic and GADT variant constructors.
#[derive(Clone, Debug)]
enum DeriveCtorArgs {
    /// Positional product payload (`0` = nullary, `1` = single-arg, `>= 2` = tuple).
    Tuple(Vec<DeriveType>),
    /// Inline record payload (`C of { x : int; mutable y : string }`).
    InlineRecord(Vec<DeriveRecordField>),
}

/// Lowered variant or GADT constructor descriptor.
#[derive(Clone, Debug)]
struct DeriveCtor {
    /// Uppercase constructor name.
    name: String,
    /// Positional or inline-record arguments.
    args: DeriveCtorArgs,
    /// Optional lowered GADT return type (`Some(ret_ty)` for `| C : ... -> ret_ty`).
    gadt_ret: Option<DeriveType>,
}

/// Lowered concrete body representation of a [`TypeDecl`] carrying `[@@deriving ...]`.
#[derive(Clone, Debug)]
enum ConcreteDeclRepr {
    /// Algebraic or GADT variant representation.
    Variant {
        /// Whether at least one constructor specifies a GADT `: ... -> ret` signature.
        is_gadt: bool,
        /// Ordered variant constructors.
        ctors: Vec<DeriveCtor>,
    },
    /// Record representation.
    Record(Vec<DeriveRecordField>),
    /// Type alias equation (`type t = manifest`).
    Alias(DeriveType),
}

/// Lowered `type` declaration ready for `.ml` and `.mli` deriving emission.
#[derive(Clone, Debug)]
struct DeriveTypeDecl {
    /// Canonical non-empty parameter variable names without leading `'` (`["a", "p1"]`).
    params: Vec<String>,
    /// Declared lowercase type constructor name.
    name: String,
    /// Lowered concrete representation (`None` for abstract, open `..`, or external types).
    repr: Option<ConcreteDeclRepr>,
    /// Deduplicated ordered derivers requested on this declaration.
    derivers: Vec<DeriverKind>,
    /// Source span of the declaration for diagnostic reporting.
    span: SourceSpan,
}

/// Formats a [`ModPath`] into canonical OCaml surface module path syntax (`M`, `M.N`, `F(A)`).
///
/// # Arguments
/// * `mp` - [`ModPath`] AST node.
///
/// # Returns
/// Formatted module path string.
fn format_mod_path_str(mp: &ModPath) -> String {
    match mp {
        ModPath::Ident(u) => u.as_str().to_owned(),
        ModPath::Dot(parent, u) => format!("{}.{}", format_mod_path_str(parent), u.as_str()),
        ModPath::Apply(func, arg) => {
            format!(
                "{}({})",
                format_mod_path_str(func),
                format_mod_path_str(arg)
            )
        }
    }
}

/// Lowers a surface [`TypeExprId`] from `arena` into [`DeriveType`] without fallible `?` chains.
///
/// # Arguments
/// * `arena` - Parsed [`AstArena`].
/// * `ty_id` - Root [`TypeExprId`] to lower.
///
/// # Returns
/// Simplified [`DeriveType`] (`DeriveType::Opaque` if `ty_id` is out of bounds or opaque).
fn lower_surface_type(arena: &AstArena, ty_id: TypeExprId) -> DeriveType {
    let mut cur_id = ty_id;
    let node = loop {
        let Ok(n) = arena.get(cur_id) else {
            return DeriveType::Opaque;
        };
        if let TypeExpr::Alias { ty, .. } | TypeExpr::Poly { body: ty, .. } = &n.kind {
            cur_id = *ty;
        } else {
            break n;
        }
    };
    if let TypeExpr::Var(v) = &node.kind {
        DeriveType::Var(v.clone())
    } else if let TypeExpr::Tuple(slots) = &node.kind
        && !slots.is_empty()
    {
        let items = slots
            .iter()
            .map(|(lbl, sub_id)| {
                (
                    lbl.as_ref().map(|l| l.as_str().to_owned()),
                    lower_surface_type(arena, *sub_id),
                )
            })
            .collect();
        DeriveType::Tuple(items)
    } else if let TypeExpr::Constr { args, path } = &node.kind {
        let lowered_args = args
            .iter()
            .map(|&id| lower_surface_type(arena, id))
            .collect();
        let (module_prefix, name) = if is_option_type_path(path) {
            (None, String::from("option"))
        } else {
            (
                path.module_path.as_ref().map(format_mod_path_str),
                path.name.as_str().to_owned(),
            )
        };
        DeriveType::Constr {
            args: lowered_args,
            module_prefix,
            name,
        }
    } else if let TypeExpr::PolyVariant { kind, fields, .. } = &node.kind {
        let openness = if matches!(kind, PolyVariantKind::Open) {
            PolyRowOpenness::OpenRow
        } else {
            PolyRowOpenness::ClosedRow
        };
        DeriveType::PolyVariant {
            openness,
            fields: lower_poly_variant_fields(arena, fields),
        }
    } else {
        DeriveType::Opaque
    }
}

/// Lowers polymorphic variant row entries from `arena` into [`DerivePolyField`] values.
///
/// # Arguments
/// * `arena` - Parsed [`AstArena`].
/// * `fields` - Surface [`PolyVariantField`] slice.
///
/// # Returns
/// Ordered [`DerivePolyField`] vector.
fn lower_poly_variant_fields(
    arena: &AstArena,
    fields: &[PolyVariantField],
) -> Vec<DerivePolyField> {
    let mut out = Vec::with_capacity(fields.len());
    for field in fields {
        match field {
            PolyVariantField::Tag { name, payloads, .. } => {
                let payload = payloads.first().map(|&id| lower_surface_type(arena, id));
                out.push(DerivePolyField::Tag {
                    name: name.as_str().to_owned(),
                    payload,
                });
            }
            PolyVariantField::Inherit(inh_id) => {
                if let DeriveType::Constr {
                    args,
                    module_prefix,
                    name,
                } = lower_surface_type(arena, *inh_id)
                {
                    out.push(DerivePolyField::Inherit {
                        args,
                        module_prefix,
                        name,
                    });
                }
            }
        }
    }
    out
}

/// Rewrites explicit GADT locally abstract type names (`| C : type a. a -> a t`) from `Constr` to `Var`.
///
/// # Arguments
/// * `ty` - Lowered [`DeriveType`] inside a GADT constructor.
/// * `explicit_vars` - Locally abstract type variable names declared after `: type`.
///
/// # Returns
/// [`DeriveType`] with explicit GADT type identifiers normalized to [`DeriveType::Var`].
fn replace_explicit_gadt_vars(ty: &DeriveType, explicit_vars: &[String]) -> DeriveType {
    if explicit_vars.is_empty() {
        return ty.clone();
    }
    match ty {
        DeriveType::Constr {
            args,
            module_prefix,
            name,
        } => {
            if module_prefix.is_none()
                && args.is_empty()
                && explicit_vars.iter().any(|ev| ev == name)
            {
                return DeriveType::Var(name.clone());
            }
            DeriveType::Constr {
                args: args
                    .iter()
                    .map(|a| replace_explicit_gadt_vars(a, explicit_vars))
                    .collect(),
                module_prefix: module_prefix.clone(),
                name: name.clone(),
            }
        }
        DeriveType::Tuple(slots) => DeriveType::Tuple(
            slots
                .iter()
                .map(|(l, s)| (l.clone(), replace_explicit_gadt_vars(s, explicit_vars)))
                .collect(),
        ),
        DeriveType::PolyVariant { openness, fields } => DeriveType::PolyVariant {
            openness: *openness,
            fields: fields
                .iter()
                .map(|pf| match pf {
                    DerivePolyField::Tag { name, payload } => DerivePolyField::Tag {
                        name: name.clone(),
                        payload: payload
                            .as_ref()
                            .map(|p| replace_explicit_gadt_vars(p, explicit_vars)),
                    },
                    DerivePolyField::Inherit {
                        args,
                        module_prefix,
                        name,
                    } => DerivePolyField::Inherit {
                        args: args
                            .iter()
                            .map(|a| replace_explicit_gadt_vars(a, explicit_vars))
                            .collect(),
                        module_prefix: module_prefix.clone(),
                        name: name.clone(),
                    },
                })
                .collect(),
        },
        DeriveType::Var(_) | DeriveType::Opaque => ty.clone(),
    }
}

/// Constructs a source-located [`OlangError::Syntax`] diagnostic at `span`.
///
/// # Arguments
/// * `source_map` - [`SourceMap`] resolving byte offsets to `(file, line, column)`.
/// * `span` - Offending [`SourceSpan`].
/// * `expected` - Expected construct description.
/// * `found` - Observed offending construct description.
///
/// # Returns
/// Populated [`OlangError::Syntax`].
fn syntax_err_at(
    source_map: &SourceMap,
    span: SourceSpan,
    expected: &str,
    found: &str,
) -> OlangError {
    let loc = source_map.resolve_offset(span.start());
    OlangError::Syntax {
        file: loc.file,
        line: loc.line.get(),
        column: loc.column.get(),
        expected: expected.to_owned(),
        found: found.to_owned(),
    }
}

/// Appends `kind` to `list` if not already present, preserving request order.
///
/// # Arguments
/// * `list` - Accumulating [`DeriverKind`] vector.
/// * `kind` - Candidate [`DeriverKind`] to insert.
fn push_unique_deriver(list: &mut Vec<DeriverKind>, kind: DeriverKind) {
    if !list.contains(&kind) {
        list.push(kind);
    }
}

/// Parses one or more [`DeriverKind`] plugins from an attribute expression payload (`show, eq`).
///
/// # Arguments
/// * `arena` - Parsed [`AstArena`].
/// * `expr_id` - Payload [`ExprId`] inside `[@@deriving ...]`.
/// * `source_map` - [`SourceMap`] for error reporting.
/// * `out` - Destination deduplicated [`DeriverKind`] vector.
///
/// # Errors
/// Returns [`OlangError::Syntax`] on unknown deriver names or invalid payload expressions,
/// or [`OlangError::InvalidDomainValue`] if `expr_id` is out of bounds.
fn parse_derivers_from_expr(
    arena: &AstArena,
    expr_id: ExprId,
    source_map: &SourceMap,
    out: &mut Vec<DeriverKind>,
) -> OlangResult<()> {
    let enode = arena.get(expr_id)?;
    if let Expr::Tuple(slots) = &enode.kind {
        for (_, sub_id) in slots {
            parse_derivers_from_expr(arena, *sub_id, source_map, out)?;
        }
        Ok(())
    } else if let Expr::Apply { func, .. } = &enode.kind {
        parse_derivers_from_expr(arena, *func, source_map, out)
    } else if let Expr::Ident(qi) = &enode.kind
        && qi.module_path.is_none()
        && let ValueName::Ident(ident) = &qi.name
    {
        if let Some(kind) = DeriverKind::from_ident(ident.as_str()) {
            push_unique_deriver(out, kind);
        }
        Ok(())
    } else {
        Err(syntax_err_at(
            source_map,
            enode.span,
            "deriver identifier or comma-separated deriver list in [@@deriving ...]",
            "non-identifier expression",
        ))
    }
}

/// Extracts all `[@@deriving ...]` / `[@@ocaml.deriving ...]` requests from `decl.attrs` and schedules attribute removal.
///
/// # Arguments
/// * `arena` - Parsed [`AstArena`].
/// * `decl` - Surface [`TypeDecl`].
/// * `source_map` - [`SourceMap`] for diagnostics.
/// * `edits` - Mutable [`SourceTextEdit`] buffer recording `[@@deriving ...]` span deletions.
///
/// # Returns
/// Deduplicated [`DeriverKind`] vector attached directly to `decl`.
///
/// # Errors
/// Returns [`OlangError`] if a `[@@deriving ...]` payload is malformed or names an unknown deriver.
fn extract_decl_derivers(
    arena: &AstArena,
    decl: &TypeDecl,
    source_map: &SourceMap,
    edits: &mut Vec<SourceTextEdit>,
) -> OlangResult<Vec<DeriverKind>> {
    let mut derivers = Vec::new();
    for attr in &decl.attrs {
        if matches!(attr.name.as_str(), "deriving" | "ocaml.deriving") {
            edits.push(SourceTextEdit {
                start: attr.span.start().get(),
                end: attr.span.end().get(),
                replacement: String::new(),
            });
            if let AttrPayload::Expr(expr_id) = &attr.payload {
                parse_derivers_from_expr(arena, *expr_id, source_map, &mut derivers)?;
            } else if !matches!(attr.payload, AttrPayload::Empty) {
                return Err(syntax_err_at(
                    source_map,
                    attr.span,
                    "expression payload in [@@deriving ...]",
                    "non-expression attribute payload",
                ));
            }
        }
    }
    Ok(derivers)
}

/// Collects attributes attached directly to `rf` as well as trailing postfix `[@...]` attributes on `rf.ty`.
///
/// # Arguments
/// * `arena` - Parsed [`AstArena`].
/// * `rf` - Surface [`RecordFieldDecl`].
///
/// # Returns
/// Combined [`Attribute`] list in declaration order.
fn collect_field_attrs_with_ty(arena: &AstArena, rf: &RecordFieldDecl) -> Vec<Attribute> {
    let mut all_attrs = rf.attrs.clone();
    let mut cur = rf.ty;
    while let Ok(node) = arena.get(cur) {
        all_attrs.extend(node.attrs.iter().cloned());
        if let TypeExpr::Arrow { codomain: next, .. }
        | TypeExpr::ModArrow { body: next, .. }
        | TypeExpr::Poly { body: next, .. }
        | TypeExpr::Alias { ty: next, .. } = &node.kind
        {
            cur = *next;
        } else if let TypeExpr::Tuple(slots) = &node.kind {
            let Some((_, last_id)) = slots.last() else {
                break;
            };
            cur = *last_id;
        } else {
            break;
        }
    }
    all_attrs
}

/// Checks whether `path` refers to the built-in `'a option` type constructor.
///
/// # Arguments
/// * `path` - Qualified lowercase type path.
///
/// # Returns
/// `true` for `option`, `Stdlib.option`, or `Option.t`.
fn is_option_type_path(path: &QualIdent<LowerIdent>) -> bool {
    path.module_path.as_ref().map_or_else(
        || path.name.as_str() == "option",
        |mp| {
            let prefix = format_mod_path_str(mp);
            (prefix == "Stdlib" && path.name.as_str() == "option")
                || (prefix == "Option" && path.name.as_str() == "t")
        },
    )
}

/// Slices a clean surface OCaml type string for `ty_id` with `local_deletions` removed.
///
/// # Arguments
/// * `arena` - Parsed [`AstArena`].
/// * `ty_id` - Target [`TypeExprId`].
/// * `source` - Preprocessed UTF-8 source buffer.
/// * `local_deletions` - `[@default ...]` deletion edits inside `source`.
///
/// # Returns
/// Trimmed clean OCaml type string (or `"_"` if `ty_id` is out of bounds).
fn slice_clean_type_src(
    arena: &AstArena,
    ty_id: TypeExprId,
    source: &str,
    local_deletions: &[SourceTextEdit],
) -> String {
    let Ok(node) = arena.get(ty_id) else {
        return String::from("_");
    };
    let start = node.span.start().get();
    let end = node.span.end().get();
    let raw = source.get(start..end).unwrap_or("_");
    let shifted: Vec<SourceTextEdit> = local_deletions
        .iter()
        .filter(|ed| ed.end <= end)
        .map(|ed| SourceTextEdit {
            start: ed.start.saturating_sub(start),
            end: ed.end.saturating_sub(start),
            replacement: String::new(),
        })
        .collect();
    apply_source_text_edits(raw, &shifted).trim().to_owned()
}

/// Lowers record or inline-record field declarations, extracting and stripping `[@default <expr>]` attributes.
///
/// # Arguments
/// * `arena` - Parsed [`AstArena`].
/// * `fields` - Surface [`RecordFieldDecl`] slice.
/// * `source` - Preprocessed UTF-8 source buffer.
/// * `source_map` - [`SourceMap`] for diagnostics.
/// * `edits` - Mutable [`SourceTextEdit`] buffer recording `[@default ...]` deletions.
///
/// # Returns
/// Lowered [`DeriveRecordField`] vector.
///
/// # Errors
/// Returns [`OlangError`] if a `[@default]` attribute lacks a valid expression payload.
fn lower_record_fields(
    arena: &AstArena,
    fields: &[RecordFieldDecl],
    source: &str,
    source_map: &SourceMap,
    edits: &mut Vec<SourceTextEdit>,
) -> OlangResult<Vec<DeriveRecordField>> {
    let mut out = Vec::with_capacity(fields.len());
    for rf in fields {
        let mut field_deletions = Vec::new();
        let mut default_expr = None;
        for attr in collect_field_attrs_with_ty(arena, rf) {
            if matches!(attr.name.as_str(), "default" | "ocaml.default") {
                let del = SourceTextEdit {
                    start: attr.span.start().get(),
                    end: attr.span.end().get(),
                    replacement: String::new(),
                };
                field_deletions.push(del.clone());
                edits.push(del);
                let AttrPayload::Expr(expr_id) = attr.payload else {
                    return Err(syntax_err_at(
                        source_map,
                        attr.span,
                        "default value expression in [@default <expr>]",
                        "missing or non-expression [@default] payload",
                    ));
                };
                let enode = arena.get(expr_id)?;
                let raw_expr = source
                    .get(enode.span.start().get()..enode.span.end().get())
                    .unwrap_or_default()
                    .trim()
                    .to_owned();
                default_expr = Some(raw_expr);
            }
        }
        let clean_ty_src = slice_clean_type_src(arena, rf.ty, source, &field_deletions);
        let option_inner_src = if default_expr.is_none()
            && let Ok(ty_node) = arena.get(rf.ty)
            && let TypeExpr::Constr { args, path } = &ty_node.kind
            && let [inner_id] = args.as_slice()
            && is_option_type_path(path)
        {
            Some(slice_clean_type_src(
                arena,
                *inner_id,
                source,
                &field_deletions,
            ))
        } else {
            None
        };
        out.push(DeriveRecordField {
            name: rf.name.as_str().to_owned(),
            ty: lower_surface_type(arena, rf.ty),
            clean_ty_src,
            option_inner_src,
            default_expr,
        });
    }
    Ok(out)
}

/// Assigns unique non-empty parameter variable names (`"a"`, `"p1"`, ...) for `decl.params`.
///
/// # Arguments
/// * `decl` - Surface [`TypeDecl`].
///
/// # Returns
/// Ordered parameter variable names without leading `'`.
fn resolve_decl_param_names(decl: &TypeDecl) -> Vec<String> {
    let mut names: Vec<String> = Vec::with_capacity(decl.params.len());
    for (idx, param) in decl.params.iter().enumerate() {
        let chosen = param.name.clone().unwrap_or_else(|| {
            let mut seq = idx;
            loop {
                let cand = format!("p{seq}");
                let clashes = decl
                    .params
                    .iter()
                    .any(|p| p.name.as_deref() == Some(cand.as_str()))
                    || names.contains(&cand);
                if !clashes {
                    break cand;
                }
                seq = seq.saturating_add(1);
            }
        });
        names.push(chosen);
    }
    names
}

/// Lowers one [`ConstructorDecl`] into [`DeriveCtor`].
///
/// # Arguments
/// * `arena` - Parsed [`AstArena`].
/// * `ctor` - Surface [`ConstructorDecl`].
/// * `source` - Preprocessed UTF-8 source buffer.
/// * `source_map` - [`SourceMap`] for diagnostics.
/// * `edits` - Mutable [`SourceTextEdit`] buffer.
///
/// # Returns
/// Lowered [`DeriveCtor`].
///
/// # Errors
/// Returns [`OlangError`] if an inline record field carries a malformed `[@default]` attribute.
fn lower_constructor_decl(
    arena: &AstArena,
    ctor: &ConstructorDecl,
    source: &str,
    source_map: &SourceMap,
    edits: &mut Vec<SourceTextEdit>,
) -> OlangResult<DeriveCtor> {
    let explicit_vars: Vec<String> = ctor
        .explicit_type_vars
        .iter()
        .map(|id| id.as_str().to_owned())
        .collect();
    let args = match &ctor.args {
        ConstructorArgs::Tuple(tys) => DeriveCtorArgs::Tuple(
            tys.iter()
                .map(|&id| {
                    replace_explicit_gadt_vars(&lower_surface_type(arena, id), &explicit_vars)
                })
                .collect(),
        ),
        ConstructorArgs::InlineRecord(fields) => {
            let mut rfs = lower_record_fields(arena, fields, source, source_map, edits)?;
            for rf in &mut rfs {
                rf.ty = replace_explicit_gadt_vars(&rf.ty, &explicit_vars);
            }
            DeriveCtorArgs::InlineRecord(rfs)
        }
    };
    let gadt_ret = ctor
        .gadt_ret
        .map(|id| replace_explicit_gadt_vars(&lower_surface_type(arena, id), &explicit_vars));
    Ok(DeriveCtor {
        name: ctor.name.as_str().to_owned(),
        args,
        gadt_ret,
    })
}

/// Lowers a surface [`TypeDecl`] into [`DeriveTypeDecl`] once its active `derivers` are known.
///
/// # Arguments
/// * `arena` - Parsed [`AstArena`].
/// * `decl` - Surface [`TypeDecl`].
/// * `derivers` - Active deduplicated [`DeriverKind`] list for `decl`.
/// * `source` - Preprocessed UTF-8 source buffer.
/// * `source_map` - [`SourceMap`] for diagnostics.
/// * `edits` - Mutable [`SourceTextEdit`] buffer.
///
/// # Returns
/// Lowered [`DeriveTypeDecl`].
///
/// # Errors
/// Returns [`OlangError`] on malformed field attributes.
fn lower_type_decl_for_deriving(
    arena: &AstArena,
    decl: &TypeDecl,
    derivers: Vec<DeriverKind>,
    source: &str,
    source_map: &SourceMap,
    edits: &mut Vec<SourceTextEdit>,
) -> OlangResult<DeriveTypeDecl> {
    let params = resolve_decl_param_names(decl);
    let repr = match &decl.kind {
        TypeDeclKind::Variant(ctors) => {
            let is_gadt = ctors.iter().any(|c| c.gadt_ret.is_some());
            let mut lowered_ctors = Vec::with_capacity(ctors.len());
            for ctor in ctors {
                lowered_ctors.push(lower_constructor_decl(
                    arena, ctor, source, source_map, edits,
                )?);
            }
            Some(ConcreteDeclRepr::Variant {
                is_gadt,
                ctors: lowered_ctors,
            })
        }
        TypeDeclKind::Record(fields) => Some(ConcreteDeclRepr::Record(lower_record_fields(
            arena, fields, source, source_map, edits,
        )?)),
        TypeDeclKind::Abstract => decl
            .manifest
            .map(|m_id| ConcreteDeclRepr::Alias(lower_surface_type(arena, m_id))),
        TypeDeclKind::Open | TypeDeclKind::External(_) => None,
    };
    Ok(DeriveTypeDecl {
        params,
        name: decl.name.as_str().to_owned(),
        repr,
        derivers,
        span: decl.span,
    })
}

/// Formats the standard `ppx_deriving` function name (`<base>` for `type t`, `<base>_<tname>` otherwise).
///
/// # Arguments
/// * `base` - Base function stem (`"pp"`, `"show"`, `"equal"`, `"compare"`, `"hash"`, `"make"`).
/// * `tname` - Type declaration identifier.
///
/// # Returns
/// Derived OCaml value identifier.
fn ppx_deriving_fn_name(base: &str, tname: &str) -> String {
    if tname == "t" {
        base.to_owned()
    } else {
        format!("{base}_{tname}")
    }
}

/// Formats a possibly module-qualified `ppx_deriving`-style function reference (`pp`, `pp_foo`, `M.pp`, `M.pp_foo`).
///
/// # Arguments
/// * `module_prefix` - Optional module path string (`"M"` or `"M.N"`).
/// * `base` - Base function stem (`"pp"`, `"equal"`, `"compare"`, `"hash"`).
/// * `tname` - Target type constructor name.
///
/// # Returns
/// Qualified OCaml value reference string.
fn qualified_ppx_fn(module_prefix: Option<&str>, base: &str, tname: &str) -> String {
    let unqualified = ppx_deriving_fn_name(base, tname);
    match module_prefix {
        None => unqualified,
        Some(mp) if mp.contains('(') => {
            format!("(let module Olang_f_ = {mp} in Olang_f_.{unqualified})")
        }
        Some(mp) => format!("{mp}.{unqualified}"),
    }
}

/// Formats a possibly module-qualified `<prefix>_<tname>` function reference (`sexp_of_t`, `M.yojson_of_foo`).
///
/// # Arguments
/// * `module_prefix` - Optional module path string (`"M"` or `"M.N"`).
/// * `prefix` - Prefix stem (`"sexp_of"` or `"yojson_of"`).
/// * `tname` - Target type constructor name.
///
/// # Returns
/// Qualified OCaml value reference string.
fn qualified_conv_fn(module_prefix: Option<&str>, prefix: &str, tname: &str) -> String {
    let unqualified = format!("{prefix}_{tname}");
    match module_prefix {
        None => unqualified,
        Some(mp) if mp.contains('(') => {
            format!("(let module Olang_f_ = {mp} in Olang_f_.{unqualified})")
        }
        Some(mp) => format!("{mp}.{unqualified}"),
    }
}

/// Formats the applied type expression `('a, 'b) tname` (or `('g0, 'g1) tname` with locally abstract names).
///
/// # Arguments
/// * `param_tokens` - Formatted type parameter tokens (e.g. `["'a", "'b"]` or `["olang_g0", "olang_g1"]`).
/// * `tname` - Declared type name.
///
/// # Returns
/// Surface OCaml applied type string.
fn format_applied_self_type(param_tokens: &[String], tname: &str) -> String {
    if param_tokens.is_empty() {
        tname.to_owned()
    } else {
        format!("({}) {tname}", param_tokens.join(", "))
    }
}

/// Emits `.mli` / `sig ... end` `val` specifications for all active derivers on `decl`.
///
/// # Arguments
/// * `decl` - Lowered [`DeriveTypeDecl`].
/// * `source_map` - [`SourceMap`] for error reporting when `make` is used on non-records.
///
/// # Returns
/// Newline-separated OCaml `val ...` signature items.
///
/// # Errors
/// Returns [`OlangError::Syntax`] if `[@@deriving make]` is requested on a non-record declaration.
fn emit_sig_items_for_decl(decl: &DeriveTypeDecl, source_map: &SourceMap) -> OlangResult<String> {
    let quoted_params: Vec<String> = decl.params.iter().map(|p| format!("'{p}")).collect();
    let self_ty = format_applied_self_type(&quoted_params, &decl.name);
    let mut out = String::new();
    for deriver in &decl.derivers {
        match deriver {
            DeriverKind::Show => {
                let mut pp_arrows = String::new();
                for qp in &quoted_params {
                    let _ = write!(pp_arrows, "(Format.formatter -> {qp} -> unit) -> ");
                }
                let pp_name = ppx_deriving_fn_name("pp", &decl.name);
                let show_name = ppx_deriving_fn_name("show", &decl.name);
                let _ = writeln!(
                    out,
                    "\nval {pp_name} : {pp_arrows}Format.formatter -> {self_ty} -> unit"
                );
                let _ = writeln!(out, "val {show_name} : {pp_arrows}{self_ty} -> string");
            }
            DeriverKind::Equal => {
                let mut arrows = String::new();
                for qp in &quoted_params {
                    let _ = write!(arrows, "({qp} -> {qp} -> bool) -> ");
                }
                let fn_name = ppx_deriving_fn_name("equal", &decl.name);
                let _ = writeln!(
                    out,
                    "\nval {fn_name} : {arrows}{self_ty} -> {self_ty} -> bool"
                );
            }
            DeriverKind::Compare => {
                let mut arrows = String::new();
                for qp in &quoted_params {
                    let _ = write!(arrows, "({qp} -> {qp} -> int) -> ");
                }
                let fn_name = ppx_deriving_fn_name("compare", &decl.name);
                let _ = writeln!(
                    out,
                    "\nval {fn_name} : {arrows}{self_ty} -> {self_ty} -> int"
                );
            }
            DeriverKind::Hash => {
                let mut arrows = String::new();
                for qp in &quoted_params {
                    let _ = write!(arrows, "({qp} -> int) -> ");
                }
                let fn_name = ppx_deriving_fn_name("hash", &decl.name);
                let _ = writeln!(out, "\nval {fn_name} : {arrows}{self_ty} -> int");
            }
            DeriverKind::Make => {
                let Some(ConcreteDeclRepr::Record(ref fields)) = decl.repr else {
                    return Err(syntax_err_at(
                        source_map,
                        decl.span,
                        "record type declaration for [@@deriving make]",
                        &decl.name,
                    ));
                };
                out.push_str(&emit_make_sig_item(&decl.name, &self_ty, fields));
            }
            DeriverKind::SexpOfLite | DeriverKind::YojsonOfLite => {
                let prefix = if *deriver == DeriverKind::SexpOfLite {
                    "sexp_of"
                } else {
                    "yojson_of"
                };
                let mut arrows = String::new();
                for qp in &quoted_params {
                    let _ = write!(arrows, "({qp} -> string) -> ");
                }
                let _ = writeln!(
                    out,
                    "\nval {prefix}_{} : {arrows}{self_ty} -> string",
                    decl.name
                );
            }
        }
    }
    Ok(out)
}

/// Emits the `.mli` `val make[_<name>] : ...` specification for a record declaration.
///
/// # Arguments
/// * `tname` - Declared record type name.
/// * `self_ty` - Formatted return type (`cfg` or `('a, 'b) entry`).
/// * `fields` - Lowered [`DeriveRecordField`] slice.
///
/// # Returns
/// Formatted `val make...` signature item string.
fn emit_make_sig_item(tname: &str, self_ty: &str, fields: &[DeriveRecordField]) -> String {
    let fn_name = ppx_deriving_fn_name("make", tname);
    let mut has_optional = false;
    let mut sig = String::new();
    for rf in fields {
        if rf.default_expr.is_some() {
            has_optional = true;
            let _ = write!(sig, "?{}:({}) -> ", rf.name, rf.clean_ty_src);
        } else if let Some(ref inner_opt) = rf.option_inner_src {
            has_optional = true;
            let _ = write!(sig, "?{}:({}) -> ", rf.name, inner_opt);
        } else {
            let _ = write!(sig, "{}:({}) -> ", rf.name, rf.clean_ty_src);
        }
    }
    if has_optional {
        sig.push_str("unit -> ");
    }
    format!("\nval {fn_name} : {sig}{self_ty}\n")
}

/// Emits the `.ml` `let make[_<name>] ... = { ... }` constructor definition for a record declaration.
///
/// # Arguments
/// * `decl` - Lowered [`DeriveTypeDecl`].
/// * `fields` - Lowered [`DeriveRecordField`] slice.
///
/// # Returns
/// Formatted `let make...` implementation string.
fn emit_make_decl_binding(decl: &DeriveTypeDecl, fields: &[DeriveRecordField]) -> String {
    let fn_name = ppx_deriving_fn_name("make", &decl.name);
    let quoted_params: Vec<String> = decl.params.iter().map(|p| format!("'{p}")).collect();
    let self_ty = format_applied_self_type(&quoted_params, &decl.name);
    let mut has_optional = false;
    let mut params = String::new();
    let mut rec_inits = Vec::with_capacity(fields.len());
    for rf in fields {
        if let Some(ref def_src) = rf.default_expr {
            has_optional = true;
            let _ = write!(params, " ?({} = ({def_src}))", rf.name);
        } else if rf.option_inner_src.is_some() {
            has_optional = true;
            let _ = write!(params, " ?{}", rf.name);
        } else {
            let _ = write!(params, " ~{}", rf.name);
        }
        rec_inits.push(format!("{0} = {0}", rf.name));
    }
    if has_optional {
        params.push_str(" ()");
    }
    format!(
        "\nlet {fn_name}{params} : {self_ty} = {{ {} }} [@@ocaml.warning \"-32\"]\n",
        rec_inits.join("; ")
    )
}

/// Builds the parameter-variable to `_poly_<idx>` lookup map for a declaration or GADT constructor arm.
///
/// # Arguments
/// * `decl_params` - Declaration-level type parameter names.
/// * `gadt_ret` - Optional GADT constructor return [`DeriveType`].
///
/// # Returns
/// Map from active type variable names to `_poly_<idx>` function parameter identifiers.
fn build_ctor_param_map(
    decl_params: &[String],
    gadt_ret: Option<&DeriveType>,
) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    if let Some(DeriveType::Constr { args, .. }) = gadt_ret {
        for (idx, arg) in args.iter().enumerate() {
            if let DeriveType::Var(v) = arg {
                map.entry(v.clone())
                    .or_insert_with(|| format!("_poly_{idx}"));
            }
        }
    } else {
        for (idx, pname) in decl_params.iter().enumerate() {
            map.insert(pname.clone(), format!("_poly_{idx}"));
        }
    }
    map
}

/// Formats a tuple destructuring pattern `(_t0, ~x:_t1, ...)` for unlabeled and OCaml 5.4+ labeled tuples.
///
/// # Arguments
/// * `slots` - Tuple `(optional_label, slot_type)` slice.
/// * `var_prefix` - Local binder prefix (`"_t"`, `"_a"`, or `"_b"`).
///
/// # Returns
/// Pair `(tuple_pattern, bound_var_names)`.
fn format_tuple_destructure_pat(
    slots: &[(Option<String>, DeriveType)],
    var_prefix: &str,
) -> (String, Vec<String>) {
    let mut pat_parts = Vec::with_capacity(slots.len());
    let mut vars = Vec::with_capacity(slots.len());
    for (idx, (lbl, _)) in slots.iter().enumerate() {
        let vname = format!("{var_prefix}{idx}");
        pat_parts.push(
            lbl.as_ref()
                .map_or_else(|| vname.clone(), |l| format!("~{l}:{vname}")),
        );
        vars.push(vname);
    }
    (format!("({})", pat_parts.join(", ")), vars)
}

/// Formats a constructor destructuring pattern (`Ctor`, `Ctor _x0`, `Ctor (_x0, _x1)`, or `Ctor { f = _x0 }`).
///
/// # Arguments
/// * `ctor` - Lowered [`DeriveCtor`].
/// * `var_prefix` - Local binder prefix (`"_x"`, `"_a"`, or `"_b"`).
///
/// # Returns
/// Pair `(ctor_pattern, bound_var_names)`.
fn format_ctor_destructure_pat(ctor: &DeriveCtor, var_prefix: &str) -> (String, Vec<String>) {
    match &ctor.args {
        DeriveCtorArgs::Tuple(tys) => {
            if tys.is_empty() {
                (ctor.name.clone(), Vec::new())
            } else if tys.len() == 1 {
                let v0 = format!("{var_prefix}0");
                (format!("{} {v0}", ctor.name), vec![v0])
            } else {
                let vars: Vec<String> = (0..tys.len())
                    .map(|idx| format!("{var_prefix}{idx}"))
                    .collect();
                (format!("{} ({})", ctor.name, vars.join(", ")), vars)
            }
        }
        DeriveCtorArgs::InlineRecord(fields) => {
            let mut f_pats = Vec::with_capacity(fields.len());
            let mut vars = Vec::with_capacity(fields.len());
            for (idx, rf) in fields.iter().enumerate() {
                let v = format!("{var_prefix}{idx}");
                f_pats.push(format!("{} = {v}", rf.name));
                vars.push(v);
            }
            (format!("{} {{ {} }}", ctor.name, f_pats.join("; ")), vars)
        }
    }
}

/// Formats a `let [rec]` binding header (`<name> [: type g0. ...] = fun _poly_0 ...`) handling GADT recursion.
///
/// # Arguments
/// * `fn_name` - Derived function identifier.
/// * `decl` - Enclosing [`DeriveTypeDecl`].
/// * `poly_arrow_fmt` - Callback formatting `(param_type) -> ` per locally abstract parameter (e.g. `|g| format!("({g} -> int)")`).
/// * `tail_sig_fmt` - Callback formatting `<tail>` given `<self_ty>` (e.g. `|s| format!("{s} -> int")`).
/// * `value_params_and_ret` - Trailing `fun` parameter list and `: <ret>` annotation when non-GADT (e.g. `"(_v : ('a) box) : int"`).
/// * `gadt_value_params` - Trailing `fun` parameter names without redundant type annotations when GADT (e.g. `"_v"`).
///
/// # Returns
/// Binding header string up to and including ` -> `.
fn format_derived_binding_header(
    fn_name: &str,
    decl: &DeriveTypeDecl,
    poly_arrow_fmt: &dyn Fn(&str) -> String,
    tail_sig_fmt: &dyn Fn(&str) -> String,
    value_params_and_ret: &str,
    gadt_value_params: &str,
) -> String {
    let is_param_gadt = matches!(
        decl.repr,
        Some(ConcreteDeclRepr::Variant { is_gadt: true, .. })
    ) && !decl.params.is_empty();
    let mut poly_binders = String::new();
    for idx in 0..decl.params.len() {
        let _ = write!(poly_binders, " _poly_{idx}");
    }
    if is_param_gadt {
        let gnames: Vec<String> = (0..decl.params.len())
            .map(|idx| format!("olang_g{idx}"))
            .collect();
        let mut arrows = String::new();
        for g in &gnames {
            arrows.push_str(&poly_arrow_fmt(g));
            arrows.push_str(" -> ");
        }
        let g_self = format_applied_self_type(&gnames, &decl.name);
        let tail = tail_sig_fmt(&g_self);
        format!(
            "{fn_name} : type {}. {arrows}{tail} = fun{poly_binders} {gadt_value_params} -> ",
            gnames.join(" ")
        )
    } else {
        format!("{fn_name} = fun{poly_binders} {value_params_and_ret} -> ")
    }
}

/// Emits a first-class `(Format.formatter -> <ty> -> unit)` printer expression for `ty`.
///
/// # Arguments
/// * `ty` - Target [`DeriveType`].
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml printer function expression.
fn emit_pp_type_fn(ty: &DeriveType, param_map: &BTreeMap<String, String>) -> String {
    match ty {
        DeriveType::Var(v) => param_map.get(v).cloned().unwrap_or_else(|| {
            String::from("(fun _ppf _ -> Format.pp_print_string _ppf \"<poly>\")")
        }),
        DeriveType::Tuple(slots) => {
            let (pat, vars) = format_tuple_destructure_pat(slots, "_t");
            let mut steps = vec![String::from("Format.pp_print_string _ppf \"(\"")];
            for (idx, ((lbl, sub_ty), var)) in slots.iter().zip(vars.iter()).enumerate() {
                if idx > 0 {
                    steps.push(String::from("Format.pp_print_string _ppf \", \""));
                }
                if let Some(l) = lbl {
                    steps.push(format!("Format.pp_print_string _ppf \"~{l}:\""));
                }
                let sub_fn = emit_pp_type_fn(sub_ty, param_map);
                steps.push(format!("{sub_fn} _ppf {var}"));
            }
            steps.push(String::from("Format.pp_print_string _ppf \")\""));
            format!("(fun _ppf {pat} -> ({}))", steps.join("; "))
        }
        DeriveType::Constr {
            args,
            module_prefix,
            name,
        } => emit_pp_constr_fn(args, module_prefix.as_deref(), name, param_map),
        DeriveType::PolyVariant { openness, fields } => {
            emit_pp_poly_variant_fn(*openness, fields, param_map)
        }
        DeriveType::Opaque => {
            String::from("(fun _ppf _ -> Format.pp_print_string _ppf \"<opaque>\")")
        }
    }
}

/// Returns the static OCaml printer expression for a zero-argument built-in scalar type, if `name` is one.
///
/// # Arguments
/// * `name` - Unqualified type constructor identifier.
///
/// # Returns
/// `Some(printer_expr)` for built-in OCaml scalar types, or `None` for user-defined types.
fn emit_pp_prim_fn(name: &str) -> Option<&'static str> {
    match name {
        "int" => Some("Format.pp_print_int"),
        "int32" => {
            Some("(fun _ppf _x -> Format.pp_print_string _ppf (Int32.to_string _x ^ \"l\"))")
        }
        "int64" => {
            Some("(fun _ppf _x -> Format.pp_print_string _ppf (Int64.to_string _x ^ \"L\"))")
        }
        "nativeint" => {
            Some("(fun _ppf _x -> Format.pp_print_string _ppf (Nativeint.to_string _x ^ \"n\"))")
        }
        "float" => Some("Format.pp_print_float"),
        "bool" => Some("Format.pp_print_bool"),
        "char" => {
            Some("(fun _ppf _x -> Format.pp_print_string _ppf (\"'\" ^ Char.escaped _x ^ \"'\"))")
        }
        "string" => Some(
            "(fun _ppf _x -> Format.pp_print_string _ppf (\"\\\"\" ^ String.escaped _x ^ \"\\\"\"))",
        ),
        "bytes" => Some(
            "(fun _ppf _x -> Format.pp_print_string _ppf (\"\\\"\" ^ String.escaped (Bytes.to_string _x) ^ \"\\\"\"))",
        ),
        "unit" => Some("(fun _ppf () -> Format.pp_print_string _ppf \"()\")"),
        _ => None,
    }
}

/// Emits a `(Format.formatter -> <constr_ty> -> unit)` printer expression for a nominal or built-in type constructor.
///
/// # Arguments
/// * `args` - Applied type arguments.
/// * `module_prefix` - Optional qualifying module path.
/// * `name` - Type constructor identifier.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml printer function expression.
fn emit_pp_constr_fn(
    args: &[DeriveType],
    module_prefix: Option<&str>,
    name: &str,
    param_map: &BTreeMap<String, String>,
) -> String {
    if module_prefix.is_none()
        && args.is_empty()
        && let Some(prim_expr) = emit_pp_prim_fn(name)
    {
        return String::from(prim_expr);
    }
    if module_prefix.is_none()
        && let [a0] = args
    {
        let p0 = emit_pp_type_fn(a0, param_map);
        match name {
            "option" => {
                return format!(
                    "(fun _ppf _opt -> match _opt with | None -> Format.pp_print_string _ppf \"None\" | Some _v -> (Format.pp_print_string _ppf \"Some (\"; {p0} _ppf _v; Format.pp_print_string _ppf \")\"))"
                );
            }
            "list" => {
                return format!(
                    "(fun _ppf _xs -> (Format.pp_print_string _ppf \"[\"; let rec _loop = function | [] -> () | [_h] -> {p0} _ppf _h | _h :: _tl -> ({p0} _ppf _h; Format.pp_print_string _ppf \"; \"; _loop _tl) in _loop _xs; Format.pp_print_string _ppf \"]\"))"
                );
            }
            "array" => {
                return format!(
                    "(fun _ppf _arr -> (Format.pp_print_string _ppf \"[|\"; for _i = 0 to Array.length _arr - 1 do if _i > 0 then Format.pp_print_string _ppf \"; \"; {p0} _ppf (Array.get _arr _i) done; Format.pp_print_string _ppf \"|]\"))"
                );
            }
            "iarray" => {
                return format!(
                    "(fun _ppf _arr -> (Format.pp_print_string _ppf \"[|:\"; for _i = 0 to Iarray.length _arr - 1 do if _i > 0 then Format.pp_print_string _ppf \"; \"; {p0} _ppf (Iarray.get _arr _i) done; Format.pp_print_string _ppf \":|]\"))"
                );
            }
            _ => {}
        }
    }
    if module_prefix.is_none()
        && name == "result"
        && let [a0, a1] = args
    {
        let p0 = emit_pp_type_fn(a0, param_map);
        let p1 = emit_pp_type_fn(a1, param_map);
        return format!(
            "(fun _ppf _res -> match _res with | Ok _v -> (Format.pp_print_string _ppf \"Ok (\"; {p0} _ppf _v; Format.pp_print_string _ppf \")\") | Error _e -> (Format.pp_print_string _ppf \"Error (\"; {p1} _ppf _e; Format.pp_print_string _ppf \")\"))"
        );
    }
    let callee = qualified_ppx_fn(module_prefix, "pp", name);
    if args.is_empty() {
        callee
    } else {
        let rendered_args: Vec<String> =
            args.iter().map(|a| emit_pp_type_fn(a, param_map)).collect();
        format!("({callee} {})", rendered_args.join(" "))
    }
}

/// Emits a `(Format.formatter -> <poly_var> -> unit)` printer expression for a polymorphic variant row.
///
/// # Arguments
/// * `openness` - [`PolyRowOpenness`] controlling open `[>` fallback arm generation.
/// * `fields` - Row tag and inherited-type entries.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml printer function expression.
fn emit_pp_poly_variant_fn(
    openness: PolyRowOpenness,
    fields: &[DerivePolyField],
    param_map: &BTreeMap<String, String>,
) -> String {
    let mut arms = Vec::with_capacity(fields.len().saturating_add(1));
    for pf in fields {
        match pf {
            DerivePolyField::Tag {
                name,
                payload: None,
            } => {
                arms.push(format!(
                    "| `{name} -> Format.pp_print_string _ppf \"`{name}\""
                ));
            }
            DerivePolyField::Tag {
                name,
                payload: Some(pty),
            } => {
                let pfn = emit_pp_type_fn(pty, param_map);
                arms.push(format!(
                    "| `{name} _pv -> (Format.pp_print_string _ppf \"`{name} (\"; {pfn} _ppf _pv; Format.pp_print_string _ppf \")\")"
                ));
            }
            DerivePolyField::Inherit {
                args,
                module_prefix,
                name,
            } => {
                let pat_ty = module_prefix
                    .as_deref()
                    .map_or_else(|| name.clone(), |mp| format!("{mp}.{name}"));
                let pfn = emit_pp_constr_fn(args, module_prefix.as_deref(), name, param_map);
                arms.push(format!("| (#{pat_ty} as _inh) -> {pfn} _ppf _inh"));
            }
        }
    }
    if openness == PolyRowOpenness::OpenRow || arms.is_empty() {
        arms.push(String::from(
            "| (_ [@ocaml.warning \"-11\"]) -> Format.pp_print_string _ppf \"<poly_var>\"",
        ));
    }
    format!(
        "(fun _ppf _pv_val -> match _pv_val with {})",
        arms.join(" ")
    )
}

/// Emits the `pp[_<name>]` binding clause (without leading `let`/`and`) for `decl`.
///
/// # Arguments
/// * `decl` - Lowered [`DeriveTypeDecl`].
/// * `repr` - Concrete declaration representation.
///
/// # Returns
/// Binding clause text `<pp_name> ... = fun ... [@@ocaml.warning ...]`.
fn emit_pp_decl_binding(decl: &DeriveTypeDecl, repr: &ConcreteDeclRepr) -> String {
    let pp_name = ppx_deriving_fn_name("pp", &decl.name);
    let quoted_params: Vec<String> = decl.params.iter().map(|p| format!("'{p}")).collect();
    let self_ty = format_applied_self_type(&quoted_params, &decl.name);
    let header = format_derived_binding_header(
        &pp_name,
        decl,
        &|g| format!("(Format.formatter -> {g} -> unit)"),
        &|s| format!("Format.formatter -> {s} -> unit"),
        &format!("_ppf (_v : {self_ty}) : unit"),
        "_ppf _v",
    );
    let body = match repr {
        ConcreteDeclRepr::Variant { ctors, .. } => {
            let mut arms = Vec::with_capacity(ctors.len());
            for ctor in ctors {
                let pmap = build_ctor_param_map(&decl.params, ctor.gadt_ret.as_ref());
                let (pat, vars) = format_ctor_destructure_pat(ctor, "_x");
                let rhs = match &ctor.args {
                    DeriveCtorArgs::Tuple(tys) => {
                        if tys.is_empty() {
                            format!("Format.pp_print_string _ppf \"{}\"", ctor.name)
                        } else {
                            let mut steps =
                                vec![format!("Format.pp_print_string _ppf \"{} (\"", ctor.name)];
                            for (idx, (ty, v)) in tys.iter().zip(vars.iter()).enumerate() {
                                if idx > 0 {
                                    steps.push(String::from("Format.pp_print_string _ppf \", \""));
                                }
                                let pfn = emit_pp_type_fn(ty, &pmap);
                                steps.push(format!("{pfn} _ppf {v}"));
                            }
                            steps.push(String::from("Format.pp_print_string _ppf \")\""));
                            format!("({})", steps.join("; "))
                        }
                    }
                    DeriveCtorArgs::InlineRecord(fields) => {
                        let mut steps =
                            vec![format!("Format.pp_print_string _ppf \"{} {{ \"", ctor.name)];
                        for (idx, (rf, v)) in fields.iter().zip(vars.iter()).enumerate() {
                            if idx > 0 {
                                steps.push(String::from("Format.pp_print_string _ppf \"; \""));
                            }
                            steps.push(format!("Format.pp_print_string _ppf \"{} = \"", rf.name));
                            let pfn = emit_pp_type_fn(&rf.ty, &pmap);
                            steps.push(format!("{pfn} _ppf {v}"));
                        }
                        steps.push(String::from("Format.pp_print_string _ppf \" }}\""));
                        format!("({})", steps.join("; "))
                    }
                };
                arms.push(format!("| {pat} -> {rhs}"));
            }
            format!("match _v with {}", arms.join(" "))
        }
        ConcreteDeclRepr::Record(fields) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            let mut f_pats = Vec::with_capacity(fields.len());
            let mut steps = vec![String::from("Format.pp_print_string _ppf \"{ \"")];
            for (idx, rf) in fields.iter().enumerate() {
                let v = format!("_f{idx}");
                f_pats.push(format!("{} = {v}", rf.name));
                if idx > 0 {
                    steps.push(String::from("Format.pp_print_string _ppf \"; \""));
                }
                steps.push(format!("Format.pp_print_string _ppf \"{} = \"", rf.name));
                let pfn = emit_pp_type_fn(&rf.ty, &pmap);
                steps.push(format!("{pfn} _ppf {v}"));
            }
            steps.push(String::from("Format.pp_print_string _ppf \" }\""));
            format!(
                "let {{ {} }} = _v in ({})",
                f_pats.join("; "),
                steps.join("; ")
            )
        }
        ConcreteDeclRepr::Alias(ty) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            format!("{} _ppf _v", emit_pp_type_fn(ty, &pmap))
        }
    };
    format!("{header}{body} [@@ocaml.warning \"-4-8-11-26-27-32-39\"]")
}

/// Emits the standalone `let show[_<name>] ... = Format.asprintf "%a" ...` binding for `decl`.
///
/// # Arguments
/// * `decl` - Lowered [`DeriveTypeDecl`].
///
/// # Returns
/// Complete `let show...` item string.
fn emit_show_decl_binding(decl: &DeriveTypeDecl) -> String {
    let pp_name = ppx_deriving_fn_name("pp", &decl.name);
    let show_name = ppx_deriving_fn_name("show", &decl.name);
    let quoted_params: Vec<String> = decl.params.iter().map(|p| format!("'{p}")).collect();
    let self_ty = format_applied_self_type(&quoted_params, &decl.name);
    let mut poly_args = String::new();
    for idx in 0..decl.params.len() {
        let _ = write!(poly_args, " _poly_{idx}");
    }
    let pp_applied = if decl.params.is_empty() {
        pp_name
    } else {
        format!("({pp_name}{poly_args})")
    };
    let header = format_derived_binding_header(
        &show_name,
        decl,
        &|g| format!("(Format.formatter -> {g} -> unit)"),
        &|s| format!("{s} -> string"),
        &format!("(_v : {self_ty}) : string"),
        "_v",
    );
    format!(
        "\nlet {header}Format.asprintf \"%a\" {pp_applied} _v [@@ocaml.warning \"-26-27-32\"]\n"
    )
}

/// Emits a first-class `(<ty> -> <ty> -> bool)` structural equality function expression for `ty`.
///
/// # Arguments
/// * `ty` - Target [`DeriveType`].
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml equality function expression.
fn emit_eq_type_fn(ty: &DeriveType, param_map: &BTreeMap<String, String>) -> String {
    match ty {
        DeriveType::Var(v) => param_map.get(v).cloned().unwrap_or_else(|| {
            String::from("(fun _a _b -> (Hashtbl.hash _a) = (Hashtbl.hash _b))")
        }),
        DeriveType::Tuple(slots) => {
            let (pat_a, vars_a) = format_tuple_destructure_pat(slots, "_a");
            let (pat_b, vars_b) = format_tuple_destructure_pat(slots, "_b");
            let mut checks = Vec::with_capacity(slots.len());
            for (((_, sub_ty), va), vb) in slots.iter().zip(vars_a.iter()).zip(vars_b.iter()) {
                let sub_fn = emit_eq_type_fn(sub_ty, param_map);
                checks.push(format!("({sub_fn} {va} {vb})"));
            }
            format!("(fun {pat_a} {pat_b} -> {})", checks.join(" && "))
        }
        DeriveType::Constr {
            args,
            module_prefix,
            name,
        } => emit_eq_constr_fn(args, module_prefix.as_deref(), name, param_map),
        DeriveType::PolyVariant { fields, .. } => emit_eq_poly_variant_fn(fields, param_map),
        DeriveType::Opaque => String::from("(fun _a _b -> (Hashtbl.hash _a) = (Hashtbl.hash _b))"),
    }
}

/// Emits a `(<constr_ty> -> <constr_ty> -> bool)` equality expression for a nominal or built-in type constructor.
///
/// # Arguments
/// * `args` - Applied type arguments.
/// * `module_prefix` - Optional qualifying module path.
/// * `name` - Type constructor identifier.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml equality function expression.
fn emit_eq_constr_fn(
    args: &[DeriveType],
    module_prefix: Option<&str>,
    name: &str,
    param_map: &BTreeMap<String, String>,
) -> String {
    if module_prefix.is_none() && args.is_empty() {
        match name {
            "int" | "int32" | "int64" | "nativeint" | "bool" | "char" | "string" | "bytes" => {
                return format!("(fun (_a : {name}) (_b : {name}) -> _a = _b)");
            }
            "float" => {
                return String::from("(fun (_a : float) (_b : float) -> Float.compare _a _b = 0)");
            }
            "unit" => return String::from("(fun () () -> true)"),
            _ => {}
        }
    }
    if module_prefix.is_none()
        && let [a0] = args
    {
        let e0 = emit_eq_type_fn(a0, param_map);
        match name {
            "option" => {
                return format!(
                    "(fun _oa _ob -> match (_oa, _ob) with | (None, None) -> true | (Some _a, Some _b) -> {e0} _a _b | (_ [@ocaml.warning \"-11\"]) -> false)"
                );
            }
            "list" => {
                return format!(
                    "(let rec _eq_xs _la _lb = match (_la, _lb) with | ([], []) -> true | (_ha :: _ta, _hb :: _tb) -> {e0} _ha _hb && _eq_xs _ta _tb | (_ [@ocaml.warning \"-11\"]) -> false in _eq_xs)"
                );
            }
            "array" => {
                return format!(
                    "(fun _aa _ab -> let _na = Array.length _aa in if _na <> Array.length _ab then false else (let rec _lp _i = if _i >= _na then true else ({e0} (Array.get _aa _i) (Array.get _ab _i) && _lp (_i + 1)) in _lp 0))"
                );
            }
            "iarray" => {
                return format!(
                    "(fun _aa _ab -> let _na = Iarray.length _aa in if _na <> Iarray.length _ab then false else (let rec _lp _i = if _i >= _na then true else ({e0} (Iarray.get _aa _i) (Iarray.get _ab _i) && _lp (_i + 1)) in _lp 0))"
                );
            }
            _ => {}
        }
    }
    if module_prefix.is_none()
        && name == "result"
        && let [a0, a1] = args
    {
        let e0 = emit_eq_type_fn(a0, param_map);
        let e1 = emit_eq_type_fn(a1, param_map);
        return format!(
            "(fun _ra _rb -> match (_ra, _rb) with | (Ok _a, Ok _b) -> {e0} _a _b | (Error _ea, Error _eb) -> {e1} _ea _eb | (_ [@ocaml.warning \"-11\"]) -> false)"
        );
    }
    let callee = qualified_ppx_fn(module_prefix, "equal", name);
    if args.is_empty() {
        callee
    } else {
        let rendered_args: Vec<String> =
            args.iter().map(|a| emit_eq_type_fn(a, param_map)).collect();
        format!("({callee} {})", rendered_args.join(" "))
    }
}

/// Emits a `(<poly_var> -> <poly_var> -> bool)` equality expression for a polymorphic variant row.
///
/// # Arguments
/// * `fields` - Row tag and inherited-type entries.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml equality function expression.
fn emit_eq_poly_variant_fn(
    fields: &[DerivePolyField],
    param_map: &BTreeMap<String, String>,
) -> String {
    let mut arms = Vec::with_capacity(fields.len().saturating_add(1));
    for pf in fields {
        match pf {
            DerivePolyField::Tag {
                name,
                payload: None,
            } => {
                arms.push(format!("| (`{name}, `{name}) -> true"));
            }
            DerivePolyField::Tag {
                name,
                payload: Some(pty),
            } => {
                let efn = emit_eq_type_fn(pty, param_map);
                arms.push(format!("| (`{name} _a, `{name} _b) -> {efn} _a _b"));
            }
            DerivePolyField::Inherit {
                args,
                module_prefix,
                name,
            } => {
                let pat_ty = module_prefix
                    .as_deref()
                    .map_or_else(|| name.clone(), |mp| format!("{mp}.{name}"));
                let efn = emit_eq_constr_fn(args, module_prefix.as_deref(), name, param_map);
                arms.push(format!(
                    "| ((#{pat_ty} as _ia), (#{pat_ty} as _ib)) -> {efn} _ia _ib"
                ));
            }
        }
    }
    arms.push(String::from("| (_ [@ocaml.warning \"-11\"]) -> false"));
    format!("(fun _pa _pb -> match (_pa, _pb) with {})", arms.join(" "))
}

/// Emits the `equal[_<name>]` binding clause (without leading `let`/`and`) for `decl`.
///
/// # Arguments
/// * `decl` - Lowered [`DeriveTypeDecl`].
/// * `repr` - Concrete declaration representation.
///
/// # Returns
/// Binding clause text `<equal_name> ... = fun ... [@@ocaml.warning ...]`.
fn emit_eq_decl_binding(decl: &DeriveTypeDecl, repr: &ConcreteDeclRepr) -> String {
    let fn_name = ppx_deriving_fn_name("equal", &decl.name);
    let quoted_params: Vec<String> = decl.params.iter().map(|p| format!("'{p}")).collect();
    let self_ty = format_applied_self_type(&quoted_params, &decl.name);
    let header = format_derived_binding_header(
        &fn_name,
        decl,
        &|g| format!("({g} -> {g} -> bool)"),
        &|s| format!("{s} -> {s} -> bool"),
        &format!("(_lhs : {self_ty}) (_rhs : {self_ty}) : bool"),
        "_lhs _rhs",
    );
    let body = match repr {
        ConcreteDeclRepr::Variant { ctors, .. } => {
            let mut arms = Vec::with_capacity(ctors.len().saturating_add(1));
            for ctor in ctors {
                let pmap = build_ctor_param_map(&decl.params, ctor.gadt_ret.as_ref());
                let (pat_a, vars_a) = format_ctor_destructure_pat(ctor, "_a");
                let (pat_b, vars_b) = format_ctor_destructure_pat(ctor, "_b");
                let tys: Vec<&DeriveType> = match &ctor.args {
                    DeriveCtorArgs::Tuple(ts) => ts.iter().collect(),
                    DeriveCtorArgs::InlineRecord(fs) => fs.iter().map(|f| &f.ty).collect(),
                };
                let rhs = if tys.is_empty() {
                    String::from("true")
                } else {
                    let checks: Vec<String> = tys
                        .iter()
                        .zip(vars_a.iter())
                        .zip(vars_b.iter())
                        .map(|((ty, va), vb)| format!("({} {va} {vb})", emit_eq_type_fn(ty, &pmap)))
                        .collect();
                    checks.join(" && ")
                };
                arms.push(format!("| ({pat_a}, {pat_b}) -> {rhs}"));
            }
            if ctors.len() != 1 {
                arms.push(String::from("| (_ [@ocaml.warning \"-11\"]) -> false"));
            }
            format!("match (_lhs, _rhs) with {}", arms.join(" "))
        }
        ConcreteDeclRepr::Record(fields) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            let mut pats_a = Vec::with_capacity(fields.len());
            let mut pats_b = Vec::with_capacity(fields.len());
            let mut checks = Vec::with_capacity(fields.len());
            for (idx, rf) in fields.iter().enumerate() {
                let va = format!("_a{idx}");
                let vb = format!("_b{idx}");
                pats_a.push(format!("{} = {va}", rf.name));
                pats_b.push(format!("{} = {vb}", rf.name));
                checks.push(format!("({} {va} {vb})", emit_eq_type_fn(&rf.ty, &pmap)));
            }
            format!(
                "let {{ {} }} = _lhs in let {{ {} }} = _rhs in ({})",
                pats_a.join("; "),
                pats_b.join("; "),
                checks.join(" && ")
            )
        }
        ConcreteDeclRepr::Alias(ty) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            format!("{} _lhs _rhs", emit_eq_type_fn(ty, &pmap))
        }
    };
    format!("{header}{body} [@@ocaml.warning \"-4-8-11-26-27-32-39\"]")
}

/// Formats a right-nested lexicographic comparison chain over `step_exprs` (`let _c = e0 in if _c <> 0 then _c else ...`).
///
/// # Arguments
/// * `step_exprs` - Ordered integer-returning comparison expressions.
///
/// # Returns
/// Lexicographic OCaml comparison expression returning `0` when `step_exprs` is empty.
fn chain_lexicographic_comparisons(step_exprs: &[String]) -> String {
    let mut acc = String::from("0");
    for expr in step_exprs.iter().rev() {
        if acc == "0" {
            acc.clone_from(expr);
        } else {
            acc = format!("(let _c = {expr} in if _c <> 0 then _c else {acc})");
        }
    }
    acc
}

/// Emits a first-class `(<ty> -> <ty> -> int)` total-ordering comparison expression for `ty`.
///
/// # Arguments
/// * `ty` - Target [`DeriveType`].
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml comparison function expression.
fn emit_cmp_type_fn(ty: &DeriveType, param_map: &BTreeMap<String, String>) -> String {
    match ty {
        DeriveType::Var(v) => param_map.get(v).cloned().unwrap_or_else(|| {
            String::from(
                "(fun _a _b -> let _ha = Hashtbl.hash _a in let _hb = Hashtbl.hash _b in if _ha < _hb then -1 else if _ha > _hb then 1 else 0)",
            )
        }),
        DeriveType::Tuple(slots) => {
            let (pat_a, vars_a) = format_tuple_destructure_pat(slots, "_a");
            let (pat_b, vars_b) = format_tuple_destructure_pat(slots, "_b");
            let steps: Vec<String> = slots
                .iter()
                .zip(vars_a.iter())
                .zip(vars_b.iter())
                .map(|(((_, sub_ty), va), vb)| {
                    format!("{} {va} {vb}", emit_cmp_type_fn(sub_ty, param_map))
                })
                .collect();
            format!(
                "(fun {pat_a} {pat_b} -> {})",
                chain_lexicographic_comparisons(&steps)
            )
        }
        DeriveType::Constr {
            args,
            module_prefix,
            name,
        } => emit_cmp_constr_fn(args, module_prefix.as_deref(), name, param_map),
        DeriveType::PolyVariant { fields, .. } => emit_cmp_poly_variant_fn(fields, param_map),
        DeriveType::Opaque => String::from(
            "(fun _a _b -> let _ha = Hashtbl.hash _a in let _hb = Hashtbl.hash _b in if _ha < _hb then -1 else if _ha > _hb then 1 else 0)",
        ),
    }
}

/// Emits a `(<constr_ty> -> <constr_ty> -> int)` comparison expression for a nominal or built-in type constructor.
///
/// # Arguments
/// * `args` - Applied type arguments.
/// * `module_prefix` - Optional qualifying module path.
/// * `name` - Type constructor identifier.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml comparison function expression.
fn emit_cmp_constr_fn(
    args: &[DeriveType],
    module_prefix: Option<&str>,
    name: &str,
    param_map: &BTreeMap<String, String>,
) -> String {
    if module_prefix.is_none() && args.is_empty() {
        match name {
            "int" | "int32" | "int64" | "nativeint" | "bool" | "char" | "string" | "bytes" => {
                return format!(
                    "(fun (_a : {name}) (_b : {name}) -> if _a < _b then -1 else if _a > _b then 1 else 0)"
                );
            }
            "float" => return String::from("Float.compare"),
            "unit" => return String::from("(fun () () -> 0)"),
            _ => {}
        }
    }
    if module_prefix.is_none()
        && let [a0] = args
    {
        let c0 = emit_cmp_type_fn(a0, param_map);
        match name {
            "option" => {
                return format!(
                    "(fun _oa _ob -> match (_oa, _ob) with | (None, None) -> 0 | (None, Some _) -> -1 | (Some _, None) -> 1 | (Some _a, Some _b) -> {c0} _a _b)"
                );
            }
            "list" => {
                return format!(
                    "(let rec _cmp_xs _la _lb = match (_la, _lb) with | ([], []) -> 0 | ([], _ :: _) -> -1 | (_ :: _, []) -> 1 | (_ha :: _ta, _hb :: _tb) -> (let _c = {c0} _ha _hb in if _c <> 0 then _c else _cmp_xs _ta _tb) in _cmp_xs)"
                );
            }
            "array" => {
                return format!(
                    "(fun _aa _ab -> let _na = Array.length _aa in let _nb = Array.length _ab in let _m = if _na < _nb then _na else _nb in let rec _lp _i = if _i >= _m then (if _na < _nb then -1 else if _na > _nb then 1 else 0) else (let _c = {c0} (Array.get _aa _i) (Array.get _ab _i) in if _c <> 0 then _c else _lp (_i + 1)) in _lp 0)"
                );
            }
            "iarray" => {
                return format!(
                    "(fun _aa _ab -> let _na = Iarray.length _aa in let _nb = Iarray.length _ab in let _m = if _na < _nb then _na else _nb in let rec _lp _i = if _i >= _m then (if _na < _nb then -1 else if _na > _nb then 1 else 0) else (let _c = {c0} (Iarray.get _aa _i) (Iarray.get _ab _i) in if _c <> 0 then _c else _lp (_i + 1)) in _lp 0)"
                );
            }
            _ => {}
        }
    }
    if module_prefix.is_none()
        && name == "result"
        && let [a0, a1] = args
    {
        let c0 = emit_cmp_type_fn(a0, param_map);
        let c1 = emit_cmp_type_fn(a1, param_map);
        return format!(
            "(fun _ra _rb -> match (_ra, _rb) with | (Ok _a, Ok _b) -> {c0} _a _b | (Ok _, Error _) -> -1 | (Error _, Ok _) -> 1 | (Error _ea, Error _eb) -> {c1} _ea _eb)"
        );
    }
    let callee = qualified_ppx_fn(module_prefix, "compare", name);
    if args.is_empty() {
        callee
    } else {
        let rendered_args: Vec<String> = args
            .iter()
            .map(|a| emit_cmp_type_fn(a, param_map))
            .collect();
        format!("({callee} {})", rendered_args.join(" "))
    }
}

/// Emits a `(<poly_var> -> <poly_var> -> int)` comparison expression for a polymorphic variant row.
///
/// # Arguments
/// * `fields` - Row tag and inherited-type entries.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml comparison function expression.
fn emit_cmp_poly_variant_fn(
    fields: &[DerivePolyField],
    param_map: &BTreeMap<String, String>,
) -> String {
    let mut arms = Vec::with_capacity(fields.len().saturating_add(1));
    let mut rank_arms = Vec::with_capacity(fields.len().saturating_add(1));
    for (idx, pf) in fields.iter().enumerate() {
        match pf {
            DerivePolyField::Tag {
                name,
                payload: None,
            } => {
                arms.push(format!("| (`{name}, `{name}) -> 0"));
                rank_arms.push(format!("| `{name} -> {idx}"));
            }
            DerivePolyField::Tag {
                name,
                payload: Some(pty),
            } => {
                let cfn = emit_cmp_type_fn(pty, param_map);
                arms.push(format!("| (`{name} _a, `{name} _b) -> {cfn} _a _b"));
                rank_arms.push(format!("| `{name} _ -> {idx}"));
            }
            DerivePolyField::Inherit {
                args,
                module_prefix,
                name,
            } => {
                let pat_ty = module_prefix
                    .as_deref()
                    .map_or_else(|| name.clone(), |mp| format!("{mp}.{name}"));
                let cfn = emit_cmp_constr_fn(args, module_prefix.as_deref(), name, param_map);
                arms.push(format!(
                    "| ((#{pat_ty} as _ia), (#{pat_ty} as _ib)) -> {cfn} _ia _ib"
                ));
                rank_arms.push(format!("| #{pat_ty} -> {idx}"));
            }
        }
    }
    rank_arms.push(format!(
        "| (_ [@ocaml.warning \"-11\"]) -> {}",
        fields.len()
    ));
    arms.push(format!(
        "| (_ [@ocaml.warning \"-11\"]) -> (let _rk = function {} in let _ra = _rk _pa in let _rb = _rk _pb in if _ra < _rb then -1 else if _ra > _rb then 1 else 0)",
        rank_arms.join(" ")
    ));
    format!("(fun _pa _pb -> match (_pa, _pb) with {})", arms.join(" "))
}

/// Emits the `compare[_<name>]` binding clause (without leading `let`/`and`) for `decl`.
///
/// # Arguments
/// * `decl` - Lowered [`DeriveTypeDecl`].
/// * `repr` - Concrete declaration representation.
///
/// # Returns
/// Binding clause text `<compare_name> ... = fun ... [@@ocaml.warning ...]`.
fn emit_cmp_decl_binding(decl: &DeriveTypeDecl, repr: &ConcreteDeclRepr) -> String {
    let fn_name = ppx_deriving_fn_name("compare", &decl.name);
    let quoted_params: Vec<String> = decl.params.iter().map(|p| format!("'{p}")).collect();
    let self_ty = format_applied_self_type(&quoted_params, &decl.name);
    let header = format_derived_binding_header(
        &fn_name,
        decl,
        &|g| format!("({g} -> {g} -> int)"),
        &|s| format!("{s} -> {s} -> int"),
        &format!("(_lhs : {self_ty}) (_rhs : {self_ty}) : int"),
        "_lhs _rhs",
    );
    let body = match repr {
        ConcreteDeclRepr::Variant { is_gadt, ctors } => {
            let mut arms = Vec::with_capacity(ctors.len().saturating_add(1));
            let mut tag_arms = Vec::with_capacity(ctors.len());
            for (idx, ctor) in ctors.iter().enumerate() {
                let pmap = build_ctor_param_map(&decl.params, ctor.gadt_ret.as_ref());
                let (pat_a, vars_a) = format_ctor_destructure_pat(ctor, "_a");
                let (pat_b, vars_b) = format_ctor_destructure_pat(ctor, "_b");
                let tys: Vec<&DeriveType> = match &ctor.args {
                    DeriveCtorArgs::Tuple(ts) => ts.iter().collect(),
                    DeriveCtorArgs::InlineRecord(fs) => fs.iter().map(|f| &f.ty).collect(),
                };
                let steps: Vec<String> = tys
                    .iter()
                    .zip(vars_a.iter())
                    .zip(vars_b.iter())
                    .map(|((ty, va), vb)| format!("{} {va} {vb}", emit_cmp_type_fn(ty, &pmap)))
                    .collect();
                arms.push(format!(
                    "| ({pat_a}, {pat_b}) -> {}",
                    chain_lexicographic_comparisons(&steps)
                ));
                let wild_pat = match &ctor.args {
                    DeriveCtorArgs::Tuple(ts) if ts.is_empty() => ctor.name.clone(),
                    DeriveCtorArgs::Tuple(_) | DeriveCtorArgs::InlineRecord(_) => {
                        format!("{} _", ctor.name)
                    }
                };
                tag_arms.push(format!("| {wild_pat} -> {idx}"));
            }
            if ctors.len() != 1 {
                let tag_fn = if *is_gadt && !decl.params.is_empty() {
                    let gnames: Vec<String> = (0..decl.params.len())
                        .map(|idx| format!("olang_t{idx}"))
                        .collect();
                    let g_self = format_applied_self_type(&gnames, &decl.name);
                    format!(
                        "let _tag (type {}) (_w : {g_self}) : int = match _w with {}",
                        gnames.join(" "),
                        tag_arms.join(" ")
                    )
                } else {
                    format!("let _tag = function {}", tag_arms.join(" "))
                };
                arms.push(format!(
                    "| (_ [@ocaml.warning \"-11\"]) -> ({tag_fn} in let _ta = _tag _lhs in let _tb = _tag _rhs in if _ta < _tb then -1 else if _ta > _tb then 1 else 0)"
                ));
            }
            format!("match (_lhs, _rhs) with {}", arms.join(" "))
        }
        ConcreteDeclRepr::Record(fields) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            let mut pats_a = Vec::with_capacity(fields.len());
            let mut pats_b = Vec::with_capacity(fields.len());
            let mut steps = Vec::with_capacity(fields.len());
            for (idx, rf) in fields.iter().enumerate() {
                let va = format!("_a{idx}");
                let vb = format!("_b{idx}");
                pats_a.push(format!("{} = {va}", rf.name));
                pats_b.push(format!("{} = {vb}", rf.name));
                steps.push(format!("{} {va} {vb}", emit_cmp_type_fn(&rf.ty, &pmap)));
            }
            format!(
                "let {{ {} }} = _lhs in let {{ {} }} = _rhs in {}",
                pats_a.join("; "),
                pats_b.join("; "),
                chain_lexicographic_comparisons(&steps)
            )
        }
        ConcreteDeclRepr::Alias(ty) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            format!("{} _lhs _rhs", emit_cmp_type_fn(ty, &pmap))
        }
    };
    format!("{header}{body} [@@ocaml.warning \"-4-8-11-26-27-32-39\"]")
}

/// Formats a 30-bit structural hash-folding expression mixing `seed_expr` and `part_exprs`.
///
/// # Arguments
/// * `seed_expr` - Initial integer hash seed expression.
/// * `part_exprs` - Ordered integer sub-hash expressions.
///
/// # Returns
/// Non-negative 30-bit OCaml integer expression.
fn fold_hash_parts(seed_expr: &str, part_exprs: &[String]) -> String {
    let mut out = format!("let _h = {seed_expr} in ");
    for part in part_exprs {
        let _ = write!(out, "let _h = ((_h * 31) + ({part})) land 0x3fffffff in ");
    }
    out.push_str("(_h land 0x3fffffff)");
    format!("({out})")
}

/// Emits a first-class `(<ty> -> int)` structural hash function expression for `ty`.
///
/// # Arguments
/// * `ty` - Target [`DeriveType`].
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml hash function expression.
fn emit_hash_type_fn(ty: &DeriveType, param_map: &BTreeMap<String, String>) -> String {
    match ty {
        DeriveType::Var(v) => param_map
            .get(v)
            .cloned()
            .unwrap_or_else(|| String::from("Hashtbl.hash")),
        DeriveType::Tuple(slots) => {
            let (pat, vars) = format_tuple_destructure_pat(slots, "_t");
            let parts: Vec<String> = slots
                .iter()
                .zip(vars.iter())
                .map(|((_, sub_ty), var)| format!("{} {var}", emit_hash_type_fn(sub_ty, param_map)))
                .collect();
            format!("(fun {pat} -> {})", fold_hash_parts("17", &parts))
        }
        DeriveType::Constr {
            args,
            module_prefix,
            name,
        } => emit_hash_constr_fn(args, module_prefix.as_deref(), name, param_map),
        DeriveType::PolyVariant { openness, fields } => {
            emit_hash_poly_variant_fn(*openness, fields, param_map)
        }
        DeriveType::Opaque => String::from("Hashtbl.hash"),
    }
}

/// Emits a `(<constr_ty> -> int)` structural hash expression for a nominal or built-in type constructor.
///
/// # Arguments
/// * `args` - Applied type arguments.
/// * `module_prefix` - Optional qualifying module path.
/// * `name` - Type constructor identifier.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml hash function expression.
fn emit_hash_constr_fn(
    args: &[DeriveType],
    module_prefix: Option<&str>,
    name: &str,
    param_map: &BTreeMap<String, String>,
) -> String {
    if module_prefix.is_none() && args.is_empty() {
        match name {
            "int" | "int32" | "int64" | "nativeint" | "float" | "bool" | "char" | "string"
            | "bytes" | "unit" => {
                return format!("(fun (_x : {name}) -> Hashtbl.hash _x)");
            }
            _ => {}
        }
    }
    if module_prefix.is_none()
        && let [a0] = args
    {
        let h0 = emit_hash_type_fn(a0, param_map);
        match name {
            "option" => {
                return format!(
                    "(fun _opt -> match _opt with | None -> 0 | Some _v -> ((31 + ({h0} _v)) land 0x3fffffff))"
                );
            }
            "list" => {
                return format!(
                    "(fun _xs -> let rec _lp _acc = function | [] -> _acc | _h :: _tl -> _lp (((_acc * 31) + ({h0} _h)) land 0x3fffffff) _tl in _lp 17 _xs)"
                );
            }
            "array" => {
                return format!(
                    "(fun _arr -> let _r = ref 17 in for _i = 0 to Array.length _arr - 1 do _r := ((!_r * 31) + ({h0} (Array.get _arr _i))) land 0x3fffffff done; !_r)"
                );
            }
            "iarray" => {
                return format!(
                    "(fun _arr -> let _r = ref 17 in for _i = 0 to Iarray.length _arr - 1 do _r := ((!_r * 31) + ({h0} (Iarray.get _arr _i))) land 0x3fffffff done; !_r)"
                );
            }
            _ => {}
        }
    }
    if module_prefix.is_none()
        && name == "result"
        && let [a0, a1] = args
    {
        let h0 = emit_hash_type_fn(a0, param_map);
        let h1 = emit_hash_type_fn(a1, param_map);
        return format!(
            "(fun _res -> match _res with | Ok _v -> ((31 + ({h0} _v)) land 0x3fffffff) | Error _e -> ((63 + ({h1} _e)) land 0x3fffffff))"
        );
    }
    let callee = qualified_ppx_fn(module_prefix, "hash", name);
    if args.is_empty() {
        callee
    } else {
        let rendered_args: Vec<String> = args
            .iter()
            .map(|a| emit_hash_type_fn(a, param_map))
            .collect();
        format!("({callee} {})", rendered_args.join(" "))
    }
}

/// Emits a `(<poly_var> -> int)` hash expression for a polymorphic variant row.
///
/// # Arguments
/// * `openness` - [`PolyRowOpenness`].
/// * `fields` - Row tag and inherited-type entries.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml hash function expression.
fn emit_hash_poly_variant_fn(
    openness: PolyRowOpenness,
    fields: &[DerivePolyField],
    param_map: &BTreeMap<String, String>,
) -> String {
    let mut arms = Vec::with_capacity(fields.len().saturating_add(1));
    for pf in fields {
        match pf {
            DerivePolyField::Tag {
                name,
                payload: None,
            } => {
                arms.push(format!("| `{name} -> Hashtbl.hash \"{name}\""));
            }
            DerivePolyField::Tag {
                name,
                payload: Some(pty),
            } => {
                let hfn = emit_hash_type_fn(pty, param_map);
                arms.push(format!(
                    "| `{name} _pv -> (((Hashtbl.hash \"{name}\") * 31 + ({hfn} _pv)) land 0x3fffffff)"
                ));
            }
            DerivePolyField::Inherit {
                args,
                module_prefix,
                name,
            } => {
                let pat_ty = module_prefix
                    .as_deref()
                    .map_or_else(|| name.clone(), |mp| format!("{mp}.{name}"));
                let hfn = emit_hash_constr_fn(args, module_prefix.as_deref(), name, param_map);
                arms.push(format!("| (#{pat_ty} as _inh) -> {hfn} _inh"));
            }
        }
    }
    if openness == PolyRowOpenness::OpenRow || arms.is_empty() {
        arms.push(String::from(
            "| (_ [@ocaml.warning \"-11\"] as _ov) -> Hashtbl.hash _ov",
        ));
    }
    format!("(fun _pv_val -> match _pv_val with {})", arms.join(" "))
}

/// Emits the `hash[_<name>]` binding clause (without leading `let`/`and`) for `decl`.
///
/// # Arguments
/// * `decl` - Lowered [`DeriveTypeDecl`].
/// * `repr` - Concrete declaration representation.
///
/// # Returns
/// Binding clause text `<hash_name> ... = fun ... [@@ocaml.warning ...]`.
fn emit_hash_decl_binding(decl: &DeriveTypeDecl, repr: &ConcreteDeclRepr) -> String {
    let fn_name = ppx_deriving_fn_name("hash", &decl.name);
    let quoted_params: Vec<String> = decl.params.iter().map(|p| format!("'{p}")).collect();
    let self_ty = format_applied_self_type(&quoted_params, &decl.name);
    let header = format_derived_binding_header(
        &fn_name,
        decl,
        &|g| format!("({g} -> int)"),
        &|s| format!("{s} -> int"),
        &format!("(_v : {self_ty}) : int"),
        "_v",
    );
    let body = match repr {
        ConcreteDeclRepr::Variant { ctors, .. } => {
            let mut arms = Vec::with_capacity(ctors.len());
            for (idx, ctor) in ctors.iter().enumerate() {
                let pmap = build_ctor_param_map(&decl.params, ctor.gadt_ret.as_ref());
                let (pat, vars) = format_ctor_destructure_pat(ctor, "_x");
                let tys: Vec<&DeriveType> = match &ctor.args {
                    DeriveCtorArgs::Tuple(ts) => ts.iter().collect(),
                    DeriveCtorArgs::InlineRecord(fs) => fs.iter().map(|f| &f.ty).collect(),
                };
                let parts: Vec<String> = tys
                    .iter()
                    .zip(vars.iter())
                    .map(|(ty, var)| format!("{} {var}", emit_hash_type_fn(ty, &pmap)))
                    .collect();
                let seed = format!("(17 * 31 + {idx})");
                arms.push(format!("| {pat} -> {}", fold_hash_parts(&seed, &parts)));
            }
            format!("match _v with {}", arms.join(" "))
        }
        ConcreteDeclRepr::Record(fields) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            let mut f_pats = Vec::with_capacity(fields.len());
            let mut parts = Vec::with_capacity(fields.len());
            for (idx, rf) in fields.iter().enumerate() {
                let v = format!("_f{idx}");
                f_pats.push(format!("{} = {v}", rf.name));
                parts.push(format!("{} {v}", emit_hash_type_fn(&rf.ty, &pmap)));
            }
            format!(
                "let {{ {} }} = _v in {}",
                f_pats.join("; "),
                fold_hash_parts("17", &parts)
            )
        }
        ConcreteDeclRepr::Alias(ty) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            format!("{} _v", emit_hash_type_fn(ty, &pmap))
        }
    };
    format!("{header}{body} [@@ocaml.warning \"-4-8-11-26-27-32-39\"]")
}

/// Emits a first-class `(<ty> -> string)` pure-`Stdlib` S-expression formatter for `ty`.
///
/// # Arguments
/// * `ty` - Target [`DeriveType`].
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml S-expression formatter function expression.
fn emit_sexp_type_fn(ty: &DeriveType, param_map: &BTreeMap<String, String>) -> String {
    match ty {
        DeriveType::Var(v) => param_map
            .get(v)
            .cloned()
            .unwrap_or_else(|| String::from("(fun _ -> \"<poly>\")")),
        DeriveType::Tuple(slots) => {
            let (pat, vars) = format_tuple_destructure_pat(slots, "_t");
            let parts: Vec<String> = slots
                .iter()
                .zip(vars.iter())
                .map(|((lbl, sub_ty), var)| {
                    let sfn = emit_sexp_type_fn(sub_ty, param_map);
                    lbl.as_ref().map_or_else(
                        || format!("({sfn} {var})"),
                        |l| format!("(\"({l} \" ^ ({sfn} {var}) ^ \")\")"),
                    )
                })
                .collect();
            format!(
                "(fun {pat} -> \"(\" ^ ({}) ^ \")\")",
                parts.join(" ^ \" \" ^ ")
            )
        }
        DeriveType::Constr {
            args,
            module_prefix,
            name,
        } => emit_sexp_constr_fn(args, module_prefix.as_deref(), name, param_map),
        DeriveType::PolyVariant { openness, fields } => {
            emit_sexp_poly_variant_fn(*openness, fields, param_map)
        }
        DeriveType::Opaque => String::from("(fun _ -> \"<opaque>\")"),
    }
}

/// Emits a `(<constr_ty> -> string)` S-expression formatter for a nominal or built-in type constructor.
///
/// # Arguments
/// * `args` - Applied type arguments.
/// * `module_prefix` - Optional qualifying module path.
/// * `name` - Type constructor identifier.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml S-expression formatter function expression.
fn emit_sexp_constr_fn(
    args: &[DeriveType],
    module_prefix: Option<&str>,
    name: &str,
    param_map: &BTreeMap<String, String>,
) -> String {
    if module_prefix.is_none() && args.is_empty() {
        match name {
            "int" => return String::from("string_of_int"),
            "int32" => return String::from("Int32.to_string"),
            "int64" => return String::from("Int64.to_string"),
            "nativeint" => return String::from("Nativeint.to_string"),
            "float" => return String::from("Float.to_string"),
            "bool" => {
                return String::from("(fun (_x : bool) -> if _x then \"true\" else \"false\")");
            }
            "char" => {
                return String::from("(fun (_x : char) -> \"\\\"\" ^ Char.escaped _x ^ \"\\\"\")");
            }
            "string" => {
                return String::from(
                    "(fun (_x : string) -> \"\\\"\" ^ String.escaped _x ^ \"\\\"\")",
                );
            }
            "bytes" => {
                return String::from(
                    "(fun (_x : bytes) -> \"\\\"\" ^ String.escaped (Bytes.to_string _x) ^ \"\\\"\")",
                );
            }
            "unit" => return String::from("(fun () -> \"()\")"),
            _ => {}
        }
    }
    if module_prefix.is_none()
        && let [a0] = args
    {
        let s0 = emit_sexp_type_fn(a0, param_map);
        match name {
            "option" => {
                return format!(
                    "(fun _opt -> match _opt with | None -> \"()\" | Some _v -> \"(\" ^ ({s0} _v) ^ \")\")"
                );
            }
            "list" => {
                return format!(
                    "(fun _xs -> \"(\" ^ String.concat \" \" (List.map {s0} _xs) ^ \")\")"
                );
            }
            "array" => {
                return format!(
                    "(fun _arr -> let _b = Buffer.create 16 in Buffer.add_char _b '('; for _i = 0 to Array.length _arr - 1 do if _i > 0 then Buffer.add_char _b ' '; Buffer.add_string _b ({s0} (Array.get _arr _i)) done; Buffer.add_char _b ')'; Buffer.contents _b)"
                );
            }
            "iarray" => {
                return format!(
                    "(fun _arr -> let _b = Buffer.create 16 in Buffer.add_char _b '('; for _i = 0 to Iarray.length _arr - 1 do if _i > 0 then Buffer.add_char _b ' '; Buffer.add_string _b ({s0} (Iarray.get _arr _i)) done; Buffer.add_char _b ')'; Buffer.contents _b)"
                );
            }
            _ => {}
        }
    }
    if module_prefix.is_none()
        && name == "result"
        && let [a0, a1] = args
    {
        let s0 = emit_sexp_type_fn(a0, param_map);
        let s1 = emit_sexp_type_fn(a1, param_map);
        return format!(
            "(fun _res -> match _res with | Ok _v -> \"(Ok \" ^ ({s0} _v) ^ \")\" | Error _e -> \"(Error \" ^ ({s1} _e) ^ \")\")"
        );
    }
    let callee = qualified_conv_fn(module_prefix, "sexp_of", name);
    if args.is_empty() {
        callee
    } else {
        let rendered_args: Vec<String> = args
            .iter()
            .map(|a| emit_sexp_type_fn(a, param_map))
            .collect();
        format!("({callee} {})", rendered_args.join(" "))
    }
}

/// Emits a `(<poly_var> -> string)` S-expression formatter for a polymorphic variant row.
///
/// # Arguments
/// * `openness` - [`PolyRowOpenness`].
/// * `fields` - Row tag and inherited-type entries.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml S-expression formatter function expression.
fn emit_sexp_poly_variant_fn(
    openness: PolyRowOpenness,
    fields: &[DerivePolyField],
    param_map: &BTreeMap<String, String>,
) -> String {
    let mut arms = Vec::with_capacity(fields.len().saturating_add(1));
    for pf in fields {
        match pf {
            DerivePolyField::Tag {
                name,
                payload: None,
            } => {
                arms.push(format!("| `{name} -> \"{name}\""));
            }
            DerivePolyField::Tag {
                name,
                payload: Some(pty),
            } => {
                let sfn = emit_sexp_type_fn(pty, param_map);
                arms.push(format!(
                    "| `{name} _pv -> \"({name} \" ^ ({sfn} _pv) ^ \")\""
                ));
            }
            DerivePolyField::Inherit {
                args,
                module_prefix,
                name,
            } => {
                let pat_ty = module_prefix
                    .as_deref()
                    .map_or_else(|| name.clone(), |mp| format!("{mp}.{name}"));
                let sfn = emit_sexp_constr_fn(args, module_prefix.as_deref(), name, param_map);
                arms.push(format!("| (#{pat_ty} as _inh) -> {sfn} _inh"));
            }
        }
    }
    if openness == PolyRowOpenness::OpenRow || arms.is_empty() {
        arms.push(String::from(
            "| (_ [@ocaml.warning \"-11\"]) -> \"<poly_var>\"",
        ));
    }
    format!("(fun _pv_val -> match _pv_val with {})", arms.join(" "))
}

/// Emits the `sexp_of_<name>` binding clause (without leading `let`/`and`) for `decl`.
///
/// # Arguments
/// * `decl` - Lowered [`DeriveTypeDecl`].
/// * `repr` - Concrete declaration representation.
///
/// # Returns
/// Binding clause text `sexp_of_<name> ... = fun ... [@@ocaml.warning ...]`.
fn emit_sexp_decl_binding(decl: &DeriveTypeDecl, repr: &ConcreteDeclRepr) -> String {
    let fn_name = format!("sexp_of_{}", decl.name);
    let quoted_params: Vec<String> = decl.params.iter().map(|p| format!("'{p}")).collect();
    let self_ty = format_applied_self_type(&quoted_params, &decl.name);
    let header = format_derived_binding_header(
        &fn_name,
        decl,
        &|g| format!("({g} -> string)"),
        &|s| format!("{s} -> string"),
        &format!("(_v : {self_ty}) : string"),
        "_v",
    );
    let body = match repr {
        ConcreteDeclRepr::Variant { ctors, .. } => {
            let mut arms = Vec::with_capacity(ctors.len());
            for ctor in ctors {
                let pmap = build_ctor_param_map(&decl.params, ctor.gadt_ret.as_ref());
                let (pat, vars) = format_ctor_destructure_pat(ctor, "_x");
                let rhs = match &ctor.args {
                    DeriveCtorArgs::Tuple(tys) => {
                        if tys.is_empty() {
                            format!("\"{}\"", ctor.name)
                        } else {
                            let parts: Vec<String> = tys
                                .iter()
                                .zip(vars.iter())
                                .map(|(ty, var)| {
                                    format!("({} {var})", emit_sexp_type_fn(ty, &pmap))
                                })
                                .collect();
                            format!(
                                "\"({} \" ^ ({}) ^ \")\"",
                                ctor.name,
                                parts.join(" ^ \" \" ^ ")
                            )
                        }
                    }
                    DeriveCtorArgs::InlineRecord(fields) => {
                        let parts: Vec<String> = fields
                            .iter()
                            .zip(vars.iter())
                            .map(|(rf, var)| {
                                format!(
                                    "(\"({} \" ^ ({} {var}) ^ \")\")",
                                    rf.name,
                                    emit_sexp_type_fn(&rf.ty, &pmap)
                                )
                            })
                            .collect();
                        format!("\"({} \" ^ ({}) ^ \")\"", ctor.name, parts.join(" ^ "))
                    }
                };
                arms.push(format!("| {pat} -> {rhs}"));
            }
            format!("match _v with {}", arms.join(" "))
        }
        ConcreteDeclRepr::Record(fields) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            let mut f_pats = Vec::with_capacity(fields.len());
            let mut parts = Vec::with_capacity(fields.len());
            for (idx, rf) in fields.iter().enumerate() {
                let v = format!("_f{idx}");
                f_pats.push(format!("{} = {v}", rf.name));
                parts.push(format!(
                    "(\"({} \" ^ ({} {v}) ^ \")\")",
                    rf.name,
                    emit_sexp_type_fn(&rf.ty, &pmap)
                ));
            }
            format!(
                "let {{ {} }} = _v in \"(\" ^ ({}) ^ \")\"",
                f_pats.join("; "),
                parts.join(" ^ ")
            )
        }
        ConcreteDeclRepr::Alias(ty) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            format!("{} _v", emit_sexp_type_fn(ty, &pmap))
        }
    };
    format!("{header}{body} [@@ocaml.warning \"-4-8-11-26-27-32-39\"]")
}

/// Pure-`Stdlib` RFC 8259 JSON string/float helper bindings scoped inside `yojson_of_<name>`.
const YOJSON_LITE_HELPERS: &str = "let _json_esc (_s : string) : string = \
let _b = Buffer.create (String.length _s + 2) in \
Buffer.add_char _b '\"'; \
for _i = 0 to String.length _s - 1 do \
let _c = String.get _s _i in \
match _c with \
| '\"' -> Buffer.add_string _b \"\\\\\\\"\" \
| '\\\\' -> Buffer.add_string _b \"\\\\\\\\\" \
| '\\n' -> Buffer.add_string _b \"\\\\n\" \
| '\\r' -> Buffer.add_string _b \"\\\\r\" \
| '\\t' -> Buffer.add_string _b \"\\\\t\" \
| '\\b' -> Buffer.add_string _b \"\\\\b\" \
| _ -> (let _k = Char.code _c in if _k < 32 then Buffer.add_string _b (Printf.sprintf \"\\\\u%04x\" _k) else Buffer.add_char _b _c) \
done; \
Buffer.add_char _b '\"'; \
Buffer.contents _b in \
let _json_flt (_f : float) : string = \
if _f <> _f || _f = Float.infinity || _f = Float.neg_infinity then \"null\" \
else (let _s = Float.to_string _f in let _n = String.length _s in if _n > 0 && String.get _s (_n - 1) = '.' then _s ^ \"0\" else _s) in ";

/// Emits a first-class `(<ty> -> string)` pure-`Stdlib` RFC 8259 JSON formatter for `ty`.
///
/// Assumes `_json_esc` and `_json_flt` from [`YOJSON_LITE_HELPERS`] are in scope.
///
/// # Arguments
/// * `ty` - Target [`DeriveType`].
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml JSON formatter function expression.
fn emit_json_type_fn(ty: &DeriveType, param_map: &BTreeMap<String, String>) -> String {
    match ty {
        DeriveType::Var(v) => param_map
            .get(v)
            .cloned()
            .unwrap_or_else(|| String::from("(fun _ -> \"\\\"<poly>\\\"\")")),
        DeriveType::Tuple(slots) => {
            let (pat, vars) = format_tuple_destructure_pat(slots, "_t");
            let labeled_keys: Option<Vec<&str>> = slots.iter().map(|(l, _)| l.as_deref()).collect();
            labeled_keys.map_or_else(
                || {
                    let parts: Vec<String> = slots
                        .iter()
                        .zip(vars.iter())
                        .map(|((_, sub_ty), var)| {
                            format!("({} {var})", emit_json_type_fn(sub_ty, param_map))
                        })
                        .collect();
                    format!(
                        "(fun {pat} -> \"[\" ^ ({}) ^ \"]\")",
                        parts.join(" ^ \",\" ^ ")
                    )
                },
                |keys| {
                    let parts: Vec<String> = keys
                        .iter()
                        .zip(slots.iter())
                        .zip(vars.iter())
                        .map(|((key, (_, sub_ty)), var)| {
                            let jfn = emit_json_type_fn(sub_ty, param_map);
                            format!("(_json_esc \"{key}\" ^ \":\" ^ ({jfn} {var}))")
                        })
                        .collect();
                    format!(
                        "(fun {pat} -> \"{{\" ^ ({}) ^ \"}}\")",
                        parts.join(" ^ \",\" ^ ")
                    )
                },
            )
        }
        DeriveType::Constr {
            args,
            module_prefix,
            name,
        } => emit_json_constr_fn(args, module_prefix.as_deref(), name, param_map),
        DeriveType::PolyVariant { openness, fields } => {
            emit_json_poly_variant_fn(*openness, fields, param_map)
        }
        DeriveType::Opaque => String::from("(fun _ -> \"\\\"<opaque>\\\"\")"),
    }
}

/// Emits a `(<constr_ty> -> string)` JSON formatter for a nominal or built-in type constructor.
///
/// # Arguments
/// * `args` - Applied type arguments.
/// * `module_prefix` - Optional qualifying module path.
/// * `name` - Type constructor identifier.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml JSON formatter function expression.
fn emit_json_constr_fn(
    args: &[DeriveType],
    module_prefix: Option<&str>,
    name: &str,
    param_map: &BTreeMap<String, String>,
) -> String {
    if module_prefix.is_none() && args.is_empty() {
        match name {
            "int" => return String::from("string_of_int"),
            "int32" => return String::from("Int32.to_string"),
            "int64" => return String::from("Int64.to_string"),
            "nativeint" => return String::from("Nativeint.to_string"),
            "float" => return String::from("_json_flt"),
            "bool" => {
                return String::from("(fun (_x : bool) -> if _x then \"true\" else \"false\")");
            }
            "char" => return String::from("(fun (_x : char) -> _json_esc (String.make 1 _x))"),
            "string" => return String::from("_json_esc"),
            "bytes" => return String::from("(fun (_x : bytes) -> _json_esc (Bytes.to_string _x))"),
            "unit" => return String::from("(fun () -> \"null\")"),
            _ => {}
        }
    }
    if module_prefix.is_none()
        && let [a0] = args
    {
        let j0 = emit_json_type_fn(a0, param_map);
        match name {
            "option" => {
                return format!(
                    "(fun _opt -> match _opt with | None -> \"null\" | Some _v -> {j0} _v)"
                );
            }
            "list" => {
                return format!(
                    "(fun _xs -> \"[\" ^ String.concat \",\" (List.map {j0} _xs) ^ \"]\")"
                );
            }
            "array" => {
                return format!(
                    "(fun _arr -> let _b = Buffer.create 16 in Buffer.add_char _b '['; for _i = 0 to Array.length _arr - 1 do if _i > 0 then Buffer.add_char _b ','; Buffer.add_string _b ({j0} (Array.get _arr _i)) done; Buffer.add_char _b ']'; Buffer.contents _b)"
                );
            }
            "iarray" => {
                return format!(
                    "(fun _arr -> let _b = Buffer.create 16 in Buffer.add_char _b '['; for _i = 0 to Iarray.length _arr - 1 do if _i > 0 then Buffer.add_char _b ','; Buffer.add_string _b ({j0} (Iarray.get _arr _i)) done; Buffer.add_char _b ']'; Buffer.contents _b)"
                );
            }
            _ => {}
        }
    }
    if module_prefix.is_none()
        && name == "result"
        && let [a0, a1] = args
    {
        let j0 = emit_json_type_fn(a0, param_map);
        let j1 = emit_json_type_fn(a1, param_map);
        return format!(
            "(fun _res -> match _res with | Ok _v -> \"[\\\"Ok\\\",\" ^ ({j0} _v) ^ \"]\" | Error _e -> \"[\\\"Error\\\",\" ^ ({j1} _e) ^ \"]\")"
        );
    }
    let callee = qualified_conv_fn(module_prefix, "yojson_of", name);
    if args.is_empty() {
        callee
    } else {
        let rendered_args: Vec<String> = args
            .iter()
            .map(|a| emit_json_type_fn(a, param_map))
            .collect();
        format!("({callee} {})", rendered_args.join(" "))
    }
}

/// Emits a `(<poly_var> -> string)` JSON formatter for a polymorphic variant row.
///
/// # Arguments
/// * `openness` - [`PolyRowOpenness`].
/// * `fields` - Row tag and inherited-type entries.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml JSON formatter function expression.
fn emit_json_poly_variant_fn(
    openness: PolyRowOpenness,
    fields: &[DerivePolyField],
    param_map: &BTreeMap<String, String>,
) -> String {
    let mut arms = Vec::with_capacity(fields.len().saturating_add(1));
    for pf in fields {
        match pf {
            DerivePolyField::Tag {
                name,
                payload: None,
            } => {
                arms.push(format!("| `{name} -> \"[\\\"{name}\\\"]\""));
            }
            DerivePolyField::Tag {
                name,
                payload: Some(pty),
            } => {
                let jfn = emit_json_type_fn(pty, param_map);
                arms.push(format!(
                    "| `{name} _pv -> \"[\\\"{name}\\\",\" ^ ({jfn} _pv) ^ \"]\""
                ));
            }
            DerivePolyField::Inherit {
                args,
                module_prefix,
                name,
            } => {
                let pat_ty = module_prefix
                    .as_deref()
                    .map_or_else(|| name.clone(), |mp| format!("{mp}.{name}"));
                let jfn = emit_json_constr_fn(args, module_prefix.as_deref(), name, param_map);
                arms.push(format!("| (#{pat_ty} as _inh) -> {jfn} _inh"));
            }
        }
    }
    if openness == PolyRowOpenness::OpenRow || arms.is_empty() {
        arms.push(String::from(
            "| (_ [@ocaml.warning \"-11\"]) -> \"\\\"<poly_var>\\\"\"",
        ));
    }
    format!("(fun _pv_val -> match _pv_val with {})", arms.join(" "))
}

/// Emits the `yojson_of_<name>` binding clause (without leading `let`/`and`) for `decl`.
///
/// # Arguments
/// * `decl` - Lowered [`DeriveTypeDecl`].
/// * `repr` - Concrete declaration representation.
///
/// # Returns
/// Binding clause text `yojson_of_<name> ... = fun ... [@@ocaml.warning ...]`.
fn emit_json_decl_binding(decl: &DeriveTypeDecl, repr: &ConcreteDeclRepr) -> String {
    let fn_name = format!("yojson_of_{}", decl.name);
    let quoted_params: Vec<String> = decl.params.iter().map(|p| format!("'{p}")).collect();
    let self_ty = format_applied_self_type(&quoted_params, &decl.name);
    let header = format_derived_binding_header(
        &fn_name,
        decl,
        &|g| format!("({g} -> string)"),
        &|s| format!("{s} -> string"),
        &format!("(_v : {self_ty}) : string"),
        "_v",
    );
    let body = match repr {
        ConcreteDeclRepr::Variant { ctors, .. } => {
            let mut arms = Vec::with_capacity(ctors.len());
            for ctor in ctors {
                let pmap = build_ctor_param_map(&decl.params, ctor.gadt_ret.as_ref());
                let (pat, vars) = format_ctor_destructure_pat(ctor, "_x");
                let rhs = match &ctor.args {
                    DeriveCtorArgs::Tuple(tys) => {
                        if tys.is_empty() {
                            format!("\"[\\\"{}\\\"]\"", ctor.name)
                        } else {
                            let parts: Vec<String> = tys
                                .iter()
                                .zip(vars.iter())
                                .map(|(ty, var)| {
                                    format!("({} {var})", emit_json_type_fn(ty, &pmap))
                                })
                                .collect();
                            format!(
                                "\"[\\\"{}\\\",\" ^ ({}) ^ \"]\"",
                                ctor.name,
                                parts.join(" ^ \",\" ^ ")
                            )
                        }
                    }
                    DeriveCtorArgs::InlineRecord(fields) => {
                        let parts: Vec<String> = fields
                            .iter()
                            .zip(vars.iter())
                            .map(|(rf, var)| {
                                format!(
                                    "(_json_esc \"{}\" ^ \":\" ^ ({} {var}))",
                                    rf.name,
                                    emit_json_type_fn(&rf.ty, &pmap)
                                )
                            })
                            .collect();
                        format!(
                            "\"[\\\"{}\\\",{{\" ^ ({}) ^ \"}}]\"",
                            ctor.name,
                            parts.join(" ^ \",\" ^ ")
                        )
                    }
                };
                arms.push(format!("| {pat} -> {rhs}"));
            }
            format!("match _v with {}", arms.join(" "))
        }
        ConcreteDeclRepr::Record(fields) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            let mut f_pats = Vec::with_capacity(fields.len());
            let mut parts = Vec::with_capacity(fields.len());
            for (idx, rf) in fields.iter().enumerate() {
                let v = format!("_f{idx}");
                f_pats.push(format!("{} = {v}", rf.name));
                parts.push(format!(
                    "(_json_esc \"{}\" ^ \":\" ^ ({} {v}))",
                    rf.name,
                    emit_json_type_fn(&rf.ty, &pmap)
                ));
            }
            format!(
                "let {{ {} }} = _v in \"{{\" ^ ({}) ^ \"}}\"",
                f_pats.join("; "),
                parts.join(" ^ \",\" ^ ")
            )
        }
        ConcreteDeclRepr::Alias(ty) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            format!("{} _v", emit_json_type_fn(ty, &pmap))
        }
    };
    format!("{header}({YOJSON_LITE_HELPERS}{body}) [@@ocaml.warning \"-4-8-11-26-27-32-39\"]")
}

/// Emits `.ml` / `struct ... end` derived value definitions for an entire `type ... and ...` group.
///
/// # Arguments
/// * `rec_flag` - [`RecFlag`] (`Recursive` emits `let rec ... and ...`, `NonRecursive` emits `let ...`).
/// * `decls` - Lowered [`DeriveTypeDecl`] slice for the `type` group.
/// * `source_map` - [`SourceMap`] for diagnostics.
///
/// # Returns
/// Generated OCaml structure items string.
///
/// # Errors
/// Returns [`OlangError::Syntax`] if an implementation deriver targets an abstract/open/external type
/// or if `[@@deriving make]` targets a non-record type.
fn emit_struct_items_for_group(
    rec_flag: RecFlag,
    decls: &[DeriveTypeDecl],
    source_map: &SourceMap,
) -> OlangResult<String> {
    let mut rec_clauses = Vec::new();
    let mut post_items = String::new();
    for decl in decls {
        if decl.derivers.is_empty() {
            continue;
        }
        let Some(ref repr) = decl.repr else {
            return Err(syntax_err_at(
                source_map,
                decl.span,
                "concrete variant, record, or type-alias representation for [@@deriving ...]",
                &decl.name,
            ));
        };
        for deriver in &decl.derivers {
            match deriver {
                DeriverKind::Show => {
                    rec_clauses.push(emit_pp_decl_binding(decl, repr));
                    post_items.push_str(&emit_show_decl_binding(decl));
                }
                DeriverKind::Equal => rec_clauses.push(emit_eq_decl_binding(decl, repr)),
                DeriverKind::Compare => rec_clauses.push(emit_cmp_decl_binding(decl, repr)),
                DeriverKind::Hash => rec_clauses.push(emit_hash_decl_binding(decl, repr)),
                DeriverKind::Make => {
                    let ConcreteDeclRepr::Record(ref fields) = *repr else {
                        return Err(syntax_err_at(
                            source_map,
                            decl.span,
                            "record type declaration for [@@deriving make]",
                            &decl.name,
                        ));
                    };
                    post_items.push_str(&emit_make_decl_binding(decl, fields));
                }
                DeriverKind::SexpOfLite => rec_clauses.push(emit_sexp_decl_binding(decl, repr)),
                DeriverKind::YojsonOfLite => rec_clauses.push(emit_json_decl_binding(decl, repr)),
            }
        }
    }
    let mut out = String::new();
    if !rec_clauses.is_empty() {
        match rec_flag {
            RecFlag::Recursive => {
                out.push_str("\nlet rec ");
                out.push_str(&rec_clauses.join("\nand "));
                out.push('\n');
            }
            RecFlag::NonRecursive => {
                for clause in &rec_clauses {
                    out.push_str("\nlet ");
                    out.push_str(clause);
                    out.push('\n');
                }
            }
        }
    }
    out.push_str(&post_items);
    Ok(out)
}

/// Expands a `type [nonrec] t1 = ... and t2 = ...` declaration group in `.ml` or `.mli` mode.
///
/// Follows standard OCaml `[@@deriving ...]` group attachment rules: when only the final declaration
/// in a multi-declaration `type ... and ...` group carries `[@@deriving ...]`, those derivers apply
/// to every declaration in the mutually recursive group.
///
/// # Arguments
/// * `arena` - Parsed [`AstArena`].
/// * `kind` - [`PpxSyntaxKind`] (`Implementation` vs `Interface`).
/// * `group` - Tuple `(rec_flag, decls, item_span)` for the enclosing `type` item.
/// * `source` - Preprocessed UTF-8 source buffer.
/// * `source_map` - [`SourceMap`] for diagnostics.
/// * `edits` - Mutable [`SourceTextEdit`] accumulator.
///
/// # Errors
/// Returns [`OlangError`] on unknown derivers or unsupported type shapes.
fn expand_type_decl_group(
    arena: &AstArena,
    kind: PpxSyntaxKind,
    group: (RecFlag, &[TypeDecl], SourceSpan),
    source: &str,
    source_map: &SourceMap,
    edits: &mut Vec<SourceTextEdit>,
) -> OlangResult<()> {
    let (rec_flag, decls, item_span) = group;
    let mut per_decl_derivers: Vec<Vec<DeriverKind>> = Vec::with_capacity(decls.len());
    for decl in decls {
        per_decl_derivers.push(extract_decl_derivers(arena, decl, source_map, edits)?);
    }
    if !per_decl_derivers.iter().any(|ds| !ds.is_empty()) {
        return Ok(());
    }
    let split_pos = per_decl_derivers.len().saturating_sub(1);
    let shared = per_decl_derivers.last().cloned().unwrap_or_default();
    if split_pos > 0 && per_decl_derivers.iter().take(split_pos).all(Vec::is_empty) {
        for slot in per_decl_derivers.iter_mut().take(split_pos) {
            slot.clone_from(&shared);
        }
    }
    let mut lowered_decls = Vec::with_capacity(decls.len());
    for (decl, ds) in decls.iter().zip(per_decl_derivers) {
        lowered_decls.push(lower_type_decl_for_deriving(
            arena, decl, ds, source, source_map, edits,
        )?);
    }
    let generated = match kind {
        PpxSyntaxKind::Implementation => {
            emit_struct_items_for_group(rec_flag, &lowered_decls, source_map)?
        }
        PpxSyntaxKind::Interface => {
            let mut sig_out = String::new();
            for ldecl in &lowered_decls {
                sig_out.push_str(&emit_sig_items_for_decl(ldecl, source_map)?);
            }
            sig_out
        }
    };
    let insert_at = item_span.end().get();
    edits.push(SourceTextEdit {
        start: insert_at,
        end: insert_at,
        replacement: generated,
    });
    Ok(())
}

/// Nested module-expression or module-type target queued during recursive deriving traversal.
#[derive(Clone, Copy, Debug)]
enum NestedTarget {
    /// Nested [`ModExprId`] (`struct ... end`, functors, constraints).
    ModExpr(ModExprId),
    /// Nested [`ModTypeId`] (`sig ... end`, functor signatures, `with` constraints).
    ModType(ModTypeId),
}

/// Extracts nested module/signature traversal targets from a [`StructItem`].
///
/// # Arguments
/// * `item` - Surface [`StructItem`].
///
/// # Returns
/// Ordered [`NestedTarget`] vector.
fn struct_item_nested_targets(item: &StructItem) -> Vec<NestedTarget> {
    let mut targets = Vec::new();
    if let StructItem::Module(mb) = item {
        for fp in &mb.params {
            if let FunctorParam::Named { sig_ty, .. } = fp {
                targets.push(NestedTarget::ModType(*sig_ty));
            }
        }
        if let Some(st) = mb.sig_ty {
            targets.push(NestedTarget::ModType(st));
        }
        targets.push(NestedTarget::ModExpr(mb.expr));
    } else if let StructItem::RecModule(recs) = item {
        for rmb in recs {
            targets.push(NestedTarget::ModType(rmb.sig_ty));
            targets.push(NestedTarget::ModExpr(rmb.expr));
        }
    } else if let StructItem::ModuleType {
        sig_ty: Some(st), ..
    } = item
    {
        targets.push(NestedTarget::ModType(*st));
    } else if let StructItem::Include(me) = item {
        targets.push(NestedTarget::ModExpr(*me));
    }
    targets
}

/// Extracts nested signature traversal targets from a [`SigItem`].
///
/// # Arguments
/// * `item` - Surface [`SigItem`].
///
/// # Returns
/// Ordered [`NestedTarget`] vector.
fn sig_item_nested_targets(item: &SigItem) -> Vec<NestedTarget> {
    let mut targets = Vec::new();
    if let SigItem::Module { params, sig_ty, .. } = item {
        for fp in params {
            if let FunctorParam::Named { sig_ty: pst, .. } = fp {
                targets.push(NestedTarget::ModType(*pst));
            }
        }
        targets.push(NestedTarget::ModType(*sig_ty));
    } else if let SigItem::RecModule(recs) = item {
        for (_, st) in recs {
            targets.push(NestedTarget::ModType(*st));
        }
    } else if let SigItem::ModuleType {
        sig_ty: Some(st), ..
    } = item
    {
        targets.push(NestedTarget::ModType(*st));
    } else if let SigItem::Include(st) = item {
        targets.push(NestedTarget::ModType(*st));
    }
    targets
}

/// Traverses a worklist of nested [`ModExpr`] and [`ModType`] nodes collecting `[@@deriving ...]` edits.
///
/// # Arguments
/// * `arena` - Parsed [`AstArena`].
/// * `initial` - Starting [`NestedTarget`] slice.
/// * `source` - Preprocessed UTF-8 source buffer.
/// * `source_map` - [`SourceMap`] for diagnostics.
/// * `edits` - Mutable [`SourceTextEdit`] accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena IDs or deriving errors inside nested modules/signatures.
fn collect_nested_targets_edits(
    arena: &AstArena,
    initial: &[NestedTarget],
    source: &str,
    source_map: &SourceMap,
    edits: &mut Vec<SourceTextEdit>,
) -> OlangResult<()> {
    let mut stack: Vec<NestedTarget> = initial.iter().rev().copied().collect();
    while let Some(target) = stack.pop() {
        match target {
            NestedTarget::ModExpr(me_id) => {
                let me_node = arena.get(me_id)?;
                if let ModExpr::Struct(sub_items) = &me_node.kind {
                    collect_struct_items_edits(arena, sub_items, source, source_map, edits)?;
                } else if let ModExpr::Functor { param, body } = &me_node.kind {
                    stack.push(NestedTarget::ModExpr(*body));
                    if let FunctorParam::Named { sig_ty, .. } = param {
                        stack.push(NestedTarget::ModType(*sig_ty));
                    }
                } else if let ModExpr::Constraint { expr, sig_ty } = &me_node.kind {
                    stack.push(NestedTarget::ModExpr(*expr));
                    stack.push(NestedTarget::ModType(*sig_ty));
                } else if let ModExpr::Apply { functor, arg } = &me_node.kind {
                    if let Some(arg_id) = arg {
                        stack.push(NestedTarget::ModExpr(*arg_id));
                    }
                    stack.push(NestedTarget::ModExpr(*functor));
                }
            }
            NestedTarget::ModType(mt_id) => {
                let mt_node = arena.get(mt_id)?;
                if let ModType::Sig(sub_items) = &mt_node.kind {
                    collect_sig_items_edits(arena, sub_items, source, source_map, edits)?;
                } else if let ModType::Functor { param, result } = &mt_node.kind {
                    stack.push(NestedTarget::ModType(*result));
                    if let FunctorParam::Named { sig_ty, .. } = param {
                        stack.push(NestedTarget::ModType(*sig_ty));
                    }
                } else if let ModType::With { base, .. } = &mt_node.kind {
                    stack.push(NestedTarget::ModType(*base));
                } else if let ModType::ModuleTypeOf(me_id) = &mt_node.kind {
                    stack.push(NestedTarget::ModExpr(*me_id));
                }
            }
        }
    }
    Ok(())
}

/// Collects `[@@deriving ...]` source edits across a `.ml` structure-item list.
///
/// # Arguments
/// * `arena` - Parsed [`AstArena`].
/// * `items` - Ordered [`StructItemId`] slice.
/// * `source` - Preprocessed UTF-8 source buffer.
/// * `source_map` - [`SourceMap`] for diagnostics.
/// * `edits` - Mutable [`SourceTextEdit`] accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena IDs or invalid `[@@deriving ...]` declarations.
fn collect_struct_items_edits(
    arena: &AstArena,
    items: &[StructItemId],
    source: &str,
    source_map: &SourceMap,
    edits: &mut Vec<SourceTextEdit>,
) -> OlangResult<()> {
    let mut nested = Vec::new();
    for &item_id in items {
        let node = arena.get(item_id)?;
        if let StructItem::Type { rec_flag, decls } = &node.kind {
            expand_type_decl_group(
                arena,
                PpxSyntaxKind::Implementation,
                (*rec_flag, decls, node.span),
                source,
                source_map,
                edits,
            )?;
        } else {
            nested.extend(struct_item_nested_targets(&node.kind));
        }
    }
    collect_nested_targets_edits(arena, &nested, source, source_map, edits)
}

/// Collects `[@@deriving ...]` source edits across a `.mli` signature-item list.
///
/// # Arguments
/// * `arena` - Parsed [`AstArena`].
/// * `items` - Ordered [`SigItemId`] slice.
/// * `source` - Preprocessed UTF-8 source buffer.
/// * `source_map` - [`SourceMap`] for diagnostics.
/// * `edits` - Mutable [`SourceTextEdit`] accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena IDs or invalid `[@@deriving ...]` declarations.
fn collect_sig_items_edits(
    arena: &AstArena,
    items: &[SigItemId],
    source: &str,
    source_map: &SourceMap,
    edits: &mut Vec<SourceTextEdit>,
) -> OlangResult<()> {
    let mut nested = Vec::new();
    for &item_id in items {
        let node = arena.get(item_id)?;
        if let SigItem::Type { rec_flag, decls } = &node.kind {
            expand_type_decl_group(
                arena,
                PpxSyntaxKind::Interface,
                (*rec_flag, decls, node.span),
                source,
                source_map,
                edits,
            )?;
        } else {
            nested.extend(sig_item_nested_targets(&node.kind));
        }
    }
    collect_nested_targets_edits(arena, &nested, source, source_map, edits)
}

/// Collects all `[@@deriving ...]` [`SourceTextEdit`] entries for a parsed `.ml` [`ImplementationUnit`].
///
/// # Arguments
/// * `unit` - Parsed [`ImplementationUnit`].
/// * `source` - Preprocessed UTF-8 source buffer corresponding to `unit`.
/// * `source_map` - [`SourceMap`] for diagnostics.
///
/// # Returns
/// Ordered [`SourceTextEdit`] vector.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles or invalid `[@@deriving ...]` attributes.
pub fn collect_impl_deriving_edits(
    unit: &ImplementationUnit,
    source: &str,
    source_map: &SourceMap,
) -> OlangResult<Vec<SourceTextEdit>> {
    let mut edits = Vec::new();
    collect_struct_items_edits(&unit.arena, &unit.items, source, source_map, &mut edits)?;
    Ok(edits)
}

/// Collects all `[@@deriving ...]` [`SourceTextEdit`] entries for a parsed `.mli` [`InterfaceUnit`].
///
/// # Arguments
/// * `unit` - Parsed [`InterfaceUnit`].
/// * `source` - Preprocessed UTF-8 source buffer corresponding to `unit`.
/// * `source_map` - [`SourceMap`] for diagnostics.
///
/// # Returns
/// Ordered [`SourceTextEdit`] vector.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles or invalid `[@@deriving ...]` attributes.
pub fn collect_intf_deriving_edits(
    unit: &InterfaceUnit,
    source: &str,
    source_map: &SourceMap,
) -> OlangResult<Vec<SourceTextEdit>> {
    let mut edits = Vec::new();
    collect_sig_items_edits(&unit.arena, &unit.items, source, source_map, &mut edits)?;
    Ok(edits)
}

/// Validates that expanded OCaml source parses cleanly as an implementation or interface unit.
///
/// # Arguments
/// * `file` - Logical source path for diagnostics.
/// * `kind` - [`PpxSyntaxKind`].
/// * `expanded` - Expanded UTF-8 OCaml source text.
///
/// # Errors
/// Returns [`OlangError`] if `expanded` contains invalid OCaml syntax (e.g. from a bad `--cookie` expression).
fn validate_expanded_syntax(file: &Path, kind: PpxSyntaxKind, expanded: &str) -> OlangResult<()> {
    match kind {
        PpxSyntaxKind::Implementation => parse_implementation(file, expanded).map(|_| ()),
        PpxSyntaxKind::Interface => parse_interface(file, expanded).map(|_| ()),
    }
}

/// Parses `source` and expands all built-in `[@@deriving ...]` / `[@@ocaml.deriving ...]` attributes
/// plus `--cookie <key=expr>` bindings in-process with zero external subprocesses.
///
/// Returns `Ok(source.to_owned())` in `O(1)` without parsing when `source` does not mention `"deriving"`
/// and `cookies` is empty.
///
/// # Arguments
/// * `file` - Logical `.ml` or `.mli` source path.
/// * `kind` - [`PpxSyntaxKind`] (`Implementation` or `Interface`).
/// * `source` - Input UTF-8 OCaml source text.
/// * `cookies` - Ordered `(key, expr)` `--cookie` bindings.
///
/// # Returns
/// Expanded UTF-8 OCaml source text with `[@@deriving ...]` and `[@default ...]` stripped and derived items spliced.
///
/// # Errors
/// Returns [`OlangError`] on lexical/syntax errors, unknown derivers, `[@@deriving make]` on non-records,
/// or malformed `--cookie` expressions.
pub fn expand_builtin_deriving(
    file: &Path,
    kind: PpxSyntaxKind,
    source: &str,
    cookies: &[(String, String)],
) -> OlangResult<String> {
    if !source.contains("deriving") && cookies.is_empty() {
        return Ok(source.to_owned());
    }
    let prep = preprocess_source(file, source, &PreprocessConfig::default(), None)?;
    let edits = match kind {
        PpxSyntaxKind::Implementation => {
            let (unit, sm) = parse_implementation_with_source_map(file, &prep.text)?;
            collect_impl_deriving_edits(&unit, &prep.text, &sm)?
        }
        PpxSyntaxKind::Interface => {
            let (unit, sm) = parse_interface_with_source_map(file, &prep.text)?;
            collect_intf_deriving_edits(&unit, &prep.text, &sm)?
        }
    };
    if edits.is_empty() && cookies.is_empty() {
        return Ok(source.to_owned());
    }
    let mut expanded = format_cookie_preamble(kind, cookies);
    expanded.push_str(&apply_source_text_edits(&prep.text, &edits));
    validate_expanded_syntax(file, kind, &expanded)?;
    Ok(expanded)
}
