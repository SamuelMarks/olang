// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Zero-subprocess built-in `[@@deriving ...]` and `--cookie` AST expansion for `olang-fc1`.

use std::fmt::Write as _;
use std::path::Path;

/// `hash`, `make`, signature item, and shared destructor/header helpers.
mod hash_make_enum;
/// `show`/`pp`, `eq`/`equal`, and `ord`/`compare` code synthesis.
mod show_eq_ord;
/// `sexp_of` and `yojson_of` serializer synthesis.
mod yojson_sexp;

use crate::PpxSyntaxKind;
use crate::ast::{
    AstArena, AttrPayload, Attribute, ConstructorArgs, ConstructorDecl, Expr, FunctorParam,
    ImplementationUnit, InterfaceUnit, ModExpr, ModPath, ModType, PolyVariantField,
    PolyVariantKind, QualIdent, RecFlag, RecordFieldDecl, SigItem, StructItem, TypeDecl,
    TypeDeclKind, TypeExpr, ValueName,
};
use crate::parser::{
    parse_implementation, parse_implementation_with_source_map, parse_interface,
    parse_interface_with_source_map,
};
use crate::preprocess::{PreprocessConfig, preprocess_source};
use crate::source_map::SourceMap;
use hash_make_enum::{emit_hash_decl_binding, emit_make_decl_binding, emit_sig_items_for_decl};
use olang_error::{OlangError, OlangResult};
use olang_types::compiler::{
    ExprId, LowerIdent, ModExprId, ModTypeId, SigItemId, StructItemId, TypeExprId,
};
use olang_types::span::SourceSpan;
use show_eq_ord::{
    emit_cmp_decl_binding, emit_eq_decl_binding, emit_pp_decl_binding, emit_show_decl_binding,
};
use yojson_sexp::{emit_json_decl_binding, emit_sexp_decl_binding};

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
pub(super) fn format_cookie_preamble(kind: PpxSyntaxKind, cookies: &[(String, String)]) -> String {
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
pub(super) enum PolyRowOpenness {
    /// Closed or exact polymorphic variant row (`[ ... ]` or `[< ... ]`).
    ClosedRow,
    /// Lower-bounded open polymorphic variant row (`[> ... ]`).
    OpenRow,
}

/// Simplified polymorphic variant row entry consumed by built-in derivers.
#[derive(Clone, Debug)]
pub(super) enum DerivePolyField {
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
pub(super) enum DeriveType {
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
pub(super) struct DeriveRecordField {
    /// Record field identifier.
    pub(super) name: String,
    /// Lowered field [`DeriveType`].
    pub(super) ty: DeriveType,
    /// Clean surface OCaml type text with `[@default ...]` stripped.
    clean_ty_src: String,
    /// Clean inner `'a` surface type text when this field is `'a option` without `[@default]`.
    option_inner_src: Option<String>,
    /// Extracted expression text from `[@default <expr>]` / `[@ocaml.default <expr>]`.
    default_expr: Option<String>,
}

/// Lowered constructor payload shape for algebraic and GADT variant constructors.
#[derive(Clone, Debug)]
pub(super) enum DeriveCtorArgs {
    /// Positional product payload (`0` = nullary, `1` = single-arg, `>= 2` = tuple).
    Tuple(Vec<DeriveType>),
    /// Inline record payload (`C of { x : int; mutable y : string }`).
    InlineRecord(Vec<DeriveRecordField>),
}

/// Lowered variant or GADT constructor descriptor.
#[derive(Clone, Debug)]
pub(super) struct DeriveCtor {
    /// Uppercase constructor name.
    pub(super) name: String,
    /// Positional or inline-record arguments.
    pub(super) args: DeriveCtorArgs,
    /// Optional lowered GADT return type (`Some(ret_ty)` for `| C : ... -> ret_ty`).
    gadt_ret: Option<DeriveType>,
}

/// Lowered concrete body representation of a [`TypeDecl`] carrying `[@@deriving ...]`.
#[derive(Clone, Debug)]
pub(super) enum ConcreteDeclRepr {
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
pub(super) struct DeriveTypeDecl {
    /// Canonical non-empty parameter variable names without leading `'` (`["a", "p1"]`).
    params: Vec<String>,
    /// Declared lowercase type constructor name.
    pub(super) name: String,
    /// Lowered concrete representation (`None` for abstract, open `..`, or external types).
    pub(super) repr: Option<ConcreteDeclRepr>,
    /// Deduplicated ordered derivers requested on this declaration.
    pub(super) derivers: Vec<DeriverKind>,
    /// Source span of the declaration for diagnostic reporting.
    pub(super) span: SourceSpan,
}

/// Formats a [`ModPath`] into canonical OCaml surface module path syntax (`M`, `M.N`, `F(A)`).
///
/// # Arguments
/// * `mp` - [`ModPath`] AST node.
///
/// # Returns
/// Formatted module path string.
pub(super) fn format_mod_path_str(mp: &ModPath) -> String {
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
pub(super) fn lower_surface_type(arena: &AstArena, ty_id: TypeExprId) -> DeriveType {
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
pub(super) fn lower_poly_variant_fields(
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
pub(super) fn replace_explicit_gadt_vars(ty: &DeriveType, explicit_vars: &[String]) -> DeriveType {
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
pub(super) fn syntax_err_at(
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
pub(super) fn push_unique_deriver(list: &mut Vec<DeriverKind>, kind: DeriverKind) {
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
pub(super) fn parse_derivers_from_expr(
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
pub(super) fn extract_decl_derivers(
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
pub(super) fn collect_field_attrs_with_ty(
    arena: &AstArena,
    rf: &RecordFieldDecl,
) -> Vec<Attribute> {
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
pub(super) fn is_option_type_path(path: &QualIdent<LowerIdent>) -> bool {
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
pub(super) fn slice_clean_type_src(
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
pub(super) fn lower_record_fields(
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
pub(super) fn resolve_decl_param_names(decl: &TypeDecl) -> Vec<String> {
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
pub(super) fn lower_constructor_decl(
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
pub(super) fn lower_type_decl_for_deriving(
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
pub(super) fn emit_struct_items_for_group(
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
pub(super) fn expand_type_decl_group(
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
pub(super) enum NestedTarget {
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
pub(super) fn struct_item_nested_targets(item: &StructItem) -> Vec<NestedTarget> {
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
pub(super) fn sig_item_nested_targets(item: &SigItem) -> Vec<NestedTarget> {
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
pub(super) fn collect_nested_targets_edits(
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
pub(super) fn collect_struct_items_edits(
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
pub(super) fn collect_sig_items_edits(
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
pub(super) fn validate_expanded_syntax(
    file: &Path,
    kind: PpxSyntaxKind,
    expanded: &str,
) -> OlangResult<()> {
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
