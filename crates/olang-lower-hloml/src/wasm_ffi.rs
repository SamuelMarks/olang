// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `WebAssembly` `[@@wasm_export]` / `[@@wasm_import]` FFI metadata extraction and wrapper synthesis.
//!
//! Extracts strongly typed [`WasmModuleBindingsSpec`] descriptors from [`TypedModule`] for
//! ES Module (`.mjs`), `TypeScript` (`.d.ts`), and WASI Preview 2 WIT (`.wit`) host bindings,
//! derives scalar/value C-ABI signatures for `[@@wasm_import]` `external` primitives, and
//! synthesizes exported C-ABI `@<export_name>` wrapper functions for `[@@wasm_export]` definitions.

use std::collections::BTreeSet;

use olang_error::OlangResult;
use olang_mlir::builder::{
    AttrFlag, BuiltinScalarType, FunctionBuilder, HlomlType, MlirAttr, MlirModuleSpec, MlirType,
    SsaVal, SymbolVisibility,
};
use olang_sema::{
    TypedModule,
    types::{CtorPayload, PrimTy, SemTypeKind, Ty, TypeArena, TypeId, UnboxedFlag},
};
use olang_syntax::ast::{
    AstArena, AttrPayload, Attribute, Constant, Expr, ExternalDecl, FuncParam, FunctionExpr,
    ImplementationUnit, LetBinding, Pattern, StructItem, TypeExpr,
};
use olang_types::compiler::{ExprId, PatId, StampId, TypeExprId};

use crate::{
    LowerCtx,
    ocmx_lower::{DirectEntryEligibility, resolve_zero_cap_fn},
    sanitize_symbol, value_name_str,
};

/// Scalar or uniform-value ABI classification for `WebAssembly` host exports and imports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WasmAbiValueKind {
    /// 63-bit signed OCaml `int` or `char` marshaled as untagged 64-bit `i64`.
    Int63,
    /// Boxed OCaml `int32` marshaled across the `WebAssembly` boundary as unboxed 32-bit `i32`.
    Int32,
    /// Boxed OCaml `int64` or `nativeint` marshaled across `WebAssembly` as unboxed 64-bit `i64`.
    Int64,
    /// Boxed OCaml `float` marshaled across `WebAssembly` as unboxed IEEE-754 `f64`.
    Float64,
    /// OCaml `bool` marshaled across `WebAssembly` as 32-bit `i32` (`0` = `false`, `1` = `true`).
    Bool,
    /// Immutable UTF-8/byte OCaml `string` passed as a 64-bit `RuntimeValue` block pointer.
    String,
    /// Mutable OCaml `bytes` buffer passed as a 64-bit `RuntimeValue` block pointer.
    Bytes,
    /// OCaml `unit` (`()`), lowered to zero arguments on `unit -> 'r` and `void` on returns.
    Unit,
    /// Polymorphic or structured OCaml value passed as a uniform 64-bit `RuntimeValue` word.
    #[default]
    TaggedValue,
}

impl WasmAbiValueKind {
    /// Returns the C-ABI [`MlirType`] for a non-void parameter or return slot (`None` for [`Self::Unit`] return).
    ///
    /// # Returns
    /// `Some(MlirType)` for value-carrying ABI kinds, or `None` for `void` [`Self::Unit`].
    #[must_use]
    pub const fn c_abi_mlir_type(self) -> Option<MlirType> {
        match self {
            Self::Unit => None,
            Self::Int32 | Self::Bool => Some(MlirType::Builtin(BuiltinScalarType::I32)),
            Self::Float64 => Some(MlirType::Builtin(BuiltinScalarType::F64)),
            Self::Int63 | Self::Int64 | Self::String | Self::Bytes | Self::TaggedValue => {
                Some(MlirType::Builtin(BuiltinScalarType::I64))
            }
        }
    }

    /// Returns the parameter [`MlirType`] when [`Self::Unit`] appears inside a multi-parameter list.
    ///
    /// # Returns
    /// Concrete builtin scalar [`MlirType`].
    #[must_use]
    pub const fn c_abi_param_mlir_type(self) -> MlirType {
        match self.c_abi_mlir_type() {
            Some(ty) => ty,
            None => MlirType::Builtin(BuiltinScalarType::I32),
        }
    }

    /// Returns the `hloml.external_call` `@@abi:` token corresponding to this [`WasmAbiValueKind`].
    ///
    /// # Returns
    /// Static ABI token (`"untagged"`, `"i32"`, `"i64"`, `"f64"`, `"bool_i32"`, `"void"`, or `"val"`).
    #[must_use]
    pub const fn external_abi_tag(self) -> &'static str {
        match self {
            Self::Int63 => "untagged",
            Self::Int32 => "i32",
            Self::Int64 => "i64",
            Self::Float64 => "f64",
            Self::Bool => "bool_i32",
            Self::Unit => "void",
            Self::String | Self::Bytes | Self::TaggedValue => "val",
        }
    }

    /// Returns the `TypeScript` `.d.ts` parameter type annotation for this [`WasmAbiValueKind`].
    ///
    /// # Returns
    /// Static `TypeScript` type expression slice.
    #[must_use]
    pub const fn ts_param_type(self) -> &'static str {
        match self {
            Self::Int63 => "bigint | number",
            Self::Int32 | Self::Float64 => "number",
            Self::Int64 | Self::TaggedValue => "bigint",
            Self::Bool => "boolean",
            Self::String => "string",
            Self::Bytes => "Uint8Array",
            Self::Unit => "void",
        }
    }

    /// Returns the `TypeScript` `.d.ts` return type annotation for this [`WasmAbiValueKind`].
    ///
    /// # Returns
    /// Static `TypeScript` return type slice.
    #[must_use]
    pub const fn ts_return_type(self) -> &'static str {
        match self {
            Self::Int63 | Self::Int64 | Self::TaggedValue => "bigint",
            Self::Int32 | Self::Float64 => "number",
            Self::Bool => "boolean",
            Self::String => "string",
            Self::Bytes => "Uint8Array",
            Self::Unit => "void",
        }
    }

    /// Returns the WASI Preview 2 WIT type name for this [`WasmAbiValueKind`] (`None` for [`Self::Unit`]).
    ///
    /// # Returns
    /// `Some(wit_type)` for value-carrying kinds, or `None` for unit/void.
    #[must_use]
    pub const fn wit_type(self) -> Option<&'static str> {
        match self {
            Self::Int63 | Self::Int64 | Self::TaggedValue => Some("s64"),
            Self::Int32 => Some("s32"),
            Self::Float64 => Some("f64"),
            Self::Bool => Some("bool"),
            Self::String => Some("string"),
            Self::Bytes => Some("list<u8>"),
            Self::Unit => None,
        }
    }
}

/// Named parameter specification on a `[@@wasm_export]` or `[@@wasm_import]` binding.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WasmParamSpec {
    /// Sanitized parameter identifier (`"x"`, `"arg0"`, etc.).
    pub name: String,
    /// Scalar or value ABI representation kind.
    pub kind: WasmAbiValueKind,
}

/// Typed host-binding descriptor for a top-level `[@@wasm_export]` OCaml definition.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WasmExportSpec {
    /// Source OCaml top-level binding identifier.
    pub ocaml_name: String,
    /// Exported `WebAssembly` symbol name (`"wasm-export-name"`).
    pub export_name: String,
    /// Ordered `WebAssembly` C-ABI parameters (empty for `unit -> 'r` and zero-parameter bindings).
    pub params: Vec<WasmParamSpec>,
    /// Exported `WebAssembly` return representation kind.
    pub return_kind: WasmAbiValueKind,
}

/// Typed host-binding descriptor for an `[@@wasm_import]` OCaml `external` declaration.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WasmImportSpec {
    /// Source OCaml `external` value identifier.
    pub ocaml_name: String,
    /// Local C/LLVM function symbol declared on `external ... = "<c_symbol>"`.
    pub c_symbol: String,
    /// `WebAssembly` import module namespace (`"wasm-import-module"`).
    pub import_module: String,
    /// `WebAssembly` import field name (`"wasm-import-name"`).
    pub import_name: String,
    /// Ordered `WebAssembly` C-ABI parameters (empty for `unit -> 'r`).
    pub params: Vec<WasmParamSpec>,
    /// Imported `WebAssembly` return representation kind.
    pub return_kind: WasmAbiValueKind,
}

/// Complete `[@@wasm_export]` and `[@@wasm_import]` interface extracted from a [`TypedModule`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct WasmModuleBindingsSpec {
    /// Capitalized OCaml compilation unit name.
    pub unit_name: String,
    /// Ordered `[@@wasm_export]` function/value specifications in declaration order.
    pub exports: Vec<WasmExportSpec>,
    /// Ordered `[@@wasm_import]` `external` specifications in declaration order.
    pub imports: Vec<WasmImportSpec>,
}

/// Peels transparent `Expr::Constraint`, `Expr::Coerce`, and `Expr::Attributed` wrappers from `expr_id`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - Starting [`ExprId`].
///
/// # Returns
/// Innermost unwrapped [`ExprId`].
#[must_use]
pub fn peel_transparent_expr(ast: &AstArena, mut expr_id: ExprId) -> ExprId {
    while let Ok(node) = ast.get(expr_id) {
        if let Expr::Constraint { expr, .. }
        | Expr::Coerce { expr, .. }
        | Expr::Attributed { expr, .. } = &node.kind
        {
            expr_id = *expr;
        } else {
            break;
        }
    }
    expr_id
}

/// Peels transparent `Pattern::Constraint` wrappers from `pat_id`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Starting [`PatId`].
///
/// # Returns
/// Innermost unwrapped [`PatId`].
#[must_use]
pub fn peel_constraint_pat(ast: &AstArena, mut pat_id: PatId) -> PatId {
    while let Ok(pnode) = ast.get(pat_id) {
        if let Pattern::Constraint { pat, .. } = &pnode.kind {
            pat_id = *pat;
        } else {
            break;
        }
    }
    pat_id
}

/// Extracts a string literal from `expr_id` (peeling transparent type/attribute wrappers).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - Candidate [`ExprId`].
///
/// # Returns
/// `Some(String)` if `expr_id` is a double-quoted or raw string constant.
#[must_use]
pub fn extract_attr_string_const(ast: &AstArena, expr_id: ExprId) -> Option<String> {
    let peeled = peel_transparent_expr(ast, expr_id);
    let node = ast.get(peeled).ok()?;
    match &node.kind {
        Expr::Constant(Constant::String(bytes)) => {
            Some(String::from_utf8_lossy(bytes).into_owned())
        }
        Expr::Constant(Constant::RawString { body, .. }) => Some(body.clone()),
        Expr::Constraint { .. }
        | Expr::Coerce { .. }
        | Expr::Attributed { .. }
        | Expr::Ident(_)
        | Expr::Constant(_)
        | Expr::Let { .. }
        | Expr::LetOp { .. }
        | Expr::LetLocalItem { .. }
        | Expr::Function(_)
        | Expr::Apply { .. }
        | Expr::Match { .. }
        | Expr::Try { .. }
        | Expr::Tuple(_)
        | Expr::Construct { .. }
        | Expr::PolyVariant { .. }
        | Expr::Record { .. }
        | Expr::Field { .. }
        | Expr::SetField { .. }
        | Expr::Index { .. }
        | Expr::AtomicLoc { .. }
        | Expr::Array { .. }
        | Expr::IfThenElse { .. }
        | Expr::Sequence { .. }
        | Expr::While { .. }
        | Expr::For { .. }
        | Expr::SendMethod { .. }
        | Expr::NewInstance(_)
        | Expr::SetInstVar { .. }
        | Expr::CloneObject(_)
        | Expr::ImmediateObject(_)
        | Expr::PackModule { .. }
        | Expr::Assert(_)
        | Expr::Lazy(_)
        | Expr::Extension { .. } => None,
    }
}

/// Parses `[@@wasm_export "js_name"]` (or bare `[@@wasm_export]`) from `attrs`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `attrs` - Declaration [`Attribute`] slice.
/// * `default_name` - Fallback OCaml binding name when payload is empty.
///
/// # Returns
/// `Some(export_name)` when `[@@wasm_export]` is present and non-empty.
#[must_use]
pub fn parse_wasm_export_attr(
    ast: &AstArena,
    attrs: &[Attribute],
    default_name: &str,
) -> Option<String> {
    let attr = attrs.iter().find(|a| a.name.as_str() == "wasm_export")?;
    match &attr.payload {
        AttrPayload::Empty => (!default_name.is_empty()).then(|| default_name.to_owned()),
        AttrPayload::Expr(eid) => extract_attr_string_const(ast, *eid).filter(|s| !s.is_empty()),
        AttrPayload::Type(_)
        | AttrPayload::Structure(_)
        | AttrPayload::Signature(_)
        | AttrPayload::Pattern { .. } => None,
    }
}

/// Parses `[@@wasm_import "mod" "name"]`, `[@@wasm_import ("mod", "name")]`, or `[@@wasm_import "mod.name"]`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `attrs` - Declaration [`Attribute`] slice.
/// * `fallback_sym` - C symbol name used when a single module string without `.` is supplied.
///
/// # Returns
/// `Some((import_module, import_name))` when `[@@wasm_import]` is present and valid.
#[must_use]
pub fn parse_wasm_import_attr(
    ast: &AstArena,
    attrs: &[Attribute],
    fallback_sym: &str,
) -> Option<(String, String)> {
    let attr = attrs.iter().find(|a| a.name.as_str() == "wasm_import")?;
    let AttrPayload::Expr(raw_eid) = attr.payload else {
        return None;
    };
    let eid = peel_transparent_expr(ast, raw_eid);
    let node = ast.get(eid).ok()?;
    if let Expr::Apply { func, args } = &node.kind
        && let [sole_arg] = args.as_slice()
    {
        let m = extract_attr_string_const(ast, *func).filter(|s| !s.is_empty())?;
        let n = extract_attr_string_const(ast, sole_arg.expr).filter(|s| !s.is_empty())?;
        return Some((m, n));
    }
    if let Expr::Tuple(items) = &node.kind
        && let [(_, e0), (_, e1)] = items.as_slice()
    {
        let m = extract_attr_string_const(ast, *e0).filter(|s| !s.is_empty())?;
        let n = extract_attr_string_const(ast, *e1).filter(|s| !s.is_empty())?;
        return Some((m, n));
    }
    let single = extract_attr_string_const(ast, eid).filter(|s| !s.is_empty())?;
    let is_path_or_wit = single.starts_with('.') || single.starts_with('/') || single.contains(':');
    if !is_path_or_wit
        && let Some((m, n)) = single.split_once('.')
        && !n.is_empty()
    {
        return Some((m.to_owned(), n.to_owned()));
    }
    (!fallback_sym.is_empty()).then(|| (single, fallback_sym.to_owned()))
}

/// Classifies a semantic [`PrimTy`] into its [`WasmAbiValueKind`].
///
/// # Arguments
/// * `prim` - Built-in [`PrimTy`].
///
/// # Returns
/// Corresponding [`WasmAbiValueKind`].
const fn classify_prim_wasm_kind(prim: PrimTy) -> WasmAbiValueKind {
    match prim {
        PrimTy::Unit => WasmAbiValueKind::Unit,
        PrimTy::Bool => WasmAbiValueKind::Bool,
        PrimTy::Char | PrimTy::Int => WasmAbiValueKind::Int63,
        PrimTy::Int32 => WasmAbiValueKind::Int32,
        PrimTy::Int64 | PrimTy::Nativeint => WasmAbiValueKind::Int64,
        PrimTy::Float => WasmAbiValueKind::Float64,
        PrimTy::String => WasmAbiValueKind::String,
        PrimTy::Bytes => WasmAbiValueKind::Bytes,
        PrimTy::Exn => WasmAbiValueKind::TaggedValue,
    }
}

/// Maximum recursion depth when unwrapping nested `[@@unboxed]` single-field wrappers for Wasm ABI.
const MAX_WASM_UNBOXED_DEPTH: u8 = 16;

/// Classifies a nominal [`StampId`] (unwrapping monomorphic and polymorphic `[@@unboxed]` single-field wrappers) into [`WasmAbiValueKind`].
///
/// # Arguments
/// * `arena` - Semantic [`TypeArena`].
/// * `stamp` - Nominal [`StampId`].
/// * `args` - Applied semantic type arguments.
/// * `subst` - Active `TypeVarId -> TypeId` map from outer `[@@unboxed]` declarations.
/// * `depth` - Current unwrapping recursion depth.
///
/// # Returns
/// Resolved [`WasmAbiValueKind`].
fn classify_constr_stamp_wasm_kind(
    arena: &TypeArena,
    stamp: StampId,
    args: &[TypeId],
    subst: &std::collections::BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
    depth: u8,
) -> WasmAbiValueKind {
    let Some(decl) = arena.get_type_decl(stamp) else {
        return WasmAbiValueKind::TaggedValue;
    };
    if decl.unboxed == UnboxedFlag::Unboxed && depth < MAX_WASM_UNBOXED_DEPTH {
        let inner = match &decl.kind {
            SemTypeKind::Record(flds) if flds.len() == 1 => flds.first().map(|f| f.field_ty),
            SemTypeKind::Variant(ctors) if ctors.len() == 1 => ctors.first().and_then(|c| match &c
                .payload
            {
                CtorPayload::Tuple(tys) if tys.len() == 1 => tys.first().copied(),
                CtorPayload::InlineRecord(flds) if flds.len() == 1 => {
                    flds.first().map(|f| f.field_ty)
                }
                CtorPayload::Nullary | CtorPayload::Tuple(_) | CtorPayload::InlineRecord(_) => None,
            }),
            SemTypeKind::Record(_)
            | SemTypeKind::Variant(_)
            | SemTypeKind::Abstract
            | SemTypeKind::Alias(_)
            | SemTypeKind::Open
            | SemTypeKind::External(_) => None,
        };
        if let Some(inner_ty) = inner {
            let mut inner_subst = std::collections::BTreeMap::new();
            for (&pvar, &arg_tid) in decl.param_vars.iter().zip(args.iter()) {
                let root_arg = arena.peel_aliases_and_links(arg_tid);
                let mapped = match arena.get(root_arg) {
                    Ok(Ty::Var(v)) => subst.get(v).copied().unwrap_or(arg_tid),
                    _ => arg_tid,
                };
                inner_subst.insert(pvar, mapped);
            }
            return classify_sem_type_wasm_kind_with_subst(
                arena,
                inner_ty,
                &inner_subst,
                depth.saturating_add(1),
            );
        }
    }
    WasmAbiValueKind::TaggedValue
}

/// Classifies a semantic [`TypeId`] in `arena` into its [`WasmAbiValueKind`].
///
/// # Arguments
/// * `arena` - Semantic [`TypeArena`].
/// * `ty_id` - Semantic [`TypeId`].
///
/// # Returns
/// Corresponding [`WasmAbiValueKind`].
#[must_use]
pub fn classify_sem_type_wasm_kind(arena: &TypeArena, ty_id: TypeId) -> WasmAbiValueKind {
    classify_sem_type_wasm_kind_with_subst(arena, ty_id, &std::collections::BTreeMap::new(), 0)
}

/// Classifies a semantic [`TypeId`] under active `[@@unboxed]` parameter substitutions `subst`.
///
/// # Arguments
/// * `arena` - Semantic [`TypeArena`].
/// * `ty_id` - Semantic [`TypeId`].
/// * `subst` - Active `TypeVarId -> TypeId` map.
/// * `depth` - Current `[@@unboxed]` recursion depth.
///
/// # Returns
/// Corresponding [`WasmAbiValueKind`].
fn classify_sem_type_wasm_kind_with_subst(
    arena: &TypeArena,
    ty_id: TypeId,
    subst: &std::collections::BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
    depth: u8,
) -> WasmAbiValueKind {
    let root = arena.peel_aliases_and_links(ty_id);
    let Ok(node) = arena.get(root) else {
        return WasmAbiValueKind::TaggedValue;
    };
    match node {
        Ty::Prim(p) => classify_prim_wasm_kind(*p),
        Ty::Constr { stamp, args, .. } => {
            classify_constr_stamp_wasm_kind(arena, *stamp, args, subst, depth)
        }
        Ty::Var(v) => match subst.get(v) {
            Some(&mapped) if depth < MAX_WASM_UNBOXED_DEPTH => {
                classify_sem_type_wasm_kind_with_subst(
                    arena,
                    mapped,
                    &std::collections::BTreeMap::new(),
                    depth.saturating_add(1),
                )
            }
            _ => WasmAbiValueKind::TaggedValue,
        },
        Ty::Poly(_)
        | Ty::Tuple(_)
        | Ty::Arrow { .. }
        | Ty::ModArrow { .. }
        | Ty::Skolem(_)
        | Ty::PolyVariant(_)
        | Ty::Object(_)
        | Ty::Package { .. } => WasmAbiValueKind::TaggedValue,
    }
}

/// Decomposes a semantic [`TypeId`] into `(domain_kinds, codomain_kind)` up to `max_arrows` (`None` = unlimited).
///
/// # Arguments
/// * `arena` - Semantic [`TypeArena`].
/// * `ty_id` - Function or value [`TypeId`].
/// * `max_arrows` - Optional cap matching syntactic parameter count.
///
/// # Returns
/// Pair `(raw_ocaml_param_kinds, return_kind)`.
#[must_use]
pub fn decompose_sem_arrow_wasm_kinds(
    arena: &TypeArena,
    mut ty_id: TypeId,
    max_arrows: Option<usize>,
) -> (Vec<WasmAbiValueKind>, WasmAbiValueKind) {
    let mut domains = Vec::new();
    loop {
        if max_arrows.is_some_and(|cap| domains.len() >= cap) {
            break;
        }
        let root = arena.peel_aliases_and_links(ty_id);
        let Ok(node) = arena.get(root) else {
            break;
        };
        match node {
            Ty::Arrow {
                domain, codomain, ..
            } => {
                domains.push(classify_sem_type_wasm_kind(arena, *domain));
                ty_id = *codomain;
            }
            Ty::ModArrow { codomain, .. } => {
                domains.push(WasmAbiValueKind::TaggedValue);
                ty_id = *codomain;
            }
            Ty::Var(_)
            | Ty::Poly(_)
            | Ty::Prim(_)
            | Ty::Tuple(_)
            | Ty::Constr { .. }
            | Ty::Skolem(_)
            | Ty::PolyVariant(_)
            | Ty::Object(_)
            | Ty::Package { .. } => break,
        }
    }
    (domains, classify_sem_type_wasm_kind(arena, ty_id))
}

/// Classifies a surface [`TypeExprId`] into [`WasmAbiValueKind`] when semantic signature lookup is unavailable.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `ty_id` - Surface [`TypeExprId`].
///
/// # Returns
/// Corresponding [`WasmAbiValueKind`].
#[must_use]
pub fn classify_surface_type_wasm_kind(ast: &AstArena, mut ty_id: TypeExprId) -> WasmAbiValueKind {
    while let Ok(node) = ast.get(ty_id) {
        match &node.kind {
            TypeExpr::Alias { ty, .. } | TypeExpr::Poly { body: ty, .. } => ty_id = *ty,
            TypeExpr::Constr { path, args } if args.is_empty() && path.module_path.is_none() => {
                return match path.name.as_str() {
                    "unit" => WasmAbiValueKind::Unit,
                    "bool" => WasmAbiValueKind::Bool,
                    "int" | "char" => WasmAbiValueKind::Int63,
                    "int32" => WasmAbiValueKind::Int32,
                    "int64" | "nativeint" => WasmAbiValueKind::Int64,
                    "float" => WasmAbiValueKind::Float64,
                    "string" => WasmAbiValueKind::String,
                    "bytes" => WasmAbiValueKind::Bytes,
                    _ => WasmAbiValueKind::TaggedValue,
                };
            }
            TypeExpr::Any
            | TypeExpr::Var(_)
            | TypeExpr::Tuple(_)
            | TypeExpr::Arrow { .. }
            | TypeExpr::ModArrow { .. }
            | TypeExpr::Constr { .. }
            | TypeExpr::Object { .. }
            | TypeExpr::ClassPath { .. }
            | TypeExpr::PolyVariant { .. }
            | TypeExpr::Package(_)
            | TypeExpr::Extension { .. } => return WasmAbiValueKind::TaggedValue,
        }
    }
    WasmAbiValueKind::TaggedValue
}

/// Decomposes a surface [`TypeExprId`] arrow chain into `(raw_ocaml_param_kinds, return_kind)`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `ty_id` - Surface [`TypeExprId`].
///
/// # Returns
/// Pair `(param_kinds, return_kind)`.
#[must_use]
pub fn decompose_surface_arrow_wasm_kinds(
    ast: &AstArena,
    mut ty_id: TypeExprId,
) -> (Vec<WasmAbiValueKind>, WasmAbiValueKind) {
    let mut domains = Vec::new();
    while let Ok(node) = ast.get(ty_id) {
        match &node.kind {
            TypeExpr::Poly { body, .. } | TypeExpr::Alias { ty: body, .. } => ty_id = *body,
            TypeExpr::Arrow {
                domain, codomain, ..
            } => {
                domains.push(classify_surface_type_wasm_kind(ast, *domain));
                ty_id = *codomain;
            }
            TypeExpr::ModArrow { body, .. } => {
                domains.push(WasmAbiValueKind::TaggedValue);
                ty_id = *body;
            }
            TypeExpr::Any
            | TypeExpr::Var(_)
            | TypeExpr::Tuple(_)
            | TypeExpr::Constr { .. }
            | TypeExpr::Object { .. }
            | TypeExpr::ClassPath { .. }
            | TypeExpr::PolyVariant { .. }
            | TypeExpr::Package(_)
            | TypeExpr::Extension { .. } => break,
        }
    }
    (domains, classify_surface_type_wasm_kind(ast, ty_id))
}

/// Extracts a clean parameter identifier from `pat_id` (falling back to `arg{idx}`).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Formal parameter [`PatId`].
/// * `idx` - 0-based parameter position.
///
/// # Returns
/// Non-empty parameter identifier string.
#[must_use]
pub fn extract_param_ident_name(ast: &AstArena, pat_id: PatId, idx: usize) -> String {
    let peeled = peel_constraint_pat(ast, pat_id);
    let Ok(pnode) = ast.get(peeled) else {
        return format!("arg{idx}");
    };
    match &pnode.kind {
        Pattern::Alias { alias, .. } => alias.as_str().to_owned(),
        Pattern::Var(vn) => sanitize_symbol(&value_name_str(vn)),
        Pattern::Constraint { .. }
        | Pattern::Any
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::Tuple { .. }
        | Pattern::Construct { .. }
        | Pattern::PolyVariant { .. }
        | Pattern::Record { .. }
        | Pattern::Array { .. }
        | Pattern::Or { .. }
        | Pattern::TypeDispatch(_)
        | Pattern::Lazy(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Exception(_)
        | Pattern::Effect { .. }
        | Pattern::Open { .. }
        | Pattern::Attributed { .. }
        | Pattern::Extension { .. } => format!("arg{idx}"),
    }
}

/// Extracts runtime parameter names and optional surface type annotations from `LetBinding`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `binding` - Inspected [`LetBinding`].
///
/// # Returns
/// Tuple `(param_names, param_surface_tys, body_expr_id)`.
fn collect_let_binding_runtime_params(
    ast: &AstArena,
    binding: &LetBinding,
) -> (Vec<String>, Vec<Option<TypeExprId>>, ExprId) {
    let mut all_params: Vec<FuncParam> = binding.params.clone();
    let mut cur_body = peel_transparent_expr(ast, binding.expr);
    let mut has_trailing_cases = false;
    while let Ok(Expr::Function(fn_expr)) = ast.get(cur_body).map(|n| &n.kind) {
        match fn_expr {
            FunctionExpr::Fun { params, body, .. } => {
                all_params.extend(params.iter().cloned());
                cur_body = peel_transparent_expr(ast, *body);
            }
            FunctionExpr::Cases(_) => {
                has_trailing_cases = true;
                break;
            }
        }
    }
    let mut names = Vec::new();
    let mut surface_tys = Vec::new();
    for p in &all_params {
        match p {
            FuncParam::Val { pat, .. } => {
                let idx = names.len();
                let sty = if let Ok(Pattern::Constraint { ty, .. }) = ast.get(*pat).map(|n| &n.kind)
                {
                    Some(*ty)
                } else {
                    None
                };
                names.push(extract_param_ident_name(ast, *pat, idx));
                surface_tys.push(sty);
            }
            FuncParam::Module { name, .. } => {
                let idx = names.len();
                let nm = name
                    .as_ref()
                    .map_or_else(|| format!("mod{idx}"), |u| sanitize_symbol(u.as_str()));
                names.push(nm);
                surface_tys.push(None);
            }
            FuncParam::NewType(_) => {}
        }
    }
    if has_trailing_cases {
        let idx = names.len();
        names.push(format!("arg{idx}"));
        surface_tys.push(None);
    }
    (names, surface_tys, cur_body)
}

/// Converts raw OCaml parameter `(name, kind)` pairs into `WebAssembly` [`WasmParamSpec`]s,
/// eliding a sole `unit` domain (`unit -> 'r` -> `0` `WebAssembly` parameters).
///
/// # Arguments
/// * `names` - Formal parameter names.
/// * `raw_kinds` - Raw OCaml parameter [`WasmAbiValueKind`]s.
///
/// # Returns
/// Pair `(c_abi_params, takes_sole_unit_in_ocaml)`.
fn build_c_abi_param_specs(
    names: &[String],
    raw_kinds: &[WasmAbiValueKind],
) -> (Vec<WasmParamSpec>, bool) {
    if raw_kinds == [WasmAbiValueKind::Unit] {
        return (Vec::new(), true);
    }
    let mut params = Vec::with_capacity(raw_kinds.len());
    for (idx, &kind) in raw_kinds.iter().enumerate() {
        let name = names
            .get(idx)
            .cloned()
            .unwrap_or_else(|| format!("arg{idx}"));
        params.push(WasmParamSpec { name, kind });
    }
    (params, false)
}

/// Resolves `(WasmExportSpec, takes_sole_unit)` for a top-level `[@@wasm_export]` [`LetBinding`].
///
/// # Arguments
/// * `typed` - Elaborated [`TypedModule`].
/// * `ast` - Surface [`AstArena`].
/// * `binding` - Top-level [`LetBinding`].
/// * `item_attrs` - Enclosing structure-item [`Attribute`] slice.
///
/// # Returns
/// `Some((WasmExportSpec, takes_sole_unit))` when `[@@wasm_export]` is attached.
fn extract_let_wasm_export(
    typed: &TypedModule,
    ast: &AstArena,
    binding: &LetBinding,
    item_attrs: &[Attribute],
) -> Option<(WasmExportSpec, bool)> {
    let ocaml_name = extract_let_var_name(ast, binding.pat)?;
    let export_name = parse_wasm_export_attr(ast, &binding.attrs, &ocaml_name)
        .or_else(|| parse_wasm_export_attr(ast, item_attrs, &ocaml_name))?;
    let (param_names, param_stys, body_eid) = collect_let_binding_runtime_params(ast, binding);
    let cap = (!param_names.is_empty()).then_some(param_names.len());

    let (raw_kinds, return_kind) = typed.sig_body.values.get(&ocaml_name).map_or_else(
        || fallback_let_wasm_kinds(typed, ast, binding, &param_stys, body_eid),
        |sig_val| decompose_sem_arrow_wasm_kinds(&typed.arena, sig_val.scheme.body, cap),
    );
    let (params, sole_unit) = build_c_abi_param_specs(&param_names, &raw_kinds);
    Some((
        WasmExportSpec {
            ocaml_name,
            export_name,
            params,
            return_kind,
        },
        sole_unit,
    ))
}

/// Infers `(raw_param_kinds, return_kind)` from surface annotations and `expr_types` when `.mli` hides a binding.
///
/// # Arguments
/// * `typed` - Elaborated [`TypedModule`].
/// * `ast` - Surface [`AstArena`].
/// * `binding` - Top-level [`LetBinding`].
/// * `param_stys` - Optional surface [`TypeExprId`] per runtime parameter.
/// * `body_eid` - Innermost body [`ExprId`].
///
/// # Returns
/// Pair `(raw_param_kinds, return_kind)`.
fn fallback_let_wasm_kinds(
    typed: &TypedModule,
    ast: &AstArena,
    binding: &LetBinding,
    param_stys: &[Option<TypeExprId>],
    body_eid: ExprId,
) -> (Vec<WasmAbiValueKind>, WasmAbiValueKind) {
    if binding.params.is_empty()
        && let Some(&rhs_ty) = typed.expr_types.get(&binding.expr)
    {
        let cap = (!param_stys.is_empty()).then_some(param_stys.len());
        return decompose_sem_arrow_wasm_kinds(&typed.arena, rhs_ty, cap);
    }
    let kinds: Vec<WasmAbiValueKind> = param_stys
        .iter()
        .map(|sty_opt| {
            sty_opt.map_or(WasmAbiValueKind::TaggedValue, |t| {
                classify_surface_type_wasm_kind(ast, t)
            })
        })
        .collect();
    let ret = typed
        .expr_types
        .get(&body_eid)
        .map_or(WasmAbiValueKind::TaggedValue, |&bty| {
            classify_sem_type_wasm_kind(&typed.arena, bty)
        });
    (kinds, ret)
}

/// Extracts `Some(name)` when `pat_id` is a variable pattern (peeling `Pattern::Constraint`).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Bound [`PatId`].
///
/// # Returns
/// Optional identifier string.
#[must_use]
pub fn extract_let_var_name(ast: &AstArena, pat_id: PatId) -> Option<String> {
    let peeled = peel_constraint_pat(ast, pat_id);
    let pnode = ast.get(peeled).ok()?;
    match &pnode.kind {
        Pattern::Var(vn) => Some(value_name_str(vn)),
        Pattern::Constraint { .. }
        | Pattern::Any
        | Pattern::Alias { .. }
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::Tuple { .. }
        | Pattern::Construct { .. }
        | Pattern::PolyVariant { .. }
        | Pattern::Record { .. }
        | Pattern::Array { .. }
        | Pattern::Or { .. }
        | Pattern::TypeDispatch(_)
        | Pattern::Lazy(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Exception(_)
        | Pattern::Effect { .. }
        | Pattern::Open { .. }
        | Pattern::Attributed { .. }
        | Pattern::Extension { .. } => None,
    }
}

/// Resolves `(WasmImportSpec, abi_sig_str, takes_sole_unit)` for an `[@@wasm_import]` [`ExternalDecl`].
///
/// # Arguments
/// * `typed` - Elaborated [`TypedModule`].
/// * `ast` - Surface [`AstArena`].
/// * `ext` - Surface [`ExternalDecl`].
/// * `item_attrs` - Optional enclosing structure-item [`Attribute`] slice.
///
/// # Returns
/// `Some((WasmImportSpec, abi_sig_string, takes_sole_unit))` when `[@@wasm_import]` is present.
#[must_use]
pub fn extract_external_wasm_import(
    typed: &TypedModule,
    ast: &AstArena,
    ext: &ExternalDecl,
    item_attrs: &[Attribute],
) -> Option<(WasmImportSpec, String, bool)> {
    let ocaml_name = value_name_str(&ext.name);
    let c_symbol = ext
        .primitives
        .last()
        .cloned()
        .unwrap_or_else(|| ocaml_name.clone());
    let (import_module, import_name) = parse_wasm_import_attr(ast, &ext.attrs, &c_symbol)
        .or_else(|| parse_wasm_import_attr(ast, item_attrs, &c_symbol))?;

    let (surf_domains, surf_ret) = decompose_surface_arrow_wasm_kinds(ast, ext.ty);
    let (raw_domains, return_kind) = if let Some(sig_val) = typed.sig_body.values.get(&ocaml_name) {
        let cap = (!surf_domains.is_empty()).then_some(surf_domains.len());
        decompose_sem_arrow_wasm_kinds(&typed.arena, sig_val.scheme.body, cap)
    } else {
        (surf_domains, surf_ret)
    };
    let names: Vec<String> = (0..raw_domains.len())
        .map(|idx| format!("arg{idx}"))
        .collect();
    let (params, sole_unit) = build_c_abi_param_specs(&names, &raw_domains);
    let arg_tags: Vec<&str> = params.iter().map(|p| p.kind.external_abi_tag()).collect();
    let abi_sig = format!("{}->{}", arg_tags.join(","), return_kind.external_abi_tag());
    Some((
        WasmImportSpec {
            ocaml_name,
            c_symbol,
            import_module,
            import_name,
            params,
            return_kind,
        },
        abi_sig,
        sole_unit,
    ))
}

/// Extracts all top-level `[@@wasm_export]` and `[@@wasm_import]` specifications from `typed`.
///
/// # Arguments
/// * `typed` - Elaborated `.ml` or `.mli` [`TypedModule`].
///
/// # Returns
/// Populated [`WasmModuleBindingsSpec`] ready for `.mjs`, `.d.ts`, and `.wit` generation.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any top-level AST handle in `typed` is out of bounds.
pub fn extract_wasm_module_bindings(typed: &TypedModule) -> OlangResult<WasmModuleBindingsSpec> {
    let mut spec = WasmModuleBindingsSpec {
        unit_name: typed.unit_name.clone(),
        exports: Vec::new(),
        imports: Vec::new(),
    };
    let Some(unit) = &typed.ast_unit else {
        return Ok(spec);
    };
    for &item_id in &unit.items {
        let node = unit.arena.get(item_id)?;
        match &node.kind {
            StructItem::Value { bindings, .. } => {
                for b in bindings {
                    if let Some((exp, _)) =
                        extract_let_wasm_export(typed, &unit.arena, b, &node.attrs)
                    {
                        spec.exports.push(exp);
                    }
                }
            }
            StructItem::External(ext) => {
                if let Some((imp, _, _)) =
                    extract_external_wasm_import(typed, &unit.arena, ext, &node.attrs)
                {
                    spec.imports.push(imp);
                }
            }
            StructItem::Eval(_)
            | StructItem::Type { .. }
            | StructItem::TypeExt(_)
            | StructItem::Exception(_)
            | StructItem::Module(_)
            | StructItem::RecModule(_)
            | StructItem::ModuleType { .. }
            | StructItem::Open { .. }
            | StructItem::Include(_)
            | StructItem::Class(_)
            | StructItem::ClassType(_)
            | StructItem::FloatingAttr(_)
            | StructItem::Extension { .. } => {}
        }
    }
    Ok(spec)
}

/// Marshals a single C-ABI `WebAssembly` parameter [`SsaVal`] into its `hloml` representation.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `arg` - C-ABI entry parameter [`SsaVal`].
/// * `kind` - Target [`WasmAbiValueKind`].
///
/// # Returns
/// Marshaled `hloml` [`SsaVal`].
fn marshal_wasm_param_to_hloml(
    fb: &mut FunctionBuilder,
    arg: SsaVal,
    kind: WasmAbiValueKind,
) -> SsaVal {
    match kind {
        WasmAbiValueKind::Int63 => fb.emit_op1(
            "hloml.const_int",
            &[arg],
            Vec::new(),
            MlirType::Hloml(HlomlType::Int),
        ),
        WasmAbiValueKind::Float64 => fb.emit_op1(
            "hloml.const_float",
            &[arg],
            Vec::new(),
            MlirType::Hloml(HlomlType::Float),
        ),
        WasmAbiValueKind::Bool => fb.hloml().external_call(
            "%wasm_box_bool_i32",
            AttrFlag::Enabled,
            &[arg],
            MlirType::Hloml(HlomlType::Bool),
        ),
        WasmAbiValueKind::Int32 => fb.hloml().external_call(
            "%wasm_box_i32",
            AttrFlag::Disabled,
            &[arg],
            MlirType::Hloml(HlomlType::Int32),
        ),
        WasmAbiValueKind::Int64 => fb.emit_op1(
            "hloml.box_int64",
            &[arg],
            Vec::new(),
            MlirType::Hloml(HlomlType::Int64),
        ),
        WasmAbiValueKind::Unit => fb.hloml().const_unit(),
        WasmAbiValueKind::String | WasmAbiValueKind::Bytes | WasmAbiValueKind::TaggedValue => {
            fb.hloml().external_call(
                "%wasm_box_raw_val",
                AttrFlag::Enabled,
                &[arg],
                MlirType::Hloml(HlomlType::Val),
            )
        }
    }
}

/// Unboxes an OCaml `!hloml.val` return value into its `WebAssembly` C-ABI scalar representation and returns.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `ocaml_res` - Returned OCaml [`SsaVal`].
/// * `return_kind` - Target [`WasmAbiValueKind`].
fn emit_wasm_export_return(
    fb: &mut FunctionBuilder,
    ocaml_res: SsaVal,
    return_kind: WasmAbiValueKind,
) {
    let Some(c_ret_ty) = return_kind.c_abi_mlir_type() else {
        fb.func_return(&[]);
        return;
    };
    let val = fb.hloml().ensure_val(ocaml_res);
    let prim = match return_kind {
        WasmAbiValueKind::Int63 => "%wasm_unbox_int63",
        WasmAbiValueKind::Float64 => "%wasm_unbox_f64",
        WasmAbiValueKind::Bool => "%wasm_unbox_bool_i32",
        WasmAbiValueKind::Int32 => "%wasm_unbox_i32",
        WasmAbiValueKind::Int64 => "%wasm_unbox_i64",
        WasmAbiValueKind::String
        | WasmAbiValueKind::Bytes
        | WasmAbiValueKind::TaggedValue
        | WasmAbiValueKind::Unit => "%wasm_unbox_raw_val",
    };
    let raw = fb
        .hloml()
        .external_call(prim, AttrFlag::Enabled, &[val], c_ret_ty);
    fb.func_return(&[raw]);
}

/// Invokes the target top-level OCaml binding inside a synthesized `[@@wasm_export]` wrapper.
///
/// # Arguments
/// * `fb` - Active wrapper [`FunctionBuilder`].
/// * `unit_sym` - Sanitized unit prefix (`"Demo"`).
/// * `ocaml_name` - Source OCaml binding name.
/// * `ctx` - Completed [`LowerCtx`].
/// * `public_direct_syms` - Set of `(sym_name, arity)` public direct entrypoints in `module_spec`.
/// * `hloml_args` - Marshaled OCaml [`SsaVal`] arguments.
///
/// # Returns
/// Result [`SsaVal`] from the invoked OCaml function or global value slot.
fn invoke_wasm_export_target(
    fb: &mut FunctionBuilder,
    unit_sym: &str,
    ocaml_name: &str,
    ctx: &LowerCtx<'_>,
    public_direct_syms: &BTreeSet<(String, usize)>,
    hloml_args: &[SsaVal],
) -> SsaVal {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let clean_name = sanitize_symbol(ocaml_name);
    let pub_sym = format!("{unit_sym}__{clean_name}");
    if !hloml_args.is_empty() && public_direct_syms.contains(&(pub_sym.clone(), hloml_args.len())) {
        let boxed_args: Vec<SsaVal> = hloml_args
            .iter()
            .map(|&a| fb.hloml().ensure_val(a))
            .collect();
        return fb.emit_op1(
            "hloml.direct_call",
            &boxed_args,
            vec![(String::from("callee"), MlirAttr::SymRef(pub_sym))],
            val_ty,
        );
    }
    if let Some(z) = resolve_zero_cap_fn(ctx, ocaml_name)
        && z.eligibility == DirectEntryEligibility::Eligible
        && z.leading_opt_labels.is_empty()
        && z.param_tys.len() == hloml_args.len()
    {
        let mut coerced = Vec::with_capacity(hloml_args.len());
        for (&a, &pty) in hloml_args.iter().zip(z.param_tys.iter()) {
            coerced.push(fb.hloml().coerce_to(a, pty));
        }
        return fb.func_call(&z.sym, &coerced, z.ret_ty);
    }
    let global_sym = format!("olang_global_{unit_sym}_{clean_name}");
    if hloml_args.is_empty() {
        return fb
            .hloml()
            .external_call(&global_sym, AttrFlag::Disabled, &[], val_ty);
    }
    let cl_ty = MlirType::Hloml(HlomlType::Closure);
    let cl = fb
        .hloml()
        .external_call(&global_sym, AttrFlag::Disabled, &[], cl_ty);
    fb.hloml().apply(cl, hloml_args, val_ty)
}

/// Synthesizes public C-ABI `@<export_name>` wrapper functions for all top-level `[@@wasm_export]` bindings.
///
/// # Arguments
/// * `unit_sym` - Sanitized capitalized unit prefix.
/// * `ctx` - Completed top-level [`LowerCtx`].
/// * `typed` - Elaborated [`TypedModule`].
/// * `unit` - Parsed `.ml` [`ImplementationUnit`].
/// * `module_spec` - Mutable [`MlirModuleSpec`] receiving synthesized wrapper functions.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any top-level AST handle is invalid.
pub fn emit_wasm_export_wrappers(
    unit_sym: &str,
    ctx: &LowerCtx<'_>,
    typed: &TypedModule,
    unit: &ImplementationUnit,
    module_spec: &mut MlirModuleSpec,
) -> OlangResult<()> {
    let mut used_syms: BTreeSet<String> = module_spec
        .functions
        .iter()
        .map(|f| f.sym_name.clone())
        .collect();
    let public_direct_syms: BTreeSet<(String, usize)> = module_spec
        .functions
        .iter()
        .filter(|f| f.visibility == SymbolVisibility::Public)
        .map(|f| (f.sym_name.clone(), f.arg_types.len()))
        .collect();

    for &item_id in &unit.items {
        let node = unit.arena.get(item_id)?;
        let StructItem::Value { bindings, .. } = &node.kind else {
            continue;
        };
        for b in bindings {
            let Some((exp, sole_unit)) =
                extract_let_wasm_export(typed, &unit.arena, b, &node.attrs)
            else {
                continue;
            };
            let mut sym_name = exp.export_name.clone();
            while used_syms.contains(&sym_name) {
                sym_name.push_str("__wasm_export");
            }
            used_syms.insert(sym_name.clone());

            let c_arg_tys: Vec<MlirType> = exp
                .params
                .iter()
                .map(|p| p.kind.c_abi_param_mlir_type())
                .collect();
            let c_ret_tys: Vec<MlirType> = exp.return_kind.c_abi_mlir_type().into_iter().collect();
            let mut fb =
                FunctionBuilder::new(&sym_name, SymbolVisibility::Public, &c_arg_tys, &c_ret_tys);
            let _ = fb.emit_op1(
                "hloml.external_call",
                &[],
                vec![
                    (
                        String::from("primitive"),
                        MlirAttr::Str(String::from("%wasm_export_marker")),
                    ),
                    (String::from("noalloc"), MlirAttr::Flag(AttrFlag::Enabled)),
                    (
                        String::from("wasm_export_name"),
                        MlirAttr::Str(exp.export_name),
                    ),
                ],
                MlirType::Hloml(HlomlType::Unit),
            );
            let entry = fb.entry_args().to_vec();
            let hloml_args: Vec<SsaVal> = if sole_unit {
                vec![fb.hloml().const_unit()]
            } else {
                entry
                    .iter()
                    .zip(exp.params.iter())
                    .map(|(&arg_v, p)| marshal_wasm_param_to_hloml(&mut fb, arg_v, p.kind))
                    .collect()
            };
            let ocaml_res = invoke_wasm_export_target(
                &mut fb,
                unit_sym,
                &exp.ocaml_name,
                ctx,
                &public_direct_syms,
                &hloml_args,
            );
            emit_wasm_export_return(&mut fb, ocaml_res, exp.return_kind);
            module_spec.functions.push(fb.finish());
        }
    }
    Ok(())
}
