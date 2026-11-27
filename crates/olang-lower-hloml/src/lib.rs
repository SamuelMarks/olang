// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room OCaml 5.5.2 typed AST to `hloml` MLIR dialect lowerer (`olang-fc1 -emit-hloml`).
//!
//! Coordinates [`pattern_compile`] (Maranget pattern matrices, shared `|` join blocks, `when`
//! guard backtracking, 5.5.2 signed 63-bit range bounds, `exception` and 5.3 `effect` arms),
//! [`closure_lower`] (`~lbl`/`?opt` commutation & defaults, minimal capture `make_closure` /
//! `make_rec_closures`, constructive `let rec` cycles), and [`module_object_lower`] (structures,
//! slot-thinning coercions, functors, 5.5 modular explicits, `module rec`, classes/objects, and
//! `[@@unboxed]` erasure).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use olang_error::OlangResult;
use olang_mlir::{
    MlirBackendPort, MlirEngine, Unregistered, VerifiedMlirText,
    builder::{
        AttrFlag, FunctionBuilder, HlomlCmpPred, HlomlFloatBinOp, HlomlIntBinOp, HlomlType,
        MlirModuleBuilder, MlirModuleSpec, MlirType, SsaVal, SymbolVisibility,
    },
};
use olang_ports::fs::FsPort;
use olang_sema::{
    SemaConfig, TypedModule, check_implementation, check_interface,
    checker::SemaDiagnostic,
    types::{
        AtomicFieldFlag, CtorPayload, PrimTy, SemTypeKind, Ty, TypeArena, TypeId, UnboxedFlag,
        builtin_stamps,
    },
};
use olang_syntax::{
    ast::{
        ArrayKind, AstArena, AttrPayload, Attribute, BoolLit, CallArg, Constant, ConstructorArgs,
        ConstructorHead, DirectionFlag, ExceptionDecl, ExceptionDeclKind, Expr, ExternalDecl,
        IndexBracket, ModPath, PolyVariantField, QualIdent, RecordExprField, TypeDecl,
        TypeDeclKind, TypeExpr, TypeExtension, ValueName,
    },
    lexer::IntSuffix,
};
use olang_types::{
    compiler::{ExprId, LowerIdent, PatId, StampId, TypeExprId},
    ocaml_abi::{OcamlInt63, PolyVariantTagHash},
    paths::NonEmptyText,
    span::SourceSpan,
};

/// Closure lifting, `~lbl`/`?opt` defaulting & commutation, and `let rec` lowering.
pub mod closure_lower;
/// Module structures, coercions, functors, 5.5 modular explicits, `module rec`, objects & `[@@unboxed]`.
pub mod module_object_lower;
/// Maranget pattern-matrix compiler, shared `|` join blocks, `when` guards, and 5.3 `effect` arms.
pub mod pattern_compile;

use closure_lower::{
    ClosureParamSpec, apply_expression, collect_free_vars_expr, lift_zero_arg_thunk,
    lower_function_expr, lower_let_group,
};
use module_object_lower::{
    ActiveObjectSelf, ClassDesc, ModValDesc, apply_module_coercion, lower_clone_object,
    lower_immediate_object, lower_let_local_item, lower_mod_expr, lower_new_instance,
    lower_send_method, lower_set_inst_var, lower_struct_items_into_slots, resolve_mod_path_val,
};
use pattern_compile::{
    bind_irrefutable_pattern, collect_pattern_vars, lower_match_expr, lower_try_expr,
};

/// Short-circuit boolean operator mode (`&&` vs `||`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShortCircuitKind {
    /// Logical conjunction `&&` (short-circuits to `false` when LHS is `false`).
    LogicalAnd,
    /// Logical disjunction `||` / `or` (short-circuits to `true` when LHS is `true`).
    LogicalOr,
}

/// Constructor category (`Adt`, `Exn`, or `Effect`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CtorFlavor {
    /// Standard algebraic or GADT constructor.
    Adt,
    /// Extensible `exn` constructor.
    Exn,
    /// Extensible `'a Effect.t` operation constructor.
    Effect,
}

/// Runtime constructor lowering metadata.
#[derive(Clone, Debug)]
pub struct CtorDesc {
    /// Independent 0-based constructor tag within its nullary or payload partition.
    pub runtime_tag: i64,
    /// Whether the owning type carries `[@@unboxed]` single-field erasure.
    pub unboxed: UnboxedFlag,
    /// Constructor runtime family (`Adt`, `Exn`, or `Effect`).
    pub flavor: CtorFlavor,
    /// Ordered inline-record field names when declared with `C of { ... }`.
    pub inline_fields: Vec<String>,
}

/// Runtime record field lowering metadata.
#[derive(Clone, Debug)]
pub struct FieldDesc {
    /// 0-based field slot offset inside the record block.
    pub slot_index: i64,
    /// Whether annotated with OCaml 5.4 `[@atomic]`.
    pub atomic: AtomicFieldFlag,
    /// Whether the single-field record carries `[@@unboxed]`.
    pub unboxed: UnboxedFlag,
    /// Full ordered field names of the owning record type.
    pub all_fields: Vec<String>,
}

/// Runtime C FFI `external` primitive metadata.
#[derive(Clone, Debug)]
pub struct ExternalDesc {
    /// Native C symbol name.
    pub primitive: String,
    /// `[@@noalloc]` flag.
    pub noalloc: AttrFlag,
    /// Syntactic arrow parameter count.
    pub arity: usize,
    /// Lowered result [`MlirType`].
    pub ret_ty: MlirType,
}

/// Stateful lowering context shared across all `hloml` lowering submodules.
pub struct LowerCtx<'a> {
    /// Elaborated semantic [`TypedModule`].
    pub typed: &'a TypedModule,
    /// Surface [`AstArena`].
    pub ast: &'a AstArena,
    /// Output [`MlirModuleBuilder`] accumulating lifted and entry `func.func`s.
    pub module_builder: MlirModuleBuilder,
    /// Monotonic counter minting unique lifted symbol names.
    pub sym_seq: u32,
    /// Active function's value bindings (`name -> SsaVal`).
    pub val_env: BTreeMap<String, SsaVal>,
    /// Active scope's module bindings (`ModName -> ModValDesc`).
    pub mod_env: BTreeMap<String, ModValDesc>,
    /// Parameter label/default descriptors for known functions (`name -> specs`).
    pub fn_params: BTreeMap<String, Vec<ClosureParamSpec>>,
    /// Registered variant, exception, and effect constructors (`CtorName -> CtorDesc`).
    pub ctors: BTreeMap<String, CtorDesc>,
    /// Registered record and inline-record fields (`field_name -> FieldDesc`).
    pub fields: BTreeMap<String, FieldDesc>,
    /// Expanded `#type` polymorphic variant tag lists (`type_name -> [tag_name]`).
    pub poly_type_tags: BTreeMap<String, Vec<String>>,
    /// Registered C FFI `external` primitives (`val_name -> ExternalDesc`).
    pub externals: BTreeMap<String, ExternalDesc>,
    /// Registered classes (`class_name -> ClassDesc`).
    pub classes: BTreeMap<String, ClassDesc>,
    /// Active enclosing object `self` and instance-variable slot map.
    pub active_self: Option<ActiveObjectSelf>,
}

impl<'a> LowerCtx<'a> {
    /// Constructs a new [`LowerCtx`] pre-populated with OCaml 5.5.2 standard prelude constructors and fields.
    ///
    /// # Arguments
    /// * `typed` - Elaborated [`TypedModule`].
    /// * `ast` - Surface [`AstArena`].
    ///
    /// # Returns
    /// Initialized [`LowerCtx`].
    #[must_use]
    pub fn new(typed: &'a TypedModule, ast: &'a AstArena) -> Self {
        let mut ctors = BTreeMap::new();
        for (name, tag) in [
            ("None", 0),
            ("Some", 0),
            ("Ok", 0),
            ("Error", 1),
            ("Left", 0),
            ("Right", 1),
        ] {
            ctors.insert(
                String::from(name),
                CtorDesc {
                    runtime_tag: tag,
                    unboxed: UnboxedFlag::Boxed,
                    flavor: CtorFlavor::Adt,
                    inline_fields: Vec::new(),
                },
            );
        }
        for exn_name in [
            "Exit",
            "Not_found",
            "Division_by_zero",
            "Invalid_argument",
            "Failure",
            "Match_failure",
            "Assert_failure",
            "Out_of_memory",
        ] {
            ctors.insert(
                String::from(exn_name),
                CtorDesc {
                    runtime_tag: 0,
                    unboxed: UnboxedFlag::Boxed,
                    flavor: CtorFlavor::Exn,
                    inline_fields: Vec::new(),
                },
            );
        }
        let mut fields = BTreeMap::new();
        fields.insert(
            String::from("contents"),
            FieldDesc {
                slot_index: 0,
                atomic: AtomicFieldFlag::Standard,
                unboxed: UnboxedFlag::Boxed,
                all_fields: vec![String::from("contents")],
            },
        );
        Self {
            typed,
            ast,
            module_builder: MlirModuleBuilder::new(),
            sym_seq: 0,
            val_env: BTreeMap::new(),
            mod_env: BTreeMap::new(),
            fn_params: BTreeMap::new(),
            ctors,
            fields,
            poly_type_tags: BTreeMap::new(),
            externals: BTreeMap::new(),
            classes: BTreeMap::new(),
            active_self: None,
        }
    }

    /// Mints a deterministic module-unique symbol name `<unit>__<tag>_<seq>`.
    ///
    /// # Arguments
    /// * `tag` - Descriptive role label (`"clos"`, `"try_body"`, `"functor"`).
    ///
    /// # Returns
    /// Fresh symbol identifier string.
    pub fn fresh_symbol(&mut self, tag: &str) -> String {
        let id = self.sym_seq;
        self.sym_seq = self.sym_seq.saturating_add(1);
        format!(
            "{}__{}_{id}",
            sanitize_symbol(&self.typed.unit_name),
            sanitize_symbol(tag)
        )
    }

    /// Resolves the [`MlirType`] decorated on `expr_id` in `self.typed.expr_types` (defaulting to `!hloml.val`).
    ///
    /// # Arguments
    /// * `expr_id` - Surface [`ExprId`].
    ///
    /// # Returns
    /// Corresponding [`MlirType`].
    #[must_use]
    pub fn expr_mlir_type(&self, expr_id: ExprId) -> MlirType {
        self.typed
            .expr_types
            .get(&expr_id)
            .map_or(MlirType::Hloml(HlomlType::Val), |&tid| {
                lower_type_id(&self.typed.arena, tid)
            })
    }
}

/// Sanitizes an OCaml identifier into a valid MLIR symbol identifier.
///
/// # Arguments
/// * `raw` - Source identifier string.
///
/// # Returns
/// Alphanumeric/underscore symbol string.
#[must_use]
pub fn sanitize_symbol(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().max(1));
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push('u');
    }
    out
}

/// Extracts the canonical string key for a [`ValueName`].
///
/// # Arguments
/// * `vname` - [`ValueName`] node.
///
/// # Returns
/// Canonical value key string.
#[must_use]
pub fn value_name_str(vname: &ValueName) -> String {
    match vname {
        ValueName::Ident(id) => id.as_str().to_owned(),
        ValueName::Operator(op) => op.as_str().to_owned(),
        ValueName::KeywordOp(kw) => kw.as_str().to_owned(),
    }
}

/// Computes the 31-bit OCaml polymorphic variant or object method hash for a non-empty tag string.
///
/// # Arguments
/// * `name` - Tag or method name without leading backtick.
///
/// # Returns
/// 31-bit hash widened to `i64`.
#[must_use]
pub fn compute_tag_hash_i64(name: &str) -> i64 {
    NonEmptyText::new(name).map_or(0, |ne| {
        i64::from(PolyVariantTagHash::from_tag_name(&ne).raw_u31())
    })
}

/// Checks whether an attribute slice contains an attribute named `target`.
///
/// # Arguments
/// * `attrs` - Slice of [`Attribute`]s.
/// * `target` - Attribute name (`"unboxed"`, `"atomic"`, `"noalloc"`).
///
/// # Returns
/// `true` iff any attribute matches `target`.
#[must_use]
pub fn attrs_have(attrs: &[Attribute], target: &str) -> bool {
    attrs.iter().any(|a| a.name.as_str() == target)
}

/// Maps a semantic [`PrimTy`] to its corresponding [`HlomlType`].
///
/// # Arguments
/// * `prim` - Built-in [`PrimTy`].
///
/// # Returns
/// Matching [`HlomlType`].
const fn lower_prim_ty(prim: PrimTy) -> HlomlType {
    match prim {
        PrimTy::Unit => HlomlType::Unit,
        PrimTy::Bool => HlomlType::Bool,
        PrimTy::Char => HlomlType::Char,
        PrimTy::Int => HlomlType::Int,
        PrimTy::Int32 => HlomlType::Int32,
        PrimTy::Int64 => HlomlType::Int64,
        PrimTy::Nativeint => HlomlType::Nativeint,
        PrimTy::Float => HlomlType::Float,
        PrimTy::String => HlomlType::String,
        PrimTy::Bytes => HlomlType::Bytes,
        PrimTy::Exn => HlomlType::Adt,
    }
}

/// Maps a nominal `Ty::Constr` [`StampId`] and type arguments to its [`MlirType`].
///
/// Preserves `[@@unboxed]` single-field erasure by recursively lowering the underlying payload type.
///
/// # Arguments
/// * `arena` - Semantic [`TypeArena`].
/// * `stamp` - Nominal [`StampId`].
/// * `args` - Applied type arguments.
///
/// # Returns
/// Lowered [`MlirType`].
fn lower_constr_stamp(arena: &TypeArena, stamp: StampId, args: &[TypeId]) -> MlirType {
    if stamp == builtin_stamps::ARRAY {
        if let Some(&elem) = args.first()
            && lower_type_id(arena, elem) == MlirType::Hloml(HlomlType::Float)
        {
            return MlirType::Hloml(HlomlType::FloatArray);
        }
        return MlirType::Hloml(HlomlType::Array);
    }
    for (target, hl_ty) in [
        (builtin_stamps::IARRAY, HlomlType::Iarray),
        (builtin_stamps::REF, HlomlType::Record),
        (builtin_stamps::LAZY_T, HlomlType::Lazy),
        (builtin_stamps::EFFECT_T, HlomlType::Effect),
        (builtin_stamps::DEEP_CONT, HlomlType::ContDeep),
        (builtin_stamps::SHALLOW_CONT, HlomlType::ContShallow),
        (builtin_stamps::ATOMIC_T, HlomlType::Atomic),
        (builtin_stamps::ATOMIC_LOC, HlomlType::AtomicLoc),
        (builtin_stamps::DOMAIN_T, HlomlType::Domain),
        (builtin_stamps::DLS_KEY, HlomlType::DlsKey),
    ] {
        if stamp == target {
            return MlirType::Hloml(hl_ty);
        }
    }
    let Some(decl) = arena.get_type_decl(stamp) else {
        return MlirType::Hloml(HlomlType::Adt);
    };
    if decl.unboxed == UnboxedFlag::Unboxed && decl.param_vars.is_empty() {
        let inner_opt = match &decl.kind {
            SemTypeKind::Record(flds) => flds.first().map(|sole| sole.field_ty),
            SemTypeKind::Variant(ctors) => ctors.first().and_then(|sole| match &sole.payload {
                CtorPayload::Tuple(tys) => tys.first().copied(),
                CtorPayload::Nullary | CtorPayload::InlineRecord(_) => None,
            }),
            SemTypeKind::Abstract
            | SemTypeKind::Alias(_)
            | SemTypeKind::Open
            | SemTypeKind::External(_) => None,
        };
        if let Some(inner) = inner_opt {
            return lower_type_id(arena, inner);
        }
    }
    match &decl.kind {
        SemTypeKind::Record(_) => MlirType::Hloml(HlomlType::Record),
        SemTypeKind::Variant(_) | SemTypeKind::Open => MlirType::Hloml(HlomlType::Adt),
        SemTypeKind::Alias(_) | SemTypeKind::Abstract | SemTypeKind::External(_) => {
            MlirType::Hloml(HlomlType::Val)
        }
    }
}

/// Maps any semantic [`TypeId`] in `arena` to its corresponding `hloml` [`MlirType`].
///
/// # Arguments
/// * `arena` - Semantic [`TypeArena`].
/// * `ty_id` - Semantic [`TypeId`].
///
/// # Returns
/// Concrete or uniform `!hloml.*` [`MlirType`].
#[must_use]
pub fn lower_type_id(arena: &TypeArena, ty_id: TypeId) -> MlirType {
    let Ok(node) = arena.repr(ty_id).and_then(|root| arena.get(root)) else {
        return MlirType::Hloml(HlomlType::Val);
    };
    match node {
        Ty::Prim(p) => MlirType::Hloml(lower_prim_ty(*p)),
        Ty::Tuple(_) => MlirType::Hloml(HlomlType::Tuple),
        Ty::Arrow { .. } | Ty::ModArrow { .. } => MlirType::Hloml(HlomlType::Closure),
        Ty::Constr { stamp, args, .. } => lower_constr_stamp(arena, *stamp, args),
        Ty::PolyVariant(_) => MlirType::Hloml(HlomlType::PolyVar),
        Ty::Object(_) => MlirType::Hloml(HlomlType::Object),
        Ty::Package { .. } => MlirType::Hloml(HlomlType::Module),
        Ty::Poly(scheme) => lower_type_id(arena, scheme.body),
        Ty::Var(_) | Ty::Skolem(_) => MlirType::Hloml(HlomlType::Val),
    }
}

/// Checks whether a [`olang_syntax::ast::RecordFieldDecl`] carries OCaml 5.4 `[@atomic]` (on field or type).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `field` - Surface [`olang_syntax::ast::RecordFieldDecl`].
///
/// # Returns
/// [`AtomicFieldFlag::Atomic`] if annotated with `[@atomic]`, else [`AtomicFieldFlag::Standard`].
fn detect_atomic_field(
    ctx: &LowerCtx<'_>,
    field: &olang_syntax::ast::RecordFieldDecl,
) -> AtomicFieldFlag {
    let on_field = attrs_have(&field.attrs, "atomic");
    let on_ty = ctx
        .ast
        .get(field.ty)
        .is_ok_and(|tn| attrs_have(&tn.attrs, "atomic"));
    if on_field || on_ty {
        AtomicFieldFlag::Atomic
    } else {
        AtomicFieldFlag::Standard
    }
}

/// Registers runtime constructor, record-field, `[@@unboxed]`, `[@atomic]`, and `#type` metadata from `decls`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `decls` - Surface [`TypeDecl`] slice.
pub fn register_type_decls_meta(ctx: &mut LowerCtx<'_>, decls: &[TypeDecl]) {
    for decl in decls {
        let unboxed_flag = if attrs_have(&decl.attrs, "unboxed") {
            UnboxedFlag::Unboxed
        } else {
            UnboxedFlag::Boxed
        };
        if let Some(tnode) = decl.manifest.and_then(|mid| ctx.ast.get(mid).ok())
            && let TypeExpr::PolyVariant { fields, .. } = &tnode.kind
        {
            let mut tags = Vec::new();
            for pf in fields {
                if let PolyVariantField::Tag { name, .. } = pf {
                    tags.push(name.as_str().to_owned());
                }
            }
            ctx.poly_type_tags
                .insert(decl.name.as_str().to_owned(), tags);
        }
        match &decl.kind {
            TypeDeclKind::Variant(ctors) => {
                register_variant_ctors(ctx, ctors, unboxed_flag);
            }
            TypeDeclKind::Record(flds) => {
                let all_names: Vec<String> =
                    flds.iter().map(|f| f.name.as_str().to_owned()).collect();
                let rec_unboxed = if flds.len() == 1 {
                    unboxed_flag
                } else {
                    UnboxedFlag::Boxed
                };
                for (idx, f) in flds.iter().enumerate() {
                    let atomic = detect_atomic_field(ctx, f);
                    ctx.fields.insert(
                        f.name.as_str().to_owned(),
                        FieldDesc {
                            slot_index: i64::try_from(idx).unwrap_or(0),
                            atomic,
                            unboxed: rec_unboxed,
                            all_fields: all_names.clone(),
                        },
                    );
                }
            }
            TypeDeclKind::Abstract | TypeDeclKind::Open | TypeDeclKind::External(_) => {}
        }
    }
}

/// Registers variant constructors and any inline-record fields into `ctx`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `ctors` - Variant [`olang_syntax::ast::ConstructorDecl`] slice.
/// * `unboxed_flag` - Declaration `[@@unboxed]` marker.
fn register_variant_ctors(
    ctx: &mut LowerCtx<'_>,
    ctors: &[olang_syntax::ast::ConstructorDecl],
    unboxed_flag: UnboxedFlag,
) {
    let mut nullary_tag: i64 = 0;
    let mut payload_tag: i64 = 0;
    let ctor_unboxed = if ctors.len() == 1 {
        unboxed_flag
    } else {
        UnboxedFlag::Boxed
    };
    for c in ctors {
        let (tag, inline_names) = match &c.args {
            ConstructorArgs::Tuple(tys) if tys.is_empty() => {
                let t = nullary_tag;
                nullary_tag = nullary_tag.saturating_add(1);
                (t, Vec::new())
            }
            ConstructorArgs::Tuple(_) => {
                let t = payload_tag;
                payload_tag = payload_tag.saturating_add(1);
                (t, Vec::new())
            }
            ConstructorArgs::InlineRecord(flds) => {
                let t = payload_tag;
                payload_tag = payload_tag.saturating_add(1);
                let names: Vec<String> = flds.iter().map(|f| f.name.as_str().to_owned()).collect();
                for (idx, f) in flds.iter().enumerate() {
                    let atomic = detect_atomic_field(ctx, f);
                    ctx.fields.insert(
                        f.name.as_str().to_owned(),
                        FieldDesc {
                            slot_index: i64::try_from(idx).unwrap_or(0),
                            atomic,
                            unboxed: UnboxedFlag::Boxed,
                            all_fields: names.clone(),
                        },
                    );
                }
                (t, names)
            }
        };
        ctx.ctors.insert(
            c.name.as_str().to_owned(),
            CtorDesc {
                runtime_tag: tag,
                unboxed: ctor_unboxed,
                flavor: CtorFlavor::Adt,
                inline_fields: inline_names,
            },
        );
    }
}

/// Registers extensible constructors (`type _ Effect.t += ...` or `type exn += ...`) in `ctx.ctors`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `ext` - Surface [`TypeExtension`].
pub fn register_type_ext_meta(ctx: &mut LowerCtx<'_>, ext: &TypeExtension) {
    let is_eff = ext.path.name.as_str() == "t"
        && ext
            .path
            .module_path
            .as_ref()
            .is_some_and(|mp| format_mod_path_flat(mp) == "Effect");
    let flavor = if is_eff {
        CtorFlavor::Effect
    } else {
        CtorFlavor::Exn
    };
    for c in &ext.constructors {
        ctx.ctors.insert(
            c.name.as_str().to_owned(),
            CtorDesc {
                runtime_tag: 0,
                unboxed: UnboxedFlag::Boxed,
                flavor,
                inline_fields: Vec::new(),
            },
        );
    }
}

/// Registers a standalone `exception` declaration in `ctx.ctors` and emits its generative identity slot.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `exn` - Surface [`ExceptionDecl`].
///
/// # Returns
/// `!hloml.adt` generative exception descriptor [`SsaVal`].
pub fn register_exception_meta(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    exn: &ExceptionDecl,
) -> SsaVal {
    let inline_fields = match &exn.kind {
        ExceptionDeclKind::Constructor {
            args: ConstructorArgs::InlineRecord(flds),
            ..
        } => {
            let names: Vec<String> = flds.iter().map(|f| f.name.as_str().to_owned()).collect();
            for (idx, f) in flds.iter().enumerate() {
                ctx.fields.insert(
                    f.name.as_str().to_owned(),
                    FieldDesc {
                        slot_index: i64::try_from(idx).unwrap_or(0),
                        atomic: AtomicFieldFlag::Standard,
                        unboxed: UnboxedFlag::Boxed,
                        all_fields: names.clone(),
                    },
                );
            }
            names
        }
        ExceptionDeclKind::Constructor {
            args: ConstructorArgs::Tuple(_),
            ..
        }
        | ExceptionDeclKind::Rebind(_) => Vec::new(),
    };
    ctx.ctors.insert(
        exn.name.as_str().to_owned(),
        CtorDesc {
            runtime_tag: 0,
            unboxed: UnboxedFlag::Boxed,
            flavor: CtorFlavor::Exn,
            inline_fields,
        },
    );
    fb.hloml().make_exn(exn.name.as_str(), &[])
}

/// Registers an `external` declaration and synthesizes its first-class wrapper closure in `ctx.val_env`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `ext` - Surface [`ExternalDecl`].
///
/// # Returns
/// Pair `(bound_name, closure_val)`.
pub fn register_external_meta(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    ext: &ExternalDecl,
) -> (String, SsaVal) {
    let name = value_name_str(&ext.name);
    let prim = ext
        .primitives
        .last()
        .cloned()
        .unwrap_or_else(|| name.clone());
    let noalloc = if attrs_have(&ext.attrs, "noalloc") {
        AttrFlag::Enabled
    } else {
        AttrFlag::Disabled
    };
    let arity = count_surface_arrow_arity(ctx, ext.ty);
    let ret_ty = MlirType::Hloml(HlomlType::Val);
    ctx.externals.insert(
        name.clone(),
        ExternalDesc {
            primitive: prim.clone(),
            noalloc,
            arity,
            ret_ty,
        },
    );
    let stub_sym = ctx.fresh_symbol("ext_wrap");
    let effective_arity = arity.max(1);
    let arg_tys = vec![MlirType::Hloml(HlomlType::Val); effective_arity];
    let mut wrap_fb =
        FunctionBuilder::new(&stub_sym, SymbolVisibility::Private, &arg_tys, &[ret_ty]);
    let call_args: Vec<SsaVal> = if arity == 0 {
        Vec::new()
    } else {
        wrap_fb.entry_args().to_vec()
    };
    let res = wrap_fb
        .hloml()
        .external_call(&prim, noalloc, &call_args, ret_ty);
    wrap_fb.func_return(&[res]);
    ctx.module_builder.add_function(wrap_fb.finish());

    let cl = fb
        .hloml()
        .make_closure(&stub_sym, i64::try_from(effective_arity).unwrap_or(1), &[]);
    ctx.val_env.insert(name.clone(), cl);
    (name, cl)
}

/// Counts arrow parameters on a surface `TypeExprId` for `external` wrapper generation.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `ty_id` - Surface [`TypeExprId`].
///
/// # Returns
/// Arrow parameter count.
fn count_surface_arrow_arity(ctx: &LowerCtx<'_>, mut ty_id: TypeExprId) -> usize {
    let mut count: usize = 0;
    while let Ok(node) = ctx.ast.get(ty_id) {
        match &node.kind {
            TypeExpr::Arrow { codomain, .. } => {
                count = count.saturating_add(1);
                ty_id = *codomain;
            }
            TypeExpr::Poly { body, .. } => ty_id = *body,
            TypeExpr::Any
            | TypeExpr::Var(_)
            | TypeExpr::Tuple(_)
            | TypeExpr::ModArrow { .. }
            | TypeExpr::Constr { .. }
            | TypeExpr::Object { .. }
            | TypeExpr::ClassPath { .. }
            | TypeExpr::Alias { .. }
            | TypeExpr::PolyVariant { .. }
            | TypeExpr::Package(_) => break,
        }
    }
    count
}

/// Splits an unsigned OCaml integer body into `(radix, digits)` (`0x`, `0o`, `0b`, or decimal).
///
/// # Arguments
/// * `body` - Unsigned digit string after sign stripping.
///
/// # Returns
/// Pair `(radix, digits_slice)`.
fn split_int_radix(body: &str) -> (u32, &str) {
    if let Some(h) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        return (16, h);
    }
    if let Some(o) = body.strip_prefix("0o").or_else(|| body.strip_prefix("0O")) {
        return (8, o);
    }
    if let Some(b) = body.strip_prefix("0b").or_else(|| body.strip_prefix("0B")) {
        return (2, b);
    }
    (10, body)
}

/// Parses an OCaml integer literal string (supporting `-`, `+`, `_`, `0x`, `0o`, `0b`) into `i64`.
///
/// # Arguments
/// * `raw` - Surface integer literal text.
///
/// # Returns
/// Parsed `i64` (wrapping on 64-bit bounds).
#[must_use]
pub fn parse_ocaml_int_lit(raw: &str) -> i64 {
    let cleaned: String = raw.chars().filter(|&c| c != '_').collect();
    let (neg, body) = cleaned
        .strip_prefix('-')
        .map_or((false, cleaned.as_str()), |rest| (true, rest));
    let body = body.strip_prefix('+').unwrap_or(body);
    let (radix, digits) = split_int_radix(body);
    let mag = u64::from_str_radix(digits, radix).unwrap_or(0);
    if neg {
        0_i64.wrapping_sub(mag.cast_signed())
    } else {
        mag.cast_signed()
    }
}

/// Parses an OCaml decimal or hexadecimal (`0x1.fp-3`) float literal into `f64`.
///
/// # Arguments
/// * `raw` - Surface float literal text.
///
/// # Returns
/// IEEE-754 `f64` value.
#[must_use]
pub fn parse_ocaml_float_lit(raw: &str) -> f64 {
    let cleaned: String = raw.chars().filter(|&c| c != '_').collect();
    if let Ok(v) = cleaned.parse::<f64>() {
        return v;
    }
    let (neg, rest) = cleaned
        .strip_prefix('-')
        .map_or((false, cleaned.as_str()), |r| (true, r));
    let hex_body = rest
        .strip_prefix("0x")
        .or_else(|| rest.strip_prefix("0X"))
        .unwrap_or(rest);
    let (mant_str, exp_str) = hex_body.split_once(['p', 'P']).unwrap_or((hex_body, "0"));
    let exp: i32 = exp_str.parse().unwrap_or(0);
    let (int_part, frac_part) = mant_str.split_once('.').unwrap_or((mant_str, ""));
    let mut acc = 0.0_f64;
    for ch in int_part.chars() {
        acc = acc.mul_add(16.0, f64::from(ch.to_digit(16).unwrap_or(0)));
    }
    let mut scale = 1.0_f64 / 16.0;
    for ch in frac_part.chars() {
        acc = f64::from(ch.to_digit(16).unwrap_or(0)).mul_add(scale, acc);
        scale /= 16.0;
    }
    let val = acc * 2.0_f64.powi(exp);
    if neg { -val } else { val }
}

/// Lowers a surface [`Constant`] literal into an `hloml` [`SsaVal`].
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `constant` - Surface [`Constant`].
///
/// # Returns
/// Materialized [`SsaVal`].
pub fn lower_constant(fb: &mut FunctionBuilder, constant: &Constant) -> SsaVal {
    let mut hb = fb.hloml();
    match constant {
        Constant::Unit => hb.const_unit(),
        Constant::Bool(BoolLit::False) => hb.const_bool(AttrFlag::Disabled),
        Constant::Bool(BoolLit::True) => hb.const_bool(AttrFlag::Enabled),
        Constant::Char(b) => hb.const_char(*b),
        Constant::String(bytes) => {
            let text = String::from_utf8_lossy(bytes);
            hb.const_string(&text)
        }
        Constant::RawString { body, .. } => hb.const_string(body),
        Constant::Float(text) => hb.const_float(parse_ocaml_float_lit(text)),
        Constant::Int(text, suffix) => {
            let parsed = parse_ocaml_int_lit(text);
            match suffix {
                IntSuffix::Int63 => hb.const_int(OcamlInt63::from_wrapping_i64(parsed).raw()),
                IntSuffix::Int32 => hb.box_int32(i32::try_from(parsed).unwrap_or(0)),
                IntSuffix::Int64 => hb.box_int64(parsed),
                IntSuffix::NativeInt => hb.box_nativeint(parsed),
            }
        }
    }
}

/// Resolves a qualified or unqualified value identifier in `ctx` (projecting module/ivar slots if needed).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `qual` - Qualified [`ValueName`].
/// * `expected_ty` - Expected [`MlirType`] at the reference site.
///
/// # Returns
/// Resolved [`SsaVal`].
pub fn lower_ident_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    qual: &QualIdent<ValueName>,
    expected_ty: MlirType,
) -> SsaVal {
    let key = value_name_str(&qual.name);
    if let Some(mp) = &qual.module_path
        && let Some(mdesc) = resolve_mod_path_val(ctx, fb, mp)
    {
        let pos = mdesc.slot_names.iter().position(|s| s == &key).unwrap_or(0);
        let idx = fb.hloml().const_int(i64::try_from(pos).unwrap_or(0));
        return fb.hloml().unpack_module(mdesc.ssa, idx, expected_ty);
    }
    if qual.module_path.is_none() {
        if let Some(&v) = ctx.val_env.get(&key) {
            return fb.hloml().coerce_to(v, expected_ty);
        }
        if let Some(self_ctx) = &ctx.active_self
            && let Some(&slot) = self_ctx.ivar_slots.get(&key)
        {
            let idx = fb.hloml().const_int(slot);
            return fb
                .hloml()
                .project_field(self_ctx.self_obj, idx, expected_ty);
        }
    }
    let full_key = match &qual.module_path {
        Some(mp) => format!("{}.{key}", format_mod_path_flat(mp)),
        None => key,
    };
    synthesize_builtin_value(ctx, fb, &full_key, expected_ty)
}

/// Synthesizes a first-class closure or runtime global lookup for stdlib primitives (`+`, `Int.max_int`, etc.).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `key` - Qualified or unqualified value/operator name.
/// * `expected_ty` - Expected [`MlirType`].
///
/// # Returns
/// Materialized [`SsaVal`].
pub fn synthesize_builtin_value(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    key: &str,
    expected_ty: MlirType,
) -> SsaVal {
    match key {
        "max_int" | "Int.max_int" => {
            let v = fb.hloml().const_int(OcamlInt63::MAX);
            return fb.hloml().coerce_to(v, expected_ty);
        }
        "min_int" | "Int.min_int" => {
            let v = fb.hloml().const_int(OcamlInt63::MIN);
            return fb.hloml().coerce_to(v, expected_ty);
        }
        "infinity" | "Float.infinity" => {
            let v = fb.hloml().const_float(f64::INFINITY);
            return fb.hloml().coerce_to(v, expected_ty);
        }
        "neg_infinity" | "Float.neg_infinity" => {
            let v = fb.hloml().const_float(f64::NEG_INFINITY);
            return fb.hloml().coerce_to(v, expected_ty);
        }
        "nan" | "Float.nan" => {
            let v = fb.hloml().const_float(f64::NAN);
            return fb.hloml().coerce_to(v, expected_ty);
        }
        _ => {}
    }
    if expected_ty == MlirType::Hloml(HlomlType::Closure) {
        let sym = ctx.fresh_symbol("prim_fn");
        let v_ty = MlirType::Hloml(HlomlType::Val);
        let mut pfb = FunctionBuilder::new(&sym, SymbolVisibility::Private, &[v_ty], &[v_ty]);
        let p0 = pfb
            .entry_args()
            .first()
            .copied()
            .unwrap_or(SsaVal { id: 0, ty: v_ty });
        let out = pfb.hloml().external_call(
            &format!("olang_prim_{}", sanitize_symbol(key)),
            AttrFlag::Disabled,
            &[p0],
            v_ty,
        );
        pfb.func_return(&[out]);
        ctx.module_builder.add_function(pfb.finish());
        return fb.hloml().make_closure(&sym, 1, &[]);
    }
    fb.hloml().external_call(
        &format!("olang_global_{}", sanitize_symbol(key)),
        AttrFlag::Disabled,
        &[],
        expected_ty,
    )
}

/// Lowers short-circuit boolean `&&` or `||` via CFG blocks.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `kind` - [`ShortCircuitKind`] (`LogicalAnd` or `LogicalOr`).
/// * `lhs_id` - Left operand [`ExprId`].
/// * `rhs_id` - Right operand [`ExprId`].
///
/// # Returns
/// `!hloml.bool` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn lower_short_circuit_bool(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    kind: ShortCircuitKind,
    lhs_id: ExprId,
    rhs_id: ExprId,
) -> OlangResult<SsaVal> {
    let lhs_val = lower_expr(ctx, fb, lhs_id)?;
    let lhs_bool = fb
        .hloml()
        .coerce_to(lhs_val, MlirType::Hloml(HlomlType::Bool));
    let pred_i1 = fb.hloml().bool_to_i1(lhs_bool);
    let (rhs_blk, _) = fb.create_block(&[]);
    let (short_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[MlirType::Hloml(HlomlType::Bool)]);

    let short_flag = match kind {
        ShortCircuitKind::LogicalAnd => {
            fb.cf_cond_br(pred_i1, rhs_blk, &[], short_blk, &[]);
            AttrFlag::Disabled
        }
        ShortCircuitKind::LogicalOr => {
            fb.cf_cond_br(pred_i1, short_blk, &[], rhs_blk, &[]);
            AttrFlag::Enabled
        }
    };

    fb.switch_to_block(short_blk)?;
    let short_const = fb.hloml().const_bool(short_flag);
    fb.cf_br(join_blk, &[short_const]);

    fb.switch_to_block(rhs_blk)?;
    let rhs_val = lower_expr(ctx, fb, rhs_id)?;
    let rhs_bool = fb
        .hloml()
        .coerce_to(rhs_val, MlirType::Hloml(HlomlType::Bool));
    fb.cf_br(join_blk, &[rhs_bool]);

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(lhs_bool))
}

/// Attempts to lower built-in OCaml 5.5.2 operators and stdlib intrinsics directly into `hloml` ops.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `func_id` - Callee [`ExprId`].
/// * `args` - Call-site [`CallArg`] slice.
/// * `res_ty` - Expected result [`MlirType`].
///
/// # Returns
/// `Ok(Some(val))` if handled as an intrinsic `hloml` operation, or `Ok(None)` for general call lowering.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub fn try_lower_builtin_call(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    func_id: ExprId,
    args: &[CallArg],
    res_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    let Expr::Ident(qual) = &ctx.ast.get(func_id)?.kind.clone() else {
        return Ok(None);
    };
    let name = value_name_str(&qual.name);
    let mod_prefix = qual.module_path.as_ref().map(format_mod_path_flat);

    if mod_prefix.is_none()
        && let Some(ext) = ctx.externals.get(&name).cloned()
        && args.len() == ext.arity
    {
        let mut eval_args = Vec::with_capacity(args.len());
        for a in args {
            eval_args.push(lower_expr(ctx, fb, a.expr)?);
        }
        return Ok(Some(fb.hloml().external_call(
            &ext.primitive,
            ext.noalloc,
            &eval_args,
            res_ty,
        )));
    }

    if mod_prefix.is_none() && !ctx.val_env.contains_key(&name) {
        if let [a0, a1] = args {
            if name == "&&" {
                return lower_short_circuit_bool(
                    ctx,
                    fb,
                    ShortCircuitKind::LogicalAnd,
                    a0.expr,
                    a1.expr,
                )
                .map(Some);
            }
            if name == "||" || name == "or" {
                return lower_short_circuit_bool(
                    ctx,
                    fb,
                    ShortCircuitKind::LogicalOr,
                    a0.expr,
                    a1.expr,
                )
                .map(Some);
            }
            if let Some(res) = try_lower_binary_op(ctx, fb, &name, a0.expr, a1.expr, res_ty)? {
                return Ok(Some(res));
            }
        }
        if let [a0] = args
            && let Some(res) = try_lower_unary_op(ctx, fb, &name, a0.expr, res_ty)?
        {
            return Ok(Some(res));
        }
    }

    if let Some(prefix) = &mod_prefix {
        let root = prefix.split('.').next().unwrap_or(prefix);
        if !ctx.mod_env.contains_key(root) && !ctx.val_env.contains_key(root) {
            return try_lower_qualified_intrinsic(ctx, fb, prefix, &name, args, res_ty);
        }
    }
    Ok(None)
}

/// Lowers core binary arithmetic, bitwise, comparison, ref `:=`, and pipe `|>` / `@@` operators.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op` - Operator name.
/// * `lhs_id` - Left [`ExprId`].
/// * `rhs_id` - Right [`ExprId`].
/// * `res_ty` - Expected result [`MlirType`].
///
/// # Returns
/// Optional lowered [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn try_lower_binary_op(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    op: &str,
    lhs_id: ExprId,
    rhs_id: ExprId,
    res_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    let int_op = match op {
        "+" => Some(HlomlIntBinOp::Add),
        "-" => Some(HlomlIntBinOp::Sub),
        "*" => Some(HlomlIntBinOp::Mul),
        "/" => Some(HlomlIntBinOp::Div),
        "mod" => Some(HlomlIntBinOp::Rem),
        "land" => Some(HlomlIntBinOp::And),
        "lor" => Some(HlomlIntBinOp::Or),
        "lxor" => Some(HlomlIntBinOp::Xor),
        "lsl" => Some(HlomlIntBinOp::Shl),
        "lsr" => Some(HlomlIntBinOp::Lshr),
        "asr" => Some(HlomlIntBinOp::Ashr),
        _ => None,
    };
    if let Some(iop) = int_op {
        let l = lower_expr(ctx, fb, lhs_id)?;
        let r = lower_expr(ctx, fb, rhs_id)?;
        return Ok(Some(fb.hloml().int_binop(iop, l, r)));
    }
    let float_op = match op {
        "+." => Some(HlomlFloatBinOp::Add),
        "-." => Some(HlomlFloatBinOp::Sub),
        "*." => Some(HlomlFloatBinOp::Mul),
        "/." => Some(HlomlFloatBinOp::Div),
        _ => None,
    };
    if let Some(fop) = float_op {
        let l = lower_expr(ctx, fb, lhs_id)?;
        let r = lower_expr(ctx, fb, rhs_id)?;
        return Ok(Some(fb.hloml().float_binop(fop, l, r)));
    }
    let cmp_pred = match op {
        "=" => Some(HlomlCmpPred::StructEq),
        "<>" => Some(HlomlCmpPred::StructNe),
        "==" => Some(HlomlCmpPred::PhysEq),
        "!=" => Some(HlomlCmpPred::PhysNe),
        "<" => Some(HlomlCmpPred::Lt),
        "<=" => Some(HlomlCmpPred::Le),
        ">" => Some(HlomlCmpPred::Gt),
        ">=" => Some(HlomlCmpPred::Ge),
        _ => None,
    };
    if let Some(pred) = cmp_pred {
        let l = lower_expr(ctx, fb, lhs_id)?;
        let r = lower_expr(ctx, fb, rhs_id)?;
        return Ok(Some(fb.hloml().cmp(pred, l, r)));
    }
    match op {
        ":=" => {
            let cell = lower_expr(ctx, fb, lhs_id)?;
            let val = lower_expr(ctx, fb, rhs_id)?;
            let zero = fb.hloml().const_int(0);
            Ok(Some(fb.hloml().mutate_field(cell, zero, val)))
        }
        "|>" => {
            let v = lower_expr(ctx, fb, lhs_id)?;
            let f = lower_expr(ctx, fb, rhs_id)?;
            Ok(Some(fb.hloml().apply(f, &[v], res_ty)))
        }
        "@@" => {
            let f = lower_expr(ctx, fb, lhs_id)?;
            let v = lower_expr(ctx, fb, rhs_id)?;
            Ok(Some(fb.hloml().apply(f, &[v], res_ty)))
        }
        _ => Ok(None),
    }
}

/// Lowers unary operators (`~-`, `-`, `lnot`, `~-.`, `-.`, `not`, `ref`, `!`, `raise`, `raise_notrace`).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op` - Unary operator or function name.
/// * `arg_id` - Operand [`ExprId`].
/// * `res_ty` - Expected result [`MlirType`].
///
/// # Returns
/// Optional lowered [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn try_lower_unary_op(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    op: &str,
    arg_id: ExprId,
    res_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    match op {
        "~-" | "-" => {
            let v = lower_expr(ctx, fb, arg_id)?;
            Ok(Some(fb.hloml().int_neg(v)))
        }
        "lnot" => {
            let v = lower_expr(ctx, fb, arg_id)?;
            let m1 = fb.hloml().const_int(-1);
            Ok(Some(fb.hloml().int_binop(HlomlIntBinOp::Xor, v, m1)))
        }
        "~-." | "-." => {
            let v = lower_expr(ctx, fb, arg_id)?;
            Ok(Some(fb.hloml().float_neg(v)))
        }
        "not" => {
            let v = lower_expr(ctx, fb, arg_id)?;
            let f_val = fb.hloml().const_bool(AttrFlag::Disabled);
            Ok(Some(fb.hloml().cmp(HlomlCmpPred::StructEq, v, f_val)))
        }
        "ref" => {
            let v = lower_expr(ctx, fb, arg_id)?;
            Ok(Some(fb.hloml().construct_record(&[v])))
        }
        "!" => {
            let cell = lower_expr(ctx, fb, arg_id)?;
            let zero = fb.hloml().const_int(0);
            Ok(Some(fb.hloml().project_field(cell, zero, res_ty)))
        }
        "raise" | "raise_notrace" => {
            let exn = lower_expr(ctx, fb, arg_id)?;
            Ok(Some(fb.hloml().raise(exn, res_ty)))
        }
        _ => Ok(None),
    }
}

/// Lowers OCaml 5 `Effect`, `Domain`, `Atomic`, `Atomic.Loc`, `Lazy`, `Array`, and `Iarray` module intrinsics.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `prefix` - Dotted module prefix (`"Effect"`, `"Effect.Deep"`, `"Atomic.Loc"`).
/// * `name` - Function name.
/// * `args` - Call arguments.
/// * `res_ty` - Result [`MlirType`].
///
/// # Returns
/// Optional lowered [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn try_lower_qualified_intrinsic(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    prefix: &str,
    name: &str,
    args: &[CallArg],
    res_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    let mut vals = Vec::with_capacity(args.len());
    for a in args {
        vals.push(lower_expr(ctx, fb, a.expr)?);
    }
    let cl_ty = MlirType::Hloml(HlomlType::Closure);
    if let ("Effect.Deep", "match_with", [body_fn, body_arg, hrec]) =
        (prefix, name, vals.as_slice())
    {
        let c0 = fb.hloml().const_int(0);
        let c1 = fb.hloml().const_int(1);
        let c2 = fb.hloml().const_int(2);
        let rc = fb.hloml().project_field(*hrec, c0, cl_ty);
        let xc = fb.hloml().project_field(*hrec, c1, cl_ty);
        let ec = fb.hloml().project_field(*hrec, c2, cl_ty);
        return Ok(Some(
            fb.hloml()
                .match_with_deep(*body_fn, *body_arg, rc, xc, ec, res_ty),
        ));
    }
    if let ("Effect.Shallow", "continue_with", [cont, rval, hrec]) = (prefix, name, vals.as_slice())
    {
        let c0 = fb.hloml().const_int(0);
        let c1 = fb.hloml().const_int(1);
        let c2 = fb.hloml().const_int(2);
        let rc = fb.hloml().project_field(*hrec, c0, cl_ty);
        let xc = fb.hloml().project_field(*hrec, c1, cl_ty);
        let ec = fb.hloml().project_field(*hrec, c2, cl_ty);
        return Ok(Some(
            fb.hloml()
                .continue_with_shallow(*cont, *rval, rc, xc, ec, res_ty),
        ));
    }
    let mut hb = fb.hloml();
    let res = match (prefix, name, vals.as_slice()) {
        ("Effect", "perform", [eff]) => Some(hb.perform(*eff, res_ty)),
        ("Effect.Deep", "continue", [k, v]) => Some(hb.continue_deep(*k, *v, res_ty)),
        ("Effect.Deep", "discontinue", [k, ex]) => Some(hb.discontinue_deep(*k, *ex, res_ty)),
        ("Effect.Shallow", "fiber", [cl]) => Some(hb.fiber_shallow(*cl)),
        ("Domain", "spawn", [cl]) => Some(hb.domain_spawn(*cl)),
        ("Domain", "join", [d]) => Some(hb.domain_join(*d, res_ty)),
        ("Domain.DLS", "get", [k]) => Some(hb.dls_get(*k, res_ty)),
        ("Domain.DLS", "set", [k, v]) => Some(hb.dls_set(*k, *v)),
        ("Atomic", "make", [v]) => Some(hb.atomic_make(*v)),
        ("Atomic", "get", [c]) => Some(hb.atomic_get(*c, res_ty)),
        ("Atomic", "set", [c, v]) => Some(hb.atomic_set(*c, *v)),
        ("Atomic", "exchange", [c, v]) => Some(hb.atomic_exchange(*c, *v, res_ty)),
        ("Atomic", "compare_and_set", [c, e, d]) => Some(hb.atomic_cas(*c, *e, *d)),
        ("Atomic", "fetch_and_add", [c, d]) => Some(hb.atomic_fetch_add(*c, *d)),
        ("Atomic.Loc", "get", [l]) => Some(hb.atomic_loc_get(*l, res_ty)),
        ("Atomic.Loc", "set", [l, v]) => Some(hb.atomic_loc_set(*l, *v)),
        ("Atomic.Loc", "exchange", [l, v]) => Some(hb.atomic_loc_exchange(*l, *v, res_ty)),
        ("Atomic.Loc", "compare_and_set", [l, e, d]) => Some(hb.atomic_loc_cas(*l, *e, *d)),
        ("Atomic.Loc", "fetch_and_add", [l, d]) => Some(hb.atomic_loc_faa(*l, *d)),
        ("Lazy", "force", [lz]) => Some(hb.force_lazy(*lz, res_ty)),
        ("Array" | "Iarray", "length", [arr]) => Some(hb.array_len(*arr)),
        ("Array" | "Iarray", "get", [arr, i]) => Some(hb.array_get(*arr, *i, res_ty)),
        ("Array", "set", [arr, i, v]) => Some(hb.array_set(*arr, *i, *v)),
        _ => None,
    };
    Ok(res)
}

/// Formats a [`ModPath`] as a dotted string (`"Effect.Deep"`).
///
/// # Arguments
/// * `mp` - Surface [`ModPath`].
///
/// # Returns
/// Dotted path string.
#[must_use]
pub fn format_mod_path_flat(mp: &ModPath) -> String {
    match mp {
        ModPath::Ident(u) => u.as_str().to_owned(),
        ModPath::Dot(base, sub) => format!("{}.{}", format_mod_path_flat(base), sub.as_str()),
        ModPath::Apply(f, a) => format!("{}({})", format_mod_path_flat(f), format_mod_path_flat(a)),
    }
}

/// Lowers any surface [`ExprId`] into an `hloml` [`SsaVal`].
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `expr_id` - Surface [`ExprId`].
///
/// # Returns
/// Produced [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub fn lower_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    expr_id: ExprId,
) -> OlangResult<SsaVal> {
    let expected_ty = ctx.expr_mlir_type(expr_id);
    let node = ctx.ast.get(expr_id)?.clone();
    let val = match &node.kind {
        Expr::Constant(c) => lower_constant(fb, c),
        Expr::Ident(q) => lower_ident_expr(ctx, fb, q, expected_ty),
        Expr::Let {
            rec_flag,
            bindings,
            body,
        } => lower_scoped_let_expr(ctx, fb, *rec_flag, bindings, *body)?,
        Expr::LetOp {
            let_op,
            first,
            ands,
            body,
        } => lower_let_op_expr(ctx, fb, let_op, first, ands, *body, expected_ty)?,
        Expr::LetLocalItem { item, body } => lower_let_local_item(ctx, fb, item, *body)?,
        Expr::Function(fexpr) => lower_function_expr(ctx, fb, fexpr, expected_ty)?,
        Expr::Apply { func, args } => apply_expression(ctx, fb, *func, args, expected_ty)?,
        Expr::Match { scrutinee, arms } => {
            lower_match_expr(ctx, fb, *scrutinee, arms, expected_ty, node.span)?
        }
        Expr::Try { body, arms } => lower_try_expr(ctx, fb, *body, arms, expected_ty, node.span)?,
        Expr::Tuple(items) => {
            let mut vals = Vec::with_capacity(items.len());
            for (_, item_id) in items {
                vals.push(lower_expr(ctx, fb, *item_id)?);
            }
            fb.hloml().construct_tuple(&vals)
        }
        Expr::Construct { ctor, arg } => lower_construct_expr(ctx, fb, ctor, *arg, expected_ty)?,
        Expr::PolyVariant { tag, arg } => {
            let payload = match arg {
                Some(aid) => Some(lower_expr(ctx, fb, *aid)?),
                None => None,
            };
            let h = fb.hloml().const_int(compute_tag_hash_i64(tag.as_str()));
            fb.hloml().poly_var_make(h, payload)
        }
        Expr::Record { base, fields } => lower_record_expr(ctx, fb, *base, fields)?,
        Expr::Field { base, field } => {
            lower_field_proj_expr(ctx, fb, *base, &field.name, expected_ty)?
        }
        Expr::SetField { base, field, value } => {
            lower_field_set_expr(ctx, fb, *base, &field.name, *value)?
        }
        Expr::Index {
            bracket,
            base,
            indices,
            assign,
            ..
        } => lower_index_expr(ctx, fb, *bracket, *base, indices, *assign, expected_ty)?,
        Expr::AtomicLoc { base, field } => lower_atomic_loc_expr(ctx, fb, *base, &field.name)?,
        Expr::Array { kind, elems } => lower_array_expr(ctx, fb, *kind, elems, expected_ty)?,
        Expr::IfThenElse {
            cond,
            then_br,
            else_br,
        } => lower_if_expr(ctx, fb, *cond, *then_br, *else_br, expected_ty)?,
        Expr::Sequence { first, second } => {
            let _ = lower_expr(ctx, fb, *first)?;
            lower_expr(ctx, fb, *second)?
        }
        Expr::While { cond, body } => lower_while_expr(ctx, fb, *cond, *body)?,
        Expr::For {
            var,
            start,
            dir,
            finish,
            body,
        } => lower_for_expr(ctx, fb, var.as_ref(), *start, *dir, *finish, *body)?,
        Expr::Constraint { expr, .. }
        | Expr::Coerce { expr, .. }
        | Expr::Attributed { expr, .. } => lower_expr(ctx, fb, *expr)?,
        Expr::SendMethod { recv, method_name } => {
            lower_send_method(ctx, fb, *recv, method_name.as_str(), expected_ty)?
        }
        Expr::NewInstance(q) => lower_new_instance(ctx, fb, q, expected_ty)?,
        Expr::SetInstVar { name, value } => lower_set_inst_var(ctx, fb, name.as_str(), *value)?,
        Expr::CloneObject(updates) => lower_clone_object(ctx, fb, updates)?,
        Expr::ImmediateObject(obody) => lower_immediate_object(ctx, fb, obody)?,
        Expr::PackModule { expr, .. } => lower_mod_expr(ctx, fb, *expr)?.ssa,
        Expr::Assert(cond) => lower_assert_expr(ctx, fb, *cond, node.span)?,
        Expr::Lazy(inner) => {
            let thunk = lift_zero_arg_thunk(ctx, fb, *inner)?;
            fb.hloml().make_lazy(thunk)
        }
        Expr::Extension { name, payload } => {
            lower_extension_expr(ctx, fb, name.as_str(), payload, expected_ty)?
        }
    };
    Ok(fb.hloml().coerce_to(val, expected_ty))
}

/// Lowers `let [rec] bindings in body` while restoring the enclosing scope afterwards.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `rec_flag` - [`olang_syntax::ast::RecFlag`].
/// * `bindings` - [`olang_syntax::ast::LetBinding`] slice.
/// * `body` - Scoped body [`ExprId`].
///
/// # Returns
/// Evaluated body [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lowering failure.
fn lower_scoped_let_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    rec_flag: olang_syntax::ast::RecFlag,
    bindings: &[olang_syntax::ast::LetBinding],
    body: ExprId,
) -> OlangResult<SsaVal> {
    let saved = ctx.val_env.clone();
    let saved_m = ctx.mod_env.clone();
    let saved_p = ctx.fn_params.clone();
    let _ = lower_let_group(ctx, fb, rec_flag, bindings)?;
    let out = lower_expr(ctx, fb, body)?;
    ctx.val_env = saved;
    ctx.mod_env = saved_m;
    ctx.fn_params = saved_p;
    Ok(out)
}

/// Lowers OCaml 5.4 `[%atomic.loc base.field]` into `hloml.atomic_field_loc`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `base` - Record [`ExprId`].
/// * `field` - Field [`LowerIdent`].
///
/// # Returns
/// `!hloml.atomic_loc` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn lower_atomic_loc_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    base: ExprId,
    field: &LowerIdent,
) -> OlangResult<SsaVal> {
    let rec_val = lower_expr(ctx, fb, base)?;
    let slot = ctx.fields.get(field.as_str()).map_or(0, |f| f.slot_index);
    let idx = fb.hloml().const_int(slot);
    Ok(fb.hloml().atomic_field_loc(rec_val, idx))
}

/// Lowers uninterpreted `[%name payload]` extension nodes via `hloml.external_call`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `name` - Extension identifier.
/// * `payload` - [`AttrPayload`].
/// * `expected_ty` - Expected [`MlirType`].
///
/// # Returns
/// External call [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on payload lowering failure.
fn lower_extension_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    name: &str,
    payload: &AttrPayload,
    expected_ty: MlirType,
) -> OlangResult<SsaVal> {
    let mut ext_args = Vec::new();
    if let AttrPayload::Expr(eid) = payload {
        ext_args.push(lower_expr(ctx, fb, *eid)?);
    }
    Ok(fb.hloml().external_call(
        &format!("olang_ext_{}", sanitize_symbol(name)),
        AttrFlag::Disabled,
        &ext_args,
        expected_ty,
    ))
}

/// Resolves a binding operator (`let*`, `and+`) from `ctx.val_env` or synthesizes a primitive closure.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op_name` - Operator identifier.
/// * `cl_ty` - Closure [`MlirType`].
///
/// # Returns
/// Operator closure [`SsaVal`].
fn resolve_letop_closure(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    op_name: &str,
    cl_ty: MlirType,
) -> SsaVal {
    if let Some(&v) = ctx.val_env.get(op_name) {
        return v;
    }
    synthesize_builtin_value(ctx, fb, op_name, cl_ty)
}

/// Lowers `let*` / `and+` binding operator expressions by desugaring into operator applications.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `let_op` - Leading operator name (`"let*"`).
/// * `first` - First [`olang_syntax::ast::LetOpBinding`].
/// * `ands` - Additional `(and_op, LetOpBinding)` pairs.
/// * `body` - Continuation [`ExprId`].
/// * `res_ty` - Expected result [`MlirType`].
///
/// # Returns
/// Lowered [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn lower_let_op_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    let_op: &str,
    first: &olang_syntax::ast::LetOpBinding,
    ands: &[(String, olang_syntax::ast::LetOpBinding)],
    body: ExprId,
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let mut acc = lower_expr(ctx, fb, first.expr)?;
    let mut pats = vec![first.pat];
    let cl_ty = MlirType::Hloml(HlomlType::Closure);
    for (and_op, clause) in ands {
        let rhs = lower_expr(ctx, fb, clause.expr)?;
        let prod_fn = resolve_letop_closure(ctx, fb, and_op, cl_ty);
        acc = fb
            .hloml()
            .apply(prod_fn, &[acc, rhs], MlirType::Hloml(HlomlType::Tuple));
        pats.push(clause.pat);
    }
    let mut bound = BTreeSet::new();
    for &p in &pats {
        collect_pattern_vars(ctx.ast, p, &mut bound)?;
    }
    let free_names = collect_free_vars_expr(ctx.ast, body, &bound)?;
    let mut cap_names = Vec::new();
    let mut cap_vals = Vec::new();
    for name in free_names {
        if let Some(&v) = ctx.val_env.get(&name) {
            cap_names.push(name);
            cap_vals.push(v);
        }
    }
    let saved = ctx.val_env.clone();
    let saved_m = ctx.mod_env.clone();
    let cont_sym = ctx.fresh_symbol("letop_k");
    let v_ty = MlirType::Hloml(HlomlType::Val);
    let mut arg_tys: Vec<MlirType> = cap_vals.iter().map(|v| v.ty).collect();
    arg_tys.push(v_ty);
    let mut kfb = FunctionBuilder::new(&cont_sym, SymbolVisibility::Private, &arg_tys, &[res_ty]);
    ctx.val_env.clear();
    ctx.mod_env.clear();
    for (cname, &cv) in cap_names.iter().zip(kfb.entry_args().iter()) {
        ctx.val_env.insert(cname.clone(), cv);
    }
    let param_val = kfb
        .entry_args()
        .last()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: v_ty });
    let span = ctx.ast.get(body)?.span;
    bind_letop_pats(ctx, &mut kfb, &pats, param_val, span)?;
    let body_out = lower_expr(ctx, &mut kfb, body)?;
    let coerced = kfb.hloml().coerce_to(body_out, res_ty);
    kfb.func_return(&[coerced]);
    ctx.module_builder.add_function(kfb.finish());
    ctx.val_env = saved;
    ctx.mod_env = saved_m;

    let k_cl = fb.hloml().make_closure(&cont_sym, 1, &cap_vals);
    let op_cl = resolve_letop_closure(ctx, fb, let_op, cl_ty);
    Ok(fb.hloml().apply(op_cl, &[acc, k_cl], res_ty))
}

/// Destructures single or `and*`-nested tuple patterns inside a `let*` continuation.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Continuation [`FunctionBuilder`].
/// * `pats` - Ordered [`PatId`]s from `let*` and `and*`.
/// * `val` - Argument [`SsaVal`].
/// * `span` - Source [`SourceSpan`] for refutable fallback.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn bind_letop_pats(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    pats: &[PatId],
    val: SsaVal,
    span: SourceSpan,
) -> OlangResult<()> {
    let mut cur = val;
    for (idx, &pat_id) in pats.iter().enumerate().rev() {
        if idx == 0 {
            bind_irrefutable_pattern(ctx, fb, pat_id, cur, span)?;
        } else {
            let tup = fb.hloml().coerce_to(cur, MlirType::Hloml(HlomlType::Tuple));
            let c0 = fb.hloml().const_int(0);
            let c1 = fb.hloml().const_int(1);
            let rhs = fb
                .hloml()
                .project_field(tup, c1, MlirType::Hloml(HlomlType::Val));
            bind_irrefutable_pattern(ctx, fb, pat_id, rhs, span)?;
            cur = fb
                .hloml()
                .project_field(tup, c0, MlirType::Hloml(HlomlType::Val));
        }
    }
    Ok(())
}

/// Lowers ADT, list `[]`/`::`, `[@@unboxed]`, exception, and effect constructor applications.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `ctor` - [`ConstructorHead`].
/// * `arg` - Optional payload [`ExprId`].
/// * `expected_ty` - Expected [`MlirType`].
///
/// # Returns
/// Constructed [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn lower_construct_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    ctor: &ConstructorHead<ExprId>,
    arg: Option<ExprId>,
    expected_ty: MlirType,
) -> OlangResult<SsaVal> {
    match ctor {
        ConstructorHead::Nil => {
            let tag = fb.hloml().const_int(0);
            Ok(fb.hloml().construct_adt(tag, &[]))
        }
        ConstructorHead::Cons(hd_id, tl_id) => {
            let hd = lower_expr(ctx, fb, *hd_id)?;
            let tl = lower_expr(ctx, fb, *tl_id)?;
            let tag = fb.hloml().const_int(0);
            Ok(fb.hloml().construct_adt(tag, &[hd, tl]))
        }
        ConstructorHead::Named(qual) => {
            let cname = qual.name.as_str();
            let desc = ctx.ctors.get(cname).cloned();
            let payload_vals = collect_ctor_arg_vals(ctx, fb, arg, desc.as_ref())?;
            if let Some(d) = &desc {
                if let Some(&sole) = payload_vals.first()
                    && d.unboxed == UnboxedFlag::Unboxed
                {
                    return Ok(fb.hloml().coerce_to(sole, expected_ty));
                }
                return match d.flavor {
                    CtorFlavor::Effect => Ok(fb.hloml().effect_new(cname, &payload_vals)),
                    CtorFlavor::Exn => Ok(fb.hloml().make_exn(cname, &payload_vals)),
                    CtorFlavor::Adt => {
                        let tag = fb.hloml().const_int(d.runtime_tag);
                        Ok(fb.hloml().construct_adt(tag, &payload_vals))
                    }
                };
            }
            let tag = fb.hloml().const_int(0);
            Ok(fb.hloml().construct_adt(tag, &payload_vals))
        }
    }
}

/// Evaluates constructor payload arguments (flattening inline records and multi-arg tuples).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `arg` - Optional payload [`ExprId`].
/// * `desc` - Optional [`CtorDesc`].
///
/// # Returns
/// Evaluated payload [`SsaVal`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn collect_ctor_arg_vals(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    arg: Option<ExprId>,
    desc: Option<&CtorDesc>,
) -> OlangResult<Vec<SsaVal>> {
    let Some(aid) = arg else {
        return Ok(Vec::new());
    };
    let arg_kind = ctx.ast.get(aid)?.kind.clone();
    if let Some(d) = desc
        && !d.inline_fields.is_empty()
        && let Expr::Record { fields, .. } = &arg_kind
    {
        return evaluate_ordered_record_fields(ctx, fb, &d.inline_fields, fields);
    }
    if let Expr::Tuple(items) = &arg_kind
        && items.iter().all(|(lbl, _)| lbl.is_none())
    {
        let mut vals = Vec::with_capacity(items.len());
        for (_, sub_id) in items {
            vals.push(lower_expr(ctx, fb, *sub_id)?);
        }
        return Ok(vals);
    }
    Ok(vec![lower_expr(ctx, fb, aid)?])
}

/// Evaluates record field initializers in left-to-right source order, then permutes into canonical slot order.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `canonical_names` - Ordered slot names from the type declaration.
/// * `fields` - Surface [`RecordExprField`]s.
///
/// # Returns
/// Canonical slot-ordered [`SsaVal`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn evaluate_ordered_record_fields(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    canonical_names: &[String],
    fields: &[RecordExprField],
) -> OlangResult<Vec<SsaVal>> {
    let unit_fallback = fb.hloml().const_unit();
    let mut evaluated = BTreeMap::new();
    for rf in fields {
        let fname = rf.field.name.as_str().to_owned();
        let val = match rf.value {
            Some(eid) => lower_expr(ctx, fb, eid)?,
            None => ctx.val_env.get(&fname).copied().unwrap_or(unit_fallback),
        };
        evaluated.insert(fname, val);
    }
    if canonical_names.is_empty() {
        return Ok(evaluated.into_values().collect());
    }
    let mut slots = Vec::with_capacity(canonical_names.len());
    for cname in canonical_names {
        let v = evaluated.get(cname).copied().unwrap_or(unit_fallback);
        slots.push(v);
    }
    Ok(slots)
}

/// Lowers `{ f = v }` record construction (with `[@@unboxed]` erasure) and `{ base with f = v }` updates.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `base` - Optional base record [`ExprId`].
/// * `fields` - Surface [`RecordExprField`] slice.
///
/// # Returns
/// Record (or erased `[@@unboxed]` scalar) [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn lower_record_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    base: Option<ExprId>,
    fields: &[RecordExprField],
) -> OlangResult<SsaVal> {
    let first_desc = fields
        .first()
        .and_then(|rf| ctx.fields.get(rf.field.name.as_str()).cloned());
    if let Some(base_id) = base {
        let base_val = lower_expr(ctx, fb, base_id)?;
        let unit_fallback = fb.hloml().const_unit();
        let mut indices = Vec::with_capacity(fields.len());
        let mut updates = Vec::with_capacity(fields.len());
        for rf in fields {
            let fname = rf.field.name.as_str();
            let slot = ctx.fields.get(fname).map_or(0, |d| d.slot_index);
            let val = match rf.value {
                Some(eid) => lower_expr(ctx, fb, eid)?,
                None => ctx.val_env.get(fname).copied().unwrap_or(unit_fallback),
            };
            indices.push(slot);
            updates.push(val);
        }
        return Ok(fb.hloml().record_with_update(base_val, &indices, &updates));
    }
    let canonical = first_desc
        .as_ref()
        .map_or_else(Vec::new, |d| d.all_fields.clone());
    let slot_vals = evaluate_ordered_record_fields(ctx, fb, &canonical, fields)?;
    if let Some(&sole) = slot_vals.first()
        && first_desc.is_some_and(|d| d.unboxed == UnboxedFlag::Unboxed)
    {
        return Ok(sole);
    }
    Ok(fb.hloml().construct_record(&slot_vals))
}

/// Lowers `base.field` projection (`atomic_loc_get` on 5.4 `[@atomic]` fields, pass-through on `[@@unboxed]`).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `base` - Base record [`ExprId`].
/// * `field` - Field [`LowerIdent`].
/// * `res_ty` - Projected [`MlirType`].
///
/// # Returns
/// Projected field [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn lower_field_proj_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    base: ExprId,
    field: &LowerIdent,
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let rec_val = lower_expr(ctx, fb, base)?;
    if let Some(desc) = ctx.fields.get(field.as_str()).cloned() {
        if desc.unboxed == UnboxedFlag::Unboxed {
            return Ok(fb.hloml().coerce_to(rec_val, res_ty));
        }
        let idx = fb.hloml().const_int(desc.slot_index);
        if desc.atomic == AtomicFieldFlag::Atomic {
            let loc = fb.hloml().atomic_field_loc(rec_val, idx);
            return Ok(fb.hloml().atomic_loc_get(loc, res_ty));
        }
        return Ok(fb.hloml().project_field(rec_val, idx, res_ty));
    }
    let zero = fb.hloml().const_int(0);
    Ok(fb.hloml().project_field(rec_val, zero, res_ty))
}

/// Lowers `base.field <- value`, using `atomic_field_loc` + `atomic_loc_set` on 5.4 `[@atomic]` fields.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `base` - Base record [`ExprId`].
/// * `field` - Field [`LowerIdent`].
/// * `value` - Assigned [`ExprId`].
///
/// # Returns
/// `!hloml.unit` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn lower_field_set_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    base: ExprId,
    field: &LowerIdent,
    value: ExprId,
) -> OlangResult<SsaVal> {
    let rec_val = lower_expr(ctx, fb, base)?;
    let rhs_val = lower_expr(ctx, fb, value)?;
    let desc = ctx.fields.get(field.as_str()).cloned();
    let idx = fb
        .hloml()
        .const_int(desc.as_ref().map_or(0, |d| d.slot_index));
    if desc.is_some_and(|d| d.atomic == AtomicFieldFlag::Atomic) {
        let loc = fb.hloml().atomic_field_loc(rec_val, idx);
        return Ok(fb.hloml().atomic_loc_set(loc, rhs_val));
    }
    Ok(fb.hloml().mutate_field(rec_val, idx, rhs_val))
}

/// Lowers `a.(i)` / `s.[i]` / `ba.{i, j}` indexing and `<-` indexed assignments.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `bracket` - [`IndexBracket`] delimiter.
/// * `base` - Container [`ExprId`].
/// * `indices` - Index [`ExprId`] slice.
/// * `assign` - Optional assigned [`ExprId`].
/// * `res_ty` - Expected result [`MlirType`].
///
/// # Returns
/// Element or `!hloml.unit` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn lower_index_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    bracket: IndexBracket,
    base: ExprId,
    indices: &[ExprId],
    assign: Option<ExprId>,
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let container = lower_expr(ctx, fb, base)?;
    let mut idx_vals = Vec::with_capacity(indices.len());
    for &iid in indices {
        idx_vals.push(lower_expr(ctx, fb, iid)?);
    }
    if bracket == IndexBracket::Paren
        && let [sole_idx] = idx_vals.as_slice()
    {
        if let Some(rhs_id) = assign {
            let rhs = lower_expr(ctx, fb, rhs_id)?;
            return Ok(fb.hloml().array_set(container, *sole_idx, rhs));
        }
        return Ok(fb.hloml().array_get(container, *sole_idx, res_ty));
    }
    let mut call_ops = Vec::with_capacity(idx_vals.len().saturating_add(2));
    call_ops.push(container);
    call_ops.extend(idx_vals);
    let prim = match (bracket, assign) {
        (IndexBracket::Bracket, None) => "caml_bytes_get",
        (IndexBracket::Bracket, Some(rhs_id)) => {
            call_ops.push(lower_expr(ctx, fb, rhs_id)?);
            "caml_bytes_set"
        }
        (IndexBracket::Brace | IndexBracket::Paren, None) => "caml_ba_get_generic",
        (IndexBracket::Brace | IndexBracket::Paren, Some(rhs_id)) => {
            call_ops.push(lower_expr(ctx, fb, rhs_id)?);
            "caml_ba_set_generic"
        }
    };
    Ok(fb
        .hloml()
        .external_call(prim, AttrFlag::Disabled, &call_ops, res_ty))
}

/// Lowers `[| ... |]` and `[|: ... :|]` array, OCaml 5.4 `iarray`, and unboxed `floatarray` literals.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `kind` - Surface [`ArrayKind`].
/// * `elems` - Element [`ExprId`]s.
/// * `expected_ty` - Decorated [`MlirType`] (used for type-directed 5.4 `iarray` and `float_array` selection).
///
/// # Returns
/// Constructed array [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn lower_array_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    kind: ArrayKind,
    elems: &[ExprId],
    expected_ty: MlirType,
) -> OlangResult<SsaVal> {
    let mut vals = Vec::with_capacity(elems.len());
    for &eid in elems {
        vals.push(lower_expr(ctx, fb, eid)?);
    }
    if kind == ArrayKind::ImmutableIarray || expected_ty == MlirType::Hloml(HlomlType::Iarray) {
        return Ok(fb.hloml().construct_iarray(&vals));
    }
    if expected_ty == MlirType::Hloml(HlomlType::FloatArray) {
        return Ok(fb.hloml().construct_float_array(&vals));
    }
    Ok(fb.hloml().construct_array(&vals))
}

/// Lowers `if cond then then_br [else else_br]` into CFG blocks joined at `join_blk`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `cond` - Condition [`ExprId`].
/// * `then_br` - `then` [`ExprId`].
/// * `else_br` - Optional `else` [`ExprId`].
/// * `res_ty` - Joined [`MlirType`].
///
/// # Returns
/// Joined result [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn lower_if_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    cond: ExprId,
    then_br: ExprId,
    else_br: Option<ExprId>,
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let cond_val = lower_expr(ctx, fb, cond)?;
    let pred_i1 = fb.hloml().bool_to_i1(cond_val);
    let (t_blk, _) = fb.create_block(&[]);
    let (f_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[res_ty]);

    fb.cf_cond_br(pred_i1, t_blk, &[], f_blk, &[]);

    fb.switch_to_block(t_blk)?;
    let t_raw = lower_expr(ctx, fb, then_br)?;
    let t_val = fb.hloml().coerce_to(t_raw, res_ty);
    fb.cf_br(join_blk, &[t_val]);

    fb.switch_to_block(f_blk)?;
    let f_raw = match else_br {
        Some(eid) => lower_expr(ctx, fb, eid)?,
        None => fb.hloml().const_unit(),
    };
    let f_val = fb.hloml().coerce_to(f_raw, res_ty);
    fb.cf_br(join_blk, &[f_val]);

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(t_val))
}

/// Lowers `while cond do body done` into CFG header, body, and exit blocks.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `cond` - Condition [`ExprId`].
/// * `body` - Body [`ExprId`].
///
/// # Returns
/// `!hloml.unit` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn lower_while_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    cond: ExprId,
    body: ExprId,
) -> OlangResult<SsaVal> {
    let (hdr_blk, _) = fb.create_block(&[]);
    let (body_blk, _) = fb.create_block(&[]);
    let (exit_blk, _) = fb.create_block(&[]);

    fb.cf_br(hdr_blk, &[]);
    fb.switch_to_block(hdr_blk)?;
    let c_val = lower_expr(ctx, fb, cond)?;
    let pred_i1 = fb.hloml().bool_to_i1(c_val);
    fb.cf_cond_br(pred_i1, body_blk, &[], exit_blk, &[]);

    fb.switch_to_block(body_blk)?;
    let _ = lower_expr(ctx, fb, body)?;
    fb.cf_br(hdr_blk, &[]);

    fb.switch_to_block(exit_blk)?;
    Ok(fb.hloml().const_unit())
}

/// Lowers `for var = start to|downto finish do body done` into a CFG loop over `!hloml.int`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `var` - Optional loop index [`LowerIdent`].
/// * `start` - Start bound [`ExprId`].
/// * `dir` - [`DirectionFlag`] (`Upto` vs `Downto`).
/// * `finish` - Inclusive end bound [`ExprId`].
/// * `body` - Loop body [`ExprId`].
///
/// # Returns
/// `!hloml.unit` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn lower_for_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    var: Option<&LowerIdent>,
    start: ExprId,
    dir: DirectionFlag,
    finish: ExprId,
    body: ExprId,
) -> OlangResult<SsaVal> {
    let int_ty = MlirType::Hloml(HlomlType::Int);
    let s_raw = lower_expr(ctx, fb, start)?;
    let e_raw = lower_expr(ctx, fb, finish)?;
    let s_val = fb.hloml().coerce_to(s_raw, int_ty);
    let e_val = fb.hloml().coerce_to(e_raw, int_ty);

    let (hdr_blk, hdr_args) = fb.create_block(&[int_ty]);
    let (body_blk, _) = fb.create_block(&[]);
    let (exit_blk, _) = fb.create_block(&[]);

    fb.cf_br(hdr_blk, &[s_val]);
    fb.switch_to_block(hdr_blk)?;
    let cur = hdr_args.first().copied().unwrap_or(s_val);
    let (cmp_pred, step_op) = match dir {
        DirectionFlag::Upto => (HlomlCmpPred::Le, HlomlIntBinOp::Add),
        DirectionFlag::Downto => (HlomlCmpPred::Ge, HlomlIntBinOp::Sub),
    };
    let in_bounds = fb.hloml().cmp(cmp_pred, cur, e_val);
    let pred_i1 = fb.hloml().bool_to_i1(in_bounds);
    fb.cf_cond_br(pred_i1, body_blk, &[], exit_blk, &[]);

    fb.switch_to_block(body_blk)?;
    let saved = ctx.val_env.clone();
    if let Some(vname) = var {
        ctx.val_env.insert(vname.as_str().to_owned(), cur);
    }
    let _ = lower_expr(ctx, fb, body)?;
    ctx.val_env = saved;
    let one = fb.hloml().const_int(1);
    let next_val = fb.hloml().int_binop(step_op, cur, one);
    fb.cf_br(hdr_blk, &[next_val]);

    fb.switch_to_block(exit_blk)?;
    Ok(fb.hloml().const_unit())
}

/// Lowers `assert cond` into a CFG branch raising `Assert_failure (file, line, col)` when `cond` is `false`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `cond` - Asserted boolean [`ExprId`].
/// * `span` - Source [`SourceSpan`].
///
/// # Returns
/// `!hloml.unit` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn lower_assert_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    cond: ExprId,
    span: SourceSpan,
) -> OlangResult<SsaVal> {
    let c_val = lower_expr(ctx, fb, cond)?;
    let pred_i1 = fb.hloml().bool_to_i1(c_val);
    let (ok_blk, _) = fb.create_block(&[]);
    let (fail_blk, _) = fb.create_block(&[]);
    fb.cf_cond_br(pred_i1, ok_blk, &[], fail_blk, &[]);

    fb.switch_to_block(fail_blk)?;
    let loc = ctx.typed.source_map.resolve_offset(span.start());
    let fs = fb.hloml().const_string(&loc.file.display().to_string());
    let li = fb
        .hloml()
        .const_int(i64::try_from(loc.line.get()).unwrap_or(1));
    let ci = fb
        .hloml()
        .const_int(i64::try_from(loc.column.get()).unwrap_or(1));
    let exn = fb.hloml().make_exn("Assert_failure", &[fs, li, ci]);
    let _ = fb.hloml().raise(exn, MlirType::Hloml(HlomlType::Unit));
    fb.cf_br(ok_blk, &[]);

    fb.switch_to_block(ok_blk)?;
    Ok(fb.hloml().const_unit())
}

/// Lowers an elaborated [`TypedModule`] into a typed [`MlirModuleSpec`] in the `hloml` dialect.
///
/// # Arguments
/// * `typed` - Elaborated `.ml` or `.mli` [`TypedModule`] from `olang-sema`.
///
/// # Returns
/// Complete [`MlirModuleSpec`] ready for MLIR/IRDL verification.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any AST handle inside `typed` is out of bounds.
pub fn lower_typed_module_to_spec(typed: &TypedModule) -> OlangResult<MlirModuleSpec> {
    let unit_sym = sanitize_symbol(&typed.unit_name);
    let Some(unit) = &typed.ast_unit else {
        let mut mb = MlirModuleBuilder::new();
        let mut fb = FunctionBuilder::new(
            format!("{unit_sym}__interface"),
            SymbolVisibility::Public,
            &[],
            &[MlirType::Hloml(HlomlType::Unit)],
        );
        let u = fb.hloml().const_unit();
        fb.func_return(&[u]);
        mb.add_function(fb.finish());
        return Ok(mb.finish());
    };

    let mut ctx = LowerCtx::new(typed, &unit.arena);
    let mut entry_fb = FunctionBuilder::new(
        format!("{unit_sym}__entry"),
        SymbolVisibility::Public,
        &[],
        &[MlirType::Hloml(HlomlType::Module)],
    );
    let (mdesc, _) = lower_struct_items_into_slots(&mut ctx, &mut entry_fb, &unit.items)?;
    let final_mod = match &typed.mli_coercion {
        Some(coercion) => apply_module_coercion(&mut entry_fb, mdesc.ssa, coercion),
        None => mdesc.ssa,
    };
    entry_fb.func_return(&[final_mod]);
    ctx.module_builder.add_function(entry_fb.finish());
    Ok(ctx.module_builder.finish())
}

/// Lowers a [`TypedModule`] to `hloml`, registers `hloml` & `oml` IRDL dialects, and verifies the module via `backend`.
///
/// # Arguments
/// * `typed` - Elaborated [`TypedModule`].
/// * `backend` - Mutable [`MlirBackendPort`] (`MeliorBackend` in production).
///
/// # Returns
/// Verified canonical [`VerifiedMlirText`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on AST lowering, dialect registration, or MLIR verification failure.
pub fn lower_typed_module_to_hloml(
    typed: &TypedModule,
    backend: &mut dyn MlirBackendPort,
) -> OlangResult<VerifiedMlirText> {
    let spec = lower_typed_module_to_spec(typed)?;
    let engine = MlirEngine::<Unregistered>::new(backend).register_olang_dialects()?;
    engine.build_and_verify_module(&typed.unit_name, &spec)
}

/// Type-checks a `.ml` implementation unit and lowers it to verified `hloml` MLIR text.
///
/// # Arguments
/// * `file` - Source `.ml` file path.
/// * `raw_source` - UTF-8 OCaml implementation text.
/// * `config` - [`SemaConfig`] (`-I` search paths).
/// * `fs` - Optional [`FsPort`].
/// * `backend` - Mutable [`MlirBackendPort`].
///
/// # Returns
/// Pair `(verified_hloml_text, sema_warnings)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lexical, syntax, semantic, or MLIR verification failure.
pub fn lower_implementation_to_hloml(
    file: &Path,
    raw_source: &str,
    config: &SemaConfig,
    fs: Option<&dyn FsPort>,
    backend: &mut dyn MlirBackendPort,
) -> OlangResult<(VerifiedMlirText, Vec<SemaDiagnostic>)> {
    let typed = check_implementation(file, raw_source, config, fs)?;
    let verified = lower_typed_module_to_hloml(&typed, backend)?;
    Ok((verified, typed.warnings))
}

/// Type-checks a `.mli` interface unit and lowers it to a verified `hloml` stub module.
///
/// # Arguments
/// * `file` - Source `.mli` file path.
/// * `raw_source` - UTF-8 OCaml interface text.
/// * `config` - [`SemaConfig`] (`-I` search paths).
/// * `fs` - Optional [`FsPort`].
/// * `backend` - Mutable [`MlirBackendPort`].
///
/// # Returns
/// Pair `(verified_hloml_text, sema_warnings)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lexical, syntax, signature, or MLIR verification failure.
pub fn lower_interface_to_hloml(
    file: &Path,
    raw_source: &str,
    config: &SemaConfig,
    fs: Option<&dyn FsPort>,
    backend: &mut dyn MlirBackendPort,
) -> OlangResult<(VerifiedMlirText, Vec<SemaDiagnostic>)> {
    let typed = check_interface(file, raw_source, config, fs)?;
    let verified = lower_typed_module_to_hloml(&typed, backend)?;
    Ok((verified, typed.warnings))
}
