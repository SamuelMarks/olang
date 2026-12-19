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
use std::sync::OnceLock;

use olang_codegen::{CrossModuleInlineMode, ImportedOcmxTable, OcmxClassLayout, OcmxExportSymbol};
use olang_error::{
    OlangError, OlangResult,
    warnings::{OcamlWarningNumber, WarningDisposition, WarningFilterSet},
};
use olang_mlir::{
    MlirBackendPort, MlirEngine, Unregistered, VerifiedMlirText,
    builder::{
        AttrFlag, FunctionBuilder, HlomlCmpPred, HlomlFloatBinOp, HlomlIntBinOp, HlomlType,
        MlirAttr, MlirModuleBuilder, MlirModuleSpec, MlirType, SsaVal, SymbolVisibility,
    },
};
use olang_ports::fs::FsPort;
use olang_sema::{
    SemaConfig, TypedModule, check_implementation, check_interface,
    checker::{SemaDiagnostic, extract_attr_string_payload},
    types::{
        AtomicFieldFlag, CtorInfo, CtorPayload, PrimTy, SemSig, SemTypeKind, Ty, TypeArena, TypeId,
        UnboxedFlag, builtin_stamps,
    },
};
use olang_syntax::{
    ast::{
        ArrayKind, AstArena, AttrPayload, Attribute, BoolLit, CallArg, Constant, ConstructorArgs,
        ConstructorHead, DirectionFlag, ExceptionDecl, ExceptionDeclKind, Expr, ExternalDecl,
        IndexBracket, ModPath, MutableFlag, ParamLabel, PolyVariantField, QualIdent,
        RecordExprField, TypeDecl, TypeDeclKind, TypeExpr, TypeExtension, ValueName,
    },
    lexer::IntSuffix,
};
use olang_types::{
    compiler::{
        ArrayStorageKind, BoundsCheckMode, ExprId, LowerIdent, PatId, ScalarEqHint, StampId,
        TypeExprId,
    },
    ocaml_abi::{OcamlInt63, PolyVariantTagHash},
    paths::NonEmptyText,
    span::{LineNumber, SourceSpan},
};

/// Closure lifting, `~lbl`/`?opt` defaulting & commutation, and `let rec` lowering.
pub mod closure_lower;
/// Compile-time `format6` GADT ADT materialization.
pub mod format_lower;
/// Module structures, coercions, functors, 5.5 modular explicits, `module rec`, objects & `[@@unboxed]`.
pub mod module_object_lower;
/// Cross-module `.ocmx` direct-entry synthesis, zero-capture function tracking, and `hloml` inlining.
pub mod ocmx_lower;
/// Maranget pattern-matrix compiler, shared `|` join blocks, `when` guards, and 5.3 `effect` arms.
pub mod pattern_compile;
/// OCaml 5 `[@tail_mod_cons]` (TMC) destination-passing transformation for constant-stack recursion.
pub mod tmc_lower;
/// `WebAssembly` `[@@wasm_export]` / `[@@wasm_import]` FFI metadata extraction and wrapper synthesis.
pub mod wasm_ffi;

pub use wasm_ffi::{
    WasmAbiValueKind, WasmExportSpec, WasmImportSpec, WasmModuleBindingsSpec, WasmParamSpec,
    extract_wasm_module_bindings,
};

use closure_lower::{
    ClosureParamSpec, apply_expression, collect_free_vars_expr, lift_zero_arg_thunk,
    lower_function_expr, lower_let_group,
};
use module_object_lower::{
    ActiveObjectSelf, ClassDesc, ModValDesc, apply_module_coercion, lower_let_local_item,
    lower_struct_items_into_slots, resolve_mod_path_val,
};
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use module_object_lower::{
    lower_clone_object, lower_immediate_object, lower_new_instance, lower_send_method,
    lower_set_inst_var,
};
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use ocmx_lower::emit_public_ocmx_exports;
use ocmx_lower::{TopLevelCapExportFn, ZeroCapFn, resolve_zero_cap_fn};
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
    /// Declared constructor payload arity (`0` for nullary, `1` for single-arg, `>= 2` for multi-arg).
    pub arity: usize,
    /// Whether the owning type carries `[@@unboxed]` single-field erasure.
    pub unboxed: UnboxedFlag,
    /// Constructor runtime family (`Adt`, `Exn`, or `Effect`).
    pub flavor: CtorFlavor,
    /// Ordered inline-record field names when declared with `C of { ... }`.
    pub inline_fields: Vec<String>,
}

/// Direct-call descriptor for a mutually recursive peer function in the active `let rec` group.
#[derive(Clone, Debug)]
pub struct DirectRecPeer {
    /// Lifted MLIR symbol name (`@Unit__rec_name_N`).
    pub sym: String,
    /// Prefix environment + peer closure SSA arguments forwarded verbatim on direct calls.
    pub prefix_args: Vec<SsaVal>,
    /// Declared runtime parameter arity (`>= 1`).
    pub arity: usize,
    /// Lifted function return [`MlirType`].
    pub ret_ty: MlirType,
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
    /// Whether ANY field of the owning record type is `mutable` or `[@atomic]`.
    pub has_mutable_field: bool,
    /// Whether the owning record uses OCaml 5 flat `Double_array_tag = 254` unboxed `f64` layout.
    pub is_flat_float: bool,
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
    /// Optional `[@unboxed]` / `[@untagged]` C ABI descriptor (`"f64,i32,...->f64"`).
    pub abi_sig: Option<String>,
    /// Optional `[@@wasm_import "mod" "name"]` `(import_module, import_name)` pair.
    pub wasm_import: Option<(String, String)>,
    /// Whether this `[@@wasm_import]` primitive takes a sole `unit` domain lowered to `0` `WebAssembly` arguments.
    pub wasm_unit_domain: AttrFlag,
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
    /// Dynamic slot lists for local `module type` declarations (`ModTypeName -> [slot_name]`).
    pub local_mod_type_slots: BTreeMap<String, Vec<String>>,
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
    /// Serialized `.ocmx` layouts for top-level and nested submodule classes (`"cls"` / `"Sub.cls"`).
    pub exported_classes: BTreeMap<String, OcmxClassLayout>,
    /// Static `@__olang_vtable_*` symbols already minted in this compilation unit.
    pub used_vtable_syms: BTreeSet<String>,
    /// Active enclosing object `self` and instance-variable slot map.
    pub active_self: Option<ActiveObjectSelf>,
    /// Active recursive function peers eligible for direct `func.call` TCO (`name -> DirectRecPeer`).
    pub rec_peers: BTreeMap<String, DirectRecPeer>,
    /// Active 0-capture lifted functions eligible for direct `func.call` and `.ocmx` export.
    pub zero_cap_fns: BTreeMap<String, ZeroCapFn>,
    /// Active static module nesting prefix (`["Sub", "Inner"]`) for nested `.ocmx` export indexing.
    pub active_mod_prefix: Vec<String>,
    /// Static nested submodule 0-capture functions (`"Sub.fn" -> ZeroCapFn`) exported in `.ocmx`.
    pub nested_zero_cap_fns: BTreeMap<String, ZeroCapFn>,
    /// Static 0-capture top-level and nested functors (`"Make" -> functor_sym`) exported in `.ocmx`.
    pub functor_zero_cap_fns: BTreeMap<String, String>,
    /// External `@<Unit>__<fn>$unboxed` declarations already emitted into `module_builder`.
    pub declared_extern_fns: BTreeSet<String>,
    /// Active immediate literal bindings (`name -> (constant, defining_ssa_id)`) rematerialized without closure capture.
    pub const_bindings: BTreeMap<String, (Constant, Option<u32>)>,
    /// Top-level exported functions with `>= 1` module-state captures (`Hashtbl.create`).
    pub top_level_cap_exports: BTreeMap<String, TopLevelCapExportFn>,
    /// Transient descriptor populated when the most recently lowered closure had 0 outer captures.
    pub last_lifted_zero_cap: Option<ZeroCapFn>,
    /// Transient descriptor populated when a top-level eligible closure captured module state.
    pub last_lifted_cap_export: Option<TopLevelCapExportFn>,
    /// Imported cross-module `.ocmx` direct-entry and snippet table.
    pub imported_ocmx: &'a ImportedOcmxTable,
    /// Nesting depth inside dynamic scopes (functions, functors, local modules/exceptions).
    pub dynamic_scope_depth: u32,
    /// Ordered 1-based `.ml` source lines recorded for expressions inside the active function builder.
    pub active_fn_line_spans: Vec<LineNumber>,
    /// Active `[@tail_mod_cons]` destination-passing lowering context, when compiling a TMC body.
    pub active_tmc: Option<tmc_lower::ActiveTmcContext>,
    /// Active warning filter set (`-w` / `-warn-error`) governing lowering-stage diagnostics (`W71`, `W72`).
    pub warning_filters: WarningFilterSet,
    /// Non-fatal lowering-stage warnings (`W71` `unused-tmc-attribute`, `W72` `tmc-breaks-tailcall`).
    pub lowering_warnings: Vec<SemaDiagnostic>,
}

/// Shared empty [`ImportedOcmxTable`] used when lowering without imported `.ocmx` artifacts.
///
/// # Returns
/// Static reference to an empty [`ImportedOcmxTable`].
fn empty_imported_ocmx() -> &'static ImportedOcmxTable {
    static EMPTY: OnceLock<ImportedOcmxTable> = OnceLock::new();
    EMPTY.get_or_init(ImportedOcmxTable::default)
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
        Self::with_ocmx(typed, ast, empty_imported_ocmx())
    }

    /// Constructs a new [`LowerCtx`] configured with an explicit [`ImportedOcmxTable`].
    ///
    /// # Arguments
    /// * `typed` - Elaborated [`TypedModule`].
    /// * `ast` - Surface [`AstArena`].
    /// * `imported_ocmx` - Imported `.ocmx` symbol table.
    ///
    /// # Returns
    /// Initialized [`LowerCtx`].
    #[must_use]
    pub fn with_ocmx(
        typed: &'a TypedModule,
        ast: &'a AstArena,
        imported_ocmx: &'a ImportedOcmxTable,
    ) -> Self {
        let mut ctors = BTreeMap::new();
        for (name, tag, arity) in [
            ("None", 0, 0),
            ("Some", 0, 1),
            ("Ok", 0, 1),
            ("Error", 1, 1),
            ("Left", 0, 1),
            ("Right", 1, 1),
        ] {
            ctors.insert(
                String::from(name),
                CtorDesc {
                    runtime_tag: tag,
                    arity,
                    unboxed: UnboxedFlag::Boxed,
                    flavor: CtorFlavor::Adt,
                    inline_fields: Vec::new(),
                },
            );
        }
        for (exn_name, arity) in [
            ("Exit", 0),
            ("Not_found", 0),
            ("End_of_file", 0),
            ("Division_by_zero", 0),
            ("Invalid_argument", 1),
            ("Failure", 1),
            ("Sys_error", 1),
            ("Match_failure", 1),
            ("Assert_failure", 1),
            ("Undefined_recursive_module", 1),
            ("Out_of_memory", 0),
            ("Stack_overflow", 0),
            ("Sys_blocked_io", 0),
        ] {
            ctors.insert(
                String::from(exn_name),
                CtorDesc {
                    runtime_tag: 0,
                    arity,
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
                has_mutable_field: true,
                is_flat_float: false,
                all_fields: vec![String::from("contents")],
            },
        );
        seed_arena_ctors_and_fields(&typed.arena, &mut ctors, &mut fields);
        Self {
            typed,
            ast,
            module_builder: MlirModuleBuilder::new(),
            sym_seq: 0,
            val_env: BTreeMap::new(),
            mod_env: BTreeMap::new(),
            local_mod_type_slots: BTreeMap::new(),
            fn_params: BTreeMap::new(),
            ctors,
            fields,
            poly_type_tags: BTreeMap::new(),
            externals: BTreeMap::new(),
            classes: BTreeMap::new(),
            exported_classes: BTreeMap::new(),
            used_vtable_syms: BTreeSet::new(),
            active_self: None,
            rec_peers: BTreeMap::new(),
            zero_cap_fns: BTreeMap::new(),
            active_mod_prefix: Vec::new(),
            nested_zero_cap_fns: BTreeMap::new(),
            functor_zero_cap_fns: BTreeMap::new(),
            declared_extern_fns: BTreeSet::new(),
            const_bindings: BTreeMap::new(),
            top_level_cap_exports: BTreeMap::new(),
            last_lifted_zero_cap: None,
            last_lifted_cap_export: None,
            imported_ocmx,
            dynamic_scope_depth: 0,
            active_fn_line_spans: Vec::new(),
            active_tmc: None,
            warning_filters: WarningFilterSet::default(),
            lowering_warnings: Vec::new(),
        }
    }

    /// Emits a lowering-stage warning (`W71` / `W72`) gated by `self.warning_filters` and scoped `attrs`.
    ///
    /// Deduplicates against `self.typed.warnings` and `self.lowering_warnings` at the same `(line, column, code)`.
    ///
    /// # Arguments
    /// * `span` - Diagnostic [`SourceSpan`].
    /// * `attrs` - Optional scoped [`Attribute`] slice (`[@warning "..."]` / `[@warnerror "..."]`).
    /// * `code` - [`OcamlWarningNumber`] (`W71` or `W72`).
    /// * `detail` - Human-readable warning message.
    ///
    /// # Errors
    /// Returns [`OlangError::PatternCheck`] if `code` is promoted to [`WarningDisposition::FatalError`].
    pub fn emit_lowering_warning(
        &mut self,
        span: SourceSpan,
        attrs: &[Attribute],
        code: OcamlWarningNumber,
        detail: impl Into<String>,
    ) -> OlangResult<()> {
        let mut effective = self.warning_filters;
        for attr in attrs {
            let aname = attr.name.as_str();
            if matches!(aname, "warning" | "ocaml.warning" | "w") {
                if let Some(spec) = extract_attr_string_payload(self.ast, &attr.payload) {
                    effective.apply_warning_spec(&spec)?;
                }
            } else if matches!(
                aname,
                "warnerror" | "ocaml.warnerror" | "warn_error" | "ocaml.warn_error"
            ) && let Some(spec) = extract_attr_string_payload(self.ast, &attr.payload)
            {
                effective.apply_warn_error_spec(&spec)?;
            }
        }
        let loc = self.typed.source_map.resolve_offset(span.start());
        let line = loc.line.get();
        let column = loc.column.get();
        let msg = detail.into();
        match effective.disposition(code) {
            WarningDisposition::Suppressed => Ok(()),
            WarningDisposition::EmitWarning => {
                let already_emitted = self
                    .typed
                    .warnings
                    .iter()
                    .chain(self.lowering_warnings.iter())
                    .any(|w| {
                        w.line == line && w.column == column && w.warning_number() == Some(code)
                    });
                if !already_emitted {
                    self.lowering_warnings
                        .push(SemaDiagnostic::warning_with_code(
                            loc.file, line, column, code, msg,
                        ));
                }
                Ok(())
            }
            WarningDisposition::FatalError => Err(OlangError::PatternCheck {
                file: loc.file,
                line,
                column,
                reason: format!("warning {} promoted to fatal error: {msg}", code.code()),
            }),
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

    /// Mints a deterministic module-unique shared vtable global symbol `__olang_vtable_<Unit>_<Class>`.
    ///
    /// # Arguments
    /// * `class_label` - Class or immediate-object label.
    ///
    /// # Returns
    /// Unique `@__olang_vtable_*` global symbol name (without leading `'@'`).
    pub fn alloc_vtable_symbol(&mut self, class_label: &str) -> String {
        let base = format!(
            "__olang_vtable_{}_{}",
            sanitize_symbol(&self.typed.unit_name),
            sanitize_symbol(class_label)
        );
        if self.used_vtable_syms.insert(base.clone()) {
            return base;
        }
        let seq = self.sym_seq;
        self.sym_seq = self.sym_seq.saturating_add(1);
        let uniq = format!("{base}_{seq}");
        self.used_vtable_syms.insert(uniq.clone());
        uniq
    }

    /// Resolves a [`SourceSpan`] start offset to its 1-based logical `.ml` [`LineNumber`].
    ///
    /// # Arguments
    /// * `span` - AST [`SourceSpan`].
    ///
    /// # Returns
    /// 1-based logical [`LineNumber`].
    #[must_use]
    pub fn span_line(&self, span: SourceSpan) -> LineNumber {
        self.typed.source_map.resolve_offset(span.start()).line
    }

    /// Resolves `span`'s start offset into a 1-based [`olang_mlir::builder::MlirOpLocation`].
    ///
    /// # Arguments
    /// * `span` - AST [`SourceSpan`].
    ///
    /// # Returns
    /// Resolved [`olang_mlir::builder::MlirOpLocation`] `(file, line, col)`.
    #[must_use]
    pub fn span_to_mlir_loc(&self, span: SourceSpan) -> olang_mlir::builder::MlirOpLocation {
        let loc = self.typed.source_map.resolve_offset(span.start());
        let fname = loc
            .file
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .map_or_else(
                || loc.file.to_string_lossy().into_owned(),
                ToOwned::to_owned,
            );
        olang_mlir::builder::MlirOpLocation::new(
            fname,
            u32::try_from(loc.line.get()).unwrap_or(1),
            u32::try_from(loc.column.get()).unwrap_or(1),
        )
    }

    /// Appends `span`'s 1-based `.ml` [`LineNumber`] to the active function's DWARF/CodeView line list.
    ///
    /// # Arguments
    /// * `span` - Expression [`SourceSpan`].
    pub fn record_expr_span(&mut self, span: SourceSpan) {
        let line = self.span_line(span);
        self.active_fn_line_spans.push(line);
    }

    /// Registers `spec`'s `.ml` source-line attribution in `olang_codegen` and pushes `spec` into `module_builder`.
    ///
    /// # Arguments
    /// * `spec` - Completed [`olang_mlir::builder::FunctionSpec`].
    /// * `def_span` - Defining AST [`SourceSpan`].
    pub fn register_finished_fn(
        &mut self,
        mut spec: olang_mlir::builder::FunctionSpec,
        def_span: SourceSpan,
    ) {
        if spec.debug.fn_loc.is_none() {
            spec.debug.fn_loc = Some(self.span_to_mlir_loc(def_span));
        }
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        {
            let def_line = self.span_line(def_span);
            let spans = std::mem::take(&mut self.active_fn_line_spans);
            olang_codegen::register_lowered_function_lines(
                spec.sym_name.clone(),
                olang_codegen::FunctionLineMap::proportional(def_line, spans),
            );
        }
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        {
            self.active_fn_line_spans.clear();
        }
        self.module_builder.add_function(spec);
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

    /// Resolves `fname` against the nominal record [`TypeId`] `sem_ty` (chasing type aliases),
    /// falling back to `self.fields` when `sem_ty` is `None` or polymorphic.
    ///
    /// # Arguments
    /// * `sem_ty` - Optional nominal record [`TypeId`].
    /// * `fname` - Field identifier string.
    ///
    /// # Returns
    /// Resolved [`FieldDesc`] when found.
    #[must_use]
    pub fn resolve_field_for_sem_ty(
        &self,
        sem_ty: Option<TypeId>,
        fname: &str,
    ) -> Option<FieldDesc> {
        let mut cur_opt = sem_ty;
        for _ in 0..8 {
            let Some(tid) = cur_opt else { break };
            let Ok(root) = self.typed.arena.repr(tid) else {
                break;
            };
            let Ok(Ty::Constr { stamp, .. }) = self.typed.arena.get(root) else {
                break;
            };
            let Some(decl) = self.typed.arena.get_type_decl(*stamp) else {
                break;
            };
            if let SemTypeKind::Record(rfields) = &decl.kind {
                if let Some(rf) = rfields.iter().find(|f| f.name == fname) {
                    let all_fields: Vec<String> = rfields.iter().map(|f| f.name.clone()).collect();
                    let has_mutable_field = rfields.iter().any(|f| {
                        f.mutability == MutableFlag::Mutable || f.atomic == AtomicFieldFlag::Atomic
                    });
                    let rec_unboxed = if rfields.len() == 1 {
                        decl.unboxed
                    } else {
                        UnboxedFlag::Boxed
                    };
                    let is_flat_float =
                        is_sem_flat_float_record(&self.typed.arena, rfields, rec_unboxed);
                    return Some(FieldDesc {
                        slot_index: i64::try_from(rf.slot_index).unwrap_or(0),
                        atomic: rf.atomic,
                        unboxed: rec_unboxed,
                        has_mutable_field,
                        is_flat_float,
                        all_fields,
                    });
                }
                break;
            } else if let SemTypeKind::Alias(alias_target) = &decl.kind {
                cur_opt = Some(*alias_target);
            } else {
                cur_opt = decl.manifest;
            }
        }
        self.fields.get(fname).cloned()
    }

    /// Resolves `fname` against the decorated semantic type of `expr_id`.
    ///
    /// # Arguments
    /// * `expr_id` - Record expression [`ExprId`].
    /// * `fname` - Field identifier string.
    ///
    /// # Returns
    /// Resolved [`FieldDesc`] when found.
    #[must_use]
    pub fn resolve_field_for_expr(&self, expr_id: ExprId, fname: &str) -> Option<FieldDesc> {
        let sem_ty = self.typed.expr_types.get(&expr_id).copied();
        self.resolve_field_for_sem_ty(sem_ty, fname)
    }

    /// Resolves constructor `cname` using an optional qualifying `mod_path` and nominal `sem_ty`,
    /// preventing collisions across identically named constructors (`Dynlink.Error` vs `Result.Error`,
    /// `Bigarray.Int` vs `CamlinternalFormatBasics.Int`).
    ///
    /// # Arguments
    /// * `sem_ty` - Optional nominal variant/GADT/exn [`TypeId`].
    /// * `mod_path` - Optional qualifying [`ModPath`].
    /// * `cname` - Unqualified constructor name.
    ///
    /// # Returns
    /// Resolved [`CtorDesc`] when found.
    #[must_use]
    pub fn resolve_ctor_for_sem_ty(
        &self,
        sem_ty: Option<TypeId>,
        mod_path: Option<&ModPath>,
        cname: &str,
    ) -> Option<CtorDesc> {
        if let Some(mp) = mod_path
            && let Some(cinfo) = lookup_ctor_in_external_mod_path(self.typed, mp, cname)
        {
            let unboxed = self
                .typed
                .arena
                .get_type_decl(cinfo.owner_stamp)
                .map_or(UnboxedFlag::Boxed, |d| d.unboxed);
            return Some(ctor_desc_from_cinfo(&cinfo, unboxed));
        }
        let mut cur_opt = sem_ty;
        for _ in 0..8 {
            let Some(tid) = cur_opt else { break };
            let Ok(root) = self.typed.arena.repr(tid) else {
                break;
            };
            let Ok(Ty::Constr { stamp, .. }) = self.typed.arena.get(root) else {
                break;
            };
            if *stamp == PrimTy::Exn.builtin_stamp() {
                if let Some(d) = self.ctors.get(cname)
                    && d.flavor == CtorFlavor::Exn
                {
                    return Some(d.clone());
                }
                return Some(CtorDesc {
                    runtime_tag: 0,
                    arity: 1,
                    unboxed: UnboxedFlag::Boxed,
                    flavor: CtorFlavor::Exn,
                    inline_fields: Vec::new(),
                });
            }
            if *stamp == builtin_stamps::EFFECT_T {
                if let Some(d) = self.ctors.get(cname)
                    && d.flavor == CtorFlavor::Effect
                {
                    return Some(d.clone());
                }
                return Some(CtorDesc {
                    runtime_tag: 0,
                    arity: 1,
                    unboxed: UnboxedFlag::Boxed,
                    flavor: CtorFlavor::Effect,
                    inline_fields: Vec::new(),
                });
            }
            let Some(decl) = self.typed.arena.get_type_decl(*stamp) else {
                break;
            };
            if let SemTypeKind::Variant(vctors) = &decl.kind {
                if let Some(cinfo) = vctors.iter().find(|c| c.name == cname) {
                    return Some(ctor_desc_from_cinfo(cinfo, decl.unboxed));
                }
                break;
            } else if let SemTypeKind::Alias(alias_target) = &decl.kind {
                cur_opt = Some(*alias_target);
            } else {
                cur_opt = decl.manifest;
            }
        }
        self.ctors.get(cname).cloned()
    }
}

/// Seeds imported `.ocmi` variant, exception, effect, and record metadata from `arena` into `ctors` and `fields`.
///
/// # Arguments
/// * `arena` - Elaborated [`TypeArena`].
/// * `ctors` - Constructor descriptor map.
/// * `fields` - Record/inline-record field descriptor map.
fn seed_arena_ctors_and_fields(
    arena: &TypeArena,
    ctors: &mut BTreeMap<String, CtorDesc>,
    fields: &mut BTreeMap<String, FieldDesc>,
) {
    for (_, decl) in arena.type_decls_iter() {
        match &decl.kind {
            SemTypeKind::Variant(vctors) => {
                for cinfo in vctors {
                    insert_sem_ctor_desc(cinfo, decl.unboxed, ctors, fields);
                }
            }
            SemTypeKind::Record(rfields) => {
                let all_fields: Vec<String> = rfields.iter().map(|f| f.name.clone()).collect();
                let has_mutable_field = rfields.iter().any(|f| {
                    f.mutability == MutableFlag::Mutable || f.atomic == AtomicFieldFlag::Atomic
                });
                let rec_unboxed = if rfields.len() == 1 {
                    decl.unboxed
                } else {
                    UnboxedFlag::Boxed
                };
                let is_flat_float = is_sem_flat_float_record(arena, rfields, rec_unboxed);
                for f in rfields {
                    fields.entry(f.name.clone()).or_insert_with(|| FieldDesc {
                        slot_index: i64::try_from(f.slot_index).unwrap_or(0),
                        atomic: f.atomic,
                        unboxed: rec_unboxed,
                        has_mutable_field,
                        is_flat_float,
                        all_fields: all_fields.clone(),
                    });
                }
            }
            SemTypeKind::Abstract
            | SemTypeKind::Alias(_)
            | SemTypeKind::Open
            | SemTypeKind::External(_) => {}
        }
    }
    for sem_sig in arena.sigs_iter() {
        if let SemSig::Structure(body) = sem_sig {
            for cinfo in body.ctors.values() {
                let unboxed = arena
                    .get_type_decl(cinfo.owner_stamp)
                    .map_or(UnboxedFlag::Boxed, |d| d.unboxed);
                insert_sem_ctor_desc(cinfo, unboxed, ctors, fields);
            }
        }
    }
}

/// Converts a semantic [`CtorInfo`] and owning [`UnboxedFlag`] into a [`CtorDesc`].
///
/// # Arguments
/// * `cinfo` - Semantic [`CtorInfo`].
/// * `unboxed` - Owning type's [`UnboxedFlag`].
///
/// # Returns
/// Lowering [`CtorDesc`].
fn ctor_desc_from_cinfo(cinfo: &CtorInfo, unboxed: UnboxedFlag) -> CtorDesc {
    let flavor = if cinfo.owner_stamp == PrimTy::Exn.builtin_stamp() {
        CtorFlavor::Exn
    } else if cinfo.owner_stamp == builtin_stamps::EFFECT_T {
        CtorFlavor::Effect
    } else {
        CtorFlavor::Adt
    };
    let (arity, inline_fields) = match &cinfo.payload {
        CtorPayload::Nullary => (0, Vec::new()),
        CtorPayload::Tuple(ts) => (ts.len(), Vec::new()),
        CtorPayload::InlineRecord(fs) => (fs.len(), fs.iter().map(|f| f.name.clone()).collect()),
    };
    CtorDesc {
        runtime_tag: i64::from(cinfo.runtime_tag),
        arity,
        unboxed,
        flavor,
        inline_fields,
    }
}

/// Walks a module path across `typed.external_modules` / `typed.sig_body` to resolve constructor `cname`.
///
/// # Arguments
/// * `typed` - Elaborated [`TypedModule`].
/// * `mp` - Qualifying [`ModPath`].
/// * `cname` - Unqualified constructor name.
///
/// # Returns
/// Cloned [`CtorInfo`] if `mp` resolves to a static module signature exporting `cname`.
fn lookup_ctor_in_external_mod_path(
    typed: &TypedModule,
    mp: &ModPath,
    cname: &str,
) -> Option<CtorInfo> {
    let sig_id = resolve_static_mod_path_sig(typed, mp)?;
    let Ok(SemSig::Structure(body)) = typed.arena.get_sig(sig_id) else {
        return None;
    };
    body.ctors.get(cname).cloned()
}

/// Resolves a non-functor [`ModPath`] (`M` or `M.N`) to its [`olang_sema::types::SigId`] in `typed`.
///
/// # Arguments
/// * `typed` - Elaborated [`TypedModule`].
/// * `mp` - Target [`ModPath`].
///
/// # Returns
/// Matching [`olang_sema::types::SigId`] if found.
fn resolve_static_mod_path_sig(
    typed: &TypedModule,
    mp: &ModPath,
) -> Option<olang_sema::types::SigId> {
    match mp {
        ModPath::Ident(u) => {
            if let Some(target) = typed.sig_body.module_aliases.get(u.as_str()) {
                return typed.external_modules.get(target.as_str()).copied();
            }
            typed
                .sig_body
                .modules
                .get(u.as_str())
                .map(|e| e.sig_id)
                .or_else(|| typed.external_modules.get(u.as_str()).copied())
        }
        ModPath::Dot(parent, sub) => {
            let pid = resolve_static_mod_path_sig(typed, parent)?;
            let Ok(SemSig::Structure(body)) = typed.arena.get_sig(pid) else {
                return None;
            };
            if let Some(alias_root) = body.module_aliases.get(sub.as_str()) {
                return typed.external_modules.get(alias_root.as_str()).copied();
            }
            body.modules.get(sub.as_str()).map(|e| e.sig_id)
        }
        ModPath::Apply(_, _) => None,
    }
}

/// Inserts a semantic [`CtorInfo`] into `ctors` (and any inline-record fields into `fields`) if not yet bound.
///
/// # Arguments
/// * `cinfo` - Semantic [`CtorInfo`].
/// * `unboxed` - Owning type's [`UnboxedFlag`].
/// * `ctors` - Constructor descriptor map.
/// * `fields` - Field descriptor map.
fn insert_sem_ctor_desc(
    cinfo: &CtorInfo,
    unboxed: UnboxedFlag,
    ctors: &mut BTreeMap<String, CtorDesc>,
    fields: &mut BTreeMap<String, FieldDesc>,
) {
    if let CtorPayload::InlineRecord(fs) = &cinfo.payload {
        let names: Vec<String> = fs.iter().map(|f| f.name.clone()).collect();
        let has_mutable_field = fs
            .iter()
            .any(|f| f.mutability == MutableFlag::Mutable || f.atomic == AtomicFieldFlag::Atomic);
        let inline_unboxed = if fs.len() == 1 {
            unboxed
        } else {
            UnboxedFlag::Boxed
        };
        for f in fs {
            fields.entry(f.name.clone()).or_insert_with(|| FieldDesc {
                slot_index: i64::try_from(f.slot_index).unwrap_or(0),
                atomic: f.atomic,
                unboxed: inline_unboxed,
                has_mutable_field,
                is_flat_float: false,
                all_fields: names.clone(),
            });
        }
    }
    let desc = ctor_desc_from_cinfo(cinfo, unboxed);
    ctors.entry(cinfo.name.clone()).or_insert(desc);
}

/// Checks whether a nominal semantic record declaration uses OCaml 5 flat `Double_array_tag = 254` storage.
///
/// # Arguments
/// * `arena` - Semantic [`TypeArena`].
/// * `rfields` - Declared [`olang_sema::types::FieldInfo`] slice.
/// * `unboxed` - Effective record [`UnboxedFlag`].
///
/// # Returns
/// `true` when boxed, non-empty, free of `[@atomic]` fields, and all declared fields have concrete `float` type.
fn is_sem_flat_float_record(
    arena: &TypeArena,
    rfields: &[olang_sema::types::FieldInfo],
    unboxed: UnboxedFlag,
) -> bool {
    unboxed == UnboxedFlag::Boxed
        && !rfields.is_empty()
        && rfields.iter().all(|f| {
            f.atomic == AtomicFieldFlag::Standard
                && lower_type_id(arena, f.field_ty) == MlirType::Hloml(HlomlType::Float)
        })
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
        } else if ch == '.' || ch == '-' || ch == '/' {
            out.push('_');
        } else {
            let _ = std::fmt::Write::write_fmt(&mut out, format_args!("_x{:x}_", u32::from(ch)));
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
        ValueName::IndexOperator(idx_op) => idx_op.canonical_name(),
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

/// Checks whether `attrs` contains `[@inline never]` or `[@ocaml.inline never]`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`] containing attribute expression payloads.
/// * `attrs` - Slice of [`Attribute`]s attached to a `let` binding.
///
/// # Returns
/// `true` iff any `inline` or `ocaml.inline` attribute specifies `never`.
#[must_use]
pub fn attrs_have_inline_never(ast: &AstArena, attrs: &[Attribute]) -> bool {
    attrs.iter().any(|a| {
        (a.name.as_str() == "inline" || a.name.as_str() == "ocaml.inline")
            && matches!(
                a.payload,
                AttrPayload::Expr(eid)
                    if matches!(
                        ast.get(eid).map(|n| &n.kind),
                        Ok(Expr::Ident(qid))
                            if qid.module_path.is_none() && value_name_str(&qid.name) == "never"
                    )
            )
    })
}

/// First-class binary arithmetic operator classification for curried 2-argument closure synthesis.
#[derive(Clone, Copy)]
enum FirstClassArithBinOp {
    /// Binary integer arithmetic or bitwise operator (`+`, `-`, `*`, `/`, `mod`, `land`, `lor`, `lxor`, `lsl`, `lsr`, `asr`).
    Int(HlomlIntBinOp),
    /// Binary IEEE-754 floating-point operator (`+.`, `-.`, `*.`, `/.`).
    Float(HlomlFloatBinOp),
}

/// Maps a standard OCaml binary arithmetic operator name to its [`FirstClassArithBinOp`].
///
/// # Arguments
/// * `key` - Unqualified or `Stdlib.`-stripped operator name.
///
/// # Returns
/// `Some(FirstClassArithBinOp)` for built-in binary int/float operators, else `None`.
fn classify_first_class_arith_binop(key: &str) -> Option<FirstClassArithBinOp> {
    match key {
        "+" | "Stdlib.+" | "Int.add" => Some(FirstClassArithBinOp::Int(HlomlIntBinOp::Add)),
        "-" | "Stdlib.-" | "Int.sub" => Some(FirstClassArithBinOp::Int(HlomlIntBinOp::Sub)),
        "*" | "Stdlib.*" | "Int.mul" => Some(FirstClassArithBinOp::Int(HlomlIntBinOp::Mul)),
        "/" | "Stdlib./" | "Int.div" => Some(FirstClassArithBinOp::Int(HlomlIntBinOp::Div)),
        "mod" | "Stdlib.mod" | "Int.rem" => Some(FirstClassArithBinOp::Int(HlomlIntBinOp::Rem)),
        "land" | "Stdlib.land" | "Int.logand" => {
            Some(FirstClassArithBinOp::Int(HlomlIntBinOp::And))
        }
        "lor" | "Stdlib.lor" | "Int.logor" => Some(FirstClassArithBinOp::Int(HlomlIntBinOp::Or)),
        "lxor" | "Stdlib.lxor" | "Int.logxor" => {
            Some(FirstClassArithBinOp::Int(HlomlIntBinOp::Xor))
        }
        "lsl" | "Stdlib.lsl" | "Int.shift_left" => {
            Some(FirstClassArithBinOp::Int(HlomlIntBinOp::Shl))
        }
        "lsr" | "Stdlib.lsr" | "Int.shift_right_logical" => {
            Some(FirstClassArithBinOp::Int(HlomlIntBinOp::Lshr))
        }
        "asr" | "Stdlib.asr" | "Int.shift_right" => {
            Some(FirstClassArithBinOp::Int(HlomlIntBinOp::Ashr))
        }
        "+." | "Stdlib.+." | "Float.add" => Some(FirstClassArithBinOp::Float(HlomlFloatBinOp::Add)),
        "-." | "Stdlib.-." | "Float.sub" => Some(FirstClassArithBinOp::Float(HlomlFloatBinOp::Sub)),
        "*." | "Stdlib.*." | "Float.mul" => Some(FirstClassArithBinOp::Float(HlomlFloatBinOp::Mul)),
        "/." | "Stdlib./." | "Float.div" => Some(FirstClassArithBinOp::Float(HlomlFloatBinOp::Div)),
        _ => None,
    }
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

/// Maximum recursion depth when unwrapping nested `[@@unboxed]` nominal single-field wrappers.
const MAX_UNBOXED_TYPE_DEPTH: u8 = 16;

/// Extracts the sole inner payload [`TypeId`] of an `[@@unboxed]` single-field record or variant declaration.
///
/// # Arguments
/// * `decl` - Nominal [`olang_sema::types::TypeDeclInfo`].
///
/// # Returns
/// `Some(inner_ty)` when `decl` is `[@@unboxed]` with a single field or single-argument constructor.
fn extract_unboxed_decl_inner_type(decl: &olang_sema::types::TypeDeclInfo) -> Option<TypeId> {
    if decl.unboxed != UnboxedFlag::Unboxed {
        return None;
    }
    match &decl.kind {
        SemTypeKind::Record(flds) if flds.len() == 1 => flds.first().map(|sole| sole.field_ty),
        SemTypeKind::Variant(ctors) if ctors.len() == 1 => {
            ctors.first().and_then(|sole| match &sole.payload {
                CtorPayload::Tuple(tys) if tys.len() == 1 => tys.first().copied(),
                CtorPayload::InlineRecord(flds) if flds.len() == 1 => {
                    flds.first().map(|sole_f| sole_f.field_ty)
                }
                CtorPayload::Nullary | CtorPayload::Tuple(_) | CtorPayload::InlineRecord(_) => None,
            })
        }
        SemTypeKind::Record(_)
        | SemTypeKind::Variant(_)
        | SemTypeKind::Abstract
        | SemTypeKind::Alias(_)
        | SemTypeKind::Open
        | SemTypeKind::External(_) => None,
    }
}

/// Maps a nominal `Ty::Constr` [`StampId`] and type arguments to its [`MlirType`].
///
/// Preserves monomorphic and polymorphic `[@@unboxed]` single-field erasure (`type 'a wrap = Wrap of 'a [@@unboxed]`)
/// by substituting `decl.param_vars -> args` and recursively lowering the underlying payload type.
///
/// # Arguments
/// * `arena` - Semantic [`TypeArena`].
/// * `stamp` - Nominal [`StampId`].
/// * `args` - Applied type arguments.
///
/// # Returns
/// Lowered [`MlirType`].
fn lower_constr_stamp(arena: &TypeArena, stamp: StampId, args: &[TypeId]) -> MlirType {
    lower_constr_stamp_with_subst(arena, stamp, args, &BTreeMap::new(), 0)
}

/// Maps a nominal `Ty::Constr` [`StampId`] under active polymorphic parameter substitutions `subst`.
///
/// # Arguments
/// * `arena` - Semantic [`TypeArena`].
/// * `stamp` - Nominal [`StampId`].
/// * `args` - Applied type arguments.
/// * `subst` - Active `TypeVarId -> TypeId` map from outer `[@@unboxed]` declarations.
/// * `depth` - Current `[@@unboxed]` unwrapping recursion depth.
///
/// # Returns
/// Lowered [`MlirType`].
fn lower_constr_stamp_with_subst(
    arena: &TypeArena,
    stamp: StampId,
    args: &[TypeId],
    subst: &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
    depth: u8,
) -> MlirType {
    if stamp == builtin_stamps::ARRAY {
        if let Some(&elem) = args.first()
            && lower_type_id_with_subst(arena, elem, subst, depth)
                == MlirType::Hloml(HlomlType::Float)
        {
            return MlirType::Hloml(HlomlType::FloatArray);
        }
        return MlirType::Hloml(HlomlType::Array);
    }
    for (target, hl_ty) in [
        (builtin_stamps::FLOATARRAY, HlomlType::FloatArray),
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
    if depth < MAX_UNBOXED_TYPE_DEPTH
        && let Some(inner) = extract_unboxed_decl_inner_type(decl)
    {
        let mut inner_subst = BTreeMap::new();
        for (&pvar, &arg_tid) in decl.param_vars.iter().zip(args.iter()) {
            let root_arg = arena.peel_aliases_and_links(arg_tid);
            let mapped = match arena.get(root_arg) {
                Ok(Ty::Var(v)) => subst.get(v).copied().unwrap_or(arg_tid),
                _ => arg_tid,
            };
            inner_subst.insert(pvar, mapped);
        }
        return lower_type_id_with_subst(arena, inner, &inner_subst, depth.saturating_add(1));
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
    lower_type_id_with_subst(arena, ty_id, &BTreeMap::new(), 0)
}

/// Maps any semantic [`TypeId`] in `arena` under active `[@@unboxed]` parameter substitutions `subst`.
///
/// # Arguments
/// * `arena` - Semantic [`TypeArena`].
/// * `ty_id` - Semantic [`TypeId`].
/// * `subst` - Active `TypeVarId -> TypeId` map.
/// * `depth` - Current `[@@unboxed]` unwrapping recursion depth.
///
/// # Returns
/// Concrete or uniform `!hloml.*` [`MlirType`].
fn lower_type_id_with_subst(
    arena: &TypeArena,
    ty_id: TypeId,
    subst: &BTreeMap<olang_types::compiler::TypeVarId, TypeId>,
    depth: u8,
) -> MlirType {
    let root = arena.peel_aliases_and_links(ty_id);
    let Ok(node) = arena.get(root) else {
        return MlirType::Hloml(HlomlType::Val);
    };
    match node {
        Ty::Prim(p) => MlirType::Hloml(lower_prim_ty(*p)),
        Ty::Tuple(_) => MlirType::Hloml(HlomlType::Tuple),
        Ty::Arrow { .. } | Ty::ModArrow { .. } => MlirType::Hloml(HlomlType::Closure),
        Ty::Constr {
            stamp,
            display_name,
            args,
        } => {
            if display_name == "floatarray" || display_name == "Float.Array.t" {
                return MlirType::Hloml(HlomlType::FloatArray);
            }
            lower_constr_stamp_with_subst(arena, *stamp, args, subst, depth)
        }
        Ty::Var(v) => match subst.get(v) {
            Some(&mapped) if depth < MAX_UNBOXED_TYPE_DEPTH => {
                lower_type_id_with_subst(arena, mapped, &BTreeMap::new(), depth.saturating_add(1))
            }
            _ => MlirType::Hloml(HlomlType::Val),
        },
        Ty::PolyVariant(_) => MlirType::Hloml(HlomlType::PolyVar),
        Ty::Object(_) => MlirType::Hloml(HlomlType::Object),
        Ty::Package { .. } => MlirType::Hloml(HlomlType::Module),
        Ty::Poly(_) | Ty::Skolem(_) => MlirType::Hloml(HlomlType::Val),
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
                match pf {
                    PolyVariantField::Tag { name, .. } => {
                        tags.push(name.as_str().to_owned());
                    }
                    PolyVariantField::Inherit(inh_ty) => {
                        if let Ok(inode) = ctx.ast.get(*inh_ty)
                            && let TypeExpr::Constr { path, .. } = &inode.kind
                            && let Some(inherited) = ctx.poly_type_tags.get(path.name.as_str())
                        {
                            tags.extend(inherited.iter().cloned());
                        }
                    }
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
                let has_mutable_field = flds.iter().any(|f| {
                    f.mutable_flag == MutableFlag::Mutable
                        || detect_atomic_field(ctx, f) == AtomicFieldFlag::Atomic
                });
                let rec_unboxed = if flds.len() == 1 {
                    unboxed_flag
                } else {
                    UnboxedFlag::Boxed
                };
                let is_flat_float = rec_unboxed == UnboxedFlag::Boxed
                    && !flds.is_empty()
                    && flds.iter().all(|f| {
                        detect_atomic_field(ctx, f) == AtomicFieldFlag::Standard
                            && classify_c_abi_type(ctx, f.ty, None, true, false) == "f64"
                    });
                for (idx, f) in flds.iter().enumerate() {
                    let atomic = detect_atomic_field(ctx, f);
                    ctx.fields.insert(
                        f.name.as_str().to_owned(),
                        FieldDesc {
                            slot_index: i64::try_from(idx).unwrap_or(0),
                            atomic,
                            unboxed: rec_unboxed,
                            has_mutable_field,
                            is_flat_float,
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
        let (tag, arity, inline_names) = match &c.args {
            ConstructorArgs::Tuple(tys) if tys.is_empty() => {
                let t = nullary_tag;
                nullary_tag = nullary_tag.saturating_add(1);
                (t, 0, Vec::new())
            }
            ConstructorArgs::Tuple(tys) => {
                let t = payload_tag;
                payload_tag = payload_tag.saturating_add(1);
                (t, tys.len(), Vec::new())
            }
            ConstructorArgs::InlineRecord(flds) => {
                let t = payload_tag;
                payload_tag = payload_tag.saturating_add(1);
                let names: Vec<String> = flds.iter().map(|f| f.name.as_str().to_owned()).collect();
                let has_mutable_field = flds.iter().any(|f| {
                    f.mutable_flag == MutableFlag::Mutable
                        || detect_atomic_field(ctx, f) == AtomicFieldFlag::Atomic
                });
                for (idx, f) in flds.iter().enumerate() {
                    let atomic = detect_atomic_field(ctx, f);
                    ctx.fields.insert(
                        f.name.as_str().to_owned(),
                        FieldDesc {
                            slot_index: i64::try_from(idx).unwrap_or(0),
                            atomic,
                            unboxed: UnboxedFlag::Boxed,
                            has_mutable_field,
                            is_flat_float: false,
                            all_fields: names.clone(),
                        },
                    );
                }
                (t, flds.len(), names)
            }
        };
        ctx.ctors.insert(
            c.name.as_str().to_owned(),
            CtorDesc {
                runtime_tag: tag,
                arity,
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
        let arity = match &c.args {
            ConstructorArgs::Tuple(ts) => ts.len(),
            ConstructorArgs::InlineRecord(fs) => fs.len(),
        };
        ctx.ctors.insert(
            c.name.as_str().to_owned(),
            CtorDesc {
                runtime_tag: 0,
                arity,
                unboxed: UnboxedFlag::Boxed,
                flavor,
                inline_fields: Vec::new(),
            },
        );
    }
}

/// Registers extensible constructors and emits generative runtime `%fresh_exn_id` stamps when
/// `ctx.dynamic_scope_depth > 0` (e.g. `let module W = struct type _ witness += Tag ... end` in `Type.Id.make`).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `ext` - Surface [`TypeExtension`].
///
/// # Returns
/// Ordered `(constructor_name, stamp_ssa)` pairs to export as dynamic module slots.
pub fn register_type_ext_meta_with_stamps(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    ext: &TypeExtension,
) -> Vec<(String, SsaVal)> {
    register_type_ext_meta(ctx, ext);
    let is_eff = ext.path.name.as_str() == "t"
        && ext
            .path
            .module_path
            .as_ref()
            .is_some_and(|mp| format_mod_path_flat(mp) == "Effect");
    if ctx.dynamic_scope_depth == 0 || is_eff {
        return Vec::new();
    }
    let mut stamps = Vec::with_capacity(ext.constructors.len());
    for c in &ext.constructors {
        let cname = c.name.as_str().to_owned();
        let dyn_id = fb.hloml().external_call(
            "%fresh_exn_id",
            AttrFlag::Enabled,
            &[],
            MlirType::Hloml(HlomlType::Int),
        );
        ctx.val_env.insert(format!("$exn_stamp${cname}"), dyn_id);
        stamps.push((cname, dyn_id));
    }
    stamps
}

/// Registers a standalone `exception` declaration in `ctx.ctors` and emits its generative identity slot.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `exn` - Surface [`ExceptionDecl`].
///
/// # Returns
/// `!hloml.adt` or dynamic stamp [`SsaVal`] for the exception slot.
pub fn register_exception_meta(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    exn: &ExceptionDecl,
) -> SsaVal {
    let (arity, inline_fields) = match &exn.kind {
        ExceptionDeclKind::Constructor {
            args: ConstructorArgs::InlineRecord(flds),
            ..
        } => {
            let names: Vec<String> = flds.iter().map(|f| f.name.as_str().to_owned()).collect();
            let has_mutable_field = flds.iter().any(|f| {
                f.mutable_flag == MutableFlag::Mutable
                    || detect_atomic_field(ctx, f) == AtomicFieldFlag::Atomic
            });
            for (idx, f) in flds.iter().enumerate() {
                ctx.fields.insert(
                    f.name.as_str().to_owned(),
                    FieldDesc {
                        slot_index: i64::try_from(idx).unwrap_or(0),
                        atomic: AtomicFieldFlag::Standard,
                        unboxed: UnboxedFlag::Boxed,
                        has_mutable_field,
                        is_flat_float: false,
                        all_fields: names.clone(),
                    },
                );
            }
            (flds.len(), names)
        }
        ExceptionDeclKind::Constructor {
            args: ConstructorArgs::Tuple(ts),
            ..
        } => (ts.len(), Vec::new()),
        ExceptionDeclKind::Rebind(_) => (1, Vec::new()),
    };
    let ename = exn.name.as_str();
    ctx.ctors.insert(
        ename.to_owned(),
        CtorDesc {
            runtime_tag: 0,
            arity,
            unboxed: UnboxedFlag::Boxed,
            flavor: CtorFlavor::Exn,
            inline_fields,
        },
    );
    if ctx.dynamic_scope_depth > 0 {
        let dyn_id = fb.hloml().external_call(
            "%fresh_exn_id",
            AttrFlag::Enabled,
            &[],
            MlirType::Hloml(HlomlType::Int),
        );
        ctx.val_env.insert(format!("$exn_stamp${ename}"), dyn_id);
        return dyn_id;
    }
    fb.hloml().make_exn(ename, &[])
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
    let (arrow_arity, arrow_elig) = classify_external_arrow_arity(ctx, ext.ty);
    let (arity, eligibility) = match prim.as_str() {
        "%identity" | "%opaque" | "%obj_magic" | "%obj_size" | "%obj_tag" | "%obj_is_int"
        | "%field0" | "%field1" | "%raise" | "%raise_notrace" | "%reraise" | "%negint"
        | "%boolnot" | "%bswap16" | "%bswap_int32" | "%bswap_int64" | "%bswap_native" => {
            (1, arrow_elig)
        }
        _ => (arrow_arity, arrow_elig),
    };
    let ret_ty = MlirType::Hloml(HlomlType::Val);
    let sem_sig_ty = ctx
        .typed
        .sig_body
        .values
        .get(&name)
        .map(|sv| sv.scheme.body);
    let explicit_abi = extract_external_c_abi_sig(ctx, ext.ty, sem_sig_ty, &ext.attrs);
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    let (abi_sig, wasm_import, wasm_unit_domain) =
        match wasm_ffi::extract_external_wasm_import(ctx.typed, ctx.ast, ext, &[]) {
            Some((imp, wasm_sig, sole_unit)) => (
                explicit_abi.or(Some(wasm_sig)),
                Some((imp.import_module, imp.import_name)),
                if sole_unit {
                    AttrFlag::Enabled
                } else {
                    AttrFlag::Disabled
                },
            ),
            None => (explicit_abi, None, AttrFlag::Disabled),
        };
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    let (abi_sig, wasm_import, wasm_unit_domain) = (explicit_abi, None, AttrFlag::Disabled);
    let ext_desc = ExternalDesc {
        primitive: prim,
        noalloc,
        arity,
        ret_ty,
        abi_sig,
        wasm_import,
        wasm_unit_domain,
    };
    ctx.externals.insert(name.clone(), ext_desc.clone());
    let stub_sym = ctx.fresh_symbol("ext_wrap");
    let effective_arity = arity.max(1);
    let arg_tys = vec![MlirType::Hloml(HlomlType::Val); effective_arity];
    let mut wrap_fb =
        FunctionBuilder::new(&stub_sym, SymbolVisibility::Private, &arg_tys, &[ret_ty]);
    let call_args: Vec<SsaVal> = if arity == 0 || ext_desc.wasm_unit_domain == AttrFlag::Enabled {
        Vec::new()
    } else {
        wrap_fb.entry_args().to_vec()
    };
    let res = emit_hloml_external_call(&mut wrap_fb, &ext_desc, &call_args, ret_ty);
    wrap_fb.func_return(&[res]);
    ctx.module_builder.add_function(wrap_fb.finish());

    let cl = fb
        .hloml()
        .make_closure(&stub_sym, i64::try_from(effective_arity).unwrap_or(1), &[]);
    let final_elig = if arity == 0 {
        ocmx_lower::DirectEntryEligibility::Ineligible
    } else {
        eligibility
    };
    let z_ext = ZeroCapFn {
        sym: stub_sym,
        leading_opt_labels: Vec::new(),
        semantic_param_tys: arg_tys.clone(),
        param_tys: arg_tys,
        ret_ty,
        eligibility: final_elig,
        defining_ssa_id: Some(cl.id),
        unboxed_worker: None,
    };
    if ctx.dynamic_scope_depth == 0 && !ctx.active_mod_prefix.is_empty() {
        let qual_key = format!("{}.{name}", ctx.active_mod_prefix.join("."));
        ctx.nested_zero_cap_fns.insert(qual_key, z_ext.clone());
    }
    ctx.zero_cap_fns.insert(name.clone(), z_ext);
    ctx.val_env.insert(name.clone(), cl);
    (name, cl)
}

/// Emits `hloml.external_call` carrying optional `@@abi:<sig>` and `[@@wasm_import]` metadata.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `ext` - Resolved [`ExternalDesc`].
/// * `args` - Lowered argument [`SsaVal`]s.
/// * `ret_ty` - Lowered return [`MlirType`].
///
/// # Returns
/// Result [`SsaVal`].
fn emit_hloml_external_call(
    fb: &mut FunctionBuilder,
    ext: &ExternalDesc,
    args: &[SsaVal],
    ret_ty: MlirType,
) -> SsaVal {
    let encoded_prim = ext.abi_sig.as_ref().map_or_else(
        || ext.primitive.clone(),
        |sig| format!("{}@@abi:{sig}", ext.primitive),
    );
    if let Some((imp_mod, imp_name)) = &ext.wasm_import {
        let call_ops: &[SsaVal] = if ext.wasm_unit_domain == AttrFlag::Enabled {
            &[]
        } else {
            args
        };
        return fb.emit_op1(
            "hloml.external_call",
            call_ops,
            vec![
                (String::from("primitive"), MlirAttr::Str(encoded_prim)),
                (String::from("noalloc"), MlirAttr::Flag(ext.noalloc)),
                (
                    String::from("wasm_import_module"),
                    MlirAttr::Str(imp_mod.clone()),
                ),
                (
                    String::from("wasm_import_name"),
                    MlirAttr::Str(imp_name.clone()),
                ),
            ],
            ret_ty,
        );
    }
    fb.hloml()
        .external_call(&encoded_prim, ext.noalloc, args, ret_ty)
}

/// Unboxed/untagged C ABI scalar classification.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CScalarKind {
    /// IEEE-754 `double` (`"f64"`).
    Float64,
    /// 32-bit integer (`"i32"`).
    Int32,
    /// 64-bit integer (`"i64"`).
    Int64,
    /// Word-sized native integer (`"nat"`).
    Nativeint,
    /// 63-bit OCaml `int` untagged to `intnat` (`"untagged"`).
    Int63,
}

/// Maps an [`MlirType`] to [`CScalarKind`] when it is an unboxable or untaggable scalar.
///
/// # Arguments
/// * `ty` - Lowered [`MlirType`].
///
/// # Returns
/// `Some(CScalarKind)` for scalar `hloml` types, else `None`.
const fn mlir_type_to_c_scalar(ty: MlirType) -> Option<CScalarKind> {
    match ty {
        MlirType::Hloml(HlomlType::Float) => Some(CScalarKind::Float64),
        MlirType::Hloml(HlomlType::Int32) => Some(CScalarKind::Int32),
        MlirType::Hloml(HlomlType::Int64) => Some(CScalarKind::Int64),
        MlirType::Hloml(HlomlType::Nativeint) => Some(CScalarKind::Nativeint),
        MlirType::Hloml(HlomlType::Int) => Some(CScalarKind::Int63),
        MlirType::Hloml(_) | MlirType::Oml(_) | MlirType::Builtin(_) => None,
    }
}

/// Resolves a surface constructor path (`float`, `Float.t`, `Stdlib.Int64.t`, or nominal scalar alias)
/// to its underlying [`CScalarKind`] for C FFI `[@unboxed]` / `[@untagged]` classification.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `path` - Surface [`QualIdent<LowerIdent>`].
///
/// # Returns
/// `Some(CScalarKind)` when `path` denotes an unboxable/untaggable scalar type or alias.
fn resolve_surface_c_scalar_type(
    ctx: &LowerCtx<'_>,
    path: &QualIdent<LowerIdent>,
) -> Option<CScalarKind> {
    let tname = path.name.as_str();
    let direct = path.module_path.as_ref().map_or_else(
        || match tname {
            "float" => Some(CScalarKind::Float64),
            "int32" => Some(CScalarKind::Int32),
            "int64" => Some(CScalarKind::Int64),
            "nativeint" => Some(CScalarKind::Nativeint),
            "int" => Some(CScalarKind::Int63),
            _ => None,
        },
        |mp| match (format_mod_path_flat(mp).as_str(), tname) {
            ("Float" | "Stdlib.Float", "t") | ("Stdlib", "float") => Some(CScalarKind::Float64),
            ("Int32" | "Stdlib.Int32", "t") | ("Stdlib", "int32") => Some(CScalarKind::Int32),
            ("Int64" | "Stdlib.Int64", "t") | ("Stdlib", "int64") => Some(CScalarKind::Int64),
            ("Nativeint" | "Stdlib.Nativeint", "t") | ("Stdlib", "nativeint") => {
                Some(CScalarKind::Nativeint)
            }
            ("Int" | "Stdlib.Int", "t") | ("Stdlib", "int") => Some(CScalarKind::Int63),
            _ => None,
        },
    );
    if direct.is_some() {
        return direct;
    }
    for (stamp, decl) in ctx.typed.arena.type_decls_iter() {
        let leaf_name = decl
            .display_name
            .rsplit('.')
            .next()
            .unwrap_or(decl.display_name.as_str());
        if leaf_name == tname && decl.param_vars.is_empty() {
            let lowered = decl.manifest.map_or_else(
                || lower_constr_stamp(&ctx.typed.arena, *stamp, &[]),
                |mid| lower_type_id(&ctx.typed.arena, mid),
            );
            if let Some(kind) = mlir_type_to_c_scalar(lowered) {
                return Some(kind);
            }
        }
    }
    None
}

/// Classifies a single `external` parameter or return [`TypeExprId`] under `[@unboxed]` / `[@untagged]`.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `ty_id` - Surface [`TypeExprId`].
/// * `sem_ty` - Optional semantic [`TypeId`] resolved from the elaborated signature.
/// * `default_unboxed` - Declaration-level `[@@unboxed]` flag.
/// * `default_untagged` - Declaration-level `[@@untagged]` flag.
///
/// # Returns
/// Canonical ABI tag (`"f64"`, `"i32"`, `"i64"`, `"nat"`, `"untagged"`, or `"val"`).
fn classify_c_abi_type(
    ctx: &LowerCtx<'_>,
    mut ty_id: TypeExprId,
    sem_ty: Option<TypeId>,
    default_unboxed: bool,
    default_untagged: bool,
) -> &'static str {
    let mut is_unboxed = default_unboxed;
    let mut is_untagged = default_untagged;
    let mut constr_path = None;
    while let Ok(tnode) = ctx.ast.get(ty_id) {
        is_unboxed |= attrs_have(&tnode.attrs, "unboxed");
        is_untagged |= attrs_have(&tnode.attrs, "untagged");
        if let TypeExpr::Alias { ty, .. } | TypeExpr::Poly { body: ty, .. } = &tnode.kind {
            ty_id = *ty;
        } else {
            if let TypeExpr::Constr { path, args } = &tnode.kind
                && args.is_empty()
            {
                constr_path = Some(path.clone());
            }
            break;
        }
    }
    if !is_unboxed && !is_untagged {
        return "val";
    }
    let sem_scalar =
        sem_ty.and_then(|tid| mlir_type_to_c_scalar(lower_type_id(&ctx.typed.arena, tid)));
    let surf_scalar = constr_path
        .as_ref()
        .and_then(|p| resolve_surface_c_scalar_type(ctx, p));
    let Some(scalar) = surf_scalar.or(sem_scalar) else {
        return "val";
    };
    match scalar {
        CScalarKind::Int63 if is_untagged => "untagged",
        CScalarKind::Float64 if is_unboxed => "f64",
        CScalarKind::Int32 if is_unboxed => "i32",
        CScalarKind::Int64 if is_unboxed => "i64",
        CScalarKind::Nativeint if is_unboxed => "nat",
        CScalarKind::Int63
        | CScalarKind::Float64
        | CScalarKind::Int32
        | CScalarKind::Int64
        | CScalarKind::Nativeint => "val",
    }
}

/// Steps one semantic arrow `(domain, codomain)` on `sem_ty`, returning `(Some(domain), Some(codomain))`.
///
/// # Arguments
/// * `arena` - Semantic [`TypeArena`].
/// * `sem_ty` - Optional active semantic arrow [`TypeId`].
///
/// # Returns
/// Pair `(domain_ty, next_codomain_ty)`.
fn step_sem_arrow(arena: &TypeArena, sem_ty: Option<TypeId>) -> (Option<TypeId>, Option<TypeId>) {
    let Some(tid) = sem_ty else {
        return (None, None);
    };
    let root = arena.peel_aliases_and_links(tid);
    if let Ok(Ty::Arrow {
        domain, codomain, ..
    }) = arena.get(root)
    {
        (Some(*domain), Some(*codomain))
    } else {
        (None, None)
    }
}

/// Extracts `"arg0,arg1,...->ret"` when an `external` declaration carries `[@unboxed]` or `[@untagged]`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `ty_id` - Surface [`TypeExprId`].
/// * `sem_ty` - Optional semantic arrow [`TypeId`] from `typed.sig_body`.
/// * `item_attrs` - Declaration-level [`Attribute`] slice.
///
/// # Returns
/// `Some(sig_str)` when at least one parameter or return position is unboxed/untagged, else `None`.
fn extract_external_c_abi_sig(
    ctx: &LowerCtx<'_>,
    mut ty_id: TypeExprId,
    mut sem_ty: Option<TypeId>,
    item_attrs: &[Attribute],
) -> Option<String> {
    let all_unboxed = attrs_have(item_attrs, "unboxed");
    let all_untagged = attrs_have(item_attrs, "untagged");
    let mut arg_tags = Vec::new();
    while let Ok(node) = ctx.ast.get(ty_id) {
        if let TypeExpr::Arrow {
            domain, codomain, ..
        } = &node.kind
        {
            let (sem_dom, sem_cod) = step_sem_arrow(&ctx.typed.arena, sem_ty);
            arg_tags.push(classify_c_abi_type(
                ctx,
                *domain,
                sem_dom,
                all_unboxed,
                all_untagged,
            ));
            ty_id = *codomain;
            sem_ty = sem_cod;
        } else if let TypeExpr::Poly { body, .. } = &node.kind {
            ty_id = *body;
        } else {
            break;
        }
    }
    let ret_tag = classify_c_abi_type(ctx, ty_id, sem_ty, all_unboxed, all_untagged);
    let any_special = ret_tag != "val" || arg_tags.iter().any(|&t| t != "val");
    any_special.then(|| format!("{}->{ret_tag}", arg_tags.join(",")))
}

/// Counts arrow parameters and checks whether all parameter labels are positional (`Nolabel`)
/// on a surface `TypeExprId` for `external` wrapper generation and `.ocmx` eligibility.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `ty_id` - Surface [`TypeExprId`].
///
/// # Returns
/// Pair `(arrow_arity, DirectEntryEligibility)`.
fn classify_external_arrow_arity(
    ctx: &LowerCtx<'_>,
    mut ty_id: TypeExprId,
) -> (usize, ocmx_lower::DirectEntryEligibility) {
    let mut count: usize = 0;
    let mut elig = ocmx_lower::DirectEntryEligibility::Eligible;
    while let Ok(node) = ctx.ast.get(ty_id) {
        match &node.kind {
            TypeExpr::Arrow {
                label, codomain, ..
            } => {
                if !matches!(label, ParamLabel::Nolabel) {
                    elig = ocmx_lower::DirectEntryEligibility::Ineligible;
                }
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
            | TypeExpr::Package(_)
            | TypeExpr::Extension { .. } => break,
        }
    }
    (count, elig)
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
                IntSuffix::Int32 => {
                    let low32 =
                        u32::try_from(parsed.cast_unsigned() & 0xFFFF_FFFF_u64).unwrap_or(0);
                    hb.box_int32(low32.cast_signed())
                }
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
/// * `span` - Reference [`SourceSpan`] used for `#line`-resolved `__LINE__` / `__FILE__` / `__LOC__` / `__POS__`.
/// * `expected_ty` - Expected [`MlirType`] at the reference site.
///
/// # Returns
/// Resolved [`SsaVal`].
pub fn lower_ident_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    qual: &QualIdent<ValueName>,
    span: SourceSpan,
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
        if let Some(z) = resolve_zero_cap_fn(ctx, &key).cloned() {
            let arity = i64::try_from(z.param_tys.len()).unwrap_or(1);
            let cl = fb.hloml().make_closure(&z.sym, arity, &[]);
            return fb.hloml().coerce_to(cl, expected_ty);
        }
        if let Some((c, None)) = ctx.const_bindings.get(&key).cloned() {
            let cv = lower_constant(fb, &c);
            return fb.hloml().coerce_to(cv, expected_ty);
        }
        if let Some(self_ctx) = &ctx.active_self
            && let Some(&slot) = self_ctx.ivar_slots.get(&key)
        {
            let base_idx = fb.hloml().const_int(slot);
            let idx = self_ctx.slot_delta.map_or(base_idx, |d| {
                fb.hloml().int_binop(HlomlIntBinOp::Add, base_idx, d)
            });
            return fb
                .hloml()
                .project_field(self_ctx.self_obj, idx, expected_ty);
        }
        if let Some(loc_val) = try_lower_location_macro(ctx, fb, &key, span, expected_ty) {
            return loc_val;
        }
    }
    let full_key = match &qual.module_path {
        Some(mp) => format!("{}.{key}", format_mod_path_resolved(ctx, mp)),
        None => key,
    };
    synthesize_builtin_value(ctx, fb, &full_key, expected_ty)
}

/// Lowers OCaml built-in `#line`-aware location identifiers (`__LINE__`, `__FILE__`, `__MODULE__`, `__LOC__`, `__FUNCTION__`, `__POS__`).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `key` - Unqualified identifier name.
/// * `span` - Reference [`SourceSpan`].
/// * `expected_ty` - Expected [`MlirType`].
///
/// # Returns
/// `Some(SsaVal)` when `key` is a built-in location identifier, else `None`.
fn try_lower_location_macro(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    key: &str,
    span: SourceSpan,
    expected_ty: MlirType,
) -> Option<SsaVal> {
    let loc = ctx.typed.source_map.resolve_offset(span.start());
    let end_loc = ctx.typed.source_map.resolve_offset(span.end());
    let file_s = loc.file.display().to_string();
    let line_i = i64::try_from(loc.line.get()).unwrap_or(1);
    let col_start = i64::try_from(loc.column.get().saturating_sub(1)).unwrap_or(0);
    let col_end = i64::try_from(end_loc.column.get().saturating_sub(1)).unwrap_or(col_start);
    let raw = match key {
        "__LINE__" => fb.hloml().const_int(line_i),
        "__FILE__" => fb.hloml().const_string(&file_s),
        "__MODULE__" | "__FUNCTION__" => fb.hloml().const_string(&ctx.typed.unit_name),
        "__LOC__" => fb.hloml().const_string(&format!(
            "File \"{file_s}\", line {line_i}, characters {col_start}-{col_end}"
        )),
        "__POS__" => {
            let fs = fb.hloml().const_string(&file_s);
            let li = fb.hloml().const_int(line_i);
            let cs = fb.hloml().const_int(col_start);
            let ce = fb.hloml().const_int(col_end);
            fb.hloml().construct_tuple(&[fs, li, cs, ce])
        }
        _ => return None,
    };
    Some(fb.hloml().coerce_to(raw, expected_ty))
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
        if let Some(binop) = classify_first_class_arith_binop(key) {
            let sym = ctx.fresh_symbol("prim_fn");
            let elem_ty = match binop {
                FirstClassArithBinOp::Float(_) => MlirType::Hloml(HlomlType::Float),
                FirstClassArithBinOp::Int(_) => MlirType::Hloml(HlomlType::Int),
            };
            let mut pfb = FunctionBuilder::new(
                &sym,
                SymbolVisibility::Private,
                &[elem_ty, elem_ty],
                &[elem_ty],
            );
            let args = pfb.entry_args().to_vec();
            let a0 = args
                .first()
                .copied()
                .unwrap_or(SsaVal { id: 0, ty: elem_ty });
            let a1 = args.get(1).copied().unwrap_or(a0);
            let out = match binop {
                FirstClassArithBinOp::Float(fop) => pfb.hloml().float_binop(fop, a0, a1),
                FirstClassArithBinOp::Int(iop) => pfb.hloml().int_binop(iop, a0, a1),
            };
            pfb.func_return(&[out]);
            ctx.module_builder.add_function(pfb.finish());
            return fb.hloml().make_closure(&sym, 2, &[]);
        }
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
/// * `call_expr_id` - Enclosing `Expr::Apply` [`ExprId`].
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
    call_expr_id: ExprId,
    func_id: ExprId,
    args: &[CallArg],
    res_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    let Expr::Ident(qual) = &ctx.ast.get(func_id)?.kind.clone() else {
        return Ok(None);
    };
    let name = value_name_str(&qual.name);
    let mod_prefix = qual
        .module_path
        .as_ref()
        .map(|mp| format_mod_path_resolved(ctx, mp));

    if mod_prefix.is_none()
        && let Some(ext) = ctx.externals.get(&name).cloned()
        && args.len() == ext.arity
    {
        let mut eval_args = Vec::with_capacity(args.len());
        for a in args {
            eval_args.push(lower_expr(ctx, fb, a.expr)?);
        }
        return Ok(Some(emit_hloml_external_call(fb, &ext, &eval_args, res_ty)));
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
            return try_lower_qualified_intrinsic(
                ctx,
                fb,
                call_expr_id,
                prefix,
                &name,
                args,
                res_ty,
            );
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
        if matches!(pred, HlomlCmpPred::StructEq | HlomlCmpPred::StructNe)
            && (ctx.typed.expr_scalar_eq_hint(lhs_id) == ScalarEqHint::ImmediateScalar
                || ctx.typed.expr_scalar_eq_hint(rhs_id) == ScalarEqHint::ImmediateScalar)
        {
            return Ok(Some(emit_immediate_scalar_cmp(fb, pred, l, r)));
        }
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
    if matches!(op, "-" | "-.") && res_ty == MlirType::Hloml(HlomlType::Closure) {
        return Ok(None);
    }
    match op {
        "~-" | "-" => {
            if let Expr::Constant(Constant::Int(raw_txt, suffix)) = &ctx.ast.get(arg_id)?.kind {
                let negated = raw_txt
                    .strip_prefix('-')
                    .map_or_else(|| format!("-{raw_txt}"), str::to_owned);
                return Ok(Some(lower_constant(fb, &Constant::Int(negated, *suffix))));
            }
            let v = lower_expr(ctx, fb, arg_id)?;
            let out = if res_ty == MlirType::Hloml(HlomlType::Float) {
                fb.hloml().float_neg(v)
            } else if res_ty == MlirType::Hloml(HlomlType::Int32) {
                fb.hloml()
                    .external_call("%int32_neg", AttrFlag::Disabled, &[v], res_ty)
            } else if res_ty == MlirType::Hloml(HlomlType::Int64) {
                fb.hloml()
                    .external_call("%int64_neg", AttrFlag::Disabled, &[v], res_ty)
            } else if res_ty == MlirType::Hloml(HlomlType::Nativeint) {
                fb.hloml()
                    .external_call("%nativeint_neg", AttrFlag::Disabled, &[v], res_ty)
            } else {
                fb.hloml().int_neg(v)
            };
            Ok(Some(out))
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
        "incr" | "decr" => {
            let cell = lower_expr(ctx, fb, arg_id)?;
            let zero = fb.hloml().const_int(0);
            let cur = fb
                .hloml()
                .project_field(cell, zero, MlirType::Hloml(HlomlType::Int));
            let one = fb.hloml().const_int(1);
            let bin = if op == "incr" {
                HlomlIntBinOp::Add
            } else {
                HlomlIntBinOp::Sub
            };
            let next = fb.hloml().int_binop(bin, cur, one);
            Ok(Some(fb.hloml().mutate_field(cell, zero, next)))
        }
        "raise" | "raise_notrace" => {
            let exn = lower_expr(ctx, fb, arg_id)?;
            Ok(Some(fb.hloml().raise(exn, res_ty)))
        }
        "float_of_int" | "float" => {
            let v = lower_expr(ctx, fb, arg_id)?;
            Ok(Some(fb.hloml().external_call(
                "%floatofint",
                AttrFlag::Disabled,
                &[v],
                MlirType::Hloml(HlomlType::Float),
            )))
        }
        "int_of_float" | "truncate" => {
            let v = lower_expr(ctx, fb, arg_id)?;
            Ok(Some(fb.hloml().external_call(
                "%intoffloat",
                AttrFlag::Disabled,
                &[v],
                MlirType::Hloml(HlomlType::Int),
            )))
        }
        _ => Ok(None),
    }
}

/// Wraps an OCaml 5 `effc : 'a Effect.t -> (('a, 'b) continuation -> 'c) option` closure into a
/// `(eff, cont)` tuple-accepting closure forwarding `None` via `%reperform`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Enclosing [`FunctionBuilder`].
/// * `user_effc` - User `effc` closure [`SsaVal`].
/// * `cont_ty` - Continuation [`MlirType`] (`ContDeep` or `ContShallow`).
/// * `res_ty` - Handler result [`MlirType`].
///
/// # Returns
/// Wrapped `!hloml.closure` [`SsaVal`].
fn wrap_option_effc_closure(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    user_effc: SsaVal,
    cont_ty: MlirType,
    res_ty: MlirType,
) -> SsaVal {
    let cl_ty = MlirType::Hloml(HlomlType::Closure);
    let tuple_ty = MlirType::Hloml(HlomlType::Tuple);
    let adt_ty = MlirType::Hloml(HlomlType::Adt);
    let sym = ctx.fresh_symbol("opt_effc");
    let mut sub_fb = FunctionBuilder::new(
        &sym,
        SymbolVisibility::Private,
        &[cl_ty, tuple_ty],
        &[res_ty],
    );
    let entry = sub_fb.entry_args().to_vec();
    let ec_cap = entry
        .first()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: cl_ty });
    let pair_arg = entry.get(1).copied().unwrap_or(SsaVal {
        id: 1,
        ty: tuple_ty,
    });

    let i0 = sub_fb.hloml().const_int(0);
    let i1 = sub_fb.hloml().const_int(1);
    let eff_v = sub_fb
        .hloml()
        .project_field(pair_arg, i0, MlirType::Hloml(HlomlType::Effect));
    let cont_v = sub_fb.hloml().project_field(pair_arg, i1, cont_ty);
    let opt = sub_fb.hloml().apply(ec_cap, &[eff_v], adt_ty);
    let tag = sub_fb.hloml().read_tag(opt);
    let some_disc = sub_fb.hloml().const_int(4096);
    let is_some = sub_fb.hloml().cmp(HlomlCmpPred::StructEq, tag, some_disc);
    let is_some_i1 = sub_fb.hloml().bool_to_i1(is_some);

    let (some_blk, _) = sub_fb.create_block(&[]);
    let (none_blk, _) = sub_fb.create_block(&[]);
    let (join_blk, join_args) = sub_fb.create_block(&[res_ty]);
    sub_fb.cf_cond_br(is_some_i1, some_blk, &[], none_blk, &[]);

    let _ = sub_fb.switch_to_block(some_blk);
    let clause = sub_fb.hloml().project_field(opt, i0, cl_ty);
    let some_ans = sub_fb.hloml().apply(clause, &[cont_v], res_ty);
    sub_fb.cf_br(join_blk, &[some_ans]);

    let _ = sub_fb.switch_to_block(none_blk);
    let none_ans =
        sub_fb
            .hloml()
            .external_call("%reperform", AttrFlag::Disabled, &[eff_v, cont_v], res_ty);
    sub_fb.cf_br(join_blk, &[none_ans]);

    let _ = sub_fb.switch_to_block(join_blk);
    let final_ans = join_args.first().copied().unwrap_or(some_ans);
    sub_fb.func_return(&[final_ans]);
    ctx.module_builder.add_function(sub_fb.finish());

    fb.hloml().make_closure(&sym, 1, &[user_effc])
}

/// Handler-wrapping `Effect` intrinsic requiring [`wrap_option_effc_closure`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HandlerIntrinsic {
    /// `Effect.Deep.match_with f x h`
    DeepMatch,
    /// `Effect.Deep.try_with f x h`
    DeepTry,
    /// `Effect.Shallow.continue_with k v h`
    ShallowContinue,
}

/// Direct `hloml` intrinsic operation lowered without handler-record projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SimpleIntrinsic {
    /// `Effect.perform eff`
    EffectPerform,
    /// `Effect.Deep.continue k v`
    EffectDeepContinue,
    /// `Effect.Deep.discontinue k exn`
    EffectDeepDiscontinue,
    /// `Effect.Shallow.fiber f`
    EffectShallowFiber,
    /// `Domain.spawn f`
    DomainSpawn,
    /// `Domain.join d`
    DomainJoin,
    /// `Domain.DLS.get k`
    DomainDlsGet,
    /// `Domain.DLS.set k v`
    DomainDlsSet,
    /// `Atomic.make v`
    AtomicMake,
    /// `Atomic.get a`
    AtomicGet,
    /// `Atomic.set a v`
    AtomicSet,
    /// `Atomic.exchange a v`
    AtomicExchange,
    /// `Atomic.compare_and_set a exp des`
    AtomicCas,
    /// `Atomic.fetch_and_add a d`
    AtomicFetchAdd,
    /// `Atomic.Loc.get loc`
    AtomicLocGet,
    /// `Atomic.Loc.set loc v`
    AtomicLocSet,
    /// `Atomic.Loc.exchange loc v`
    AtomicLocExchange,
    /// `Atomic.Loc.compare_and_set loc exp des`
    AtomicLocCas,
    /// `Atomic.Loc.fetch_and_add loc d`
    AtomicLocFaa,
    /// `Lazy.force lz`
    LazyForce,
    /// `Lazy.from_fun f`
    LazyFromFun,
    /// `Lazy.from_val v`
    LazyFromVal,
    /// `Lazy.is_val lz`
    LazyIsVal,
    /// `Oo.id obj`
    OoId,
    /// `Oo.copy obj`
    OoCopy,
}

/// Strongly typed module-qualified `hloml` intrinsic operation recognized by [`classify_qualified_intrinsic`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QualifiedIntrinsic {
    /// Handler-wrapping `Effect.Deep.match_with` or `Effect.Shallow.continue_with`.
    Handler(HandlerIntrinsic),
    /// Direct `hloml` operation.
    Simple(SimpleIntrinsic),
}

/// Classifies `(prefix, name, arity)` into a [`QualifiedIntrinsic`] before lowering call arguments.
///
/// # Arguments
/// * `prefix` - Dotted module prefix.
/// * `name` - Function name.
/// * `arity` - Call argument count.
///
/// # Returns
/// `Some(QualifiedIntrinsic)` when `(prefix, name, arity)` maps to a direct `hloml` op.
fn classify_qualified_intrinsic(
    prefix: &str,
    name: &str,
    arity: usize,
) -> Option<QualifiedIntrinsic> {
    match (prefix, name, arity) {
        ("Effect.Deep", "match_with", 3) => {
            Some(QualifiedIntrinsic::Handler(HandlerIntrinsic::DeepMatch))
        }
        ("Effect.Deep", "try_with", 3) => {
            Some(QualifiedIntrinsic::Handler(HandlerIntrinsic::DeepTry))
        }
        ("Effect.Shallow", "continue_with", 3) => Some(QualifiedIntrinsic::Handler(
            HandlerIntrinsic::ShallowContinue,
        )),
        ("Effect", "perform", 1) => {
            Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::EffectPerform))
        }
        ("Effect.Deep", "continue", 2) => Some(QualifiedIntrinsic::Simple(
            SimpleIntrinsic::EffectDeepContinue,
        )),
        ("Effect.Deep", "discontinue", 2) => Some(QualifiedIntrinsic::Simple(
            SimpleIntrinsic::EffectDeepDiscontinue,
        )),
        ("Effect.Shallow", "fiber", 1) => Some(QualifiedIntrinsic::Simple(
            SimpleIntrinsic::EffectShallowFiber,
        )),
        ("Domain", "spawn", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::DomainSpawn)),
        ("Domain", "join", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::DomainJoin)),
        ("Domain.DLS", "get", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::DomainDlsGet)),
        ("Domain.DLS", "set", 2) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::DomainDlsSet)),
        ("Atomic", "make", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::AtomicMake)),
        ("Atomic", "get", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::AtomicGet)),
        ("Atomic", "set", 2) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::AtomicSet)),
        ("Atomic", "exchange", 2) => {
            Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::AtomicExchange))
        }
        ("Atomic", "compare_and_set", 3) => {
            Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::AtomicCas))
        }
        ("Atomic", "fetch_and_add", 2) => {
            Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::AtomicFetchAdd))
        }
        ("Atomic.Loc", "get", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::AtomicLocGet)),
        ("Atomic.Loc", "set", 2) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::AtomicLocSet)),
        ("Atomic.Loc", "exchange", 2) => Some(QualifiedIntrinsic::Simple(
            SimpleIntrinsic::AtomicLocExchange,
        )),
        ("Atomic.Loc", "compare_and_set", 3) => {
            Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::AtomicLocCas))
        }
        ("Atomic.Loc", "fetch_and_add", 2) => {
            Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::AtomicLocFaa))
        }
        ("Lazy", "force", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::LazyForce)),
        ("Lazy", "from_fun", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::LazyFromFun)),
        ("Lazy", "from_val", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::LazyFromVal)),
        ("Lazy", "is_val", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::LazyIsVal)),
        ("Oo", "id", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::OoId)),
        ("Oo", "copy", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::OoCopy)),
        _ => None,
    }
}

/// Emits `hloml.cmp` tagged with `eq_hint = "immediate_scalar"` for immediate scalar `=` / `<>`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `pred` - [`HlomlCmpPred`] (`StructEq` or `StructNe`).
/// * `lhs` - Lowered left [`SsaVal`].
/// * `rhs` - Lowered right [`SsaVal`].
///
/// # Returns
/// `!hloml.bool` [`SsaVal`].
fn emit_immediate_scalar_cmp(
    fb: &mut FunctionBuilder,
    pred: HlomlCmpPred,
    lhs: SsaVal,
    rhs: SsaVal,
) -> SsaVal {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let pair = if lhs.ty == rhs.ty {
        [lhs, rhs]
    } else {
        let l = fb.hloml().coerce_to(lhs, val_ty);
        let r = fb.hloml().coerce_to(rhs, val_ty);
        [l, r]
    };
    fb.emit_op1(
        "hloml.cmp",
        &pair,
        vec![
            (
                String::from("predicate"),
                MlirAttr::Str(pred.as_str().to_owned()),
            ),
            (
                String::from("eq_hint"),
                MlirAttr::Str(ScalarEqHint::ImmediateScalar.as_attr_str().to_owned()),
            ),
        ],
        MlirType::Hloml(HlomlType::Bool),
    )
}

/// Emits a [`SimpleIntrinsic`] over pre-lowered operand [`SsaVal`]s.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `kind` - Resolved [`SimpleIntrinsic`].
/// * `a0` - First operand [`SsaVal`].
/// * `a1` - Second operand [`SsaVal`].
/// * `a2` - Third operand [`SsaVal`].
/// * `res_ty` - Result [`MlirType`].
///
/// # Returns
/// Emitted [`SsaVal`].
fn emit_simple_qualified_intrinsic(
    fb: &mut FunctionBuilder,
    kind: SimpleIntrinsic,
    a0: SsaVal,
    a1: SsaVal,
    a2: SsaVal,
    res_ty: MlirType,
) -> SsaVal {
    let mut hb = fb.hloml();
    match kind {
        SimpleIntrinsic::EffectPerform => hb.perform(a0, res_ty),
        SimpleIntrinsic::EffectDeepContinue => hb.continue_deep(a0, a1, res_ty),
        SimpleIntrinsic::EffectDeepDiscontinue => hb.discontinue_deep(a0, a1, res_ty),
        SimpleIntrinsic::EffectShallowFiber => hb.fiber_shallow(a0),
        SimpleIntrinsic::DomainSpawn => hb.domain_spawn(a0),
        SimpleIntrinsic::DomainJoin => hb.domain_join(a0, res_ty),
        SimpleIntrinsic::DomainDlsGet => hb.dls_get(a0, res_ty),
        SimpleIntrinsic::DomainDlsSet => hb.dls_set(a0, a1),
        SimpleIntrinsic::AtomicMake => hb.atomic_make(a0),
        SimpleIntrinsic::AtomicGet => hb.atomic_get(a0, res_ty),
        SimpleIntrinsic::AtomicSet => hb.atomic_set(a0, a1),
        SimpleIntrinsic::AtomicExchange => hb.atomic_exchange(a0, a1, res_ty),
        SimpleIntrinsic::AtomicCas => hb.atomic_cas(a0, a1, a2),
        SimpleIntrinsic::AtomicFetchAdd => hb.atomic_fetch_add(a0, a1),
        SimpleIntrinsic::AtomicLocGet => hb.atomic_loc_get(a0, res_ty),
        SimpleIntrinsic::AtomicLocSet => hb.atomic_loc_set(a0, a1),
        SimpleIntrinsic::AtomicLocExchange => hb.atomic_loc_exchange(a0, a1, res_ty),
        SimpleIntrinsic::AtomicLocCas => hb.atomic_loc_cas(a0, a1, a2),
        SimpleIntrinsic::AtomicLocFaa => hb.atomic_loc_faa(a0, a1),
        SimpleIntrinsic::LazyForce => hb.force_lazy(a0, res_ty),
        SimpleIntrinsic::LazyFromFun => hb.make_lazy(a0),
        SimpleIntrinsic::LazyFromVal => {
            hb.external_call("caml_lazy_from_val", AttrFlag::Disabled, &[a0], res_ty)
        }
        SimpleIntrinsic::LazyIsVal => {
            hb.external_call("caml_lazy_is_val", AttrFlag::Enabled, &[a0], res_ty)
        }
        SimpleIntrinsic::OoId => {
            let one = hb.const_int(1);
            hb.project_field(a0, one, res_ty)
        }
        SimpleIntrinsic::OoCopy => hb.clone_object(a0),
    }
}

/// Lowers `Float.Array.{get,unsafe_get,set,unsafe_set,length,make}` directly to `hloml.float_array_*`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `name` - Qualified function name inside `Float.Array`.
/// * `args` - Positional [`CallArg`] slice.
///
/// # Returns
/// `Ok(Some(SsaVal))` when matched, or `Ok(None)` otherwise.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression lowering failure.
fn try_lower_float_array_module_intrinsic(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    name: &str,
    args: &[CallArg],
) -> OlangResult<Option<SsaVal>> {
    match (name, args) {
        ("get" | "unsafe_get", [arr_arg, idx_arg]) => {
            let mode = if name == "unsafe_get" {
                BoundsCheckMode::ExplicitUnsafe
            } else {
                BoundsCheckMode::Checked
            };
            let arr_v = lower_expr(ctx, fb, arr_arg.expr)?;
            let idx_v = lower_expr(ctx, fb, idx_arg.expr)?;
            Ok(Some(fb.hloml().float_array_get(arr_v, idx_v, mode)))
        }
        ("set" | "unsafe_set", [arr_arg, idx_arg, val_arg]) => {
            let mode = if name == "unsafe_set" {
                BoundsCheckMode::ExplicitUnsafe
            } else {
                BoundsCheckMode::Checked
            };
            let arr_v = lower_expr(ctx, fb, arr_arg.expr)?;
            let idx_v = lower_expr(ctx, fb, idx_arg.expr)?;
            let val_v = lower_expr(ctx, fb, val_arg.expr)?;
            Ok(Some(fb.hloml().float_array_set(arr_v, idx_v, val_v, mode)))
        }
        ("length", [arr_arg]) => {
            let arr_v = lower_expr(ctx, fb, arr_arg.expr)?;
            Ok(Some(fb.hloml().float_array_len(arr_v)))
        }
        ("make", [len_arg, init_arg]) => {
            let len_v = lower_expr(ctx, fb, len_arg.expr)?;
            let init_v = lower_expr(ctx, fb, init_arg.expr)?;
            Ok(Some(fb.hloml().float_array_alloc(len_v, init_v)))
        }
        _ => Ok(None),
    }
}

/// Element-representation classification for [`ArrayStorageKind::GenericValue`] arrays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GenericArrayElemKind {
    /// Element type is statically non-`float` (never backed by a `Double_array_tag` block).
    GuaranteedNonFloat,
    /// Element type is polymorphic or may erase to `float` at runtime (`Double_array_tag` possible).
    MaybeFloat,
}

/// Classifies whether a [`ArrayStorageKind::GenericValue`] receiver expression is statically guaranteed
/// not to carry `Double_array_tag` (`254`) at runtime.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `arr_expr` - Receiver array [`ExprId`].
///
/// # Returns
/// [`GenericArrayElemKind::GuaranteedNonFloat`] for concrete non-`float` / boxed-nominal element types;
/// [`GenericArrayElemKind::MaybeFloat`] for polymorphic or `[@@unboxed]` element types.
fn classify_generic_array_elem(ctx: &LowerCtx<'_>, arr_expr: ExprId) -> GenericArrayElemKind {
    let Some(&arr_ty) = ctx.typed.expr_types.get(&arr_expr) else {
        return GenericArrayElemKind::MaybeFloat;
    };
    let arena = &ctx.typed.arena;
    let Ok(Ty::Constr { stamp, args, .. }) = arena.get(arena.peel_aliases_and_links(arr_ty)) else {
        return GenericArrayElemKind::MaybeFloat;
    };
    let Some(&elem_ty) = args.first().filter(|_| *stamp == builtin_stamps::ARRAY) else {
        return GenericArrayElemKind::MaybeFloat;
    };
    match arena.get(arena.peel_aliases_and_links(elem_ty)) {
        Ok(
            Ty::Prim(
                PrimTy::Int
                | PrimTy::Bool
                | PrimTy::Char
                | PrimTy::String
                | PrimTy::Bytes
                | PrimTy::Unit
                | PrimTy::Int32
                | PrimTy::Int64
                | PrimTy::Nativeint
                | PrimTy::Exn,
            )
            | Ty::Arrow { .. }
            | Ty::Tuple(_)
            | Ty::Object(_)
            | Ty::PolyVariant(_)
            | Ty::Package { .. },
        ) => GenericArrayElemKind::GuaranteedNonFloat,
        Ok(Ty::Constr { stamp: c_stamp, .. })
            if arena
                .get_type_decl(*c_stamp)
                .is_some_and(|d| d.unboxed == UnboxedFlag::Boxed) =>
        {
            GenericArrayElemKind::GuaranteedNonFloat
        }
        _ => GenericArrayElemKind::MaybeFloat,
    }
}

/// Lowers `Array`, `Float.Array`, and `Iarray` intrinsics, specializing `UniformFloat64` receivers/results
/// directly to `hloml.float_array_{alloc,get,set,len}` while preserving polymorphic `GenericValue` ops.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `call_expr_id` - Enclosing `Expr::Apply` [`ExprId`].
/// * `prefix` - Dotted module prefix.
/// * `name` - Qualified function name.
/// * `args` - Call arguments.
/// * `res_ty` - Expected result [`MlirType`].
///
/// # Returns
/// `Ok(Some(SsaVal))` if lowered to a specialized or generic array op, or `Ok(None)` to fall through.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression lowering failure.
fn try_lower_array_storage_intrinsic(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    call_expr_id: ExprId,
    prefix: &str,
    name: &str,
    args: &[CallArg],
    res_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    if args.iter().any(|a| !matches!(a.label, ParamLabel::Nolabel)) {
        return Ok(None);
    }
    let norm = prefix.strip_prefix("Stdlib.").unwrap_or(prefix);
    if norm == "Float.Array" {
        return try_lower_float_array_module_intrinsic(ctx, fb, name, args);
    }
    if norm == "Array"
        && let Some(elem_out) = try_lower_array_elem_access_intrinsic(ctx, fb, name, args, res_ty)?
    {
        return Ok(Some(elem_out));
    }
    match (norm, name, args) {
        ("Array", "length", [arr_arg]) => {
            let storage = ctx.typed.expr_array_storage_kind(arr_arg.expr);
            let arr_v = lower_expr(ctx, fb, arr_arg.expr)?;
            let out = match storage {
                ArrayStorageKind::UniformFloat64 => fb.hloml().float_array_len(arr_v),
                ArrayStorageKind::GenericValue => fb.hloml().array_len(arr_v),
            };
            Ok(Some(out))
        }
        ("Array", "make", [len_arg, init_arg]) => {
            match ctx.typed.expr_array_storage_kind(call_expr_id) {
                ArrayStorageKind::UniformFloat64 => {
                    let len_v = lower_expr(ctx, fb, len_arg.expr)?;
                    let init_v = lower_expr(ctx, fb, init_arg.expr)?;
                    Ok(Some(fb.hloml().float_array_alloc(len_v, init_v)))
                }
                ArrayStorageKind::GenericValue => Ok(None),
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        ("Array", "init", [len_arg, fn_arg]) if ctx.typed.unit_name != "Array" => {
            try_lower_array_init_inline(ctx, fb, call_expr_id, len_arg.expr, fn_arg.expr, res_ty)
        }
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        ("Array", "fold_left", [fn_arg, init_arg, arr_arg]) if ctx.typed.unit_name != "Array" => {
            let out = lower_array_fold_left_inline(
                ctx,
                fb,
                fn_arg.expr,
                init_arg.expr,
                arr_arg.expr,
                res_ty,
            )?;
            Ok(Some(out))
        }
        ("Iarray", "length", [arr_arg]) => {
            let arr_v = lower_expr(ctx, fb, arr_arg.expr)?;
            Ok(Some(fb.hloml().array_len(arr_v)))
        }
        ("Iarray", "get", [arr_arg, idx_arg]) => {
            let arr_v = lower_expr(ctx, fb, arr_arg.expr)?;
            let idx_v = lower_expr(ctx, fb, idx_arg.expr)?;
            Ok(Some(fb.hloml().array_get(arr_v, idx_v, res_ty)))
        }
        _ => Ok(None),
    }
}

/// Lowers `Array.{get,unsafe_get,set,unsafe_set}` into specialized float or generic HLOML ops.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `name` - `Array` member name.
/// * `args` - Unlabeled [`CallArg`] slice.
/// * `res_ty` - Expected result [`MlirType`].
///
/// # Returns
/// `Ok(Some(SsaVal))` if matched, else `Ok(None)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression lowering failure.
fn try_lower_array_elem_access_intrinsic(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    name: &str,
    args: &[CallArg],
    res_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    match (name, args) {
        ("get", [arr_arg, idx_arg]) => {
            let storage = ctx.typed.expr_array_storage_kind(arr_arg.expr);
            let arr_v = lower_expr(ctx, fb, arr_arg.expr)?;
            let idx_v = lower_expr(ctx, fb, idx_arg.expr)?;
            let out = match storage {
                ArrayStorageKind::UniformFloat64 => {
                    fb.hloml()
                        .float_array_get(arr_v, idx_v, BoundsCheckMode::Checked)
                }
                ArrayStorageKind::GenericValue => fb.hloml().array_get(arr_v, idx_v, res_ty),
            };
            Ok(Some(out))
        }
        ("unsafe_get", [arr_arg, idx_arg]) => {
            let storage = ctx.typed.expr_array_storage_kind(arr_arg.expr);
            let elem_kind = classify_generic_array_elem(ctx, arr_arg.expr);
            let arr_v = lower_expr(ctx, fb, arr_arg.expr)?;
            let idx_v = lower_expr(ctx, fb, idx_arg.expr)?;
            let out = match (storage, elem_kind) {
                (ArrayStorageKind::UniformFloat64, _) => {
                    fb.hloml()
                        .float_array_get(arr_v, idx_v, BoundsCheckMode::ExplicitUnsafe)
                }
                (ArrayStorageKind::GenericValue, GenericArrayElemKind::GuaranteedNonFloat) => {
                    fb.hloml().project_field(arr_v, idx_v, res_ty)
                }
                (ArrayStorageKind::GenericValue, GenericArrayElemKind::MaybeFloat) => {
                    fb.hloml().array_get(arr_v, idx_v, res_ty)
                }
            };
            Ok(Some(out))
        }
        ("set", [arr_arg, idx_arg, val_arg]) => {
            let storage = ctx.typed.expr_array_storage_kind(arr_arg.expr);
            let arr_v = lower_expr(ctx, fb, arr_arg.expr)?;
            let idx_v = lower_expr(ctx, fb, idx_arg.expr)?;
            let val_v = lower_expr(ctx, fb, val_arg.expr)?;
            let out = match storage {
                ArrayStorageKind::UniformFloat64 => {
                    fb.hloml()
                        .float_array_set(arr_v, idx_v, val_v, BoundsCheckMode::Checked)
                }
                ArrayStorageKind::GenericValue => fb.hloml().array_set(arr_v, idx_v, val_v),
            };
            Ok(Some(out))
        }
        ("unsafe_set", [arr_arg, idx_arg, val_arg]) => {
            let storage = ctx.typed.expr_array_storage_kind(arr_arg.expr);
            let elem_kind = classify_generic_array_elem(ctx, arr_arg.expr);
            let arr_v = lower_expr(ctx, fb, arr_arg.expr)?;
            let idx_v = lower_expr(ctx, fb, idx_arg.expr)?;
            let val_v = lower_expr(ctx, fb, val_arg.expr)?;
            let out = match (storage, elem_kind) {
                (ArrayStorageKind::UniformFloat64, _) => {
                    fb.hloml()
                        .float_array_set(arr_v, idx_v, val_v, BoundsCheckMode::ExplicitUnsafe)
                }
                (ArrayStorageKind::GenericValue, GenericArrayElemKind::GuaranteedNonFloat) => {
                    fb.hloml().mutate_field(arr_v, idx_v, val_v)
                }
                (ArrayStorageKind::GenericValue, GenericArrayElemKind::MaybeFloat) => {
                    fb.hloml().array_set(arr_v, idx_v, val_v)
                }
            };
            Ok(Some(out))
        }
        _ => Ok(None),
    }
}

/// Checks whether `expr_id` denotes a compile-time positive 63-bit integer constant (`> 0`).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `expr_id` - Candidate length [`ExprId`].
///
/// # Returns
/// `Ok(true)` if `expr_id` is a literal or immutable `let`-bound `Int63` constant `> 0`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handle lookup.
fn is_known_positive_int63_expr(ctx: &LowerCtx<'_>, expr_id: ExprId) -> OlangResult<bool> {
    let kind = &ctx.ast.get(expr_id)?.kind;
    let const_opt = if let Expr::Constant(c) = kind {
        Some(c)
    } else if let Expr::Ident(qual) = kind
        && qual.module_path.is_none()
    {
        ctx.const_bindings
            .get(&value_name_str(&qual.name))
            .map(|(c, _)| c)
    } else {
        None
    };
    let is_pos = matches!(
        const_opt,
        Some(Constant::Int(text, IntSuffix::Int63))
            if OcamlInt63::from_wrapping_i64(parse_ocaml_int_lit(text)).raw() > 0
    );
    Ok(is_pos)
}

/// Lowers `Array.init len f` inline for `UniformFloat64` and `GuaranteedNonFloat` result arrays.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `call_expr_id` - Enclosing `Array.init` [`ExprId`].
/// * `len_expr` - Length argument [`ExprId`].
/// * `fn_expr` - Element generator [`ExprId`].
/// * `res_ty` - Expected array result [`MlirType`].
///
/// # Returns
/// `Ok(Some(arr))` when specialized inline, or `Ok(None)` for polymorphic `'a array`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression or CFG block lowering failure.
pub fn try_lower_array_init_inline(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    call_expr_id: ExprId,
    len_expr: ExprId,
    fn_expr: ExprId,
    res_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    let storage = ctx.typed.expr_array_storage_kind(call_expr_id);
    let elem_kind = classify_generic_array_elem(ctx, call_expr_id);
    if matches!(
        (storage, elem_kind),
        (
            ArrayStorageKind::GenericValue,
            GenericArrayElemKind::MaybeFloat
        )
    ) {
        return Ok(None);
    }
    let known_positive = is_known_positive_int63_expr(ctx, len_expr)?;
    let len_raw = lower_expr(ctx, fb, len_expr)?;
    let len_v = fb
        .hloml()
        .coerce_to(len_raw, MlirType::Hloml(HlomlType::Int));
    let fn_raw = lower_expr(ctx, fb, fn_expr)?;
    let fn_cl = fb
        .hloml()
        .coerce_to(fn_raw, MlirType::Hloml(HlomlType::Closure));

    let c0 = fb.hloml().const_int(0);
    let c1 = fb.hloml().const_int(1);
    if known_positive {
        let (start_idx, init_arr) =
            emit_positive_array_init_alloc(fb, storage, len_v, fn_cl, res_ty);
        let (hdr_blk, hdr_args) = fb.create_block(&[MlirType::Hloml(HlomlType::Int)]);
        let (body_blk, _) = fb.create_block(&[]);
        let (done_blk, _) = fb.create_block(&[]);
        fb.cf_br(hdr_blk, &[start_idx]);

        let _ = fb.switch_to_block(hdr_blk);
        let idx_phi = hdr_args.first().copied().unwrap_or(c0);
        let cont_b = fb.hloml().cmp(HlomlCmpPred::Lt, idx_phi, len_v);
        let cont_i1 = fb.hloml().bool_to_i1(cont_b);
        fb.cf_cond_br(cont_i1, body_blk, &[], done_blk, &[]);

        let _ = fb.switch_to_block(body_blk);
        emit_array_init_body_step(fb, storage, init_arr, idx_phi, fn_cl);
        let next_idx = fb.hloml().int_binop(HlomlIntBinOp::Add, idx_phi, c1);
        fb.cf_br(hdr_blk, &[next_idx]);

        let _ = fb.switch_to_block(done_blk);
        return Ok(Some(init_arr));
    }

    let is_neg = fb.hloml().cmp(HlomlCmpPred::Lt, len_v, c0);
    let neg_i1 = fb.hloml().bool_to_i1(is_neg);

    let (err_blk, _) = fb.create_block(&[]);
    let (non_neg_blk, _) = fb.create_block(&[]);
    let (empty_blk, _) = fb.create_block(&[]);
    let (pos_blk, _) = fb.create_block(&[]);
    let (hdr_blk, hdr_args) = fb.create_block(&[MlirType::Hloml(HlomlType::Int), res_ty]);
    let (body_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[res_ty]);

    fb.cf_cond_br(neg_i1, err_blk, &[], non_neg_blk, &[]);

    let _ = fb.switch_to_block(err_blk);
    let msg = fb.hloml().const_string("Array.init");
    let exn = fb.hloml().make_exn("Invalid_argument", &[msg]);
    let raised = fb.hloml().raise(exn, res_ty);
    fb.cf_br(join_blk, &[raised]);

    let _ = fb.switch_to_block(non_neg_blk);
    let is_zero = fb.hloml().cmp(HlomlCmpPred::StructEq, len_v, c0);
    let zero_i1 = fb.hloml().bool_to_i1(is_zero);
    fb.cf_cond_br(zero_i1, empty_blk, &[], pos_blk, &[]);

    let _ = fb.switch_to_block(empty_blk);
    let raw_empty = fb.hloml().construct_array(&[]);
    let empty_arr = fb.hloml().coerce_to(raw_empty, res_ty);
    fb.cf_br(join_blk, &[empty_arr]);

    let _ = fb.switch_to_block(pos_blk);
    let (start_idx, init_arr) = emit_positive_array_init_alloc(fb, storage, len_v, fn_cl, res_ty);
    fb.cf_br(hdr_blk, &[start_idx, init_arr]);

    let _ = fb.switch_to_block(hdr_blk);
    let idx_phi = hdr_args.first().copied().unwrap_or(c0);
    let arr_phi = hdr_args.get(1).copied().unwrap_or(init_arr);
    let cont_b = fb.hloml().cmp(HlomlCmpPred::Lt, idx_phi, len_v);
    let cont_i1 = fb.hloml().bool_to_i1(cont_b);
    fb.cf_cond_br(cont_i1, body_blk, &[], join_blk, &[arr_phi]);

    let _ = fb.switch_to_block(body_blk);
    emit_array_init_body_step(fb, storage, arr_phi, idx_phi, fn_cl);
    let next_idx = fb.hloml().int_binop(HlomlIntBinOp::Add, idx_phi, c1);
    fb.cf_br(hdr_blk, &[next_idx, arr_phi]);

    let _ = fb.switch_to_block(join_blk);
    Ok(Some(join_args.first().copied().unwrap_or(init_arr)))
}

/// Allocates the backing array (`len > 0`) for [`try_lower_array_init_inline`] and returns `(start_idx, arr)`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `storage` - [`ArrayStorageKind`] of the target array.
/// * `len_v` - Positive `!hloml.int` length.
/// * `fn_cl` - Element generator closure.
/// * `res_ty` - Expected array result [`MlirType`].
///
/// # Returns
/// Pair `(first_loop_index, allocated_array)`.
fn emit_positive_array_init_alloc(
    fb: &mut FunctionBuilder,
    storage: ArrayStorageKind,
    len_v: SsaVal,
    fn_cl: SsaVal,
    res_ty: MlirType,
) -> (SsaVal, SsaVal) {
    let c0 = fb.hloml().const_int(0);
    let c1 = fb.hloml().const_int(1);
    match storage {
        ArrayStorageKind::UniformFloat64 => {
            let zf = fb.hloml().const_float(0.0);
            let fa = fb.hloml().float_array_alloc(len_v, zf);
            (c0, fb.hloml().coerce_to(fa, res_ty))
        }
        ArrayStorageKind::GenericValue => {
            let c0_val = fb.hloml().coerce_to(c0, MlirType::Hloml(HlomlType::Val));
            let first = fb
                .hloml()
                .apply(fn_cl, &[c0_val], MlirType::Hloml(HlomlType::Val));
            let len_val = fb.hloml().coerce_to(len_v, MlirType::Hloml(HlomlType::Val));
            let arr = fb.hloml().external_call(
                "caml_make_vect",
                AttrFlag::Disabled,
                &[len_val, first],
                res_ty,
            );
            (c1, arr)
        }
    }
}

/// Emits one `arr.(idx) <- f idx` body iteration for [`try_lower_array_init_inline`].
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `storage` - [`ArrayStorageKind`] of `arr_v`.
/// * `arr_v` - Target array [`SsaVal`].
/// * `idx_phi` - Current `!hloml.int` index.
/// * `fn_cl` - Element generator closure.
fn emit_array_init_body_step(
    fb: &mut FunctionBuilder,
    storage: ArrayStorageKind,
    arr_v: SsaVal,
    idx_phi: SsaVal,
    fn_cl: SsaVal,
) {
    let idx_boxed = fb
        .hloml()
        .coerce_to(idx_phi, MlirType::Hloml(HlomlType::Val));
    match storage {
        ArrayStorageKind::UniformFloat64 => {
            let elem_f = fb
                .hloml()
                .apply(fn_cl, &[idx_boxed], MlirType::Hloml(HlomlType::Float));
            let _ =
                fb.hloml()
                    .float_array_set(arr_v, idx_phi, elem_f, BoundsCheckMode::ExplicitUnsafe);
        }
        ArrayStorageKind::GenericValue => {
            let elem_v = fb
                .hloml()
                .apply(fn_cl, &[idx_boxed], MlirType::Hloml(HlomlType::Val));
            let _ = fb.hloml().mutate_field(arr_v, idx_phi, elem_v);
        }
    }
}

/// Lowers `Array.fold_left f init arr` inline across `UniformFloat64` and `GenericValue` arrays.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `fn_expr` - Step function [`ExprId`].
/// * `init_expr` - Initial accumulator [`ExprId`].
/// * `arr_expr` - Array [`ExprId`].
/// * `res_ty` - Expected accumulator result [`MlirType`].
///
/// # Returns
/// Final folded accumulator [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression or CFG block lowering failure.
pub fn lower_array_fold_left_inline(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    fn_expr: ExprId,
    init_expr: ExprId,
    arr_expr: ExprId,
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let storage = ctx.typed.expr_array_storage_kind(arr_expr);
    let elem_kind = classify_generic_array_elem(ctx, arr_expr);
    let fn_raw = lower_expr(ctx, fb, fn_expr)?;
    let fn_cl = fb
        .hloml()
        .coerce_to(fn_raw, MlirType::Hloml(HlomlType::Closure));
    let init_raw = lower_expr(ctx, fb, init_expr)?;
    let init_v = fb.hloml().coerce_to(init_raw, res_ty);
    let arr_v = lower_expr(ctx, fb, arr_expr)?;

    let len_v = match storage {
        ArrayStorageKind::UniformFloat64 => fb.hloml().float_array_len(arr_v),
        ArrayStorageKind::GenericValue => fb.hloml().array_len(arr_v),
    };
    let c0 = fb.hloml().const_int(0);
    let c1 = fb.hloml().const_int(1);
    let (hdr_blk, hdr_args) = fb.create_block(&[MlirType::Hloml(HlomlType::Int), res_ty]);
    let (body_blk, _) = fb.create_block(&[]);
    let (exit_blk, exit_args) = fb.create_block(&[res_ty]);

    fb.cf_br(hdr_blk, &[c0, init_v]);

    let _ = fb.switch_to_block(hdr_blk);
    let idx_phi = hdr_args.first().copied().unwrap_or(c0);
    let acc_phi = hdr_args.get(1).copied().unwrap_or(init_v);
    let cont_b = fb.hloml().cmp(HlomlCmpPred::Lt, idx_phi, len_v);
    let cont_i1 = fb.hloml().bool_to_i1(cont_b);
    fb.cf_cond_br(cont_i1, body_blk, &[], exit_blk, &[acc_phi]);

    let _ = fb.switch_to_block(body_blk);
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let elem_raw = match (storage, elem_kind) {
        (ArrayStorageKind::UniformFloat64, _) => {
            fb.hloml()
                .float_array_get(arr_v, idx_phi, BoundsCheckMode::ExplicitUnsafe)
        }
        (ArrayStorageKind::GenericValue, GenericArrayElemKind::GuaranteedNonFloat) => {
            fb.hloml().project_field(arr_v, idx_phi, val_ty)
        }
        (ArrayStorageKind::GenericValue, GenericArrayElemKind::MaybeFloat) => {
            fb.hloml().array_get(arr_v, idx_phi, val_ty)
        }
    };
    let acc_boxed = fb.hloml().coerce_to(acc_phi, val_ty);
    let elem_boxed = fb.hloml().coerce_to(elem_raw, val_ty);
    let next_acc = fb.hloml().apply(fn_cl, &[acc_boxed, elem_boxed], res_ty);
    let next_idx = fb.hloml().int_binop(HlomlIntBinOp::Add, idx_phi, c1);
    fb.cf_br(hdr_blk, &[next_idx, next_acc]);

    let _ = fb.switch_to_block(exit_blk);
    Ok(exit_args.first().copied().unwrap_or(init_v))
}

/// Lowers `Queue.add x q` (`Queue.push x q`) inline using the 1-block `Cons { content; next }` representation.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `val_expr` - Enqueued element [`ExprId`].
/// * `q_expr` - Target queue [`ExprId`].
///
/// # Returns
/// `Val_unit` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression or CFG block lowering failure.
fn lower_queue_add_inline(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    val_expr: ExprId,
    q_expr: ExprId,
) -> OlangResult<SsaVal> {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let x_raw = lower_expr(ctx, fb, val_expr)?;
    let x_v = fb.hloml().coerce_to(x_raw, val_ty);
    let q_v = lower_expr(ctx, fb, q_expr)?;

    let c0 = fb.hloml().const_int(0);
    let c1 = fb.hloml().const_int(1);
    let c2 = fb.hloml().const_int(2);
    let nil_v = fb.hloml().coerce_to(c0, val_ty);
    let cell_adt = fb.hloml().construct_adt(c0, &[x_v, nil_v]);
    let cell_v = fb.hloml().coerce_to(cell_adt, val_ty);

    let last_v = fb.hloml().project_field(q_v, c2, val_ty);
    let is_empty = fb.hloml().cmp(HlomlCmpPred::PhysEq, last_v, nil_v);
    let empty_i1 = fb.hloml().bool_to_i1(is_empty);

    let (empty_blk, _) = fb.create_block(&[]);
    let (non_empty_blk, _) = fb.create_block(&[]);
    let (join_blk, _) = fb.create_block(&[]);
    fb.cf_cond_br(empty_i1, empty_blk, &[], non_empty_blk, &[]);

    let _ = fb.switch_to_block(empty_blk);
    let _ = fb.hloml().mutate_field(q_v, c0, c1);
    let _ = fb.hloml().mutate_field(q_v, c1, cell_v);
    let _ = fb.hloml().mutate_field(q_v, c2, cell_v);
    fb.cf_br(join_blk, &[]);

    let _ = fb.switch_to_block(non_empty_blk);
    let old_len = fb
        .hloml()
        .project_field(q_v, c0, MlirType::Hloml(HlomlType::Int));
    let new_len = fb.hloml().int_binop(HlomlIntBinOp::Add, old_len, c1);
    let _ = fb.hloml().mutate_field(q_v, c0, new_len);
    let _ = fb.hloml().mutate_field(last_v, c1, cell_v);
    let _ = fb.hloml().mutate_field(q_v, c2, cell_v);
    fb.cf_br(join_blk, &[]);

    let _ = fb.switch_to_block(join_blk);
    Ok(fb.hloml().const_unit())
}

/// Lowers `List.init len f` inline via single-pass tail-modulo-cons left-to-right iteration.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `len_expr` - Length [`ExprId`].
/// * `fn_expr` - Generator closure [`ExprId`].
/// * `res_ty` - Expected list result [`MlirType`].
///
/// # Returns
/// Constructed list [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression or CFG block lowering failure.
fn lower_list_init_inline(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    len_expr: ExprId,
    fn_expr: ExprId,
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let len_raw = lower_expr(ctx, fb, len_expr)?;
    let len_v = fb
        .hloml()
        .coerce_to(len_raw, MlirType::Hloml(HlomlType::Int));
    let fn_raw = lower_expr(ctx, fb, fn_expr)?;
    let fn_cl = fb
        .hloml()
        .coerce_to(fn_raw, MlirType::Hloml(HlomlType::Closure));

    let c0 = fb.hloml().const_int(0);
    let c1 = fb.hloml().const_int(1);
    let nil_v = fb.hloml().coerce_to(c0, res_ty);
    let nil_val = fb.hloml().coerce_to(c0, val_ty);

    let is_neg = fb.hloml().cmp(HlomlCmpPred::Lt, len_v, c0);
    let neg_i1 = fb.hloml().bool_to_i1(is_neg);
    let (err_blk, _) = fb.create_block(&[]);
    let (non_neg_blk, _) = fb.create_block(&[]);
    let (pos_blk, _) = fb.create_block(&[]);
    let (hdr_blk, hdr_args) = fb.create_block(&[MlirType::Hloml(HlomlType::Int), res_ty]);
    let (body_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[res_ty]);

    fb.cf_cond_br(neg_i1, err_blk, &[], non_neg_blk, &[]);

    let _ = fb.switch_to_block(err_blk);
    let msg = fb.hloml().const_string("List.init");
    let exn = fb.hloml().make_exn("Invalid_argument", &[msg]);
    let raised = fb.hloml().raise(exn, res_ty);
    fb.cf_br(join_blk, &[raised]);

    let _ = fb.switch_to_block(non_neg_blk);
    let is_zero = fb.hloml().cmp(HlomlCmpPred::StructEq, len_v, c0);
    let zero_i1 = fb.hloml().bool_to_i1(is_zero);
    fb.cf_cond_br(zero_i1, join_blk, &[nil_v], pos_blk, &[]);

    let _ = fb.switch_to_block(pos_blk);
    let c0_boxed = fb.hloml().coerce_to(c0, val_ty);
    let first_v = fb.hloml().apply(fn_cl, &[c0_boxed], val_ty);
    let head_adt = fb.hloml().construct_adt(c0, &[first_v, nil_val]);
    let head_cell = fb.hloml().coerce_to(head_adt, res_ty);
    fb.cf_br(hdr_blk, &[c1, head_cell]);

    let _ = fb.switch_to_block(hdr_blk);
    let idx_phi = hdr_args.first().copied().unwrap_or(c1);
    let tail_phi = hdr_args.get(1).copied().unwrap_or(head_cell);
    let cont_b = fb.hloml().cmp(HlomlCmpPred::Lt, idx_phi, len_v);
    let cont_i1 = fb.hloml().bool_to_i1(cont_b);
    fb.cf_cond_br(cont_i1, body_blk, &[], join_blk, &[head_cell]);

    let _ = fb.switch_to_block(body_blk);
    let idx_boxed = fb.hloml().coerce_to(idx_phi, val_ty);
    let elem_v = fb.hloml().apply(fn_cl, &[idx_boxed], val_ty);
    let next_adt = fb.hloml().construct_adt(c0, &[elem_v, nil_val]);
    let next_cell = fb.hloml().coerce_to(next_adt, res_ty);
    let _ = fb.hloml().mutate_field(tail_phi, c1, next_cell);
    let next_idx = fb.hloml().int_binop(HlomlIntBinOp::Add, idx_phi, c1);
    fb.cf_br(hdr_blk, &[next_idx, next_cell]);

    let _ = fb.switch_to_block(join_blk);
    Ok(join_args.first().copied().unwrap_or(nil_v))
}

/// Lowers `List.fold_left f init l` inline over standard `[]` / `hd :: tl` cons cells.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `fn_expr` - Step function [`ExprId`].
/// * `init_expr` - Initial accumulator [`ExprId`].
/// * `list_expr` - Input list [`ExprId`].
/// * `res_ty` - Expected accumulator result [`MlirType`].
///
/// # Returns
/// Final folded accumulator [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression or CFG block lowering failure.
fn lower_list_fold_left_inline(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    fn_expr: ExprId,
    init_expr: ExprId,
    list_expr: ExprId,
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let adt_ty = MlirType::Hloml(HlomlType::Adt);
    let fn_raw = lower_expr(ctx, fb, fn_expr)?;
    let fn_cl = fb
        .hloml()
        .coerce_to(fn_raw, MlirType::Hloml(HlomlType::Closure));
    let init_raw = lower_expr(ctx, fb, init_expr)?;
    let init_v = fb.hloml().coerce_to(init_raw, res_ty);
    let list_raw = lower_expr(ctx, fb, list_expr)?;
    let list_v = fb.hloml().coerce_to(list_raw, adt_ty);

    let c0 = fb.hloml().const_int(0);
    let c1 = fb.hloml().const_int(1);
    let nil_val = fb.hloml().coerce_to(c0, val_ty);

    let (hdr_blk, hdr_args) = fb.create_block(&[adt_ty, res_ty]);
    let (body_blk, _) = fb.create_block(&[]);
    let (exit_blk, exit_args) = fb.create_block(&[res_ty]);
    fb.cf_br(hdr_blk, &[list_v, init_v]);

    let _ = fb.switch_to_block(hdr_blk);
    let cur_phi = hdr_args.first().copied().unwrap_or(list_v);
    let acc_phi = hdr_args.get(1).copied().unwrap_or(init_v);
    let cur_val = fb.hloml().coerce_to(cur_phi, val_ty);
    let is_nil = fb.hloml().cmp(HlomlCmpPred::PhysEq, cur_val, nil_val);
    let nil_i1 = fb.hloml().bool_to_i1(is_nil);
    fb.cf_cond_br(nil_i1, exit_blk, &[acc_phi], body_blk, &[]);

    let _ = fb.switch_to_block(body_blk);
    let hd_v = fb.hloml().project_field(cur_phi, c0, val_ty);
    let tl_v = fb.hloml().project_field(cur_phi, c1, adt_ty);
    let acc_boxed = fb.hloml().coerce_to(acc_phi, val_ty);
    let next_acc = fb.hloml().apply(fn_cl, &[acc_boxed, hd_v], res_ty);
    fb.cf_br(hdr_blk, &[tl_v, next_acc]);

    let _ = fb.switch_to_block(exit_blk);
    Ok(exit_args.first().copied().unwrap_or(init_v))
}

/// Lowers `Float`/`Int` scalar conversions and `Queue`/`List` inline container intrinsics.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `prefix` - Qualified module prefix.
/// * `name` - Member function name.
/// * `args` - Call arguments.
/// * `res_ty` - Expected result [`MlirType`].
///
/// # Returns
/// `Ok(Some(SsaVal))` if lowered inline, else `Ok(None)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression lowering failure.
pub fn try_lower_scalar_and_container_intrinsic(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    prefix: &str,
    name: &str,
    args: &[CallArg],
    res_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    if args.iter().any(|a| !matches!(a.label, ParamLabel::Nolabel)) {
        return Ok(None);
    }
    let norm_p = prefix.strip_prefix("Stdlib.").unwrap_or(prefix);
    match (norm_p, name, args) {
        ("Float", "of_int", [arg]) | ("Int", "to_float", [arg]) => {
            let v = lower_expr(ctx, fb, arg.expr)?;
            Ok(Some(fb.hloml().external_call(
                "%floatofint",
                AttrFlag::Disabled,
                &[v],
                MlirType::Hloml(HlomlType::Float),
            )))
        }
        ("Int", "of_float", [arg]) | ("Float", "to_int", [arg]) => {
            let v = lower_expr(ctx, fb, arg.expr)?;
            Ok(Some(fb.hloml().external_call(
                "%intoffloat",
                AttrFlag::Disabled,
                &[v],
                MlirType::Hloml(HlomlType::Int),
            )))
        }
        ("Queue", "create", [unit_arg]) if ctx.typed.unit_name != "Queue" => {
            let _ = lower_expr(ctx, fb, unit_arg.expr)?;
            let z0 = fb.hloml().const_int(0);
            let z1 = fb.hloml().const_int(0);
            let z2 = fb.hloml().const_int(0);
            let rec = fb.hloml().construct_record(&[z0, z1, z2]);
            Ok(Some(fb.hloml().coerce_to(rec, res_ty)))
        }
        ("Queue", "add" | "push", [val_arg, q_arg]) if ctx.typed.unit_name != "Queue" => Ok(Some(
            lower_queue_add_inline(ctx, fb, val_arg.expr, q_arg.expr)?,
        )),
        ("Queue", "length", [q_arg]) if ctx.typed.unit_name != "Queue" => {
            let q_raw = lower_expr(ctx, fb, q_arg.expr)?;
            let q_rec = fb
                .hloml()
                .coerce_to(q_raw, MlirType::Hloml(HlomlType::Record));
            let c0 = fb.hloml().const_int(0);
            let len_v = fb
                .hloml()
                .project_field(q_rec, c0, MlirType::Hloml(HlomlType::Int));
            Ok(Some(fb.hloml().coerce_to(len_v, res_ty)))
        }
        ("Queue", "take" | "pop", [q_arg]) if ctx.typed.unit_name != "Queue" => {
            let Some(sym) = ctx
                .imported_ocmx
                .lookup("Queue", "take")
                .map(|s| s.direct_entry_symbol.as_str().to_owned())
            else {
                return Ok(None);
            };
            Ok(Some(lower_queue_take_inline(
                ctx, fb, q_arg.expr, &sym, res_ty,
            )?))
        }
        ("Hashtbl", "find_opt", [tbl_arg, key_arg]) if ctx.typed.unit_name != "Hashtbl" => {
            let Some(sym) = ctx
                .imported_ocmx
                .lookup("Hashtbl", "find_opt")
                .map(|s| s.direct_entry_symbol.as_str().to_owned())
            else {
                return Ok(None);
            };
            Ok(Some(lower_hashtbl_find_opt_inline(
                ctx,
                fb,
                tbl_arg.expr,
                key_arg.expr,
                &sym,
                res_ty,
            )?))
        }
        ("List", "init", [len_arg, fn_arg]) if ctx.typed.unit_name != "List" => Ok(Some(
            lower_list_init_inline(ctx, fb, len_arg.expr, fn_arg.expr, res_ty)?,
        )),
        ("List", "fold_left", [fn_arg, init_arg, list_arg]) if ctx.typed.unit_name != "List" => {
            Ok(Some(lower_list_fold_left_inline(
                ctx,
                fb,
                fn_arg.expr,
                init_arg.expr,
                list_arg.expr,
                res_ty,
            )?))
        }
        _ => Ok(None),
    }
}

/// Lowers `Queue.take q` / `Queue.pop q` inline on non-empty queues, delegating empty-queue
/// `Queue.Empty` exception raising to `take_sym` (`@Queue__take`).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `q_expr` - Queue receiver [`ExprId`].
/// * `take_sym` - Direct `.ocmx` symbol for `Queue.take`.
/// * `res_ty` - Expected element result [`MlirType`].
///
/// # Returns
/// Dequeued head element [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression lowering failure.
fn lower_queue_take_inline(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    q_expr: ExprId,
    take_sym: &str,
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let int_ty = MlirType::Hloml(HlomlType::Int);
    let q_raw = lower_expr(ctx, fb, q_expr)?;
    let q_rec = fb
        .hloml()
        .coerce_to(q_raw, MlirType::Hloml(HlomlType::Record));
    let c0 = fb.hloml().const_int(0);
    let c1 = fb.hloml().const_int(1);
    let c2 = fb.hloml().const_int(2);
    let nil_v = fb.hloml().coerce_to(c0, val_ty);
    let first_v = fb.hloml().project_field(q_rec, c1, val_ty);
    let is_empty = fb.hloml().cmp(HlomlCmpPred::PhysEq, first_v, nil_v);
    let empty_i1 = fb.hloml().bool_to_i1(is_empty);

    let (empty_blk, _) = fb.create_block(&[]);
    let (pop_blk, _) = fb.create_block(&[]);
    let (single_blk, _) = fb.create_block(&[]);
    let (multi_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[res_ty]);
    fb.cf_cond_br(empty_i1, empty_blk, &[], pop_blk, &[]);

    let _ = fb.switch_to_block(empty_blk);
    let q_boxed = fb.hloml().coerce_to(q_rec, val_ty);
    let raised_v = fb.hloml().direct_call(take_sym, &[q_boxed], val_ty);
    let raised_res = fb.hloml().coerce_to(raised_v, res_ty);
    fb.cf_br(join_blk, &[raised_res]);

    let _ = fb.switch_to_block(pop_blk);
    let content_res = fb.hloml().project_field(first_v, c0, res_ty);
    let next_v = fb.hloml().project_field(first_v, c1, val_ty);
    let next_is_nil = fb.hloml().cmp(HlomlCmpPred::PhysEq, next_v, nil_v);
    let next_nil_i1 = fb.hloml().bool_to_i1(next_is_nil);
    fb.cf_cond_br(next_nil_i1, single_blk, &[], multi_blk, &[]);

    let _ = fb.switch_to_block(single_blk);
    let _ = fb.hloml().mutate_field(q_rec, c0, c0);
    let _ = fb.hloml().mutate_field(q_rec, c1, nil_v);
    let _ = fb.hloml().mutate_field(q_rec, c2, nil_v);
    fb.cf_br(join_blk, &[content_res]);

    let _ = fb.switch_to_block(multi_blk);
    let old_len = fb.hloml().project_field(q_rec, c0, int_ty);
    let new_len = fb.hloml().int_binop(HlomlIntBinOp::Sub, old_len, c1);
    let _ = fb.hloml().mutate_field(q_rec, c0, new_len);
    let _ = fb.hloml().mutate_field(q_rec, c1, next_v);
    fb.cf_br(join_blk, &[content_res]);

    let _ = fb.switch_to_block(join_blk);
    Ok(join_args.first().copied().unwrap_or(content_res))
}

/// Lowers `Hashtbl.find_opt tbl key` with an inline empty/first-bucket probe (`caml_hash` + `=`),
/// falling back to `find_opt_sym` (`@Hashtbl__find_opt`) only when a bucket chain has depth `>= 2`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `tbl_expr` - Hash table [`ExprId`].
/// * `key_expr` - Lookup key [`ExprId`].
/// * `find_opt_sym` - Direct `.ocmx` symbol for `Hashtbl.find_opt`.
/// * `res_ty` - Expected `'b option` [`MlirType`].
///
/// # Returns
/// Optional lookup result [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression lowering failure.
fn lower_hashtbl_find_opt_inline(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    tbl_expr: ExprId,
    key_expr: ExprId,
    find_opt_sym: &str,
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let int_ty = MlirType::Hloml(HlomlType::Int);
    let tbl_raw = lower_expr(ctx, fb, tbl_expr)?;
    let key_raw = lower_expr(ctx, fb, key_expr)?;
    let tbl_rec = fb
        .hloml()
        .coerce_to(tbl_raw, MlirType::Hloml(HlomlType::Record));

    let c0 = fb.hloml().const_int(0);
    let c1 = fb.hloml().const_int(1);
    let c2 = fb.hloml().const_int(2);
    let c10 = fb.hloml().const_int(10);
    let c100 = fb.hloml().const_int(100);
    let nil_v = fb.hloml().coerce_to(c0, val_ty);
    let none_adt = fb.hloml().coerce_to(c0, MlirType::Hloml(HlomlType::Adt));
    let none_res = fb.hloml().coerce_to(none_adt, res_ty);

    let data_arr = fb
        .hloml()
        .project_field(tbl_rec, c1, MlirType::Hloml(HlomlType::Array));
    let seed_int = fb.hloml().project_field(tbl_rec, c2, int_ty);
    let nb = fb.hloml().array_len(data_arr);
    let key_val = fb.hloml().coerce_to(key_raw, val_ty);
    let h_int = fb.hloml().external_call(
        "caml_hash",
        AttrFlag::Enabled,
        &[c10, c100, seed_int, key_val],
        int_ty,
    );
    let mask = fb.hloml().int_binop(HlomlIntBinOp::Sub, nb, c1);
    let idx = fb.hloml().int_binop(HlomlIntBinOp::And, h_int, mask);
    let b_val = fb.hloml().project_field(data_arr, idx, val_ty);

    let is_empty = fb.hloml().cmp(HlomlCmpPred::PhysEq, b_val, nil_v);
    let empty_i1 = fb.hloml().bool_to_i1(is_empty);

    let (cons_blk, _) = fb.create_block(&[]);
    let (hit_blk, _) = fb.create_block(&[]);
    let (miss1_blk, _) = fb.create_block(&[]);
    let (chain_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[res_ty]);
    fb.cf_cond_br(empty_i1, join_blk, &[none_res], cons_blk, &[]);

    let _ = fb.switch_to_block(cons_blk);
    let k1 = fb.hloml().project_field(b_val, c0, key_raw.ty);
    let d1 = fb.hloml().project_field(b_val, c1, val_ty);
    let eq_b = fb.hloml().cmp(HlomlCmpPred::StructEq, k1, key_raw);
    let eq_i1 = fb.hloml().bool_to_i1(eq_b);
    fb.cf_cond_br(eq_i1, hit_blk, &[], miss1_blk, &[]);

    let _ = fb.switch_to_block(hit_blk);
    let some_adt = fb.hloml().construct_adt(c0, &[d1]);
    let some_res = fb.hloml().coerce_to(some_adt, res_ty);
    fb.cf_br(join_blk, &[some_res]);

    let _ = fb.switch_to_block(miss1_blk);
    let next1 = fb.hloml().project_field(b_val, c2, val_ty);
    let next_empty = fb.hloml().cmp(HlomlCmpPred::PhysEq, next1, nil_v);
    let next_empty_i1 = fb.hloml().bool_to_i1(next_empty);
    fb.cf_cond_br(next_empty_i1, join_blk, &[none_res], chain_blk, &[]);

    let _ = fb.switch_to_block(chain_blk);
    let tbl_val = fb.hloml().coerce_to(tbl_rec, val_ty);
    let slow_v = fb
        .hloml()
        .direct_call(find_opt_sym, &[tbl_val, key_val], val_ty);
    let slow_res = fb.hloml().coerce_to(slow_v, res_ty);
    fb.cf_br(join_blk, &[slow_res]);

    let _ = fb.switch_to_block(join_blk);
    Ok(join_args.first().copied().unwrap_or(none_res))
}

/// Lowers OCaml 5 `Effect`, `Domain`, `Atomic`, `Atomic.Loc`, `Lazy`, `Array`, `Float.Array`, `Iarray`, and `Oo` module intrinsics.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `call_expr_id` - Enclosing `Expr::Apply` [`ExprId`].
/// * `prefix` - Dotted module prefix (`"Effect"`, `"Effect.Deep"`, `"Atomic.Loc"`, `"Float.Array"`).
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
    call_expr_id: ExprId,
    prefix: &str,
    name: &str,
    args: &[CallArg],
    res_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    if let Some(arr_val) =
        try_lower_array_storage_intrinsic(ctx, fb, call_expr_id, prefix, name, args, res_ty)?
    {
        return Ok(Some(arr_val));
    }
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    if let Some(sc_val) =
        try_lower_scalar_and_container_intrinsic(ctx, fb, prefix, name, args, res_ty)?
    {
        return Ok(Some(sc_val));
    }
    let Some(kind) = classify_qualified_intrinsic(prefix, name, args.len()) else {
        return Ok(None);
    };
    let has_stdlib = ctx
        .typed
        .arena
        .type_decls_iter()
        .any(|(_, d)| d.display_name == "in_channel" || d.display_name == "Stdlib.in_channel");
    if has_stdlib
        && (prefix == "Effect.Shallow" || prefix == "Domain" || prefix.starts_with("Domain."))
    {
        return Ok(None);
    }
    let mut vals = Vec::with_capacity(args.len());
    for a in args {
        vals.push(lower_expr(ctx, fb, a.expr)?);
    }
    let fallback = SsaVal { id: 0, ty: res_ty };
    let a0 = vals.first().copied().unwrap_or(fallback);
    let a1 = vals.get(1).copied().unwrap_or(a0);
    let a2 = vals.get(2).copied().unwrap_or(a1);
    let cl_ty = MlirType::Hloml(HlomlType::Closure);
    match kind {
        QualifiedIntrinsic::Handler(HandlerIntrinsic::DeepTry) => {
            let c0 = fb.hloml().const_int(0);
            let ec_raw = fb.hloml().project_field(a2, c0, cl_ty);
            let (rc, xc) = synthesize_try_with_retc_exnc(ctx, fb, res_ty);
            let ec = wrap_option_effc_closure(
                ctx,
                fb,
                ec_raw,
                MlirType::Hloml(HlomlType::ContDeep),
                res_ty,
            );
            Ok(Some(fb.hloml().match_with_deep(a0, a1, rc, xc, ec, res_ty)))
        }
        QualifiedIntrinsic::Handler(HandlerIntrinsic::DeepMatch) => {
            let c0 = fb.hloml().const_int(0);
            let c1 = fb.hloml().const_int(1);
            let c2 = fb.hloml().const_int(2);
            let rc = fb.hloml().project_field(a2, c0, cl_ty);
            let xc = fb.hloml().project_field(a2, c1, cl_ty);
            let ec_raw = fb.hloml().project_field(a2, c2, cl_ty);
            let ec = wrap_option_effc_closure(
                ctx,
                fb,
                ec_raw,
                MlirType::Hloml(HlomlType::ContDeep),
                res_ty,
            );
            Ok(Some(fb.hloml().match_with_deep(a0, a1, rc, xc, ec, res_ty)))
        }
        QualifiedIntrinsic::Handler(HandlerIntrinsic::ShallowContinue) => {
            let c0 = fb.hloml().const_int(0);
            let c1 = fb.hloml().const_int(1);
            let c2 = fb.hloml().const_int(2);
            let rc = fb.hloml().project_field(a2, c0, cl_ty);
            let xc = fb.hloml().project_field(a2, c1, cl_ty);
            let ec_raw = fb.hloml().project_field(a2, c2, cl_ty);
            let ec = wrap_option_effc_closure(
                ctx,
                fb,
                ec_raw,
                MlirType::Hloml(HlomlType::ContShallow),
                res_ty,
            );
            Ok(Some(
                fb.hloml().continue_with_shallow(a0, a1, rc, xc, ec, res_ty),
            ))
        }
        QualifiedIntrinsic::Simple(skind) => Ok(Some(emit_simple_qualified_intrinsic(
            fb, skind, a0, a1, a2, res_ty,
        ))),
    }
}

/// Synthesizes identity `retc = fun v -> v` and re-raising `exnc = fun e -> raise e` closures for `Effect.Deep.try_with`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `res_ty` - Handler result [`MlirType`].
///
/// # Returns
/// Pair `(retc_closure, exnc_closure)`.
fn synthesize_try_with_retc_exnc(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    res_ty: MlirType,
) -> (SsaVal, SsaVal) {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let retc_sym = ctx.fresh_symbol("try_with_retc");
    let mut rfb = FunctionBuilder::new(&retc_sym, SymbolVisibility::Private, &[res_ty], &[res_ty]);
    let rv = rfb
        .entry_args()
        .first()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: res_ty });
    rfb.func_return(&[rv]);
    ctx.module_builder.add_function(rfb.finish());

    let exnc_sym = ctx.fresh_symbol("try_with_exnc");
    let mut xfb = FunctionBuilder::new(&exnc_sym, SymbolVisibility::Private, &[val_ty], &[res_ty]);
    let ev = xfb
        .entry_args()
        .first()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: val_ty });
    let raised = xfb.hloml().raise(ev, res_ty);
    xfb.func_return(&[raised]);
    ctx.module_builder.add_function(xfb.finish());

    (
        fb.hloml().make_closure(&retc_sym, 1, &[]),
        fb.hloml().make_closure(&exnc_sym, 1, &[]),
    )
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

/// Formats a [`ModPath`] as a dotted string after expanding `-no-alias-deps` root module aliases
/// (`Stdlib.List` -> `"List"`, `UserLib.Foo` -> `"UserLib__Foo"`).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `mp` - Surface [`ModPath`].
///
/// # Returns
/// Canonical dotted module path string.
#[must_use]
pub fn format_mod_path_resolved(ctx: &LowerCtx<'_>, mp: &ModPath) -> String {
    match mp {
        ModPath::Ident(u) => {
            if !ctx.mod_env.contains_key(u.as_str())
                && !ctx.val_env.contains_key(u.as_str())
                && let Some(target) = ctx.typed.sig_body.module_aliases.get(u.as_str())
            {
                return target.clone();
            }
            u.as_str().to_owned()
        }
        ModPath::Dot(base, sub) => {
            let base_s = format_mod_path_resolved(ctx, base);
            if !base_s.contains('.')
                && !ctx.mod_env.contains_key(base_s.as_str())
                && !ctx.val_env.contains_key(base_s.as_str())
                && let Some(&sid) = ctx.typed.external_modules.get(base_s.as_str())
                && let Ok(SemSig::Structure(body)) = ctx.typed.arena.get_sig(sid)
                && let Some(target) = body.module_aliases.get(sub.as_str())
            {
                return target.clone();
            }
            format!("{base_s}.{}", sub.as_str())
        }
        ModPath::Apply(f, a) => format!(
            "{}({})",
            format_mod_path_resolved(ctx, f),
            format_mod_path_resolved(ctx, a)
        ),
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
    let node = ctx.ast.get(expr_id)?.clone();
    ctx.record_expr_span(node.span);
    let prev_loc = fb.set_current_loc(Some(ctx.span_to_mlir_loc(node.span)));
    let res = lower_expr_node(ctx, fb, expr_id, &node).map(|val| {
        if let Some(&erased_opts) = ctx.typed.erased_optional_args.get(&expr_id) {
            let zero = fb.hloml().const_int(0);
            let none_val = fb.hloml().construct_adt(zero, &[]);
            let none_args = vec![none_val; erased_opts];
            let clos_ty = MlirType::Hloml(HlomlType::Closure);
            let coerced = fb.hloml().coerce_to(val, clos_ty);
            fb.hloml().apply(coerced, &none_args, clos_ty)
        } else {
            val
        }
    });
    let _ = fb.set_current_loc(prev_loc);
    res
}

/// Dispatches an already-fetched [`olang_syntax::ast::AstNode<Expr>`] into `hloml` operations.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `expr_id` - Surface [`ExprId`].
/// * `node` - Cloned expression node.
///
/// # Returns
/// Produced [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lowering failure.
fn lower_expr_node(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    expr_id: ExprId,
    node: &olang_syntax::ast::AstNode<Expr>,
) -> OlangResult<SsaVal> {
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    if ctx
        .active_tmc
        .as_ref()
        .is_some_and(|tmc| tmc.leaf_tail_ids.contains(&expr_id))
    {
        return tmc_lower::lower_tmc_leaf_expr(ctx, fb, expr_id, node);
    }
    let expected_ty = resolve_expr_expected_ty(ctx, expr_id);
    let val = match &node.kind {
        Expr::Constant(c) => lower_constant_or_format_expr(ctx, fb, expr_id, c),
        Expr::Ident(q) => lower_ident_expr(ctx, fb, q, node.span, expected_ty),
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
        Expr::Apply { func, args } => apply_expression(ctx, fb, expr_id, *func, args, expected_ty)?,
        Expr::Match { scrutinee, arms } => {
            lower_match_expr(ctx, fb, *scrutinee, arms, expected_ty, node.span)?
        }
        Expr::Try { body, arms } => lower_try_expr(ctx, fb, *body, arms, expected_ty, node.span)?,
        Expr::Tuple(items) => lower_tuple_expr(ctx, fb, items)?,
        Expr::Construct { ctor, arg } => {
            lower_construct_expr(ctx, fb, expr_id, ctor, *arg, expected_ty)?
        }
        Expr::PolyVariant { tag, arg } => lower_poly_variant_expr(ctx, fb, tag.as_str(), *arg)?,
        Expr::Record { base, fields } => lower_record_expr(ctx, fb, expr_id, *base, fields)?,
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
        Expr::Sequence { first, second } => lower_seq_expr(ctx, fb, *first, *second)?,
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
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        Expr::SendMethod { recv, method_name } => {
            lower_send_method(ctx, fb, *recv, method_name.as_str(), expected_ty)?
        }
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        Expr::NewInstance(q) => lower_new_instance(ctx, fb, q, expected_ty)?,
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        Expr::SetInstVar { name, value } => lower_set_inst_var(ctx, fb, name.as_str(), *value)?,
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        Expr::CloneObject(updates) => lower_clone_object(ctx, fb, updates)?,
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        Expr::ImmediateObject(obody) => lower_immediate_object(ctx, fb, obody)?,
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        Expr::SendMethod { .. }
        | Expr::NewInstance(_)
        | Expr::SetInstVar { .. }
        | Expr::CloneObject(_)
        | Expr::ImmediateObject(_) => fb.hloml().const_unit(),
        Expr::PackModule { expr, sig_ty } => {
            module_object_lower::lower_pack_module_expr(ctx, fb, expr_id, *expr, sig_ty.as_ref())?
        }
        Expr::Assert(cond) => lower_assert_expr(ctx, fb, *cond, node.span)?,
        Expr::Lazy(inner) => lower_lazy_expr(ctx, fb, *inner)?,
        Expr::Extension { name, payload } => {
            lower_extension_expr(ctx, fb, name.as_str(), payload, expected_ty)?
        }
    };
    Ok(fb.hloml().coerce_to(val, expected_ty))
}

/// Resolves the expected [`MlirType`] for `expr_id`, returning `!hloml.unit` inside destination-passing TMC tails.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `expr_id` - Expression handle.
///
/// # Returns
/// Expected [`MlirType`].
fn resolve_expr_expected_ty(ctx: &LowerCtx<'_>, expr_id: ExprId) -> MlirType {
    if ctx
        .active_tmc
        .as_ref()
        .is_some_and(|tmc| tmc.dst.is_some() && tmc.all_tail_ids.contains(&expr_id))
    {
        MlirType::Hloml(HlomlType::Unit)
    } else {
        ctx.expr_mlir_type(expr_id)
    }
}

/// Lowers `first; second` sequence expressions in left-to-right order.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `first` - Discarded LHS [`ExprId`].
/// * `second` - Returned RHS [`ExprId`].
///
/// # Returns
/// Lowered `second` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on sub-expression lowering failure.
fn lower_seq_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    first: ExprId,
    second: ExprId,
) -> OlangResult<SsaVal> {
    let _ = lower_expr(ctx, fb, first)?;
    lower_expr(ctx, fb, second)
}

/// Lowers `lazy <expr>` by lifting a zero-arg thunk and wrapping it with `hloml.make_lazy`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `inner` - Delayed body [`ExprId`].
///
/// # Returns
/// `!hloml.val` lazy block [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on thunk lowering failure.
fn lower_lazy_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    inner: ExprId,
) -> OlangResult<SsaVal> {
    let thunk = lift_zero_arg_thunk(ctx, fb, inner)?;
    Ok(fb.hloml().make_lazy(thunk))
}

/// Lowers a [`Constant`] or nominal `CamlinternalFormatBasics.format6` GADT literal.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `expr_id` - Constant expression [`ExprId`].
/// * `c` - Parsed [`Constant`].
///
/// # Returns
/// Lowered constant or `Format (fmt, str)` ADT [`SsaVal`].
fn lower_constant_or_format_expr(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    expr_id: ExprId,
    c: &Constant,
) -> SsaVal {
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    if let Some(gnode) = ctx.typed.format_gadt_ast.get(&expr_id)
        && format_lower::is_nominal_format6_type(
            &ctx.typed.arena,
            ctx.typed.expr_types.get(&expr_id).copied(),
        )
    {
        return format_lower::lower_format_gadt_node(fb, gnode);
    }
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    let _ = (ctx, expr_id);
    lower_constant(fb, c)
}

/// Lowers a tuple expression `(e1, ..., en)` in OCaml right-to-left evaluation order.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `items` - Optional-label `(Option<LabelIdent>, ExprId)` tuple elements.
///
/// # Returns
/// Constructed `!hloml.val` tuple [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on sub-expression lowering failure.
fn lower_tuple_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    items: &[(Option<olang_types::compiler::LabelIdent>, ExprId)],
) -> OlangResult<SsaVal> {
    let mut vals = Vec::with_capacity(items.len());
    for (_, item_id) in items.iter().rev() {
        vals.push(lower_expr(ctx, fb, *item_id)?);
    }
    vals.reverse();
    Ok(fb.hloml().construct_tuple(&vals))
}

/// Lowers a polymorphic variant constructor expression `` `Tag `` or `` `Tag payload ``.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `tag` - Backtick constructor tag name without leading `` ` ``.
/// * `arg` - Optional payload [`ExprId`].
///
/// # Returns
/// Constructed `!hloml.val` polymorphic variant [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on payload lowering failure.
fn lower_poly_variant_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    tag: &str,
    arg: Option<ExprId>,
) -> OlangResult<SsaVal> {
    let payload = match arg {
        Some(aid) => Some(lower_expr(ctx, fb, aid)?),
        None => None,
    };
    let h = fb.hloml().const_int(compute_tag_hash_i64(tag));
    Ok(fb.hloml().poly_var_make(h, payload))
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
    let saved_z = ctx.zero_cap_fns.clone();
    let _ = lower_let_group(ctx, fb, rec_flag, bindings)?;
    let out = lower_expr(ctx, fb, body)?;
    ctx.val_env = saved;
    ctx.mod_env = saved_m;
    ctx.fn_params = saved_p;
    ctx.zero_cap_fns = saved_z;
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
    let slot = ctx
        .resolve_field_for_expr(base, field.as_str())
        .map_or(0, |f| f.slot_index);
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
        if let Some(&v) = ctx.val_env.get(&name)
            && ctx
                .zero_cap_fns
                .get(&name)
                .is_none_or(|z| z.defining_ssa_id != Some(v.id))
        {
            cap_names.push(name);
            cap_vals.push(v);
        }
    }
    let saved = ctx.val_env.clone();
    let saved_m = ctx.mod_env.clone();
    let saved_z = ctx.zero_cap_fns.clone();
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
    let mut sub_z = BTreeMap::new();
    for (zk, zv) in &saved_z {
        if !ctx.val_env.contains_key(zk) {
            let mut updated = zv.clone();
            updated.defining_ssa_id = None;
            sub_z.insert(zk.clone(), updated);
        }
    }
    ctx.zero_cap_fns = sub_z;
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
    ctx.zero_cap_fns = saved_z;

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
/// * `expr_id` - Enclosing [`ExprId`] for type-directed constructor resolution.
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
    expr_id: ExprId,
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
            let dyn_exn = resolve_dynamic_exn_stamp(ctx, fb, qual.module_path.as_ref(), cname);
            let sem_ty = ctx.typed.expr_types.get(&expr_id).copied();
            let desc = ctx.resolve_ctor_for_sem_ty(sem_ty, qual.module_path.as_ref(), cname);
            let payload_vals = collect_ctor_arg_vals(ctx, fb, arg, desc.as_ref())?;
            if let Some(st_val) = dyn_exn {
                let v_ty = MlirType::Hloml(HlomlType::Val);
                let mut ops: Vec<SsaVal> = payload_vals
                    .into_iter()
                    .map(|v| fb.hloml().coerce_to(v, v_ty))
                    .collect();
                ops.push(fb.hloml().coerce_to(st_val, v_ty));
                return Ok(fb.emit_op1(
                    "hloml.make_exn",
                    &ops,
                    vec![
                        (String::from("exn"), MlirAttr::Str(cname.to_owned())),
                        (
                            String::from("dynamic_tag"),
                            MlirAttr::Flag(AttrFlag::Enabled),
                        ),
                    ],
                    MlirType::Hloml(HlomlType::Adt),
                ));
            }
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

/// Resolves a dynamic generative exception stamp for local/functor `exception` constructors if active.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `mod_path` - Optional qualifying [`ModPath`].
/// * `cname` - Exception constructor name.
///
/// # Returns
/// `Some(stamp_ssa)` when `cname` refers to a dynamically generated exception.
pub(crate) fn resolve_dynamic_exn_stamp(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    mod_path: Option<&ModPath>,
    cname: &str,
) -> Option<SsaVal> {
    if let Some(mp) = mod_path {
        let mdesc = resolve_mod_path_val(ctx, fb, mp)?;
        let pos = mdesc.slot_names.iter().position(|s| s == cname)?;
        let idx = fb.hloml().const_int(i64::try_from(pos).unwrap_or(0));
        return Some(
            fb.hloml()
                .unpack_module(mdesc.ssa, idx, MlirType::Hloml(HlomlType::Int)),
        );
    }
    ctx.val_env.get(&format!("$exn_stamp${cname}")).copied()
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
    let multi_arity = desc.is_none_or(|d| d.arity > 1);
    if multi_arity
        && let Expr::Tuple(items) = &arg_kind
        && items.iter().all(|(lbl, _)| lbl.is_none())
    {
        let mut vals = Vec::with_capacity(items.len());
        for (_, sub_id) in items.iter().rev() {
            vals.push(lower_expr(ctx, fb, *sub_id)?);
        }
        vals.reverse();
        return Ok(vals);
    }
    Ok(vec![lower_expr(ctx, fb, aid)?])
}

/// Evaluates record field initializers in right-to-left OCaml order, then permutes into canonical slot order.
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
    for rf in fields.iter().rev() {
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
/// * `rec_expr_id` - Enclosing record [`ExprId`].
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
    rec_expr_id: ExprId,
    base: Option<ExprId>,
    fields: &[RecordExprField],
) -> OlangResult<SsaVal> {
    let first_desc = fields
        .first()
        .and_then(|rf| ctx.resolve_field_for_expr(rec_expr_id, rf.field.name.as_str()));
    let expected_rec_ty = ctx.expr_mlir_type(rec_expr_id);
    if let Some(base_id) = base {
        let base_val = lower_expr(ctx, fb, base_id)?;
        let unit_fallback = fb.hloml().const_unit();
        if first_desc
            .as_ref()
            .is_some_and(|d| d.unboxed == UnboxedFlag::Unboxed)
        {
            let rf_opt = fields.first();
            let val = match rf_opt.and_then(|rf| rf.value) {
                Some(eid) => lower_expr(ctx, fb, eid)?,
                None => rf_opt
                    .and_then(|rf| ctx.val_env.get(rf.field.name.as_str()).copied())
                    .unwrap_or(base_val),
            };
            return Ok(fb.hloml().coerce_to(val, expected_rec_ty));
        }
        if let Some(d) = first_desc.as_ref().filter(|d| d.is_flat_float) {
            let mut updates_map = BTreeMap::new();
            for rf in fields {
                let fname = rf.field.name.as_str();
                let slot = ctx
                    .resolve_field_for_expr(rec_expr_id, fname)
                    .map_or(0, |fd| fd.slot_index);
                let val = match rf.value {
                    Some(eid) => lower_expr(ctx, fb, eid)?,
                    None => ctx.val_env.get(fname).copied().unwrap_or(unit_fallback),
                };
                updates_map.insert(slot, val);
            }
            let base_fa = fb
                .hloml()
                .coerce_to(base_val, MlirType::Hloml(HlomlType::FloatArray));
            let mut all_slots = Vec::with_capacity(d.all_fields.len());
            for pos in 0..d.all_fields.len() {
                let slot_i64 = i64::try_from(pos).unwrap_or(0);
                let elem = if let Some(&upd) = updates_map.get(&slot_i64) {
                    upd
                } else {
                    let idx_v = fb.hloml().const_int(slot_i64);
                    fb.hloml()
                        .float_array_get(base_fa, idx_v, BoundsCheckMode::ProvablyInBounds)
                };
                all_slots.push(elem);
            }
            let new_fa = fb.hloml().construct_float_array(&all_slots);
            return Ok(fb
                .hloml()
                .coerce_to(new_fa, MlirType::Hloml(HlomlType::Record)));
        }
        let mut indices = Vec::with_capacity(fields.len());
        let mut updates = Vec::with_capacity(fields.len());
        for rf in fields {
            let fname = rf.field.name.as_str();
            let slot = ctx
                .resolve_field_for_expr(rec_expr_id, fname)
                .map_or(0, |d| d.slot_index);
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
        && first_desc
            .as_ref()
            .is_some_and(|d| d.unboxed == UnboxedFlag::Unboxed)
    {
        return Ok(fb.hloml().coerce_to(sole, expected_rec_ty));
    }
    let rec_ssa = if first_desc.as_ref().is_some_and(|d| d.is_flat_float) {
        let fa = fb.hloml().construct_float_array(&slot_vals);
        fb.hloml().coerce_to(fa, MlirType::Hloml(HlomlType::Record))
    } else {
        fb.hloml().construct_record(&slot_vals)
    };
    let is_immortal_const = first_desc.as_ref().is_some_and(|d| !d.has_mutable_field)
        && fields
            .iter()
            .all(|rf| rf.value.is_some_and(|eid| is_closed_const_expr(ctx, eid)));
    if is_immortal_const {
        return Ok(fb.hloml().external_call(
            "caml_pin_immortal_const",
            AttrFlag::Disabled,
            &[rec_ssa],
            MlirType::Hloml(HlomlType::Record),
        ));
    }
    Ok(rec_ssa)
}

/// Checks whether `expr_id` is a closed, side-effect-free immutable constant expression matching
/// OCaml 5's `StructuredConst` static allocation criterion.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `expr_id` - Candidate [`ExprId`].
///
/// # Returns
/// `true` iff `expr_id` evaluates purely to an immutable compile-time constant.
#[must_use]
pub fn is_closed_const_expr(ctx: &LowerCtx<'_>, expr_id: ExprId) -> bool {
    let Ok(node) = ctx.ast.get(expr_id) else {
        return false;
    };
    if matches!(&node.kind, Expr::Constant(_)) {
        true
    } else if let Expr::Tuple(items) = &node.kind {
        items.iter().all(|(_, id)| is_closed_const_expr(ctx, *id))
    } else if let Expr::PolyVariant { arg, .. } = &node.kind {
        arg.is_none_or(|id| is_closed_const_expr(ctx, id))
    } else if let Expr::Construct { ctor, arg } = &node.kind {
        match ctor {
            ConstructorHead::Nil => true,
            ConstructorHead::Cons(hd_id, tl_id) => {
                is_closed_const_expr(ctx, *hd_id) && is_closed_const_expr(ctx, *tl_id)
            }
            ConstructorHead::Named(qual) => {
                let is_adt = ctx
                    .ctors
                    .get(qual.name.as_str())
                    .is_none_or(|d| d.flavor == CtorFlavor::Adt);
                is_adt && arg.is_none_or(|id| is_closed_const_expr(ctx, id))
            }
        }
    } else if let Expr::Record { base: None, fields } = &node.kind {
        let immutable = fields.first().is_some_and(|rf| {
            ctx.resolve_field_for_expr(expr_id, rf.field.name.as_str())
                .is_some_and(|d| !d.has_mutable_field)
        });
        immutable
            && fields
                .iter()
                .all(|rf| rf.value.is_some_and(|eid| is_closed_const_expr(ctx, eid)))
    } else {
        false
    }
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
    if let Some(desc) = ctx.resolve_field_for_expr(base, field.as_str()) {
        if desc.unboxed == UnboxedFlag::Unboxed {
            return Ok(fb.hloml().coerce_to(rec_val, res_ty));
        }
        let idx = fb.hloml().const_int(desc.slot_index);
        if desc.is_flat_float {
            let fa = fb
                .hloml()
                .coerce_to(rec_val, MlirType::Hloml(HlomlType::FloatArray));
            let raw_f = fb
                .hloml()
                .float_array_get(fa, idx, BoundsCheckMode::ProvablyInBounds);
            return Ok(fb.hloml().coerce_to(raw_f, res_ty));
        }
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
    let desc = ctx.resolve_field_for_expr(base, field.as_str());
    let idx = fb
        .hloml()
        .const_int(desc.as_ref().map_or(0, |d| d.slot_index));
    if desc.as_ref().is_some_and(|d| d.is_flat_float) {
        let fa = fb
            .hloml()
            .coerce_to(rec_val, MlirType::Hloml(HlomlType::FloatArray));
        return Ok(fb
            .hloml()
            .float_array_set(fa, idx, rhs_val, BoundsCheckMode::ProvablyInBounds));
    }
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
        let storage = ctx.typed.expr_array_storage_kind(base);
        if let Some(rhs_id) = assign {
            let rhs = lower_expr(ctx, fb, rhs_id)?;
            return Ok(match storage {
                ArrayStorageKind::UniformFloat64 => {
                    fb.hloml()
                        .float_array_set(container, *sole_idx, rhs, BoundsCheckMode::Checked)
                }
                ArrayStorageKind::GenericValue => fb.hloml().array_set(container, *sole_idx, rhs),
            });
        }
        return Ok(match storage {
            ArrayStorageKind::UniformFloat64 => {
                fb.hloml()
                    .float_array_get(container, *sole_idx, BoundsCheckMode::Checked)
            }
            ArrayStorageKind::GenericValue => fb.hloml().array_get(container, *sole_idx, res_ty),
        });
    }
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    if bracket == IndexBracket::Brace {
        return lower_bigarray_brace_index(ctx, fb, container, &idx_vals, assign, res_ty);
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
        (_, None) => {
            let idx_arr = fb.hloml().construct_array(call_ops.get(1..).unwrap_or(&[]));
            call_ops.truncate(1);
            call_ops.push(idx_arr);
            "caml_ba_get_generic"
        }
        (_, Some(rhs_id)) => {
            let idx_arr = fb.hloml().construct_array(call_ops.get(1..).unwrap_or(&[]));
            call_ops.truncate(1);
            call_ops.push(idx_arr);
            call_ops.push(lower_expr(ctx, fb, rhs_id)?);
            "caml_ba_set_generic"
        }
    };
    Ok(fb
        .hloml()
        .external_call(prim, AttrFlag::Disabled, &call_ops, res_ty))
}

/// Lowers `ba.{i}`, `ba.{i, j}`, `ba.{i, j, k}`, and `> 3`-D `Bigarray` indexing and mutation.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `container` - Lowered `Bigarray` [`SsaVal`].
/// * `idx_vals` - Lowered coordinate [`SsaVal`] slice.
/// * `assign` - Optional assigned RHS [`ExprId`].
/// * `res_ty` - Expected result [`MlirType`].
///
/// # Returns
/// Element or `!hloml.unit` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub fn lower_bigarray_brace_index(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    container: SsaVal,
    idx_vals: &[SsaVal],
    assign: Option<ExprId>,
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let mut ops = Vec::with_capacity(idx_vals.len().saturating_add(2));
    ops.push(container);
    let prim = match (idx_vals.len(), assign) {
        (1, None) => {
            ops.extend_from_slice(idx_vals);
            "caml_ba_get_1"
        }
        (2, None) => {
            ops.extend_from_slice(idx_vals);
            "caml_ba_get_2"
        }
        (3, None) => {
            ops.extend_from_slice(idx_vals);
            "caml_ba_get_3"
        }
        (_, None) => {
            ops.push(fb.hloml().construct_array(idx_vals));
            "caml_ba_get_generic"
        }
        (1, Some(rhs)) => {
            ops.extend_from_slice(idx_vals);
            ops.push(lower_expr(ctx, fb, rhs)?);
            "caml_ba_set_1"
        }
        (2, Some(rhs)) => {
            ops.extend_from_slice(idx_vals);
            ops.push(lower_expr(ctx, fb, rhs)?);
            "caml_ba_set_2"
        }
        (3, Some(rhs)) => {
            ops.extend_from_slice(idx_vals);
            ops.push(lower_expr(ctx, fb, rhs)?);
            "caml_ba_set_3"
        }
        (_, Some(rhs)) => {
            ops.push(fb.hloml().construct_array(idx_vals));
            ops.push(lower_expr(ctx, fb, rhs)?);
            "caml_ba_set_generic"
        }
    };
    Ok(fb
        .hloml()
        .external_call(prim, AttrFlag::Disabled, &ops, res_ty))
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

/// Lowers an elaborated [`TypedModule`] with an [`ImportedOcmxTable`] into an [`MlirModuleSpec`]
/// and its exported [`OcmxExportSymbol`] descriptors.
///
/// # Arguments
/// * `typed` - Elaborated `.ml` or `.mli` [`TypedModule`] from `olang-sema`.
/// * `imported_ocmx` - Imported cross-module `.ocmx` symbol and snippet table.
///
/// # Returns
/// Pair `(module_spec, exported_ocmx_symbols)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any AST handle inside `typed` is out of bounds.
pub fn lower_typed_module_with_ocmx(
    typed: &TypedModule,
    imported_ocmx: &ImportedOcmxTable,
) -> OlangResult<(MlirModuleSpec, Vec<OcmxExportSymbol>)> {
    let (spec, exports, _) = lower_typed_module_with_ocmx_and_warnings(
        typed,
        imported_ocmx,
        WarningFilterSet::default(),
    )?;
    Ok((spec, exports))
}

/// Lowers an elaborated [`TypedModule`] with imported `.ocmx` summaries and `warning_filters`,
/// returning `(module_spec, exported_ocmx_symbols, lowering_warnings)`.
///
/// # Arguments
/// * `typed` - Elaborated `.ml` or `.mli` [`TypedModule`] from `olang-sema`.
/// * `imported_ocmx` - Imported cross-module `.ocmx` symbol and snippet table.
/// * `warning_filters` - Active [`WarningFilterSet`] (`-w` / `-warn-error`).
///
/// # Returns
/// Triple `(module_spec, exported_ocmx_symbols, lowering_warnings)`.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles or fatal-promoted lowering warnings.
pub fn lower_typed_module_with_ocmx_and_warnings(
    typed: &TypedModule,
    imported_ocmx: &ImportedOcmxTable,
    warning_filters: WarningFilterSet,
) -> OlangResult<(MlirModuleSpec, Vec<OcmxExportSymbol>, Vec<SemaDiagnostic>)> {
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
        return Ok((mb.finish(), Vec::new(), Vec::new()));
    };

    let mut ctx = LowerCtx::with_ocmx(typed, &unit.arena, imported_ocmx);
    ctx.warning_filters = warning_filters;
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
    let entry_spec = entry_fb.finish();
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    {
        let entry_def_line = unit
            .items
            .first()
            .and_then(|&id| unit.arena.get(id).ok())
            .map_or(LineNumber::ONE, |n| ctx.span_line(n.span));
        let entry_spans = std::mem::take(&mut ctx.active_fn_line_spans);
        let entry_map = olang_codegen::FunctionLineMap::proportional(entry_def_line, entry_spans);
        olang_codegen::register_lowered_function_lines(entry_spec.sym_name.clone(), entry_map);
    }
    let mut module_spec = std::mem::take(&mut ctx.module_builder).finish();
    module_spec.functions.push(entry_spec);
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    let ocmx_exports = {
        let exports = emit_public_ocmx_exports(&unit_sym, &ctx, typed, &mut module_spec);
        wasm_ffi::emit_wasm_export_wrappers(&unit_sym, &ctx, typed, unit, &mut module_spec)?;
        exports
    };
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    let ocmx_exports = {
        let _ = &unit_sym;
        Vec::new()
    };
    Ok((module_spec, ocmx_exports, ctx.lowering_warnings))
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
    let (spec, _) = lower_typed_module_with_ocmx(typed, empty_imported_ocmx())?;
    Ok(spec)
}

/// Lowers a [`TypedModule`] with imported `.ocmx` direct-entry summaries to `hloml` and verifies via `backend`.
///
/// # Arguments
/// * `typed` - Elaborated [`TypedModule`].
/// * `imported_ocmx` - Imported cross-module `.ocmx` direct-entry and snippet table.
/// * `backend` - Mutable [`MlirBackendPort`] (`MeliorBackend` in production).
///
/// # Returns
/// Verified canonical [`VerifiedMlirText`].
///
/// # Errors
/// Returns [`OlangError`] on AST lowering, dialect registration, or MLIR verification failure.
pub fn lower_typed_module_to_hloml_with_ocmx(
    typed: &TypedModule,
    imported_ocmx: &ImportedOcmxTable,
    backend: &mut dyn MlirBackendPort,
) -> OlangResult<VerifiedMlirText> {
    let (spec, _) = lower_typed_module_with_ocmx(typed, imported_ocmx)?;
    let engine = MlirEngine::<Unregistered>::new(backend).register_olang_dialects()?;
    engine.build_and_verify_module(&typed.unit_name, &spec)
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
    lower_typed_module_to_hloml_with_ocmx(typed, empty_imported_ocmx(), backend)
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
    let imported = match fs {
        Some(fs_port) => ImportedOcmxTable::load_from_include_dirs(
            &config.include_dirs,
            fs_port,
            None,
            CrossModuleInlineMode::Disabled,
        )?,
        None => ImportedOcmxTable::default(),
    };
    let (spec, _, lowering_warnings) =
        lower_typed_module_with_ocmx_and_warnings(&typed, &imported, config.warning_filters)?;
    let engine = MlirEngine::<Unregistered>::new(backend).register_olang_dialects()?;
    let verified = engine.build_and_verify_module(&typed.unit_name, &spec)?;
    let mut all_warnings = typed.warnings;
    all_warnings.extend(lowering_warnings);
    Ok((verified, all_warnings))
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
