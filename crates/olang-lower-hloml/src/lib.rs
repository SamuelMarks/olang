// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room OCaml 5.5.2 typed AST to `hloml` MLIR dialect lowerer (`olang-fc1 -emit-hloml`).
//!
//! Coordinates [`pattern_compile`] (Maranget pattern matrices, shared `|` join blocks, `when`
//! guard backtracking, 5.5.2 signed 63-bit range bounds, `exception` and 5.3 `effect` arms),
//! [`closure_lower`] (`~lbl`/`?opt` commutation & defaults, minimal capture `make_closure` /
//! `make_rec_closures`, constructive `let rec` cycles), and [`module_object_lower`] (structures,
//! slot-thinning coercions, functors, 5.5 modular explicits, `module rec`, classes/objects, and
//! `[@@unboxed]` erasure).

/// Tuples, ADTs, polymorphic variants, records, projections, arrays, and Bigarray `.{}`.
///
pub mod data_and_containers;
/// Core expression lowering, constants, identifiers, loops, and `let*` bindings.
///
pub mod expr_lower;
/// Semantic-to-`hloml` type translation, metadata registration, and C FFI calls.
///
pub mod ffi_and_types;
/// Qualified stdlib intrinsics, flat `floatarray` storage ops, and inline array loops.
///
pub mod intrinsics_array_mem;
/// Scalar operator intrinsics and inline `List`/`Queue`/`Hashtbl` helpers.
///
pub mod intrinsics_scalar;

use crate::closure_lower::ClosureParamSpec;
use crate::module_object_lower::ActiveObjectSelf;
use crate::module_object_lower::ClassDesc;
use crate::module_object_lower::ModValDesc;
use crate::module_object_lower::apply_module_coercion;
use crate::module_object_lower::lower_struct_items_into_slots;
use crate::ocmx_lower::TopLevelCapExportFn;
use crate::ocmx_lower::ZeroCapFn;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use crate::ocmx_lower::emit_public_ocmx_exports;
use olang_codegen::CrossModuleInlineMode;
use olang_codegen::ImportedOcmxTable;
use olang_codegen::OcmxClassLayout;
use olang_codegen::OcmxExportSymbol;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_error::warnings::OcamlWarningNumber;
use olang_error::warnings::WarningDisposition;
use olang_error::warnings::WarningFilterSet;
use olang_mlir::MlirBackendPort;
use olang_mlir::MlirEngine;
use olang_mlir::Unregistered;
use olang_mlir::VerifiedMlirText;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirModuleBuilder;
use olang_mlir::builder::MlirModuleSpec;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_ports::fs::FsPort;
use olang_sema::SemaConfig;
use olang_sema::TypedModule;
use olang_sema::check_implementation;
use olang_sema::check_interface;
use olang_sema::checker::SemaDiagnostic;
use olang_sema::checker::extract_attr_string_payload;
use olang_sema::types::AtomicFieldFlag;
use olang_sema::types::CtorInfo;
use olang_sema::types::CtorPayload;
use olang_sema::types::PrimTy;
use olang_sema::types::SemSig;
use olang_sema::types::SemTypeKind;
use olang_sema::types::Ty;
use olang_sema::types::TypeArena;
use olang_sema::types::TypeId;
use olang_sema::types::UnboxedFlag;
use olang_sema::types::builtin_stamps;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::AttrPayload;
use olang_syntax::ast::Attribute;
use olang_syntax::ast::Constant;
use olang_syntax::ast::Expr;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::MutableFlag;
use olang_syntax::ast::ValueName;
use olang_types::compiler::ExprId;
use olang_types::ocaml_abi::PolyVariantTagHash;
use olang_types::paths::NonEmptyText;
use olang_types::span::LineNumber;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::OnceLock;

pub(crate) use self::data_and_containers::resolve_dynamic_exn_stamp;
pub use self::data_and_containers::{is_closed_const_expr, lower_bigarray_brace_index};
pub use self::expr_lower::{
    format_mod_path_flat, format_mod_path_resolved, lower_constant, lower_expr, lower_ident_expr,
    parse_ocaml_float_lit, parse_ocaml_int_lit, synthesize_builtin_value,
};
pub use self::ffi_and_types::{
    lower_type_id, register_exception_meta, register_external_meta, register_type_decls_meta,
    register_type_ext_meta, register_type_ext_meta_with_stamps,
};
pub use self::intrinsics_array_mem::{lower_array_fold_left_inline, try_lower_array_init_inline};
pub use self::intrinsics_scalar::{
    try_lower_builtin_call, try_lower_scalar_and_container_intrinsic,
};

/// Closure lifting, `~lbl`/`?opt` defaulting & commutation, and `let rec` lowering.
///
pub mod closure_lower;
/// Compile-time `format6` GADT ADT materialization.
///
pub mod format_lower;
/// Module structures, coercions, functors, 5.5 modular explicits, `module rec`, objects & `[@@unboxed]`.
///
pub mod module_object_lower;
/// Cross-module `.ocmx` direct-entry synthesis, zero-capture function tracking, and `hloml` inlining.
///
pub mod ocmx_lower;
/// Maranget pattern-matrix compiler, shared `|` join blocks, `when` guards, and 5.3 `effect` arms.
///
pub mod pattern_compile;
/// OCaml 5 `[@tail_mod_cons]` (TMC) destination-passing transformation for constant-stack recursion.
///
pub mod tmc_lower;
/// `WebAssembly` `[@@wasm_export]` / `[@@wasm_import]` FFI metadata extraction and wrapper synthesis.
///
pub mod wasm_ffi;

pub use wasm_ffi::{
    WasmAbiValueKind, WasmExportSpec, WasmImportSpec, WasmModuleBindingsSpec, WasmParamSpec,
    extract_wasm_module_bindings,
};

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
