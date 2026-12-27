// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `oml -> llvm` MLIR dialect conversion, inline bump allocation, GC frametables, and tail calls.
//!
//! Lowers `!oml.value` -> `i64`, `!oml.header` -> `i64`, and `!oml.domain_state` / `!oml.fiber` /
//! `!oml.c_ptr` -> `!llvm.ptr`, expands inline minor-heap bump checks (`young_ptr - byte_size >= young_limit`)
//! with cold `@olang_rt_call_gc` slow-paths, computes exact backward-dataflow GC pointer bitmaps across
//! every safepoint, `oml.c_call_gc`, and fiber switch, spills live roots to stack frame slots, emits
//! `@olang_frametable_<unit>` global descriptor tables, and preserves `tail` / `musttail` markers.

/// CFG GC-root liveness fixed-point analysis, safepoint spill planning, and `tailcc` closure ccc shims.
mod gc_liveness;
/// Direct in-memory `LlvmDialectBuilder` CFG terminators, external declarations, and module assembly.
mod in_memory_module;
/// Direct in-memory `LlvmDialectBuilder` instruction lowering for constants, memory, calls, and statepoints.
mod in_memory_ops;
/// Textual LLVM MLIR inline nursery bump allocation, float array GEPs, write barriers, and safepoints.
mod text_alloc_and_tags;
/// Textual closure application, fibers, atomics, `[@@noalloc]`/GC C FFI calls, and inline exception traps.
mod text_calls_and_atomics;
/// Textual block header ops, method cache lookups, direct calls, self-tail loops, and closure allocation.
mod text_data_and_floats;
/// Textual MLIR `llvm` per-function/per-block emission driver, debug passthroughs, and verified entrypoints.
mod text_fn_driver;
/// WebAssembly coalesced linear-memory shadow-stack root framing, tail-loop prologues, and Asyncify checks.
mod wasm_shadow_roots;

use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OmlType;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_types::GcLeafStatus;
use olang_types::compiler::GcRootLoweringMode;
use olang_types::compiler::LlvmCallingConv;
use olang_types::ocaml_abi::ArbitraryRootBitmap;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

pub use self::gc_liveness::FrametableSiteEntry;
use self::gc_liveness::{GcLivenessPlan, SafepointBranchScope, coerce_llvm_dialect_val};
pub use self::in_memory_module::{
    convert_oml_to_llvm_in_memory, convert_oml_to_llvm_with_builder, parse_in_memory_llvm_text,
};
pub use self::text_fn_driver::{
    convert_oml_to_llvm_text, convert_oml_to_llvm_text_with_mode, convert_oml_to_llvm_verified,
    convert_oml_to_llvm_verified_with_mode, encode_static_ocaml_string_words,
};
use self::wasm_shadow_roots::{DeferredWasmRootsLink, DomainArgPresence};

/// Word offset `0` (`0` bytes) of `young_ptr` inside `#[repr(C)] CamlDomainState`.
pub const DOMAIN_YOUNG_PTR_WORD: i64 = 0;

/// Word offset `1` (`8` bytes) of `young_limit` inside `#[repr(C)] CamlDomainState`.
pub const DOMAIN_YOUNG_LIMIT_WORD: i64 = 1;

/// Word offset `2` (`16` bytes) of `young_start` inside `#[repr(C)] CamlDomainState`.
pub const DOMAIN_YOUNG_START_WORD: i64 = 2;

/// Word offset `3` (`24` bytes) of `young_end` inside `#[repr(C)] CamlDomainState`.
pub const DOMAIN_YOUNG_END_WORD: i64 = 3;

/// Word offset `6` (`48` bytes) of `exn_handler` inside `#[repr(C)] CamlDomainState`.
pub const DOMAIN_EXN_HANDLER_WORD: i64 = 6;

/// Word offset `12` (`96` bytes) of `fiber_tail_elig` inside `#[repr(C)] CamlDomainState`.
pub const DOMAIN_FIBER_TAIL_ELIG_WORD: i64 = 12;

/// Maps an `oml` or builtin [`MlirType`] to its MLIR `llvm` dialect type string (`i64`, `!llvm.ptr`, etc.)
/// under [`GcRootLoweringMode::ShadowStackFallback`].
///
/// # Arguments
/// * `ty` - Input [`MlirType`].
///
/// # Returns
/// Canonical MLIR `llvm` dialect type string.
#[must_use]
pub const fn lower_oml_type_to_llvm_str(ty: MlirType) -> &'static str {
    match ty {
        MlirType::Oml(OmlType::DomainState | OmlType::Fiber | OmlType::CPtr)
        | MlirType::Builtin(BuiltinScalarType::LlvmPtr) => "!llvm.ptr",
        MlirType::Builtin(BuiltinScalarType::I1) => "i1",
        MlirType::Builtin(BuiltinScalarType::I8) => "i8",
        MlirType::Builtin(BuiltinScalarType::I32) => "i32",
        MlirType::Builtin(BuiltinScalarType::F64) => "f64",
        MlirType::Oml(OmlType::Value | OmlType::Header)
        | MlirType::Builtin(BuiltinScalarType::I64)
        | MlirType::Hloml(_) => "i64",
    }
}

/// Maps an `oml` or builtin [`MlirType`] to its MLIR `llvm` dialect type string under `gc_mode`
/// (`!llvm.ptr<1>` for `!oml.value` and `!oml.fiber` under [`GcRootLoweringMode::StatepointStackmaps`]).
///
/// # Arguments
/// * `ty` - Input [`MlirType`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
///
/// # Returns
/// Canonical MLIR `llvm` dialect type string.
#[must_use]
pub const fn lower_oml_type_to_llvm_str_with_mode(
    ty: MlirType,
    gc_mode: GcRootLoweringMode,
) -> &'static str {
    match (gc_mode, ty) {
        (
            GcRootLoweringMode::StatepointStackmaps,
            MlirType::Oml(OmlType::Value | OmlType::Fiber) | MlirType::Hloml(_),
        ) => "!llvm.ptr<1>",
        (
            GcRootLoweringMode::StatepointStackmaps,
            MlirType::Oml(OmlType::DomainState | OmlType::CPtr | OmlType::Header)
            | MlirType::Builtin(_),
        )
        | (
            GcRootLoweringMode::ShadowStackFallback | GcRootLoweringMode::WasmLinearShadowStack,
            _,
        ) => lower_oml_type_to_llvm_str(ty),
    }
}

/// Sanitizes an arbitrary unit/artifact name into a valid LLVM identifier suffix for `@olang_frametable_<unit>`.
///
/// # Arguments
/// * `raw` - Raw unit or filename string.
///
/// # Returns
/// Non-empty ASCII alphanumeric/`_` identifier suffix.
#[must_use]
pub fn sanitize_frametable_unit(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        String::from("unit")
    } else {
        trimmed.to_owned()
    }
}

/// Checks whether `sym` is a cross-module `.ocmx` direct uncurried entrypoint (`<UpperUnit>__<fn>`).
///
/// Excludes module startup and signature entrypoints (`<Unit>__entry`, `<Unit>__init`,
/// `<Unit>__interface`) which are invoked by the C/runtime startup harness via `ccc`.
///
/// # Arguments
/// * `sym` - Candidate function symbol name without leading `'@'`.
///
/// # Returns
/// `true` iff `sym` uses [`LlvmCallingConv::TailCc`] as an `.ocmx` direct entrypoint.
#[must_use]
pub fn is_ocmx_direct_tailcc_symbol(sym: &str) -> bool {
    let Some((unit_prefix, fn_suffix)) = sym.rsplit_once("__") else {
        return false;
    };
    let starts_upper = unit_prefix
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_uppercase);
    starts_upper && !fn_suffix.is_empty() && !matches!(fn_suffix, "entry" | "init" | "interface")
}

/// Whether an `oml` function symbol has an inline basic-block definition in the current module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OmlFnBodyPresence {
    /// External declaration (`blocks.is_empty()`).
    ExternalDeclaration,
    /// Defined function with at least one basic block in the current module.
    DefinedWithBody,
}

impl OmlFnBodyPresence {
    /// Classifies an `oml` function from whether its basic-block list is non-empty.
    ///
    /// # Arguments
    /// * `has_blocks` - `true` when `!f.blocks.is_empty()`.
    ///
    /// # Returns
    /// [`Self::DefinedWithBody`] if `has_blocks`, otherwise [`Self::ExternalDeclaration`].
    #[must_use]
    pub const fn from_bool(has_blocks: bool) -> Self {
        if has_blocks {
            Self::DefinedWithBody
        } else {
            Self::ExternalDeclaration
        }
    }
}

/// Selects the [`LlvmCallingConv`] for an `oml` function definition or declaration.
///
/// Intra-module defined [`SymbolVisibility::Private`] functions and exported `.ocmx`
/// `<UpperUnit>__<fn>` direct entrypoints use [`LlvmCallingConv::TailCc`]; runtime, FFI, and
/// startup entrypoints use [`LlvmCallingConv::Ccc`].
///
/// # Arguments
/// * `sym` - Function symbol name without leading `'@'`.
/// * `visibility` - [`SymbolVisibility`] of the function.
/// * `body_presence` - [`OmlFnBodyPresence`] indicating whether the function has a body in this module.
///
/// # Returns
/// Assigned [`LlvmCallingConv`].
#[must_use]
pub fn classify_oml_fn_calling_conv(
    sym: &str,
    visibility: SymbolVisibility,
    body_presence: OmlFnBodyPresence,
) -> LlvmCallingConv {
    if sym.starts_with("__olang_wtry_") {
        return LlvmCallingConv::Ccc;
    }
    if (body_presence == OmlFnBodyPresence::DefinedWithBody
        && visibility == SymbolVisibility::Private)
        || is_ocmx_direct_tailcc_symbol(sym)
    {
        LlvmCallingConv::TailCc
    } else {
        LlvmCallingConv::Ccc
    }
}

/// Resolves the [`LlvmCallingConv`] of `callee` against intra-module `fn_cconvs`.
///
/// # Arguments
/// * `callee` - Callee symbol name without leading `'@'`.
/// * `fn_cconvs` - Precomputed calling conventions for symbols in the current module.
///
/// # Returns
/// Matching [`LlvmCallingConv`].
fn resolve_callee_cconv(
    callee: &str,
    fn_cconvs: &BTreeMap<String, LlvmCallingConv>,
) -> LlvmCallingConv {
    fn_cconvs.get(callee).copied().unwrap_or_else(|| {
        if is_ocmx_direct_tailcc_symbol(callee) {
            LlvmCallingConv::TailCc
        } else {
            LlvmCallingConv::Ccc
        }
    })
}

/// Formats the MLIR `llvm.func` calling-convention prefix (`"tailcc "`, etc., or `""` for `Ccc`).
///
/// # Arguments
/// * `cconv` - [`LlvmCallingConv`] to format.
///
/// # Returns
/// Trailing-space prefix token for `llvm.func` headers.
#[must_use]
pub const fn format_func_cconv_prefix(cconv: LlvmCallingConv) -> &'static str {
    match cconv {
        LlvmCallingConv::Ccc => "",
        LlvmCallingConv::TailCc => "tailcc ",
        LlvmCallingConv::FastCc => "fastcc ",
        LlvmCallingConv::Win64Cc => "win64cc ",
    }
}

/// Formats the MLIR `llvm.call` calling-convention prefix (`" tailcc"`, etc., or `""` for `Ccc`).
///
/// # Arguments
/// * `cconv` - [`LlvmCallingConv`] to format.
///
/// # Returns
/// Leading-space prefix token placed between `llvm.call` and `tail` / `musttail` / `@callee`.
#[must_use]
pub const fn format_call_cconv_prefix(cconv: LlvmCallingConv) -> &'static str {
    match cconv {
        LlvmCallingConv::Ccc => "",
        LlvmCallingConv::TailCc => " tailcc",
        LlvmCallingConv::FastCc => " fastcc",
        LlvmCallingConv::Win64Cc => " win64cc",
    }
}

/// Whether an external C/runtime declaration can trigger a GC collection or fiber switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GcLeafAttr {
    /// Call may trigger minor/major GC or fiber context switch (requires `gc.statepoint`).
    MayCollect,
    /// Leaf runtime helper guaranteed never to allocate, collect, or relocate pointers (`"gc-leaf-function"`).
    LeafNoGc,
}

/// Signature of an external runtime, `.ocmx`, or C/Wasm helper declared via `llvm.func @name(...)`.
struct ExternFnSig {
    /// Parameter LLVM type strings.
    params: Vec<&'static str>,
    /// Optional return LLVM type string (`None` for `void`).
    ret: Option<&'static str>,
    /// GC safepoint classification for LLVM `"statepoint-example"`.
    leaf: GcLeafAttr,
    /// Calling convention of the external symbol.
    cconv: LlvmCallingConv,
    /// Optional `(wasm_import_module, wasm_import_name)` passthrough pair for `[@@wasm_import]`.
    wasm_import: Option<(String, String)>,
}

/// Bit 62 of `closinfo` (`Field(clos, 1)`) certifying the uniform `(ds, clos_ptr, arg_0..arg_{N-1})` closure ABI.
const UNIFORM_CLOS_ABI_TAG_I64: i64 = 1_i64 << 62;

/// Mask over `closinfo` selecting [`UNIFORM_CLOS_ABI_TAG_I64`], exact 32-bit `arity` (`bits 1..=32`),
/// and immediate tag bit `0`, while ignoring `Infix_tag` `env_start` (`bits 33..=61`).
const UNIFORM_CLOS_ARITY_MASK_I64: i64 = UNIFORM_CLOS_ABI_TAG_I64 | (0xFFFF_FFFF_i64 << 1) | 1;

/// Pinned intra-basic-block SSA nursery cursor `(young_ptr, young_limit)` avoiding redundant `ds[0..1]`
/// loads and stores across consecutive inline bump-allocation clusters.
#[derive(Clone, Debug)]
struct NurseryCursorCache {
    /// Textual SSA name of the `%domain` (`!llvm.ptr`) supplying this nursery cursor.
    ds_name: String,
    /// Current bump cursor `young_ptr` (`i64`) SSA name.
    young_ptr: String,
    /// Current `young_limit` (`i64`) SSA name.
    young_limit: String,
}

/// Generated `@__olang_cshim_<target>` / `@__olang_ushim_<target>` closure or function-pointer shim descriptor.
struct ClosureShimSpec {
    /// Generated `@__olang_cshim_<target>` symbol name.
    shim_sym: String,
    /// Target function symbol name.
    target_sym: String,
    /// Lowered parameter LLVM types of `target_sym`.
    params: Vec<&'static str>,
    /// Optional lowered return LLVM type of `target_sym`.
    ret: Option<&'static str>,
    /// Interprocedural [`GcLeafStatus`] of `target_sym`.
    leaf_status: GcLeafStatus,
    /// Optional uniform closure layout `(arity, num_caps, rel_env_start)` loading `num_caps` fields from `clos_ptr`.
    uniform_layout: Option<(usize, usize, i64)>,
    /// Calling convention of `target_sym`.
    target_cconv: LlvmCallingConv,
}

/// Module-wide accumulator for external `llvm.mlir.global`, `llvm.func`, and frametable entries.
struct ModuleEmitCtx {
    /// Functions defined or pre-declared in the input `MlirModuleSpec` (`sym -> (param_tys, ret_ty)`).
    module_fns: BTreeMap<String, (Vec<&'static str>, Option<&'static str>)>,
    /// Assigned [`LlvmCallingConv`] for each symbol in `module_fns`.
    fn_cconvs: BTreeMap<String, LlvmCallingConv>,
    /// Referenced external runtime/FFI/`.ocmx` functions (`sym -> ExternFnSig`).
    extern_fns: BTreeMap<String, ExternFnSig>,
    /// First-use insertion order of `extern_fns` keys.
    extern_fn_order: Vec<String>,
    /// Referenced external constant block globals (`@sym` not in `module_fns`).
    extern_globals: BTreeSet<String>,
    /// Internal static OCaml `String_tag` (`252`) constant blocks (`sym -> utf8_text`).
    string_globals: BTreeMap<String, String>,
    /// Internal static read-only per-class method dispatch tables (`vtable_sym -> [(static_clos_sym, tag_hash)]`).
    vtable_globals: BTreeMap<String, Vec<(String, i64)>>,
    /// Module-private 2-word `{ i64 last_vtable, i64 cached_closure }` inline method cache globals.
    method_cache_globals: Vec<String>,
    /// Module-private static 0-capture `Closure_tag` globals `(global_sym, code_sym, arity)`.
    static_closures: Vec<(String, String, i64)>,
    /// Deduplicated `ccc`-to-`tailcc` closure entry shims keyed by `target_sym`.
    closure_shims: BTreeMap<String, ClosureShimSpec>,
    /// Collected GC frametable descriptor entries across all functions in the unit.
    frametable_sites: Vec<FrametableSiteEntry>,
}

impl ModuleEmitCtx {
    /// Registers an external GC-capable runtime helper (`Ccc`) if not already defined in `module_fns`.
    ///
    /// # Arguments
    /// * `sym` - Runtime symbol name.
    /// * `params` - Parameter LLVM dialect type slice.
    /// * `ret` - Optional return LLVM dialect type.
    fn require_rt_fn(&mut self, sym: &str, params: &[&'static str], ret: Option<&'static str>) {
        self.register_extern_fn(
            sym,
            params,
            ret,
            GcLeafAttr::MayCollect,
            LlvmCallingConv::Ccc,
        );
    }

    /// Registers a non-allocating leaf runtime/FFI helper (`Ccc`, `"gc-leaf-function"` under statepoints).
    ///
    /// # Arguments
    /// * `sym` - External symbol name.
    /// * `params` - Parameter LLVM dialect type slice.
    /// * `ret` - Optional return LLVM dialect type.
    fn require_leaf_rt_fn(
        &mut self,
        sym: &str,
        params: &[&'static str],
        ret: Option<&'static str>,
    ) {
        self.register_extern_fn(sym, params, ret, GcLeafAttr::LeafNoGc, LlvmCallingConv::Ccc);
    }

    /// Inserts `sym` into `extern_fns` with explicit `cconv` when absent from `module_fns`.
    ///
    /// # Arguments
    /// * `sym` - External symbol name.
    /// * `params` - Parameter LLVM dialect type slice.
    /// * `ret` - Optional return LLVM dialect type.
    /// * `leaf` - [`GcLeafAttr`] classification.
    /// * `cconv` - [`LlvmCallingConv`] of `sym`.
    fn register_extern_fn(
        &mut self,
        sym: &str,
        params: &[&'static str],
        ret: Option<&'static str>,
        leaf: GcLeafAttr,
        cconv: LlvmCallingConv,
    ) {
        self.register_extern_fn_full(sym, params, ret, leaf, cconv, None);
    }

    /// Inserts `sym` into `extern_fns` with optional `(wasm_import_module, wasm_import_name)` passthrough.
    ///
    /// # Arguments
    /// * `sym` - External symbol name.
    /// * `params` - Parameter LLVM dialect type slice.
    /// * `ret` - Optional return LLVM dialect type.
    /// * `leaf` - [`GcLeafAttr`] classification.
    /// * `cconv` - [`LlvmCallingConv`] of `sym`.
    /// * `wasm_import` - Optional `(module, name)` pair from `[@@wasm_import]`.
    fn register_extern_fn_full(
        &mut self,
        sym: &str,
        params: &[&'static str],
        ret: Option<&'static str>,
        leaf: GcLeafAttr,
        cconv: LlvmCallingConv,
        wasm_import: Option<(String, String)>,
    ) {
        if !self.module_fns.contains_key(sym) {
            if !self.extern_fns.contains_key(sym) {
                self.extern_fn_order.push(sym.to_owned());
            }
            self.extern_fns
                .entry(sym.to_owned())
                .and_modify(|existing| {
                    if leaf == GcLeafAttr::MayCollect {
                        existing.leaf = GcLeafAttr::MayCollect;
                    }
                    if existing.wasm_import.is_none() {
                        existing.wasm_import.clone_from(&wasm_import);
                    }
                })
                .or_insert_with(|| ExternFnSig {
                    params: params.to_vec(),
                    ret,
                    leaf,
                    cconv,
                    wasm_import,
                });
        }
    }

    /// Synthesizes or reuses an `internal` `ccc` entry shim `@__olang_cshim_<sym>` forwarding 1-to-1 to
    /// an intra-module `tailcc` function `sym` for raw function-pointer addresses (`const_block_global`).
    ///
    /// # Arguments
    /// * `sym` - Intra-module `tailcc` function symbol in `self.module_fns`.
    /// * `gc_leaf_fns` - Intra-module `GcLeaf` function set.
    ///
    /// # Returns
    /// Synthesized `@__olang_cshim_<sym>` (or `@__olang_fpshim_<sym>`) symbol name.
    fn ensure_ccc_shim_for_module_fn(
        &mut self,
        sym: &str,
        gc_leaf_fns: &BTreeSet<String>,
    ) -> String {
        let key = format!("fp:{sym}");
        if let Some(existing) = self.closure_shims.get(&key) {
            return existing.shim_sym.clone();
        }
        let default_sym = format!("__olang_cshim_{sym}");
        let name_taken = self
            .closure_shims
            .values()
            .any(|s| s.shim_sym == default_sym);
        let shim_sym = if name_taken {
            format!("__olang_fpshim_{sym}")
        } else {
            default_sym
        };
        let (params, ret) = self.module_fns.get(sym).cloned().unwrap_or_default();
        let leaf_status = if gc_leaf_fns.contains(sym) {
            GcLeafStatus::GcLeaf
        } else {
            GcLeafStatus::MayTriggerGc
        };
        let target_cconv = resolve_callee_cconv(sym, &self.fn_cconvs);
        self.closure_shims.insert(
            key,
            ClosureShimSpec {
                shim_sym: shim_sym.clone(),
                target_sym: sym.to_owned(),
                params,
                ret,
                leaf_status,
                uniform_layout: None,
                target_cconv,
            },
        );
        shim_sym
    }

    /// Synthesizes or reuses an `internal` `ccc` uniform closure `code_ptr` shim
    /// `(%ds: !llvm.ptr, %clos: val_ty, %arg_0: val_ty, ..., %arg_{arity-1}: val_ty) -> val_ty`
    /// loading `num_caps` environment fields from `%clos[rel_env_start..]` inside the callee.
    ///
    /// # Arguments
    /// * `sym` - Target intra-module or external `.ocmx` function symbol.
    /// * `layout` - `(arity, num_caps, rel_env_start)` closure layout descriptor.
    /// * `val_ty` - Active boxed value LLVM type (`"!llvm.ptr<1>"` or `"i64"`).
    /// * `gc_leaf_fns` - Intra-module `GcLeaf` function set.
    ///
    /// # Returns
    /// `Some(shim_sym)` when `sym` is a valid OCaml closure target matching `layout`, else `None`.
    fn try_ensure_uniform_closure_shim(
        &mut self,
        sym: &str,
        layout: (i64, usize, i64),
        val_ty: &'static str,
        gc_leaf_fns: &BTreeSet<String>,
    ) -> Option<String> {
        let (arity, num_caps, rel_env_start) = layout;
        let arity_usz = usize::try_from(arity.max(1)).unwrap_or(1);
        let total_params = 1_usize.saturating_add(num_caps).saturating_add(arity_usz);
        let key = format!("u:{sym}:{arity_usz}:{num_caps}:{rel_env_start}");
        if let Some(existing) = self.closure_shims.get(&key) {
            return Some(existing.shim_sym.clone());
        }
        let (params, ret, leaf_status, target_cconv) =
            if let Some((m_params, m_ret)) = self.module_fns.get(sym).cloned() {
                if m_params.len() != total_params
                    || m_params.first() != Some(&"!llvm.ptr")
                    || m_ret.is_none()
                {
                    return None;
                }
                let leaf = if gc_leaf_fns.contains(sym) {
                    GcLeafStatus::GcLeaf
                } else {
                    GcLeafStatus::MayTriggerGc
                };
                let cc = resolve_callee_cconv(sym, &self.fn_cconvs);
                (m_params, m_ret, leaf, cc)
            } else if is_ocmx_direct_tailcc_symbol(sym) {
                let mut ext_params = Vec::with_capacity(total_params);
                ext_params.push("!llvm.ptr");
                ext_params.resize(total_params, val_ty);
                self.register_extern_fn(
                    sym,
                    &ext_params,
                    Some(val_ty),
                    GcLeafAttr::MayCollect,
                    LlvmCallingConv::TailCc,
                );
                (
                    ext_params,
                    Some(val_ty),
                    GcLeafStatus::MayTriggerGc,
                    LlvmCallingConv::TailCc,
                )
            } else {
                return None;
            };

        let default_sym = format!("__olang_cshim_{sym}");
        let name_taken = self
            .closure_shims
            .values()
            .any(|s| s.shim_sym == default_sym);
        let shim_sym = if name_taken {
            format!("__olang_ushim_{sym}_a{arity_usz}_c{num_caps}_e{rel_env_start}")
        } else {
            default_sym
        };
        self.closure_shims.insert(
            key,
            ClosureShimSpec {
                shim_sym: shim_sym.clone(),
                target_sym: sym.to_owned(),
                params,
                ret,
                leaf_status,
                uniform_layout: Some((arity_usz, num_caps, rel_env_start)),
                target_cconv,
            },
        );
        Some(shim_sym)
    }
    /// Allocates a fresh module-private 2-word inline method cache global symbol.
    ///
    /// # Returns
    /// Fresh `@__olang_method_cache_<idx>` symbol identifier.
    fn alloc_method_cache_global(&mut self) -> String {
        let idx = self.method_cache_globals.len();
        let sym = format!("__olang_method_cache_{idx}");
        self.method_cache_globals.push(sym.clone());
        sym
    }

    /// Allocates or reuses a module-private static 0-capture `Closure_tag` constant global symbol.
    ///
    /// # Arguments
    /// * `code_sym` - Target compiled code function symbol.
    /// * `arity` - Closure parameter arity (including optional uniform ABI tag bit).
    ///
    /// # Returns
    /// `@__olang_static_clos_<idx>` symbol identifier.
    fn alloc_static_closure_global(&mut self, code_sym: String, arity: i64) -> String {
        if let Some((existing, _, _)) = self
            .static_closures
            .iter()
            .find(|(_, c, a)| c == &code_sym && *a == arity)
        {
            return existing.clone();
        }
        let idx = self.static_closures.len();
        let sym = format!("__olang_static_clos_{idx}");
        self.static_closures.push((sym.clone(), code_sym, arity));
        sym
    }
}

/// Per-function textual `llvm` dialect emitter state.
struct FnEmitState {
    /// Enclosing function symbol name (for self-tail-call loop detection).
    fn_sym: String,
    /// Calling convention of the enclosing function (`Ccc` vs `TailCc`).
    fn_cconv: LlvmCallingConv,
    /// Active GC root lowering strategy.
    gc_mode: GcRootLoweringMode,
    /// 0-based function index in the compilation unit.
    fn_index: u32,
    /// Lowered LLVM return type of the enclosing function (`None` for void).
    fn_ret_ty: Option<&'static str>,
    /// Lowered LLVM parameter types of the enclosing function.
    fn_param_tys: Vec<&'static str>,
    /// Whether `%arg0` of the enclosing function is `!oml.domain_state`.
    has_domain_arg0: DomainArgPresence,
    /// Monotonic counter for minting fresh `%vN` SSA names.
    next_tmp: u32,
    /// Monotonic counter for minting fresh `^spN` inline fast/slow blocks.
    next_aux_blk: u32,
    /// Monotonic safepoint site counter within this function.
    next_site_idx: u32,
    /// Mapping from `oml` `SsaVal.id` to its original dominating textual `%name` definition.
    ssa_names: BTreeMap<u32, String>,
    /// Intra-block reloaded `%name` overrides populated after a GC safepoint in the active block.
    block_reloaded_names: BTreeMap<u32, String>,
    /// Actual lowered MLIR `llvm` dialect type of each defined `SsaVal.id` (`"i64"` vs `"!llvm.ptr<1>"`, etc.).
    ssa_actual_tys: BTreeMap<u32, &'static str>,
    /// Known static `(sym_name)` origin of `!oml.c_ptr` values (`ssa_id -> sym_name`).
    known_c_syms: BTreeMap<u32, String>,
    /// Unwrapped original target function symbol (`ssa_id -> orig_sym`) before any shim wrapping.
    orig_fn_syms: BTreeMap<u32, String>,
    /// `!oml.c_ptr` SSA IDs consumed exclusively as `operands[2]` of `oml.alloc_closure`.
    closure_only_c_ptrs: BTreeSet<u32>,
    /// Active intra-block nursery bump-allocation cursor `(young_ptr, young_limit)`.
    nursery_cache: Option<NurseryCursorCache>,
    /// Optional `(ds_ssa_id, alloca_slot_ptr)` refreshing `%ds` from TLS after fiber switches.
    domain_reload_slot: Option<(u32, String)>,
    /// Cached reloaded `%ds` `!llvm.ptr` within the active basic block when `domain_reload_slot` is set.
    active_block_ds: Option<String>,
    /// Known static `i64` constants (`ssa_id -> i64`).
    const_i64: BTreeMap<u32, i64>,
    /// Known static `(wosize, tag)` headers (`hdr_ssa_id -> (wosize, tag)`).
    static_headers: BTreeMap<u32, (i64, i64)>,
    /// Hoisted entry-block stack `alloca` pointers (`stack_blk_id -> (base_ptr, payload_ptr)`).
    stack_block_ptrs: BTreeMap<u32, (String, String)>,
    /// Distinct local `alloc_double_array` alias-scope index map (`ssa_id -> scope_idx`).
    alloc_alias_scopes: BTreeMap<u32, usize>,
    /// Total number of distinct local `alloc_double_array` alias scopes in this function.
    total_alias_scopes: usize,
    /// Intra-module functions proven `GcLeaf`.
    gc_leaf_fns: BTreeSet<String>,
    /// Precomputed `%gc_frame` element pointer `%tN` per rooted `oml` SSA ID (`ssa_id -> slot_ptr`).
    root_slot_ptrs: BTreeMap<u32, String>,
    /// Optional `(lr_field_ptr, prev_lr_val)` restoring `CamlDomainState::local_roots` on exit.
    local_roots_restore: Option<(String, String)>,
    /// Deferred `WasmLinearShadowStack` `CamlRootsBlock` header link sunk past a safepoint-free exit path.
    deferred_wasm_link: Option<DeferredWasmRootsLink>,
    /// Dominating work-subgraph `(work_sub_blocks, lr_field_ptr, prev_lr_val)` gating sunk Wasm `local_roots` restore.
    wasm_sunk_restore: Option<(BTreeSet<usize>, String, String)>,
    /// Optional `%ds` `!llvm.ptr` already fetched via `@caml_domain_state_ptr` during frame setup.
    cached_domain_state_ptr: Option<String>,
    /// Optional hoisted entry-block `!llvm.ptr` scratch buffer for `apply_n` and `c_call_gc`.
    scratch_arg_buf: Option<String>,
    /// Optional parameter types of `^tail_loop_header` (excluding leading `%arg0` domain pointer).
    tail_loop_param_tys: Option<Vec<&'static str>>,
    /// Set when a self-recursive `musttail` call has already emitted `llvm.br ^tail_loop_header(...)`.
    emitted_self_tail_br: bool,
    /// Whether `clear_all_active_roots` has already emitted exit cleanup in the current block.
    roots_popped_in_block: bool,
    /// Rooted `oml` SSA IDs whose `%gc_frame` slot may currently hold a non-zero pointer.
    active_root_ids: BTreeSet<u32>,
    /// Rooted `oml` SSA IDs needing lazy reload from `%gc_frame` after a safepoint or block entry.
    dirty_roots: BTreeSet<u32>,
    /// Active `push_exn_trap` depth (`> 0` disables tail-call marking while trap frame is live).
    active_trap_depth: u32,
    /// Per-block entry inline trap depths from [`crate::inline_try::InlineTrapCfgInfo`].
    entry_trap_depths: BTreeMap<usize, u32>,
    /// Whether this function uses `%gc_frame` + `ds->local_roots` under `StatepointStackmaps` for inline `setjmp` safety.
    uses_local_roots_shadow: bool,
    /// Hoisted entry-block `[env_words x i64]` `llvm.alloca` buffers for outlined `WebAssembly` `try` calls (`call_id -> ptr`).
    wasm_try_env_ptrs: BTreeMap<i64, String>,
    /// Active `^bb0` branch target redirected to `^wasm_roots_prehdr` when `work_block_idx` is a loop header.
    wasm_preheader_target: Option<usize>,
    /// Accumulated emitted lines for the current function body.
    lines: Vec<String>,
}

impl FnEmitState {
    /// Returns the lowered MLIR `llvm` dialect type for boxed `!oml.value` slots (`"!llvm.ptr<1>"` or `"i64"`).
    ///
    /// # Returns
    /// `"!llvm.ptr<1>"` under [`GcRootLoweringMode::StatepointStackmaps`], or `"i64"` under `ShadowStackFallback`.
    const fn val_ty(&self) -> &'static str {
        match self.gc_mode {
            GcRootLoweringMode::StatepointStackmaps => "!llvm.ptr<1>",
            GcRootLoweringMode::ShadowStackFallback | GcRootLoweringMode::WasmLinearShadowStack => {
                "i64"
            }
        }
    }

    /// Returns `" volatile"` when `%gc_frame` shadow-stack spilling is active, or `""` otherwise.
    ///
    /// # Returns
    /// Memory load/store volatility modifier slice.
    const fn volatile_kw(&self) -> &'static str {
        if self.uses_local_roots_shadow {
            return " volatile";
        }
        match self.gc_mode {
            GcRootLoweringMode::ShadowStackFallback => " volatile",
            GcRootLoweringMode::StatepointStackmaps | GcRootLoweringMode::WasmLinearShadowStack => {
                ""
            }
        }
    }

    /// Formats `{alignment = 8 : i64}` (plus LLVM `alias_scopes` / `noalias_scopes` when `>= 2`
    /// distinct local `alloc_double_array` buffers exist in this function) for `f64` loads/stores.
    ///
    /// # Arguments
    /// * `arr_id` - Base float array SSA ID.
    ///
    /// # Returns
    /// MLIR `llvm` attribute dictionary text.
    fn format_float_mem_attrs(&self, arr_id: u32) -> String {
        if self.total_alias_scopes >= 2
            && let Some(&my_scope) = self.alloc_alias_scopes.get(&arr_id)
        {
            let dom = format!(
                "#llvm.alias_scope_domain<id = \"olang_dom_{}\">",
                self.fn_index
            );
            let mine = format!("#llvm.alias_scope<id = \"olang_s{my_scope}\", domain = {dom}>");
            let mut others = Vec::with_capacity(self.total_alias_scopes.saturating_sub(1));
            for idx in 0..self.total_alias_scopes {
                if idx != my_scope {
                    others.push(format!(
                        "#llvm.alias_scope<id = \"olang_s{idx}\", domain = {dom}>"
                    ));
                }
            }
            format!(
                "{{alias_scopes = [{mine}], alignment = 8 : i64, noalias_scopes = [{}]}}",
                others.join(", ")
            )
        } else {
            String::from("{alignment = 8 : i64}")
        }
    }

    /// Returns the preferred MLIR `llvm` dialect type for `ba` on CFG block headers and casts,
    /// keeping provable `ImmediateInt63` `!oml.value` SSA values unboxed in `"i64"` registers
    /// and stack `alloca` blocks in address space `0` (`"!llvm.ptr"`).
    ///
    /// # Arguments
    /// * `ba` - Inspected [`SsaVal`].
    /// * `plan` - Function [`GcLivenessPlan`].
    ///
    /// # Returns
    /// `"!llvm.ptr"` for stack blocks, `"i64"` for proven immediates, or mode-default lowered type.
    fn preferred_ssa_ty(&self, ba: SsaVal, plan: &GcLivenessPlan) -> &'static str {
        if plan.stack_blocks.contains_key(&ba.id) {
            "!llvm.ptr"
        } else if self.gc_mode == GcRootLoweringMode::StatepointStackmaps
            && matches!(ba.ty, MlirType::Oml(OmlType::Value) | MlirType::Hloml(_))
            && plan.immediates.contains(&ba.id)
        {
            "i64"
        } else {
            lower_oml_type_to_llvm_str_with_mode(ba.ty, self.gc_mode)
        }
    }

    /// Returns the recorded actual MLIR `llvm` dialect type of `val`.
    ///
    /// # Arguments
    /// * `val` - Source [`SsaVal`].
    ///
    /// # Returns
    /// Recorded type string or mode-default lowered type.
    fn actual_ty(&self, val: SsaVal) -> &'static str {
        let fallback = lower_oml_type_to_llvm_str_with_mode(val.ty, self.gc_mode);
        self.ssa_actual_tys
            .get(&val.id)
            .copied()
            .unwrap_or(fallback)
    }

    /// Coerces an emitted SSA value `name` from `from_ty` to `to_ty` without emitting `addrspacecast`
    /// (which LLVM 23's `RewriteStatepointsForGC` forbids between `addrspace(0)` and `addrspace(1)`).
    ///
    /// # Arguments
    /// * `name` - Source textual `%name`.
    /// * `from_ty` - Current MLIR `llvm` dialect type of `name`.
    /// * `to_ty` - Target MLIR `llvm` dialect type.
    ///
    /// # Returns
    /// Coerced textual `%name` of type `to_ty`.
    fn coerce_ssa(&mut self, name: String, from_ty: &'static str, to_ty: &'static str) -> String {
        coerce_llvm_dialect_val(&mut self.lines, &mut self.next_tmp, name, from_ty, to_ty)
    }

    /// Resolves `val` and coerces it to `target_ty`.
    ///
    /// # Arguments
    /// * `val` - Source [`SsaVal`].
    /// * `target_ty` - Desired MLIR `llvm` dialect type.
    ///
    /// # Returns
    /// Textual `%name` of type `target_ty`.
    fn use_as_ty(&mut self, val: SsaVal, target_ty: &'static str) -> String {
        let raw = self.use_val(val);
        let actual = self.actual_ty(val);
        self.coerce_ssa(raw, actual, target_ty)
    }

    /// Resolves `val` as `"i64"` (emitting `ptrtoint` or `zext` only if needed).
    ///
    /// # Arguments
    /// * `val` - Source [`SsaVal`].
    ///
    /// # Returns
    /// Textual `%name` of type `"i64"`.
    fn use_as_i64(&mut self, val: SsaVal) -> String {
        self.use_as_ty(val, "i64")
    }

    /// Resolves `val` as `self.val_ty()` (`"!llvm.ptr<1>"` or `"i64"`).
    ///
    /// # Arguments
    /// * `val` - Source [`SsaVal`].
    ///
    /// # Returns
    /// Textual `%name` of type `self.val_ty()`.
    fn use_as_val_ty(&mut self, val: SsaVal) -> String {
        let vt = self.val_ty();
        self.use_as_ty(val, vt)
    }

    /// Records `actual_ty` for `ssa_id` and binds/spills `name` according to `plan`.
    ///
    /// # Arguments
    /// * `ssa_id` - Defined `oml` SSA ID.
    /// * `name` - Textual `%name`.
    /// * `actual_ty` - Actual MLIR `llvm` dialect type of `name`.
    /// * `plan` - Function [`GcLivenessPlan`].
    fn define_typed(
        &mut self,
        ssa_id: u32,
        name: String,
        actual_ty: &'static str,
        plan: &GcLivenessPlan,
    ) {
        self.ssa_actual_tys.insert(ssa_id, actual_ty);
        self.define_and_spill_if_rooted(ssa_id, name, plan);
    }
    /// Mints a fresh unique `%tN` SSA identifier.
    ///
    /// # Returns
    /// Fresh `%tN` string.
    fn fresh_val(&mut self) -> String {
        let id = self.next_tmp;
        self.next_tmp = self.next_tmp.saturating_add(1);
        format!("%t{id}")
    }

    /// Mints a fresh unique `^auxN` basic-block label.
    ///
    /// # Returns
    /// Fresh `^auxN` string.
    fn fresh_block(&mut self) -> String {
        let id = self.next_aux_blk;
        self.next_aux_blk = self.next_aux_blk.saturating_add(1);
        format!("^aux{id}")
    }

    /// Resolves `val` to its current `%name` in the active block, lazily reloading from `%gc_frame` when dirty.
    ///
    /// # Arguments
    /// * `val` - Source [`SsaVal`].
    ///
    /// # Returns
    /// Textual `%name` string.
    fn use_val(&mut self, val: SsaVal) -> String {
        if let Some((ds_id, ref slot_ptr)) = self.domain_reload_slot
            && val.id == ds_id
        {
            if let Some(ref cur) = self.active_block_ds {
                return cur.clone();
            }
            let sp = slot_ptr.clone();
            let reloaded = self.fresh_val();
            self.lines.push(format!(
                "    {reloaded} = llvm.load {sp} : !llvm.ptr -> !llvm.ptr"
            ));
            self.active_block_ds = Some(reloaded.clone());
            return reloaded;
        }
        if self.dirty_roots.remove(&val.id) {
            let sp = self
                .root_slot_ptrs
                .get(&val.id)
                .cloned()
                .unwrap_or_default();
            let vkw = self.volatile_kw();
            let reloaded_i64 = self.fresh_val();
            self.lines.push(format!(
                "    {reloaded_i64} = llvm.load{vkw} {sp} : !llvm.ptr -> i64"
            ));
            let actual = self.actual_ty(val);
            let reloaded = self.coerce_ssa(reloaded_i64, "i64", actual);
            self.block_reloaded_names.insert(val.id, reloaded.clone());
            return reloaded;
        }
        self.block_reloaded_names
            .get(&val.id)
            .or_else(|| self.ssa_names.get(&val.id))
            .cloned()
            .unwrap_or_default()
    }

    /// Binds `ssa_id` to `name`, and if `ssa_id` has an assigned `%gc_frame` root slot, spills `name` immediately.
    ///
    /// # Arguments
    /// * `ssa_id` - Defined `oml` SSA ID.
    /// * `name` - Textual `%name` of the definition.
    /// * `plan` - Function [`GcLivenessPlan`].
    fn define_and_spill_if_rooted(&mut self, ssa_id: u32, name: String, plan: &GcLivenessPlan) {
        let _ = plan;
        if let Some(sp) = self.root_slot_ptrs.get(&ssa_id).cloned() {
            let actual = self.ssa_actual_tys.get(&ssa_id).copied().unwrap_or("i64");
            let spill_i64 = self.coerce_ssa(name.clone(), actual, "i64");
            let vkw = self.volatile_kw();
            self.lines.push(format!(
                "    llvm.store{vkw} {spill_i64}, {sp} : i64, !llvm.ptr"
            ));
            self.active_root_ids.insert(ssa_id);
        }
        self.dirty_roots.remove(&ssa_id);
        self.block_reloaded_names.remove(&ssa_id);
        self.ssa_names.insert(ssa_id, name);
    }

    /// Unlinks `CamlDomainState::local_roots` and zeroes active `%gc_frame` slots prior to return or tail call.
    fn clear_all_active_roots(&mut self) {
        if self.roots_popped_in_block {
            return;
        }
        self.roots_popped_in_block = true;
        if self.gc_mode == GcRootLoweringMode::WasmLinearShadowStack {
            if let Some((lr_slot, prev_lr)) = &self.local_roots_restore {
                self.lines.push(format!(
                    "    llvm.store {prev_lr}, {lr_slot} : i64, !llvm.ptr"
                ));
            }
            self.active_root_ids.clear();
            return;
        }
        if let Some((lr_slot, prev_lr)) = &self.local_roots_restore {
            self.lines.push(format!(
                "    llvm.store {prev_lr}, {lr_slot} : !llvm.ptr, !llvm.ptr"
            ));
        }
        if self.active_root_ids.is_empty() {
            return;
        }
        let ids: Vec<u32> = self.active_root_ids.iter().copied().collect();
        self.active_root_ids.clear();
        let z = self.fresh_val();
        self.lines
            .push(format!("    {z} = llvm.mlir.constant(0 : i64) : i64"));
        for id in ids {
            let sp = self.root_slot_ptrs.get(&id).cloned().unwrap_or_default();
            self.lines.push(format!(
                "    llvm.store volatile {z}, {sp} : i64, !llvm.ptr"
            ));
        }
    }

    /// Records a frametable entry for `(b_idx, op_idx)` prior to an unconditional GC/safepoint call
    /// and zeroes any `%gc_frame` slots whose SSA values are no longer live across `site_key`.
    ///
    /// # Arguments
    /// * `mctx` - Module [`ModuleEmitCtx`].
    /// * `plan` - Function [`GcLivenessPlan`].
    /// * `site_key` - `(block_idx, op_idx)` key.
    fn pre_safepoint(
        &mut self,
        mctx: &mut ModuleEmitCtx,
        plan: &GcLivenessPlan,
        site_key: (usize, usize),
    ) {
        self.pre_safepoint_scoped(mctx, plan, site_key, SafepointBranchScope::Unconditional);
    }

    /// Zeroes dead `%gc_frame` slots inside a conditional cold `@olang_rt_call_gc` branch without
    /// marking them cleared on the non-collecting fast-path continuation.
    ///
    /// # Arguments
    /// * `mctx` - Module [`ModuleEmitCtx`].
    /// * `plan` - Function [`GcLivenessPlan`].
    /// * `site_key` - `(block_idx, op_idx)` key.
    fn pre_safepoint_cold(
        &mut self,
        mctx: &mut ModuleEmitCtx,
        plan: &GcLivenessPlan,
        site_key: (usize, usize),
    ) {
        self.pre_safepoint_scoped(
            mctx,
            plan,
            site_key,
            SafepointBranchScope::ConditionalColdPath,
        );
    }

    /// Implementation of [`Self::pre_safepoint`] and [`Self::pre_safepoint_cold`] parameterized by `scope`.
    ///
    /// # Arguments
    /// * `mctx` - Module [`ModuleEmitCtx`].
    /// * `plan` - Function [`GcLivenessPlan`].
    /// * `site_key` - `(block_idx, op_idx)` key.
    /// * `scope` - [`SafepointBranchScope`] governing `active_root_ids` pruning.
    fn pre_safepoint_scoped(
        &mut self,
        mctx: &mut ModuleEmitCtx,
        plan: &GcLivenessPlan,
        site_key: (usize, usize),
        scope: SafepointBranchScope,
    ) {
        if self.gc_mode == GcRootLoweringMode::StatepointStackmaps && !self.uses_local_roots_shadow
        {
            return;
        }
        let live_here = plan.live_across_op.get(&site_key);
        let dead_ids: Vec<u32> = self
            .active_root_ids
            .iter()
            .copied()
            .filter(|id| !live_here.is_some_and(|set| set.contains(id)))
            .collect();
        if !dead_ids.is_empty() {
            let vkw = self.volatile_kw();
            let z = self.fresh_val();
            self.lines
                .push(format!("    {z} = llvm.mlir.constant(0 : i64) : i64"));
            for dead_id in dead_ids {
                if scope == SafepointBranchScope::Unconditional {
                    self.active_root_ids.remove(&dead_id);
                }
                let sp = self
                    .root_slot_ptrs
                    .get(&dead_id)
                    .cloned()
                    .unwrap_or_default();
                self.lines
                    .push(format!("    llvm.store{vkw} {z}, {sp} : i64, !llvm.ptr"));
            }
        }
        if self.gc_mode != GcRootLoweringMode::ShadowStackFallback {
            return;
        }
        let mut bitmap = ArbitraryRootBitmap::new();
        for ssa_id in live_here.into_iter().flatten() {
            let slot =
                usize::try_from(plan.root_slots.get(ssa_id).copied().unwrap_or(0)).unwrap_or(0);
            bitmap.set_slot(slot);
        }
        let site_index = self.next_site_idx;
        self.next_site_idx = self.next_site_idx.saturating_add(1);
        mctx.frametable_sites.push(FrametableSiteEntry {
            fn_index: self.fn_index,
            site_index,
            num_frame_slots: u32::try_from(plan.root_slots.len()).unwrap_or(0),
            live_root_bitmap: bitmap,
        });
    }

    /// Commits any dirty SSA-cached `young_ptr` back to `ds[0]` and clears [`Self::nursery_cache`].
    fn flush_nursery_cursor(&mut self) {
        if let Some(cache) = self.nursery_cache.take() {
            self.lines.push(format!(
                "    llvm.store {}, {} : i64, !llvm.ptr",
                cache.young_ptr, cache.ds_name
            ));
        }
    }

    /// Refreshes `%ds` from `@caml_domain_state_ptr()` after a fiber/continuation switch operation.
    ///
    /// # Arguments
    /// * `mctx` - Module [`ModuleEmitCtx`].
    fn refresh_domain_state_after_fiber_switch(&mut self, mctx: &mut ModuleEmitCtx) {
        self.nursery_cache = None;
        let Some((_, ref slot_ptr)) = self.domain_reload_slot else {
            return;
        };
        let sp = slot_ptr.clone();
        mctx.require_leaf_rt_fn("caml_domain_state_ptr", &[], Some("!llvm.ptr"));
        let fresh_ds = self.fresh_val();
        self.lines.push(format!(
            "    {fresh_ds} = llvm.call @caml_domain_state_ptr() : () -> !llvm.ptr"
        ));
        self.lines.push(format!(
            "    llvm.store {fresh_ds}, {sp} : !llvm.ptr, !llvm.ptr"
        ));
        self.active_block_ds = Some(fresh_ds);
    }

    /// Resolves a dominating `%domain` `!llvm.ptr` SSA value in the active basic block.
    ///
    /// # Arguments
    /// * `mctx` - Module [`ModuleEmitCtx`].
    ///
    /// # Returns
    /// Active `!llvm.ptr` SSA identifier pointing to `CamlDomainState`.
    fn resolve_active_domain_ptr(&mut self, mctx: &mut ModuleEmitCtx) -> String {
        if let Some((ds_id, _)) = self.domain_reload_slot {
            return self.use_val(SsaVal {
                id: ds_id,
                ty: MlirType::Oml(OmlType::DomainState),
            });
        }
        if self.has_domain_arg0 == DomainArgPresence::Present {
            return String::from("%arg0");
        }
        mctx.require_leaf_rt_fn("caml_domain_state_ptr", &[], Some("!llvm.ptr"));
        let ds_v = self.fresh_val();
        self.lines.push(format!(
            "    {ds_v} = llvm.call @caml_domain_state_ptr() : () -> !llvm.ptr"
        ));
        ds_v
    }

    /// Clears `CamlDomainState::fiber_tail_elig` (`ds[12]`) prior to a non-tail call and returns
    /// the saved `prev_elig` (`i64`) SSA identifier for post-call restoration.
    ///
    /// # Arguments
    /// * `mctx` - Module [`ModuleEmitCtx`].
    ///
    /// # Returns
    /// Saved `prev_elig` (`i64`) SSA identifier.
    fn enter_non_tail_fiber_elig(&mut self, mctx: &mut ModuleEmitCtx) -> String {
        let ds_v = self.resolve_active_domain_ptr(mctx);
        self.enter_non_tail_fiber_elig_with_ds(&ds_v)
    }

    /// Clears `ds_v[12]` (`CamlDomainState::fiber_tail_elig`) prior to a non-tail call and returns
    /// the saved `prev_elig` (`i64`) SSA identifier.
    ///
    /// # Arguments
    /// * `ds_v` - Active `%domain` `!llvm.ptr` SSA identifier.
    ///
    /// # Returns
    /// Saved `prev_elig` (`i64`) SSA identifier.
    fn enter_non_tail_fiber_elig_with_ds(&mut self, ds_v: &str) -> String {
        let (c12, ep, prev, z0) = (
            self.fresh_val(),
            self.fresh_val(),
            self.fresh_val(),
            self.fresh_val(),
        );
        self.lines.push(format!(
            "    {c12} = llvm.mlir.constant({DOMAIN_FIBER_TAIL_ELIG_WORD} : i64) : i64"
        ));
        self.lines.push(format!(
            "    {ep} = llvm.getelementptr inbounds {ds_v}[{c12}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
        ));
        self.lines
            .push(format!("    {prev} = llvm.load {ep} : !llvm.ptr -> i64"));
        self.lines
            .push(format!("    {z0} = llvm.mlir.constant(0 : i64) : i64"));
        self.lines
            .push(format!("    llvm.store {z0}, {ep} : i64, !llvm.ptr"));
        prev
    }

    /// Restores `CamlDomainState::fiber_tail_elig` (`ds[12]`) to `prev_elig` after a non-tail call returns.
    ///
    /// # Arguments
    /// * `mctx` - Module [`ModuleEmitCtx`].
    /// * `prev_elig` - Saved `i64` SSA identifier returned by [`Self::enter_non_tail_fiber_elig`].
    fn exit_non_tail_fiber_elig(&mut self, mctx: &mut ModuleEmitCtx, prev_elig: &str) {
        let ds_v = self.resolve_active_domain_ptr(mctx);
        self.exit_non_tail_fiber_elig_with_ds(&ds_v, prev_elig);
    }

    /// Restores `ds_v[12]` (`CamlDomainState::fiber_tail_elig`) to `prev_elig` after a non-tail call returns.
    ///
    /// # Arguments
    /// * `ds_v` - Active `%domain` `!llvm.ptr` SSA identifier.
    /// * `prev_elig` - Saved `i64` SSA identifier.
    fn exit_non_tail_fiber_elig_with_ds(&mut self, ds_v: &str, prev_elig: &str) {
        let (c12, ep) = (self.fresh_val(), self.fresh_val());
        self.lines.push(format!(
            "    {c12} = llvm.mlir.constant({DOMAIN_FIBER_TAIL_ELIG_WORD} : i64) : i64"
        ));
        self.lines.push(format!(
            "    {ep} = llvm.getelementptr inbounds {ds_v}[{c12}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
        ));
        self.lines
            .push(format!("    llvm.store {prev_elig}, {ep} : i64, !llvm.ptr"));
    }

    /// Marks all GC roots live across `site_key` as dirty so subsequent uses reload from `%gc_frame`.
    ///
    /// # Arguments
    /// * `plan` - Function [`GcLivenessPlan`].
    /// * `site_key` - `(block_idx, op_idx)` key.
    fn post_safepoint(&mut self, plan: &GcLivenessPlan, site_key: (usize, usize)) {
        if self.gc_mode == GcRootLoweringMode::StatepointStackmaps && !self.uses_local_roots_shadow
        {
            return;
        }
        for &ssa_id in plan.live_across_op.get(&site_key).into_iter().flatten() {
            self.block_reloaded_names.remove(&ssa_id);
            self.dirty_roots.insert(ssa_id);
        }
    }
}
