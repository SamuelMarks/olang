// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room OCaml 5.5.2 semantic analyzer, module/functor calculus, typechecker, and `.ocmi` codec.
//!
//! Powers `olang-fc1 -fsyntax-only`, `olang-fc1 -fdebug-dump-symbols`, and `olang-fc1 -emit-cmi`,
//! producing a decorated [`TypedModule`] ready for `hloml` MLIR lowering in Milestone 10.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use olang_error::{OlangResult, warnings::WarningFilterSet};
use olang_ports::fs::FsPort;
use olang_syntax::{
    ast::ImplementationUnit,
    parser::{parse_implementation_for_standard, parse_interface_for_standard},
    source_map::SourceMap,
};
use olang_types::{
    OcamlStandard,
    compiler::{ArrayStorageKind, ExprId, PatId, ScalarEqHint},
};

/// Core expression, pattern, `let`, and type-declaration typechecker.
pub mod checker;
/// Classes, immediate objects, inheritance linearization, and `(e :> t)` subtyping.
pub mod classes;
/// `.ocmi` binary/canonical interface codec and `-I <dir>` separate-compilation loader.
pub mod cmi;
pub use cmi::{
    BinarySemSigGraph, CompiledInterface, CompiledTypedArtifact, OCMI_MAGIC, OCMI_V2_MAGIC,
    OCMT_V2_MAGIC, PersistentSigLoader, load_ocmi_module_on_demand,
};
/// Compile-time `CamlinternalFormatBasics` GADT AST synthesis for OCaml 5.5 format strings.
pub mod format_gadt;
/// GADTs, existential skolemization, non-escape checking, and `.` refutation verification.
pub mod gadts;
/// Structures, signatures, applicative/generative functors, `module rec` Tarjan SCC, and 5.5 modular explicits.
pub mod modules;
/// OCaml 5.3 deep effect arms, 5.4 labeled tuples/`iarray`/`[@atomic]`, and 5.5 poly params & local items.
pub mod ocaml55_typing;
/// Maranget pattern-matrix usefulness, exhaustiveness witness synthesis, and redundancy warnings.
pub mod patterns;
/// 8-namespace + `InstVar` lexical resolver, `DEF`/`REF` symbol table, and OCaml 5.5.2 standard prelude.
pub mod resolve;
/// 31-bit polymorphic variant tag hash table and `[>`/`[<`/`< .. >` row unification.
pub mod rows;
/// Rollback-capable `TypeArena`, semantic [`types::Ty`] nodes, and canonical OCaml type formatters.
pub mod types;
/// Level-based Hindley-Milner unification, occurs check, and Garrigue's relaxed value restriction.
pub mod unify;

use checker::{SemaDiagnostic, TypeChecker};
use cmi::{decode_binary_cmi_v2, load_include_ocmi_dirs, module_name_from_path};
use format_gadt::FormatGadtNode;
use modules::{
    check_sig_items, check_sig_subsumption, check_struct_items,
    emit_unexported_struct_unused_warnings,
};
use olang_error::warnings::OcamlWarningNumber;
use resolve::{HiddenLookupMode, LexicalEnv, SymbolTable, bootstrap_prelude};
use types::{
    ExtractedDocstring, LexicalScopeSnapshot, ModuleCoercion, ModuleSigBody, ResolvedIndexOp,
    SemSig, SigId, TypeArena, TypeId,
};

/// Controls whether pure `module M = Target` aliases resolve `Target` eagerly or defer under `-no-alias-deps`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SemaAliasDepsMode {
    /// Resolve `module M = Target` eagerly at definition time (standard OCaml default).
    #[default]
    TrackAliasDeps,
    /// Defer root `module M = Target` resolution until `M` is projected (`-no-alias-deps`).
    NoAliasDeps,
}

/// Configuration options supplied to `olang-sema` entrypoints.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SemaConfig {
    /// Ordered `-I <dir>` search directories scanned for visible `.ocmi` compiled interfaces.
    pub include_dirs: Vec<PathBuf>,
    /// Ordered `-H <dir>` hidden search directories supplying transitive `.ocmi` types without exposing root module names.
    pub hidden_include_dirs: Vec<PathBuf>,
    /// Optional output path where `-emit-cmi` should persist binary `.ocmi` bytes.
    pub emit_ocmi_output: Option<PathBuf>,
    /// Active OCaml 5.5 numbered warning filter configuration (`-w` / `-warn-error`).
    pub warning_filters: WarningFilterSet,
    /// Whether pure `module M = Target` aliases defer external `.ocmi` resolution (`-no-alias-deps`).
    pub alias_deps: SemaAliasDepsMode,
    /// Target OCaml 5.0–5.5 language and `Stdlib` standard era enforced during parsing and typechecking.
    pub standard: OcamlStandard,
}

/// Complete semantic analysis product for a `.ml` or `.mli` compilation unit.
#[derive(Clone, Debug)]
pub struct TypedModule {
    /// Capitalized OCaml unit name (`"Demo"`).
    pub unit_name: String,
    /// Semantic [`TypeArena`] owning all inferred types, rows, stamps, and signatures.
    pub arena: TypeArena,
    /// Exported unit signature [`SigId`].
    pub unit_sig: SigId,
    /// Exported unit [`ModuleSigBody`].
    pub sig_body: ModuleSigBody,
    /// Root-scope prelude and `-I` `.ocmi` imported module signatures (`"Bigarray" -> SigId`).
    pub external_modules: BTreeMap<String, SigId>,
    /// Decorated inferred [`TypeId`] per AST [`ExprId`].
    pub expr_types: BTreeMap<ExprId, TypeId>,
    /// Count of leading [`olang_syntax::ast::ParamLabel::Optional`] parameters erased (`?opt:None`) per [`ExprId`].
    pub erased_optional_args: BTreeMap<ExprId, usize>,
    /// Decorated inferred [`TypeId`] per AST [`PatId`].
    pub pat_types: BTreeMap<PatId, TypeId>,
    /// Resolved custom and `Bigarray` indexing operator symbols keyed by [`ExprId`].
    pub resolved_index_ops: BTreeMap<ExprId, ResolvedIndexOp>,
    /// Synthesized compile-time `CamlinternalFormatBasics` GADT AST trees keyed by [`ExprId`].
    pub format_gadt_ast: BTreeMap<ExprId, FormatGadtNode>,
    /// Local lexical scope snapshots for `olang-lsp` completion and `.ocmt` v2 serialization.
    pub scope_snapshots: Vec<LexicalScopeSnapshot>,
    /// Extracted `(** ... *)` docstrings attached to declarations.
    pub docstrings: Vec<ExtractedDocstring>,
    /// Optional `.mli` runtime slot-thinning [`ModuleCoercion`] when checked against a sibling `.mli`.
    pub mli_coercion: Option<ModuleCoercion>,
    /// Resolved `DEF` / `REF` [`SymbolTable`].
    pub symbols: SymbolTable,
    /// Emitted non-fatal warnings (`not exhaustive`, `unused` match arm).
    pub warnings: Vec<SemaDiagnostic>,
    /// Parsed `.ml` [`ImplementationUnit`] (`Some` for `.ml` units, `None` for `.mli` interfaces).
    pub ast_unit: Option<ImplementationUnit>,
    /// Logical `#line`-resolved [`SourceMap`] of the primary source unit.
    pub source_map: SourceMap,
}

impl TypedModule {
    /// Classifies whether `expr_id`'s inferred type guarantees flat `Double_array_tag = 254` `f64` storage.
    ///
    /// # Arguments
    /// * `expr_id` - Surface AST [`ExprId`] whose inferred type is queried.
    ///
    /// # Returns
    /// [`ArrayStorageKind::UniformFloat64`] when `expr_id` resolves concretely to `floatarray`,
    /// `Float.Array.t`, or `float array`; [`ArrayStorageKind::GenericValue`] otherwise (including
    /// missing [`ExprId`] entries and uninstantiated polymorphic `'a array`).
    #[must_use]
    pub fn expr_array_storage_kind(&self, expr_id: ExprId) -> ArrayStorageKind {
        let Some(&ty_id) = self.expr_types.get(&expr_id) else {
            return ArrayStorageKind::GenericValue;
        };
        self.arena.resolve_array_storage_kind(ty_id)
    }

    /// Classifies whether `expr_id`'s inferred type admits tagged-immediate structural equality (`icmp`).
    ///
    /// # Arguments
    /// * `expr_id` - Surface AST [`ExprId`] whose inferred type is queried.
    ///
    /// # Returns
    /// [`ScalarEqHint::ImmediateScalar`] for `int`, `bool`, `char`, `unit`, and closed all-nullary
    /// nominal variants; [`ScalarEqHint::GenericVal`] for floats, boxed ints, strings, aggregates,
    /// extensible variants, polymorphic `'a`, or missing [`ExprId`] entries.
    #[must_use]
    pub fn expr_scalar_eq_hint(&self, expr_id: ExprId) -> ScalarEqHint {
        let Some(&ty_id) = self.expr_types.get(&expr_id) else {
            return ScalarEqHint::GenericVal;
        };
        self.arena.resolve_scalar_eq_hint(ty_id)
    }
}

/// Loads `-H` hidden `.ocmi` directories and `-I` visible `.ocmi` directories into `(arena, env)`,
/// keeping `-H` modules invisible to top-level user lookups while preserving transitive type resolution.
///
/// # Arguments
/// * `config` - [`SemaConfig`] supplying `hidden_include_dirs` and `include_dirs`.
/// * `fs_port` - [`FsPort`] used to read `.ocmi` artifacts.
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on malformed `.ocmi` files or inconsistent assumptions.
fn load_configured_ocmi_dirs(
    config: &SemaConfig,
    fs_port: &dyn FsPort,
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
) -> OlangResult<()> {
    if !config.hidden_include_dirs.is_empty() {
        let baseline = env.root_module_sigs();
        let mut hidden_scratch = env.clone();
        let _ = load_include_ocmi_dirs(
            &config.hidden_include_dirs,
            fs_port,
            arena,
            &mut hidden_scratch,
        )?;
        for (mname, sig_id) in hidden_scratch.root_module_sigs() {
            if baseline.get(&mname) != Some(&sig_id) {
                let st = arena.fresh_stamp();
                env.insert_hidden_module(mname, st, sig_id);
            }
        }
    }
    env.set_hidden_lookup_mode(HiddenLookupMode::Enabled);
    let load_res = load_include_ocmi_dirs(&config.include_dirs, fs_port, arena, env);
    env.set_hidden_lookup_mode(HiddenLookupMode::Disabled);
    let _ = load_res?;
    env.snapshot_preloaded_stdlib_stamps();
    Ok(())
}

/// Resolves [`SemaAliasDepsMode`] for `unit_name`, forcing [`SemaAliasDepsMode::NoAliasDeps`] on
/// `"Stdlib"` so its companion module aliases (`module Arg = Arg`, ...) compile before leaf units.
///
/// # Arguments
/// * `unit_name` - Capitalized compilation unit name.
/// * `configured` - Caller-requested [`SemaAliasDepsMode`].
///
/// # Returns
/// Effective [`SemaAliasDepsMode`].
fn effective_alias_deps_for_unit(
    unit_name: &str,
    configured: SemaAliasDepsMode,
) -> SemaAliasDepsMode {
    if unit_name == "Stdlib" {
        SemaAliasDepsMode::NoAliasDeps
    } else {
        configured
    }
}

/// Implicitly opens `Stdlib` into the pervasive root scope whenever `stdlib.ocmi` is loaded
/// and the current compilation unit is not `Stdlib` itself.
///
/// # Arguments
/// * `unit_name` - Capitalized name of the compilation unit being checked.
/// * `arena` - Active [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
pub fn auto_open_pervasive_stdlib(unit_name: &str, arena: &TypeArena, env: &mut LexicalEnv) {
    if unit_name != "Stdlib"
        && let Some(&stdlib_sid) = env.root_module_sigs().get("Stdlib")
        && let Ok(SemSig::Structure(sbody)) = arena.get_sig(stdlib_sid)
    {
        env.open_sig_body(sbody);
    }
}

/// Type-checks a `.ml` implementation unit (automatically checking against a sibling `.mli` if present on `fs`!).
///
/// # Arguments
/// * `file` - Path to the `.ml` source file.
/// * `raw_source` - UTF-8 OCaml implementation text.
/// * `config` - [`SemaConfig`] (`-I` and `-H` search paths, warning filters).
/// * `fs` - Optional [`FsPort`] used to load `-I`/`-H` `.ocmi` files and optional sibling `.mli`.
///
/// # Returns
/// Decorated [`TypedModule`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lexical, syntax, resolution, type, GADT, module, or pattern errors.
pub fn check_implementation(
    file: &Path,
    raw_source: &str,
    config: &SemaConfig,
    fs: Option<&dyn FsPort>,
) -> OlangResult<TypedModule> {
    let (unit, source_map) = parse_implementation_for_standard(file, raw_source, config.standard)?;
    let unit_name = module_name_from_path(file);
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);
    if let Some(fs_port) = fs {
        load_configured_ocmi_dirs(config, fs_port, &mut arena, &mut env)?;
    }
    let external_modules = env.root_module_sigs();
    if fs.is_some() {
        auto_open_pervasive_stdlib(&unit_name, &arena, &mut env);
    }
    env.set_standard(config.standard);

    let mut symbols = SymbolTable::new();
    let (
        mut sig_body,
        expr_types,
        erased_optional_args,
        pat_types,
        resolved_index_ops,
        format_gadt_ast,
        scope_snapshots,
        docstrings,
        mut warnings,
        end_warning_filters,
    ) = {
        let mut tc = TypeChecker::new(&unit.arena, &source_map, &mut arena, &mut env, &mut symbols);
        tc.warning_filters = config.warning_filters;
        tc.alias_deps = effective_alias_deps_for_unit(&unit_name, config.alias_deps);
        let body = check_struct_items(&mut tc, &unit.items)?;
        (
            body,
            tc.expr_types,
            tc.erased_optional_args,
            tc.pat_types,
            tc.resolved_index_ops,
            tc.format_gadt_ast,
            tc.scope_snapshots,
            tc.docstrings,
            tc.warnings,
            tc.warning_filters,
        )
    };

    let impl_sig_id = arena.alloc_sig(SemSig::Structure(Box::new(sig_body.clone())));
    let (final_sig_id, mli_coercion) = check_sibling_mli_and_warnings(
        (file, config, fs, end_warning_filters),
        (&unit, &source_map),
        (&mut arena, &mut env, &mut symbols),
        (impl_sig_id, &mut sig_body, &mut warnings),
    )?;

    Ok(TypedModule {
        unit_name,
        arena,
        unit_sig: final_sig_id,
        sig_body,
        external_modules,
        expr_types,
        erased_optional_args,
        pat_types,
        resolved_index_ops,
        format_gadt_ast,
        scope_snapshots,
        docstrings,
        mli_coercion,
        symbols,
        warnings,
        ast_unit: Some(unit),
        source_map,
    })
}

/// Checks optional sibling `.mli` signature conformance and emits unexported-unused or `W70` warnings.
///
/// # Arguments
/// * `file_cfg` - Tuple `(file, config, fs, end_warning_filters)`.
/// * `impl_src` - Pair `(&unit, &source_map)` of the parsed `.ml` implementation.
/// * `state` - Mutable triple `(&mut arena, &mut env, &mut symbols)`.
/// * `outputs` - Triple `(impl_sig_id, &mut sig_body, &mut warnings)`.
///
/// # Returns
/// Pair `(final_sig_id, mli_coercion)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on `.mli` I/O, parse, signature mismatch, or fatal warning errors.
fn check_sibling_mli_and_warnings(
    file_cfg: (&Path, &SemaConfig, Option<&dyn FsPort>, WarningFilterSet),
    impl_src: (&ImplementationUnit, &SourceMap),
    state: (&mut TypeArena, &mut LexicalEnv, &mut SymbolTable),
    outputs: (SigId, &mut ModuleSigBody, &mut Vec<SemaDiagnostic>),
) -> OlangResult<(SigId, Option<ModuleCoercion>)> {
    let (file, config, fs, end_warning_filters) = file_cfg;
    let (unit, source_map) = impl_src;
    let (arena, env, symbols) = state;
    let (impl_sig_id, sig_body, warnings) = outputs;
    let Some(fs_port) = fs else {
        return Ok((impl_sig_id, None));
    };
    let zero_span =
        olang_types::span::SourceSpan::from_ordered(olang_types::span::ByteOffset::new(0), 0);
    let mli_candidate = file.with_extension("mli");
    if !fs_port.exists(&mli_candidate) {
        let mut warn_tc = TypeChecker::new(&unit.arena, source_map, arena, env, symbols);
        warn_tc.warning_filters = end_warning_filters;
        warn_tc.emit_warning(
            zero_span,
            OcamlWarningNumber::MISSING_MLI,
            "cannot find interface file.",
        )?;
        warnings.extend(warn_tc.warnings);
        return Ok((impl_sig_id, None));
    }
    let mli_src = fs_port.read_to_string(&mli_candidate)?;
    let (mli_unit, mli_map) =
        parse_interface_for_standard(&mli_candidate, &mli_src, config.standard)?;
    let mut mli_syms = SymbolTable::new();
    let (mli_body, target_sig, coercion) = {
        let mut tc = TypeChecker::new(&mli_unit.arena, &mli_map, arena, env, &mut mli_syms);
        tc.warning_filters = config.warning_filters;
        tc.alias_deps =
            effective_alias_deps_for_unit(&module_name_from_path(file), config.alias_deps);
        let b = check_sig_items(&mut tc, &mli_unit.items)?;
        let target = tc.arena.alloc_sig(SemSig::Structure(Box::new(b.clone())));
        let c = check_sig_subsumption(&mut tc, impl_sig_id, target, zero_span)?;
        warnings.extend(tc.warnings);
        (b, target, c)
    };
    let mut warn_tc = TypeChecker::new(&unit.arena, source_map, arena, env, symbols);
    warn_tc.warning_filters = end_warning_filters;
    emit_unexported_struct_unused_warnings(&mut warn_tc, impl_sig_id, target_sig, zero_span)?;
    warnings.extend(warn_tc.warnings);
    *sig_body = mli_body;
    Ok((target_sig, Some(coercion)))
}

/// Type-checks a `.mli` interface unit.
///
/// # Arguments
/// * `file` - Path to the `.mli` interface file.
/// * `raw_source` - UTF-8 OCaml signature text.
/// * `config` - [`SemaConfig`] (`-I` and `-H` search paths, warning filters).
/// * `fs` - Optional [`FsPort`] used to load `-I`/`-H` `.ocmi` files.
///
/// # Returns
/// Decorated [`TypedModule`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lexical, syntax, resolution, or signature errors.
pub fn check_interface(
    file: &Path,
    raw_source: &str,
    config: &SemaConfig,
    fs: Option<&dyn FsPort>,
) -> OlangResult<TypedModule> {
    let (unit, source_map) = parse_interface_for_standard(file, raw_source, config.standard)?;
    let unit_name = module_name_from_path(file);
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);
    if let Some(fs_port) = fs {
        load_configured_ocmi_dirs(config, fs_port, &mut arena, &mut env)?;
    }
    let external_modules = env.root_module_sigs();
    if fs.is_some() {
        auto_open_pervasive_stdlib(&unit_name, &arena, &mut env);
    }
    env.set_standard(config.standard);

    let mut symbols = SymbolTable::new();
    let (sig_body, docstrings, warnings) = {
        let mut tc = TypeChecker::new(&unit.arena, &source_map, &mut arena, &mut env, &mut symbols);
        tc.warning_filters = config.warning_filters;
        tc.alias_deps = effective_alias_deps_for_unit(&unit_name, config.alias_deps);
        let body = check_sig_items(&mut tc, &unit.items)?;
        (body, tc.docstrings, tc.warnings)
    };
    let unit_sig = arena.alloc_sig(SemSig::Structure(Box::new(sig_body.clone())));

    Ok(TypedModule {
        unit_name,
        arena,
        unit_sig,
        sig_body,
        external_modules,
        expr_types: BTreeMap::new(),
        erased_optional_args: BTreeMap::new(),
        pat_types: BTreeMap::new(),
        resolved_index_ops: BTreeMap::new(),
        format_gadt_ast: BTreeMap::new(),
        scope_snapshots: Vec::new(),
        docstrings,
        mli_coercion: None,
        symbols,
        warnings,
        ast_unit: None,
        source_map,
    })
}

/// Runs resolution & type-checking on `.ml` and returns the deterministic `-fdebug-dump-symbols` dump.
///
/// # Arguments
/// * `file` - `.ml` file path.
/// * `raw_source` - UTF-8 OCaml source text.
/// * `config` - [`SemaConfig`].
/// * `fs` - Optional [`FsPort`].
///
/// # Returns
/// Pair `(symbol_dump_stdout, warnings)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on semantic errors.
pub fn dump_symbols_implementation(
    file: &Path,
    raw_source: &str,
    config: &SemaConfig,
    fs: Option<&dyn FsPort>,
) -> OlangResult<(String, Vec<SemaDiagnostic>)> {
    let typed = check_implementation(file, raw_source, config, fs)?;
    let dump = typed.symbols.format_dump(&typed.arena);
    Ok((dump, typed.warnings))
}

/// Runs resolution & signature elaboration on `.mli` and returns the `-fdebug-dump-symbols` dump.
///
/// # Arguments
/// * `file` - `.mli` file path.
/// * `raw_source` - UTF-8 OCaml interface text.
/// * `config` - [`SemaConfig`].
/// * `fs` - Optional [`FsPort`].
///
/// # Returns
/// Pair `(symbol_dump_stdout, warnings)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on semantic errors.
pub fn dump_symbols_interface(
    file: &Path,
    raw_source: &str,
    config: &SemaConfig,
    fs: Option<&dyn FsPort>,
) -> OlangResult<(String, Vec<SemaDiagnostic>)> {
    let typed = check_interface(file, raw_source, config, fs)?;
    let dump = typed.symbols.format_dump(&typed.arena);
    Ok((dump, typed.warnings))
}

/// Compiles a [`TypedModule`] into a verified `.ocmi` [`CompiledInterface`] and returns its canonical signature.
///
/// Roundtrip-verifies binary serialization and optionally writes `.ocmi` bytes to `config.emit_ocmi_output`.
///
/// # Arguments
/// * `typed` - Elaborated [`TypedModule`].
/// * `source_path` - Source `.ml` or `.mli` path.
/// * `config` - [`SemaConfig`].
/// * `fs` - Optional [`FsPort`] for writing `.ocmi` output when requested.
///
/// # Returns
/// Canonical signature string printed to stdout by `olang-fc1 -emit-cmi`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on `.ocmi` codec or filesystem I/O failure.
pub fn emit_verified_cmi(
    typed: &TypedModule,
    source_path: &Path,
    config: &SemaConfig,
    fs: Option<&dyn FsPort>,
) -> OlangResult<String> {
    let (_, encoded) = CompiledInterface::encode_v2_from_typed(typed)?;
    let (decoded, _, _) = decode_binary_cmi_v2(source_path, &encoded)?;
    if let (Some(out_path), Some(fs_port)) = (&config.emit_ocmi_output, fs) {
        fs_port.write_bytes(out_path, &encoded)?;
    }
    Ok(decoded.canonical_signature)
}
