// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room OCaml 5.5.2 semantic analyzer, module/functor calculus, typechecker, and `.ocmi` codec.
//!
//! Powers `olang-fc1 -fsyntax-only`, `olang-fc1 -fdebug-dump-symbols`, and `olang-fc1 -emit-cmi`,
//! producing a decorated [`TypedModule`] ready for `hloml` MLIR lowering in Milestone 10.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use olang_error::OlangResult;
use olang_ports::fs::FsPort;
use olang_syntax::{
    ast::ImplementationUnit,
    parser::{parse_implementation_with_source_map, parse_interface_with_source_map},
    source_map::SourceMap,
};
use olang_types::compiler::{ArrayStorageKind, ExprId, ScalarEqHint};

/// Core expression, pattern, `let`, and type-declaration typechecker.
pub mod checker;
/// Classes, immediate objects, inheritance linearization, and `(e :> t)` subtyping.
pub mod classes;
/// `.ocmi` binary/canonical interface codec and `-I <dir>` separate-compilation loader.
pub mod cmi;
pub use cmi::load_ocmi_module_on_demand;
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
use cmi::{
    CompiledInterface, format_sig_body_canonical, load_include_ocmi_dirs, module_name_from_path,
};
use modules::{check_sig_items, check_sig_subsumption, check_struct_items};
use resolve::{LexicalEnv, SymbolTable, bootstrap_prelude};
use types::{ModuleCoercion, ModuleSigBody, SemSig, SigId, TypeArena, TypeId};

/// Configuration options supplied to `olang-sema` entrypoints.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SemaConfig {
    /// Ordered `-I <dir>` search directories scanned for `.ocmi` compiled interfaces.
    pub include_dirs: Vec<PathBuf>,
    /// Optional output path where `-emit-cmi` should persist binary `.ocmi` bytes.
    pub emit_ocmi_output: Option<PathBuf>,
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

/// Type-checks a `.ml` implementation unit (automatically checking against a sibling `.mli` if present on `fs`!).
///
/// # Arguments
/// * `file` - Path to the `.ml` source file.
/// * `raw_source` - UTF-8 OCaml implementation text.
/// * `config` - [`SemaConfig`] (`-I` search paths).
/// * `fs` - Optional [`FsPort`] used to load `-I` `.ocmi` files and optional sibling `.mli`.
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
    let (unit, source_map) = parse_implementation_with_source_map(file, raw_source)?;
    let unit_name = module_name_from_path(file);
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);
    if let Some(fs_port) = fs {
        let _ = load_include_ocmi_dirs(&config.include_dirs, fs_port, &mut arena, &mut env)?;
    }
    let external_modules = env.root_module_sigs();

    let mut symbols = SymbolTable::new();
    let (mut sig_body, expr_types, warnings, mut mli_coercion) = {
        let mut tc = TypeChecker::new(&unit.arena, &source_map, &mut arena, &mut env, &mut symbols);
        let body = check_struct_items(&mut tc, &unit.items)?;
        (body, tc.expr_types, tc.warnings, None)
    };

    let impl_sig_id = arena.alloc_sig(SemSig::Structure(Box::new(sig_body.clone())));
    let mut final_sig_id = impl_sig_id;

    // If a sibling `<stem>.mli` exists alongside `<stem>.ml` in the same `-I` directory, enforce signature conformance!
    let mli_candidate = file.with_extension("mli");
    if let Some(fs_port) = fs
        && !config.include_dirs.is_empty()
        && fs_port.exists(&mli_candidate)
    {
        let mli_src = fs_port.read_to_string(&mli_candidate)?;
        let (mli_unit, mli_map) = parse_interface_with_source_map(&mli_candidate, &mli_src)?;
        let mut mli_syms = SymbolTable::new();
        let mli_body = {
            let mut tc = TypeChecker::new(
                &mli_unit.arena,
                &mli_map,
                &mut arena,
                &mut env,
                &mut mli_syms,
            );
            let b = check_sig_items(&mut tc, &mli_unit.items)?;
            let target_sig = tc.arena.alloc_sig(SemSig::Structure(Box::new(b.clone())));
            let zero_span = olang_types::span::SourceSpan::from_ordered(
                olang_types::span::ByteOffset::new(0),
                0,
            );
            let coercion = check_sig_subsumption(&mut tc, impl_sig_id, target_sig, zero_span)?;
            mli_coercion = Some(coercion);
            final_sig_id = target_sig;
            b
        };
        sig_body = mli_body;
    }

    Ok(TypedModule {
        unit_name,
        arena,
        unit_sig: final_sig_id,
        sig_body,
        external_modules,
        expr_types,
        mli_coercion,
        symbols,
        warnings,
        ast_unit: Some(unit),
        source_map,
    })
}

/// Type-checks a `.mli` interface unit.
///
/// # Arguments
/// * `file` - Path to the `.mli` interface file.
/// * `raw_source` - UTF-8 OCaml signature text.
/// * `config` - [`SemaConfig`] (`-I` search paths).
/// * `fs` - Optional [`FsPort`] used to load `-I` `.ocmi` files.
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
    let (unit, source_map) = parse_interface_with_source_map(file, raw_source)?;
    let unit_name = module_name_from_path(file);
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);
    if let Some(fs_port) = fs {
        let _ = load_include_ocmi_dirs(&config.include_dirs, fs_port, &mut arena, &mut env)?;
    }
    let external_modules = env.root_module_sigs();

    let mut symbols = SymbolTable::new();
    let (sig_body, warnings) = {
        let mut tc = TypeChecker::new(&unit.arena, &source_map, &mut arena, &mut env, &mut symbols);
        let body = check_sig_items(&mut tc, &unit.items)?;
        (body, tc.warnings)
    };
    let unit_sig = arena.alloc_sig(SemSig::Structure(Box::new(sig_body.clone())));

    Ok(TypedModule {
        unit_name,
        arena,
        unit_sig,
        sig_body,
        external_modules,
        expr_types: BTreeMap::new(),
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
    let canonical = format_sig_body_canonical(&typed.arena, &typed.sig_body);
    let cmi = CompiledInterface {
        module_name: typed.unit_name.clone(),
        canonical_signature: canonical,
    };
    let mut assumptions = typed.arena.cmi_assumptions();
    assumptions.retain(|(m, _)| m != &typed.unit_name);
    let encoded = cmi.encode_bytes_with_assumptions(&assumptions);
    let (decoded, _) = CompiledInterface::decode_bytes_with_assumptions(source_path, &encoded)?;
    if let (Some(out_path), Some(fs_port)) = (&config.emit_ocmi_output, fs) {
        fs_port.write_bytes(out_path, &encoded)?;
    }
    Ok(decoded.canonical_signature)
}
