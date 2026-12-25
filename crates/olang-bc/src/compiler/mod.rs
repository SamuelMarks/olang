// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Fast single-pass OCaml 5.5 typed AST to `OLANGBC\x01` bytecode compiler (`olangc`).
//!
//! Lowers [`olang_sema::TypedModule`] units (expressions, `let` / `let rec`, curried closures,
//! ADTs, records, tuples, arrays, pattern matching, `ref` mutation, exceptions, deep algebraic
//! effects, modules, and functors) into verified [`BytecodeUnit`] artifacts in sub-millisecond time.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use olang_error::OlangResult;
use olang_ports::fs::FsPort;
use olang_sema::{
    SemaAliasDepsMode, SemaConfig, TypedModule,
    checker::TypeChecker,
    cmi::{format_sig_body_canonical, load_include_ocmi_dirs, module_name_from_path},
    modules::{check_sig_items, check_sig_subsumption, check_struct_items},
    resolve::{HiddenLookupMode, LexicalEnv, SymbolTable},
    types::{SemSig, Ty, TypeArena},
};
use olang_syntax::{
    ast::AstArena,
    parser::{parse_implementation_for_standard, parse_interface_for_standard},
    source_map::SourceMap,
};
use olang_types::{
    compiler::StructItemId,
    span::{ByteOffset, SourceSpan},
};

use crate::{
    bytecode::{
        BcConst, BcExport, BcFunction, BcPattern, BytecodeUnit, Instr, bc_err, verify_unit,
    },
    stdlib_bc::cached_bc_stdlib_sema_env,
};

/// OCaml 5.5 class/object hierarchy, extensible-constructor, and signature-sealing compiler helpers.
#[path = "../compiler_oop.rs"]
mod compiler_oop;
/// Expression, function application, labeled-argument reordering, and loop bytecode emission.
mod exprs;
/// Structure item, module, functor, `let` / `let rec`, and binding-operator compilation.
mod modules_and_decls;
/// Pattern compilation, algebraic effect / exception match handlers, and literal parsers.
mod pats_and_effects;

use compiler_oop::ActiveObjScope;

/// Syntactic tail-call position marker threaded through expression lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TailPos {
    /// Expression result is returned directly by the enclosing function (`TailCall` / `TailCallMethod` eligible).
    Tail,
    /// Expression result is consumed before function return.
    NonTail,
}

/// Storage representation of a lexically bound local or captured variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VarFlavor {
    /// Direct value stored in a local or capture slot.
    Direct,
    /// Recursive mutable `{ contents = v }` heap record cell stored in a local or capture slot.
    RecCell,
}

/// Origin of a captured upvalue in an immediately enclosing [`FnBuilder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CaptureOrigin {
    /// Captures local slot `0` of the parent [`FnBuilder`].
    ParentLocal(u16),
    /// Re-captures upvalue index `0` of the parent [`FnBuilder`].
    ParentCapture(u16),
}

/// Per-function compilation state on the active function nesting stack.
pub(crate) struct FnBuilder {
    /// Human-readable function name.
    pub(crate) name: String,
    /// Positional parameter count.
    pub(crate) arity: u16,
    /// Emitted bytecode sequence.
    pub(crate) code: Vec<Instr>,
    /// 1-based source line per emitted instruction.
    pub(crate) line_table: Vec<u32>,
    /// Compiled pattern table for [`Instr::TryMatch`].
    pub(crate) patterns: Vec<BcPattern>,
    /// Next available local variable slot index.
    pub(crate) next_local: u16,
    /// Nested lexical scopes mapping `ident -> (slot, flavor)`.
    pub(crate) scopes: Vec<BTreeMap<String, (u16, VarFlavor)>>,
    /// Ordered upvalues `(ident, origin, flavor)` captured from enclosing functions.
    pub(crate) captures: Vec<(String, CaptureOrigin, VarFlavor)>,
    /// Debug variable table `(slot, ident)`.
    pub(crate) local_names: Vec<(u16, String)>,
    /// Active 1-based source line stamped onto emitted instructions.
    pub(crate) current_line: u32,
}

impl FnBuilder {
    /// Creates a fresh [`FnBuilder`] with one root lexical scope.
    ///
    /// # Arguments
    /// * `name` - Function label.
    /// * `arity` - Parameter count.
    /// * `line` - Initial 1-based source line.
    ///
    /// # Returns
    /// Initialized [`FnBuilder`].
    fn new(name: impl Into<String>, arity: u16, line: u32) -> Self {
        Self {
            name: name.into(),
            arity,
            code: Vec::new(),
            line_table: Vec::new(),
            patterns: Vec::new(),
            next_local: 0,
            scopes: vec![BTreeMap::new()],
            captures: Vec::new(),
            local_names: Vec::new(),
            current_line: line.max(1),
        }
    }

    /// Allocates a fresh local slot and optionally associates a debug variable name.
    ///
    /// # Arguments
    /// * `debug_name` - Optional OCaml variable identifier for live debugger inspection.
    ///
    /// # Returns
    /// Allocated local slot index.
    pub(crate) fn alloc_local(&mut self, debug_name: Option<&str>) -> u16 {
        let slot = self.next_local;
        self.next_local = self.next_local.saturating_add(1);
        if let Some(name) = debug_name {
            self.local_names.push((slot, name.to_owned()));
        }
        slot
    }

    /// Binds `name` in the innermost active lexical scope.
    ///
    /// # Arguments
    /// * `name` - Variable identifier.
    /// * `slot` - Local slot index.
    /// * `flavor` - [`VarFlavor`] (`Direct` vs `RecCell`).
    pub(crate) fn bind_in_scope(&mut self, name: String, slot: u16, flavor: VarFlavor) {
        let _ = self
            .scopes
            .last_mut()
            .map(|top| top.insert(name, (slot, flavor)));
    }

    /// Looks up `name` across all active lexical scopes of this function from innermost to outermost.
    ///
    /// # Arguments
    /// * `name` - Identifier to look up.
    ///
    /// # Returns
    /// `Some((slot, flavor))` if locally bound in this function, else `None`.
    pub(crate) fn lookup_local(&self, name: &str) -> Option<(u16, VarFlavor)> {
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(name).copied())
    }

    /// Appends `instr` stamped with `self.current_line` and returns its PC index.
    ///
    /// # Arguments
    /// * `instr` - [`Instr`] to append.
    ///
    /// # Returns
    /// Zero-based PC index of the emitted instruction.
    pub(crate) fn emit(&mut self, instr: Instr) -> u32 {
        let pc = u32::try_from(self.code.len()).unwrap_or(u32::MAX);
        self.code.push(instr);
        self.line_table.push(self.current_line);
        pc
    }

    /// Returns the next instruction PC (`code.len()`).
    ///
    /// # Returns
    /// Next PC as `u32`.
    pub(crate) fn next_pc(&self) -> u32 {
        u32::try_from(self.code.len()).unwrap_or(u32::MAX)
    }

    /// Backpatches a jump/trap placeholder instruction at `patch_pc` with `target_pc`.
    ///
    /// # Arguments
    /// * `patch_pc` - Previously emitted placeholder instruction PC.
    /// * `target_pc` - Resolved branch target PC.
    pub(crate) fn patch_jump(&mut self, patch_pc: u32, target_pc: u32) {
        let idx = usize::try_from(patch_pc).unwrap_or(usize::MAX);
        let _ = self.code.get_mut(idx).map(|slot| {
            if let Instr::TryMatch { pat_idx, .. } = *slot {
                *slot = Instr::TryMatch {
                    pat_idx,
                    fail_pc: target_pc,
                };
            } else if matches!(*slot, Instr::Jump(_)) {
                *slot = Instr::Jump(target_pc);
            } else if matches!(*slot, Instr::PushTrap(_)) {
                *slot = Instr::PushTrap(target_pc);
            } else {
                *slot = Instr::JumpIfFalse(target_pc);
            }
        });
    }

    /// Finalizes this [`FnBuilder`] into a [`BcFunction`].
    ///
    /// # Returns
    /// Completed [`BcFunction`].
    fn finish(self) -> BcFunction {
        BcFunction {
            name: self.name,
            arity: self.arity,
            code: self.code,
            line_table: self.line_table,
            patterns: self.patterns,
            local_names: self.local_names,
        }
    }
}

/// Typechecks an OCaml 5.5 `.ml` unit with `olang-bc`'s full 80-module `Stdlib` prelude.
///
/// # Arguments
/// * `file` - Source `.ml` file path.
/// * `raw_source` - UTF-8 OCaml implementation text.
/// * `config` - [`SemaConfig`] (`-I` and `-H` search directories, `-w`, `-warn-error`, `-no-alias-deps`).
/// * `fs` - Optional [`FsPort`] for `.ocmi`/`.cmi` and sibling `.mli` lookup.
///
/// # Returns
/// Elaborated [`TypedModule`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on syntax or semantic errors.
pub fn check_bc_implementation(
    file: &Path,
    raw_source: &str,
    config: &SemaConfig,
    fs: Option<&dyn FsPort>,
) -> OlangResult<TypedModule> {
    check_bc_implementation_with_opens(file, raw_source, config, &[], fs)
}

/// Typechecks an OCaml 5.5 `.ml` unit with `olang-bc`'s 80-module `Stdlib` prelude and `-open <Mod>` modules.
///
/// Enforces sibling `<stem>.mli` signature subsumption unconditionally whenever `fs` has `<stem>.mli`.
///
/// # Arguments
/// * `file` - Source `.ml` file path.
/// * `raw_source` - UTF-8 OCaml implementation text.
/// * `config` - [`SemaConfig`] (`-I`, `-H`, `-w`, `-warn-error`, `-no-alias-deps`).
/// * `open_modules` - Ordered `-open <Module>` names implicitly opened before typechecking.
/// * `fs` - Optional [`FsPort`] for `.ocmi`/`.cmi` and sibling `.mli` lookup.
///
/// # Returns
/// Elaborated [`TypedModule`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on syntax, resolution, type, warning-error, or `.mli` mismatch errors.
pub fn check_bc_implementation_with_opens(
    file: &Path,
    raw_source: &str,
    config: &SemaConfig,
    open_modules: &[String],
    fs: Option<&dyn FsPort>,
) -> OlangResult<TypedModule> {
    let (unit, source_map) = parse_implementation_for_standard(file, raw_source, config.standard)?;
    let unit_name = module_name_from_path(file);
    let (mut arena, mut env) = cached_bc_stdlib_sema_env()?.clone();

    if let Some(fs_port) = fs {
        load_bc_include_and_hidden_dirs(config, fs_port, &mut arena, &mut env)?;
    }
    open_requested_modules(open_modules, &arena, &mut env)?;
    env.snapshot_preloaded_stdlib_stamps();
    env.set_standard(config.standard);
    let external_modules = env.root_module_sigs();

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
        warnings,
        mut mli_coercion,
    ) = {
        let mut tc = TypeChecker::new(&unit.arena, &source_map, &mut arena, &mut env, &mut symbols);
        tc.warning_filters = config.warning_filters;
        tc.alias_deps = if unit_name == "Stdlib" {
            SemaAliasDepsMode::NoAliasDeps
        } else {
            config.alias_deps
        };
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
            None,
        )
    };
    let impl_sig_id = arena.alloc_sig(SemSig::Structure(Box::new(sig_body.clone())));
    let mut final_sig_id = impl_sig_id;

    let mli_candidate = file.with_extension("mli");
    if let Some(fs_port) = fs
        && fs_port.exists(&mli_candidate)
    {
        let mli_src = fs_port.read_to_string(&mli_candidate)?;
        let (mli_unit, mli_map) =
            parse_interface_for_standard(&mli_candidate, &mli_src, config.standard)?;
        let mut mli_syms = SymbolTable::new();
        let mli_body = {
            let mut tc = TypeChecker::new(
                &mli_unit.arena,
                &mli_map,
                &mut arena,
                &mut env,
                &mut mli_syms,
            );
            tc.warning_filters = config.warning_filters;
            let b = check_sig_items(&mut tc, &mli_unit.items)?;
            let target_sig = tc.arena.alloc_sig(SemSig::Structure(Box::new(b.clone())));
            let zero_span = SourceSpan::from_ordered(ByteOffset::new(0), 0);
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

/// Loads `-H` hidden transitive `.ocmi`/`.cmi` directories and `-I` visible directories into `(arena, env)`.
///
/// # Arguments
/// * `config` - [`SemaConfig`] holding `include_dirs` and `hidden_include_dirs`.
/// * `fs_port` - [`FsPort`] implementation.
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on corrupt `.ocmi`/`.cmi` artifacts or digest conflicts.
fn load_bc_include_and_hidden_dirs(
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
    Ok(())
}

/// Extracts the [`olang_sema::types::ModuleSigBody`] of `sem` when it is a [`SemSig::Structure`].
///
/// # Arguments
/// * `sem` - Elaborated [`SemSig`].
///
/// # Returns
/// `Some(&ModuleSigBody)` for structure modules, `None` for functors.
pub(crate) const fn structure_sig_body(sem: &SemSig) -> Option<&olang_sema::types::ModuleSigBody> {
    match sem {
        SemSig::Structure(body) => Some(body),
        SemSig::Functor { .. } => None,
    }
}

/// Implicitly opens each `-open <Mod>` module signature into `env`.
///
/// # Arguments
/// * `open_modules` - Module names passed via `-open`.
/// * `arena` - Active [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if a requested `-open` module is not found.
fn open_requested_modules(
    open_modules: &[String],
    arena: &TypeArena,
    env: &mut LexicalEnv,
) -> OlangResult<()> {
    let roots = env.root_module_sigs();
    for mname in open_modules {
        let Some(&sid) = roots.get(mname) else {
            return Err(bc_err(
                "olangc",
                format!("unbound module '{mname}' in -open"),
            ));
        };
        let _ = arena
            .get_sig(sid)
            .ok()
            .and_then(structure_sig_body)
            .map(|sbody| env.open_sig_body(sbody));
    }
    Ok(())
}

/// Typechecks an OCaml 5.5 `.mli` interface unit using `olang-bc`'s 80-module `Stdlib` prelude.
///
/// # Arguments
/// * `file` - Interface `.mli` file path.
/// * `raw_source` - UTF-8 OCaml interface text.
/// * `config` - [`SemaConfig`] (`-I`, `-H`, `-w`, `-warn-error`).
/// * `open_modules` - Ordered `-open <Module>` names.
/// * `fs` - Optional [`FsPort`] for `.ocmi`/`.cmi` lookup.
///
/// # Returns
/// Elaborated interface [`TypedModule`] (`ast_unit == None`).
///
/// # Errors
/// Returns [`olang_error::OlangError`] on syntax or interface elaboration errors.
pub fn check_bc_interface_with_opens(
    file: &Path,
    raw_source: &str,
    config: &SemaConfig,
    open_modules: &[String],
    fs: Option<&dyn FsPort>,
) -> OlangResult<TypedModule> {
    let (iface_unit, source_map) = parse_interface_for_standard(file, raw_source, config.standard)?;
    let unit_name = module_name_from_path(file);
    let (mut arena, mut env) = cached_bc_stdlib_sema_env()?.clone();
    if let Some(fs_port) = fs {
        load_bc_include_and_hidden_dirs(config, fs_port, &mut arena, &mut env)?;
    }
    open_requested_modules(open_modules, &arena, &mut env)?;
    env.snapshot_preloaded_stdlib_stamps();
    env.set_standard(config.standard);
    let external_modules = env.root_module_sigs();

    let mut symbols = SymbolTable::new();
    let (sig_body, docstrings, warnings) = {
        let mut tc = TypeChecker::new(
            &iface_unit.arena,
            &source_map,
            &mut arena,
            &mut env,
            &mut symbols,
        );
        tc.warning_filters = config.warning_filters;
        let body = check_sig_items(&mut tc, &iface_unit.items)?;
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

/// Parses, type-checks, compiles, and verifies an OCaml 5.5 `.ml` source buffer into a [`BytecodeUnit`].
///
/// # Arguments
/// * `file` - Source `.ml` file path.
/// * `raw_source` - UTF-8 OCaml 5.5 source text (supporting leading `#!` shebang lines).
/// * `config` - [`SemaConfig`] (`-I` include directories).
/// * `fs` - Optional hexagonal [`FsPort`] for loading `.ocmi` interfaces and sibling `.mli` files.
///
/// # Returns
/// Verified [`BytecodeUnit`] ready for VM execution or `.ocmo` serialization.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on syntax, typechecking, lowering, or bytecode verification errors.
pub fn compile_source_to_unit(
    file: &Path,
    raw_source: &str,
    config: &SemaConfig,
    fs: Option<&dyn FsPort>,
) -> OlangResult<BytecodeUnit> {
    compile_source_to_unit_with_opens(file, raw_source, config, &[], fs)
}

/// Parses, type-checks (with `-open <Mod>` modules), compiles, and verifies an OCaml `.ml` unit.
///
/// # Arguments
/// * `file` - Source `.ml` file path.
/// * `raw_source` - UTF-8 OCaml 5.5 source text.
/// * `config` - [`SemaConfig`] (`-I`, `-H`, `-w`, `-warn-error`, `-no-alias-deps`).
/// * `open_modules` - Ordered `-open <Module>` names.
/// * `fs` - Optional [`FsPort`] for `.ocmi`/`.cmi` and sibling `.mli` lookup.
///
/// # Returns
/// Verified [`BytecodeUnit`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on syntax, semantic, lowering, or verification errors.
pub fn compile_source_to_unit_with_opens(
    file: &Path,
    raw_source: &str,
    config: &SemaConfig,
    open_modules: &[String],
    fs: Option<&dyn FsPort>,
) -> OlangResult<BytecodeUnit> {
    let typed = check_bc_implementation_with_opens(file, raw_source, config, open_modules, fs)?;
    compile_typed_module_with_opens(&typed, file, open_modules)
}

/// Compiles a pre-typechecked [`TypedModule`] into a verified [`BytecodeUnit`].
///
/// # Arguments
/// * `typed` - Decorated [`TypedModule`] produced by `olang-sema`.
/// * `source_path` - Originating `.ml` path.
///
/// # Returns
/// Verified [`BytecodeUnit`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if `typed` lacks an implementation AST or fails lowering/verification.
pub fn compile_typed_module(typed: &TypedModule, source_path: &Path) -> OlangResult<BytecodeUnit> {
    compile_typed_slice_with_opens(typed, source_path, 0, &[])
}

/// Compiles a pre-typechecked [`TypedModule`] into a verified [`BytecodeUnit`] with runtime `-open` modules.
///
/// # Arguments
/// * `typed` - Decorated [`TypedModule`] produced by `olang-sema`.
/// * `source_path` - Originating `.ml` path.
/// * `open_modules` - Ordered `-open <Mod>` modules imported at unit startup.
///
/// # Returns
/// Verified [`BytecodeUnit`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if `typed` lacks an implementation AST or fails lowering/verification.
pub fn compile_typed_module_with_opens(
    typed: &TypedModule,
    source_path: &Path,
    open_modules: &[String],
) -> OlangResult<BytecodeUnit> {
    compile_typed_slice_with_opens(typed, source_path, 0, open_modules)
}

/// Compiles top-level items `item_start_idx..` of `typed` into a verified [`BytecodeUnit`].
///
/// Used by [`crate::repl::ReplSession`] to compile only newly entered phrase items while sharing
/// prior static typing history from `typed`.
///
/// # Arguments
/// * `typed` - Decorated [`TypedModule`].
/// * `source_path` - Source path label.
/// * `item_start_idx` - Starting index into `unit.items`.
///
/// # Returns
/// Verified [`BytecodeUnit`] whose `__init` returns the final evaluated phrase value.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on missing implementation AST, lowering error, or verification failure.
pub fn compile_typed_slice(
    typed: &TypedModule,
    source_path: &Path,
    item_start_idx: usize,
) -> OlangResult<BytecodeUnit> {
    compile_typed_slice_with_opens(typed, source_path, item_start_idx, &[])
}

/// Compiles top-level items `item_start_idx..` of `typed` with optional runtime `-open` module imports.
///
/// # Arguments
/// * `typed` - Decorated [`TypedModule`].
/// * `source_path` - Source path label.
/// * `item_start_idx` - Starting index into `unit.items`.
/// * `open_modules` - Ordered `-open <Mod>` modules imported before `items_slice`.
///
/// # Returns
/// Verified [`BytecodeUnit`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on missing implementation AST, lowering error, or verification failure.
fn compile_typed_slice_with_opens(
    typed: &TypedModule,
    source_path: &Path,
    item_start_idx: usize,
    open_modules: &[String],
) -> OlangResult<BytecodeUnit> {
    let Some(ast_unit) = &typed.ast_unit else {
        return Err(bc_err(
            &source_path.display().to_string(),
            "cannot compile .mli interface without implementation body",
        ));
    };
    let canonical_signature = format_sig_body_canonical(&typed.arena, &typed.sig_body);
    let mut assumptions = typed.arena.cmi_assumptions();
    assumptions.retain(|(m, _)| m != &typed.unit_name);
    let exports = collect_unit_exports(typed);

    let mut compiler = UnitCompiler::new(source_path, typed, &ast_unit.arena, &typed.source_map);
    let items_slice = ast_unit.items.get(item_start_idx..).unwrap_or(&[]);
    compiler.compile_unit_init(items_slice, open_modules)?;
    let unit = compiler.into_unit(
        typed.unit_name.clone(),
        canonical_signature,
        assumptions,
        exports,
    );
    verify_unit(&unit)?;
    Ok(unit)
}

/// Extracts `(symbol_name, arity)` descriptors from `typed.sig_body.values`.
///
/// # Arguments
/// * `typed` - Typechecked [`TypedModule`].
///
/// # Returns
/// Deterministic sorted vector of [`BcExport`] descriptors.
fn collect_unit_exports(typed: &TypedModule) -> Vec<BcExport> {
    let mut out = Vec::with_capacity(typed.sig_body.values.len());
    for (name, entry) in &typed.sig_body.values {
        let mut arity: u16 = 0;
        let mut cur = typed.arena.peel_aliases_and_links(entry.scheme.body);
        while let Ok(Ty::Arrow { codomain, .. } | Ty::ModArrow { codomain, .. }) =
            typed.arena.get(cur)
        {
            arity = arity.saturating_add(1);
            cur = typed.arena.peel_aliases_and_links(*codomain);
        }
        out.push((name.clone(), arity));
    }
    out
}

/// Destination mode for `struct` / top-level item bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StructTarget {
    /// Top-level unit initializer storing bindings into unit globals.
    TopLevelUnit,
    /// Nested `struct ... end` merging bindings into local accumulator slot `acc_slot`.
    NestedModule(u16),
    /// Local `let module ... in` / `let class ... in` binding only in the active lexical scope.
    LocalScopeOnly,
}

/// Single-unit AST-to-bytecode lowering context.
pub(crate) struct UnitCompiler<'a> {
    /// Source file path string.
    pub(crate) source_file: String,
    /// Borrowed semantic [`TypedModule`] for labeled/optional call signature inspection.
    pub(crate) typed: &'a TypedModule,
    /// Borrowed surface [`AstArena`].
    pub(crate) arena: &'a AstArena,
    /// Borrowed [`SourceMap`] for 1-based logical line stamping.
    pub(crate) source_map: &'a SourceMap,
    /// Deduplicated constant pool.
    pub(crate) constants: Vec<BcConst>,
    /// Fast string-constant lookup cache (`string -> const_idx`).
    pub(crate) string_pool: BTreeMap<String, u32>,
    /// Completed [`BcFunction`] pool (`Some` once finalized, `None` while still on `fn_stack`).
    pub(crate) functions: Vec<Option<BcFunction>>,
    /// Active nested [`FnBuilder`] stack (`(func_id, builder)`).
    pub(crate) fn_stack: Vec<(u32, FnBuilder)>,
    /// Stack of enclosing `object ... end` / `class` bodies for `self`, `super`, and `val` access.
    obj_stack: Vec<ActiveObjScope>,
    /// Class keys (`"cls#<name>"`) taking zero value arguments (auto-instantiated by `new <name>`).
    pub(crate) zero_arg_classes: BTreeSet<String>,
    /// Local `module type S = sig ... end` exported identifier tables for runtime [`Instr::SealModule`].
    pub(crate) mod_type_exports: BTreeMap<String, Vec<String>>,
    /// Monotonic static class identifier counter for [`Instr::MakeObject`].
    pub(crate) next_class_id: u32,
}

impl<'a> UnitCompiler<'a> {
    /// Creates a new [`UnitCompiler`].
    ///
    /// # Arguments
    /// * `source_path` - Originating `.ml` file path.
    /// * `typed` - Elaborated [`TypedModule`].
    /// * `arena` - Surface [`AstArena`].
    /// * `source_map` - Logical [`SourceMap`].
    ///
    /// # Returns
    /// Initialized [`UnitCompiler`].
    fn new(
        source_path: &Path,
        typed: &'a TypedModule,
        arena: &'a AstArena,
        source_map: &'a SourceMap,
    ) -> Self {
        Self {
            source_file: source_path.display().to_string(),
            typed,
            arena,
            source_map,
            constants: Vec::new(),
            string_pool: BTreeMap::new(),
            functions: Vec::new(),
            fn_stack: Vec::new(),
            obj_stack: Vec::new(),
            zero_arg_classes: BTreeSet::new(),
            mod_type_exports: BTreeMap::new(),
            next_class_id: 1,
        }
    }

    /// Allocates a fresh static `class_id` for [`Instr::MakeObject`].
    ///
    /// # Returns
    /// Monotonic `u32` class ID.
    pub(crate) const fn fresh_class_id(&mut self) -> u32 {
        let id = self.next_class_id;
        self.next_class_id = self.next_class_id.saturating_add(1);
        id
    }

    /// Finalizes into a [`BytecodeUnit`].
    ///
    /// # Arguments
    /// * `unit_name` - Capitalized OCaml unit name.
    /// * `canonical_signature` - Canonical `.mli` signature string.
    /// * `assumptions` - Imported `.ocmi` digest assumptions.
    /// * `exports` - Exported value/arity table.
    ///
    /// # Returns
    /// Assembled [`BytecodeUnit`].
    fn into_unit(
        self,
        unit_name: String,
        canonical_signature: String,
        assumptions: Vec<(String, [u8; 32])>,
        exports: Vec<BcExport>,
    ) -> BytecodeUnit {
        let functions = self.functions.into_iter().flatten().collect();
        BytecodeUnit {
            unit_name,
            source_file: self.source_file,
            canonical_signature,
            assumptions,
            exports,
            constants: self.constants,
            functions,
        }
    }

    /// Reserves a function slot in `self.functions` and pushes a new [`FnBuilder`].
    ///
    /// # Arguments
    /// * `name` - Function name.
    /// * `arity` - Parameter count.
    /// * `line` - Initial 1-based line number.
    ///
    /// # Returns
    /// Reserved `func_id`.
    pub(crate) fn begin_function(&mut self, name: impl Into<String>, arity: u16, line: u32) -> u32 {
        let id = u32::try_from(self.functions.len()).unwrap_or(u32::MAX);
        self.functions.push(None);
        self.fn_stack.push((id, FnBuilder::new(name, arity, line)));
        id
    }

    /// Pops the top [`FnBuilder`], stores it at its reserved `func_id`, and returns its captures.
    ///
    /// # Returns
    /// Pair `(func_id, captures)`.
    pub(crate) fn end_function(&mut self) -> (u32, Vec<(String, CaptureOrigin, VarFlavor)>) {
        self.fn_stack
            .pop()
            .map_or((0, Vec::new()), |(id, builder)| {
                let captures = builder.captures.clone();
                let idx = usize::try_from(id).unwrap_or(usize::MAX);
                let _ = self
                    .functions
                    .get_mut(idx)
                    .map(|slot| *slot = Some(builder.finish()));
                (id, captures)
            })
    }

    /// Returns a mutable reference to the active [`FnBuilder`].
    ///
    /// # Returns
    /// Mutable active [`FnBuilder`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::BytecodeExecution`] if the function stack is empty.
    pub(crate) fn cur(&mut self) -> OlangResult<&mut FnBuilder> {
        self.fn_stack
            .last_mut()
            .map(|(_, b)| b)
            .ok_or(olang_error::OlangError::BytecodeExecution {
                artifact: String::new(),
                reason: String::new(),
            })
    }

    /// Updates `current_line` on the active [`FnBuilder`] from `span`.
    ///
    /// # Arguments
    /// * `span` - AST node [`SourceSpan`].
    pub(crate) fn set_span(&mut self, span: SourceSpan) {
        let loc = self.source_map.resolve_offset(span.start());
        let ln = u32::try_from(loc.line.get()).unwrap_or(1);
        let _ = self
            .fn_stack
            .last_mut()
            .map(|(_, b)| b.current_line = ln.max(1));
    }

    /// Interns a [`BcConst`] into the constant pool and returns its index.
    ///
    /// # Arguments
    /// * `c` - Constant value to intern.
    ///
    /// # Returns
    /// Constant pool index.
    pub(crate) fn add_const(&mut self, c: BcConst) -> u32 {
        if let BcConst::String(s) = &c
            && let Some(&existing) = self.string_pool.get(s)
        {
            return existing;
        }
        if let Some(pos) = self.constants.iter().position(|x| x == &c) {
            return u32::try_from(pos).unwrap_or(u32::MAX);
        }
        let idx = u32::try_from(self.constants.len()).unwrap_or(u32::MAX);
        if let BcConst::String(s) = &c {
            self.string_pool.insert(s.clone(), idx);
        }
        self.constants.push(c);
        idx
    }

    /// Interns a string constant and returns its index.
    ///
    /// # Arguments
    /// * `s` - String literal or symbol name.
    ///
    /// # Returns
    /// Constant pool index.
    pub(crate) fn add_str(&mut self, s: &str) -> u32 {
        self.add_const(BcConst::String(s.to_owned()))
    }

    /// Compiles the root `"__init"` function (`func_id == 0`) over `items`.
    ///
    /// # Arguments
    /// * `items` - Top-level structure item IDs.
    /// * `open_modules` - Ordered `-open <Mod>` modules imported before `items`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on AST lookup or lowering errors.
    fn compile_unit_init(
        &mut self,
        items: &[StructItemId],
        open_modules: &[String],
    ) -> OlangResult<()> {
        let _ = self.begin_function("__init", 0, 1);
        for m in open_modules {
            if m != &self.typed.unit_name {
                let midx = self.add_str(m);
                self.cur()?.emit(Instr::LoadGlobal(midx));
                self.cur()?.emit(Instr::OpenModule);
            }
        }
        if items.is_empty() {
            let unit_c = self.add_const(BcConst::Unit);
            self.cur()?.emit(Instr::Const(unit_c));
        } else {
            for (idx, &item_id) in items.iter().enumerate() {
                if idx > 0 {
                    self.cur()?.emit(Instr::Pop);
                }
                self.compile_struct_item(item_id, StructTarget::TopLevelUnit)?;
            }
        }
        self.cur()?.emit(Instr::Return);
        let _ = self.end_function();
        Ok(())
    }

    /// Resolves an unqualified variable `name` (checking inner locals, object instance variables,
    /// lexical upvalues, local `open`/`include` module overlays, and unit/shared globals).
    ///
    /// # Arguments
    /// * `name` - Variable or operator identifier.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the active function stack is empty.
    pub(crate) fn emit_load_var(&mut self, name: &str) -> OlangResult<()> {
        if let Some(obj_meta) = self.obj_stack.last().cloned()
            && !self.is_bound_below_fn_depth(name, obj_meta.owner_fn_depth)
        {
            if obj_meta.inst_vars.contains(name) {
                self.emit_load_var_raw("__self")?;
                let fidx = self.add_str(name);
                self.cur()?.emit(Instr::GetObjField(fidx));
                return Ok(());
            }
            if obj_meta.has_inherit && !self.is_lexically_bound(name) {
                self.emit_load_var_raw("__self")?;
                let fidx = self.add_str(name);
                self.cur()?.emit(Instr::LoadObjFieldOrGlobal(fidx));
                return Ok(());
            }
        }
        self.emit_load_var_raw(name)
    }

    /// Resolves `name` across locals, upvalues, `"__open_env"` overlays, and globals without object-field interception.
    ///
    /// # Arguments
    /// * `name` - Internal or surface identifier.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the active function stack is empty.
    pub(crate) fn emit_load_var_raw(&mut self, name: &str) -> OlangResult<()> {
        let contents_idx = self.add_str("contents");
        if let Some((slot, flavor)) = self.cur()?.lookup_local(name) {
            self.cur()?.emit(Instr::LoadLocal(slot));
            if flavor == VarFlavor::RecCell {
                self.cur()?.emit(Instr::GetField(contents_idx));
            }
            return Ok(());
        }
        let depth = self.fn_stack.len();
        if let Some((cap_idx, flavor)) = self.resolve_upvalue(depth.saturating_sub(1), name) {
            self.cur()?.emit(Instr::LoadCapture(cap_idx));
            if flavor == VarFlavor::RecCell {
                self.cur()?.emit(Instr::GetField(contents_idx));
            }
            return Ok(());
        }
        let g_idx = self.add_str(name);
        if self.is_lexically_bound("__open_env") {
            self.emit_load_var_raw("__open_env")?;
            self.cur()?.emit(Instr::LoadScopedGlobal(g_idx));
        } else {
            self.cur()?.emit(Instr::LoadGlobal(g_idx));
        }
        Ok(())
    }

    /// Checks whether `name` is bound in a function strictly deeper than `owner_fn_depth` (or in the method's own locals).
    ///
    /// # Arguments
    /// * `name` - Variable identifier.
    /// * `owner_fn_depth` - `fn_stack.len()` of the enclosing `object ... end` builder.
    ///
    /// # Returns
    /// `true` if a method parameter or inner `let` shadows an object `val`.
    fn is_bound_below_fn_depth(&self, name: &str, owner_fn_depth: usize) -> bool {
        self.fn_stack
            .get(owner_fn_depth..)
            .unwrap_or(&[])
            .iter()
            .any(|(_, b)| b.lookup_local(name).is_some())
    }

    /// Reports whether `name` is locally bound or captured from an enclosing scope (shadowing stdlib).
    ///
    /// # Arguments
    /// * `name` - Variable or operator key.
    ///
    /// # Returns
    /// `true` if `name` resolves to a local or upvalue in `self.fn_stack`.
    pub(crate) fn is_lexically_bound(&self, name: &str) -> bool {
        self.fn_stack
            .iter()
            .rev()
            .any(|(_, b)| b.lookup_local(name).is_some())
    }

    /// Recursively threads an upvalue capture for `name` into `fn_stack[stack_idx]`.
    ///
    /// # Arguments
    /// * `stack_idx` - Target index in `self.fn_stack`.
    /// * `name` - Identifier to capture.
    ///
    /// # Returns
    /// `Some((capture_index, flavor))` if `name` is defined in an enclosing function.
    fn resolve_upvalue(&mut self, stack_idx: usize, name: &str) -> Option<(u16, VarFlavor)> {
        if stack_idx == 0 {
            return None;
        }
        let cached = self.fn_stack.get(stack_idx).and_then(|(_, cur_b)| {
            cur_b
                .captures
                .iter()
                .position(|(n, _, _)| n == name)
                .and_then(|pos| cur_b.captures.get(pos).map(|(_, _, f)| (pos, *f)))
        });
        if let Some((pos, flavor)) = cached {
            return Some((u16::try_from(pos).unwrap_or(u16::MAX), flavor));
        }
        let parent_idx = stack_idx.saturating_sub(1);
        let parent_local = self
            .fn_stack
            .get(parent_idx)
            .and_then(|(_, pb)| pb.lookup_local(name));
        let (origin, flavor) = if let Some((pslot, pflavor)) = parent_local {
            (CaptureOrigin::ParentLocal(pslot), pflavor)
        } else {
            let (pcap, pflavor) = self.resolve_upvalue(parent_idx, name)?;
            (CaptureOrigin::ParentCapture(pcap), pflavor)
        };
        let cur_b = &mut self.fn_stack.get_mut(stack_idx)?.1;
        let idx = u16::try_from(cur_b.captures.len()).unwrap_or(u16::MAX);
        cur_b.captures.push((name.to_owned(), origin, flavor));
        Some((idx, flavor))
    }

    /// Emits instructions pushing captured values and constructing [`Instr::MakeClosure`] in the parent function.
    ///
    /// # Arguments
    /// * `func_id` - Compiled child function ID.
    /// * `captures` - Capture descriptors returned by [`Self::end_function`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if no parent function is active.
    pub(crate) fn emit_closure_creation(
        &mut self,
        func_id: u32,
        captures: &[(String, CaptureOrigin, VarFlavor)],
    ) -> OlangResult<()> {
        for (_, origin, _) in captures {
            match *origin {
                CaptureOrigin::ParentLocal(slot) => {
                    self.cur()?.emit(Instr::LoadLocal(slot));
                }
                CaptureOrigin::ParentCapture(cidx) => {
                    self.cur()?.emit(Instr::LoadCapture(cidx));
                }
            }
        }
        let capture_count = u16::try_from(captures.len()).unwrap_or(u16::MAX);
        self.cur()?.emit(Instr::MakeClosure {
            func_id,
            capture_count,
        });
        Ok(())
    }
}
