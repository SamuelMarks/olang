// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Interactive OCaml 5.5 toplevel evaluator (`olang-repl` / `ocaml`).
//!
//! Provides [`ReplSession`], maintaining incremental `(TypeArena, LexicalEnv, SymbolTable)` state
//! across phrases (without `O(N^2)` full-preamble re-typechecking), type-directed value rendering
//! (`<abstr>`, `{contents = ...}`, `l`/`L`/`n` integers, `<obj>`, `#print_depth`, `#print_length`,
//! `#install_printer` / `#remove_printer`), and full OCaml toplevel `#` directives (`#use`,
//! `#mod_use`, `#load`, `#load_rec`, `#require`, `#directory`, `#ppx`, `#warnings`, `#warn_error`,
//! `#show`, `#trace`, `#untrace`, `#quit`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult, warnings::WarningFilterSet};
use olang_fc1::{PpxInputOrigin, PpxSyntaxKind, expand_builtin_deriving, run_ppx_pipeline};
use olang_ports::{
    fs::FsPort,
    process::OSProcessRunner,
    tty::{PhraseReadOutcome, ReadlineOutcome, TtyReadlinePort},
};
use olang_sema::{
    SemaAliasDepsMode, TypedModule,
    checker::TypeChecker,
    cmi::{
        CompiledInterface, format_sig_body_canonical, load_include_ocmi_dirs,
        load_ocmi_module_on_demand, module_name_from_path, register_decoded_cmi,
    },
    modules::check_struct_items,
    resolve::{LexicalEnv, SymbolTable, value_name_key},
    types::{
        CtorInfo, CtorPayload, FieldInfo, ModuleSigBody, PrimTy, SemSig, SemTypeKind,
        SigModuleEntry, Ty, TypeArena, TypeId, TypeScheme, TypeVarState, builtin_stamps,
    },
    unify::{UnifyMode, is_unifiable_speculative},
};
use olang_syntax::{
    ast::{ImplementationUnit, Pattern, StructItem},
    parser::parse_implementation_with_source_map,
};
use olang_types::compiler::{PatId, StructItemId, TypeLevel, TypeVarId};

use crate::{
    bytecode::{BytecodeArtifact, BytecodeUnit, bc_err},
    compiler::compile_typed_slice,
    stdlib_bc::cached_bc_stdlib_sema_env,
    vm::{ReplGlobalMirrorMode, Vm, VmValue},
};

/// Default maximum structural nesting depth rendered by the REPL (`#print_depth`).
pub const DEFAULT_REPL_PRINT_DEPTH: usize = 100;

/// Default maximum sequence/collection length rendered by the REPL (`#print_length`).
pub const DEFAULT_REPL_PRINT_LENGTH: usize = 300;

/// Outcome of evaluating one phrase or directive in [`ReplSession`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReplOutcome {
    /// Phrase or directive succeeded, producing formatted toplevel output lines.
    Evaluated(String),
    /// User issued `#quit` to exit the interactive session.
    Quit,
}

/// Calling convention of a user printer registered via `#install_printer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InstalledPrinterKind {
    /// Arity-1 string printer `val pp : t -> string`.
    ToString,
    /// Arity-2 `Format` printer `val pp : Format.formatter -> t -> unit`.
    FormatFormatter,
}

/// Metadata for a user-installed REPL value printer (`#install_printer <path>`).
#[derive(Clone, Debug)]
struct InstalledPrinter {
    /// Qualified or unqualified value path (`"pp_t"`, `"M.pp"`).
    path: String,
    /// Quantified type variables of the printer function scheme.
    quantified_vars: Vec<TypeVarId>,
    /// Target value [`TypeId`] accepted by the printer.
    target_ty: TypeId,
    /// Printer calling convention (`t -> string` vs `Format.formatter -> t -> unit`).
    kind: InstalledPrinterKind,
}

/// Position of an item within a multi-item toplevel phrase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PhraseItemPos {
    /// Non-final item in a multi-item phrase.
    Intermediate,
    /// Final item in the phrase (`last_val` holds its evaluated result).
    Final,
}

/// Built-in stdlib and companion package names satisfied natively by the 80-unit `stdlib.ocma` VM.
const BUILTIN_REQUIRE_PACKAGES: &[&str] = &[
    "stdlib",
    "unix",
    "str",
    "threads",
    "threads.posix",
    "dynlink",
    "bigarray",
    "runtime_events",
    "seq",
    "bytes",
];

/// Stateful incremental OCaml 5.5 REPL session pairing persistent `olang-sema` state with a live [`Vm`].
#[derive(Clone, Debug)]
pub struct ReplSession {
    /// Persistent bytecode [`Vm`] holding live bindings, modules, and mutable heap cells.
    vm: Vm,
    /// Incremental semantic [`TypeArena`] persisted across phrases (`O(1)` rollback on error).
    arena: TypeArena,
    /// Incremental [`LexicalEnv`] persisted across phrases.
    env: LexicalEnv,
    /// Incremental [`SymbolTable`] persisted across phrases.
    symbols: SymbolTable,
    /// Accumulated top-level [`ModuleSigBody`] of user declarations for `#show`.
    sig_body: ModuleSigBody,
    /// Ordered `-I` / `#directory` search paths for `.ocmi`/`.cmi`, `#load`, `#require`, and `#use`.
    include_dirs: Vec<PathBuf>,
    /// Ordered `#ppx "<cmd>"` external AST rewriter commands.
    ppx_cmds: Vec<String>,
    /// Active `#warnings` / `#warn_error` warning filter configuration.
    warning_filters: WarningFilterSet,
    /// Maximum value nesting depth (`#print_depth <N>`).
    print_depth: usize,
    /// Maximum collection element count (`#print_length <N>`).
    print_length: usize,
    /// Registered custom value printers (`#install_printer` / `#remove_printer`).
    installed_printers: Vec<InstalledPrinter>,
    /// Capitalized unit names already loaded via `#load` / `#load_rec` / `#require`.
    loaded_units: BTreeSet<String>,
}

impl ReplSession {
    /// Creates a fresh [`ReplSession`] pre-seeded with the 80-unit OCaml 5.5.2 `Stdlib` environment and [`Vm`].
    ///
    /// # Returns
    /// Ready [`ReplSession`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if bootstrapping the underlying [`Vm`] fails.
    pub fn new() -> OlangResult<Self> {
        let mut vm = Vm::new()?;
        vm.set_repl_global_mirror(ReplGlobalMirrorMode::Enabled);
        let (arena, env) = cached_bc_stdlib_sema_env()?.clone();
        Ok(Self {
            vm,
            arena,
            env,
            symbols: SymbolTable::new(),
            sig_body: ModuleSigBody::default(),
            include_dirs: Vec::new(),
            ppx_cmds: Vec::new(),
            warning_filters: WarningFilterSet::default(),
            print_depth: DEFAULT_REPL_PRINT_DEPTH,
            print_length: DEFAULT_REPL_PRINT_LENGTH,
            installed_printers: Vec::new(),
            loaded_units: BTreeSet::new(),
        })
    }

    /// Appends a search directory (equivalent to `-I <dir>` or `#directory "<dir>"`).
    ///
    /// # Arguments
    /// * `dir` - Directory path to add.
    pub fn add_include_dir(&mut self, dir: impl Into<PathBuf>) {
        self.include_dirs.push(dir.into());
    }

    /// Borrows the active `-I` / `#directory` search paths.
    ///
    /// # Returns
    /// Slice of configured include directories.
    #[must_use]
    pub fn include_dirs(&self) -> &[PathBuf] {
        &self.include_dirs
    }

    /// Configures `Sys.argv` inside the underlying [`Vm`].
    ///
    /// # Arguments
    /// * `argv` - Process/script command-line argument vector.
    pub fn set_argv(&mut self, argv: Vec<String>) {
        self.vm.set_argv(argv);
    }

    /// Returns the configured `#print_depth` limit.
    ///
    /// # Returns
    /// Active maximum structural nesting depth.
    #[must_use]
    pub const fn print_depth(&self) -> usize {
        self.print_depth
    }

    /// Returns the configured `#print_length` limit.
    ///
    /// # Returns
    /// Active maximum sequence element count.
    #[must_use]
    pub const fn print_length(&self) -> usize {
        self.print_length
    }

    /// Opens a module `mod_name` into both the static incremental [`LexicalEnv`] and runtime [`Vm`] globals (`-open <Mod>`).
    ///
    /// # Arguments
    /// * `mod_name` - Capitalized module identifier (`"Printf"`, `"List"`).
    /// * `fs` - [`FsPort`] used to locate `<mod_name>.{ocmi,cmi}` in `include_dirs` if not yet loaded.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `mod_name` cannot be found in stdlib or `include_dirs`.
    pub fn add_open_module(&mut self, mod_name: &str, fs: &dyn FsPort) -> OlangResult<()> {
        let _ = load_include_ocmi_dirs(&self.include_dirs, fs, &mut self.arena, &mut self.env)?;
        let _ = load_ocmi_module_on_demand(
            mod_name,
            &self.include_dirs,
            fs,
            &mut self.arena,
            &mut self.env,
        )?;
        if !self.env.root_module_sigs().contains_key(mod_name) {
            return Err(bc_err(
                "olang-repl",
                format!("Unbound module '{mod_name}' in -open"),
            ));
        }
        let _ = self.eval_phrase(&format!("open {mod_name}"), fs)?;
        Ok(())
    }

    /// Evaluates a multi-phrase toplevel script (splitting on `;;` and `#directive` lines).
    ///
    /// Stops early if `#quit` is encountered.
    ///
    /// # Arguments
    /// * `script` - Multi-line OCaml toplevel text.
    /// * `fs` - Hexagonal [`FsPort`] used for `#use`, `#load`, and `.ocmi`/`.cmi` lookups.
    ///
    /// # Returns
    /// Combined [`ReplOutcome`] (`Quit` if `#quit` ran, else concatenated [`ReplOutcome::Evaluated`]).
    ///
    /// # Errors
    /// Returns [`OlangError`] on syntax, type, runtime, or directive I/O errors.
    pub fn eval_script(&mut self, script: &str, fs: &dyn FsPort) -> OlangResult<ReplOutcome> {
        let mut combined = String::new();
        for chunk in split_toplevel_phrases(script) {
            match self.eval_phrase(&chunk, fs)? {
                ReplOutcome::Quit => return Ok(ReplOutcome::Quit),
                ReplOutcome::Evaluated(out) => {
                    if !out.is_empty() {
                        if !combined.is_empty() && !combined.ends_with('\n') {
                            combined.push('\n');
                        }
                        combined.push_str(&out);
                    }
                }
            }
        }
        Ok(ReplOutcome::Evaluated(combined))
    }

    /// Evaluates a single toplevel phrase or `#` directive incrementally in `O(phrase_size)`.
    ///
    /// Clones `(arena, env, symbols)` and snapshots the [`Vm`] prior to evaluation so compile or
    /// runtime failures roll back cleanly without re-parsing previous declarations.
    ///
    /// # Arguments
    /// * `phrase` - OCaml expression, declaration(s), or `#directive` text.
    /// * `fs` - Hexagonal [`FsPort`].
    ///
    /// # Returns
    /// [`ReplOutcome`] containing warnings, printed stdout, trace output, and inferred signature/value lines.
    ///
    /// # Errors
    /// Returns [`OlangError`] on unknown directives, static type errors, or uncaught exceptions.
    pub fn eval_phrase(&mut self, phrase: &str, fs: &dyn FsPort) -> OlangResult<ReplOutcome> {
        let trimmed = phrase.trim().trim_end_matches(";;").trim();
        if trimmed.is_empty() {
            return Ok(ReplOutcome::Evaluated(String::new()));
        }
        if is_toplevel_directive(trimmed) {
            return self.eval_directive(trimmed, fs);
        }

        let repl_path = Path::new("<toplevel>.ml");
        let filtered_src = self.preprocess_phrase_source(repl_path, trimmed, fs)?;
        let (typed, next_env, next_symbols) =
            self.typecheck_phrase_incremental(repl_path, &filtered_src, fs)?;
        let bc_unit = compile_typed_slice(&typed, repl_path, 0)?;

        let pre_snap = self.vm.snapshot();
        let pre_stdout_len = pre_snap.stdout.len();
        let last_val = match self.vm.eval_unit_with_fs(bc_unit, fs) {
            Ok(v) => v,
            Err(err) => {
                self.vm.restore_snapshot(pre_snap);
                return Err(err);
            }
        };

        self.arena = typed.arena.clone();
        self.env = next_env;
        self.symbols = next_symbols;
        merge_sig_bodies(&mut self.sig_body, &typed.sig_body);

        let output = self.assemble_phrase_output(&typed, &last_val, pre_stdout_len);
        Ok(ReplOutcome::Evaluated(output))
    }

    /// Runs configured `#ppx` pipelines and `[@@deriving ...]` expansion on a single REPL phrase.
    ///
    /// # Arguments
    /// * `repl_path` - Logical `<toplevel>.ml` path.
    /// * `trimmed` - Trimmed phrase text without trailing `;;`.
    /// * `fs` - [`FsPort`].
    ///
    /// # Returns
    /// Preprocessed UTF-8 OCaml phrase source.
    ///
    /// # Errors
    /// Returns [`OlangError`] on `#ppx` or `[@@deriving ...]` failure.
    fn preprocess_phrase_source(
        &self,
        repl_path: &Path,
        trimmed: &str,
        fs: &dyn FsPort,
    ) -> OlangResult<String> {
        let mut src = format!("{trimmed}\n");
        if !self.ppx_cmds.is_empty() {
            src = run_ppx_pipeline(
                repl_path,
                PpxSyntaxKind::Implementation,
                &src,
                &self.ppx_cmds,
                PpxInputOrigin::PreprocessedBuffer,
                fs,
                &OSProcessRunner,
            )?;
        }
        expand_builtin_deriving(repl_path, PpxSyntaxKind::Implementation, &src, &[])
    }

    /// Type-checks `phrase_src` incrementally against cloned `(self.arena, self.env, self.symbols)`.
    ///
    /// # Arguments
    /// * `repl_path` - Logical `<toplevel>.ml` path.
    /// * `phrase_src` - Preprocessed OCaml phrase source.
    /// * `fs` - [`FsPort`] for `-I` / `#directory` `.ocmi`/`.cmi` loading.
    ///
    /// # Returns
    /// Triple `(phrase_typed_module, updated_env, updated_symbols)`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on lexical, syntax, resolution, or type errors (leaving `self` untouched).
    fn typecheck_phrase_incremental(
        &self,
        repl_path: &Path,
        phrase_src: &str,
        fs: &dyn FsPort,
    ) -> OlangResult<(TypedModule, LexicalEnv, SymbolTable)> {
        let (ast_unit, source_map) = parse_implementation_with_source_map(repl_path, phrase_src)?;
        let mut arena_work = self.arena.clone();
        let mut env_work = self.env.clone();
        let mut symbols_work = self.symbols.clone();
        let _ = load_include_ocmi_dirs(&self.include_dirs, fs, &mut arena_work, &mut env_work)?;
        let external_modules = env_work.root_module_sigs();

        let (
            phrase_sig_body,
            expr_types,
            erased_optional_args,
            pat_types,
            resolved_index_ops,
            format_gadt_ast,
            scope_snapshots,
            docstrings,
            warnings,
        ) = {
            let mut tc = TypeChecker::new(
                &ast_unit.arena,
                &source_map,
                &mut arena_work,
                &mut env_work,
                &mut symbols_work,
            );
            tc.warning_filters = self.warning_filters;
            tc.alias_deps = SemaAliasDepsMode::TrackAliasDeps;
            let body = check_struct_items(&mut tc, &ast_unit.items)?;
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
            )
        };
        let unit_sig = arena_work.alloc_sig(SemSig::Structure(Box::new(phrase_sig_body.clone())));
        let typed = TypedModule {
            unit_name: String::from("Toplevel"),
            arena: arena_work,
            unit_sig,
            sig_body: phrase_sig_body,
            external_modules,
            expr_types,
            erased_optional_args,
            pat_types,
            resolved_index_ops,
            format_gadt_ast,
            scope_snapshots,
            docstrings,
            mli_coercion: None,
            symbols: symbols_work.clone(),
            warnings,
            ast_unit: Some(ast_unit),
            source_map,
        };
        Ok((typed, env_work, symbols_work))
    }

    /// Combines emitted warnings, new `stdout`, `#trace` output, and type-directed declaration/expression summaries.
    ///
    /// # Arguments
    /// * `typed` - Elaborated phrase [`TypedModule`].
    /// * `last_val` - Final [`VmValue`] returned by the phrase.
    /// * `pre_stdout_len` - `vm.stdout().len()` prior to executing the phrase.
    ///
    /// # Returns
    /// Formatted REPL output string.
    fn assemble_phrase_output(
        &mut self,
        typed: &TypedModule,
        last_val: &VmValue,
        pre_stdout_len: usize,
    ) -> String {
        let mut output = String::new();
        for w in &typed.warnings {
            let _ = writeln!(output, "{}", w.format_line());
        }
        output.push_str(self.vm.stdout().get(pre_stdout_len..).unwrap_or(""));
        let trace_txt = self.vm.take_trace_log();
        if !trace_txt.is_empty() {
            output.push_str(&trace_txt);
        }
        let summary = self.format_phrase_items(typed, last_val);
        if !summary.is_empty() {
            if !output.is_empty() && !output.ends_with('\n') {
                output.push('\n');
            }
            output.push_str(&summary);
        }
        output
    }

    /// Formats all structure items in `typed` (`val x : ty = v`, `- : ty = v`, `type ...`, `module ...`, `class ...`).
    ///
    /// # Arguments
    /// * `typed` - Phrase [`TypedModule`].
    /// * `last_val` - Final [`VmValue`] of the phrase.
    ///
    /// # Returns
    /// Joined summary lines.
    fn format_phrase_items(&mut self, typed: &TypedModule, last_val: &VmValue) -> String {
        let mut lines = Vec::new();
        let _ = typed.ast_unit.as_ref().map(|ast_unit| {
            for (idx, &item_id) in ast_unit.items.iter().enumerate() {
                let pos = if idx.saturating_add(1) == ast_unit.items.len() {
                    PhraseItemPos::Final
                } else {
                    PhraseItemPos::Intermediate
                };
                self.describe_item(typed, ast_unit, item_id, pos, last_val, &mut lines);
            }
        });
        lines.join("\n")
    }

    /// Renders one [`StructItemId`] using its static [`TypeId`] and live [`VmValue`].
    ///
    /// # Arguments
    /// * `typed` - Typechecked [`TypedModule`].
    /// * `ast_unit` - Parsed [`ImplementationUnit`].
    /// * `item_id` - Item handle.
    /// * `pos` - Whether `item_id` is the final item in the phrase.
    /// * `last_val` - Final [`VmValue`] of the phrase.
    /// * `lines` - Output line accumulator.
    fn describe_item(
        &mut self,
        typed: &TypedModule,
        ast_unit: &ImplementationUnit,
        item_id: StructItemId,
        pos: PhraseItemPos,
        last_val: &VmValue,
        lines: &mut Vec<String>,
    ) {
        let _ = ast_unit.arena.get(item_id).map(|node| match &node.kind {
            StructItem::Eval(expr_id) => {
                let ty_opt = typed.expr_types.get(expr_id).copied();
                let ty_str = ty_opt.map_or_default(|t| typed.arena.format_type(t));
                let val_str = match pos {
                    PhraseItemPos::Final => self.format_value_with_type(ty_opt, last_val),
                    PhraseItemPos::Intermediate => String::from("()"),
                };
                lines.push(format!("- : {ty_str} = {val_str}"));
            }
            StructItem::Value { bindings, .. } => {
                let mut bound_names = Vec::new();
                for b in bindings {
                    collect_pat_var_names(&ast_unit.arena, b.pat, &mut bound_names);
                }
                for name in bound_names {
                    let entry = typed.sig_body.values.get(&name);
                    let ty_str = entry.map_or_default(|e| typed.arena.format_scheme(&e.scheme));
                    let ty_opt = entry.map(|e| e.scheme.body);
                    let live = self.vm.state().shared_globals.get(&name).cloned();
                    let val_str = live.map_or_default(|v| self.format_value_with_type(ty_opt, &v));
                    lines.push(format!("val {name} : {ty_str} = {val_str}"));
                }
            }
            StructItem::Type { decls, .. } => {
                for d in decls {
                    lines.push(format!("type {}", d.name.as_str()));
                }
            }
            StructItem::Exception(ed) => lines.push(format!("exception {}", ed.name.as_str())),
            StructItem::Module(mb) => {
                if let Some(u) = &mb.name {
                    let mname = u.as_str();
                    lines.push(format!(
                        "module {mname} : {}",
                        format_module_entry_sig(&typed.arena, &typed.sig_body, mname)
                    ));
                }
            }
            StructItem::RecModule(recs) => {
                for r in recs {
                    let mname = r.name.as_str();
                    lines.push(format!(
                        "module {mname} : {}",
                        format_module_entry_sig(&typed.arena, &typed.sig_body, mname)
                    ));
                }
            }
            StructItem::Class(decls) => {
                for cd in decls {
                    lines.push(format!("class {}", cd.name.as_str()));
                }
            }
            StructItem::External(ext) => {
                lines.push(format!("external {}", value_name_key(&ext.name)));
            }
            StructItem::ModuleType { .. }
            | StructItem::Open { .. }
            | StructItem::Include(_)
            | StructItem::TypeExt(_)
            | StructItem::ClassType(_)
            | StructItem::FloatingAttr(_)
            | StructItem::Extension { .. } => {}
        });
    }

    /// Formats `val` guided by its optional inferred [`TypeId`], `#print_depth`, `#print_length`, and custom printers.
    ///
    /// # Arguments
    /// * `ty_opt` - Inferred [`TypeId`] (`None` falls back to untyped runtime formatting).
    /// * `val` - Runtime [`VmValue`].
    ///
    /// # Returns
    /// OCaml toplevel representation string.
    fn format_value_with_type(&mut self, ty_opt: Option<TypeId>, val: &VmValue) -> String {
        let depth = self.print_depth;
        let fallback = self.vm.format_value(val);
        ty_opt.map_or(fallback, |ty_id| {
            self.format_typed_at_depth(ty_id, val, depth)
        })
    }

    /// Recursive type-directed value renderer honoring `remaining_depth`, `self.print_length`,
    /// `<abstr>` opaque types, `{contents = ...}` references, `l`/`L`/`n` integers, `<obj>`, and `#install_printer`.
    ///
    /// # Arguments
    /// * `ty_id` - Static [`TypeId`] in `self.arena`.
    /// * `val` - Runtime [`VmValue`].
    /// * `remaining_depth` - Remaining structural nesting budget.
    ///
    /// # Returns
    /// Formatted value string.
    fn format_typed_at_depth(
        &mut self,
        ty_id: TypeId,
        val: &VmValue,
        remaining_depth: usize,
    ) -> String {
        if let Some(custom) = self.try_run_installed_printer(ty_id, val) {
            return custom;
        }
        let peeled = self.arena.peel_head_type(ty_id);
        let fallback = self.vm.format_value(val);
        self.arena
            .get(peeled)
            .cloned()
            .ok()
            .map_or(fallback, |ty_node| match ty_node {
                Ty::Prim(prim) => self.format_prim_typed(prim, val),
                Ty::Arrow { .. } | Ty::ModArrow { .. } => String::from("<fun>"),
                Ty::Object(_) => String::from("<obj>"),
                Ty::Package { .. } => String::from("<module>"),
                Ty::Var(_) | Ty::Skolem(_) | Ty::Poly(_) => {
                    self.format_untyped_with_limits(val, remaining_depth)
                }
                Ty::PolyVariant(_) => self.format_poly_variant_with_limits(val, remaining_depth),
                Ty::Tuple(items) => self.format_tuple_typed(&items, val, remaining_depth),
                Ty::Constr { stamp, args, .. } => {
                    self.format_constr_typed(ty_id, stamp, &args, val, remaining_depth)
                }
            })
    }

    /// Formats a value of primitive type `prim`.
    ///
    /// # Arguments
    /// * `prim` - [`PrimTy`].
    /// * `val` - Runtime [`VmValue`].
    ///
    /// # Returns
    /// Formatted scalar or `exn` value.
    fn format_prim_typed(&self, prim: PrimTy, val: &VmValue) -> String {
        match (prim, val) {
            (PrimTy::Int32, VmValue::Int(n)) => format!("{n}l"),
            (PrimTy::Int64, VmValue::Int(n)) => format!("{n}L"),
            (PrimTy::Nativeint, VmValue::Int(n)) => format!("{n}n"),
            (
                PrimTy::Unit
                | PrimTy::Bool
                | PrimTy::Char
                | PrimTy::Int
                | PrimTy::Int32
                | PrimTy::Int64
                | PrimTy::Nativeint
                | PrimTy::Float
                | PrimTy::String
                | PrimTy::Bytes
                | PrimTy::Exn,
                _,
            ) => self.vm.format_value(val),
        }
    }

    /// Formats a tuple value guided by its element types and `remaining_depth` / `print_length`.
    ///
    /// # Arguments
    /// * `items` - Tuple element `(optional_label, TypeId)` slice.
    /// * `val` - Runtime [`VmValue`].
    /// * `remaining_depth` - Remaining depth budget.
    ///
    /// # Returns
    /// Formatted tuple string.
    fn format_tuple_typed(
        &mut self,
        items: &[(Option<olang_types::compiler::LabelIdent>, TypeId)],
        val: &VmValue,
        remaining_depth: usize,
    ) -> String {
        let VmValue::Tuple(vals) = val else {
            return self.vm.format_value(val);
        };
        if remaining_depth == 0 {
            return String::from("(...)");
        }
        let max_len = self.print_length;
        let mut parts = Vec::new();
        for (idx, ((lbl, elem_ty), elem_val)) in items.iter().zip(vals.iter()).enumerate() {
            if idx >= max_len {
                parts.push(String::from("..."));
                break;
            }
            let rendered =
                self.format_typed_at_depth(*elem_ty, elem_val, remaining_depth.saturating_sub(1));
            if let Some(l) = lbl {
                parts.push(format!("~{}:{rendered}", l.as_str()));
            } else {
                parts.push(rendered);
            }
        }
        format!("({})", parts.join(", "))
    }

    /// Formats a nominal [`Ty::Constr`] value (`<abstr>`, `'a ref`, `'a list`, `'a array`, records, variants).
    ///
    /// # Arguments
    /// * `fallback_ty` - Enclosing [`TypeId`] fallback when `args` is empty.
    /// * `stamp` - Type constructor [`olang_types::compiler::StampId`].
    /// * `args` - Applied type argument slice.
    /// * `val` - Runtime [`VmValue`].
    /// * `remaining_depth` - Remaining depth budget.
    ///
    /// # Returns
    /// Formatted value string.
    fn format_constr_typed(
        &mut self,
        fallback_ty: TypeId,
        stamp: olang_types::compiler::StampId,
        args: &[TypeId],
        val: &VmValue,
        remaining_depth: usize,
    ) -> String {
        if stamp == builtin_stamps::REF {
            let elem = args.first().copied().unwrap_or(fallback_ty);
            return self.format_ref_typed(elem, val, remaining_depth);
        }
        if stamp == builtin_stamps::LIST {
            let elem = args.first().copied().unwrap_or(fallback_ty);
            return self.format_list_typed(elem, val, remaining_depth);
        }
        if stamp == builtin_stamps::ARRAY || stamp == builtin_stamps::IARRAY {
            let elem = args.first().copied().unwrap_or(fallback_ty);
            return self.format_array_typed(elem, val, remaining_depth);
        }
        if stamp == builtin_stamps::LAZY_T {
            return self.vm.format_value(val);
        }
        match self
            .arena
            .get_type_decl(stamp)
            .cloned()
            .map(|d| (d.kind, d.param_vars))
        {
            Some((SemTypeKind::Abstract | SemTypeKind::External(_), _)) => String::from("<abstr>"),
            Some((SemTypeKind::Record(fields), pvars)) => {
                self.format_record_typed(&pvars, args, &fields, val, remaining_depth)
            }
            Some((SemTypeKind::Variant(ctors), pvars)) => {
                self.format_variant_typed(&pvars, args, &ctors, val, remaining_depth)
            }
            Some((SemTypeKind::Alias(_) | SemTypeKind::Open, _)) | None => {
                self.format_untyped_with_limits(val, remaining_depth)
            }
        }
    }

    /// Formats `'a ref` as `{contents = <inner>}` honoring `remaining_depth`.
    ///
    /// # Arguments
    /// * `inner_ty` - Element [`TypeId`].
    /// * `val` - Runtime [`VmValue`].
    /// * `remaining_depth` - Remaining depth budget.
    ///
    /// # Returns
    /// Formatted reference string.
    fn format_ref_typed(
        &mut self,
        inner_ty: TypeId,
        val: &VmValue,
        remaining_depth: usize,
    ) -> String {
        if remaining_depth == 0 {
            return String::from("{...}");
        }
        if let VmValue::Record(hid) = val
            && let Some(contents) = self
                .vm
                .heap_record(*hid)
                .and_then(|m| m.get("contents"))
                .cloned()
        {
            let inner =
                self.format_typed_at_depth(inner_ty, &contents, remaining_depth.saturating_sub(1));
            return format!("{{contents = {inner}}}");
        }
        self.vm.format_value(val)
    }

    /// Formats `'a list` as `[e1; e2; ...]` honoring `remaining_depth` and `self.print_length`.
    ///
    /// # Arguments
    /// * `elem_ty` - List element [`TypeId`].
    /// * `val` - Runtime list [`VmValue`].
    /// * `remaining_depth` - Remaining depth budget.
    ///
    /// # Returns
    /// Formatted list string.
    fn format_list_typed(
        &mut self,
        elem_ty: TypeId,
        val: &VmValue,
        remaining_depth: usize,
    ) -> String {
        if let VmValue::Variant { tag, payload: None } = val
            && tag == "[]"
        {
            return String::from("[]");
        }
        if remaining_depth == 0 {
            return String::from("[...]");
        }
        let max_len = self.print_length;
        let mut parts = Vec::new();
        let mut cur = val.clone();
        let mut count: usize = 0;
        loop {
            let VmValue::Variant { tag, payload } = cur else {
                return self.vm.format_value(val);
            };
            if tag == "[]" && payload.is_none() {
                break;
            }
            let Some(inner) = payload.filter(|_| tag == "::") else {
                return self.vm.format_value(val);
            };
            let VmValue::Tuple(pair) = *inner else {
                return self.vm.format_value(val);
            };
            let [head, tail] = pair.as_slice() else {
                return self.vm.format_value(val);
            };
            if count >= max_len {
                parts.push(String::from("..."));
                break;
            }
            let item_s =
                self.format_typed_at_depth(elem_ty, head, remaining_depth.saturating_sub(1));
            parts.push(item_s);
            count = count.saturating_add(1);
            cur = tail.clone();
        }
        format!("[{}]", parts.join("; "))
    }

    /// Formats `'a array` / `'a iarray` as `[|e1; e2; ...|]` honoring `remaining_depth` and `self.print_length`.
    ///
    /// # Arguments
    /// * `elem_ty` - Element [`TypeId`].
    /// * `val` - Runtime array [`VmValue`].
    /// * `remaining_depth` - Remaining depth budget.
    ///
    /// # Returns
    /// Formatted array string.
    fn format_array_typed(
        &mut self,
        elem_ty: TypeId,
        val: &VmValue,
        remaining_depth: usize,
    ) -> String {
        let VmValue::Array(hid) = val else {
            return self.vm.format_value(val);
        };
        let Some(elems) = self
            .vm
            .state()
            .heap
            .get(usize::try_from(hid.0).unwrap_or(usize::MAX))
            .and_then(|c| {
                if let crate::vm::HeapCell::Array(v) = c {
                    Some(v.clone())
                } else {
                    None
                }
            })
        else {
            return self.vm.format_value(val);
        };
        if elems.is_empty() {
            return String::from("[||]");
        }
        if remaining_depth == 0 {
            return String::from("[|...|]");
        }
        let max_len = self.print_length;
        let mut parts = Vec::new();
        for (idx, item) in elems.iter().enumerate() {
            if idx >= max_len {
                parts.push(String::from("..."));
                break;
            }
            let s = self.format_typed_at_depth(elem_ty, item, remaining_depth.saturating_sub(1));
            parts.push(s);
        }
        format!("[|{}|]", parts.join("; "))
    }

    /// Formats a nominal record value `{f1 = v1; ...}` using declared field order and instantiated field types.
    ///
    /// # Arguments
    /// * `param_vars` - Type declaration parameter [`TypeVarId`]s.
    /// * `args` - Applied type argument [`TypeId`]s.
    /// * `fields` - Declared [`FieldInfo`] slice.
    /// * `val` - Runtime [`VmValue`].
    /// * `remaining_depth` - Remaining depth budget.
    ///
    /// # Returns
    /// Formatted record string.
    fn format_record_typed(
        &mut self,
        param_vars: &[TypeVarId],
        args: &[TypeId],
        fields: &[FieldInfo],
        val: &VmValue,
        remaining_depth: usize,
    ) -> String {
        let VmValue::Record(hid) = val else {
            return self.vm.format_value(val);
        };
        if remaining_depth == 0 {
            return String::from("{...}");
        }
        let map = self.vm.heap_record(*hid).cloned().unwrap_or_default();
        let subst = build_param_subst(param_vars, args);
        let max_len = self.print_length;
        let mut parts = Vec::new();
        for (idx, finfo) in fields.iter().enumerate() {
            if idx >= max_len {
                parts.push(String::from("..."));
                break;
            }
            if let Some(fval) = map.get(&finfo.name) {
                let fty = self.instantiate_with_subst(finfo.field_ty, &subst);
                let rendered =
                    self.format_typed_at_depth(fty, fval, remaining_depth.saturating_sub(1));
                parts.push(format!("{} = {rendered}", finfo.name));
            }
        }
        format!("{{{}}}", parts.join("; "))
    }

    /// Formats a nominal algebraic variant value `Tag ...` using instantiated constructor payload types.
    ///
    /// # Arguments
    /// * `param_vars` - Type declaration parameter [`TypeVarId`]s.
    /// * `args` - Applied type argument [`TypeId`]s.
    /// * `ctors` - Declared [`CtorInfo`] slice.
    /// * `val` - Runtime [`VmValue`].
    /// * `remaining_depth` - Remaining depth budget.
    ///
    /// # Returns
    /// Formatted variant string.
    fn format_variant_typed(
        &mut self,
        param_vars: &[TypeVarId],
        args: &[TypeId],
        ctors: &[CtorInfo],
        val: &VmValue,
        remaining_depth: usize,
    ) -> String {
        let VmValue::Variant { tag, payload } = val else {
            return self.vm.format_value(val);
        };
        let Some(pay) = payload.as_deref() else {
            return tag.clone();
        };
        if remaining_depth == 0 {
            return format!("{tag} ...");
        }
        let subst = build_param_subst(param_vars, args);
        if let Some(cinfo) = ctors.iter().find(|c| &c.name == tag) {
            match &cinfo.payload {
                CtorPayload::Nullary => return tag.clone(),
                CtorPayload::Tuple(ptys) => {
                    if let [single_ty] = ptys.as_slice() {
                        let ity = self.instantiate_with_subst(*single_ty, &subst);
                        let inner =
                            self.format_typed_at_depth(ity, pay, remaining_depth.saturating_sub(1));
                        return wrap_ctor_arg(tag, &inner);
                    }
                    let labeled: Vec<(Option<olang_types::compiler::LabelIdent>, TypeId)> = ptys
                        .iter()
                        .map(|&t| (None, self.instantiate_with_subst(t, &subst)))
                        .collect();
                    let tup =
                        self.format_tuple_typed(&labeled, pay, remaining_depth.saturating_sub(1));
                    return format!("{tag} {tup}");
                }
                CtorPayload::InlineRecord(rfields) => {
                    let rec = self.format_record_typed(
                        param_vars,
                        args,
                        rfields,
                        pay,
                        remaining_depth.saturating_sub(1),
                    );
                    return format!("{tag} {rec}");
                }
            }
        }
        self.format_untyped_with_limits(val, remaining_depth)
    }

    /// Formats a polymorphic variant value `` `Tag ... `` honoring `remaining_depth`.
    ///
    /// # Arguments
    /// * `val` - Runtime [`VmValue`].
    /// * `remaining_depth` - Remaining depth budget.
    ///
    /// # Returns
    /// Formatted polymorphic variant string.
    fn format_poly_variant_with_limits(&self, val: &VmValue, remaining_depth: usize) -> String {
        if let VmValue::Variant {
            tag,
            payload: Some(inner),
        } = val
        {
            if remaining_depth == 0 {
                return format!("{tag} ...");
            }
            let arg = self.format_untyped_with_limits(inner, remaining_depth.saturating_sub(1));
            return wrap_ctor_arg(tag, &arg);
        }
        self.vm.format_value(val)
    }

    /// Depth- and length-bounded fallback formatter when a type variable `'a` is uninstantiated.
    ///
    /// # Arguments
    /// * `val` - Runtime [`VmValue`].
    /// * `remaining_depth` - Remaining depth budget.
    ///
    /// # Returns
    /// Formatted runtime value string.
    fn format_untyped_with_limits(&self, val: &VmValue, remaining_depth: usize) -> String {
        match val {
            VmValue::Tuple(items) => {
                if remaining_depth == 0 {
                    return String::from("(...)");
                }
                let mut parts = Vec::new();
                for (i, v) in items.iter().enumerate() {
                    if i >= self.print_length {
                        parts.push(String::from("..."));
                        break;
                    }
                    parts.push(
                        self.format_untyped_with_limits(v, remaining_depth.saturating_sub(1)),
                    );
                }
                format!("({})", parts.join(", "))
            }
            VmValue::Variant {
                tag,
                payload: Some(p),
            } if tag != "::" && tag != "[]" => {
                if remaining_depth == 0 {
                    return format!("{tag} ...");
                }
                let inner = self.format_untyped_with_limits(p, remaining_depth.saturating_sub(1));
                wrap_ctor_arg(tag, &inner)
            }
            VmValue::Unit
            | VmValue::Bool(_)
            | VmValue::Int(_)
            | VmValue::Int32(_)
            | VmValue::Int64(_)
            | VmValue::Nativeint(_)
            | VmValue::Float(_)
            | VmValue::Char(_)
            | VmValue::String(_)
            | VmValue::Variant { .. }
            | VmValue::ExtCtor { .. }
            | VmValue::ExtVariant { .. }
            | VmValue::Record(_)
            | VmValue::Array(_)
            | VmValue::Bytes(_)
            | VmValue::Lazy(_)
            | VmValue::Continuation(_)
            | VmValue::ShallowCont(_)
            | VmValue::Object { .. }
            | VmValue::Closure { .. }
            | VmValue::Builtin { .. }
            | VmValue::PrintfAccum { .. }
            | VmValue::Module(_) => self.vm.format_value(val),
        }
    }

    /// Substitutes `subst` into `ty` inside `self.arena` (returning `ty` unchanged when `subst` is empty).
    ///
    /// # Arguments
    /// * `ty` - Target [`TypeId`].
    /// * `subst` - Type variable mapping.
    ///
    /// # Returns
    /// Substituted [`TypeId`].
    fn instantiate_with_subst(
        &mut self,
        ty: TypeId,
        subst: &BTreeMap<TypeVarId, TypeId>,
    ) -> TypeId {
        if subst.is_empty() {
            return ty;
        }
        let mut pm = BTreeMap::new();
        let mut om = BTreeMap::new();
        self.arena
            .substitute_vars(ty, subst, &mut pm, &mut om)
            .unwrap_or(ty)
    }

    /// Checks user printers registered via `#install_printer` (newest-first) and invokes the first matching printer.
    ///
    /// # Arguments
    /// * `actual_ty` - Inferred [`TypeId`] of `val`.
    /// * `val` - Runtime [`VmValue`] to print.
    ///
    /// # Returns
    /// `Some(formatted)` if a matching custom printer succeeded, `None` otherwise.
    fn try_run_installed_printer(&mut self, actual_ty: TypeId, val: &VmValue) -> Option<String> {
        if self.installed_printers.is_empty() {
            return None;
        }
        let peeled_actual = self.arena.peel_aliases_and_links(actual_ty);
        if let Ok(Ty::Var(v)) = self.arena.get(peeled_actual)
            && matches!(self.arena.var_state(*v), Ok(TypeVarState::Unbound { .. }))
        {
            return None;
        }
        let mut matched: Option<(String, InstalledPrinterKind)> = None;
        for printer in self.installed_printers.iter().rev() {
            let mut scratch = self.arena.clone();
            let mut subst = BTreeMap::new();
            for &qv in &printer.quantified_vars {
                let (_, fresh_ty) = scratch.fresh_var(TypeLevel::ROOT);
                subst.insert(qv, fresh_ty);
            }
            let mut pm = BTreeMap::new();
            let mut om = BTreeMap::new();
            let target = scratch
                .substitute_vars(printer.target_ty, &subst, &mut pm, &mut om)
                .unwrap_or(printer.target_ty);
            if is_unifiable_speculative(&mut scratch, actual_ty, target, UnifyMode::Standard) {
                matched = Some((printer.path.clone(), printer.kind));
                break;
            }
        }
        let (path, kind) = matched?;
        let fn_val = self.lookup_runtime_path(&path)?;
        let saved_snap = self.vm.snapshot();
        let rendered = match kind {
            InstalledPrinterKind::ToString => {
                match self.vm.invoke_callable_value(fn_val, vec![val.clone()]) {
                    Ok(VmValue::String(s)) => Some(s),
                    _ => None,
                }
            }
            InstalledPrinterKind::FormatFormatter => {
                let _ = self.vm.take_str_formatter();
                match self
                    .vm
                    .invoke_callable_value(fn_val, vec![VmValue::Int(-3), val.clone()])
                {
                    Ok(_) => Some(self.vm.take_str_formatter()),
                    Err(_) => None,
                }
            }
        };
        if rendered.is_none() {
            self.vm.restore_snapshot(saved_snap);
        }
        rendered
    }

    /// Resolves a possibly module-qualified value path (`"pp"`, `"M.N.pp"`) in `self.vm.state().shared_globals`.
    ///
    /// # Arguments
    /// * `path` - Value identifier or dotted module path.
    ///
    /// # Returns
    /// `Some(VmValue)` if bound.
    fn lookup_runtime_path(&self, path: &str) -> Option<VmValue> {
        let mut parts = path.split('.');
        let head = parts.next()?.trim();
        let mut cur = self.vm.state().shared_globals.get(head)?.clone();
        for seg in parts {
            let VmValue::Module(m) = cur else {
                return None;
            };
            cur = m.get(seg.trim())?.clone();
        }
        Some(cur)
    }

    /// Dispatches a toplevel `#` directive.
    ///
    /// # Arguments
    /// * `directive_line` - Trimmed directive without trailing `;;`.
    /// * `fs` - Hexagonal [`FsPort`].
    ///
    /// # Returns
    /// [`ReplOutcome`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on malformed arguments, missing files, or unknown directives.
    fn eval_directive(
        &mut self,
        directive_line: &str,
        fs: &dyn FsPort,
    ) -> OlangResult<ReplOutcome> {
        let without_hash = directive_line.strip_prefix('#').unwrap_or(directive_line);
        let mut parts = without_hash.split_whitespace();
        let cmd = parts.next().unwrap_or("");
        let raw_arg = without_hash.strip_prefix(cmd).unwrap_or("").trim();

        match cmd {
            "quit" => Ok(ReplOutcome::Quit),
            "directory" => {
                let dir = parse_quoted_directive_arg("#directory", raw_arg)?;
                self.add_include_dir(dir);
                Ok(ReplOutcome::Evaluated(String::new()))
            }
            "use" => {
                let target = parse_quoted_directive_arg("#use", raw_arg)?;
                let resolved = self.resolve_search_file(Path::new(&target), fs);
                let src = fs.read_to_string(&resolved)?;
                self.eval_script(&src, fs)
            }
            "mod_use" => self.exec_mod_use_directive(raw_arg, fs),
            "load" => {
                let target = parse_quoted_directive_arg("#load", raw_arg)?;
                let resolved = self.resolve_search_file(Path::new(&target), fs);
                let bytes = fs.read_bytes(&resolved)?;
                let artifact = BytecodeArtifact::decode_bytes(&resolved, &bytes)?;
                self.load_bytecode_units(artifact.into_units())?;
                Ok(ReplOutcome::Evaluated(String::new()))
            }
            "load_rec" => {
                let target = parse_quoted_directive_arg("#load_rec", raw_arg)?;
                let resolved = self.resolve_search_file(Path::new(&target), fs);
                let mut visiting = BTreeSet::new();
                self.load_bytecode_recursive(&resolved, fs, &mut visiting)?;
                Ok(ReplOutcome::Evaluated(String::new()))
            }
            "require" => self.exec_require_directive(raw_arg, fs),
            "ppx" => {
                let ppx_cmd = parse_quoted_directive_arg("#ppx", raw_arg)?;
                self.ppx_cmds.push(ppx_cmd);
                Ok(ReplOutcome::Evaluated(String::new()))
            }
            _ => self.eval_config_or_inspect_directive(cmd, raw_arg, fs),
        }
    }

    /// Dispatches configuration, printer, trace, and `#show` directives (`#warnings`, `#warn_error`,
    /// `#print_depth`, `#print_length`, `#install_printer`, `#remove_printer`, `#show`, `#trace`, `#untrace`).
    ///
    /// # Arguments
    /// * `cmd` - Directive keyword without leading `#`.
    /// * `raw_arg` - Trimmed argument text.
    /// * `fs` - [`FsPort`].
    ///
    /// # Returns
    /// [`ReplOutcome`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid directive arguments or unknown directive name.
    fn eval_config_or_inspect_directive(
        &mut self,
        cmd: &str,
        raw_arg: &str,
        fs: &dyn FsPort,
    ) -> OlangResult<ReplOutcome> {
        match cmd {
            "warnings" => {
                let spec = parse_quoted_directive_arg("#warnings", raw_arg)?;
                self.warning_filters.apply_warning_spec(&spec)?;
                Ok(ReplOutcome::Evaluated(String::new()))
            }
            "warn_error" => {
                let spec = parse_quoted_directive_arg("#warn_error", raw_arg)?;
                self.warning_filters.apply_warn_error_spec(&spec)?;
                Ok(ReplOutcome::Evaluated(String::new()))
            }
            "print_depth" => {
                self.print_depth = parse_usize_directive_arg("#print_depth", raw_arg)?;
                Ok(ReplOutcome::Evaluated(String::new()))
            }
            "print_length" => {
                self.print_length = parse_usize_directive_arg("#print_length", raw_arg)?;
                Ok(ReplOutcome::Evaluated(String::new()))
            }
            "install_printer" => self.exec_install_printer(raw_arg, fs),
            "remove_printer" => self.exec_remove_printer(raw_arg),
            "show" | "show_val" | "show_type" | "show_module" => {
                if raw_arg.is_empty() {
                    return Err(OlangError::CliUsage {
                        tool: "olang-repl",
                        message: String::from("#show requires an identifier"),
                    });
                }
                let shown = self.inspect_show_symbol(raw_arg, fs)?;
                Ok(ReplOutcome::Evaluated(shown))
            }
            "trace" => {
                if raw_arg.is_empty() {
                    return Err(OlangError::CliUsage {
                        tool: "olang-repl",
                        message: String::from("#trace requires a function name"),
                    });
                }
                self.vm.trace_function(raw_arg);
                Ok(ReplOutcome::Evaluated(format!("{raw_arg} is now traced.")))
            }
            "untrace" => {
                if raw_arg.is_empty() {
                    return Err(OlangError::CliUsage {
                        tool: "olang-repl",
                        message: String::from("#untrace requires a function name"),
                    });
                }
                let _ = self.vm.untrace_function(raw_arg);
                Ok(ReplOutcome::Evaluated(format!(
                    "{raw_arg} is no longer traced."
                )))
            }
            _ => Err(OlangError::CliUsage {
                tool: "olang-repl",
                message: format!("unknown toplevel directive '#{cmd}'"),
            }),
        }
    }

    /// Executes `#mod_use "<file.ml>"`, wrapping `<file.ml>` (and optional sibling `<file.mli>`) as `module <CapStem>`.
    ///
    /// # Arguments
    /// * `raw_arg` - Quoted path argument.
    /// * `fs` - [`FsPort`].
    ///
    /// # Returns
    /// [`ReplOutcome`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on missing file or module evaluation error.
    fn exec_mod_use_directive(
        &mut self,
        raw_arg: &str,
        fs: &dyn FsPort,
    ) -> OlangResult<ReplOutcome> {
        let target = parse_quoted_directive_arg("#mod_use", raw_arg)?;
        let resolved = self.resolve_search_file(Path::new(&target), fs);
        let src = fs.read_to_string(&resolved)?;
        let mod_name = module_name_from_path(&resolved);
        let mli_path = resolved.with_extension("mli");
        let wrapped = if fs.exists(&mli_path) {
            let mli_src = fs.read_to_string(&mli_path)?;
            format!("module {mod_name} : sig\n{mli_src}\nend = struct\n{src}\nend")
        } else {
            format!("module {mod_name} = struct\n{src}\nend")
        };
        self.eval_phrase(&wrapped, fs)
    }

    /// Executes `#require "<pkg_or_cma>"`, accepting built-in stdlib companion packages or `.cma`/`.ocma`/`.cmo`/`.ocmo` archives.
    ///
    /// # Arguments
    /// * `raw_arg` - Quoted package or archive name.
    /// * `fs` - [`FsPort`].
    ///
    /// # Returns
    /// [`ReplOutcome`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if the requested package or archive cannot be found.
    fn exec_require_directive(
        &mut self,
        raw_arg: &str,
        fs: &dyn FsPort,
    ) -> OlangResult<ReplOutcome> {
        let pkg = parse_quoted_directive_arg("#require", raw_arg)?;
        if BUILTIN_REQUIRE_PACKAGES.contains(&pkg.as_str()) {
            return Ok(ReplOutcome::Evaluated(String::new()));
        }
        let mut candidates = vec![
            PathBuf::from(&pkg),
            PathBuf::from(format!("{pkg}.ocma")),
            PathBuf::from(format!("{pkg}.cma")),
            PathBuf::from(format!("{pkg}.ocmo")),
            PathBuf::from(format!("{pkg}.cmo")),
        ];
        for dir in &self.include_dirs {
            let pkg_dir = dir.join(&pkg);
            candidates.push(pkg_dir.join(format!("{pkg}.ocma")));
            candidates.push(pkg_dir.join(format!("{pkg}.cma")));
            candidates.push(pkg_dir.join(format!("{pkg}.ocmo")));
            candidates.push(pkg_dir.join(format!("{pkg}.cmo")));
        }
        for cand in candidates {
            let resolved = self.resolve_search_file(&cand, fs);
            if fs.exists(&resolved) {
                if let Some(parent) = resolved.parent().filter(|p| !p.as_os_str().is_empty())
                    && !self.include_dirs.iter().any(|d| d == parent)
                {
                    self.include_dirs.push(parent.to_path_buf());
                }
                let mut visiting = BTreeSet::new();
                self.load_bytecode_recursive(&resolved, fs, &mut visiting)?;
                return Ok(ReplOutcome::Evaluated(String::new()));
            }
        }
        Err(bc_err(
            "olang-repl",
            format!("No such package or bytecode archive '{pkg}'"),
        ))
    }

    /// Recursively loads `<path>` and any unloaded `.ocmo`/`.cmo` dependency units referenced in `assumptions`.
    ///
    /// # Arguments
    /// * `path` - Target `.ocmo`, `.cmo`, `.ocma`, or `.cma` path.
    /// * `fs` - [`FsPort`].
    /// * `visiting` - Cycle-prevention set of canonical module names currently being loaded.
    ///
    /// # Errors
    /// Returns [`OlangError`] on I/O, decode, or unit initialization failure.
    fn load_bytecode_recursive(
        &mut self,
        path: &Path,
        fs: &dyn FsPort,
        visiting: &mut BTreeSet<String>,
    ) -> OlangResult<()> {
        let bytes = fs.read_bytes(path)?;
        let units = BytecodeArtifact::decode_bytes(path, &bytes)?.into_units();
        let parent_dir = path.parent().filter(|p| !p.as_os_str().is_empty());
        let batch_names: BTreeSet<String> = units.iter().map(|u| u.unit_name.clone()).collect();

        for unit in &units {
            for (dep_mod, _) in &unit.assumptions {
                if self.loaded_units.contains(dep_mod)
                    || batch_names.contains(dep_mod)
                    || self.vm.state().shared_globals.contains_key(dep_mod)
                    || !visiting.insert(dep_mod.clone())
                {
                    continue;
                }
                if let Some(dep_path) = self.find_dependency_object(dep_mod, parent_dir, fs) {
                    self.load_bytecode_recursive(&dep_path, fs, visiting)?;
                }
            }
        }
        let pending: Vec<BytecodeUnit> = units
            .into_iter()
            .filter(|u| !self.loaded_units.contains(&u.unit_name))
            .collect();
        self.load_bytecode_units(pending)
    }

    /// Searches `extra_dir` and `self.include_dirs` for `<dep_mod>.{ocmo,cmo}`.
    ///
    /// # Arguments
    /// * `dep_mod` - Capitalized dependency module name.
    /// * `extra_dir` - Optional directory containing the importing artifact.
    /// * `fs` - [`FsPort`].
    ///
    /// # Returns
    /// `Some(PathBuf)` if a matching bytecode object file exists on `fs`.
    fn find_dependency_object(
        &self,
        dep_mod: &str,
        extra_dir: Option<&Path>,
        fs: &dyn FsPort,
    ) -> Option<PathBuf> {
        let lower = dep_mod.to_ascii_lowercase();
        let mut uncap = String::with_capacity(dep_mod.len());
        for (i, ch) in dep_mod.chars().enumerate() {
            uncap.push(if i == 0 { ch.to_ascii_lowercase() } else { ch });
        }
        let names = [
            format!("{uncap}.ocmo"),
            format!("{uncap}.cmo"),
            format!("{lower}.ocmo"),
            format!("{lower}.cmo"),
            format!("{dep_mod}.ocmo"),
            format!("{dep_mod}.cmo"),
        ];
        for fname in &names {
            if let Some(ed) = extra_dir {
                let p = ed.join(fname);
                if fs.exists(&p) {
                    return Some(p);
                }
            }
            let resolved = self.resolve_search_file(Path::new(fname), fs);
            if fs.exists(&resolved) {
                return Some(resolved);
            }
        }
        None
    }

    /// Validates and registers a custom printer via `#install_printer <path>`.
    ///
    /// Accepts either `val <path> : 'a ... -> string` (1-argument string printer) or
    /// `val <path> : Format.formatter -> 'a -> unit` (2-argument `Format` printer).
    ///
    /// # Arguments
    /// * `raw_arg` - Printer value path.
    /// * `fs` - [`FsPort`].
    ///
    /// # Returns
    /// [`ReplOutcome`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `raw_arg` is empty, unbound, or does not have a valid printer signature.
    fn exec_install_printer(&mut self, raw_arg: &str, fs: &dyn FsPort) -> OlangResult<ReplOutcome> {
        let path = raw_arg.trim();
        if path.is_empty() {
            return Err(OlangError::CliUsage {
                tool: "olang-repl",
                message: String::from("#install_printer requires a function path"),
            });
        }
        let probe_src = format!("let __printer_probe = {path}\n");
        let (typed, _, _) =
            self.typecheck_phrase_incremental(Path::new("<printer>.ml"), &probe_src, fs)?;
        let ve = typed
            .sig_body
            .values
            .get("__printer_probe")
            .cloned()
            .ok_or(OlangError::CliUsage {
                tool: "olang-repl",
                message: String::new(),
            })?;
        let (target_ty, kind) = classify_printer_signature(&typed.arena, &ve.scheme)?;
        self.arena = typed.arena;
        self.installed_printers.retain(|p| p.path != path);
        self.installed_printers.push(InstalledPrinter {
            path: path.to_owned(),
            quantified_vars: ve.scheme.vars,
            target_ty,
            kind,
        });
        Ok(ReplOutcome::Evaluated(String::new()))
    }

    /// Removes a previously installed custom printer via `#remove_printer <path>`.
    ///
    /// # Arguments
    /// * `raw_arg` - Printer value path.
    ///
    /// # Returns
    /// [`ReplOutcome`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `raw_arg` is empty or not currently installed.
    fn exec_remove_printer(&mut self, raw_arg: &str) -> OlangResult<ReplOutcome> {
        let path = raw_arg.trim();
        if path.is_empty() {
            return Err(OlangError::CliUsage {
                tool: "olang-repl",
                message: String::from("#remove_printer requires a function path"),
            });
        }
        let before = self.installed_printers.len();
        self.installed_printers.retain(|p| p.path != path);
        if self.installed_printers.len() == before {
            return Err(bc_err(
                "olang-repl",
                format!("No printer named '{path}' is currently installed"),
            ));
        }
        Ok(ReplOutcome::Evaluated(String::new()))
    }

    /// Loads compiled [`BytecodeUnit`]s into both the incremental `(arena, env, sig_body)` and live [`Vm`].
    ///
    /// # Arguments
    /// * `units` - Ordered [`BytecodeUnit`]s from `#load` / `#load_rec` / `#require`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if initializing a unit in the [`Vm`] or elaborating its signature fails.
    fn load_bytecode_units(&mut self, units: Vec<BytecodeUnit>) -> OlangResult<()> {
        self.vm
            .set_repl_global_mirror(ReplGlobalMirrorMode::Disabled);
        for unit in units {
            let mod_name = unit.unit_name.clone();
            let canon_sig = unit.canonical_signature.clone();
            let pre_snap = self.vm.snapshot();
            if let Err(err) = self.vm.eval_unit(unit) {
                self.vm.restore_snapshot(pre_snap);
                self.vm
                    .set_repl_global_mirror(ReplGlobalMirrorMode::Enabled);
                return Err(err);
            }
            let cmi = CompiledInterface {
                module_name: mod_name.clone(),
                canonical_signature: canon_sig,
            };
            let cmi_path = PathBuf::from(format!("{}.ocmi", mod_name.to_ascii_lowercase()));
            register_decoded_cmi(&cmi_path, &cmi, &mut self.arena, &mut self.env)?;
            let mstamp = self.arena.fresh_stamp();
            let _ = self
                .env
                .root_module_sigs()
                .get(&mod_name)
                .copied()
                .map(|sid| {
                    self.sig_body.modules.insert(
                        mod_name.clone(),
                        SigModuleEntry {
                            stamp: mstamp,
                            sig_id: sid,
                        },
                    )
                });
            self.loaded_units.insert(mod_name);
        }
        self.vm
            .set_repl_global_mirror(ReplGlobalMirrorMode::Enabled);
        Ok(())
    }

    /// Resolves `rel` against direct filesystem presence or `self.include_dirs`.
    ///
    /// # Arguments
    /// * `rel` - Requested relative or absolute path.
    /// * `fs` - [`FsPort`].
    ///
    /// # Returns
    /// Matching [`PathBuf`] (or `rel.to_path_buf()` so subsequent `fs.read_*` reports a standard `Io` error).
    fn resolve_search_file(&self, rel: &Path, fs: &dyn FsPort) -> PathBuf {
        if fs.exists(rel) {
            return rel.to_path_buf();
        }
        for dir in &self.include_dirs {
            let candidate = dir.join(rel);
            if fs.exists(&candidate) {
                return candidate;
            }
        }
        rel.to_path_buf()
    }

    /// Implements `#show <ident>` directly against incremental `(self.arena, self.env, self.sig_body)`.
    ///
    /// # Arguments
    /// * `ident` - Unqualified or module-qualified symbol name.
    /// * `fs` - [`FsPort`] for `-I` `.ocmi`/`.cmi` resolution.
    ///
    /// # Returns
    /// Canonical OCaml signature line(s) for `ident`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `ident` is unbound in all namespaces.
    fn inspect_show_symbol(&self, ident: &str, fs: &dyn FsPort) -> OlangResult<String> {
        let mut arena_q = self.arena.clone();
        let mut env_q = self.env.clone();
        let _ = load_include_ocmi_dirs(&self.include_dirs, fs, &mut arena_q, &mut env_q)?;

        let mut results = Vec::new();
        if let Some(ve) = self.sig_body.values.get(ident) {
            results.push(format!(
                "val {ident} : {}",
                arena_q.format_scheme(&ve.scheme)
            ));
        }
        if let Some(&stamp) = self.sig_body.types.get(ident) {
            let disp = arena_q
                .get_type_decl(stamp)
                .map_or(ident, |td| td.display_name.as_str());
            results.push(format!("type {disp}"));
        }
        if self.sig_body.modules.contains_key(ident) {
            results.push(format!(
                "module {ident} : {}",
                format_module_entry_sig(&arena_q, &self.sig_body, ident)
            ));
        } else if let Some(&ext_sig) = env_q.root_module_sigs().get(ident) {
            results.push(format!(
                "module {ident} : {}",
                format_sem_sig_id(&arena_q, ext_sig)
            ));
        }
        if let Some(cinfo) = self.sig_body.classes.get(ident) {
            results.push(format!("class {} : ...", cinfo.name));
        }
        if results.is_empty() {
            let probe = format!("let __show_probe = {ident}\n");
            let probed_ty = self
                .typecheck_phrase_incremental(Path::new("<show_probe>.ml"), &probe, fs)
                .ok()
                .and_then(|(probed, _, _)| {
                    probed
                        .sig_body
                        .values
                        .get("__show_probe")
                        .map(|ve| probed.arena.format_scheme(&ve.scheme))
                });
            if let Some(ty_s) = probed_ty {
                results.push(format!("val {ident} : {ty_s}"));
            }
        }
        if results.is_empty() {
            return Err(bc_err("olang-repl", format!("Unknown element '{ident}'")));
        }
        Ok(results.join("\n"))
    }
}

/// Validates that `scheme` has signature `t -> string` or `Format.formatter -> t -> unit`.
///
/// # Arguments
/// * `arena` - [`TypeArena`] owning `scheme`.
/// * `scheme` - Inferred [`TypeScheme`] of the candidate printer function.
///
/// # Returns
/// Pair `(target_ty, InstalledPrinterKind)`.
///
/// # Errors
/// Returns [`OlangError`] if `scheme` is not a valid 1- or 2-argument printer function.
fn classify_printer_signature(
    arena: &TypeArena,
    scheme: &TypeScheme,
) -> OlangResult<(TypeId, InstalledPrinterKind)> {
    let root = arena.peel_head_type(scheme.body);
    let Ok(Ty::Arrow {
        domain: d1,
        codomain: c1,
        ..
    }) = arena.get(root)
    else {
        return Err(bc_err(
            "olang-repl",
            "#install_printer expects a function of type (t -> string) or (Format.formatter -> t -> unit)",
        ));
    };
    let c1_head = arena.peel_head_type(*c1);
    if matches!(arena.get(c1_head), Ok(Ty::Prim(PrimTy::String))) {
        return Ok((*d1, InstalledPrinterKind::ToString));
    }
    if let Ok(Ty::Arrow {
        domain: d2,
        codomain: c2,
        ..
    }) = arena.get(c1_head)
    {
        let c2_head = arena.peel_head_type(*c2);
        if matches!(arena.get(c2_head), Ok(Ty::Prim(PrimTy::Unit))) {
            return Ok((*d2, InstalledPrinterKind::FormatFormatter));
        }
    }
    Err(bc_err(
        "olang-repl",
        "#install_printer expects (t -> string) or (Format.formatter -> t -> unit)",
    ))
}

/// Builds a `TypeVarId -> TypeId` parameter substitution map from `(param_vars, args)`.
///
/// # Arguments
/// * `param_vars` - Declared formal [`TypeVarId`] slice.
/// * `args` - Applied [`TypeId`] argument slice.
///
/// # Returns
/// Parameter substitution map.
fn build_param_subst(param_vars: &[TypeVarId], args: &[TypeId]) -> BTreeMap<TypeVarId, TypeId> {
    let mut subst = BTreeMap::new();
    for (&pv, &at) in param_vars.iter().zip(args.iter()) {
        subst.insert(pv, at);
    }
    subst
}

/// Formats `Tag arg` or `Tag (complex arg)` following OCaml toplevel parenthesization rules.
///
/// # Arguments
/// * `tag` - Constructor tag (`"Some"`, ``"`Pair"``).
/// * `arg` - Rendered payload argument string.
///
/// # Returns
/// Parenthesized or direct constructor application string.
fn wrap_ctor_arg(tag: &str, arg: &str) -> String {
    let is_delimited = matches!(
        (arg.as_bytes().first(), arg.as_bytes().last()),
        (Some(b'('), Some(b')'))
            | (Some(b'['), Some(b']'))
            | (Some(b'{'), Some(b'}'))
            | (Some(b'"'), Some(b'"'))
    );
    if arg.contains(' ') && !is_delimited {
        format!("{tag} ({arg})")
    } else {
        format!("{tag} {arg}")
    }
}

/// Merges exported bindings from a newly evaluated phrase `src` into `dst`.
///
/// # Arguments
/// * `dst` - Accumulated session [`ModuleSigBody`].
/// * `src` - Phrase [`ModuleSigBody`].
fn merge_sig_bodies(dst: &mut ModuleSigBody, src: &ModuleSigBody) {
    dst.values.extend(src.values.clone());
    dst.types.extend(src.types.clone());
    dst.modules.extend(src.modules.clone());
    dst.mod_types.extend(src.mod_types.clone());
    dst.classes.extend(src.classes.clone());
    dst.class_types.extend(src.class_types.clone());
}

/// Formats `sig ... end` or functor signature for a top-level module `mname` in `sig_body`.
///
/// # Arguments
/// * `arena` - [`TypeArena`].
/// * `sig_body` - Enclosing [`ModuleSigBody`].
/// * `mname` - Module identifier.
///
/// # Returns
/// Formatted signature text.
fn format_module_entry_sig(arena: &TypeArena, sig_body: &ModuleSigBody, mname: &str) -> String {
    sig_body
        .modules
        .get(mname)
        .map_or_default(|entry| format_sem_sig_id(arena, entry.sig_id))
}

/// Formats a [`olang_sema::types::SigId`] as `sig ... end` or `functor (...) -> sig ... end`.
///
/// # Arguments
/// * `arena` - Type arena owning `sig_id`.
/// * `sig_id` - Signature handle.
///
/// # Returns
/// Formatted signature text.
fn format_sem_sig_id(arena: &TypeArena, sig_id: olang_sema::types::SigId) -> String {
    arena.get_sig(sig_id).ok().map_or_default(|sem| {
        crate::compiler::structure_sig_body(sem).map_or_else(
            || String::from("functor (...) -> sig ... end"),
            |body| {
                let inner = format_sig_body_canonical(arena, body);
                let trimmed = inner.trim();
                if trimmed.is_empty() {
                    String::from("sig end")
                } else {
                    format!("sig {trimmed} end")
                }
            },
        )
    })
}

/// Collects bound value variable identifiers in `pat_id` in left-to-right order.
///
/// # Arguments
/// * `arena` - Surface [`olang_syntax::ast::AstArena`].
/// * `pat_id` - Pattern handle.
/// * `out` - Output identifier list.
fn collect_pat_var_names(
    arena: &olang_syntax::ast::AstArena,
    pat_id: PatId,
    out: &mut Vec<String>,
) {
    let _ = arena.get(pat_id).map(|node| match &node.kind {
        Pattern::Var(vn) => out.push(value_name_key(vn)),
        Pattern::Alias { pat, alias } => {
            collect_pat_var_names(arena, *pat, out);
            out.push(alias.as_str().to_owned());
        }
        Pattern::Tuple { items, .. } => {
            for (_, p) in items {
                collect_pat_var_names(arena, *p, out);
            }
        }
        Pattern::Construct { ctor, arg, .. } => {
            if let olang_syntax::ast::ConstructorHead::Cons(h, t) = ctor {
                collect_pat_var_names(arena, *h, out);
                collect_pat_var_names(arena, *t, out);
            }
            if let Some(a) = arg {
                collect_pat_var_names(arena, *a, out);
            }
        }
        Pattern::PolyVariant { arg: Some(a), .. } => collect_pat_var_names(arena, *a, out),
        Pattern::Record { fields, .. } => {
            for rf in fields {
                if let Some(p) = rf.pat {
                    collect_pat_var_names(arena, p, out);
                } else {
                    out.push(rf.field.name.as_str().to_owned());
                }
            }
        }
        Pattern::Array { elems, .. } => {
            for &e in elems {
                collect_pat_var_names(arena, e, out);
            }
        }
        Pattern::Or { left, .. } => collect_pat_var_names(arena, *left, out),
        Pattern::Constraint { pat, .. }
        | Pattern::Attributed { pat, .. }
        | Pattern::Lazy(pat)
        | Pattern::Exception(pat)
        | Pattern::Open { pat, .. } => collect_pat_var_names(arena, *pat, out),
        Pattern::Any
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::PolyVariant { arg: None, .. }
        | Pattern::TypeDispatch(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Effect { .. }
        | Pattern::Extension { .. } => {}
    });
}

/// Checks whether `trimmed` starts with a toplevel `#<ident>` directive (excluding `#!` and `# <line>`).
///
/// # Arguments
/// * `trimmed` - Whitespace-trimmed phrase candidate.
///
/// # Returns
/// `true` for `#use`, `#load`, `#quit`, etc.
fn is_toplevel_directive(trimmed: &str) -> bool {
    let Some(after) = trimmed.strip_prefix('#') else {
        return false;
    };
    after
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
}

/// Extracts a `"..."`-quoted string argument for `#use`, `#load`, `#directory`, `#require`, `#ppx`, etc.
///
/// # Arguments
/// * `directive` - Directive name for error reporting.
/// * `raw_arg` - Raw argument text after directive keyword.
///
/// # Returns
/// Unquoted string value.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `raw_arg` is not enclosed in double quotes or is empty.
fn parse_quoted_directive_arg(directive: &'static str, raw_arg: &str) -> OlangResult<String> {
    if let Some(inner) = raw_arg.strip_prefix('"').and_then(|s| s.strip_suffix('"'))
        && !inner.is_empty()
    {
        return Ok(inner.to_owned());
    }
    Err(OlangError::CliUsage {
        tool: "olang-repl",
        message: format!("{directive} expects a non-empty \"<arg>\" string argument"),
    })
}

/// Parses a non-negative integer argument for `#print_depth <N>` or `#print_length <N>`.
///
/// # Arguments
/// * `directive` - Directive name for diagnostics.
/// * `raw_arg` - Raw integer text.
///
/// # Returns
/// Parsed `usize`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `raw_arg` is empty or not a valid non-negative integer.
fn parse_usize_directive_arg(directive: &'static str, raw_arg: &str) -> OlangResult<usize> {
    raw_arg
        .trim()
        .parse::<usize>()
        .map_err(|_| OlangError::CliUsage {
            tool: "olang-repl",
            message: format!("{directive} expects a non-negative integer, got '{raw_arg}'"),
        })
}

/// Checks whether `bytes` at `start` opens an OCaml `{delim|...|delim}` raw string literal.
///
/// # Arguments
/// * `bytes` - Source byte slice.
/// * `start` - Index of `'{'`.
///
/// # Returns
/// `Some((after_open_idx, closing_delimiter_bytes))` where `closing_delimiter_bytes` is `|<delim>}`.
fn try_scan_raw_string_open(bytes: &[u8], start: usize) -> Option<(usize, Vec<u8>)> {
    let mut idx = start.saturating_add(1);
    let mut delim = Vec::new();
    while let Some(&b) = bytes.get(idx) {
        if b.is_ascii_lowercase() || b == b'_' {
            delim.push(b);
            idx = idx.saturating_add(1);
        } else if b == b'|' {
            let mut close = Vec::with_capacity(delim.len().saturating_add(2));
            close.push(b'|');
            close.extend_from_slice(&delim);
            close.push(b'}');
            return Some((idx.saturating_add(1), close));
        } else {
            return None;
        }
    }
    None
}

/// Checks whether `bytes` at `start` is an OCaml character literal (`'c'`, `';'`, `'\''`, `'\x41'`)
/// rather than a type variable (`'a`) or primed identifier (`x'`).
///
/// # Arguments
/// * `bytes` - Line/buffer byte slice.
/// * `start` - Index of `'\''`.
///
/// # Returns
/// `Some(end_exclusive_idx)` if `start` begins a complete character literal.
fn try_scan_char_literal(bytes: &[u8], start: usize) -> Option<usize> {
    if let Some(prev_idx) = start.checked_sub(1)
        && bytes
            .get(prev_idx)
            .is_some_and(|&prev| prev.is_ascii_alphanumeric() || prev == b'_' || prev == b'\'')
    {
        return None;
    }
    let b1 = *bytes.get(start.saturating_add(1))?;
    if b1 == b'\'' || b1 == b'\n' || b1 == b'\r' {
        return None;
    }
    if b1 == b'\\' {
        for len in 1..=4_usize {
            let close_pos = start.saturating_add(2).saturating_add(len);
            if bytes.get(close_pos) == Some(&b'\'') {
                return Some(close_pos.saturating_add(1));
            }
            if matches!(bytes.get(close_pos), Some(b'\n' | b'\r') | None) {
                break;
            }
        }
        return None;
    }
    if bytes.get(start.saturating_add(2)) == Some(&b'\'') {
        return Some(start.saturating_add(3));
    }
    None
}

/// Appends `line[start..end]` into `dst`.
///
/// # Arguments
/// * `dst` - Target string buffer.
/// * `line` - Source UTF-8 line slice.
/// * `start` - Inclusive start byte index.
/// * `end` - Exclusive end byte index.
fn push_str_range(dst: &mut String, line: &str, start: usize, end: usize) {
    dst.push_str(line.get(start..end).unwrap_or(""));
}

/// Advances one UTF-8 codepoint from `line[idx..]`, appending it to `dst` and returning the next byte index.
///
/// # Arguments
/// * `dst` - Target string buffer.
/// * `line` - Full UTF-8 string slice.
/// * `idx` - Current byte offset.
///
/// # Returns
/// Next byte offset (`> idx`).
fn push_one_char_at(dst: &mut String, line: &str, idx: usize) -> usize {
    let ch = line
        .get(idx..)
        .and_then(|s| s.chars().next())
        .unwrap_or('\0');
    dst.push(ch);
    idx.saturating_add(ch.len_utf8())
}

/// Checks whether `source` contains a top-level `;;` terminator outside `(* ... *)` comments,
/// `"..."` strings, `'c'` character literals, and `{delim|...|delim}` raw strings.
///
/// # Arguments
/// * `source` - Accumulated OCaml source buffer.
///
/// # Returns
/// `true` iff an unquoted, uncommented `;;` token is present.
#[must_use]
pub fn has_toplevel_phrase_terminator(source: &str) -> bool {
    let bytes = source.as_bytes();
    let mut i: usize = 0;
    let mut comment_depth: usize = 0;
    let mut in_string = false;
    let mut raw_close: Option<Vec<u8>> = None;

    while let Some(&b) = bytes.get(i) {
        let next_b = bytes.get(i.saturating_add(1)).copied();
        if let Some(ref pat) = raw_close {
            let end = i.saturating_add(pat.len());
            if bytes.get(i..end) == Some(pat.as_slice()) {
                raw_close = None;
                i = end;
            } else {
                i = i.saturating_add(1);
            }
        } else if in_string {
            if b == b'\\' {
                i = i.saturating_add(2);
            } else {
                if b == b'"' {
                    in_string = false;
                }
                i = i.saturating_add(1);
            }
        } else if comment_depth > 0 {
            if b == b'(' && next_b == Some(b'*') {
                comment_depth = comment_depth.saturating_add(1);
                i = i.saturating_add(2);
            } else if b == b'*' && next_b == Some(b')') {
                comment_depth = comment_depth.saturating_sub(1);
                i = i.saturating_add(2);
            } else {
                i = i.saturating_add(1);
            }
        } else if b == b'"' {
            in_string = true;
            i = i.saturating_add(1);
        } else if b == b'(' && next_b == Some(b'*') {
            comment_depth = 1;
            i = i.saturating_add(2);
        } else if b == b'{'
            && let Some((after_open, close_pat)) = try_scan_raw_string_open(bytes, i)
        {
            raw_close = Some(close_pat);
            i = after_open;
        } else if b == b'\''
            && let Some(after_char) = try_scan_char_literal(bytes, i)
        {
            i = after_char;
        } else if b == b';' && next_b == Some(b';') {
            return true;
        } else {
            i = i.saturating_add(1);
        }
    }
    false
}

/// Reads an interactive OCaml phrase from `tty` across one or more lines until `;;`, a `#directive` line, or EOF.
///
/// Honors nested `(* ... *)` comments, `"..."` strings, `'c'`/`';'` character literals, and `{|...|}` raw strings.
///
/// # Arguments
/// * `tty` - Interactive [`TtyReadlinePort`].
/// * `primary_prompt` - Prompt displayed for the first line (`"# "`).
/// * `continuation_prompt` - Prompt displayed for continuation lines (`"  "`).
///
/// # Returns
/// [`PhraseReadOutcome::Phrase`] or [`PhraseReadOutcome::EndOfInput`].
///
/// # Errors
/// Returns [`OlangError::Io`] if reading from `tty` fails.
pub fn read_interactive_phrase(
    tty: &mut dyn TtyReadlinePort,
    primary_prompt: &str,
    continuation_prompt: &str,
) -> OlangResult<PhraseReadOutcome> {
    let mut accumulated = String::new();
    loop {
        let prompt = if accumulated.trim().is_empty() {
            primary_prompt
        } else {
            continuation_prompt
        };
        match tty.read_line(prompt)? {
            ReadlineOutcome::EndOfInput => {
                if accumulated.trim().is_empty() {
                    return Ok(PhraseReadOutcome::EndOfInput);
                }
                return Ok(PhraseReadOutcome::Phrase(accumulated));
            }
            ReadlineOutcome::Line(line) => {
                if accumulated.trim().is_empty() && is_toplevel_directive(line.trim()) {
                    return Ok(PhraseReadOutcome::Phrase(line));
                }
                if !accumulated.is_empty() {
                    accumulated.push('\n');
                }
                accumulated.push_str(&line);
                if has_toplevel_phrase_terminator(&accumulated) {
                    return Ok(PhraseReadOutcome::Phrase(accumulated));
                }
            }
        }
    }
}

/// Splits a multi-phrase OCaml script into phrases separated by `;;` or standalone `#directive` lines.
///
/// Respects nested `(* ... *)` comments, `"..."` strings, `'c'`/`';'` character literals, and
/// `{delim|...|delim}` raw strings so `;;` inside literals or comments is never split.
///
/// # Arguments
/// * `script` - Full script text.
///
/// # Returns
/// Ordered non-empty phrase strings.
#[must_use]
pub fn split_toplevel_phrases(script: &str) -> Vec<String> {
    let mut phrases = Vec::new();
    let mut current = String::new();
    let mut comment_depth: usize = 0;
    let mut in_string = false;
    let mut raw_close: Option<Vec<u8>> = None;

    for raw_line in script.lines() {
        let trimmed_line = raw_line.trim();
        if comment_depth == 0
            && !in_string
            && raw_close.is_none()
            && current.trim().is_empty()
            && is_toplevel_directive(trimmed_line)
        {
            phrases.push(trimmed_line.to_owned());
            current.clear();
            continue;
        }
        scan_line_into_phrases(
            raw_line,
            &mut comment_depth,
            &mut in_string,
            &mut raw_close,
            &mut current,
            &mut phrases,
        );
        current.push('\n');
    }
    let tail = current.trim().to_owned();
    if !tail.is_empty() {
        phrases.push(tail);
    }
    phrases
}

/// Scans a single source line into `current` / `phrases`, updating lexical state across line boundaries.
///
/// # Arguments
/// * `raw_line` - Single UTF-8 source line without `\n`.
/// * `comment_depth` - Mutable nested `(* ... *)` depth.
/// * `in_string` - Mutable `"..."` string state.
/// * `raw_close` - Mutable `{delim|...|delim}` closing pattern state.
/// * `current` - Current phrase accumulator.
/// * `phrases` - Completed phrase output vector.
fn scan_line_into_phrases(
    raw_line: &str,
    comment_depth: &mut usize,
    in_string: &mut bool,
    raw_close: &mut Option<Vec<u8>>,
    current: &mut String,
    phrases: &mut Vec<String>,
) {
    let bytes = raw_line.as_bytes();
    let mut i: usize = 0;
    while let Some(&b) = bytes.get(i) {
        let next_b = bytes.get(i.saturating_add(1)).copied();
        if let Some(pat) = raw_close.as_ref() {
            let end = i.saturating_add(pat.len());
            if bytes.get(i..end) == Some(pat.as_slice()) {
                push_str_range(current, raw_line, i, end);
                *raw_close = None;
                i = end;
            } else {
                i = push_one_char_at(current, raw_line, i);
            }
        } else if *in_string {
            if b == b'\\' && next_b.is_some() {
                let after_first = push_one_char_at(current, raw_line, i);
                i = push_one_char_at(current, raw_line, after_first);
            } else {
                if b == b'"' {
                    *in_string = false;
                }
                i = push_one_char_at(current, raw_line, i);
            }
        } else if *comment_depth > 0 {
            if b == b'(' && next_b == Some(b'*') {
                *comment_depth = comment_depth.saturating_add(1);
                current.push_str("(*");
                i = i.saturating_add(2);
            } else if b == b'*' && next_b == Some(b')') {
                *comment_depth = comment_depth.saturating_sub(1);
                current.push_str("*)");
                i = i.saturating_add(2);
            } else {
                i = push_one_char_at(current, raw_line, i);
            }
        } else if b == b'"' {
            *in_string = true;
            current.push('"');
            i = i.saturating_add(1);
        } else if b == b'(' && next_b == Some(b'*') {
            *comment_depth = 1;
            current.push_str("(*");
            i = i.saturating_add(2);
        } else if b == b'{'
            && let Some((after_open, close_pat)) = try_scan_raw_string_open(bytes, i)
        {
            push_str_range(current, raw_line, i, after_open);
            *raw_close = Some(close_pat);
            i = after_open;
        } else if b == b'\''
            && let Some(after_char) = try_scan_char_literal(bytes, i)
        {
            push_str_range(current, raw_line, i, after_char);
            i = after_char;
        } else if b == b';' && next_b == Some(b';') {
            let candidate = current.trim().to_owned();
            if !candidate.is_empty() {
                phrases.push(candidate);
            }
            current.clear();
            i = i.saturating_add(2);
        } else {
            i = push_one_char_at(current, raw_line, i);
        }
    }
}
