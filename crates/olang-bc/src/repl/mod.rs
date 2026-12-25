// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Interactive OCaml 5.5 toplevel evaluator (`olang-repl` / `ocaml`).
//!
//! Provides [`ReplSession`], maintaining incremental `(TypeArena, LexicalEnv, SymbolTable)` state
//! across phrases (without `O(N^2)` full-preamble re-typechecking), type-directed value rendering
//! (`<abstr>`, `{contents = ...}`, `l`/`L`/`n` integers, `<obj>`, `#print_depth`, `#print_length`,
//! `#install_printer` / `#remove_printer`), and full OCaml toplevel `#` directives.

/// Toplevel `#` directives (`#use`, `#load`, `#require`, `#show`, `#trace`) and `;;` lexical phrase reader.
mod directives_and_reader;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use olang_error::{OlangResult, warnings::WarningFilterSet};
use olang_ports::{fs::FsPort, process::OSProcessRunner};
use olang_sema::{
    SemaAliasDepsMode, TypedModule,
    checker::TypeChecker,
    cmi::{load_include_ocmi_dirs, load_ocmi_module_on_demand},
    modules::check_struct_items,
    resolve::{LexicalEnv, SymbolTable, value_name_key},
    types::{
        CtorInfo, CtorPayload, FieldInfo, ModuleSigBody, PrimTy, SemSig, SemTypeKind, Ty,
        TypeArena, TypeId, TypeVarState, builtin_stamps,
    },
    unify::{UnifyMode, is_unifiable_speculative},
};
use olang_syntax::{
    PpxInputOrigin, PpxSyntaxKind,
    ast::{ImplementationUnit, StructItem},
    expand_builtin_deriving,
    parser::parse_implementation_with_source_map,
    run_ppx_pipeline,
};
use olang_types::compiler::{StructItemId, TypeLevel, TypeVarId};

use crate::{
    bytecode::bc_err,
    compiler::compile_typed_slice,
    stdlib_bc::cached_bc_stdlib_sema_env,
    vm::{ReplGlobalMirrorMode, Vm, VmValue},
};

use self::directives_and_reader::{
    build_param_subst, collect_pat_var_names, format_module_entry_sig, is_toplevel_directive,
    merge_sig_bodies, wrap_ctor_arg,
};

pub use directives_and_reader::{
    has_toplevel_phrase_terminator, read_interactive_phrase, split_toplevel_phrases,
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
pub(super) enum InstalledPrinterKind {
    /// Arity-1 string printer `val pp : t -> string`.
    ToString,
    /// Arity-2 `Format` printer `val pp : Format.formatter -> t -> unit`.
    FormatFormatter,
}

/// Metadata for a user-installed REPL value printer (`#install_printer <path>`).
#[derive(Clone, Debug)]
pub(super) struct InstalledPrinter {
    /// Qualified or unqualified value path (`"pp_t"`, `"M.pp"`).
    pub(super) path: String,
    /// Quantified type variables of the printer function scheme.
    pub(super) quantified_vars: Vec<TypeVarId>,
    /// Target value [`TypeId`] accepted by the printer.
    pub(super) target_ty: TypeId,
    /// Printer calling convention (`t -> string` vs `Format.formatter -> t -> unit`).
    pub(super) kind: InstalledPrinterKind,
}

/// Position of an item within a multi-item toplevel phrase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PhraseItemPos {
    /// Non-final item in a multi-item phrase.
    Intermediate,
    /// Final item in the phrase (`last_val` holds its evaluated result).
    Final,
}

/// Stateful incremental OCaml 5.5 REPL session pairing persistent `olang-sema` state with a live [`Vm`].
#[derive(Clone, Debug)]
pub struct ReplSession {
    /// Persistent bytecode [`Vm`] holding live bindings, modules, and mutable heap cells.
    pub(super) vm: Vm,
    /// Incremental semantic [`TypeArena`] persisted across phrases (`O(1)` rollback on error).
    pub(super) arena: TypeArena,
    /// Incremental [`LexicalEnv`] persisted across phrases.
    pub(super) env: LexicalEnv,
    /// Incremental [`SymbolTable`] persisted across phrases.
    symbols: SymbolTable,
    /// Accumulated top-level [`ModuleSigBody`] of user declarations for `#show`.
    pub(super) sig_body: ModuleSigBody,
    /// Ordered `-I` / `#directory` search paths for `.ocmi`/`.cmi`, `#load`, `#require`, and `#use`.
    pub(super) include_dirs: Vec<PathBuf>,
    /// Ordered `#ppx "<cmd>"` external AST rewriter commands.
    pub(super) ppx_cmds: Vec<String>,
    /// Active `#warnings` / `#warn_error` warning filter configuration.
    pub(super) warning_filters: WarningFilterSet,
    /// Maximum value nesting depth (`#print_depth <N>`).
    pub(super) print_depth: usize,
    /// Maximum collection element count (`#print_length <N>`).
    pub(super) print_length: usize,
    /// Registered custom value printers (`#install_printer` / `#remove_printer`).
    pub(super) installed_printers: Vec<InstalledPrinter>,
    /// Capitalized unit names already loaded via `#load` / `#load_rec` / `#require`.
    pub(super) loaded_units: BTreeSet<String>,
}

impl ReplSession {
    /// Creates a fresh [`ReplSession`] pre-seeded with the 80-unit OCaml 5.5.2 `Stdlib` environment and [`Vm`].
    ///
    /// # Returns
    /// Ready [`ReplSession`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if bootstrapping the underlying [`Vm`] fails.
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

    /// Opens a module `mod_name` into both the static incremental [`LexicalEnv`] and runtime [`Vm`] globals.
    ///
    /// # Arguments
    /// * `mod_name` - Capitalized module identifier (`"Printf"`, `"List"`).
    /// * `fs` - [`FsPort`] used to locate `<mod_name>.{ocmi,cmi}` in `include_dirs` if not yet loaded.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `mod_name` cannot be found in stdlib or `include_dirs`.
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
    /// Returns [`olang_error::OlangError`] on syntax, type, runtime, or directive I/O errors.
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
    /// Returns [`olang_error::OlangError`] on unknown directives, static type errors, or uncaught exceptions.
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
    /// Returns [`olang_error::OlangError`] on `#ppx` or `[@@deriving ...]` failure.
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
    /// Returns [`olang_error::OlangError`] on lexical, syntax, resolution, or type errors.
    pub(super) fn typecheck_phrase_incremental(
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

    /// Combines emitted warnings, new `stdout`, `#trace` output, and type-directed summaries.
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

    /// Formats all structure items in `typed` (`val x : ty = v`, `- : ty = v`, `type ...`, `module ...`).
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

    /// Recursive type-directed value renderer honoring `remaining_depth`, `self.print_length`, and `#install_printer`.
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

    /// Checks user printers registered via `#install_printer` (newest-first) and invokes the first match.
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
}
