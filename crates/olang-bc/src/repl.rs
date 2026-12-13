// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Interactive OCaml 5.5 toplevel evaluator (`olang-repl`).
//!
//! Provides [`ReplSession`], evaluating incremental OCaml 5.5 expressions, `let` / `type` /
//! `exception` / `module` declarations (rendering inferred types and live values), and standard
//! toplevel directives (`#use`, `#load`, `#directory`, `#show`, `#trace`, `#untrace`, `#quit`).

use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;
use olang_sema::{
    SemaConfig, TypedModule, cmi::format_sig_body_canonical, resolve::value_name_key, types::SemSig,
};
use olang_syntax::{
    ast::{ImplementationUnit, Pattern, StructItem},
    unparse::unparse_implementation,
};
use olang_types::compiler::{PatId, StructItemId};

use crate::{
    bytecode::{BytecodeArtifact, bc_err},
    compiler::{check_bc_implementation, compile_typed_slice},
    vm::{Vm, VmValue},
};

/// Outcome of evaluating one phrase or directive in [`ReplSession`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReplOutcome {
    /// Phrase or directive succeeded, producing formatted toplevel output lines.
    Evaluated(String),
    /// User issued `#quit` to exit the interactive session.
    Quit,
}

/// Stateful incremental OCaml 5.5 REPL session pairing `olang-sema` with a live [`Vm`].
#[derive(Clone, Debug)]
pub struct ReplSession {
    /// Persistent bytecode [`Vm`] holding live bindings, modules, and mutable heap cells.
    vm: Vm,
    /// Accumulated declaration preamble re-checked by `olang-sema` for static type continuity.
    preamble_source: String,
    /// Number of [`StructItem`]s currently present in `preamble_source`.
    preamble_item_count: usize,
    /// Ordered `-I` / `#directory` search paths for `.ocmi`, `#load`, and `#use`.
    include_dirs: Vec<PathBuf>,
}

impl ReplSession {
    /// Creates a fresh [`ReplSession`] with an initialized `Stdlib` [`Vm`].
    ///
    /// # Returns
    /// Ready [`ReplSession`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if bootstrapping the underlying [`Vm`] fails.
    pub fn new() -> OlangResult<Self> {
        let mut vm = Vm::new()?;
        vm.set_repl_global_mirror(true);
        Ok(Self {
            vm,
            preamble_source: String::new(),
            preamble_item_count: 0,
            include_dirs: Vec::new(),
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

    /// Evaluates a multi-phrase toplevel script (splitting on `;;` and `#directive` lines).
    ///
    /// Stops early if `#quit` is encountered.
    ///
    /// # Arguments
    /// * `script` - Multi-line OCaml toplevel text.
    /// * `fs` - Hexagonal [`FsPort`] used for `#use`, `#load`, and `.ocmi` lookups.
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

    /// Evaluates a single toplevel phrase or `#` directive.
    ///
    /// # Arguments
    /// * `phrase` - OCaml expression, declaration(s), or `#directive` text.
    /// * `fs` - Hexagonal [`FsPort`].
    ///
    /// # Returns
    /// [`ReplOutcome`] containing printed stdout, trace output, and inferred signature/value lines.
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

        let combined_src = if self.preamble_source.is_empty() {
            format!("{trimmed}\n")
        } else {
            format!("{}\n{trimmed}\n", self.preamble_source)
        };
        let sema_cfg = SemaConfig {
            include_dirs: self.include_dirs.clone(),
            emit_ocmi_output: None,
        };
        let repl_path = Path::new("<toplevel>.ml");
        let typed = check_bc_implementation(repl_path, &combined_src, &sema_cfg, Some(fs))?;
        let bc_unit = compile_typed_slice(&typed, repl_path, self.preamble_item_count)?;

        let pre_snap = self.vm.snapshot();
        let pre_stdout_len = pre_snap.stdout.len();
        let eval_res = self.vm.eval_unit(bc_unit);
        let last_val = match eval_res {
            Ok(v) => v,
            Err(err) => {
                self.vm.restore_snapshot(pre_snap);
                return Err(err);
            }
        };

        let mut output = String::new();
        output.push_str(self.vm.stdout().get(pre_stdout_len..).unwrap_or(""));
        let trace_txt = self.vm.take_trace_log();
        if !trace_txt.is_empty() {
            output.push_str(&trace_txt);
        }

        let summary = self.format_new_items_and_extend_preamble(&typed, &last_val)?;
        if !summary.is_empty() {
            if !output.is_empty() && !output.ends_with('\n') {
                output.push('\n');
            }
            output.push_str(&summary);
        }
        Ok(ReplOutcome::Evaluated(output))
    }

    /// Formats newly evaluated structure items (`val x : ty = v`, `- : ty = v`, `type ...`, `module ...`)
    /// and appends persistent declarations to `self.preamble_source`.
    ///
    /// # Arguments
    /// * `typed` - Full [`TypedModule`] including preamble + new phrase items.
    /// * `last_val` - Final [`VmValue`] returned by the phrase initializer.
    ///
    /// # Returns
    /// Multi-line formatted REPL response.
    ///
    /// # Errors
    /// Returns [`OlangError`] on AST lookup failure.
    fn format_new_items_and_extend_preamble(
        &mut self,
        typed: &TypedModule,
        last_val: &VmValue,
    ) -> OlangResult<String> {
        typed
            .ast_unit
            .as_ref()
            .map_or(Ok(String::new()), |ast_unit| {
                let new_items = ast_unit
                    .items
                    .get(self.preamble_item_count..)
                    .unwrap_or(&[]);
                let mut kept_items: Vec<StructItemId> = ast_unit
                    .items
                    .get(..self.preamble_item_count)
                    .unwrap_or(&[])
                    .to_vec();
                let mut lines = Vec::new();
                for (idx, &item_id) in new_items.iter().enumerate() {
                    let is_last = idx.saturating_add(1) == new_items.len();
                    if self
                        .describe_item(typed, ast_unit, item_id, is_last, last_val, &mut lines)?
                    {
                        kept_items.push(item_id);
                    }
                }
                if kept_items.len() != self.preamble_item_count {
                    let synth = ImplementationUnit {
                        arena: ast_unit.arena.clone(),
                        items: kept_items.clone(),
                    };
                    self.preamble_source = unparse_implementation(&synth)?;
                    self.preamble_item_count = kept_items.len();
                }
                Ok(lines.join("\n"))
            })
    }

    /// Renders one new [`StructItemId`] and reports whether it is a persistent declaration.
    ///
    /// # Arguments
    /// * `typed` - Typechecked [`TypedModule`].
    /// * `ast_unit` - Parsed [`ImplementationUnit`].
    /// * `item_id` - Item handle.
    /// * `is_last` - Whether this is the final item of the phrase (`last_val` holds its result).
    /// * `last_val` - Final [`VmValue`] of the phrase.
    /// * `lines` - Output line accumulator.
    ///
    /// # Returns
    /// `Ok(true)` if the item should be retained in the static preamble, `Ok(false)` for `Eval`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on AST lookup failure.
    fn describe_item(
        &self,
        typed: &TypedModule,
        ast_unit: &ImplementationUnit,
        item_id: StructItemId,
        is_last: bool,
        last_val: &VmValue,
        lines: &mut Vec<String>,
    ) -> OlangResult<bool> {
        let node = ast_unit.arena.get(item_id)?;
        match &node.kind {
            StructItem::Eval(expr_id) => {
                let ty_str = typed
                    .expr_types
                    .get(expr_id)
                    .map_or_default(|&t| typed.arena.format_type(t));
                let val_str = if is_last {
                    self.vm.format_value(last_val)
                } else {
                    String::from("()")
                };
                lines.push(format!("- : {ty_str} = {val_str}"));
                return Ok(false);
            }
            StructItem::Value { bindings, .. } => {
                let mut bound_names = Vec::new();
                for b in bindings {
                    collect_pat_var_names(&ast_unit.arena, b.pat, &mut bound_names);
                }
                for name in bound_names {
                    let ty_str = typed
                        .sig_body
                        .values
                        .get(&name)
                        .map_or_default(|e| typed.arena.format_scheme(&e.scheme));
                    let val_str = self
                        .vm
                        .state()
                        .shared_globals
                        .get(&name)
                        .map_or_default(|v| self.vm.format_value(v));
                    lines.push(format!("val {name} : {ty_str} = {val_str}"));
                }
            }
            StructItem::Type { decls, .. } => {
                for d in decls {
                    lines.push(format!("type {}", d.name.as_str()));
                }
            }
            StructItem::Exception(ed) => {
                lines.push(format!("exception {}", ed.name.as_str()));
            }
            StructItem::Module(mb) => {
                if let Some(u) = &mb.name {
                    let mname = u.as_str();
                    let sig_txt = format_module_entry_sig(typed, mname);
                    lines.push(format!("module {mname} : {sig_txt}"));
                }
            }
            StructItem::RecModule(recs) => {
                for r in recs {
                    let mname = r.name.as_str();
                    let sig_txt = format_module_entry_sig(typed, mname);
                    lines.push(format!("module {mname} : {sig_txt}"));
                }
            }
            StructItem::External(ext) => {
                let name = value_name_key(&ext.name);
                lines.push(format!("external {name}"));
            }
            StructItem::ModuleType { .. }
            | StructItem::Open { .. }
            | StructItem::Include(_)
            | StructItem::TypeExt(_)
            | StructItem::Class(_)
            | StructItem::ClassType(_)
            | StructItem::FloatingAttr(_)
            | StructItem::Extension { .. } => {}
        }

        Ok(true)
    }

    /// Dispatches a toplevel `#` directive (`#use`, `#load`, `#directory`, `#show`, `#trace`, `#untrace`, `#quit`).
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
            "load" => {
                let target = parse_quoted_directive_arg("#load", raw_arg)?;
                let resolved = self.resolve_search_file(Path::new(&target), fs);
                let bytes = fs.read_bytes(&resolved)?;
                let artifact = BytecodeArtifact::decode_bytes(&resolved, &bytes)?;
                self.load_bytecode_units(artifact.into_units())?;
                Ok(ReplOutcome::Evaluated(String::new()))
            }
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

    /// Loads compiled [`crate::bytecode::BytecodeUnit`]s into both the static preamble and live [`Vm`].
    ///
    /// # Arguments
    /// * `units` - Ordered [`crate::bytecode::BytecodeUnit`]s from `#load`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if initializing a unit in the [`Vm`] fails.
    fn load_bytecode_units(
        &mut self,
        units: Vec<crate::bytecode::BytecodeUnit>,
    ) -> OlangResult<()> {
        self.vm.set_repl_global_mirror(false);
        for unit in units {
            let mod_name = unit.unit_name.clone();
            let canon_sig = unit.canonical_signature.clone();
            let val_res = self.vm.eval_unit(unit);
            if let Err(err) = val_res {
                self.vm.set_repl_global_mirror(true);
                return Err(err);
            }
            let sig_alias = format!("__ReplSig_{mod_name}");
            let stub_fn = format!("__repl_mod_{}", mod_name.to_ascii_lowercase());
            let stub_code = format!(
                "module type {sig_alias} = sig\n{canon_sig}\nend\nexternal {stub_fn} : unit -> (module {sig_alias}) = \"%identity\"\nmodule {mod_name} = (val ({stub_fn} ()))"
            );
            if !self.preamble_source.is_empty() {
                self.preamble_source.push('\n');
            }
            self.preamble_source.push_str(&stub_code);
            self.preamble_item_count = self.preamble_item_count.saturating_add(3);
        }
        self.vm.set_repl_global_mirror(true);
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

    /// Implements `#show <ident>` by elaborating the current preamble and formatting matching bindings.
    ///
    /// # Arguments
    /// * `ident` - Unqualified or module-qualified symbol name.
    /// * `fs` - [`FsPort`] for `-I` `.ocmi` resolution.
    ///
    /// # Returns
    /// Canonical OCaml signature line(s) for `ident`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `ident` is unbound in all namespaces.
    fn inspect_show_symbol(&self, ident: &str, fs: &dyn FsPort) -> OlangResult<String> {
        let sema_cfg = SemaConfig {
            include_dirs: self.include_dirs.clone(),
            emit_ocmi_output: None,
        };
        let typed = check_bc_implementation(
            Path::new("<show>.ml"),
            &self.preamble_source,
            &sema_cfg,
            Some(fs),
        )?;
        let mut results = Vec::new();
        if let Some(ve) = typed.sig_body.values.get(ident) {
            results.push(format!(
                "val {ident} : {}",
                typed.arena.format_scheme(&ve.scheme)
            ));
        }
        if let Some(&stamp) = typed.sig_body.types.get(ident) {
            let disp = typed
                .arena
                .get_type_decl(stamp)
                .map_or(ident, |td| td.display_name.as_str());
            results.push(format!("type {disp}"));
        }
        if typed.sig_body.modules.contains_key(ident) {
            results.push(format!(
                "module {ident} : {}",
                format_module_entry_sig(&typed, ident)
            ));
        } else if let Some(&ext_sig) = typed.external_modules.get(ident) {
            results.push(format!(
                "module {ident} : {}",
                format_sem_sig_id(&typed.arena, ext_sig)
            ));
        }
        if results.is_empty() {
            let probe = format!("{}\nlet __show_probe = {ident}\n", self.preamble_source);
            let probed_ty =
                check_bc_implementation(Path::new("<show_probe>.ml"), &probe, &sema_cfg, Some(fs))
                    .ok()
                    .and_then(|probed| {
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

/// Formats `sig ... end` or functor signature for a top-level module `mname` in `typed`.
///
/// # Arguments
/// * `typed` - Elaborated [`TypedModule`].
/// * `mname` - Module identifier.
///
/// # Returns
/// Formatted signature text.
fn format_module_entry_sig(typed: &TypedModule, mname: &str) -> String {
    typed
        .sig_body
        .modules
        .get(mname)
        .map_or_default(|entry| format_sem_sig_id(&typed.arena, entry.sig_id))
}

/// Formats a [`olang_sema::types::SigId`] as `sig ... end` or `functor (...) -> sig ... end`.
///
/// # Arguments
/// * `arena` - Type arena owning `sig_id`.
/// * `sig_id` - Signature handle.
///
/// # Returns
/// Formatted signature text.
fn format_sem_sig_id(
    arena: &olang_sema::types::TypeArena,
    sig_id: olang_sema::types::SigId,
) -> String {
    arena.get_sig(sig_id).ok().map_or_default(|sem| match sem {
        SemSig::Structure(body) => {
            let inner = format_sig_body_canonical(arena, body);
            let trimmed = inner.trim();
            if trimmed.is_empty() {
                String::from("sig end")
            } else {
                format!("sig {trimmed} end")
            }
        }
        SemSig::Functor { .. } => String::from("functor (...) -> sig ... end"),
    })
}

/// Collects bound value variable identifiers in `pat_id` in left-to-right order.
///
/// # Arguments
/// * `arena` - Surface [`olang_syntax::ast::AstArena`].
/// * `pat_id` - Pattern handle.
/// * `out` - Output identifier list (deduplicated for `Or` patterns).
fn collect_pat_var_names(
    arena: &olang_syntax::ast::AstArena,
    pat_id: PatId,
    out: &mut Vec<String>,
) {
    let _ = arena.get(pat_id).map(|node| match &node.kind {
        Pattern::Var(vn) => {
            out.push(value_name_key(vn));
        }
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
        | Pattern::Lazy(pat)
        | Pattern::Exception(pat)
        | Pattern::Open { pat, .. } => collect_pat_var_names(arena, *pat, out),
        Pattern::Any
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::PolyVariant { arg: None, .. }
        | Pattern::TypeDispatch(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Effect { .. } => {}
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

/// Extracts a `"..."`-quoted string argument for `#use`, `#load`, or `#directory`.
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
        message: format!("{directive} expects a non-empty \"<path>\" string argument"),
    })
}

/// Splits a multi-phrase OCaml script into phrases separated by `;;` or standalone `#directive` lines.
///
/// Respects nested `(* ... *)` comments and `"..."` string literals so `;;` inside comments/strings is ignored.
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

    for raw_line in script.lines() {
        let trimmed_line = raw_line.trim();
        if comment_depth == 0
            && !in_string
            && current.trim().is_empty()
            && is_toplevel_directive(trimmed_line)
        {
            phrases.push(trimmed_line.to_owned());
            current.clear();
            continue;
        }
        let bytes = raw_line.as_bytes();
        let mut i: usize = 0;
        while let Some(&b) = bytes.get(i) {
            let next_b = bytes.get(i.saturating_add(1)).copied();
            if in_string {
                current.push(char::from(b));
                if b == b'\\'
                    && let Some(nb) = next_b
                {
                    current.push(char::from(nb));
                    i = i.saturating_add(2);
                    continue;
                }
                if b == b'"' {
                    in_string = false;
                }
                i = i.saturating_add(1);
            } else if comment_depth > 0 {
                if b == b'(' && next_b == Some(b'*') {
                    comment_depth = comment_depth.saturating_add(1);
                    current.push_str("(*");
                    i = i.saturating_add(2);
                } else if b == b'*' && next_b == Some(b')') {
                    comment_depth = comment_depth.saturating_sub(1);
                    current.push_str("*)");
                    i = i.saturating_add(2);
                } else {
                    current.push(char::from(b));
                    i = i.saturating_add(1);
                }
            } else if b == b'"' {
                in_string = true;
                current.push('"');
                i = i.saturating_add(1);
            } else if b == b'(' && next_b == Some(b'*') {
                comment_depth = 1;
                current.push_str("(*");
                i = i.saturating_add(2);
            } else if b == b';' && next_b == Some(b';') {
                let candidate = current.trim().to_owned();
                if !candidate.is_empty() {
                    phrases.push(candidate);
                }
                current.clear();
                i = i.saturating_add(2);
            } else {
                current.push(char::from(b));
                i = i.saturating_add(1);
            }
        }
        current.push('\n');
    }
    let tail = current.trim().to_owned();
    if !tail.is_empty() {
        phrases.push(tail);
    }
    phrases
}
