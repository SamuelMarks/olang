// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Toplevel `#` directives (`#use`, `#load`, `#require`, `#show`, `#trace`) and `;;` lexical phrase reader.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::FsPort,
    tty::{PhraseReadOutcome, ReadlineOutcome, TtyReadlinePort},
};
use olang_sema::{
    cmi::{
        CompiledInterface, format_sig_body_canonical, load_include_ocmi_dirs,
        module_name_from_path, register_decoded_cmi,
    },
    resolve::value_name_key,
    types::{ModuleSigBody, PrimTy, SigModuleEntry, Ty, TypeArena, TypeId, TypeScheme},
};
use olang_syntax::ast::Pattern;
use olang_types::compiler::{PatId, TypeVarId};

use crate::{
    bytecode::{BytecodeArtifact, BytecodeUnit, bc_err},
    vm::ReplGlobalMirrorMode,
};

use super::{InstalledPrinter, InstalledPrinterKind, ReplOutcome, ReplSession};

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

impl ReplSession {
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
    pub(super) fn eval_directive(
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

    /// Dispatches configuration, printer, trace, and `#show` directives.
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

    /// Executes `#require "<pkg_or_cma>"`, accepting built-in companion packages or `.cma`/`.ocma` archives.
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

    /// Loads compiled [`BytecodeUnit`]s into both the incremental `(arena, env, sig_body)` and live [`crate::vm::Vm`].
    ///
    /// # Arguments
    /// * `units` - Ordered [`BytecodeUnit`]s from `#load` / `#load_rec` / `#require`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if initializing a unit in the [`crate::vm::Vm`] or elaborating its signature fails.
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
pub(super) fn build_param_subst(
    param_vars: &[TypeVarId],
    args: &[TypeId],
) -> BTreeMap<TypeVarId, TypeId> {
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
pub(super) fn wrap_ctor_arg(tag: &str, arg: &str) -> String {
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
pub(super) fn merge_sig_bodies(dst: &mut ModuleSigBody, src: &ModuleSigBody) {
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
pub(super) fn format_module_entry_sig(
    arena: &TypeArena,
    sig_body: &ModuleSigBody,
    mname: &str,
) -> String {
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
pub(super) fn collect_pat_var_names(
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
pub(super) fn is_toplevel_directive(trimmed: &str) -> bool {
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

/// Checks whether `bytes` at `start` is an OCaml character literal (`'c'`, `';'`, `'\''`, `'\x41'`).
///
/// Rejects type variables (`'a`) and primed identifiers (`x'`).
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

/// Checks whether `source` contains a top-level `;;` terminator outside comments and string/char literals.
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
