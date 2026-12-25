// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! AST-scoped OCaml 5.5 dependency analyzer, Makefile/modules modes, and topological DAG sort (`olang-dep`).

/// Local-shadowing-aware AST dependency walker for structures, signatures, types, modules, and patterns.
mod ast_walker;
/// Local-shadowing-aware AST dependency walker for expressions, local bindings, objects, and classes.
mod ast_walker_expr;

use self::ast_walker::{walk_sig_items, walk_struct_items};
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_ports::fs::FsPort;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::ModExpr;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::ModType;
use olang_syntax::ast::SigItem;
use olang_syntax::ast::StructItem;
use olang_syntax::parser::parse_implementation;
use olang_syntax::parser::parse_interface;
use olang_types::compiler::SigItemId;
use olang_types::compiler::StructItemId;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::Path;
use std::path::PathBuf;

/// Target rule filter in Makefile dependency output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DepTargetFilter {
    /// Emit both bytecode (`.cmo`/`.cmi`) and native (`.cmx`/`.cmi`) Makefile rules.
    #[default]
    Both,
    /// Emit only native (`.cmx` / `.cmi`) rules (`-native`).
    NativeOnly,
    /// Emit only bytecode (`.cmo` / `.cmi`) rules (`-bytecode`).
    BytecodeOnly,
}

/// Line-wrapping policy in Makefile dependency output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DepLineStyle {
    /// Wrap long Makefile dependency lines with ` \` continuations.
    #[default]
    MultiLine,
    /// Emit each Makefile rule on a single unwrapped line (`-one-line`).
    OneLine,
}

/// Primary output format of `olang-dep`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepOutputMode {
    /// Standard Makefile target dependency lines.
    Makefile {
        /// Bytecode/native target filter.
        targets: DepTargetFilter,
        /// Single-line vs wrapped style.
        line_style: DepLineStyle,
    },
    /// Raw external module list `<file>: Mod1 Mod2` (`-modules`).
    Modules,
    /// Topologically sorted input file list (`-sort`).
    TopologicalSort,
}

impl Default for DepOutputMode {
    /// Returns the default multi-line Makefile output mode for both native and bytecode targets.
    ///
    /// # Returns
    /// [`DepOutputMode::Makefile`] with [`DepTargetFilter::Both`] and [`DepLineStyle::MultiLine`].
    fn default() -> Self {
        Self::Makefile {
            targets: DepTargetFilter::Both,
            line_style: DepLineStyle::MultiLine,
        }
    }
}

/// Explicit source grammar classification for `-impl <file>` and `-intf <file>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepFileKind {
    /// OCaml `.ml` module implementation (`-impl`).
    Implementation,
    /// OCaml `.mli` module interface (`-intf`).
    Interface,
}

/// Prerequisite completeness mode for Makefile rules (`-all`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DepAllMode {
    /// Emit standard concise Makefile dependencies.
    #[default]
    Standard,
    /// Emit full `.cmx -> .cmi` and `.cmx` dependencies (`-all`).
    AllDependencies,
}

/// Dune module-alias map generation flag (`-as-map`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DepAsMapMode {
    /// Standard unit dependency analysis.
    #[default]
    Disabled,
    /// Treat analyzed files as Dune module-alias maps (`-as-map`), omitting pure alias RHS dependencies.
    AsMap,
}

/// Module-alias dependency tracking policy (`-no-alias-deps`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DepAliasDepsPolicy {
    /// Record dependencies for `module M = Target` aliases eagerly.
    #[default]
    TrackAliasDeps,
    /// Defer `module M = Target` alias dependencies until `M` is referenced (`-no-alias-deps`).
    NoAliasDeps,
}

/// Path separator normalization style (`-slash`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DepSlashStyle {
    /// Render paths using platform-native path display.
    #[default]
    PlatformDefault,
    /// Normalize any `\` path separators to forward slashes `/` (`-slash`).
    ForwardSlash,
}

/// Shared native plugin rule emission policy (`-shared`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DepSharedMode {
    /// Do not emit `.cmxs` Makefile targets.
    #[default]
    Disabled,
    /// Also emit `<stem>.cmxs` native shared-plugin Makefile targets (`-shared`).
    SharedPlugin,
}

/// Configuration options for [`analyze_dependencies`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DepConfig {
    /// Output format (`Makefile`, `Modules`, or `TopologicalSort`).
    pub mode: DepOutputMode,
    /// `-I <dir>` visible non-recursive search directories.
    pub include_dirs: Vec<PathBuf>,
    /// `-H <dir>` hidden transitive non-recursive search directories.
    pub hidden_include_dirs: Vec<PathBuf>,
    /// `-open <Mod>` implicitly opened module names added to every other unit's dependencies.
    pub implicit_opens: Vec<String>,
    /// `-all` full Makefile dependency mode.
    pub all_mode: DepAllMode,
    /// `-as-map` Dune module-alias wrapper mode.
    pub as_map_mode: DepAsMapMode,
    /// `-map <file>` module-alias map files loaded prior to dependency resolution.
    pub map_files: Vec<PathBuf>,
    /// `-no-alias-deps` deferred module-alias dependency mode.
    pub alias_deps: DepAliasDepsPolicy,
    /// Optional `-pp <cmd>` external text preprocessor command.
    pub pp_command: Option<String>,
    /// Ordered `-ppx <cmd>` AST preprocessor commands recorded from the CLI.
    pub ppx_commands: Vec<String>,
    /// Explicit per-file `-impl <file>` / `-intf <file>` grammar overrides.
    pub file_kind_overrides: BTreeMap<PathBuf, DepFileKind>,
    /// Optional `-intf-suffix <ext>` custom interface extension (e.g. `".rei"` or `"mli2"`).
    pub intf_suffix: Option<String>,
    /// `-slash` forward-slash path rendering policy.
    pub slash_style: DepSlashStyle,
    /// `-shared` `.cmxs` plugin Makefile target policy.
    pub shared_mode: DepSharedMode,
}

impl DepConfig {
    /// Classifies whether `path` should be parsed as an `.mli` interface or `.ml` implementation.
    ///
    /// Honors explicit `-impl` / `-intf` overrides first, then `.mli` and `-intf-suffix`.
    ///
    /// # Arguments
    /// * `path` - Input file path.
    ///
    /// # Returns
    /// Resolved [`DepFileKind`].
    #[must_use]
    pub fn classify_file_kind(&self, path: &Path) -> DepFileKind {
        if let Some(&explicit) = self.file_kind_overrides.get(path) {
            return explicit;
        }
        if self.is_interface_extension(path) {
            DepFileKind::Interface
        } else {
            DepFileKind::Implementation
        }
    }

    /// Checks whether `path`'s extension matches `"mli"` or `self.intf_suffix`.
    ///
    /// # Arguments
    /// * `path` - File path to check.
    ///
    /// # Returns
    /// `true` if `path` has an interface extension.
    #[must_use]
    pub fn is_interface_extension(&self, path: &Path) -> bool {
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            return false;
        };
        if ext == "mli" {
            return true;
        }
        self.intf_suffix
            .as_deref()
            .map(|s| s.trim_start_matches('.'))
            .filter(|s| !s.is_empty())
            .is_some_and(|custom| custom == ext)
    }
}

/// Derives the capitalized OCaml module name from a `.ml` or `.mli` file stem (`foo_bar.ml` -> `"Foo_bar"`).
///
/// # Arguments
/// * `path` - Source path.
///
/// # Returns
/// Capitalized unit name.
#[must_use]
pub fn module_name_of_file(path: &Path) -> String {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("Unit");
    let mut chars = stem.chars();
    let first = chars.next().unwrap_or('U');
    let mut out = String::with_capacity(stem.len());
    out.push(first.to_ascii_uppercase());
    for c in chars {
        out.push(c);
    }
    out
}

/// Extracts top-level `module Short = Target` alias mappings from a Dune `-map` file.
///
/// # Arguments
/// * `path` - Map file path for parser diagnostics.
/// * `source` - UTF-8 OCaml `.ml` or `.mli` map source text.
/// * `kind` - [`DepFileKind`] governing `.ml` vs `.mli` parsing.
///
/// # Returns
/// Map `ShortAliasName -> TargetModuleName`.
///
/// # Errors
/// Returns [`OlangError`] on lexical or syntax errors.
pub fn extract_module_alias_map(
    path: &Path,
    source: &str,
    kind: DepFileKind,
) -> OlangResult<BTreeMap<String, String>> {
    let mut aliases = BTreeMap::new();
    match kind {
        DepFileKind::Interface => {
            let iface = parse_interface(path, source)?;
            for &id in &iface.items {
                if let Some((short, target)) = pure_sig_module_alias(&iface.arena, id)? {
                    aliases.insert(short, target);
                }
            }
        }
        DepFileKind::Implementation => {
            let unit = parse_implementation(path, source)?;
            for &id in &unit.items {
                if let Some((short, target)) = pure_struct_module_alias(&unit.arena, id)? {
                    aliases.insert(short, target);
                }
            }
        }
    }
    Ok(aliases)
}

/// Extracts sorted external uppercase module names referenced by an OCaml `.ml` or `.mli` buffer.
///
/// Respects lexical module shadowing (`module M = ...`, `module rec`, `let module`, functor parameters).
///
/// # Arguments
/// * `path` - File path (`.mli` parsed as interface, all others as `.ml` implementation).
/// * `source` - UTF-8 OCaml source text.
/// * `implicit_opens` - `-open <Mod>` modules implicitly referenced unless matching `path`'s own unit.
///
/// # Returns
/// Sorted [`BTreeSet`] of external module names.
///
/// # Errors
/// Returns [`OlangError`] on lexical or syntax errors.
pub fn extract_unit_dependencies(
    path: &Path,
    source: &str,
    implicit_opens: &[String],
) -> OlangResult<BTreeSet<String>> {
    let cfg = DepConfig {
        implicit_opens: implicit_opens.to_vec(),
        ..DepConfig::default()
    };
    extract_unit_dependencies_configured(path, source, &cfg, &BTreeMap::new())
}

/// Runs `olang-dep` over `files` according to `config`, returning formatted stdout text.
///
/// # Arguments
/// * `files` - Input `.ml` and `.mli` paths.
/// * `config` - [`DepConfig`].
/// * `fs` - Hexagonal [`FsPort`].
///
/// # Returns
/// Formatted `ocamldep`-compatible output string.
///
/// # Errors
/// Returns [`OlangError`] on I/O errors, syntax errors, or dependency cycles under `-sort`.
pub fn analyze_dependencies(
    files: &[PathBuf],
    config: &DepConfig,
    fs: &dyn FsPort,
) -> OlangResult<String> {
    let mut alias_maps: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    for map_path in &config.map_files {
        let map_src = fs.read_to_string(map_path)?;
        let map_kind = config.classify_file_kind(map_path);
        let mapping = extract_module_alias_map(map_path, &map_src, map_kind)?;
        alias_maps.insert(module_name_of_file(map_path), mapping);
    }

    let mut per_file_deps: Vec<(PathBuf, BTreeSet<String>)> = Vec::with_capacity(files.len());
    for path in files {
        let src = fs.read_to_string(path)?;
        let deps = extract_unit_dependencies_configured(path, &src, config, &alias_maps)?;
        per_file_deps.push((path.clone(), deps));
    }

    match config.mode {
        DepOutputMode::Modules => Ok(render_modules_mode(&per_file_deps, config.slash_style)),
        DepOutputMode::TopologicalSort => render_sorted_mode(&per_file_deps, config),
        DepOutputMode::Makefile {
            targets,
            line_style,
        } => {
            let index = build_unit_location_index(files, config, fs);
            Ok(render_makefile_mode(
                &per_file_deps,
                &index,
                targets,
                line_style,
                config,
            ))
        }
    }
}

/// Extracts external module dependencies honoring `-no-alias-deps`, `-as-map`, `-map`, and `-impl`/`-intf`.
///
/// # Arguments
/// * `path` - Input file path.
/// * `source` - UTF-8 OCaml source text.
/// * `config` - Active [`DepConfig`].
/// * `alias_maps` - Loaded `-map` tables keyed by capitalized map module name.
///
/// # Returns
/// Sorted external module dependency set.
///
/// # Errors
/// Returns [`OlangError`] on syntax errors.
fn extract_unit_dependencies_configured(
    path: &Path,
    source: &str,
    config: &DepConfig,
    alias_maps: &BTreeMap<String, BTreeMap<String, String>>,
) -> OlangResult<BTreeSet<String>> {
    let self_mod = module_name_of_file(path);
    let mut bound = BTreeSet::from([self_mod.clone()]);
    let mut out = BTreeSet::new();
    let alias_policy = if config.alias_deps == DepAliasDepsPolicy::NoAliasDeps
        || config.as_map_mode == DepAsMapMode::AsMap
    {
        DepAliasDepsPolicy::NoAliasDeps
    } else {
        DepAliasDepsPolicy::TrackAliasDeps
    };
    let mut local_aliases: BTreeMap<String, String> = BTreeMap::new();

    match config.classify_file_kind(path) {
        DepFileKind::Interface => {
            let iface = parse_interface(path, source)?;
            let res = walk_top_sig_items(
                &iface.arena,
                &iface.items,
                alias_policy,
                &mut local_aliases,
                &mut bound,
                &mut out,
            );
            res?;
        }
        DepFileKind::Implementation => {
            let unit = parse_implementation(path, source)?;
            let res = walk_top_struct_items(
                &unit.arena,
                &unit.items,
                alias_policy,
                &mut local_aliases,
                &mut bound,
                &mut out,
            );
            res?;
        }
    }

    apply_alias_and_open_rewrites(
        &self_mod,
        alias_policy,
        &config.implicit_opens,
        &local_aliases,
        alias_maps,
        &mut out,
    );
    out.remove(&self_mod);
    Ok(out)
}

/// Walks top-level `.ml` structure items, deferring pure `module A = Target` aliases under `NoAliasDeps`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `items` - Top-level [`StructItemId`] slice.
/// * `alias_policy` - [`DepAliasDepsPolicy`] (`TrackAliasDeps` vs `NoAliasDeps`).
/// * `local_aliases` - Mutable `Short -> Target` deferred alias map.
/// * `bound` - Locally bound module names.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn walk_top_struct_items(
    arena: &AstArena,
    items: &[StructItemId],
    alias_policy: DepAliasDepsPolicy,
    local_aliases: &mut BTreeMap<String, String>,
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match alias_policy {
        DepAliasDepsPolicy::TrackAliasDeps => walk_struct_items(arena, items, bound, out),
        DepAliasDepsPolicy::NoAliasDeps => {
            for &id in items {
                if let Some((short, target)) = pure_struct_module_alias(arena, id)? {
                    local_aliases.insert(short, target);
                } else {
                    walk_struct_items(arena, &[id], bound, out)?;
                }
            }
            Ok(())
        }
    }
}

/// Walks top-level `.mli` signature items, deferring pure `module A = Target` aliases under `NoAliasDeps`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `items` - Top-level [`SigItemId`] slice.
/// * `alias_policy` - [`DepAliasDepsPolicy`] (`TrackAliasDeps` vs `NoAliasDeps`).
/// * `local_aliases` - Mutable `Short -> Target` deferred alias map.
/// * `bound` - Locally bound module names.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn walk_top_sig_items(
    arena: &AstArena,
    items: &[SigItemId],
    alias_policy: DepAliasDepsPolicy,
    local_aliases: &mut BTreeMap<String, String>,
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match alias_policy {
        DepAliasDepsPolicy::TrackAliasDeps => walk_sig_items(arena, items, bound, out),
        DepAliasDepsPolicy::NoAliasDeps => {
            for &id in items {
                if let Some((short, target)) = pure_sig_module_alias(arena, id)? {
                    local_aliases.insert(short, target);
                } else {
                    walk_sig_items(arena, &[id], bound, out)?;
                }
            }
            Ok(())
        }
    }
}

/// Checks whether a top-level [`StructItemId`] is a pure `module Short = Target` alias.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `id` - Candidate [`StructItemId`].
///
/// # Returns
/// `Ok(Some((short, target)))` for pure root module aliases, else `Ok(None)`.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn pure_struct_module_alias(
    arena: &AstArena,
    id: StructItemId,
) -> OlangResult<Option<(String, String)>> {
    if let StructItem::Module(mb) = &arena.get(id)?.kind
        && mb.params.is_empty()
        && mb.sig_ty.is_none()
        && let Some(short) = &mb.name
        && let ModExpr::Path(ModPath::Ident(target)) = &arena.get(mb.expr)?.kind
    {
        return Ok(Some((
            short.as_str().to_owned(),
            target.as_str().to_owned(),
        )));
    }
    Ok(None)
}

/// Checks whether a top-level [`SigItemId`] is a pure `module Short = Target` alias.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `id` - Candidate [`SigItemId`].
///
/// # Returns
/// `Ok(Some((short, target)))` for pure root module aliases, else `Ok(None)`.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn pure_sig_module_alias(arena: &AstArena, id: SigItemId) -> OlangResult<Option<(String, String)>> {
    if let SigItem::Module {
        name: Some(short),
        params,
        sig_ty,
    } = &arena.get(id)?.kind
        && params.is_empty()
        && let ModType::Alias(ModPath::Ident(target)) = &arena.get(*sig_ty)?.kind
    {
        return Ok(Some((
            short.as_str().to_owned(),
            target.as_str().to_owned(),
        )));
    }
    Ok(None)
}

/// Resolves deferred local module aliases, `-open` dependencies, and `-map` short-name translations.
///
/// # Arguments
/// * `self_mod` - Current file's capitalized module name.
/// * `alias_policy` - Whether `-no-alias-deps` / `-as-map` is active.
/// * `implicit_opens` - `-open <Mod>` slice.
/// * `local_aliases` - Deferred top-level `Short -> Target` aliases from the current file.
/// * `alias_maps` - Loaded `-map` tables keyed by map module name.
/// * `out` - Mutable external module dependency set.
fn apply_alias_and_open_rewrites(
    self_mod: &str,
    alias_policy: DepAliasDepsPolicy,
    implicit_opens: &[String],
    local_aliases: &BTreeMap<String, String>,
    alias_maps: &BTreeMap<String, BTreeMap<String, String>>,
    out: &mut BTreeSet<String>,
) {
    if !local_aliases.is_empty() {
        let current: Vec<String> = out.iter().cloned().collect();
        for name in current {
            if let Some(target) = local_aliases.get(&name) {
                out.remove(&name);
                out.insert(target.clone());
            }
        }
    }

    let mut active_maps: Vec<&BTreeMap<String, String>> = Vec::new();
    for (map_mod, mapping) in alias_maps {
        if out.contains(map_mod) {
            active_maps.push(mapping);
        }
    }
    for opened in implicit_opens {
        if opened != self_mod {
            if let Some(mapping) = alias_maps.get(opened) {
                active_maps.push(mapping);
                if alias_policy == DepAliasDepsPolicy::TrackAliasDeps {
                    out.insert(opened.clone());
                }
            } else {
                out.insert(opened.clone());
            }
        }
    }

    for mapping in active_maps {
        let snapshot: Vec<String> = out.iter().cloned().collect();
        for name in snapshot {
            if let Some(mapped) = mapping.get(&name) {
                out.remove(&name);
                out.insert(mapped.clone());
            }
        }
        if let Some(self_long) = mapping.get(self_mod) {
            out.remove(self_long);
        }
    }
}

/// Formats `path` according to `slash_style`.
///
/// # Arguments
/// * `path` - Path to format.
/// * `slash_style` - [`DepSlashStyle`].
///
/// # Returns
/// Display string (with `\` replaced by `/` under [`DepSlashStyle::ForwardSlash`]).
fn format_dep_path(path: &Path, slash_style: DepSlashStyle) -> String {
    let raw = path.display().to_string();
    match slash_style {
        DepSlashStyle::PlatformDefault => raw,
        DepSlashStyle::ForwardSlash => raw.replace('\\', "/"),
    }
}

/// Checks whether `fp` resides directly inside `dir` (non-recursive single-directory check).
///
/// # Arguments
/// * `fp` - Discovered file path.
/// * `dir` - `-I` or `-H` directory path.
///
/// # Returns
/// `true` iff `fp` is an immediate child file of `dir` (not inside any subdirectory of `dir`).
fn is_direct_child_of_dir(fp: &Path, dir: &Path) -> bool {
    let parent = fp.parent();
    if dir == Path::new(".") || dir.as_os_str().is_empty() {
        parent == Some(Path::new(".")) || parent == Some(Path::new(""))
    } else {
        parent == Some(dir)
    }
}

/// Presence descriptor for a discovered compilation unit in input files or `-I` / `-H` directories.
struct UnitPaths {
    /// Base path without extension (`dir/foo`).
    stem_path: PathBuf,
    /// Whether `<stem>.ml` exists (when `false`, unit is `.mli`-only or precompiled `.cmi`/`.ocmi`-only).
    has_ml: bool,
    /// Whether `<stem>.mli` (or `-intf-suffix`) source exists.
    has_mli: bool,
}

/// Indexes available `.ml` / `.mli` / `.cmi` / `.ocmi` stems across `files` and non-recursive `-I`/`-H` dirs.
///
/// # Arguments
/// * `files` - Explicit CLI input paths.
/// * `config` - [`DepConfig`] containing `include_dirs`, `hidden_include_dirs`, and overrides.
/// * `fs` - [`FsPort`].
///
/// # Returns
/// Map `ModuleName -> UnitPaths`.
fn build_unit_location_index(
    files: &[PathBuf],
    config: &DepConfig,
    fs: &dyn FsPort,
) -> BTreeMap<String, UnitPaths> {
    let mut map: BTreeMap<String, UnitPaths> = BTreeMap::new();
    let custom_intf = config
        .intf_suffix
        .as_deref()
        .map(|s| s.trim_start_matches('.'))
        .filter(|s| !s.is_empty());

    for f in files {
        let mname = module_name_of_file(f);
        let stem = f.with_extension("");
        let has_custom_mli = custom_intf.is_some_and(|sfx| fs.exists(&stem.with_extension(sfx)));
        let entry = map.entry(mname).or_insert_with(|| UnitPaths {
            has_ml: fs.exists(&stem.with_extension("ml")),
            has_mli: fs.exists(&stem.with_extension("mli")) || has_custom_mli,
            stem_path: stem,
        });
        match config.classify_file_kind(f) {
            DepFileKind::Interface => entry.has_mli = true,
            DepFileKind::Implementation => entry.has_ml = true,
        }
    }

    for dir in config
        .include_dirs
        .iter()
        .chain(&config.hidden_include_dirs)
    {
        for fp in fs.list_files_recursive(dir).unwrap_or_default() {
            if !is_direct_child_of_dir(&fp, dir) {
                continue;
            }
            let ext = fp.extension().and_then(|e| e.to_str()).unwrap_or("");
            let is_intf = ext == "mli" || custom_intf == Some(ext);
            let is_cmi = ext == "cmi" || ext == "ocmi";
            if ext != "ml" && !is_intf && !is_cmi {
                continue;
            }
            let mname = module_name_of_file(&fp);
            let stem = fp.with_extension("");
            let entry = map.entry(mname).or_insert_with(|| UnitPaths {
                stem_path: stem,
                has_ml: false,
                has_mli: false,
            });
            if ext == "ml" {
                entry.has_ml = true;
            } else if is_intf {
                entry.has_mli = true;
            }
        }
    }
    map
}

/// Renders `-modules` output (`<path>: Mod1 Mod2\n`).
///
/// # Arguments
/// * `per_file` - `(path, external_modules)` pairs.
/// * `slash_style` - [`DepSlashStyle`].
///
/// # Returns
/// Formatted string.
fn render_modules_mode(
    per_file: &[(PathBuf, BTreeSet<String>)],
    slash_style: DepSlashStyle,
) -> String {
    let mut out = String::new();
    for (path, deps) in per_file {
        let pstr = format_dep_path(path, slash_style);
        if deps.is_empty() {
            let _ = writeln!(out, "{pstr}:");
        } else {
            let joined: Vec<&str> = deps.iter().map(String::as_str).collect();
            let _ = writeln!(out, "{pstr}: {}", joined.join(" "));
        }
    }
    out
}

/// Renders `-sort` output via deterministic Kahn topological sorting (with `.mli` preceding sibling `.ml`).
///
/// # Arguments
/// * `per_file` - `(path, external_modules)` pairs.
/// * `config` - [`DepConfig`] governing file kind classification and `-slash`.
///
/// # Returns
/// Space-separated file list ending with `\n`.
///
/// # Errors
/// Returns [`OlangError::ToolGeneration`] if a dependency cycle exists among `per_file`.
fn render_sorted_mode(
    per_file: &[(PathBuf, BTreeSet<String>)],
    config: &DepConfig,
) -> OlangResult<String> {
    if per_file.is_empty() {
        return Ok(String::new());
    }
    let n = per_file.len();
    let mut iface_idx_by_mod = BTreeMap::new();
    let mut impl_idx_by_mod = BTreeMap::new();
    for (idx, (p, _)) in per_file.iter().enumerate() {
        let m = module_name_of_file(p);
        match config.classify_file_kind(p) {
            DepFileKind::Interface => {
                iface_idx_by_mod.insert(m, idx);
            }
            DepFileKind::Implementation => {
                impl_idx_by_mod.insert(m, idx);
            }
        }
    }

    let (adj, mut indeg) = build_sort_dag(per_file, config, &iface_idx_by_mod, &impl_idx_by_mod);
    let mut ready: BTreeSet<usize> = indeg
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| if d == 0 { Some(i) } else { None })
        .collect();
    let mut order = Vec::with_capacity(n);
    while let Some(&u) = ready.first() {
        let _ = ready.remove(&u);
        order.push(u);
        for v in adj.get(u).cloned().unwrap_or_default() {
            let _ = indeg.get_mut(v).map(|d| {
                *d = d.saturating_sub(1);
                if *d == 0 {
                    ready.insert(v);
                }
            });
        }
    }
    if order.len() != n {
        let cycle_path = per_file.first().map_or_default(|(p, _)| p.clone());
        return Err(OlangError::ToolGeneration {
            tool: "olang-dep",
            path: cycle_path,
            line: 1,
            column: 1,
            reason: String::from("cyclic module dependency detected during -sort"),
        });
    }
    let names: Vec<String> = order
        .into_iter()
        .filter_map(|i| {
            per_file
                .get(i)
                .map(|(p, _)| format_dep_path(p, config.slash_style))
        })
        .collect();
    Ok(format!("{}\n", names.join(" ")))
}

/// Builds adjacency and in-degree vectors for Kahn `-sort` ordering.
///
/// # Arguments
/// * `per_file` - `(path, external_modules)` pairs.
/// * `config` - [`DepConfig`].
/// * `iface_idx_by_mod` - Interface node index map.
/// * `impl_idx_by_mod` - Implementation node index map.
///
/// # Returns
/// `(adjacency_lists, indegrees)`.
fn build_sort_dag(
    per_file: &[(PathBuf, BTreeSet<String>)],
    config: &DepConfig,
    iface_idx_by_mod: &BTreeMap<String, usize>,
    impl_idx_by_mod: &BTreeMap<String, usize>,
) -> (Vec<Vec<usize>>, Vec<usize>) {
    let n = per_file.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indeg: Vec<usize> = vec![0; n];
    let add_edge = |u: usize, v: usize, g: &mut [Vec<usize>], deg: &mut [usize]| {
        let _ = g.get_mut(u).map(|neighbors| neighbors.push(v));
        let _ = deg.get_mut(v).map(|d| *d = d.saturating_add(1));
    };

    for (idx, (p, deps)) in per_file.iter().enumerate() {
        let self_m = module_name_of_file(p);
        let is_impl = config.classify_file_kind(p) == DepFileKind::Implementation;
        if is_impl && let Some(&mli_idx) = iface_idx_by_mod.get(&self_m) {
            add_edge(mli_idx, idx, &mut adj, &mut indeg);
        }
        for dep_m in deps {
            if let Some(&dep_mli) = iface_idx_by_mod.get(dep_m) {
                add_edge(dep_mli, idx, &mut adj, &mut indeg);
            }
            if is_impl && let Some(&dep_ml) = impl_idx_by_mod.get(dep_m) {
                add_edge(dep_ml, idx, &mut adj, &mut indeg);
            }
        }
    }
    (adj, indeg)
}

/// Renders Makefile rules (`foo.cmi:`, `foo.cmo:`, `foo.cmx:`, `foo.cmxs:`) for `per_file`.
///
/// # Arguments
/// * `per_file` - `(path, external_modules)` pairs.
/// * `index` - Known unit stem index.
/// * `targets` - [`DepTargetFilter`].
/// * `line_style` - [`DepLineStyle`].
/// * `config` - [`DepConfig`] governing `-all`, `-shared`, `-slash`, and `-impl`/`-intf`.
///
/// # Returns
/// Makefile dependency rules text.
fn render_makefile_mode(
    per_file: &[(PathBuf, BTreeSet<String>)],
    index: &BTreeMap<String, UnitPaths>,
    targets: DepTargetFilter,
    line_style: DepLineStyle,
    config: &DepConfig,
) -> String {
    let mut out = String::new();
    let slash = config.slash_style;
    for (path, deps) in per_file {
        let self_mod = module_name_of_file(path);
        let stem = path.with_extension("");
        if config.classify_file_kind(path) == DepFileKind::Interface {
            let mut prereqs = Vec::new();
            for dm in deps {
                if let Some(up) = index.get(dm) {
                    prereqs.push(format_dep_path(&up.stem_path.with_extension("cmi"), slash));
                }
            }
            let target = format_dep_path(&stem.with_extension("cmi"), slash);
            emit_make_rule(&mut out, &target, &prereqs, line_style);
            continue;
        }
        emit_impl_make_rules(
            &mut out,
            (&self_mod, &stem, deps),
            index,
            (targets, line_style),
            config,
        );
    }
    out
}

/// Appends `.cmo`, `.cmx`, and optional `.cmxs` Makefile rules for a single `.ml` implementation unit.
///
/// # Arguments
/// * `out` - Destination buffer.
/// * `unit` - `(self_mod, stem_path, external_deps)`.
/// * `index` - Known unit stem index.
/// * `style` - `(targets, line_style)` pair.
/// * `config` - [`DepConfig`].
fn emit_impl_make_rules(
    out: &mut String,
    unit: (&str, &Path, &BTreeSet<String>),
    index: &BTreeMap<String, UnitPaths>,
    style: (DepTargetFilter, DepLineStyle),
    config: &DepConfig,
) {
    let (self_mod, stem, deps) = unit;
    let (targets, line_style) = style;
    let slash = config.slash_style;
    let has_own_mli = index.get(self_mod).is_some_and(|u| u.has_mli);

    if targets != DepTargetFilter::NativeOnly {
        let mut bc_reqs = Vec::new();
        for dm in deps {
            if let Some(up) = index.get(dm) {
                bc_reqs.push(format_dep_path(&up.stem_path.with_extension("cmi"), slash));
            }
        }
        if has_own_mli {
            bc_reqs.push(format_dep_path(&stem.with_extension("cmi"), slash));
        }
        let cmo_target = format_dep_path(&stem.with_extension("cmo"), slash);
        emit_make_rule(out, &cmo_target, &bc_reqs, line_style);
    }

    if targets != DepTargetFilter::BytecodeOnly {
        let mut nat_reqs = Vec::new();
        for dm in deps {
            if let Some(up) = index.get(dm) {
                if up.has_ml {
                    if config.all_mode == DepAllMode::AllDependencies {
                        nat_reqs.push(format_dep_path(&up.stem_path.with_extension("cmi"), slash));
                    }
                    nat_reqs.push(format_dep_path(&up.stem_path.with_extension("cmx"), slash));
                } else {
                    nat_reqs.push(format_dep_path(&up.stem_path.with_extension("cmi"), slash));
                }
            }
        }
        if has_own_mli {
            nat_reqs.push(format_dep_path(&stem.with_extension("cmi"), slash));
        }
        let cmx_target = format_dep_path(&stem.with_extension("cmx"), slash);
        emit_make_rule(out, &cmx_target, &nat_reqs, line_style);
        if config.shared_mode == DepSharedMode::SharedPlugin {
            let mut cmxs_reqs = nat_reqs;
            cmxs_reqs.push(cmx_target);
            let cmxs_target = format_dep_path(&stem.with_extension("cmxs"), slash);
            emit_make_rule(out, &cmxs_target, &cmxs_reqs, line_style);
        }
    }
}

/// Appends one formatted Makefile rule `target: req1 req2` to `out`.
///
/// # Arguments
/// * `out` - Destination buffer.
/// * `target` - LHS target artifact path.
/// * `prereqs` - Ordered prerequisite paths.
/// * `line_style` - [`DepLineStyle`].
fn emit_make_rule(out: &mut String, target: &str, prereqs: &[String], line_style: DepLineStyle) {
    if prereqs.is_empty() {
        let _ = writeln!(out, "{target} :");
        return;
    }
    if line_style == DepLineStyle::OneLine {
        let _ = writeln!(out, "{target} : {}", prereqs.join(" "));
        return;
    }
    let mut col = target.len().saturating_add(2);
    let _ = write!(out, "{target} :");
    for req in prereqs {
        if col.saturating_add(1).saturating_add(req.len()) > 75 {
            out.push_str(" \\\n   ");
            col = 3;
        }
        let _ = write!(out, " {req}");
        col = col.saturating_add(1).saturating_add(req.len());
    }
    out.push('\n');
}
