// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! AST-scoped OCaml 5.5 dependency analyzer (`olang-dep`).
//!
//! `ocamldep`-compatible module dependency extractor and Kahn topological sorter supporting
//! `-modules`, `-sort`, `-native`, `-bytecode`, `-all`, `-shared`, `-one-line`, `-slash`,
//! `-as-map`, `-map <file>`, `-no-alias-deps`, `-pp <cmd>`, `-ppx <cmd>`, `-impl <file>`,
//! `-intf <file>`, `-intf-suffix <ext>`, `-I <dir>`, `-H <dir>`, and `-open <Mod>`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;
use olang_syntax::{
    ast::{
        AstArena, ClassExpr, ClassField, ClassSigField, ClassType, ConstructorArgs,
        ConstructorHead, ExceptionDeclKind, Expr, FuncParam, FunctionExpr, FunctorParam,
        LocalDeclItem, MatchRhs, ModExpr, ModPath, ModType, ObjectTypeField, Pattern,
        PolyVariantField, SigItem, StructItem, TypeDecl, TypeDeclKind, TypeExpr, WithConstraint,
    },
    parser::{parse_implementation, parse_interface},
};
use olang_types::compiler::{
    ClassExprId, ClassTypeId, ExprId, ModExprId, ModTypeId, PatId, SigItemId, StructItemId,
    TypeExprId, UpperIdent,
};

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

/// Records the root uppercase module name of `mp` into `out` if not in `bound`.
///
/// # Arguments
/// * `mp` - Inspected [`ModPath`].
/// * `bound` - Locally bound module names.
/// * `out` - Output external module set.
fn record_mod_path(mp: &ModPath, bound: &BTreeSet<String>, out: &mut BTreeSet<String>) {
    match mp {
        ModPath::Ident(u) => {
            if !bound.contains(u.as_str()) {
                out.insert(u.as_str().to_owned());
            }
        }
        ModPath::Dot(base, _) => record_mod_path(base, bound, out),
        ModPath::Apply(f, a) => {
            record_mod_path(f, bound, out);
            record_mod_path(a, bound, out);
        }
    }
}

/// Records an optional [`ModPath`] reference when `Some`.
///
/// # Arguments
/// * `mp` - Optional [`ModPath`].
/// * `bound` - Locally bound module names.
/// * `out` - Output external module set.
fn record_opt_mod_path(mp: Option<&ModPath>, bound: &BTreeSet<String>, out: &mut BTreeSet<String>) {
    let _ = mp.map(|p| record_mod_path(p, bound, out));
}

/// Inserts an optional [`UpperIdent`] module binder into `bound` when `Some`.
///
/// # Arguments
/// * `name` - Optional [`UpperIdent`].
/// * `bound` - Mutable locally bound module set.
fn bind_opt_upper(name: Option<&UpperIdent>, bound: &mut BTreeSet<String>) {
    let _ = name.map(|u| bound.insert(u.as_str().to_owned()));
}

/// Walks an optional [`TypeExprId`] when `Some`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `ty_opt` - Optional [`TypeExprId`].
/// * `bound` - Locally bound module names.
/// * `out` - Output external module set.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_opt_type_expr(
    arena: &AstArena,
    ty_opt: Option<TypeExprId>,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    if let Some(t) = ty_opt {
        walk_type_expr(arena, t, bound, out)?;
    }
    Ok(())
}

/// Walks an optional [`ExprId`] when `Some`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `expr_opt` - Optional [`ExprId`].
/// * `bound` - Locally bound module names.
/// * `out` - Output external module set.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_opt_expr(
    arena: &AstArena,
    expr_opt: Option<ExprId>,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    if let Some(e) = expr_opt {
        walk_expr(arena, e, bound, out)?;
    }
    Ok(())
}

/// Walks a [`FunctorParam`] list, extending `bound` for named parameters.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `param` - [`FunctorParam`].
/// * `bound` - Mutable locally bound module set.
/// * `out` - Output external module set.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_functor_param(
    arena: &AstArena,
    param: &FunctorParam,
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    if let FunctorParam::Named { name, sig_ty } = param {
        walk_mod_type(arena, *sig_ty, bound, out)?;
        bind_opt_upper(name.as_ref(), bound);
    }
    Ok(())
}

/// Walks a slice of [`StructItemId`]s collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `items` - Structure item handles.
/// * `bound` - Mutable locally bound module set.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on out-of-bounds arena handles.
fn walk_struct_items(
    arena: &AstArena,
    items: &[StructItemId],
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for &id in items {
        match &arena.get(id)?.kind {
            StructItem::Eval(e) => walk_expr(arena, *e, bound, out)?,
            StructItem::Value { bindings, .. } => {
                for b in bindings {
                    let mut inner = bound.clone();
                    walk_pat(arena, b.pat, &mut inner, out)?;
                    for p in &b.params {
                        walk_func_param(arena, p, &mut inner, out)?;
                    }
                    walk_expr(arena, b.expr, &inner, out)?;
                }
            }
            StructItem::External(ext) => walk_type_expr(arena, ext.ty, bound, out)?,
            StructItem::Type { decls, .. } => {
                for d in decls {
                    walk_type_decl(arena, d, bound, out)?;
                }
            }
            StructItem::TypeExt(te) => {
                record_opt_mod_path(te.path.module_path.as_ref(), bound, out);
                for c in &te.constructors {
                    walk_ctor_args(arena, &c.args, bound, out)?;
                    walk_opt_type_expr(arena, c.gadt_ret, bound, out)?;
                }
            }
            StructItem::Exception(ed) => walk_exception_kind(arena, &ed.kind, bound, out)?,
            StructItem::Module(mb) => {
                let mut inner = bound.clone();
                for fp in &mb.params {
                    walk_functor_param(arena, fp, &mut inner, out)?;
                }
                if let Some(st) = mb.sig_ty {
                    walk_mod_type(arena, st, &inner, out)?;
                }
                walk_mod_expr(arena, mb.expr, &inner, out)?;
                bind_opt_upper(mb.name.as_ref(), bound);
            }
            StructItem::RecModule(recs) => {
                for r in recs {
                    bound.insert(r.name.as_str().to_owned());
                }
                for r in recs {
                    walk_mod_type(arena, r.sig_ty, bound, out)?;
                    walk_mod_expr(arena, r.expr, bound, out)?;
                }
            }
            StructItem::ModuleType {
                sig_ty: Some(st), ..
            } => {
                walk_mod_type(arena, *st, bound, out)?;
            }
            StructItem::Open { expr, .. } | StructItem::Include(expr) => {
                walk_mod_expr(arena, *expr, bound, out)?;
            }
            StructItem::Class(cdecls) => {
                for cd in cdecls {
                    let mut inner = bound.clone();
                    for p in &cd.term_params {
                        walk_func_param(arena, p, &mut inner, out)?;
                    }
                    if let Some(ct) = cd.sig_ty {
                        walk_class_type(arena, ct, &inner, out)?;
                    }
                    walk_class_expr(arena, cd.body, &inner, out)?;
                }
            }
            StructItem::ClassType(ctdecls) => {
                for ctd in ctdecls {
                    walk_class_type(arena, ctd.body, bound, out)?;
                }
            }
            StructItem::ModuleType { sig_ty: None, .. }
            | StructItem::FloatingAttr(_)
            | StructItem::Extension { .. } => {}
        }
    }
    Ok(())
}

/// Walks a slice of [`SigItemId`]s collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `items` - Signature item handles.
/// * `bound` - Mutable locally bound module set.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on out-of-bounds arena handles.
fn walk_sig_items(
    arena: &AstArena,
    items: &[SigItemId],
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for &id in items {
        match &arena.get(id)?.kind {
            SigItem::Value { ty, .. } => walk_type_expr(arena, *ty, bound, out)?,
            SigItem::External(ext) => walk_type_expr(arena, ext.ty, bound, out)?,
            SigItem::Type { decls, .. } => {
                for d in decls {
                    walk_type_decl(arena, d, bound, out)?;
                }
            }
            SigItem::TypeExt(te) => {
                record_opt_mod_path(te.path.module_path.as_ref(), bound, out);
                for c in &te.constructors {
                    walk_ctor_args(arena, &c.args, bound, out)?;
                }
            }
            SigItem::Exception(ed) => walk_exception_kind(arena, &ed.kind, bound, out)?,
            SigItem::Module {
                name,
                params,
                sig_ty,
            } => {
                let mut inner = bound.clone();
                for fp in params {
                    walk_functor_param(arena, fp, &mut inner, out)?;
                }
                walk_mod_type(arena, *sig_ty, &inner, out)?;
                bind_opt_upper(name.as_ref(), bound);
            }
            SigItem::RecModule(recs) => {
                for (u, _) in recs {
                    bound.insert(u.as_str().to_owned());
                }
                for (_, st) in recs {
                    walk_mod_type(arena, *st, bound, out)?;
                }
            }
            SigItem::ModuleType {
                sig_ty: Some(st), ..
            }
            | SigItem::Include(st) => {
                walk_mod_type(arena, *st, bound, out)?;
            }
            SigItem::Open { path, .. } => record_mod_path(path, bound, out),
            SigItem::Class(cts) | SigItem::ClassType(cts) => {
                for ctd in cts {
                    walk_class_type(arena, ctd.body, bound, out)?;
                }
            }
            SigItem::ModuleType { sig_ty: None, .. }
            | SigItem::FloatingAttr(_)
            | SigItem::Extension { .. } => {}
        }
    }
    Ok(())
}

/// Walks a [`TypeDecl`] collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `decl` - [`TypeDecl`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_type_decl(
    arena: &AstArena,
    decl: &TypeDecl,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    if let Some(m) = decl.manifest {
        walk_type_expr(arena, m, bound, out)?;
    }
    match &decl.kind {
        TypeDeclKind::Variant(ctors) => {
            for c in ctors {
                walk_ctor_args(arena, &c.args, bound, out)?;
                if let Some(r) = c.gadt_ret {
                    walk_type_expr(arena, r, bound, out)?;
                }
            }
        }
        TypeDeclKind::Record(fields) => {
            for f in fields {
                walk_type_expr(arena, f.ty, bound, out)?;
            }
        }
        TypeDeclKind::Abstract | TypeDeclKind::Open | TypeDeclKind::External(_) => {}
    }
    for (t1, t2) in &decl.constraints {
        walk_type_expr(arena, *t1, bound, out)?;
        walk_type_expr(arena, *t2, bound, out)?;
    }
    Ok(())
}

/// Walks [`ConstructorArgs`] collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `args` - [`ConstructorArgs`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_ctor_args(
    arena: &AstArena,
    args: &ConstructorArgs,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match args {
        ConstructorArgs::Tuple(tys) => {
            for &t in tys {
                walk_type_expr(arena, t, bound, out)?;
            }
        }
        ConstructorArgs::InlineRecord(fields) => {
            for f in fields {
                walk_type_expr(arena, f.ty, bound, out)?;
            }
        }
    }
    Ok(())
}

/// Walks an [`ExceptionDeclKind`] collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `kind` - [`ExceptionDeclKind`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_exception_kind(
    arena: &AstArena,
    kind: &ExceptionDeclKind,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match kind {
        ExceptionDeclKind::Constructor { args, gadt_ret } => {
            walk_ctor_args(arena, args, bound, out)?;
            walk_opt_type_expr(arena, *gadt_ret, bound, out)?;
        }
        ExceptionDeclKind::Rebind(qid) => {
            record_opt_mod_path(qid.module_path.as_ref(), bound, out);
        }
    }
    Ok(())
}

/// Walks a [`TypeExprId`] collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `ty_id` - Type expression handle.
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_type_expr(
    arena: &AstArena,
    ty_id: TypeExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(ty_id)?.kind {
        TypeExpr::Any | TypeExpr::Var(_) | TypeExpr::Extension { .. } => {}
        TypeExpr::Tuple(items) => {
            for (_, t) in items {
                walk_type_expr(arena, *t, bound, out)?;
            }
        }
        TypeExpr::Arrow {
            domain, codomain, ..
        } => {
            walk_type_expr(arena, *domain, bound, out)?;
            walk_type_expr(arena, *codomain, bound, out)?;
        }
        TypeExpr::ModArrow { name, sig_ty, body } => {
            walk_mod_type(arena, *sig_ty, bound, out)?;
            let mut inner = bound.clone();
            inner.insert(name.as_str().to_owned());
            walk_type_expr(arena, *body, &inner, out)?;
        }
        TypeExpr::Constr { args, path } | TypeExpr::ClassPath { args, path } => {
            record_opt_mod_path(path.module_path.as_ref(), bound, out);
            for &a in args {
                walk_type_expr(arena, a, bound, out)?;
            }
        }
        TypeExpr::Object { fields, .. } => {
            for f in fields {
                match f {
                    ObjectTypeField::Method { ty, .. } | ObjectTypeField::Inherit(ty) => {
                        walk_type_expr(arena, *ty, bound, out)?;
                    }
                }
            }
        }
        TypeExpr::Alias { ty, .. } | TypeExpr::Poly { body: ty, .. } => {
            walk_type_expr(arena, *ty, bound, out)?;
        }
        TypeExpr::PolyVariant { fields, .. } => {
            for f in fields {
                match f {
                    PolyVariantField::Tag { payloads, .. } => {
                        for &t in payloads {
                            walk_type_expr(arena, t, bound, out)?;
                        }
                    }
                    PolyVariantField::Inherit(t) => walk_type_expr(arena, *t, bound, out)?,
                }
            }
        }
        TypeExpr::Package(pkg) => {
            record_opt_mod_path(pkg.path.module_path.as_ref(), bound, out);
            for (q, t) in &pkg.constraints {
                record_opt_mod_path(q.module_path.as_ref(), bound, out);
                walk_type_expr(arena, *t, bound, out)?;
            }
        }
    }
    Ok(())
}

/// Walks a [`ModTypeId`] collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `mt_id` - Module-type handle.
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_mod_type(
    arena: &AstArena,
    mt_id: ModTypeId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(mt_id)?.kind {
        ModType::Path(q) => record_opt_mod_path(q.module_path.as_ref(), bound, out),
        ModType::Sig(items) => {
            let mut inner = bound.clone();
            walk_sig_items(arena, items, &mut inner, out)?;
        }
        ModType::Functor { param, result } => {
            let mut inner = bound.clone();
            walk_functor_param(arena, param, &mut inner, out)?;
            walk_mod_type(arena, *result, &inner, out)?;
        }
        ModType::With { base, constraints } => {
            walk_mod_type(arena, *base, bound, out)?;
            for c in constraints {
                match c {
                    WithConstraint::TypeEq { ty, .. }
                    | WithConstraint::TypeSubst { ty, .. }
                    | WithConstraint::TypeRebind { manifest: ty, .. } => {
                        walk_type_expr(arena, *ty, bound, out)?;
                    }
                    WithConstraint::ModuleEq { target, .. }
                    | WithConstraint::ModuleSubst { target, .. } => {
                        record_mod_path(target, bound, out);
                    }
                    WithConstraint::ModuleTypeEq { sig_ty, .. }
                    | WithConstraint::ModuleTypeSubst { sig_ty, .. } => {
                        walk_mod_type(arena, *sig_ty, bound, out)?;
                    }
                }
            }
        }
        ModType::ModuleTypeOf(me) => walk_mod_expr(arena, *me, bound, out)?,
        ModType::Alias(mp) => record_mod_path(mp, bound, out),
        ModType::Extension { .. } => {}
    }
    Ok(())
}

/// Walks a [`ModExprId`] collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `me_id` - Module-expression handle.
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_mod_expr(
    arena: &AstArena,
    me_id: ModExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(me_id)?.kind {
        ModExpr::Path(mp) => record_mod_path(mp, bound, out),
        ModExpr::Struct(items) => {
            let mut inner = bound.clone();
            walk_struct_items(arena, items, &mut inner, out)?;
        }
        ModExpr::Functor { param, body } => {
            let mut inner = bound.clone();
            walk_functor_param(arena, param, &mut inner, out)?;
            walk_mod_expr(arena, *body, &inner, out)?;
        }
        ModExpr::Apply { functor, arg } => {
            walk_mod_expr(arena, *functor, bound, out)?;
            if let Some(a) = arg {
                walk_mod_expr(arena, *a, bound, out)?;
            }
        }
        ModExpr::Constraint { expr, sig_ty } => {
            walk_mod_expr(arena, *expr, bound, out)?;
            walk_mod_type(arena, *sig_ty, bound, out)?;
        }
        ModExpr::Unpack { expr, sig_ty } => {
            walk_expr(arena, *expr, bound, out)?;
            record_opt_mod_path(
                sig_ty
                    .as_ref()
                    .and_then(|pkg| pkg.path.module_path.as_ref()),
                bound,
                out,
            );
        }
        ModExpr::Extension { .. } => {}
    }
    Ok(())
}

/// Walks a [`FuncParam`], extending `bound` when `(module M : S)` is encountered.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `param` - [`FuncParam`].
/// * `bound` - Mutable locally bound module set.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_func_param(
    arena: &AstArena,
    param: &FuncParam,
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match param {
        FuncParam::Val { default, pat, .. } => {
            walk_opt_expr(arena, *default, bound, out)?;
            walk_pat(arena, *pat, bound, out)?;
        }
        FuncParam::Module { name, sig_ty } => {
            walk_mod_type(arena, *sig_ty, bound, out)?;
            bind_opt_upper(name.as_ref(), bound);
        }
        FuncParam::NewType(_) => {}
    }
    Ok(())
}

/// Walks a [`PatId`], extending `bound` if `(module M)` unpacks a first-class module.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `pat_id` - Pattern handle.
/// * `bound` - Mutable locally bound module set.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_pat(
    arena: &AstArena,
    pat_id: PatId,
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(pat_id)?.kind {
        Pattern::Alias { pat, .. }
        | Pattern::Attributed { pat, .. }
        | Pattern::Lazy(pat)
        | Pattern::Exception(pat) => {
            walk_pat(arena, *pat, bound, out)?;
        }
        Pattern::Tuple { items, .. } => {
            for (_, p) in items {
                walk_pat(arena, *p, bound, out)?;
            }
        }
        Pattern::Construct { ctor, arg, .. } => {
            match ctor {
                ConstructorHead::Named(q) => {
                    record_opt_mod_path(q.module_path.as_ref(), bound, out);
                }
                ConstructorHead::Cons(h, t) => {
                    walk_pat(arena, *h, bound, out)?;
                    walk_pat(arena, *t, bound, out)?;
                }
                ConstructorHead::Nil => {}
            }
            if let Some(a) = arg {
                walk_pat(arena, *a, bound, out)?;
            }
        }
        Pattern::PolyVariant { arg: Some(a), .. } => walk_pat(arena, *a, bound, out)?,
        Pattern::Record { fields, .. } => {
            for rf in fields {
                record_opt_mod_path(rf.field.module_path.as_ref(), bound, out);
                if let Some(p) = rf.pat {
                    walk_pat(arena, p, bound, out)?;
                }
            }
        }
        Pattern::Array { elems, .. } => {
            for &e in elems {
                walk_pat(arena, e, bound, out)?;
            }
        }
        Pattern::Or { left, right } => {
            walk_pat(arena, *left, bound, out)?;
            walk_pat(arena, *right, bound, out)?;
        }
        Pattern::Constraint { pat, ty } => {
            walk_pat(arena, *pat, bound, out)?;
            walk_type_expr(arena, *ty, bound, out)?;
        }
        Pattern::TypeDispatch(q) => record_opt_mod_path(q.module_path.as_ref(), bound, out),
        Pattern::UnpackModule { name, sig_ty } => {
            record_opt_mod_path(
                sig_ty
                    .as_ref()
                    .and_then(|pkg| pkg.path.module_path.as_ref()),
                bound,
                out,
            );
            bind_opt_upper(name.as_ref(), bound);
        }
        Pattern::Effect { eff_pat, cont_pat } => {
            walk_pat(arena, *eff_pat, bound, out)?;
            walk_pat(arena, *cont_pat, bound, out)?;
        }
        Pattern::Open { module_path, pat } => {
            record_mod_path(module_path, bound, out);
            walk_pat(arena, *pat, bound, out)?;
        }
        Pattern::Any
        | Pattern::Var(_)
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::PolyVariant { arg: None, .. }
        | Pattern::Extension { .. } => {}
    }
    Ok(())
}

/// Walks an [`ExprId`] collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `expr_id` - Expression handle.
/// * `bound` - Locally bound module names.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_expr(
    arena: &AstArena,
    expr_id: ExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(expr_id)?.kind {
        Expr::Ident(q) => record_opt_mod_path(q.module_path.as_ref(), bound, out),
        Expr::NewInstance(q) => record_opt_mod_path(q.module_path.as_ref(), bound, out),
        Expr::Constant(_) | Expr::PolyVariant { arg: None, .. } | Expr::Extension { .. } => {}
        Expr::Let { bindings, body, .. } => walk_let_expr(arena, bindings, *body, bound, out)?,
        Expr::LetOp {
            first, ands, body, ..
        } => walk_let_op_expr(arena, first, ands, *body, bound, out)?,
        Expr::LetLocalItem { item, body } => walk_local_item(arena, item, *body, bound, out)?,
        Expr::Function(FunctionExpr::Fun {
            params,
            ret_ty,
            body,
        }) => walk_fun_expr(arena, params, *ret_ty, *body, bound, out)?,
        Expr::Function(FunctionExpr::Cases(arms)) => walk_arms(arena, arms, bound, out)?,
        Expr::Apply { func, args } => walk_apply_expr(arena, *func, args, bound, out)?,
        Expr::Match { scrutinee, arms }
        | Expr::Try {
            body: scrutinee,
            arms,
        } => walk_match_or_try(arena, *scrutinee, arms, bound, out)?,
        Expr::Tuple(items) => walk_labeled_exprs(arena, items, bound, out)?,
        Expr::CloneObject(items) => walk_labeled_exprs(arena, items, bound, out)?,
        Expr::Construct { ctor, arg } => walk_construct_expr(arena, ctor, *arg, bound, out)?,
        Expr::PolyVariant { arg: Some(a), .. }
        | Expr::Assert(a)
        | Expr::Lazy(a)
        | Expr::SendMethod { recv: a, .. }
        | Expr::SetInstVar { value: a, .. }
        | Expr::Attributed { expr: a, .. } => walk_expr(arena, *a, bound, out)?,
        Expr::Record { base, fields } => walk_record_expr(arena, *base, fields, bound, out)?,
        Expr::Field { base, field } | Expr::AtomicLoc { base, field } => {
            walk_field_access(arena, *base, field, None, bound, out)?;
        }
        Expr::SetField { base, field, value } => {
            walk_field_access(arena, *base, field, Some(*value), bound, out)?;
        }
        Expr::Index {
            base,
            indices,
            assign,
            ..
        } => walk_index_expr(arena, *base, indices, *assign, bound, out)?,
        Expr::Array { elems, .. } => walk_expr_slice(arena, elems, bound, out)?,
        Expr::IfThenElse {
            cond,
            then_br,
            else_br,
        } => walk_if_expr(arena, *cond, *then_br, *else_br, bound, out)?,
        Expr::Sequence { first, second }
        | Expr::While {
            cond: first,
            body: second,
        } => walk_expr_slice(arena, &[*first, *second], bound, out)?,
        Expr::For {
            start,
            finish,
            body,
            ..
        } => walk_expr_slice(arena, &[*start, *finish, *body], bound, out)?,
        Expr::Constraint { expr, ty } => walk_coerce_expr(arena, *expr, None, *ty, bound, out)?,
        Expr::Coerce {
            expr,
            ground,
            target,
        } => walk_coerce_expr(arena, *expr, *ground, *target, bound, out)?,
        Expr::ImmediateObject(ob) => walk_object_body(arena, ob, bound, out)?,
        Expr::PackModule { expr, .. } => walk_mod_expr(arena, *expr, bound, out)?,
    }
    Ok(())
}

/// Walks every [`ExprId`] in `exprs`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `exprs` - Slice of expression handles.
/// * `bound` - Locally bound module names.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_expr_slice(
    arena: &AstArena,
    exprs: &[ExprId],
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for &e in exprs {
        walk_expr(arena, e, bound, out)?;
    }
    Ok(())
}

/// Walks `(label, ExprId)` pairs in tuples or `{< ... >}` object-clone expressions.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `items` - Slice of `(tag, ExprId)` pairs.
/// * `bound` - Locally bound module names.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_labeled_exprs<T>(
    arena: &AstArena,
    items: &[(T, ExprId)],
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for (_, e) in items {
        walk_expr(arena, *e, bound, out)?;
    }
    Ok(())
}

/// Walks `func arg1 ... argN` function application expressions.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `func` - Callee [`ExprId`].
/// * `args` - Application argument slice.
/// * `bound` - Locally bound module names.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_apply_expr(
    arena: &AstArena,
    func: ExprId,
    args: &[olang_syntax::ast::CallArg],
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    walk_expr(arena, func, bound, out)?;
    for a in args {
        walk_expr(arena, a.expr, bound, out)?;
    }
    Ok(())
}

/// Walks `match scrutinee with arms` or `try scrutinee with arms`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `scrutinee` - Scrutinee or `try` body [`ExprId`].
/// * `arms` - Match arm slice.
/// * `bound` - Locally bound module names.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_match_or_try(
    arena: &AstArena,
    scrutinee: ExprId,
    arms: &[olang_syntax::ast::MatchArm],
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    walk_expr(arena, scrutinee, bound, out)?;
    walk_arms(arena, arms, bound, out)
}

/// Walks `base.field`, `[%atomic.loc base.field]`, or `base.field <- value`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `base` - Base [`ExprId`].
/// * `field` - Qualified field identifier.
/// * `rhs` - Optional assigned [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_field_access(
    arena: &AstArena,
    base: ExprId,
    field: &olang_syntax::ast::QualIdent<olang_types::compiler::LowerIdent>,
    rhs: Option<ExprId>,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    walk_expr(arena, base, bound, out)?;
    record_opt_mod_path(field.module_path.as_ref(), bound, out);
    walk_opt_expr(arena, rhs, bound, out)
}

/// Walks `if cond then then_br [else else_br]`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `cond` - Condition [`ExprId`].
/// * `then_br` - `then` [`ExprId`].
/// * `else_br` - Optional `else` [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_if_expr(
    arena: &AstArena,
    cond: ExprId,
    then_br: ExprId,
    else_br: Option<ExprId>,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    walk_expr(arena, cond, bound, out)?;
    walk_expr(arena, then_br, bound, out)?;
    if let Some(eb) = else_br {
        walk_expr(arena, eb, bound, out)?;
    }
    Ok(())
}

/// Walks `let` / `let rec` value bindings and continuation body.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `bindings` - [`olang_syntax::ast::LetBinding`] slice.
/// * `body` - Continuation [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_let_expr(
    arena: &AstArena,
    bindings: &[olang_syntax::ast::LetBinding],
    body: ExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let mut inner = bound.clone();
    for b in bindings {
        walk_pat(arena, b.pat, &mut inner, out)?;
        for p in &b.params {
            walk_func_param(arena, p, &mut inner, out)?;
        }
        walk_expr(arena, b.expr, &inner, out)?;
    }
    walk_expr(arena, body, &inner, out)
}

/// Walks `let+ ... and+ ... in body` binding operators.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `first` - Head [`olang_syntax::ast::LetOpBinding`].
/// * `ands` - Additional `(op, binding)` clauses.
/// * `body` - Continuation [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_let_op_expr(
    arena: &AstArena,
    first: &olang_syntax::ast::LetOpBinding,
    ands: &[(String, olang_syntax::ast::LetOpBinding)],
    body: ExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let mut inner = bound.clone();
    walk_pat(arena, first.pat, &mut inner, out)?;
    walk_expr(arena, first.expr, bound, out)?;
    for (_, ab) in ands {
        walk_pat(arena, ab.pat, &mut inner, out)?;
        walk_expr(arena, ab.expr, bound, out)?;
    }
    walk_expr(arena, body, &inner, out)
}

/// Walks `fun params [: ret_ty] -> body`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `params` - Parameter list.
/// * `ret_ty` - Optional return [`TypeExprId`].
/// * `body` - Body [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_fun_expr(
    arena: &AstArena,
    params: &[FuncParam],
    ret_ty: Option<TypeExprId>,
    body: ExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let mut inner = bound.clone();
    for p in params {
        walk_func_param(arena, p, &mut inner, out)?;
    }
    walk_opt_type_expr(arena, ret_ty, &inner, out)?;
    walk_expr(arena, body, &inner, out)
}

/// Walks `(expr [: ground] :> target)` coercions.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `expr` - Inner [`ExprId`].
/// * `ground` - Optional ground [`TypeExprId`].
/// * `target` - Target [`TypeExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_coerce_expr(
    arena: &AstArena,
    expr: ExprId,
    ground: Option<TypeExprId>,
    target: TypeExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    walk_expr(arena, expr, bound, out)?;
    if let Some(g) = ground {
        walk_type_expr(arena, g, bound, out)?;
    }
    walk_type_expr(arena, target, bound, out)
}

/// Walks [`Expr::Construct`] heads and optional payload.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `ctor` - [`ConstructorHead`].
/// * `arg` - Optional payload [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_construct_expr(
    arena: &AstArena,
    ctor: &ConstructorHead<ExprId>,
    arg: Option<ExprId>,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match ctor {
        ConstructorHead::Named(q) => record_opt_mod_path(q.module_path.as_ref(), bound, out),
        ConstructorHead::Cons(h, t) => {
            walk_expr(arena, *h, bound, out)?;
            walk_expr(arena, *t, bound, out)?;
        }
        ConstructorHead::Nil => {}
    }
    walk_opt_expr(arena, arg, bound, out)
}

/// Walks [`Expr::Record`] base and field initializers.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `base` - Optional base record [`ExprId`].
/// * `fields` - Record field list.
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_record_expr(
    arena: &AstArena,
    base: Option<ExprId>,
    fields: &[olang_syntax::ast::RecordExprField],
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    walk_opt_expr(arena, base, bound, out)?;
    for rf in fields {
        record_opt_mod_path(rf.field.module_path.as_ref(), bound, out);
        walk_opt_expr(arena, rf.value, bound, out)?;
    }
    Ok(())
}

/// Walks [`Expr::Index`] base, indices, and optional assignment value.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `base` - Container [`ExprId`].
/// * `indices` - Index expression slice.
/// * `assign` - Optional RHS [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_index_expr(
    arena: &AstArena,
    base: ExprId,
    indices: &[ExprId],
    assign: Option<ExprId>,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    walk_expr(arena, base, bound, out)?;
    for &i in indices {
        walk_expr(arena, i, bound, out)?;
    }
    if let Some(v) = assign {
        walk_expr(arena, v, bound, out)?;
    }
    Ok(())
}

/// Walks `let <local_item> in body`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `item` - [`LocalDeclItem`].
/// * `body` - Continuation [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_local_item(
    arena: &AstArena,
    item: &LocalDeclItem,
    body: ExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let mut inner = bound.clone();
    match item {
        LocalDeclItem::Module(mb) => {
            walk_mod_expr(arena, mb.expr, &inner, out)?;
            bind_opt_upper(mb.name.as_ref(), &mut inner);
        }
        LocalDeclItem::Open { expr, .. } => walk_mod_expr(arena, *expr, &inner, out)?,
        LocalDeclItem::Type { decls, .. } => {
            for d in decls {
                walk_type_decl(arena, d, &inner, out)?;
            }
        }
        LocalDeclItem::ModuleType {
            sig_ty: Some(st), ..
        } => {
            walk_mod_type(arena, *st, &inner, out)?;
        }
        LocalDeclItem::Exception(ed) => walk_exception_kind(arena, &ed.kind, &inner, out)?,
        LocalDeclItem::Class(cs) => {
            for c in cs {
                walk_class_expr(arena, c.body, &inner, out)?;
            }
        }
        LocalDeclItem::ClassType(cts) => {
            for ct in cts {
                walk_class_type(arena, ct.body, &inner, out)?;
            }
        }
        LocalDeclItem::ModuleType { sig_ty: None, .. } => {}
    }
    walk_expr(arena, body, &inner, out)
}

/// Walks match/function arms collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `arms` - [`olang_syntax::ast::MatchArm`] slice.
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_arms(
    arena: &AstArena,
    arms: &[olang_syntax::ast::MatchArm],
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for arm in arms {
        let mut inner = bound.clone();
        walk_pat(arena, arm.pat, &mut inner, out)?;
        if let Some(g) = arm.guard {
            walk_expr(arena, g, &inner, out)?;
        }
        if let MatchRhs::Expr(e) = &arm.rhs {
            walk_expr(arena, *e, &inner, out)?;
        }
    }
    Ok(())
}

/// Walks an [`olang_syntax::ast::ObjectBody`].
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `ob` - [`olang_syntax::ast::ObjectBody`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_object_body(
    arena: &AstArena,
    ob: &olang_syntax::ast::ObjectBody,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for f in &ob.fields {
        walk_class_field(arena, f, bound, out)?;
    }
    Ok(())
}

/// Walks a single [`ClassField`].
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `field` - [`ClassField`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_class_field(
    arena: &AstArena,
    field: &ClassField,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match field {
        ClassField::Inherit { class_expr, .. } => {
            walk_class_expr(arena, *class_expr, bound, out)?;
        }
        ClassField::Val { ty, init, .. } => {
            walk_opt_type_expr(arena, *ty, bound, out)?;
            walk_opt_expr(arena, *init, bound, out)?;
        }
        ClassField::Method { params, body, .. } => {
            let mut inner = bound.clone();
            for p in params {
                walk_func_param(arena, p, &mut inner, out)?;
            }
            walk_opt_expr(arena, *body, &inner, out)?;
        }
        ClassField::Initializer(e) => walk_expr(arena, *e, bound, out)?,
        ClassField::Constraint(t1, t2) => {
            walk_type_expr(arena, *t1, bound, out)?;
            walk_type_expr(arena, *t2, bound, out)?;
        }
        ClassField::Attributed { field: sub, .. } => walk_class_field(arena, sub, bound, out)?,
        ClassField::FloatingAttr(_) | ClassField::Extension { .. } => {}
    }
    Ok(())
}

/// Walks a [`ClassExprId`].
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `ce_id` - Class expression handle.
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_class_expr(
    arena: &AstArena,
    ce_id: ClassExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(ce_id)?.kind {
        ClassExpr::Path { args, path } => {
            record_opt_mod_path(path.module_path.as_ref(), bound, out);
            for &t in args {
                walk_type_expr(arena, t, bound, out)?;
            }
        }
        ClassExpr::Structure(ob) => walk_object_body(arena, ob, bound, out)?,
        ClassExpr::Fun { param, body } => {
            let mut inner = bound.clone();
            walk_func_param(arena, param, &mut inner, out)?;
            walk_class_expr(arena, *body, &inner, out)?;
        }
        ClassExpr::Apply { class_expr, args } => {
            walk_class_expr(arena, *class_expr, bound, out)?;
            for a in args {
                walk_expr(arena, a.expr, bound, out)?;
            }
        }
        ClassExpr::Let { bindings, body, .. } => {
            let mut inner = bound.clone();
            for b in bindings {
                walk_pat(arena, b.pat, &mut inner, out)?;
                walk_expr(arena, b.expr, &inner, out)?;
            }
            walk_class_expr(arena, *body, &inner, out)?;
        }
        ClassExpr::Constraint {
            class_expr,
            class_ty,
        } => {
            walk_class_expr(arena, *class_expr, bound, out)?;
            walk_class_type(arena, *class_ty, bound, out)?;
        }
        ClassExpr::Extension { .. } => {}
    }
    Ok(())
}

/// Walks a [`ClassTypeId`].
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `ct_id` - Class-type handle.
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_class_type(
    arena: &AstArena,
    ct_id: ClassTypeId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(ct_id)?.kind {
        ClassType::Path { args, path } => {
            record_opt_mod_path(path.module_path.as_ref(), bound, out);
            for &t in args {
                walk_type_expr(arena, t, bound, out)?;
            }
        }
        ClassType::Signature { self_ty, fields } => {
            walk_opt_type_expr(arena, *self_ty, bound, out)?;
            for f in fields {
                walk_class_sig_field(arena, f, bound, out)?;
            }
        }
        ClassType::Arrow {
            domain, codomain, ..
        } => {
            walk_type_expr(arena, *domain, bound, out)?;
            walk_class_type(arena, *codomain, bound, out)?;
        }
        ClassType::Extension { .. } => {}
    }
    Ok(())
}

/// Walks a single [`ClassSigField`].
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `field` - [`ClassSigField`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`OlangError`] on invalid handles.
fn walk_class_sig_field(
    arena: &AstArena,
    field: &ClassSigField,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match field {
        ClassSigField::Inherit(ct) => walk_class_type(arena, *ct, bound, out)?,
        ClassSigField::Val { ty, .. } | ClassSigField::Method { ty, .. } => {
            walk_type_expr(arena, *ty, bound, out)?;
        }
        ClassSigField::Constraint(t1, t2) => {
            walk_type_expr(arena, *t1, bound, out)?;
            walk_type_expr(arena, *t2, bound, out)?;
        }
        ClassSigField::Attributed { field: sub, .. } => {
            walk_class_sig_field(arena, sub, bound, out)?;
        }
        ClassSigField::FloatingAttr(_) | ClassSigField::Extension { .. } => {}
    }
    Ok(())
}
