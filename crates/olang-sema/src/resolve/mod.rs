// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multi-namespace OCaml 5.5.2 lexical resolver, symbol table dumper, and standard prelude.
//!
//! Tracks bindings across all 8 OCaml namespaces (`Values`, `Types`, `Constructors`, `Labels`,
//! `Modules`, `ModuleTypes`, `Classes`, `ClassTypes`) plus object instance variables (`InstVars`),
//! recording every `DEF` and `REF` coordinate for `olang-fc1 -fdebug-dump-symbols`.

/// Multi-namespace lexical resolution,constructor/field disambiguation, and path lookup.
mod lexical_env;
/// OCaml 5.5.2 standard prelude core types, scalar/polymorphic operators, and Effect handlers.
pub mod prelude_core;
/// Pre-registered Atomic, Domain, Array/Iarray/Seq/List/Lazy, OO, and Bigarray prelude signatures.
mod prelude_stdlib;

use crate::types::ClassInfo;
use crate::types::CtorInfo;
use crate::types::FieldInfo;
use crate::types::ModuleSigBody;
use crate::types::SemSig;
use crate::types::SigId;
use crate::types::TypeArena;
use crate::types::TypeId;
use crate::types::TypeScheme;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::MutableFlag;
use olang_syntax::ast::OverrideFlag;
use olang_syntax::source_map::LogicalLocation;
use olang_syntax::source_map::SourceMap;
use olang_types::compiler::StampId;
use olang_types::compiler::SymbolId;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::fmt::Write as _;

pub use self::lexical_env::{mod_type_name_str, name_err, value_name_key};
pub use self::prelude_core::bootstrap_prelude;
pub(crate) use self::prelude_core::{arr, arr2};

/// All 8 OCaml lexical namespaces plus object instance variables.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Namespace {
    /// Core value and operator bindings (`let`, `val`, `external`, parameters).
    Value,
    /// Type constructors (`type t`).
    Type,
    /// Variant, GADT, and exception constructors (`Some`, `VNil`, `Not_found`).
    Constructor,
    /// Record field labels (`contents`, `effc`).
    Label,
    /// Modules and functors (`module M`).
    Module,
    /// Module types / signatures (`module type S`).
    ModuleType,
    /// Classes (`class c`).
    Class,
    /// Class types (`class type ct`).
    ClassType,
    /// Object/class instance variables (`val mutable x`).
    InstVar,
}

impl Namespace {
    /// Canonical namespace label for diagnostics and `-fdebug-dump-symbols`.
    ///
    /// # Returns
    /// Static namespace tag.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Value => "val",
            Self::Type => "type",
            Self::Constructor => "ctor",
            Self::Label => "field",
            Self::Module => "module",
            Self::ModuleType => "modtype",
            Self::Class => "class",
            Self::ClassType => "classtype",
            Self::InstVar => "ivar",
        }
    }

    /// Compact numeric namespace tag used in [`ModuleSigBody::item_spans`], [`ModuleSigBody::item_alerts`], and [`ModuleSigBody::item_docs`].
    ///
    /// # Returns
    /// Deterministic `1..=9` byte tag.
    #[must_use]
    pub const fn tag_u8(self) -> u8 {
        match self {
            Self::Type => 1,
            Self::Value => 2,
            Self::Constructor => 3,
            Self::Module => 4,
            Self::ModuleType => 5,
            Self::Class => 6,
            Self::ClassType => 7,
            Self::Label => 8,
            Self::InstVar => 9,
        }
    }

    /// Decodes a compact byte tag from [`Self::tag_u8`] back into a [`Namespace`].
    ///
    /// # Arguments
    /// * `tag` - Numeric namespace tag byte (`1..=9`).
    ///
    /// # Returns
    /// `Some(Namespace)` when `tag` is in `1..=9`, or `None` otherwise.
    #[must_use]
    pub const fn from_tag_u8(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::Type),
            2 => Some(Self::Value),
            3 => Some(Self::Constructor),
            4 => Some(Self::Module),
            5 => Some(Self::ModuleType),
            6 => Some(Self::Class),
            7 => Some(Self::ClassType),
            8 => Some(Self::Label),
            9 => Some(Self::InstVar),
            _ => None,
        }
    }
}

/// Diagnostic classification returned by type-directed constructor and record-field disambiguation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisambiguationOutcome {
    /// Selected the topmost visible lexical binding without ambiguity or shadowing override.
    Direct,
    /// Selected a shadowed or multi-field-intersected candidate via type context (`W42`).
    Disambiguated,
    /// Multiple distinct types in active lexical scope own the unannotated constructor/label (`W41`).
    Ambiguous,
    /// Resolved purely from `expected_owner`'s type declaration while out of lexical scope (`W40`).
    OutOfScope,
}

/// Strongly typed visibility toggle for `-H <dir>` hidden transitive dependency lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HiddenLookupMode {
    /// Hidden `-H` modules are visible during `.cmi`/`.ocmi` signature elaboration.
    Enabled,
    /// Hidden `-H` modules are invisible during user `.ml`/`.mli` checking.
    Disabled,
}

/// Tracked `open` / `open!` statement in a lexical scope for `W33`, `W44`, `W45`, and `W66`.
#[derive(Clone, Debug)]
pub struct TrackedOpen {
    /// Unique monotonic open statement identifier within [`LexicalEnv`].
    pub open_id: u32,
    /// Display name of the opened module.
    pub module_name: String,
    /// `Fresh` (`open`) vs `Override` (`open!`).
    pub override_flag: OverrideFlag,
    /// Source span of the `open` declaration or `let open` expression.
    pub span: SourceSpan,
}

/// Definition record stored in [`SymbolTable`] for `-fdebug-dump-symbols`.
#[derive(Clone, Debug)]
pub struct SymbolDef {
    /// Unique [`SymbolId`].
    pub id: SymbolId,
    /// Owning [`Namespace`].
    pub namespace: Namespace,
    /// Source-level identifier string.
    pub name: String,
    /// Logical definition location (`None` for prelude built-ins, skipped in user dumps).
    pub loc: Option<LogicalLocation>,
    /// Optional [`TypeScheme`] populated once type inference generalizes this symbol.
    pub scheme: Option<TypeScheme>,
}

/// Reference edge `use_loc -> def_id` recorded during resolution/typechecking.
#[derive(Clone, Debug)]
pub struct SymbolRef {
    /// Logical source location where the identifier was referenced.
    pub use_loc: LogicalLocation,
    /// Target [`SymbolId`] resolved at `use_loc`.
    pub def_id: SymbolId,
    /// Logical source location of the target definition.
    pub def_loc: LogicalLocation,
    /// Namespace of the target definition.
    pub namespace: Namespace,
    /// Source-level identifier of the target definition.
    pub name: String,
}

/// Deterministic `DEF` / `REF` symbol table for a compilation unit.
#[derive(Clone, Debug, Default)]
pub struct SymbolTable {
    /// Ordered symbol definitions indexed by `SymbolId::raw()`.
    defs: Vec<SymbolDef>,
    /// Ordered symbol references in source traversal order.
    refs: Vec<SymbolRef>,
    /// Per-symbol reference count (`def_id -> count`) used for unused-binding warnings (`W26`, `W27`, `W32..W39`, `W60`, `W67`, `W69`).
    ref_counts: BTreeMap<SymbolId, usize>,
}

impl SymbolTable {
    /// Creates an empty [`SymbolTable`].
    ///
    /// # Returns
    /// Fresh [`SymbolTable`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            defs: Vec::new(),
            refs: Vec::new(),
            ref_counts: BTreeMap::new(),
        }
    }

    /// Registers a new symbol definition and returns its [`SymbolId`].
    ///
    /// # Arguments
    /// * `namespace` - Symbol [`Namespace`].
    /// * `name` - Identifier text.
    /// * `loc` - `Some(LogicalLocation)` for user-defined symbols, `None` for prelude built-ins.
    /// * `scheme` - Optional initial [`TypeScheme`].
    ///
    /// # Returns
    /// Newly minted [`SymbolId`].
    pub fn record_def(
        &mut self,
        namespace: Namespace,
        name: impl Into<String>,
        loc: Option<LogicalLocation>,
        scheme: Option<TypeScheme>,
    ) -> SymbolId {
        let idx = u32::try_from(self.defs.len()).unwrap_or(u32::MAX);
        let id = SymbolId::new(idx);
        self.defs.push(SymbolDef {
            id,
            namespace,
            name: name.into(),
            loc,
            scheme,
        });
        id
    }

    /// Attaches or updates the inferred [`TypeScheme`] on an existing [`SymbolId`].
    ///
    /// # Arguments
    /// * `id` - Target [`SymbolId`].
    /// * `scheme` - Generalized [`TypeScheme`].
    pub fn update_scheme(&mut self, id: SymbolId, scheme: TypeScheme) {
        let idx = usize::try_from(id.raw()).unwrap_or(usize::MAX);
        if let Some(entry) = self.defs.get_mut(idx) {
            entry.scheme = Some(scheme);
        }
    }

    /// Records a reference from `use_loc` to `def_id` (when `def_id` is a user-defined symbol).
    ///
    /// # Arguments
    /// * `use_loc` - Reference [`LogicalLocation`].
    /// * `def_id` - Referenced [`SymbolId`].
    pub fn record_ref(&mut self, use_loc: LogicalLocation, def_id: SymbolId) {
        let idx = usize::try_from(def_id.raw()).unwrap_or(usize::MAX);
        if let Some(def) = self.defs.get(idx) {
            let entry = self.ref_counts.entry(def_id).or_insert(0);
            *entry = entry.saturating_add(1);
            if let Some(def_loc) = def.loc.clone() {
                self.refs.push(SymbolRef {
                    use_loc,
                    def_id,
                    def_loc,
                    namespace: def.namespace,
                    name: def.name.clone(),
                });
            }
        }
    }

    /// Returns the total number of recorded references targeting `id`.
    ///
    /// # Arguments
    /// * `id` - Target [`SymbolId`].
    ///
    /// # Returns
    /// Reference count (`0` if never referenced).
    #[must_use]
    pub fn ref_count_for(&self, id: SymbolId) -> usize {
        self.ref_counts.get(&id).copied().unwrap_or(0)
    }

    /// Reports whether `id` has been referenced at least once.
    ///
    /// # Arguments
    /// * `id` - Target [`SymbolId`].
    ///
    /// # Returns
    /// `true` if [`Self::ref_count_for`] is greater than `0`.
    #[must_use]
    pub fn is_referenced(&self, id: SymbolId) -> bool {
        self.ref_count_for(id) > 0
    }

    /// Borrows all recorded [`SymbolDef`] entries in definition order.
    ///
    /// # Returns
    /// Slice of [`SymbolDef`] records.
    #[must_use]
    pub fn defs(&self) -> &[SymbolDef] {
        &self.defs
    }

    /// Borrows all recorded [`SymbolRef`] edges in traversal order.
    ///
    /// # Returns
    /// Slice of [`SymbolRef`] records.
    #[must_use]
    pub fn refs(&self) -> &[SymbolRef] {
        &self.refs
    }

    /// Formats all user-defined `DEF` and `REF` records for `olang-fc1 -fdebug-dump-symbols`.
    ///
    /// # Arguments
    /// * `arena` - [`TypeArena`] used to render inferred [`TypeScheme`]s.
    ///
    /// # Returns
    /// Multi-line deterministic symbol dump string.
    #[must_use]
    pub fn format_dump(&self, arena: &TypeArena) -> String {
        let mut out = String::new();
        for def in &self.defs {
            if let Some(loc) = &def.loc {
                let kind_s = def.namespace.as_str();
                if let Some(scheme) = &def.scheme {
                    let ty_s = arena.format_scheme(scheme);
                    let _ = writeln!(
                        out,
                        "DEF {}:{} {} : {kind_s} {ty_s}",
                        loc.line.get(),
                        loc.column.get(),
                        def.name
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "DEF {}:{} {} : {kind_s}",
                        loc.line.get(),
                        loc.column.get(),
                        def.name
                    );
                }
            }
        }
        for r in &self.refs {
            let _ = writeln!(
                out,
                "REF {}:{} -> {}:{} ({} {})",
                r.use_loc.line.get(),
                r.use_loc.column.get(),
                r.def_loc.line.get(),
                r.def_loc.column.get(),
                r.namespace.as_str(),
                r.name
            );
        }
        out
    }
}

/// Value binding stored in a lexical [`ScopeFrame`].
#[derive(Clone, Debug)]
pub struct EnvValue {
    /// Generalized or monomorphic [`TypeScheme`].
    pub scheme: TypeScheme,
    /// Optional [`SymbolId`] for `REF` tracking.
    pub symbol_id: Option<SymbolId>,
}

/// Single lexical scope frame across all 8 OCaml namespaces + `InstVar`s.
#[derive(Clone, Debug, Default)]
pub struct ScopeFrame {
    /// `Values` namespace (`x`, `(+)`).
    pub values: BTreeMap<String, EnvValue>,
    /// `Types` namespace (`t -> StampId`).
    pub types: BTreeMap<String, (StampId, Option<SymbolId>)>,
    /// `Constructors` namespace (`Some -> CtorInfo`).
    pub ctors: BTreeMap<String, (CtorInfo, Option<SymbolId>)>,
    /// Ordered candidate stack per constructor name (oldest to newest) for type-directed disambiguation.
    pub ctor_candidates: BTreeMap<String, Vec<(CtorInfo, Option<SymbolId>)>>,
    /// `Labels` namespace (`contents -> FieldInfo`).
    pub fields: BTreeMap<String, FieldInfo>,
    /// Ordered candidate stack per record field name (oldest to newest) for type-directed disambiguation.
    pub field_candidates: BTreeMap<String, Vec<(FieldInfo, Option<SymbolId>)>>,
    /// `Modules` namespace (`M -> (StampId, SigId, Option<SymbolId>)`).
    pub modules: BTreeMap<String, (StampId, SigId, Option<SymbolId>)>,
    /// Deferred `-no-alias-deps` root module aliases (`bound_name -> target_root_module`) introduced in this scope.
    pub module_aliases: BTreeMap<String, String>,
    /// `ModuleTypes` namespace (`S -> (SigId, Option<SymbolId>)`).
    pub mod_types: BTreeMap<String, (SigId, Option<SymbolId>)>,
    /// `Classes` namespace (`c -> (ClassInfo, Option<SymbolId>)`).
    pub classes: BTreeMap<String, (ClassInfo, Option<SymbolId>)>,
    /// `ClassTypes` namespace (`ct -> (ClassInfo, Option<SymbolId>)`).
    pub class_types: BTreeMap<String, (ClassInfo, Option<SymbolId>)>,
    /// Object instance variables (`x -> (TypeId, MutableFlag, Option<SymbolId>)`).
    pub inst_vars: BTreeMap<String, (TypeId, MutableFlag, Option<SymbolId>)>,
    /// Locally abstract / rigid type names `(type a)` mapped directly to [`TypeId`].
    pub rigid_types: BTreeMap<String, TypeId>,
    /// Attached `[@@deprecated]` and `[@@alert]` annotations keyed by `(Namespace, item_name)`.
    pub alerts: BTreeMap<(Namespace, String), Vec<(String, String)>>,
    /// Origin `open_id` for bindings introduced via `open` / `open!` in this scope frame.
    pub binding_open_ids: BTreeMap<(Namespace, String), u32>,
    /// Active `open` / `open!` statements executed in this scope frame.
    pub tracked_opens: Vec<TrackedOpen>,
}

/// Multi-namespace lexical environment stack with non-empty root frame and `ModPath` projection.
#[derive(Clone, Debug, Default)]
pub struct LexicalEnv {
    /// Always-present root prelude/top-level frame.
    root: ScopeFrame,
    /// Nested lexical frames pushed inside `let`, `fun`, `match`, `struct`, and `object` scopes.
    nested: Vec<ScopeFrame>,
    /// Global lookup of module signatures by canonical module [`StampId`].
    module_by_stamp: BTreeMap<StampId, SigId>,
    /// OCaml 5.2+ `-H <dir>` hidden transitive dependency modules (`name -> (stamp, sig_id)`).
    hidden_modules: BTreeMap<String, (StampId, SigId)>,
    /// Whether hidden `-H` modules are currently resolvable (active ONLY during `.ocmi` loading).
    hidden_lookup_enabled: bool,
    /// Monotonic counter minting unique `open_id`s for `W33`/`W66` unused-open tracking.
    next_open_id: u32,
    /// Set of `open_id`s whose bindings have been referenced at least once.
    used_open_ids: BTreeSet<u32>,
    /// Active OCaml 5.x language and standard library target era enforced on external `Stdlib` modules.
    standard: olang_types::OcamlStandard,
    /// Canonical [`StampId`]s of preloaded prelude and `-I`/`-H` `.ocmi` modules subject to `Stdlib` era gates.
    preloaded_stdlib_stamps: BTreeSet<StampId>,
}

impl LexicalEnv {
    /// Creates an empty [`LexicalEnv`].
    ///
    /// # Returns
    /// Fresh [`LexicalEnv`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pushes a nested lexical [`ScopeFrame`].
    pub fn push_scope(&mut self) {
        self.nested.push(ScopeFrame::default());
    }

    /// Pops the innermost nested lexical [`ScopeFrame`] if any exists.
    pub fn pop_scope(&mut self) {
        let _ = self.nested.pop();
    }

    /// Returns a mutable reference to the innermost active [`ScopeFrame`].
    ///
    /// # Returns
    /// Mutable [`ScopeFrame`].
    pub fn top_mut(&mut self) -> &mut ScopeFrame {
        self.nested.last_mut().unwrap_or(&mut self.root)
    }

    /// Iterates active [`ScopeFrame`]s from innermost to root.
    ///
    /// # Returns
    /// Iterator yielding `&ScopeFrame` in reverse lexical order.
    fn frames_rev(&self) -> impl Iterator<Item = &ScopeFrame> {
        self.nested.iter().rev().chain(std::iter::once(&self.root))
    }

    /// Associates a module [`StampId`] with its [`SigId`].
    ///
    /// # Arguments
    /// * `stamp` - Module [`StampId`].
    /// * `sig_id` - Module [`SigId`].
    pub fn register_module_stamp(&mut self, stamp: StampId, sig_id: SigId) {
        self.module_by_stamp.insert(stamp, sig_id);
    }

    /// Reports whether `ident` is bound as a user-defined (non-prelude) module in any active scope frame.
    ///
    /// # Arguments
    /// * `ident` - Uppercase module identifier.
    ///
    /// # Returns
    /// `true` iff an active frame binds `ident` with `Some(SymbolId)`.
    #[must_use]
    pub fn has_local_user_module(&self, ident: &str) -> bool {
        self.frames_rev().any(|f| {
            f.modules
                .get(ident)
                .is_some_and(|(_, _, sym)| sym.is_some())
        })
    }

    /// Snapshots all root-scope module signatures (`Stdlib` prelude and `-I` `.ocmi` units).
    ///
    /// # Returns
    /// Ordered map from module identifier to its [`SigId`].
    #[must_use]
    pub fn root_module_sigs(&self) -> BTreeMap<String, SigId> {
        self.root
            .modules
            .iter()
            .map(|(k, &(_, sig_id, _))| (k.clone(), sig_id))
            .collect()
    }

    /// Registers a `-H <dir>` hidden module signature invisible to user source code.
    ///
    /// # Arguments
    /// * `name` - Capitalized OCaml module name.
    /// * `stamp` - Module [`StampId`].
    /// * `sig_id` - Elaborated [`SigId`].
    pub fn insert_hidden_module(&mut self, name: impl Into<String>, stamp: StampId, sig_id: SigId) {
        self.module_by_stamp.insert(stamp, sig_id);
        self.hidden_modules.insert(name.into(), (stamp, sig_id));
    }

    /// Enables or disables lookup of `-H <dir>` hidden modules during `.ocmi` elaboration.
    ///
    /// # Arguments
    /// * `mode` - [`HiddenLookupMode`] (`Enabled` vs `Disabled`).
    pub const fn set_hidden_lookup_mode(&mut self, mode: HiddenLookupMode) {
        self.hidden_lookup_enabled = matches!(mode, HiddenLookupMode::Enabled);
    }

    /// Returns the active [`olang_types::OcamlStandard`] enforced when resolving `Stdlib` modules.
    ///
    /// # Returns
    /// Configured [`olang_types::OcamlStandard`] target era.
    #[must_use]
    pub const fn standard(&self) -> olang_types::OcamlStandard {
        self.standard
    }

    /// Updates the active [`olang_types::OcamlStandard`] enforced when resolving `Stdlib` modules.
    ///
    /// # Arguments
    /// * `standard` - Target [`olang_types::OcamlStandard`] era (`V5_0`..`V5_5`).
    pub const fn set_standard(&mut self, standard: olang_types::OcamlStandard) {
        self.standard = standard;
    }

    /// Snapshots all currently registered root and `-H` hidden module [`StampId`]s as preloaded
    /// external `Stdlib` candidates subject to [`Self::standard`] era gating.
    pub fn snapshot_preloaded_stdlib_stamps(&mut self) {
        for &(stamp, _, _) in self.root.modules.values() {
            self.preloaded_stdlib_stamps.insert(stamp);
        }
        for &(stamp, _) in self.hidden_modules.values() {
            self.preloaded_stdlib_stamps.insert(stamp);
        }
    }

    /// Verifies that `module_name` was introduced on or before [`Self::standard`].
    ///
    /// # Arguments
    /// * `module_name` - Capitalized `Stdlib` module identifier (`"Dynarray"`, `"Iarray"`, etc.).
    /// * `source_map` - [`SourceMap`] used to resolve diagnostic coordinates.
    /// * `span` - [`SourceSpan`] of the module reference.
    ///
    /// # Errors
    /// Returns [`OlangError::UnsupportedOcamlStandard`] if `module_name` postdates [`Self::standard`].
    fn check_stdlib_module_era(
        &self,
        module_name: &str,
        source_map: &SourceMap,
        span: SourceSpan,
    ) -> OlangResult<()> {
        let min_std = olang_types::OcamlStandard::stdlib_module_min_standard(module_name);
        if !self.standard.supports(min_std) {
            let loc = source_map.resolve_offset(span.start());
            return Err(OlangError::UnsupportedOcamlStandard {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                feature: format!("Stdlib module `{module_name}`"),
                required_standard: min_std.as_token(),
                active_standard: self.standard.as_token(),
            });
        }
        Ok(())
    }

    /// Attaches `[@@deprecated]` / `[@@alert]` metadata to `(ns, name)` in the innermost scope.
    ///
    /// # Arguments
    /// * `ns` - Target [`Namespace`].
    /// * `name` - Unqualified identifier string.
    /// * `alerts` - Non-empty `(alert_name, message)` list.
    pub fn insert_alerts(
        &mut self,
        ns: Namespace,
        name: impl Into<String>,
        alerts: Vec<(String, String)>,
    ) {
        self.insert_alerts_owned(ns, name.into(), alerts);
    }

    /// Non-generic worker attaching non-empty `alerts` to `(ns, name)` in the innermost scope.
    ///
    /// # Arguments
    /// * `ns` - Target [`Namespace`].
    /// * `name` - Owned unqualified identifier string.
    /// * `alerts` - Candidate `(alert_name, message)` list.
    fn insert_alerts_owned(&mut self, ns: Namespace, name: String, alerts: Vec<(String, String)>) {
        if !alerts.is_empty() {
            self.top_mut().alerts.insert((ns, name), alerts);
        }
    }

    /// Looks up `[@@deprecated]` / `[@@alert]` annotations for an unqualified or module-qualified symbol.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`] for qualified module-path lookup.
    /// * `target` - Triple `(ns, module_path, name)` identifying the referenced item.
    /// * `source_map` - [`SourceMap`] for module path resolution.
    /// * `span` - Reference [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// Vector of `(alert_category, message)` pairs attached to the resolved item.
    pub fn lookup_item_alerts(
        &mut self,
        arena: &mut TypeArena,
        target: (Namespace, Option<&ModPath>, &str),
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> Vec<(String, String)> {
        let (ns, module_path, name) = target;
        if let Some(mp) = module_path {
            if let Ok((_, sig_id, _)) = self.resolve_mod_path(arena, mp, source_map, span, symbols)
                && let Ok(SemSig::Structure(body)) = arena.get_sig(sig_id)
                && let Some(found) = body.item_alerts.get(&(ns.tag_u8(), name.to_owned()))
            {
                return found.clone();
            }
            return Vec::new();
        }
        let key = (ns, name.to_owned());
        for frame in self.frames_rev() {
            if let Some(found) = frame.alerts.get(&key) {
                return found.clone();
            }
            let shadowed = match ns {
                Namespace::Value => frame.values.contains_key(name),
                Namespace::Type => frame.types.contains_key(name),
                Namespace::Constructor => frame.ctors.contains_key(name),
                Namespace::Label => frame.fields.contains_key(name),
                Namespace::Module => frame.modules.contains_key(name),
                Namespace::ModuleType => frame.mod_types.contains_key(name),
                Namespace::Class => frame.classes.contains_key(name),
                Namespace::ClassType => frame.class_types.contains_key(name),
                Namespace::InstVar => frame.inst_vars.contains_key(name),
            };
            if shadowed {
                break;
            }
        }
        Vec::new()
    }

    /// Returns registered `-H` hidden module `(StampId, SigId)` entries.
    ///
    /// # Returns
    /// Reference to the hidden module map.
    #[must_use]
    pub const fn hidden_module_sigs(&self) -> &BTreeMap<String, (StampId, SigId)> {
        &self.hidden_modules
    }

    /// Checks whether an unqualified value/operator `key` is bound in any active lexical frame.
    ///
    /// # Arguments
    /// * `key` - Canonical value/operator key (e.g. `".{}"`, `".()"`).
    ///
    /// # Returns
    /// `true` if bound in `self`.
    #[must_use]
    pub fn has_unqualified_value(&self, key: &str) -> bool {
        self.frames_rev().any(|f| f.values.contains_key(key))
    }

    /// Looks up a module signature by its canonical [`StampId`].
    ///
    /// # Arguments
    /// * `stamp` - Module [`StampId`].
    ///
    /// # Returns
    /// Optional [`SigId`].
    #[must_use]
    pub fn lookup_module_by_stamp(&self, stamp: StampId) -> Option<SigId> {
        self.module_by_stamp.get(&stamp).copied()
    }

    /// Binds a value in the innermost scope.
    ///
    /// # Arguments
    /// * `name` - Value or operator identifier string.
    /// * `scheme` - Generalized or monomorphic [`TypeScheme`].
    /// * `symbol_id` - Optional [`SymbolId`].
    pub fn insert_value(
        &mut self,
        name: impl Into<String>,
        scheme: TypeScheme,
        symbol_id: Option<SymbolId>,
    ) {
        let key = name.into();
        let top = self.top_mut();
        top.binding_open_ids
            .remove(&(Namespace::Value, key.clone()));
        top.alerts.remove(&(Namespace::Value, key.clone()));
        top.values.insert(key, EnvValue { scheme, symbol_id });
    }

    /// Binds a type constructor in the innermost scope.
    ///
    /// # Arguments
    /// * `name` - Type name.
    /// * `stamp` - Nominal/alias [`StampId`].
    /// * `symbol_id` - Optional [`SymbolId`].
    pub fn insert_type(
        &mut self,
        name: impl Into<String>,
        stamp: StampId,
        symbol_id: Option<SymbolId>,
    ) {
        let key = name.into();
        let top = self.top_mut();
        top.binding_open_ids.remove(&(Namespace::Type, key.clone()));
        top.alerts.remove(&(Namespace::Type, key.clone()));
        top.types.insert(key, (stamp, symbol_id));
    }

    /// Binds a locally abstract `(type a)` rigid [`TypeId`] in the innermost scope.
    ///
    /// # Arguments
    /// * `name` - Locally abstract type name.
    /// * `ty` - Skolem [`TypeId`].
    pub fn insert_rigid_type(&mut self, name: impl Into<String>, ty: TypeId) {
        self.top_mut().rigid_types.insert(name.into(), ty);
    }

    /// Binds a variant, GADT, or exception constructor in the innermost scope, appending to the
    /// per-identifier candidate stack for type-directed disambiguation.
    ///
    /// # Arguments
    /// * `info` - [`CtorInfo`] descriptor.
    /// * `symbol_id` - Optional [`SymbolId`].
    pub fn insert_ctor(&mut self, info: CtorInfo, symbol_id: Option<SymbolId>) {
        let key = info.name.clone();
        let top = self.top_mut();
        top.binding_open_ids
            .remove(&(Namespace::Constructor, key.clone()));
        top.alerts.remove(&(Namespace::Constructor, key.clone()));
        let stack = top.ctor_candidates.entry(key.clone()).or_default();
        stack.retain(|(prev, _)| prev.owner_stamp != info.owner_stamp);
        stack.push((info.clone(), symbol_id));
        top.ctors.insert(key, (info, symbol_id));
    }

    /// Binds a record field descriptor in the innermost scope, appending to the per-label
    /// candidate stack for type-directed disambiguation.
    ///
    /// # Arguments
    /// * `info` - [`FieldInfo`] descriptor.
    pub fn insert_field(&mut self, info: FieldInfo) {
        self.insert_field_with_symbol(info, None);
    }

    /// Binds a record field descriptor with an optional [`SymbolId`] for `W69` unused-field tracking.
    ///
    /// # Arguments
    /// * `info` - [`FieldInfo`] descriptor.
    /// * `symbol_id` - Optional [`SymbolId`] recorded when the field is read/matched.
    pub fn insert_field_with_symbol(&mut self, info: FieldInfo, symbol_id: Option<SymbolId>) {
        let key = info.name.clone();
        let top = self.top_mut();
        top.binding_open_ids
            .remove(&(Namespace::Label, key.clone()));
        top.alerts.remove(&(Namespace::Label, key.clone()));
        let stack = top.field_candidates.entry(key.clone()).or_default();
        stack.retain(|(prev, _)| prev.owner_stamp != info.owner_stamp);
        stack.push((info.clone(), symbol_id));
        top.fields.insert(key, info);
    }

    /// Binds a module in the innermost scope and indexes its `(stamp -> sig_id)`.
    ///
    /// # Arguments
    /// * `name` - Uppercase module name.
    /// * `stamp` - Module [`StampId`].
    /// * `sig_id` - Module [`SigId`].
    /// * `symbol_id` - Optional [`SymbolId`].
    pub fn insert_module(
        &mut self,
        name: impl Into<String>,
        stamp: StampId,
        sig_id: SigId,
        symbol_id: Option<SymbolId>,
    ) {
        let key = name.into();
        self.register_module_stamp(stamp, sig_id);
        let top = self.top_mut();
        top.binding_open_ids
            .remove(&(Namespace::Module, key.clone()));
        top.alerts.remove(&(Namespace::Module, key.clone()));
        top.modules.insert(key, (stamp, sig_id, symbol_id));
    }

    /// Binds a module type (`module type S = ...`) in the innermost scope.
    ///
    /// # Arguments
    /// * `name` - Module-type identifier string.
    /// * `sig_id` - Signature [`SigId`].
    /// * `symbol_id` - Optional [`SymbolId`].
    pub fn insert_mod_type(
        &mut self,
        name: impl Into<String>,
        sig_id: SigId,
        symbol_id: Option<SymbolId>,
    ) {
        let key = name.into();
        let top = self.top_mut();
        top.binding_open_ids
            .remove(&(Namespace::ModuleType, key.clone()));
        top.alerts.remove(&(Namespace::ModuleType, key.clone()));
        top.mod_types.insert(key, (sig_id, symbol_id));
    }

    /// Binds a class in the innermost scope.
    ///
    /// # Arguments
    /// * `info` - [`ClassInfo`] descriptor.
    /// * `symbol_id` - Optional [`SymbolId`].
    pub fn insert_class(&mut self, info: ClassInfo, symbol_id: Option<SymbolId>) {
        let key = info.name.clone();
        let top = self.top_mut();
        top.binding_open_ids
            .remove(&(Namespace::Class, key.clone()));
        top.alerts.remove(&(Namespace::Class, key.clone()));
        top.classes.insert(key, (info, symbol_id));
    }

    /// Binds a class type in the innermost scope.
    ///
    /// # Arguments
    /// * `info` - [`ClassInfo`] descriptor.
    /// * `symbol_id` - Optional [`SymbolId`].
    pub fn insert_class_type(&mut self, info: ClassInfo, symbol_id: Option<SymbolId>) {
        let key = info.name.clone();
        let top = self.top_mut();
        top.binding_open_ids
            .remove(&(Namespace::ClassType, key.clone()));
        top.alerts.remove(&(Namespace::ClassType, key.clone()));
        top.class_types.insert(key, (info, symbol_id));
    }

    /// Binds an object instance variable in the innermost scope.
    ///
    /// # Arguments
    /// * `name` - Instance variable identifier.
    /// * `ty` - Variable [`TypeId`].
    /// * `mutability` - `Immutable` vs `Mutable`.
    /// * `symbol_id` - Optional [`SymbolId`].
    pub fn insert_inst_var(
        &mut self,
        name: impl Into<String>,
        ty: TypeId,
        mutability: MutableFlag,
        symbol_id: Option<SymbolId>,
    ) {
        self.top_mut()
            .inst_vars
            .insert(name.into(), (ty, mutability, symbol_id));
    }

    /// Opens all bindings of a [`ModuleSigBody`] into the innermost [`ScopeFrame`].
    ///
    /// # Arguments
    /// * `body` - Opened [`ModuleSigBody`].
    pub fn open_sig_body(&mut self, body: &ModuleSigBody) {
        self.open_sig_body_with_tag(body, None);
    }

    /// Opens `body` into the innermost [`ScopeFrame`], tracking unused-open (`W33`/`W66`) and
    /// open-shadowing (`W44`/`W45`) diagnostics against active user-defined bindings.
    ///
    /// # Arguments
    /// * `body` - Opened [`ModuleSigBody`].
    /// * `module_name` - Display name of the opened module.
    /// * `override_flag` - `Fresh` (`open`) vs `Override` (`open!`).
    /// * `span` - [`SourceSpan`] of the `open` statement.
    ///
    /// # Returns
    /// Pair `(shadowed_identifiers, shadowed_labels_or_ctors)` for `W44` and `W45`.
    pub fn open_sig_body_tracked(
        &mut self,
        body: &ModuleSigBody,
        module_name: impl Into<String>,
        override_flag: OverrideFlag,
        span: SourceSpan,
    ) -> (Vec<String>, Vec<String>) {
        let shadowed = self.collect_open_shadows(body);
        let open_id = self.next_open_id;
        self.next_open_id = self.next_open_id.saturating_add(1);
        self.open_sig_body_with_tag(body, Some(open_id));
        self.top_mut().tracked_opens.push(TrackedOpen {
            open_id,
            module_name: module_name.into(),
            override_flag,
            span,
        });
        shadowed
    }

    /// Drains and returns all [`TrackedOpen`] statements in the innermost [`ScopeFrame`] whose
    /// bindings were never referenced (`W33` / `W66`).
    ///
    /// # Returns
    /// Unused [`TrackedOpen`] records in declaration order.
    pub fn take_unused_opens_in_top_scope(&mut self) -> Vec<TrackedOpen> {
        let tracked = std::mem::take(&mut self.top_mut().tracked_opens);
        tracked
            .into_iter()
            .filter(|o| !self.used_open_ids.contains(&o.open_id))
            .collect()
    }

    /// Checks which user-defined identifiers (`W44`) and constructors/labels (`W45`) in active
    /// scopes will be shadowed by opening `body`.
    ///
    /// # Arguments
    /// * `body` - [`ModuleSigBody`] about to be opened.
    ///
    /// # Returns
    /// Pair `(shadowed_identifiers, shadowed_labels_or_ctors)`.
    fn collect_open_shadows(&self, body: &ModuleSigBody) -> (Vec<String>, Vec<String>) {
        let mut idents = Vec::new();
        let mut labels_ctors = Vec::new();
        for k in body.values.keys() {
            if self.has_user_ident_in_scope(OpenShadowNs::Value, k) {
                idents.push(format!("value identifier {k}"));
            }
        }
        for k in body.types.keys() {
            if self.has_user_ident_in_scope(OpenShadowNs::Type, k) {
                idents.push(format!("type identifier {k}"));
            }
        }
        for k in body.modules.keys() {
            if self.has_user_ident_in_scope(OpenShadowNs::Module, k) {
                idents.push(format!("module identifier {k}"));
            }
        }
        for k in body.mod_types.keys() {
            if self.has_user_ident_in_scope(OpenShadowNs::ModuleType, k) {
                idents.push(format!("module type identifier {k}"));
            }
        }
        for k in body.classes.keys() {
            if self.has_user_ident_in_scope(OpenShadowNs::Class, k) {
                idents.push(format!("class identifier {k}"));
            }
        }
        for k in body.class_types.keys() {
            if self.has_user_ident_in_scope(OpenShadowNs::ClassType, k) {
                idents.push(format!("class type identifier {k}"));
            }
        }
        let mut seen_ctors = BTreeSet::new();
        for k in body.ctors.keys().chain(body.ctor_candidates.keys()) {
            if seen_ctors.insert(k.as_str())
                && self.has_user_ident_in_scope(OpenShadowNs::Constructor, k)
            {
                labels_ctors.push(format!("constructor {k}"));
            }
        }
        let mut seen_fields = BTreeSet::new();
        for k in body.fields.keys().chain(body.field_candidates.keys()) {
            if seen_fields.insert(k.as_str())
                && self.has_user_ident_in_scope(OpenShadowNs::Label, k)
            {
                labels_ctors.push(format!("label {k}"));
            }
        }
        (idents, labels_ctors)
    }

    /// Reports whether `(ns, name)` has a user-defined (non-prelude) binding in any active frame.
    ///
    /// # Arguments
    /// * `ns` - Module-openable [`OpenShadowNs`].
    /// * `name` - Unqualified identifier.
    ///
    /// # Returns
    /// `true` if a user-defined or previously opened binding exists in `self.nested` or `self.root`.
    fn has_user_ident_in_scope(&self, ns: OpenShadowNs, name: &str) -> bool {
        for frame in self.nested.iter().rev() {
            if frame_contains_ns(frame, ns, name) {
                return true;
            }
        }
        let root_has_sym = match ns {
            OpenShadowNs::Value => self
                .root
                .values
                .get(name)
                .is_some_and(|v| v.symbol_id.is_some()),
            OpenShadowNs::Type => self
                .root
                .types
                .get(name)
                .is_some_and(|&(_, sym)| sym.is_some()),
            OpenShadowNs::Constructor => self
                .root
                .ctors
                .get(name)
                .is_some_and(|&(_, sym)| sym.is_some()),
            OpenShadowNs::Label => self
                .root
                .field_candidates
                .get(name)
                .is_some_and(|v| v.iter().any(|(_, sym)| sym.is_some())),
            OpenShadowNs::Module => self
                .root
                .modules
                .get(name)
                .is_some_and(|&(_, _, sym)| sym.is_some()),
            OpenShadowNs::ModuleType => self
                .root
                .mod_types
                .get(name)
                .is_some_and(|&(_, sym)| sym.is_some()),
            OpenShadowNs::Class => self
                .root
                .classes
                .get(name)
                .is_some_and(|&(_, sym)| sym.is_some()),
            OpenShadowNs::ClassType => self
                .root
                .class_types
                .get(name)
                .is_some_and(|&(_, sym)| sym.is_some()),
        };
        root_has_sym
            || self
                .root
                .binding_open_ids
                .contains_key(&(ns.into_namespace(), name.to_owned()))
    }

    /// Records `open_id` provenance for `(ns, name)` in the active top lexical frame when `Some`.
    ///
    /// # Arguments
    /// * `ns` - Bound [`Namespace`].
    /// * `name` - Bound identifier key.
    /// * `open_id` - Optional `open` statement provenance ID.
    fn tag_top_open_binding(&mut self, ns: Namespace, name: String, open_id: Option<u32>) {
        if let Some(oid) = open_id {
            self.top_mut().binding_open_ids.insert((ns, name), oid);
        }
    }

    /// Imports variant/extension constructors and record field labels from `body` into the top frame.
    ///
    /// # Arguments
    /// * `body` - Opened [`ModuleSigBody`].
    /// * `open_id` - Optional `open` statement provenance ID for `W33`/`W66` tracking.
    fn open_sig_ctors_and_fields(&mut self, body: &ModuleSigBody, open_id: Option<u32>) {
        let mut opened_ctor_names = BTreeSet::new();
        for (name, stack) in &body.ctor_candidates {
            opened_ctor_names.insert(name.clone());
            for c in stack {
                self.insert_ctor(c.clone(), None);
            }
            if let Some(top_c) = body.ctors.get(name) {
                self.insert_ctor(top_c.clone(), None);
            }
            self.tag_top_open_binding(Namespace::Constructor, name.clone(), open_id);
        }
        for (name, c) in &body.ctors {
            if !opened_ctor_names.contains(name) {
                self.insert_ctor(c.clone(), None);
                self.tag_top_open_binding(Namespace::Constructor, name.clone(), open_id);
            }
        }
        for ext_c in &body.ext_ctors {
            self.insert_ctor(ext_c.clone(), None);
            self.tag_top_open_binding(Namespace::Constructor, ext_c.name.clone(), open_id);
        }
        let mut opened_field_names = BTreeSet::new();
        for (name, stack) in &body.field_candidates {
            opened_field_names.insert(name.clone());
            for f in stack {
                self.insert_field(f.clone());
            }
            if let Some(top_f) = body.fields.get(name) {
                self.insert_field(top_f.clone());
            }
            self.tag_top_open_binding(Namespace::Label, name.clone(), open_id);
        }
        for (name, f) in &body.fields {
            if !opened_field_names.contains(name) {
                self.insert_field(f.clone());
                self.tag_top_open_binding(Namespace::Label, name.clone(), open_id);
            }
        }
    }

    /// Internal helper opening `body` into `self.top_mut()` with an optional `open_id` provenance tag.
    ///
    /// # Arguments
    /// * `body` - Opened [`ModuleSigBody`].
    /// * `open_id` - Optional `open` statement ID for `W33`/`W66` tracking.
    fn open_sig_body_with_tag(&mut self, body: &ModuleSigBody, open_id: Option<u32>) {
        for (k, v) in &body.values {
            self.insert_value(k.clone(), v.scheme.clone(), v.symbol_id);
            self.tag_top_open_binding(Namespace::Value, k.clone(), open_id);
        }
        for (k, &stamp) in &body.types {
            self.insert_type(k.clone(), stamp, None);
            self.tag_top_open_binding(Namespace::Type, k.clone(), open_id);
        }
        self.open_sig_ctors_and_fields(body, open_id);
        for (k, m) in &body.modules {
            if let Some(target) = body.module_aliases.get(k) {
                if target != k {
                    self.top_mut()
                        .module_aliases
                        .insert(k.clone(), target.clone());
                    self.tag_top_open_binding(Namespace::Module, k.clone(), open_id);
                }
                continue;
            }
            self.insert_module(k.clone(), m.stamp, m.sig_id, None);
            self.tag_top_open_binding(Namespace::Module, k.clone(), open_id);
        }
        for (k, &st) in &body.mod_types {
            self.insert_mod_type(k.clone(), st, None);
            self.tag_top_open_binding(Namespace::ModuleType, k.clone(), open_id);
        }
        for c in body.classes.values() {
            let cname = c.name.clone();
            self.insert_class(c.clone(), None);
            self.tag_top_open_binding(Namespace::Class, cname, open_id);
        }
        for ct in body.class_types.values() {
            let ctname = ct.name.clone();
            self.insert_class_type(ct.clone(), None);
            self.tag_top_open_binding(Namespace::ClassType, ctname, open_id);
        }
        for ((tag, name), alerts) in &body.item_alerts {
            if let Some(ns) = Namespace::from_tag_u8(*tag) {
                self.insert_alerts(ns, name.clone(), alerts.clone());
            }
        }
    }
}

/// Module-exportable subset of [`Namespace`] checked during `open` shadowing (`W44`/`W45`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpenShadowNs {
    /// Values (`let`, `val`, `external`).
    Value,
    /// Types (`type`).
    Type,
    /// Variant and exception constructors.
    Constructor,
    /// Record field labels.
    Label,
    /// Modules (`module`).
    Module,
    /// Module types (`module type`).
    ModuleType,
    /// Classes (`class`).
    Class,
    /// Class types (`class type`).
    ClassType,
}

impl OpenShadowNs {
    /// Converts this open-shadowing namespace into its full [`Namespace`] counterpart.
    ///
    /// # Returns
    /// Corresponding [`Namespace`] variant.
    const fn into_namespace(self) -> Namespace {
        match self {
            Self::Value => Namespace::Value,
            Self::Type => Namespace::Type,
            Self::Constructor => Namespace::Constructor,
            Self::Label => Namespace::Label,
            Self::Module => Namespace::Module,
            Self::ModuleType => Namespace::ModuleType,
            Self::Class => Namespace::Class,
            Self::ClassType => Namespace::ClassType,
        }
    }
}

/// Checks whether `frame` binds `name` inside `ns`.
///
/// # Arguments
/// * `frame` - [`ScopeFrame`] to inspect.
/// * `ns` - Target [`OpenShadowNs`].
/// * `name` - Unqualified identifier string.
///
/// # Returns
/// `true` if `frame` contains `name` in `ns`.
fn frame_contains_ns(frame: &ScopeFrame, ns: OpenShadowNs, name: &str) -> bool {
    match ns {
        OpenShadowNs::Value => frame.values.contains_key(name),
        OpenShadowNs::Type => frame.types.contains_key(name),
        OpenShadowNs::Constructor => frame.ctors.contains_key(name),
        OpenShadowNs::Label => frame.fields.contains_key(name),
        OpenShadowNs::Module => frame.modules.contains_key(name),
        OpenShadowNs::ModuleType => frame.mod_types.contains_key(name),
        OpenShadowNs::Class => frame.classes.contains_key(name),
        OpenShadowNs::ClassType => frame.class_types.contains_key(name),
    }
}

/// Formats a [`ModPath`] into a canonical dotted/applicative path string (`"M.N"` or `"F(A)"`).
///
/// # Arguments
/// * `mp` - Surface [`ModPath`].
///
/// # Returns
/// Canonical display path string.
#[must_use]
pub fn format_mod_path(mp: &ModPath) -> String {
    match mp {
        ModPath::Ident(u) => u.as_str().to_owned(),
        ModPath::Dot(parent, sub) => format!("{}.{}", format_mod_path(parent), sub.as_str()),
        ModPath::Apply(f, a) => format!("{}({})", format_mod_path(f), format_mod_path(a)),
    }
}
