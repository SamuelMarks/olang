// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multi-namespace OCaml 5.5.2 lexical resolver, symbol table dumper, and standard prelude.
//!
//! Tracks bindings across all 8 OCaml namespaces (`Values`, `Types`, `Constructors`, `Labels`,
//! `Modules`, `ModuleTypes`, `Classes`, `ClassTypes`) plus object instance variables (`InstVars`),
//! recording every `DEF` and `REF` coordinate for `olang-fc1 -fdebug-dump-symbols`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use olang_error::{OlangError, OlangResult};
use olang_syntax::{
    ast::{
        ClosedFlag, InjectivityFlag, ModPath, ModTypeName, MutableFlag, OverrideFlag, ParamLabel,
        PrivateFlag, QualIdent, ValueName, Variance,
    },
    lexer::Keyword,
    source_map::{LogicalLocation, SourceMap},
};
use olang_types::{
    compiler::{LabelIdent, LowerIdent, StampId, SymbolId, TypeLevel, UpperIdent},
    span::SourceSpan,
};

use crate::types::{
    AtomicFieldFlag, ClassInfo, CtorInfo, CtorPayload, FieldInfo, GadtFlag, ModuleSigBody,
    ObjRowState, PrimTy, SemFunctorParam, SemSig, SemTypeKind, SigId, SigModuleEntry,
    SigValueEntry, Ty, TypeArena, TypeDeclInfo, TypeId, TypeScheme, UnboxedFlag, builtin_stamps,
};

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

    /// Looks up a locally abstract rigid `(type a)` binding in scope.
    ///
    /// # Arguments
    /// * `name` - Unqualified lowercase type name.
    ///
    /// # Returns
    /// `Some(TypeId)` if `name` is an active `(type a)` skolem.
    #[must_use]
    pub fn lookup_rigid_type(&self, name: &str) -> Option<TypeId> {
        for frame in self.frames_rev() {
            if let Some(&ty) = frame.rigid_types.get(name) {
                return Some(ty);
            }
        }
        None
    }

    /// Looks up an object instance variable in scope.
    ///
    /// # Arguments
    /// * `name` - Instance variable name.
    ///
    /// # Returns
    /// Optional `(TypeId, MutableFlag, Option<SymbolId>)`.
    #[must_use]
    pub fn lookup_inst_var(&self, name: &str) -> Option<(TypeId, MutableFlag, Option<SymbolId>)> {
        for frame in self.frames_rev() {
            if let Some(entry) = frame.inst_vars.get(name) {
                return Some(*entry);
            }
        }
        None
    }

    /// Resolves an unqualified uppercase module identifier `ident` across lexical frames and `-H` hidden units.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `ident` - Uppercase module name.
    /// * `source_map` - [`SourceMap`] for diagnostics and `REF` recording.
    /// * `span` - [`SourceSpan`] of the reference.
    /// * `symbols` - [`SymbolTable`] to record module `REF`s.
    ///
    /// # Returns
    /// Triple `(module_stamp, sig_id, formatted_path)`.
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if `ident` is unbound.
    fn resolve_mod_ident(
        &mut self,
        arena: &mut TypeArena,
        ident: &str,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<(StampId, SigId, String)> {
        let mut resolved_ident = ident.to_owned();
        let mut alias_oid: Option<u32> = None;
        for frame in self.frames_rev() {
            if frame.modules.contains_key(resolved_ident.as_str()) {
                break;
            }
            if let Some(target) = frame.module_aliases.get(resolved_ident.as_str()) {
                alias_oid = frame
                    .binding_open_ids
                    .get(&(Namespace::Module, resolved_ident.clone()))
                    .copied();
                resolved_ident.clone_from(target);
                break;
            }
        }
        let lookup_key = resolved_ident.as_str();
        let mut found_mod: Option<(StampId, SigId, Option<SymbolId>, Option<u32>)> = None;
        for frame in self.frames_rev() {
            if let Some(&(stamp, sig_id, sym_opt)) = frame.modules.get(lookup_key) {
                let oid = frame
                    .binding_open_ids
                    .get(&(Namespace::Module, lookup_key.to_owned()))
                    .copied()
                    .or(alias_oid);
                found_mod = Some((stamp, sig_id, sym_opt, oid));
                break;
            }
        }
        if let Some((stamp, sig_id, sym_opt, oid_opt)) = found_mod {
            if sym_opt.is_none() && self.preloaded_stdlib_stamps.contains(&stamp) {
                self.check_stdlib_module_era(lookup_key, source_map, span)?;
            }
            if let Some(oid) = oid_opt {
                self.used_open_ids.insert(oid);
            }
            if let Some(sym) = sym_opt {
                symbols.record_ref(source_map.resolve_offset(span.start()), sym);
            } else {
                arena.activate_cmi_module(lookup_key)?;
            }
            return Ok((stamp, sig_id, ident.to_owned()));
        }
        if self.hidden_lookup_enabled
            && let Some(&(stamp, sig_id)) = self.hidden_modules.get(lookup_key)
        {
            arena.activate_cmi_module(lookup_key)?;
            return Ok((stamp, sig_id, ident.to_owned()));
        }
        self.check_stdlib_module_era(lookup_key, source_map, span)?;
        Err(name_err(
            source_map,
            span,
            ident,
            "module",
            "unbound module",
        ))
    }

    /// Resolves an applicative functor path application `func_path(arg_path)` into `(StampId, SigId, display)`.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `paths` - Pair `(func_path, arg_path)` of applied [`ModPath`]s.
    /// * `source_map` - [`SourceMap`] for diagnostics.
    /// * `span` - [`SourceSpan`] of the application.
    /// * `symbols` - [`SymbolTable`] to record module `REF`s.
    ///
    /// # Returns
    /// Triple `(app_stamp, instantiated_sig_id, formatted_path)`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if the callee is not an applicative functor or argument subsumption fails.
    fn resolve_mod_apply(
        &mut self,
        arena: &mut TypeArena,
        paths: (&ModPath, &ModPath),
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<(StampId, SigId, String)> {
        let (func_path, arg_path) = paths;
        let (f_stamp, f_sig, f_name) =
            self.resolve_mod_path(arena, func_path, source_map, span, symbols)?;
        let (a_stamp, a_sig, a_name) =
            self.resolve_mod_path(arena, arg_path, source_map, span, symbols)?;
        let SemSig::Functor { param, result } = arena.get_sig(f_sig)?.clone() else {
            return Err(name_err(
                source_map,
                span,
                &f_name,
                "module",
                "module path is not an applicative functor",
            ));
        };
        let SemFunctorParam::Named {
            param_stamp,
            sig_id: param_sig,
            ..
        } = param
        else {
            return Err(name_err(
                source_map,
                span,
                &f_name,
                "module",
                "generative functor cannot appear in type path",
            ));
        };
        let app_display = format!("{f_name}({a_name})");
        crate::modules::check_arena_sig_subsumption(arena, a_sig, param_sig, source_map, span)?;
        let app_stamp = arena.applicative_stamp(f_stamp, a_stamp, "$mod");
        let inst_sig = crate::modules::substitute_functor_result_sig(
            arena,
            result,
            &crate::modules::FunctorSubstSpec {
                param_stamp,
                formal_param_sig: Some(param_sig),
                arg_sig: a_sig,
                functor_stamp: f_stamp,
                arg_stamp: a_stamp,
                display_prefix: &app_display,
                applicative: true,
            },
        )?;
        self.register_module_stamp(app_stamp, inst_sig);
        Ok((app_stamp, inst_sig, app_display))
    }

    /// Resolves a structured [`ModPath`] (`M`, `M.N`, or applicative `F(A)`) to `(StampId, SigId, display_prefix)`.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `path` - Target [`ModPath`].
    /// * `source_map` - [`SourceMap`] for error reporting.
    /// * `span` - [`SourceSpan`] of the reference.
    /// * `symbols` - [`SymbolTable`] to record module `REF`s.
    ///
    /// # Returns
    /// Triple `(module_stamp, sig_id, formatted_path)`.
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if any module component is unbound or invalid.
    pub fn resolve_mod_path(
        &mut self,
        arena: &mut TypeArena,
        path: &ModPath,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<(StampId, SigId, String)> {
        match path {
            ModPath::Ident(u) => {
                self.resolve_mod_ident(arena, u.as_str(), source_map, span, symbols)
            }
            ModPath::Dot(parent, sub) => {
                let (parent_stamp, parent_sig, parent_name) =
                    self.resolve_mod_path(arena, parent, source_map, span, symbols)?;
                if parent_name == "Stdlib" && self.preloaded_stdlib_stamps.contains(&parent_stamp) {
                    self.check_stdlib_module_era(sub.as_str(), source_map, span)?;
                }
                let SemSig::Structure(body) = arena.get_sig(parent_sig)?.clone() else {
                    return Err(name_err(
                        source_map,
                        span,
                        sub.as_str(),
                        "module",
                        "cannot project submodule out of functor",
                    ));
                };
                let Some(entry) = body.modules.get(sub.as_str()) else {
                    return Err(name_err(
                        source_map,
                        span,
                        sub.as_str(),
                        "module",
                        "unbound submodule",
                    ));
                };
                if let Some(alias_root) = body.module_aliases.get(sub.as_str()) {
                    let (a_stamp, a_sig, _) =
                        self.resolve_mod_ident(arena, alias_root, source_map, span, symbols)?;
                    return Ok((a_stamp, a_sig, format!("{parent_name}.{}", sub.as_str())));
                }
                Ok((
                    entry.stamp,
                    entry.sig_id,
                    format!("{parent_name}.{}", sub.as_str()),
                ))
            }
            ModPath::Apply(func_path, arg_path) => {
                self.resolve_mod_apply(arena, (func_path, arg_path), source_map, span, symbols)
            }
        }
    }

    /// Resolves a qualified or unqualified value (`x`, `M.x`, `(+)`).
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `qval` - Qualified [`ValueName`].
    /// * `source_map` - [`SourceMap`] for diagnostics and `REF` recording.
    /// * `span` - Reference [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// Resolved [`TypeScheme`].
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if unbound.
    pub fn resolve_value(
        &mut self,
        arena: &mut TypeArena,
        qval: &QualIdent<ValueName>,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<TypeScheme> {
        let key = value_name_key(&qval.name);
        if let Some(mp) = &qval.module_path {
            let (_, sig_id, _) = self.resolve_mod_path(arena, mp, source_map, span, symbols)?;
            let SemSig::Structure(body) = arena.get_sig(sig_id)? else {
                return Err(name_err(
                    source_map,
                    span,
                    &key,
                    "value",
                    "expected structure",
                ));
            };
            let Some(v) = body.values.get(&key) else {
                return Err(name_err(
                    source_map,
                    span,
                    &key,
                    "value",
                    "unbound module value",
                ));
            };
            if let Some(sym) = v.symbol_id {
                symbols.record_ref(source_map.resolve_offset(span.start()), sym);
            }
            return Ok(v.scheme.clone());
        }
        let mut found_val: Option<(TypeScheme, Option<SymbolId>, Option<u32>)> = None;
        for frame in self.frames_rev() {
            if let Some(v) = frame.values.get(&key) {
                let oid = frame
                    .binding_open_ids
                    .get(&(Namespace::Value, key.clone()))
                    .copied();
                found_val = Some((v.scheme.clone(), v.symbol_id, oid));
                break;
            }
        }
        if let Some((scheme, sym_opt, oid_opt)) = found_val {
            if let Some(oid) = oid_opt {
                self.used_open_ids.insert(oid);
            }
            if let Some(sym) = sym_opt {
                symbols.record_ref(source_map.resolve_offset(span.start()), sym);
            }
            return Ok(scheme);
        }
        Err(name_err(source_map, span, &key, "value", "unbound value"))
    }

    /// Resolves a qualified or unqualified type constructor (`int`, `'a list`, `M.t`, `F(A).t`).
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `qtype` - Qualified type [`LowerIdent`].
    /// * `source_map` - [`SourceMap`] for diagnostics.
    /// * `span` - Reference [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// Pair `(StampId, display_name)`.
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if unbound.
    pub fn resolve_type_stamp(
        &mut self,
        arena: &mut TypeArena,
        qtype: &QualIdent<LowerIdent>,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<(StampId, String)> {
        let raw = qtype.name.as_str();
        if let Some(mp) = &qtype.module_path {
            let (_, sig_id, mod_disp) =
                self.resolve_mod_path(arena, mp, source_map, span, symbols)?;
            let SemSig::Structure(body) = arena.get_sig(sig_id)? else {
                return Err(name_err(
                    source_map,
                    span,
                    raw,
                    "type",
                    "expected structure",
                ));
            };
            let Some(&stamp) = body.types.get(raw) else {
                return Err(name_err(
                    source_map,
                    span,
                    raw,
                    "type",
                    "unbound module type",
                ));
            };
            let disp = arena
                .get_type_decl(stamp)
                .map_or_else(|| format!("{mod_disp}.{raw}"), |d| d.display_name.clone());
            return Ok((stamp, disp));
        }
        let mut found_ty: Option<(StampId, Option<SymbolId>, Option<u32>)> = None;
        for frame in self.frames_rev() {
            if let Some(&(stamp, sym_opt)) = frame.types.get(raw) {
                let oid = frame
                    .binding_open_ids
                    .get(&(Namespace::Type, raw.to_owned()))
                    .copied();
                found_ty = Some((stamp, sym_opt, oid));
                break;
            }
        }
        if let Some((stamp, sym_opt, oid_opt)) = found_ty {
            if let Some(oid) = oid_opt {
                self.used_open_ids.insert(oid);
            }
            if let Some(sym) = sym_opt {
                symbols.record_ref(source_map.resolve_offset(span.start()), sym);
            }
            let disp = arena
                .get_type_decl(stamp)
                .map_or_else(|| raw.to_owned(), |d| d.display_name.clone());
            return Ok((stamp, disp));
        }
        Err(name_err(
            source_map,
            span,
            raw,
            "type",
            "unbound type constructor",
        ))
    }

    /// Resolves a variant, GADT, or exception constructor (`Some`, `M.Tag`).
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `qctor` - Qualified constructor [`UpperIdent`].
    /// * `source_map` - [`SourceMap`].
    /// * `span` - Reference [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// Cloned [`CtorInfo`].
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if unbound.
    pub fn resolve_ctor(
        &mut self,
        arena: &mut TypeArena,
        qctor: &QualIdent<UpperIdent>,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<CtorInfo> {
        self.resolve_ctor_with_expected(arena, qctor, None, source_map, span, symbols)
    }

    /// Resolves a variant, GADT, or exception constructor, supporting type-directed disambiguation via `expected_owner`.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `qctor` - Qualified or unqualified constructor [`UpperIdent`].
    /// * `expected_owner` - Optional expected variant [`StampId`].
    /// * `source_map` - [`SourceMap`].
    /// * `span` - Reference [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// Cloned [`CtorInfo`].
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if unbound.
    pub fn resolve_ctor_with_expected(
        &mut self,
        arena: &mut TypeArena,
        qctor: &QualIdent<UpperIdent>,
        expected_owner: Option<StampId>,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<CtorInfo> {
        let (info, _) = self.resolve_ctor_with_expected_and_diag(
            arena,
            qctor,
            expected_owner,
            source_map,
            span,
            symbols,
        )?;
        Ok(info)
    }

    /// Resolves a module-qualified constructor `mp.raw` with type-directed disambiguation diagnostics.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `target` - Pair `(module_path, ctor_name)` to resolve.
    /// * `expected_owner` - Optional expected owning variant [`StampId`].
    /// * `loc` - Pair `(source_map, span)` for error reporting.
    /// * `symbols` - [`SymbolTable`] to record module `REF`s.
    ///
    /// # Returns
    /// Pair `(CtorInfo, DisambiguationOutcome)`.
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if the module path or constructor is unbound.
    fn resolve_qualified_ctor_with_diag(
        &mut self,
        arena: &mut TypeArena,
        target: (&ModPath, &str),
        expected_owner: Option<StampId>,
        loc: (&SourceMap, SourceSpan),
        symbols: &mut SymbolTable,
    ) -> OlangResult<(CtorInfo, DisambiguationOutcome)> {
        let (mp, raw) = target;
        let (source_map, span) = loc;
        let (_, sig_id, _) = self.resolve_mod_path(arena, mp, source_map, span, symbols)?;
        let SemSig::Structure(body) = arena.get_sig(sig_id)?.clone() else {
            return Err(name_err(
                source_map,
                span,
                raw,
                "constructor",
                "expected structure",
            ));
        };
        let candidates = body.lookup_ctor_candidates(raw);
        if let Some(owner_stamp) = expected_owner {
            if let Some((idx, found)) = candidates
                .iter()
                .enumerate()
                .find(|(_, c)| c.owner_stamp == owner_stamp)
            {
                let outcome = if idx == 0 {
                    DisambiguationOutcome::Direct
                } else {
                    DisambiguationOutcome::Disambiguated
                };
                return Ok((found.clone(), outcome));
            }
            if body.types.values().any(|&st| st == owner_stamp)
                && let Some(decl) = arena.get_type_decl(owner_stamp)
                && let SemTypeKind::Variant(ctors) = &decl.kind
                && let Some(found) = ctors.iter().find(|c| c.name == raw)
            {
                return Ok((found.clone(), DisambiguationOutcome::Disambiguated));
            }
        }
        if let Some(first) = candidates.first() {
            let outcome = if expected_owner.is_none() && candidates.len() > 1 {
                DisambiguationOutcome::Ambiguous
            } else {
                DisambiguationOutcome::Direct
            };
            return Ok((first.clone(), outcome));
        }
        Err(name_err(
            source_map,
            span,
            raw,
            "constructor",
            "unbound constructor",
        ))
    }

    /// Resolves a constructor across candidate stacks with `W40`/`W41`/`W42` disambiguation diagnostics.
    ///
    /// Supports qualified `M.Foo`, unqualified lexical candidate stacks, and `type +=` extensible
    /// constructors, returning both [`CtorInfo`] and [`DisambiguationOutcome`].
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `qctor` - Qualified or unqualified constructor [`UpperIdent`].
    /// * `expected_owner` - Optional expected owning variant [`StampId`].
    /// * `source_map` - [`SourceMap`].
    /// * `span` - Reference [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// Pair `(CtorInfo, DisambiguationOutcome)`.
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if unbound.
    pub fn resolve_ctor_with_expected_and_diag(
        &mut self,
        arena: &mut TypeArena,
        qctor: &QualIdent<UpperIdent>,
        expected_owner: Option<StampId>,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<(CtorInfo, DisambiguationOutcome)> {
        let raw = qctor.name.as_str();
        if let Some(mp) = &qctor.module_path {
            return self.resolve_qualified_ctor_with_diag(
                arena,
                (mp, raw),
                expected_owner,
                (source_map, span),
                symbols,
            );
        }

        let mut lex_candidates: Vec<(CtorInfo, Option<SymbolId>, Option<u32>, usize)> = Vec::new();
        let mut seen_owners = BTreeSet::new();
        for (frame_idx, frame) in self.frames_rev().enumerate() {
            let oid = frame
                .binding_open_ids
                .get(&(Namespace::Constructor, raw.to_owned()))
                .copied();
            if let Some(stack) = frame.ctor_candidates.get(raw) {
                for (info, sym_opt) in stack.iter().rev() {
                    if seen_owners.insert(info.owner_stamp) {
                        lex_candidates.push((info.clone(), *sym_opt, oid, frame_idx));
                    }
                }
            }
            if let Some((info, sym_opt)) = frame.ctors.get(raw)
                && seen_owners.insert(info.owner_stamp)
            {
                lex_candidates.push((info.clone(), *sym_opt, oid, frame_idx));
            }
        }

        if let Some(owner_stamp) = expected_owner {
            if let Some((idx, (info, sym_opt, oid_opt, _))) = lex_candidates
                .iter()
                .enumerate()
                .find(|(_, (c, _, _, _))| c.owner_stamp == owner_stamp)
            {
                if let Some(oid) = *oid_opt {
                    self.used_open_ids.insert(oid);
                }
                if let Some(sym) = *sym_opt {
                    symbols.record_ref(source_map.resolve_offset(span.start()), sym);
                }
                let outcome = if idx == 0 {
                    DisambiguationOutcome::Direct
                } else {
                    DisambiguationOutcome::Disambiguated
                };
                return Ok((info.clone(), outcome));
            }
            if let Some(decl) = arena.get_type_decl(owner_stamp)
                && let SemTypeKind::Variant(ctors) = &decl.kind
                && let Some(found) = ctors.iter().find(|c| c.name == raw)
            {
                return Ok((found.clone(), DisambiguationOutcome::OutOfScope));
            }
        }

        if let Some((first_info, sym_opt, oid_opt, first_frame_idx)) = lex_candidates.first() {
            if let Some(oid) = *oid_opt {
                self.used_open_ids.insert(oid);
            }
            if let Some(sym) = *sym_opt {
                symbols.record_ref(source_map.resolve_offset(span.start()), sym);
            }
            let same_frame_user_count = lex_candidates
                .iter()
                .filter(|(_, s, o, fidx)| *fidx == *first_frame_idx && (s.is_some() || o.is_some()))
                .count();
            let outcome = if expected_owner.is_none() && same_frame_user_count > 1 {
                DisambiguationOutcome::Ambiguous
            } else {
                DisambiguationOutcome::Direct
            };
            return Ok((first_info.clone(), outcome));
        }

        Err(name_err(
            source_map,
            span,
            raw,
            "constructor",
            "unbound constructor",
        ))
    }

    /// Resolves a record field label, supporting type-directed disambiguation via `expected_owner`.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `qfield` - Qualified or unqualified field [`LowerIdent`].
    /// * `expected_owner` - Optional expected record [`StampId`].
    /// * `source_map` - [`SourceMap`].
    /// * `span` - Reference [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// Cloned [`FieldInfo`].
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if no matching record field exists.
    pub fn resolve_field(
        &mut self,
        arena: &mut TypeArena,
        qfield: &QualIdent<LowerIdent>,
        expected_owner: Option<StampId>,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<FieldInfo> {
        let (info, _) =
            self.resolve_field_with_diag(arena, qfield, expected_owner, source_map, span, symbols)?;
        Ok(info)
    }

    /// Resolves a module-qualified record field `mp.raw` with type-directed disambiguation diagnostics.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `target` - Pair `(module_path, field_name)` to resolve.
    /// * `expected_owner` - Optional expected owning record [`StampId`].
    /// * `loc` - Pair `(source_map, span)` for error reporting.
    /// * `symbols` - [`SymbolTable`] to record module `REF`s.
    ///
    /// # Returns
    /// Pair `(FieldInfo, DisambiguationOutcome)`.
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if the module path or record field is unbound.
    fn resolve_qualified_field_with_diag(
        &mut self,
        arena: &mut TypeArena,
        target: (&ModPath, &str),
        expected_owner: Option<StampId>,
        loc: (&SourceMap, SourceSpan),
        symbols: &mut SymbolTable,
    ) -> OlangResult<(FieldInfo, DisambiguationOutcome)> {
        let (mp, raw) = target;
        let (source_map, span) = loc;
        let (_, sig_id, _) = self.resolve_mod_path(arena, mp, source_map, span, symbols)?;
        let SemSig::Structure(body) = arena.get_sig(sig_id)?.clone() else {
            return Err(name_err(
                source_map,
                span,
                raw,
                "label",
                "expected structure",
            ));
        };
        let candidates = body.lookup_field_candidates(raw);
        if let Some(owner_stamp) = expected_owner {
            if let Some((idx, found)) = candidates
                .iter()
                .enumerate()
                .find(|(_, f)| f.owner_stamp == owner_stamp)
            {
                let outcome = if idx == 0 {
                    DisambiguationOutcome::Direct
                } else {
                    DisambiguationOutcome::Disambiguated
                };
                return Ok((found.clone(), outcome));
            }
            if body.types.values().any(|&st| st == owner_stamp)
                && let Some(decl) = arena.get_type_decl(owner_stamp)
                && let SemTypeKind::Record(fields) = &decl.kind
                && let Some(found) = fields.iter().find(|f| f.name == raw)
            {
                return Ok((found.clone(), DisambiguationOutcome::Disambiguated));
            }
        }
        if let Some(first) = candidates.first() {
            let outcome = if expected_owner.is_none() && candidates.len() > 1 {
                DisambiguationOutcome::Ambiguous
            } else {
                DisambiguationOutcome::Direct
            };
            return Ok((first.clone(), outcome));
        }
        Err(name_err(
            source_map,
            span,
            raw,
            "label",
            "unbound record field",
        ))
    }

    /// Resolves a record field label across candidate stacks with `W40`/`W41`/`W42` disambiguation diagnostics.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `qfield` - Qualified or unqualified field [`LowerIdent`].
    /// * `expected_owner` - Optional expected owning record [`StampId`].
    /// * `source_map` - [`SourceMap`].
    /// * `span` - Reference [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// Pair `(FieldInfo, DisambiguationOutcome)`.
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if no matching record field exists.
    pub fn resolve_field_with_diag(
        &mut self,
        arena: &mut TypeArena,
        qfield: &QualIdent<LowerIdent>,
        expected_owner: Option<StampId>,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<(FieldInfo, DisambiguationOutcome)> {
        let raw = qfield.name.as_str();
        if let Some(mp) = &qfield.module_path {
            return self.resolve_qualified_field_with_diag(
                arena,
                (mp, raw),
                expected_owner,
                (source_map, span),
                symbols,
            );
        }

        let mut lex_candidates: Vec<(FieldInfo, Option<SymbolId>, Option<u32>, usize)> = Vec::new();
        let mut seen_owners = BTreeSet::new();
        for (frame_idx, frame) in self.frames_rev().enumerate() {
            let oid = frame
                .binding_open_ids
                .get(&(Namespace::Label, raw.to_owned()))
                .copied();
            if let Some(stack) = frame.field_candidates.get(raw) {
                for (info, sym_opt) in stack.iter().rev() {
                    if seen_owners.insert(info.owner_stamp) {
                        lex_candidates.push((info.clone(), *sym_opt, oid, frame_idx));
                    }
                }
            }
            if let Some(info) = frame.fields.get(raw)
                && seen_owners.insert(info.owner_stamp)
            {
                lex_candidates.push((info.clone(), None, oid, frame_idx));
            }
        }

        if let Some(owner_stamp) = expected_owner {
            if let Some((idx, (info, sym_opt, oid_opt, _))) = lex_candidates
                .iter()
                .enumerate()
                .find(|(_, (f, _, _, _))| f.owner_stamp == owner_stamp)
            {
                if let Some(oid) = *oid_opt {
                    self.used_open_ids.insert(oid);
                }
                if let Some(sym) = *sym_opt {
                    symbols.record_ref(source_map.resolve_offset(span.start()), sym);
                }
                let outcome = if idx == 0 {
                    DisambiguationOutcome::Direct
                } else {
                    DisambiguationOutcome::Disambiguated
                };
                return Ok((info.clone(), outcome));
            }
            if let Some(decl) = arena.get_type_decl(owner_stamp)
                && let SemTypeKind::Record(fields) = &decl.kind
                && let Some(found) = fields.iter().find(|f| f.name == raw)
            {
                return Ok((found.clone(), DisambiguationOutcome::OutOfScope));
            }
        }

        if let Some((first_info, sym_opt, oid_opt, first_frame_idx)) = lex_candidates.first() {
            if let Some(oid) = *oid_opt {
                self.used_open_ids.insert(oid);
            }
            if let Some(sym) = *sym_opt {
                symbols.record_ref(source_map.resolve_offset(span.start()), sym);
            }
            let same_frame_user_count = lex_candidates
                .iter()
                .filter(|(_, s, o, fidx)| *fidx == *first_frame_idx && (s.is_some() || o.is_some()))
                .count();
            let outcome = if expected_owner.is_none() && same_frame_user_count > 1 {
                DisambiguationOutcome::Ambiguous
            } else {
                DisambiguationOutcome::Direct
            };
            return Ok((first_info.clone(), outcome));
        }

        Err(name_err(
            source_map,
            span,
            raw,
            "label",
            "unbound record field",
        ))
    }

    /// Disambiguates an unannotated multi-field record literal or pattern `{ f1 = ...; f2 = ... }`
    /// by intersecting candidate record [`StampId`]s owning every supplied field label.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `fields` - Supplied qualified or unqualified record field identifiers.
    /// * `source_map` - [`SourceMap`].
    /// * `span` - Record [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// `Ok(Some((owner_stamp, outcome)))` when at least one candidate record owns all `fields`,
    /// or `Ok(None)` when `fields` is empty or no common owner exists.
    ///
    /// # Errors
    /// Returns [`OlangError`] if a qualifying module path on any field is unbound.
    pub fn disambiguate_record_fields(
        &mut self,
        arena: &mut TypeArena,
        fields: &[&QualIdent<LowerIdent>],
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<Option<(StampId, DisambiguationOutcome)>> {
        let Some(&first_qf) = fields.first() else {
            return Ok(None);
        };
        let all_label_names: BTreeSet<&str> = fields.iter().map(|qf| qf.name.as_str()).collect();
        let first_candidates =
            self.collect_field_owner_candidates(arena, first_qf, source_map, span, symbols)?;
        let Some(&top_first_owner) = first_candidates.first() else {
            return Ok(None);
        };

        let mut per_field_sets: Vec<BTreeSet<StampId>> = Vec::with_capacity(fields.len());
        for &qf in fields {
            let cands =
                self.collect_field_owner_candidates(arena, qf, source_map, span, symbols)?;
            per_field_sets.push(cands.into_iter().collect());
        }

        let mut matching_owners = Vec::new();
        for &cand_stamp in &first_candidates {
            let visible_for_all = per_field_sets.iter().all(|set| set.contains(&cand_stamp));
            if !visible_for_all {
                continue;
            }
            let owns_all = arena.get_type_decl(cand_stamp).is_some_and(|decl| {
                if let SemTypeKind::Record(rfields) = &decl.kind {
                    all_label_names
                        .iter()
                        .all(|req| rfields.iter().any(|rf| rf.name == *req))
                } else {
                    false
                }
            });
            if owns_all {
                matching_owners.push(cand_stamp);
            }
        }

        let Some(&winner) = matching_owners.first() else {
            return Ok(None);
        };
        let outcome = if matching_owners.len() > 1 {
            // Multiple candidate records in scope own all supplied fields (`W41`).
            // Exclude prelude `ref` (`{ contents }`) if a user record simply shadowed `contents`.
            let non_prelude_count = matching_owners
                .iter()
                .filter(|&&st| st != builtin_stamps::REF)
                .count();
            if non_prelude_count > 1 {
                DisambiguationOutcome::Ambiguous
            } else if winner != top_first_owner {
                DisambiguationOutcome::Disambiguated
            } else {
                DisambiguationOutcome::Direct
            }
        } else if winner != top_first_owner {
            DisambiguationOutcome::Disambiguated
        } else {
            DisambiguationOutcome::Direct
        };
        Ok(Some((winner, outcome)))
    }

    /// Collects ordered (newest-first, deduplicated) owning record [`StampId`] candidates for `qfield`.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `qfield` - Qualified or unqualified field [`LowerIdent`].
    /// * `source_map` - [`SourceMap`].
    /// * `span` - Reference [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// Ordered vector of candidate record [`StampId`]s.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `qfield.module_path` fails resolution.
    fn collect_field_owner_candidates(
        &mut self,
        arena: &mut TypeArena,
        qfield: &QualIdent<LowerIdent>,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<Vec<StampId>> {
        let raw = qfield.name.as_str();
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        if let Some(mp) = &qfield.module_path {
            let (_, sig_id, _) = self.resolve_mod_path(arena, mp, source_map, span, symbols)?;
            if let SemSig::Structure(body) = arena.get_sig(sig_id)? {
                for f in body.lookup_field_candidates(raw) {
                    if seen.insert(f.owner_stamp) {
                        out.push(f.owner_stamp);
                    }
                }
            }
            return Ok(out);
        }
        for frame in self.frames_rev() {
            if let Some(stack) = frame.field_candidates.get(raw) {
                for (f, _) in stack.iter().rev() {
                    if seen.insert(f.owner_stamp) {
                        out.push(f.owner_stamp);
                    }
                }
            }
            if let Some(f) = frame.fields.get(raw)
                && seen.insert(f.owner_stamp)
            {
                out.push(f.owner_stamp);
            }
        }
        Ok(out)
    }

    /// Resolves a module-type path (`S` or `M.S`) to its [`SigId`].
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `qmt` - Qualified [`ModTypeName`].
    /// * `source_map` - [`SourceMap`].
    /// * `span` - Reference [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// Resolved [`SigId`].
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if unbound.
    pub fn resolve_mod_type(
        &mut self,
        arena: &mut TypeArena,
        qmt: &QualIdent<ModTypeName>,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<SigId> {
        let key = mod_type_name_str(&qmt.name);
        if let Some(mp) = &qmt.module_path {
            let (_, sig_id, _) = self.resolve_mod_path(arena, mp, source_map, span, symbols)?;
            let SemSig::Structure(body) = arena.get_sig(sig_id)? else {
                return Err(name_err(
                    source_map,
                    span,
                    key,
                    "module-type",
                    "expected structure",
                ));
            };
            return body.mod_types.get(key).copied().ok_or_else(|| {
                name_err(source_map, span, key, "module-type", "unbound module type")
            });
        }
        let mut found_mt: Option<(SigId, Option<SymbolId>, Option<u32>)> = None;
        for frame in self.frames_rev() {
            if let Some(&(sig_id, sym_opt)) = frame.mod_types.get(key) {
                let oid = frame
                    .binding_open_ids
                    .get(&(Namespace::ModuleType, key.to_owned()))
                    .copied();
                found_mt = Some((sig_id, sym_opt, oid));
                break;
            }
        }
        if let Some((sig_id, sym_opt, oid_opt)) = found_mt {
            if let Some(oid) = oid_opt {
                self.used_open_ids.insert(oid);
            }
            if let Some(sym) = sym_opt {
                symbols.record_ref(source_map.resolve_offset(span.start()), sym);
            }
            return Ok(sig_id);
        }
        Err(name_err(
            source_map,
            span,
            key,
            "module-type",
            "unbound module type",
        ))
    }

    /// Resolves a class (`for_class_type == false`) or class-type (`for_class_type == true`) path.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `qcls` - Qualified class [`LowerIdent`].
    /// * `for_class_type` - Whether to search `ClassTypes` first (falling back to `Classes`).
    /// * `source_map` - [`SourceMap`].
    /// * `span` - Reference [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// Cloned [`ClassInfo`].
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if unbound.
    pub(crate) fn resolve_class(
        &mut self,
        arena: &mut TypeArena,
        qcls: &QualIdent<LowerIdent>,
        for_class_type: bool,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<ClassInfo> {
        let raw = qcls.name.as_str();
        if let Some(mp) = &qcls.module_path {
            let (_, sig_id, _) = self.resolve_mod_path(arena, mp, source_map, span, symbols)?;
            let SemSig::Structure(body) = arena.get_sig(sig_id)? else {
                return Err(name_err(
                    source_map,
                    span,
                    raw,
                    "class",
                    "expected structure",
                ));
            };
            let found = if for_class_type {
                body.class_types.get(raw).or_else(|| body.classes.get(raw))
            } else {
                body.classes.get(raw)
            };
            return found
                .cloned()
                .ok_or_else(|| name_err(source_map, span, raw, "class", "unbound class"));
        }
        let mut found_cls: Option<(ClassInfo, Option<SymbolId>, Option<u32>)> = None;
        for frame in self.frames_rev() {
            if for_class_type && let Some((info, sym_opt)) = frame.class_types.get(raw) {
                let oid = frame
                    .binding_open_ids
                    .get(&(Namespace::ClassType, raw.to_owned()))
                    .copied();
                found_cls = Some((info.clone(), *sym_opt, oid));
                break;
            }
            if let Some((info, sym_opt)) = frame.classes.get(raw) {
                let oid = frame
                    .binding_open_ids
                    .get(&(Namespace::Class, raw.to_owned()))
                    .copied();
                found_cls = Some((info.clone(), *sym_opt, oid));
                break;
            }
        }
        if let Some((info, sym_opt, oid_opt)) = found_cls {
            if let Some(oid) = oid_opt {
                self.used_open_ids.insert(oid);
            }
            if let Some(sym) = sym_opt {
                symbols.record_ref(source_map.resolve_offset(span.start()), sym);
            }
            return Ok(info);
        }
        Err(name_err(source_map, span, raw, "class", "unbound class"))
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

/// Converts a [`ValueName`] into its canonical string key (`"x"`, `"+"`, `"mod"`).
///
/// # Arguments
/// * `vname` - [`ValueName`] AST node.
///
/// # Returns
/// Canonical lookup key string.
#[must_use]
pub fn value_name_key(vname: &ValueName) -> String {
    match vname {
        ValueName::Ident(id) => id.as_str().to_owned(),
        ValueName::Operator(op) => op.as_str().to_owned(),
        ValueName::KeywordOp(kw) => kw.as_str().to_owned(),
        ValueName::IndexOperator(idx_op) => idx_op.canonical_name(),
    }
}

/// Borrows the identifier slice of a [`ModTypeName`].
///
/// # Arguments
/// * `name` - [`ModTypeName`].
///
/// # Returns
/// Identifier `&str`.
#[must_use]
pub fn mod_type_name_str(name: &ModTypeName) -> &str {
    match name {
        ModTypeName::Upper(u) => u.as_str(),
        ModTypeName::Lower(l) => l.as_str(),
    }
}

/// Constructs a structured [`OlangError::NameResolution`] from `source_map` and `span`.
///
/// # Arguments
/// * `source_map` - [`SourceMap`] for coordinate resolution.
/// * `span` - Offending [`SourceSpan`].
/// * `symbol` - Unbound identifier string.
/// * `namespace` - Namespace tag.
/// * `reason` - Detailed error explanation.
///
/// # Returns
/// Populated [`OlangError::NameResolution`].
#[must_use]
pub fn name_err(
    source_map: &SourceMap,
    span: SourceSpan,
    symbol: &str,
    namespace: &'static str,
    reason: impl Into<String>,
) -> OlangError {
    let loc = source_map.resolve_offset(span.start());
    OlangError::NameResolution {
        file: loc.file,
        line: loc.line.get(),
        column: loc.column.get(),
        symbol: symbol.to_owned(),
        namespace,
        reason: reason.into(),
    }
}

/// Cached primitive [`TypeId`] handles used while seeding the standard prelude.
#[derive(Clone, Copy)]
struct PreludePrims {
    /// `unit` [`TypeId`].
    unit: TypeId,
    /// `bool` [`TypeId`].
    boolean: TypeId,
    /// `int` [`TypeId`].
    int: TypeId,
    /// `float` [`TypeId`].
    float: TypeId,
    /// `string` [`TypeId`].
    string: TypeId,
    /// `exn` [`TypeId`].
    exn: TypeId,
}

/// Helper building an unlabeled `a -> b` [`TypeId`].
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `domain` - Domain [`TypeId`].
/// * `codomain` - Codomain [`TypeId`].
///
/// # Returns
/// Arrow [`TypeId`].
pub(crate) fn arr(arena: &mut TypeArena, domain: TypeId, codomain: TypeId) -> TypeId {
    arena.alloc(Ty::Arrow {
        label: ParamLabel::Nolabel,
        domain,
        codomain,
    })
}

/// Helper building a 2-argument `a -> b -> c` [`TypeId`].
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `a` - First argument [`TypeId`].
/// * `b` - Second argument [`TypeId`].
/// * `c` - Return [`TypeId`].
///
/// # Returns
/// Curried arrow [`TypeId`].
pub(crate) fn arr2(arena: &mut TypeArena, a: TypeId, b: TypeId, c: TypeId) -> TypeId {
    let tail = arr(arena, b, c);
    arr(arena, a, tail)
}

/// Populates `env` and `arena` with the clean-room OCaml 5.5.2 standard prelude.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
pub fn bootstrap_prelude(arena: &mut TypeArena, env: &mut LexicalEnv) {
    let prims = PreludePrims {
        unit: arena.alloc(Ty::Prim(PrimTy::Unit)),
        boolean: arena.alloc(Ty::Prim(PrimTy::Bool)),
        int: arena.alloc(Ty::Prim(PrimTy::Int)),
        float: arena.alloc(Ty::Prim(PrimTy::Float)),
        string: arena.alloc(Ty::Prim(PrimTy::String)),
        exn: arena.alloc(Ty::Prim(PrimTy::Exn)),
    };

    for p in [
        PrimTy::Unit,
        PrimTy::Bool,
        PrimTy::Char,
        PrimTy::Int,
        PrimTy::Int32,
        PrimTy::Int64,
        PrimTy::Nativeint,
        PrimTy::Float,
        PrimTy::String,
        PrimTy::Bytes,
        PrimTy::Exn,
    ] {
        let kind = if p == PrimTy::Exn {
            SemTypeKind::Open
        } else {
            SemTypeKind::Abstract
        };
        arena.register_type_decl(TypeDeclInfo {
            stamp: p.builtin_stamp(),
            display_name: p.as_str().to_owned(),
            param_vars: Vec::new(),
            variances: Vec::new(),
            injectivities: Vec::new(),
            manifest: None,
            kind,
            private_flag: PrivateFlag::Public,
            unboxed: UnboxedFlag::Boxed,
            local_scope_depth: None,
        });
        env.insert_type(p.as_str(), p.builtin_stamp(), None);
    }

    register_core_containers(arena, env);
    register_scalar_operators(arena, env, prims);
    register_polymorphic_operators(arena, env, prims);
    register_effect_module(arena, env, prims.exn);
    register_atomic_and_domain_modules(arena, env, prims);
    register_container_stdlib_modules(arena, env, prims);
    env.snapshot_preloaded_stdlib_stamps();
}

/// Registers built-in parameterized types (`option`, `result`, `list`, `array`, `iarray`, `ref`, `lazy_t`).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
fn register_core_containers(arena: &mut TypeArena, env: &mut LexicalEnv) {
    let (v_opt, ty_opt_a) = arena.fresh_var(TypeLevel::ROOT);
    let none_ctor = CtorInfo {
        name: String::from("None"),
        owner_stamp: builtin_stamps::OPTION,
        owner_name: String::from("option"),
        universal_vars: vec![v_opt],
        existential_vars: Vec::new(),
        payload: CtorPayload::Nullary,
        ret_args: vec![ty_opt_a],
        gadt_flag: GadtFlag::StandardAdt,
        runtime_tag: 0,
    };
    let some_ctor = CtorInfo {
        name: String::from("Some"),
        owner_stamp: builtin_stamps::OPTION,
        owner_name: String::from("option"),
        universal_vars: vec![v_opt],
        existential_vars: Vec::new(),
        payload: CtorPayload::Tuple(vec![ty_opt_a]),
        ret_args: vec![ty_opt_a],
        gadt_flag: GadtFlag::StandardAdt,
        runtime_tag: 0,
    };
    env.insert_ctor(none_ctor.clone(), None);
    env.insert_ctor(some_ctor.clone(), None);
    arena.register_type_decl(TypeDeclInfo {
        stamp: builtin_stamps::OPTION,
        display_name: String::from("option"),
        param_vars: vec![v_opt],
        variances: vec![Variance::Covariant],
        injectivities: vec![InjectivityFlag::Injective],
        manifest: None,
        kind: SemTypeKind::Variant(vec![none_ctor, some_ctor]),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    env.insert_type("option", builtin_stamps::OPTION, None);

    register_result_and_ref_types(arena, env);

    for (name, stamp, var) in [
        ("list", builtin_stamps::LIST, Variance::Covariant),
        ("array", builtin_stamps::ARRAY, Variance::Invariant),
        ("iarray", builtin_stamps::IARRAY, Variance::Covariant),
        ("lazy_t", builtin_stamps::LAZY_T, Variance::Covariant),
    ] {
        let (pv, _) = arena.fresh_var(TypeLevel::ROOT);
        arena.register_type_decl(TypeDeclInfo {
            stamp,
            display_name: name.to_owned(),
            param_vars: vec![pv],
            variances: vec![var],
            injectivities: vec![InjectivityFlag::Injective],
            manifest: None,
            kind: SemTypeKind::Abstract,
            private_flag: PrivateFlag::Public,
            unboxed: UnboxedFlag::Boxed,
            local_scope_depth: None,
        });
        env.insert_type(name, stamp, None);
    }
}

/// Registers `('a, 'e) result` and `'a ref` in `arena` and `env`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
fn register_result_and_ref_types(arena: &mut TypeArena, env: &mut LexicalEnv) {
    let (v_ok, ty_ok) = arena.fresh_var(TypeLevel::ROOT);
    let (v_er, ty_er) = arena.fresh_var(TypeLevel::ROOT);
    let ok_ctor = CtorInfo {
        name: String::from("Ok"),
        owner_stamp: builtin_stamps::RESULT,
        owner_name: String::from("result"),
        universal_vars: vec![v_ok, v_er],
        existential_vars: Vec::new(),
        payload: CtorPayload::Tuple(vec![ty_ok]),
        ret_args: vec![ty_ok, ty_er],
        gadt_flag: GadtFlag::StandardAdt,
        runtime_tag: 0,
    };
    let err_ctor = CtorInfo {
        name: String::from("Error"),
        owner_stamp: builtin_stamps::RESULT,
        owner_name: String::from("result"),
        universal_vars: vec![v_ok, v_er],
        existential_vars: Vec::new(),
        payload: CtorPayload::Tuple(vec![ty_er]),
        ret_args: vec![ty_ok, ty_er],
        gadt_flag: GadtFlag::StandardAdt,
        runtime_tag: 1,
    };
    env.insert_ctor(ok_ctor.clone(), None);
    env.insert_ctor(err_ctor.clone(), None);
    arena.register_type_decl(TypeDeclInfo {
        stamp: builtin_stamps::RESULT,
        display_name: String::from("result"),
        param_vars: vec![v_ok, v_er],
        variances: vec![Variance::Covariant, Variance::Covariant],
        injectivities: vec![InjectivityFlag::Injective, InjectivityFlag::Injective],
        manifest: None,
        kind: SemTypeKind::Variant(vec![ok_ctor, err_ctor]),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    env.insert_type("result", builtin_stamps::RESULT, None);

    let (v_ref, ty_ref_a) = arena.fresh_var(TypeLevel::ROOT);
    let contents_field = FieldInfo {
        name: String::from("contents"),
        owner_stamp: builtin_stamps::REF,
        owner_name: String::from("ref"),
        type_params: vec![v_ref],
        owner_args: vec![ty_ref_a],
        field_ty: ty_ref_a,
        mutability: MutableFlag::Mutable,
        atomic: AtomicFieldFlag::Standard,
        slot_index: 0,
    };
    env.insert_field(contents_field.clone());
    arena.register_type_decl(TypeDeclInfo {
        stamp: builtin_stamps::REF,
        display_name: String::from("ref"),
        param_vars: vec![v_ref],
        variances: vec![Variance::Invariant],
        injectivities: vec![InjectivityFlag::Injective],
        manifest: None,
        kind: SemTypeKind::Record(vec![contents_field]),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    env.insert_type("ref", builtin_stamps::REF, None);
}

/// Registers monomorphic scalar operators and predefined exceptions.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
fn register_scalar_operators(arena: &mut TypeArena, env: &mut LexicalEnv, p: PreludePrims) {
    let int_bin = arr2(arena, p.int, p.int, p.int);
    for op in [
        "+", "-", "*", "/", "mod", "land", "lor", "lxor", "lsl", "lsr", "asr",
    ] {
        env.insert_value(op, TypeScheme::mono(int_bin), None);
    }
    let int_un = arr(arena, p.int, p.int);
    for op in ["~-", "~+", "lnot", "succ", "pred", "abs"] {
        env.insert_value(op, TypeScheme::mono(int_un), None);
    }
    let flt_bin = arr2(arena, p.float, p.float, p.float);
    for op in ["+.", "-.", "*.", "/.", "**"] {
        env.insert_value(op, TypeScheme::mono(flt_bin), None);
    }
    let flt_un = arr(arena, p.float, p.float);
    for op in ["~-.", "~+.", "sqrt", "sin", "cos", "exp", "log"] {
        env.insert_value(op, TypeScheme::mono(flt_un), None);
    }
    let bool_bin = arr2(arena, p.boolean, p.boolean, p.boolean);
    for op in ["&&", "&", "||", Keyword::Or.as_str()] {
        env.insert_value(op, TypeScheme::mono(bool_bin), None);
    }
    env.insert_value(
        "not",
        TypeScheme::mono(arr(arena, p.boolean, p.boolean)),
        None,
    );
    env.insert_value(
        "^",
        TypeScheme::mono(arr2(arena, p.string, p.string, p.string)),
        None,
    );
    env.insert_value(
        "float_of_int",
        TypeScheme::mono(arr(arena, p.int, p.float)),
        None,
    );
    env.insert_value(
        "int_of_float",
        TypeScheme::mono(arr(arena, p.float, p.int)),
        None,
    );
    env.insert_value(
        "string_of_int",
        TypeScheme::mono(arr(arena, p.int, p.string)),
        None,
    );
    env.insert_value(
        "print_endline",
        TypeScheme::mono(arr(arena, p.string, p.unit)),
        None,
    );
    env.insert_value(
        "print_int",
        TypeScheme::mono(arr(arena, p.int, p.unit)),
        None,
    );
    register_prelude_exceptions(env, p.string);
}

/// Registers standard nullary and string-carrying OCaml prelude exceptions into `env`.
///
/// # Arguments
/// * `env` - Mutable [`LexicalEnv`].
/// * `string_ty` - Builtin `string` [`TypeId`].
fn register_prelude_exceptions(env: &mut LexicalEnv, string_ty: TypeId) {
    for nullary_exn in [
        "Not_found",
        "Division_by_zero",
        "Exit",
        "Out_of_memory",
        "End_of_file",
    ] {
        env.insert_ctor(
            CtorInfo {
                name: nullary_exn.to_owned(),
                owner_stamp: PrimTy::Exn.builtin_stamp(),
                owner_name: String::from("exn"),
                universal_vars: Vec::new(),
                existential_vars: Vec::new(),
                payload: CtorPayload::Nullary,
                ret_args: Vec::new(),
                gadt_flag: GadtFlag::StandardAdt,
                runtime_tag: 0,
            },
            None,
        );
    }
    for str_exn in ["Failure", "Invalid_argument", "Sys_error"] {
        env.insert_ctor(
            CtorInfo {
                name: str_exn.to_owned(),
                owner_stamp: PrimTy::Exn.builtin_stamp(),
                owner_name: String::from("exn"),
                universal_vars: Vec::new(),
                existential_vars: Vec::new(),
                payload: CtorPayload::Tuple(vec![string_ty]),
                ret_args: Vec::new(),
                gadt_flag: GadtFlag::StandardAdt,
                runtime_tag: 0,
            },
            None,
        );
    }
}

/// Registers polymorphic comparisons, `ref`/`!`/`(:=)`, `(@)`, `(|>)`, `(@@)`, `raise`, `fst`, `snd`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
fn register_polymorphic_operators(arena: &mut TypeArena, env: &mut LexicalEnv, p: PreludePrims) {
    for cmp_op in ["=", "<>", "<", "<=", ">", ">=", "==", "!="] {
        let (v, tv) = arena.fresh_var(TypeLevel::ROOT);
        let body = arr2(arena, tv, tv, p.boolean);
        env.insert_value(
            cmp_op,
            TypeScheme {
                vars: vec![v],
                body,
            },
            None,
        );
    }
    let (vc, tvc) = arena.fresh_var(TypeLevel::ROOT);
    let cmp_body = arr2(arena, tvc, tvc, p.int);
    env.insert_value(
        "compare",
        TypeScheme {
            vars: vec![vc],
            body: cmp_body,
        },
        None,
    );

    let (vr, tvr) = arena.fresh_var(TypeLevel::ROOT);
    let r_ty = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::REF,
        display_name: String::from("ref"),
        args: vec![tvr],
    });
    let r_make = arr(arena, tvr, r_ty);
    let r_deref = arr(arena, r_ty, tvr);
    let r_set = arr2(arena, r_ty, tvr, p.unit);
    env.insert_value(
        "ref",
        TypeScheme {
            vars: vec![vr],
            body: r_make,
        },
        None,
    );
    env.insert_value(
        "!",
        TypeScheme {
            vars: vec![vr],
            body: r_deref,
        },
        None,
    );
    env.insert_value(
        ":=",
        TypeScheme {
            vars: vec![vr],
            body: r_set,
        },
        None,
    );

    let int_ref = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::REF,
        display_name: String::from("ref"),
        args: vec![p.int],
    });
    let int_ref_unit = arr(arena, int_ref, p.unit);
    env.insert_value("incr", TypeScheme::mono(int_ref_unit), None);
    env.insert_value("decr", TypeScheme::mono(int_ref_unit), None);
    register_pipe_tuple_and_exn_operators(arena, env, p);
}

/// Registers `(@)`, `(|>)`, `(@@)`, `fst`, `snd`, `raise`, `failwith`, `invalid_arg`, and `ignore`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
fn register_pipe_tuple_and_exn_operators(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    p: PreludePrims,
) {
    let (vl, tvl) = arena.fresh_var(TypeLevel::ROOT);
    let l_ty = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![tvl],
    });
    let append_ty = arr2(arena, l_ty, l_ty, l_ty);
    env.insert_value(
        "@",
        TypeScheme {
            vars: vec![vl],
            body: append_ty,
        },
        None,
    );

    let (va, ta) = arena.fresh_var(TypeLevel::ROOT);
    let (vb, tb) = arena.fresh_var(TypeLevel::ROOT);
    let fn_ty = arr(arena, ta, tb);
    let pipe_ty = arr2(arena, ta, fn_ty, tb);
    let app_ty = arr2(arena, fn_ty, ta, tb);
    env.insert_value(
        "|>",
        TypeScheme {
            vars: vec![va, vb],
            body: pipe_ty,
        },
        None,
    );
    env.insert_value(
        "@@",
        TypeScheme {
            vars: vec![va, vb],
            body: app_ty,
        },
        None,
    );

    let pair = arena.alloc(Ty::Tuple(vec![(None, ta), (None, tb)]));
    let fst_ty = arr(arena, pair, ta);
    let snd_ty = arr(arena, pair, tb);
    env.insert_value(
        "fst",
        TypeScheme {
            vars: vec![va, vb],
            body: fst_ty,
        },
        None,
    );
    env.insert_value(
        "snd",
        TypeScheme {
            vars: vec![va, vb],
            body: snd_ty,
        },
        None,
    );

    let (vex, tvex) = arena.fresh_var(TypeLevel::ROOT);
    let raise_ty = arr(arena, p.exn, tvex);
    let fail_ty = arr(arena, p.string, tvex);
    let ign_ty = arr(arena, tvex, p.unit);
    env.insert_value(
        "raise",
        TypeScheme {
            vars: vec![vex],
            body: raise_ty,
        },
        None,
    );
    env.insert_value(
        "failwith",
        TypeScheme {
            vars: vec![vex],
            body: fail_ty,
        },
        None,
    );
    env.insert_value(
        "invalid_arg",
        TypeScheme {
            vars: vec![vex],
            body: fail_ty,
        },
        None,
    );
    env.insert_value(
        "ignore",
        TypeScheme {
            vars: vec![vex],
            body: ign_ty,
        },
        None,
    );
}

/// Registers the OCaml 5 `Effect` and `Effect.Deep` standard module hierarchy.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `t_exn` - `exn` [`TypeId`].
fn register_effect_module(arena: &mut TypeArena, env: &mut LexicalEnv, t_exn: TypeId) {
    let (v_eff_t, _) = arena.fresh_var(TypeLevel::ROOT);
    arena.register_type_decl(TypeDeclInfo {
        stamp: builtin_stamps::EFFECT_T,
        display_name: String::from("Effect.t"),
        param_vars: vec![v_eff_t],
        variances: vec![Variance::Invariant],
        injectivities: vec![InjectivityFlag::NonInjective],
        manifest: None,
        kind: SemTypeKind::Open,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });

    let (vc1, _) = arena.fresh_var(TypeLevel::ROOT);
    let (vc2, _) = arena.fresh_var(TypeLevel::ROOT);
    arena.register_type_decl(TypeDeclInfo {
        stamp: builtin_stamps::DEEP_CONT,
        display_name: String::from("Effect.Deep.continuation"),
        param_vars: vec![vc1, vc2],
        variances: vec![Variance::Contravariant, Variance::Covariant],
        injectivities: vec![InjectivityFlag::NonInjective, InjectivityFlag::NonInjective],
        manifest: None,
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });

    let (vs1, _) = arena.fresh_var(TypeLevel::ROOT);
    let (vs2, _) = arena.fresh_var(TypeLevel::ROOT);
    arena.register_type_decl(TypeDeclInfo {
        stamp: builtin_stamps::SHALLOW_CONT,
        display_name: String::from("Effect.Shallow.continuation"),
        param_vars: vec![vs1, vs2],
        variances: vec![Variance::Contravariant, Variance::Covariant],
        injectivities: vec![InjectivityFlag::NonInjective, InjectivityFlag::NonInjective],
        manifest: None,
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });

    let deep_mod = build_effect_deep_sig(arena, env, t_exn);
    let deep_sig = arena.alloc_sig(SemSig::Structure(Box::new(deep_mod)));
    let deep_stamp = arena.fresh_stamp();
    env.register_module_stamp(deep_stamp, deep_sig);

    let shallow_mod = build_effect_shallow_sig(arena, t_exn);
    let shallow_sig = arena.alloc_sig(SemSig::Structure(Box::new(shallow_mod)));
    let shallow_stamp = arena.fresh_stamp();
    env.register_module_stamp(shallow_stamp, shallow_sig);

    let mut eff_mod = ModuleSigBody::default();
    eff_mod
        .types
        .insert(String::from("t"), builtin_stamps::EFFECT_T);
    eff_mod.modules.insert(
        String::from("Deep"),
        SigModuleEntry {
            stamp: deep_stamp,
            sig_id: deep_sig,
        },
    );
    eff_mod.modules.insert(
        String::from("Shallow"),
        SigModuleEntry {
            stamp: shallow_stamp,
            sig_id: shallow_sig,
        },
    );
    let (va, ta) = arena.fresh_var(TypeLevel::ROOT);
    let eff_a = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::EFFECT_T,
        display_name: String::from("Effect.t"),
        args: vec![ta],
    });
    let perf_fn = arr(arena, eff_a, ta);
    eff_mod.values.insert(
        String::from("perform"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![va],
                body: perf_fn,
            },
            symbol_id: None,
        },
    );
    let eff_sig = arena.alloc_sig(SemSig::Structure(Box::new(eff_mod)));
    let eff_stamp = arena.fresh_stamp();
    env.insert_module("Effect", eff_stamp, eff_sig, None);
}

/// Registers the `Effect.Deep.effect_handler` record type and returns its [`FieldInfo`] list.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `t_exn` - `exn` [`TypeId`].
///
/// # Returns
/// Vector of `retc`, `exnc`, and higher-rank `effc` [`FieldInfo`] descriptors.
fn register_deep_handler_type(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    t_exn: TypeId,
) -> Vec<FieldInfo> {
    let (vh_a, th_a) = arena.fresh_var(TypeLevel::ROOT);
    let (vh_b, th_b) = arena.fresh_var(TypeLevel::ROOT);
    let (vh_c, th_c) = arena.fresh_var(TypeLevel::ROOT);
    let c_eff = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::EFFECT_T,
        display_name: String::from("Effect.t"),
        args: vec![th_c],
    });
    let cb_cont = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::DEEP_CONT,
        display_name: String::from("Effect.Deep.continuation"),
        args: vec![th_c, th_b],
    });
    let cont_to_b = arr(arena, cb_cont, th_b);
    let opt_cont_to_b = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::OPTION,
        display_name: String::from("option"),
        args: vec![cont_to_b],
    });
    let effc_body = arr(arena, c_eff, opt_cont_to_b);
    let effc_poly = arena.alloc(Ty::Poly(TypeScheme {
        vars: vec![vh_c],
        body: effc_body,
    }));
    let retc_ty = arr(arena, th_a, th_b);
    let exnc_ty = arr(arena, t_exn, th_b);
    let handler_fields = vec![
        FieldInfo {
            name: String::from("retc"),
            owner_stamp: builtin_stamps::DEEP_HANDLER,
            owner_name: String::from("Effect.Deep.effect_handler"),
            type_params: vec![vh_a, vh_b],
            owner_args: vec![th_a, th_b],
            field_ty: retc_ty,
            mutability: MutableFlag::Immutable,
            atomic: AtomicFieldFlag::Standard,
            slot_index: 0,
        },
        FieldInfo {
            name: String::from("exnc"),
            owner_stamp: builtin_stamps::DEEP_HANDLER,
            owner_name: String::from("Effect.Deep.effect_handler"),
            type_params: vec![vh_a, vh_b],
            owner_args: vec![th_a, th_b],
            field_ty: exnc_ty,
            mutability: MutableFlag::Immutable,
            atomic: AtomicFieldFlag::Standard,
            slot_index: 1,
        },
        FieldInfo {
            name: String::from("effc"),
            owner_stamp: builtin_stamps::DEEP_HANDLER,
            owner_name: String::from("Effect.Deep.effect_handler"),
            type_params: vec![vh_a, vh_b],
            owner_args: vec![th_a, th_b],
            field_ty: effc_poly,
            mutability: MutableFlag::Immutable,
            atomic: AtomicFieldFlag::Standard,
            slot_index: 2,
        },
    ];
    for f in &handler_fields {
        env.insert_field(f.clone());
    }
    arena.register_type_decl(TypeDeclInfo {
        stamp: builtin_stamps::DEEP_HANDLER,
        display_name: String::from("Effect.Deep.effect_handler"),
        param_vars: vec![vh_a, vh_b],
        variances: vec![Variance::Contravariant, Variance::Invariant],
        injectivities: vec![InjectivityFlag::NonInjective, InjectivityFlag::NonInjective],
        manifest: None,
        kind: SemTypeKind::Record(handler_fields.clone()),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    handler_fields
}

/// Builds `Effect.Deep` signature body including higher-rank `effect_handler`, `match_with`, and `continue`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `t_exn` - `exn` [`TypeId`].
///
/// # Returns
/// Populated [`ModuleSigBody`] for `Effect.Deep`.
fn build_effect_deep_sig(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    t_exn: TypeId,
) -> ModuleSigBody {
    let handler_fields = register_deep_handler_type(arena, env, t_exn);
    let mut deep_mod = ModuleSigBody::default();
    deep_mod
        .types
        .insert(String::from("continuation"), builtin_stamps::DEEP_CONT);
    deep_mod
        .types
        .insert(String::from("effect_handler"), builtin_stamps::DEEP_HANDLER);
    for f in handler_fields {
        deep_mod.fields.insert(f.name.clone(), f);
    }

    let (va, ta) = arena.fresh_var(TypeLevel::ROOT);
    let (vb, tb) = arena.fresh_var(TypeLevel::ROOT);
    let (vc, tc) = arena.fresh_var(TypeLevel::ROOT);
    let f_ab = arr(arena, ta, tb);
    let h_bc = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::DEEP_HANDLER,
        display_name: String::from("Effect.Deep.effect_handler"),
        args: vec![tb, tc],
    });
    let step1 = arr(arena, h_bc, tc);
    let mw = arr2(arena, f_ab, ta, step1);
    deep_mod.values.insert(
        String::from("match_with"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![va, vb, vc],
                body: mw,
            },
            symbol_id: None,
        },
    );

    let k_ty = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::DEEP_CONT,
        display_name: String::from("Effect.Deep.continuation"),
        args: vec![ta, tb],
    });
    let cont_fn = arr2(arena, k_ty, ta, tb);
    let disc_fn = arr2(arena, k_ty, t_exn, tb);
    deep_mod.values.insert(
        String::from("continue"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![va, vb],
                body: cont_fn,
            },
            symbol_id: None,
        },
    );
    deep_mod.values.insert(
        String::from("discontinue"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![va, vb],
                body: disc_fn,
            },
            symbol_id: None,
        },
    );
    deep_mod
}

/// Registers the `Effect.Shallow.handler` record type and returns its [`FieldInfo`] list.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `t_exn` - `exn` [`TypeId`].
///
/// # Returns
/// Vector of `retc`, `exnc`, and higher-rank `effc` [`FieldInfo`] descriptors.
fn register_shallow_handler_type(arena: &mut TypeArena, t_exn: TypeId) -> Vec<FieldInfo> {
    let (vh_a, th_a) = arena.fresh_var(TypeLevel::ROOT);
    let (vh_b, th_b) = arena.fresh_var(TypeLevel::ROOT);
    let (vh_c, th_c) = arena.fresh_var(TypeLevel::ROOT);
    let c_eff = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::EFFECT_T,
        display_name: String::from("Effect.t"),
        args: vec![th_c],
    });
    let ca_cont = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::SHALLOW_CONT,
        display_name: String::from("Effect.Shallow.continuation"),
        args: vec![th_c, th_a],
    });
    let cont_to_b = arr(arena, ca_cont, th_b);
    let opt_cont_to_b = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::OPTION,
        display_name: String::from("option"),
        args: vec![cont_to_b],
    });
    let effc_body = arr(arena, c_eff, opt_cont_to_b);
    let effc_poly = arena.alloc(Ty::Poly(TypeScheme {
        vars: vec![vh_c],
        body: effc_body,
    }));
    let retc_ty = arr(arena, th_a, th_b);
    let exnc_ty = arr(arena, t_exn, th_b);
    let handler_fields = vec![
        FieldInfo {
            name: String::from("retc"),
            owner_stamp: builtin_stamps::SHALLOW_HANDLER,
            owner_name: String::from("Effect.Shallow.handler"),
            type_params: vec![vh_a, vh_b],
            owner_args: vec![th_a, th_b],
            field_ty: retc_ty,
            mutability: MutableFlag::Immutable,
            atomic: AtomicFieldFlag::Standard,
            slot_index: 0,
        },
        FieldInfo {
            name: String::from("exnc"),
            owner_stamp: builtin_stamps::SHALLOW_HANDLER,
            owner_name: String::from("Effect.Shallow.handler"),
            type_params: vec![vh_a, vh_b],
            owner_args: vec![th_a, th_b],
            field_ty: exnc_ty,
            mutability: MutableFlag::Immutable,
            atomic: AtomicFieldFlag::Standard,
            slot_index: 1,
        },
        FieldInfo {
            name: String::from("effc"),
            owner_stamp: builtin_stamps::SHALLOW_HANDLER,
            owner_name: String::from("Effect.Shallow.handler"),
            type_params: vec![vh_a, vh_b],
            owner_args: vec![th_a, th_b],
            field_ty: effc_poly,
            mutability: MutableFlag::Immutable,
            atomic: AtomicFieldFlag::Standard,
            slot_index: 2,
        },
    ];
    arena.register_type_decl(TypeDeclInfo {
        stamp: builtin_stamps::SHALLOW_HANDLER,
        display_name: String::from("Effect.Shallow.handler"),
        param_vars: vec![vh_a, vh_b],
        variances: vec![Variance::Contravariant, Variance::Invariant],
        injectivities: vec![InjectivityFlag::NonInjective, InjectivityFlag::NonInjective],
        manifest: None,
        kind: SemTypeKind::Record(handler_fields.clone()),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    handler_fields
}

/// Builds `Effect.Shallow` signature body including `handler`, `fiber`, `continue_with`, and `discontinue_with`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `t_exn` - `exn` [`TypeId`].
///
/// # Returns
/// Populated [`ModuleSigBody`] for `Effect.Shallow`.
fn build_effect_shallow_sig(arena: &mut TypeArena, t_exn: TypeId) -> ModuleSigBody {
    let handler_fields = register_shallow_handler_type(arena, t_exn);
    let mut shallow_mod = ModuleSigBody::default();
    shallow_mod
        .types
        .insert(String::from("continuation"), builtin_stamps::SHALLOW_CONT);
    shallow_mod
        .types
        .insert(String::from("handler"), builtin_stamps::SHALLOW_HANDLER);
    shallow_mod.types.insert(
        String::from("effect_handler"),
        builtin_stamps::SHALLOW_HANDLER,
    );
    for f in handler_fields {
        shallow_mod.fields.insert(f.name.clone(), f);
    }

    let (vf_a, tf_a) = arena.fresh_var(TypeLevel::ROOT);
    let (vf_b, tf_b) = arena.fresh_var(TypeLevel::ROOT);
    let f_ab = arr(arena, tf_a, tf_b);
    let cont_ab = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::SHALLOW_CONT,
        display_name: String::from("Effect.Shallow.continuation"),
        args: vec![tf_a, tf_b],
    });
    let fiber_fn = arr(arena, f_ab, cont_ab);
    shallow_mod.values.insert(
        String::from("fiber"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![vf_a, vf_b],
                body: fiber_fn,
            },
            symbol_id: None,
        },
    );

    let (va, ta) = arena.fresh_var(TypeLevel::ROOT);
    let (vb, tb) = arena.fresh_var(TypeLevel::ROOT);
    let (vc, tc) = arena.fresh_var(TypeLevel::ROOT);
    let k_ab = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::SHALLOW_CONT,
        display_name: String::from("Effect.Shallow.continuation"),
        args: vec![ta, tb],
    });
    let h_bc = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::SHALLOW_HANDLER,
        display_name: String::from("Effect.Shallow.handler"),
        args: vec![tb, tc],
    });
    let h_to_c = arr(arena, h_bc, tc);
    let cw_fn = arr2(arena, k_ab, ta, h_to_c);
    let dw_fn = arr2(arena, k_ab, t_exn, h_to_c);
    shallow_mod.values.insert(
        String::from("continue_with"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![va, vb, vc],
                body: cw_fn,
            },
            symbol_id: None,
        },
    );
    shallow_mod.values.insert(
        String::from("discontinue_with"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![va, vb, vc],
                body: dw_fn,
            },
            symbol_id: None,
        },
    );
    shallow_mod
}

/// Registers `Atomic` (with OCaml 5.4 `Atomic.Loc`) and `Domain` (with `Domain.DLS`).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
fn register_atomic_and_domain_modules(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    p: PreludePrims,
) {
    for (stamp, disp) in [
        (builtin_stamps::ATOMIC_T, "Atomic.t"),
        (builtin_stamps::ATOMIC_LOC, "Atomic.Loc.t"),
        (builtin_stamps::DOMAIN_T, "Domain.t"),
        (builtin_stamps::DLS_KEY, "Domain.DLS.key"),
    ] {
        let (pv, _) = arena.fresh_var(TypeLevel::ROOT);
        arena.register_type_decl(TypeDeclInfo {
            stamp,
            display_name: disp.to_owned(),
            param_vars: vec![pv],
            variances: vec![Variance::Invariant],
            injectivities: vec![InjectivityFlag::Injective],
            manifest: None,
            kind: SemTypeKind::Abstract,
            private_flag: PrivateFlag::Public,
            unboxed: UnboxedFlag::Boxed,
            local_scope_depth: None,
        });
    }

    let loc_mod = build_atomic_ops_sig(arena, builtin_stamps::ATOMIC_LOC, "Atomic.Loc.t", false, p);
    let loc_sig = arena.alloc_sig(SemSig::Structure(Box::new(loc_mod)));
    let loc_stamp = arena.fresh_stamp();
    env.register_module_stamp(loc_stamp, loc_sig);

    let mut atom_mod = build_atomic_ops_sig(arena, builtin_stamps::ATOMIC_T, "Atomic.t", true, p);
    atom_mod.modules.insert(
        String::from("Loc"),
        SigModuleEntry {
            stamp: loc_stamp,
            sig_id: loc_sig,
        },
    );
    let atom_sig = arena.alloc_sig(SemSig::Structure(Box::new(atom_mod)));
    let atom_stamp = arena.fresh_stamp();
    env.insert_module("Atomic", atom_stamp, atom_sig, None);

    let dls_mod = build_domain_dls_sig(arena, p);
    let dls_sig = arena.alloc_sig(SemSig::Structure(Box::new(dls_mod)));
    let dls_stamp = arena.fresh_stamp();
    env.register_module_stamp(dls_stamp, dls_sig);

    let mut dom_mod = ModuleSigBody::default();
    dom_mod
        .types
        .insert(String::from("t"), builtin_stamps::DOMAIN_T);
    dom_mod.modules.insert(
        String::from("DLS"),
        SigModuleEntry {
            stamp: dls_stamp,
            sig_id: dls_sig,
        },
    );
    let (v, tv) = arena.fresh_var(TypeLevel::ROOT);
    let dom_a = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::DOMAIN_T,
        display_name: String::from("Domain.t"),
        args: vec![tv],
    });
    let thunk = arr(arena, p.unit, tv);
    let spawn_fn = arr(arena, thunk, dom_a);
    let join_fn = arr(arena, dom_a, tv);
    dom_mod.values.insert(
        String::from("spawn"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![v],
                body: spawn_fn,
            },
            symbol_id: None,
        },
    );
    dom_mod.values.insert(
        String::from("join"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![v],
                body: join_fn,
            },
            symbol_id: None,
        },
    );
    let dom_sig = arena.alloc_sig(SemSig::Structure(Box::new(dom_mod)));
    let dom_stamp = arena.fresh_stamp();
    env.insert_module("Domain", dom_stamp, dom_sig, None);
}

/// Builds `Domain.DLS` signature body (`key`, `new_key`, `get`, `set`).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `p` - Cached [`PreludePrims`].
///
/// # Returns
/// Populated [`ModuleSigBody`] for `Domain.DLS`.
fn build_domain_dls_sig(arena: &mut TypeArena, p: PreludePrims) -> ModuleSigBody {
    let mut dls_mod = ModuleSigBody::default();
    dls_mod
        .types
        .insert(String::from("key"), builtin_stamps::DLS_KEY);
    let (v, tv) = arena.fresh_var(TypeLevel::ROOT);
    let key_a = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::DLS_KEY,
        display_name: String::from("Domain.DLS.key"),
        args: vec![tv],
    });
    let split_fn = arr(arena, tv, tv);
    let opt_split = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::OPTION,
        display_name: String::from("option"),
        args: vec![split_fn],
    });
    let init_thunk = arr(arena, p.unit, tv);
    let init_to_key = arr(arena, init_thunk, key_a);
    let split_lbl =
        LabelIdent::new("split_from_parent").map_or(ParamLabel::Nolabel, ParamLabel::Optional);
    let new_key_fn = arena.alloc(Ty::Arrow {
        label: split_lbl,
        domain: opt_split,
        codomain: init_to_key,
    });
    let get_fn = arr(arena, key_a, tv);
    let set_fn = arr2(arena, key_a, tv, p.unit);
    dls_mod.values.insert(
        String::from("new_key"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![v],
                body: new_key_fn,
            },
            symbol_id: None,
        },
    );
    dls_mod.values.insert(
        String::from("get"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![v],
                body: get_fn,
            },
            symbol_id: None,
        },
    );
    dls_mod.values.insert(
        String::from("set"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![v],
                body: set_fn,
            },
            symbol_id: None,
        },
    );
    dls_mod
}

/// Builds operations (`get`, `set`, `exchange`, `compare_and_set`, `fetch_and_add`, optional `make`) for `Atomic` / `Atomic.Loc`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `stamp` - `ATOMIC_T` or `ATOMIC_LOC`.
/// * `disp` - Display name.
/// * `with_make` - Whether to include `make : 'a -> 'a t`.
/// * `p` - Cached [`PreludePrims`].
///
/// # Returns
/// Populated [`ModuleSigBody`].
fn build_atomic_ops_sig(
    arena: &mut TypeArena,
    stamp: StampId,
    disp: &str,
    with_make: bool,
    p: PreludePrims,
) -> ModuleSigBody {
    let mut m = ModuleSigBody::default();
    m.types.insert(String::from("t"), stamp);
    let (v, tv) = arena.fresh_var(TypeLevel::ROOT);
    let cell = arena.alloc(Ty::Constr {
        stamp,
        display_name: disp.to_owned(),
        args: vec![tv],
    });
    if with_make {
        let make_fn = arr(arena, tv, cell);
        for mname in ["make", "make_contended"] {
            m.values.insert(
                String::from(mname),
                SigValueEntry {
                    scheme: TypeScheme {
                        vars: vec![v],
                        body: make_fn,
                    },
                    symbol_id: None,
                },
            );
        }
    }
    let get_fn = arr(arena, cell, tv);
    let set_fn = arr2(arena, cell, tv, p.unit);
    let xchg_fn = arr2(arena, cell, tv, tv);
    let cas_tail = arr2(arena, tv, tv, p.boolean);
    let cas_fn = arr(arena, cell, cas_tail);
    m.values.insert(
        String::from("get"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![v],
                body: get_fn,
            },
            symbol_id: None,
        },
    );
    m.values.insert(
        String::from("set"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![v],
                body: set_fn,
            },
            symbol_id: None,
        },
    );
    m.values.insert(
        String::from("exchange"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![v],
                body: xchg_fn,
            },
            symbol_id: None,
        },
    );
    m.values.insert(
        String::from("compare_and_set"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![v],
                body: cas_fn,
            },
            symbol_id: None,
        },
    );
    let cell_int = arena.alloc(Ty::Constr {
        stamp,
        display_name: disp.to_owned(),
        args: vec![p.int],
    });
    let faa_fn = arr2(arena, cell_int, p.int, p.int);
    m.values.insert(
        String::from("fetch_and_add"),
        SigValueEntry {
            scheme: TypeScheme::mono(faa_fn),
            symbol_id: None,
        },
    );
    let step_fn = arr(arena, cell_int, p.unit);
    for sname in ["incr", "decr"] {
        m.values.insert(
            String::from(sname),
            SigValueEntry {
                scheme: TypeScheme::mono(step_fn),
                symbol_id: None,
            },
        );
    }
    m
}

/// Registers `String`, `Int`, `Float`, `Array`, `Iarray`, `List`, `Fun`, and `Lazy` prelude modules.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
fn register_container_stdlib_modules(arena: &mut TypeArena, env: &mut LexicalEnv, p: PreludePrims) {
    let mut str_mod = ModuleSigBody::default();
    str_mod
        .types
        .insert(String::from("t"), PrimTy::String.builtin_stamp());
    str_mod.values.insert(
        String::from("length"),
        SigValueEntry {
            scheme: TypeScheme::mono(arr(arena, p.string, p.int)),
            symbol_id: None,
        },
    );
    let str_sig = arena.alloc_sig(SemSig::Structure(Box::new(str_mod)));
    let str_stamp = arena.fresh_stamp();
    env.insert_module("String", str_stamp, str_sig, None);

    let mut int_mod = ModuleSigBody::default();
    int_mod
        .types
        .insert(String::from("t"), PrimTy::Int.builtin_stamp());
    for k in ["zero", "one", "minus_one", "max_int", "min_int"] {
        int_mod.values.insert(
            k.to_owned(),
            SigValueEntry {
                scheme: TypeScheme::mono(p.int),
                symbol_id: None,
            },
        );
    }
    let int_sig = arena.alloc_sig(SemSig::Structure(Box::new(int_mod)));
    let int_stamp = arena.fresh_stamp();
    env.insert_module("Int", int_stamp, int_sig, None);

    register_float_and_floatarray_prelude(arena, env, p);
    register_seq_modules(arena, env, p);
    register_list_fun_lazy_modules(arena, env, p);
}

/// Registers built-in `floatarray` plus the `Float` and `Float.Array` prelude modules.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
fn register_float_and_floatarray_prelude(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    p: PreludePrims,
) {
    let flt_arr_ty = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::ARRAY,
        display_name: String::from("array"),
        args: vec![p.float],
    });
    arena.register_type_decl(TypeDeclInfo {
        stamp: builtin_stamps::FLOATARRAY,
        display_name: String::from("floatarray"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(flt_arr_ty),
        kind: SemTypeKind::Alias(flt_arr_ty),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    env.insert_type("floatarray", builtin_stamps::FLOATARRAY, None);

    let mut flt_arr_mod = ModuleSigBody::default();
    flt_arr_mod
        .types
        .insert(String::from("t"), builtin_stamps::FLOATARRAY);
    let fa_ty = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::FLOATARRAY,
        display_name: String::from("Float.Array.t"),
        args: Vec::new(),
    });
    let fa_len_ty = arr(arena, fa_ty, p.int);
    let fa_read_ty = arr2(arena, fa_ty, p.int, p.float);
    let fa_write_tail = arr(arena, p.float, p.unit);
    let fa_write_ty = arr2(arena, fa_ty, p.int, fa_write_tail);
    let fa_make_ty = arr2(arena, p.int, p.float, fa_ty);
    let fa_create_ty = arr(arena, p.int, fa_ty);
    for (fname, fty) in [
        ("length", fa_len_ty),
        ("get", fa_read_ty),
        ("unsafe_get", fa_read_ty),
        ("set", fa_write_ty),
        ("unsafe_set", fa_write_ty),
        ("make", fa_make_ty),
        ("create", fa_create_ty),
    ] {
        flt_arr_mod.values.insert(
            fname.to_owned(),
            SigValueEntry {
                scheme: TypeScheme::mono(fty),
                symbol_id: None,
            },
        );
    }
    let flt_arr_sig = arena.alloc_sig(SemSig::Structure(Box::new(flt_arr_mod)));
    let flt_arr_stamp = arena.fresh_stamp();
    env.register_module_stamp(flt_arr_stamp, flt_arr_sig);

    let mut flt_mod = ModuleSigBody::default();
    flt_mod
        .types
        .insert(String::from("t"), PrimTy::Float.builtin_stamp());
    flt_mod
        .types
        .insert(String::from("floatarray"), builtin_stamps::FLOATARRAY);
    flt_mod.modules.insert(
        String::from("Array"),
        SigModuleEntry {
            stamp: flt_arr_stamp,
            sig_id: flt_arr_sig,
        },
    );
    flt_mod.values.insert(
        String::from("compare"),
        SigValueEntry {
            scheme: TypeScheme::mono(arr2(arena, p.float, p.float, p.int)),
            symbol_id: None,
        },
    );
    let flt_sig = arena.alloc_sig(SemSig::Structure(Box::new(flt_mod)));
    let flt_stamp = arena.fresh_stamp();
    env.insert_module("Float", flt_stamp, flt_sig, None);
}

/// Registers `Array` and `Iarray` prelude modules.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
fn register_seq_modules(arena: &mut TypeArena, env: &mut LexicalEnv, p: PreludePrims) {
    for (mod_name, stamp, ty_name, mutable_set) in [
        ("Array", builtin_stamps::ARRAY, "array", true),
        ("Iarray", builtin_stamps::IARRAY, "iarray", false),
    ] {
        let mut m = ModuleSigBody::default();
        m.types.insert(String::from("t"), stamp);
        let (v, tv) = arena.fresh_var(TypeLevel::ROOT);
        let cty = arena.alloc(Ty::Constr {
            stamp,
            display_name: ty_name.to_owned(),
            args: vec![tv],
        });
        let len_fn = arr(arena, cty, p.int);
        let get_fn = arr2(arena, cty, p.int, tv);
        m.values.insert(
            String::from("length"),
            SigValueEntry {
                scheme: TypeScheme {
                    vars: vec![v],
                    body: len_fn,
                },
                symbol_id: None,
            },
        );
        for gname in ["get", "unsafe_get"] {
            m.values.insert(
                gname.to_owned(),
                SigValueEntry {
                    scheme: TypeScheme {
                        vars: vec![v],
                        body: get_fn,
                    },
                    symbol_id: None,
                },
            );
        }
        if mutable_set {
            m.types
                .insert(String::from("floatarray"), builtin_stamps::FLOATARRAY);
            let set_tail = arr(arena, tv, p.unit);
            let set_fn = arr2(arena, cty, p.int, set_tail);
            for sname in ["set", "unsafe_set"] {
                m.values.insert(
                    sname.to_owned(),
                    SigValueEntry {
                        scheme: TypeScheme {
                            vars: vec![v],
                            body: set_fn,
                        },
                        symbol_id: None,
                    },
                );
            }
            let make_fn = arr2(arena, p.int, tv, cty);
            m.values.insert(
                String::from("make"),
                SigValueEntry {
                    scheme: TypeScheme {
                        vars: vec![v],
                        body: make_fn,
                    },
                    symbol_id: None,
                },
            );
        }
        let msig = arena.alloc_sig(SemSig::Structure(Box::new(m)));
        let mstamp = arena.fresh_stamp();
        env.insert_module(mod_name, mstamp, msig, None);
    }
}

/// Registers `List`, `Fun`, and `Lazy` prelude modules.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
fn register_list_fun_lazy_modules(arena: &mut TypeArena, env: &mut LexicalEnv, p: PreludePrims) {
    let mut list_mod = ModuleSigBody::default();
    list_mod
        .types
        .insert(String::from("t"), builtin_stamps::LIST);
    let (va, ta) = arena.fresh_var(TypeLevel::ROOT);
    let (vb, tb) = arena.fresh_var(TypeLevel::ROOT);
    let la = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![ta],
    });
    let lb = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![tb],
    });
    let f_ab = arr(arena, ta, tb);
    let map_fn = arr2(arena, f_ab, la, lb);
    let len_fn = arr(arena, la, p.int);
    list_mod.values.insert(
        String::from("map"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![va, vb],
                body: map_fn,
            },
            symbol_id: None,
        },
    );
    list_mod.values.insert(
        String::from("length"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![va],
                body: len_fn,
            },
            symbol_id: None,
        },
    );
    let list_sig = arena.alloc_sig(SemSig::Structure(Box::new(list_mod)));
    let list_stamp = arena.fresh_stamp();
    env.insert_module("List", list_stamp, list_sig, None);

    let mut fun_mod = ModuleSigBody::default();
    let (vf, tvf) = arena.fresh_var(TypeLevel::ROOT);
    let id_fn = arr(arena, tvf, tvf);
    fun_mod.values.insert(
        String::from("id"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![vf],
                body: id_fn,
            },
            symbol_id: None,
        },
    );
    let fun_sig = arena.alloc_sig(SemSig::Structure(Box::new(fun_mod)));
    let fun_stamp = arena.fresh_stamp();
    env.insert_module("Fun", fun_stamp, fun_sig, None);

    let mut lazy_mod = ModuleSigBody::default();
    lazy_mod
        .types
        .insert(String::from("t"), builtin_stamps::LAZY_T);
    let (vlz, tvlz) = arena.fresh_var(TypeLevel::ROOT);
    let lty = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LAZY_T,
        display_name: String::from("lazy_t"),
        args: vec![tvlz],
    });
    let force_fn = arr(arena, lty, tvlz);
    lazy_mod.values.insert(
        String::from("force"),
        SigValueEntry {
            scheme: TypeScheme {
                vars: vec![vlz],
                body: force_fn,
            },
            symbol_id: None,
        },
    );
    let lazy_sig = arena.alloc_sig(SemSig::Structure(Box::new(lazy_mod)));
    let lazy_stamp = arena.fresh_stamp();
    env.insert_module("Lazy", lazy_stamp, lazy_sig, None);

    register_oo_and_location_prelude(arena, env, p);
}

/// Registers the `Oo` (`id`, `copy`) prelude module and built-in `__LINE__` / `__FILE__` / `__MODULE__` / `__LOC__` / `__FUNCTION__` / `__POS__` location values.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
fn register_oo_and_location_prelude(arena: &mut TypeArena, env: &mut LexicalEnv, p: PreludePrims) {
    let mut oo_mod = ModuleSigBody::default();
    let (_, id_obj_ty) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::new(),
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: TypeLevel::new(u32::MAX),
    });
    let (_, copy_obj_ty) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::new(),
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: TypeLevel::new(u32::MAX),
    });
    let id_fn = arr(arena, id_obj_ty, p.int);
    let copy_fn = arr(arena, copy_obj_ty, copy_obj_ty);
    oo_mod.values.insert(
        String::from("id"),
        SigValueEntry {
            scheme: TypeScheme::mono(id_fn),
            symbol_id: None,
        },
    );
    oo_mod.values.insert(
        String::from("copy"),
        SigValueEntry {
            scheme: TypeScheme::mono(copy_fn),
            symbol_id: None,
        },
    );
    let oo_sig = arena.alloc_sig(SemSig::Structure(Box::new(oo_mod)));
    let oo_stamp = arena.fresh_stamp();
    env.insert_module("Oo", oo_stamp, oo_sig, None);

    env.insert_value("__LINE__", TypeScheme::mono(p.int), None);
    for loc_str in ["__FILE__", "__MODULE__", "__LOC__", "__FUNCTION__"] {
        env.insert_value(loc_str, TypeScheme::mono(p.string), None);
    }
    let pos_ty = arena.alloc(Ty::Tuple(vec![
        (None, p.string),
        (None, p.int),
        (None, p.int),
        (None, p.int),
    ]));
    env.insert_value("__POS__", TypeScheme::mono(pos_ty), None);
    register_bigarray_prelude(arena, env, p);
}

/// Registers the built-in `Bigarray` (`kind`, `layout`, `Array0..Array3`, `Genarray`) prelude module
/// so `base.{i1, ..., iN}` indexing resolves `Bigarray.<Sub>.{get,set}` even without `-I stdlib`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
fn register_bigarray_prelude(arena: &mut TypeArena, env: &mut LexicalEnv, p: PreludePrims) {
    for (stamp, disp, arity) in [
        (builtin_stamps::BA_C_LAYOUT, "Bigarray.c_layout", 0_usize),
        (
            builtin_stamps::BA_FORTRAN_LAYOUT,
            "Bigarray.fortran_layout",
            0,
        ),
        (builtin_stamps::BA_LAYOUT, "Bigarray.layout", 1),
        (builtin_stamps::BA_KIND, "Bigarray.kind", 2),
        (builtin_stamps::BA_GENARRAY, "Bigarray.Genarray.t", 3),
        (builtin_stamps::BA_ARRAY0, "Bigarray.Array0.t", 3),
        (builtin_stamps::BA_ARRAY1, "Bigarray.Array1.t", 3),
        (builtin_stamps::BA_ARRAY2, "Bigarray.Array2.t", 3),
        (builtin_stamps::BA_ARRAY3, "Bigarray.Array3.t", 3),
    ] {
        let mut pvars = Vec::with_capacity(arity);
        for _ in 0..arity {
            pvars.push(arena.fresh_var(TypeLevel::ROOT).0);
        }
        arena.register_type_decl(TypeDeclInfo {
            stamp,
            display_name: disp.to_owned(),
            param_vars: pvars,
            variances: vec![Variance::Invariant; arity],
            injectivities: vec![InjectivityFlag::Injective; arity],
            manifest: None,
            kind: SemTypeKind::Abstract,
            private_flag: PrivateFlag::Public,
            unboxed: UnboxedFlag::Boxed,
            local_scope_depth: None,
        });
    }
    let mut ba_mod = ModuleSigBody::default();
    for (tname, st) in [
        ("kind", builtin_stamps::BA_KIND),
        ("layout", builtin_stamps::BA_LAYOUT),
        ("c_layout", builtin_stamps::BA_C_LAYOUT),
        ("fortran_layout", builtin_stamps::BA_FORTRAN_LAYOUT),
    ] {
        ba_mod.types.insert(tname.to_owned(), st);
    }
    register_bigarray_submodules(arena, env, p, &mut ba_mod);
    let ba_sig = arena.alloc_sig(SemSig::Structure(Box::new(ba_mod)));
    let ba_stamp = arena.fresh_stamp();
    env.insert_module("Bigarray", ba_stamp, ba_sig, None);
}

/// Populates `Array0`, `Array1`, `Array2`, `Array3`, and `Genarray` inside `ba_mod`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `p` - Cached [`PreludePrims`].
/// * `ba_mod` - Parent `Bigarray` [`ModuleSigBody`].
fn register_bigarray_submodules(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    p: PreludePrims,
    ba_mod: &mut ModuleSigBody,
) {
    let int_arr = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::ARRAY,
        display_name: String::from("array"),
        args: vec![p.int],
    });
    for (sub_name, stamp, disp, rank_opt) in [
        (
            "Array0",
            builtin_stamps::BA_ARRAY0,
            "Bigarray.Array0.t",
            Some(0_usize),
        ),
        (
            "Array1",
            builtin_stamps::BA_ARRAY1,
            "Bigarray.Array1.t",
            Some(1),
        ),
        (
            "Array2",
            builtin_stamps::BA_ARRAY2,
            "Bigarray.Array2.t",
            Some(2),
        ),
        (
            "Array3",
            builtin_stamps::BA_ARRAY3,
            "Bigarray.Array3.t",
            Some(3),
        ),
        (
            "Genarray",
            builtin_stamps::BA_GENARRAY,
            "Bigarray.Genarray.t",
            None,
        ),
    ] {
        let sub_sig = build_bigarray_submodule_sig(arena, p, int_arr, (stamp, disp, rank_opt));
        let sub_st = arena.fresh_stamp();
        env.register_module_stamp(sub_st, sub_sig);
        ba_mod.modules.insert(
            sub_name.to_owned(),
            SigModuleEntry {
                stamp: sub_st,
                sig_id: sub_sig,
            },
        );
    }
}

/// Synthesizes the signature of one `Bigarray` submodule (`Array0..Array3` or `Genarray`).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `p` - Cached [`PreludePrims`].
/// * `int_arr` - Pre-allocated `int array` [`TypeId`].
/// * `spec` - Triple `(type_stamp, display_name, fixed_rank)` for the submodule's `t`.
///
/// # Returns
/// Allocated [`SigId`] exporting `t`, `get`, `unsafe_get`, `set`, and `unsafe_set`.
fn build_bigarray_submodule_sig(
    arena: &mut TypeArena,
    p: PreludePrims,
    int_arr: TypeId,
    spec: (StampId, &str, Option<usize>),
) -> SigId {
    let (stamp, disp, rank_opt) = spec;
    let mut sub = ModuleSigBody::default();
    sub.types.insert(String::from("t"), stamp);
    let (va, ta) = arena.fresh_var(TypeLevel::ROOT);
    let (vb, tb) = arena.fresh_var(TypeLevel::ROOT);
    let (vc, tc) = arena.fresh_var(TypeLevel::ROOT);
    let ba_ty = arena.alloc(Ty::Constr {
        stamp,
        display_name: disp.to_owned(),
        args: vec![ta, tb, tc],
    });
    let (get_body, set_body) = if let Some(rank) = rank_opt {
        let mut g_tail = ta;
        let mut s_tail = arr(arena, ta, p.unit);
        for _ in 0..rank {
            g_tail = arr(arena, p.int, g_tail);
            s_tail = arr(arena, p.int, s_tail);
        }
        (arr(arena, ba_ty, g_tail), arr(arena, ba_ty, s_tail))
    } else {
        let set_tail = arr(arena, ta, p.unit);
        (
            arr2(arena, ba_ty, int_arr, ta),
            arr2(arena, ba_ty, int_arr, set_tail),
        )
    };
    for gname in ["get", "unsafe_get"] {
        sub.values.insert(
            gname.to_owned(),
            SigValueEntry {
                scheme: TypeScheme {
                    vars: vec![va, vb, vc],
                    body: get_body,
                },
                symbol_id: None,
            },
        );
    }
    for sname in ["set", "unsafe_set"] {
        sub.values.insert(
            sname.to_owned(),
            SigValueEntry {
                scheme: TypeScheme {
                    vars: vec![va, vb, vc],
                    body: set_body,
                },
                symbol_id: None,
            },
        );
    }
    arena.alloc_sig(SemSig::Structure(Box::new(sub)))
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
