// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multi-namespace OCaml 5.5.2 lexical resolver, symbol table dumper, and standard prelude.
//!
//! Tracks bindings across all 8 OCaml namespaces (`Values`, `Types`, `Constructors`, `Labels`,
//! `Modules`, `ModuleTypes`, `Classes`, `ClassTypes`) plus object instance variables (`InstVars`),
//! recording every `DEF` and `REF` coordinate for `olang-fc1 -fdebug-dump-symbols`.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use olang_error::{OlangError, OlangResult};
use olang_syntax::{
    ast::{
        ClosedFlag, InjectivityFlag, ModPath, ModTypeName, MutableFlag, ParamLabel, PrivateFlag,
        QualIdent, ValueName, Variance,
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
        if let Some(def) = self.defs.get(idx)
            && let Some(def_loc) = def.loc.clone()
        {
            self.refs.push(SymbolRef {
                use_loc,
                def_id,
                def_loc,
                namespace: def.namespace,
                name: def.name.clone(),
            });
        }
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
    /// `Labels` namespace (`contents -> FieldInfo`).
    pub fields: BTreeMap<String, FieldInfo>,
    /// `Modules` namespace (`M -> (StampId, SigId, Option<SymbolId>)`).
    pub modules: BTreeMap<String, (StampId, SigId, Option<SymbolId>)>,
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
        self.top_mut()
            .values
            .insert(name.into(), EnvValue { scheme, symbol_id });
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
        self.top_mut().types.insert(name.into(), (stamp, symbol_id));
    }

    /// Binds a locally abstract `(type a)` rigid [`TypeId`] in the innermost scope.
    ///
    /// # Arguments
    /// * `name` - Locally abstract type name.
    /// * `ty` - Skolem [`TypeId`].
    pub fn insert_rigid_type(&mut self, name: impl Into<String>, ty: TypeId) {
        self.top_mut().rigid_types.insert(name.into(), ty);
    }

    /// Binds a variant, GADT, or exception constructor in the innermost scope.
    ///
    /// # Arguments
    /// * `info` - [`CtorInfo`] descriptor.
    /// * `symbol_id` - Optional [`SymbolId`].
    pub fn insert_ctor(&mut self, info: CtorInfo, symbol_id: Option<SymbolId>) {
        let key = info.name.clone();
        self.top_mut().ctors.insert(key, (info, symbol_id));
    }

    /// Binds a record field descriptor in the innermost scope.
    ///
    /// # Arguments
    /// * `info` - [`FieldInfo`] descriptor.
    pub fn insert_field(&mut self, info: FieldInfo) {
        self.top_mut().fields.insert(info.name.clone(), info);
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
        self.register_module_stamp(stamp, sig_id);
        self.top_mut()
            .modules
            .insert(name.into(), (stamp, sig_id, symbol_id));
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
        self.top_mut()
            .mod_types
            .insert(name.into(), (sig_id, symbol_id));
    }

    /// Binds a class in the innermost scope.
    ///
    /// # Arguments
    /// * `info` - [`ClassInfo`] descriptor.
    /// * `symbol_id` - Optional [`SymbolId`].
    pub fn insert_class(&mut self, info: ClassInfo, symbol_id: Option<SymbolId>) {
        let key = info.name.clone();
        self.top_mut().classes.insert(key, (info, symbol_id));
    }

    /// Binds a class type in the innermost scope.
    ///
    /// # Arguments
    /// * `info` - [`ClassInfo`] descriptor.
    /// * `symbol_id` - Optional [`SymbolId`].
    pub fn insert_class_type(&mut self, info: ClassInfo, symbol_id: Option<SymbolId>) {
        let key = info.name.clone();
        self.top_mut().class_types.insert(key, (info, symbol_id));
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
        for (k, v) in &body.values {
            self.insert_value(k.clone(), v.scheme.clone(), v.symbol_id);
        }
        for (k, &stamp) in &body.types {
            self.insert_type(k.clone(), stamp, None);
        }
        for c in body.ctors.values() {
            self.insert_ctor(c.clone(), None);
        }
        for f in body.fields.values() {
            self.insert_field(f.clone());
        }
        for (k, m) in &body.modules {
            self.insert_module(k.clone(), m.stamp, m.sig_id, None);
        }
        for (k, &st) in &body.mod_types {
            self.insert_mod_type(k.clone(), st, None);
        }
        for c in body.classes.values() {
            self.insert_class(c.clone(), None);
        }
        for ct in body.class_types.values() {
            self.insert_class_type(ct.clone(), None);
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
                for frame in self.frames_rev() {
                    if let Some(&(stamp, sig_id, sym_opt)) = frame.modules.get(u.as_str()) {
                        if let Some(sym) = sym_opt {
                            symbols.record_ref(source_map.resolve_offset(span.start()), sym);
                        } else {
                            arena.activate_cmi_module(u.as_str())?;
                        }
                        return Ok((stamp, sig_id, u.as_str().to_owned()));
                    }
                }
                Err(name_err(
                    source_map,
                    span,
                    u.as_str(),
                    "module",
                    "unbound module",
                ))
            }
            ModPath::Dot(parent, sub) => {
                let (_, parent_sig, parent_name) =
                    self.resolve_mod_path(arena, parent, source_map, span, symbols)?;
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
                Ok((
                    entry.stamp,
                    entry.sig_id,
                    format!("{parent_name}.{}", sub.as_str()),
                ))
            }
            ModPath::Apply(func_path, arg_path) => {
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
        for frame in self.frames_rev() {
            if let Some(v) = frame.values.get(&key) {
                if let Some(sym) = v.symbol_id {
                    symbols.record_ref(source_map.resolve_offset(span.start()), sym);
                }
                return Ok(v.scheme.clone());
            }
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
        for frame in self.frames_rev() {
            if let Some(&(stamp, sym_opt)) = frame.types.get(raw) {
                if let Some(sym) = sym_opt {
                    symbols.record_ref(source_map.resolve_offset(span.start()), sym);
                }
                let disp = arena
                    .get_type_decl(stamp)
                    .map_or_else(|| raw.to_owned(), |d| d.display_name.clone());
                return Ok((stamp, disp));
            }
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
        let raw = qctor.name.as_str();
        if let Some(mp) = &qctor.module_path {
            let (_, sig_id, _) = self.resolve_mod_path(arena, mp, source_map, span, symbols)?;
            let SemSig::Structure(body) = arena.get_sig(sig_id)? else {
                return Err(name_err(
                    source_map,
                    span,
                    raw,
                    "constructor",
                    "expected structure",
                ));
            };
            return body.ctors.get(raw).cloned().ok_or_else(|| {
                name_err(source_map, span, raw, "constructor", "unbound constructor")
            });
        }
        if let Some(owner_stamp) = expected_owner {
            for frame in self.frames_rev() {
                if let Some((info, sym_opt)) = frame.ctors.get(raw)
                    && info.owner_stamp == owner_stamp
                {
                    if let Some(sym) = *sym_opt {
                        symbols.record_ref(source_map.resolve_offset(span.start()), sym);
                    }
                    return Ok(info.clone());
                }
            }
            if let Some(decl) = arena.get_type_decl(owner_stamp)
                && let SemTypeKind::Variant(ctors) = &decl.kind
                && let Some(found) = ctors.iter().find(|c| c.name == raw)
            {
                return Ok(found.clone());
            }
        }
        for frame in self.frames_rev() {
            if let Some((info, sym_opt)) = frame.ctors.get(raw) {
                if let Some(sym) = *sym_opt {
                    symbols.record_ref(source_map.resolve_offset(span.start()), sym);
                }
                return Ok(info.clone());
            }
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
        let raw = qfield.name.as_str();
        if let Some(mp) = &qfield.module_path {
            let (_, sig_id, _) = self.resolve_mod_path(arena, mp, source_map, span, symbols)?;
            let SemSig::Structure(body) = arena.get_sig(sig_id)? else {
                return Err(name_err(
                    source_map,
                    span,
                    raw,
                    "label",
                    "expected structure",
                ));
            };
            return body
                .fields
                .get(raw)
                .cloned()
                .ok_or_else(|| name_err(source_map, span, raw, "label", "unbound record field"));
        }
        if let Some(owner_stamp) = expected_owner
            && let Some(decl) = arena.get_type_decl(owner_stamp)
            && let SemTypeKind::Record(fields) = &decl.kind
            && let Some(found) = fields.iter().find(|f| f.name == raw)
        {
            return Ok(found.clone());
        }
        for frame in self.frames_rev() {
            if let Some(info) = frame.fields.get(raw) {
                return Ok(info.clone());
            }
        }
        Err(name_err(
            source_map,
            span,
            raw,
            "label",
            "unbound record field",
        ))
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
        for frame in self.frames_rev() {
            if let Some(&(sig_id, sym_opt)) = frame.mod_types.get(key) {
                if let Some(sym) = sym_opt {
                    symbols.record_ref(source_map.resolve_offset(span.start()), sym);
                }
                return Ok(sig_id);
            }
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
    pub fn resolve_class(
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
        for frame in self.frames_rev() {
            let entry = if for_class_type {
                frame
                    .class_types
                    .get(raw)
                    .or_else(|| frame.classes.get(raw))
            } else {
                frame.classes.get(raw)
            };
            if let Some((info, sym_opt)) = entry {
                if let Some(sym) = *sym_opt {
                    symbols.record_ref(source_map.resolve_offset(span.start()), sym);
                }
                return Ok(info.clone());
            }
        }
        Err(name_err(source_map, span, raw, "class", "unbound class"))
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
                payload: CtorPayload::Tuple(vec![p.string]),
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
        link: None,
        level: TypeLevel::new(u32::MAX),
    });
    let (_, copy_obj_ty) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::new(),
        open_flag: ClosedFlag::Open,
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
