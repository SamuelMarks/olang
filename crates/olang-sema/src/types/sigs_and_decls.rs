// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Semantic ADT/record/class declarations, module signature bodies, and arena accessors.

use super::{
    AtomicFieldFlag, ExternalDeclMeta, GadtFlag, ObjRowId, ObjRowState, PolyRowId, PolyRowState,
    SigId, SnapshotId, Ty, TypeArena, TypeId, TypeScheme, TypeVarState, UnboxedFlag, WeakFlag,
};
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_syntax::ast::InjectivityFlag;
use olang_syntax::ast::MutableFlag;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::Variance;
use olang_syntax::ast::VirtualFlag;
use olang_types::compiler::ExternalTypeTag;
use olang_types::compiler::SkolemId;
use olang_types::compiler::StampId;
use olang_types::compiler::SymbolId;
use olang_types::compiler::TypeLevel;
use olang_types::compiler::TypeVarId;
use olang_types::compiler::UpperIdent;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Constructor payload shape in [`CtorInfo`].
#[derive(Clone, Debug)]
pub enum CtorPayload {
    /// Nullary constant constructor (`None`, `Red`, `AskInt`).
    Nullary,
    /// Positional product arguments (`Some of 'a`, `Pair of int * string`).
    Tuple(Vec<TypeId>),
    /// Inline record constructor (`Node of { mutable x : int; y : float }`).
    InlineRecord(Vec<FieldInfo>),
}

/// Resolved algebraic, GADT, or extensible (`exn` / `Effect.t`) constructor metadata.
#[derive(Clone, Debug)]
pub struct CtorInfo {
    /// Unqualified constructor name (`"Some"`, `"VCons"`, `"AskInt"`).
    pub name: String,
    /// [`StampId`] of the owning type (`option`, `vec`, `Effect.t`, `exn`).
    pub owner_stamp: StampId,
    /// Display name of the owning type (`"option"`, `"Effect.t"`).
    pub owner_name: String,
    /// Universally quantified type variables appearing in the constructor return indices.
    pub universal_vars: Vec<TypeVarId>,
    /// Existential type variables appearing ONLY in payload arguments (skolemized per match arm).
    pub existential_vars: Vec<(String, TypeVarId)>,
    /// Constructor payload specification.
    pub payload: CtorPayload,
    /// Result type arguments applied to `owner_stamp` (`[zero]` for `VNil : ('a, zero) vec`).
    pub ret_args: Vec<TypeId>,
    /// Whether this constructor refines GADT indices.
    pub gadt_flag: GadtFlag,
    /// Independent 0-based runtime tag within the nullary or non-nullary partition.
    pub runtime_tag: u16,
}

/// Resolved record or inline-record field metadata.
#[derive(Clone, Debug)]
pub struct FieldInfo {
    /// Field identifier (`"contents"`, `"effc"`).
    pub name: String,
    /// [`StampId`] of the owning record or inline-record constructor.
    pub owner_stamp: StampId,
    /// Display name of the owning record type.
    pub owner_name: String,
    /// Type parameters of the owning type declaration.
    pub type_params: Vec<TypeVarId>,
    /// Result type arguments of the owning record (`[param0, ...]`).
    pub owner_args: Vec<TypeId>,
    /// Field value type (may be [`Ty::Poly`] for higher-rank fields like `effc`).
    pub field_ty: TypeId,
    /// `Immutable` vs `Mutable`.
    pub mutability: MutableFlag,
    /// OCaml 5.4 `[@atomic]` field marker.
    pub atomic: AtomicFieldFlag,
    /// 0-based field slot index inside the record block.
    pub slot_index: usize,
}

/// Representation body of a resolved [`TypeDeclInfo`].
#[derive(Clone, Debug)]
pub enum SemTypeKind {
    /// Opaque abstract type (`type t`).
    Abstract,
    /// Pure type abbreviation (`type 'a pair = 'a * 'a`).
    Alias(TypeId),
    /// Closed algebraic or GADT variant (`type t = A | B of int`).
    Variant(Vec<CtorInfo>),
    /// Record type (`type r = { x : int }`).
    Record(Vec<FieldInfo>),
    /// Extensible open type (`type _ Effect.t = ..`, `type exn = ..`).
    Open,
    /// OCaml 5.5 nominal FFI external type (`type t = external "tag"`).
    External(ExternalTypeTag),
}

/// Registered semantic metadata for a nominal/alias `type` declaration.
#[derive(Clone, Debug)]
pub struct TypeDeclInfo {
    /// Unique [`StampId`] identifying this type declaration.
    pub stamp: StampId,
    /// Qualified or local display name.
    pub display_name: String,
    /// Formal parameter [`TypeVarId`]s used in `manifest` / `kind`.
    pub param_vars: Vec<TypeVarId>,
    /// Per-parameter [`Variance`].
    pub variances: Vec<Variance>,
    /// Per-parameter [`InjectivityFlag`].
    pub injectivities: Vec<InjectivityFlag>,
    /// Optional manifest equation (`= ty`).
    pub manifest: Option<TypeId>,
    /// Variant, record, abstract, open, or 5.5 external body.
    pub kind: SemTypeKind,
    /// `Public` vs `Private` representation visibility.
    pub private_flag: PrivateFlag,
    /// `[@@unboxed]` single-field erasure marker.
    pub unboxed: UnboxedFlag,
    /// `Some(scope_depth)` when declared via OCaml 5.5 `let type ... in`, for escape checking.
    pub local_scope_depth: Option<u32>,
}

impl TypeDeclInfo {
    /// Returns the record fields slice when `self.kind` is [`SemTypeKind::Record`], or `&[]` otherwise.
    ///
    /// # Returns
    /// Slice of [`FieldInfo`] entries.
    #[must_use]
    pub const fn record_fields(&self) -> &[FieldInfo] {
        match &self.kind {
            SemTypeKind::Record(fs) => fs.as_slice(),
            SemTypeKind::Abstract
            | SemTypeKind::Alias(_)
            | SemTypeKind::Variant(_)
            | SemTypeKind::Open
            | SemTypeKind::External(_) => &[],
        }
    }
}

/// Resolved class or class-type metadata supporting inheritance, `new`, and `#cls` rows.
#[derive(Clone, Debug)]
pub struct ClassInfo {
    /// Unique [`StampId`] of the class or class-type.
    pub stamp: StampId,
    /// Class identifier.
    pub name: String,
    /// Formal bracketed `[ 'a ]` type parameter variables.
    pub type_params: Vec<TypeVarId>,
    /// `Concrete` vs `Virtual` class declaration modifier.
    pub virtual_flag: VirtualFlag,
    /// Constructor value arrow/object type returned by `new cls` (using public object row).
    pub constructor_ty: TypeId,
    /// Public methods `(name -> ty)` exposed on instances and `#cls` row types.
    pub public_methods: BTreeMap<String, TypeId>,
    /// Private methods `(name -> ty)` inherited by subclasses (`self#m` / `super#m`).
    pub private_methods: BTreeMap<String, TypeId>,
    /// Set of still-unimplemented `method virtual` / `val virtual` names.
    pub virtual_members: BTreeSet<String>,
    /// Instance variables `(name -> (ty, mutability))` inherited across `inherit`.
    pub inst_vars: BTreeMap<String, (TypeId, MutableFlag)>,
}

/// Value component inside a module signature [`ModuleSigBody`].
#[derive(Clone, Debug)]
pub struct SigValueEntry {
    /// Exported value [`TypeScheme`].
    pub scheme: TypeScheme,
    /// Optional source [`SymbolId`].
    pub symbol_id: Option<SymbolId>,
}

/// Submodule component inside a module signature [`ModuleSigBody`].
#[derive(Clone, Debug)]
pub struct SigModuleEntry {
    /// Canonical identity [`StampId`] of this submodule (used for applicative functor paths).
    pub stamp: StampId,
    /// Submodule signature [`SigId`].
    pub sig_id: SigId,
}

/// Functor formal parameter inside [`SemSig::Functor`].
#[derive(Clone, Debug)]
pub enum SemFunctorParam {
    /// Generative unit parameter `()`.
    Unit,
    /// Applicative parameter `(X : S)` with parameter module [`StampId`] and [`SigId`].
    Named {
        /// Optional parameter name (`None` for `_`).
        name: Option<UpperIdent>,
        /// Parameter module [`StampId`] referenced by `X.t` inside `result`.
        param_stamp: StampId,
        /// Parameter signature [`SigId`].
        sig_id: SigId,
    },
}

/// Dynamic runtime slot kind inside a module block (for slot-thinning coercion calculation).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DynamicSlot {
    /// Exported `val` or `external` runtime value slot.
    Value(String),
    /// Exported generative `exception` slot.
    Exception(String),
    /// Exported child `module` or `functor` slot.
    Module(String),
    /// Exported `class` descriptor slot.
    Class(String),
}

/// Concrete `sig ... end` / `struct ... end` body inside [`SemSig::Structure`].
#[derive(Clone, Debug, Default)]
pub struct ModuleSigBody {
    /// Value bindings (`val` / `let` / `external`).
    pub values: BTreeMap<String, SigValueEntry>,
    /// Type declarations (`name -> StampId`).
    pub types: BTreeMap<String, StampId>,
    /// Variant, GADT, and exception constructors (`name -> CtorInfo`).
    pub ctors: BTreeMap<String, CtorInfo>,
    /// Record fields (`name -> FieldInfo`).
    pub fields: BTreeMap<String, FieldInfo>,
    /// Nested submodules and functors (`name -> SigModuleEntry`).
    pub modules: BTreeMap<String, SigModuleEntry>,
    /// Nested module-type definitions (`name -> SigId`).
    pub mod_types: BTreeMap<String, SigId>,
    /// Class definitions (`name -> ClassInfo`).
    pub classes: BTreeMap<String, ClassInfo>,
    /// Class-type definitions (`name -> ClassInfo`).
    pub class_types: BTreeMap<String, ClassInfo>,
    /// Ordered declaration items preserved for canonical `.ocmi` printing and runtime slot layout.
    pub ordered_items: Vec<SigOrderedItem>,
    /// Dynamic runtime slots in physical block slot order.
    pub dynamic_slots: Vec<DynamicSlot>,
    /// Optional per-component [`olang_types::span::SourceSpan`] table `(namespace_tag, item_name) -> span`.
    pub item_spans: BTreeMap<(u8, String), olang_types::span::SourceSpan>,
    /// Ordered candidate stacks per constructor name (oldest to newest) for type-directed disambiguation.
    pub ctor_candidates: BTreeMap<String, Vec<CtorInfo>>,
    /// Ordered candidate stacks per record field name (oldest to newest) for type-directed disambiguation.
    pub field_candidates: BTreeMap<String, Vec<FieldInfo>>,
    /// Exported extensible variant constructors (`type t += ...` / `Effect.t += ...`) in declaration order.
    pub ext_ctors: Vec<CtorInfo>,
    /// Exported `external` primitive C ABI metadata keyed by value identifier.
    pub external_decls: BTreeMap<String, ExternalDeclMeta>,
    /// Attached `[@@deprecated]` and `[@@alert <name> "<msg>"]` annotations keyed by `(namespace_tag, item_name)`.
    pub item_alerts: BTreeMap<(u8, String), Vec<(String, String)>>,
    /// Extracted `(** ... *)` docstrings keyed by `(namespace_tag, item_name)` (or `(0, "")` for module header).
    pub item_docs: BTreeMap<(u8, String), String>,
    /// Deferred `-no-alias-deps` root module aliases (`bound_name -> target_root_module`).
    pub module_aliases: BTreeMap<String, String>,
}

impl ModuleSigBody {
    /// Inserts a constructor into [`Self::ctors`] while appending it to [`Self::ctor_candidates`].
    ///
    /// # Arguments
    /// * `ctor` - [`CtorInfo`] to record on this signature body.
    pub fn record_ctor(&mut self, ctor: CtorInfo) {
        let name = ctor.name.clone();
        let stack = self.ctor_candidates.entry(name.clone()).or_default();
        stack.retain(|prev| prev.owner_stamp != ctor.owner_stamp);
        stack.push(ctor.clone());
        self.ctors.insert(name, ctor);
    }

    /// Inserts a record field into [`Self::fields`] while appending it to [`Self::field_candidates`].
    ///
    /// # Arguments
    /// * `field` - [`FieldInfo`] to record on this signature body.
    pub fn record_field(&mut self, field: FieldInfo) {
        let name = field.name.clone();
        let stack = self.field_candidates.entry(name.clone()).or_default();
        stack.retain(|prev| prev.owner_stamp != field.owner_stamp);
        stack.push(field.clone());
        self.fields.insert(name, field);
    }

    /// Returns all candidate [`CtorInfo`]s for `name` ordered newest-first (falling back to [`Self::ctors`]).
    ///
    /// # Arguments
    /// * `name` - Unqualified constructor identifier.
    ///
    /// # Returns
    /// Newest-first vector of [`CtorInfo`] candidates.
    #[must_use]
    pub fn lookup_ctor_candidates(&self, name: &str) -> Vec<CtorInfo> {
        if let Some(stack) = self.ctor_candidates.get(name)
            && !stack.is_empty()
        {
            let mut out: Vec<CtorInfo> = stack.iter().rev().cloned().collect();
            if let Some(top) = self.ctors.get(name)
                && out.first().is_none_or(|c| c.owner_stamp != top.owner_stamp)
            {
                out.insert(0, top.clone());
            }
            return out;
        }
        self.ctors.get(name).cloned().into_iter().collect()
    }

    /// Returns all candidate [`FieldInfo`]s for `name` ordered newest-first (falling back to [`Self::fields`]).
    ///
    /// # Arguments
    /// * `name` - Unqualified record field identifier.
    ///
    /// # Returns
    /// Newest-first vector of [`FieldInfo`] candidates.
    #[must_use]
    pub fn lookup_field_candidates(&self, name: &str) -> Vec<FieldInfo> {
        if let Some(stack) = self.field_candidates.get(name)
            && !stack.is_empty()
        {
            let mut out: Vec<FieldInfo> = stack.iter().rev().cloned().collect();
            if let Some(top) = self.fields.get(name)
                && out.first().is_none_or(|f| f.owner_stamp != top.owner_stamp)
            {
                out.insert(0, top.clone());
            }
            return out;
        }
        self.fields.get(name).cloned().into_iter().collect()
    }
}

/// Ordered signature item entry used to emit deterministic canonical `.ocmi` interfaces.
#[derive(Clone, Debug)]
pub enum SigOrderedItem {
    /// `type ...` declaration by [`StampId`].
    Type(String, StampId),
    /// `val name : scheme` specification.
    Value(String),
    /// `exception Name ...` specification.
    Exception(String),
    /// `module Name : Sig` specification.
    Module(String),
    /// `module type Name = Sig` specification.
    ModuleType(String, Option<SigId>),
    /// `class name : ...` specification.
    Class(String),
    /// `class type name = ...` specification.
    ClassType(String),
    /// Deferred `-no-alias-deps` `module Name = Target` specification.
    ModuleAlias(String, String),
}

/// Semantic module signature (`struct`/`sig` body vs `functor` arrow).
#[derive(Clone, Debug)]
pub enum SemSig {
    /// Structure or signature block.
    Structure(Box<ModuleSigBody>),
    /// Applicative or generative functor signature.
    Functor {
        /// Formal parameter (`Unit` or `Named`).
        param: SemFunctorParam,
        /// Result signature [`SigId`] (which may reference `param_stamp` types).
        result: SigId,
    },
}

/// Runtime module block thinning coercion witness computed during `(M : S)` ascription.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModuleCoercion {
    /// For each exported [`DynamicSlot`] in target signature `S`, the source slot index in `M`.
    pub exported_to_source_slots: Vec<usize>,
    /// Nested submodule coercions keyed by exported slot index in `exported_to_source_slots`.
    pub sub_coercions: BTreeMap<usize, Self>,
}

/// Resolved target of a custom or `Bigarray` indexing expression (`a.%(i)`, `a.M.(i)`, `ba.{i, j}`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedIndexOp {
    /// Optional qualifying module path (`Some("M")` or `Some("Bigarray.Array2")`).
    pub module_path: Option<String>,
    /// Canonical operator or function identifier (`".%()"`, `".%()<-"`, `"get"`, `"set"`).
    pub operator_name: String,
    /// Single-index vs semicolon/comma multi-index arity.
    pub arity: olang_syntax::ast::IndexOpArity,
    /// Read (`Get`) vs `<-` mutation (`Set`) access mode.
    pub access: olang_syntax::ast::IndexOpAccess,
}

/// Span-indexed snapshot of visible lexical bindings recorded for `.ocmt` v2 and `olang-lsp` completion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LexicalScopeSnapshot {
    /// Byte span `[start_byte, end_byte)` governed by this lexical scope.
    pub span: olang_types::span::SourceSpan,
    /// Visible value identifiers mapped to rendered OCaml type strings.
    pub values: BTreeMap<String, String>,
    /// Visible module identifiers in scope.
    pub modules: Vec<String>,
}

/// Extracted `(** ... *)` documentation comment attached to a span or declaration for `.ocmt` v2.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtractedDocstring {
    /// Byte span of the documented item.
    pub span: olang_types::span::SourceSpan,
    /// Optional item identifier (`"foo"`, `"M"`, `"t"`).
    pub item_name: Option<String>,
    /// Cleaned docstring text body.
    pub body: String,
}

impl TypeArena {
    /// Allocates a [`SemSig`] module signature and returns its [`SigId`].
    ///
    /// # Arguments
    /// * `sig_val` - Module signature to store.
    ///
    /// # Returns
    /// Newly minted [`SigId`].
    pub fn alloc_sig(&mut self, sig_val: SemSig) -> SigId {
        let idx = u32::try_from(self.sigs.len()).unwrap_or(u32::MAX);
        self.sigs.push(sig_val);
        SigId::new(idx)
    }

    /// Overwrites an existing [`SigId`] slot (used when sealing `module rec` forward signatures).
    ///
    /// # Arguments
    /// * `id` - Target [`SigId`].
    /// * `sig_val` - Replacement [`SemSig`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `id` is out of bounds.
    pub fn replace_sig(&mut self, id: SigId, sig_val: SemSig) -> OlangResult<()> {
        let idx = usize::try_from(id.raw()).unwrap_or(usize::MAX);
        let slot = self
            .sigs
            .get_mut(idx)
            .ok_or_else(|| OlangError::InvalidDomainValue {
                type_name: "SigId",
                rejected_value: id.raw().to_string(),
                constraint: "signature index out of bounds",
            })?;
        *slot = sig_val;
        Ok(())
    }

    /// Retrieves a [`Ty`] by [`TypeId`].
    ///
    /// # Arguments
    /// * `id` - [`TypeId`] handle.
    ///
    /// # Returns
    /// Borrowed [`Ty`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `id` is out of bounds.
    pub fn get(&self, id: TypeId) -> OlangResult<&Ty> {
        let idx = usize::try_from(id.raw()).unwrap_or(usize::MAX);
        self.tys
            .get(idx)
            .ok_or_else(|| OlangError::InvalidDomainValue {
                type_name: "TypeId",
                rejected_value: id.raw().to_string(),
                constraint: "type arena index out of bounds",
            })
    }

    /// Retrieves the [`TypeVarState`] of `var`.
    ///
    /// # Arguments
    /// * `var` - [`TypeVarId`] handle.
    ///
    /// # Returns
    /// Copy of [`TypeVarState`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `var` is out of bounds.
    pub fn var_state(&self, var: TypeVarId) -> OlangResult<TypeVarState> {
        let idx = usize::try_from(var.raw()).unwrap_or(usize::MAX);
        self.vars
            .get(idx)
            .copied()
            .ok_or_else(|| OlangError::InvalidDomainValue {
                type_name: "TypeVarId",
                rejected_value: var.raw().to_string(),
                constraint: "type variable index out of bounds",
            })
    }

    /// Retrieves the `(level, weak)` pair of an unbound unification variable `var`.
    ///
    /// # Arguments
    /// * `var` - Canonical unbound [`TypeVarId`].
    ///
    /// # Returns
    /// Pair `(TypeLevel, WeakFlag)`.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `var` is out of bounds or already linked.
    pub fn unbound_info(&self, var: TypeVarId) -> OlangResult<(TypeLevel, WeakFlag)> {
        match self.var_state(var)? {
            TypeVarState::Unbound { level, weak } => Ok((level, weak)),
            TypeVarState::Link(_) => Err(OlangError::InvalidDomainValue {
                type_name: "TypeVarId",
                rejected_value: var.raw().to_string(),
                constraint: "expected canonical unbound type variable",
            }),
        }
    }

    /// Updates `var` to `new_state`, recording the prior state on the rollback trail.
    ///
    /// # Arguments
    /// * `var` - Target [`TypeVarId`].
    /// * `new_state` - Replacement [`TypeVarState`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `var` is out of bounds.
    pub fn set_var_state(&mut self, var: TypeVarId, new_state: TypeVarState) -> OlangResult<()> {
        let idx = usize::try_from(var.raw()).unwrap_or(usize::MAX);
        let slot = self
            .vars
            .get_mut(idx)
            .ok_or_else(|| OlangError::InvalidDomainValue {
                type_name: "TypeVarId",
                rejected_value: var.raw().to_string(),
                constraint: "type variable index out of bounds",
            })?;
        let prev = *slot;
        self.var_trail.push((var, prev));
        *slot = new_state;
        Ok(())
    }

    /// Retrieves the canonical [`PolyRowId`] and borrowed [`PolyRowState`] following any `link` chain.
    ///
    /// # Arguments
    /// * `id` - Starting [`PolyRowId`].
    ///
    /// # Returns
    /// Pair `(root_id, &PolyRowState)`.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if any row handle is out of bounds.
    pub fn repr_poly_row(&self, mut id: PolyRowId) -> OlangResult<(PolyRowId, &PolyRowState)> {
        loop {
            let idx = usize::try_from(id.raw()).unwrap_or(usize::MAX);
            let state = self
                .poly_rows
                .get(idx)
                .ok_or_else(|| OlangError::InvalidDomainValue {
                    type_name: "PolyRowId",
                    rejected_value: id.raw().to_string(),
                    constraint: "polymorphic row index out of bounds",
                })?;
            if let Some(next) = state.link {
                id = next;
            } else {
                return Ok((id, state));
            }
        }
    }

    /// Updates `id` to `new_state`, recording the prior [`PolyRowState`] on the rollback trail.
    ///
    /// # Arguments
    /// * `id` - Target [`PolyRowId`].
    /// * `new_state` - Replacement [`PolyRowState`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `id` is out of bounds.
    pub fn set_poly_row(&mut self, id: PolyRowId, new_state: PolyRowState) -> OlangResult<()> {
        let idx = usize::try_from(id.raw()).unwrap_or(usize::MAX);
        let slot = self
            .poly_rows
            .get_mut(idx)
            .ok_or_else(|| OlangError::InvalidDomainValue {
                type_name: "PolyRowId",
                rejected_value: id.raw().to_string(),
                constraint: "polymorphic row index out of bounds",
            })?;
        let prev = slot.clone();
        self.poly_trail.push((id, prev));
        *slot = new_state;
        Ok(())
    }

    /// Retrieves the canonical [`ObjRowId`] and borrowed [`ObjRowState`] following any `link` chain.
    ///
    /// # Arguments
    /// * `id` - Starting [`ObjRowId`].
    ///
    /// # Returns
    /// Pair `(root_id, &ObjRowState)`.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if any row handle is out of bounds.
    pub fn repr_obj_row(&self, mut id: ObjRowId) -> OlangResult<(ObjRowId, &ObjRowState)> {
        loop {
            let idx = usize::try_from(id.raw()).unwrap_or(usize::MAX);
            let state = self
                .obj_rows
                .get(idx)
                .ok_or_else(|| OlangError::InvalidDomainValue {
                    type_name: "ObjRowId",
                    rejected_value: id.raw().to_string(),
                    constraint: "object row index out of bounds",
                })?;
            if let Some(next) = state.link {
                id = next;
            } else {
                return Ok((id, state));
            }
        }
    }

    /// Updates `id` to `new_state`, recording the prior [`ObjRowState`] on the rollback trail.
    ///
    /// # Arguments
    /// * `id` - Target [`ObjRowId`].
    /// * `new_state` - Replacement [`ObjRowState`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `id` is out of bounds.
    pub fn set_obj_row(&mut self, id: ObjRowId, new_state: ObjRowState) -> OlangResult<()> {
        let idx = usize::try_from(id.raw()).unwrap_or(usize::MAX);
        let slot = self
            .obj_rows
            .get_mut(idx)
            .ok_or_else(|| OlangError::InvalidDomainValue {
                type_name: "ObjRowId",
                rejected_value: id.raw().to_string(),
                constraint: "object row index out of bounds",
            })?;
        let prev = slot.clone();
        self.obj_trail.push((id, prev));
        *slot = new_state;
        Ok(())
    }

    /// Retrieves a [`SemSig`] by [`SigId`].
    ///
    /// # Arguments
    /// * `id` - [`SigId`] handle.
    ///
    /// # Returns
    /// Borrowed [`SemSig`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `id` is out of bounds.
    pub fn get_sig(&self, id: SigId) -> OlangResult<&SemSig> {
        let idx = usize::try_from(id.raw()).unwrap_or(usize::MAX);
        self.sigs
            .get(idx)
            .ok_or_else(|| OlangError::InvalidDomainValue {
                type_name: "SigId",
                rejected_value: id.raw().to_string(),
                constraint: "signature index out of bounds",
            })
    }

    /// Registers or updates a [`TypeDeclInfo`] under its [`StampId`].
    ///
    /// # Arguments
    /// * `decl` - [`TypeDeclInfo`] metadata to store.
    pub fn register_type_decl(&mut self, decl: TypeDeclInfo) {
        self.type_decls.insert(decl.stamp, decl);
    }

    /// Looks up a registered [`TypeDeclInfo`] by [`StampId`].
    ///
    /// # Arguments
    /// * `stamp` - Target [`StampId`].
    ///
    /// # Returns
    /// Optional borrowed [`TypeDeclInfo`].
    #[must_use]
    pub fn get_type_decl(&self, stamp: StampId) -> Option<&TypeDeclInfo> {
        self.type_decls.get(&stamp)
    }

    /// Iterates over all registered `(StampId, TypeDeclInfo)` entries in deterministic order.
    ///
    /// # Returns
    /// Iterator of `(&StampId, &TypeDeclInfo)` pairs.
    pub fn type_decls_iter(&self) -> impl Iterator<Item = (&StampId, &TypeDeclInfo)> {
        self.type_decls.iter()
    }

    /// Iterates over all allocated [`SemSig`] entries in [`TypeArena`].
    ///
    /// # Returns
    /// Slice iterator over [`SemSig`].
    pub fn sigs_iter(&self) -> std::slice::Iter<'_, SemSig> {
        self.sigs.iter()
    }

    /// Returns `(stamp, display_name)` if `ty` is a [`Ty::Constr`], or `(fallback_stamp, fallback_name)` otherwise.
    ///
    /// # Arguments
    /// * `ty` - Inspected [`TypeId`].
    /// * `fallback_stamp` - Fallback [`StampId`] when `ty` is not [`Ty::Constr`].
    /// * `fallback_name` - Fallback display name when `ty` is not [`Ty::Constr`].
    ///
    /// # Returns
    /// Pair `(StampId, String)`.
    #[must_use]
    pub fn constr_stamp_and_name_or(
        &self,
        ty: TypeId,
        fallback_stamp: StampId,
        fallback_name: &str,
    ) -> (StampId, String) {
        match self.get(ty) {
            Ok(Ty::Constr {
                stamp,
                display_name,
                ..
            }) => (*stamp, display_name.clone()),
            _ => (fallback_stamp, fallback_name.to_owned()),
        }
    }

    /// Records a branch-local GADT type equation `skolem == rhs` on the undoable trail.
    ///
    /// # Arguments
    /// * `skolem` - Locally abstract [`SkolemId`].
    /// * `rhs` - Equated [`TypeId`].
    pub fn bind_skolem_equation(&mut self, skolem: SkolemId, rhs: TypeId) {
        let prev = self.skolem_eqs.insert(skolem, rhs);
        self.skolem_trail.push((skolem, prev));
    }

    /// Captures a rollback [`SnapshotId`] of all mutable unification and GADT equation trails.
    ///
    /// # Returns
    /// Current [`SnapshotId`] checkpoint.
    #[must_use]
    pub const fn snapshot(&self) -> SnapshotId {
        SnapshotId {
            vars: self.var_trail.len(),
            poly_rows: self.poly_trail.len(),
            obj_rows: self.obj_trail.len(),
            skolems: self.skolem_trail.len(),
        }
    }

    /// Restores all unification variables, rows, and GADT skolem equations back to `snap`.
    ///
    /// # Arguments
    /// * `snap` - Previously captured [`SnapshotId`].
    pub fn rollback(&mut self, snap: SnapshotId) {
        let var_start = snap.vars.min(self.var_trail.len());
        for (var, prev) in self.var_trail.drain(var_start..).rev() {
            let idx = usize::try_from(var.raw()).unwrap_or(usize::MAX);
            for slot in self.vars.iter_mut().skip(idx).take(1) {
                *slot = prev;
            }
        }
        let poly_start = snap.poly_rows.min(self.poly_trail.len());
        for (id, prev) in self.poly_trail.drain(poly_start..).rev() {
            let idx = usize::try_from(id.raw()).unwrap_or(usize::MAX);
            for slot in self.poly_rows.iter_mut().skip(idx).take(1) {
                *slot = prev.clone();
            }
        }
        let obj_start = snap.obj_rows.min(self.obj_trail.len());
        for (id, prev) in self.obj_trail.drain(obj_start..).rev() {
            let idx = usize::try_from(id.raw()).unwrap_or(usize::MAX);
            for slot in self.obj_rows.iter_mut().skip(idx).take(1) {
                *slot = prev.clone();
            }
        }
        self.rollback_skolems_only(snap);
    }

    /// Rolls back ONLY branch-local GADT skolem equations added after `snap` (preserving HM links).
    ///
    /// # Arguments
    /// * `snap` - [`SnapshotId`] captured at match-arm entry.
    pub fn rollback_skolems_only(&mut self, snap: SnapshotId) {
        let sk_start = snap.skolems.min(self.skolem_trail.len());
        for (sk, prev_opt) in self.skolem_trail.drain(sk_start..).rev() {
            if let Some(prev_ty) = prev_opt {
                self.skolem_eqs.insert(sk, prev_ty);
            } else {
                self.skolem_eqs.remove(&sk);
            }
        }
    }

    /// Dereferences [`TypeVarState::Link`], transparent type aliases, and active GADT skolem equations.
    ///
    /// # Arguments
    /// * `id` - Starting [`TypeId`].
    ///
    /// # Returns
    /// Representative [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `id` is out of bounds.
    pub fn repr(&self, mut id: TypeId) -> OlangResult<TypeId> {
        let mut fuel: u32 = 256;
        while fuel > 0 {
            fuel = fuel.saturating_sub(1);
            match self.get(id)? {
                Ty::Var(v) => {
                    if let TypeVarState::Link(next) = self.var_state(*v)? {
                        id = next;
                        continue;
                    }
                }
                Ty::Skolem(sk) => {
                    if let Some(&eq_ty) = self.skolem_eqs.get(&sk.id) {
                        id = eq_ty;
                        continue;
                    }
                }
                Ty::Constr { stamp, args, .. } => {
                    if args.is_empty()
                        && let Some(decl) = self.type_decls.get(stamp)
                        && decl.private_flag == PrivateFlag::Public
                        && decl.param_vars.is_empty()
                        && let SemTypeKind::Alias(manifest) = decl.kind
                    {
                        id = manifest;
                        continue;
                    }
                }
                Ty::Prim(_)
                | Ty::Tuple(_)
                | Ty::Arrow { .. }
                | Ty::ModArrow { .. }
                | Ty::Poly(_)
                | Ty::PolyVariant(_)
                | Ty::Object(_)
                | Ty::Package { .. } => {}
            }
            break;
        }
        Ok(id)
    }

    /// Peels unification links, GADT skolem equations, universal schemes, and manifest/type-alias
    /// abbreviations without mutating [`TypeArena`], terminating safely on cyclic aliases.
    ///
    /// # Arguments
    /// * `ty` - Starting [`TypeId`] to peel.
    ///
    /// # Returns
    /// Canonical concrete or abstract [`TypeId`] after following all non-cyclic links and aliases.
    #[must_use]
    pub fn peel_aliases_and_links(&self, ty: TypeId) -> TypeId {
        let mut cur = ty;
        let mut visited = BTreeSet::new();
        while visited.insert(cur) {
            let Ok(node) = self.get(cur) else {
                break;
            };
            match node {
                Ty::Var(v) => {
                    if let Ok(TypeVarState::Link(next)) = self.var_state(*v) {
                        cur = next;
                        continue;
                    }
                }
                Ty::Skolem(sk) => {
                    if let Some(&eq_ty) = self.skolem_eqs.get(&sk.id) {
                        cur = eq_ty;
                        continue;
                    }
                }
                Ty::Poly(scheme) => {
                    cur = scheme.body;
                    continue;
                }
                Ty::Constr { stamp, args, .. } => {
                    if let Some(next) = self.peel_constr_alias_step(*stamp, args) {
                        cur = next;
                        continue;
                    }
                }
                Ty::Prim(_)
                | Ty::Tuple(_)
                | Ty::Arrow { .. }
                | Ty::ModArrow { .. }
                | Ty::PolyVariant(_)
                | Ty::Object(_)
                | Ty::Package { .. } => {}
            }
            break;
        }
        cur
    }

    /// Resolves one type-constructor abbreviation step (`Alias` or manifest `Abstract`) without mutating [`TypeArena`].
    ///
    /// # Arguments
    /// * `stamp` - Applied type constructor [`StampId`].
    /// * `args` - Applied type arguments.
    ///
    /// # Returns
    /// `Some(next_ty)` when `stamp` expands to a non-allocating alias target, otherwise `None`.
    pub(super) fn peel_constr_alias_step(&self, stamp: StampId, args: &[TypeId]) -> Option<TypeId> {
        let decl = self.type_decls.get(&stamp)?;
        let target = match &decl.kind {
            SemTypeKind::Alias(t) => Some(*t),
            SemTypeKind::Abstract => decl.manifest,
            SemTypeKind::Variant(_)
            | SemTypeKind::Record(_)
            | SemTypeKind::Open
            | SemTypeKind::External(_) => None,
        }?;
        if args.is_empty() && decl.param_vars.is_empty() {
            return Some(target);
        }
        if args.len() == decl.param_vars.len()
            && let Ok(Ty::Var(pv)) = self.get(target)
        {
            let pos = decl.param_vars.iter().position(|v| v == pv)?;
            return args.get(pos).copied();
        }
        None
    }

    /// Peels unification links, schemes, and both nullary and parameterized type aliases to inspect
    /// the head [`Ty`] constructor or nominal [`TypeDeclInfo`] without mutating [`TypeArena`].
    ///
    /// # Arguments
    /// * `ty` - Starting [`TypeId`] whose head constructor is queried.
    ///
    /// # Returns
    /// [`TypeId`] whose head [`Ty`] represents the unfolded root constructor.
    #[must_use]
    pub fn peel_head_type(&self, ty: TypeId) -> TypeId {
        let mut cur = ty;
        let mut param_env: BTreeMap<TypeVarId, TypeId> = BTreeMap::new();
        let mut visited = BTreeSet::new();
        for _ in 0..64 {
            let Ok(node) = self.get(cur) else {
                break;
            };
            match node {
                Ty::Var(v) => {
                    if let Ok(TypeVarState::Link(next)) = self.var_state(*v) {
                        cur = next;
                        continue;
                    }
                    if let Some(&mapped) = param_env.get(v)
                        && mapped != cur
                    {
                        cur = mapped;
                        continue;
                    }
                }
                Ty::Skolem(sk) => {
                    if let Some(&eq_ty) = self.skolem_eqs.get(&sk.id)
                        && visited.insert(cur)
                    {
                        cur = eq_ty;
                        continue;
                    }
                }
                Ty::Poly(scheme) => {
                    if visited.insert(cur) {
                        cur = scheme.body;
                        continue;
                    }
                }
                Ty::Constr { stamp, args, .. } => {
                    if visited.insert(cur)
                        && let Some(decl) = self.type_decls.get(stamp)
                        && args.len() == decl.param_vars.len()
                        && let Some(target) = match &decl.kind {
                            SemTypeKind::Alias(t) => Some(*t),
                            SemTypeKind::Abstract => decl.manifest,
                            SemTypeKind::Variant(_)
                            | SemTypeKind::Record(_)
                            | SemTypeKind::Open
                            | SemTypeKind::External(_) => None,
                        }
                    {
                        let resolved_args: Vec<(TypeVarId, TypeId)> = decl
                            .param_vars
                            .iter()
                            .zip(args.iter())
                            .map(|(&pv, &arg_ty)| {
                                let mapped = match self.get(arg_ty) {
                                    Ok(Ty::Var(av)) => param_env.get(av).copied().unwrap_or(arg_ty),
                                    _ => arg_ty,
                                };
                                (pv, mapped)
                            })
                            .collect();
                        for (pv, mapped) in resolved_args {
                            param_env.insert(pv, mapped);
                        }
                        cur = target;
                        continue;
                    }
                }
                Ty::Prim(_)
                | Ty::Tuple(_)
                | Ty::Arrow { .. }
                | Ty::ModArrow { .. }
                | Ty::PolyVariant(_)
                | Ty::Object(_)
                | Ty::Package { .. } => {}
            }
            break;
        }
        cur
    }
}
