// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Semantic type representations, rollback-capable `TypeArena`, row states, and canonical formatters.
//!
//! Models OCaml 5.5.2 core types, level-indexed Hindley-Milner variables, GADT/locally-abstract
//! skolems, polymorphic variant rows, structural object rows, module signatures, and higher-rank
//! universal schemes inside a contiguous vector arena with `SnapshotId` undo trails.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::{OlangError, OlangResult};
use olang_syntax::ast::{
    ClosedFlag, InjectivityFlag, MutableFlag, ParamLabel, PolyVariantKind, PresenceFlag,
    PrivateFlag, Variance, VirtualFlag,
};
use olang_types::compiler::{
    ArrayStorageKind, ExternalTypeTag, LabelIdent, ScalarEqHint, SkolemId, StampId, SymbolId,
    TypeLevel, TypeVarId, UpperIdent,
};

/// Typed handle indexing a semantic [`Ty`] node inside [`TypeArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TypeId(u32);

impl TypeId {
    /// Wraps a 0-based `u32` slot index into a [`TypeId`].
    ///
    /// # Arguments
    /// * `raw` - 0-based index in `TypeArena::tys`.
    ///
    /// # Returns
    /// Typed [`TypeId`] handle.
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the underlying 0-based `u32` slot index.
    ///
    /// # Returns
    /// Raw `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Typed handle indexing a [`PolyRowState`] inside [`TypeArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PolyRowId(u32);

impl PolyRowId {
    /// Wraps a 0-based `u32` slot index into a [`PolyRowId`].
    ///
    /// # Arguments
    /// * `raw` - 0-based index in `TypeArena::poly_rows`.
    ///
    /// # Returns
    /// Typed [`PolyRowId`] handle.
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the underlying 0-based `u32` slot index.
    ///
    /// # Returns
    /// Raw `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Typed handle indexing an [`ObjRowState`] inside [`TypeArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ObjRowId(u32);

impl ObjRowId {
    /// Wraps a 0-based `u32` slot index into an [`ObjRowId`].
    ///
    /// # Arguments
    /// * `raw` - 0-based index in `TypeArena::obj_rows`.
    ///
    /// # Returns
    /// Typed [`ObjRowId`] handle.
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the underlying 0-based `u32` slot index.
    ///
    /// # Returns
    /// Raw `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Typed handle indexing a [`SemSig`] module signature inside [`TypeArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SigId(u32);

impl SigId {
    /// Wraps a 0-based `u32` slot index into a [`SigId`].
    ///
    /// # Arguments
    /// * `raw` - 0-based index in `TypeArena::sigs`.
    ///
    /// # Returns
    /// Typed [`SigId`] handle.
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the underlying 0-based `u32` slot index.
    ///
    /// # Returns
    /// Raw `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Undo checkpoint capturing trail lengths inside [`TypeArena`] for speculative unification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotId {
    /// Saved length of the unification-variable mutation trail.
    vars: usize,
    /// Saved length of the polymorphic-variant row mutation trail.
    poly_rows: usize,
    /// Saved length of the object row mutation trail.
    obj_rows: usize,
    /// Saved length of the GADT branch skolem equation trail.
    skolems: usize,
}

/// Monomorphic weakness marker assigned by the relaxed value restriction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeakFlag {
    /// Variable may be universally generalized when its binding level exits cleanly.
    Generalizable,
    /// Invariant variable escaped an expansive expression (`'_weak`) and cannot generalize.
    WeakMonomorphic,
}

/// Syntactic expansiveness classification for Garrigue's relaxed value restriction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Expansiveness {
    /// Non-expansive value form (lambda, constant, variable, immutable constructor/tuple/record).
    NonExpansive,
    /// Potentially effectful or mutable-allocating expression (`f x`, `ref e`, `[| e |]`).
    Expansive,
}

/// Variance polarity accumulated while traversing a [`Ty`] for relaxed value restriction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Polarity {
    /// Strictly positive (covariant) position.
    Covariant,
    /// Strictly negative (contravariant) position.
    Contravariant,
    /// Both positive and negative, or inside an invariant mutable constructor (`ref`, `array`).
    Invariant,
}

impl Polarity {
    /// Flips `Covariant` <-> `Contravariant` when entering arrow domains, preserving `Invariant`.
    ///
    /// # Returns
    /// Flipped [`Polarity`].
    #[must_use]
    pub const fn flip(self) -> Self {
        match self {
            Self::Covariant => Self::Contravariant,
            Self::Contravariant => Self::Covariant,
            Self::Invariant => Self::Invariant,
        }
    }

    /// Combines two occurrence polarities of the same type variable.
    ///
    /// # Arguments
    /// * `other` - Second observed [`Polarity`].
    ///
    /// # Returns
    /// `self` when equal, otherwise [`Polarity::Invariant`].
    #[must_use]
    pub const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Covariant, Self::Covariant) => Self::Covariant,
            (Self::Contravariant, Self::Contravariant) => Self::Contravariant,
            (Self::Invariant, _)
            | (_, Self::Invariant)
            | (Self::Covariant, Self::Contravariant)
            | (Self::Contravariant, Self::Covariant) => Self::Invariant,
        }
    }
}

/// Runtime `[@@immediate]` / `[@@immediate64]` tagging proof attached to a type declaration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ImmediateFlag {
    /// No immediacy guarantee (`[@@immediate]` absent).
    #[default]
    Standard,
    /// Guaranteed tagged immediate on all word widths (`[@@immediate]`).
    Immediate,
    /// Guaranteed tagged immediate on 64-bit targets (`[@@immediate64]`).
    Immediate64,
}

/// C FFI allocation behavior on an `external` primitive declaration (`[@@noalloc]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExternalAllocMode {
    /// Standard C FFI call that may allocate on the OCaml heap or raise exceptions.
    #[default]
    MayAllocate,
    /// Non-allocating, non-raising fast C call (`[@@noalloc]`).
    Noalloc,
}

/// Exported `external` primitive metadata preserved across `.cmi`/`.ocmi` v2 interfaces.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalDeclMeta {
    /// Declared C/bytecode primitive symbol names (`["caml_sin_float", "sin"]`).
    pub prim_names: Vec<String>,
    /// Whether `[@@noalloc]` was specified.
    pub alloc_mode: ExternalAllocMode,
    /// Whether the return type carries `[@unboxed]` or `[@@unboxed]`.
    pub unboxed_return: UnboxedFlag,
    /// Per-parameter `[@unboxed]` / `[@untagged]` erasure flags.
    pub unboxed_args: Vec<UnboxedFlag>,
}
/// Runtime wrapper erasure flag (`[@@unboxed]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnboxedFlag {
    /// Standard heap-allocated or tagged representation.
    Boxed,
    /// Single-field `[@@unboxed]` zero-cost erased representation.
    Unboxed,
}

/// OCaml 5.4 `[@atomic]` record field modifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomicFieldFlag {
    /// Standard non-atomic record field.
    Standard,
    /// Sequentially consistent `mutable f : ty [@atomic]` field supporting `[%atomic.loc r.f]`.
    Atomic,
}

/// Whether a variant constructor carries refined GADT result type indices (`C : ... -> ret`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GadtFlag {
    /// Standard Hindley-Milner algebraic data type constructor.
    StandardAdt,
    /// Generalized algebraic constructor with explicit return index equations.
    GeneralizedGadt,
}

/// Built-in OCaml 5.5.2 scalar and special primitive types.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrimTy {
    /// `unit` (`()`).
    Unit,
    /// `bool` (`false` / `true`).
    Bool,
    /// `char` (8-bit byte character).
    Char,
    /// `int` (63-bit signed immediate integer).
    Int,
    /// `int32` (boxed 32-bit integer).
    Int32,
    /// `int64` (boxed 64-bit integer).
    Int64,
    /// `nativeint` (boxed word-sized integer).
    Nativeint,
    /// `float` (IEEE-754 binary64 floating-point number).
    Float,
    /// `string` (immutable byte sequence).
    String,
    /// `bytes` (mutable byte sequence).
    Bytes,
    /// `exn` (open extensible exception type).
    Exn,
}

impl PrimTy {
    /// Canonical OCaml type name for diagnostics and `.ocmi` signatures.
    ///
    /// # Returns
    /// Static OCaml primitive type identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unit => "unit",
            Self::Bool => "bool",
            Self::Char => "char",
            Self::Int => "int",
            Self::Int32 => "int32",
            Self::Int64 => "int64",
            Self::Nativeint => "nativeint",
            Self::Float => "float",
            Self::String => "string",
            Self::Bytes => "bytes",
            Self::Exn => "exn",
        }
    }

    /// Reserved built-in [`StampId`] associated with this [`PrimTy`] for GADT inequality proofs.
    ///
    /// # Returns
    /// Unique built-in [`StampId`] in `1..=11`.
    #[must_use]
    pub const fn builtin_stamp(self) -> StampId {
        match self {
            Self::Unit => StampId::new(1),
            Self::Bool => StampId::new(2),
            Self::Char => StampId::new(3),
            Self::Int => StampId::new(4),
            Self::Int32 => StampId::new(5),
            Self::Int64 => StampId::new(6),
            Self::Nativeint => StampId::new(7),
            Self::Float => StampId::new(8),
            Self::String => StampId::new(9),
            Self::Bytes => StampId::new(10),
            Self::Exn => StampId::new(11),
        }
    }
}

/// Origin category of a rigid skolem type constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkolemOrigin {
    /// Introduced by `(type a)` or `: type a.`; may acquire local GADT branch equations.
    LocallyAbstract,
    /// Introduced per-branch for existential GADT constructor witnesses; must never escape branch.
    Existential,
    /// Introduced while checking universal polytype subsumption (`'a. ty`).
    PolyCheck,
}

/// Metadata describing a rigid skolem type constant [`Ty::Skolem`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkolemInfo {
    /// Unique [`SkolemId`].
    pub id: SkolemId,
    /// Source-level name (`"a"`, `"$ex0"`, etc.).
    pub name: String,
    /// Lexical/branch scope depth at which this skolem was minted (`0` = global).
    pub scope_depth: u32,
    /// Category governing GADT equations and escape checks.
    pub origin: SkolemOrigin,
}

/// Union-find slot state for a Hindley-Milner [`TypeVarId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypeVarState {
    /// Uninstantiated unification variable with its Rémy binding [`TypeLevel`] and [`WeakFlag`].
    Unbound {
        /// Generalization binding depth.
        level: TypeLevel,
        /// Whether expansive value restriction demoted this variable.
        weak: WeakFlag,
    },
    /// Instantiated link pointing to another [`TypeId`].
    Link(TypeId),
}

/// Payload specification of a single tag inside a [`PolyRowState`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PolyTagSpec {
    /// Nullary constructor `` `Tag ``.
    Nullary,
    /// Single payload constructor `` `Tag of ty ``.
    Single(TypeId),
    /// Conjunctive overloaded closed-variant payload `` `Tag of [&] t1 & t2 ``.
    Conjunctive {
        /// Whether a nullary empty alternative is also permitted (`of & t1`).
        empty_present: PresenceFlag,
        /// Non-empty list of overloaded payload types.
        payloads: Vec<TypeId>,
    },
}

/// Mutable row state backing a [`Ty::PolyVariant`] node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PolyRowState {
    /// `Exact` (`[...]`), `Open` (`[>...`), or `Closed` (`[<...`).
    pub kind: PolyVariantKind,
    /// Present/allowed tag map keyed by backtick tag name without leading `` ` ``.
    pub tags: BTreeMap<String, PolyTagSpec>,
    /// Required lower-bound tags in `` [< ... > `A ] `` rows.
    pub gt_tags: BTreeSet<String>,
    /// Optional explicit open/closed row-tail unification variable (`row_more`).
    pub row_tail: Option<TypeId>,
    /// Optional row-extension link when an open/closed row is unified with another row.
    pub link: Option<PolyRowId>,
    /// Binding level for row variable generalization.
    pub level: TypeLevel,
}

/// Single method entry inside an [`ObjRowState`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjMethodEntry {
    /// Method type (or [`Ty::Poly`] for polymorphic methods).
    pub ty: TypeId,
    /// `Public` (visible on `obj#m`) vs `Private` (visible only via `self#m`).
    pub visibility: PrivateFlag,
}

/// Mutable row state backing a [`Ty::Object`] node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjRowState {
    /// Method map keyed by method name.
    pub methods: BTreeMap<String, ObjMethodEntry>,
    /// `Closed` (`< ... >`) vs `Open` (`< ...; .. >`).
    pub open_flag: ClosedFlag,
    /// Optional explicit open row-tail unification variable (`row_more` for `'a #cls` / `< .. > as 'a`).
    pub row_tail: Option<TypeId>,
    /// Optional row-unification link to another [`ObjRowId`].
    pub link: Option<ObjRowId>,
    /// Binding level for row generalization.
    pub level: TypeLevel,
}

/// Universally quantified type scheme (`forall vars. body`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypeScheme {
    /// Universally quantified [`TypeVarId`]s (substituted fresh on instantiation).
    pub vars: Vec<TypeVarId>,
    /// Quantified body [`TypeId`].
    pub body: TypeId,
}

impl TypeScheme {
    /// Constructs a monomorphic [`TypeScheme`] with zero quantified variables.
    ///
    /// # Arguments
    /// * `body` - Monomorphic [`TypeId`].
    ///
    /// # Returns
    /// Monomorphic [`TypeScheme`].
    #[must_use]
    pub const fn mono(body: TypeId) -> Self {
        Self {
            vars: Vec::new(),
            body,
        }
    }
}

/// Core semantic OCaml 5.5.2 type node stored in [`TypeArena`].
#[derive(Clone, Debug)]
pub enum Ty {
    /// Unification variable (`'a` or `'_weak`).
    Var(TypeVarId),
    /// Built-in scalar or `exn` primitive type.
    Prim(PrimTy),
    /// OCaml 5.4+ unlabeled or labeled product type (`t1 * t2`, `x:t1 * y:t2`).
    Tuple(Vec<(Option<LabelIdent>, TypeId)>),
    /// Value function arrow (`[lbl:]domain -> codomain`).
    Arrow {
        /// Positional, `~lbl`, or `?opt` label.
        label: ParamLabel,
        /// Parameter type (may be [`Ty::Poly`] for OCaml 5.5 polymorphic parameters).
        domain: TypeId,
        /// Result type.
        codomain: TypeId,
    },
    /// OCaml 5.5 module-dependent function arrow `(module M : S) -> codomain`.
    ModArrow {
        /// Formal module parameter identifier (`Some(M)` or `None` for `_`).
        param_name: Option<UpperIdent>,
        /// Module stamp substituted with concrete argument stamps at call sites.
        param_stamp: StampId,
        /// Required parameter signature [`SigId`].
        sig_id: SigId,
        /// Dependent codomain [`TypeId`].
        codomain: TypeId,
    },
    /// Nominal parameterized type constructor (`'a list`, `A.t`, `'a iarray`, 5.5 `external`).
    Constr {
        /// Unique generative/applicative [`StampId`] of the type constructor.
        stamp: StampId,
        /// Source-level qualified display name (`"option"`, `"A.t"`, `"Effect.t"`).
        display_name: String,
        /// Type arguments.
        args: Vec<TypeId>,
    },
    /// Rigid skolem constant (locally abstract `(type a)`, GADT existential, or poly check).
    Skolem(SkolemInfo),
    /// First-class universal polytype (`'a. 'a -> 'a`) for record fields, methods, and 5.5 params.
    Poly(TypeScheme),
    /// Polymorphic variant row type (`[ ... ]`, `[> ... ]`, `[< ... ]`).
    PolyVariant(PolyRowId),
    /// Structural object row type (`< m : t; .. >`).
    Object(ObjRowId),
    /// First-class module package type `(module S with type t = ty)`.
    Package {
        /// Display name of the package module type (`"S"`).
        sig_name: String,
        /// Underlying [`SigId`].
        sig_id: SigId,
        /// Sorted `(type_name, concrete_ty)` package sharing constraints.
        constraints: Vec<(String, TypeId)>,
    },
}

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

/// Cached `.ocmi` digest, path, and embedded dependency assumptions registered during `-I` directory scanning.
type AvailableCmiMeta = ([u8; 32], std::path::PathBuf, Vec<(String, [u8; 32])>);

/// Central rollback-capable type, row, stamp, skolem, and signature arena for `olang-sema`.
#[derive(Clone, Debug)]
pub struct TypeArena {
    /// Allocated [`Ty`] nodes indexed by [`TypeId`].
    tys: Vec<Ty>,
    /// Union-find state per [`TypeVarId`].
    vars: Vec<TypeVarState>,
    /// Polymorphic variant row pool indexed by [`PolyRowId`].
    poly_rows: Vec<PolyRowState>,
    /// Structural object row pool indexed by [`ObjRowId`].
    obj_rows: Vec<ObjRowState>,
    /// Module signature pool indexed by [`SigId`].
    sigs: Vec<SemSig>,
    /// Registered nominal/alias [`TypeDeclInfo`] table keyed by [`StampId`].
    type_decls: BTreeMap<StampId, TypeDeclInfo>,
    /// Active branch-local GADT type equations on locally abstract skolems (`SkolemId -> TypeId`).
    skolem_eqs: BTreeMap<SkolemId, TypeId>,
    /// Monotonic generative [`StampId`] counter (starting above built-in stamps `>= 100`).
    next_stamp: u32,
    /// Monotonic [`SkolemId`] counter.
    next_skolem: u32,
    /// Applicative functor type-sharing cache `(functor_stamp, arg_stamp, rel_type_name) -> StampId`.
    applicative_stamps: BTreeMap<(StampId, StampId, String), StampId>,
    /// Undo log for `vars` mutations `(TypeVarId, previous_state)`.
    var_trail: Vec<(TypeVarId, TypeVarState)>,
    /// Undo log for `poly_rows` mutations `(PolyRowId, previous_state)`.
    poly_trail: Vec<(PolyRowId, PolyRowState)>,
    /// Undo log for `obj_rows` mutations `(ObjRowId, previous_state)`.
    obj_trail: Vec<(ObjRowId, ObjRowState)>,
    /// Undo log for `skolem_eqs` insertions `(SkolemId, previous_entry)`.
    skolem_trail: Vec<(SkolemId, Option<TypeId>)>,
    /// Creation [`TypeLevel`] recorded for each minted [`SkolemId`].
    skolem_levels: BTreeMap<SkolemId, TypeLevel>,
    /// Creation [`TypeLevel`] recorded for OCaml 5.5 local `let type` [`StampId`]s.
    local_stamp_levels: BTreeMap<StampId, TypeLevel>,
    /// `(owner_stamp, ctor_name)` set of `private` extensible variant constructors (`+= private ...`).
    private_ext_ctors: BTreeSet<(StampId, String)>,
    /// Synthetic parameterized `with type 'a t := ...` alias stamps expanded eagerly during stamp rewriting.
    destructive_alias_stamps: BTreeSet<StampId>,
    /// Imported `.ocmi` interface SHA-256 assumption digests keyed by canonical module name.
    cmi_assumptions: BTreeMap<String, [u8; 32]>,
    /// Catalog of available `-I` `.ocmi` interfaces `(self_digest, path, embedded_assumptions)` activated on reference.
    available_cmis: BTreeMap<String, AvailableCmiMeta>,
    /// `[@@immediate]` / `[@@immediate64]` representation flags keyed by type [`StampId`].
    immediate_flags: BTreeMap<StampId, ImmediateFlag>,
    /// Inferred/checked `[+'a, -'b]` class and class-type parameter variances keyed by class [`StampId`].
    class_variances: BTreeMap<StampId, Vec<Variance>>,
    /// Formal parameter `constraint 'a = rhs` (or `as 'a` row-binding) templates `(param_idx, bound_ty)` per type [`StampId`].
    type_param_constraints: BTreeMap<StampId, Vec<(usize, TypeId)>>,
}

/// Built-in [`StampId`] constants for core parameterized OCaml 5.5.2 types.
pub mod builtin_stamps {
    use olang_types::compiler::StampId;

    /// `'a option` stamp.
    pub const OPTION: StampId = StampId::new(20);
    /// `('a, 'e) result` stamp.
    pub const RESULT: StampId = StampId::new(21);
    /// `'a list` stamp.
    pub const LIST: StampId = StampId::new(22);
    /// `'a array` mutable array stamp.
    pub const ARRAY: StampId = StampId::new(23);
    /// `+'a iarray` OCaml 5.4 covariant immutable array stamp.
    pub const IARRAY: StampId = StampId::new(24);
    /// `'a ref` mutable reference record stamp.
    pub const REF: StampId = StampId::new(25);
    /// `+'a Lazy.t` deferred value stamp.
    pub const LAZY_T: StampId = StampId::new(26);
    /// `'a Effect.t` extensible GADT stamp.
    pub const EFFECT_T: StampId = StampId::new(27);
    /// `('a, 'b) Effect.Deep.continuation` one-shot deep continuation stamp.
    pub const DEEP_CONT: StampId = StampId::new(28);
    /// `('a, 'b) Effect.Deep.effect_handler` record stamp.
    pub const DEEP_HANDLER: StampId = StampId::new(29);
    /// `'a Effect.Shallow.effect_handler` record stamp.
    pub const SHALLOW_HANDLER: StampId = StampId::new(30);
    /// `('a, 'b) Effect.Shallow.continuation` one-shot shallow continuation stamp.
    pub const SHALLOW_CONT: StampId = StampId::new(31);
    /// `'a Atomic.t` mutable atomic cell stamp.
    pub const ATOMIC_T: StampId = StampId::new(32);
    /// `'a Atomic.Loc.t` OCaml 5.4 interior atomic field location stamp.
    pub const ATOMIC_LOC: StampId = StampId::new(33);
    /// `'a Domain.t` multicore domain handle stamp.
    pub const DOMAIN_T: StampId = StampId::new(34);
    /// `'a Domain.DLS.key` domain-local storage key stamp.
    pub const DLS_KEY: StampId = StampId::new(35);
    /// `'a Seq.t` lazy sequence stamp.
    pub const SEQ_T: StampId = StampId::new(36);
    /// `('a, 'b) Either.t` disjoint sum stamp.
    pub const EITHER_T: StampId = StampId::new(37);
    /// `'a Dynarray.t` OCaml 5.3 dynamic array stamp.
    pub const DYNARRAY_T: StampId = StampId::new(38);
    /// Flat unboxed `floatarray` (`Float.Array.t`) stamp.
    pub const FLOATARRAY: StampId = StampId::new(39);
    /// `('a, 'b) Bigarray.kind` GADT witness stamp.
    pub const BA_KIND: StampId = StampId::new(40);
    /// `'a Bigarray.layout` GADT witness stamp.
    pub const BA_LAYOUT: StampId = StampId::new(41);
    /// `Bigarray.c_layout` 0-based layout stamp.
    pub const BA_C_LAYOUT: StampId = StampId::new(42);
    /// `Bigarray.fortran_layout` 1-based layout stamp.
    pub const BA_FORTRAN_LAYOUT: StampId = StampId::new(43);
    /// `('a, 'b, 'c) Bigarray.Genarray.t` multi-dimensional array stamp.
    pub const BA_GENARRAY: StampId = StampId::new(44);
    /// `('a, 'b, 'c) Bigarray.Array0.t` 0D cell stamp.
    pub const BA_ARRAY0: StampId = StampId::new(45);
    /// `('a, 'b, 'c) Bigarray.Array1.t` 1D vector stamp.
    pub const BA_ARRAY1: StampId = StampId::new(46);
    /// `('a, 'b, 'c) Bigarray.Array2.t` 2D matrix stamp.
    pub const BA_ARRAY2: StampId = StampId::new(47);
    /// `('a, 'b, 'c) Bigarray.Array3.t` 3D tensor stamp.
    pub const BA_ARRAY3: StampId = StampId::new(48);
}

impl Default for TypeArena {
    fn default() -> Self {
        Self::new()
    }
}

impl TypeArena {
    /// Creates a fresh [`TypeArena`] with empty pools and user stamp counter starting at `100`.
    ///
    /// # Returns
    /// Initialized [`TypeArena`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            tys: Vec::new(),
            vars: Vec::new(),
            poly_rows: Vec::new(),
            obj_rows: Vec::new(),
            sigs: Vec::new(),
            type_decls: BTreeMap::new(),
            skolem_eqs: BTreeMap::new(),
            next_stamp: 100,
            next_skolem: 0,
            applicative_stamps: BTreeMap::new(),
            var_trail: Vec::new(),
            poly_trail: Vec::new(),
            obj_trail: Vec::new(),
            skolem_trail: Vec::new(),
            skolem_levels: BTreeMap::new(),
            local_stamp_levels: BTreeMap::new(),
            private_ext_ctors: BTreeSet::new(),
            destructive_alias_stamps: BTreeSet::new(),
            cmi_assumptions: BTreeMap::new(),
            available_cmis: BTreeMap::new(),
            immediate_flags: BTreeMap::new(),
            class_variances: BTreeMap::new(),
            type_param_constraints: BTreeMap::new(),
        }
    }

    /// Allocates a [`Ty`] node and returns its [`TypeId`].
    ///
    /// # Arguments
    /// * `ty` - Semantic [`Ty`] node to intern in the arena.
    ///
    /// # Returns
    /// Newly minted [`TypeId`].
    pub fn alloc(&mut self, ty: Ty) -> TypeId {
        let idx = u32::try_from(self.tys.len()).unwrap_or(u32::MAX);
        self.tys.push(ty);
        TypeId::new(idx)
    }

    /// Allocates a fresh unbound unification variable at `level` and returns `(TypeVarId, TypeId)`.
    ///
    /// # Arguments
    /// * `level` - Rémy binding [`TypeLevel`].
    ///
    /// # Returns
    /// Pair `(var_id, ty_id)` where `ty_id` wraps `Ty::Var(var_id)`.
    pub fn fresh_var(&mut self, level: TypeLevel) -> (TypeVarId, TypeId) {
        let idx = u32::try_from(self.vars.len()).unwrap_or(u32::MAX);
        let var_id = TypeVarId::new(idx);
        self.vars.push(TypeVarState::Unbound {
            level,
            weak: WeakFlag::Generalizable,
        });
        let ty_id = self.alloc(Ty::Var(var_id));
        (var_id, ty_id)
    }

    /// Mints a fresh generative [`StampId`].
    ///
    /// # Returns
    /// Unique [`StampId`].
    pub const fn fresh_stamp(&mut self) -> StampId {
        let id = StampId::new(self.next_stamp);
        self.next_stamp = self.next_stamp.saturating_add(1);
        id
    }

    /// Returns a deterministic applicative functor [`StampId`] for `(functor_stamp, arg_stamp, rel_name)`.
    ///
    /// Applying an applicative functor `F` twice to the same canonical module stamp `A` yields the
    /// exact same [`StampId`] (`F(A).t == F(A).t`).
    ///
    /// # Arguments
    /// * `functor_stamp` - Identity [`StampId`] of the applicative functor.
    /// * `arg_stamp` - Identity [`StampId`] of the module argument path.
    /// * `rel_name` - Relative type or submodule name inside the functor result.
    ///
    /// # Returns
    /// Memoized or newly minted [`StampId`].
    pub fn applicative_stamp(
        &mut self,
        functor_stamp: StampId,
        arg_stamp: StampId,
        rel_name: &str,
    ) -> StampId {
        let key = (functor_stamp, arg_stamp, rel_name.to_owned());
        if let Some(&existing) = self.applicative_stamps.get(&key) {
            return existing;
        }
        let fresh = self.fresh_stamp();
        self.applicative_stamps.insert(key, fresh);
        fresh
    }

    /// Mints a fresh rigid skolem [`Ty::Skolem`] at [`TypeLevel::ROOT`] and returns `(SkolemInfo, TypeId)`.
    ///
    /// # Arguments
    /// * `name` - Source-level skolem identifier.
    /// * `scope_depth` - Lexical/branch depth for non-escape checking.
    /// * `origin` - [`SkolemOrigin`] category.
    ///
    /// # Returns
    /// Pair `(SkolemInfo, TypeId)`.
    pub fn fresh_skolem(
        &mut self,
        name: impl Into<String>,
        scope_depth: u32,
        origin: SkolemOrigin,
    ) -> (SkolemInfo, TypeId) {
        self.fresh_skolem_at_level(name, scope_depth, TypeLevel::ROOT, origin)
    }

    /// Mints a fresh rigid skolem [`Ty::Skolem`] at `level` and returns `(SkolemInfo, TypeId)`.
    ///
    /// # Arguments
    /// * `name` - Source-level skolem identifier.
    /// * `scope_depth` - Lexical/branch depth for non-escape checking.
    /// * `level` - Creation [`TypeLevel`] preventing outer unification variables from capturing this skolem.
    /// * `origin` - [`SkolemOrigin`] category.
    ///
    /// # Returns
    /// Pair `(SkolemInfo, TypeId)`.
    pub fn fresh_skolem_at_level(
        &mut self,
        name: impl Into<String>,
        scope_depth: u32,
        level: TypeLevel,
        origin: SkolemOrigin,
    ) -> (SkolemInfo, TypeId) {
        let id = SkolemId::new(self.next_skolem);
        self.next_skolem = self.next_skolem.saturating_add(1);
        self.skolem_levels.insert(id, level);
        let info = SkolemInfo {
            id,
            name: name.into(),
            scope_depth,
            origin,
        };
        let ty = self.alloc(Ty::Skolem(info.clone()));
        (info, ty)
    }

    /// Queries the creation [`TypeLevel`] of a minted [`SkolemId`].
    ///
    /// # Arguments
    /// * `id` - Target [`SkolemId`].
    ///
    /// # Returns
    /// Recorded [`TypeLevel`] (defaulting to [`TypeLevel::ROOT`]).
    #[must_use]
    pub fn skolem_level(&self, id: SkolemId) -> TypeLevel {
        self.skolem_levels
            .get(&id)
            .copied()
            .unwrap_or(TypeLevel::ROOT)
    }

    /// Records the creation [`TypeLevel`] of an OCaml 5.5 local `let type` [`StampId`].
    ///
    /// # Arguments
    /// * `stamp` - Generative local [`StampId`].
    /// * `level` - Active creation [`TypeLevel`].
    pub fn set_local_stamp_level(&mut self, stamp: StampId, level: TypeLevel) {
        self.local_stamp_levels.insert(stamp, level);
    }

    /// Queries the creation [`TypeLevel`] of a local `let type` [`StampId`], if local.
    ///
    /// # Arguments
    /// * `stamp` - Candidate [`StampId`].
    ///
    /// # Returns
    /// `Some(level)` if `stamp` was introduced by an inner `let type`, else `None`.
    #[must_use]
    pub fn local_stamp_level(&self, stamp: StampId) -> Option<TypeLevel> {
        self.local_stamp_levels.get(&stamp).copied()
    }

    /// Marks an extensible variant constructor `(owner_stamp, ctor_name)` as `private` (`+= private ...`).
    ///
    /// # Arguments
    /// * `owner_stamp` - Extensible variant [`StampId`].
    /// * `ctor_name` - Constructor uppercase identifier.
    pub fn mark_private_ext_ctor(&mut self, owner_stamp: StampId, ctor_name: impl Into<String>) {
        self.private_ext_ctors
            .insert((owner_stamp, ctor_name.into()));
    }

    /// Checks whether an extensible variant constructor `(owner_stamp, ctor_name)` is `private`.
    ///
    /// # Arguments
    /// * `owner_stamp` - Extensible variant [`StampId`].
    /// * `ctor_name` - Constructor uppercase identifier.
    ///
    /// # Returns
    /// `true` if `ctor_name` was declared via `+= private ...` and sealed against construction.
    #[must_use]
    pub fn is_private_ext_ctor(&self, owner_stamp: StampId, ctor_name: &str) -> bool {
        self.private_ext_ctors
            .contains(&(owner_stamp, ctor_name.to_owned()))
    }

    /// Marks `stamp` as a destructive `with type :=` synthetic alias that should inline when rewriting types.
    ///
    /// # Arguments
    /// * `stamp` - Synthetic [`StampId`] created for `with type :=`.
    pub fn mark_destructive_alias(&mut self, stamp: StampId) {
        self.destructive_alias_stamps.insert(stamp);
    }

    /// Checks whether `stamp` is a destructive `with type :=` synthetic alias.
    ///
    /// # Arguments
    /// * `stamp` - Candidate [`StampId`].
    ///
    /// # Returns
    /// `true` if `stamp` was created by `with type :=`.
    #[must_use]
    pub fn is_destructive_alias(&self, stamp: StampId) -> bool {
        self.destructive_alias_stamps.contains(&stamp)
    }

    /// Records the `[@@immediate]` / `[@@immediate64]` [`ImmediateFlag`] for type `stamp`.
    ///
    /// # Arguments
    /// * `stamp` - Target type [`StampId`].
    /// * `flag` - [`ImmediateFlag`] to associate with `stamp`.
    pub fn set_type_immediate(&mut self, stamp: StampId, flag: ImmediateFlag) {
        if flag == ImmediateFlag::Standard {
            self.immediate_flags.remove(&stamp);
        } else {
            self.immediate_flags.insert(stamp, flag);
        }
    }

    /// Returns the `[@@immediate]` / `[@@immediate64]` [`ImmediateFlag`] recorded for `stamp`.
    ///
    /// # Arguments
    /// * `stamp` - Candidate type [`StampId`].
    ///
    /// # Returns
    /// Recorded [`ImmediateFlag`] (defaults to [`ImmediateFlag::Standard`]).
    #[must_use]
    pub fn type_immediate(&self, stamp: StampId) -> ImmediateFlag {
        self.immediate_flags
            .get(&stamp)
            .copied()
            .unwrap_or(ImmediateFlag::Standard)
    }

    /// Records inferred/checked `[+'a, -'b]` parameter [`Variance`]s for class or class-type `stamp`.
    ///
    /// # Arguments
    /// * `stamp` - Class or class-type [`StampId`].
    /// * `variances` - Ordered parameter [`Variance`] vector.
    pub fn set_class_variances(&mut self, stamp: StampId, variances: Vec<Variance>) {
        self.class_variances.insert(stamp, variances);
    }

    /// Returns the parameter [`Variance`] slice recorded for class or class-type `stamp`.
    ///
    /// # Arguments
    /// * `stamp` - Class or class-type [`StampId`].
    ///
    /// # Returns
    /// Optional slice of parameter [`Variance`]s.
    #[must_use]
    pub fn class_variances(&self, stamp: StampId) -> Option<&[Variance]> {
        self.class_variances.get(&stamp).map(Vec::as_slice)
    }

    /// Records `constraint 'a = rhs` (or `< .. > as 'a` parameter row-binding) pairs `(param_index, bound_ty)` for `stamp`.
    ///
    /// # Arguments
    /// * `stamp` - Type declaration [`StampId`].
    /// * `constraints` - Vector of `(0_based_param_idx, constraint_ty)` pairs.
    pub fn set_type_param_constraints(
        &mut self,
        stamp: StampId,
        constraints: Vec<(usize, TypeId)>,
    ) {
        if constraints.is_empty() {
            self.type_param_constraints.remove(&stamp);
        } else {
            self.type_param_constraints.insert(stamp, constraints);
        }
    }

    /// Queries any `(0_based_param_idx, constraint_ty)` parameter constraints recorded on `stamp`.
    ///
    /// # Arguments
    /// * `stamp` - Type declaration [`StampId`].
    ///
    /// # Returns
    /// Slice of `(param_idx, constraint_ty)` entries.
    #[must_use]
    pub fn type_param_constraints(&self, stamp: StampId) -> &[(usize, TypeId)] {
        self.type_param_constraints
            .get(&stamp)
            .map_or(&[], Vec::as_slice)
    }

    /// Exposes a read-only reference to all registered [`TypeDeclInfo`] entries for `.ocmi` v2 serialization.
    ///
    /// # Returns
    /// Reference to the `StampId -> TypeDeclInfo` map.
    #[must_use]
    pub const fn type_decls_map(&self) -> &BTreeMap<StampId, TypeDeclInfo> {
        &self.type_decls
    }

    /// Exposes a read-only reference to private extensible constructor markers `(owner_stamp, ctor_name)`.
    ///
    /// # Returns
    /// Reference to the private extensible constructor set.
    #[must_use]
    pub const fn private_ext_ctors_set(&self) -> &BTreeSet<(StampId, String)> {
        &self.private_ext_ctors
    }

    /// Allocates a [`TypeVarId`] initialized with `state` and returns `(TypeVarId, TypeId)` (used by `.ocmi` v2 hydration).
    ///
    /// # Arguments
    /// * `state` - Initial [`TypeVarState`].
    ///
    /// # Returns
    /// Pair `(var_id, ty_id)`.
    pub fn alloc_var_with_state(&mut self, state: TypeVarState) -> (TypeVarId, TypeId) {
        let idx = u32::try_from(self.vars.len()).unwrap_or(u32::MAX);
        let var_id = TypeVarId::new(idx);
        self.vars.push(state);
        let ty_id = self.alloc(Ty::Var(var_id));
        (var_id, ty_id)
    }

    /// Snapshot of currently active branch-local GADT skolem equations.
    ///
    /// # Returns
    /// Cloned `SkolemId -> TypeId` map.
    #[must_use]
    pub fn active_skolem_equations(&self) -> BTreeMap<SkolemId, TypeId> {
        self.skolem_eqs.clone()
    }

    /// Records and verifies an imported `.ocmi` interface SHA-256 assumption digest.
    ///
    /// # Arguments
    /// * `importing_unit` - Name of the unit importing `interface_name`.
    /// * `interface_name` - Canonical uppercase module name of the dependency.
    /// * `digest` - 32-byte SHA-256 interface digest.
    /// * `artifact_path` - Path of the `.ocmi` artifact asserting this assumption.
    ///
    /// # Errors
    /// Returns [`OlangError::InconsistentAssumptions`] if a conflicting digest was already recorded.
    pub fn record_cmi_assumption(
        &mut self,
        importing_unit: &str,
        interface_name: &str,
        digest: [u8; 32],
        artifact_path: &std::path::Path,
    ) -> OlangResult<()> {
        if let Some(prev) = self.cmi_assumptions.get(interface_name)
            && *prev != digest
        {
            return Err(OlangError::InconsistentAssumptions {
                importing_unit: importing_unit.to_owned(),
                interface_name: interface_name.to_owned(),
                digest_mismatch: format!(
                    "expected {}, found {}",
                    format_digest_hex(prev),
                    format_digest_hex(&digest)
                ),
                artifact_path: artifact_path.to_path_buf(),
            });
        }
        self.cmi_assumptions
            .insert(interface_name.to_owned(), digest);
        Ok(())
    }

    /// Returns all recorded `.ocmi` interface SHA-256 assumptions in deterministic module-name order.
    ///
    /// # Returns
    /// Vector of `(module_name, sha256_digest)` pairs.
    #[must_use]
    pub fn cmi_assumptions(&self) -> Vec<(String, [u8; 32])> {
        self.cmi_assumptions
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect()
    }

    /// Registers an available `-I` `.ocmi` module's digest and embedded assumptions for on-reference activation.
    ///
    /// # Arguments
    /// * `module_name` - Canonical uppercase module name.
    /// * `self_digest` - 32-byte SHA-256 digest of `module_name`'s canonical interface.
    /// * `artifact_path` - `.ocmi` file path.
    /// * `assumptions` - Embedded `(dep_module, dep_digest)` assumptions from `artifact_path`.
    pub fn register_available_cmi(
        &mut self,
        module_name: &str,
        self_digest: [u8; 32],
        artifact_path: std::path::PathBuf,
        assumptions: Vec<(String, [u8; 32])>,
    ) {
        self.available_cmis.insert(
            module_name.to_owned(),
            (self_digest, artifact_path, assumptions),
        );
    }

    /// Activates `module_name` when referenced by the current compilation unit, verifying and recording
    /// its SHA-256 digest and all transitive `.ocmi` assumptions!
    ///
    /// # Arguments
    /// * `module_name` - Referenced root module name.
    ///
    /// # Errors
    /// Returns [`OlangError::InconsistentAssumptions`] if `module_name` or any transitive dependency
    /// conflicts with the available `.ocmi` digests.
    pub fn activate_cmi_module(&mut self, module_name: &str) -> OlangResult<()> {
        let mut visiting = BTreeSet::new();
        self.activate_cmi_inner(module_name, &mut visiting)
    }

    /// Cycle-guarded recursive worker for [`Self::activate_cmi_module`].
    ///
    /// # Arguments
    /// * `module_name` - Target module name.
    /// * `visiting` - Active recursion set.
    ///
    /// # Errors
    /// Returns [`OlangError::InconsistentAssumptions`] on conflicting SHA-256 digests.
    fn activate_cmi_inner(
        &mut self,
        module_name: &str,
        visiting: &mut BTreeSet<String>,
    ) -> OlangResult<()> {
        if !visiting.insert(module_name.to_owned()) {
            return Ok(());
        }
        if let Some((self_digest, path, deps)) = self.available_cmis.get(module_name).cloned() {
            self.record_cmi_assumption(module_name, module_name, self_digest, &path)?;
            for (dep_mod, dep_digest) in deps {
                self.activate_cmi_inner(&dep_mod, visiting)?;
                self.record_cmi_assumption(module_name, &dep_mod, dep_digest, &path)?;
            }
        }
        Ok(())
    }

    /// Allocates a [`PolyRowState`] and returns `(PolyRowId, TypeId)`.
    ///
    /// Automatically mints an explicit `row_tail` unification variable when `row` is extensible
    /// (`Open` or `Closed`), unlinked, and has `row_tail.is_none()`.
    ///
    /// # Arguments
    /// * `row` - Initial [`PolyRowState`].
    ///
    /// # Returns
    /// Pair `(PolyRowId, TypeId)`.
    pub fn alloc_poly_row(&mut self, mut row: PolyRowState) -> (PolyRowId, TypeId) {
        if row.row_tail.is_none() && row.link.is_none() && row.kind != PolyVariantKind::Exact {
            let tail_lvl = if row.level == TypeLevel::new(u32::MAX) {
                TypeLevel::ROOT
            } else {
                row.level
            };
            let (_, tail_ty) = self.fresh_var(tail_lvl);
            row.row_tail = Some(tail_ty);
        }
        let idx = u32::try_from(self.poly_rows.len()).unwrap_or(u32::MAX);
        let row_id = PolyRowId::new(idx);
        self.poly_rows.push(row);
        let ty_id = self.alloc(Ty::PolyVariant(row_id));
        (row_id, ty_id)
    }

    /// Allocates an [`ObjRowState`] and returns `(ObjRowId, TypeId)`.
    ///
    /// Automatically mints an explicit `row_tail` unification variable when `row` is `Open`,
    /// unlinked, and has `row_tail.is_none()`.
    ///
    /// # Arguments
    /// * `row` - Initial [`ObjRowState`].
    ///
    /// # Returns
    /// Pair `(ObjRowId, TypeId)`.
    pub fn alloc_obj_row(&mut self, mut row: ObjRowState) -> (ObjRowId, TypeId) {
        if row.row_tail.is_none() && row.link.is_none() && row.open_flag == ClosedFlag::Open {
            let tail_lvl = if row.level == TypeLevel::new(u32::MAX) {
                TypeLevel::ROOT
            } else {
                row.level
            };
            let (_, tail_ty) = self.fresh_var(tail_lvl);
            row.row_tail = Some(tail_ty);
        }
        let idx = u32::try_from(self.obj_rows.len()).unwrap_or(u32::MAX);
        let row_id = ObjRowId::new(idx);
        self.obj_rows.push(row);
        let ty_id = self.alloc(Ty::Object(row_id));
        (row_id, ty_id)
    }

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
    fn peel_constr_alias_step(&self, stamp: StampId, args: &[TypeId]) -> Option<TypeId> {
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

    /// Classifies whether `ty` statically guarantees flat unboxed `Double_array_tag = 254` storage.
    ///
    /// # Arguments
    /// * `ty` - Candidate expression [`TypeId`].
    ///
    /// # Returns
    /// [`ArrayStorageKind::UniformFloat64`] for `floatarray`, `Float.Array.t`, or `float array`,
    /// otherwise [`ArrayStorageKind::GenericValue`].
    #[must_use]
    pub fn resolve_array_storage_kind(&self, ty: TypeId) -> ArrayStorageKind {
        let peeled = self.peel_aliases_and_links(ty);
        let Ok(Ty::Constr {
            stamp,
            display_name,
            args,
        }) = self.get(peeled)
        else {
            return ArrayStorageKind::GenericValue;
        };
        if *stamp == builtin_stamps::FLOATARRAY
            || display_name == "floatarray"
            || display_name == "Float.Array.t"
        {
            return ArrayStorageKind::UniformFloat64;
        }
        if *stamp == builtin_stamps::ARRAY
            && let Some(&elem) = args.first()
            && matches!(
                self.get(self.peel_aliases_and_links(elem)),
                Ok(Ty::Prim(PrimTy::Float))
            )
        {
            return ArrayStorageKind::UniformFloat64;
        }
        ArrayStorageKind::GenericValue
    }

    /// Classifies whether `ty` admits single-instruction tagged-immediate structural equality (`icmp`).
    ///
    /// # Arguments
    /// * `ty` - Candidate expression [`TypeId`].
    ///
    /// # Returns
    /// [`ScalarEqHint::ImmediateScalar`] for `int`, `bool`, `char`, `unit`, and closed all-nullary
    /// nominal variants; [`ScalarEqHint::GenericVal`] for all boxed, float, open, or polymorphic types.
    #[must_use]
    pub fn resolve_scalar_eq_hint(&self, ty: TypeId) -> ScalarEqHint {
        let peeled = self.peel_aliases_and_links(ty);
        let Ok(node) = self.get(peeled) else {
            return ScalarEqHint::GenericVal;
        };
        match node {
            Ty::Prim(PrimTy::Int | PrimTy::Bool | PrimTy::Char | PrimTy::Unit) => {
                ScalarEqHint::ImmediateScalar
            }
            Ty::Prim(
                PrimTy::Float
                | PrimTy::Int32
                | PrimTy::Int64
                | PrimTy::Nativeint
                | PrimTy::String
                | PrimTy::Bytes
                | PrimTy::Exn,
            )
            | Ty::Var(_)
            | Ty::Tuple(_)
            | Ty::Arrow { .. }
            | Ty::ModArrow { .. }
            | Ty::Skolem(_)
            | Ty::Poly(_)
            | Ty::PolyVariant(_)
            | Ty::Object(_)
            | Ty::Package { .. } => ScalarEqHint::GenericVal,
            Ty::Constr { stamp, .. } => {
                let Some(decl) = self.type_decls.get(stamp) else {
                    return ScalarEqHint::GenericVal;
                };
                let SemTypeKind::Variant(ctors) = &decl.kind else {
                    return ScalarEqHint::GenericVal;
                };
                if !ctors.is_empty()
                    && ctors
                        .iter()
                        .all(|ctor| matches!(ctor.payload, CtorPayload::Nullary))
                {
                    ScalarEqHint::ImmediateScalar
                } else {
                    ScalarEqHint::GenericVal
                }
            }
        }
    }

    /// Expands a public parameterized type alias (`Ty::Constr` whose [`TypeDeclInfo`] has a `manifest`) one step.
    ///
    /// Does NOT expand `private` type abbreviations (`type t = private int`), which require explicit `:>` coercion.
    ///
    /// # Arguments
    /// * `stamp` - Type constructor [`StampId`].
    /// * `args` - Applied type argument slice.
    ///
    /// # Returns
    /// `Ok(Some(expanded_ty))` if `stamp` is a public transparent alias/manifest, or `Ok(None)` if nominal/abstract/private.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if any internal handle is invalid.
    pub fn expand_manifest(
        &mut self,
        stamp: StampId,
        args: &[TypeId],
    ) -> OlangResult<Option<TypeId>> {
        self.expand_manifest_inner(stamp, args, false)
    }

    /// Expands a parameterized type alias or `private` type abbreviation one step (used on the subtype side of `:>`).
    ///
    /// # Arguments
    /// * `stamp` - Type constructor [`StampId`].
    /// * `args` - Applied type argument slice.
    ///
    /// # Returns
    /// `Ok(Some(expanded_ty))` if `stamp` carries a manifest (public or `private`), or `Ok(None)` if opaque.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if any internal handle is invalid.
    pub fn expand_manifest_including_private(
        &mut self,
        stamp: StampId,
        args: &[TypeId],
    ) -> OlangResult<Option<TypeId>> {
        self.expand_manifest_inner(stamp, args, true)
    }

    /// Internal manifest expansion helper parameterized by `allow_private`.
    ///
    /// # Arguments
    /// * `stamp` - Type constructor [`StampId`].
    /// * `args` - Applied type argument slice.
    /// * `allow_private` - Whether `PrivateFlag::Private` manifests may be expanded.
    ///
    /// # Returns
    /// Optional expanded [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if any internal handle is invalid.
    fn expand_manifest_inner(
        &mut self,
        stamp: StampId,
        args: &[TypeId],
        allow_private: bool,
    ) -> OlangResult<Option<TypeId>> {
        let Some(decl) = self.type_decls.get(&stamp).cloned() else {
            return Ok(None);
        };
        if !allow_private && decl.private_flag == PrivateFlag::Private {
            return Ok(None);
        }
        let Some(manifest) = decl.manifest else {
            return Ok(None);
        };
        if decl.param_vars.len() != args.len() {
            return Ok(None);
        }
        let mut subst = BTreeMap::new();
        for (&pvar, &arg_ty) in decl.param_vars.iter().zip(args.iter()) {
            subst.insert(pvar, arg_ty);
        }
        let mut row_memo = BTreeMap::new();
        let mut obj_memo = BTreeMap::new();
        let expanded = self.substitute_vars(manifest, &subst, &mut row_memo, &mut obj_memo)?;
        Ok(Some(expanded))
    }

    /// Clones a [`TypeId`] while substituting [`TypeVarId`]s present in `subst`.
    ///
    /// # Arguments
    /// * `ty` - Root [`TypeId`] to transform.
    /// * `subst` - Mapping from quantified [`TypeVarId`] to replacement [`TypeId`].
    /// * `poly_memo` - Coinductive memo for [`PolyRowId`] cycles.
    /// * `obj_memo` - Coinductive memo for [`ObjRowId`] cycles.
    ///
    /// # Returns
    /// Substituted [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
    pub fn substitute_vars(
        &mut self,
        ty: TypeId,
        subst: &BTreeMap<TypeVarId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let root = self.repr(ty)?;
        let node = self.get(root)?.clone();
        match node {
            Ty::Var(v) => Ok(subst.get(&v).copied().unwrap_or(root)),
            Ty::Prim(_) | Ty::Skolem(_) => Ok(root),
            Ty::Tuple(items) => {
                let mut out = Vec::with_capacity(items.len());
                for (lbl, item_ty) in items {
                    out.push((
                        lbl,
                        self.substitute_vars(item_ty, subst, poly_memo, obj_memo)?,
                    ));
                }
                Ok(self.alloc(Ty::Tuple(out)))
            }
            Ty::Arrow {
                label,
                domain,
                codomain,
            } => {
                let d = self.substitute_vars(domain, subst, poly_memo, obj_memo)?;
                let c = self.substitute_vars(codomain, subst, poly_memo, obj_memo)?;
                Ok(self.alloc(Ty::Arrow {
                    label,
                    domain: d,
                    codomain: c,
                }))
            }
            Ty::ModArrow {
                param_name,
                param_stamp,
                sig_id,
                codomain,
            } => self.substitute_mod_arrow(
                (param_name, param_stamp, sig_id, codomain),
                subst,
                poly_memo,
                obj_memo,
            ),
            Ty::Constr {
                stamp,
                display_name,
                args,
            } => {
                let mut new_args = Vec::with_capacity(args.len());
                for a in args {
                    new_args.push(self.substitute_vars(a, subst, poly_memo, obj_memo)?);
                }
                Ok(self.alloc(Ty::Constr {
                    stamp,
                    display_name,
                    args: new_args,
                }))
            }
            Ty::Poly(scheme) => {
                let mut filtered = subst.clone();
                for bv in &scheme.vars {
                    filtered.remove(bv);
                }
                let new_body = self.substitute_vars(scheme.body, &filtered, poly_memo, obj_memo)?;
                Ok(self.alloc(Ty::Poly(TypeScheme {
                    vars: scheme.vars,
                    body: new_body,
                })))
            }
            Ty::PolyVariant(row_id) => self.substitute_poly_row(row_id, subst, poly_memo, obj_memo),
            Ty::Object(obj_id) => self.substitute_obj_row(obj_id, subst, poly_memo, obj_memo),
            Ty::Package {
                sig_name,
                sig_id,
                constraints,
            } => {
                let mut new_cs = Vec::with_capacity(constraints.len());
                for (cname, cty) in constraints {
                    new_cs.push((
                        cname,
                        self.substitute_vars(cty, subst, poly_memo, obj_memo)?,
                    ));
                }
                Ok(self.alloc(Ty::Package {
                    sig_name,
                    sig_id,
                    constraints: new_cs,
                }))
            }
        }
    }

    /// Coinductively substitutes `subst` into a [`PolyRowId`].
    ///
    /// # Arguments
    /// * `row_id` - Target [`PolyRowId`].
    /// * `subst` - Variable substitution map.
    /// * `poly_memo` - Coinductive memo for [`PolyRowId`]s.
    /// * `obj_memo` - Coinductive memo for [`ObjRowId`]s.
    ///
    /// # Returns
    /// Substituted [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
    fn substitute_poly_row(
        &mut self,
        row_id: PolyRowId,
        subst: &BTreeMap<TypeVarId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let (canon_id, row_ref) = self.repr_poly_row(row_id)?;
        if let Some(&cached) = poly_memo.get(&canon_id) {
            return Ok(cached);
        }
        let cloned_row = row_ref.clone();
        if subst.is_empty() && cloned_row.level != TypeLevel::new(u32::MAX) {
            return Ok(self.alloc(Ty::PolyVariant(canon_id)));
        }
        let row_lvl = if cloned_row.level == TypeLevel::new(u32::MAX) {
            TypeLevel::ROOT.next_nested()
        } else {
            cloned_row.level
        };
        let new_tail = if cloned_row.kind == PolyVariantKind::Exact {
            None
        } else if cloned_row.level == TypeLevel::new(u32::MAX) {
            Some(self.fresh_var(row_lvl).1)
        } else if let Some(rt) = cloned_row.row_tail {
            Some(self.substitute_vars(rt, subst, poly_memo, obj_memo)?)
        } else {
            Some(self.fresh_var(row_lvl).1)
        };
        let (new_row_id, placeholder_ty) = self.alloc_poly_row(PolyRowState {
            kind: cloned_row.kind,
            tags: BTreeMap::new(),
            gt_tags: cloned_row.gt_tags.clone(),
            row_tail: new_tail,
            link: None,
            level: row_lvl,
        });
        poly_memo.insert(canon_id, placeholder_ty);
        let mut new_tags = BTreeMap::new();
        for (tag_name, spec) in cloned_row.tags {
            let new_spec = match spec {
                PolyTagSpec::Nullary => PolyTagSpec::Nullary,
                PolyTagSpec::Single(p) => {
                    PolyTagSpec::Single(self.substitute_vars(p, subst, poly_memo, obj_memo)?)
                }
                PolyTagSpec::Conjunctive {
                    empty_present,
                    payloads,
                } => {
                    let mut ps = Vec::with_capacity(payloads.len());
                    for p in payloads {
                        ps.push(self.substitute_vars(p, subst, poly_memo, obj_memo)?);
                    }
                    PolyTagSpec::Conjunctive {
                        empty_present,
                        payloads: ps,
                    }
                }
            };
            new_tags.insert(tag_name, new_spec);
        }
        self.set_poly_row(
            new_row_id,
            PolyRowState {
                kind: cloned_row.kind,
                tags: new_tags,
                gt_tags: cloned_row.gt_tags,
                row_tail: new_tail,
                link: None,
                level: row_lvl,
            },
        )?;
        Ok(placeholder_ty)
    }

    /// Coinductively substitutes `subst` into an [`ObjRowId`].
    ///
    /// # Arguments
    /// * `obj_id` - Target [`ObjRowId`].
    /// * `subst` - Variable substitution map.
    /// * `poly_memo` - Coinductive memo for [`PolyRowId`]s.
    /// * `obj_memo` - Coinductive memo for [`ObjRowId`]s.
    ///
    /// # Returns
    /// Substituted [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
    fn substitute_obj_row(
        &mut self,
        obj_id: ObjRowId,
        subst: &BTreeMap<TypeVarId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let (canon_id, row_ref) = self.repr_obj_row(obj_id)?;
        if let Some(&cached) = obj_memo.get(&canon_id) {
            return Ok(cached);
        }
        let cloned_row = row_ref.clone();
        if subst.is_empty() && cloned_row.level != TypeLevel::new(u32::MAX) {
            return Ok(self.alloc(Ty::Object(canon_id)));
        }
        let row_lvl = if cloned_row.level == TypeLevel::new(u32::MAX) {
            TypeLevel::ROOT.next_nested()
        } else {
            cloned_row.level
        };
        let new_tail = if cloned_row.open_flag == ClosedFlag::Closed {
            None
        } else if cloned_row.level == TypeLevel::new(u32::MAX) {
            Some(self.fresh_var(row_lvl).1)
        } else if let Some(rt) = cloned_row.row_tail {
            Some(self.substitute_vars(rt, subst, poly_memo, obj_memo)?)
        } else {
            Some(self.fresh_var(row_lvl).1)
        };
        let (new_id, placeholder_ty) = self.alloc_obj_row(ObjRowState {
            methods: BTreeMap::new(),
            open_flag: cloned_row.open_flag,
            row_tail: new_tail,
            link: None,
            level: row_lvl,
        });
        obj_memo.insert(canon_id, placeholder_ty);
        let mut new_methods = BTreeMap::new();
        for (mname, entry) in cloned_row.methods {
            let mty = self.substitute_vars(entry.ty, subst, poly_memo, obj_memo)?;
            new_methods.insert(
                mname,
                ObjMethodEntry {
                    ty: mty,
                    visibility: entry.visibility,
                },
            );
        }
        self.set_obj_row(
            new_id,
            ObjRowState {
                methods: new_methods,
                open_flag: cloned_row.open_flag,
                row_tail: new_tail,
                link: None,
                level: row_lvl,
            },
        )?;
        Ok(placeholder_ty)
    }

    /// Instantiates a [`TypeScheme`] at `level` with fresh unification variables and cloned generic rows.
    ///
    /// # Arguments
    /// * `scheme` - Quantified [`TypeScheme`].
    /// * `level` - Target [`TypeLevel`] for fresh variables.
    ///
    /// # Returns
    /// Instantiated [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
    pub fn instantiate(&mut self, scheme: &TypeScheme, level: TypeLevel) -> OlangResult<TypeId> {
        let mut subst = BTreeMap::new();
        for &v in &scheme.vars {
            let (_, fresh_ty) = self.fresh_var(level);
            subst.insert(v, fresh_ty);
        }
        let mut poly_memo = BTreeMap::new();
        let mut obj_memo = BTreeMap::new();
        self.substitute_vars(scheme.body, &subst, &mut poly_memo, &mut obj_memo)
    }

    /// Skolemizes all universally quantified variables of `scheme` into rigid [`SkolemOrigin::PolyCheck`] constants.
    ///
    /// Used when verifying polymorphic signature and first-class module `(module M : S)` conformance
    /// so monomorphic values (`int -> int`) cannot unsoundly satisfy universal specs (`'a -> 'a`).
    ///
    /// # Arguments
    /// * `scheme` - Target universal [`TypeScheme`].
    ///
    /// # Returns
    /// Skolemized body [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
    pub fn skolemize_poly_check(&mut self, scheme: &TypeScheme) -> OlangResult<TypeId> {
        let mut all_vars = scheme.vars.clone();
        let mut body = scheme.body;
        if let Some(Ty::Poly(inner)) = self.repr(body).ok().and_then(|r| self.get(r).ok()).cloned()
        {
            for v in inner.vars {
                if !all_vars.contains(&v) {
                    all_vars.push(v);
                }
            }
            body = inner.body;
        }
        if all_vars.is_empty() {
            return Ok(body);
        }
        let mut subst = BTreeMap::new();
        for (idx, &v) in all_vars.iter().enumerate() {
            let sk_name = format!("$poly{idx}");
            let (_, sk_ty) = self.fresh_skolem(&sk_name, u32::MAX, SkolemOrigin::PolyCheck);
            subst.insert(v, sk_ty);
        }
        self.substitute_vars(body, &subst, &mut BTreeMap::new(), &mut BTreeMap::new())
    }

    /// Tests whether `ty` concretely resolves (expanding public/private aliases) to `float`.
    ///
    /// # Arguments
    /// * `ty` - Candidate [`TypeId`].
    ///
    /// # Returns
    /// `Ok(true)` iff `ty` resolves concretely to IEEE-754 `float`.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
    pub fn is_concrete_float(&self, ty: TypeId) -> OlangResult<bool> {
        let mut cur = ty;
        let mut seen = BTreeSet::new();
        loop {
            let root = self.repr(cur)?;
            match self.get(root)? {
                Ty::Prim(PrimTy::Float) => return Ok(true),
                Ty::Constr { stamp, args, .. } => {
                    if *stamp == PrimTy::Float.builtin_stamp() {
                        return Ok(true);
                    }
                    let Some(decl) = self.get_type_decl(*stamp) else {
                        return Ok(false);
                    };
                    let Some(man) = decl.manifest else {
                        return Ok(false);
                    };
                    if !seen.insert(*stamp) || !decl.param_vars.is_empty() || !args.is_empty() {
                        return Ok(false);
                    }
                    cur = man;
                }
                Ty::Var(_)
                | Ty::Prim(_)
                | Ty::Tuple(_)
                | Ty::Arrow { .. }
                | Ty::ModArrow { .. }
                | Ty::Skolem(_)
                | Ty::Poly(_)
                | Ty::PolyVariant(_)
                | Ty::Object(_)
                | Ty::Package { .. } => return Ok(false),
            }
        }
    }

    /// Replaces [`SkolemOrigin::LocallyAbstract`] skolems created at `>= min_depth` with fresh
    /// generalizable unification variables at `target_level` once their defining function exits!
    ///
    /// # Arguments
    /// * `ty` - Function [`TypeId`] exiting `(type a ...)` scope.
    /// * `min_depth` - Scope depth threshold.
    /// * `target_level` - [`TypeLevel`] for minted unification variables.
    ///
    /// # Returns
    /// Rewritten [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
    pub fn unskolemize_locally_abstract(
        &mut self,
        ty: TypeId,
        min_depth: u32,
        target_level: TypeLevel,
    ) -> OlangResult<TypeId> {
        let mut sk_map = BTreeMap::new();
        let mut poly_memo = BTreeMap::new();
        let mut obj_memo = BTreeMap::new();
        self.unskolemize_walk(
            ty,
            (min_depth, target_level),
            &mut sk_map,
            &mut poly_memo,
            &mut obj_memo,
        )
    }

    /// Recursive worker for [`TypeArena::unskolemize_locally_abstract`].
    ///
    /// # Arguments
    /// * `ty` - Current [`TypeId`].
    /// * `depth_lvl` - `(min_depth, target_level)` scope depth threshold and target variable level.
    /// * `sk_map` - Memo mapping `SkolemId` -> fresh `TypeId`.
    /// * `poly_memo` - Coinductive memo for [`PolyRowId`] cycles.
    /// * `obj_memo` - Coinductive memo for [`ObjRowId`] cycles.
    ///
    /// # Returns
    /// Rewritten [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
    fn unskolemize_walk(
        &mut self,
        ty: TypeId,
        depth_lvl: (u32, TypeLevel),
        sk_map: &mut BTreeMap<SkolemId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let (min_depth, target_level) = depth_lvl;
        let root = self.repr(ty)?;
        match self.get(root)?.clone() {
            Ty::Skolem(sk)
                if sk.origin == SkolemOrigin::LocallyAbstract && sk.scope_depth >= min_depth =>
            {
                if let Some(&vty) = sk_map.get(&sk.id) {
                    return Ok(vty);
                }
                let (_, vty) = self.fresh_var(target_level);
                sk_map.insert(sk.id, vty);
                Ok(vty)
            }
            Ty::Var(_) | Ty::Prim(_) | Ty::Skolem(_) => Ok(root),
            Ty::Arrow {
                label,
                domain,
                codomain,
            } => {
                let d = self.unskolemize_walk(domain, depth_lvl, sk_map, poly_memo, obj_memo)?;
                let c = self.unskolemize_walk(codomain, depth_lvl, sk_map, poly_memo, obj_memo)?;
                Ok(self.alloc(Ty::Arrow {
                    label,
                    domain: d,
                    codomain: c,
                }))
            }
            Ty::ModArrow {
                param_name,
                param_stamp,
                sig_id,
                codomain,
            } => self.unskolemize_mod_arrow(
                (param_name, param_stamp, sig_id, codomain),
                depth_lvl,
                sk_map,
                poly_memo,
                obj_memo,
            ),
            Ty::Poly(scheme) => {
                let nb =
                    self.unskolemize_walk(scheme.body, depth_lvl, sk_map, poly_memo, obj_memo)?;
                Ok(self.alloc(Ty::Poly(TypeScheme {
                    vars: scheme.vars,
                    body: nb,
                })))
            }
            Ty::PolyVariant(rid) => {
                self.unskolemize_poly_row(rid, depth_lvl, sk_map, poly_memo, obj_memo)
            }
            Ty::Object(oid) => {
                self.unskolemize_obj_row(oid, depth_lvl, sk_map, poly_memo, obj_memo)
            }
            Ty::Tuple(items) => {
                self.unskolemize_tuple(items, depth_lvl, sk_map, poly_memo, obj_memo)
            }
            Ty::Constr {
                stamp,
                display_name,
                args,
            } => self.unskolemize_constr(
                (stamp, display_name, args),
                depth_lvl,
                sk_map,
                poly_memo,
                obj_memo,
            ),
            Ty::Package {
                sig_name,
                sig_id,
                constraints,
            } => self.unskolemize_package(
                (sig_name, sig_id, constraints),
                depth_lvl,
                sk_map,
                poly_memo,
                obj_memo,
            ),
        }
    }

    /// Unskolemizes a [`Ty::Tuple`] payload for [`TypeArena::unskolemize_walk`].
    ///
    /// # Arguments
    /// * `items` - Tuple element `(Option<LabelIdent>, TypeId)` vector.
    /// * `depth_lvl` - `(min_depth, target_level)`.
    /// * `sk_map` - Skolem-to-var memo.
    /// * `poly_memo` - Coinductive [`PolyRowId`] memo.
    /// * `obj_memo` - Coinductive [`ObjRowId`] memo.
    ///
    /// # Returns
    /// Rewritten [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
    fn unskolemize_tuple(
        &mut self,
        items: Vec<(Option<LabelIdent>, TypeId)>,
        depth_lvl: (u32, TypeLevel),
        sk_map: &mut BTreeMap<SkolemId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let out = items
            .into_iter()
            .map(|(l, sub)| {
                Ok((
                    l,
                    self.unskolemize_walk(sub, depth_lvl, sk_map, poly_memo, obj_memo)?,
                ))
            })
            .collect::<OlangResult<Vec<_>>>()?;
        Ok(self.alloc(Ty::Tuple(out)))
    }

    /// Unskolemizes a [`Ty::Constr`] node for [`TypeArena::unskolemize_walk`].
    ///
    /// # Arguments
    /// * `constr` - `(stamp, display_name, args)` components.
    /// * `depth_lvl` - `(min_depth, target_level)`.
    /// * `sk_map` - Skolem-to-var memo.
    /// * `poly_memo` - Coinductive [`PolyRowId`] memo.
    /// * `obj_memo` - Coinductive [`ObjRowId`] memo.
    ///
    /// # Returns
    /// Rewritten [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
    fn unskolemize_constr(
        &mut self,
        constr: (StampId, String, Vec<TypeId>),
        depth_lvl: (u32, TypeLevel),
        sk_map: &mut BTreeMap<SkolemId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let (stamp, display_name, args) = constr;
        let new_args = args
            .into_iter()
            .map(|a| self.unskolemize_walk(a, depth_lvl, sk_map, poly_memo, obj_memo))
            .collect::<OlangResult<Vec<_>>>()?;
        Ok(self.alloc(Ty::Constr {
            stamp,
            display_name,
            args: new_args,
        }))
    }

    /// Unskolemizes a [`Ty::Package`] node for [`TypeArena::unskolemize_walk`].
    ///
    /// # Arguments
    /// * `pkg` - `(sig_name, sig_id, constraints)` components.
    /// * `depth_lvl` - `(min_depth, target_level)`.
    /// * `sk_map` - Skolem-to-var memo.
    /// * `poly_memo` - Coinductive [`PolyRowId`] memo.
    /// * `obj_memo` - Coinductive [`ObjRowId`] memo.
    ///
    /// # Returns
    /// Rewritten [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
    fn unskolemize_package(
        &mut self,
        pkg: (String, SigId, Vec<(String, TypeId)>),
        depth_lvl: (u32, TypeLevel),
        sk_map: &mut BTreeMap<SkolemId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let (sig_name, sig_id, constraints) = pkg;
        let new_cs = constraints
            .into_iter()
            .map(|(cname, cty)| {
                Ok((
                    cname,
                    self.unskolemize_walk(cty, depth_lvl, sk_map, poly_memo, obj_memo)?,
                ))
            })
            .collect::<OlangResult<Vec<_>>>()?;
        Ok(self.alloc(Ty::Package {
            sig_name,
            sig_id,
            constraints: new_cs,
        }))
    }

    /// Substitutes `subst` into a [`Ty::ModArrow`]'s parameter signature and codomain.
    ///
    /// # Arguments
    /// * `ma` - `(param_name, param_stamp, sig_id, codomain)` components.
    /// * `subst` - Variable substitution map.
    /// * `poly_memo` - Coinductive [`PolyRowId`] memo.
    /// * `obj_memo` - Coinductive [`ObjRowId`] memo.
    ///
    /// # Returns
    /// Rewritten [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
    fn substitute_mod_arrow(
        &mut self,
        ma: (Option<UpperIdent>, StampId, SigId, TypeId),
        subst: &BTreeMap<TypeVarId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let (param_name, param_stamp, sig_id, codomain) = ma;
        let new_sig = if subst.is_empty() {
            sig_id
        } else {
            crate::modules::map_mod_arrow_sig_types(self, sig_id, &mut |ar, t| {
                ar.substitute_vars(t, subst, poly_memo, obj_memo)
            })?
        };
        let c = self.substitute_vars(codomain, subst, poly_memo, obj_memo)?;
        Ok(self.alloc(Ty::ModArrow {
            param_name,
            param_stamp,
            sig_id: new_sig,
            codomain: c,
        }))
    }

    /// Unskolemizes locally abstract types inside a [`Ty::ModArrow`]'s parameter signature and codomain.
    ///
    /// # Arguments
    /// * `ma` - `(param_name, param_stamp, sig_id, codomain)` components.
    /// * `depth_lvl` - `(min_depth, target_level)`.
    /// * `sk_map` - Skolem-to-var memo.
    /// * `poly_memo` - Coinductive [`PolyRowId`] memo.
    /// * `obj_memo` - Coinductive [`ObjRowId`] memo.
    ///
    /// # Returns
    /// Rewritten [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
    fn unskolemize_mod_arrow(
        &mut self,
        ma: (Option<UpperIdent>, StampId, SigId, TypeId),
        depth_lvl: (u32, TypeLevel),
        sk_map: &mut BTreeMap<SkolemId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let (param_name, param_stamp, sig_id, codomain) = ma;
        let new_sig = crate::modules::map_mod_arrow_sig_types(self, sig_id, &mut |ar, t| {
            ar.unskolemize_walk(t, depth_lvl, sk_map, poly_memo, obj_memo)
        })?;
        let c = self.unskolemize_walk(codomain, depth_lvl, sk_map, poly_memo, obj_memo)?;
        Ok(self.alloc(Ty::ModArrow {
            param_name,
            param_stamp,
            sig_id: new_sig,
            codomain: c,
        }))
    }

    /// Coinductively unskolemizes locally abstract types inside a [`PolyRowId`].
    ///
    /// # Arguments
    /// * `row_id` - Target [`PolyRowId`].
    /// * `depth_lvl` - `(min_depth, target_level)`.
    /// * `sk_map` - Skolem-to-var memo.
    /// * `poly_memo` - Coinductive [`PolyRowId`] memo.
    /// * `obj_memo` - Coinductive [`ObjRowId`] memo.
    ///
    /// # Returns
    /// Rewritten [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
    fn unskolemize_poly_row(
        &mut self,
        row_id: PolyRowId,
        depth_lvl: (u32, TypeLevel),
        sk_map: &mut BTreeMap<SkolemId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let (canon, row_ref) = self.repr_poly_row(row_id)?;
        if let Some(&cached) = poly_memo.get(&canon) {
            return Ok(cached);
        }
        let cloned = row_ref.clone();
        let new_tail = match cloned.row_tail {
            Some(rt) => Some(self.unskolemize_walk(rt, depth_lvl, sk_map, poly_memo, obj_memo)?),
            None => None,
        };
        let (new_id, placeholder) = self.alloc_poly_row(PolyRowState {
            kind: cloned.kind,
            tags: BTreeMap::new(),
            gt_tags: cloned.gt_tags.clone(),
            row_tail: new_tail,
            link: None,
            level: cloned.level,
        });
        poly_memo.insert(canon, placeholder);
        let mut new_tags = BTreeMap::new();
        for (tag, spec) in cloned.tags {
            let nspec = match spec {
                PolyTagSpec::Nullary => PolyTagSpec::Nullary,
                PolyTagSpec::Single(p) => PolyTagSpec::Single(
                    self.unskolemize_walk(p, depth_lvl, sk_map, poly_memo, obj_memo)?,
                ),
                PolyTagSpec::Conjunctive {
                    empty_present,
                    payloads,
                } => {
                    let mut ps = Vec::with_capacity(payloads.len());
                    for p in payloads {
                        ps.push(self.unskolemize_walk(p, depth_lvl, sk_map, poly_memo, obj_memo)?);
                    }
                    PolyTagSpec::Conjunctive {
                        empty_present,
                        payloads: ps,
                    }
                }
            };
            new_tags.insert(tag, nspec);
        }
        self.set_poly_row(
            new_id,
            PolyRowState {
                kind: cloned.kind,
                tags: new_tags,
                gt_tags: cloned.gt_tags,
                row_tail: new_tail,
                link: None,
                level: cloned.level,
            },
        )?;
        Ok(placeholder)
    }

    /// Coinductively unskolemizes locally abstract types inside an [`ObjRowId`].
    ///
    /// # Arguments
    /// * `obj_id` - Target [`ObjRowId`].
    /// * `depth_lvl` - `(min_depth, target_level)`.
    /// * `sk_map` - Skolem-to-var memo.
    /// * `poly_memo` - Coinductive [`PolyRowId`] memo.
    /// * `obj_memo` - Coinductive [`ObjRowId`] memo.
    ///
    /// # Returns
    /// Rewritten [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
    fn unskolemize_obj_row(
        &mut self,
        obj_id: ObjRowId,
        depth_lvl: (u32, TypeLevel),
        sk_map: &mut BTreeMap<SkolemId, TypeId>,
        poly_memo: &mut BTreeMap<PolyRowId, TypeId>,
        obj_memo: &mut BTreeMap<ObjRowId, TypeId>,
    ) -> OlangResult<TypeId> {
        let (canon, row_ref) = self.repr_obj_row(obj_id)?;
        if let Some(&cached) = obj_memo.get(&canon) {
            return Ok(cached);
        }
        let cloned = row_ref.clone();
        let new_tail = match cloned.row_tail {
            Some(rt) => Some(self.unskolemize_walk(rt, depth_lvl, sk_map, poly_memo, obj_memo)?),
            None => None,
        };
        let (new_id, placeholder) = self.alloc_obj_row(ObjRowState {
            methods: BTreeMap::new(),
            open_flag: cloned.open_flag,
            row_tail: new_tail,
            link: None,
            level: cloned.level,
        });
        obj_memo.insert(canon, placeholder);
        let mut new_methods = BTreeMap::new();
        for (mname, entry) in cloned.methods {
            let uty = self.unskolemize_walk(entry.ty, depth_lvl, sk_map, poly_memo, obj_memo)?;
            new_methods.insert(
                mname,
                ObjMethodEntry {
                    ty: uty,
                    visibility: entry.visibility,
                },
            );
        }
        self.set_obj_row(
            new_id,
            ObjRowState {
                methods: new_methods,
                open_flag: cloned.open_flag,
                row_tail: new_tail,
                link: None,
                level: cloned.level,
            },
        )?;
        Ok(placeholder)
    }

    /// Formats a [`TypeId`] into canonical OCaml 5.5.2 surface syntax (`int -> string`, `'a list`).
    ///
    /// Assigns deterministic `'a`, `'b`, ... names to encountered [`TypeVarId`]s in left-to-right order.
    ///
    /// # Arguments
    /// * `ty` - [`TypeId`] to format.
    ///
    /// # Returns
    /// Human-readable canonical OCaml type string.
    #[must_use]
    pub fn format_type(&self, ty: TypeId) -> String {
        let mut var_names = BTreeMap::new();
        let mut visited_rows = BTreeSet::new();
        self.fmt_inner(ty, false, &mut var_names, &mut visited_rows)
    }

    /// Pre-seeds a `TypeVarId -> String` alpha-renaming map with `'a`, `'b`, ... for `param_vars`.
    ///
    /// # Arguments
    /// * `param_vars` - Ordered formal type parameter [`TypeVarId`]s.
    ///
    /// # Returns
    /// Seeded variable name map matching formal declaration order.
    #[must_use]
    pub fn seed_param_var_names(param_vars: &[TypeVarId]) -> BTreeMap<TypeVarId, String> {
        param_vars
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, alpha_var_name(i, false)))
            .collect()
    }

    /// Formats `ty` using a caller-supplied `var_names` map so multi-parameter declarations
    /// preserve consistent `'a`, `'b`, ... names across all constructors and fields.
    ///
    /// # Arguments
    /// * `ty` - [`TypeId`] to format.
    /// * `wrap_arrow_or_tuple` - Whether top-level arrows or tuples must be parenthesized.
    /// * `var_names` - Shared variable alpha-renaming map.
    ///
    /// # Returns
    /// Canonical OCaml type string.
    #[must_use]
    pub(crate) fn format_type_seeded(
        &self,
        ty: TypeId,
        wrap_arrow_or_tuple: bool,
        var_names: &mut BTreeMap<TypeVarId, String>,
    ) -> String {
        let mut visited_rows = BTreeSet::new();
        self.fmt_inner(ty, wrap_arrow_or_tuple, var_names, &mut visited_rows)
    }

    /// Formats a [`TypeScheme`] into canonical OCaml syntax (`'a -> 'a` or `int`).
    ///
    /// # Arguments
    /// * `scheme` - [`TypeScheme`] to format.
    ///
    /// # Returns
    /// Canonical OCaml type string.
    #[must_use]
    pub fn format_scheme(&self, scheme: &TypeScheme) -> String {
        self.format_type(scheme.body)
    }

    /// Recursive helper formatting [`TypeId`] with parenthesization control and cycle guards.
    ///
    /// # Arguments
    /// * `ty` - Target [`TypeId`].
    /// * `wrap_arrow_or_tuple` - Whether arrows/tuples must be parenthesized.
    /// * `var_names` - Deterministic variable alpha-renaming map.
    /// * `visited_rows` - Cycle guard for equirecursive row types.
    ///
    /// # Returns
    /// Formatted substring.
    fn fmt_inner(
        &self,
        ty: TypeId,
        wrap_arrow_or_tuple: bool,
        var_names: &mut BTreeMap<TypeVarId, String>,
        visited_rows: &mut BTreeSet<(u8, u32)>,
    ) -> String {
        let Ok(node) = self.repr(ty).and_then(|root| self.get(root)) else {
            return String::from("_");
        };
        match node {
            Ty::Var(v) => {
                let next_idx = var_names.len();
                let is_weak = matches!(
                    self.var_state(*v),
                    Ok(TypeVarState::Unbound {
                        weak: WeakFlag::WeakMonomorphic,
                        ..
                    })
                );
                var_names
                    .entry(*v)
                    .or_insert_with(|| alpha_var_name(next_idx, is_weak))
                    .clone()
            }
            Ty::Prim(p) => p.as_str().to_owned(),
            Ty::Skolem(sk) => sk.name.clone(),
            Ty::Tuple(items) => {
                let parts: Vec<String> = items
                    .iter()
                    .map(|(lbl, sub)| {
                        let inner = self.fmt_inner(*sub, true, var_names, visited_rows);
                        lbl.as_ref()
                            .map_or_else(|| inner.clone(), |l| format!("{}:{inner}", l.as_str()))
                    })
                    .collect();
                let joined = parts.join(" * ");
                if wrap_arrow_or_tuple {
                    format!("({joined})")
                } else {
                    joined
                }
            }
            Ty::Arrow {
                label,
                domain,
                codomain,
            } => {
                let eff_dom = if matches!(label, ParamLabel::Optional(_)) {
                    match self.repr(*domain).and_then(|root| self.get(root)) {
                        Ok(Ty::Constr { stamp, args, .. }) if *stamp == builtin_stamps::OPTION => {
                            args.first().copied().unwrap_or(*domain)
                        }
                        _ => *domain,
                    }
                } else {
                    *domain
                };
                let dom_s = self.fmt_inner(eff_dom, true, var_names, visited_rows);
                let cod_s = self.fmt_inner(*codomain, false, var_names, visited_rows);
                let prefix = match label {
                    ParamLabel::Nolabel => dom_s,
                    ParamLabel::Labeled(l) => format!("{}:{dom_s}", l.as_str()),
                    ParamLabel::Optional(l) => format!("?{}:{dom_s}", l.as_str()),
                };
                let arrow_s = format!("{prefix} -> {cod_s}");
                if wrap_arrow_or_tuple {
                    format!("({arrow_s})")
                } else {
                    arrow_s
                }
            }
            Ty::ModArrow {
                param_name,
                codomain,
                ..
            } => {
                let cod_s = self.fmt_inner(*codomain, false, var_names, visited_rows);
                let pname = param_name.as_ref().map_or("_", UpperIdent::as_str);
                let s = format!("(module {pname}) -> {cod_s}");
                if wrap_arrow_or_tuple {
                    format!("({s})")
                } else {
                    s
                }
            }
            Ty::Constr {
                display_name, args, ..
            } => self.fmt_constr(display_name, args, var_names, visited_rows),
            Ty::Poly(scheme) => self.fmt_poly_scheme(scheme, var_names, visited_rows),
            Ty::PolyVariant(row_id) => self.fmt_poly_row(*row_id, var_names, visited_rows),
            Ty::Object(obj_id) => self.fmt_obj_row(*obj_id, var_names, visited_rows),
            Ty::Package {
                sig_name,
                constraints,
                ..
            } => self.fmt_package(sig_name, constraints, var_names, visited_rows),
        }
    }

    /// Formats a `Ty::Constr` application (`int`, `'a list`, `('a, 'b) result`).
    ///
    /// # Arguments
    /// * `display_name` - Constructor display name.
    /// * `args` - Applied type arguments.
    /// * `var_names` - Variable alpha-renaming map.
    /// * `visited_rows` - Cycle guard set.
    ///
    /// # Returns
    /// Formatted nominal constructor string.
    fn fmt_constr(
        &self,
        display_name: &str,
        args: &[TypeId],
        var_names: &mut BTreeMap<TypeVarId, String>,
        visited_rows: &mut BTreeSet<(u8, u32)>,
    ) -> String {
        if args.is_empty() {
            display_name.to_owned()
        } else if let [single] = args {
            let single_fmt = self.fmt_inner(*single, true, var_names, visited_rows);
            format!("{single_fmt} {display_name}")
        } else {
            let parts: Vec<String> = args
                .iter()
                .map(|a| self.fmt_inner(*a, false, var_names, visited_rows))
                .collect();
            format!("({}) {display_name}", parts.join(", "))
        }
    }

    /// Formats a universal `Ty::Poly` scheme (`'a. 'a -> 'a`).
    ///
    /// # Arguments
    /// * `scheme` - [`TypeScheme`].
    /// * `var_names` - Variable alpha-renaming map.
    /// * `visited_rows` - Cycle guard set.
    ///
    /// # Returns
    /// Formatted polytype string.
    fn fmt_poly_scheme(
        &self,
        scheme: &TypeScheme,
        var_names: &mut BTreeMap<TypeVarId, String>,
        visited_rows: &mut BTreeSet<(u8, u32)>,
    ) -> String {
        let mut qnames = Vec::new();
        for &v in &scheme.vars {
            let next_idx = var_names.len();
            let name = var_names
                .entry(v)
                .or_insert_with(|| alpha_var_name(next_idx, false))
                .clone();
            qnames.push(name);
        }
        let body_s = self.fmt_inner(scheme.body, false, var_names, visited_rows);
        if qnames.is_empty() {
            body_s
        } else {
            format!("{}. {body_s}", qnames.join(" "))
        }
    }

    /// Formats a `Ty::Package` first-class module type.
    ///
    /// # Arguments
    /// * `sig_name` - Module signature name.
    /// * `constraints` - `(type_name, TypeId)` pairs.
    /// * `var_names` - Variable alpha-renaming map.
    /// * `visited_rows` - Cycle guard set.
    ///
    /// # Returns
    /// Formatted `(module S ...)` string.
    fn fmt_package(
        &self,
        sig_name: &str,
        constraints: &[(String, TypeId)],
        var_names: &mut BTreeMap<TypeVarId, String>,
        visited_rows: &mut BTreeSet<(u8, u32)>,
    ) -> String {
        if constraints.is_empty() {
            format!("(module {sig_name})")
        } else {
            let cs: Vec<String> = constraints
                .iter()
                .map(|(k, t)| {
                    format!(
                        "type {k} = {}",
                        self.fmt_inner(*t, false, var_names, visited_rows)
                    )
                })
                .collect();
            format!("(module {sig_name} with {})", cs.join(" and "))
        }
    }

    /// Formats a [`PolyRowId`] into `[ ... ]`, `[> ... ]`, or `[< ... ]`.
    ///
    /// # Arguments
    /// * `row_id` - Target [`PolyRowId`].
    /// * `var_names` - Variable alpha-renaming map.
    /// * `visited_rows` - Cycle guard set.
    ///
    /// # Returns
    /// Formatted polymorphic variant string.
    fn fmt_poly_row(
        &self,
        row_id: PolyRowId,
        var_names: &mut BTreeMap<TypeVarId, String>,
        visited_rows: &mut BTreeSet<(u8, u32)>,
    ) -> String {
        let Ok((canon, row)) = self.repr_poly_row(row_id) else {
            return String::from("[> ]");
        };
        if !visited_rows.insert((1, canon.raw())) {
            return String::from("'cycle");
        }
        let open_delim = match row.kind {
            PolyVariantKind::Exact => "[",
            PolyVariantKind::Open => "[>",
            PolyVariantKind::Closed => "[<",
        };
        let parts: Vec<String> = row
            .tags
            .iter()
            .map(|(tag, spec)| match spec {
                PolyTagSpec::Nullary => format!("`{tag}"),
                PolyTagSpec::Single(p) => {
                    format!(
                        "`{tag} of {}",
                        self.fmt_inner(*p, false, var_names, visited_rows)
                    )
                }
                PolyTagSpec::Conjunctive { payloads, .. } => {
                    let ps: Vec<String> = payloads
                        .iter()
                        .map(|p| self.fmt_inner(*p, false, var_names, visited_rows))
                        .collect();
                    format!("`{tag} of {}", ps.join(" & "))
                }
            })
            .collect();
        visited_rows.remove(&(1, canon.raw()));
        format!("{open_delim} {} ]", parts.join(" | "))
    }

    /// Formats an [`ObjRowId`] into `< m : ty; .. >` or `< m : ty >`.
    ///
    /// # Arguments
    /// * `obj_id` - Target [`ObjRowId`].
    /// * `var_names` - Variable alpha-renaming map.
    /// * `visited_rows` - Cycle guard set.
    ///
    /// # Returns
    /// Formatted object row string.
    fn fmt_obj_row(
        &self,
        obj_id: ObjRowId,
        var_names: &mut BTreeMap<TypeVarId, String>,
        visited_rows: &mut BTreeSet<(u8, u32)>,
    ) -> String {
        let Ok((canon, row)) = self.repr_obj_row(obj_id) else {
            return String::from("< .. >");
        };
        if !visited_rows.insert((2, canon.raw())) {
            return String::from("< .. >");
        }
        let mut parts: Vec<String> = row
            .methods
            .iter()
            .filter(|(_, entry)| entry.visibility == PrivateFlag::Public)
            .map(|(m, entry)| {
                format!(
                    "{m} : {}",
                    self.fmt_inner(entry.ty, false, var_names, visited_rows)
                )
            })
            .collect();
        if row.open_flag == ClosedFlag::Open {
            parts.push(String::from(".."));
        }
        visited_rows.remove(&(2, canon.raw()));
        if parts.is_empty() {
            String::from("< >")
        } else {
            format!("< {} >", parts.join("; "))
        }
    }

    /// Unfolds top-level unification links and nullary/parameterized manifest type aliases on `start_ty`.
    ///
    /// # Arguments
    /// * `start_ty` - Starting [`TypeId`].
    ///
    /// # Returns
    /// Unfolded root [`TypeId`].
    #[must_use]
    pub fn expand_all_top_aliases(&mut self, start_ty: TypeId) -> TypeId {
        let mut cur = start_ty;
        loop {
            cur = self.repr(cur).unwrap_or(cur);
            if let Ok(Ty::Constr { stamp, args, .. }) = self.get(cur).cloned()
                && let Ok(Some(expanded)) = self.expand_manifest(stamp, &args)
            {
                cur = expanded;
                continue;
            }
            return cur;
        }
    }

    /// Checks whether the curried arrow spine starting at `start_ty` contains `?target_lbl`.
    ///
    /// # Arguments
    /// * `start_ty` - Root arrow [`TypeId`].
    /// * `target_lbl` - Optional parameter [`LabelIdent`] to look for.
    ///
    /// # Returns
    /// `true` iff any parameter along `start_ty`'s arrow spine carries `ParamLabel::Optional(target_lbl)`.
    #[must_use]
    pub fn arrow_spine_has_optional_label(
        &mut self,
        start_ty: TypeId,
        target_lbl: &LabelIdent,
    ) -> bool {
        let mut cur = start_ty;
        loop {
            let peeled = self.expand_all_top_aliases(cur);
            let Ok(Ty::Arrow {
                label, codomain, ..
            }) = self.get(peeled).cloned()
            else {
                return false;
            };
            if matches!(label, ParamLabel::Optional(lbl) if &lbl == target_lbl) {
                return true;
            }
            cur = codomain;
        }
    }

    /// Peels leading [`ParamLabel::Optional`] parameters from `raw_ty` when `exp_ty` resolves to an
    /// arrow type (including parameterized aliases such as `'a Shrink.t`) that does not accept those optional labels.
    ///
    /// # Arguments
    /// * `raw_ty` - Raw inferred [`TypeId`] of the expression.
    /// * `exp_ty` - Expected [`TypeId`] from bidirectional context.
    ///
    /// # Returns
    /// Pair `(effective_ty, erased_optional_count)`.
    #[must_use]
    pub fn erase_unmatched_leading_optionals(
        &mut self,
        raw_ty: TypeId,
        exp_ty: TypeId,
    ) -> (TypeId, usize) {
        let exp_head = self.peel_head_type(exp_ty);
        if !matches!(self.get(exp_head), Ok(Ty::Arrow { .. })) {
            return (raw_ty, 0);
        }
        let mut cur = raw_ty;
        let mut erased = 0usize;
        loop {
            let expanded = self.expand_all_top_aliases(cur);
            let Ok(Ty::Arrow {
                label: ParamLabel::Optional(opt_lbl),
                codomain,
                ..
            }) = self.get(expanded).cloned()
            else {
                break;
            };
            let cod_head = self.peel_head_type(codomain);
            if !matches!(
                self.get(cod_head),
                Ok(Ty::Arrow { .. } | Ty::ModArrow { .. })
            ) || self.arrow_spine_has_optional_label(exp_ty, &opt_lbl)
            {
                break;
            }
            cur = codomain;
            erased = erased.saturating_add(1);
        }
        (cur, erased)
    }
}

/// Renders the `idx`-th canonical OCaml type variable (`'a`..`'z`, `'a1`, or `'_weak0`).
///
/// # Arguments
/// * `idx` - 0-based sequential index.
/// * `is_weak` - Whether to prefix with `'_weak`.
///
/// # Returns
/// Formatted type variable name.
fn alpha_var_name(idx: usize, is_weak: bool) -> String {
    if is_weak {
        return format!("'_weak{}", idx.saturating_add(1));
    }
    let letter_offset = u8::try_from(idx % 26).unwrap_or(0);
    let ch = char::from(b'a'.saturating_add(letter_offset));
    let cycle = idx / 26;
    if cycle == 0 {
        format!("'{ch}")
    } else {
        format!("'{ch}{cycle}")
    }
}

/// Renders a 32-byte SHA-256 digest as a 64-character lowercase hexadecimal string.
///
/// # Arguments
/// * `digest` - 32-byte SHA-256 digest array.
///
/// # Returns
/// Lowercase 64-character hex string.
#[must_use]
pub fn format_digest_hex(digest: &[u8; 32]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}
