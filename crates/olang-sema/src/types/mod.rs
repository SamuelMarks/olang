// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Semantic type representations, rollback-capable `TypeArena`, row states, and canonical formatters.
//!
//! Models OCaml 5.5.2 core types, level-indexed Hindley-Milner variables, GADT/locally-abstract
//! skolems, polymorphic variant rows, structural object rows, module signatures, and higher-rank
//! universal schemes inside a contiguous vector arena with `SnapshotId` undo trails.

/// TypeArena manifest expansion, variable substitution, instantiation, and unskolemization.
mod arena;
/// Human-readable OCaml 5.5 type/scheme formatters and optional-label spine helpers.
mod pretty;
/// Semantic ADT/record/class declarations, module signature bodies, and arena accessors.
mod sigs_and_decls;

use olang_error::OlangError;
use olang_error::OlangResult;
use olang_syntax::ast::ClosedFlag;
use olang_syntax::ast::ParamLabel;
use olang_syntax::ast::PolyVariantKind;
use olang_syntax::ast::PresenceFlag;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::Variance;
use olang_types::compiler::LabelIdent;
use olang_types::compiler::SkolemId;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeLevel;
use olang_types::compiler::TypeVarId;
use olang_types::compiler::UpperIdent;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

pub use self::pretty::format_digest_hex;
pub use self::sigs_and_decls::{
    ClassInfo, CtorInfo, CtorPayload, DynamicSlot, ExtractedDocstring, FieldInfo,
    LexicalScopeSnapshot, ModuleCoercion, ModuleSigBody, ResolvedIndexOp, SemFunctorParam, SemSig,
    SemTypeKind, SigModuleEntry, SigOrderedItem, SigValueEntry, TypeDeclInfo,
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
}
