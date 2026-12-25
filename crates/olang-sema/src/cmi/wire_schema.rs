// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Binary wire DTO schema types and primitive flag/tag codecs for `.ocmi` v2 subgraphs.

use super::wire_io::{BinReader, BinWriter};
use crate::types::AtomicFieldFlag;
use crate::types::DynamicSlot;
use crate::types::ExternalDeclMeta;
use crate::types::GadtFlag;
use crate::types::ImmediateFlag;
use crate::types::ObjRowId;
use crate::types::PolyRowId;
use crate::types::PrimTy;
use crate::types::SigId;
use crate::types::SkolemOrigin;
use crate::types::TypeArena;
use crate::types::TypeId;
use crate::types::UnboxedFlag;
use crate::types::WeakFlag;
use olang_error::OlangResult;
use olang_syntax::ast::ClosedFlag;
use olang_syntax::ast::InjectivityFlag;
use olang_syntax::ast::MutableFlag;
use olang_syntax::ast::PolyVariantKind;
use olang_syntax::ast::PresenceFlag;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::Variance;
use olang_syntax::ast::VirtualFlag;
use olang_types::compiler::SkolemId;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeVarId;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Distinguishes `Classes` vs `ClassTypes` namespace for external class stamp resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BinaryClassNamespace {
    /// Value-constructible `class c`.
    Class,
    /// Pure signature `class type ct`.
    ClassType,
}

/// Distinguishes synthetic destructive `with type :=` alias stamps from ordinary nominal/alias stamps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DestructiveAliasMarker {
    /// Normal nominal or transparent alias stamp.
    Normal,
    /// Synthetic `with type 'a t := ...` destructive alias stamp.
    DestructiveAlias,
}

/// Provenance of a serialized [`StampId`] inside [`BinarySemSigGraph`], enabling cross-module
/// nominal type identity (`Base.box == Base.box`) across separate compilation units.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BinaryStampOrigin {
    /// Reserved built-in stamp (`< 100`, e.g. `PrimTy::builtin_stamp` or `builtin_stamps::*`).
    Builtin(u32),
    /// Generative or applicative stamp owned by the current compilation unit (`>= 100`).
    Local,
    /// Imported external module type (`module_path = ["Base"]` or `["M", "Sub"]`, `type_name = "box"`).
    ExternalType {
        /// Enclosing root module and optional nested submodule path segments.
        module_path: Vec<String>,
        /// Unqualified type name inside the target module signature.
        type_name: String,
    },
    /// Imported external module or submodule stamp (`module_path = ["Base"]` or `["Base", "Sub"]`).
    ExternalModule {
        /// Enclosing root module and optional nested submodule path segments.
        module_path: Vec<String>,
    },
    /// Imported external class or class-type stamp.
    ExternalClass {
        /// Enclosing root module and optional nested submodule path segments.
        module_path: Vec<String>,
        /// Unqualified class or class-type identifier.
        name: String,
        /// `0` for `class`, `1` for `class type`.
        kind_tag: u8,
    },
}

/// Serialized representation of a [`crate::types::CtorPayload`] using dense subgraph indices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum BinaryCtorPayload {
    /// Nullary constructor (`None`).
    Nullary,
    /// Positional product payload (`Some of 'a`).
    Tuple(Vec<u32>),
    /// Inline record payload (`Node of { x : int }`).
    InlineRecord(Vec<BinaryFieldInfo>),
}

/// Serialized representation of a [`crate::types::CtorInfo`] inside [`BinarySemSigGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BinaryCtorInfo {
    /// Unqualified constructor identifier.
    pub(super) name: String,
    /// Stamp table index of `owner_stamp`.
    pub(super) owner_stamp_idx: u32,
    /// Display name of the owning type.
    pub(super) owner_name: String,
    /// Variable table indices of `universal_vars`.
    pub(super) universal_vars: Vec<u32>,
    /// `(source_name, var_idx)` entries for GADT `existential_vars`.
    pub(super) existential_vars: Vec<(String, u32)>,
    /// Constructor payload shape.
    pub(super) payload: BinaryCtorPayload,
    /// Type table indices of `ret_args`.
    pub(super) ret_args: Vec<u32>,
    /// Standard ADT vs GADT flag.
    pub(super) gadt_flag: GadtFlag,
    /// Runtime constructor tag within its partition.
    pub(super) runtime_tag: u16,
}

/// Serialized representation of a [`crate::types::FieldInfo`] inside [`BinarySemSigGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BinaryFieldInfo {
    /// Record field identifier.
    pub(super) name: String,
    /// Stamp table index of `owner_stamp`.
    pub(super) owner_stamp_idx: u32,
    /// Display name of the owning record type.
    pub(super) owner_name: String,
    /// Variable table indices of `type_params`.
    pub(super) type_params: Vec<u32>,
    /// Type table indices of `owner_args`.
    pub(super) owner_args: Vec<u32>,
    /// Type table index of `field_ty`.
    pub(super) field_ty_idx: u32,
    /// Field mutability flag.
    pub(super) mutability: MutableFlag,
    /// OCaml 5.4 `[@atomic]` field modifier.
    pub(super) atomic: AtomicFieldFlag,
    /// 0-based physical block slot index.
    pub(super) slot_index: u32,
}

/// Serialized representation of [`crate::types::SemTypeKind`] inside [`BinarySemSigGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum BinarySemTypeKind {
    /// Abstract opaque type.
    Abstract,
    /// Type alias (`ty_idx`).
    Alias(u32),
    /// Closed algebraic or GADT variant constructors.
    Variant(Vec<BinaryCtorInfo>),
    /// Record fields.
    Record(Vec<BinaryFieldInfo>),
    /// Open extensible type (`..`).
    Open,
    /// OCaml 5.5 nominal `external "tag"` type.
    External(String),
}

/// Serialized representation of [`crate::types::TypeDeclInfo`] inside [`BinarySemSigGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BinaryTypeDeclInfo {
    /// Display name of the type declaration.
    pub(super) display_name: String,
    /// Variable table indices of formal `param_vars`.
    pub(super) param_vars: Vec<u32>,
    /// Per-parameter variances.
    pub(super) variances: Vec<Variance>,
    /// Per-parameter injectivity flags.
    pub(super) injectivities: Vec<InjectivityFlag>,
    /// Optional manifest `ty_idx`.
    pub(super) manifest: Option<u32>,
    /// Semantic type body kind.
    pub(super) kind: BinarySemTypeKind,
    /// `Public` vs `Private` representation visibility.
    pub(super) private_flag: PrivateFlag,
    /// `[@@unboxed]` single-field erasure marker.
    pub(super) unboxed: UnboxedFlag,
    /// Optional OCaml 5.5 `let type` lexical scope depth.
    pub(super) local_scope_depth: Option<u32>,
}

/// Serialized stamp slot pairing [`BinaryStampOrigin`] with all [`TypeArena`] side-table metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BinaryStampEntry {
    /// Built-in, local, or external cross-module provenance.
    pub(super) origin: BinaryStampOrigin,
    /// Optional registered [`BinaryTypeDeclInfo`].
    pub(super) type_decl: Option<BinaryTypeDeclInfo>,
    /// `[@@immediate]` / `[@@immediate64]` flag.
    pub(super) immediate_flag: ImmediateFlag,
    /// `(param_idx, constraint_ty_idx)` pairs from `type_param_constraints`.
    pub(super) type_param_constraints: Vec<(u32, u32)>,
    /// Optional class/class-type parameter variances.
    pub(super) class_variances: Option<Vec<Variance>>,
    /// Whether marked as a destructive `with type :=` synthetic alias.
    pub(super) destructive_alias: DestructiveAliasMarker,
    /// Optional creation `TypeLevel` for OCaml 5.5 local `let type` stamps.
    pub(super) local_stamp_level: Option<u32>,
}

/// Serialized representation of [`crate::types::TypeVarState`] inside [`BinarySemSigGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BinaryTypeVarState {
    /// Uninstantiated variable with raw `TypeLevel` and `WeakFlag`.
    Unbound {
        /// Raw `TypeLevel` depth.
        level: u32,
        /// Generalizable vs weak monomorphic flag.
        weak: WeakFlag,
    },
    /// Instantiated link pointing to `ty_idx`.
    Link(u32),
}

/// Serialized representation of [` crate::types::SkolemInfo`] + creation `TypeLevel`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BinarySkolemEntry {
    /// Source-level skolem identifier.
    pub(super) name: String,
    /// Escape-check lexical/branch scope depth.
    pub(super) scope_depth: u32,
    /// Skolem origin category.
    pub(super) origin: SkolemOrigin,
    /// Raw creation `TypeLevel`.
    pub(super) level: u32,
}

/// Serialized representation of [`crate::types::PolyTagSpec`] inside [`BinaryPolyRowState`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum BinaryPolyTagSpec {
    /// Nullary `` `Tag ``.
    Nullary,
    /// Single payload `` `Tag of ty `` (`ty_idx`).
    Single(u32),
    /// Conjunctive closed-row payload `` `Tag of [&] t1 & t2 ``.
    Conjunctive {
        /// Whether empty nullary payload is also present.
        empty_present: PresenceFlag,
        /// Overloaded payload `ty_idx` list.
        payloads: Vec<u32>,
    },
}

/// Serialized representation of [`crate::types::PolyRowState`] supporting cyclic equirecursive rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BinaryPolyRowState {
    /// `Exact`, `Open`, or `Closed`.
    pub(super) kind: PolyVariantKind,
    /// Sorted `(tag_name, spec)` pairs.
    pub(super) tags: Vec<(String, BinaryPolyTagSpec)>,
    /// Sorted lower-bound required tags (`gt_tags`).
    pub(super) gt_tags: Vec<String>,
    /// Optional explicit `row_tail` `ty_idx`.
    pub(super) row_tail: Option<u32>,
    /// Optional linked `poly_row_idx`.
    pub(super) link: Option<u32>,
    /// Raw `TypeLevel`.
    pub(super) level: u32,
}

/// Serialized representation of [`crate::types::ObjMethodEntry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BinaryObjMethodEntry {
    /// Method `ty_idx`.
    pub(super) ty_idx: u32,
    /// `Public` vs `Private` method visibility.
    pub(super) visibility: PrivateFlag,
}

/// Serialized representation of [`crate::types::ObjRowState`] supporting cyclic equirecursive object rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BinaryObjRowState {
    /// Sorted `(method_name, entry)` pairs.
    pub(super) methods: Vec<(String, BinaryObjMethodEntry)>,
    /// `Closed` vs `Open`.
    pub(super) open_flag: ClosedFlag,
    /// Optional explicit `row_tail` `ty_idx`.
    pub(super) row_tail: Option<u32>,
    /// Optional linked `obj_row_idx`.
    pub(super) link: Option<u32>,
    /// Raw `TypeLevel`.
    pub(super) level: u32,
}

/// Serialized representation of [`crate::types::TypeScheme`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BinaryTypeScheme {
    /// Quantified variable table indices.
    pub(super) vars: Vec<u32>,
    /// Body `ty_idx`.
    pub(super) body_ty_idx: u32,
}

/// Serialized representation of [`olang_syntax::ast::ParamLabel`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum BinaryParamLabel {
    /// Positional unlabeled parameter.
    Nolabel,
    /// Labeled `~lbl:` parameter.
    Labeled(String),
    /// Optional `?lbl:` parameter.
    Optional(String),
}

/// Serialized representation of [`crate::types::Ty`] inside [`BinarySemSigGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum BinaryTy {
    /// Unification variable (`var_idx`).
    Var(u32),
    /// Built-in scalar or `exn` primitive.
    Prim(PrimTy),
    /// Product / OCaml 5.4 labeled tuple `(label_opt, ty_idx)`.
    Tuple(Vec<(Option<String>, u32)>),
    /// Value arrow type.
    Arrow {
        /// Parameter label.
        label: BinaryParamLabel,
        /// Domain `ty_idx`.
        domain: u32,
        /// Codomain `ty_idx`.
        codomain: u32,
    },
    /// OCaml 5.5 dependent module arrow `(module M : S) -> codomain`.
    ModArrow {
        /// Optional uppercase module parameter name.
        param_name: Option<String>,
        /// Stamp table index of `param_stamp`.
        param_stamp_idx: u32,
        /// Signature table index of `sig_id`.
        sig_idx: u32,
        /// Dependent codomain `ty_idx`.
        codomain: u32,
    },
    /// Nominal or alias type constructor application.
    Constr {
        /// Stamp table index of `stamp`.
        stamp_idx: u32,
        /// Source-level display name.
        display_name: String,
        /// Applied argument `ty_idx` vector.
        args: Vec<u32>,
    },
    /// Rigid skolem constant (`skolem_idx`).
    Skolem(u32),
    /// First-class universal scheme (`'a. ty`).
    Poly(BinaryTypeScheme),
    /// Polymorphic variant row (`poly_row_idx`).
    PolyVariant(u32),
    /// Structural object row (`obj_row_idx`).
    Object(u32),
    /// First-class module package `(module S with type t = ...)`.
    Package {
        /// Display name of the package signature.
        sig_name: String,
        /// Signature table index of `sig_id`.
        sig_idx: u32,
        /// Package type constraints `(type_name, ty_idx)`.
        constraints: Vec<(String, u32)>,
    },
}

/// Serialized representation of [`crate::types::ClassInfo`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BinaryClassInfo {
    /// Stamp table index of `stamp`.
    pub(super) stamp_idx: u32,
    /// Class or class-type identifier.
    pub(super) name: String,
    /// Formal bracketed type parameter `var_idx` list.
    pub(super) type_params: Vec<u32>,
    /// `Concrete` vs `Virtual`.
    pub(super) virtual_flag: VirtualFlag,
    /// Constructor / object `ty_idx`.
    pub(super) constructor_ty_idx: u32,
    /// Public methods `(name, ty_idx)`.
    pub(super) public_methods: Vec<(String, u32)>,
    /// Private methods `(name, ty_idx)`.
    pub(super) private_methods: Vec<(String, u32)>,
    /// Unimplemented virtual member names.
    pub(super) virtual_members: Vec<String>,
    /// Instance variables `(name, ty_idx, mutability)`.
    pub(super) inst_vars: Vec<(String, u32, MutableFlag)>,
}

/// Serialized representation of [`crate::types::SigOrderedItem`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum BinarySigOrderedItem {
    /// `type name` (`stamp_idx`).
    Type(String, u32),
    /// `val name`.
    Value(String),
    /// `exception Name`.
    Exception(String),
    /// `module Name`.
    Module(String),
    /// `module type Name` (`Option<sig_idx>`).
    ModuleType(String, Option<u32>),
    /// `class name`.
    Class(String),
    /// `class type name`.
    ClassType(String),
    /// Deferred `-no-alias-deps` `module Name = Target`.
    ModuleAlias(String, String),
}

/// Serialized representation of [`crate::types::ModuleSigBody`] preserving all 17 semantic tables.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct BinaryModuleSigBody {
    /// Value specifications `(name, scheme)`.
    pub(super) values: Vec<(String, BinaryTypeScheme)>,
    /// Type declarations `(name, stamp_idx)`.
    pub(super) types: Vec<(String, u32)>,
    /// Active constructors `(name, ctor_info)`.
    pub(super) ctors: Vec<(String, BinaryCtorInfo)>,
    /// Active record fields `(name, field_info)`.
    pub(super) fields: Vec<(String, BinaryFieldInfo)>,
    /// Nested submodules `(name, stamp_idx, sig_idx)`.
    pub(super) modules: Vec<(String, u32, u32)>,
    /// Nested module types `(name, sig_idx)`.
    pub(super) mod_types: Vec<(String, u32)>,
    /// Classes `(name, class_info)`.
    pub(super) classes: Vec<(String, BinaryClassInfo)>,
    /// Class types `(name, class_info)`.
    pub(super) class_types: Vec<(String, BinaryClassInfo)>,
    /// Ordered declaration items.
    pub(super) ordered_items: Vec<BinarySigOrderedItem>,
    /// Runtime physical block slot layout.
    pub(super) dynamic_slots: Vec<DynamicSlot>,
    /// Per-item byte spans `(ns_tag, name, start_byte, end_byte)`.
    pub(super) item_spans: Vec<(u8, String, u64, u64)>,
    /// Disambiguation constructor candidate stacks `(name, stack)`.
    pub(super) ctor_candidates: Vec<(String, Vec<BinaryCtorInfo>)>,
    /// Disambiguation record field candidate stacks `(name, stack)`.
    pub(super) field_candidates: Vec<(String, Vec<BinaryFieldInfo>)>,
    /// Exported `type +=` extensible constructors.
    pub(super) ext_ctors: Vec<BinaryCtorInfo>,
    /// Exported `external` C ABI declarations.
    pub(super) external_decls: Vec<(String, ExternalDeclMeta)>,
    /// Attached `[@@deprecated]` / `[@@alert]` attributes `(ns_tag, name, alerts)`.
    pub(super) item_alerts: Vec<BinaryItemAlertEntry>,
    /// Extracted `(** ... *)` docstrings `(ns_tag, name, doc)`.
    pub(super) item_docs: Vec<(u8, String, String)>,
}

/// Serialized `(namespace_tag, item_name, alerts)` entry inside [`BinaryModuleSigBody`].
pub(super) type BinaryItemAlertEntry = (u8, String, Vec<(String, String)>);

/// Converted candidate stacks and extensible constructors for [`BinaryModuleSigBody`].
pub(super) struct ConvertedSigCandidates {
    /// Constructor candidate stacks.
    pub(super) ctor_candidates: Vec<(String, Vec<BinaryCtorInfo>)>,
    /// Record-field candidate stacks.
    pub(super) field_candidates: Vec<(String, Vec<BinaryFieldInfo>)>,
    /// Extensible constructors.
    pub(super) ext_ctors: Vec<BinaryCtorInfo>,
}

/// Serialized representation of [`crate::types::SemFunctorParam`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum BinaryFunctorParam {
    /// Generative `()` parameter.
    Unit,
    /// Applicative `(X : S)` parameter.
    Named {
        /// Optional parameter uppercase name (`None` for `_`).
        name: Option<String>,
        /// Stamp table index of `param_stamp`.
        param_stamp_idx: u32,
        /// Signature table index of `sig_id`.
        sig_idx: u32,
    },
}

/// Serialized representation of [`crate::types::SemSig`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum BinarySemSig {
    /// Structure / `sig ... end` body.
    Structure(Box<BinaryModuleSigBody>),
    /// Applicative or generative functor arrow.
    Functor {
        /// Formal functor parameter.
        param: BinaryFunctorParam,
        /// Result `sig_idx`.
        result_sig_idx: u32,
    },
}

/// Minimal reachable semantic signature + [`TypeArena`] subgraph payload stored in `OLANGCMI\x02` artifacts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinarySemSigGraph {
    /// Capitalized OCaml compilation unit name (`"Counter"`, `"Mid"`).
    pub unit_name: String,
    /// Index of the exported root [`crate::types::SemSig`] inside `sigs`.
    pub root_sig_idx: u32,
    /// Reachable stamp table with cross-module provenance and type declarations.
    pub(super) stamps: Vec<BinaryStampEntry>,
    /// Private extensible constructor markers `(stamp_idx, ctor_name)`.
    pub(super) private_ext_ctors: Vec<(u32, String)>,
    /// Reachable unification variable states.
    pub(super) vars: Vec<BinaryTypeVarState>,
    /// Reachable skolem constants.
    pub(super) skolems: Vec<BinarySkolemEntry>,
    /// Reachable polymorphic variant rows (cycle-capable).
    pub(super) poly_rows: Vec<BinaryPolyRowState>,
    /// Reachable structural object rows (cycle-capable).
    pub(super) obj_rows: Vec<BinaryObjRowState>,
    /// Reachable [`crate::types::Ty`] nodes.
    pub(super) tys: Vec<BinaryTy>,
    /// Reachable [`crate::types::SemSig`] nodes.
    pub(super) sigs: Vec<BinarySemSig>,
}

/// Stateful reachability collector extracting a minimal [`BinarySemSigGraph`] from a [`TypeArena`].
pub(super) struct SubgraphCollector<'a> {
    /// Exporting compilation unit name.
    pub(super) unit_name: &'a str,
    /// Source [`TypeArena`].
    pub(super) arena: &'a TypeArena,
    /// Pre-indexed external imported type stamps `stamp -> (module_path, type_name)`.
    pub(super) ext_types: BTreeMap<StampId, (Vec<String>, String)>,
    /// Pre-indexed external imported module stamps `stamp -> module_path`.
    pub(super) ext_mods: BTreeMap<StampId, Vec<String>>,
    /// Pre-indexed external imported class/class-type stamps `stamp -> (module_path, name, kind)`.
    pub(super) ext_classes: BTreeMap<StampId, (Vec<String>, String, BinaryClassNamespace)>,
    /// Locally owned stamps declared inside `root_sig` or its nested signatures/functors.
    pub(super) local_declared_stamps: BTreeSet<StampId>,
    /// Local submodule and functor parameter names declared inside `root_sig`.
    pub(super) local_mod_names: BTreeSet<String>,
    /// Memoized `StampId -> stamp_idx`.
    pub(super) stamp_to_idx: BTreeMap<StampId, u32>,
    /// Memoized `TypeVarId -> var_idx`.
    pub(super) var_to_idx: BTreeMap<TypeVarId, u32>,
    /// Memoized `SkolemId -> skolem_idx`.
    pub(super) skolem_to_idx: BTreeMap<SkolemId, u32>,
    /// Memoized canonical `PolyRowId -> poly_row_idx`.
    pub(super) poly_row_to_idx: BTreeMap<PolyRowId, u32>,
    /// Memoized canonical `ObjRowId -> obj_row_idx`.
    pub(super) obj_row_to_idx: BTreeMap<ObjRowId, u32>,
    /// Memoized `TypeId -> ty_idx`.
    pub(super) ty_to_idx: BTreeMap<TypeId, u32>,
    /// Memoized `SigId -> sig_idx`.
    pub(super) sig_to_idx: BTreeMap<SigId, u32>,
    /// Collected stamp entries.
    pub(super) stamps: Vec<BinaryStampEntry>,
    /// Collected variable states.
    pub(super) vars: Vec<BinaryTypeVarState>,
    /// Collected skolem entries.
    pub(super) skolems: Vec<BinarySkolemEntry>,
    /// Collected polymorphic variant rows.
    pub(super) poly_rows: Vec<BinaryPolyRowState>,
    /// Collected object rows.
    pub(super) obj_rows: Vec<BinaryObjRowState>,
    /// Collected type nodes.
    pub(super) tys: Vec<BinaryTy>,
    /// Collected module signatures.
    pub(super) sigs: Vec<BinarySemSig>,
}

/// Encodes a [`Variance`] value to its 1-byte wire tag.
///
/// # Arguments
/// * `v` - [`Variance`] enum value.
///
/// # Returns
/// Deterministic wire tag in `0..=3`.
pub(super) const fn encode_variance_tag(v: Variance) -> u8 {
    match v {
        Variance::Invariant => 0,
        Variance::Covariant => 1,
        Variance::Contravariant => 2,
        Variance::Bivariant => 3,
    }
}

/// Decodes a [`Variance`] value from a 1-byte wire tag.
///
/// # Arguments
/// * `r` - Active [`BinReader`].
///
/// # Returns
/// Decoded [`Variance`].
///
/// # Errors
/// Returns [`olang_error::OlangError::CmiSerialization`] on unknown tag byte.
pub(super) fn decode_variance_tag(r: &mut BinReader<'_>) -> OlangResult<Variance> {
    match r.read_u8("variance")? {
        0 => Ok(Variance::Invariant),
        1 => Ok(Variance::Covariant),
        2 => Ok(Variance::Contravariant),
        3 => Ok(Variance::Bivariant),
        other => Err(r.err(format!("invalid variance tag {other}"))),
    }
}

/// Encodes an [`InjectivityFlag`] to its 1-byte wire tag.
///
/// # Arguments
/// * `inj` - [`InjectivityFlag`].
///
/// # Returns
/// `0` for `NonInjective`, `1` for `Injective`.
pub(super) const fn encode_injectivity_tag(inj: InjectivityFlag) -> u8 {
    match inj {
        InjectivityFlag::NonInjective => 0,
        InjectivityFlag::Injective => 1,
    }
}

/// Decodes an [`InjectivityFlag`] from a 1-byte wire tag.
///
/// # Arguments
/// * `r` - Active [`BinReader`].
///
/// # Returns
/// Decoded [`InjectivityFlag`].
///
/// # Errors
/// Returns [`olang_error::OlangError::CmiSerialization`] on unknown tag byte.
pub(super) fn decode_injectivity_tag(r: &mut BinReader<'_>) -> OlangResult<InjectivityFlag> {
    match r.read_u8("injectivity")? {
        0 => Ok(InjectivityFlag::NonInjective),
        1 => Ok(InjectivityFlag::Injective),
        other => Err(r.err(format!("invalid injectivity tag {other}"))),
    }
}

/// Encodes a [`PrivateFlag`] to its 1-byte wire tag.
///
/// # Arguments
/// * `pf` - [`PrivateFlag`].
///
/// # Returns
/// `0` for `Public`, `1` for `Private`.
pub(super) const fn encode_private_tag(pf: PrivateFlag) -> u8 {
    match pf {
        PrivateFlag::Public => 0,
        PrivateFlag::Private => 1,
    }
}

/// Decodes a [`PrivateFlag`] from a 1-byte wire tag.
///
/// # Arguments
/// * `r` - Active [`BinReader`].
///
/// # Returns
/// Decoded [`PrivateFlag`].
///
/// # Errors
/// Returns [`olang_error::OlangError::CmiSerialization`] on unknown tag byte.
pub(super) fn decode_private_tag(r: &mut BinReader<'_>) -> OlangResult<PrivateFlag> {
    match r.read_u8("private_flag")? {
        0 => Ok(PrivateFlag::Public),
        1 => Ok(PrivateFlag::Private),
        other => Err(r.err(format!("invalid private_flag tag {other}"))),
    }
}

/// Encodes an [`UnboxedFlag`] to its 1-byte wire tag.
///
/// # Arguments
/// * `uf` - [`UnboxedFlag`].
///
/// # Returns
/// `0` for `Boxed`, `1` for `Unboxed`.
pub(super) const fn encode_unboxed_tag(uf: UnboxedFlag) -> u8 {
    match uf {
        UnboxedFlag::Boxed => 0,
        UnboxedFlag::Unboxed => 1,
    }
}

/// Decodes an [`UnboxedFlag`] from a 1-byte wire tag.
///
/// # Arguments
/// * `r` - Active [`BinReader`].
///
/// # Returns
/// Decoded [`UnboxedFlag`].
///
/// # Errors
/// Returns [`olang_error::OlangError::CmiSerialization`] on unknown tag byte.
pub(super) fn decode_unboxed_tag(r: &mut BinReader<'_>) -> OlangResult<UnboxedFlag> {
    match r.read_u8("unboxed_flag")? {
        0 => Ok(UnboxedFlag::Boxed),
        1 => Ok(UnboxedFlag::Unboxed),
        other => Err(r.err(format!("invalid unboxed_flag tag {other}"))),
    }
}

/// Encodes a [`MutableFlag`] to its 1-byte wire tag.
///
/// # Arguments
/// * `mf` - [`MutableFlag`].
///
/// # Returns
/// `0` for `Immutable`, `1` for `Mutable`.
pub(super) const fn encode_mutable_tag(mf: MutableFlag) -> u8 {
    match mf {
        MutableFlag::Immutable => 0,
        MutableFlag::Mutable => 1,
    }
}

/// Decodes a [`MutableFlag`] from a 1-byte wire tag.
///
/// # Arguments
/// * `r` - Active [`BinReader`].
///
/// # Returns
/// Decoded [`MutableFlag`].
///
/// # Errors
/// Returns [`olang_error::OlangError::CmiSerialization`] on unknown tag byte.
pub(super) fn decode_mutable_tag(r: &mut BinReader<'_>) -> OlangResult<MutableFlag> {
    match r.read_u8("mutable_flag")? {
        0 => Ok(MutableFlag::Immutable),
        1 => Ok(MutableFlag::Mutable),
        other => Err(r.err(format!("invalid mutable_flag tag {other}"))),
    }
}

/// Encodes a [`PrimTy`] to its 1-byte wire tag.
///
/// # Arguments
/// * `p` - [`PrimTy`] scalar discriminant.
///
/// # Returns
/// Wire byte in `0..=10`.
pub(super) const fn encode_prim_ty(p: PrimTy) -> u8 {
    match p {
        PrimTy::Unit => 0,
        PrimTy::Bool => 1,
        PrimTy::Char => 2,
        PrimTy::Int => 3,
        PrimTy::Int32 => 4,
        PrimTy::Int64 => 5,
        PrimTy::Nativeint => 6,
        PrimTy::Float => 7,
        PrimTy::String => 8,
        PrimTy::Bytes => 9,
        PrimTy::Exn => 10,
    }
}

/// Decodes a [`PrimTy`] from a 1-byte wire tag.
///
/// # Arguments
/// * `r` - Active [`BinReader`].
///
/// # Returns
/// Decoded [`PrimTy`].
///
/// # Errors
/// Returns [`olang_error::OlangError::CmiSerialization`] on unknown tag byte.
pub(super) fn decode_prim_ty(r: &mut BinReader<'_>) -> OlangResult<PrimTy> {
    match r.read_u8("prim_ty")? {
        0 => Ok(PrimTy::Unit),
        1 => Ok(PrimTy::Bool),
        2 => Ok(PrimTy::Char),
        3 => Ok(PrimTy::Int),
        4 => Ok(PrimTy::Int32),
        5 => Ok(PrimTy::Int64),
        6 => Ok(PrimTy::Nativeint),
        7 => Ok(PrimTy::Float),
        8 => Ok(PrimTy::String),
        9 => Ok(PrimTy::Bytes),
        10 => Ok(PrimTy::Exn),
        other => Err(r.err(format!("invalid PrimTy tag {other}"))),
    }
}

/// Writes a [`BinaryFieldInfo`] into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `f` - [`BinaryFieldInfo`] to serialize.
pub(super) fn write_binary_field(w: &mut BinWriter, f: &BinaryFieldInfo) {
    w.put_str(&f.name);
    w.put_u32(f.owner_stamp_idx);
    w.put_str(&f.owner_name);
    w.put_len(f.type_params.len());
    for &tp in &f.type_params {
        w.put_u32(tp);
    }
    w.put_len(f.owner_args.len());
    for &oa in &f.owner_args {
        w.put_u32(oa);
    }
    w.put_u32(f.field_ty_idx);
    w.put_u8(encode_mutable_tag(f.mutability));
    w.put_u8(match f.atomic {
        AtomicFieldFlag::Standard => 0,
        AtomicFieldFlag::Atomic => 1,
    });
    w.put_u32(f.slot_index);
}

/// Reads a [`BinaryFieldInfo`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`BinaryFieldInfo`].
///
/// # Errors
/// Returns [`olang_error::OlangError::CmiSerialization`] on malformed wire bytes.
pub(super) fn read_binary_field(r: &mut BinReader<'_>) -> OlangResult<BinaryFieldInfo> {
    let name = r.read_str("field.name")?;
    let owner_stamp_idx = r.read_u32("field.owner_stamp_idx")?;
    let owner_name = r.read_str("field.owner_name")?;
    let tp_count = r.read_count("field.type_params")?;
    let mut type_params = Vec::with_capacity(tp_count);
    for _ in 0..tp_count {
        type_params.push(r.read_u32("field.type_param")?);
    }
    let oa_count = r.read_count("field.owner_args")?;
    let mut owner_args = Vec::with_capacity(oa_count);
    for _ in 0..oa_count {
        owner_args.push(r.read_u32("field.owner_arg")?);
    }
    let field_ty_idx = r.read_u32("field.field_ty_idx")?;
    let mutability = decode_mutable_tag(r)?;
    let atomic = match r.read_u8("field.atomic")? {
        0 => AtomicFieldFlag::Standard,
        1 => AtomicFieldFlag::Atomic,
        other => return Err(r.err(format!("invalid atomic flag {other}"))),
    };
    let slot_index = r.read_u32("field.slot_index")?;
    Ok(BinaryFieldInfo {
        name,
        owner_stamp_idx,
        owner_name,
        type_params,
        owner_args,
        field_ty_idx,
        mutability,
        atomic,
        slot_index,
    })
}

/// Writes a [`BinaryCtorInfo`] into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `c` - [`BinaryCtorInfo`] to serialize.
pub(super) fn write_binary_ctor(w: &mut BinWriter, c: &BinaryCtorInfo) {
    w.put_str(&c.name);
    w.put_u32(c.owner_stamp_idx);
    w.put_str(&c.owner_name);
    w.put_len(c.universal_vars.len());
    for &uv in &c.universal_vars {
        w.put_u32(uv);
    }
    w.put_len(c.existential_vars.len());
    for (ename, ev) in &c.existential_vars {
        w.put_str(ename);
        w.put_u32(*ev);
    }
    match &c.payload {
        BinaryCtorPayload::Nullary => w.put_u8(0),
        BinaryCtorPayload::Tuple(tys) => {
            w.put_u8(1);
            w.put_len(tys.len());
            for &t in tys {
                w.put_u32(t);
            }
        }
        BinaryCtorPayload::InlineRecord(fields) => {
            w.put_u8(2);
            w.put_len(fields.len());
            for f in fields {
                write_binary_field(w, f);
            }
        }
    }
    w.put_len(c.ret_args.len());
    for &ra in &c.ret_args {
        w.put_u32(ra);
    }
    w.put_u8(match c.gadt_flag {
        GadtFlag::StandardAdt => 0,
        GadtFlag::GeneralizedGadt => 1,
    });
    w.put_u16(c.runtime_tag);
}

/// Reads a [`BinaryCtorInfo`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`BinaryCtorInfo`].
///
/// # Errors
/// Returns [`olang_error::OlangError::CmiSerialization`] on malformed wire bytes.
pub(super) fn read_binary_ctor(r: &mut BinReader<'_>) -> OlangResult<BinaryCtorInfo> {
    let name = r.read_str("ctor.name")?;
    let owner_stamp_idx = r.read_u32("ctor.owner_stamp_idx")?;
    let owner_name = r.read_str("ctor.owner_name")?;
    let uv_count = r.read_count("ctor.universal_vars")?;
    let mut universal_vars = Vec::with_capacity(uv_count);
    for _ in 0..uv_count {
        universal_vars.push(r.read_u32("ctor.uvar")?);
    }
    let ev_count = r.read_count("ctor.existential_vars")?;
    let mut existential_vars = Vec::with_capacity(ev_count);
    for _ in 0..ev_count {
        existential_vars.push((r.read_str("ctor.evar_name")?, r.read_u32("ctor.evar_idx")?));
    }
    let payload = match r.read_u8("ctor.payload")? {
        0 => BinaryCtorPayload::Nullary,
        1 => {
            let n = r.read_count("ctor.tuple")?;
            let mut tys = Vec::with_capacity(n);
            for _ in 0..n {
                tys.push(r.read_u32("ctor.tuple_ty")?);
            }
            BinaryCtorPayload::Tuple(tys)
        }
        2 => {
            let n = r.read_count("ctor.inline_record")?;
            let mut fs = Vec::with_capacity(n);
            for _ in 0..n {
                fs.push(read_binary_field(r)?);
            }
            BinaryCtorPayload::InlineRecord(fs)
        }
        other => return Err(r.err(format!("invalid ctor payload tag {other}"))),
    };
    let ra_count = r.read_count("ctor.ret_args")?;
    let mut ret_args = Vec::with_capacity(ra_count);
    for _ in 0..ra_count {
        ret_args.push(r.read_u32("ctor.ret_arg")?);
    }
    let gadt_flag = match r.read_u8("ctor.gadt_flag")? {
        0 => GadtFlag::StandardAdt,
        1 => GadtFlag::GeneralizedGadt,
        other => return Err(r.err(format!("invalid gadt_flag tag {other}"))),
    };
    let runtime_tag = r.read_u16("ctor.runtime_tag")?;
    Ok(BinaryCtorInfo {
        name,
        owner_stamp_idx,
        owner_name,
        universal_vars,
        existential_vars,
        payload,
        ret_args,
        gadt_flag,
        runtime_tag,
    })
}

/// Writes a [`BinaryStampEntry`] into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `entry` - [`BinaryStampEntry`] to serialize.
pub(super) fn write_binary_stamp_entry(w: &mut BinWriter, entry: &BinaryStampEntry) {
    match &entry.origin {
        BinaryStampOrigin::Builtin(raw) => {
            w.put_u8(0);
            w.put_u32(*raw);
        }
        BinaryStampOrigin::Local => w.put_u8(1),
        BinaryStampOrigin::ExternalType {
            module_path,
            type_name,
        } => {
            w.put_u8(2);
            w.put_len(module_path.len());
            for seg in module_path {
                w.put_str(seg);
            }
            w.put_str(type_name);
        }
        BinaryStampOrigin::ExternalModule { module_path } => {
            w.put_u8(3);
            w.put_len(module_path.len());
            for seg in module_path {
                w.put_str(seg);
            }
        }
        BinaryStampOrigin::ExternalClass {
            module_path,
            name,
            kind_tag,
        } => {
            w.put_u8(4);
            w.put_len(module_path.len());
            for seg in module_path {
                w.put_str(seg);
            }
            w.put_str(name);
            w.put_u8(*kind_tag);
        }
    }
    if let Some(td) = &entry.type_decl {
        w.put_u8(1);
        write_binary_type_decl(w, td);
    } else {
        w.put_u8(0);
    }
    w.put_u8(match entry.immediate_flag {
        ImmediateFlag::Standard => 0,
        ImmediateFlag::Immediate => 1,
        ImmediateFlag::Immediate64 => 2,
    });
    w.put_len(entry.type_param_constraints.len());
    for &(pidx, bty) in &entry.type_param_constraints {
        w.put_u32(pidx);
        w.put_u32(bty);
    }
    if let Some(vs) = &entry.class_variances {
        w.put_u8(1);
        w.put_len(vs.len());
        for &v in vs {
            w.put_u8(encode_variance_tag(v));
        }
    } else {
        w.put_u8(0);
    }
    w.put_u8(match entry.destructive_alias {
        DestructiveAliasMarker::Normal => 0,
        DestructiveAliasMarker::DestructiveAlias => 1,
    });
    w.put_opt_u32(entry.local_stamp_level);
}

/// Writes a [`BinaryTypeDeclInfo`] into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `td` - [`BinaryTypeDeclInfo`] to serialize.
pub(super) fn write_binary_type_decl(w: &mut BinWriter, td: &BinaryTypeDeclInfo) {
    w.put_str(&td.display_name);
    w.put_len(td.param_vars.len());
    for &pv in &td.param_vars {
        w.put_u32(pv);
    }
    w.put_len(td.variances.len());
    for &v in &td.variances {
        w.put_u8(encode_variance_tag(v));
    }
    w.put_len(td.injectivities.len());
    for &inj in &td.injectivities {
        w.put_u8(encode_injectivity_tag(inj));
    }
    w.put_opt_u32(td.manifest);
    match &td.kind {
        BinarySemTypeKind::Abstract => w.put_u8(0),
        BinarySemTypeKind::Alias(t) => {
            w.put_u8(1);
            w.put_u32(*t);
        }
        BinarySemTypeKind::Variant(cs) => {
            w.put_u8(2);
            w.put_len(cs.len());
            for c in cs {
                write_binary_ctor(w, c);
            }
        }
        BinarySemTypeKind::Record(fs) => {
            w.put_u8(3);
            w.put_len(fs.len());
            for f in fs {
                write_binary_field(w, f);
            }
        }
        BinarySemTypeKind::Open => w.put_u8(4),
        BinarySemTypeKind::External(tag) => {
            w.put_u8(5);
            w.put_str(tag);
        }
    }
    w.put_u8(encode_private_tag(td.private_flag));
    w.put_u8(encode_unboxed_tag(td.unboxed));
    w.put_opt_u32(td.local_scope_depth);
}
